#include "MslTilePipelineInternal.hpp"

#include <algorithm>

using namespace mlir;
using namespace mlir::tenon::hl;

namespace tenon::m1::detail::tile_pipeline {

TranslateResult TilePipelineEmitter::run() {
  TranslateResult res;
  if (funcOp_.empty()) {
    res.error = "kernel func.func has empty body";
    return res;
  }

  ablation_ = TileAblationFlags::fromEnv();
  slots_ = buildParamSlots(funcOp_);
  fastMath_ = opts_.fast_math;
  if (auto fm = funcOp_->getAttrOfType<BoolAttr>("tenon.fast_math");
      fm && fm.getValue())
    fastMath_ = true;

  numSg_ = 4u;
  if (auto nw = funcOp_->getAttrOfType<IntegerAttr>("tenon.num_warps");
      nw && nw.getInt() > 0) {
    numSg_ = static_cast<uint32_t>(std::clamp<int64_t>(nw.getInt(), 1, 16));
  } else if (auto sched =
                 funcOp_->getAttrOfType<DictionaryAttr>("kalgebra.schedule")) {
    if (auto ns = sched.getAs<IntegerAttr>("num_simdgroups");
        ns && ns.getInt() > 0)
      numSg_ = static_cast<uint32_t>(std::clamp<int64_t>(ns.getInt(), 1, 16));
  }
  tgThreads_ = numSg_ * 32u;

  analyzeKernelStructure();

  res.launch_spec.entry_name = funcOp_.getName().str();
  res.launch_spec.tg_x = tgThreads_;
  res.launch_spec.tg_y = 1u;
  res.launch_spec.tg_z = 1u;
  res.launch_spec.vec_width = 1u;
  res.launch_spec.fast_math = fastMath_;
  res.launch_spec.threadgroup_mem_bytes = 0u;
  res.launch_spec.param_slots = slots_;

  bool omitMaxTgHint = false;
  if (!forDoubleBuf_.empty()) {
    bool allEligible = true;
    for (const auto &kv : forDoubleBuf_) {
      const auto &db = kv.second;
      bool ok = db.directStore &&
                (db.directA || numSg_ <= 6u ||
                 (numSg_ >= 12u && db.plan.tm * db.plan.tn <= 8u));
      if (!ok) {
        allEligible = false;
        break;
      }
    }
    if (allEligible && numSg_ <= 12u)
      omitMaxTgHint = true;
  }
  emitKernelSignature(b_, funcOp_.getName().str(), slots_, builtins_,
                      omitMaxTgHint ? 0u : tgThreads_);

  if (poolBytes_ > 0u) {
    b_.line("alignas(16) threadgroup uchar tenon_tile_smem[" +
            std::to_string(poolBytes_) + "];");
  }
  if (rowSmemElems_ > 0u) {
    b_.line("alignas(16) threadgroup float tenon_row_smem[" +
            std::to_string(rowSmemElems_) + "];");
  }
  if (rowSmemElems_ > 0u || needFragCoords_) {
    b_.line("const uint tenon_fr = ((tenon_lane >> 2u) & 4u) + ((tenon_lane >> 1u) & 3u);");
    if (needFragCoords_) {
      b_.line("const uint tenon_fc = ((tenon_lane >> 1u) & 4u) + ((tenon_lane & 1u) << 1u);");
    }
  }

  DenseMap<Value, std::string> env;
  DenseSet<Value> inlineVals;
  DenseMap<Value, Value> rowBroadcastSrc;
  DenseMap<Value, SgmmFragInfo> sgmmFrags;
  DenseMap<Value, PreloadedLhsInfo> preloadedLhs;
  for (unsigned i = 0; i < funcOp_.getNumArguments(); ++i)
    env[funcOp_.getArgument(i)] = slots_[i].name;

  if (!emitBlock(funcOp_.front(), env, inlineVals, rowBroadcastSrc, sgmmFrags,
                 preloadedLhs, nullptr, nullptr)) {
    res.error = error_;
    return res;
  }

  b_.dedent();
  b_.line("}");

  res.ok = true;
  res.msl_source = b_.finish();
  res.telemetry.translator = "MslTilePipelineTranslator";
  res.telemetry.op_family = sawDot_ ? "tile_matmul_pipeline" : "tile_general";
  std::string branch = sawSgmm_ ? "tile_ssa_sgmm_pipeline"
                                : (sawDot_ ? "tile_ssa_coop_dot"
                                           : "tile_ssa_general");
  res.telemetry.backend_path = branch;
  res.telemetry.decision_branch = branch;
  res.telemetry.reason =
      "tg=" + std::to_string(tgThreads_) +
      ",smem=" + std::to_string(poolBytes_ + rowSmemElems_ * 4u) +
      ",sgmm=" + std::string(sawSgmm_ ? "1" : "0") +
      ",reg_acc=" + std::to_string(statRegAccDots_) +
      ",hw_trans=" + std::to_string(statHwTransDots_) +
      ",vec4=" + std::to_string(statVec4Stages_) +
      ",simd_red=" + std::to_string(statSimdReduces_) +
      ",split_k=" + std::to_string(statSplitKDots_) +
      ",db=" + std::to_string(statDoubleBufLoops_);
  JsonObj fj;
  fj.u64("tg_threads", tgThreads_)
      .u64("num_sg", numSg_)
      .u64("pool_bytes", poolBytes_ + rowSmemElems_ * 4u)
      .boolean("saw_dot", sawDot_)
      .boolean("saw_sgmm", sawSgmm_)
      .u64("reg_acc_dots", statRegAccDots_)
      .u64("hw_trans_dots", statHwTransDots_)
      .u64("vec4_stages", statVec4Stages_)
      .u64("simd_reduces", statSimdReduces_)
      .u64("split_k_dots", statSplitKDots_)
      .u64("double_buf_loops", statDoubleBufLoops_);
  res.telemetry.features_json = fj.finish();
  return res;
}

bool TilePipelineEmitter::emitReduceOp(ReduceOp redOp, DenseMap<Value, std::string> &env,
                  const DenseSet<Value> &inlineVals,
                  const DenseMap<Value, Value> &rowBroadcastSrc) {
  auto inTy = mlir::cast<RankedTensorType>(redOp.getInput().getType());
  Type outTy = redOp.getResult().getType();
  bool scalarOut = !mlir::isa<RankedTensorType>(outTy);
  Type inElemTy = inTy.getElementType();
  Type redElemTy =
      inElemTy.isF16() ? Float32Type::get(funcOp_.getContext()) : inElemTy;
  bool isBool = redElemTy.isInteger(1);
  std::string redMslTy = isBool ? "bool" : mlirElemTypeToMsl(redElemTy);
  std::string smemTy = elemSmemMslType(redElemTy);
  std::string resElemTy = mlirElemTypeToMsl(getElementTypeOrSelf(outTy));
  StringRef kind = redOp.getKind();
  bool isArg = (kind == "argmax" || kind == "argmin");
  StringRef valKind =
      (kind == "argmax") ? "max" : ((kind == "argmin") ? "min" : kind);
  std::string idExpr = reduceIdentityExpr(valKind, redElemTy);

  int64_t rank = inTy.getRank();
  int64_t ax = redOp.getAxis();
  int64_t rLen = (ax >= 0 && ax < rank) ? inTy.getDimSize(ax) : 1;
  int64_t outerCnt = 1, innerCnt = 1;
  for (int64_t d = 0; d < ax; ++d)
    outerCnt *= inTy.getDimSize(d);
  for (int64_t d = ax + 1; d < rank; ++d)
    innerCnt *= inTy.getDimSize(d);
  int64_t mOut = outerCnt * innerCnt;
  int64_t eIn = std::max<int64_t>(1, inTy.getNumElements());

  std::string outVar = freshVar("red");
  declTileVar(outTy, outVar);
  bool evalOk = true;
  bool isFloat = redElemTy.isF32() || redElemTy.isF16();

  // Zero-barrier, zero-SMEM in-register simdgroup row-reduce for RowOwned2D!
  TileLayout inL = layoutOf(inTy);
  if (!ablation_.disableSimdReduce && !scalarOut && ax == 1 && rank == 2 &&
      layoutOf(outTy).kind == TileLayoutKind::RowOwned1D &&
      inL.kind == TileLayoutKind::RowOwned2D) {
    ++statSimdReduces_;
    std::string irV = freshVar("ir");
    b_.line("#pragma unroll");
    b_.line("for (uint " + irV + " = 0u; " + irV + " < " +
            std::to_string(inL.rowsPerSg) + "u; ++" + irV + ") {");
    b_.indent();
    std::string rowV = freshVar("row");
    b_.line("const uint " + rowV + " = tenon_sgid + " + irV + " * " +
            std::to_string(numSg_) + "u;");
    std::string accV = freshVar("ra"), idxV = freshVar("ri");
    b_.line(redMslTy + " " + accV + " = " + idExpr + ";");
    if (isArg)
      b_.line("int " + idxV + " = 2147483647;");
    std::string icV = freshVar("ic");
    b_.line("#pragma unroll");
    b_.line("for (uint " + icV + " = 0u; " + icV + " < " +
            std::to_string(inL.colsPerLane) + "u; ++" + icV + ") {");
    b_.indent();
    std::string colV = freshVar("col");
    if (inL.vecC == 1)
      b_.line("const uint " + colV + " = tenon_lane + " + icV + " * 32u;");
    else if (inL.colsPerLane == inL.vecC)
      b_.line("const uint " + colV + " = tenon_lane * " +
              std::to_string(inL.vecC) + "u + " + icV + ";");
    else
      b_.line("const uint " + colV + " = (" + icV + " / " +
              std::to_string(inL.vecC) + "u) * " +
              std::to_string(32 * inL.vecC) + "u + tenon_lane * " +
              std::to_string(inL.vecC) + "u + (" + icV + " % " +
              std::to_string(inL.vecC) + "u);");
    LayoutElemCtx ctx;
    ctx.qExpr = (inL.colsPerLane == 1)
                    ? irV
                    : ("(" + irV + " * " + std::to_string(inL.colsPerLane) +
                       "u + " + icV + ")");
    ctx.irExpr = irV;
    ctx.coords = {"int(" + rowV + ")", "int(" + colV + ")"};
    ctx.layoutKind = TileLayoutKind::RowOwned2D;
    std::string cur = evalValueInCtx(redOp.getInput(), ctx.coords, ctx, true,
                                     env, inlineVals, rowBroadcastSrc, evalOk);
    cur = redMslTy + "(" + cur + ")";
    if (isArg) {
      std::string cmp = (kind == "argmax") ? ">" : "<";
      b_.line("if (" + idxV + " == 2147483647 || " +
              (isFloat ? ("(isnan(" + accV + ") && !isnan(" + cur + ")) || ")
                       : "") +
              cur + " " + cmp + " " + accV + " || (" + cur + " == " + accV +
              " && int(" + colV + ") < " + idxV + ")) { " + accV + " = " +
              cur + "; " + idxV + " = int(" + colV + "); }");
    } else {
      b_.line(accV + " = " + reduceCombineExpr(valKind, accV, cur) + ";");
    }
    b_.dedent();
    b_.line("}");
    std::string gVal = freshVar("gv");
    b_.line(redMslTy + " " + gVal + " = " + simdReduceCall(valKind, accV) +
            ";");
    if (isArg) {
      std::string cI = freshVar("ci");
      b_.line("int " + cI + " = (" + idxV + " != 2147483647 && " + accV +
              " == " + gVal + ") ? " + idxV + " : 2147483647;");
      std::string gI = freshVar("gi");
      b_.line("int " + gI + " = simd_min(" + cI + ");");
      b_.line(outVar + "[" + irV + "] = " + resElemTy + "((" + gI +
              " == 2147483647) ? 0 : " + gI + ");");
    } else {
      b_.line(outVar + "[" + irV + "] = " + resElemTy + "(" + gVal + ");");
    }
    b_.dedent();
    b_.line("}");
    env[redOp.getResult()] = outVar;
    return evalOk;
  }

  // Zero-barrier, zero-SMEM 16-lane sub-warp butterfly row-reduce for
  // RowOwned2DHalf ([M, 16])!
  if (!ablation_.disableSimdReduce && !scalarOut && ax == 1 && rank == 2 &&
      layoutOf(outTy).kind == TileLayoutKind::RowOwned1D &&
      inL.kind == TileLayoutKind::RowOwned2DHalf) {
    ++statSimdReduces_;
    std::string shufTy = isBool ? "int" : redMslTy;
    std::string qV = freshVar("qh");
    b_.line("#pragma unroll");
    b_.line("for (uint " + qV + " = 0u; " + qV + " < " +
            std::to_string(inL.rowsPerHalf) + "u; ++" + qV + ") {");
    b_.indent();
    std::string rowV = freshVar("row"), colV = freshVar("col");
    b_.line("const uint " + rowV + " = tenon_sgid + (" + qV +
            " * 2u + (tenon_lane >> 4u)) * " + std::to_string(numSg_) + "u;");
    b_.line("const uint " + colV + " = (tenon_lane & 15u);");
    LayoutElemCtx ctx;
    ctx.qExpr = qV;
    ctx.irExpr = "(" + qV + " * 2u + (tenon_lane >> 4u))";
    ctx.coords = {"int(" + rowV + ")", "int(" + colV + ")"};
    ctx.layoutKind = TileLayoutKind::RowOwned2DHalf;
    std::string cur = evalValueInCtx(redOp.getInput(), ctx.coords, ctx, true,
                                     env, inlineVals, rowBroadcastSrc, evalOk);
    std::string rv = freshVar("hv");
    if (isBool) {
      b_.line("int " + rv + " = (" + cur + ") ? 1 : 0;");
      for (int mask : {8, 4, 2, 1}) {
        std::string op = (valKind == "any") ? " | " : " & ";
        b_.line(rv + " = " + rv + op + "simd_shuffle_xor(" + rv + ", " +
                std::to_string(mask) + ");");
      }
      std::string oth = freshVar("ho");
      b_.line("int " + oth + " = simd_shuffle_xor(" + rv + ", 16);");
      b_.line(outVar + "[" + qV + " * 2u] = (((tenon_lane & 16u) == 0u) ? " +
              rv + " : " + oth + ") != 0;");
      b_.line(outVar + "[" + qV +
              " * 2u + 1u] = (((tenon_lane & 16u) == 0u) ? " + oth + " : " +
              rv + ") != 0;");
    } else if (isArg) {
      b_.line(redMslTy + " " + rv + " = " + redMslTy + "(" + cur + ");");
      std::string ri = freshVar("hi");
      b_.line("int " + ri + " = int(" + colV + ");");
      std::string cmp = (kind == "argmax") ? ">" : "<";
      for (int mask : {8, 4, 2, 1}) {
        std::string nv = freshVar("nv"), ni = freshVar("ni");
        b_.line(redMslTy + " " + nv + " = simd_shuffle_xor(" + rv + ", " +
                std::to_string(mask) + ");");
        b_.line("int " + ni + " = simd_shuffle_xor(" + ri + ", " +
                std::to_string(mask) + ");");
        b_.line("if (" +
                (isFloat ? ("(isnan(" + rv + ") && !isnan(" + nv + ")) || ")
                         : "") +
                nv + " " + cmp + " " + rv + " || (" + nv + " == " + rv +
                " && " + ni + " < " + ri + ")) { " + rv + " = " + nv + "; " +
                ri + " = " + ni + "; }");
      }
      std::string oi = freshVar("oi");
      b_.line("int " + oi + " = simd_shuffle_xor(" + ri + ", 16);");
      b_.line(outVar + "[" + qV + " * 2u] = " + resElemTy +
              "(((tenon_lane & 16u) == 0u) ? " + ri + " : " + oi + ");");
      b_.line(outVar + "[" + qV + " * 2u + 1u] = " + resElemTy +
              "(((tenon_lane & 16u) == 0u) ? " + oi + " : " + ri + ");");
    } else {
      b_.line(shufTy + " " + rv + " = " + shufTy + "(" + cur + ");");
      for (int mask : {8, 4, 2, 1}) {
        std::string sh = "simd_shuffle_xor(" + rv + ", " +
                         std::to_string(mask) + ")";
        b_.line(rv + " = " + reduceCombineExpr(valKind, rv, sh) + ";");
      }
      std::string oth = freshVar("ho");
      b_.line(shufTy + " " + oth + " = simd_shuffle_xor(" + rv + ", 16);");
      b_.line(outVar + "[" + qV + " * 2u] = " + resElemTy +
              "(((tenon_lane & 16u) == 0u) ? " + rv + " : " + oth + ");");
      b_.line(outVar + "[" + qV + " * 2u + 1u] = " + resElemTy +
              "(((tenon_lane & 16u) == 0u) ? " + oth + " : " + rv + ");");
    }
    b_.dedent();
    b_.line("}");
    env[redOp.getResult()] = outVar;
    return evalOk;
  }

  // Degenerate rLen == 1 reduction.
  ensureTileSmemFree();
  invalidateTileSmemCache();
  if (rLen == 1) {
    if (scalarOut) {
      auto inShape = getTensorShape(inTy);
      SmallVector<std::string, 4> zeros(inShape.size(), "0");
      LayoutElemCtx zCtx;
      zCtx.qExpr = "0u";
      zCtx.irExpr = "0u";
      zCtx.coords = zeros;
      zCtx.layoutKind = inL.kind;
      std::string vE =
          isArg ? "0"
                : evalValueInCtx(redOp.getInput(), zeros, zCtx, true, env,
                                 inlineVals, rowBroadcastSrc, evalOk);
      b_.line("if (tenon_tid == 0u) *reinterpret_cast<threadgroup " +
              resElemTy + "*>(tenon_tile_smem) = " + resElemTy + "(" + vE +
              ");");
      emitBarrier();
      b_.line(outVar + " = *reinterpret_cast<threadgroup " + resElemTy +
              "*>(tenon_tile_smem);");
      emitBarrier();
    } else {
      std::string inMat = env.lookup(redOp.getInput());
      if (inlineVals.contains(redOp.getInput()) ||
          rowBroadcastSrc.contains(redOp.getInput())) {
        inMat = freshVar("rin");
        declTileVar(inTy, inMat);
        assignValueToTarget(inTy, inMat, redOp.getInput(), env, inlineVals,
                            rowBroadcastSrc, evalOk);
      }
      emitSmemRemap(inTy, inMat, outTy, outVar,
                    [](const LayoutElemCtx &ctx) { return ctx.linExpr; });
    }
    env[redOp.getResult()] = outVar;
    return evalOk;
  }

  // Full-tensor reduction to scalar (mOut == 1).
  if (mOut == 1) {
    std::string locV = freshVar("lred"), locI = freshVar("lidx");
    b_.line(redMslTy + " " + locV + " = " + idExpr + ";");
    if (isArg)
      b_.line("int " + locI + " = 2147483647;");
    bool guardLane0 = (inL.kind == TileLayoutKind::RowOwned1D);
    if (guardLane0) {
      b_.line("if (tenon_lane == 0u) {");
      b_.indent();
    }
    emitLayoutLoop(inTy, [&](const LayoutElemCtx &ctx) {
      std::string cur =
          evalValueInCtx(redOp.getInput(), ctx.coords, ctx, true, env,
                         inlineVals, rowBroadcastSrc, evalOk);
      cur = redMslTy + "(" + cur + ")";
      if (isArg) {
        std::string cmp = (kind == "argmax") ? ">" : "<";
        b_.line("if (" + locI + " == 2147483647 || " +
                (isFloat ? ("(isnan(" + locV + ") && !isnan(" + cur + ")) || ")
                         : "") +
                cur + " " + cmp + " " + locV + " || (" + cur + " == " + locV +
                " && int(" + ctx.linExpr + ") < " + locI + ")) { " + locV +
                " = " + cur + "; " + locI + " = int(" + ctx.linExpr + "); }");
      } else {
        b_.line(locV + " = " + reduceCombineExpr(valKind, locV, cur) + ";");
      }
      return true;
    });
    if (guardLane0) {
      b_.dedent();
      b_.line("}");
    }
    if (!evalOk)
      return false;

    std::string sVal = freshVar("sv");
    b_.line(redMslTy + " " + sVal + " = " + simdReduceCall(valKind, locV) +
            ";");
    std::string gVal = sVal;
    if (numSg_ > 1u) {
      gVal = freshVar("gv");
      std::string smPtr = freshVar("rsm");
      b_.line("{ threadgroup " + smemTy + "* " + smPtr +
              " = reinterpret_cast<threadgroup " + smemTy +
              "*>(tenon_tile_smem);");
      b_.line("  if (tenon_lane == 0u) " + smPtr + "[tenon_sgid] = " +
              (isBool ? ("uchar(" + sVal + " ? 1u : 0u)") : sVal) + "; }");
      emitBarrier();
      b_.line(redMslTy + " " + gVal + " = " + idExpr + ";");
      b_.line("for (uint s = 0u; s < " + std::to_string(numSg_) + "u; ++s) {");
      b_.indent();
      std::string el =
          isBool ? "(reinterpret_cast<threadgroup uchar*>(tenon_tile_smem)[s] != 0u)"
                 : ("reinterpret_cast<threadgroup " + smemTy +
                    "*>(tenon_tile_smem)[s]");
      b_.line(gVal + " = " + reduceCombineExpr(valKind, gVal, el) + ";");
      b_.dedent();
      b_.line("}");
      emitBarrier();
    }

    std::string finalExpr = gVal;
    if (isArg) {
      std::string cIdx = freshVar("ci");
      b_.line("int " + cIdx + " = (" + locI + " != 2147483647 && " + locV +
              " == " + gVal + ") ? " + locI + " : 2147483647;");
      std::string sIdx = freshVar("si");
      b_.line("int " + sIdx + " = simd_min(" + cIdx + ");");
      if (numSg_ > 1u) {
        b_.line("if (tenon_lane == 0u) reinterpret_cast<threadgroup int*>(tenon_tile_smem)[tenon_sgid] = " +
                sIdx + ";");
        emitBarrier();
        b_.line("for (uint s = 0u; s < " + std::to_string(numSg_) +
                "u; ++s) " + sIdx + " = min(" + sIdx +
                ", reinterpret_cast<threadgroup int*>(tenon_tile_smem)[s]);");
        emitBarrier();
      }
      finalExpr = "(" + sIdx + " == 2147483647 ? 0 : " + sIdx + ")";
    }
    if (scalarOut)
      b_.line(outVar + " = " + resElemTy + "(" + finalExpr + ");");
    else
      b_.line(outVar + "[0] = " + resElemTy + "(" + finalExpr + ");");
    env[redOp.getResult()] = outVar;
    return true;
  }

  // General SMEM-based reduction for arbitrary axis/shape.
  TileLayout outL = layoutOf(outTy);
  std::string accV = freshVar("racc"), accI = freshVar("ridx");
  b_.line(redMslTy + " " + accV + "[" + std::to_string(outL.qCnt) + "];");
  if (isArg)
    b_.line("int " + accI + "[" + std::to_string(outL.qCnt) + "];");
  b_.line("#pragma unroll");
  b_.line("for (uint q = 0u; q < " + std::to_string(outL.qCnt) + "u; ++q) { " +
          accV + "[q] = " + idExpr + ";" +
          (isArg ? (" " + accI + "[q] = 2147483647;") : "") + " }");

  uint32_t eb = elemSmemBytes(redElemTy);
  int64_t maxChunk =
      std::max<int64_t>(1, static_cast<int64_t>(poolBytes_ / eb));
  int64_t chunk = std::min<int64_t>(eIn, maxChunk);
  bool multiPass = (chunk < eIn);
  std::string smPtr = freshVar("rsm");
  b_.line("{");
  b_.indent();
  b_.line("threadgroup " + smemTy + "* " + smPtr +
          " = reinterpret_cast<threadgroup " + smemTy +
          "*>(tenon_tile_smem);");
  for (int64_t c0 = 0; c0 < eIn; c0 += chunk) {
    int64_t cEnd = std::min<int64_t>(eIn, c0 + chunk);
    if (inL.kind == TileLayoutKind::RowOwned1D) {
      b_.line("if (tenon_lane == 0u) {");
      b_.indent();
    }
    emitLayoutLoop(inTy, [&](const LayoutElemCtx &ctx) {
      std::string cur =
          evalValueInCtx(redOp.getInput(), ctx.coords, ctx, true, env,
                         inlineVals, rowBroadcastSrc, evalOk);
      std::string stV =
          isBool ? ("uchar((" + cur + ") ? 1u : 0u)")
                 : (smemTy + "(" + cur + ")");
      if (!multiPass) {
        b_.line(smPtr + "[" + ctx.linExpr + "] = " + stV + ";");
      } else {
        b_.line("if (" + ctx.linExpr + " >= " + std::to_string(c0) +
                "u && " + ctx.linExpr + " < " + std::to_string(cEnd) + "u) " +
                smPtr + "[" + ctx.linExpr + " - " + std::to_string(c0) +
                "u] = " + stV + ";");
      }
      return true;
    });
    if (inL.kind == TileLayoutKind::RowOwned1D) {
      b_.dedent();
      b_.line("}");
    }
    if (!evalOk)
      return false;
    emitBarrier();

    emitLayoutLoop(outTy, [&](const LayoutElemCtx &ctx) {
      std::string mLin = ctx.linExpr;
      std::string outerE = (innerCnt == 1)
                               ? mLin
                               : ("(" + mLin + " / " +
                                  std::to_string(innerCnt) + "u)");
      std::string innerE = (innerCnt == 1)
                               ? "0u"
                               : ("(" + mLin + " % " +
                                  std::to_string(innerCnt) + "u)");
      b_.line("for (uint r = 0u; r < " + std::to_string(rLen) + "u; ++r) {");
      b_.indent();
      std::string sl = "((" + outerE + ") * " + std::to_string(rLen) +
                       "u + r) * " + std::to_string(innerCnt) + "u + " +
                       innerE;
      b_.line("uint sl = " + sl + ";");
      if (multiPass) {
        b_.line("if (sl >= " + std::to_string(c0) + "u && sl < " +
                std::to_string(cEnd) + "u) {");
        b_.indent();
      }
      std::string off =
          multiPass ? ("sl - " + std::to_string(c0) + "u") : "sl";
      std::string rd =
          isBool ? ("(" + smPtr + "[" + off + "] != 0u)")
                 : (redMslTy + "(" + smPtr + "[" + off + "])");
      b_.line(redMslTy + " cv = " + rd + ";");
      if (isArg) {
        std::string cmp = (kind == "argmax") ? ">" : "<";
        b_.line("if (" + accI + "[" + ctx.qExpr + "] == 2147483647 || " +
                (isFloat ? ("(isnan(" + accV + "[" + ctx.qExpr +
                            "]) && !isnan(cv)) || ")
                         : "") +
                "cv " + cmp + " " + accV + "[" + ctx.qExpr + "] || (cv == " +
                accV + "[" + ctx.qExpr + "] && int(r) < " + accI + "[" +
                ctx.qExpr + "])) { " + accV + "[" + ctx.qExpr + "] = cv; " +
                accI + "[" + ctx.qExpr + "] = int(r); }");
      } else {
        b_.line(accV + "[" + ctx.qExpr + "] = " +
                reduceCombineExpr(valKind, accV + "[" + ctx.qExpr + "]", "cv") +
                ";");
      }
      if (multiPass) {
        b_.dedent();
        b_.line("}");
      }
      b_.dedent();
      b_.line("}");
      return true;
    });
    emitBarrier();
  }
  b_.dedent();
  b_.line("}");

  b_.line("#pragma unroll");
  b_.line("for (uint q = 0u; q < " + std::to_string(outL.qCnt) + "u; ++q) " +
          outVar + "[q] = " + resElemTy + "(" +
          (isArg ? ("(" + accI + "[q] == 2147483647 ? 0 : " + accI + "[q])")
                 : (accV + "[q]")) +
          ");");
  env[redOp.getResult()] = outVar;
  return true;
}

bool TilePipelineEmitter::emitScanOp(ScanOp scOp, DenseMap<Value, std::string> &env,
                const DenseSet<Value> &inlineVals,
                const DenseMap<Value, Value> &rowBroadcastSrc) {
  ensureTileSmemFree();
  invalidateTileSmemCache();
  auto inTy = mlir::cast<RankedTensorType>(scOp.getInput().getType());
  Type elemTy = inTy.getElementType();
  int64_t rank = inTy.getRank();
  int64_t ax = scOp.getAxis();
  int64_t rLen = (ax >= 0 && ax < rank) ? inTy.getDimSize(ax) : 1;
  int64_t outerCnt = 1, innerCnt = 1;
  for (int64_t d = 0; d < ax; ++d)
    outerCnt *= inTy.getDimSize(d);
  for (int64_t d = ax + 1; d < rank; ++d)
    innerCnt *= inTy.getDimSize(d);
  int64_t mOut = outerCnt * innerCnt;
  int64_t eIn = std::max<int64_t>(1, inTy.getNumElements());

  bool evalOk = true;
  std::string inVar = env.lookup(scOp.getInput());
  if (inlineVals.contains(scOp.getInput()) ||
      rowBroadcastSrc.contains(scOp.getInput())) {
    inVar = freshVar("scin");
    declTileVar(inTy, inVar);
    assignValueToTarget(inTy, inVar, scOp.getInput(), env, inlineVals,
                        rowBroadcastSrc, evalOk);
    if (!evalOk)
      return false;
  }

  std::string outVar = freshVar("scan");
  declTileVar(inTy, outVar);

  TileLayout inL = layoutOf(inTy);
  if (mOut == 1 && inL.kind == TileLayoutKind::FlatLinear &&
      static_cast<uint64_t>((eIn + numSg_) * 8) <= poolBytes_) {
    emitCooperativeScan1D(b_, tgThreads_, eIn, "tenon_tile_smem",
                          scOp.getKind(), scOp.getExclusive(),
                          scOp.getReverse(), elemTy, inVar, outVar,
                          varCounter_);
    rowSmemDirty_ = false;
    env[scOp.getResult()] = outVar;
    return true;
  }

  bool isProd = (scOp.getKind() == "cumprod" || scOp.getKind() == "prod");
  bool isI64 = elemTy.isInteger(64) || elemTy.isIndex();
  std::string accTy =
      isI64 ? "long" : ((elemTy.isF32() || elemTy.isF16()) ? "float" : "int");
  std::string outElemTy = mlirElemTypeToMsl(elemTy);
  std::string idLit =
      isProd ? (accTy == "float" ? "1.0f" : (isI64 ? "1L" : "1"))
             : (accTy == "float" ? "0.0f" : (isI64 ? "0L" : "0"));
  std::string opSym = isProd ? " * " : " + ";
  uint32_t eb = isI64 ? 8u : 4u;
  int64_t slicesPerPass = std::max<int64_t>(
      1, static_cast<int64_t>(poolBytes_ / eb) / std::max<int64_t>(1, rLen));
  slicesPerPass = std::min<int64_t>(mOut, slicesPerPass);

  std::string smPtr = freshVar("ssm");
  b_.line("{");
  b_.indent();
  b_.line("threadgroup " + accTy + "* " + smPtr +
          " = reinterpret_cast<threadgroup " + accTy + "*>(tenon_tile_smem);");
  for (int64_t s0 = 0; s0 < mOut; s0 += slicesPerPass) {
    int64_t sEnd = std::min<int64_t>(mOut, s0 + slicesPerPass);
    if (inL.kind == TileLayoutKind::RowOwned1D) {
      b_.line("if (tenon_lane == 0u) {");
      b_.indent();
    }
    emitLayoutLoop(inTy, [&](const LayoutElemCtx &ctx) {
      std::string lin = ctx.linExpr;
      std::string inner = (innerCnt == 1)
                              ? "0u"
                              : ("(" + lin + " % " + std::to_string(innerCnt) +
                                 "u)");
      std::string tmp = (innerCnt == 1)
                            ? lin
                            : ("(" + lin + " / " + std::to_string(innerCnt) +
                               "u)");
      std::string rIdx = "(" + tmp + " % " + std::to_string(rLen) + "u)";
      std::string outer = "(" + tmp + " / " + std::to_string(rLen) + "u)";
      std::string mIdx = (innerCnt == 1)
                             ? outer
                             : ("(" + outer + " * " +
                                std::to_string(innerCnt) + "u + " + inner +
                                ")");
      b_.line("{ uint m_s = " + mIdx + "; if (m_s >= " + std::to_string(s0) +
              "u && m_s < " + std::to_string(sEnd) + "u) " + smPtr +
              "[(m_s - " + std::to_string(s0) + "u) * " +
              std::to_string(rLen) + "u + " + rIdx + "] = " + accTy + "(" +
              inVar + "[" + ctx.qExpr + "]); }");
      return true;
    });
    if (inL.kind == TileLayoutKind::RowOwned1D) {
      b_.dedent();
      b_.line("}");
    }
    emitBarrier();

    int64_t curSlices = sEnd - s0;
    int64_t qSl =
        (curSlices + static_cast<int64_t>(tgThreads_) - 1) / tgThreads_;
    b_.line("for (uint qs = 0u; qs < " + std::to_string(qSl) + "u; ++qs) {");
    b_.indent();
    b_.line("const uint ls = tenon_tid + qs * " + std::to_string(tgThreads_) +
            "u;");
    b_.line("if (ls < " + std::to_string(curSlices) + "u) {");
    b_.indent();
    b_.line(accTy + " run = " + idLit + ";");
    b_.line("for (uint i = 0u; i < " + std::to_string(rLen) + "u; ++i) {");
    b_.indent();
    std::string pos = scOp.getReverse()
                          ? ("(" + std::to_string(rLen - 1) + "u - i)")
                          : "i";
    std::string cell =
        smPtr + "[ls * " + std::to_string(rLen) + "u + " + pos + "]";
    b_.line(accTy + " cur = " + cell + ";");
    if (scOp.getExclusive()) {
      b_.line(cell + " = run;");
      b_.line("run = run" + opSym + "cur;");
    } else {
      b_.line("run = run" + opSym + "cur;");
      b_.line(cell + " = run;");
    }
    b_.dedent();
    b_.line("}");
    b_.dedent();
    b_.line("}");
    b_.dedent();
    b_.line("}");
    emitBarrier();

    emitLayoutLoop(inTy, [&](const LayoutElemCtx &ctx) {
      std::string lin = ctx.linExpr;
      std::string inner = (innerCnt == 1)
                              ? "0u"
                              : ("(" + lin + " % " + std::to_string(innerCnt) +
                                 "u)");
      std::string tmp = (innerCnt == 1)
                            ? lin
                            : ("(" + lin + " / " + std::to_string(innerCnt) +
                               "u)");
      std::string rIdx = "(" + tmp + " % " + std::to_string(rLen) + "u)";
      std::string outer = "(" + tmp + " / " + std::to_string(rLen) + "u)";
      std::string mIdx = (innerCnt == 1)
                             ? outer
                             : ("(" + outer + " * " +
                                std::to_string(innerCnt) + "u + " + inner +
                                ")");
      b_.line("{ uint m_s = " + mIdx + "; if (m_s >= " + std::to_string(s0) +
              "u && m_s < " + std::to_string(sEnd) + "u) " + outVar + "[" +
              ctx.qExpr + "] = " + outElemTy + "(" + smPtr + "[(m_s - " +
              std::to_string(s0) + "u) * " + std::to_string(rLen) + "u + " +
              rIdx + "]); }");
      return true;
    });
    emitBarrier();
  }
  b_.dedent();
  b_.line("}");
  env[scOp.getResult()] = outVar;
  return true;
}

void TilePipelineEmitter::assignValueToTarget(
    Type ty, const std::string &dstVar, Value srcVal,
    const DenseMap<Value, std::string> &env, const DenseSet<Value> &inlineVals,
    const DenseMap<Value, Value> &rowBroadcastSrc, bool &evalOk) {
  TileLayout tl = layoutOf(ty);
  if (tl.kind == TileLayoutKind::Scalar) {
    b_.line(dstVar + " = " + env.lookup(srcVal) + ";");
    return;
  }
  if (!inlineVals.contains(srcVal) && !rowBroadcastSrc.contains(srcVal)) {
    std::string srcVar = env.lookup(srcVal);
    if (srcVar == dstVar)
      return;
    b_.line("#pragma unroll");
    b_.line("for (uint q = 0u; q < " + std::to_string(tl.qCnt) + "u; ++q) " +
            dstVar + "[q] = " + srcVar + "[q];");
    return;
  }
  emitLayoutLoop(ty, [&](const LayoutElemCtx &ctx) {
    b_.line(dstVar + "[" + ctx.qExpr + "] = " +
            evalValueInCtx(srcVal, ctx.coords, ctx, true, env, inlineVals,
                           rowBroadcastSrc, evalOk) +
            ";");
    return true;
  });
}

bool TilePipelineEmitter::emitLoadOp(LoadOp loadOp, DenseMap<Value, std::string> &env,
                const DenseSet<Value> &inlineVals,
                const DenseMap<Value, Value> &rowBroadcastSrc) {
  std::string base = env.lookup(loadOp.getBase());
  Type resTy = loadOp.getResult().getType();
  std::string v = freshVar("ld");
  declTileVar(resTy, v);

  if (!isTensorValue(loadOp.getResult())) {
    std::string off = env.lookup(loadOp.getOffset());
    std::string elemTy = mlirElemTypeToMsl(resTy);
    if (loadOp.getMask()) {
      std::string oth = loadOp.getOther() ? env.lookup(loadOp.getOther())
                                          : (elemTy + "(0)");
      b_.line(v + " = " + env.lookup(loadOp.getMask()) + " ? " + base + "[" +
              off + "] : " + oth + ";");
    } else {
      b_.line(v + " = " + base + "[" + off + "];");
    }
    env[loadOp.getResult()] = v;
    return true;
  }

  // Vectorized packed_float4/packed_half4 (or vec2) fast path for RowOwned2D!
  TileLayout tl = layoutOf(resTy);
  Type elemTy = getElementTypeOrSelf(resTy);
  RowContig2DInfo ci;
  if (tl.kind == TileLayoutKind::RowOwned2D && tl.vecC >= 2 &&
      analyzeRowContig2D(loadOp.getOffset(), loadOp.getMask(),
                         loadOp.getOther(), elemTy, env, inlineVals,
                         rowBroadcastSrc,
                         /*allowRowBroadcastInRowExpr=*/true, ci)) {
    std::string eMsl = mlirElemTypeToMsl(elemTy);
    std::string vTy = eMsl + std::to_string(tl.vecC);
    std::string pTy = "packed_" + vTy;
    int64_t nGroups = tl.colsPerLane / tl.vecC;
    std::string irV = freshVar("ir");
    b_.line("#pragma unroll");
    b_.line("for (uint " + irV + " = 0u; " + irV + " < " +
            std::to_string(tl.rowsPerSg) + "u; ++" + irV + ") {");
    b_.indent();
    std::string rowV = freshVar("row");
    b_.line("const uint " + rowV + " = tenon_sgid + " + irV + " * " +
            std::to_string(numSg_) + "u;");
    std::string rBaseV = freshVar("rb");
    b_.line("const long " + rBaseV + " = long(" + ci.rowBaseFn(rowV, irV) +
            ");");
    std::string rmCond = ci.hasRowMask ? ci.rowMaskFn(rowV, irV) : "";
    for (int64_t g = 0; g < nGroups; ++g) {
      std::string colV = freshVar("col");
      if (g == 0)
        b_.line("const uint " + colV + " = tenon_lane * " +
                std::to_string(tl.vecC) + "u;");
      else
        b_.line("const uint " + colV + " = " +
                std::to_string(g * 32 * tl.vecC) + "u + tenon_lane * " +
                std::to_string(tl.vecC) + "u;");
      std::string cmCond = buildColVecGuard(ci, colV, tl.vecC);
      std::string fullFast;
      if (!ci.colStrideIsOne)
        fullFast = "(" + ci.colStrideExpr + " == 1)";
      if (!rmCond.empty())
        fullFast = fullFast.empty() ? rmCond
                                    : ("(" + fullFast + " && " + rmCond + ")");
      if (!cmCond.empty())
        fullFast = fullFast.empty() ? cmCond
                                    : ("(" + fullFast + " && " + cmCond + ")");
      std::string cOff = (ci.colConst == 0)
                             ? ("long(" + colV + ")")
                             : ("long(int(" + colV + ") + " +
                                std::to_string(ci.colConst) + ")");
      std::string tmpV = freshVar("lv");
      auto emitUnpack = [&](const std::string &srcVec) {
        static constexpr const char *kC[4] = {".x", ".y", ".z", ".w"};
        for (int64_t k = 0; k < tl.vecC; ++k) {
          std::string qE = "(" + irV + " * " +
                           std::to_string(tl.colsPerLane) + "u + " +
                           std::to_string(g * tl.vecC + k) + "u)";
          b_.line(v + "[" + qE + "] = " + srcVec + kC[k] + ";");
        }
      };
      if (fullFast.empty()) {
        b_.line(vTy + " " + tmpV + " = " + vTy + "(*(device const " + pTy +
                "*)(" + base + " + " + rBaseV + " + " + cOff + "));");
        emitUnpack(tmpV);
      } else {
        b_.line("if (" + fullFast + ") {");
        b_.indent();
        b_.line(vTy + " " + tmpV + " = " + vTy + "(*(device const " + pTy +
                "*)(" + base + " + " + rBaseV + " + " + cOff + "));");
        emitUnpack(tmpV);
        b_.dedent();
        b_.line("} else {");
        b_.indent();
        for (int64_t k = 0; k < tl.vecC; ++k) {
          std::string ce = "(" + colV + " + " + std::to_string(k) + "u)";
          std::string cg = buildColElemGuard(ci, ce);
          std::string gAll = rmCond;
          if (!cg.empty())
            gAll = gAll.empty() ? cg : ("(" + gAll + " && " + cg + ")");
          std::string eOff =
              ci.colStrideIsOne
                  ? (rBaseV + " + long(int(" + ce + ") + " +
                     std::to_string(ci.colConst) + ")")
                  : (rBaseV + " + long(int(" + ce + ") + " +
                     std::to_string(ci.colConst) + ") * long(" +
                     ci.colStrideExpr + ")");
          std::string qE = "(" + irV + " * " +
                           std::to_string(tl.colsPerLane) + "u + " +
                           std::to_string(g * tl.vecC + k) + "u)";
          b_.line(v + "[" + qE + "] = " +
                  (gAll.empty() ? (base + "[" + eOff + "]")
                                : ("(" + gAll + " ? " + base + "[" + eOff +
                                   "] : " + ci.otherExpr + ")")) +
                  ";");
        }
        b_.dedent();
        b_.line("}");
      }
    }
    b_.dedent();
    b_.line("}");
    env[loadOp.getResult()] = v;
    return true;
  }

  bool evalOk = true;
  std::string eTy = mlirElemTypeToMsl(elemTy);
  emitLayoutLoop(resTy, [&](const LayoutElemCtx &ctx) {
    std::string off = evalValueInCtx(loadOp.getOffset(), ctx.coords, ctx,
                                     true, env, inlineVals, rowBroadcastSrc,
                                     evalOk);
    if (loadOp.getMask()) {
      std::string m = evalValueInCtx(loadOp.getMask(), ctx.coords, ctx, true,
                                     env, inlineVals, rowBroadcastSrc, evalOk);
      std::string oth =
          loadOp.getOther()
              ? evalValueInCtx(loadOp.getOther(), ctx.coords, ctx, true, env,
                               inlineVals, rowBroadcastSrc, evalOk)
              : (eTy + "(0)");
      b_.line(v + "[" + ctx.qExpr + "] = (" + m + ") ? " + base + "[" + off +
              "] : " + oth + ";");
    } else {
      b_.line(v + "[" + ctx.qExpr + "] = " + base + "[" + off + "];");
    }
    return true;
  });
  if (!evalOk)
    return false;
  env[loadOp.getResult()] = v;
  return true;
}

bool TilePipelineEmitter::emitStoreOp(StoreOp storeOp, const DenseMap<Value, std::string> &env,
                 const DenseSet<Value> &inlineVals,
                 const DenseMap<Value, Value> &rowBroadcastSrc) {
  std::string base = env.lookup(storeOp.getBase());
  if (!isTensorValue(storeOp.getOffset()) &&
      !isTensorValue(storeOp.getValue())) {
    std::string off = env.lookup(storeOp.getOffset());
    std::string val = env.lookup(storeOp.getValue());
    b_.line("if (tenon_tid == 0u) {");
    b_.indent();
    if (storeOp.getMask())
      b_.line("if (" + env.lookup(storeOp.getMask()) + ") " + base + "[" +
              off + "] = " + val + ";");
    else
      b_.line(base + "[" + off + "] = " + val + ";");
    b_.dedent();
    b_.line("}");
    return true;
  }

  Type tileTy = isTensorValue(storeOp.getOffset())
                    ? storeOp.getOffset().getType()
                    : storeOp.getValue().getType();
  TileLayout tl = layoutOf(tileTy);
  Type elemTy = getElementTypeOrSelf(storeOp.getValue().getType());

  // Vectorized packed_float4/packed_half4 (or vec2) store for RowOwned2D!
  RowContig2DInfo ci;
  if (tl.kind == TileLayoutKind::RowOwned2D && tl.vecC >= 2 &&
      !inlineVals.contains(storeOp.getValue()) &&
      !rowBroadcastSrc.contains(storeOp.getValue()) &&
      isTensorValue(storeOp.getValue()) &&
      analyzeRowContig2D(storeOp.getOffset(), storeOp.getMask(), Value(),
                         elemTy, env, inlineVals, rowBroadcastSrc,
                         /*allowRowBroadcastInRowExpr=*/true, ci)) {
    std::string srcVar = env.lookup(storeOp.getValue());
    std::string eMsl = mlirElemTypeToMsl(elemTy);
    std::string vTy = eMsl + std::to_string(tl.vecC);
    std::string pTy = "packed_" + vTy;
    int64_t nGroups = tl.colsPerLane / tl.vecC;
    std::string irV = freshVar("ir");
    b_.line("#pragma unroll");
    b_.line("for (uint " + irV + " = 0u; " + irV + " < " +
            std::to_string(tl.rowsPerSg) + "u; ++" + irV + ") {");
    b_.indent();
    std::string rowV = freshVar("row");
    b_.line("const uint " + rowV + " = tenon_sgid + " + irV + " * " +
            std::to_string(numSg_) + "u;");
    std::string rBaseV = freshVar("rb");
    b_.line("const long " + rBaseV + " = long(" + ci.rowBaseFn(rowV, irV) +
            ");");
    std::string rmCond = ci.hasRowMask ? ci.rowMaskFn(rowV, irV) : "";
    for (int64_t g = 0; g < nGroups; ++g) {
      std::string colV = freshVar("col");
      if (g == 0)
        b_.line("const uint " + colV + " = tenon_lane * " +
                std::to_string(tl.vecC) + "u;");
      else
        b_.line("const uint " + colV + " = " +
                std::to_string(g * 32 * tl.vecC) + "u + tenon_lane * " +
                std::to_string(tl.vecC) + "u;");
      std::string cmCond = buildColVecGuard(ci, colV, tl.vecC);
      std::string fullFast;
      if (!ci.colStrideIsOne)
        fullFast = "(" + ci.colStrideExpr + " == 1)";
      if (!rmCond.empty())
        fullFast = fullFast.empty() ? rmCond
                                    : ("(" + fullFast + " && " + rmCond + ")");
      if (!cmCond.empty())
        fullFast = fullFast.empty() ? cmCond
                                    : ("(" + fullFast + " && " + cmCond + ")");
      std::string cOff = (ci.colConst == 0)
                             ? ("long(" + colV + ")")
                             : ("long(int(" + colV + ") + " +
                                std::to_string(ci.colConst) + ")");
      std::string pack = pTy + "(";
      for (int64_t k = 0; k < tl.vecC; ++k) {
        if (k > 0)
          pack += ", ";
        std::string qE = "(" + irV + " * " + std::to_string(tl.colsPerLane) +
                         "u + " + std::to_string(g * tl.vecC + k) + "u)";
        pack += srcVar + "[" + qE + "]";
      }
      pack += ")";
      std::string stVec = "*(device " + pTy + "*)(" + base + " + " + rBaseV +
                          " + " + cOff + ") = " + pack + ";";
      if (fullFast.empty()) {
        b_.line(stVec);
      } else {
        b_.line("if (" + fullFast + ") {");
        b_.indent();
        b_.line(stVec);
        b_.dedent();
        b_.line("} else {");
        b_.indent();
        for (int64_t k = 0; k < tl.vecC; ++k) {
          std::string ce = "(" + colV + " + " + std::to_string(k) + "u)";
          std::string cg = buildColElemGuard(ci, ce);
          std::string gAll = rmCond;
          if (!cg.empty())
            gAll = gAll.empty() ? cg : ("(" + gAll + " && " + cg + ")");
          std::string eOff =
              ci.colStrideIsOne
                  ? (rBaseV + " + long(int(" + ce + ") + " +
                     std::to_string(ci.colConst) + ")")
                  : (rBaseV + " + long(int(" + ce + ") + " +
                     std::to_string(ci.colConst) + ") * long(" +
                     ci.colStrideExpr + ")");
          std::string qE = "(" + irV + " * " +
                           std::to_string(tl.colsPerLane) + "u + " +
                           std::to_string(g * tl.vecC + k) + "u)";
          std::string st = base + "[" + eOff + "] = " + srcVar + "[" + qE +
                           "];";
          b_.line(gAll.empty() ? st : ("if (" + gAll + ") " + st));
        }
        b_.dedent();
        b_.line("}");
      }
    }
    b_.dedent();
    b_.line("}");
    return true;
  }

  bool evalOk = true;
  if (tl.kind == TileLayoutKind::RowOwned1D) {
    b_.line("if (tenon_lane == 0u) {");
    b_.indent();
  }
  emitLayoutLoop(tileTy, [&](const LayoutElemCtx &ctx) {
    std::string off = evalValueInCtx(storeOp.getOffset(), ctx.coords, ctx,
                                     true, env, inlineVals, rowBroadcastSrc,
                                     evalOk);
    std::string val = evalValueInCtx(storeOp.getValue(), ctx.coords, ctx,
                                     true, env, inlineVals, rowBroadcastSrc,
                                     evalOk);
    if (storeOp.getMask()) {
      std::string m = evalValueInCtx(storeOp.getMask(), ctx.coords, ctx, true,
                                     env, inlineVals, rowBroadcastSrc, evalOk);
      b_.line("if (" + m + ") " + base + "[" + off + "] = " + val + ";");
    } else {
      b_.line(base + "[" + off + "] = " + val + ";");
    }
    return true;
  });
  if (tl.kind == TileLayoutKind::RowOwned1D) {
    b_.dedent();
    b_.line("}");
  }
  return evalOk;
}

bool TilePipelineEmitter::emitBlock(
    Block &block, DenseMap<Value, std::string> &env,
    DenseSet<Value> &inlineVals, DenseMap<Value, Value> &rowBroadcastSrc,
    DenseMap<Value, SgmmFragInfo> &sgmmFrags,
    const DenseMap<Value, PreloadedLhsInfo> &preloadedLhs,
    const std::vector<std::pair<std::string, Type>> *yieldTargets,
    const std::vector<std::optional<SgmmFragInfo>> *yieldSgmmTargets,
    const DenseMap<Operation *, std::pair<Value, Value>> *rowScaleMulMap) {
  bool evalOk = true;
  for (Operation &op : block) {
    if (mlir::isa<func::ReturnOp, scf::ConditionOp>(&op))
      continue;
    if (foldedPermutes_.contains(&op) || fusedDotLoads_.contains(&op) ||
        hoistedLoadSet_.contains(&op) || fusedBiasLoads_.contains(&op))
      continue;

    if (auto yieldOp = mlir::dyn_cast<scf::YieldOp>(&op)) {
      if (yieldTargets) {
        std::vector<std::string> tmpVars(yieldOp.getNumOperands());
        std::vector<bool> skipCopy(yieldOp.getNumOperands(), false);
        for (size_t i = 0; i < yieldOp.getNumOperands(); ++i) {
          if (yieldSgmmTargets && (*yieldSgmmTargets)[i].has_value()) {
            skipCopy[i] = true;
            continue;
          }
          tmpVars[i] = freshVar("ytmp");
          declTileVar((*yieldTargets)[i].second, tmpVars[i]);
          assignValueToTarget((*yieldTargets)[i].second, tmpVars[i],
                              yieldOp.getOperand(i), env, inlineVals,
                              rowBroadcastSrc, evalOk);
          if (!evalOk)
            return false;
        }
        for (size_t i = 0; i < yieldOp.getNumOperands(); ++i) {
          if (skipCopy[i])
            continue;
          const auto &[dstName, dstTy] = (*yieldTargets)[i];
          TileLayout dl = layoutOf(dstTy);
          if (dl.kind == TileLayoutKind::Scalar) {
            b_.line(dstName + " = " + tmpVars[i] + ";");
          } else {
            b_.line("#pragma unroll");
            b_.line("for (uint q = 0u; q < " + std::to_string(dl.qCnt) +
                    "u; ++q) " + dstName + "[q] = " + tmpVars[i] + "[q];");
          }
        }
      }
      continue;
    }

    if (auto pid = mlir::dyn_cast<ProgramIdOp>(&op)) {
      std::string v = freshVar("pid");
      b_.line("int " + v + " = int(tenon_gid." + axisMember(pid.getAxis()) +
              ");");
      env[pid.getResult()] = v;
      continue;
    }
    if (auto np = mlir::dyn_cast<NumProgramsOp>(&op)) {
      std::string v = freshVar("npg");
      b_.line("int " + v + " = int(tenon_npg." + axisMember(np.getAxis()) +
              ");");
      env[np.getResult()] = v;
      continue;
    }
    if (auto castOp = mlir::dyn_cast<memref::CastOp>(&op)) {
      env[castOp.getResult()] = env.lookup(castOp.getSource());
      continue;
    }

    if (auto cst = mlir::dyn_cast<arith::ConstantOp>(&op)) {
      if (isTensorValue(cst.getResult()))
        inlineVals.insert(cst.getResult());
      else
        env[cst.getResult()] = inlineConstantLiteral(cst);
      continue;
    }
    if (auto ar = mlir::dyn_cast<ArangeOp>(&op)) {
      inlineVals.insert(ar.getResult());
      continue;
    }
    if (auto sp = mlir::dyn_cast<SplatOp>(&op)) {
      inlineVals.insert(sp.getResult());
      continue;
    }
    if (auto ed = mlir::dyn_cast<ExpandDimsOp>(&op)) {
      if (inlineVals.contains(ed.getInput())) {
        inlineVals.insert(ed.getResult());
      } else if (layoutOf(ed.getInput().getType()) ==
                 layoutOf(ed.getResult().getType())) {
        env[ed.getResult()] = env.lookup(ed.getInput());
      } else {
        std::string dstV = freshVar("ed");
        declTileVar(ed.getResult().getType(), dstV);
        emitSmemRemap(ed.getInput().getType(), env.lookup(ed.getInput()),
                      ed.getResult().getType(), dstV,
                      [](const LayoutElemCtx &ctx) { return ctx.linExpr; });
        env[ed.getResult()] = dstV;
      }
      continue;
    }
    if (auto rsh = mlir::dyn_cast<ReshapeOp>(&op)) {
      if (inlineVals.contains(rsh.getInput())) {
        inlineVals.insert(rsh.getResult());
      } else if (layoutOf(rsh.getInput().getType()) ==
                 layoutOf(rsh.getResult().getType())) {
        env[rsh.getResult()] = env.lookup(rsh.getInput());
      } else {
        std::string dstV = freshVar("rsh");
        declTileVar(rsh.getResult().getType(), dstV);
        emitSmemRemap(rsh.getInput().getType(), env.lookup(rsh.getInput()),
                      rsh.getResult().getType(), dstV,
                      [](const LayoutElemCtx &ctx) { return ctx.linExpr; });
        env[rsh.getResult()] = dstV;
      }
      continue;
    }

    if (auto bc = mlir::dyn_cast<BroadcastOp>(&op)) {
      if (inlineVals.contains(bc.getInput())) {
        inlineVals.insert(bc.getResult());
        continue;
      }
      // Zero-cost register row-broadcast: RowOwned1D [M] -> RowOwned2D/Half [M, N]!
      Value src1D;
      int64_t rDim = 0;
      TileLayout dstL = layoutOf(bc.getResult().getType());
      if (!ablation_.disableSimdReduce &&
          extractRowBroadcast1D(bc.getResult(), src1D, rDim) &&
          layoutOf(src1D.getType()).kind == TileLayoutKind::RowOwned1D &&
          (dstL.kind == TileLayoutKind::RowOwned2D ||
           dstL.kind == TileLayoutKind::RowOwned2DHalf) &&
          dstL.dim0 == rDim && !inlineVals.contains(src1D)) {
        rowBroadcastSrc[bc.getResult()] = src1D;
        continue;
      }
      if (getTensorNumElements(bc.getInput().getType()) ==
              getTensorNumElements(bc.getResult().getType()) &&
          layoutOf(bc.getInput().getType()) == dstL) {
        env[bc.getResult()] = env.lookup(bc.getInput());
        continue;
      }
      std::string dstV = freshVar("bc");
      declTileVar(bc.getResult().getType(), dstV);
      auto inShape = getTensorShape(bc.getInput().getType());
      emitSmemRemap(
          bc.getInput().getType(), env.lookup(bc.getInput()),
          bc.getResult().getType(), dstV,
          [&](const LayoutElemCtx &ctx) {
            SmallVector<std::string, 4> inCoords;
            size_t diff = ctx.coords.size() >= inShape.size()
                              ? (ctx.coords.size() - inShape.size())
                              : 0;
            for (size_t i = 0; i < inShape.size(); ++i)
              inCoords.push_back(inShape[i] == 1 ? "0"
                                                 : ctx.coords[i + diff]);
            return composeFlatIndex(inCoords, inShape);
          });
      env[bc.getResult()] = dstV;
      continue;
    }

    if (auto perm = mlir::dyn_cast<PermuteOp>(&op)) {
      if (inlineVals.contains(perm.getInput())) {
        inlineVals.insert(perm.getResult());
        continue;
      }
      std::string srcVar = env.lookup(perm.getInput());
      if (rowBroadcastSrc.contains(perm.getInput())) {
        srcVar = freshVar("psrc");
        declTileVar(perm.getInput().getType(), srcVar);
        assignValueToTarget(perm.getInput().getType(), srcVar,
                            perm.getInput(), env, inlineVals, rowBroadcastSrc,
                            evalOk);
        if (!evalOk)
          return false;
      }
      std::string dstV = freshVar("perm");
      declTileVar(perm.getResult().getType(), dstV);
      auto inShape = getTensorShape(perm.getInput().getType());
      auto dims = perm.getDims();
      emitSmemRemap(perm.getInput().getType(), srcVar,
                    perm.getResult().getType(), dstV,
                    [&](const LayoutElemCtx &ctx) {
                      SmallVector<std::string, 4> inCoords(inShape.size(),
                                                           "0");
                      for (size_t oAx = 0;
                           oAx < dims.size() && oAx < ctx.coords.size();
                           ++oAx) {
                        int64_t iAx = dims[oAx];
                        if (iAx >= 0 &&
                            static_cast<size_t>(iAx) < inCoords.size())
                          inCoords[static_cast<size_t>(iAx)] = ctx.coords[oAx];
                      }
                      return composeFlatIndex(inCoords, inShape);
                    });
      env[perm.getResult()] = dstV;
      continue;
    }

    if (auto gat = mlir::dyn_cast<GatherOp>(&op)) {
      Value srcV = gat.getInput();
      std::string srcVar = env.lookup(srcV);
      if (inlineVals.contains(srcV) || rowBroadcastSrc.contains(srcV)) {
        srcVar = freshVar("gsrc");
        declTileVar(srcV.getType(), srcVar);
        assignValueToTarget(srcV.getType(), srcVar, srcV, env, inlineVals,
                            rowBroadcastSrc, evalOk);
        if (!evalOk)
          return false;
      }
      std::string dstV = freshVar("gat");
      declTileVar(gat.getResult().getType(), dstV);
      auto inShape = getTensorShape(srcV.getType());
      int64_t ax = gat.getAxis();
      int64_t axDim = std::max<int64_t>(1, inShape[static_cast<size_t>(ax)]);
      emitSmemRemap(
          srcV.getType(), srcVar, gat.getResult().getType(), dstV,
          [&](const LayoutElemCtx &ctx) {
            std::string idxE =
                evalValueInCtx(gat.getIndices(), ctx.coords, ctx, true, env,
                               inlineVals, rowBroadcastSrc, evalOk);
            std::string clIdx = "clamp(int(" + idxE + "), 0, " +
                                std::to_string(axDim - 1) + ")";
            SmallVector<std::string, 4> inCoords(ctx.coords.begin(),
                                                 ctx.coords.end());
            inCoords[static_cast<size_t>(ax)] = clIdx;
            return composeFlatIndex(inCoords, inShape);
          });
      if (!evalOk)
        return false;
      env[gat.getResult()] = dstV;
      continue;
    }

    if (auto cat = mlir::dyn_cast<ConcatOp>(&op)) {
      Value lhs = cat.getLhs(), rhs = cat.getRhs();
      auto ensureMat = [&](Value side) -> std::string {
        if (!inlineVals.contains(side) && !rowBroadcastSrc.contains(side))
          return env.lookup(side);
        std::string mat = freshVar("csrc");
        declTileVar(side.getType(), mat);
        assignValueToTarget(side.getType(), mat, side, env, inlineVals,
                            rowBroadcastSrc, evalOk);
        return mat;
      };
      std::string lhsVar = ensureMat(lhs);
      std::string rhsVar = ensureMat(rhs);
      if (!evalOk)
        return false;
      std::string lTmp = freshVar("catl"), rTmp = freshVar("catr"),
                  dstV = freshVar("cat");
      Type outTy = cat.getResult().getType();
      declTileVar(outTy, lTmp);
      declTileVar(outTy, rTmp);
      declTileVar(outTy, dstV);
      auto lShape = getTensorShape(lhs.getType());
      auto rShape = getTensorShape(rhs.getType());
      int64_t ax = cat.getAxis();
      int64_t lDim = lShape[static_cast<size_t>(ax)];
      int64_t rDim = rShape[static_cast<size_t>(ax)];
      emitSmemRemap(
          lhs.getType(), lhsVar, outTy, lTmp, [&](const LayoutElemCtx &ctx) {
            SmallVector<std::string, 4> lc(ctx.coords.begin(),
                                           ctx.coords.end());
            lc[static_cast<size_t>(ax)] =
                "min(int(" + ctx.coords[static_cast<size_t>(ax)] + "), " +
                std::to_string(lDim - 1) + ")";
            return composeFlatIndex(lc, lShape);
          });
      emitSmemRemap(
          rhs.getType(), rhsVar, outTy, rTmp, [&](const LayoutElemCtx &ctx) {
            SmallVector<std::string, 4> rc(ctx.coords.begin(),
                                           ctx.coords.end());
            rc[static_cast<size_t>(ax)] =
                "clamp(int(" + ctx.coords[static_cast<size_t>(ax)] + ") - " +
                std::to_string(lDim) + ", 0, " + std::to_string(rDim - 1) +
                ")";
            return composeFlatIndex(rc, rShape);
          });
      emitLayoutLoop(outTy, [&](const LayoutElemCtx &ctx) {
        b_.line(dstV + "[" + ctx.qExpr + "] = (int(" +
                ctx.coords[static_cast<size_t>(ax)] + ") < " +
                std::to_string(lDim) + ") ? " + lTmp + "[" + ctx.qExpr +
                "] : " + rTmp + "[" + ctx.qExpr + "];");
        return true;
      });
      env[cat.getResult()] = dstV;
      continue;
    }

    if (auto loadOp = mlir::dyn_cast<LoadOp>(&op)) {
      if (!emitLoadOp(loadOp, env, inlineVals, rowBroadcastSrc))
        return false;
      continue;
    }

    if (auto storeOp = mlir::dyn_cast<StoreOp>(&op)) {
      if (auto fit = sgmmFrags.find(storeOp.getValue());
          fit != sgmmFrags.end()) {
        if (!emitDirectStoreSgmmFrag(storeOp, fit->second, env, inlineVals,
                                     rowBroadcastSrc))
          return false;
        continue;
      }
      if (!emitStoreOp(storeOp, env, inlineVals, rowBroadcastSrc))
        return false;
      continue;
    }

    if (auto atomOp = mlir::dyn_cast<AtomicAddOp>(&op)) {
      std::string base = env.lookup(atomOp.getBase());
      Type resTy = atomOp.getResult().getType();
      std::string v = freshVar("atm");
      declTileVar(resTy, v);
      if (!isTensorValue(atomOp.getOffset())) {
        b_.line("if (tenon_tid == 0u) {");
        b_.indent();
        std::string call = emitAtomicAddCall(
            atomOp, b_, base, env.lookup(atomOp.getOffset()),
            env.lookup(atomOp.getValue()));
        if (atomOp.getMask())
          b_.line("if (" + env.lookup(atomOp.getMask()) + ") " + v + " = " +
                  call + ";");
        else
          b_.line(v + " = " + call + ";");
        b_.dedent();
        b_.line("}");
      } else {
        TileLayout tl = layoutOf(resTy);
        std::string eTy = mlirElemTypeToMsl(getElementTypeOrSelf(resTy));
        if (tl.kind == TileLayoutKind::RowOwned1D) {
          b_.line("if (tenon_lane == 0u) {");
          b_.indent();
        }
        emitLayoutLoop(resTy, [&](const LayoutElemCtx &ctx) {
          std::string call = emitAtomicAddCall(
              atomOp, b_, base,
              evalValueInCtx(atomOp.getOffset(), ctx.coords, ctx, true, env,
                             inlineVals, rowBroadcastSrc, evalOk),
              evalValueInCtx(atomOp.getValue(), ctx.coords, ctx, true, env,
                             inlineVals, rowBroadcastSrc, evalOk));
          if (atomOp.getMask()) {
            std::string m = evalValueInCtx(atomOp.getMask(), ctx.coords, ctx,
                                           true, env, inlineVals,
                                           rowBroadcastSrc, evalOk);
            b_.line(v + "[" + ctx.qExpr + "] = (" + m + ") ? " + call +
                    " : " + eTy + "(0);");
          } else {
            b_.line(v + "[" + ctx.qExpr + "] = " + call + ";");
          }
          return true;
        });
        if (tl.kind == TileLayoutKind::RowOwned1D) {
          b_.dedent();
          b_.line("}");
        }
        if (!evalOk)
          return false;
      }
      env[atomOp.getResult()] = v;
      continue;
    }

    // SGMM-resident row-scaling MulFOp (acc * alpha[:, None])!
    if (rowScaleMulMap) {
      if (auto mit = rowScaleMulMap->find(&op); mit != rowScaleMulMap->end()) {
        Value accVal = mit->second.first;
        Value rowVec1D = mit->second.second;
        SgmmFragInfo frag = sgmmFrags.lookup(accVal);
        bool canDefer = false;
        if (op.getResult(0).hasOneUse()) {
          if (auto nextDot =
                  mlir::dyn_cast<DotOp>(*op.getResult(0).getUsers().begin());
              nextDot && nextDot.getAcc() == op.getResult(0)) {
            SgmmStepPlan np = planForDot(nextDot, poolBytes_);
            if (np.useSgmm && np.use2DSubtile && np.mStep == np.M &&
                np.nStep == np.N && np.kStep == np.K)
              canDefer = true;
          }
        }
        if (canDefer)
          frag.pendingRowScaleVec = rowVec1D;
        else
          emitSgmmRowScale(frag, rowVec1D, env);
        sgmmFrags[op.getResult(0)] = frag;
        continue;
      }
    }

    // Fused AddFOp(acc_frag, dot_result) or AddFOp(acc_frag, fused_bias_bcast)!
    if (auto addOp = mlir::dyn_cast<arith::AddFOp>(&op)) {
      auto itL = sgmmFrags.find(addOp.getLhs());
      auto itR = sgmmFrags.find(addOp.getRhs());
      if (itL != sgmmFrags.end() && itR != sgmmFrags.end() &&
          itL->second.varName == itR->second.varName) {
        SgmmFragInfo frag = itL->second;
        if (canKeepFragForUsers(addOp.getResult(), frag.plan,
                                frag.inPlaceLoopAcc, yieldSgmmTargets)) {
          sgmmFrags[addOp.getResult()] = frag;
        } else {
          Type outTy = addOp.getResult().getType();
          std::string outV = freshVar("dot");
          declTileVar(outTy, outV);
          materializeSgmmFrag(frag, outTy, outV, Value(), env, inlineVals,
                              rowBroadcastSrc, evalOk);
          if (!evalOk)
            return false;
          env[addOp.getResult()] = outV;
        }
        continue;
      }
      if ((itL != sgmmFrags.end()) != (itR != sgmmFrags.end())) {
        SgmmFragInfo frag =
            (itL != sgmmFrags.end()) ? itL->second : itR->second;
        Value other =
            (itL != sgmmFrags.end()) ? addOp.getRhs() : addOp.getLhs();
        Value src1D;
        int64_t rDim = 0;
        if (extractRowBroadcast1D(other, src1D, rDim)) {
          if (auto bLd = src1D.getDefiningOp<LoadOp>();
              bLd && fusedBiasLoads_.contains(bLd.getOperation())) {
            frag.fusedBiasLoad = bLd;
            sgmmFrags[addOp.getResult()] = frag;
            continue;
          }
        }
      }
    }

    // Propagate direct-store SGMM fragment through elementwise float casts.
    if (mlir::isa<arith::TruncFOp, arith::ExtFOp>(&op) &&
        op.getNumOperands() == 1 && op.getNumResults() == 1) {
      if (auto fit = sgmmFrags.find(op.getOperand(0));
          fit != sgmmFrags.end()) {
        sgmmFrags[op.getResult(0)] = fit->second;
        continue;
      }
    }

    if (auto dotOp = mlir::dyn_cast<DotOp>(&op)) {
      if (!emitDotOp(dotOp, env, inlineVals, rowBroadcastSrc, sgmmFrags,
                     preloadedLhs, yieldSgmmTargets))
        return false;
      continue;
    }
    if (auto redOp = mlir::dyn_cast<ReduceOp>(&op)) {
      if (!emitReduceOp(redOp, env, inlineVals, rowBroadcastSrc))
        return false;
      continue;
    }
    if (auto scOp = mlir::dyn_cast<ScanOp>(&op)) {
      if (!emitScanOp(scOp, env, inlineVals, rowBroadcastSrc))
        return false;
      continue;
    }

    if (auto forOp = mlir::dyn_cast<scf::ForOp>(&op)) {
      cachedRowSmemVal_ = Value();
      invalidateTileSmemCache();

      // Fast path: Register-prefetched ping-pong double-buffered single-DotOp
      // K-reduction loop (1 barrier/iter + GMEM-MMA overlap).
      if (auto dbit = forDoubleBuf_.find(forOp.getOperation());
          dbit != forDoubleBuf_.end() && dbit->second.eligible) {
        if (!emitDoubleBufferedForOp(forOp, dbit->second, env, inlineVals,
                                     rowBroadcastSrc, sgmmFrags))
          return false;
        continue;
      }

      // Emit any hoisted loop-invariant read-only LoadOps BEFORE the loop!
      if (auto hit = hoistedLoopLoads_.find(forOp.getOperation());
          hit != hoistedLoopLoads_.end()) {
        DenseMap<Value, std::string> hoistEnv = env;
        DenseSet<Value> hoistInline = inlineVals;
        for (Operation &bop : *forOp.getBody()) {
          if (auto cst = mlir::dyn_cast<arith::ConstantOp>(&bop)) {
            if (isTensorValue(cst.getResult()))
              hoistInline.insert(cst.getResult());
            else
              hoistEnv[cst.getResult()] = inlineConstantLiteral(cst);
          } else if (bop.getNumResults() == 1 &&
                     isTensorValue(bop.getResult(0)) &&
                     isInlineIndexCandidateOp(&bop) &&
                     valueDependsOnlyOutsideLoop(bop.getResult(0), forOp)) {
            hoistInline.insert(bop.getResult(0));
          }
        }
        for (LoadOp hld : hit->second) {
          if (!emitLoadOp(hld, hoistEnv, hoistInline, rowBroadcastSrc))
            return false;
          env[hld.getResult()] = hoistEnv.lookup(hld.getResult());
        }
      }

      // Preload loop-invariant DotOp LHS matrices into simdgroup_matrix
      // register arrays BEFORE entering the loop!
      DenseMap<Value, PreloadedLhsInfo> loopPreloadedLhs = preloadedLhs;
      if (auto pit = forPreloadLhs_.find(forOp.getOperation());
          pit != forPreloadLhs_.end()) {
        for (const ForPreloadLhsSpec &spec : pit->second) {
          if (!env.count(spec.lhsVal))
            continue;
          const SgmmStepPlan &ps = spec.plan;
          uint32_t kStepPerSg = ps.K / ps.splitK;
          uint32_t kTiles = kStepPerSg / 8u;
          uint32_t fragCnt = ps.tm * kTiles;
          b_.requireSimdgroupMatrix();
          std::string fragTy =
              ps.mmaF16 ? "simdgroup_half8x8" : "simdgroup_float8x8";
          std::string stgTy = ps.mmaF16 ? "half" : "float";
          std::string qfVar = freshVar("qf");
          b_.line(fragTy + " " + qfVar + "[" + std::to_string(fragCnt) +
                  "];");
          ensureTileSmemFree();
          b_.line("{");
          b_.indent();
          std::string saPtr = freshVar("psa");
          b_.line("threadgroup " + stgTy + "* " + saPtr +
                  " = reinterpret_cast<threadgroup " + stgTy +
                  "*>(tenon_tile_smem);");
          if (!emitStageMatrixToSmem(
                  spec.lhsVal, ps.aTransInSmem,
                  ps.aTransInSmem ? ps.K : ps.M,
                  ps.aTransInSmem ? ps.M : ps.K, "0u", "0u", false, false,
                  spec.aLdFull, saPtr, stgTy, env, inlineVals,
                  rowBroadcastSrc))
            return false;
          emitBarrier();
          uint32_t totalActiveSg = ps.activeSg * ps.splitK;
          bool guardSg = (totalActiveSg > 0u && totalActiveSg < numSg_);
          if (guardSg) {
            b_.line("if (tenon_sgid < " + std::to_string(totalActiveSg) +
                    "u) {");
            b_.indent();
          }
          std::string sgOutExpr = "tenon_sgid";
          if (ps.splitK > 1u) {
            b_.line("const uint sg_out = tenon_sgid % " +
                    std::to_string(ps.activeSg) + "u;");
            b_.line("const uint sg_k = tenon_sgid / " +
                    std::to_string(ps.activeSg) + "u;");
            b_.line("const uint ks_base = sg_k * " +
                    std::to_string(kStepPerSg) + "u;");
            sgOutExpr = "sg_out";
          }
          b_.line("const uint sg_r0 = (" + sgOutExpr + " / " +
                  std::to_string(ps.sgN) + "u) * " +
                  std::to_string(ps.tm * 8u) + "u;");
          for (uint32_t kt = 0u; kt < kTiles; ++kt) {
            uint32_t ks = kt * 8u;
            std::string ksExpr =
                (ps.splitK == 1u)
                    ? (std::to_string(ks) + "u")
                    : (ks == 0u ? std::string("ks_base")
                                : ("(ks_base + " + std::to_string(ks) + "u)"));
            for (uint32_t i = 0u; i < ps.tm; ++i) {
              uint32_t qIdx = kt * ps.tm + i;
              std::string rOff =
                  (i == 0u) ? "sg_r0"
                            : ("(sg_r0 + " + std::to_string(i * 8u) + "u)");
              if (ps.aTransInSmem) {
                std::string rowMul =
                    (ps.splitK == 1u)
                        ? (std::to_string(ks * spec.aLdFull) + "u")
                        : (ksExpr + " * " + std::to_string(spec.aLdFull) + "u");
                b_.line("simdgroup_load(" + qfVar + "[" +
                        std::to_string(qIdx) + "], " + saPtr + " + " + rowMul +
                        " + " + rOff + ", " + std::to_string(spec.aLdFull) +
                        "ul, ulong2(0, 0), true);");
              } else {
                b_.line("simdgroup_load(" + qfVar + "[" +
                        std::to_string(qIdx) + "], " + saPtr + " + " + rOff +
                        " * " + std::to_string(spec.aLdFull) + "u + " + ksExpr +
                        ", " + std::to_string(spec.aLdFull) + "ul);");
              }
            }
          }
          if (guardSg) {
            b_.dedent();
            b_.line("}");
          }
          markTileSmemPending(0u, spec.aPreloadBytes);
          b_.dedent();
          b_.line("}");
          loopPreloadedLhs[spec.lhsVal] =
              PreloadedLhsInfo{qfVar, ps, kTiles};
        }
        invalidateTileSmemCache();
      }

      const auto *accPlans =
          forAccPlans_.count(forOp.getOperation())
              ? &forAccPlans_[forOp.getOperation()]
              : nullptr;
      std::vector<std::pair<std::string, Type>> iterTargets;
      std::vector<std::optional<SgmmFragInfo>> sgmmTargets(
          forOp.getNumResults());
      DenseMap<Operation *, std::pair<Value, Value>> localRowScaleMap;

      for (size_t i = 0; i < forOp.getNumResults(); ++i) {
        Type rTy = forOp.getResult(i).getType();
        if (accPlans && i < accPlans->size() && (*accPlans)[i].eligible) {
          const ForSgmmAccPlan &ap = (*accPlans)[i];
          b_.requireSimdgroupMatrix();
          std::string cfVar = freshVar("lcf");
          uint32_t nFrags = ap.plan.tm * ap.plan.tn;
          b_.line("simdgroup_float8x8 " + cfVar + "[" +
                  std::to_string(nFrags) + "];");
          b_.line("#pragma unroll");
          b_.line("for (uint w = 0u; w < " + std::to_string(nFrags) +
                  "u; ++w) " + cfVar +
                  "[w] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);");
          SgmmFragInfo fi{cfVar, ap.plan, /*inPlaceLoopAcc=*/true};
          sgmmTargets[i] = fi;
          iterTargets.emplace_back(cfVar, rTy);
          if (ap.isRowScaled) {
            localRowScaleMap[ap.scaleMulOp] = {
                forOp.getRegionIterArgs()[i], ap.rowScaleVec};
          }
        } else {
          std::string ivar = freshVar("lacc");
          declTileVar(rTy, ivar);
          assignValueToTarget(rTy, ivar, forOp.getInitArgs()[i], env,
                              inlineVals, rowBroadcastSrc, evalOk);
          if (!evalOk)
            return false;
          iterTargets.emplace_back(ivar, rTy);
        }
      }

      ensureTileSmemFree();
      std::string ivName = freshVar("iv");
      std::string ivTy = mlirElemTypeToMsl(forOp.getInductionVar().getType());
      b_.line("for (" + ivTy + " " + ivName + " = " +
              env.lookup(forOp.getLowerBound()) + "; " + ivName + " < " +
              env.lookup(forOp.getUpperBound()) + "; " + ivName + " += " +
              env.lookup(forOp.getStep()) + ") {");
      b_.indent();
      DenseMap<Value, std::string> loopEnv = env;
      DenseSet<Value> loopInline = inlineVals;
      DenseMap<Value, Value> loopRowBcast = rowBroadcastSrc;
      DenseMap<Value, SgmmFragInfo> loopSgmmFrags = sgmmFrags;
      loopEnv[forOp.getInductionVar()] = ivName;
      for (size_t i = 0; i < iterTargets.size(); ++i) {
        if (sgmmTargets[i].has_value())
          loopSgmmFrags[forOp.getRegionIterArgs()[i]] = *sgmmTargets[i];
        else
          loopEnv[forOp.getRegionIterArgs()[i]] = iterTargets[i].first;
      }
      cachedRowSmemVal_ = Value();
      invalidateTileSmemCache();
      rowSmemDirty_ = true;
      if (!emitBlock(*forOp.getBody(), loopEnv, loopInline, loopRowBcast,
                     loopSgmmFrags, loopPreloadedLhs, &iterTargets,
                     &sgmmTargets,
                     localRowScaleMap.empty() ? nullptr : &localRowScaleMap))
        return false;
      ensureTileSmemFree();
      b_.dedent();
      b_.line("}");
      cachedRowSmemVal_ = Value();
      invalidateTileSmemCache();

      for (size_t i = 0; i < iterTargets.size(); ++i) {
        if (sgmmTargets[i].has_value()) {
          Type rTy = forOp.getResult(i).getType();
          std::string outV = freshVar("lout");
          declTileVar(rTy, outV);
          materializeSgmmFrag(*sgmmTargets[i], rTy, outV, Value(), env,
                              inlineVals, rowBroadcastSrc, evalOk);
          if (!evalOk)
            return false;
          env[forOp.getResult(i)] = outV;
        } else {
          env[forOp.getResult(i)] = iterTargets[i].first;
        }
      }
      continue;
    }

    if (auto whileOp = mlir::dyn_cast<scf::WhileOp>(&op)) {
      cachedRowSmemVal_ = Value();
      invalidateTileSmemCache();
      ensureTileSmemFree();
      std::vector<std::pair<std::string, Type>> wTargets;
      for (size_t i = 0; i < whileOp.getNumResults(); ++i) {
        Type rTy = whileOp.getResult(i).getType();
        std::string wvar = freshVar("wacc");
        declTileVar(rTy, wvar);
        assignValueToTarget(rTy, wvar, whileOp.getInits()[i], env, inlineVals,
                            rowBroadcastSrc, evalOk);
        if (!evalOk)
          return false;
        wTargets.emplace_back(wvar, rTy);
      }
      b_.line("while (true) {");
      b_.indent();
      Block &beforeBlk = whileOp.getBefore().front();
      DenseMap<Value, std::string> befEnv = env;
      DenseSet<Value> befInline = inlineVals;
      DenseMap<Value, Value> befRowBcast = rowBroadcastSrc;
      DenseMap<Value, SgmmFragInfo> befSgmm = sgmmFrags;
      for (size_t i = 0; i < beforeBlk.getNumArguments(); ++i)
        befEnv[beforeBlk.getArgument(i)] = wTargets[i].first;
      auto condOp = mlir::cast<scf::ConditionOp>(beforeBlk.getTerminator());
      if (!emitBlock(beforeBlk, befEnv, befInline, befRowBcast, befSgmm,
                     preloadedLhs, nullptr, nullptr))
        return false;
      b_.line("if (!(" + befEnv.lookup(condOp.getCondition()) + ")) break;");
      Block &afterBlk = whileOp.getAfter().front();
      DenseMap<Value, std::string> aftEnv = env;
      DenseSet<Value> aftInline = inlineVals;
      DenseMap<Value, Value> aftRowBcast = rowBroadcastSrc;
      DenseMap<Value, SgmmFragInfo> aftSgmm = sgmmFrags;
      for (size_t i = 0; i < afterBlk.getNumArguments(); ++i) {
        Value passed = condOp.getArgs()[i];
        if (befInline.contains(passed) || befRowBcast.contains(passed)) {
          std::string mv = freshVar("wa");
          declTileVar(passed.getType(), mv);
          assignValueToTarget(passed.getType(), mv, passed, befEnv, befInline,
                              befRowBcast, evalOk);
          if (!evalOk)
            return false;
          aftEnv[afterBlk.getArgument(i)] = mv;
        } else {
          aftEnv[afterBlk.getArgument(i)] = befEnv.lookup(passed);
        }
      }
      if (!emitBlock(afterBlk, aftEnv, aftInline, aftRowBcast, aftSgmm,
                     preloadedLhs, &wTargets, nullptr))
        return false;
      ensureTileSmemFree();
      b_.dedent();
      b_.line("}");
      cachedRowSmemVal_ = Value();
      invalidateTileSmemCache();
      for (size_t i = 0; i < wTargets.size(); ++i)
        env[whileOp.getResult(i)] = wTargets[i].first;
      continue;
    }

    if (auto ifOp = mlir::dyn_cast<scf::IfOp>(&op)) {
      cachedRowSmemVal_ = Value();
      invalidateTileSmemCache();
      bool pendingBefore = tileSmemReadPending_;
      markTileSmemPendingAll(pendingBefore);
      std::vector<std::pair<std::string, Type>> resTargets;
      for (size_t i = 0; i < ifOp.getNumResults(); ++i) {
        Type rTy = ifOp.getResult(i).getType();
        std::string rvar = freshVar("ifr");
        declTileVar(rTy, rvar);
        resTargets.emplace_back(rvar, rTy);
      }
      b_.line("if (" + env.lookup(ifOp.getCondition()) + ") {");
      b_.indent();
      DenseMap<Value, std::string> thenEnv = env;
      DenseSet<Value> thenInline = inlineVals;
      DenseMap<Value, Value> thenRowBcast = rowBroadcastSrc;
      DenseMap<Value, SgmmFragInfo> thenSgmm = sgmmFrags;
      if (!emitBlock(ifOp.getThenRegion().front(), thenEnv, thenInline,
                     thenRowBcast, thenSgmm, preloadedLhs, &resTargets,
                     nullptr))
        return false;
      bool pendingThen = tileSmemReadPending_;
      b_.dedent();
      bool pendingElse = pendingBefore;
      if (!ifOp.getElseRegion().empty()) {
        b_.line("} else {");
        b_.indent();
        cachedRowSmemVal_ = Value();
        invalidateTileSmemCache();
        markTileSmemPendingAll(pendingBefore);
        DenseMap<Value, std::string> elseEnv = env;
        DenseSet<Value> elseInline = inlineVals;
        DenseMap<Value, Value> elseRowBcast = rowBroadcastSrc;
        DenseMap<Value, SgmmFragInfo> elseSgmm = sgmmFrags;
        if (!emitBlock(ifOp.getElseRegion().front(), elseEnv, elseInline,
                       elseRowBcast, elseSgmm, preloadedLhs, &resTargets,
                       nullptr))
          return false;
        pendingElse = tileSmemReadPending_;
        b_.dedent();
      }
      b_.line("}");
      cachedRowSmemVal_ = Value();
      invalidateTileSmemCache();
      markTileSmemPendingAll(pendingThen || pendingElse);
      for (size_t i = 0; i < resTargets.size(); ++i)
        env[ifOp.getResult(i)] = resTargets[i].first;
      continue;
    }

    // Generic arith / math / epilogue op
    if (op.getNumResults() == 1) {
      Value resVal = op.getResult(0);
      if (!isTensorValue(resVal)) {
        auto exprOpt = emitArithOrMathExpr(
            &op, [&](Value x) { return env.lookup(x); }, 1, b_, error_,
            fastMath_);
        if (!exprOpt)
          return false;
        std::string tyStr = mlirElemTypeToMsl(resVal.getType());
        std::string v = freshVar("sv");
        b_.line(tyStr + " " + v + " = " + *exprOpt + ";");
        env[resVal] = v;
        continue;
      }

      if (isInlineIndexCandidateOp(&op) && !shouldMaterializeDivRem(&op)) {
        TileLayout resL = layoutOf(resVal.getType());
        bool allowRowBcast = (resL.kind == TileLayoutKind::RowOwned2D ||
                              resL.kind == TileLayoutKind::RowOwned2DHalf);
        bool allInlineOrScalar = true;
        for (Value opnd : op.getOperands()) {
          if (!isTensorValue(opnd) || inlineVals.contains(opnd))
            continue;
          if (allowRowBcast && rowBroadcastSrc.contains(opnd) &&
              layoutOf(rowBroadcastSrc.lookup(opnd).getType()).dim0 ==
                  resL.dim0)
            continue;
          allInlineOrScalar = false;
          break;
        }
        if (allInlineOrScalar) {
          inlineVals.insert(resVal);
          continue;
        }
      }

      std::string v = freshVar("tv");
      declTileVar(resVal.getType(), v);
      emitLayoutLoop(resVal.getType(), [&](const LayoutElemCtx &ctx) {
        SmallVector<std::string, 4> opStrs;
        for (Value opnd : op.getOperands()) {
          opStrs.push_back(evalValueInCtx(opnd, ctx.coords, ctx, true, env,
                                          inlineVals, rowBroadcastSrc,
                                          evalOk));
          if (!evalOk)
            return false;
        }
        auto exprOpt = emitArithOrMathExprFromStrings(&op, opStrs, 1, b_,
                                                      error_, fastMath_);
        if (!exprOpt) {
          evalOk = false;
          return false;
        }
        b_.line(v + "[" + ctx.qExpr + "] = " + *exprOpt + ";");
        return true;
      });
      if (!evalOk)
        return false;
      env[resVal] = v;
    }
  }
  return evalOk;
}

} // namespace tenon::m1::detail::tile_pipeline

namespace tenon::m1::detail {

TranslateResult translateTilePipelineFunc(func::FuncOp funcOp,
                                          const CompileOptions &opts) {
  tile_pipeline::TilePipelineEmitter emitter(funcOp, opts);
  return emitter.run();
}

} // namespace tenon::m1::detail
