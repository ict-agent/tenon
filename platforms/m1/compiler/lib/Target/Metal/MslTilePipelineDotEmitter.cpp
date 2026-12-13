#include "MslTilePipelineInternal.hpp"

#include <algorithm>
#include <unordered_map>

using namespace mlir;
using namespace mlir::tenon::hl;

namespace tenon::m1::detail::tile_pipeline {

bool TilePipelineEmitter::emitStageMatrixToSmem(
    Value matVal, bool isTransStorage, uint32_t rowStartStep,
    uint32_t colStartStep, const std::string &r0Var,
    const std::string &c0Var, bool loopR, bool loopC, uint32_t ld,
    const std::string &dstSmem, const std::string &stgTy,
    const DenseMap<Value, std::string> &env,
    const DenseSet<Value> &inlineVals,
    const DenseMap<Value, Value> &rowBroadcastSrc, MaskProof proof,
    bool transposeWrite) {
  (void)isTransStorage;
  auto mTy = mlir::cast<RankedTensorType>(matVal.getType());
  int64_t R = mTy.getDimSize(0), C = mTy.getDimSize(1);
  Type elemTy = mTy.getElementType();
  bool evalOk = true;

  // Fast path 1: Fused single-use GMEM LoadOp -> SMEM with vec4 loads!
  if (auto ldOp = matVal.getDefiningOp<LoadOp>();
      ldOp && fusedDotLoads_.contains(ldOp.getOperation()) && !loopR &&
      !loopC) {
    std::string base = env.lookup(ldOp.getBase());
    RowContig2DInfo ci;
    if (!ablation_.disableVec4Stage && (C % 4) == 0 &&
        (transposeWrite || (ld % 2) == 0) &&
        analyzeRowContig2D(ldOp.getOffset(), ldOp.getMask(), ldOp.getOther(),
                           elemTy, env, inlineVals, rowBroadcastSrc,
                           /*allowRowBroadcastInRowExpr=*/false, ci)) {
      ++statVec4Stages_;
      int64_t totalVecs = (R * C) / 4;
      int64_t qVecs =
          (totalVecs + static_cast<int64_t>(tgThreads_) - 1) / tgThreads_;
      bool exact = (totalVecs == qVecs * static_cast<int64_t>(tgThreads_));
      std::string srcV4 = mlirElemTypeToMsl(elemTy) + "4";
      std::string pV4 = "packed_" + srcV4;
      std::string stgV4 = stgTy + "4";
      std::string qV = freshVar("qv");
      if (qVecs <= 32)
        b_.line("#pragma unroll");
      b_.line("for (uint " + qV + " = 0u; " + qV + " < " +
              std::to_string(qVecs) + "u; ++" + qV + ") {");
      b_.indent();
      std::string vlV = freshVar("vl");
      b_.line("const uint " + vlV + " = tenon_tid + " + qV + " * " +
              std::to_string(tgThreads_) + "u;");
      if (!exact) {
        b_.line("if (" + vlV + " < " + std::to_string(totalVecs) + "u) {");
        b_.indent();
      }
      std::string rV = freshVar("sr"), cV = freshVar("sc");
      int64_t vecsPerRow = C / 4;
      b_.line("const uint " + rV + " = " + vlV + " / " +
              std::to_string(vecsPerRow) + "u;");
      b_.line("const uint " + cV + " = (" + vlV + " % " +
              std::to_string(vecsPerRow) + "u) * 4u;");
      std::string rBaseV = freshVar("rb");
      b_.line("const long " + rBaseV + " = long(" + ci.rowBaseFn(rV, "0u") +
              ");");
      std::string rmCond = ci.hasRowMask ? ci.rowMaskFn(rV, "0u") : "";
      std::string cmCond = buildColVecGuard(ci, cV, 4);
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
                             ? ("long(" + cV + ")")
                             : ("long(int(" + cV + ") + " +
                                std::to_string(ci.colConst) + ")");
      std::string vecLoad =
          srcV4 + "(*(device const " + pV4 + "*)(" + base + " + " + rBaseV +
          " + " + cOff + "))";
      std::string stgVal =
          (stgV4 == srcV4) ? vecLoad : (stgV4 + "(" + vecLoad + ")");
      std::string zeroVec = stgV4 + "(" + stgTy + "(" + ci.otherExpr + "))";
      auto emitVecStore = [&](const std::string &valExpr) {
        if (!transposeWrite) {
          if ((ld % 4u) == 0u) {
            b_.line("*(threadgroup " + stgV4 + "*)(" + dstSmem + " + " + rV +
                    " * " + std::to_string(ld) + "u + " + cV + ") = " +
                    valExpr + ";");
          } else {
            std::string tv = freshVar("tv"), to = freshVar("to");
            b_.line("const " + stgV4 + " " + tv + " = " + valExpr + ";");
            b_.line("const uint " + to + " = " + rV + " * " +
                    std::to_string(ld) + "u + " + cV + ";");
            b_.line("*(threadgroup " + stgTy + "2*)(" + dstSmem + " + " + to +
                    ") = " + tv + ".xy;");
            b_.line("*(threadgroup " + stgTy + "2*)(" + dstSmem + " + " + to +
                    " + 2u) = " + tv + ".zw;");
          }
        } else {
          std::string tv = freshVar("tv");
          b_.line("const " + stgV4 + " " + tv + " = " + valExpr + ";");
          b_.line(dstSmem + "[(" + cV + " + 0u) * " + std::to_string(ld) +
                  "u + " + rV + "] = " + tv + ".x;");
          b_.line(dstSmem + "[(" + cV + " + 1u) * " + std::to_string(ld) +
                  "u + " + rV + "] = " + tv + ".y;");
          b_.line(dstSmem + "[(" + cV + " + 2u) * " + std::to_string(ld) +
                  "u + " + rV + "] = " + tv + ".z;");
          b_.line(dstSmem + "[(" + cV + " + 3u) * " + std::to_string(ld) +
                  "u + " + rV + "] = " + tv + ".w;");
        }
      };

      bool rowsOnly = (proof == MaskProof::Cols);
      if (proof == MaskProof::All || fullFast.empty() ||
          (rowsOnly && rmCond.empty())) {
        emitVecStore(stgVal);
      } else if (rowsOnly) {
        b_.line("if (" + rmCond + ") {");
        b_.indent();
        emitVecStore(stgVal);
        b_.dedent();
        b_.line("} else {");
        b_.indent();
        emitVecStore(zeroVec);
        b_.dedent();
        b_.line("}");
      } else {
        b_.line("if (" + fullFast + ") {");
        b_.indent();
        emitVecStore(stgVal);
        b_.dedent();
        b_.line("} else {");
        b_.indent();
        if (!rmCond.empty()) {
          b_.line("if (!(" + rmCond + ")) {");
          b_.indent();
          emitVecStore(zeroVec);
          b_.dedent();
          b_.line("} else {");
          b_.indent();
        }
        std::string kV = freshVar("k");
        b_.line("#pragma unroll");
        b_.line("for (uint " + kV + " = 0u; " + kV + " < 4u; ++" + kV +
                ") {");
        b_.indent();
        std::string ce = "(" + cV + " + " + kV + ")";
        std::string elemG = buildColElemGuard(ci, ce);
        std::string elemOff =
            ci.colStrideIsOne
                ? (rBaseV + " + long(int(" + ce + ") + " +
                   std::to_string(ci.colConst) + ")")
                : (rBaseV + " + long(int(" + ce + ") + " +
                   std::to_string(ci.colConst) + ") * long(" +
                   ci.colStrideExpr + ")");
        std::string elemRd =
            elemG.empty()
                ? (stgTy + "(" + base + "[" + elemOff + "])")
                : ("(" + elemG + " ? " + stgTy + "(" + base + "[" + elemOff +
                   "]) : " + stgTy + "(" + ci.otherExpr + "))");
        std::string dstIdx = transposeWrite
                                 ? (ce + " * " + std::to_string(ld) + "u + " + rV)
                                 : (rV + " * " + std::to_string(ld) + "u + " + ce);
        b_.line(dstSmem + "[" + dstIdx + "] = " + elemRd + ";");
        b_.dedent();
        b_.line("}");
        if (!rmCond.empty()) {
          b_.dedent();
          b_.line("}");
        }
        b_.dedent();
        b_.line("}");
      }
      if (!exact) {
        b_.dedent();
        b_.line("}");
      }
      b_.dedent();
      b_.line("}");
      return true;
    }

    // Fast path 1b: RowOwned2D direct GMEM->SMEM vec load (handles
    // rowBroadcastSrc like phys_page[:, None] in paged attention).
    TileLayout lTl = layoutOf(mTy);
    RowContig2DInfo ciRb;
    if (lTl.kind == TileLayoutKind::RowOwned2D && lTl.vecC >= 2 &&
        (ld % lTl.vecC) == 0 &&
        analyzeRowContig2D(ldOp.getOffset(), ldOp.getMask(), ldOp.getOther(),
                           elemTy, env, inlineVals, rowBroadcastSrc,
                           /*allowRowBroadcastInRowExpr=*/true, ciRb)) {
      std::string srcV = mlirElemTypeToMsl(elemTy) + std::to_string(lTl.vecC);
      std::string pV = "packed_" + srcV;
      std::string stgV = stgTy + std::to_string(lTl.vecC);
      int64_t nGroups = lTl.colsPerLane / lTl.vecC;
      std::string irV = freshVar("ir");
      b_.line("#pragma unroll");
      b_.line("for (uint " + irV + " = 0u; " + irV + " < " +
              std::to_string(lTl.rowsPerSg) + "u; ++" + irV + ") {");
      b_.indent();
      std::string rV = freshVar("sr");
      b_.line("const uint " + rV + " = tenon_sgid + " + irV + " * " +
              std::to_string(numSg_) + "u;");
      std::string rBaseV = freshVar("rb");
      b_.line("const long " + rBaseV + " = long(" + ciRb.rowBaseFn(rV, irV) +
              ");");
      std::string rmCond = ciRb.hasRowMask ? ciRb.rowMaskFn(rV, irV) : "";
      for (int64_t g = 0; g < nGroups; ++g) {
        std::string cV = freshVar("sc");
        if (g == 0)
          b_.line("const uint " + cV + " = tenon_lane * " +
                  std::to_string(lTl.vecC) + "u;");
        else
          b_.line("const uint " + cV + " = " +
                  std::to_string(g * 32 * lTl.vecC) + "u + tenon_lane * " +
                  std::to_string(lTl.vecC) + "u;");
        std::string cmCond = buildColVecGuard(ciRb, cV, lTl.vecC);
        std::string fullFast;
        if (!ciRb.colStrideIsOne)
          fullFast = "(" + ciRb.colStrideExpr + " == 1)";
        if (!rmCond.empty())
          fullFast = fullFast.empty()
                         ? rmCond
                         : ("(" + fullFast + " && " + rmCond + ")");
        if (!cmCond.empty())
          fullFast = fullFast.empty()
                         ? cmCond
                         : ("(" + fullFast + " && " + cmCond + ")");
        std::string cOff = (ciRb.colConst == 0)
                               ? ("long(" + cV + ")")
                               : ("long(int(" + cV + ") + " +
                                  std::to_string(ciRb.colConst) + ")");
        std::string vecLoad =
            srcV + "(*(device const " + pV + "*)(" + base + " + " + rBaseV +
            " + " + cOff + "))";
        std::string stgVal =
            (stgV == srcV) ? vecLoad : (stgV + "(" + vecLoad + ")");
        std::string smDst = "*(threadgroup " + stgV + "*)(" + dstSmem +
                            " + " + rV + " * " + std::to_string(ld) + "u + " +
                            cV + ")";
        if (fullFast.empty()) {
          b_.line(smDst + " = " + stgVal + ";");
        } else {
          b_.line("if (" + fullFast + ") {");
          b_.indent();
          b_.line(smDst + " = " + stgVal + ";");
          b_.dedent();
          b_.line("} else {");
          b_.indent();
          if (!rmCond.empty()) {
            b_.line("if (!(" + rmCond + ")) {");
            b_.indent();
            b_.line(smDst + " = " + stgV + "(" + stgTy + "(" +
                    ciRb.otherExpr + "));");
            b_.dedent();
            b_.line("} else {");
            b_.indent();
          }
          for (int64_t k = 0; k < lTl.vecC; ++k) {
            std::string ce = "(" + cV + " + " + std::to_string(k) + "u)";
            std::string elemG = buildColElemGuard(ciRb, ce);
            std::string elemOff =
                ciRb.colStrideIsOne
                    ? (rBaseV + " + long(int(" + ce + ") + " +
                       std::to_string(ciRb.colConst) + ")")
                    : (rBaseV + " + long(int(" + ce + ") + " +
                       std::to_string(ciRb.colConst) + ") * long(" +
                       ciRb.colStrideExpr + ")");
            std::string elemRd =
                elemG.empty()
                    ? (stgTy + "(" + base + "[" + elemOff + "])")
                    : ("(" + elemG + " ? " + stgTy + "(" + base + "[" +
                       elemOff + "]) : " + stgTy + "(" + ciRb.otherExpr +
                       "))");
            b_.line(dstSmem + "[" + rV + " * " + std::to_string(ld) + "u + " +
                    ce + "] = " + elemRd + ";");
          }
          if (!rmCond.empty()) {
            b_.dedent();
            b_.line("}");
          }
          b_.dedent();
          b_.line("}");
        }
      }
      b_.dedent();
      b_.line("}");
      return true;
    }

    // General fused scalar GMEM->SMEM fallback.
    emitLayoutLoop(mTy, [&](const LayoutElemCtx &ctx) {
      std::string off =
          evalValueInCtx(ldOp.getOffset(), ctx.coords, ctx, true, env,
                         inlineVals, rowBroadcastSrc, evalOk);
      std::string valE;
      if (ldOp.getMask()) {
        std::string m = evalValueInCtx(ldOp.getMask(), ctx.coords, ctx, true,
                                       env, inlineVals, rowBroadcastSrc,
                                       evalOk);
        std::string oth =
            ldOp.getOther()
                ? evalValueInCtx(ldOp.getOther(), ctx.coords, ctx, true, env,
                                 inlineVals, rowBroadcastSrc, evalOk)
                : (mlirElemTypeToMsl(elemTy) + "(0)");
        valE = "((" + m + ") ? " + base + "[" + off + "] : " + oth + ")";
      } else {
        valE = base + "[" + off + "]";
      }
      std::string idx = toUintExpr(ctx.coords[0]) + " * " +
                        std::to_string(ld) + "u + " +
                        toUintExpr(ctx.coords[1]);
      b_.line(dstSmem + "[" + idx + "] = " + stgTy + "(" + valE + ");");
      return true;
    });
    return evalOk;
  }

  // Fast path 2: RowOwned2D register tile with vecC >= 2 -> contiguous SMEM
  // vector stores (e.g. qn0..qn3, c0..c3, hoisted q_tile)!
  TileLayout tl = layoutOf(mTy);
  if (!ablation_.disableVec4Stage && !inlineVals.contains(matVal) &&
      !rowBroadcastSrc.contains(matVal) &&
      tl.kind == TileLayoutKind::RowOwned2D && tl.vecC >= 2 &&
      (ld % tl.vecC) == 0 && !loopR && !loopC) {
    ++statVec4Stages_;
    std::string srcVar = env.lookup(matVal);
    std::string stgV = stgTy + std::to_string(tl.vecC);
    std::string irV = freshVar("ir");
    b_.line("#pragma unroll");
    b_.line("for (uint " + irV + " = 0u; " + irV + " < " +
            std::to_string(tl.rowsPerSg) + "u; ++" + irV + ") {");
    b_.indent();
    std::string rowV = freshVar("sr");
    b_.line("const uint " + rowV + " = tenon_sgid + " + irV + " * " +
            std::to_string(numSg_) + "u;");
    int64_t nGroups = tl.colsPerLane / tl.vecC;
    for (int64_t g = 0; g < nGroups; ++g) {
      std::string colE =
          (g == 0) ? ("tenon_lane * " + std::to_string(tl.vecC) + "u")
                   : ("(" + std::to_string(g * 32 * tl.vecC) +
                      "u + tenon_lane * " + std::to_string(tl.vecC) + "u)");
      std::string ctor = stgV + "(";
      for (int64_t k = 0; k < tl.vecC; ++k) {
        if (k > 0)
          ctor += ", ";
        int64_t icOff = g * tl.vecC + k;
        std::string qE = "(" + irV + " * " + std::to_string(tl.colsPerLane) +
                         "u + " + std::to_string(icOff) + "u)";
        ctor += stgTy + "(" + srcVar + "[" + qE + "])";
      }
      ctor += ")";
      b_.line("*(threadgroup " + stgV + "*)(" + dstSmem + " + " + rowV +
              " * " + std::to_string(ld) + "u + " + colE + ") = " + ctor +
              ";");
    }
    b_.dedent();
    b_.line("}");
    return true;
  }

  // General staging loop (handles tiled loopR / loopC & arbitrary layouts).
  emitLayoutLoop(mTy, [&](const LayoutElemCtx &ctx) {
    std::string rE = toUintExpr(ctx.coords[0]);
    std::string cE = toUintExpr(ctx.coords[1]);
    std::string vE = evalValueInCtx(matVal, ctx.coords, ctx, true, env,
                                    inlineVals, rowBroadcastSrc, evalOk);
    std::string cond;
    if (loopR)
      cond = "(" + rE + " >= " + r0Var + " && " + rE + " < " + r0Var +
             " + " + std::to_string(rowStartStep) + "u)";
    if (loopC) {
      std::string cc = "(" + cE + " >= " + c0Var + " && " + cE + " < " +
                       c0Var + " + " + std::to_string(colStartStep) + "u)";
      cond = cond.empty() ? cc : ("(" + cond + " && " + cc + ")");
    }
    std::string idx =
        "(" + (loopR ? ("(" + rE + " - " + r0Var + ")") : rE) + ") * " +
        std::to_string(ld) + "u + (" +
        (loopC ? ("(" + cE + " - " + c0Var + ")") : cE) + ")";
    std::string stStmt = dstSmem + "[" + idx + "] = " + stgTy + "(" + vE + ");";
    b_.line(cond.empty() ? stStmt : ("if (" + cond + ") " + stStmt));
    return true;
  });
  return evalOk;
}

bool TilePipelineEmitter::emitPrefetchLoadFromGmem(
    LoadOp ldOp, uint32_t ld, const std::string &stgTy,
    const DenseMap<Value, std::string> &env,
    const DenseSet<Value> &inlineVals,
    const DenseMap<Value, Value> &rowBroadcastSrc, PrefetchPlan &pf,
    MaskProof proof, bool transposeWrite) {
  auto mTy = mlir::cast<RankedTensorType>(ldOp.getResult().getType());
  int64_t R = mTy.getDimSize(0), C = mTy.getDimSize(1);
  Type elemTy = mTy.getElementType();
  std::string base = env.lookup(ldOp.getBase());
  pf.matTy = mTy;
  pf.stgTy = stgTy;
  pf.R = R;
  pf.C = C;
  pf.ld = ld;
  pf.transposeWrite = transposeWrite;
  pf.regVar = freshVar("pf");

  RowContig2DInfo ci;
  if ((C % 4) == 0 && (transposeWrite || (ld % 2) == 0) &&
      analyzeRowContig2D(ldOp.getOffset(), ldOp.getMask(), ldOp.getOther(),
                         elemTy, env, inlineVals, rowBroadcastSrc,
                         /*allowRowBroadcastInRowExpr=*/false, ci)) {
    int64_t totalVecs = (R * C) / 4;
    int64_t qVecs =
        (totalVecs + static_cast<int64_t>(tgThreads_) - 1) / tgThreads_;
    bool exact = (totalVecs == qVecs * static_cast<int64_t>(tgThreads_));
    std::string srcV4 = mlirElemTypeToMsl(elemTy) + "4";
    std::string pV4 = "packed_" + srcV4;
    std::string stgV4 = stgTy + "4";
    pf.isVec4 = true;
    pf.stgV4 = stgV4;
    pf.qVecs = qVecs;
    pf.totalVecs = totalVecs;
    pf.exact = exact;

    b_.line(stgV4 + " " + pf.regVar + "[" + std::to_string(qVecs) + "];");
    std::string qV = freshVar("qv");
    if (qVecs <= 32)
      b_.line("#pragma unroll");
    b_.line("for (uint " + qV + " = 0u; " + qV + " < " +
            std::to_string(qVecs) + "u; ++" + qV + ") {");
    b_.indent();
    std::string vlV = freshVar("vl");
    b_.line("const uint " + vlV + " = tenon_tid + " + qV + " * " +
            std::to_string(tgThreads_) + "u;");
    if (!exact) {
      b_.line("if (" + vlV + " < " + std::to_string(totalVecs) + "u) {");
      b_.indent();
    }
    int64_t vecsPerRow = C / 4;
    std::string rV = freshVar("sr"), cV = freshVar("sc");
    b_.line("const uint " + rV + " = " + vlV + " / " +
            std::to_string(vecsPerRow) + "u;");
    b_.line("const uint " + cV + " = (" + vlV + " % " +
            std::to_string(vecsPerRow) + "u) * 4u;");
    std::string rBaseV = freshVar("rb");
    b_.line("const long " + rBaseV + " = long(" + ci.rowBaseFn(rV, "0u") +
            ");");
    std::string rmCond = ci.hasRowMask ? ci.rowMaskFn(rV, "0u") : "";
    std::string cmCond = buildColVecGuard(ci, cV, 4);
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
                           ? ("long(" + cV + ")")
                           : ("long(int(" + cV + ") + " +
                              std::to_string(ci.colConst) + ")");
    std::string vecLoad = srcV4 + "(*(device const " + pV4 + "*)(" + base +
                          " + " + rBaseV + " + " + cOff + "))";
    std::string stgVal =
        (stgV4 == srcV4) ? vecLoad : (stgV4 + "(" + vecLoad + ")");
    bool rowsOnly = (proof == MaskProof::Cols);
    if (proof == MaskProof::All || fullFast.empty() ||
        (rowsOnly && rmCond.empty())) {
      b_.line(pf.regVar + "[" + qV + "] = " + stgVal + ";");
    } else if (rowsOnly) {
      b_.line("if (" + rmCond + ") " + pf.regVar + "[" + qV + "] = " + stgVal +
              ";");
      b_.line("else " + pf.regVar + "[" + qV + "] = " + stgV4 + "(" + stgTy +
              "(" + ci.otherExpr + "));");
    } else {
      b_.line("if (" + fullFast + ") {");
      b_.indent();
      b_.line(pf.regVar + "[" + qV + "] = " + stgVal + ";");
      b_.dedent();
      b_.line("} else {");
      b_.indent();
      if (!rmCond.empty()) {
        b_.line("if (!(" + rmCond + ")) {");
        b_.indent();
        b_.line(pf.regVar + "[" + qV + "] = " + stgV4 + "(" + stgTy + "(" +
                ci.otherExpr + "));");
        b_.dedent();
        b_.line("} else {");
        b_.indent();
      }
      std::string tmpS = freshVar("ts");
      b_.line(stgTy + " " + tmpS + "[4];");
      std::string kV = freshVar("k");
      b_.line("#pragma unroll");
      b_.line("for (uint " + kV + " = 0u; " + kV + " < 4u; ++" + kV + ") {");
      b_.indent();
      std::string ce = "(" + cV + " + " + kV + ")";
      std::string elemG = buildColElemGuard(ci, ce);
      std::string elemOff =
          ci.colStrideIsOne
              ? (rBaseV + " + long(int(" + ce + ") + " +
                 std::to_string(ci.colConst) + ")")
              : (rBaseV + " + long(int(" + ce + ") + " +
                 std::to_string(ci.colConst) + ") * long(" +
                 ci.colStrideExpr + ")");
      std::string elemRd =
          elemG.empty()
              ? (stgTy + "(" + base + "[" + elemOff + "])")
              : ("(" + elemG + " ? " + stgTy + "(" + base + "[" + elemOff +
                 "]) : " + stgTy + "(" + ci.otherExpr + "))");
      b_.line(tmpS + "[" + kV + "] = " + elemRd + ";");
      b_.dedent();
      b_.line("}");
      b_.line(pf.regVar + "[" + qV + "] = " + stgV4 + "(" + tmpS + "[0], " +
              tmpS + "[1], " + tmpS + "[2], " + tmpS + "[3]);");
      if (!rmCond.empty()) {
        b_.dedent();
        b_.line("}");
      }
      b_.dedent();
      b_.line("}");
    }
    if (!exact) {
      b_.dedent();
      b_.line("}");
    }
    b_.dedent();
    b_.line("}");
    return true;
  }

  // General layout-based GMEM -> prefetch register load (e.g., Conv2D x_tile).
  TileLayout tl = layoutOf(mTy);
  pf.isVec4 = false;
  b_.line(stgTy + " " + pf.regVar + "[" + std::to_string(tl.qCnt) + "];");
  bool evalOk = true;
  emitLayoutLoop(mTy, [&](const LayoutElemCtx &ctx) {
    std::string off =
        evalValueInCtx(ldOp.getOffset(), ctx.coords, ctx, true, env,
                       inlineVals, rowBroadcastSrc, evalOk);
    std::string valE;
    if (ldOp.getMask()) {
      std::string m = evalValueInCtx(ldOp.getMask(), ctx.coords, ctx, true,
                                     env, inlineVals, rowBroadcastSrc,
                                     evalOk);
      std::string oth =
          ldOp.getOther()
              ? evalValueInCtx(ldOp.getOther(), ctx.coords, ctx, true, env,
                               inlineVals, rowBroadcastSrc, evalOk)
              : (mlirElemTypeToMsl(elemTy) + "(0)");
      valE = "((" + m + ") ? " + base + "[" + off + "] : " + oth + ")";
    } else {
      valE = base + "[" + off + "]";
    }
    b_.line(pf.regVar + "[" + ctx.qExpr + "] = " + stgTy + "(" + valE + ");");
    return true;
  });
  return evalOk;
}

void TilePipelineEmitter::emitPrefetchStoreToSmem(const PrefetchPlan &pf,
                             const std::string &dstSmem) {
  if (pf.isVec4) {
    int64_t vecsPerRow = pf.C / 4;
    std::string qV = freshVar("qs");
    if (pf.qVecs <= 32)
      b_.line("#pragma unroll");
    b_.line("for (uint " + qV + " = 0u; " + qV + " < " +
            std::to_string(pf.qVecs) + "u; ++" + qV + ") {");
    b_.indent();
    std::string vlV = freshVar("vl");
    b_.line("const uint " + vlV + " = tenon_tid + " + qV + " * " +
            std::to_string(tgThreads_) + "u;");
    if (!pf.exact) {
      b_.line("if (" + vlV + " < " + std::to_string(pf.totalVecs) + "u) {");
      b_.indent();
    }
    std::string rV = freshVar("sr"), cV = freshVar("sc");
    b_.line("const uint " + rV + " = " + vlV + " / " +
            std::to_string(vecsPerRow) + "u;");
    b_.line("const uint " + cV + " = (" + vlV + " % " +
            std::to_string(vecsPerRow) + "u) * 4u;");
    if (!pf.transposeWrite) {
      if ((pf.ld % 4u) == 0u) {
        b_.line("*(threadgroup " + pf.stgV4 + "*)(" + dstSmem + " + " + rV +
                " * " + std::to_string(pf.ld) + "u + " + cV + ") = " +
                pf.regVar + "[" + qV + "];");
      } else {
        std::string to = freshVar("to");
        b_.line("const uint " + to + " = " + rV + " * " +
                std::to_string(pf.ld) + "u + " + cV + ";");
        b_.line("*(threadgroup " + pf.stgTy + "2*)(" + dstSmem + " + " + to +
                ") = " + pf.regVar + "[" + qV + "].xy;");
        b_.line("*(threadgroup " + pf.stgTy + "2*)(" + dstSmem + " + " + to +
                " + 2u) = " + pf.regVar + "[" + qV + "].zw;");
      }
    } else {
      b_.line(dstSmem + "[(" + cV + " + 0u) * " + std::to_string(pf.ld) +
              "u + " + rV + "] = " + pf.regVar + "[" + qV + "].x;");
      b_.line(dstSmem + "[(" + cV + " + 1u) * " + std::to_string(pf.ld) +
              "u + " + rV + "] = " + pf.regVar + "[" + qV + "].y;");
      b_.line(dstSmem + "[(" + cV + " + 2u) * " + std::to_string(pf.ld) +
              "u + " + rV + "] = " + pf.regVar + "[" + qV + "].z;");
      b_.line(dstSmem + "[(" + cV + " + 3u) * " + std::to_string(pf.ld) +
              "u + " + rV + "] = " + pf.regVar + "[" + qV + "].w;");
    }
    if (!pf.exact) {
      b_.dedent();
      b_.line("}");
    }
    b_.dedent();
    b_.line("}");
    return;
  }
  emitLayoutLoop(pf.matTy, [&](const LayoutElemCtx &ctx) {
    std::string idx = toUintExpr(ctx.coords[0]) + " * " +
                      std::to_string(pf.ld) + "u + " +
                      toUintExpr(ctx.coords[1]);
    b_.line(dstSmem + "[" + idx + "] = " + pf.regVar + "[" + ctx.qExpr +
            "];");
    return true;
  });
}

void TilePipelineEmitter::emitSgmm2DMmaStep(const SgmmStepPlan &sp, const std::string &cfVar,
                       const std::string &saPtr, const std::string &sbPtr,
                       const PreloadedLhsInfo *preLhs,
                       uint32_t k0Const) {
  if (sp.aTransInSmem || sp.bTransInSmem)
    ++statHwTransDots_;
  if (sp.splitK > 1u)
    ++statSplitKDots_;
  std::string fragTy =
      sp.mmaF16 ? "simdgroup_half8x8" : "simdgroup_float8x8";
  uint32_t totalActiveSg = sp.activeSg * sp.splitK;
  bool guardSg = (totalActiveSg > 0u && totalActiveSg < numSg_);
  if (guardSg) {
    b_.line("if (tenon_sgid < " + std::to_string(totalActiveSg) + "u) {");
    b_.indent();
  } else {
    b_.line("{");
    b_.indent();
  }
  std::string sgOutExpr = "tenon_sgid";
  if (sp.splitK > 1u) {
    b_.line("const uint sg_out = tenon_sgid % " + std::to_string(sp.activeSg) +
            "u;");
    b_.line("const uint sg_k = tenon_sgid / " + std::to_string(sp.activeSg) +
            "u;");
    sgOutExpr = "sg_out";
  }
  b_.line("const uint sg_r0 = (" + sgOutExpr + " / " + std::to_string(sp.sgN) +
          "u) * " + std::to_string(sp.tm * 8u) + "u;");
  b_.line("const uint sg_c0 = (" + sgOutExpr + " % " + std::to_string(sp.sgN) +
          "u) * " + std::to_string(sp.tn * 8u) + "u;");
  uint32_t kStepPerSg = sp.kStep / sp.splitK;
  if (sp.useMma2 && !preLhs && !sp.mmaF16 && !sp.aTransInSmem &&
      !sp.bTransInSmem && sp.splitK == 1u && (sp.kStep % 8u) == 0u) {
    b_.requireMma2F32();
    b_.line("const uint sa_rd = (sg_r0 + tenon_fr) * " +
            std::to_string(sp.aLd) + "u + tenon_fc;");
    b_.line("const uint sb_rd = tenon_fr * " + std::to_string(sp.bLd) +
            "u + sg_c0 + tenon_fc;");
    for (uint32_t j = 0; j < sp.tn; ++j) {
      b_.line("float2 fb_" + std::to_string(j) +
              " = *(threadgroup const float2*)(" + sbPtr + " + sb_rd + " +
              std::to_string(j * 8u) + "u);");
    }
    b_.line("float2 fa_c = *(threadgroup const float2*)(" + saPtr +
            " + sa_rd), fa_n;");
    uint32_t nks = sp.kStep / 8u;
    for (uint32_t ks = 0u; ks < nks; ++ks) {
      uint32_t koff = ks * 8u;
      for (uint32_t i = 0u; i < sp.tm; ++i) {
        if (i + 1u < sp.tm) {
          b_.line("fa_n = *(threadgroup const float2*)(" + saPtr +
                  " + sa_rd + " + std::to_string((i + 1u) * 8u * sp.aLd + koff) +
                  "u);");
        } else if (ks + 1u < nks) {
          b_.line("fa_n = *(threadgroup const float2*)(" + saPtr +
                  " + sa_rd + " + std::to_string((ks + 1u) * 8u) + "u);");
        }
        for (uint32_t j = 0u; j < sp.tn; ++j) {
          uint32_t idx = i * sp.tn + j;
          b_.line(cfVar + "[" + std::to_string(idx) +
                  "] = tenon_mma2_f32(fa_c, fb_" + std::to_string(j) + ", " +
                  cfVar + "[" + std::to_string(idx) + "]);");
          if (ks + 1u < nks && i + 1u == sp.tm) {
            b_.line("fb_" + std::to_string(j) +
                    " = *(threadgroup const float2*)(" + sbPtr + " + sb_rd + " +
                    std::to_string((ks + 1u) * 8u * sp.bLd + j * 8u) + "u);");
          }
        }
        if (i + 1u < sp.tm || ks + 1u < nks)
          b_.line("fa_c = fa_n;");
      }
    }
  } else if (preLhs) {
    // C++ compile-time unroll guarantees constant literal indices into
    // preloaded `simdgroup_matrix` register array (zero stack spilling).
    if (sp.splitK > 1u) {
      b_.line("const uint ks_base = sg_k * " + std::to_string(kStepPerSg) +
              "u;");
    }
    for (uint32_t ks = 0u; ks < kStepPerSg; ks += 8u) {
      uint32_t kt = (k0Const / sp.splitK + ks) / 8u;
      std::string ksExpr =
          (sp.splitK == 1u)
              ? (std::to_string(ks) + "u")
              : (ks == 0u ? std::string("ks_base")
                          : ("(ks_base + " + std::to_string(ks) + "u)"));
      b_.line("{");
      b_.indent();
      b_.line(fragTy + " fb[" + std::to_string(sp.tn) + "];");
      for (uint32_t j = 0; j < sp.tn; ++j) {
        std::string cOff =
            (j == 0u) ? "sg_c0" : ("(sg_c0 + " + std::to_string(j * 8u) + "u)");
        if (sp.bTransInSmem) {
          b_.line("simdgroup_load(fb[" + std::to_string(j) + "], " + sbPtr +
                  " + " + cOff + " * " + std::to_string(sp.bLd) + "u + " +
                  ksExpr + ", " + std::to_string(sp.bLd) +
                  "ul, ulong2(0, 0), true);");
        } else {
          std::string rowMul =
              (sp.splitK == 1u)
                  ? (std::to_string(ks * sp.bLd) + "u")
                  : (ksExpr + " * " + std::to_string(sp.bLd) + "u");
          b_.line("simdgroup_load(fb[" + std::to_string(j) + "], " + sbPtr +
                  " + " + rowMul + " + " + cOff + ", " +
                  std::to_string(sp.bLd) + "ul);");
        }
      }
      for (uint32_t i = 0; i < sp.tm; ++i) {
        uint32_t qIdx = kt * sp.tm + i;
        for (uint32_t j = 0; j < sp.tn; ++j) {
          uint32_t idx = i * sp.tn + j;
          b_.line("simdgroup_multiply_accumulate(" + cfVar + "[" +
                  std::to_string(idx) + "], " + preLhs->varName + "[" +
                  std::to_string(qIdx) + "], fb[" + std::to_string(j) +
                  "], " + cfVar + "[" + std::to_string(idx) + "]);");
        }
      }
      b_.dedent();
      b_.line("}");
    }
  } else {
    if (sp.splitK > 1u) {
      b_.line("const uint ks_beg = sg_k * " + std::to_string(kStepPerSg) +
              "u;");
    }
    if (kStepPerSg <= 64u)
      b_.line("#pragma unroll");
    if (sp.splitK > 1u) {
      b_.line("for (uint ksl = 0u; ksl < " + std::to_string(kStepPerSg) +
              "u; ksl += 8u) {");
      b_.indent();
      b_.line("const uint ks = ks_beg + ksl;");
    } else {
      b_.line("for (uint ks = 0u; ks < " + std::to_string(sp.kStep) +
              "u; ks += 8u) {");
      b_.indent();
    }
    b_.line(fragTy + " fa[" + std::to_string(sp.tm) + "], fb[" +
            std::to_string(sp.tn) + "];");
    for (uint32_t i = 0; i < sp.tm; ++i) {
      std::string rOff =
          (i == 0u) ? "sg_r0" : ("(sg_r0 + " + std::to_string(i * 8u) + "u)");
      if (sp.aTransInSmem) {
        b_.line("simdgroup_load(fa[" + std::to_string(i) + "], " + saPtr +
                " + ks * " + std::to_string(sp.aLd) + "u + " + rOff + ", " +
                std::to_string(sp.aLd) + "ul, ulong2(0, 0), true);");
      } else {
        b_.line("simdgroup_load(fa[" + std::to_string(i) + "], " + saPtr +
                " + " + rOff + " * " + std::to_string(sp.aLd) + "u + ks, " +
                std::to_string(sp.aLd) + "ul);");
      }
    }
    for (uint32_t j = 0; j < sp.tn; ++j) {
      std::string cOff =
          (j == 0u) ? "sg_c0" : ("(sg_c0 + " + std::to_string(j * 8u) + "u)");
      if (sp.bTransInSmem) {
        b_.line("simdgroup_load(fb[" + std::to_string(j) + "], " + sbPtr +
                " + " + cOff + " * " + std::to_string(sp.bLd) + "u + ks, " +
                std::to_string(sp.bLd) + "ul, ulong2(0, 0), true);");
      } else {
        b_.line("simdgroup_load(fb[" + std::to_string(j) + "], " + sbPtr +
                " + ks * " + std::to_string(sp.bLd) + "u + " + cOff + ", " +
                std::to_string(sp.bLd) + "ul);");
      }
    }
    for (uint32_t i = 0; i < sp.tm; ++i) {
      for (uint32_t j = 0; j < sp.tn; ++j) {
        uint32_t idx = i * sp.tn + j;
        b_.line("simdgroup_multiply_accumulate(" + cfVar + "[" +
                std::to_string(idx) + "], fa[" + std::to_string(i) +
                "], fb[" + std::to_string(j) + "], " + cfVar + "[" +
                std::to_string(idx) + "]);");
      }
    }
    b_.dedent();
    b_.line("}");
  }
  b_.dedent();
  b_.line("}");
}

void TilePipelineEmitter::emitSgmm2DMmaDirectAStep(
    const SgmmStepPlan &sp, const std::string &cfVar, const std::string &aBase,
    const RowContig2DInfo &ciA, const std::string &sbPtr, MaskProof aProof,
    bool aIdx32, bool isTail, const std::string &tailKExpr,
    const std::string &tailUbExpr) {
  (void)tailKExpr;
  (void)tailUbExpr;
  b_.requireMma2F32();
  uint32_t totalActiveSg = sp.activeSg * sp.splitK;
  bool guardSg = (totalActiveSg > 0u && totalActiveSg < numSg_);
  if (guardSg) {
    b_.line("if (tenon_sgid < " + std::to_string(totalActiveSg) + "u) {");
    b_.indent();
  } else {
    b_.line("{");
    b_.indent();
  }
  b_.line("const uint sg_r0 = (tenon_sgid / " + std::to_string(sp.sgN) +
          "u) * " + std::to_string(sp.tm * 8u) + "u;");
  b_.line("const uint sg_c0 = (tenon_sgid % " + std::to_string(sp.sgN) +
          "u) * " + std::to_string(sp.tn * 8u) + "u;");
  b_.line("const uint sb_rd = tenon_fr * " + std::to_string(sp.bLd) +
          "u + sg_c0 + tenon_fc;");
  uint32_t nks = sp.kStep / 8u;

  if (!isTail && aProof == MaskProof::All && ciA.hasLinearRowStride &&
      ciA.colStrideIsOne) {
    std::string idxTy = aIdx32 ? "uint" : "long";
    std::string sfx = aIdx32 ? "u" : "L";
    std::string r0Expr = "(sg_r0 + tenon_fr)";
    std::string cOff = (ciA.colConst == 0)
                           ? "tenon_fc"
                           : ("(int(tenon_fc) + " +
                              std::to_string(ciA.colConst) + ")");
    b_.line("const " + idxTy + " a_off = " + idxTy + "(" +
            ciA.rowBaseFn(r0Expr, "0u") + ") + " + idxTy + "(" + cOff + ");");
    if (!ciA.rowStrideConst.has_value()) {
      b_.line("const " + idxTy + " a_rs8 = " + idxTy + "(" +
              ciA.rowStrideExpr + ") * " + idxTy + "(8);");
    }
    for (uint32_t ks = 0u; ks < nks; ++ks) {
      b_.line("{");
      b_.indent();
      for (uint32_t i = 0u; i < sp.tm; ++i) {
        std::string addr;
        if (ciA.rowStrideConst.has_value()) {
          int64_t delta = static_cast<int64_t>(i) * 8 * (*ciA.rowStrideConst) +
                          static_cast<int64_t>(ks * 8u);
          addr = (delta == 0)
                     ? (aBase + " + a_off")
                     : (aBase + " + (a_off + " + std::to_string(delta) + sfx +
                        ")");
        } else {
          std::string d;
          if (i > 0u)
            d = std::to_string(i) + sfx + " * a_rs8";
          if (ks > 0u) {
            std::string ko = std::to_string(ks * 8u) + sfx;
            d = d.empty() ? ko : ("(" + d + " + " + ko + ")");
          }
          addr = d.empty() ? (aBase + " + a_off")
                           : (aBase + " + (a_off + " + d + ")");
        }
        b_.line("float2 fa_" + std::to_string(i) +
                " = float2(*(device const packed_float2*)(" + addr + "));");
      }
      for (uint32_t j = 0u; j < sp.tn; ++j) {
        b_.line("{");
        b_.indent();
        b_.line("float2 fb = *(threadgroup const float2*)(" + sbPtr +
                " + sb_rd + " +
                std::to_string(ks * 8u * sp.bLd + j * 8u) + "u);");
        for (uint32_t i = 0u; i < sp.tm; ++i) {
          uint32_t idx = i * sp.tn + j;
          b_.line(cfVar + "[" + std::to_string(idx) + "] = tenon_mma2_f32(fa_" +
                  std::to_string(i) + ", fb, " + cfVar + "[" +
                  std::to_string(idx) + "]);");
        }
        b_.dedent();
        b_.line("}");
      }
      b_.dedent();
      b_.line("}");
    }
  } else {
    for (uint32_t ks = 0u; ks < nks; ++ks) {
      b_.line("{");
      b_.indent();
      std::string k0E = "(tenon_fc + " + std::to_string(ks * 8u) + "u)";
      std::string k1E = "(tenon_fc + " + std::to_string(ks * 8u + 1u) + "u)";
      std::string cg0 = isTail ? buildColElemGuard(ciA, k0E) : "";
      std::string cg1 = isTail ? buildColElemGuard(ciA, k1E) : "";
      for (uint32_t i = 0u; i < sp.tm; ++i) {
        std::string arV = "ar_" + std::to_string(i);
        b_.line("const uint " + arV + " = sg_r0 + " + std::to_string(i * 8u) +
                "u + tenon_fr;");
        std::string rbV = "arb_" + std::to_string(i);
        b_.line("const long " + rbV + " = long(" + ciA.rowBaseFn(arV, "0u") +
                ");");
        std::string rm = (aProof == MaskProof::All || !ciA.hasRowMask)
                             ? ""
                             : ciA.rowMaskFn(arV, "0u");
        std::string c0Off =
            "long(int(" + k0E + ")" +
            (ciA.colConst == 0
                 ? ""
                 : (" + " + std::to_string(ciA.colConst))) +
            ")";
        if (!isTail && ciA.colStrideIsOne) {
          std::string ld2 = "float2(*(device const packed_float2*)(" + aBase +
                            " + " + rbV + " + " + c0Off + "))";
          if (rm.empty()) {
            b_.line("float2 fa_" + std::to_string(i) + " = " + ld2 + ";");
          } else {
            b_.line("float2 fa_" + std::to_string(i) + " = (" + rm + ") ? " +
                    ld2 + " : float2(" + ciA.otherExpr + ");");
          }
        } else {
          std::string c1Off =
              "long(int(" + k1E + ")" +
              (ciA.colConst == 0
                   ? ""
                   : (" + " + std::to_string(ciA.colConst))) +
              ")";
          if (!ciA.colStrideIsOne) {
            c0Off = "(" + c0Off + " * long(" + ciA.colStrideExpr + "))";
            c1Off = "(" + c1Off + " * long(" + ciA.colStrideExpr + "))";
          }
          std::string g0 = rm;
          if (!cg0.empty())
            g0 = g0.empty() ? cg0 : ("(" + g0 + " && " + cg0 + ")");
          std::string g1 = rm;
          if (!cg1.empty())
            g1 = g1.empty() ? cg1 : ("(" + g1 + " && " + cg1 + ")");
          std::string e0 = g0.empty()
                               ? (aBase + "[" + rbV + " + " + c0Off + "]")
                               : ("((" + g0 + ") ? " + aBase + "[" + rbV +
                                  " + " + c0Off + "] : " + ciA.otherExpr + ")");
          std::string e1 = g1.empty()
                               ? (aBase + "[" + rbV + " + " + c1Off + "]")
                               : ("((" + g1 + ") ? " + aBase + "[" + rbV +
                                  " + " + c1Off + "] : " + ciA.otherExpr + ")");
          b_.line("float2 fa_" + std::to_string(i) + " = float2(" + e0 + ", " +
                  e1 + ");");
        }
      }
      for (uint32_t j = 0u; j < sp.tn; ++j) {
        b_.line("{");
        b_.indent();
        b_.line("float2 fb = *(threadgroup const float2*)(" + sbPtr +
                " + sb_rd + " +
                std::to_string(ks * 8u * sp.bLd + j * 8u) + "u);");
        for (uint32_t i = 0u; i < sp.tm; ++i) {
          uint32_t idx = i * sp.tn + j;
          b_.line(cfVar + "[" + std::to_string(idx) + "] = tenon_mma2_f32(fa_" +
                  std::to_string(i) + ", fb, " + cfVar + "[" +
                  std::to_string(idx) + "]);");
        }
        b_.dedent();
        b_.line("}");
      }
      b_.dedent();
      b_.line("}");
    }
  }
  b_.dedent();
  b_.line("}");
}

void TilePipelineEmitter::materializeSgmmFrag(const SgmmFragInfo &frag, Type outTy,
                         const std::string &dstVar, Value addAccVal,
                         const DenseMap<Value, std::string> &env,
                         const DenseSet<Value> &inlineVals,
                         const DenseMap<Value, Value> &rowBroadcastSrc,
                         bool &evalOk) {
  const SgmmStepPlan &sp = frag.plan;
  uint32_t scByteOff = pickNonOverlappingSmemOff(0u, sp.cBytes);
  if (scByteOff == UINT32_MAX) {
    ensureTileSmemFree();
    scByteOff = 0u;
  }
  if (!cachedSaVal_ || scByteOff < cachedSaBytes_)
    invalidateTileSmemCache();
  std::string scPtr = freshVar("sc");
  std::string outElem = mlirElemTypeToMsl(getElementTypeOrSelf(outTy));
  uint32_t totalActiveSg = sp.activeSg * sp.splitK;
  bool guardSg = (totalActiveSg > 0u && totalActiveSg < numSg_);
  uint32_t scSliceElems = alignUp16U32(sp.mStep * sp.cLd * 4u) / 4u;
  b_.line("{");
  b_.indent();
  b_.line("threadgroup float* " + scPtr +
          " = reinterpret_cast<threadgroup float*>(tenon_tile_smem" +
          (scByteOff == 0u ? "" : (" + " + std::to_string(scByteOff) + "u")) +
          ");");
  if (guardSg) {
    b_.line("if (tenon_sgid < " + std::to_string(totalActiveSg) + "u) {");
    b_.indent();
  }
  std::string sgOutExpr = "tenon_sgid";
  std::string scDstPtr = scPtr;
  if (sp.splitK > 1u) {
    b_.line("const uint sg_out = tenon_sgid % " + std::to_string(sp.activeSg) +
            "u;");
    b_.line("const uint sg_k = tenon_sgid / " + std::to_string(sp.activeSg) +
            "u;");
    b_.line("threadgroup float* sc_sl = " + scPtr + " + sg_k * " +
            std::to_string(scSliceElems) + "u;");
    sgOutExpr = "sg_out";
    scDstPtr = "sc_sl";
  }
  b_.line("const uint sg_r0 = (" + sgOutExpr + " / " + std::to_string(sp.sgN) +
          "u) * " + std::to_string(sp.tm * 8u) + "u;");
  b_.line("const uint sg_c0 = (" + sgOutExpr + " % " + std::to_string(sp.sgN) +
          "u) * " + std::to_string(sp.tn * 8u) + "u;");
  for (uint32_t i = 0; i < sp.tm; ++i) {
    for (uint32_t j = 0; j < sp.tn; ++j) {
      uint32_t idx = i * sp.tn + j;
      std::string rOff =
          (i == 0u) ? "sg_r0" : ("(sg_r0 + " + std::to_string(i * 8u) + "u)");
      std::string cOff =
          (j == 0u) ? "sg_c0" : ("(sg_c0 + " + std::to_string(j * 8u) + "u)");
      if (frag.isMma2) {
        b_.line("*(threadgroup float2*)(" + scDstPtr + " + (" + rOff +
                " + tenon_fr) * " + std::to_string(sp.cLd) + "u + " + cOff +
                " + tenon_fc) = " + frag.varName + "[" + std::to_string(idx) +
                "];");
      } else {
        b_.line("simdgroup_store(" + frag.varName + "[" + std::to_string(idx) +
                "], " + scDstPtr + " + " + rOff + " * " +
                std::to_string(sp.cLd) + "u + " + cOff + ", " +
                std::to_string(sp.cLd) + "ul);");
      }
    }
  }
  if (guardSg) {
    b_.dedent();
    b_.line("}");
  }
  emitBarrier();

  emitLayoutLoop(outTy, [&](const LayoutElemCtx &ctx) {
    std::string elemIdx = toUintExpr(ctx.coords[0]) + " * " +
                          std::to_string(sp.cLd) + "u + " +
                          toUintExpr(ctx.coords[1]);
    std::string smVal = scPtr + "[" + elemIdx + "]";
    if (sp.splitK > 1u) {
      smVal = "(" + smVal;
      for (uint32_t s = 1u; s < sp.splitK; ++s) {
        smVal += " + " + scPtr + "[" + std::to_string(s * scSliceElems) +
                 "u + " + elemIdx + "]";
      }
      smVal += ")";
    }
    if (addAccVal) {
      std::string av =
          evalValueInCtx(addAccVal, ctx.coords, ctx, true, env, inlineVals,
                         rowBroadcastSrc, evalOk);
      b_.line(dstVar + "[" + ctx.qExpr + "] = " + outElem + "(float(" + av +
              ") + " + smVal + ");");
    } else {
      b_.line(dstVar + "[" + ctx.qExpr + "] = " + outElem + "(" + smVal +
              ");");
    }
    return true;
  });
  markTileSmemPending(scByteOff, scByteOff + sp.cBytes);
  b_.dedent();
  b_.line("}");
}

void TilePipelineEmitter::emitSgmmRowScaleStage(
    Value rowVec1D, const DenseMap<Value, std::string> &env) {
  if (cachedRowSmemVal_ == rowVec1D)
    return;
  if (rowSmemDirty_)
    emitBarrier();
  TileLayout rL = layoutOf(rowVec1D.getType());
  std::string rv = env.lookup(rowVec1D);
  b_.line("if (tenon_lane == 0u) {");
  b_.indent();
  b_.line("#pragma unroll");
  b_.line("for (uint ir = 0u; ir < " + std::to_string(rL.rowsPerSg) +
          "u; ++ir) tenon_row_smem[tenon_sgid + ir * " +
          std::to_string(numSg_) + "u] = float(" + rv + "[ir]);");
  b_.dedent();
  b_.line("}");
  cachedRowSmemVal_ = rowVec1D;
}

void TilePipelineEmitter::emitSgmmRowScaleApply(const SgmmFragInfo &frag) {
  const SgmmStepPlan &sp = frag.plan;
  rowSmemDirty_ = true;
  bool guardSg = (sp.activeSg > 0u && sp.activeSg < numSg_);
  if (guardSg) {
    b_.line("if (tenon_sgid < " + std::to_string(sp.activeSg) + "u) {");
    b_.indent();
  } else {
    b_.line("{");
    b_.indent();
  }
  b_.line("const uint sg_r0 = (tenon_sgid / " + std::to_string(sp.sgN) +
          "u) * " + std::to_string(sp.tm * 8u) + "u;");
  for (uint32_t i = 0; i < sp.tm; ++i) {
    std::string scV = freshVar("rsc");
    std::string rIdx = (i == 0u)
                           ? "sg_r0 + tenon_fr"
                           : ("sg_r0 + " + std::to_string(i * 8u) +
                              "u + tenon_fr");
    b_.line("const float " + scV + " = tenon_row_smem[" + rIdx + "];");
    for (uint32_t j = 0; j < sp.tn; ++j) {
      uint32_t idx = i * sp.tn + j;
      b_.line("reinterpret_cast<thread float2&>(" + frag.varName + "[" +
              std::to_string(idx) + "].thread_elements()) *= " + scV + ";");
    }
  }
  b_.dedent();
  b_.line("}");
}

void TilePipelineEmitter::emitSgmmRowScale(const SgmmFragInfo &frag, Value rowVec1D,
                      const DenseMap<Value, std::string> &env) {
  if (cachedRowSmemVal_ != rowVec1D) {
    emitSgmmRowScaleStage(rowVec1D, env);
    emitBarrier();
  }
  emitSgmmRowScaleApply(frag);
}

bool TilePipelineEmitter::canKeepFragForUsers(
    Value v, const SgmmStepPlan &sp, bool inPlaceLoopAcc,
    const std::vector<std::optional<SgmmFragInfo>> *yieldSgmmTargets) const {
  if (ablation_.disableRegAcc)
    return false;
  if (!v.hasOneUse())
    return false;
  Operation *u = *v.getUsers().begin();
  Operation *def = v.getDefiningOp();
  if (!def || u->getBlock() != def->getBlock())
    return false;
  if (auto nextDot = mlir::dyn_cast<DotOp>(u);
      nextDot && nextDot.getAcc() == v) {
    SgmmStepPlan np = planForDot(nextDot, poolBytes_);
    return np.useSgmm && np.use2DSubtile && np.mStep == sp.mStep &&
           np.nStep == sp.nStep && np.sgM == sp.sgM && np.sgN == sp.sgN &&
           np.tm == sp.tm && np.tn == sp.tn && np.activeSg == sp.activeSg &&
           np.splitK == sp.splitK;
  }
  if (auto addOp = mlir::dyn_cast<arith::AddFOp>(u)) {
    Value other = (addOp.getLhs() == v) ? addOp.getRhs() : addOp.getLhs();
    if (auto otherDot = other.getDefiningOp<DotOp>();
        otherDot && otherDot->getBlock() == u->getBlock() &&
        !otherDot.getAcc() && otherDot.getResult().hasOneUse()) {
      SgmmStepPlan np = planForDot(otherDot, poolBytes_);
      return np.useSgmm && np.use2DSubtile && np.mStep == sp.mStep &&
             np.nStep == sp.nStep && np.sgM == sp.sgM && np.sgN == sp.sgN &&
             np.tm == sp.tm && np.tn == sp.tn && np.activeSg == sp.activeSg &&
             np.splitK == sp.splitK;
    }
  }
  if (auto yld = mlir::dyn_cast<scf::YieldOp>(u);
      yld && inPlaceLoopAcc && yieldSgmmTargets) {
    for (size_t i = 0; i < yld.getNumOperands(); ++i) {
      if (yld.getOperand(i) == v && i < yieldSgmmTargets->size() &&
          (*yieldSgmmTargets)[i].has_value())
        return true;
    }
  }
  return false;
}

bool TilePipelineEmitter::emitDotOp(
    DotOp dotOp, DenseMap<Value, std::string> &env,
    const DenseSet<Value> &inlineVals,
    const DenseMap<Value, Value> &rowBroadcastSrc,
    DenseMap<Value, SgmmFragInfo> &sgmmFrags,
    const DenseMap<Value, PreloadedLhsInfo> &preloadedLhs,
    const std::vector<std::optional<SgmmFragInfo>> *yieldSgmmTargets) {
  bool transA = false, transB = false;
  if (auto a = dotOp->getAttrOfType<BoolAttr>("transpose_a"))
    transA = a.getValue();
  if (auto b = dotOp->getAttrOfType<BoolAttr>("transpose_b"))
    transB = b.getValue();

  Value lhsVal = unwrapFoldedPermute(dotOp.getLhs(), transA);
  Value rhsVal = unwrapFoldedPermute(dotOp.getRhs(), transB);
  auto oTy = mlir::cast<RankedTensorType>(dotOp.getResult().getType());

  const PreloadedLhsInfo *preLhs = nullptr;
  SgmmStepPlan sp = planForDot(dotOp, poolBytes_, /*aPreloaded=*/false);
  if (auto pit = preloadedLhs.find(lhsVal); pit != preloadedLhs.end()) {
    SgmmStepPlan spPre = planForDot(dotOp, poolBytes_, /*aPreloaded=*/true);
    const SgmmStepPlan &pp = pit->second.plan;
    if (spPre.useSgmm && spPre.use2DSubtile && spPre.mStep == spPre.M &&
        spPre.nStep == spPre.N && pp.sgM == spPre.sgM &&
        pp.sgN == spPre.sgN && pp.tm == spPre.tm &&
        pp.activeSg == spPre.activeSg && pp.splitK == spPre.splitK &&
        pp.aTransInSmem == spPre.aTransInSmem &&
        pp.mmaF16 == spPre.mmaF16 &&
        (spPre.splitK == 1u || spPre.kStep == spPre.K) &&
        pit->second.kTiles == (spPre.K / spPre.splitK) / 8u) {
      preLhs = &pit->second;
      sp = spPre;
    }
  }

  // Check if this DotOp qualifies for SGMM-resident 2D subtile pipeline!
  if (sp.useSgmm && sp.use2DSubtile && sp.mStep == sp.M &&
      sp.nStep == sp.N && sp.tm * sp.tn <= kMaxSgmmFragsPerSg) {
    b_.requireSimdgroupMatrix();

    // Check whether we are accumulating in-place into an existing SGMM frag.
    Value accIn = dotOp.getAcc();
    bool reuseFrag = false;
    SgmmFragInfo frag;
    if (accIn && !ablation_.disableRegAcc) {
      if (auto fit = sgmmFrags.find(accIn); fit != sgmmFrags.end()) {
        const SgmmStepPlan &ap = fit->second.plan;
        if (ap.mStep == sp.mStep && ap.nStep == sp.nStep &&
            ap.sgM == sp.sgM && ap.sgN == sp.sgN && ap.tm == sp.tm &&
            ap.tn == sp.tn && ap.activeSg == sp.activeSg &&
            ap.splitK == sp.splitK &&
            (fit->second.inPlaceLoopAcc || accIn.hasOneUse())) {
          frag = fit->second;
          reuseFrag = true;
        }
      }
    }

    // Check whether dotOp feeds `acc_frag + dotOp` directly (AddFOp fusion).
    arith::AddFOp fusedAddOp;
    if (!accIn && !ablation_.disableRegAcc && dotOp.getResult().hasOneUse()) {
      Operation *u = *dotOp.getResult().getUsers().begin();
      if (auto addOp = mlir::dyn_cast<arith::AddFOp>(u);
          addOp && addOp->getBlock() == dotOp->getBlock()) {
        Value other = (addOp.getLhs() == dotOp.getResult()) ? addOp.getRhs()
                                                            : addOp.getLhs();
        if (auto fit = sgmmFrags.find(other); fit != sgmmFrags.end()) {
          const SgmmStepPlan &ap = fit->second.plan;
          if (ap.mStep == sp.mStep && ap.nStep == sp.nStep &&
              ap.sgM == sp.sgM && ap.sgN == sp.sgN && ap.tm == sp.tm &&
              ap.tn == sp.tn && ap.activeSg == sp.activeSg &&
              ap.splitK == sp.splitK &&
              (fit->second.inPlaceLoopAcc || other.hasOneUse())) {
            frag = fit->second;
            reuseFrag = true;
            fusedAddOp = addOp;
          }
        }
      }
    }

    if (reuseFrag)
      ++statRegAccDots_;

    if (!reuseFrag) {
      frag.varName = freshVar("cf");
      frag.plan = sp;
      frag.inPlaceLoopAcc = false;
      uint32_t nFrags = sp.tm * sp.tn;
      b_.line("simdgroup_float8x8 " + frag.varName + "[" +
              std::to_string(nFrags) + "];");
      b_.line("#pragma unroll");
      b_.line("for (uint w = 0u; w < " + std::to_string(nFrags) + "u; ++w) " +
              frag.varName +
              "[w] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);");
    }

    // Run K-step staging + 2D subtile MMA loop directly into frag.varName.
    std::string stgTy = sp.mmaF16 ? "half" : "float";
    uint32_t eb = sp.mmaF16 ? 2u : 4u;
    bool loopK = (sp.kStep < sp.K);

    if (preLhs) {
      if (frag.pendingRowScaleVec && loopK) {
        emitSgmmRowScale(frag, frag.pendingRowScaleVec, env);
        frag.pendingRowScaleVec = Value();
      }
      invalidateTileSmemCache();
      uint32_t sbOff = 0u;
      if (!loopK) {
        sbOff = pickNonOverlappingSmemOff(0u, sp.abBytes);
        if (sbOff == UINT32_MAX) {
          ensureTileSmemFree();
          sbOff = 0u;
        }
      }
      b_.line("{");
      b_.indent();
      std::string sbPtr = freshVar("sb");
      b_.line("threadgroup " + stgTy + "* " + sbPtr +
              " = reinterpret_cast<threadgroup " + stgTy +
              "*>(tenon_tile_smem" +
              (sbOff == 0u ? "" : (" + " + std::to_string(sbOff) + "u")) +
              ");");
      for (uint32_t k0 = 0u; k0 < sp.K; k0 += sp.kStep) {
        if (loopK)
          ensureTileSmemFree();
        if (frag.pendingRowScaleVec)
          emitSgmmRowScaleStage(frag.pendingRowScaleVec, env);
        std::string k0Lit = std::to_string(k0) + "u";
        if (!emitStageMatrixToSmem(
                rhsVal, sp.bTransInSmem,
                sp.bTransInSmem ? sp.nStep : sp.kStep,
                sp.bTransInSmem ? sp.kStep : sp.nStep,
                sp.bTransInSmem ? "0u" : k0Lit,
                sp.bTransInSmem ? k0Lit : "0u",
                !sp.bTransInSmem && loopK, sp.bTransInSmem && loopK, sp.bLd,
                sbPtr, stgTy, env, inlineVals, rowBroadcastSrc))
          return false;
        emitBarrier();
        if (frag.pendingRowScaleVec) {
          emitSgmmRowScaleApply(frag);
          frag.pendingRowScaleVec = Value();
        }
        emitSgmm2DMmaStep(sp, frag.varName, "", sbPtr, preLhs, k0);
        markTileSmemPending(sbOff, sbOff + sp.abBytes);
      }
      b_.dedent();
      b_.line("}");
    } else {
      if (frag.pendingRowScaleVec && loopK) {
        emitSgmmRowScale(frag, frag.pendingRowScaleVec, env);
        frag.pendingRowScaleVec = Value();
      }
      uint32_t aRows = sp.aTransInSmem ? sp.kStep : sp.mStep;
      uint32_t aBytes = alignUp16U32(aRows * sp.aLd * eb);
      uint32_t sbBytes = sp.abBytes - aBytes;
      bool reuseSa = (!loopK && cachedSaVal_ == lhsVal &&
                      cachedSaLd_ == sp.aLd &&
                      cachedSaTrans_ == sp.aTransInSmem &&
                      cachedSaF16_ == sp.mmaF16 &&
                      aBytes >= cachedSaBytes_);
      uint32_t saOff = 0u;
      uint32_t sbOff = aBytes;
      std::string k0V = loopK ? freshVar("k0") : "0u";

      b_.line("{");
      b_.indent();
      if (loopK) {
        ensureTileSmemFree();
        b_.line("for (uint " + k0V + " = 0u; " + k0V + " < " +
                std::to_string(sp.K) + "u; " + k0V +
                " += " + std::to_string(sp.kStep) + "u) {");
        b_.indent();
      } else if (reuseSa) {
        sbOff = pickNonOverlappingSmemOff(aBytes, sbBytes);
        if (sbOff == UINT32_MAX) {
          ensureTileSmemFree();
          sbOff = aBytes;
        }
      } else {
        uint32_t baseOff = pickNonOverlappingSmemOff(0u, sp.abBytes);
        if (baseOff == UINT32_MAX) {
          ensureTileSmemFree();
          baseOff = 0u;
        }
        saOff = baseOff;
        sbOff = baseOff + aBytes;
      }
      if (frag.pendingRowScaleVec)
        emitSgmmRowScaleStage(frag.pendingRowScaleVec, env);
      std::string saPtr = freshVar("sa"), sbPtr = freshVar("sb");
      b_.line("threadgroup " + stgTy + "* " + saPtr +
              " = reinterpret_cast<threadgroup " + stgTy +
              "*>(tenon_tile_smem" +
              (saOff == 0u ? "" : (" + " + std::to_string(saOff) + "u")) +
              ");");
      b_.line("threadgroup " + stgTy + "* " + sbPtr +
              " = reinterpret_cast<threadgroup " + stgTy +
              "*>(tenon_tile_smem + " + std::to_string(sbOff) + "u);");

      if (!reuseSa) {
        if (!emitStageMatrixToSmem(
                lhsVal, sp.aTransInSmem,
                sp.aTransInSmem ? sp.kStep : sp.mStep,
                sp.aTransInSmem ? sp.mStep : sp.kStep,
                sp.aTransInSmem ? k0V : "0u",
                sp.aTransInSmem ? "0u" : k0V,
                sp.aTransInSmem && loopK, !sp.aTransInSmem && loopK, sp.aLd,
                saPtr, stgTy, env, inlineVals, rowBroadcastSrc))
          return false;
      }

      if (!emitStageMatrixToSmem(
              rhsVal, sp.bTransInSmem, sp.bTransInSmem ? sp.nStep : sp.kStep,
              sp.bTransInSmem ? sp.kStep : sp.nStep,
              sp.bTransInSmem ? "0u" : k0V, sp.bTransInSmem ? k0V : "0u",
              !sp.bTransInSmem && loopK, sp.bTransInSmem && loopK, sp.bLd,
              sbPtr, stgTy, env, inlineVals, rowBroadcastSrc))
        return false;

      emitBarrier();
      if (frag.pendingRowScaleVec) {
        emitSgmmRowScaleApply(frag);
        frag.pendingRowScaleVec = Value();
      }
      emitSgmm2DMmaStep(sp, frag.varName, saPtr, sbPtr, nullptr, 0u);
      if (loopK) {
        emitBarrier();
        b_.dedent();
        b_.line("}");
      } else if (reuseSa) {
        markTileSmemPending(0u, aBytes, sbOff, sbOff + sbBytes);
      } else {
        markTileSmemPending(saOff, saOff + sp.abBytes);
      }
      b_.dedent();
      b_.line("}");

      Operation *lhsDef = lhsVal.getDefiningOp();
      if (!loopK && saOff == 0u &&
          (!lhsDef || !fusedDotLoads_.contains(lhsDef))) {
        cachedSaVal_ = lhsVal;
        cachedSaLd_ = sp.aLd;
        cachedSaTrans_ = sp.aTransInSmem;
        cachedSaF16_ = sp.mmaF16;
        cachedSaBytes_ = aBytes;
      } else {
        invalidateTileSmemCache();
      }
    }

    if (fusedAddOp) {
      // The fusedAddOp will bind sgmmFrags[fusedAddOp] when visited.
      sgmmFrags[dotOp.getResult()] = frag;
      return true;
    }

    // Keep in SGMM registers if consumed ONLY by a compatible DotOp.acc,
    // fused AddFOp(frag, nextDot), or yielded back to an SGMM iter_arg!
    bool keepInFrag =
        (!accIn || reuseFrag || isZeroConstTensor(accIn)) &&
        canKeepFragForUsers(dotOp.getResult(), sp, frag.inPlaceLoopAcc,
                            yieldSgmmTargets);

    if (keepInFrag) {
      sgmmFrags[dotOp.getResult()] = frag;
      return true;
    }

    std::string outVar = freshVar("dot");
    declTileVar(oTy, outVar);
    Value extraAcc =
        (accIn && !reuseFrag && !isZeroConstTensor(accIn)) ? accIn : Value();
    bool evalOk = true;
    materializeSgmmFrag(frag, oTy, outVar, extraAcc, env, inlineVals,
                        rowBroadcastSrc, evalOk);
    if (!evalOk)
      return false;
    env[dotOp.getResult()] = outVar;
    return true;
  }

  // General fallback for non-2D-factorable SGMM or non-multiple-of-8 dots.
  return emitDotOpGeneralFallback(dotOp, lhsVal, rhsVal, transA, transB, sp,
                                  env, inlineVals, rowBroadcastSrc);
}

bool TilePipelineEmitter::emitDotOpGeneralFallback(
    DotOp dotOp, Value lhsVal, Value rhsVal, bool transA, bool transB,
    const SgmmStepPlan &sp, DenseMap<Value, std::string> &env,
    const DenseSet<Value> &inlineVals,
    const DenseMap<Value, Value> &rowBroadcastSrc) {
  ensureTileSmemFree();
  invalidateTileSmemCache();
  auto oTy = mlir::cast<RankedTensorType>(dotOp.getResult().getType());
  TileLayout oL = layoutOf(oTy);
  std::string outVar = freshVar("dot");
  declTileVar(oTy, outVar);
  std::string accVar = freshVar("dacc");
  b_.line("float " + accVar + "[" + std::to_string(oL.qCnt) + "];");
  bool evalOk = true;
  if (Value accIn = dotOp.getAcc()) {
    emitLayoutLoop(oTy, [&](const LayoutElemCtx &ctx) {
      std::string av = evalValueInCtx(accIn, ctx.coords, ctx, true, env,
                                      inlineVals, rowBroadcastSrc, evalOk);
      b_.line(accVar + "[" + ctx.qExpr + "] = float(" + av + ");");
      return true;
    });
    if (!evalOk)
      return false;
  } else {
    b_.line("#pragma unroll");
    b_.line("for (uint q = 0u; q < " + std::to_string(oL.qCnt) + "u; ++q) " +
            accVar + "[q] = 0.0f;");
  }

  bool loopM = (sp.mStep < sp.M), loopN = (sp.nStep < sp.N),
       loopK = (sp.kStep < sp.K);
  std::string m0V = loopM ? freshVar("m0") : "0u";
  std::string n0V = loopN ? freshVar("n0") : "0u";
  std::string k0V = loopK ? freshVar("k0") : "0u";

  b_.line("{");
  b_.indent();
  if (loopM) {
    b_.line("for (uint " + m0V + " = 0u; " + m0V + " < " +
            std::to_string(sp.M) + "u; " + m0V +
            " += " + std::to_string(sp.mStep) + "u) {");
    b_.indent();
  }
  if (loopN) {
    b_.line("for (uint " + n0V + " = 0u; " + n0V + " < " +
            std::to_string(sp.N) + "u; " + n0V +
            " += " + std::to_string(sp.nStep) + "u) {");
    b_.indent();
  }

  if (sp.useSgmm) {
    b_.requireSimdgroupMatrix();
    std::string stgTy = sp.mmaF16 ? "half" : "float";
    std::string fragTy =
        sp.mmaF16 ? "simdgroup_half8x8" : "simdgroup_float8x8";
    uint32_t eb = sp.mmaF16 ? 2u : 4u;
    uint32_t aRows = sp.aTransInSmem ? sp.kStep : sp.mStep;
    uint32_t sbByteOff = alignUp16U32(aRows * sp.aLd * eb);
    uint32_t tilesM = sp.mStep / 8u, tilesN = sp.nStep / 8u;
    uint32_t total8x8 = tilesM * tilesN;
    uint32_t maxWaves = (total8x8 + numSg_ - 1u) / numSg_;

    std::string cFrag = freshVar("cf");
    b_.line("simdgroup_float8x8 " + cFrag + "[" + std::to_string(maxWaves) +
            "];");
    b_.line("#pragma unroll");
    b_.line("for (uint w = 0u; w < " + std::to_string(maxWaves) + "u; ++w) " +
            cFrag + "[w] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);");

    if (loopK) {
      b_.line("for (uint " + k0V + " = 0u; " + k0V + " < " +
              std::to_string(sp.K) + "u; " + k0V +
              " += " + std::to_string(sp.kStep) + "u) {");
      b_.indent();
    }
    std::string saPtr = freshVar("sa"), sbPtr = freshVar("sb");
    b_.line("threadgroup " + stgTy + "* " + saPtr +
            " = reinterpret_cast<threadgroup " + stgTy +
            "*>(tenon_tile_smem);");
    b_.line("threadgroup " + stgTy + "* " + sbPtr +
            " = reinterpret_cast<threadgroup " + stgTy +
            "*>(tenon_tile_smem + " + std::to_string(sbByteOff) + "u);");

    if (!emitStageMatrixToSmem(
            lhsVal, sp.aTransInSmem, sp.aTransInSmem ? sp.kStep : sp.mStep,
            sp.aTransInSmem ? sp.mStep : sp.kStep,
            sp.aTransInSmem ? k0V : m0V, sp.aTransInSmem ? m0V : k0V,
            sp.aTransInSmem ? loopK : loopM, sp.aTransInSmem ? loopM : loopK,
            sp.aLd, saPtr, stgTy, env, inlineVals, rowBroadcastSrc))
      return false;
    if (!emitStageMatrixToSmem(
            rhsVal, sp.bTransInSmem, sp.bTransInSmem ? sp.nStep : sp.kStep,
            sp.bTransInSmem ? sp.kStep : sp.nStep,
            sp.bTransInSmem ? n0V : k0V, sp.bTransInSmem ? k0V : n0V,
            sp.bTransInSmem ? loopN : loopK, sp.bTransInSmem ? loopK : loopN,
            sp.bLd, sbPtr, stgTy, env, inlineVals, rowBroadcastSrc))
      return false;

    emitBarrier();
    b_.line("#pragma unroll");
    b_.line("for (uint w = 0u; w < " + std::to_string(maxWaves) + "u; ++w) {");
    b_.indent();
    b_.line("uint tid8 = tenon_sgid + w * " + std::to_string(numSg_) + "u;");
    if (maxWaves * numSg_ > total8x8) {
      b_.line("if (tid8 < " + std::to_string(total8x8) + "u) {");
      b_.indent();
    }
    b_.line("uint tr8 = (tid8 / " + std::to_string(tilesN) + "u) * 8u;");
    b_.line("uint tc8 = (tid8 % " + std::to_string(tilesN) + "u) * 8u;");
    b_.line("#pragma unroll");
    b_.line("for (uint ks = 0u; ks < " + std::to_string(sp.kStep) +
            "u; ks += 8u) {");
    b_.indent();
    b_.line(fragTy + " fa, fb;");
    if (sp.aTransInSmem)
      b_.line("simdgroup_load(fa, " + saPtr + " + ks * " +
              std::to_string(sp.aLd) + "u + tr8, " + std::to_string(sp.aLd) +
              "ul, ulong2(0, 0), true);");
    else
      b_.line("simdgroup_load(fa, " + saPtr + " + tr8 * " +
              std::to_string(sp.aLd) + "u + ks, " + std::to_string(sp.aLd) +
              "ul);");
    if (sp.bTransInSmem)
      b_.line("simdgroup_load(fb, " + sbPtr + " + tc8 * " +
              std::to_string(sp.bLd) + "u + ks, " + std::to_string(sp.bLd) +
              "ul, ulong2(0, 0), true);");
    else
      b_.line("simdgroup_load(fb, " + sbPtr + " + ks * " +
              std::to_string(sp.bLd) + "u + tc8, " + std::to_string(sp.bLd) +
              "ul);");
    b_.line("simdgroup_multiply_accumulate(" + cFrag + "[w], fa, fb, " +
            cFrag + "[w]);");
    b_.dedent();
    b_.line("}");
    if (maxWaves * numSg_ > total8x8) {
      b_.dedent();
      b_.line("}");
    }
    b_.dedent();
    b_.line("}");
    emitBarrier();
    if (loopK) {
      b_.dedent();
      b_.line("}");
    }

    std::string scPtr = freshVar("sc");
    b_.line("threadgroup float* " + scPtr +
            " = reinterpret_cast<threadgroup float*>(tenon_tile_smem);");
    b_.line("#pragma unroll");
    b_.line("for (uint w = 0u; w < " + std::to_string(maxWaves) + "u; ++w) {");
    b_.indent();
    b_.line("uint tid8 = tenon_sgid + w * " + std::to_string(numSg_) + "u;");
    if (maxWaves * numSg_ > total8x8)
      b_.line("if (tid8 < " + std::to_string(total8x8) + "u)");
    b_.line("simdgroup_store(" + cFrag + "[w], " + scPtr + " + ((tid8 / " +
            std::to_string(tilesN) + "u) * 8u) * " + std::to_string(sp.cLd) +
            "u + ((tid8 % " + std::to_string(tilesN) + "u) * 8u), " +
            std::to_string(sp.cLd) + "ul);");
    b_.dedent();
    b_.line("}");
    emitBarrier();

    emitLayoutLoop(oTy, [&](const LayoutElemCtx &ctx) {
      std::string mE = toUintExpr(ctx.coords[0]),
                  nE = toUintExpr(ctx.coords[1]);
      std::string cond;
      if (loopM)
        cond = "(" + mE + " >= " + m0V + " && " + mE + " < " + m0V + " + " +
               std::to_string(sp.mStep) + "u)";
      if (loopN) {
        std::string nc = "(" + nE + " >= " + n0V + " && " + nE + " < " + n0V +
                         " + " + std::to_string(sp.nStep) + "u)";
        cond = cond.empty() ? nc : ("(" + cond + " && " + nc + ")");
      }
      std::string idx =
          "(" + (loopM ? ("(" + mE + " - " + m0V + ")") : mE) + ") * " +
          std::to_string(sp.cLd) + "u + (" +
          (loopN ? ("(" + nE + " - " + n0V + ")") : nE) + ")";
      std::string up =
          accVar + "[" + ctx.qExpr + "] += " + scPtr + "[" + idx + "];";
      b_.line(cond.empty() ? up : ("if (" + cond + ") " + up));
      return true;
    });
    emitBarrier();
  } else {
    // Cooperative non-SGMM FMA fallback (for non-multiple-of-8 M/N/K).
    uint32_t sbByteOff = alignUp16U32(sp.mStep * sp.kStep * 4u);
    if (loopK) {
      b_.line("for (uint " + k0V + " = 0u; " + k0V + " < " +
              std::to_string(sp.K) + "u; " + k0V +
              " += " + std::to_string(sp.kStep) + "u) {");
      b_.indent();
    }
    std::string saPtr = freshVar("sa"), sbPtr = freshVar("sb");
    b_.line("threadgroup float* " + saPtr +
            " = reinterpret_cast<threadgroup float*>(tenon_tile_smem);");
    b_.line("threadgroup float* " + sbPtr +
            " = reinterpret_cast<threadgroup float*>(tenon_tile_smem + " +
            std::to_string(sbByteOff) + "u);");
    auto lTy = mlir::cast<RankedTensorType>(lhsVal.getType());
    auto rTy = mlir::cast<RankedTensorType>(rhsVal.getType());
    emitLayoutLoop(lTy, [&](const LayoutElemCtx &ctx) {
      std::string mE = toUintExpr(transA ? ctx.coords[1] : ctx.coords[0]);
      std::string kE = toUintExpr(transA ? ctx.coords[0] : ctx.coords[1]);
      std::string vE = evalValueInCtx(lhsVal, ctx.coords, ctx, true, env,
                                      inlineVals, rowBroadcastSrc, evalOk);
      std::string cond;
      if (loopM)
        cond = "(" + mE + " >= " + m0V + " && " + mE + " < " + m0V + " + " +
               std::to_string(sp.mStep) + "u)";
      if (loopK) {
        std::string kc = "(" + kE + " >= " + k0V + " && " + kE + " < " + k0V +
                         " + " + std::to_string(sp.kStep) + "u)";
        cond = cond.empty() ? kc : ("(" + cond + " && " + kc + ")");
      }
      std::string idx =
          "(" + (loopM ? ("(" + mE + " - " + m0V + ")") : mE) + ") * " +
          std::to_string(sp.kStep) + "u + (" +
          (loopK ? ("(" + kE + " - " + k0V + ")") : kE) + ")";
      std::string st = saPtr + "[" + idx + "] = float(" + vE + ");";
      b_.line(cond.empty() ? st : ("if (" + cond + ") " + st));
      return true;
    });
    emitLayoutLoop(rTy, [&](const LayoutElemCtx &ctx) {
      std::string kE = toUintExpr(transB ? ctx.coords[1] : ctx.coords[0]);
      std::string nE = toUintExpr(transB ? ctx.coords[0] : ctx.coords[1]);
      std::string vE = evalValueInCtx(rhsVal, ctx.coords, ctx, true, env,
                                      inlineVals, rowBroadcastSrc, evalOk);
      std::string cond;
      if (loopK)
        cond = "(" + kE + " >= " + k0V + " && " + kE + " < " + k0V + " + " +
               std::to_string(sp.kStep) + "u)";
      if (loopN) {
        std::string nc = "(" + nE + " >= " + n0V + " && " + nE + " < " + n0V +
                         " + " + std::to_string(sp.nStep) + "u)";
        cond = cond.empty() ? nc : ("(" + cond + " && " + nc + ")");
      }
      std::string idx =
          "(" + (loopK ? ("(" + kE + " - " + k0V + ")") : kE) + ") * " +
          std::to_string(sp.nStep) + "u + (" +
          (loopN ? ("(" + nE + " - " + n0V + ")") : nE) + ")";
      std::string st = sbPtr + "[" + idx + "] = float(" + vE + ");";
      b_.line(cond.empty() ? st : ("if (" + cond + ") " + st));
      return true;
    });
    if (!evalOk)
      return false;
    emitBarrier();

    emitLayoutLoop(oTy, [&](const LayoutElemCtx &ctx) {
      std::string mE = toUintExpr(ctx.coords[0]),
                  nE = toUintExpr(ctx.coords[1]);
      std::string cond;
      if (loopM)
        cond = "(" + mE + " >= " + m0V + " && " + mE + " < " + m0V + " + " +
               std::to_string(sp.mStep) + "u)";
      if (loopN) {
        std::string nc = "(" + nE + " >= " + n0V + " && " + nE + " < " + n0V +
                         " + " + std::to_string(sp.nStep) + "u)";
        cond = cond.empty() ? nc : ("(" + cond + " && " + nc + ")");
      }
      if (!cond.empty()) {
        b_.line("if (" + cond + ") {");
        b_.indent();
      }
      std::string lm = loopM ? ("(" + mE + " - " + m0V + ")") : mE;
      std::string ln = loopN ? ("(" + nE + " - " + n0V + ")") : nE;
      b_.line("float sum_k = 0.0f;");
      b_.line("for (uint kk = 0u; kk < " + std::to_string(sp.kStep) +
              "u; ++kk) sum_k = fma(" + saPtr + "[" + lm + " * " +
              std::to_string(sp.kStep) + "u + kk], " + sbPtr + "[kk * " +
              std::to_string(sp.nStep) + "u + " + ln + "], sum_k);");
      b_.line(accVar + "[" + ctx.qExpr + "] += sum_k;");
      if (!cond.empty()) {
        b_.dedent();
        b_.line("}");
      }
      return true;
    });
    emitBarrier();
    if (loopK) {
      b_.dedent();
      b_.line("}");
    }
  }

  if (loopN) {
    b_.dedent();
    b_.line("}");
  }
  if (loopM) {
    b_.dedent();
    b_.line("}");
  }
  b_.dedent();
  b_.line("}");

  std::string outElem = mlirElemTypeToMsl(oTy.getElementType());
  b_.line("#pragma unroll");
  b_.line("for (uint q = 0u; q < " + std::to_string(oL.qCnt) + "u; ++q) " +
          outVar + "[q] = " + outElem + "(" + accVar + "[q]);");
  env[dotOp.getResult()] = outVar;
  return true;
}

bool TilePipelineEmitter::collectHoistedGatherIndex(
    scf::ForOp forOp, LoadOp lhsLd, LoadOp rhsLd, const SgmmStepPlan &sp,
    const DenseMap<Value, std::string> &env, const DenseSet<Value> &inlineVals,
    const DenseMap<Value, Value> &rowBroadcastSrc,
    DenseMap<Value, std::string> &hoisted) {
  constexpr int64_t kMaxHoistRegs = 16;
  DenseMap<Value, std::string> hEnv = env;
  DenseSet<Value> hInline = inlineVals;
  hEnv[forOp.getInductionVar()] = env.lookup(forOp.getLowerBound());
  for (Operation &bop : *forOp.getBody()) {
    if (auto cst = mlir::dyn_cast<arith::ConstantOp>(&bop)) {
      if (isTensorValue(cst.getResult()))
        hInline.insert(cst.getResult());
      else
        hEnv[cst.getResult()] = inlineConstantLiteral(cst);
    } else if (bop.getNumResults() == 1 && isTensorValue(bop.getResult(0)) &&
               isInlineIndexCandidateOp(&bop)) {
      hInline.insert(bop.getResult(0));
    }
  }
  auto hasDivRem = [&](Value root) {
    SmallVector<Value, 16> stack{root};
    DenseSet<Value> seen;
    while (!stack.empty()) {
      Value cur = stack.pop_back_val();
      Operation *d = cur.getDefiningOp();
      if (!seen.insert(cur).second || !d || !hInline.contains(cur))
        continue;
      if (mlir::isa<arith::DivSIOp, arith::FloorDivSIOp, arith::RemSIOp,
                    arith::DivUIOp, arith::RemUIOp>(d))
        return true;
      for (Value o : d->getOperands())
        stack.push_back(o);
    }
    return false;
  };

  int64_t usedRegs = 0;
  SmallVector<Value, 8> picks;
  for (auto [ld, smemLd] : {std::make_pair(lhsLd, sp.aLd),
                            std::make_pair(rhsLd, sp.bLd)}) {
    auto mTy = mlir::cast<RankedTensorType>(ld.getResult().getType());
    RowContig2DInfo probe;
    if ((mTy.getDimSize(1) % 2) == 0 && (smemLd % 2) == 0 &&
        analyzeRowContig2D(ld.getOffset(), ld.getMask(), ld.getOther(),
                           mTy.getElementType(), hEnv, hInline,
                           rowBroadcastSrc, true, probe))
      continue;
    std::function<void(Value)> visit = [&](Value v) {
      auto vt = mlir::dyn_cast<RankedTensorType>(v.getType());
      Operation *d = v.getDefiningOp();
      if (!vt || !d || !hInline.contains(v) || vt.getShape() != mTy.getShape() ||
          llvm::is_contained(picks, v))
        return;
      if (valueDependsOnlyOutsideLoop(v, forOp) && hasDivRem(v)) {
        int64_t q = layoutOf(vt).qCnt;
        if (usedRegs + q <= kMaxHoistRegs) {
          usedRegs += q;
          picks.push_back(v);
        }
        return;
      }
      if (mlir::isa<BroadcastOp, ExpandDimsOp, PermuteOp, ReshapeOp, SplatOp>(d))
        return;
      for (Value o : d->getOperands())
        visit(o);
    };
    visit(ld.getOffset());
    if (ld.getMask())
      visit(ld.getMask());
  }

  for (Value v : picks) {
    std::string hv = freshVar("hix");
    declTileVar(v.getType(), hv);
    bool ok = true;
    emitLayoutLoop(v.getType(), [&](const LayoutElemCtx &ctx) {
      b_.line(hv + "[" + ctx.qExpr + "] = " +
              evalValueInCtx(v, ctx.coords, ctx, true, hEnv, hInline,
                             rowBroadcastSrc, ok) +
              ";");
      return true;
    });
    if (!ok)
      return false;
    hoisted[v] = hv;
  }
  return true;
}

// Evaluate an inline index/mask expression at arbitrary coordinates with local
// SSA CSE (emitting `const <ty> cse_N = ...;` once for multi-use or div/rem ops)
// and optional constant folding of proven-true masks.
static std::string evalInlineWithCse(
    Value v, ArrayRef<std::string> coords,
    const DenseMap<Value, std::string> &env, const DenseSet<Value> &inlineVals,
    const DenseMap<Value, std::string> &overrideVals,
    const DenseSet<Value> &foldedTrueVals,
    std::unordered_map<std::string, std::string> &cseCache, MslBuilder &b,
    std::function<std::string(const std::string &)> freshVarFn,
    std::string &error, bool fastMath, bool &ok) {
  if (!ok)
    return "0";
  if (foldedTrueVals.contains(v))
    return "true";
  if (auto oit = overrideVals.find(v); oit != overrideVals.end())
    return oit->second;
  if (!isTensorValue(v))
    return env.lookup(v);
  if (!inlineVals.contains(v)) {
    ok = false;
    error = "non-inline value in CSE gather/store evaluation";
    return "0";
  }
  Operation *def = v.getDefiningOp();
  if (!def) {
    ok = false;
    error = "missing defining op in CSE evaluation";
    return "0";
  }
  if (auto cst = mlir::dyn_cast<arith::ConstantOp>(def))
    return formatConstantAttr(cst.getValue(), cst.getType(), 1);
  if (auto ar = mlir::dyn_cast<ArangeOp>(def)) {
    std::string ty = mlirElemTypeToMsl(ar.getType());
    std::string idx = coords.empty() ? "0" : coords[0];
    if (ar.getStart() != 0)
      return "(" + formatIntLiteral(ar.getStart(), ar.getType()) + " + " + ty +
             "(" + idx + "))";
    return ty + "(" + idx + ")";
  }
  if (auto sp = mlir::dyn_cast<SplatOp>(def))
    return evalInlineWithCse(sp.getInput(), {}, env, inlineVals, overrideVals,
                             foldedTrueVals, cseCache, b, freshVarFn, error,
                             fastMath, ok);
  if (auto ed = mlir::dyn_cast<ExpandDimsOp>(def)) {
    int64_t ax = ed.getAxis();
    SmallVector<std::string, 4> subCoords;
    for (size_t i = 0; i < coords.size(); ++i)
      if (static_cast<int64_t>(i) != ax)
        subCoords.push_back(coords[i]);
    return evalInlineWithCse(ed.getInput(), subCoords, env, inlineVals,
                             overrideVals, foldedTrueVals, cseCache, b,
                             freshVarFn, error, fastMath, ok);
  }
  if (auto bc = mlir::dyn_cast<BroadcastOp>(def)) {
    auto inShape = getTensorShape(bc.getInput().getType());
    SmallVector<std::string, 4> inCoords;
    size_t rankDiff =
        coords.size() >= inShape.size() ? (coords.size() - inShape.size()) : 0;
    for (size_t i = 0; i < inShape.size(); ++i)
      inCoords.push_back(inShape[i] == 1 ? "0" : coords[i + rankDiff]);
    return evalInlineWithCse(bc.getInput(), inCoords, env, inlineVals,
                             overrideVals, foldedTrueVals, cseCache, b,
                             freshVarFn, error, fastMath, ok);
  }
  if (auto perm = mlir::dyn_cast<PermuteOp>(def)) {
    auto dims = perm.getDims();
    SmallVector<std::string, 4> inCoords(dims.size(), "0");
    for (size_t outAx = 0; outAx < dims.size() && outAx < coords.size();
         ++outAx) {
      int64_t inAx = dims[outAx];
      if (inAx >= 0 && static_cast<size_t>(inAx) < inCoords.size())
        inCoords[static_cast<size_t>(inAx)] = coords[outAx];
    }
    return evalInlineWithCse(perm.getInput(), inCoords, env, inlineVals,
                             overrideVals, foldedTrueVals, cseCache, b,
                             freshVarFn, error, fastMath, ok);
  }

  std::string key =
      std::to_string(reinterpret_cast<uintptr_t>(v.getAsOpaquePointer()));
  for (const std::string &c : coords) {
    key.push_back('|');
    key += c;
  }
  if (auto cit = cseCache.find(key); cit != cseCache.end())
    return cit->second;

  SmallVector<std::string, 4> opStrs;
  for (Value opnd : def->getOperands()) {
    opStrs.push_back(evalInlineWithCse(opnd, coords, env, inlineVals,
                                       overrideVals, foldedTrueVals, cseCache,
                                       b, freshVarFn, error, fastMath, ok));
    if (!ok)
      return "0";
  }

  if (auto andOp = mlir::dyn_cast<arith::AndIOp>(def);
      andOp && getElementTypeOrSelf(andOp.getType()).isInteger(1)) {
    if (opStrs[0] == "true") {
      cseCache[key] = opStrs[1];
      return opStrs[1];
    }
    if (opStrs[1] == "true") {
      cseCache[key] = opStrs[0];
      return opStrs[0];
    }
  }

  auto exprOpt =
      emitArithOrMathExprFromStrings(def, opStrs, 1, b, error, fastMath);
  if (!exprOpt) {
    ok = false;
    return "0";
  }
  bool isHeavy = mlir::isa<arith::DivSIOp, arith::FloorDivSIOp, arith::RemSIOp,
                           arith::DivUIOp, arith::RemUIOp>(def);
  bool multiUse = !v.hasOneUse() &&
                  mlir::isa<arith::AddIOp, arith::SubIOp, arith::MulIOp,
                            arith::DivSIOp, arith::FloorDivSIOp, arith::RemSIOp,
                            arith::DivUIOp, arith::RemUIOp, arith::CmpIOp>(def);
  if (isHeavy || multiUse) {
    std::string tyStr = mlirElemTypeToMsl(getElementTypeOrSelf(v.getType()));
    std::string cv = freshVarFn("ix");
    b.line("const " + tyStr + " " + cv + " = " + *exprOpt + ";");
    cseCache[key] = cv;
    return cv;
  }
  cseCache[key] = *exprOpt;
  return *exprOpt;
}

static bool inlineDependsOnDim(Value v, int targetAxis, int activeAxis,
                               int depth = 0) {
  if (!v || depth > 24 || !isTensorValue(v))
    return false;
  Operation *def = v.getDefiningOp();
  if (!def)
    return true;
  if (mlir::isa<arith::ConstantOp, SplatOp>(def))
    return false;
  if (mlir::isa<ArangeOp>(def))
    return activeAxis == targetAxis;
  if (auto ed = mlir::dyn_cast<ExpandDimsOp>(def)) {
    int nextAx = (ed.getAxis() == 1) ? 0 : 1;
    if (activeAxis == -1)
      return inlineDependsOnDim(ed.getInput(), targetAxis, nextAx, depth + 1);
    return inlineDependsOnDim(ed.getInput(), targetAxis, nextAx, depth + 1);
  }
  if (auto bc = mlir::dyn_cast<BroadcastOp>(def)) {
    auto inShape = getTensorShape(bc.getInput().getType());
    if (inShape.size() == 2) {
      if (inShape[0] == 1 && inShape[1] > 1)
        return inlineDependsOnDim(bc.getInput(), targetAxis, 1, depth + 1);
      if (inShape[1] == 1 && inShape[0] > 1)
        return inlineDependsOnDim(bc.getInput(), targetAxis, 0, depth + 1);
    }
    return inlineDependsOnDim(bc.getInput(), targetAxis, activeAxis, depth + 1);
  }
  for (Value opnd : def->getOperands())
    if (inlineDependsOnDim(opnd, targetAxis, activeAxis, depth + 1))
      return true;
  return false;
}

static Value unwrapSimpleTensorCast(Value v) {
  while (v) {
    if (auto sp = v.getDefiningOp<SplatOp>())
      v = sp.getInput();
    else if (auto bc = v.getDefiningOp<BroadcastOp>())
      v = bc.getInput();
    else if (auto ed = v.getDefiningOp<ExpandDimsOp>())
      v = ed.getInput();
    else if (auto ext = v.getDefiningOp<arith::ExtSIOp>())
      v = ext.getIn();
    else if (auto extu = v.getDefiningOp<arith::ExtUIOp>())
      v = extu.getIn();
    else if (auto ic = v.getDefiningOp<arith::IndexCastOp>())
      v = ic.getIn();
    else
      break;
  }
  return v;
}

static bool matchConstDivRem(Value v, Value &numOut, int64_t &divOut,
                             bool &isRemOut) {
  if (!v)
    return false;
  Operation *def = v.getDefiningOp();
  if (!def)
    return false;
  auto getPosConst = [](Value c) -> std::optional<int64_t> {
    if (auto sp = c.getDefiningOp<SplatOp>())
      c = sp.getInput();
    auto cv = mlir::tenon::resolveConstInt(c);
    if (cv && *cv > 1)
      return cv;
    return std::nullopt;
  };
  if (mlir::isa<arith::DivSIOp, arith::FloorDivSIOp, arith::DivUIOp>(def)) {
    if (auto d = getPosConst(def->getOperand(1))) {
      numOut = def->getOperand(0);
      divOut = *d;
      isRemOut = false;
      return true;
    }
    return false;
  }
  if (mlir::isa<arith::RemSIOp, arith::RemUIOp>(def)) {
    if (auto d = getPosConst(def->getOperand(1))) {
      numOut = def->getOperand(0);
      divOut = *d;
      isRemOut = true;
      return true;
    }
    return false;
  }
  if (auto sub = mlir::dyn_cast<arith::SubIOp>(def)) {
    if (auto mul = sub.getRhs().getDefiningOp<arith::MulIOp>()) {
      auto checkMul = [&](Value qv, Value dv) -> bool {
        auto d = getPosConst(dv);
        if (!d)
          return false;
        Value qNum;
        int64_t qDiv = 0;
        bool qRem = false;
        if (matchConstDivRem(qv, qNum, qDiv, qRem) && !qRem && qDiv == *d &&
            qNum == sub.getLhs()) {
          numOut = qNum;
          divOut = *d;
          isRemOut = true;
          return true;
        }
        return false;
      };
      if (checkMul(mul.getLhs(), mul.getRhs()) ||
          checkMul(mul.getRhs(), mul.getLhs()))
        return true;
    }
  }
  return false;
}

struct PiecewiseNoWrapReq {
  Value colExpr;
  int64_t divisor = 1;
};

struct PiecewiseStore2DInfo {
  bool ok = false;
  std::string rowStrideExpr;
  SmallVector<PiecewiseNoWrapReq, 4> noWraps;
  SmallVector<Value, 4> rowMaskVals;
  SmallVector<Value, 4> colMaskVals;
};

static bool analyzePiecewiseContigStore2D(
    Value offsetVal, Value maskVal,
    const DenseMap<Value, std::string> &env, const DenseSet<Value> &inlineVals,
    PiecewiseStore2DInfo &out) {
  struct PW {
    bool ok = false;
    bool hasRow = false;
    bool hasColUnit = false;
    bool colDependent = false;
    bool isInvScalar = false;
    std::string scalarExpr;
    std::string rowStride;
    SmallVector<PiecewiseNoWrapReq, 2> noWraps;
  };
  auto addNoWrap = [](SmallVectorImpl<PiecewiseNoWrapReq> &dst,
                      const PiecewiseNoWrapReq &req) {
    for (const auto &e : dst)
      if (e.colExpr == req.colExpr && e.divisor == req.divisor)
        return;
    dst.push_back(req);
  };
  auto mergeNoWraps = [&](SmallVectorImpl<PiecewiseNoWrapReq> &dst,
                          ArrayRef<PiecewiseNoWrapReq> src) {
    for (const auto &e : src)
      addNoWrap(dst, e);
  };

  std::function<PW(Value, int, int)> decomp = [&](Value v, int activeAxis,
                                                  int depth) -> PW {
    PW r;
    if (!v || depth > 24)
      return r;
    if (!isTensorValue(v)) {
      r.ok = true;
      r.isInvScalar = true;
      r.scalarExpr = env.lookup(v);
      return r;
    }
    if (!inlineVals.contains(v))
      return r;
    Operation *def = v.getDefiningOp();
    if (!def)
      return r;
    if (auto cst = mlir::dyn_cast<arith::ConstantOp>(def)) {
      r.ok = true;
      r.isInvScalar = true;
      r.scalarExpr = formatConstantAttr(cst.getValue(), cst.getType(), 1);
      return r;
    }
    if (auto sp = mlir::dyn_cast<SplatOp>(def))
      return decomp(sp.getInput(), -1, depth + 1);
    if (auto ed = mlir::dyn_cast<ExpandDimsOp>(def)) {
      int nextAx = (ed.getAxis() == 1) ? 0 : 1;
      return decomp(ed.getInput(), nextAx, depth + 1);
    }
    if (auto bc = mlir::dyn_cast<BroadcastOp>(def)) {
      auto inShape = getTensorShape(bc.getInput().getType());
      int nextAx = activeAxis;
      if (inShape.size() == 2) {
        if (inShape[0] == 1 && inShape[1] > 1)
          nextAx = 1;
        else if (inShape[1] == 1 && inShape[0] > 1)
          nextAx = 0;
      }
      return decomp(bc.getInput(), nextAx, depth + 1);
    }
    if (mlir::isa<arith::ExtSIOp, arith::ExtUIOp, arith::IndexCastOp>(def)) {
      PW in = decomp(def->getOperand(0), activeAxis, depth + 1);
      if (!in.ok)
        return r;
      std::string dt = mlirElemTypeToMsl(def->getResult(0).getType());
      if (in.isInvScalar)
        in.scalarExpr = dt + "(" + in.scalarExpr + ")";
      if (in.hasRow && in.rowStride != "1")
        in.rowStride = dt + "(" + in.rowStride + ")";
      return in;
    }
    if (auto ar = mlir::dyn_cast<ArangeOp>(def)) {
      if (activeAxis == 0) {
        r.ok = true;
        r.hasRow = true;
        r.rowStride = "1";
        return r;
      }
      if (activeAxis == 1) {
        r.ok = true;
        r.hasColUnit = true;
        r.colDependent = true;
        return r;
      }
      return r;
    }
    Value num;
    int64_t div = 0;
    bool isRem = false;
    if (matchConstDivRem(v, num, div, isRem)) {
      PW n = decomp(num, activeAxis, depth + 1);
      if (!n.ok || n.hasRow || !n.hasColUnit)
        return r;
      r.ok = true;
      r.colDependent = true;
      r.hasColUnit = isRem;
      mergeNoWraps(r.noWraps, n.noWraps);
      addNoWrap(r.noWraps, PiecewiseNoWrapReq{num, div});
      return r;
    }
    if (auto add = mlir::dyn_cast<arith::AddIOp>(def)) {
      PW a = decomp(add.getLhs(), activeAxis, depth + 1);
      PW b = decomp(add.getRhs(), activeAxis, depth + 1);
      if (!a.ok || !b.ok || (a.hasRow && b.hasRow) ||
          (a.hasColUnit && b.hasColUnit))
        return r;
      r.ok = true;
      r.hasRow = a.hasRow || b.hasRow;
      r.rowStride = a.hasRow ? a.rowStride : b.rowStride;
      r.hasColUnit = a.hasColUnit || b.hasColUnit;
      r.colDependent = a.colDependent || b.colDependent;
      r.isInvScalar = a.isInvScalar && b.isInvScalar;
      if (r.isInvScalar)
        r.scalarExpr = "(" + a.scalarExpr + " + " + b.scalarExpr + ")";
      mergeNoWraps(r.noWraps, a.noWraps);
      mergeNoWraps(r.noWraps, b.noWraps);
      return r;
    }
    if (auto sub = mlir::dyn_cast<arith::SubIOp>(def)) {
      PW a = decomp(sub.getLhs(), activeAxis, depth + 1);
      PW b = decomp(sub.getRhs(), activeAxis, depth + 1);
      if (!a.ok || !b.ok || b.hasRow || b.colDependent)
        return r;
      r.ok = true;
      r.hasRow = a.hasRow;
      r.rowStride = a.rowStride;
      r.hasColUnit = a.hasColUnit;
      r.colDependent = a.colDependent;
      r.isInvScalar = a.isInvScalar && b.isInvScalar;
      if (r.isInvScalar)
        r.scalarExpr = "(" + a.scalarExpr + " - " + b.scalarExpr + ")";
      mergeNoWraps(r.noWraps, a.noWraps);
      return r;
    }
    if (auto mul = mlir::dyn_cast<arith::MulIOp>(def)) {
      PW a = decomp(mul.getLhs(), activeAxis, depth + 1);
      PW b = decomp(mul.getRhs(), activeAxis, depth + 1);
      if (!a.ok || !b.ok)
        return r;
      if (a.isInvScalar && b.isInvScalar) {
        r.ok = true;
        r.isInvScalar = true;
        r.scalarExpr = "(" + a.scalarExpr + " * " + b.scalarExpr + ")";
        return r;
      }
      PW *vecSide = nullptr;
      PW *scSide = nullptr;
      Value scVal;
      if (b.isInvScalar && !a.isInvScalar) {
        vecSide = &a;
        scSide = &b;
        scVal = mul.getRhs();
      } else if (a.isInvScalar && !b.isInvScalar) {
        vecSide = &b;
        scSide = &a;
        scVal = mul.getLhs();
      } else {
        return r;
      }
      if (vecSide->hasColUnit) {
        auto c = mlir::tenon::resolveConstInt(unwrapSimpleTensorCast(scVal));
        if (!c || *c != 1)
          return r;
      }
      r.ok = true;
      r.hasRow = vecSide->hasRow;
      if (r.hasRow) {
        r.rowStride = (vecSide->rowStride == "1")
                          ? scSide->scalarExpr
                          : ("(" + vecSide->rowStride + " * " +
                             scSide->scalarExpr + ")");
      }
      r.hasColUnit = vecSide->hasColUnit;
      r.colDependent = vecSide->colDependent;
      mergeNoWraps(r.noWraps, vecSide->noWraps);
      return r;
    }
    return r;
  };

  PW off = decomp(offsetVal, -1, 0);
  if (!off.ok || !off.hasRow || !off.hasColUnit || off.rowStride.empty())
    return false;

  // Verify mask is a conjunction of convex row-only or col-only comparisons.
  std::function<bool(Value, int, int)> parseMask = [&](Value m, int ax,
                                                       int depth) -> bool {
    if (!m)
      return true;
    if (depth > 16)
      return false;
    if (!isTensorValue(m))
      return true;
    if (!inlineVals.contains(m))
      return false;
    Operation *def = m.getDefiningOp();
    if (!def)
      return false;
    if (auto sp = mlir::dyn_cast<SplatOp>(def))
      return parseMask(sp.getInput(), -1, depth + 1);
    if (auto bc = mlir::dyn_cast<BroadcastOp>(def)) {
      auto inShape = getTensorShape(bc.getInput().getType());
      int nextAx = ax;
      if (inShape.size() == 2) {
        if (inShape[0] == 1 && inShape[1] > 1)
          nextAx = 1;
        else if (inShape[1] == 1 && inShape[0] > 1)
          nextAx = 0;
      }
      return parseMask(bc.getInput(), nextAx, depth + 1);
    }
    if (auto ed = mlir::dyn_cast<ExpandDimsOp>(def)) {
      int nextAx = (ed.getAxis() == 1) ? 0 : 1;
      return parseMask(ed.getInput(), nextAx, depth + 1);
    }
    if (auto andOp = mlir::dyn_cast<arith::AndIOp>(def))
      return parseMask(andOp.getLhs(), ax, depth + 1) &&
             parseMask(andOp.getRhs(), ax, depth + 1);
    if (auto cmp = mlir::dyn_cast<arith::CmpIOp>(def)) {
      auto pred = cmp.getPredicate();
      if (pred == arith::CmpIPredicate::eq || pred == arith::CmpIPredicate::ne)
        return false;
      PW l = decomp(cmp.getLhs(), ax, 0);
      PW r = decomp(cmp.getRhs(), ax, 0);
      if (!l.ok || !r.ok)
        return false;
      bool rowSide = l.hasRow || r.hasRow;
      bool colSide = l.colDependent || r.colDependent;
      if (rowSide && colSide)
        return false;
      if (rowSide) {
        out.rowMaskVals.push_back(m);
        return true;
      }
      if (colSide && (l.hasColUnit || r.hasColUnit)) {
        out.colMaskVals.push_back(m);
        return true;
      }
      return false;
    }
    return false;
  };

  if (maskVal && !parseMask(maskVal, -1, 0))
    return false;

  out.ok = true;
  out.rowStrideExpr = off.rowStride;
  out.noWraps = std::move(off.noWraps);
  return true;
}

bool TilePipelineEmitter::emitDirectStoreSgmmFrag(
    StoreOp storeOp, const SgmmFragInfo &frag,
    const DenseMap<Value, std::string> &env, const DenseSet<Value> &inlineVals,
    const DenseMap<Value, Value> &rowBroadcastSrc) {
  const SgmmStepPlan &sp = frag.plan;
  std::string base = env.lookup(storeOp.getBase());
  Type outElemTy = getElementTypeOrSelf(storeOp.getValue().getType());
  std::string outMsl = mlirElemTypeToMsl(outElemTy);
  bool outIsF32 = outElemTy.isF32();
  bool outIsF16 = outElemTy.isF16();
  uint32_t totalActiveSg = sp.activeSg * sp.splitK;
  bool guardSg = (totalActiveSg > 0u && totalActiveSg < numSg_);

  b_.line("{");
  b_.indent();
  if (guardSg) {
    b_.line("if (tenon_sgid < " + std::to_string(totalActiveSg) + "u) {");
    b_.indent();
  }
  b_.line("const uint sg_r0 = (tenon_sgid / " + std::to_string(sp.sgN) +
          "u) * " + std::to_string(sp.tm * 8u) + "u;");
  b_.line("const uint sg_c0 = (tenon_sgid % " + std::to_string(sp.sgN) +
          "u) * " + std::to_string(sp.tn * 8u) + "u;");

  auto fragFloat2Expr = [&](uint32_t idx) -> std::string {
    if (frag.isMma2)
      return frag.varName + "[" + std::to_string(idx) + "]";
    return "reinterpret_cast<thread float2&>(" + frag.varName + "[" +
           std::to_string(idx) + "].thread_elements())";
  };

  // Precompute per-row coordinate and optional fused 1D bias value once per i.
  std::vector<std::string> rowVars(sp.tm);
  std::vector<std::string> biasVars(sp.tm);
  bool evalOk = true;
  std::unordered_map<std::string, std::string> rowCse;
  DenseMap<Value, std::string> emptyOv;
  DenseSet<Value> emptyTrue;
  auto freshFn = [&](const std::string &p) { return freshVar(p); };
  for (uint32_t i = 0u; i < sp.tm; ++i) {
    rowVars[i] = freshVar("er");
    std::string rExpr =
        (i == 0u) ? "(sg_r0 + tenon_fr)"
                  : ("(sg_r0 + " + std::to_string(i * 8u) + "u + tenon_fr)");
    b_.line("const uint " + rowVars[i] + " = " + rExpr + ";");
    if (LoadOp biasLd = frag.fusedBiasLoad) {
      biasVars[i] = freshVar("ebv");
      std::string bBase = env.lookup(biasLd.getBase());
      SmallVector<std::string, 1> rc{"int(" + rowVars[i] + ")"};
      std::string bOff = evalInlineWithCse(
          biasLd.getOffset(), rc, env, inlineVals, emptyOv,
          emptyTrue, rowCse, b_, freshFn, error_, fastMath_, evalOk);
      std::string bVal;
      if (biasLd.getMask()) {
        std::string bm = evalInlineWithCse(
            biasLd.getMask(), rc, env, inlineVals, emptyOv,
            emptyTrue, rowCse, b_, freshFn, error_, fastMath_, evalOk);
        std::string bo =
            biasLd.getOther()
                ? evalInlineWithCse(biasLd.getOther(), rc, env,
                                    inlineVals, emptyOv, emptyTrue, rowCse, b_,
                                    freshFn, error_, fastMath_, evalOk)
                : "0.0f";
        bVal = "((" + bm + ") ? float(" + bBase + "[" + bOff + "]) : float(" +
               bo + "))";
      } else {
        bVal = "float(" + bBase + "[" + bOff + "])";
      }
      if (!evalOk)
        return false;
      b_.line("const float " + biasVars[i] + " = " + bVal + ";");
    }
  }

  auto addedVal = [&](uint32_t i, uint32_t j) -> std::string {
    std::string f2 = fragFloat2Expr(i * sp.tn + j);
    return biasVars[i].empty() ? f2 : ("(" + f2 + " + " + biasVars[i] + ")");
  };

  // Fast path A: Row-contiguous 2D store (e.g., GEMM / MoE grouped GEMM).
  RowContig2DInfo ci;
  if ((outIsF32 || outIsF16) &&
      analyzeRowContig2D(storeOp.getOffset(), storeOp.getMask(), Value(),
                         outElemTy, env, inlineVals, rowBroadcastSrc,
                         /*allowRowBroadcastInRowExpr=*/false, ci)) {
    std::string p2Ty = outIsF32 ? "packed_float2" : "packed_half2";
    auto pack2 = [&](const std::string &f2Expr) {
      return outIsF32 ? ("packed_float2(" + f2Expr + ")")
                      : ("packed_half2(half2(" + f2Expr + "))");
    };
    std::string tileFast;
    auto andCond = [](std::string &c, const std::string &s) {
      if (!s.empty())
        c = c.empty() ? s : ("(" + c + " && " + s + ")");
    };
    if (!ci.colStrideIsOne)
      andCond(tileFast, "(" + ci.colStrideExpr + " == 1)");
    if (ci.hasRowMask && ci.rowMaskConvex) {
      andCond(tileFast, ci.rowMaskFn("0u", "0u"));
      andCond(tileFast, ci.rowMaskFn(std::to_string(sp.mStep - 1u) + "u", "0u"));
    }
    andCond(tileFast, buildColVecGuard(ci, "0u", sp.nStep));

    auto emitFastBody = [&]() {
      if ((outIsF32 || outIsF16) && ci.hasLinearRowStride &&
          ci.colStrideIsOne) {
        b_.requireSimdgroupMatrix();
        std::string fragTy =
            outIsF32 ? "simdgroup_float8x8" : "simdgroup_half8x8";
        std::string rsV = freshVar("ers");
        b_.line("const long " + rsV + " = long(" + ci.rowStrideExpr + ");");
        std::string base0E = ci.rowBaseFn("0u", "0u");
        std::string col0E =
            (ci.colConst == 0)
                ? "long(sg_c0)"
                : ("long(int(sg_c0) + " + std::to_string(ci.colConst) + ")");
        std::string odV = freshVar("od");
        b_.line("device " + outMsl + "* " + odV + " = " + base + " + long(" +
                base0E + ") + long(sg_r0) * " + rsV + " + " + col0E + ";");
        for (uint32_t i = 0u; i < sp.tm; ++i) {
          for (uint32_t j = 0u; j < sp.tn; ++j) {
            std::string valE = addedVal(i, j);
            std::string dstE = odV;
            if (i > 0u)
              dstE += " + long(" + std::to_string(i * 8u) + "u) * " + rsV;
            if (j > 0u)
              dstE += " + long(" + std::to_string(j * 8u) + "u)";
            if (outIsF32) {
              b_.line("{ " + fragTy +
                      " cm; reinterpret_cast<thread float2&>(cm.thread_elements()) = " +
                      valE + "; simdgroup_store(cm, " + dstE + ", ulong(" +
                      rsV + ")); }");
            } else {
              b_.line("{ " + fragTy +
                      " cm; reinterpret_cast<thread half2&>(cm.thread_elements()) = half2(" +
                      valE + "); simdgroup_store(cm, " + dstE + ", ulong(" +
                      rsV + ")); }");
            }
          }
        }
        return;
      }
      for (uint32_t i = 0u; i < sp.tm; ++i) {
        std::string rb = freshVar("erb");
        b_.line("const long " + rb + " = long(" + ci.rowBaseFn(rowVars[i], "0u") +
                ");");
        for (uint32_t j = 0u; j < sp.tn; ++j) {
          std::string cOff =
              "(sg_c0 + " + std::to_string(j * 8u) + "u + tenon_fc)";
          std::string colLong =
              (ci.colConst == 0)
                  ? ("long(" + cOff + ")")
                  : ("long(int(" + cOff + ") + " + std::to_string(ci.colConst) +
                     ")");
          b_.line("*(device " + p2Ty + "*)(" + base + " + " + rb + " + " +
                  colLong + ") = " + pack2(addedVal(i, j)) + ";");
        }
      }
    };

    auto emitSafeBody = [&]() {
      for (uint32_t i = 0u; i < sp.tm; ++i) {
        std::string rm = ci.hasRowMask ? ci.rowMaskFn(rowVars[i], "0u") : "";
        if (!rm.empty()) {
          b_.line("if (" + rm + ") {");
          b_.indent();
        }
        std::string rb = freshVar("erb");
        b_.line("const long " + rb + " = long(" + ci.rowBaseFn(rowVars[i], "0u") +
                ");");
        for (uint32_t j = 0u; j < sp.tn; ++j) {
          std::string c0 = freshVar("ec");
          b_.line("const uint " + c0 + " = sg_c0 + " + std::to_string(j * 8u) +
                  "u + tenon_fc;");
          std::string vVar = freshVar("ev");
          b_.line("const float2 " + vVar + " = " + addedVal(i, j) + ";");
          for (uint32_t laneC = 0u; laneC < 2u; ++laneC) {
            std::string ce = (laneC == 0u) ? c0 : ("(" + c0 + " + 1u)");
            std::string cg = buildColElemGuard(ci, ce);
            std::string eOff =
                ci.colStrideIsOne
                    ? (rb + " + long(int(" + ce + ") + " +
                       std::to_string(ci.colConst) + ")")
                    : (rb + " + long(int(" + ce + ") + " +
                       std::to_string(ci.colConst) + ") * long(" +
                       ci.colStrideExpr + ")");
            std::string elem =
                outMsl + "(" + vVar + (laneC == 0u ? ".x)" : ".y)");
            std::string st = base + "[" + eOff + "] = " + elem + ";";
            b_.line(cg.empty() ? st : ("if (" + cg + ") " + st));
          }
        }
        if (!rm.empty()) {
          b_.dedent();
          b_.line("}");
        }
      }
    };

    if (tileFast.empty()) {
      emitFastBody();
    } else if (!ci.hasRowMask || ci.rowMaskConvex) {
      b_.line("if (" + tileFast + ") {");
      b_.indent();
      emitFastBody();
      b_.dedent();
      b_.line("} else {");
      b_.indent();
      emitSafeBody();
      b_.dedent();
      b_.line("}");
    } else {
      emitSafeBody();
    }
    if (guardSg) {
      b_.dedent();
      b_.line("}");
    }
    b_.dedent();
    b_.line("}");
    return true;
  }

  // Fast path B0: Piecewise-affine 2D store (e.g., NCHW/reshaped outputs)
  // that becomes stride-1 contiguous whenever tile columns do not wrap any
  // div/rem boundary and endpoint masks hold -> hardware simdgroup_store!
  PiecewiseStore2DInfo pw;
  bool hasPwFast = (outIsF32 || outIsF16) &&
                   analyzePiecewiseContigStore2D(storeOp.getOffset(),
                                                 storeOp.getMask(), env,
                                                 inlineVals, pw);
  if (hasPwFast) {
    std::unordered_map<std::string, std::string> pwCse;
    SmallVector<std::string, 2> c00{"0", "0"};
    std::string guard;
    auto andG = [&](const std::string &s) {
      if (!s.empty() && s != "true")
        guard = guard.empty() ? s : ("(" + guard + " && " + s + ")");
    };
    auto coordsFor = [](Value v, const std::string &r, const std::string &c,
                        bool col1D) -> SmallVector<std::string, 2> {
      auto rtt = mlir::dyn_cast<RankedTensorType>(v.getType());
      if (rtt && rtt.getRank() == 1)
        return SmallVector<std::string, 2>{col1D ? c : r};
      return SmallVector<std::string, 2>{r, c};
    };
    for (const auto &nw : pw.noWraps) {
      std::string b0 = evalInlineWithCse(
          nw.colExpr, coordsFor(nw.colExpr, "0", "0", true), env, inlineVals,
          emptyOv, emptyTrue, pwCse, b_, freshFn, error_, fastMath_, evalOk);
      if (!evalOk)
        return false;
      std::string bv = freshVar("nwb"), qv = freshVar("nwq"),
                  rv = freshVar("nwr");
      b_.line("const int " + bv + " = " + b0 + ";");
      b_.line("const int " + qv + " = int(uint(" + bv + ") / " +
              std::to_string(nw.divisor) + "u);");
      b_.line("const int " + rv + " = " + bv + " - " + qv + " * " +
              std::to_string(nw.divisor) + ";");
      andG("(" + bv + " >= 0)");
      andG("((" + rv + " + " + std::to_string(sp.nStep) + ") <= " +
           std::to_string(nw.divisor) + ")");
    }
    if (storeOp.getMask()) {
      for (Value rm : pw.rowMaskVals) {
        std::string g0 = evalInlineWithCse(
            rm, coordsFor(rm, "0", "0", false), env, inlineVals, emptyOv,
            emptyTrue, pwCse, b_, freshFn, error_, fastMath_, evalOk);
        std::string g1 = evalInlineWithCse(
            rm, coordsFor(rm, std::to_string(sp.mStep - 1u), "0", false), env,
            inlineVals, emptyOv, emptyTrue, pwCse, b_, freshFn, error_,
            fastMath_, evalOk);
        if (!evalOk)
          return false;
        andG(g0);
        andG(g1);
      }
      for (Value cm : pw.colMaskVals) {
        std::string g0 = evalInlineWithCse(
            cm, coordsFor(cm, "0", "0", true), env, inlineVals, emptyOv,
            emptyTrue, pwCse, b_, freshFn, error_, fastMath_, evalOk);
        std::string g1 = evalInlineWithCse(
            cm, coordsFor(cm, "0", std::to_string(sp.nStep - 1u), true), env,
            inlineVals, emptyOv, emptyTrue, pwCse, b_, freshFn, error_,
            fastMath_, evalOk);
        if (!evalOk)
          return false;
        andG(g0);
        andG(g1);
      }
    }
    b_.line("if (" + (guard.empty() ? std::string("true") : guard) + ") {");
    b_.indent();
    b_.requireSimdgroupMatrix();
    std::string off00 = evalInlineWithCse(
        storeOp.getOffset(), c00, env, inlineVals, emptyOv, emptyTrue, pwCse,
        b_, freshFn, error_, fastMath_, evalOk);
    if (!evalOk)
      return false;
    std::string fragTy = outIsF32 ? "simdgroup_float8x8" : "simdgroup_half8x8";
    std::string rsV = freshVar("ers");
    b_.line("const long " + rsV + " = long(" + pw.rowStrideExpr + ");");
    std::string odV = freshVar("od");
    b_.line("device " + outMsl + "* " + odV + " = " + base + " + long(" +
            off00 + ") + long(sg_r0) * " + rsV + " + long(sg_c0);");
    for (uint32_t i = 0u; i < sp.tm; ++i) {
      for (uint32_t j = 0u; j < sp.tn; ++j) {
        std::string valE = addedVal(i, j);
        std::string dstE = odV;
        if (i > 0u)
          dstE += " + long(" + std::to_string(i * 8u) + "u) * " + rsV;
        if (j > 0u)
          dstE += " + long(" + std::to_string(j * 8u) + "u)";
        if (outIsF32) {
          b_.line("{ " + fragTy +
                  " cm; reinterpret_cast<thread float2&>(cm.thread_elements()) = " +
                  valE + "; simdgroup_store(cm, " + dstE + ", ulong(" + rsV +
                  ")); }");
        } else {
          b_.line("{ " + fragTy +
                  " cm; reinterpret_cast<thread half2&>(cm.thread_elements()) = half2(" +
                  valE + "); simdgroup_store(cm, " + dstE + ", ulong(" + rsV +
                  ")); }");
        }
      }
    }
    b_.dedent();
    b_.line("} else {");
    b_.indent();
  }

  // General path B: Arbitrary 2D store offset/mask (e.g., NCHW Conv2D output).
  // Hoist col-only CSE subexpressions once per j outside the i=0..tm-1 loop,
  // and emit packed_float2/packed_half2 when off1 == off0 + 1.
  std::string p2Ty = outIsF32 ? "packed_float2" : "packed_half2";
  for (uint32_t j = 0u; j < sp.tn; ++j) {
    b_.line("{");
    b_.indent();
    std::string c0 = freshVar("ec0"), c1 = freshVar("ec1");
    b_.line("const uint " + c0 + " = sg_c0 + " + std::to_string(j * 8u) +
            "u + tenon_fc;");
    b_.line("const uint " + c1 + " = " + c0 + " + 1u;");
    std::unordered_map<std::string, std::string> jCse;
    for (uint32_t i = 0u; i < sp.tm; ++i) {
      SmallVector<std::string, 2> co0{"int(" + rowVars[i] + ")",
                                      "int(" + c0 + ")"};
      SmallVector<std::string, 2> co1{"int(" + rowVars[i] + ")",
                                      "int(" + c1 + ")"};
      std::string off0 = evalInlineWithCse(
          storeOp.getOffset(), co0, env, inlineVals, emptyOv, emptyTrue, jCse,
          b_, freshFn, error_, fastMath_, evalOk);
      std::string off1 = evalInlineWithCse(
          storeOp.getOffset(), co1, env, inlineVals, emptyOv, emptyTrue, jCse,
          b_, freshFn, error_, fastMath_, evalOk);
      std::string m0 =
          storeOp.getMask()
              ? evalInlineWithCse(storeOp.getMask(), co0, env, inlineVals,
                                  emptyOv, emptyTrue, jCse, b_, freshFn, error_,
                                  fastMath_, evalOk)
              : "true";
      std::string m1 =
          storeOp.getMask()
              ? evalInlineWithCse(storeOp.getMask(), co1, env, inlineVals,
                                  emptyOv, emptyTrue, jCse, b_, freshFn, error_,
                                  fastMath_, evalOk)
              : "true";
      if (!evalOk)
        return false;
      std::string o0V = freshVar("eo0"), o1V = freshVar("eo1"),
                  vV = freshVar("ev");
      b_.line("const float2 " + vV + " = " + addedVal(i, j) + ";");
      b_.line("const long " + o0V + " = long(" + off0 + ");");
      b_.line("const long " + o1V + " = long(" + off1 + ");");
      if (outIsF32 || outIsF16) {
        std::string pk = outIsF32 ? ("packed_float2(" + vV + ")")
                                  : ("packed_half2(half2(" + vV + "))");
        std::string bothM = (m0 == "true" && m1 == "true")
                                ? ""
                                : ("(" + m0 + ") && (" + m1 + ") && ");
        b_.line("if (" + bothM + o1V + " == " + o0V + " + 1L) {");
        b_.indent();
        b_.line("*(device " + p2Ty + "*)(" + base + " + " + o0V + ") = " + pk +
                ";");
        b_.dedent();
        b_.line("} else {");
        b_.indent();
        b_.line(m0 == "true"
                    ? (base + "[" + o0V + "] = " + outMsl + "(" + vV + ".x);")
                    : ("if (" + m0 + ") " + base + "[" + o0V + "] = " + outMsl +
                       "(" + vV + ".x);"));
        b_.line(m1 == "true"
                    ? (base + "[" + o1V + "] = " + outMsl + "(" + vV + ".y);")
                    : ("if (" + m1 + ") " + base + "[" + o1V + "] = " + outMsl +
                       "(" + vV + ".y);"));
        b_.dedent();
        b_.line("}");
      } else {
        b_.line(m0 == "true"
                    ? (base + "[" + o0V + "] = " + outMsl + "(" + vV + ".x);")
                    : ("if (" + m0 + ") " + base + "[" + o0V + "] = " + outMsl +
                       "(" + vV + ".x);"));
        b_.line(m1 == "true"
                    ? (base + "[" + o1V + "] = " + outMsl + "(" + vV + ".y);")
                    : ("if (" + m1 + ") " + base + "[" + o1V + "] = " + outMsl +
                       "(" + vV + ".y);"));
      }
    }
    b_.dedent();
    b_.line("}");
  }
  if (hasPwFast) {
    b_.dedent();
    b_.line("}");
  }
  if (guardSg) {
    b_.dedent();
    b_.line("}");
  }
  b_.dedent();
  b_.line("}");
  return true;
}

static bool extractIvLinearCoeff(
    Value v, Value iv, scf::ForOp forOp,
    const DenseMap<Value, std::string> &env, const DenseSet<Value> &inlineVals,
    bool &hasIv, std::string &coeffExpr, std::optional<int64_t> &coeffConst,
    int depth = 0) {
  hasIv = false;
  coeffExpr.clear();
  coeffConst = std::nullopt;
  if (!v || depth > 24)
    return false;
  if (v == iv) {
    hasIv = true;
    coeffExpr = "1";
    coeffConst = 1;
    return true;
  }
  if (!isTensorValue(v)) {
    Operation *def = v.getDefiningOp();
    if (!def || !forOp->isAncestor(def) || mlir::isa<arith::ConstantOp>(def))
      return true;
    return false;
  }
  if (!inlineVals.contains(v))
    return false;
  Operation *def = v.getDefiningOp();
  if (!def)
    return false;
  if (mlir::isa<arith::ConstantOp, ArangeOp>(def))
    return true;
  if (mlir::isa<SplatOp, BroadcastOp, ExpandDimsOp, arith::ExtSIOp,
                arith::ExtUIOp, arith::IndexCastOp>(def)) {
    return extractIvLinearCoeff(def->getOperand(0), iv, forOp, env, inlineVals,
                                hasIv, coeffExpr, coeffConst, depth + 1);
  }
  if (auto add = mlir::dyn_cast<arith::AddIOp>(def)) {
    bool hA = false, hB = false;
    std::string cA, cB;
    std::optional<int64_t> kA, kB;
    if (!extractIvLinearCoeff(add.getLhs(), iv, forOp, env, inlineVals, hA, cA,
                              kA, depth + 1) ||
        !extractIvLinearCoeff(add.getRhs(), iv, forOp, env, inlineVals, hB, cB,
                              kB, depth + 1))
      return false;
    if (hA && hB)
      return false;
    hasIv = hA || hB;
    coeffExpr = hA ? cA : cB;
    coeffConst = hA ? kA : kB;
    return true;
  }
  if (auto sub = mlir::dyn_cast<arith::SubIOp>(def)) {
    bool hA = false, hB = false;
    std::string cA, cB;
    std::optional<int64_t> kA, kB;
    if (!extractIvLinearCoeff(sub.getLhs(), iv, forOp, env, inlineVals, hA, cA,
                              kA, depth + 1) ||
        !extractIvLinearCoeff(sub.getRhs(), iv, forOp, env, inlineVals, hB, cB,
                              kB, depth + 1))
      return false;
    if (hB)
      return false;
    hasIv = hA;
    coeffExpr = cA;
    coeffConst = kA;
    return true;
  }
  if (auto mul = mlir::dyn_cast<arith::MulIOp>(def)) {
    bool hA = false, hB = false;
    std::string cA, cB;
    std::optional<int64_t> kA, kB;
    if (!extractIvLinearCoeff(mul.getLhs(), iv, forOp, env, inlineVals, hA, cA,
                              kA, depth + 1) ||
        !extractIvLinearCoeff(mul.getRhs(), iv, forOp, env, inlineVals, hB, cB,
                              kB, depth + 1))
      return false;
    if (hA && hB)
      return false;
    if (!hA && !hB)
      return true;
    Value scVal = hA ? mul.getRhs() : mul.getLhs();
    Value scBase = unwrapSimpleTensorCast(scVal);
    if (isTensorValue(scBase) && !scBase.getDefiningOp<arith::ConstantOp>())
      return false;
    std::string scStr;
    if (auto cst = scBase.getDefiningOp<arith::ConstantOp>())
      scStr = formatConstantAttr(cst.getValue(), cst.getType(), 1);
    else if (!isTensorValue(scBase))
      scStr = env.lookup(scBase);
    else
      return false;
    if (scStr.empty())
      return false;
    auto scConst = mlir::tenon::resolveConstInt(scBase);
    hasIv = true;
    std::string baseC = hA ? cA : cB;
    auto baseK = hA ? kA : kB;
    coeffExpr = (baseC == "1") ? scStr : ("(" + baseC + " * " + scStr + ")");
    if (baseK && scConst)
      coeffConst = (*baseK) * (*scConst);
    return true;
  }
  return false;
}

static bool isExprDiv4AtVec4(Value v, func::FuncOp fn, Value iv,
                             std::optional<int64_t> lbConst, int64_t stepConst,
                             int activeAxis, int depth = 0) {
  if (!v || depth > 24)
    return false;
  if (v == iv)
    return lbConst.has_value() && ((*lbConst % 4) == 0) &&
           ((stepConst % 4) == 0);
  if (auto arg = mlir::dyn_cast<BlockArgument>(v)) {
    if (arg.getOwner() == &fn.front()) {
      if (getArgDivisibility(fn, arg.getArgNumber()) >= 4)
        return true;
      if (auto cv = getArgConstVal(fn, arg.getArgNumber()))
        return (*cv % 4) == 0;
    }
    return false;
  }
  Operation *def = v.getDefiningOp();
  if (!def)
    return false;
  if (auto cst = mlir::dyn_cast<arith::ConstantOp>(def)) {
    if (auto c = mlir::tenon::resolveConstInt(v))
      return (*c % 4) == 0;
    return false;
  }
  if (auto ar = mlir::dyn_cast<ArangeOp>(def))
    return (activeAxis == 1) && ((ar.getStart() % 4) == 0);
  if (auto sp = mlir::dyn_cast<SplatOp>(def))
    return isExprDiv4AtVec4(sp.getInput(), fn, iv, lbConst, stepConst, -1,
                            depth + 1);
  if (auto ed = mlir::dyn_cast<ExpandDimsOp>(def)) {
    int nextAx = (ed.getAxis() == 1) ? 0 : 1;
    return isExprDiv4AtVec4(ed.getInput(), fn, iv, lbConst, stepConst, nextAx,
                            depth + 1);
  }
  if (auto bc = mlir::dyn_cast<BroadcastOp>(def)) {
    auto inShape = getTensorShape(bc.getInput().getType());
    int nextAx = activeAxis;
    if (inShape.size() == 2) {
      if (inShape[0] == 1 && inShape[1] > 1)
        nextAx = 1;
      else if (inShape[1] == 1 && inShape[0] > 1)
        nextAx = 0;
    }
    return isExprDiv4AtVec4(bc.getInput(), fn, iv, lbConst, stepConst, nextAx,
                            depth + 1);
  }
  if (mlir::isa<arith::ExtSIOp, arith::ExtUIOp, arith::IndexCastOp>(def))
    return isExprDiv4AtVec4(def->getOperand(0), fn, iv, lbConst, stepConst,
                            activeAxis, depth + 1);
  if (mlir::isa<arith::AddIOp, arith::SubIOp>(def))
    return isExprDiv4AtVec4(def->getOperand(0), fn, iv, lbConst, stepConst,
                            activeAxis, depth + 1) &&
           isExprDiv4AtVec4(def->getOperand(1), fn, iv, lbConst, stepConst,
                            activeAxis, depth + 1);
  if (auto mul = mlir::dyn_cast<arith::MulIOp>(def))
    return isExprDiv4AtVec4(mul.getLhs(), fn, iv, lbConst, stepConst,
                            activeAxis, depth + 1) ||
           isExprDiv4AtVec4(mul.getRhs(), fn, iv, lbConst, stepConst,
                            activeAxis, depth + 1);
  return false;
}

struct SeparableDigitBound {
  int digitIdx = 0; // 0=qTop, 1=rMid, 2=rLow
  Value colVal;
  std::string upperExpr;
  std::optional<int64_t> upperConst;
  std::string hcVar; // emitted hoisted int local
};

struct SeparableGatherPlan {
  bool ok = false;
  bool is3Digit = false;
  int64_t d0 = 0;  // innermost radix (rLow in [0, d0-1])
  int64_t d1 = 0;  // middle radix when is3Digit (rMid in [0, d1-1])
  int64_t d01 = 0; // d0 * d1 (or d0 when 2-digit)
  // Strides for (qTop, rMid, rLow) in offset; empty string means 0.
  std::string digitStride[3];
  std::optional<int64_t> digitStrideConst[3];
  SmallVector<std::pair<Value, std::string>, 8> colTerms;
  SmallVector<Value, 4> colMasks;
  SmallVector<SeparableDigitBound, 4> digitBounds;
  std::string otherExpr;
  // Emitted hoisted locals
  std::string hcBaseVar;
  std::string hcColOkVar;
  std::string warpIntVar;
};

static bool analyzeSeparableMixedRadixGather(
    scf::ForOp forOp, LoadOp rhsLd, const DenseMap<Value, std::string> &env,
    const DenseSet<Value> &inlineVals, const DenseSet<Value> &peeledKTrueVals,
    const std::function<bool(Value)> &isOutsideLoop,
    SeparableGatherPlan &out) {
  auto rTy = mlir::cast<RankedTensorType>(rhsLd.getResult().getType());
  if (!rTy.getElementType().isF32() || (rTy.getDimSize(0) % 4) != 0)
    return false;

  // Resolve scalar `other` expression (must be loop- and col-invariant).
  Value othCur = unwrapSimpleTensorCast(rhsLd.getOther());
  if (!othCur) {
    out.otherExpr = "0.0f";
  } else if (auto cst = othCur.getDefiningOp<arith::ConstantOp>()) {
    out.otherExpr =
        "float(" + formatConstantAttr(cst.getValue(), cst.getType(), 1) + ")";
  } else if (!isTensorValue(othCur)) {
    out.otherExpr = "float(" + env.lookup(othCur) + ")";
  } else {
    return false;
  }

  Value iv = forOp.getInductionVar();

  auto isLoopInvScalar = [&](Value v, std::string &exprOut,
                             std::optional<int64_t> &constOut) -> bool {
    Value u = unwrapSimpleTensorCast(v);
    if (!u)
      return false;
    if (auto cst = u.getDefiningOp<arith::ConstantOp>()) {
      exprOut = formatConstantAttr(cst.getValue(), cst.getType(), 1);
      constOut = mlir::tenon::resolveConstInt(u);
      return true;
    }
    if (!isTensorValue(u)) {
      Operation *d = u.getDefiningOp();
      if (!d || !forOp->isAncestor(d)) {
        exprOut = env.lookup(u);
        constOut = mlir::tenon::resolveConstInt(u);
        return !exprOut.empty();
      }
    }
    return false;
  };

  auto isKAddArange = [&](Value v, int activeAxis) -> bool {
    Value cur = v;
    int ax = activeAxis;
    while (cur) {
      if (auto ed = cur.getDefiningOp<ExpandDimsOp>()) {
        ax = (ed.getAxis() == 1) ? 0 : 1;
        cur = ed.getInput();
      } else if (auto bc = cur.getDefiningOp<BroadcastOp>()) {
        auto sh = getTensorShape(bc.getInput().getType());
        if (sh.size() == 2) {
          if (sh[0] == 1 && sh[1] > 1)
            ax = 1;
          else if (sh[1] == 1 && sh[0] > 1)
            ax = 0;
        }
        cur = bc.getInput();
      } else if (mlir::isa_and_nonnull<arith::ExtSIOp, arith::ExtUIOp,
                                       arith::IndexCastOp>(
                     cur.getDefiningOp())) {
        cur = cur.getDefiningOp()->getOperand(0);
      } else {
        break;
      }
    }
    auto add = cur ? cur.getDefiningOp<arith::AddIOp>() : nullptr;
    if (!add)
      return false;
    auto checkPair = [&](Value a, Value b) -> bool {
      if (unwrapSimpleTensorCast(a) != iv)
        return false;
      auto ar = b.getDefiningOp<ArangeOp>();
      return ar && ar.getStart() == 0 && (ax == 0 || ax == -1);
    };
    return checkPair(add.getLhs(), add.getRhs()) ||
           checkPair(add.getRhs(), add.getLhs());
  };

  // Record observed radix parameters as we match digits.
  int64_t obsD0 = 0, obsD1 = 0, obsD01 = 0;
  bool obs3Digit = false;
  auto recordRadix = [&](int64_t d0, int64_t d1, int64_t d01,
                         bool is3) -> bool {
    if (d0 > 0) {
      if (obsD0 > 0 && obsD0 != d0)
        return false;
      obsD0 = d0;
    }
    if (d1 > 0) {
      if (obsD1 > 0 && obsD1 != d1)
        return false;
      obsD1 = d1;
    }
    if (d01 > 0) {
      if (obsD01 > 0 && obsD01 != d01)
        return false;
      obsD01 = d01;
    }
    if (is3)
      obs3Digit = true;
    return true;
  };

  // Match a value as one of the mixed-radix digits (0=qTop, 1=rMid, 2=rLow).
  auto matchDigit = [&](Value v, int activeAxis, int &digitOut) -> bool {
    Value cur = v;
    int ax = activeAxis;
    while (cur) {
      if (auto ed = cur.getDefiningOp<ExpandDimsOp>()) {
        ax = (ed.getAxis() == 1) ? 0 : 1;
        cur = ed.getInput();
      } else if (auto bc = cur.getDefiningOp<BroadcastOp>()) {
        auto sh = getTensorShape(bc.getInput().getType());
        if (sh.size() == 2) {
          if (sh[0] == 1 && sh[1] > 1)
            ax = 1;
          else if (sh[1] == 1 && sh[0] > 1)
            ax = 0;
        }
        cur = bc.getInput();
      } else if (mlir::isa_and_nonnull<arith::ExtSIOp, arith::ExtUIOp,
                                       arith::IndexCastOp>(
                     cur.getDefiningOp())) {
        cur = cur.getDefiningOp()->getOperand(0);
      } else {
        break;
      }
    }
    Value num;
    int64_t div = 0;
    bool isRem = false;
    if (!matchConstDivRem(cur, num, div, isRem))
      return false;
    if (isKAddArange(num, ax)) {
      if (isRem) {
        if (!recordRadix(div, 0, 0, false))
          return false;
        digitOut = 2; // rLow
        return true;
      }
      // Quotient of k / D: could be qTop (with D = d01 or d0).
      if (!recordRadix(0, 0, div, false))
        return false;
      digitOut = 0; // qTop
      return true;
    }
    Value num2;
    int64_t divOuter = 0;
    bool isRemOuter = false;
    if (matchConstDivRem(num, num2, divOuter, isRemOuter) &&
        isKAddArange(num2, ax)) {
      if (isRemOuter) {
        // Top-down: num = k % D01, cur = num / D0 (rMid) or num % D0 (rLow).
        if ((divOuter % div) != 0)
          return false;
        int64_t d1 = divOuter / div;
        if (d1 < 2)
          return false;
        if (!recordRadix(div, d1, divOuter, true))
          return false;
        digitOut = isRem ? 2 : 1;
        return true;
      } else {
        // Bottom-up: num = k / D0, cur = num % D1 (rMid) or num / D1 (qTop).
        int64_t d01 = divOuter * div;
        if (!recordRadix(divOuter, div, d01, true))
          return false;
        digitOut = isRem ? 1 : 0;
        return true;
      }
    }
    return false;
  };

  struct SepExpr {
    bool ok = false;
    bool hasK = false;
    SmallVector<std::pair<Value, std::string>, 8> colTerms;
    std::string kStride[3];
    std::optional<int64_t> kStrideConst[3];
  };

  auto addScale = [](const std::string &base,
                     const std::string &mult) -> std::string {
    if (mult.empty() || mult == "1")
      return base;
    if (base.empty() || base == "1")
      return mult;
    return "(" + base + " * " + mult + ")";
  };

  auto isColOnlyOutside = [&](Value v, int activeAxis) -> bool {
    if (!v || !isTensorValue(v))
      return false;
    return isOutsideLoop(v) &&
           !inlineDependsOnDim(v, 0, activeAxis);
  };

  std::function<SepExpr(Value, int, int)> sepDecomp =
      [&](Value v, int activeAxis, int depth) -> SepExpr {
    SepExpr r;
    if (!v || depth > 24)
      return r;
    std::string scE;
    std::optional<int64_t> scC;
    if (isLoopInvScalar(v, scE, scC)) {
      r.ok = true;
      r.colTerms.push_back({v, ""});
      return r;
    }
    if (isColOnlyOutside(v, activeAxis)) {
      r.ok = true;
      r.colTerms.push_back({v, ""});
      return r;
    }
    int digit = -1;
    if (matchDigit(v, activeAxis, digit)) {
      r.ok = true;
      r.hasK = true;
      r.kStride[digit] = "1";
      r.kStrideConst[digit] = 1;
      return r;
    }
    if (!inlineVals.contains(v))
      return r;
    Operation *def = v.getDefiningOp();
    if (!def)
      return r;
    if (auto ed = mlir::dyn_cast<ExpandDimsOp>(def)) {
      int nextAx = (ed.getAxis() == 1) ? 0 : 1;
      return sepDecomp(ed.getInput(), nextAx, depth + 1);
    }
    if (auto bc = mlir::dyn_cast<BroadcastOp>(def)) {
      auto sh = getTensorShape(bc.getInput().getType());
      int nextAx = activeAxis;
      if (sh.size() == 2) {
        if (sh[0] == 1 && sh[1] > 1)
          nextAx = 1;
        else if (sh[1] == 1 && sh[0] > 1)
          nextAx = 0;
      }
      return sepDecomp(bc.getInput(), nextAx, depth + 1);
    }
    if (mlir::isa<arith::ExtSIOp, arith::ExtUIOp, arith::IndexCastOp>(def))
      return sepDecomp(def->getOperand(0), activeAxis, depth + 1);
    if (auto add = mlir::dyn_cast<arith::AddIOp>(def)) {
      SepExpr a = sepDecomp(add.getLhs(), activeAxis, depth + 1);
      SepExpr b = sepDecomp(add.getRhs(), activeAxis, depth + 1);
      if (!a.ok || !b.ok)
        return r;
      r.ok = true;
      r.hasK = a.hasK || b.hasK;
      r.colTerms.append(a.colTerms.begin(), a.colTerms.end());
      r.colTerms.append(b.colTerms.begin(), b.colTerms.end());
      for (int d = 0; d < 3; ++d) {
        if (!a.kStride[d].empty() && !b.kStride[d].empty())
          return SepExpr{}; // reject duplicate digit in add
        r.kStride[d] = !a.kStride[d].empty() ? a.kStride[d] : b.kStride[d];
        r.kStrideConst[d] =
            !a.kStride[d].empty() ? a.kStrideConst[d] : b.kStrideConst[d];
      }
      return r;
    }
    if (auto mul = mlir::dyn_cast<arith::MulIOp>(def)) {
      std::string sE;
      std::optional<int64_t> sC;
      Value vecV;
      if (isLoopInvScalar(mul.getRhs(), sE, sC)) {
        vecV = mul.getLhs();
      } else if (isLoopInvScalar(mul.getLhs(), sE, sC)) {
        vecV = mul.getRhs();
      } else {
        return r;
      }
      SepExpr inner = sepDecomp(vecV, activeAxis, depth + 1);
      if (!inner.ok)
        return r;
      r.ok = true;
      r.hasK = inner.hasK;
      for (const auto &ct : inner.colTerms)
        r.colTerms.push_back({ct.first, addScale(ct.second, sE)});
      for (int d = 0; d < 3; ++d) {
        if (!inner.kStride[d].empty()) {
          r.kStride[d] = addScale(inner.kStride[d], sE);
          if (inner.kStrideConst[d] && sC)
            r.kStrideConst[d] = (*inner.kStrideConst[d]) * (*sC);
        }
      }
      return r;
    }
    return r;
  };

  SepExpr off = sepDecomp(rhsLd.getOffset(), -1, 0);
  if (!off.ok || !off.hasK)
    return false;
  if (!off.kStrideConst[2].has_value() || *off.kStrideConst[2] != 1)
    return false;
  if (obsD0 < 4)
    return false;
  if (obs3Digit) {
    if (obsD1 < 2 || obsD01 != obsD0 * obsD1)
      return false;
  } else {
    if (obsD01 > 0 && obsD01 != obsD0)
      return false;
    obsD01 = obsD0;
  }

  // Decompose mask into col-only guards and paired [0, U) digit bounds.
  struct PendingBound {
    int digitIdx = -1;
    Value colVal;
    bool hasLower0 = false;
    bool hasUpper = false;
    std::string upperExpr;
    std::optional<int64_t> upperConst;
  };
  SmallVector<PendingBound, 4> pendingBounds;
  auto findOrAddBound = [&](int dIdx, Value colV) -> PendingBound & {
    for (auto &pb : pendingBounds)
      if (pb.digitIdx == dIdx && pb.colVal == colV)
        return pb;
    pendingBounds.push_back(PendingBound{dIdx, colV, false, false, "", {}});
    return pendingBounds.back();
  };

  std::function<bool(Value, int, int)> parseMask = [&](Value m, int ax,
                                                       int depth) -> bool {
    if (!m)
      return true;
    if (depth > 20)
      return false;
    if (peeledKTrueVals.contains(m))
      return true;
    if (isColOnlyOutside(m, ax)) {
      out.colMasks.push_back(m);
      return true;
    }
    if (!isTensorValue(m)) {
      out.colMasks.push_back(m);
      return true;
    }
    if (!inlineVals.contains(m))
      return false;
    Operation *def = m.getDefiningOp();
    if (!def)
      return false;
    if (auto ed = mlir::dyn_cast<ExpandDimsOp>(def))
      return parseMask(ed.getInput(), (ed.getAxis() == 1) ? 0 : 1, depth + 1);
    if (auto bc = mlir::dyn_cast<BroadcastOp>(def)) {
      auto sh = getTensorShape(bc.getInput().getType());
      int nextAx = ax;
      if (sh.size() == 2) {
        if (sh[0] == 1 && sh[1] > 1)
          nextAx = 1;
        else if (sh[1] == 1 && sh[0] > 1)
          nextAx = 0;
      }
      return parseMask(bc.getInput(), nextAx, depth + 1);
    }
    if (auto andOp = mlir::dyn_cast<arith::AndIOp>(def))
      return parseMask(andOp.getLhs(), ax, depth + 1) &&
             parseMask(andOp.getRhs(), ax, depth + 1);
    if (auto cmp = mlir::dyn_cast<arith::CmpIOp>(def)) {
      auto pred = cmp.getPredicate();
      std::string rhsE;
      std::optional<int64_t> rhsC;
      if (!isLoopInvScalar(cmp.getRhs(), rhsE, rhsC))
        return false;
      SepExpr lhs = sepDecomp(cmp.getLhs(), ax, 0);
      if (!lhs.ok || !lhs.hasK || lhs.colTerms.size() != 1 ||
          !lhs.colTerms[0].second.empty())
        return false;
      int activeD = -1;
      for (int d = 0; d < 3; ++d) {
        if (!lhs.kStride[d].empty()) {
          if (activeD != -1)
            return false;
          if (!lhs.kStrideConst[d].has_value() || *lhs.kStrideConst[d] != 1)
            return false;
          activeD = d;
        }
      }
      if (activeD < 0)
        return false;
      PendingBound &pb = findOrAddBound(activeD, lhs.colTerms[0].first);
      if (pred == arith::CmpIPredicate::sge && rhsC && *rhsC == 0) {
        pb.hasLower0 = true;
        return true;
      }
      if (pred == arith::CmpIPredicate::slt) {
        pb.hasUpper = true;
        pb.upperExpr = rhsE;
        pb.upperConst = rhsC;
        return true;
      }
      if (pred == arith::CmpIPredicate::ult) {
        pb.hasLower0 = true;
        pb.hasUpper = true;
        pb.upperExpr = rhsE;
        pb.upperConst = rhsC;
        return true;
      }
      return false;
    }
    return false;
  };

  if (rhsLd.getMask() && !parseMask(rhsLd.getMask(), -1, 0))
    return false;
  for (const auto &pb : pendingBounds) {
    if (!pb.hasLower0 || !pb.hasUpper)
      return false;
    if (pb.upperConst.has_value() && *pb.upperConst < 4)
      return false;
    out.digitBounds.push_back(
        SeparableDigitBound{pb.digitIdx, pb.colVal, pb.upperExpr,
                            pb.upperConst, ""});
  }

  out.ok = true;
  out.is3Digit = obs3Digit;
  out.d0 = obsD0;
  out.d1 = obsD1;
  out.d01 = obsD01;
  for (int d = 0; d < 3; ++d) {
    out.digitStride[d] = off.kStride[d];
    out.digitStrideConst[d] = off.kStrideConst[d];
  }
  out.colTerms = std::move(off.colTerms);
  return true;
}

bool TilePipelineEmitter::emitDoubleBufferedForOp(
    scf::ForOp forOp, const ForDoubleBufPlan &db,
    DenseMap<Value, std::string> &env, const DenseSet<Value> &inlineVals,
    const DenseMap<Value, Value> &rowBroadcastSrc,
    DenseMap<Value, SgmmFragInfo> &sgmmFrags) {
  const SgmmStepPlan &sp = db.plan;
  ++statDoubleBufLoops_;
  ++statRegAccDots_;
  if (sp.useMma2)
    b_.requireMma2F32();
  else
    b_.requireSimdgroupMatrix();
  std::string cfVar = freshVar("lcf");
  uint32_t nFrags = sp.tm * sp.tn;
  if (sp.useMma2) {
    b_.line("float2 " + cfVar + "[" + std::to_string(nFrags) + "];");
    b_.line("#pragma unroll");
    b_.line("for (uint w = 0u; w < " + std::to_string(nFrags) + "u; ++w) " +
            cfVar + "[w] = float2(0.0f);");
  } else {
    b_.line("simdgroup_float8x8 " + cfVar + "[" + std::to_string(nFrags) + "];");
    b_.line("#pragma unroll");
    b_.line("for (uint w = 0u; w < " + std::to_string(nFrags) + "u; ++w) " +
            cfVar + "[w] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);");
  }

  std::string lbS = env.lookup(forOp.getLowerBound());
  std::string ubS = env.lookup(forOp.getUpperBound());
  std::string stepS = env.lookup(forOp.getStep());
  std::string ivTy = mlirElemTypeToMsl(forOp.getInductionVar().getType());
  std::string stgTy = sp.mmaF16 ? "half" : "float";
  auto lhsLd = db.lhsVal.getDefiningOp<LoadOp>();
  auto rhsLd = db.rhsVal.getDefiningOp<LoadOp>();
  auto lTy = mlir::cast<RankedTensorType>(db.lhsVal.getType());
  auto rTy = mlir::cast<RankedTensorType>(db.rhsVal.getType());
  int64_t lR = lTy.getDimSize(0), lC = lTy.getDimSize(1);
  int64_t rR = rTy.getDimSize(0), rC = rTy.getDimSize(1);

  // Probe operand contiguity once for loop scheduling & gather optimization.
  DenseMap<Value, std::string> probeEnv0 = env;
  DenseSet<Value> probeInline = inlineVals;
  probeEnv0[forOp.getInductionVar()] = lbS;
  for (Operation &bop : *forOp.getBody()) {
    if (auto cst = mlir::dyn_cast<arith::ConstantOp>(&bop)) {
      if (isTensorValue(cst.getResult()))
        probeInline.insert(cst.getResult());
      else
        probeEnv0[cst.getResult()] = inlineConstantLiteral(cst);
    } else if (bop.getNumResults() == 1 && isTensorValue(bop.getResult(0)) &&
               isInlineIndexCandidateOp(&bop)) {
      probeInline.insert(bop.getResult(0));
    }
  }
  RowContig2DInfo ciA0, ciB0;
  bool lhsVec4 =
      (lC % 4) == 0 && (sp.aLd % 2) == 0 &&
      analyzeRowContig2D(lhsLd.getOffset(), lhsLd.getMask(), lhsLd.getOther(),
                         lTy.getElementType(), probeEnv0, probeInline,
                         rowBroadcastSrc, false, ciA0);
  bool rhsVec4 =
      (rC % 4) == 0 && (sp.bTransOnWrite || (sp.bLd % 2) == 0) &&
      analyzeRowContig2D(rhsLd.getOffset(), rhsLd.getMask(), rhsLd.getOther(),
                         rTy.getElementType(), probeEnv0, probeInline,
                         rowBroadcastSrc, false, ciB0);

  // Identify loop-body K-bound comparisons `(iv + arange[0..step)) < ub` that
  // are statically true inside a peeled interior loop `[lb, k_full_end)`.
  DenseSet<Value> peeledKTrueVals;
  {
    auto unwrapScalarOrSplat = [](Value v) -> Value {
      while (v) {
        if (auto spOp = v.getDefiningOp<SplatOp>())
          v = spOp.getInput();
        else if (auto bcOp = v.getDefiningOp<BroadcastOp>())
          v = bcOp.getInput();
        else if (auto edOp = v.getDefiningOp<ExpandDimsOp>())
          v = edOp.getInput();
        else
          break;
      }
      return v;
    };
    auto isIvPlusArange = [&](Value v) -> bool {
      auto add = v.getDefiningOp<arith::AddIOp>();
      if (!add)
        return false;
      auto matchSide = [&](Value a, Value b) -> bool {
        if (unwrapScalarOrSplat(a) != forOp.getInductionVar())
          return false;
        Value ubVal = unwrapScalarOrSplat(b);
        auto ar = ubVal.getDefiningOp<ArangeOp>();
        return ar && ar.getStart() >= 0 && ar.getEnd() <= db.stepConst;
      };
      return matchSide(add.getLhs(), add.getRhs()) ||
             matchSide(add.getRhs(), add.getLhs());
    };
    for (Operation &bop : *forOp.getBody()) {
      if (auto cmp = mlir::dyn_cast<arith::CmpIOp>(&bop)) {
        if ((cmp.getPredicate() == arith::CmpIPredicate::slt ||
             cmp.getPredicate() == arith::CmpIPredicate::ult) &&
            unwrapScalarOrSplat(cmp.getRhs()) == forOp.getUpperBound() &&
            isIvPlusArange(cmp.getLhs())) {
          peeledKTrueVals.insert(cmp.getResult());
        }
      } else if (auto ed = mlir::dyn_cast<ExpandDimsOp>(&bop)) {
        if (peeledKTrueVals.contains(ed.getInput()))
          peeledKTrueVals.insert(ed.getResult());
      } else if (auto bc = mlir::dyn_cast<BroadcastOp>(&bop)) {
        if (peeledKTrueVals.contains(bc.getInput()))
          peeledKTrueVals.insert(bc.getResult());
      }
    }
  }

  // 1-col-per-thread gather staging for non-RowContig2D RHS when tgThreads is
  // a multiple of rC (e.g. 192 threads, 64 cols -> 3 threads/col, 1 col/thread).
  bool rhsGather1Col =
      !rhsVec4 && !sp.bTransInSmem && !sp.bTransOnWrite &&
      tgThreads_ >= static_cast<uint32_t>(rC) &&
      (tgThreads_ % static_cast<uint32_t>(rC)) == 0u;
  std::string gColVar, gKgVar;
  uint32_t gKGroups = 1u;
  bool gKgWarpUniform = false;
  DenseMap<Value, std::string> gColHoisted;
  DenseMap<Value, std::string> hoistedIdx;
  SeparableGatherPlan sepGather;
  if (rhsGather1Col) {
    gKGroups = tgThreads_ / static_cast<uint32_t>(rC);
    gColVar = freshVar("gcol");
    gKgVar = freshVar("gkg");
    if ((rC % 32) == 0) {
      uint32_t wpc = static_cast<uint32_t>(rC) / 32u;
      gKgWarpUniform = true;
      builtins_.sgid = true;
      builtins_.lane = true;
      b_.line("const uint " + gColVar + " = ((tenon_sgid % " +
              std::to_string(wpc) + "u) * 32u) + tenon_lane;");
      b_.line("const uint " + gKgVar + " = tenon_sgid / " +
              std::to_string(wpc) + "u;");
    } else {
      b_.line("const uint " + gColVar + " = tenon_tid % " + std::to_string(rC) +
              "u;");
      b_.line("const uint " + gKgVar + " = tenon_tid / " + std::to_string(rC) +
              "u;");
    }

    auto evalColVal = [&](Value v,
                          std::unordered_map<std::string, std::string> &cse,
                          bool &ok) -> std::string {
      DenseMap<Value, std::string> emptyOv;
      DenseSet<Value> emptyTrue;
      auto freshFn = [&](const std::string &p) { return freshVar(p); };
      auto rtt = mlir::dyn_cast<RankedTensorType>(v.getType());
      SmallVector<std::string, 2> hc;
      if (rtt && rtt.getRank() == 1)
        hc.push_back("int(" + gColVar + ")");
      else {
        hc.push_back("0");
        hc.push_back("int(" + gColVar + ")");
      }
      return evalInlineWithCse(v, hc, probeEnv0, probeInline, emptyOv,
                               emptyTrue, cse, b_, freshFn, error_, fastMath_,
                               ok);
    };

    if (gKgWarpUniform &&
        analyzeSeparableMixedRadixGather(
            forOp, rhsLd, probeEnv0, probeInline, peeledKTrueVals,
            [&](Value v) { return valueDependsOnlyOutsideLoop(v, forOp); },
            sepGather)) {
      std::unordered_map<std::string, std::string> hoistCse;
      bool ok = true;
      // Hoist digit-bound column bases first so hc_base reuses them via CSE.
      for (auto &dbnd : sepGather.digitBounds) {
        std::string e = evalColVal(dbnd.colVal, hoistCse, ok);
        if (!ok)
          return false;
        dbnd.hcVar = freshVar("hcd");
        b_.line("const int " + dbnd.hcVar + " = int(" + e + ");");
      }
      std::string baseSum;
      for (const auto &ct : sepGather.colTerms) {
        std::string e = evalColVal(ct.first, hoistCse, ok);
        if (!ok)
          return false;
        std::string term = ct.second.empty()
                               ? ("int(" + e + ")")
                               : ("(int(" + e + ") * int(" + ct.second + "))");
        baseSum = baseSum.empty() ? term : ("(" + baseSum + " + " + term + ")");
      }
      sepGather.hcBaseVar = freshVar("hcb");
      b_.line("const int " + sepGather.hcBaseVar + " = " +
              (baseSum.empty() ? std::string("0") : baseSum) + ";");
      std::string colOkExpr;
      for (Value cm : sepGather.colMasks) {
        std::string e = evalColVal(cm, hoistCse, ok);
        if (!ok)
          return false;
        colOkExpr =
            colOkExpr.empty() ? e : ("(" + colOkExpr + " && " + e + ")");
      }
      sepGather.hcColOkVar = freshVar("hco");
      b_.line("const bool " + sepGather.hcColOkVar + " = " +
              (colOkExpr.empty() ? std::string("true") : colOkExpr) + ";");
      // Loop-invariant warp interior flag: true iff every lane in this warp
      // stays within all bounded-digit ranges for every k.
      bool allBounded = !sepGather.digitBounds.empty();
      std::string intCond = sepGather.hcColOkVar;
      for (const auto &dbnd : sepGather.digitBounds) {
        int64_t maxDig = (dbnd.digitIdx == 2)
                             ? (sepGather.d0 - 1)
                             : ((dbnd.digitIdx == 1 && sepGather.is3Digit)
                                    ? (sepGather.d1 - 1)
                                    : -1);
        if (maxDig < 0) {
          allBounded = false;
          break;
        }
        if (dbnd.upperConst.has_value()) {
          int64_t lim = *dbnd.upperConst - 1 - maxDig;
          if (lim < 0) {
            allBounded = false;
            break;
          }
          intCond += " && (uint(" + dbnd.hcVar + ") <= " + std::to_string(lim) +
                     "u)";
        } else {
          intCond += " && (int(" + dbnd.upperExpr + ") > " +
                     std::to_string(maxDig) + ") && (uint(" + dbnd.hcVar +
                     ") <= uint(int(" + dbnd.upperExpr + ") - " +
                     std::to_string(maxDig + 1) + "))";
        }
      }
      if (allBounded) {
        sepGather.warpIntVar = freshVar("wint");
        b_.line("const bool " + sepGather.warpIntVar + " = simd_all(" +
                intCond + ");");
      }
    } else {
      // General col-only subtree hoisting fallback.
      SmallVector<Value, 12> colPicks;
      std::function<void(Value)> findColInv = [&](Value v) {
        if (!v || !isTensorValue(v) || llvm::is_contained(colPicks, v))
          return;
        auto vt = mlir::dyn_cast<RankedTensorType>(v.getType());
        Operation *d = v.getDefiningOp();
        if (!vt || !d || !probeInline.contains(v))
          return;
        if (mlir::isa<arith::ConstantOp, SplatOp>(d))
          return;
        if (vt.getShape() == rTy.getShape() &&
            valueDependsOnlyOutsideLoop(v, forOp) &&
            !inlineDependsOnDim(v, 0, -1)) {
          if (colPicks.size() < 16u)
            colPicks.push_back(v);
          return;
        }
        if (mlir::isa<BroadcastOp, ExpandDimsOp, PermuteOp, ReshapeOp>(d))
          return;
        for (Value o : d->getOperands())
          findColInv(o);
      };
      findColInv(rhsLd.getOffset());
      if (rhsLd.getMask())
        findColInv(rhsLd.getMask());
      std::unordered_map<std::string, std::string> hoistCse;
      DenseMap<Value, std::string> emptyOv;
      DenseSet<Value> emptyTrue;
      auto freshFn = [&](const std::string &p) { return freshVar(p); };
      bool ok = true;
      SmallVector<std::string, 2> hc{"0", "int(" + gColVar + ")"};
      for (Value v : colPicks) {
        std::string expr = evalInlineWithCse(
            v, hc, probeEnv0, probeInline, emptyOv, emptyTrue, hoistCse, b_,
            freshFn, error_, fastMath_, ok);
        if (!ok)
          return false;
        std::string tyStr =
            mlirElemTypeToMsl(getElementTypeOrSelf(v.getType()));
        std::string hv = freshVar("hc");
        b_.line("const " + tyStr + " " + hv + " = " + expr + ";");
        gColHoisted[v] = hv;
      }
    }
  } else {
    if (!collectHoistedGatherIndex(forOp, lhsLd, rhsLd, sp, env, inlineVals,
                                   rowBroadcastSrc, hoistedIdx))
      return false;
  }

  auto emitSepGatherBody = [&](const std::string &sbPtr,
                               const std::string &ivExpr, bool peelK,
                               bool useKStep, const std::string &ksQ1,
                               const std::string &ksR1,
                               const std::string &ksR0) -> bool {
    std::string base = env.lookup(rhsLd.getBase());
    uint32_t kQuads = static_cast<uint32_t>(rR) / 4u;
    uint32_t steps = (kQuads + gKGroups - 1u) / gKGroups;
    int64_t d0 = sepGather.d0, d1 = sepGather.d1, d01 = sepGather.d01;

    auto buildKOff = [&](const std::string &q1V, const std::string &r1V,
                         const std::string &r0V) -> std::string {
      std::string s;
      auto addTerm = [&](const std::string &dig, int dIdx) {
        if (sepGather.digitStride[dIdx].empty())
          return;
        std::string t;
        if (sepGather.digitStrideConst[dIdx].has_value()) {
          int64_t c = *sepGather.digitStrideConst[dIdx];
          if (c == 0)
            return;
          t = (c == 1) ? dig : ("(" + dig + " * " + std::to_string(c) + ")");
        } else {
          t = "(" + dig + " * int(" + sepGather.digitStride[dIdx] + "))";
        }
        s = s.empty() ? t : ("(" + s + " + " + t + ")");
      };
      addTerm(q1V, 0);
      if (sepGather.is3Digit)
        addTerm(r1V, 1);
      addTerm(r0V, 2);
      return s.empty() ? std::string("0") : s;
    };

    if (!peelK) {
      // K-tail or unpeeled fallback: uses hoisted hc_base & hc_d (zero extra
      // live registers across the peeled loop!).
      for (uint32_t st = 0u; st < steps; ++st) {
        std::string kqE =
            (st == 0u) ? gKgVar
                       : ("(" + gKgVar + " + " + std::to_string(st * gKGroups) +
                          "u)");
        bool needGuard =
            ((st * gKGroups + gKGroups - 1u) >= kQuads);
        if (needGuard) {
          b_.line("if (" + kqE + " < " + std::to_string(kQuads) + "u) {");
          b_.indent();
        } else {
          b_.line("{");
          b_.indent();
        }
        std::string krV = freshVar("kr");
        b_.line("const uint " + krV + " = (" + kqE + ") * 4u;");
        b_.line("for (uint _e = 0u; _e < 4u; ++_e) {");
        b_.indent();
        b_.line("const int _k = int(" + ivExpr + ") + int(" + krV + " + _e);");
        b_.line("float _xv = " + sepGather.otherExpr + ";");
        b_.line("if (_k < int(" + ubS + ") && " + sepGather.hcColOkVar + ") {");
        b_.indent();
        if (sepGather.is3Digit) {
          b_.line("const int _q1 = int(uint(_k) / " + std::to_string(d01) +
                  "u);");
          b_.line("const int _rem = _k - _q1 * " + std::to_string(d01) + ";");
          b_.line("const int _r1 = int(uint(_rem) / " + std::to_string(d0) +
                  "u);");
          b_.line("const int _r0 = _rem - _r1 * " + std::to_string(d0) + ";");
        } else {
          b_.line("const int _q1 = int(uint(_k) / " + std::to_string(d0) +
                  "u);");
          b_.line("const int _r1 = 0;");
          b_.line("const int _r0 = _k - _q1 * " + std::to_string(d0) + ";");
        }
        std::string bcond;
        for (const auto &dbnd : sepGather.digitBounds) {
          std::string dv = (dbnd.digitIdx == 0)
                               ? "_q1"
                               : ((dbnd.digitIdx == 1) ? "_r1" : "_r0");
          std::string uE = dbnd.upperConst.has_value()
                               ? (std::to_string(*dbnd.upperConst) + "u")
                               : ("uint(" + dbnd.upperExpr + ")");
          std::string c = "(uint(" + dbnd.hcVar + " + " + dv + ") < " + uE +
                          ")";
          bcond = bcond.empty() ? c : ("(" + bcond + " && " + c + ")");
        }
        std::string rd = base + "[" + sepGather.hcBaseVar + " + " +
                         buildKOff("_q1", "_r1", "_r0") + "]";
        b_.line(bcond.empty() ? ("_xv = " + rd + ";")
                              : ("if (" + bcond + ") _xv = " + rd + ";"));
        b_.dedent();
        b_.line("}");
        b_.line(sbPtr + "[(" + krV + " + _e) * " + std::to_string(sp.bLd) +
                "u + " + gColVar + "] = _xv;");
        b_.dedent();
        b_.line("}");
        b_.dedent();
        b_.line("}");
      }
      return true;
    }

    // Peeled interior K-contiguous float4 gather!
    for (uint32_t st = 0u; st < steps; ++st) {
      std::string kqE =
          (st == 0u) ? gKgVar
                     : ("(" + gKgVar + " + " + std::to_string(st * gKGroups) +
                        "u)");
      bool needGuard = ((st * gKGroups + gKGroups - 1u) >= kQuads);
      if (needGuard) {
        b_.line("if (" + kqE + " < " + std::to_string(kQuads) + "u) {");
        b_.indent();
      } else {
        b_.line("{");
        b_.indent();
      }
      std::string krV = freshVar("kr");
      b_.line("const uint " + krV + " = (" + kqE + ") * 4u;");
      std::string q1V = ksQ1, r1V = ksR1, r0V = ksR0;
      if (!useKStep) {
        q1V = freshVar("kq1");
        r1V = freshVar("kr1");
        r0V = freshVar("kr0");
        std::string kbV = freshVar("kb");
        b_.line("const int " + kbV + " = int(" + ivExpr + ") + int(" + krV +
                ");");
        if (sepGather.is3Digit) {
          std::string remV = freshVar("krm");
          b_.line("const int " + q1V + " = int(uint(" + kbV + ") / " +
                  std::to_string(d01) + "u);");
          b_.line("const int " + remV + " = " + kbV + " - " + q1V + " * " +
                  std::to_string(d01) + ";");
          b_.line("const int " + r1V + " = int(uint(" + remV + ") / " +
                  std::to_string(d0) + "u);");
          b_.line("const int " + r0V + " = " + remV + " - " + r1V + " * " +
                  std::to_string(d0) + ";");
        } else {
          b_.line("const int " + q1V + " = int(uint(" + kbV + ") / " +
                  std::to_string(d0) + "u);");
          b_.line("const int " + r1V + " = 0;");
          b_.line("const int " + r0V + " = " + kbV + " - " + q1V + " * " +
                  std::to_string(d0) + ";");
        }
      }
      std::string ok4Cond = sepGather.hcColOkVar;
      std::string hokCond = sepGather.hcColOkVar;
      std::string r0ValVar, r0UpperExpr;
      bool hasR0Bound = false;
      for (const auto &dbnd : sepGather.digitBounds) {
        std::string dv = (dbnd.digitIdx == 0)
                             ? q1V
                             : ((dbnd.digitIdx == 1) ? r1V : r0V);
        std::string cv = freshVar("gc");
        b_.line("const int " + cv + " = " + dbnd.hcVar + " + " + dv + ";");
        if (dbnd.digitIdx == 2) {
          hasR0Bound = true;
          r0ValVar = cv;
          r0UpperExpr = dbnd.upperConst.has_value()
                            ? (std::to_string(*dbnd.upperConst) + "u")
                            : ("uint(" + dbnd.upperExpr + ")");
          std::string u4 = dbnd.upperConst.has_value()
                               ? (std::to_string(*dbnd.upperConst - 3) + "u")
                               : ("uint(int(" + dbnd.upperExpr + ") - 3)");
          ok4Cond += " && (uint(" + cv + ") < " + u4 + ")";
        } else {
          std::string uE = dbnd.upperConst.has_value()
                               ? (std::to_string(*dbnd.upperConst) + "u")
                               : ("uint(" + dbnd.upperExpr + ")");
          ok4Cond += " && (uint(" + cv + ") < " + uE + ")";
          hokCond += " && (uint(" + cv + ") < " + uE + ")";
        }
      }
      std::string ok4V = freshVar("ok4");
      b_.line("const bool " + ok4V + " = " + ok4Cond + ";");
      std::string rxV = freshVar("rx");
      b_.line("float4 " + rxV + ";");
      std::string kOff0 = buildKOff(q1V, r1V, r0V);
      std::string fastCond =
          sepGather.warpIntVar.empty()
              ? ("simd_all(" + ok4V + ")")
              : ("(" + sepGather.warpIntVar + " || simd_all(" + ok4V + "))");
      b_.line("if (" + r0V + " <= " + std::to_string(d0 - 4) + " && " +
              fastCond + ") {");
      b_.indent();
      b_.line(rxV + " = float4(*(device const packed_float4*)(" + base +
              " + (" + sepGather.hcBaseVar + " + " + kOff0 + ")));");
      b_.dedent();
      b_.line("} else if (" + r0V + " <= " + std::to_string(d0 - 4) + ") {");
      b_.indent();
      std::string bV = freshVar("gb");
      b_.line("const int " + bV + " = " + sepGather.hcBaseVar + " + " + kOff0 +
              ";");
      b_.line("if (" + ok4V + ") " + rxV +
              " = float4(*(device const packed_float4*)(" + base + " + " + bV +
              "));");
      b_.line("else {");
      b_.indent();
      std::string hokV = freshVar("hok");
      b_.line("const bool " + hokV + " = " + hokCond + ";");
      auto elemE = [&](int e) -> std::string {
        std::string rd = base + "[" + bV +
                         (e == 0 ? "" : (" + " + std::to_string(e))) + "]";
        if (!hasR0Bound)
          return "(" + hokV + " ? " + rd + " : " + sepGather.otherExpr + ")";
        std::string wi =
            (e == 0) ? r0ValVar : ("(" + r0ValVar + " + " + std::to_string(e) + ")");
        return "((" + hokV + " && uint(" + wi + ") < " + r0UpperExpr + ") ? " +
               rd + " : " + sepGather.otherExpr + ")";
      };
      b_.line(rxV + " = float4(" + elemE(0) + ", " + elemE(1) + ", " +
              elemE(2) + ", " + elemE(3) + ");");
      b_.dedent();
      b_.line("}");
      b_.dedent();
      b_.line("} else {");
      b_.indent();
      b_.line("int _q1 = " + q1V + ", _r1 = " + r1V + ", _r0 = " + r0V + ";");
      b_.line("#pragma unroll");
      b_.line("for (int _e = 0; _e < 4; ++_e) {");
      b_.indent();
      std::string scCond = sepGather.hcColOkVar;
      for (const auto &dbnd : sepGather.digitBounds) {
        std::string dv = (dbnd.digitIdx == 0)
                             ? "_q1"
                             : ((dbnd.digitIdx == 1) ? "_r1" : "_r0");
        std::string uE = dbnd.upperConst.has_value()
                             ? (std::to_string(*dbnd.upperConst) + "u")
                             : ("uint(" + dbnd.upperExpr + ")");
        scCond += " && (uint(" + dbnd.hcVar + " + " + dv + ") < " + uE + ")";
      }
      b_.line(rxV + "[_e] = (" + scCond + ") ? " + base + "[" +
              sepGather.hcBaseVar + " + " + buildKOff("_q1", "_r1", "_r0") +
              "] : " + sepGather.otherExpr + ";");
      if (sepGather.is3Digit) {
        b_.line("if (++_r0 == " + std::to_string(d0) +
                ") { _r0 = 0; if (++_r1 == " + std::to_string(d1) +
                ") { _r1 = 0; ++_q1; } }");
      } else {
        b_.line("if (++_r0 == " + std::to_string(d0) + ") { _r0 = 0; ++_q1; }");
      }
      b_.dedent();
      b_.line("}");
      b_.dedent();
      b_.line("}");
      if (useKStep) {
        int64_t addR0 = db.stepConst % d0;
        int64_t qStep = db.stepConst / d0;
        if (sepGather.is3Digit) {
          int64_t addR1 = qStep % d1;
          int64_t addQ1 = qStep / d1;
          if (addR0 > 0)
            b_.line(ksR0 + " += " + std::to_string(addR0) + ";");
          if (addR1 > 0)
            b_.line(ksR1 + " += " + std::to_string(addR1) + ";");
          if (addQ1 > 0)
            b_.line(ksQ1 + " += " + std::to_string(addQ1) + ";");
          b_.line("if (" + ksR0 + " >= " + std::to_string(d0) + ") { " + ksR0 +
                  " -= " + std::to_string(d0) + "; " + ksR1 + " += 1; }");
          b_.line("if (" + ksR1 + " >= " + std::to_string(d1) + ") { " + ksR1 +
                  " -= " + std::to_string(d1) + "; " + ksQ1 + " += 1; }");
        } else {
          if (addR0 > 0)
            b_.line(ksR0 + " += " + std::to_string(addR0) + ";");
          if (qStep > 0)
            b_.line(ksQ1 + " += " + std::to_string(qStep) + ";");
          b_.line("if (" + ksR0 + " >= " + std::to_string(d0) + ") { " + ksR0 +
                  " -= " + std::to_string(d0) + "; " + ksQ1 + " += 1; }");
        }
      }
      std::string boV = freshVar("bo");
      b_.line("const uint " + boV + " = " + krV + " * " +
              std::to_string(sp.bLd) + "u + " + gColVar + ";");
      b_.line(sbPtr + "[" + boV + "] = " + rxV + ".x; " + sbPtr + "[" + boV +
              " + " + std::to_string(sp.bLd) + "u] = " + rxV + ".y; " + sbPtr +
              "[" + boV + " + " + std::to_string(2u * sp.bLd) + "u] = " + rxV +
              ".z; " + sbPtr + "[" + boV + " + " + std::to_string(3u * sp.bLd) +
              "u] = " + rxV + ".w;");
      b_.dedent();
      b_.line("}");
    }
    return true;
  };

  auto emitRhsGather1Col = [&](const std::string &sbPtr,
                               const DenseMap<Value, std::string> &itEnv,
                               const DenseSet<Value> &itInline,
                               bool peelK) -> bool {
    if (sepGather.ok) {
      return emitSepGatherBody(sbPtr, itEnv.lookup(forOp.getInductionVar()),
                               peelK, false, "", "", "");
    }
    std::string base = itEnv.lookup(rhsLd.getBase());
    std::string elemMsl = mlirElemTypeToMsl(rTy.getElementType());
    uint32_t steps =
        (static_cast<uint32_t>(rR) + gKGroups - 1u) / gKGroups;
    DenseSet<Value> emptyTrue;
    const DenseSet<Value> &foldedSet = peelK ? peeledKTrueVals : emptyTrue;
    auto freshFn = [&](const std::string &p) { return freshVar(p); };
    bool ok = true;
    for (uint32_t t = 0u; t < steps; ++t) {
      std::string rExpr =
          (t == 0u) ? gKgVar
                    : ("(" + gKgVar + " + " + std::to_string(t * gKGroups) +
                       "u)");
      bool needGuard = ((t * gKGroups + gKGroups - 1u) >=
                        static_cast<uint32_t>(rR));
      if (needGuard) {
        b_.line("if (" + rExpr + " < " + std::to_string(rR) + "u) {");
        b_.indent();
      } else {
        b_.line("{");
        b_.indent();
      }
      std::string rv = freshVar("gr");
      b_.line("const uint " + rv + " = " + rExpr + ";");
      std::unordered_map<std::string, std::string> stepCse;
      SmallVector<std::string, 2> coords{"int(" + rv + ")",
                                         "int(" + gColVar + ")"};
      std::string off = evalInlineWithCse(
          rhsLd.getOffset(), coords, itEnv, itInline, gColHoisted, foldedSet,
          stepCse, b_, freshFn, error_, fastMath_, ok);
      std::string valE;
      if (rhsLd.getMask()) {
        std::string m = evalInlineWithCse(
            rhsLd.getMask(), coords, itEnv, itInline, gColHoisted, foldedSet,
            stepCse, b_, freshFn, error_, fastMath_, ok);
        std::string oth =
            rhsLd.getOther()
                ? evalInlineWithCse(rhsLd.getOther(), coords, itEnv, itInline,
                                    gColHoisted, foldedSet, stepCse, b_,
                                    freshFn, error_, fastMath_, ok)
                : (elemMsl + "(0)");
        valE = (m == "true") ? (base + "[" + off + "]")
                             : ("((" + m + ") ? " + base + "[" + off + "] : " +
                                oth + ")");
      } else {
        valE = base + "[" + off + "]";
      }
      if (!ok)
        return false;
      b_.line(sbPtr + "[" + rv + " * " + std::to_string(sp.bLd) + "u + " +
              gColVar + "] = " + stgTy + "(" + valE + ");");
      b_.dedent();
      b_.line("}");
    }
    return true;
  };

  auto setupIterEnv = [&](const std::string &ivVar,
                          DenseMap<Value, std::string> &itEnv,
                          DenseSet<Value> &itInline) -> bool {
    itEnv = env;
    itInline = inlineVals;
    itEnv[forOp.getInductionVar()] = ivVar;
    for (Operation &bop : *forOp.getBody()) {
      if (mlir::isa<scf::YieldOp, DotOp>(&bop) ||
          foldedPermutes_.contains(&bop) || fusedDotLoads_.contains(&bop))
        continue;
      if (auto cst = mlir::dyn_cast<arith::ConstantOp>(&bop)) {
        if (isTensorValue(cst.getResult()))
          itInline.insert(cst.getResult());
        else
          itEnv[cst.getResult()] = inlineConstantLiteral(cst);
        continue;
      }
      if (bop.getNumResults() == 1 && !isTensorValue(bop.getResult(0))) {
        auto exprOpt = emitArithOrMathExpr(
            &bop, [&](Value x) { return itEnv.lookup(x); }, 1, b_, error_,
            fastMath_);
        if (!exprOpt)
          return false;
        std::string tyStr = mlirElemTypeToMsl(bop.getResult(0).getType());
        std::string sv = freshVar("sv");
        b_.line(tyStr + " " + sv + " = " + *exprOpt + ";");
        itEnv[bop.getResult(0)] = sv;
        continue;
      }
      if (bop.getNumResults() == 1 && isTensorValue(bop.getResult(0)) &&
          isInlineIndexCandidateOp(&bop)) {
        itInline.insert(bop.getResult(0));
      }
    }
    for (const auto &kv : hoistedIdx) {
      itInline.erase(kv.first);
      itEnv[kv.first] = kv.second;
    }
    return true;
  };

  const bool pingPong = db.pingPong;
  const bool usePrefetch = db.usePrefetch;
  const bool directA = db.directA;
  auto lhsArgOpt = resolvePtrArg(lhsLd.getBase());
  bool lhsIdx32 =
      lhsArgOpt.has_value() && isArgIdx32Safe(funcOp_, *lhsArgOpt);
  auto declBufPtr = [&](const std::string &name, const std::string &bufIdx,
                        bool sideB) {
    std::string off;
    if (pingPong && !bufIdx.empty())
      off = bufIdx + " * " + std::to_string(db.bufStrideBytes) + "u";
    if (sideB) {
      if (db.sbByteOff > 0u) {
        std::string sbOff = std::to_string(db.sbByteOff) + "u";
        off = off.empty() ? sbOff : (off + " + " + sbOff);
      }
    }
    b_.line("threadgroup " + stgTy + "* " + name +
            " = reinterpret_cast<threadgroup " + stgTy + "*>(tenon_tile_smem" +
            (off.empty() ? std::string() : (" + " + off)) + ");");
  };

  auto emitStageB = [&](const std::string &sbPtr,
                        const DenseMap<Value, std::string> &itEnv,
                        const DenseSet<Value> &itInline, MaskProof bProof,
                        bool peelK) -> bool {
    if (rhsGather1Col)
      return emitRhsGather1Col(sbPtr, itEnv, itInline, peelK);
    return emitStageMatrixToSmem(
        db.rhsVal, sp.bTransInSmem,
        (sp.bTransInSmem || sp.bTransOnWrite) ? sp.nStep : sp.kStep,
        (sp.bTransInSmem || sp.bTransOnWrite) ? sp.kStep : sp.nStep, "0u",
        "0u", false, false, sp.bLd, sbPtr, stgTy, itEnv, itInline,
        rowBroadcastSrc, bProof, sp.bTransOnWrite);
  };

  // Hoisted incremental vec4 loader for K-peeled RowContig2D A/B operands.
  struct HoistedVec4Op {
    bool active = false;
    bool aligned16 = false;
    bool transposeWrite = false;
    bool maskedRows = false;
    bool exact = false;
    bool singleBase = false;
    int64_t totalVecs = 0;
    int64_t qVecs = 0;
    int64_t vpr = 1;
    uint32_t ld = 0;
    std::string base, idxTy, ptrTy, srcV4, stgTy, stgV4, otherExpr, stepExpr;
    std::string rowStepExpr;
    std::vector<std::string> offV, okV;
  };

  auto lbConstOpt = mlir::tenon::resolveConstInt(forOp.getLowerBound());

  auto tryBuildHoistedVec4 =
      [&](LoadOp ldOp, const RowContig2DInfo &ci0, const RowContig2DInfo &ci1,
          int64_t R, int64_t C, uint32_t ld, bool transWrite, MaskProof proof,
          HoistedVec4Op &hs) -> bool {
    if (ablation_.disableVec4Stage)
      return false;
    if (proof != MaskProof::All && proof != MaskProof::Cols)
      return false;
    if ((C % 4) != 0 || (!transWrite && (ld % 2) != 0) || !ci0.colStrideIsOne)
      return false;
    int64_t totalVecs = (R * C) / 4;
    int64_t qVecs =
        (totalVecs + static_cast<int64_t>(tgThreads_) - 1) / tgThreads_;
    if (qVecs > 8)
      return false;
    bool hasIv = false;
    std::string ivCoeff;
    std::optional<int64_t> ivCoeffConst;
    if (!extractIvLinearCoeff(ldOp.getOffset(), forOp.getInductionVar(), forOp,
                              probeEnv0, probeInline, hasIv, ivCoeff,
                              ivCoeffConst) ||
        !hasIv)
      return false;
    bool maskedRows = (proof == MaskProof::Cols) && ci0.hasRowMask;
    if (maskedRows && ci0.rowMaskFn("0u", "0u") != ci1.rowMaskFn("0u", "0u"))
      return false;

    auto argOpt = resolvePtrArg(ldOp.getBase());
    bool isIdx32 = argOpt.has_value() && isArgIdx32Safe(funcOp_, *argOpt);
    std::string idxTy = isIdx32 ? "uint" : "long";
    std::string sfx = isIdx32 ? "u" : "L";
    bool stepDiv4 = false;
    std::string stepExpr;
    if (ivCoeffConst.has_value()) {
      int64_t sv = (*ivCoeffConst) * db.stepConst;
      stepExpr = std::to_string(sv) + sfx;
      stepDiv4 = ((sv % 4) == 0);
    } else {
      stepExpr = "(" + idxTy + "(" + ivCoeff + ") * " + idxTy + "(" +
                 std::to_string(db.stepConst) + "))";
      stepDiv4 = ((db.stepConst % 4) == 0);
    }
    Type elemTy =
        mlir::cast<RankedTensorType>(ldOp.getResult().getType()).getElementType();
    bool aligned16 =
        argOpt.has_value() && getArgAlignment(funcOp_, *argOpt) >= 16 &&
        stepDiv4 &&
        isExprDiv4AtVec4(ldOp.getOffset(), funcOp_, forOp.getInductionVar(),
                         lbConstOpt, db.stepConst, -1);

    hs.active = true;
    hs.aligned16 = aligned16;
    hs.transposeWrite = transWrite;
    hs.maskedRows = maskedRows;
    hs.exact = (totalVecs == qVecs * static_cast<int64_t>(tgThreads_));
    hs.totalVecs = totalVecs;
    hs.qVecs = qVecs;
    hs.vpr = C / 4;
    hs.ld = ld;
    hs.base = env.lookup(ldOp.getBase());
    hs.idxTy = idxTy;
    hs.srcV4 = mlirElemTypeToMsl(elemTy) + "4";
    hs.ptrTy = aligned16 ? ("device const " + hs.srcV4 + "*")
                         : ("device const packed_" + hs.srcV4 + "*");
    hs.stgTy = stgTy;
    hs.stgV4 = stgTy + "4";
    hs.otherExpr = ci0.otherExpr;
    hs.stepExpr = stepExpr;
    int64_t vpr = hs.vpr;
    bool uniformRows = hs.exact && (vpr > 0) &&
                       ((static_cast<int64_t>(tgThreads_) % vpr) == 0);
    bool singleBase =
        (qVecs > 1) && uniformRows && ci0.hasLinearRowStride &&
        (!isIdx32 || !ci0.rowStrideConst.has_value() ||
         *ci0.rowStrideConst >= 0);
    hs.singleBase = singleBase;

    auto emitSrSc = [&](const std::string &vlE) {
      if (vlE == "tenon_tid" && vpr == 1) {
        b_.line("const uint _sr = tenon_tid, _sc = 0u;");
      } else if (vlE == "tenon_tid" && (vpr & (vpr - 1)) == 0) {
        unsigned sh = 0;
        for (int64_t t = vpr; t > 1; t >>= 1)
          ++sh;
        b_.line("const uint _sr = (tenon_tid >> " + std::to_string(sh) +
                "u), _sc = ((tenon_tid & " + std::to_string(vpr - 1) +
                "u) << 2u);");
      } else {
        b_.line("const uint _vl = " + vlE + ";");
        b_.line("const uint _sr = _vl / " + std::to_string(vpr) + "u;");
        b_.line("const uint _sc = (_vl % " + std::to_string(vpr) + "u) * 4u;");
      }
    };

    if (singleBase) {
      int64_t rStep = static_cast<int64_t>(tgThreads_) / vpr;
      std::string offV = freshVar("hoff");
      b_.line(idxTy + " " + offV + ";");
      if (maskedRows) {
        for (int64_t q = 0; q < qVecs; ++q) {
          std::string okV = freshVar("hok");
          b_.line("bool " + okV + ";");
          hs.okV.push_back(okV);
        }
      }
      b_.line("{");
      b_.indent();
      emitSrSc("tenon_tid");
      std::string cOff = (ci0.colConst == 0)
                             ? (idxTy + "(_sc)")
                             : (idxTy + "(int(_sc) + " +
                                std::to_string(ci0.colConst) + ")");
      b_.line(offV + " = " + idxTy + "(" + ci0.rowBaseFn("_sr", "0u") +
              ") + " + cOff + ";");
      if (maskedRows) {
        for (int64_t q = 0; q < qVecs; ++q) {
          std::string rQ =
              (q == 0) ? "_sr"
                       : ("(_sr + " + std::to_string(q * rStep) + "u)");
          b_.line(hs.okV[q] + " = " + ci0.rowMaskFn(rQ, "0u") + ";");
        }
      }
      b_.dedent();
      b_.line("}");
      hs.offV.push_back(offV);
      if (ci0.rowStrideConst.has_value()) {
        int64_t stepElem = (*ci0.rowStrideConst) * rStep;
        hs.rowStepExpr = std::to_string(stepElem) + sfx;
      } else {
        std::string hsV = freshVar("hstep");
        std::string rsE = idxTy + "(" + ci0.rowStrideExpr + ")";
        if (rStep == 1) {
          b_.line("const " + idxTy + " " + hsV + " = " + rsE + ";");
        } else if (isIdx32 && (rStep & (rStep - 1)) == 0) {
          unsigned sh = 0;
          for (int64_t t = rStep; t > 1; t >>= 1)
            ++sh;
          b_.line("const uint " + hsV + " = (" + rsE + " << " +
                  std::to_string(sh) + "u);");
        } else {
          b_.line("const " + idxTy + " " + hsV + " = (" + rsE + " * " +
                  std::to_string(rStep) + sfx + ");");
        }
        hs.rowStepExpr = hsV;
      }
    } else {
      for (int64_t q = 0; q < qVecs; ++q) {
        std::string offV = freshVar("hoff");
        std::string okV = maskedRows ? freshVar("hok") : "";
        b_.line(idxTy + " " + offV + ";");
        if (maskedRows)
          b_.line("bool " + okV + ";");
        b_.line("{");
        b_.indent();
        std::string vlE =
            (q == 0) ? "tenon_tid"
                     : ("(tenon_tid + " +
                        std::to_string(q * static_cast<int64_t>(tgThreads_)) +
                        "u)");
        emitSrSc(vlE);
        std::string cOff = (ci0.colConst == 0)
                               ? (idxTy + "(_sc)")
                               : (idxTy + "(int(_sc) + " +
                                  std::to_string(ci0.colConst) + ")");
        b_.line(offV + " = " + idxTy + "(" + ci0.rowBaseFn("_sr", "0u") +
                ") + " + cOff + ";");
        if (maskedRows)
          b_.line(okV + " = " + ci0.rowMaskFn("_sr", "0u") + ";");
        b_.dedent();
        b_.line("}");
        hs.offV.push_back(offV);
        if (maskedRows)
          hs.okV.push_back(okV);
      }
    }
    return true;
  };

  auto emitHoistedLoad = [&](const HoistedVec4Op &hs,
                             const std::string &regPrefix,
                             std::vector<std::string> &regsOut) {
    regsOut.clear();
    std::string zeroV = hs.stgV4 + "(" + hs.stgTy + "(" + hs.otherExpr + "))";
    for (int64_t q = 0; q < hs.qVecs; ++q) {
      std::string rv = freshVar(regPrefix);
      std::string offExpr;
      if (hs.singleBase) {
        if (q == 0) {
          offExpr = hs.offV[0];
        } else if (q == 1) {
          offExpr = "(" + hs.offV[0] + " + " + hs.rowStepExpr + ")";
        } else if (hs.idxTy == "uint" && (q & (q - 1)) == 0) {
          unsigned sh = 0;
          for (int64_t t = q; t > 1; t >>= 1)
            ++sh;
          offExpr = "(" + hs.offV[0] + " + (" + hs.rowStepExpr + " << " +
                    std::to_string(sh) + "u))";
        } else {
          offExpr = "(" + hs.offV[0] + " + " + hs.idxTy + "(" +
                    std::to_string(q) + ") * " + hs.rowStepExpr + ")";
        }
      } else {
        offExpr = hs.offV[q];
      }
      std::string raw =
          "(*(" + hs.ptrTy + ")(" + hs.base + " + " + offExpr + "))";
      std::string ldE = hs.aligned16 ? raw : (hs.srcV4 + "(" + raw + ")");
      std::string stgE =
          (hs.stgV4 == hs.srcV4) ? ldE : (hs.stgV4 + "(" + ldE + ")");
      std::string cond;
      if (!hs.exact) {
        int64_t rem = hs.totalVecs - q * static_cast<int64_t>(tgThreads_);
        if (rem < static_cast<int64_t>(tgThreads_))
          cond = "(tenon_tid < " + std::to_string(rem) + "u)";
      }
      if (hs.maskedRows)
        cond = cond.empty() ? hs.okV[q] : ("(" + cond + " && " + hs.okV[q] + ")");
      b_.line(hs.stgV4 + " " + rv + " = " +
              (cond.empty() ? stgE : ("(" + cond + " ? " + stgE + " : " +
                                      zeroV + ")")) +
              ";");
      regsOut.push_back(rv);
    }
  };

  auto emitHoistedAdvance = [&](const HoistedVec4Op &hs) {
    for (const std::string &ov : hs.offV)
      b_.line(ov + " += " + hs.stepExpr + ";");
  };

  auto emitHoistedStore = [&](const HoistedVec4Op &hs,
                              const std::string &dstSmem,
                              const std::vector<std::string> &regs) {
    if (hs.exact && hs.vpr > 0 &&
        ((static_cast<int64_t>(tgThreads_) % hs.vpr) == 0)) {
      int64_t rStep = static_cast<int64_t>(tgThreads_) / hs.vpr;
      b_.line("{");
      b_.indent();
      if (hs.vpr == 1) {
        b_.line("const uint _sr = tenon_tid, _sc = 0u;");
      } else if ((hs.vpr & (hs.vpr - 1)) == 0) {
        unsigned sh = 0;
        for (int64_t t = hs.vpr; t > 1; t >>= 1)
          ++sh;
        b_.line("const uint _sr = (tenon_tid >> " + std::to_string(sh) +
                "u), _sc = ((tenon_tid & " + std::to_string(hs.vpr - 1) +
                "u) << 2u);");
      } else {
        b_.line("const uint _sr = tenon_tid / " + std::to_string(hs.vpr) +
                "u, _sc = (tenon_tid % " + std::to_string(hs.vpr) +
                "u) * 4u;");
      }
      if (!hs.transposeWrite) {
        b_.line("const uint _sb = _sr * " + std::to_string(hs.ld) + "u + _sc;");
        for (int64_t q = 0; q < hs.qVecs; ++q) {
          uint64_t delta = static_cast<uint64_t>(q * rStep) * hs.ld;
          std::string off =
              (delta == 0u) ? "_sb" : ("_sb + " + std::to_string(delta) + "u");
          if ((hs.ld % 4u) == 0u) {
            b_.line("*(threadgroup " + hs.stgV4 + "*)(" + dstSmem + " + " +
                    off + ") = " + regs[q] + ";");
          } else {
            b_.line("*(threadgroup " + hs.stgTy + "2*)(" + dstSmem + " + " +
                    off + ") = " + regs[q] + ".xy;");
            b_.line("*(threadgroup " + hs.stgTy + "2*)(" + dstSmem + " + " +
                    off + " + 2u) = " + regs[q] + ".zw;");
          }
        }
      } else {
        b_.line("const uint _sb = _sc * " + std::to_string(hs.ld) + "u + _sr;");
        for (int64_t q = 0; q < hs.qVecs; ++q) {
          uint64_t d0 = static_cast<uint64_t>(q * rStep);
          b_.line(dstSmem + "[_sb + " + std::to_string(0u * hs.ld + d0) +
                  "u] = " + regs[q] + ".x; " + dstSmem + "[_sb + " +
                  std::to_string(1u * hs.ld + d0) + "u] = " + regs[q] +
                  ".y; " + dstSmem + "[_sb + " +
                  std::to_string(2u * hs.ld + d0) + "u] = " + regs[q] +
                  ".z; " + dstSmem + "[_sb + " +
                  std::to_string(3u * hs.ld + d0) + "u] = " + regs[q] + ".w;");
        }
      }
      b_.dedent();
      b_.line("}");
      return;
    }
    for (int64_t q = 0; q < hs.qVecs; ++q) {
      int64_t rem = hs.totalVecs - q * static_cast<int64_t>(tgThreads_);
      bool needG = !hs.exact && (rem < static_cast<int64_t>(tgThreads_));
      if (needG) {
        b_.line("if (tenon_tid < " + std::to_string(rem) + "u) {");
        b_.indent();
      } else {
        b_.line("{");
        b_.indent();
      }
      std::string vlE =
          (q == 0) ? "tenon_tid"
                   : ("(tenon_tid + " +
                      std::to_string(q * static_cast<int64_t>(tgThreads_)) +
                      "u)");
      b_.line("const uint _vl = " + vlE + ", _sr = _vl / " +
              std::to_string(hs.vpr) + "u, _sc = (_vl % " +
              std::to_string(hs.vpr) + "u) * 4u;");
      if (!hs.transposeWrite) {
        if ((hs.ld % 4u) == 0u) {
          b_.line("*(threadgroup " + hs.stgV4 + "*)(" + dstSmem + " + _sr * " +
                  std::to_string(hs.ld) + "u + _sc) = " + regs[q] + ";");
        } else {
          b_.line("const uint _to = _sr * " + std::to_string(hs.ld) +
                  "u + _sc;");
          b_.line("*(threadgroup " + hs.stgTy + "2*)(" + dstSmem +
                  " + _to) = " + regs[q] + ".xy;");
          b_.line("*(threadgroup " + hs.stgTy + "2*)(" + dstSmem +
                  " + _to + 2u) = " + regs[q] + ".zw;");
        }
      } else {
        b_.line(dstSmem + "[(_sc + 0u) * " + std::to_string(hs.ld) +
                "u + _sr] = " + regs[q] + ".x;");
        b_.line(dstSmem + "[(_sc + 1u) * " + std::to_string(hs.ld) +
                "u + _sr] = " + regs[q] + ".y;");
        b_.line(dstSmem + "[(_sc + 2u) * " + std::to_string(hs.ld) +
                "u + _sr] = " + regs[q] + ".z;");
        b_.line(dstSmem + "[(_sc + 3u) * " + std::to_string(hs.ld) +
                "u + _sr] = " + regs[q] + ".w;");
      }
      b_.dedent();
      b_.line("}");
    }
  };

  auto emitDirectALoopBody = [&](const std::string &endExpr, MaskProof aProof,
                                 bool peelK) -> bool {
    std::string aBase = env.lookup(lhsLd.getBase());
    if (!peelK) {
      // Unpeeled fallback (e.g. K < BK): simple 1-buffer loop with tail MMA.
      std::string sb0 = freshVar("sb");
      declBufPtr(sb0, "", true);
      std::string ivN = freshVar("iv");
      b_.line("for (" + ivTy + " " + ivN + " = " + lbS + "; " + ivN + " < " +
              endExpr + "; " + ivN + " += " + stepS + ") {");
      b_.indent();
      DenseMap<Value, std::string> lEnv;
      DenseSet<Value> lInline;
      if (!setupIterEnv(ivN, lEnv, lInline))
        return false;
      if (!emitStageB(sb0, lEnv, lInline, MaskProof::None, false))
        return false;
      emitBarrier();
      RowContig2DInfo ciACur;
      if (!analyzeRowContig2D(lhsLd.getOffset(), lhsLd.getMask(),
                              lhsLd.getOther(), lTy.getElementType(), lEnv,
                              lInline, rowBroadcastSrc, false, ciACur))
        return false;
      emitSgmm2DMmaDirectAStep(sp, cfVar, aBase, ciACur, sb0, MaskProof::None,
                               lhsIdx32, true);
      emitBarrier();
      b_.dedent();
      b_.line("}");
      return true;
    }

    // Ping-pong double-buffered sb[2] with direct-device A (1 barrier/iter!).
    uint32_t kQuads = static_cast<uint32_t>(rR) / 4u;
    bool useKStep = sepGather.ok && gKGroups >= kQuads &&
                    lbConstOpt.has_value() && *lbConstOpt >= 0 &&
                    db.stepConst > 0;
    std::string ksQ1, ksR1, ksR0;
    if (useKStep) {
      ksQ1 = freshVar("dq1");
      ksR1 = freshVar("dr1");
      ksR0 = freshVar("dr0");
      std::string kInit =
          (*lbConstOpt == 0)
              ? ("(" + gKgVar + " * 4u)")
              : ("(" + std::to_string(*lbConstOpt) + "u + " + gKgVar + " * 4u)");
      if (sepGather.is3Digit) {
        std::string rInit = freshVar("dri");
        b_.line("int " + ksQ1 + " = int(" + kInit + " / " +
                std::to_string(sepGather.d01) + "u);");
        b_.line("const uint " + rInit + " = " + kInit + " - uint(" + ksQ1 +
                ") * " + std::to_string(sepGather.d01) + "u;");
        b_.line("int " + ksR1 + " = int(" + rInit + " / " +
                std::to_string(sepGather.d0) + "u);");
        b_.line("int " + ksR0 + " = int(" + rInit + ") - " + ksR1 + " * " +
                std::to_string(sepGather.d0) + ";");
      } else {
        b_.line("int " + ksQ1 + " = int(" + kInit + " / " +
                std::to_string(sepGather.d0) + "u);");
        b_.line("int " + ksR1 + " = 0;");
        b_.line("int " + ksR0 + " = int(" + kInit + ") - " + ksQ1 + " * " +
                std::to_string(sepGather.d0) + ";");
      }
    }

    std::string bufV = freshVar("dbb");
    b_.line("uint " + bufV + " = 0u;");
    b_.line("{");
    b_.indent();
    std::string sb0 = freshVar("sb");
    declBufPtr(sb0, "", true);
    if (sepGather.ok) {
      if (!emitSepGatherBody(sb0, lbS, true, useKStep, ksQ1, ksR1, ksR0))
        return false;
    } else {
      DenseMap<Value, std::string> pEnv;
      DenseSet<Value> pInline;
      if (!setupIterEnv(lbS, pEnv, pInline))
        return false;
      if (!emitStageB(sb0, pEnv, pInline, MaskProof::None, true))
        return false;
    }
    b_.dedent();
    b_.line("}");
    emitBarrier();

    std::string ivN = freshVar("iv");
    b_.line("for (" + ivTy + " " + ivN + " = (" + lbS + " + " + stepS + "); " +
            ivN + " < " + endExpr + "; " + ivN + " += " + stepS + ") {");
    b_.indent();
    std::string nxtV = freshVar("dbn");
    b_.line("const uint " + nxtV + " = " + bufV + " ^ 1u;");
    std::string sbNxt = freshVar("sbn");
    declBufPtr(sbNxt, nxtV, true);
    if (sepGather.ok) {
      if (!emitSepGatherBody(sbNxt, ivN, true, useKStep, ksQ1, ksR1, ksR0))
        return false;
    } else {
      DenseMap<Value, std::string> lEnv;
      DenseSet<Value> lInline;
      if (!setupIterEnv(ivN, lEnv, lInline))
        return false;
      if (!emitStageB(sbNxt, lEnv, lInline, MaskProof::None, true))
        return false;
    }
    std::string sbCur = freshVar("sbc");
    declBufPtr(sbCur, bufV, true);
    {
      DenseMap<Value, std::string> prevEnv;
      DenseSet<Value> prevInline;
      std::string ivPrev = "(" + ivN + " - " + stepS + ")";
      if (!setupIterEnv(ivPrev, prevEnv, prevInline))
        return false;
      RowContig2DInfo ciAPrev;
      if (!analyzeRowContig2D(lhsLd.getOffset(), lhsLd.getMask(),
                              lhsLd.getOther(), lTy.getElementType(), prevEnv,
                              prevInline, rowBroadcastSrc, false, ciAPrev))
        return false;
      emitSgmm2DMmaDirectAStep(sp, cfVar, aBase, ciAPrev, sbCur, aProof,
                               lhsIdx32, false);
    }
    emitBarrier();
    b_.line(bufV + " = " + nxtV + ";");
    b_.dedent();
    b_.line("}");

    std::string sbEnd = freshVar("sbe");
    declBufPtr(sbEnd, bufV, true);
    {
      DenseMap<Value, std::string> endEnv;
      DenseSet<Value> endInline;
      std::string ivLast = "(" + endExpr + " - " + stepS + ")";
      if (!setupIterEnv(ivLast, endEnv, endInline))
        return false;
      RowContig2DInfo ciAEnd;
      if (!analyzeRowContig2D(lhsLd.getOffset(), lhsLd.getMask(),
                              lhsLd.getOther(), lTy.getElementType(), endEnv,
                              endInline, rowBroadcastSrc, false, ciAEnd))
        return false;
      emitSgmm2DMmaDirectAStep(sp, cfVar, aBase, ciAEnd, sbEnd, aProof,
                               lhsIdx32, false);
    }
    return true;
  };

  auto emitLoopBody = [&](const std::string &endExpr, MaskProof aProof,
                          MaskProof bProof, bool peelK,
                          const RowContig2DInfo *ciA1Opt = nullptr,
                          const RowContig2DInfo *ciB1Opt = nullptr,
                          bool allowPrefetch = true) -> bool {
    if (directA)
      return emitDirectALoopBody(endExpr, aProof, peelK);

    if (!pingPong && (!usePrefetch || !allowPrefetch)) {
      std::string sa0 = freshVar("sa"), sb0 = freshVar("sb");
      declBufPtr(sa0, "", false);
      declBufPtr(sb0, "", true);
      std::string ivN = freshVar("iv");
      b_.line("for (" + ivTy + " " + ivN + " = " + lbS + "; " + ivN + " < " +
              endExpr + "; " + ivN + " += " + stepS + ") {");
      b_.indent();
      DenseMap<Value, std::string> lEnv;
      DenseSet<Value> lInline;
      if (!setupIterEnv(ivN, lEnv, lInline))
        return false;
      if (!emitStageMatrixToSmem(
              db.lhsVal, sp.aTransInSmem, sp.aTransInSmem ? sp.kStep : sp.mStep,
              sp.aTransInSmem ? sp.mStep : sp.kStep, "0u", "0u", false, false,
              sp.aLd, sa0, stgTy, lEnv, lInline, rowBroadcastSrc, aProof))
        return false;
      if (!emitStageB(sb0, lEnv, lInline, bProof, peelK))
        return false;
      emitBarrier();
      emitSgmm2DMmaStep(sp, cfVar, sa0, sb0, nullptr, 0u);
      emitBarrier();
      b_.dedent();
      b_.line("}");
      return true;
    }

    // Hoisted incremental vec4 path when both operands are K-peeled RowContig2D.
    if (peelK && lhsVec4 && rhsVec4 && ciA1Opt && ciB1Opt) {
      b_.line("{");
      b_.indent();
      HoistedVec4Op hsA, hsB;
      if (tryBuildHoistedVec4(lhsLd, ciA0, *ciA1Opt, lR, lC, sp.aLd, false,
                              aProof, hsA) &&
          tryBuildHoistedVec4(rhsLd, ciB0, *ciB1Opt, rR, rC, sp.bLd,
                              sp.bTransOnWrite, bProof, hsB)) {
        ++statVec4Stages_;
        std::string bufV;
        if (pingPong) {
          bufV = freshVar("dbb");
          b_.line("uint " + bufV + " = 0u;");
        }
        {
          std::string sa0 = freshVar("sa"), sb0 = freshVar("sb");
          declBufPtr(sa0, "", false);
          declBufPtr(sb0, "", true);
          std::vector<std::string> pa, pb;
          emitHoistedLoad(hsA, "pa", pa);
          emitHoistedLoad(hsB, "pb", pb);
          emitHoistedAdvance(hsA);
          emitHoistedAdvance(hsB);
          emitHoistedStore(hsA, sa0, pa);
          emitHoistedStore(hsB, sb0, pb);
        }
        emitBarrier();

        std::string ivN = freshVar("iv");
        b_.line("for (" + ivTy + " " + ivN + " = (" + lbS + " + " + stepS +
                "); " + ivN + " < " + endExpr + "; " + ivN + " += " + stepS +
                ") {");
        b_.indent();
        std::string nxtV;
        if (pingPong) {
          nxtV = freshVar("dbn");
          b_.line("const uint " + nxtV + " = " + bufV + " ^ 1u;");
        }
        std::vector<std::string> pfa, pfb;
        emitHoistedLoad(hsA, "pfa", pfa);
        emitHoistedLoad(hsB, "pfb", pfb);
        emitHoistedAdvance(hsA);
        emitHoistedAdvance(hsB);
        std::string saCur = freshVar("sac"), sbCur = freshVar("sbc");
        declBufPtr(saCur, bufV, false);
        declBufPtr(sbCur, bufV, true);
        emitSgmm2DMmaStep(sp, cfVar, saCur, sbCur, nullptr, 0u);
        if (!pingPong)
          emitBarrier();
        std::string saNxt = freshVar("san"), sbNxt = freshVar("sbn");
        declBufPtr(saNxt, nxtV, false);
        declBufPtr(sbNxt, nxtV, true);
        emitHoistedStore(hsA, saNxt, pfa);
        emitHoistedStore(hsB, sbNxt, pfb);
        emitBarrier();
        if (pingPong)
          b_.line(bufV + " = " + nxtV + ";");
        b_.dedent();
        b_.line("}");

        std::string saEnd = freshVar("sae"), sbEnd = freshVar("sbe");
        declBufPtr(saEnd, bufV, false);
        declBufPtr(sbEnd, bufV, true);
        emitSgmm2DMmaStep(sp, cfVar, saEnd, sbEnd, nullptr, 0u);
        b_.dedent();
        b_.line("}");
        return true;
      }
      b_.dedent();
      b_.line("}");
    }

    std::string bufV;
    if (pingPong) {
      bufV = freshVar("dbb");
      b_.line("uint " + bufV + " = 0u;");
    }
    b_.line("{");
    b_.indent();
    std::string iv0 = freshVar("iv0");
    b_.line(ivTy + " " + iv0 + " = " + lbS + ";");
    DenseMap<Value, std::string> pEnv;
    DenseSet<Value> pInline;
    if (!setupIterEnv(iv0, pEnv, pInline))
      return false;
    std::string sa0 = freshVar("sa"), sb0 = freshVar("sb");
    declBufPtr(sa0, "", false);
    declBufPtr(sb0, "", true);
    if (!emitStageMatrixToSmem(
            db.lhsVal, sp.aTransInSmem, sp.aTransInSmem ? sp.kStep : sp.mStep,
            sp.aTransInSmem ? sp.mStep : sp.kStep, "0u", "0u", false, false,
            sp.aLd, sa0, stgTy, pEnv, pInline, rowBroadcastSrc, aProof))
      return false;
    if (!emitStageB(sb0, pEnv, pInline, bProof, peelK))
      return false;
    b_.dedent();
    b_.line("}");
    emitBarrier();

    std::string ivN = freshVar("iv");
    b_.line("for (" + ivTy + " " + ivN + " = (" + lbS + " + " + stepS + "); " +
            ivN + " < " + endExpr + "; " + ivN + " += " + stepS + ") {");
    b_.indent();
    std::string nxtV;
    if (pingPong) {
      nxtV = freshVar("dbn");
      b_.line("const uint " + nxtV + " = " + bufV + " ^ 1u;");
    }
    DenseMap<Value, std::string> lEnv;
    DenseSet<Value> lInline;
    if (!setupIterEnv(ivN, lEnv, lInline))
      return false;
    PrefetchPlan pfA, pfB;
    if (!emitPrefetchLoadFromGmem(lhsLd, sp.aLd, stgTy, lEnv, lInline,
                                  rowBroadcastSrc, pfA, aProof))
      return false;
    if (!emitPrefetchLoadFromGmem(rhsLd, sp.bLd, stgTy, lEnv, lInline,
                                  rowBroadcastSrc, pfB, bProof,
                                  sp.bTransOnWrite))
      return false;
    std::string saCur = freshVar("sac"), sbCur = freshVar("sbc");
    declBufPtr(saCur, bufV, false);
    declBufPtr(sbCur, bufV, true);
    emitSgmm2DMmaStep(sp, cfVar, saCur, sbCur, nullptr, 0u);
    if (!pingPong)
      emitBarrier();
    std::string saNxt = freshVar("san"), sbNxt = freshVar("sbn");
    declBufPtr(saNxt, nxtV, false);
    declBufPtr(sbNxt, nxtV, true);
    emitPrefetchStoreToSmem(pfA, saNxt);
    emitPrefetchStoreToSmem(pfB, sbNxt);
    emitBarrier();
    if (pingPong)
      b_.line(bufV + " = " + nxtV + ";");
    b_.dedent();
    b_.line("}");

    std::string saEnd = freshVar("sae"), sbEnd = freshVar("sbe");
    declBufPtr(saEnd, bufV, false);
    declBufPtr(sbEnd, bufV, true);
    emitSgmm2DMmaStep(sp, cfVar, saEnd, sbEnd, nullptr, 0u);
    return true;
  };

  // Probe whether operands support an unbranched / K-peeled interior fast path.
  bool canTryUnbranched = false;
  bool hasScalarLoopOps = false;
  for (Operation &bop : *forOp.getBody()) {
    if (mlir::isa<scf::YieldOp, DotOp, arith::ConstantOp>(&bop) ||
        foldedPermutes_.contains(&bop) || fusedDotLoads_.contains(&bop))
      continue;
    if (bop.getNumResults() == 1 && !isTensorValue(bop.getResult(0))) {
      hasScalarLoopOps = true;
      break;
    }
  }

  auto andCond = [](std::string &cond, const std::string &s) {
    if (!s.empty())
      cond = cond.empty() ? s : ("(" + cond + " && " + s + ")");
  };
  auto addColCond = [&](std::string &cond, const RowContig2DInfo &c0,
                        const RowContig2DInfo &c1, int64_t C) {
    if (!c0.colStrideIsOne)
      andCond(cond, "(" + c0.colStrideExpr + " == 1)");
    std::string colLast = std::to_string(C - 4) + "u";
    andCond(cond, buildColVecGuard(c0, "0u", 4));
    andCond(cond, buildColVecGuard(c0, colLast, 4));
    andCond(cond, buildColVecGuard(c1, "0u", 4));
    andCond(cond, buildColVecGuard(c1, colLast, 4));
  };
  auto addRowCond = [&](std::string &cond, const RowContig2DInfo &c0,
                        const RowContig2DInfo &c1, int64_t R) {
    std::string rLast = std::to_string(R - 1) + "u";
    for (const RowContig2DInfo *c : {&c0, &c1}) {
      if (!c->hasRowMask)
        continue;
      andCond(cond, c->rowMaskFn("0u", "0u"));
      andCond(cond, c->rowMaskFn(rLast, "0u"));
    }
  };

  if (!hasScalarLoopOps && lhsVec4 && rhsVec4) {
    ensureTileSmemFree();
    std::string kFullV = freshVar("kfe");
    b_.line(ivTy + " " + kFullV + " = (" + lbS + " < " + ubS + ") ? (" + lbS +
            " + ((" + ubS + " - " + lbS + ") / " + stepS + ") * " + stepS +
            ") : " + lbS + ";");
    std::string kLastExpr = "(" + kFullV + " - " + stepS + ")";
    DenseMap<Value, std::string> probeEnv1 = probeEnv0;
    probeEnv1[forOp.getInductionVar()] = kLastExpr;
    RowContig2DInfo ciA1, ciB1;
    if (analyzeRowContig2D(lhsLd.getOffset(), lhsLd.getMask(), lhsLd.getOther(),
                           lTy.getElementType(), probeEnv1, probeInline,
                           rowBroadcastSrc, false, ciA1) &&
        analyzeRowContig2D(rhsLd.getOffset(), rhsLd.getMask(), rhsLd.getOther(),
                           rTy.getElementType(), probeEnv1, probeInline,
                           rowBroadcastSrc, false, ciB1)) {
      canTryUnbranched = true;
      std::string colCond = "(" + lbS + " < " + kFullV + ")";
      addColCond(colCond, ciA0, ciA1, lC);
      addColCond(colCond, ciB0, ciB1, rC);
      bool anyARowMask = ciA0.hasRowMask || ciA1.hasRowMask;
      bool anyBRowMask = ciB0.hasRowMask || ciB1.hasRowMask;
      bool aRowsConvex = ciA0.rowMaskConvex && ciA1.rowMaskConvex;
      bool bRowsConvex = ciB0.rowMaskConvex && ciB1.rowMaskConvex;
      std::string aRowCond, bRowCond;
      if (anyARowMask && aRowsConvex)
        addRowCond(aRowCond, ciA0, ciA1, lR);
      if (anyBRowMask && bRowsConvex)
        addRowCond(bRowCond, ciB0, ciB1, rR);

      b_.line("if (" + colCond + ") {");
      b_.indent();
      if (!anyARowMask && !anyBRowMask) {
        if (!emitLoopBody(kFullV, MaskProof::All, MaskProof::All, true, &ciA1,
                          &ciB1))
          return false;
      } else if (!aRowCond.empty() && !bRowCond.empty()) {
        b_.line("if ((" + aRowCond + ") && (" + bRowCond + ")) {");
        b_.indent();
        if (!emitLoopBody(kFullV, MaskProof::All, MaskProof::All, true, &ciA1,
                          &ciB1))
          return false;
        b_.dedent();
        b_.line("} else if (" + bRowCond + ") {");
        b_.indent();
        if (!emitLoopBody(kFullV, MaskProof::Cols, MaskProof::All, true, &ciA1,
                          &ciB1))
          return false;
        b_.dedent();
        b_.line("} else {");
        b_.indent();
        if (!emitLoopBody(kFullV, MaskProof::Cols, MaskProof::Cols, true, &ciA1,
                          &ciB1))
          return false;
        b_.dedent();
        b_.line("}");
      } else if (!aRowCond.empty() && !anyBRowMask) {
        b_.line("if (" + aRowCond + ") {");
        b_.indent();
        if (!emitLoopBody(kFullV, MaskProof::All, MaskProof::All, true, &ciA1,
                          &ciB1))
          return false;
        b_.dedent();
        b_.line("} else {");
        b_.indent();
        if (!emitLoopBody(kFullV, MaskProof::Cols, MaskProof::All, true, &ciA1,
                          &ciB1))
          return false;
        b_.dedent();
        b_.line("}");
      } else if (!bRowCond.empty() && !anyARowMask) {
        b_.line("if (" + bRowCond + ") {");
        b_.indent();
        if (!emitLoopBody(kFullV, MaskProof::All, MaskProof::All, true, &ciA1,
                          &ciB1))
          return false;
        b_.dedent();
        b_.line("} else {");
        b_.indent();
        if (!emitLoopBody(kFullV, MaskProof::All, MaskProof::Cols, true, &ciA1,
                          &ciB1))
          return false;
        b_.dedent();
        b_.line("}");
      } else {
        MaskProof ap = anyARowMask ? MaskProof::Cols : MaskProof::All;
        MaskProof bp = anyBRowMask ? MaskProof::Cols : MaskProof::All;
        if (!emitLoopBody(kFullV, ap, bp, true, &ciA1, &ciB1))
          return false;
      }
      b_.line("if (" + kFullV + " < " + ubS + ") {");
      b_.indent();
      emitBarrier();
      DenseMap<Value, std::string> tEnv;
      DenseSet<Value> tInline;
      if (!setupIterEnv(kFullV, tEnv, tInline))
        return false;
      std::string sat = freshVar("sa"), sbt = freshVar("sb");
      declBufPtr(sat, "", false);
      declBufPtr(sbt, "", true);
      if (!emitStageMatrixToSmem(
              db.lhsVal, sp.aTransInSmem,
              sp.aTransInSmem ? sp.kStep : sp.mStep,
              sp.aTransInSmem ? sp.mStep : sp.kStep, "0u", "0u", false, false,
              sp.aLd, sat, stgTy, tEnv, tInline, rowBroadcastSrc))
        return false;
      if (!emitStageB(sbt, tEnv, tInline, MaskProof::None, false))
        return false;
      emitBarrier();
      emitSgmm2DMmaStep(sp, cfVar, sat, sbt, nullptr, 0u);
      b_.dedent();
      b_.line("}");
      b_.dedent();
      b_.line("} else if (" + lbS + " < " + ubS + ") {");
      b_.indent();
      if (!emitLoopBody(ubS, MaskProof::None, MaskProof::None, false, nullptr,
                        nullptr, /*allowPrefetch=*/false))
        return false;
      b_.dedent();
      b_.line("}");
    }
  } else if (!hasScalarLoopOps && lhsVec4 && rhsGather1Col &&
             (directA || (!pingPong && !usePrefetch))) {
    // Peel K-tail for vec4-LHS + 1-col-gather-RHS loops (e.g., implicit-GEMM
    // Conv2D): main loop drops K-bounds on both A and B.
    ensureTileSmemFree();
    std::string kFullV = freshVar("kfe");
    b_.line(ivTy + " " + kFullV + " = (" + lbS + " < " + ubS + ") ? (" + lbS +
            " + ((" + ubS + " - " + lbS + ") / " + stepS + ") * " + stepS +
            ") : " + lbS + ";");
    std::string kLastExpr = "(" + kFullV + " - " + stepS + ")";
    DenseMap<Value, std::string> probeEnv1 = probeEnv0;
    probeEnv1[forOp.getInductionVar()] = kLastExpr;
    RowContig2DInfo ciA1;
    if (analyzeRowContig2D(lhsLd.getOffset(), lhsLd.getMask(), lhsLd.getOther(),
                           lTy.getElementType(), probeEnv1, probeInline,
                           rowBroadcastSrc, false, ciA1)) {
      canTryUnbranched = true;
      std::string colCond = "(" + lbS + " < " + kFullV + ")";
      addColCond(colCond, ciA0, ciA1, lC);
      bool anyRowMask = ciA0.hasRowMask || ciA1.hasRowMask;
      bool rowsConvex = ciA0.rowMaskConvex && ciA1.rowMaskConvex;
      std::string rowCond;
      if (anyRowMask && rowsConvex)
        addRowCond(rowCond, ciA0, ciA1, lR);

      b_.line("if (" + colCond + ") {");
      b_.indent();
      if (!anyRowMask) {
        if (!emitLoopBody(kFullV, MaskProof::All, MaskProof::None, true))
          return false;
      } else if (!rowCond.empty()) {
        b_.line("if (" + rowCond + ") {");
        b_.indent();
        if (!emitLoopBody(kFullV, MaskProof::All, MaskProof::None, true))
          return false;
        b_.dedent();
        b_.line("} else {");
        b_.indent();
        if (!emitLoopBody(kFullV, MaskProof::Cols, MaskProof::None, true))
          return false;
        b_.dedent();
        b_.line("}");
      } else {
        if (!emitLoopBody(kFullV, MaskProof::Cols, MaskProof::None, true))
          return false;
      }
      b_.line("if (" + kFullV + " < " + ubS + ") {");
      b_.indent();
      if (directA)
        emitBarrier();
      DenseMap<Value, std::string> tEnv;
      DenseSet<Value> tInline;
      if (!setupIterEnv(kFullV, tEnv, tInline))
        return false;
      std::string sbt = freshVar("sb");
      declBufPtr(sbt, "", true);
      if (!directA) {
        std::string sat = freshVar("sa");
        declBufPtr(sat, "", false);
        if (!emitStageMatrixToSmem(
                db.lhsVal, sp.aTransInSmem,
                sp.aTransInSmem ? sp.kStep : sp.mStep,
                sp.aTransInSmem ? sp.mStep : sp.kStep, "0u", "0u", false, false,
                sp.aLd, sat, stgTy, tEnv, tInline, rowBroadcastSrc))
          return false;
        if (!emitStageB(sbt, tEnv, tInline, MaskProof::None, false))
          return false;
        emitBarrier();
        emitSgmm2DMmaStep(sp, cfVar, sat, sbt, nullptr, 0u);
      } else {
        if (!emitStageB(sbt, tEnv, tInline, MaskProof::None, false))
          return false;
        emitBarrier();
        RowContig2DInfo ciATail;
        if (!analyzeRowContig2D(lhsLd.getOffset(), lhsLd.getMask(),
                                lhsLd.getOther(), lTy.getElementType(), tEnv,
                                tInline, rowBroadcastSrc, false, ciATail))
          return false;
        emitSgmm2DMmaDirectAStep(sp, cfVar, env.lookup(lhsLd.getBase()),
                                 ciATail, sbt, MaskProof::None, lhsIdx32, true);
      }
      b_.dedent();
      b_.line("}");
      b_.dedent();
      b_.line("} else if (" + lbS + " < " + ubS + ") {");
      b_.indent();
      if (!emitLoopBody(ubS, MaskProof::None, MaskProof::None, false, nullptr,
                        nullptr, /*allowPrefetch=*/false))
        return false;
      b_.dedent();
      b_.line("}");
    }
  }

  if (!canTryUnbranched) {
    ensureTileSmemFree();
    b_.line("if (" + lbS + " < " + ubS + ") {");
    b_.indent();
    if (!emitLoopBody(ubS, MaskProof::None, MaskProof::None, false))
      return false;
    b_.dedent();
    b_.line("}");
  }

  markTileSmemPending(0u, (pingPong ? 2u : 1u) * db.bufStrideBytes);

  SgmmFragInfo fi{cfVar, sp, /*inPlaceLoopAcc=*/true, Value(), sp.useMma2};
  if (db.directStore) {
    sgmmFrags[forOp.getResult(0)] = fi;
    return true;
  }

  Type outTy = forOp.getResult(0).getType();
  std::string outV = freshVar("lout");
  declTileVar(outTy, outV);
  bool evalOk = true;
  materializeSgmmFrag(fi, outTy, outV, Value(), env, inlineVals,
                      rowBroadcastSrc, evalOk);
  if (!evalOk)
    return false;
  env[forOp.getResult(0)] = outV;
  return true;
}

} // namespace tenon::m1::detail::tile_pipeline
