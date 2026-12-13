#include "MslReduceNormTranslator.hpp"
#include "MslBuilder.hpp"

#include "tenon-mlir/Dialects/TenonHL/TenonHLOps.h"
#include "tenon-mlir/Passes/ScheduleUtils.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace mlir;
using namespace mlir::tenon::hl;

namespace tenon::m1::detail {

namespace {

enum class VecMode { Aligned, Peel, Packed };

struct ResolvedOp {
  std::string expr;
  std::optional<int64_t> konst;
  bool isPtr = false;
  bool aligned16 = false;
  int64_t alignBytes = 0;
  int32_t argIdx = -1;
  ScalarDType dtype = ScalarDType::F32;
};

struct AuxPtr {
  std::string name, ptr, base;
};

static const char *vecType(VecMode m) {
  return m == VecMode::Packed ? "packed_float4" : "float4";
}

static std::string peelHeadExpr(VecMode m, const std::string &base,
                                const std::string &len) {
  return m != VecMode::Peel
             ? "0u"
             : ("min(uint((4L - (" + base + " & 3L)) & 3L), " + len + ")");
}

static bool konstMult(const ResolvedOp &o, int64_t m) {
  return o.konst.has_value() && (*o.konst % m) == 0;
}

static bool allAligned16(const std::vector<ResolvedOp> &ops,
                         std::initializer_list<size_t> idxs) {
  for (size_t i : idxs)
    if (i >= ops.size() || !ops[i].aligned16)
      return false;
  return true;
}

static VecMode pickVecMode(const std::vector<ResolvedOp> &ops,
                           std::initializer_list<size_t> ptrIdxs,
                           bool basesMult4) {
  if (!allAligned16(ops, ptrIdxs))
    return VecMode::Packed;
  return basesMult4 ? VecMode::Aligned : VecMode::Peel;
}

static uint32_t fitDivisor(uint32_t threads, uint32_t block) {
  return static_cast<uint32_t>(mlir::tenon::fitDivisor(threads, block));
}

static uint32_t resolveTgThreads(Operation *op, func::FuncOp funcOp,
                                 uint32_t fallback) {
  if (auto a = op->getAttrOfType<IntegerAttr>("tenon.tg_threads"))
    return static_cast<uint32_t>(a.getInt());
  if (auto a = funcOp->getAttrOfType<IntegerAttr>("tenon.tg_threads"))
    return static_cast<uint32_t>(a.getInt());
  return fallback;
}

static bool resolveOperand(Value v, func::FuncOp funcOp,
                           const std::vector<ParamSlot> &slots, ResolvedOp &out,
                           std::string &err, int depth = 0) {
  if (!v || depth > 12) {
    err = "unable to resolve fused op operand";
    return false;
  }
  if (auto arg = mlir::dyn_cast<BlockArgument>(v)) {
    unsigned idx = arg.getArgNumber();
    if (arg.getOwner() != &funcOp.front() || idx >= slots.size()) {
      err = "fused op operand is not an entry kernel parameter";
      return false;
    }
    out.argIdx = static_cast<int32_t>(idx);
    out.isPtr = slots[idx].is_pointer;
    out.alignBytes = out.isPtr ? getArgAlignment(funcOp, idx) : 0;
    out.aligned16 = out.isPtr && out.alignBytes >= 16;
    out.dtype = slots[idx].dtype;
    out.expr = slots[idx].name;
    out.konst = std::nullopt;
    return true;
  }
  Operation *def = v.getDefiningOp();
  if (!def) {
    err = "fused op operand has no defining op";
    return false;
  }
  if (auto cst = mlir::dyn_cast<arith::ConstantOp>(def)) {
    out.isPtr = false;
    out.dtype = mlirTypeToScalarDType(v.getType());
    if (auto ba = mlir::dyn_cast<BoolAttr>(cst.getValue())) {
      out.konst = ba.getValue() ? 1 : 0;
      out.expr = ba.getValue() ? "1" : "0";
      return true;
    }
    if (auto ia = mlir::dyn_cast<IntegerAttr>(cst.getValue())) {
      out.konst = ia.getInt();
      out.expr = formatIntLiteral(ia.getInt(), v.getType());
      return true;
    }
    if (auto fa = mlir::dyn_cast<FloatAttr>(cst.getValue())) {
      out.konst = std::nullopt;
      out.expr = formatFloatLiteral(fa.getValueAsDouble(), v.getType().isF16());
      return true;
    }
    err = "unsupported constant attribute in fused op operand";
    return false;
  }
  if (auto castOp = mlir::dyn_cast<memref::CastOp>(def))
    return resolveOperand(castOp.getSource(), funcOp, slots, out, err, depth + 1);
  if (mlir::isa<arith::ExtSIOp, arith::ExtUIOp, arith::TruncIOp,
                arith::IndexCastOp, arith::SIToFPOp, arith::UIToFPOp,
                arith::ExtFOp, arith::TruncFOp>(def)) {
    ResolvedOp inner;
    if (!resolveOperand(def->getOperand(0), funcOp, slots, inner, err, depth + 1))
      return false;
    out = inner;
    out.dtype = mlirTypeToScalarDType(v.getType());
    out.expr = mlirElemTypeToMsl(v.getType()) + "(" + inner.expr + ")";
    return true;
  }
  err = "unsupported operand producer '" +
        def->getName().getStringRef().str() + "' in fused op";
  return false;
}

static void replaceAll(std::string &s, const std::string &from,
                       const std::string &to) {
  for (size_t pos = s.find(from); pos != std::string::npos;
       pos = s.find(from, pos + to.size()))
    s.replace(pos, from.size(), to);
}

class ReduceNormEmitter {
public:
  ReduceNormEmitter(func::FuncOp funcOp, const CompileOptions &opts)
      : funcOp_(funcOp), opts_(opts), slots_(buildParamSlots(funcOp)) {}

  bool resolveAll(Operation *op, std::vector<ResolvedOp> &ops) {
    ops.clear();
    ops.reserve(op->getNumOperands());
    for (Value v : op->getOperands()) {
      ResolvedOp r;
      if (!resolveOperand(v, funcOp_, slots_, r, err_))
        return false;
      ops.push_back(std::move(r));
    }
    return true;
  }

  void markWritable(const ResolvedOp &op) {
    if (op.argIdx >= 0 && static_cast<size_t>(op.argIdx) < slots_.size())
      slots_[op.argIdx].writable = true;
  }

  bool checkF32Ptrs(const std::vector<ResolvedOp> &ops,
                    std::initializer_list<size_t> idxs, const char *what) {
    for (size_t i : idxs) {
      if (i >= ops.size() || !ops[i].isPtr ||
          ops[i].dtype != ScalarDType::F32) {
        err_ = std::string(what) + ": operand " + std::to_string(i) +
               " must be an f32 device pointer";
        return false;
      }
    }
    return true;
  }

  void emitVecReduceLoop(VecMode mode, uint32_t tg, const std::string &xptr,
                         const std::string &base, const std::string &len,
                         const std::string &vstmt, const std::string &sstmt) {
    const char *vt = vecType(mode);
    std::string tgs = std::to_string(tg);
    b_.raw("  {\n"
           "    const uint tenon_len = " + len + ";\n"
           "    const uint tenon_hd = " + peelHeadExpr(mode, base, "tenon_len") + ";\n"
           "    const uint tenon_nv = (tenon_len - tenon_hd) >> 2;\n"
           "    device const " + std::string(vt) + "* tenon_xv = (device const " + vt + "*)(" + xptr + " + " + base + " + tenon_hd);\n"
           "    for (uint tenon_i = tenon_tid; tenon_i < tenon_nv; tenon_i += " + tgs + "u) {\n"
           "      const float4 tenon_v = float4(tenon_xv[tenon_i]);\n"
           "      " + vstmt + "\n"
           "    }\n"
           "    const uint tenon_rem = tenon_len - (tenon_nv << 2);\n"
           "    for (uint tenon_r = tenon_tid; tenon_r < tenon_rem; tenon_r += " + tgs + "u) {\n"
           "      const uint tenon_j = tenon_r < tenon_hd ? tenon_r : tenon_r + (tenon_nv << 2);\n"
           "      const float tenon_s = " + xptr + "[" + base + " + long(tenon_j)];\n"
           "      " + sstmt + "\n"
           "    }\n"
           "  }\n");
  }

  void emitVecMapLoop(VecMode mode, uint32_t tg, const std::string &xptr,
                      const std::string &optr, const std::string &base,
                      const std::string &len, const std::string &vexpr,
                      const std::string &sexpr, bool reverse,
                      const std::vector<AuxPtr> &aux = {}) {
    const char *vt = vecType(mode);
    std::string tgs = std::to_string(tg);
    std::string s =
        "  {\n"
        "    const uint tenon_len = " + len + ";\n"
        "    const uint tenon_hd = " + peelHeadExpr(mode, base, "tenon_len") + ";\n"
        "    const uint tenon_nv = (tenon_len - tenon_hd) >> 2;\n"
        "    device const " + std::string(vt) + "* tenon_xv = (device const " + vt + "*)(" + xptr + " + " + base + " + tenon_hd);\n"
        "    device " + std::string(vt) + "* tenon_ov = (device " + vt + "*)(" + optr + " + " + base + " + tenon_hd);\n";
    for (const AuxPtr &a : aux)
      s += "    device const " + std::string(vt) + "* tenon_" + a.name + "v = (device const " + vt + "*)(" + a.ptr + " + " + a.base + " + tenon_hd);\n";
    s += reverse ? ("    for (int tenon_i = int(tenon_nv) - 1 - int(tenon_tid); tenon_i >= 0; tenon_i -= " + tgs + ") {\n")
                 : ("    for (uint tenon_i = tenon_tid; tenon_i < tenon_nv; tenon_i += " + tgs + "u) {\n");
    s += "      const float4 tenon_v = float4(tenon_xv[tenon_i]);\n";
    for (const AuxPtr &a : aux)
      s += "      const float4 tenon_" + a.name + " = float4(tenon_" + a.name + "v[tenon_i]);\n";
    s += "      tenon_ov[tenon_i] = " + std::string(vt) + "(" + vexpr + ");\n"
         "    }\n"
         "    const uint tenon_rem = tenon_len - (tenon_nv << 2);\n"
         "    for (uint tenon_r = tenon_tid; tenon_r < tenon_rem; tenon_r += " + tgs + "u) {\n"
         "      const uint tenon_j = tenon_r < tenon_hd ? tenon_r : tenon_r + (tenon_nv << 2);\n"
         "      const float tenon_s = " + xptr + "[" + base + " + long(tenon_j)];\n";
    for (const AuxPtr &a : aux)
      s += "      const float tenon_" + a.name + "s = " + a.ptr + "[" + a.base + " + long(tenon_j)];\n";
    s += "      " + optr + "[" + base + " + long(tenon_j)] = " + sexpr + ";\n"
         "    }\n"
         "  }\n";
    b_.raw(s);
  }

  void emitPartialSumReduce(uint32_t tg, uint32_t nsg, const char *vt,
                            const std::string &ptrExpr,
                            const std::string &lenExpr,
                            const std::string &resVar) {
    std::string tgs = std::to_string(tg), nsgs = std::to_string(nsg);
    b_.raw("  threadgroup float tenon_sh[" + nsgs + "];\n"
           "  const long tenon_pn = long(" + lenExpr + "), tenon_pnv = tenon_pn >> 2;\n"
           "  device const " + std::string(vt) + "* tenon_pv = (device const " + vt + "*)(" + ptrExpr + ");\n"
           "  float4 tenon_p4 = float4(0.0f);\n"
           "  for (long i = long(tenon_tid); i < tenon_pnv; i += " + tgs + "L) tenon_p4 += float4(tenon_pv[i]);\n"
           "  float tenon_p = (tenon_p4.x + tenon_p4.y) + (tenon_p4.z + tenon_p4.w);\n"
           "  const long tenon_ptl = tenon_pnv << 2;\n"
           "  for (long r = long(tenon_tid); r < tenon_pn - tenon_ptl; r += " + tgs + "L) tenon_p += " + ptrExpr + "[tenon_ptl + r];\n"
           "  const float " + resVar + " = tenon_sum_tg(tenon_p, tenon_sh, tenon_lane, tenon_sgid, " + nsgs + "u);\n");
  }

  void emitChunkedVec4Reduce(uint32_t tg, uint32_t nsg,
                             const std::string &totalExpr,
                             const std::string &outExpr,
                             const std::string &setupDecl,
                             const std::string &load2x,
                             const std::string &acc0, const std::string &acc1,
                             const std::string &load1x,
                             const std::string &tailLoad,
                             const std::string &tailAcc) {
    std::string tgs = std::to_string(tg), nsgs = std::to_string(nsg);
    std::string step2 = std::to_string(2L * static_cast<long>(tg));
    b_.raw("  threadgroup float tenon_sh[" + nsgs + "];\n"
           "  const long tenon_total = long(" + totalExpr + "), tenon_nv = tenon_total >> 2;\n"
           "  const long tenon_ck = (tenon_nv + long(tenon_npg.x) - 1L) / long(tenon_npg.x);\n"
           "  const long tenon_s0 = long(tenon_gid.x) * tenon_ck, tenon_e0 = min(tenon_s0 + tenon_ck, tenon_nv);\n" +
           setupDecl +
           "  float4 tenon_a0 = float4(0.0f), tenon_a1 = float4(0.0f);\n"
           "  long tenon_i = tenon_s0 + long(tenon_tid);\n"
           "  for (; tenon_i + " + tgs + "L < tenon_e0; tenon_i += " + step2 + "L) {\n"
           "    " + load2x + "\n"
           "    " + acc0 + "\n"
           "    " + acc1 + "\n"
           "  }\n"
           "  for (; tenon_i < tenon_e0; tenon_i += " + tgs + "L) {\n"
           "    " + load1x + "\n"
           "    " + acc0 + "\n"
           "  }\n"
           "  tenon_a0 += tenon_a1;\n"
           "  float tenon_acc = (tenon_a0.x + tenon_a0.y) + (tenon_a0.z + tenon_a0.w);\n"
           "  if (tenon_gid.x == 0u) {\n"
           "    const long tenon_tail = tenon_nv << 2;\n"
           "    for (long r = long(tenon_tid); r < tenon_total - tenon_tail; r += " + tgs + "L) {\n"
           "      " + tailLoad + "\n"
           "      " + tailAcc + "\n"
           "    }\n"
           "  }\n"
           "  const float tenon_tot = tenon_sum_tg(tenon_acc, tenon_sh, tenon_lane, tenon_sgid, " + nsgs + "u);\n"
           "  if (tenon_tid == 0u) " + outExpr + "[tenon_gid.x] = tenon_tot;\n");
  }

  void emitWfAccum(uint32_t nsg, const std::string &shiftExpr) {
    b_.requireWelford();
    b_.raw("  threadgroup tenon_wf tenon_shw[" + std::to_string(nsg) + "];\n"
           "  const float tenon_wk = " + shiftExpr + ";\n"
           "  uint tenon_wcnt = 0u; float tenon_wsum = 0.0f; float tenon_wss = 0.0f;\n");
  }

  static constexpr const char *kWfVec =
      "const float4 tenon_wd = tenon_v - tenon_wk; "
      "tenon_wsum += (tenon_wd.x + tenon_wd.y) + (tenon_wd.z + tenon_wd.w); "
      "tenon_wss += dot(tenon_wd, tenon_wd); tenon_wcnt += 4u;";
  static constexpr const char *kWfScalar =
      "const float tenon_wd = tenon_s - tenon_wk; "
      "tenon_wsum += tenon_wd; tenon_wss = fma(tenon_wd, tenon_wd, tenon_wss); "
      "tenon_wcnt += 1u;";

  TranslateResult finishResult(uint32_t tgX, uint32_t tgY, uint32_t vecWidth) {
    TranslateResult res;
    res.ok = true;
    res.msl_source = b_.finish();
    res.launch_spec.entry_name = funcOp_.getName().str();
    res.launch_spec.tg_x = tgX;
    res.launch_spec.tg_y = tgY;
    res.launch_spec.tg_z = 1;
    res.launch_spec.threadgroup_mem_bytes = 0;
    res.launch_spec.vec_width = vecWidth;
    res.launch_spec.fast_math = opts_.fast_math;
    res.launch_spec.param_slots = slots_;
    return res;
  }

  TranslateResult fail(const std::string &msg) {
    TranslateResult res;
    res.ok = false;
    res.error = msg;
    return res;
  }

  // ==========================================================================
  // 1. Online Softmax / LogSoftmax (single-pass exp2/fma + reverse output)
  // ==========================================================================
  TranslateResult emitOnlineSoftmax(OnlineSoftmaxOp op) {
    std::vector<ResolvedOp> ops;
    if (!resolveAll(op, ops))
      return fail(err_);
    if (ops.size() != 4 || !checkF32Ptrs(ops, {0, 1}, "online_softmax"))
      return fail(err_.empty() ? "online_softmax expects 4 operands" : err_);
    markWritable(ops[1]);

    uint32_t tg = resolveTgThreads(op, funcOp_, 256u);
    uint32_t nsg = tg / 32u;
    VecMode mode = pickVecMode(ops, {0, 1}, konstMult(ops[3], 4));

    BuiltinUsage bi;
    bi.gid = bi.tid = bi.lane = bi.sgid = true;
    emitKernelSignature(b_, funcOp_.getName().str(), slots_, bi);

    const char *vt = vecType(mode);
    std::string tgs = std::to_string(tg), step2 = std::to_string(2u * tg);
    std::string hdExpr = peelHeadExpr(mode, "tenon_base", "tenon_L");
    b_.raw("  threadgroup float tenon_sm[" + std::to_string(nsg) + "];\n"
           "  threadgroup float tenon_sd[" + std::to_string(nsg) + "];\n"
           "  const uint tenon_L = uint(" + ops[3].expr + ");\n"
           "  if (tenon_gid.x >= uint(" + ops[2].expr + ")) return;\n"
           "  const long tenon_base = long(tenon_gid.x) * long(tenon_L);\n"
           "  constexpr float tenon_l2e = 1.4426950408889634f;\n"
           "  const uint tenon_hd = " + hdExpr + ";\n"
           "  const uint tenon_nv = (tenon_L - tenon_hd) >> 2;\n"
           "  const uint tenon_rem = tenon_L - (tenon_nv << 2);\n"
           "  device const " + std::string(vt) + "* tenon_xv = (device const " + vt + "*)(" + ops[0].expr + " + tenon_base + tenon_hd);\n"
           "  float tenon_m = -3.402823466e+38f, tenon_d = 0.0f;\n"
           "  uint tenon_i = tenon_tid;\n"
           "  for (; tenon_i + " + tgs + "u < tenon_nv; tenon_i += " + step2 + "u) {\n"
           "    const float4 v0 = float4(tenon_xv[tenon_i]), v1 = float4(tenon_xv[tenon_i + " + tgs + "u]);\n"
           "    const float4 mx = max(v0, v1);\n"
           "    const float mn = max(tenon_m, max(max(mx.x, mx.y), max(mx.z, mx.w)));\n"
           "    const float ml2 = -mn * tenon_l2e;\n"
           "    const float4 es = exp2(fma(v0, tenon_l2e, ml2)) + exp2(fma(v1, tenon_l2e, ml2));\n"
           "    tenon_d = fma(tenon_d, exp2((tenon_m - mn) * tenon_l2e), (es.x + es.y) + (es.z + es.w));\n"
           "    tenon_m = mn;\n"
           "  }\n"
           "  for (; tenon_i < tenon_nv; tenon_i += " + tgs + "u) {\n"
           "    const float4 v0 = float4(tenon_xv[tenon_i]);\n"
           "    const float mn = max(tenon_m, max(max(v0.x, v0.y), max(v0.z, v0.w)));\n"
           "    const float4 e0 = exp2(fma(v0, tenon_l2e, -mn * tenon_l2e));\n"
           "    tenon_d = fma(tenon_d, exp2((tenon_m - mn) * tenon_l2e), (e0.x + e0.y) + (e0.z + e0.w));\n"
           "    tenon_m = mn;\n"
           "  }\n"
           "  for (uint tenon_r = tenon_tid; tenon_r < tenon_rem; tenon_r += " + tgs + "u) {\n"
           "    const uint j = tenon_r < tenon_hd ? tenon_r : tenon_r + (tenon_nv << 2);\n"
           "    const float s = " + ops[0].expr + "[tenon_base + long(j)];\n"
           "    const float mn = max(tenon_m, s);\n"
           "    tenon_d = fma(tenon_d, exp2((tenon_m - mn) * tenon_l2e), exp2((s - mn) * tenon_l2e));\n"
           "    tenon_m = mn;\n"
           "  }\n"
           "  for (ushort tenon_o = 16; tenon_o > 0; tenon_o >>= 1) {\n"
           "    const float tenon_om = simd_shuffle_xor(tenon_m, tenon_o);\n"
           "    const float tenon_od = simd_shuffle_xor(tenon_d, tenon_o);\n"
           "    const float tenon_mn = max(tenon_m, tenon_om);\n"
           "    tenon_d = tenon_d * exp(tenon_m - tenon_mn) + tenon_od * exp(tenon_om - tenon_mn);\n"
           "    tenon_m = tenon_mn;\n"
           "  }\n"
           "  if (tenon_lane == 0u) { tenon_sm[tenon_sgid] = tenon_m; tenon_sd[tenon_sgid] = tenon_d; }\n"
           "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
           "  float tenon_rm = tenon_sm[0];\n"
           "  for (uint tenon_g = 1u; tenon_g < " + std::to_string(nsg) + "u; ++tenon_g) tenon_rm = max(tenon_rm, tenon_sm[tenon_g]);\n"
           "  float tenon_rd = 0.0f;\n"
           "  for (uint tenon_g = 0u; tenon_g < " + std::to_string(nsg) + "u; ++tenon_g) tenon_rd += tenon_sd[tenon_g] * exp(tenon_sm[tenon_g] - tenon_rm);\n"
           "  const float tenon_inv = 1.0f / tenon_rd;\n"
           "  const float tenon_lse = tenon_rm + log(tenon_rd);\n"
           "  const float tenon_nml2 = -tenon_rm * tenon_l2e;\n"
           "  device " + std::string(vt) + "* tenon_ov = (device " + vt + "*)(" + ops[1].expr + " + tenon_base + tenon_hd);\n"
           "  int tenon_ri = int(tenon_nv) - 1 - int(tenon_tid);\n"
           "  for (; tenon_ri >= " + tgs + "; tenon_ri -= " + step2 + ") {\n"
           "    const float4 v0 = float4(tenon_xv[tenon_ri]), v1 = float4(tenon_xv[tenon_ri - " + tgs + "]);\n" +
           (op.getLogSoftmax()
                ? "    tenon_ov[tenon_ri] = " + std::string(vt) + "(v0 - tenon_lse);\n"
                  "    tenon_ov[tenon_ri - " + tgs + "] = " + std::string(vt) + "(v1 - tenon_lse);\n"
                : "    tenon_ov[tenon_ri] = " + std::string(vt) + "(exp2(fma(v0, tenon_l2e, tenon_nml2)) * tenon_inv);\n"
                  "    tenon_ov[tenon_ri - " + tgs + "] = " + std::string(vt) + "(exp2(fma(v1, tenon_l2e, tenon_nml2)) * tenon_inv);\n") +
           "  }\n"
           "  for (; tenon_ri >= 0; tenon_ri -= " + tgs + ") {\n"
           "    const float4 v0 = float4(tenon_xv[tenon_ri]);\n" +
           (op.getLogSoftmax()
                ? "    tenon_ov[tenon_ri] = " + std::string(vt) + "(v0 - tenon_lse);\n"
                : "    tenon_ov[tenon_ri] = " + std::string(vt) + "(exp2(fma(v0, tenon_l2e, tenon_nml2)) * tenon_inv);\n") +
           "  }\n"
           "  for (uint tenon_r = tenon_tid; tenon_r < tenon_rem; tenon_r += " + tgs + "u) {\n"
           "    const uint j = tenon_r < tenon_hd ? tenon_r : tenon_r + (tenon_nv << 2);\n"
           "    const float s = " + ops[0].expr + "[tenon_base + long(j)];\n"
           "    " + ops[1].expr + "[tenon_base + long(j)] = " +
           (op.getLogSoftmax() ? "s - tenon_lse" : "exp2(fma(s, tenon_l2e, tenon_nml2)) * tenon_inv") + ";\n"
           "  }\n}\n");
    return finishResult(tg, 1u, 4u);
  }

  // ==========================================================================
  // 2. Welford / RMS / Frobenius / Row Norms
  // ==========================================================================
  TranslateResult emitWelfordNorm(WelfordNormOp op) {
    std::vector<ResolvedOp> ops;
    if (!resolveAll(op, ops))
      return fail(err_);
    if (ops.size() < 2 || !checkF32Ptrs(ops, {0, 1}, "welford_norm"))
      return fail(err_.empty() ? "welford_norm needs x_ptr and out_ptr" : err_);
    markWritable(ops[1]);

    StringRef kind = op.getKind();
    std::string epsLit = formatFloatLiteral(op.getEps().convertToDouble(), false);
    int64_t stage = op.getStage();

    if (kind == "rms_norm") {
      if (ops.size() != 5)
        return fail("rms_norm expects 5 operands (x, out, N, C, HW)");
      bool hwMult64 = konstMult(ops[4], 64);
      bool alignedPtrs = allAligned16(ops, {0, 1});
      bool staticAligned = alignedPtrs && konstMult(ops[4], 4);
      bool runtimeAligned = alignedPtrs && !staticAligned;

      BuiltinUsage bi;
      bi.gid = bi.lane = true;
      emitKernelSignature(b_, funcOp_.getName().str(), slots_, bi);

      b_.raw("  const uint tenon_C = uint(" + ops[3].expr + ");\n"
             "  const uint tenon_HW = uint(" + ops[4].expr + ");\n"
             "  const uint tenon_s0 = tenon_gid.x * 64u;\n"
             "  const long tenon_nb = long(tenon_gid.y) * long(tenon_C) * long(tenon_HW) + long(tenon_s0);\n");
      auto makeFastBody = [&](const char *vt, const char *ind) -> std::string {
        std::string vts(vt), s(ind);
        return s + "const uint tenon_vec = tenon_lane & 15u;\n" +
               s + "const uint tenon_cc = tenon_lane >> 4;\n" +
               s + "float4 tenon_acc = float4(0.0f);\n" +
               s + "for (uint tenon_c = tenon_cc; tenon_c < tenon_C; tenon_c += 2u) {\n" +
               s + "  const float4 tenon_v = float4(((device const " + vts + "*)(" + ops[0].expr + " + tenon_nb + long(tenon_c) * long(tenon_HW)))[tenon_vec]);\n" +
               s + "  tenon_acc = fma(tenon_v, tenon_v, tenon_acc);\n" +
               s + "}\n" +
               s + "tenon_acc += float4(simd_shuffle_xor(tenon_acc.x, 16), simd_shuffle_xor(tenon_acc.y, 16), simd_shuffle_xor(tenon_acc.z, 16), simd_shuffle_xor(tenon_acc.w, 16));\n" +
               s + "const float4 tenon_sc = 1.0f / sqrt(tenon_acc / float(tenon_C) + " + epsLit + ");\n" +
               s + "const int tenon_cs = (tenon_cc < tenon_C) ? int(tenon_cc + (((tenon_C - 1u - tenon_cc) >> 1) << 1)) : -1;\n" +
               s + "for (int tenon_c = tenon_cs; tenon_c >= 0; tenon_c -= 2) {\n" +
               s + "  const long tenon_cb = tenon_nb + long(tenon_c) * long(tenon_HW);\n" +
               s + "  const float4 tenon_v = float4(((device const " + vts + "*)(" + ops[0].expr + " + tenon_cb))[tenon_vec]);\n" +
               s + "  ((device " + vts + "*)(" + ops[1].expr + " + tenon_cb))[tenon_vec] = " + vts + "(tenon_v * tenon_sc);\n" +
               s + "}\n";
      };
      std::string fastBody = runtimeAligned
          ? ("    if ((tenon_HW & 3u) == 0u) {\n" + makeFastBody("float4", "      ") +
             "    } else {\n" + makeFastBody("packed_float4", "      ") + "    }\n")
          : makeFastBody(staticAligned ? "float4" : "packed_float4", "    ");
      if (hwMult64) {
        b_.raw(fastBody);
      } else {
        b_.raw("  if (tenon_s0 + 64u <= tenon_HW) {\n" + fastBody +
               "  } else {\n"
               "    for (uint tenon_p = tenon_lane; tenon_p < 64u; tenon_p += 32u) {\n"
               "      if (tenon_s0 + tenon_p >= tenon_HW) continue;\n"
               "      float tenon_acc = 0.0f;\n"
               "      for (uint tenon_c = 0u; tenon_c < tenon_C; ++tenon_c) {\n"
               "        const float tenon_v = " + ops[0].expr + "[tenon_nb + long(tenon_c) * long(tenon_HW) + long(tenon_p)];\n"
               "        tenon_acc = fma(tenon_v, tenon_v, tenon_acc);\n"
               "      }\n"
               "      const float tenon_sc = 1.0f / sqrt(tenon_acc / float(tenon_C) + " + epsLit + ");\n"
               "      for (int tenon_c = int(tenon_C) - 1; tenon_c >= 0; --tenon_c) {\n"
               "        const long tenon_off = tenon_nb + long(tenon_c) * long(tenon_HW) + long(tenon_p);\n"
               "        " + ops[1].expr + "[tenon_off] = " + ops[0].expr + "[tenon_off] * tenon_sc;\n"
               "      }\n"
               "    }\n"
               "  }\n");
      }
      b_.raw("}\n");
      return finishResult(32u, 1u, 4u);
    }

    uint32_t tg = resolveTgThreads(op, funcOp_, 256u);
    uint32_t nsg = tg / 32u;
    std::string tgs = std::to_string(tg), nsgs = std::to_string(nsg);

    // 2b. Row norms: instance_norm, l1_norm, l2_norm
    if (kind == "instance_norm" || kind == "l1_norm" || kind == "l2_norm") {
      if (ops.size() != 4)
        return fail("row norm expects 4 operands");
      VecMode mode = pickVecMode(ops, {0, 1}, konstMult(ops[3], 4));
      BuiltinUsage bi;
      bi.gid = bi.tid = bi.lane = bi.sgid = true;
      if (kind == "instance_norm")
        b_.requireWelford();
      else
        b_.requireSumTg();
      emitKernelSignature(b_, funcOp_.getName().str(), slots_, bi);
      b_.raw("  const uint tenon_L = uint(" + ops[3].expr + ");\n"
             "  if (tenon_gid.x >= uint(" + ops[2].expr + ")) return;\n"
             "  const long tenon_base = long(tenon_gid.x) * long(tenon_L);\n");
      if (kind == "instance_norm") {
        emitWfAccum(nsg, "tenon_L > 0u ? " + ops[0].expr + "[tenon_base] : 0.0f");
        emitVecReduceLoop(mode, tg, ops[0].expr, "tenon_base", "tenon_L", kWfVec, kWfScalar);
        b_.raw("  const tenon_wf tenon_wfv = tenon_wf_tg(tenon_wf_shifted(tenon_wcnt, tenon_wsum, tenon_wss, tenon_wk), tenon_shw, tenon_lane, tenon_sgid, " + nsgs + "u);\n"
               "  const float tenon_inv = 1.0f / sqrt(tenon_wfv.m2 / tenon_wfv.n + " + epsLit + ");\n"
               "  const float tenon_sh = -tenon_wfv.mean * tenon_inv;\n");
        emitVecMapLoop(mode, tg, ops[0].expr, ops[1].expr, "tenon_base", "tenon_L",
                       "fma(tenon_v, tenon_inv, tenon_sh)", "fma(tenon_s, tenon_inv, tenon_sh)", true);
      } else {
        bool isL1 = (kind == "l1_norm");
        b_.raw("  threadgroup float tenon_sh[" + nsgs + "];\n  float tenon_acc = 0.0f;\n");
        emitVecReduceLoop(
            mode, tg, ops[0].expr, "tenon_base", "tenon_L",
            isL1 ? "tenon_acc += (abs(tenon_v.x) + abs(tenon_v.y)) + (abs(tenon_v.z) + abs(tenon_v.w));"
                 : "tenon_acc += dot(tenon_v, tenon_v);",
            isL1 ? "tenon_acc += abs(tenon_s);"
                 : "tenon_acc = fma(tenon_s, tenon_s, tenon_acc);");
        b_.raw("  const float tenon_tot = tenon_sum_tg(tenon_acc, tenon_sh, tenon_lane, tenon_sgid, " + nsgs + "u);\n"
               "  const float tenon_scale = " + std::string(isL1 ? "float(tenon_L) / tenon_tot;\n" : "1.0f / sqrt(tenon_tot);\n"));
        emitVecMapLoop(mode, tg, ops[0].expr, ops[1].expr, "tenon_base", "tenon_L",
                       "tenon_v * tenon_scale", "tenon_s * tenon_scale", true);
      }
      b_.raw("}\n");
      return finishResult(tg, 1u, 4u);
    }

    if (kind == "frobenius_norm") {
      b_.requireSumTg();
      BuiltinUsage bi;
      bi.gid = bi.npg = bi.tid = bi.lane = bi.sgid = true;
      std::string step2 = std::to_string(2L * static_cast<long>(tg));
      if (stage == 1) {
        if (ops.size() != 3)
          return fail("frobenius_norm stage 1 expects 3 operands");
        const char *vt = vecType(pickVecMode(ops, {0}, true));
        emitKernelSignature(b_, funcOp_.getName().str(), slots_, bi);
        emitChunkedVec4Reduce(
            tg, nsg, ops[2].expr, ops[1].expr,
            "  device const " + std::string(vt) + "* tenon_xv = (device const " + vt + "*)(" + ops[0].expr + ");\n",
            "const float4 v0 = float4(tenon_xv[tenon_i]), v1 = float4(tenon_xv[tenon_i + " + tgs + "L]);",
            "tenon_a0 = fma(v0, v0, tenon_a0);",
            "tenon_a1 = fma(v1, v1, tenon_a1);",
            "const float4 v0 = float4(tenon_xv[tenon_i]);",
            "const float s = " + ops[0].expr + "[tenon_tail + r];",
            "tenon_acc = fma(s, s, tenon_acc);");
        b_.raw("}\n");
        return finishResult(tg, 1u, 4u);
      }
      if (stage != 2 || ops.size() != 5 || !checkF32Ptrs(ops, {0, 1, 2}, "frobenius stage 2"))
        return fail("frobenius_norm stage 2 expects 5 operands");
      const char *vt = vecType(pickVecMode(ops, {0, 1}, true));
      const char *pvt = vecType(pickVecMode(ops, {2}, true));
      emitKernelSignature(b_, funcOp_.getName().str(), slots_, bi);
      emitPartialSumReduce(tg, nsg, pvt, ops[2].expr, ops[4].expr, "tenon_ptot");
      b_.raw("  const float tenon_inv = rsqrt(tenon_ptot);\n"
             "  const long tenon_total = long(" + ops[3].expr + ");\n"
             "  const long tenon_nv = tenon_total >> 2;\n"
             "  const long tenon_ck = (tenon_nv + long(tenon_npg.x) - 1L) / long(tenon_npg.x);\n"
             "  const long tenon_s0 = long(tenon_gid.x) * tenon_ck;\n"
             "  const long tenon_e0 = min(tenon_s0 + tenon_ck, tenon_nv);\n"
             "  device const " + std::string(vt) + "* tenon_xv = (device const " + vt + "*)(" + ops[0].expr + ");\n"
             "  device " + std::string(vt) + "* tenon_ov = (device " + vt + "*)(" + ops[1].expr + ");\n"
             "  long tenon_i = tenon_s0 + long(tenon_tid);\n"
             "  for (; tenon_i + " + tgs + "L < tenon_e0; tenon_i += " + step2 + "L) {\n"
             "    const float4 v0 = float4(tenon_xv[tenon_i]);\n"
             "    const float4 v1 = float4(tenon_xv[tenon_i + " + tgs + "L]);\n"
             "    tenon_ov[tenon_i] = " + vt + "(v0 * tenon_inv);\n"
             "    tenon_ov[tenon_i + " + tgs + "L] = " + vt + "(v1 * tenon_inv);\n"
             "  }\n"
             "  for (; tenon_i < tenon_e0; tenon_i += " + tgs + "L) tenon_ov[tenon_i] = " + vt + "(float4(tenon_xv[tenon_i]) * tenon_inv);\n"
             "  if (tenon_gid.x == 0u) {\n"
             "    const long tenon_tail = tenon_nv << 2;\n"
             "    for (long r = long(tenon_tid); r < tenon_total - tenon_tail; r += " + tgs + "L) " + ops[1].expr + "[tenon_tail + r] = " + ops[0].expr + "[tenon_tail + r] * tenon_inv;\n"
             "  }\n"
             "}\n");
      return finishResult(tg, 1u, 4u);
    }

    // 2d. BatchNorm, GroupNorm, LayerNorm (stage 1 & 2)
    b_.requireWelford();
    if (stage == 1) {
      BuiltinUsage bi;
      bi.gid = bi.tid = bi.lane = bi.sgid = true;
      emitKernelSignature(b_, funcOp_.getName().str(), slots_, bi);
      if (kind == "batch_norm") {
        if (ops.size() != 6)
          return fail("batch_norm stage 1 expects 6 operands");
        VecMode mode = pickVecMode(ops, {0}, konstMult(ops[4], 4));
        b_.raw("  const uint tenon_N = uint(" + ops[2].expr + "), tenon_C = uint(" + ops[3].expr + "), tenon_HW = uint(" + ops[4].expr + "), tenon_CH = uint(" + ops[5].expr + ");\n"
               "  const uint tenon_c = tenon_gid.y, tenon_n0 = (tenon_gid.x * tenon_N) / tenon_CH, tenon_n1 = ((tenon_gid.x + 1u) * tenon_N) / tenon_CH;\n");
        emitWfAccum(nsg, "(tenon_N > 0u && tenon_HW > 0u) ? " + ops[0].expr + "[long(tenon_c) * long(tenon_HW)] : 0.0f");
        b_.raw("  for (uint tenon_b = tenon_n0; tenon_b < tenon_n1; ++tenon_b) {\n"
               "    const long tenon_base = (long(tenon_b) * long(tenon_C) + long(tenon_c)) * long(tenon_HW);\n");
        emitVecReduceLoop(mode, tg, ops[0].expr, "tenon_base", "tenon_HW", kWfVec, kWfScalar);
        b_.raw("  }\n  const long tenon_slot = long(tenon_c) * long(tenon_CH) + long(tenon_gid.x);\n");
      } else {
        bool isGn = (kind == "group_norm");
        if (ops.size() != (isGn ? 6u : 5u))
          return fail("group/layer norm stage 1 operand count mismatch");
        if (isGn) {
          b_.raw("  const uint tenon_C = uint(" + ops[3].expr + ");\n"
                 "  const long tenon_S = long(tenon_C / " + std::to_string(op.getNumGroups()) + "u) * long(" + ops[4].expr + ");\n"
                 "  const uint tenon_CH = uint(" + ops[5].expr + ");\n");
        } else {
          b_.raw("  const long tenon_S = long(" + ops[3].expr + ");\n  const uint tenon_CH = uint(" + ops[4].expr + ");\n");
        }
        VecMode mode = pickVecMode(ops, {0}, isGn ? konstMult(ops[4], 4) : konstMult(ops[3], 4));
        b_.raw("  const long tenon_cl = ((tenon_S + long(tenon_CH) - 1L) / long(tenon_CH) + 3L) & ~3L;\n"
               "  const long tenon_t0 = min(long(tenon_gid.x) * tenon_cl, tenon_S);\n"
               "  const uint tenon_n = uint(min(tenon_cl, tenon_S - tenon_t0));\n"
               "  const long tenon_base = long(tenon_gid.y) * tenon_S + tenon_t0;\n");
        emitWfAccum(nsg, "tenon_S > 0L ? " + ops[0].expr + "[long(tenon_gid.y) * tenon_S] : 0.0f");
        emitVecReduceLoop(mode, tg, ops[0].expr, "tenon_base", "tenon_n", kWfVec, kWfScalar);
        b_.raw("  const long tenon_slot = long(tenon_gid.y) * long(tenon_CH) + long(tenon_gid.x);\n");
      }
      b_.raw("  const tenon_wf tenon_wfv = tenon_wf_tg(tenon_wf_shifted(tenon_wcnt, tenon_wsum, tenon_wss, tenon_wk), tenon_shw, tenon_lane, tenon_sgid, " + nsgs + "u);\n"
             "  if (tenon_tid == 0u) {\n"
             "    device float* tenon_q = " + ops[1].expr + " + 3L * tenon_slot;\n"
             "    tenon_q[0] = tenon_wfv.n; tenon_q[1] = tenon_wfv.mean; tenon_q[2] = tenon_wfv.m2;\n"
             "  }\n}\n");
      return finishResult(tg, 1u, 4u);
    }

    if (stage != 2)
      return fail("batch/group/layer norm requires stage 1 or 2");
    bool hasW = op.getHasWeight(), hasB = op.getHasBias();
    size_t nw = hasW ? 1u : 0u, nb = hasB ? 1u : 0u, ip = 2u + nw + nb;
    bool isLn = (kind == "layer_norm");
    if (ops.size() != ip + 1u + (isLn ? 3u : 4u))
      return fail("norm stage 2 operand count mismatch");

    std::string x = ops[0].expr, o = ops[1].expr, part = ops[ip].expr;
    std::string w = hasW ? ops[2].expr : "", b = hasB ? ops[2 + nw].expr : "";
    BuiltinUsage bi;
    bi.gid = bi.npg = bi.tid = bi.lane = true;
    emitKernelSignature(b_, funcOp_.getName().str(), slots_, bi);

    if (isLn) {
      bool aligned = ops[0].aligned16 && ops[1].aligned16 &&
                     (!hasW || ops[2].aligned16) && (!hasB || ops[2 + nw].aligned16);
      VecMode mode = (aligned && konstMult(ops[ip + 2], 4)) ? VecMode::Aligned : VecMode::Packed;
      b_.raw("  const uint tenon_L = uint(" + ops[ip + 2].expr + "), tenon_CH = uint(" + ops[ip + 3].expr + ");\n"
             "  const tenon_wf tenon_wfv = tenon_wf_partials(" + part + ", tenon_gid.y * tenon_CH, tenon_CH, tenon_lane);\n"
             "  const float tenon_inv = 1.0f / sqrt(tenon_wfv.m2 / tenon_wfv.n + " + epsLit + ");\n"
             "  const float tenon_sh = -tenon_wfv.mean * tenon_inv;\n"
             "  const uint tenon_tl = ((tenon_L + tenon_npg.x - 1u) / tenon_npg.x + 3u) & ~3u;\n"
             "  const uint tenon_t0 = min(tenon_gid.x * tenon_tl, tenon_L);\n"
             "  const long tenon_base = long(tenon_gid.y) * long(tenon_L) + long(tenon_t0);\n");
      std::vector<AuxPtr> aux;
      std::string ve = "fma(tenon_v, tenon_inv, tenon_sh)", se = "fma(tenon_s, tenon_inv, tenon_sh)";
      if (hasW) aux.push_back({"w", w, "long(tenon_t0)"});
      if (hasB) aux.push_back({"b", b, "long(tenon_t0)"});
      if (hasW && hasB) {
        ve = "fma(" + ve + ", tenon_w, tenon_b)";
        se = "fma(" + se + ", tenon_ws, tenon_bs)";
      } else if (hasW) {
        ve = "(" + ve + ") * tenon_w";
        se = "(" + se + ") * tenon_ws";
      } else if (hasB) {
        ve = "(" + ve + ") + tenon_b";
        se = "(" + se + ") + tenon_bs";
      }
      emitVecMapLoop(mode, tg, x, o, "tenon_base", "min(tenon_tl, tenon_L - tenon_t0)", ve, se, true, aux);
    } else {
      VecMode mode = pickVecMode(ops, {0, 1}, konstMult(ops[ip + 3], 4));
      std::string firstExpr = (kind == "batch_norm")
                                  ? "tenon_c * tenon_CH"
                                  : ("((tenon_row / tenon_C) * " + std::to_string(op.getNumGroups()) +
                                     "u + tenon_c / (tenon_C / " + std::to_string(op.getNumGroups()) + "u)) * tenon_CH");
      b_.raw("  const uint tenon_C = uint(" + ops[ip + 2].expr + "), tenon_L = uint(" + ops[ip + 3].expr + "), tenon_CH = uint(" + ops[ip + 4].expr + ");\n"
             "  const uint tenon_row = tenon_gid.y, tenon_c = tenon_row % tenon_C;\n"
             "  const tenon_wf tenon_wfv = tenon_wf_partials(" + part + ", " + firstExpr + ", tenon_CH, tenon_lane);\n"
             "  const float tenon_inv = 1.0f / sqrt(tenon_wfv.m2 / tenon_wfv.n + " + epsLit + ");\n"
             "  const float tenon_scale = tenon_inv" + (hasW ? (" * " + w + "[tenon_c]") : std::string()) + ";\n"
             "  const float tenon_shift = " + (hasB ? (b + "[tenon_c]") : std::string("0.0f")) + " - tenon_wfv.mean * tenon_scale;\n"
             "  const uint tenon_tl = ((tenon_L + tenon_npg.x - 1u) / tenon_npg.x + 3u) & ~3u;\n"
             "  const uint tenon_t0 = min(tenon_gid.x * tenon_tl, tenon_L);\n"
             "  const long tenon_base = long(tenon_row) * long(tenon_L) + long(tenon_t0);\n");
      emitVecMapLoop(mode, tg, x, o, "tenon_base", "min(tenon_tl, tenon_L - tenon_t0)",
                     "fma(tenon_v, tenon_scale, tenon_shift)", "fma(tenon_s, tenon_scale, tenon_shift)", true);
    }
    b_.raw("}\n");
    return finishResult(tg, 1u, 4u);
  }

  // ==========================================================================
  // 3. Row Scan (8-rows/TG 0-barrier default & 1-row/TG cooperative 16KB steps)
  // ==========================================================================
  TranslateResult emitRowScan(RowScanOp op) {
    std::vector<ResolvedOp> ops;
    if (!resolveAll(op, ops))
      return fail(err_);
    bool hasMask = op.getHasMask();
    if (ops.size() != (hasMask ? 5u : 4u) || !checkF32Ptrs(ops, {0, 1}, "row_scan"))
      return fail(err_.empty() ? "row_scan operand mismatch" : err_);
    markWritable(ops[1]);

    std::string mScalar = "uchar", mVec = "uchar4";
    std::string maskInit = "(device const uchar*)nullptr";
    bool maskAligned = true;
    if (hasMask) {
      if (!ops[4].isPtr)
        return fail("row_scan mask operand must be a device pointer");
      switch (ops[4].dtype) {
      case ScalarDType::Bool:
        mScalar = "uchar";
        mVec = "uchar4";
        maskInit = "reinterpret_cast<device const uchar*>(" + ops[4].expr + ") + tenon_base";
        maskAligned = (ops[4].alignBytes >= 4);
        break;
      case ScalarDType::I32:
        mScalar = "int";
        mVec = "int4";
        maskInit = ops[4].expr + " + tenon_base";
        maskAligned = ops[4].aligned16;
        break;
      case ScalarDType::U32:
        mScalar = "uint";
        mVec = "uint4";
        maskInit = ops[4].expr + " + tenon_base";
        maskAligned = ops[4].aligned16;
        break;
      default:
        return fail("row_scan mask pointer must have bool, i32, or u32 element type");
      }
    }

    bool isSum = (op.getOp() == "add" || op.getOp() == "sum" || op.getOp() == "cumsum");
    bool useCoop = false;
    if (auto ts = funcOp_->getAttrOfType<DictionaryAttr>("tenon.tile_spec")) {
      int64_t bm = 0, bn = 0, nsg = 0;
      if (auto a = ts.getAs<IntegerAttr>("bm")) bm = a.getInt();
      if (auto a = ts.getAs<IntegerAttr>("bn")) bn = a.getInt();
      if (auto a = ts.getAs<IntegerAttr>("num_simdgroups")) nsg = a.getInt();
      useCoop = (bm == 1 || (bn >= 4096 && nsg == 8));
    }
    bool ptrsAligned = ops[0].aligned16 && ops[1].aligned16 && maskAligned;

    static constexpr const char *kSumScan =
        "const float tenon_sg_exc = simd_prefix_exclusive_sum(tenon_s3);\n"
        "  const float tenon_sg_tot = simd_broadcast(tenon_sg_exc + tenon_s3, 31);";
    static constexpr const char *kProdScan =
        "float tenon_pp = tenon_s3;\n"
        "  #pragma unroll\n"
        "  for (ushort tenon_d = 1; tenon_d < 32; tenon_d <<= 1) {\n"
        "    const float tenon_up = simd_shuffle_up(tenon_pp, tenon_d);\n"
        "    if (tenon_lane >= tenon_d) tenon_pp *= tenon_up;\n"
        "  }\n"
        "  const float tenon_prev = simd_shuffle_up(tenon_pp, 1);\n"
        "  const float tenon_sg_exc = (tenon_lane == 0u) ? 1.0f : tenon_prev;\n"
        "  const float tenon_sg_tot = simd_broadcast(tenon_pp, 31);";

    std::string helpers =
        "#define TENON_ID " + std::string(isSum ? "0.0f" : "1.0f") + "\n"
        "#define TENON_OP(a, b) ((a) " + std::string(isSum ? "+" : "*") + " (b))\n"
        "#define TENON_REV " + std::string(op.getReverse() ? "1" : "0") + "\n"
        "#define TENON_EXCL " + std::string(op.getExclusive() ? "1" : "0") + "\n"
        "#define TENON_MASK " + std::string(hasMask ? "1" : "0") + "\n" R"MSL(
inline float4 tenon_scan_load4_fast(device const float* src, device const $MSCALAR* msk, long n, long l0) {
  const long p = TENON_REV ? n - 4 - l0 : l0;
  float4 v = *(device const float4*)(src + p);
#if TENON_MASK
  v *= float4(*(device const $MVEC*)(msk + p));
#endif
  if (TENON_REV) v = v.wzyx;
  return v;
}
inline void tenon_scan_store4_fast(device float* dst, long n, long l0, float4 o) {
  if (TENON_REV) o = o.wzyx;
  *(device float4*)(dst + (TENON_REV ? n - 4 - l0 : l0)) = o;
}
inline float4 tenon_scan_load4(device const float* src, device const $MSCALAR* msk, long n, long l0, bool vec4) {
  float4 v = float4(TENON_ID);
  if (vec4) {
    if (l0 < n) v = tenon_scan_load4_fast(src, msk, n, l0);
  } else {
    for (int k = 0; k < 4; ++k) {
      const long l = l0 + k;
      if (l < n) {
        const long p = TENON_REV ? n - 1 - l : l;
        float e = src[p];
#if TENON_MASK
        e *= float(msk[p]);
#endif
        v[k] = e;
      }
    }
  }
  return v;
}
inline void tenon_scan_store4(device float* dst, long n, long l0, bool vec4, float4 o) {
  if (vec4) { if (l0 < n) tenon_scan_store4_fast(dst, n, l0, o); }
  else { for (int k = 0; k < 4; ++k) { const long l = l0 + k; if (l < n) dst[TENON_REV ? n - 1 - l : l] = o[k]; } }
}
inline float4 tenon_scan_step4(float4 v, thread float& carry, uint tenon_lane) {
  const float s0 = v.x, s1 = TENON_OP(s0, v.y), s2 = TENON_OP(s1, v.z), tenon_s3 = TENON_OP(s2, v.w);
  $SIMD_SCAN
  const float pre = TENON_OP(carry, tenon_sg_exc);
  carry = TENON_OP(carry, tenon_sg_tot);
#if TENON_EXCL
  return float4(pre, TENON_OP(pre, s0), TENON_OP(pre, s1), TENON_OP(pre, s2));
#else
  return float4(TENON_OP(pre, s0), TENON_OP(pre, s1), TENON_OP(pre, s2), TENON_OP(pre, tenon_s3));
#endif
}
)MSL";
    replaceAll(helpers, "$SIMD_SCAN", isSum ? kSumScan : kProdScan);
    replaceAll(helpers, "$MSCALAR", mScalar);
    replaceAll(helpers, "$MVEC", mVec);
    b_.raw(helpers);

    BuiltinUsage bi;
    bi.gid = bi.lane = bi.sgid = true;
    emitKernelSignature(b_, funcOp_.getName().str(), slots_, bi);

    static constexpr const char *kDefaultBody = R"MSL(
  const long tenon_row = long(tenon_gid.x) * 8L + long(tenon_sgid);
  if (tenon_row >= long($ROWS)) return;
  const long tenon_n = long($LEN);
  if (tenon_n <= 0L) return;
  const long tenon_base = tenon_row * tenon_n;
  device const float* tenon_src = $X + tenon_base;
  device float* tenon_dst = $OUT + tenon_base;
  device const $MSCALAR* tenon_msk = $MASK;
  const bool tenon_vec4 = $ALIGNED && ((tenon_n & 3L) == 0L);
  const long tenon_loff = long(tenon_lane) * 4L;
  float tenon_carry = TENON_ID;
  long tenon_rem0 = 0L;
  if (tenon_vec4) {
    const long tenon_fg = tenon_n / 512L;
    if (tenon_fg > 0L) {
      float4 tenon_cur[4];
      #pragma unroll
      for (int j = 0; j < 4; ++j) tenon_cur[j] = tenon_scan_load4_fast(tenon_src, tenon_msk, tenon_n, long(j * 128) + tenon_loff);
      for (long g = 0L; g < tenon_fg; ++g) {
        const long g0 = g * 512L + tenon_loff;
        float4 tenon_nxt[4];
        if (g + 1L < tenon_fg) {
          #pragma unroll
          for (int j = 0; j < 4; ++j) tenon_nxt[j] = tenon_scan_load4_fast(tenon_src, tenon_msk, tenon_n, g0 + 512L + long(j * 128));
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          tenon_scan_store4_fast(tenon_dst, tenon_n, g0 + long(j * 128),
                                 tenon_scan_step4(tenon_cur[j], tenon_carry, tenon_lane));
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) tenon_cur[j] = tenon_nxt[j];
      }
    }
    tenon_rem0 = tenon_fg * 512L;
  }
  for (long blk = tenon_rem0; blk < tenon_n; blk += 128L) {
    const long l0 = blk + tenon_loff;
    const float4 v = tenon_scan_load4(tenon_src, tenon_msk, tenon_n, l0, tenon_vec4);
    tenon_scan_store4(tenon_dst, tenon_n, l0, tenon_vec4,
                      tenon_scan_step4(v, tenon_carry, tenon_lane));
  }
}
)MSL";

    static constexpr const char *kCoopBody = R"MSL(
  threadgroup float tenon_sh[2][8];
  const long tenon_row = long(tenon_gid.x);
  if (tenon_row >= long($ROWS)) return;
  const long tenon_n = long($LEN);
  if (tenon_n <= 0L) return;
  const long tenon_base = tenon_row * tenon_n;
  device const float* tenon_src = $X + tenon_base;
  device float* tenon_dst = $OUT + tenon_base;
  device const $MSCALAR* tenon_msk = $MASK;
  const bool tenon_vec4 = $ALIGNED && ((tenon_n & 3L) == 0L);
  const long tenon_loff = long(tenon_lane) * 4L;
  float tenon_carry = TENON_ID;
  long tenon_rem0 = 0L;
  if (tenon_vec4) {
    const long tenon_steps = tenon_n / 4096L;
    const long tenon_sgb = long(tenon_sgid) * 512L + tenon_loff;
    uint tenon_buf = 0u;
    for (long st = 0L; st < tenon_steps; ++st) {
      const long b0 = st * 4096L + tenon_sgb;
      float4 cur[4];
      #pragma unroll
      for (int j = 0; j < 4; ++j) cur[j] = tenon_scan_load4_fast(tenon_src, tenon_msk, tenon_n, b0 + long(j * 128));
      float a0[4], a1[4], a2[4], a3[4], e[4], t[4];
      float sgloc = TENON_ID;
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        a0[j] = cur[j].x; a1[j] = TENON_OP(a0[j], cur[j].y); a2[j] = TENON_OP(a1[j], cur[j].z);
        const float tenon_s3 = TENON_OP(a2[j], cur[j].w); a3[j] = tenon_s3;
        $SIMD_SCAN
        e[j] = tenon_sg_exc; t[j] = tenon_sg_tot; sgloc = TENON_OP(sgloc, tenon_sg_tot);
      }
      if (tenon_lane == 0u) tenon_sh[tenon_buf][tenon_sgid] = sgloc;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      float sgpre = TENON_ID, tgtot = TENON_ID;
      #pragma unroll
      for (ushort k = 0; k < 8; ++k) {
        const float xv = tenon_sh[tenon_buf][k];
        if (k < tenon_sgid) sgpre = TENON_OP(sgpre, xv);
        tgtot = TENON_OP(tgtot, xv);
      }
      float run = TENON_OP(tenon_carry, sgpre);
      tenon_carry = TENON_OP(tenon_carry, tgtot);
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float pre = TENON_OP(run, e[j]);
        run = TENON_OP(run, t[j]);
#if TENON_EXCL
        const float4 o = float4(pre, TENON_OP(pre, a0[j]), TENON_OP(pre, a1[j]), TENON_OP(pre, a2[j]));
#else
        const float4 o = float4(TENON_OP(pre, a0[j]), TENON_OP(pre, a1[j]), TENON_OP(pre, a2[j]), TENON_OP(pre, a3[j]));
#endif
        tenon_scan_store4_fast(tenon_dst, tenon_n, b0 + long(j * 128), o);
      }
      tenon_buf ^= 1u;
    }
    tenon_rem0 = tenon_steps * 4096L;
  }
  if (tenon_sgid == 0u && tenon_rem0 < tenon_n) {
    for (long blk = tenon_rem0; blk < tenon_n; blk += 128L) {
      const long l0 = blk + tenon_loff;
      const float4 v = tenon_scan_load4(tenon_src, tenon_msk, tenon_n, l0, tenon_vec4);
      tenon_scan_store4(tenon_dst, tenon_n, l0, tenon_vec4,
                        tenon_scan_step4(v, tenon_carry, tenon_lane));
    }
  }
}
)MSL";

    std::string body = useCoop ? kCoopBody : kDefaultBody;
    replaceAll(body, "$SIMD_SCAN", isSum ? kSumScan : kProdScan);
    replaceAll(body, "$MSCALAR", mScalar);
    replaceAll(body, "$ALIGNED", ptrsAligned ? "true" : "false");
    replaceAll(body, "$ROWS", ops[2].expr);
    replaceAll(body, "$LEN", ops[3].expr);
    replaceAll(body, "$OUT", ops[1].expr);
    replaceAll(body, "$MASK", maskInit);
    replaceAll(body, "$X", ops[0].expr);
    b_.raw(body);
    return finishResult(256u, 1u, 4u);
  }

  // ==========================================================================
  // 4. Pooling 1D / 2D / 3D (Max & Avg + 2D Max Register Sliding Window)
  // ==========================================================================
  TranslateResult emitPool(PoolOp op) {
    std::vector<ResolvedOp> ops;
    if (!resolveAll(op, ops))
      return fail(err_);
    int64_t nd = op.getNdim();
    if (ops.size() != static_cast<size_t>(4 + 2 * nd) || !ops[0].isPtr ||
        !ops[1].isPtr || ops[0].dtype != ops[1].dtype ||
        (ops[0].dtype != ScalarDType::F32 && ops[0].dtype != ScalarDType::F16))
      return fail("pool expects matching f32/f16 pointers and 4+2*ndim operands");
    markWritable(ops[1]);

    bool isMax = (op.getKind() == "max"), isF16 = (ops[0].dtype == ScalarDType::F16);
    std::string elem = scalarDTypeToMsl(ops[0].dtype), padVal = isMax ? "-INFINITY" : "0.0f";

    struct Dim { std::string in = "1L", out = "1L"; int64_t k = 1, s = 1, p = 0, d = 1; bool trivial = true; };
    std::array<Dim, 3> dims;
    auto ks = op.getKernelSize(), ss = op.getStride(), ps = op.getPadding(), ds = op.getDilation();
    for (int64_t i = 0; i < nd; ++i) {
      Dim &dm = dims[3 - nd + i];
      dm.in = "long(" + ops[4 + i].expr + ")";
      dm.out = "long(" + ops[4 + nd + i].expr + ")";
      dm.k = ks[i]; dm.s = ss[i]; dm.p = ps[i]; dm.d = isMax ? ds[i] : 1; dm.trivial = false;
    }
    const Dim &D = dims[0], &H = dims[1], &W = dims[2];

    int64_t defBw = (nd == 1) ? ((W.s == 1) ? 1024 : 256) : 32;
    int64_t defBh = (nd == 1) ? 1 : ((nd == 3) ? 8 : 32);
    int64_t defVecW = 1, defRh = 0;
    if (nd == 2 && isMax && H.s == 1 && W.s == 1 && H.d == 1 && W.d == 1 && H.k <= 8 && W.k <= 8) {
      defBw = 128; defBh = 64; defVecW = 4; defRh = 16;
    } else if (nd == 2 && W.d == 1 && W.s >= W.k && (W.k == 2 || W.k == 4)) {
      defBw = 32; defBh = 8; defVecW = 4;
    }

    uint32_t bw = static_cast<uint32_t>(lookupConstexprInt(funcOp_, "BLOCK_W").value_or(defBw));
    uint32_t bh = (nd == 1) ? 1u : static_cast<uint32_t>(lookupConstexprInt(funcOp_, "BLOCK_H").value_or(defBh));
    int64_t vecW = lookupConstexprInt(funcOp_, "VEC_W").value_or(defVecW);
    int64_t rhHint = lookupConstexprInt(funcOp_, "ROWS_PER_THREAD").value_or(defRh);

    bool regSw = false, vecDirect = false, useSram = false;
    uint32_t tx = 1, ty = 1, rh = 1;
    int64_t smemW = 0, smemH = 0;
    if (nd == 2 && isMax && (vecW == 4 || bw >= 128) && H.s == 1 && W.s == 1 &&
        H.d == 1 && W.d == 1 && H.k <= 8 && W.k <= 8 && bw >= 4 && bw <= 128 && (bw % 4 == 0)) {
      tx = bw / 4;
      rh = rhHint > 0 ? static_cast<uint32_t>(rhHint) : (bh >= 64 ? 16u : (bh >= 32 ? 8u : (bh >= 8 ? 4u : 1u)));
      rh = std::clamp<uint32_t>(rh, 1u, bh);
      while (bh % rh != 0u) --rh;
      ty = bh / rh;
      regSw = (tx * ty <= 1024u);
    }
    if (!regSw && nd == 2 && W.d == 1 && W.s >= W.k && (W.k == 2 || W.k == 4) && (vecW == 4 || bw >= 64)) {
      tx = fitDivisor(32u, bw); ty = fitDivisor(8u, bh); vecDirect = true;
    }
    if (!regSw && !vecDirect) {
      tx = fitDivisor(nd == 1 ? 256u : 16u, bw);
      ty = (nd == 1) ? 1u : fitDivisor(16u, bh);
      smemW = (static_cast<int64_t>(bw) - 1) * W.s + W.d * (W.k - 1) + 1;
      smemH = (static_cast<int64_t>(bh) - 1) * H.s + H.d * (H.k - 1) + 1;
      useSram = ((nd == 1 && W.s == 1) || (nd == 2 && H.s == 1 && W.s == 1)) &&
                D.k == 1 && (smemW * smemH * 4 <= 16384);
    }

    auto loadV4 = [&](const std::string &ptr) {
      return isF16 ? ("float4(half4(*(device const packed_half4*)(" + ptr + ")))")
                   : ("float4(*(device const packed_float4*)(" + ptr + "))");
    };
    auto loadV2 = [&](const std::string &ptr) {
      return isF16 ? ("float2(half2(*(device const packed_half2*)(" + ptr + ")))")
                   : ("float2(*(device const packed_float2*)(" + ptr + "))");
    };
    auto storeV4 = [&](const std::string &val) {
      return isF16 ? ("packed_half4(half4(" + val + "))") : ("packed_float4(" + val + ")");
    };
    std::string p4Ty = isF16 ? "packed_half4" : "packed_float4";

    if (regSw)
      b_.raw("static inline float4 tenon_max4(float4 a, float4 b) { return select(b, a, (a > b) || isnan(a)); }\n\n");
    else if (vecDirect && isMax)
      b_.raw("static inline float tenon_max1(float a, float b) { return (a > b || isnan(a)) ? a : b; }\n\n");

    BuiltinUsage bi;
    bi.gid = bi.tid3 = true;
    emitKernelSignature(b_, funcOp_.getName().str(), slots_, bi);

    b_.raw("  constexpr int tenon_TX = " + std::to_string(tx) + ", tenon_TY = " + std::to_string(ty) +
           ", tenon_BW = " + std::to_string(bw) + ", tenon_BH = " + std::to_string(bh) + ";\n"
           "  const long tenon_Din = " + D.in + ", tenon_Hin = " + H.in + ", tenon_Win = " + W.in + ";\n"
           "  const long tenon_Dout = " + D.out + ", tenon_Hout = " + H.out + ", tenon_Wout = " + W.out + ";\n"
           "  const long tenon_z = long(tenon_gid.z);\n" +
           std::string(D.trivial ? "  const long tenon_nc = tenon_z, tenon_od = 0L;\n"
                                 : "  const long tenon_nc = tenon_z / tenon_Dout, tenon_od = tenon_z - tenon_nc * tenon_Dout;\n") +
           "  if (tenon_nc >= long(" + ops[2].expr + ") * long(" + ops[3].expr + ")) return;\n"
           "  const long tenon_ow0 = long(tenon_gid.x) * tenon_BW, tenon_oh0 = long(tenon_gid.y) * tenon_BH;\n"
           "  const long tenon_ip = tenon_Hin * tenon_Win, tenon_op = tenon_Hout * tenon_Wout;\n"
           "  device const " + elem + "* tenon_xb = " + ops[0].expr + " + tenon_nc * (tenon_Din * tenon_ip);\n"
           "  device " + elem + "* tenon_ob = " + ops[1].expr + " + (tenon_nc * tenon_Dout + tenon_od) * tenon_op;\n");

    auto combineStmt = [&](const std::string &v) {
      return isMax ? ("{ const float tv = " + v + "; tenon_acc = (tv > tenon_acc || isnan(tv)) ? tv : tenon_acc; }\n")
                   : ("tenon_acc += " + v + ";\n");
    };
    auto emitStore = [&]() {
      std::string val = "tenon_acc";
      if (!isMax) {
        if (!op.getCeilMode() && op.getCountIncludePad()) {
          val = "tenon_acc / " + std::to_string(D.k * H.k * W.k) + ".0f";
        } else {
          const char *outs[3] = {"tenon_od", "tenon_oh", "tenon_ow"};
          const char *ins[3] = {"tenon_Din", "tenon_Hin", "tenon_Win"};
          b_.raw("      float tenon_div = 1.0f;\n");
          for (int i = 0; i < 3; ++i) {
            if (dims[i].trivial) continue;
            b_.raw("      { long st = " + std::string(outs[i]) + " * " + std::to_string(dims[i].s) + " - " + std::to_string(dims[i].p) +
                   ", en = min(st + " + std::to_string(dims[i].k) + ", " + ins[i] + " + " + std::to_string(dims[i].p) + ");\n" +
                   (!op.getCountIncludePad() ? ("        st = max(st, 0L); en = min(en, " + std::string(ins[i]) + ");\n") : "") +
                   "        tenon_div *= float(max(en - st, 1L)); }\n");
          }
          val = "tenon_acc / tenon_div";
        }
      }
      b_.raw("      tenon_ob[tenon_oh * tenon_Wout + tenon_ow] = " + elem + "(" + val + ");\n");
    };
    auto openOut = [&]() {
      b_.raw("  for (int tenon_vy = 0; tenon_vy < tenon_BH / tenon_TY; ++tenon_vy) {\n"
             "    const int tenon_ly = int(tenon_tid3.y) + tenon_vy * tenon_TY;\n"
             "    const long tenon_oh = tenon_oh0 + tenon_ly; if (tenon_oh >= tenon_Hout) break;\n"
             "    for (int tenon_vx = 0; tenon_vx < tenon_BW / tenon_TX; ++tenon_vx) {\n"
             "      const int tenon_lx = int(tenon_tid3.x) + tenon_vx * tenon_TX;\n"
             "      const long tenon_ow = tenon_ow0 + tenon_lx; if (tenon_ow >= tenon_Wout) break;\n"
             "      float tenon_acc = " + padVal + ";\n");
    };
    auto closeOut = [&]() { emitStore(); b_.raw("    }\n  }\n"); };

    if (regSw) {
      int64_t kh = H.k, kw = W.k, nw = 4 + kw - 1;
      auto emitHmaxFast = [&](const std::string &dst, const std::string &ptr) {
        std::string s = "    float4 " + dst + "; {\n";
        if (kw == 4) {
          s += "      const float4 v0 = " + loadV4(ptr) + ", v1 = " + loadV4(ptr + " + 3") + ";\n"
               "      " + dst + " = tenon_max4(tenon_max4(v0, float4(v0.yzw, v1.y)), tenon_max4(float4(v0.zw, v1.yz), v1));\n";
        } else {
          s += "      float rr[" + std::to_string(nw) + "];\n";
          int64_t j = 0;
          for (; j + 4 <= nw; j += 4) {
            std::string p = j ? (ptr + " + " + std::to_string(j)) : ptr;
            s += "      { const float4 vv = " + loadV4(p) + "; rr[" + std::to_string(j) + "]=vv.x; rr[" + std::to_string(j+1) + "]=vv.y; rr[" + std::to_string(j+2) + "]=vv.z; rr[" + std::to_string(j+3) + "]=vv.w; }\n";
          }
          if (j + 2 <= nw) {
            std::string p = j ? (ptr + " + " + std::to_string(j)) : ptr;
            s += "      { const float2 vv = " + loadV2(p) + "; rr[" + std::to_string(j) + "]=vv.x; rr[" + std::to_string(j+1) + "]=vv.y; }\n";
            j += 2;
          }
          if (j < nw) s += "      rr[" + std::to_string(j) + "] = float((" + ptr + ")[" + std::to_string(j) + "]);\n";
          s += "      " + dst + " = float4(rr[0], rr[1], rr[2], rr[3]);\n";
          for (int64_t c = 1; c < kw; ++c)
            s += "      " + dst + " = tenon_max4(" + dst + ", float4(rr[" + std::to_string(c) + "], rr[" + std::to_string(c+1) + "], rr[" + std::to_string(c+2) + "], rr[" + std::to_string(c+3) + "]));\n";
        }
        b_.raw(s + "    }\n");
      };
      auto emitHmaxChecked = [&](const std::string &dst, const std::string &ihExpr) {
        bool chkIh = (H.p > 0) || op.getCeilMode();
        b_.raw("  float4 " + dst + " = float4(-INFINITY);\n" +
               (chkIh ? ("  if ((" + ihExpr + ") >= 0 && (" + ihExpr + ") < tenon_Hin) {\n") : "") +
               "    device const " + elem + "* tenon_rp = tenon_xb + (" + ihExpr + ") * tenon_Win;\n"
               "    if (tenon_xin) { device const " + elem + "* tenon_rs = tenon_rp + tenon_iw0;\n");
        emitHmaxFast("tenon_tmp", "tenon_rs");
        std::string s = "      " + dst + " = tenon_tmp;\n    } else {\n"
                        "      float rr[" + std::to_string(nw) + "];\n"
                        "      #pragma unroll\n"
                        "      for (int k = 0; k < " + std::to_string(nw) + "; ++k) { const long iw = tenon_iw0 + k; rr[k] = (iw >= 0 && iw < tenon_Win) ? float(tenon_rp[iw]) : -INFINITY; }\n"
                        "      " + dst + " = float4(rr[0], rr[1], rr[2], rr[3]);\n";
        for (int64_t c = 1; c < kw; ++c)
          s += "      " + dst + " = tenon_max4(" + dst + ", float4(rr[" + std::to_string(c) + "], rr[" + std::to_string(c+1) + "], rr[" + std::to_string(c+2) + "], rr[" + std::to_string(c+3) + "]));\n";
        b_.raw(s + "    }\n" + (chkIh ? "  }\n" : ""));
      };
      auto emitSwStore = [&](const std::string &val, const std::string &ohExpr) {
        b_.raw("    { device " + elem + "* dp = tenon_ob + (" + ohExpr + ") * tenon_Wout + tenon_ow;\n"
               "      if (tenon_ofull) *(device " + p4Ty + "*)dp = " + storeV4(val) + ";\n"
               "      else { dp[0] = " + elem + "(" + val + ".x); if (tenon_ow + 1 < tenon_Wout) dp[1] = " + elem + "(" + val + ".y); if (tenon_ow + 2 < tenon_Wout) dp[2] = " + elem + "(" + val + ".z); } }\n");
      };
      std::vector<std::string> tv;
      for (int64_t i = 0; i < kh - 1; ++i) tv.push_back("tenon_h" + std::to_string(i));
      tv.push_back("tenon_hnew");
      while (tv.size() > 1) {
        std::vector<std::string> nxt;
        for (size_t i = 0; i < tv.size(); i += 2)
          nxt.push_back(i + 1 < tv.size() ? ("tenon_max4(" + tv[i] + ", " + tv[i+1] + ")") : tv[i]);
        tv = std::move(nxt);
      }
      std::string vmaxExpr = tv[0];

      b_.raw("  constexpr int tenon_RH = " + std::to_string(rh) + ", tenon_NW = " + std::to_string(nw) + ";\n"
             "  const long tenon_ow = tenon_ow0 + long(tenon_tid3.x) * 4L, tenon_ohb = tenon_oh0 + long(tenon_tid3.y) * tenon_RH;\n"
             "  if (tenon_ow >= tenon_Wout || tenon_ohb >= tenon_Hout) return;\n"
             "  const int tenon_rows = int(min(long(tenon_RH), tenon_Hout - tenon_ohb));\n"
             "  const long tenon_iw0 = tenon_ow - " + std::to_string(W.p) + "L;\n"
             "  const bool tenon_xin = (tenon_iw0 >= 0) && (tenon_iw0 + tenon_NW <= tenon_Win);\n"
             "  const bool tenon_ofull = (tenon_ow + 4 <= tenon_Wout);\n"
             "  const bool tenon_fast = tenon_xin && tenon_ofull && (tenon_ohb - " + std::to_string(H.p) + " >= 0) && (tenon_ohb + tenon_rows - 1 - " + std::to_string(H.p) + " + " + std::to_string(kh - 1) + " < tenon_Hin);\n"
             "  if (tenon_fast) {\n"
             "    device const " + elem + "* tenon_rs = tenon_xb + (tenon_ohb - " + std::to_string(H.p) + ") * tenon_Win + tenon_iw0;\n"
             "    device " + elem + "* tenon_dp = tenon_ob + tenon_ohb * tenon_Wout + tenon_ow;\n");
      if (kh == 1) {
        b_.raw("    for (int ry = 0; ry < tenon_rows; ++ry) {\n");
        emitHmaxFast("tenon_hnew", "tenon_rs");
        b_.raw("      *(device " + p4Ty + "*)tenon_dp = " + storeV4("tenon_hnew") + "; tenon_rs += tenon_Win; tenon_dp += tenon_Wout;\n    }\n");
      } else if (kh == 4) {
        for (int pr = 0; pr < 3; ++pr) { emitHmaxFast("tenon_h" + std::to_string(pr), "tenon_rs"); b_.raw("    tenon_rs += tenon_Win;\n"); }
        b_.raw("    int ry = 0;\n    for (; ry + 1 < tenon_rows; ry += 2) {\n");
        emitHmaxFast("tenon_h3", "tenon_rs"); b_.raw("      tenon_rs += tenon_Win;\n");
        emitHmaxFast("tenon_h4", "tenon_rs"); b_.raw("      tenon_rs += tenon_Win;\n");
        b_.raw("      const float4 m123 = tenon_max4(tenon_max4(tenon_h1, tenon_h2), tenon_h3);\n"
               "      *(device " + p4Ty + "*)tenon_dp = " + storeV4("tenon_max4(tenon_h0, m123)") + "; tenon_dp += tenon_Wout;\n"
               "      *(device " + p4Ty + "*)tenon_dp = " + storeV4("tenon_max4(m123, tenon_h4)") + "; tenon_dp += tenon_Wout;\n"
               "      tenon_h0 = tenon_h2; tenon_h1 = tenon_h3; tenon_h2 = tenon_h4;\n    }\n"
               "    if (ry < tenon_rows) {\n");
        emitHmaxFast("tenon_hnew", "tenon_rs");
        b_.raw("      *(device " + p4Ty + "*)tenon_dp = " + storeV4(vmaxExpr) + ";\n    }\n");
      } else {
        for (int64_t pr = 0; pr < kh - 1; ++pr) { emitHmaxFast("tenon_h" + std::to_string(pr), "tenon_rs"); b_.raw("    tenon_rs += tenon_Win;\n"); }
        b_.raw("    for (int ry = 0; ry < tenon_rows; ++ry) {\n");
        emitHmaxFast("tenon_hnew", "tenon_rs");
        b_.raw("      *(device " + p4Ty + "*)tenon_dp = " + storeV4(vmaxExpr) + ";\n");
        for (int64_t i = 0; i < kh - 2; ++i) b_.raw("      tenon_h" + std::to_string(i) + " = tenon_h" + std::to_string(i + 1) + ";\n");
        b_.raw("      tenon_h" + std::to_string(kh - 2) + " = tenon_hnew; tenon_rs += tenon_Win; tenon_dp += tenon_Wout;\n    }\n");
      }
      b_.raw("    return;\n  }\n");
      if (kh == 1) {
        b_.raw("  for (int ry = 0; ry < tenon_rows; ++ry) { const long oh = tenon_ohb + ry;\n");
        emitHmaxChecked("tenon_hnew", "oh - " + std::to_string(H.p));
        emitSwStore("tenon_hnew", "oh");
        b_.raw("  }\n");
      } else {
        for (int64_t pr = 0; pr < kh - 1; ++pr)
          emitHmaxChecked("tenon_h" + std::to_string(pr), "tenon_ohb - " + std::to_string(H.p) + " + " + std::to_string(pr));
        b_.raw("  for (int ry = 0; ry < tenon_rows; ++ry) {\n    const long oh = tenon_ohb + ry;\n");
        emitHmaxChecked("tenon_hnew", "oh - " + std::to_string(H.p) + " + " + std::to_string(kh - 1));
        b_.raw("    const float4 tenon_out = " + vmaxExpr + ";\n");
        emitSwStore("tenon_out", "oh");
        for (int64_t i = 0; i < kh - 2; ++i) b_.raw("    tenon_h" + std::to_string(i) + " = tenon_h" + std::to_string(i + 1) + ";\n");
        b_.raw("    tenon_h" + std::to_string(kh - 2) + " = tenon_hnew;\n  }\n");
      }
    } else if (vecDirect) {
      openOut();
      std::string vBody = (W.k == 4)
          ? ("          const float4 v4 = " + loadV4("xr + iw0") + ";\n          " +
             (isMax ? "tenon_acc = tenon_max1(tenon_acc, tenon_max1(tenon_max1(v4.x, v4.y), tenon_max1(v4.z, v4.w)));\n"
                    : "tenon_acc += (v4.x + v4.y) + (v4.z + v4.w);\n"))
          : ("          const float2 v2 = " + loadV2("xr + iw0") + ";\n          " +
             (isMax ? "tenon_acc = tenon_max1(tenon_acc, tenon_max1(v2.x, v2.y));\n"
                    : "tenon_acc += v2.x + v2.y;\n"));
      b_.raw("      const long iw0 = tenon_ow * " + std::to_string(W.s) + " - " + std::to_string(W.p) +
             ", ih0 = tenon_oh * " + std::to_string(H.s) + " - " + std::to_string(H.p) + ";\n"
             "      const bool xin = (iw0 >= 0) && (iw0 + " + std::to_string(W.k) + " <= tenon_Win);\n"
             "      #pragma unroll\n      for (int kh = 0; kh < " + std::to_string(H.k) + "; ++kh) {\n"
             "        const long ih = ih0 + kh * " + std::to_string(H.d) + "; if (ih < 0 || ih >= tenon_Hin) continue;\n"
             "        device const " + elem + "* xr = tenon_xb + ih * tenon_Win;\n"
             "        if (xin) {\n" + vBody + "        } else {\n"
             "          #pragma unroll\n          for (int kw = 0; kw < " + std::to_string(W.k) + "; ++kw) {\n"
             "            const long iw = iw0 + kw; if (iw >= 0 && iw < tenon_Win) " + combineStmt("float(xr[iw])") +
             "          }\n        }\n      }\n");
      closeOut();
    } else if (useSram) {
      b_.raw("  constexpr int tenon_SW = " + std::to_string(smemW) + ", tenon_SH = " + std::to_string(smemH) + ";\n"
             "  threadgroup float tenon_smem[tenon_SH * tenon_SW];\n"
             "  const long ih0 = tenon_oh0 * " + std::to_string(H.s) + " - " + std::to_string(H.p) +
             ", iw0 = tenon_ow0 * " + std::to_string(W.s) + " - " + std::to_string(W.p) + ";\n"
             "  const int lid = int(tenon_tid3.y * tenon_TX + tenon_tid3.x);\n"
             "  for (int i = lid; i < tenon_SH * tenon_SW; i += tenon_TX * tenon_TY) {\n" +
             (smemH == 1
                  ? ("    const long iw = iw0 + i; tenon_smem[i] = (iw >= 0 && iw < tenon_Win) ? float(tenon_xb[iw]) : " + padVal + ";\n")
                  : ("    const int r = i / tenon_SW; const long ih = ih0 + r, iw = iw0 + (i - r * tenon_SW);\n"
                     "    tenon_smem[i] = (ih >= 0 && ih < tenon_Hin && iw >= 0 && iw < tenon_Win) ? float(tenon_xb[ih * tenon_Win + iw]) : " + padVal + ";\n")) +
             "  }\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n");
      openOut();
      b_.raw("      #pragma unroll\n      for (int kh = 0; kh < " + std::to_string(H.k) + "; ++kh) {\n"
             "        threadgroup const float* rw = tenon_smem + (tenon_ly * " + std::to_string(H.s) + " + kh * " + std::to_string(H.d) + ") * tenon_SW + tenon_lx * " + std::to_string(W.s) + ";\n"
             "        #pragma unroll\n        for (int kw = 0; kw < " + std::to_string(W.k) + "; ++kw) " + combineStmt("rw[kw * " + std::to_string(W.d) + "]") +
             "      }\n");
      closeOut();
    } else {
      openOut();
      b_.raw("      const long iw0 = tenon_ow * " + std::to_string(W.s) + " - " + std::to_string(W.p) +
             ", ih0 = tenon_oh * " + std::to_string(H.s) + " - " + std::to_string(H.p) + ";\n");
      std::string plane = "tenon_xb";
      if (!D.trivial) {
        b_.raw("      const long id0 = tenon_od * " + std::to_string(D.s) + " - " + std::to_string(D.p) + ";\n"
               "      #pragma unroll\n      for (int kd = 0; kd < " + std::to_string(D.k) + "; ++kd) {\n"
               "        const long id = id0 + kd * " + std::to_string(D.d) + "; if (id < 0 || id >= tenon_Din) continue;\n"
               "        device const " + elem + "* xd = tenon_xb + id * tenon_ip;\n");
        plane = "xd";
      }
      std::string row = plane;
      if (!H.trivial) {
        b_.raw("        #pragma unroll\n        for (int kh = 0; kh < " + std::to_string(H.k) + "; ++kh) {\n"
               "          const long ih = ih0 + kh * " + std::to_string(H.d) + "; if (ih < 0 || ih >= tenon_Hin) continue;\n"
               "          device const " + elem + "* xr = " + plane + " + ih * tenon_Win;\n");
        row = "xr";
      }
      b_.raw("          #pragma unroll\n          for (int kw = 0; kw < " + std::to_string(W.k) + "; ++kw) {\n"
             "            const long iw = iw0 + kw * " + std::to_string(W.d) + "; if (iw >= 0 && iw < tenon_Win) " + combineStmt("float(" + row + "[iw])") +
             "          }\n" +
             (!H.trivial ? "        }\n" : "") + (!D.trivial ? "      }\n" : ""));
      closeOut();
    }

    b_.raw("}\n");
    return finishResult(tx, ty, regSw ? 4u : (vecDirect ? static_cast<uint32_t>(W.k) : 1u));
  }

  // ==========================================================================
  // 5. Fused Losses (Stage 1 & Stage 2, contiguous-chunk 2x unrolled vec4)
  // ==========================================================================
  TranslateResult emitFusedLoss(FusedLossOp op) {
    std::vector<ResolvedOp> ops;
    if (!resolveAll(op, ops))
      return fail(err_);
    StringRef kind = op.getKind();
    int64_t stage = op.getStage();
    uint32_t tg = resolveTgThreads(op, funcOp_, 256u), nsg = tg / 32u;
    std::string tgs = std::to_string(tg), nsgs = std::to_string(nsg);
    std::string step2 = std::to_string(2L * static_cast<long>(tg));

    size_t outIdx = (stage == 2) ? 1u : ((kind == "triplet_margin" || kind == "triplet") ? 3u : 2u);
    if (outIdx >= ops.size())
      return fail("fused_loss has insufficient operands");
    markWritable(ops[outIdx]);

    b_.requireSumTg();
    BuiltinUsage bi;
    bi.gid = bi.npg = bi.tid = bi.lane = bi.sgid = true;
    emitKernelSignature(b_, funcOp_.getName().str(), slots_, bi);

    if (stage == 2) {
      if (ops.size() != 4 || !checkF32Ptrs(ops, {0, 1}, "fused_loss stage 2"))
        return fail("fused_loss stage 2 expects 4 operands");
      const char *vt = ops[0].aligned16 ? "float4" : "packed_float4";
      emitPartialSumReduce(tg, nsg, vt, ops[0].expr, ops[2].expr, "tenon_tot");
      b_.raw("  if (tenon_tid == 0u) " + ops[1].expr + "[0] = tenon_tot / float(" + ops[3].expr + ");\n}\n");
      return finishResult(tg, 1u, 4u);
    }

    if (kind == "mse" || kind == "huber" || kind == "kl_div") {
      if (ops.size() != 4 || !checkF32Ptrs(ops, {0, 1, 2}, "fused_loss flat"))
        return fail("flat fused_loss stage 1 expects 4 operands");
      const char *vt = allAligned16(ops, {0, 1}) ? "float4" : "packed_float4";
      double beta = op.getBeta().convertToDouble();
      auto vecAcc = [&](const std::string &pv, const std::string &tv, const std::string &acc) {
        if (kind == "mse")
          return "{ const float4 d = " + pv + " - " + tv + "; " + acc + " = fma(d, d, " + acc + "); }";
        if (kind == "huber") {
          return beta == 0.0
                     ? (acc + " += abs(" + pv + " - " + tv + ");")
                     : ("{ const float4 d = abs(" + pv + " - " + tv + "); " + acc + " += select(d - tenon_hb, tenon_hib * (d * d), d < float4(tenon_beta)); }");
        }
        return "{ const bool4 pos = " + tv + " > float4(0.0f); " + acc + " += select(float4(0.0f), " + tv + " * (log(select(float4(1.0f), " + tv + ", pos)) - log(select(float4(1.0f), " + pv + ", pos))), pos); }";
      };
      std::string scalAcc = (kind == "mse")
          ? "const float ds = ps - ts; tenon_acc = fma(ds, ds, tenon_acc);"
          : ((kind == "huber")
                 ? (beta == 0.0 ? "tenon_acc += abs(ps - ts);"
                                : "const float ds = abs(ps - ts); tenon_acc += (ds < tenon_beta) ? (tenon_hib * ds * ds) : (ds - tenon_hb);")
                 : "if (ts > 0.0f) tenon_acc += ts * (log(ts) - log(ps));");
      std::string setup =
          "  device const " + std::string(vt) + "* tenon_pv = (device const " + vt + "*)(" + ops[0].expr + ");\n"
          "  device const " + std::string(vt) + "* tenon_tv = (device const " + vt + "*)(" + ops[1].expr + ");\n" +
          ((kind == "huber" && beta > 0.0)
               ? ("  const float tenon_beta = " + formatFloatLiteral(beta, false) + ", tenon_hib = " + formatFloatLiteral(0.5 / beta, false) + ", tenon_hb = " + formatFloatLiteral(0.5 * beta, false) + ";\n")
               : "");
      emitChunkedVec4Reduce(
          tg, nsg, ops[3].expr, ops[2].expr, setup,
          "const float4 p0 = float4(tenon_pv[tenon_i]), t0 = float4(tenon_tv[tenon_i]), p1 = float4(tenon_pv[tenon_i + " + tgs + "L]), t1 = float4(tenon_tv[tenon_i + " + tgs + "L]);",
          vecAcc("p0", "t0", "tenon_a0"),
          vecAcc("p1", "t1", "tenon_a1"),
          "const float4 p0 = float4(tenon_pv[tenon_i]), t0 = float4(tenon_tv[tenon_i]);",
          "const float ps = " + ops[0].expr + "[tenon_tail + r], ts = " + ops[1].expr + "[tenon_tail + r];",
          scalAcc);
      b_.raw("}\n");
      return finishResult(tg, 1u, 4u);
    }

    // 5b. Hinge Stage 1 (contiguous row chunks + 2x unrolled fma vec4)
    if (kind == "hinge") {
      if (ops.size() != 5 || !checkF32Ptrs(ops, {0, 1, 2}, "fused_loss hinge"))
        return fail("hinge stage 1 expects 5 operands");
      bool aligned = allAligned16(ops, {0, 1});
      auto sliceStr = [&](const char *vt, const std::string &pb, const std::string &tb, const std::string &len) {
        return "      const long nv = (" + len + ") >> 2;\n"
               "      device const " + std::string(vt) + "* pv = (device const " + vt + "*)(" + ops[0].expr + " + " + pb + ");\n"
               "      device const " + std::string(vt) + "* tv = (device const " + vt + "*)(" + ops[1].expr + " + " + tb + ");\n"
               "      long i = long(tenon_tid);\n"
               "      for (; i + " + tgs + "L < nv; i += " + step2 + "L) {\n"
               "        tenon_a0 += max(fma(-float4(pv[i]), float4(tv[i]), float4(1.0f)), float4(0.0f));\n"
               "        tenon_a1 += max(fma(-float4(pv[i + " + tgs + "L]), float4(tv[i + " + tgs + "L]), float4(1.0f)), float4(0.0f));\n"
               "      }\n"
               "      for (; i < nv; i += " + tgs + "L) tenon_a0 += max(fma(-float4(pv[i]), float4(tv[i]), float4(1.0f)), float4(0.0f));\n"
               "      const long tl = nv << 2;\n"
               "      for (long r = long(tenon_tid); r < (" + len + ") - tl; r += " + tgs + "L) tenon_acc += max(1.0f - " + ops[0].expr + "[" + pb + " + tl + r] * " + ops[1].expr + "[" + tb + " + tl + r], 0.0f);\n";
      };
      auto emitRows = [&](const char *vt, bool splitCols) {
        if (!splitCols)
          return "      for (long row = tenon_r0; row < tenon_r1; ++row) {\n        const long base = row * tenon_cols;\n" + sliceStr(vt, "base", "0L", "tenon_cols") + "      }\n";
        return "      for (long row = 0L; row < tenon_rows; ++row) {\n        const long pb = row * tenon_cols + tenon_c0;\n" + sliceStr(vt, "pb", "tenon_c0", "tenon_cn") + "      }\n";
      };
      b_.raw("  threadgroup float tenon_sh[" + nsgs + "];\n"
             "  const long tenon_rows = long(" + ops[3].expr + "), tenon_cols = long(" + ops[4].expr + ");\n"
             "  float4 tenon_a0 = float4(0.0f), tenon_a1 = float4(0.0f); float tenon_acc = 0.0f;\n"
             "  if (tenon_rows >= long(tenon_npg.x)) {\n"
             "    const long tenon_rc = (tenon_rows + long(tenon_npg.x) - 1L) / long(tenon_npg.x);\n"
             "    const long tenon_r0 = long(tenon_gid.x) * tenon_rc, tenon_r1 = min(tenon_r0 + tenon_rc, tenon_rows);\n" +
             (aligned ? (konstMult(ops[4], 4) ? emitRows("float4", false)
                                              : ("    if ((tenon_cols & 3L) == 0L) {\n" + emitRows("float4", false) + "    } else {\n" + emitRows("packed_float4", false) + "    }\n"))
                      : emitRows("packed_float4", false)) +
             "  } else if (tenon_rows > 0L && tenon_cols > 0L) {\n"
             "    const long tenon_cc = ((tenon_cols + long(tenon_npg.x) - 1L) / long(tenon_npg.x) + 3L) & ~3L;\n"
             "    const long tenon_c0 = min(long(tenon_gid.x) * tenon_cc, tenon_cols), tenon_cn = min(tenon_cc, tenon_cols - tenon_c0);\n" +
             (aligned ? (konstMult(ops[4], 4) ? emitRows("float4", true)
                                              : ("    if ((tenon_cols & 3L) == 0L || tenon_rows == 1L) {\n" + emitRows("float4", true) + "    } else {\n" + emitRows("packed_float4", true) + "    }\n"))
                      : emitRows("packed_float4", true)) +
             "  }\n  tenon_a0 += tenon_a1;\n  tenon_acc += (tenon_a0.x + tenon_a0.y) + (tenon_a0.z + tenon_a0.w);\n"
             "  const float tenon_tot = tenon_sum_tg(tenon_acc, tenon_sh, tenon_lane, tenon_sgid, " + nsgs + "u);\n"
             "  if (tenon_tid == 0u) " + ops[2].expr + "[tenon_gid.x] = tenon_tot;\n}\n");
      return finishResult(tg, 1u, 4u);
    }

    if (kind == "cross_entropy") {
      if (ops.size() != 5 || !checkF32Ptrs(ops, {0, 2}, "cross_entropy"))
        return fail("cross_entropy stage 1 expects 5 operands");
      if (!ops[1].isPtr || (ops[1].dtype != ScalarDType::I64 && ops[1].dtype != ScalarDType::I32))
        return fail("cross_entropy target pointer must be i64 or i32");
      b_.requireMaxTg();
      bool aligned = ops[0].aligned16, needPeel = aligned && !konstMult(ops[4], 4);
      const char *vt = aligned ? "float4" : "packed_float4";
      b_.raw("  threadgroup float tenon_sh[" + nsgs + "], tenon_sh2[" + nsgs + "];\n"
             "  const long tenon_B = long(" + ops[3].expr + "), tenon_C = long(" + ops[4].expr + ");\n"
             "  float tenon_rsum = 0.0f;\n"
             "  if (tenon_C > 0L) {\n"
             "    const long tenon_rc = (tenon_B + long(tenon_npg.x) - 1L) / long(tenon_npg.x);\n"
             "    const long tenon_r0 = long(tenon_gid.x) * tenon_rc, tenon_r1 = min(tenon_r0 + tenon_rc, tenon_B);\n"
             "    for (long row = tenon_r0; row < tenon_r1; ++row) {\n"
             "      const long base = row * tenon_C;\n"
             "      const long hd = " + std::string(needPeel ? "min((4L - (base & 3L)) & 3L, tenon_C)" : "0L") + ";\n"
             "      const long nv = (tenon_C - hd) >> 2, rem = tenon_C - (nv << 2);\n"
             "      device const " + std::string(vt) + "* pv = (device const " + vt + "*)(" + ops[0].expr + " + base + hd);\n"
             "      float rm, rd;\n"
             "      if (nv <= " + std::to_string(4L * static_cast<long>(tg)) + "L && rem == 0L) {\n"
             "        const long i0 = long(tenon_tid), i1 = i0 + " + tgs + "L, i2 = i0 + " + step2 + "L, i3 = i0 + " + std::to_string(3L * tg) + "L;\n"
             "        const bool h0 = i0 < nv, h1 = i1 < nv, h2 = i2 < nv, h3 = i3 < nv;\n"
             "        const float4 v0 = h0 ? float4(pv[i0]) : float4(-3.402823466e+38f);\n"
             "        const float4 v1 = h1 ? float4(pv[i1]) : float4(-3.402823466e+38f);\n"
             "        const float4 v2 = h2 ? float4(pv[i2]) : float4(-3.402823466e+38f);\n"
             "        const float4 v3 = h3 ? float4(pv[i3]) : float4(-3.402823466e+38f);\n"
             "        const float4 mv = max(max(v0, v1), max(v2, v3));\n"
             "        rm = tenon_max_tg(max(max(mv.x, mv.y), max(mv.z, mv.w)), tenon_sh, tenon_lane, tenon_sgid, " + nsgs + "u);\n"
             "        float4 d4 = float4(0.0f);\n"
             "        if (h0) d4 += exp(v0 - float4(rm)); if (h1) d4 += exp(v1 - float4(rm));\n"
             "        if (h2) d4 += exp(v2 - float4(rm)); if (h3) d4 += exp(v3 - float4(rm));\n"
             "        rd = tenon_sum_tg((d4.x + d4.y) + (d4.z + d4.w), tenon_sh2, tenon_lane, tenon_sgid, " + nsgs + "u);\n"
             "      } else {\n"
             "        float m = -3.402823466e+38f;\n"
             "        for (long i = long(tenon_tid); i < nv; i += " + tgs + "L) { const float4 v = float4(pv[i]); m = max(m, max(max(v.x, v.y), max(v.z, v.w))); }\n"
             "        for (long r = long(tenon_tid); r < rem; r += " + tgs + "L) m = max(m, " + ops[0].expr + "[base + (r < hd ? r : r + (nv << 2))]);\n"
             "        rm = tenon_max_tg(m, tenon_sh, tenon_lane, tenon_sgid, " + nsgs + "u);\n"
             "        float4 d4 = float4(0.0f);\n"
             "        for (long i = long(tenon_tid); i < nv; i += " + tgs + "L) d4 += exp(float4(pv[i]) - float4(rm));\n"
             "        float d = (d4.x + d4.y) + (d4.z + d4.w);\n"
             "        for (long r = long(tenon_tid); r < rem; r += " + tgs + "L) d += exp(" + ops[0].expr + "[base + (r < hd ? r : r + (nv << 2))] - rm);\n"
             "        rd = tenon_sum_tg(d, tenon_sh2, tenon_lane, tenon_sgid, " + nsgs + "u);\n"
             "      }\n"
             "      if (tenon_tid == 0u) {\n"
             "        const long t = long(" + ops[1].expr + "[row]);\n"
             "        if (t >= 0L && t < tenon_C) tenon_rsum += (rm + log(rd)) - " + ops[0].expr + "[base + t];\n"
             "      }\n"
             "    }\n  }\n"
             "  if (tenon_tid == 0u) " + ops[2].expr + "[tenon_gid.x] = tenon_rsum;\n}\n");
      return finishResult(tg, 1u, 4u);
    }

    // 5d. Triplet Margin Stage 1 (contiguous row chunks + double-buffered scratch)
    if (kind == "triplet_margin" || kind == "triplet") {
      if (ops.size() != 6 || !checkF32Ptrs(ops, {0, 1, 2, 3}, "triplet_margin"))
        return fail("triplet_margin stage 1 expects 6 operands");
      bool aligned = allAligned16(ops, {0, 1, 2}), needPeel = aligned && !konstMult(ops[5], 4);
      const char *vt = aligned ? "float4" : "packed_float4";
      b_.raw("  threadgroup float tenon_shap[2][" + nsgs + "], tenon_shan[2][" + nsgs + "];\n"
             "  const long tenon_B = long(" + ops[4].expr + "), tenon_D = long(" + ops[5].expr + ");\n"
             "  const float tenon_eps = " + formatFloatLiteral(op.getEps().convertToDouble(), false) +
             ", tenon_margin = " + formatFloatLiteral(op.getMargin().convertToDouble(), false) + ";\n"
             "  const long tenon_rc = (tenon_B + long(tenon_npg.x) - 1L) / long(tenon_npg.x);\n"
             "  const long tenon_r0 = long(tenon_gid.x) * tenon_rc, tenon_r1 = min(tenon_r0 + tenon_rc, tenon_B);\n"
             "  float tenon_rsum = 0.0f; uint tenon_buf = 0u;\n"
             "  for (long row = tenon_r0; row < tenon_r1; ++row) {\n"
             "    const long base = row * tenon_D;\n"
             "    const long hd = " + std::string(needPeel ? "min((4L - (base & 3L)) & 3L, tenon_D)" : "0L") + ";\n"
             "    const long nv = (tenon_D - hd) >> 2, rem = tenon_D - (nv << 2);\n"
             "    device const " + std::string(vt) + "* av = (device const " + vt + "*)(" + ops[0].expr + " + base + hd);\n"
             "    device const " + std::string(vt) + "* pv = (device const " + vt + "*)(" + ops[1].expr + " + base + hd);\n"
             "    device const " + std::string(vt) + "* nvp = (device const " + vt + "*)(" + ops[2].expr + " + base + hd);\n"
             "    float4 ap4 = float4(0.0f), an4 = float4(0.0f);\n"
             "    for (long i = long(tenon_tid); i < nv; i += " + tgs + "L) {\n"
             "      const float4 va = float4(av[i]), dap = (va - float4(pv[i])) + tenon_eps, dan = (va - float4(nvp[i])) + tenon_eps;\n"
             "      ap4 = fma(dap, dap, ap4); an4 = fma(dan, dan, an4);\n"
             "    }\n"
             "    float ap = (ap4.x + ap4.y) + (ap4.z + ap4.w), an = (an4.x + an4.y) + (an4.z + an4.w);\n"
             "    for (long r = long(tenon_tid); r < rem; r += " + tgs + "L) {\n"
             "      const long j = r < hd ? r : r + (nv << 2);\n"
             "      const float va = " + ops[0].expr + "[base + j], dap = (va - " + ops[1].expr + "[base + j]) + tenon_eps, dan = (va - " + ops[2].expr + "[base + j]) + tenon_eps;\n"
             "      ap = fma(dap, dap, ap); an = fma(dan, dan, an);\n"
             "    }\n"
             "    ap = simd_sum(ap); an = simd_sum(an);\n"
             "    if (tenon_lane == 0u) { tenon_shap[tenon_buf][tenon_sgid] = ap; tenon_shan[tenon_buf][tenon_sgid] = an; }\n"
             "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
             "    if (tenon_tid == 0u) {\n"
             "      float sap = 0.0f, san = 0.0f;\n"
             "      for (uint g = 0u; g < " + nsgs + "u; ++g) { sap += tenon_shap[tenon_buf][g]; san += tenon_shan[tenon_buf][g]; }\n"
             "      tenon_rsum += max(sqrt(sap) - sqrt(san) + tenon_margin, 0.0f);\n"
             "    }\n"
             "    tenon_buf ^= 1u;\n"
             "  }\n"
             "  if (tenon_tid == 0u) " + ops[3].expr + "[tenon_gid.x] = tenon_rsum;\n}\n");
      return finishResult(tg, 1u, 4u);
    }
    return fail("unsupported fused_loss kind: " + kind.str());
  }

private:
  func::FuncOp funcOp_;
  CompileOptions opts_;
  std::vector<ParamSlot> slots_;
  MslBuilder b_;
  std::string err_;
};

} // namespace

std::optional<TranslateResult>
tryTranslateReduceNormFunc(mlir::func::FuncOp funcOp,
                           const CompileOptions &opts) {
  Operation *fused = nullptr;
  bool foreign = false;
  funcOp.walk([&](Operation *op) {
    if (mlir::isa<OnlineSoftmaxOp, WelfordNormOp, RowScanOp, PoolOp,
                  FusedLossOp>(op)) {
      if (fused != nullptr)
        foreign = true;
      fused = op;
    } else if (!mlir::isa<func::FuncOp, func::ReturnOp, arith::ConstantOp,
                          arith::ExtSIOp, arith::ExtUIOp, arith::TruncIOp,
                          arith::IndexCastOp, arith::SIToFPOp, arith::UIToFPOp,
                          arith::ExtFOp, arith::TruncFOp, memref::CastOp>(op)) {
      foreign = true;
    }
  });
  if (!fused)
    return std::nullopt;
  if (foreign) {
    TranslateResult r;
    r.ok = false;
    r.error = "fused M2 kernel must contain a single fused op without unrelated compute";
    return r;
  }

  ReduceNormEmitter emitter(funcOp, opts);
  auto attach = [&](TranslateResult tr, std::string fam, std::string br, std::string reason, std::string fjson) {
    tr.telemetry.translator = "MslReduceNormTranslator";
    tr.telemetry.op_family = std::move(fam);
    tr.telemetry.backend_path = br;
    tr.telemetry.decision_branch = std::move(br);
    tr.telemetry.reason = std::move(reason);
    tr.telemetry.features_json = std::move(fjson);
    return tr;
  };
  if (auto sm = mlir::dyn_cast<OnlineSoftmaxOp>(fused)) {
    auto tr = emitter.emitOnlineSoftmax(sm);
    std::string br = sm.getLogSoftmax() ? "reduce_log_softmax_vec4" : "reduce_online_softmax_vec4";
    JsonObj fj; fj.boolean("log_softmax", sm.getLogSoftmax()).u64("tg_x", tr.launch_spec.tg_x).u64("vec_width", tr.launch_spec.vec_width);
    return attach(std::move(tr), "softmax", br, "online_softmax", fj.finish());
  }
  if (auto wn = mlir::dyn_cast<WelfordNormOp>(fused)) {
    auto tr = emitter.emitWelfordNorm(wn);
    std::string kind = wn.getKind().str();
    std::string br = "norm_" + kind + "_s" + std::to_string(wn.getStage());
    if (kind == "rms_norm") br = "norm_rms_0sram_reg_vec4";
    JsonObj fj; fj.str("kind", kind).i64("stage", wn.getStage()).u64("tg_x", tr.launch_spec.tg_x).u64("vec_width", tr.launch_spec.vec_width);
    return attach(std::move(tr), "norm", br, "welford_norm kind=" + kind, fj.finish());
  }
  if (auto rs = mlir::dyn_cast<RowScanOp>(fused)) {
    auto tr = emitter.emitRowScan(rs);
    std::string kind = "row_scan";
    if (auto opAttr = rs->getAttrOfType<StringAttr>("op")) kind = opAttr.getValue().str();
    std::string br = std::string("scan_") + kind + (rs.getHasMask() ? "_masked" : "");
    JsonObj fj; fj.str("kind", kind).boolean("has_mask", rs.getHasMask()).u64("tg_x", tr.launch_spec.tg_x).u64("vec_width", tr.launch_spec.vec_width);
    return attach(std::move(tr), "scan", br, "row_scan kind=" + kind, fj.finish());
  }
  if (auto po = mlir::dyn_cast<PoolOp>(fused)) {
    auto tr = emitter.emitPool(po);
    std::string kind = po.getKind().str();
    std::string br = "pool_" + kind + "_" + std::to_string(po.getNdim()) + "d_w" + std::to_string(tr.launch_spec.vec_width);
    JsonObj fj; fj.str("kind", kind).i64("ndim", po.getNdim()).u64("tg_x", tr.launch_spec.tg_x).u64("tg_y", tr.launch_spec.tg_y).u64("vec_width", tr.launch_spec.vec_width);
    return attach(std::move(tr), "pool", br, "pool kind=" + kind, fj.finish());
  }
  if (auto fl = mlir::dyn_cast<FusedLossOp>(fused)) {
    auto tr = emitter.emitFusedLoss(fl);
    std::string kind = fl.getKind().str();
    std::string br = "loss_" + kind;
    JsonObj fj; fj.str("kind", kind).u64("tg_x", tr.launch_spec.tg_x).u64("vec_width", tr.launch_spec.vec_width);
    return attach(std::move(tr), "loss", br, "fused_loss kind=" + kind, fj.finish());
  }
  return std::nullopt;
}

} // namespace tenon::m1::detail
