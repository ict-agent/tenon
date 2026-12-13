#include "MslKAlgebraAttnTranslator.hpp"
#include "MslBuilder.hpp"

#include "tenon-mlir/Dialects/TenonHL/TenonHLOps.h"
#include "tenon-mlir/Passes/ScheduleUtils.h"
#include "tenon-mlir/Target/TargetSpec.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using namespace mlir;
using namespace mlir::tenon::hl;

namespace tenon::m1::detail {

namespace {

constexpr double kLog2E = 1.44269504088896340736;
constexpr const char *kLog2EStr = "1.4426950408889634f";
constexpr const char *kLn2Str = "0.6931471805599453f";
constexpr const char *kNegMaxF = "-3.402823466e+38f";
constexpr const char *kSoftNegInf = "-1e30f";

enum class AttnMode { Fwd, BwdDKDV, BwdDQ, PagedDecode };
enum class FwdSchedule { TwoWaveSgmm, SplitMSgmm, GeneralRowWise };

struct AttnPlan {
  AttnMode mode = AttnMode::Fwd;
  FwdSchedule fwdSched = FwdSchedule::SplitMSgmm;
  std::vector<ParamSlot> slots;
  ScalarDType elemDt = ScalarDType::F32;
  std::string elemTy = "float";

  double scale = 1.0, softcap = 0.0;
  bool causal = false, returnLse = false, hasAlibi = false, isV1Plain = false;
  int64_t causalOffset = 0, windowSize = -1, kvGroupSize = 1;

  std::string qName, kName, vName, outName, lseName, alibiName;
  std::string doName, deltaName, dkName, dvName, dqName;
  std::string bhExpr, lqExpr, lkvExpr, dExpr, hqExpr, alibiHeadsExpr;
  std::string blockTablesName, contextLensName, partialOName, partialLseName;
  std::string bExpr, hkvExpr, maxBlocksExpr;

  uint32_t pagedBlockSize = 16, pagedNumSplits = 0;
  uint32_t bm = 32, bn = 32, numSg = 4, tgThreads = 128, maxSmem = 32768, generalTileN = 32;
  bool fastOnly = false, canBwdSgmm64 = false, twoWaveFastExp = true;
  bool qAl16 = false, kAl16 = false, vAl16 = false, oAl16 = false, doAl16 = false, poAl16 = false;
  bool qIdx32 = false, kIdx32 = false, vIdx32 = false;
  std::optional<int64_t> dSpec;
  uint32_t dStatic = 0, lkvStatic = 0;

  // Lifted from explicit tile-SSA: runtime scale / causal shift / softcap /
  // sliding window, strided operand ABI with a BHSD-contiguity guard selecting
  // the SGMM fast paths.
  bool lifted = false;
  std::string scaleExpr, causalShiftExpr, softcapExpr, windowExpr, contigGuard;
  std::string qBaseExpr, kBaseExpr, vBaseExpr, oBaseExpr;
  std::string qRsExpr, kRsExpr, vRsExpr, oRsExpr;
};

static std::string tpl(std::string s,
                       std::initializer_list<std::pair<const char *, std::string>> subs) {
  for (const auto &[k, v] : subs) {
    size_t kl = std::strlen(k);
    for (size_t pos = s.find(k); pos != std::string::npos; pos = s.find(k, pos + v.size()))
      s.replace(pos, kl, v);
  }
  return s;
}

static std::optional<std::string> findNamedScalarLong(func::FuncOp fn,
                                                      const std::vector<ParamSlot> &slots,
                                                      StringRef name) {
  if (auto v = lookupConstexprInt(fn, name))
    return (*v > 0) ? std::optional<std::string>(std::to_string(*v) + "L") : std::nullopt;
  for (unsigned i = 0; i < fn.getNumArguments() && i < slots.size(); ++i) {
    if (slots[i].is_pointer) continue;
    auto na = fn.getArgAttrOfType<StringAttr>(i, "tenon.name");
    if ((na && na.getValue() == name) || slots[i].name == name)
      return "((long)" + slots[i].name + ")";
  }
  return std::nullopt;
}

static bool buildAttnPlan(func::FuncOp fn, FlashAttentionOp faOp, const CompileOptions &opts,
                          AttnPlan &p, std::string &err) {
  p.slots = buildParamSlots(fn);
  p.scale = faOp.getScale().convertToDouble();
  if (!std::isfinite(p.scale)) { err = "flash_attention requires finite scale"; return false; }
  p.causal = faOp.getCausal();
  p.causalOffset = static_cast<int64_t>(faOp.getCausalOffset());
  p.windowSize = static_cast<int64_t>(faOp.getWindowSize());
  if (p.windowSize < 0) if (auto v = lookupConstexprInt(fn, "WINDOW_SIZE"); v && *v >= 0) p.windowSize = *v;
  p.softcap = faOp.getSoftcap().convertToDouble();
  if (p.softcap <= 0.0) if (auto v = mlir::tenon::lookupConstexprDouble(fn, "SOFTCAP"); v && *v > 0.0) p.softcap = *v;
  p.kvGroupSize = static_cast<int64_t>(faOp.getKvGroupSize());
  if (p.kvGroupSize <= 1) if (auto v = lookupConstexprInt(fn, "KV_GROUP_SIZE"); v && *v > 1) p.kvGroupSize = *v;
  if (p.kvGroupSize < 1) { err = "flash_attention requires kv_group_size >= 1"; return false; }
  p.returnLse = faOp.getReturnLse();
  p.hasAlibi = faOp.getHasAlibi();

  M1TargetInfo m1 = M1TargetInfo::apple_m1_max();
  uint32_t simd = m1.simd_width, maxTg = m1.max_threads_per_threadgroup;
  p.maxSmem = m1.max_threadgroup_memory_bytes;
  if (auto spec = mlir::tenon::lookupTargetSpec(opts.target.empty() ? "m1" : opts.target)) {
    simd = static_cast<uint32_t>(std::max<int64_t>(1, spec->collectiveWidth));
    p.maxSmem = static_cast<uint32_t>(spec->hardSramBytes);
  }
  uint32_t warpsFb = 4u;
  if (auto nw = fn->getAttrOfType<IntegerAttr>("tenon.num_warps"); nw && nw.getInt() > 0)
    warpsFb = static_cast<uint32_t>(nw.getInt());

  auto ops = faOp.getInputs();
  StringRef mode = faOp.getMode();

  auto chkElem = [&](size_t idx, std::string &dst, bool first, bool wr, const char *ctx,
                     bool *al16 = nullptr, bool *idx32 = nullptr) -> bool {
    auto ai = resolvePtrArg(ops[idx]);
    if (!ai || *ai >= p.slots.size() ||
        (p.slots[*ai].dtype != ScalarDType::F32 && p.slots[*ai].dtype != ScalarDType::F16)) {
      err = std::string(ctx) + ": operand " + std::to_string(idx) + " must be f32/f16 pointer";
      return false;
    }
    ScalarDType dt = p.slots[*ai].dtype;
    dst = p.slots[*ai].name;
    if (al16) *al16 = (getArgAlignment(fn, *ai) >= 16);
    if (idx32) *idx32 = isArgIdx32Safe(fn, *ai);
    if (first) { p.elemDt = dt; p.elemTy = scalarDTypeToMsl(dt); }
    else if (dt != p.elemDt) { err = std::string(ctx) + ": pointer dtypes must match"; return false; }
    if (wr) p.slots[*ai].writable = true;
    return true;
  };
  auto chkF32 = [&](size_t idx, std::string &dst, bool wr, const char *ctx,
                    bool *al16 = nullptr) -> bool {
    auto ai = resolvePtrArg(ops[idx]);
    if (!ai || *ai >= p.slots.size() || p.slots[*ai].dtype != ScalarDType::F32) {
      err = std::string(ctx) + ": operand " + std::to_string(idx) + " must be f32 pointer";
      return false;
    }
    dst = p.slots[*ai].name;
    if (al16) *al16 = (getArgAlignment(fn, *ai) >= 16);
    if (wr) p.slots[*ai].writable = true;
    return true;
  };
  auto chkShapes = [&](size_t s, std::initializer_list<std::string *> dsts, const char *ctx) -> bool {
    size_t i = 0;
    for (std::string *dst : dsts) {
      auto e = resolveScalarLong(ops[s + i++], p.slots);
      if (!e) { err = std::string(ctx) + ": shape operands must be scalar/const"; return false; }
      *dst = std::move(*e);
    }
    return true;
  };

  if (mode == "fwd") {
    p.mode = AttnMode::Fwd;
    size_t exp = 8u + (p.returnLse ? 1u : 0u) + (p.hasAlibi ? 1u : 0u) + (p.kvGroupSize > 1 ? 1u : 0u);
    if (ops.size() != exp) { err = "flash_attention fwd operand count mismatch"; return false; }
    if (!chkElem(0, p.qName, true, false, "fwd", &p.qAl16, &p.qIdx32) ||
        !chkElem(1, p.kName, false, false, "fwd", &p.kAl16, &p.kIdx32) ||
        !chkElem(2, p.vName, false, false, "fwd", &p.vAl16, &p.vIdx32) ||
        !chkElem(3, p.outName, false, true, "fwd", &p.oAl16) ||
        !chkShapes(4, {&p.bhExpr, &p.lqExpr, &p.lkvExpr, &p.dExpr}, "fwd"))
      return false;
    (void)resolveScalarLong(ops[7], p.slots, &p.dSpec);
    size_t ext = 8u;
    if (p.returnLse && !chkF32(ext++, p.lseName, true, "fwd")) return false;
    if (p.hasAlibi) {
      auto ai = resolvePtrArg(ops[ext++]);
      if (!ai || *ai >= p.slots.size() ||
          (p.slots[*ai].dtype != ScalarDType::F32 && p.slots[*ai].dtype != ScalarDType::F16)) {
        err = "fwd: alibi_ptr must be f32/f16 pointer"; return false;
      }
      p.alibiName = p.slots[*ai].name;
    }
    if (p.kvGroupSize > 1) {
      auto e = resolveScalarLong(ops[ext++], p.slots);
      if (!e) { err = "fwd: num_q_heads must be scalar/const"; return false; }
      p.hqExpr = std::move(*e);
    }
    if (p.hasAlibi) {
      if (p.kvGroupSize > 1) p.alibiHeadsExpr = p.hqExpr;
      else if (auto a = findNamedScalarLong(fn, p.slots, "ALIBI_HEADS")) p.alibiHeadsExpr = *a;
      else if (auto a = findNamedScalarLong(fn, p.slots, "H_q")) p.alibiHeadsExpr = *a;
      else if (auto a = findNamedScalarLong(fn, p.slots, "NUM_HEADS")) p.alibiHeadsExpr = *a;
      else p.alibiHeadsExpr = "m1_BH";
    }
    p.isV1Plain = !p.returnLse && !p.hasAlibi && p.windowSize < 0 && p.softcap <= 0.0 && p.kvGroupSize == 1;
    p.bm = resolvePosConstexpr(fn, {"BLOCK_M", "BM"}, 32u);
    p.bn = resolvePosConstexpr(fn, {"BLOCK_N", "BN"}, 32u);
    p.numSg = resolvePosConstexpr(fn, {"NUM_SG", "NUM_SIMDGROUPS"}, warpsFb);
    p.tgThreads = p.numSg * simd;
    if (p.tgThreads > maxTg) { err = "fwd exceeds max_threads_per_threadgroup"; return false; }
    if (auto v = lookupConstexprInt(fn, "FAST_ONLY")) p.fastOnly = (*v != 0);
    if (p.fastOnly) {
      if (auto v = lookupConstexprInt(fn, "D_STATIC"); v && *v > 0 && *v <= 1024 && ((*v) & 63) == 0)
        p.dStatic = static_cast<uint32_t>(*v);
      if (auto v = lookupConstexprInt(fn, "LKV_STATIC"); v && *v > 0 && *v <= 512 && ((*v) & 31) == 0)
        p.lkvStatic = static_cast<uint32_t>(*v);
    }
    bool splitOk = p.elemDt == ScalarDType::F32 && p.numSg <= 8u && p.bm >= 8u * p.numSg &&
                   (p.bm % (8u * p.numSg)) == 0u && (p.bm / (8u * p.numSg)) <= 2u &&
                   p.bn >= 32u && (p.bn % 32u) == 0u && p.bm * 32u * 4u <= p.maxSmem;
    if (p.isV1Plain && p.elemDt == ScalarDType::F32 && p.bm == 32u && p.bn >= 512u &&
        p.numSg == 16u && 32768u <= p.maxSmem) {
      p.fwdSched = FwdSchedule::TwoWaveSgmm;
      if (auto ov = lookupPassOverrideBool(opts.pass_overrides, "attn_tw_fast_exp"))
        p.twoWaveFastExp = *ov;
    } else if (splitOk) {
      p.fwdSched = FwdSchedule::SplitMSgmm; p.generalTileN = 32u;
    } else {
      uint32_t tn = std::min<uint32_t>(p.bn, 256u);
      while (p.bm * tn * 4u > p.maxSmem && tn > 32u) tn /= 2u;
      if (p.bm * tn * 4u > p.maxSmem) { err = "fwd exceeds threadgroup SRAM budget"; return false; }
      p.generalTileN = tn; p.fwdSched = FwdSchedule::GeneralRowWise;
    }
    return true;
  }

  if (mode == "bwd_dkdv" || mode == "bwd_dq") {
    bool isDq = (mode == "bwd_dq");
    p.mode = isDq ? AttnMode::BwdDQ : AttnMode::BwdDKDV;
    const char *ctx = isDq ? "bwd_dq" : "bwd_dkdv";
    if (p.kvGroupSize > 1) { err = std::string(ctx) + ": GQA (kv_group_size > 1) is not supported in flash_attention backward"; return false; }
    if (p.hasAlibi) { err = std::string(ctx) + ": ALiBi (has_alibi=true) is not supported in flash_attention backward"; return false; }
    if (ops.size() != (isDq ? 11u : 12u)) { err = "bwd operand count mismatch"; return false; }
    if (!chkElem(0, p.qName, true, false, ctx, &p.qAl16) ||
        !chkElem(1, p.kName, false, false, ctx, &p.kAl16) ||
        !chkElem(2, p.vName, false, false, ctx, &p.vAl16) ||
        !chkElem(3, p.doName, false, false, ctx, &p.doAl16) ||
        !chkF32(4, p.lseName, false, ctx) || !chkF32(5, p.deltaName, false, ctx))
      return false;
    if (isDq ? (!chkElem(6, p.dqName, false, true, ctx) ||
                !chkShapes(7, {&p.bhExpr, &p.lqExpr, &p.lkvExpr, &p.dExpr}, ctx))
             : (!chkElem(6, p.dkName, false, true, ctx) || !chkElem(7, p.dvName, false, true, ctx) ||
                !chkShapes(8, {&p.bhExpr, &p.lqExpr, &p.lkvExpr, &p.dExpr}, ctx)))
      return false;
    p.bm = resolvePosConstexpr(fn, {"BLOCK_M", "BM"}, 32u);
    p.bn = resolvePosConstexpr(fn, {"BLOCK_N", "BN"}, 32u);
    p.numSg = std::clamp<uint32_t>(resolvePosConstexpr(fn, {"NUM_SG", "NUM_SIMDGROUPS"}, warpsFb), 1u, maxTg / simd);
    p.tgThreads = p.numSg * simd;
    uint32_t stg = 16u, own = isDq ? p.bm : p.bn;
    uint32_t shmB = (isDq ? (2u * stg * 68u) : (2u * stg * 68u + 2u * stg)) * 4u;
    p.canBwdSgmm64 = p.elemDt == ScalarDType::F32 && own >= 8u * p.numSg &&
                     (own % (8u * p.numSg)) == 0u && (own / (8u * p.numSg)) <= 2u && shmB <= p.maxSmem;
    return true;
  }

  if (mode == "paged_decode") {
    p.mode = AttnMode::PagedDecode;
    if (ops.size() != 12u) { err = "paged_decode expects 12 operands"; return false; }
    if (!chkElem(0, p.qName, true, false, "paged", &p.qAl16) ||
        !chkElem(1, p.kName, false, false, "paged", &p.kAl16) ||
        !chkElem(2, p.vName, false, false, "paged", &p.vAl16))
      return false;
    for (size_t idx : {size_t(3), size_t(4)}) {
      auto ai = resolvePtrArg(ops[idx]);
      if (!ai || *ai >= p.slots.size() ||
          (p.slots[*ai].dtype != ScalarDType::I32 && p.slots[*ai].dtype != ScalarDType::I64)) {
        err = "paged_decode: block_tables/context_lens must be i32/i64 pointers"; return false;
      }
      ((idx == 3) ? p.blockTablesName : p.contextLensName) = p.slots[*ai].name;
    }
    if (!chkF32(5, p.partialOName, true, "paged", &p.poAl16) || !chkF32(6, p.partialLseName, true, "paged") ||
        !chkShapes(7, {&p.bExpr, &p.hqExpr, &p.hkvExpr, &p.maxBlocksExpr, &p.dExpr}, "paged"))
      return false;
    (void)resolveScalarLong(ops[11], p.slots, &p.dSpec);
    p.pagedBlockSize = resolvePosConstexpr(fn, {"BLOCK_SIZE"}, 16u);
    if (auto ns = lookupConstexprInt(fn, "NUM_SPLITS"); ns && *ns > 0) p.pagedNumSplits = static_cast<uint32_t>(*ns);
    p.numSg = std::clamp<uint32_t>(resolvePosConstexpr(fn, {"NUM_SG", "NUM_SIMDGROUPS"}, warpsFb), 1u, 16u);
    p.tgThreads = p.numSg * simd;
    return p.tgThreads <= maxTg ? true : ((err = "paged_decode exceeds max threads"), false);
  }

  err = "unsupported flash_attention mode: " + mode.str();
  return false;
}

class AttnEmitter {
public:
  AttnEmitter(const std::string &entryName, const AttnPlan &plan) : entry_(entryName), p_(plan) {}

  std::string emit() {
    MslBuilder b;
    if (p_.softcap > 0.0 && p_.mode != AttnMode::Fwd) b.requireTanh();
    bool sgmm = (p_.mode == AttnMode::Fwd && p_.fwdSched != FwdSchedule::GeneralRowWise) ||
                ((p_.mode == AttnMode::BwdDKDV || p_.mode == AttnMode::BwdDQ) && p_.canBwdSgmm64);
    if (sgmm) b.requireSimdgroupMatrix();
    if (p_.mode == AttnMode::Fwd && useKOnlyFwd64()) b.requireMma2F32();
    if (p_.mode == AttnMode::BwdDKDV || p_.mode == AttnMode::BwdDQ) {
      b.raw("static inline bool tenon_lse_valid(float v) {\n"
            "  return (as_type<uint>(v) & 0x7f800000u) != 0x7f800000u;\n}\n\n");
    }
    bool needNpg = (p_.mode == AttnMode::PagedDecode && p_.pagedNumSplits == 0u) ||
                   (p_.mode == AttnMode::Fwd && (gqaPackSize() > 1u || p_.lifted));
    BuiltinUsage bi{true, needNpg, true, false, true, true};
    // Omit max_total_threads_per_threadgroup on staged D=64 forward kernels so
    // the Metal backend preserves multi-TG register residency per core.
    uint32_t sigMaxTg = (p_.mode == AttnMode::Fwd && canStageFwd64()) ? 0u : p_.tgThreads;
    emitKernelSignature(b, entry_, p_.slots, bi, sigMaxTg);
    if (p_.mode == AttnMode::Fwd) emitFwdBody();
    else if (p_.mode == AttnMode::BwdDKDV) emitBwdDkdvBody();
    else if (p_.mode == AttnMode::BwdDQ) emitBwdDqBody();
    else emitPagedDecodeBody();
    b.raw(os_.str());
    b.raw("}\n");
    return b.finish();
  }

private:
  std::string dsL() const { return p_.dStatic ? (std::to_string(p_.dStatic) + "L") : "m1_D"; }
  std::string dsA() const { return p_.dStatic ? std::to_string(p_.dStatic) : "m1_D"; }
  std::string lkvI() const { return p_.lkvStatic ? std::to_string(p_.lkvStatic) : "(int)m1_Lkv"; }
  std::string kmaxE(const std::string &r) const {
    return p_.causal ? ("min(m1_Lkv, max(0L, m1_q0 + (long)(" + r + ") + 1L + " + coffL() + "))")
                     : "m1_Lkv";
  }
  bool hasSoftcap() const { return p_.softcap > 0.0 || !p_.softcapExpr.empty(); }
  bool hasWindow() const { return p_.windowSize >= 0 || !p_.windowExpr.empty(); }
  std::string winL() const {
    return p_.windowExpr.empty() ? (std::to_string(p_.windowSize) + "L")
                                 : ("(" + p_.windowExpr + ")");
  }
  std::string kminE(const std::string &r) const {
    return hasWindow() ? ("max(0L, m1_q0 + (long)(" + r + ") - " + winL() + ")") : "0L";
  }
  std::string coffL() const {
    return p_.causalShiftExpr.empty() ? (std::to_string(p_.causalOffset) + "L")
                                      : ("(" + p_.causalShiftExpr + ")");
  }
  std::string scaleLog2Lit() const {
    if (!p_.scaleExpr.empty())
      return "(float(" + p_.scaleExpr + ") * " + kLog2EStr + ")";
    return formatExactFloatLiteral(p_.scale * kLog2E);
  }
  std::string qScaleLit() const {
    if (!p_.softcapExpr.empty()) {
      std::string sc = p_.scaleExpr.empty() ? formatExactFloatLiteral(p_.scale)
                                            : ("float(" + p_.scaleExpr + ")");
      return "(" + sc + " * m1_inv_cap_2l2)";
    }
    if (p_.softcap > 0.0 && !p_.scaleExpr.empty())
      return "(float(" + p_.scaleExpr + ") * " +
             formatExactFloatLiteral(2.0 * kLog2E / p_.softcap) + ")";
    return (p_.softcap > 0.0) ? formatExactFloatLiteral(p_.scale * 2.0 * kLog2E / p_.softcap)
                              : scaleLog2Lit();
  }
  std::string capLog2Lit() const {
    return p_.softcapExpr.empty() ? formatExactFloatLiteral(p_.softcap * kLog2E) : "m1_cap_l2";
  }
  std::string twoCapLog2Lit() const {
    return p_.softcapExpr.empty() ? formatExactFloatLiteral(2.0 * p_.softcap * kLog2E) : "m1_2cap_l2";
  }
  std::string negTwoCapLog2Lit() const {
    return p_.softcapExpr.empty() ? formatExactFloatLiteral(-2.0 * p_.softcap * kLog2E) : "(-m1_2cap_l2)";
  }
  std::string alibiFactorLit() const {
    if (!p_.softcapExpr.empty()) return "m1_inv_cap_2l2";
    return formatExactFloatLiteral((p_.softcap > 0.0) ? (2.0 * kLog2E / p_.softcap) : kLog2E);
  }
  std::string scoreLog2(const std::string &dot, const std::string &qP, const std::string &kP) const {
    if (!p_.hasAlibi && !hasSoftcap()) return "((" + dot + ") * " + scaleLog2Lit() + ")";
    if (hasSoftcap()) {
      std::string u = "((" + dot + ") * " + qScaleLit() + ")";
      if (p_.hasAlibi) u = "fma(m1_alibi_c, float((" + kP + ") - (" + qP + ")), " + u + ")";
      return "(" + capLog2Lit() + " - fast::divide(" + twoCapLog2Lit() +
             ", fast::exp2(clamp(" + u + ", -25.0f, 25.0f)) + 1.0f))";
    }
    return "fma(m1_alibi_c, float((" + kP + ") - (" + qP + ")), (" + dot + ") * " + scaleLog2Lit() + ")";
  }

  void emitScoreTransform(const std::string &ind, uint32_t nj, const std::string &d0Var,
                          const std::string &alibiVar, bool dropSoftcapShift = false) {
    if (!p_.hasAlibi && !hasSoftcap()) return;
    std::string dPair;
    if (p_.hasAlibi) {
      uint32_t o0 = nj * 8u, o1 = o0 + 1u;
      dPair = (o0 == 0u) ? ("float2(" + d0Var + ", " + d0Var + " + 1.0f)")
                         : ("float2(" + d0Var + " + " + std::to_string(o0) + ".0f, " +
                            d0Var + " + " + std::to_string(o1) + ".0f)");
    }
    if (hasSoftcap()) {
      if (dropSoftcapShift) {
        if (p_.hasAlibi) {
          os_ << ind << "const float2 m1_u = min(fma(float2(" << alibiVar << "), " << dPair
              << ", sv), float2(25.0f));\n";
        } else {
          os_ << ind << "const float2 m1_u = min(sv, float2(25.0f));\n";
        }
        os_ << ind << "sv = fast::divide(float2(" << negTwoCapLog2Lit()
            << "), fast::exp2(m1_u) + 1.0f);\n";
      } else {
        if (p_.hasAlibi) {
          os_ << ind << "const float2 m1_u = clamp(fma(float2(" << alibiVar << "), " << dPair
              << ", sv), float2(-25.0f), float2(25.0f));\n";
        } else {
          os_ << ind << "const float2 m1_u = clamp(sv, float2(-25.0f), float2(25.0f));\n";
        }
        os_ << ind << "sv = " << capLog2Lit() << " - fast::divide(float2(" << twoCapLog2Lit()
            << "), fast::exp2(m1_u) + 1.0f);\n";
      }
    } else {
      os_ << ind << "sv = fma(float2(" << alibiVar << "), " << dPair << ", sv);\n";
    }
  }

  void emitLaneCoords(const std::string &ind) {
    os_ << ind << "const int m1_qid = (int)tenon_lane / 4, m1_fr = (m1_qid & 4) + ((int)tenon_lane / 2) % 4, m1_fc = (m1_qid & 2) * 2 + ((int)tenon_lane % 2) * 2;\n";
  }

  // Unified double-buffered SGMM: C[m x n] += A[m x k] * (bTrans ? B[n x k]^T : B[k x n])
  void emitRegBLoadSgmm(const std::string &ind, const std::string &cPfx, const std::string &aPfx,
                        const std::string &bPtr, uint32_t bLd, uint32_t mT, uint32_t nT,
                        uint32_t kT, bool bTrans, bool inShm) {
    const char *suf = inShm ? "u" : "L", *tr = bTrans ? ", ulong2(0, 0), true" : "";
    os_ << ind << "{ simdgroup_float8x8 bt_cur, bt_nxt;\n"
        << ind << "  simdgroup_load(bt_cur, " << bPtr << ", " << bLd << tr << ");\n";
    for (uint32_t k = 0; k < kT; ++k) {
      for (uint32_t j = 0; j < nT; ++j) {
        uint32_t nj = (j + 1u < nT) ? (j + 1u) : 0u, nk = (j + 1u < nT) ? k : (k + 1u);
        if (nk < kT) {
          uint32_t off = bTrans ? (nj * 8u * bLd + nk * 8u) : (nk * 8u * bLd + nj * 8u);
          os_ << ind << "  simdgroup_load(bt_nxt, " << bPtr << " + " << off << suf << ", " << bLd << tr << ");\n";
        }
        for (uint32_t i = 0; i < mT; ++i)
          os_ << ind << "  simdgroup_multiply_accumulate(" << cPfx << "_" << i << "_" << j << ", "
              << aPfx << "_" << i << "_" << k << ", bt_cur, " << cPfx << "_" << i << "_" << j << ");\n";
        if (nk < kT) os_ << ind << "  bt_cur = bt_nxt;\n";
      }
    }
    os_ << ind << "}\n";
  }

  void emitStageShm(const std::string &ind, const std::string &src, const std::string &rBase,
                    const std::string &rLim, const std::string &dst, uint32_t rows, uint32_t dVal,
                    uint32_t ld, bool aligned16) {
    uint32_t vpr = dVal / 4u, tot = rows * vpr;
    std::string ldPre = aligned16 ? "*(device const float4*)(" : "float4(*(device const packed_float4*)(";
    std::string ldSuf = aligned16 ? ")" : "))";
    os_ << tpl(R"MSL(@I@if (@RB@ + @ROWS@L <= @RL@) {
@I@  #pragma unroll
@I@  for (uint idx = tenon_tid; idx < @TOT@u; idx += @TG@u) {
@I@    const uint r = idx / @VPR@u, c = (idx % @VPR@u) << 2;
@I@    *(threadgroup float4*)(@DST@ + r * @LD@u + c) = @LP@@SRC@ + (@RB@ + (long)r) * @D@L + (long)c@LS@;
@I@  }
@I@} else {
@I@  #pragma unroll
@I@  for (uint idx = tenon_tid; idx < @TOT@u; idx += @TG@u) {
@I@    const uint r = idx / @VPR@u, c = (idx % @VPR@u) << 2; const long gr = @RB@ + (long)r;
@I@    *(threadgroup float4*)(@DST@ + r * @LD@u + c) = (gr < @RL@) ? @LP@@SRC@ + gr * @D@L + (long)c@LS@ : float4(0.0f);
@I@  }
@I@}
)MSL", {{"@I@", ind}, {"@RB@", rBase}, {"@ROWS@", std::to_string(rows)}, {"@RL@", rLim},
        {"@TOT@", std::to_string(tot)}, {"@TG@", std::to_string(p_.tgThreads)},
        {"@VPR@", std::to_string(vpr)}, {"@DST@", dst}, {"@LD@", std::to_string(ld)},
        {"@SRC@", src}, {"@D@", std::to_string(dVal)}, {"@LP@", ldPre}, {"@LS@", ldSuf}});
  }

  uint32_t splitMT() const {
    return (p_.numSg > 0u) ? ((p_.bm / p_.numSg) / 8u) : 0u;
  }

  bool canStageFwd64() const {
    return p_.fwdSched == FwdSchedule::SplitMSgmm && !p_.fastOnly && p_.elemDt == ScalarDType::F32 &&
           (p_.numSg == 2u || p_.numSg == 4u || p_.numSg == 8u) && p_.tgThreads >= 64u &&
           (256u % p_.tgThreads) == 0u && (p_.tgThreads % 16u) == 0u &&
           (!p_.dSpec || *p_.dSpec == 64) && (2u * 16u * 68u * 4u) <= p_.maxSmem;
  }

  // Stage K only (4352 B) and stream V directly from L1 as float2 when either
  // numSg <= 2 (halving SRAM lifts TG residency from 3 to 7 TGs/core) or
  // mT >= 2 (frees V staging traffic and registers for K prefetch).
  bool useKOnlyFwd64() const {
    return canStageFwd64() && (splitMT() >= 2u || p_.numSg <= 2u);
  }

  bool canStageFwd128() const {
    uint32_t mT = (p_.bm / p_.numSg) / 8u;
    return p_.fwdSched == FwdSchedule::SplitMSgmm && !p_.fastOnly && p_.elemDt == ScalarDType::F32 &&
           p_.numSg == 4u && mT == 1u && p_.tgThreads > 0u && (512u % p_.tgThreads) == 0u &&
           (p_.tgThreads % 32u) == 0u && (!p_.dSpec || *p_.dSpec == 128) &&
           (2u * 16u * 132u * 4u) <= p_.maxSmem;
  }

  uint32_t gqaPackSize() const {
    if (p_.mode != AttnMode::Fwd || p_.fwdSched != FwdSchedule::SplitMSgmm ||
        (p_.bm != 32u && p_.bm != 64u) || (p_.numSg != 4u && p_.numSg != 8u) ||
        p_.kvGroupSize <= 1 || (!canStageFwd64() && !canStageFwd128()))
      return 1u;
    if ((p_.kvGroupSize % 4) == 0 && (p_.numSg % 4u) == 0u && (p_.bm % 4u) == 0u) return 4u;
    if ((p_.kvGroupSize % 2) == 0 && (p_.numSg % 2u) == 0u && (p_.bm % 2u) == 0u) return 2u;
    return 1u;
  }

  void emitDefaultBasePtrs(const std::string &ind) {
    const std::string ds = dsL();
    if (strided_) {
      os_ << ind << "const long m1_Hq = " << p_.hqExpr << ", m1_b = m1_bh / m1_Hq, m1_hq = m1_bh % m1_Hq, m1_hkv = m1_hq / "
          << p_.kvGroupSize << "L; (void)m1_hkv;\n"
          << ind << "device const " << p_.elemTy << "* m1_Qb = " << p_.qName << " + (" << p_.qBaseExpr << ");\n"
          << ind << "device const " << p_.elemTy << "* m1_Kb = " << p_.kName << " + (" << p_.kBaseExpr << ");\n"
          << ind << "device const " << p_.elemTy << "* m1_Vb = " << p_.vName << " + (" << p_.vBaseExpr << ");\n"
          << ind << "device " << p_.elemTy << "* m1_Ob = " << p_.outName << " + (" << p_.oBaseExpr << ");\n"
          << ind << "const long m1_qrs = " << p_.qRsExpr << ", m1_krs = " << p_.kRsExpr << ", m1_vrs = "
          << p_.vRsExpr << ", m1_ors = " << p_.oRsExpr << ";\n";
      if (p_.hasAlibi)
        os_ << ind << "const float m1_alibi_c = (float)" << p_.alibiName << "[m1_hq] * " << alibiFactorLit() << ";\n";
      return;
    }
    os_ << ind << "const long m1_qrs = " << ds << ", m1_krs = " << ds << ", m1_vrs = " << ds << ", m1_ors = " << ds
        << "; (void)m1_qrs; (void)m1_krs; (void)m1_vrs; (void)m1_ors;\n";
    std::string kvBh = "m1_bh";
    if (p_.kvGroupSize > 1) {
      os_ << ind << "const long m1_Hq = " << p_.hqExpr << ", m1_b = m1_bh / m1_Hq, m1_hq = m1_bh % m1_Hq;\n"
          << ind << "const long m1_kv_bh = m1_b * (m1_Hq / " << p_.kvGroupSize << "L) + (m1_hq / " << p_.kvGroupSize << "L);\n";
      kvBh = "m1_kv_bh";
    }
    os_ << ind << "device const " << p_.elemTy << "* m1_Qb = " << p_.qName << " + m1_bh * (m1_Lq * " << ds << ");\n"
        << ind << "device const " << p_.elemTy << "* m1_Kb = " << p_.kName << " + " << kvBh << " * (m1_Lkv * " << ds << ");\n"
        << ind << "device const " << p_.elemTy << "* m1_Vb = " << p_.vName << " + " << kvBh << " * (m1_Lkv * " << ds << ");\n"
        << ind << "device " << p_.elemTy << "* m1_Ob = " << p_.outName << " + m1_bh * (m1_Lq * " << ds << ");\n";
    if (p_.returnLse) os_ << ind << "device float* m1_Lb = " << p_.lseName << " + m1_bh * m1_Lq;\n";
    if (p_.hasAlibi) {
      if (p_.kvGroupSize > 1)
        os_ << ind << "const float m1_alibi_c = (float)" << p_.alibiName << "[m1_hq] * " << alibiFactorLit() << ";\n";
      else
        os_ << ind << "const long m1_alibi_h = " << p_.alibiHeadsExpr << ";\n"
            << ind << "const float m1_alibi_c = (float)" << p_.alibiName
            << "[(m1_alibi_h > 0L) ? (m1_bh % m1_alibi_h) : m1_bh] * " << alibiFactorLit() << ";\n";
    }
  }

  void emitFwdBody() {
    uint32_t baseShm = (p_.fwdSched == FwdSchedule::TwoWaveSgmm) ? 8192u
                       : ((p_.fwdSched == FwdSchedule::SplitMSgmm && p_.fastOnly) ? 0u
                          : (std::min<uint32_t>(p_.bm, p_.numSg) * p_.generalTileN));
    uint32_t shmN = baseShm;
    if (canStageFwd64()) shmN = std::max<uint32_t>(shmN, useKOnlyFwd64() ? 1088u : 2176u);
    if (canStageFwd128()) shmN = std::max<uint32_t>(shmN, 4224u);
    if (shmN > 0u) os_ << "  alignas(16) threadgroup float m1_shm[" << shmN << "];\n";
    os_ << "  const long m1_BH = " << p_.bhExpr << ", m1_Lq = " << p_.lqExpr
        << ", m1_Lkv = " << p_.lkvExpr << ", m1_D = " << p_.dExpr << ";\n"
        << "  const long m1_bh = (long)tenon_gid.y; if (m1_bh >= m1_BH || m1_Lq <= 0L) return;\n";
    if (p_.fwdSched == FwdSchedule::SplitMSgmm) {
      os_ << "  const long m1_num_qblk = (m1_Lq + " << (p_.bm - 1u) << "L) / " << p_.bm << "L;\n"
          << "  if ((long)tenon_gid.x >= m1_num_qblk) return;\n";
      if (p_.causal)
        os_ << "  const long m1_q0 = (m1_num_qblk - 1L - (long)tenon_gid.x) * " << p_.bm << "L;\n";
      else
        os_ << "  const long m1_q0 = (long)tenon_gid.x * " << p_.bm << "L;\n";
    } else {
      os_ << "  const long m1_q0 = (long)tenon_gid.x * " << p_.bm << "L; if (m1_q0 >= m1_Lq) return;\n";
    }
    os_ << "  (void)tenon_tid; (void)m1_D;\n";
    if (!p_.softcapExpr.empty()) {
      os_ << "  const float m1_sc_cap = float(" << p_.softcapExpr << ");\n"
          << "  const float m1_cap_l2 = m1_sc_cap * " << kLog2EStr << ", m1_2cap_l2 = 2.0f * m1_cap_l2, "
          << "m1_inv_cap_2l2 = " << formatExactFloatLiteral(2.0 * kLog2E) << " / m1_sc_cap;\n";
    }

    if (p_.lifted) {
      // BHSD-contiguous operands take the specialized SGMM schedules; any
      // non-contiguous or unaligned shape falls through to the single strided
      // row-wise fallback below.
      os_ << "  if ((long)tenon_npg.x >= m1_num_qblk && " << p_.contigGuard << ") {\n";
      emitSplitMSgmm();
      os_ << "  }\n  {\n"
          << "  const long m1_q0 = (long)tenon_gid.x * " << p_.bm << "L;\n";
      strided_ = true;
      emitDefaultBasePtrs("  ");
      emitGeneralRowWise(p_.generalTileN, "  ");
      strided_ = false;
      os_ << "  }\n";
      return;
    }

    if (p_.fwdSched == FwdSchedule::TwoWaveSgmm) {
      emitDefaultBasePtrs("  ");
      emitTwoWaveSgmm();
    } else if (p_.fwdSched == FwdSchedule::SplitMSgmm) {
      emitSplitMSgmm();
    } else {
      emitDefaultBasePtrs("  ");
      emitGeneralRowWise(p_.generalTileN, "  ");
    }
  }

  void emitTwoWaveSgmm() {
    constexpr uint32_t kLdp = 512u, kBq = 64u, kLdqt = 36u, kSlot = kBq * kLdqt;
    const std::string dl = dsL(), da = dsA(), lkv = lkvI();
    const bool fullLkv = (p_.lkvStatic == 512u), fullD = (p_.dStatic == 1024u);
    const bool fastSm = p_.fastOnly && !p_.causal && fullLkv;
    const std::string ind = p_.fastOnly ? "  " : "    ";
    const std::string si = fullLkv ? (ind + "  ") : (ind + "    ");

    std::string guard = "m1_q0 + 32L <= m1_Lq && ";
    guard += p_.lkvStatic ? ("m1_Lkv == " + std::to_string(p_.lkvStatic) + "L && ")
                          : "m1_Lkv > 0L && m1_Lkv <= 512L && (m1_Lkv & 31L) == 0L && ";
    guard += p_.dStatic ? ("m1_D == " + std::to_string(p_.dStatic) + "L")
                        : "m1_D > 0L && m1_D <= 1024L && (m1_D & 63L) == 0L";
    if (p_.fastOnly)
      os_ << "  if (!(" << guard << ")) return;\n";
    else
      os_ << "  if (" << guard << ") {\n";
    for (int i = 0; i < 4; ++i)
      for (int j = 2; j < 4; ++j)
        os_ << ind << "simdgroup_float8x8 s_" << i << "_" << j << " = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n";

    auto emitKqComp = [&](const std::string &qPtr, const std::string &dOff, const std::string &ci) {
      if (!fullLkv) os_ << ci << "if ((long)m1_sc0 < m1_Lkv) {\n";
      const std::string ii = fullLkv ? ci : (ci + "  ");
      os_ << ii << "device const float* kb = m1_Kb + (long)m1_sc0 * " << dl << " + " << dOff << ";\n"
          << ii << "for (int ks = 0; ks < 64; ks += 16) {\n"
          << ii << "  simdgroup_float8x8 fa_cur, fa_nxt; simdgroup_load(fa_cur, kb + ks, " << da << ");\n";
      for (int sub = 0; sub < 16; sub += 8) {
        os_ << ii << "  {\n";
        for (int j = 0; j < 4; ++j)
          os_ << ii << "    simdgroup_float8x8 fb_" << j << "; simdgroup_load(fb_" << j << ", " << qPtr
              << " + (ks + " << sub << ") * 36 + " << (j * 8) << ", 36);\n";
        for (int i = 0; i < 4; ++i) {
          if (i + 1 < 4)
            os_ << ii << "    simdgroup_load(fa_nxt, kb + " << ((i + 1) * 8) << "L * " << dl << " + ks + " << sub << ", " << da << ");\n";
          else if (sub == 0)
            os_ << ii << "    simdgroup_load(fa_nxt, kb + ks + 8, " << da << ");\n";
          for (int j = 0; j < 4; ++j)
            os_ << ii << "    simdgroup_multiply_accumulate(s_" << i << "_" << j << ", fa_cur, fb_" << j << ", s_" << i << "_" << j << ");\n";
          if (i + 1 < 4 || sub == 0) os_ << ii << "    fa_cur = fa_nxt;\n";
        }
        os_ << ii << "  }\n";
      }
      os_ << ii << "}\n";
      if (!fullLkv) os_ << ci << "}\n";
    };
    auto storeQt = [&](const std::string &ci, const std::string &dst, const std::string &v) {
      os_ << ci << dst << "[(m1_qc+0u)*36u+m1_qr]=" << v << ".x; " << dst << "[(m1_qc+1u)*36u+m1_qr]=" << v << ".y; "
          << dst << "[(m1_qc+2u)*36u+m1_qr]=" << v << ".z; " << dst << "[(m1_qc+3u)*36u+m1_qr]=" << v << ".w;\n";
    };
    auto storeWaveS = [&](int jb) {
      if (!fullLkv) os_ << ind << "  if ((long)m1_sc0 < m1_Lkv) {\n";
      for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 2; ++j)
          os_ << si << "simdgroup_store(s_" << i << "_" << (jb + j) << ", m1_shm + " << (j * 8 * kLdp)
              << " + (m1_sc0 + " << (i * 8) << "), 512, ulong2(0, 0), true);\n";
      if (!fullLkv) os_ << ind << "  }\n";
      os_ << ind << "  threadgroup_barrier(mem_flags::mem_threadgroup);\n";
    };

    os_ << ind << "{ const int m1_sc0 = (int)tenon_sgid * 32;\n";
    for (int i = 0; i < 4; ++i)
      for (int j = 0; j < 2; ++j)
        os_ << ind << "  simdgroup_float8x8 s_" << i << "_" << j << " = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n";
    const std::string qLdPre = p_.qAl16 ? "*(device const float4*)(" : "float4(*(device const packed_float4*)(";
    const std::string qLdSuf = p_.qAl16 ? ")" : "))";
    os_ << ind << "  const uint m1_qr = tenon_tid >> 4, m1_qc = (tenon_tid & 15u) << 2;\n"
        << ind << "  device const float* m1_qload = m1_Qb + (m1_q0 + (long)m1_qr) * " << dl << " + (long)m1_qc;\n"
        << ind << "  uint m1_buf = 0u;\n"
        << ind << "  { const float4 rq0 = " << qLdPre << "m1_qload" << qLdSuf << ";\n";
    storeQt(ind + "    ", "m1_shm", "rq0");
    os_ << ind << "  }\n"
        << ind << "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        << ind << "  for (long m1_d0 = 0L; m1_d0 + 64L < " << dl << "; m1_d0 += 64L) {\n"
        << ind << "    const uint m1_nb = 1u - m1_buf;\n"
        << ind << "    threadgroup float* m1_qcur = m1_shm + m1_buf * " << kSlot << "u, *m1_qnxt = m1_shm + m1_nb * " << kSlot << "u;\n"
        << ind << "    const float4 rqn = " << qLdPre << "m1_qload + m1_d0 + 64L" << qLdSuf << ";\n";
    emitKqComp("m1_qcur", "m1_d0", ind + "    ");
    storeQt(ind + "    ", "m1_qnxt", "rqn");
    os_ << ind << "    threadgroup_barrier(mem_flags::mem_threadgroup); m1_buf = m1_nb;\n"
        << ind << "  }\n"
        << ind << "  { threadgroup float* m1_qcur = m1_shm + m1_buf * " << kSlot << "u;\n";
    emitKqComp("m1_qcur", "(" + dl + " - 64L)", ind + "    ");
    os_ << ind << "  }\n  " << ind << "threadgroup_barrier(mem_flags::mem_threadgroup);\n";
    storeWaveS(0);
    os_ << ind << "}\n";

    auto emitWave = [&](uint32_t rowOff) {
      std::string rAbs = rowOff ? ("(" + std::to_string(rowOff) + " + m1_row)") : "m1_row";
      const std::string scL2 = scaleLog2Lit();
      const std::string expFn = p_.twoWaveFastExp ? "fast::exp2" : "exp2";
      if (fastSm) {
        os_ << tpl(R"MSL(@I@{ const int m1_row = (int)tenon_sgid; float m1_vals[16]; float m1_mx = @NM@;
#pragma unroll
@I@  for (int j = 0; j < 16; ++j) { const float v = m1_shm[m1_row * 512 + (int)tenon_lane + j * 32] * @SCL2@; m1_vals[j] = v; m1_mx = max(m1_mx, v); }
@I@  m1_mx = simd_max(m1_mx); float m1_rs = 0.0f;
#pragma unroll
@I@  for (int j = 0; j < 16; ++j) { const float p = @EXP@(m1_vals[j] - m1_mx); m1_vals[j] = p; m1_rs += p; }
@I@  const float m1_inv = 1.0f / simd_sum(m1_rs);
#pragma unroll
@I@  for (int j = 0; j < 16; ++j) m1_shm[m1_row * 512 + (int)tenon_lane + j * 32] = m1_vals[j] * m1_inv;
@I@  threadgroup_barrier(mem_flags::mem_threadgroup); }
)MSL", {{"@I@", ind}, {"@NM@", kNegMaxF}, {"@SCL2@", scL2}, {"@EXP@", expFn}});
      } else {
        os_ << tpl(R"MSL(@I@{ const int m1_row = (int)tenon_sgid; const long m1_kmax = @KMAX@; float m1_vals[16]; float m1_mx = @NM@; bool m1_has = false;
#pragma unroll
@I@  for (int j = 0; j < 16; ++j) { const int c = (int)tenon_lane + j * 32; const bool ir = ((long)c < m1_kmax); const float v = ir ? (m1_shm[m1_row * 512 + c] * @SCL2@) : @NM@; m1_vals[j] = v; if (ir) { m1_mx = m1_has ? max(m1_mx, v) : v; m1_has = true; } }
@I@  m1_mx = simd_max(m1_mx); const bool m1_valid = (m1_kmax > 0L) && simd_any(m1_has); float m1_rs = 0.0f;
#pragma unroll
@I@  for (int j = 0; j < 16; ++j) { const int c = (int)tenon_lane + j * 32; const float p = (m1_valid && (long)c < m1_kmax) ? @EXP@(m1_vals[j] - m1_mx) : 0.0f; m1_vals[j] = p; m1_rs += p; }
@I@  m1_rs = simd_sum(m1_rs); const float m1_inv = (m1_valid && m1_rs > 0.0f) ? (1.0f / m1_rs) : 0.0f;
#pragma unroll
@I@  for (int j = 0; j < 16; ++j) m1_shm[m1_row * 512 + (int)tenon_lane + j * 32] = m1_vals[j] * m1_inv;
@I@  threadgroup_barrier(mem_flags::mem_threadgroup); }
)MSL", {{"@I@", ind}, {"@NM@", kNegMaxF}, {"@KMAX@", kmaxE(rAbs)}, {"@SCL2@", scL2}, {"@EXP@", expFn}});
      }
      os_ << ind << "{ const long m1_sgd0 = (long)tenon_sgid * 64L;\n";
      if (!fullD) os_ << ind << "  if (m1_sgd0 < " << dl << ") {\n";
      const std::string pi = fullD ? (ind + "  ") : (ind + "    ");
      for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 8; ++j)
          os_ << pi << "simdgroup_float8x8 o_" << i << "_" << j << " = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n";
      os_ << pi << "device const float* vp = m1_Vb + m1_sgd0;\n"
          << pi << "for (int m1_k0 = 0; m1_k0 < " << lkv << "; m1_k0 += 16) {\n"
          << pi << "  simdgroup_float8x8 vf_cur, vf_nxt; simdgroup_load(vf_cur, vp, " << da << ");\n";
      for (int ku = 0; ku < 2; ++ku) {
        os_ << pi << "  { const int kk = m1_k0 + " << (ku * 8) << ";\n"
            << pi << "    simdgroup_float8x8 pf_0, pf_1; simdgroup_load(pf_0, m1_shm + kk, 512); simdgroup_load(pf_1, m1_shm + 4096 + kk, 512);\n";
        for (int j = 0; j < 8; ++j) {
          if (j + 1 < 8) os_ << pi << "    simdgroup_load(vf_nxt, vp + " << (ku * 8) << "L * " << dl << " + " << ((j + 1) * 8) << ", " << da << ");\n";
          else if (ku == 0) os_ << pi << "    simdgroup_load(vf_nxt, vp + 8L * " << dl << ", " << da << ");\n";
          os_ << pi << "    simdgroup_multiply_accumulate(o_0_" << j << ", pf_0, vf_cur, o_0_" << j << ");\n"
              << pi << "    simdgroup_multiply_accumulate(o_1_" << j << ", pf_1, vf_cur, o_1_" << j << ");\n";
          if (j + 1 < 8 || ku == 0) os_ << pi << "    vf_cur = vf_nxt;\n";
        }
        os_ << pi << "  }\n";
      }
      os_ << pi << "  vp += 16L * " << dl << "; }\n";
      for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 8; ++j)
          os_ << pi << "simdgroup_store(o_" << i << "_" << j << ", m1_Ob + (m1_q0 + " << (rowOff + i * 8)
              << "L) * " << dl << " + m1_sgd0 + " << (j * 8) << "L, " << da << ");\n";
      if (!fullD) os_ << ind << "  }\n";
      os_ << ind << "}\n";
    };

    emitWave(0u);
    os_ << ind << "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        << ind << "{ const int m1_sc0 = (int)tenon_sgid * 32;\n";
    storeWaveS(2);
    os_ << ind << "}\n";
    emitWave(16u);
    if (!p_.fastOnly) { os_ << "    return;\n  }\n"; emitGeneralRowWise(256u, "  "); }
  }

  void emitDirectFwdStep(uint32_t dVal, uint32_t mT, uint32_t nT, bool fast, const std::string &ind) {
    uint32_t dT = dVal / 8u;
    for (uint32_t mi = 0; mi < mT; ++mi)
      for (uint32_t nj = 0; nj < nT; ++nj)
        os_ << ind << "simdgroup_float8x8 s_" << mi << "_" << nj << " = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n";
    os_ << ind << "{ device const float* kp = m1_Kb + m1_kv0 * " << dVal << "L;\n";
    emitRegBLoadSgmm(ind + "  ", "s", "q", "kp", dVal, mT, nT, dT, true, false);
    os_ << ind << "}\n";

    auto kvC = [&](const char *kv, uint32_t mi) {
      std::string c = "(";
      if (hasWindow()) c += std::string(kv) + " >= m1_kmin_" + std::to_string(mi) + " && ";
      return c + std::string(kv) + " < m1_kmax_" + std::to_string(mi) + ")";
    };
    for (uint32_t mi = 0; mi < mT; ++mi) {
      std::string ms = std::to_string(mi);
      os_ << ind << "{ float m1_tmx = " << kSoftNegInf << ";\n";
      if (p_.hasAlibi)
        os_ << ind << "  const float m1_d0 = float(m1_kv0 + (long)m1_fc - m1_qr_" << ms << ");\n";
      for (uint32_t nj = 0; nj < nT; ++nj) {
        os_ << ind << "  { thread float2& sv = reinterpret_cast<thread float2&>(s_" << mi << "_" << nj << ".thread_elements());\n";
        emitScoreTransform(ind + "    ", nj, "m1_d0", "m1_alibi_c");
        if (!fast) {
          os_ << ind << "    const long k0 = m1_kv0 + (long)(" << (nj * 8u) << " + m1_fc), k1 = k0 + 1L;\n"
              << ind << "    sv.x = " << kvC("k0", mi) << " ? sv.x : " << kSoftNegInf
              << "; sv.y = " << kvC("k1", mi) << " ? sv.y : " << kSoftNegInf << ";\n";
        }
        os_ << ind << "    m1_tmx = max(m1_tmx, max(sv.x, sv.y));\n"
            << ind << "  }\n";
      }
      os_ << ind << "  m1_tmx = max(m1_tmx, simd_shuffle_xor(m1_tmx, 1)); m1_tmx = max(m1_tmx, simd_shuffle_xor(m1_tmx, 8));\n"
          << ind << "  const float m1_mnew = max(m1_m_" << ms << ", m1_tmx);\n"
          << ind << "  const float m1_alpha = fast::exp2(m1_m_" << ms << " - m1_mnew);\n";
      for (uint32_t di = 0; di < dT; ++di)
        os_ << ind << "  reinterpret_cast<thread float2&>(o_" << mi << "_" << di << ".thread_elements()) *= m1_alpha;\n";
      os_ << ind << "  float m1_trs = 0.0f;\n";
      for (uint32_t nj = 0; nj < nT; ++nj) {
        os_ << ind << "  { thread float2& sv = reinterpret_cast<thread float2&>(s_" << mi << "_" << nj << ".thread_elements());\n";
        if (fast) os_ << ind << "    sv = fast::exp2(sv - m1_mnew);\n";
        else os_ << ind << "    const long k0 = m1_kv0 + (long)(" << (nj * 8u) << " + m1_fc), k1 = k0 + 1L;\n"
                 << ind << "    sv.x = " << kvC("k0", mi) << " ? fast::exp2(sv.x - m1_mnew) : 0.0f; sv.y = " << kvC("k1", mi) << " ? fast::exp2(sv.y - m1_mnew) : 0.0f;\n";
        os_ << ind << "    m1_trs += sv.x + sv.y; }\n";
      }
      os_ << ind << "  m1_trs += simd_shuffle_xor(m1_trs, 1); m1_trs += simd_shuffle_xor(m1_trs, 8);\n"
          << ind << "  m1_l_" << ms << " = fma(m1_l_" << ms << ", m1_alpha, m1_trs); m1_m_" << ms << " = m1_mnew;\n"
          << ind << "}\n";
    }
    os_ << ind << "{ device const float* vp = m1_Vb + m1_kv0 * " << dVal << "L;\n";
    emitRegBLoadSgmm(ind + "  ", "o", "s", "vp", dVal, mT, dT, nT, false, false);
    os_ << ind << "}\n";
  }

  void emitSplitMDSpec(uint32_t dVal, uint32_t tileN, const std::string &ind) {
    uint32_t dT = dVal / 8u, nT = tileN / 8u, rps = p_.bm / p_.numSg, mT = rps / 8u;
    const std::string qSc = qScaleLit();
    emitLaneCoords(ind);
    os_ << ind << "const long m1_sg_q0 = m1_q0 + (long)(tenon_sgid * " << rps << "u); if (m1_sg_q0 >= m1_Lq) return;\n";
    for (uint32_t mi = 0; mi < mT; ++mi) {
      std::string ms = std::to_string(mi);
      for (uint32_t di = 0; di < dT; ++di) {
        os_ << ind << "simdgroup_float8x8 q_" << mi << "_" << di << ", o_" << mi << "_" << di
            << " = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_load(q_" << mi << "_" << di
            << ", m1_Qb + (m1_sg_q0 + " << (mi * 8u) << "L) * " << dVal << "L + " << (di * 8u) << "L, " << dVal << ");\n"
            << ind << "reinterpret_cast<thread float2&>(q_" << mi << "_" << di << ".thread_elements()) *= " << qSc << ";\n";
      }
      os_ << ind << "float m1_m_" << ms << " = " << kSoftNegInf << ", m1_l_" << ms << " = 0.0f;\n"
          << ind << "const long m1_qr_" << ms << " = m1_sg_q0 + (long)(" << (mi * 8u) << " + m1_fr);\n"
          << ind << "const long m1_kmax_" << ms << " = "
          << (p_.causal ? ("min(m1_Lkv, max(0L, m1_qr_" + ms + " + 1L + " + coffL() + "))") : "m1_Lkv")
          << ", m1_kmin_" << ms << " = "
          << (hasWindow() ? ("max(0L, m1_qr_" + ms + " - " + winL() + ")") : "0L")
          << "; (void)m1_qr_" << ms << "; (void)m1_kmin_" << ms << "; (void)m1_kmax_" << ms << ";\n";
    }
    os_ << ind << "const long m1_kv_start = "
        << (hasWindow() ? ("max(0L, (m1_sg_q0 - " + winL() + ") & ~7L)") : "0L")
        << ", m1_full_start = "
        << (hasWindow() ? ("max(0L, m1_sg_q0 + " + std::to_string(rps - 1u) + "L - " + winL() + ")") : "0L")
        << ";\n"
        << ind << "const long m1_kv_end = "
        << (p_.causal ? ("min(m1_Lkv, (min(m1_Lkv, max(0L, m1_sg_q0 + " + std::to_string(rps) + "L + " + coffL() + ")) + 7L) & ~7L)") : "m1_Lkv")
        << ", m1_full_end = "
        << (p_.causal ? ("min(m1_Lkv, max(0L, m1_sg_q0 + 1L + " + coffL() + "))") : "m1_Lkv")
        << "; (void)m1_full_start; (void)m1_full_end;\n"
        << ind << "long m1_kv0 = m1_kv_start;\n"
        << ind << "for (; m1_kv0 + " << tileN << "L <= m1_kv_end; m1_kv0 += " << tileN << "L) {\n";
    if (!p_.causal && !hasWindow()) emitDirectFwdStep(dVal, mT, nT, true, ind + "  ");
    else {
      os_ << ind << "  if (m1_kv0 >= m1_full_start && m1_kv0 + " << tileN << "L <= m1_full_end) {\n";
      emitDirectFwdStep(dVal, mT, nT, true, ind + "    ");
      os_ << ind << "  } else {\n";
      emitDirectFwdStep(dVal, mT, nT, false, ind + "    ");
      os_ << ind << "  }\n";
    }
    os_ << ind << "}\n" << ind << "for (; m1_kv0 < m1_kv_end; m1_kv0 += 8L) {\n";
    emitDirectFwdStep(dVal, mT, 1u, false, ind + "  ");
    os_ << ind << "}\n";
    for (uint32_t mi = 0; mi < mT; ++mi) {
      std::string ms = std::to_string(mi);
      os_ << ind << "{ const bool m1_ok = (m1_l_" << ms << " > 0.0f); const float m1_inv = m1_ok ? (1.0f / m1_l_" << ms << ") : 0.0f;\n";
      for (uint32_t di = 0; di < dT; ++di)
        os_ << ind << "  reinterpret_cast<thread float2&>(o_" << mi << "_" << di << ".thread_elements()) *= m1_inv; simdgroup_store(o_" << mi << "_" << di
            << ", m1_Ob + (m1_sg_q0 + " << (mi * 8u) << "L) * " << dVal << "L + " << (di * 8u) << "L, " << dVal << ");\n";
      if (p_.returnLse)
        os_ << ind << "  if (m1_fc == 0) m1_Lb[m1_qr_" << ms << "] = m1_ok ? (m1_m_" << ms << " * " << kLn2Str << " + log(m1_l_" << ms << ")) : as_type<float>(0xff800000u);\n";
      os_ << ind << "}\n";
    }
  }

  struct StagedStepCfg {
    uint32_t dVal = 64u, mT = 1u;
    bool fast = false;
    bool useU32 = false;
    bool useAlibiInt32 = false;
    bool kOnlyVDirect = false;
    bool rmF2Qk = false;
    bool gemmKPrefetch = false;
    bool bwdAlibiPskip = false;
    bool dropSoftcapShift = false;
  };

  void emitRmF2QkSgmm(const std::string &ind, const char *kShm, uint32_t kLd,
                      uint32_t mT, uint32_t kNT, uint32_t kDT) {
    auto ld = [&](uint32_t k, uint32_t j) -> std::string {
      uint32_t off = j * 8u * kLd + k * 8u;
      std::string o = off ? (" + " + std::to_string(off) + "u") : "";
      return "float2(" + std::string(kShm) + "[m1_k_rd0" + o + "], " +
             std::string(kShm) + "[m1_k_rd1" + o + "])";
    };
    os_ << ind << "{ float2 m1_kb_c = " << ld(0u, 0u) << ", m1_kb_n;\n";
    for (uint32_t k = 0; k < kDT; ++k) {
      for (uint32_t j = 0; j < kNT; ++j) {
        uint32_t nj = (j + 1u < kNT) ? (j + 1u) : 0u;
        uint32_t nk = (j + 1u < kNT) ? k : (k + 1u);
        if (nk < kDT) os_ << ind << "  m1_kb_n = " << ld(nk, nj) << ";\n";
        for (uint32_t i = 0; i < mT; ++i)
          os_ << ind << "  reinterpret_cast<thread float2&>(s_" << i << "_" << j
              << ".thread_elements()) = tenon_mma2_f32(reinterpret_cast<thread float2&>(q_"
              << i << "_" << k << ".thread_elements()), m1_kb_c, reinterpret_cast<thread float2&>(s_"
              << i << "_" << j << ".thread_elements()));\n";
        if (nk < kDT) os_ << ind << "  m1_kb_c = m1_kb_n;\n";
      }
    }
    os_ << ind << "}\n";
  }

  void emitDirectV16PvSgmm(const std::string &ind, uint32_t dVal, uint32_t mT,
                           uint32_t kNT, bool useU32) {
    const uint32_t kDT = dVal / 8u;
    const std::string lp = p_.vAl16 ? "*(device const float2*)(" : "float2(*(device const packed_float2*)(";
    const std::string ls = p_.vAl16 ? ")" : "))";
    const char *suf = useU32 ? "u" : "L";
    os_ << ind << "{ device const float* m1_vp = m1_Vb_raw + "
        << (useU32 ? ("m1_u_kv0 * " + std::to_string(dVal) + "u")
                   : ("m1_kv0 * " + std::to_string(dVal) + "L"))
        << ";\n";
    auto ld = [&](uint32_t k, uint32_t j) -> std::string {
      uint32_t off = k * 8u * dVal + j * 8u;
      std::string o = off ? (" + " + std::to_string(off) + suf) : "";
      return lp + "m1_vp" + o + ls;
    };
    os_ << ind << "  float2 m1_vb_c = " << ld(0u, 0u) << ", m1_vb_n;\n";
    for (uint32_t k = 0; k < kNT; ++k) {
      for (uint32_t j = 0; j < kDT; ++j) {
        uint32_t nj = (j + 1u < kDT) ? (j + 1u) : 0u;
        uint32_t nk = (j + 1u < kDT) ? k : (k + 1u);
        if (nk < kNT) os_ << ind << "  m1_vb_n = " << ld(nk, nj) << ";\n";
        for (uint32_t i = 0; i < mT; ++i)
          os_ << ind << "  reinterpret_cast<thread float2&>(o_" << i << "_" << j
              << ".thread_elements()) = tenon_mma2_f32(reinterpret_cast<thread float2&>(s_"
              << i << "_" << k << ".thread_elements()), m1_vb_c, reinterpret_cast<thread float2&>(o_"
              << i << "_" << j << ".thread_elements()));\n";
        if (nk < kNT) os_ << ind << "  m1_vb_c = m1_vb_n;\n";
      }
    }
    os_ << ind << "}\n";
  }

  void emitStageK16Direct(const std::string &ind, const char *kShm, uint32_t dVal,
                          const std::string &kvExpr, bool useU32) {
    constexpr uint32_t kStage = 16u;
    const uint32_t kLd = dVal + 4u, vpr = dVal / 4u;
    const uint32_t rowsPerStep = p_.tgThreads / vpr;
    const uint32_t per = kStage / rowsPerStep;
    const std::string lp = p_.kAl16 ? "*(device const float4*)(" : "float4(*(device const packed_float4*)(";
    const std::string ls = p_.kAl16 ? ")" : "))";
    const char *suf = useU32 ? "u" : "L";
    os_ << ind << "{ device const float* m1_sp = m1_Kb + (" << kvExpr << ") * "
        << dVal << suf << ";\n";
    for (uint32_t s = 0; s < per; ++s) {
      uint32_t shmStep = s * rowsPerStep * kLd;
      uint32_t devStep = s * rowsPerStep * dVal;
      std::string shmAddr = std::string(kShm) + " + m1_st_off" +
                            (shmStep ? (" + " + std::to_string(shmStep) + "u") : "");
      std::string devAddr = "m1_sp" + (devStep ? (" + " + std::to_string(devStep) + suf) : "");
      os_ << ind << "  *(threadgroup float4*)(" << shmAddr << ") = " << lp << devAddr << ls << ";\n";
    }
    os_ << ind << "}\n";
  }

  void emitStagedFwdStep(const StagedStepCfg &cfg, const std::string &ind) {
    constexpr uint32_t kStage = 16u, kNT = 2u;
    const uint32_t dVal = cfg.dVal, mT = cfg.mT;
    const uint32_t kDT = dVal / 8u, kLd = dVal + 4u, vpr = dVal / 4u;
    const uint32_t rowsPerStep = p_.tgThreads / vpr;
    const uint32_t per = kStage / rowsPerStep;
    const char *kShm = (dVal == 128u) ? "m1_shm_k" : "m1_k_shm";
    const char *vShm = (dVal == 128u) ? "m1_shm_v" : "m1_v_shm";
    const bool useU32 = cfg.useU32;
    const char *suf = useU32 ? "u" : "L";
    const std::string kLp = p_.kAl16 ? "*(device const float4*)(" : "float4(*(device const packed_float4*)(";
    const std::string kLs = p_.kAl16 ? ")" : "))";

    if (cfg.gemmKPrefetch) {
      os_ << ind << "{ const " << (useU32 ? "uint m1_nxt_kv = min(m1_u_kv0 + 16u, (uint)(m1_Lkv - 16L));"
                                          : "long m1_nxt_kv = min(m1_kv0 + 16L, m1_Lkv - 16L);")
          << "\n"
          << ind << "  device const float* m1_sp = m1_Kb + m1_nxt_kv * " << dVal << suf << ";\n";
      for (uint32_t s = 0; s < per; ++s) {
        uint32_t devStep = s * rowsPerStep * dVal;
        std::string devAddr = "m1_sp" + (devStep ? (" + " + std::to_string(devStep) + suf) : "");
        os_ << ind << "  m1_kr_" << s << " = " << kLp << devAddr << kLs << ";\n";
      }
      os_ << ind << "}\n";
    } else {
      auto emitStage16 = [&](const char *src, const char *dst, bool al16) {
        std::string lp = al16 ? "*(device const float4*)(" : "float4(*(device const packed_float4*)(";
        std::string ls = al16 ? ")" : "))";
        os_ << ind << "{ device const float* m1_sp = " << src << " + "
            << (useU32 ? ("m1_u_kv0 * " + std::to_string(dVal) + "u")
                       : ("m1_kv0 * " + std::to_string(dVal) + "L"))
            << ";\n";
        for (uint32_t s = 0; s < per; ++s) {
          uint32_t shmStep = s * rowsPerStep * kLd;
          uint32_t devStep = s * rowsPerStep * dVal;
          std::string shmAddr = std::string(dst) + " + m1_st_off" +
                                (shmStep ? (" + " + std::to_string(shmStep) + "u") : "");
          std::string devAddr = "m1_sp" + (devStep ? (" + " + std::to_string(devStep) + suf) : "");
          os_ << ind << "  *(threadgroup float4*)(" << shmAddr << ") = " << lp << devAddr << ls << ";\n";
        }
        os_ << ind << "}\n";
      };
      emitStage16("m1_Kb", kShm, p_.kAl16);
      if (!cfg.kOnlyVDirect) emitStage16("m1_Vb", vShm, p_.vAl16);
      os_ << ind << "threadgroup_barrier(mem_flags::mem_threadgroup);\n";
    }

    for (uint32_t mi = 0; mi < mT; ++mi)
      for (uint32_t nj = 0; nj < kNT; ++nj)
        os_ << ind << "simdgroup_float8x8 s_" << mi << "_" << nj << " = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n";
    if (cfg.rmF2Qk)
      emitRmF2QkSgmm(ind, kShm, kLd, mT, kNT, kDT);
    else
      emitRegBLoadSgmm(ind, "s", "q", kShm, kLd, mT, kNT, kDT, true, true);

    auto kvC = [&](const char *kv, uint32_t mi) {
      std::string ms = std::to_string(mi);
      std::string kminName = (useU32 ? "m1_u_kmin_" : "m1_kmin_") + ms;
      std::string kmaxName = (useU32 ? "m1_u_kmax_" : "m1_kmax_") + ms;
      if (hasWindow() && p_.causal) {
        std::string wlenName = (useU32 ? "m1_u_wlen_" : "m1_wlen_") + ms;
        if (useU32)
          return "((" + std::string(kv) + " - " + kminName + ") < " + wlenName + ")";
        return "((ulong)(" + std::string(kv) + " - " + kminName + ") < (ulong)" + wlenName + ")";
      }
      if (hasWindow())
        return "(" + std::string(kv) + " >= " + kminName + ")";
      return "(" + std::string(kv) + " < " + kmaxName + ")";
    };

    if (cfg.bwdAlibiPskip) {
      // Backwards ALiBi traversal reaches peak scores on early tiles, enabling
      // FP32-exact tile pruning (2^-26 < 1.5e-8 per key). When softcap is
      // active, strict monotonicity lets max(f(u)) hoist to f(max(u)) so pruned
      // tiles also skip all per-element softcap SFU evaluations.
      if (hasSoftcap()) {
        const std::string neg2Cap = negTwoCapLog2Lit();
        os_ << ind << "{ float m1_umx = " << kSoftNegInf << ";\n";
        for (uint32_t nj = 0; nj < kNT; ++nj) {
          std::string abE = (nj == 0u) ? "m1_ab_0" : "(m1_ab_0 + float2(8.0f * m1_alibi_c))";
          os_ << ind << "  { thread float2& sv = reinterpret_cast<thread float2&>(s_0_" << nj << ".thread_elements());\n"
              << ind << "    sv = sv + " << abE << ";\n";
          if (!cfg.fast) {
            if (useU32)
              os_ << ind << "    const uint k0 = m1_u_kv0 + (" << (nj * 8u) << "u + (uint)m1_fc), k1 = k0 + 1u;\n";
            else
              os_ << ind << "    const long k0 = m1_kv0 + (long)(" << (nj * 8u) << " + m1_fc), k1 = k0 + 1L;\n";
            os_ << ind << "    sv.x = " << kvC("k0", 0u) << " ? sv.x : " << kSoftNegInf
                << "; sv.y = " << kvC("k1", 0u) << " ? sv.y : " << kSoftNegInf << ";\n";
          }
          os_ << ind << "    m1_umx = max(m1_umx, max(sv.x, sv.y)); }\n";
        }
        os_ << ind << "  m1_umx = max(m1_umx, simd_shuffle_xor(m1_umx, 1)); m1_umx = max(m1_umx, simd_shuffle_xor(m1_umx, 8));\n";
        if (!cfg.fast)
          os_ << ind << "  const float m1_tmx = (m1_umx > -1e29f) ? fast::divide(" << neg2Cap
              << ", fast::exp2(min(m1_umx, 25.0f)) + 1.0f) : " << kSoftNegInf << ";\n";
        else
          os_ << ind << "  const float m1_tmx = fast::divide(" << neg2Cap
              << ", fast::exp2(min(m1_umx, 25.0f)) + 1.0f);\n";
        os_ << ind << "  if (simd_any(" << (!cfg.fast ? "m1_tmx > -1e29f && " : "")
            << "m1_tmx >= m1_m_0 - 26.0f)) {\n"
            << ind << "    const float m1_mnew = max(m1_m_0, m1_tmx);\n"
            << ind << "    const float m1_alpha = fast::exp2(m1_m_0 - m1_mnew);\n";
        for (uint32_t di = 0; di < kDT; ++di)
          os_ << ind << "    reinterpret_cast<thread float2&>(o_0_" << di << ".thread_elements()) *= m1_alpha;\n";
        os_ << ind << "    float m1_trs = 0.0f;\n";
        for (uint32_t nj = 0; nj < kNT; ++nj) {
          os_ << ind << "    { thread float2& sv = reinterpret_cast<thread float2&>(s_0_" << nj << ".thread_elements());\n"
              << ind << "      const float2 m1_sc = fast::divide(float2(" << neg2Cap
              << "), fast::exp2(min(sv, float2(25.0f))) + 1.0f);\n";
          if (cfg.fast) {
            os_ << ind << "      sv = fast::exp2(m1_sc - m1_mnew);\n";
          } else {
            if (useU32)
              os_ << ind << "      const uint k0 = m1_u_kv0 + (" << (nj * 8u) << "u + (uint)m1_fc), k1 = k0 + 1u;\n";
            else
              os_ << ind << "      const long k0 = m1_kv0 + (long)(" << (nj * 8u) << " + m1_fc), k1 = k0 + 1L;\n";
            os_ << ind << "      sv.x = " << kvC("k0", 0u) << " ? fast::exp2(m1_sc.x - m1_mnew) : 0.0f; sv.y = "
                << kvC("k1", 0u) << " ? fast::exp2(m1_sc.y - m1_mnew) : 0.0f;\n";
          }
          os_ << ind << "      m1_trs += sv.x + sv.y; }\n";
        }
        os_ << ind << "    m1_trs += simd_shuffle_xor(m1_trs, 1); m1_trs += simd_shuffle_xor(m1_trs, 8);\n"
            << ind << "    m1_l_0 = fma(m1_l_0, m1_alpha, m1_trs); m1_m_0 = m1_mnew;\n";
        if (cfg.kOnlyVDirect)
          emitDirectV16PvSgmm(ind + "    ", dVal, 1u, kNT, useU32);
        else
          emitRegBLoadSgmm(ind + "    ", "o", "s", vShm, kLd, 1u, kDT, kNT, false, true);
        os_ << ind << "  }\n"
            << ind << "}\n";
      } else {
        os_ << ind << "{ float m1_tmx = " << kSoftNegInf << ";\n";
        for (uint32_t nj = 0; nj < kNT; ++nj) {
          std::string abE = (nj == 0u) ? "m1_ab_0" : "(m1_ab_0 + float2(8.0f * m1_alibi_c))";
          os_ << ind << "  { thread float2& sv = reinterpret_cast<thread float2&>(s_0_" << nj << ".thread_elements());\n"
              << ind << "    sv = sv + " << abE << ";\n";
          if (!cfg.fast) {
            if (useU32)
              os_ << ind << "    const uint k0 = m1_u_kv0 + (" << (nj * 8u) << "u + (uint)m1_fc), k1 = k0 + 1u;\n";
            else
              os_ << ind << "    const long k0 = m1_kv0 + (long)(" << (nj * 8u) << " + m1_fc), k1 = k0 + 1L;\n";
            os_ << ind << "    sv.x = " << kvC("k0", 0u) << " ? sv.x : " << kSoftNegInf
                << "; sv.y = " << kvC("k1", 0u) << " ? sv.y : " << kSoftNegInf << ";\n";
          }
          os_ << ind << "    m1_tmx = max(m1_tmx, max(sv.x, sv.y)); }\n";
        }
        os_ << ind << "  m1_tmx = max(m1_tmx, simd_shuffle_xor(m1_tmx, 1)); m1_tmx = max(m1_tmx, simd_shuffle_xor(m1_tmx, 8));\n"
            << ind << "  if (simd_any(" << (!cfg.fast ? "m1_tmx > -1e29f && " : "")
            << "m1_tmx >= m1_m_0 - 26.0f)) {\n"
            << ind << "    const float m1_mnew = max(m1_m_0, m1_tmx);\n"
            << ind << "    const float m1_alpha = fast::exp2(m1_m_0 - m1_mnew);\n";
        for (uint32_t di = 0; di < kDT; ++di)
          os_ << ind << "    reinterpret_cast<thread float2&>(o_0_" << di << ".thread_elements()) *= m1_alpha;\n";
        os_ << ind << "    float m1_trs = 0.0f;\n";
        for (uint32_t nj = 0; nj < kNT; ++nj) {
          os_ << ind << "    { thread float2& sv = reinterpret_cast<thread float2&>(s_0_" << nj << ".thread_elements());\n";
          if (cfg.fast) {
            os_ << ind << "      sv = fast::exp2(sv - m1_mnew);\n";
          } else {
            if (useU32)
              os_ << ind << "      const uint k0 = m1_u_kv0 + (" << (nj * 8u) << "u + (uint)m1_fc), k1 = k0 + 1u;\n";
            else
              os_ << ind << "      const long k0 = m1_kv0 + (long)(" << (nj * 8u) << " + m1_fc), k1 = k0 + 1L;\n";
            os_ << ind << "      sv.x = " << kvC("k0", 0u) << " ? fast::exp2(sv.x - m1_mnew) : 0.0f; sv.y = "
                << kvC("k1", 0u) << " ? fast::exp2(sv.y - m1_mnew) : 0.0f;\n";
          }
          os_ << ind << "      m1_trs += sv.x + sv.y; }\n";
        }
        os_ << ind << "    m1_trs += simd_shuffle_xor(m1_trs, 1); m1_trs += simd_shuffle_xor(m1_trs, 8);\n"
            << ind << "    m1_l_0 = fma(m1_l_0, m1_alpha, m1_trs); m1_m_0 = m1_mnew;\n";
        if (cfg.kOnlyVDirect)
          emitDirectV16PvSgmm(ind + "    ", dVal, 1u, kNT, useU32);
        else
          emitRegBLoadSgmm(ind + "    ", "o", "s", vShm, kLd, 1u, kDT, kNT, false, true);
        os_ << ind << "  }\n"
            << ind << "}\n";
      }
      os_ << ind << "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
          << ind << "m1_ab_0 -= m1_ab_step;\n";
      return;
    }

    for (uint32_t mi = 0; mi < mT; ++mi) {
      std::string ms = std::to_string(mi);
      os_ << ind << "{ float m1_tmx = " << kSoftNegInf << ";\n";
      if (p_.hasAlibi) {
        if (cfg.useAlibiInt32)
          os_ << ind << "  const float m1_d0 = float((int)m1_u_kv0 + m1_fc_mqr_" << ms << ");\n";
        else
          os_ << ind << "  const float m1_d0 = float(" << (useU32 ? "(long)m1_u_kv0" : "m1_kv0")
              << " + (long)m1_fc - m1_qr_" << ms << ");\n";
      }
      for (uint32_t nj = 0; nj < kNT; ++nj) {
        os_ << ind << "  { thread float2& sv = reinterpret_cast<thread float2&>(s_" << mi << "_" << nj << ".thread_elements());\n";
        emitScoreTransform(ind + "    ", nj, "m1_d0", "m1_alibi_c", cfg.dropSoftcapShift);
        if (!cfg.fast) {
          if (useU32)
            os_ << ind << "    const uint k0 = m1_u_kv0 + (" << (nj * 8u) << "u + (uint)m1_fc), k1 = k0 + 1u;\n";
          else
            os_ << ind << "    const long k0 = m1_kv0 + (long)(" << (nj * 8u) << " + m1_fc), k1 = k0 + 1L;\n";
          os_ << ind << "    sv.x = " << kvC("k0", mi) << " ? sv.x : " << kSoftNegInf
              << "; sv.y = " << kvC("k1", mi) << " ? sv.y : " << kSoftNegInf << ";\n";
        }
        os_ << ind << "    m1_tmx = max(m1_tmx, max(sv.x, sv.y));\n"
            << ind << "  }\n";
      }
      os_ << ind << "  m1_tmx = max(m1_tmx, simd_shuffle_xor(m1_tmx, 1)); m1_tmx = max(m1_tmx, simd_shuffle_xor(m1_tmx, 8));\n"
          << ind << "  const float m1_mnew = max(m1_m_" << ms << ", m1_tmx);\n"
          << ind << "  const float m1_alpha = fast::exp2(m1_m_" << ms << " - m1_mnew);\n";
      for (uint32_t di = 0; di < kDT; ++di)
        os_ << ind << "  reinterpret_cast<thread float2&>(o_" << mi << "_" << di << ".thread_elements()) *= m1_alpha;\n";
      os_ << ind << "  float m1_trs = 0.0f;\n";
      for (uint32_t nj = 0; nj < kNT; ++nj) {
        os_ << ind << "  { thread float2& sv = reinterpret_cast<thread float2&>(s_" << mi << "_" << nj << ".thread_elements());\n";
        if (cfg.fast) {
          os_ << ind << "    sv = fast::exp2(sv - m1_mnew);\n";
        } else {
          if (useU32)
            os_ << ind << "    const uint k0 = m1_u_kv0 + (" << (nj * 8u) << "u + (uint)m1_fc), k1 = k0 + 1u;\n";
          else
            os_ << ind << "    const long k0 = m1_kv0 + (long)(" << (nj * 8u) << " + m1_fc), k1 = k0 + 1L;\n";
          os_ << ind << "    sv.x = " << kvC("k0", mi) << " ? fast::exp2(sv.x - m1_mnew) : 0.0f; sv.y = "
              << kvC("k1", mi) << " ? fast::exp2(sv.y - m1_mnew) : 0.0f;\n";
        }
        os_ << ind << "    m1_trs += sv.x + sv.y; }\n";
      }
      os_ << ind << "  m1_trs += simd_shuffle_xor(m1_trs, 1); m1_trs += simd_shuffle_xor(m1_trs, 8);\n"
          << ind << "  m1_l_" << ms << " = fma(m1_l_" << ms << ", m1_alpha, m1_trs); m1_m_" << ms << " = m1_mnew;\n"
          << ind << "}\n";
    }
    if (cfg.kOnlyVDirect)
      emitDirectV16PvSgmm(ind, dVal, mT, kNT, useU32);
    else
      emitRegBLoadSgmm(ind, "o", "s", vShm, kLd, mT, kDT, kNT, false, true);

    if (cfg.gemmKPrefetch) {
      os_ << ind << "threadgroup_barrier(mem_flags::mem_threadgroup);\n";
      for (uint32_t s = 0; s < per; ++s) {
        uint32_t shmStep = s * rowsPerStep * kLd;
        std::string shmAddr = std::string(kShm) + " + m1_st_off" +
                              (shmStep ? (" + " + std::to_string(shmStep) + "u") : "");
        os_ << ind << "*(threadgroup float4*)(" << shmAddr << ") = m1_kr_" << s << ";\n";
      }
      os_ << ind << "threadgroup_barrier(mem_flags::mem_threadgroup);\n";
    } else {
      os_ << ind << "threadgroup_barrier(mem_flags::mem_threadgroup);\n";
    }
  }

  void emitStagedSplitM(uint32_t dVal, const std::string &ind) {
    const uint32_t dT = dVal / 8u, rps = p_.bm / p_.numSg, mT = rps / 8u;
    const uint32_t kLd = dVal + 4u, shmHalf = 16u * kLd;
    const uint32_t vpr = dVal / 4u, vprShift = (dVal == 128u) ? 5u : 4u, vprMask = vpr - 1u;
    const uint32_t rowsPerStep = p_.tgThreads / vpr, per = 16u / rowsPerStep;
    const char *kShm = (dVal == 128u) ? "m1_shm_k" : "m1_k_shm";
    const char *vShm = (dVal == 128u) ? "m1_shm_v" : "m1_v_shm";
    const uint32_t gPack = gqaPackSize();
    const bool useU32 = (p_.kIdx32 && p_.vIdx32);
    const bool useAlibiInt32 = (useU32 && p_.qIdx32);
    const bool needMask = (p_.causal || hasWindow());
    const bool kOnlyVDirect = (dVal == 64u) && useKOnlyFwd64();
    const bool rmF2Qk = kOnlyVDirect && (mT >= 2u);
    const bool bwdAlibiPskip = (dVal == 64u) && p_.hasAlibi && (mT == 1u) && needMask;
    const bool gemmKPrefetch = kOnlyVDirect && (mT >= 2u) && (per <= 2u) && !bwdAlibiPskip;
    const bool useF2Qo = (dVal == 64u) && (mT == 1u) && (p_.numSg <= 2u) && p_.qAl16 && p_.oAl16;
    const bool dropSoftcapShift = (dVal == 64u) && hasSoftcap();
    const bool needCoords = (needMask || p_.hasAlibi || p_.returnLse || kOnlyVDirect || useF2Qo);
    const std::string qSc = qScaleLit();

    if (needCoords) emitLaneCoords(ind);
    os_ << ind << "threadgroup float* " << kShm << " = m1_shm;\n";
    if (!kOnlyVDirect)
      os_ << ind << "threadgroup float* " << vShm << " = m1_shm + " << shmHalf << "u;\n";

    if (gPack > 1u) {
      const uint32_t bqEff = p_.bm / gPack;
      const uint32_t sgsPerHead = p_.numSg / gPack;
      std::string headExpr = (sgsPerHead == 1u)
                                 ? "(long)tenon_sgid"
                                 : ("(long)(tenon_sgid / " + std::to_string(sgsPerHead) + "u)");
      std::string sgRowOff =
          (sgsPerHead == 1u)
              ? ""
              : (" + (long)((tenon_sgid % " + std::to_string(sgsPerHead) + "u) * " +
                 std::to_string(rps) + "u)");
      os_ << ind << "long m1_bh_q, m1_bh_kv, m1_tg_q0, m1_tg_q_end, m1_sg_q0;\n";
      if (p_.hasAlibi) os_ << ind << "float m1_alibi_c;\n";
      os_ << ind << "{\n"
          << ind << "  const long m1_Hq = " << p_.hqExpr << ";\n"
          << ind << "  if (m1_Hq > 0L && (m1_Hq % " << p_.kvGroupSize << "L) == 0L && (m1_BH & "
          << (gPack - 1u) << "L) == 0L && (long)tenon_npg.x >= m1_num_qblk && (long)tenon_npg.y >= m1_BH) {\n"
          << ind << "    const long m1_lin = m1_bh * m1_num_qblk + (long)tenon_gid.x;\n"
          << ind << "    const long m1_nq_eff = m1_num_qblk * " << gPack << "L;\n";
      if (p_.causal && !hasWindow()) {
        // Block-2 causal wave swizzle pairs adjacent Q-tiles per KV group for
        // L2/SLC reuse while dispatching longest causal tiles first across all groups.
        os_ << ind << "    const long m1_n_grp = m1_BH / " << gPack << "L;\n"
            << ind << "    const long m1_blk_sz = m1_n_grp * 2L;\n"
            << ind << "    const long m1_qb_chunk = m1_lin / m1_blk_sz, m1_rem = m1_lin % m1_blk_sz;\n"
            << ind << "    const long m1_grp = m1_rem / 2L, m1_qblk_r = m1_qb_chunk * 2L + (m1_rem % 2L);\n"
            << ind << "    const long m1_qblk = m1_nq_eff - 1L - m1_qblk_r;\n";
      } else {
        os_ << ind << "    const long m1_grp = m1_lin / m1_nq_eff, m1_qblk_r = m1_lin % m1_nq_eff;\n"
            << ind << "    const long m1_qblk = " << (p_.causal ? "(m1_nq_eff - 1L - m1_qblk_r)" : "m1_qblk_r") << ";\n";
      }
      os_ << ind << "    const long m1_bh0 = m1_grp * " << gPack << "L;\n"
          << ind << "    m1_bh_q = m1_bh0 + " << headExpr << ";\n"
          << ind << "    m1_bh_kv = m1_bh0 / " << p_.kvGroupSize << "L;\n"
          << ind << "    m1_tg_q0 = m1_qblk * " << bqEff << "L;\n"
          << ind << "    m1_tg_q_end = m1_tg_q0 + " << bqEff << "L;\n"
          << ind << "    m1_sg_q0 = m1_tg_q0" << sgRowOff << ";\n"
          << ind << "  } else {\n"
          << ind << "    m1_bh_q = m1_bh;\n"
          << ind << "    m1_bh_kv = (m1_bh / m1_Hq) * (m1_Hq / " << p_.kvGroupSize << "L) + ((m1_bh % m1_Hq) / " << p_.kvGroupSize << "L);\n"
          << ind << "    m1_tg_q0 = m1_q0;\n"
          << ind << "    m1_tg_q_end = m1_q0 + " << p_.bm << "L;\n"
          << ind << "    m1_sg_q0 = m1_q0 + (long)(tenon_sgid * " << rps << "u);\n"
          << ind << "  }\n";
      if (p_.hasAlibi)
        os_ << ind << "  m1_alibi_c = (float)" << p_.alibiName << "[m1_bh_q % m1_Hq] * " << alibiFactorLit() << ";\n";
      os_ << ind << "}\n";
    } else if (p_.kvGroupSize > 1) {
      os_ << ind << "const long m1_bh_q = m1_bh, m1_tg_q0 = m1_q0, m1_tg_q_end = m1_q0 + " << p_.bm << "L;\n"
          << ind << "const long m1_sg_q0 = m1_q0 + (long)(tenon_sgid * " << rps << "u);\n"
          << ind << "long m1_bh_kv;\n";
      if (p_.hasAlibi) os_ << ind << "float m1_alibi_c;\n";
      os_ << ind << "{ const long m1_Hq = " << p_.hqExpr << ", m1_b = m1_bh / m1_Hq, m1_hq = m1_bh % m1_Hq;\n"
          << ind << "  m1_bh_kv = m1_b * (m1_Hq / " << p_.kvGroupSize << "L) + (m1_hq / " << p_.kvGroupSize << "L);\n";
      if (p_.hasAlibi)
        os_ << ind << "  m1_alibi_c = (float)" << p_.alibiName << "[m1_hq] * " << alibiFactorLit() << ";\n";
      os_ << ind << "}\n";
    } else {
      os_ << ind << "const long m1_bh_q = m1_bh, m1_bh_kv = m1_bh, m1_tg_q0 = m1_q0, m1_tg_q_end = m1_q0 + " << p_.bm << "L;\n"
          << ind << "const long m1_sg_q0 = m1_q0 + (long)(tenon_sgid * " << rps << "u);\n";
      if (p_.hasAlibi)
        os_ << ind << "const long m1_alibi_h = " << p_.alibiHeadsExpr << ";\n"
            << ind << "const float m1_alibi_c = (float)" << p_.alibiName
            << "[(m1_alibi_h > 0L) ? (m1_bh % m1_alibi_h) : m1_bh] * " << alibiFactorLit() << ";\n";
    }

    os_ << ind << "const uint m1_st_r = tenon_tid >> " << vprShift << "u, m1_st_c = (tenon_tid & " << vprMask << "u) << 2u;\n"
        << ind << "const uint m1_st_off = m1_st_r * " << kLd << "u + m1_st_c;\n";
    if (rmF2Qk)
      os_ << ind << "const uint m1_k_rd0 = (uint)m1_fc * " << kLd << "u + (uint)m1_fr, m1_k_rd1 = m1_k_rd0 + " << kLd << "u;\n";
    os_ << ind << "device const float* m1_Kb = " << p_.kName << " + m1_bh_kv * (m1_Lkv * " << dVal
        << "L) + (long)(m1_st_r * " << dVal << "u + m1_st_c);\n";
    if (kOnlyVDirect)
      os_ << ind << "device const float* m1_Vb_raw = " << p_.vName << " + m1_bh_kv * (m1_Lkv * " << dVal
          << "L) + (long)((uint)m1_fr * " << dVal << "u + (uint)m1_fc);\n";
    else
      os_ << ind << "device const float* m1_Vb = " << p_.vName << " + m1_bh_kv * (m1_Lkv * " << dVal
          << "L) + (long)(m1_st_r * " << dVal << "u + m1_st_c);\n";
    os_ << ind << "device float* m1_Ob = " << p_.outName << " + (m1_bh_q * m1_Lq + m1_sg_q0) * " << dVal << "L;\n";
    if (p_.returnLse)
      os_ << ind << "device float* m1_Lb = " << p_.lseName << " + m1_bh_q * m1_Lq + m1_sg_q0 + (long)m1_fr;\n";

    for (uint32_t mi = 0; mi < mT; ++mi)
      for (uint32_t di = 0; di < dT; ++di)
        os_ << ind << "simdgroup_float8x8 q_" << mi << "_" << di << ", o_" << mi << "_" << di
            << " = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n";
    os_ << ind << "{ device const float* m1_Qb = " << p_.qName << " + (m1_bh_q * m1_Lq + m1_sg_q0) * " << dVal << "L;\n";
    if (useF2Qo) {
      for (uint32_t di = 0; di < dT; ++di)
        os_ << ind << "  reinterpret_cast<thread float2&>(q_0_" << di
            << ".thread_elements()) = (*(device const float2*)(m1_Qb + (long)m1_fr * " << dVal
            << "L + (long)(" << (di * 8u) << " + m1_fc))) * " << qSc << ";\n";
    } else {
      for (uint32_t mi = 0; mi < mT; ++mi)
        for (uint32_t di = 0; di < dT; ++di) {
          uint32_t qOff = mi * 8u * dVal + di * 8u;
          os_ << ind << "  simdgroup_load(q_" << mi << "_" << di << ", m1_Qb"
              << (qOff ? (" + " + std::to_string(qOff) + "L") : "") << ", " << dVal << ");\n"
              << ind << "  reinterpret_cast<thread float2&>(q_" << mi << "_" << di << ".thread_elements()) *= " << qSc << ";\n";
        }
    }
    os_ << ind << "}\n";

    for (uint32_t mi = 0; mi < mT; ++mi) {
      std::string ms = std::to_string(mi);
      os_ << ind << "float m1_m_" << ms << " = " << kSoftNegInf << ", m1_l_" << ms << " = 0.0f;\n";
      if (needMask || p_.hasAlibi) {
        std::string qrExpr = "m1_sg_q0 + (long)(" + std::to_string(mi * 8u) + " + m1_fr)";
        if (p_.hasAlibi && !useAlibiInt32)
          os_ << ind << "const long m1_qr_" << ms << " = " << qrExpr << ";\n";
        else
          os_ << ind << "const long m1_qr_tmp_" << ms << " = " << qrExpr << ";\n";
        std::string qrV = (p_.hasAlibi && !useAlibiInt32) ? ("m1_qr_" + ms) : ("m1_qr_tmp_" + ms);
        if (p_.causal) {
          std::string kmE = "min(m1_Lkv, max(0L, " + qrV + " + 1L + " + coffL() + "))";
          if (useU32) os_ << ind << "const uint m1_u_kmax_" << ms << " = (uint)" << kmE << ";\n";
          else os_ << ind << "const long m1_kmax_" << ms << " = " << kmE << ";\n";
        }
        if (hasWindow()) {
          std::string knE = "max(0L, " + qrV + " - " + winL() + ")";
          if (useU32) os_ << ind << "const uint m1_u_kmin_" << ms << " = (uint)min(m1_Lkv, " << knE << ");\n";
          else os_ << ind << "const long m1_kmin_" << ms << " = " << knE << ";\n";
        }
        if (hasWindow() && p_.causal) {
          if (useU32)
            os_ << ind << "const uint m1_u_wlen_" << ms << " = (m1_u_kmax_" << ms
                << " > m1_u_kmin_" << ms << ") ? (m1_u_kmax_" << ms << " - m1_u_kmin_" << ms << ") : 0u;\n";
          else
            os_ << ind << "const long m1_wlen_" << ms << " = max(0L, m1_kmax_" << ms
                << " - m1_kmin_" << ms << ");\n";
        }
        if (p_.hasAlibi && useAlibiInt32)
          os_ << ind << "const int m1_fc_mqr_" << ms << " = m1_fc - (int)" << qrV << ";\n";
      }
    }

    StagedStepCfg baseCfg{dVal, mT, true, useU32, useAlibiInt32, kOnlyVDirect,
                          rmF2Qk, gemmKPrefetch, bwdAlibiPskip, dropSoftcapShift};
    auto runStep = [&](bool isFast, const std::string &si) {
      StagedStepCfg c = baseCfg;
      c.fast = isFast;
      emitStagedFwdStep(c, si);
    };

    if (gemmKPrefetch) {
      for (uint32_t s = 0; s < per; ++s)
        os_ << ind << "float4 m1_kr_" << s << "; (void)m1_kr_" << s << ";\n";
    }

    if (!needMask) {
      os_ << ind << "(void)m1_tg_q0; (void)m1_tg_q_end;\n";
      if (gemmKPrefetch) {
        emitStageK16Direct(ind, kShm, dVal, useU32 ? "0u" : "0L", useU32);
        os_ << ind << "threadgroup_barrier(mem_flags::mem_threadgroup);\n";
      }
      if (useU32) {
        os_ << ind << "const uint m1_u_fe = (uint)m1_Lkv;\n"
            << ind << "for (uint m1_u_kv0 = 0u; m1_u_kv0 + 16u <= m1_u_fe; m1_u_kv0 += 16u) {\n";
        runStep(true, ind + "  ");
        os_ << ind << "}\n";
      } else {
        os_ << ind << "for (long m1_kv0 = 0L; m1_kv0 + 16L <= m1_Lkv; m1_kv0 += 16L) {\n";
        runStep(true, ind + "  ");
        os_ << ind << "}\n";
      }
    } else if (bwdAlibiPskip) {
      const char *iTy = useU32 ? "int" : "long";
      const char *iv = "m1_kv_i";
      const char *stepS = useU32 ? "16" : "16L";
      const char *mask15 = useU32 ? "~15" : "~15L";
      const char *oneS = useU32 ? "1" : "1L";
      auto castI = [&](const std::string &e) { return useU32 ? ("(int)" + e) : e; };
      std::string ksE = hasWindow() ? ("min(m1_Lkv, max(0L, (m1_tg_q0 - " + winL() + ") & ~15L))") : "0L";
      std::string feE = p_.causal ? ("min(m1_Lkv, max(0L, m1_tg_q0 + 1L + " + coffL() + "))") : "m1_Lkv";
      std::string keE = p_.causal ? ("min(m1_Lkv, max(0L, m1_tg_q_end + " + coffL() + "))") : "m1_Lkv";
      std::string fsE = hasWindow() ? ("min(m1_Lkv, max(0L, m1_tg_q_end - 1L - " + winL() + "))") : "0L";
      os_ << ind << "const " << iTy << " m1_ks_i = " << castI(ksE)
          << ", m1_ke_i = " << castI(keE) << ";\n";
      if (p_.causal)
        os_ << ind << "const " << iTy << " m1_fe_i = " << castI(feE) << ";\n";
      if (hasWindow())
        os_ << ind << "const " << iTy << " m1_fs_i = " << castI(fsE) << ";\n";
      os_ << ind << iTy << " " << iv << " = (m1_ke_i - " << oneS << ") & " << mask15 << ";\n";
      std::string d0Init = useAlibiInt32
                               ? ("float(" + std::string(iv) + " + m1_fc_mqr_0)")
                               : ("float(" + std::string(useU32 ? "(long)m1_kv_i" : "m1_kv_i") + " + (long)m1_fc - m1_qr_0)");
      std::string d1Init = useAlibiInt32
                               ? ("float(" + std::string(iv) + " + m1_fc_mqr_0 + 1)")
                               : ("float(" + std::string(useU32 ? "(long)m1_kv_i" : "m1_kv_i") + " + (long)(m1_fc + 1) - m1_qr_0)");
      os_ << ind << "float2 m1_ab_0 = float2(m1_alibi_c * " << d0Init << ", m1_alibi_c * " << d1Init << ");\n"
          << ind << "const float2 m1_ab_step = float2(16.0f * m1_alibi_c);\n";
      auto emitBwdBody = [&](bool isFast) {
        if (useU32) os_ << ind << "  const uint m1_u_kv0 = (uint)m1_kv_i;\n";
        else os_ << ind << "  const long m1_kv0 = m1_kv_i;\n";
        runStep(isFast, ind + "  ");
      };
      if (p_.causal) {
        os_ << ind << "for (; " << iv << " >= m1_ks_i && " << iv << " + " << stepS
            << " > m1_fe_i; " << iv << " -= " << stepS << ") {\n";
        emitBwdBody(false);
        os_ << ind << "}\n";
      }
      if (hasWindow()) {
        os_ << ind << "for (; " << iv << " >= m1_fs_i && " << iv << " >= m1_ks_i; "
            << iv << " -= " << stepS << ") {\n";
        emitBwdBody(true);
        os_ << ind << "}\n"
            << ind << "for (; " << iv << " >= m1_ks_i; " << iv << " -= " << stepS << ") {\n";
        emitBwdBody(false);
        os_ << ind << "}\n";
      } else {
        os_ << ind << "for (; " << iv << " >= m1_ks_i; " << iv << " -= " << stepS << ") {\n";
        emitBwdBody(true);
        os_ << ind << "}\n";
      }
    } else {
      auto emitStageLoop = [&](bool u32) {
        const char *iTy = u32 ? "uint" : "long";
        const char *iv = u32 ? "m1_u_kv0" : "m1_kv0";
        const char *feV = u32 ? "m1_u_fe" : "m1_tg_fe";
        const char *keV = u32 ? "m1_u_ke" : "m1_tg_ke";
        const char *fsV = u32 ? "m1_u_fs" : "m1_tg_fs";
        const char *stepS = u32 ? "16u" : "16L";
        auto wrapCast = [&](const std::string &e) {
          return u32 ? ("(uint)" + e) : e;
        };
        std::string ksE =
            hasWindow()
                ? (u32 ? ("min(m1_Lkv, max(0L, (m1_tg_q0 - " + winL() + ") & ~15L))")
                       : ("max(0L, (m1_tg_q0 - " + winL() + ") & ~15L)"))
                : "0L";
        std::string feE = p_.causal
                              ? ("min(m1_Lkv, max(0L, m1_tg_q0 + 1L + " + coffL() + "))")
                              : "m1_Lkv";
        std::string keE = p_.causal
                              ? ("min(m1_Lkv, max(0L, m1_tg_q_end + " + coffL() + "))")
                              : "m1_Lkv";
        os_ << ind << iTy << " " << iv << " = " << wrapCast(ksE) << ";\n"
            << ind << "const " << iTy << " " << feV << " = " << wrapCast(feE) << ", "
            << keV << " = " << wrapCast(keE) << ";\n";
        std::string li = ind;
        if (gemmKPrefetch) {
          os_ << ind << "if (" << iv << " < " << keV << ") {\n";
          li = ind + "  ";
          emitStageK16Direct(li, kShm, dVal, iv, u32);
          os_ << li << "threadgroup_barrier(mem_flags::mem_threadgroup);\n";
        }
        if (hasWindow()) {
          std::string fsRaw = u32
              ? ("min(m1_Lkv, max(0L, m1_tg_q_end - 1L - " + winL() + "))")
              : ("max(0L, m1_tg_q_end - 1L - " + winL() + ")");
          os_ << li << "const " << iTy << " " << fsV << " = " << wrapCast(fsRaw) << ";\n"
              << li << "for (; " << iv << " < " << keV << " && " << iv << " < " << fsV
              << "; " << iv << " += " << stepS << ") {\n";
          runStep(false, li + "  ");
          os_ << li << "}\n";
        }
        os_ << li << "for (; " << iv << " + " << stepS << " <= " << feV << "; "
            << iv << " += " << stepS << ") {\n";
        runStep(true, li + "  ");
        os_ << li << "}\n";
        if (p_.causal) {
          os_ << li << "for (; " << iv << " < " << keV << "; " << iv << " += " << stepS << ") {\n";
          runStep(false, li + "  ");
          os_ << li << "}\n";
        }
        if (gemmKPrefetch) os_ << ind << "}\n";
      };
      emitStageLoop(useU32);
    }

    for (uint32_t mi = 0; mi < mT; ++mi) {
      std::string ms = std::to_string(mi);
      os_ << ind << "{ const bool m1_ok = (m1_l_" << ms << " > 0.0f); const float m1_inv = m1_ok ? (1.0f / m1_l_" << ms << ") : 0.0f;\n";
      if (useF2Qo) {
        for (uint32_t di = 0; di < dT; ++di)
          os_ << ind << "  *(device float2*)(m1_Ob + (long)m1_fr * " << dVal << "L + (long)("
              << (di * 8u) << " + m1_fc)) = reinterpret_cast<thread float2&>(o_0_" << di
              << ".thread_elements()) * m1_inv;\n";
      } else {
        for (uint32_t di = 0; di < dT; ++di) {
          uint32_t oOff = mi * 8u * dVal + di * 8u;
          os_ << ind << "  reinterpret_cast<thread float2&>(o_" << mi << "_" << di
              << ".thread_elements()) *= m1_inv; simdgroup_store(o_" << mi << "_" << di << ", m1_Ob"
              << (oOff ? (" + " + std::to_string(oOff) + "L") : "") << ", " << dVal << ");\n";
        }
      }
      if (p_.returnLse) {
        std::string mLse = dropSoftcapShift ? ("(m1_m_" + ms + " + " + capLog2Lit() + ")")
                                            : ("m1_m_" + ms);
        os_ << ind << "  if (m1_fc == 0) m1_Lb[" << (mi * 8u) << "L] = m1_ok ? (" << mLse << " * " << kLn2Str
            << " + log(m1_l_" << ms << ")) : as_type<float>(0xff800000u);\n";
      }
      os_ << ind << "}\n";
    }
  }

  void emitSplitMSgmm() {
    uint32_t tn64 = (p_.bn <= 16u) ? 16u : ((p_.bn == 32u) ? 32u : 64u);
    uint32_t mT = (p_.bm / p_.numSg) / 8u;
    std::string dynGuard;
    if (!p_.windowExpr.empty()) dynGuard += " && (" + winL() + ") >= 0L";
    if (!p_.softcapExpr.empty()) dynGuard += " && m1_sc_cap > 0.0f";
    std::string stagedOk = "(m1_Lq & " + std::to_string(p_.bm - 1u) + "L) == 0L && m1_Lkv > 0L && (m1_Lkv & 15L) == 0L" + dynGuard;
    std::string shapeOk = "(m1_Lq & " + std::to_string(mT * 8u - 1u) + "L) == 0L && m1_Lkv > 0L && (m1_Lkv & 7L) == 0L" + dynGuard;
    const bool want64 = (!p_.dSpec || *p_.dSpec == 64);
    const bool want128 = (mT == 1u && (!p_.dSpec || *p_.dSpec == 128));
    const bool st64 = want64 && canStageFwd64();
    const bool st128 = want128 && canStageFwd128();
    if (st64) {
      os_ << "  if (m1_D == 64L && " << stagedOk << ") {\n";
      emitStagedSplitM(64u, "    ");
      os_ << "    return;\n  }\n";
    }
    if (st128) {
      os_ << "  if (m1_D == 128L && " << stagedOk << ") {\n";
      emitStagedSplitM(128u, "    ");
      os_ << "    return;\n  }\n";
    }
    const bool dir64 = want64 && !st64;
    const bool dir128 = want128 && !st128;
    const bool needFallback = dir64 || dir128 || (!p_.fastOnly && !p_.lifted);
    if (needFallback) {
      emitDefaultBasePtrs("  ");
      if (dir64) {
        os_ << "  if (m1_D == 64L && " << shapeOk << ") {\n";
        emitSplitMDSpec(64u, tn64, "    ");
        os_ << "    return;\n  }\n";
      }
      if (dir128) {
        os_ << "  if (m1_D == 128L && " << shapeOk << ") {\n";
        emitSplitMDSpec(128u, 32u, "    ");
        os_ << "    return;\n  }\n";
      }
      if (!p_.fastOnly && !p_.lifted) emitGeneralRowWise(p_.generalTileN, "  ");
    }
  }

  void emitGeneralRowWise(uint32_t tileN, const std::string &ind) {
    uint32_t pl = std::max<uint32_t>(1u, tileN / 32u);
    std::string lseEmpty = p_.returnLse ? "if (tenon_lane == 0u) m1_Lb[m1_qr] = as_type<float>(0xff800000u);" : "";
    std::string lseDone = p_.returnLse ? ("if (tenon_lane == 0u) m1_Lb[m1_qr] = (m1_has_prev && m1_li > 0.0f) ? (m1_mi * " + std::string(kLn2Str) + " + log(m1_li)) : as_type<float>(0xff800000u);") : "";
    os_ << tpl(R"MSL(@I@for (int m1_r = (int)tenon_sgid; m1_r < @BM@; m1_r += @NSG@) {
@I@  const long m1_qr = m1_q0 + (long)m1_r; if (m1_qr >= m1_Lq) continue;
@I@  const long m1_kmin = @KMIN@, m1_kmax = @KMAX@;
@I@  if (m1_kmax <= m1_kmin) { for (long d = (long)tenon_lane; d < m1_D; d += 32L) m1_Ob[m1_qr * m1_ors + d] = @TY@(0.0f); @LSE0@ continue; }
@I@  threadgroup float* m1_rs_buf = m1_shm + (int)tenon_sgid * @TN@; float m1_mi = @NM@, m1_li = 0.0f; bool m1_has_prev = false;
@I@  for (long m1_kv0 = m1_kmin; m1_kv0 < m1_kmax; m1_kv0 += @TN@L) {
@I@    const int m1_tlen = (int)min(@TN@L, m1_kmax - m1_kv0); device const @TY@* m1_qrow = m1_Qb + m1_qr * m1_qrs;
@I@    for (int c = 0; c < m1_tlen; ++c) {
@I@      float dot = 0.0f; device const @TY@* krow = m1_Kb + (m1_kv0 + (long)c) * m1_krs;
@I@      for (long d = (long)tenon_lane; d < m1_D; d += 32L) dot = fma((float)m1_qrow[d], (float)krow[d], dot);
@I@      dot = simd_sum(dot); if (tenon_lane == 0u) m1_rs_buf[c] = @SCORE@;
@I@    }
@I@    simdgroup_barrier(mem_flags::mem_threadgroup); float m1_mx = @NM@, m1_sv[@PL@];
@I@    for (uint j = 0u; j < @PL@u; ++j) { const int c = (int)(tenon_lane + j * 32u); const float v = (c < m1_tlen) ? m1_rs_buf[c] : @NM@; m1_sv[j] = v; m1_mx = max(m1_mx, v); }
@I@    m1_mx = simd_max(m1_mx); const float m1_mnew = m1_has_prev ? max(m1_mi, m1_mx) : m1_mx, m1_alpha = m1_has_prev ? fast::exp2(m1_mi - m1_mnew) : 0.0f;
@I@    simdgroup_barrier(mem_flags::mem_threadgroup); float m1_psum = 0.0f;
@I@    for (uint j = 0u; j < @PL@u; ++j) { const int c = (int)(tenon_lane + j * 32u); const float p = (c < m1_tlen) ? fast::exp2(m1_sv[j] - m1_mnew) : 0.0f; m1_psum += p; if (c < m1_tlen) m1_rs_buf[c] = p; }
@I@    m1_li = m1_li * m1_alpha + simd_sum(m1_psum); m1_mi = m1_mnew; m1_has_prev = true;
@I@    simdgroup_barrier(mem_flags::mem_threadgroup);
@I@    const bool m1_last = (m1_kv0 + @TN@L >= m1_kmax); const float m1_inv = (m1_last && m1_li > 0.0f) ? (1.0f / m1_li) : 1.0f;
@I@    for (long d = (long)tenon_lane; d < m1_D; d += 32L) {
@I@      float acc = (m1_kv0 == m1_kmin) ? 0.0f : ((float)m1_Ob[m1_qr * m1_ors + d] * m1_alpha);
@I@      for (int c = 0; c < m1_tlen; ++c) acc = fma(m1_rs_buf[c], (float)m1_Vb[(m1_kv0 + (long)c) * m1_vrs + d], acc);
@I@      if (m1_last) acc *= m1_inv; m1_Ob[m1_qr * m1_ors + d] = @TY@(acc);
@I@    }
@I@    simdgroup_barrier(mem_flags::mem_threadgroup);
@I@  }
@I@  @LSE1@
@I@}
)MSL", {{"@I@", ind}, {"@BM@", std::to_string(p_.bm)}, {"@NSG@", std::to_string(p_.numSg)},
        {"@KMIN@", kminE("m1_r")}, {"@KMAX@", kmaxE("m1_r")}, {"@TY@", p_.elemTy},
        {"@LSE0@", lseEmpty}, {"@LSE1@", lseDone}, {"@TN@", std::to_string(tileN)},
        {"@NM@", kNegMaxF}, {"@PL@", std::to_string(pl)},
        {"@SCORE@", scoreLog2("dot", "m1_qr", "m1_kv0 + (long)c")}});
  }

  void emitBwdCommonHeader(bool isDq) {
    os_ << "  const long m1_BH = " << p_.bhExpr << ", m1_Lq = " << p_.lqExpr
        << ", m1_Lkv = " << p_.lkvExpr << ", m1_D = " << p_.dExpr << ";\n"
        << "  const long m1_bh = (long)tenon_gid.y; if (m1_bh >= m1_BH) return;\n";
    if (isDq && p_.causal) {
      os_ << "  const long m1_num_qblk = (m1_Lq + " << (p_.bm - 1u) << "L) / " << p_.bm << "L;\n"
          << "  if ((long)tenon_gid.x >= m1_num_qblk) return;\n"
          << "  const long m1_q0 = (m1_num_qblk - 1L - (long)tenon_gid.x) * " << p_.bm << "L;\n";
    } else if (isDq) {
      os_ << "  const long m1_q0 = (long)tenon_gid.x * " << p_.bm << "L; if (m1_q0 >= m1_Lq) return;\n";
    } else {
      os_ << "  const long m1_k0 = (long)tenon_gid.x * " << p_.bn << "L; if (m1_k0 >= m1_Lkv) return;\n";
    }
    os_ << "  device const " << p_.elemTy << "* m1_Qb = " << p_.qName << " + m1_bh * (m1_Lq * m1_D), *m1_Kb = "
        << p_.kName << " + m1_bh * (m1_Lkv * m1_D), *m1_Vb = " << p_.vName << " + m1_bh * (m1_Lkv * m1_D), *m1_dOb = "
        << p_.doName << " + m1_bh * (m1_Lq * m1_D);\n"
        << "  device const float* m1_Lb = " << p_.lseName << " + m1_bh * m1_Lq, *m1_Deltab = "
        << p_.deltaName << " + m1_bh * m1_Lq;\n";
    if (isDq) os_ << "  device " << p_.elemTy << "* m1_dQb = " << p_.dqName << " + m1_bh * (m1_Lq * m1_D);\n";
    else os_ << "  device " << p_.elemTy << "* m1_dKb = " << p_.dkName << " + m1_bh * (m1_Lkv * m1_D), *m1_dVb = "
             << p_.dvName << " + m1_bh * (m1_Lkv * m1_D);\n";
    os_ << "  const float m1_scale = " << formatExactFloatLiteral(p_.scale)
        << ", m1_scale_log2 = " << formatExactFloatLiteral(p_.scale * kLog2E) << "; (void)m1_scale_log2; (void)tenon_tid;\n";
    if (p_.softcap > 0.0)
      os_ << "  const float m1_softcap = " << formatExactFloatLiteral(p_.softcap)
          << ", m1_inv_softcap = " << formatExactFloatLiteral(1.0 / p_.softcap) << ";\n";
  }

  void emitBwdScalarDs(const std::string &ind, const std::string &lE, const std::string &dE) {
    os_ << ind << "float sc = simd_sum(sdot) * m1_scale; const float dp = simd_sum(dpdot);\n";
    if (p_.softcap > 0.0)
      os_ << ind << "const float tv = tenon_tanh(sc * m1_inv_softcap), p = exp2((m1_softcap * tv - " << lE
          << ") * " << kLog2EStr << "), ds = p * (dp - " << dE << ") * (1.0f - tv * tv) * m1_scale;\n";
    else
      os_ << ind << "const float p = exp2((sc - " << lE << ") * " << kLog2EStr << "), ds = p * (dp - " << dE << ") * m1_scale;\n";
  }

  void emitBwdDkdvBody() {
    uint32_t qT = 16u;
    if (p_.canBwdSgmm64) os_ << "  alignas(16) threadgroup float m1_shm[" << (2u * qT * 68u + 2u * qT) << "];\n";
    emitBwdCommonHeader(false);
    os_ << "  const long m1_q_start = " << (p_.causal ? ("max(0L, m1_k0 - " + std::to_string(p_.causalOffset) + "L)") : "0L")
        << ", m1_q_end = " << (p_.windowSize >= 0 ? ("min(m1_Lq, max(0L, m1_k0 + " + std::to_string(p_.bn) + "L + " + std::to_string(p_.windowSize) + "L))") : "m1_Lq") << ";\n";
    if (p_.canBwdSgmm64) {
      os_ << "  if (m1_D == 64L && m1_Lq > 0L && (m1_Lq & 7L) == 0L && m1_Lkv > 0L && (m1_Lkv & 7L) == 0L) {\n";
      emitBwdDkdvSgmm64(qT, "    ");
      os_ << "    return;\n  }\n";
    }
    emitBwdDkdvGeneral("  ");
  }

  void emitShmBwdDkdvStep(uint32_t nT, uint32_t mT, const std::string &qS, const std::string &doS,
                          const std::string &lS, const std::string &dS, const std::string &qBase,
                          bool fast, const std::string &ind) {
    for (uint32_t ni = 0; ni < nT; ++ni)
      for (uint32_t mi = 0; mi < mT; ++mi)
        os_ << ind << "simdgroup_float8x8 st_" << ni << "_" << mi << " = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), dpt_" << ni << "_" << mi << " = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n";
    emitRegBLoadSgmm(ind, "st", "k", qS, 68u, nT, mT, 8u, true, true);
    emitRegBLoadSgmm(ind, "dpt", "v", doS, 68u, nT, mT, 8u, true, true);
    for (uint32_t mi = 0; mi < mT; ++mi) {
      os_ << ind << "{ const int c0 = " << (mi * 8u) << " + m1_fc; const float2 lv = *(threadgroup const float2*)(" << lS
          << " + c0), dv = *(threadgroup const float2*)(" << dS << " + c0);\n";
      for (uint32_t ni = 0; ni < nT; ++ni) {
        os_ << ind << "  { thread float2& sv = reinterpret_cast<thread float2&>(st_" << ni << "_" << mi
            << ".thread_elements()), &dpv = reinterpret_cast<thread float2&>(dpt_" << ni << "_" << mi << ".thread_elements());\n";
        if (fast) {
          if (p_.softcap > 0.0)
            os_ << ind << "    const float2 sc = sv * m1_scale, tv = float2(tenon_tanh(sc.x * m1_inv_softcap), tenon_tanh(sc.y * m1_inv_softcap)), pv = exp2((m1_softcap * tv - lv) * " << kLog2EStr << ");\n"
                << ind << "    sv = pv; dpv = pv * (dpv - dv) * (1.0f - tv * tv) * m1_scale;\n";
          else
            os_ << ind << "    const float2 pv = exp2(fma(sv, m1_scale_log2, -lv)); sv = pv; dpv = pv * (dpv - dv) * m1_scale;\n";
        } else {
          os_ << ind << "    const long q0 = (" << qBase << ") + (long)c0, q1 = q0 + 1L, kr = m1_kr_" << ni << ";\n";
          for (auto [c, qv] : {std::pair{"x", "q0"}, std::pair{"y", "q1"}}) {
            std::string ok = "(kr < m1_Lkv && " + std::string(qv) + " < m1_Lq";
            if (p_.causal) ok += " && kr <= " + std::string(qv) + " + " + std::to_string(p_.causalOffset) + "L";
            if (p_.windowSize >= 0) ok += " && kr >= " + std::string(qv) + " - " + std::to_string(p_.windowSize) + "L";
            ok += ") && tenon_lse_valid(lv." + std::string(c) + ")";
            if (p_.softcap > 0.0)
              os_ << ind << "    { const bool ok = " << ok << "; const float tv = tenon_tanh(sv." << c << " * m1_scale * m1_inv_softcap), pv = ok ? exp2((m1_softcap * tv - lv." << c << ") * " << kLog2EStr << ") : 0.0f; sv." << c << " = pv; dpv." << c << " = ok ? (pv * (dpv." << c << " - dv." << c << ") * (1.0f - tv * tv) * m1_scale) : 0.0f; }\n";
            else
              os_ << ind << "    { const bool ok = " << ok << "; const float pv = ok ? exp2(fma(sv." << c << ", m1_scale_log2, -lv." << c << ")) : 0.0f; sv." << c << " = pv; dpv." << c << " = ok ? (pv * (dpv." << c << " - dv." << c << ") * m1_scale) : 0.0f; }\n";
          }
        }
        os_ << ind << "  }\n";
      }
      os_ << ind << "}\n";
    }
    emitRegBLoadSgmm(ind, "dv", "st", doS, 68u, nT, 8u, mT, false, true);
    emitRegBLoadSgmm(ind, "dk", "dpt", qS, 68u, nT, 8u, mT, false, true);
  }

  void emitBwdDkdvSgmm64(uint32_t qT, const std::string &ind) {
    uint32_t rps = p_.bn / p_.numSg, nT = rps / 8u;
    std::string qS = "m1_shm", doS = "(m1_shm+" + std::to_string(qT * 68u) + "u)",
                lS = "(m1_shm+" + std::to_string(2u * qT * 68u) + "u)",
                dS = "(m1_shm+" + std::to_string(2u * qT * 68u + qT) + "u)";
    emitLaneCoords(ind);
    os_ << ind << "const long m1_sg_k0 = m1_k0 + (long)(tenon_sgid * " << rps << "u); const bool m1_sg_active = (m1_sg_k0 < m1_Lkv);\n";
    for (uint32_t ni = 0; ni < nT; ++ni) {
      for (uint32_t di = 0; di < 8u; ++di)
        os_ << ind << "simdgroup_float8x8 k_" << ni << "_" << di << "=make_filled_simdgroup_matrix<float,8,8>(0.0f), v_" << ni << "_" << di
            << "=make_filled_simdgroup_matrix<float,8,8>(0.0f), dk_" << ni << "_" << di << "=make_filled_simdgroup_matrix<float,8,8>(0.0f), dv_" << ni << "_" << di
            << "=make_filled_simdgroup_matrix<float,8,8>(0.0f);\n";
      os_ << ind << "const long m1_kr_" << ni << " = m1_sg_k0 + (long)(" << (ni * 8u) << " + m1_fr);\n";
    }
    os_ << ind << "if (m1_sg_active) {\n";
    for (uint32_t ni = 0; ni < nT; ++ni) {
      os_ << ind << "  if (m1_sg_k0 + " << (ni * 8u) << "L < m1_Lkv) {\n";
      for (uint32_t di = 0; di < 8u; ++di)
        os_ << ind << "    simdgroup_load(k_" << ni << "_" << di << ", m1_Kb+(m1_sg_k0+" << (ni * 8u) << "L)*64L+" << (di * 8u) << "L, 64); simdgroup_load(v_" << ni << "_" << di << ", m1_Vb+(m1_sg_k0+" << (ni * 8u) << "L)*64L+" << (di * 8u) << "L, 64);\n";
      os_ << ind << "  }\n";
    }
    os_ << ind << "}\n"
        << ind << "const long m1_sg_qs=" << (p_.causal ? ("max(0L,m1_sg_k0-" + std::to_string(p_.causalOffset) + "L)") : "0L")
        << ", m1_full_qs=" << (p_.causal ? ("max(0L,m1_sg_k0+" + std::to_string(rps - 1u) + "L-" + std::to_string(p_.causalOffset) + "L)") : "0L")
        << ", m1_sg_qe=" << (p_.windowSize >= 0 ? ("min(m1_Lq,max(0L,m1_sg_k0+" + std::to_string(rps) + "L+" + std::to_string(p_.windowSize) + "L))") : "m1_Lq")
        << ", m1_full_qe=" << (p_.windowSize >= 0 ? ("min(m1_Lq,max(0L,m1_sg_k0+1L+" + std::to_string(p_.windowSize) + "L))") : "m1_Lq")
        << "; (void)m1_full_qs; (void)m1_full_qe;\n"
        << ind << "for (long m1_q0 = m1_q_start; m1_q0 < m1_q_end; m1_q0 += " << qT << "L) {\n";
    emitStageShm(ind + "  ", "m1_Qb", "m1_q0", "m1_Lq", qS, qT, 64u, 68u, p_.qAl16);
    emitStageShm(ind + "  ", "m1_dOb", "m1_q0", "m1_Lq", doS, qT, 64u, 68u, p_.doAl16);
    os_ << ind << "  if (tenon_tid < " << qT << "u) { const long gq = m1_q0 + (long)tenon_tid; const float lr = (gq < m1_Lq) ? m1_Lb[gq] : as_type<float>(0xff800000u); "
        << lS << "[tenon_tid] = " << (p_.softcap > 0.0 ? "lr" : ("tenon_lse_valid(lr) ? (lr * " + std::string(kLog2EStr) + ") : as_type<float>(0xff800000u)"))
        << "; " << dS << "[tenon_tid] = (gq < m1_Lq) ? m1_Deltab[gq] : 0.0f; }\n"
        << ind << "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        << ind << "  if (m1_sg_active && m1_q0 + " << qT << "L > m1_sg_qs && m1_q0 < m1_sg_qe) {\n";
    uint32_t sr = (qT >= 32u) ? 16u : qT, sc = qT / sr;
    for (uint32_t s = 0; s < sc; ++s) {
      uint32_t ro = s * sr;
      std::string sq = ro ? ("(" + qS + "+" + std::to_string(ro * 68u) + "u)") : qS;
      std::string sdo = ro ? ("(" + doS + "+" + std::to_string(ro * 68u) + "u)") : doS;
      std::string sl = ro ? ("(" + lS + "+" + std::to_string(ro) + "u)") : lS;
      std::string sd = ro ? ("(" + dS + "+" + std::to_string(ro) + "u)") : dS;
      std::string sq0 = ro ? ("m1_q0+" + std::to_string(ro) + "L") : "m1_q0";
      std::string ii = (sc > 1u) ? (ind + "      ") : (ind + "    ");
      if (sc > 1u) os_ << ind << "    if (" << sq0 << " + " << sr << "L > m1_sg_qs && " << sq0 << " < m1_sg_qe) {\n";
      std::string fc = (!p_.causal && p_.windowSize < 0) ? (sq0 + "+" + std::to_string(sr) + "L<=m1_Lq")
                                                         : (sq0 + ">=m1_full_qs && " + sq0 + "+" + std::to_string(sr) + "L<=m1_full_qe");
      os_ << ii << "if (" << fc << ") {\n"; emitShmBwdDkdvStep(nT, sr / 8u, sq, sdo, sl, sd, sq0, true, ii + "  ");
      os_ << ii << "} else {\n"; emitShmBwdDkdvStep(nT, sr / 8u, sq, sdo, sl, sd, sq0, false, ii + "  ");
      os_ << ii << "}\n";
      if (sc > 1u) os_ << ind << "    }\n";
    }
    os_ << ind << "  }\n" << ind << "  threadgroup_barrier(mem_flags::mem_threadgroup);\n" << ind << "}\n"
        << ind << "if (m1_sg_active) {\n";
    for (uint32_t ni = 0; ni < nT; ++ni) {
      os_ << ind << "  if (m1_sg_k0 + " << (ni * 8u) << "L < m1_Lkv) {\n";
      for (uint32_t di = 0; di < 8u; ++di)
        os_ << ind << "    simdgroup_store(dk_" << ni << "_" << di << ", m1_dKb+(m1_sg_k0+" << (ni * 8u) << "L)*64L+" << (di * 8u) << "L, 64); simdgroup_store(dv_" << ni << "_" << di << ", m1_dVb+(m1_sg_k0+" << (ni * 8u) << "L)*64L+" << (di * 8u) << "L, 64);\n";
      os_ << ind << "  }\n";
    }
    os_ << ind << "}\n";
  }

  void emitBwdDkdvGeneral(const std::string &ind) {
    auto qLoop = [&](bool reg, const std::string &ii) {
      os_ << ii << "for (long m1_q = m1_q_start; m1_q < m1_q_end; ++m1_q) {\n";
      if (p_.causal) os_ << ii << "  if (m1_kr > m1_q + " << p_.causalOffset << "L) continue;\n";
      if (p_.windowSize >= 0) os_ << ii << "  if (m1_kr < m1_q - " << p_.windowSize << "L) continue;\n";
      os_ << ii << "  const float lval = m1_Lb[m1_q]; if (!tenon_lse_valid(lval)) continue;\n"
          << ii << "  device const " << p_.elemTy << "* qr = m1_Qb + m1_q * m1_D, *dr = m1_dOb + m1_q * m1_D; float sdot = 0.0f, dpdot = 0.0f;\n";
      if (reg) os_ << ii << "  for (int i=0;i<8;++i){const long d=(long)tenon_lane+(long)i*32L;if(d<m1_D){sdot=fma((float)qr[d],kv[i],sdot);dpdot=fma((float)dr[d],vv[i],dpdot);}}\n";
      else os_ << ii << "  for (long d=(long)tenon_lane;d<m1_D;d+=32L){sdot=fma((float)qr[d],(float)krp[d],sdot);dpdot=fma((float)dr[d],(float)vrp[d],dpdot);}\n";
      emitBwdScalarDs(ii + "  ", "lval", "m1_Deltab[m1_q]");
      if (reg) os_ << ii << "  for (int i=0;i<8;++i){const long d=(long)tenon_lane+(long)i*32L;if(d<m1_D){dva[i]=fma(p,(float)dr[d],dva[i]);dka[i]=fma(ds,(float)qr[d],dka[i]);}}\n";
      else os_ << ii << "  for (long d=(long)tenon_lane;d<m1_D;d+=32L){dvr[d]=" << p_.elemTy << "(fma(p,(float)dr[d],(float)dvr[d]));dkr[d]=" << p_.elemTy << "(fma(ds,(float)qr[d],(float)dkr[d]));}\n";
      os_ << ii << "}\n";
    };
    os_ << ind << "for (int m1_r=(int)tenon_sgid;m1_r<" << p_.bn << ";m1_r+=" << p_.numSg << ") {\n"
        << ind << "  const long m1_kr=m1_k0+(long)m1_r; if(m1_kr>=m1_Lkv) continue;\n"
        << ind << "  device const " << p_.elemTy << "* krp=m1_Kb+m1_kr*m1_D, *vrp=m1_Vb+m1_kr*m1_D; device " << p_.elemTy << "* dkr=m1_dKb+m1_kr*m1_D, *dvr=m1_dVb+m1_kr*m1_D;\n"
        << ind << "  if (m1_D <= 256L) { float kv[8], vv[8], dka[8], dva[8];\n"
        << ind << "    for (int i=0;i<8;++i){const long d=(long)tenon_lane+(long)i*32L;kv[i]=(d<m1_D)?(float)krp[d]:0.0f;vv[i]=(d<m1_D)?(float)vrp[d]:0.0f;dka[i]=0.0f;dva[i]=0.0f;}\n";
    qLoop(true, ind + "    ");
    os_ << ind << "    for (int i=0;i<8;++i){const long d=(long)tenon_lane+(long)i*32L;if(d<m1_D){dkr[d]=" << p_.elemTy << "(dka[i]);dvr[d]=" << p_.elemTy << "(dva[i]);}}\n"
        << ind << "  } else { for (long d=(long)tenon_lane;d<m1_D;d+=32L){dkr[d]=" << p_.elemTy << "(0.0f);dvr[d]=" << p_.elemTy << "(0.0f);}\n";
    qLoop(false, ind + "    ");
    os_ << ind << "  }\n" << ind << "}\n";
  }

  void emitBwdDqBody() {
    uint32_t kvT = 16u;
    if (p_.canBwdSgmm64) os_ << "  alignas(16) threadgroup float m1_shm[" << (2u * kvT * 68u) << "];\n";
    emitBwdCommonHeader(true);
    os_ << "  const long m1_kv_start = " << (p_.windowSize >= 0 ? ("max(0L, m1_q0 - " + std::to_string(p_.windowSize) + "L)") : "0L")
        << ", m1_kv_end = " << (p_.causal ? ("min(m1_Lkv, max(0L, m1_q0 + " + std::to_string(p_.bm) + "L + " + std::to_string(p_.causalOffset) + "L))") : "m1_Lkv") << ";\n";
    if (p_.canBwdSgmm64) {
      os_ << "  if (m1_D == 64L && m1_Lq > 0L && (m1_Lq & 7L) == 0L && m1_Lkv > 0L && (m1_Lkv & 7L) == 0L) {\n";
      emitBwdDqSgmm64(kvT, "    ");
      os_ << "    return;\n  }\n";
    }
    emitBwdDqGeneral("  ");
  }

  void emitShmBwdDqStep(uint32_t mT, uint32_t nT, const std::string &kS, const std::string &vS,
                        bool fast, const std::string &ind) {
    for (uint32_t mi = 0; mi < mT; ++mi)
      for (uint32_t nj = 0; nj < nT; ++nj)
        os_ << ind << "simdgroup_float8x8 s_" << mi << "_" << nj << "=make_filled_simdgroup_matrix<float,8,8>(0.0f), dp_" << mi << "_" << nj << "=make_filled_simdgroup_matrix<float,8,8>(0.0f);\n";
    emitRegBLoadSgmm(ind, "s", "q", kS, 68u, mT, nT, 8u, true, true);
    emitRegBLoadSgmm(ind, "dp", "do", vS, 68u, mT, nT, 8u, true, true);
    for (uint32_t mi = 0; mi < mT; ++mi) {
      std::string ms = std::to_string(mi);
      for (uint32_t nj = 0; nj < nT; ++nj) {
        os_ << ind << "{ thread float2& sv = reinterpret_cast<thread float2&>(s_" << mi << "_" << nj
            << ".thread_elements()); const float2 dpv = reinterpret_cast<thread float2&>(dp_" << mi << "_" << nj << ".thread_elements());\n";
        if (fast) {
          if (p_.softcap > 0.0)
            os_ << ind << "  const float2 sc=sv*m1_scale, tv=float2(tenon_tanh(sc.x*m1_inv_softcap),tenon_tanh(sc.y*m1_inv_softcap)), pv=m1_lvalid_" << ms << "?exp2((m1_softcap*tv-m1_lv_" << ms << ")*" << kLog2EStr << "):float2(0.0f); sv=pv*(dpv-m1_dv_" << ms << ")*(1.0f-tv*tv)*m1_scale;\n";
          else
            os_ << ind << "  const float2 pv=m1_lvalid_" << ms << "?exp2(fma(sv,m1_scale_log2,-m1_lv_log2_" << ms << ")):float2(0.0f); sv=pv*(dpv-m1_dv_" << ms << ")*m1_scale;\n";
        } else {
          os_ << ind << "  const long k0=m1_kv0+(long)(" << (nj * 8u) << "+m1_fc), k1=k0+1L; const bool rok=(m1_qr_" << ms << "<m1_Lq)&&m1_lvalid_" << ms << ";\n";
          for (auto [c, kv] : {std::pair{"x", "k0"}, std::pair{"y", "k1"}}) {
            std::string ok = "(rok && " + std::string(kv) + " < m1_kmax_" + ms +
                             (p_.windowSize >= 0 ? (" && " + std::string(kv) + " >= m1_kmin_" + ms) : "") + ")";
            if (p_.softcap > 0.0)
              os_ << ind << "  { const bool ok=" << ok << "; const float tv=tenon_tanh(sv." << c << "*m1_scale*m1_inv_softcap), pv=ok?exp2((m1_softcap*tv-m1_lv_" << ms << ")*" << kLog2EStr << "):0.0f; sv." << c << "=ok?(pv*(dpv." << c << "-m1_dv_" << ms << ")*(1.0f-tv*tv)*m1_scale):0.0f; }\n";
            else
              os_ << ind << "  { const bool ok=" << ok << "; const float pv=ok?exp2(fma(sv." << c << ",m1_scale_log2,-m1_lv_log2_" << ms << ")):0.0f; sv." << c << "=ok?(pv*(dpv." << c << "-m1_dv_" << ms << ")*m1_scale):0.0f; }\n";
          }
        }
        os_ << ind << "}\n";
      }
    }
    emitRegBLoadSgmm(ind, "dq", "s", kS, 68u, mT, 8u, nT, false, true);
  }

  void emitBwdDqSgmm64(uint32_t kvT, const std::string &ind) {
    uint32_t rps = p_.bm / p_.numSg, mT = rps / 8u, nT = kvT / 8u;
    std::string kS = "m1_shm", vS = "(m1_shm+" + std::to_string(kvT * 68u) + "u)";
    emitLaneCoords(ind);
    os_ << ind << "const long m1_sg_q0 = m1_q0 + (long)(tenon_sgid * " << rps << "u); const bool m1_sg_active = (m1_sg_q0 < m1_Lq);\n";
    for (uint32_t mi = 0; mi < mT; ++mi) {
      std::string ms = std::to_string(mi);
      for (uint32_t di = 0; di < 8u; ++di)
        os_ << ind << "simdgroup_float8x8 q_" << mi << "_" << di << "=make_filled_simdgroup_matrix<float,8,8>(0.0f), do_" << mi << "_" << di
            << "=make_filled_simdgroup_matrix<float,8,8>(0.0f), dq_" << mi << "_" << di << "=make_filled_simdgroup_matrix<float,8,8>(0.0f);\n";
      os_ << ind << "const long m1_qr_" << ms << "=m1_sg_q0+(long)(" << (mi * 8u) << "+m1_fr);\n"
          << ind << "const float m1_lv_" << ms << "=(m1_qr_" << ms << "<m1_Lq)?m1_Lb[m1_qr_" << ms << "]:as_type<float>(0xff800000u), m1_dv_" << ms
          << "=(m1_qr_" << ms << "<m1_Lq)?m1_Deltab[m1_qr_" << ms << "]:0.0f; const bool m1_lvalid_" << ms << "=tenon_lse_valid(m1_lv_" << ms << ");\n";
      if (p_.softcap <= 0.0)
        os_ << ind << "const float m1_lv_log2_" << ms << "=m1_lvalid_" << ms << "?(m1_lv_" << ms << "*" << kLog2EStr << "):0.0f;\n";
      os_ << ind << "const long m1_kmax_" << ms << "=" << (p_.causal ? ("min(m1_Lkv,max(0L,m1_qr_" + ms + "+1L+" + std::to_string(p_.causalOffset) + "L))") : "m1_Lkv")
          << ", m1_kmin_" << ms << "=" << (p_.windowSize >= 0 ? ("max(0L,m1_qr_" + ms + "-" + std::to_string(p_.windowSize) + "L)") : "0L") << "; (void)m1_kmin_" << ms << ";\n";
    }
    os_ << ind << "if (m1_sg_active) {\n";
    for (uint32_t mi = 0; mi < mT; ++mi) {
      os_ << ind << "  if (m1_sg_q0 + " << (mi * 8u) << "L < m1_Lq) {\n";
      for (uint32_t di = 0; di < 8u; ++di)
        os_ << ind << "    simdgroup_load(q_" << mi << "_" << di << ", m1_Qb+(m1_sg_q0+" << (mi * 8u) << "L)*64L+" << (di * 8u) << "L, 64); simdgroup_load(do_" << mi << "_" << di << ", m1_dOb+(m1_sg_q0+" << (mi * 8u) << "L)*64L+" << (di * 8u) << "L, 64);\n";
      os_ << ind << "  }\n";
    }
    os_ << ind << "}\n"
        << ind << "const long m1_sg_ks=" << (p_.windowSize >= 0 ? ("max(0L,m1_sg_q0-" + std::to_string(p_.windowSize) + "L)") : "0L")
        << ", m1_full_ks=" << (p_.windowSize >= 0 ? ("max(0L,m1_sg_q0+" + std::to_string(rps - 1u) + "L-" + std::to_string(p_.windowSize) + "L)") : "0L")
        << ", m1_sg_ke=" << (p_.causal ? ("min(m1_Lkv,max(0L,m1_sg_q0+" + std::to_string(rps) + "L+" + std::to_string(p_.causalOffset) + "L))") : "m1_Lkv")
        << ", m1_full_ke=" << (p_.causal ? ("min(m1_Lkv,max(0L,m1_sg_q0+1L+" + std::to_string(p_.causalOffset) + "L))") : "m1_Lkv")
        << "; (void)m1_full_ks; (void)m1_full_ke;\n"
        << ind << "for (long m1_kv0 = m1_kv_start; m1_kv0 < m1_kv_end; m1_kv0 += " << kvT << "L) {\n";
    emitStageShm(ind + "  ", "m1_Kb", "m1_kv0", "m1_Lkv", kS, kvT, 64u, 68u, p_.kAl16);
    emitStageShm(ind + "  ", "m1_Vb", "m1_kv0", "m1_Lkv", vS, kvT, 64u, 68u, p_.vAl16);
    os_ << ind << "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        << ind << "  if (m1_sg_active && m1_kv0 + " << kvT << "L > m1_sg_ks && m1_kv0 < m1_sg_ke) {\n";
    std::string fc = (!p_.causal && p_.windowSize < 0) ? ("m1_kv0+" + std::to_string(kvT) + "L<=m1_Lkv")
                                                       : ("m1_kv0>=m1_full_ks && m1_kv0+" + std::to_string(kvT) + "L<=m1_full_ke");
    os_ << ind << "    if (" << fc << ") {\n"; emitShmBwdDqStep(mT, nT, kS, vS, true, ind + "      ");
    os_ << ind << "    } else {\n"; emitShmBwdDqStep(mT, nT, kS, vS, false, ind + "      ");
    os_ << ind << "    }\n" << ind << "  }\n" << ind << "  threadgroup_barrier(mem_flags::mem_threadgroup);\n" << ind << "}\n"
        << ind << "if (m1_sg_active) {\n";
    for (uint32_t mi = 0; mi < mT; ++mi) {
      os_ << ind << "  if (m1_sg_q0 + " << (mi * 8u) << "L < m1_Lq) {\n";
      for (uint32_t di = 0; di < 8u; ++di)
        os_ << ind << "    simdgroup_store(dq_" << mi << "_" << di << ", m1_dQb+(m1_sg_q0+" << (mi * 8u) << "L)*64L+" << (di * 8u) << "L, 64);\n";
      os_ << ind << "  }\n";
    }
    os_ << ind << "}\n";
  }

  void emitBwdDqGeneral(const std::string &ind) {
    auto kLoop = [&](bool reg, const std::string &ii) {
      os_ << ii << "for (long m1_k = m1_kmin; m1_k < m1_kmax; ++m1_k) {\n"
          << ii << "  device const " << p_.elemTy << "* kr = m1_Kb + m1_k * m1_D, *vr = m1_Vb + m1_k * m1_D; float sdot = 0.0f, dpdot = 0.0f;\n";
      if (reg) os_ << ii << "  for (int i=0;i<8;++i){const long d=(long)tenon_lane+(long)i*32L;if(d<m1_D){sdot=fma(qv[i],(float)kr[d],sdot);dpdot=fma(dov[i],(float)vr[d],dpdot);}}\n";
      else os_ << ii << "  for (long d=(long)tenon_lane;d<m1_D;d+=32L){sdot=fma((float)qrp[d],(float)kr[d],sdot);dpdot=fma((float)drp[d],(float)vr[d],dpdot);}\n";
      emitBwdScalarDs(ii + "  ", "lval", "dval");
      if (reg) os_ << ii << "  for (int i=0;i<8;++i){const long d=(long)tenon_lane+(long)i*32L;if(d<m1_D)dqa[i]=fma(ds,(float)kr[d],dqa[i]);}\n";
      else os_ << ii << "  for (long d=(long)tenon_lane;d<m1_D;d+=32L)dqr[d]=" << p_.elemTy << "(fma(ds,(float)kr[d],(float)dqr[d]));\n";
      os_ << ii << "}\n";
    };
    os_ << ind << "for (int m1_r=(int)tenon_sgid;m1_r<" << p_.bm << ";m1_r+=" << p_.numSg << ") {\n"
        << ind << "  const long m1_qr=m1_q0+(long)m1_r; if(m1_qr>=m1_Lq) continue;\n"
        << ind << "  const long m1_kmin=" << kminE("m1_r") << ", m1_kmax=" << kmaxE("m1_r") << "; const float lval=m1_Lb[m1_qr], dval=m1_Deltab[m1_qr];\n"
        << ind << "  device const " << p_.elemTy << "* qrp=m1_Qb+m1_qr*m1_D, *drp=m1_dOb+m1_qr*m1_D; device " << p_.elemTy << "* dqr=m1_dQb+m1_qr*m1_D;\n"
        << ind << "  if (m1_kmax<=m1_kmin || !tenon_lse_valid(lval)) { for(long d=(long)tenon_lane;d<m1_D;d+=32L)dqr[d]=" << p_.elemTy << "(0.0f); continue; }\n"
        << ind << "  if (m1_D <= 256L) { float qv[8], dov[8], dqa[8];\n"
        << ind << "    for (int i=0;i<8;++i){const long d=(long)tenon_lane+(long)i*32L;qv[i]=(d<m1_D)?(float)qrp[d]:0.0f;dov[i]=(d<m1_D)?(float)drp[d]:0.0f;dqa[i]=0.0f;}\n";
    kLoop(true, ind + "    ");
    os_ << ind << "    for (int i=0;i<8;++i){const long d=(long)tenon_lane+(long)i*32L;if(d<m1_D)dqr[d]=" << p_.elemTy << "(dqa[i]);}\n"
        << ind << "  } else { for (long d=(long)tenon_lane;d<m1_D;d+=32L)dqr[d]=" << p_.elemTy << "(0.0f);\n";
    kLoop(false, ind + "    ");
    os_ << ind << "  }\n" << ind << "}\n";
  }

  void emitPagedDecodeBody() {
    uint32_t nsg = p_.numSg, bs = p_.pagedBlockSize;
    std::string capStmt = (p_.softcap > 0.0) ? "sc = m1_softcap * tenon_tanh(sc * m1_inv_softcap);" : "";
    std::string capDecl = (p_.softcap > 0.0)
                              ? ("const float m1_softcap = " + formatExactFloatLiteral(p_.softcap) +
                                 ", m1_inv_softcap = " + formatExactFloatLiteral(1.0 / p_.softcap) + ";")
                              : "";
    os_ << tpl(R"MSL(  alignas(16) threadgroup float m1_o_shm[@OSHM@];
  threadgroup float m1_m_shm[@NSG@], m1_l_shm[@NSG@];
  const long m1_B = @B@, m1_Hq = @HQ@, m1_Hkv = @HKV@, m1_MaxBlocks = @MB@, m1_D = @D@;
  const long m1_num_splits = @NSPLITS@, m1_split = (long)tenon_gid.x, m1_bh = (long)tenon_gid.y;
  if (m1_split >= m1_num_splits || m1_bh >= m1_B * m1_Hq) return;
  const long m1_b = m1_bh / m1_Hq, m1_hq = m1_bh % m1_Hq, m1_hkv = m1_hq / max(1L, m1_Hq / m1_Hkv);
  const long m1_ctx_len = (long)@CL@[m1_b], m1_tps = (m1_ctx_len + m1_num_splits - 1L) / m1_num_splits;
  const long m1_t0 = min(m1_ctx_len, m1_split * m1_tps), m1_t1 = min(m1_ctx_len, m1_t0 + m1_tps);
  device float* m1_po = @PO@ + (m1_bh * m1_num_splits + m1_split) * m1_D;
  device float* m1_plse = @PLSE@ + (m1_bh * m1_num_splits + m1_split) * 2L;
  if (m1_t0 >= m1_t1) {
    for (long d = (long)tenon_tid; d < m1_D; d += @TG@L) m1_po[d] = 0.0f;
    if (tenon_tid == 0u) { m1_plse[0] = 0.0f; m1_plse[1] = 0.0f; }
    return;
  }
  device const @TY@* m1_qrow = @Q@ + m1_bh * m1_D;
  const float m1_scale = @SCALE@; @CAPDECL@
)MSL", {{"@NSG@", std::to_string(nsg)}, {"@OSHM@", std::to_string(nsg * 128u)},
        {"@B@", p_.bExpr}, {"@HQ@", p_.hqExpr}, {"@HKV@", p_.hkvExpr}, {"@MB@", p_.maxBlocksExpr},
        {"@D@", p_.dExpr}, {"@NSPLITS@", p_.pagedNumSplits ? (std::to_string(p_.pagedNumSplits) + "L") : "(long)tenon_npg.x"},
        {"@CL@", p_.contextLensName}, {"@PO@", p_.partialOName}, {"@PLSE@", p_.partialLseName},
        {"@TG@", std::to_string(p_.tgThreads)}, {"@TY@", p_.elemTy}, {"@Q@", p_.qName},
        {"@SCALE@", formatExactFloatLiteral(p_.scale)}, {"@CAPDECL@", capDecl}});

    auto vLoad = [&](const std::string &ptr, const std::string &off, uint32_t vw,
                     bool aligned16) -> std::string {
      if (p_.elemDt == ScalarDType::F32) {
        if (aligned16)
          return std::string("*(device const ") + ((vw == 2u) ? "float2" : "float4") + "*)(" + ptr + " + " + off + ")";
        return std::string((vw == 2u) ? "float2(*(device const packed_float2*)(" : "float4(*(device const packed_float4*)(") + ptr + " + " + off + "))";
      }
      if (p_.elemDt == ScalarDType::F16 && aligned16)
        return std::string((vw == 2u) ? "float2(*(device const half2*)(" : "float4(*(device const half4*)(") + ptr + " + " + off + "))";
      if (vw == 2u) return "float2((float)" + ptr + "[" + off + "], (float)" + ptr + "[" + off + "+1L])";
      return "float4((float)" + ptr + "[" + off + "], (float)" + ptr + "[" + off + "+1L], (float)" + ptr + "[" + off + "+2L], (float)" + ptr + "[" + off + "+3L])";
    };
    std::string qScale = (p_.softcap > 0.0)
                             ? " * m1_scale"
                             : (" * " + formatExactFloatLiteral(p_.scale * kLog2E));
    std::string capLog2 = (p_.softcap > 0.0)
                              ? ("sc = m1_softcap * tenon_tanh(sc * m1_inv_softcap) * " + std::string(kLog2EStr) + ";")
                              : "";
    for (auto [dVal, vw] : {std::pair{64u, 2u}, std::pair{128u, 4u}}) {
      if (p_.dSpec && *p_.dSpec != static_cast<int64_t>(dVal)) continue;
      std::string vt = (vw == 2u) ? "float2" : "float4";
      std::string poStore = p_.poAl16
                                ? ("*(device " + vt + "*)(m1_po + m1_lo) = ot * ((lt > 0.0f) ? (1.0f / lt) : 0.0f);")
                                : ("*(device packed_" + vt + "*)(m1_po + m1_lo) = packed_" + vt +
                                   "(ot * ((lt > 0.0f) ? (1.0f / lt) : 0.0f));");
      std::string loff = "(long)(tenon_lane * " + std::to_string(vw) + "u)";
      std::string dotE = (vw == 2u) ? "fma(qv.x, kv.x, qv.y * kv.y)" : "fma(qv.x, kv.x, fma(qv.y, kv.y, fma(qv.z, kv.z, qv.w * kv.w)))";
      os_ << tpl(R"MSL(  if (m1_D == @D@L) {
    const long m1_lo = @LOFF@;
    const @VT@ qv = @QLD@@QSCALE@; @VT@ acc = @VT@(0.0f); float m_sg = @NEGMAX@, l_sg = 0.0f;
    auto m1_btr = @BT@ + m1_b * m1_MaxBlocks;
    const long m1_blk0 = m1_t0 / @BS@L, m1_blk1 = (m1_t1 - 1L) / @BS@L;
    for (long blk = m1_blk0; blk <= m1_blk1; ++blk) {
      const long pb = (long)m1_btr[blk];
      const long pbase = (pb * m1_Hkv + m1_hkv) * @BSD@L + m1_lo;
      const long bs0 = blk * @BS@L, j0 = max(0L, m1_t0 - bs0), j1 = min(@BS@L, m1_t1 - bs0);
      if (j0 == 0L && j1 == @BS@L) {
        #pragma unroll(2)
        for (long j = (long)tenon_sgid; j < @BS@L; j += @NSG@L) {
          const long base = pbase + j * @D@L;
          const @VT@ kv = @KLD@, vv = @VLD@;
          float sc = simd_sum(@DOT@); @CAPL2@
          if (sc > m_sg) { const float al = exp2(m_sg - sc); l_sg = fma(l_sg, al, 1.0f); m_sg = sc; acc = fma(acc, @VT@(al), vv); }
          else { const float p = exp2(sc - m_sg); l_sg += p; acc = fma(@VT@(p), vv, acc); }
        }
      } else {
        for (long j = j0 + (long)tenon_sgid; j < j1; j += @NSG@L) {
          const long base = pbase + j * @D@L;
          const @VT@ kv = @KLD@, vv = @VLD@;
          float sc = simd_sum(@DOT@); @CAPL2@
          if (sc > m_sg) { const float al = exp2(m_sg - sc); l_sg = fma(l_sg, al, 1.0f); m_sg = sc; acc = fma(acc, @VT@(al), vv); }
          else { const float p = exp2(sc - m_sg); l_sg += p; acc = fma(@VT@(p), vv, acc); }
        }
      }
    }
    if (tenon_lane == 0u) { m1_m_shm[tenon_sgid] = m_sg; m1_l_shm[tenon_sgid] = l_sg; }
    *(threadgroup @VT@*)(m1_o_shm + tenon_sgid * @D@u + tenon_lane * @VW@u) = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tenon_sgid == 0u) {
      float mt = @NEGMAX@, lt = 0.0f; @VT@ ot = @VT@(0.0f);
      for (uint s = 0u; s < @NSG@u; ++s) if (m1_l_shm[s] > 0.0f) mt = max(mt, m1_m_shm[s]);
      for (uint s = 0u; s < @NSG@u; ++s) if (m1_l_shm[s] > 0.0f) {
        const float w = exp2(m1_m_shm[s] - mt); lt += m1_l_shm[s] * w;
        ot = fma(@VT@(w), *(threadgroup const @VT@*)(m1_o_shm + s * @D@u + tenon_lane * @VW@u), ot);
      }
      @POSTORE@
      if (tenon_lane == 0u) { m1_plse[0] = (lt > 0.0f) ? (mt * @LN2@) : 0.0f; m1_plse[1] = lt; }
    }
    return;
  }
)MSL", {{"@D@", std::to_string(dVal)}, {"@VT@", vt}, {"@VW@", std::to_string(vw)},
        {"@QLD@", vLoad("m1_qrow", "m1_lo", vw, p_.qAl16)},
        {"@KLD@", vLoad(p_.kName, "base", vw, p_.kAl16)},
        {"@VLD@", vLoad(p_.vName, "base", vw, p_.vAl16)}, {"@POSTORE@", poStore},
        {"@LOFF@", loff}, {"@DOT@", dotE},
        {"@QSCALE@", qScale}, {"@CAPL2@", capLog2}, {"@NEGMAX@", std::string(kNegMaxF)},
        {"@LN2@", std::string(kLn2Str)}, {"@NSG@", std::to_string(nsg)},
        {"@BT@", p_.blockTablesName}, {"@BS@", std::to_string(bs)},
        {"@BSD@", std::to_string(bs * dVal)}});
    }

    os_ << tpl(R"MSL(  { float m_sg = 0.0f, l_sg = 0.0f; bool has_sg = false;
    for (long tok = m1_t0 + (long)tenon_sgid; tok < m1_t1; tok += @NSG@L) {
      const long pb = (long)@BT@[m1_b * m1_MaxBlocks + tok / @BS@L];
      device const @TY@* kp = @K@ + ((pb * m1_Hkv + m1_hkv) * @BS@L + tok % @BS@L) * m1_D;
      float dot = 0.0f; for (long d = (long)tenon_lane; d < m1_D; d += 32L) dot = fma((float)m1_qrow[d], (float)kp[d], dot);
      float sc = simd_sum(dot) * m1_scale; @CAP@
      const float mn = has_sg ? max(m_sg, sc) : sc; l_sg = l_sg * (has_sg ? exp(m_sg - mn) : 0.0f) + exp(sc - mn); m_sg = mn; has_sg = true;
    }
    if (tenon_lane == 0u) { m1_m_shm[tenon_sgid] = m_sg; m1_l_shm[tenon_sgid] = l_sg; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mt = 0.0f, lt = 0.0f; bool ht = false;
    for (uint s = 0u; s < @NSG@u; ++s) if (m1_l_shm[s] > 0.0f) { mt = ht ? max(mt, m1_m_shm[s]) : m1_m_shm[s]; ht = true; }
    for (uint s = 0u; s < @NSG@u; ++s) if (m1_l_shm[s] > 0.0f) lt += m1_l_shm[s] * exp(m1_m_shm[s] - mt);
    const float inv = (lt > 0.0f) ? (1.0f / lt) : 0.0f;
    for (long d0 = 0L; d0 < m1_D; d0 += 128L) {
      const long dl = min(128L, m1_D - d0); float racc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      for (long tok = m1_t0 + (long)tenon_sgid; tok < m1_t1; tok += @NSG@L) {
        const long pb = (long)@BT@[m1_b * m1_MaxBlocks + tok / @BS@L], tb = ((pb * m1_Hkv + m1_hkv) * @BS@L + tok % @BS@L) * m1_D;
        device const @TY@* kp = @K@ + tb, *vp = @V@ + tb + d0;
        float dot = 0.0f; for (long d = (long)tenon_lane; d < m1_D; d += 32L) dot = fma((float)m1_qrow[d], (float)kp[d], dot);
        float sc = simd_sum(dot) * m1_scale; @CAP@ const float p = exp(sc - mt);
        for (uint k = 0u; k < 4u; ++k) { const long i = (long)(tenon_lane + k * 32u); if (i < dl) racc[k] = fma(p, (float)vp[i], racc[k]); }
      }
      for (uint k = 0u; k < 4u; ++k) { const long i = (long)(tenon_lane + k * 32u); if (i < dl) m1_o_shm[tenon_sgid * 128u + (uint)i] = racc[k]; }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tenon_sgid == 0u) for (long i = (long)tenon_lane; i < dl; i += 32L) {
        float sa = 0.0f; for (uint s = 0u; s < @NSG@u; ++s) sa += m1_o_shm[s * 128u + (uint)i];
        m1_po[d0 + i] = sa * inv;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tenon_tid == 0u) { m1_plse[0] = mt; m1_plse[1] = lt; }
  }
)MSL", {{"@NSG@", std::to_string(nsg)}, {"@BT@", p_.blockTablesName}, {"@BS@", std::to_string(bs)},
        {"@TY@", p_.elemTy}, {"@K@", p_.kName}, {"@V@", p_.vName}, {"@CAP@", capStmt}});
  }

  std::string entry_;
  const AttnPlan &p_;
  std::ostringstream os_;
  bool strided_ = false;
};

} // namespace

std::optional<TranslateResult>
tryTranslateKAlgebraAttnFunc(mlir::func::FuncOp funcOp, const CompileOptions &opts) {
  FlashAttentionOp faOp;
  bool foreign = false;
  funcOp.walk([&](Operation *op) {
    if (auto fa = mlir::dyn_cast<FlashAttentionOp>(op)) {
      if (faOp) foreign = true;
      faOp = fa;
    } else if (!mlir::isa<func::FuncOp, func::ReturnOp, arith::ConstantOp, arith::ExtSIOp,
                          arith::ExtUIOp, arith::TruncIOp, arith::IndexCastOp, arith::SIToFPOp,
                          arith::UIToFPOp, arith::ExtFOp, arith::TruncFOp, memref::CastOp,
                          memref::ReinterpretCastOp>(op)) {
      foreign = true;
    }
  });
  if (!faOp) return std::nullopt;
  TranslateResult result;
  if (foreign) {
    result.ok = false;
    result.error = "flash_attention kernel must contain a single tenon_hl.flash_attention op";
    return result;
  }

  AttnPlan plan;
  std::string err;
  if (!buildAttnPlan(funcOp, faOp, opts, plan, err)) {
    result.ok = false;
    result.error = std::move(err);
    return result;
  }
  result.ok = true;
  result.msl_source = AttnEmitter(funcOp.getName().str(), plan).emit();
  result.launch_spec.entry_name = funcOp.getName().str();
  result.launch_spec.tg_x = plan.tgThreads;
  result.launch_spec.tg_y = 1u;
  result.launch_spec.tg_z = 1u;
  result.launch_spec.threadgroup_mem_bytes = 0u;
  result.launch_spec.vec_width = 2u;
  result.launch_spec.fast_math = true;
  result.launch_spec.param_slots = std::move(plan.slots);
  BackendTelemetry *telem = &result.telemetry;
  {
    telem->translator = "MslKAlgebraAttnTranslator";
    telem->op_family = "attention";
    std::string branch;
    if (plan.mode == AttnMode::Fwd) {
      if (plan.fwdSched == FwdSchedule::TwoWaveSgmm) {
        branch = plan.twoWaveFastExp ? "attn_fwd_two_wave_sgmm_fastexp" : "attn_fwd_two_wave_sgmm";
      } else if (plan.fwdSched == FwdSchedule::SplitMSgmm) {
        if (plan.dSpec && *plan.dSpec == 64) branch = "attn_fwd_split_m_sgmm_d64";
        else if (plan.dSpec && *plan.dSpec == 128) branch = "attn_fwd_split_m_sgmm_d128";
        else branch = "attn_fwd_split_m_sgmm";
      } else {
        branch = "attn_fwd_general_rowwise";
      }
    } else if (plan.mode == AttnMode::BwdDQ) {
      branch = plan.canBwdSgmm64 ? "attn_bwd_dq_sgmm64" : "attn_bwd_dq_general";
    } else if (plan.mode == AttnMode::BwdDKDV) {
      branch = plan.canBwdSgmm64 ? "attn_bwd_dkdv_sgmm64" : "attn_bwd_dkdv_general";
    } else {
      branch = "attn_paged_decode";
    }
    telem->backend_path = branch;
    telem->decision_branch = branch;
    telem->reason = "mode=" + faOp.getMode().str() + ",tg=" + std::to_string(plan.tgThreads) +
                    ",bm=" + std::to_string(plan.bm) + ",bn=" + std::to_string(plan.bn);
    JsonObj fj;
    fj.str("mode", faOp.getMode().str())
      .u64("bm", plan.bm)
      .u64("bn", plan.bn)
      .u64("num_sg", plan.numSg)
      .u64("tg_threads", plan.tgThreads)
      .boolean("causal", plan.causal)
      .i64("kv_group_size", plan.kvGroupSize)
      .i64("window_size", plan.windowSize)
      .boolean("return_lse", plan.returnLse)
      .boolean("has_alibi", plan.hasAlibi)
      .boolean("fast_only", plan.fastOnly)
      .boolean("can_bwd_sgmm64", plan.canBwdSgmm64)
      .i64("d_spec", plan.dSpec ? *plan.dSpec : -1);
    telem->features_json = fj.finish();
  }
  return result;
}

std::optional<TranslateResult>
emitLiftedAttnFwd(mlir::func::FuncOp funcOp, const LiftedAttnFwdSpec &spec,
                  const CompileOptions &opts) {
  AttnPlan p;
  p.slots = buildParamSlots(funcOp);
  auto ptrName = [&](unsigned idx, bool writable) -> std::optional<std::string> {
    if (idx >= p.slots.size() || !p.slots[idx].is_pointer ||
        p.slots[idx].dtype != ScalarDType::F32)
      return std::nullopt;
    if (writable) p.slots[idx].writable = true;
    return p.slots[idx].name;
  };
  auto q = ptrName(spec.qArg, false), k = ptrName(spec.kArg, false);
  auto v = ptrName(spec.vArg, false), o = ptrName(spec.oArg, true);
  if (!q || !k || !v || !o) return std::nullopt;
  if (spec.headDim != 64 && spec.headDim != 128) return std::nullopt;

  M1TargetInfo m1 = M1TargetInfo::apple_m1_max();
  uint32_t simd = m1.simd_width;
  p.maxSmem = m1.max_threadgroup_memory_bytes;
  if (auto ts = mlir::tenon::lookupTargetSpec(opts.target.empty() ? "m1" : opts.target)) {
    simd = static_cast<uint32_t>(std::max<int64_t>(1, ts->collectiveWidth));
    p.maxSmem = static_cast<uint32_t>(ts->hardSramBytes);
  }
  p.mode = AttnMode::Fwd;
  p.fwdSched = FwdSchedule::SplitMSgmm;
  p.lifted = true;
  p.qName = *q; p.kName = *k; p.vName = *v; p.outName = *o;
  p.bm = spec.bm; p.bn = spec.bn; p.numSg = spec.numSg;
  p.tgThreads = p.numSg * simd;
  bool splitOk = p.numSg > 0u && p.numSg <= 8u && p.bm >= 8u * p.numSg &&
                 (p.bm % (8u * p.numSg)) == 0u && (p.bm / (8u * p.numSg)) <= 2u &&
                 p.bn >= 16u && (p.bn % 16u) == 0u && p.bm * 32u * 4u <= p.maxSmem &&
                 p.tgThreads <= m1.max_threads_per_threadgroup;
  if (!splitOk) return std::nullopt;
  if (spec.alibiArg) {
    unsigned ai = *spec.alibiArg;
    if (ai >= p.slots.size() || !p.slots[ai].is_pointer ||
        (p.slots[ai].dtype != ScalarDType::F32 && p.slots[ai].dtype != ScalarDType::F16))
      return std::nullopt;
    p.hasAlibi = true;
    p.alibiName = p.slots[ai].name;
    p.alibiHeadsExpr = std::to_string(spec.numQHeads) + "L";
  }
  p.generalTileN = 32u;
  p.bhExpr = "((long)tenon_npg.y)";
  p.lqExpr = spec.lqExpr;
  p.lkvExpr = spec.lkvExpr;
  p.dExpr = std::to_string(spec.headDim) + "L";
  p.dSpec = spec.headDim;
  p.hqExpr = std::to_string(spec.numQHeads) + "L";
  p.kvGroupSize = spec.kvGroupSize;
  p.causal = spec.causal;
  p.causalShiftExpr = spec.causalShiftExpr;
  p.scaleExpr = spec.scaleExpr;
  p.softcapExpr = spec.softcapExpr;
  p.windowExpr = spec.windowExpr;
  p.contigGuard = spec.contigGuard;
  p.qBaseExpr = spec.qBaseExpr; p.kBaseExpr = spec.kBaseExpr;
  p.vBaseExpr = spec.vBaseExpr; p.oBaseExpr = spec.oBaseExpr;
  p.qRsExpr = spec.qRsExpr; p.kRsExpr = spec.kRsExpr;
  p.vRsExpr = spec.vRsExpr; p.oRsExpr = spec.oRsExpr;
  p.qAl16 = getArgAlignment(funcOp, spec.qArg) >= 16;
  p.kAl16 = getArgAlignment(funcOp, spec.kArg) >= 16;
  p.vAl16 = getArgAlignment(funcOp, spec.vArg) >= 16;
  p.oAl16 = getArgAlignment(funcOp, spec.oArg) >= 16;
  p.qIdx32 = isArgIdx32Safe(funcOp, spec.qArg);
  p.kIdx32 = isArgIdx32Safe(funcOp, spec.kArg);
  p.vIdx32 = isArgIdx32Safe(funcOp, spec.vArg);

  TranslateResult result;
  result.ok = true;
  AttnEmitter emitter(funcOp.getName().str(), p);
  result.msl_source = emitter.emit();
  result.launch_spec.entry_name = funcOp.getName().str();
  result.launch_spec.tg_x = p.tgThreads;
  result.launch_spec.tg_y = 1u;
  result.launch_spec.tg_z = 1u;
  result.launch_spec.threadgroup_mem_bytes = 0u;
  result.launch_spec.vec_width = 2u;
  result.launch_spec.fast_math = true;
  result.launch_spec.param_slots = std::move(p.slots);
  BackendTelemetry &t = result.telemetry;
  t.translator = "MslOnlineAttnLifter";
  t.op_family = "attention";
  t.backend_path = "ssa_idiom_lift_split_m_sgmm";
  t.decision_branch = "ssa_idiom_lift_split_m_sgmm";
  t.reason = "bm=" + std::to_string(p.bm) + ",bn=" + std::to_string(p.bn) +
             ",num_sg=" + std::to_string(p.numSg) + ",d=" + std::to_string(spec.headDim) +
             ",kv_group=" + std::to_string(p.kvGroupSize) + ",causal=" + (p.causal ? "1" : "0");
  JsonObj fj;
  fj.u64("bm", p.bm)
      .u64("bn", p.bn)
      .u64("num_sg", p.numSg)
      .i64("head_dim", spec.headDim)
      .i64("kv_group_size", p.kvGroupSize)
      .boolean("causal", p.causal)
      .boolean("runtime_scale", !p.scaleExpr.empty());
  t.features_json = fj.finish();
  return result;
}

} // namespace tenon::m1::detail
