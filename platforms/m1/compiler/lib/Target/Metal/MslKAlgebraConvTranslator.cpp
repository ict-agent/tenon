#include "MslKAlgebraConvTranslator.hpp"
#include "MslBuilder.hpp"

#include "tenon-mlir/Dialects/TenonHL/TenonHLOps.h"
#include "tenon-mlir/Passes/ScheduleUtils.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace mlir;
using namespace mlir::tenon::hl;

namespace tenon::m1::detail {

namespace {

constexpr uint32_t kMaxSramBytes = 32768u;
constexpr uint32_t kMaxTgThreads = 1024u;

struct SpatialTailSpec {
  std::string kind;
  double postScale = 1.0;
  bool isMax() const { return kind == "spatial_global_max"; }
  bool isAvg() const { return kind == "spatial_global_avg_pool"; }
};

struct ConvDimSpec {
  std::string inExpr = "1L", outExpr = "1L";
  std::optional<int64_t> inConst;
  int32_t k = 1, s = 1, p = 0, d = 1, step = 1, delta = 1, nmax = 1;
  uint32_t tile = 1, ext = 1;
};

struct ParsedConv {
  uint32_t nd = 2; int32_t groups = 1; bool hasBias = false;
  std::array<unsigned, 4> pIdx{};
  std::string nE, cinE, coutE;
  std::optional<int64_t> cinC, coutC;
  std::array<ConvDimSpec, 3> dims{};
};

struct SgmmTile {
  uint32_t bm = 64, bn = 64, bk = 16, nSg = 4, sgM = 2, sgN = 2, nt = 128;
  uint32_t pad = 4, smem = 0, fm = 4, fnT = 4, sgR = 32, sgLd = 32, sgE = 1024;
  uint32_t wVpr = 4, xVpr = 16, wRs = 32, xRs = 8, wPer = 2, xPer = 2;
};

static bool isFloatDt(ScalarDType dt) { return dt == ScalarDType::F32 || dt == ScalarDType::F16; }
using mlir::tenon::dimAt;
static uint32_t fitDiv(uint32_t t, uint32_t b) {
  return static_cast<uint32_t>(mlir::tenon::fitDivisor(t, b));
}

static std::optional<size_t> findScalarSlotIdx(const std::vector<ParamSlot> &slots, StringRef pref, size_t fbOrd) {
  for (size_t i = 0; i < slots.size(); ++i)
    if (!slots[i].is_pointer && slots[i].name == pref) return i;
  size_t ord = 0;
  for (size_t i = 0; i < slots.size(); ++i)
    if (!slots[i].is_pointer && ord++ == fbOrd) return i;
  return std::nullopt;
}
static std::optional<std::string> findScalarSlot(const std::vector<ParamSlot> &slots, StringRef pref, size_t fbOrd) {
  auto idx = findScalarSlotIdx(slots, pref, fbOrd);
  return idx ? std::optional<std::string>(slots[*idx].name) : std::nullopt;
}

static bool parseConvCommon(func::FuncOp fn, ImplicitGemmConvOp conv, std::vector<ParamSlot> &slots, ParsedConv &pc, std::string &err) {
  (void)fn;
  pc.nd = static_cast<uint32_t>(conv.getNdim()); pc.groups = static_cast<int32_t>(conv.getGroups()); pc.hasBias = conv.getHasBias();
  size_t nPtr = pc.hasBias ? 4u : 3u;
  auto ins = conv.getInputs();
  if (pc.nd < 1u || pc.nd > 3u || pc.groups < 1 || ins.size() != nPtr + 3u + 2u * pc.nd) { err = "implicit_gemm_conv malformed"; return false; }
  for (size_t i = 0; i < nPtr; ++i) {
    auto p = resolvePtrArg(ins[i]);
    if (!p || *p >= slots.size() || !isFloatDt(slots[*p].dtype)) { err = "conv pointers must be f32 or f16 params"; return false; }
    pc.pIdx[i] = *p;
  }
  slots[pc.pIdx[2]].writable = true;
  auto nE = resolveScalarLong(ins[nPtr], slots), cinE = resolveScalarLong(ins[nPtr + 1u], slots, &pc.cinC),
       coutE = resolveScalarLong(ins[nPtr + 2u], slots, &pc.coutC);
  if (!nE || !cinE || !coutE) { err = "conv N/Cin/Cout must be scalar params or constants"; return false; }
  pc.nE = *nE; pc.cinE = *cinE; pc.coutE = *coutE;
  for (uint32_t i = 0; i < pc.nd; ++i) {
    ConvDimSpec &dm = pc.dims[3u - pc.nd + i];
    auto inE = resolveScalarLong(ins[nPtr + 3u + i], slots, &dm.inConst), outE = resolveScalarLong(ins[nPtr + 3u + pc.nd + i], slots);
    if (!inE || !outE) { err = "conv spatial dims must be scalar params or constants"; return false; }
    dm.inExpr = *inE; dm.outExpr = *outE;
    dm.k = static_cast<int32_t>(dimAt(conv.getKernelSize(), i, 1)); dm.s = static_cast<int32_t>(dimAt(conv.getStride(), i, 1));
    dm.p = static_cast<int32_t>(dimAt(conv.getPadding(), i, 0)); dm.d = static_cast<int32_t>(dimAt(conv.getDilation(), i, 1));
    if (dm.k < 1 || dm.s < 1 || dm.d < 1 || dm.p < 0) { err = "conv requires k/s/d >= 1 and p >= 0"; return false; }
    int32_t g = std::gcd(dm.s, dm.d); dm.step = dm.s / g; dm.delta = dm.d / g; dm.nmax = (dm.k + dm.step - 1) / dm.step;
  }
  return true;
}

static bool parseSpatialTail(func::FuncOp fn, std::optional<SpatialTailSpec> &out, std::string &err) {
  out.reset();
  auto d = fn->getAttrOfType<DictionaryAttr>("tenon.fused_tail");
  auto ka = d ? d.getAs<StringAttr>("kind") : StringAttr();
  if (!ka) return true;
  std::string k = toLowerSnake(ka.getValue());
  if (k.empty() || k == "none") return true;
  if (k != "spatial_global_avg_pool" && k != "spatial_global_sum" && k != "spatial_global_max") { err = "unsupported spatial fused_tail"; return false; }
  SpatialTailSpec sp{std::move(k), 1.0};
  if (auto fa = d.getAs<FloatAttr>("post_scale")) sp.postScale = fa.getValueAsDouble();
  out = std::move(sp);
  return true;
}

static bool parseAndValidateEpilogue(func::FuncOp fn, const std::vector<ParamSlot> &slots, std::vector<EpilogueStep> &steps, std::string &err) {
  parseEpilogueAttr(fn, steps);
  for (const auto &st : steps)
    if ((StringRef(st.op).ends_with("_bias") || StringRef(st.op).ends_with("_scalar") || StringRef(st.op).ends_with("_residual")) &&
        (st.argIdx < 0 || static_cast<size_t>(st.argIdx) >= slots.size())) { err = "epilogue arg_idx out of range"; return false; }
  return true;
}

static void defsI(MslBuilder &b, std::initializer_list<std::pair<const char *, int64_t>> list) {
  for (auto [n, v] : list) b.line(std::string("#define ") + n + " " + std::to_string(v));
}
static void defsS(MslBuilder &b, std::initializer_list<std::pair<const char *, std::string>> list) {
  for (auto [n, v] : list) b.line(std::string("#define ") + n + " " + v);
}
static std::string ld4Expr(ScalarDType dt) {
  return dt == ScalarDType::F16 ? "float4(half4(*(const device packed_half4*)(P)))" : "float4(*(const device packed_float4*)(P))";
}
static std::string ld4AlExpr(ScalarDType dt, bool aligned) {
  if (!aligned) return ld4Expr(dt);
  return dt == ScalarDType::F16 ? "float4(*(const device half4*)(P))" : "(*(const device float4*)(P))";
}
static std::string ld2Expr(ScalarDType dt) {
  return dt == ScalarDType::F16 ? "float2(half2(*(const device packed_half2*)(P)))" : "float2(*(const device packed_float2*)(P))";
}
static std::string st4Expr(ScalarDType dt) {
  return dt == ScalarDType::F16 ? "(*(device packed_half4*)(P) = packed_half4(half4(V)))" : "(*(device packed_float4*)(P) = packed_float4(V))";
}
static std::string st2Expr(ScalarDType dt) {
  return dt == ScalarDType::F16 ? "(*(device packed_half2*)(P) = packed_half2(half2(V)))" : "(*(device packed_float2*)(P) = packed_float2(V))";
}

static void finishSgmmGeometry(SgmmTile &t, uint32_t initPad, uint32_t tailF) {
  t.pad = initPad & ~1u;
  auto calcS = [&](uint32_t p) { return std::max(t.bm * (t.bk + p) + t.bk * (t.bn + p), t.sgE); };
  t.smem = calcS(t.pad);
  if ((t.smem + tailF) * 4u > kMaxSramBytes && t.pad > 4u) { t.pad = 4u; t.smem = calcS(t.pad); }
  if ((t.smem + tailF) * 4u > kMaxSramBytes && t.pad > 0u) { t.pad = 0u; t.smem = calcS(t.pad); }
  t.wVpr = t.bk / 4u; t.xVpr = t.bn / 4u; t.wRs = t.nt / t.wVpr; t.xRs = t.nt / t.xVpr;
  t.wPer = (t.bm * t.wVpr + t.nt - 1u) / t.nt; t.xPer = (t.bk * t.xVpr + t.nt - 1u) / t.nt;
}

static bool buildSgmmTile(func::FuncOp fn, uint32_t defBm, uint32_t defBn, uint32_t defBk, uint32_t defSg,
                          uint32_t initPad, uint32_t tailF, bool allowRect4Sg, SgmmTile &t, std::string &err) {
  t.bm = resolvePosConstexpr(fn, {"BLOCK_M", "BM"}, defBm); t.bn = resolvePosConstexpr(fn, {"BLOCK_N", "BN"}, defBn); t.bk = resolvePosConstexpr(fn, {"BLOCK_K", "BK"}, defBk);
  t.nSg = resolvePosConstexpr(fn, {"NUM_SG", "NUM_SIMDGROUPS"}, defSg) >= 8u ? 8u : 4u;
  if (!allowRect4Sg && t.bm == 16u && t.bn == 16u) t.nSg = 4u;
  t.sgM = (t.nSg == 8u) ? ((t.bm >= t.bn && t.bm >= 32u) ? 4u : 2u)
                        : (allowRect4Sg ? (t.bm == 32u && t.bn == 128u ? 1u : (t.bm == 128u && t.bn == 32u ? 4u : 2u)) : 2u);
  t.sgN = t.nSg / t.sgM; t.nt = t.nSg * 32u;
  auto okT = [](uint32_t v) { return v == 16u || v == 32u || v == 64u || v == 128u; };
  if (!okT(t.bm) || !okT(t.bn) || !(t.bk == 8u || t.bk == 16u || t.bk == 32u) ||
      t.bm < t.sgM * 8u || t.bn < t.sgN * 8u || (t.bm / (t.sgM * 8u)) * (t.bn / (t.sgN * 8u)) > 16u) {
    err = "SGMM tile unsupported; expected bm/bn in {16,32,64,128}, bk in {8,16,32}"; return false;
  }
  t.fm = t.bm / (t.sgM * 8u); t.fnT = t.bn / (t.sgN * 8u); t.sgR = t.fm * 8u; t.sgLd = t.fnT * 8u; t.sgE = t.sgR * t.sgLd;
  finishSgmmGeometry(t, initPad, tailF);
  if ((t.smem + tailF) * 4u > kMaxSramBytes || t.nt > kMaxTgThreads) { err = "SGMM tile exceeds M1 limits"; return false; }
  return true;
}

static void emitSgmmDefs(MslBuilder &b, const SgmmTile &t) {
  defsI(b, {{"M1_BM", t.bm}, {"M1_BN", t.bn}, {"M1_BK", t.bk}, {"M1_LDW", t.bk + t.pad}, {"M1_LDX", t.bn + t.pad},
            {"M1_SMEM", t.smem}, {"M1_NUM_SG", t.nSg}, {"M1_SG_N", t.sgN}, {"M1_NT", t.nt}, {"M1_FM", t.fm}, {"M1_FN", t.fnT},
            {"M1_W_VPR", t.wVpr}, {"M1_X_VPR", t.xVpr}, {"M1_W_RS", t.wRs}, {"M1_X_RS", t.xRs}, {"M1_W_PER", t.wPer}, {"M1_X_PER", t.xPer},
            {"M1_WG", t.wPer * t.wRs > t.bm ? 1 : 0}, {"M1_XG", t.xPer * t.xRs > t.bk ? 1 : 0},
            {"M1_SGR", t.sgR}, {"M1_SGL", t.sgLd}});
}

static void emitConvSwizzle2D(MslBuilder &b) {
  b.raw(R"MSL(
  const uint k_num_m = tenon_npg.y, k_num_n = tenon_npg.x;
  uint k_gx, k_gy;
  if (k_num_m == 1u) {
    k_gx = tenon_gid.x; k_gy = 0u;
  } else {
    const uint k_pid_sw = tenon_gid.y * k_num_n + tenon_gid.x;
    if (k_num_m <= 16u) {
      k_gx = k_pid_sw / k_num_m;
      k_gy = k_pid_sw - k_gx * k_num_m;
      if (k_gx & 1u) k_gy = k_num_m - 1u - k_gy;
    } else {
      const uint k_gm = 16u, k_gw = (k_num_n >= 64u) ? 6u : k_num_n;
      const uint k_npg_sw = k_num_m * k_gw, k_gid_sw = k_pid_sw / k_npg_sw;
      const uint k_fn_sw = k_gid_sw * k_gw, k_gsn = min(k_num_n - k_fn_sw, k_gw), k_rem_sw = k_pid_sw - k_gid_sw * k_npg_sw;
      const uint k_bnpg = k_gm * k_gsn, k_bid = k_rem_sw / k_bnpg, k_fm_sw = k_bid * k_gm;
      const uint k_gsm = min(k_num_m - k_fm_sw, k_gm), k_brem = k_rem_sw - k_bid * k_bnpg;
      const uint k_gx_loc = k_brem / k_gsm;
      uint k_gy_loc = k_brem - k_gx_loc * k_gsm;
      if ((k_fn_sw + k_gx_loc) & 1u) k_gy_loc = k_gsm - 1u - k_gy_loc;
      k_gx = k_fn_sw + k_gx_loc;
      k_gy = k_fm_sw + k_gy_loc;
    }
  }
)MSL");
}

static void emitCommonPtrDefs(MslBuilder &b, const ParsedConv &pc, const std::vector<ParamSlot> &slots) {
  defsS(b, {{"M1_X_PTR", slots[pc.pIdx[0]].name}, {"M1_W_PTR", slots[pc.pIdx[1]].name}, {"M1_O_PTR", slots[pc.pIdx[2]].name},
            {"M1_N_E", pc.nE}, {"M1_CIN_E", pc.cinE}, {"M1_COUT_E", pc.coutE},
            {"M1_DIN_E", pc.dims[0].inExpr}, {"M1_HIN_E", pc.dims[1].inExpr}, {"M1_WIN_E", pc.dims[2].inExpr},
            {"M1_DOUT_E", pc.dims[0].outExpr}, {"M1_HOUT_E", pc.dims[1].outExpr}, {"M1_WOUT_E", pc.dims[2].outExpr}});
  if (pc.hasBias) defsS(b, {{"M1_B_PTR", slots[pc.pIdx[3]].name}});
  defsI(b, {{"M1_HAS_BIAS", pc.hasBias ? 1 : 0}});
}

static void emitEpilogueMacro(MslBuilder &b, const std::vector<EpilogueStep> &steps, const std::vector<ParamSlot> &slots) {
  if (steps.empty()) { defsI(b, {{"M1_HAS_EPI", 0}}); defsS(b, {{"M1_EPI(V, CH, IDX)", "do {} while (0)"}}); return; }
  for (const auto &st : steps) {
    if (st.op == "gelu") b.requireErf();
    else if (st.op == "tanh" || st.op == "gelu_tanh" || st.op == "mish") b.requireTanh();
    else if (st.op == "min_bias" || st.op == "max_bias") b.requireNanMinMax();
  }
  MslBuilder tmp; emitEpilogueDag(tmp, steps, "m1_ev_", "(CH)", "(IDX)", slots);
  std::string body = tmp.bodyStr(), macro = "#define M1_EPI(V, CH, IDX) do { float m1_ev_ = (V);";
  for (size_t pos = 0; pos < body.size();) {
    size_t nl = body.find('\n', pos); if (nl == std::string::npos) nl = body.size();
    if (nl > pos) macro += " \\\n  " + body.substr(pos, nl - pos);
    pos = nl + 1;
  }
  defsI(b, {{"M1_HAS_EPI", 1}}); b.raw(macro + " \\\n  (V) = m1_ev_; } while (0)\n");
}

static void emitSpatialTailMacros(MslBuilder &b, const std::optional<SpatialTailSpec> &tail,
                                  const char *maxScaleGuard = "tenon_npg.x == 1u") {
  if (!tail) {
    defsI(b, {{"M1_HAS_TAIL", 0}});
    defsS(b, {{"M1_TAIL_INIT", "0.0f"}, {"M1_TAIL_COMB(A, B)", "((A) + (B))"}, {"M1_TAIL_SIMD(V)", "simd_sum(V)"}, {"M1_TAIL_FIN(V, PLANE)", "do {} while (0)"}});
    return;
  }
  defsI(b, {{"M1_HAS_TAIL", 1}});
  if (tail->isMax()) {
    b.requireSimdNanMax();
    defsS(b, {{"M1_TAIL_INIT", "(-INFINITY)"}, {"M1_TAIL_COMB(A, B)", "tenon_nanmax((A), (B))"}, {"M1_TAIL_SIMD(V)", "tenon_simd_nanmax(V)"}});
  } else {
    defsS(b, {{"M1_TAIL_INIT", "0.0f"}, {"M1_TAIL_COMB(A, B)", "((A) + (B))"}, {"M1_TAIL_SIMD(V)", "simd_sum(V)"}});
  }
  std::string ps = formatExactFloatLiteral(tail->postScale); bool hasSc = (tail->postScale != 1.0);
  defsS(b, {{"M1_TAIL_FIN(V, PLANE)", tail->isAvg() ? ("do { (V) *= (" + ps + " / float(PLANE)); } while (0)")
                : ((tail->isMax() && hasSc && maxScaleGuard) ? (std::string("do { if (") + maxScaleGuard + ") (V) *= " + ps + "; } while (0)")
                : (hasSc ? ("do { (V) *= " + ps + "; } while (0)") : "do {} while (0)"))}});
}

static bool failResult(CompiledMSL &r, std::string msg) { r.ok = false; r.error = std::move(msg); return true; }
static bool finishResult(func::FuncOp fn, MslBuilder &b, uint32_t tgX, uint32_t tgY, uint32_t vecW,
                         const CompileOptions &opts, std::vector<ParamSlot> slots, CompiledMSL &r) {
  r.ok = true; r.msl_source = b.finish(); r.launch_spec.entry_name = fn.getName().str();
  r.launch_spec.tg_x = tgX; r.launch_spec.tg_y = tgY; r.launch_spec.tg_z = 1u;
  r.launch_spec.threadgroup_mem_bytes = 0u; r.launch_spec.vec_width = vecW;
  r.launch_spec.fast_math = opts.fast_math; r.launch_spec.param_slots = std::move(slots);
  return true;
}

static constexpr const char *kSgmmHelpers = R"MSL(
static inline void m1_zero_acc(thread simdgroup_float8x8 (&acc)[M1_FM][M1_FN]) {
#pragma unroll
  for (uint i = 0u; i < M1_FM; ++i)
#pragma unroll
    for (uint j = 0u; j < M1_FN; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
}
static inline void m1_sgmm_mma(thread simdgroup_float8x8 (&acc)[M1_FM][M1_FN], threadgroup const float* sw, threadgroup const float* sx, int sgr, int sgc) {
#pragma unroll
  for (uint kk = 0u; kk < M1_BK; kk += 8u) {
    simdgroup_float8x8 fa[2], fb[M1_FN]; simdgroup_load(fa[0], sw + sgr * M1_LDW + kk, M1_LDW);
#pragma unroll
    for (uint j = 0u; j < M1_FN; ++j) simdgroup_load(fb[j], sx + kk * M1_LDX + sgc + j * 8u, M1_LDX);
#pragma unroll
    for (uint i = 0u; i < M1_FM; ++i) {
      if (i + 1u < M1_FM) simdgroup_load(fa[(i + 1u) & 1u], sw + (sgr + int((i + 1u) * 8u)) * M1_LDW + kk, M1_LDW);
#pragma unroll
      for (uint j = 0u; j < M1_FN; ++j) simdgroup_multiply_accumulate(acc[i][j], fa[i & 1u], fb[j], acc[i][j]);
    }
  }
}
)MSL";

static constexpr const char *kSgmmMma2Helpers = R"MSL(
static inline void m1_zero_acc2(thread float2 (&acc)[M1_FM][M1_FN]) {
#pragma unroll
  for (uint i = 0u; i < M1_FM; ++i)
#pragma unroll
    for (uint j = 0u; j < M1_FN; ++j) acc[i][j] = float2(0.0f);
}
static inline void m1_sgmm_mma2(thread float2 (&acc)[M1_FM][M1_FN], threadgroup const float* sw, threadgroup const float* sx, uint sgr, uint sgc, uint fr, uint fc) {
#if M1_PIPE_KS
  float2 fb[M1_FN], fa[M1_FM], nb[M1_FN];
#pragma unroll
  for (uint j = 0u; j < M1_FN; ++j)
    fb[j] = *(threadgroup const float2*)(sx + fr * M1_LDX + sgc + j * 8u + fc);
#pragma unroll
  for (uint i = 0u; i < M1_FM; ++i)
    fa[i] = *(threadgroup const float2*)(sw + (sgr + i * 8u + fr) * M1_LDW + fc);
#pragma unroll
  for (uint kk = 0u; kk < M1_BK; kk += 8u) {
    const bool hasNext = (kk + 8u < M1_BK);
    if (hasNext) {
#pragma unroll
      for (uint j = 0u; j < M1_FN; ++j)
        nb[j] = *(threadgroup const float2*)(sx + (kk + 8u + fr) * M1_LDX + sgc + j * 8u + fc);
    }
#pragma unroll
    for (uint i = 0u; i < M1_FM; ++i) {
#pragma unroll
      for (uint j = 0u; j < M1_FN; ++j) acc[i][j] = tenon_mma2_f32(fa[i], fb[j], acc[i][j]);
      if (hasNext)
        fa[i] = *(threadgroup const float2*)(sw + (sgr + i * 8u + fr) * M1_LDW + kk + 8u + fc);
    }
    if (hasNext) {
#pragma unroll
      for (uint j = 0u; j < M1_FN; ++j) fb[j] = nb[j];
    }
  }
#else
#pragma unroll
  for (uint kk = 0u; kk < M1_BK; kk += 8u) {
    float2 fb[M1_FN];
#pragma unroll
    for (uint j = 0u; j < M1_FN; ++j)
      fb[j] = *(threadgroup const float2*)(sx + (kk + fr) * M1_LDX + sgc + j * 8u + fc);
    float2 fa_c = *(threadgroup const float2*)(sw + (sgr + fr) * M1_LDW + kk + fc), fa_n = float2(0.0f);
#pragma unroll
    for (uint i = 0u; i < M1_FM; ++i) {
      if (i + 1u < M1_FM)
        fa_n = *(threadgroup const float2*)(sw + (sgr + (i + 1u) * 8u + fr) * M1_LDW + kk + fc);
#pragma unroll
      for (uint j = 0u; j < M1_FN; ++j) acc[i][j] = tenon_mma2_f32(fa_c, fb[j], acc[i][j]);
      if (i + 1u < M1_FM) fa_c = fa_n;
    }
  }
#endif
}
)MSL";

// ============================================================================
// Template 4: Depthwise 2D Convolution (reg_sw / sram / direct)
// ============================================================================

static bool emitDepthwise2D(func::FuncOp fn, ImplicitGemmConvOp conv, std::vector<ParamSlot> &slots,
                            const CompileOptions &opts, CompiledMSL &result, BackendTelemetry *telem) {
  if (conv.getTransposed() || conv.getNdim() != 2 || conv.getKernelSize().empty())
    return failResult(result, "depthwise conv requires non-transposed 2D with explicit kernel_size");
  int32_t kh = static_cast<int32_t>(dimAt(conv.getKernelSize(), 0, 1)), kw = static_cast<int32_t>(dimAt(conv.getKernelSize(), 1, 1));
  int32_t sh = static_cast<int32_t>(dimAt(conv.getStride(), 0, 1)), sw = static_cast<int32_t>(dimAt(conv.getStride(), 1, 1));
  int32_t ph = static_cast<int32_t>(dimAt(conv.getPadding(), 0, 0)), pw = static_cast<int32_t>(dimAt(conv.getPadding(), 1, 0));
  int32_t dh = static_cast<int32_t>(dimAt(conv.getDilation(), 0, 1)), dw = static_cast<int32_t>(dimAt(conv.getDilation(), 1, 1));
  if (kh < 1 || kw < 1 || sh < 1 || sw < 1 || ph < 0 || pw < 0 || dh < 1 || dw < 1 || int64_t(kh) * kw > 256)
    return failResult(result, "depthwise conv invalid kernel/stride/padding/dilation or taps > 256");

  bool hasBias = conv.getHasBias(); size_t nPtr = hasBias ? 4u : 3u; auto ins = conv.getInputs();
  if (ins.size() != nPtr + 6u && ins.size() != nPtr + 7u) return failResult(result, "depthwise conv expects 6 or 7 shape operands");
  std::array<unsigned, 4> pIdx{};
  for (size_t i = 0; i < nPtr; ++i) { auto p = resolvePtrArg(ins[i]); if (!p || *p >= slots.size()) return failResult(result, "depthwise pointer invalid"); pIdx[i] = *p; }
  ScalarDType dt = slots[pIdx[0]].dtype;
  if (!isFloatDt(dt)) return failResult(result, "depthwise conv requires f32 or f16 pointers");
  for (size_t i = 1; i < nPtr; ++i) if (slots[pIdx[i]].dtype != dt) return failResult(result, "depthwise element types must match");
  slots[pIdx[2]].writable = true;

  std::vector<std::string> d;
  for (size_t i = nPtr; i < ins.size(); ++i) { auto e = resolveScalarLong(ins[i], slots); if (!e) return failResult(result, "depthwise shape operand invalid"); d.push_back(*e); }
  size_t at = 0; std::string nE = d[at++], cinE = d[at++], coutE = (d.size() == 7u) ? d[at++] : cinE;
  std::string hinE = d[at++], winE = d[at++], houtE = d[at++], woutE = d[at++];

  uint32_t bw = resolvePosConstexpr(fn, {"BLOCK_W"}, 64u), bh = resolvePosConstexpr(fn, {"BLOCK_H"}, 32u), vecW = resolvePosConstexpr(fn, {"VEC_W"}, 0u), rhHint = resolvePosConstexpr(fn, {"ROWS_PER_THREAD"}, 0u);
  int mode = 0; uint32_t tx = 32u, ty = 8u, rh = 1u; int64_t haloW = 1, haloH = 1;
  if ((vecW == 4u || bw >= 128u) && sh == 1 && sw == 1 && dh == 1 && dw == 1 && kh <= 15 && kw <= 15 && bw >= 4u && bw <= 128u && !(bw % 4u)) {
    tx = bw / 4u;
    rh = std::clamp<uint32_t>(rhHint > 0u ? rhHint : (bh >= 64u ? 16u : (bh >= 32u ? 8u : (bh >= 8u ? 4u : 1u))), 1u, bh);
    while (rh > 1u && (bh % rh)) --rh;
    ty = bh / rh; if (tx * ty <= kMaxTgThreads) mode = 2;
  }
  if (mode != 2) {
    tx = fitDiv(32u, bw); ty = fitDiv(8u, bh);
    if (tx * ty > kMaxTgThreads) return failResult(result, "depthwise conv threadgroup > 1024");
    haloW = int64_t(bw - 1u) * sw + int64_t(dw) * (kw - 1) + 1; haloH = int64_t(bh - 1u) * sh + int64_t(dh) * (kh - 1) + 1;
    mode = (haloW * haloH * (dt == ScalarDType::F16 ? 2 : 4) <= 16384) ? 1 : 0;
  }

  MslBuilder b;
  defsI(b, {{"M1_DW_MODE", mode}, {"M1_TX", tx}, {"M1_TY", ty}, {"M1_BW", bw}, {"M1_BH", bh}, {"M1_RH", rh}, {"M1_KH", kh}, {"M1_KW", kw},
            {"M1_SH", sh}, {"M1_SWD", sw}, {"M1_PH", ph}, {"M1_PW", pw}, {"M1_DH", dh}, {"M1_DW", dw}, {"M1_NW", 4 + kw - 1},
            {"M1_NW4", ((4 + kw - 1) / 4) * 4}, {"M1_HW", haloW}, {"M1_HH", haloH}, {"M1_CHECK_IH", ph > 0 ? 1 : 0}, {"M1_HAS_BIAS", hasBias ? 1 : 0}});
  defsS(b, {{"M1_ELEM", scalarDTypeToMsl(dt)}, {"M1_LD4(P)", ld4Expr(dt)}, {"M1_LD2(P)", ld2Expr(dt)}, {"M1_ST4(P, V)", st4Expr(dt)},
            {"M1_X_PTR", slots[pIdx[0]].name}, {"M1_W_PTR", slots[pIdx[1]].name}, {"M1_O_PTR", slots[pIdx[2]].name}, {"M1_N_E", nE},
            {"M1_CIN_E", cinE}, {"M1_COUT_E", coutE}, {"M1_HIN_E", hinE}, {"M1_WIN_E", winE}, {"M1_HOUT_E", houtE}, {"M1_WOUT_E", woutE}});
  if (hasBias) defsS(b, {{"M1_B_PTR", slots[pIdx[3]].name}});

  if (mode == 2) {
    b.raw(R"MSL(
static inline void m1_dw_ld(device const M1_ELEM* rp, long iw0, long Win, bool x_in, thread float (&r)[M1_NW]) {
  if (x_in) {
    device const M1_ELEM* p = rp + iw0;
#pragma unroll
    for (int j = 0; j < M1_NW4; j += 4) { const float4 v = M1_LD4(p + j); r[j] = v.x; r[j + 1] = v.y; r[j + 2] = v.z; r[j + 3] = v.w; }
#if (M1_NW - M1_NW4) >= 2
    { const float2 v = M1_LD2(p + M1_NW4); r[M1_NW4] = v.x; r[M1_NW4 + 1] = v.y; }
#endif
#if (M1_NW & 1) != 0
    r[M1_NW - 1] = float(p[M1_NW - 1]);
#endif
  } else {
#pragma unroll
    for (int k = 0; k < M1_NW; ++k) { const long iw = iw0 + k; r[k] = (iw >= 0L && iw < Win) ? float(rp[iw]) : 0.0f; }
  }
}
static inline void m1_dw_c1d(thread float4& acc, thread const float (&r)[M1_NW], thread const float (&wr)[M1_KH * M1_KW], int khi) {
#pragma unroll
  for (int kw = 0; kw < M1_KW; ++kw) acc = fma(float4(r[kw], r[kw + 1], r[kw + 2], r[kw + 3]), float4(wr[khi * M1_KW + kw]), acc);
}
#if M1_KH > 1
static inline void m1_dw_shift(thread float4 (&acc)[M1_KH - 1], thread float4& out, thread const float (&r)[M1_NW], thread const float (&wr)[M1_KH * M1_KW], float bv) {
  m1_dw_c1d(out, r, wr, M1_KH - 1);
#if M1_KH > 2
#pragma unroll
  for (int j = 0; j < M1_KH - 2; ++j) { acc[j] = acc[j + 1]; m1_dw_c1d(acc[j], r, wr, M1_KH - 2 - j); }
#endif
  acc[M1_KH - 2] = float4(bv); m1_dw_c1d(acc[M1_KH - 2], r, wr, 0);
}
static inline void m1_dw_prefill(thread float4 (&acc)[M1_KH - 1], device const M1_ELEM* xb, long ohb, long iw0, long Hi, long Wi, bool fast, bool xin, thread const float (&wr)[M1_KH * M1_KW], float bv) {
#pragma unroll
  for (int s = 0; s < M1_KH - 1; ++s) acc[s] = float4(bv);
#pragma unroll
  for (int pr = 0; pr < M1_KH - 1; ++pr) {
    const long ih = ohb - M1_PH + pr;
    if (fast || !M1_CHECK_IH || (ih >= 0L && ih < Hi)) {
      float r[M1_NW]; m1_dw_ld(xb + ih * Wi, iw0, Wi, fast || xin, r);
#pragma unroll
      for (int k = 0; k <= pr; ++k) m1_dw_c1d(acc[pr - k], r, wr, k);
    }
  }
}
#endif
)MSL");
  }

  BuiltinUsage bu; bu.gid = bu.tid3 = true;
  emitKernelSignature(b, fn.getName().str(), slots, bu, tx * ty);
  b.raw(R"MSL(
  const long k_N = M1_N_E, k_Ci = M1_CIN_E, k_Co = M1_COUT_E, k_Hi = M1_HIN_E, k_Wi = M1_WIN_E, k_Ho = M1_HOUT_E, k_Wo = M1_WOUT_E;
  const long k_z = long(tenon_gid.z); if (k_z >= k_N * k_Co) return;
  const long k_n = k_z / k_Co, k_co = k_z - k_n * k_Co, k_ci = k_co / max(k_Co / k_Ci, 1L), k_ow0 = long(tenon_gid.x) * M1_BW, k_oh0 = long(tenon_gid.y) * M1_BH;
  device const M1_ELEM* k_xb = M1_X_PTR + (k_n * k_Ci + k_ci) * (k_Hi * k_Wi); device M1_ELEM* k_ob = M1_O_PTR + k_z * (k_Ho * k_Wo);
  float k_wr[M1_KH * M1_KW];
#pragma unroll
  for (int i = 0; i < M1_KH * M1_KW; ++i) k_wr[i] = float(M1_W_PTR[k_co * (M1_KH * M1_KW) + i]);
#if M1_HAS_BIAS
  const float k_bv = float(M1_B_PTR[k_co]);
#else
  const float k_bv = 0.0f;
#endif
#if M1_DW_MODE == 2
  const long k_ow = k_ow0 + long(tenon_tid3.x) * 4L, k_ohb = k_oh0 + long(tenon_tid3.y) * M1_RH;
  if (k_ow >= k_Wo || k_ohb >= k_Ho) return;
  const int k_rows = int(min(long(M1_RH), k_Ho - k_ohb)); const long k_iw0 = k_ow - M1_PW;
  const bool k_xin = (k_iw0 >= 0L) && (k_iw0 + M1_NW <= k_Wi), k_ofull = (k_ow + 4L <= k_Wo);
  if (k_xin && k_ofull && (!M1_CHECK_IH || (k_ohb - M1_PH >= 0L && k_ohb + k_rows - 1L - M1_PH + (M1_KH - 1) < k_Hi))) {
    device const M1_ELEM* k_rs = k_xb + (k_ohb - M1_PH + (M1_KH - 1)) * k_Wi + k_iw0; device M1_ELEM* k_op = k_ob + k_ohb * k_Wo + k_ow;
#if M1_KH == 1
    for (int ry = 0; ry < k_rows; ++ry) { float4 o = float4(k_bv); float r[M1_NW]; m1_dw_ld(k_rs, 0L, k_Wi, true, r); m1_dw_c1d(o, r, k_wr, 0); M1_ST4(k_op, o); k_rs += k_Wi; k_op += k_Wo; }
#else
    float4 k_acc[M1_KH - 1]; m1_dw_prefill(k_acc, k_xb, k_ohb, k_iw0, k_Hi, k_Wi, true, true, k_wr, k_bv);
    for (int ry = 0; ry < k_rows; ++ry) { float4 o = k_acc[0]; float r[M1_NW]; m1_dw_ld(k_rs, 0L, k_Wi, true, r); m1_dw_shift(k_acc, o, r, k_wr, k_bv); M1_ST4(k_op, o); k_rs += k_Wi; k_op += k_Wo; }
#endif
    return;
  }
#if M1_KH > 1
  float4 k_acc[M1_KH - 1]; m1_dw_prefill(k_acc, k_xb, k_ohb, k_iw0, k_Hi, k_Wi, false, k_xin, k_wr, k_bv);
#endif
  for (int ry = 0; ry < k_rows; ++ry) {
    const long k_oh = k_ohb + ry, k_ih = k_oh - M1_PH + (M1_KH - 1);
#if M1_KH == 1
    float4 k_out = float4(k_bv);
    if (!M1_CHECK_IH || (k_ih >= 0L && k_ih < k_Hi)) { float r[M1_NW]; m1_dw_ld(k_xb + k_ih * k_Wi, k_iw0, k_Wi, k_xin, r); m1_dw_c1d(k_out, r, k_wr, 0); }
#else
    float4 k_out = k_acc[0];
    if (!M1_CHECK_IH || (k_ih >= 0L && k_ih < k_Hi)) { float r[M1_NW]; m1_dw_ld(k_xb + k_ih * k_Wi, k_iw0, k_Wi, k_xin, r); m1_dw_shift(k_acc, k_out, r, k_wr, k_bv); }
    else {
#if M1_KH > 2
#pragma unroll
      for (int j = 0; j < M1_KH - 2; ++j) k_acc[j] = k_acc[j + 1];
#endif
      k_acc[M1_KH - 2] = float4(k_bv);
    }
#endif
    device M1_ELEM* k_op = k_ob + k_oh * k_Wo + k_ow;
    if (k_ofull) { M1_ST4(k_op, k_out); }
    else { k_op[0] = M1_ELEM(k_out.x); if (k_ow + 1L < k_Wo) k_op[1] = M1_ELEM(k_out.y); if (k_ow + 2L < k_Wo) k_op[2] = M1_ELEM(k_out.z); }
  }
#elif M1_DW_MODE == 1
  threadgroup M1_ELEM k_sm[M1_HH * M1_HW]; const long k_ih0 = k_oh0 * M1_SH - M1_PH, k_iw0 = k_ow0 * M1_SWD - M1_PW;
  for (int i = int(tenon_tid3.y) * M1_TX + int(tenon_tid3.x); i < M1_HH * M1_HW; i += M1_TX * M1_TY) {
    const int r = i / M1_HW, c = i - r * M1_HW; const long ih = k_ih0 + r, iw = k_iw0 + c;
    k_sm[i] = (ih >= 0L && ih < k_Hi && iw >= 0L && iw < k_Wi) ? k_xb[ih * k_Wi + iw] : M1_ELEM(0);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int vy = 0; vy < M1_BH / M1_TY; ++vy) {
    const int ly = int(tenon_tid3.y) + vy * M1_TY; const long oh = k_oh0 + ly; if (oh >= k_Ho) break;
    for (int vx = 0; vx < M1_BW / M1_TX; ++vx) {
      const int lx = int(tenon_tid3.x) + vx * M1_TX; const long ow = k_ow0 + lx; if (ow >= k_Wo) break;
      float acc = k_bv; const int base = ly * M1_SH * M1_HW + lx * M1_SWD;
#pragma unroll
      for (int kh = 0; kh < M1_KH; ++kh)
#pragma unroll
        for (int kw = 0; kw < M1_KW; ++kw) acc = fma(k_wr[kh * M1_KW + kw], float(k_sm[base + kh * M1_DH * M1_HW + kw * M1_DW]), acc);
      k_ob[oh * k_Wo + ow] = M1_ELEM(acc);
    }
  }
#else
  for (int vy = 0; vy < M1_BH / M1_TY; ++vy) {
    const long oh = k_oh0 + int(tenon_tid3.y) + vy * M1_TY; if (oh >= k_Ho) break;
    for (int vx = 0; vx < M1_BW / M1_TX; ++vx) {
      const long ow = k_ow0 + int(tenon_tid3.x) + vx * M1_TX; if (ow >= k_Wo) break;
      float acc = k_bv; const long ih0 = oh * M1_SH - M1_PH, iw0 = ow * M1_SWD - M1_PW;
      for (int kh = 0; kh < M1_KH; ++kh) {
        const long ih = ih0 + kh * M1_DH; if (ih < 0L || ih >= k_Hi) continue;
        device const M1_ELEM* row = k_xb + ih * k_Wi;
        for (int kw = 0; kw < M1_KW; ++kw) { const long iw = iw0 + kw * M1_DW; if (iw >= 0L && iw < k_Wi) acc = fma(k_wr[kh * M1_KW + kw], float(row[iw]), acc); }
      }
      k_ob[oh * k_Wo + ow] = M1_ELEM(acc);
    }
  }
#endif
}
)MSL");
  if (telem) {
    telem->translator = "MslKAlgebraConvTranslator";
    telem->op_family = "conv_depthwise";
    std::string br = (mode == 2) ? "conv_dw2d_reg_sw" : ((mode == 1) ? "conv_dw2d_sram" : "conv_dw2d_direct");
    telem->backend_path = br;
    telem->decision_branch = br;
    telem->reason = "dw_mode=" + std::to_string(mode) + ",kh=" + std::to_string(kh) + ",kw=" + std::to_string(kw);
    JsonObj fj;
    fj.i64("mode", mode).i64("kh", kh).i64("kw", kw).i64("sh", sh).i64("sw", sw)
      .u64("bw", bw).u64("bh", bh).u64("tx", tx).u64("ty", ty).u64("rh", rh)
      .i64("sram_bytes", mode == 1 ? haloW * haloH * (dt == ScalarDType::F16 ? 2 : 4) : 0);
    telem->features_json = fj.finish();
  }
  return finishResult(fn, b, tx, ty, mode == 2 ? 4u : 1u, opts, std::move(slots), result);
}

// ============================================================================
// Template 2: Winograd F(2x2, 3x3) & 3-Stage F(4x4, 3x3)
// ============================================================================

static bool emitWinograd(func::FuncOp fn, ImplicitGemmConvOp conv, std::vector<ParamSlot> &slots,
                         const std::vector<EpilogueStep> &epi, const std::optional<SpatialTailSpec> &tail,
                         int64_t winoMode, const CompileOptions &opts, CompiledMSL &result, BackendTelemetry *telem) {
  ParsedConv pc; std::string err;
  if (!parseConvCommon(fn, conv, slots, pc, err)) return failResult(result, err);
  if (pc.nd != 2u || pc.groups != 1 || pc.dims[1].k != 3 || pc.dims[2].k != 3 || pc.dims[1].s != 1 || pc.dims[2].s != 1 ||
      pc.dims[1].d != 1 || pc.dims[2].d != 1 || slots[pc.pIdx[0]].dtype != ScalarDType::F32 ||
      slots[pc.pIdx[1]].dtype != ScalarDType::F32 || slots[pc.pIdx[2]].dtype != ScalarDType::F32)
    return failResult(result, "Winograd requires 2D f32 3x3 s=1 d=1 groups=1");
  int32_t ph = pc.dims[1].p, pw = pc.dims[2].p;
  if (conv.getTransposed()) { if (ph > 2 || pw > 2) return failResult(result, "transposed Winograd requires p <= 2"); ph = 2 - ph; pw = 2 - pw; }

  MslBuilder b; emitCommonPtrDefs(b, pc, slots); defsI(b, {{"M1_PH", ph}, {"M1_PW", pw}});

  if (winoMode == 10 || winoMode == 12) {
    if (tail) return failResult(result, "fused_tail unsupported on 3-stage Winograd F(4x4,3x3)");
    auto rs = findScalarSlot(slots, "row_start", 0u), cr = findScalarSlot(slots, "chunk_rows", 1u), pl = findScalarSlot(slots, "p_ld", 2u);
    if (!rs || !cr || !pl) return failResult(result, "Winograd 4x3 input/output requires (row_start, chunk_rows, p_ld)");
    defsS(b, {{"M1_ROW_START", *rs}, {"M1_CHUNK_ROWS", *cr}, {"M1_PLD", *pl}});
    if (winoMode == 12) emitEpilogueMacro(b, epi, slots);
    b.raw(winoMode == 10 ? R"MSL(
static inline void m1_bt6(float x0, float x1, float x2, float x3, float x4, float x5, thread float (&o)[6]) {
  const float a1 = x4 - 4.0f * x2, b1 = x3 - 4.0f * x1, a2 = x4 - x2, b2 = 2.0f * (x3 - x1);
  o[0] = 4.0f * x0 - 5.0f * x2 + x4; o[1] = a1 + b1; o[2] = a1 - b1; o[3] = a2 + b2; o[4] = a2 - b2; o[5] = 4.0f * x1 - 5.0f * x3 + x5;
}
)MSL" : R"MSL(
static inline float4 m1_at6(float m0, float m1, float m2, float m3, float m4, float m5) {
  const float p12 = m1 + m2, m12 = m1 - m2, p34 = m3 + m4, m34 = m3 - m4;
  return float4(m0 + p12 + p34, m12 + 2.0f * m34, p12 + 4.0f * p34, m12 + 8.0f * m34 + m5);
}
)MSL");
    bool winoFm = true;
    if (auto ov = lookupPassOverrideBool(opts.pass_overrides, "wino_fm")) winoFm = *ov;
    CompileOptions wOpts = opts;
    wOpts.fast_math = opts.fast_math || winoFm;
    bool oAl16 = (getArgAlignment(fn, pc.pIdx[2]) >= 16);
    defsI(b, {{"M1_O_AL16", oAl16 ? 1 : 0}});
    BuiltinUsage bu; bu.gid = bu.tid = true; emitKernelSignature(b, fn.getName().str(), slots, bu, 64u);
    b.raw(winoMode == 10 ? R"MSL(
  (void)M1_W_PTR;
  const int k_Ci = int(M1_CIN_E), k_Hi = int(M1_HIN_E), k_Wi = int(M1_WIN_E), k_Th = (int(M1_HOUT_E) + 3) >> 2, k_Tw = (int(M1_WOUT_E) + 3) >> 2;
  const int k_tx = int(tenon_gid.x) * 64 + int(tenon_tid), k_rloc = int(tenon_gid.y), k_ci = int(tenon_gid.z);
  if (k_ci >= k_Ci || k_rloc >= int(M1_CHUNK_ROWS) || k_tx >= k_Tw) return;
  const int k_rg = int(M1_ROW_START) + k_rloc, k_n = k_rg / k_Th, k_ty = k_rg - k_n * k_Th, k_ih0 = k_ty * 4 - M1_PH, k_iw0 = k_tx * 4 - M1_PW;
  device const float* k_xc = M1_X_PTR + (long(k_n) * long(k_Ci) + long(k_ci)) * (long(k_Hi) * long(k_Wi));
  float k_t[6][6];
  if (k_ih0 >= 0 && k_ih0 + 5 < k_Hi && k_iw0 >= 0 && k_iw0 + 5 < k_Wi) {
    device const float* k_xp = k_xc + long(k_ih0) * long(k_Wi) + long(k_iw0);
#pragma unroll
    for (int r = 0; r < 6; ++r) {
      float4 a = float4(*(const device packed_float4*)(k_xp + long(r) * long(k_Wi))); float2 b = float2(*(const device packed_float2*)(k_xp + long(r) * long(k_Wi) + 4L));
      k_t[r][0] = a.x; k_t[r][1] = a.y; k_t[r][2] = a.z; k_t[r][3] = a.w; k_t[r][4] = b.x; k_t[r][5] = b.y;
    }
  } else {
#pragma unroll
    for (int r = 0; r < 6; ++r) {
      const bool ok = uint(k_ih0 + r) < uint(k_Hi); device const float* xr = k_xc + long(k_ih0 + r) * long(k_Wi);
#pragma unroll
      for (int c = 0; c < 6; ++c) k_t[r][c] = (ok && uint(k_iw0 + c) < uint(k_Wi)) ? xr[k_iw0 + c] : 0.0f;
    }
  }
#pragma unroll
  for (int c = 0; c < 6; ++c) { float o[6]; m1_bt6(k_t[0][c], k_t[1][c], k_t[2][c], k_t[3][c], k_t[4][c], k_t[5][c], o); for (int r = 0; r < 6; ++r) k_t[r][c] = o[r]; }
  const long k_pld = long(M1_PLD), k_astr = long(k_Ci) * k_pld + 64L;
  device float* k_vp = M1_O_PTR + long(k_ci) * k_pld + long(k_rloc) * long(k_Tw) + long(k_tx);
#pragma unroll
  for (int r = 0; r < 6; ++r) {
    float o[6]; m1_bt6(k_t[r][0], k_t[r][1], k_t[r][2], k_t[r][3], k_t[r][4], k_t[r][5], o);
#pragma unroll
    for (int c = 0; c < 6; ++c) { *k_vp = o[c]; k_vp += k_astr; }
  }
}
)MSL" : R"MSL(
  (void)M1_W_PTR;
  const int k_Co = int(M1_COUT_E), k_Ho = int(M1_HOUT_E), k_Wo = int(M1_WOUT_E), k_Th = (k_Ho + 3) >> 2, k_Tw = (k_Wo + 3) >> 2;
  const int k_tx = int(tenon_gid.x) * 64 + int(tenon_tid), k_rloc = int(tenon_gid.y), k_co = int(tenon_gid.z);
  if (k_co >= k_Co || k_rloc >= int(M1_CHUNK_ROWS) || k_tx >= k_Tw) return;
  const int k_rg = int(M1_ROW_START) + k_rloc, k_n = k_rg / k_Th, k_ty = k_rg - k_n * k_Th, k_oh0 = k_ty * 4, k_ow0 = k_tx * 4;
  const long k_pld = long(M1_PLD), k_astr = long(k_Co) * k_pld + 64L, k_astr6 = 6L * k_astr;
  device const float* k_mp0 = M1_X_PTR + long(k_co) * k_pld + long(k_rloc) * long(k_Tw) + long(k_tx);
  float k_s[4][6];
#pragma unroll
  for (int c = 0; c < 6; ++c) {
    device const float* mp = k_mp0;
    const float m0 = *mp; mp += k_astr6;
    const float m1 = *mp; mp += k_astr6;
    const float m2 = *mp; mp += k_astr6;
    const float m3 = *mp; mp += k_astr6;
    const float m4 = *mp; mp += k_astr6;
    const float m5 = *mp;
    float4 v = m1_at6(m0, m1, m2, m3, m4, m5);
    k_s[0][c] = v.x; k_s[1][c] = v.y; k_s[2][c] = v.z; k_s[3][c] = v.w;
    k_mp0 += k_astr;
  }
#if M1_HAS_BIAS
  const float k_bv = float(M1_B_PTR[k_co]);
#endif
  const long k_ocb = (long(k_n) * long(k_Co) + long(k_co)) * long(k_Ho) * long(k_Wo);
  const bool k_w4 = (long(k_ow0) >= 0L && long(k_ow0) + 3L < long(k_Wo));
  const bool k_al4 = M1_O_AL16 && ((k_ocb & 3L) == 0L) && ((k_Wo & 3) == 0);
#pragma unroll
  for (int r = 0; r < 4; ++r) if (long(k_oh0) >= 0L && long(k_oh0) + long(r) < long(k_Ho)) {
    float4 ov = m1_at6(k_s[r][0], k_s[r][1], k_s[r][2], k_s[r][3], k_s[r][4], k_s[r][5]);
#if M1_HAS_BIAS
    ov += float4(k_bv);
#endif
    const long ridx = k_ocb + long(k_oh0 + r) * long(k_Wo) + long(k_ow0);
    if (k_w4) {
#if M1_HAS_EPI
#pragma unroll
      for (int e = 0; e < 4; ++e) { float ev = ov[e]; M1_EPI(ev, k_co, ridx + long(e)); ov[e] = ev; }
#endif
      if (k_al4) *(device float4*)(M1_O_PTR + ridx) = ov;
      else *(device packed_float4*)(M1_O_PTR + ridx) = packed_float4(ov);
    } else {
#pragma unroll
      for (int e = 0; e < 4; ++e) if (k_ow0 + e < k_Wo) { float ev = ov[e]; M1_EPI(ev, k_co, ridx + long(e)); M1_O_PTR[ridx + e] = ev; }
    }
  }
}
)MSL");
    if (telem) {
      telem->translator = "MslKAlgebraConvTranslator";
      telem->op_family = "conv2d";
      std::string br = "conv_wino4x3_m" + std::to_string(winoMode);
      telem->backend_path = br; telem->decision_branch = br;
      telem->reason = "wino_mode=" + std::to_string(winoMode);
      JsonObj fj; fj.i64("wino_mode", winoMode).i64("ph", ph).i64("pw", pw).boolean("fast_math", wOpts.fast_math);
      telem->features_json = fj.finish();
    }
    return finishResult(fn, b, 64u, 1u, 4u, wOpts, std::move(slots), result);
  }

  if (winoMode == 11) {
    if (tail) return failResult(result, "fused_tail unsupported on 3-stage Winograd F(4x4,3x3)");
    auto plIdx = findScalarSlotIdx(slots, "p_ld", 0u);
    if (!plIdx) return failResult(result, "Winograd 4x3 BMM requires p_ld scalar param");
    SgmmTile t;
    if (!buildSgmmTile(fn, 128u, 64u, 32u, 8u, 4u, 0u, /*allowRect4Sg=*/true, t, err)) return failResult(result, err);
    if (t.bk == 32u && t.smem * 4u > 16384u) {
      t.bk = 16u;
      finishSgmmGeometry(t, 4u, 0u);
    }
    bool uAl4 = (getArgAlignment(fn, pc.pIdx[1]) >= 16) && pc.cinC.has_value() && ((*pc.cinC % 4) == 0);
    bool vAl4 = (getArgAlignment(fn, pc.pIdx[0]) >= 16) && (getArgDivisibility(fn, slots[*plIdx].param_index) >= 4);
    bool w43PipeKs = (t.fm * t.fnT <= 8u) && (t.bk >= 16u);
    if (auto ov = lookupPassOverrideBool(opts.pass_overrides, "wino43_pipe_ks")) w43PipeKs = *ov;
    b.requireMma2F32();
    defsI(b, {{"M1_PIPE_KS", w43PipeKs ? 1 : 0}});
    defsS(b, {{"M1_PLD", slots[*plIdx].name},
              {"M1_LDU4(P)", ld4AlExpr(ScalarDType::F32, uAl4)},
              {"M1_LDV4(P)", ld4AlExpr(ScalarDType::F32, vAl4)}});
    emitSgmmDefs(b, t);
    b.raw(kSgmmMma2Helpers);
    BuiltinUsage bu; bu.gid = bu.npg = bu.tid = bu.lane = bu.sgid = true; emitKernelSignature(b, fn.getName().str(), slots, bu, t.nt);
    emitConvSwizzle2D(b);
    b.raw(R"MSL(
  const int k_M = int(M1_COUT_E), k_K = int(M1_CIN_E), k_N = int(M1_PLD), k_al = int(tenon_gid.z), k_co0 = int(k_gy) * M1_BM, k_p0 = int(k_gx) * M1_BN;
  if (k_al >= 36 || k_co0 >= k_M || k_p0 >= k_N) return;
  device const float* k_Ua = M1_W_PTR + long(k_al) * long(k_M) * long(k_K);
  device const float* k_Va = M1_X_PTR + long(k_al) * (long(k_K) * long(k_N) + 64L);
  device float* k_Ma = M1_O_PTR + long(k_al) * (long(k_M) * long(k_N) + 64L);
  alignas(16) threadgroup float k_sm[M1_SMEM]; threadgroup float* k_sw = k_sm; threadgroup float* k_sx = k_sm + M1_BM * M1_LDW;
  const int k_wc = int(tenon_tid % M1_W_VPR) * 4, k_wr0 = int(tenon_tid / M1_W_VPR), k_xc = int(tenon_tid % M1_X_VPR) * 4, k_xr0 = int(tenon_tid / M1_X_VPR);
  const uint k_sgr = (tenon_sgid / M1_SG_N) * M1_SGR, k_sgc = (tenon_sgid % M1_SG_N) * M1_SGL;
  const uint k_qid = tenon_lane >> 2u, k_fr = (k_qid & 4u) + ((tenon_lane >> 1u) & 3u), k_fc = ((k_qid & 2u) << 1u) + ((tenon_lane & 1u) << 1u);
  float2 k_acc[M1_FM][M1_FN]; m1_zero_acc2(k_acc);
  const int k_KF = (k_K / M1_BK) * M1_BK;
  if (k_co0 + M1_BM <= k_M && k_p0 + M1_BN <= k_N) {
    if (k_KF > 0) {
      device const float* k_u0 = k_Ua + long(k_co0 + k_wr0) * long(k_K) + k_wc;
      const long k_us = long(M1_W_RS) * long(k_K);
      device const float* k_v0 = k_Va + long(k_xr0) * long(k_N) + long(k_p0 + k_xc);
      const long k_vs = long(M1_X_RS) * long(k_N), k_vstep = long(M1_BK) * long(k_N);
      const uint k_sw0 = uint(k_wr0) * M1_LDW + uint(k_wc), k_sx0 = uint(k_xr0) * M1_LDX + uint(k_xc);
      {
#pragma unroll
        for (int p = 0; p < M1_W_PER; ++p) if (!M1_WG || k_wr0 + p * M1_W_RS < M1_BM) *(threadgroup float4*)(k_sw + k_sw0 + uint(p * M1_W_RS) * M1_LDW) = M1_LDU4(k_u0 + long(p) * k_us);
#pragma unroll
        for (int p = 0; p < M1_X_PER; ++p) if (!M1_XG || k_xr0 + p * M1_X_RS < M1_BK) *(threadgroup float4*)(k_sx + k_sx0 + uint(p * M1_X_RS) * M1_LDX) = M1_LDV4(k_v0 + long(p) * k_vs);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (int k0 = 0; k0 + M1_BK < k_KF; k0 += M1_BK) {
        if (!M1_WG || k_wr0 < M1_BM) k_u0 += M1_BK;
        if (!M1_XG || k_xr0 < M1_BK) k_v0 += k_vstep;
        float4 rw[M1_W_PER], rx[M1_X_PER];
#pragma unroll
        for (int p = 0; p < M1_W_PER; ++p) if (!M1_WG || k_wr0 + p * M1_W_RS < M1_BM) rw[p] = M1_LDU4(k_u0 + long(p) * k_us);
#pragma unroll
        for (int p = 0; p < M1_X_PER; ++p) if (!M1_XG || k_xr0 + p * M1_X_RS < M1_BK) rx[p] = M1_LDV4(k_v0 + long(p) * k_vs);
        m1_sgmm_mma2(k_acc, k_sw, k_sx, k_sgr, k_sgc, k_fr, k_fc); threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
        for (int p = 0; p < M1_W_PER; ++p) if (!M1_WG || k_wr0 + p * M1_W_RS < M1_BM) *(threadgroup float4*)(k_sw + k_sw0 + uint(p * M1_W_RS) * M1_LDW) = rw[p];
#pragma unroll
        for (int p = 0; p < M1_X_PER; ++p) if (!M1_XG || k_xr0 + p * M1_X_RS < M1_BK) *(threadgroup float4*)(k_sx + k_sx0 + uint(p * M1_X_RS) * M1_LDX) = rx[p];
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      m1_sgmm_mma2(k_acc, k_sw, k_sx, k_sgr, k_sgc, k_fr, k_fc);
      if (k_KF < k_K) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (k_KF < k_K) {
#pragma unroll
      for (int p = 0; p < M1_W_PER; ++p) { const int r = k_wr0 + p * M1_W_RS; if (!M1_WG || r < M1_BM) { float4 v = float4(0.0f); for (int e = 0; e < 4; ++e) if (k_KF + k_wc + e < k_K) v[e] = k_Ua[long(k_co0 + r) * long(k_K) + k_KF + k_wc + e]; *(threadgroup float4*)(k_sw + r * M1_LDW + k_wc) = v; } }
#pragma unroll
      for (int p = 0; p < M1_X_PER; ++p) { const int r = k_xr0 + p * M1_X_RS; if (!M1_XG || r < M1_BK) *(threadgroup float4*)(k_sx + r * M1_LDX + k_xc) = (k_KF + r < k_K) ? M1_LDV4(k_Va + long(k_KF + r) * long(k_N) + k_p0 + k_xc) : float4(0.0f); }
      threadgroup_barrier(mem_flags::mem_threadgroup); m1_sgmm_mma2(k_acc, k_sw, k_sx, k_sgr, k_sgc, k_fr, k_fc);
    }
#pragma unroll
    for (uint i = 0u; i < M1_FM; ++i)
#pragma unroll
      for (uint j = 0u; j < M1_FN; ++j) {
        simdgroup_float8x8 cm;
        reinterpret_cast<thread float2&>(cm.thread_elements()) = k_acc[i][j];
        simdgroup_store(cm, k_Ma + long(k_co0 + int(k_sgr + i * 8u)) * long(k_N) + long(k_p0 + int(k_sgc + j * 8u)), ulong(k_N));
      }
    return;
  }
  for (int k0 = 0; k0 < k_K; k0 += M1_BK) {
#pragma unroll
    for (int p = 0; p < M1_W_PER; ++p) { const int r = k_wr0 + p * M1_W_RS; if (!M1_WG || r < M1_BM) { const int k = k0 + k_wc; float4 v = float4(0.0f);
      if (k_co0 + r < k_M) { if (long(k) >= 0L && long(k) + 3L < long(k_K)) v = M1_LDU4(k_Ua + long(k_co0 + r) * long(k_K) + k);
        else for (int e = 0; e < 4; ++e) if (k + e < k_K) v[e] = k_Ua[long(k_co0 + r) * long(k_K) + k + e]; }
      *(threadgroup float4*)(k_sw + r * M1_LDW + k_wc) = v; } }
#pragma unroll
    for (int p = 0; p < M1_X_PER; ++p) { const int r = k_xr0 + p * M1_X_RS; if (!M1_XG || r < M1_BK) { const int k = k0 + r; float4 v = float4(0.0f);
      if (k < k_K) { if (long(k_p0) + long(k_xc) >= 0L && long(k_p0) + long(k_xc) + 3L < long(k_N)) v = M1_LDV4(k_Va + long(k) * long(k_N) + k_p0 + k_xc);
        else for (int e = 0; e < 4; ++e) if (k_p0 + k_xc + e < k_N) v[e] = k_Va[long(k) * long(k_N) + k_p0 + k_xc + e]; }
      *(threadgroup float4*)(k_sx + r * M1_LDX + k_xc) = v; } }
    threadgroup_barrier(mem_flags::mem_threadgroup); m1_sgmm_mma2(k_acc, k_sw, k_sx, k_sgr, k_sgc, k_fr, k_fc);
    if (k0 + M1_BK < k_K) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
#pragma unroll
  for (uint i = 0u; i < M1_FM; ++i) {
    const int gr = k_co0 + int(k_sgr + i * 8u + k_fr);
    if (gr < k_M) {
      device float* mr = k_Ma + long(gr) * long(k_N);
#pragma unroll
      for (uint j = 0u; j < M1_FN; ++j) {
        const int gc = k_p0 + int(k_sgc + j * 8u + k_fc);
        if (gc + 1 < k_N) *(device packed_float2*)(mr + long(gc)) = packed_float2(k_acc[i][j]);
        else if (gc < k_N) mr[gc] = k_acc[i][j].x;
      }
    }
  }
}
)MSL");
    if (telem) {
      telem->translator = "MslKAlgebraConvTranslator";
      telem->op_family = "conv2d";
      telem->backend_path = "conv_wino4x3_m11"; telem->decision_branch = "conv_wino4x3_m11";
      telem->reason = "wino4x3_bmm";
      JsonObj fj; fj.u64("bm", t.bm).u64("bn", t.bn).u64("bk", t.bk).u64("num_sg", t.nSg).u64("smem_bytes", t.smem * 4u).boolean("pipe_ks", w43PipeKs);
      telem->features_json = fj.finish();
    }
    return finishResult(fn, b, t.nt, 1u, 4u, opts, std::move(slots), result);
  }

  // WINOGRAD == 1: Fused F(2x2, 3x3)
  // M1 Max cost-model selection (measured via PassTelemetry A/B racing):
  //   - nt >= 512 (16 SGs, 32 KB tile): native simdgroup_float8x8 avoids tenon_mma2_f32
  //     register pressure at 512 threads (+8.6% on L1 #57, faster on L2 #1).
  //   - nt <= 256 (8 SGs, bn=16): tenon_mma2_f32 + XOR swizzle eliminates 16-stride
  //     SRAM bank conflicts without spilling (+7.6% on L1 #63, +5% on L2 #25).
  uint32_t bm = resolvePosConstexpr(fn, {"BLOCK_M", "BM"}, 32u), bn = resolvePosConstexpr(fn, {"BLOCK_N", "BN"}, 32u), bkPad = resolvePosConstexpr(fn, {"BLOCK_K", "BK"}, 16u);
  uint32_t tth = resolvePosConstexpr(fn, {"TILE_TH"}, 2u), ttw = resolvePosConstexpr(fn, {"TILE_TW"}, 16u), nSg = resolvePosConstexpr(fn, {"NUM_SG", "NUM_SIMDGROUPS"}, 8u), nt = nSg * 32u;
  if (!bm || !bn || !bkPad || (bm % 8u) || (bn % 8u) || (bkPad % 8u) || tth * ttw != bn || (16u % nSg) || nt > kMaxTgThreads)
    return failResult(result, "Winograd 2x3 tile configuration unsupported");
  uint32_t aps = 16u / nSg, wfm = bm / 8u, wfn = bn / 8u;
  if (aps * wfm * wfn > (nt >= 512u ? 16u : 32u)) return failResult(result, "Winograd 2x3 exceeds accumulator limit");
  bool padOn = lookupConstexprInt(fn, "WINO_PAD").value_or(1) > 0;
  uint32_t bk = bkPad;
  auto bk8Ov = lookupPassOverride(opts.pass_overrides, "wino_bk8");
  if (bk8Ov && *bk8Ov == "all") {
    if (bk == 16u) bk = 8u;
  } else if (bk8Ov && *bk8Ov == "on") {
    if (bk == 16u && 16u * 16u * bn * 4u > 16384u) bk = 8u;
  } else {
    if (bk == 16u && 8u * bn == nt && 16u * 16u * bn * 4u > 16384u) bk = 8u;
  }
  bool useSgmm = (nt >= 512u);
  if (auto ov = lookupPassOverrideBool(opts.pass_overrides, "wino_sgmm")) useSgmm = *ov;
  bool useXor = !useSgmm && (bn >= 8u) && ((bn & (bn - 1u)) == 0u);
  if (auto ov = lookupPassOverrideBool(opts.pass_overrides, "wino_xor")) useXor = !useSgmm && *ov;
  uint32_t xorMask = (useXor && bn >= 8u && ((bn & (bn - 1u)) == 0u)) ? std::min<uint32_t>(7u, (bn >> 2u) - 1u) : 0u;
  uint32_t pa = !(bn % 8u) ? 4u : 0u;
  uint32_t coPasses = (aps * wfm * wfn > 16u && (wfm % 2u) == 0u) ? 2u : 1u;
  uint32_t wfmP = wfm / coPasses;
  uint32_t vld = useXor ? bn : ((padOn && 16u * bk * (bn + pa) * 4u <= kMaxSramBytes) ? (bn + pa) : bn);
  uint32_t eld = useXor ? bn : ((padOn && 16u * 8u * (bn + pa) * 4u <= kMaxSramBytes) ? (bn + pa) : bn);
  uint32_t smem = std::max(16u * bk * vld, 16u * 8u * eld);
  if (smem * 4u > kMaxSramBytes || (tail && 8u * bn > nt)) return failResult(result, "Winograd 2x3 exceeds SRAM or tail thread limit");

  bool uAl16 = (getArgAlignment(fn, pc.pIdx[1]) >= 16);
  bool winoFm = useSgmm;
  if (auto ov = lookupPassOverrideBool(opts.pass_overrides, "wino_fm")) winoFm = *ov;
  CompileOptions wOpts = opts;
  wOpts.fast_math = opts.fast_math || winoFm;
  bool usePipex = (bk * bn == nt);
  if (auto ov = lookupPassOverrideBool(opts.pass_overrides, "wino_pipex")) usePipex = *ov && (bk * bn <= nt);
  uint32_t epiBatch = (bk == 16u && (wfmP % 2u) == 0u && !tail && 2u * 16u * 8u * eld <= smem) ? 2u : 1u;
  if (useSgmm) b.requireSimdgroupMatrix(); else b.requireMma2F32();
  defsI(b, {{"M1_BM", bm}, {"M1_BN", bn}, {"M1_BK", bk}, {"M1_BK_PAD", bkPad}, {"M1_TTH", tth}, {"M1_TTW", ttw}, {"M1_VLD", vld}, {"M1_ELD", eld},
            {"M1_W23_XOR", xorMask}, {"M1_W23_SGMM", useSgmm ? 1 : 0}, {"M1_SMEM", smem}, {"M1_NUM_SG", nSg}, {"M1_NT", nt}, {"M1_APS", aps},
            {"M1_WFM", wfmP}, {"M1_WFN", wfn}, {"M1_CO_PASSES", coPasses}, {"M1_EBATCH", epiBatch}, {"M1_INP", bk * bn}, {"M1_EPIP", 8u * bn},
            {"M1_PIPEX", usePipex ? 1 : 0}, {"M1_PIPEX_G", (usePipex && bk * bn < nt) ? 1 : 0}, {"M1_VP", bk * vld}, {"M1_EP", 8u * eld}});
  defsS(b, {{"M1_LDU2(P)", uAl16 ? "(*(const device float2*)(P))" : "float2(*(const device packed_float2*)(P))"}});
  emitEpilogueMacro(b, epi, slots); emitSpatialTailMacros(b, tail);

  b.raw(R"MSL(
static inline void m1_w23_load(device const float* xn, int ci, int Cin, long Pin, int Hin, int Win, int ih, int iw, bool fast, thread float4 (&r)[4]) {
#pragma unroll
  for (int i = 0; i < 4; ++i) r[i] = float4(0.0f);
  if (ci >= Cin) return;
  device const float* xc = xn + long(ci) * Pin;
  if (fast) {
    device const float* xp = xc + long(ih) * long(Win) + long(iw);
#pragma unroll
    for (int i = 0; i < 4; ++i) r[i] = float4(*(const device packed_float4*)(xp + i * Win));
  } else {
#pragma unroll
    for (int rr = 0; rr < 4; ++rr) if (uint(ih + rr) < uint(Hin)) {
      device const float* xr = xc + long(ih + rr) * long(Win);
      if (uint(iw) < uint(Win)) r[rr].x = xr[iw]; if (uint(iw + 1) < uint(Win)) r[rr].y = xr[iw + 1];
      if (uint(iw + 2) < uint(Win)) r[rr].z = xr[iw + 2]; if (uint(iw + 3) < uint(Win)) r[rr].w = xr[iw + 3];
    }
  }
}
static inline void m1_w23_stv(threadgroup float* smem, uint voff, thread const float4 (&r)[4]) {
  const float4 t[4] = {r[0] - r[2], r[1] + r[2], r[2] - r[1], r[1] - r[3]};
#pragma unroll
  for (uint rr = 0u; rr < 4u; ++rr) {
    smem[(rr * 4u) * M1_VP + voff] = t[rr].x - t[rr].z; smem[(rr * 4u + 1u) * M1_VP + voff] = t[rr].y + t[rr].z;
    smem[(rr * 4u + 2u) * M1_VP + voff] = t[rr].z - t[rr].y; smem[(rr * 4u + 3u) * M1_VP + voff] = t[rr].y - t[rr].w;
  }
}
#if M1_W23_SGMM
static inline void m1_w23_sgmm(thread simdgroup_float8x8 (&acc)[M1_APS][M1_WFM][M1_WFN], device const float* uptr,
                               threadgroup const float* smem, uint sgid,
                               int c0, uint cin_blk, uint cout_blk, uint co_blk0) {
#pragma unroll
  for (uint ks = 0u; ks < M1_BK; ks += 8u) {
    const uint kb = uint((c0 + int(ks)) >> 3);
#pragma unroll
    for (uint a = 0u; a < M1_APS; ++a) {
      const uint al = sgid + a * M1_NUM_SG;
      device const float* ub = uptr + (((al * cin_blk + kb) * cout_blk + co_blk0) << 6);
      threadgroup const float* vb = smem + al * M1_VP + ks * M1_VLD;
      simdgroup_float8x8 fb[M1_WFN];
#pragma unroll
      for (uint j = 0u; j < M1_WFN; ++j)
        simdgroup_load(fb[j], vb + j * 8u, M1_VLD);
      simdgroup_float8x8 fa_c, fa_n;
      simdgroup_load(fa_c, ub, 8u);
#pragma unroll
      for (uint i = 0u; i < M1_WFM; ++i) {
        if (i + 1u < M1_WFM) simdgroup_load(fa_n, ub + ((i + 1u) << 6), 8u);
#pragma unroll
        for (uint j = 0u; j < M1_WFN; ++j) simdgroup_multiply_accumulate(acc[a][i][j], fa_c, fb[j], acc[a][i][j]);
        if (i + 1u < M1_WFM) fa_c = fa_n;
      }
    }
  }
}
#else
static inline void m1_w23_mma2(thread float2 (&acc)[M1_APS][M1_WFM][M1_WFN], device const float* uptr,
                               threadgroup const float* smem, uint sgid, uint fr, uint fc,
                               int c0, uint cin_blk, uint cout_blk, uint co_blk0) {
#pragma unroll
  for (uint ks = 0u; ks < M1_BK; ks += 8u) {
    const uint kb = uint((c0 + int(ks)) >> 3);
#pragma unroll
    for (uint a = 0u; a < M1_APS; ++a) {
      const uint al = sgid + a * M1_NUM_SG;
      device const float* ub = uptr + (((al * cin_blk + kb) * cout_blk + co_blk0) << 6) + (fr * 8u + fc);
      threadgroup const float* vb = smem + al * M1_VP + (ks + fr) * M1_VLD;
      float2 fb[M1_WFN];
#pragma unroll
      for (uint j = 0u; j < M1_WFN; ++j)
        fb[j] = *(threadgroup const float2*)(vb + ((j * 8u + fc) ^ ((fr & M1_W23_XOR) << 2u)));
      float2 fa_c = M1_LDU2(ub), fa_n = float2(0.0f);
#pragma unroll
      for (uint i = 0u; i < M1_WFM; ++i) {
        if (i + 1u < M1_WFM) fa_n = M1_LDU2(ub + ((i + 1u) << 6));
#pragma unroll
        for (uint j = 0u; j < M1_WFN; ++j) acc[a][i][j] = tenon_mma2_f32(fa_c, fb[j], acc[a][i][j]);
        if (i + 1u < M1_WFM) fa_c = fa_n;
      }
    }
  }
}
#endif
static inline void m1_w23_inv(threadgroup const float* smem, uint eoff, float bv, thread float (&y)[4]) {
  float m[16], s0[4], s1[4];
#pragma unroll
  for (uint a = 0u; a < 16u; ++a) m[a] = smem[a * M1_EP + eoff];
#pragma unroll
  for (int c = 0; c < 4; ++c) { s0[c] = m[c] + m[4 + c] + m[8 + c]; s1[c] = m[4 + c] - m[8 + c] - m[12 + c]; }
  y[0] = s0[0] + s0[1] + s0[2] + bv; y[1] = s0[1] - s0[2] - s0[3] + bv; y[2] = s1[0] + s1[1] + s1[2] + bv; y[3] = s1[1] - s1[2] - s1[3] + bv;
}
)MSL");
  BuiltinUsage bu; bu.gid = bu.npg = bu.tid = bu.lane = bu.sgid = true; emitKernelSignature(b, fn.getName().str(), slots, bu, nt);
  if (!tail) emitConvSwizzle2D(b);
  else b.raw("  const uint k_gx = tenon_gid.x, k_gy = tenon_gid.y;\n");
  b.raw(R"MSL(
  const int k_N = int(M1_N_E), k_Ci = int(M1_CIN_E), k_Co = int(M1_COUT_E), k_Hi = int(M1_HIN_E), k_Wi = int(M1_WIN_E), k_Ho = int(M1_HOUT_E), k_Wo = int(M1_WOUT_E);
  const int k_Th = (k_Ho + 1) >> 1, k_Tw = (k_Wo + 1) >> 1, k_Gtw = (k_Tw + M1_TTW - 1) / M1_TTW;
  const int k_n = int(tenon_gid.z), k_co0 = int(k_gy) * M1_BM, k_tby = int(k_gx) / k_Gtw, k_tbx = int(k_gx) - k_tby * k_Gtw, k_ty0 = k_tby * M1_TTH, k_tx0 = k_tbx * M1_TTW;
  if (k_n >= k_N || k_co0 >= k_Co || k_ty0 >= k_Th) return;
  const long k_Pin = long(k_Hi) * long(k_Wi), k_Pout = long(k_Ho) * long(k_Wo);
  device const float* k_xn = M1_X_PTR + long(k_n) * long(k_Ci) * k_Pin;
  const uint k_cb = uint((k_Ci + M1_BK_PAD - 1) / M1_BK_PAD) * uint(M1_BK_PAD >> 3), k_ob = uint((k_Co + M1_BM - 1) / M1_BM) * uint(M1_BM >> 3);
#if !M1_W23_SGMM
  const uint k_qid = tenon_lane >> 2u, k_fr = (k_qid & 4u) + ((tenon_lane >> 1u) & 3u), k_fc = ((k_qid & 2u) << 1u) + ((tenon_lane & 1u) << 1u);
#endif
  alignas(16) threadgroup float k_sm[M1_SMEM];
  for (uint k_cop = 0u; k_cop < M1_CO_PASSES; ++k_cop) {
    const int k_co_base = k_co0 + int(k_cop * M1_WFM * 8u);
    if (k_co_base >= k_Co) break;
    const uint k_ob0 = uint(k_co_base >> 3);
#if M1_W23_SGMM
    simdgroup_float8x8 k_acc[M1_APS][M1_WFM][M1_WFN];
#pragma unroll
    for (uint a = 0u; a < M1_APS; ++a)
#pragma unroll
      for (uint i = 0u; i < M1_WFM; ++i)
#pragma unroll
        for (uint j = 0u; j < M1_WFN; ++j) k_acc[a][i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#else
    float2 k_acc[M1_APS][M1_WFM][M1_WFN];
#pragma unroll
    for (uint a = 0u; a < M1_APS; ++a)
#pragma unroll
      for (uint i = 0u; i < M1_WFM; ++i)
#pragma unroll
        for (uint j = 0u; j < M1_WFN; ++j) k_acc[a][i][j] = float2(0.0f);
#endif
#if M1_PIPEX
    const bool k_ld_act = (!M1_PIPEX_G) || (tenon_tid < M1_INP);
    const int k_icl = int(tenon_tid / M1_BN), k_itl = int(tenon_tid % M1_BN), k_ilty = k_itl / M1_TTW, k_iltx = k_itl - k_ilty * M1_TTW;
    const int k_ih0 = (k_ty0 + k_ilty) * 2 - M1_PH, k_iw0 = (k_tx0 + k_iltx) * 2 - M1_PW;
    const bool k_ifast = (long(k_ih0) >= 0L && long(k_ih0) + 3L < long(k_Hi) && long(k_iw0) >= 0L && long(k_iw0) + 3L < long(k_Wi));
    const uint k_voff = uint(k_icl) * M1_VLD + (uint(k_itl) ^ ((uint(k_icl) & M1_W23_XOR) << 2u));
    if (k_Ci > 0) {
      float4 r[4];
      if (k_ld_act) { m1_w23_load(k_xn, k_icl, k_Ci, k_Pin, k_Hi, k_Wi, k_ih0, k_iw0, k_ifast, r); m1_w23_stv(k_sm, k_voff, r); }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (int c0 = 0; c0 < k_Ci; c0 += M1_BK) {
        const bool next = (c0 + M1_BK < k_Ci);
        if (next && k_ld_act) m1_w23_load(k_xn, c0 + M1_BK + k_icl, k_Ci, k_Pin, k_Hi, k_Wi, k_ih0, k_iw0, k_ifast, r);
#if M1_W23_SGMM
        m1_w23_sgmm(k_acc, M1_W_PTR, k_sm, tenon_sgid, c0, k_cb, k_ob, k_ob0);
#else
        m1_w23_mma2(k_acc, M1_W_PTR, k_sm, tenon_sgid, k_fr, k_fc, c0, k_cb, k_ob, k_ob0);
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (next) { if (k_ld_act) m1_w23_stv(k_sm, k_voff, r); threadgroup_barrier(mem_flags::mem_threadgroup); }
      }
    }
#else
    for (int c0 = 0; c0 < k_Ci; c0 += M1_BK) {
      for (uint ii = tenon_tid; ii < M1_INP; ii += M1_NT) {
        const int cl = int(ii / M1_BN), tl = int(ii % M1_BN), lty = tl / M1_TTW, ltx = tl - lty * M1_TTW, ih = (k_ty0 + lty) * 2 - M1_PH, iw = (k_tx0 + ltx) * 2 - M1_PW;
        float4 r[4]; m1_w23_load(k_xn, c0 + cl, k_Ci, k_Pin, k_Hi, k_Wi, ih, iw, (long(ih) >= 0L && long(ih) + 3L < long(k_Hi) && long(iw) >= 0L && long(iw) + 3L < long(k_Wi)), r);
        m1_w23_stv(k_sm, uint(cl) * M1_VLD + (uint(tl) ^ ((uint(cl) & M1_W23_XOR) << 2u)), r);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
#if M1_W23_SGMM
      m1_w23_sgmm(k_acc, M1_W_PTR, k_sm, tenon_sgid, c0, k_cb, k_ob, k_ob0);
#else
      m1_w23_mma2(k_acc, M1_W_PTR, k_sm, tenon_sgid, k_fr, k_fc, c0, k_cb, k_ob, k_ob0);
#endif
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#endif
#pragma unroll
    for (uint i = 0u; i < M1_WFM; i += M1_EBATCH) {
#pragma unroll
      for (uint ii = 0u; ii < M1_EBATCH; ++ii) {
#pragma unroll
        for (uint a = 0u; a < M1_APS; ++a) {
#if M1_W23_SGMM
          threadgroup float* es = k_sm + (ii * 16u + tenon_sgid + a * M1_NUM_SG) * M1_EP;
#pragma unroll
          for (uint j = 0u; j < M1_WFN; ++j)
            simdgroup_store(k_acc[a][i + ii][j], es + j * 8u, M1_ELD);
#else
          threadgroup float* es = k_sm + (ii * 16u + tenon_sgid + a * M1_NUM_SG) * M1_EP + k_fr * M1_ELD;
#pragma unroll
          for (uint j = 0u; j < M1_WFN; ++j)
            *(threadgroup float2*)(es + ((j * 8u + k_fc) ^ ((k_fr & M1_W23_XOR) << 2u))) = k_acc[a][i + ii][j];
#endif
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
#if M1_HAS_TAIL
      float k_pv = M1_TAIL_INIT;
#endif
      for (uint ei = tenon_tid; ei < M1_EBATCH * M1_EPIP; ei += M1_NT) {
        const int ecl = int(ei / M1_BN), etl = int(ei % M1_BN), co = k_co_base + int(i * 8u) + ecl;
        const int elty = etl / M1_TTW, eltx = etl - elty * M1_TTW, oh0 = (k_ty0 + elty) * 2, ow0 = (k_tx0 + eltx) * 2;
        if (co < k_Co && oh0 < k_Ho && ow0 < k_Wo) {
#if M1_HAS_BIAS
          const float bv = float(M1_B_PTR[co]);
#else
          const float bv = 0.0f;
#endif
          const uint eii = uint(ecl >> 3), elc = uint(ecl & 7);
          float y[4]; m1_w23_inv(k_sm + eii * (16u * M1_EP), elc * M1_ELD + (uint(etl) ^ ((elc & M1_W23_XOR) << 2u)), bv, y);
          const long ocb = (long(k_n) * long(k_Co) + long(co)) * k_Pout, r0o = long(oh0) * long(k_Wo) + long(ow0), r1o = r0o + long(k_Wo); (void)ocb; (void)r1o;
#if M1_HAS_TAIL
          M1_EPI(y[0], co, ocb + r0o); k_pv = y[0];
          if (ow0 + 1 < k_Wo) { M1_EPI(y[1], co, ocb + r0o + 1L); k_pv = M1_TAIL_COMB(k_pv, y[1]); }
          if (oh0 + 1 < k_Ho) { M1_EPI(y[2], co, ocb + r1o); k_pv = M1_TAIL_COMB(k_pv, y[2]); if (ow0 + 1 < k_Wo) { M1_EPI(y[3], co, ocb + r1o + 1L); k_pv = M1_TAIL_COMB(k_pv, y[3]); } }
#else
          device float* op = M1_O_PTR + ocb;
          if (oh0 + 1 < k_Ho && ow0 + 1 < k_Wo) {
            M1_EPI(y[0], co, ocb + r0o); M1_EPI(y[1], co, ocb + r0o + 1L); M1_EPI(y[2], co, ocb + r1o); M1_EPI(y[3], co, ocb + r1o + 1L);
            *(device packed_float2*)(op + r0o) = packed_float2(y[0], y[1]); *(device packed_float2*)(op + r1o) = packed_float2(y[2], y[3]);
          } else {
            M1_EPI(y[0], co, ocb + r0o); op[r0o] = y[0];
            if (ow0 + 1 < k_Wo) { M1_EPI(y[1], co, ocb + r0o + 1L); op[r0o + 1L] = y[1]; }
            if (oh0 + 1 < k_Ho) { M1_EPI(y[2], co, ocb + r1o); op[r1o] = y[2]; if (ow0 + 1 < k_Wo) { M1_EPI(y[3], co, ocb + r1o + 1L); op[r1o + 1L] = y[3]; } }
          }
#endif
        }
      }
#if M1_HAS_TAIL
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tenon_tid < M1_EPIP) k_sm[tenon_tid] = k_pv;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tenon_tid < 8u && k_co_base + int(i * 8u) + int(tenon_tid) < k_Co) {
        const int co = k_co_base + int(i * 8u) + int(tenon_tid); float fin = k_sm[tenon_tid * M1_BN];
        for (uint t = 1u; t < M1_BN; ++t) fin = M1_TAIL_COMB(fin, k_sm[tenon_tid * M1_BN + t]);
        M1_TAIL_FIN(fin, k_Pout); M1_O_PTR[(long(k_n) * long(k_Co) + long(co)) * long(tenon_npg.x) + long(tenon_gid.x)] = fin;
      }
#endif
      if (i + M1_EBATCH < M1_WFM || k_cop + 1u < M1_CO_PASSES) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}
)MSL");
  if (telem) {
    telem->translator = "MslKAlgebraConvTranslator";
    telem->op_family = "conv2d";
    std::string br = std::string(useSgmm ? "conv_wino2x3_sgmm_bk" : "conv_wino2x3_mma2_bk") + std::to_string(bk);
    telem->backend_path = br; telem->decision_branch = br;
    telem->reason = "wino_mode=1,bk=" + std::to_string(bk) + ",sgmm=" + std::to_string(useSgmm ? 1 : 0);
    JsonObj fj; fj.u64("bm", bm).u64("bn", bn).u64("bk", bk).u64("num_sg", nSg).u64("tg_threads", nt)
                  .u64("smem_bytes", smem * 4u).boolean("use_sgmm", useSgmm).boolean("use_xor", useXor)
                  .boolean("pipex", usePipex).boolean("fast_math", wOpts.fast_math);
    telem->features_json = fj.finish();
  }
  return finishResult(fn, b, nt, 1u, 4u, wOpts, std::move(slots), result);
}

// ============================================================================
// Template 1: Standard / Pointwise / Grouped / Dilated 1D-3D Conv
// ============================================================================

static bool emitStdConv(func::FuncOp fn, ImplicitGemmConvOp conv, std::vector<ParamSlot> &slots,
                        const std::vector<EpilogueStep> &epi, const std::optional<SpatialTailSpec> &tail,
                        const CompileOptions &opts, CompiledMSL &result, BackendTelemetry *telem) {
  ParsedConv pc; std::string err;
  if (!parseConvCommon(fn, conv, slots, pc, err)) return failResult(result, err);
  ScalarDType xDt = slots[pc.pIdx[0]].dtype, wDt = slots[pc.pIdx[1]].dtype, oDt = slots[pc.pIdx[2]].dtype;

  bool pointwise = true, pinKnown = pc.cinC.has_value() && pc.coutC.has_value(); int64_t ks = 1, pin = 1;
  for (uint32_t i = 0; i < pc.nd; ++i) {
    const ConvDimSpec &dm = pc.dims[3u - pc.nd + i];
    pointwise = pointwise && dm.k == 1 && dm.s == 1 && dm.p == 0; ks *= dm.k;
    pinKnown = pinKnown && dm.inConst.has_value(); if (dm.inConst) pin *= *dm.inConst;
  }

  uint32_t initPad = 4u;
  if (auto sch = fn->getAttrOfType<DictionaryAttr>("kalgebra.schedule"))
    if (auto pa = sch.getAs<IntegerAttr>("pad")) initPad = static_cast<uint32_t>(std::max<int64_t>(0, pa.getInt()));
  uint32_t bmH = resolvePosConstexpr(fn, {"BLOCK_M", "BM"}, 64u), bnH = resolvePosConstexpr(fn, {"BLOCK_N", "BN"}, 64u);
  uint32_t nSgH = (bmH == 16u && bnH == 16u) ? 4u : (resolvePosConstexpr(fn, {"NUM_SG", "NUM_SIMDGROUPS"}, 4u) >= 8u ? 8u : 4u);
  uint32_t sgNH = nSgH / ((nSgH == 8u) ? ((bmH >= bnH && bmH >= 32u) ? 4u : 2u) : 2u);
  uint32_t tailF = tail ? (bmH * sgNH) : 0u;
  SgmmTile t;
  if (!buildSgmmTile(fn, 64u, 64u, 16u, 4u, initPad, tailF, /*allowRect4Sg=*/false, t, err)) return failResult(result, err);
  if (t.bk == 32u && (t.nSg == 4u || pointwise) && t.smem * 4u > (t.bm <= 32u ? 8192u : 16384u)) {
    t.bk = 16u;
    finishSgmmGeometry(t, initPad, tailF);
  }

  bool kMultBk = false, kDiv4 = false, kGeBk = false;
  if (pc.cinC) {
    if (*pc.cinC % pc.groups) return failResult(result, "conv C_in not divisible by groups");
    int64_t kTotal = (*pc.cinC / pc.groups) * ks;
    kMultBk = (kTotal % t.bk) == 0;
    kDiv4 = (kTotal % 4) == 0;
    kGeBk = kTotal >= int64_t(t.bk);
  }
  bool coMultBm = pc.coutC.has_value() && ((*pc.coutC % pc.groups) == 0) && (((*pc.coutC / pc.groups) % t.bm) == 0);
  bool wAl4 = (getArgAlignment(fn, pc.pIdx[1]) >= 16) && kDiv4;
  bool xPwAl4 = pointwise && (getArgAlignment(fn, pc.pIdx[0]) >= 16) && pinKnown && ((pin % 4) == 0);
  bool pwPin4 = pointwise && pinKnown && ((pin % 4) == 0);
  bool idx32 = (pinKnown && (*pc.cinC * pin < (int64_t(1) << 31)) &&
                (*pc.coutC * (*pc.cinC / pc.groups) * ks < (int64_t(1) << 31))) ||
               (isArgIdx32Safe(fn, pc.pIdx[0]) && isArgIdx32Safe(fn, pc.pIdx[1]));
  bool useStep = (t.xPer <= 2u), useW4 = (pc.dims[2].s == 1);
  bool useK1P = !pointwise && !useW4 && (t.nt >= t.bn) && (t.nt % t.bn == 0u) &&
                ((t.bk % (4u * (t.nt / t.bn))) == 0u) && (t.bk / (4u * (t.nt / t.bn)) <= 2u);
  uint32_t k1pThr = useK1P ? (t.nt / t.bn) : 1u;
  uint32_t k1pChunks = useK1P ? (t.bk / (4u * k1pThr)) : 1u;
  bool useK1pDbW = useK1P && !tail.has_value() && epi.empty() && pc.nd == 2u &&
                   pc.dims[1].k == 3 && pc.dims[2].k == 3 && pc.dims[1].d == 1 && pc.dims[2].d == 1 &&
                   t.bn == 32u && t.bk == 32u && t.nSg == 8u && t.sgM == 4u && t.sgN == 2u &&
                   t.fm == 4u && t.fnT == 2u && kMultBk && kGeBk && coMultBm && wAl4 &&
                   xDt == ScalarDType::F32 && wDt == ScalarDType::F32 && oDt == ScalarDType::F32 &&
                   pc.cinC.has_value() && pc.coutC.has_value() &&
                   ((*pc.coutC / pc.groups) * (*pc.cinC / pc.groups) * 9 * 4 <= 2 * 1024 * 1024);
  bool useK1pF2 = useK1pDbW && pc.dims[2].s == 2 && pc.dims[2].p == 1 &&
                  pc.dims[2].inConst.has_value() && ((*pc.dims[2].inConst % 2) == 0) &&
                  (getArgAlignment(fn, pc.pIdx[0]) >= 8);
  if (auto ov = lookupPassOverrideBool(opts.pass_overrides, "conv_k1p_dbw"); ov && !*ov) {
    useK1pDbW = false;
    useK1pF2 = false;
  }
  if (useK1pDbW) t.smem = 2u * t.bk * (t.bn + t.pad);
  bool pipeFast = !useK1P && (useStep && t.wPer <= 2u && t.xPer <= 2u);
  if (auto ov = lookupPassOverrideBool(opts.pass_overrides, "conv_pipe_fast"); ov && !*ov) pipeFast = false;
  bool useSgmmAcc = useK1P && !useK1pDbW;
  bool hoistUnravel = !pointwise && !useK1P;
  if (auto ov = lookupPassOverrideBool(opts.pass_overrides, "conv_hoist_unravel"); ov && !pointwise && !useK1P) hoistUnravel = *ov;
  bool pipeKs = !useSgmmAcc && !useK1pDbW && (t.fm * t.fnT <= 8u) && (t.bk >= 16u);
  if (auto ov = lookupPassOverrideBool(opts.pass_overrides, "conv_pipe_ks"); ov && !*ov) pipeKs = false;
  int32_t khw = pc.dims[1].k * pc.dims[2].k, ks32 = pc.dims[0].k * khw;
  int32_t dCi = static_cast<int32_t>(t.bk) / ks32, dRem = static_cast<int32_t>(t.bk) % ks32;
  int32_t dKd = dRem / khw, dR2 = dRem % khw, dKh = dR2 / pc.dims[2].k, dKw = dR2 % pc.dims[2].k;

  MslBuilder b;
  if (useSgmmAcc) b.requireSimdgroupMatrix(); else b.requireMma2F32();
  emitCommonPtrDefs(b, pc, slots); emitSgmmDefs(b, t);
  defsI(b, {{"M1_PW", pointwise ? 1 : 0}, {"M1_PW_PIN4", pwPin4 ? 1 : 0}, {"M1_STEP", useStep ? 1 : 0},
            {"M1_W4", useW4 ? 1 : 0}, {"M1_PIPE", pipeFast ? 1 : 0}, {"M1_PIPE_KS", pipeKs ? 1 : 0},
            {"M1_HOIST_UNRAVEL", hoistUnravel ? 1 : 0},
            {"M1_USE_SGMM", useSgmmAcc ? 1 : 0}, {"M1_COMULT", coMultBm ? 1 : 0}, {"M1_KGEBK", kGeBk ? 1 : 0},
            {"M1_K1P", useK1P ? 1 : 0}, {"M1_K1P_DBW", useK1pDbW ? 1 : 0}, {"M1_K1P_F2", useK1pF2 ? 1 : 0},
            {"M1_K1P_THR", k1pThr}, {"M1_K1P_C", k1pChunks}, {"M1_3D", pc.nd == 3u ? 1 : 0},
            {"M1_NOPAD", (pc.dims[0].p == 0 && pc.dims[1].p == 0 && pc.dims[2].p == 0) ? 1 : 0}, {"M1_KMULT", kMultBk ? 1 : 0},
            {"M1_G", pc.groups}, {"M1_KD", pc.dims[0].k}, {"M1_KH", pc.dims[1].k}, {"M1_KW", pc.dims[2].k}, {"M1_KHW", khw}, {"M1_KS", ks32},
            {"M1_SD", pc.dims[0].s}, {"M1_SH", pc.dims[1].s}, {"M1_SW", pc.dims[2].s}, {"M1_PD", pc.dims[0].p}, {"M1_PH", pc.dims[1].p},
            {"M1_PW_P", pc.dims[2].p}, {"M1_DD", pc.dims[0].d}, {"M1_DH", pc.dims[1].d}, {"M1_DW", pc.dims[2].d},
            {"M1_DCI", dCi}, {"M1_DKD", dKd}, {"M1_DKH", dKh}, {"M1_DKW", dKw},
            {"M1_O_F32", (oDt == ScalarDType::F32) ? 1 : 0}});
  defsS(b, {{"M1_IDX_T", idx32 ? "int" : "long"}, {"M1_X_T", scalarDTypeToMsl(xDt)}, {"M1_W_T", scalarDTypeToMsl(wDt)},
            {"M1_O_T", scalarDTypeToMsl(oDt)}, {"M1_LDX4(P)", ld4Expr(xDt)}, {"M1_LDX4_PW(P)", ld4AlExpr(xDt, xPwAl4)},
            {"M1_LDX2(P)", ld2Expr(xDt)}, {"M1_LDW4_AL(P)", ld4AlExpr(wDt, wAl4)}, {"M1_STO2(P, V)", st2Expr(oDt)},
            {"M1_ACC_REF(I, J)", useSgmmAcc ? "reinterpret_cast<thread float2&>(k_acc[(I)][(J)].thread_elements())" : "k_acc[(I)][(J)]"}});
  emitEpilogueMacro(b, epi, slots); emitSpatialTailMacros(b, tail);

  b.raw(useSgmmAcc ? kSgmmHelpers : kSgmmMma2Helpers);
  b.raw(R"MSL(
static inline void m1_safe_w(device const M1_W_T* wb, threadgroup float* sw, int k0, int co0, int Cog, int K, int wr0, int wc) {
#pragma unroll
  for (int p = 0; p < M1_W_PER; ++p) {
    const int r = wr0 + p * M1_W_RS;
    if (!M1_WG || r < M1_BM) {
      const int k = k0 + wc; float4 v = float4(0.0f);
      if (co0 + r < Cog) {
        if (long(k) >= 0L && long(k) + 3L < long(K)) v = M1_LDW4_AL(wb + M1_IDX_T(r) * M1_IDX_T(K) + k);
        else for (int e = 0; e < 4; ++e) if (k + e < K) v[e] = float(wb[M1_IDX_T(r) * M1_IDX_T(K) + k + e]);
      }
      *(threadgroup float4*)(sw + r * M1_LDW + wc) = v;
    }
  }
}
#if !M1_PW
static inline void m1_unravel(ulong p, bool m32, uint HWo, ulong HWo64, int Wo, thread int& od, thread int& oh, thread int& ow) {
  od = int(m32 ? (uint(p) / HWo) : uint(p / HWo64)); const ulong pr = p - ulong(od) * HWo64;
  oh = int(m32 ? (uint(pr) / uint(Wo)) : uint(pr / ulong(Wo))); ow = int(pr - ulong(oh) * ulong(Wo));
}
static inline M1_IDX_T m1_coff(int c, int d, int h, int w, int Hin, int Win, M1_IDX_T PinI) {
  return M1_IDX_T(c) * PinI + (M1_KD > 1 ? M1_IDX_T(d * M1_DD) * M1_IDX_T(Hin) * M1_IDX_T(Win) : M1_IDX_T(0))
       + (M1_KH > 1 ? M1_IDX_T(h * M1_DH) * M1_IDX_T(Win) : M1_IDX_T(0)) + (M1_KW > 1 ? M1_IDX_T(w * M1_DW) : M1_IDX_T(0));
}
static inline void m1_kcoords(int k, thread int& c, thread int& d, thread int& h, thread int& w) {
  c = k / M1_KS; int rt = k - c * M1_KS;
  d = (M1_KD > 1) ? (rt / M1_KHW) : 0; if (M1_KD > 1) rt -= d * M1_KHW;
  h = (M1_KH > 1) ? (rt / M1_KW) : 0; w = (M1_KH > 1) ? (rt - h * M1_KW) : rt;
}
#endif
#if !M1_PW && !M1_K1P
static inline float4 m1_ld_x4(device const M1_X_T* b, M1_IDX_T o) {
#if M1_W4
  return M1_LDX4(b + o);
#else
  device const M1_X_T* s = b + o; return float4(float(s[0]), float(s[M1_SW]), float(s[2 * M1_SW]), float(s[3 * M1_SW]));
#endif
}
#endif
#if M1_PW && M1_PIPE && !M1_PW_PIN4
static inline float4 m1_pw_ld4(bool x4, int sp, device const M1_X_T* xp, device const M1_X_T* xp2, M1_IDX_T off) {
  if (x4) return M1_LDX4(xp + off);
  device const M1_X_T* p0 = xp + off;
  device const M1_X_T* p1 = xp2 + off;
  return float4(float(p0[0]), (sp > 1) ? float(p0[1]) : float(p1[1 - sp]),
                (sp > 2) ? float(p0[2]) : float(p1[2 - sp]), float(p1[3 - sp]));
}
#endif
#if M1_K1P_DBW
static inline float4 m1_k1p_dbw_ld4(int kc, int kh, int kw, bool mpOk, device const float* xbase,
                                    int ih1, int iw1, int ow1, int Hi, int Wi, M1_IDX_T PinI) {
  int c1 = kc, h1 = kh + 1;
  if (h1 == 3) { h1 = 0; ++c1; }
  const int r0i = ih1 + kh, r1i = ih1 + h1;
  const bool hr0 = mpOk && (uint(r0i) < uint(Hi)), hr1 = mpOk && (uint(r1i) < uint(Hi));
  device const float* p0 = xbase + M1_IDX_T(kc) * PinI + (hr0 ? M1_IDX_T(r0i) * M1_IDX_T(Wi) : M1_IDX_T(0));
  device const float* p1 = xbase + M1_IDX_T(c1) * PinI + (hr1 ? M1_IDX_T(r1i) * M1_IDX_T(Wi) : M1_IDX_T(0));
#if M1_K1P_F2
  const int ew = ow1 * 2;
  const bool f2Ok = (ew >= 0 && ew + 1 < Wi);
  if (kw == 0) {
    const float2 a12 = (hr0 && f2Ok) ? *(const device float2*)(p0 + ew)
                                     : float2((hr0 && uint(ew) < uint(Wi)) ? p0[ew] : 0.0f,
                                              (hr0 && uint(ew + 1) < uint(Wi)) ? p0[ew + 1] : 0.0f);
    return float4((hr0 && uint(iw1) < uint(Wi)) ? p0[iw1] : 0.0f, a12.x, a12.y,
                  (hr1 && uint(iw1) < uint(Wi)) ? p1[iw1] : 0.0f);
  }
  if (kw == 1) {
    const float2 a12 = (hr0 && f2Ok) ? *(const device float2*)(p0 + ew)
                                     : float2((hr0 && uint(ew) < uint(Wi)) ? p0[ew] : 0.0f,
                                              (hr0 && uint(ew + 1) < uint(Wi)) ? p0[ew + 1] : 0.0f);
    return float4(a12.x, a12.y, (hr1 && uint(iw1) < uint(Wi)) ? p1[iw1] : 0.0f,
                  (hr1 && uint(ew) < uint(Wi)) ? p1[ew] : 0.0f);
  }
  const float2 b12 = (hr1 && f2Ok) ? *(const device float2*)(p1 + ew)
                                   : float2((hr1 && uint(ew) < uint(Wi)) ? p1[ew] : 0.0f,
                                            (hr1 && uint(ew + 1) < uint(Wi)) ? p1[ew + 1] : 0.0f);
  return float4((hr0 && uint(ew + 1) < uint(Wi)) ? p0[ew + 1] : 0.0f,
                (hr1 && uint(iw1) < uint(Wi)) ? p1[iw1] : 0.0f, b12.x, b12.y);
#else
  (void)ow1;
  const int w0 = iw1 + kw;
  if (kw == 0) {
    return float4((hr0 && uint(w0) < uint(Wi)) ? p0[w0] : 0.0f,
                  (hr0 && uint(w0 + 1) < uint(Wi)) ? p0[w0 + 1] : 0.0f,
                  (hr0 && uint(w0 + 2) < uint(Wi)) ? p0[w0 + 2] : 0.0f,
                  (hr1 && uint(iw1) < uint(Wi)) ? p1[iw1] : 0.0f);
  }
  if (kw == 1) {
    return float4((hr0 && uint(w0) < uint(Wi)) ? p0[w0] : 0.0f,
                  (hr0 && uint(w0 + 1) < uint(Wi)) ? p0[w0 + 1] : 0.0f,
                  (hr1 && uint(iw1) < uint(Wi)) ? p1[iw1] : 0.0f,
                  (hr1 && uint(iw1 + 1) < uint(Wi)) ? p1[iw1 + 1] : 0.0f);
  }
  return float4((hr0 && uint(w0) < uint(Wi)) ? p0[w0] : 0.0f,
                (hr1 && uint(iw1) < uint(Wi)) ? p1[iw1] : 0.0f,
                (hr1 && uint(iw1 + 1) < uint(Wi)) ? p1[iw1 + 1] : 0.0f,
                (hr1 && uint(iw1 + 2) < uint(Wi)) ? p1[iw1 + 2] : 0.0f);
#endif
}
#elif M1_K1P
static inline float4 m1_k1p_ld4(int kBase, int c0, int d0, int h0, int w0,
                                int K, bool fullK, bool inBounds, device const M1_X_T* xp,
                                int id0, int ih0, int iw0, int Di, int Hi, int Wi, M1_IDX_T PinI) {
  if (fullK && M1_DW == 1 && M1_KW >= 4 && w0 + 3 < M1_KW) {
    if (inBounds) return M1_LDX4(xp + m1_coff(c0, d0, h0, w0, Hi, Wi, PinI));
    const int id = (M1_3D != 0) ? (id0 + d0 * M1_DD) : 0, ih = ih0 + h0 * M1_DH, iw = iw0 + w0;
    if ((M1_3D == 0 || uint(id) < uint(Di)) && uint(ih) < uint(Hi)) {
      const M1_IDX_T rb = M1_IDX_T(c0) * PinI + ((M1_3D != 0 ? M1_IDX_T(id) * M1_IDX_T(Hi) : M1_IDX_T(0)) + M1_IDX_T(ih)) * M1_IDX_T(Wi);
      if (iw >= 0 && iw + 3 < Wi) return M1_LDX4(xp + rb + M1_IDX_T(iw));
      float4 v = float4(0.0f);
#pragma unroll
      for (int e = 0; e < 4; ++e) if (uint(iw + e) < uint(Wi)) v[e] = float(xp[rb + M1_IDX_T(iw + e)]);
      return v;
    }
    return float4(0.0f);
  }
  if (inBounds && fullK && M1_DW == 1 && M1_KW >= 3) {
    int c1 = c0, d1 = d0, h1 = h0;
    if (M1_KH > 1) { if (++h1 == M1_KH) { h1 = 0; if (M1_KD > 1) { if (++d1 == M1_KD) { d1 = 0; ++c1; } } else ++c1; } }
    else if (M1_KD > 1) { if (++d1 == M1_KD) { d1 = 0; ++c1; } }
    else ++c1;
    device const M1_X_T* p0 = xp + m1_coff(c0, d0, h0, w0, Hi, Wi, PinI);
    device const M1_X_T* p1 = xp + m1_coff(c1, d1, h1, 0, Hi, Wi, PinI);
    const int rem = M1_KW - w0;
    if (rem == 2) { const float2 a = M1_LDX2(p0), b = M1_LDX2(p1); return float4(a.x, a.y, b.x, b.y); }
    if (rem == 3) { const float2 a = M1_LDX2(p0); return float4(a.x, a.y, float(p0[2]), float(p1[0])); }
    const float2 b = M1_LDX2(p1); return float4(float(p0[0]), b.x, b.y, float(p1[2]));
  }
  float4 v = float4(0.0f);
  int c = c0, d = d0, h = h0, w = w0;
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    if (fullK || kBase + e < K) {
      if (inBounds) {
        v[e] = float(xp[m1_coff(c, d, h, w, Hi, Wi, PinI)]);
      } else {
        const int id = (M1_3D != 0) ? (id0 + d * M1_DD) : 0, ih = ih0 + h * M1_DH, iw = iw0 + w * M1_DW;
        if ((M1_3D == 0 || uint(id) < uint(Di)) && uint(ih) < uint(Hi) && uint(iw) < uint(Wi))
          v[e] = float(xp[M1_IDX_T(c) * PinI + ((M1_3D != 0 ? M1_IDX_T(id) * M1_IDX_T(Hi) : M1_IDX_T(0)) + M1_IDX_T(ih)) * M1_IDX_T(Wi) + M1_IDX_T(iw)]);
      }
    }
    if (e < 3) {
      if (M1_KW > 1) { if (++w == M1_KW) { w = 0; if (M1_KH > 1) { if (++h == M1_KH) { h = 0; if (M1_KD > 1) { if (++d == M1_KD) { d = 0; ++c; } } else ++c; } } else if (M1_KD > 1) { if (++d == M1_KD) { d = 0; ++c; } } else ++c; } }
      else if (M1_KH > 1) { if (++h == M1_KH) { h = 0; if (M1_KD > 1) { if (++d == M1_KD) { d = 0; ++c; } } else ++c; } }
      else if (M1_KD > 1) { if (++d == M1_KD) { d = 0; ++c; } }
      else ++c;
    }
  }
  return v;
}
#endif
#if !M1_PW && !M1_K1P && M1_STEP
static inline void m1_sinit(int xr0, int Hin, int Win, M1_IDX_T PinI, thread int (&ci)[M1_X_PER], thread int (&kd)[M1_X_PER], thread int (&kh)[M1_X_PER], thread int (&kw)[M1_X_PER], thread M1_IDX_T (&off)[M1_X_PER]) {
#pragma unroll
  for (int p = 0; p < M1_X_PER; ++p) { m1_kcoords(xr0 + p * M1_X_RS, ci[p], kd[p], kh[p], kw[p]); off[p] = m1_coff(ci[p], kd[p], kh[p], kw[p], Hin, Win, PinI); }
}
static inline void m1_sadv(int p, int Hin, int Win, M1_IDX_T PinI, thread int (&ci)[M1_X_PER], thread int (&kd)[M1_X_PER], thread int (&kh)[M1_X_PER], thread int (&kw)[M1_X_PER], thread M1_IDX_T (&off)[M1_X_PER]) {
  if (M1_DKW != 0) kw[p] += M1_DKW; if (M1_KH > 1 && M1_DKH != 0) kh[p] += M1_DKH; if (M1_KD > 1 && M1_DKD != 0) kd[p] += M1_DKD; if (M1_DCI != 0) ci[p] += M1_DCI;
  if (M1_KW > 1 && kw[p] >= M1_KW) { kw[p] -= M1_KW; if (M1_KH > 1) ++kh[p]; else if (M1_KD > 1) ++kd[p]; else ++ci[p]; }
  if (M1_KH > 1 && kh[p] >= M1_KH) { kh[p] -= M1_KH; if (M1_KD > 1) ++kd[p]; else ++ci[p]; }
  if (M1_KD > 1 && kd[p] >= M1_KD) { kd[p] -= M1_KD; ++ci[p]; }
  off[p] = m1_coff(ci[p], kd[p], kh[p], kw[p], Hin, Win, PinI);
}
#endif
)MSL");

  BuiltinUsage bu; bu.gid = bu.npg = bu.tid = bu.lane = bu.sgid = true; emitKernelSignature(b, fn.getName().str(), slots, bu, t.nt);
  emitConvSwizzle2D(b);
  b.raw(R"MSL(
  const int k_Ci = int(M1_CIN_E), k_Co = int(M1_COUT_E);
#if !M1_PW
  const int k_Di = int(M1_DIN_E), k_Hi = int(M1_HIN_E), k_Wi = int(M1_WIN_E), k_Do = int(M1_DOUT_E), k_Ho = int(M1_HOUT_E), k_Wo = int(M1_WOUT_E);
  const ulong k_HWo64 = ulong(k_Ho) * ulong(k_Wo), k_P64 = ulong(k_Do) * k_HWo64;
  const long k_Pin = long(k_Di) * long(k_Hi) * long(k_Wi);
  const uint k_HWo = uint(k_HWo64); (void)k_HWo; (void)k_Do;
#else
  const ulong k_P64 = ulong(M1_DOUT_E) * ulong(M1_HOUT_E) * ulong(M1_WOUT_E);
  const long k_Pin = long(k_P64);
#endif
  const int k_Cig = (M1_G == 1) ? k_Ci : (k_Ci / M1_G), k_Cog = (M1_G == 1) ? k_Co : (k_Co / M1_G);
  const int k_K = k_Cig * M1_KS, k_KF = (M1_KMULT != 0) ? k_K : ((k_K / M1_BK) * M1_BK);
  const M1_IDX_T k_PinI = M1_IDX_T(k_Pin);
  const uint k_P = uint(k_P64);
#if M1_HAS_TAIL
  const bool k_m32 = (ulong(M1_N_E) * k_P64 <= 0xfffffffful);
  const int k_ntg = (M1_G == 1) ? int(tenon_gid.z) : (int(tenon_gid.z) / M1_G);
  const int k_g = (M1_G == 1) ? 0 : (int(tenon_gid.z) - k_ntg * M1_G), k_co0 = int(k_gy) * M1_BM;
  const ulong k_pt0 = ulong(k_gx) * ulong(M1_BN);
  if (k_ntg >= int(M1_N_E) || (!M1_COMULT && k_co0 >= k_Cog) || k_pt0 >= k_P64) return;
  const ulong k_m0 = ulong(k_ntg) * k_P64 + k_pt0, k_M = ulong(k_ntg + 1) * k_P64;
#else
  const ulong k_M = ulong(M1_N_E) * k_P64; const bool k_m32 = (k_M <= 0xfffffffful);
  const int k_g = (M1_G == 1) ? 0 : int(tenon_gid.z), k_co0 = int(k_gy) * M1_BM;
  const ulong k_m0 = ulong(k_gx) * ulong(M1_BN);
  if ((M1_G > 1 && k_g >= M1_G) || (!M1_COMULT && k_co0 >= k_Cog) || k_m0 >= k_M) return;
#endif
  alignas(16) threadgroup float k_sm[M1_SMEM];
#if !M1_K1P_DBW
  threadgroup float* k_sw = k_sm; threadgroup float* k_sx = k_sm + M1_BM * M1_LDW;
  const int k_wc = int(tenon_tid % M1_W_VPR) * 4, k_wr0 = int(tenon_tid / M1_W_VPR);
#endif
#if !M1_K1P
  const int k_xc = int(tenon_tid % M1_X_VPR) * 4, k_xr0 = int(tenon_tid / M1_X_VPR);
#endif
  device const M1_W_T* k_wb = M1_W_PTR + long(k_g * k_Cog + k_co0) * long(k_K);
  const uint k_sgr = (tenon_sgid / M1_SG_N) * M1_SGR, k_sgc = (tenon_sgid % M1_SG_N) * M1_SGL;
#if M1_USE_SGMM
  simdgroup_float8x8 k_acc[M1_FM][M1_FN]; m1_zero_acc(k_acc);
#else
  const uint k_qid = tenon_lane >> 2u, k_fr = (k_qid & 4u) + ((tenon_lane >> 1u) & 3u), k_fc = ((k_qid & 2u) << 1u) + ((tenon_lane & 1u) << 1u);
  float2 k_acc[M1_FM][M1_FN]; m1_zero_acc2(k_acc);
#endif
  (void)k_KF; (void)k_PinI; (void)k_P; (void)k_m32; (void)k_Cog; (void)k_Cig;
#if M1_PW
  const ulong k_mx = k_m0 + ulong(k_xc), k_nx = (k_mx < k_M) ? (k_m32 ? ulong(uint(k_mx) / k_P) : (k_mx / k_P64)) : 0ul, k_px = (k_mx < k_M) ? (k_mx - k_nx * k_P64) : 0ul;
  device const M1_X_T* k_xb = M1_X_PTR + (long(k_nx) * long(k_Ci) + long(k_g) * long(k_Cig)) * k_Pin;
  device const M1_X_T* k_xp = k_xb + long(k_px);
#if M1_PIPE
  if ((M1_COMULT || k_co0 + M1_BM <= k_Cog) && (M1_KGEBK || k_KF > 0) && (k_m0 + ulong(M1_BN) <= k_M) && (k_P64 >= 4ul)) {
#if !M1_PW_PIN4
    const ulong k_ep0_pw = k_m0 - (k_m32 ? ulong(uint(k_m0) / k_P) : (k_m0 / k_P64)) * k_P64;
    if (((k_P64 & 3ul) == 0ul) || (k_ep0_pw + ulong(M1_BN) <= k_P64)) {
#endif
)MSL");

  auto emitPwFastLoop = [&](bool boundaryCross) {
    std::string xStepExpr = (t.bk % t.xRs == 0u)
                                ? (t.bk / t.xRs == 1u ? "k_xs" : ("(k_xs * " + std::to_string(t.bk / t.xRs) + ")"))
                                : "(M1_IDX_T(M1_BK) * k_PinI)";
    std::string ldX = boundaryCross ? "m1_pw_ld4(k_x4, k_sp, k_xp0, k_xp2_0, M1_IDX_T(p) * k_xs)"
                                    : "M1_LDX4_PW(k_xp0 + M1_IDX_T(p) * k_xs)";
    std::string ldXTail = boundaryCross ? "m1_pw_ld4(k_x4, k_sp, k_xp, k_xb + long(k_Ci) * k_Pin, M1_IDX_T(k) * k_PinI)"
                                        : "M1_LDX4_PW(k_xp + M1_IDX_T(k) * k_PinI)";
    if (boundaryCross) {
      b.line("const bool k_x4 = (k_mx + 3ul < k_M) && (k_px + 3ul < k_P64);");
      b.line("const int k_sp = int(k_P64 - k_px);");
      b.line("device const M1_X_T* k_xp2_0 = k_xb + (long(k_Ci) + long(k_xr0)) * k_Pin;");
    }
    b.raw(R"MSL(
      device const M1_W_T* k_wp0 = k_wb + M1_IDX_T(k_wr0) * M1_IDX_T(k_K) + k_wc;
      const M1_IDX_T k_ws = M1_IDX_T(M1_W_RS) * M1_IDX_T(k_K);
      const uint k_sw0 = uint(k_wr0) * M1_LDW + uint(k_wc);
      device const M1_X_T* k_xp0 = k_xp + M1_IDX_T(k_xr0) * k_PinI;
      const M1_IDX_T k_xs = M1_IDX_T(M1_X_RS) * k_PinI;
      const uint k_sx0 = uint(k_xr0) * M1_LDX + uint(k_xc);
      {
#pragma unroll
        for (int p = 0; p < M1_W_PER; ++p) if (!M1_WG || k_wr0 + p * M1_W_RS < M1_BM)
          *(threadgroup float4*)(k_sw + k_sw0 + uint(p * M1_W_RS) * M1_LDW) = M1_LDW4_AL(k_wp0 + M1_IDX_T(p) * k_ws);
#pragma unroll
        for (int p = 0; p < M1_X_PER; ++p) if (!M1_XG || k_xr0 + p * M1_X_RS < M1_BK)
          *(threadgroup float4*)(k_sx + k_sx0 + uint(p * M1_X_RS) * M1_LDX) = )MSL");
    b.raw(ldX + ";\n");
    b.raw(R"MSL(
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (int k0 = 0; k0 + M1_BK < k_KF; k0 += M1_BK) {
        if (!M1_WG || k_wr0 < M1_BM) k_wp0 += M1_BK;
        if (!M1_XG || k_xr0 < M1_BK) { k_xp0 += )MSL");
    b.raw(xStepExpr + ";");
    if (boundaryCross) b.raw(" k_xp2_0 += " + xStepExpr + ";");
    b.raw(R"MSL( }
        float4 rw[M1_W_PER], rx[M1_X_PER];
#pragma unroll
        for (int p = 0; p < M1_W_PER; ++p) if (!M1_WG || k_wr0 + p * M1_W_RS < M1_BM) rw[p] = M1_LDW4_AL(k_wp0 + M1_IDX_T(p) * k_ws);
#pragma unroll
        for (int p = 0; p < M1_X_PER; ++p) if (!M1_XG || k_xr0 + p * M1_X_RS < M1_BK) rx[p] = )MSL");
    b.raw(ldX + ";\n");
    b.raw(R"MSL(
        m1_sgmm_mma2(k_acc, k_sw, k_sx, k_sgr, k_sgc, k_fr, k_fc); threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
        for (int p = 0; p < M1_W_PER; ++p) if (!M1_WG || k_wr0 + p * M1_W_RS < M1_BM) *(threadgroup float4*)(k_sw + k_sw0 + uint(p * M1_W_RS) * M1_LDW) = rw[p];
#pragma unroll
        for (int p = 0; p < M1_X_PER; ++p) if (!M1_XG || k_xr0 + p * M1_X_RS < M1_BK) *(threadgroup float4*)(k_sx + k_sx0 + uint(p * M1_X_RS) * M1_LDX) = rx[p];
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      m1_sgmm_mma2(k_acc, k_sw, k_sx, k_sgr, k_sgc, k_fr, k_fc);
#if !M1_KMULT
      if (k_KF < k_K) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        m1_safe_w(k_wb, k_sw, k_KF, k_co0, k_Cog, k_K, k_wr0, k_wc);
#pragma unroll
        for (int p = 0; p < M1_X_PER; ++p) { const int rr = k_xr0 + p * M1_X_RS; if (!M1_XG || rr < M1_BK) {
          const int k = k_KF + rr; *(threadgroup float4*)(k_sx + k_sx0 + uint(p * M1_X_RS) * M1_LDX) = (k < k_K) ? )MSL");
    b.raw(ldXTail + " : float4(0.0f); } }\n");
    b.raw(R"MSL(
        threadgroup_barrier(mem_flags::mem_threadgroup); m1_sgmm_mma2(k_acc, k_sw, k_sx, k_sgr, k_sgc, k_fr, k_fc);
      }
#endif
)MSL");
  };

  emitPwFastLoop(false);
  b.raw(R"MSL(
#if !M1_PW_PIN4
    } else {
)MSL");
  emitPwFastLoop(true);
  b.raw(R"MSL(
    }
#endif
  } else
#endif
  {
    const bool k_x4 = (k_mx + 3ul < k_M) && (k_px + 3ul < k_P64);
    for (int k0 = 0; k0 < k_K; k0 += M1_BK) {
      m1_safe_w(k_wb, k_sw, k0, k_co0, k_Cog, k_K, k_wr0, k_wc);
#pragma unroll
      for (int p = 0; p < M1_X_PER; ++p) { const int rr = k_xr0 + p * M1_X_RS; if (!M1_XG || rr < M1_BK) {
        const int k = k0 + rr; float4 v = float4(0.0f);
        if (k < k_K) { if (k_x4) v = M1_LDX4(k_xp + M1_IDX_T(k) * k_PinI);
          else for (int e = 0; e < 4; ++e) if (k_mx + ulong(e) < k_M) { const ulong me = k_mx + ulong(e), ne = k_m32 ? ulong(uint(me) / k_P) : (me / k_P64), pe = me - ne * k_P64; v[e] = float(M1_X_PTR[(long(ne) * long(k_Ci) + long(k_g * k_Cig + k)) * k_Pin + long(pe)]); } }
        *(threadgroup float4*)(k_sx + rr * M1_LDX + k_xc) = v; } }
      threadgroup_barrier(mem_flags::mem_threadgroup); m1_sgmm_mma2(k_acc, k_sw, k_sx, k_sgr, k_sgc, k_fr, k_fc);
      if (k0 + M1_BK < k_K) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
#elif M1_K1P_DBW
  const uint k_col = tenon_tid & 31u, k_kgrp = tenon_tid >> 5u;
  const int k_kr0 = int(k_kgrp * 4u);
  const ulong k_m1p = k_m0 + ulong(k_col);
  const bool k_mpok = (k_m1p < k_M);
  const ulong k_n1p = k_mpok ? (k_m32 ? ulong(uint(k_m1p) / k_P) : (k_m1p / k_P64)) : 0ul;
  int k_od1 = 0, k_oh1 = 0, k_ow1 = 0;
  if (k_mpok) m1_unravel(k_m1p - k_n1p * k_P64, k_m32, k_HWo, k_HWo64, k_Wo, k_od1, k_oh1, k_ow1);
  const int k_ih1 = k_oh1 * M1_SH - M1_PH, k_iw1 = k_ow1 * M1_SW - M1_PW_P;
  device const float* k_xbase1 = k_mpok ? (M1_X_PTR + (long(k_n1p) * long(k_Ci) + long(k_g) * long(k_Cig)) * k_Pin) : M1_X_PTR;
  int k_kc = k_kr0 / 9, k_rem0 = k_kr0 - k_kc * 9, k_kh = k_rem0 / 3, k_kw = k_rem0 - k_kh * 3;
  const uint k_sxs = M1_BK * M1_LDX, k_sx0 = uint(k_kr0) * M1_LDX + k_col;
  device const float* k_wsg = k_wb + M1_IDX_T(k_sgr + k_fr) * M1_IDX_T(k_K) + int(k_fc);
  {
    const float4 rx = m1_k1p_dbw_ld4(k_kc, k_kh, k_kw, k_mpok, k_xbase1, k_ih1, k_iw1, k_ow1, k_Hi, k_Wi, k_PinI);
    k_sm[k_sx0] = rx.x; k_sm[k_sx0 + M1_LDX] = rx.y; k_sm[k_sx0 + 2u * M1_LDX] = rx.z; k_sm[k_sx0 + 3u * M1_LDX] = rx.w;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint k_cur = 0u;
  for (int k0 = 0; k0 + 32 < k_K; k0 += 32) {
    const uint k_nxt = k_cur ^ 1u;
    k_kc += 3; k_kh += 1; k_kw += 2;
    if (k_kw >= 3) { k_kw -= 3; ++k_kh; }
    if (k_kh >= 3) { k_kh -= 3; ++k_kc; }
    const float4 rx = m1_k1p_dbw_ld4(k_kc, k_kh, k_kw, k_mpok, k_xbase1, k_ih1, k_iw1, k_ow1, k_Hi, k_Wi, k_PinI);
    threadgroup float* sx = k_sm + k_cur * k_sxs;
    device const float* wk = k_wsg + k0;
#pragma unroll
    for (uint ks = 0u; ks < 32u; ks += 8u) {
      const float2 b0 = *(const threadgroup float2*)(sx + (ks + k_fr) * M1_LDX + k_sgc + k_fc);
      const float2 b1 = *(const threadgroup float2*)(sx + (ks + k_fr) * M1_LDX + k_sgc + 8u + k_fc);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 ai = *(const device float2*)(wk + M1_IDX_T(i * 8) * M1_IDX_T(k_K) + int(ks));
        k_acc[i][0] = tenon_mma2_f32(ai, b0, k_acc[i][0]);
        k_acc[i][1] = tenon_mma2_f32(ai, b1, k_acc[i][1]);
      }
    }
    threadgroup float* sxn = k_sm + k_nxt * k_sxs;
    sxn[k_sx0] = rx.x; sxn[k_sx0 + M1_LDX] = rx.y; sxn[k_sx0 + 2u * M1_LDX] = rx.z; sxn[k_sx0 + 3u * M1_LDX] = rx.w;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    k_cur = k_nxt;
  }
  {
    threadgroup float* sx = k_sm + k_cur * k_sxs;
    device const float* wk = k_wsg + (k_K - 32);
#pragma unroll
    for (uint ks = 0u; ks < 32u; ks += 8u) {
      const float2 b0 = *(const threadgroup float2*)(sx + (ks + k_fr) * M1_LDX + k_sgc + k_fc);
      const float2 b1 = *(const threadgroup float2*)(sx + (ks + k_fr) * M1_LDX + k_sgc + 8u + k_fc);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 ai = *(const device float2*)(wk + M1_IDX_T(i * 8) * M1_IDX_T(k_K) + int(ks));
        k_acc[i][0] = tenon_mma2_f32(ai, b0, k_acc[i][0]);
        k_acc[i][1] = tenon_mma2_f32(ai, b1, k_acc[i][1]);
      }
    }
  }
#elif M1_K1P
  const uint k_col = tenon_tid % M1_BN, k_kgrp = tenon_tid / M1_BN;
  const int k_kr0 = int(k_kgrp * (M1_K1P_C * 4u));
  const ulong k_m1p = k_m0 + ulong(k_col);
  device const M1_X_T* k_xp1 = M1_X_PTR;
  int k_id1 = (M1_3D != 0) ? (-(M1_KD * M1_DD) - 1) : 0;
  int k_ih1 = -(M1_KH * M1_DH) - 1, k_iw1 = 0;
  bool k_in1 = false;
  if (k_m1p < k_M) {
    const ulong k_n1p = k_m32 ? ulong(uint(k_m1p) / k_P) : (k_m1p / k_P64);
    int od1, oh1, ow1; m1_unravel(k_m1p - k_n1p * k_P64, k_m32, k_HWo, k_HWo64, k_Wo, od1, oh1, ow1);
    k_id1 = (M1_3D != 0) ? (od1 * M1_SD - M1_PD) : 0; k_ih1 = oh1 * M1_SH - M1_PH; k_iw1 = ow1 * M1_SW - M1_PW_P;
    device const M1_X_T* k_xbase1 = M1_X_PTR + (long(k_n1p) * long(k_Ci) + long(k_g) * long(k_Cig)) * k_Pin;
    k_in1 = (M1_NOPAD != 0) ||
            ((M1_3D == 0 || (k_id1 >= 0 && k_id1 + (M1_KD - 1) * M1_DD < k_Di)) &&
             (k_ih1 >= 0 && k_ih1 + (M1_KH - 1) * M1_DH < k_Hi) &&
             (k_iw1 >= 0 && k_iw1 + (M1_KW - 1) * M1_DW < k_Wi));
    k_xp1 = k_in1 ? (k_xbase1 + ((M1_3D != 0 ? long(k_id1) * long(k_Hi) : 0L) + long(k_ih1)) * long(k_Wi) + long(k_iw1)) : k_xbase1;
  }
  const uint k_sx0 = uint(k_kr0) * M1_LDX + k_col;
  if ((M1_COMULT || k_co0 + M1_BM <= k_Cog) && (M1_KGEBK || k_KF > 0)) {
    device const M1_W_T* k_wp0 = k_wb + M1_IDX_T(k_wr0) * M1_IDX_T(k_K) + k_wc;
    const M1_IDX_T k_ws = M1_IDX_T(M1_W_RS) * M1_IDX_T(k_K);
    const uint k_sw0 = uint(k_wr0) * M1_LDW + uint(k_wc);
    for (int k0 = 0; k0 < k_KF; k0 += M1_BK) {
#pragma unroll
      for (int p = 0; p < M1_W_PER; ++p) if (!M1_WG || k_wr0 + p * M1_W_RS < M1_BM)
        *(threadgroup float4*)(k_sw + k_sw0 + uint(p * M1_W_RS) * M1_LDW) = M1_LDW4_AL(k_wp0 + M1_IDX_T(p) * k_ws);
      if (!M1_WG || k_wr0 < M1_BM) k_wp0 += M1_BK;
      int kc, kd, kh, kw; m1_kcoords(k0 + k_kr0, kc, kd, kh, kw);
#pragma unroll
      for (int q = 0; q < M1_K1P_C; ++q) {
        const float4 v = m1_k1p_ld4(k0 + k_kr0 + q * 4, kc, kd, kh, kw, k_K, true, k_in1, k_xp1, k_id1, k_ih1, k_iw1, k_Di, k_Hi, k_Wi, k_PinI);
        const uint ro = k_sx0 + uint(q * 4) * M1_LDX;
        k_sx[ro] = v.x; k_sx[ro + M1_LDX] = v.y; k_sx[ro + 2u * M1_LDX] = v.z; k_sx[ro + 3u * M1_LDX] = v.w;
        if (q + 1 < M1_K1P_C) {
          if (M1_KW >= 4) {
            kw += 4;
            if (kw >= M1_KW) {
              kw -= M1_KW;
              if (M1_KH > 1) { if (++kh == M1_KH) { kh = 0; if (M1_KD > 1) { if (++kd == M1_KD) { kd = 0; ++kc; } } else ++kc; } }
              else if (M1_KD > 1) { if (++kd == M1_KD) { kd = 0; ++kc; } }
              else ++kc;
            }
          } else {
            m1_kcoords(k0 + k_kr0 + (q + 1) * 4, kc, kd, kh, kw);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup); m1_sgmm_mma(k_acc, k_sw, k_sx, int(k_sgr), int(k_sgc));
      if (k0 + M1_BK < k_K) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#if !M1_KMULT
    if (k_KF < k_K) {
      m1_safe_w(k_wb, k_sw, k_KF, k_co0, k_Cog, k_K, k_wr0, k_wc);
      int kc, kd, kh, kw; m1_kcoords(k_KF + k_kr0, kc, kd, kh, kw);
#pragma unroll
      for (int q = 0; q < M1_K1P_C; ++q) {
        const float4 v = m1_k1p_ld4(k_KF + k_kr0 + q * 4, kc, kd, kh, kw, k_K, false, k_in1, k_xp1, k_id1, k_ih1, k_iw1, k_Di, k_Hi, k_Wi, k_PinI);
        const uint ro = k_sx0 + uint(q * 4) * M1_LDX;
        k_sx[ro] = v.x; k_sx[ro + M1_LDX] = v.y; k_sx[ro + 2u * M1_LDX] = v.z; k_sx[ro + 3u * M1_LDX] = v.w;
        if (q + 1 < M1_K1P_C) m1_kcoords(k_KF + k_kr0 + (q + 1) * 4, kc, kd, kh, kw);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup); m1_sgmm_mma(k_acc, k_sw, k_sx, int(k_sgr), int(k_sgc));
    }
#endif
  } else {
    for (int k0 = 0; k0 < k_K; k0 += M1_BK) {
      m1_safe_w(k_wb, k_sw, k0, k_co0, k_Cog, k_K, k_wr0, k_wc);
      const bool k_fk = (M1_KMULT != 0) || (k0 + M1_BK <= k_K);
      int kc, kd, kh, kw; m1_kcoords(k0 + k_kr0, kc, kd, kh, kw);
#pragma unroll
      for (int q = 0; q < M1_K1P_C; ++q) {
        const float4 v = m1_k1p_ld4(k0 + k_kr0 + q * 4, kc, kd, kh, kw, k_K, k_fk, k_in1, k_xp1, k_id1, k_ih1, k_iw1, k_Di, k_Hi, k_Wi, k_PinI);
        const uint ro = k_sx0 + uint(q * 4) * M1_LDX;
        k_sx[ro] = v.x; k_sx[ro + M1_LDX] = v.y; k_sx[ro + 2u * M1_LDX] = v.z; k_sx[ro + 3u * M1_LDX] = v.w;
        if (q + 1 < M1_K1P_C) m1_kcoords(k0 + k_kr0 + (q + 1) * 4, kc, kd, kh, kw);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup); m1_sgmm_mma(k_acc, k_sw, k_sx, int(k_sgr), int(k_sgc));
      if (k0 + M1_BK < k_K) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
#else
  const ulong k_m1 = k_m0 + ulong(M1_BN - 1);
  const ulong k_n0 = k_m32 ? ulong(uint(k_m0) / k_P) : (k_m0 / k_P64), k_p0 = k_m0 - k_n0 * k_P64;
  const ulong k_n1 = (k_m1 < k_M) ? (k_m32 ? ulong(uint(k_m1) / k_P) : (k_m1 / k_P64)) : (k_n0 + 1ul), k_p1 = (k_m1 < k_M) ? (k_m1 - k_n1 * k_P64) : 0ul;
  int k_od0, k_oh0, k_ow0; m1_unravel(k_p0, k_m32, k_HWo, k_HWo64, k_Wo, k_od0, k_oh0, k_ow0);
  const int k_idlo = k_od0 * M1_SD - M1_PD, k_ihlo = k_oh0 * M1_SH - M1_PH, k_iwlo = k_ow0 * M1_SW - M1_PW_P;
  const bool k_fast = (M1_COMULT || k_co0 + M1_BM <= k_Cog) && (k_m1 < k_M) && (k_n0 == k_n1) &&
      (k_m32 ? (uint(k_p0) / uint(k_Wo) == uint(k_p1) / uint(k_Wo)) : (k_p0 / ulong(k_Wo) == k_p1 / ulong(k_Wo))) &&
      (k_idlo >= 0) && (k_idlo + (M1_KD - 1) * M1_DD < k_Di) && (k_ihlo >= 0) && (k_ihlo + (M1_KH - 1) * M1_DH < k_Hi) &&
      (k_iwlo >= 0) && (k_iwlo + (M1_BN - 1) * M1_SW + (M1_KW - 1) * M1_DW < k_Wi);
#if M1_STEP
  int k_ci[M1_X_PER], k_kd[M1_X_PER], k_kh[M1_X_PER], k_kw[M1_X_PER]; M1_IDX_T k_off[M1_X_PER];
#endif
  if (k_fast) {
    device const M1_X_T* k_xpix = M1_X_PTR + (long(k_n0) * long(k_Ci) + long(k_g) * long(k_Cig)) * k_Pin + (long(k_idlo) * long(k_Hi) + long(k_ihlo)) * long(k_Wi) + long(k_iwlo + k_xc * M1_SW);
    device const M1_W_T* k_wp0 = k_wb + M1_IDX_T(k_wr0) * M1_IDX_T(k_K) + k_wc;
    const M1_IDX_T k_ws = M1_IDX_T(M1_W_RS) * M1_IDX_T(k_K);
    const uint k_sw0 = uint(k_wr0) * M1_LDW + uint(k_wc), k_sx0 = uint(k_xr0) * M1_LDX + uint(k_xc);
#if M1_STEP
    m1_sinit(k_xr0, k_Hi, k_Wi, k_PinI, k_ci, k_kd, k_kh, k_kw, k_off);
#endif
#if M1_PIPE
    if (M1_KGEBK || k_KF > 0) {
      float4 rw[M1_W_PER], rx[M1_X_PER];
#pragma unroll
      for (int p = 0; p < M1_W_PER; ++p) if (!M1_WG || k_wr0 + p * M1_W_RS < M1_BM)
        *(threadgroup float4*)(k_sw + k_sw0 + uint(p * M1_W_RS) * M1_LDW) = M1_LDW4_AL(k_wp0 + M1_IDX_T(p) * k_ws);
#pragma unroll
      for (int p = 0; p < M1_X_PER; ++p) if (!M1_XG || k_xr0 + p * M1_X_RS < M1_BK) {
        *(threadgroup float4*)(k_sx + k_sx0 + uint(p * M1_X_RS) * M1_LDX) = m1_ld_x4(k_xpix, k_off[p]); m1_sadv(p, k_Hi, k_Wi, k_PinI, k_ci, k_kd, k_kh, k_kw, k_off);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (int k0 = 0; k0 + M1_BK < k_KF; k0 += M1_BK) {
        if (!M1_WG || k_wr0 < M1_BM) k_wp0 += M1_BK;
#pragma unroll
        for (int p = 0; p < M1_W_PER; ++p) if (!M1_WG || k_wr0 + p * M1_W_RS < M1_BM) rw[p] = M1_LDW4_AL(k_wp0 + M1_IDX_T(p) * k_ws);
#pragma unroll
        for (int p = 0; p < M1_X_PER; ++p) if (!M1_XG || k_xr0 + p * M1_X_RS < M1_BK) { rx[p] = m1_ld_x4(k_xpix, k_off[p]); m1_sadv(p, k_Hi, k_Wi, k_PinI, k_ci, k_kd, k_kh, k_kw, k_off); }
        m1_sgmm_mma2(k_acc, k_sw, k_sx, k_sgr, k_sgc, k_fr, k_fc); threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
        for (int p = 0; p < M1_W_PER; ++p) if (!M1_WG || k_wr0 + p * M1_W_RS < M1_BM) *(threadgroup float4*)(k_sw + k_sw0 + uint(p * M1_W_RS) * M1_LDW) = rw[p];
#pragma unroll
        for (int p = 0; p < M1_X_PER; ++p) if (!M1_XG || k_xr0 + p * M1_X_RS < M1_BK) *(threadgroup float4*)(k_sx + k_sx0 + uint(p * M1_X_RS) * M1_LDX) = rx[p];
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      m1_sgmm_mma2(k_acc, k_sw, k_sx, k_sgr, k_sgc, k_fr, k_fc);
#if !M1_KMULT
      if (k_KF < k_K) threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
    }
#else
    for (int k0 = 0; k0 < k_KF; k0 += M1_BK) {
#pragma unroll
      for (int p = 0; p < M1_W_PER; ++p) if (!M1_WG || k_wr0 + p * M1_W_RS < M1_BM)
        *(threadgroup float4*)(k_sw + k_sw0 + uint(p * M1_W_RS) * M1_LDW) = M1_LDW4_AL(k_wp0 + M1_IDX_T(p) * k_ws);
      if (!M1_WG || k_wr0 < M1_BM) k_wp0 += M1_BK;
#pragma unroll
      for (int p = 0; p < M1_X_PER; ++p) { const int r = k_xr0 + p * M1_X_RS; if (!M1_XG || r < M1_BK) {
#if M1_STEP
        *(threadgroup float4*)(k_sx + k_sx0 + uint(p * M1_X_RS) * M1_LDX) = m1_ld_x4(k_xpix, k_off[p]); m1_sadv(p, k_Hi, k_Wi, k_PinI, k_ci, k_kd, k_kh, k_kw, k_off);
#else
        int c, d, h, w; m1_kcoords(k0 + r, c, d, h, w); *(threadgroup float4*)(k_sx + k_sx0 + uint(p * M1_X_RS) * M1_LDX) = m1_ld_x4(k_xpix, m1_coff(c, d, h, w, k_Hi, k_Wi, k_PinI));
#endif
      } }
      threadgroup_barrier(mem_flags::mem_threadgroup); m1_sgmm_mma2(k_acc, k_sw, k_sx, k_sgr, k_sgc, k_fr, k_fc);
      if (k0 + M1_BK < k_K) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#endif
#if !M1_KMULT
    if (k_KF < k_K) {
      m1_safe_w(k_wb, k_sw, k_KF, k_co0, k_Cog, k_K, k_wr0, k_wc);
#pragma unroll
      for (int p = 0; p < M1_X_PER; ++p) { const int rr = k_xr0 + p * M1_X_RS; if (!M1_XG || rr < M1_BK) {
        const int k = k_KF + rr; float4 v = float4(0.0f);
        if (k < k_K) {
#if M1_STEP
          v = m1_ld_x4(k_xpix, k_off[p]);
#else
          int c, d, h, w; m1_kcoords(k, c, d, h, w); v = m1_ld_x4(k_xpix, m1_coff(c, d, h, w, k_Hi, k_Wi, k_PinI));
#endif
        }
        *(threadgroup float4*)(k_sx + k_sx0 + uint(p * M1_X_RS) * M1_LDX) = v; } }
      threadgroup_barrier(mem_flags::mem_threadgroup); m1_sgmm_mma2(k_acc, k_sw, k_sx, k_sgr, k_sgc, k_fr, k_fc);
    }
#endif
  } else {
    const ulong k_mx = k_m0 + ulong(k_xc), k_nx = (k_mx < k_M) ? (k_m32 ? ulong(uint(k_mx) / k_P) : (k_mx / k_P64)) : 0ul, k_px = (k_mx < k_M) ? (k_mx - k_nx * k_P64) : 0ul;
    device const M1_X_T* k_xb = M1_X_PTR + (long(k_nx) * long(k_Ci) + long(k_g) * long(k_Cig)) * k_Pin;
    int k_odx, k_ohx, k_owx; m1_unravel(k_px, k_m32, k_HWo, k_HWo64, k_Wo, k_odx, k_ohx, k_owx);
    const int k_idx0 = k_odx * M1_SD - M1_PD, k_ihx0 = k_ohx * M1_SH - M1_PH, k_iwx0 = k_owx * M1_SW - M1_PW_P;
    const bool k_x4 = (k_mx + 3ul < k_M) && (long(k_owx) >= 0L && long(k_owx) + 3L < long(k_Wo)) && (k_idx0 >= 0) && (k_idx0 + (M1_KD - 1) * M1_DD < k_Di) &&
        (k_ihx0 >= 0) && (k_ihx0 + (M1_KH - 1) * M1_DH < k_Hi) && (k_iwx0 >= 0) && (k_iwx0 + 3 * M1_SW + (M1_KW - 1) * M1_DW < k_Wi);
    device const M1_X_T* k_xpix4 = k_x4 ? (k_xb + (long(k_idx0) * long(k_Hi) + long(k_ihx0)) * long(k_Wi) + long(k_iwx0)) : nullptr;
    const bool k_same_row = (k_mx + 3ul < k_M) && (long(k_owx) >= 0L && long(k_owx) + 3L < long(k_Wo));
    const bool k_full_w = (M1_COMULT || k_co0 + M1_BM <= k_Cog);
    device const M1_W_T* k_wp0 = k_wb + M1_IDX_T(k_wr0) * M1_IDX_T(k_K) + k_wc;
    const M1_IDX_T k_ws = M1_IDX_T(M1_W_RS) * M1_IDX_T(k_K);
    const uint k_sw0 = uint(k_wr0) * M1_LDW + uint(k_wc);
#if M1_HOIST_UNRAVEL
    device const M1_X_T* k_ep[4];
#if !M1_NOPAD
    int k_eid0[4], k_eih0[4], k_eiw0[4];
#endif
    if (!k_x4 && !k_same_row) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const ulong me = k_mx + ulong(e);
        if (me < k_M) {
          const ulong ne = k_m32 ? ulong(uint(me) / k_P) : (me / k_P64); int ode, ohe, owe; m1_unravel(me - ne * k_P64, k_m32, k_HWo, k_HWo64, k_Wo, ode, ohe, owe);
          device const M1_X_T* base = M1_X_PTR + (long(ne) * long(k_Ci) + long(k_g) * long(k_Cig)) * k_Pin;
#if M1_NOPAD
          k_ep[e] = base + (long(ode * M1_SD) * long(k_Hi) + long(ohe * M1_SH)) * long(k_Wi) + long(owe * M1_SW);
#else
          k_ep[e] = base; k_eid0[e] = ode * M1_SD - M1_PD; k_eih0[e] = ohe * M1_SH - M1_PH; k_eiw0[e] = owe * M1_SW - M1_PW_P;
#endif
        } else {
          k_ep[e] = nullptr;
#if !M1_NOPAD
          k_eid0[e] = k_eih0[e] = k_eiw0[e] = -1;
#endif
        }
      }
    }
#endif
#if M1_STEP
    m1_sinit(k_xr0, k_Hi, k_Wi, k_PinI, k_ci, k_kd, k_kh, k_kw, k_off);
#endif
    for (int k0 = 0; k0 < k_K; k0 += M1_BK) {
      if (k_full_w && (M1_KMULT || k0 + M1_BK <= k_K)) {
#pragma unroll
        for (int p = 0; p < M1_W_PER; ++p) if (!M1_WG || k_wr0 + p * M1_W_RS < M1_BM)
          *(threadgroup float4*)(k_sw + k_sw0 + uint(p * M1_W_RS) * M1_LDW) = M1_LDW4_AL(k_wp0 + M1_IDX_T(p) * k_ws);
        if (!M1_WG || k_wr0 < M1_BM) k_wp0 += M1_BK;
      } else {
        m1_safe_w(k_wb, k_sw, k0, k_co0, k_Cog, k_K, k_wr0, k_wc);
      }
#pragma unroll
      for (int p = 0; p < M1_X_PER; ++p) { const int rr = k_xr0 + p * M1_X_RS; if (!M1_XG || rr < M1_BK) {
        const int k = k0 + rr; float4 v = float4(0.0f);
        if (k < k_K) {
          int cv, dv, hv, wv; long ov;
#if M1_STEP
          cv = k_ci[p]; dv = k_kd[p]; hv = k_kh[p]; wv = k_kw[p]; ov = long(k_off[p]);
#else
          m1_kcoords(k, cv, dv, hv, wv); ov = long(cv) * k_Pin + (long(dv * M1_DD) * long(k_Hi) + long(hv * M1_DH)) * long(k_Wi) + long(wv * M1_DW);
#endif
          if (k_x4) v = m1_ld_x4(k_xpix4, M1_IDX_T(ov));
          else if (k_same_row) {
            const int id = k_idx0 + dv * M1_DD, ih = k_ihx0 + hv * M1_DH;
            if (uint(id) < uint(k_Di) && uint(ih) < uint(k_Hi)) {
              device const M1_X_T* rowp = k_xb + long(cv) * k_Pin + (long(id) * long(k_Hi) + long(ih)) * long(k_Wi);
              const int iwb = k_iwx0 + wv * M1_DW;
#pragma unroll
              for (int e = 0; e < 4; ++e) { const int iw = iwb + e * M1_SW; if (uint(iw) < uint(k_Wi)) v[e] = float(rowp[iw]); }
            }
          } else {
#if M1_HOIST_UNRAVEL
#pragma unroll
            for (int e = 0; e < 4; ++e) if (k_ep[e] != nullptr) {
#if M1_NOPAD
              v[e] = float(k_ep[e][ov]); (void)cv; (void)dv; (void)hv; (void)wv;
#else
              const int id = k_eid0[e] + dv * M1_DD, ih = k_eih0[e] + hv * M1_DH, iw = k_eiw0[e] + wv * M1_DW;
              if (uint(id) < uint(k_Di) && uint(ih) < uint(k_Hi) && uint(iw) < uint(k_Wi))
                v[e] = float(k_ep[e][long(cv) * k_Pin + (long(id) * long(k_Hi) + long(ih)) * long(k_Wi) + long(iw)]);
#endif
            }
#else
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const ulong me = k_mx + ulong(e);
              if (me < k_M) {
                const ulong ne = k_m32 ? ulong(uint(me) / k_P) : (me / k_P64); int ode, ohe, owe; m1_unravel(me - ne * k_P64, k_m32, k_HWo, k_HWo64, k_Wo, ode, ohe, owe);
                const int id = ode * M1_SD - M1_PD + dv * M1_DD, ih = ohe * M1_SH - M1_PH + hv * M1_DH, iw = owe * M1_SW - M1_PW_P + wv * M1_DW;
                if (uint(id) < uint(k_Di) && uint(ih) < uint(k_Hi) && uint(iw) < uint(k_Wi))
                  v[e] = float(M1_X_PTR[(long(ne) * long(k_Ci) + long(k_g) * long(k_Cig) + long(cv)) * k_Pin + (long(id) * long(k_Hi) + long(ih)) * long(k_Wi) + long(iw)]);
              }
            }
#endif
          }
        }
#if M1_STEP
        m1_sadv(p, k_Hi, k_Wi, k_PinI, k_ci, k_kd, k_kh, k_kw, k_off);
#endif
        *(threadgroup float4*)(k_sx + rr * M1_LDX + k_xc) = v; } }
      threadgroup_barrier(mem_flags::mem_threadgroup); m1_sgmm_mma2(k_acc, k_sw, k_sx, k_sgr, k_sgc, k_fr, k_fc);
      if (k0 + M1_BK < k_K) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
#endif
#if M1_HAS_TAIL
  threadgroup float k_tacc[M1_BM * M1_SG_N];
#if M1_USE_SGMM
  const uint k_qid = tenon_lane >> 2u, k_fr = (k_qid & 4u) + ((tenon_lane >> 1u) & 3u), k_fc = ((k_qid & 2u) << 1u) + ((tenon_lane & 1u) << 1u);
#endif
#pragma unroll
  for (uint i = 0u; i < M1_FM; ++i) {
    const uint cl = k_sgr + i * 8u + k_fr;
    const int co = k_co0 + int(cl);
    float racc = M1_TAIL_INIT;
    if (M1_COMULT || co < k_Cog) {
      const int cg = k_g * k_Cog + co;
      const long ocb = (long(k_ntg) * long(k_Co) + long(cg)) * long(k_P64); (void)ocb;
#if M1_HAS_BIAS
      const float bv = float(M1_B_PTR[cg]);
#endif
#pragma unroll
      for (uint j = 0u; j < M1_FN; ++j) {
        const ulong p0 = k_pt0 + ulong(k_sgc + j * 8u + k_fc);
        const float2 av = M1_ACC_REF(i, j);
        if (p0 < k_P64) {
          float ev = av.x;
#if M1_HAS_BIAS
          ev += bv;
#endif
          M1_EPI(ev, cg, ocb + long(p0)); racc = M1_TAIL_COMB(racc, ev);
        }
        if (p0 + 1ul < k_P64) {
          float ev = av.y;
#if M1_HAS_BIAS
          ev += bv;
#endif
          M1_EPI(ev, cg, ocb + long(p0 + 1ul)); racc = M1_TAIL_COMB(racc, ev);
        }
      }
    }
    racc = M1_TAIL_COMB(racc, simd_shuffle_xor(racc, 1));
    racc = M1_TAIL_COMB(racc, simd_shuffle_xor(racc, 8));
    if ((tenon_lane & 9u) == 0u) k_tacc[cl * M1_SG_N + (tenon_sgid % M1_SG_N)] = racc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint cl = tenon_tid; cl < M1_BM; cl += M1_NT) if (M1_COMULT || k_co0 + int(cl) < k_Cog) {
    float fin = k_tacc[cl * M1_SG_N];
    for (uint s = 1u; s < M1_SG_N; ++s) fin = M1_TAIL_COMB(fin, k_tacc[cl * M1_SG_N + s]);
    M1_TAIL_FIN(fin, k_P64); M1_O_PTR[(long(k_ntg) * long(k_Co) + long(k_g * k_Cog + k_co0 + int(cl))) * long(tenon_npg.x) + long(k_gx)] = M1_O_T(fin);
  }
#else
  const ulong k_en0 = k_m32 ? ulong(uint(k_m0) / k_P) : (k_m0 / k_P64), k_ep0 = k_m0 - k_en0 * k_P64;
  if ((M1_COMULT || k_co0 + M1_BM <= k_Cog) && k_m0 + ulong(M1_BN) <= k_M && k_ep0 + ulong(M1_BN) <= k_P64) {
#if M1_HAS_BIAS || M1_HAS_EPI || !M1_O_F32
#if M1_USE_SGMM
    const uint k_qid = tenon_lane >> 2u, k_fr = (k_qid & 4u) + ((tenon_lane >> 1u) & 3u);
#if M1_HAS_EPI || !M1_O_F32
    const uint k_fc = ((k_qid & 2u) << 1u) + ((tenon_lane & 1u) << 1u);
#endif
#endif
#endif
#if M1_HAS_BIAS || M1_HAS_EPI
#pragma unroll
    for (uint i = 0u; i < M1_FM; ++i) {
      const int cg = k_g * k_Cog + k_co0 + int(k_sgr + i * 8u + k_fr);
#if M1_HAS_BIAS
      const float2 bv2 = float2(float(M1_B_PTR[cg]));
#endif
#if M1_HAS_EPI
      const long rbase = (long(k_en0) * long(k_Co) + long(cg)) * long(k_P64) + long(k_ep0 + ulong(k_sgc + k_fc));
#endif
#pragma unroll
      for (uint j = 0u; j < M1_FN; ++j) {
#if M1_HAS_BIAS
        M1_ACC_REF(i, j) += bv2;
#endif
#if M1_HAS_EPI
        const float2 av = M1_ACC_REF(i, j);
        float ex = av.x, ey = av.y;
        const long e0 = rbase + long(j * 8u);
        M1_EPI(ex, cg, e0); M1_EPI(ey, cg, e0 + 1L);
        M1_ACC_REF(i, j) = float2(ex, ey);
#endif
      }
    }
#endif
#if M1_O_F32
    device float* od = M1_O_PTR + (long(k_en0) * long(k_Co) + long(k_g * k_Cog + k_co0 + int(k_sgr))) * long(k_P64) + long(k_ep0 + ulong(k_sgc));
#pragma unroll
    for (uint i = 0u; i < M1_FM; ++i)
#pragma unroll
      for (uint j = 0u; j < M1_FN; ++j) {
#if M1_USE_SGMM
        simdgroup_store(k_acc[i][j], od + long(i * 8u) * long(k_P64) + long(j * 8u), ulong(k_P64));
#else
        simdgroup_float8x8 cm;
        reinterpret_cast<thread float2&>(cm.thread_elements()) = k_acc[i][j];
        simdgroup_store(cm, od + long(i * 8u) * long(k_P64) + long(j * 8u), ulong(k_P64));
#endif
      }
#else
    device half* od = M1_O_PTR + (long(k_en0) * long(k_Co) + long(k_g * k_Cog + k_co0 + int(k_sgr + k_fr))) * long(k_P64) + long(k_ep0 + ulong(k_sgc + k_fc));
#pragma unroll
    for (uint i = 0u; i < M1_FM; ++i) {
      device half* orow = od + long(i * 8u) * long(k_P64);
#pragma unroll
      for (uint j = 0u; j < M1_FN; ++j) M1_STO2(orow + long(j * 8u), M1_ACC_REF(i, j));
    }
#endif
    return;
  }
#if M1_USE_SGMM
  const uint k_qid = tenon_lane >> 2u, k_fr = (k_qid & 4u) + ((tenon_lane >> 1u) & 3u), k_fc = ((k_qid & 2u) << 1u) + ((tenon_lane & 1u) << 1u);
#endif
  const long k_next_img = (long(k_Co) - 1L) * long(k_P64) + 1L;
#pragma unroll
  for (uint j = 0u; j < M1_FN; ++j) {
    const ulong mm = k_m0 + ulong(k_sgc + j * 8u + k_fc);
    if (mm < k_M) {
      const ulong nn = k_m32 ? ulong(uint(mm) / k_P) : (mm / k_P64), pp = mm - nn * k_P64;
      const long ob0 = long(nn) * long(k_Co) * long(k_P64) + long(pp);
      const uchar md = (mm + 1ul < k_M) ? ((pp + 1ul < k_P64) ? uchar(2) : uchar(3)) : uchar(1);
#pragma unroll
      for (uint i = 0u; i < M1_FM; ++i) {
        const int co = k_co0 + int(k_sgr + i * 8u + k_fr);
        if (M1_COMULT || co < k_Cog) {
          const int cg = k_g * k_Cog + co;
          const long idx0 = ob0 + long(cg) * long(k_P64);
#if M1_HAS_BIAS
          const float bv = float(M1_B_PTR[cg]);
#endif
          const float2 av = M1_ACC_REF(i, j);
          float e0 = av.x;
#if M1_HAS_BIAS
          e0 += bv;
#endif
          M1_EPI(e0, cg, idx0);
          if (md == uchar(2)) {
            float e1 = av.y;
#if M1_HAS_BIAS
            e1 += bv;
#endif
            M1_EPI(e1, cg, idx0 + 1L);
            M1_STO2(M1_O_PTR + idx0, float2(e0, e1));
          } else {
            M1_O_PTR[idx0] = M1_O_T(e0);
            if (md == uchar(3)) {
              const long idx1 = idx0 + k_next_img;
              float e1 = av.y;
#if M1_HAS_BIAS
              e1 += bv;
#endif
              M1_EPI(e1, cg, idx1);
              M1_O_PTR[idx1] = M1_O_T(e1);
            }
          }
        }
      }
    }
  }
#endif
}
)MSL");
  if (telem) {
    telem->translator = "MslKAlgebraConvTranslator";
    telem->op_family = "conv" + std::to_string(pc.nd) + "d";
    std::string br;
    if (pointwise) br = "conv_std_pointwise";
    else if (useK1pF2) br = "conv_std_k1p_dbw_f2";
    else if (useK1pDbW) br = "conv_std_k1p_dbw";
    else if (useK1P) br = "conv_std_k1p_sgmm";
    else if (pipeFast) br = hoistUnravel ? "conv_std_pipe_fast_hoist" : "conv_std_pipe_fast";
    else if (pipeKs) br = "conv_std_pipe_ks";
    else br = "conv_std_generic";
    telem->backend_path = br;
    telem->decision_branch = br;
    telem->reason = "nd=" + std::to_string(pc.nd) + ",kh=" + std::to_string(pc.dims[1].k) +
                    ",kw=" + std::to_string(pc.dims[2].k) + ",s=" + std::to_string(pc.dims[2].s) +
                    ",bm=" + std::to_string(t.bm) + ",bn=" + std::to_string(t.bn) + ",bk=" + std::to_string(t.bk);
    JsonObj fj;
    fj.u64("nd", pc.nd).i64("groups", pc.groups)
      .i64("kh", pc.dims[1].k).i64("kw", pc.dims[2].k).i64("sh", pc.dims[1].s).i64("sw", pc.dims[2].s)
      .u64("bm", t.bm).u64("bn", t.bn).u64("bk", t.bk).u64("num_sg", t.nSg).u64("smem_bytes", t.smem * 4u)
      .boolean("pointwise", pointwise).boolean("use_w4", useW4).boolean("use_k1p", useK1P)
      .boolean("use_k1p_dbw", useK1pDbW).boolean("use_k1p_f2", useK1pF2)
      .boolean("pipe_fast", pipeFast).boolean("pipe_ks", pipeKs).boolean("hoist_unravel", hoistUnravel)
      .boolean("use_sgmm_acc", useSgmmAcc)
      .boolean("k_mult_bk", kMultBk).boolean("co_mult_bm", coMultBm)
      .boolean("has_epi", !epi.empty()).boolean("has_tail", tail.has_value());
    telem->features_json = fj.finish();
  }
  return finishResult(fn, b, t.nt, 1u, 4u, opts, std::move(slots), result);
}

// ============================================================================
// Template 3: Transposed Conv 1D/2D/3D (W_BLK8 + HALO + FUSE_SW + Fallback)
// ============================================================================

struct ActiveWPhase { int32_t aw = 0; std::vector<std::pair<int32_t, int32_t>> taps; };

static bool emitConvTranspose(func::FuncOp fn, ImplicitGemmConvOp conv, std::vector<ParamSlot> &slots,
                              const std::vector<EpilogueStep> &epi, const std::optional<SpatialTailSpec> &tail,
                              const CompileOptions &opts, CompiledMSL &result, BackendTelemetry *telem) {
  ParsedConv pc; std::string err;
  if (!parseConvCommon(fn, conv, slots, pc, err)) return failResult(result, err);
  ScalarDType xDt = slots[pc.pIdx[0]].dtype, wDt = slots[pc.pIdx[1]].dtype, oDt = slots[pc.pIdx[2]].dtype;

  uint32_t bm = resolvePosConstexpr(fn, {"BLOCK_M", "BM"}, 64u), bn = resolvePosConstexpr(fn, {"BLOCK_N", "BN"}, 64u);
  uint32_t bk = resolvePosConstexpr(fn, {"BLOCK_K", "BK"}, 16u), nSg = resolvePosConstexpr(fn, {"NUM_SG", "NUM_SIMDGROUPS"}, 4u), nt = nSg * 32u;
  if (!bm || !bn || !bk || (bm % 8u) || (bn % 8u) || (bk % 8u) || !nSg || nSg > 8u || bn > nt || (nt % bn) || nt > kMaxTgThreads)
    return failResult(result, "conv-transpose tile must be multiples of 8 with BN dividing TG size");

  int64_t sgM64 = 1, sgN64 = 1, fm64 = 1, fn64 = 1;
  if (!mlir::tenon::factorSgGrid(bm, bn, nSg, 256, sgM64, sgN64, fm64, fn64, /*maxFragsCap=*/32))
    return failResult(result, "conv-transpose cannot factor NUM_SG across BM/BN");
  uint32_t sgM = static_cast<uint32_t>(sgM64), sgN = static_cast<uint32_t>(sgN64);
  uint32_t wm = bm / sgM, wn = bn / sgN, fm = static_cast<uint32_t>(fm64), fnT = static_cast<uint32_t>(fn64);

  bool ciExact = false, coExact = false;
  if (pc.cinC && pc.coutC) {
    if (*pc.cinC % pc.groups || *pc.coutC % pc.groups) return failResult(result, "conv-transpose channels not divisible by groups");
    ciExact = !((*pc.cinC / pc.groups) % bk); coExact = !((*pc.coutC / pc.groups) % bm);
  }
  bool wBlk8 = lookupConstexprInt(fn, "W_BLK8").value_or(0) > 0;
  if (wBlk8 && (wDt != ScalarDType::F32 || !coExact)) return failResult(result, "conv-transpose W_BLK8=1 requires f32 weights and Co/G % BM == 0");

  bool halo = false, fuseSw = false; uint32_t hplane = 1u, hplaneLd = 1u, smem = 0u, fuseEpiRows = 8u; int32_t fuseShMinW = 0;
  std::vector<ActiveWPhase> activeW;
  std::vector<std::pair<int32_t, std::vector<std::pair<uint32_t, int32_t>>>> bwGroups;

  if (lookupConstexprInt(fn, "HALO").value_or(0) > 0) {
    if (!wBlk8) return failResult(result, "conv-transpose HALO=1 requires W_BLK8=1");
    const char *tn[3] = {"TILE_D", "TILE_H", "TILE_W"}; uint32_t cols = 1u;
    for (uint32_t i = 0; i < 3u; ++i) {
      pc.dims[i].tile = (i >= 3u - pc.nd) ? resolvePosConstexpr(fn, {tn[i]}, i == 2u ? bn : 1u) : 1u;
      pc.dims[i].ext = pc.dims[i].tile + static_cast<uint32_t>((pc.dims[i].nmax - 1) * pc.dims[i].delta); cols *= pc.dims[i].tile;
    }
    if (cols != bn || (pc.dims[2].tile % 8u)) return failResult(result, "conv-transpose HALO requires TD*TH*TW == BN and TW % 8 == 0");
    halo = true;
    auto recomputeHp = [&]() { hplane = pc.dims[0].ext * pc.dims[1].ext * pc.dims[2].ext; hplaneLd = hplane + (!(hplane % 16u) ? 4u : 0u); };
    recomputeHp(); smem = std::max(bk * hplaneLd, wm * wn);

    if (lookupConstexprInt(fn, "FUSE_SW").value_or(0) > 0) {
      if (pc.dims[2].s <= 1 || oDt != ScalarDType::F32) return failResult(result, "conv-transpose FUSE_SW=1 requires s_w > 1 and f32 output");
      bool haveSh = false; int32_t shMin = 0, shMax = 0;
      for (int32_t aw = 0; aw < pc.dims[2].s; ++aw) {
        ActiveWPhase ph; ph.aw = aw;
        for (int32_t rw = 0; rw < pc.dims[2].k; ++rw) {
          int32_t num = aw + pc.dims[2].p - rw * pc.dims[2].d;
          if (!(num % pc.dims[2].s)) {
            int32_t sh = num / pc.dims[2].s; ph.taps.emplace_back(rw, sh);
            shMin = haveSh ? std::min(shMin, sh) : sh; shMax = haveSh ? std::max(shMax, sh) : sh; haveSh = true;
          }
        }
        if (!ph.taps.empty()) activeW.push_back(std::move(ph));
      }
      uint32_t nAct = static_cast<uint32_t>(activeW.size());
      if (!nAct || nAct * fm * fnT > 24u) return failResult(result, "conv-transpose FUSE_SW=1 exceeds active W-phase accumulator limit");
      fuseSw = true; fuseShMinW = shMin; pc.dims[2].ext = pc.dims[2].tile + static_cast<uint32_t>(shMax - shMin); recomputeHp();
      for (uint32_t c = wm; c >= 8u; c -= 8u) if (!(wm % c) && c * nAct * bn <= 2048u) { fuseEpiRows = c; break; }
      smem = std::max(bk * hplaneLd, fuseEpiRows * nAct * bn);
      for (uint32_t ai = 0; ai < nAct; ++ai)
        for (const auto &[rw, sh] : activeW[ai].taps) {
          int32_t bwo = sh - fuseShMinW;
          auto it = std::find_if(bwGroups.begin(), bwGroups.end(), [bwo](const auto &g) { return g.first == bwo; });
          if (it == bwGroups.end()) bwGroups.push_back({bwo, {{ai, rw}}}); else it->second.emplace_back(ai, rw);
        }
    }
  } else {
    smem = std::max(wBlk8 ? (bk * (bn + 4u)) : (bk * (bm + 4u) + bk * (bn + 4u)), wm * wn);
  }
  if ((smem + ((tail && !fuseSw) ? bm : 0u)) * 4u > kMaxSramBytes) return failResult(result, "conv-transpose tile exceeds 32 KB SRAM");

  MslBuilder b; b.requireSimdgroupMatrix(); emitCommonPtrDefs(b, pc, slots);
  defsI(b, {{"M1_BM", bm}, {"M1_BN", bn}, {"M1_BK", bk}, {"M1_NT", nt}, {"M1_NUM_SG", nSg}, {"M1_SG_M", sgM}, {"M1_SG_N", sgN},
            {"M1_WM", wm}, {"M1_WN", wn}, {"M1_FM", fm}, {"M1_FN", fnT}, {"M1_ALD", bm + 4u}, {"M1_BLD", bn + 4u}, {"M1_SMEM", smem}, {"M1_G", pc.groups},
            {"M1_KD", pc.dims[0].k}, {"M1_KH", pc.dims[1].k}, {"M1_KW", pc.dims[2].k}, {"M1_SD", pc.dims[0].s}, {"M1_SH", pc.dims[1].s}, {"M1_SW", pc.dims[2].s},
            {"M1_PD", pc.dims[0].p}, {"M1_PH", pc.dims[1].p}, {"M1_PW_P", pc.dims[2].p}, {"M1_DD", pc.dims[0].d}, {"M1_DH", pc.dims[1].d}, {"M1_DW", pc.dims[2].d},
            {"M1_STD", pc.dims[0].step}, {"M1_STH", pc.dims[1].step}, {"M1_STW", pc.dims[2].step}, {"M1_DELD", pc.dims[0].delta}, {"M1_DELH", pc.dims[1].delta}, {"M1_DELW", pc.dims[2].delta},
            {"M1_TD", pc.dims[0].tile}, {"M1_TH", pc.dims[1].tile}, {"M1_TW", pc.dims[2].tile}, {"M1_XD", pc.dims[0].ext}, {"M1_XH", pc.dims[1].ext}, {"M1_XW", pc.dims[2].ext},
            {"M1_XP", hplane}, {"M1_XPL", hplaneLd}, {"M1_W_BLK8", wBlk8 ? 1 : 0}, {"M1_HALO", halo ? 1 : 0}, {"M1_FUSE_SW", fuseSw ? 1 : 0},
            {"M1_CIEX", ciExact ? 1 : 0}, {"M1_COEX", coExact ? 1 : 0}, {"M1_NACT", fuseSw ? static_cast<int64_t>(activeW.size()) : 1}, {"M1_SHMIN", fuseShMinW},
            {"M1_EROWS", fuseEpiRows}, {"M1_EF", fuseEpiRows / 8u},
            {"M1_DSTORE", (halo && !fuseSw && !pc.hasBias && epi.empty() && !tail && oDt == ScalarDType::F32 && pc.dims[2].s == 1) ? 1 : 0}});
  defsS(b, {{"M1_X_T", scalarDTypeToMsl(xDt)}, {"M1_W_T", scalarDTypeToMsl(wDt)}, {"M1_O_T", scalarDTypeToMsl(oDt)}});
  emitEpilogueMacro(b, epi, slots); emitSpatialTailMacros(b, tail, "k_NPH == 1 && tenon_npg.x == 1u");

  if (halo) {
    b.raw(R"MSL(
static inline void m1_ct_fbo(uint sg_col, thread uint (&fbo)[M1_FN]) {
#pragma unroll
  for (uint j = 0u; j < M1_FN; ++j) { const uint c = sg_col + j * 8u; fbo[j] = ((c / uint(M1_TW * M1_TH)) * M1_XH + (c / M1_TW) % M1_TH) * M1_XW + c % M1_TW; }
}
static inline void m1_ct_load_halo(device const M1_X_T* xc, threadgroup float* smem, uint tid, long c0, long Cig,
                                   long i0D, long i0H, long i0W, long Din, long Hin, long Win, long in_plane, bool fast) {
  if (fast) {
    device const M1_X_T* xb = xc + (i0D * Hin + i0H) * Win + i0W;
    for (int idx = int(tid); idx < M1_BK * M1_XP; idx += M1_NT) {
      const int ci = idx / M1_XP, rem = idx - ci * M1_XP, rdl = rem / (M1_XH * M1_XW), r2 = rem - rdl * (M1_XH * M1_XW), rhl = r2 / M1_XW, rwl = r2 - rhl * M1_XW;
      smem[ci * M1_XPL + rem] = float(xb[long(ci) * in_plane + (long(rdl) * Hin + long(rhl)) * Win + long(rwl)]);
    }
  } else {
    for (int idx = int(tid); idx < M1_BK * M1_XP; idx += M1_NT) {
      const int ci = idx / M1_XP, rem = idx - ci * M1_XP, rdl = rem / (M1_XH * M1_XW), r2 = rem - rdl * (M1_XH * M1_XW), rhl = r2 / M1_XW, rwl = r2 - rhl * M1_XW;
      const long hd = i0D + rdl, hh = i0H + rhl, hw = i0W + rwl;
      smem[ci * M1_XPL + rem] = ((M1_CIEX || c0 + ci < Cig) && hd >= 0L && hd < Din && hh >= 0L && hh < Hin && hw >= 0L && hw < Win)
                                    ? float(xc[long(ci) * in_plane + (hd * Hin + hh) * Win + hw]) : 0.0f;
    }
  }
}
)MSL");
  }
  auto emitBlk8Mma = [&](const std::string &accPrefix, const std::string &wbExpr, const std::string &ind) {
    b.line(ind + "{ device const float* wb = " + wbExpr + "; simdgroup_float8x8 fa[" + std::to_string(fm) + "];");
    b.line(ind + "  simdgroup_load(fa[0], wb, 8u);");
    for (uint32_t i = 0u; i < fm; ++i) {
      if (i + 1u < fm) b.line(ind + "  simdgroup_load(fa[" + std::to_string(i + 1u) + "], wb + " + std::to_string((i + 1u) * 64u) + "u, 8u);");
      for (uint32_t j = 0u; j < fnT; ++j)
        b.line(ind + "  simdgroup_multiply_accumulate(" + accPrefix + "[" + std::to_string(i) + "][" + std::to_string(j) + "], fa[" + std::to_string(i) + "], fb[" + std::to_string(j) + "], " + accPrefix + "[" + std::to_string(i) + "][" + std::to_string(j) + "]);");
    }
    b.line(ind + "}");
  };
  std::string awMapExpr;
  if (fuseSw) {
    for (size_t ai = 0; ai < activeW.size(); ++ai)
      awMapExpr += "(aw == " + std::to_string(activeW[ai].aw) + "u) ? " + std::to_string(ai) + " : ";
    awMapExpr += "-1";
  }

  BuiltinUsage bu; bu.gid = bu.tid = bu.sgid = true; if (tail) { bu.npg = true; bu.lane = true; }
  emitKernelSignature(b, fn.getName().str(), slots, bu, 0u);

  b.raw(R"MSL(
  constexpr int k_KT = M1_KD * M1_KH * M1_KW, k_NPH = M1_FUSE_SW ? (M1_SD * M1_SH) : (M1_SD * M1_SH * M1_SW);
  const long k_N = M1_N_E, k_Ci = M1_CIN_E, k_Co = M1_COUT_E, k_Cig = k_Ci / M1_G, k_Cog = k_Co / M1_G;
  const long k_Di = M1_DIN_E, k_Hi = M1_HIN_E, k_Wi = M1_WIN_E, k_Do = M1_DOUT_E, k_Ho = M1_HOUT_E, k_Wo = M1_WOUT_E;
  const long k_z = long(tenon_gid.z); const int k_ph = int(k_z % k_NPH);
  const long k_ng = k_z / k_NPH, k_n = k_ng / M1_G, k_g = k_ng - k_n * M1_G; if (k_n >= k_N) return;
#if M1_FUSE_SW
  const int k_aH = k_ph % M1_SH, k_aD = k_ph / M1_SH;
#else
  const int k_aW = k_ph % M1_SW, k_aH = (k_ph / M1_SW) % M1_SH, k_aD = k_ph / (M1_SW * M1_SH);
#endif
  const long k_QDm = (k_Do + M1_SD - 1) / M1_SD, k_QHm = (k_Ho + M1_SH - 1) / M1_SH, k_QWm = (k_Wo + M1_SW - 1) / M1_SW;
  const long k_QD = (k_Do - k_aD + M1_SD - 1) / M1_SD, k_QH = (k_Ho - k_aH + M1_SH - 1) / M1_SH, k_m0 = long(tenon_gid.y) * M1_BM;
#if !M1_FUSE_SW
  const long k_QW = (k_Wo - k_aW + M1_SW - 1) / M1_SW;
#endif
#if M1_HALO
  const long k_TQW = (k_QWm + M1_TW - 1) / M1_TW, k_TQH = (k_QHm + M1_TH - 1) / M1_TH, k_tq = long(tenon_gid.x);
  const long k_qw0 = (k_tq % k_TQW) * M1_TW, k_tq2 = k_tq / k_TQW, k_qh0 = (k_tq2 % k_TQH) * M1_TH, k_qd0 = (k_tq2 / k_TQH) * M1_TD;
  if (k_m0 >= k_Cog || k_qd0 >= k_QDm) return;
#else
  const long k_q0 = long(tenon_gid.x) * M1_BN; if (k_m0 >= k_Cog || k_q0 >= k_QDm * k_QHm * k_QWm) return;
  const int k_col = int(tenon_tid % uint(M1_BN)), k_row = int(tenon_tid / uint(M1_BN));
  const long k_q = k_q0 + k_col, k_qw = k_q % k_QWm, k_qt = k_q / k_QWm, k_qh = k_qt % k_QHm, k_qd = k_qt / k_QHm;
  const bool k_col_ok = (k_qd < k_QD && k_qh < k_QH && k_qw < k_QW);
#endif
  const long k_inP = k_Di * k_Hi * k_Wi, k_outP = k_Do * k_Ho * k_Wo;
  device const M1_X_T* k_xg = M1_X_PTR + (k_n * k_Ci + k_g * k_Cig) * k_inP;
  const long k_CigW = M1_W_BLK8 ? (((k_Cig + M1_BK - 1) / M1_BK) * M1_BK) : k_Cig;
  device const M1_W_T* k_wg = M1_W_PTR + k_g * k_CigW * k_Cog * k_KT;
  int k_r0D = 0; while (k_r0D < M1_SD && (k_aD + M1_PD - k_r0D * M1_DD) % M1_SD != 0) ++k_r0D;
  const int k_nD = (k_r0D < M1_SD && k_r0D < M1_KD) ? ((M1_KD - 1 - k_r0D) / M1_STD + 1) : 0;
  int k_r0H = 0; while (k_r0H < M1_SH && (k_aH + M1_PH - k_r0H * M1_DH) % M1_SH != 0) ++k_r0H;
  const int k_nH = (k_r0H < M1_SH && k_r0H < M1_KH) ? ((M1_KH - 1 - k_r0H) / M1_STH + 1) : 0;
  alignas(16) threadgroup float k_sm[M1_SMEM]; const uint k_sgr = (tenon_sgid / M1_SG_N) * M1_WM, k_sgc = (tenon_sgid % M1_SG_N) * M1_WN;
)MSL");

  if (fuseSw) {
    const bool unrollDh = int64_t(pc.dims[0].nmax) * pc.dims[1].nmax <= 6;
    b.raw(R"MSL(
  const bool k_zt = (k_nD == 0 || k_nH == 0);
  simdgroup_float8x8 k_acc[M1_NACT][M1_FM][M1_FN];
#pragma unroll
  for (uint a = 0u; a < M1_NACT; ++a)
#pragma unroll
    for (uint i = 0u; i < M1_FM; ++i)
#pragma unroll
      for (uint j = 0u; j < M1_FN; ++j) k_acc[a][i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  if (!k_zt) {
    const long i0D = k_qd0 + (k_aD + M1_PD - k_r0D * M1_DD) / M1_SD - long(k_nD - 1) * M1_DELD;
    const long i0H = k_qh0 + (k_aH + M1_PH - k_r0H * M1_DH) / M1_SH - long(k_nH - 1) * M1_DELH, i0W = k_qw0 + long(M1_SHMIN);
    uint fbo[M1_FN]; m1_ct_fbo(k_sgc, fbo); const ulong cog_blk = ulong(k_Cog >> 3), row_blk = ulong((k_m0 + long(k_sgr)) >> 3);
    const bool xin = (i0D >= 0L && i0D + M1_XD <= k_Di && i0H >= 0L && i0H + M1_XH <= k_Hi && i0W >= 0L && i0W + M1_XW <= k_Wi);
    for (long c0 = 0; c0 < k_Cig; c0 += M1_BK) {
      m1_ct_load_halo(k_xg + c0 * k_inP, k_sm, tenon_tid, c0, k_Cig, i0D, i0H, i0W, k_Di, k_Hi, k_Wi, k_inP, xin && (M1_CIEX || c0 + M1_BK <= k_Cig));
      threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
      for (uint ks = 0u; ks < M1_BK; ks += 8u) {
        const ulong kb = ulong((c0 + long(ks)) >> 3);
)MSL");
    if (unrollDh) b.line("#pragma unroll");
    b.line("        for (int jD = 0; jD < k_nD; ++jD) { const int rD = k_r0D + jD * M1_STD, bD = (k_nD - 1 - jD) * M1_DELD;");
    if (unrollDh) b.line("#pragma unroll");
    b.line("          for (int jH = 0; jH < k_nH; ++jH) { const int rH = k_r0H + jH * M1_STH, bH = (k_nH - 1 - jH) * M1_DELH;");
    b.line("            const uint bhoff = ks * M1_XPL + uint((bD * M1_XH + bH) * M1_XW); const int tap_dh = (rD * M1_KH + rH) * M1_KW;");
    for (const auto &[bwo, pairs] : bwGroups) {
      b.line("            { threadgroup const float* bt = k_sm + bhoff + " + std::to_string(bwo) + "u; simdgroup_float8x8 fb[" + std::to_string(fnT) + "];");
      for (uint32_t j = 0u; j < fnT; ++j)
        b.line("              simdgroup_load(fb[" + std::to_string(j) + "], bt + fbo[" + std::to_string(j) + "], ulong(M1_XPL));");
      for (const auto &[ai, rw] : pairs)
        emitBlk8Mma("k_acc[" + std::to_string(ai) + "]",
                    "k_wg + ((kb * ulong(k_KT) + ulong(tap_dh + " + std::to_string(rw) + ")) * cog_blk + row_blk) * 64ul",
                    "              ");
      b.line("            }");
    }
    b.raw(R"MSL(
          } } }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  const uint k_sgmi = tenon_sgid / M1_SG_N;
)MSL");
    const uint32_t epiF = fuseEpiRows / 8u, totalStrips = sgM * (fm / epiF);
    uint32_t stripIdx = 0u;
    for (uint32_t sr = 0u; sr < sgM; ++sr) {
      for (uint32_t i0 = 0u; i0 < fm; i0 += epiF) {
        ++stripIdx;
        b.line("  { if (!k_zt && k_sgmi == " + std::to_string(sr) + "u) {");
        for (size_t ai = 0; ai < activeW.size(); ++ai)
          for (uint32_t fi = 0u; fi < epiF; ++fi)
            for (uint32_t j = 0u; j < fnT; ++j)
              b.line("      simdgroup_store(k_acc[" + std::to_string(ai) + "][" + std::to_string(i0 + fi) + "][" + std::to_string(j) +
                     "], k_sm + " + std::to_string((static_cast<uint32_t>(ai) * fuseEpiRows + fi * 8u)) + "u * M1_BN + k_sgc + " +
                     std::to_string(j * 8u) + "u, M1_BN);");
        b.line("    }");
        b.line("    threadgroup_barrier(mem_flags::mem_threadgroup);");
        b.line("    const long cob = k_m0 + " + std::to_string(sr * wm + i0 * 8u) + "L;");
        if (tail) {
          b.line("    const long pstr = long(k_NPH) * long(tenon_npg.x), pcol = long(k_ph) * long(tenon_npg.x) + long(tenon_gid.x);");
          b.line("    constexpr uint TCOLS = uint(M1_TD * M1_TH * M1_TW * M1_SW);");
          b.line("    for (uint lr = tenon_sgid; lr < M1_EROWS; lr += M1_NUM_SG) {");
          b.line("      const long co = cob + long(lr); if (!M1_COEX && co >= k_Cog) continue;");
          b.line("      const long ch = k_g * k_Cog + co; float ra = M1_TAIL_INIT;");
          b.line("      for (uint c = tenon_lane; c < TCOLS; c += 32u) {");
          b.line("        const uint owl = c % uint(M1_TW * M1_SW), r1 = c / uint(M1_TW * M1_SW), th = r1 % M1_TH, td = r1 / M1_TH;");
          b.line("        const long od = k_aD + long(M1_SD) * (k_qd0 + long(td)), oh = k_aH + long(M1_SH) * (k_qh0 + long(th)), ow = k_qw0 * long(M1_SW) + long(owl);");
          b.line("        if (od < k_Do && oh < k_Ho && ow < k_Wo) {");
          b.line("          const uint bc = (td * M1_TH + th) * M1_TW, tw = owl / M1_SW, aw = owl - tw * M1_SW; const int ai = " + awMapExpr + ";");
          b.line("          float v = (!k_zt && ai >= 0) ? k_sm[(uint(ai) * M1_EROWS + lr) * M1_BN + bc + tw] : 0.0f;");
          if (pc.hasBias) b.line("          v += float(M1_B_PTR[ch]);");
          b.line("          M1_EPI(v, ch, (k_n * k_Co + ch) * k_outP + (od * k_Ho + oh) * k_Wo + ow); ra = M1_TAIL_COMB(ra, v);");
          b.line("        }");
          b.line("      }");
          b.line("      ra = M1_TAIL_SIMD(ra);");
          b.line("      if (tenon_lane == 0u) { M1_TAIL_FIN(ra, k_outP); M1_O_PTR[(k_n * k_Co + ch) * pstr + pcol] = M1_O_T(ra); }");
          b.line("    }");
        } else {
          b.line("    constexpr uint RV4 = uint(M1_TW * M1_SW) / 4u, EV4 = M1_EROWS * uint(M1_TD * M1_TH) * RV4;");
          b.line("    for (uint vi = tenon_tid; vi < EV4; vi += M1_NT) {");
          b.line("      const uint c4 = vi % RV4, r1 = vi / RV4, th = r1 % M1_TH, r2 = r1 / M1_TH, td = r2 % M1_TD, lr = r2 / M1_TD;");
          b.line("      const long co = cob + long(lr), od = k_aD + long(M1_SD) * (k_qd0 + long(td)), oh = k_aH + long(M1_SH) * (k_qh0 + long(th));");
          b.line("      const uint owl = c4 * 4u; const long ow = k_qw0 * long(M1_SW) + long(owl);");
          b.line("      if (od < k_Do && oh < k_Ho && ow < k_Wo) {");
          b.line("        const long ch = k_g * k_Cog + co, ob = (k_n * k_Co + ch) * k_outP + (od * k_Ho + oh) * k_Wo + ow;");
          b.line("        const uint bc = (td * M1_TH + th) * M1_TW; uint tw = owl / M1_SW, aw = owl - tw * M1_SW; float4 ov = float4(0.0f);");
          b.line("        if (!k_zt) {");
          b.line("#pragma unroll");
          b.line("          for (int e = 0; e < 4; ++e) { const int ai = " + awMapExpr + "; ov[e] = (ai >= 0) ? k_sm[(uint(ai) * M1_EROWS + lr) * M1_BN + bc + tw] : 0.0f; if (++aw == M1_SW) { aw = 0u; ++tw; } }");
          b.line("        }");
          if (pc.hasBias) b.line("        ov += float4(float(M1_B_PTR[ch]));");
          if (!epi.empty()) {
            b.line("#pragma unroll");
            b.line("        for (int e = 0; e < 4; ++e) if (ow + e < k_Wo) { float ev = ov[e]; M1_EPI(ev, ch, ob + long(e)); ov[e] = ev; }");
          }
          b.line("        if (ow >= 0L && ow + 3L < k_Wo) *(device packed_float4*)(M1_O_PTR + ob) = packed_float4(ov);");
          b.line("        else for (int e = 0; e < 4; ++e) if (ow + e < k_Wo) M1_O_PTR[ob + e] = ov[e];");
          b.line("      }");
          b.line("    }");
        }
        if (stripIdx < totalStrips) b.line("    threadgroup_barrier(mem_flags::mem_threadgroup);");
        b.line("  }");
      }
    }
    b.line("}");
    if (telem) {
      telem->translator = "MslKAlgebraConvTranslator";
      telem->op_family = "conv_transpose" + std::to_string(pc.nd) + "d";
      std::string br = fuseSw ? "conv_transpose_halo_fuse_sw" : "conv_transpose_halo";
      telem->backend_path = br; telem->decision_branch = br;
      telem->reason = "halo=1,fuse_sw=" + std::to_string(fuseSw ? 1 : 0);
      JsonObj fj;
      fj.u64("nd", pc.nd).u64("bm", bm).u64("bn", bn).u64("bk", bk).u64("num_sg", nSg)
        .boolean("w_blk8", wBlk8).boolean("halo", halo).boolean("fuse_sw", fuseSw)
        .u64("smem_bytes", smem * 4u);
      telem->features_json = fj.finish();
    }
    return finishResult(fn, b, nt, 1u, 1u, opts, std::move(slots), result);
  }

  b.raw(R"MSL(
  int k_r0W = 0; while (k_r0W < M1_SW && (k_aW + M1_PW_P - k_r0W * M1_DW) % M1_SW != 0) ++k_r0W;
  const int k_nW = (k_r0W < M1_SW && k_r0W < M1_KW) ? ((M1_KW - 1 - k_r0W) / M1_STW + 1) : 0;
  simdgroup_float8x8 k_acc[M1_FM][M1_FN];
#pragma unroll
  for (uint i = 0u; i < M1_FM; ++i)
#pragma unroll
    for (uint j = 0u; j < M1_FN; ++j) k_acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
)MSL");
  if (halo) {
    const bool unrollTaps = int64_t(pc.dims[0].nmax) * pc.dims[1].nmax * pc.dims[2].nmax <= 15;
    b.raw(R"MSL(
  if (k_nD > 0 && k_nH > 0 && k_nW > 0) {
    const long i0D = k_qd0 + (k_aD + M1_PD - k_r0D * M1_DD) / M1_SD - long(k_nD - 1) * M1_DELD;
    const long i0H = k_qh0 + (k_aH + M1_PH - k_r0H * M1_DH) / M1_SH - long(k_nH - 1) * M1_DELH;
    const long i0W = k_qw0 + (k_aW + M1_PW_P - k_r0W * M1_DW) / M1_SW - long(k_nW - 1) * M1_DELW;
    uint fbo[M1_FN]; m1_ct_fbo(k_sgc, fbo); const ulong cog_blk = ulong(k_Cog >> 3), row_blk = ulong((k_m0 + long(k_sgr)) >> 3);
    const bool xin = (i0D >= 0L && i0D + M1_XD <= k_Di && i0H >= 0L && i0H + M1_XH <= k_Hi && i0W >= 0L && i0W + M1_XW <= k_Wi);
    for (long c0 = 0; c0 < k_Cig; c0 += M1_BK) {
      m1_ct_load_halo(k_xg + c0 * k_inP, k_sm, tenon_tid, c0, k_Cig, i0D, i0H, i0W, k_Di, k_Hi, k_Wi, k_inP, xin && (M1_CIEX || c0 + M1_BK <= k_Cig));
      threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
      for (uint ks = 0u; ks < M1_BK; ks += 8u) {
        const ulong kb = ulong((c0 + long(ks)) >> 3);
)MSL");
    if (unrollTaps) b.line("#pragma unroll");
    b.line("        for (int jD = 0; jD < k_nD; ++jD) { const int rD = k_r0D + jD * M1_STD, bD = (k_nD - 1 - jD) * M1_DELD;");
    if (unrollTaps) b.line("#pragma unroll");
    b.line("          for (int jH = 0; jH < k_nH; ++jH) { const int rH = k_r0H + jH * M1_STH, bH = (k_nH - 1 - jH) * M1_DELH;");
    if (unrollTaps) b.line("#pragma unroll");
    b.line("            for (int jW = 0; jW < k_nW; ++jW) {");
    b.line("              const int rW = k_r0W + jW * M1_STW, bW = (k_nW - 1 - jW) * M1_DELW;");
    b.line("              threadgroup const float* bt = k_sm + ks * M1_XPL + uint((bD * M1_XH + bH) * M1_XW + bW);");
    b.line("              simdgroup_float8x8 fb[" + std::to_string(fnT) + "];");
    for (uint32_t j = 0u; j < fnT; ++j)
      b.line("              simdgroup_load(fb[" + std::to_string(j) + "], bt + fbo[" + std::to_string(j) + "], ulong(M1_XPL));");
    emitBlk8Mma("k_acc", "k_wg + ((kb * ulong(k_KT) + ulong((rD * M1_KH + rH) * M1_KW + rW)) * cog_blk + row_blk) * 64ul", "              ");
    b.raw(R"MSL(
            } } }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
)MSL");
  } else {
    b.raw(R"MSL(
  constexpr int ROWS = M1_NT / M1_BN;
#if M1_W_BLK8
  threadgroup float* Bs = k_sm; const ulong cog_blk = ulong(k_Cog >> 3), row_blk = ulong((k_m0 + long(k_sgr)) >> 3);
#else
  threadgroup float* As = k_sm; threadgroup float* Bs = k_sm + uint(M1_BK) * uint(M1_ALD);
#endif
  for (int jD = 0; jD < k_nD; ++jD) { const int rD = k_r0D + jD * M1_STD; const long id = k_qd + (k_aD + M1_PD - rD * M1_DD) / M1_SD;
    for (int jH = 0; jH < k_nH; ++jH) { const int rH = k_r0H + jH * M1_STH; const long ih = k_qh + (k_aH + M1_PH - rH * M1_DH) / M1_SH;
      for (int jW = 0; jW < k_nW; ++jW) {
        const int rW = k_r0W + jW * M1_STW; const long iw = k_qw + (k_aW + M1_PW_P - rW * M1_DW) / M1_SW;
        const bool ok = k_col_ok && id >= 0L && id < k_Di && ih >= 0L && ih < k_Hi && iw >= 0L && iw < k_Wi;
        const long ioff = ok ? ((id * k_Hi + ih) * k_Wi + iw) : 0L, tap = long((rD * M1_KH + rH) * M1_KW + rW);
        for (long c0 = 0; c0 < k_Cig; c0 += M1_BK) {
#if !M1_W_BLK8
          for (int i = int(tenon_tid); i < M1_BM * M1_BK; i += M1_NT) {
            const int ak = i / M1_BM, am = i - ak * M1_BM; const long ci = c0 + ak, co = k_m0 + am;
            As[uint(ak) * M1_ALD + uint(am)] = (ci < k_Cig && co < k_Cog) ? float(k_wg[(ci * k_Cog + co) * k_KT + tap]) : 0.0f;
          }
#endif
          for (int r = k_row; r < M1_BK; r += ROWS) Bs[uint(r) * M1_BLD + uint(k_col)] = (ok && (M1_CIEX || c0 + r < k_Cig)) ? float(k_xg[(c0 + r) * k_inP + ioff]) : 0.0f;
          threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
          for (uint ks = 0u; ks < M1_BK; ks += 8u) {
)MSL");
    b.line("            simdgroup_float8x8 fb[" + std::to_string(fnT) + "];");
    for (uint32_t j = 0u; j < fnT; ++j)
      b.line("            simdgroup_load(fb[" + std::to_string(j) + "], Bs + ks * M1_BLD + k_sgc + " + std::to_string(j * 8u) + "u, M1_BLD);");
    if (wBlk8) {
      emitBlk8Mma("k_acc", "k_wg + ((ulong((c0 + long(ks)) >> 3) * ulong(k_KT) + ulong(tap)) * cog_blk + row_blk) * 64ul", "            ");
    } else {
      b.line("            simdgroup_float8x8 fa[" + std::to_string(fm) + "]; simdgroup_load(fa[0], As + ks * M1_ALD + k_sgr, M1_ALD, ulong2(0, 0), true);");
      for (uint32_t i = 0u; i < fm; ++i) {
        if (i + 1u < fm)
          b.line("            simdgroup_load(fa[" + std::to_string(i + 1u) + "], As + ks * M1_ALD + k_sgr + " + std::to_string((i + 1u) * 8u) + "u, M1_ALD, ulong2(0, 0), true);");
        for (uint32_t j = 0u; j < fnT; ++j)
          b.line("            simdgroup_multiply_accumulate(k_acc[" + std::to_string(i) + "][" + std::to_string(j) + "], fa[" + std::to_string(i) + "], fb[" + std::to_string(j) + "], k_acc[" + std::to_string(i) + "][" + std::to_string(j) + "]);");
      }
    }
    b.raw(R"MSL(
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
        } } } }
)MSL");
  }
  b.raw(R"MSL(
#if M1_DSTORE
  if (k_qd0 + M1_TD <= k_QD && k_qh0 + M1_TH <= k_QH && k_qw0 + M1_TW <= k_QW && (M1_COEX || k_m0 + M1_BM <= k_Cog) && (k_outP & 1023L) != 0L) {
    device float* og = M1_O_PTR + (k_n * k_Co + k_g * k_Cog + k_m0 + long(k_sgr)) * k_outP; long eoff[M1_FN];
#pragma unroll
    for (uint j = 0u; j < M1_FN; ++j) {
      const uint ec = k_sgc + j * 8u;
      eoff[j] = ((k_aD + long(M1_SD) * (k_qd0 + long(ec / uint(M1_TW * M1_TH)))) * k_Ho + (k_aH + long(M1_SH) * (k_qh0 + long((ec / M1_TW) % M1_TH)))) * k_Wo + (k_qw0 + long(ec % M1_TW));
    }
)MSL");
  for (uint32_t i = 0u; i < fm; ++i)
    for (uint32_t j = 0u; j < fnT; ++j)
      b.line("    simdgroup_store(k_acc[" + std::to_string(i) + "][" + std::to_string(j) + "], og + " + std::to_string(i * 8u) + "L * k_outP + eoff[" + std::to_string(j) + "], ulong(k_outP));");
  b.raw(R"MSL(
    return;
  }
#endif
#if M1_HAS_TAIL
  threadgroup float k_tbuf[M1_BM];
  for (uint r = tenon_tid; r < M1_BM; r += M1_NT) k_tbuf[r] = M1_TAIL_INIT;
  threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
  for (uint sg = 0u; sg < M1_NUM_SG; ++sg) {
    if (tenon_sgid == sg) {
)MSL");
  for (uint32_t i = 0u; i < fm; ++i)
    for (uint32_t j = 0u; j < fnT; ++j)
      b.line("      simdgroup_store(k_acc[" + std::to_string(i) + "][" + std::to_string(j) + "], k_sm + " + std::to_string(i * 8u) + "u * M1_WN + " + std::to_string(j * 8u) + "u, M1_WN);");
  b.raw(R"MSL(
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const long gr0 = k_m0 + long((sg / M1_SG_N) * M1_WM); const uint gc0 = (sg % M1_SG_N) * M1_WN;
    for (uint idx = tenon_tid; idx < M1_WM * M1_WN; idx += M1_NT) {
      const uint lr = idx / M1_WN, lc = gc0 + (idx - lr * M1_WN); const long co = gr0 + long(lr);
#if M1_HALO
      const long eqw = k_qw0 + long(lc % M1_TW), eqh = k_qh0 + long((lc / M1_TW) % M1_TH), eqd = k_qd0 + long(lc / uint(M1_TW * M1_TH));
#else
      const long eq = k_q0 + long(lc), eqw = eq % k_QWm, eqt = eq / k_QWm, eqh = eqt % k_QHm, eqd = eqt / k_QHm;
#endif
      if ((M1_COEX || co < k_Cog) && eqd < k_QD && eqh < k_QH && eqw < k_QW) {
        const long od = k_aD + long(M1_SD) * eqd, oh = k_aH + long(M1_SH) * eqh, ow = k_aW + long(M1_SW) * eqw, ch = k_g * k_Cog + co;
        float v = k_sm[idx];
#if M1_HAS_BIAS
        v += float(M1_B_PTR[ch]);
#endif
        const long eidx = (k_n * k_Co + ch) * k_outP + (od * k_Ho + oh) * k_Wo + ow; M1_EPI(v, ch, eidx);
#if M1_HAS_TAIL
        k_sm[idx] = v;
      } else { k_sm[idx] = M1_TAIL_INIT; }
#else
        M1_O_PTR[eidx] = M1_O_T(v);
      }
#endif
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#if M1_HAS_TAIL
    const uint tr0 = (sg / M1_SG_N) * M1_WM;
    for (uint lr = tenon_sgid; lr < M1_WM; lr += M1_NUM_SG) {
      float ra = M1_TAIL_INIT;
      for (uint c = tenon_lane; c < M1_WN; c += 32u) ra = M1_TAIL_COMB(ra, k_sm[lr * M1_WN + c]);
      ra = M1_TAIL_SIMD(ra); if (tenon_lane == 0u) k_tbuf[tr0 + lr] = M1_TAIL_COMB(k_tbuf[tr0 + lr], ra);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
  }
#if M1_HAS_TAIL
  const long pstr = long(k_NPH) * long(tenon_npg.x), pcol = long(k_ph) * long(tenon_npg.x) + long(tenon_gid.x);
  for (uint r = tenon_tid; r < M1_BM; r += M1_NT) {
    const long co = k_m0 + long(r); if (!M1_COEX && co >= k_Cog) continue;
    const long ch = k_g * k_Cog + co; float res = k_tbuf[r]; M1_TAIL_FIN(res, k_outP); M1_O_PTR[(k_n * k_Co + ch) * pstr + pcol] = M1_O_T(res);
  }
#endif
}
)MSL");
  if (telem) {
    telem->translator = "MslKAlgebraConvTranslator";
    telem->op_family = "conv_transpose" + std::to_string(pc.nd) + "d";
    std::string br = wBlk8 ? "conv_transpose_wblk8" : "conv_transpose_direct";
    telem->backend_path = br; telem->decision_branch = br;
    telem->reason = "halo=0,w_blk8=" + std::to_string(wBlk8 ? 1 : 0);
    JsonObj fj;
    fj.u64("nd", pc.nd).u64("bm", bm).u64("bn", bn).u64("bk", bk).u64("num_sg", nSg)
      .boolean("w_blk8", wBlk8).boolean("halo", false).boolean("fuse_sw", false)
      .u64("smem_bytes", smem * 4u);
    telem->features_json = fj.finish();
  }
  return finishResult(fn, b, nt, 1u, 1u, opts, std::move(slots), result);
}

} // namespace

std::optional<TranslateResult>
tryTranslateKAlgebraConvFunc(mlir::func::FuncOp funcOp, const CompileOptions &opts) {
  ImplicitGemmConvOp convOp; int convCount = 0;
  funcOp.walk([&](ImplicitGemmConvOp op) { if (!convOp) convOp = op; ++convCount; });
  if (convCount == 0) return std::nullopt;
  CompiledMSL legacy;
  BackendTelemetry telem;
  auto wrap = [&]() -> std::optional<TranslateResult> {
    TranslateResult tr;
    tr.ok = legacy.ok;
    tr.msl_source = std::move(legacy.msl_source);
    tr.launch_spec = std::move(legacy.launch_spec);
    tr.telemetry = std::move(telem);
    tr.error = std::move(legacy.error);
    return tr;
  };
  if (convCount > 1) { failResult(legacy, "implicit_gemm_conv translator supports exactly one conv op per kernel"); return wrap(); }

  std::vector<ParamSlot> slots = buildParamSlots(funcOp);
  if (convOp.getInputs().size() > 2u) if (auto outIdx = resolvePtrArg(convOp.getInputs()[2]); outIdx && *outIdx < slots.size()) slots[*outIdx].writable = true;

  std::vector<EpilogueStep> epi; std::optional<SpatialTailSpec> tail; std::string err;
  if (!parseAndValidateEpilogue(funcOp, slots, epi, err) || !parseSpatialTail(funcOp, tail, err)) { failResult(legacy, err); return wrap(); }

  if (convOp.getIsDepthwise()) { emitDepthwise2D(funcOp, convOp, slots, opts, legacy, &telem); return wrap(); }
  int64_t wino = lookupConstexprInt(funcOp, "WINOGRAD").value_or(0);
  if (wino == 1 || wino == 10 || wino == 11 || wino == 12) { emitWinograd(funcOp, convOp, slots, epi, tail, wino, opts, legacy, &telem); return wrap(); }
  if (convOp.getTransposed()) { emitConvTranspose(funcOp, convOp, slots, epi, tail, opts, legacy, &telem); return wrap(); }
  emitStdConv(funcOp, convOp, slots, epi, tail, opts, legacy, &telem);
  return wrap();
}

} // namespace tenon::m1::detail
