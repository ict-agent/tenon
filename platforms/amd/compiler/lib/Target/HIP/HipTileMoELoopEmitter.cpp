#include "HipTilePipelineInternal.hpp"

#ifdef TENON_AMD_HAS_MLIR

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <cstdint>
#include <sstream>
#include <string>

namespace tenon::amd::detail {
namespace {

using namespace mlir;

std::string mlir_ty_str(Type ty) {
  std::string s;
  llvm::raw_string_ostream os(s);
  ty.print(os);
  os.flush();
  return s;
}

ScalarDType to_scalar_dtype(Type ty) {
  if (auto mr = mlir::dyn_cast<MemRefType>(ty))
    ty = mr.getElementType();
  else if (auto rt = mlir::dyn_cast<RankedTensorType>(ty))
    ty = rt.getElementType();
  if (ty.isF32())
    return ScalarDType::F32;
  if (ty.isF16())
    return ScalarDType::F16;
  if (ty.isBF16())
    return ScalarDType::BF16;
  if (mlir::isa<Float8E4M3FNUZType, Float8E4M3FNType>(ty))
    return ScalarDType::FP8E4M3;
  {
    std::string s = mlir_ty_str(ty);
    if (s.find("f8E4M3") != std::string::npos || s.find("fp8") != std::string::npos)
      return ScalarDType::FP8E4M3;
  }
  if (ty.isInteger(64))
    return ScalarDType::I64;
  if (ty.isInteger(32))
    return ty.isUnsignedInteger() ? ScalarDType::U32 : ScalarDType::I32;
  if (ty.isInteger(16))
    return ScalarDType::I16;
  if (ty.isInteger(8))
    return ScalarDType::I8;
  if (ty.isInteger(1))
    return ScalarDType::Bool;
  return mlir::isa<FloatType>(ty) ? ScalarDType::F32 : ScalarDType::I32;
}

int32_t sdt_align_bytes(ScalarDType dt) {
  switch (dt) {
  case ScalarDType::I64:
    return 8;
  case ScalarDType::F32:
  case ScalarDType::I32:
  case ScalarDType::U32:
    return 4;
  case ScalarDType::F16:
  case ScalarDType::BF16:
  case ScalarDType::I16:
    return 2;
  default:
    return 1;
  }
}

int64_t d_i64(DictionaryAttr d, const char *k, int64_t def = 0) {
  if (!d)
    return def;
  if (auto ia = d.getAs<IntegerAttr>(k))
    return ia.getInt();
  return def;
}

bool d_bool(DictionaryAttr d, const char *k, bool def = false) {
  if (!d)
    return def;
  if (auto ba = d.getAs<BoolAttr>(k))
    return ba.getValue();
  if (auto ia = d.getAs<IntegerAttr>(k))
    return ia.getInt() != 0;
  return def;
}

double d_f64(DictionaryAttr d, const char *k, double def = 0.0) {
  if (!d)
    return def;
  if (auto fa = d.getAs<FloatAttr>(k))
    return fa.getValueAsDouble();
  return def;
}

std::string d_str(DictionaryAttr d, const char *k, const std::string &def = "") {
  if (!d)
    return def;
  if (auto sa = d.getAs<StringAttr>(k))
    return sa.getValue().str();
  return def;
}

struct MoePlanBindings {
  std::string pA, pW, pW3, pOff, pOut;
  std::string pTokIds, pInSc, pWSc, pMidSc, pSortedW;
  std::string pE, pN, pK, pSeq, pTotPids;
  std::string sXm, sXk, sWe, sWn, sWk, sYm, sYn;
  ScalarDType a_dt = ScalarDType::F16;
  ScalarDType out_dt = ScalarDType::F16;
  bool has_custom_strides = false;
};

AmdModuleIR build_moe_module_ir(func::FuncOp entry, DictionaryAttr plan,
                                const AmdTargetSpec &spec) {
  AmdModuleIR mod;
  mod.kernel_name = entry.getName().str();
  mod.op_kind = HighLevelOpKind::GroupedGemm;
  mod.mlir_bridge_active = true;

  for (unsigned i = 0; i < entry.getNumArguments(); ++i) {
    BlockArgument arg = entry.getArgument(i);
    ParamIR p;
    p.arg_index = static_cast<int32_t>(i);
    if (auto nm = entry.getArgAttrOfType<StringAttr>(i, "tenon.name"))
      p.name = nm.getValue().str();
    else
      p.name = "arg" + std::to_string(i);
    p.is_pointer = mlir::isa<MemRefType>(arg.getType());
    p.dtype = to_scalar_dtype(arg.getType());
    if (auto al = entry.getArgAttrOfType<IntegerAttr>(i, "tenon.alignment"))
      p.alignment = static_cast<int32_t>(al.getInt());
    else if (auto dv = entry.getArgAttrOfType<IntegerAttr>(i, "tenon.divisibility"))
      p.alignment = static_cast<int32_t>(dv.getInt());
    else
      p.alignment = sdt_align_bytes(p.dtype);
    mod.params.push_back(std::move(p));
  }

  auto &sc = mod.schedule;
  sc.arch = std::string(spec.arch_name);
  sc.op_kind = "grouped_gemm";
  sc.dtype = d_str(plan, "dtype", "f16");
  sc.bm = d_i64(plan, "bm", 128);
  sc.bn = d_i64(plan, "bn", 128);
  sc.bk = d_i64(plan, "bk", 64);
  sc.waves_m = d_i64(plan, "waves_m", 2);
  sc.waves_n = d_i64(plan, "waves_n", 2);
  sc.num_waves = sc.waves_m * sc.waves_n;
  sc.block_x = d_i64(plan, "block_x", sc.num_waves * spec.wave_size);
  sc.stages = d_i64(plan, "stages", 1);
  sc.pad_elems = d_i64(plan, "pad_elems", 0);
  sc.swizzle_mode = d_str(plan, "swizzle_mode", "xor8");
  sc.lds_bytes = d_i64(plan, "lds_bytes", 32768);
  sc.within_occupancy_cliff = (sc.lds_bytes <= spec.occupancy_cliff_bytes);
  sc.vec_width = d_i64(plan, "vec_store", 4);
  sc.vec_load_elems = d_i64(plan, "vec_load", 8);
  sc.vec_store_elems = d_i64(plan, "vec_store", 4);
  sc.xcd_group_m = d_i64(plan, "xcd_group_m", 1);
  sc.use_xcd_swizzle = d_bool(plan, "use_xcd_swizzle", false);
  sc.use_stagger_k = d_bool(plan, "use_stagger_k", false);
  sc.split_k = 1;
  return mod;
}

MoePlanBindings resolve_bindings(const AmdModuleIR &mod, DictionaryAttr plan) {
  MoePlanBindings b;
  auto pname = [&](const char *key) -> std::string {
    int64_t idx = d_i64(plan, key, -1);
    if (idx >= 0 && static_cast<size_t>(idx) < mod.params.size())
      return mod.params[idx].name;
    return "";
  };
  auto dim_expr = [&](const char *arg_k, const char *const_k,
                      const char *fallback) -> std::string {
    int64_t cv = d_i64(plan, const_k, -1);
    if (cv >= 0)
      return std::to_string(cv);
    std::string nm = pname(arg_k);
    return nm.empty() ? std::string(fallback) : nm;
  };

  b.pA = pname("x_arg");
  b.pW = pname("w_arg");
  b.pW3 = pname("w3_arg");
  b.pOff = pname("offsets_arg");
  b.pOut = pname("out_arg");
  b.pTokIds = pname("sorted_tok_arg");
  b.pInSc = pname("in_sc_arg");
  b.pWSc = pname("w_sc_arg");
  b.pMidSc = pname("mid_sc_arg");
  b.pSortedW = pname("sorted_w_arg");

  b.pE = dim_expr("e_arg", "e_const", "num_experts");
  b.pN = dim_expr("n_arg", "n_const", "n");
  b.pK = dim_expr("k_arg", "k_const", "k");
  b.pSeq = dim_expr("seq_arg", "seq_const", "");
  b.pTotPids = pname("total_pids_arg");

  b.sXm = pname("stride_xm_arg");
  b.sXk = pname("stride_xk_arg");
  b.sWe = pname("stride_we_arg");
  b.sWn = pname("stride_wn_arg");
  b.sWk = pname("stride_wk_arg");
  b.sYm = pname("stride_ym_arg");
  b.sYn = pname("stride_yn_arg");
  b.has_custom_strides = !b.sXm.empty() || !b.sWe.empty() || !b.sWn.empty() || !b.sYm.empty();

  int64_t x_idx = d_i64(plan, "x_arg", 0);
  int64_t out_idx = d_i64(plan, "out_arg", 3);
  if (x_idx >= 0 && static_cast<size_t>(x_idx) < mod.params.size())
    b.a_dt = mod.params[x_idx].dtype;
  if (out_idx >= 0 && static_cast<size_t>(out_idx) < mod.params.size())
    b.out_dt = mod.params[out_idx].dtype;
  return b;
}

void emit_fp8_helpers(std::ostringstream &os, ScalarDType out_dt) {
  const bool out_fp8 = (out_dt == ScalarDType::FP8E4M3);
  const bool out_bf16 = (out_dt == ScalarDType::BF16);
  os << "using i64x2 = long __attribute__((ext_vector_type(2)));\n"
     << "__device__ __forceinline__ float tenon_fp8_fnuz_to_f32(uint8_t b) {\n"
     << "  return __builtin_amdgcn_cvt_f32_fp8(static_cast<uint32_t>(b), 0);\n"
     << "}\n"
     << "__device__ __forceinline__ int tenon_fp8_swz128(int row, int col_b) {\n"
     << "  return row * 128 + ((col_b ^ (row & 7)) << 4);\n"
     << "}\n"
     << "__device__ __forceinline__ void tenon_fp8_store_coal("
     << "f32x4 v, float sc, " << (out_fp8 ? "uint8_t" : "uint16_t")
     << "* __restrict__ C, int row, int row_lim, int col0, int stride, int N) {\n"
     << "  if (row >= row_lim) return;\n"
     << "  if (col0 + 3 < N) {\n";
  if (out_fp8) {
    os << "    float x0 = fminf(fmaxf(v[0] * sc, -240.0f), 240.0f), x1 = fminf(fmaxf(v[1] * sc, -240.0f), 240.0f);\n"
       << "    float x2 = fminf(fmaxf(v[2] * sc, -240.0f), 240.0f), x3 = fminf(fmaxf(v[3] * sc, -240.0f), 240.0f);\n"
       << "    uint32_t lo = static_cast<uint32_t>(__builtin_amdgcn_cvt_pk_fp8_f32(x0, x1, 0, false)) & 0xFFFFu;\n"
       << "    uint32_t hi = static_cast<uint32_t>(__builtin_amdgcn_cvt_pk_fp8_f32(x2, x3, 0, false)) & 0xFFFFu;\n"
       << "    *reinterpret_cast<uint32_t*>(&C[int64_t(row) * stride + col0]) = lo | (hi << 16);\n"
       << "  } else {\n"
       << "    float x0 = fminf(fmaxf(v[0] * sc, -240.0f), 240.0f), x1 = fminf(fmaxf(v[1] * sc, -240.0f), 240.0f);\n"
       << "    float x2 = fminf(fmaxf(v[2] * sc, -240.0f), 240.0f), x3 = fminf(fmaxf(v[3] * sc, -240.0f), 240.0f);\n"
       << "    uint32_t lo = static_cast<uint32_t>(__builtin_amdgcn_cvt_pk_fp8_f32(x0, x1, 0, false)) & 0xFFFFu;\n"
       << "    uint32_t hi = static_cast<uint32_t>(__builtin_amdgcn_cvt_pk_fp8_f32(x2, x3, 0, false)) & 0xFFFFu;\n"
       << "    uint8_t bs[4] = {uint8_t(lo), uint8_t(lo >> 8), uint8_t(hi), uint8_t(hi >> 8)};\n"
       << "    for (int k = 0; k < 4; ++k) if (col0 + k < N) C[int64_t(row) * stride + col0 + k] = bs[k];\n";
  } else {
    auto conv_i = [&](int idx) -> std::string {
      std::string expr = "v[" + std::to_string(idx) + "] * sc";
      return out_bf16
          ? ("f32_to_bf16(" + expr + ")")
          : ("([](float x){ _Float16 h = _Float16(x); return *reinterpret_cast<const uint16_t*>(&h); }(" + expr + "))");
    };
    os << "    uint16_t h0 = " << conv_i(0) << ", h1 = " << conv_i(1) << ", h2 = " << conv_i(2) << ", h3 = " << conv_i(3) << ";\n"
       << "    *reinterpret_cast<uint2*>(&C[int64_t(row) * stride + col0]) = uint2{uint32_t(h0) | (uint32_t(h1) << 16), uint32_t(h2) | (uint32_t(h3) << 16)};\n"
       << "  } else {\n"
       << "    for (int k = 0; k < 4; ++k) if (col0 + k < N) {\n"
       << "      float xv = v[k] * sc;\n"
       << "      C[int64_t(row) * stride + col0 + k] = "
       << (out_bf16 ? "f32_to_bf16(xv)" : "([](float x){ _Float16 h = _Float16(x); return *reinterpret_cast<const uint16_t*>(&h); }(xv))")
       << ";\n    }\n";
  }
  os << "  }\n}\n";
}

int64_t opt_i64(const CompileOptions &opts, const char *key, int64_t def) {
  auto it = opts.pass_overrides.find(key);
  if (it == opts.pass_overrides.end())
    return def;
  char *endp = nullptr;
  long long v = std::strtoll(it->second.c_str(), &endp, 10);
  return (endp != it->second.c_str()) ? static_cast<int64_t>(v) : def;
}

// ---------------------------------------------------------------------------
// 1. FP8 Grouped MoE (Block-Scale S1/S2 & 2-Stage FP8 on CDNA3 gfx942)
// ---------------------------------------------------------------------------

TranslateResult emit_fp8_moe_kernel(const AmdModuleIR &mod,
                                    const MoePlanBindings &b,
                                    DictionaryAttr plan,
                                    DictionaryAttr swiglu_attr,
                                    DictionaryAttr bs_attr,
                                    const AmdTargetSpec &spec,
                                    const CompileOptions &opts) {
  if (!spec.has_fp8_mfma) {
    TranslateResult err;
    err.ok = false;
    err.error = "FP8 MFMA is not supported on target architecture";
    return err;
  }

  const auto &sc = mod.schedule;
  const bool swiglu = d_bool(plan, "fused_swiglu", false) ||
                      (swiglu_attr && d_bool(swiglu_attr, "fused_swiglu", false));
  const bool block_scale = d_bool(plan, "block_scale", false) ||
                           (bs_attr && d_bool(bs_attr, "block_scale", false));

  std::string pInSc = b.pInSc;
  std::string pWSc = b.pWSc;
  std::string pMidSc = b.pMidSc;
  if (bs_attr) {
    auto name_from = [&](const char *k) -> std::string {
      int64_t idx = d_i64(bs_attr, k, -1);
      return (idx >= 0 && static_cast<size_t>(idx) < mod.params.size())
                 ? mod.params[idx].name
                 : "";
    };
    if (pInSc.empty())
      pInSc = name_from("in_sc_arg");
    if (pWSc.empty())
      pWSc = name_from("w_sc_arg");
    if (pMidSc.empty())
      pMidSc = name_from("mid_sc_arg");
  }

  std::ostringstream os;
  os << hip_kernel_preamble(mod, spec);
  emit_fp8_helpers(os, b.out_dt);

  if (block_scale) {
    const std::string pids_expr =
        !b.pTotPids.empty() ? b.pTotPids : "(int(gridDim.x) * int(gridDim.y))";
    const int64_t moe_s1_xcd = opt_i64(opts, "gemm.moe_s1_xcd", 0);
    const std::string pid_map = (spec.xcd_count > 1)
        ? ("tenon_xcd_remap(int(blockIdx.y) * int(gridDim.x) + int(blockIdx.x), " + pids_expr + ")")
        : "(int(blockIdx.y) * int(gridDim.x) + int(blockIdx.x))";
    const std::string pid_map_s1 = (spec.xcd_count > 1 && moe_s1_xcd != 2)
        ? ((moe_s1_xcd == 1)
               ? pid_map
               : ("((" + pids_expr + " > 1024) ? tenon_xcd_remap(int(blockIdx.y) * int(gridDim.x) + int(blockIdx.x), " + pids_expr + ") : (int(blockIdx.y) * int(gridDim.x) + int(blockIdx.x)))"))
        : "(int(blockIdx.y) * int(gridDim.x) + int(blockIdx.x))";

    const int64_t moe_aux = opt_i64(opts, "gemm.moe_aux", 0);
    const int64_t moe_x_aux = opt_i64(opts, "gemm.moe_x_aux", moe_aux);
    const int64_t moe_w_aux = opt_i64(opts, "gemm.moe_w_aux", moe_aux);
    const int64_t moe_sched = opt_i64(opts, "gemm.moe_sched", 1);
    const int64_t moe2_aux = opt_i64(opts, "gemm.moe2_aux", 1);
    const int64_t moe2_x_aux = opt_i64(opts, "gemm.moe2_x_aux", moe2_aux);
    const int64_t moe2_w_aux = opt_i64(opts, "gemm.moe2_w_aux", moe2_aux);
    const int64_t moe2_sched = opt_i64(opts, "gemm.moe2_sched", 1);

    if (swiglu) {
      const int64_t bm_s1 = (sc.bm == 64) ? 64 : 128;
      const int64_t wm_s1 = (bm_s1 == 64) ? 2 : 4;
      const int64_t wn_s1 = (bm_s1 == 64) ? 4 : 2;
      const int64_t tm_s1 = 2;
      const int64_t tn_s1 = 8 / wn_s1;
      const int64_t waves_s1 = wm_s1 * wn_s1;
      const int64_t bx_s1 = waves_s1 * 64;
      const int64_t rps_s1 = bx_s1 / 8;
      const int64_t ita_s1 = bm_s1 / rps_s1;
      const int64_t itb_s1 = 128 / rps_s1;
      const int64_t lds_s1 = (bm_s1 + 256) * 128;
      const int64_t s1_store_steps = (bm_s1 * 8) / bx_s1;

      os << "extern \"C\" __global__ __launch_bounds__(" << bx_s1 << ", 1) void "
         << mod.kernel_name << "(" << hip_param_decl(mod) << ") {\n"
         << "  constexpr int BM = " << bm_s1 << ", BN = 128, WN_N = " << wn_s1
         << ", TM = " << tm_s1 << ", TN = " << tn_s1 << ", RPS = " << rps_s1
         << ", ITA = " << ita_s1 << ", ITB = " << itb_s1 << ", BX = " << bx_s1 << ";\n"
         << "  __shared__ alignas(16) uint8_t lds_a[BM * 128], lds_bg[128 * 128], lds_bu[128 * 128];\n"
         << "  const int tid = threadIdx.x, wid = tid >> 6, lane = tid & 63;\n"
         << "  const int wm = wid / WN_N, wn = wid % WN_N, lmn = lane & 15, lc0 = lane >> 4;\n"
         << "  const int E_v = " << b.pE << ", I_v = " << b.pN << ", H_v = " << b.pK << ";\n"
         << "  const int seq_v = " << (!b.pSeq.empty() ? b.pSeq : (b.pOff + "[E_v]")) << ";\n"
         << "  const int num_n = (I_v + BN - 1) / BN;\n"
         << "  const int pid = " << pid_map_s1 << ";\n"
         << "  int e_idx = 0, pid_acc = 0, rb = 0, re = 0, nt_e = 0;\n"
         << "  for (int e = 0; e < E_v; ++e) {\n"
         << "    int bg = " << b.pOff << "[e], en = " << b.pOff << "[e + 1];\n"
         << "    int nt = (en > bg) ? (((en - bg) + BM - 1) / BM) : 0;\n"
         << "    int et = nt * num_n;\n"
         << "    if (pid < pid_acc + et) { e_idx = e; rb = bg; re = en; nt_e = nt; break; }\n"
         << "    pid_acc += et;\n"
         << "  }\n"
         << "  if (nt_e == 0 || pid >= pid_acc + nt_e * num_n) return;\n"
         << "  const int local_p = pid - pid_acc;\n"
         << "  const int pn = local_p / nt_e, ml = local_p % nt_e;\n"
         << "  const int bm = rb + ml * BM, bn = pn * BN;\n"
         << "  const int total_tok = " << b.pOff << "[E_v];\n"
         << "  const int nb_h = H_v >> 7, nb_i = I_v >> 7;\n"
         << "  f32x4 acc0[TM][TN], acc1[TM][TN], blk[TM][TN];\n"
         << "  #pragma unroll\n"
         << "  for (int i = 0; i < TM; ++i) for (int j = 0; j < TN; ++j) { acc0[i][j] = {}; acc1[i][j] = {}; }\n"
         << "  const int lc = tid & 7, lr = tid >> 3, kt = H_v >> 7;\n"
         << "  int32_t a_voff[ITA];\n"
         << "  #pragma unroll\n"
         << "  for (int i = 0; i < ITA; ++i) {\n"
         << "    int r_loc = lr + i * RPS, sr = bm + r_loc;\n"
         << "    int tk = (r_loc < BM && sr < re) ? " << (!b.pTokIds.empty() ? (b.pTokIds + "[sr]") : "sr") << " : -1;\n"
         << "    a_voff[i] = (tk >= 0) ? (tk * H_v + (lc << 4)) : int32_t(0x80000000);\n"
         << "  }\n"
         << "  int32_t row_tok[TM];\n"
         << "  #pragma unroll\n"
         << "  for (int mi = 0; mi < TM; ++mi) {\n"
         << "    int sr = bm + wm * (TM * 16) + mi * 16 + lmn;\n"
         << "    row_tok[mi] = (sr < re) ? " << (!b.pTokIds.empty() ? (b.pTokIds + "[sr]") : "sr") << " : 0;\n"
         << "  }\n"
         << "  const u32x4 rx = tenon_make_rsrc(" << b.pA << ", static_cast<uint32_t>(int64_t(seq_v) * H_v));\n";
      if (!b.pW3.empty()) {
        os << "  const uint8_t* wg_p = " << b.pW << " + int64_t(e_idx) * I_v * H_v;\n"
           << "  const uint8_t* wu_p = " << b.pW3 << " + int64_t(e_idx) * I_v * H_v;\n";
      } else {
        os << "  const uint8_t* wg_p = " << b.pW << " + int64_t(e_idx) * 2LL * I_v * H_v;\n"
           << "  const uint8_t* wu_p = wg_p + int64_t(I_v) * H_v;\n";
      }
      os << "  const u32x4 rwg = tenon_make_rsrc(wg_p, static_cast<uint32_t>(int64_t(I_v) * H_v));\n"
         << "  const u32x4 rwu = tenon_make_rsrc(wu_p, static_cast<uint32_t>(int64_t(I_v) * H_v));\n"
         << "  const int32_t bv0 = (bn + lr) * H_v + (lc << 4), b_step = RPS * H_v;\n"
         << "  const float* w1_sc_g = " << pWSc << " + (int64_t(e_idx) * (2 * nb_i) + pn) * nb_h;\n"
         << "  const float* w1_sc_u = " << pWSc << " + (int64_t(e_idx) * (2 * nb_i) + nb_i + pn) * nb_h;\n"
         << "  i32x4 ra[ITA], rbg[ITB], rbu[ITB];\n"
         << "  auto lg = [&](int k0) __attribute__((always_inline)) {\n"
         << "    int32_t soff = k0 * 128;\n"
         << "    #pragma unroll\n"
         << "    for (int i = 0; i < ITA; ++i) ra[i] = tenon_raw_buf_load(rx, a_voff[i], soff, " << moe_x_aux << ");\n"
         << "    #pragma unroll\n"
         << "    for (int i = 0; i < ITB; ++i) {\n"
         << "      rbg[i] = tenon_raw_buf_load(rwg, bv0, soff + i * b_step, " << moe_w_aux << ");\n"
         << "      rbu[i] = tenon_raw_buf_load(rwu, bv0, soff + i * b_step, " << moe_w_aux << ");\n"
         << "    }\n"
         << "  };\n"
         << "  auto st = [&]() __attribute__((always_inline)) {\n"
         << "    #pragma unroll\n"
         << "    for (int i = 0; i < ITA; ++i) *reinterpret_cast<i32x4*>(&lds_a[tenon_fp8_swz128(lr + i * RPS, lc)]) = ra[i];\n"
         << "    #pragma unroll\n"
         << "    for (int i = 0; i < ITB; ++i) {\n"
         << "      *reinterpret_cast<i32x4*>(&lds_bg[tenon_fp8_swz128(lr + i * RPS, lc)]) = rbg[i];\n"
         << "      *reinterpret_cast<i32x4*>(&lds_bu[tenon_fp8_swz128(lr + i * RPS, lc)]) = rbu[i];\n"
         << "    }\n"
         << "  };\n"
         << "  i32x4 da0[TM], da1[TM], db0[TN], db1[TN];\n"
         << "  auto rd_a = [&](int half, i32x4* da) __attribute__((always_inline)) {\n"
         << "    int c = half * 4 + lc0;\n"
         << "    #pragma unroll\n"
         << "    for (int mi = 0; mi < TM; ++mi) da[mi] = *reinterpret_cast<const i32x4*>(&lds_a[tenon_fp8_swz128(wm * (TM * 16) + mi * 16 + lmn, c)]);\n"
         << "  };\n"
         << "  auto rd_b = [&](int half, const uint8_t* lds_b, i32x4* db) __attribute__((always_inline)) {\n"
         << "    int c = half * 4 + lc0;\n"
         << "    #pragma unroll\n"
         << "    for (int ni = 0; ni < TN; ++ni) db[ni] = *reinterpret_cast<const i32x4*>(&lds_b[tenon_fp8_swz128(wn * (TN * 16) + ni * 16 + lmn, c)]);\n"
         << "  };\n"
         << "  auto mfma_64 = [&](const i32x4* da, const i32x4* db) __attribute__((always_inline)) {\n"
         << "    #pragma unroll\n"
         << "    for (int mi = 0; mi < TM; ++mi) {\n"
         << "      i64x2 av = __builtin_bit_cast(i64x2, da[mi]); long a0 = av[0];\n"
         << "      #pragma unroll\n"
         << "      for (int ni = 0; ni < TN; ++ni) {\n"
         << "        i64x2 bv = __builtin_bit_cast(i64x2, db[ni]);\n"
         << "        blk[mi][ni] = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bv[0], a0, blk[mi][ni], 0, 0, 0);\n"
         << "      }\n"
         << "    }\n"
         << "    #pragma unroll\n"
         << "    for (int mi = 0; mi < TM; ++mi) {\n"
         << "      i64x2 av = __builtin_bit_cast(i64x2, da[mi]); long a1 = av[1];\n"
         << "      #pragma unroll\n"
         << "      for (int ni = 0; ni < TN; ++ni) {\n"
         << "        i64x2 bv = __builtin_bit_cast(i64x2, db[ni]);\n"
         << "        blk[mi][ni] = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bv[1], a1, blk[mi][ni], 0, 0, 0);\n"
         << "      }\n"
         << "    }\n"
         << "  };\n"
         << "  using f32x2 = float __attribute__((ext_vector_type(2)));\n"
         << "  float sc_cur[TM], sc_nxt[TM];\n"
         << "  #pragma unroll\n"
         << "  for (int mi = 0; mi < TM; ++mi) sc_cur[mi] = " << pInSc << "[row_tok[mi]];\n"
         << "  lg(0); st(); __syncthreads();\n"
         << "  rd_a(0, da0); rd_b(0, lds_bg, db0);\n"
         << "  if (kt > 1) {\n"
         << "    lg(1);\n"
         << "    #pragma unroll\n"
         << "    for (int mi = 0; mi < TM; ++mi) sc_nxt[mi] = " << pInSc << "[seq_v + row_tok[mi]];\n"
         << "  }\n"
         << "  auto run_s1_step = [&](int k0, bool do_next, bool do_lg) __attribute__((always_inline)) {\n"
         << "    float swg = w1_sc_g[k0], swu = w1_sc_u[k0];\n"
         << "    rd_a(1, da1); rd_b(1, lds_bg, db1);\n"
         << "    #pragma unroll\n"
         << "    for (int i = 0; i < TM; ++i) for (int j = 0; j < TN; ++j) blk[i][j] = {};\n"
         << "    mfma_64(da0, db0); rd_b(0, lds_bu, db0);\n"
         << (moe_sched ? "    #pragma unroll\n    for (int _s = 0; _s < TN; ++_s) { __builtin_amdgcn_sched_group_barrier(0x008, 4, 0); __builtin_amdgcn_sched_group_barrier(0x100, 1, 0); }\n" : "")
         << "    mfma_64(da1, db1); rd_b(1, lds_bu, db1);\n"
         << (moe_sched ? "    #pragma unroll\n    for (int _s = 0; _s < TN; ++_s) { __builtin_amdgcn_sched_group_barrier(0x008, 4, 0); __builtin_amdgcn_sched_group_barrier(0x100, 1, 0); }\n" : "")
         << "    #pragma unroll\n"
         << "    for (int mi = 0; mi < TM; ++mi) {\n"
         << "      const float sg = sc_cur[mi] * swg;\n"
         << "      const f32x2 sg2{sg, sg};\n"
         << "      #pragma unroll\n"
         << "      for (int ni = 0; ni < TN; ++ni) {\n"
         << "        f32x2* ap = reinterpret_cast<f32x2*>(&acc0[mi][ni]);\n"
         << "        const f32x2* bp = reinterpret_cast<const f32x2*>(&blk[mi][ni]);\n"
         << "        ap[0] += bp[0] * sg2; ap[1] += bp[1] * sg2;\n"
         << "      }\n"
         << "    }\n"
         << "    if (do_next) { __syncthreads(); st(); }\n"
         << "    if (do_lg) lg(k0 + 2);\n"
         << "    #pragma unroll\n"
         << "    for (int i = 0; i < TM; ++i) for (int j = 0; j < TN; ++j) blk[i][j] = {};\n"
         << "    mfma_64(da0, db0); mfma_64(da1, db1);\n"
         << (moe_sched ? "    if (do_lg) {\n      #pragma unroll\n      for (int _s = 0; _s < (ITA + 2 * ITB); ++_s) { __builtin_amdgcn_sched_group_barrier(0x020, 1, 0); __builtin_amdgcn_sched_group_barrier(0x008, 4, 0); }\n    }\n" : "")
         << "    #pragma unroll\n"
         << "    for (int mi = 0; mi < TM; ++mi) {\n"
         << "      const float su = sc_cur[mi] * swu;\n"
         << "      const f32x2 su2{su, su};\n"
         << "      #pragma unroll\n"
         << "      for (int ni = 0; ni < TN; ++ni) {\n"
         << "        f32x2* ap = reinterpret_cast<f32x2*>(&acc1[mi][ni]);\n"
         << "        const f32x2* bp = reinterpret_cast<const f32x2*>(&blk[mi][ni]);\n"
         << "        ap[0] += bp[0] * su2; ap[1] += bp[1] * su2;\n"
         << "      }\n"
         << "    }\n"
         << "    if (do_next) {\n"
         << "      #pragma unroll\n"
         << "      for (int mi = 0; mi < TM; ++mi) sc_cur[mi] = sc_nxt[mi];\n"
         << "      if (do_lg) {\n"
         << "        #pragma unroll\n"
         << "        for (int mi = 0; mi < TM; ++mi) sc_nxt[mi] = " << pInSc << "[(k0 + 2) * seq_v + row_tok[mi]];\n"
         << "      }\n"
         << "      __syncthreads();\n"
         << "      rd_a(0, da0); rd_b(0, lds_bg, db0);\n"
         << "    }\n"
         << "  };\n"
         << "  for (int k0 = 0; k0 < kt - 2; ++k0) { run_s1_step(k0, true, true); }\n"
         << "  if (kt > 1) { run_s1_step(kt - 2, true, false); }\n"
         << "  if (kt > 0) { run_s1_step(kt - 1, false, false); }\n"
         << "  __syncthreads();\n"
         << "  float* lds_mx = reinterpret_cast<float*>(lds_a);\n"
         << "  f32x4 res[TM][TN];\n"
         << "  #pragma unroll\n"
         << "  for (int mi = 0; mi < TM; ++mi) {\n"
         << "    int rl = wm * (TM * 16) + mi * 16 + lmn;\n"
         << "    float mx = 0.0f;\n"
         << "    #pragma unroll\n"
         << "    for (int ni = 0; ni < TN; ++ni) {\n"
         << "      #pragma unroll\n"
         << "      for (int k = 0; k < 4; ++k) {\n"
         << "        float g = acc0[mi][ni][k], u = acc1[mi][ni][k];\n"
         << "        float sig = __builtin_amdgcn_rcpf(1.0f + __builtin_amdgcn_exp2f(-g * 1.4426950408889634f));\n"
         << "        float v = (g * sig) * u;\n"
         << "        res[mi][ni][k] = v;\n"
         << "        mx = fmaxf(mx, fabsf(v));\n"
         << "      }\n"
         << "    }\n"
         << "    mx = fmaxf(mx, __shfl_xor(mx, 16, 64));\n"
         << "    mx = fmaxf(mx, __shfl_xor(mx, 32, 64));\n"
         << "    if (lc0 == 0) lds_mx[rl * WN_N + wn] = mx;\n"
         << "  }\n"
         << "  __syncthreads();\n"
         << "  float* mid_sc_w = const_cast<float*>(" << pMidSc << ");\n"
         << "  const bool coal_s1 = ((I_v & 15) == 0) && ((reinterpret_cast<uintptr_t>(" << b.pOut << ") & 15) == 0);\n"
         << "  if (coal_s1) {\n"
         << "    #pragma unroll\n"
         << "    for (int mi = 0; mi < TM; ++mi) {\n"
         << "      int rl = wm * (TM * 16) + mi * 16 + lmn, sr = bm + rl;\n"
         << "      if (sr < re) {\n"
         << "        float mx = lds_mx[rl * WN_N];\n"
         << "        #pragma unroll\n"
         << "        for (int k = 1; k < WN_N; ++k) mx = fmaxf(mx, lds_mx[rl * WN_N + k]);\n"
         << "        float sc_o = fmaxf(mx, 1e-12f) / 240.0f;\n"
         << "        float inv_sc = 240.0f / fmaxf(mx, 1e-12f);\n"
         << "        if (wn == 0 && lc0 == 0) mid_sc_w[int64_t(pn) * total_tok + sr] = sc_o;\n"
         << "        #pragma unroll\n"
         << "        for (int ni = 0; ni < TN; ++ni) {\n"
         << "          int cl = wn * (TN * 16) + ni * 16 + lc0 * 4;\n"
         << "          float x0 = fminf(fmaxf(res[mi][ni][0] * inv_sc, -240.0f), 240.0f);\n"
         << "          float x1 = fminf(fmaxf(res[mi][ni][1] * inv_sc, -240.0f), 240.0f);\n"
         << "          float x2 = fminf(fmaxf(res[mi][ni][2] * inv_sc, -240.0f), 240.0f);\n"
         << "          float x3 = fminf(fmaxf(res[mi][ni][3] * inv_sc, -240.0f), 240.0f);\n"
         << "          uint32_t lo = static_cast<uint32_t>(__builtin_amdgcn_cvt_pk_fp8_f32(x0, x1, 0, false)) & 0xFFFFu;\n"
         << "          uint32_t hi = static_cast<uint32_t>(__builtin_amdgcn_cvt_pk_fp8_f32(x2, x3, 0, false)) & 0xFFFFu;\n"
         << "          *reinterpret_cast<uint32_t*>(&lds_bg[rl * 128 + cl]) = lo | (hi << 16);\n"
         << "        }\n"
         << "      }\n"
         << "    }\n"
         << "    __syncthreads();\n"
         << "    #pragma unroll\n"
         << "    for (int s = 0; s < " << s1_store_steps << "; ++s) {\n"
         << "      int e = tid + s * BX, rl = e >> 3, tc = (e & 7) << 4, sr = bm + rl;\n"
         << "      if (sr < re) {\n"
         << "        *reinterpret_cast<i32x4*>(&" << b.pOut << "[int64_t(sr) * I_v + bn + tc]) = *reinterpret_cast<const i32x4*>(&lds_bg[rl * 128 + tc]);\n"
         << "      }\n"
         << "    }\n"
         << "  } else {\n"
         << "    #pragma unroll\n"
         << "    for (int mi = 0; mi < TM; ++mi) {\n"
         << "      int rl = wm * (TM * 16) + mi * 16 + lmn, sr = bm + rl;\n"
         << "      if (sr < re) {\n"
         << "        float mx = lds_mx[rl * WN_N];\n"
         << "        #pragma unroll\n"
         << "        for (int k = 1; k < WN_N; ++k) mx = fmaxf(mx, lds_mx[rl * WN_N + k]);\n"
         << "        float sc_o = fmaxf(mx, 1e-12f) / 240.0f;\n"
         << "        float inv_sc = 240.0f / fmaxf(mx, 1e-12f);\n"
         << "        if (wn == 0 && lc0 == 0) mid_sc_w[int64_t(pn) * total_tok + sr] = sc_o;\n"
         << "        #pragma unroll\n"
         << "        for (int ni = 0; ni < TN; ++ni) {\n"
         << "          int col = bn + wn * (TN * 16) + ni * 16 + lc0 * 4;\n"
         << "          float x0 = fminf(fmaxf(res[mi][ni][0] * inv_sc, -240.0f), 240.0f);\n"
         << "          float x1 = fminf(fmaxf(res[mi][ni][1] * inv_sc, -240.0f), 240.0f);\n"
         << "          float x2 = fminf(fmaxf(res[mi][ni][2] * inv_sc, -240.0f), 240.0f);\n"
         << "          float x3 = fminf(fmaxf(res[mi][ni][3] * inv_sc, -240.0f), 240.0f);\n"
         << "          uint32_t lo = static_cast<uint32_t>(__builtin_amdgcn_cvt_pk_fp8_f32(x0, x1, 0, false)) & 0xFFFFu;\n"
         << "          uint32_t hi = static_cast<uint32_t>(__builtin_amdgcn_cvt_pk_fp8_f32(x2, x3, 0, false)) & 0xFFFFu;\n"
         << "          *reinterpret_cast<uint32_t*>(&" << b.pOut << "[int64_t(sr) * I_v + col]) = lo | (hi << 16);\n"
         << "        }\n"
         << "      }\n"
         << "    }\n"
         << "  }\n"
         << "}\n";

      TranslateResult tr;
      tr.ok = true;
      tr.hip_source = os.str();
      tr.backend_path = "hip_mlir_moe_fp8_bs_swiglu";
      AmdModuleIR mod_ls = mod;
      mod_ls.schedule.bm = bm_s1;
      mod_ls.schedule.bn = 128;
      mod_ls.schedule.bk = 128;
      mod_ls.schedule.num_waves = waves_s1;
      mod_ls.schedule.block_x = bx_s1;
      mod_ls.schedule.lds_bytes = lds_s1;
      tr.launch_spec = build_launch_spec(mod_ls, spec, tr.backend_path);
      return tr;
    } else {
      const int64_t bm_s2 = (sc.bm == 128) ? 128 : 64;
      const int64_t wm_s2 = bm_s2 / 32;
      const int64_t wn_s2 = 2;
      const int64_t waves_s2 = wm_s2 * wn_s2;
      const int64_t bx_s2 = waves_s2 * 64;
      const int64_t rps_s2 = bx_s2 / 8;
      const int64_t ita_s2 = 2;
      const int64_t itb_s2 = 128 / rps_s2;
      const int64_t min_occ_s2 = (bm_s2 == 128) ? 1 : 2;
      const int64_t lds_s2 = (bm_s2 == 128) ? 34816 : 24576;
      const std::string pActSc = !pInSc.empty() ? pInSc : pMidSc;

      os << "extern \"C\" __global__ __launch_bounds__(" << bx_s2 << ", " << min_occ_s2 << ") void "
         << mod.kernel_name << "(" << hip_param_decl(mod) << ") {\n"
         << "  constexpr int BM = " << bm_s2 << ", BN = 128, WM = " << wm_s2 << ", WN = " << wn_s2
         << ", TM = 2, TN = 4, RPS = " << rps_s2 << ", ITA = " << ita_s2 << ", ITB = " << itb_s2
         << ", BX = " << bx_s2 << ", C_STRIDE = 136;\n"
         << "  __shared__ alignas(16) union {\n"
         << "    struct { uint8_t a[BM * 128]; uint8_t b[BN * 128]; } ab;\n"
         << "    uint16_t c[BM * C_STRIDE];\n"
         << "  } smem;\n"
         << "  uint8_t* lds_a = smem.ab.a;\n"
         << "  uint8_t* lds_b = smem.ab.b;\n"
         << "  const int tid = threadIdx.x, wid = tid >> 6, lane = tid & 63;\n"
         << "  const int wm = wid / WN, wn = wid % WN, lmn = lane & 15, lc0 = lane >> 4;\n"
         << "  const int E_v = " << b.pE << ", H_v = " << b.pN << ", I_v = " << b.pK << ";\n"
         << "  const int num_n = (H_v + BN - 1) / BN;\n"
         << "  const int pid = " << pid_map << ";\n"
         << "  int e_idx = 0, pid_acc = 0, rb = 0, re = 0, nt_e = 0;\n"
         << "  for (int e = 0; e < E_v; ++e) {\n"
         << "    int bg = " << b.pOff << "[e], en = " << b.pOff << "[e + 1];\n"
         << "    int nt = (en > bg) ? (((en - bg) + BM - 1) / BM) : 0;\n"
         << "    int et = nt * num_n;\n"
         << "    if (pid < pid_acc + et) { e_idx = e; rb = bg; re = en; nt_e = nt; break; }\n"
         << "    pid_acc += et;\n"
         << "  }\n"
         << "  if (nt_e == 0 || pid >= pid_acc + nt_e * num_n) return;\n"
         << "  const int local_p = pid - pid_acc;\n"
         << "  const int pn = local_p / nt_e, ml = local_p % nt_e;\n"
         << "  const int bm = rb + ml * BM, bn = pn * BN;\n"
         << "  const int total_tok = " << b.pOff << "[E_v], nb_i = I_v >> 7;\n"
         << "  f32x4 acc[TM][TN], blk[TM][TN];\n"
         << "  #pragma unroll\n"
         << "  for (int i = 0; i < TM; ++i) for (int j = 0; j < TN; ++j) acc[i][j] = {};\n"
         << "  const u32x4 rm = tenon_make_rsrc(" << b.pA << ", static_cast<uint32_t>(int64_t(total_tok) * I_v));\n"
         << "  const uint8_t* w2_e = " << b.pW << " + int64_t(e_idx) * H_v * I_v;\n"
         << "  const u32x4 rw = tenon_make_rsrc(w2_e, static_cast<uint32_t>(int64_t(H_v) * I_v));\n"
         << "  const int lc = tid & 7, lr = tid >> 3, kt = I_v >> 7;\n"
         << "  int32_t a_voff[ITA];\n"
         << "  #pragma unroll\n"
         << "  for (int i = 0; i < ITA; ++i) {\n"
         << "    int sr = bm + lr + i * RPS;\n"
         << "    a_voff[i] = (sr < re) ? (sr * I_v + (lc << 4)) : int32_t(0x80000000);\n"
         << "  }\n"
         << "  const int32_t bv0 = (bn + lr) * I_v + (lc << 4), b_step = RPS * I_v;\n"
         << "  const int n_blk = bn >> 7;\n"
         << "  const float* w2_sc_e = " << pWSc << " + (int64_t(e_idx) * (H_v >> 7) + n_blk) * nb_i;\n"
         << "  i32x4 ra[ITA], rb_r[ITB], da0[TM], da1[TM], db0[TN], db1[TN];\n"
         << "  auto lg = [&](int k0) __attribute__((always_inline)) {\n"
         << "    int32_t soff = k0 * 128;\n"
         << "    #pragma unroll\n"
         << "    for (int i = 0; i < ITA; ++i) ra[i] = tenon_raw_buf_load(rm, a_voff[i], soff, " << moe2_x_aux << ");\n"
         << "    #pragma unroll\n"
         << "    for (int i = 0; i < ITB; ++i) rb_r[i] = tenon_raw_buf_load(rw, bv0, soff + i * b_step, " << moe2_w_aux << ");\n"
         << "  };\n"
         << "  auto st = [&]() __attribute__((always_inline)) {\n"
         << "    #pragma unroll\n"
         << "    for (int i = 0; i < ITA; ++i) *reinterpret_cast<i32x4*>(&lds_a[tenon_fp8_swz128(lr + i * RPS, lc)]) = ra[i];\n"
         << "    #pragma unroll\n"
         << "    for (int i = 0; i < ITB; ++i) *reinterpret_cast<i32x4*>(&lds_b[tenon_fp8_swz128(lr + i * RPS, lc)]) = rb_r[i];\n"
         << "  };\n"
         << "  auto rd_half = [&](int half, i32x4* da, i32x4* db) __attribute__((always_inline)) {\n"
         << "    int c = half * 4 + lc0;\n"
         << "    #pragma unroll\n"
         << "    for (int mi = 0; mi < TM; ++mi) da[mi] = *reinterpret_cast<const i32x4*>(&lds_a[tenon_fp8_swz128(wm * (TM * 16) + mi * 16 + lmn, c)]);\n"
         << "    #pragma unroll\n"
         << "    for (int ni = 0; ni < TN; ++ni) db[ni] = *reinterpret_cast<const i32x4*>(&lds_b[tenon_fp8_swz128(wn * (TN * 16) + ni * 16 + lmn, c)]);\n"
         << "  };\n"
         << "  auto mfma_64 = [&](const i32x4* da, const i32x4* db) __attribute__((always_inline)) {\n"
         << "    #pragma unroll\n"
         << "    for (int mi = 0; mi < TM; ++mi) {\n"
         << "      i64x2 av = __builtin_bit_cast(i64x2, da[mi]); long a0 = av[0];\n"
         << "      #pragma unroll\n"
         << "      for (int ni = 0; ni < TN; ++ni) {\n"
         << "        i64x2 bv = __builtin_bit_cast(i64x2, db[ni]);\n"
         << "        blk[mi][ni] = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bv[0], a0, blk[mi][ni], 0, 0, 0);\n"
         << "      }\n"
         << "    }\n"
         << "    #pragma unroll\n"
         << "    for (int mi = 0; mi < TM; ++mi) {\n"
         << "      i64x2 av = __builtin_bit_cast(i64x2, da[mi]); long a1 = av[1];\n"
         << "      #pragma unroll\n"
         << "      for (int ni = 0; ni < TN; ++ni) {\n"
         << "        i64x2 bv = __builtin_bit_cast(i64x2, db[ni]);\n"
         << "        blk[mi][ni] = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bv[1], a1, blk[mi][ni], 0, 0, 0);\n"
         << "      }\n"
         << "    }\n"
         << "  };\n"
         << "  using f32x2 = float __attribute__((ext_vector_type(2)));\n"
         << "  float ms_cur[TM];\n"
         << "  #pragma unroll\n"
         << "  for (int mi = 0; mi < TM; ++mi) {\n"
         << "    int sr = bm + wm * (TM * 16) + mi * 16 + lmn;\n"
         << "    ms_cur[mi] = (sr < re) ? " << pActSc << "[sr] : 0.0f;\n"
         << "  }\n"
         << "  lg(0); st(); __syncthreads();\n"
         << "  rd_half(0, da0, db0);\n"
         << "  if (kt > 1) lg(1);\n"
         << "  auto run_s2_step = [&](int k0, bool do_next, bool do_lg) __attribute__((always_inline)) {\n"
         << "    float ws = w2_sc_e[k0];\n"
         << "    float ms_next[TM];\n"
         << "    if (do_next) {\n"
         << "      #pragma unroll\n"
         << "      for (int mi = 0; mi < TM; ++mi) {\n"
         << "        int sr = bm + wm * (TM * 16) + mi * 16 + lmn;\n"
         << "        ms_next[mi] = (sr < re) ? " << pActSc << "[int64_t(k0 + 1) * total_tok + sr] : 0.0f;\n"
         << "      }\n"
         << "    }\n"
         << "    rd_half(1, da1, db1);\n"
         << "    #pragma unroll\n"
         << "    for (int i = 0; i < TM; ++i) for (int j = 0; j < TN; ++j) blk[i][j] = {};\n"
         << "    mfma_64(da0, db0);\n"
         << (moe2_sched ? "    #pragma unroll\n    for (int _s = 0; _s < (TM + TN); ++_s) { __builtin_amdgcn_sched_group_barrier(0x100, 1, 0); __builtin_amdgcn_sched_group_barrier(0x008, 2, 0); }\n" : "")
         << "    if (do_next) { __syncthreads(); st(); }\n"
         << "    if (do_lg) lg(k0 + 2);\n"
         << "    mfma_64(da1, db1);\n"
         << (moe2_sched ? "    if (do_lg) {\n      #pragma unroll\n      for (int _s = 0; _s < (ITA + ITB); ++_s) { __builtin_amdgcn_sched_group_barrier(0x020, 1, 0); __builtin_amdgcn_sched_group_barrier(0x008, 2, 0); }\n    }\n" : "")
         << "    #pragma unroll\n"
         << "    for (int mi = 0; mi < TM; ++mi) {\n"
         << "      const float ms = ms_cur[mi] * ws;\n"
         << "      const f32x2 ms2{ms, ms};\n"
         << "      #pragma unroll\n"
         << "      for (int ni = 0; ni < TN; ++ni) {\n"
         << "        f32x2* ap = reinterpret_cast<f32x2*>(&acc[mi][ni]);\n"
         << "        const f32x2* bp = reinterpret_cast<const f32x2*>(&blk[mi][ni]);\n"
         << "        ap[0] += bp[0] * ms2; ap[1] += bp[1] * ms2;\n"
         << "      }\n"
         << "    }\n"
         << "    if (do_next) {\n"
         << "      #pragma unroll\n"
         << "      for (int mi = 0; mi < TM; ++mi) ms_cur[mi] = ms_next[mi];\n"
         << "      __syncthreads();\n"
         << "      rd_half(0, da0, db0);\n"
         << "    }\n"
         << "  };\n"
         << "  for (int k0 = 0; k0 < kt - 2; ++k0) { run_s2_step(k0, true, true); }\n"
         << "  if (kt > 1) { run_s2_step(kt - 2, true, false); }\n"
         << "  if (kt > 0) { run_s2_step(kt - 1, false, false); }\n"
         << "  const u32x4 ro_r = tenon_make_rsrc(" << b.pOut << ", static_cast<uint32_t>(int64_t(total_tok) * H_v * 2));\n"
         << "  if (((H_v & 7) == 0) && ((reinterpret_cast<uintptr_t>(" << b.pOut << ") & 15) == 0)) {\n"
         << "    __syncthreads();\n"
         << "    #pragma unroll\n"
         << "    for (int mi = 0; mi < TM; ++mi) {\n"
         << "      int rl = wm * (TM * 16) + mi * 16 + lmn, sr = bm + rl;\n"
         << "      if (sr < re) {\n"
         << (!b.pSortedW.empty() ? ("        float rw_val = " + b.pSortedW + "[sr];\n") : "")
         << "        #pragma unroll\n"
         << "        for (int ni = 0; ni < TN; ++ni) {\n"
         << "          int cl = wn * (TN * 16) + ni * 16 + lc0 * 4;\n"
         << (!b.pSortedW.empty()
                 ? "          uint2 pv{tenon_pack_bf16x2(acc[mi][ni][0] * rw_val, acc[mi][ni][1] * rw_val), tenon_pack_bf16x2(acc[mi][ni][2] * rw_val, acc[mi][ni][3] * rw_val)};\n"
                 : "          uint2 pv{tenon_pack_bf16x2(acc[mi][ni][0], acc[mi][ni][1]), tenon_pack_bf16x2(acc[mi][ni][2], acc[mi][ni][3])};\n")
         << "          *reinterpret_cast<uint2*>(&smem.c[rl * C_STRIDE + cl]) = pv;\n"
         << "        }\n"
         << "      }\n"
         << "    }\n"
         << "    __syncthreads();\n"
         << "    #pragma unroll\n"
         << "    for (int s = 0; s < 4; ++s) {\n"
         << "      int e = tid + s * BX, rl = e >> 4, tc = (e & 15) << 3;\n"
         << "      int sr = bm + rl, gc = bn + tc;\n"
         << "      i32x4 val = *reinterpret_cast<const i32x4*>(&smem.c[rl * C_STRIDE + tc]);\n"
         << "      tenon_raw_buf_store_x4(val, ro_r, (sr < re && gc + 7 < H_v) ? ((int64_t(sr) * H_v + gc) * 2) : int32_t(0x80000000), 0, 0);\n"
         << "    }\n"
         << "  } else {\n"
         << "    #pragma unroll\n"
         << "    for (int mi = 0; mi < TM; ++mi) {\n"
         << "      int sr = bm + wm * (TM * 16) + mi * 16 + lmn;\n"
         << "      if (sr < re) {\n"
         << (!b.pSortedW.empty() ? ("        float rw_val = " + b.pSortedW + "[sr];\n") : "")
         << "        #pragma unroll\n"
         << "        for (int ni = 0; ni < TN; ++ni) {\n"
         << "          int col = bn + wn * (TN * 16) + ni * 16 + lc0 * 4;\n"
         << (!b.pSortedW.empty()
                 ? "          uint32_t p[2] = {uint32_t(f32_to_bf16(acc[mi][ni][0] * rw_val)) | (uint32_t(f32_to_bf16(acc[mi][ni][1] * rw_val)) << 16),\n                           uint32_t(f32_to_bf16(acc[mi][ni][2] * rw_val)) | (uint32_t(f32_to_bf16(acc[mi][ni][3] * rw_val)) << 16)};\n"
                 : "          uint32_t p[2] = {uint32_t(f32_to_bf16(acc[mi][ni][0])) | (uint32_t(f32_to_bf16(acc[mi][ni][1])) << 16),\n                           uint32_t(f32_to_bf16(acc[mi][ni][2])) | (uint32_t(f32_to_bf16(acc[mi][ni][3])) << 16)};\n")
         << "          tenon_raw_buf_store_x2(*reinterpret_cast<const int64_t*>(&p), ro_r, (col + 3 < H_v) ? ((int64_t(sr) * H_v + col) * 2) : int32_t(0x80000000), 0, 0);\n"
         << "        }\n"
         << "      }\n"
         << "    }\n"
         << "  }\n"
         << "}\n";

      TranslateResult tr;
      tr.ok = true;
      tr.hip_source = os.str();
      tr.backend_path = "hip_mlir_moe_fp8_bs_down";
      AmdModuleIR mod_ls = mod;
      mod_ls.schedule.bm = bm_s2;
      mod_ls.schedule.bn = 128;
      mod_ls.schedule.bk = 128;
      mod_ls.schedule.num_waves = waves_s2;
      mod_ls.schedule.block_x = bx_s2;
      mod_ls.schedule.lds_bytes = lds_s2;
      tr.launch_spec = build_launch_spec(mod_ls, spec, tr.backend_path);
      return tr;
    }
  }

  // Non-blockscale FP8 2-stage MoE (eval_fp8_ave_mi300x.py)
  double inv_out_val = 1.0;
  if (swiglu_attr && d_bool(swiglu_attr, "has_inv_out_scale", false))
    inv_out_val = d_f64(swiglu_attr, "inv_out_scale", 1.0);
  else if (auto ce = mod.constexpr_floats.find("INV_OUT_SCALE"); ce != mod.constexpr_floats.end())
    inv_out_val = ce->second;

  const int64_t bm = 128;
  const int64_t bn = swiglu ? ((sc.bn >= 128) ? 128 : 64) : 128;
  const int64_t wm_n = (bn == 64) ? 4 : 2;
  const int64_t wn_n = (bn == 64) ? 1 : 2;
  const int64_t tm = (bm / wm_n) / 16;
  const int64_t tn = (bn / wn_n) / 16;
  const int64_t b_steps = (bn * 8) / 256;
  const int64_t min_occ = (swiglu && bn == 128) ? 1 : 2;

  os << "extern \"C\" __global__ __launch_bounds__(256, " << min_occ << ") void "
     << mod.kernel_name << "(" << hip_param_decl(mod) << ") {\n"
     << "  constexpr int BM = 128, BN = " << bn << ", BK = 128;\n"
     << "  constexpr int WM_N = " << wm_n << ", WN_N = " << wn_n
     << ", TM = " << tm << ", TN = " << tn << ", B_STEPS = " << b_steps << ";\n"
     << "  __shared__ alignas(16) uint8_t lds_a[128 * 128];\n"
     << "  __shared__ alignas(16) uint8_t lds_b[BN * 128];\n"
     << (swiglu ? "  __shared__ alignas(16) uint8_t lds_b2[BN * 128];\n" : "")
     << "  const int tid = threadIdx.x, wid = tid >> 6, lane = tid & 63;\n"
     << "  const int wm = wid / WN_N, wn = wid % WN_N;\n"
     << "  const int num_pid_n = (" << b.pN << " + BN - 1) / BN;\n"
     << "  const int raw_pid = int(blockIdx.y) * int(gridDim.x) + int(blockIdx.x);\n"
     << "  const int total_pids = int(gridDim.x) * int(gridDim.y);\n"
     << "  const int pid = "
     << ((spec.xcd_count > 1 && sc.use_xcd_swizzle)
             ? "tenon_xcd_remap(raw_pid, total_pids)"
             : "raw_pid")
     << ";\n"
     << "  const int m_tile_idx = pid / num_pid_n, pid_n = pid - m_tile_idx * num_pid_n;\n"
     << "  int e_idx = -1, tile_acc = 0, row_beg = 0, row_end = 0;\n"
     << "  for (int e = 0; e < " << b.pE << "; ++e) {\n"
     << "    int rb = " << b.pOff << "[e], re = " << b.pOff << "[e + 1];\n"
     << "    int nt = (re > rb) ? (((re - rb) + BM - 1) / BM) : 0;\n"
     << "    if (m_tile_idx < tile_acc + nt) { e_idx = e; row_beg = rb; row_end = re; break; }\n"
     << "    tile_acc += nt;\n"
     << "  }\n"
     << "  if (e_idx < 0 || pid_n >= num_pid_n) return;\n"
     << "  const int bm = row_beg + (m_tile_idx - tile_acc) * BM, bn = pid_n * BN;\n"
     << "  const float xs = " << (!pInSc.empty() ? (pInSc + "[0]") : "1.0f") << ";\n"
     << "  const float ws = " << (!pWSc.empty() ? (pWSc + "[e_idx]") : "1.0f") << ";\n"
     << "  const float sc_ew = xs * ws;\n"
     << "  const int K_v = " << b.pK << ", N_v = " << b.pN << ";\n"
     << "  const uint8_t* __restrict__ w_e = " << b.pW << " + int64_t(e_idx) * "
     << ((swiglu && b.pW3.empty()) ? "2LL * " : "") << "int64_t(N_v) * K_v;\n"
     << (!b.pW3.empty() ? ("  const uint8_t* __restrict__ w3_e = " + b.pW3 + " + int64_t(e_idx) * int64_t(N_v) * K_v;\n") : "")
     << "  const int lmn = lane & 15, grp4 = lane >> 4;\n"
     << "  f32x4 acc0[TM][TN];\n"
     << (swiglu ? "  f32x4 acc1[TM][TN];\n" : "")
     << "  #pragma unroll\n"
     << "  for (int i = 0; i < TM; ++i) for (int j = 0; j < TN; ++j) { acc0[i][j] = {};"
     << (swiglu ? " acc1[i][j] = {};" : "") << " }\n"
     << "  const bool fast_fp8 = ((K_v & 127) == 0) && (((reinterpret_cast<uintptr_t>(" << b.pA << ") | reinterpret_cast<uintptr_t>(" << b.pW << ")) & 15) == 0)"
     << " && (int64_t(" << b.pOff << "[" << b.pE << "]) * K_v < (1LL << 31)) && ("
     << ((swiglu && b.pW3.empty()) ? "2LL * " : "") << "int64_t(N_v) * K_v < (1LL << 31));\n"
     << "  if (fast_fp8) {\n"
     << "    const int ld_c = tid & 7, ld_r0 = tid >> 3;\n"
     << "    const u32x4 rsrc_a = tenon_make_rsrc(" << b.pA << ", static_cast<uint32_t>(int64_t(" << b.pOff << "[" << b.pE << "]) * K_v));\n"
     << "    const u32x4 rsrc_w = tenon_make_rsrc(w_e, static_cast<uint32_t>("
     << ((swiglu && b.pW3.empty()) ? "2LL * " : "") << "int64_t(N_v) * K_v));\n"
     << (!b.pW3.empty() ? "    const u32x4 rsrc_w3 = tenon_make_rsrc(w3_e, static_cast<uint32_t>(int64_t(N_v) * K_v));\n" : "")
     << "    int32_t a_voff[4], b_voff[B_STEPS];\n"
     << "    #pragma unroll\n"
     << "    for (int i = 0; i < 4; ++i) {\n"
     << "      int r = bm + ld_r0 + i * 32;\n"
     << "      a_voff[i] = (r < row_end) ? (r * K_v + (ld_c << 4)) : int32_t(0x80000000);\n"
     << "    }\n"
     << "    #pragma unroll\n"
     << "    for (int i = 0; i < B_STEPS; ++i) {\n"
     << "      int r = bn + ld_r0 + i * 32;\n"
     << "      b_voff[i] = (r < N_v) ? (r * K_v + (ld_c << 4)) : int32_t(0x80000000);\n"
     << "    }\n"
     << ((swiglu && b.pW3.empty()) ? "    const int32_t w_up_off = int32_t(N_v) * K_v;\n" : "")
     << "    i32x4 ra[4], rb[B_STEPS]" << (swiglu ? ", rb2[B_STEPS]" : "") << ";\n"
     << "    const int num_kt = K_v >> 7;\n"
     << "    const int k_stag = (num_kt > 1) ? ((m_tile_idx ^ pid_n) % num_kt) : 0;\n"
     << "    auto load_g = [&](int kt) __attribute__((always_inline)) {\n"
     << "      int32_t soff = kt * 128;\n"
     << "      #pragma unroll\n"
     << "      for (int i = 0; i < 4; ++i) ra[i] = tenon_raw_buf_load(rsrc_a, a_voff[i], soff, 1);\n"
     << "      #pragma unroll\n"
     << "      for (int i = 0; i < B_STEPS; ++i) rb[i] = tenon_raw_buf_load(rsrc_w, b_voff[i], soff, 1);\n";
  if (swiglu) {
    if (b.pW3.empty()) {
      os << "      #pragma unroll\n"
         << "      for (int i = 0; i < B_STEPS; ++i) rb2[i] = tenon_raw_buf_load(rsrc_w, (b_voff[i] >= 0) ? (b_voff[i] + w_up_off) : b_voff[i], soff, 1);\n";
    } else {
      os << "      #pragma unroll\n"
         << "      for (int i = 0; i < B_STEPS; ++i) rb2[i] = tenon_raw_buf_load(rsrc_w3, b_voff[i], soff, 1);\n";
    }
  }
  os << "    };\n"
     << "    auto store_l = [&]() __attribute__((always_inline)) {\n"
     << "      #pragma unroll\n"
     << "      for (int i = 0; i < 4; ++i) *reinterpret_cast<i32x4*>(&lds_a[tenon_fp8_swz128(ld_r0 + i * 32, ld_c)]) = ra[i];\n"
     << "      #pragma unroll\n"
     << "      for (int i = 0; i < B_STEPS; ++i) *reinterpret_cast<i32x4*>(&lds_b[tenon_fp8_swz128(ld_r0 + i * 32, ld_c)]) = rb[i];\n"
     << (swiglu ? "      #pragma unroll\n      for (int i = 0; i < B_STEPS; ++i) *reinterpret_cast<i32x4*>(&lds_b2[tenon_fp8_swz128(ld_r0 + i * 32, ld_c)]) = rb2[i];\n" : "")
     << "    };\n"
     << "    auto comp_with_load = [&](bool do_load, int next_kt) __attribute__((always_inline)) {\n"
     << "      long fa[2][TM], fb[2][TN]" << (swiglu ? ", fb2[2][TN]" : "") << ";\n"
     << "      auto ld_frag = [&](int buf, int kt32) __attribute__((always_inline)) {\n"
     << "        int cb = kt32 * 2 + (grp4 >> 1), half8 = (grp4 & 1) << 3;\n"
     << "        #pragma unroll\n"
     << "        for (int i = 0; i < TM; ++i) fa[buf][i] = *reinterpret_cast<const long*>(&lds_a[tenon_fp8_swz128(wm * (TM * 16) + i * 16 + lmn, cb) + half8]);\n"
     << "        #pragma unroll\n"
     << "        for (int j = 0; j < TN; ++j) fb[buf][j] = *reinterpret_cast<const long*>(&lds_b[tenon_fp8_swz128(wn * (TN * 16) + j * 16 + lmn, cb) + half8]);\n"
     << (swiglu ? "        #pragma unroll\n        for (int j = 0; j < TN; ++j) fb2[buf][j] = *reinterpret_cast<const long*>(&lds_b2[tenon_fp8_swz128(wn * (TN * 16) + j * 16 + lmn, cb) + half8]);\n" : "")
     << "      };\n"
     << "      ld_frag(0, 0);\n"
     << "      if (do_load) load_g(next_kt);\n"
     << "      #pragma unroll\n"
     << "      for (int kt32 = 0; kt32 < 4; ++kt32) {\n"
     << "        const int c = kt32 & 1;\n"
     << "        if (kt32 + 1 < 4) ld_frag(c ^ 1, kt32 + 1);\n"
     << "        #pragma unroll\n"
     << "        for (int i = 0; i < TM; ++i)\n"
     << "          #pragma unroll\n"
     << "          for (int j = 0; j < TN; ++j) {\n"
     << "            acc0[i][j] = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fb[c][j], fa[c][i], acc0[i][j], 0, 0, 0);\n"
     << (swiglu ? "            acc1[i][j] = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(fb2[c][j], fa[c][i], acc1[i][j], 0, 0, 0);\n" : "")
     << "          }\n"
     << "        if (do_load && kt32 < 2) {\n"
     << "          __builtin_amdgcn_sched_group_barrier(0x020, 4, 0);\n"
     << "          __builtin_amdgcn_sched_group_barrier(0x100, 4, 0);\n"
     << "          __builtin_amdgcn_sched_group_barrier(0x008, " << (swiglu ? "TM * TN" : "(TM * TN) / 2") << ", 0);\n"
     << "        }\n"
     << "      }\n"
     << "    };\n"
     << "    if (num_kt > 0) {\n"
     << "      load_g(k_stag); store_l(); __syncthreads();\n"
     << "      for (int step = 1; step < num_kt; ++step) {\n"
     << "        int kt = k_stag + step; if (kt >= num_kt) kt -= num_kt;\n"
     << "        comp_with_load(true, kt); __syncthreads(); store_l(); __syncthreads();\n"
     << "      }\n"
     << "      comp_with_load(false, 0);\n"
     << "    }\n"
     << "  } else {\n"
     << "    for (int k0 = 0; k0 < K_v; k0 += 128) {\n"
     << "      for (int idx = tid; idx < 128 * 128; idx += 256) {\n"
     << "        int r = idx >> 7, c = idx & 127;\n"
     << "        lds_a[tenon_fp8_swz128(r, c >> 4) + (c & 15)] = (bm + r < row_end && k0 + c < K_v) ? " << b.pA << "[int64_t(bm + r) * K_v + k0 + c] : 0;\n"
     << "      }\n"
     << "      for (int idx = tid; idx < BN * 128; idx += 256) {\n"
     << "        int r = idx >> 7, c = idx & 127;\n"
     << "        lds_b[tenon_fp8_swz128(r, c >> 4) + (c & 15)] = (bn + r < N_v && k0 + c < K_v) ? w_e[int64_t(bn + r) * K_v + k0 + c] : 0;\n"
     << (swiglu ? (b.pW3.empty() ? "        lds_b2[tenon_fp8_swz128(r, c >> 4) + (c & 15)] = (bn + r < N_v && k0 + c < K_v) ? w_e[int64_t(bn + r + N_v) * K_v + k0 + c] : 0;\n" : "        lds_b2[tenon_fp8_swz128(r, c >> 4) + (c & 15)] = (bn + r < N_v && k0 + c < K_v) ? w3_e[int64_t(bn + r) * K_v + k0 + c] : 0;\n") : "")
     << "      }\n"
     << "      __syncthreads();\n"
     << "      #pragma unroll\n"
     << "      for (int kt32 = 0; kt32 < 4; ++kt32) {\n"
     << "        int cb = kt32 * 2 + (grp4 >> 1), half8 = (grp4 & 1) << 3;\n"
     << "        #pragma unroll\n"
     << "        for (int i = 0; i < TM; ++i) {\n"
     << "          long va = *reinterpret_cast<const long*>(&lds_a[tenon_fp8_swz128(wm * (TM * 16) + i * 16 + lmn, cb) + half8]);\n"
     << "          #pragma unroll\n"
     << "          for (int j = 0; j < TN; ++j) {\n"
     << "            long vb = *reinterpret_cast<const long*>(&lds_b[tenon_fp8_swz128(wn * (TN * 16) + j * 16 + lmn, cb) + half8]);\n"
     << "            acc0[i][j] = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(vb, va, acc0[i][j], 0, 0, 0);\n"
     << (swiglu ? "            long vb2 = *reinterpret_cast<const long*>(&lds_b2[tenon_fp8_swz128(wn * (TN * 16) + j * 16 + lmn, cb) + half8]);\n            acc1[i][j] = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(vb2, va, acc1[i][j], 0, 0, 0);\n" : "")
     << "          }\n"
     << "        }\n"
     << "      }\n"
     << "      __syncthreads();\n"
     << "    }\n"
     << "  }\n";

  if (swiglu) {
    os << "  const float inv_out_sc = " << hip_float_lit(inv_out_val) << ";\n"
       << "  #pragma unroll\n"
       << "  for (int i = 0; i < TM; ++i)\n"
       << "    #pragma unroll\n"
       << "    for (int j = 0; j < TN; ++j) {\n"
       << "      f32x4 res;\n"
       << "      #pragma unroll\n"
       << "      for (int k = 0; k < 4; ++k) {\n"
       << "        float g = acc0[i][j][k] * sc_ew, u = acc1[i][j][k] * sc_ew;\n"
       << "        float sig = __builtin_amdgcn_rcpf(1.0f + __builtin_amdgcn_exp2f(-g * 1.4426950408889634f));\n"
       << "        res[k] = (g * sig) * u;\n"
       << "      }\n"
       << "      tenon_fp8_store_coal(res, inv_out_sc, reinterpret_cast<"
       << ((b.out_dt == ScalarDType::FP8E4M3) ? "uint8_t" : "uint16_t") << "*>(" << b.pOut
       << "), bm + wm * (TM * 16) + i * 16 + lmn, row_end, bn + wn * (TN * 16) + j * 16 + grp4 * 4, N_v, N_v);\n"
       << "    }\n";
  } else {
    os << "  #pragma unroll\n"
       << "  for (int i = 0; i < TM; ++i)\n"
       << "    #pragma unroll\n"
       << "    for (int j = 0; j < TN; ++j)\n"
       << "      tenon_fp8_store_coal(acc0[i][j], sc_ew, reinterpret_cast<"
       << ((b.out_dt == ScalarDType::FP8E4M3) ? "uint8_t" : "uint16_t") << "*>(" << b.pOut
       << "), bm + wm * (TM * 16) + i * 16 + lmn, row_end, bn + wn * (TN * 16) + j * 16 + grp4 * 4, N_v, N_v);\n";
  }
  os << "}\n";

  TranslateResult tr;
  tr.ok = true;
  tr.hip_source = os.str();
  tr.backend_path = swiglu ? "hip_mlir_moe_fp8_swiglu" : "hip_mlir_moe_fp8_down";
  AmdModuleIR mod_ls = mod;
  mod_ls.schedule.bm = bm;
  mod_ls.schedule.bn = bn;
  mod_ls.schedule.bk = 128;
  mod_ls.schedule.num_waves = 4;
  mod_ls.schedule.block_x = 256;
  mod_ls.schedule.lds_bytes = (128 + (swiglu ? 2 : 1) * bn) * 128;
  tr.launch_spec = build_launch_spec(mod_ls, spec, tr.backend_path);
  return tr;
}

// ---------------------------------------------------------------------------
// 2. FP16/BF16 Grouped GEMM & SwiGLU KP2 + General Structural Fallback
// ---------------------------------------------------------------------------

void emit_expert_dispatch_and_pointers(std::ostringstream &os,
                                       const AmdModuleIR &mod,
                                       const MoePlanBindings &b,
                                       const AmdTargetSpec &spec,
                                       int64_t bm, int64_t bn,
                                       bool swiglu) {
  const auto &sc = mod.schedule;
  os << "  const int n_tiles = (" << b.pN << " + BN - 1) / BN;\n"
     << "  constexpr int GROUP_M = " << std::max<int64_t>(1, sc.xcd_group_m) << ";\n"
     << "  const int num_pid_n = (gridDim.y > 1) ? int(gridDim.y) : n_tiles;\n"
     << "  const int num_pid_m = (gridDim.y > 1) ? int(gridDim.x) : (int(gridDim.x) / max(1, num_pid_n));\n"
     << "  const int raw_pid = (gridDim.y > 1) ? (int(blockIdx.y) * num_pid_m + int(blockIdx.x)) : int(blockIdx.x);\n"
     << "  const int pid = "
     << (sc.use_xcd_swizzle && spec.xcd_count > 1
             ? "tenon_xcd_remap(raw_pid, num_pid_m * num_pid_n)"
             : "raw_pid")
     << ";\n"
     << "  const int num_pid_in_group = GROUP_M * num_pid_n;\n"
     << "  const int group_id = pid / num_pid_in_group, first_pid_m = group_id * GROUP_M;\n"
     << "  const int group_size_m = min(num_pid_m - first_pid_m, GROUP_M);\n"
     << "  const int tile_m_global = first_pid_m + (pid % group_size_m);\n"
     << "  const int pid_n = (pid % num_pid_in_group) / group_size_m;\n"
     << "  int exp_id = -1, m0_local = 0, tok_start = 0, tok_end = 0, acc_tiles = 0;\n"
     << "  for (int e = 0; e < " << b.pE << "; ++e) {\n"
     << "    int s = " << b.pOff << "[e], en = " << b.pOff << "[e + 1];\n"
     << "    int mt = (en > s) ? ((en - s + BM - 1) / BM) : 0;\n"
     << "    if (tile_m_global < acc_tiles + mt) {\n"
     << "      exp_id = e; m0_local = (tile_m_global - acc_tiles) * BM; tok_start = s; tok_end = en; break;\n"
     << "    }\n"
     << "    acc_tiles += mt;\n"
     << "  }\n"
     << "  if (pid_n >= n_tiles || exp_id < 0 || " << b.pK << " <= 0) return;\n"
     << "  const int m_len = tok_end - tok_start, n0 = pid_n * BN;\n";
  (void)bm;
  (void)bn;
  (void)swiglu;
}

TranslateResult emit_fp16_kp2_grouped_gemm(const AmdModuleIR &mod,
                                           const MoePlanBindings &b,
                                           DictionaryAttr plan,
                                           const AmdTargetSpec &spec) {
  const auto &sc = mod.schedule;
  const bool is_bf16 = (b.a_dt == ScalarDType::BF16 || sc.dtype == "bf16");
  const bool trans_b = d_bool(plan, "trans_b", true);
  const std::string ctype = is_bf16 ? "uint16_t" : "_Float16";
  const std::string v8_t = is_bf16 ? "i16x8" : "f16x8";
  const std::string v4_t = is_bf16 ? "i16x4" : "f16x4";
  const std::string mfma_fn = is_bf16
      ? "__builtin_amdgcn_mfma_f32_16x16x16bf16_1k"
      : "__builtin_amdgcn_mfma_f32_16x16x16f16";

  const int64_t bm_g = (sc.bm == 64) ? 64 : 128;
  const int64_t tm_g = bm_g / 32;
  const int64_t wm_row_span = bm_g / 2;

  std::string sxm = !b.sXm.empty() ? b.sXm : b.pK;
  std::string sxk = !b.sXk.empty() ? b.sXk : "1";
  std::string swe = !b.sWe.empty() ? b.sWe : ("int64_t(" + b.pN + ") * " + b.pK);
  std::string swn = !b.sWn.empty() ? b.sWn : (trans_b ? b.pK : "1");
  std::string swk = !b.sWk.empty() ? b.sWk : (trans_b ? "1" : b.pN);
  std::string sym = !b.sYm.empty() ? b.sYm : b.pN;
  std::string syn = !b.sYn.empty() ? b.sYn : "1";

  std::ostringstream os;
  os << hip_kernel_preamble(mod, spec);
  os << "extern \"C\" __global__ __launch_bounds__(256, 2) void "
     << mod.kernel_name << "(" << hip_param_decl(mod) << ") {\n"
     << "  constexpr int BM = " << bm_g << ", BN = 128, BK = 64, TM = " << tm_g << ";\n"
     << "  __shared__ alignas(16) " << ctype << " lds_a[" << (bm_g * 64) << "];\n"
     << "  __shared__ alignas(16) " << ctype << " lds_b[128 * 64];\n"
     << "  const int tid = threadIdx.x, wid = tid >> 6, lane = tid & 63;\n"
     << "  const int wm = wid >> 1, wn = wid & 1;\n";
  emit_expert_dispatch_and_pointers(os, mod, b, spec, bm_g, 128, false);
  os << "  const int64_t w_stride_e = int64_t(" << swe << ");\n"
     << "  const " << ctype << "* a_exp = " << b.pA << " + int64_t(tok_start) * " << sxm << ";\n"
     << "  const " << ctype << "* w_gate = " << b.pW << " + int64_t(exp_id) * w_stride_e;\n"
     << "  " << ctype << "* out_exp = " << b.pOut << " + int64_t(tok_start) * " << sym << ";\n"
     << "  const bool contig_fast = " << (trans_b ? "true" : "false");
  if (b.has_custom_strides) {
    os << " && (" << sxm << " == " << b.pK << ") && (" << sxk << " == 1)"
       << " && (" << swn << " == " << b.pK << ") && (" << swk << " == 1)"
       << " && (" << sym << " == " << b.pN << ") && (" << syn << " == 1)"
       << " && (w_stride_e == int64_t(" << b.pN << ") * " << b.pK << ")";
  }
  os << ";\n"
     << "  const bool fast_kp2 = contig_fast && ((" << b.pK << " & 63) == 0) && (" << b.pK << " >= 128) && ((" << b.pN << " & 3) == 0)"
     << " && (((reinterpret_cast<uintptr_t>(a_exp) | reinterpret_cast<uintptr_t>(w_gate)) & 15) == 0)"
     << " && ((reinterpret_cast<uintptr_t>(out_exp) & 7) == 0)"
     << " && (int64_t(m_len) * " << b.pK << " * 2 < (1LL << 31))"
     << " && (int64_t(" << b.pN << " + 128) * " << b.pK << " * 2 < (1LL << 31))"
     << " && (int64_t(m_len) * " << b.pN << " * 2 < (1LL << 31));\n"
     << "  f32x4 acc[TM][4];\n"
     << "  #pragma unroll\n"
     << "  for (int i = 0; i < TM; ++i) for (int j = 0; j < 4; ++j) acc[i][j] = {0.0f, 0.0f, 0.0f, 0.0f};\n"
     << "  if (fast_kp2) {\n"
     << "    const int ld_c = tid & 7, ld_r0 = tid >> 3;\n"
     << "    const int lmn = lane & 15, lc0 = lane >> 4;\n"
     << "    i32x4 ra[TM], rb[4], da0[TM], da1[TM], db0[4], db1[4];\n"
     << "    const u32x4 rsrc_a = tenon_make_rsrc(a_exp, static_cast<uint32_t>(int64_t(m_len) * " << b.pK << " * 2));\n"
     << "    const u32x4 rsrc_b = tenon_make_rsrc(w_gate, static_cast<uint32_t>(int64_t(" << b.pN << ") * " << b.pK << " * 2));\n"
     << "    int32_t a_voff[TM], b_voff[4];\n"
     << "    #pragma unroll\n"
     << "    for (int i = 0; i < TM; ++i) {\n"
     << "      int mr = m0_local + ld_r0 + i * 32;\n"
     << "      a_voff[i] = (mr < m_len) ? ((mr * " << b.pK << " + ld_c * 8) * 2) : int32_t(0x80000000);\n"
     << "    }\n"
     << "    #pragma unroll\n"
     << "    for (int i = 0; i < 4; ++i) {\n"
     << "      int nr = n0 + ld_r0 + i * 32;\n"
     << "      b_voff[i] = (nr < " << b.pN << ") ? ((nr * " << b.pK << " + ld_c * 8) * 2) : int32_t(0x80000000);\n"
     << "    }\n"
     << "    const int k_total = " << b.pK << " / 64;\n"
     << "    const int k_stagger = "
     << (sc.use_stagger_k && spec.arch == AmdArch::Gfx942
             ? "((raw_pid & 7) * 4) % k_total"
             : "0")
     << ";\n"
     << "    auto load_g = [&](int kt) __attribute__((always_inline)) {\n"
     << "      int kr = kt; if (kr >= k_total) kr -= k_total;\n"
     << "      int32_t soff = kr * 128;\n"
     << "      #pragma unroll\n"
     << "      for (int i = 0; i < TM; ++i) ra[i] = tenon_raw_buf_load(rsrc_a, a_voff[i], soff, " << (spec.arch == AmdArch::Gfx942 ? 1 : 0) << ");\n"
     << "      #pragma unroll\n"
     << "      for (int i = 0; i < 4; ++i) rb[i] = tenon_raw_buf_load(rsrc_b, b_voff[i], soff, " << (spec.arch == AmdArch::Gfx942 ? 1 : 0) << ");\n"
     << "    };\n"
     << "    auto store_lds = [&]() __attribute__((always_inline)) {\n"
     << "      #pragma unroll\n"
     << "      for (int i = 0; i < TM; ++i) *reinterpret_cast<i32x4*>(&lds_a[tenon_kp2_lds_off(ld_r0 + i * 32, ld_c)]) = ra[i];\n"
     << "      #pragma unroll\n"
     << "      for (int i = 0; i < 4; ++i) *reinterpret_cast<i32x4*>(&lds_b[tenon_kp2_lds_off(ld_r0 + i * 32, ld_c)]) = rb[i];\n"
     << "    };\n"
     << "    auto rd_half = [&](int half, i32x4* da, i32x4* db) __attribute__((always_inline)) {\n"
     << "      int c = half * 4 + lc0;\n"
     << "      #pragma unroll\n"
     << "      for (int mi = 0; mi < TM; ++mi) da[mi] = *reinterpret_cast<const i32x4*>(&lds_a[tenon_kp2_lds_off(wm * " << wm_row_span << " + mi * 16 + lmn, c)]);\n"
     << "      #pragma unroll\n"
     << "      for (int ni = 0; ni < 4; ++ni) db[ni] = *reinterpret_cast<const i32x4*>(&lds_b[tenon_kp2_lds_off(wn * 64 + ni * 16 + lmn, c)]);\n"
     << "    };\n"
     << "    auto mfma_32 = [&](const i32x4* da, const i32x4* db) __attribute__((always_inline)) {\n"
     << "      #pragma unroll\n"
     << "      for (int mi = 0; mi < TM; ++mi) {\n"
     << "        " << v8_t << " av = __builtin_bit_cast(" << v8_t << ", da[mi]);\n"
     << "        " << v4_t << " a0 = {av[0], av[1], av[2], av[3]};\n"
     << "        #pragma unroll\n"
     << "        for (int ni = 0; ni < 4; ++ni) {\n"
     << "          " << v8_t << " bv = __builtin_bit_cast(" << v8_t << ", db[ni]);\n"
     << "          " << v4_t << " b0 = {bv[0], bv[1], bv[2], bv[3]};\n"
     << "          acc[mi][ni] = " << mfma_fn << "(b0, a0, acc[mi][ni], 0, 0, 0);\n"
     << "        }\n"
     << "      }\n"
     << "      #pragma unroll\n"
     << "      for (int mi = 0; mi < TM; ++mi) {\n"
     << "        " << v8_t << " av = __builtin_bit_cast(" << v8_t << ", da[mi]);\n"
     << "        " << v4_t << " a1 = {av[4], av[5], av[6], av[7]};\n"
     << "        #pragma unroll\n"
     << "        for (int ni = 0; ni < 4; ++ni) {\n"
     << "          " << v8_t << " bv = __builtin_bit_cast(" << v8_t << ", db[ni]);\n"
     << "          " << v4_t << " b1 = {bv[4], bv[5], bv[6], bv[7]};\n"
     << "          acc[mi][ni] = " << mfma_fn << "(b1, a1, acc[mi][ni], 0, 0, 0);\n"
     << "        }\n"
     << "      }\n"
     << "    };\n"
     << "    load_g(k_stagger); store_lds(); __syncthreads();\n"
     << "    rd_half(0, da0, db0); load_g(k_stagger + 1);\n"
     << "    int k_idx = 0;\n"
     << "    for (; k_idx < k_total - 3; k_idx += 2) {\n"
     << "      rd_half(1, da1, db1); mfma_32(da0, db0); __syncthreads(); store_lds(); load_g(k_stagger + k_idx + 2); __syncthreads(); rd_half(0, da0, db0); mfma_32(da1, db1); tenon_kp2_hot_sched();\n"
     << "      rd_half(1, da1, db1); mfma_32(da0, db0); __syncthreads(); store_lds(); load_g(k_stagger + k_idx + 3); __syncthreads(); rd_half(0, da0, db0); mfma_32(da1, db1); tenon_kp2_hot_sched();\n"
     << "    }\n"
     << "    for (; k_idx < k_total - 1; ++k_idx) {\n"
     << "      rd_half(1, da1, db1); mfma_32(da0, db0); __syncthreads(); store_lds();\n"
     << "      if (k_idx + 2 < k_total) load_g(k_stagger + k_idx + 2);\n"
     << "      __syncthreads(); rd_half(0, da0, db0); mfma_32(da1, db1);\n"
     << "    }\n"
     << "    rd_half(1, da1, db1); mfma_32(da0, db0); mfma_32(da1, db1);\n"
     << "    const u32x4 rsrc_y = tenon_make_rsrc(out_exp, static_cast<uint32_t>(int64_t(m_len) * " << b.pN << " * 2));\n"
     << "    const int m_off = lane & 15, n_grp = (lane >> 4) * 4;\n"
     << "    if (((" << b.pN << " & 7) == 0) && ((reinterpret_cast<uintptr_t>(out_exp) & 15) == 0)) {\n"
     << "      __syncthreads();\n"
     << "      " << ctype << "* lds_half = (wm == 0) ? lds_a : lds_b;\n"
     << "      #pragma unroll\n"
     << "      for (int mi = 0; mi < TM; ++mi) {\n"
     << "        int r_l = mi * 16 + m_off;\n"
     << "        #pragma unroll\n"
     << "        for (int ni = 0; ni < 4; ++ni) {\n"
     << "          int col_l = wn * 64 + ni * 16 + n_grp;\n";
  if (is_bf16) {
    os << "          uint16_t ov[4];\n"
       << "          #pragma unroll\n"
       << "          for (int i = 0; i < 4; ++i) ov[i] = f32_to_bf16(acc[mi][ni][i]);\n"
       << "          *reinterpret_cast<int64_t*>(&lds_half[r_l * 128 + (col_l ^ ((r_l & 7) << 3))]) = *reinterpret_cast<const int64_t*>(ov);\n";
  } else {
    os << "          f16x4 ov = {_Float16(acc[mi][ni][0]), _Float16(acc[mi][ni][1]), _Float16(acc[mi][ni][2]), _Float16(acc[mi][ni][3])};\n"
       << "          *reinterpret_cast<int64_t*>(&lds_half[r_l * 128 + (col_l ^ ((r_l & 7) << 3))]) = __builtin_bit_cast(int64_t, ov);\n";
  }
  os << "        }\n"
     << "      }\n"
     << "      __syncthreads();\n"
     << "      const int tr = tid >> 4, tc = (tid & 15) * 8, gcol = n0 + tc;\n"
     << "      const bool cok = (gcol + 7 < " << b.pN << ");\n"
     << "      #pragma unroll\n"
     << "      for (int st = 0; st < TM; ++st) {\n"
     << "        int r_l = tr + st * 16, swz = tc ^ ((r_l & 7) << 3);\n"
     << "        int gr0 = m0_local + r_l, gr1 = gr0 + " << wm_row_span << ";\n"
     << "        i32x4 va = *reinterpret_cast<const i32x4*>(&lds_a[r_l * 128 + swz]);\n"
     << "        i32x4 vb = *reinterpret_cast<const i32x4*>(&lds_b[r_l * 128 + swz]);\n"
     << "        int32_t va_off = (cok && gr0 < m_len) ? ((gr0 * " << b.pN << " + gcol) * 2) : int32_t(0x80000000);\n"
     << "        int32_t vb_off = (cok && gr1 < m_len) ? ((gr1 * " << b.pN << " + gcol) * 2) : int32_t(0x80000000);\n"
     << "        tenon_raw_buf_store_x4(va, rsrc_y, va_off, 0, 2);\n"
     << "        tenon_raw_buf_store_x4(vb, rsrc_y, vb_off, 0, 2);\n"
     << "      }\n"
     << "    } else {\n"
     << "      #pragma unroll\n"
     << "      for (int mi = 0; mi < TM; ++mi) {\n"
     << "        int c_row = m0_local + wm * " << wm_row_span << " + mi * 16 + m_off;\n"
     << "        int32_t row_off = (c_row < m_len) ? (c_row * " << b.pN << " * 2) : int32_t(0x80000000);\n"
     << "        #pragma unroll\n"
     << "        for (int ni = 0; ni < 4; ++ni) {\n"
     << "          int c_col = n0 + wn * 64 + ni * 16 + n_grp;\n"
     << "          int32_t voff = (c_col + 3 < " << b.pN << ") ? (row_off + c_col * 2) : int32_t(0x80000000);\n";
  if (is_bf16) {
    os << "          uint16_t ov[4];\n"
       << "          #pragma unroll\n"
       << "          for (int i = 0; i < 4; ++i) ov[i] = f32_to_bf16(acc[mi][ni][i]);\n"
       << "          tenon_raw_buf_store_x2(*reinterpret_cast<const int64_t*>(ov), rsrc_y, voff, 0, 2);\n";
  } else {
    os << "          f16x4 ov = {_Float16(acc[mi][ni][0]), _Float16(acc[mi][ni][1]), _Float16(acc[mi][ni][2]), _Float16(acc[mi][ni][3])};\n"
       << "          tenon_raw_buf_store_x2(__builtin_bit_cast(int64_t, ov), rsrc_y, voff, 0, 2);\n";
  }
  os << "        }\n"
     << "      }\n"
     << "    }\n"
     << "    return;\n"
     << "  }\n"
     << "  const int lane_rc = lane & 15, lane_k = (lane >> 4) * 4;\n"
     << "  for (int k0 = 0; k0 < " << b.pK << "; k0 += BK) {\n"
     << "    #pragma nounroll\n"
     << "    for (int idx = tid; idx < BM * BK; idx += 256) {\n"
     << "      int r = idx / BK, c = idx % BK, mr = m0_local + r, kc = k0 + c;\n"
     << "      lds_a[tenon_kp2_lds_off(r, c >> 3) + (c & 7)] = (mr < m_len && kc < " << b.pK << ") ? a_exp[int64_t(mr) * " << sxm << " + int64_t(kc) * " << sxk << "] : " << ctype << "(0);\n"
     << "      asm volatile(\"s_waitcnt lgkmcnt(0)\" ::: \"memory\");\n"
     << "    }\n"
     << "    #pragma nounroll\n"
     << "    for (int idx = tid; idx < BN * BK; idx += 256) {\n"
     << "      int r = idx / BK, c = idx % BK, gn = n0 + r, kc = k0 + c;\n"
     << "      lds_b[tenon_kp2_lds_off(r, c >> 3) + (c & 7)] = (gn < " << b.pN << " && kc < " << b.pK << ") ? w_gate[int64_t(gn) * " << swn << " + int64_t(kc) * " << swk << "] : " << ctype << "(0);\n"
     << "      asm volatile(\"s_waitcnt lgkmcnt(0)\" ::: \"memory\");\n"
     << "    }\n"
     << "    __syncthreads();\n"
     << "    #pragma nounroll\n"
     << "    for (int kk = 0; kk < 4; ++kk) {\n"
     << "      const int k_off = kk * 16 + lane_k;\n"
     << "      for (int mi = 0; mi < TM; ++mi) {\n"
     << "        " << v4_t << " fa;\n"
     << "        for (int ki = 0; ki < 4; ++ki) fa[ki] = lds_a[tenon_kp2_lds_off(wm * " << wm_row_span << " + mi * 16 + lane_rc, (k_off + ki) >> 3) + ((k_off + ki) & 7)];\n"
     << "        for (int ni = 0; ni < 4; ++ni) {\n"
     << "          " << v4_t << " fb;\n"
     << "          for (int ki = 0; ki < 4; ++ki) fb[ki] = lds_b[tenon_kp2_lds_off(wn * 64 + ni * 16 + lane_rc, (k_off + ki) >> 3) + ((k_off + ki) & 7)];\n"
     << "          acc[mi][ni] = " << mfma_fn << "(fb, fa, acc[mi][ni], 0, 0, 0);\n"
     << "        }\n"
     << "      }\n"
     << "    }\n"
     << "    __syncthreads();\n"
     << "  }\n"
     << "  const int m_off = lane & 15, n_grp = (lane >> 4) * 4;\n"
     << "  for (int mi = 0; mi < TM; ++mi) {\n"
     << "    int mr = m0_local + wm * " << wm_row_span << " + mi * 16 + m_off;\n"
     << "    if (mr < m_len) {\n"
     << "      for (int ni = 0; ni < 4; ++ni) {\n"
     << "        int c_col_b = n0 + wn * 64 + ni * 16 + n_grp;\n"
     << "        for (int i = 0; i < 4; ++i) {\n"
     << "          int gn = c_col_b + i;\n"
     << "          if (gn < " << b.pN << ") out_exp[int64_t(mr) * " << sym << " + int64_t(gn) * " << syn << "] = " << (is_bf16 ? "f32_to_bf16(acc[mi][ni][i])" : (ctype + "(acc[mi][ni][i])")) << ";\n"
     << "        }\n"
     << "      }\n"
     << "    }\n"
     << "  }\n"
     << "}\n";

  TranslateResult tr;
  tr.ok = true;
  tr.hip_source = os.str();
  tr.backend_path = "hip_mlir_moe_kp2_" + sc.swizzle_mode;
  tr.launch_spec = build_launch_spec(mod, spec, tr.backend_path);
  return tr;
}

TranslateResult emit_fp16_kp2_grouped_swiglu(const AmdModuleIR &mod,
                                             const MoePlanBindings &b,
                                             DictionaryAttr plan,
                                             const AmdTargetSpec &spec) {
  const auto &sc = mod.schedule;
  const bool is_bf16 = (b.a_dt == ScalarDType::BF16 || sc.dtype == "bf16");
  const bool trans_b = d_bool(plan, "trans_b", true);
  const std::string ctype = is_bf16 ? "uint16_t" : "_Float16";
  const std::string v8_t = is_bf16 ? "i16x8" : "f16x8";
  const std::string v4_t = is_bf16 ? "i16x4" : "f16x4";
  const std::string mfma_fn = is_bf16
      ? "__builtin_amdgcn_mfma_f32_16x16x16bf16_1k"
      : "__builtin_amdgcn_mfma_f32_16x16x16f16";

  std::ostringstream os;
  os << hip_kernel_preamble(mod, spec);
  os << "__device__ __forceinline__ void tenon_kp2_swiglu_sched() {\n"
     << "  #pragma unroll\n"
     << "  for (int i = 0; i < 8; ++i) {\n"
     << "    __builtin_amdgcn_sched_group_barrier(0x100, 1, 0);\n"
     << "    __builtin_amdgcn_sched_group_barrier(0x008, 2, 0);\n"
     << "  }\n"
     << "  #pragma unroll\n"
     << "  for (int i = 0; i < 8; ++i) {\n"
     << "    __builtin_amdgcn_sched_group_barrier(0x200, 1, 0);\n"
     << "    __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);\n"
     << "    __builtin_amdgcn_sched_group_barrier(0x008, 1, 0);\n"
     << "  }\n"
     << "  #pragma unroll\n"
     << "  for (int i = 0; i < 8; ++i) {\n"
     << "    __builtin_amdgcn_sched_group_barrier(0x100, 1, 0);\n"
     << "    __builtin_amdgcn_sched_group_barrier(0x008, 1, 0);\n"
     << "  }\n"
     << "}\n\n"
     << "extern \"C\" __global__ __launch_bounds__(256, 2) void "
     << mod.kernel_name << "(" << hip_param_decl(mod) << ") {\n"
     << "  constexpr int BM = 128, BN = 64, BK = 64;\n"
     << "  __shared__ alignas(16) " << ctype << " lds_a[128 * 64];\n"
     << "  __shared__ alignas(16) " << ctype << " lds_bg[64 * 64];\n"
     << "  __shared__ alignas(16) " << ctype << " lds_bu[64 * 64];\n"
     << "  const int tid = threadIdx.x, wid = tid >> 6, lane = tid & 63;\n"
     << "  const int wm = wid >> 1, wn = wid & 1;\n";
  emit_expert_dispatch_and_pointers(os, mod, b, spec, 128, 64, true);
  os << "  const int64_t w_stride_e = int64_t(" << (b.pW3.empty() ? "2 * " : "") << b.pN << ") * " << b.pK << ";\n"
     << "  const " << ctype << "* a_exp = " << b.pA << " + int64_t(tok_start) * " << b.pK << ";\n"
     << "  const " << ctype << "* w_gate = " << b.pW << " + int64_t(exp_id) * w_stride_e;\n"
     << "  const " << ctype << "* w_up = "
     << (b.pW3.empty() ? ("w_gate + int64_t(" + b.pN + ") * " + b.pK)
                       : (b.pW3 + " + int64_t(exp_id) * w_stride_e"))
     << ";\n"
     << "  " << ctype << "* out_exp = " << b.pOut << " + int64_t(tok_start) * " << b.pN << ";\n"
     << "  const bool fast_kp2 = " << (trans_b ? "true" : "false")
     << " && ((" << b.pK << " & 63) == 0) && (" << b.pK << " >= 128) && ((" << b.pN << " & 3) == 0)"
     << " && (((reinterpret_cast<uintptr_t>(a_exp) | reinterpret_cast<uintptr_t>(w_gate)) & 15) == 0)"
     << " && ((reinterpret_cast<uintptr_t>(out_exp) & 7) == 0)"
     << " && (int64_t(m_len) * " << b.pK << " * 2 < (1LL << 31))"
     << " && (int64_t(" << b.pN << " + 64) * " << b.pK << " * 2 < (1LL << 31))"
     << " && (int64_t(m_len) * " << b.pN << " * 2 < (1LL << 31));\n"
     << "  f32x4 acc_g[4][2], acc_u[4][2];\n"
     << "  #pragma unroll\n"
     << "  for (int i = 0; i < 4; ++i) for (int j = 0; j < 2; ++j) { acc_g[i][j] = {0, 0, 0, 0}; acc_u[i][j] = {0, 0, 0, 0}; }\n"
     << "  if (fast_kp2) {\n"
     << "    const int ld_c = tid & 7, ld_r0 = tid >> 3;\n"
     << "    const int lmn = lane & 15, lc0 = lane >> 4;\n"
     << "    i32x4 ra[4], rg[2], ru[2], da0[4], da1[4], dg0[2], dg1[2], du0[2], du1[2];\n"
     << "    const u32x4 rsrc_a = tenon_make_rsrc(a_exp, static_cast<uint32_t>(int64_t(m_len) * " << b.pK << " * 2));\n"
     << "    const u32x4 rsrc_wg = tenon_make_rsrc(w_gate, static_cast<uint32_t>(int64_t(" << b.pN << ") * " << b.pK << " * 2));\n"
     << "    const u32x4 rsrc_wu = tenon_make_rsrc(w_up, static_cast<uint32_t>(int64_t(" << b.pN << ") * " << b.pK << " * 2));\n"
     << "    int32_t a_voff[4], b_voff[2];\n"
     << "    #pragma unroll\n"
     << "    for (int i = 0; i < 4; ++i) {\n"
     << "      int mr = m0_local + ld_r0 + i * 32;\n"
     << "      a_voff[i] = (mr < m_len) ? ((mr * " << b.pK << " + ld_c * 8) * 2) : int32_t(0x80000000);\n"
     << "    }\n"
     << "    #pragma unroll\n"
     << "    for (int i = 0; i < 2; ++i) {\n"
     << "      int nr = n0 + ld_r0 + i * 32;\n"
     << "      b_voff[i] = (nr < " << b.pN << ") ? ((nr * " << b.pK << " + ld_c * 8) * 2) : int32_t(0x80000000);\n"
     << "    }\n"
     << "    const int k_total = " << b.pK << " / 64;\n"
     << "    const int k_stagger = "
     << (sc.use_stagger_k && spec.arch == AmdArch::Gfx942
             ? "((raw_pid & 7) * 4) % k_total"
             : "0")
     << ";\n"
     << "    auto load_g = [&](int kt) __attribute__((always_inline)) {\n"
     << "      int kr = kt; if (kr >= k_total) kr -= k_total;\n"
     << "      int32_t soff = kr * 128;\n"
     << "      #pragma unroll\n"
     << "      for (int i = 0; i < 4; ++i) ra[i] = tenon_raw_buf_load(rsrc_a, a_voff[i], soff, " << (spec.arch == AmdArch::Gfx942 ? 1 : 0) << ");\n"
     << "      #pragma unroll\n"
     << "      for (int i = 0; i < 2; ++i) {\n"
     << "        rg[i] = tenon_raw_buf_load(rsrc_wg, b_voff[i], soff, " << (spec.arch == AmdArch::Gfx942 ? 1 : 0) << ");\n"
     << "        ru[i] = tenon_raw_buf_load(rsrc_wu, b_voff[i], soff, " << (spec.arch == AmdArch::Gfx942 ? 1 : 0) << ");\n"
     << "      }\n"
     << "    };\n"
     << "    auto store_lds = [&]() __attribute__((always_inline)) {\n"
     << "      #pragma unroll\n"
     << "      for (int i = 0; i < 4; ++i) *reinterpret_cast<i32x4*>(&lds_a[tenon_kp2_lds_off(ld_r0 + i * 32, ld_c)]) = ra[i];\n"
     << "      #pragma unroll\n"
     << "      for (int i = 0; i < 2; ++i) {\n"
     << "        *reinterpret_cast<i32x4*>(&lds_bg[tenon_kp2_lds_off(ld_r0 + i * 32, ld_c)]) = rg[i];\n"
     << "        *reinterpret_cast<i32x4*>(&lds_bu[tenon_kp2_lds_off(ld_r0 + i * 32, ld_c)]) = ru[i];\n"
     << "      }\n"
     << "    };\n"
     << "    auto rd_half = [&](int half, i32x4* da, i32x4* dg, i32x4* du) __attribute__((always_inline)) {\n"
     << "      int c = half * 4 + lc0;\n"
     << "      #pragma unroll\n"
     << "      for (int mi = 0; mi < 4; ++mi) da[mi] = *reinterpret_cast<const i32x4*>(&lds_a[tenon_kp2_lds_off(wm * 64 + mi * 16 + lmn, c)]);\n"
     << "      #pragma unroll\n"
     << "      for (int ni = 0; ni < 2; ++ni) {\n"
     << "        dg[ni] = *reinterpret_cast<const i32x4*>(&lds_bg[tenon_kp2_lds_off(wn * 32 + ni * 16 + lmn, c)]);\n"
     << "        du[ni] = *reinterpret_cast<const i32x4*>(&lds_bu[tenon_kp2_lds_off(wn * 32 + ni * 16 + lmn, c)]);\n"
     << "      }\n"
     << "    };\n"
     << "    auto mfma_half = [&](const i32x4* da, const i32x4* dg, const i32x4* du) __attribute__((always_inline)) {\n"
     << "      #pragma unroll\n"
     << "      for (int mi = 0; mi < 4; ++mi) {\n"
     << "        " << v8_t << " av = __builtin_bit_cast(" << v8_t << ", da[mi]);\n"
     << "        " << v4_t << " a0 = {av[0], av[1], av[2], av[3]}, a1 = {av[4], av[5], av[6], av[7]};\n"
     << "        #pragma unroll\n"
     << "        for (int ni = 0; ni < 2; ++ni) {\n"
     << "          " << v8_t << " gv = __builtin_bit_cast(" << v8_t << ", dg[ni]);\n"
     << "          " << v4_t << " g0 = {gv[0], gv[1], gv[2], gv[3]}, g1 = {gv[4], gv[5], gv[6], gv[7]};\n"
     << "          acc_g[mi][ni] = " << mfma_fn << "(g0, a0, acc_g[mi][ni], 0, 0, 0);\n"
     << "          acc_g[mi][ni] = " << mfma_fn << "(g1, a1, acc_g[mi][ni], 0, 0, 0);\n"
     << "          " << v8_t << " uv = __builtin_bit_cast(" << v8_t << ", du[ni]);\n"
     << "          " << v4_t << " u0 = {uv[0], uv[1], uv[2], uv[3]}, u1 = {uv[4], uv[5], uv[6], uv[7]};\n"
     << "          acc_u[mi][ni] = " << mfma_fn << "(u0, a0, acc_u[mi][ni], 0, 0, 0);\n"
     << "          acc_u[mi][ni] = " << mfma_fn << "(u1, a1, acc_u[mi][ni], 0, 0, 0);\n"
     << "        }\n"
     << "      }\n"
     << "    };\n"
     << "    load_g(k_stagger); store_lds(); __syncthreads();\n"
     << "    rd_half(0, da0, dg0, du0); load_g(k_stagger + 1);\n"
     << "    int k_idx = 0;\n"
     << "    for (; k_idx < k_total - 3; k_idx += 2) {\n"
     << "      rd_half(1, da1, dg1, du1); mfma_half(da0, dg0, du0); __syncthreads(); store_lds(); load_g(k_stagger + k_idx + 2); __syncthreads(); rd_half(0, da0, dg0, du0); mfma_half(da1, dg1, du1); tenon_kp2_swiglu_sched();\n"
     << "      rd_half(1, da1, dg1, du1); mfma_half(da0, dg0, du0); __syncthreads(); store_lds(); load_g(k_stagger + k_idx + 3); __syncthreads(); rd_half(0, da0, dg0, du0); mfma_half(da1, dg1, du1); tenon_kp2_swiglu_sched();\n"
     << "    }\n"
     << "    for (; k_idx < k_total - 1; ++k_idx) {\n"
     << "      rd_half(1, da1, dg1, du1); mfma_half(da0, dg0, du0); __syncthreads(); store_lds();\n"
     << "      if (k_idx + 2 < k_total) load_g(k_stagger + k_idx + 2);\n"
     << "      __syncthreads(); rd_half(0, da0, dg0, du0); mfma_half(da1, dg1, du1);\n"
     << "    }\n"
     << "    rd_half(1, da1, dg1, du1); mfma_half(da0, dg0, du0); mfma_half(da1, dg1, du1);\n"
     << "    const u32x4 rsrc_y = tenon_make_rsrc(out_exp, static_cast<uint32_t>(int64_t(m_len) * " << b.pN << " * 2));\n"
     << "    const int m_off = lane & 15, n_grp = (lane >> 4) * 4;\n"
     << "    if (((" << b.pN << " & 7) == 0) && ((reinterpret_cast<uintptr_t>(out_exp) & 15) == 0)) {\n"
     << "      __syncthreads();\n"
     << "      #pragma unroll\n"
     << "      for (int mi = 0; mi < 4; ++mi) {\n"
     << "        int r_m = wm * 64 + mi * 16 + m_off;\n"
     << "        #pragma unroll\n"
     << "        for (int ni = 0; ni < 2; ++ni) {\n"
     << "          int col_l = wn * 32 + ni * 16 + n_grp;\n";
  if (is_bf16) {
    os << "          uint16_t ov[4];\n"
       << "          #pragma unroll\n"
       << "          for (int i = 0; i < 4; ++i) {\n"
       << "            float g = acc_g[mi][ni][i], u = acc_u[mi][ni][i];\n"
       << "            float v = g * __builtin_amdgcn_rcpf(1.0f + __builtin_amdgcn_exp2f(-g * 1.4426950408889634f)) * u;\n"
       << "            ov[i] = f32_to_bf16(v);\n"
       << "          }\n"
       << "          *reinterpret_cast<int64_t*>(&lds_a[r_m * 64 + (col_l ^ ((r_m & 7) << 3))]) = *reinterpret_cast<const int64_t*>(ov);\n";
  } else {
    os << "          f16x4 ov;\n"
       << "          #pragma unroll\n"
       << "          for (int i = 0; i < 4; ++i) {\n"
       << "            float g = acc_g[mi][ni][i], u = acc_u[mi][ni][i];\n"
       << "            float v = g * __builtin_amdgcn_rcpf(1.0f + __builtin_amdgcn_exp2f(-g * 1.4426950408889634f)) * u;\n"
       << "            ov[i] = _Float16(v);\n"
       << "          }\n"
       << "          *reinterpret_cast<int64_t*>(&lds_a[r_m * 64 + (col_l ^ ((r_m & 7) << 3))]) = __builtin_bit_cast(int64_t, ov);\n";
  }
  os << "        }\n"
     << "      }\n"
     << "      __syncthreads();\n"
     << "      const int tr = tid >> 3, tc = (tid & 7) * 8, gcol = n0 + tc;\n"
     << "      const bool cok = (gcol + 7 < " << b.pN << ");\n"
     << "      #pragma unroll\n"
     << "      for (int st = 0; st < 4; ++st) {\n"
     << "        int r_m = tr + st * 32, gr = m0_local + r_m;\n"
     << "        i32x4 v = *reinterpret_cast<const i32x4*>(&lds_a[r_m * 64 + (tc ^ ((r_m & 7) << 3))]);\n"
     << "        int32_t voff = (cok && gr < m_len) ? ((gr * " << b.pN << " + gcol) * 2) : int32_t(0x80000000);\n"
     << "        tenon_raw_buf_store_x4(v, rsrc_y, voff, 0, 2);\n"
     << "      }\n"
     << "    } else {\n"
     << "      #pragma unroll\n"
     << "      for (int mi = 0; mi < 4; ++mi) {\n"
     << "        int c_row = m0_local + wm * 64 + mi * 16 + m_off;\n"
     << "        int32_t row_off = (c_row < m_len) ? (c_row * " << b.pN << " * 2) : int32_t(0x80000000);\n"
     << "        #pragma unroll\n"
     << "        for (int ni = 0; ni < 2; ++ni) {\n"
     << "          int c_col = n0 + wn * 32 + ni * 16 + n_grp;\n"
     << "          int32_t voff = (c_col + 3 < " << b.pN << ") ? (row_off + c_col * 2) : int32_t(0x80000000);\n";
  if (is_bf16) {
    os << "          uint16_t ov[4];\n"
       << "          #pragma unroll\n"
       << "          for (int i = 0; i < 4; ++i) {\n"
       << "            float g = acc_g[mi][ni][i], u = acc_u[mi][ni][i];\n"
       << "            float v = g * __builtin_amdgcn_rcpf(1.0f + __builtin_amdgcn_exp2f(-g * 1.4426950408889634f)) * u;\n"
       << "            ov[i] = f32_to_bf16(v);\n"
       << "          }\n"
       << "          tenon_raw_buf_store_x2(*reinterpret_cast<const int64_t*>(ov), rsrc_y, voff, 0, 2);\n";
  } else {
    os << "          f16x4 ov;\n"
       << "          #pragma unroll\n"
       << "          for (int i = 0; i < 4; ++i) {\n"
       << "            float g = acc_g[mi][ni][i], u = acc_u[mi][ni][i];\n"
       << "            float v = g * __builtin_amdgcn_rcpf(1.0f + __builtin_amdgcn_exp2f(-g * 1.4426950408889634f)) * u;\n"
       << "            ov[i] = _Float16(v);\n"
       << "          }\n"
       << "          tenon_raw_buf_store_x2(__builtin_bit_cast(int64_t, ov), rsrc_y, voff, 0, 2);\n";
  }
  os << "        }\n"
     << "      }\n"
     << "    }\n"
     << "    return;\n"
     << "  }\n"
     << "  const int lane_rc = lane & 15, lane_k = (lane >> 4) * 4;\n"
     << "  for (int k0 = 0; k0 < " << b.pK << "; k0 += BK) {\n"
     << "    #pragma nounroll\n"
     << "    for (int idx = tid; idx < BM * BK; idx += 256) {\n"
     << "      int r = idx / BK, c = idx % BK, mr = m0_local + r, kc = k0 + c;\n"
     << "      lds_a[tenon_kp2_lds_off(r, c >> 3) + (c & 7)] = (mr < m_len && kc < " << b.pK << ") ? a_exp[int64_t(mr) * " << b.pK << " + kc] : " << ctype << "(0);\n"
     << "      asm volatile(\"s_waitcnt lgkmcnt(0)\" ::: \"memory\");\n"
     << "    }\n"
     << "    #pragma nounroll\n"
     << "    for (int idx = tid; idx < BN * BK; idx += 256) {\n"
     << "      int r = idx / BK, c = idx % BK, gn = n0 + r, kc = k0 + c;\n"
     << "      bool ok = (gn < " << b.pN << " && kc < " << b.pK << ");\n"
     << "      int64_t ob = ok ? (" << (trans_b ? ("int64_t(gn) * " + b.pK + " + kc") : ("int64_t(kc) * " + b.pN + " + gn")) << ") : 0;\n"
     << "      lds_bg[tenon_kp2_lds_off(r, c >> 3) + (c & 7)] = ok ? w_gate[ob] : " << ctype << "(0);\n"
     << "      lds_bu[tenon_kp2_lds_off(r, c >> 3) + (c & 7)] = ok ? w_up[ob] : " << ctype << "(0);\n"
     << "      asm volatile(\"s_waitcnt lgkmcnt(0)\" ::: \"memory\");\n"
     << "    }\n"
     << "    __syncthreads();\n"
     << "    #pragma nounroll\n"
     << "    for (int kk = 0; kk < 4; ++kk) {\n"
     << "      const int k_off = kk * 16 + lane_k;\n"
     << "      for (int mi = 0; mi < 4; ++mi) {\n"
     << "        " << v4_t << " fa;\n"
     << "        for (int ki = 0; ki < 4; ++ki) fa[ki] = lds_a[tenon_kp2_lds_off(wm * 64 + mi * 16 + lane_rc, (k_off + ki) >> 3) + ((k_off + ki) & 7)];\n"
     << "        for (int ni = 0; ni < 2; ++ni) {\n"
     << "          " << v4_t << " fg, fu;\n"
     << "          for (int ki = 0; ki < 4; ++ki) {\n"
     << "            fg[ki] = lds_bg[tenon_kp2_lds_off(wn * 32 + ni * 16 + lane_rc, (k_off + ki) >> 3) + ((k_off + ki) & 7)];\n"
     << "            fu[ki] = lds_bu[tenon_kp2_lds_off(wn * 32 + ni * 16 + lane_rc, (k_off + ki) >> 3) + ((k_off + ki) & 7)];\n"
     << "          }\n"
     << "          acc_g[mi][ni] = " << mfma_fn << "(fg, fa, acc_g[mi][ni], 0, 0, 0);\n"
     << "          acc_u[mi][ni] = " << mfma_fn << "(fu, fa, acc_u[mi][ni], 0, 0, 0);\n"
     << "        }\n"
     << "      }\n"
     << "    }\n"
     << "    __syncthreads();\n"
     << "  }\n"
     << "  const int m_off = lane & 15, n_grp = (lane >> 4) * 4;\n"
     << "  for (int mi = 0; mi < 4; ++mi) {\n"
     << "    int mr = m0_local + wm * 64 + mi * 16 + m_off;\n"
     << "    if (mr < m_len) {\n"
     << "      for (int ni = 0; ni < 2; ++ni) {\n"
     << "        int c_col_b = n0 + wn * 32 + ni * 16 + n_grp;\n"
     << "        for (int i = 0; i < 4; ++i) {\n"
     << "          int gn = c_col_b + i;\n"
     << "          if (gn < " << b.pN << ") {\n"
     << "            float g = acc_g[mi][ni][i], u = acc_u[mi][ni][i];\n"
     << "            float v = g * __builtin_amdgcn_rcpf(1.0f + __builtin_amdgcn_exp2f(-g * 1.4426950408889634f)) * u;\n"
     << "            out_exp[int64_t(mr) * " << b.pN << " + gn] = " << (is_bf16 ? "f32_to_bf16(v)" : (ctype + "(v)")) << ";\n"
     << "          }\n"
     << "        }\n"
     << "      }\n"
     << "    }\n"
     << "  }\n"
     << "}\n";

  TranslateResult tr;
  tr.ok = true;
  tr.hip_source = os.str();
  tr.backend_path = "hip_mlir_moe_swiglu_kp2_" + sc.swizzle_mode;
  tr.launch_spec = build_launch_spec(mod, spec, tr.backend_path);
  return tr;
}

TranslateResult emit_fp16_generic_lds_grouped(const AmdModuleIR &mod,
                                              const MoePlanBindings &b,
                                              DictionaryAttr plan,
                                              const AmdTargetSpec &spec) {
  const auto &sc = mod.schedule;
  const bool is_bf16 = (b.a_dt == ScalarDType::BF16 || sc.dtype == "bf16");
  const bool swiglu = d_bool(plan, "fused_swiglu", false);
  const bool trans_b = d_bool(plan, "trans_b", true);
  const std::string ctype = is_bf16 ? "uint16_t" : "_Float16";
  const std::string v4_t = is_bf16 ? "i16x4" : "f16x4";
  const std::string mfma_fn = is_bf16
      ? "__builtin_amdgcn_mfma_f32_16x16x16bf16_1k"
      : "__builtin_amdgcn_mfma_f32_16x16x16f16";

  const int64_t bm = std::max<int64_t>(16, sc.bm);
  const int64_t bn = std::max<int64_t>(16, sc.bn);
  const int64_t bk = std::max<int64_t>(16, sc.bk);
  const int64_t wm = std::max<int64_t>(1, sc.waves_m);
  const int64_t wn = std::max<int64_t>(1, sc.waves_n);
  const int64_t tm = std::max<int64_t>(1, (bm / wm) / 16);
  const int64_t tn = std::max<int64_t>(1, (bn / wn) / 16);
  const int64_t tk = std::max<int64_t>(1, bk / 16);
  const int64_t lds_ld = bk + std::max<int64_t>(0, sc.pad_elems);

  std::ostringstream os;
  os << hip_kernel_preamble(mod, spec);
  os << "extern \"C\" __global__ __launch_bounds__(" << sc.block_x << ") void "
     << mod.kernel_name << "(" << hip_param_decl(mod) << ") {\n"
     << "  constexpr int BM = " << bm << ", BN = " << bn << ", BK = " << bk
     << ", WAVES_M = " << wm << ", WAVES_N = " << wn
     << ", TM = " << tm << ", TN = " << tn << ", TK = " << tk
     << ", LDS_LD = " << lds_ld << ";\n"
     << "  __shared__ " << ctype << " lds_a[BM * LDS_LD];\n"
     << "  __shared__ " << ctype << " lds_b[BN * LDS_LD];\n"
     << (swiglu ? "  __shared__ " + ctype + " lds_u[BN * LDS_LD];\n" : "")
     << "  const int tid = threadIdx.x, wid = tid >> 6, lane = tid & 63;\n"
     << "  const int wm = wid / WAVES_N, wn = wid % WAVES_N;\n";
  emit_expert_dispatch_and_pointers(os, mod, b, spec, bm, bn, swiglu);
  os << "  const int64_t w_stride_e = int64_t(" << ((swiglu && b.pW3.empty()) ? "2 * " : "") << b.pN << ") * " << b.pK << ";\n"
     << "  const " << ctype << "* a_exp = " << b.pA << " + int64_t(tok_start) * " << b.pK << ";\n"
     << "  const " << ctype << "* w_gate = " << b.pW << " + int64_t(exp_id) * w_stride_e;\n"
     << (swiglu ? ("  const " + ctype + "* w_up = " + (b.pW3.empty() ? ("w_gate + int64_t(" + b.pN + ") * " + b.pK) : (b.pW3 + " + int64_t(exp_id) * w_stride_e")) + ";\n") : "")
     << "  " << ctype << "* out_exp = " << b.pOut << " + int64_t(tok_start) * " << b.pN << ";\n"
     << "  f32x4 acc_g[TM][TN];\n"
     << (swiglu ? "  f32x4 acc_u[TM][TN];\n" : "")
     << "  for (int i = 0; i < TM; ++i) for (int j = 0; j < TN; ++j) { acc_g[i][j] = {};"
     << (swiglu ? " acc_u[i][j] = {};" : "") << " }\n"
     << "  const int lane_rc = lane & 15, lane_k = (lane >> 4) * 4;\n"
     << "  for (int k0 = 0; k0 < " << b.pK << "; k0 += BK) {\n"
     << "    for (int idx = tid; idx < BM * BK; idx += " << sc.block_x << ") {\n"
     << "      int r = idx / BK, c = idx % BK, mr = m0_local + r, kc = k0 + c;\n"
     << "      lds_a[r * LDS_LD + c] = (mr < m_len && kc < " << b.pK << ") ? a_exp[int64_t(mr) * " << b.pK << " + kc] : " << ctype << "(0);\n"
     << "    }\n"
     << "    for (int idx = tid; idx < BN * BK; idx += " << sc.block_x << ") {\n"
     << "      int r = idx / BK, c = idx % BK, gn = n0 + r, kc = k0 + c;\n"
     << "      bool ok = (gn < " << b.pN << " && kc < " << b.pK << ");\n"
     << "      int64_t ob = ok ? (" << (trans_b ? ("int64_t(gn) * " + b.pK + " + kc") : ("int64_t(kc) * " + b.pN + " + gn")) << ") : 0;\n"
     << "      lds_b[r * LDS_LD + c] = ok ? w_gate[ob] : " << ctype << "(0);\n"
     << (swiglu ? "      lds_u[r * LDS_LD + c] = ok ? w_up[ob] : " + ctype + "(0);\n" : "")
     << "    }\n"
     << "    __syncthreads();\n"
     << "    for (int kk = 0; kk < TK; ++kk) {\n"
     << "      const int k_off = kk * 16 + lane_k;\n"
     << "      for (int mi = 0; mi < TM; ++mi) {\n"
     << "        " << v4_t << " fa;\n"
     << "        for (int ki = 0; ki < 4; ++ki) fa[ki] = lds_a[(wm * (TM * 16) + mi * 16 + lane_rc) * LDS_LD + k_off + ki];\n"
     << "        for (int ni = 0; ni < TN; ++ni) {\n"
     << "          " << v4_t << " fb" << (swiglu ? ", fu" : "") << ";\n"
     << "          for (int ki = 0; ki < 4; ++ki) {\n"
     << "            int br = (wn * (TN * 16) + ni * 16 + lane_rc) * LDS_LD + k_off + ki;\n"
     << "            fb[ki] = lds_b[br];\n"
     << (swiglu ? "            fu[ki] = lds_u[br];\n" : "")
     << "          }\n"
     << "          acc_g[mi][ni] = " << mfma_fn << "(fb, fa, acc_g[mi][ni], 0, 0, 0);\n"
     << (swiglu ? "          acc_u[mi][ni] = " + mfma_fn + "(fu, fa, acc_u[mi][ni], 0, 0, 0);\n" : "")
     << "        }\n"
     << "      }\n"
     << "    }\n"
     << "    __syncthreads();\n"
     << "  }\n"
     << "  const int m_off = lane & 15, n_grp = (lane >> 4) * 4;\n"
     << "  for (int mi = 0; mi < TM; ++mi) {\n"
     << "    int mr = m0_local + wm * (TM * 16) + mi * 16 + m_off;\n"
     << "    if (mr < m_len) {\n"
     << "      for (int ni = 0; ni < TN; ++ni) {\n"
     << "        int c_col_b = n0 + wn * (TN * 16) + ni * 16 + n_grp;\n"
     << "        for (int i = 0; i < 4; ++i) {\n"
     << "          int gn = c_col_b + i;\n"
     << "          if (gn < " << b.pN << ") {\n";
  if (swiglu) {
    os << "            float g = acc_g[mi][ni][i], u = acc_u[mi][ni][i];\n"
       << "            float v = g * __builtin_amdgcn_rcpf(1.0f + __builtin_amdgcn_exp2f(-g * 1.4426950408889634f)) * u;\n"
       << "            out_exp[int64_t(mr) * " << b.pN << " + gn] = " << (is_bf16 ? "f32_to_bf16(v)" : (ctype + "(v)")) << ";\n";
  } else {
    os << "            out_exp[int64_t(mr) * " << b.pN << " + gn] = " << (is_bf16 ? "f32_to_bf16(acc_g[mi][ni][i])" : (ctype + "(acc_g[mi][ni][i])")) << ";\n";
  }
  os << "          }\n"
     << "        }\n"
     << "      }\n"
     << "    }\n"
     << "  }\n"
     << "}\n";

  TranslateResult tr;
  tr.ok = true;
  tr.hip_source = os.str();
  tr.backend_path = swiglu ? "hip_mlir_moe_swiglu_lds" : "hip_mlir_moe_gemm_lds";
  tr.launch_spec = build_launch_spec(mod, spec, tr.backend_path);
  return tr;
}

} // namespace

std::optional<TranslateResult> try_emit_structured_moe_func(
    mlir::func::FuncOp entry, const AmdTargetSpec &spec,
    const CompileOptions &opts) {
  auto plan = entry->getAttrOfType<DictionaryAttr>("amd.ragged_moe_plan");
  if (!plan)
    return std::nullopt;

  auto swiglu_attr = entry->getAttrOfType<DictionaryAttr>("amd.dual_dot_swiglu");
  auto bs_attr = entry->getAttrOfType<DictionaryAttr>("amd.fp8_blockscale_plan");

  AmdModuleIR mod = build_moe_module_ir(entry, plan, spec);
  MoePlanBindings b = resolve_bindings(mod, plan);

  if (mod.schedule.dtype == "fp8" || b.a_dt == ScalarDType::FP8E4M3)
    return emit_fp8_moe_kernel(mod, b, plan, swiglu_attr, bs_attr, spec, opts);

  const bool swiglu = d_bool(plan, "fused_swiglu", false) ||
                      (swiglu_attr && d_bool(swiglu_attr, "fused_swiglu", false));
  const bool use_kp2 = d_bool(plan, "use_kp2", false);
  if (use_kp2 && !swiglu && mod.schedule.bn == 128)
    return emit_fp16_kp2_grouped_gemm(mod, b, plan, spec);
  if (use_kp2 && swiglu && mod.schedule.bm == 128 && mod.schedule.bn == 64)
    return emit_fp16_kp2_grouped_swiglu(mod, b, plan, spec);
  return emit_fp16_generic_lds_grouped(mod, b, plan, spec);
}

} // namespace tenon::amd::detail
#endif
