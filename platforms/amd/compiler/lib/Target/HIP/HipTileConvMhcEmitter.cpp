#include "HipTilePipelineInternal.hpp"

#ifdef TENON_AMD_HAS_MLIR

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Value.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include "tenon-mlir/Dialects/TenonHL/TenonHLOps.h"

#include <algorithm>
#include <cstdint>
#include <sstream>
#include <string>

namespace tenon::amd::detail {
namespace {

using namespace mlir;
namespace thl = ::mlir::tenon::hl;

ScalarDType mlir_to_scalar_dtype(Type ty) {
  if (auto mr = mlir::dyn_cast<MemRefType>(ty)) ty = mr.getElementType();
  else if (auto rt = mlir::dyn_cast<RankedTensorType>(ty)) ty = rt.getElementType();
  if (ty.isF32()) return ScalarDType::F32;
  if (ty.isF16()) return ScalarDType::F16;
  if (ty.isBF16()) return ScalarDType::BF16;
  if (mlir::isa<Float8E4M3FNType>(ty)) return ScalarDType::FP8E4M3;
  if (auto it = mlir::dyn_cast<IntegerType>(ty)) {
    if (it.getWidth() == 1) return ScalarDType::Bool;
    if (it.getWidth() == 8) return ScalarDType::I8;
    if (it.getWidth() == 16) return ScalarDType::I16;
    if (it.getWidth() == 64) return ScalarDType::I64;
    return (it.isUnsigned() && it.getWidth() == 32) ? ScalarDType::U32 : ScalarDType::I32;
  }
  return ScalarDType::F32;
}

int32_t dtype_elem_bytes(ScalarDType dt) {
  switch (dt) {
  case ScalarDType::I64: return 8;
  case ScalarDType::F32:
  case ScalarDType::I32:
  case ScalarDType::U32: return 4;
  case ScalarDType::F16:
  case ScalarDType::BF16:
  case ScalarDType::I16: return 2;
  default: return 1;
  }
}

bool is_arg_writable(BlockArgument arg) {
  SmallVector<Value, 8> wl{arg};
  llvm::DenseSet<Value> seen;
  while (!wl.empty()) {
    Value cur = wl.pop_back_val();
    if (!seen.insert(cur).second) continue;
    for (OpOperand &u : cur.getUses()) {
      Operation *ow = u.getOwner();
      if (auto st = mlir::dyn_cast<thl::StoreOp>(ow)) {
        if (st.getBase() == cur) return true;
      } else if (auto at = mlir::dyn_cast<thl::AtomicAddOp>(ow)) {
        if (at.getBase() == cur) return true;
      } else if (auto ms = mlir::dyn_cast<memref::StoreOp>(ow)) {
        if (ms.getMemref() == cur) return true;
      } else if (auto ic = mlir::dyn_cast<thl::ImplicitGemmConvOp>(ow)) {
        if (ic.getInputs().size() >= 3 && ic.getInputs().back() == cur) return true;
      } else if (auto mc = mlir::dyn_cast<memref::CastOp>(ow)) {
        wl.push_back(mc.getResult());
      }
    }
  }
  return false;
}

int64_t dict_i64(DictionaryAttr d, StringRef k, int64_t def) {
  if (auto a = d.getAs<IntegerAttr>(k)) return a.getInt();
  return def;
}

bool dict_bool(DictionaryAttr d, StringRef k, bool def) {
  if (auto a = d.getAs<BoolAttr>(k)) return a.getValue();
  return def;
}

double dict_f64(DictionaryAttr d, StringRef k, double def) {
  if (auto a = d.getAs<FloatAttr>(k)) return a.getValueAsDouble();
  return def;
}

std::string dict_str(DictionaryAttr d, StringRef k, const std::string &def) {
  if (auto a = d.getAs<StringAttr>(k)) return a.getValue().str();
  return def;
}

AmdModuleIR build_module_ir_from_func(func::FuncOp entry, const AmdTargetSpec &spec) {
  AmdModuleIR mod;
  mod.kernel_name = entry.getName().str();
  mod.mlir_bridge_active = true;
  mod.schedule.arch = std::string(spec.arch_name);

  auto names_attr = entry->getAttrOfType<ArrayAttr>("tenon.arg_names");
  for (unsigned i = 0; i < entry.getNumArguments(); ++i) {
    if (auto ce = entry.getArgAttrOfType<BoolAttr>(i, "tenon.constexpr"); ce && ce.getValue())
      continue;
    if (auto ce = entry.getArgAttrOfType<BoolAttr>(i, "tenon.is_constexpr"); ce && ce.getValue())
      continue;

    ParamIR p;
    p.arg_index = static_cast<int32_t>(i);
    if (auto nm = entry.getArgAttrOfType<StringAttr>(i, "tenon.name"))
      p.name = nm.getValue().str();
    else if (names_attr && i < names_attr.size()) {
      if (auto s = mlir::dyn_cast<StringAttr>(names_attr[i]))
        p.name = s.getValue().str();
    }
    if (p.name.empty()) p.name = "arg" + std::to_string(i);

    Type ty = entry.getArgument(i).getType();
    p.is_pointer = mlir::isa<MemRefType, UnrankedMemRefType>(ty);
    p.dtype = mlir_to_scalar_dtype(ty);
    if (auto al = entry.getArgAttrOfType<IntegerAttr>(i, "tenon.align"))
      p.alignment = static_cast<int32_t>(al.getInt());
    else if (auto dv = entry.getArgAttrOfType<IntegerAttr>(i, "tenon.divisible_by"))
      p.alignment = static_cast<int32_t>(dv.getInt());
    else
      p.alignment = dtype_elem_bytes(p.dtype);
    mod.params.push_back(std::move(p));
  }
  return mod;
}

std::string arg_name_by_idx(const AmdModuleIR &mod, int64_t arg_idx,
                            const std::string &fallback) {
  if (arg_idx >= 0) {
    for (const auto &p : mod.params) {
      if (p.arg_index == arg_idx) return p.name;
    }
  }
  return fallback;
}

ScalarDType arg_dtype_by_idx(const AmdModuleIR &mod, int64_t arg_idx,
                             ScalarDType def) {
  if (arg_idx >= 0) {
    for (const auto &p : mod.params) {
      if (p.arg_index == arg_idx) return p.dtype;
    }
  }
  return def;
}

bool has_param_name(const AmdModuleIR &mod, const std::string &name) {
  for (const auto &p : mod.params) {
    if (p.name == name) return true;
  }
  return false;
}

void emit_alias_if_missing(std::ostringstream &os, const AmdModuleIR &mod,
                           const char *name, const char *type_s,
                           const std::string &expr) {
  if (!has_param_name(mod, name))
    os << "  const " << type_s << " " << name << " = " << expr << ";\n";
}

void emit_mut_alias_if_missing(std::ostringstream &os, const AmdModuleIR &mod,
                               const char *name, const std::string &type_s,
                               const std::string &expr) {
  if (!has_param_name(mod, name))
    os << "  " << type_s << " " << name << " = " << expr << ";\n";
}

void emit_dim_alias(std::ostringstream &os, const AmdModuleIR &mod,
                    DictionaryAttr plan, const char *canon_name,
                    const char *arg_key, const char *val_key,
                    int64_t def_val) {
  if (has_param_name(mod, canon_name)) return;
  int64_t aidx = dict_i64(plan, arg_key, -1);
  if (aidx >= 0) {
    std::string nm = arg_name_by_idx(mod, aidx, "");
    if (!nm.empty()) {
      os << "  const int " << canon_name << " = static_cast<int>(" << nm << ");\n";
      return;
    }
  }
  int64_t val = dict_i64(plan, val_key, def_val);
  os << "  const int " << canon_name << " = " << val << ";\n";
}

const char *scalar_ctype_str(ScalarDType dt) {
  switch (dt) {
  case ScalarDType::F32: return "float";
  case ScalarDType::F16: return "_Float16";
  case ScalarDType::BF16: return "uint16_t";
  default: return "float";
  }
}

void finalize_writable_slots(func::FuncOp entry, LaunchSpec &ls) {
  for (unsigned i = 0; i < entry.getNumArguments(); ++i) {
    if (!mlir::isa<MemRefType, UnrankedMemRefType>(entry.getArgument(i).getType()))
      continue;
    bool wr = is_arg_writable(entry.getArgument(i));
    std::string nm;
    if (auto a = entry.getArgAttrOfType<StringAttr>(i, "tenon.name"))
      nm = a.getValue().str();
    else
      nm = "arg" + std::to_string(i);
    for (auto &slot : ls.params) {
      if (slot.name == nm) slot.is_writable = wr;
    }
  }
}

// ---------------------------------------------------------------------------
// 1. Structural Conv2D Emitter (NHWC KP2, NHWC General MFMA, NCHW KP2)
// ---------------------------------------------------------------------------

std::string bias_to_f32_expr(const std::string &raw, ScalarDType bdt) {
  if (bdt == ScalarDType::BF16) return "bf16_to_f32(static_cast<uint16_t>(" + raw + "))";
  if (bdt == ScalarDType::F16) return "float(" + raw + ")";
  return raw;
}

TranslateResult emit_conv2d_nchw_kp2_structural(func::FuncOp entry,
                                               DictionaryAttr plan,
                                               const AmdTargetSpec &spec) {
  AmdModuleIR mod = build_module_ir_from_func(entry, spec);
  const std::string dtype = dict_str(plan, "dtype", "f16");
  const bool is_bf16 = (dtype == "bf16");
  const std::string ctype = is_bf16 ? "uint16_t" : "_Float16";
  const std::string v8_t = is_bf16 ? "i16x8" : "f16x8";
  const std::string v4_t = is_bf16 ? "i16x4" : "f16x4";
  const std::string mfma_fn = is_bf16
      ? std::string(spec.mfma_bf16_intrinsic)
      : std::string(spec.mfma_f16_intrinsic);

  const int64_t x_arg = dict_i64(plan, "x_arg", 0);
  const int64_t w_arg = dict_i64(plan, "w_arg", 1);
  const int64_t out_arg = dict_i64(plan, "out_arg", 2);
  const int64_t bias_arg = dict_i64(plan, "bias_arg", -1);
  const bool has_bias = dict_bool(plan, "has_bias", false) && (bias_arg >= 0);
  const bool has_relu = dict_bool(plan, "has_relu", false);
  const bool is_w_by_x = dict_bool(plan, "is_w_by_x", true);
  const bool grid_2d = dict_bool(plan, "grid_2d", true);

  const std::string pX = arg_name_by_idx(mod, x_arg, "x_ptr");
  const std::string pW = arg_name_by_idx(mod, w_arg, "w_ptr");
  const std::string pOut = arg_name_by_idx(mod, out_arg, "out_ptr");
  const std::string pBias = has_bias ? arg_name_by_idx(mod, bias_arg, "bias_ptr") : "";
  const ScalarDType bias_dt = has_bias
      ? arg_dtype_by_idx(mod, bias_arg, is_bf16 ? ScalarDType::BF16 : ScalarDType::F16)
      : ScalarDType::F32;

  const int64_t kh = dict_i64(plan, "kh", 3), kw = dict_i64(plan, "kw", 3);
  const int64_t sh = dict_i64(plan, "sh", 1), sw = dict_i64(plan, "sw", 1);
  const int64_t ph = dict_i64(plan, "ph", 1), pw = dict_i64(plan, "pw", 1);
  const int64_t dh = dict_i64(plan, "dh", 1), dw = dict_i64(plan, "dw", 1);

  mod.op_kind = HighLevelOpKind::ImplicitGemmConv;
  mod.schedule.bm = 128;
  mod.schedule.bn = 128;
  mod.schedule.bk = 64;
  mod.schedule.stages = 1;
  mod.schedule.waves_m = 2;
  mod.schedule.waves_n = 2;
  mod.schedule.num_waves = 4;
  mod.schedule.block_x = 256;
  mod.schedule.lds_bytes = 32768;
  mod.schedule.swizzle_mode = dict_str(plan, "swizzle_mode", "xor8_b128");
  mod.schedule.vec_width = 4;

  std::ostringstream os;
  os << hip_kernel_preamble(mod, spec);
  os << "extern \"C\" __global__ __launch_bounds__(256, 2) void "
     << mod.kernel_name << "(" << hip_param_decl(mod) << ") {\n"
     << "  constexpr int BM = 128, BN = 128, BK = 64;\n"
     << "  constexpr int KH = " << kh << ", KW = " << kw
     << ", SH = " << sh << ", SW = " << sw
     << ", PH = " << ph << ", PW = " << pw
     << ", DH = " << dh << ", DW = " << dw << ";\n"
     << "  __shared__ alignas(16) " << ctype << " lds_a[128 * 64];\n"
     << "  __shared__ alignas(16) " << ctype << " lds_b[128 * 64];\n"
     << "  const int tid = threadIdx.x, wid = tid >> 6, lane = tid & 63;\n"
     << "  const int wm = wid >> 1, wn = wid & 1;\n";

  emit_dim_alias(os, mod, plan, "Co", "co_arg", "co_val", 64);
  emit_dim_alias(os, mod, plan, "Ci", "ci_arg", "ci_val", 64);
  emit_dim_alias(os, mod, plan, "Hi", "hi_arg", "hi_val", 56);
  emit_dim_alias(os, mod, plan, "Wi", "wi_arg", "wi_val", 56);
  emit_dim_alias(os, mod, plan, "Ho", "ho_arg", "ho_val", 56);
  emit_dim_alias(os, mod, plan, "Wo", "wo_arg", "wo_val", 56);

  const int64_t npix_arg = dict_i64(plan, "npix_arg", -1);
  const int64_t n_arg = dict_i64(plan, "n_arg", -1);
  os << "  const int HoWo = Ho * Wo;\n";
  if (n_arg >= 0 || dict_i64(plan, "n_val", -1) > 0) {
    emit_dim_alias(os, mod, plan, "N", "n_arg", "n_val", 1);
    os << "  const int M_pix = N * HoWo;\n";
  } else if (npix_arg >= 0) {
    std::string np_nm = arg_name_by_idx(mod, npix_arg, "N_PIXELS");
    os << "  const int M_pix = static_cast<int>(" << np_nm << ");\n"
       << "  const int N = (M_pix + HoWo - 1) / HoWo;\n";
  } else {
    emit_dim_alias(os, mod, plan, "N", "n_arg", "n_val", 1);
    os << "  const int M_pix = N * HoWo;\n";
  }

  os << "  const int K_gemm = Ci * KH * KW;\n";
  if (grid_2d && is_w_by_x) {
    os << "  const int co_base = int(blockIdx.x) * BM, pix_base = int(blockIdx.y) * BN;\n";
  } else if (grid_2d && !is_w_by_x) {
    os << "  const int pix_base = int(blockIdx.x) * BN, co_base = int(blockIdx.y) * BM;\n";
  } else {
    os << "  const int num_pix_t = (M_pix + BN - 1) / BN;\n"
       << "  const int co_base = (int(blockIdx.x) / num_pix_t) * BM, pix_base = (int(blockIdx.x) % num_pix_t) * BN;\n";
  }

  os << "  if (co_base >= Co || pix_base >= M_pix || K_gemm <= 0) return;\n"
     << "  const int pix_loc = tid & 127, k_grp = tid >> 7;\n"
     << "  const int p_g = pix_base + pix_loc;\n"
     << "  const bool p_ok = (p_g < M_pix);\n"
     << "  const int p_s = p_ok ? p_g : 0;\n"
     << "  const int p_n = p_s / HoWo, p_rem = p_s - p_n * HoWo, p_ho = p_rem / Wo, p_wo = p_rem - p_ho * Wo;\n"
     << "  const int x_hi0 = p_ho * SH - PH, x_wi0 = p_wo * SW - PW;\n"
     << "  const int64_t x_n_off = int64_t(p_n) * Ci * Hi * Wi;\n"
     << "  const int ld_c = tid & 7, ld_r0 = tid >> 3;\n"
     << "  const int lmn = lane & 15, lc0 = lane >> 4;\n"
     << "  f32x4 acc[4][4];\n"
     << "  #pragma unroll\n"
     << "  for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) acc[i][j] = {0.0f, 0.0f, 0.0f, 0.0f};\n"
     << "  const bool fast_w = ((K_gemm & 7) == 0) && ((reinterpret_cast<uintptr_t>(" << pW << ") & 15) == 0) && (int64_t(Co + 128) * K_gemm * 2 < (1LL << 31));\n"
     << "  const u32x4 rsrc_w = tenon_make_rsrc(" << pW << ", fast_w ? static_cast<uint32_t>(int64_t(Co) * K_gemm * 2) : 0u);\n"
     << "  int32_t w_voff[4];\n"
     << "  #pragma unroll\n"
     << "  for (int i = 0; i < 4; ++i) {\n"
     << "    int cr = co_base + ld_r0 + i * 32;\n"
     << "    w_voff[i] = (cr < Co) ? ((cr * K_gemm + ld_c * 8) * 2) : int32_t(0x80000000);\n"
     << "  }\n"
     << "  for (int k0 = 0; k0 < K_gemm; k0 += BK) {\n"
     << "    if (fast_w && k0 + BK <= K_gemm) {\n"
     << "      int32_t soff = k0 * 2;\n"
     << "      #pragma unroll\n"
     << "      for (int i = 0; i < 4; ++i) *reinterpret_cast<i32x4*>(&lds_a[tenon_kp2_lds_off(ld_r0 + i * 32, ld_c)]) = tenon_raw_buf_load(rsrc_w, w_voff[i], soff, 0);\n"
     << "    } else {\n"
     << "      for (int idx = tid; idx < BM * BK; idx += 256) {\n"
     << "        int r = idx / BK, c = idx % BK, cr = co_base + r, kc = k0 + c;\n"
     << "        lds_a[tenon_kp2_lds_off(r, c >> 3) + (c & 7)] = (cr < Co && kc < K_gemm) ? " << pW << "[int64_t(cr) * K_gemm + kc] : " << ctype << "(0);\n"
     << "      }\n"
     << "    }\n"
     << "    #pragma nounroll\n"
     << "    for (int ks = k_grp; ks < BK; ks += 2) {\n"
     << "      int kc = k0 + ks;\n"
     << "      " << ctype << " xv = " << ctype << "(0);\n"
     << "      if (p_ok && kc < K_gemm) {\n"
     << "        int ci = kc / (KH * KW), rem_k = kc - ci * (KH * KW), kh = rem_k / KW, kw = rem_k - kh * KW;\n"
     << "        int hi = x_hi0 + kh * DH, wi = x_wi0 + kw * DW;\n"
     << "        if (uint32_t(hi) < uint32_t(Hi) && uint32_t(wi) < uint32_t(Wi))\n"
     << "          xv = " << pX << "[x_n_off + ((int64_t(ci) * Hi + hi) * Wi + wi)];\n"
     << "      }\n"
     << "      lds_b[tenon_kp2_lds_off(pix_loc, ks >> 3) + (ks & 7)] = xv;\n"
     << "    }\n"
     << "    __syncthreads();\n"
     << "    #pragma unroll\n"
     << "    for (int half = 0; half < 2; ++half) {\n"
     << "      int c = half * 4 + lc0;\n"
     << "      i32x4 da[4], db[4];\n"
     << "      #pragma unroll\n"
     << "      for (int mi = 0; mi < 4; ++mi) da[mi] = *reinterpret_cast<const i32x4*>(&lds_a[tenon_kp2_lds_off(wm * 64 + mi * 16 + lmn, c)]);\n"
     << "      #pragma unroll\n"
     << "      for (int ni = 0; ni < 4; ++ni) db[ni] = *reinterpret_cast<const i32x4*>(&lds_b[tenon_kp2_lds_off(wn * 64 + ni * 16 + lmn, c)]);\n"
     << "      #pragma unroll\n"
     << "      for (int mi = 0; mi < 4; ++mi) {\n"
     << "        " << v8_t << " av = __builtin_bit_cast(" << v8_t << ", da[mi]);\n"
     << "        " << v4_t << " a0 = {av[0], av[1], av[2], av[3]}, a1 = {av[4], av[5], av[6], av[7]};\n"
     << "        #pragma unroll\n"
     << "        for (int ni = 0; ni < 4; ++ni) {\n"
     << "          " << v8_t << " bv = __builtin_bit_cast(" << v8_t << ", db[ni]);\n"
     << "          " << v4_t << " b0 = {bv[0], bv[1], bv[2], bv[3]}, b1 = {bv[4], bv[5], bv[6], bv[7]};\n"
     << "          acc[mi][ni] = " << mfma_fn << "(b0, a0, acc[mi][ni], 0, 0, 0);\n"
     << "          acc[mi][ni] = " << mfma_fn << "(b1, a1, acc[mi][ni], 0, 0, 0);\n"
     << "        }\n"
     << "      }\n"
     << "    }\n"
     << "    __syncthreads();\n"
     << "  }\n"
     << "  const int m_off = lane & 15, n_grp = (lane >> 4) * 4;\n"
     << "  for (int mi = 0; mi < 4; ++mi) {\n"
     << "    int co = co_base + wm * 64 + mi * 16 + m_off;\n"
     << "    if (co < Co) {\n";
  if (has_bias)
    os << "      float bv = " << bias_to_f32_expr(pBias + "[co]", bias_dt) << ";\n";
  os << "      for (int ni = 0; ni < 4; ++ni) {\n"
     << "        int pix_b = pix_base + wn * 64 + ni * 16 + n_grp;\n"
     << "        for (int i = 0; i < 4; ++i) {\n"
     << "          int gp = pix_b + i;\n"
     << "          if (gp < M_pix) {\n"
     << "            int n_i = gp / HoWo, rem = gp - n_i * HoWo;\n"
     << "            float v = acc[mi][ni][i]" << (has_bias ? " + bv" : "") << ";\n"
     << (has_relu ? "            v = fmaxf(v, 0.0f);\n" : "")
     << "            " << pOut << "[((int64_t(n_i) * Co + co) * HoWo + rem)] = "
     << (is_bf16 ? "f32_to_bf16(v)" : (ctype + "(v)")) << ";\n"
     << "          }\n        }\n      }\n    }\n  }\n}\n";

  TranslateResult tr;
  tr.ok = true;
  tr.hip_source = os.str();
  tr.backend_path = "hip_conv2d_nchw_kp2_" + mod.schedule.swizzle_mode;
  tr.launch_spec = build_launch_spec(mod, spec, tr.backend_path);
  finalize_writable_slots(entry, tr.launch_spec);
  return tr;
}

void emit_conv_pipeline_loop(std::ostringstream &os,
                             bool use_pipeline, int64_t stages,
                             const std::string &vreg_t,
                             const std::string &load_a_full,
                             const std::string &load_a_tail,
                             bool track_khw) {
  os << "    " << vreg_t << " a_nxt[A_ITERS], b_nxt[B_ITERS];\n"
     << (track_khw ? "    int kh_c = 0, kw_c = 0, ci_b = 0;\n" : "");
  if (use_pipeline) {
    os << "    const int k_full_end = (K_gemm / BK) * BK;\n"
       << "    int kn = 0;\n"
       << "    if (k_full_end > 0) { " << load_a_full << "; load_b(0, b_nxt, false); }\n"
       << "    else { " << load_a_tail << "; load_b(0, b_nxt, true); }\n"
       << "    store_a_lds(0, a_nxt); store_b_lds(0, b_nxt); __syncthreads();\n"
       << "    int stg = 0;\n"
       << "    for (int k0 = 0; k0 + 2 * BK <= K_gemm; k0 += BK) {\n"
       << "      kn = k0 + BK;\n"
       << (track_khw ? "      ci_b += BK; if (ci_b == Ci) { ci_b = 0; if (++kw_c == KW) { kw_c = 0; ++kh_c; } }\n" : "")
       << "      " << load_a_full << "; load_b(kn, b_nxt, false);\n"
       << "      compute_kk(stg, true);\n"
       << "      if constexpr (STAGES == 1) __syncthreads();\n"
       << "      int nstg = (STAGES > 1) ? (stg ^ 1) : 0;\n"
       << "      store_a_lds(nstg, a_nxt); store_b_lds(nstg, b_nxt); __syncthreads();\n"
       << "      stg = nstg;\n"
       << "    }\n"
       << "    if (k_full_end > 0 && k_full_end < K_gemm) {\n"
       << "      kn = k_full_end;\n"
       << "      " << load_a_tail << "; load_b(kn, b_nxt, true);\n"
       << "      compute_kk(stg, true);\n"
       << "      if constexpr (STAGES == 1) __syncthreads();\n"
       << "      int nstg = (STAGES > 1) ? (stg ^ 1) : 0;\n"
       << "      store_a_lds(nstg, a_nxt); store_b_lds(nstg, b_nxt); __syncthreads();\n"
       << "      stg = nstg;\n"
       << "    }\n"
       << "    compute_kk(stg, false);\n";
  } else {
    os << "    for (int kn = 0; kn < K_gemm; kn += BK) {\n"
       << "      if (kn + BK <= K_gemm) { " << load_a_full << "; load_b(kn, b_nxt, false); }\n"
       << "      else { " << load_a_tail << "; load_b(kn, b_nxt, true); }\n"
       << "      store_a_lds(0, a_nxt); store_b_lds(0, b_nxt); __syncthreads();\n"
       << "      compute_kk(0, false); __syncthreads();\n"
       << (track_khw ? "      ci_b += BK; if (ci_b == Ci) { ci_b = 0; if (++kw_c == KW) { kw_c = 0; ++kh_c; } }\n" : "")
       << "    }\n";
  }
  (void)stages;
}

TranslateResult emit_conv2d_nhwc_kp2_structural(func::FuncOp entry,
                                               DictionaryAttr plan,
                                               AmdModuleIR &mod,
                                               const AmdTargetSpec &spec) {
  const auto &sc = mod.schedule;
  const std::string dtype = dict_str(plan, "dtype", "f16");
  const bool is_bf16 = (dtype == "bf16");
  const std::string ctype = is_bf16 ? "uint16_t" : "_Float16";
  const std::string v8_t = is_bf16 ? "i16x8" : "f16x8";
  const std::string v4_t = is_bf16 ? "i16x4" : "f16x4";
  const std::string mfma_fn = is_bf16
      ? std::string(spec.mfma_bf16_intrinsic)
      : std::string(spec.mfma_f16_intrinsic);

  const int64_t x_arg = dict_i64(plan, "x_arg", 0);
  const int64_t w_arg = dict_i64(plan, "w_arg", 1);
  const int64_t out_arg = dict_i64(plan, "out_arg", 2);
  const int64_t bias_arg = dict_i64(plan, "bias_arg", -1);
  const bool has_bias = dict_bool(plan, "has_bias", false) && (bias_arg >= 0);
  const bool has_relu = dict_bool(plan, "has_relu", false);
  const bool is_1x1 = dict_bool(plan, "is_1x1_gemm", false);

  const std::string pX = arg_name_by_idx(mod, x_arg, "x_ptr");
  const std::string pW = arg_name_by_idx(mod, w_arg, "w_ptr");
  const std::string pOut = arg_name_by_idx(mod, out_arg, "out_ptr");
  const std::string pBias = has_bias ? arg_name_by_idx(mod, bias_arg, "bias_ptr") : "";
  const ScalarDType bias_dt = has_bias
      ? arg_dtype_by_idx(mod, bias_arg, is_bf16 ? ScalarDType::BF16 : ScalarDType::F16)
      : ScalarDType::F32;

  const int64_t kh = dict_i64(plan, "kh", 3), kw = dict_i64(plan, "kw", 3);
  const int64_t sh = dict_i64(plan, "sh", 1), sw = dict_i64(plan, "sw", 1);
  const int64_t ph = dict_i64(plan, "ph", 1), pw = dict_i64(plan, "pw", 1);

  std::ostringstream os;
  os << hip_kernel_preamble(mod, spec);
  os << "extern \"C\" __global__ __launch_bounds__(256, 2) void "
     << mod.kernel_name << "(" << hip_param_decl(mod) << ") {\n"
     << "  constexpr int BM = 128, BN = 128, BK = 64;\n"
     << "  constexpr int KH = " << kh << ", KW = " << kw
     << ", SH = " << sh << ", SW = " << sw
     << ", PH = " << ph << ", PW = " << pw << ";\n"
     << "  constexpr bool IS_1X1 = " << (is_1x1 ? "true" : "false") << ";\n"
     << "  __shared__ alignas(16) " << ctype << " lds_a[128 * 64];\n"
     << "  __shared__ alignas(16) " << ctype << " lds_b[128 * 64];\n"
     << "  const int tid = threadIdx.x, wid = tid >> 6, lane = tid & 63;\n"
     << "  const int wm = wid >> 1, wn = wid & 1;\n";

  emit_mut_alias_if_missing(os, mod, "x_ptr", std::string("const ") + ctype + "*", pX);
  emit_mut_alias_if_missing(os, mod, "w_ptr", std::string("const ") + ctype + "*", pW);
  emit_mut_alias_if_missing(os, mod, "out_ptr", ctype + "*", pOut);
  if (has_bias)
    emit_mut_alias_if_missing(os, mod, "bias_ptr",
                              std::string("const ") + scalar_ctype_str(bias_dt) + "*", pBias);
  emit_dim_alias(os, mod, plan, "Co", "co_arg", "co_val", 64);
  emit_dim_alias(os, mod, plan, "Ci", "ci_arg", "ci_val", 64);
  emit_dim_alias(os, mod, plan, "Hi", "hi_arg", "hi_val", 56);
  emit_dim_alias(os, mod, plan, "Wi", "wi_arg", "wi_val", 56);
  emit_dim_alias(os, mod, plan, "Ho", "ho_arg", "ho_val", 56);
  emit_dim_alias(os, mod, plan, "Wo", "wo_arg", "wo_val", 56);
  emit_dim_alias(os, mod, plan, "N", "n_arg", "n_val", 1);

  os << "  const int M_gemm = N * Ho * Wo, K_gemm = KH * KW * Ci;\n"
     << "  const int num_pid_m = (M_gemm + BM - 1) / BM, num_pid_n = (Co + BN - 1) / BN;\n"
     << "  const int raw_pid = blockIdx.y * gridDim.x + blockIdx.x;\n"
     << "  const int pid = "
     << ((spec.xcd_count > 1 && sc.use_xcd_swizzle)
             ? "tenon_xcd_remap(raw_pid, num_pid_m * num_pid_n)"
             : "raw_pid")
     << ";\n"
     << "  if (pid >= num_pid_m * num_pid_n || K_gemm <= 0) return;\n"
     << "  int pid_m, pid_n;\n"
     << "  if (num_pid_n <= 4) {\n"
     << "    pid_m = pid / num_pid_n;\n"
     << "    pid_n = pid - pid_m * num_pid_n;\n"
     << "  } else {\n"
     << "    constexpr int GROUP_M = " << std::max<int64_t>(1, sc.xcd_group_m) << ";\n"
     << "    const int gid = pid / (GROUP_M * num_pid_n), fm = gid * GROUP_M;\n"
     << "    const int rem = pid - gid * GROUP_M * num_pid_n;\n"
     << "    const int gsm = (num_pid_m - fm < GROUP_M) ? (num_pid_m - fm) : GROUP_M;\n"
     << "    pid_m = fm + (rem % gsm);\n"
     << "    pid_n = rem / gsm;\n"
     << "  }\n"
     << "  const int bm_base = pid_m * BM, bn_base = pid_n * BN;\n"
     << "  const bool fast_kp2 = ((Ci & 63) == 0) && (K_gemm >= 128) && ((Co & 3) == 0)"
     << " && (((reinterpret_cast<uintptr_t>(x_ptr) | reinterpret_cast<uintptr_t>(w_ptr)) & 15) == 0)"
     << " && ((reinterpret_cast<uintptr_t>(out_ptr) & 7) == 0)"
     << " && (int64_t(N) * Hi * Wi * Ci * 2 < (1LL << 31))"
     << " && (int64_t(Co + 128) * K_gemm * 2 < (1LL << 31))"
     << " && (int64_t(M_gemm) * Co * 2 < (1LL << 31));\n"
     << "  const bool fast_ci8 = (!IS_1X1) && !fast_kp2 && ((Ci & 7) == 0) && ((Co & 3) == 0)"
     << " && (((reinterpret_cast<uintptr_t>(x_ptr) | reinterpret_cast<uintptr_t>(w_ptr)) & 15) == 0)"
     << " && ((reinterpret_cast<uintptr_t>(out_ptr) & 7) == 0)"
     << " && (int64_t(N) * Hi * Wi * Ci * 2 < (1LL << 31))"
     << " && (int64_t(Co + 128) * K_gemm * 2 < (1LL << 31))"
     << " && (int64_t(M_gemm) * Co * 2 < (1LL << 31));\n"
     << "  f32x4 acc[4][4];\n"
     << "  #pragma unroll\n"
     << "  for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) acc[i][j] = {0.0f, 0.0f, 0.0f, 0.0f};\n"
     << "  if (fast_kp2) {\n"
     << "    const int ld_c = tid & 7, ld_r0 = tid >> 3;\n"
     << "    const int lmn = lane & 15, lc0 = lane >> 4;\n"
     << "    i32x4 ra[4], rb[4], da0[4], da1[4], db0[4], db1[4];\n"
     << "    const u32x4 rsrc_w = tenon_make_rsrc(w_ptr, static_cast<uint32_t>(int64_t(Co) * K_gemm * 2));\n"
     << "    const int32_t b_voff0 = ((bn_base + ld_r0) * K_gemm + ld_c * 8) * 2;\n"
     << "    const int32_t b_step = 32 * K_gemm * 2;\n";

  if (is_1x1) {
    os << "    const u32x4 rsrc_x = tenon_make_rsrc(x_ptr, static_cast<uint32_t>(int64_t(M_gemm) * Ci * 2));\n"
       << "    const int32_t a_voff0 = ((bm_base + ld_r0) * Ci + ld_c * 8) * 2;\n"
       << "    const int32_t a_step = 32 * Ci * 2;\n"
       << "    auto load_g = [&](int kt) __attribute__((always_inline)) {\n"
       << "      int32_t soff = kt * 128;\n"
       << "      #pragma unroll\n"
       << "      for (int i = 0; i < 4; ++i) ra[i] = tenon_raw_buf_load(rsrc_x, a_voff0 + i * a_step, soff, 0);\n"
       << "      #pragma unroll\n"
       << "      for (int i = 0; i < 4; ++i) rb[i] = tenon_raw_buf_load(rsrc_w, b_voff0 + i * b_step, soff, 0);\n"
       << "    };\n";
  } else {
    os << "    const int HoWo = Ho * Wo;\n"
       << "    const int32_t stride_n = Hi * Wi * Ci, stride_h = Wi * Ci;\n"
       << "    const u32x4 rsrc_x = tenon_make_rsrc(x_ptr, static_cast<uint32_t>(int64_t(N) * stride_n * 2));\n"
       << "    const int32_t sh_b = stride_h * 2, sw_b = Ci * 2;\n"
       << "    const int32_t sp_row_step_b = sh_b - (KW - 1) * sw_b;\n"
       << "    uint32_t a_hw0[4]; int32_t a_voff_base[4];\n"
       << "    #pragma unroll\n"
       << "    for (int i = 0; i < 4; ++i) {\n"
       << "      int gm = bm_base + ld_r0 + i * 32;\n"
       << "      bool rok = (gm < M_gemm);\n"
       << "      int gm_s = rok ? gm : 0;\n"
       << "      int n_i = gm_s / HoWo, rem = gm_s % HoWo, ho = rem / Wo, wo = rem % Wo;\n"
       << "      int h0 = rok ? (ho * SH - PH) : (-KH - 1), w0 = wo * SW - PW;\n"
       << "      a_hw0[i] = uint32_t(uint16_t(h0)) | (uint32_t(uint16_t(w0)) << 16);\n"
       << "      a_voff_base[i] = (n_i * stride_n + ld_c * 8) * 2 + h0 * sh_b + w0 * sw_b;\n"
       << "    }\n"
       << "    const int ci_tiles = Ci >> 6;\n"
       << "    int st_ci = 0, st_kw = 0, st_kh = 0;\n"
       << "    int32_t st_ci_off_b = 0, st_sp_off_b = 0, st_w_soff = 0;\n"
       << "#define CONV_LOAD_G(dummy_kt) do { \\\n"
       << "      for (int _i = 0; _i < 4; ++_i) { \\\n"
       << "        int _hi = int(int16_t(a_hw0[_i] & 0xFFFFu)) + st_kh, _wi = int(int16_t(a_hw0[_i] >> 16)) + st_kw; \\\n"
       << "        bool _ok = (uint32_t(_hi) < uint32_t(Hi)) && (uint32_t(_wi) < uint32_t(Wi)); \\\n"
       << "        int32_t _voff = _ok ? (a_voff_base[_i] + st_sp_off_b) : int32_t(0x80000000); \\\n"
       << "        ra[_i] = tenon_raw_buf_load(rsrc_x, _voff, st_ci_off_b, 0); \\\n"
       << "      } \\\n"
       << "      for (int _i = 0; _i < 4; ++_i) rb[_i] = tenon_raw_buf_load(rsrc_w, b_voff0 + _i * b_step, st_w_soff, 0); \\\n"
       << "      st_w_soff += 128; \\\n"
       << "      if (++st_ci == ci_tiles) { \\\n"
       << "        st_ci = 0; st_ci_off_b = 0; \\\n"
       << "        if (++st_kw == KW) { st_kw = 0; ++st_kh; st_sp_off_b += sp_row_step_b; } \\\n"
       << "        else { st_sp_off_b += sw_b; } \\\n"
       << "      } else { st_ci_off_b += 128; } \\\n"
       << "    } while (0)\n";
  }

  os << "    auto store_lds = [&]() __attribute__((always_inline)) {\n"
     << "      #pragma unroll\n"
     << "      for (int i = 0; i < 4; ++i) *reinterpret_cast<i32x4*>(&lds_a[tenon_kp2_lds_off(ld_r0 + i * 32, ld_c)]) = ra[i];\n"
     << "      #pragma unroll\n"
     << "      for (int i = 0; i < 4; ++i) *reinterpret_cast<i32x4*>(&lds_b[tenon_kp2_lds_off(ld_r0 + i * 32, ld_c)]) = rb[i];\n"
     << "    };\n"
     << "    auto rd_half = [&](int half, i32x4* da, i32x4* db) __attribute__((always_inline)) {\n"
     << "      int c = half * 4 + lc0;\n"
     << "      #pragma unroll\n"
     << "      for (int mi = 0; mi < 4; ++mi) da[mi] = *reinterpret_cast<const i32x4*>(&lds_a[tenon_kp2_lds_off(wm * 64 + mi * 16 + lmn, c)]);\n"
     << "      #pragma unroll\n"
     << "      for (int ni = 0; ni < 4; ++ni) db[ni] = *reinterpret_cast<const i32x4*>(&lds_b[tenon_kp2_lds_off(wn * 64 + ni * 16 + lmn, c)]);\n"
     << "    };\n"
     << "    auto mfma_32 = [&](const i32x4* da, const i32x4* db) __attribute__((always_inline)) {\n"
     << "      #pragma unroll\n"
     << "      for (int mi = 0; mi < 4; ++mi) {\n"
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
     << "      for (int mi = 0; mi < 4; ++mi) {\n"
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
     << "    const int k_total = K_gemm / 64;\n"
     << (is_1x1 ? "    load_g(0); store_lds(); __syncthreads();\n" : "    CONV_LOAD_G(0); store_lds(); __syncthreads();\n")
     << (is_1x1 ? "    rd_half(0, da0, db0); load_g(1);\n" : "    rd_half(0, da0, db0); CONV_LOAD_G(1);\n")
     << "    int k_idx = 0;\n"
     << "    for (; k_idx < k_total - 3; k_idx += 2) {\n"
     << (is_1x1
             ? "      rd_half(1, da1, db1); mfma_32(da0, db0); __syncthreads(); store_lds(); load_g(k_idx + 2); __syncthreads(); rd_half(0, da0, db0); mfma_32(da1, db1); tenon_kp2_hot_sched();\n"
               "      rd_half(1, da1, db1); mfma_32(da0, db0); __syncthreads(); store_lds(); load_g(k_idx + 3); __syncthreads(); rd_half(0, da0, db0); mfma_32(da1, db1); tenon_kp2_hot_sched();\n"
             : "      rd_half(1, da1, db1); mfma_32(da0, db0); __syncthreads(); store_lds(); CONV_LOAD_G(k_idx + 2); __syncthreads(); rd_half(0, da0, db0); mfma_32(da1, db1); tenon_kp2_hot_sched();\n"
               "      rd_half(1, da1, db1); mfma_32(da0, db0); __syncthreads(); store_lds(); CONV_LOAD_G(k_idx + 3); __syncthreads(); rd_half(0, da0, db0); mfma_32(da1, db1); tenon_kp2_hot_sched();\n")
     << "    }\n"
     << "    for (; k_idx < k_total - 1; ++k_idx) {\n"
     << "      rd_half(1, da1, db1); mfma_32(da0, db0); __syncthreads(); store_lds();\n"
     << (is_1x1 ? "      if (k_idx + 2 < k_total) load_g(k_idx + 2);\n" : "      if (k_idx + 2 < k_total) CONV_LOAD_G(k_idx + 2);\n")
     << "      __syncthreads(); rd_half(0, da0, db0); mfma_32(da1, db1);\n"
     << "    }\n"
     << "    rd_half(1, da1, db1); mfma_32(da0, db0); mfma_32(da1, db1);\n"
     << (is_1x1 ? "" : "    #undef CONV_LOAD_G\n");

  if (!is_1x1) {
    os << "  } else if (fast_ci8) {\n"
       << "    const int ld_c = tid & 7, ld_r0 = tid >> 3;\n"
       << "    const int lmn = lane & 15, lc0 = lane >> 4;\n"
       << "    const int HoWo = Ho * Wo;\n"
       << "    const int32_t stride_n = Hi * Wi * Ci, stride_h = Wi * Ci;\n"
       << "    const u32x4 rsrc_x = tenon_make_rsrc(x_ptr, static_cast<uint32_t>(int64_t(N) * stride_n * 2));\n"
       << "    const u32x4 rsrc_w = tenon_make_rsrc(w_ptr, static_cast<uint32_t>(int64_t(Co) * K_gemm * 2));\n"
       << "    int32_t a_base_n0[4], a_h0[4], a_w0[4];\n"
       << "    #pragma unroll\n"
       << "    for (int i = 0; i < 4; ++i) {\n"
       << "      int gm = bm_base + ld_r0 + i * 32;\n"
       << "      bool rok = (gm < M_gemm);\n"
       << "      int gm_s = rok ? gm : 0;\n"
       << "      int n_i = gm_s / HoWo, rem = gm_s % HoWo, ho = rem / Wo, wo = rem % Wo;\n"
       << "      a_h0[i] = rok ? (ho * SH - PH) : (-KH - 1);\n"
       << "      a_w0[i] = wo * SW - PW;\n"
       << "      a_base_n0[i] = (n_i * stride_n) * 2;\n"
       << "    }\n"
       << "    const int32_t b_voff0 = ((bn_base + ld_r0) * K_gemm + ld_c * 8) * 2;\n"
       << "    const int32_t b_step = 32 * K_gemm * 2;\n"
       << "    const int32_t sh_b = stride_h * 2, sw_b = Ci * 2;\n"
       << "    const int k_tiles = (K_gemm + 63) / 64;\n"
       << "    #pragma nounroll\n"
       << "    for (int kt = 0; kt < k_tiles; ++kt) {\n"
       << "      int gk = kt * 64 + ld_c * 8;\n"
       << "      bool ok_k = (gk < K_gemm);\n"
       << "      int gk_s = ok_k ? gk : 0;\n"
       << "      int k_sp = gk_s / Ci, ci_v = gk_s - k_sp * Ci;\n"
       << "      int kh = k_sp / KW, kw = k_sp - kh * KW;\n"
       << "      int32_t ci_off_b = ci_v * 2;\n"
       << "      #pragma unroll\n"
       << "      for (int i = 0; i < 4; ++i) {\n"
       << "        int hi = a_h0[i] + kh, wi = a_w0[i] + kw;\n"
       << "        bool ok = ok_k && (uint32_t(hi) < uint32_t(Hi)) && (uint32_t(wi) < uint32_t(Wi));\n"
       << "        int32_t voff = ok ? (a_base_n0[i] + hi * sh_b + wi * sw_b + ci_off_b) : int32_t(0x80000000);\n"
       << "        *reinterpret_cast<i32x4*>(&lds_a[tenon_kp2_lds_off(ld_r0 + i * 32, ld_c)]) = tenon_raw_buf_load(rsrc_x, voff, 0, 0);\n"
       << "      }\n"
       << "      #pragma unroll\n"
       << "      for (int i = 0; i < 4; ++i) {\n"
       << "        int32_t voff = ok_k ? (b_voff0 + i * b_step + kt * 128) : int32_t(0x80000000);\n"
       << "        *reinterpret_cast<i32x4*>(&lds_b[tenon_kp2_lds_off(ld_r0 + i * 32, ld_c)]) = tenon_raw_buf_load(rsrc_w, voff, 0, 0);\n"
       << "      }\n"
       << "      __syncthreads();\n"
       << "      #pragma unroll\n"
       << "      for (int half = 0; half < 2; ++half) {\n"
       << "        int c = half * 4 + lc0;\n"
       << "        i32x4 da[4], db[4];\n"
       << "        #pragma unroll\n"
       << "        for (int mi = 0; mi < 4; ++mi) da[mi] = *reinterpret_cast<const i32x4*>(&lds_a[tenon_kp2_lds_off(wm * 64 + mi * 16 + lmn, c)]);\n"
       << "        #pragma unroll\n"
       << "        for (int ni = 0; ni < 4; ++ni) db[ni] = *reinterpret_cast<const i32x4*>(&lds_b[tenon_kp2_lds_off(wn * 64 + ni * 16 + lmn, c)]);\n"
       << "        #pragma unroll\n"
       << "        for (int mi = 0; mi < 4; ++mi) {\n"
       << "          " << v8_t << " av = __builtin_bit_cast(" << v8_t << ", da[mi]);\n"
       << "          " << v4_t << " a0 = {av[0], av[1], av[2], av[3]}, a1 = {av[4], av[5], av[6], av[7]};\n"
       << "          #pragma unroll\n"
       << "          for (int ni = 0; ni < 4; ++ni) {\n"
       << "            " << v8_t << " bv = __builtin_bit_cast(" << v8_t << ", db[ni]);\n"
       << "            " << v4_t << " b0 = {bv[0], bv[1], bv[2], bv[3]}, b1 = {bv[4], bv[5], bv[6], bv[7]};\n"
       << "            acc[mi][ni] = " << mfma_fn << "(b0, a0, acc[mi][ni], 0, 0, 0);\n"
       << "            acc[mi][ni] = " << mfma_fn << "(b1, a1, acc[mi][ni], 0, 0, 0);\n"
       << "          }\n"
       << "        }\n"
       << "      }\n"
       << "      __syncthreads();\n"
       << "    }\n";
  }

  // Typed bias load helper for KP2 epilogue (supports f32, f16, bf16 bias_ptr regardless of output dtype).
  const std::string bv_v4_t = (bias_dt == ScalarDType::F32)
      ? "f32x4"
      : ((bias_dt == ScalarDType::BF16) ? "i16x4" : "f16x4");
  const std::string bv_zero = (bias_dt == ScalarDType::F32)
      ? "f32x4{0.0f, 0.0f, 0.0f, 0.0f}"
      : (bv_v4_t + "{0, 0, 0, 0}");
  const std::string bv_elem_to_f32 = (bias_dt == ScalarDType::F32)
      ? "bv[ni][i]"
      : ((bias_dt == ScalarDType::BF16) ? "bf16_to_f32(static_cast<uint16_t>(bv[ni][i]))"
                                        : "float(bv[ni][i])");

  os << "  }\n"
     << "  if (fast_kp2 || fast_ci8) {\n"
     << "    const u32x4 rsrc_y = tenon_make_rsrc(out_ptr, static_cast<uint32_t>(int64_t(M_gemm) * Co * 2));\n"
     << "    const int m_off = lane & 15, n_grp = (lane >> 4) * 4;\n";
  if (has_bias) {
    os << "    " << bv_v4_t << " bv[4];\n"
       << "    #pragma unroll\n"
       << "    for (int ni = 0; ni < 4; ++ni) {\n"
       << "      int c_col_b = bn_base + wn * 64 + ni * 16 + n_grp;\n"
       << "      bv[ni] = (c_col_b + 3 < Co) ? *reinterpret_cast<const " << bv_v4_t << "*>(&bias_ptr[c_col_b]) : " << bv_zero << ";\n"
       << "    }\n";
  }
  os << "    if (((Co & 7) == 0) && ((reinterpret_cast<uintptr_t>(out_ptr) & 15) == 0)) {\n"
     << "      __syncthreads();\n"
     << "      " << ctype << "* lds_half = (wm == 0) ? lds_a : lds_b;\n"
     << "      #pragma unroll\n"
     << "      for (int mi = 0; mi < 4; ++mi) {\n"
     << "        int r_l = mi * 16 + m_off;\n"
     << "        #pragma unroll\n"
     << "        for (int ni = 0; ni < 4; ++ni) {\n"
     << "          int col_l = wn * 64 + ni * 16 + n_grp;\n";
  if (is_bf16) {
    os << "          uint16_t ov[4];\n"
       << "          #pragma unroll\n"
       << "          for (int i = 0; i < 4; ++i) {\n"
       << "            float v = acc[mi][ni][i]" << (has_bias ? (" + " + bv_elem_to_f32) : "") << ";\n"
       << (has_relu ? "            v = fmaxf(v, 0.0f);\n" : "")
       << "            ov[i] = f32_to_bf16(v);\n"
       << "          }\n"
       << "          *reinterpret_cast<int64_t*>(&lds_half[r_l * 128 + (col_l ^ ((r_l & 7) << 3))]) = *reinterpret_cast<const int64_t*>(ov);\n";
  } else {
    os << "          f16x4 ov;\n"
       << "          #pragma unroll\n"
       << "          for (int i = 0; i < 4; ++i) {\n"
       << "            float v = acc[mi][ni][i]" << (has_bias ? (" + " + bv_elem_to_f32) : "") << ";\n"
       << (has_relu ? "            v = fmaxf(v, 0.0f);\n" : "")
       << "            ov[i] = _Float16(v);\n"
       << "          }\n"
       << "          *reinterpret_cast<int64_t*>(&lds_half[r_l * 128 + (col_l ^ ((r_l & 7) << 3))]) = __builtin_bit_cast(int64_t, ov);\n";
  }
  os << "        }\n"
     << "      }\n"
     << "      __syncthreads();\n"
     << "      const int tr = tid >> 4, tc = (tid & 15) * 8, gcol = bn_base + tc;\n"
     << "      const bool cok = (gcol + 7 < Co);\n"
     << "      #pragma unroll\n"
     << "      for (int st = 0; st < 4; ++st) {\n"
     << "        int r_l = tr + st * 16, swz = tc ^ ((r_l & 7) << 3);\n"
     << "        int gr0 = bm_base + r_l, gr1 = gr0 + 64;\n"
     << "        i32x4 va = *reinterpret_cast<const i32x4*>(&lds_a[r_l * 128 + swz]);\n"
     << "        i32x4 vb = *reinterpret_cast<const i32x4*>(&lds_b[r_l * 128 + swz]);\n"
     << "        int32_t va_off = (cok && gr0 < M_gemm) ? ((gr0 * Co + gcol) * 2) : int32_t(0x80000000);\n"
     << "        int32_t vb_off = (cok && gr1 < M_gemm) ? ((gr1 * Co + gcol) * 2) : int32_t(0x80000000);\n"
     << "        tenon_raw_buf_store_x4(va, rsrc_y, va_off, 0, 2);\n"
     << "        tenon_raw_buf_store_x4(vb, rsrc_y, vb_off, 0, 2);\n"
     << "      }\n"
     << "    } else {\n"
     << "      #pragma unroll\n"
     << "      for (int mi = 0; mi < 4; ++mi) {\n"
     << "        int c_row = bm_base + wm * 64 + mi * 16 + m_off;\n"
     << "        int32_t row_off = (c_row < M_gemm) ? (c_row * Co * 2) : int32_t(0x80000000);\n"
     << "        #pragma unroll\n"
     << "        for (int ni = 0; ni < 4; ++ni) {\n"
     << "          int c_col = bn_base + wn * 64 + ni * 16 + n_grp;\n"
     << "          int32_t voff = (c_col + 3 < Co) ? (row_off + c_col * 2) : int32_t(0x80000000);\n";
  if (is_bf16) {
    os << "          uint16_t ov[4];\n"
       << "          #pragma unroll\n"
       << "          for (int i = 0; i < 4; ++i) {\n"
       << "            float v = acc[mi][ni][i]" << (has_bias ? (" + " + bv_elem_to_f32) : "") << ";\n"
       << (has_relu ? "            v = fmaxf(v, 0.0f);\n" : "")
       << "            ov[i] = f32_to_bf16(v);\n"
       << "          }\n"
       << "          tenon_raw_buf_store_x2(*reinterpret_cast<const int64_t*>(ov), rsrc_y, voff, 0, 2);\n";
  } else {
    os << "          f16x4 ov;\n"
       << "          #pragma unroll\n"
       << "          for (int i = 0; i < 4; ++i) {\n"
       << "            float v = acc[mi][ni][i]" << (has_bias ? (" + " + bv_elem_to_f32) : "") << ";\n"
       << (has_relu ? "            v = fmaxf(v, 0.0f);\n" : "")
       << "            ov[i] = _Float16(v);\n"
       << "          }\n"
       << "          tenon_raw_buf_store_x2(__builtin_bit_cast(int64_t, ov), rsrc_y, voff, 0, 2);\n";
  }
  os << "        }\n"
     << "      }\n"
     << "    }\n"
     << "    return;\n"
     << "  }\n";

  // Fallback general scalar-LDS path when Ci % 8 != 0 or unaligned
  os << "  const int lane_rc = lane & 15, lane_k = (lane >> 4) * 4;\n"
     << "  for (int k0 = 0; k0 < K_gemm; k0 += BK) {\n"
     << "    #pragma nounroll\n"
     << "    for (int idx = tid; idx < BM * BK; idx += 256) {\n"
     << "      int r = idx / BK, c = idx % BK, gm = bm_base + r, gk = k0 + c;\n";
  if (is_1x1) {
    os << "      lds_a[tenon_kp2_lds_off(r, c >> 3) + (c & 7)] = (gm < M_gemm && gk < K_gemm) ? x_ptr[int64_t(gm) * Ci + gk] : " << ctype << "(0);\n";
  } else {
    os << "      bool ok_mk = (gm < M_gemm && gk < K_gemm);\n"
       << "      int gm_s = ok_mk ? gm : 0, gk_s = ok_mk ? gk : 0;\n"
       << "      int n_i = gm_s / (Ho * Wo), rem = gm_s % (Ho * Wo), ho = rem / Wo, wo = rem % Wo;\n"
       << "      int k_sp = gk_s / Ci, ci = gk_s % Ci, kh = k_sp / KW, kw = k_sp % KW;\n"
       << "      int hi = ho * SH - PH + kh, wi = wo * SW - PW + kw;\n"
       << "      bool ok = ok_mk && (hi >= 0 && hi < Hi && wi >= 0 && wi < Wi);\n"
       << "      lds_a[tenon_kp2_lds_off(r, c >> 3) + (c & 7)] = ok ? x_ptr[((int64_t(n_i) * Hi + hi) * Wi + wi) * Ci + ci] : " << ctype << "(0);\n";
  }
  os << "      asm volatile(\"s_waitcnt lgkmcnt(0)\" ::: \"memory\");\n"
     << "    }\n"
     << "    #pragma nounroll\n"
     << "    for (int idx = tid; idx < BN * BK; idx += 256) {\n"
     << "      int r = idx / BK, c = idx % BK, co = bn_base + r, gk = k0 + c;\n"
     << "      lds_b[tenon_kp2_lds_off(r, c >> 3) + (c & 7)] = (co < Co && gk < K_gemm) ? w_ptr[int64_t(co) * K_gemm + gk] : " << ctype << "(0);\n"
     << "      asm volatile(\"s_waitcnt lgkmcnt(0)\" ::: \"memory\");\n"
     << "    }\n"
     << "    __syncthreads();\n"
     << "    #pragma nounroll\n"
     << "    for (int kk = 0; kk < 4; ++kk) {\n"
     << "      const int k_off = kk * 16 + lane_k;\n"
     << "      for (int mi = 0; mi < 4; ++mi) {\n"
     << "        " << v4_t << " fa;\n"
     << "        for (int ki = 0; ki < 4; ++ki) fa[ki] = lds_a[tenon_kp2_lds_off(wm * 64 + mi * 16 + lane_rc, (k_off + ki) >> 3) + ((k_off + ki) & 7)];\n"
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
     << "  for (int mi = 0; mi < 4; ++mi) {\n"
     << "    int c_row = bm_base + wm * 64 + mi * 16 + m_off;\n"
     << "    if (c_row < M_gemm) {\n"
     << "      for (int ni = 0; ni < 4; ++ni) {\n"
     << "        int c_col_b = bn_base + wn * 64 + ni * 16 + n_grp;\n"
     << "        for (int i = 0; i < 4; ++i) {\n"
     << "          int co = c_col_b + i;\n"
     << "          if (co < Co) {\n"
     << "            float v = acc[mi][ni][i]" << (has_bias ? (" + " + bias_to_f32_expr("bias_ptr[co]", bias_dt)) : "") << ";\n"
     << (has_relu ? "            v = fmaxf(v, 0.0f);\n" : "")
     << "            out_ptr[int64_t(c_row) * Co + co] = " << (is_bf16 ? "f32_to_bf16(v)" : (ctype + "(v)")) << ";\n"
     << "          }\n        }\n      }\n    }\n  }\n}\n";

  TranslateResult tr;
  tr.ok = true;
  tr.hip_source = os.str();
  tr.backend_path = is_1x1
      ? ("hip_conv2d_1x1_kp2_" + sc.swizzle_mode)
      : ("hip_conv2d_hoisted_kp2_" + sc.swizzle_mode);
  tr.launch_spec = build_launch_spec(mod, spec, tr.backend_path);
  finalize_writable_slots(entry, tr.launch_spec);
  return tr;
}

TranslateResult emit_conv2d_nhwc_structural(func::FuncOp entry,
                                           DictionaryAttr plan,
                                           const AmdTargetSpec &spec) {
  AmdModuleIR mod = build_module_ir_from_func(entry, spec);
  auto &sc = mod.schedule;
  sc.bm = dict_i64(plan, "bm", 128);
  sc.bn = dict_i64(plan, "bn", 128);
  sc.bk = dict_i64(plan, "bk", 64);
  sc.waves_m = dict_i64(plan, "waves_m", 2);
  sc.waves_n = dict_i64(plan, "waves_n", 2);
  sc.num_waves = dict_i64(plan, "num_waves", 4);
  sc.block_x = dict_i64(plan, "block_x", 256);
  sc.stages = dict_i64(plan, "stages", 1);
  sc.pad_elems = dict_i64(plan, "pad_elems", 0);
  sc.lds_bytes = dict_i64(plan, "lds_bytes", 32768);
  sc.swizzle_mode = dict_str(plan, "swizzle_mode", "xor8_b128");
  sc.vec_load_elems = dict_i64(plan, "vec_load", 8);
  sc.vec_store_elems = dict_i64(plan, "vec_store", 4);
  sc.vec_width = std::min<int64_t>(4, sc.vec_load_elems);
  sc.use_pipeline = dict_bool(plan, "use_pipeline", true);
  sc.use_conv_hoist = dict_bool(plan, "use_conv_hoist", true);
  sc.use_reg_double_buf = dict_bool(plan, "use_reg_double_buf", true);
  sc.use_sched_barrier = dict_bool(plan, "use_sched_barrier", true);
  sc.sched_rounds = dict_i64(plan, "sched_rounds", 1);
  sc.xcd_group_m = dict_i64(plan, "xcd_group_m", 6);
  sc.use_xcd_swizzle = dict_bool(plan, "use_xcd_swizzle", false);
  sc.conv_is_1x1_gemm = dict_bool(plan, "is_1x1_gemm", false);
  sc.mfma_m = spec.mfma_m;
  sc.mfma_n = spec.mfma_n;
  sc.mfma_k = spec.mfma_k;

  const std::string layout = dict_str(plan, "layout", "nhwc");
  if (layout == "nchw")
    return emit_conv2d_nchw_kp2_structural(entry, plan, spec);

  const int64_t kh = dict_i64(plan, "kh", 3), kw = dict_i64(plan, "kw", 3);
  const int64_t dh = dict_i64(plan, "dh", 1), dw = dict_i64(plan, "dw", 1);
  const bool use_kp2 =
      (sc.bm == 128 && sc.bn == 128 && sc.bk == 64 && sc.stages == 1 &&
       sc.waves_m == 2 && sc.waves_n == 2 && sc.block_x == 256 &&
       sc.mfma_m == 16 && sc.mfma_n == 16 && sc.mfma_k == 16 &&
       sc.use_pipeline && sc.use_sched_barrier && sc.use_conv_hoist &&
       sc.vec_load_elems == 8 && sc.vec_store_elems >= 4 &&
       (sc.swizzle_mode == "xor8" || sc.swizzle_mode == "xor8_b128") &&
       (sc.conv_is_1x1_gemm || (kh * kw <= 9 && dh == 1 && dw == 1)));
  if (use_kp2)
    return emit_conv2d_nhwc_kp2_structural(entry, plan, mod, spec);

  const std::string dtype = dict_str(plan, "dtype", "f16");
  const bool is_bf16 = (dtype == "bf16");
  const std::string ctype = is_bf16 ? "uint16_t" : "_Float16";
  const std::string in_vec = is_bf16 ? "i16x4" : "f16x4";
  const std::string mfma_fn = is_bf16
      ? std::string(spec.mfma_bf16_intrinsic)
      : std::string(spec.mfma_f16_intrinsic);
  const std::string vreg_t = (sc.vec_load_elems == 8)
      ? "uint4"
      : ((sc.vec_load_elems == 4) ? "uint2" : ctype);
  const int swz_mode = (sc.swizzle_mode == "xor8_b128") ? 2 : ((sc.swizzle_mode == "xor8") ? 1 : 0);
  const int64_t tm = (sc.bm / sc.waves_m) / sc.mfma_m;
  const int64_t tn = (sc.bn / sc.waves_n) / sc.mfma_n;
  const int64_t tk = sc.bk / sc.mfma_k;
  const int64_t align_bytes = (sc.vec_load_elems == 8) ? 16 : ((sc.vec_load_elems == 4) ? 8 : 2);
  const int64_t mfma_grp = std::max<int64_t>(1, (tm * tn) / 4);
  const std::string zero_mask = (sc.vec_load_elems == 8)
      ? (vreg_t + "{v.x & m, v.y & m, v.z & m, v.w & m}")
      : (vreg_t + "{v.x & m, v.y & m}");

  const int64_t x_arg = dict_i64(plan, "x_arg", 0);
  const int64_t w_arg = dict_i64(plan, "w_arg", 1);
  const int64_t out_arg = dict_i64(plan, "out_arg", 2);
  const int64_t bias_arg = dict_i64(plan, "bias_arg", -1);
  const bool has_bias = dict_bool(plan, "has_bias", false) && (bias_arg >= 0);
  const bool has_relu = dict_bool(plan, "has_relu", false);

  const std::string pX = arg_name_by_idx(mod, x_arg, "x_ptr");
  const std::string pW = arg_name_by_idx(mod, w_arg, "w_ptr");
  const std::string pOut = arg_name_by_idx(mod, out_arg, "out_ptr");
  const std::string pBias = has_bias ? arg_name_by_idx(mod, bias_arg, "bias_ptr") : "";
  const ScalarDType bias_dt = has_bias
      ? arg_dtype_by_idx(mod, bias_arg, is_bf16 ? ScalarDType::BF16 : ScalarDType::F16)
      : ScalarDType::F32;

  const int64_t sh = dict_i64(plan, "sh", 1), sw = dict_i64(plan, "sw", 1);
  const int64_t ph = dict_i64(plan, "ph", 1), pw = dict_i64(plan, "pw", 1);
  const bool lb2 = sc.use_conv_hoist && (sc.bm >= 128 && sc.bn >= 128 && sc.bk <= 32 && sc.block_x == 256);

  std::ostringstream os;
  os << hip_kernel_preamble(mod, spec);
  os << "extern \"C\" __global__ __launch_bounds__(" << sc.block_x << (lb2 ? ", 2" : "") << ") void "
     << mod.kernel_name << "(" << hip_param_decl(mod) << ") {\n"
     << "  constexpr int BM = " << sc.bm << ", BN = " << sc.bn << ", BK = " << sc.bk << ", BLOCK_X = " << sc.block_x << ";\n"
     << "  constexpr int MFMA_M = " << sc.mfma_m << ", MFMA_N = " << sc.mfma_n << ", MFMA_K = " << sc.mfma_k << ", STAGES = " << sc.stages << ";\n"
     << "  constexpr int WAVES_M = " << sc.waves_m << ", WAVES_N = " << sc.waves_n << ", TM = " << tm << ", TN = " << tn << ", TK = " << tk << ";\n"
     << "  constexpr int LDS_LD = BK + " << sc.pad_elems << ", SWZ_MODE = " << swz_mode << ", VEC_L = " << sc.vec_load_elems << ", VEC_S = " << sc.vec_store_elems << ";\n"
     << "  constexpr int KH = " << kh << ", KW = " << kw << ", SH = " << sh << ", SW = " << sw << ", PH = " << ph << ", PW = " << pw << ";\n"
     << "  constexpr bool USE_HOIST = " << (sc.use_conv_hoist ? "true" : "false") << ", IS_1X1 = " << (sc.conv_is_1x1_gemm ? "true" : "false") << ";\n"
     << "  constexpr int A_ITERS = (BM * BK + BLOCK_X * VEC_L - 1) / (BLOCK_X * VEC_L), B_ITERS = (BN * BK + BLOCK_X * VEC_L - 1) / (BLOCK_X * VEC_L);\n"
     << "  __shared__ " << ctype << " lds_A[STAGES][BM * LDS_LD], lds_B[STAGES][BN * LDS_LD];\n"
     << "  const int tid = threadIdx.x, wid = tid >> 6, lane = tid & 63, wm = wid / WAVES_N, wn = wid % WAVES_N;\n";

  emit_mut_alias_if_missing(os, mod, "x_ptr", std::string("const ") + ctype + "*", pX);
  emit_mut_alias_if_missing(os, mod, "w_ptr", std::string("const ") + ctype + "*", pW);
  emit_mut_alias_if_missing(os, mod, "out_ptr", ctype + "*", pOut);
  if (has_bias)
    emit_mut_alias_if_missing(os, mod, "bias_ptr",
                              std::string("const ") + scalar_ctype_str(bias_dt) + "*", pBias);
  emit_dim_alias(os, mod, plan, "Co", "co_arg", "co_val", 64);
  emit_dim_alias(os, mod, plan, "Ci", "ci_arg", "ci_val", 64);
  emit_dim_alias(os, mod, plan, "Hi", "hi_arg", "hi_val", 56);
  emit_dim_alias(os, mod, plan, "Wi", "wi_arg", "wi_val", 56);
  emit_dim_alias(os, mod, plan, "Ho", "ho_arg", "ho_val", 56);
  emit_dim_alias(os, mod, plan, "Wo", "wo_arg", "wo_val", 56);
  emit_dim_alias(os, mod, plan, "N", "n_arg", "n_val", 1);

  os << "  const int M_gemm = N * Ho * Wo, K_gemm = KH * KW * Ci;\n"
     << "  const int num_pid_m = (M_gemm + BM - 1) / BM, num_pid_n = (Co + BN - 1) / BN, pid = blockIdx.y * gridDim.x + blockIdx.x;\n"
     << "  if (pid >= num_pid_m * num_pid_n || K_gemm <= 0) return;\n"
     << "  constexpr int GROUP_M = " << std::max<int64_t>(1, sc.xcd_group_m) << ";\n"
     << "  const int num_pid_in_group = GROUP_M * num_pid_n, group_id = pid / num_pid_in_group;\n"
     << "  const int first_pid_m = group_id * GROUP_M, group_size_m = min(num_pid_m - first_pid_m, GROUP_M);\n"
     << "  const int m0 = (first_pid_m + (pid % group_size_m)) * BM, n0 = ((pid % num_pid_in_group) / group_size_m) * BN;\n"
     << "  f32x4 acc[TM][TN];\n"
     << "  #pragma unroll\n"
     << "  for (int i = 0; i < TM; ++i) {\n"
     << "    #pragma unroll\n"
     << "    for (int j = 0; j < TN; ++j) acc[i][j] = {0,0,0,0};\n"
     << "  }\n"
     << "  auto lds_idx = [&](int r, int c) __attribute__((always_inline)) -> int {\n"
     << "    if constexpr (SWZ_MODE == 2) return lds_swz_b128_idx(r, c, BK);\n"
     << "    else if constexpr (SWZ_MODE == 1) return lds_swz_idx(r, c, BK);\n"
     << "    else return r * LDS_LD + c;\n"
     << "  };\n";

  auto emit_store_lds = [&](const char *fn, const char *arr, const char *rows, const char *iters) {
    os << "  auto " << fn << " = [&](int stg, const " << vreg_t << " reg[" << iters << "]) __attribute__((always_inline)) {\n"
       << "    #pragma unroll\n"
       << "    for (int u = 0; u < " << iters << "; ++u) {\n"
       << "      int idx = tid * VEC_L + u * (BLOCK_X * VEC_L), r = idx / BK, c = idx % BK;\n"
       << "      if (((" << rows << " * BK) % (BLOCK_X * VEC_L) == 0) || (idx < " << rows << " * BK)) {\n";
    if (sc.vec_load_elems == 8) {
      os << (swz_mode == 2
          ? (std::string("        *reinterpret_cast<uint4*>(&") + arr + "[stg][lds_idx(r, c)]) = reg[u];\n")
          : (std::string("        *reinterpret_cast<uint2*>(&") + arr + "[stg][lds_idx(r, c)]) = uint2{reg[u].x, reg[u].y};\n"
             "        *reinterpret_cast<uint2*>(&" + arr + "[stg][lds_idx(r, c + 4)]) = uint2{reg[u].z, reg[u].w};\n"));
    } else if (sc.vec_load_elems == 4) {
      os << "        *reinterpret_cast<uint2*>(&" << arr << "[stg][lds_idx(r, c)]) = reg[u];\n";
    } else {
      os << "        " << arr << "[stg][lds_idx(r, c)] = reg[u];\n";
    }
    os << "      }\n    }\n  };\n";
  };
  emit_store_lds("store_a_lds", "lds_A", "BM", "A_ITERS");
  emit_store_lds("store_b_lds", "lds_B", "BN", "B_ITERS");

  os << "  const int lane_rc = lane & 15, lane_k = (lane >> 4) * 4;\n"
     << "  auto compute_kk = [&](int cur_stg, bool has_prefetch) __attribute__((always_inline)) {\n";
  if (sc.use_reg_double_buf) {
    os << "    " << in_vec << " fa[2][TM], fb[2][TN];\n"
       << "    auto load_frag = [&](int buf, int kk) __attribute__((always_inline)) {\n"
       << "      const int k_off = kk * MFMA_K + lane_k;\n"
       << "      #pragma unroll\n"
       << "      for (int mi = 0; mi < TM; ++mi) fa[buf][mi] = *reinterpret_cast<const " << in_vec << "*>(&lds_A[cur_stg][lds_idx(wm * (TM * MFMA_M) + mi * MFMA_M + lane_rc, k_off)]);\n"
       << "      #pragma unroll\n"
       << "      for (int ni = 0; ni < TN; ++ni) fb[buf][ni] = *reinterpret_cast<const " << in_vec << "*>(&lds_B[cur_stg][lds_idx(wn * (TN * MFMA_N) + ni * MFMA_N + lane_rc, k_off)]);\n"
       << "    };\n"
       << "    load_frag(0, 0);\n"
       << "    #pragma unroll\n"
       << "    for (int kk = 0; kk < TK; ++kk) {\n"
       << "      const int cur = kk & 1;\n"
       << "      if (kk + 1 < TK) load_frag(cur ^ 1, kk + 1);\n"
       << "      #pragma unroll\n"
       << "      for (int mi = 0; mi < TM; ++mi) {\n"
       << "        #pragma unroll\n"
       << "        for (int ni = 0; ni < TN; ++ni)\n"
       << "          acc[mi][ni] = " << mfma_fn << "(fa[cur][mi], fb[cur][ni], acc[mi][ni], 0, 0, 0);\n"
       << "      }\n";
    if (sc.use_sched_barrier) {
      int rounds = (sc.sched_rounds >= 2) ? 2 : 1;
      for (int r = 0; r < rounds; ++r) {
        os << "      if (" << (r == 0 ? "has_prefetch && kk == 0" : "has_prefetch") << ") __builtin_amdgcn_sched_group_barrier(0x0020, 1, 0);\n"
           << "      __builtin_amdgcn_sched_group_barrier(0x0008, " << mfma_grp << ", 0);\n"
           << "      if (kk + 1 < TK) __builtin_amdgcn_sched_group_barrier(0x0100, 1, 0);\n"
           << "      __builtin_amdgcn_sched_group_barrier(0x0008, " << mfma_grp << ", 0);\n";
      }
    }
    os << "      (void)has_prefetch;\n    }\n";
  } else {
    os << "    (void)has_prefetch;\n"
       << "    #pragma unroll\n"
       << "    for (int kk = 0; kk < TK; ++kk) {\n"
       << "      " << in_vec << " fa[TM], fb[TN]; const int k_off = kk * MFMA_K + lane_k;\n"
       << "      #pragma unroll\n"
       << "      for (int mi = 0; mi < TM; ++mi) fa[mi] = *reinterpret_cast<const " << in_vec << "*>(&lds_A[cur_stg][lds_idx(wm * (TM * MFMA_M) + mi * MFMA_M + lane_rc, k_off)]);\n"
       << "      #pragma unroll\n"
       << "      for (int ni = 0; ni < TN; ++ni) fb[ni] = *reinterpret_cast<const " << in_vec << "*>(&lds_B[cur_stg][lds_idx(wn * (TN * MFMA_N) + ni * MFMA_N + lane_rc, k_off)]);\n"
       << "      #pragma unroll\n"
       << "      for (int mi = 0; mi < TM; ++mi) {\n"
       << "        #pragma unroll\n"
       << "        for (int ni = 0; ni < TN; ++ni) acc[mi][ni] = " << mfma_fn << "(fa[mi], fb[ni], acc[mi][ni], 0, 0, 0);\n"
       << "      }\n"
       << "    }\n";
  }
  os << "  };\n";

  const bool emit_fast_vec = sc.use_conv_hoist && (sc.vec_load_elems >= 4);
  if (emit_fast_vec) {
    os << "  const bool ptr_al = (((reinterpret_cast<uintptr_t>(x_ptr) | reinterpret_cast<uintptr_t>(w_ptr)) & " << (align_bytes - 1) << ") == 0);\n"
       << "  const bool fast_vec = ptr_al && ((Ci & (VEC_L - 1)) == 0) && ((K_gemm & (VEC_L - 1)) == 0);\n"
       << "  if (fast_vec) {\n"
       << "    const " << ctype << "* _t_bp[B_ITERS]; bool _t_brok[B_ITERS];\n"
       << "    #pragma unroll\n"
       << "    for (int u = 0; u < B_ITERS; ++u) {\n"
       << "      int idx = tid * VEC_L + u * (BLOCK_X * VEC_L), r = idx / BK, c = idx % BK, co = n0 + r;\n"
       << "      _t_brok[u] = (((BN * BK) % (BLOCK_X * VEC_L) == 0) || idx < BN * BK) && (co < Co);\n"
       << "      _t_bp[u] = _t_brok[u] ? (w_ptr + int64_t(co) * K_gemm + c) : w_ptr;\n"
       << "    }\n"
       << "    auto load_b = [&](int k0, " << vreg_t << " b_reg[B_ITERS], bool ktail) __attribute__((always_inline)) {\n"
       << "      #pragma unroll\n"
       << "      for (int u = 0; u < B_ITERS; ++u) {\n"
       << "        int c = (tid * VEC_L + u * (BLOCK_X * VEC_L)) % BK;\n"
       << "        bool ok = _t_brok[u] && (!ktail || (k0 + c < K_gemm));\n"
       << "        " << vreg_t << " v = *reinterpret_cast<const " << vreg_t << "*>(__builtin_assume_aligned(ok ? (_t_bp[u] + k0) : w_ptr, " << align_bytes << "));\n"
       << "        uint32_t m = ok ? 0xffffffffu : 0u; b_reg[u] = " << zero_mask << ";\n"
       << "      }\n    };\n"
       << "    if constexpr (IS_1X1) {\n"
       << "      const " << ctype << "* _t_ap[A_ITERS]; bool _t_arok[A_ITERS];\n"
       << "      #pragma unroll\n"
       << "      for (int u = 0; u < A_ITERS; ++u) {\n"
       << "        int idx = tid * VEC_L + u * (BLOCK_X * VEC_L), r = idx / BK, c = idx % BK, gm = m0 + r;\n"
       << "        _t_arok[u] = (((BM * BK) % (BLOCK_X * VEC_L) == 0) || idx < BM * BK) && (gm < M_gemm);\n"
       << "        _t_ap[u] = _t_arok[u] ? (x_ptr + int64_t(gm) * Ci + c) : x_ptr;\n"
       << "      }\n"
       << "      auto load_a_1x1 = [&](int k0, " << vreg_t << " a_reg[A_ITERS], bool ktail) __attribute__((always_inline)) {\n"
       << "        #pragma unroll\n"
       << "        for (int u = 0; u < A_ITERS; ++u) {\n"
       << "          int c = (tid * VEC_L + u * (BLOCK_X * VEC_L)) % BK;\n"
       << "          bool ok = _t_arok[u] && (!ktail || (k0 + c < K_gemm));\n"
       << "          " << vreg_t << " v = *reinterpret_cast<const " << vreg_t << "*>(__builtin_assume_aligned(ok ? (_t_ap[u] + k0) : x_ptr, " << align_bytes << "));\n"
       << "          uint32_t m = ok ? 0xffffffffu : 0u; a_reg[u] = " << zero_mask << ";\n"
       << "        }\n      };\n";
    emit_conv_pipeline_loop(os, sc.use_pipeline, sc.stages, vreg_t,
                            "load_a_1x1(kn, a_nxt, false)", "load_a_1x1(kn, a_nxt, true)", false);

    os << "    } else {\n"
       << "      const int HoWo = Ho * Wo;\n"
       << "      const int64_t stride_n = int64_t(Hi) * Wi * Ci, stride_h = int64_t(Wi) * Ci;\n"
       << "      int32_t _t_h0[A_ITERS], _t_w0[A_ITERS];\n"
       << "      int64_t _t_noff[A_ITERS];\n"
       << "      #pragma unroll\n"
       << "      for (int u = 0; u < A_ITERS; ++u) {\n"
       << "        int idx = tid * VEC_L + u * (BLOCK_X * VEC_L), r = idx / BK, gm = m0 + r;\n"
       << "        bool rok = (((BM * BK) % (BLOCK_X * VEC_L) == 0) || idx < BM * BK) && (gm < M_gemm);\n"
       << "        int gm_s = rok ? gm : 0, n_i = gm_s / HoWo, rem = gm_s % HoWo, ho = rem / Wo, wo = rem % Wo;\n"
       << "        _t_noff[u] = int64_t(n_i) * stride_n; _t_h0[u] = rok ? (ho * SH - PH) : (-KH - 1); _t_w0[u] = wo * SW - PW;\n"
       << "      }\n"
       << "      const bool ci_div_bk = ((Ci % BK) == 0);\n"
       << "      auto load_a_spatial = [&](int k0, int kh_c, int kw_c, int ci_b, " << vreg_t << " a_reg[A_ITERS], bool ktail) __attribute__((always_inline)) {\n"
       << "        constexpr bool SAME_C = ((BLOCK_X * VEC_L) % BK == 0);\n"
       << "        const int c0 = (tid * VEC_L) % BK;\n"
       << "        int kh0 = kh_c, kw0 = kw_c, ci0 = ci_b + c0; bool ok_k0 = true;\n"
       << "        if (!ci_div_bk && SAME_C) {\n"
       << "          int gk = k0 + c0; ok_k0 = (!ktail || gk < K_gemm);\n"
       << "          int gk_s = ok_k0 ? gk : 0, k_sp = gk_s / Ci; ci0 = gk_s % Ci; kh0 = k_sp / KW; kw0 = k_sp % KW;\n"
       << "        }\n"
       << "        #pragma unroll\n"
       << "        for (int u = 0; u < A_ITERS; ++u) {\n"
       << "          int kh = kh0, kw = kw0, ci = ci0; bool ok_k = ok_k0;\n"
       << "          if constexpr (!SAME_C) {\n"
       << "            int c = (tid * VEC_L + u * (BLOCK_X * VEC_L)) % BK;\n"
       << "            if (ci_div_bk) { ci = ci_b + c; }\n"
       << "            else {\n"
       << "              int gk = k0 + c; ok_k = (!ktail || gk < K_gemm);\n"
       << "              int gk_s = ok_k ? gk : 0, k_sp = gk_s / Ci; ci = gk_s % Ci; kh = k_sp / KW; kw = k_sp % KW;\n"
       << "            }\n"
       << "          }\n"
       << "          int hi = _t_h0[u] + kh, wi = _t_w0[u] + kw;\n"
       << "          bool ok = ok_k && (uint32_t(hi) < uint32_t(Hi)) && (uint32_t(wi) < uint32_t(Wi));\n"
       << "          const " << ctype << "* p = ok ? (x_ptr + _t_noff[u] + int64_t(hi) * stride_h + int64_t(wi) * Ci + ci) : x_ptr;\n"
       << "          " << vreg_t << " v = *reinterpret_cast<const " << vreg_t << "*>(__builtin_assume_aligned(p, " << align_bytes << "));\n"
       << "          uint32_t m = ok ? 0xffffffffu : 0u; a_reg[u] = " << zero_mask << ";\n"
       << "        }\n      };\n";
    emit_conv_pipeline_loop(os, sc.use_pipeline, sc.stages, vreg_t,
                            "load_a_spatial(kn, kh_c, kw_c, ci_b, a_nxt, false)",
                            "load_a_spatial(kn, kh_c, kw_c, ci_b, a_nxt, true)", true);
    os << "    }\n  } else {\n";
  } else {
    os << "  {\n";
  }

  os << "    for (int k0 = 0; k0 < K_gemm; k0 += BK) {\n"
     << "      #pragma nounroll\n"
     << "      for (int idx = tid; idx < BM * BK; idx += BLOCK_X) {\n"
     << "        int r = idx / BK, c = idx % BK, gm = m0 + r, gk = k0 + c;\n"
     << "        bool ok_mk = (gm < M_gemm && gk < K_gemm);\n"
     << "        int gm_s = ok_mk ? gm : 0, gk_s = ok_mk ? gk : 0;\n"
     << "        int n_i = gm_s / (Ho * Wo), rem = gm_s % (Ho * Wo), ho = rem / Wo, wo = rem % Wo;\n"
     << "        int k_sp = gk_s / Ci, ci = gk_s % Ci, kh = k_sp / KW, kw = k_sp % KW;\n"
     << "        int hi = ho * SH - PH + kh, wi = wo * SW - PW + kw;\n"
     << "        bool ok = ok_mk && (hi >= 0 && hi < Hi && wi >= 0 && wi < Wi);\n"
     << "        lds_A[0][lds_idx(r, c)] = ok ? x_ptr[((int64_t(n_i) * Hi + hi) * Wi + wi) * Ci + ci] : " << ctype << "(0);\n"
     << "        asm volatile(\"s_waitcnt lgkmcnt(0)\" ::: \"memory\");\n"
     << "      }\n"
     << "      #pragma nounroll\n"
     << "      for (int idx = tid; idx < BN * BK; idx += BLOCK_X) {\n"
     << "        int r = idx / BK, c = idx % BK, co = n0 + r, gk = k0 + c;\n"
     << "        lds_B[0][lds_idx(r, c)] = (co < Co && gk < K_gemm) ? w_ptr[int64_t(co) * K_gemm + gk] : " << ctype << "(0);\n"
     << "        asm volatile(\"s_waitcnt lgkmcnt(0)\" ::: \"memory\");\n"
     << "      }\n"
     << "      __syncthreads();\n";
  if (emit_fast_vec) {
    os << "      #pragma unroll\n"
       << "      for (int kk = 0; kk < TK; ++kk) {\n"
       << "        const int k_off = kk * MFMA_K + lane_k;\n"
       << "        #pragma unroll\n"
       << "        for (int mi = 0; mi < TM; ++mi) {\n"
       << "          " << in_vec << " fa = *reinterpret_cast<const " << in_vec << "*>(&lds_A[0][lds_idx(wm * (TM * MFMA_M) + mi * MFMA_M + lane_rc, k_off)]);\n"
       << "          #pragma unroll\n"
       << "          for (int ni = 0; ni < TN; ++ni) acc[mi][ni] = " << mfma_fn << "(fa, *reinterpret_cast<const " << in_vec << "*>(&lds_B[0][lds_idx(wn * (TN * MFMA_N) + ni * MFMA_N + lane_rc, k_off)]), acc[mi][ni], 0, 0, 0);\n"
       << "        }\n"
       << "      }\n";
  } else {
    os << "      compute_kk(0, false);\n";
  }
  os << "      __syncthreads();\n"
     << "    }\n  }\n";

  os << "  const int r0 = m0 + wm * (TM * MFMA_M) + 4 * (lane >> 4), c0 = n0 + wn * (TN * MFMA_N) + (lane & 15);\n"
     << "  const bool fast_c = (VEC_S >= 4 && ((Co & 3) == 0) && (reinterpret_cast<uintptr_t>(out_ptr) & 7) == 0);\n"
     << "  if (fast_c) {\n";
  if (has_bias) {
    os << "    float bv[TN];\n"
       << "    #pragma unroll\n"
       << "    for (int ni = 0; ni < TN; ++ni) { int co = c0 + ni * MFMA_N; bv[ni] = (co < Co) ? "
       << bias_to_f32_expr("bias_ptr[co]", bias_dt) << " : 0.0f; }\n";
  }
  os << "    #pragma unroll\n"
     << "    for (int mi = 0; mi < TM; ++mi) {\n"
     << "      #pragma unroll\n"
     << "      for (int ni = 0; ni < TN; ++ni) {\n"
     << "        const int co = c0 + ni * MFMA_N, col4 = co & ~3;\n"
     << "        uint16_t h[4];\n"
     << "        #pragma unroll\n"
     << "        for (int i = 0; i < 4; ++i) {\n"
     << "          float v = acc[mi][ni][i]" << (has_bias ? " + bv[ni]" : "") << ";\n"
     << (has_relu ? "          v = fmaxf(v, 0.0f);\n" : "")
     << (is_bf16 ? "          h[i] = f32_to_bf16(v);\n" : "          _Float16 fv = _Float16(v); h[i] = *reinterpret_cast<const uint16_t*>(&fv);\n")
     << "        }\n"
     << "        const int out_r = r0 + mi * MFMA_M + (lane & 3);\n"
     << "        uint2 v2 = shfl_transpose_4x4_u16(h[0], h[1], h[2], h[3], lane);\n"
     << "        if (out_r < M_gemm && col4 + 3 < Co) *reinterpret_cast<uint2*>(&out_ptr[int64_t(out_r) * Co + col4]) = v2;\n"
     << "      }\n    }\n"
     << "  } else {\n"
     << "    #pragma unroll\n"
     << "    for (int mi = 0; mi < TM; ++mi) {\n"
     << "      #pragma unroll\n"
     << "      for (int ni = 0; ni < TN; ++ni) {\n"
     << "        int co = c0 + ni * MFMA_N;\n"
     << "        if (co < Co) {\n"
     << (has_bias ? ("          float bv = " + bias_to_f32_expr("bias_ptr[co]", bias_dt) + ";\n") : "")
     << "          #pragma unroll\n"
     << "          for (int i = 0; i < 4; ++i) {\n"
     << "            int gm = r0 + mi * MFMA_M + i;\n"
     << "            if (gm < M_gemm) {\n"
     << "              float v = acc[mi][ni][i]" << (has_bias ? " + bv" : "") << ";\n"
     << (has_relu ? "              v = fmaxf(v, 0.0f);\n" : "")
     << "              out_ptr[int64_t(gm) * Co + co] = " << (is_bf16 ? "f32_to_bf16(v)" : (ctype + "(v)")) << ";\n"
     << "            }\n          }\n        }\n      }\n    }\n  }\n}\n";

  TranslateResult tr;
  tr.ok = true;
  tr.hip_source = os.str();
  tr.backend_path = sc.conv_is_1x1_gemm
      ? ("hip_conv2d_1x1_gemm_" + sc.swizzle_mode)
      : (sc.use_conv_hoist ? ("hip_conv2d_hoisted_" + sc.swizzle_mode) : "hip_conv2d_nhwc_implicit_gemm_mfma");
  tr.launch_spec = build_launch_spec(mod, spec, tr.backend_path);
  finalize_writable_slots(entry, tr.launch_spec);
  return tr;
}

// ---------------------------------------------------------------------------
// 2. Structural Small-Matrix 4x4 Register-Resident Sinkhorn Emitter
// ---------------------------------------------------------------------------

TranslateResult emit_sinkhorn_reg_resident_structural(func::FuncOp entry,
                                                     DictionaryAttr plan,
                                                     const AmdTargetSpec &spec) {
  AmdModuleIR mod = build_module_ir_from_func(entry, spec);
  const bool is_bwd = dict_bool(plan, "is_bwd", false);
  const std::string mode = dict_str(plan, "mode", "deepseek");
  const bool is_exp = (mode == "exp");
  const int64_t n = dict_i64(plan, "n", 4);
  const int64_t iters = dict_i64(plan, "iters", 20);
  const double eps = dict_f64(plan, "eps", 1e-6);
  const bool fast_f4 = dict_bool(plan, "fast_f4", true) && (n == 4) && (!is_bwd || iters <= 24);
  const int64_t tpm = dict_i64(plan, "threads_per_mat", fast_f4 ? 4 : ((n <= 4) ? 16 : 64));
  const int64_t block_x = dict_i64(plan, "block_x", 256);
  const int64_t mats_per_wg = std::max<int64_t>(1, block_x / tpm);

  const int64_t x_arg = dict_i64(plan, "x_arg", 0);
  const int64_t dy_arg = dict_i64(plan, "dy_arg", 1);
  const int64_t out_arg = dict_i64(plan, "out_arg", is_bwd ? 2 : 1);
  const int64_t nmats_arg = dict_i64(plan, "nmats_arg", -1);
  const int64_t nmats_val = dict_i64(plan, "nmats_val", -1);

  const std::string pInp = arg_name_by_idx(mod, x_arg, "x_ptr");
  const std::string pGrad = is_bwd ? arg_name_by_idx(mod, dy_arg, "dy_ptr") : "dy_ptr";
  const std::string pOut = arg_name_by_idx(mod, out_arg, is_bwd ? "dx_ptr" : "out_ptr");
  const ScalarDType inp_dt = arg_dtype_by_idx(mod, x_arg, ScalarDType::F32);
  const ScalarDType out_dt = arg_dtype_by_idx(mod, out_arg, ScalarDType::F32);
  const bool inp_bf16 = (inp_dt == ScalarDType::BF16);
  const bool inp_f16 = (inp_dt == ScalarDType::F16);
  const bool out_bf16 = (out_dt == ScalarDType::BF16);
  const bool out_f16 = (out_dt == ScalarDType::F16);

  mod.op_kind = is_bwd ? HighLevelOpKind::SinkhornMhcBwd : HighLevelOpKind::SinkhornMhc;
  mod.schedule.block_x = block_x;
  mod.schedule.num_waves = block_x / 64;
  mod.schedule.stages = 1;
  mod.schedule.lds_bytes = 0;
  mod.schedule.mhc_threads_per_mat = tpm;
  mod.schedule.vec_width = fast_f4 ? 4 : 1;

  std::ostringstream os;
  os << hip_kernel_preamble(mod, spec);
  if (fast_f4) {
    os << "template <int CTRL>\n"
       << "__device__ __forceinline__ float mhc_dpp_mov(float x) {\n"
       << "  int r = __builtin_amdgcn_mov_dpp(*reinterpret_cast<const int*>(&x), CTRL, 0xf, 0xf, true);\n"
       << "  return *reinterpret_cast<const float*>(&r);\n"
       << "}\n"
       << "__device__ __forceinline__ float mhc_dpp_quad_sum(float x) {\n"
       << "  x += mhc_dpp_mov<0x0b1>(x);\n"
       << "  x += mhc_dpp_mov<0x04e>(x);\n"
       << "  return x;\n"
       << "}\n"
       << "__device__ __forceinline__ float mhc_fast_exp(float x) {\n"
       << "  return __builtin_amdgcn_exp2f(x * 1.4426950408889634f);\n"
       << "}\n"
       << "__device__ __forceinline__ float mhc_rcp(float d) {\n"
       << "  return __builtin_amdgcn_rcpf(d);\n"
       << "}\n\n";
  }

  os << "extern \"C\" __global__ __launch_bounds__(" << block_x << ") void "
     << mod.kernel_name << "(" << hip_param_decl(mod) << ") {\n"
     << "  constexpr int N = " << n << ", ITERS = " << iters << ";\n"
     << "  constexpr float EPS = " << hip_float_lit(eps) << ";\n"
     << "  const int tid = threadIdx.x;\n";

  if (!has_param_name(mod, "n_mats")) {
    if (nmats_arg >= 0) {
      os << "  const int n_mats = static_cast<int>(" << arg_name_by_idx(mod, nmats_arg, "n_mats") << ");\n";
    } else {
      os << "  const int n_mats = " << (nmats_val > 0 ? nmats_val : 1) << ";\n";
    }
  }
  emit_alias_if_missing(os, mod, "x_ptr",
                        inp_bf16 ? "const uint16_t*" : (inp_f16 ? "const _Float16*" : "const float*"),
                        pInp);
  if (is_bwd) {
    emit_alias_if_missing(os, mod, "dy_ptr", "const float*", pGrad);
    emit_alias_if_missing(os, mod, "dx_ptr", "float*", pOut);
  } else {
    emit_alias_if_missing(os, mod, "out_ptr",
                          out_bf16 ? "uint16_t*" : (out_f16 ? "_Float16*" : "float*"),
                          pOut);
  }

  if (fast_f4 && !is_bwd) {
    os << "  const int mat_stride = int(gridDim.x) * " << mats_per_wg << ";\n"
       << "  for (int m_idx = (int(blockIdx.x) * " << block_x << " + tid) >> 2; m_idx < n_mats; m_idx += mat_stride) {\n"
       << "  const int row = tid & 3;\n"
       << "  const int64_t base = int64_t(m_idx) * 16 + row * 4;\n";
    if (inp_bf16) {
      os << "  float4 v;\n"
         << "  if ((reinterpret_cast<uintptr_t>(x_ptr) & 7) == 0) {\n"
         << "    i16x4 iv = *reinterpret_cast<const i16x4*>(&x_ptr[base]);\n"
         << "    v = make_float4(bf16_to_f32(uint16_t(iv[0])), bf16_to_f32(uint16_t(iv[1])), bf16_to_f32(uint16_t(iv[2])), bf16_to_f32(uint16_t(iv[3])));\n"
         << "  } else {\n"
         << "    v = make_float4(bf16_to_f32(x_ptr[base]), bf16_to_f32(x_ptr[base + 1]), bf16_to_f32(x_ptr[base + 2]), bf16_to_f32(x_ptr[base + 3]));\n"
         << "  }\n";
    } else if (inp_f16) {
      os << "  float4 v = make_float4(float(x_ptr[base]), float(x_ptr[base + 1]), float(x_ptr[base + 2]), float(x_ptr[base + 3]));\n";
    } else {
      os << "  const bool f4_ok = (((reinterpret_cast<uintptr_t>(x_ptr) | reinterpret_cast<uintptr_t>(out_ptr)) & 15) == 0);\n"
         << "  float4 v = f4_ok ? *reinterpret_cast<const float4*>(&x_ptr[base])\n"
         << "                   : make_float4(x_ptr[base], x_ptr[base + 1], x_ptr[base + 2], x_ptr[base + 3]);\n";
    }
    os << "  float rm = fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w));\n";
    if (is_exp) {
      os << "  float a0 = mhc_fast_exp(fmaxf(v.x - rm, -80.0f)), a1 = mhc_fast_exp(fmaxf(v.y - rm, -80.0f));\n"
         << "  float a2 = mhc_fast_exp(fmaxf(v.z - rm, -80.0f)), a3 = mhc_fast_exp(fmaxf(v.w - rm, -80.0f));\n";
    } else {
      os << "  float e0 = mhc_fast_exp(v.x - rm), e1 = mhc_fast_exp(v.y - rm), e2 = mhc_fast_exp(v.z - rm), e3 = mhc_fast_exp(v.w - rm);\n"
         << "  float inv0 = mhc_rcp(fmaxf(e0 + e1 + e2 + e3, 1e-12f));\n"
         << "  float a0 = e0 * inv0 + EPS, a1 = e1 * inv0 + EPS, a2 = e2 * inv0 + EPS, a3 = e3 * inv0 + EPS;\n";
    }
    os << "  auto col_reduce = [&](float &c0, float &c1, float &c2, float &c3) __attribute__((always_inline)) {\n"
       << "    float s0 = mhc_dpp_quad_sum(c0), s1 = mhc_dpp_quad_sum(c1);\n"
       << "    float s2 = mhc_dpp_quad_sum(c2), s3 = mhc_dpp_quad_sum(c3);\n"
       << (is_exp
               ? "    c0 *= mhc_rcp(s0 + EPS); c1 *= mhc_rcp(s1 + EPS);\n"
                 "    c2 *= mhc_rcp(s2 + EPS); c3 *= mhc_rcp(s3 + EPS);\n"
               : "    c0 *= mhc_rcp(fmaxf(s0, EPS)); c1 *= mhc_rcp(fmaxf(s1, EPS));\n"
                 "    c2 *= mhc_rcp(fmaxf(s2, EPS)); c3 *= mhc_rcp(fmaxf(s3, EPS));\n")
       << "  };\n"
       << (is_exp ? "" : "  col_reduce(a0, a1, a2, a3);\n")
       << "  #pragma unroll\n"
       << "  for (int it = " << (is_exp ? 0 : 1) << "; it < ITERS; ++it) {\n"
       << "    float inv_r = " << (is_exp ? "mhc_rcp(a0 + a1 + a2 + a3 + EPS)" : "mhc_rcp(fmaxf(a0 + a1 + a2 + a3, EPS))") << ";\n"
       << "    a0 *= inv_r; a1 *= inv_r; a2 *= inv_r; a3 *= inv_r;\n"
       << "    col_reduce(a0, a1, a2, a3);\n"
       << "  }\n";
    if (out_bf16) {
      os << "  if ((reinterpret_cast<uintptr_t>(out_ptr) & 7) == 0) {\n"
         << "    uint16_t ov[4] = {f32_to_bf16(a0), f32_to_bf16(a1), f32_to_bf16(a2), f32_to_bf16(a3)};\n"
         << "    *reinterpret_cast<int64_t*>(&out_ptr[base]) = *reinterpret_cast<const int64_t*>(ov);\n"
         << "  } else {\n"
         << "    out_ptr[base] = f32_to_bf16(a0); out_ptr[base + 1] = f32_to_bf16(a1); out_ptr[base + 2] = f32_to_bf16(a2); out_ptr[base + 3] = f32_to_bf16(a3);\n"
         << "  }\n";
    } else if (out_f16) {
      os << "  out_ptr[base] = _Float16(a0); out_ptr[base + 1] = _Float16(a1); out_ptr[base + 2] = _Float16(a2); out_ptr[base + 3] = _Float16(a3);\n";
    } else {
      os << "  if ((reinterpret_cast<uintptr_t>(out_ptr) & 15) == 0) *reinterpret_cast<float4*>(&out_ptr[base]) = make_float4(a0, a1, a2, a3);\n"
         << "  else { out_ptr[base] = a0; out_ptr[base + 1] = a1; out_ptr[base + 2] = a2; out_ptr[base + 3] = a3; }\n";
    }
    os << "  }\n}\n";
  } else if (fast_f4 && is_bwd) {
    os << "  constexpr int N_STEPS = (ITERS > 1) ? (ITERS - 1) : 1;\n"
       << "  constexpr int SEG = (ITERS > 24) ? 6 : 4;\n"
       << "  constexpr int N_SEG = (N_STEPS + SEG - 1) / SEG;\n"
       << "  const int mat_stride = int(gridDim.x) * " << mats_per_wg << ";\n"
       << "  const bool f4_ok = (((reinterpret_cast<uintptr_t>(x_ptr) | reinterpret_cast<uintptr_t>(dy_ptr) | reinterpret_cast<uintptr_t>(dx_ptr)) & 15) == 0);\n"
       << "  const int row = tid & 3;\n"
       << "  for (int m_idx = (int(blockIdx.x) * " << block_x << " + tid) >> 2; m_idx < n_mats; m_idx += mat_stride) {\n"
       << "  const int64_t base = int64_t(m_idx) * 16 + row * 4;\n"
       << "  float4 vx = f4_ok ? *reinterpret_cast<const float4*>(&x_ptr[base])\n"
       << "                    : make_float4(x_ptr[base], x_ptr[base + 1], x_ptr[base + 2], x_ptr[base + 3]);\n"
       << "  float rm = fmaxf(fmaxf(vx.x, vx.y), fmaxf(vx.z, vx.w));\n"
       << "  float e0 = mhc_fast_exp(vx.x - rm), e1 = mhc_fast_exp(vx.y - rm), e2 = mhc_fast_exp(vx.z - rm), e3 = mhc_fast_exp(vx.w - rm);\n"
       << "  float inv_rs0 = mhc_rcp(fmaxf(e0 + e1 + e2 + e3, 1e-12f));\n"
       << "  float ap0 = e0 * inv_rs0, ap1 = e1 * inv_rs0, ap2 = e2 * inv_rs0, ap3 = e3 * inv_rs0;\n"
       << "  float4 ckpt[N_SEG];\n"
       << "  float inv_cs0_lane;\n"
       << "  float a0 = ap0 + EPS, a1 = ap1 + EPS, a2 = ap2 + EPS, a3 = ap3 + EPS;\n"
       << "  {\n"
       << "    float ics0 = mhc_rcp(fmaxf(mhc_dpp_quad_sum(a0), EPS)), ics1 = mhc_rcp(fmaxf(mhc_dpp_quad_sum(a1), EPS));\n"
       << "    float ics2 = mhc_rcp(fmaxf(mhc_dpp_quad_sum(a2), EPS)), ics3 = mhc_rcp(fmaxf(mhc_dpp_quad_sum(a3), EPS));\n"
       << "    inv_cs0_lane = (row == 0) ? ics0 : ((row == 1) ? ics1 : ((row == 2) ? ics2 : ics3));\n"
       << "    a0 *= ics0; a1 *= ics1; a2 *= ics2; a3 *= ics3;\n"
       << "    ckpt[0] = make_float4(a0, a1, a2, a3);\n"
       << "  }\n"
       << "  #pragma unroll\n"
       << "  for (int it = 1; it < ITERS; ++it) {\n"
       << "    if (((it - 1) % SEG) == 0 && it > 1) ckpt[(it - 1) / SEG] = make_float4(a0, a1, a2, a3);\n"
       << "    float inv_rs = mhc_rcp(fmaxf(a0 + a1 + a2 + a3, EPS));\n"
       << "    a0 *= inv_rs; a1 *= inv_rs; a2 *= inv_rs; a3 *= inv_rs;\n"
       << "    float ics0 = mhc_rcp(fmaxf(mhc_dpp_quad_sum(a0), EPS)), ics1 = mhc_rcp(fmaxf(mhc_dpp_quad_sum(a1), EPS));\n"
       << "    float ics2 = mhc_rcp(fmaxf(mhc_dpp_quad_sum(a2), EPS)), ics3 = mhc_rcp(fmaxf(mhc_dpp_quad_sum(a3), EPS));\n"
       << "    a0 *= ics0; a1 *= ics1; a2 *= ics2; a3 *= ics3;\n"
       << "  }\n"
       << "  float4 vdy = f4_ok ? *reinterpret_cast<const float4*>(&dy_ptr[base])\n"
       << "                     : make_float4(dy_ptr[base], dy_ptr[base + 1], dy_ptr[base + 2], dy_ptr[base + 3]);\n"
       << "  float g0 = vdy.x, g1 = vdy.y, g2 = vdy.z, g3 = vdy.w;\n"
       << "  if constexpr (ITERS > 1) {\n"
       << "    #pragma unroll\n"
       << "    for (int s = N_SEG - 1; s >= 0; --s) {\n"
       << "      __builtin_amdgcn_sched_barrier(0);\n"
       << "      const int lo = 1 + s * SEG, hi = (lo + SEG - 1 < ITERS) ? (lo + SEG - 1) : (ITERS - 1);\n"
       << "      const int len = hi - lo + 1;\n"
       << "      float4 cur = ckpt[s];\n"
       << "      float c0 = cur.x, c1 = cur.y, c2 = cur.z, c3 = cur.w;\n"
       << "      float s_inv_rs[SEG], s_inv_csl[SEG]; float4 s_ar[SEG];\n"
       << "      #pragma unroll\n"
       << "      for (int k = 0; k < SEG; ++k) {\n"
       << "        if (k < len) {\n"
       << "          float inv_rs = mhc_rcp(fmaxf(c0 + c1 + c2 + c3, EPS));\n"
       << "          c0 *= inv_rs; c1 *= inv_rs; c2 *= inv_rs; c3 *= inv_rs;\n"
       << "          s_inv_rs[k] = inv_rs; s_ar[k] = make_float4(c0, c1, c2, c3);\n"
       << "          float ics0 = mhc_rcp(fmaxf(mhc_dpp_quad_sum(c0), EPS)), ics1 = mhc_rcp(fmaxf(mhc_dpp_quad_sum(c1), EPS));\n"
       << "          float ics2 = mhc_rcp(fmaxf(mhc_dpp_quad_sum(c2), EPS)), ics3 = mhc_rcp(fmaxf(mhc_dpp_quad_sum(c3), EPS));\n"
       << "          s_inv_csl[k] = (row == 0) ? ics0 : ((row == 1) ? ics1 : ((row == 2) ? ics2 : ics3));\n"
       << "          c0 *= ics0; c1 *= ics1; c2 *= ics2; c3 *= ics3;\n"
       << "        }\n"
       << "      }\n"
       << "      #pragma unroll\n"
       << "      for (int k = SEG - 1; k >= 0; --k) {\n"
       << "        if (k < len) {\n"
       << "          float cl = s_inv_csl[k];\n"
       << "          float ics0 = mhc_dpp_mov<0x00>(cl), ics1 = mhc_dpp_mov<0x55>(cl);\n"
       << "          float ics2 = mhc_dpp_mov<0xaa>(cl), ics3 = mhc_dpp_mov<0xff>(cl);\n"
       << "          float4 ar = s_ar[k];\n"
       << "          float cd0 = mhc_dpp_quad_sum(g0 * ar.x) * ics0, cd1 = mhc_dpp_quad_sum(g1 * ar.y) * ics1;\n"
       << "          float cd2 = mhc_dpp_quad_sum(g2 * ar.z) * ics2, cd3 = mhc_dpp_quad_sum(g3 * ar.w) * ics3;\n"
       << "          g0 = (g0 - cd0) * ics0; g1 = (g1 - cd1) * ics1; g2 = (g2 - cd2) * ics2; g3 = (g3 - cd3) * ics3;\n"
       << "          float rdot = g0 * ar.x + g1 * ar.y + g2 * ar.z + g3 * ar.w;\n"
       << "          float inv_rs = s_inv_rs[k];\n"
       << "          g0 = (g0 - rdot) * inv_rs; g1 = (g1 - rdot) * inv_rs; g2 = (g2 - rdot) * inv_rs; g3 = (g3 - rdot) * inv_rs;\n"
       << "        }\n"
       << "      }\n"
       << "      __builtin_amdgcn_sched_barrier(0);\n"
       << "    }\n"
       << "  }\n"
       << "  {\n"
       << "    float4 ac0 = ckpt[0];\n"
       << "    float ics0 = mhc_dpp_mov<0x00>(inv_cs0_lane), ics1 = mhc_dpp_mov<0x55>(inv_cs0_lane);\n"
       << "    float ics2 = mhc_dpp_mov<0xaa>(inv_cs0_lane), ics3 = mhc_dpp_mov<0xff>(inv_cs0_lane);\n"
       << "    float cd0 = mhc_dpp_quad_sum(g0 * ac0.x), cd1 = mhc_dpp_quad_sum(g1 * ac0.y);\n"
       << "    float cd2 = mhc_dpp_quad_sum(g2 * ac0.z), cd3 = mhc_dpp_quad_sum(g3 * ac0.w);\n"
       << "    g0 = (g0 - cd0) * ics0; g1 = (g1 - cd1) * ics1; g2 = (g2 - cd2) * ics2; g3 = (g3 - cd3) * ics3;\n"
       << "  }\n"
       << "  float rdot0 = g0 * ap0 + g1 * ap1 + g2 * ap2 + g3 * ap3;\n"
       << "  float dx0 = ap0 * (g0 - rdot0), dx1 = ap1 * (g1 - rdot0);\n"
       << "  float dx2 = ap2 * (g2 - rdot0), dx3 = ap3 * (g3 - rdot0);\n"
       << "  if (f4_ok) *reinterpret_cast<float4*>(&dx_ptr[base]) = make_float4(dx0, dx1, dx2, dx3);\n"
       << "  else { dx_ptr[base] = dx0; dx_ptr[base + 1] = dx1; dx_ptr[base + 2] = dx2; dx_ptr[base + 3] = dx3; }\n"
       << "  }\n}\n";
  } else {
    os << "  const int sub_sz = " << tpm << ", m_local = tid / sub_sz, sub_lane = tid % sub_sz;\n"
       << "  const int m_idx = blockIdx.x * " << mats_per_wg << " + m_local;\n"
       << "  if (m_idx >= n_mats) return;\n"
       << "  const int r = sub_lane / N, c = sub_lane % N;\n"
       << "  const bool active = (r < N && c < N);\n"
       << "  const int64_t base = int64_t(m_idx) * N * N + r * N + c;\n"
       << "  float x = active ? float(x_ptr[base]) : -1e30f;\n"
       << "  auto row_sum = [&](float v) { for (int o = N >> 1; o >= 1; o >>= 1) v += __shfl_xor(v, o, 64); return v; };\n"
       << "  auto col_sum = [&](float v) { for (int o = N * (N >> 1); o >= N; o >>= 1) v += __shfl_xor(v, o, 64); return v; };\n"
       << "  auto row_max = [&](float v) { for (int o = N >> 1; o >= 1; o >>= 1) v = fmaxf(v, __shfl_xor(v, o, 64)); return v; };\n";
    if (!is_bwd) {
      os << "  float rm = row_max(x), a = 0.0f;\n";
      if (is_exp) {
        os << "  a = active ? expf(fmaxf(x - rm, -80.0f)) : 0.0f;\n"
           << "  for (int it = 0; it < ITERS; ++it) { a /= fmaxf(row_sum(a), EPS); a /= fmaxf(col_sum(a), EPS); }\n";
      } else {
        os << "  float e = active ? expf(x - rm) : 0.0f;\n"
           << "  a = (e / fmaxf(row_sum(e), 1e-12f) + (active ? EPS : 0.0f));\n"
           << "  a /= fmaxf(col_sum(a), EPS);\n"
           << "  for (int it = 1; it < ITERS; ++it) { a /= fmaxf(row_sum(a), EPS); a /= fmaxf(col_sum(a), EPS); }\n";
      }
      os << "  if (active) out_ptr[base] = a;\n";
    } else {
      os << "  float r_s[ITERS], c_s[ITERS], a_row[ITERS], a_col[ITERS];\n"
         << "  float rm = row_max(x), e = active ? expf(x - rm) : 0.0f;\n"
         << "  float rs0 = fmaxf(row_sum(e), 1e-12f), a0_pre = active ? (e / rs0) : 0.0f;\n"
         << "  r_s[0] = rs0; a_row[0] = a0_pre;\n"
         << "  float a0 = a0_pre + (active ? EPS : 0.0f), cs0 = fmaxf(col_sum(a0), EPS);\n"
         << "  float a = active ? (a0 / cs0) : 0.0f;\n"
         << "  c_s[0] = cs0; a_col[0] = a;\n"
         << "  #pragma unroll\n"
         << "  for (int it = 1; it < ITERS; ++it) {\n"
         << "    float rs = fmaxf(row_sum(a), EPS), ar = active ? (a / rs) : 0.0f;\n"
         << "    r_s[it] = rs; a_row[it] = ar;\n"
         << "    float cs = fmaxf(col_sum(ar), EPS); a = active ? (ar / cs) : 0.0f;\n"
         << "    c_s[it] = cs; a_col[it] = a;\n"
         << "  }\n"
         << "  float g = active ? float(dy_ptr[base]) : 0.0f;\n"
         << "  #pragma unroll\n"
         << "  for (int it = ITERS - 1; it >= 1; --it) {\n"
         << "    float cdot = col_sum(g * a_col[it]); g = active ? ((g - cdot) / c_s[it]) : 0.0f;\n"
         << "    float rdot = row_sum(g * a_row[it]); g = active ? ((g - rdot) / r_s[it]) : 0.0f;\n"
         << "  }\n"
         << "  float cdot0 = col_sum(g * a_col[0]); g = active ? ((g - cdot0) / c_s[0]) : 0.0f;\n"
         << "  float rdot0 = row_sum(g * a_row[0]);\n"
         << "  if (active) dx_ptr[base] = a_row[0] * (g - rdot0);\n";
    }
    os << "}\n";
  }

  TranslateResult tr;
  tr.ok = true;
  tr.hip_source = os.str();
  tr.backend_path = fast_f4 ? "hip_mhc_sinkhorn_f4_0lds" : "hip_mhc_sinkhorn_wave64_0lds";
  tr.launch_spec = build_launch_spec(mod, spec, tr.backend_path);
  finalize_writable_slots(entry, tr.launch_spec);
  return tr;
}

// ---------------------------------------------------------------------------
// 3. Structural mHC Vector Stream Fuse Emitter (Post, PreApplyMix, PreBigFuse)
// ---------------------------------------------------------------------------

TranslateResult emit_mhc_vector_stream_structural(func::FuncOp entry,
                                                 DictionaryAttr plan,
                                                 const AmdTargetSpec &spec) {
  AmdModuleIR mod = build_module_ir_from_func(entry, spec);
  const std::string kind = dict_str(plan, "kind", "mhc_post");
  const std::string dtype = dict_str(plan, "dtype", "f16");
  const bool is_bf16 = (dtype == "bf16");
  const std::string ctype = is_bf16 ? "uint16_t" : "_Float16";
  const int64_t vec = dict_i64(plan, "vec_load", 4);
  const std::string vreg_t = (vec == 8) ? "uint4" : ((vec == 4) ? "uint2" : ctype);
  const std::string to_f32 = is_bf16 ? "bf16_to_f32" : "float";
  const std::string from_f32 = is_bf16 ? "f32_to_bf16" : ctype;

  const int64_t mhc_n = dict_i64(plan, "mhc_n", 4);
  const int64_t block_x = dict_i64(plan, "block_x", 128);
  const int64_t num_waves = dict_i64(plan, "num_waves", std::max<int64_t>(1, block_x / 64));
  const int64_t lds_bytes = dict_i64(plan, "lds_bytes", 0);

  mod.op_kind = (kind == "mhc_pre_big_fuse") ? HighLevelOpKind::MhcPreBigFuse : HighLevelOpKind::MhcPost;
  mod.schedule.block_x = block_x;
  mod.schedule.num_waves = num_waves;
  mod.schedule.stages = 1;
  mod.schedule.lds_bytes = lds_bytes;
  mod.schedule.vec_load_elems = vec;
  mod.schedule.vec_store_elems = vec;
  mod.schedule.vec_width = vec;
  mod.schedule.mhc_elems_per_wg = block_x * vec;

  std::ostringstream os;
  os << hip_kernel_preamble(mod, spec);
  os << "__device__ __forceinline__ float mhc_fast_exp(float x) {\n"
     << "  return __builtin_amdgcn_exp2f(x * 1.4426950408889634f);\n"
     << "}\n"
     << "__device__ __forceinline__ float mhc_rcp(float d) {\n"
     << "  return __builtin_amdgcn_rcpf(d);\n"
     << "}\n\n";

  if (kind == "mhc_post") {
    const std::string pX = arg_name_by_idx(mod, dict_i64(plan, "x_arg", 0), "x_ptr");
    const std::string pRes = arg_name_by_idx(mod, dict_i64(plan, "res_arg", 1), "res_ptr");
    const std::string pPmix = arg_name_by_idx(mod, dict_i64(plan, "pmix_arg", 2), "pmix_ptr");
    const std::string pCmix = arg_name_by_idx(mod, dict_i64(plan, "cmix_arg", 3), "cmix_ptr");
    const std::string pOut = arg_name_by_idx(mod, dict_i64(plan, "out_arg", 4), "out_ptr");

    const ScalarDType pmix_dt = arg_dtype_by_idx(mod, dict_i64(plan, "pmix_arg", 2), ScalarDType::F32);
    const ScalarDType cmix_dt = arg_dtype_by_idx(mod, dict_i64(plan, "cmix_arg", 3), ScalarDType::F32);

    os << "extern \"C\" __global__ __launch_bounds__(" << block_x << ") void "
       << mod.kernel_name << "(" << hip_param_decl(mod) << ") {\n"
       << "  constexpr int MHC = " << mhc_n << ", VEC = " << vec << ";\n";
    emit_dim_alias(os, mod, plan, "n_tok", "n_tok_arg", "n_tok_val", 1);
    emit_dim_alias(os, mod, plan, "hidden", "hidden_arg", "hidden_val", 256);
    emit_mut_alias_if_missing(os, mod, "x_ptr", std::string("const ") + ctype + "*", pX);
    emit_mut_alias_if_missing(os, mod, "res_ptr", std::string("const ") + ctype + "*", pRes);
    emit_mut_alias_if_missing(os, mod, "pmix_ptr", std::string("const ") + scalar_ctype_str(pmix_dt) + "*", pPmix);
    emit_mut_alias_if_missing(os, mod, "cmix_ptr", std::string("const ") + scalar_ctype_str(cmix_dt) + "*", pCmix);
    emit_mut_alias_if_missing(os, mod, "out_ptr", ctype + "*", pOut);

    os << "  const int t = blockIdx.y, h0 = (blockIdx.x * " << block_x << " + threadIdx.x) * VEC;\n"
       << "  if (t >= n_tok || h0 >= hidden) return;\n";
    if (vec >= 4) {
      os << "  if (h0 + VEC <= hidden && ((hidden & (VEC - 1)) == 0) &&\n"
         << "      (((reinterpret_cast<uintptr_t>(x_ptr) | reinterpret_cast<uintptr_t>(res_ptr) |\n"
         << "         reinterpret_cast<uintptr_t>(out_ptr)) & " << (vec * 2 - 1) << ") == 0)) {\n"
         << "    " << ctype << " xv[VEC], rv[MHC][VEC];\n"
         << "    " << vreg_t << " xr = *reinterpret_cast<const " << vreg_t << "*>(&x_ptr[int64_t(t) * hidden + h0]);\n"
         << "    __builtin_memcpy(xv, &xr, sizeof(xr));\n"
         << "    for (int m = 0; m < MHC; ++m) {\n"
         << "      " << vreg_t << " rr = *reinterpret_cast<const " << vreg_t << "*>(&res_ptr[(int64_t(t) * MHC + m) * hidden + h0]);\n"
         << "      __builtin_memcpy(rv[m], &rr, sizeof(rr));\n"
         << "    }\n"
         << "    for (int i = 0; i < MHC; ++i) {\n"
         << "      float pm = " << bias_to_f32_expr("pmix_ptr[int64_t(t) * MHC + i]", pmix_dt) << ", cm[MHC];\n"
         << "      for (int j = 0; j < MHC; ++j) cm[j] = " << bias_to_f32_expr("cmix_ptr[(int64_t(t) * MHC + j) * MHC + i]", cmix_dt) << ";\n"
         << "      " << ctype << " ov[VEC];\n"
         << "      for (int k = 0; k < VEC; ++k) {\n"
         << "        float acc = " << to_f32 << "(xv[k]) * pm;\n"
         << "        for (int j = 0; j < MHC; ++j) acc += cm[j] * " << to_f32 << "(rv[j][k]);\n"
         << "        ov[k] = " << from_f32 << "(acc);\n"
         << "      }\n"
         << "      " << vreg_t << " o_raw; __builtin_memcpy(&o_raw, ov, sizeof(o_raw));\n"
         << "      *reinterpret_cast<" << vreg_t << "*>(&out_ptr[(int64_t(t) * MHC + i) * hidden + h0]) = o_raw;\n"
         << "    }\n"
         << "    return;\n  }\n";
    }
    os << "  for (int d = 0; d < VEC && h0 + d < hidden; ++d) {\n"
       << "    int h = h0 + d;\n"
       << "    float xv = " << to_f32 << "(x_ptr[int64_t(t) * hidden + h]), r_vals[MHC];\n"
       << "    for (int m = 0; m < MHC; ++m) r_vals[m] = " << to_f32 << "(res_ptr[(int64_t(t) * MHC + m) * hidden + h]);\n"
       << "    for (int i = 0; i < MHC; ++i) {\n"
       << "      float acc = xv * " << bias_to_f32_expr("pmix_ptr[int64_t(t) * MHC + i]", pmix_dt) << ";\n"
       << "      for (int j = 0; j < MHC; ++j) acc += " << bias_to_f32_expr("cmix_ptr[(int64_t(t) * MHC + j) * MHC + i]", cmix_dt) << " * r_vals[j];\n"
       << "      out_ptr[(int64_t(t) * MHC + i) * hidden + h] = " << from_f32 << "(acc);\n"
       << "    }\n  }\n}\n";
  } else if (kind == "mhc_pre_apply_mix") {
    const std::string pRes = arg_name_by_idx(mod, dict_i64(plan, "res_arg", 0), "res_ptr");
    const std::string pMix = arg_name_by_idx(mod, dict_i64(plan, "pmix_arg", 1), "mix_ptr");
    const std::string pOut = arg_name_by_idx(mod, dict_i64(plan, "out_arg", 2), "out_ptr");
    const ScalarDType mix_dt = arg_dtype_by_idx(mod, dict_i64(plan, "pmix_arg", 1), ScalarDType::F32);

    os << "extern \"C\" __global__ __launch_bounds__(" << block_x << ") void "
       << mod.kernel_name << "(" << hip_param_decl(mod) << ") {\n"
       << "  constexpr int MHC = " << mhc_n << ", VEC = " << vec << ";\n";
    emit_dim_alias(os, mod, plan, "n_tok", "n_tok_arg", "n_tok_val", 1);
    emit_dim_alias(os, mod, plan, "hidden", "hidden_arg", "hidden_val", 256);
    emit_mut_alias_if_missing(os, mod, "res_ptr", std::string("const ") + ctype + "*", pRes);
    emit_mut_alias_if_missing(os, mod, "mix_ptr", std::string("const ") + scalar_ctype_str(mix_dt) + "*", pMix);
    emit_mut_alias_if_missing(os, mod, "out_ptr", ctype + "*", pOut);

    os << "  const int t = blockIdx.y, h0 = (blockIdx.x * " << block_x << " + threadIdx.x) * VEC;\n"
       << "  if (t >= n_tok || h0 >= hidden) return;\n"
       << "  float w[MHC];\n"
       << "  for (int m = 0; m < MHC; ++m) w[m] = " << bias_to_f32_expr("mix_ptr[int64_t(t) * MHC + m]", mix_dt) << ";\n";
    if (vec >= 4) {
      os << "  if (h0 + VEC <= hidden && ((hidden & (VEC - 1)) == 0) &&\n"
         << "      (((reinterpret_cast<uintptr_t>(res_ptr) | reinterpret_cast<uintptr_t>(out_ptr)) & " << (vec * 2 - 1) << ") == 0)) {\n"
         << "    float acc[VEC] = {};\n"
         << "    for (int m = 0; m < MHC; ++m) {\n"
         << "      " << ctype << " rv[VEC];\n"
         << "      " << vreg_t << " rr = *reinterpret_cast<const " << vreg_t << "*>(&res_ptr[(int64_t(t) * MHC + m) * hidden + h0]);\n"
         << "      __builtin_memcpy(rv, &rr, sizeof(rr));\n"
         << "      for (int k = 0; k < VEC; ++k) acc[k] += w[m] * " << to_f32 << "(rv[k]);\n"
         << "    }\n"
         << "    " << ctype << " ov[VEC];\n"
         << "    for (int k = 0; k < VEC; ++k) ov[k] = " << from_f32 << "(acc[k]);\n"
         << "    " << vreg_t << " o_raw; __builtin_memcpy(&o_raw, ov, sizeof(o_raw));\n"
         << "    *reinterpret_cast<" << vreg_t << "*>(&out_ptr[int64_t(t) * hidden + h0]) = o_raw;\n"
         << "    return;\n  }\n";
    }
    os << "  for (int d = 0; d < VEC && h0 + d < hidden; ++d) {\n"
       << "    int h = h0 + d; float acc = 0.0f;\n"
       << "    for (int m = 0; m < MHC; ++m) acc += w[m] * " << to_f32 << "(res_ptr[(int64_t(t) * MHC + m) * hidden + h]);\n"
       << "    out_ptr[int64_t(t) * hidden + h] = " << from_f32 << "(acc);\n"
       << "  }\n}\n";
  } else {
    // mhc_pre_big_fuse
    const bool single_wave = (num_waves == 1);
    const int64_t iters = dict_i64(plan, "iters", 20);
    const int64_t n_splits = dict_i64(plan, "n_splits", 16);
    const double eps = dict_f64(plan, "eps", 1e-6);
    const double rms_eps = dict_f64(plan, "rms_eps", 1e-6);
    const double pre_eps = dict_f64(plan, "pre_eps", 1e-4);
    const double post_mult = dict_f64(plan, "post_mult", 2.0);

    const std::string pMul = arg_name_by_idx(mod, dict_i64(plan, "mul_arg", 0), "mul_ptr");
    const std::string pSqr = arg_name_by_idx(mod, dict_i64(plan, "sqr_arg", 1), "sqr_ptr");
    const std::string pScale = arg_name_by_idx(mod, dict_i64(plan, "scale_arg", 2), "scale_ptr");
    const std::string pBase = arg_name_by_idx(mod, dict_i64(plan, "base_arg", 3), "base_ptr");
    const std::string pRes = arg_name_by_idx(mod, dict_i64(plan, "res_arg", 4), "res_ptr");
    const std::string pPost = arg_name_by_idx(mod, dict_i64(plan, "post_arg", 5), "post_ptr");
    const std::string pComb = arg_name_by_idx(mod, dict_i64(plan, "comb_arg", 6), "comb_ptr");
    const std::string pLin = arg_name_by_idx(mod, dict_i64(plan, "lin_arg", 7), "lin_ptr");

    os << "extern \"C\" __global__ __launch_bounds__(" << block_x << ") void "
       << mod.kernel_name << "(" << hip_param_decl(mod) << ") {\n"
       << "  constexpr int MHC = " << mhc_n << ", ITERS = " << iters
       << ", BLOCK_X = " << block_x << ", VEC = " << vec << ";\n";
    emit_dim_alias(os, mod, plan, "n_tok", "n_tok_arg", "n_tok_val", 1);
    emit_dim_alias(os, mod, plan, "hidden", "hidden_arg", "hidden_val", 256);
    emit_mut_alias_if_missing(os, mod, "mul_ptr", std::string("const ") + scalar_ctype_str(arg_dtype_by_idx(mod, dict_i64(plan, "mul_arg", 0), ScalarDType::F32)) + "*", pMul);
    emit_mut_alias_if_missing(os, mod, "sqr_ptr", std::string("const ") + scalar_ctype_str(arg_dtype_by_idx(mod, dict_i64(plan, "sqr_arg", 1), ScalarDType::F32)) + "*", pSqr);
    emit_mut_alias_if_missing(os, mod, "scale_ptr", std::string("const ") + scalar_ctype_str(arg_dtype_by_idx(mod, dict_i64(plan, "scale_arg", 2), ScalarDType::F32)) + "*", pScale);
    emit_mut_alias_if_missing(os, mod, "base_ptr", std::string("const ") + scalar_ctype_str(arg_dtype_by_idx(mod, dict_i64(plan, "base_arg", 3), ScalarDType::F32)) + "*", pBase);
    emit_mut_alias_if_missing(os, mod, "res_ptr", std::string("const ") + ctype + "*", pRes);
    emit_mut_alias_if_missing(os, mod, "post_ptr", std::string(scalar_ctype_str(arg_dtype_by_idx(mod, dict_i64(plan, "post_arg", 5), ScalarDType::F32))) + "*", pPost);
    emit_mut_alias_if_missing(os, mod, "comb_ptr", std::string(scalar_ctype_str(arg_dtype_by_idx(mod, dict_i64(plan, "comb_arg", 6), ScalarDType::F32))) + "*", pComb);
    emit_mut_alias_if_missing(os, mod, "lin_ptr", ctype + "*", pLin);

    os << "  const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 63, wid = __builtin_amdgcn_readfirstlane(tid >> 6);\n"
       << "  const bool t_valid = (t < n_tok); const int t_s = t_valid ? t : 0;\n"
       << (single_wave ? "  float pre_v = 0.0f;\n" : "  __shared__ float s_pre[MHC];\n")
       << "  if (wid == 0) {\n"
       << "    float ssq = 0.0f;\n"
       << "    if (t_valid && lane < 32) {\n"
       << "      #pragma unroll\n"
       << "      for (int sp = lane; sp < " << n_splits << "; sp += 32)\n"
       << "        ssq += float(sqr_ptr[int64_t(sp) * n_tok + t_s]);\n"
       << "    }\n"
       << "    for (int off = 16; off >= 1; off >>= 1) ssq += __shfl_xor(ssq, off, 64);\n"
       << "    float inv_rms = rsqrtf(ssq / (float(MHC) * float(hidden)) + " << hip_float_lit(rms_eps) << ");\n"
       << "    float ms = 0.0f; int l_safe = (lane < 24) ? lane : 0;\n"
       << "    if (t_valid && lane < 24) {\n"
       << "      #pragma unroll\n"
       << "      for (int sp = 0; sp < " << n_splits << "; ++sp)\n"
       << "        ms += float(mul_ptr[(int64_t(sp) * n_tok + t_s) * 24 + l_safe]);\n"
       << "    }\n"
       << "    float sc = float(scale_ptr[min(lane >> 2, 2)]);\n"
       << "    float mx = ms * inv_rms * sc + float(base_ptr[l_safe]);\n"
       << (single_wave ? "    if (lane < MHC) pre_v" : "    if (lane < MHC) s_pre[lane]")
       << " = mhc_rcp(1.0f + mhc_fast_exp(-mx)) + " << hip_float_lit(pre_eps) << ";\n"
       << "    if (t_valid && lane >= 4 && lane < 8) post_ptr[int64_t(t_s) * 4 + (lane - 4)] = "
       << hip_float_lit(post_mult) << " * mhc_rcp(1.0f + mhc_fast_exp(-mx));\n"
       << "    int sl = (lane >= 8 && lane < 24) ? (lane - 8) : 0;\n"
       << "    float rm = mx; for (int o = 2; o >= 1; o >>= 1) rm = fmaxf(rm, __shfl(rm, 8 + (sl ^ o), 64));\n"
       << "    float ev = mhc_fast_exp(mx - rm), rs = ev;\n"
       << "    for (int o = 2; o >= 1; o >>= 1) rs += __shfl(rs, 8 + (sl ^ o), 64);\n"
       << "    float a = ev * mhc_rcp(fmaxf(rs, 1e-12f)) + " << hip_float_lit(eps) << ", cs = a;\n"
       << "    for (int o = 8; o >= 4; o >>= 1) cs += __shfl(cs, 8 + (sl ^ o), 64);\n"
       << "    a *= mhc_rcp(fmaxf(cs, " << hip_float_lit(eps) << "));\n"
       << "    #pragma unroll\n"
       << "    for (int it = 1; it < ITERS; ++it) {\n"
       << "      float r2 = a; for (int o = 2; o >= 1; o >>= 1) r2 += __shfl(r2, 8 + (sl ^ o), 64); a *= mhc_rcp(fmaxf(r2, " << hip_float_lit(eps) << "));\n"
       << "      float c2 = a; for (int o = 8; o >= 4; o >>= 1) c2 += __shfl(c2, 8 + (sl ^ o), 64); a *= mhc_rcp(fmaxf(c2, " << hip_float_lit(eps) << "));\n"
       << "    }\n"
       << "    if (t_valid && lane >= 8 && lane < 24) comb_ptr[int64_t(t_s) * 16 + sl] = a;\n"
       << "  }\n"
       << (single_wave ? "" : "  __syncthreads();\n")
       << "  float pre[MHC];\n"
       << "  for (int m = 0; m < MHC; ++m) pre[m] = " << (single_wave ? "__shfl(pre_v, m, 64)" : "s_pre[m]") << ";\n"
       << "  if (t_valid) {\n";
    if (vec >= 4) {
      os << "    if (((hidden & (VEC - 1)) == 0) && (((reinterpret_cast<uintptr_t>(res_ptr) | reinterpret_cast<uintptr_t>(lin_ptr)) & " << (vec * 2 - 1) << ") == 0)) {\n"
         << "      const " << ctype << "* r_row[MHC];\n"
         << "      for (int m = 0; m < MHC; ++m) r_row[m] = res_ptr + (int64_t(t_s) * MHC + m) * hidden;\n"
         << "      " << ctype << "* l_row = lin_ptr + int64_t(t_s) * hidden;\n"
         << "      #pragma unroll 2\n"
         << "      for (int h = tid * VEC; h < hidden; h += BLOCK_X * VEC) {\n"
         << "        float acc[VEC] = {};\n"
         << "        #pragma unroll\n"
         << "        for (int m = 0; m < MHC; ++m) {\n"
         << "          " << ctype << " rv[VEC]; " << vreg_t << " raw = *reinterpret_cast<const " << vreg_t << "*>(&r_row[m][h]);\n"
         << "          __builtin_memcpy(rv, &raw, sizeof(raw));\n"
         << "          for (int k = 0; k < VEC; ++k) acc[k] += pre[m] * " << to_f32 << "(rv[k]);\n"
         << "        }\n"
         << "        " << ctype << " ov[VEC]; for (int k = 0; k < VEC; ++k) ov[k] = " << from_f32 << "(acc[k]);\n"
         << "        " << vreg_t << " o_raw; __builtin_memcpy(&o_raw, ov, sizeof(o_raw));\n"
         << "        *reinterpret_cast<" << vreg_t << "*>(&l_row[h]) = o_raw;\n"
         << "      }\n"
         << "      return;\n    }\n";
    }
    os << "    for (int h = tid; h < hidden; h += BLOCK_X) {\n"
       << "      float acc = 0.0f;\n"
       << "      for (int m = 0; m < MHC; ++m) acc += pre[m] * " << to_f32 << "(res_ptr[(int64_t(t_s) * MHC + m) * hidden + h]);\n"
       << "      lin_ptr[int64_t(t_s) * hidden + h] = " << from_f32 << "(acc);\n"
       << "    }\n  }\n}\n";
  }

  TranslateResult tr;
  tr.ok = true;
  tr.hip_source = os.str();
  tr.backend_path = (vec >= 4) ? "hip_mhc_vec_wave64" : "hip_mhc_fused_wave64";
  tr.launch_spec = build_launch_spec(mod, spec, tr.backend_path);
  finalize_writable_slots(entry, tr.launch_spec);
  return tr;
}

} // namespace

std::optional<TranslateResult> try_emit_structured_conv_mhc_func(
    mlir::func::FuncOp entry, const AmdTargetSpec &spec,
    const CompileOptions &opts) {
  (void)opts;
  if (!entry) return std::nullopt;
  if (auto plan = entry->getAttrOfType<DictionaryAttr>("amd.implicit_gemm_plan"))
    return emit_conv2d_nhwc_structural(entry, plan, spec);
  if (auto plan = entry->getAttrOfType<DictionaryAttr>("amd.reg_resident_4x4"))
    return emit_sinkhorn_reg_resident_structural(entry, plan, spec);
  if (auto plan = entry->getAttrOfType<DictionaryAttr>("amd.vec_stream_plan"))
    return emit_mhc_vector_stream_structural(entry, plan, spec);
  return std::nullopt;
}

} // namespace tenon::amd::detail
#endif
