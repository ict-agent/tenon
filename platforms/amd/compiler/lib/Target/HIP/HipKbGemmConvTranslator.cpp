#include "HipKbGemmConvTranslator.hpp"

#ifdef TENON_AMD_HAS_MLIR

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Value.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/StringRef.h"
#include "tenon-mlir/Dialects/TenonHL/TenonHLOps.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

namespace tenon::amd::detail {
namespace {

using namespace mlir;
namespace tenon_hl = ::mlir::tenon::hl;

int64_t clamp_i64(int64_t v, int64_t lo, int64_t hi) { return std::max(lo, std::min(hi, v)); }

std::string low(llvm::StringRef s) {
  std::string out = s.str();
  for (char &c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return out;
}

ScalarDType mlir_to_scalar_dtype(Type ty) {
  if (auto mr = mlir::dyn_cast<MemRefType>(ty)) ty = mr.getElementType(); else if (auto st = mlir::dyn_cast<ShapedType>(ty)) ty = st.getElementType();
  if (ty.isF32()) return ScalarDType::F32; if (ty.isF16()) return ScalarDType::F16; if (ty.isBF16()) return ScalarDType::BF16;
  if (mlir::isa<Float8E4M3FNType>(ty)) return ScalarDType::FP8E4M3;
  if (auto it = mlir::dyn_cast<IntegerType>(ty)) {
    if (it.getWidth() == 1) return ScalarDType::Bool; if (it.getWidth() == 8) return ScalarDType::I8;
    if (it.getWidth() == 16) return ScalarDType::I16; if (it.getWidth() == 64) return ScalarDType::I64;
    return (it.isUnsigned() && it.getWidth() == 32) ? ScalarDType::U32 : ScalarDType::I32;
  }
  return ScalarDType::F32;
}

std::vector<ParamSlot> build_slots(func::FuncOp entry) {
  std::vector<ParamSlot> params;
  for (unsigned i = 0; i < entry.getNumArguments(); ++i) {
    if (auto ce = entry.getArgAttrOfType<BoolAttr>(i, "tenon.constexpr"); ce && ce.getValue()) continue;
    if (auto ce = entry.getArgAttrOfType<BoolAttr>(i, "tenon.is_constexpr"); ce && ce.getValue()) continue;
    ParamSlot p; auto nm = entry.getArgAttrOfType<StringAttr>(i, "tenon.name");
    p.name = nm ? nm.getValue().str() : ("arg" + std::to_string(i));
    Type ty = entry.getArgument(i).getType();
    p.is_pointer = mlir::isa<MemRefType, UnrankedMemRefType>(ty); p.dtype = mlir_to_scalar_dtype(ty);
    if (auto al = entry.getArgAttrOfType<IntegerAttr>(i, "tenon.align")) p.align_bytes = static_cast<int32_t>(al.getInt());
    if (auto wr = entry.getArgAttrOfType<BoolAttr>(i, "tenon.writable")) p.is_writable = wr.getValue();
    std::string ln = low(p.name);
    if (p.is_pointer && !p.is_writable && (ln=="c"||ln=="c_ptr"||ln=="y"||ln=="y_ptr"||ln=="out"||ln=="out_ptr"||ln=="output"||ln=="d")) p.is_writable = true;
    params.push_back(std::move(p));
  }
  return params;
}

std::string decl_params(const std::vector<ParamSlot> &params) {
  std::ostringstream os;
  for (size_t i = 0; i < params.size(); ++i) {
    if (i) os << ", ";
    const ParamSlot &p = params[i]; std::string ct = hip_scalar_ctype(p.dtype);
    os << (p.is_pointer ? ((p.is_writable ? "" : "const ") + ct + "* __restrict__ " + p.name) : (ct + " " + p.name));
  }
  return os.str();
}

std::string find_slot(const std::vector<ParamSlot> &params, bool ptr_only, std::initializer_list<const char *> names, int ptr_fb = -1) {
  for (const char *cand : names) { std::string lc = low(cand); for (const auto &p : params) if (p.is_pointer == ptr_only && low(p.name) == lc) return p.name; }
  if (ptr_only && ptr_fb >= 0) { int idx = 0; for (const auto &p : params) if (p.is_pointer && idx++ == ptr_fb) return p.name; }
  return {};
}

int64_t dict_i64(DictionaryAttr d, llvm::StringRef k, int64_t def) { return (d && d.getAs<IntegerAttr>(k)) ? d.getAs<IntegerAttr>(k).getInt() : def; }
bool dict_bool(DictionaryAttr d, llvm::StringRef k, bool def) { return (d && d.getAs<BoolAttr>(k)) ? d.getAs<BoolAttr>(k).getValue() : def; }
std::string dict_str(DictionaryAttr d, llvm::StringRef k, const std::string &def) { return (d && d.getAs<StringAttr>(k)) ? d.getAs<StringAttr>(k).getValue().str() : def; }
Attribute find_ce_attr(DictionaryAttr ce, std::initializer_list<const char *> names) {
  if (!ce) return {};
  for (const char *c : names) for (const NamedAttribute &na : ce) if (low(na.getName().str()) == low(c)) return na.getValue();
  return {};
}
int64_t ce_i64(DictionaryAttr ce, std::initializer_list<const char *> names, int64_t def) { auto ia = mlir::dyn_cast_or_null<IntegerAttr>(find_ce_attr(ce, names)); return ia ? ia.getInt() : def; }
bool ce_bool(DictionaryAttr ce, std::initializer_list<const char *> names, bool def) {
  Attribute a = find_ce_attr(ce, names);
  if (auto ba = mlir::dyn_cast_or_null<BoolAttr>(a)) return ba.getValue();
  if (auto ia = mlir::dyn_cast_or_null<IntegerAttr>(a)) return ia.getInt() != 0;
  return def;
}
std::string ce_str(DictionaryAttr ce, std::initializer_list<const char *> names, const std::string &def) { auto sa = mlir::dyn_cast_or_null<StringAttr>(find_ce_attr(ce, names)); return sa ? sa.getValue().str() : def; }
std::string find_dim_expr(const std::vector<ParamSlot> &params, DictionaryAttr ce, std::initializer_list<const char *> names, int64_t fb, bool allow_ce) {
  if (std::string s = find_slot(params, false, names); !s.empty()) return "(int)" + s;
  if (allow_ce) if (int64_t v = ce_i64(ce, names, -999999); v != -999999) return std::to_string(v);
  return (fb >= 0) ? std::to_string(fb) : std::string();
}
int64_t opt_i64(const CompileOptions &opts, const std::string &k, int64_t def) {
  auto it = opts.pass_overrides.find(k);
  if (it == opts.pass_overrides.end()) { size_t dot = k.find('.'); if (dot != std::string::npos) it = opts.pass_overrides.find(k.substr(dot + 1)); }
  if (it == opts.pass_overrides.end()) return def;
  char *end = nullptr; long long v = std::strtoll(it->second.c_str(), &end, 10);
  return (end && *end == '\0') ? static_cast<int64_t>(v) : def;
}

std::string resolve_epilogue(func::FuncOp entry, DictionaryAttr extra, DictionaryAttr ce,
                             DictionaryAttr sc, tenon_hl::EpilogueFuseOp ef_op, bool fuse_relu) {
  std::string epi = dict_str(extra, "epilogue", "none");
  if (epi.empty() || epi == "none") epi = ce_str(ce, {"EPILOGUE", "epilogue"}, "none");
  if ((epi.empty() || epi == "none") && sc) epi = dict_str(sc, "epilogue", "none");
  if (auto sa = entry->getAttrOfType<StringAttr>("tenon.epilogue"); sa && !sa.getValue().empty()) epi = sa.getValue().str();
  else if (auto aa = entry->getAttrOfType<ArrayAttr>("tenon.epilogue"); (epi.empty() || epi == "none") && aa) {
    std::string de; for (Attribute a : aa) if (auto da = mlir::dyn_cast<DictionaryAttr>(a)) if (auto op_s = da.getAs<StringAttr>("op")) de += (de.empty() ? "" : "_") + op_s.getValue().str();
    if (!de.empty()) epi = de;
  }
  if ((epi.empty() || epi == "none") && ef_op) {
    std::string de; for (Attribute a : ef_op.getDagOps()) if (auto sa = mlir::dyn_cast<StringAttr>(a)) de += (de.empty() ? "" : "_") + sa.getValue().str();
    if (!de.empty()) epi = de;
  }
  if (fuse_relu && epi.find("relu") == std::string::npos) epi = (epi.empty() || epi == "none") ? "relu" : (epi + "_relu");
  return epi.empty() ? "none" : epi;
}

TranslateResult make_result(func::FuncOp entry, std::string hip, std::string bpath, const std::vector<ParamSlot> &params,
                            const AmdTargetSpec &spec, int32_t bx, int32_t lds, int32_t stages, int32_t bm, int32_t bn, int32_t bk, int32_t sk) {
  TranslateResult tr; tr.ok = true; tr.hip_source = std::move(hip); tr.backend_path = bpath;
  auto &ls = tr.launch_spec; ls.kernel_name = entry.getName().str(); ls.params = params;
  ls.block_x = bx; ls.static_lds_bytes = lds; ls.vec_width = 4; ls.num_stages = stages;
  ls.tile_m = bm; ls.tile_n = bn; ls.tile_k = bk; ls.split_k = sk; ls.mlir_bridge_active = true;
  ls.target_arch = std::string(spec.arch_name); ls.backend_path = std::move(bpath); return tr;
}

// ---------------------------------------------------------------------------
// 1. Common HIP Helpers, Epilogue Chain & Wave64 MFMA Loop Emitter
// ---------------------------------------------------------------------------

void emit_common_helpers(std::ostringstream &os, const AmdTargetSpec &spec) {
  AmdModuleIR dummy;
  os << hip_kernel_preamble(dummy, spec) << R"(
__device__ __forceinline__ int kb_lds_swz(int k, int x) {
  return x ^ (((k & 1) << 4) ^ ((k & 12) << 1));
}
__device__ __forceinline__ int kb_lds_kmaj(int r, int k, int bk) {
  if (bk == 16) return r * 16 + ((((k >> 2) ^ ((r >> 1) & 3)) << 2) | (k & 3));
  if (bk == 32) return r * 32 + ((((k >> 2) ^ (r & 7)) << 2) | (k & 3));
  return r * bk + ((((k >> 2) ^ (r & 15)) << 2) | (k & 3));
}
__device__ __forceinline__ void kb_shfl_transpose_4x4(float &v0, float &v1, float &v2, float &v3, int lane) {
  const int k = lane & 3;
  float y0 = __shfl_xor((k & 1) ? v0 : v1, 1, 64), y1 = __shfl_xor((k & 1) ? v2 : v3, 1, 64);
  float e0 = (k & 1) ? y0 : v0, e1 = (k & 1) ? v1 : y0, e2 = (k & 1) ? y1 : v2, e3 = (k & 1) ? v3 : y1;
  float t0 = __shfl_xor((k & 2) ? e0 : e2, 2, 64), t1 = __shfl_xor((k & 2) ? e1 : e3, 2, 64);
  v0 = (k & 2) ? t0 : e0; v1 = (k & 2) ? t1 : e1; v2 = (k & 2) ? e2 : t0; v3 = (k & 2) ? e3 : t1;
}
__device__ __forceinline__ void kb_shfl_transpose_4x4_s8(float &v0, float &v1, float &v2, float &v3, int lane) {
  const int k = (lane >> 3) & 3;
  float y0 = __shfl_xor((k & 1) ? v0 : v1, 8, 64), y1 = __shfl_xor((k & 1) ? v2 : v3, 8, 64);
  float e0 = (k & 1) ? y0 : v0, e1 = (k & 1) ? v1 : y0, e2 = (k & 1) ? y1 : v2, e3 = (k & 1) ? v3 : y1;
  float t0 = __shfl_xor((k & 2) ? e0 : e2, 16, 64), t1 = __shfl_xor((k & 2) ? e1 : e3, 16, 64);
  v0 = (k & 2) ? t0 : e0; v1 = (k & 2) ? t1 : e1; v2 = (k & 2) ? e2 : t0; v3 = (k & 2) ? e3 : t1;
}
__device__ __forceinline__ int kb_c_swz(int r, int c, int ld) {
  if (ld == 128) return c ^ ((r & 31) << 2);
  if (ld == 64) return c ^ ((r & 15) << 2);
  return c;
}
struct __attribute__((packed, aligned(4))) kb_ufloat4 { float x, y, z, w; };
struct kb_fastdiv { uint32_t d, m, s; };
__device__ __forceinline__ kb_fastdiv kb_mk_fd(uint32_t d) {
  if (d <= 1u) return {1u, 0u, 0u};
  uint32_t l = 32u - __clz(d - 1u);
  if (l >= 32u) return {d, 0u, 32u};
  uint64_t m = ((1ULL << (32 + l)) + d - 1ULL) / d;
  return {d, (uint32_t)(m - (1ULL << 32)), l};
}
__device__ __forceinline__ uint32_t kb_fdiv(uint32_t n, kb_fastdiv f) {
  if (f.d <= 1u) return n;
  if (f.s >= 32u) return n / f.d;
  uint32_t t = __umulhi(n, f.m);
  return (t + ((n - t) >> 1)) >> (f.s - 1u);
}
)";
}

static std::string uniform_e_lt(int64_t lim, const char *expr = "e") {
  std::string cond = std::string(expr) + " < " + std::to_string(lim);
  return (lim % 64 == 0) ? ("__builtin_amdgcn_readfirstlane(" + cond + ")") : cond;
}

void emit_mfma_k4_compute(std::ostringstream &os, const std::string &buf_e,
                          const std::string &swz_a, const std::string &swz_b, int64_t k_steps = 4,
                          bool k_maj_a = false, bool k_maj_b = false, int64_t tm_tn = 16,
                          bool with_sched = false, bool full_unroll = false) {
  auto a_ix = [&](const char *k) {
    return k_maj_a ? (std::string("kb_lds_kmaj((kb_wm*TM+i)*16+kb_lrc,") + k + ",BK)")
                   : (std::string(k) + "*SA_LD+" + swz_a + "(" + k + ",(kb_wm*TM+i)*16+kb_lrc)");
  };
  auto b_ix = [&](const char *k) {
    return k_maj_b ? (std::string("kb_lds_kmaj((kb_wn*TN+j)*16+kb_lrc,") + k + ",BK)")
                   : (std::string(k) + "*SB_LD+" + swz_b + "(" + k + ",(kb_wn*TN+j)*16+kb_lrc)");
  };
  const char *unroll_dir = (!full_unroll && k_steps >= 8 && tm_tn >= 8) ? "#pragma unroll 2" : "#pragma unroll";
  os << "      { float af[2][TM], bf[2][TN];\n"
     << "        #pragma unroll\n        for (int i=0;i<TM;++i) af[0][i]=kb_ldsA[" << buf_e << "][" << a_ix("kb_lk") << "];\n"
     << "        #pragma unroll\n        for (int j=0;j<TN;++j) bf[0][j]=kb_ldsB[" << buf_e << "][" << b_ix("kb_lk") << "];\n"
     << "        " << unroll_dir << "\n        for (int ks=0;ks<" << k_steps << ";++ks) { const int p=ks&1, np=p^1;\n"
     << "          if (ks<" << (k_steps - 1) << ") { const int kn=(ks+1)*4+kb_lk;\n"
     << "            #pragma unroll\n            for (int i=0;i<TM;++i) af[np][i]=kb_ldsA[" << buf_e << "][" << a_ix("kn") << "];\n"
     << "            #pragma unroll\n            for (int j=0;j<TN;++j) bf[np][j]=kb_ldsB[" << buf_e << "][" << b_ix("kn") << "]; }\n"
     << "          #pragma unroll\n          for (int i=0;i<TM;++i)\n          #pragma unroll\n          for (int j=0;j<TN;++j)\n"
     << "            kb_acc[i][j]=__builtin_amdgcn_mfma_f32_16x16x4f32(af[p][i],bf[p][j],kb_acc[i][j],0,0,0);\n";
  if (with_sched && tm_tn >= 4) {
    int64_t m_grp = std::min<int64_t>(4, tm_tn);
    if (full_unroll && k_steps >= 8) {
      os << "          if (ks < " << (k_steps / 2) << ") __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);\n";
    }
    os << "          __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);\n"
       << "          __builtin_amdgcn_sched_group_barrier(0x008, " << m_grp << ", 0);\n";
  }
  os << "        } }\n";
}

void emit_mfma_k2_32x32_compute(std::ostringstream &os, const std::string &buf_e,
                                const std::string &swz_a, const std::string &swz_b, int64_t k_steps_2 = 8,
                                const char *m_stride_expr = "SA_LD", const char *n_stride_expr = "SB_LD",
                                bool swap_lds_ab = false, int64_t tm32_tn32 = 2, bool with_sched = false) {
  const char *lds_m = swap_lds_ab ? "kb_ldsB" : "kb_ldsA";
  const char *lds_n = swap_lds_ab ? "kb_ldsA" : "kb_ldsB";
  const std::string &swz_m = swap_lds_ab ? swz_b : swz_a;
  const std::string &swz_n = swap_lds_ab ? swz_a : swz_b;
  const char *ld_m = swap_lds_ab ? n_stride_expr : m_stride_expr;
  const char *ld_n = swap_lds_ab ? m_stride_expr : n_stride_expr;
  const char *unroll_dir = (!with_sched && k_steps_2 > 8) ? "#pragma unroll 2" : "#pragma unroll";
  os << "      { float af[2][TM32], bf[2][TN32];\n"
     << "        #pragma unroll\n        for (int i=0;i<TM32;++i) af[0][i]=" << lds_m << "[" << buf_e << "][kb_lk32*" << ld_m << "+" << swz_m << "(kb_lk32,(kb_wm*TM32+i)*32+kb_lrc32)];\n"
     << "        #pragma unroll\n        for (int j=0;j<TN32;++j) bf[0][j]=" << lds_n << "[" << buf_e << "][kb_lk32*" << ld_n << "+" << swz_n << "(kb_lk32,(kb_wn*TN32+j)*32+kb_lrc32)];\n"
     << "        " << unroll_dir << "\n        for (int ks=0;ks<" << k_steps_2 << ";++ks) { const int p=ks&1, np=p^1;\n"
     << "          if (ks<" << (k_steps_2 - 1) << ") { const int kn=(ks+1)*2+kb_lk32;\n"
     << "            #pragma unroll\n            for (int i=0;i<TM32;++i) af[np][i]=" << lds_m << "[" << buf_e << "][kn*" << ld_m << "+" << swz_m << "(kn,(kb_wm*TM32+i)*32+kb_lrc32)];\n"
     << "            #pragma unroll\n            for (int j=0;j<TN32;++j) bf[np][j]=" << lds_n << "[" << buf_e << "][kn*" << ld_n << "+" << swz_n << "(kn,(kb_wn*TN32+j)*32+kb_lrc32)]; }\n"
     << "          #pragma unroll\n          for (int i=0;i<TM32;++i)\n          #pragma unroll\n          for (int j=0;j<TN32;++j)\n"
     << "            kb_acc[i][j]=__builtin_amdgcn_mfma_f32_32x32x2f32(af[p][i],bf[p][j],kb_acc[i][j],0,0,0);\n";
  if (with_sched && tm32_tn32 >= 2) {
    int64_t m_grp = std::min<int64_t>(4, tm32_tn32);
    os << "          if (ks < " << (k_steps_2 / 2) << ") __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);\n"
       << "          __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);\n"
       << "          __builtin_amdgcn_sched_group_barrier(0x008, " << m_grp << ", 0);\n";
  }
  os << "        } }\n";
}

void emit_f32_epi_step(std::ostringstream &os, const std::string &step, const std::string &v, const std::string &bias_e) {
  if (step == "bias" && !bias_e.empty()) { os << "      " << v << " += " << bias_e << ";\n"; return; }
  struct OpRule { const char *name, *fmt; };
  static constexpr OpRule kOps[] = {
      {"relu", "V = fmaxf(V, 0.0f);"}, {"sigmoid", "V = 1.0f/(1.0f+expf(-V));"}, {"tanh", "V = tanhf(V);"},
      {"leaky_relu", "{ float _x=V; V = (_x > 0.0f) ? _x : 0.01f * _x; }"}, {"lrelu", "{ float _x=V; V = (_x > 0.0f) ? _x : 0.01f * _x; }"},
      {"relu6", "V = fminf(fmaxf(V, 0.0f), 6.0f);"}, {"clamp_0_6", "V = fminf(fmaxf(V, 0.0f), 6.0f);"},
      {"gelu", "{ float _x=V; V = 0.5f*_x*(1.0f+erff(_x*0.7071067811865475f)); }"},
      {"gelu_tanh", "{ float _x=V; V = 0.5f*_x*(1.0f+tanhf(0.7978845608f*(_x+0.044715f*_x*_x*_x))); }"},
      {"silu", "{ float _x=V; V = _x/(1.0f+expf(-_x)); }"}, {"swish", "{ float _x=V; V = _x/(1.0f+expf(-_x)); }"},
      {"mish", "{ float _x=V; float _e=__expf(fminf(_x,10.0f)); float _t=_e*(_e+2.0f); V = (_x>10.0f)?_x:(_x*(_t/(_t+2.0f))); }"},
      {"hardswish", "{ float _x=V; V = _x*fminf(fmaxf(_x+3.0f,0.0f),6.0f)*(1.0f/6.0f); }"},
      {"hswish", "{ float _x=V; V = _x*fminf(fmaxf(_x+3.0f,0.0f),6.0f)*(1.0f/6.0f); }"},
      {"neg", "V = -V;"}, {"abs", "V = fabsf(V);"}, {"square", "V = V * V;"},
      {"exp", "V = expf(V);"}, {"log", "V = logf(V);"}, {"log1p", "V = log1pf(V);"},
      {"sqrt", "V = sqrtf(V);"}, {"rsqrt", "V = rsqrtf(V);"},
      {"selu", "{ float _x=V; V = 1.05070098f * ((_x > 0.0f) ? _x : 1.67326324f * expm1f(_x)); }"},
  };
  for (const auto &r : kOps) if (step == r.name) {
    std::string out = r.fmt;
    for (size_t p = 0; (p = out.find('V', p)) != std::string::npos; p += v.size()) out.replace(p, 1, v);
    os << "      " << out << "\n"; return;
  }
}

bool has_tenon_epi_arr(func::FuncOp entry) {
  auto aa = entry->getAttrOfType<ArrayAttr>("tenon.epilogue");
  return aa && !aa.empty();
}

std::pair<std::string, double> find_tenon_reduce_epi(func::FuncOp entry) {
  auto aa = entry->getAttrOfType<ArrayAttr>("tenon.epilogue");
  if (!aa) return {{}, 1.0};
  for (Attribute a : aa) {
    auto da = mlir::dyn_cast<DictionaryAttr>(a);
    if (!da) continue;
    auto op_a = da.getAs<StringAttr>("op");
    if (!op_a) continue;
    std::string op = low(op_a.getValue());
    std::replace(op.begin(), op.end(), '-', '_');
    if (op == "row_sum" || op == "maxpool2_row_sum_scale" || op == "conv_gap" || op == "conv_ch_min_tanh2") {
      double sc = 1.0;
      if (auto fa = da.getAs<FloatAttr>("param0")) sc = fa.getValueAsDouble();
      else if (auto ia = da.getAs<IntegerAttr>("param0")) sc = static_cast<double>(ia.getInt());
      return {op, sc};
    }
  }
  return {{}, 1.0};
}

void emit_tenon_epi_dag(std::ostringstream &os, func::FuncOp entry, const std::vector<ParamSlot> &params,
                        const std::string &v, const std::string &ch_e, const std::string &res_idx_e,
                        const std::string &saved_prefix = "") {
  auto aa = entry->getAttrOfType<ArrayAttr>("tenon.epilogue");
  if (!aa || aa.empty()) return;
  auto get_f64 = [](DictionaryAttr d, const char *k, double def) {
    if (auto fa = d.getAs<FloatAttr>(k)) return fa.getValueAsDouble();
    if (auto ia = d.getAs<IntegerAttr>(k)) return static_cast<double>(ia.getInt());
    return def;
  };
  auto scalar_arg_or_lit = [&](int64_t aidx, double p0) -> std::string {
    if (aidx >= 0 && aidx < static_cast<int64_t>(params.size()) && !params[static_cast<size_t>(aidx)].is_pointer)
      return "(float)" + params[static_cast<size_t>(aidx)].name;
    return hip_float_lit(p0);
  };
  auto ptr_arg = [&](int64_t aidx) -> std::string {
    if (aidx >= 0 && aidx < static_cast<int64_t>(params.size()) && params[static_cast<size_t>(aidx)].is_pointer)
      return params[static_cast<size_t>(aidx)].name;
    return {};
  };
  for (Attribute a : aa) {
    auto da = mlir::dyn_cast<DictionaryAttr>(a);
    if (!da) continue;
    auto op_a = da.getAs<StringAttr>("op");
    if (!op_a) continue;
    std::string op = low(op_a.getValue());
    std::replace(op.begin(), op.end(), '-', '_');
    int64_t aidx = dict_i64(da, "arg_idx", -1);
    double p0 = get_f64(da, "param0", 0.0), p1 = get_f64(da, "param1", 0.0);
    if (op == "save_reg") {
      os << "      " << saved_prefix << "_rs" << (aidx == 1 ? 1 : 0) << " = " << v << ";\n";
    } else if (op == "add_saved" || op == "sub_saved" || op == "mul_saved") {
      std::string rvar = saved_prefix + "_rs" + std::to_string(aidx == 1 ? 1 : 0);
      os << "      " << v << " " << (op[0] == 'a' ? "+=" : (op[0] == 's' ? "-=" : "*=")) << " " << rvar << ";\n";
    } else if (op == "add_bias" || op == "sub_bias" || op == "mul_bias" || op == "div_bias" ||
               op == "min_bias" || op == "max_bias") {
      std::string pn = ptr_arg(aidx);
      if (pn.empty()) continue;
      std::string bv = pn + "[" + ch_e + "]";
      if (op == "min_bias") os << "      " << v << " = fminf(" << v << ", " << bv << ");\n";
      else if (op == "max_bias") os << "      " << v << " = fmaxf(" << v << ", " << bv << ");\n";
      else os << "      " << v << " " << (op[0] == 'a' ? "+=" : (op[0] == 's' ? "-=" : (op[0] == 'm' ? "*=" : "/="))) << " " << bv << ";\n";
    } else if (op == "add_residual" || op == "sub_residual" || op == "mul_residual") {
      std::string pn = ptr_arg(aidx);
      if (pn.empty() || res_idx_e.empty()) continue;
      os << "      " << v << " " << (op[0] == 'a' ? "+=" : (op[0] == 's' ? "-=" : "*=")) << " " << pn << "[" << res_idx_e << "];\n";
    } else if (op == "add_scalar" || op == "sub_scalar" || op == "mul_scalar" || op == "div_scalar") {
      std::string sv = scalar_arg_or_lit(aidx, p0);
      os << "      " << v << " " << (op[0] == 'a' ? "+=" : (op[0] == 's' ? "-=" : (op[0] == 'm' ? "*=" : "/="))) << " " << sv << ";\n";
    } else if (op == "min_scalar") {
      os << "      " << v << " = fminf(" << v << ", " << scalar_arg_or_lit(aidx, p0) << ");\n";
    } else if (op == "max_scalar") {
      os << "      " << v << " = fmaxf(" << v << ", " << scalar_arg_or_lit(aidx, p0) << ");\n";
    } else if (op == "clamp" || op == "hardtanh") {
      os << "      " << v << " = fminf(fmaxf(" << v << ", " << hip_float_lit(p0) << "), " << hip_float_lit(p1) << ");\n";
    } else if (op == "leaky_relu" || op == "lrelu") {
      double sl = (p0 != 0.0) ? p0 : 0.01;
      os << "      { float _x=" << v << "; " << v << " = (_x > 0.0f) ? _x : (" << hip_float_lit(sl) << " * _x); }\n";
    } else if (op == "elu") {
      double al = (p0 != 0.0) ? p0 : 1.0;
      os << "      { float _x=" << v << "; " << v << " = (_x > 0.0f) ? _x : (" << hip_float_lit(al) << " * expm1f(_x)); }\n";
    } else if (op == "softplus") {
      double beta = (p0 != 0.0) ? p0 : 1.0, thr = (p1 != 0.0) ? p1 : 20.0;
      os << "      { float _x=" << v << ", _bx=" << hip_float_lit(beta) << "*_x; " << v
         << " = (_bx > " << hip_float_lit(thr) << ") ? _x : (log1pf(expf(_bx)) / " << hip_float_lit(beta) << "); }\n";
    } else if (op == "row_sum" || op == "maxpool2_row_sum_scale" || op == "conv_gap" || op == "conv_ch_min_tanh2") {
      // Handled as terminal reduction in matrix/conv epilogue.
    } else {
      emit_f32_epi_step(os, op, v, "");
    }
  }
}

void emit_f32_epi_chain(std::ostringstream &os, const std::string &epi, const std::string &v, const std::string &bias_e) {
  if (!bias_e.empty()) emit_f32_epi_step(os, "bias", v, bias_e);
  std::string rem = low(epi);
  if (rem == "bias" || rem == "add_bias" || rem == "none" || rem.empty()) return;
  for (size_t pos = 0; pos < rem.size();) {
    std::string tok;
    for (const char *mp : {"leaky_relu", "gelu_tanh", "clamp_0_6", "add_bias"}) {
      size_t len = std::strlen(mp);
      if (rem.compare(pos, len, mp) == 0 && (pos + len == rem.size() || rem[pos + len] == '_')) { tok = mp; break; }
    }
    if (tok.empty()) { size_t nx = rem.find('_', pos); tok = (nx == std::string::npos) ? rem.substr(pos) : rem.substr(pos, nx - pos); }
    if (tok != "bias" && tok != "add_bias" && !tok.empty()) emit_f32_epi_step(os, tok, v, "");
    pos += tok.size() + 1;
  }
}

// ---------------------------------------------------------------------------
// 2. Inline MLIR Post-TileMatmulOp Epilogue DAG Extractor
// ---------------------------------------------------------------------------

struct EpiStep {
  enum Kind { CONST, ACC, LOAD, ADD, SUB, MUL, DIV, MAX, MIN, NEG, EXP, EXP2, TANH, ERF, LOG, SQRT, RSQRT } kind = ACC;
  int op0 = -1, op1 = -1; double cval = 0.0; std::string ptr_name;
  enum LoadKind { L_SCALAR = 0, L_COL = 1, L_ROW = 2, L_MAT = 3 } lkind = L_SCALAR;
};
struct EpiDag { bool active = false; int root = -1; std::vector<EpiStep> steps; };

EpiDag extract_epi_dag(func::FuncOp entry, Value d_val, const std::vector<ParamSlot> &params) {
  EpiDag dag; Value stored_val;
  if (!d_val || d_val.use_empty()) return dag;
  entry.walk([&](tenon_hl::StoreOp st) { if (!stored_val) stored_val = st.getValue(); });
  if (!stored_val || stored_val == d_val) return dag;
  llvm::DenseMap<Value, int> memo; dag.steps.push_back(EpiStep{}); memo[d_val] = 0;
  auto build = [&](auto &self, Value v) -> int {
    if (auto it = memo.find(v); it != memo.end()) return it->second;
    Operation *def = v.getDefiningOp();
    if (!def) return -1;
    if (mlir::isa<tenon_hl::SplatOp, tenon_hl::ExpandDimsOp, tenon_hl::BroadcastOp, tenon_hl::ReshapeOp,
                  tenon_hl::EpilogueFuseOp, arith::TruncFOp, arith::ExtFOp>(def)) {
      int r = self(self, def->getOperand(0)); if (r >= 0) memo[v] = r; return r;
    }
    auto add_s = [&](EpiStep s) { int id = static_cast<int>(dag.steps.size()); dag.steps.push_back(std::move(s)); return memo[v] = id; };
    if (auto c = mlir::dyn_cast<arith::ConstantOp>(def)) {
      EpiStep s; s.kind = EpiStep::CONST;
      if (auto fa = mlir::dyn_cast<FloatAttr>(c.getValue())) s.cval = fa.getValueAsDouble();
      else if (auto da = mlir::dyn_cast<DenseElementsAttr>(c.getValue()); da && da.isSplat() && da.getElementType().isF32())
        s.cval = static_cast<double>(da.getSplatValue<float>());
      else return -1;
      return add_s(s);
    }
    if (auto ld = mlir::dyn_cast<tenon_hl::LoadOp>(def)) {
      auto ba = mlir::dyn_cast<BlockArgument>(ld.getBase());
      auto nm = ba ? entry.getArgAttrOfType<StringAttr>(ba.getArgNumber(), "tenon.name") : StringAttr();
      if (!nm || find_slot(params, true, {nm.getValue().str().c_str()}).empty()) return -1;
      EpiStep s; s.kind = EpiStep::LOAD; s.ptr_name = nm.getValue().str();
      if (auto st = mlir::dyn_cast<RankedTensorType>(ld.getType())) {
        if (st.getRank() >= 2 && st.getDimSize(0) > 1 && st.getDimSize(1) > 1) s.lkind = EpiStep::L_MAT;
        else if (st.getRank() >= 2 && st.getDimSize(0) > 1) s.lkind = EpiStep::L_ROW;
        else if (st.getRank() >= 1 && st.getDimSize(st.getRank() - 1) > 1) s.lkind = EpiStep::L_COL;
      }
      return add_s(s);
    }
    EpiStep::Kind k = EpiStep::ACC; bool is_bin = true;
    if (mlir::isa<arith::AddFOp>(def)) k = EpiStep::ADD; else if (mlir::isa<arith::SubFOp>(def)) k = EpiStep::SUB;
    else if (mlir::isa<arith::MulFOp>(def)) k = EpiStep::MUL; else if (mlir::isa<arith::DivFOp>(def)) k = EpiStep::DIV;
    else if (mlir::isa<arith::MaximumFOp, arith::MaxNumFOp>(def)) k = EpiStep::MAX;
    else if (mlir::isa<arith::MinimumFOp, arith::MinNumFOp>(def)) k = EpiStep::MIN;
    else {
      is_bin = false;
      if (mlir::isa<arith::NegFOp>(def)) k = EpiStep::NEG; else if (mlir::isa<math::ExpOp>(def)) k = EpiStep::EXP;
      else if (mlir::isa<math::Exp2Op>(def)) k = EpiStep::EXP2; else if (mlir::isa<math::TanhOp>(def)) k = EpiStep::TANH;
      else if (mlir::isa<math::ErfOp>(def)) k = EpiStep::ERF; else if (mlir::isa<math::LogOp>(def)) k = EpiStep::LOG;
      else if (mlir::isa<math::SqrtOp>(def)) k = EpiStep::SQRT; else if (mlir::isa<math::RsqrtOp>(def)) k = EpiStep::RSQRT;
      else return -1;
    }
    int o0 = self(self, def->getOperand(0)), o1 = is_bin ? self(self, def->getOperand(1)) : -1;
    if (o0 < 0 || (is_bin && o1 < 0)) return -1;
    EpiStep s; s.kind = k; s.op0 = o0; s.op1 = o1; return add_s(s);
  };
  if (int root = build(build, stored_val); root > 0) { dag.active = true; dag.root = root; }
  return dag;
}

void emit_epi_dag(std::ostringstream &os, const EpiDag &dag, const std::string &acc_v,
                  const std::string &row_e, const std::string &col_e, const std::string &n_e, const std::string &b_off_e) {
  static constexpr const char *kBin[] = {" + ", " - ", " * ", " / ", "fmaxf", "fminf"};
  static constexpr const char *kUn[] = {"-", "expf", "exp2f", "tanhf", "erff", "logf", "sqrtf", "rsqrtf"};
  os << "      { float _e0 = " << acc_v << ";\n";
  for (size_t i = 1; i < dag.steps.size(); ++i) {
    const EpiStep &s = dag.steps[i]; os << "        float _e" << i << " = ";
    if (s.kind == EpiStep::CONST) os << hip_float_lit(s.cval);
    else if (s.kind == EpiStep::LOAD) {
      std::string idx = (s.lkind == EpiStep::L_SCALAR) ? "0" : (s.lkind == EpiStep::L_COL) ? ("(" + col_e + ")") :
                        (s.lkind == EpiStep::L_ROW) ? ("(" + row_e + ")") : ("(int64_t)" + b_off_e + "+(int64_t)(" + row_e + ")*(int64_t)(" + n_e + ")+(" + col_e + ")");
      os << s.ptr_name << "[" << idx << "]";
    } else if (s.kind >= EpiStep::ADD && s.kind <= EpiStep::MIN) {
      int bi = s.kind - EpiStep::ADD;
      if (bi < 4) os << "_e" << s.op0 << kBin[bi] << "_e" << s.op1; else os << kBin[bi] << "(_e" << s.op0 << ", _e" << s.op1 << ")";
    } else if (s.kind >= EpiStep::NEG) os << kUn[s.kind - EpiStep::NEG] << "(_e" << s.op0 << ")";
    os << ";\n";
  }
  os << "        " << acc_v << " = _e" << dag.root << "; }\n";
}

// ---------------------------------------------------------------------------
// 3. FP32 Wave64 GEMV & MFMA GEMM Emitters
// ---------------------------------------------------------------------------

TranslateResult emit_kb_gemv_f32(func::FuncOp entry, const std::vector<ParamSlot> &params,
                                 const AmdTargetSpec &spec, const std::string &epi,
                                 const EpiDag &dag, bool trans_a, bool batched) {
  std::string a_p = find_slot(params, true, {"a", "a_ptr", "mat", "x"}, 0);
  std::string b_p = find_slot(params, true, {"b", "b_ptr", "x", "x_ptr", "vec"}, 1);
  std::string c_p = find_slot(params, true, {"c", "c_ptr", "y", "y_ptr", "out", "out_ptr"}, 2);
  std::string bias_p = find_slot(params, true, {"bias", "bias_ptr"});
  auto sn = [&](std::initializer_list<const char *> n, const char *fb) {
    std::string r = find_slot(params, false, n);
    return r.empty() ? std::string(fb) : ("(int64_t)" + r);
  };
  std::string bat_n = batched ? find_slot(params, false, {"b", "batch", "b_size"}) : std::string();
  const int32_t bx = 256;
  std::ostringstream os; emit_common_helpers(os, spec);
  os << "extern \"C\" __global__ __launch_bounds__(" << bx << ") void " << entry.getName().str() << "(" << decl_params(params) << ") {\n"
     << "  const int kb_M = (int)(" << sn({"m", "rows", "m_size"}, "1") << "), kb_K = (int)(" << sn({"k", "cols", "k_size"}, "1")
     << "), kb_B = (int)(" << (bat_n.empty() ? "1" : bat_n) << ");\n  if (kb_M <= 0 || kb_B <= 0) return;\n"
     << "  const int kb_bid = (gridDim.y > 1) ? (int)blockIdx.y : ((int)blockIdx.x / kb_M);\n"
     << "  const int kb_row = (gridDim.y > 1) ? (int)blockIdx.x : ((int)blockIdx.x % kb_M);\n  if (kb_bid >= kb_B || kb_row >= kb_M) return;\n"
     << "  const int64_t kb_sam = " << sn({"sam", "stride_am"}, trans_a ? "1" : "(int64_t)kb_K")
     << ", kb_sak = " << sn({"sak", "stride_ak"}, trans_a ? "(int64_t)kb_M" : "1")
     << ", kb_sbk = " << sn({"sbk", "stride_bk", "sx", "stride_x"}, "1")
     << ", kb_scm = " << sn({"scm", "stride_cm", "sy", "stride_y"}, "1") << ";\n"
     << "  const float* __restrict__ kb_ap = " << a_p << " + (int64_t)kb_bid * kb_M * kb_K + (int64_t)kb_row * kb_sam;\n"
     << "  const float* __restrict__ kb_bp = " << b_p << " + (int64_t)kb_bid * kb_K;\n  float kb_acc = 0.0f; const int kb_tid = (int)threadIdx.x;\n"
     << "  if (kb_K > 0) {\n    if (kb_sak == 1 && kb_sbk == 1 && (kb_K & 3) == 0 && ((reinterpret_cast<uintptr_t>(kb_ap) | reinterpret_cast<uintptr_t>(kb_bp)) & 15) == 0) {\n"
     << "      const int K4 = kb_K >> 2; const float4 *a4 = (const float4*)kb_ap, *b4 = (const float4*)kb_bp;\n"
     << "      const bool nt_ld = " << (spec.arch == AmdArch::Gfx942 ? "__builtin_amdgcn_readfirstlane(static_cast<int>((int64_t)kb_B * kb_M * kb_K * 4LL >= (32LL << 20)))" : "false") << ";\n"
     << "      const int K4_u = K4 & ~(" << (bx * 4 - 1) << ");\n"
     << "      if (nt_ld) {\n"
     << "        for (int i = kb_tid; i < K4_u; i += " << (bx * 4) << ") {\n"
     << "          f32x4 av0 = __builtin_nontemporal_load(reinterpret_cast<const f32x4*>(a4 + i));\n"
     << "          f32x4 bv0 = __builtin_nontemporal_load(reinterpret_cast<const f32x4*>(b4 + i));\n"
     << "          f32x4 av1 = __builtin_nontemporal_load(reinterpret_cast<const f32x4*>(a4 + i + " << bx << "));\n"
     << "          f32x4 bv1 = __builtin_nontemporal_load(reinterpret_cast<const f32x4*>(b4 + i + " << bx << "));\n"
     << "          f32x4 av2 = __builtin_nontemporal_load(reinterpret_cast<const f32x4*>(a4 + i + " << (bx * 2) << "));\n"
     << "          f32x4 bv2 = __builtin_nontemporal_load(reinterpret_cast<const f32x4*>(b4 + i + " << (bx * 2) << "));\n"
     << "          f32x4 av3 = __builtin_nontemporal_load(reinterpret_cast<const f32x4*>(a4 + i + " << (bx * 3) << "));\n"
     << "          f32x4 bv3 = __builtin_nontemporal_load(reinterpret_cast<const f32x4*>(b4 + i + " << (bx * 3) << "));\n"
     << "          kb_acc = fmaf(av0[0], bv0[0], fmaf(av0[1], bv0[1], fmaf(av0[2], bv0[2], fmaf(av0[3], bv0[3], kb_acc))));\n"
     << "          kb_acc = fmaf(av1[0], bv1[0], fmaf(av1[1], bv1[1], fmaf(av1[2], bv1[2], fmaf(av1[3], bv1[3], kb_acc))));\n"
     << "          kb_acc = fmaf(av2[0], bv2[0], fmaf(av2[1], bv2[1], fmaf(av2[2], bv2[2], fmaf(av2[3], bv2[3], kb_acc))));\n"
     << "          kb_acc = fmaf(av3[0], bv3[0], fmaf(av3[1], bv3[1], fmaf(av3[2], bv3[2], fmaf(av3[3], bv3[3], kb_acc))));\n"
     << "        }\n"
     << "        for (int i = K4_u + kb_tid; i < K4; i += " << bx << ") { f32x4 av = __builtin_nontemporal_load(reinterpret_cast<const f32x4*>(a4 + i)), bv = __builtin_nontemporal_load(reinterpret_cast<const f32x4*>(b4 + i)); kb_acc = fmaf(av[0], bv[0], fmaf(av[1], bv[1], fmaf(av[2], bv[2], fmaf(av[3], bv[3], kb_acc)))); }\n"
     << "      } else {\n"
     << "        for (int i = kb_tid; i < K4_u; i += " << (bx * 4) << ") {\n"
     << "          float4 av0 = a4[i], bv0 = b4[i], av1 = a4[i + " << bx << "], bv1 = b4[i + " << bx << "];\n"
     << "          float4 av2 = a4[i + " << (bx * 2) << "], bv2 = b4[i + " << (bx * 2) << "], av3 = a4[i + " << (bx * 3) << "], bv3 = b4[i + " << (bx * 3) << "];\n"
     << "          kb_acc = fmaf(av0.x, bv0.x, fmaf(av0.y, bv0.y, fmaf(av0.z, bv0.z, fmaf(av0.w, bv0.w, kb_acc))));\n"
     << "          kb_acc = fmaf(av1.x, bv1.x, fmaf(av1.y, bv1.y, fmaf(av1.z, bv1.z, fmaf(av1.w, bv1.w, kb_acc))));\n"
     << "          kb_acc = fmaf(av2.x, bv2.x, fmaf(av2.y, bv2.y, fmaf(av2.z, bv2.z, fmaf(av2.w, bv2.w, kb_acc))));\n"
     << "          kb_acc = fmaf(av3.x, bv3.x, fmaf(av3.y, bv3.y, fmaf(av3.z, bv3.z, fmaf(av3.w, bv3.w, kb_acc))));\n"
     << "        }\n"
     << "        for (int i = K4_u + kb_tid; i < K4; i += " << bx << ") { float4 av = a4[i], bv = b4[i]; kb_acc = fmaf(av.x, bv.x, fmaf(av.y, bv.y, fmaf(av.z, bv.z, fmaf(av.w, bv.w, kb_acc)))); }\n"
     << "      }\n"
     << "    } else for (int k = kb_tid; k < kb_K; k += " << bx << ") kb_acc = fmaf(kb_ap[(int64_t)k*kb_sak], kb_bp[(int64_t)k*kb_sbk], kb_acc);\n  }\n"
     << "  kb_acc = wave64_sum(kb_acc); __shared__ float kb_ws[4];\n  if ((kb_tid & 63) == 0) kb_ws[kb_tid >> 6] = kb_acc;\n  __syncthreads();\n"
     << "  if (kb_tid == 0) {\n    float kb_sum = kb_ws[0] + kb_ws[1] + kb_ws[2] + kb_ws[3];\n";
  if (dag.active) emit_epi_dag(os, dag, "kb_sum", "kb_row", "0", "1", "(int64_t)kb_bid * kb_M");
  else if (has_tenon_epi_arr(entry)) {
    os << "    float _rs0 = 0.0f, _rs1 = 0.0f;\n";
    emit_tenon_epi_dag(os, entry, params, "kb_sum", "kb_row", "(int64_t)kb_bid * kb_M + kb_row");
  }
  else emit_f32_epi_chain(os, epi, "kb_sum", bias_p.empty() ? "" : ("(" + bias_p + " ? " + bias_p + "[kb_row] : 0.0f)"));
  os << "    " << c_p << "[(int64_t)kb_bid * kb_M + (int64_t)kb_row * kb_scm] = kb_sum;\n  }\n}\n";
  return make_result(entry, os.str(), "kb_gemv_f32", params, spec, bx, 16, 1, 1, 1, 16, 1);
}

TranslateResult emit_kb_gemm_f32_cdna3_wide(
    func::FuncOp entry, const std::vector<ParamSlot> &params,
    const AmdTargetSpec &spec, const CompileOptions &opts,
    int64_t bm, int64_t bn, int64_t bk, int64_t bx_in, int64_t sk_in,
    bool trans_a, bool trans_b, bool batched, const std::string &epi,
    const std::string &structure, int64_t diag_off, bool input_struct,
    const EpiDag &dag, bool split_k_ws) {
  (void)opts;
  int64_t waves = 4, wm = 2, wn = 2;
  if (bm == 256 && bn == 128 && bx_in >= 512) { waves = 8; wm = 4; wn = 2; }
  else if (bm == 256) { waves = 4; wm = 2; wn = 2; }
  else if (bm == 128 && bn == 256 && bx_in >= 512) { waves = 8; wm = 2; wn = 4; }
  else if (bm == 128 && bn == 224 && bx_in >= 512) { waves = 8; wm = 4; wn = 2; }
  else if (bm == 128 && bn == 128 && bx_in >= 512) { waves = 8; wm = 4; wn = 2; }
  else { waves = 4; wm = 2; wn = 2; }
  const int64_t bx = waves * 64, tm = (bm / wm) / 16, tn = (bn / wn) / 16, bk4 = bk / 4, k_steps = bk / 4;
  const int64_t a_lds_elems = bm * bk, b_lds_elems = bn * bk;
  const int64_t lds_bytes = (a_lds_elems + b_lds_elems) * 4;
  const int64_t a_v4_it = (bm * bk4 + bx - 1) / bx, b_v4_it = (bn * bk4 + bx - 1) / bx;

  std::string a_p = find_slot(params, true, {"a", "a_ptr"}, 0), b_p = find_slot(params, true, {"b", "b_ptr"}, 1);
  std::string c_p = find_slot(params, true, {"c", "c_ptr", "out", "out_ptr", "y", "y_ptr"}, 2);
  std::string bias_p = find_slot(params, true, {"bias", "bias_ptr"});
  auto ce_g = entry->getAttrOfType<DictionaryAttr>("tenon.constexprs");
  if (!bias_p.empty() && ce_g && !ce_bool(ce_g, {"HAS_BIAS", "has_bias"}, true)) bias_p.clear();
  auto sn = [&](std::initializer_list<const char *> n, const char *fb) {
    std::string r = find_slot(params, false, n);
    return r.empty() ? std::string(fb) : ("(int64_t)" + r);
  };
  std::string bat_n = batched ? find_slot(params, false, {"b", "batch", "b_size"}) : std::string();
  const bool has_arr_epi = has_tenon_epi_arr(entry);
  auto [gemm_reduce_epi, gemm_reduce_scale] = find_tenon_reduce_epi(entry);
  const bool split_safe = (!batched && (epi == "none" || epi == "bias") && !dag.active && !has_arr_epi && gemm_reduce_epi.empty() && structure == "dense");
  const int64_t eff_sk = split_safe ? clamp_i64(sk_in, 1, 304) : 1;
  const bool use_ws_sk = (eff_sk > 1 && split_k_ws);
  const bool use_atomic_sk = (eff_sk > 1 && !split_k_ws);
  const bool lb2 = (lds_bytes <= 32768 && ((tm * tn) <= 16 || (waves == 4 && (tm * tn) <= 32 && bk <= 16)) && !dag.active && !has_arr_epi);

  const int64_t wide_agpr = opt_i64(opts, "gemm.wide_agpr", 1);
  const int64_t wide_kmaj = opt_i64(opts, "gemm.wide_kmaj", 1);
  const bool shfl_a = (wide_kmaj == 2) && (!trans_a) && (bk == 32) && ((bm % 4) == 0) && (((bm * bk4) % 64) == 0);
  const bool shfl_b = (wide_kmaj == 2) && (trans_b) && (bk == 32) && ((bn % 4) == 0) && (((bn * bk4) % 64) == 0);
  const bool kmaj_a = (wide_kmaj == 1) && (!trans_a) && (bk == 16 || bk == 32 || bk == 64);
  const bool kmaj_b = (wide_kmaj == 1) && (trans_b) && (bk == 16 || bk == 32 || bk == 64);
  const int64_t raw_aux = opt_i64(opts, "gemm.wide_aux", 1);

  std::ostringstream os; emit_common_helpers(os, spec);
  os << "__device__ __forceinline__ int kb_w_swzd(int k, int d) {\n"
     << "  return (d & ~31) | ((((d >> 2) & 7) ^ ((k & 1) << 2) ^ ((k >> 2) & 7)) << 2) | (d & 3);\n"
     << "}\n";
  os << "extern \"C\" __global__ __launch_bounds__(" << bx << ", " << (lb2 ? 2 : 1) << ")"
     << " void " << entry.getName().str() << "(" << decl_params(params) << ") {\n"
     << "  constexpr int BM=" << bm << ", BN=" << bn << ", BK=" << bk << ", BK4=" << bk4 << ", BX=" << bx << ", WN=" << wn << ", TM=" << tm << ", TN=" << tn << ";\n"
     << "  const int kb_M = (int)(" << sn({"m", "m_size"}, "1") << "), kb_N = (int)(" << sn({"n", "n_size"}, "1")
     << "), kb_K = (int)(" << sn({"k", "k_size"}, "0") << "), kb_B = " << (bat_n.empty() ? "1" : "(int)" + bat_n) << ";\n"
     << "  if (kb_M <= 0 || kb_N <= 0 || kb_B <= 0) return;\n"
     << "  const int num_m = (kb_M + BM - 1) / BM, num_n = (kb_N + BN - 1) / BN, tpb = num_m * num_n;\n"
     << "  const int grp_m = (num_m >= 16 && num_n >= 16) ? 16 : 8, ng = grp_m * num_n;\n";
  auto emit_pid_swz = [&](const char *pe) {
    os << "    const int gid = (" << pe << ") / ng, fm = gid * grp_m, gs = (num_m - fm < grp_m) ? (num_m - fm) : grp_m;\n"
       << "    pid_m = fm + (((" << pe << ") % ng) % gs); pid_n = ((" << pe << ") % ng) / gs;\n";
  };
  if (batched) {
    os << "  const int kb_bid = (gridDim.z > 1) ? (int)blockIdx.z : ((gridDim.y > 1) ? (int)blockIdx.y : ((int)blockIdx.x / tpb));\n"
       << "  const int pid_raw = (gridDim.z > 1 || gridDim.y > 1) ? (int)blockIdx.x : ((int)blockIdx.x % tpb);\n"
       << "  if (kb_bid >= kb_B || pid_raw >= tpb) return;\n  int pid_m, pid_n;\n"
       << "  if (kb_K <= 128 && (int64_t)kb_B * kb_M * kb_N >= 16777216LL && num_n >= 64) { pid_m = pid_raw / num_n; pid_n = ((pid_raw % num_n) + pid_m * 7) % num_n; } else {\n"
       << "    const int pid = " << (spec.xcd_count > 1 ? "tenon_xcd_remap(pid_raw, tpb)" : "pid_raw") << ";\n";
    emit_pid_swz("pid");
    os << "  }\n";
  } else {
    os << "  const int kb_bid = 0; int pid_m, pid_n;\n"
       << "  if (" << (eff_sk > 1 ? "(gridDim.z > 1 && gridDim.y > 1)" : "(gridDim.y > 1)")
       << ") { pid_m = (int)blockIdx.x; pid_n = (int)blockIdx.y; }\n"
       << "  else { const int pid_raw = (int)blockIdx.x; if (pid_raw >= tpb) return;\n"
       << "    if (kb_K <= 128 && (int64_t)kb_M * kb_N >= 16777216LL && num_n >= 64) { pid_m = pid_raw / num_n; pid_n = ((pid_raw % num_n) + pid_m * 7) % num_n; } else {\n"
       << "      const int pid = " << (spec.xcd_count > 1 ? "tenon_xcd_remap(pid_raw, tpb)" : "pid_raw") << ";\n";
    emit_pid_swz("pid");
    os << "    }\n  }\n";
  }
  os << "  if (pid_m >= num_m || pid_n >= num_n) return;\n  const int m0 = pid_m * BM, n0 = pid_n * BN;\n"
     << "  const int64_t kb_sam=" << sn({"sam","stride_am"}, trans_a?"1":"(int64_t)kb_K") << ", kb_sak=" << sn({"sak","stride_ak"}, trans_a?"(int64_t)kb_M":"1")
     << ", kb_sbk=" << sn({"sbk","stride_bk"}, trans_b?"1":"(int64_t)kb_N") << ", kb_sbn=" << sn({"sbn","stride_bn"}, trans_b?"(int64_t)kb_K":"1")
     << ", kb_scm=" << sn({"scm","stride_cm"}, "(int64_t)kb_N") << ", kb_scn=" << sn({"scn","stride_cn"}, "1") << ";\n";
  if (batched) {
    os << "  const int64_t kb_sab=" << sn({"sab","stride_ab"}, "(int64_t)kb_M*kb_K") << ", kb_sbb=" << sn({"sbb","stride_bb"}, "(int64_t)kb_K*kb_N")
       << ", kb_scb=" << sn({"scb","stride_cb"}, "(int64_t)kb_M*kb_N") << ";\n";
  } else {
    os << "  constexpr int64_t kb_sab = 0, kb_sbb = 0, kb_scb = 0;\n";
  }
  os << "  const float* __restrict__ kb_Ap = " << a_p << " + (int64_t)kb_bid * kb_sab;\n"
     << "  const float* __restrict__ kb_Bp = " << b_p << " + (int64_t)kb_bid * kb_sbb;\n"
     << "  float* __restrict__ kb_Cp = " << c_p << " + (int64_t)kb_bid * kb_scb;\n";
  if (eff_sk > 1) {
    os << "  const int eff_sk = (gridDim.z > 1) ? (int)gridDim.z : ((gridDim.y > 1) ? (int)gridDim.y : 1), kid = (gridDim.z > 1) ? (int)blockIdx.z : (int)blockIdx.y;\n"
       << "  int k_beg = 0, k_end = kb_K;\n  if (eff_sk > 1) { const int kps = (((kb_K+eff_sk-1)/eff_sk)+BK-1)/BK*BK; k_beg = kid*kps; k_end = (k_beg+kps<kb_K)?(k_beg+kps):kb_K; }\n"
       << (use_ws_sk ? "  kb_Cp += (int64_t)kid * kb_M * kb_N;\n" : "")
       << (use_ws_sk ? "" : "  if (eff_sk > 1 && kid > 0 && k_beg >= kb_K) return;\n");
  } else {
    os << "  constexpr int eff_sk = 1, kid = 0;\n  int k_beg = 0, k_end = kb_K;\n";
  }
  const int64_t total_lds_floats = a_lds_elems + b_lds_elems;
  const bool a_use_sstep = (!trans_a && ((bm * bk4) % bx == 0)) ||
                           (trans_a && ((bm * bk4) % bx == 0) && ((bx % (bm >> 2)) == 0));
  const bool b_use_sstep = (trans_b && ((bn * bk4) % bx == 0)) ||
                           (!trans_b && ((bn * bk4) % bx == 0) && ((bx % (bn >> 2)) == 0));
  // CDNA3 MUBUF buffer_load_dwordx4 requires only 4-byte alignment.
  // For sstep on !trans_a / trans_b, require stride >= k_end so OOB rows are strictly >= rbuf_lim.
  const std::string fast_a_expr = !trans_a
      ? "(kb_sak==1 && kb_sam >= k_end && (reinterpret_cast<uintptr_t>(kb_Ap)&3)==0)"
      : "(kb_sam==1 && (reinterpret_cast<uintptr_t>(kb_Ap)&3)==0 && ((m0 + BM <= kb_M) || (kb_M & 3) == 0 || kb_sak >= kb_M))";
  const std::string fast_b_expr = !trans_b
      ? "(kb_sbn==1 && (reinterpret_cast<uintptr_t>(kb_Bp)&3)==0 && ((n0 + BN <= kb_N) || (kb_N & 3) == 0 || kb_sbk >= kb_N))"
      : "(kb_sbk==1 && kb_sbn >= k_end && (reinterpret_cast<uintptr_t>(kb_Bp)&3)==0)";
  const std::string u4_a_expr = !trans_a ? "(kb_sak==1)" : "(kb_sam==1)";
  const std::string u4_b_expr = !trans_b ? "(kb_sbn==1)" : "(kb_sbk==1)";
  const std::string rbuf_a_lim_chk = !trans_a
      ? "(((int64_t)BM * kb_sam + k_end) * 4LL < 0x70000000LL)"
      : "(((int64_t)k_end * kb_sak + BM) * 4LL < 0x70000000LL)";
  const std::string rbuf_b_lim_chk = trans_b
      ? "(((int64_t)BN * kb_sbn + k_end) * 4LL < 0x70000000LL)"
      : "(((int64_t)k_end * kb_sbk + BN) * 4LL < 0x70000000LL)";
  os << "  __shared__ alignas(16) float kb_lds_pool[" << total_lds_floats << "];\n"
     << "  float* const kb_ldsA = kb_lds_pool;\n"
     << "  float* const kb_ldsB = kb_lds_pool + " << a_lds_elems << ";\n"
     << "  f32x4 kb_acc[TM][TN];\n  #pragma unroll\n  for (int i=0;i<TM;++i)\n  #pragma unroll\n  for (int j=0;j<TN;++j) kb_acc[i][j]=(f32x4){0.0f,0.0f,0.0f,0.0f};\n"
     << "  const int kb_tid = (int)threadIdx.x, kb_wid = kb_tid >> 6, kb_lane = kb_tid & 63, kb_wm = kb_wid / WN, kb_wn = kb_wid % WN, kb_lrc = kb_lane & 15, kb_lk = kb_lane >> 4;\n"
     << "  const uint32_t kb_flags = (uint32_t)__builtin_amdgcn_readfirstlane(\n"
     << "      (static_cast<int>(m0 + BM <= kb_M) << 0) |\n"
     << "      (static_cast<int>(n0 + BN <= kb_N) << 1) |\n"
     << "      (static_cast<int>(" << u4_a_expr << ") << 2) |\n"
     << "      (static_cast<int>(" << u4_b_expr << ") << 3) |\n"
     << "      (static_cast<int>(" << fast_a_expr << " && " << rbuf_a_lim_chk << ") << 4) |\n"
     << "      (static_cast<int>(" << fast_b_expr << " && " << rbuf_b_lim_chk << ") << 5));\n";

  auto a_lds_idx = [&](const std::string &mi_e, const std::string &k_e) {
    std::string r_e = "(kb_wm * TM + " + mi_e + ") * 16 + kb_lrc";
    if (kmaj_a) return "kb_lds_kmaj(" + r_e + ", " + k_e + ", BK)";
    return "(" + k_e + ") * BM + kb_w_swzd(" + k_e + ", " + r_e + ")";
  };
  auto b_lds_idx = [&](const std::string &ni_e, const std::string &k_e) {
    std::string c_e = "(kb_wn * TN + " + ni_e + ") * 16 + kb_lrc";
    if (kmaj_b) return "kb_lds_kmaj(" + c_e + ", " + k_e + ", BK)";
    return "(" + k_e + ") * BN + kb_w_swzd(" + k_e + ", " + c_e + ")";
  };

  auto emit_store_one_f4 = [&](const std::string &e_expr, const std::string &fv_expr,
                               int64_t dim, bool kc, bool use_kmaj_l, bool use_shfl_l,
                               const char *lds_arr, const char *indent) {
    const bool guard = ((dim * bk4) % bx) != 0;
    os << indent << "{ const int e = " << e_expr << ";\n";
    if (guard) os << indent << "  if (e < " << (dim * bk4) << ") {\n";
    if (kc && use_shfl_l) {
      os << indent << "    float _t0 = " << fv_expr << "[0], _t1 = " << fv_expr << "[1], _t2 = " << fv_expr << "[2], _t3 = " << fv_expr << "[3];\n"
         << indent << "    kb_shfl_transpose_4x4_s8(_t0, _t1, _t2, _t3, kb_lane);\n"
         << indent << "    const int lr = e / BK4, kc4 = (e % BK4) << 2, k_w = kc4 + ((kb_lane >> 3) & 3), r_w = lr & ~3;\n"
         << indent << "    *(f32x4*)(&" << lds_arr << "[k_w * " << dim << " + kb_w_swzd(k_w, r_w)]) = (f32x4){_t0, _t1, _t2, _t3};\n";
    } else if (kc && use_kmaj_l) {
      os << indent << "    const int lr = e / BK4, kc4 = (e % BK4) << 2;\n"
         << indent << "    *(f32x4*)(&" << lds_arr << "[kb_lds_kmaj(lr, kc4, BK)]) = " << fv_expr << ";\n";
    } else if (kc) {
      os << indent << "    const int lr = e / BK4, kc4 = (e % BK4) << 2;\n"
         << indent << "    " << lds_arr << "[(kc4 + 0) * " << dim << " + kb_w_swzd(kc4 + 0, lr)] = " << fv_expr << "[0];\n"
         << indent << "    " << lds_arr << "[(kc4 + 1) * " << dim << " + kb_w_swzd(kc4 + 1, lr)] = " << fv_expr << "[1];\n"
         << indent << "    " << lds_arr << "[(kc4 + 2) * " << dim << " + kb_w_swzd(kc4 + 2, lr)] = " << fv_expr << "[2];\n"
         << indent << "    " << lds_arr << "[(kc4 + 3) * " << dim << " + kb_w_swzd(kc4 + 3, lr)] = " << fv_expr << "[3];\n";
    } else {
      os << indent << "    const int kl = e / " << (dim >> 2) << ", lc4 = (e % " << (dim >> 2) << ") << 2;\n"
         << indent << "    *(f32x4*)(&" << lds_arr << "[kl * " << dim << " + kb_w_swzd(kl, lc4)]) = " << fv_expr << ";\n";
    }
    if (guard) os << indent << "  }\n";
    os << indent << "}\n";
  };

  // Runtime-loop direct-to-LDS loader (zero unrolled exec-mask cascades -> zero SGPR spills).
  auto emit_direct_lds_load = [&](int64_t dim, int64_t it_cnt, bool kc, bool use_kmaj_l, bool use_shfl_l,
                                  const char *lds_arr, const char *ptr, const char *d0, const char *dlim,
                                  const char *fdim, const char *u4flag, const char *sr, const char *sk_s,
                                  const char *kbv, const char *fullkb, const char *indent) {
    std::string eo = ((dim * bk4) % bx) ? ("_ei < " + std::to_string(dim * bk4) + " && ") : "";
    os << indent << "if (__builtin_amdgcn_readfirstlane(static_cast<int>((" << u4flag << ") && (" << fullkb << ")))) {\n"
       << indent << "  #pragma unroll 1\n"
       << indent << "  for (int it = 0; it < " << it_cnt << "; ++it) {\n"
       << indent << "    const int _ei = kb_tid + it * BX; f32x4 _fv = (f32x4){0.0f,0.0f,0.0f,0.0f};\n";
    if (kc) {
      os << indent << "    const int lr = _ei / BK4, kc4 = (_ei % BK4) << 2;\n"
         << indent << "    if (" << eo << "((" << fdim << ") || " << d0 << " + lr < " << dlim << ")) { const kb_ufloat4 _u = *(const kb_ufloat4*)(" << ptr << " + (int64_t)(" << d0 << " + lr) * " << sr << " + (" << kbv << " + kc4)); _fv = (f32x4){_u.x, _u.y, _u.z, _u.w}; }\n";
    } else {
      os << indent << "    const int kl = _ei / " << (dim >> 2) << ", lc4 = (_ei % " << (dim >> 2) << ") << 2;\n"
         << indent << "    if (" << eo << "((" << fdim << ") || " << d0 << " + lc4 + 3 < " << dlim << ")) { const kb_ufloat4 _u = *(const kb_ufloat4*)(" << ptr << " + (int64_t)(" << kbv << " + kl) * " << sk_s << " + (" << d0 << " + lc4)); _fv = (f32x4){_u.x, _u.y, _u.z, _u.w}; }\n"
         << indent << "    else if (" << eo << "(" << d0 << " + lc4 < " << dlim << ")) { const float* _rp = " << ptr << " + (int64_t)(" << kbv << " + kl) * " << sk_s << " + (" << d0 << " + lc4); _fv[0] = _rp[0]; if (" << d0 << " + lc4 + 1 < " << dlim << ") _fv[1] = _rp[1]; if (" << d0 << " + lc4 + 2 < " << dlim << ") _fv[2] = _rp[2]; }\n";
    }
    emit_store_one_f4("_ei", "_fv", dim, kc, use_kmaj_l, use_shfl_l, lds_arr, (std::string(indent) + "    ").c_str());
    os << indent << "  }\n"
       << indent << "} else {\n"
       << indent << "  #pragma unroll 1\n"
       << indent << "  for (int it = 0; it < " << it_cnt << "; ++it) {\n"
       << indent << "    const int _ei = kb_tid + it * BX; f32x4 _fv = (f32x4){0.0f,0.0f,0.0f,0.0f};\n";
    if (kc) {
      os << indent << "    const int lr = _ei / BK4, kc4 = (_ei % BK4) << 2;\n"
         << indent << "    if (" << eo << "((" << fdim << ") || " << d0 << " + lr < " << dlim << ")) {\n"
         << indent << "      const int64_t br = (int64_t)(" << d0 << " + lr) * " << sr << ";\n"
         << indent << "      if (" << kbv << " + kc4 + 0 < k_end) _fv[0] = " << ptr << "[br + (int64_t)(" << kbv << " + kc4 + 0) * " << sk_s << "];\n"
         << indent << "      if (" << kbv << " + kc4 + 1 < k_end) _fv[1] = " << ptr << "[br + (int64_t)(" << kbv << " + kc4 + 1) * " << sk_s << "];\n"
         << indent << "      if (" << kbv << " + kc4 + 2 < k_end) _fv[2] = " << ptr << "[br + (int64_t)(" << kbv << " + kc4 + 2) * " << sk_s << "];\n"
         << indent << "      if (" << kbv << " + kc4 + 3 < k_end) _fv[3] = " << ptr << "[br + (int64_t)(" << kbv << " + kc4 + 3) * " << sk_s << "];\n"
         << indent << "    }\n";
    } else {
      os << indent << "    const int kl = _ei / " << (dim >> 2) << ", lc4 = (_ei % " << (dim >> 2) << ") << 2;\n"
         << indent << "    if (" << eo << "(" << kbv << " + kl < k_end)) {\n"
         << indent << "      const int64_t bk_o = (int64_t)(" << kbv << " + kl) * " << sk_s << ";\n"
         << indent << "      if ((" << fdim << ") || " << d0 << " + lc4 + 0 < " << dlim << ") _fv[0] = " << ptr << "[bk_o + (int64_t)(" << d0 << " + lc4 + 0) * " << sr << "];\n"
         << indent << "      if ((" << fdim << ") || " << d0 << " + lc4 + 1 < " << dlim << ") _fv[1] = " << ptr << "[bk_o + (int64_t)(" << d0 << " + lc4 + 1) * " << sr << "];\n"
         << indent << "      if ((" << fdim << ") || " << d0 << " + lc4 + 2 < " << dlim << ") _fv[2] = " << ptr << "[bk_o + (int64_t)(" << d0 << " + lc4 + 2) * " << sr << "];\n"
         << indent << "      if ((" << fdim << ") || " << d0 << " + lc4 + 3 < " << dlim << ") _fv[3] = " << ptr << "[bk_o + (int64_t)(" << d0 << " + lc4 + 3) * " << sr << "];\n"
         << indent << "    }\n";
    }
    emit_store_one_f4("_ei", "_fv", dim, kc, use_kmaj_l, use_shfl_l, lds_arr, (std::string(indent) + "    ").c_str());
    os << indent << "  }\n"
       << indent << "}\n";
  };

  os << "  if (__builtin_amdgcn_readfirstlane(static_cast<int>(k_beg < k_end))) {\n";
  if (k_steps == 8) {
    const int64_t mf = tm * tn;
    const int64_t n_dsr = tm + tn;
    const int64_t n_mid = a_v4_it + b_v4_it;
    const int64_t wg_gap = (mf >= 32) ? 2 : 1;
    os << "    const bool _edge_unaligned = "
       << (trans_a ? "(!(kb_flags & 1u) && (kb_M & 3) != 0)" : "false")
       << " || "
       << (!trans_b ? "(!(kb_flags & 2u) && (kb_N & 3) != 0)" : "false") << ";\n"
       << "    const int k_span_fw = _edge_unaligned ? (k_end - k_beg - 1) : (k_end - k_beg);\n"
       << "    const int k_total = (k_span_fw > 0) ? (k_span_fw / BK) : 0;\n"
       << "    const int k_full_end = k_beg + k_total * BK;\n"
       << "    const bool use_fast_wide = __builtin_amdgcn_readfirstlane(static_cast<int>(k_total >= 2 && (kb_flags & 16u) && (kb_flags & 32u)));\n"
       << "    if (use_fast_wide) {\n"
       << "      const float* __restrict__ a_tbase = kb_Ap + " << (!trans_a ? "(int64_t)m0 * kb_sam" : "(int64_t)m0") << ";\n"
       << "      const float* __restrict__ b_tbase = kb_Bp + " << (trans_b ? "(int64_t)n0 * kb_sbn" : "(int64_t)n0") << ";\n"
       << "      const int rem_m = (kb_flags & 1u) ? BM : (kb_M - m0);\n"
       << "      const int rem_n = (kb_flags & 2u) ? BN : (kb_N - n0);\n"
       << "      const int rem_m4 = (rem_m + 3) & ~3, rem_n4 = (rem_n + 3) & ~3;\n"
       << "      const uint32_t rbuf_a_lim = " << (!trans_a ? "(uint32_t)(((int64_t)(rem_m - 1) * kb_sam + k_full_end) * 4LL)" : "(uint32_t)(((int64_t)(k_full_end - 1) * kb_sak + rem_m4) * 4LL)") << ";\n"
       << "      const uint32_t rbuf_b_lim = " << (trans_b ? "(uint32_t)(((int64_t)(rem_n - 1) * kb_sbn + k_full_end) * 4LL)" : "(uint32_t)(((int64_t)(k_full_end - 1) * kb_sbk + rem_n4) * 4LL)") << ";\n"
       << "      const u32x4 rsrc_a = tenon_make_rsrc(a_tbase, rbuf_a_lim);\n"
       << "      const u32x4 rsrc_b = tenon_make_rsrc(b_tbase, rbuf_b_lim);\n";
    if (a_use_sstep) {
      if (!trans_a) {
        os << "      const int32_t a_voff0 = (int32_t)(((int64_t)(kb_tid / BK4) * kb_sam + ((kb_tid % BK4) << 2)) * 4);\n"
           << "      const int32_t a_sstep = (int32_t)((int64_t)(BX / BK4) * kb_sam * 4);\n";
      } else {
        os << "      const int _a_kl0 = kb_tid / " << (bm >> 2) << ", _a_lc4 = (kb_tid % " << (bm >> 2) << ") << 2;\n"
           << "      const int32_t a_voff0 = (((kb_flags & 1u) || m0 + _a_lc4 < kb_M)) ? (int32_t)(((int64_t)_a_kl0 * kb_sak + _a_lc4) * 4) : int32_t(0x80000000);\n"
           << "      const int32_t a_sstep = (int32_t)((int64_t)(BX / " << (bm >> 2) << ") * kb_sak * 4);\n";
      }
    } else {
      os << "      int32_t a_voff[" << a_v4_it << "];\n";
      for (int64_t it = 0; it < a_v4_it; ++it) {
        std::string eo = ((bm * bk4) % bx) ? ("e < " + std::to_string(bm * bk4) + " && ") : "";
        os << "      { const int e = kb_tid + " << (it * bx) << ";\n";
        if (!trans_a)
          os << "        const int lr = e / BK4, kc4 = (e % BK4) << 2;\n"
             << "        a_voff[" << it << "] = (" << eo << "((kb_flags & 1u) || m0 + lr < kb_M)) ? (int32_t)(((int64_t)lr * kb_sam + kc4) * 4) : int32_t(0x80000000); }\n";
        else
          os << "        const int kl = e / " << (bm >> 2) << ", lc4 = (e % " << (bm >> 2) << ") << 2;\n"
             << "        a_voff[" << it << "] = (" << eo << "((kb_flags & 1u) || m0 + lc4 < kb_M)) ? (int32_t)(((int64_t)kl * kb_sak + lc4) * 4) : int32_t(0x80000000); }\n";
      }
    }
    if (b_use_sstep) {
      if (trans_b) {
        os << "      const int32_t b_voff0 = (int32_t)(((int64_t)(kb_tid / BK4) * kb_sbn + ((kb_tid % BK4) << 2)) * 4);\n"
           << "      const int32_t b_sstep = (int32_t)((int64_t)(BX / BK4) * kb_sbn * 4);\n";
      } else {
        os << "      const int _b_kl0 = kb_tid / " << (bn >> 2) << ", _b_lc4 = (kb_tid % " << (bn >> 2) << ") << 2;\n"
           << "      const int32_t b_voff0 = (((kb_flags & 2u) || n0 + _b_lc4 < kb_N)) ? (int32_t)(((int64_t)_b_kl0 * kb_sbk + _b_lc4) * 4) : int32_t(0x80000000);\n"
           << "      const int32_t b_sstep = (int32_t)((int64_t)(BX / " << (bn >> 2) << ") * kb_sbk * 4);\n";
      }
    } else {
      os << "      int32_t b_voff[" << b_v4_it << "];\n";
      for (int64_t it = 0; it < b_v4_it; ++it) {
        std::string eo = ((bn * bk4) % bx) ? ("e < " + std::to_string(bn * bk4) + " && ") : "";
        os << "      { const int e = kb_tid + " << (it * bx) << ";\n";
        if (trans_b)
          os << "        const int lr = e / BK4, kc4 = (e % BK4) << 2;\n"
             << "        b_voff[" << it << "] = (" << eo << "((kb_flags & 2u) || n0 + lr < kb_N)) ? (int32_t)(((int64_t)lr * kb_sbn + kc4) * 4) : int32_t(0x80000000); }\n";
        else
          os << "        const int kl = e / " << (bn >> 2) << ", lc4 = (e % " << (bn >> 2) << ") << 2;\n"
             << "        b_voff[" << it << "] = (" << eo << "((kb_flags & 2u) || n0 + lc4 < kb_N)) ? (int32_t)(((int64_t)kl * kb_sbk + lc4) * 4) : int32_t(0x80000000); }\n";
      }
    }
    os << "      i32x4 pa[" << a_v4_it << "], pb[" << b_v4_it << "];\n"
       << "      float af[2][TM], bf[2][TN], af2[TM], bf2[TN];\n"
       << "      const int k_stag = (eff_sk == 1) ? (((pid_n & 31) * 2) % k_total) : 0;\n"
       << "      auto ld_one = [&](int idx, int32_t soff_ka, int32_t soff_kb) __attribute__((always_inline)) {\n"
       << "        if (idx < " << a_v4_it << ") pa[idx] = tenon_raw_buf_load(rsrc_a, "
       << (a_use_sstep ? "a_voff0, soff_ka + idx * a_sstep" : "a_voff[idx], soff_ka") << ", " << raw_aux << ");\n"
       << "        else { const int bi = idx - " << a_v4_it << "; pb[bi] = tenon_raw_buf_load(rsrc_b, "
       << (b_use_sstep ? "b_voff0, soff_kb + bi * b_sstep" : "b_voff[bi], soff_kb") << ", " << raw_aux << "); }\n"
       << "      };\n"
       << "      auto load_g = [&](int kr) __attribute__((always_inline)) {\n"
       << "        const int k_cur = k_beg + kr * BK;\n"
       << "        const int32_t soff_ka = (int32_t)((int64_t)k_cur * kb_sak * 4);\n"
       << "        const int32_t soff_kb = (int32_t)((int64_t)k_cur * kb_sbk * 4);\n"
       << "        #pragma unroll\n        for (int idx = 0; idx < " << n_mid << "; ++idx) ld_one(idx, soff_ka, soff_kb);\n"
       << "      };\n"
       << "      auto st_one = [&](int idx) __attribute__((always_inline)) {\n"
       << "        if (idx < " << a_v4_it << ") {\n"
       << "          const f32x4 _fv = __builtin_bit_cast(f32x4, pa[idx]);\n";
    emit_store_one_f4("kb_tid + idx * BX", "_fv", bm, !trans_a, kmaj_a, shfl_a, "kb_ldsA", "          ");
    os << "        } else {\n"
       << "          const int bi = idx - " << a_v4_it << ";\n"
       << "          const f32x4 _fv = __builtin_bit_cast(f32x4, pb[bi]);\n";
    emit_store_one_f4("kb_tid + bi * BX", "_fv", bn, trans_b, kmaj_b, shfl_b, "kb_ldsB", "          ");
    os << "        }\n"
       << "      };\n"
       << "      auto store_lds = [&]() __attribute__((always_inline)) {\n"
       << "        #pragma unroll\n        for (int idx = 0; idx < " << n_mid << "; ++idx) st_one(idx);\n"
       << "      };\n"
       << "      auto rd_one = [&](int idx, int ks_v, float *af_dst, float *bf_dst) __attribute__((always_inline)) {\n"
       << "        const int k_v = ks_v * 4 + kb_lk;\n"
       << "        if (idx < TM) af_dst[idx] = kb_ldsA[" << a_lds_idx("idx", "k_v") << "];\n"
       << "        else { const int ni = idx - TM; bf_dst[ni] = kb_ldsB[" << b_lds_idx("ni", "k_v") << "]; }\n"
       << "      };\n"
       << "      auto rd_ks = [&](int ks_v, float *af_dst, float *bf_dst) __attribute__((always_inline)) {\n"
       << "        #pragma unroll\n        for (int idx = 0; idx < " << n_dsr << "; ++idx) rd_one(idx, ks_v, af_dst, bf_dst);\n"
       << "      };\n"
       << "      auto mfma_xy = [&](int mi, int ni, const float *af_s, const float *bf_s) __attribute__((always_inline)) {\n";
    if (wide_agpr) {
      os << "        asm volatile(\"v_mfma_f32_16x16x4f32 %0, %1, %2, %0\" : \"+a\"(kb_acc[mi][ni]) : \"v\"(bf_s[ni]), \"v\"(af_s[mi]));\n";
    } else {
      os << "        kb_acc[mi][ni] = __builtin_amdgcn_mfma_f32_16x16x4f32(bf_s[ni], af_s[mi], kb_acc[mi][ni], 0, 0, 0);\n";
    }
    os << "      };\n"
       << "      auto mfma_ks = [&](const float *af_s, const float *bf_s) __attribute__((always_inline)) {\n"
       << "        #pragma unroll\n        for (int mi = 0; mi < TM; ++mi)\n"
       << "        #pragma unroll\n        for (int ni = 0; ni < TN; ++ni) mfma_xy(mi, ni, af_s, bf_s);\n"
       << "      };\n"
       << "      load_g(k_stag);\n"
       << "      store_lds();\n"
       << "      __syncthreads();\n"
       << "      rd_ks(0, af[0], bf[0]);\n"
       << "      { int k1 = k_stag + 1; if (k1 >= k_total) k1 -= k_total; load_g(k1); }\n"
       << "      for (int k_idx = 0; k_idx < k_total - 2; ++k_idx) {\n"
       << "        int kr = k_stag + k_idx + 2; if (kr >= k_total) kr -= k_total;\n"
       << "        const int k_cur = k_beg + kr * BK;\n"
       << "        const int32_t soff_ka = (int32_t)((int64_t)k_cur * kb_sak * 4);\n"
       << "        const int32_t soff_kb = (int32_t)((int64_t)k_cur * kb_sbk * 4);\n";
    const int64_t rd_span = std::max<int64_t>(1, mf - 2);
    std::vector<std::vector<int64_t>> rd_at(mf);
    for (int64_t i = 0; i < n_dsr; ++i)
      rd_at[std::min<int64_t>(mf - 1, (i * rd_span) / n_dsr)].push_back(i);
    for (int64_t ks = 0; ks < 5; ++ks) {
      const int p = static_cast<int>(ks & 1), np = p ^ 1;
      for (int64_t m = 0; m < mf; ++m) {
        for (int64_t idx : rd_at[m])
          os << "        rd_one(" << idx << ", " << (ks + 1) << ", af[" << np << "], bf[" << np << "]);\n";
        os << "        mfma_xy(" << (m / tn) << ", " << (m % tn) << ", af[" << p << "], bf[" << p << "]);\n";
      }
    }
    const int64_t half_m = std::max<int64_t>(1, mf / 2);
    const int64_t hi_span = std::max<int64_t>(1, mf - 1 - half_m);
    std::vector<std::vector<int64_t>> rd6_at(mf), rd7_at(mf);
    for (int64_t i = 0; i < n_dsr; ++i) {
      rd6_at[std::min<int64_t>(half_m - 1, (i * half_m) / n_dsr)].push_back(i);
      rd7_at[std::min<int64_t>(mf - 1, half_m + (i * hi_span) / n_dsr)].push_back(i);
    }
    for (int64_t m = 0; m < mf; ++m) {
      for (int64_t idx : rd6_at[m])
        os << "        rd_one(" << idx << ", 6, af[0], bf[0]);\n";
      for (int64_t idx : rd7_at[m])
        os << "        rd_one(" << idx << ", 7, af2, bf2);\n";
      os << "        mfma_xy(" << (m / tn) << ", " << (m % tn) << ", af[1], bf[1]);\n";
    }
    os << "        __syncthreads();\n";
    const int64_t wg_span = std::max<int64_t>(1, mf - 1 - wg_gap);
    std::vector<std::vector<int64_t>> st_at(mf), ld_at(mf);
    for (int64_t i = 0; i < n_mid; ++i) {
      int64_t wm_i = std::min<int64_t>(mf - 1 - wg_gap, (i * wg_span) / n_mid);
      int64_t gm_i = std::min<int64_t>(mf - 1, wm_i + wg_gap);
      st_at[wm_i].push_back(i);
      ld_at[gm_i].push_back(i);
    }
    for (int64_t m = 0; m < mf; ++m) {
      for (int64_t idx : st_at[m])
        os << "        st_one(" << idx << ");\n";
      for (int64_t idx : ld_at[m])
        os << "        ld_one(" << idx << ", soff_ka, soff_kb);\n";
      os << "        mfma_xy(" << (m / tn) << ", " << (m % tn) << ", af[0], bf[0]);\n";
    }
    os << "        __syncthreads();\n";
    for (int64_t m = 0; m < mf; ++m) {
      for (int64_t idx : rd_at[m])
        os << "        rd_one(" << idx << ", 0, af[0], bf[0]);\n";
      os << "        mfma_xy(" << (m / tn) << ", " << (m % tn) << ", af2, bf2);\n";
    }
    os << "      }\n"
       // Drain 1 (tile k_total - 2): af[0]/bf[0] already holds ks=0; avoid runtime af[p] indexing.
       << "      mfma_ks(af[0], bf[0]);\n"
       << "      #pragma unroll 1\n      for (int ks = 1; ks < 6; ++ks) { rd_ks(ks, af[0], bf[0]); mfma_ks(af[0], bf[0]); }\n"
       << "      rd_ks(6, af[0], bf[0]); rd_ks(7, af2, bf2);\n"
       << "      __syncthreads();\n"
       << "      store_lds();\n"
       << "      mfma_ks(af[0], bf[0]);\n"
       << "      __syncthreads();\n"
       << "      rd_ks(0, af[0], bf[0]);\n"
       << "      mfma_ks(af2, bf2);\n"
       // Drain 2 (tile k_total - 1): af[0]/bf[0] already holds ks=0.
       << "      mfma_ks(af[0], bf[0]);\n"
       << "      #pragma unroll 1\n      for (int ks = 1; ks < 8; ++ks) { rd_ks(ks, af[0], bf[0]); mfma_ks(af[0], bf[0]); }\n"
       // Optional non-multiple-of-32 K-tail (direct-to-LDS runtime loop, zero SGPR spills)
       << "      if (__builtin_amdgcn_readfirstlane(static_cast<int>(k_full_end < k_end))) {\n"
       << "        __syncthreads();\n";
    emit_direct_lds_load(bm, a_v4_it, !trans_a, kmaj_a, shfl_a, "kb_ldsA", "kb_Ap", "m0", "kb_M", "kb_flags & 1u", "0", "kb_sam", "kb_sak", "k_full_end", "0", "        ");
    emit_direct_lds_load(bn, b_v4_it, trans_b, kmaj_b, shfl_b, "kb_ldsB", "kb_Bp", "n0", "kb_N", "kb_flags & 2u", "0", "kb_sbn", "kb_sbk", "k_full_end", "0", "        ");
    os << "        __syncthreads();\n"
       << "        #pragma unroll 1\n        for (int ks = 0; ks < 8; ++ks) { rd_ks(ks, af[0], bf[0]); mfma_ks(af[0], bf[0]); }\n"
       << "      }\n";
    if (wide_agpr) {
      os << "      __builtin_amdgcn_sched_barrier(0); asm volatile(\"s_nop 6\" ::: \"memory\"); __builtin_amdgcn_sched_barrier(0);\n";
    }
    os << "    } else {\n";
  } else {
    os << "    {\n";
  }
  // Clean low-SGPR fallback path: direct-to-LDS runtime loops + double-buffered MFMA.
  os << "      #pragma unroll 1\n      for (int kb = k_beg; kb < k_end; kb += BK) {\n"
     << "        const bool full_kb = __builtin_amdgcn_readfirstlane(static_cast<int>(kb + BK <= k_end));\n";
  emit_direct_lds_load(bm, a_v4_it, !trans_a, kmaj_a, shfl_a, "kb_ldsA", "kb_Ap", "m0", "kb_M", "kb_flags & 1u", "kb_flags & 4u", "kb_sam", "kb_sak", "kb", "full_kb", "        ");
  emit_direct_lds_load(bn, b_v4_it, trans_b, kmaj_b, shfl_b, "kb_ldsB", "kb_Bp", "n0", "kb_N", "kb_flags & 2u", "kb_flags & 8u", "kb_sbn", "kb_sbk", "kb", "full_kb", "        ");
  os << "        __syncthreads();\n"
     << "        #pragma unroll 1\n        for (int ks = 0; ks < " << k_steps << "; ++ks) {\n"
     << "          const int k_v = ks * 4 + kb_lk;\n"
     << "          float af[TM], bf[TN];\n"
     << "          #pragma unroll\n          for (int i = 0; i < TM; ++i) af[i] = kb_ldsA[" << a_lds_idx("i", "k_v") << "];\n"
     << "          #pragma unroll\n          for (int j = 0; j < TN; ++j) bf[j] = kb_ldsB[" << b_lds_idx("j", "k_v") << "];\n"
     << "          #pragma unroll\n          for (int i = 0; i < TM; ++i)\n"
     << "          #pragma unroll\n          for (int j = 0; j < TN; ++j)\n";
  if (wide_agpr) {
    os << "            asm volatile(\"v_mfma_f32_16x16x4f32 %0, %1, %2, %0\" : \"+a\"(kb_acc[i][j]) : \"v\"(bf[j]), \"v\"(af[i]));\n";
  } else {
    os << "            kb_acc[i][j] = __builtin_amdgcn_mfma_f32_16x16x4f32(bf[j], af[i], kb_acc[i][j], 0, 0, 0);\n";
  }
  os << "        }\n"
     << "        __syncthreads();\n"
     << "      }\n";
  if (wide_agpr) {
    os << "      __builtin_amdgcn_sched_barrier(0); asm volatile(\"s_nop 6\" ::: \"memory\"); __builtin_amdgcn_sched_barrier(0);\n";
  }
  os << "    }\n  }\n";

  const bool lazy_bias = (tm * tn >= 32);
  if (!bias_p.empty() && !dag.active && !has_arr_epi && !lazy_bias) {
    os << "  float _bv[TN][4];\n  #pragma unroll\n  for (int j=0; j<TN; ++j) {\n"
       << "    const int cn0 = n0 + (kb_wn * TN + j) * 16 + (kb_lk << 2);\n"
       << "    for (int q=0; q<4; ++q) _bv[j][q] = (" << (eff_sk > 1 ? "(kid==0 && " + bias_p + ")" : bias_p) << " && ((kb_flags & 2u) || cn0+q < kb_N)) ? " << bias_p << "[cn0+q] : 0.0f;\n  }\n";
  }

  auto emit_wide_epi_4 = [&](bool need_m_guard) {
    const std::string bias_ok = (eff_sk > 1) ? ("(kid==0 && " + bias_p + ")") : bias_p;
    for (int q = 0; q < 4; ++q) {
      std::string cond = "((kb_flags & 2u) || cn0 + " + std::to_string(q) + " < kb_N)";
      if (need_m_guard) cond = "((kb_flags & 1u) || rm < kb_M) && " + cond;
      if (dag.active) {
        os << "        if (" << cond << ") {\n";
        emit_epi_dag(os, dag, "v" + std::to_string(q), "rm", "cn0 + " + std::to_string(q), "kb_N", "(int64_t)kb_bid * kb_scb");
        os << "        }\n";
      } else if (has_arr_epi) {
        std::string ri = "(int64_t)kb_bid*kb_scb+(int64_t)rm*kb_scm+(int64_t)(cn0+" + std::to_string(q) + ")*kb_scn";
        os << "        if (" << cond << ") { float _rs0 = 0.0f, _rs1 = 0.0f;\n";
        emit_tenon_epi_dag(os, entry, params, "v" + std::to_string(q), "cn0 + " + std::to_string(q), ri);
        os << "        }\n";
      } else if (!bias_p.empty() || epi != "none") {
        os << "        if (" << cond << ") {\n";
        std::string b_expr;
        if (!bias_p.empty()) {
          b_expr = lazy_bias
              ? ("(" + bias_ok + " ? " + bias_p + "[cn0+" + std::to_string(q) + "] : 0.0f)")
              : ("_bv[j][" + std::to_string(q) + "]");
        }
        emit_f32_epi_chain(os, epi, "v" + std::to_string(q), b_expr);
        os << "        }\n";
      }
    }
  };

  if (!gemm_reduce_epi.empty()) {
    const bool is_mp = (gemm_reduce_epi == "maxpool2_row_sum_scale");
    os << "  #pragma unroll\n  for (int i=0; i<TM; ++i) {\n"
       << "    const int rm = m0 + (kb_wm * TM + i) * 16 + kb_lrc; float rsum = 0.0f;\n"
       << "    #pragma unroll\n    for (int j=0; j<TN; ++j) {\n"
       << "      const int cn0 = n0 + (kb_wn * TN + j) * 16 + (kb_lk << 2);\n"
       << "      float v0 = kb_acc[i][j][0], v1 = kb_acc[i][j][1], v2 = kb_acc[i][j][2], v3 = kb_acc[i][j][3];\n";
    emit_wide_epi_4(true);
    os << "      v0 = ((kb_flags & 2u) || cn0+0 < kb_N) ? v0 : " << (is_mp ? "-INFINITY" : "0.0f") << ";\n"
       << "      v1 = ((kb_flags & 2u) || cn0+1 < kb_N) ? v1 : " << (is_mp ? "-INFINITY" : "0.0f") << ";\n"
       << "      v2 = ((kb_flags & 2u) || cn0+2 < kb_N) ? v2 : " << (is_mp ? "-INFINITY" : "0.0f") << ";\n"
       << "      v3 = ((kb_flags & 2u) || cn0+3 < kb_N) ? v3 : " << (is_mp ? "-INFINITY" : "0.0f") << ";\n";
    if (is_mp) {
      os << "      if ((kb_flags & 2u) || cn0 + 1 < kb_N) rsum += fmaxf(v0, v1);\n"
         << "      if ((kb_flags & 2u) || cn0 + 3 < kb_N) rsum += fmaxf(v2, v3);\n";
    } else {
      os << "      rsum += (v0 + v1) + (v2 + v3);\n";
    }
    os << "    }\n"
       << "    rsum += __shfl_xor(rsum, 16, 64);\n"
       << "    rsum += __shfl_xor(rsum, 32, 64);\n"
       << "    if (kb_lk == 0 && ((kb_flags & 1u) || rm < kb_M)) atomicAdd(kb_Cp + rm, " << (is_mp ? ("rsum * " + hip_float_lit(gemm_reduce_scale)) : "rsum") << ");\n"
       << "  }\n}\n";
    return make_result(entry, os.str(), "kb_mfma_f32", params, spec, (int32_t)bx, (int32_t)lds_bytes, 1, (int32_t)bm, (int32_t)bn, (int32_t)bk, 1);
  }

  os << "  const bool fast_c4 = (kb_scn == 1 && (kb_N & 3) == 0 && (kb_scm & 3) == 0 && (reinterpret_cast<uintptr_t>(kb_Cp) & 15) == 0);\n"
     << "  const bool nt_c_store = __builtin_amdgcn_readfirstlane(static_cast<int>(eff_sk == 1 && kb_K <= 128 && (int64_t)kb_M * kb_N >= 16777216LL));\n"
     << "  #pragma unroll\n  for (int i=0; i<TM; ++i) {\n"
     << "    const int rm = m0 + (kb_wm * TM + i) * 16 + kb_lrc;\n"
     << "    if ((kb_flags & 1u) || rm < kb_M) {\n"
     << "      #pragma unroll\n      for (int j=0; j<TN; ++j) {\n"
     << "        const int cn0 = n0 + (kb_wn * TN + j) * 16 + (kb_lk << 2);\n"
     << "        float v0 = kb_acc[i][j][0], v1 = kb_acc[i][j][1], v2 = kb_acc[i][j][2], v3 = kb_acc[i][j][3];\n";
  emit_wide_epi_4(false);
  if (use_atomic_sk) {
    os << "        if (eff_sk > 1) {\n"
       << "          if ((kb_flags & 2u) || cn0 + 0 < kb_N) atomicAdd(kb_Cp + (int64_t)rm*kb_scm + (int64_t)(cn0+0)*kb_scn, v0);\n"
       << "          if ((kb_flags & 2u) || cn0 + 1 < kb_N) atomicAdd(kb_Cp + (int64_t)rm*kb_scm + (int64_t)(cn0+1)*kb_scn, v1);\n"
       << "          if ((kb_flags & 2u) || cn0 + 2 < kb_N) atomicAdd(kb_Cp + (int64_t)rm*kb_scm + (int64_t)(cn0+2)*kb_scn, v2);\n"
       << "          if ((kb_flags & 2u) || cn0 + 3 < kb_N) atomicAdd(kb_Cp + (int64_t)rm*kb_scm + (int64_t)(cn0+3)*kb_scn, v3);\n"
       << "        } else\n";
  }
  os << "        if (fast_c4 && ((kb_flags & 2u) || cn0 + 4 <= kb_N)) {\n"
     << "          if (nt_c_store) __builtin_nontemporal_store((f32x4){v0, v1, v2, v3}, reinterpret_cast<f32x4*>(kb_Cp + (int64_t)rm * kb_scm + cn0));\n"
     << "          else *reinterpret_cast<f32x4*>(kb_Cp + (int64_t)rm * kb_scm + cn0) = (f32x4){v0, v1, v2, v3};\n"
     << "        } else if (kb_scn == 1 && ((kb_flags & 2u) || cn0 + 4 <= kb_N)) {\n"
     << "          *reinterpret_cast<kb_ufloat4*>(kb_Cp + (int64_t)rm * kb_scm + cn0) = kb_ufloat4{v0, v1, v2, v3};\n"
     << "        } else {\n"
     << "          if ((kb_flags & 2u) || cn0 + 0 < kb_N) kb_Cp[(int64_t)rm * kb_scm + (int64_t)(cn0 + 0) * kb_scn] = v0;\n"
     << "          if ((kb_flags & 2u) || cn0 + 1 < kb_N) kb_Cp[(int64_t)rm * kb_scm + (int64_t)(cn0 + 1) * kb_scn] = v1;\n"
     << "          if ((kb_flags & 2u) || cn0 + 2 < kb_N) kb_Cp[(int64_t)rm * kb_scm + (int64_t)(cn0 + 2) * kb_scn] = v2;\n"
     << "          if ((kb_flags & 2u) || cn0 + 3 < kb_N) kb_Cp[(int64_t)rm * kb_scm + (int64_t)(cn0 + 3) * kb_scn] = v3;\n"
     << "        }\n      }\n    }\n  }\n}\n";
  return make_result(entry, os.str(), eff_sk > 1 ? "kb_mfma_f32_splitk" : "kb_mfma_f32", params, spec,
                     (int32_t)bx, (int32_t)lds_bytes, 1, (int32_t)bm, (int32_t)bn, (int32_t)bk, (int32_t)eff_sk);
}

TranslateResult emit_kb_gemm_f32(func::FuncOp entry, const std::vector<ParamSlot> &params,
                                 const AmdTargetSpec &spec, const CompileOptions &opts,
                                 int64_t bm_in, int64_t bn_in, int64_t bk_in,
                                 int64_t bx_in, int64_t sk_in, int64_t stages_in, bool trans_a, bool trans_b,
                                 bool batched, const std::string &epi, const std::string &structure,
                                 int64_t diag_off, bool input_struct, const EpiDag &dag, bool split_k_ws) {
  const bool is_cdna3 = (spec.arch == AmdArch::Gfx942);
  if (is_cdna3 && structure == "dense") {
    const bool is_wide_cfg =
        (bm_in == 256 && bn_in == 224 && bk_in == 32) ||
        (bm_in == 128 && bn_in == 224 && bk_in == 32) ||
        (bm_in == 128 && bn_in == 256 && bk_in == 32) ||
        (bm_in == 256 && bn_in == 128 && bk_in == 32) ||
        (bm_in == 128 && bn_in == 128 && bk_in == 32 && bx_in == 256) ||
        (bm_in == 64 && bn_in == 128 && bk_in == 32 && bx_in == 256) ||
        (bm_in == 128 && bn_in == 64 && bk_in == 32 && bx_in == 256) ||
        (bm_in == 128 && bn_in == 256 && bk_in == 16 && stages_in == 1) ||
        (bm_in == 256 && bn_in == 256 && bk_in == 16 && stages_in != 2) ||
        (bm_in == 64 && bn_in == 64 && (bk_in == 64 || bk_in == 32));
    if (is_wide_cfg) {
      return emit_kb_gemm_f32_cdna3_wide(entry, params, spec, opts, bm_in, bn_in, bk_in, bx_in, sk_in,
                                         trans_a, trans_b, batched, epi, structure, diag_off, input_struct, dag, split_k_ws);
    }
  }
  const bool allow_256_tile =
      (is_cdna3 && structure == "dense" && bk_in <= 20 &&
       ((bm_in == 256 && (bn_in == 128 || bn_in == 256)) ||
        (bn_in == 256 && bm_in == 128)));
  const int64_t tile_max = allow_256_tile ? 256 : 128;
  int64_t bm = clamp_i64(((bm_in + 15) / 16) * 16, 16, tile_max), bn = clamp_i64(((bn_in + 15) / 16) * 16, 16, tile_max);
  if (bm != 16 && bm != 32 && bm != 64 && bm != 128 && bm != 256) bm = 64;
  if (bn != 16 && bn != 32 && bn != 64 && bn != 128 && bn != 256) bn = 64;
  const int64_t bk = (bk_in >= 48) ? 64 : ((bk_in >= 24) ? 32 : 16), bk4 = bk >> 2;
  const int64_t sa_ld = (bm >= 32) ? bm : 20, sb_ld = (bn >= 32) ? bn : 20;
  bool sa_swz = (bm >= 32), sb_swz = (bn >= 32);
  const bool use_kmaj = (opt_i64(opts, "gemm.kmaj",
      ((bm == 64 && bn == 32 && bk == 64 && trans_b) ||
       (bm == 128 && bn == 128 && bk == 16 && bx_in == 512 && opt_i64(opts, "gemm.mfma32", 0) == 0) ||
       (is_cdna3 && bm >= 64 && bn >= 64 && bk == 64) ||
       (is_cdna3 && bm == 128 && bn == 128 && bk == 32 && bx_in == 512)) ? 1 : 0) != 0);
  const bool use_nt_store = (opt_i64(opts, "gemm.nt_store", is_cdna3 ? 1 : 0) != 0);
  (void)use_nt_store;
  const bool k_maj_a = use_kmaj && (!trans_a && (bk == 16 || bk == 32 || bk == 64) && sa_swz);
  const bool k_maj_b = use_kmaj && (trans_b && (bk == 16 || bk == 32 || bk == 64) && sb_swz);
  const int64_t a_lds_elems = std::max(bk * sa_ld, bm * bk), b_lds_elems = std::max(bk * sb_ld, bn * bk);
  const int64_t lds_stage = (a_lds_elems + b_lds_elems) * 4;
  const int64_t stages_lds_cap = (stages_in == 2 || allow_256_tile || (is_cdna3 && bm >= 128 && bn >= 128 && bk >= 32 && bx_in == 512)) ? 65536 : 32768;
  int64_t stages = (stages_in == 1) ? 1 : ((2 * lds_stage <= stages_lds_cap) ? 2 : 1);
  int64_t lds_bytes = stages * lds_stage;

  int64_t waves = (bx_in >= 64 && bx_in <= 512) ? clamp_i64(bx_in / 64, 1, 8) : ((bm * bn >= 4096) ? 4 : 2);
  if (waves > 4 && ((bm * bn < 2048) || bm < 32 || bn < 32 || (bm == 32 && bn == 32) || bx_in < 512)) waves = 4;
  if (bm * bn >= 8192 && bx_in < 512) waves = 4;
  if (waves == 3 || (waves > 4 && waves < 8)) waves = (waves == 3) ? 2 : 4;
  int64_t wm = 1, wn = 1;
  if (waves == 8) {
    if (bm >= 128 || bn < 64) { wm = 4; wn = 2; }
    else { wm = 2; wn = 4; }
  } else if (waves == 4) {
    if (bm >= 32 && bn >= 32) { wm = 2; wn = 2; }
    else if (bm >= 64) { wm = 4; wn = 1; } else if (bn >= 64) { wm = 1; wn = 4; }
    else { waves = 2; wm = (bm >= 32) ? 2 : 1; wn = 3 - wm; }
  } else if (waves == 2) {
    if (bm >= 32 && (bm >= bn || bn < 32)) { wm = 2; wn = 1; }
    else if (bn >= 32) { wm = 1; wn = 2; } else { waves = 1; }
  }
  if ((bm / wm) % 16 != 0 || (bn / wn) % 16 != 0) { waves = 1; wm = 1; wn = 1; }
  const int64_t bx = waves * 64, tm = (bm / wm) / 16, tn = (bn / wn) / 16;

  std::string a_p = find_slot(params, true, {"a", "a_ptr"}, 0), b_p = find_slot(params, true, {"b", "b_ptr"}, 1);
  std::string c_p = find_slot(params, true, {"c", "c_ptr", "out", "out_ptr", "y", "y_ptr"}, 2);
  std::string bias_p = find_slot(params, true, {"bias", "bias_ptr"});
  auto ce_g = entry->getAttrOfType<DictionaryAttr>("tenon.constexprs");
  if (!bias_p.empty() && ce_g && !ce_bool(ce_g, {"HAS_BIAS", "has_bias"}, true)) bias_p.clear();
  auto sn = [&](std::initializer_list<const char *> n, const char *fb) {
    std::string r = find_slot(params, false, n);
    return r.empty() ? std::string(fb) : ("(int64_t)" + r);
  };
  std::string bat_n = batched ? find_slot(params, false, {"b", "batch", "b_size"}) : std::string();
  const bool has_arr_epi = has_tenon_epi_arr(entry);
  auto [gemm_reduce_epi, gemm_reduce_scale] = find_tenon_reduce_epi(entry);
  const bool split_safe = (!batched && (epi == "none" || epi == "bias") && !dag.active && !has_arr_epi && gemm_reduce_epi.empty() && structure == "dense");
  const int64_t eff_sk = split_safe ? clamp_i64(sk_in, 1, is_cdna3 ? 304 : 64) : 1;
  const bool use_ws_sk = (eff_sk > 1 && split_k_ws);
  const bool use_atomic_sk = (eff_sk > 1 && !split_k_ws);
  const bool auto_mfma32 =
      is_cdna3 && structure == "dense" && stages == 2 && bk == 16 && !k_maj_a && !k_maj_b &&
      bm >= 64 && bn >= 128 && (bm / wm) % 32 == 0 && (bn / wn) % 32 == 0;
  const bool use_mfma32 = (opt_i64(opts, "gemm.mfma32", auto_mfma32 ? 1 : 0) != 0 && bm >= 64 && bn >= 64 && (bm / wm) % 32 == 0 && (bn / wn) % 32 == 0 && structure == "dense" && !k_maj_a && !k_maj_b);
  const int64_t tm32 = use_mfma32 ? ((bm / wm) / 32) : 1, tn32 = use_mfma32 ? ((bn / wn) / 32) : 1;
  const int64_t total_lds_floats = (a_lds_elems + b_lds_elems) * stages;
  const int64_t c_pass_m =
      (bm == 128 && (bn == 128 || bn == 64) && total_lds_floats < bm * bn &&
       (total_lds_floats >= 64 * bn || (is_cdna3 && stages == 1 && 64 * bn * 4 <= 32768)))
          ? 64
          : bm;
  const int64_t c_passes = (c_pass_m > 0 && (bm % c_pass_m) == 0) ? (bm / c_pass_m) : 1;
  const bool c_swz = (bn == 128 || bn == 64);
  const int64_t c_ld = (!c_swz && (c_pass_m * (bn + 4)) <= total_lds_floats) ? (bn + 4) : bn;
  const int64_t lds_c_floats = c_pass_m * c_ld;
  const bool can_lds_c =
      (!use_atomic_sk && gemm_reduce_epi.empty() && structure == "dense" &&
       (c_passes == 1 || (c_passes == 2 && ((waves == 4 && wm == 2) || (waves == 8 && wm == 4)))) &&
       (lds_c_floats <= total_lds_floats || (is_cdna3 && stages == 1 && lds_c_floats * 4 <= 32768)));
  if (can_lds_c)
    lds_bytes = std::max<int64_t>(lds_bytes, lds_c_floats * 4);
  const int64_t a_v4_it = (bm * bk4 + bx - 1) / bx, b_v4_it = (bn * bk4 + bx - 1) / bx;
  const int64_t a_sc_it = (bm * bk + bx - 1) / bx, b_sc_it = (bk * bn + bx - 1) / bx;
  std::string swz_a = sa_swz ? "kb_lds_swz" : "[](int, int x){ return x; }";
  std::string swz_b = sb_swz ? "kb_lds_swz" : "[](int, int x){ return x; }";

  const bool lb1 = (lds_bytes > 32768);
  const bool lb2 = (!lb1 && (bx == 256 || bx == 512) && !dag.active);
  std::ostringstream os; emit_common_helpers(os, spec);
  os << "extern \"C\" __global__ "
     << (lb1 ? ("__launch_bounds__(" + std::to_string(bx) + ", 1)")
             : (lb2 ? ("__launch_bounds__(" + std::to_string(bx) + ", 2)")
                    : ("__launch_bounds__(" + std::to_string(bx) + ")")))
     << " void " << entry.getName().str() << "(" << decl_params(params) << ") {\n"
     << (use_mfma32 ? "  using f32x16 = float __attribute__((ext_vector_type(16)));\n"
                    : "  using f32x4 = float __attribute__((ext_vector_type(4)));\n")
     << "  constexpr int BM=" << bm << ", BN=" << bn << ", BK=" << bk << ", BK4=" << bk4 << ", STAGES=" << stages << ", SA_LD=" << sa_ld << ", SB_LD=" << sb_ld << ", C_PASS_M=" << c_pass_m << ", C_LD=" << c_ld << ", WN=" << wn << ", TM=" << tm << ", TN=" << tn << ", TM32=" << tm32 << ", TN32=" << tn32 << ";\n"
     << "  const int kb_M = (int)(" << sn({"m", "m_size"}, "1") << "), kb_N = (int)(" << sn({"n", "n_size"}, "1")
     << "), kb_K = (int)(" << sn({"k", "k_size"}, "0") << "), kb_B = " << (bat_n.empty() ? "1" : "(int)" + bat_n) << ";\n"
     << "  if (kb_M <= 0 || kb_N <= 0 || kb_B <= 0) return;\n"
     << "  const int num_m = (kb_M + BM - 1) / BM, num_n = (kb_N + BN - 1) / BN, tpb = num_m * num_n;\n"
     << "  const int grp_m = (num_m >= 16 && num_n >= 16) ? 16 : 8, ng = grp_m * num_n;\n";
  auto emit_pid_swz = [&](const char *pe) {
    os << "    const int gid = (" << pe << ") / ng, fm = gid * grp_m, gs = (num_m - fm < grp_m) ? (num_m - fm) : grp_m;\n"
       << "    pid_m = fm + (((" << pe << ") % ng) % gs); pid_n = ((" << pe << ") % ng) / gs;\n";
  };
  if (batched) {
    os << "  const int kb_bid = (gridDim.z > 1) ? (int)blockIdx.z : ((gridDim.y > 1) ? (int)blockIdx.y : ((int)blockIdx.x / tpb));\n"
       << "  const int pid_raw = (gridDim.z > 1 || gridDim.y > 1) ? (int)blockIdx.x : ((int)blockIdx.x % tpb);\n"
       << "  if (kb_bid >= kb_B || pid_raw >= tpb) return;\n"
       << "  int pid_m, pid_n;\n"
       << "  if (kb_K <= 128 && (int64_t)kb_B * kb_M * kb_N >= 16777216LL && num_n >= 64) { pid_m = pid_raw / num_n; pid_n = ((pid_raw % num_n) + pid_m * 7) % num_n; } else {\n"
       << "    const int pid = " << (spec.xcd_count > 1 ? "tenon_xcd_remap(pid_raw, tpb)" : "pid_raw") << ";\n";
    emit_pid_swz("pid");
    os << "  }\n";
  } else {
    os << "  const int kb_bid = 0; int pid_m, pid_n;\n"
       << "  if (" << (eff_sk > 1 ? "(gridDim.z > 1 && gridDim.y > 1)" : "(gridDim.y > 1)")
       << ") { pid_m = (int)blockIdx.x; pid_n = (int)blockIdx.y; }\n"
       << "  else { const int pid_raw = (int)blockIdx.x; if (pid_raw >= tpb) return;\n"
       << "    if (kb_K <= 128 && (int64_t)kb_M * kb_N >= 16777216LL && num_n >= 64) { pid_m = pid_raw / num_n; pid_n = ((pid_raw % num_n) + pid_m * 7) % num_n; } else {\n"
       << "    const int pid = " << (spec.xcd_count > 1 ? "tenon_xcd_remap(pid_raw, tpb)" : "pid_raw") << ";\n";
    emit_pid_swz("pid");
    os << "    }\n  }\n";
  }
  os << "  if (pid_m >= num_m || pid_n >= num_n) return;\n  const int m0 = pid_m * BM, n0 = pid_n * BN;\n"
     << "  const int64_t kb_sam=" << sn({"sam","stride_am"}, trans_a?"1":"(int64_t)kb_K") << ", kb_sak=" << sn({"sak","stride_ak"}, trans_a?"(int64_t)kb_M":"1")
     << ", kb_sbk=" << sn({"sbk","stride_bk"}, trans_b?"1":"(int64_t)kb_N") << ", kb_sbn=" << sn({"sbn","stride_bn"}, trans_b?"(int64_t)kb_K":"1")
     << ", kb_scm=" << sn({"scm","stride_cm"}, "(int64_t)kb_N") << ", kb_scn=" << sn({"scn","stride_cn"}, "1") << ";\n"
     << "  const int64_t kb_sab=" << sn({"sab","stride_ab"}, "(int64_t)kb_M*kb_K") << ", kb_sbb=" << sn({"sbb","stride_bb"}, "(int64_t)kb_K*kb_N")
     << ", kb_scb=" << sn({"scb","stride_cb"}, "(int64_t)kb_M*kb_N") << ";\n"
     << "  const float* __restrict__ kb_Ap = " << a_p << " + (int64_t)kb_bid * kb_sab;\n"
     << "  const float* __restrict__ kb_Bp = " << b_p << " + (int64_t)kb_bid * kb_sbb;\n"
     << "  float* __restrict__ kb_Cp = " << c_p << " + (int64_t)kb_bid * kb_scb;\n";
  if (eff_sk > 1) {
    os << "  const int eff_sk = (gridDim.z > 1) ? (int)gridDim.z : ((gridDim.y > 1) ? (int)gridDim.y : 1), kid = (gridDim.z > 1) ? (int)blockIdx.z : (int)blockIdx.y;\n"
       << "  int k_beg = 0, k_end = kb_K;\n  if (eff_sk > 1) { const int kps = (((kb_K+eff_sk-1)/eff_sk)+BK-1)/BK*BK; k_beg = kid*kps; k_end = (k_beg+kps<kb_K)?(k_beg+kps):kb_K; }\n"
       << (use_ws_sk ? "  kb_Cp += (int64_t)kid * kb_M * kb_N;\n" : "")
       << (use_ws_sk ? "" : "  if (eff_sk > 1 && kid > 0 && k_beg >= kb_K) return;\n");
  } else os << "  constexpr int eff_sk = 1, kid = 0;\n  int k_beg = 0, k_end = kb_K;\n";
  if (can_lds_c)
    os << "  __shared__ alignas(16) union { struct { float a[STAGES][" << a_lds_elems << "]; float b[STAGES][" << b_lds_elems << "]; } ab; float c[C_PASS_M * C_LD]; } kb_smem;\n"
       << "  auto &kb_ldsA = kb_smem.ab.a; auto &kb_ldsB = kb_smem.ab.b;\n";
  else
    os << "  __shared__ float kb_ldsA[STAGES][" << a_lds_elems << "], kb_ldsB[STAGES][" << b_lds_elems << "];\n";
  if (use_mfma32)
    os << "  f32x16 kb_acc[TM32][TN32];\n  #pragma unroll\n  for (int i=0;i<TM32;++i)\n  #pragma unroll\n  for (int j=0;j<TN32;++j) kb_acc[i][j]=(f32x16){0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};\n";
  else
    os << "  f32x4 kb_acc[TM][TN];\n  #pragma unroll\n  for (int i=0;i<TM;++i)\n  #pragma unroll\n  for (int j=0;j<TN;++j) kb_acc[i][j]=(f32x4){0.0f,0.0f,0.0f,0.0f};\n";
  os << "  bool skip_k = (k_beg >= k_end);\n";
  if (structure == "triangular_upper") {
    os << "  if (((n0 + BN < kb_N ? n0 + BN : kb_N) - 1) < m0 + (" << diag_off << ")) skip_k = true;\n";
    if (input_struct)
      os << "  else { int kb_lo = ((m0 + (" << diag_off << ")) / BK) * BK; if (kb_lo > k_beg) k_beg = kb_lo; if (n0 + BN < k_end) k_end = n0 + BN; if (k_beg >= k_end) skip_k = true; }\n";
  } else if (structure == "triangular_lower") {
    os << "  if (n0 > ((m0 + BM < kb_M ? m0 + BM : kb_M) - 1) + (" << diag_off << ")) skip_k = true;\n";
    if (input_struct)
      os << "  else { int kb_lo = ((n0 - (" << diag_off << ")) / BK) * BK; if (kb_lo > k_beg) k_beg = kb_lo; if (m0 + BM < k_end) k_end = m0 + BM; if (k_beg >= k_end) skip_k = true; }\n";
  }
  os << "  const int kb_tid = (int)threadIdx.x, kb_wid = kb_tid >> 6, kb_lane = kb_tid & 63, kb_wm = kb_wid / WN, kb_wn = kb_wid % WN, kb_lrc = kb_lane & 15, kb_lk = kb_lane >> 4, kb_lrc32 = kb_lane & 31, kb_lk32 = kb_lane >> 5;\n"
     << "  const bool fast_a = " << (!trans_a ? "(kb_sak==1 && (kb_sam&3)==0 && (kb_K&3)==0 && (reinterpret_cast<uintptr_t>(kb_Ap)&15)==0)"
                                             : "(kb_sam==1 && (kb_sak&3)==0 && (kb_M&3)==0 && (reinterpret_cast<uintptr_t>(kb_Ap)&15)==0)") << ";\n"
     << "  const bool fast_b = " << (!trans_b ? "(kb_sbn==1 && (kb_sbk&3)==0 && (kb_N&3)==0 && (reinterpret_cast<uintptr_t>(kb_Bp)&15)==0)"
                                             : "(kb_sbk==1 && (kb_sbn&3)==0 && (kb_K&3)==0 && (reinterpret_cast<uintptr_t>(kb_Bp)&15)==0)") << ";\n";

  auto emit_mat_ld = [&](const char *dst, int64_t dim, int64_t it_cnt, bool kc, const char *base,
                         const char *rem, const char *sr, const char *sk_s, const std::string &kb,
                         int v4_mode, const char *fast_flag) {
    std::string eo = ((dim * bk4) % bx) ? ("e<" + std::to_string(dim * bk4) + " && ") : "";
    std::string eo_u4 = ((dim * bk4) % bx) ? ("e<" + std::to_string(dim * bk4)) : "";
    auto emit_u4_loop = [&](bool aligned_f4) {
      for (int64_t it = 0; it < it_cnt; ++it) {
        std::string dv = std::string(dst) + "_" + std::to_string(it);
        int64_t off = it * bx;
        os << "        { int e = kb_tid + " << off << ", ";
        if (kc) {
          os << "lr = e / BK4, kc4 = (e % BK4) << 2;\n";
          if (aligned_f4) {
            if (eo_u4.empty())
              os << "          " << dv << " = *(const float4*)(" << base << " + (int64_t)lr * " << sr << " + ((" << kb << ") + kc4)); }\n";
            else
              os << "          " << dv << " = (" << eo_u4 << ") ? *(const float4*)(" << base << " + (int64_t)lr * " << sr << " + ((" << kb << ") + kc4)) : make_float4(0,0,0,0); }\n";
          } else {
            os << "          if (" << (eo_u4.empty() ? "1" : eo_u4) << ") { const kb_ufloat4 u = *(const kb_ufloat4*)(" << base << " + (int64_t)lr * " << sr << " + ((" << kb << ") + kc4)); " << dv << " = make_float4(u.x,u.y,u.z,u.w); } else " << dv << " = make_float4(0,0,0,0); }\n";
          }
        } else {
          os << "kl = e / " << (dim >> 2) << ", lr4 = (e % " << (dim >> 2) << ") << 2, gk = (" << kb << ") + kl;\n";
          if (aligned_f4) {
            if (eo_u4.empty())
              os << "          " << dv << " = *(const float4*)(" << base << " + (int64_t)gk * " << sk_s << " + lr4); }\n";
            else
              os << "          " << dv << " = (" << eo_u4 << ") ? *(const float4*)(" << base << " + (int64_t)gk * " << sk_s << " + lr4) : make_float4(0,0,0,0); }\n";
          } else {
            os << "          if (" << (eo_u4.empty() ? "1" : eo_u4) << ") { const kb_ufloat4 u = *(const kb_ufloat4*)(" << base << " + (int64_t)gk * " << sk_s << " + lr4); " << dv << " = make_float4(u.x,u.y,u.z,u.w); } else " << dv << " = make_float4(0,0,0,0); }\n";
          }
        }
      }
    };
    if (v4_mode == 1) {
      os << "      if (__builtin_amdgcn_readfirstlane(static_cast<int>(" << fast_flag << "))) {\n";
      emit_u4_loop(true);
      os << "      } else {\n";
      emit_u4_loop(false);
      os << "      }\n";
    } else {
      os << "      #pragma unroll\n      for (int it=0; it<" << it_cnt << "; ++it) {\n        int e = kb_tid + it * " << bx << ", ";
      if (kc)
        os << "lr = e / BK4, kc4 = (e % BK4) << 2;\n        " << dst << "[it] = (" << eo << "lr < " << rem << " && (" << kb << ") + kc4 < k_end) ? *(const float4*)(" << base << " + (int64_t)lr * " << sr << " + ((" << kb << ") + kc4)) : make_float4(0,0,0,0); }\n";
      else
        os << "kl = e / " << (dim >> 2) << ", lr4 = (e % " << (dim >> 2) << ") << 2, gk = (" << kb << ") + kl;\n        " << dst << "[it] = (" << eo << "lr4 < " << rem << " && gk < k_end) ? *(const float4*)(" << base << " + (int64_t)gk * " << sk_s << " + lr4) : make_float4(0,0,0,0); }\n";
    }
  };
  auto emit_mat_st = [&](const char *src, const char *lds, const char *ld_s, const std::string &swz, int64_t dim, int64_t it_cnt, bool kc, bool kmaj, const std::string &buf) {
    std::string eo = ((dim * bk4) % bx) ? ("if (" + uniform_e_lt(dim * bk4) + ") ") : "";
    for (int64_t it = 0; it < it_cnt; ++it) {
      std::string sv = std::string(src) + "_" + std::to_string(it);
      os << "      { int e = kb_tid + " << (it * bx) << "; " << eo << "{\n";
      if (kc && kmaj)
        os << "        int r = e / BK4, c4 = (e % BK4) << 2; *(float4*)(&" << lds << "[" << buf << "][kb_lds_kmaj(r,c4,BK)])=" << sv << "; } }\n";
      else if (kc)
        os << "        int r = e / BK4, c4 = (e % BK4) << 2;\n        " << lds << "[" << buf << "][(c4+0)*" << ld_s << "+" << swz << "(c4+0,r)]=" << sv << ".x; " << lds << "[" << buf << "][(c4+1)*" << ld_s << "+" << swz << "(c4+1,r)]=" << sv << ".y;\n        " << lds << "[" << buf << "][(c4+2)*" << ld_s << "+" << swz << "(c4+2,r)]=" << sv << ".z; " << lds << "[" << buf << "][(c4+3)*" << ld_s << "+" << swz << "(c4+3,r)]=" << sv << ".w; } }\n";
      else
        os << "        int k = e / " << (dim >> 2) << ", r4 = (e % " << (dim >> 2) << ") << 2; *(float4*)(&" << lds << "[" << buf << "][k*" << ld_s << "+" << swz << "(k,r4)])=" << sv << "; } }\n";
    }
  };
  auto emit_ld_ab = [&](const std::string &kb, int v4_mode) {
    emit_mat_ld("pa4", bm, a_v4_it, !trans_a, "a_base", "m_rem", "kb_sam", "kb_sak", kb, v4_mode, "fast_a");
    emit_mat_ld("pb4", bn, b_v4_it, trans_b, "b_base", "n_rem", "kb_sbn", "kb_sbk", kb, v4_mode, "fast_b");
  };
  auto emit_st_lds = [&](const std::string &buf) {
    emit_mat_st("pa4", "kb_ldsA", "SA_LD", swz_a, bm, a_v4_it, !trans_a, k_maj_a, buf);
    emit_mat_st("pb4", "kb_ldsB", "SB_LD", swz_b, bn, b_v4_it, trans_b, k_maj_b, buf);
  };
  auto emit_sc_load = [&](const std::string &kb, const std::string &lds_buf, bool to_regs) {
    std::string aeo = ((bm * bk) % bx) ? (uniform_e_lt(bm * bk) + " && ") : "";
    std::string beo = ((bk * bn) % bx) ? (uniform_e_lt(bk * bn) + " && ") : "";
    std::string a_dst = to_regs ? "pas[it]" : ("kb_ldsA[" + lds_buf + "][" + (k_maj_a ? "kb_lds_kmaj(lm,lk,BK)" : ("lk*SA_LD+" + swz_a + "(lk,lm)")) + "]");
    std::string a_grd = (!to_regs && ((bm * bk) % bx)) ? ("if (" + uniform_e_lt(bm * bk) + ") ") : "";
    os << "      #pragma unroll\n      for (int it=0; it<" << a_sc_it << "; ++it) { int e=kb_tid+it*" << bx << ", lm=e/BK, lk=e%BK, gm=m0+lm, gk=(" << kb << ")+lk;\n"
       << "        " << a_grd << a_dst << "=(" << aeo << "(full_m || gm<kb_M) && (aligned_k || gk<k_end))?kb_Ap[(int64_t)gm*kb_sam+(int64_t)gk*kb_sak]:0.0f; }\n";
    std::string b_dst = to_regs ? "pbs[it]" : ("kb_ldsB[" + lds_buf + "][" + (k_maj_b ? "kb_lds_kmaj(ln,lk,BK)" : ("lk*SB_LD+" + swz_b + "(lk,ln)")) + "]");
    std::string b_grd = (!to_regs && ((bk * bn) % bx)) ? ("if (" + uniform_e_lt(bk * bn) + ") ") : "";
    if (k_maj_b)
      os << "      #pragma unroll\n      for (int it=0; it<" << b_sc_it << "; ++it) { int e=kb_tid+it*" << bx << ", ln=e/BK, lk=e%BK, gn=n0+ln, gk=(" << kb << ")+lk;\n"
         << "        " << b_grd << b_dst << "=(" << beo << "(full_n || gn<kb_N) && (aligned_k || gk<k_end))?kb_Bp[(int64_t)gk*kb_sbk+(int64_t)gn*kb_sbn]:0.0f; }\n";
    else
      os << "      #pragma unroll\n      for (int it=0; it<" << b_sc_it << "; ++it) { int e=kb_tid+it*" << bx << ", lk=e/BN, ln=e%BN, gk=(" << kb << ")+lk, gn=n0+ln;\n"
         << "        " << b_grd << b_dst << "=(" << beo << "(full_n || gn<kb_N) && (aligned_k || gk<k_end))?kb_Bp[(int64_t)gk*kb_sbk+(int64_t)gn*kb_sbn]:0.0f; }\n";
  };
  auto emit_sc_st = [&](const std::string &buf) {
    os << "      #pragma unroll\n      for (int it=0; it<" << a_sc_it << "; ++it) { int e=kb_tid+it*" << bx << ", lm=e/BK, lk=e%BK; "
       << (((bm*bk)%bx)?("if ("+uniform_e_lt(bm*bk)+") "):"") << "kb_ldsA[" << buf << "][" << (k_maj_a ? "kb_lds_kmaj(lm,lk,BK)" : ("lk*SA_LD+" + swz_a + "(lk,lm)")) << "]=pas[it]; }\n"
       << "      #pragma unroll\n      for (int it=0; it<" << b_sc_it << "; ++it) { int e=kb_tid+it*" << bx << (k_maj_b ? ", ln=e/BK, lk=e%BK; " : ", lk=e/BN, ln=e%BN; ")
       << (((bk*bn)%bx)?("if ("+uniform_e_lt(bk*bn)+") "):"") << "kb_ldsB[" << buf << "][" << (k_maj_b ? "kb_lds_kmaj(ln,lk,BK)" : ("lk*SB_LD+" + swz_b + "(lk,ln)")) << "]=pbs[it]; }\n";
  };
  auto emit_mfma_step = [&](const std::string &buf_e, bool with_sched = false) {
    if (use_mfma32) emit_mfma_k2_32x32_compute(os, buf_e, swz_a, swz_b, bk / 2, "SA_LD", "SB_LD", false, tm32 * tn32, with_sched && is_cdna3);
    else emit_mfma_k4_compute(os, buf_e, swz_a, swz_b, bk4, k_maj_a, k_maj_b, tm * tn, with_sched && is_cdna3, is_cdna3 && (tm * tn <= 8));
  };
  auto emit_pipe_loop = [&](bool use_v4, int v4_mode = 0) {
    auto ld = [&](const std::string &kb) { if (use_v4) emit_ld_ab(kb, v4_mode); else emit_sc_load(kb, "0", true); };
    auto st = [&](const std::string &buf) { if (use_v4) emit_st_lds(buf); else emit_sc_st(buf); };
    std::string k_lim = (v4_mode > 0) ? "k_end_blk" : "k_end";
    if (stages == 2) os << "      int buf = 0;\n";
    ld("k_beg"); st("0");
    os << "      __syncthreads();\n      for (int kt=k_beg; kt+BK<" << k_lim << "; kt+=BK) {\n";
    ld("kt+BK");
    if (!is_cdna3) os << "        __builtin_amdgcn_sched_barrier(0);\n";
    emit_mfma_step(stages == 2 ? "buf" : "0", true);
    if (!is_cdna3) os << "        __builtin_amdgcn_sched_barrier(0);\n";
    if (stages == 1) os << "        __syncthreads();\n";
    st(stages == 2 ? "buf^1" : "0");
    os << (stages == 2 ? "        __syncthreads(); buf^=1; }\n" : "        __syncthreads(); }\n");
    emit_mfma_step(stages == 2 ? "buf" : "0", false);
  };

  const std::string contig_ab = std::string(!trans_a ? "kb_sak==1" : "kb_sam==1") + " && " + (!trans_b ? "kb_sbn==1" : "kb_sbk==1");
  os << "  const bool full_m = (m0 + BM <= kb_M), full_n = (n0 + BN <= kb_N), aligned_k = (((k_end - k_beg) % BK) == 0);\n"
     << "  const bool contig_ab = (" << contig_ab << ");\n"
     << "  const float* __restrict__ a_base = kb_Ap + " << (!trans_a ? "(int64_t)m0 * kb_sam" : "(int64_t)m0") << ";\n"
     << "  const float* __restrict__ b_base = kb_Bp + " << (trans_b ? "(int64_t)n0 * kb_sbn" : "(int64_t)n0") << ";\n"
     << "  const int m_rem = kb_M - m0, n_rem = kb_N - n0;\n"
     << "  if (!skip_k) {\n    if (__builtin_amdgcn_readfirstlane(static_cast<int>(full_m && full_n && contig_ab && k_beg + BK <= k_end))) {\n"
     << "      const int k_end_blk = k_beg + (((k_end - k_beg) / BK) * BK);\n"
     << "      float4 ";
  for (int64_t it = 0; it < a_v4_it; ++it) os << (it > 0 ? ", " : "") << "pa4_" << it;
  for (int64_t it = 0; it < b_v4_it; ++it) os << ", pb4_" << it;
  os << ";\n";
  // Hoisted pointer / raw_buffer_load_x4 fast path: keep only 1 VGPR base offset per operand + uniform SGPR K-step.
  const bool a_const_it_step = ((!trans_a) ? (bx % bk4 == 0) : (bx % (bm >> 2) == 0)) && ((bm * bk4) % bx == 0);
  const bool b_const_it_step = ((trans_b) ? (bx % bk4 == 0) : (bx % (bn >> 2) == 0)) && ((bn * bk4) % bx == 0);
  if (is_cdna3 && a_v4_it <= 4 && b_v4_it <= 4 && a_const_it_step && b_const_it_step) {
    auto emit_voff_init = [&](const char *vv, const char *step_v, int64_t dim, bool kc, const char *sr, const char *sk_s) {
      if (kc) {
        os << "        const int32_t " << vv << " = (int32_t)(((int64_t)(kb_tid / BK4) * " << sr << " + ((kb_tid % BK4) << 2)) * 4);\n"
           << "        const int32_t " << step_v << " = (int32_t)((int64_t)(" << (bx / bk4) << ") * " << sr << " * 4);\n";
      } else {
        int64_t d4 = dim >> 2;
        os << "        const int32_t " << vv << " = (int32_t)(((int64_t)(kb_tid / " << d4 << ") * " << sk_s << " + ((kb_tid % " << d4 << ") << 2)) * 4);\n"
           << "        const int32_t " << step_v << " = (int32_t)((int64_t)(" << (bx / d4) << ") * " << sk_s << " * 4);\n";
      }
    };
    auto emit_rbuf_ld = [&](const char *dst, const char *rsrc, const char *vv, const char *vstep, const char *soff, int64_t it_cnt) {
      for (int64_t it = 0; it < it_cnt; ++it) {
        os << "          { i32x4 _r = tenon_raw_buf_load(" << rsrc << ", " << vv << (it > 0 ? (" + " + std::to_string(it) + " * " + vstep) : "") << ", " << soff << ", 0);\n"
           << "            " << dst << "_" << it << " = make_float4(__int_as_float(_r[0]), __int_as_float(_r[1]), __int_as_float(_r[2]), __int_as_float(_r[3])); }\n";
      }
    };
    std::string a_span_ok = !trans_a ? "(((int64_t)BM * kb_sam + k_end_blk) * 4LL < 0x70000000LL)"
                                     : "(((int64_t)k_end_blk * kb_sak + BM) * 4LL < 0x70000000LL)";
    std::string b_span_ok = trans_b ? "(((int64_t)BN * kb_sbn + k_end_blk) * 4LL < 0x70000000LL)"
                                    : "(((int64_t)k_end_blk * kb_sbk + BN) * 4LL < 0x70000000LL)";
    os << "      if (__builtin_amdgcn_readfirstlane(static_cast<int>(((reinterpret_cast<uintptr_t>(a_base) & 3) == 0) && ((reinterpret_cast<uintptr_t>(b_base) & 3) == 0) && " << a_span_ok << " && " << b_span_ok << "))) {\n"
       << "        const u32x4 rsrc_a = tenon_make_rsrc(a_base, 0x7FFFFFFEU);\n"
       << "        const u32x4 rsrc_b = tenon_make_rsrc(b_base, 0x7FFFFFFEU);\n"
       << "        const int32_t ak_bstep = (int32_t)(" << (!trans_a ? "int64_t(BK) * 4" : "(int64_t)BK * kb_sak * 4") << ");\n"
       << "        const int32_t bk_bstep = (int32_t)(" << (trans_b ? "int64_t(BK) * 4" : "(int64_t)BK * kb_sbk * 4") << ");\n";
    emit_voff_init("va_off", "dva_it", bm, !trans_a, "kb_sam", "kb_sak");
    emit_voff_init("vb_off", "dvb_it", bn, trans_b, "kb_sbn", "kb_sbk");
    os << "        const int n_kt = (k_end_blk - k_beg) / BK;\n";
    if (eff_sk == 1 && structure == "dense")
      os << "        const int k_stag = __builtin_amdgcn_readfirstlane((n_kt >= 4) ? (((pid_m * 3 + pid_n * 5) & 7) % n_kt) : 0);\n";
    else
      os << "        constexpr int k_stag = 0;\n";
    os << "        int k_idx = k_stag;\n"
       << "        int32_t kt_b_a = __builtin_amdgcn_readfirstlane((int32_t)((int64_t)(k_beg / BK + k_idx) * ak_bstep));\n"
       << "        int32_t kt_b_b = __builtin_amdgcn_readfirstlane((int32_t)((int64_t)(k_beg / BK + k_idx) * bk_bstep));\n";
    if (stages == 2) os << "        int buf = 0;\n";
    emit_rbuf_ld("pa4", "rsrc_a", "va_off", "dva_it", "kt_b_a", a_v4_it);
    emit_rbuf_ld("pb4", "rsrc_b", "vb_off", "dvb_it", "kt_b_b", b_v4_it);
    emit_st_lds("0");
    os << "        __syncthreads();\n"
       << "        for (int ki = 0; ki + 1 < n_kt; ++ki) {\n"
       << "          k_idx = (k_idx + 1 == n_kt) ? 0 : (k_idx + 1);\n"
       << "          kt_b_a = __builtin_amdgcn_readfirstlane((int32_t)((int64_t)(k_beg / BK + k_idx) * ak_bstep));\n"
       << "          kt_b_b = __builtin_amdgcn_readfirstlane((int32_t)((int64_t)(k_beg / BK + k_idx) * bk_bstep));\n";
    emit_rbuf_ld("pa4", "rsrc_a", "va_off", "dva_it", "kt_b_a", a_v4_it);
    emit_rbuf_ld("pb4", "rsrc_b", "vb_off", "dvb_it", "kt_b_b", b_v4_it);
    emit_mfma_step(stages == 2 ? "buf" : "0", true);
    if (stages == 1) os << "          __syncthreads();\n";
    emit_st_lds(stages == 2 ? "buf^1" : "0");
    os << (stages == 2 ? "          __syncthreads(); buf^=1;\n        }\n" : "          __syncthreads();\n        }\n");
    emit_mfma_step(stages == 2 ? "buf" : "0", false);
    os << "      } else {\n";
    emit_pipe_loop(true, 1);
    os << "      }\n";
  } else if (stages == 2 && a_v4_it <= 2 && b_v4_it <= 2 && a_const_it_step && b_const_it_step) {
    auto emit_base_init = [&](const char *pv, const char *step_v, const char *base, int64_t dim, bool kc, const char *sr, const char *sk_s) {
      if (kc) {
        os << "        const float* __restrict__ " << pv << " = " << base << " + (int64_t)(kb_tid / BK4) * " << sr << " + (k_beg + ((kb_tid % BK4) << 2));\n"
           << "        const int64_t " << step_v << " = (int64_t)(" << (bx / bk4) << ") * " << sr << ";\n";
      } else {
        int64_t d4 = dim >> 2;
        os << "        const float* __restrict__ " << pv << " = " << base << " + (int64_t)(k_beg + (kb_tid / " << d4 << ")) * " << sk_s << " + ((kb_tid % " << d4 << ") << 2);\n"
           << "        const int64_t " << step_v << " = (int64_t)(" << (bx / d4) << ") * " << sk_s << ";\n";
      }
    };
    auto emit_ld_single = [&](const char *dst, const char *pv, const char *it_step, const char *k_step, int64_t it_cnt) {
      for (int64_t it = 0; it < it_cnt; ++it) {
        os << "          " << dst << "_" << it << " = *(const float4*)(" << pv << (it > 0 ? (" + " + std::to_string(it) + " * " + it_step) : "") << ");\n";
      }
      os << "          " << pv << " += " << k_step << ";\n";
    };
    os << "      if (__builtin_amdgcn_readfirstlane(static_cast<int>(fast_a && fast_b))) {\n"
       << "        const int64_t ap_step = " << (!trans_a ? "int64_t(BK)" : "(int64_t)BK * kb_sak") << ";\n"
       << "        const int64_t bp_step = " << (trans_b ? "int64_t(BK)" : "(int64_t)BK * kb_sbk") << ";\n";
    emit_base_init("ap_cur", "da_it", "a_base", bm, !trans_a, "kb_sam", "kb_sak");
    emit_base_init("bp_cur", "db_it", "b_base", bn, trans_b, "kb_sbn", "kb_sbk");
    if (stages == 2) os << "        int buf = 0;\n";
    emit_ld_single("pa4", "ap_cur", "da_it", "ap_step", a_v4_it);
    emit_ld_single("pb4", "bp_cur", "db_it", "bp_step", b_v4_it);
    emit_st_lds("0");
    os << "        __syncthreads();\n        for (int kt=k_beg; kt+BK<k_end_blk; kt+=BK) {\n";
    emit_ld_single("pa4", "ap_cur", "da_it", "ap_step", a_v4_it);
    emit_ld_single("pb4", "bp_cur", "db_it", "bp_step", b_v4_it);
    os << "          __builtin_amdgcn_sched_barrier(0);\n";
    emit_mfma_step(stages == 2 ? "buf" : "0");
    if (stages == 1) os << "          __builtin_amdgcn_sched_barrier(0);\n          __syncthreads();\n";
    emit_st_lds(stages == 2 ? "buf^1" : "0");
    os << (stages == 2 ? "          __syncthreads(); buf^=1; }\n" : "          __syncthreads(); }\n");
    emit_mfma_step(stages == 2 ? "buf" : "0");
    os << "      } else {\n";
    emit_pipe_loop(true, 1);
    os << "      }\n";
  } else {
    emit_pipe_loop(true, 1);
  }
  os << "      if (__builtin_amdgcn_readfirstlane(static_cast<int>(k_end_blk < k_end))) {\n"
     << "        __syncthreads();\n";
  emit_sc_load("k_end_blk", "0", false);
  os << "        __syncthreads();\n";
  emit_mfma_step("0");
  os << "        __syncthreads();\n      }\n"
     << "    } else {\n      #pragma unroll 1\n      for (int kt=k_beg; kt<k_end; kt+=BK) {\n";
  emit_sc_load("kt", "0", false);
  os << "        __syncthreads();\n";
  emit_mfma_step("0");
  os << "        __syncthreads();\n      }\n    }\n  }\n";

  const bool need_row = (structure == "triangular_upper" || structure == "triangular_lower" || dag.active || has_arr_epi);
  if (use_mfma32) {
    if (need_row || !bias_p.empty() || epi != "none") {
      if (!bias_p.empty() && !dag.active && !has_arr_epi)
        os << "  float _bv[TN32];\n  #pragma unroll\n  for (int j=0; j<TN32; ++j) { const int c_col=n0+(kb_wn*TN32+j)*32+kb_lrc32;\n"
           << "    _bv[j]=(" << (eff_sk > 1 ? "(kid==0 && " + bias_p + ")" : bias_p) << " && c_col<kb_N)?" << bias_p << "[c_col]:0.0f; }\n";
      os << "  #pragma unroll\n  for (int i=0;i<TM32;++i)\n  #pragma unroll\n  for (int j=0;j<TN32;++j) {\n"
         << "    const int c_col=n0+(kb_wn*TN32+j)*32+kb_lrc32" << (need_row ? ", r_tile=m0+(kb_wm*TM32+i)*32+kb_lk32*4" : "") << ";\n"
         << "    #pragma unroll\n    for (int g=0;g<4;++g) {\n"
         << (need_row ? "      const int c_row4=r_tile+g*8;\n" : "")
         << "      float v0=kb_acc[i][j][g*4+0], v1=kb_acc[i][j][g*4+1], v2=kb_acc[i][j][g*4+2], v3=kb_acc[i][j][g*4+3];\n";
      if (dag.active) {
        os << "      if (c_col<kb_N) {\n";
        for (int r = 0; r < 4; ++r) { os << "        if (c_row4+" << r << "<kb_M) {\n"; emit_epi_dag(os, dag, "v" + std::to_string(r), "c_row4+" + std::to_string(r), "c_col", "kb_N", "(int64_t)kb_bid*kb_scb"); os << "        }\n"; }
        os << "      }\n";
      } else if (has_arr_epi) {
        os << "      if (c_col<kb_N) {\n";
        for (int r = 0; r < 4; ++r) {
          std::string r_i = "(int64_t)kb_bid*kb_scb+(int64_t)(c_row4+" + std::to_string(r) + ")*kb_scm+(int64_t)c_col*kb_scn";
          os << "        if (c_row4+" << r << "<kb_M) { float _rs0 = 0.0f, _rs1 = 0.0f;\n";
          emit_tenon_epi_dag(os, entry, params, "v" + std::to_string(r), "c_col", r_i);
          os << "        }\n";
        }
        os << "      }\n";
      } else if (!bias_p.empty() || epi != "none") {
        os << "      if (c_col<kb_N) {\n";
        for (int r = 0; r < 4; ++r) emit_f32_epi_chain(os, epi, "v" + std::to_string(r), bias_p.empty() ? "" : "_bv[j]");
        os << "      }\n";
      }
      os << "      kb_acc[i][j][g*4+0]=v0; kb_acc[i][j][g*4+1]=v1; kb_acc[i][j][g*4+2]=v2; kb_acc[i][j][g*4+3]=v3;\n"
         << "    } }\n";
    }
    if (!gemm_reduce_epi.empty()) {
      const bool is_mp = (gemm_reduce_epi == "maxpool2_row_sum_scale");
      os << "  #pragma unroll\n  for (int i=0;i<TM32;++i) {\n"
         << "    const int r_tile=m0+(kb_wm*TM32+i)*32+kb_lk32*4;\n"
         << "    #pragma unroll\n    for (int g=0;g<4;++g)\n    #pragma unroll\n    for (int r=0;r<4;++r) {\n"
         << "      const int c_row=r_tile+g*8+r; float rsum=0.0f;\n"
         << "      #pragma unroll\n      for (int j=0;j<TN32;++j) {\n"
         << "        const int c_col=n0+(kb_wn*TN32+j)*32+kb_lrc32; float val=(c_col<kb_N)?kb_acc[i][j][g*4+r]:" << (is_mp ? "-INFINITY" : "0.0f") << ";\n";
      if (is_mp)
        os << "        float pair_v=fmaxf(val, __shfl_xor(val, 1, 64)); if ((kb_lane & 1)==0 && c_col+1<kb_N) rsum += pair_v;\n";
      else
        os << "        rsum += val;\n";
      os << "      }\n      for (int off=" << (is_mp ? 2 : 1) << "; off<=16; off<<=1) rsum += __shfl_xor(rsum, off, 64);\n"
         << "      if (kb_lrc32==0 && c_row<kb_M) atomicAdd(kb_Cp+c_row, " << (is_mp ? ("rsum * " + hip_float_lit(gemm_reduce_scale)) : "rsum") << ");\n"
         << "    }\n  }\n}\n";
      return make_result(entry, os.str(), "kb_mfma_f32", params, spec, (int32_t)bx, (int32_t)lds_bytes, (int32_t)stages, (int32_t)bm, (int32_t)bn, (int32_t)bk, 1);
    }
    os << "  const bool fast_c = (" << (use_atomic_sk ? "eff_sk==1 && " : "")
       << "kb_scn==1 && (kb_scm&3)==0 && (kb_N&3)==0 && (reinterpret_cast<uintptr_t>(kb_Cp)&15)==0);\n";
    if (can_lds_c) {
      os << "  if (__builtin_amdgcn_readfirstlane(static_cast<int>(fast_c && kb_K <= 128 && (int64_t)kb_B * kb_M * kb_N >= 16777216LL))) {\n"
         << "    __syncthreads();\n";
      if (c_passes == 2) {
        std::string pass_cond = (waves == 8) ? "((kb_wm >> 1) == pass)" : "(kb_wm == pass)";
        std::string r_tile_e = (waves == 8) ? "((kb_wm & 1) * TM32 + i) * 32" : "i * 32";
        os << "    for (int pass = 0; pass < 2; ++pass) {\n"
           << "      if (__builtin_amdgcn_readfirstlane(static_cast<int>(" << pass_cond << "))) {\n"
           << "        #pragma unroll\n        for (int i=0;i<TM32;++i)\n        #pragma unroll\n        for (int j=0;j<TN32;++j) {\n"
           << "          const int r_tile=" << r_tile_e << ", c_col=(kb_wn*TN32+j)*32+kb_lrc32;\n"
           << "          #pragma unroll\n          for (int g=0;g<4;++g) { const int c_row4=r_tile+g*8+kb_lk32*4;\n"
           << "            kb_smem.c[(c_row4+0)*C_LD+kb_c_swz(c_row4+0,c_col,C_LD)]=kb_acc[i][j][g*4+0]; kb_smem.c[(c_row4+1)*C_LD+kb_c_swz(c_row4+1,c_col,C_LD)]=kb_acc[i][j][g*4+1];\n"
           << "            kb_smem.c[(c_row4+2)*C_LD+kb_c_swz(c_row4+2,c_col,C_LD)]=kb_acc[i][j][g*4+2]; kb_smem.c[(c_row4+3)*C_LD+kb_c_swz(c_row4+3,c_col,C_LD)]=kb_acc[i][j][g*4+3]; } }\n"
           << "      }\n      __syncthreads();\n"
           << "      constexpr int nb4 = BN >> 2, ntot4 = (C_PASS_M * BN) >> 2;\n"
           << "      for (int e=kb_tid; e<ntot4; e+=" << bx << ") { int r=e/nb4, c4=(e%nb4)<<2, gm=m0+pass*C_PASS_M+r, gn=n0+c4;\n"
           << "        if (gm<kb_M && gn<kb_N) "
           << (use_nt_store ? "__builtin_nontemporal_store(*(const float __attribute__((ext_vector_type(4)))*)(&kb_smem.c[r*C_LD+kb_c_swz(r,c4,C_LD)]), (float __attribute__((ext_vector_type(4)))*)(kb_Cp+(int64_t)gm*kb_scm+gn)); }\n"
                            : "*(float4*)(kb_Cp+(int64_t)gm*kb_scm+gn)=*(const float4*)(&kb_smem.c[r*C_LD+kb_c_swz(r,c4,C_LD)]); }\n")
           << "      if (pass == 0) __syncthreads();\n    }\n    return;\n  }\n  if (__builtin_amdgcn_readfirstlane(static_cast<int>(fast_c))) {\n";
      } else {
        os << "    #pragma unroll\n    for (int i=0;i<TM32;++i)\n    #pragma unroll\n    for (int j=0;j<TN32;++j) {\n"
           << "      const int r_tile=(kb_wm*TM32+i)*32, c_col=(kb_wn*TN32+j)*32+kb_lrc32;\n"
           << "      #pragma unroll\n      for (int g=0;g<4;++g) { const int c_row4=r_tile+g*8+kb_lk32*4;\n"
           << "        kb_smem.c[(c_row4+0)*C_LD+kb_c_swz(c_row4+0,c_col,C_LD)]=kb_acc[i][j][g*4+0]; kb_smem.c[(c_row4+1)*C_LD+kb_c_swz(c_row4+1,c_col,C_LD)]=kb_acc[i][j][g*4+1];\n"
           << "        kb_smem.c[(c_row4+2)*C_LD+kb_c_swz(c_row4+2,c_col,C_LD)]=kb_acc[i][j][g*4+2]; kb_smem.c[(c_row4+3)*C_LD+kb_c_swz(c_row4+3,c_col,C_LD)]=kb_acc[i][j][g*4+3]; } }\n"
           << "    __syncthreads();\n    constexpr int nb4 = BN >> 2, ntot4 = (BM * BN) >> 2;\n"
           << "    for (int e=kb_tid; e<ntot4; e+=" << bx << ") { int r=e/nb4, c4=(e%nb4)<<2;\n"
           << "      if (m0+r<kb_M && n0+c4<kb_N) "
           << (use_nt_store ? "__builtin_nontemporal_store(*(const float __attribute__((ext_vector_type(4)))*)(&kb_smem.c[r*C_LD+kb_c_swz(r,c4,C_LD)]), (float __attribute__((ext_vector_type(4)))*)(kb_Cp+(int64_t)(m0+r)*kb_scm+(n0+c4))); }\n"
                            : "*(float4*)(kb_Cp+(int64_t)(m0+r)*kb_scm+(n0+c4))=*(const float4*)(&kb_smem.c[r*C_LD+kb_c_swz(r,c4,C_LD)]); }\n")
           << "    return;\n  }\n  if (__builtin_amdgcn_readfirstlane(static_cast<int>(fast_c))) {\n";
      }
    } else {
      os << "  if (__builtin_amdgcn_readfirstlane(static_cast<int>(fast_c))) {\n";
    }
    os << "    #pragma unroll\n    for (int i=0;i<TM32;++i)\n    #pragma unroll\n    for (int j=0;j<TN32;++j) {\n"
       << "      const int r_tile=m0+(kb_wm*TM32+i)*32, w_col4=n0+(kb_wn*TN32+j)*32+(kb_lrc32&~3);\n"
       << "      #pragma unroll\n      for (int g=0;g<4;++g) { float v0=kb_acc[i][j][g*4+0], v1=kb_acc[i][j][g*4+1], v2=kb_acc[i][j][g*4+2], v3=kb_acc[i][j][g*4+3];\n"
       << "        kb_shfl_transpose_4x4(v0,v1,v2,v3,kb_lane); const int w_row=r_tile+g*8+kb_lk32*4+(kb_lane&3);\n"
       << "        if (w_row<kb_M && w_col4<kb_N) *(float4*)(kb_Cp+(int64_t)w_row*kb_scm+w_col4)=make_float4(v0,v1,v2,v3); } }\n"
       << "    return;\n  }\n"
       << "  if (__builtin_amdgcn_readfirstlane(static_cast<int>(kb_scn == 1 && full_m && full_n && " << (use_atomic_sk ? "eff_sk == 1" : "1") << "))) {\n"
       << "    #pragma unroll\n    for (int i=0;i<TM32;++i)\n    #pragma unroll\n    for (int j=0;j<TN32;++j) {\n"
       << "      const int r_tile=m0+(kb_wm*TM32+i)*32, w_col4=n0+(kb_wn*TN32+j)*32+(kb_lrc32&~3);\n"
       << "      #pragma unroll\n      for (int g=0;g<4;++g) { float v0=kb_acc[i][j][g*4+0], v1=kb_acc[i][j][g*4+1], v2=kb_acc[i][j][g*4+2], v3=kb_acc[i][j][g*4+3];\n"
       << "        kb_shfl_transpose_4x4(v0,v1,v2,v3,kb_lane); const int w_row=r_tile+g*8+kb_lk32*4+(kb_lane&3);\n"
       << "        *(kb_ufloat4*)(kb_Cp+(int64_t)w_row*kb_scm+w_col4)=kb_ufloat4{v0,v1,v2,v3}; } }\n"
       << "    return;\n  }\n"
       << "  #pragma unroll\n  for (int i=0;i<TM32;++i)\n  #pragma unroll\n  for (int j=0;j<TN32;++j) {\n"
       << "    const int r_tile=m0+(kb_wm*TM32+i)*32, c_col=n0+(kb_wn*TN32+j)*32+kb_lrc32;\n"
       << "    if (full_n || c_col<kb_N) {\n      #pragma unroll\n      for (int g=0;g<4;++g) { const int c_row4=r_tile+g*8+kb_lk32*4;\n"
       << "        float _vs[4]={kb_acc[i][j][g*4+0],kb_acc[i][j][g*4+1],kb_acc[i][j][g*4+2],kb_acc[i][j][g*4+3]};\n"
       << "        #pragma unroll\n        for (int r=0;r<4;++r) if (full_m || c_row4+r<kb_M) "
       << (use_atomic_sk ? "{ if (eff_sk==1) kb_Cp[(int64_t)(c_row4+r)*kb_scm+(int64_t)c_col*kb_scn]=_vs[r]; else atomicAdd(kb_Cp+(int64_t)(c_row4+r)*kb_scm+(int64_t)c_col*kb_scn,_vs[r]); }\n"
                         : "kb_Cp[(int64_t)(c_row4+r)*kb_scm+(int64_t)c_col*kb_scn]=_vs[r];\n") << "    } } }\n}\n";
    return make_result(entry, os.str(), eff_sk > 1 ? "kb_mfma_f32_splitk" : "kb_mfma_f32", params, spec,
                       (int32_t)bx, (int32_t)lds_bytes, (int32_t)stages, (int32_t)bm, (int32_t)bn, (int32_t)bk, (int32_t)eff_sk);
  }
  if (need_row || !bias_p.empty() || epi != "none") {
    if (!bias_p.empty() && !dag.active && !has_arr_epi)
      os << "  float _bv[TN];\n  #pragma unroll\n  for (int j=0; j<TN; ++j) { const int c_col=n0+(kb_wn*TN+j)*16+kb_lrc;\n"
         << "    _bv[j]=(" << (eff_sk > 1 ? "(kid==0 && " + bias_p + ")" : bias_p) << " && c_col<kb_N)?" << bias_p << "[c_col]:0.0f; }\n";
    os << "  #pragma unroll\n  for (int i=0;i<TM;++i)\n  #pragma unroll\n  for (int j=0;j<TN;++j) {\n"
       << "    const int c_col=n0+(kb_wn*TN+j)*16+kb_lrc" << (need_row ? ", c_row4=m0+(kb_wm*TM+i)*16+kb_lk*4" : "") << ";\n"
       << "    float v0=kb_acc[i][j][0], v1=kb_acc[i][j][1], v2=kb_acc[i][j][2], v3=kb_acc[i][j][3];\n";
    if (structure == "triangular_upper" || structure == "triangular_lower") {
      const char *cmp = (structure == "triangular_upper") ? "<" : ">";
      for (int r = 0; r < 4; ++r) os << "    if (c_col " << cmp << " (c_row4+" << r << ")+(" << diag_off << ")) v" << r << "=0.0f;\n";
    }
    if (dag.active) {
      os << "    if (c_col<kb_N) {\n";
      for (int r = 0; r < 4; ++r) { os << "      if (c_row4+" << r << "<kb_M) {\n"; emit_epi_dag(os, dag, "v" + std::to_string(r), "c_row4+" + std::to_string(r), "c_col", "kb_N", "(int64_t)kb_bid*kb_scb"); os << "      }\n"; }
      os << "    }\n";
    } else if (has_arr_epi) {
      os << "    if (c_col<kb_N) {\n";
      for (int r = 0; r < 4; ++r) {
        std::string r_i = "(int64_t)kb_bid*kb_scb+(int64_t)(c_row4+" + std::to_string(r) + ")*kb_scm+(int64_t)c_col*kb_scn";
        os << "      if (c_row4+" << r << "<kb_M) { float _rs0 = 0.0f, _rs1 = 0.0f;\n";
        emit_tenon_epi_dag(os, entry, params, "v" + std::to_string(r), "c_col", r_i);
        os << "      }\n";
      }
      os << "    }\n";
    } else if (!bias_p.empty() || epi != "none") {
      os << "    if (c_col<kb_N) {\n";
      for (int r = 0; r < 4; ++r) emit_f32_epi_chain(os, epi, "v" + std::to_string(r), bias_p.empty() ? "" : "_bv[j]");
      os << "    }\n";
    }
    os << "    kb_acc[i][j]=(f32x4){v0,v1,v2,v3}; }\n";
  }
  if (!gemm_reduce_epi.empty()) {
    const bool is_mp = (gemm_reduce_epi == "maxpool2_row_sum_scale");
    os << "  #pragma unroll\n  for (int i=0;i<TM;++i) {\n"
       << "    const int r_tile=m0+(kb_wm*TM+i)*16+kb_lk*4;\n"
       << "    #pragma unroll\n    for (int r=0;r<4;++r) {\n"
       << "      const int c_row=r_tile+r; float rsum=0.0f;\n"
       << "      #pragma unroll\n      for (int j=0;j<TN;++j) {\n"
       << "        const int c_col=n0+(kb_wn*TN+j)*16+kb_lrc; float val=(c_col<kb_N)?kb_acc[i][j][r]:" << (is_mp ? "-INFINITY" : "0.0f") << ";\n";
    if (is_mp)
      os << "        float pair_v=fmaxf(val, __shfl_xor(val, 1, 64)); if ((kb_lane & 1)==0 && c_col+1<kb_N) rsum += pair_v;\n";
    else
      os << "        rsum += val;\n";
    os << "      }\n      for (int off=" << (is_mp ? 2 : 1) << "; off<=8; off<<=1) rsum += __shfl_xor(rsum, off, 64);\n"
       << "      if (kb_lrc==0 && c_row<kb_M) atomicAdd(kb_Cp+c_row, " << (is_mp ? ("rsum * " + hip_float_lit(gemm_reduce_scale)) : "rsum") << ");\n"
       << "    }\n  }\n}\n";
    return make_result(entry, os.str(), "kb_mfma_f32", params, spec, (int32_t)bx, (int32_t)lds_bytes, (int32_t)stages, (int32_t)bm, (int32_t)bn, (int32_t)bk, 1);
  }
  os << "  const bool fast_c = (" << (use_atomic_sk ? "eff_sk==1 && " : "")
     << "kb_scn==1 && (kb_scm&3)==0 && (kb_N&3)==0 && (reinterpret_cast<uintptr_t>(kb_Cp)&15)==0);\n";
  if (can_lds_c) {
    os << "  if (__builtin_amdgcn_readfirstlane(static_cast<int>(fast_c && kb_K <= 128 && (int64_t)kb_B * kb_M * kb_N >= 16777216LL))) {\n"
       << "    __syncthreads();\n";
    if (c_passes == 2) {
      std::string pass_cond = (waves == 8) ? "((kb_wm >> 1) == pass)" : "(kb_wm == pass)";
      std::string r_tile_e = (waves == 8) ? "((kb_wm & 1) * TM + i) * 16" : "i * 16";
      os << "    for (int pass = 0; pass < 2; ++pass) {\n"
         << "      if (__builtin_amdgcn_readfirstlane(static_cast<int>(" << pass_cond << "))) {\n"
         << "        #pragma unroll\n        for (int i=0;i<TM;++i)\n        #pragma unroll\n        for (int j=0;j<TN;++j) {\n"
         << "          const int r_tile=" << r_tile_e << ", c_col=(kb_wn*TN+j)*16+kb_lrc, c_row4=r_tile+kb_lk*4;\n"
         << "          kb_smem.c[(c_row4+0)*C_LD+kb_c_swz(c_row4+0,c_col,C_LD)]=kb_acc[i][j][0]; kb_smem.c[(c_row4+1)*C_LD+kb_c_swz(c_row4+1,c_col,C_LD)]=kb_acc[i][j][1];\n"
         << "          kb_smem.c[(c_row4+2)*C_LD+kb_c_swz(c_row4+2,c_col,C_LD)]=kb_acc[i][j][2]; kb_smem.c[(c_row4+3)*C_LD+kb_c_swz(c_row4+3,c_col,C_LD)]=kb_acc[i][j][3]; }\n"
         << "      }\n      __syncthreads();\n"
         << "      constexpr int nb4 = BN >> 2, ntot4 = (C_PASS_M * BN) >> 2;\n"
         << "      for (int e=kb_tid; e<ntot4; e+=" << bx << ") { int r=e/nb4, c4=(e%nb4)<<2, gm=m0+pass*C_PASS_M+r, gn=n0+c4;\n"
         << "        if (gm<kb_M && gn<kb_N) { "
         << (use_nt_store ? "__builtin_nontemporal_store(*(const float __attribute__((ext_vector_type(4)))*)(&kb_smem.c[r*C_LD+kb_c_swz(r,c4,C_LD)]), (float __attribute__((ext_vector_type(4)))*)(kb_Cp+(int64_t)gm*kb_scm+gn));"
                          : "*(float4*)(kb_Cp+(int64_t)gm*kb_scm+gn)=*(const float4*)(&kb_smem.c[r*C_LD+kb_c_swz(r,c4,C_LD)]);")
         << " } }\n"
         << "      if (pass == 0) __syncthreads();\n    }\n    return;\n  }\n  if (__builtin_amdgcn_readfirstlane(static_cast<int>(fast_c))) {\n";
    } else {
      os << "    #pragma unroll\n    for (int i=0;i<TM;++i)\n    #pragma unroll\n    for (int j=0;j<TN;++j) {\n"
         << "      const int r_tile=(kb_wm*TM+i)*16, c_col=(kb_wn*TN+j)*16+kb_lrc, c_row4=r_tile+kb_lk*4;\n"
         << "      kb_smem.c[(c_row4+0)*C_LD+kb_c_swz(c_row4+0,c_col,C_LD)]=kb_acc[i][j][0]; kb_smem.c[(c_row4+1)*C_LD+kb_c_swz(c_row4+1,c_col,C_LD)]=kb_acc[i][j][1];\n"
         << "      kb_smem.c[(c_row4+2)*C_LD+kb_c_swz(c_row4+2,c_col,C_LD)]=kb_acc[i][j][2]; kb_smem.c[(c_row4+3)*C_LD+kb_c_swz(c_row4+3,c_col,C_LD)]=kb_acc[i][j][3]; }\n"
         << "    __syncthreads();\n    constexpr int nb4 = BN >> 2, ntot4 = (BM * BN) >> 2;\n"
         << "    for (int e=kb_tid; e<ntot4; e+=" << bx << ") { int r=e/nb4, c4=(e%nb4)<<2;\n"
         << "      if (m0+r<kb_M && n0+c4<kb_N) { "
         << (use_nt_store ? "__builtin_nontemporal_store(*(const float __attribute__((ext_vector_type(4)))*)(&kb_smem.c[r*C_LD+kb_c_swz(r,c4,C_LD)]), (float __attribute__((ext_vector_type(4)))*)(kb_Cp+(int64_t)(m0+r)*kb_scm+(n0+c4)));"
                          : "*(float4*)(kb_Cp+(int64_t)(m0+r)*kb_scm+(n0+c4))=*(const float4*)(&kb_smem.c[r*C_LD+kb_c_swz(r,c4,C_LD)]);")
         << " } }\n"
         << "    return;\n  }\n  if (__builtin_amdgcn_readfirstlane(static_cast<int>(fast_c))) {\n";
    }
  } else {
    os << "  if (__builtin_amdgcn_readfirstlane(static_cast<int>(fast_c))) {\n";
  }
  os << "    #pragma unroll\n    for (int i=0;i<TM;++i)\n    #pragma unroll\n    for (int j=0;j<TN;++j) {\n"
     << "      const int r_tile=m0+(kb_wm*TM+i)*16; float v0=kb_acc[i][j][0], v1=kb_acc[i][j][1], v2=kb_acc[i][j][2], v3=kb_acc[i][j][3];\n"
     << "      kb_shfl_transpose_4x4(v0,v1,v2,v3,kb_lane); const int w_row=r_tile+kb_lk*4+(kb_lane&3), w_col4=n0+(kb_wn*TN+j)*16+(kb_lrc&~3);\n"
     << "      if (w_row<kb_M && w_col4<kb_N) *(float4*)(kb_Cp+(int64_t)w_row*kb_scm+w_col4)=make_float4(v0,v1,v2,v3); }\n"
     << "    return;\n  }\n"
     << "  if (__builtin_amdgcn_readfirstlane(static_cast<int>(kb_scn == 1 && full_m && full_n && " << (use_atomic_sk ? "eff_sk == 1" : "1") << "))) {\n"
     << "    #pragma unroll\n    for (int i=0;i<TM;++i)\n    #pragma unroll\n    for (int j=0;j<TN;++j) {\n"
     << "      const int r_tile=m0+(kb_wm*TM+i)*16; float v0=kb_acc[i][j][0], v1=kb_acc[i][j][1], v2=kb_acc[i][j][2], v3=kb_acc[i][j][3];\n"
     << "      kb_shfl_transpose_4x4(v0,v1,v2,v3,kb_lane); const int w_row=r_tile+kb_lk*4+(kb_lane&3), w_col4=n0+(kb_wn*TN+j)*16+(kb_lrc&~3);\n"
     << "      *(kb_ufloat4*)(kb_Cp+(int64_t)w_row*kb_scm+w_col4)=kb_ufloat4{v0,v1,v2,v3}; }\n"
     << "    return;\n  }\n"
     << "  #pragma unroll\n  for (int i=0;i<TM;++i)\n  #pragma unroll\n  for (int j=0;j<TN;++j) {\n"
     << "    const int r_tile=m0+(kb_wm*TM+i)*16, c_col=n0+(kb_wn*TN+j)*16+kb_lrc, c_row4=r_tile+kb_lk*4;\n"
     << "    if (full_n || c_col<kb_N) { float _vs[4]={kb_acc[i][j][0],kb_acc[i][j][1],kb_acc[i][j][2],kb_acc[i][j][3]};\n"
     << "      #pragma unroll\n      for (int r=0;r<4;++r) if (full_m || c_row4+r<kb_M) "
     << (use_atomic_sk ? "{ if (eff_sk==1) kb_Cp[(int64_t)(c_row4+r)*kb_scm+(int64_t)c_col*kb_scn]=_vs[r]; else atomicAdd(kb_Cp+(int64_t)(c_row4+r)*kb_scm+(int64_t)c_col*kb_scn,_vs[r]); }\n"
                       : "kb_Cp[(int64_t)(c_row4+r)*kb_scm+(int64_t)c_col*kb_scn]=_vs[r];\n") << "    } }\n}\n";
  return make_result(entry, os.str(), eff_sk > 1 ? "kb_mfma_f32_splitk" : "kb_mfma_f32", params, spec,
                     (int32_t)bx, (int32_t)lds_bytes, (int32_t)stages, (int32_t)bm, (int32_t)bn, (int32_t)bk, (int32_t)eff_sk);
}

// ---------------------------------------------------------------------------
// 4. FP32 Convolution Emitter (Depthwise, Implicit-GEMM & Transposed MFMA)
// ---------------------------------------------------------------------------

TranslateResult emit_kb_conv_f32(func::FuncOp entry, tenon_hl::ImplicitGemmConvOp conv,
                                 const std::vector<ParamSlot> &params, const AmdTargetSpec &spec, const CompileOptions &opts) {
  int64_t ndim = clamp_i64(conv.getNdim(), 1, 3), groups = std::max<int64_t>(1, conv.getGroups());
  bool transposed = conv.getTransposed(), has_bias_arg = conv.getHasBias();
  std::string layout_lo = low(conv.getLayout());
  bool is_dw = conv.getIsDepthwise(), is_pw = conv.getIsPointwise(), nhwc = (layout_lo == "nhwc");
  int64_t ks[3] = {1, 1, 1}, st[3] = {1, 1, 1}, pd[3] = {0, 0, 0}, dl[3] = {1, 1, 1};
  auto fill_arr = [&](ArrayRef<int64_t> src, int64_t *dst) {
    int off = 3 - static_cast<int>(ndim);
    for (int i = 0; i < static_cast<int>(ndim) && i < static_cast<int>(src.size()); ++i) dst[off + i] = src[i];
  };
  fill_arr(conv.getKernelSize(), ks); fill_arr(conv.getStride(), st); fill_arr(conv.getPadding(), pd); fill_arr(conv.getDilation(), dl);

  auto ce = entry->getAttrOfType<DictionaryAttr>("tenon.constexprs"), cx = entry->getAttrOfType<DictionaryAttr>("tenon.conv_extra");
  auto sc = entry->getAttrOfType<DictionaryAttr>("amd.kb_conv_schedule");
  bool fuse_relu = dict_bool(cx, "fuse_relu", dict_bool(cx, "has_relu", ce_bool(ce, {"FUSE_RELU", "fuse_relu"}, false)));
  bool out_zeroed = dict_bool(cx, "out_zeroed", dict_bool(sc, "out_zeroed", ce_bool(ce, {"OUT_ZEROED", "out_zeroed"}, false)));
  if (auto oz = entry->getAttrOfType<BoolAttr>("tenon.out_zeroed")) out_zeroed = oz.getValue();
  bool has_bias = dict_bool(cx, "has_bias", has_bias_arg);
  tenon_hl::EpilogueFuseOp conv_ef;
  entry.walk([&](tenon_hl::EpilogueFuseOp ef) { if (!conv_ef) conv_ef = ef; });
  std::string conv_epi = resolve_epilogue(entry, cx, ce, sc, conv_ef, fuse_relu);
  const auto [conv_reduce_epi, conv_reduce_scale] = find_tenon_reduce_epi(entry);
  const bool has_arr_epi = has_tenon_epi_arr(entry);
  bool has_res = false;
  if (auto aa = entry->getAttrOfType<ArrayAttr>("tenon.epilogue")) {
    for (Attribute a : aa)
      if (auto da = mlir::dyn_cast<DictionaryAttr>(a))
        if (auto sa = da.getAs<StringAttr>("op"); sa && low(sa.getValue()).find("residual") != std::string::npos)
          has_res = true;
  }
  const bool is_cdna3 = (spec.arch == AmdArch::Gfx942);
  const bool packed_trpw = transposed && !nhwc && ce_bool(ce, {"PACKED_TRPW", "packed_trpw"}, false);
  const bool use_wo_p4 = (!nhwc && !transposed && !conv.getIsPointwise() && st[2] == 1 && conv_reduce_epi.empty() && !has_res && ce_bool(ce, {"WO_P4", "wo_p4"}, false));
  const bool use_wo_p4_trp = false;
  int64_t bm_req = clamp_i64(opt_i64(opts, "conv.bm", dict_i64(sc, "bm", 64)), 32, 256);
  int64_t bn_req = clamp_i64(opt_i64(opts, "conv.bn", dict_i64(sc, "bn", 64)), 16, 128);
  int64_t bx_req = opt_i64(opts, "conv.block_x", dict_i64(sc, "block_x", 256));

  std::string x_p = find_slot(params, true, {"x", "x_ptr", "in", "in_ptr", "input", "w", "m_ptr"}, 0);
  std::string w_p = find_slot(params, true, {"w", "w_ptr", "weight", "weights", "u_ptr", "v_ptr"}, 1);
  std::string bias_p = find_slot(params, true, {"bias", "bias_ptr", "b_ptr"});
  std::string y_p = find_slot(params, true, {"y", "y_ptr", "out", "out_ptr", "o_ptr", "output", "u_ptr", "v_ptr"});
  if (y_p.empty())
    for (auto it = params.rbegin(); it != params.rend(); ++it)
      if (it->is_pointer && it->name != x_p && it->name != w_p && it->name != bias_p) { y_p = it->name; break; }
  if (y_p.empty()) y_p = find_slot(params, true, {"__none__"}, 2);
  if (bias_p.empty() && !has_arr_epi)
    for (const auto &p : params)
      if (p.is_pointer && p.name != x_p && p.name != w_p && p.name != y_p) { bias_p = p.name; break; }

  std::string hb_s = find_slot(params, false, {"has_bias"});
  std::string epi_lo = low(conv_epi);
  const bool allow_bias = !has_arr_epi && !bias_p.empty() && (has_bias || !hb_s.empty() || epi_lo == "bias" || epi_lo.rfind("bias_", 0) == 0);
  std::string n_e = find_dim_expr(params, ce, {"n", "batch", "b"}, -1, !is_dw);
  std::string ci_e = find_dim_expr(params, ce, {"ci", "c_in", "cin", "ic", "in_c", "c"}, 1, false);
  std::string co_e = find_dim_expr(params, ce, {"co", "c_out", "cout", "oc", "out_c", "c"}, 1, false);
  std::string g_e = find_dim_expr(params, ce, {"g", "groups", "group"}, groups, false);
  auto dim_p = [&](int mnd, std::initializer_list<const char *> nm, int64_t fb) { return (ndim >= mnd) ? find_dim_expr(params, ce, nm, fb, false) : std::to_string(fb); };
  std::string di_e=dim_p(3,{"di","d_in","din","id"},1), hi_e=dim_p(2,{"hi","h_in","hin","ih","h"},1), wi_e=dim_p(1,{"wi","w_in","win","iw","w","li","l_in"},1);
  std::string do_e=dim_p(3,{"do","d_out","dout","od"},1), ho_e=dim_p(2,{"ho","h_out","hout","oh"},1), wo_e=dim_p(1,{"wo","w_out","wout","ow","lo","l_out"},1);
  std::string kd_e=dim_p(3,{"kd","k_d"},ks[0]), kh_e=dim_p(2,{"kh","k_h","r"},ks[1]), kw_e=dim_p(1,{"kw","k_w","s"},ks[2]);
  std::string sd_e=dim_p(3,{"sd","stride_d"},st[0]), sh_e=dim_p(2,{"sh","stride_h"},st[1]), sw_e=dim_p(1,{"sw","stride_w"},st[2]);
  std::string pd_e=dim_p(3,{"pd","pad_d"},pd[0]), ph_e=dim_p(2,{"ph","pad_h"},pd[1]), pw_e=dim_p(1,{"pw","pad_w"},pd[2]);
  std::string dd_e=dim_p(3,{"dd","dil_d","dilation_d"},dl[0]), dh_e=dim_p(2,{"dh","dil_h","dilation_h"},dl[1]), dw_e=dim_p(1,{"dw","dil_w","dilation_w"},dl[2]);

  std::ostringstream os; emit_common_helpers(os, spec);

  // Path W: Winograd F(4,3) Filter / Input / Output Transforms (3x3, s=1, d=1, g=1).
  if (layout_lo.rfind("winograd_f43_", 0) == 0) {
    const bool use_lb2_wino = (layout_lo == "winograd_f43_x" || layout_lo == "winograd_f43_y");
    const int64_t wino_lds = (layout_lo == "winograd_f43_x") ? (18 * 259 * 4) : 0;
    os << "extern \"C\" __global__ "
       << (use_lb2_wino ? "__launch_bounds__(256, 2)" : "__launch_bounds__(256)")
       << " void " << entry.getName().str() << "(" << decl_params(params) << ") {\n"
       << "  const int tid=(int)threadIdx.x;\n";
    if (layout_lo == "winograd_f43_w") {
      std::string wp_s = find_slot(params, true, {"w", "w_ptr"}, 0), up_s = find_slot(params, true, {"u", "u_ptr", "out"}, 1);
      os << "  const int64_t total=(int64_t)(" << co_e << ")*(int64_t)(" << ci_e << "), idx=(int64_t)blockIdx.x*256+tid;\n"
         << "  if (idx>=total) return;\n  const float *wp=" << wp_s << "+idx*9; float t[6][3];\n"
         << "  const float c16=-0.1666666716337204f, c124=0.0416666679084301f, c112=0.0833333358168602f, c16p=0.1666666716337204f;\n"
         << "  #pragma unroll\n  for (int c=0;c<3;++c){ float g0=wp[c],g1=wp[3+c],g2=wp[6+c],ad=g0+g2;\n"
         << "    t[0][c]=0.25f*g0; t[1][c]=c16*(ad+g1); t[2][c]=c16*(ad-g1); t[3][c]=c124*g0+c112*g1+c16p*g2; t[4][c]=c124*g0-c112*g1+c16p*g2; t[5][c]=g2; }\n"
         << "  #pragma unroll\n  for (int r=0;r<6;++r){ float a=t[r][0],b=t[r][1],c=t[r][2],ad=a+c; int64_t rb=r*6;\n"
         << "    " << up_s << "[(rb+0)*total+idx]=0.25f*a; " << up_s << "[(rb+1)*total+idx]=c16*(ad+b); " << up_s << "[(rb+2)*total+idx]=c16*(ad-b);\n"
         << "    " << up_s << "[(rb+3)*total+idx]=c124*a+c112*b+c16p*c; " << up_s << "[(rb+4)*total+idx]=c124*a-c112*b+c16p*c; " << up_s << "[(rb+5)*total+idx]=c; }\n}\n";
    } else if (layout_lo == "winograd_f43_x") {
      std::string vp_s = find_slot(params, true, {"v", "v_ptr", "out"}, 1);
      std::string th_e = find_dim_expr(params, ce, {"th"}, 1, false), tw_e = find_dim_expr(params, ce, {"tw"}, 1, false), pt_e = find_dim_expr(params, ce, {"p_tot", "p"}, 1, false);
      std::string ps_e = find_dim_expr(params, ce, {"p_stride"}, -1, false);
      if (ps_e.empty()) ps_e = pt_e;
      os << "  const int kb_Ci=(int)(" << ci_e << "), kb_Hi=(int)(" << hi_e << "), kb_Wi=(int)(" << wi_e << "), kb_Ph=(int)(" << ph_e << "), kb_Pw=(int)(" << pw_e << ");\n"
         << "  const int kb_th=(int)(" << th_e << "), kb_tw=(int)(" << tw_e << "), ci=(int)blockIdx.y, b=(int)blockIdx.z;\n"
         << "  const int64_t P=(int64_t)(" << pt_e << "), P_st=(int64_t)(" << ps_e << ");\n"
         << "  if (__builtin_amdgcn_readfirstlane(static_cast<int>(ci>=kb_Ci || kb_Hi<=0 || kb_Wi<=0 || kb_th<=0 || kb_tw<=0))) return;\n"
         << "  const int nbx=(kb_tw+63)>>6, bx=(int)blockIdx.x%nbx, by=(int)blockIdx.x/nbx;\n"
         << "  const float* __restrict__ xp=" << x_p << "+((int64_t)b*kb_Ci+ci)*(int64_t)kb_Hi*kb_Wi;\n"
         << "  __shared__ float shx[18*259];\n"
         << "  const int h0_blk=by*16-kb_Ph, w0_blk=bx*256-kb_Pw;\n"
         << "  for (int base=0; base<18*258; base+=256) {\n"
         << "    int idx=base+tid;\n"
         << "    if (idx<18*258) {\n"
         << "      int sy=idx/258, sx=idx%258, ih=h0_blk+sy, iw=w0_blk+sx;\n"
         << "      int ch=(ih<0)?0:((ih>=kb_Hi)?(kb_Hi-1):ih), cw=(iw<0)?0:((iw>=kb_Wi)?(kb_Wi-1):iw);\n"
         << "      float v=xp[(int64_t)ch*kb_Wi+cw];\n"
         << "      shx[sy*259+sx]=((unsigned)ih<(unsigned)kb_Hi && (unsigned)iw<(unsigned)kb_Wi)?v:0.0f;\n"
         << "    }\n  }\n  __syncthreads();\n"
         << "  const int tx=tid&63, ty=tid>>6, tw_i=bx*64+tx, th_i=by*4+ty;\n"
         << "  if (tw_i>=kb_tw || th_i>=kb_th) return;\n"
         << "  const int64_t p=((int64_t)b*kb_th+th_i)*kb_tw+tw_i; if (p>=P) return;\n"
         << "  float d[6][6];\n"
         << "  #pragma unroll\n  for (int r=0;r<6;++r)\n  #pragma unroll\n  for (int k=0;k<6;++k) d[r][k]=shx[(ty*4+r)*259+(tx*4+k)];\n"
         << "  #pragma unroll\n  for (int k=0;k<6;++k){ float c0=4.f*d[0][k]-5.f*d[2][k]+d[4][k], c1=-4.f*(d[1][k]+d[2][k])+d[3][k]+d[4][k],\n"
         << "      c2=4.f*(d[1][k]-d[2][k])-d[3][k]+d[4][k], c3=-2.f*d[1][k]-d[2][k]+2.f*d[3][k]+d[4][k],\n"
         << "      c4=2.f*d[1][k]-d[2][k]-2.f*d[3][k]+d[4][k], c5=4.f*d[1][k]-5.f*d[3][k]+d[5][k];\n"
         << "    d[0][k]=c0; d[1][k]=c1; d[2][k]=c2; d[3][k]=c3; d[4][k]=c4; d[5][k]=c5; }\n"
         << "  const int64_t s36=(int64_t)kb_Ci*P_st, off=(int64_t)ci*P_st+p;\n"
         << "  float* __restrict__ vp=" << vp_s << ";\n"
         << "  #pragma unroll\n  for (int r=0;r<6;++r){\n"
         << "    float r0=4.f*d[r][0]-5.f*d[r][2]+d[r][4], r1=-4.f*(d[r][1]+d[r][2])+d[r][3]+d[r][4],\n"
         << "          r2=4.f*(d[r][1]-d[r][2])-d[r][3]+d[r][4], r3=-2.f*d[r][1]-d[r][2]+2.f*d[r][3]+d[r][4],\n"
         << "          r4=2.f*d[r][1]-d[r][2]-2.f*d[r][3]+d[r][4], r5=4.f*d[r][1]-5.f*d[r][3]+d[r][5];\n"
         << "    vp[(r*6+0)*s36+off]=r0; vp[(r*6+1)*s36+off]=r1;\n"
         << "    vp[(r*6+2)*s36+off]=r2; vp[(r*6+3)*s36+off]=r3;\n"
         << "    vp[(r*6+4)*s36+off]=r4; vp[(r*6+5)*s36+off]=r5; }\n}\n";
    } else {
      std::string mp_s = find_slot(params, true, {"m", "m_ptr"}, 0), op_s = find_slot(params, true, {"out", "out_ptr", "o_ptr", "y"}, 1);
      std::string th_e = find_dim_expr(params, ce, {"th"}, 1, false), tw_e = find_dim_expr(params, ce, {"tw"}, 1, false), pt_e = find_dim_expr(params, ce, {"p_tot", "p"}, 1, false);
      std::string ps_e = find_dim_expr(params, ce, {"p_stride"}, -1, false);
      if (ps_e.empty()) ps_e = pt_e;
      os << "  const int kb_Co=(int)(" << co_e << "), kb_Ho=(int)(" << ho_e << "), kb_Wo=(int)(" << wo_e << ");\n"
         << "  const int kb_th=(int)(" << th_e << "), kb_tw=(int)(" << tw_e << "), co=(int)blockIdx.y, b=(int)blockIdx.z;\n"
         << "  const int64_t P=(int64_t)(" << pt_e << "), P_st=(int64_t)(" << ps_e << ");\n"
         << "  if (__builtin_amdgcn_readfirstlane(static_cast<int>(co>=kb_Co || kb_Ho<=0 || kb_Wo<=0 || kb_th<=0 || kb_tw<=0))) return;\n"
         << "  const int nbx=(kb_tw+63)>>6, bx=(int)blockIdx.x%nbx, by=(int)blockIdx.x/nbx;\n"
         << "  const int tx=tid&63, ty=tid>>6, tw_i=bx*64+tx, th_i=by*4+ty;\n"
         << "  const int64_t p=((int64_t)b*kb_th+th_i)*kb_tw+tw_i;\n"
         << "  const bool act=(tw_i<kb_tw && th_i<kb_th && p<P);\n"
         << "  const int64_t s36=(int64_t)kb_Co*P_st, off=(int64_t)co*P_st+(act?p:0), hw=(int64_t)kb_Ho*kb_Wo, obase=((int64_t)b*kb_Co+co)*hw;\n"
         << "  float yv[4][4];\n"
         << "  if (act) {\n"
         << "    float t[4][6];\n"
         << "    #pragma unroll\n    for (int k=0;k<6;++k){ float m0=" << mp_s << "[(0*6+k)*s36+off], m1=" << mp_s << "[(1*6+k)*s36+off], m2=" << mp_s << "[(2*6+k)*s36+off],\n"
         << "        m3=" << mp_s << "[(3*6+k)*s36+off], m4=" << mp_s << "[(4*6+k)*s36+off], m5=" << mp_s << "[(5*6+k)*s36+off], s12=m1+m2, d12=m1-m2, s34=m3+m4, d34=m3-m4;\n"
         << "      t[0][k]=m0+s12+s34; t[1][k]=d12+2.f*d34; t[2][k]=s12+4.f*s34; t[3][k]=d12+8.f*d34+m5; }\n"
         << "    const float bv = " << ((has_bias && !bias_p.empty()) ? (bias_p + "[co]") : "0.0f") << ";\n"
         << "    const int oh0=th_i*4, ow0=tw_i*4;\n"
         << "    #pragma unroll\n    for (int r=0;r<4;++r){ float u0=t[r][0],u1=t[r][1],u2=t[r][2],u3=t[r][3],u4=t[r][4],u5=t[r][5];\n"
         << "      yv[r][0]=u0+(u1+u2)+(u3+u4)+bv; yv[r][1]=(u1-u2)+2.f*(u3-u4)+bv; yv[r][2]=(u1+u2)+4.f*(u3+u4)+bv; yv[r][3]=(u1-u2)+8.f*(u3-u4)+u5+bv;\n";
      if (has_arr_epi || conv_epi != "none") {
        os << "      int oh=oh0+r;\n      if (oh<kb_Ho) {\n";
        for (int k = 0; k < 4; ++k) {
          os << "        { int ow=ow0+" << k << "; if (ow<kb_Wo) { float kv=yv[r][" << k << "], _rs0=0.0f, _rs1=0.0f; int64_t gidx=obase+(int64_t)oh*kb_Wo+ow;\n";
          if (has_arr_epi) emit_tenon_epi_dag(os, entry, params, "kv", "co", "gidx");
          else emit_f32_epi_chain(os, conv_epi, "kv", "");
          os << "          yv[r][" << k << "]=kv; } }\n";
        }
        os << "      }\n";
      }
      os << "    }\n  }\n"
         << "  float* __restrict__ op=" << op_s << ";\n"
         << "  if (__builtin_amdgcn_readfirstlane(static_cast<int>(bx*256+256<=kb_Wo && (kb_Wo&3)==0 && (reinterpret_cast<uintptr_t>(op)&15)==0))) {\n"
         << "    if (act) { const int oh0=th_i*4, ow0=tw_i*4;\n"
         << "      #pragma unroll\n      for (int r=0;r<4;++r){ int oh=oh0+r; if (oh<kb_Ho) *(float4*)(op+obase+(int64_t)oh*kb_Wo+ow0)=make_float4(yv[r][0],yv[r][1],yv[r][2],yv[r][3]); }\n"
         << "    }\n  } else if (act) {\n"
         << "    const int oh0=th_i*4, ow0=tw_i*4;\n"
         << "    #pragma unroll\n    for (int r=0;r<4;++r){ int oh=oh0+r; if (oh<kb_Ho) {\n"
         << "      float* dst=op+obase+(int64_t)oh*kb_Wo+ow0;\n"
         << "      if (ow0+4<=kb_Wo) { dst[0]=yv[r][0]; dst[1]=yv[r][1]; dst[2]=yv[r][2]; dst[3]=yv[r][3]; }\n"
         << "      else { dst[0]=yv[r][0]; if (ow0+1<kb_Wo) dst[1]=yv[r][1]; if (ow0+2<kb_Wo) dst[2]=yv[r][2]; if (ow0+3<kb_Wo) dst[3]=yv[r][3]; }\n"
         << "    } }\n  }\n}\n";
    }
    return make_result(entry, os.str(), "kb_conv_" + layout_lo, params, spec, 256, (int32_t)wino_lds, 1, 16, 16, 16, 1);
  }

  // Path A: Coalesced Wave64 Depthwise 2D Kernel (64x16 tile, LDS filter + odd-strided spatial halo cache).
  if (is_dw && ndim == 2 && !transposed && !nhwc && n_e.empty()) {
    os << "extern \"C\" __global__ __launch_bounds__(256, 2) void " << entry.getName().str() << "(" << decl_params(params) << ") {\n"
       << "  const int kb_C=(int)(" << ci_e << "), kb_Hi=(int)(" << hi_e << "), kb_Wi=(int)(" << wi_e << "), kb_Ho=(int)(" << ho_e << "), kb_Wo=(int)(" << wo_e << ");\n"
       << "  const int kb_Kh=(int)(" << kh_e << "), kb_Kw=(int)(" << kw_e << "), kb_Sh=(int)(" << sh_e << "), kb_Sw=(int)(" << sw_e << ");\n"
       << "  const int kb_Ph=(int)(" << ph_e << "), kb_Pw=(int)(" << pw_e << "), kb_Dh=(int)(" << dh_e << "), kb_Dw=(int)(" << dw_e << ");\n"
       << "  if (__builtin_amdgcn_readfirstlane(static_cast<int>(kb_C<=0||kb_Hi<=0||kb_Wi<=0||kb_Ho<=0||kb_Wo<=0))) return;\n"
       << "  const int kb_tid=(int)threadIdx.x, lx=kb_tid&63, ly=kb_tid>>6, wo=(int)blockIdx.x*64+lx, ho_base=(int)blockIdx.y*16+ly;\n"
       << "  const int nc=(int)blockIdx.z, n=nc/kb_C, ch=nc%kb_C, k_tot=kb_Kh*kb_Kw;\n"
       << "  const float* __restrict__ kb_xp = " << x_p << " + ((int64_t)n*kb_C+ch)*(int64_t)kb_Hi*kb_Wi;\n"
       << "  __shared__ float kb_shw[64], kb_shx[1760]; if (k_tot<=64 && kb_tid<k_tot) kb_shw[kb_tid]=" << w_p << "[(int64_t)ch*k_tot+kb_tid];\n"
       << "  const int tile_h=15+kb_Kh, tile_w=63+kb_Kw, tile_w_ld=(tile_w|1), n_tile=tile_h*tile_w;\n"
       << "  const bool use_halo = __builtin_amdgcn_readfirstlane(static_cast<int>(kb_Sh==1 && kb_Sw==1 && kb_Dh==1 && kb_Dw==1 && tile_h<=24 && tile_w_ld<=73 && tile_h*tile_w_ld<=1760));\n"
       << "  if (use_halo) { const int h0=(int)blockIdx.y*16-kb_Ph, w0=(int)blockIdx.x*64-kb_Pw;\n"
       << "    for (int base=0; base<n_tile; base+=256) { int i=base+kb_tid;\n"
       << "      if (i<n_tile) { int sy=i/tile_w, sx=i%tile_w, hy=h0+sy, wx=w0+sx;\n"
       << "        int cy=(hy<0)?0:((hy>=kb_Hi)?(kb_Hi-1):hy), cx=(wx<0)?0:((wx>=kb_Wi)?(kb_Wi-1):wx);\n"
       << "        float v=kb_xp[(int64_t)cy*kb_Wi+cx];\n"
       << "        kb_shx[sy*tile_w_ld+sx]=((unsigned)hy<(unsigned)kb_Hi && (unsigned)wx<(unsigned)kb_Wi)?v:0.0f; } } }\n"
       << "  __syncthreads();\n  if (wo>=kb_Wo) return;\n"
       << "  float kb_acc4[4] = {0.0f, 0.0f, 0.0f, 0.0f};\n"
       << "  if (use_halo) {\n    #pragma unroll\n    for (int kh=0; kh<kb_Kh; ++kh) {\n      #pragma unroll\n      for (int kw=0; kw<kb_Kw; ++kw) {\n"
       << "        const float wv = (k_tot<=64 ? kb_shw[kh*kb_Kw+kw] : " << w_p << "[(int64_t)ch*k_tot+kh*kb_Kw+kw]);\n"
       << "        #pragma unroll\n        for (int r=0; r<4; ++r) kb_acc4[r]=fmaf(kb_shx[(ly+r*4+kh)*tile_w_ld+(lx+kw)], wv, kb_acc4[r]);\n      } }\n  } else {\n"
       << "    #pragma unroll\n    for (int r=0; r<4; ++r) { int ho=ho_base+r*4; if (ho<kb_Ho) {\n"
       << "      float acc = 0.0f;\n"
       << "      for (int kh=0; kh<kb_Kh; ++kh) { int hi=ho*kb_Sh-kb_Ph+kh*kb_Dh; if ((unsigned)hi<(unsigned)kb_Hi)\n"
       << "        for (int kw=0; kw<kb_Kw; ++kw) { int wi=wo*kb_Sw-kb_Pw+kw*kb_Dw; if ((unsigned)wi<(unsigned)kb_Wi) acc=fmaf(kb_xp[(int64_t)hi*kb_Wi+wi], (k_tot<=64 ? kb_shw[kh*kb_Kw+kw] : " << w_p << "[(int64_t)ch*k_tot+kh*kb_Kw+kw]), acc); } }\n"
       << "      kb_acc4[r] = acc;\n    } }\n  }\n"
       << "  #pragma unroll\n  for (int r=0; r<4; ++r) { int ho=ho_base+r*4; if (ho<kb_Ho) { float kb_acc=kb_acc4[r];\n";
    if (has_arr_epi) {
      std::string gi = "(((int64_t)n*kb_C+ch)*(int64_t)kb_Ho+ho)*(int64_t)kb_Wo+wo";
      os << "    { float _rs0=0.0f, _rs1=0.0f;\n"; emit_tenon_epi_dag(os, entry, params, "kb_acc", "ch", gi); os << "    }\n";
    } else {
      std::string be = !allow_bias ? "" : ("((" + bias_p + "!=nullptr && (" + (hb_s.empty() ? "1" : hb_s) + "))?" + bias_p + "[ch]:0.0f)");
      emit_f32_epi_chain(os, conv_epi, "kb_acc", be);
    }
    os << "    " << y_p << "[(((int64_t)n*kb_C+ch)*(int64_t)kb_Ho+ho)*(int64_t)kb_Wo+wo] = kb_acc;\n  } }\n}\n";
    return make_result(entry, os.str(), "kb_conv_dw2d_f32", params, spec, 256, 7296, 1, 16, 64, 16, 1);
  }

  auto emit_conv_dim_decls = [&]() {
    os << "  const int kb_N=(int)(" << (n_e.empty()?"1":n_e) << "), kb_Ci=(int)(" << ci_e << "), kb_Co=(int)(" << co_e << "), kb_G=(int)(" << g_e << ");\n"
       << "  const int kb_Di=(int)(" << di_e << "), kb_Hi=(int)(" << hi_e << "), kb_Wi=(int)(" << wi_e << "), kb_Do=(int)(" << do_e << "), kb_Ho=(int)(" << ho_e << "), kb_Wo=(int)(" << wo_e << ");\n"
       << "  const int kb_Kd=(int)(" << kd_e << "), kb_Kh=(int)(" << kh_e << "), kb_Kw=(int)(" << kw_e << "), kb_Sd=(int)(" << sd_e << "), kb_Sh=(int)(" << sh_e << "), kb_Sw=(int)(" << sw_e << ");\n"
       << "  const int kb_Pd=(int)(" << pd_e << "), kb_Ph=(int)(" << ph_e << "), kb_Pw=(int)(" << pw_e << "), kb_Dd=(int)(" << dd_e << "), kb_Dh=(int)(" << dh_e << "), kb_Dw=(int)(" << dw_e << ");\n";
  };
  auto is_pos_lit = [](const std::string &s) {
    return !s.empty() && std::all_of(s.begin(), s.end(), [](unsigned char c) { return std::isdigit(c); });
  };
  const bool use_k_const = (!transposed && !nhwc && !is_dw && is_pos_lit(kd_e) && is_pos_lit(kh_e) && is_pos_lit(kw_e));
  const bool use_k_fd = !use_k_const && !(transposed && !packed_trpw);
  auto emit_k_decomp = [&](const std::string &gk_e, const char *kd_v, const char *kh_v, const char *kw_v) {
    if (ndim == 1 && !use_k_fd)
      os << "            uint32_t ug=(uint32_t)(" << gk_e << "), cil=ug/(uint32_t)" << kw_v << ", " << kw_v << "_i=ug%(uint32_t)" << kw_v << ";\n";
    else if (ndim == 1)
      os << "            uint32_t ug=(uint32_t)(" << gk_e << "), cil=kb_fdiv(ug, fd_kw), " << kw_v << "_i=ug-cil*(uint32_t)" << kw_v << ";\n";
    else if (ndim == 2 && !use_k_fd)
      os << "            uint32_t ug=(uint32_t)(" << gk_e << "), cil=ug/(uint32_t)" << kh_v << ", rk=ug%(uint32_t)" << kh_v << ", " << kh_v << "_i=rk/(uint32_t)" << kw_v << ", " << kw_v << "_i=rk%(uint32_t)" << kw_v << ";\n";
    else if (ndim == 2)
      os << "            uint32_t ug=(uint32_t)(" << gk_e << "), cil=kb_fdiv(ug, fd_hw), rk=ug-cil*(uint32_t)" << kh_v << ", " << kh_v << "_i=kb_fdiv(rk, fd_kw), " << kw_v << "_i=rk-" << kh_v << "_i*(uint32_t)" << kw_v << ";\n";
    else if (!use_k_fd)
      os << "            uint32_t ug=(uint32_t)(" << gk_e << "), cil=ug/(uint32_t)" << kd_v << ", rk=ug%(uint32_t)" << kd_v << ", " << kd_v << "_i=rk/(uint32_t)" << kh_v << ", rk2=rk%(uint32_t)" << kh_v << ", " << kh_v << "_i=rk2/(uint32_t)" << kw_v << ", " << kw_v << "_i=rk2%(uint32_t)" << kw_v << ";\n";
    else
      os << "            uint32_t ug=(uint32_t)(" << gk_e << "), cil=kb_fdiv(ug, fd_dhw), rk=ug-cil*(uint32_t)" << kd_v << ", " << kd_v << "_i=kb_fdiv(rk, fd_hw), rk2=rk-" << kd_v << "_i*(uint32_t)" << kh_v << ", " << kh_v << "_i=kb_fdiv(rk2, fd_kw), " << kw_v << "_i=rk2-" << kh_v << "_i*(uint32_t)" << kw_v << ";\n";
  };
  auto emit_x_rel = [&](const char *ci_v, const char *di_v, const char *hi_v, const char *wi_v) -> std::string {
    if (ndim == 1) return "((int64_t)" + std::string(ci_v) + "*x_ch_st+" + wi_v + ")";
    if (ndim == 2) return "((int64_t)" + std::string(ci_v) + "*x_ch_st+(int64_t)" + hi_v + "*kb_Wi+" + wi_v + ")";
    return "((int64_t)" + std::string(ci_v) + "*x_ch_st+((int64_t)" + di_v + "*kb_Hi+" + hi_v + ")*kb_Wi+" + wi_v + ")";
  };
  auto emit_x_idx = [&](const char *bn_v, const char *ci_v, const char *di_v, const char *hi_v, const char *wi_v) -> std::string {
    if (ndim == 1) return "(((int64_t)" + std::string(bn_v) + "*kb_Ci+" + ci_v + ")*(int64_t)kb_Wi+" + wi_v + ")";
    if (ndim == 2) return "((((int64_t)" + std::string(bn_v) + "*kb_Ci+" + ci_v + ")*kb_Hi+" + hi_v + ")*(int64_t)kb_Wi+" + wi_v + ")";
    return "(((((int64_t)" + std::string(bn_v) + "*kb_Ci+" + ci_v + ")*kb_Di+" + di_v + ")*kb_Hi+" + hi_v + ")*(int64_t)kb_Wi+" + wi_v + ")";
  };

  // Path B: Wave64 FP32 MFMA Implicit-GEMM (1D/2D/3D Forward, Grouped, 1x1 Pointwise, NHWC, Stride-Phase ConvTranspose).
  if ((!is_dw || ndim == 2) && (!nhwc || (!transposed && groups == 1))) {
    const bool is_1x1 = (!transposed && !nhwc && kd_e == "1" && kh_e == "1" && kw_e == "1" &&
                         sd_e == "1" && sh_e == "1" && sw_e == "1" && pd_e == "0" && ph_e == "0" && pw_e == "0");
    int64_t bm_sp = (bm_req >= 256) ? 256 : (bm_req >= 128 ? 128 : (bm_req >= 64 ? 64 : 32));
    int64_t bn_co = (bn_req >= 128) ? 128 : (bn_req >= 64 ? 64 : (bn_req >= 32 ? 32 : 16));
    int64_t m_mfma = nhwc ? bm_sp : bn_co, n_mfma = nhwc ? bn_co : bm_sp;
    if (is_pw && !nhwc && bn_co <= 32) n_mfma = (bm_req >= 256) ? 256 : ((bm_req >= 128) ? 128 : 64);
    if (!nhwc && conv_reduce_epi == "conv_ch_min_tanh2" && m_mfma < 64) m_mfma = 64;
    const int64_t eff_sp = nhwc ? m_mfma : n_mfma, eff_co = nhwc ? n_mfma : m_mfma;
    int64_t waves = (bx_req >= 64 && bx_req <= 512) ? clamp_i64(bx_req / 64, 1, 8) : ((m_mfma * n_mfma >= 4096) ? 4 : 2);
    if (waves > 4 && (m_mfma * n_mfma < 8192 || bx_req <= 256)) waves = 4;
    if (waves == 3 || (waves > 4 && waves < 8)) waves = (waves == 3) ? 2 : 4;
    int64_t wm = 1, wn = 1;
    if (waves == 8) {
      if (m_mfma >= 64 && n_mfma >= 32) { wm = (m_mfma >= 128) ? 4 : 2; wn = 8 / wm; }
      else waves = 4;
    }
    if (waves == 4) {
      if (m_mfma >= 64 && n_mfma >= 64) { wm = 2; wn = 2; }
      else if (m_mfma >= 64 && n_mfma >= 16) { wm = 4; wn = 1; }
      else if (n_mfma >= 64 && m_mfma >= 16) { wm = 1; wn = 4; }
      else if (m_mfma >= 32 && n_mfma >= 32) { wm = 2; wn = 2; }
      else waves = 2;
    }
    if (waves == 2) {
      if (m_mfma >= 32 && (m_mfma >= n_mfma || n_mfma < 32)) { wm = 2; wn = 1; }
      else if (n_mfma >= 32) { wm = 1; wn = 2; } else waves = 1;
    }
    if ((m_mfma / wm) % 16 != 0 || (n_mfma / wn) % 16 != 0) { waves = 1; wm = 1; wn = 1; }
    const int64_t bx = waves * 64, tm = (m_mfma / wm) / 16, tn = (n_mfma / wn) / 16;
    const int64_t tm32_cand = (m_mfma / wm) / 32, tn32_cand = (n_mfma / wn) / 32;
    const bool trp_mfma32_ok = (transposed && packed_trpw && (st[0] * st[1] * st[2]) <= 8 && tm32_cand >= 2 && tn32_cand >= 2);
    const bool fwd_mfma32_ok = (!transposed && (tm32_cand * tn32_cand) >= 2);
    const bool use_mfma32_c = ((opt_i64(opts, "conv.mfma32", 1) != 0) && !nhwc && (m_mfma / wm) >= 32 && ((m_mfma / wm) % 32) == 0 && (n_mfma / wn) >= 32 && ((n_mfma / wn) % 32) == 0 && (fwd_mfma32_ok || trp_mfma32_ok));
    const int64_t tm32 = use_mfma32_c ? ((m_mfma / wm) / 32) : 1;
    const int64_t tn32 = use_mfma32_c ? ((n_mfma / wn) / 32) : 1;
    const int64_t sa_ld = (m_mfma >= 32) ? m_mfma : 20, sb_ld = (n_mfma >= 32) ? n_mfma : 20;
    const bool sa_swz = (m_mfma >= 32), sb_swz = (n_mfma >= 32);
    const int64_t ch_min_lds_bytes = (conv_reduce_epi == "conv_ch_min_tanh2" && !nhwc && wm > 1) ? (wm * eff_sp * 4) : 0;
    const int64_t lds_bytes = 2 * (16 * sa_ld + 16 * sb_ld) * 4 + ch_min_lds_bytes, w_dim = nhwc ? n_mfma : m_mfma;
    const int64_t total_lds_floats = 32 * (sa_ld + sb_ld);
    int64_t c_pass_m = m_mfma;
    if (total_lds_floats < m_mfma * n_mfma && (m_mfma % 2) == 0 && total_lds_floats >= (m_mfma / 2) * n_mfma)
      c_pass_m = m_mfma / 2;
    const int64_t c_passes = (c_pass_m > 0 && (m_mfma % c_pass_m) == 0) ? (m_mfma / c_pass_m) : 1;
    const bool c_swz = (n_mfma == 128 || n_mfma == 64);
    const int64_t c_ld = (!c_swz && (c_pass_m * (n_mfma + 4)) <= total_lds_floats) ? (n_mfma + 4) : n_mfma;
    const bool can_lds_y = (!nhwc && !transposed && conv_reduce_epi.empty() &&
                            !use_wo_p4 && (n_mfma >= 64 && n_mfma <= 128) &&
                            (c_passes == 1 || (c_passes == 2 && ((waves == 4 && wm == 2) || (waves == 8 && wm == 4)))) &&
                            (c_pass_m * c_ld) <= total_lds_floats);
    const int64_t w_sc_it = (w_dim * 16 + bx - 1) / bx, w_v4_it = (w_dim * 4 + bx - 1) / bx;
    const int64_t x_it = (nhwc ? (m_mfma * 16) : (n_mfma * 16)) / bx, x_v4_it = (n_mfma * 4 + bx - 1) / bx;
    std::string swz_a = sa_swz ? "kb_lds_swz" : "[](int, int x){ return x; }";
    std::string swz_b = sb_swz ? "kb_lds_swz" : "[](int, int x){ return x; }";

    const bool lb2_c = (!nhwc && lds_bytes <= 32768 && bx == 256 && conv_reduce_epi.empty());
    os << "extern \"C\" __global__ "
       << (lb2_c ? "__launch_bounds__(256, 2)" : ("__launch_bounds__(" + std::to_string(bx) + ")"))
       << " void " << entry.getName().str() << "(" << decl_params(params) << ") {\n"
       << (use_mfma32_c ? "  using f32x16 = float __attribute__((ext_vector_type(16)));\n"
                        : "  using f32x4 = float __attribute__((ext_vector_type(4)));\n")
       << "  constexpr int BM=" << m_mfma << ", BN=" << n_mfma << ", BK=16, SA_LD=" << sa_ld << ", SB_LD=" << sb_ld << ", BM_SP=" << eff_sp << ", BN_CO=" << eff_co << ", C_PASS_M=" << c_pass_m << ", C_LD=" << c_ld << ", WN=" << wn << ", TM=" << tm << ", TN=" << tn << ", TM32=" << tm32 << ", TN32=" << tn32 << ";\n";
    emit_conv_dim_decls();
    os << "  if (kb_N<=0||kb_Ci<=0||kb_Co<=0||kb_G<=0||kb_Di<=0||kb_Hi<=0||kb_Wi<=0||kb_Do<=0||kb_Ho<=0||kb_Wo<=0||kb_Kd<=0||kb_Kh<=0||kb_Kw<=0||kb_Sd<=0||kb_Sh<=0||kb_Sw<=0) return;\n"
       << "  const int Ci_g=kb_Ci/kb_G, Co_g=kb_Co/kb_G; if (Ci_g<=0 || Co_g<=0) return;\n  const int SpOut=kb_Do*kb_Ho*kb_Wo;\n"
       << "  const int Wo_p=" << (use_wo_p4 ? "((kb_Wo+3)&~3)" : "kb_Wo") << ", SpOut_p=" << (use_wo_p4 ? "(kb_Do*kb_Ho*Wo_p)" : "SpOut") << ";\n";
    if (!nhwc && !transposed) {
      os << "  const bool z_bat=(kb_G==1 && gridDim.z>1);\n"
         << "  const int grp=(!z_bat && kb_G>1 && (int)gridDim.z>=kb_G)?(int)blockIdx.z:0, bn_off=z_bat?(int)blockIdx.z:0;\n"
         << "  if (grp>=kb_G || bn_off>=kb_N) return;\n  const int ci_beg=grp*Ci_g, M_sp=z_bat?SpOut_p:(kb_N*SpOut_p);\n";
      if (is_1x1) {
        os << "  const int K_tot = Ci_g;\n";
      } else if (use_k_const) {
        uint32_t kdv = static_cast<uint32_t>(std::strtoul(kd_e.c_str(), nullptr, 10));
        uint32_t khv = static_cast<uint32_t>(std::strtoul(kh_e.c_str(), nullptr, 10));
        uint32_t kwv = static_cast<uint32_t>(std::strtoul(kw_e.c_str(), nullptr, 10));
        os << "  constexpr uint32_t K_kw=" << kwv << "u, K_hw=" << (khv * kwv) << "u, K_dhw=" << (kdv * khv * kwv) << "u;\n"
           << "  const int K_tot=Ci_g*(int)K_dhw;\n";
      } else {
        os << "  const int K_kw=kb_Kw, K_hw=kb_Kh*kb_Kw, K_dhw=kb_Kd*K_hw, K_tot=Ci_g*K_dhw;\n";
      }
    } else if (transposed) {
      os << "  const bool z_bat=false; const int bn_off=0, s_prod=kb_Sd*kb_Sh*kb_Sw, bz=(int)blockIdx.z;\n"
         << "  const bool z_phase=(s_prod>1 && (int)gridDim.z>=kb_G*s_prod);\n"
         << "  const int grp=z_phase?(bz/s_prod):((kb_G>1 && (int)gridDim.z>=kb_G)?bz:0); if (grp>=kb_G) return;\n"
         << "  const int ci_beg=grp*Ci_g, ph=z_phase?(bz%s_prod):0, phd=ph/(kb_Sh*kb_Sw), phh=(ph%(kb_Sh*kb_Sw))/kb_Sw, phw=ph%kb_Sw;\n"
         << "  const int qd=(kb_Do>phd)?((kb_Do-1-phd)/kb_Sd+1):0, qh=(kb_Ho>phh)?((kb_Ho-1-phh)/kb_Sh+1):0, qw=(kb_Wo>phw)?((kb_Wo-1-phw)/kb_Sw+1):0, qsp=qd*qh*qw;\n"
         << "  const int qw_p=" << (use_wo_p4_trp ? "((qw+3)&~3)" : "qw") << ", qsp_p=" << (use_wo_p4_trp ? "(qd*qh*qw_p)" : "qsp") << ";\n"
         << "  const int M_sp=kb_N*(z_phase?qsp_p:SpOut);\n";
      for (int ax = 0; ax < 3; ++ax) {
        const char *nm = (ax == 0) ? "kd" : (ax == 1 ? "kh" : "kw"), *P = (ax == 0) ? "kb_Pd" : (ax == 1 ? "kb_Ph" : "kb_Pw");
        const char *D = (ax == 0) ? "kb_Dd" : (ax == 1 ? "kb_Dh" : "kb_Dw"), *S = (ax == 0) ? "kb_Sd" : (ax == 1 ? "kb_Sh" : "kb_Sw");
        const char *K = (ax == 0) ? "kb_Kd" : (ax == 1 ? "kb_Kh" : "kb_Kw"), *ph = (ax == 0) ? "phd" : (ax == 1 ? "phh" : "phw");
        os << "  int " << nm << "0=0, " << nm << "s=1, K_ph" << nm << "=" << K << ";\n"
           << "  if (z_phase) { " << nm << "0=" << K << "; " << nm << "s=" << S << "; int _r=((" << ph << "+" << P << ")%" << S << "+" << S << ")%" << S << ";\n"
           << "    for (int _k=0; _k<" << K << "&&_k<" << S << "; ++_k) if (((_k*" << D << ")%" << S << ")==_r) { if (" << nm << "0==" << K << ") " << nm << "0=_k; else { " << nm << "s=_k-" << nm << "0; break; } }\n"
           << "    K_ph" << nm << "=(" << nm << "0<" << K << ")?((" << K << "-1-" << nm << "0)/" << nm << "s+1):0; }\n";
      }
      os << "  const int K_kw=K_phkw, K_hw=K_phkh*K_phkw, K_dhw=K_phkd*K_hw, K_tot=Ci_g*K_dhw;\n";
      if (out_zeroed && !allow_bias && !has_arr_epi && conv_epi == "none")
        os << "  if (K_tot == 0) return;\n";
    } else {
      os << "  const int grp=0, ci_beg=0, M_sp=kb_N*SpOut, K_kw=kb_Kw, K_hw=kb_Kh*kb_Kw, K_dhw=kb_Kd*K_hw, K_tot=kb_Ci*K_dhw;\n";
    }
    if (!nhwc && !is_1x1 && use_k_fd)
      os << "  const kb_fastdiv fd_dhw=kb_mk_fd((uint32_t)K_dhw), fd_hw=kb_mk_fd((uint32_t)K_hw), fd_kw=kb_mk_fd((uint32_t)K_kw);\n";
    os << "  const int eff_co_lim=" << (nhwc?"kb_Co":"Co_g") << ", num_sp=(M_sp+BM_SP-1)/BM_SP, num_co=(eff_co_lim+BN_CO-1)/BN_CO;\n"
       << "  int pid_sp, pid_co; if (gridDim.y>1||gridDim.z>1){pid_sp=(int)blockIdx.x; pid_co=(int)blockIdx.y;"
       << ((!nhwc && !transposed) ? " if (z_bat && num_sp >= 32 && num_co > 1) pid_co = (pid_co + pid_sp * 3) % num_co;" : "")
       << "} else { const int pid_raw=(int)blockIdx.x, tpb_c=num_sp*num_co; if (pid_raw>=tpb_c) return;\n"
       << "    const int pid=" << (spec.xcd_count > 1 ? "tenon_xcd_remap(pid_raw, tpb_c)" : "pid_raw") << "; pid_sp=pid/num_co; pid_co=pid%num_co; }\n"
       << "  if (pid_sp>=num_sp || pid_co>=num_co) return;\n  const int sp0=pid_sp*BM_SP, co0=pid_co*BN_CO, co_rem=eff_co_lim-co0;\n";
    if (can_lds_y)
      os << "  __shared__ alignas(16) union { struct { float a[2][BK*SA_LD]; float b[2][BK*SB_LD]; } ab; float y[C_PASS_M * C_LD]; } kb_smem;\n"
         << "  auto &kb_ldsA = kb_smem.ab.a; auto &kb_ldsB = kb_smem.ab.b;\n";
    else
      os << "  __shared__ float kb_ldsA[2][BK*SA_LD], kb_ldsB[2][BK*SB_LD];\n";
    if (ch_min_lds_bytes > 0)
      os << "  __shared__ float ch_min_lds[" << wm << " * BM_SP];\n";
    if (use_mfma32_c)
      os << "  f32x16 kb_acc[TM32][TN32];\n  #pragma unroll\n  for (int i=0;i<TM32;++i)\n  #pragma unroll\n  for (int j=0;j<TN32;++j) kb_acc[i][j]=(f32x16){};\n";
    else
      os << "  f32x4 kb_acc[TM][TN];\n  #pragma unroll\n  for (int i=0;i<TM;++i)\n  #pragma unroll\n  for (int j=0;j<TN;++j) kb_acc[i][j]=(f32x4){0.0f,0.0f,0.0f,0.0f};\n";
    os << "  const int kb_tid=(int)threadIdx.x, kb_wid=kb_tid>>6, kb_lane=kb_tid&63, kb_wm=kb_wid/WN, kb_wn=kb_wid%WN, kb_lrc=kb_lane&15, kb_lk=kb_lane>>4, kb_lrc32=kb_lane&31, kb_lk32=kb_lane>>5;\n";
    std::string kws_e = packed_trpw ? find_dim_expr(params, ce, {"k_w_stride", "kw_stride"}, 0, true) : std::string();
    if (packed_trpw) {
      os << "  const int64_t K_w_st=(int64_t)(" << (kws_e.empty() ? "K_tot" : kws_e) << ");\n"
         << "  const bool fast_w = __builtin_amdgcn_readfirstlane(static_cast<int>((K_w_st & 3) == 0 && (reinterpret_cast<uintptr_t>(" << w_p << ") & 15) == 0));\n"
         << "  const float* __restrict__ w_base=" << w_p << "+((int64_t)(z_phase?(grp*s_prod+ph):grp)*Co_g+co0)*K_w_st;\n";
    } else if (!transposed) {
      os << "  const bool fast_w = __builtin_amdgcn_readfirstlane(static_cast<int>((K_tot & 3) == 0 && (reinterpret_cast<uintptr_t>(" << w_p << ") & 15) == 0));\n";
      if (!nhwc) os << "  const float* __restrict__ w_base=" << w_p << "+(int64_t)(grp*Co_g+co0)*K_tot;\n";
    }
    const bool k_maj_w = (!nhwc && sa_swz && !use_mfma32_c);
    if (is_1x1) os << "  const bool fast_x = ((SpOut & 3) == 0 && (reinterpret_cast<uintptr_t>(" << x_p << ") & 15) == 0);\n";
    if (!nhwc && !is_1x1) {
      os << "  const int64_t x_ch_st=" << (ndim==1?"(int64_t)kb_Wi":(ndim==2?"(int64_t)kb_Hi*kb_Wi":"(int64_t)kb_Di*kb_Hi*kb_Wi")) << ";\n";
      if (transposed) {
        os << "  const int di_off=z_phase?((phd+kb_Pd-kd0*kb_Dd)/kb_Sd):kb_Pd, hi_off=z_phase?((phh+kb_Ph-kh0*kb_Dh)/kb_Sh):kb_Ph, wi_off=z_phase?((phw+kb_Pw-kw0*kb_Dw)/kb_Sw):kb_Pw;\n"
           << "  const int di_st=z_phase?((K_phkd>1)?((kds*kb_Dd)/kb_Sd):0):kb_Dd, hi_st=z_phase?((K_phkh>1)?((khs*kb_Dh)/kb_Sh):0):kb_Dh, wi_st=z_phase?((K_phkw>1)?((kws*kb_Dw)/kb_Sw):0):kb_Dw;\n";
        if (!packed_trpw)
          os << "  const int64_t w_step=(int64_t)kb_Kd*kb_Kh*kb_Kw, w_ci_st=(int64_t)Co_g*w_step; const float* __restrict__ wp_base=" << w_p << "+(int64_t)co0*w_step;\n";
      }
    }
    if (!nhwc && is_1x1) os << "  const int64_t x_k_st=(int64_t)BK*SpOut;\n";

    std::string wlds = nhwc ? "kb_ldsB" : "kb_ldsA", wld = nhwc ? "SB_LD" : "SA_LD", w_swz = nhwc ? swz_b : swz_a;
    const bool salu_k = (n_mfma >= 64) && !(transposed && ndim == 3);
    auto emit_conv_init = [&](int fx_mode) {
      if (!nhwc && fx_mode == 1) {
        os << "      const int sp_c4=(kb_tid&((" << n_mfma << ">>2)-1))<<2, kl0=kb_tid/(" << n_mfma << ">>2), gsp4=sp0+sp_c4;\n"
           << "      const int bn4=z_bat?bn_off:(int)((uint32_t)gsp4/(uint32_t)SpOut), rsp4=z_bat?gsp4:(int)((uint32_t)gsp4%(uint32_t)SpOut);\n"
           << "      const float* __restrict__ xp_sp4=(gsp4<M_sp)?(" << x_p << "+((int64_t)bn4*kb_Ci+ci_beg)*(int64_t)SpOut+rsp4):nullptr;\n";
      } else if (!nhwc && (fx_mode == 2 || fx_mode == 3)) {
        const bool is_trp_fx = (fx_mode == 3);
        const char *sp_lim_e = is_trp_fx ? "eff_sp_n" : (use_wo_p4 ? "SpOut_p" : "SpOut");
        const char *h_lim_e = is_trp_fx ? "eff_h_n" : "kb_Ho";
        const char *w_lim_e = is_trp_fx ? "eff_w_n" : (use_wo_p4 ? "Wo_p" : "kb_Wo");
        os << "      const int sp_c4=(kb_tid&((" << n_mfma << ">>2)-1))<<2, kl0=kb_tid/(" << n_mfma << ">>2), gsp4=sp0+sp_c4;\n";
        if (is_trp_fx)
          os << "      const int eff_sp_n=z_phase?qsp_p:SpOut"
             << (ndim == 3 ? ", eff_d_n=z_phase?qd:kb_Do" : "")
             << (ndim >= 2 ? ", eff_h_n=z_phase?qh:kb_Ho" : "")
             << ", eff_w_n=z_phase?qw_p:kb_Wo;\n";
        os << "      const kb_fastdiv fd_sp=kb_mk_fd((uint32_t)" << sp_lim_e << ")"
           << (ndim >= 2 ? (", fd_wo=kb_mk_fd((uint32_t)" + std::string(w_lim_e) + ")") : "")
           << (ndim == 3 ? (", fd_howo=kb_mk_fd((uint32_t)(" + std::string(h_lim_e) + "*" + std::string(w_lim_e) + "))") : "") << ";\n"
           << "      int bn4=0, od4=0, oh4=0, ow4=0;\n"
           << "      if (gsp4<M_sp) {\n"
           << "        uint32_t ug4=(uint32_t)gsp4, bn4_u=z_bat?(uint32_t)bn_off:kb_fdiv(ug4, fd_sp), rsp4=z_bat?ug4:(ug4-bn4_u*(uint32_t)" << sp_lim_e << ");\n"
           << "        bn4=(int)bn4_u;\n";
        if (ndim == 1) os << "        ow4=(int)rsp4;\n";
        else if (ndim == 2) os << "        uint32_t oh_u=kb_fdiv(rsp4, fd_wo); oh4=(int)oh_u; ow4=(int)(rsp4-oh_u*(uint32_t)" << w_lim_e << ");\n";
        else os << "        uint32_t od_u=kb_fdiv(rsp4, fd_howo), r2=rsp4-od_u*(uint32_t)(" << h_lim_e << "*" << w_lim_e << "), oh_u=kb_fdiv(r2, fd_wo); od4=(int)od_u; oh4=(int)oh_u; ow4=(int)(r2-oh_u*(uint32_t)" << w_lim_e << ");\n";
        os << "      }\n"
           << (ndim == 3 ? (is_trp_fx ? "      const int d0_4=od4+di_off;\n" : "      const int d0_4=od4*kb_Sd-kb_Pd;\n") : "")
           << (ndim >= 2 ? (is_trp_fx ? "      const int h0_4=oh4+hi_off;\n" : "      const int h0_4=oh4*kb_Sh-kb_Ph;\n") : "")
           << (is_trp_fx ? "      const int w0_4=ow4+wi_off;\n" : "      const int w0_4=ow4-kb_Pw;\n")
           << "      const float* __restrict__ xp_base4=(gsp4<M_sp)?(" << x_p << "+((int64_t)bn4*kb_Ci+ci_beg)*x_ch_st):nullptr;\n"
           << "      const bool row_c4=(xp_base4!=nullptr && gsp4+3<M_sp && "
           << (is_trp_fx ? (use_wo_p4_trp ? "(z_phase || ow4+3<eff_w_n)" : "ow4+3<eff_w_n")
                         : (use_wo_p4 ? "1" : "ow4+3<kb_Wo")) << ");\n"
           << "      const bool wave_row_c4=__builtin_amdgcn_readfirstlane(static_cast<int>(__all(row_c4)));\n";
      } else if (!nhwc && !is_1x1) {
        os << "      const int sp_col=kb_tid&(BN-1), kg=kb_tid/BN, gsp=sp0+sp_col, sp_ok=(gsp<M_sp); int bn_i=0,od=0,oh=0,ow=0; if (sp_ok) {\n";
        if (transposed) {
          os << "        if (z_phase) { uint32_t ug=(uint32_t)gsp; bn_i=(int)(ug/(uint32_t)qsp); uint32_t rq=ug%(uint32_t)qsp;\n";
          if (ndim == 1) os << "          ow=(int)rq;\n";
          else if (ndim == 2) os << "          oh=(int)(rq/(uint32_t)qw); ow=(int)(rq%(uint32_t)qw);\n";
          else os << "          uint32_t qhw=(uint32_t)(qh*qw); od=(int)(rq/qhw); uint32_t rq2=rq%qhw; oh=(int)(rq2/(uint32_t)qw); ow=(int)(rq2%(uint32_t)qw);\n";
          os << "        } else {\n";
        }
        os << "          uint32_t ug=(uint32_t)gsp; bn_i=z_bat?bn_off:(int)(ug/(uint32_t)SpOut); uint32_t rsp=z_bat?ug:(ug%(uint32_t)SpOut);\n";
        if (ndim == 1) os << "          ow=(int)rsp;\n";
        else if (ndim == 2) os << "          oh=(int)(rsp/(uint32_t)kb_Wo); ow=(int)(rsp%(uint32_t)kb_Wo);\n";
        else os << "          uint32_t hw=(uint32_t)(kb_Ho*kb_Wo); od=(int)(rsp/hw); uint32_t r2=rsp%hw; oh=(int)(r2/(uint32_t)kb_Wo); ow=(int)(r2%(uint32_t)kb_Wo);\n";
        os << (transposed ? "        } }\n" : "      }\n");
        if (!transposed) os << "      const int d0=od*kb_Sd-kb_Pd, h0=oh*kb_Sh-kb_Ph, w0=ow*kb_Sw-kb_Pw;\n";
        os << "      const float* __restrict__ xp_base=sp_ok?(" << x_p << "+((int64_t)bn_i*kb_Ci+ci_beg)*x_ch_st):nullptr;\n";
      } else if (!nhwc && is_1x1) {
        os << "      const int sp_col=kb_tid&(BN-1), kg=kb_tid/BN, gsp=sp0+sp_col, bn_i=z_bat?bn_off:(int)((uint32_t)gsp/(uint32_t)SpOut), rsp=z_bat?gsp:(int)((uint32_t)gsp%(uint32_t)SpOut);\n"
           << "      const float* __restrict__ xp_sp=(gsp<M_sp)?(" << x_p << "+((int64_t)bn_i*kb_Ci+ci_beg)*(int64_t)SpOut+rsp):nullptr;\n";
      }
    };
    auto emit_conv_ld = [&](const std::string &kb, bool fw, int fx_mode) {
      if (fw && !nhwc) {
        const char *wr_s = packed_trpw ? "K_w_st" : "K_tot";
        auto emit_w_u4 = [&]() {
          os << "          int gk4=(" << kb << ")+kc4;\n"
             << "          if (fast_w) {\n"
             << "            pw4[it]=(lco<co_rem && gk4<K_tot)?*(const float4*)(w_base+(int64_t)lco*" << wr_s << "+gk4):make_float4(0,0,0,0);\n"
             << "          } else if (__builtin_amdgcn_readfirstlane(static_cast<int>((" << kb << ")+15<K_tot))) {\n"
             << "            float4 wv4=make_float4(0,0,0,0);\n"
             << "            if (lco<co_rem) { const kb_ufloat4 u=*(const kb_ufloat4*)(w_base+(int64_t)lco*" << wr_s << "+gk4); wv4=make_float4(u.x,u.y,u.z,u.w); }\n"
             << "            pw4[it]=wv4;\n"
             << "          } else {\n"
             << "            float4 wv4=make_float4(0,0,0,0);\n"
             << "            if (lco<co_rem && gk4<K_tot) {\n"
             << "              const float* __restrict__ wp_r=w_base+(int64_t)lco*" << wr_s << "+gk4;\n"
             << "              const int m1=(gk4+1<K_tot)?1:0, m2=(gk4+2<K_tot)?2:0, m3=(gk4+3<K_tot)?3:0;\n"
             << "              wv4=make_float4(wp_r[0],(gk4+1<K_tot)?wp_r[m1]:0.f,(gk4+2<K_tot)?wp_r[m2]:0.f,(gk4+3<K_tot)?wp_r[m3]:0.f);\n"
             << "            }\n"
             << "            pw4[it]=wv4;\n"
             << "          }\n";
        };
        if ((w_dim * 4) % bx) {
          os << "      #pragma unroll\n      for (int it=0; it<" << w_v4_it << "; ++it) { int e=kb_tid+it*" << bx << ";\n"
             << "        if (" << uniform_e_lt(w_dim * 4) << ") { int lco=e>>2, kc4=(e&3)<<2;\n";
          emit_w_u4();
          os << "        } }\n";
        } else {
          os << "      #pragma unroll\n      for (int it=0; it<" << w_v4_it << "; ++it) { int e=kb_tid+it*" << bx << ", lco=e>>2, kc4=(e&3)<<2;\n";
          emit_w_u4();
          os << "      }\n";
        }
      } else if (fw) {
        if ((w_dim * 4) % bx) {
          os << "      #pragma unroll\n      for (int it=0; it<" << w_v4_it << "; ++it) { int e=kb_tid+it*" << bx << ";\n"
             << "        if (" << uniform_e_lt(w_dim * 4) << ") { int gco_l=co0+(e>>2), gk=(" << kb << ")+((e&3)<<2);\n"
             << "          pw4[it]=(gco_l<eff_co_lim && gk<K_tot)?*(const float4*)(" << w_p << "+(int64_t)gco_l*K_tot+gk):make_float4(0,0,0,0); } }\n";
        } else {
          os << "      #pragma unroll\n      for (int it=0; it<" << w_v4_it << "; ++it) { int e=kb_tid+it*" << bx << ", gco_l=co0+(e>>2), gk=(" << kb << ")+((e&3)<<2);\n"
             << "        pw4[it]=(gco_l<eff_co_lim && gk<K_tot)?*(const float4*)(" << w_p << "+(int64_t)gco_l*K_tot+gk):make_float4(0,0,0,0); }\n";
        }
      } else if (packed_trpw) {
        os << "      #pragma unroll\n      for (int it=0; it<" << w_sc_it << "; ++it) { int e=kb_tid+it*" << bx << ", lco=e/BK, gk=(" << kb << ")+(e%BK);\n"
           << "        pws[it]=(" << (((w_dim*16)%bx)?(uniform_e_lt(w_dim*16)+" && "):"") << "lco<co_rem && gk<K_tot)?w_base[(int64_t)lco*K_w_st+gk]:0.0f; }\n";
      } else if (transposed) {
        os << "      { int gk_w=(" << kb << ")+(kb_tid&15); int64_t w_c_off=0;\n        if (gk_w<K_tot) {\n";
        emit_k_decomp("gk_w", "K_dhw", "K_hw", "K_kw");
        os << "          int ci=ci_beg+(int)cil" << (ndim==3?", kd=kd0+(int)K_dhw_i*kds":", kd=0") << (ndim>=2?", kh=kh0+(int)K_hw_i*khs":", kh=0") << ", kw=kw0+(int)K_kw_i*kws;\n"
           << "          w_c_off=(int64_t)ci*w_ci_st+(((int64_t)kd*kb_Kh+kh)*kb_Kw+kw); }\n"
           << "        #pragma unroll\n        for (int it=0; it<" << w_sc_it << "; ++it) { int e=kb_tid+it*" << bx << ", lco=e/BK;\n"
           << "          pws[it]=(" << (((w_dim*16)%bx)?(uniform_e_lt(w_dim*16)+" && "):"") << "lco<co_rem && gk_w<K_tot)?wp_base[w_c_off+(int64_t)lco*w_step]:0.0f; } }\n";
      } else {
        std::string wc = (((w_dim * 16) % bx) ? (uniform_e_lt(w_dim * 16) + " && ") : "") + "gco_l<eff_co_lim && gk<K_tot";
        std::string wr = w_p + "[(int64_t)(" + (nhwc ? "gco_l" : "grp*Co_g+gco_l") + ")*K_tot+gk]";
        os << "      #pragma unroll\n      for (int it=0; it<" << w_sc_it << "; ++it) { int e=kb_tid+it*" << bx << ", gco_l=co0+(e" << (nhwc?"%BN":"/BK") << "), gk=(" << kb << ")+(e" << (nhwc?"/BN":"%BK") << ");\n"
           << "        pws[it]=(" << wc << ")?" << wr << ":0.0f; }\n";
      }
      if (!nhwc && fx_mode == 1) {
        if ((n_mfma * 4) % bx) {
          os << "      #pragma unroll\n      for (int it=0; it<" << x_v4_it << "; ++it) { int e=kb_tid+it*" << bx << ";\n"
             << "        if (" << uniform_e_lt(n_mfma * 4) << ") { int kl=kl0+it*" << (bx / (n_mfma >> 2)) << ", gk=(" << kb << ")+kl;\n"
             << "          px4[it]=(xp_sp4 && gk<K_tot)?*(const float4*)(xp_sp4+(int64_t)gk*SpOut):make_float4(0,0,0,0); } }\n";
        } else {
          os << "      #pragma unroll\n      for (int it=0; it<" << x_v4_it << "; ++it) {\n"
             << "        int kl=kl0+it*" << (bx / (n_mfma >> 2)) << ", gk=(" << kb << ")+kl; px4[it]=(xp_sp4 && gk<K_tot)?*(const float4*)(xp_sp4+(int64_t)gk*SpOut):make_float4(0,0,0,0); }\n";
        }
      } else if (!nhwc && (fx_mode == 2 || fx_mode == 3)) {
        const bool is_trp_fx = (fx_mode == 3);
        const char *d_lim_e = is_trp_fx ? "eff_d_n" : "kb_Do";
        const char *h_lim_e = is_trp_fx ? "eff_h_n" : "kb_Ho";
        const char *w_lim_e = is_trp_fx ? "eff_w_n" : (use_wo_p4 ? "Wo_p" : "kb_Wo");
        if ((n_mfma * 4) % bx) {
          os << "      #pragma unroll\n      for (int it=0; it<" << x_v4_it << "; ++it) { int e=kb_tid+it*" << bx << ";\n"
             << "        if (" << uniform_e_lt(n_mfma * 4) << ") { int kl=kl0+it*" << (bx / (n_mfma >> 2)) << ", gk=(" << kb << ")+kl; float4 xv4=make_float4(0,0,0,0);\n";
        } else {
          os << "      #pragma unroll\n      for (int it=0; it<" << x_v4_it << "; ++it) { int kl=kl0+it*" << (bx / (n_mfma >> 2)) << ", gk=(" << kb << ")+kl; float4 xv4=make_float4(0,0,0,0);\n";
        }
        auto emit_row_u4_clamped = [&](const char *ind, bool mask_ow) {
          std::string ow_lim = is_trp_fx ? "qw" : "kb_Wo";
          auto g = [&](int s) -> std::string {
            std::string c = "(unsigned)(wi4+" + std::to_string(s) + ")<(unsigned)kb_Wi";
            if (!mask_ow) return c;
            return "(ow4+" + std::to_string(s) + "<" + ow_lim + " && " + c + ")";
          };
          os << ind << "if (__builtin_amdgcn_readfirstlane(static_cast<int>(kb_Wi>=4))) {\n"
             << ind << "  const int wi_cl=(wi4<0)?0:((wi4>kb_Wi-4)?(kb_Wi-4):wi4);\n"
             << ind << "  const kb_ufloat4 u=*(const kb_ufloat4*)(xr+wi_cl);\n"
             << ind << "  const int dw=wi4-wi_cl;\n"
             << ind << "  const float v0=(dw<=0)?u.x:((dw==1)?u.y:((dw==2)?u.z:u.w));\n"
             << ind << "  const float v1=(dw+1<=0)?u.x:((dw+1==1)?u.y:((dw+1==2)?u.z:u.w));\n"
             << ind << "  const float v2=(dw+2<=0)?u.x:((dw+2==1)?u.y:((dw+2==2)?u.z:u.w));\n"
             << ind << "  const float v3=(dw+3<=0)?u.x:((dw+3==1)?u.y:((dw+3==2)?u.z:u.w));\n"
             << ind << "  xv4=make_float4(" << g(0) << "?v0:0.f, " << g(1) << "?v1:0.f, " << g(2) << "?v2:0.f, " << g(3) << "?v3:0.f);\n"
             << ind << "} else {\n"
             << ind << "  const int c0=(wi4<0)?0:((wi4>=kb_Wi)?(kb_Wi-1):wi4);\n"
             << ind << "  const int c1=(wi4+1<0)?0:((wi4+1>=kb_Wi)?(kb_Wi-1):(wi4+1));\n"
             << ind << "  const int c2=(wi4+2<0)?0:((wi4+2>=kb_Wi)?(kb_Wi-1):(wi4+2));\n"
             << ind << "  const int c3=(wi4+3<0)?0:((wi4+3>=kb_Wi)?(kb_Wi-1):(wi4+3));\n"
             << ind << "  xv4=make_float4(" << g(0) << "?xr[c0]:0.f, " << g(1) << "?xr[c1]:0.f, " << g(2) << "?xr[c2]:0.f, " << g(3) << "?xr[c3]:0.f);\n"
             << ind << "}\n";
        };
        os << "        if (wave_row_c4) {\n"
           << "          if (gk<K_tot) {\n";
        emit_k_decomp("gk", "K_dhw", "K_hw", "K_kw");
        os << "            "
           << (ndim == 3 ? (is_trp_fx ? "int d_i=d0_4-(int)K_dhw_i*di_st, h_i=h0_4-(int)K_hw_i*hi_st, wi4=w0_4-(int)K_kw_i*wi_st;\n"
                                      : "int d_i=d0_4+(int)K_dhw_i*kb_Dd, h_i=h0_4+(int)K_hw_i*kb_Dh, wi4=w0_4+(int)K_kw_i*kb_Dw;\n")
                         : (ndim == 2 ? (is_trp_fx ? "int h_i=h0_4-(int)K_hw_i*hi_st, wi4=w0_4-(int)K_kw_i*wi_st;\n"
                                                    : "int h_i=h0_4+(int)K_hw_i*kb_Dh, wi4=w0_4+(int)K_kw_i*kb_Dw;\n")
                                      : (is_trp_fx ? "int wi4=w0_4-(int)K_kw_i*wi_st;\n"
                                                   : "int wi4=w0_4+(int)K_kw_i*kb_Dw;\n")))
           << "            if (" << (ndim == 3 ? "(unsigned)d_i<(unsigned)kb_Di && " : "") << (ndim >= 2 ? "(unsigned)h_i<(unsigned)kb_Hi" : "1") << ") {\n"
           << "              const float* __restrict__ xr=xp_base4+" << emit_x_rel("cil", "d_i", "h_i", "0") << ";\n"
           << "              if (__builtin_amdgcn_readfirstlane(static_cast<int>(__all(wi4>=0 && wi4+3<kb_Wi)))) {\n"
           << "                const kb_ufloat4 u=*(const kb_ufloat4*)(xr+wi4); xv4=make_float4(u.x,u.y,u.z,u.w);\n"
           << "              } else {\n";
        emit_row_u4_clamped("                ", false);
        os << "              }\n"
           << "            }\n"
           << "          }\n"
           << "        } else {\n";
        if ((!is_trp_fx && use_wo_p4) || (is_trp_fx && use_wo_p4_trp)) {
          if (is_trp_fx) os << "          if (z_phase && xp_base4 && gk<K_tot) {\n";
          else os << "          if (xp_base4 && gk<K_tot) {\n";
          emit_k_decomp("gk", "K_dhw", "K_hw", "K_kw");
          os << "            "
             << (ndim == 3 ? (is_trp_fx ? "int d_i=d0_4-(int)K_dhw_i*di_st, h_i=h0_4-(int)K_hw_i*hi_st, wi4=w0_4-(int)K_kw_i*wi_st;\n"
                                        : "int d_i=d0_4+(int)K_dhw_i*kb_Dd, h_i=h0_4+(int)K_hw_i*kb_Dh, wi4=w0_4+(int)K_kw_i*kb_Dw;\n")
                           : (ndim == 2 ? (is_trp_fx ? "int h_i=h0_4-(int)K_hw_i*hi_st, wi4=w0_4-(int)K_kw_i*wi_st;\n"
                                                      : "int h_i=h0_4+(int)K_hw_i*kb_Dh, wi4=w0_4+(int)K_kw_i*kb_Dw;\n")
                                        : (is_trp_fx ? "int wi4=w0_4-(int)K_kw_i*wi_st;\n"
                                                     : "int wi4=w0_4+(int)K_kw_i*kb_Dw;\n")))
             << "            if (" << (ndim == 3 ? "(unsigned)d_i<(unsigned)kb_Di && " : "") << (ndim >= 2 ? "(unsigned)h_i<(unsigned)kb_Hi" : "1") << ") {\n"
             << "              const float* __restrict__ xr=xp_base4+" << emit_x_rel("cil", "d_i", "h_i", "0") << ";\n";
          emit_row_u4_clamped("              ", true);
          os << "            }\n"
             << "          }\n";
          if (is_trp_fx) {
            os << "          if (!z_phase && xp_base4 && gk<K_tot) {\n";
            emit_k_decomp("gk", "K_dhw", "K_hw", "K_kw");
            os << "            int bn_s=bn4, od_s=od4, oh_s=oh4, ow_s=ow4; float vf[4]={0.0f,0.0f,0.0f,0.0f};\n"
               << "            #pragma unroll\n"
               << "            for (int s=0; s<4; ++s) {\n"
               << (std::string("              int ") + (ndim==3?"di_s=od_s+di_off-(int)K_dhw_i*di_st, ":"") + (ndim>=2?"hi_s=oh_s+hi_off-(int)K_hw_i*hi_st, ":"") + "wi_s=ow_s+wi_off-(int)K_kw_i*wi_st;\n")
               << "              if (gsp4+s<M_sp && " << (ndim==3?"(unsigned)di_s<(unsigned)kb_Di && ":"") << (ndim>=2?"(unsigned)hi_s<(unsigned)kb_Hi && ":"") << "(unsigned)wi_s<(unsigned)kb_Wi)\n"
               << "                vf[s]=" << x_p << "[" << emit_x_idx("bn_s", "(ci_beg+(int)cil)", "di_s", "hi_s", "wi_s") << "];\n"
               << "              if (s<3) {\n"
               << "                bool cw=(++ow_s==" << w_lim_e << "); ow_s=cw?0:ow_s;\n"
               << (ndim == 1 ? "                bn_s+=cw;\n"
                             : (ndim == 2 ? ("                oh_s+=cw; bool ch=(oh_s==" + std::string(h_lim_e) + "); oh_s=ch?0:oh_s; bn_s+=ch;\n")
                                          : ("                oh_s+=cw; bool ch=(oh_s==" + std::string(h_lim_e) + "); oh_s=ch?0:oh_s; od_s+=ch; bool cd=(od_s==" + std::string(d_lim_e) + "); od_s=cd?0:od_s; bn_s+=cd;\n")))
               << "              }\n            }\n"
               << "            xv4=make_float4(vf[0],vf[1],vf[2],vf[3]);\n          }\n";
          }
        } else {
          os << "          if (xp_base4 && gk<K_tot) {\n";
          emit_k_decomp("gk", "K_dhw", "K_hw", "K_kw");
          os << "            int bn_s=bn4, od_s=od4, oh_s=oh4, ow_s=ow4; float vf[4]={0.0f,0.0f,0.0f,0.0f};\n"
             << "            #pragma unroll\n"
             << "            for (int s=0; s<4; ++s) {\n"
             << (is_trp_fx
                   ? (std::string("              int ") + (ndim==3?"di_s=od_s+di_off-(int)K_dhw_i*di_st, ":"") + (ndim>=2?"hi_s=oh_s+hi_off-(int)K_hw_i*hi_st, ":"") + "wi_s=ow_s+wi_off-(int)K_kw_i*wi_st;\n")
                   : (std::string("              int ") + (ndim==3?"di_s=od_s*kb_Sd-kb_Pd+(int)K_dhw_i*kb_Dd, ":"") + (ndim>=2?"hi_s=oh_s*kb_Sh-kb_Ph+(int)K_hw_i*kb_Dh, ":"") + "wi_s=ow_s-kb_Pw+(int)K_kw_i*kb_Dw;\n"))
             << "              if (gsp4+s<M_sp && " << (ndim==3?"(unsigned)di_s<(unsigned)kb_Di && ":"") << (ndim>=2?"(unsigned)hi_s<(unsigned)kb_Hi && ":"") << "(unsigned)wi_s<(unsigned)kb_Wi)\n"
             << "                vf[s]=" << x_p << "[" << emit_x_idx("bn_s", "(ci_beg+(int)cil)", "di_s", "hi_s", "wi_s") << "];\n"
             << "              if (s<3) {\n"
             << "                bool cw=(++ow_s==" << w_lim_e << "); ow_s=cw?0:ow_s;\n"
             << (ndim == 1 ? "                bn_s+=cw;\n"
                           : (ndim == 2 ? ("                oh_s+=cw; bool ch=(oh_s==" + std::string(h_lim_e) + "); oh_s=ch?0:oh_s; bn_s+=ch;\n")
                                        : ("                oh_s+=cw; bool ch=(oh_s==" + std::string(h_lim_e) + "); oh_s=ch?0:oh_s; od_s+=ch; bool cd=(od_s==" + std::string(d_lim_e) + "); od_s=cd?0:od_s; bn_s+=cd;\n")))
             << "              }\n"
             << "            }\n"
             << "            xv4=make_float4(vf[0],vf[1],vf[2],vf[3]);\n"
             << "          }\n";
        }
        os << "        }\n"
           << (((n_mfma * 4) % bx) ? "        px4[it]=xv4; } }\n" : "        px4[it]=xv4; }\n");
      } else if (!nhwc && is_1x1) {
        os << "      #pragma unroll\n      for (int it=0; it<" << x_it << "; ++it) { int gk=(" << kb << ")+kg+it*" << (bx/n_mfma) << "; px[it]=(xp_sp && gk<K_tot)?xp_sp[(int64_t)gk*SpOut]:0.0f; }\n";
      } else if (!nhwc) {
        std::string gk_rhs = "(" + kb + ")+kg+it*" + std::to_string(bx / n_mfma);
        os << "      #pragma unroll\n      for (int it=0; it<" << x_it << "; ++it) { int gk=" << (salu_k ? ("__builtin_amdgcn_readfirstlane(" + gk_rhs + ")") : gk_rhs)
           << "; float val=0.0f;\n        if (" << (salu_k ? "gk<K_tot" : "sp_ok && gk<K_tot") << ") {\n";
        emit_k_decomp("gk", "K_dhw", "K_hw", "K_kw");
        if (salu_k) os << "          if (sp_ok) {\n";
        if (transposed) {
          os << "          if (z_phase || s_prod==1) { int " << (ndim==3?"di=od+di_off-(int)K_dhw_i*di_st, ":"") << (ndim>=2?"hi=oh+hi_off-(int)K_hw_i*hi_st, ":"") << "wi=ow+wi_off-(int)K_kw_i*wi_st;\n"
             << "            val=(" << (ndim==3?"(unsigned)di<(unsigned)kb_Di && ":"") << (ndim>=2?"(unsigned)hi<(unsigned)kb_Hi && ":"") << "(unsigned)wi<(unsigned)kb_Wi)?xp_base[" << emit_x_rel("cil","di","hi","wi") << "]:0.0f;\n"
             << "          } else { int " << (ndim==3?"td=od+kb_Pd-(kd0+(int)K_dhw_i*kds)*kb_Dd, ":"") << (ndim>=2?"th=oh+kb_Ph-(kh0+(int)K_hw_i*khs)*kb_Dh, ":"") << "tw=ow+kb_Pw-(kw0+(int)K_kw_i*kws)*kb_Dw;\n"
             << "            if (" << (ndim==3?"td>=0 && ":"") << (ndim>=2?"th>=0 && ":"") << "tw>=0 && " << (ndim==3?"td%kb_Sd==0 && ":"") << (ndim>=2?"th%kb_Sh==0 && ":"") << "tw%kb_Sw==0) {\n"
             << "              int " << (ndim==3?"di=(int)((uint32_t)td/(uint32_t)kb_Sd), ":"") << (ndim>=2?"hi=(int)((uint32_t)th/(uint32_t)kb_Sh), ":"") << "wi=(int)((uint32_t)tw/(uint32_t)kb_Sw);\n"
             << "              val=(" << (ndim==3?"(unsigned)di<(unsigned)kb_Di && ":"") << (ndim>=2?"(unsigned)hi<(unsigned)kb_Hi && ":"") << "(unsigned)wi<(unsigned)kb_Wi)?xp_base[" << emit_x_rel("cil","di","hi","wi") << "]:0.0f; } }\n";
        } else {
          os << "          int " << (ndim==3?"di=d0+(int)K_dhw_i*kb_Dd, ":"") << (ndim>=2?"hi=h0+(int)K_hw_i*kb_Dh, ":"") << "wi=w0+(int)K_kw_i*kb_Dw;\n"
             << "          val=(" << (ndim==3?"(unsigned)di<(unsigned)kb_Di && ":"") << (ndim>=2?"(unsigned)hi<(unsigned)kb_Hi && ":"") << "(unsigned)wi<(unsigned)kb_Wi)?xp_base[" << emit_x_rel("cil","di","hi","wi") << "]:0.0f;\n";
        }
        if (salu_k) os << "          }\n";
        os << "        } px[it]=val; }\n";
      } else {
        os << "      #pragma unroll\n      for (int it=0; it<" << x_it << "; ++it) { int e=kb_tid+it*" << bx << ", gsp=sp0+(e/BK), gk=(" << kb << ")+(e%BK); float val=0.0f;\n"
           << "        if (gsp<M_sp && gk<K_tot) { uint32_t uq=(uint32_t)gsp, ug=(uint32_t)gk; int bn_i=(int)(uq/(uint32_t)SpOut), rsp=(int)(uq%(uint32_t)SpOut), od=rsp/(kb_Ho*kb_Wo), r2=rsp%(kb_Ho*kb_Wo), oh=r2/kb_Wo, ow=r2%kb_Wo;\n"
           << "          int ci=(int)(ug%(uint32_t)kb_Ci), rk=(int)(ug/(uint32_t)kb_Ci), kw=rk%K_kw, rk2=rk/K_kw, kh=rk2%kb_Kh, kd=rk2/kb_Kh;\n"
           << "          int di=od*kb_Sd-kb_Pd+kd*kb_Dd, hi=oh*kb_Sh-kb_Ph+kh*kb_Dh, wi=ow*kb_Sw-kb_Pw+kw*kb_Dw;\n"
           << "          if ((unsigned)di<(unsigned)kb_Di && (unsigned)hi<(unsigned)kb_Hi && (unsigned)wi<(unsigned)kb_Wi) val=" << x_p << "[((((int64_t)bn_i*kb_Di+di)*kb_Hi+hi)*kb_Wi+wi)*(int64_t)kb_Ci+ci]; }\n        px[it]=val; }\n";
      }
    };
    auto emit_conv_st = [&](const std::string &buf, bool fw, int fx_mode) {
      if (fw) {
        if (k_maj_w)
          os << "      #pragma unroll\n      for (int it=0; it<" << w_v4_it << "; ++it) { int e=kb_tid+it*" << bx << "; " << (((w_dim*4)%bx)?("if ("+uniform_e_lt(w_dim*4)+") "):"") << "{ int r=e>>2, c4=(e&3)<<2;\n"
             << "        *(float4*)(&kb_ldsA[" << buf << "][kb_lds_kmaj(r,c4,16)])=pw4[it]; } }\n";
        else
          os << "      #pragma unroll\n      for (int it=0; it<" << w_v4_it << "; ++it) { int e=kb_tid+it*" << bx << "; " << (((w_dim*4)%bx)?("if ("+uniform_e_lt(w_dim*4)+") "):"") << "{ int r=e>>2, c4=(e&3)<<2;\n"
             << "        " << wlds << "[" << buf << "][(c4+0)*" << wld << "+" << w_swz << "(c4+0,r)]=pw4[it].x; " << wlds << "[" << buf << "][(c4+1)*" << wld << "+" << w_swz << "(c4+1,r)]=pw4[it].y;\n"
             << "        " << wlds << "[" << buf << "][(c4+2)*" << wld << "+" << w_swz << "(c4+2,r)]=pw4[it].z; " << wlds << "[" << buf << "][(c4+3)*" << wld << "+" << w_swz << "(c4+3,r)]=pw4[it].w; } }\n";
      } else
        os << "      #pragma unroll\n      for (int it=0; it<" << w_sc_it << "; ++it) { int e=kb_tid+it*" << bx << "; " << (((w_dim*16)%bx)?("if ("+uniform_e_lt(w_dim*16)+") "):"")
           << wlds << "[" << buf << "][(e" << (nhwc?"/BN":"%BK") << ")*" << wld << "+" << w_swz << "(e" << (nhwc?"/BN":"%BK") << ",e" << (nhwc?"%BN":"/BK") << ")]=pws[it]; }\n";
      if (!nhwc && fx_mode != 0)
        os << "      #pragma unroll\n      for (int it=0; it<" << x_v4_it << "; ++it) { int e=kb_tid+it*" << bx << "; " << (((n_mfma*4)%bx)?("if ("+uniform_e_lt(n_mfma*4)+") "):"") << "{\n"
           << "        int kl=e/(" << n_mfma << ">>2), sp_c4=(e%(" << n_mfma << ">>2))<<2; *(float4*)(&kb_ldsB[" << buf << "][kl*SB_LD+" << swz_b << "(kl,sp_c4)])=px4[it]; } }\n";
      else if (!nhwc) os << "      #pragma unroll\n      for (int it=0; it<" << x_it << "; ++it) { int kl=kg+it*" << (bx/n_mfma) << "; kb_ldsB[" << buf << "][kl*SB_LD+" << swz_b << "(kl,sp_col)]=px[it]; }\n";
      else os << "      #pragma unroll\n      for (int it=0; it<" << x_it << "; ++it) { int e=kb_tid+it*" << bx << "; kb_ldsA[" << buf << "][(e%BK)*SA_LD+" << swz_a << "(e%BK,e/BK)]=px[it]; }\n";
    };
    auto emit_conv_mfma = [&](const std::string &buf_e, bool fw, bool in_loop = false) {
      if (use_mfma32_c) emit_mfma_k2_32x32_compute(os, buf_e, swz_a, swz_b, 8, "SA_LD", "SB_LD", false, tm32 * tn32, in_loop && is_cdna3);
      else emit_mfma_k4_compute(os, buf_e, swz_a, swz_b, 4, k_maj_w && fw, false, tm * tn, in_loop && is_cdna3, is_cdna3 && (tm * tn <= 8));
    };
    auto emit_conv_k_loop = [&](bool fw, int fx_mode) {
      os << (fw ? ("      float4 pw4[" + std::to_string(w_v4_it) + "] = {};\n") : ("      float pws[" + std::to_string(w_sc_it) + "];\n"))
         << ((fx_mode != 0) ? ("      float4 px4[" + std::to_string(x_v4_it) + "] = {};\n") : ("      float px[" + std::to_string(x_it) + "];\n")) << "      int buf=0;\n";
      emit_conv_init(fx_mode); emit_conv_ld("0", fw, fx_mode); emit_conv_st("0", fw, fx_mode);
      os << "      __syncthreads();\n      for (int kt=0; kt+BK<K_tot; kt+=BK) {\n";
      emit_conv_ld("kt+BK", fw, fx_mode);
      if (!is_cdna3) os << "        __builtin_amdgcn_sched_barrier(0);\n";
      emit_conv_mfma("buf", fw, true);
      if (!is_cdna3) os << "        __builtin_amdgcn_sched_barrier(0);\n";
      emit_conv_st("buf^1", fw, fx_mode);
      os << "        __syncthreads(); buf^=1; }\n";
      emit_conv_mfma("buf", fw, false);
    };
    os << "  if (K_tot > 0) {\n";
    if (!nhwc) {
      if (transposed && packed_trpw) {
        if (ndim <= 2 && n_mfma >= 64) {
          os << "    {\n"; emit_conv_k_loop(true, 3); os << "    }\n";
        } else {
          os << "    {\n"; emit_conv_k_loop(true, 0); os << "    }\n";
        }
      } else if (transposed) {
        if (ndim <= 2 && n_mfma >= 64) {
          os << "    const bool trp_vecx = __builtin_amdgcn_readfirstlane(static_cast<int>(z_phase || s_prod == 1));\n"
             << "    if (__builtin_amdgcn_readfirstlane(static_cast<int>(trp_vecx))) {\n"; emit_conv_k_loop(false, 3);
          os << "    } else {\n"; emit_conv_k_loop(false, 0); os << "    }\n";
        } else {
          os << "    {\n"; emit_conv_k_loop(false, 0); os << "    }\n";
        }
      } else if (is_1x1) {
        os << "    if (__builtin_amdgcn_readfirstlane(static_cast<int>(fast_x))) {\n"; emit_conv_k_loop(true, 1);
        os << "    } else {\n"; emit_conv_k_loop(true, 0); os << "    }\n";
      } else if (n_mfma >= 64) {
        os << "    const bool s1_vecx = __builtin_amdgcn_readfirstlane(static_cast<int>(kb_Sw == 1));\n"
           << "    if (__builtin_amdgcn_readfirstlane(static_cast<int>(s1_vecx))) {\n"; emit_conv_k_loop(true, 2);
        os << "    } else {\n"; emit_conv_k_loop(true, 0); os << "    }\n";
      } else {
        os << "    {\n"; emit_conv_k_loop(true, 0); os << "    }\n";
      }
    } else {
      os << "    if (__builtin_amdgcn_readfirstlane(static_cast<int>(fast_w))) {\n"; emit_conv_k_loop(true, 0); os << "    } else {\n"; emit_conv_k_loop(false, 0); os << "    }\n";
    }
    os << "  }\n";

    auto emit_res_idx = [&](const char *bn_v, const char *sp_v) {
      if (transposed) {
        os << "    int " << bn_v << "=0, " << sp_v << "=0; if (c_sp<M_sp){ uint32_t uq=(uint32_t)c_sp; " << bn_v << "=(int)(uq/(uint32_t)(z_phase?qsp:SpOut)); uint32_t rq=uq%(uint32_t)(z_phase?qsp:SpOut);\n";
        if (ndim == 1) os << "      " << sp_v << "=z_phase?((int)rq*kb_Sw+phw):(int)rq;\n";
        else if (ndim == 2) os << "      " << sp_v << "=z_phase?(((int)(rq/(uint32_t)qw)*kb_Sh+phh)*kb_Wo+((int)(rq%(uint32_t)qw)*kb_Sw+phw)):(int)rq;\n";
        else os << "      if (z_phase){uint32_t qhw=(uint32_t)(qh*qw); int wod=(int)(rq/qhw)*kb_Sd+phd; uint32_t r2=rq%qhw; " << sp_v << "=(wod*kb_Ho+((int)(r2/(uint32_t)qw)*kb_Sh+phh))*kb_Wo+((int)(r2%(uint32_t)qw)*kb_Sw+phw);}else " << sp_v << "=(int)rq;\n";
        os << "    }\n";
      } else {
        os << "    int " << bn_v << "=0, " << sp_v << "=0; if (c_sp<M_sp){ " << bn_v << "=z_bat?bn_off:(int)((uint32_t)c_sp/(uint32_t)SpOut); " << sp_v << "=z_bat?c_sp:(int)((uint32_t)c_sp%(uint32_t)SpOut); }\n";
      }
    };
    auto emit_w_idx_scalar = [&]() {
      if (transposed) {
        os << "        int w_bn=0, w_rsp=0, w_ow_q=0; if (z_phase) { uint32_t uq=(uint32_t)c_sp; w_bn=(int)(uq/(uint32_t)qsp_p); uint32_t rq=uq%(uint32_t)qsp_p;\n";
        if (ndim == 1) os << "          w_ow_q=(int)rq; w_rsp=w_ow_q*kb_Sw+phw;\n";
        else if (ndim == 2) os << "          int woh=(int)(rq/(uint32_t)qw_p)*kb_Sh+phh; w_ow_q=(int)(rq%(uint32_t)qw_p); int wow=w_ow_q*kb_Sw+phw; w_rsp=woh*kb_Wo+wow;\n";
        else os << "          uint32_t qhw=(uint32_t)(qh*qw_p); int wod=(int)(rq/qhw)*kb_Sd+phd; uint32_t r2=rq%qhw; int woh=(int)(r2/(uint32_t)qw_p)*kb_Sh+phh; w_ow_q=(int)(r2%(uint32_t)qw_p); int wow=w_ow_q*kb_Sw+phw; w_rsp=(wod*kb_Ho+woh)*kb_Wo+wow;\n";
        os << "        } else { uint32_t uq=(uint32_t)c_sp; w_bn=(int)(uq/(uint32_t)SpOut); w_rsp=(int)(uq%(uint32_t)SpOut); }\n";
      } else {
        if (use_wo_p4) {
          os << "        int w_bn=z_bat?bn_off:(int)((uint32_t)c_sp/(uint32_t)SpOut_p), w_rsp_p=z_bat?c_sp:(int)((uint32_t)c_sp%(uint32_t)SpOut_p);\n"
             << "        int w_oh=(int)((uint32_t)w_rsp_p/(uint32_t)Wo_p), w_ow=(int)((uint32_t)w_rsp_p%(uint32_t)Wo_p), w_rsp=w_oh*kb_Wo+w_ow;\n";
        } else {
          os << "        const int w_ow=0;\n"
             << "        int w_bn=z_bat?bn_off:(int)((uint32_t)c_sp/(uint32_t)SpOut), w_rsp=z_bat?c_sp:(int)((uint32_t)c_sp%(uint32_t)SpOut);\n";
        }
      }
    };

    if (!nhwc && use_mfma32_c) {
      if (has_arr_epi) {
        os << "  #pragma unroll\n  for (int j=0; j<TN32; ++j) {\n    const int c_sp=sp0+(kb_wn*TN32+j)*32+kb_lrc32;\n";
        if (has_res) { emit_res_idx("r_bn", "r_sp"); os << "    if (c_sp<M_sp) {\n"; }
        os << "      #pragma unroll\n      for (int i=0; i<TM32; ++i)\n      #pragma unroll\n      for (int g=0; g<4; ++g) {\n        const int c_col=co0+(kb_wm*TM32+i)*32+g*8+kb_lk32*4;\n";
        for (int r = 0; r < 4; ++r) {
          std::string ch = "grp*Co_g+c_col+" + std::to_string(r);
          std::string ri = has_res ? ("((int64_t)r_bn*kb_Co+" + ch + ")*(int64_t)SpOut+r_sp") : "";
          os << "        if (c_col+" << r << "<Co_g) { float v=kb_acc[i][j][g*4+" << r << "], _rs0=0.0f, _rs1=0.0f;\n";
          emit_tenon_epi_dag(os, entry, params, "v", ch, ri);
          os << "          kb_acc[i][j][g*4+" << r << "]=v; }\n";
        }
        os << "      }\n";
        if (has_res) os << "    }\n";
        os << "  }\n";
      } else if (allow_bias || conv_epi != "none") {
        os << "  #pragma unroll\n  for (int i=0; i<TM32; ++i)\n  #pragma unroll\n  for (int g=0; g<4; ++g) {\n    const int c_col=co0+(kb_wm*TM32+i)*32+g*8+kb_lk32*4;\n";
        if (allow_bias) for (int r = 0; r < 4; ++r)
          os << "    const float _bv" << r << "=(c_col+" << r << "<Co_g && (" << (hb_s.empty()?"1":hb_s) << ") && " << bias_p << ")?" << bias_p << "[grp*Co_g+c_col+" << r << "]:0.0f;\n";
        os << "    #pragma unroll\n    for (int j=0; j<TN32; ++j) {\n";
        for (int r = 0; r < 4; ++r) { os << "      float v" << r << "=kb_acc[i][j][g*4+" << r << "];\n"; emit_f32_epi_chain(os, conv_epi, "v" + std::to_string(r), allow_bias ? ("_bv" + std::to_string(r)) : ""); }
        os << "      kb_acc[i][j][g*4+0]=v0; kb_acc[i][j][g*4+1]=v1; kb_acc[i][j][g*4+2]=v2; kb_acc[i][j][g*4+3]=v3; }\n  }\n";
      }
      if (conv_reduce_epi == "conv_gap") {
        os << "  const float inv_sp = 1.0f / (float)SpOut;\n"
           << "  const int b0_gap = z_bat ? bn_off : (int)((uint32_t)sp0 / (uint32_t)SpOut);\n"
           << "  const int sp_last = (sp0 + BM_SP - 1 < M_sp) ? (sp0 + BM_SP - 1) : (M_sp - 1);\n"
           << "  const int b1_gap = z_bat ? bn_off : (int)((uint32_t)sp_last / (uint32_t)SpOut);\n"
           << "  if (__builtin_amdgcn_readfirstlane(static_cast<int>(b0_gap == b1_gap))) {\n"
           << "    #pragma unroll\n    for (int i=0;i<TM32;++i)\n    #pragma unroll\n    for (int g=0;g<4;++g)\n    #pragma unroll\n    for (int r=0;r<4;++r) {\n"
           << "      const int c_col=co0+(kb_wm*TM32+i)*32+g*8+kb_lk32*4+r; float psum=0.0f;\n"
           << "      #pragma unroll\n      for (int j=0;j<TN32;++j) { const int c_sp=sp0+(kb_wn*TN32+j)*32+kb_lrc32; if (c_sp<M_sp) psum+=kb_acc[i][j][g*4+r]; }\n"
           << "      for (int off=1;off<=16;off<<=1) psum+=__shfl_xor(psum,off,64);\n"
           << "      if (kb_lrc32==0 && c_col<Co_g) atomicAdd(" << y_p << "+((int64_t)b0_gap*kb_Co+grp*Co_g+c_col), psum*inv_sp);\n"
           << "    }\n  } else {\n"
           << "    #pragma unroll\n    for (int j=0;j<TN32;++j) { const int c_sp=sp0+(kb_wn*TN32+j)*32+kb_lrc32;\n"
           << "      if (c_sp<M_sp) { const int r_bn=(int)((uint32_t)c_sp/(uint32_t)SpOut);\n"
           << "        #pragma unroll\n        for (int i=0;i<TM32;++i)\n        #pragma unroll\n        for (int g=0;g<4;++g)\n        #pragma unroll\n        for (int r=0;r<4;++r) { const int c_col=co0+(kb_wm*TM32+i)*32+g*8+kb_lk32*4+r;\n"
           << "          if (c_col<Co_g) atomicAdd(" << y_p << "+((int64_t)r_bn*kb_Co+grp*Co_g+c_col), kb_acc[i][j][g*4+r]*inv_sp); } } }\n"
           << "  }\n}\n";
        std::string bpath = transposed ? "kb_conv_transpose_mfma_f32" : (is_pw ? "kb_conv_pw_mfma_f32" : "kb_conv_implicit_gemm_mfma_f32");
        return make_result(entry, os.str(), bpath, params, spec, (int32_t)bx, (int32_t)lds_bytes, 2, (int32_t)eff_co, (int32_t)eff_sp, 16, 1);
      } else if (conv_reduce_epi == "conv_ch_min_tanh2") {
        os << "  #pragma unroll\n  for (int j=0;j<TN32;++j) {\n"
           << "    const int c_sp_loc=(kb_wn*TN32+j)*32+kb_lrc32, c_sp=sp0+c_sp_loc; float mn=__builtin_inff();\n"
           << "    #pragma unroll\n    for (int i=0;i<TM32;++i)\n    #pragma unroll\n    for (int g=0;g<4;++g) { const int cb=co0+(kb_wm*TM32+i)*32+g*8+kb_lk32*4;\n"
           << "      #pragma unroll\n      for (int r=0;r<4;++r) if (cb+r<Co_g) mn=fminf(mn,kb_acc[i][j][g*4+r]); }\n"
           << "    mn=fminf(mn,__shfl_xor(mn,32,64));\n";
        if (wm > 1) {
          os << "    if (kb_lk32==0) ch_min_lds[kb_wm*BM_SP+c_sp_loc]=mn;\n  }\n"
             << "  __syncthreads();\n"
             << "  for (int e=kb_tid; e<BM_SP; e+=" << bx << ") { const int g_sp=sp0+e; if (g_sp<M_sp) {\n"
             << "    float mn=ch_min_lds[e];\n    #pragma unroll\n    for (int w=1;w<" << wm << ";++w) mn=fminf(mn,ch_min_lds[w*BM_SP+e]);\n"
             << "    const int wb=z_bat?bn_off:(int)((uint32_t)g_sp/(uint32_t)SpOut), wr=z_bat?g_sp:(int)((uint32_t)g_sp%(uint32_t)SpOut);\n"
             << "    " << y_p << "[(int64_t)wb*SpOut+wr]=tanhf(tanhf(mn)); } }\n}\n";
        } else {
          os << "    if (kb_lk32==0 && c_sp<M_sp) { const int wb=z_bat?bn_off:(int)((uint32_t)c_sp/(uint32_t)SpOut), wr=z_bat?c_sp:(int)((uint32_t)c_sp%(uint32_t)SpOut);\n"
             << "      " << y_p << "[(int64_t)wb*SpOut+wr]=tanhf(tanhf(mn)); }\n  }\n}\n";
        }
        std::string bpath = transposed ? "kb_conv_transpose_mfma_f32" : (is_pw ? "kb_conv_pw_mfma_f32" : "kb_conv_implicit_gemm_mfma_f32");
        return make_result(entry, os.str(), bpath, params, spec, (int32_t)bx, (int32_t)lds_bytes, 2, (int32_t)eff_co, (int32_t)eff_sp, 16, 1);
      }
      os << "  const bool fast_y = (" << (use_wo_p4 ? "false && " : "") << (transposed?"!z_phase && ":"") << "(SpOut & 3) == 0 && (reinterpret_cast<uintptr_t>(" << y_p << ") & 15) == 0);\n";
      auto emit_lds_y_st = [&](const char *ind, const char *co_expr) {
        if (use_wo_p4) {
          os << ind << "const int wb=z_bat?bn_off:(int)((uint32_t)g_sp4/(uint32_t)SpOut_p), wr_p=z_bat?g_sp4:(int)((uint32_t)g_sp4%(uint32_t)SpOut_p);\n"
             << ind << "const int w_oh=(int)((uint32_t)wr_p/(uint32_t)Wo_p), w_ow=(int)((uint32_t)wr_p%(uint32_t)Wo_p);\n"
             << ind << "if (w_ow < kb_Wo) { float *yp_o=" << y_p << "+((int64_t)wb*kb_Co+grp*Co_g+" << co_expr << ")*(int64_t)SpOut+(int64_t)w_oh*kb_Wo+w_ow;\n"
             << ind << "  if (w_ow+3<kb_Wo) { const float4 ldv=*(const float4*)(&kb_smem.y[r*C_LD+kb_c_swz(r,c4,C_LD)]); *(kb_ufloat4*)(yp_o)=kb_ufloat4{ldv.x,ldv.y,ldv.z,ldv.w}; }\n"
             << ind << "  else { for (int j=0; j<4 && w_ow+j<kb_Wo; ++j) yp_o[j]=kb_smem.y[r*C_LD+kb_c_swz(r,c4+j,C_LD)]; } }\n";
        } else {
          os << ind << "const int wb=z_bat?bn_off:(int)((uint32_t)g_sp4/(uint32_t)SpOut), wr=z_bat?g_sp4:(int)((uint32_t)g_sp4%(uint32_t)SpOut);\n"
             << ind << "*(float4*)(" << y_p << "+((int64_t)wb*kb_Co+grp*Co_g+" << co_expr << ")*(int64_t)SpOut+wr)=*(const float4*)(&kb_smem.y[r*C_LD+kb_c_swz(r,c4,C_LD)]);\n";
        }
      };
      if (can_lds_y) {
        os << "  if (__builtin_amdgcn_readfirstlane(static_cast<int>(fast_y))) {\n    __syncthreads();\n";
        if (c_passes == 2) {
          std::string pass_cond = (waves == 8) ? "((kb_wm >> 1) == pass)" : "(kb_wm == pass)";
          std::string r_tile_e = (waves == 8) ? "((kb_wm & 1) * TM32 + i) * 32" : "i * 32";
          os << "    for (int pass = 0; pass < 2; ++pass) {\n"
             << "      if (__builtin_amdgcn_readfirstlane(static_cast<int>(" << pass_cond << "))) {\n"
             << "        #pragma unroll\n        for (int i=0;i<TM32;++i)\n        #pragma unroll\n        for (int j=0;j<TN32;++j) {\n"
             << "          const int r_tile=" << r_tile_e << ", c_col=(kb_wn*TN32+j)*32+kb_lrc32;\n"
             << "          #pragma unroll\n          for (int g=0;g<4;++g) { const int c_row4=r_tile+g*8+kb_lk32*4;\n"
             << "            kb_smem.y[(c_row4+0)*C_LD+kb_c_swz(c_row4+0,c_col,C_LD)]=kb_acc[i][j][g*4+0]; kb_smem.y[(c_row4+1)*C_LD+kb_c_swz(c_row4+1,c_col,C_LD)]=kb_acc[i][j][g*4+1];\n"
             << "            kb_smem.y[(c_row4+2)*C_LD+kb_c_swz(c_row4+2,c_col,C_LD)]=kb_acc[i][j][g*4+2]; kb_smem.y[(c_row4+3)*C_LD+kb_c_swz(c_row4+3,c_col,C_LD)]=kb_acc[i][j][g*4+3]; } }\n"
             << "      }\n      __syncthreads();\n"
             << "      constexpr int nsp4 = BN >> 2, ntot4 = (C_PASS_M * BN) >> 2;\n"
             << "      for (int e=kb_tid; e<ntot4; e+=" << bx << ") { int r=e/nsp4, c4=(e%nsp4)<<2, g_co=co0+pass*C_PASS_M+r, g_sp4=sp0+c4;\n"
             << "        if (g_co<Co_g && g_sp4<M_sp) {\n";
          emit_lds_y_st("          ", "g_co");
          os << "        } }\n"
             << "      if (pass == 0) __syncthreads();\n    }\n    return;\n  }\n  {\n";
        } else {
          os << "    #pragma unroll\n    for (int i=0;i<TM32;++i)\n    #pragma unroll\n    for (int j=0;j<TN32;++j) {\n"
             << "      const int r_tile=(kb_wm*TM32+i)*32, c_col=(kb_wn*TN32+j)*32+kb_lrc32;\n"
             << "      #pragma unroll\n      for (int g=0;g<4;++g) { const int c_row4=r_tile+g*8+kb_lk32*4;\n"
             << "        kb_smem.y[(c_row4+0)*C_LD+kb_c_swz(c_row4+0,c_col,C_LD)]=kb_acc[i][j][g*4+0]; kb_smem.y[(c_row4+1)*C_LD+kb_c_swz(c_row4+1,c_col,C_LD)]=kb_acc[i][j][g*4+1];\n"
             << "        kb_smem.y[(c_row4+2)*C_LD+kb_c_swz(c_row4+2,c_col,C_LD)]=kb_acc[i][j][g*4+2]; kb_smem.y[(c_row4+3)*C_LD+kb_c_swz(c_row4+3,c_col,C_LD)]=kb_acc[i][j][g*4+3]; } }\n"
             << "    __syncthreads();\n    constexpr int nsp4 = BN >> 2, ntot4 = (BM * BN) >> 2;\n"
             << "    for (int e=kb_tid; e<ntot4; e+=" << bx << ") { int r=e/nsp4, c4=(e%nsp4)<<2, g_co=co0+r, g_sp4=sp0+c4;\n"
             << "      if (g_co<Co_g && g_sp4<M_sp) {\n";
          emit_lds_y_st("        ", "g_co");
          os << "      } }\n"
             << "    return;\n  }\n  {\n";
        }
      } else if (use_wo_p4) {
        os << "  { float* __restrict__ yp4[TN32]; int ow4_arr[TN32];\n    #pragma unroll\n"
           << "    for (int j=0; j<TN32; ++j) { const int w_sp4=sp0+(kb_wn*TN32+j)*32+(kb_lrc32&~3);\n"
           << "      const int wb=z_bat?bn_off:(int)((uint32_t)w_sp4/(uint32_t)SpOut_p), wr_p=z_bat?w_sp4:(int)((uint32_t)w_sp4%(uint32_t)SpOut_p);\n"
           << "      const int w_oh=(int)((uint32_t)wr_p/(uint32_t)Wo_p), w_ow4=(int)((uint32_t)wr_p%(uint32_t)Wo_p); ow4_arr[j]=w_ow4;\n"
           << "      yp4[j]=(w_sp4<M_sp && w_ow4<kb_Wo)?(" << y_p << "+((int64_t)wb*kb_Co+grp*Co_g)*(int64_t)SpOut+(int64_t)w_oh*kb_Wo+w_ow4):nullptr; }\n"
           << "    #pragma unroll\n    for (int i=0; i<TM32; ++i)\n    #pragma unroll\n    for (int g=0; g<4; ++g) {\n"
           << "      const int w_col=co0+(kb_wm*TM32+i)*32+g*8+kb_lk32*4+(kb_lane&3);\n      #pragma unroll\n      for (int j=0; j<TN32; ++j) {\n"
           << "        float v0=kb_acc[i][j][g*4+0], v1=kb_acc[i][j][g*4+1], v2=kb_acc[i][j][g*4+2], v3=kb_acc[i][j][g*4+3]; kb_shfl_transpose_4x4(v0,v1,v2,v3,kb_lane);\n"
           << "        if (w_col<Co_g && yp4[j]) { float *dst=yp4[j]+(int64_t)w_col*SpOut; const int ow4=ow4_arr[j];\n"
           << "          if (ow4+3<kb_Wo) *(kb_ufloat4*)(dst)=kb_ufloat4{v0,v1,v2,v3};\n"
           << "          else { dst[0]=v0; if (ow4+1<kb_Wo) dst[1]=v1; if (ow4+2<kb_Wo) dst[2]=v2; } } } }\n"
           << "  }\n}\n";
      } else {
        os << "  if (fast_y) { float* __restrict__ yp4[TN32];\n    #pragma unroll\n"
           << "    for (int j=0; j<TN32; ++j) { const int w_sp4=sp0+(kb_wn*TN32+j)*32+(kb_lrc32&~3);\n"
           << "      const int wb=z_bat?bn_off:(int)((uint32_t)w_sp4/(uint32_t)SpOut), wr=z_bat?w_sp4:(int)((uint32_t)w_sp4%(uint32_t)SpOut);\n"
           << "      yp4[j]=(w_sp4<M_sp)?(" << y_p << "+((int64_t)wb*kb_Co+grp*Co_g)*(int64_t)SpOut+wr):nullptr; }\n"
           << "    #pragma unroll\n    for (int i=0; i<TM32; ++i)\n    #pragma unroll\n    for (int g=0; g<4; ++g) {\n"
           << "      const int w_col=co0+(kb_wm*TM32+i)*32+g*8+kb_lk32*4+(kb_lane&3);\n      #pragma unroll\n      for (int j=0; j<TN32; ++j) {\n"
           << "        float v0=kb_acc[i][j][g*4+0], v1=kb_acc[i][j][g*4+1], v2=kb_acc[i][j][g*4+2], v3=kb_acc[i][j][g*4+3]; kb_shfl_transpose_4x4(v0,v1,v2,v3,kb_lane);\n"
           << "        if (w_col<Co_g && yp4[j]) *(float4*)(yp4[j]+(int64_t)w_col*SpOut)=make_float4(v0,v1,v2,v3); } }\n"
           << "  } else {\n";
      }
      if (can_lds_y || !use_wo_p4) {
        os << "    #pragma unroll\n    for (int j=0; j<TN32; ++j) { const int c_sp=sp0+(kb_wn*TN32+j)*32+kb_lrc32; if (c_sp < M_sp) {\n";
        emit_w_idx_scalar();
        if (use_wo_p4_trp) os << "      if (!z_phase || w_ow_q < qw) {\n";
        os << "        float *kb_yp=" << y_p << "+((int64_t)w_bn*kb_Co+(int64_t)grp*Co_g)*(int64_t)SpOut+w_rsp;\n        #pragma unroll\n        for (int i=0; i<TM32; ++i)\n        #pragma unroll\n        for (int g=0; g<4; ++g) {\n"
           << "          const int c_col=co0+(kb_wm*TM32+i)*32+g*8+kb_lk32*4;\n"
           << "          if (c_col+0<Co_g) kb_yp[(int64_t)(c_col+0)*SpOut]=kb_acc[i][j][g*4+0]; if (c_col+1<Co_g) kb_yp[(int64_t)(c_col+1)*SpOut]=kb_acc[i][j][g*4+1];\n"
           << "          if (c_col+2<Co_g) kb_yp[(int64_t)(c_col+2)*SpOut]=kb_acc[i][j][g*4+2]; if (c_col+3<Co_g) kb_yp[(int64_t)(c_col+3)*SpOut]=kb_acc[i][j][g*4+3]; }\n"
           << (use_wo_p4_trp ? "      } } } }\n" : "    } } }\n") << "}\n";
      }
    } else if (!nhwc) {
      if (has_arr_epi) {
        os << "  #pragma unroll\n  for (int j=0; j<TN; ++j) {\n    const int c_sp=sp0+(kb_wn*TN+j)*16+kb_lrc;\n";
        if (has_res) { emit_res_idx("r_bn", "r_sp"); os << "    if (c_sp<M_sp) {\n"; }
        os << "      #pragma unroll\n      for (int i=0; i<TM; ++i) { const int c_col=co0+(kb_wm*TM+i)*16+kb_lk*4;\n";
        for (int r = 0; r < 4; ++r) {
          std::string ch = "grp*Co_g+c_col+" + std::to_string(r);
          std::string ri = has_res ? ("((int64_t)r_bn*kb_Co+" + ch + ")*(int64_t)SpOut+r_sp") : "";
          os << "        if (c_col+" << r << "<Co_g) { float v=kb_acc[i][j][" << r << "], _rs0=0.0f, _rs1=0.0f;\n";
          emit_tenon_epi_dag(os, entry, params, "v", ch, ri);
          os << "          kb_acc[i][j][" << r << "]=v; }\n";
        }
        os << "      }\n";
        if (has_res) os << "    }\n";
        os << "  }\n";
      } else if (allow_bias || conv_epi != "none") {
        os << "  #pragma unroll\n  for (int i=0; i<TM; ++i) {\n    const int c_col=co0+(kb_wm*TM+i)*16+kb_lk*4;\n";
        if (allow_bias) for (int r = 0; r < 4; ++r)
          os << "    const float _bv" << r << "=(c_col+" << r << "<Co_g && (" << (hb_s.empty()?"1":hb_s) << ") && " << bias_p << ")?" << bias_p << "[grp*Co_g+c_col+" << r << "]:0.0f;\n";
        os << "    #pragma unroll\n    for (int j=0; j<TN; ++j) {\n";
        for (int r = 0; r < 4; ++r) { os << "      float v" << r << "=kb_acc[i][j][" << r << "];\n"; emit_f32_epi_chain(os, conv_epi, "v" + std::to_string(r), allow_bias ? ("_bv" + std::to_string(r)) : ""); }
        os << "      kb_acc[i][j]=(f32x4){v0,v1,v2,v3}; } }\n";
      }
      if (conv_reduce_epi == "conv_gap") {
        os << "  const float inv_sp = 1.0f / (float)SpOut;\n"
           << "  const int b0_gap = z_bat ? bn_off : (int)((uint32_t)sp0 / (uint32_t)SpOut);\n"
           << "  const int sp_last = (sp0 + BM_SP - 1 < M_sp) ? (sp0 + BM_SP - 1) : (M_sp - 1);\n"
           << "  const int b1_gap = z_bat ? bn_off : (int)((uint32_t)sp_last / (uint32_t)SpOut);\n"
           << "  if (__builtin_amdgcn_readfirstlane(static_cast<int>(b0_gap == b1_gap))) {\n"
           << "    #pragma unroll\n    for (int i=0;i<TM;++i)\n    #pragma unroll\n    for (int r=0;r<4;++r) {\n"
           << "      const int c_col=co0+(kb_wm*TM+i)*16+kb_lk*4+r; float psum=0.0f;\n"
           << "      #pragma unroll\n      for (int j=0;j<TN;++j) { const int c_sp=sp0+(kb_wn*TN+j)*16+kb_lrc; if (c_sp<M_sp) psum+=kb_acc[i][j][r]; }\n"
           << "      for (int off=1;off<=8;off<<=1) psum+=__shfl_xor(psum,off,64);\n"
           << "      if (kb_lrc==0 && c_col<Co_g) atomicAdd(" << y_p << "+((int64_t)b0_gap*kb_Co+grp*Co_g+c_col), psum*inv_sp);\n"
           << "    }\n  } else {\n"
           << "    #pragma unroll\n    for (int j=0;j<TN;++j) { const int c_sp=sp0+(kb_wn*TN+j)*16+kb_lrc;\n"
           << "      if (c_sp<M_sp) { const int r_bn=(int)((uint32_t)c_sp/(uint32_t)SpOut);\n"
           << "        #pragma unroll\n        for (int i=0;i<TM;++i)\n        #pragma unroll\n        for (int r=0;r<4;++r) { const int c_col=co0+(kb_wm*TM+i)*16+kb_lk*4+r;\n"
           << "          if (c_col<Co_g) atomicAdd(" << y_p << "+((int64_t)r_bn*kb_Co+grp*Co_g+c_col), kb_acc[i][j][r]*inv_sp); } } }\n"
           << "  }\n}\n";
        std::string bpath = transposed ? "kb_conv_transpose_mfma_f32" : (is_pw ? "kb_conv_pw_mfma_f32" : "kb_conv_implicit_gemm_mfma_f32");
        return make_result(entry, os.str(), bpath, params, spec, (int32_t)bx, (int32_t)lds_bytes, 2, (int32_t)eff_co, (int32_t)eff_sp, 16, 1);
      } else if (conv_reduce_epi == "conv_ch_min_tanh2") {
        os << "  #pragma unroll\n  for (int j=0;j<TN;++j) {\n"
           << "    const int c_sp_loc=(kb_wn*TN+j)*16+kb_lrc, c_sp=sp0+c_sp_loc; float mn=__builtin_inff();\n"
           << "    #pragma unroll\n    for (int i=0;i<TM;++i) { const int cb=co0+(kb_wm*TM+i)*16+kb_lk*4;\n"
           << "      #pragma unroll\n      for (int r=0;r<4;++r) if (cb+r<Co_g) mn=fminf(mn,kb_acc[i][j][r]); }\n"
           << "    mn=fminf(mn,__shfl_xor(mn,16,64)); mn=fminf(mn,__shfl_xor(mn,32,64));\n";
        if (wm > 1) {
          os << "    if (kb_lk==0) ch_min_lds[kb_wm*BM_SP+c_sp_loc]=mn;\n  }\n"
             << "  __syncthreads();\n"
             << "  for (int e=kb_tid; e<BM_SP; e+=" << bx << ") { const int g_sp=sp0+e; if (g_sp<M_sp) {\n"
             << "    float mn=ch_min_lds[e];\n    #pragma unroll\n    for (int w=1;w<" << wm << ";++w) mn=fminf(mn,ch_min_lds[w*BM_SP+e]);\n"
             << "    const int wb=z_bat?bn_off:(int)((uint32_t)g_sp/(uint32_t)SpOut), wr=z_bat?g_sp:(int)((uint32_t)g_sp%(uint32_t)SpOut);\n"
             << "    " << y_p << "[(int64_t)wb*SpOut+wr]=tanhf(tanhf(mn)); } }\n}\n";
        } else {
          os << "    if (kb_lk==0 && c_sp<M_sp) { const int wb=z_bat?bn_off:(int)((uint32_t)c_sp/(uint32_t)SpOut), wr=z_bat?c_sp:(int)((uint32_t)c_sp%(uint32_t)SpOut);\n"
             << "      " << y_p << "[(int64_t)wb*SpOut+wr]=tanhf(tanhf(mn)); }\n  }\n}\n";
        }
        std::string bpath = transposed ? "kb_conv_transpose_mfma_f32" : (is_pw ? "kb_conv_pw_mfma_f32" : "kb_conv_implicit_gemm_mfma_f32");
        return make_result(entry, os.str(), bpath, params, spec, (int32_t)bx, (int32_t)lds_bytes, 2, (int32_t)eff_co, (int32_t)eff_sp, 16, 1);
      }
      os << "  const bool fast_y = (" << (use_wo_p4 ? "false && " : "") << (transposed?"!z_phase && ":"") << "(SpOut & 3) == 0 && (reinterpret_cast<uintptr_t>(" << y_p << ") & 15) == 0);\n";
      auto emit_lds_y_st16 = [&](const char *ind, const char *co_expr) {
        if (use_wo_p4) {
          os << ind << "const int wb=z_bat?bn_off:(int)((uint32_t)g_sp4/(uint32_t)SpOut_p), wr_p=z_bat?g_sp4:(int)((uint32_t)g_sp4%(uint32_t)SpOut_p);\n"
             << ind << "const int w_oh=(int)((uint32_t)wr_p/(uint32_t)Wo_p), w_ow=(int)((uint32_t)wr_p%(uint32_t)Wo_p);\n"
             << ind << "if (w_ow < kb_Wo) { float *yp_o=" << y_p << "+((int64_t)wb*kb_Co+grp*Co_g+" << co_expr << ")*(int64_t)SpOut+(int64_t)w_oh*kb_Wo+w_ow;\n"
             << ind << "  if (w_ow+3<kb_Wo) { const float4 ldv=*(const float4*)(&kb_smem.y[r*C_LD+kb_c_swz(r,c4,C_LD)]); *(kb_ufloat4*)(yp_o)=kb_ufloat4{ldv.x,ldv.y,ldv.z,ldv.w}; }\n"
             << ind << "  else { for (int j=0; j<4 && w_ow+j<kb_Wo; ++j) yp_o[j]=kb_smem.y[r*C_LD+kb_c_swz(r,c4+j,C_LD)]; } }\n";
        } else {
          os << ind << "const int wb=z_bat?bn_off:(int)((uint32_t)g_sp4/(uint32_t)SpOut), wr=z_bat?g_sp4:(int)((uint32_t)g_sp4%(uint32_t)SpOut);\n"
             << ind << "*(float4*)(" << y_p << "+((int64_t)wb*kb_Co+grp*Co_g+" << co_expr << ")*(int64_t)SpOut+wr)=*(const float4*)(&kb_smem.y[r*C_LD+kb_c_swz(r,c4,C_LD)]);\n";
        }
      };
      if (can_lds_y) {
        os << "  if (__builtin_amdgcn_readfirstlane(static_cast<int>(fast_y))) {\n"
           << "    __syncthreads();\n";
        if (c_passes == 2) {
          os << "    for (int pass = 0; pass < 2; ++pass) {\n"
             << "      if (__builtin_amdgcn_readfirstlane(static_cast<int>(kb_wm == pass))) {\n"
             << "        #pragma unroll\n        for (int i=0;i<TM;++i)\n        #pragma unroll\n        for (int j=0;j<TN;++j) {\n"
             << "          const int r_tile=i*16, c_col=(kb_wn*TN+j)*16+kb_lrc, c_row4=r_tile+kb_lk*4;\n"
             << "          kb_smem.y[(c_row4+0)*C_LD+kb_c_swz(c_row4+0,c_col,C_LD)]=kb_acc[i][j][0]; kb_smem.y[(c_row4+1)*C_LD+kb_c_swz(c_row4+1,c_col,C_LD)]=kb_acc[i][j][1];\n"
             << "          kb_smem.y[(c_row4+2)*C_LD+kb_c_swz(c_row4+2,c_col,C_LD)]=kb_acc[i][j][2]; kb_smem.y[(c_row4+3)*C_LD+kb_c_swz(c_row4+3,c_col,C_LD)]=kb_acc[i][j][3]; }\n"
             << "      }\n      __syncthreads();\n"
             << "      constexpr int nsp4 = BN >> 2, ntot4 = (C_PASS_M * BN) >> 2;\n"
             << "      for (int e=kb_tid; e<ntot4; e+=" << bx << ") { int r=e/nsp4, c4=(e%nsp4)<<2, g_co=co0+pass*C_PASS_M+r, g_sp4=sp0+c4;\n"
             << "        if (g_co<Co_g && g_sp4<M_sp) {\n";
          emit_lds_y_st16("          ", "g_co");
          os << "        } }\n"
             << "      if (pass == 0) __syncthreads();\n    }\n    return;\n  }\n  {\n";
        } else {
          os << "    #pragma unroll\n    for (int i=0;i<TM;++i)\n    #pragma unroll\n    for (int j=0;j<TN;++j) {\n"
             << "      const int r_tile=(kb_wm*TM+i)*16, c_col=(kb_wn*TN+j)*16+kb_lrc, c_row4=r_tile+kb_lk*4;\n"
             << "      kb_smem.y[(c_row4+0)*C_LD+kb_c_swz(c_row4+0,c_col,C_LD)]=kb_acc[i][j][0]; kb_smem.y[(c_row4+1)*C_LD+kb_c_swz(c_row4+1,c_col,C_LD)]=kb_acc[i][j][1];\n"
             << "      kb_smem.y[(c_row4+2)*C_LD+kb_c_swz(c_row4+2,c_col,C_LD)]=kb_acc[i][j][2]; kb_smem.y[(c_row4+3)*C_LD+kb_c_swz(c_row4+3,c_col,C_LD)]=kb_acc[i][j][3]; }\n"
             << "    __syncthreads();\n    constexpr int nsp4 = BN >> 2, ntot4 = (BM * BN) >> 2;\n"
             << "    for (int e=kb_tid; e<ntot4; e+=" << bx << ") { int r=e/nsp4, c4=(e%nsp4)<<2, g_co=co0+r, g_sp4=sp0+c4;\n"
             << "      if (g_co<Co_g && g_sp4<M_sp) {\n";
          emit_lds_y_st16("        ", "g_co");
          os << "      } }\n"
             << "    return;\n  }\n  {\n";
        }
      } else if (use_wo_p4) {
        os << "  { float* __restrict__ yp4[TN]; int ow4_arr[TN];\n    #pragma unroll\n"
           << "    for (int j=0; j<TN; ++j) { const int w_sp4=sp0+(kb_wn*TN+j)*16+(kb_lrc&~3);\n"
           << "      const int wb=z_bat?bn_off:(int)((uint32_t)w_sp4/(uint32_t)SpOut_p), wr_p=z_bat?w_sp4:(int)((uint32_t)w_sp4%(uint32_t)SpOut_p);\n"
           << "      const int w_oh=(int)((uint32_t)wr_p/(uint32_t)Wo_p), w_ow4=(int)((uint32_t)wr_p%(uint32_t)Wo_p); ow4_arr[j]=w_ow4;\n"
           << "      yp4[j]=(w_sp4<M_sp && w_ow4<kb_Wo)?(" << y_p << "+((int64_t)wb*kb_Co+grp*Co_g)*(int64_t)SpOut+(int64_t)w_oh*kb_Wo+w_ow4):nullptr; }\n"
           << "    #pragma unroll\n    for (int i=0; i<TM; ++i) { const int w_col=co0+(kb_wm*TM+i)*16+kb_lk*4+(kb_lane&3);\n      #pragma unroll\n      for (int j=0; j<TN; ++j) {\n"
           << "        float v0=kb_acc[i][j][0], v1=kb_acc[i][j][1], v2=kb_acc[i][j][2], v3=kb_acc[i][j][3]; kb_shfl_transpose_4x4(v0,v1,v2,v3,kb_lane);\n"
           << "        if (w_col<Co_g && yp4[j]) { float *dst=yp4[j]+(int64_t)w_col*SpOut; const int ow4=ow4_arr[j];\n"
           << "          if (ow4+3<kb_Wo) *(kb_ufloat4*)(dst)=kb_ufloat4{v0,v1,v2,v3};\n"
           << "          else { dst[0]=v0; if (ow4+1<kb_Wo) dst[1]=v1; if (ow4+2<kb_Wo) dst[2]=v2; } } } }\n"
           << "  }\n}\n";
      } else {
        os << "  if (fast_y) { float* __restrict__ yp4[TN];\n    #pragma unroll\n"
           << "    for (int j=0; j<TN; ++j) { const int w_sp4=sp0+(kb_wn*TN+j)*16+(kb_lrc&~3);\n"
           << "      const int wb=z_bat?bn_off:(int)((uint32_t)w_sp4/(uint32_t)SpOut), wr=z_bat?w_sp4:(int)((uint32_t)w_sp4%(uint32_t)SpOut);\n"
           << "      yp4[j]=(w_sp4<M_sp)?(" << y_p << "+((int64_t)wb*kb_Co+grp*Co_g)*(int64_t)SpOut+wr):nullptr; }\n"
           << "    #pragma unroll\n    for (int i=0; i<TM; ++i) { const int w_col=co0+(kb_wm*TM+i)*16+kb_lk*4+(kb_lane&3);\n      #pragma unroll\n      for (int j=0; j<TN; ++j) {\n"
           << "        float v0=kb_acc[i][j][0], v1=kb_acc[i][j][1], v2=kb_acc[i][j][2], v3=kb_acc[i][j][3]; kb_shfl_transpose_4x4(v0,v1,v2,v3,kb_lane);\n"
           << "        if (w_col<Co_g && yp4[j]) *(float4*)(yp4[j]+(int64_t)w_col*SpOut)=make_float4(v0,v1,v2,v3); } }\n"
           << "  } else {\n";
      }
      if (can_lds_y || !use_wo_p4) {
        os << "    #pragma unroll\n    for (int j=0; j<TN; ++j) { const int c_sp=sp0+(kb_wn*TN+j)*16+kb_lrc; if (c_sp < M_sp) {\n";
        emit_w_idx_scalar();
        if (use_wo_p4_trp) os << "      if (!z_phase || w_ow_q < qw) {\n";
        os << "        float *kb_yp=" << y_p << "+((int64_t)w_bn*kb_Co+(int64_t)grp*Co_g)*(int64_t)SpOut+w_rsp;\n        #pragma unroll\n        for (int i=0; i<TM; ++i) {\n"
           << "          const int c_col=co0+(kb_wm*TM+i)*16+kb_lk*4;\n"
           << "          if (c_col+0<Co_g) kb_yp[(int64_t)(c_col+0)*SpOut]=kb_acc[i][j][0]; if (c_col+1<Co_g) kb_yp[(int64_t)(c_col+1)*SpOut]=kb_acc[i][j][1];\n"
           << "          if (c_col+2<Co_g) kb_yp[(int64_t)(c_col+2)*SpOut]=kb_acc[i][j][2]; if (c_col+3<Co_g) kb_yp[(int64_t)(c_col+3)*SpOut]=kb_acc[i][j][3]; }\n"
           << (use_wo_p4_trp ? "      } } } }\n" : "    } } }\n") << "}\n";
      }
    } else {
      if (has_arr_epi) {
        os << "  #pragma unroll\n  for (int i=0;i<TM;++i)\n  #pragma unroll\n  for (int j=0;j<TN;++j) { const int c_sp4=sp0+(kb_wm*TM+i)*16+kb_lk*4, c_co=co0+(kb_wn*TN+j)*16+kb_lrc;\n    if (c_co<kb_Co) {\n";
        for (int r = 0; r < 4; ++r) {
          os << "      if (c_sp4+" << r << "<M_sp) { float v=kb_acc[i][j][" << r << "], _rs0=0.0f, _rs1=0.0f;\n";
          emit_tenon_epi_dag(os, entry, params, "v", "c_co", "(int64_t)(c_sp4+" + std::to_string(r) + ")*kb_Co+c_co");
          os << "        kb_acc[i][j][" << r << "]=v; }\n";
        }
        os << "    }\n  }\n";
      } else if (allow_bias || conv_epi != "none") {
        os << "  #pragma unroll\n  for (int i=0;i<TM;++i)\n  #pragma unroll\n  for (int j=0;j<TN;++j) { const int c_co=co0+(kb_wn*TN+j)*16+kb_lrc;\n";
        if (allow_bias) os << "    const float _bv=(c_co<kb_Co && (" << (hb_s.empty()?"1":hb_s) << ") && " << bias_p << ")?" << bias_p << "[c_co]:0.0f;\n";
        for (int r = 0; r < 4; ++r) { os << "    float v" << r << "=kb_acc[i][j][" << r << "];\n"; emit_f32_epi_chain(os, conv_epi, "v" + std::to_string(r), allow_bias ? "_bv" : ""); }
        os << "    kb_acc[i][j]=(f32x4){v0,v1,v2,v3}; }\n";
      }
      os << "  const bool fast_y = ((kb_Co & 3) == 0 && (reinterpret_cast<uintptr_t>(" << y_p << ") & 15) == 0);\n"
         << "  if (fast_y) {\n    #pragma unroll\n    for (int i=0;i<TM;++i)\n    #pragma unroll\n    for (int j=0;j<TN;++j) {\n"
         << "      float v0=kb_acc[i][j][0], v1=kb_acc[i][j][1], v2=kb_acc[i][j][2], v3=kb_acc[i][j][3]; kb_shfl_transpose_4x4(v0,v1,v2,v3,kb_lane);\n"
         << "      const int w_sp=sp0+(kb_wm*TM+i)*16+kb_lk*4+(kb_lane&3), w_co4=co0+(kb_wn*TN+j)*16+(kb_lrc&~3);\n"
         << "      if (w_sp<M_sp && w_co4<kb_Co) *(float4*)(" << y_p << "+(int64_t)w_sp*kb_Co+w_co4)=make_float4(v0,v1,v2,v3); }\n"
         << "  } else {\n    #pragma unroll\n    for (int i=0;i<TM;++i)\n    #pragma unroll\n    for (int j=0;j<TN;++j) {\n"
         << "      const int c_sp4=sp0+(kb_wm*TM+i)*16+kb_lk*4, c_co=co0+(kb_wn*TN+j)*16+kb_lrc; if (c_co < kb_Co) {\n"
         << "        if (c_sp4+0<M_sp) " << y_p << "[(int64_t)(c_sp4+0)*kb_Co+c_co]=kb_acc[i][j][0]; if (c_sp4+1<M_sp) " << y_p << "[(int64_t)(c_sp4+1)*kb_Co+c_co]=kb_acc[i][j][1];\n"
         << "        if (c_sp4+2<M_sp) " << y_p << "[(int64_t)(c_sp4+2)*kb_Co+c_co]=kb_acc[i][j][2]; if (c_sp4+3<M_sp) " << y_p << "[(int64_t)(c_sp4+3)*kb_Co+c_co]=kb_acc[i][j][3]; } } }\n}\n";
    }
    std::string bpath = transposed ? "kb_conv_transpose_mfma_f32" : (is_pw ? "kb_conv_pw_mfma_f32" : "kb_conv_implicit_gemm_mfma_f32");
    return make_result(entry, os.str(), bpath, params, spec, (int32_t)bx, (int32_t)lds_bytes, 2, (int32_t)eff_co, (int32_t)eff_sp, 16, 1);
  }

  // Path C: 1D/3D Depthwise or NHWC Fallback Direct Kernel (0 scratch spills).
  os << "extern \"C\" __global__ __launch_bounds__(256) void " << entry.getName().str() << "(" << decl_params(params) << ") {\n";
  emit_conv_dim_decls();
  os << "  const int SpOut=kb_Do*kb_Ho*kb_Wo;\n"
     << "  if (kb_N<=0||kb_Ci<=0||kb_Co<=0||kb_G<=0||SpOut<=0||kb_Di<=0||kb_Hi<=0||kb_Wi<=0||kb_Kd<=0||kb_Kh<=0||kb_Kw<=0||kb_Sd<=0||kb_Sh<=0||kb_Sw<=0) return;\n"
     << "  const int Ci_g=kb_Ci/kb_G, Co_g=kb_Co/kb_G; if (Ci_g<=0 || Co_g<=0) return;\n"
     << "  const int kb_tid=(int)threadIdx.x, bz=(int)blockIdx.z, z_grp=((int)gridDim.z>=kb_G && (int)gridDim.z>1);\n"
     << "  const int num_co_blk=z_grp?((Co_g+15)/16):((kb_Co+15)/16), pid=(int)blockIdx.x;\n"
     << "  const int pid_sp=(gridDim.y>1||gridDim.z>1)?pid:(pid/num_co_blk), pid_co=(gridDim.y>1||gridDim.z>1)?(int)blockIdx.y:(pid%num_co_blk);\n"
     << "  const int gsp = pid_sp*16 + " << (nhwc?"(kb_tid>>4)":"(kb_tid&15)") << ", co_loc = pid_co*16 + " << (nhwc?"(kb_tid&15)":"(kb_tid>>4)") << ";\n"
     << "  const int grp=z_grp?bz:(co_loc/Co_g), co=z_grp?(grp*Co_g+co_loc):co_loc; if (grp>=kb_G || co_loc>=(z_grp?Co_g:kb_Co) || gsp>=kb_N*SpOut) return;\n"
     << "  const int bn_i=gsp/SpOut, rsp=gsp%SpOut, od=rsp/(kb_Ho*kb_Wo), r2=rsp%(kb_Ho*kb_Wo), oh=r2/kb_Wo, ow=r2%kb_Wo, ci_beg=grp*Ci_g;\n  float kb_acc = 0.0f;\n"
     << "  for (int kd=0; kd<kb_Kd; ++kd) { int di=od*kb_Sd-kb_Pd+kd*kb_Dd; if ((unsigned)di<(unsigned)kb_Di)\n"
     << "    for (int kh=0; kh<kb_Kh; ++kh) { int hi=oh*kb_Sh-kb_Ph+kh*kb_Dh; if ((unsigned)hi<(unsigned)kb_Hi)\n"
     << "      for (int kw=0; kw<kb_Kw; ++kw) { int wi=ow*kb_Sw-kb_Pw+kw*kb_Dw; if ((unsigned)wi<(unsigned)kb_Wi)\n"
     << "        for (int ci_l=0; ci_l<Ci_g; ++ci_l) { int ci=ci_beg+ci_l;\n"
     << "          float xv=" << (nhwc?(x_p+"[((((int64_t)bn_i*kb_Di+di)*kb_Hi+hi)*kb_Wi+wi)*(int64_t)kb_Ci+ci]"):(x_p+"["+emit_x_idx("bn_i","ci","di","hi","wi")+"]")) << ";\n"
     << "          float wv=" << (nhwc?(w_p+"[((((int64_t)co*kb_Kd+kd)*kb_Kh+kh)*kb_Kw+kw)*(int64_t)Ci_g+ci_l]"):(w_p+"[((((int64_t)co*Ci_g+ci_l)*kb_Kd+kd)*kb_Kh+kh)*kb_Kw+kw]")) << "; kb_acc=fmaf(xv,wv,kb_acc);\n        } } } }\n";
  if (has_arr_epi) {
    std::string gi = nhwc ? "(int64_t)gsp*kb_Co+co" : "((int64_t)bn_i*kb_Co+co)*SpOut+rsp";
    os << "  { float _rs0=0.0f, _rs1=0.0f;\n"; emit_tenon_epi_dag(os, entry, params, "kb_acc", "co", gi); os << "  }\n";
  } else {
    std::string be = !allow_bias ? "" : ("((" + bias_p + "!=nullptr && (" + (hb_s.empty()?"1":hb_s) + "))?" + bias_p + "[co]:0.0f)");
    emit_f32_epi_chain(os, conv_epi, "kb_acc", be);
  }
  os << "  " << y_p << "[" << (nhwc?"(int64_t)gsp*kb_Co+co":"((int64_t)bn_i*kb_Co+co)*SpOut+rsp") << "] = kb_acc;\n}\n";
  return make_result(entry, os.str(), "kb_conv_direct_f32", params, spec, 256, 0, 1, 16, 16, 16, 1);
}

} // namespace

// ---------------------------------------------------------------------------
// 5. Public Entry Dispatcher
// ---------------------------------------------------------------------------

std::optional<TranslateResult> try_translate_kb_gemm_conv_func(
    mlir::func::FuncOp entry, const AmdTargetSpec &spec, const CompileOptions &opts) {
  tenon_hl::TileMatmulOp f32_tm; tenon_hl::DotOp f32_dot; tenon_hl::ImplicitGemmConvOp kb_conv;
  tenon_hl::StructurePruneOp sp_op; tenon_hl::EpilogueFuseOp ef_op;
  bool non_f32_gemm = false, a0_f32 = false;
  int64_t dot_count = 0;
  bool has_reduce = false, has_exp = false, has_scf_if = false, has_permute = false, has_pid1 = false;
  if (entry.getNumArguments() > 0)
    if (auto st = mlir::dyn_cast<ShapedType>(entry.getArgument(0).getType())) a0_f32 = st.getElementType().isF32();
  entry.walk([&](Operation *op) {
    if (auto tm = mlir::dyn_cast<tenon_hl::TileMatmulOp>(op)) {
      if (tm.getDtype() == "f32_f32") f32_tm = tm; else non_f32_gemm = true;
    } else if (auto dot = mlir::dyn_cast<tenon_hl::DotOp>(op)) {
      ++dot_count;
      auto lt = mlir::dyn_cast<ShapedType>(dot.getLhs().getType()), rt = mlir::dyn_cast<ShapedType>(dot.getRhs().getType());
      if (a0_f32 && lt && rt && lt.getElementType().isF32() && rt.getElementType().isF32()) f32_dot = dot;
      else non_f32_gemm = true;
    } else if (auto cv = mlir::dyn_cast<tenon_hl::ImplicitGemmConvOp>(op)) {
      bool cv_f32 = a0_f32;
      if (!cv_f32 && !cv.getInputs().empty())
        if (auto st = mlir::dyn_cast<ShapedType>(cv.getInputs().front().getType())) cv_f32 = st.getElementType().isF32();
      if (cv_f32) kb_conv = cv;
    } else if (auto sp = mlir::dyn_cast<tenon_hl::StructurePruneOp>(op)) sp_op = sp;
    else if (auto ef = mlir::dyn_cast<tenon_hl::EpilogueFuseOp>(op)) ef_op = ef;
    else if (mlir::isa<tenon_hl::ReduceOp>(op)) has_reduce = true;
    else if (mlir::isa<math::ExpOp, math::Exp2Op>(op)) has_exp = true;
    else if (mlir::isa<scf::IfOp>(op)) has_scf_if = true;
    else if (auto perm = mlir::dyn_cast<tenon_hl::PermuteOp>(op)) {
      bool feeds_dot_only = !perm->use_empty();
      for (Operation *u : perm->getUsers()) {
        if (!mlir::isa<tenon_hl::DotOp>(u)) {
          feeds_dot_only = false;
          break;
        }
      }
      if (!feeds_dot_only) has_permute = true;
    }
    else if (auto pid = mlir::dyn_cast<tenon_hl::ProgramIdOp>(op)) { if (pid.getAxis() >= 1) has_pid1 = true; }
  });
  if (non_f32_gemm || (!f32_tm && !f32_dot && !kb_conv)) return std::nullopt;
  auto params = build_slots(entry);
  if (f32_dot && !f32_tm && !kb_conv) {
    bool is_kb_legacy_gemm =
        (dot_count == 1) && !has_reduce && (!has_exp || static_cast<bool>(ef_op)) && !has_scf_if && !has_permute &&
        (entry->hasAttr("tenon.lds_swizzle") || !has_pid1);
    if (!is_kb_legacy_gemm) return std::nullopt;
  }
  if (kb_conv) return emit_kb_conv_f32(entry, kb_conv, params, spec, opts);

  auto sc = entry->getAttrOfType<DictionaryAttr>("amd.kb_gemm_schedule");
  auto ge = entry->getAttrOfType<DictionaryAttr>("tenon.gemm_extra");
  auto ce = entry->getAttrOfType<DictionaryAttr>("tenon.constexprs");
  auto get_flag = [&](const char *k, const char *ck, const char *ta) {
    if (auto ba = entry->getAttrOfType<BoolAttr>(ta)) return ba.getValue();
    if (ge && (ge.getAs<BoolAttr>(k) || ge.getAs<IntegerAttr>(k))) return dict_bool(ge, k, false);
    if (find_ce_attr(ce, {ck, k})) return ce_bool(ce, {ck, k}, false);
    return dict_bool(sc, k, false);
  };
  bool trans_a = get_flag("trans_a", "TRANS_A", "tenon.trans_a"), trans_b = get_flag("trans_b", "TRANS_B", "tenon.trans_b");
  bool batched = get_flag("batched", "BATCHED", "tenon.batched") || !find_slot(params, false, {"b", "batch", "b_size", "sab", "stride_ab"}).empty();
  std::string epi = resolve_epilogue(entry, ge, ce, sc, ef_op, false);
  std::string structure = f32_tm ? f32_tm.getStructure().str() : ce_str(ce, {"STRUCT", "structure"}, "dense");
  if (structure.empty() || structure == "dense") structure = ce_str(ce, {"STRUCT", "structure"}, dict_str(sc, "structure", "dense"));
  int64_t diag_off = f32_tm ? f32_tm.getDiagOffset() : dict_i64(sc, "diag_offset", 0);
  if (sp_op) { structure = sp_op.getKind().str(); diag_off = sp_op.getDiagOffset(); }
  if (auto sa = entry->getAttrOfType<StringAttr>("tenon.structure")) structure = sa.getValue().str();
  if (auto ia = entry->getAttrOfType<IntegerAttr>("tenon.diag_offset")) diag_off = ia.getInt();
  bool input_struct = (sp_op && sp_op.getMaskSource() == "input_structure") || (!f32_tm && structure != "dense");
  Value d_anchor = f32_tm ? f32_tm.getD() : Value();
  if (!d_anchor && f32_dot && epi == "none" && find_slot(params, true, {"bias", "bias_ptr"}).empty()) {
    if (auto fop = mlir::dyn_cast<scf::ForOp>(f32_dot->getParentOp())) { if (fop.getNumResults() > 0) d_anchor = fop.getResult(0); }
    else d_anchor = f32_dot.getResult();
  }
  EpiDag dag = extract_epi_dag(entry, d_anchor, params);
  int64_t ce_bm = ce_i64(ce, {"BM", "bm", "block_m"}, 0), ce_bn = ce_i64(ce, {"BN", "bn", "block_n"}, 0);
  int64_t ce_bk = ce_i64(ce, {"BK", "bk", "block_k"}, 0);
  int64_t bm = opt_i64(opts, "gemm.bm", dict_i64(sc, "bm", ce_bm > 0 ? ce_bm : 64));
  int64_t bn = opt_i64(opts, "gemm.bn", dict_i64(sc, "bn", ce_bn > 0 ? ce_bn : 64));
  int64_t bk = opt_i64(opts, "gemm.bk", dict_i64(sc, "bk", ce_bk > 0 ? ce_bk : 16));
  int64_t bx = opt_i64(opts, "gemm.block_x", dict_i64(sc, "block_x", 256));
  int64_t stages_in = opt_i64(opts, "gemm.stages", dict_i64(sc, "stages", dict_i64(sc, "num_stages", 0)));
  bool split_k_ws = ce_bool(ce, {"SPLIT_K_WS", "split_k_ws"}, false) || entry->hasAttr("tenon.split_k_ws");
  int64_t def_sk = dict_i64(ge, "split_k", ce_i64(ce, {"SPLIT_K", "split_k"}, 1));
  if (auto ia = entry->getAttrOfType<IntegerAttr>("tenon.split_k")) def_sk = ia.getInt();
  int64_t sk = opt_i64(opts, "gemm.split_k", dict_i64(sc, "split_k", def_sk));
  if (!(split_k_ws || entry->hasAttr("tenon.split_k_zeroed") || entry->hasAttr("tenon.split_k") || opt_i64(opts, "gemm.split_k", 1) > 1 || static_cast<bool>(f32_tm))) sk = 1;
  bool is_gemv = find_slot(params, false, {"n", "n_size"}).empty() ||
                 (ce_bm == 1 && ce_bn <= 1);
  if (is_gemv) return emit_kb_gemv_f32(entry, params, spec, epi, dag, trans_a, batched);
  return emit_kb_gemm_f32(entry, params, spec, opts, bm, bn, bk, bx, sk, stages_in, trans_a, trans_b, batched,
                          epi, structure, diag_off, input_struct, dag, split_k_ws);
}

} // namespace tenon::amd::detail
#endif
