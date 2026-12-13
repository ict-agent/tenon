#include "HipReduceNormTranslator.hpp"

#ifdef TENON_AMD_HAS_MLIR

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Value.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "tenon-mlir/Dialects/TenonHL/TenonHLOps.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <sstream>
#include <string>
#include <utility>

namespace tenon::amd::detail {
namespace {

using namespace mlir;
namespace thl = ::mlir::tenon::hl;

int32_t sdt_bytes(ScalarDType dt) {
  return (dt == ScalarDType::I64) ? 8 : ((dt == ScalarDType::F32 || dt == ScalarDType::I32 || dt == ScalarDType::U32) ? 4 : ((dt == ScalarDType::F16 || dt == ScalarDType::BF16 || dt == ScalarDType::I16) ? 2 : 1));
}
struct ArgInfo { std::string name; bool is_ptr = false, is_writable = false; ScalarDType dtype = ScalarDType::F32; int32_t align = 4; Type mlir_ty; };

ScalarDType to_sdt(Type ty) {
  if (auto mr = mlir::dyn_cast<MemRefType>(ty)) ty = mr.getElementType();
  if (ty.isF32()) return ScalarDType::F32; if (ty.isF16()) return ScalarDType::F16; if (ty.isBF16()) return ScalarDType::BF16;
  if (ty.isInteger(64)) return ScalarDType::I64; if (ty.isInteger(32)) return ty.isUnsignedInteger() ? ScalarDType::U32 : ScalarDType::I32;
  if (ty.isInteger(16)) return ScalarDType::I16; if (ty.isInteger(8)) return ScalarDType::I8; if (ty.isInteger(1)) return ScalarDType::Bool;
  return ScalarDType::F32;
}
std::string ptr_ctype(ScalarDType dt) { return (dt == ScalarDType::Bool) ? "uint8_t" : hip_scalar_ctype(dt); }
std::string scalar_arg_ctype(ScalarDType dt) {
  return (dt == ScalarDType::F32) ? "float" : ((dt == ScalarDType::I64) ? "int64_t" : ((dt == ScalarDType::U32) ? "uint32_t" : "int32_t"));
}
std::string lo_ascii(llvm::StringRef s) {
  std::string r; r.reserve(s.size()); for (char c : s) r.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c)))); return r;
}
bool name_looks_writable(llvm::StringRef n) {
  std::string s = lo_ascii(n);
  return s.find("out") != std::string::npos || s == "y" || s == "y_ptr" || s == "dst" || s == "dst_ptr" ||
         s.find("partial") != std::string::npos || s.find("stat") != std::string::npos || s.find("norm") != std::string::npos ||
         s == "loss" || s == "loss_ptr" || s == "sum_sq" || s == "sum_ptr";
}
std::string emit_ld_base(const ArgInfo &a, const std::string &base, const std::string &idx) {
  std::string raw = base + "[" + idx + "]";
  if (a.dtype == ScalarDType::BF16) return "bf16_to_f32(" + raw + ")";
  if (a.dtype == ScalarDType::F16 || a.dtype == ScalarDType::I32 || a.dtype == ScalarDType::I64 || a.dtype == ScalarDType::Bool) return "static_cast<float>(" + raw + ")";
  return raw;
}
std::string emit_ld_f32(const ArgInfo &a, const std::string &idx) { return emit_ld_base(a, a.name, idx); }
std::string emit_st_f32(const ArgInfo &a, const std::string &idx, const std::string &val) {
  if (a.dtype == ScalarDType::BF16) return a.name + "[" + idx + "] = f32_to_bf16(" + val + ")";
  if (a.dtype == ScalarDType::F16) return a.name + "[" + idx + "] = static_cast<_Float16>(" + val + ")";
  return a.name + "[" + idx + "] = static_cast<" + ptr_ctype(a.dtype) + ">(" + val + ")";
}

// Uniform-barrier Wave64 helpers: never guard __syncthreads() inside conditional exits
// or threadIdx.x==0 branches so AMDGCN EXEC remains uniform at every s_barrier.
void emit_wave64_helpers(std::ostringstream &os, int64_t block_x, bool need_sum,
                         bool need_max, bool need_min, bool need_prod, bool need_welford,
                         bool need_sum64 = false, bool need_soft = false) {
  const int64_t waves = std::max<int64_t>(1, block_x / 64);
  auto emit_scalar_red = [&](const char *fn, const char *comb_shfl, const char *comb_arr) {
    os << "static __device__ __forceinline__ float " << fn << "(float v) {\n"
       << "  for (int o = 32; o >= 1; o >>= 1) v = " << comb_shfl << ";\n";
    if (waves > 1) {
      os << "  __shared__ float sw[" << waves << "];\n"
         << "  if ((threadIdx.x & 63) == 0) sw[threadIdx.x >> 6] = v;\n  __syncthreads();\n"
         << "  float r = sw[0]; for (int w = 1; w < " << waves << "; ++w) r = " << comb_arr << ";\n"
         << "  __syncthreads();\n  return r;\n";
    } else os << "  return v;\n";
    os << "}\n";
  };
  if (need_sum) emit_scalar_red("rn_blk_sum", "v + __shfl_xor(v, o, 64)", "r + sw[w]");
  if (need_max) emit_scalar_red("rn_blk_max", "fmaxf(v, __shfl_xor(v, o, 64))", "fmaxf(r, sw[w])");
  if (need_min) emit_scalar_red("rn_blk_min", "fminf(v, __shfl_xor(v, o, 64))", "fminf(r, sw[w])");
  if (need_prod) emit_scalar_red("rn_blk_prod", "v * __shfl_xor(v, o, 64)", "r * sw[w]");
  if (need_sum64) {
    os << "static __device__ __forceinline__ double rn_blk_sum_f64(double v) {\n"
       << "  union U { double d; uint32_t u[2]; };\n"
       << "  for (int o = 32; o >= 1; o >>= 1) { U c{v}, n; n.u[0] = __shfl_xor(c.u[0], o, 64); n.u[1] = __shfl_xor(c.u[1], o, 64); v += n.d; }\n";
    if (waves > 1)
      os << "  __shared__ double sd64[" << waves << "];\n"
         << "  if ((threadIdx.x & 63) == 0) sd64[threadIdx.x >> 6] = v;\n  __syncthreads();\n"
         << "  double r = sd64[0]; for (int w = 1; w < " << waves << "; ++w) r += sd64[w];\n  __syncthreads();\n  return r;\n}\n";
    else os << "  return v;\n}\n";
  }
  if (need_welford) {
    os << "struct RnWelford { float mean, m2, cnt; };\n"
       << "static __device__ __forceinline__ void rn_welford_merge(RnWelford &a, float mb, float m2b, float cb) {\n"
       << "  float tot = a.cnt + cb; bool ok = (tot > 0.0f && cb > 0.0f);\n"
       << "  float safe_tot = ok ? tot : 1.0f, ratio = ok ? (cb / safe_tot) : 0.0f, d = mb - a.mean;\n"
       << "  a.mean = ok ? (a.mean + d * ratio) : a.mean; a.m2 = ok ? (a.m2 + m2b + d * d * (a.cnt * ratio)) : a.m2;\n"
       << "  a.cnt = ok ? tot : a.cnt;\n}\n"
       << "static __device__ __forceinline__ RnWelford rn_blk_welford(RnWelford w) {\n"
       << "  for (int o = 32; o >= 1; o >>= 1) rn_welford_merge(w, __shfl_xor(w.mean, o, 64), __shfl_xor(w.m2, o, 64), __shfl_xor(w.cnt, o, 64));\n";
    if (waves > 1) {
      os << "  __shared__ float sm[" << waves << "], s2[" << waves << "], sc[" << waves << "];\n"
         << "  if ((threadIdx.x & 63) == 0) { int wid = threadIdx.x >> 6; sm[wid] = w.mean; s2[wid] = w.m2; sc[wid] = w.cnt; }\n  __syncthreads();\n"
         << "  RnWelford acc{sm[0], s2[0], sc[0]}; for (int i = 1; i < " << waves << "; ++i) rn_welford_merge(acc, sm[i], s2[i], sc[i]);\n  __syncthreads();\n  return acc;\n";
    } else os << "  return w;\n";
    os << "}\n";
  }
  if (need_soft) {
    os << "struct RnSoft { float m, d; };\n"
       << "static __device__ __forceinline__ float rn_esum4(float4 v, float m) {\n"
       << "  return ((v.x > -INFINITY) ? __expf(fmaxf(-100.0f, v.x - m)) : 0.0f) +\n"
       << "         ((v.y > -INFINITY) ? __expf(fmaxf(-100.0f, v.y - m)) : 0.0f) +\n"
       << "         ((v.z > -INFINITY) ? __expf(fmaxf(-100.0f, v.z - m)) : 0.0f) +\n"
       << "         ((v.w > -INFINITY) ? __expf(fmaxf(-100.0f, v.w - m)) : 0.0f);\n}\n"
       << "static __device__ __forceinline__ void rn_soft_comb(RnSoft &a, float mb, float db) {\n"
       << "  bool ha = (a.d > 0.0f), hb = (db > 0.0f);\n"
       << "  float nm = (ha && hb) ? fmaxf(a.m, mb) : (ha ? a.m : (hb ? mb : -INFINITY));\n"
       << "  float ea = ha ? __expf(fmaxf(-100.0f, a.m - nm)) : 0.0f, eb = hb ? __expf(fmaxf(-100.0f, mb - nm)) : 0.0f;\n"
       << "  a.d = a.d * ea + db * eb; a.m = nm;\n}\n"
       << "static __device__ __forceinline__ void rn_soft_f4(RnSoft &a, float4 v) {\n"
       << "  float m4 = fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w));\n"
       << "  if (m4 > -INFINITY) { float nm = (a.d > 0.0f) ? fmaxf(a.m, m4) : m4;\n"
       << "    float sc = (a.d > 0.0f) ? __expf(fmaxf(-100.0f, a.m - nm)) : 0.0f;\n"
       << "    a.d = a.d * sc + rn_esum4(v, nm); a.m = nm; }\n}\n"
       << "static __device__ __forceinline__ void rn_soft_m16(RnSoft &a, float4 v0, float4 v1, float4 v2, float4 v3) {\n"
       << "  float m0 = fmaxf(fmaxf(v0.x, v0.y), fmaxf(v0.z, v0.w)), m1 = fmaxf(fmaxf(v1.x, v1.y), fmaxf(v1.z, v1.w));\n"
       << "  float m2 = fmaxf(fmaxf(v2.x, v2.y), fmaxf(v2.z, v2.w)), m3 = fmaxf(fmaxf(v3.x, v3.y), fmaxf(v3.z, v3.w));\n"
       << "  float m16 = fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));\n"
       << "  if (m16 > -INFINITY) { float nm = (a.d > 0.0f) ? fmaxf(a.m, m16) : m16;\n"
       << "    float sc = (a.d > 0.0f) ? __expf(fmaxf(-100.0f, a.m - nm)) : 0.0f;\n"
       << "    a.d = a.d * sc + (rn_esum4(v0, nm) + rn_esum4(v1, nm) + rn_esum4(v2, nm) + rn_esum4(v3, nm)); a.m = nm; }\n}\n"
       << "static __device__ __forceinline__ RnSoft rn_blk_soft(RnSoft s) {\n"
       << "  for (int o = 32; o >= 1; o >>= 1) rn_soft_comb(s, __shfl_xor(s.m, o, 64), __shfl_xor(s.d, o, 64));\n";
    if (waves > 1) {
      os << "  __shared__ float sm[" << waves << "], sd[" << waves << "];\n"
         << "  if ((threadIdx.x & 63) == 0) { int wid = threadIdx.x >> 6; sm[wid] = s.m; sd[wid] = s.d; }\n  __syncthreads();\n"
         << "  RnSoft acc{sm[0], sd[0]}; for (int i = 1; i < " << waves << "; ++i) rn_soft_comb(acc, sm[i], sd[i]);\n  __syncthreads();\n  return acc;\n";
    } else os << "  return s;\n";
    os << "}\n"
       << "template <int K4>\nstatic __device__ __forceinline__ float rn_lse_reg_f4(const float* __restrict__ xp, int64_t D4, int64_t tid, float *out_mx) {\n"
       << "  float4 r[K4]; float lmax = -INFINITY;\n  #pragma unroll\n"
       << "  for (int k = 0; k < K4; ++k) { int64_t c4 = tid + static_cast<int64_t>(k) * " << block_x << ";\n"
       << "    if (c4 < D4) { float4 v = *reinterpret_cast<const float4*>(xp + (c4 << 2)); r[k] = v; lmax = fmaxf(lmax, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w))); } }\n"
       << "  float mx = rn_blk_max(lmax); mx = (mx > -INFINITY) ? mx : 0.0f; float lsum = 0.0f;\n  #pragma unroll\n"
       << "  for (int k = 0; k < K4; ++k) { int64_t c4 = tid + static_cast<int64_t>(k) * " << block_x << "; if (c4 < D4) lsum += rn_esum4(r[k], mx); }\n"
       << "  *out_mx = mx; return logf(fmaxf(rn_blk_sum(lsum), 1e-20f));\n}\n";
  }
}

struct RnTranslator {
  func::FuncOp entry;
  const AmdTargetSpec &spec;
  int64_t block_x = 256;
  int64_t stage_ce = -1;
  int64_t strided_kr_ce = 0;
  bool vec4 = true;
  bool stream_only = false;
  bool is_cdna3 = false;
  std::vector<ArgInfo> args;
  llvm::DenseMap<Value, size_t> val_to_arg;
  std::ostringstream helpers, body;
  std::string backend_path = "hip_reduce_norm";

  RnTranslator(func::FuncOp fn, const AmdTargetSpec &sp, const CompileOptions &opts) : entry(fn), spec(sp) {
    is_cdna3 = (spec.arch == AmdArch::Gfx942);
    bool sched_vec4 = true, has_sched_vec4 = false, sub_16b = false;
    if (auto rn = entry->getAttrOfType<DictionaryAttr>("amd.kb_rn_schedule")) {
      if (auto bx = rn.getAs<IntegerAttr>("block_x"))
        block_x = std::max<int64_t>(64, std::min<int64_t>(1024, bx.getInt()));
      if (auto v4 = rn.getAs<BoolAttr>("vec4")) { sched_vec4 = v4.getValue(); has_sched_vec4 = true; }
    }
    if (auto ce = entry->getAttrOfType<DictionaryAttr>("tenon.constexprs")) {
      for (const NamedAttribute &na : ce) {
        std::string lnm = lo_ascii(na.getName().str());
        if (lnm == "stream_only") {
          if (auto ba = mlir::dyn_cast<BoolAttr>(na.getValue())) stream_only = ba.getValue();
          else if (auto ia = mlir::dyn_cast<IntegerAttr>(na.getValue())) stream_only = (ia.getInt() != 0);
        } else if (lnm == "stage") {
          if (auto ia = mlir::dyn_cast<IntegerAttr>(na.getValue())) stage_ce = ia.getInt();
        } else if (lnm == "strided_kr") {
          if (auto ia = mlir::dyn_cast<IntegerAttr>(na.getValue())) strided_kr_ce = ia.getInt();
        }
      }
    }
    for (unsigned i = 0; i < entry.getNumArguments(); ++i) {
      BlockArgument arg = entry.getArgument(i);
      ArgInfo ai; ai.name = "arg" + std::to_string(i);
      if (auto nm = entry.getArgAttrOfType<StringAttr>(i, "tenon.name")) ai.name = nm.getValue().str();
      ai.mlir_ty = arg.getType(); ai.dtype = to_sdt(arg.getType()); ai.is_ptr = mlir::isa<MemRefType>(arg.getType());
      int32_t max_al = sdt_bytes(ai.dtype);
      bool has_al = false;
      for (const char *an : {"tenon.align", "tenon.alignment", "tenon.divisible_by", "tenon.divisibility"}) {
        if (auto al = entry.getArgAttrOfType<IntegerAttr>(i, an)) {
          max_al = std::max<int32_t>(max_al, static_cast<int32_t>(al.getInt()));
          has_al = true;
        }
      }
      ai.align = max_al;
      if (ai.is_ptr && ai.dtype == ScalarDType::F32 && has_al && max_al < 16) sub_16b = true;
      ai.is_writable = ai.is_ptr && name_looks_writable(ai.name);
      val_to_arg[arg] = args.size(); args.push_back(std::move(ai));
    }
    auto ov_bool = [&](llvm::StringRef k) -> std::optional<bool> {
      auto it = opts.pass_overrides.find(k.str());
      if (it == opts.pass_overrides.end()) return std::nullopt;
      std::string lo = lo_ascii(it->second);
      if (lo == "1" || lo == "true" || lo == "yes" || lo == "on") return true;
      if (lo == "0" || lo == "false" || lo == "no" || lo == "off") return false;
      return std::nullopt;
    };
    bool ov_off = ov_bool("disable_vec4").value_or(false) ||
                  (ov_bool("rn.vec4") == std::optional<bool>(false)) ||
                  (ov_bool("vec4") == std::optional<bool>(false));
    bool ov_on = (ov_bool("rn.vec4") == std::optional<bool>(true)) ||
                 (ov_bool("vec4") == std::optional<bool>(true));
    (void)has_sched_vec4; (void)sched_vec4;
    vec4 = ov_off ? false : (ov_on ? true : !sub_16b);
  }

  int find_arg_idx(Value v) const {
    for (int d = 0; d < 8 && v; ++d) {
      if (auto it = val_to_arg.find(v); it != val_to_arg.end()) return static_cast<int>(it->second);
      if (auto ic = v.getDefiningOp<arith::IndexCastOp>()) v = ic.getIn();
      else if (auto ex = v.getDefiningOp<arith::ExtSIOp>()) v = ex.getIn();
      else if (auto tr = v.getDefiningOp<arith::TruncIOp>()) v = tr.getIn();
      else if (auto mc = v.getDefiningOp<memref::CastOp>()) v = mc.getSource();
      else break;
    }
    return -1;
  }

  // Scalar params use `<name>_arg` in HIP signatures to avoid shadowing body locals.
  void split_inputs(ValueRange inputs, SmallVectorImpl<int> &ptrs,
                    SmallVectorImpl<std::string> &sc, SmallVectorImpl<int> *sc_idx = nullptr) {
    for (Value v : inputs) {
      int idx = find_arg_idx(v);
      if (idx >= 0) {
        if (args[idx].is_ptr) ptrs.push_back(idx);
        else {
          sc.push_back((args[idx].dtype == ScalarDType::F32)
                           ? ("(" + args[idx].name + "_arg)")
                           : ("static_cast<int64_t>(" + args[idx].name + "_arg)"));
          if (sc_idx) sc_idx->push_back(idx);
        }
      } else if (auto cst = v.getDefiningOp<arith::ConstantOp>()) {
        if (auto ia = mlir::dyn_cast<IntegerAttr>(cst.getValue())) {
          sc.push_back(std::to_string(ia.getInt()));
          if (sc_idx) sc_idx->push_back(-1);
        }
      }
    }
  }

  void mark_writable(int arg_idx) {
    if (arg_idx >= 0 && static_cast<size_t>(arg_idx) < args.size() && args[arg_idx].is_ptr) args[arg_idx].is_writable = true;
  }

  int pick_out_ptr(ArrayRef<int> ptrs, int fallback_pos) {
    for (int idx : ptrs) {
      std::string lo = lo_ascii(args[idx].name);
      if (lo.find("out") != std::string::npos || lo == "y" || lo == "y_ptr" ||
          lo == "dst" || lo == "loss" || lo == "loss_ptr") { mark_writable(idx); return idx; }
    }
    int pos = std::min<int>(fallback_pos, static_cast<int>(ptrs.size()) - 1);
    mark_writable(ptrs[pos]); return ptrs[pos];
  }

  int pick_by_name(ArrayRef<int> ptrs, ArrayRef<const char *> needles, int ex_a = -1, int ex_b = -1) {
    for (int idx : ptrs) {
      if (idx == ex_a || idx == ex_b) continue;
      std::string lo = lo_ascii(args[idx].name);
      for (const char *nd : needles) if (lo.find(nd) != std::string::npos) return idx;
    }
    return -1;
  }

  SmallVector<int, 4> remaining_ptrs(ArrayRef<int> ptrs, int x_i, int out_i) {
    SmallVector<int, 4> rem;
    for (int idx : ptrs) if (idx != x_i && idx != out_i) rem.push_back(idx);
    return rem;
  }

  bool f4_static_ok(std::initializer_list<const ArgInfo *> ptrs) const {
    if (!vec4) return false;
    for (const ArgInfo *p : ptrs) if (p && p->dtype != ScalarDType::F32) return false;
    return true;
  }
  std::string f4_guard(std::initializer_list<const ArgInfo *> ptrs, const std::string &extra = "true") const {
    if (!f4_static_ok(ptrs)) return "false";
    std::string mask_e;
    for (const ArgInfo *p : ptrs) {
      if (!p) continue;
      if (!mask_e.empty()) mask_e += " | ";
      mask_e += "reinterpret_cast<uintptr_t>(" + p->name + ")";
    }
    std::string c = mask_e.empty() ? extra : ("(((" + mask_e + ") & 15) == 0 && (" + extra + "))");
    return "__builtin_amdgcn_readfirstlane(static_cast<int>(" + c + "))";
  }
  // Runtime check allowing prefix+tail peel to 16B-align unaligned-row-start FP32 vectors.
  std::string f4_peel_guard(const ArgInfo &a, const ArgInfo *b, const std::string &off_e, const std::string &len_e) const {
    if (!f4_static_ok({&a, b})) return "false";
    std::string pa = "reinterpret_cast<uintptr_t>(" + a.name + " + (" + off_e + "))";
    std::string c = "((" + pa + " & 3) == 0) && ((" + len_e + ") >= 16)";
    if (b) {
      std::string pb = "reinterpret_cast<uintptr_t>(" + b->name + " + (" + off_e + "))";
      c += " && ((" + pa + " & 15) == (" + pb + " & 15))";
    }
    return "__builtin_amdgcn_readfirstlane(static_cast<int>(" + c + "))";
  }
  void emit_peel_vars(const std::string &ptr_e, const std::string &len_e, const char *pfx = "p", const char *ind = "  ") {
    body << ind << "const int64_t " << pfx << "_raw = (4 - static_cast<int64_t>((reinterpret_cast<uintptr_t>(" << ptr_e << ") >> 2) & 3u)) & 3,\n"
         << ind << "  " << pfx << "_pre = (" << pfx << "_raw < (" << len_e << ")) ? " << pfx << "_raw : (" << len_e << "),\n"
         << ind << "  " << pfx << "_n4 = ((" << len_e << ") - " << pfx << "_pre) >> 2, " << pfx << "_t0 = " << pfx << "_pre + (" << pfx << "_n4 << 2);\n";
  }
  void emit_k4_dispatch(const char *ind, const std::string &n4_e, const std::string &pre, const std::string &post) {
    int64_t mk4 = max_reg_k4();
    body << ind << "if (__builtin_amdgcn_readfirstlane(static_cast<int>((" << n4_e << ") <= " << block_x << "))) " << pre << "1" << post << ";\n"
         << ind << "else if (__builtin_amdgcn_readfirstlane(static_cast<int>((" << n4_e << ") <= " << (block_x * 4) << "))) " << pre << "4" << post << ";\n"
         << ind << "else if (__builtin_amdgcn_readfirstlane(static_cast<int>((" << n4_e << ") <= " << (block_x * 8) << "))) " << pre << "8" << post << ";\n"
         << ind << "else " << pre << mk4 << post << ";\n";
  }
  int64_t max_reg_k4() const { return (block_x <= 512) ? 16 : 8; }
  static std::string f4_ld(const ArgInfo &a, const std::string &off) { return "*reinterpret_cast<const float4*>(" + a.name + " + (" + off + "))"; }
  static std::string f4_st(const ArgInfo &a, const std::string &off, const std::string &v) { return "*reinterpret_cast<float4*>(" + a.name + " + (" + off + ")) = " + v; }
  std::string f4_st_nt(const ArgInfo &a, const std::string &off, const std::string &v, const std::string &nt_cond = "true") const {
    if (!is_cdna3) return f4_st(a, off, v);
    if (nt_cond == "true") return "rn_st_nt_f4(" + a.name + " + (" + off + "), " + v + ")";
    return "rn_st_nt_cond_f4(" + a.name + " + (" + off + "), " + v + ", " + nt_cond + ")";
  }

  // Compute row log-sum-exp `(mx, lse)` where `logsumexp = mx + lse`, using 1-read register cache or streaming/online vec4.
  void emit_soft_stats(const char *ind, const ArgInfo &x, const ArgInfo *out_p, const std::string &base_e, const std::string &len_e, const char *pfx) {
    bool f4s = f4_static_ok({&x, out_p});
    std::string ps(pfx);
    body << ind << "const bool f4_ok = " << f4_peel_guard(x, out_p, base_e, len_e) << ";\n";
    if (f4s) emit_peel_vars(x.name + " + (" + base_e + ")", len_e, pfx, ind);
    body << ind << "if (__builtin_amdgcn_readfirstlane(static_cast<int>((" << len_e << ") > 16384))) {\n"
         << ind << "  RnSoft st{-INFINITY, 0.0f};\n" << ind << "  if (f4_ok) {\n";
    if (f4s) {
      const int64_t u4_step = block_x * 4;
      body << ind << "    if (tid < " << pfx << "_pre) { float xv = " << emit_ld_f32(x, "(" + base_e + ") + tid") << "; rn_soft_comb(st, xv, (xv > -INFINITY) ? 1.0f : 0.0f); }\n"
           << ind << "    const int64_t " << pfx << "_u4_lim = " << pfx << "_n4 & ~int64_t(" << (u4_step - 1) << ");\n"
           << ind << "    const float *" << pfx << "_xal = static_cast<const float*>(__builtin_assume_aligned(" << x.name << " + (" << base_e << ") + " << pfx << "_pre, 16));\n"
           << ind << "    for (int64_t b4 = 0; __builtin_amdgcn_readfirstlane(static_cast<int>(b4 < " << pfx << "_u4_lim)); b4 += " << u4_step << ") {\n"
           << ind << "      int64_t off = (b4 + tid) << 2;\n"
           << ind << "      rn_soft_m16(st, *reinterpret_cast<const float4*>(" << pfx << "_xal + off), *reinterpret_cast<const float4*>(" << pfx << "_xal + off + " << (block_x * 4) << "), *reinterpret_cast<const float4*>(" << pfx << "_xal + off + " << (block_x * 8) << "), *reinterpret_cast<const float4*>(" << pfx << "_xal + off + " << (block_x * 12) << "));\n"
           << ind << "    }\n"
           << ind << "    for (int64_t tb = " << pfx << "_u4_lim; __builtin_amdgcn_readfirstlane(static_cast<int>(tb < " << pfx << "_n4)); tb += " << block_x << ") {\n"
           << ind << "      if (tb + tid < " << pfx << "_n4) rn_soft_f4(st, *reinterpret_cast<const float4*>(" << pfx << "_xal + ((tb + tid) << 2)));\n"
           << ind << "    }\n"
           << ind << "    if (tid < (" << len_e << ") - " << pfx << "_t0) { float xv = " << emit_ld_f32(x, "(" + base_e + ") + " + ps + "_t0 + tid") << "; rn_soft_comb(st, xv, (xv > -INFINITY) ? 1.0f : 0.0f); }\n";
    }
    body << ind << "  } else {\n"
         << ind << "    const int64_t " << pfx << "_dlim = (" << len_e << ") & ~int64_t(" << (block_x - 1) << ");\n"
         << ind << "    for (int64_t cb = 0; __builtin_amdgcn_readfirstlane(static_cast<int>(cb < " << pfx << "_dlim)); cb += " << block_x << ") { float xv = " << emit_ld_f32(x, "(" + base_e + ") + cb + tid") << "; rn_soft_comb(st, xv, (xv > -INFINITY) ? 1.0f : 0.0f); }\n"
         << ind << "    if (" << pfx << "_dlim + tid < (" << len_e << ")) { float xv = " << emit_ld_f32(x, "(" + base_e + ") + " + ps + "_dlim + tid") << "; rn_soft_comb(st, xv, (xv > -INFINITY) ? 1.0f : 0.0f); }\n"
         << ind << "  }\n"
         << ind << "  st = rn_blk_soft(st); " << pfx << "_mx = (st.m > -INFINITY) ? st.m : 0.0f; " << pfx << "_se = st.d;\n"
         << ind << "} else {\n" << ind << "  float lmax = -INFINITY;\n" << ind << "  if (f4_ok) {\n";
    if (f4s) {
      body << ind << "    if (tid < " << pfx << "_pre) lmax = fmaxf(lmax, " << emit_ld_f32(x, "(" + base_e + ") + tid") << ");\n"
           << ind << "    for (int64_t c4 = tid; c4 < " << pfx << "_n4; c4 += " << block_x << ") { float4 v = " << f4_ld(x, "(" + base_e + ") + " + ps + "_pre + (c4 << 2)") << "; lmax = fmaxf(lmax, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w))); }\n"
           << ind << "    if (tid < (" << len_e << ") - " << pfx << "_t0) lmax = fmaxf(lmax, " << emit_ld_f32(x, "(" + base_e + ") + " + ps + "_t0 + tid") << ");\n";
    }
    body << ind << "  } else { for (int64_t c = tid; c < (" << len_e << "); c += " << block_x << ") lmax = fmaxf(lmax, " << emit_ld_f32(x, "(" + base_e + ") + c") << "); }\n"
         << ind << "  " << pfx << "_mx = rn_blk_max(lmax); " << pfx << "_mx = (" << pfx << "_mx > -INFINITY) ? " << pfx << "_mx : 0.0f; float lsum = 0.0f;\n"
         << ind << "  if (f4_ok) {\n";
    if (f4s) {
      body << ind << "    if (tid < " << pfx << "_pre) lsum += __expf(" << emit_ld_f32(x, "(" + base_e + ") + tid") << " - " << pfx << "_mx);\n"
           << ind << "    for (int64_t c4 = tid; c4 < " << pfx << "_n4; c4 += " << block_x << ") lsum += rn_esum4(" << f4_ld(x, "(" + base_e + ") + " + ps + "_pre + (c4 << 2)") << ", " << pfx << "_mx);\n"
           << ind << "    if (tid < (" << len_e << ") - " << pfx << "_t0) lsum += __expf(" << emit_ld_f32(x, "(" + base_e + ") + " + ps + "_t0 + tid") << " - " << pfx << "_mx);\n";
    }
    body << ind << "  } else { for (int64_t c = tid; c < (" << len_e << "); c += " << block_x << ") lsum += __expf(" << emit_ld_f32(x, "(" + base_e + ") + c") << " - " << pfx << "_mx); }\n"
         << ind << "  " << pfx << "_se = rn_blk_sum(lsum);\n" << ind << "}\n";
  }
  void emit_lse_row(const char *ind, const ArgInfo &x, const std::string &base_e, const std::string &len_e, const char *pfx, bool compact = false) {
    body << ind << "float " << pfx << "_mx = 0.0f, " << pfx << "_se = 0.0f, " << pfx << "_log = 0.0f;\n";
    if (compact) {
      if (f4_static_ok({&x})) {
        body << ind << "if (" << f4_guard({&x}, "((" + len_e + ") & 3) == 0 && ((" + len_e + ") >> 2) <= " + std::to_string(block_x * 4)) << ") {\n"
             << ind << "  const int64_t D4 = (" << len_e + ") >> 2; const float *xp = " << x.name << " + (" << base_e << ");\n"
             << ind << "  if (__builtin_amdgcn_readfirstlane(static_cast<int>(D4 <= " << block_x << "))) " << pfx << "_log = rn_lse_reg_f4<1>(xp, D4, tid, &" << pfx << "_mx);\n"
             << ind << "  else " << pfx << "_log = rn_lse_reg_f4<4>(xp, D4, tid, &" << pfx << "_mx);\n"
             << ind << "} else ";
      }
      body << "{\n" << ind << "  const bool f4_ok = " << f4_peel_guard(x, nullptr, base_e, len_e) << ";\n";
      bool f4s = f4_static_ok({&x});
      if (f4s) emit_peel_vars(x.name + " + (" + base_e + ")", len_e, pfx, (std::string(ind) + "  ").c_str());
      std::string ps(pfx);
      body << ind << "  float lmax = -INFINITY;\n" << ind << "  if (f4_ok) {\n";
      if (f4s) {
        body << ind << "    if (tid < " << pfx << "_pre) lmax = fmaxf(lmax, " << emit_ld_f32(x, "(" + base_e + ") + tid") << ");\n"
             << ind << "    for (int64_t c4 = tid; c4 < " << pfx << "_n4; c4 += " << block_x << ") { float4 v = " << f4_ld(x, "(" + base_e + ") + " + ps + "_pre + (c4 << 2)") << "; lmax = fmaxf(lmax, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w))); }\n"
             << ind << "    if (tid < (" << len_e << ") - " << pfx << "_t0) lmax = fmaxf(lmax, " << emit_ld_f32(x, "(" + base_e + ") + " + ps + "_t0 + tid") << ");\n";
      }
      body << ind << "  } else { for (int64_t c = tid; c < (" << len_e << "); c += " << block_x << ") lmax = fmaxf(lmax, " << emit_ld_f32(x, "(" + base_e + ") + c") << "); }\n"
           << ind << "  " << pfx << "_mx = rn_blk_max(lmax); " << pfx << "_mx = (" << pfx << "_mx > -INFINITY) ? " << pfx << "_mx : 0.0f; float lsum = 0.0f;\n"
           << ind << "  if (f4_ok) {\n";
      if (f4s) {
        body << ind << "    if (tid < " << pfx << "_pre) lsum += __expf(" << emit_ld_f32(x, "(" + base_e + ") + tid") << " - " << pfx << "_mx);\n"
             << ind << "    for (int64_t c4 = tid; c4 < " << pfx << "_n4; c4 += " << block_x << ") lsum += rn_esum4(" << f4_ld(x, "(" + base_e + ") + " + ps + "_pre + (c4 << 2)") << ", " << pfx << "_mx);\n"
             << ind << "    if (tid < (" << len_e << ") - " << pfx << "_t0) lsum += __expf(" << emit_ld_f32(x, "(" + base_e + ") + " + ps + "_t0 + tid") << " - " << pfx << "_mx);\n";
      }
      body << ind << "  } else { for (int64_t c = tid; c < (" << len_e << "); c += " << block_x << ") lsum += __expf(" << emit_ld_f32(x, "(" + base_e + ") + c") << " - " << pfx << "_mx); }\n"
           << ind << "  " << pfx << "_se = rn_blk_sum(lsum); " << pfx << "_log = logf(fmaxf(" << pfx << "_se, 1e-20f));\n" << ind << "}\n";
      return;
    }
    if (f4_static_ok({&x})) {
      body << ind << "if (" << f4_guard({&x}, "((" + len_e + ") & 3) == 0 && ((" + len_e + ") >> 2) <= " + std::to_string(block_x * max_reg_k4())) << ") {\n"
           << ind << "  const int64_t D4 = (" << len_e + ") >> 2; const float *xp = " << x.name << " + (" << base_e << ");\n";
      emit_k4_dispatch((std::string(ind) + "  ").c_str(), "D4", std::string(pfx) + "_log = rn_lse_reg_f4<", ">(xp, D4, tid, &" + std::string(pfx) + "_mx)");
      body << ind << "} else ";
    }
    body << "{\n";
    emit_soft_stats((std::string(ind) + "  ").c_str(), x, nullptr, base_e, len_e, pfx);
    body << ind << "  " << pfx << "_log = logf(fmaxf(" << pfx << "_se, 1e-20f));\n" << ind << "}\n";
  }

  bool emit_online_softmax(thl::OnlineSoftmaxOp op) {
    SmallVector<int, 4> ptrs; SmallVector<std::string, 4> sc;
    split_inputs(op.getInputs(), ptrs, sc);
    if (ptrs.size() < 2 || sc.empty()) return false;
    const ArgInfo &x = args[ptrs[0]];
    int out_i = pick_out_ptr(ptrs, 1); const ArgInfo &out = args[out_i];
    std::string post_kind;
    if (auto pka = entry->getAttrOfType<StringAttr>("tenon.softmax_post")) post_kind = pka.getValue().str();
    const bool post_cbs = (post_kind == "chbias_scale_sig" && ptrs.size() >= 3 && sc.size() >= 4);
    if (!post_kind.empty() && !post_cbs) return false;
    const ArgInfo *bias_p = post_cbs ? &args[ptrs[2]] : nullptr;
    if (post_cbs && bias_p->dtype != ScalarDType::F32) return false;
    const bool is_log = op.getLogSoftmax();
    const int64_t waves = std::max<int64_t>(1, block_x / 64);
    const bool f4_stat = f4_static_ok({&x, &out}) && (!post_cbs || bias_p->dtype == ScalarDType::F32);

    if (sc.size() >= 3) {
      std::string sh_par = (waves > 1) ? ", float4 *sh" : "";
      std::string sh_arg = (waves > 1) ? ", soft_sh" : "";
      if (f4_stat) {
        helpers << "template <int KR, bool IS_LOG, bool POST_CBS = false>\n"
                << "static __device__ __forceinline__ void rn_soft_strided_f4("
                << "const float* __restrict__ xp, float* __restrict__ op, int64_t outer, int64_t R, int64_t inner" << sh_par
                << ", const float* __restrict__ bp = nullptr, float post_sc = 1.0f) {\n"
                << "  const int64_t nt = (inner + 255) >> 8, tot = outer * nt;\n"
                << "  const int32_t lid = static_cast<int32_t>(threadIdx.x) & 63, wid = static_cast<int32_t>(threadIdx.x) >> 6;\n";
        if (waves > 1)
          helpers << "  float4 (*sm)[64] = reinterpret_cast<float4(*)[64]>(sh);\n"
                  << "  float4 (*sd)[64] = sm + " << waves << ";\n";
        helpers << "  for (int64_t t = static_cast<int64_t>(blockIdx.x); __builtin_amdgcn_readfirstlane(static_cast<int>(t < tot)); t += static_cast<int64_t>(gridDim.x)) {\n"
                << "    const int64_t oi = t / nt, raw_c0 = ((t % nt) << 8) + (static_cast<int64_t>(lid) << 2);\n"
                << "    const int64_t c0 = (raw_c0 + 4 <= inner) ? raw_c0 : (inner - 4);\n"
                << "    const int64_t nk_raw = (R - wid + " << (waves - 1) << ") / " << waves << ";\n"
                << "    const int nk = (raw_c0 < inner && wid < R) ? (nk_raw < KR ? static_cast<int>(nk_raw) : KR) : 0;\n"
                << "    const int64_t base_off = (oi * R + wid) * inner + c0, rstride = static_cast<int64_t>(" << waves << ") * inner;\n"
                << "    float4 reg[KR], lm = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);\n"
                << "    #pragma unroll\n    for (int k = 0; k < KR; ++k) {\n"
                << "      if (k < nk) { const rn_ufloat4 u = *reinterpret_cast<const rn_ufloat4*>(xp + base_off + static_cast<int64_t>(k) * rstride);\n"
                << "        float4 v = make_float4(u.x, u.y, u.z, u.w); reg[k] = v; lm.x = fmaxf(lm.x, v.x); lm.y = fmaxf(lm.y, v.y); lm.z = fmaxf(lm.z, v.z); lm.w = fmaxf(lm.w, v.w); }\n    }\n";
        if (waves > 1) {
          helpers << "    sm[wid][lid] = lm; __syncthreads(); float4 mx = sm[0][lid];\n"
                  << "    for (int w = 1; w < " << waves << "; ++w) { float4 m = sm[w][lid]; mx.x = fmaxf(mx.x, m.x); mx.y = fmaxf(mx.y, m.y); mx.z = fmaxf(mx.z, m.z); mx.w = fmaxf(mx.w, m.w); }\n";
        } else helpers << "    float4 mx = lm;\n";
        helpers << "    mx.x = (mx.x > -INFINITY) ? mx.x : 0.0f; mx.y = (mx.y > -INFINITY) ? mx.y : 0.0f; mx.z = (mx.z > -INFINITY) ? mx.z : 0.0f; mx.w = (mx.w > -INFINITY) ? mx.w : 0.0f;\n"
                << "    float4 ls = make_float4(0.0f, 0.0f, 0.0f, 0.0f);\n"
                << "    #pragma unroll\n    for (int k = 0; k < KR; ++k) {\n"
                << "      if (k < nk) { float4 v = reg[k], e = make_float4(__expf(v.x - mx.x), __expf(v.y - mx.y), __expf(v.z - mx.z), __expf(v.w - mx.w));\n"
                << "        ls.x += e.x; ls.y += e.y; ls.z += e.z; ls.w += e.w; if (!IS_LOG) reg[k] = e; }\n    }\n";
        if (waves > 1) {
          helpers << "    sd[wid][lid] = ls; __syncthreads(); float4 se = sd[0][lid];\n"
                  << "    for (int w = 1; w < " << waves << "; ++w) { float4 s = sd[w][lid]; se.x += s.x; se.y += s.y; se.z += s.z; se.w += s.w; }\n";
        } else helpers << "    float4 se = ls;\n";
        helpers << "    float4 f = IS_LOG ? make_float4(logf(fmaxf(se.x, 1e-20f)), logf(fmaxf(se.y, 1e-20f)), logf(fmaxf(se.z, 1e-20f)), logf(fmaxf(se.w, 1e-20f)))\n"
                << "                      : make_float4(1.0f / fmaxf(se.x, 1e-20f), 1.0f / fmaxf(se.y, 1e-20f), 1.0f / fmaxf(se.z, 1e-20f), 1.0f / fmaxf(se.w, 1e-20f));\n"
                << "    #pragma unroll\n    for (int k = 0; k < KR; ++k) {\n"
                << "      if (k < nk) { float4 v = reg[k];\n"
                << "        float ox = IS_LOG ? (v.x - mx.x - f.x) : (v.x * f.x), oy = IS_LOG ? (v.y - mx.y - f.y) : (v.y * f.y);\n"
                << "        float oz = IS_LOG ? (v.z - mx.z - f.z) : (v.z * f.z), ow = IS_LOG ? (v.w - mx.w - f.w) : (v.w * f.w);\n"
                << "        if constexpr (POST_CBS) { float bv = bp[wid + static_cast<int64_t>(k) * " << waves << "];\n"
                << "          ox = 1.0f / (1.0f + __expf(-((ox + bv) * post_sc))); oy = 1.0f / (1.0f + __expf(-((oy + bv) * post_sc)));\n"
                << "          oz = 1.0f / (1.0f + __expf(-((oz + bv) * post_sc))); ow = 1.0f / (1.0f + __expf(-((ow + bv) * post_sc))); }\n"
                << "        *reinterpret_cast<rn_ufloat4*>(op + base_off + static_cast<int64_t>(k) * rstride) = rn_ufloat4{ox, oy, oz, ow}; }\n    }\n  }\n}\n";
      }
      helpers << "template <int KR, bool IS_LOG, bool POST_CBS = false>\n"
              << "static __device__ __forceinline__ void rn_soft_strided_sc("
              << "const " << ptr_ctype(x.dtype) << "* __restrict__ xp, " << ptr_ctype(out.dtype) << "* __restrict__ op, int64_t outer, int64_t R, int64_t inner" << sh_par
              << ", const float* __restrict__ bp = nullptr, float post_sc = 1.0f) {\n"
              << "  const int64_t nt = (inner + 63) >> 6, tot = outer * nt;\n"
              << "  const int32_t lid = static_cast<int32_t>(threadIdx.x) & 63, wid = static_cast<int32_t>(threadIdx.x) >> 6;\n";
      if (waves > 1)
        helpers << "  float (*sm)[64] = reinterpret_cast<float(*)[64]>(sh);\n"
                << "  float (*sd)[64] = sm + " << waves << ";\n";
      helpers << "  for (int64_t t = static_cast<int64_t>(blockIdx.x); __builtin_amdgcn_readfirstlane(static_cast<int>(t < tot)); t += static_cast<int64_t>(gridDim.x)) {\n"
              << "    const int64_t oi = t / nt, ii = (t % nt) * 64 + lid;\n"
              << "    const int64_t nk_raw = (R - wid + " << (waves - 1) << ") / " << waves << ";\n"
              << "    const int nk = (ii < inner && wid < R) ? (nk_raw < KR ? static_cast<int>(nk_raw) : KR) : 0;\n"
              << "    const int64_t base_off = (oi * R + wid) * inner + ii, rstride = static_cast<int64_t>(" << waves << ") * inner;\n"
              << "    float reg[KR], lm = -INFINITY;\n"
              << "    #pragma unroll\n    for (int k = 0; k < KR; ++k) {\n"
              << "      if (k < nk) { float v = " << emit_ld_base(x, "xp", "base_off + static_cast<int64_t>(k) * rstride") << "; reg[k] = v; lm = fmaxf(lm, v); }\n    }\n";
      if (waves > 1) helpers << "    sm[wid][lid] = lm; __syncthreads(); float mx = sm[0][lid]; for (int w = 1; w < " << waves << "; ++w) mx = fmaxf(mx, sm[w][lid]);\n";
      else helpers << "    float mx = lm;\n";
      helpers << "    mx = (mx > -INFINITY) ? mx : 0.0f; float ls = 0.0f;\n"
              << "    #pragma unroll\n    for (int k = 0; k < KR; ++k) {\n"
              << "      if (k < nk) { float e = __expf(reg[k] - mx); ls += e; if (!IS_LOG) reg[k] = e; }\n    }\n";
      if (waves > 1) helpers << "    sd[wid][lid] = ls; __syncthreads(); float se = sd[0][lid]; for (int w = 1; w < " << waves << "; ++w) se += sd[w][lid];\n";
      else helpers << "    float se = ls;\n";
      helpers << "    float fac = IS_LOG ? logf(fmaxf(se, 1e-20f)) : (1.0f / fmaxf(se, 1e-20f));\n"
              << "    #pragma unroll\n    for (int k = 0; k < KR; ++k) {\n"
              << "      if (k < nk) { float ov = IS_LOG ? (reg[k] - mx - fac) : (reg[k] * fac);\n"
              << "        if constexpr (POST_CBS) { float bv = bp[wid + static_cast<int64_t>(k) * " << waves << "]; ov = 1.0f / (1.0f + __expf(-((ov + bv) * post_sc))); }\n"
              << "        " << (out.dtype == ScalarDType::BF16 ? "op[base_off + static_cast<int64_t>(k) * rstride] = f32_to_bf16(ov);"
                              : (out.dtype == ScalarDType::F16 ? "op[base_off + static_cast<int64_t>(k) * rstride] = static_cast<_Float16>(ov);"
                                                               : "op[base_off + static_cast<int64_t>(k) * rstride] = static_cast<" + ptr_ctype(out.dtype) + ">(ov);")) << " }\n    }\n  }\n}\n";

      std::string post_args = post_cbs ? (", " + bias_p->name + ", " + sc[3]) : ", nullptr, 1.0f";
      body << "  const int64_t outer = " << sc[0] << ", R = " << sc[1] << ", inner = " << sc[2] << ", total = outer * inner;\n"
           << "  if (__builtin_amdgcn_readfirstlane(static_cast<int>(R <= 0 || inner <= 0 || total <= 0))) return;\n  const int64_t tid = static_cast<int64_t>(threadIdx.x), b0 = static_cast<int64_t>(blockIdx.x) * " << block_x
           << ", st = static_cast<int64_t>(gridDim.x) * " << block_x << ";\n";
      if (f4_stat && (strided_kr_ce == 4 || strided_kr_ce == 8 || strided_kr_ce == 16)) {
        if (waves > 1)
          body << "  __shared__ float4 soft_sh[" << (2 * waves * 64) << "];\n";
        body << "  rn_soft_strided_f4<" << strided_kr_ce << ", " << (is_log ? "true" : "false") << ", " << (post_cbs ? "true" : "false") << ">(" << x.name << ", " << out.name << ", outer, R, inner" << sh_arg << post_args << ");\n  return;\n";
        return true;
      }
      if (strided_kr_ce == -16) {
        if (waves > 1)
          body << "  __shared__ float4 soft_sh[" << (2 * waves * 64) << "];\n";
        body << "  rn_soft_strided_sc<16, " << (is_log ? "true" : "false") << ", " << (post_cbs ? "true" : "false") << ">(" << x.name << ", " << out.name << ", outer, R, inner" << sh_arg << post_args << ");\n  return;\n";
        return true;
      }
      body << "  const bool f4_ok = " << f4_guard({&x, &out}, "(inner & 3) == 0") << ";\n";
      if (waves > 1)
        body << "  __shared__ float4 soft_sh[" << (2 * waves * 64) << "];\n";
      if (f4_stat && strided_kr_ce == 0) {
        body << "  if (__builtin_amdgcn_readfirstlane(static_cast<int>(inner >= 256 && R <= " << (16 * waves) << "))) {\n"
             << "    rn_soft_strided_f4<16, " << (is_log ? "true" : "false") << ", " << (post_cbs ? "true" : "false") << ">(" << x.name << ", " << out.name << ", outer, R, inner" << sh_arg << post_args << ");\n"
             << "    return;\n  }\n";
      }
      if (!f4_stat && strided_kr_ce == 0) {
        body << "  if (__builtin_amdgcn_readfirstlane(static_cast<int>(inner >= 64 && R <= " << (16 * waves) << "))) {\n"
             << "    rn_soft_strided_sc<16, " << (is_log ? "true" : "false") << ", " << (post_cbs ? "true" : "false") << ">(" << x.name << ", " << out.name << ", outer, R, inner" << sh_arg << post_args << ");\n"
             << "    return;\n  }\n";
      }
      body << "  if (f4_ok) {\n"
           << "    const int64_t I4 = inner >> 2, tot4 = outer * I4; const uint32_t i4_u = static_cast<uint32_t>(I4);\n"
           << "    for (int64_t i4 = b0 + tid; i4 < tot4; i4 += st) {\n"
           << "      const uint32_t bu = static_cast<uint32_t>(i4); const int64_t oi = static_cast<int64_t>(bu / i4_u), col4 = (oi * R) * inner + (static_cast<int64_t>(bu % i4_u) << 2);\n"
           << "      float mx = -INFINITY, my = -INFINITY, mz = -INFINITY, mw = -INFINITY, sx = 0.0f, sy = 0.0f, sz = 0.0f, sw = 0.0f;\n"
           << "      for (int64_t r = 0; r < R; ++r) {\n"
           << "        float4 v = " << f4_ld(x, "col4 + r * inner") << ";\n"
           << "        float nx = fmaxf(mx, v.x), ny = fmaxf(my, v.y), nz = fmaxf(mz, v.z), nw = fmaxf(mw, v.w);\n"
           << "        sx = (mx > -INFINITY ? sx * __expf(fmaxf(-100.0f, mx - nx)) : 0.0f) + (v.x > -INFINITY ? __expf(fmaxf(-100.0f, v.x - nx)) : 0.0f);\n"
           << "        sy = (my > -INFINITY ? sy * __expf(fmaxf(-100.0f, my - ny)) : 0.0f) + (v.y > -INFINITY ? __expf(fmaxf(-100.0f, v.y - ny)) : 0.0f);\n"
           << "        sz = (mz > -INFINITY ? sz * __expf(fmaxf(-100.0f, mz - nz)) : 0.0f) + (v.z > -INFINITY ? __expf(fmaxf(-100.0f, v.z - nz)) : 0.0f);\n"
           << "        sw = (mw > -INFINITY ? sw * __expf(fmaxf(-100.0f, mw - nw)) : 0.0f) + (v.w > -INFINITY ? __expf(fmaxf(-100.0f, v.w - nw)) : 0.0f);\n"
           << "        mx = nx; my = ny; mz = nz; mw = nw;\n"
           << "      }\n"
           << "      mx = (mx > -INFINITY) ? mx : 0.0f; my = (my > -INFINITY) ? my : 0.0f; mz = (mz > -INFINITY) ? mz : 0.0f; mw = (mw > -INFINITY) ? mw : 0.0f;\n"
           << (is_log ? "      float fx = logf(fmaxf(sx, 1e-20f)), fy = logf(fmaxf(sy, 1e-20f)), fz = logf(fmaxf(sz, 1e-20f)), fw = logf(fmaxf(sw, 1e-20f));\n"
                      : "      float fx = 1.0f / fmaxf(sx, 1e-20f), fy = 1.0f / fmaxf(sy, 1e-20f), fz = 1.0f / fmaxf(sz, 1e-20f), fw = 1.0f / fmaxf(sw, 1e-20f);\n")
           << "      for (int64_t r = 0; r < R; ++r) { int64_t off = col4 + r * inner; float4 v = " << f4_ld(x, "off") << "; ";
      if (post_cbs) {
        body << "float bv = " << bias_p->name << "[r], ps = " << sc[3] << "; "
             << "float ox = 1.0f / (1.0f + __expf(-((__expf(v.x - mx) * fx + bv) * ps))), oy = 1.0f / (1.0f + __expf(-((__expf(v.y - my) * fy + bv) * ps))), "
             << "oz = 1.0f / (1.0f + __expf(-((__expf(v.z - mz) * fz + bv) * ps))), ow = 1.0f / (1.0f + __expf(-((__expf(v.w - mw) * fw + bv) * ps))); "
             << f4_st(out, "off", "make_float4(ox, oy, oz, ow)") << "; }\n    }\n";
      } else {
        body << f4_st(out, "off", is_log ? "make_float4(v.x - mx - fx, v.y - my - fy, v.z - mz - fz, v.w - mw - fw)"
                                        : "make_float4(__expf(v.x - mx) * fx, __expf(v.y - my) * fy, __expf(v.z - mz) * fz, __expf(v.w - mw) * fw)") << "; }\n    }\n";
      }
      body << "  } else {\n    const uint32_t in_u = static_cast<uint32_t>(inner);\n"
           << "    for (int64_t bid = b0 + tid; bid < total; bid += st) {\n"
           << "      const uint32_t bu = static_cast<uint32_t>(bid); const int64_t oi = static_cast<int64_t>(bu / in_u), ii = static_cast<int64_t>(bu % in_u);\n"
           << "      float m = -INFINITY, d = 0.0f;\n      for (int64_t r = 0; r < R; ++r) m = fmaxf(m, " << emit_ld_f32(x, "(oi * R + r) * inner + ii") << ");\n"
           << "      m = (m > -INFINITY) ? m : 0.0f;\n      for (int64_t r = 0; r < R; ++r) d += __expf(" << emit_ld_f32(x, "(oi * R + r) * inner + ii") << " - m);\n"
           << (is_log ? "      float lnd = logf(fmaxf(d, 1e-20f));\n" : "      float invd = 1.0f / fmaxf(d, 1e-20f);\n")
           << "      for (int64_t r = 0; r < R; ++r) { int64_t off = (oi * R + r) * inner + ii; float xv = " << emit_ld_f32(x, "off") << "; ";
      if (post_cbs) {
        body << "float u = (__expf(xv - m) * invd + " << bias_p->name << "[r]) * " << sc[3] << "; "
             << emit_st_f32(out, "off", "1.0f / (1.0f + __expf(-u))") << "; }\n    }\n  }\n";
      } else {
        body << emit_st_f32(out, "off", is_log ? "xv - m - lnd" : "__expf(xv - m) * invd") << "; }\n    }\n  }\n";
      }
      return true;
    }

    if (sc.size() == 2 && stage_ce == 2 && ptrs.size() >= 3) {
      int st_i = pick_by_name(ptrs, {"stat", "partial", "buf"}, ptrs[0], out_i);
      if (st_i < 0) { auto rem_s = remaining_ptrs(ptrs, ptrs[0], out_i); if (!rem_s.empty()) st_i = rem_s[0]; }
      if (st_i >= 0) {
        body << "  const int64_t N_rows = " << sc[0] << ", D = " << sc[1] << ", row = static_cast<int64_t>(blockIdx.x);\n"
             << "  if (__builtin_amdgcn_readfirstlane(static_cast<int>(row >= N_rows || D <= 0))) return;\n"
             << "  const int64_t base = row * D, tid = static_cast<int64_t>(threadIdx.x);\n"
             << "  const float sm_mx = " << emit_ld_f32(args[st_i], "row * 2") << ", fac = " << emit_ld_f32(args[st_i], "row * 2 + 1") << ";\n"
             << "  const bool f4_ok = " << f4_peel_guard(x, &out, "base", "D") << ";\n";
        if (f4_stat) emit_peel_vars(x.name + " + base", "D", "sm");
        body << "  if (f4_ok) {\n";
        if (f4_stat) {
          const int64_t w_step = block_x * 4;
          auto wr_k = [&](int k) {
            std::string vn = "v" + std::to_string(k);
            return is_log ? ("make_float4(" + vn + ".x-sm_mx-fac, " + vn + ".y-sm_mx-fac, " + vn + ".z-sm_mx-fac, " + vn + ".w-sm_mx-fac)")
                          : ("make_float4(__expf(" + vn + ".x-sm_mx)*fac, __expf(" + vn + ".y-sm_mx)*fac, __expf(" + vn + ".z-sm_mx)*fac, __expf(" + vn + ".w-sm_mx)*fac)");
          };
          body << "    if (tid < sm_pre) { float xv = " << emit_ld_f32(x, "base + tid") << "; " << emit_st_f32(out, "base + tid", is_log ? "xv - sm_mx - fac" : "__expf(xv - sm_mx) * fac") << "; }\n"
               << "    const int64_t w_ulim = sm_n4 & ~int64_t(" << (w_step - 1) << ");\n"
               << "    const float *sm_xal = static_cast<const float*>(__builtin_assume_aligned(" << x.name << " + base + sm_pre, 16));\n"
               << "    float *sm_oal = static_cast<float*>(__builtin_assume_aligned(" << out.name << " + base + sm_pre, 16));\n"
               << "    for (int64_t b4 = 0; __builtin_amdgcn_readfirstlane(static_cast<int>(b4 < w_ulim)); b4 += " << w_step << ") {\n"
               << "      int64_t o0 = (b4 + tid) << 2, o1 = o0 + " << (block_x * 4) << ", o2 = o0 + " << (block_x * 8) << ", o3 = o0 + " << (block_x * 12) << ";\n"
               << "      float4 v0 = *reinterpret_cast<const float4*>(sm_xal + o0), v1 = *reinterpret_cast<const float4*>(sm_xal + o1);\n"
               << "      float4 v2 = *reinterpret_cast<const float4*>(sm_xal + o2), v3 = *reinterpret_cast<const float4*>(sm_xal + o3);\n"
               << "      *reinterpret_cast<float4*>(sm_oal + o0) = " << wr_k(0) << "; *reinterpret_cast<float4*>(sm_oal + o1) = " << wr_k(1) << ";\n"
               << "      *reinterpret_cast<float4*>(sm_oal + o2) = " << wr_k(2) << "; *reinterpret_cast<float4*>(sm_oal + o3) = " << wr_k(3) << ";\n"
               << "    }\n"
               << "    for (int64_t tb = w_ulim; __builtin_amdgcn_readfirstlane(static_cast<int>(tb < sm_n4)); tb += " << block_x << ") {\n"
               << "      if (tb + tid < sm_n4) { int64_t o0 = (tb + tid) << 2; float4 v0 = *reinterpret_cast<const float4*>(sm_xal + o0); *reinterpret_cast<float4*>(sm_oal + o0) = " << wr_k(0) << "; }\n    }\n"
               << "    if (tid < D - sm_t0) { float xv = " << emit_ld_f32(x, "base + sm_t0 + tid") << "; " << emit_st_f32(out, "base + sm_t0 + tid", is_log ? "xv - sm_mx - fac" : "__expf(xv - sm_mx) * fac") << "; }\n";
        }
        body << "  } else {\n"
             << "    const int64_t sm_dlim = D & ~int64_t(" << (block_x - 1) << ");\n"
             << "    for (int64_t cb = 0; __builtin_amdgcn_readfirstlane(static_cast<int>(cb < sm_dlim)); cb += " << block_x << ") { int64_t c = cb + tid; float xv = " << emit_ld_f32(x, "base + c") << "; "
             << emit_st_f32(out, "base + c", is_log ? "xv - sm_mx - fac" : "__expf(xv - sm_mx) * fac") << "; }\n"
             << "    if (sm_dlim + tid < D) { int64_t c = sm_dlim + tid; float xv = " << emit_ld_f32(x, "base + c") << "; "
             << emit_st_f32(out, "base + c", is_log ? "xv - sm_mx - fac" : "__expf(xv - sm_mx) * fac") << "; }\n  }\n";
        return true;
      }
    }

    emit_wave64_helpers(helpers, block_x, true, true, false, false, false, false, true);
    if (f4_stat && !stream_only) {
      helpers << "template <int K4, bool IS_LOG>\n"
              << "static __device__ __forceinline__ void rn_soft_reg_f4("
              << "const float* __restrict__ xp, float* __restrict__ op, int64_t D4, int64_t tid) {\n"
              << "  float4 r[K4]; float lmax = -INFINITY;\n"
              << "  #pragma unroll\n  for (int k = 0; k < K4; ++k) { int64_t c4 = tid + static_cast<int64_t>(k) * " << block_x << ";\n"
              << "    if (c4 < D4) { float4 v = *reinterpret_cast<const float4*>(xp + (c4 << 2)); r[k] = v; lmax = fmaxf(lmax, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w))); } }\n"
              << "  float mx = rn_blk_max(lmax); mx = (mx > -INFINITY) ? mx : 0.0f; float lsum = 0.0f;\n"
              << "  #pragma unroll\n  for (int k = 0; k < K4; ++k) { int64_t c4 = tid + static_cast<int64_t>(k) * " << block_x << ";\n"
              << "    if (c4 < D4) { float4 v = r[k], e = make_float4(__expf(v.x - mx), __expf(v.y - mx), __expf(v.z - mx), __expf(v.w - mx));\n"
              << "      lsum += e.x + e.y + e.z + e.w; if (!IS_LOG) r[k] = e; } }\n"
              << "  float se = rn_blk_sum(lsum), fac = IS_LOG ? logf(fmaxf(se, 1e-20f)) : (1.0f / fmaxf(se, 1e-20f));\n"
              << "  #pragma unroll\n  for (int k = 0; k < K4; ++k) { int64_t c4 = tid + static_cast<int64_t>(k) * " << block_x << ";\n"
              << "    if (c4 < D4) { float4 v = r[k]; *reinterpret_cast<float4*>(op + (c4 << 2)) = IS_LOG\n"
              << "        ? make_float4(v.x - mx - fac, v.y - mx - fac, v.z - mx - fac, v.w - mx - fac)\n"
              << "        : make_float4(v.x * fac, v.y * fac, v.z * fac, v.w * fac); } }\n}\n";
    }
    if (sc.size() >= 2) body << "  const int64_t N_rows = " << sc[0] << ";\n";
    body << "  const int64_t D = " << ((sc.size() == 1) ? sc[0] : sc[1]) << ", row = static_cast<int64_t>(blockIdx.x);\n"
         << "  if (__builtin_amdgcn_readfirstlane(static_cast<int>(" << ((sc.size() == 1) ? "(D <= 0)" : "(row >= N_rows || D <= 0)") << "))) return;\n"
         << "  const int64_t base = row * D, tid = static_cast<int64_t>(threadIdx.x);\n";
    if (sc.size() == 2 && stage_ce == 1) {
      body << "  float sm_mx = 0.0f, sm_se = 0.0f;\n";
      emit_soft_stats("  ", x, nullptr, "base", "D", "sm");
      body << "  if (tid == 0) { " << emit_st_f32(out, "row * 2", "sm_mx") << "; "
           << emit_st_f32(out, "row * 2 + 1", is_log ? "logf(fmaxf(sm_se, 1e-20f))" : "(1.0f / fmaxf(sm_se, 1e-20f))") << "; }\n";
      return true;
    }
    if (f4_stat && !stream_only) {
      body << "  if (" << f4_guard({&x, &out}, "(D & 3) == 0 && (D >> 2) <= " + std::to_string(block_x * max_reg_k4())) << ") {\n"
           << "    const int64_t D4 = D >> 2; const float *xp = " << x.name << " + base; float *op = " << out.name << " + base;\n";
      emit_k4_dispatch("    ", "D4", "rn_soft_reg_f4<", std::string(", ") + (is_log ? "true" : "false") + ">(xp, op, D4, tid)");
      body << "    return;\n  }\n";
    }
    body << "  float sm_mx = 0.0f, sm_se = 0.0f;\n";
    emit_soft_stats("  ", x, &out, "base", "D", "sm");
    body << (is_log ? "  const float fac = logf(fmaxf(sm_se, 1e-20f));\n" : "  const float fac = 1.0f / fmaxf(sm_se, 1e-20f);\n")
         << "  if (f4_ok) {\n";
    if (f4_stat) {
      const int64_t w_step = block_x * 2;
      std::string wr_e = is_log ? "make_float4(v.x-sm_mx-fac, v.y-sm_mx-fac, v.z-sm_mx-fac, v.w-sm_mx-fac)"
                                : "make_float4(__expf(v.x-sm_mx)*fac, __expf(v.y-sm_mx)*fac, __expf(v.z-sm_mx)*fac, __expf(v.w-sm_mx)*fac)";
      auto emit_sm_st = [&](const char *o_nm) {
        return "*reinterpret_cast<float4*>(sm_oal + " + std::string(o_nm) + ") = " + wr_e + ";";
      };
      body << "    if (tid < sm_pre) { float xv = " << emit_ld_f32(x, "base + tid") << "; " << emit_st_f32(out, "base + tid", is_log ? "xv - sm_mx - fac" : "__expf(xv - sm_mx) * fac") << "; }\n"
           << "    const int64_t w_ulim = sm_n4 & ~int64_t(" << (w_step - 1) << ");\n"
           << "    const float *sm_xal = static_cast<const float*>(__builtin_assume_aligned(" << x.name << " + base + sm_pre, 16));\n"
           << "    float *sm_oal = static_cast<float*>(__builtin_assume_aligned(" << out.name << " + base + sm_pre, 16));\n"
           << "    for (int64_t b4 = 0; __builtin_amdgcn_readfirstlane(static_cast<int>(b4 < w_ulim)); b4 += " << w_step << ") {\n"
           << "      int64_t o0 = (b4 + tid) << 2, o1 = o0 + " << (block_x * 4) << ";\n"
           << "      float4 v = *reinterpret_cast<const float4*>(sm_xal + o0); " << emit_sm_st("o0") << "\n"
           << "      v = *reinterpret_cast<const float4*>(sm_xal + o1); " << emit_sm_st("o1") << "\n"
           << "    }\n"
           << "    if (w_ulim + tid < sm_n4) { int64_t o0 = (w_ulim + tid) << 2; float4 v = *reinterpret_cast<const float4*>(sm_xal + o0); " << emit_sm_st("o0") << " }\n"
           << "    if (w_ulim + " << block_x << " + tid < sm_n4) { int64_t o0 = (w_ulim + " << block_x << " + tid) << 2; float4 v = *reinterpret_cast<const float4*>(sm_xal + o0); " << emit_sm_st("o0") << " }\n"
           << "    if (tid < D - sm_t0) { float xv = " << emit_ld_f32(x, "base + sm_t0 + tid") << "; " << emit_st_f32(out, "base + sm_t0 + tid", is_log ? "xv - sm_mx - fac" : "__expf(xv - sm_mx) * fac") << "; }\n";
    }
    body << "  } else {\n"
         << "    const int64_t sm_dlim = D & ~int64_t(" << (block_x - 1) << ");\n"
         << "    for (int64_t cb = 0; __builtin_amdgcn_readfirstlane(static_cast<int>(cb < sm_dlim)); cb += " << block_x << ") { int64_t c = cb + tid; float xv = " << emit_ld_f32(x, "base + c") << "; "
         << emit_st_f32(out, "base + c", is_log ? "xv - sm_mx - fac" : "__expf(xv - sm_mx) * fac") << "; }\n"
         << "    if (sm_dlim + tid < D) { int64_t c = sm_dlim + tid; float xv = " << emit_ld_f32(x, "base + c") << "; "
         << emit_st_f32(out, "base + c", is_log ? "xv - sm_mx - fac" : "__expf(xv - sm_mx) * fac") << "; }\n  }\n";
    return true;
  }

  bool emit_welford_norm(thl::WelfordNormOp op) {
    SmallVector<int, 8> ptrs, sc_idx; SmallVector<std::string, 6> sc;
    split_inputs(op.getInputs(), ptrs, sc, &sc_idx);
    if (ptrs.empty()) return false;
    std::string kind = op.getKind().str(), eps_s = hip_float_lit(op.getEps().convertToDouble());
    int64_t stage = op.getStage(), eff_stage = (stage_ce >= 0) ? stage_ce : stage;
    int64_t ng = std::max<int64_t>(1, op.getNumGroups()), axis = op.getAxis();
    bool has_w = op.getHasWeight(), has_b = op.getHasBias();
    const ArgInfo &x = args[ptrs[0]]; int out_i = pick_out_ptr(ptrs, static_cast<int>(ptrs.size()) - 1); const ArgInfo &out = args[out_i];
    const int64_t waves = std::max<int64_t>(1, block_x / 64), mk4 = max_reg_k4();

    // Shared 2x-unrolled vec4/scalar affine output loop (`y = fmaf(x, sc_e, sh_e)`).
    auto emit_aff_f4 = [&](const char *ind, const std::string &base_e, const std::string &len_e, const std::string &sc_e, const std::string &sh_e, const char *peel_pfx, bool nt_out = false, const std::string &nt_cond_e = "true") {
      bool sh0 = (sh_e == "0.0f");
      auto fx = [&](const char *v, char c) { return sh0 ? (std::string(v) + "." + c + " * " + sc_e) : ("fmaf(" + std::string(v) + "." + c + ", " + sc_e + ", " + sh_e + ")"); };
      auto fs = [&](const std::string &s) { return sh0 ? (s + " * " + sc_e) : ("fmaf(" + s + ", " + sc_e + ", " + sh_e + ")"); };
      if (f4_static_ok({&x, &out})) {
        std::string b_off = peel_pfx ? (base_e + " + " + peel_pfx + "_pre") : base_e;
        std::string n4_e = peel_pfx ? (std::string(peel_pfx) + "_n4") : ("(" + len_e + ") >> 2");
        const int64_t step2 = block_x * 2;
        auto st_fn = [&](const std::string &off_v, const std::string &val_v) {
          return (stream_only || nt_out) ? f4_st_nt(out, off_v, val_v, nt_cond_e) : f4_st(out, off_v, val_v);
        };
        if (peel_pfx) body << ind << "if (tid < " << peel_pfx << "_pre) " << emit_st_f32(out, base_e + " + tid", fs(emit_ld_f32(x, base_e + " + tid"))) << ";\n";
        body << ind << "const int64_t a_n4 = " << n4_e << ", a_ulim = a_n4 & ~int64_t(" << (step2 - 1) << ");\n"
             << ind << "for (int64_t b4 = 0; __builtin_amdgcn_readfirstlane(static_cast<int>(b4 < a_ulim)); b4 += " << step2 << ") {\n"
             << ind << "  int64_t o0 = " << b_off << " + ((b4 + tid) << 2), o1 = o0 + " << (block_x * 4) << ";\n"
             << ind << "  float4 v0 = " << f4_ld(x, "o0") << ", v1 = " << f4_ld(x, "o1") << ";\n"
             << ind << "  " << st_fn("o0", "make_float4(" + fx("v0",'x') + "," + fx("v0",'y') + "," + fx("v0",'z') + "," + fx("v0",'w') + ")") << ";\n"
             << ind << "  " << st_fn("o1", "make_float4(" + fx("v1",'x') + "," + fx("v1",'y') + "," + fx("v1",'z') + "," + fx("v1",'w') + ")") << "; }\n"
             << ind << "if (a_ulim + tid < a_n4) { int64_t o0 = " << b_off << " + ((a_ulim + tid) << 2); float4 v0 = " << f4_ld(x, "o0") << ";\n"
             << ind << "  " << st_fn("o0", "make_float4(" + fx("v0",'x') + "," + fx("v0",'y') + "," + fx("v0",'z') + "," + fx("v0",'w') + ")") << "; }\n"
             << ind << "if (a_ulim + " << block_x << " + tid < a_n4) { int64_t o0 = " << b_off << " + ((a_ulim + " << block_x << " + tid) << 2); float4 v0 = " << f4_ld(x, "o0") << ";\n"
             << ind << "  " << st_fn("o0", "make_float4(" + fx("v0",'x') + "," + fx("v0",'y') + "," + fx("v0",'z') + "," + fx("v0",'w') + ")") << "; }\n";
        if (peel_pfx) body << ind << "if (tid < (" << len_e << ") - " << peel_pfx << "_t0) " << emit_st_f32(out, base_e + " + " + peel_pfx + "_t0 + tid", fs(emit_ld_f32(x, base_e + " + " + peel_pfx + "_t0 + tid"))) << ";\n";
      }
    };
    auto emit_norm_reg_helper = [&]() {
      helpers << "template <int K4, int MODE, bool HAS_W>\nstatic __device__ __forceinline__ void rn_norm_reg_f4("
              << "const float* __restrict__ xp, float* __restrict__ op, const float* __restrict__ wp, int64_t D, int64_t D4, int64_t tid, float eps) {\n"
              << "  float4 r[K4]; float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;\n  #pragma unroll\n"
              << "  for (int k = 0; k < K4; ++k) { int64_t j4 = tid + static_cast<int64_t>(k) * " << block_x << ";\n"
              << "    if (j4 < D4) { float4 v = *reinterpret_cast<const float4*>(xp + (j4 << 2)); r[k] = v;\n"
              << "      if (MODE == 2) { a0 += fabsf(v.x); a1 += fabsf(v.y); a2 += fabsf(v.z); a3 += fabsf(v.w); }\n"
              << "      else { a0 = fmaf(v.x, v.x, a0); a1 = fmaf(v.y, v.y, a1); a2 = fmaf(v.z, v.z, a2); a3 = fmaf(v.w, v.w, a3); } } }\n"
              << "  float acc = rn_blk_sum((a0 + a1) + (a2 + a3)), inv = (MODE == 0) ? rsqrtf(acc / static_cast<float>(D) + eps) : (1.0f / fmaxf((MODE == 2) ? (acc / static_cast<float>(D)) : sqrtf(acc), eps));\n  #pragma unroll\n"
              << "  for (int k = 0; k < K4; ++k) { int64_t j4 = tid + static_cast<int64_t>(k) * " << block_x << ";\n"
              << "    if (j4 < D4) { float4 v = r[k], wv = HAS_W ? *reinterpret_cast<const float4*>(wp + (j4 << 2)) : make_float4(inv,inv,inv,inv);\n"
              << "      *reinterpret_cast<float4*>(op + (j4 << 2)) = HAS_W ? make_float4(v.x*inv*wv.x, v.y*inv*wv.y, v.z*inv*wv.z, v.w*inv*wv.w) : make_float4(v.x*inv, v.y*inv, v.z*inv, v.w*inv); } }\n}\n";
    };

    if (kind == "frobenius_norm" || kind == "l1_norm" || kind == "l2_norm") {
      if (kind == "frobenius_norm" && stage == 2 && ptrs.size() >= 3 && !sc.empty()) {
        int n_i = pick_by_name(ptrs, {"norm", "stat", "buf"}, ptrs[0], out_i); if (n_i < 0) n_i = ptrs.back();
        body << "  const int64_t N = " << sc[0] << ", tid = static_cast<int64_t>(threadIdx.x), b0 = static_cast<int64_t>(blockIdx.x) * " << block_x << ", st = static_cast<int64_t>(gridDim.x) * " << block_x << ";\n"
             << "  const float inv = 1.0f / fmaxf(sqrtf(fmaxf(0.0f, " << emit_ld_f32(args[n_i], "0") << ")), 1e-12f);\n  if (" << f4_guard({&x, &out}) << ") {\n";
        if (f4_static_ok({&x, &out})) {
          body << "    const int64_t N4 = N >> 2, st4 = st * 4; int64_t i4 = b0 + tid;\n"
               << "    for (; i4 + st * 3 < N4; i4 += st4) {\n"
               << "      int64_t i1 = i4 + st, i2 = i4 + st * 2, i3 = i4 + st * 3;\n"
               << "      float4 v0 = " << f4_ld(x, "i4 << 2") << ", v1 = " << f4_ld(x, "i1 << 2")
               << ", v2 = " << f4_ld(x, "i2 << 2") << ", v3 = " << f4_ld(x, "i3 << 2") << ";\n"
               << "      " << f4_st_nt(out, "i4 << 2", "make_float4(v0.x*inv, v0.y*inv, v0.z*inv, v0.w*inv)") << ";\n"
               << "      " << f4_st_nt(out, "i1 << 2", "make_float4(v1.x*inv, v1.y*inv, v1.z*inv, v1.w*inv)") << ";\n"
               << "      " << f4_st_nt(out, "i2 << 2", "make_float4(v2.x*inv, v2.y*inv, v2.z*inv, v2.w*inv)") << ";\n"
               << "      " << f4_st_nt(out, "i3 << 2", "make_float4(v3.x*inv, v3.y*inv, v3.z*inv, v3.w*inv)") << ";\n    }\n"
               << "    for (; i4 < N4; i4 += st) { float4 v = " << f4_ld(x, "i4 << 2") << "; " << f4_st_nt(out, "i4 << 2", "make_float4(v.x*inv, v.y*inv, v.z*inv, v.w*inv)") << "; }\n"
               << "    for (int64_t i = (N4 << 2) + b0 + tid; i < N; i += st) " << emit_st_f32(out, "i", emit_ld_f32(x, "i") + " * inv") << ";\n";
        }
        body << "  } else { for (int64_t i = b0 + tid; i < N; i += st) " << emit_st_f32(out, "i", emit_ld_f32(x, "i") + " * inv") << "; }\n";
        return true;
      }
      if (kind == "frobenius_norm" && stage == 2 && ptrs.size() == 1) {
        mark_writable(ptrs[0]);
        body << "  if (blockIdx.x == 0 && threadIdx.x == 0) " << emit_st_f32(args[ptrs[0]], "0", "sqrtf(fmaxf(0.0f, " + emit_ld_f32(args[ptrs[0]], "0") + "))") << ";\n";
        return true;
      }
      if (kind == "frobenius_norm" && stage == 1 && !sc.empty()) {
        emit_wave64_helpers(helpers, block_x, false, false, false, false, false, true);
        body << "  const int64_t N = " << sc[0] << ", tid = static_cast<int64_t>(threadIdx.x), b0 = static_cast<int64_t>(blockIdx.x) * " << block_x << ", st = static_cast<int64_t>(gridDim.x) * " << block_x << ";\n  double acc = 0.0;\n";
        if (f4_static_ok({&x})) {
          body << "  if (" << f4_guard({&x}) << ") { const int64_t N4 = N >> 2, st4 = st * 4; int64_t i4 = b0 + tid;\n"
               << "    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;\n"
               << "    for (; i4 + st * 3 < N4; i4 += st4) {\n"
               << "      int64_t i1 = i4 + st, i2 = i4 + st * 2, i3 = i4 + st * 3;\n"
               << "      float4 v0 = " << f4_ld(x, "i4 << 2") << ", v1 = " << f4_ld(x, "i1 << 2")
               << ", v2 = " << f4_ld(x, "i2 << 2") << ", v3 = " << f4_ld(x, "i3 << 2") << ";\n"
               << "      a0 = fmaf(v0.x, v0.x, fmaf(v1.x, v1.x, fmaf(v2.x, v2.x, fmaf(v3.x, v3.x, a0))));\n"
               << "      a1 = fmaf(v0.y, v0.y, fmaf(v1.y, v1.y, fmaf(v2.y, v2.y, fmaf(v3.y, v3.y, a1))));\n"
               << "      a2 = fmaf(v0.z, v0.z, fmaf(v1.z, v1.z, fmaf(v2.z, v2.z, fmaf(v3.z, v3.z, a2))));\n"
               << "      a3 = fmaf(v0.w, v0.w, fmaf(v1.w, v1.w, fmaf(v2.w, v2.w, fmaf(v3.w, v3.w, a3))));\n"
               << "    }\n"
               << "    for (; i4 < N4; i4 += st) { float4 v = " << f4_ld(x, "i4 << 2") << "; a0 = fmaf(v.x, v.x, a0); a1 = fmaf(v.y, v.y, a1); a2 = fmaf(v.z, v.z, a2); a3 = fmaf(v.w, v.w, a3); }\n"
               << "    acc += (static_cast<double>(a0) + static_cast<double>(a1)) + (static_cast<double>(a2) + static_cast<double>(a3));\n"
               << "    for (int64_t i = (N4 << 2) + b0 + tid; i < N; i += st) { double xv = static_cast<double>(" << emit_ld_f32(x, "i") << "); acc += xv * xv; }\n  } else ";
        }
        body << "{ for (int64_t i = b0 + tid; i < N; i += st) { double xv = static_cast<double>(" << emit_ld_f32(x, "i") << "); acc += xv * xv; } }\n"
             << "  acc = rn_blk_sum_f64(acc);\n  if (threadIdx.x == 0) atomicAdd(" << (out.dtype == ScalarDType::F32 ? out.name : "reinterpret_cast<float*>(" + out.name + ")") << ", static_cast<float>(acc));\n";
        return true;
      }
      if (sc.empty()) return false;
      const bool f4_stat = f4_static_ok({&x, &out});
      bool has_nrow = (sc.size() >= 2); std::string d_s = (sc.size() >= 3) ? ("(" + sc[1] + " * " + sc[2] + ")") : (has_nrow ? sc[1] : sc[0]);
      if (eff_stage == 2 && has_nrow && ptrs.size() >= 3) {
        auto rem_nm = remaining_ptrs(ptrs, ptrs[0], out_i);
        int st_i = pick_by_name(rem_nm, {"stat", "partial", "buf"}); if (st_i < 0 && !rem_nm.empty()) st_i = rem_nm[0];
        if (st_i >= 0) {
          body << "  const int64_t N_rows = " << sc[0] << ", D = " << d_s << ", row = static_cast<int64_t>(blockIdx.x), tid = static_cast<int64_t>(threadIdx.x);\n"
               << "  if (__builtin_amdgcn_readfirstlane(static_cast<int>(row >= N_rows || D <= 0))) return;\n"
               << "  const int64_t base = row * D;\n"
               << "  const float inv = " << emit_ld_f32(args[st_i], "row") << ";\n"
               << "  const bool f4_ok = " << f4_peel_guard(x, &out, "base", "D") << ";\n";
          if (f4_stat) emit_peel_vars(x.name + " + base", "D", "nm");
          body << "  if (f4_ok) {\n";
          if (f4_stat) {
            const int64_t w_step = block_x * 4;
            auto mul4 = [&](const char *v) { return "make_float4(" + std::string(v) + ".x*inv, " + v + ".y*inv, " + v + ".z*inv, " + v + ".w*inv)"; };
            body << "    if (tid < nm_pre) " << emit_st_f32(out, "base + tid", emit_ld_f32(x, "base + tid") + " * inv") << ";\n"
                 << "    const int64_t w_ulim = nm_n4 & ~int64_t(" << (w_step - 1) << ");\n"
                 << "    const float *nm_xal = static_cast<const float*>(__builtin_assume_aligned(" << x.name << " + base + nm_pre, 16));\n"
                 << "    float *nm_oal = static_cast<float*>(__builtin_assume_aligned(" << out.name << " + base + nm_pre, 16));\n"
                 << "    for (int64_t b4 = 0; __builtin_amdgcn_readfirstlane(static_cast<int>(b4 < w_ulim)); b4 += " << w_step << ") {\n"
                 << "      int64_t o0 = (b4 + tid) << 2, o1 = o0 + " << (block_x * 4) << ", o2 = o0 + " << (block_x * 8) << ", o3 = o0 + " << (block_x * 12) << ";\n"
                 << "      float4 v0 = *reinterpret_cast<const float4*>(nm_xal + o0), v1 = *reinterpret_cast<const float4*>(nm_xal + o1);\n"
                 << "      float4 v2 = *reinterpret_cast<const float4*>(nm_xal + o2), v3 = *reinterpret_cast<const float4*>(nm_xal + o3);\n"
                 << "      *reinterpret_cast<float4*>(nm_oal + o0) = " << mul4("v0") << "; *reinterpret_cast<float4*>(nm_oal + o1) = " << mul4("v1") << ";\n"
                 << "      *reinterpret_cast<float4*>(nm_oal + o2) = " << mul4("v2") << "; *reinterpret_cast<float4*>(nm_oal + o3) = " << mul4("v3") << ";\n    }\n"
                 << "    for (int64_t tb = w_ulim; __builtin_amdgcn_readfirstlane(static_cast<int>(tb < nm_n4)); tb += " << block_x << ") {\n"
                 << "      if (tb + tid < nm_n4) { int64_t o0 = (tb + tid) << 2; float4 v0 = *reinterpret_cast<const float4*>(nm_xal + o0); *reinterpret_cast<float4*>(nm_oal + o0) = " << mul4("v0") << "; }\n    }\n"
                 << "    if (tid < D - nm_t0) " << emit_st_f32(out, "base + nm_t0 + tid", emit_ld_f32(x, "base + nm_t0 + tid") + " * inv") << ";\n";
          }
          body << "  } else {\n"
               << "    const int64_t d_lim = D & ~int64_t(" << (block_x - 1) << ");\n"
               << "    for (int64_t jb = 0; __builtin_amdgcn_readfirstlane(static_cast<int>(jb < d_lim)); jb += " << block_x << ") " << emit_st_f32(out, "base + jb + tid", emit_ld_f32(x, "base + jb + tid") + " * inv") << ";\n"
               << "    if (d_lim + tid < D) " << emit_st_f32(out, "base + d_lim + tid", emit_ld_f32(x, "base + d_lim + tid") + " * inv") << ";\n  }\n";
          return true;
        }
      }
      emit_wave64_helpers(helpers, block_x, true, false, false, false, false);
      int nmode = (kind == "l1_norm") ? 2 : 1;
      const bool use_persist_norm = (is_cdna3 && has_nrow && eff_stage != 1);
      if (f4_stat && !stream_only && eff_stage != 1) emit_norm_reg_helper();
      if (has_nrow) body << "  const int64_t N_rows = " << sc[0] << ";\n";
      body << "  const int64_t D = " << d_s << ", tid = static_cast<int64_t>(threadIdx.x);\n";
      if (use_persist_norm) {
        body << "  if (__builtin_amdgcn_readfirstlane(static_cast<int>(D <= 0 || N_rows <= 0))) return;\n"
             << "  const bool _rn_nt = __builtin_amdgcn_readfirstlane(static_cast<int>(N_rows * D >= (32LL << 20)));\n"
             << "  for (int64_t row = static_cast<int64_t>(blockIdx.x); __builtin_amdgcn_readfirstlane(static_cast<int>(row < N_rows)); row += static_cast<int64_t>(gridDim.x)) {\n";
      } else {
        body << "  const int64_t row = static_cast<int64_t>(blockIdx.x);\n"
             << "  if (__builtin_amdgcn_readfirstlane(static_cast<int>(" << (has_nrow ? "(row >= N_rows || D <= 0)" : "(D <= 0)") << "))) return;\n"
             << "  const bool _rn_nt = __builtin_amdgcn_readfirstlane(static_cast<int>(" << (has_nrow ? "N_rows * D" : "D") << " >= (32LL << 20)));\n";
      }
      body << "  const int64_t base = row * D;\n";
      if (f4_stat && !stream_only && eff_stage != 1) {
        body << "  if (__builtin_amdgcn_readfirstlane(static_cast<int>(" << f4_guard({&x, &out}, "(D & 3) == 0 && (D >> 2) <= " + std::to_string(block_x * mk4)) << "))) {\n"
             << "    const int64_t D4 = D >> 2; const float *xp = " << x.name << " + base; float *op = " << out.name << " + base;\n";
        emit_k4_dispatch("    ", "D4", "rn_norm_reg_f4<", ", " + std::to_string(nmode) + ", false>(xp, op, nullptr, D, D4, tid, " + eps_s + ")");
        body << (use_persist_norm ? "    continue;\n  }\n" : "    return;\n  }\n");
      }
      body << "  const bool f4_ok = " << ((eff_stage == 1) ? f4_peel_guard(x, nullptr, "base", "D") : f4_peel_guard(x, &out, "base", "D")) << "; float acc = 0.0f;\n";
      if (f4_stat) emit_peel_vars(x.name + " + base", "D", "nm");
      body << "  if (f4_ok) {\n";
      if (f4_stat) {
        auto acc_v = [&](const char *vn) {
          return (kind == "l1_norm")
              ? ("a0 += fabsf(" + std::string(vn) + ".x); a1 += fabsf(" + std::string(vn) + ".y); a2 += fabsf(" + std::string(vn) + ".z); a3 += fabsf(" + std::string(vn) + ".w);")
              : ("a0 = fmaf(" + std::string(vn) + ".x, " + std::string(vn) + ".x, a0); a1 = fmaf(" + std::string(vn) + ".y, " + std::string(vn) + ".y, a1); a2 = fmaf(" + std::string(vn) + ".z, " + std::string(vn) + ".z, a2); a3 = fmaf(" + std::string(vn) + ".w, " + std::string(vn) + ".w, a3);");
        };
        const int64_t step4 = block_x * 4;
        body << "    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;\n"
             << "    const int64_t u_lim = nm_n4 & ~int64_t(" << (step4 - 1) << ");\n"
             << "    const float *nm_xal = static_cast<const float*>(__builtin_assume_aligned(" << x.name << " + base + nm_pre, 16));\n"
             << "    if (tid < nm_pre) { float xv = " << emit_ld_f32(x, "base + tid") << "; a0 += " << (kind == "l1_norm" ? "fabsf(xv)" : "xv * xv") << "; }\n"
             << "    for (int64_t b4 = 0; __builtin_amdgcn_readfirstlane(static_cast<int>(b4 < u_lim)); b4 += " << step4 << ") {\n"
             << "      int64_t o0 = (b4 + tid) << 2;\n"
             << "      float4 v0 = *reinterpret_cast<const float4*>(nm_xal + o0), v1 = *reinterpret_cast<const float4*>(nm_xal + o0 + " << (block_x * 4) << ");\n"
             << "      float4 v2 = *reinterpret_cast<const float4*>(nm_xal + o0 + " << (block_x * 8) << "), v3 = *reinterpret_cast<const float4*>(nm_xal + o0 + " << (block_x * 12) << ");\n"
             << "      " << acc_v("v0") << " " << acc_v("v1") << " " << acc_v("v2") << " " << acc_v("v3") << " }\n"
             << "    for (int64_t tb = u_lim; __builtin_amdgcn_readfirstlane(static_cast<int>(tb < nm_n4)); tb += " << block_x << ") {\n"
             << "      if (tb + tid < nm_n4) { float4 v0 = *reinterpret_cast<const float4*>(nm_xal + ((tb + tid) << 2)); " << acc_v("v0") << " }\n    }\n"
             << "    if (tid < D - nm_t0) { float xv = " << emit_ld_f32(x, "base + nm_t0 + tid") << "; a0 += " << (kind == "l1_norm" ? "fabsf(xv)" : "xv * xv") << "; }\n"
             << "    acc = (a0 + a1) + (a2 + a3);\n";
      }
      body << "  } else {\n"
           << "    const int64_t d_lim = D & ~int64_t(" << (block_x - 1) << ");\n"
           << "    for (int64_t jb = 0; __builtin_amdgcn_readfirstlane(static_cast<int>(jb < d_lim)); jb += " << block_x << ") { float xv = " << emit_ld_f32(x, "base + jb + tid") << "; acc += " << (kind == "l1_norm" ? "fabsf(xv)" : "xv * xv") << "; }\n"
           << "    if (d_lim + tid < D) { float xv = " << emit_ld_f32(x, "base + d_lim + tid") << "; acc += " << (kind == "l1_norm" ? "fabsf(xv)" : "xv * xv") << "; }\n"
           << "  }\n"
           << "  acc = rn_blk_sum(acc);\n  const float inv = 1.0f / fmaxf(" << (kind == "l1_norm" ? "(acc / static_cast<float>(D))" : "sqrtf(acc)") << ", " << eps_s << ");\n";
      if (eff_stage == 1 && has_nrow) {
        body << "  if (tid == 0) " << emit_st_f32(out, "row", "inv") << ";\n";
        return true;
      }
      body << "  if (f4_ok) {\n";
      emit_aff_f4("    ", "base", "D", "inv", "0.0f", "nm", is_cdna3, "_rn_nt");
      body << "  } else {\n"
           << "    const int64_t d_lim = D & ~int64_t(" << (block_x - 1) << ");\n"
           << "    for (int64_t jb = 0; __builtin_amdgcn_readfirstlane(static_cast<int>(jb < d_lim)); jb += " << block_x << ") " << emit_st_f32(out, "base + jb + tid", emit_ld_f32(x, "base + jb + tid") + " * inv") << ";\n"
           << "    if (d_lim + tid < D) " << emit_st_f32(out, "base + d_lim + tid", emit_ld_f32(x, "base + d_lim + tid") + " * inv") << ";\n"
           << "  }\n";
      if (use_persist_norm) body << "  }\n";
      return true;
    }

    if (kind == "rms_norm") {
      if (ptrs.size() < 2 || sc.empty()) return false;
      int w_i = has_w ? pick_by_name(ptrs, {"weight", "gamma", "w"}, ptrs[0], out_i) : -1;
      if (has_w && w_i < 0) { auto rem = remaining_ptrs(ptrs, ptrs[0], out_i); if (!rem.empty()) w_i = rem[0]; }
      if (sc.size() >= 3 && axis == 1) {
        const bool f4_stat = f4_static_ok({&x, &out});
        if (f4_stat) {
          helpers << "template <int KC>\nstatic __device__ __forceinline__ void rn_rms_strided_f4(const float* __restrict__ xp, float* __restrict__ op, "
                  << (w_i >= 0 ? ("const " + ptr_ctype(args[w_i].dtype) + "* __restrict__ wp, ") : "")
                  << (waves > 1 ? "float4 (*ss)[64], " : "")
                  << "int64_t N, int64_t C, int64_t HW, float eps) {\n"
                  << "  const int64_t HW4 = HW >> 2, nt = (HW4 + 63) >> 6, tot = N * nt; const int32_t lid = static_cast<int32_t>(threadIdx.x) & 63, wid = static_cast<int32_t>(threadIdx.x) >> 6;\n"
                  << "  const float ic = 1.0f / static_cast<float>(C);\n  for (int64_t t = static_cast<int64_t>(blockIdx.x); __builtin_amdgcn_readfirstlane(static_cast<int>(t < tot)); t += static_cast<int64_t>(gridDim.x)) {\n"
                  << "    const int64_t n = t / nt, ti = ((t % nt) + n * 13) % nt, c4 = ti * 64 + lid; const bool act = (c4 < HW4); float4 reg[KC], sq = make_float4(0,0,0,0);\n    #pragma unroll\n"
                  << "    for (int k = 0; k < KC; ++k) { int ks = (k + wid) & (KC - 1); int64_t c = wid + static_cast<int64_t>(ks) * " << waves << ";\n"
                  << "      if (act && c < C) { float4 v = *reinterpret_cast<const float4*>(xp + (n * C + c) * HW + (c4 << 2)); reg[k] = v; sq.x=fmaf(v.x,v.x,sq.x); sq.y=fmaf(v.y,v.y,sq.y); sq.z=fmaf(v.z,v.z,sq.z); sq.w=fmaf(v.w,v.w,sq.w); } }\n";
          if (waves > 1) helpers << "    ss[wid][lid] = sq; __syncthreads(); float4 tot_sq = ss[0][lid]; for (int w = 1; w < " << waves << "; ++w) { float4 s = ss[w][lid]; tot_sq.x+=s.x; tot_sq.y+=s.y; tot_sq.z+=s.z; tot_sq.w+=s.w; }\n";
          else helpers << "    float4 tot_sq = sq;\n";
          helpers << "    float ix = rsqrtf(tot_sq.x*ic+eps), iy = rsqrtf(tot_sq.y*ic+eps), iz = rsqrtf(tot_sq.z*ic+eps), iw = rsqrtf(tot_sq.w*ic+eps);\n    #pragma unroll\n"
                  << "    for (int k = 0; k < KC; ++k) { int ks = (k + wid) & (KC - 1); int64_t c = wid + static_cast<int64_t>(ks) * " << waves << "; if (act && c < C) { float4 v = reg[k]; float wm = "
                  << (w_i >= 0 ? emit_ld_base(args[w_i], "wp", "c") : "1.0f") << "; *reinterpret_cast<float4*>(op + (n * C + c) * HW + (c4 << 2)) = make_float4(v.x*ix*wm, v.y*iy*wm, v.z*iz*wm, v.w*iw*wm); } }\n";
          if (waves > 1) helpers << "    if (__builtin_amdgcn_readfirstlane(static_cast<int>(t + static_cast<int64_t>(gridDim.x) < tot))) __syncthreads();\n";
          helpers << "  }\n}\n";
        }
        helpers << "template <int KC>\nstatic __device__ __forceinline__ void rn_rms_strided_1f(const " << ptr_ctype(x.dtype) << "* __restrict__ xp, " << ptr_ctype(out.dtype) << "* __restrict__ op, "
                << (w_i >= 0 ? ("const " + ptr_ctype(args[w_i].dtype) + "* __restrict__ wp, ") : "") << "int64_t N, int64_t C, int64_t HW, float eps) {\n"
                << "  const int64_t nt = (HW + " << (block_x - 1) << ") / " << block_x << ", tot = N * nt, tid = static_cast<int64_t>(threadIdx.x);\n"
                << "  const float ic = 1.0f / static_cast<float>(C);\n"
                << "  const bool exact_kc = __builtin_amdgcn_readfirstlane(static_cast<int>(C == KC));\n"
                << "  const bool use_u32 = __builtin_amdgcn_readfirstlane(static_cast<int>(tot <= 0x7fffffffLL));\n"
                << "  const uint32_t nt_u = static_cast<uint32_t>(nt);\n"
                << "  for (int64_t t = static_cast<int64_t>(blockIdx.x); __builtin_amdgcn_readfirstlane(static_cast<int>(t < tot)); t += static_cast<int64_t>(gridDim.x)) {\n"
                << "    const int64_t n = use_u32 ? static_cast<int64_t>(static_cast<uint32_t>(t) / nt_u) : (t / nt),\n"
                << "                  hw = (use_u32 ? static_cast<int64_t>(static_cast<uint32_t>(t) % nt_u) : (t % nt)) * " << block_x << " + tid;\n"
                << "    if (hw < HW) {\n"
                << "      const int64_t base = n * C * HW + hw;\n"
                << "      if (exact_kc) {\n"
                << "        float reg[KC], sq = 0.0f;\n"
                << "        #pragma unroll\n        for (int c = 0; c < KC; ++c) { float v = " << emit_ld_base(x, "xp", "base + static_cast<int64_t>(c) * HW") << "; reg[c] = v; sq = fmaf(v, v, sq); }\n"
                << "        const float inv = rsqrtf(sq * ic + eps);\n"
                << "        #pragma unroll\n        for (int c = 0; c < KC; ++c) { float wm = " << (w_i >= 0 ? emit_ld_base(args[w_i], "wp", "c") : "1.0f") << "; float ov = reg[c] * inv * wm;\n"
                << "          " << (out.dtype == ScalarDType::BF16 ? "op[base + static_cast<int64_t>(c) * HW] = f32_to_bf16(ov);"
                              : (out.dtype == ScalarDType::F16 ? "op[base + static_cast<int64_t>(c) * HW] = static_cast<_Float16>(ov);"
                                                               : "op[base + static_cast<int64_t>(c) * HW] = static_cast<" + ptr_ctype(out.dtype) + ">(ov);")) << " }\n"
                << "      } else {\n"
                << "        float sq = 0.0f;\n"
                << "        for (int64_t c = 0; c < C; ++c) { float v = " << emit_ld_base(x, "xp", "base + c * HW") << "; sq = fmaf(v, v, sq); }\n"
                << "        const float inv = rsqrtf(sq * ic + eps);\n"
                << "        for (int64_t c = 0; c < C; ++c) { float v = " << emit_ld_base(x, "xp", "base + c * HW") << "; float wm = " << (w_i >= 0 ? emit_ld_base(args[w_i], "wp", "c") : "1.0f") << "; float ov = v * inv * wm;\n"
                << "          " << (out.dtype == ScalarDType::BF16 ? "op[base + c * HW] = f32_to_bf16(ov);"
                              : (out.dtype == ScalarDType::F16 ? "op[base + c * HW] = static_cast<_Float16>(ov);"
                                                               : "op[base + c * HW] = static_cast<" + ptr_ctype(out.dtype) + ">(ov);")) << " }\n"
                << "      }\n    }\n  }\n}\n";
        std::string w_mul = (w_i >= 0) ? (" * " + emit_ld_f32(args[w_i], "c")) : "";
        std::string w_a = (w_i >= 0 ? (", " + args[w_i].name) : "");
        std::string ss_a = (waves > 1 ? ", rms_ss" : "");
        body << "  const int64_t N = " << sc[0] << ", C = " << sc[1] << ", HW = " << sc[2] << ", tot = N * HW, tid = static_cast<int64_t>(threadIdx.x), b0 = static_cast<int64_t>(blockIdx.x) * " << block_x << ", st = static_cast<int64_t>(gridDim.x) * " << block_x << ";\n"
             << "  if (__builtin_amdgcn_readfirstlane(static_cast<int>(C <= 0 || HW <= 0 || tot <= 0))) return;\n"
             << "  if (__builtin_amdgcn_readfirstlane(static_cast<int>(HW >= 4096 && C <= 64))) {\n"
             << "    if (__builtin_amdgcn_readfirstlane(static_cast<int>(C <= 32))) rn_rms_strided_1f<32>(" << x.name << ", " << out.name << w_a << ", N, C, HW, " << eps_s << ");\n"
             << "    else rn_rms_strided_1f<64>(" << x.name << ", " << out.name << w_a << ", N, C, HW, " << eps_s << ");\n    return;\n  }\n"
             << "  const bool f4_ok = " << f4_guard({&x, &out}, "(HW & 3) == 0") << ";\n";
        if (f4_stat) {
          if (waves > 1) body << "  __shared__ float4 rms_ss[" << waves << "][64];\n";
          body << "  if (__builtin_amdgcn_readfirstlane(static_cast<int>(f4_ok && (HW >> 2) >= 64 && C <= " << (8 * waves) << "))) {\n"
               << "    if (__builtin_amdgcn_readfirstlane(static_cast<int>(C <= " << (4 * waves) << "))) rn_rms_strided_f4<4>(" << x.name << ", " << out.name << w_a << ss_a << ", N, C, HW, " << eps_s << ");\n"
               << "    else rn_rms_strided_f4<8>(" << x.name << ", " << out.name << w_a << ss_a << ", N, C, HW, " << eps_s << ");\n    return;\n  }\n";
        }
        body << "  if (f4_ok) { const int64_t HW4 = HW >> 2, tot4 = N * HW4; const uint32_t hw4_u = static_cast<uint32_t>(HW4);\n"
             << "    for (int64_t i4 = b0 + tid; i4 < tot4; i4 += st) { const uint32_t bu = static_cast<uint32_t>(i4); const int64_t base4 = static_cast<int64_t>(bu / hw4_u) * C * HW + (static_cast<int64_t>(bu % hw4_u) << 2);\n"
             << "      float sx=0.0f, sy=0.0f, sz=0.0f, sw=0.0f; for (int64_t c = 0; c < C; ++c) { float4 v = " << f4_ld(x, "base4 + c * HW") << "; sx=fmaf(v.x,v.x,sx); sy=fmaf(v.y,v.y,sy); sz=fmaf(v.z,v.z,sz); sw=fmaf(v.w,v.w,sw); }\n"
             << "      float ic = 1.0f/static_cast<float>(C), ix = rsqrtf(sx*ic+" << eps_s << "), iy = rsqrtf(sy*ic+" << eps_s << "), iz = rsqrtf(sz*ic+" << eps_s << "), iw = rsqrtf(sw*ic+" << eps_s << ");\n"
             << "      for (int64_t c = 0; c < C; ++c) { int64_t off = base4 + c * HW; float4 v = " << f4_ld(x, "off") << "; float wm = " << (w_i >= 0 ? emit_ld_f32(args[w_i], "c") : "1.0f") << "; "
             << f4_st(out, "off", "make_float4(v.x*ix*wm, v.y*iy*wm, v.z*iz*wm, v.w*iw*wm)") << "; }\n    }\n"
             << "  } else { const uint32_t hw_u = static_cast<uint32_t>(HW); for (int64_t bid = b0 + tid; bid < tot; bid += st) {\n"
             << "    const uint32_t bu = static_cast<uint32_t>(bid); int64_t n = static_cast<int64_t>(bu / hw_u), hw = static_cast<int64_t>(bu % hw_u); float sq = 0.0f;\n"
             << "    for (int64_t c = 0; c < C; ++c) { float xv = " << emit_ld_f32(x, "(n * C + c) * HW + hw") << "; sq = fmaf(xv, xv, sq); }\n"
             << "    float inv = rsqrtf(sq / static_cast<float>(C) + " << eps_s << ");\n"
             << "    for (int64_t c = 0; c < C; ++c) { int64_t off = (n * C + c) * HW + hw; " << emit_st_f32(out, "off", emit_ld_f32(x, "off") + " * inv" + w_mul) << "; }\n  } }\n";
        return true;
      }
      emit_wave64_helpers(helpers, block_x, true, false, false, false, false);
      const ArgInfo *wp = (w_i >= 0) ? &args[w_i] : nullptr; const bool f4_stat = f4_static_ok({&x, &out, wp});
      if (f4_stat && !stream_only) emit_norm_reg_helper();
      bool has_nrow = (sc.size() >= 2);
      if (sc.size() >= 3) body << "  const int64_t N_rows = (" << sc[0] << " * " << sc[1] << "), D = " << sc[2] << ";\n";
      else if (sc.size() == 2) body << "  const int64_t N_rows = " << sc[0] << ", D = " << sc[1] << ";\n";
      else body << "  const int64_t D = " << sc[0] << ";\n";
      body << "  const int64_t row = static_cast<int64_t>(blockIdx.x), tid = static_cast<int64_t>(threadIdx.x);\n"
           << "  if (__builtin_amdgcn_readfirstlane(static_cast<int>(" << (has_nrow ? "(row >= N_rows || D <= 0)" : "(D <= 0)") << "))) return;\n  const int64_t base = row * D;\n  const bool f4_ok = " << f4_guard({&x, &out, wp}, "(D & 3) == 0") << ";\n";
      if (f4_stat && !stream_only) {
        std::string w_arg = wp ? wp->name : "nullptr";
        body << "  if (__builtin_amdgcn_readfirstlane(static_cast<int>(f4_ok && (D >> 2) <= " << (block_x * mk4) << "))) {\n"
             << "    const int64_t D4 = D >> 2; const float *xp = " << x.name << " + base; float *op = " << out.name << " + base;\n";
        emit_k4_dispatch("    ", "D4", "rn_norm_reg_f4<", std::string(", 0, ") + (wp ? "true" : "false") + ">(xp, op, " + w_arg + ", D, D4, tid, " + eps_s + ")");
        body << "    return;\n  }\n";
      }
      const bool rms_f4s = f4_static_ok({&x, &out, wp});
      body << "  float sq = 0.0f;\n";
      if (rms_f4s) {
        body << "  if (f4_ok) { const int64_t D4 = D >> 2; float a0=0.0f, a1=0.0f, a2=0.0f, a3=0.0f;\n"
             << "    for (int64_t j4 = tid; j4 < D4; j4 += " << block_x << ") { float4 v = " << f4_ld(x, "base + (j4 << 2)") << "; a0=fmaf(v.x,v.x,a0); a1=fmaf(v.y,v.y,a1); a2=fmaf(v.z,v.z,a2); a3=fmaf(v.w,v.w,a3); }\n"
             << "    sq = (a0 + a1) + (a2 + a3);\n  } else ";
      } else {
        body << "  ";
      }
      body << "{ for (int64_t j = tid; j < D; j += " << block_x << ") { float xv = " << emit_ld_f32(x, "base + j") << "; sq = fmaf(xv, xv, sq); } }\n"
           << "  const float inv = rsqrtf(rn_blk_sum(sq) / static_cast<float>(D) + " << eps_s << ");\n";
      if (rms_f4s) {
        body << "  if (f4_ok) {\n";
        if (wp) {
          const int64_t step2 = block_x * 2;
          body << "    const int64_t D4 = D >> 2, r_ulim = D4 & ~int64_t(" << (step2 - 1) << ");\n"
               << "    for (int64_t b4 = 0; __builtin_amdgcn_readfirstlane(static_cast<int>(b4 < r_ulim)); b4 += " << step2 << ") {\n"
               << "      int64_t j0 = b4 + tid, j1 = j0 + " << block_x << ";\n"
               << "      { float4 v = " << f4_ld(x, "base + (j0 << 2)") << ", wv = " << f4_ld(*wp, "j0 << 2")
               << "; " << f4_st_nt(out, "base + (j0 << 2)", "make_float4(v.x*inv*wv.x, v.y*inv*wv.y, v.z*inv*wv.z, v.w*inv*wv.w)") << "; }\n"
               << "      { float4 v = " << f4_ld(x, "base + (j1 << 2)") << ", wv = " << f4_ld(*wp, "j1 << 2")
               << "; " << f4_st_nt(out, "base + (j1 << 2)", "make_float4(v.x*inv*wv.x, v.y*inv*wv.y, v.z*inv*wv.z, v.w*inv*wv.w)") << "; }\n    }\n"
               << "    if (r_ulim + tid < D4) { int64_t j0 = r_ulim + tid; float4 v = " << f4_ld(x, "base + (j0 << 2)") << ", wv = " << f4_ld(*wp, "j0 << 2")
               << "; " << f4_st_nt(out, "base + (j0 << 2)", "make_float4(v.x*inv*wv.x, v.y*inv*wv.y, v.z*inv*wv.z, v.w*inv*wv.w)") << "; }\n"
               << "    if (r_ulim + " << block_x << " + tid < D4) { int64_t j0 = r_ulim + " << block_x << " + tid; float4 v = " << f4_ld(x, "base + (j0 << 2)") << ", wv = " << f4_ld(*wp, "j0 << 2")
               << "; " << f4_st_nt(out, "base + (j0 << 2)", "make_float4(v.x*inv*wv.x, v.y*inv*wv.y, v.z*inv*wv.z, v.w*inv*wv.w)") << "; }\n";
        } else emit_aff_f4("    ", "base", "D", "inv", "0.0f", nullptr, is_cdna3);
        body << "  } else {\n";
      } else {
        body << "  {\n";
      }
      body << "    const int64_t r_dlim = D & ~int64_t(" << (block_x - 1) << ");\n"
           << "    for (int64_t jb = 0; __builtin_amdgcn_readfirstlane(static_cast<int>(jb < r_dlim)); jb += " << block_x << ") { int64_t j = jb + tid; "
           << emit_st_f32(out, "base + j", emit_ld_f32(x, "base + j") + " * inv" + (wp ? (" * " + emit_ld_f32(*wp, "j")) : "")) << "; }\n"
           << "    if (r_dlim + tid < D) { int64_t j = r_dlim + tid; "
           << emit_st_f32(out, "base + j", emit_ld_f32(x, "base + j") + " * inv" + (wp ? (" * " + emit_ld_f32(*wp, "j")) : "")) << "; }\n  }\n";
      return true;
    }

    auto emit_mom_welford = [&](const std::string &ref_off, const std::string &n4_e, const std::string &sc_lp) {
      body << "  const float ref = " << emit_ld_f32(x, ref_off) << "; float s1 = 0.0f, s2 = 0.0f; int64_t cnt = 0;\n  if (f4_ok) {\n";
      if (f4_static_ok({&x})) {
        const int64_t step2 = block_x * 2;
        body << "    const int64_t N4 = " << n4_e << ", u_lim = N4 & ~int64_t(" << (step2 - 1) << ");\n"
             << "    float s1a=0.0f, s1b=0.0f, q0=0.0f, q1=0.0f, q2=0.0f, q3=0.0f;\n"
             << "    for (int64_t b4 = 0; __builtin_amdgcn_readfirstlane(static_cast<int>(b4 < u_lim)); b4 += " << step2 << ") {\n"
             << "      int64_t j4 = b4 + tid;\n"
             << "      float4 va = " << f4_ld(x, ref_off + " + (j4 << 2)") << ", vb = " << f4_ld(x, ref_off + " + ((j4 + " + std::to_string(block_x) + ") << 2)") << ";\n"
             << "      float a0=va.x-ref, a1=va.y-ref, a2=va.z-ref, a3=va.w-ref, b0=vb.x-ref, b1=vb.y-ref, b2=vb.z-ref, b3=vb.w-ref;\n"
             << "      s1a += a0+a1+a2+a3; s1b += b0+b1+b2+b3; q0 = fmaf(a0,a0,fmaf(b0,b0,q0)); q1 = fmaf(a1,a1,fmaf(b1,b1,q1)); q2 = fmaf(a2,a2,fmaf(b2,b2,q2)); q3 = fmaf(a3,a3,fmaf(b3,b3,q3)); cnt += 8; }\n"
             << "    if (u_lim + tid < N4) { float4 va = " << f4_ld(x, ref_off + " + ((u_lim + tid) << 2)") << "; float a0=va.x-ref, a1=va.y-ref, a2=va.z-ref, a3=va.w-ref;\n"
             << "      s1a += a0+a1+a2+a3; q0 = fmaf(a0,a0,q0); q1 = fmaf(a1,a1,q1); q2 = fmaf(a2,a2,q2); q3 = fmaf(a3,a3,q3); cnt += 4; }\n"
             << "    if (u_lim + " << block_x << " + tid < N4) { float4 vb = " << f4_ld(x, ref_off + " + ((u_lim + " + std::to_string(block_x) + " + tid) << 2)") << "; float b0=vb.x-ref, b1=vb.y-ref, b2=vb.z-ref, b3=vb.w-ref;\n"
             << "      s1b += b0+b1+b2+b3; q0 = fmaf(b0,b0,q0); q1 = fmaf(b1,b1,q1); q2 = fmaf(b2,b2,q2); q3 = fmaf(b3,b3,q3); cnt += 4; }\n"
             << "    s1 = s1a + s1b; s2 = (q0 + q1) + (q2 + q3);\n";
      }
      body << "  } else { " << sc_lp << " }\n"
           << "  const float fc = static_cast<float>(cnt), lm = s1 / fmaxf(fc, 1.0f);\n"
           << "  RnWelford w = rn_blk_welford(RnWelford{ref + lm, fmaxf(0.0f, s2 - s1 * lm), fc});\n";
    };
    auto emit_welford_reg_helper = [&]() {
      helpers << "template <int K4, bool PER_ELEM, bool HAS_W, bool HAS_B>\nstatic __device__ __forceinline__ void rn_welford_reg_f4("
              << "const float* __restrict__ xp, float* __restrict__ op, const float* __restrict__ wp, const float* __restrict__ bp, float ws, float bs, int64_t D, int64_t D4, int64_t tid, float eps) {\n"
              << "  float4 r[K4]; const float ref = xp[0]; float s1a=0.0f, q0=0.0f, q1=0.0f, q2=0.0f, q3=0.0f; int64_t cnt = 0;\n  #pragma unroll\n"
              << "  for (int k = 0; k < K4; ++k) { int64_t j4 = tid + static_cast<int64_t>(k) * " << block_x << ";\n"
              << "    if (j4 < D4) { float4 v = *reinterpret_cast<const float4*>(xp + (j4 << 2)); r[k] = v;\n"
              << "      float d0=v.x-ref, d1=v.y-ref, d2=v.z-ref, d3=v.w-ref; s1a += d0+d1+d2+d3; q0=fmaf(d0,d0,q0); q1=fmaf(d1,d1,q1); q2=fmaf(d2,d2,q2); q3=fmaf(d3,d3,q3); cnt += 4; } }\n"
              << "  float fc = static_cast<float>(cnt), lm = s1a / fmaxf(fc, 1.0f);\n"
              << "  RnWelford w = rn_blk_welford(RnWelford{ref + lm, fmaxf(0.0f, (q0+q1)+(q2+q3) - s1a * lm), fc});\n"
              << "  float mean = w.mean, inv = rsqrtf(fmaxf(0.0f, w.m2 / static_cast<float>(D)) + eps), sc_s = HAS_W ? (ws * inv) : inv, sh_s = HAS_B ? (bs - mean * sc_s) : (-mean * sc_s);\n  #pragma unroll\n"
              << "  for (int k = 0; k < K4; ++k) { int64_t j4 = tid + static_cast<int64_t>(k) * " << block_x << ";\n"
              << "    if (j4 < D4) { float4 v = r[k];\n"
              << "      if (PER_ELEM) { float4 wv = HAS_W ? *reinterpret_cast<const float4*>(wp + (j4 << 2)) : make_float4(1,1,1,1), bv = HAS_B ? *reinterpret_cast<const float4*>(bp + (j4 << 2)) : make_float4(0,0,0,0);\n"
              << "        *reinterpret_cast<float4*>(op + (j4 << 2)) = make_float4((v.x-mean)*inv*wv.x+bv.x, (v.y-mean)*inv*wv.y+bv.y, (v.z-mean)*inv*wv.z+bv.z, (v.w-mean)*inv*wv.w+bv.w);\n"
              << "      } else { *reinterpret_cast<float4*>(op + (j4 << 2)) = make_float4(fmaf(v.x,sc_s,sh_s), fmaf(v.y,sc_s,sh_s), fmaf(v.z,sc_s,sh_s), fmaf(v.w,sc_s,sh_s)); } } }\n}\n";
    };

    auto rem = remaining_ptrs(ptrs, ptrs[0], out_i);
    if (kind == "layer_norm") {
      if (ptrs.size() < 2 || sc.empty()) return false;
      std::string d_s = (sc.size() >= 3) ? ("(" + sc[1] + " * " + sc[2] + ")") : (sc.size() == 2 ? sc[1] : sc[0]);
      if (stage == 1) {
        emit_wave64_helpers(helpers, block_x, false, false, false, false, false, true);
        body << "  const int64_t D = " << d_s << ", row = static_cast<int64_t>(blockIdx.y), tid = static_cast<int64_t>(threadIdx.x);\n  if (__builtin_amdgcn_readfirstlane(static_cast<int>(D <= 0))) return;\n  double s1 = 0.0, s2 = 0.0;\n"
             << "  if (" << f4_guard({&x}, "(D & 3) == 0") << ") { const int64_t D4 = D >> 2, b0 = static_cast<int64_t>(blockIdx.x) * " << block_x << ", st = static_cast<int64_t>(gridDim.x) * " << block_x << ";\n"
             << "    float a0=0.0f, a1=0.0f, b0a=0.0f, b1a=0.0f; int ct = 0; int64_t j4 = b0 + tid;\n"
             << "    for (; j4 + st < D4; j4 += st * 2) {\n"
             << "      float4 v0 = " << f4_ld(x, "row * D + (j4 << 2)") << ", v1 = " << f4_ld(x, "row * D + ((j4 + st) << 2)") << ";\n"
             << "      a0 += v0.x + v0.y + v1.x + v1.y; a1 += v0.z + v0.w + v1.z + v1.w;\n"
             << "      b0a = fmaf(v0.x,v0.x,fmaf(v0.y,v0.y,fmaf(v1.x,v1.x,fmaf(v1.y,v1.y,b0a))));\n"
             << "      b1a = fmaf(v0.z,v0.z,fmaf(v0.w,v0.w,fmaf(v1.z,v1.z,fmaf(v1.w,v1.w,b1a))));\n"
             << "      if (++ct == 32) { s1 += static_cast<double>(a0) + a1; s2 += static_cast<double>(b0a) + b1a; a0 = a1 = b0a = b1a = 0.0f; ct = 0; } }\n"
             << "    if (j4 < D4) { float4 v0 = " << f4_ld(x, "row * D + (j4 << 2)") << "; a0 += v0.x + v0.y; a1 += v0.z + v0.w; b0a = fmaf(v0.x,v0.x,fmaf(v0.y,v0.y,b0a)); b1a = fmaf(v0.z,v0.z,fmaf(v0.w,v0.w,b1a)); }\n"
             << "    s1 += static_cast<double>(a0) + a1; s2 += static_cast<double>(b0a) + b1a;\n"
             << "  } else { for (int64_t j = static_cast<int64_t>(blockIdx.x) * " << block_x << " + tid; j < D; j += static_cast<int64_t>(gridDim.x) * " << block_x << ") {\n"
             << "    double xv = static_cast<double>(" << emit_ld_f32(x, "row * D + j") << "); s1 += xv; s2 += xv * xv; } }\n"
             << "  s1 = rn_blk_sum_f64(s1); s2 = rn_blk_sum_f64(s2);\n"
             << "  if (threadIdx.x == 0) { atomicAdd(" << out.name << " + row * 2, static_cast<float>(s1)); atomicAdd(" << out.name << " + row * 2 + 1, static_cast<float>(s2)); }\n";
        return true;
      }
      int p_i = (stage == 2) ? pick_by_name(rem, {"stat", "partial", "buf"}) : -1; if (stage == 2 && p_i < 0 && !rem.empty()) p_i = rem[0];
      int w_i = has_w ? pick_by_name(rem, {"weight", "gamma", "w"}, p_i) : -1, b_i = has_b ? pick_by_name(rem, {"bias", "beta", "b"}, p_i, w_i) : -1;
      if (has_w && w_i < 0) for (int idx : rem) if (idx != p_i) { w_i = idx; break; }
      if (has_b && b_i < 0) for (int idx : rem) if (idx != p_i && idx != w_i) { b_i = idx; break; }
      const ArgInfo *wp = (w_i >= 0) ? &args[w_i] : nullptr, *bp = (b_i >= 0) ? &args[b_i] : nullptr;
      auto ln_f4_expr = [&]() {
        auto comp = [&](char c) { return "(v." + std::string(1, c) + " - mean) * inv" + (wp ? " * wv." + std::string(1, c) : "") + (bp ? " + bv." + std::string(1, c) : ""); };
        return "make_float4(" + comp('x') + ", " + comp('y') + ", " + comp('z') + ", " + comp('w') + ")";
      };
      if (stage == 2 && p_i >= 0) {
        body << "  const int64_t D = " << d_s << ", row = static_cast<int64_t>(blockIdx.y), tid = static_cast<int64_t>(threadIdx.x);\n  if (__builtin_amdgcn_readfirstlane(static_cast<int>(D <= 0))) return;\n"
             << "  const float mean = " << emit_ld_f32(args[p_i], "row * 2") << " / static_cast<float>(D), inv = rsqrtf(fmaxf(0.0f, " << emit_ld_f32(args[p_i], "row * 2 + 1") << " / static_cast<float>(D) - mean * mean) + " << eps_s << ");\n"
             << "  if (" << f4_guard({&x, &out, wp, bp}, "(D & 3) == 0") << ") { const int64_t D4 = D >> 2, st = static_cast<int64_t>(gridDim.x) * " << block_x << "; int64_t j4 = static_cast<int64_t>(blockIdx.x) * " << block_x << " + tid;\n"
             << "    for (; j4 + st < D4; j4 += st * 2) {\n"
             << "      { float4 v = " << f4_ld(x, "row * D + (j4 << 2)") << "; " << (wp ? ("float4 wv = " + f4_ld(*wp, "j4 << 2") + "; ") : "") << (bp ? ("float4 bv = " + f4_ld(*bp, "j4 << 2") + "; ") : "")
             << f4_st_nt(out, "row * D + (j4 << 2)", ln_f4_expr()) << "; }\n"
             << "      { int64_t j1 = j4 + st; float4 v = " << f4_ld(x, "row * D + (j1 << 2)") << "; " << (wp ? ("float4 wv = " + f4_ld(*wp, "j1 << 2") + "; ") : "") << (bp ? ("float4 bv = " + f4_ld(*bp, "j1 << 2") + "; ") : "")
             << f4_st_nt(out, "row * D + (j1 << 2)", ln_f4_expr()) << "; }\n    }\n"
             << "    if (j4 < D4) { float4 v = " << f4_ld(x, "row * D + (j4 << 2)") << "; " << (wp ? ("float4 wv = " + f4_ld(*wp, "j4 << 2") + "; ") : "") << (bp ? ("float4 bv = " + f4_ld(*bp, "j4 << 2") + "; ") : "")
             << f4_st_nt(out, "row * D + (j4 << 2)", ln_f4_expr()) << "; }\n"
             << "  } else { for (int64_t j = static_cast<int64_t>(blockIdx.x) * " << block_x << " + tid; j < D; j += static_cast<int64_t>(gridDim.x) * " << block_x << ") {\n"
             << "    " << emit_st_f32(out, "row * D + j", "(" + emit_ld_f32(x, "row * D + j") + " - mean) * inv" + (wp ? (" * " + emit_ld_f32(*wp, "j")) : "") + (bp ? (" + " + emit_ld_f32(*bp, "j")) : "")) << "; } }\n";
        return true;
      }
      emit_wave64_helpers(helpers, block_x, false, false, false, false, true);
      const bool f4_stat = f4_static_ok({&x, &out, wp, bp}); if (f4_stat && !stream_only) emit_welford_reg_helper();
      bool has_nrow = (sc.size() >= 2); if (has_nrow) body << "  const int64_t N_rows = " << sc[0] << ";\n";
      body << "  const int64_t D = " << d_s << ", row = static_cast<int64_t>(blockIdx.x), tid = static_cast<int64_t>(threadIdx.x);\n"
           << "  if (__builtin_amdgcn_readfirstlane(static_cast<int>(" << (has_nrow ? "(N_rows <= 0 || D <= 0)" : "(D <= 0)") << "))) return;\n";
      if (has_nrow) {
        const int64_t wpb = std::max<int64_t>(1, block_x / 64);
        std::string aff_l = (wp ? (" * " + emit_ld_f32(*wp, "lane")) : "") + (bp ? (" + " + emit_ld_f32(*bp, "lane")) : "");
        std::string aff_k = (wp ? (" * " + emit_ld_f32(*wp, "k")) : "") + (bp ? (" + " + emit_ld_f32(*bp, "k")) : "");
        body << "  if (__builtin_amdgcn_readfirstlane(static_cast<int>(D <= 256 && N_rows > static_cast<int64_t>(gridDim.x)))) {\n"
             << "    const int64_t lane = tid & 63, r0 = row * " << wpb << " + __builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.x >> 6));\n"
             << "    const bool d64 = __builtin_amdgcn_readfirstlane(static_cast<int>(D <= 64));\n"
             << "    for (int64_t r = r0; __builtin_amdgcn_readfirstlane(static_cast<int>(r < N_rows)); r += static_cast<int64_t>(gridDim.x) * " << wpb << ") {\n"
             << "      const int64_t rbase = r * D;\n      if (d64) {\n"
             << "        const float v = (lane < D) ? " << emit_ld_f32(x, "rbase + lane") << " : 0.0f; float sum = v; for (int o = 32; o >= 1; o >>= 1) sum += __shfl_xor(sum, o, 64);\n"
             << "        const float mean = sum / static_cast<float>(D); float m2 = (lane < D) ? ((v - mean) * (v - mean)) : 0.0f; for (int o = 32; o >= 1; o >>= 1) m2 += __shfl_xor(m2, o, 64);\n"
             << "        const float inv = rsqrtf(fmaxf(0.0f, m2 / static_cast<float>(D)) + " << eps_s << "); if (lane < D) " << emit_st_f32(out, "rbase + lane", "(v - mean) * inv" + aff_l) << ";\n"
             << "      } else {\n        const float ref = " << emit_ld_f32(x, "rbase") << "; float s1 = 0.0f, s2 = 0.0f;\n"
             << "        for (int64_t k = lane; k < D; k += 64) { float d = " << emit_ld_f32(x, "rbase + k") << " - ref; s1 += d; s2 = fmaf(d, d, s2); }\n"
             << "        for (int o = 32; o >= 1; o >>= 1) { s1 += __shfl_xor(s1, o, 64); s2 += __shfl_xor(s2, o, 64); }\n"
             << "        const float lm = s1 / static_cast<float>(D), mean = ref + lm, inv = rsqrtf(fmaxf(0.0f, (s2 - s1 * lm) / static_cast<float>(D)) + " << eps_s << ");\n"
             << "        for (int64_t k = lane; k < D; k += 64) " << emit_st_f32(out, "rbase + k", "(" + emit_ld_f32(x, "rbase + k") + " - mean) * inv" + aff_k) << ";\n      }\n    }\n    return;\n  }\n"
             << "  if (__builtin_amdgcn_readfirstlane(static_cast<int>(row >= N_rows))) return;\n";
      }
      body << "  const int64_t base = row * D;\n  const bool f4_ok = " << f4_guard({&x, &out, wp, bp}, "(D & 3) == 0") << ";\n";
      if (f4_stat && !stream_only) {
        std::string w_arg = wp ? wp->name : "nullptr", b_arg = bp ? bp->name : "nullptr";
        body << "  if (__builtin_amdgcn_readfirstlane(static_cast<int>(f4_ok && (D >> 2) <= " << (block_x * mk4) << "))) {\n"
             << "    const int64_t D4 = D >> 2; const float *xp = " << x.name << " + base; float *op = " << out.name << " + base;\n";
        emit_k4_dispatch("    ", "D4", "rn_welford_reg_f4<", std::string(", true, ") + (wp ? "true" : "false") + ", " + (bp ? "true" : "false") + ">(xp, op, " + w_arg + ", " + b_arg + ", 1.0f, 0.0f, D, D4, tid, " + eps_s + ")");
        body << "    return;\n  }\n";
      }
      emit_mom_welford("base", "D >> 2", "for (int64_t j = tid; j < D; j += " + std::to_string(block_x) + ") { float d = " + emit_ld_f32(x, "base + j") + " - ref; s1 += d; s2 = fmaf(d, d, s2); ++cnt; }");
      body << "  const float mean = w.mean, inv = rsqrtf(fmaxf(0.0f, w.m2 / static_cast<float>(D)) + " << eps_s << ");\n  if (f4_ok) {\n";
      if (wp || bp) {
        const int64_t step2 = block_x * 2;
        auto emit_ln4_step = [&](const char *ind, const std::string &j_e) {
          body << ind << "{ int64_t j4 = " << j_e << "; float4 v = " << f4_ld(x, "base + (j4 << 2)") << "; "
               << (wp ? ("float4 wv = " + f4_ld(*wp, "j4 << 2") + "; ") : "")
               << (bp ? ("float4 bv = " + f4_ld(*bp, "j4 << 2") + "; ") : "")
               << f4_st_nt(out, "base + (j4 << 2)", ln_f4_expr()) << "; }\n";
        };
        body << "    const int64_t D4 = D >> 2, l_ulim = D4 & ~int64_t(" << (step2 - 1) << ");\n"
             << "    for (int64_t b4 = 0; __builtin_amdgcn_readfirstlane(static_cast<int>(b4 < l_ulim)); b4 += " << step2 << ") {\n";
        emit_ln4_step("      ", "b4 + tid");
        emit_ln4_step("      ", "b4 + " + std::to_string(block_x) + " + tid");
        body << "    }\n    if (l_ulim + tid < D4)\n";
        emit_ln4_step("      ", "l_ulim + tid");
        body << "    if (l_ulim + " << block_x << " + tid < D4)\n";
        emit_ln4_step("      ", "l_ulim + " + std::to_string(block_x) + " + tid");
      } else emit_aff_f4("    ", "base", "D", "inv", "(-mean * inv)", nullptr, is_cdna3);
      body << "  } else {\n"
           << "    const int64_t l_dlim = D & ~int64_t(" << (block_x - 1) << ");\n"
           << "    for (int64_t jb = 0; __builtin_amdgcn_readfirstlane(static_cast<int>(jb < l_dlim)); jb += " << block_x << ") { int64_t j = jb + tid; "
           << emit_st_f32(out, "base + j", "(" + emit_ld_f32(x, "base + j") + " - mean) * inv" + (wp ? (" * " + emit_ld_f32(*wp, "j")) : "") + (bp ? (" + " + emit_ld_f32(*bp, "j")) : "")) << "; }\n"
           << "    if (l_dlim + tid < D) { int64_t j = l_dlim + tid; "
           << emit_st_f32(out, "base + j", "(" + emit_ld_f32(x, "base + j") + " - mean) * inv" + (wp ? (" * " + emit_ld_f32(*wp, "j")) : "") + (bp ? (" + " + emit_ld_f32(*bp, "j")) : "")) << "; }\n  }\n";
      return true;
    }

    if (kind == "batch_norm") {
      if (ptrs.size() < 2 || sc.size() < 3) return false;
      int rm_i = pick_by_name(rem, {"running_mean", "rm"}), rv_i = pick_by_name(rem, {"running_var", "rv"}, rm_i);
      int w_i = has_w ? pick_by_name(rem, {"weight", "gamma", "w"}, rm_i, rv_i) : -1, b_i = has_b ? pick_by_name(rem, {"bias", "beta", "b"}, rm_i, rv_i) : -1;
      if (rm_i >= 0 && rv_i >= 0) {
        std::string sc_e = (w_i >= 0 ? (emit_ld_f32(args[w_i], "c") + " * ") : "") + "rsqrtf(fmaxf(0.0f, " + emit_ld_f32(args[rv_i], "c") + ") + " + eps_s + ")";
        std::string sh_e = (b_i >= 0 ? (emit_ld_f32(args[b_i], "c") + " - ") : "-") + emit_ld_f32(args[rm_i], "c") + " * sc_v";
        body << "  const int64_t N = " << sc[0] << ", C = " << sc[1] << ", HW = " << sc[2] << ", NC = N * C, tot = NC * HW;\n  if (__builtin_amdgcn_readfirstlane(static_cast<int>(C <= 0 || HW <= 0 || tot <= 0))) return;\n"
             << "  const uint32_t c_u = static_cast<uint32_t>(C), hw_u = static_cast<uint32_t>(HW);\n"
             << "  const int64_t tid = static_cast<int64_t>(threadIdx.x), hw_b = static_cast<int64_t>(blockIdx.x) * " << (block_x * 4) << ", hw_s = static_cast<int64_t>(gridDim.x) * " << (block_x * 4) << ";\n"
             << "  if (__builtin_amdgcn_readfirstlane(static_cast<int>(gridDim.y > 1 || NC == 1))) {\n"
             << "    if (" << f4_guard({&x, &out}, "(HW & 3) == 0") << ") { for (int64_t nc = static_cast<int64_t>(blockIdx.y); nc < NC; nc += static_cast<int64_t>(gridDim.y)) {\n"
             << "      const int64_t c = static_cast<int64_t>(static_cast<uint32_t>(nc) % c_u), base = nc * HW; const float sc_v = " << sc_e << ", sh_v = " << sh_e << ";\n"
             << "      for (int64_t hw0 = hw_b; hw0 < HW; hw0 += hw_s) { int64_t hw = hw0 + (tid << 2); if (hw < HW) { float4 v = " << f4_ld(x, "base + hw") << "; "
             << f4_st_nt(out, "base + hw", "make_float4(fmaf(v.x,sc_v,sh_v), fmaf(v.y,sc_v,sh_v), fmaf(v.z,sc_v,sh_v), fmaf(v.w,sc_v,sh_v))") << "; } } }\n"
             << "    } else { for (int64_t nc = static_cast<int64_t>(blockIdx.y); nc < NC; nc += static_cast<int64_t>(gridDim.y)) {\n"
             << "      const int64_t c = static_cast<int64_t>(static_cast<uint32_t>(nc) % c_u), base = nc * HW; const float sc_v = " << sc_e << ", sh_v = " << sh_e << ";\n"
             << "      for (int64_t hw0 = hw_b; hw0 < HW; hw0 += hw_s) { int64_t lim = (hw0 + " << (block_x * 4) << " < HW) ? (hw0 + " << (block_x * 4) << ") : HW;\n"
             << "        for (int64_t hw = hw0 + tid; hw < lim; hw += " << block_x << ") " << emit_st_f32(out, "base + hw", "fmaf(" + emit_ld_f32(x, "base + hw") + ", sc_v, sh_v)") << "; } } }\n"
             << "  } else { for (int64_t idx = static_cast<int64_t>(blockIdx.x) * " << block_x << " + tid; idx < tot; idx += static_cast<int64_t>(gridDim.x) * " << block_x << ") {\n"
             << "    int64_t c = static_cast<int64_t>((static_cast<uint32_t>(idx) / hw_u) % c_u); float sc_v = " << sc_e << ", sh_v = " << sh_e << "; " << emit_st_f32(out, "idx", "fmaf(" + emit_ld_f32(x, "idx") + ", sc_v, sh_v)") << "; } }\n";
        return true;
      }
      emit_wave64_helpers(helpers, block_x, false, false, false, false, true);
      body << "  const int64_t N = " << sc[0] << ", C = " << sc[1] << ", HW = " << sc[2] << ", c = static_cast<int64_t>(blockIdx.x), tot = N * HW;\n"
           << "  if (__builtin_amdgcn_readfirstlane(static_cast<int>(c >= C || N <= 0 || HW <= 0))) return;\n  RnWelford w{0.0f, 0.0f, 0.0f}; const uint32_t hw_u = static_cast<uint32_t>(HW);\n"
           << "  for (int64_t idx = static_cast<int64_t>(threadIdx.x); idx < tot; idx += " << block_x << ") {\n"
           << "    uint32_t iu = static_cast<uint32_t>(idx); rn_welford_merge(w, " << emit_ld_f32(x, "(static_cast<int64_t>(iu / hw_u) * C + c) * HW + static_cast<int64_t>(iu % hw_u)") << ", 0.0f, 1.0f); }\n"
           << "  w = rn_blk_welford(w); float mean = w.mean, inv = rsqrtf(fmaxf(0.0f, w.m2 / static_cast<float>(tot)) + " << eps_s << ");\n"
           << "  for (int64_t idx = static_cast<int64_t>(threadIdx.x); idx < tot; idx += " << block_x << ") {\n"
           << "    uint32_t iu = static_cast<uint32_t>(idx); int64_t off = (static_cast<int64_t>(iu / hw_u) * C + c) * HW + static_cast<int64_t>(iu % hw_u);\n"
           << "    " << emit_st_f32(out, "off", "(" + emit_ld_f32(x, "off") + " - mean) * inv" + (w_i >= 0 ? (" * " + emit_ld_f32(args[w_i], "c")) : "") + (b_i >= 0 ? (" + " + emit_ld_f32(args[b_i], "c")) : "")) << "; }\n";
      return true;
    }

    if (kind == "instance_norm" || kind == "group_norm") {
      if (ptrs.size() < 2 || sc.size() < 2) return false;
      int p_i = ((kind == "group_norm" || kind == "instance_norm") && eff_stage == 2) ? pick_by_name(rem, {"stat", "partial", "buf"}) : -1;
      if ((kind == "group_norm" || kind == "instance_norm") && eff_stage == 2 && p_i < 0 && !rem.empty()) p_i = rem[0];
      int w_i = has_w ? pick_by_name(rem, {"weight", "gamma", "w"}, p_i) : -1, b_i = has_b ? pick_by_name(rem, {"bias", "beta", "b"}, p_i, w_i) : -1;
      if (has_w && w_i < 0) for (int idx : rem) if (idx != p_i) { w_i = idx; break; }
      if (has_b && b_i < 0) for (int idx : rem) if (idx != p_i && idx != w_i) { b_i = idx; break; }
      bool has_n = (sc.size() >= 3), n_is_ng = false; std::string n_s, c_s = sc[0], hw_s = sc[1];
      if (has_n) {
        std::string s0 = (sc_idx.size() >= 1 && sc_idx[0] >= 0) ? lo_ascii(args[sc_idx[0]].name) : "";
        std::string s2 = (sc_idx.size() >= 3 && sc_idx[2] >= 0) ? lo_ascii(args[sc_idx[2]].name) : "";
        if (!s0.empty() && s0[0] == 'c') { c_s = sc[0]; hw_s = sc[1]; n_s = sc[2]; n_is_ng = (s2.find("group") != std::string::npos); }
        else { n_s = sc[0]; c_s = sc[1]; hw_s = sc[2]; }
      }
      if (kind == "group_norm" && has_n && (stage_ce == 1 || (stage_ce == 2 && p_i >= 0))) {
        body << "  const int64_t " << (n_is_ng ? "N_G" : "N") << " = " << n_s << ", C = " << c_s << ", HW = " << hw_s << ", G = " << ng << ";\n"
             << "  const int64_t bid = static_cast<int64_t>(blockIdx.x), tid = static_cast<int64_t>(threadIdx.x);\n"
             << "  const uint32_t g_u = static_cast<uint32_t>(G), c_u = static_cast<uint32_t>(C);\n"
             << "  const int64_t cpg_raw = static_cast<int64_t>(c_u / g_u), cpg = (cpg_raw > 1 ? cpg_raw : int64_t(1));\n"
             << "  if (__builtin_amdgcn_readfirstlane(static_cast<int>(C <= 0 || HW <= 0 || bid >= " << (n_is_ng ? "N_G" : "N * G") << "))) return;\n"
             << "  const uint32_t bu = static_cast<uint32_t>(bid); const int64_t n = static_cast<int64_t>(bu / g_u), g = static_cast<int64_t>(bu % g_u), c0 = g * cpg;\n";
        if (stage_ce == 1) {
          emit_wave64_helpers(helpers, block_x, false, false, false, false, false, true);
          const int64_t step4 = block_x * 4;
          body << "  double s1 = 0.0, s2 = 0.0;\n"
               << "  if (" << f4_guard({&x}, "(HW & 3) == 0") << ") {\n"
               << "    const int64_t HW4 = HW >> 2, u_lim = HW4 & ~int64_t(" << (step4 - 1) << ");\n"
               << "    float a0=0.0f, a1=0.0f, b0a=0.0f, b1a=0.0f; int ct = 0;\n"
               << "    for (int64_t ch = c0; ch < c0 + cpg; ++ch) { const int64_t c_base = (n * C + ch) * HW;\n"
               << "      const float *gn_xal = static_cast<const float*>(__builtin_assume_aligned(" << x.name << " + c_base, 16));\n"
               << "      for (int64_t b4 = 0; __builtin_amdgcn_readfirstlane(static_cast<int>(b4 < u_lim)); b4 += " << step4 << ") {\n"
               << "        int64_t o0 = (b4 + tid) << 2;\n"
               << "        float4 v0 = *reinterpret_cast<const float4*>(gn_xal + o0), v1 = *reinterpret_cast<const float4*>(gn_xal + o0 + " << (block_x * 4) << ");\n"
               << "        float4 v2 = *reinterpret_cast<const float4*>(gn_xal + o0 + " << (block_x * 8) << "), v3 = *reinterpret_cast<const float4*>(gn_xal + o0 + " << (block_x * 12) << ");\n"
               << "        a0 += (v0.x + v0.y) + (v1.x + v1.y) + (v2.x + v2.y) + (v3.x + v3.y);\n"
               << "        a1 += (v0.z + v0.w) + (v1.z + v1.w) + (v2.z + v2.w) + (v3.z + v3.w);\n"
               << "        b0a = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v2.x, v2.x, fmaf(v2.y, v2.y, fmaf(v3.x, v3.x, fmaf(v3.y, v3.y, b0a))))))));\n"
               << "        b1a = fmaf(v0.z, v0.z, fmaf(v0.w, v0.w, fmaf(v1.z, v1.z, fmaf(v1.w, v1.w, fmaf(v2.z, v2.z, fmaf(v2.w, v2.w, fmaf(v3.z, v3.z, fmaf(v3.w, v3.w, b1a))))))));\n"
               << "        if (++ct == 32) { s1 += static_cast<double>(a0) + a1; s2 += static_cast<double>(b0a) + b1a; a0 = a1 = b0a = b1a = 0.0f; ct = 0; }\n"
               << "      }\n"
               << "      for (int64_t tb = u_lim; __builtin_amdgcn_readfirstlane(static_cast<int>(tb < HW4)); tb += " << block_x << ") {\n"
               << "        if (tb + tid < HW4) { float4 v0 = *reinterpret_cast<const float4*>(gn_xal + ((tb + tid) << 2)); a0 += v0.x + v0.y; a1 += v0.z + v0.w; b0a = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, b0a)); b1a = fmaf(v0.z, v0.z, fmaf(v0.w, v0.w, b1a)); }\n"
               << "      }\n    }\n"
               << "    s1 += static_cast<double>(a0) + a1; s2 += static_cast<double>(b0a) + b1a;\n"
               << "  } else {\n"
               << "    for (int64_t ch = c0; ch < c0 + cpg; ++ch) { const int64_t c_base = (n * C + ch) * HW;\n"
               << "      for (int64_t j = tid; j < HW; j += " << block_x << ") { double xv = static_cast<double>(" << emit_ld_f32(x, "c_base + j") << "); s1 += xv; s2 += xv * xv; }\n"
               << "    }\n  }\n"
               << "  s1 = rn_blk_sum_f64(s1); s2 = rn_blk_sum_f64(s2);\n"
               << "  if (tid == 0) { const double tot_d = static_cast<double>(cpg * HW), mean_d = s1 / tot_d;\n"
               << "    const float mean = static_cast<float>(mean_d), inv = rsqrtf(fmaxf(0.0f, static_cast<float>(s2 / tot_d - mean_d * mean_d)) + " << eps_s << ");\n"
               << "    " << emit_st_f32(out, "bid * 2", "mean") << "; " << emit_st_f32(out, "bid * 2 + 1", "inv") << "; }\n";
          return true;
        }
        body << "  const float mean = " << emit_ld_f32(args[p_i], "bid * 2") << ", inv = " << emit_ld_f32(args[p_i], "bid * 2 + 1") << ";\n"
             << "  if (" << f4_guard({&x, &out}, "(HW & 3) == 0") << ") {\n"
             << "    const int64_t HW4 = HW >> 2, u_lim = HW4 & ~int64_t(" << (block_x * 4 - 1) << ");\n"
             << "    for (int64_t ch = c0; ch < c0 + cpg; ++ch) {\n"
             << "      const int64_t c_base = (n * C + ch) * HW;\n"
             << "      const float sc_v = " << (w_i >= 0 ? (emit_ld_f32(args[w_i], "ch") + " * inv") : "inv")
             << ", sh_v = " << (b_i >= 0 ? (emit_ld_f32(args[b_i], "ch") + " - mean * sc_v") : "-mean * sc_v") << ";\n"
             << "      const float *gn_xal = static_cast<const float*>(__builtin_assume_aligned(" << x.name << " + c_base, 16));\n"
             << "      float *gn_oal = static_cast<float*>(__builtin_assume_aligned(" << out.name << " + c_base, 16));\n"
             << "      for (int64_t b4 = 0; __builtin_amdgcn_readfirstlane(static_cast<int>(b4 < u_lim)); b4 += " << (block_x * 4) << ") {\n"
             << "        int64_t o0 = (b4 + tid) << 2, o1 = o0 + " << (block_x * 4) << ", o2 = o0 + " << (block_x * 8) << ", o3 = o0 + " << (block_x * 12) << ";\n"
             << "        float4 v0 = *reinterpret_cast<const float4*>(gn_xal + o0), v1 = *reinterpret_cast<const float4*>(gn_xal + o1);\n"
             << "        float4 v2 = *reinterpret_cast<const float4*>(gn_xal + o2), v3 = *reinterpret_cast<const float4*>(gn_xal + o3);\n"
             << "        *reinterpret_cast<float4*>(gn_oal + o0) = make_float4(fmaf(v0.x,sc_v,sh_v), fmaf(v0.y,sc_v,sh_v), fmaf(v0.z,sc_v,sh_v), fmaf(v0.w,sc_v,sh_v));\n"
             << "        *reinterpret_cast<float4*>(gn_oal + o1) = make_float4(fmaf(v1.x,sc_v,sh_v), fmaf(v1.y,sc_v,sh_v), fmaf(v1.z,sc_v,sh_v), fmaf(v1.w,sc_v,sh_v));\n"
             << "        *reinterpret_cast<float4*>(gn_oal + o2) = make_float4(fmaf(v2.x,sc_v,sh_v), fmaf(v2.y,sc_v,sh_v), fmaf(v2.z,sc_v,sh_v), fmaf(v2.w,sc_v,sh_v));\n"
             << "        *reinterpret_cast<float4*>(gn_oal + o3) = make_float4(fmaf(v3.x,sc_v,sh_v), fmaf(v3.y,sc_v,sh_v), fmaf(v3.z,sc_v,sh_v), fmaf(v3.w,sc_v,sh_v));\n      }\n"
             << "      for (int64_t tb = u_lim; __builtin_amdgcn_readfirstlane(static_cast<int>(tb < HW4)); tb += " << block_x << ") {\n"
             << "        if (tb + tid < HW4) { int64_t o0 = (tb + tid) << 2; float4 v0 = *reinterpret_cast<const float4*>(gn_xal + o0);\n"
             << "          *reinterpret_cast<float4*>(gn_oal + o0) = make_float4(fmaf(v0.x,sc_v,sh_v), fmaf(v0.y,sc_v,sh_v), fmaf(v0.z,sc_v,sh_v), fmaf(v0.w,sc_v,sh_v)); }\n      }\n    }\n  } else {\n"
             << "    for (int64_t ch = c0; ch < c0 + cpg; ++ch) { const int64_t c_base = (n * C + ch) * HW;\n"
             << "      const float sc_v = " << (w_i >= 0 ? (emit_ld_f32(args[w_i], "ch") + " * inv") : "inv")
             << ", sh_v = " << (b_i >= 0 ? (emit_ld_f32(args[b_i], "ch") + " - mean * sc_v") : "-mean * sc_v") << ";\n"
             << "      for (int64_t j = tid; j < HW; j += " << block_x << ") " << emit_st_f32(out, "c_base + j", "fmaf(" + emit_ld_f32(x, "c_base + j") + ", sc_v, sh_v)") << ";\n    }\n  }\n";
        return true;
      }
      if (kind == "group_norm" && has_n && (stage == 1 || (stage == 2 && p_i >= 0))) {
        body << "  const int64_t " << (n_is_ng ? "N_G" : "N") << " = " << n_s << ", C = " << c_s << ", HW = " << hw_s << ", G = " << ng << ";\n"
             << "  const int64_t bid = static_cast<int64_t>(blockIdx.y), tid = static_cast<int64_t>(threadIdx.x);\n"
             << "  const uint32_t g_u = static_cast<uint32_t>(G), c_u = static_cast<uint32_t>(C);\n"
             << "  const int64_t cpg_raw = static_cast<int64_t>(c_u / g_u), cpg = (cpg_raw > 1 ? cpg_raw : int64_t(1));\n"
             << "  if (__builtin_amdgcn_readfirstlane(static_cast<int>(C <= 0 || HW <= 0 || bid >= " << (n_is_ng ? "N_G" : "N * G") << "))) return;\n"
             << "  const uint32_t bu = static_cast<uint32_t>(bid); const int64_t n = static_cast<int64_t>(bu / g_u), g = static_cast<int64_t>(bu % g_u), c0 = g * cpg;\n";
        if (stage == 1) {
          emit_wave64_helpers(helpers, block_x, false, false, false, false, false, true);
          body << "  double s1 = 0.0, s2 = 0.0;\n"
               << "  if (" << f4_guard({&x}, "(HW & 3) == 0") << ") {\n"
               << "    const int64_t HW4 = HW >> 2, b0 = static_cast<int64_t>(blockIdx.x) * " << block_x << ", st = static_cast<int64_t>(gridDim.x) * " << block_x << ";\n"
               << "    for (int64_t ch = c0; ch < c0 + cpg; ++ch) { const int64_t c_base = (n * C + ch) * HW; int64_t j4 = b0 + tid;\n"
               << "      float a0=0.0f, a1=0.0f, b0a=0.0f, b1a=0.0f;\n"
               << "      for (; j4 + st < HW4; j4 += st * 2) {\n"
               << "        float4 v0 = " << f4_ld(x, "c_base + (j4 << 2)") << ", v1 = " << f4_ld(x, "c_base + ((j4 + st) << 2)") << ";\n"
               << "        a0 += v0.x + v0.y + v1.x + v1.y; a1 += v0.z + v0.w + v1.z + v1.w;\n"
               << "        b0a = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, b0a))));\n"
               << "        b1a = fmaf(v0.z, v0.z, fmaf(v0.w, v0.w, fmaf(v1.z, v1.z, fmaf(v1.w, v1.w, b1a))));\n"
               << "      }\n"
               << "      if (j4 < HW4) { float4 v0 = " << f4_ld(x, "c_base + (j4 << 2)") << "; a0 += v0.x + v0.y; a1 += v0.z + v0.w; b0a = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, b0a)); b1a = fmaf(v0.z, v0.z, fmaf(v0.w, v0.w, b1a)); }\n"
               << "      s1 += static_cast<double>(a0) + a1; s2 += static_cast<double>(b0a) + b1a;\n    }\n"
               << "  } else {\n"
               << "    for (int64_t ch = c0; ch < c0 + cpg; ++ch) { const int64_t c_base = (n * C + ch) * HW;\n"
               << "      for (int64_t j = static_cast<int64_t>(blockIdx.x) * " << block_x << " + tid; j < HW; j += static_cast<int64_t>(gridDim.x) * " << block_x << ") {\n"
               << "        double xv = static_cast<double>(" << emit_ld_f32(x, "c_base + j") << "); s1 += xv; s2 += xv * xv;\n"
               << "      }\n    }\n  }\n"
               << "  s1 = rn_blk_sum_f64(s1); s2 = rn_blk_sum_f64(s2);\n"
               << "  if (threadIdx.x == 0) { atomicAdd(" << out.name << " + bid * 2, static_cast<float>(s1)); atomicAdd(" << out.name << " + bid * 2 + 1, static_cast<float>(s2)); }\n";
          return true;
        }
        body << "  const float tot_f = static_cast<float>(cpg * HW), mean = " << emit_ld_f32(args[p_i], "bid * 2") << " / tot_f,\n"
             << "              inv = rsqrtf(fmaxf(0.0f, " << emit_ld_f32(args[p_i], "bid * 2 + 1") << " / tot_f - mean * mean) + " << eps_s << ");\n"
             << "  if (" << f4_guard({&x, &out}, "(HW & 3) == 0") << ") {\n"
             << "    const int64_t HW4 = HW >> 2, b0 = static_cast<int64_t>(blockIdx.x) * " << block_x << ", st = static_cast<int64_t>(gridDim.x) * " << block_x << ";\n"
             << "    for (int64_t ch = c0; ch < c0 + cpg; ++ch) {\n"
             << "      const int64_t c_base = (n * C + ch) * HW;\n"
             << "      const float sc_v = " << (w_i >= 0 ? (emit_ld_f32(args[w_i], "ch") + " * inv") : "inv")
             << ", sh_v = " << (b_i >= 0 ? (emit_ld_f32(args[b_i], "ch") + " - mean * sc_v") : "-mean * sc_v") << ";\n"
             << "      int64_t j4 = b0 + tid;\n"
             << "      for (; j4 + st < HW4; j4 += st * 2) {\n"
             << "        float4 v0 = " << f4_ld(x, "c_base + (j4 << 2)") << ", v1 = " << f4_ld(x, "c_base + ((j4 + st) << 2)") << ";\n"
             << "        " << f4_st_nt(out, "c_base + (j4 << 2)", "make_float4(fmaf(v0.x,sc_v,sh_v), fmaf(v0.y,sc_v,sh_v), fmaf(v0.z,sc_v,sh_v), fmaf(v0.w,sc_v,sh_v))") << ";\n"
             << "        " << f4_st_nt(out, "c_base + ((j4 + st) << 2)", "make_float4(fmaf(v1.x,sc_v,sh_v), fmaf(v1.y,sc_v,sh_v), fmaf(v1.z,sc_v,sh_v), fmaf(v1.w,sc_v,sh_v))") << ";\n      }\n"
             << "      if (j4 < HW4) { float4 v = " << f4_ld(x, "c_base + (j4 << 2)") << "; "
             << f4_st_nt(out, "c_base + (j4 << 2)", "make_float4(fmaf(v.x,sc_v,sh_v), fmaf(v.y,sc_v,sh_v), fmaf(v.z,sc_v,sh_v), fmaf(v.w,sc_v,sh_v))") << "; }\n    }\n  } else {\n"
             << "    for (int64_t ch = c0; ch < c0 + cpg; ++ch) {\n"
             << "      const int64_t c_base = (n * C + ch) * HW;\n"
             << "      const float sc_v = " << (w_i >= 0 ? (emit_ld_f32(args[w_i], "ch") + " * inv") : "inv")
             << ", sh_v = " << (b_i >= 0 ? (emit_ld_f32(args[b_i], "ch") + " - mean * sc_v") : "-mean * sc_v") << ";\n"
             << "      for (int64_t j = static_cast<int64_t>(blockIdx.x) * " << block_x << " + tid; j < HW; j += static_cast<int64_t>(gridDim.x) * " << block_x << ") "
             << emit_st_f32(out, "c_base + j", "fmaf(" + emit_ld_f32(x, "c_base + j") + ", sc_v, sh_v)") << ";\n    }\n  }\n";
        return true;
      }
      if (kind == "instance_norm" && eff_stage == 2 && p_i >= 0) {
        if (has_n) body << "  const int64_t " << (n_is_ng ? "N_G" : "N") << " = " << n_s << ";\n";
        body << "  const int64_t C = " << c_s << ", HW = " << hw_s << ", bid = static_cast<int64_t>(blockIdx.x), tid = static_cast<int64_t>(threadIdx.x);\n"
             << "  if (__builtin_amdgcn_readfirstlane(static_cast<int>(" << (has_n ? "(bid >= N * C || C <= 0 || HW <= 0)" : "(C <= 0 || HW <= 0)") << "))) return;\n"
             << "  const int64_t c = static_cast<int64_t>(static_cast<uint32_t>(bid) % static_cast<uint32_t>(C)), base = bid * HW;\n"
             << "  const float mean = " << emit_ld_f32(args[p_i], "bid * 2") << ", inv = " << emit_ld_f32(args[p_i], "bid * 2 + 1") << ";\n"
             << "  const float sc_v = " << (w_i >= 0 ? (emit_ld_f32(args[w_i], "c") + " * inv") : "inv")
             << ", sh_v = " << (b_i >= 0 ? (emit_ld_f32(args[b_i], "c") + " - mean * sc_v") : "-mean * sc_v") << ";\n"
             << "  const bool f4_ok = " << f4_peel_guard(x, &out, "base", "HW") << ";\n";
        const bool f4_stat = f4_static_ok({&x, &out});
        if (f4_stat) emit_peel_vars(x.name + " + base", "HW", "in");
        body << "  if (f4_ok) {\n";
        if (f4_stat) {
          const int64_t w_step = block_x * 4;
          auto aff4 = [&](const char *v) { return "make_float4(fmaf(" + std::string(v) + ".x,sc_v,sh_v), fmaf(" + v + ".y,sc_v,sh_v), fmaf(" + v + ".z,sc_v,sh_v), fmaf(" + v + ".w,sc_v,sh_v))"; };
          body << "    if (tid < in_pre) " << emit_st_f32(out, "base + tid", "fmaf(" + emit_ld_f32(x, "base + tid") + ", sc_v, sh_v)") << ";\n"
               << "    const int64_t w_ulim = in_n4 & ~int64_t(" << (w_step - 1) << ");\n"
               << "    const float *in_xal = static_cast<const float*>(__builtin_assume_aligned(" << x.name << " + base + in_pre, 16));\n"
               << "    float *in_oal = static_cast<float*>(__builtin_assume_aligned(" << out.name << " + base + in_pre, 16));\n"
               << "    for (int64_t b4 = 0; __builtin_amdgcn_readfirstlane(static_cast<int>(b4 < w_ulim)); b4 += " << w_step << ") {\n"
               << "      int64_t o0 = (b4 + tid) << 2, o1 = o0 + " << (block_x * 4) << ", o2 = o0 + " << (block_x * 8) << ", o3 = o0 + " << (block_x * 12) << ";\n"
               << "      float4 v0 = *reinterpret_cast<const float4*>(in_xal + o0), v1 = *reinterpret_cast<const float4*>(in_xal + o1);\n"
               << "      float4 v2 = *reinterpret_cast<const float4*>(in_xal + o2), v3 = *reinterpret_cast<const float4*>(in_xal + o3);\n"
               << "      *reinterpret_cast<float4*>(in_oal + o0) = " << aff4("v0") << "; *reinterpret_cast<float4*>(in_oal + o1) = " << aff4("v1") << ";\n"
               << "      *reinterpret_cast<float4*>(in_oal + o2) = " << aff4("v2") << "; *reinterpret_cast<float4*>(in_oal + o3) = " << aff4("v3") << ";\n    }\n"
               << "    for (int64_t tb = w_ulim; __builtin_amdgcn_readfirstlane(static_cast<int>(tb < in_n4)); tb += " << block_x << ") {\n"
               << "      if (tb + tid < in_n4) { int64_t o0 = (tb + tid) << 2; float4 v0 = *reinterpret_cast<const float4*>(in_xal + o0); *reinterpret_cast<float4*>(in_oal + o0) = " << aff4("v0") << "; }\n    }\n"
               << "    if (tid < HW - in_t0) " << emit_st_f32(out, "base + in_t0 + tid", "fmaf(" + emit_ld_f32(x, "base + in_t0 + tid") + ", sc_v, sh_v)") << ";\n";
        }
        body << "  } else {\n"
             << "    const int64_t d_lim = HW & ~int64_t(" << (block_x - 1) << ");\n"
             << "    for (int64_t hb = 0; __builtin_amdgcn_readfirstlane(static_cast<int>(hb < d_lim)); hb += " << block_x << ") " << emit_st_f32(out, "base + hb + tid", "fmaf(" + emit_ld_f32(x, "base + hb + tid") + ", sc_v, sh_v)") << ";\n"
             << "    if (d_lim + tid < HW) " << emit_st_f32(out, "base + d_lim + tid", "fmaf(" + emit_ld_f32(x, "base + d_lim + tid") + ", sc_v, sh_v)") << ";\n  }\n";
        return true;
      }
      emit_wave64_helpers(helpers, block_x, false, false, false, false, true);
      if (has_n) body << "  const int64_t " << (n_is_ng ? "N_G" : "N") << " = " << n_s << ";\n";
      body << "  const int64_t C = " << c_s << ", HW = " << hw_s << ", bid = static_cast<int64_t>(blockIdx.x), tid = static_cast<int64_t>(threadIdx.x);\n";
      auto ch_sc = [&](const char *cs) { return (w_i >= 0 ? (emit_ld_f32(args[w_i], cs) + " * inv") : "inv"); };
      auto ch_sh = [&](const char *cs) { return (b_i >= 0 ? (emit_ld_f32(args[b_i], cs) + " - mean * sc_v") : "-mean * sc_v"); };
      if (kind == "instance_norm") {
        if (eff_stage == 1) {
          const bool f4_stat = f4_static_ok({&x});
          body << "  if (__builtin_amdgcn_readfirstlane(static_cast<int>(" << (has_n ? "(bid >= N * C || C <= 0 || HW <= 0)" : "(C <= 0 || HW <= 0)") << "))) return;\n"
               << "  const int64_t base = bid * HW;\n"
               << "  const bool f4_ok = " << f4_peel_guard(x, nullptr, "base", "HW") << ";\n"
               << "  const float ref = " << emit_ld_f32(x, "base") << "; float s1 = 0.0f, s2 = 0.0f; int64_t cnt = 0;\n";
          if (f4_stat) emit_peel_vars(x.name + " + base", "HW", "in");
          body << "  if (f4_ok) {\n";
          if (f4_stat) {
            const int64_t step4 = block_x * 4;
            body << "    float s1a=0.0f, q0=0.0f, q1=0.0f, q2=0.0f, q3=0.0f;\n"
                 << "    if (tid < in_pre) { float d = " << emit_ld_f32(x, "base + tid") << " - ref; s1a += d; q0 = fmaf(d, d, q0); ++cnt; }\n"
                 << "    const int64_t u_lim = in_n4 & ~int64_t(" << (step4 - 1) << ");\n"
                 << "    const float *in_xal = static_cast<const float*>(__builtin_assume_aligned(" << x.name << " + base + in_pre, 16));\n"
                 << "    for (int64_t b4 = 0; __builtin_amdgcn_readfirstlane(static_cast<int>(b4 < u_lim)); b4 += " << step4 << ") {\n"
                 << "      int64_t o0 = (b4 + tid) << 2;\n"
                 << "      float4 va = *reinterpret_cast<const float4*>(in_xal + o0), vb = *reinterpret_cast<const float4*>(in_xal + o0 + " << (block_x * 4) << ");\n"
                 << "      float4 vc = *reinterpret_cast<const float4*>(in_xal + o0 + " << (block_x * 8) << "), vd = *reinterpret_cast<const float4*>(in_xal + o0 + " << (block_x * 12) << ");\n"
                 << "      float a0=va.x-ref, a1=va.y-ref, a2=va.z-ref, a3=va.w-ref, b0=vb.x-ref, b1=vb.y-ref, b2=vb.z-ref, b3=vb.w-ref;\n"
                 << "      float c0=vc.x-ref, c1=vc.y-ref, c2=vc.z-ref, c3=vc.w-ref, d0=vd.x-ref, d1=vd.y-ref, d2=vd.z-ref, d3=vd.w-ref;\n"
                 << "      s1a += (a0+a1+a2+a3) + (b0+b1+b2+b3) + (c0+c1+c2+c3) + (d0+d1+d2+d3);\n"
                 << "      q0 = fmaf(a0,a0,fmaf(b0,b0,fmaf(c0,c0,fmaf(d0,d0,q0))));\n"
                 << "      q1 = fmaf(a1,a1,fmaf(b1,b1,fmaf(c1,c1,fmaf(d1,d1,q1))));\n"
                 << "      q2 = fmaf(a2,a2,fmaf(b2,b2,fmaf(c2,c2,fmaf(d2,d2,q2))));\n"
                 << "      q3 = fmaf(a3,a3,fmaf(b3,b3,fmaf(c3,c3,fmaf(d3,d3,q3)))); cnt += 16;\n    }\n"
                 << "    for (int64_t tb = u_lim; __builtin_amdgcn_readfirstlane(static_cast<int>(tb < in_n4)); tb += " << block_x << ") {\n"
                 << "      if (tb + tid < in_n4) { float4 va = *reinterpret_cast<const float4*>(in_xal + ((tb + tid) << 2)); float a0=va.x-ref, a1=va.y-ref, a2=va.z-ref, a3=va.w-ref;\n"
                 << "        s1a += a0+a1+a2+a3; q0 = fmaf(a0,a0,q0); q1 = fmaf(a1,a1,q1); q2 = fmaf(a2,a2,q2); q3 = fmaf(a3,a3,q3); cnt += 4; }\n    }\n"
                 << "    if (tid < HW - in_t0) { float d = " << emit_ld_f32(x, "base + in_t0 + tid") << " - ref; s1a += d; q0 = fmaf(d, d, q0); ++cnt; }\n"
                 << "    s1 = s1a; s2 = (q0 + q1) + (q2 + q3);\n";
          }
          body << "  } else { for (int64_t hw = tid; hw < HW; hw += " << block_x << ") { float d = " << emit_ld_f32(x, "base + hw") << " - ref; s1 += d; s2 = fmaf(d, d, s2); ++cnt; } }\n"
               << "  const float fc = static_cast<float>(cnt), lm = s1 / fmaxf(fc, 1.0f);\n"
               << "  RnWelford w = rn_blk_welford(RnWelford{ref + lm, fmaxf(0.0f, s2 - s1 * lm), fc});\n"
               << "  if (tid == 0) { const float inv = rsqrtf(fmaxf(0.0f, w.m2 / static_cast<float>(HW)) + " << eps_s << "); "
               << emit_st_f32(out, "bid * 2", "w.mean") << "; " << emit_st_f32(out, "bid * 2 + 1", "inv") << "; }\n";
          return true;
        }
        const bool f4_stat = f4_static_ok({&x, &out}); if (f4_stat && !stream_only) emit_welford_reg_helper();
        body << "  if (__builtin_amdgcn_readfirstlane(static_cast<int>(" << (has_n ? "(bid >= N * C || C <= 0 || HW <= 0)" : "(C <= 0 || HW <= 0)") << "))) return;\n"
             << "  const int64_t c = static_cast<int64_t>(static_cast<uint32_t>(bid) % static_cast<uint32_t>(C)), base = bid * HW;\n"
             << "  const bool f4_ok = " << f4_guard({&x, &out}, "(HW & 3) == 0") << ";\n";
        if (f4_stat && !stream_only) {
          std::string ws_e = (w_i >= 0) ? emit_ld_f32(args[w_i], "c") : "1.0f", bs_e = (b_i >= 0) ? emit_ld_f32(args[b_i], "c") : "0.0f";
          body << "  if (__builtin_amdgcn_readfirstlane(static_cast<int>(f4_ok && (HW >> 2) <= " << (block_x * mk4) << "))) {\n"
               << "    const int64_t HW4 = HW >> 2; const float *xp = " << x.name << " + base; float *op = " << out.name << " + base;\n    float ws = " << ws_e << ", bs = " << bs_e << ";\n";
          emit_k4_dispatch("    ", "HW4", "rn_welford_reg_f4<", std::string(", false, ") + (w_i >= 0 ? "true" : "false") + ", " + (b_i >= 0 ? "true" : "false") + ">(xp, op, nullptr, nullptr, ws, bs, HW, HW4, tid, " + eps_s + ")");
          body << "    return;\n  }\n";
        }
        emit_mom_welford("base", "HW >> 2", "for (int64_t hw = tid; hw < HW; hw += " + std::to_string(block_x) + ") { float d = " + emit_ld_f32(x, "base + hw") + " - ref; s1 += d; s2 = fmaf(d, d, s2); ++cnt; }");
        body << "  const float mean = w.mean, inv = rsqrtf(fmaxf(0.0f, w.m2 / static_cast<float>(HW)) + " << eps_s << "), sc_v = " << ch_sc("c") << ", sh_v = " << ch_sh("c") << ";\n  if (f4_ok) {\n";
        emit_aff_f4("    ", "base", "HW", "sc_v", "sh_v", nullptr, is_cdna3);
        body << "  } else { for (int64_t hw = tid; hw < HW; hw += " << block_x << ") " << emit_st_f32(out, "base + hw", "fmaf(" + emit_ld_f32(x, "base + hw") + ", sc_v, sh_v)") << "; }\n";
      } else {
        std::string tot_g = n_is_ng ? "N_G" : "N * G";
        if (has_n) {
          helpers << "template <int K>\nstatic __device__ __forceinline__ void rn_gn_hw1_reg(const " << ptr_ctype(x.dtype) << "* __restrict__ xp, " << ptr_ctype(out.dtype) << "* __restrict__ op, "
                  << (w_i >= 0 ? ("const " + ptr_ctype(args[w_i].dtype) + "* __restrict__ wp, ") : "") << (b_i >= 0 ? ("const " + ptr_ctype(args[b_i].dtype) + "* __restrict__ bp, ") : "")
                  << "int64_t base, int64_t c0, int64_t cpg, int64_t lane, float eps) {\n  float r[K], sum = 0.0f;\n  #pragma unroll\n"
                  << "  for (int i = 0; i < K; ++i) { int64_t k = lane + static_cast<int64_t>(i) * 64; if (k < cpg) { float v = " << emit_ld_base(x, "xp", "base + k") << "; r[i] = v; sum += v; } }\n"
                  << "  for (int o = 32; o >= 1; o >>= 1) sum += __shfl_xor(sum, o, 64); const float mean = sum / static_cast<float>(cpg); float m2 = 0.0f;\n  #pragma unroll\n"
                  << "  for (int i = 0; i < K; ++i) { int64_t k = lane + static_cast<int64_t>(i) * 64; if (k < cpg) { float d = r[i] - mean; m2 = fmaf(d, d, m2); } }\n"
                  << "  for (int o = 32; o >= 1; o >>= 1) m2 += __shfl_xor(m2, o, 64); const float inv = rsqrtf(fmaxf(0.0f, m2 / static_cast<float>(cpg)) + eps);\n  #pragma unroll\n"
                  << "  for (int i = 0; i < K; ++i) { int64_t k = lane + static_cast<int64_t>(i) * 64; if (k < cpg) {\n"
                  << "    int64_t ch = c0 + k; float sc_v = " << (w_i >= 0 ? (emit_ld_base(args[w_i], "wp", "ch") + " * inv") : "inv") << ", sh_v = " << (b_i >= 0 ? (emit_ld_base(args[b_i], "bp", "ch") + " - mean * sc_v") : "-mean * sc_v")
                  << ", ov = fmaf(r[i], sc_v, sh_v);\n    "
                  << (out.dtype == ScalarDType::BF16 ? "op[base + k] = f32_to_bf16(ov);" : (out.dtype == ScalarDType::F16 ? "op[base + k] = static_cast<_Float16>(ov);" : "op[base + k] = static_cast<" + ptr_ctype(out.dtype) + ">(ov);"))
                  << " } }\n}\n";
        }
        body << "  const int64_t G = " << ng << ";\n  if (__builtin_amdgcn_readfirstlane(static_cast<int>(" << (has_n ? ("(" + tot_g + " <= 0 || C <= 0 || HW <= 0)") : "(C <= 0 || HW <= 0)") << "))) return;\n"
             << "  const uint32_t g_u = static_cast<uint32_t>(G), c_u = static_cast<uint32_t>(C);\n  const int64_t cpg_raw = static_cast<int64_t>(c_u / g_u), cpg = (cpg_raw > 1 ? cpg_raw : int64_t(1));\n";
        if (has_n) {
          const int64_t wpb = std::max<int64_t>(1, block_x / 64); std::string wb_args = (w_i >= 0 ? (", " + args[w_i].name) : "") + (b_i >= 0 ? (", " + args[b_i].name) : "");
          body << "  if (__builtin_amdgcn_readfirstlane(static_cast<int>(HW == 1))) {\n"
               << "    const int64_t n_groups_total = " << tot_g << ", lane = tid & 63, g0 = static_cast<int64_t>(blockIdx.x) * " << wpb << " + __builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.x >> 6));\n"
               << "    const bool cpg64 = __builtin_amdgcn_readfirstlane(static_cast<int>(cpg <= 64));\n"
               << "    for (int64_t gid = g0; __builtin_amdgcn_readfirstlane(static_cast<int>(gid < n_groups_total)); gid += static_cast<int64_t>(gridDim.x) * " << wpb << ") {\n"
               << "      const uint32_t gu = static_cast<uint32_t>(gid); const int64_t n = static_cast<int64_t>(gu / g_u), g = static_cast<int64_t>(gu % g_u), c0 = g * cpg, base = n * C + c0;\n"
               << "      if (cpg64) { const float v = (lane < cpg) ? " << emit_ld_f32(x, "base + lane") << " : 0.0f; float sum = v; for (int o = 32; o >= 1; o >>= 1) sum += __shfl_xor(sum, o, 64);\n"
               << "        const float mean = sum / static_cast<float>(cpg); float m2 = (lane < cpg) ? ((v - mean) * (v - mean)) : 0.0f; for (int o = 32; o >= 1; o >>= 1) m2 += __shfl_xor(m2, o, 64);\n"
               << "        const float inv = rsqrtf(fmaxf(0.0f, m2 / static_cast<float>(cpg)) + " << eps_s << ");\n"
               << "        if (lane < cpg) { int64_t ch = c0 + lane; float sc_v = " << ch_sc("ch") << ", sh_v = " << ch_sh("ch") << "; " << emit_st_f32(out, "base + lane", "fmaf(v, sc_v, sh_v)") << "; }\n"
               << "      } else if (cpg <= 512) { if (cpg <= 128) rn_gn_hw1_reg<2>(" << x.name << ", " << out.name << wb_args << ", base, c0, cpg, lane, " << eps_s << ");\n"
               << "        else if (cpg <= 256) rn_gn_hw1_reg<4>(" << x.name << ", " << out.name << wb_args << ", base, c0, cpg, lane, " << eps_s << ");\n"
               << "        else rn_gn_hw1_reg<8>(" << x.name << ", " << out.name << wb_args << ", base, c0, cpg, lane, " << eps_s << ");\n"
               << "      } else { const float ref = " << emit_ld_f32(x, "base") << "; float s1 = 0.0f, s2 = 0.0f;\n"
               << "        for (int64_t k = lane; k < cpg; k += 64) { float d = " << emit_ld_f32(x, "base + k") << " - ref; s1 += d; s2 = fmaf(d, d, s2); }\n"
               << "        for (int o = 32; o >= 1; o >>= 1) { s1 += __shfl_xor(s1, o, 64); s2 += __shfl_xor(s2, o, 64); }\n"
               << "        const float lm = s1 / static_cast<float>(cpg), mean = ref + lm, inv = rsqrtf(fmaxf(0.0f, fmaxf(0.0f, s2 - s1 * lm) / static_cast<float>(cpg)) + " << eps_s << ");\n"
               << "        for (int64_t k = lane; k < cpg; k += 64) { int64_t ch = c0 + k; float sc_v = " << ch_sc("ch") << ", sh_v = " << ch_sh("ch") << "; " << emit_st_f32(out, "base + k", "fmaf(" + emit_ld_f32(x, "base + k") + ", sc_v, sh_v)") << "; } }\n"
               << "    }\n    return;\n  }\n  if (__builtin_amdgcn_readfirstlane(static_cast<int>(bid >= " << tot_g << "))) return;\n";
        }
        body << "  const uint32_t bu = static_cast<uint32_t>(bid); const int64_t n = static_cast<int64_t>(bu / g_u), g = static_cast<int64_t>(bu % g_u), tot = cpg * HW, c0 = g * cpg, g_base = (n * C + c0) * HW;\n"
             << "  const bool f4_ok = " << f4_guard({&x, &out}, "(HW & 3) == 0") << ";\n";
        emit_mom_welford("g_base", "tot >> 2", "for (int64_t ch = c0; ch < c0 + cpg; ++ch) for (int64_t hw = tid; hw < HW; hw += " + std::to_string(block_x) + ") { float d = " + emit_ld_f32(x, "(n * C + ch) * HW + hw") + " - ref; s1 += d; s2 = fmaf(d, d, s2); ++cnt; }");
        body << "  const float mean = w.mean, inv = rsqrtf(fmaxf(0.0f, w.m2 / static_cast<float>(tot)) + " << eps_s << ");\n"
             << "  if (f4_ok) { for (int64_t ch = c0; ch < c0 + cpg; ++ch) { const int64_t c_base = (n * C + ch) * HW; const float sc_v = " << ch_sc("ch") << ", sh_v = " << ch_sh("ch") << ";\n";
        emit_aff_f4("    ", "c_base", "HW", "sc_v", "sh_v", nullptr, is_cdna3);
        body << "  } } else { for (int64_t ch = c0; ch < c0 + cpg; ++ch) { const int64_t c_base = (n * C + ch) * HW; const float sc_v = " << ch_sc("ch") << ", sh_v = " << ch_sh("ch") << ";\n"
             << "    for (int64_t hw = tid; hw < HW; hw += " << block_x << ") " << emit_st_f32(out, "c_base + hw", "fmaf(" + emit_ld_f32(x, "c_base + hw") + ", sc_v, sh_v)") << "; } }\n";
      }
      return true;
    }
    return false;
  }

  bool emit_pool(thl::PoolOp op) {
    SmallVector<int, 4> ptrs; SmallVector<std::string, 10> sc;
    split_inputs(op.getInputs(), ptrs, sc);
    int64_t ndim = std::max<int64_t>(1, std::min<int64_t>(3, op.getNdim()));
    bool merged_nc = (sc.size() == static_cast<size_t>(1 + 2 * ndim));
    bool split_nc = (sc.size() >= static_cast<size_t>(2 + 2 * ndim));
    if (ptrs.size() < 2 || (!merged_nc && !split_nc)) return false;
    const ArgInfo &x = args[ptrs[0]];
    int out_i = pick_out_ptr(ptrs, 1); const ArgInfo &out = args[out_i];
    bool is_max = (op.getKind() == "max"), inc_pad = op.getCountIncludePad();
    auto get_k = [&](ArrayRef<int64_t> v, int i, int64_t def) { return i < static_cast<int>(v.size()) ? v[i] : def; };
    auto ks = op.getKernelSize(), st = op.getStride(), pd = op.getPadding(), dl = op.getDilation();
    size_t off = split_nc ? 2 : 1;
    body << "  const int64_t NC = " << (split_nc ? ("(" + sc[0] + " * " + sc[1] + ")") : sc[0]) << ";\n";
    if (ndim == 1) body << "  const int64_t Di=1, Hi=1, Wi=" << sc[off] << ", Do=1, Ho=1, Wo=" << sc[off + 1] << ";\n";
    else if (ndim == 2) body << "  const int64_t Di=1, Hi=" << sc[off] << ", Wi=" << sc[off + 1] << ", Do=1, Ho=" << sc[off + 2] << ", Wo=" << sc[off + 3] << ";\n";
    else body << "  const int64_t Di=" << sc[off] << ", Hi=" << sc[off + 1] << ", Wi=" << sc[off + 2] << ", Do=" << sc[off + 3] << ", Ho=" << sc[off + 4] << ", Wo=" << sc[off + 5] << ";\n";
    body << "  if (__builtin_amdgcn_readfirstlane(static_cast<int>(NC <= 0 || Di <= 0 || Hi <= 0 || Wi <= 0 || Do <= 0 || Ho <= 0 || Wo <= 0))) return;\n";

    int64_t kd = ndim == 3 ? get_k(ks, 0, 1) : 1, kh = ndim >= 2 ? get_k(ks, ndim == 3 ? 1 : 0, 1) : 1, kw = get_k(ks, ndim - 1, 1);
    int64_t sd = ndim == 3 ? get_k(st, 0, 1) : 1, sh = ndim >= 2 ? get_k(st, ndim == 3 ? 1 : 0, 1) : 1, sw = get_k(st, ndim - 1, 1);
    int64_t p_d = ndim == 3 ? get_k(pd, 0, 0) : 0, p_h = ndim >= 2 ? get_k(pd, ndim == 3 ? 1 : 0, 0) : 0, p_w = get_k(pd, ndim - 1, 0);
    int64_t dd = ndim == 3 ? get_k(dl, 0, 1) : 1, dh = ndim >= 2 ? get_k(dl, ndim == 3 ? 1 : 0, 1) : 1, dw = get_k(dl, ndim - 1, 1);

    auto emit_bnds = [&](const char *ind, const char *p, const std::string &o_e, const char *S, int64_t k, int64_t s, int64_t pv, int64_t d) {
      body << ind << "const int64_t " << p << "b = (" << o_e << ") * " << s << " - " << pv << ", "
           << p << "lo = (" << p << "b < 0) ? " << (d == 1 ? ("(-" + std::string(p) + "b)") : ("((-" + std::string(p) + "b + " + std::to_string(d - 1) + ") / " + std::to_string(d) + ")")) << " : 0;\n";
      if (d == 1)
        body << ind << "const int64_t " << p << "r = " << S << " - " << p << "b, " << p << "hi = (" << p << "r < " << k << ") ? " << p << "r : " << k << ";\n";
      else
        body << ind << "const int64_t " << p << "r = " << S << " - 1 - " << p << "b, " << p << "lm = (" << p << "r >= 0) ? (" << p << "r / " << d << " + 1) : 0, "
             << p << "hi = (" << p << "lm < " << k << ") ? " << p << "lm : " << k << ";\n";
      if (!is_max && inc_pad)
        body << ind << "const int64_t " << p << "pe = ((" << p << "b + " << k << ") < (" << S << " + " << pv << ")) ? (" << p << "b + " << k << ") : (" << S << " + " << pv << "), "
             << p << "pd = (" << p << "pe > " << p << "b) ? (" << p << "pe - " << p << "b) : 0;\n";
    };
    auto emit_scalar_cell = [&](const char *ind, const std::string &oh_e, const std::string &ow_e, const std::string &out_i_e, bool need_d) {
      if (ndim == 3 && need_d) emit_bnds(ind, "d", "static_cast<int64_t>(od)", "Di", kd, sd, p_d, dd);
      if (ndim >= 2) emit_bnds(ind, "h", oh_e, "Hi", kh, sh, p_h, dh);
      emit_bnds(ind, "w", ow_e, "Wi", kw, sw, p_w, dw);
      body << ind << (is_max ? "float acc = -INFINITY;\n" : "float acc = 0.0f;\n");
      const bool unroll_cell = (kd * kh * kw <= 64);
      if (unroll_cell) {
        if (ndim == 3) {
          body << ind << "for (int k_d = 0; k_d < " << kd << "; ++k_d) { const int64_t di = db + k_d * " << dd << ", cdi = (di < 0) ? 0 : ((di >= Di) ? (Di - 1) : di); const bool vd = (di >= 0 && di < Di);\n"
               << ind << "  for (int k_h = 0; k_h < " << kh << "; ++k_h) { const int64_t hi = hb + k_h * " << dh << ", chi = (hi < 0) ? 0 : ((hi >= Hi) ? (Hi - 1) : hi); const bool vdh = vd && (hi >= 0 && hi < Hi);\n"
               << ind << "    const " << ptr_ctype(x.dtype) << "* __restrict__ xp = " << x.name << " + in_base + (cdi * Hi + chi) * Wi;\n"
               << ind << "    #pragma unroll\n" << ind << "    for (int k_w = 0; k_w < " << kw << "; ++k_w) { const int64_t wi = wb + k_w * " << dw << ", cwi = (wi < 0) ? 0 : ((wi >= Wi) ? (Wi - 1) : wi); const bool v = vdh && (wi >= 0 && wi < Wi);\n"
               << ind << "      float xv = " << emit_ld_base(x, "xp", "cwi") << "; " << (is_max ? "acc = v ? fmaxf(acc, xv) : acc;" : "acc += v ? xv : 0.0f;") << " } } }\n";
        } else if (ndim == 2) {
          body << ind << "for (int k_h = 0; k_h < " << kh << "; ++k_h) { const int64_t hi = hb + k_h * " << dh << ", chi = (hi < 0) ? 0 : ((hi >= Hi) ? (Hi - 1) : hi); const bool vh = (hi >= 0 && hi < Hi);\n"
               << ind << "  const " << ptr_ctype(x.dtype) << "* __restrict__ xp = " << x.name << " + in_base + chi * Wi;\n"
               << ind << "  #pragma unroll\n" << ind << "  for (int k_w = 0; k_w < " << kw << "; ++k_w) { const int64_t wi = wb + k_w * " << dw << ", cwi = (wi < 0) ? 0 : ((wi >= Wi) ? (Wi - 1) : wi); const bool v = vh && (wi >= 0 && wi < Wi);\n"
               << ind << "    float xv = " << emit_ld_base(x, "xp", "cwi") << "; " << (is_max ? "acc = v ? fmaxf(acc, xv) : acc;" : "acc += v ? xv : 0.0f;") << " } }\n";
        } else {
          body << ind << "const " << ptr_ctype(x.dtype) << "* __restrict__ xp = " << x.name << " + in_base;\n"
               << ind << "#pragma unroll\n" << ind << "for (int k_w = 0; k_w < " << kw << "; ++k_w) { const int64_t wi = wb + k_w * " << dw << ", cwi = (wi < 0) ? 0 : ((wi >= Wi) ? (Wi - 1) : wi); const bool v = (wi >= 0 && wi < Wi);\n"
               << ind << "  float xv = " << emit_ld_base(x, "xp", "cwi") << "; " << (is_max ? "acc = v ? fmaxf(acc, xv) : acc;" : "acc += v ? xv : 0.0f;") << " }\n";
        }
      } else if (ndim == 3) {
        body << ind << "for (int64_t k_d = dlo; k_d < dhi; ++k_d) { int64_t d_o = (db + k_d * " << dd << ") * Hi;\n"
             << ind << "  for (int64_t k_h = hlo; k_h < hhi; ++k_h) { const " << ptr_ctype(x.dtype) << "* __restrict__ xp = " << x.name << " + in_base + (d_o + hb + k_h * " << dh << ") * Wi;\n"
             << ind << "    #pragma unroll 4\n" << ind << "    for (int64_t k_w = wlo; k_w < whi; ++k_w) { float xv = " << emit_ld_base(x, "xp", "wb + k_w * " + std::to_string(dw)) << "; " << (is_max ? "acc = fmaxf(acc, xv);" : "acc += xv;") << " } } }\n";
      } else if (ndim == 2) {
        body << ind << "for (int64_t k_h = hlo; k_h < hhi; ++k_h) { const " << ptr_ctype(x.dtype) << "* __restrict__ xp = " << x.name << " + in_base + (hb + k_h * " << dh << ") * Wi;\n"
             << ind << "  #pragma unroll 4\n" << ind << "  for (int64_t k_w = wlo; k_w < whi; ++k_w) { float xv = " << emit_ld_base(x, "xp", "wb + k_w * " + std::to_string(dw)) << "; " << (is_max ? "acc = fmaxf(acc, xv);" : "acc += xv;") << " } }\n";
      } else {
        body << ind << "const " << ptr_ctype(x.dtype) << "* __restrict__ xp = " << x.name << " + in_base;\n"
             << ind << "#pragma unroll 4\n" << ind << "for (int64_t k_w = wlo; k_w < whi; ++k_w) { float xv = " << emit_ld_base(x, "xp", "wb + k_w * " + std::to_string(dw)) << "; " << (is_max ? "acc = fmaxf(acc, xv);" : "acc += xv;") << " }\n";
      }
      std::string raw_expr = (ndim == 3) ? "dpd * hpd * wpd" : ((ndim == 2) ? "hpd * wpd" : "wpd");
      std::string cnt_expr = (ndim == 3 ? "(dhi > dlo ? dhi - dlo : 0) * " : "") + std::string(ndim >= 2 ? "(hhi > hlo ? hhi - hlo : 0) * " : "") + "(whi > wlo ? whi - wlo : 0)";
      if (is_max) body << ind << emit_st_f32(out, out_i_e, "acc") << ";\n";
      else if (inc_pad) body << ind << "int64_t raw_d = " << raw_expr << "; " << emit_st_f32(out, out_i_e, "acc / static_cast<float>(raw_d > 1 ? raw_d : int64_t(1))") << ";\n";
      else body << ind << "int64_t cnt = " << cnt_expr << "; " << emit_st_f32(out, out_i_e, "cnt > 0 ? (acc / static_cast<float>(cnt)) : 0.0f") << ";\n";
    };

    if (ndim == 2 && !is_max && dh == 1 && dw == 1 && sh == kh && sw == kw && p_h == 0 && p_w == 0 &&
        kw >= 5 && kw <= 16 && x.dtype == ScalarDType::F32 && out.dtype == ScalarDType::F32) {
      const float inv_kk = 1.0f / static_cast<float>(kh * kw);
      body << "  const int64_t tid = static_cast<int64_t>(threadIdx.x), num_wt = (Wo + 63) >> 6, tot_tiles = NC * Ho * num_wt;\n"
           << "  const bool use_nt = " << (is_cdna3 ? "__builtin_amdgcn_readfirstlane(static_cast<int>(NC * Hi * Wi >= (32LL << 20)))" : "false") << ";\n"
           << "  __shared__ alignas(16) float sm[" << (64 * kw) << "];\n"
           << "  const uint32_t wt_u = static_cast<uint32_t>(num_wt), ho_u = static_cast<uint32_t>(Ho);\n"
           << "  for (int64_t t = static_cast<int64_t>(blockIdx.x); __builtin_amdgcn_readfirstlane(static_cast<int>(t < tot_tiles)); t += static_cast<int64_t>(gridDim.x)) {\n"
           << "    const uint32_t tu = static_cast<uint32_t>(t), tile_w = tu % wt_u, tmp = tu / wt_u, oh = tmp % ho_u, nc = tmp / ho_u;\n"
           << "    const int64_t ow0 = static_cast<int64_t>(tile_w) << 6, n_win = (Wo - ow0 < 64) ? (Wo - ow0) : 64;\n"
           << "    const int64_t w_cnt = n_win * " << kw << ", w_beg = ow0 * " << kw << ";\n"
           << "    const bool full_row_ok = __builtin_amdgcn_readfirstlane(static_cast<int>(((Wi & 3) == 0) && ((w_cnt & 3) == 0) && ((reinterpret_cast<uintptr_t>(" << x.name << " + w_beg) & 15) == 0)));\n"
           << "    float acc = 0.0f;\n"
           << "    for (int r = 0; r < " << kh << "; ++r) {\n"
           << "      const float* __restrict__ rp = " << x.name << " + ((static_cast<int64_t>(nc) * Hi + static_cast<int64_t>(oh) * " << kh << " + r) * Wi + w_beg);\n"
           << "      if (full_row_ok) {\n"
           << "        const int64_t w4 = w_cnt >> 2;\n"
           << "        if (use_nt) {\n"
           << "          for (int64_t i4 = tid; i4 < w4; i4 += " << block_x << ") *reinterpret_cast<rn_f32x4*>(&sm[i4 << 2]) = __builtin_nontemporal_load(reinterpret_cast<const rn_f32x4*>(rp + (i4 << 2)));\n"
           << "        } else {\n"
           << "          for (int64_t i4 = tid; i4 < w4; i4 += " << block_x << ") *reinterpret_cast<rn_f32x4*>(&sm[i4 << 2]) = *reinterpret_cast<const rn_f32x4*>(rp + (i4 << 2));\n"
           << "        }\n"
           << "      } else {\n"
           << "        for (int64_t i = tid; i < w_cnt; i += " << block_x << ") sm[i] = rp[i];\n"
           << "      }\n"
           << "      __syncthreads();\n"
           << "      if (tid < n_win) {\n"
           << "        const float *wp = sm + tid * " << kw << ";\n"
           << "        #pragma unroll\n"
           << "        for (int c = 0; c < " << kw << "; ++c) acc += wp[c];\n"
           << "      }\n"
           << "      __syncthreads();\n"
           << "    }\n"
           << "    if (tid < n_win) " << out.name << "[((static_cast<int64_t>(nc) * Ho + static_cast<int64_t>(oh)) * Wo) + ow0 + tid] = acc * " << hip_float_lit(inv_kk) << ";\n"
           << "  }\n";
      return true;
    }

    if (ndim == 2 && dh == 1 && dw == 1 && kw >= 4 && kw <= 32 && sw >= 4) {
      const int64_t grp = (kw <= 8) ? 8 : ((kw <= 16) ? 16 : 32);
      body << "  const int64_t tid = static_cast<int64_t>(threadIdx.x), gid = static_cast<int64_t>(blockIdx.x) * " << block_x << " + tid;\n"
           << "  const int64_t total = NC * Ho * Wo, out_idx = gid / " << grp << ", rx = gid & " << (grp - 1) << ";\n"
           << "  if (__builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<int64_t>(blockIdx.x) * " << (block_x / grp) << " >= total))) return;\n"
           << "  const uint32_t wo_u = static_cast<uint32_t>(Wo), ho_u = static_cast<uint32_t>(Ho);\n"
           << "  if (out_idx < total) {\n"
           << "    const uint32_t iu = static_cast<uint32_t>(out_idx), ow = iu % wo_u, t0 = iu / wo_u, oh = t0 % ho_u, nc = t0 / ho_u;\n"
           << "    const int64_t in_base = static_cast<int64_t>(nc) * Hi * Wi;\n";
      emit_bnds("    ", "h", "static_cast<int64_t>(oh)", "Hi", kh, sh, p_h, 1);
      emit_bnds("    ", "w", "static_cast<int64_t>(ow)", "Wi", kw, sw, p_w, 1);
      body << "    float acc = " << (is_max ? "-INFINITY" : "0.0f") << ";\n"
           << "    if (rx >= wlo && rx < whi) {\n"
           << "      const " << ptr_ctype(x.dtype) << "* __restrict__ xp = " << x.name << " + in_base + wb + rx;\n"
           << "      #pragma unroll 4\n"
           << "      for (int64_t k_h = hlo; k_h < hhi; ++k_h) { float xv = " << emit_ld_base(x, "xp", "(hb + k_h) * Wi") << "; "
           << (is_max ? "acc = fmaxf(acc, xv);" : "acc += xv;") << " }\n    }\n"
           << "    for (int off = " << (grp >> 1) << "; off >= 1; off >>= 1) { float ov = __shfl_xor(acc, off, 64); "
           << (is_max ? "acc = fmaxf(acc, ov);" : "acc += ov;") << " }\n"
           << "    if (rx == 0) {\n";
      if (is_max) body << "      " << emit_st_f32(out, "out_idx", "acc") << ";\n";
      else if (inc_pad) body << "      int64_t raw_d = hpd * wpd; " << emit_st_f32(out, "out_idx", "acc / static_cast<float>(raw_d > 1 ? raw_d : int64_t(1))") << ";\n";
      else body << "      int64_t cnt = (hhi > hlo ? hhi - hlo : 0) * (whi > wlo ? whi - wlo : 0); " << emit_st_f32(out, "out_idx", "cnt > 0 ? (acc / static_cast<float>(cnt)) : 0.0f") << ";\n";
      body << "    }\n  }\n  return;\n";
      return true;
    }

    if (ndim == 1 && sw == 1 && kw >= 2 && (kw - 1) * dw <= 64) {
      const int64_t lds_span = 1024 + (kw - 1) * dw;
      const int64_t n_load = (lds_span + block_x - 1) / block_x;
      const bool out_f32 = f4_static_ok({&out});
      const int64_t w_tail_off = (kw - 1) * dw - p_w;
      body << "  const int64_t nwb = (Wo + 1023) >> 10, tid = static_cast<int64_t>(threadIdx.x), bid = static_cast<int64_t>(blockIdx.x);\n"
           << "  if (__builtin_amdgcn_readfirstlane(static_cast<int>(bid >= NC * nwb))) return;\n"
           << "  const uint32_t nwb_u = static_cast<uint32_t>(nwb);\n"
           << "  const int64_t nc = static_cast<int64_t>(static_cast<uint32_t>(bid) / nwb_u), ow_blk = static_cast<int64_t>(static_cast<uint32_t>(bid) % nwb_u) << 10;\n"
           << "  const int64_t in_base = nc * Wi, out_base = nc * Wo, in_org = ow_blk - " << p_w << ";\n"
           << "  __shared__ float sm[" << lds_span << "];\n"
           << "  const float pad_v = " << (is_max ? "-INFINITY" : "0.0f") << ";\n";
      for (int64_t it = 0; it < n_load; ++it) {
        std::string idx_e = (it == 0) ? "tid" : ("tid + " + std::to_string(it * block_x));
        std::string g = ((it + 1) * block_x > lds_span) ? ("if (" + idx_e + " < " + std::to_string(lds_span) + ") ") : "";
        body << "  " << g << "{ int64_t s = " << idx_e << ", wi = in_org + s; sm[s] = (wi >= 0 && wi < Wi) ? " << emit_ld_f32(x, "in_base + wi") << " : pad_v; }\n";
      }
      body << "  __syncthreads();\n  const int64_t ow0 = ow_blk + (tid << 2);\n  if (ow0 + 4 <= Wo) {\n"
           << "    float a0 = pad_v, a1 = pad_v, a2 = pad_v, a3 = pad_v;\n    const float *sp = sm + (tid << 2);\n    #pragma unroll\n"
           << "    for (int k_w = 0; k_w < " << kw << "; ++k_w) { const float *rp = sp + k_w * " << dw << "; "
           << (is_max ? "a0=fmaxf(a0,rp[0]); a1=fmaxf(a1,rp[1]); a2=fmaxf(a2,rp[2]); a3=fmaxf(a3,rp[3]);" : "a0+=rp[0]; a1+=rp[1]; a2+=rp[2]; a3+=rp[3];") << " }\n";
      if (!is_max) {
        std::string inv_k = hip_float_lit(1.0 / static_cast<double>(kw));
        body << "    if (ow0 >= " << p_w << " && ow0 + (" << (3 + w_tail_off) << ") < Wi) { const float ik = " << inv_k << "; a0*=ik; a1*=ik; a2*=ik; a3*=ik; }\n"
             << "    else {\n";
        for (int j = 0; j < 4; ++j) {
          body << "      {\n";
          emit_bnds("        ", "w", "ow0 + " + std::to_string(j), "Wi", kw, 1, p_w, dw);
          if (inc_pad) body << "        int64_t d = (wpd > 1 ? wpd : int64_t(1)); a" << j << " /= static_cast<float>(d);\n";
          else body << "        int64_t d = (whi > wlo ? whi - wlo : 0); a" << j << " = (d > 0) ? (a" << j << " / static_cast<float>(d)) : 0.0f;\n";
          body << "      }\n";
        }
        body << "    }\n";
      }
      if (out_f32)
        body << "    *reinterpret_cast<rn_ufloat4*>(" << out.name << " + out_base + ow0) = rn_ufloat4{a0, a1, a2, a3};\n";
      else
        body << "    " << emit_st_f32(out, "out_base + ow0", "a0") << "; " << emit_st_f32(out, "out_base + ow0 + 1", "a1") << "; "
             << emit_st_f32(out, "out_base + ow0 + 2", "a2") << "; " << emit_st_f32(out, "out_base + ow0 + 3", "a3") << ";\n";
      body << "  } else {\n    for (int64_t j = 0; j < 4 && ow0 + j < Wo; ++j) {\n      float a = pad_v;\n      const float *sp = sm + (tid << 2) + j;\n      #pragma unroll\n"
           << "      for (int k_w = 0; k_w < " << kw << "; ++k_w) a = " << (is_max ? ("fmaxf(a, sp[k_w * " + std::to_string(dw) + "])") : ("a + sp[k_w * " + std::to_string(dw) + "]")) << ";\n";
      if (!is_max) {
        emit_bnds("      ", "w", "ow0 + j", "Wi", kw, 1, p_w, dw);
        if (inc_pad) body << "      int64_t d = (wpd > 1 ? wpd : int64_t(1)); a /= static_cast<float>(d);\n";
        else body << "      int64_t d = (whi > wlo ? whi - wlo : 0); a = (d > 0) ? (a / static_cast<float>(d)) : 0.0f;\n";
      }
      body << "      " << emit_st_f32(out, "out_base + ow0 + j", "a") << ";\n    }\n  }\n  return;\n";
      return true;
    }

    if (ndim == 2 && sh == 1 && sw == 1 && dh == 1 && dw == 1 && kh <= 8 && kw <= 8 && (kh * kw >= 2)) {
      const int64_t tw = 63 + kw, th = 15 + kh, tw_ld = (tw | 1), sm_tot = th * tw, lds_tot = th * tw_ld;
      const int64_t n_load = (sm_tot + block_x - 1) / block_x;
      body << "  constexpr int TW = " << tw << ", TW_LD = " << tw_ld << ";\n"
           << "  const int64_t tid = static_cast<int64_t>(threadIdx.x), lx = tid & 63, ly = tid >> 6;\n"
           << "  int64_t wo_blk, ho_blk, nc;\n"
           << "  if (__builtin_amdgcn_readfirstlane(static_cast<int>(gridDim.y > 1 || gridDim.z > 1))) {\n"
           << "    wo_blk = static_cast<int64_t>(blockIdx.x) << 6; ho_blk = static_cast<int64_t>(blockIdx.y) << 4; nc = static_cast<int64_t>(blockIdx.z);\n"
           << "  } else {\n"
           << "    const uint32_t nwb_u = static_cast<uint32_t>((Wo + 63) >> 6), nhb_u = static_cast<uint32_t>((Ho + 15) >> 4);\n"
           << "    const uint32_t bu = static_cast<uint32_t>(blockIdx.x), t0 = bu / nwb_u;\n"
           << "    wo_blk = static_cast<int64_t>(bu % nwb_u) << 6; nc = static_cast<int64_t>(t0 / nhb_u); ho_blk = static_cast<int64_t>(t0 % nhb_u) << 4;\n"
           << "  }\n"
           << "  if (__builtin_amdgcn_readfirstlane(static_cast<int>(nc >= NC))) return;\n"
           << "  const int64_t in_base = nc * Hi * Wi, out_base = nc * Ho * Wo;\n"
           << "  const int64_t h_org = ho_blk - " << p_h << ", w_org = wo_blk - " << p_w << ";\n"
           << "  const " << ptr_ctype(x.dtype) << "* __restrict__ xp = " << x.name << " + in_base;\n"
           << "  __shared__ float sm[" << lds_tot << "];\n  const float pad_v = " << (is_max ? "-INFINITY" : "0.0f") << ";\n";
      for (int64_t it = 0; it < n_load; ++it) {
        std::string idx_e = (it == 0) ? "static_cast<int>(tid)" : ("static_cast<int>(tid) + " + std::to_string(it * block_x));
        std::string g = ((it + 1) * block_x > sm_tot) ? ("if (" + idx_e + " < " + std::to_string(sm_tot) + ") ") : "";
        body << "  " << g << "{ int s = " << idx_e << ", r_s = s / TW, c_s = s % TW; int64_t hi = h_org + r_s, wi = w_org + c_s;\n"
             << "    int64_t ch = (hi < 0) ? 0 : ((hi >= Hi) ? (Hi - 1) : hi), cw = (wi < 0) ? 0 : ((wi >= Wi) ? (Wi - 1) : wi);\n"
             << "    float v = " << emit_ld_base(x, "xp", "ch * Wi + cw") << ";\n"
             << "    sm[r_s * TW_LD + c_s] = (hi >= 0 && hi < Hi && wi >= 0 && wi < Wi) ? v : pad_v; }\n";
      }
      body << "  __syncthreads();\n"
           << "  const int64_t ow = wo_blk + lx; if (ow >= Wo) return;\n"
           << "  float acc4[4] = {pad_v, pad_v, pad_v, pad_v};\n"
           << "  #pragma unroll\n  for (int ky = 0; ky < " << kh << "; ++ky) {\n"
           << "    #pragma unroll\n    for (int kx = 0; kx < " << kw << "; ++kx) {\n"
           << "      #pragma unroll\n      for (int r = 0; r < 4; ++r) {\n"
           << "        float v = sm[(ly + r * 4 + ky) * TW_LD + (lx + kx)];\n"
           << "        acc4[r] = " << (is_max ? "fmaxf(acc4[r], v);" : "(acc4[r] + v);") << "\n      }\n    }\n  }\n"
           << "  #pragma unroll\n  for (int r = 0; r < 4; ++r) { const int64_t oh = ho_blk + ly + r * 4; if (oh < Ho) { float acc = acc4[r];\n";
      if (!is_max) {
        std::string inv_k = hip_float_lit(1.0 / static_cast<double>(kh * kw));
        body << "    if (oh >= " << p_h << " && oh + " << (kh - 1 - p_h) << " < Hi && ow >= " << p_w << " && ow + " << (kw - 1 - p_w) << " < Wi) acc *= " << inv_k << ";\n    else {\n";
        emit_bnds("      ", "h", "oh", "Hi", kh, 1, p_h, 1);
        emit_bnds("      ", "w", "ow", "Wi", kw, 1, p_w, 1);
        if (inc_pad) body << "      int64_t d = hpd * wpd; acc /= static_cast<float>(d > 1 ? d : int64_t(1));\n";
        else body << "      int64_t d = (hhi > hlo ? hhi - hlo : 0) * (whi > wlo ? whi - wlo : 0); acc = (d > 0) ? (acc / static_cast<float>(d)) : 0.0f;\n";
        body << "    }\n";
      }
      body << "    " << emit_st_f32(out, "out_base + oh * Wo + ow", "acc") << ";\n";
      body << "  } }\n  return;\n";
      return true;
    }

    if (ndim == 3 && sd == 1 && sh == 1 && sw == 1 && dd == 1 && dh == 1 && dw == 1 && block_x == 256 && kd <= 8 && kh >= 2 && kh <= 8 && kw >= 2 && kw <= 8) {
      const int64_t tw = 63 + kw, th = 3 + kh, tw_ld = (tw | 1), sm_tot = th * tw, lds_tot = th * tw_ld;
      const int64_t n_load = (sm_tot + block_x - 1) / block_x;
      body << "  constexpr int TW = " << tw << ", TW_LD = " << tw_ld << ";\n"
           << "  const int64_t tid = static_cast<int64_t>(threadIdx.x), lx = tid & 63, ly = tid >> 6;\n"
           << "  int64_t wo_blk, ho_blk, z_idx;\n"
           << "  const uint32_t do_u = static_cast<uint32_t>(Do);\n"
           << "  if (__builtin_amdgcn_readfirstlane(static_cast<int>(gridDim.y > 1 || gridDim.z > 1))) {\n"
           << "    wo_blk = static_cast<int64_t>(blockIdx.x) << 6; ho_blk = static_cast<int64_t>(blockIdx.y) << 2; z_idx = static_cast<int64_t>(blockIdx.z);\n"
           << "  } else {\n"
           << "    const uint32_t nwb_u = static_cast<uint32_t>((Wo + 63) >> 6), nhb_u = static_cast<uint32_t>((Ho + 3) >> 2);\n"
           << "    const uint32_t bu = static_cast<uint32_t>(blockIdx.x), t0 = bu / nwb_u;\n"
           << "    wo_blk = static_cast<int64_t>(bu % nwb_u) << 6; z_idx = static_cast<int64_t>(t0 / nhb_u); ho_blk = static_cast<int64_t>(t0 % nhb_u) << 2;\n"
           << "  }\n"
           << "  const int64_t nc = static_cast<int64_t>(static_cast<uint32_t>(z_idx) / do_u), od = static_cast<int64_t>(static_cast<uint32_t>(z_idx) % do_u);\n"
           << "  if (__builtin_amdgcn_readfirstlane(static_cast<int>(nc >= NC))) return;\n"
           << "  const int64_t in_base = nc * Di * Hi * Wi, out_base = (nc * Do + od) * Ho * Wo;\n"
           << "  const int64_t d_org = od - " << p_d << ", h_org = ho_blk - " << p_h << ", w_org = wo_blk - " << p_w << ";\n"
           << "  const " << ptr_ctype(x.dtype) << "* __restrict__ xp = " << x.name << " + in_base;\n"
           << "  __shared__ float sm[" << lds_tot << "];\n  const float pad_v = " << (is_max ? "-INFINITY" : "0.0f") << ";\n"
           << "  float acc = pad_v;\n"
           << "  const int64_t oh = ho_blk + ly, ow = wo_blk + lx;\n"
           << "  const bool act_out = (oh < Ho && ow < Wo);\n"
           << "  for (int k_d = 0; k_d < " << kd << "; ++k_d) {\n"
           << "    const int64_t di = d_org + k_d;\n"
           << "    if (__builtin_amdgcn_readfirstlane(static_cast<int>(di >= 0 && di < Di))) {\n"
           << "      const " << ptr_ctype(x.dtype) << "* __restrict__ xp_d = xp + di * Hi * Wi;\n";
      for (int64_t it = 0; it < n_load; ++it) {
        std::string idx_e = (it == 0) ? "static_cast<int>(tid)" : ("static_cast<int>(tid) + " + std::to_string(it * block_x));
        std::string g = ((it + 1) * block_x > sm_tot) ? ("if (" + idx_e + " < " + std::to_string(sm_tot) + ") ") : "";
        body << "      " << g << "{ int s = " << idx_e << ", r_s = s / TW, c_s = s % TW; int64_t hi = h_org + r_s, wi = w_org + c_s;\n"
             << "        int64_t ch = (hi < 0) ? 0 : ((hi >= Hi) ? (Hi - 1) : hi), cw = (wi < 0) ? 0 : ((wi >= Wi) ? (Wi - 1) : wi);\n"
             << "        float v = " << emit_ld_base(x, "xp_d", "ch * Wi + cw") << ";\n"
             << "        sm[r_s * TW_LD + c_s] = (hi >= 0 && hi < Hi && wi >= 0 && wi < Wi) ? v : pad_v; }\n";
      }
      body << "      __syncthreads();\n"
           << "      if (act_out) {\n"
           << "        #pragma unroll\n        for (int ky = 0; ky < " << kh << "; ++ky) {\n"
           << "          #pragma unroll\n          for (int kx = 0; kx < " << kw << "; ++kx) {\n"
           << "            float v = sm[(ly + ky) * TW_LD + (lx + kx)];\n"
           << "            acc = " << (is_max ? "fmaxf(acc, v);" : "(acc + v);") << "\n"
           << "          }\n        }\n      }\n"
           << "      __syncthreads();\n"
           << "    }\n  }\n"
           << "  if (act_out) {\n";
      if (!is_max) {
        std::string inv_k = hip_float_lit(1.0 / static_cast<double>(kd * kh * kw));
        body << "    if (od >= " << p_d << " && od + " << (kd - 1 - p_d) << " < Di && oh >= " << p_h << " && oh + " << (kh - 1 - p_h) << " < Hi && ow >= " << p_w << " && ow + " << (kw - 1 - p_w) << " < Wi) acc *= " << inv_k << ";\n"
             << "    else {\n";
        emit_bnds("      ", "d", "od", "Di", kd, 1, p_d, 1);
        emit_bnds("      ", "h", "oh", "Hi", kh, 1, p_h, 1);
        emit_bnds("      ", "w", "ow", "Wi", kw, 1, p_w, 1);
        if (inc_pad) body << "      int64_t dv = dpd * hpd * wpd; acc /= static_cast<float>(dv > 1 ? dv : int64_t(1));\n";
        else body << "      int64_t dv = (dhi > dlo ? dhi - dlo : 0) * (hhi > hlo ? hhi - hlo : 0) * (whi > wlo ? whi - wlo : 0); acc = (dv > 0) ? (acc / static_cast<float>(dv)) : 0.0f;\n";
        body << "    }\n";
      }
      body << "    " << emit_st_f32(out, "out_base + oh * Wo + ow", "acc") << ";\n  }\n  return;\n";
      return true;
    }

    if (ndim == 3 && sd == 2 && sh == 2 && sw == 2 && dd == 1 && dh == 1 && dw == 1 && block_x == 256 && kd == 3 && kh == 3 && kw == 3) {
      const int64_t tw = 129, th = 9, tw_ld = 131, sm_tot = th * tw, lds_tot = th * tw_ld;
      const int64_t n_load = (sm_tot + block_x - 1) / block_x;
      body << "  constexpr int TW = 129, TW_LD = 131;\n"
           << "  const int64_t tid = static_cast<int64_t>(threadIdx.x), lx = tid & 63, ly = tid >> 6;\n"
           << "  int64_t wo_blk, ho_blk, z_idx;\n"
           << "  const uint32_t do_u = static_cast<uint32_t>(Do);\n"
           << "  if (__builtin_amdgcn_readfirstlane(static_cast<int>(gridDim.y > 1 || gridDim.z > 1))) {\n"
           << "    wo_blk = static_cast<int64_t>(blockIdx.x) << 6; ho_blk = static_cast<int64_t>(blockIdx.y) << 2; z_idx = static_cast<int64_t>(blockIdx.z);\n"
           << "  } else {\n"
           << "    const uint32_t nwb_u = static_cast<uint32_t>((Wo + 63) >> 6), nhb_u = static_cast<uint32_t>((Ho + 3) >> 2);\n"
           << "    const uint32_t bu = static_cast<uint32_t>(blockIdx.x), t0 = bu / nwb_u;\n"
           << "    wo_blk = static_cast<int64_t>(bu % nwb_u) << 6; z_idx = static_cast<int64_t>(t0 / nhb_u); ho_blk = static_cast<int64_t>(t0 % nhb_u) << 2;\n"
           << "  }\n"
           << "  const int64_t nc = static_cast<int64_t>(static_cast<uint32_t>(z_idx) / do_u), od = static_cast<int64_t>(static_cast<uint32_t>(z_idx) % do_u);\n"
           << "  if (__builtin_amdgcn_readfirstlane(static_cast<int>(nc >= NC))) return;\n"
           << "  const int64_t in_base = nc * Di * Hi * Wi, out_base = (nc * Do + od) * Ho * Wo;\n"
           << "  const int64_t d_org = od * 2 - " << p_d << ", h_org = ho_blk * 2 - " << p_h << ", w_org = wo_blk * 2 - " << p_w << ";\n"
           << "  const " << ptr_ctype(x.dtype) << "* __restrict__ xp = " << x.name << " + in_base;\n"
           << "  __shared__ float sm[" << lds_tot << "];\n  const float pad_v = " << (is_max ? "-INFINITY" : "0.0f") << ";\n"
           << "  float acc = pad_v;\n"
           << "  const int64_t oh = ho_blk + ly, ow = wo_blk + lx;\n"
           << "  const bool act_out = (oh < Ho && ow < Wo);\n"
           << "  for (int k_d = 0; k_d < 3; ++k_d) {\n"
           << "    const int64_t di = d_org + k_d;\n"
           << "    if (__builtin_amdgcn_readfirstlane(static_cast<int>(di >= 0 && di < Di))) {\n"
           << "      const " << ptr_ctype(x.dtype) << "* __restrict__ xp_d = xp + di * Hi * Wi;\n";
      for (int64_t it = 0; it < n_load; ++it) {
        std::string idx_e = (it == 0) ? "static_cast<int>(tid)" : ("static_cast<int>(tid) + " + std::to_string(it * block_x));
        std::string g = ((it + 1) * block_x > sm_tot) ? ("if (" + idx_e + " < " + std::to_string(sm_tot) + ") ") : "";
        body << "      " << g << "{ int s = " << idx_e << ", r_s = s / TW, c_s = s % TW; int64_t hi = h_org + r_s, wi = w_org + c_s;\n"
             << "        int64_t ch = (hi < 0) ? 0 : ((hi >= Hi) ? (Hi - 1) : hi), cw = (wi < 0) ? 0 : ((wi >= Wi) ? (Wi - 1) : wi);\n"
             << "        float v = " << emit_ld_base(x, "xp_d", "ch * Wi + cw") << ";\n"
             << "        sm[r_s * TW_LD + c_s] = (hi >= 0 && hi < Hi && wi >= 0 && wi < Wi) ? v : pad_v; }\n";
      }
      body << "      __syncthreads();\n"
           << "      if (act_out) {\n"
           << "        #pragma unroll\n        for (int ky = 0; ky < 3; ++ky) {\n"
           << "          #pragma unroll\n          for (int kx = 0; kx < 3; ++kx) {\n"
           << "            float v = sm[(ly * 2 + ky) * TW_LD + (lx * 2 + kx)];\n"
           << "            acc = " << (is_max ? "fmaxf(acc, v);" : "(acc + v);") << "\n"
           << "          }\n        }\n      }\n"
           << "      __syncthreads();\n"
           << "    }\n  }\n"
           << "  if (act_out) {\n";
      if (!is_max) {
        std::string inv_k = hip_float_lit(1.0 / 27.0);
        body << "    if (od * 2 >= " << p_d << " && od * 2 + " << (2 - p_d) << " < Di && oh * 2 >= " << p_h << " && oh * 2 + " << (2 - p_h) << " < Hi && ow * 2 >= " << p_w << " && ow * 2 + " << (2 - p_w) << " < Wi) acc *= " << inv_k << ";\n"
             << "    else {\n";
        emit_bnds("      ", "d", "od", "Di", 3, 2, p_d, 1);
        emit_bnds("      ", "h", "oh", "Hi", 3, 2, p_h, 1);
        emit_bnds("      ", "w", "ow", "Wi", 3, 2, p_w, 1);
        if (inc_pad) body << "      int64_t dv = dpd * hpd * wpd; acc /= static_cast<float>(dv > 1 ? dv : int64_t(1));\n";
        else body << "      int64_t dv = (dhi > dlo ? dhi - dlo : 0) * (hhi > hlo ? hhi - hlo : 0) * (whi > wlo ? whi - wlo : 0); acc = (dv > 0) ? (acc / static_cast<float>(dv)) : 0.0f;\n";
        body << "    }\n";
      }
      body << "    " << emit_st_f32(out, "out_base + oh * Wo + ow", "acc") << ";\n  }\n  return;\n";
      return true;
    }

    auto emit_tiled = [&](int TH) {
      int64_t HT = (TH == 2) ? (kh + 1) : ((kh - 1) * dh + 1), WT = 3 * sw + (kw - 1) * dw + 1;
      bool can_u4_out = f4_static_ok({&out});
      bool can_u4_in9 = (x.dtype == ScalarDType::F32 && dw == 1 && sw == 2 && kw == 3 && WT == 9);
      bool can_u4_in_row = (x.dtype == ScalarDType::F32 && WT > 1 && WT <= 16 && !can_u4_in9);
      int64_t n_u4 = (WT + 3) >> 2;
      int64_t w_need = can_u4_in_row ? (n_u4 * 4) : WT;
      body << "    const int64_t HoT = " << (TH == 2 ? "((Ho + 1) >> 1)" : "Ho") << ", Wo4 = (Wo + 3) >> 2, tot_t = NC * Do * HoT * Wo4;\n"
           << "    if (__builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<int64_t>(blockIdx.x) * " << block_x << " >= tot_t))) return;\n"
           << "    const uint32_t wo4_u = static_cast<uint32_t>(Wo4)" << (ndim >= 2 ? ", hot_u = static_cast<uint32_t>(HoT)" : "") << (ndim == 3 ? ", do_u = static_cast<uint32_t>(Do)" : "") << ";\n"
           << "    const int64_t idx = static_cast<int64_t>(blockIdx.x) * " << block_x << " + threadIdx.x;\n"
           << "    if (idx < tot_t) {\n";
      if (ndim == 1) {
        body << "      const uint32_t iu = static_cast<uint32_t>(idx), ow_g = iu % wo4_u, nc_u = iu / wo4_u;\n"
             << "      const int64_t oh0 = 0, ow0 = static_cast<int64_t>(ow_g) << 2, in_base = static_cast<int64_t>(nc_u) * Wi, out_base = static_cast<int64_t>(nc_u) * Wo;\n";
      } else if (ndim == 2) {
        body << "      const uint32_t iu = static_cast<uint32_t>(idx), ow_g = iu % wo4_u, t0 = iu / wo4_u, oh_g = t0 % hot_u, nc_u = t0 / hot_u;\n"
             << "      const int64_t oh0 = " << (TH == 2 ? "(static_cast<int64_t>(oh_g) << 1)" : "oh_g") << ", ow0 = static_cast<int64_t>(ow_g) << 2;\n"
             << "      const int64_t in_base = static_cast<int64_t>(nc_u) * Hi * Wi, out_base = static_cast<int64_t>(nc_u) * Ho * Wo;\n";
      } else {
        body << "      const uint32_t iu = static_cast<uint32_t>(idx), ow_g = iu % wo4_u, t0 = iu / wo4_u, oh_g = t0 % hot_u, t1 = t0 / hot_u, od_u = t1 % do_u, nc_u = t1 / do_u;\n"
             << "      const int64_t od = od_u, oh0 = " << (TH == 2 ? "(static_cast<int64_t>(oh_g) << 1)" : "oh_g") << ", ow0 = static_cast<int64_t>(ow_g) << 2;\n"
             << "      const int64_t in_base = static_cast<int64_t>(nc_u) * Di * Hi * Wi, out_base = (static_cast<int64_t>(nc_u) * Do + od) * Ho * Wo;\n";
        emit_bnds("      ", "d", "od", "Di", kd, sd, p_d, dd);
      }
      body << "      const int64_t h_s0 = " << (ndim >= 2 ? ("oh0 * " + std::to_string(sh) + " - " + std::to_string(p_h)) : "0") << ", w_s0 = ow0 * " << sw << " - " << p_w << ";\n"
           << "      if (" << (ndim == 3 ? ("dlo == 0 && dhi == " + std::to_string(kd) + " && ") : "") << (ndim >= 2 ? ("h_s0 >= 0 && h_s0 + " + std::to_string(HT) + " <= Hi && oh0 + " + std::to_string(TH) + " <= Ho && ") : "") << "w_s0 >= 0 && w_s0 + " << w_need << " <= Wi && ow0 + 4 <= Wo) {\n";
      for (int ri = 0; ri < TH; ++ri)
        body << "        float a" << ri << "0=" << (is_max ? "-INFINITY" : "0.0f") << ", a" << ri << "1=" << (is_max ? "-INFINITY" : "0.0f")
             << ", a" << ri << "2=" << (is_max ? "-INFINITY" : "0.0f") << ", a" << ri << "3=" << (is_max ? "-INFINITY" : "0.0f") << ";\n";
      std::string lp_ind = (ndim == 3 ? "          " : "        ");
      if (ndim == 3) body << "        for (int64_t k_d = 0; k_d < " << kd << "; ++k_d) { const int64_t d_off = (db + k_d * " << dd << ") * Hi;\n";
      const int64_t r_cnt = (TH == 2) ? HT : (ndim >= 2 ? kh : 1);
      for (int64_t r = 0; r < r_cnt; ++r) {
        std::string h_off = (TH == 2) ? ("h_s0 + " + std::to_string(r)) : ("h_s0 + " + std::to_string(r * dh));
        if (ndim >= 2)
          body << lp_ind << "{ const " << ptr_ctype(x.dtype) << "* __restrict__ rp = " << x.name << " + in_base + (" << (ndim == 3 ? "d_off + " : "") << h_off << ") * Wi + w_s0;\n";
        else
          body << lp_ind << "{ const " << ptr_ctype(x.dtype) << "* __restrict__ rp = " << x.name << " + in_base + w_s0;\n";
        auto w_used = [&](int64_t t, int ri, int j) {
          if (t < j * sw) return false;
          int64_t diff = t - j * sw;
          if (diff % dw != 0) return false;
          int64_t k_w = diff / dw;
          if (k_w >= kw) return false;
          if (TH == 2 && (r < ri || r >= ri + kh)) return false;
          return true;
        };
        if (can_u4_in9) {
          body << lp_ind << "  const rn_ufloat4 u0 = *reinterpret_cast<const rn_ufloat4*>(rp), u1 = *reinterpret_cast<const rn_ufloat4*>(rp + 4);\n"
               << lp_ind << "  const float xs[9] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w, rp[8]};\n";
          for (int64_t t = 0; t < 9; ++t)
            for (int ri = 0; ri < TH; ++ri)
              for (int j = 0; j < 4; ++j)
                if (w_used(t, ri, j)) {
                  std::string nm = "a" + std::to_string(ri) + std::to_string(j);
                  body << lp_ind << "  " << (is_max ? (nm + " = fmaxf(" + nm + ", xs[" + std::to_string(t) + "]);") : (nm + " += xs[" + std::to_string(t) + "];")) << "\n";
                }
        } else if (can_u4_in_row) {
          body << lp_ind << "  float xs[" << (n_u4 * 4) << "];\n";
          for (int64_t u = 0; u < n_u4; ++u) {
            body << lp_ind << "  { const rn_ufloat4 uv = *reinterpret_cast<const rn_ufloat4*>(rp + " << (u * 4) << "); "
                 << "xs[" << (u * 4 + 0) << "]=uv.x; xs[" << (u * 4 + 1) << "]=uv.y; xs[" << (u * 4 + 2) << "]=uv.z; xs[" << (u * 4 + 3) << "]=uv.w; }\n";
          }
          for (int64_t t = 0; t < WT; ++t)
            for (int ri = 0; ri < TH; ++ri)
              for (int j = 0; j < 4; ++j)
                if (w_used(t, ri, j)) {
                  std::string nm = "a" + std::to_string(ri) + std::to_string(j);
                  body << lp_ind << "  " << (is_max ? (nm + " = fmaxf(" + nm + ", xs[" + std::to_string(t) + "]);") : (nm + " += xs[" + std::to_string(t) + "];")) << "\n";
                }
        } else {
          for (int64_t t = 0; t < WT; ++t) {
            bool any_use = false;
            for (int ri = 0; ri < TH; ++ri)
              for (int j = 0; j < 4; ++j) if (w_used(t, ri, j)) any_use = true;
            if (!any_use) continue;
            body << lp_ind << "  { float xv = " << emit_ld_base(x, "rp", std::to_string(t)) << ";";
            for (int ri = 0; ri < TH; ++ri)
              for (int j = 0; j < 4; ++j)
                if (w_used(t, ri, j)) {
                  std::string nm = "a" + std::to_string(ri) + std::to_string(j);
                  body << " " << (is_max ? (nm + " = fmaxf(" + nm + ", xv);") : (nm + " += xv;"));
                }
            body << " }\n";
          }
        }
        body << lp_ind << "}\n";
      }
      if (ndim == 3) body << "        }\n";
      std::string inv_k = is_max ? "" : hip_float_lit(1.0 / static_cast<double>(kd * kh * kw));
      for (int ri = 0; ri < TH; ++ri) {
        std::string r_off = "out_base + " + std::string(ndim >= 2 ? ("(oh0 + " + std::to_string(ri) + ") * Wo + ") : "") + "ow0";
        auto val = [&](int j) { std::string nm = "a" + std::to_string(ri) + std::to_string(j); return is_max ? nm : ("(" + nm + " * " + inv_k + ")"); };
        if (can_u4_out) {
          body << "        *reinterpret_cast<rn_ufloat4*>(" << out.name << " + " << r_off << ") = rn_ufloat4{" << val(0) << ", " << val(1) << ", " << val(2) << ", " << val(3) << "};\n";
        } else {
          for (int j = 0; j < 4; ++j) body << "        " << emit_st_f32(out, r_off + " + " + std::to_string(j), val(j)) << ";\n";
        }
      }
      body << "      } else {\n";
      for (int ri = 0; ri < TH; ++ri) {
        std::string oh_s = "oh0 + " + std::to_string(ri);
        body << (ndim >= 2 ? ("        if (" + oh_s + " < Ho) { for (int64_t j = 0; j < 4 && ow0 + j < Wo; ++j) {\n") : "        for (int64_t j = 0; j < 4 && ow0 + j < Wo; ++j) {\n");
        emit_scalar_cell("          ", oh_s, "ow0 + j", "out_base + " + std::string(ndim >= 2 ? ("(" + oh_s + ") * Wo + ") : "") + "ow0 + j", false);
        body << (ndim >= 2 ? "        } }\n" : "        }\n");
      }
      body << "      }\n    }\n";
    };

    bool can_2x4 = (ndim >= 2 && dh == 1 && sh == 1 && dw == 1 && sw <= 2 && kh >= 2 && (kh + 1) <= 8 && (3 * sw + kw) <= 12);
    bool can_1x4 = (!can_2x4 && (ndim < 2 || dh == 1) && dw == 1 && sw <= 2 && (kw >= 2 || sw == 1) && kh <= 8 && (3 * sw + kw) <= 12);
    if (can_2x4 || can_1x4) {
      std::string cond = can_2x4 ? "Ho >= 2 && Wo >= 4" : "Wo >= 4";
      body << "  if (__builtin_amdgcn_readfirstlane(static_cast<int>(" << cond << "))) {\n";
      emit_tiled(can_2x4 ? 2 : 1);
      body << "    return;\n  }\n";
    }
    body << "  const int64_t total = NC * Do * Ho * Wo; const uint32_t wo_u = static_cast<uint32_t>(Wo)" << (ndim >= 2 ? ", ho_u = static_cast<uint32_t>(Ho)" : "") << (ndim == 3 ? ", do_u = static_cast<uint32_t>(Do)" : "") << ";\n"
         << "  if (__builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<int64_t>(blockIdx.x) * " << block_x << " >= total))) return;\n"
         << "  const int64_t idx = static_cast<int64_t>(blockIdx.x) * " << block_x << " + threadIdx.x;\n"
         << "  if (idx < total) {\n";
    if (ndim == 1) body << "    const uint32_t iu = static_cast<uint32_t>(idx), ow = iu % wo_u, nc = iu / wo_u; const int64_t oh = 0, in_base = static_cast<int64_t>(nc) * Wi;\n";
    else if (ndim == 2) body << "    const uint32_t iu = static_cast<uint32_t>(idx), ow = iu % wo_u, t0 = iu / wo_u, oh = t0 % ho_u, nc = t0 / ho_u; const int64_t in_base = static_cast<int64_t>(nc) * Hi * Wi;\n";
    else body << "    const uint32_t iu = static_cast<uint32_t>(idx), ow = iu % wo_u, t0 = iu / wo_u, oh = t0 % ho_u, t1 = t0 / ho_u, od = t1 % do_u, nc = t1 / do_u; const int64_t in_base = static_cast<int64_t>(nc) * Di * Hi * Wi;\n";
    emit_scalar_cell("    ", "static_cast<int64_t>(oh)", "static_cast<int64_t>(ow)", "idx", true);
    body << "  }\n";
    return true;
  }

  bool emit_row_scan(thl::RowScanOp op) {
    SmallVector<int, 4> ptrs, sc_idx; SmallVector<std::string, 4> sc;
    split_inputs(op.getInputs(), ptrs, sc, &sc_idx);
    if (ptrs.size() < 2 || sc.empty()) return false;
    const ArgInfo &x = args[ptrs[0]]; int out_i = pick_out_ptr(ptrs, 1); const ArgInfo &out = args[out_i];
    int m_i = (op.getHasMask() && ptrs.size() >= 3) ? pick_by_name(ptrs, {"mask"}, ptrs[0], out_i) : -1;
    if (op.getHasMask() && m_i < 0 && ptrs.size() >= 3) { auto rem = remaining_ptrs(ptrs, ptrs[0], out_i); if (!rem.empty()) m_i = rem[0]; }
    std::string sop = op.getOp().str(); bool is_prod = (sop == "mul" || sop == "prod" || sop == "cumprod");
    bool excl = op.getExclusive(), rev = op.getReverse(), has_mask = (m_i >= 0);
    const int64_t waves = std::max<int64_t>(1, block_x / 64);
    std::string id_s = is_prod ? "1.0f" : "0.0f";
    auto comb = [&](const std::string &a, const std::string &b) { return is_prod ? ("(" + a + " * " + b + ")") : ("(" + a + " + " + b + ")"); };
    bool is_excl_pad = (sc.size() == 2 && sc_idx.size() >= 2 && sc_idx[1] >= 0 && lo_ascii(args[sc_idx[1]].name).find("out") != std::string::npos);
    if (sc.size() == 1 || is_excl_pad) {
      body << "  const int64_t D = " << sc[0] << ", out_D = " << (is_excl_pad ? sc[1] : sc[0]) << ", oi = static_cast<int64_t>(blockIdx.x), inner = 1;\n"
           << "  const bool wg_ok = (D > 0 && out_D > 0);\n";
    } else if (sc.size() == 2) {
      body << "  const int64_t N_rows = " << sc[0] << ", D = " << sc[1] << ", out_D = D, oi = static_cast<int64_t>(blockIdx.x), inner = 1;\n"
           << "  const bool wg_ok = (oi < N_rows && D > 0);\n";
    } else {
      body << "  const int64_t N_rows = " << sc[0] << ", D = " << sc[1] << ", out_D = D, inner = " << sc[2] << ", bid = static_cast<int64_t>(blockIdx.x);\n"
           << "  const uint32_t bu = static_cast<uint32_t>(blockIdx.x), in_u = static_cast<uint32_t>(inner > 0 ? inner : 1);\n"
           << "  const int64_t oi = (inner > 0 ? static_cast<int64_t>(bu / in_u) : 0), ii_v = (inner > 0 ? static_cast<int64_t>(bu % in_u) : 0);\n"
           << "  const bool wg_ok = (bid < N_rows * inner && D > 0 && inner > 0);\n";
    }
    body << "  if (__builtin_amdgcn_readfirstlane(static_cast<int>(!wg_ok))) return;\n"
         << "  const int32_t lid = static_cast<int32_t>(threadIdx.x) & 63, wid = static_cast<int32_t>(threadIdx.x) >> 6;\n";
    auto emit_xwave = [&](const char *ind) {
      if (waves > 1) {
        body << ind << "if (lid == 63) sw[buf][wid] = inc;\n" << ind << "__syncthreads();\n"
             << ind << "float w_pre = carry, w_tot = carry;\n"
             << ind << "#pragma unroll\n" << ind << "for (int w = 0; w < " << waves << "; ++w) { float swv = sw[buf][w]; if (w < wid) w_pre = " << comb("w_pre", "swv") << "; w_tot = " << comb("w_tot", "swv") << "; }\n"
             << ind << "buf ^= 1;\n";
      } else {
        body << ind << "float w_pre = carry, w_tot = " << comb("carry", "__shfl(inc, 63, 64)") << ";\n";
      }
    };
    auto lds_ix = [](const std::string &j) { return "(((" + j + ") >> 5) * 36 + ((" + j + ") & 31))"; };
    if (sc.size() <= 2 && !is_excl_pad && f4_static_ok({&x, &out}) && (!has_mask || sdt_bytes(args[m_i].dtype) == 1)) {
      std::string ex = "(D & 3) == 0" + (has_mask ? (" && ((reinterpret_cast<uintptr_t>(" + args[m_i].name + " + oi * D) & 3) == 0)") : "");
      body << "  if (" << f4_guard({&x, &out}, ex) << ") {\n"
           << "    const int64_t D4 = D >> 2, base = oi * D; float carry = " << id_s << ";\n";
      if (waves > 1) body << "    __shared__ float sw[2][" << waves << "]; int buf = 0;\n";
      if (block_x <= 512) {
        int64_t tile_f = block_x * 8, lds_f = (tile_f / 32) * 36;
        body << "    __shared__ float sm[" << lds_f << "];\n";
        if (has_mask) body << "    __shared__ alignas(4) uint8_t sm_m[" << lds_f << "];\n";
        body << "    const int tx = static_cast<int>(threadIdx.x), loc_a = tx << 2, loc_b = (tx + " << block_x << ") << 2, sc0 = tx << 3, sc1 = sc0 + 4;\n"
             << "    for (int64_t tile = 0; __builtin_amdgcn_readfirstlane(static_cast<int>(tile < D4)); tile += " << (block_x * 2) << ") {\n"
             << "      int64_t ga = tile + tx, gb = ga + " << block_x << ";\n"
             << "      bool ina = (ga < D4), inb = (gb < D4);\n"
             << "      int64_t pc4a = " << (rev ? "(D4 - 1 - ga)" : "ga") << ", pc4b = " << (rev ? "(D4 - 1 - gb)" : "gb") << ";\n"
             << "      int64_t offa = base + (pc4a << 2), offb = base + (pc4b << 2);\n"
             << "      float4 la = make_float4(" << id_s << ", " << id_s << ", " << id_s << ", " << id_s << "), lb = la;\n";
        if (has_mask) body << "      uchar4 ma = make_uchar4(0, 0, 0, 0), mb = make_uchar4(0, 0, 0, 0);\n";
        auto emit_load_chunk = [&](const char *in_v, const char *off_v, const char *dst_v, const char *mdst_v) {
          body << "      if (" << in_v << ") {\n        float4 d4 = " << f4_ld(x, off_v) << ";\n";
          if (!has_mask) {
            body << "        " << dst_v << (rev ? " = make_float4(d4.w, d4.z, d4.y, d4.x);\n" : " = d4;\n");
          } else {
            body << "        uint32_t m32 = *reinterpret_cast<const uint32_t*>(" << args[m_i].name << " + " << off_v << ");\n"
                 << (rev ? "        uint8_t k0 = ((m32 >> 24) != 0), k1 = (((m32 >> 16) & 255u) != 0), k2 = (((m32 >> 8) & 255u) != 0), k3 = ((m32 & 255u) != 0);\n"
                           "        " + std::string(mdst_v) + " = make_uchar4(k0, k1, k2, k3);\n"
                           "        " + std::string(dst_v) + " = make_float4(k0 ? d4.w : " + id_s + ", k1 ? d4.z : " + id_s + ", k2 ? d4.y : " + id_s + ", k3 ? d4.x : " + id_s + ");\n"
                         : "        uint8_t k0 = ((m32 & 255u) != 0), k1 = (((m32 >> 8) & 255u) != 0), k2 = (((m32 >> 16) & 255u) != 0), k3 = ((m32 >> 24) != 0);\n"
                           "        " + std::string(mdst_v) + " = make_uchar4(k0, k1, k2, k3);\n"
                           "        " + std::string(dst_v) + " = make_float4(k0 ? d4.x : " + id_s + ", k1 ? d4.y : " + id_s + ", k2 ? d4.z : " + id_s + ", k3 ? d4.w : " + id_s + ");\n");
          }
          body << "      }\n";
        };
        emit_load_chunk("ina", "offa", "la", "ma");
        emit_load_chunk("inb", "offb", "lb", "mb");
        body << "      if (__builtin_amdgcn_readfirstlane(static_cast<int>(tile > 0))) __syncthreads();\n"
             << "      *reinterpret_cast<float4*>(&sm[" << lds_ix("loc_a") << "]) = la;\n"
             << "      *reinterpret_cast<float4*>(&sm[" << lds_ix("loc_b") << "]) = lb;\n";
        if (has_mask) {
          body << "      *reinterpret_cast<uchar4*>(&sm_m[" << lds_ix("loc_a") << "]) = ma;\n"
               << "      *reinterpret_cast<uchar4*>(&sm_m[" << lds_ix("loc_b") << "]) = mb;\n";
        }
        body << "      __syncthreads();\n"
             << "      float4 sv0 = *reinterpret_cast<const float4*>(&sm[" << lds_ix("sc0") << "]), sv1 = *reinterpret_cast<const float4*>(&sm[" << lds_ix("sc1") << "]);\n"
             << "      float v0 = sv0.x, v1 = sv0.y, v2 = sv0.z, v3 = sv0.w, v4 = sv1.x, v5 = sv1.y, v6 = sv1.z, v7 = sv1.w;\n";
        if (has_mask && excl) {
          body << "      uchar4 cm0 = *reinterpret_cast<const uchar4*>(&sm_m[" << lds_ix("sc0") << "]), cm1 = *reinterpret_cast<const uchar4*>(&sm_m[" << lds_ix("sc1") << "]);\n";
        }
        body << "      float p0 = v0, p1 = " << comb("p0", "v1") << ", p2 = " << comb("p1", "v2") << ", p3 = " << comb("p2", "v3")
             << ", p4 = " << comb("p3", "v4") << ", p5 = " << comb("p4", "v5") << ", p6 = " << comb("p5", "v6") << ", p7 = " << comb("p6", "v7") << ", inc = p7;\n"
             << "      for (int d = 1; d < 64; d <<= 1) { float up = __shfl_up(inc, d, 64); if (lid >= d) inc = " << comb("up", "inc") << "; }\n"
             << "      float lane_pre = __shfl_up(inc, 1, 64); lane_pre = (lid > 0) ? lane_pre : " << id_s << ";\n";
        emit_xwave("      ");
        if (waves == 1) body << "      __syncthreads();\n";
        body << "      float pre = " << comb("w_pre", "lane_pre") << ";\n";
        if (!excl) {
          body << "      float o0 = " << comb("pre", "p0") << ", o1 = " << comb("pre", "p1") << ", o2 = " << comb("pre", "p2") << ", o3 = " << comb("pre", "p3") << ";\n"
               << "      float o4 = " << comb("pre", "p4") << ", o5 = " << comb("pre", "p5") << ", o6 = " << comb("pre", "p6") << ", o7 = " << comb("pre", "p7") << ";\n";
        } else {
          body << "      float e0 = pre, e1 = " << comb("pre", "p0") << ", e2 = " << comb("pre", "p1") << ", e3 = " << comb("pre", "p2") << ";\n"
               << "      float e4 = " << comb("pre", "p3") << ", e5 = " << comb("pre", "p4") << ", e6 = " << comb("pre", "p5") << ", e7 = " << comb("pre", "p6") << ";\n";
          if (has_mask) {
            body << "      float o0 = cm0.x ? e0 : " << id_s << ", o1 = cm0.y ? e1 : " << id_s << ", o2 = cm0.z ? e2 : " << id_s << ", o3 = cm0.w ? e3 : " << id_s << ";\n"
                 << "      float o4 = cm1.x ? e4 : " << id_s << ", o5 = cm1.y ? e5 : " << id_s << ", o6 = cm1.z ? e6 : " << id_s << ", o7 = cm1.w ? e7 : " << id_s << ";\n";
          } else {
            body << "      float o0 = e0, o1 = e1, o2 = e2, o3 = e3, o4 = e4, o5 = e5, o6 = e6, o7 = e7;\n";
          }
        }
        body << "      *reinterpret_cast<float4*>(&sm[" << lds_ix("sc0") << "]) = make_float4(o0, o1, o2, o3);\n"
             << "      *reinterpret_cast<float4*>(&sm[" << lds_ix("sc1") << "]) = make_float4(o4, o5, o6, o7);\n"
             << "      __syncthreads();\n"
             << "      if (ina) { float4 oa = *reinterpret_cast<const float4*>(&sm[" << lds_ix("loc_a") << "]); "
             << f4_st(out, "offa", rev ? "make_float4(oa.w, oa.z, oa.y, oa.x)" : "oa") << "; }\n"
             << "      if (inb) { float4 ob = *reinterpret_cast<const float4*>(&sm[" << lds_ix("loc_b") << "]); "
             << f4_st(out, "offb", rev ? "make_float4(ob.w, ob.z, ob.y, ob.x)" : "ob") << "; }\n"
             << "      carry = w_tot;\n    }\n    return;\n  }\n";
      } else {
        body << "    for (int64_t tile = 0; __builtin_amdgcn_readfirstlane(static_cast<int>(tile < D4)); tile += " << block_x << ") {\n"
             << "      int64_t ga = tile + static_cast<int64_t>(threadIdx.x); bool in_a = (ga < D4);\n"
             << "      int64_t rc4a = " << (rev ? "(D4 - 1 - ga)" : "ga") << ", offa = base + (rc4a << 2);\n"
             << "      float v0 = " << id_s << ", v1 = " << id_s << ", v2 = " << id_s << ", v3 = " << id_s << ";\n";
        if (has_mask) body << "      bool m0 = false, m1 = false, m2 = false, m3 = false;\n";
        body << "      if (in_a) { float4 d4a = " << f4_ld(x, "offa") << ";\n";
        if (has_mask) {
          body << "        uint32_t m32a = *reinterpret_cast<const uint32_t*>(" << args[m_i].name << " + offa);\n"
               << (rev ? "        m0 = (m32a >> 24) != 0; m1 = ((m32a >> 16) & 255u) != 0; m2 = ((m32a >> 8) & 255u) != 0; m3 = (m32a & 255u) != 0;\n"
                       : "        m0 = (m32a & 255u) != 0; m1 = ((m32a >> 8) & 255u) != 0; m2 = ((m32a >> 16) & 255u) != 0; m3 = (m32a >> 24) != 0;\n")
               << (rev ? "        v0 = m0 ? d4a.w : " + id_s + "; v1 = m1 ? d4a.z : " + id_s + "; v2 = m2 ? d4a.y : " + id_s + "; v3 = m3 ? d4a.x : " + id_s + "; }\n"
                       : "        v0 = m0 ? d4a.x : " + id_s + "; v1 = m1 ? d4a.y : " + id_s + "; v2 = m2 ? d4a.z : " + id_s + "; v3 = m3 ? d4a.w : " + id_s + "; }\n");
        } else {
          body << (rev ? "        v0 = d4a.w; v1 = d4a.z; v2 = d4a.y; v3 = d4a.x; }\n" : "        v0 = d4a.x; v1 = d4a.y; v2 = d4a.z; v3 = d4a.w; }\n");
        }
        body << "      float p0 = v0, p1 = " << comb("p0", "v1") << ", p2 = " << comb("p1", "v2") << ", p3 = " << comb("p2", "v3") << ", inc = p3;\n"
             << "      for (int d = 1; d < 64; d <<= 1) { float up = __shfl_up(inc, d, 64); if (lid >= d) inc = " << comb("up", "inc") << "; }\n"
             << "      float lane_pre = __shfl_up(inc, 1, 64); lane_pre = (lid > 0) ? lane_pre : " << id_s << ";\n";
        emit_xwave("      ");
        body << "      float pre = " << comb("w_pre", "lane_pre") << ";\n"
             << "      if (in_a) {\n";
        if (!excl) {
          body << "        float o0 = " << comb("pre", "p0") << ", o1 = " << comb("pre", "p1") << ", o2 = " << comb("pre", "p2") << ", o3 = " << comb("pre", "p3") << ";\n";
        } else {
          body << "        float e0 = pre, e1 = " << comb("pre", "p0") << ", e2 = " << comb("pre", "p1") << ", e3 = " << comb("pre", "p2") << ";\n";
          if (has_mask) body << "        float o0 = m0 ? e0 : " << id_s << ", o1 = m1 ? e1 : " << id_s << ", o2 = m2 ? e2 : " << id_s << ", o3 = m3 ? e3 : " << id_s << ";\n";
          else body << "        float o0 = e0, o1 = e1, o2 = e2, o3 = e3;\n";
        }
        body << "        " << f4_st(out, "offa", rev ? "make_float4(o3, o2, o1, o0)" : "make_float4(o0, o1, o2, o3)") << ";\n      }\n"
             << "      carry = w_tot;\n    }\n    return;\n  }\n";
      }
    }
    std::string ii_s = (sc.size() >= 3) ? "ii_v" : "int64_t(0)";
    if (is_excl_pad) body << "  if (threadIdx.x == 0 && out_D > 0) " << emit_st_f32(out, "oi * out_D", id_s) << ";\n";
    body << "  float carry = " << id_s << ";\n";
    if (waves > 1) body << "  __shared__ float sw[2][" << waves << "]; int buf = 0;\n";
    body << "  for (int64_t tile = 0; tile < D; tile += " << block_x << ") {\n"
         << "    int64_t c = tile + static_cast<int64_t>(threadIdx.x), rc = " << (rev ? "(D - 1 - c)" : "c") << ";\n"
         << "    bool valid = (c < D)" << (has_mask ? (" && (" + args[m_i].name + "[(oi * D + rc) * inner + " + ii_s + "] != 0)") : "") << ";\n"
         << "    float v = valid ? " << emit_ld_f32(x, "(oi * D + rc) * inner + " + ii_s) << " : " << id_s << ", inc = v;\n"
         << "    for (int d = 1; d < 64; d <<= 1) { float up = __shfl_up(inc, d, 64); if (lid >= d) inc = " << comb("up", "inc") << "; }\n";
    if (excl && !is_excl_pad) body << "    float prev_lane = __shfl_up(inc, 1, 64);\n";
    emit_xwave("    ");
    body << "    if (c < D) {\n";
    if (is_excl_pad) body << "      if (rc + 1 < out_D) " << emit_st_f32(out, "oi * out_D + rc + 1", comb("w_pre", "inc")) << ";\n";
    else if (excl) {
      body << "      float ex_v = " << comb("w_pre", "((lid > 0) ? prev_lane : " + id_s + ")") << ";\n"
           << "      " << emit_st_f32(out, "(oi * out_D + rc) * inner + " + ii_s, has_mask ? ("valid ? ex_v : " + id_s) : "ex_v") << ";\n";
    } else body << "      " << emit_st_f32(out, "(oi * out_D + rc) * inner + " + ii_s, comb("w_pre", "inc")) << ";\n";
    body << "    }\n    carry = w_tot;\n  }\n";
    return true;
  }

  bool emit_fused_loss(thl::FusedLossOp op) {
    SmallVector<int, 6> ptrs, sc_idx; SmallVector<std::string, 4> sc;
    split_inputs(op.getInputs(), ptrs, sc, &sc_idx);
    if (ptrs.empty()) return false;
    std::string kind = op.getKind().str();
    double margin = op.getMargin().convertToDouble(), beta = op.getBeta().convertToDouble(), eps = op.getEps().convertToDouble();
    int64_t stage = op.getStage();

    if (stage == 2 && !ptrs.empty() && !sc.empty()) {
      int out_i = ptrs[0]; mark_writable(out_i);
      body << "  if (blockIdx.x == 0 && threadIdx.x == 0 && (" << sc[0] << ") > 0) "
           << emit_st_f32(args[out_i], "0", emit_ld_f32(args[out_i], "0") + " / static_cast<float>(" + sc[0] + ")") << ";\n";
      return true;
    }

    int out_i = pick_out_ptr(ptrs, static_cast<int>(ptrs.size()) - 1); const ArgInfo &out = args[out_i];
    if (kind == "cross_entropy" && ptrs.size() >= 3 && sc.size() >= 2) {
      const ArgInfo &logits = args[ptrs[0]], &tgts = args[ptrs[1]];
      emit_wave64_helpers(helpers, block_x, true, true, false, false, false, false, true);
      body << "  const int64_t B = " << sc[0] << ", C = " << sc[1] << ", tid = static_cast<int64_t>(threadIdx.x);\n  if (__builtin_amdgcn_readfirstlane(static_cast<int>(B <= 0 || C <= 0))) return;\n  double wg_loss = 0.0;\n"
           << "  for (int64_t r = static_cast<int64_t>(blockIdx.x); r < B; r += static_cast<int64_t>(gridDim.x)) {\n    const int64_t base = r * C;\n";
      emit_lse_row("    ", logits, "base", "C", "ce", true);
      body << "    if (threadIdx.x == 0) { int64_t y = static_cast<int64_t>(" << tgts.name << "[r]); if (y >= 0 && y < C) wg_loss += static_cast<double>(ce_log - (" << emit_ld_f32(logits, "base + y") << " - ce_mx)); }\n  }\n"
           << "  if (threadIdx.x == 0 && static_cast<int64_t>(blockIdx.x) < B) { float out_v = static_cast<float>(wg_loss / static_cast<double>(B));\n"
           << "    if (gridDim.x == 1) " << out.name << "[0] = out_v; if (gridDim.x != 1) atomicAdd(" << out.name << ", out_v); }\n";
      return true;
    }

    if ((kind == "triplet_margin" || kind == "triplet") && ptrs.size() >= 4 && sc.size() >= 2) {
      const ArgInfo &anc = args[ptrs[0]], &pos = args[ptrs[1]], &neg = args[ptrs[2]];
      emit_wave64_helpers(helpers, block_x, true, false, false, false, false);
      body << "  const int64_t B = " << sc[0] << ", D = " << sc[1] << ", tid = static_cast<int64_t>(threadIdx.x);\n  if (__builtin_amdgcn_readfirstlane(static_cast<int>(B <= 0 || D <= 0))) return;\n  float wg_l = 0.0f;\n"
           << "  const bool f4_ok = " << f4_guard({&anc, &pos, &neg}, "(D & 3) == 0") << ";\n"
           << "  for (int64_t r = static_cast<int64_t>(blockIdx.x); r < B; r += static_cast<int64_t>(gridDim.x)) {\n    const int64_t base = r * D; float dap0 = 0.0f, dap1 = 0.0f, dap2 = 0.0f, dap3 = 0.0f, dan0 = 0.0f, dan1 = 0.0f, dan2 = 0.0f, dan3 = 0.0f;\n";
      if (f4_static_ok({&anc, &pos, &neg})) {
        auto emit_tr = [&](const std::string &idx_e, const char *dp, const char *dn) {
          body << "      { float4 a4 = " << f4_ld(anc, "base + ((" + idx_e + ") << 2)") << ", p4 = " << f4_ld(pos, "base + ((" + idx_e + ") << 2)") << ", n4 = " << f4_ld(neg, "base + ((" + idx_e + ") << 2)") << ";\n"
               << "        float dpx=a4.x-p4.x, dpy=a4.y-p4.y, dpz=a4.z-p4.z, dpw=a4.w-p4.w, dnx=a4.x-n4.x, dny=a4.y-n4.y, dnz=a4.z-n4.z, dnw=a4.w-n4.w;\n"
               << "        " << dp << " += dpx*dpx+dpy*dpy+dpz*dpz+dpw*dpw; " << dn << " += dnx*dnx+dny*dny+dnz*dnz+dnw*dnw; }\n";
        };
        body << "    if (f4_ok) { const int64_t D4 = D >> 2, u_lim = D4 & ~int64_t(" << (block_x * 4 - 1) << ");\n"
             << "      for (int64_t b4 = 0; __builtin_amdgcn_readfirstlane(static_cast<int>(b4 < u_lim)); b4 += " << (block_x * 4) << ") {\n";
        emit_tr("b4 + tid", "dap0", "dan0");
        emit_tr("b4 + " + std::to_string(block_x) + " + tid", "dap1", "dan1");
        emit_tr("b4 + " + std::to_string(block_x * 2) + " + tid", "dap2", "dan2");
        emit_tr("b4 + " + std::to_string(block_x * 3) + " + tid", "dap3", "dan3");
        body << "      }\n      for (int64_t tb = u_lim; __builtin_amdgcn_readfirstlane(static_cast<int>(tb < D4)); tb += " << block_x << ") {\n"
             << "        if (tb + tid < D4) {\n"; emit_tr("tb + tid", "dap0", "dan0"); body << "        }\n      }\n    } else ";
      }
      body << "{ for (int64_t j = tid; j < D; j += " << block_x << ") { float av = " << emit_ld_f32(anc, "base + j") << ", dp = av - " << emit_ld_f32(pos, "base + j") << ", dn = av - " << emit_ld_f32(neg, "base + j") << "; dap0 += dp*dp; dan0 += dn*dn; } }\n"
           << "    float dap = (dap0 + dap1) + (dap2 + dap3), dan = (dan0 + dan1) + (dan2 + dan3);\n"
           << "    for (int o = 32; o >= 1; o >>= 1) { dap += __shfl_xor(dap, o, 64); dan += __shfl_xor(dan, o, 64); }\n"
           << "    __shared__ float sw_ap[" << std::max<int64_t>(1, block_x / 64) << "], sw_an[" << std::max<int64_t>(1, block_x / 64) << "];\n"
           << "    if ((tid & 63) == 0) { sw_ap[tid >> 6] = dap; sw_an[tid >> 6] = dan; }\n"
           << "    __syncthreads();\n"
           << "    dap = sw_ap[0]; dan = sw_an[0]; for (int w = 1; w < " << std::max<int64_t>(1, block_x / 64) << "; ++w) { dap += sw_ap[w]; dan += sw_an[w]; }\n"
           << "    __syncthreads();\n"
           << "    wg_l += fmaxf(0.0f, sqrtf(fmaxf(dap, 0.0f) + " << hip_float_lit(eps) << ") - sqrtf(fmaxf(dan, 0.0f) + " << hip_float_lit(eps) << ") + " << hip_float_lit(margin) << ");\n  }\n"
           << "  if (threadIdx.x == 0 && static_cast<int64_t>(blockIdx.x) < B) { float ov = wg_l / static_cast<float>(B); if (gridDim.x == 1) " << out.name << "[0] = ov; if (gridDim.x != 1) atomicAdd(" << out.name << ", ov); }\n";
      return true;
    }

    if (kind == "cosine_similarity" && ptrs.size() >= 3 && sc.size() >= 2) {
      const ArgInfo &a = args[ptrs[0]], &b = args[ptrs[1]];
      emit_wave64_helpers(helpers, block_x, false, false, false, false, false, true);
      body << "  const int64_t B = " << sc[0] << ", D = " << sc[1] << ", tid = static_cast<int64_t>(threadIdx.x);\n  if (__builtin_amdgcn_readfirstlane(static_cast<int>(B <= 0 || D <= 0))) return;\n  double wg_l = 0.0;\n"
           << "  const bool f4_ok = " << f4_guard({&a, &b}, "(D & 3) == 0") << ";\n"
           << "  for (int64_t r = static_cast<int64_t>(blockIdx.x); r < B; r += static_cast<int64_t>(gridDim.x)) {\n    const int64_t base = r * D; double dot = 0.0, na = 0.0, nb = 0.0;\n";
      if (f4_static_ok({&a, &b})) {
        auto emit_cs = [&](const std::string &idx_e, const char *ds, const char *as, const char *bs) {
          body << "      { float4 av = " << f4_ld(a, "base + ((" + idx_e + ") << 2)") << ", bv = " << f4_ld(b, "base + ((" + idx_e + ") << 2)") << ";\n"
               << "        " << ds << " += static_cast<double>(av.x*bv.x+av.y*bv.y+av.z*bv.z+av.w*bv.w); "
               << as << " += static_cast<double>(av.x*av.x+av.y*av.y+av.z*av.z+av.w*av.w); "
               << bs << " += static_cast<double>(bv.x*bv.x+bv.y*bv.y+bv.z*bv.z+bv.w*bv.w); }\n";
        };
        body << "    if (f4_ok) { const int64_t D4 = D >> 2, lim = D4 - " << block_x << "; double d0=0.0, d1=0.0, a0=0.0, a1=0.0, b0=0.0, b1=0.0; int64_t j4 = tid;\n"
             << "      for (; j4 < lim; j4 += " << (block_x * 2) << ") {\n";
        emit_cs("j4", "d0", "a0", "b0"); emit_cs("j4 + " + std::to_string(block_x), "d1", "a1", "b1");
        body << "      }\n      if (j4 < D4) {\n"; emit_cs("j4", "d0", "a0", "b0");
        body << "      }\n      dot = d0 + d1; na = a0 + a1; nb = b0 + b1;\n    } else ";
      }
      body << "{ for (int64_t j = tid; j < D; j += " << block_x << ") { double av = " << emit_ld_f32(a, "base + j") << ", bv = " << emit_ld_f32(b, "base + j") << "; dot += av*bv; na += av*av; nb += bv*bv; } }\n"
           << "    dot = rn_blk_sum_f64(dot); na = rn_blk_sum_f64(na); nb = rn_blk_sum_f64(nb);\n    wg_l += 1.0 - dot / fmax(sqrt(na) * sqrt(nb), " << hip_float_lit(eps) << ");\n  }\n"
           << "  if (threadIdx.x == 0 && static_cast<int64_t>(blockIdx.x) < B) { float ov = static_cast<float>(wg_l / static_cast<double>(B)); if (gridDim.x == 1) " << out.name << "[0] = ov; if (gridDim.x != 1) atomicAdd(" << out.name << ", ov); }\n";
      return true;
    }

    if (ptrs.size() < 3 || sc.empty()) return false;
    const ArgInfo &p = args[ptrs[0]], &t = args[ptrs[1]];
    emit_wave64_helpers(helpers, block_x, false, false, false, false, false, true);
    std::string k_eps = hip_float_lit(std::min(eps, 1e-12)), bt_s = hip_float_lit(beta), mg_s = hip_float_lit(margin);
    auto term_f = [&](const std::string &pv, const std::string &tv, const char *acc_nm) -> std::string {
      if (kind == "huber") return "{ float df = fabsf(" + pv + " - " + tv + "), q = fminf(df, " + bt_s + "); " + acc_nm + " += (0.5f * q * q) / " + bt_s + " + (df - q); }";
      if (kind == "kl_div") return std::string(acc_nm) + " += (" + tv + " > 0.0f) ? (" + tv + " * __logf(fmaxf(" + tv + ", " + k_eps + ") / fmaxf(" + pv + ", " + k_eps + "))) : 0.0f;";
      if (kind == "hinge") return std::string(acc_nm) + " += fmaxf(0.0f, " + mg_s + " - " + tv + " * " + pv + ");";
      return "{ float d = " + pv + " - " + tv + "; " + acc_nm + " += d * d; }";
    };
    auto emit_chunk_f4 = [&](const char *ind, const std::string &base_e, const std::string &lim_e, const std::string &step_e, const std::string &p_base, const std::string &t_base) {
      body << ind << "const float *p_al = static_cast<const float*>(__builtin_assume_aligned(" << p.name << " + (" << p_base << "), 16)),\n"
           << ind << "            *t_al = static_cast<const float*>(__builtin_assume_aligned(" << t.name << " + (" << t_base << "), 16));\n";
      auto emit_fn = [&](const std::string &idx_e, const char *f_acc) {
        body << ind << "    { float4 p4 = *reinterpret_cast<const float4*>(p_al + ((" << idx_e + ") << 2)), t4 = *reinterpret_cast<const float4*>(t_al + ((" << idx_e + ") << 2));\n"
             << ind << "      " << term_f("p4.x", "t4.x", f_acc) << " " << term_f("p4.y", "t4.y", f_acc) << " " << term_f("p4.z", "t4.z", f_acc) << " " << term_f("p4.w", "t4.w", f_acc) << " }\n";
      };
      body << ind << "float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;\n"
           << ind << "const int64_t rem_blk = (" << lim_e << ") - (" << base_e << "), nf_raw = (rem_blk >= (" << step_e << ") * 4) ? (rem_blk / ((" << step_e << ") * 4)) : 0;\n"
           << ind << "const uint32_t nf_lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(static_cast<uint64_t>(nf_raw) & 0xffffffffULL)),\n"
           << ind << "               nf_hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(static_cast<uint64_t>(nf_raw) >> 32));\n"
           << ind << "const int64_t n_full = static_cast<int64_t>((static_cast<uint64_t>(nf_hi) << 32) | nf_lo);\n"
           << ind << "int64_t i4 = (" << base_e << ") + tid;\n"
           << ind << "for (int64_t blk = 0; blk < n_full; blk += 64) {\n"
           << ind << "  const int64_t lim_c = (n_full - blk < 64) ? (n_full - blk) : 64;\n"
           << ind << "  for (int64_t it = 0; it < lim_c; ++it, i4 += (" << step_e << ") * 4) {\n";
      emit_fn("i4", "s0");
      emit_fn("i4 + (" + step_e + ")", "s1");
      emit_fn("i4 + (" + step_e + ") * 2", "s2");
      emit_fn("i4 + (" + step_e + ") * 3", "s3");
      body << ind << "  }\n"
           << ind << "  acc += static_cast<double>((s0 + s1) + (s2 + s3)); s0 = 0.0f; s1 = 0.0f; s2 = 0.0f; s3 = 0.0f;\n"
           << ind << "}\n"
           << ind << "if (i4 < (" << lim_e << ")) {\n";
      emit_fn("i4", "s0");
      body << ind << "} i4 += (" << step_e << ");\n"
           << ind << "if (i4 < (" << lim_e << ")) {\n";
      emit_fn("i4", "s1");
      body << ind << "} i4 += (" << step_e << ");\n"
           << ind << "if (i4 < (" << lim_e << ")) {\n";
      emit_fn("i4", "s2");
      body << ind << "} i4 += (" << step_e << ");\n"
           << ind << "if (i4 < (" << lim_e << ")) {\n";
      emit_fn("i4", "s3");
      body << ind << "}\n"
           << ind << "acc += static_cast<double>((s0 + s1) + (s2 + s3));\n";
    };
    bool f4pt = f4_static_ok({&p, &t});
    if (kind == "hinge" && sc.size() >= 2 && beta > 0.5) {
      body << "  const int64_t B = " << sc[0] << ", D = " << sc[1] << ", denom = B * D, tid = static_cast<int64_t>(threadIdx.x);\n  if (__builtin_amdgcn_readfirstlane(static_cast<int>(B <= 0 || D <= 0))) return;\n  double acc = 0.0;\n";
      if (f4pt) {
        body << "  if (" << f4_guard({&p, &t}, "(D & 3) == 0") << ") { const int64_t D4 = D >> 2; for (int64_t r = static_cast<int64_t>(blockIdx.x); __builtin_amdgcn_readfirstlane(static_cast<int>(r < B)); r += static_cast<int64_t>(gridDim.x)) {\n    const int64_t base = r * D;\n";
        emit_chunk_f4("    ", "0", "D4", std::to_string(block_x), "base", "0");
        body << "  } } else ";
      }
      body << "{ const int64_t n_sc_raw = D / " << block_x << ";\n"
           << "  const uint32_t ns_lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(static_cast<uint64_t>(n_sc_raw) & 0xffffffffULL)),\n"
           << "                 ns_hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(static_cast<uint64_t>(n_sc_raw) >> 32));\n"
           << "  const int64_t n_sc = static_cast<int64_t>((static_cast<uint64_t>(ns_hi) << 32) | ns_lo);\n"
           << "  for (int64_t r = static_cast<int64_t>(blockIdx.x); __builtin_amdgcn_readfirstlane(static_cast<int>(r < B)); r += static_cast<int64_t>(gridDim.x)) {\n"
           << "    const int64_t base = r * D; float s = 0.0f; int64_t c = tid;\n"
           << "    for (int64_t it = 0; it < n_sc; ++it, c += " << block_x << ") " << term_f(emit_ld_f32(p, "base + c"), emit_ld_f32(t, "c"), "s") << "\n"
           << "    if (c < D) " << term_f(emit_ld_f32(p, "base + c"), emit_ld_f32(t, "c"), "s") << " acc += static_cast<double>(s); } }\n"
           << "  acc = rn_blk_sum_f64(acc);\n  if (threadIdx.x == 0) { float ov = static_cast<float>(acc / static_cast<double>(denom)); if (gridDim.x == 1) " << out.name << "[0] = ov; if (gridDim.x != 1) atomicAdd(" << out.name << ", ov); }\n";
      return true;
    }
    bool kl_bd = (kind == "kl_div" && sc.size() >= 2 && sc_idx.size() >= 1 && sc_idx[0] >= 0 && (lo_ascii(args[sc_idx[0]].name) == "b" || lo_ascii(args[sc_idx[0]].name) == "batch"));
    std::string n_s = kl_bd ? ("(" + sc[0] + " * " + sc[1] + ")") : sc[0], d_s = kl_bd ? sc[0] : ((sc.size() >= 2) ? sc[1] : sc[0]);
    body << "  const int64_t N = " << n_s << ", denom = " << d_s << ", tid = static_cast<int64_t>(threadIdx.x), b0 = static_cast<int64_t>(blockIdx.x) * " << block_x
         << ", st = static_cast<int64_t>(gridDim.x) * " << block_x << ";\n  if (__builtin_amdgcn_readfirstlane(static_cast<int>(N <= 0 || denom <= 0))) return;\n  double acc = 0.0;\n";
    if (f4pt) {
      body << "  if (" << f4_guard({&p, &t}) << ") { const int64_t N4 = N >> 2;\n";
      emit_chunk_f4("    ", "b0", "N4", "st", "0", "0");
      body << "    if (__builtin_amdgcn_readfirstlane(static_cast<int>(blockIdx.x == 0))) { int64_t i = (N4 << 2) + tid; if (i < N) { float s_t = 0.0f; "
           << term_f(emit_ld_f32(p, "i"), emit_ld_f32(t, "i"), "s_t") << " acc += static_cast<double>(s_t); } }\n  } else ";
    }
    body << "{ const int64_t n_sc_raw = (N > b0) ? ((N - b0) / st) : 0;\n"
         << "  const uint32_t ns_lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(static_cast<uint64_t>(n_sc_raw) & 0xffffffffULL)),\n"
         << "                 ns_hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(static_cast<uint64_t>(n_sc_raw) >> 32));\n"
         << "  const int64_t n_sc = static_cast<int64_t>((static_cast<uint64_t>(ns_hi) << 32) | ns_lo);\n"
         << "  float s = 0.0f; int64_t i = b0 + tid; for (int64_t it = 0; it < n_sc; ++it, i += st) " << term_f(emit_ld_f32(p, "i"), emit_ld_f32(t, "i"), "s") << "\n"
         << "  if (i < N) " << term_f(emit_ld_f32(p, "i"), emit_ld_f32(t, "i"), "s") << " acc += static_cast<double>(s); }\n"
         << "  acc = rn_blk_sum_f64(acc);\n  if (threadIdx.x == 0) { float ov = static_cast<float>(acc / static_cast<double>(denom)); if (gridDim.x == 1) " << out.name << "[0] = ov; if (gridDim.x != 1) atomicAdd(" << out.name << ", ov); }\n";
    return true;
  }

  bool emit_reduce_axis(DictionaryAttr ra) {
    SmallVector<int, 4> ptrs; SmallVector<std::string, 4> sc;
    for (size_t i = 0; i < args.size(); ++i) { if (args[i].is_ptr) ptrs.push_back(static_cast<int>(i)); else sc.push_back("static_cast<int64_t>(" + args[i].name + "_arg)"); }
    if (ptrs.size() < 2 || sc.size() < 2) return false;
    const ArgInfo &x = args[ptrs[0]]; int out_i = pick_out_ptr(ptrs, 1); const ArgInfo &out = args[out_i];
    std::string kind = "sum"; if (auto ka = ra.getAs<StringAttr>("kind")) kind = ka.getValue().str();
    bool do_mean = (kind == "mean"); if (auto ma = ra.getAs<BoolAttr>("mean")) do_mean = do_mean || ma.getValue();
    if (kind == "mean") kind = "sum";
    bool is_thr_lse = (kind == "tanh_hswish_res_lse" && ptrs.size() >= 3);
    if (kind == "tanh_hswish_res_lse" && (!is_thr_lse || sc.size() < 3)) return false;
    const ArgInfo *xn = is_thr_lse ? &args[ptrs[2]] : nullptr;
    bool is_idx = (kind == "argmax" || kind == "argmin"), is_lse = (kind == "logsumexp") || is_thr_lse;
    if (is_thr_lse) {
      helpers << "static __device__ __forceinline__ float rn_thr_f(float xc, float xn) {\n"
              << "  float ax = fabsf(xn);\n"
              << "  float e = __expf(-2.0f * ax);\n"
              << "  float t = copysignf((1.0f - e) / (1.0f + e), xn);\n"
              << "  return xc + t * fminf(fmaxf((t + 3.0f) * 0.16666667f, 0.0f), 1.0f);\n"
              << "}\n"
              << "static __device__ __forceinline__ rn_ufloat4 rn_thr_f4(rn_ufloat4 c, rn_ufloat4 n) {\n"
              << "  return rn_ufloat4{rn_thr_f(c.x, n.x), rn_thr_f(c.y, n.y), rn_thr_f(c.z, n.z), rn_thr_f(c.w, n.w)};\n"
              << "}\n";
    }
    const int64_t waves = std::max<int64_t>(1, block_x / 64);

    if (sc.size() == 2) {
      if (!is_idx && !is_lse) emit_wave64_helpers(helpers, block_x, kind == "sum", kind == "max", kind == "min", kind == "prod", false);
      if (is_lse) emit_wave64_helpers(helpers, block_x, true, true, false, false, false, false, true);
      body << "  const int64_t outer = " << sc[0] << ", R = " << sc[1] << ", row = static_cast<int64_t>(blockIdx.x), tid = static_cast<int64_t>(threadIdx.x);\n"
           << "  if (__builtin_amdgcn_readfirstlane(static_cast<int>(row >= outer || R <= 0))) return;\n  const int64_t base = row * R;\n";
      if (is_idx) {
        std::string cmp_op = (kind == "argmax") ? ">" : "<";
        std::string cmp_s = (kind == "argmax") ? "(ov > bv || (ov == bv && oi < bi))" : "(ov < bv || (ov == bv && oi < bi))";
        // Fast int32 index + 4x float4 unrolled path when R <= 2^31 - 1 (single __shfl_xor per tree step).
        body << "  if (__builtin_amdgcn_readfirstlane(static_cast<int>(R <= 2147483647LL))) {\n"
             << "    float bv = " << (kind == "argmax" ? "-INFINITY" : "INFINITY") << "; int32_t bi = 0;\n";
        if (f4_static_ok({&x})) {
          body << "    const bool nt_ld = " << (is_cdna3 ? "__builtin_amdgcn_readfirstlane(static_cast<int>(outer * R * 4LL >= 33554432LL))" : "false") << ";\n"
               << "    auto ld4_ix = [&](int64_t off) __attribute__((always_inline)) -> float4 {\n"
               << "      return nt_ld ? __builtin_bit_cast(float4, __builtin_nontemporal_load(reinterpret_cast<const rn_f32x4*>(" << x.name << " + off))) : *reinterpret_cast<const float4*>(" << x.name << " + off);\n"
               << "    };\n"
               << "    if (" << f4_peel_guard(x, nullptr, "base", "R") << ") {\n";
          emit_peel_vars(x.name + " + base", "R", "ix", "      ");
          auto upd4_i32 = [&](const char *vnm, const std::string &i_e, const char *bvv, const char *biv) {
            body << "        { float lv = " << vnm << ".x; int32_t lo = 0;\n"
                 << "          if (" << vnm << ".y " << cmp_op << " lv) { lv = " << vnm << ".y; lo = 1; } if (" << vnm << ".z " << cmp_op << " lv) { lv = " << vnm << ".z; lo = 2; } if (" << vnm << ".w " << cmp_op << " lv) { lv = " << vnm << ".w; lo = 3; }\n"
                 << "          int32_t ci = static_cast<int32_t>(" << i_e << ") + lo; bool tk = (lv " << cmp_op << " " << bvv << " || (lv == " << bvv << " && ci < " << biv << ")); " << bvv << " = tk ? lv : " << bvv << "; " << biv << " = tk ? ci : " << biv << "; }\n";
          };
          body << "      float bv0 = bv, bv1 = bv, bv2 = bv, bv3 = bv; int32_t bi0 = 0, bi1 = 0, bi2 = 0, bi3 = 0;\n"
               << "      if (tid < ix_pre) { float xv = " << emit_ld_f32(x, "base + tid") << "; bv0 = xv; bi0 = static_cast<int32_t>(tid); }\n"
               << "      int64_t r4 = tid; const int64_t lim4 = ix_n4 - " << (block_x * 3) << ";\n"
               << "      for (; r4 < lim4; r4 += " << (block_x * 4) << ") {\n"
               << "        int64_t o0 = ix_pre + (r4 << 2), o1 = o0 + " << (block_x * 4) << ", o2 = o0 + " << (block_x * 8) << ", o3 = o0 + " << (block_x * 12) << ";\n"
               << "        float4 v0 = ld4_ix(base + o0), v1 = ld4_ix(base + o1), v2 = ld4_ix(base + o2), v3 = ld4_ix(base + o3);\n";
          upd4_i32("v0", "o0", "bv0", "bi0");
          upd4_i32("v1", "o1", "bv1", "bi1");
          upd4_i32("v2", "o2", "bv2", "bi2");
          upd4_i32("v3", "o3", "bv3", "bi3");
          body << "      }\n"
               << "      for (; r4 < ix_n4; r4 += " << block_x << ") { int64_t o0 = ix_pre + (r4 << 2); float4 v0 = ld4_ix(base + o0);\n";
          upd4_i32("v0", "o0", "bv0", "bi0");
          body << "      }\n"
               << "      if (tid < R - ix_t0) { int64_t r = ix_t0 + tid; float xv = " << emit_ld_f32(x, "base + r") << "; int32_t ci = static_cast<int32_t>(r); bool tk = (xv " << cmp_op << " bv0 || (xv == bv0 && ci < bi0)); bv0 = tk ? xv : bv0; bi0 = tk ? ci : bi0; }\n"
               << "      { bool t01 = (bv1 " << cmp_op << " bv0 || (bv1 == bv0 && bi1 < bi0)); float m01 = t01 ? bv1 : bv0; int32_t i01 = t01 ? bi1 : bi0;\n"
               << "        bool t23 = (bv3 " << cmp_op << " bv2 || (bv3 == bv2 && bi3 < bi2)); float m23 = t23 ? bv3 : bv2; int32_t i23 = t23 ? bi3 : bi2;\n"
               << "        bool tm = (m23 " << cmp_op << " m01 || (m23 == m01 && i23 < i01)); bv = tm ? m23 : m01; bi = tm ? i23 : i01; }\n    } else ";
        }
        body << "{ for (int64_t r = tid; r < R; r += " << block_x << ") { float xv = " << emit_ld_f32(x, "base + r") << "; bool tk = (xv " << cmp_op << " bv); bv = tk ? xv : bv; bi = tk ? static_cast<int32_t>(r) : bi; } }\n"
             << "    for (int o = 32; o >= 1; o >>= 1) { float ov = __shfl_xor(bv, o, 64); int32_t oi = __shfl_xor(bi, o, 64); bool tk = " << cmp_s << "; bv = tk ? ov : bv; bi = tk ? oi : bi; }\n";
        if (waves > 1)
          body << "    __shared__ float sv[" << waves << "]; __shared__ int32_t si[" << waves << "];\n"
               << "    if ((threadIdx.x & 63) == 0) { int w = threadIdx.x >> 6; sv[w] = bv; si[w] = bi; }\n    __syncthreads();\n"
               << "    if (threadIdx.x == 0) { bv = sv[0]; bi = si[0]; for (int w = 1; w < " << waves << "; ++w) { float ov = sv[w]; int32_t oi = si[w]; bool tk = " << cmp_s << "; bv = tk ? ov : bv; bi = tk ? oi : bi; }\n"
               << "      " << out.name << "[row] = static_cast<" << ptr_ctype(out.dtype) << ">(bi); }\n";
        else body << "    if (threadIdx.x == 0) " << out.name << "[row] = static_cast<" << ptr_ctype(out.dtype) << ">(bi);\n";
        body << "  } else {\n"
             << "    float bv = " << (kind == "argmax" ? "-INFINITY" : "INFINITY") << "; int64_t bi = 0;\n";
        body << "    for (int64_t r = tid; r < R; r += " << block_x << ") { float xv = " << emit_ld_f32(x, "base + r") << "; bool tk = (xv " << cmp_op << " bv); bv = tk ? xv : bv; bi = tk ? r : bi; }\n"
             << "    for (int o = 32; o >= 1; o >>= 1) { float ov = __shfl_xor(bv, o, 64);\n"
             << "      uint32_t lo = __shfl_xor(static_cast<uint32_t>(static_cast<uint64_t>(bi) & 0xffffffffu), o, 64), hi = __shfl_xor(static_cast<uint32_t>(static_cast<uint64_t>(bi) >> 32), o, 64);\n"
             << "      int64_t oi = static_cast<int64_t>(static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32)); bool tk = " << cmp_s << "; bv = tk ? ov : bv; bi = tk ? oi : bi; }\n";
        if (waves > 1)
          body << "    __shared__ float sv64[" << waves << "]; __shared__ int64_t si64[" << waves << "];\n"
               << "    if ((threadIdx.x & 63) == 0) { int w = threadIdx.x >> 6; sv64[w] = bv; si64[w] = bi; }\n    __syncthreads();\n"
               << "    if (threadIdx.x == 0) { bv = sv64[0]; bi = si64[0]; for (int w = 1; w < " << waves << "; ++w) { float ov = sv64[w]; int64_t oi = si64[w]; bool tk = " << cmp_s << "; bv = tk ? ov : bv; bi = tk ? oi : bi; }\n"
               << "      " << out.name << "[row] = static_cast<" << ptr_ctype(out.dtype) << ">(bi); }\n";
        else body << "    if (threadIdx.x == 0) " << out.name << "[row] = static_cast<" << ptr_ctype(out.dtype) << ">(bi);\n";
        body << "  }\n";
        return true;
      }
      if (is_lse) {
        emit_lse_row("  ", x, "base", "R", "ls");
        body << "  if (threadIdx.x == 0) " << emit_st_f32(out, "row", "ls_mx + ls_log") << ";\n";
        return true;
      }
      std::string init_v = (kind == "max") ? "-INFINITY" : ((kind == "min") ? "INFINITY" : (kind == "prod" ? "1.0f" : "0.0f"));
      std::string red_fn = (kind == "max") ? "rn_blk_max" : ((kind == "min") ? "rn_blk_min" : (kind == "prod" ? "rn_blk_prod" : "rn_blk_sum"));
      auto step = [&](const std::string &dst, const std::string &v) {
        return (kind == "max") ? (dst + " = fmaxf(" + dst + ", " + v + ")") : ((kind == "min") ? (dst + " = fminf(" + dst + ", " + v + ")") : ((kind == "prod") ? (dst + " *= " + v) : (dst + " += " + v)));
      };
      auto comb_v = [&](const std::string &a, const std::string &b) {
        return (kind == "max") ? ("fmaxf(" + a + ", " + b + ")") : ((kind == "min") ? ("fminf(" + a + ", " + b + ")") : ((kind == "prod") ? ("(" + a + " * " + b + ")") : ("(" + a + " + " + b + ")")));
      };
      body << "  float a0 = " << init_v << ", a1 = " << init_v << ", a2 = " << init_v << ", a3 = " << init_v << ";\n";
      if (f4_static_ok({&x})) {
        body << "  if (" << f4_peel_guard(x, nullptr, "base", "R") << ") {\n";
        emit_peel_vars(x.name + " + base", "R", "rd", "    ");
        body << "    if (tid < rd_pre) { float xv = " << emit_ld_f32(x, "base + tid") << "; " << step("a0", "xv") << "; }\n"
             << "    int64_t r4 = tid; const int64_t lim = rd_n4 - " << block_x << ";\n"
             << "    for (; r4 < lim; r4 += " << (block_x * 2) << ") { int64_t off = base + rd_pre + (r4 << 2); float4 v0 = " << f4_ld(x, "off") << ", v1 = " << f4_ld(x, "off + " + std::to_string(block_x * 4)) << ";\n"
             << "      " << step("a0", "v0.x") << "; " << step("a1", "v0.y") << "; " << step("a2", "v0.z") << "; " << step("a3", "v0.w") << ";\n"
             << "      " << step("a0", "v1.x") << "; " << step("a1", "v1.y") << "; " << step("a2", "v1.z") << "; " << step("a3", "v1.w") << "; }\n"
             << "    if (r4 < rd_n4) { float4 v0 = " << f4_ld(x, "base + rd_pre + (r4 << 2)") << "; " << step("a0", "v0.x") << "; " << step("a1", "v0.y") << "; " << step("a2", "v0.z") << "; " << step("a3", "v0.w") << "; }\n"
             << "    if (tid < R - rd_t0) { float xv = " << emit_ld_f32(x, "base + rd_t0 + tid") << "; " << step("a0", "xv") << "; }\n  } else ";
      }
      body << "{ for (int64_t r = tid; r < R; r += " << block_x << ") { float xv = " << emit_ld_f32(x, "base + r") << "; " << step("a0", "xv") << "; } }\n"
           << "  float acc = " << red_fn << "(" << comb_v(comb_v("a0", "a1"), comb_v("a2", "a3")) << ");\n"
           << "  if (threadIdx.x == 0) " << emit_st_f32(out, "row", do_mean ? "acc / static_cast<float>(R)" : "acc") << ";\n";
      return true;
    }

    // 3-scalar [outer, R, inner]: wave64-wide 256F (inner>=256), 16-lane 64F, and scalar tail paths.
    body << "  const int64_t outer = " << sc[0] << ", R = " << sc[1] << ", inner = " << sc[2] << ";\n"
         << "  if (__builtin_amdgcn_readfirstlane(static_cast<int>(outer <= 0 || R <= 0 || inner <= 0))) return;\n"
         << "  const bool wide_mode = __builtin_amdgcn_readfirstlane(static_cast<int>(inner >= 256));\n"
         << "  const uint32_t ni_u = static_cast<uint32_t>(wide_mode ? ((inner + 255) / 256 > 0 ? (inner + 255) / 256 : 1) : ((inner + 63) / 64 > 0 ? (inner + 63) / 64 : 1));\n"
         << "  const bool is_2d = __builtin_amdgcn_readfirstlane(static_cast<int>(gridDim.y > 1 || static_cast<uint32_t>(gridDim.x) <= ni_u));\n"
         << "  const int64_t bx_i = is_2d ? static_cast<int64_t>(blockIdx.x) : static_cast<int64_t>(static_cast<uint32_t>(blockIdx.x) % ni_u);\n"
         << "  const int64_t o0 = is_2d ? static_cast<int64_t>(blockIdx.y) : static_cast<int64_t>(static_cast<uint32_t>(blockIdx.x) / ni_u);\n"
         << "  const int64_t o_step = is_2d ? static_cast<int64_t>(gridDim.y) : static_cast<int64_t>((static_cast<uint32_t>(gridDim.x) + ni_u - 1) / ni_u);\n"
         << "  int64_t ii_base = bx_i * (wide_mode ? 256 : 64);\n";

    std::string init_v = (kind == "max") ? "-INFINITY" : ((kind == "min") ? "INFINITY" : (kind == "prod" ? "1.0f" : "0.0f"));
    auto comb_v = [&](const std::string &a, const std::string &b) {
      return (kind == "max") ? ("fmaxf(" + a + ", " + b + ")") : ((kind == "min") ? ("fminf(" + a + ", " + b + ")") : ((kind == "prod") ? ("(" + a + " * " + b + ")") : ("(" + a + " + " + b + ")")));
    };
    if (is_idx && x.dtype == ScalarDType::F32) {
      const int64_t RT = 4 * waves;
      std::string idx_init = (kind == "argmax") ? "-INFINITY" : "INFINITY";
      std::string cmp_op = (kind == "argmax") ? ">" : "<", cmp_s = (kind == "argmax") ? "(ov > bv || (ov == bv && oi < bi))" : "(ov < bv || (ov == bv && oi < bi))";
      body << "  if (wide_mode) {\n"
           << "    const int64_t inner4 = inner >> 2, ii4 = bx_i * 64 + (static_cast<int64_t>(threadIdx.x) & 63), s1 = " << waves << " * inner, s2 = s1 * 2, s3 = s1 * 3, R4 = R - " << (3 * waves) << ";\n"
           << "    const int32_t lid = static_cast<int32_t>(threadIdx.x) & 63, wid = static_cast<int32_t>(threadIdx.x) >> 6;\n"
           << "    const bool act = (ii4 < inner4); const float* __restrict__ xf = " << x.name << " + (ii4 << 2);\n";
      if (waves > 1) body << "    __shared__ float sv4_w[" << waves << "][64][4]; __shared__ int64_t si4_w[" << waves << "][64][4];\n";
      body << "    for (int64_t o = o0; __builtin_amdgcn_readfirstlane(static_cast<int>(o < outer)); o += o_step) {\n"
           << "      float bv0 = " << idx_init << ", bv1 = " << idx_init << ", bv2 = " << idx_init << ", bv3 = " << idx_init << "; int64_t bi0 = 0, bi1 = 0, bi2 = 0, bi3 = 0;\n"
           << "      if (act) { const float* __restrict__ xp = xf + o * R * inner; int64_t r = wid;\n"
           << "        for (; r < R4; r += " << (4 * waves) << ") { const float* p = xp + r * inner;\n"
           << "          rn_ufloat4 q0 = *reinterpret_cast<const rn_ufloat4*>(p), q1 = *reinterpret_cast<const rn_ufloat4*>(p + s1), q2 = *reinterpret_cast<const rn_ufloat4*>(p + s2), q3 = *reinterpret_cast<const rn_ufloat4*>(p + s3);\n"
           << "          int64_t r1 = r + " << waves << ", r2 = r + " << (2 * waves) << ", r3 = r + " << (3 * waves) << "; bool t;\n";
      auto upd_w = [&](const char *ch, const char *idx) {
        body << "          t = (q0." << ch << " " << cmp_op << " bv" << idx << "); bv" << idx << " = t ? q0." << ch << " : bv" << idx << "; bi" << idx << " = t ? r : bi" << idx << "; "
             << "t = (q1." << ch << " " << cmp_op << " bv" << idx << "); bv" << idx << " = t ? q1." << ch << " : bv" << idx << "; bi" << idx << " = t ? r1 : bi" << idx << "; "
             << "t = (q2." << ch << " " << cmp_op << " bv" << idx << "); bv" << idx << " = t ? q2." << ch << " : bv" << idx << "; bi" << idx << " = t ? r2 : bi" << idx << "; "
             << "t = (q3." << ch << " " << cmp_op << " bv" << idx << "); bv" << idx << " = t ? q3." << ch << " : bv" << idx << "; bi" << idx << " = t ? r3 : bi" << idx << ";\n";
      };
      upd_w("x", "0"); upd_w("y", "1"); upd_w("z", "2"); upd_w("w", "3");
      body << "        }\n        for (; r < R; r += " << waves << ") { rn_ufloat4 q0 = *reinterpret_cast<const rn_ufloat4*>(xp + r * inner); bool t;\n"
           << "          t = (q0.x " << cmp_op << " bv0); bv0 = t ? q0.x : bv0; bi0 = t ? r : bi0; t = (q0.y " << cmp_op << " bv1); bv1 = t ? q0.y : bv1; bi1 = t ? r : bi1;\n"
           << "          t = (q0.z " << cmp_op << " bv2); bv2 = t ? q0.z : bv2; bi2 = t ? r : bi2; t = (q0.w " << cmp_op << " bv3); bv3 = t ? q0.w : bv3; bi3 = t ? r : bi3; }\n"
           << "      }\n";
      if (waves > 1) {
        body << "      sv4_w[wid][lid][0]=bv0; sv4_w[wid][lid][1]=bv1; sv4_w[wid][lid][2]=bv2; sv4_w[wid][lid][3]=bv3;\n"
             << "      si4_w[wid][lid][0]=bi0; si4_w[wid][lid][1]=bi1; si4_w[wid][lid][2]=bi2; si4_w[wid][lid][3]=bi3;\n"
             << "      __syncthreads();\n      if (wid == 0 && act) {\n";
        for (int k = 0; k < 4; ++k) {
          std::string ks = std::to_string(k);
          body << "        { float bv = sv4_w[0][lid][" << ks << "]; int64_t bi = si4_w[0][lid][" << ks << "];\n"
               << "          for (int w = 1; w < " << waves << "; ++w) { float ov = sv4_w[w][lid][" << ks << "]; int64_t oi = si4_w[w][lid][" << ks << "]; bool tk = " << cmp_s << "; bv = tk ? ov : bv; bi = tk ? oi : bi; }\n"
               << "          " << out.name << "[o * inner + (ii4 << 2) + " << ks << "] = static_cast<" << ptr_ctype(out.dtype) << ">(bi); }\n";
        }
        body << "      }\n      if (__builtin_amdgcn_readfirstlane(static_cast<int>(o + o_step < outer))) __syncthreads();\n";
      } else {
        body << "      if (act) { int64_t ob = o * inner + (ii4 << 2); " << out.name << "[ob]=static_cast<" << ptr_ctype(out.dtype) << ">(bi0); " << out.name << "[ob+1]=static_cast<" << ptr_ctype(out.dtype) << ">(bi1); "
             << out.name << "[ob+2]=static_cast<" << ptr_ctype(out.dtype) << ">(bi2); " << out.name << "[ob+3]=static_cast<" << ptr_ctype(out.dtype) << ">(bi3); }\n";
      }
      body << "    }\n"
           << "    if (__builtin_amdgcn_readfirstlane(static_cast<int>((inner & 3) == 0 || bx_i != (inner4 >> 6)))) return;\n"
           << "    ii_base = (inner4 << 2);\n  } else if (__builtin_amdgcn_readfirstlane(static_cast<int>(inner >= 4))) {\n";
      body << "    const int64_t inner4 = inner >> 2, ii4 = bx_i * 16 + (threadIdx.x & 15), s1 = " << RT << " * inner, s2 = s1 * 2, s3 = s1 * 3, R4 = R - " << (3 * RT) << ";\n"
           << "    const int32_t cx = static_cast<int32_t>(threadIdx.x) & 15, rt = static_cast<int32_t>(threadIdx.x) >> 4, wid = static_cast<int32_t>(threadIdx.x) >> 6;\n"
           << "    const bool act = (ii4 < inner4); const float* __restrict__ xf = " << x.name << " + (ii4 << 2);\n";
      if (waves > 1) body << "    __shared__ float sv4[2][" << waves << "][16][4]; __shared__ int64_t si4[2][" << waves << "][16][4]; int buf = 0;\n";
      body << "    for (int64_t o = o0; o < outer; o += o_step) {\n"
           << "      float bv0 = " << idx_init << ", bv1 = " << idx_init << ", bv2 = " << idx_init << ", bv3 = " << idx_init << "; int64_t bi0 = 0, bi1 = 0, bi2 = 0, bi3 = 0;\n"
           << "      if (act) { const float* __restrict__ xp = xf + o * R * inner; int64_t r = rt;\n"
           << "        for (; r < R4; r += " << (4 * RT) << ") { const float* p = xp + r * inner;\n"
           << "          rn_ufloat4 q0 = *reinterpret_cast<const rn_ufloat4*>(p), q1 = *reinterpret_cast<const rn_ufloat4*>(p + s1), q2 = *reinterpret_cast<const rn_ufloat4*>(p + s2), q3 = *reinterpret_cast<const rn_ufloat4*>(p + s3);\n"
           << "          int64_t r1 = r + " << RT << ", r2 = r + " << (2 * RT) << ", r3 = r + " << (3 * RT) << "; bool t;\n";
      auto upd_lane = [&](const char *ch, const char *idx) {
        body << "          t = (q0." << ch << " " << cmp_op << " bv" << idx << "); bv" << idx << " = t ? q0." << ch << " : bv" << idx << "; bi" << idx << " = t ? r : bi" << idx << "; "
             << "t = (q1." << ch << " " << cmp_op << " bv" << idx << "); bv" << idx << " = t ? q1." << ch << " : bv" << idx << "; bi" << idx << " = t ? r1 : bi" << idx << "; "
             << "t = (q2." << ch << " " << cmp_op << " bv" << idx << "); bv" << idx << " = t ? q2." << ch << " : bv" << idx << "; bi" << idx << " = t ? r2 : bi" << idx << "; "
             << "t = (q3." << ch << " " << cmp_op << " bv" << idx << "); bv" << idx << " = t ? q3." << ch << " : bv" << idx << "; bi" << idx << " = t ? r3 : bi" << idx << ";\n";
      };
      upd_lane("x", "0"); upd_lane("y", "1"); upd_lane("z", "2"); upd_lane("w", "3");
      body << "        }\n        for (; r < R; r += " << RT << ") { rn_ufloat4 q0 = *reinterpret_cast<const rn_ufloat4*>(xp + r * inner); bool t;\n"
           << "          t = (q0.x " << cmp_op << " bv0); bv0 = t ? q0.x : bv0; bi0 = t ? r : bi0; t = (q0.y " << cmp_op << " bv1); bv1 = t ? q0.y : bv1; bi1 = t ? r : bi1;\n"
           << "          t = (q0.z " << cmp_op << " bv2); bv2 = t ? q0.z : bv2; bi2 = t ? r : bi2; t = (q0.w " << cmp_op << " bv3); bv3 = t ? q0.w : bv3; bi3 = t ? r : bi3; }\n"
           << "      }\n      for (int sh = 16; sh <= 32; sh <<= 1) {\n";
      for (int k = 0; k < 4; ++k) {
        std::string ks = std::to_string(k);
        body << "        { float ov = __shfl_xor(bv" << ks << ", sh, 64); uint32_t lo = __shfl_xor(static_cast<uint32_t>(static_cast<uint64_t>(bi" << ks << ") & 0xffffffffu), sh, 64), hi = __shfl_xor(static_cast<uint32_t>(static_cast<uint64_t>(bi" << ks << ") >> 32), sh, 64);\n"
             << "          int64_t oi = static_cast<int64_t>(static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32)); float bv = bv" << ks << "; int64_t bi = bi" << ks << "; bool tk = " << cmp_s << "; bv" << ks << " = tk ? ov : bv; bi" << ks << " = tk ? oi : bi; }\n";
      }
      body << "      }\n";
      if (waves > 1) {
        body << "      if ((threadIdx.x & 48) == 0) { sv4[buf][wid][cx][0]=bv0; sv4[buf][wid][cx][1]=bv1; sv4[buf][wid][cx][2]=bv2; sv4[buf][wid][cx][3]=bv3; si4[buf][wid][cx][0]=bi0; si4[buf][wid][cx][1]=bi1; si4[buf][wid][cx][2]=bi2; si4[buf][wid][cx][3]=bi3; }\n"
             << "      __syncthreads();\n      if (wid == 0 && (threadIdx.x & 48) == 0 && act) {\n";
        for (int k = 0; k < 4; ++k) {
          std::string ks = std::to_string(k);
          body << "        {\n"
               << "          float bv = sv4[buf][0][cx][" << ks << "]; int64_t bi = si4[buf][0][cx][" << ks << "];\n"
               << "          for (int w = 1; w < " << waves << "; ++w) { float ov = sv4[buf][w][cx][" << ks << "]; int64_t oi = si4[buf][w][cx][" << ks << "]; bool tk = " << cmp_s << "; bv = tk ? ov : bv; bi = tk ? oi : bi; }\n"
               << "          " << out.name << "[o * inner + (ii4 << 2) + " << ks << "] = static_cast<" << ptr_ctype(out.dtype) << ">(bi);\n"
               << "        }\n";
        }
        body << "      }\n      buf ^= 1;\n";
      } else {
        body << "      if (rt == 0 && act) { int64_t ob = o * inner + (ii4 << 2); " << out.name << "[ob]=static_cast<" << ptr_ctype(out.dtype) << ">(bi0); " << out.name << "[ob+1]=static_cast<" << ptr_ctype(out.dtype) << ">(bi1); "
             << out.name << "[ob+2]=static_cast<" << ptr_ctype(out.dtype) << ">(bi2); " << out.name << "[ob+3]=static_cast<" << ptr_ctype(out.dtype) << ">(bi3); }\n";
      }
      body << "    }\n"
           << "    if (__builtin_amdgcn_readfirstlane(static_cast<int>((inner & 3) == 0 || bx_i != (inner4 >> 4)))) return;\n"
           << "    ii_base = (inner4 << 2);\n  }\n";
    } else if (!is_idx && f4_static_ok({&x, &out}) && (!is_thr_lse || f4_static_ok({xn}))) {
      const int64_t RT = 4 * waves;
      auto comb4 = [&](const char *dst, const char *src, const std::string &mode) {
        auto c = [&](const char *d, const char *s) {
          if (mode == "max") return "fmaxf(" + std::string(d) + ", " + s + ")";
          if (mode == "sum") return "(" + std::string(d) + " + " + s + ")";
          return comb_v(d, s);
        };
        body << "      " << dst << ".x=" << c((std::string(dst)+".x").c_str(), (std::string(src)+".x").c_str()) << "; " << dst << ".y=" << c((std::string(dst)+".y").c_str(), (std::string(src)+".y").c_str())
             << "; " << dst << ".z=" << c((std::string(dst)+".z").c_str(), (std::string(src)+".z").c_str()) << "; " << dst << ".w=" << c((std::string(dst)+".w").c_str(), (std::string(src)+".w").c_str()) << ";\n";
      };
      auto emit_f4_r = [&](const char *vp, const std::string &iv4, const std::string &mode, bool do_exp) {
        body << "      float4 " << vp << "0=" << iv4 << ", " << vp << "1=" << iv4 << ", " << vp << "2=" << iv4 << ", " << vp << "3=" << iv4 << ";\n";
        if (is_thr_lse) {
          body << "      if (act) { const float* __restrict__ xp = xf + o * R * inner; const float* __restrict__ xnp = xnf + o * R * inner; int64_t r = rt;\n"
               << "        for (; r < R4; r += " << (4 * RT) << ") { const float* p = xp + r * inner; const float* pn = xnp + r * inner;\n"
               << "          rn_ufloat4 q0=rn_thr_f4(*reinterpret_cast<const rn_ufloat4*>(p), *reinterpret_cast<const rn_ufloat4*>(pn)),"
               << " q1=rn_thr_f4(*reinterpret_cast<const rn_ufloat4*>(p+s1), *reinterpret_cast<const rn_ufloat4*>(pn+s1)),"
               << " q2=rn_thr_f4(*reinterpret_cast<const rn_ufloat4*>(p+s2), *reinterpret_cast<const rn_ufloat4*>(pn+s2)),"
               << " q3=rn_thr_f4(*reinterpret_cast<const rn_ufloat4*>(p+s3), *reinterpret_cast<const rn_ufloat4*>(pn+s3));\n";
        } else {
          body << "      if (act) { const float* __restrict__ xp = xf + o * R * inner; int64_t r = rt;\n"
               << "        for (; r < R4; r += " << (4 * RT) << ") { const float* p = xp + r * inner;\n"
               << "          rn_ufloat4 q0=*reinterpret_cast<const rn_ufloat4*>(p), q1=*reinterpret_cast<const rn_ufloat4*>(p+s1), q2=*reinterpret_cast<const rn_ufloat4*>(p+s2), q3=*reinterpret_cast<const rn_ufloat4*>(p+s3);\n";
        }
        if (do_exp) {
          for (int k = 0; k < 4; ++k) {
            std::string dst = std::string(vp) + std::to_string(k), q = "q" + std::to_string(k);
            body << "          " << dst << ".x+=__expf(" << q << ".x-mx4.x); " << dst << ".y+=__expf(" << q << ".y-mx4.y); " << dst << ".z+=__expf(" << q << ".z-mx4.z); " << dst << ".w+=__expf(" << q << ".w-mx4.w);\n";
          }
        } else {
          comb4((std::string(vp) + "0").c_str(), "q0", mode); comb4((std::string(vp) + "1").c_str(), "q1", mode);
          comb4((std::string(vp) + "2").c_str(), "q2", mode); comb4((std::string(vp) + "3").c_str(), "q3", mode);
        }
        if (is_thr_lse)
          body << "        }\n        for (; r < R; r += " << RT << ") { rn_ufloat4 q0 = rn_thr_f4(*reinterpret_cast<const rn_ufloat4*>(xp + r * inner), *reinterpret_cast<const rn_ufloat4*>(xnp + r * inner));\n";
        else
          body << "        }\n        for (; r < R; r += " << RT << ") { rn_ufloat4 q0 = *reinterpret_cast<const rn_ufloat4*>(xp + r * inner);\n";
        if (do_exp) body << "          " << vp << "0.x+=__expf(q0.x-mx4.x); " << vp << "0.y+=__expf(q0.y-mx4.y); " << vp << "0.z+=__expf(q0.z-mx4.z); " << vp << "0.w+=__expf(q0.w-mx4.w);\n";
        else comb4((std::string(vp) + "0").c_str(), "q0", mode);
        body << "        }\n";
        comb4((std::string(vp) + "0").c_str(), (std::string(vp) + "1").c_str(), mode);
        comb4((std::string(vp) + "2").c_str(), (std::string(vp) + "3").c_str(), mode);
        comb4((std::string(vp) + "0").c_str(), (std::string(vp) + "2").c_str(), mode);
        body << "      }\n      for (int sh = 16; sh <= 32; sh <<= 1) { float4 u = make_float4(__shfl_xor(" << vp << "0.x,sh,64),__shfl_xor(" << vp << "0.y,sh,64),__shfl_xor(" << vp << "0.z,sh,64),__shfl_xor(" << vp << "0.w,sh,64));\n";
        comb4((std::string(vp) + "0").c_str(), "u", mode);
        body << "      }\n";
      };
      body << "  if (wide_mode) {\n"
           << "    const int64_t inner4 = inner >> 2, ii4 = bx_i * 64 + (static_cast<int64_t>(threadIdx.x) & 63), s1 = " << waves << " * inner, s2 = s1 * 2, s3 = s1 * 3, R4 = R - " << (3 * waves) << ";\n"
           << "    const int32_t lid = static_cast<int32_t>(threadIdx.x) & 63, wid = static_cast<int32_t>(threadIdx.x) >> 6; const bool act = (ii4 < inner4);\n"
           << "    const float* __restrict__ xf = " << x.name << " + (ii4 << 2); float* __restrict__ outf = " << out.name << " + (ii4 << 2);\n";
      if (is_thr_lse) body << "    const float* __restrict__ xnf = " << xn->name << " + (ii4 << 2);\n";
      if (waves > 1) body << "    __shared__ float4 lds4_w[" << waves << "][64];\n";
      if (!is_thr_lse) {
        auto emit_u1_pass = [&](const char *vp, const std::string &iv, const std::string &mode, bool do_exp) {
          auto stp = [&](const char *dst, const std::string &val) {
            if (mode == "max") return std::string(dst) + " = fmaxf(" + dst + ", " + val + ")";
            if (mode == "min") return std::string(dst) + " = fminf(" + dst + ", " + val + ")";
            if (mode == "prod") return std::string(dst) + " *= " + val;
            return std::string(dst) + " += " + val;
          };
          body << "        float " << vp << "0=" << iv << ", " << vp << "1=" << iv << ", " << vp << "2=" << iv << ", " << vp << "3=" << iv << ";\n"
               << "        { const float* __restrict__ p0 = " << x.name << " + o * R * inner + static_cast<int64_t>(wid) * inner;\n"
               << "          int64_t r = wid;\n"
               << "          for (; r < r2_lim; r += " << (2 * waves) << ", p0 += s2) {\n"
               << "            const float *p1 = p0 + s1;\n"
               << "            float q00 = p0[sc0], q01 = p0[sc1], q02 = p0[sc2], q03 = p0[sc3];\n"
               << "            float q10 = p1[sc0], q11 = p1[sc1], q12 = p1[sc2], q13 = p1[sc3];\n";
          if (do_exp) {
            body << "            " << vp << "0 += __expf(q00 - mx4.x) + __expf(q10 - mx4.x); "
                 << vp << "1 += __expf(q01 - mx4.y) + __expf(q11 - mx4.y);\n            "
                 << vp << "2 += __expf(q02 - mx4.z) + __expf(q12 - mx4.z); "
                 << vp << "3 += __expf(q03 - mx4.w) + __expf(q13 - mx4.w);\n";
          } else {
            body << "            " << stp((std::string(vp) + "0").c_str(), "q00") << "; " << stp((std::string(vp) + "1").c_str(), "q01") << "; "
                 << stp((std::string(vp) + "2").c_str(), "q02") << "; " << stp((std::string(vp) + "3").c_str(), "q03") << ";\n            "
                 << stp((std::string(vp) + "0").c_str(), "q10") << "; " << stp((std::string(vp) + "1").c_str(), "q11") << "; "
                 << stp((std::string(vp) + "2").c_str(), "q12") << "; " << stp((std::string(vp) + "3").c_str(), "q13") << ";\n";
          }
          body << "          }\n          for (; r < R; r += " << waves << ", p0 += s1) {\n"
               << "            float q00 = p0[sc0], q01 = p0[sc1], q02 = p0[sc2], q03 = p0[sc3];\n";
          if (do_exp) {
            body << "            " << vp << "0 += __expf(q00 - mx4.x); " << vp << "1 += __expf(q01 - mx4.y); "
                 << vp << "2 += __expf(q02 - mx4.z); " << vp << "3 += __expf(q03 - mx4.w);\n";
          } else {
            body << "            " << stp((std::string(vp) + "0").c_str(), "q00") << "; " << stp((std::string(vp) + "1").c_str(), "q01") << "; "
                 << stp((std::string(vp) + "2").c_str(), "q02") << "; " << stp((std::string(vp) + "3").c_str(), "q03") << ";\n";
          }
          body << "          }\n        }\n";
        };
        body << "    const bool aligned_f4 = __builtin_amdgcn_readfirstlane(static_cast<int>(((inner & 3) == 0) && ((reinterpret_cast<uintptr_t>(" << x.name << ") & 15) == 0) && ((reinterpret_cast<uintptr_t>(" << out.name << ") & 15) == 0)));\n"
             << "    if (!aligned_f4) {\n"
             << "      const int64_t col0 = bx_i * 256 + lid, col1 = col0 + 64, col2 = col0 + 128, col3 = col0 + 192;\n"
             << "      const bool a0_ok = (col0 < inner), a1_ok = (col1 < inner), a2_ok = (col2 < inner), a3_ok = (col3 < inner);\n"
             << "      const int64_t sc0 = a0_ok ? col0 : 0, sc1 = a1_ok ? col1 : 0, sc2 = a2_ok ? col2 : 0, sc3 = a3_ok ? col3 : 0;\n"
             << "      const int64_t r2_lim = R - " << waves << ";\n"
             << "      for (int64_t o = o0; __builtin_amdgcn_readfirstlane(static_cast<int>(o < outer)); o += o_step) {\n";
        if (is_lse) {
          emit_u1_pass("m", "-INFINITY", "max", false);
          if (waves > 1) {
            body << "        lds4_w[wid][lid] = make_float4(m0, m1, m2, m3); __syncthreads();\n"
                 << "        float4 mx4 = lds4_w[0][lid]; for (int w = 1; w < " << waves << "; ++w) { float4 u = lds4_w[w][lid];\n";
            comb4("mx4", "u", "max");
            body << "        } __syncthreads();\n";
          } else body << "        float4 mx4 = make_float4(m0, m1, m2, m3);\n";
          body << "        mx4 = make_float4(mx4.x>-INFINITY?mx4.x:0.0f, mx4.y>-INFINITY?mx4.y:0.0f, mx4.z>-INFINITY?mx4.z:0.0f, mx4.w>-INFINITY?mx4.w:0.0f);\n";
          emit_u1_pass("e", "0.0f", "sum", true);
          if (waves > 1) {
            body << "        lds4_w[wid][lid] = make_float4(e0, e1, e2, e3); __syncthreads();\n"
                 << "        if (wid == 0) { float4 s = lds4_w[0][lid]; for (int w = 1; w < " << waves << "; ++w) { float4 u = lds4_w[w][lid]; s.x+=u.x; s.y+=u.y; s.z+=u.z; s.w+=u.w; }\n";
          } else body << "        { float4 s = make_float4(e0, e1, e2, e3);\n";
          body << "          float* __restrict__ op = " << out.name << " + o * inner;\n"
               << "          if (a0_ok) op[col0] = mx4.x + logf(fmaxf(s.x, 1e-20f));\n"
               << "          if (a1_ok) op[col1] = mx4.y + logf(fmaxf(s.y, 1e-20f));\n"
               << "          if (a2_ok) op[col2] = mx4.z + logf(fmaxf(s.z, 1e-20f));\n"
               << "          if (a3_ok) op[col3] = mx4.w + logf(fmaxf(s.w, 1e-20f)); }\n";
        } else {
          std::string dm = do_mean ? (" / static_cast<float>(R)") : "";
          emit_u1_pass("a", init_v, kind, false);
          if (waves > 1) {
            body << "        lds4_w[wid][lid] = make_float4(a0, a1, a2, a3); __syncthreads();\n"
                 << "        if (wid == 0) { float4 r4 = lds4_w[0][lid]; for (int w = 1; w < " << waves << "; ++w) { float4 u = lds4_w[w][lid];\n";
            comb4("r4", "u", kind);
            body << "          }\n";
          } else body << "        { float4 r4 = make_float4(a0, a1, a2, a3);\n";
          body << "          float* __restrict__ op = " << out.name << " + o * inner;\n"
               << "          if (a0_ok) op[col0] = r4.x" << dm << ";\n"
               << "          if (a1_ok) op[col1] = r4.y" << dm << ";\n"
               << "          if (a2_ok) op[col2] = r4.z" << dm << ";\n"
               << "          if (a3_ok) op[col3] = r4.w" << dm << "; }\n";
        }
        body << (waves > 1 ? "        if (__builtin_amdgcn_readfirstlane(static_cast<int>(o + o_step < outer))) __syncthreads();\n" : "")
             << "      }\n      return;\n    }\n";
      }
      const char *vec_t = is_thr_lse ? "rn_ufloat4" : "float4";
      auto emit_w_r = [&](const char *vp, const std::string &iv4, const std::string &mode, bool do_exp) {
        body << "      float4 " << vp << "0=" << iv4 << ", " << vp << "1=" << iv4 << ", " << vp << "2=" << iv4 << ", " << vp << "3=" << iv4 << ";\n";
        if (is_thr_lse) {
          body << "      if (act) { const float* __restrict__ xp = xf + o * R * inner; const float* __restrict__ xnp = xnf + o * R * inner; int64_t r = wid;\n"
               << "        for (; r < R4; r += " << (4 * waves) << ") { const float* p = xp + r * inner; const float* pn = xnp + r * inner;\n"
               << "          rn_ufloat4 q0=rn_thr_f4(*reinterpret_cast<const rn_ufloat4*>(p), *reinterpret_cast<const rn_ufloat4*>(pn)),"
               << " q1=rn_thr_f4(*reinterpret_cast<const rn_ufloat4*>(p+s1), *reinterpret_cast<const rn_ufloat4*>(pn+s1)),"
               << " q2=rn_thr_f4(*reinterpret_cast<const rn_ufloat4*>(p+s2), *reinterpret_cast<const rn_ufloat4*>(pn+s2)),"
               << " q3=rn_thr_f4(*reinterpret_cast<const rn_ufloat4*>(p+s3), *reinterpret_cast<const rn_ufloat4*>(pn+s3));\n";
        } else {
          body << "      if (act) { const float* __restrict__ xp = xf + o * R * inner; int64_t r = wid;\n"
               << "        for (; r < R4; r += " << (4 * waves) << ") { const float* p = xp + r * inner;\n"
               << "          float4 q0=*reinterpret_cast<const float4*>(p), q1=*reinterpret_cast<const float4*>(p+s1), q2=*reinterpret_cast<const float4*>(p+s2), q3=*reinterpret_cast<const float4*>(p+s3);\n";
        }
        if (do_exp) {
          for (int k = 0; k < 4; ++k) {
            std::string dst = std::string(vp) + std::to_string(k), q = "q" + std::to_string(k);
            body << "          " << dst << ".x+=__expf(" << q << ".x-mx4.x); " << dst << ".y+=__expf(" << q << ".y-mx4.y); " << dst << ".z+=__expf(" << q << ".z-mx4.z); " << dst << ".w+=__expf(" << q << ".w-mx4.w);\n";
          }
        } else {
          comb4((std::string(vp) + "0").c_str(), "q0", mode); comb4((std::string(vp) + "1").c_str(), "q1", mode);
          comb4((std::string(vp) + "2").c_str(), "q2", mode); comb4((std::string(vp) + "3").c_str(), "q3", mode);
        }
        if (is_thr_lse)
          body << "        }\n        for (; r < R; r += " << waves << ") { rn_ufloat4 q0 = rn_thr_f4(*reinterpret_cast<const rn_ufloat4*>(xp + r * inner), *reinterpret_cast<const rn_ufloat4*>(xnp + r * inner));\n";
        else
          body << "        }\n        for (; r < R; r += " << waves << ") { float4 q0 = *reinterpret_cast<const float4*>(xp + r * inner);\n";
        if (do_exp) body << "          " << vp << "0.x+=__expf(q0.x-mx4.x); " << vp << "0.y+=__expf(q0.y-mx4.y); " << vp << "0.z+=__expf(q0.z-mx4.z); " << vp << "0.w+=__expf(q0.w-mx4.w);\n";
        else comb4((std::string(vp) + "0").c_str(), "q0", mode);
        body << "        }\n";
        comb4((std::string(vp) + "0").c_str(), (std::string(vp) + "1").c_str(), mode);
        comb4((std::string(vp) + "2").c_str(), (std::string(vp) + "3").c_str(), mode);
        comb4((std::string(vp) + "0").c_str(), (std::string(vp) + "2").c_str(), mode);
        body << "      }\n";
      };
      body << "    for (int64_t o = o0; __builtin_amdgcn_readfirstlane(static_cast<int>(o < outer)); o += o_step) {\n";
      if (is_lse) {
        emit_w_r("m", "make_float4(-INFINITY,-INFINITY,-INFINITY,-INFINITY)", "max", false);
        if (waves > 1) {
          body << "      lds4_w[wid][lid] = m0; __syncthreads(); float4 mx4 = lds4_w[0][lid]; for (int w = 1; w < " << waves << "; ++w) { float4 u = lds4_w[w][lid];\n";
          comb4("mx4", "u", "max");
          body << "      } __syncthreads();\n";
        } else body << "      float4 mx4 = m0;\n";
        body << "      mx4 = make_float4(mx4.x>-INFINITY?mx4.x:0.0f, mx4.y>-INFINITY?mx4.y:0.0f, mx4.z>-INFINITY?mx4.z:0.0f, mx4.w>-INFINITY?mx4.w:0.0f);\n";
        emit_w_r("e", "make_float4(0,0,0,0)", "sum", true);
        if (waves > 1) {
          body << "      lds4_w[wid][lid] = e0; __syncthreads();\n"
               << "      if (wid == 0 && act) { float4 s = lds4_w[0][lid]; for (int w = 1; w < " << waves << "; ++w) { float4 u = lds4_w[w][lid]; s.x+=u.x; s.y+=u.y; s.z+=u.z; s.w+=u.w; }\n";
        } else body << "      if (act) { float4 s = e0;\n";
        body << "        *reinterpret_cast<" << vec_t << "*>(outf + o * inner) = " << vec_t << "{mx4.x+logf(fmaxf(s.x,1e-20f)), mx4.y+logf(fmaxf(s.y,1e-20f)), mx4.z+logf(fmaxf(s.z,1e-20f)), mx4.w+logf(fmaxf(s.w,1e-20f))}; }\n";
      } else {
        std::string iv4 = "make_float4(" + init_v + "," + init_v + "," + init_v + "," + init_v + ")", dm = do_mean ? (" / static_cast<float>(R)") : "";
        emit_w_r("a", iv4, kind, false);
        if (waves > 1) {
          body << "      lds4_w[wid][lid] = a0; __syncthreads();\n"
               << "      if (wid == 0 && act) { float4 r4 = lds4_w[0][lid]; for (int w = 1; w < " << waves << "; ++w) { float4 u = lds4_w[w][lid];\n";
          comb4("r4", "u", kind);
          body << "        }\n";
        } else body << "      if (act) { float4 r4 = a0;\n";
        body << (do_mean ? std::string("        *reinterpret_cast<") + vec_t + "*>(outf + o * inner) = " + vec_t + "{r4.x" + dm + ", r4.y" + dm + ", r4.z" + dm + ", r4.w" + dm + "}; }\n"
                         : std::string("        *reinterpret_cast<") + vec_t + "*>(outf + o * inner) = " + vec_t + "{r4.x, r4.y, r4.z, r4.w}; }\n");
      }
      body << (waves > 1 ? "      if (__builtin_amdgcn_readfirstlane(static_cast<int>(o + o_step < outer))) __syncthreads();\n    }\n" : "    }\n")
           << "    if (__builtin_amdgcn_readfirstlane(static_cast<int>((inner & 3) == 0 || bx_i != (inner4 >> 6)))) return;\n"
           << "    ii_base = (inner4 << 2);\n  } else if (__builtin_amdgcn_readfirstlane(static_cast<int>(inner >= 4))) {\n"
           << "    const int64_t inner4 = inner >> 2, ii4 = bx_i * 16 + (threadIdx.x & 15), s1 = " << RT << " * inner, s2 = s1 * 2, s3 = s1 * 3, R4 = R - " << (3 * RT) << ";\n"
           << "    const int32_t cx = static_cast<int32_t>(threadIdx.x) & 15, rt = static_cast<int32_t>(threadIdx.x) >> 4, wid = static_cast<int32_t>(threadIdx.x) >> 6; const bool act = (ii4 < inner4);\n"
           << "    const float* __restrict__ xf = " << x.name << " + (ii4 << 2); float* __restrict__ outf = " << out.name << " + (ii4 << 2);\n";
      if (is_thr_lse) body << "    const float* __restrict__ xnf = " << xn->name << " + (ii4 << 2);\n";
      if (waves > 1) body << "    __shared__ float4 lds4[2][" << waves << "][16]; int buf = 0;\n";
      body << "    for (int64_t o = o0; __builtin_amdgcn_readfirstlane(static_cast<int>(o < outer)); o += o_step) {\n";
      if (is_lse) {
        emit_f4_r("m", "make_float4(-INFINITY,-INFINITY,-INFINITY,-INFINITY)", "max", false);
        if (waves > 1) {
          body << "      if ((threadIdx.x & 48) == 0) lds4[buf][wid][cx] = m0; __syncthreads();\n      float4 mx4 = lds4[buf][0][cx]; for (int w = 1; w < " << waves << "; ++w) { float4 u = lds4[buf][w][cx];\n";
          comb4("mx4", "u", "max");
          body << "      } buf ^= 1;\n";
        } else body << "      float4 mx4 = m0;\n";
        body << "      mx4 = make_float4(mx4.x>-INFINITY?mx4.x:0.0f, mx4.y>-INFINITY?mx4.y:0.0f, mx4.z>-INFINITY?mx4.z:0.0f, mx4.w>-INFINITY?mx4.w:0.0f);\n";
        emit_f4_r("e", "make_float4(0,0,0,0)", "sum", true);
        if (waves > 1) {
          body << "      if ((threadIdx.x & 48) == 0) lds4[buf][wid][cx] = e0; __syncthreads();\n"
               << "      if (wid == 0 && (threadIdx.x & 48) == 0 && act) { float4 s = lds4[buf][0][cx]; for (int w = 1; w < " << waves << "; ++w) { float4 u = lds4[buf][w][cx]; s.x+=u.x; s.y+=u.y; s.z+=u.z; s.w+=u.w; }\n";
        } else body << "      if (rt == 0 && act) { float4 s = e0;\n";
        body << "        *reinterpret_cast<rn_ufloat4*>(outf + o * inner) = rn_ufloat4{mx4.x+logf(fmaxf(s.x,1e-20f)), mx4.y+logf(fmaxf(s.y,1e-20f)), mx4.z+logf(fmaxf(s.z,1e-20f)), mx4.w+logf(fmaxf(s.w,1e-20f))}; }\n";
      } else {
        std::string iv4 = "make_float4(" + init_v + "," + init_v + "," + init_v + "," + init_v + ")", dm = do_mean ? (" / static_cast<float>(R)") : "";
        emit_f4_r("a", iv4, kind, false);
        if (waves > 1) {
          body << "      if ((threadIdx.x & 48) == 0) lds4[buf][wid][cx] = a0; __syncthreads();\n"
               << "      if (wid == 0 && (threadIdx.x & 48) == 0 && act) { float4 r4 = lds4[buf][0][cx]; for (int w = 1; w < " << waves << "; ++w) { float4 u = lds4[buf][w][cx];\n";
          comb4("r4", "u", kind);
          body << "        }\n";
        } else body << "      if (rt == 0 && act) { float4 r4 = a0;\n";
        body << (do_mean ? "        *reinterpret_cast<rn_ufloat4*>(outf + o * inner) = rn_ufloat4{r4.x" + dm + ", r4.y" + dm + ", r4.z" + dm + ", r4.w" + dm + "}; }\n"
                         : "        *reinterpret_cast<rn_ufloat4*>(outf + o * inner) = rn_ufloat4{r4.x, r4.y, r4.z, r4.w}; }\n");
      }
      body << (waves > 1 ? "      buf ^= 1;\n    }\n" : "    }\n")
           << "    if (__builtin_amdgcn_readfirstlane(static_cast<int>((inner & 3) == 0 || bx_i != (inner4 >> 4)))) return;\n"
           << "    ii_base = (inner4 << 2);\n  }\n";
    }

    body << "  const int32_t tx = static_cast<int32_t>(threadIdx.x) & 63, ty = static_cast<int32_t>(threadIdx.x) >> 6;\n"
         << "  const int64_t ii = ii_base + tx, s1 = " << waves << " * inner, s2 = s1 * 2, s3 = s1 * 3, R4 = R - " << (3 * waves) << "; const bool act = (ii < inner);\n";
    if (is_idx) {
      std::string cmps = (kind == "argmax") ? "(ov > bv || (ov == bv && oi < bi))" : "(ov < bv || (ov == bv && oi < bi))", cmp_op = (kind == "argmax") ? ">" : "<";
      if (waves > 1) body << "  __shared__ float sv[2][" << waves << "][64]; __shared__ int64_t si[2][" << waves << "][64]; int buf = 0;\n";
      body << "  for (int64_t o = o0; o < outer; o += o_step) {\n    float bv = " << (kind == "argmax" ? "-INFINITY" : "INFINITY") << "; int64_t bi = 0;\n"
           << "    if (act) { const " << ptr_ctype(x.dtype) << "* __restrict__ xp = " << x.name << " + o * R * inner + ii; int64_t r = ty;\n"
           << "      for (; r < R4; r += " << (4 * waves) << ") { const " << ptr_ctype(x.dtype) << "* p = xp + r * inner; float x0=" << emit_ld_base(x,"p","0") << ", x1=" << emit_ld_base(x,"p","s1") << ", x2=" << emit_ld_base(x,"p","s2") << ", x3=" << emit_ld_base(x,"p","s3") << ";\n"
           << "        bool t0=(x0" << cmp_op << "bv); bv=t0?x0:bv; bi=t0?r:bi; bool t1=(x1" << cmp_op << "bv); bv=t1?x1:bv; bi=t1?(r+" << waves << "):bi; bool t2=(x2" << cmp_op << "bv); bv=t2?x2:bv; bi=t2?(r+" << (2*waves) << "):bi; bool t3=(x3" << cmp_op << "bv); bv=t3?x3:bv; bi=t3?(r+" << (3*waves) << "):bi; }\n"
           << "      for (; r < R; r += " << waves << ") { float xv = " << emit_ld_base(x, "xp", "r * inner") << "; bool tk = (xv " << cmp_op << " bv); bv = tk ? xv : bv; bi = tk ? r : bi; } }\n";
      if (waves > 1)
        body << "    sv[buf][ty][tx] = bv; si[buf][ty][tx] = bi; __syncthreads();\n    if (ty == 0 && act) { bv = sv[buf][0][tx]; bi = si[buf][0][tx]; for (int w = 1; w < " << waves << "; ++w) { float ov = sv[buf][w][tx]; int64_t oi = si[buf][w][tx]; bool tk = " << cmps << "; bv = tk ? ov : bv; bi = tk ? oi : bi; }\n"
             << "      " << out.name << "[o * inner + ii] = static_cast<" << ptr_ctype(out.dtype) << ">(bi); }\n    buf ^= 1;\n  }\n";
      else body << "    if (act) " << out.name << "[o * inner + ii] = static_cast<" << ptr_ctype(out.dtype) << ">(bi);\n  }\n";
    } else if (is_lse) {
      if (waves > 1) body << "  __shared__ float sm[2][" << waves << "][64]; int buf = 0;\n";
      auto ld_sc = [&](const char *pn, const std::string &off) {
        if (is_thr_lse) {
          std::string pn_s(pn), pn2 = (pn_s == "p") ? "pn" : "xnp";
          return "rn_thr_f(" + emit_ld_base(x, pn, off) + ", " + emit_ld_base(*xn, pn2.c_str(), off) + ")";
        }
        return emit_ld_base(x, pn, off);
      };
      body << "  for (int64_t o = o0; __builtin_amdgcn_readfirstlane(static_cast<int>(o < outer)); o += o_step) {\n    const " << ptr_ctype(x.dtype) << "* __restrict__ xp = " << x.name << " + o * R * inner + ii;";
      if (is_thr_lse) body << " const " << ptr_ctype(xn->dtype) << "* __restrict__ xnp = " << xn->name << " + o * R * inner + ii;";
      body << " float m0=-INFINITY, m1=-INFINITY, m2=-INFINITY, m3=-INFINITY;\n"
           << "    if (act) { int64_t r = ty; for (; r < R4; r += " << (4 * waves) << ") { const " << ptr_ctype(x.dtype) << "* p = xp + r * inner;";
      if (is_thr_lse) body << " const " << ptr_ctype(xn->dtype) << "* pn = xnp + r * inner;";
      body << "\n        m0=fmaxf(m0," << ld_sc("p","0") << "); m1=fmaxf(m1," << ld_sc("p","s1") << "); m2=fmaxf(m2," << ld_sc("p","s2") << "); m3=fmaxf(m3," << ld_sc("p","s3") << "); }\n"
           << "      for (; r < R; r += " << waves << ") m0 = fmaxf(m0, " << ld_sc("xp", "r * inner") << "); m0 = fmaxf(fmaxf(m0, m1), fmaxf(m2, m3)); }\n";
      if (waves > 1) body << "    sm[buf][ty][tx] = m0; __syncthreads(); float mx = sm[buf][0][tx]; for (int w = 1; w < " << waves << "; ++w) mx = fmaxf(mx, sm[buf][w][tx]); buf ^= 1;\n";
      else body << "    float mx = m0;\n";
      body << "    mx = (mx > -INFINITY) ? mx : 0.0f; float e0=0.0f, e1=0.0f, e2=0.0f, e3=0.0f;\n"
           << "    if (act) { int64_t r = ty; for (; r < R4; r += " << (4 * waves) << ") { const " << ptr_ctype(x.dtype) << "* p = xp + r * inner;";
      if (is_thr_lse) body << " const " << ptr_ctype(xn->dtype) << "* pn = xnp + r * inner;";
      body << "\n        e0+=__expf(" << ld_sc("p","0") << "-mx); e1+=__expf(" << ld_sc("p","s1") << "-mx); e2+=__expf(" << ld_sc("p","s2") << "-mx); e3+=__expf(" << ld_sc("p","s3") << "-mx); }\n"
           << "      for (; r < R; r += " << waves << ") e0 += __expf(" << ld_sc("xp", "r * inner") << " - mx); e0 += e1 + e2 + e3; }\n";
      if (waves > 1) body << "    sm[buf][ty][tx] = e0; __syncthreads(); if (ty == 0 && act) { float s0 = sm[buf][0][tx]; for (int w = 1; w < " << waves << "; ++w) s0 += sm[buf][w][tx]; " << emit_st_f32(out, "o * inner + ii", "mx + logf(fmaxf(s0, 1e-20f))") << "; }\n    buf ^= 1;\n  }\n";
      else body << "    if (act) " << emit_st_f32(out, "o * inner + ii", "mx + logf(fmaxf(e0, 1e-20f))") << ";\n  }\n";
    } else {
      if (waves > 1) body << "  __shared__ float s2_lds[2][" << waves << "][64]; int buf = 0;\n";
      body << "  for (int64_t o = o0; o < outer; o += o_step) {\n    float a0=" << init_v << ", a1=" << init_v << ", a2=" << init_v << ", a3=" << init_v << ";\n"
           << "    if (act) { const " << ptr_ctype(x.dtype) << "* __restrict__ xp = " << x.name << " + o * R * inner + ii; int64_t r = ty;\n"
           << "      for (; r < R4; r += " << (4 * waves) << ") { const " << ptr_ctype(x.dtype) << "* p = xp + r * inner;\n"
           << "        a0=" << comb_v("a0",emit_ld_base(x,"p","0")) << "; a1=" << comb_v("a1",emit_ld_base(x,"p","s1")) << "; a2=" << comb_v("a2",emit_ld_base(x,"p","s2")) << "; a3=" << comb_v("a3",emit_ld_base(x,"p","s3")) << "; }\n"
           << "      for (; r < R; r += " << waves << ") a0 = " << comb_v("a0", emit_ld_base(x, "xp", "r * inner")) << "; a0 = " << comb_v(comb_v("a0", "a1"), comb_v("a2", "a3")) << "; }\n";
      if (waves > 1) body << "    s2_lds[buf][ty][tx] = a0; __syncthreads(); if (ty == 0 && act) { float r0 = s2_lds[buf][0][tx]; for (int w = 1; w < " << waves << "; ++w) r0 = " << comb_v("r0", "s2_lds[buf][w][tx]") << ";\n      " << emit_st_f32(out, "o * inner + ii", do_mean ? "r0 / static_cast<float>(R)" : "r0") << "; }\n    buf ^= 1;\n  }\n";
      else body << "    if (act) " << emit_st_f32(out, "o * inner + ii", do_mean ? "a0 / static_cast<float>(R)" : "a0") << ";\n  }\n";
    }
    return true;
  }

  bool emit_moe_aux(DictionaryAttr ma, TranslateResult &res) {
    auto k_attr = ma.getAs<StringAttr>("kind");
    if (!k_attr) return false;
    std::string kind = k_attr.getValue().str();
    int64_t block_ce = 2048;
    if (auto ce = entry->getAttrOfType<DictionaryAttr>("tenon.constexprs")) {
      for (const NamedAttribute &na : ce) {
        if (lo_ascii(na.getName().str()) == "block") {
          if (auto ia = mlir::dyn_cast<IntegerAttr>(na.getValue()))
            block_ce = std::max<int64_t>(8, ia.getInt());
        }
      }
    }

    if (kind == "route_sort") {
      if (args.size() < 7) return false;
      args[0].is_writable = false;
      args[1].is_writable = true;
      args[2].is_writable = true;
      args[3].is_writable = true;
      block_x = 256;
      vec4 = false;
      res.launch_spec.static_lds_bytes = 2064;
      const std::string &ti = args[0].name;
      const std::string &off = args[1].name;
      const std::string &st = args[2].name;
      const std::string &ip = args[3].name;
      const std::string m_tot = args[4].name + "_arg";
      const std::string n_exp = args[5].name + "_arg";
      const std::string topk = args[6].name + "_arg";
      body << "  const int tid = static_cast<int>(threadIdx.x);\n"
           << "  const int M_tot = static_cast<int>(" << m_tot << ");\n"
           << "  const int E_raw = static_cast<int>(" << n_exp << ");\n"
           << "  const int E = (E_raw < 0) ? 0 : ((E_raw > 256) ? 256 : E_raw);\n"
           << "  const int K_top = (" << topk << " > 0) ? static_cast<int>(" << topk << ") : 1;\n"
           << "  __shared__ int32_t s_cnt[256];\n"
           << "  __shared__ int32_t s_off[256];\n"
           << "  __shared__ int32_t s_wave[4];\n"
           << "  s_cnt[tid] = 0;\n"
           << "  s_off[tid] = 0;\n"
           << "  __syncthreads();\n"
           << "  for (int i = tid; i < M_tot; i += 256) {\n"
           << "    int32_t e = static_cast<int32_t>(" << ti << "[i]);\n"
           << "    if (e >= 0 && e < E) atomicAdd(&s_cnt[e], 1);\n"
           << "  }\n"
           << "  __syncthreads();\n"
           << "  int32_t val = (tid < E) ? s_cnt[tid] : 0;\n"
           << "  int32_t wsum = val;\n"
           << "  const int lane = tid & 63;\n"
           << "  const int wid = tid >> 6;\n"
           << "  #pragma unroll\n"
           << "  for (int d = 1; d < 64; d <<= 1) {\n"
           << "    int32_t nbr = __shfl_up(wsum, d, 64);\n"
           << "    if (lane >= d) wsum += nbr;\n"
           << "  }\n"
           << "  if (lane == 63) s_wave[wid] = wsum;\n"
           << "  __syncthreads();\n"
           << "  int32_t wave_base = 0;\n"
           << "  for (int w = 0; w < wid; ++w) wave_base += s_wave[w];\n"
           << "  int32_t exc = (wsum - val) + wave_base;\n"
           << "  s_off[tid] = exc;\n"
           << "  if (tid < E) " << off << "[tid] = exc;\n"
           << "  if (tid == 0) " << off << "[E] = s_wave[0] + s_wave[1] + s_wave[2] + s_wave[3];\n"
           << "  __syncthreads();\n"
           << "  for (int i = tid; i < M_tot; i += 256) {\n"
           << "    int32_t e = static_cast<int32_t>(" << ti << "[i]);\n"
           << "    if (e >= 0 && e < E) {\n"
           << "      int32_t pos = atomicAdd(&s_off[e], 1);\n"
           << "      int32_t tok = (K_top == 1) ? i : ((K_top == 2) ? (i >> 1) : (i / K_top));\n"
           << "      " << st << "[pos] = static_cast<" << ptr_ctype(args[2].dtype) << ">(tok);\n"
           << "      " << ip << "[i] = static_cast<" << ptr_ctype(args[3].dtype) << ">(pos);\n"
           << "    }\n"
           << "  }\n";
      return true;
    }

    if (kind == "gather_vec") {
      if (args.size() < 4) return false;
      args[0].is_writable = false;
      args[1].is_writable = false;
      args[2].is_writable = true;
      block_x = 256;
      vec4 = true;
      res.launch_spec.static_lds_bytes = 0;
      const std::string &xp = args[0].name;
      const std::string &stp = args[1].name;
      const std::string &outp = args[2].name;
      const std::string h_sc = args[3].name + "_arg";
      const std::string et = ptr_ctype(args[0].dtype);
      const int32_t eb = sdt_bytes(args[0].dtype);
      const int32_t per_u4 = (eb > 0 && 16 % eb == 0) ? (16 / eb) : 1;
      const int32_t sh_u4 = (per_u4 == 8) ? 3 : ((per_u4 == 4) ? 2 : 0);
      body << "  const int64_t row = static_cast<int64_t>(blockIdx.x);\n"
           << "  const int64_t col_blk = static_cast<int64_t>(blockIdx.y) * " << block_ce << "LL;\n"
           << "  const int64_t H64 = static_cast<int64_t>(" << h_sc << ");\n"
           << "  const int64_t tok = static_cast<int64_t>(" << stp << "[row]);\n"
           << "  const int64_t rem = H64 - col_blk;\n"
           << "  const int64_t n_valid = (rem < " << block_ce << "LL) ? rem : " << block_ce << "LL;\n"
           << "  if (n_valid <= 0) return;\n"
           << "  const " << et << "* __restrict__ src = " << xp << " + tok * H64 + col_blk;\n"
           << "  " << et << "* __restrict__ dst = " << outp << " + row * H64 + col_blk;\n";
      if (per_u4 >= 4) {
        body << "  const bool vec_ok = ((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15) == 0 && (n_valid & " << (per_u4 - 1) << ") == 0;\n"
             << "  if (vec_ok) {\n"
             << "    const int n_vec = static_cast<int>(n_valid >> " << sh_u4 << ");\n"
             << "    for (int v = static_cast<int>(threadIdx.x); v < n_vec; v += 256) {\n"
             << "      *reinterpret_cast<uint4*>(dst + (static_cast<int64_t>(v) << " << sh_u4 << ")) = *reinterpret_cast<const uint4*>(src + (static_cast<int64_t>(v) << " << sh_u4 << "));\n"
             << "    }\n"
             << "  } else {\n"
             << "    for (int64_t c = static_cast<int64_t>(threadIdx.x); c < n_valid; c += 256) dst[c] = src[c];\n"
             << "  }\n";
      } else {
        body << "  for (int64_t c = static_cast<int64_t>(threadIdx.x); c < n_valid; c += 256) dst[c] = src[c];\n";
      }
      return true;
    }

    if (kind == "combine_k2_vec" || kind == "combine_k8_vec" || kind == "combine_generic_vec") {
      if (args.size() < 5) return false;
      if (kind == "combine_generic_vec" && args.size() < 6) return false;
      args[0].is_writable = false;
      args[1].is_writable = false;
      args[2].is_writable = false;
      args[3].is_writable = true;
      block_x = 256;
      vec4 = true;
      res.launch_spec.static_lds_bytes = 0;
      const std::string &ysp = args[0].name;
      const std::string &ipp = args[1].name;
      const std::string &wp = args[2].name;
      const std::string &outp = args[3].name;
      const std::string h_sc = args[4].name + "_arg";
      const std::string tk_expr = (kind == "combine_k2_vec") ? "2" : ((kind == "combine_k8_vec") ? "8" : ("static_cast<int>(" + args[5].name + "_arg)"));
      const bool is_bf16 = (args[0].dtype == ScalarDType::BF16);
      const bool is_f16 = (args[0].dtype == ScalarDType::F16);
      const std::string et = ptr_ctype(args[0].dtype);

      if (is_f16) {
        helpers << "static __device__ __forceinline__ float moe_u16_to_f32(uint16_t u) { _Float16 h; __builtin_memcpy(&h, &u, 2); return static_cast<float>(h); }\n"
                << "static __device__ __forceinline__ uint16_t moe_f32_to_u16(float f) { _Float16 h = static_cast<_Float16>(f); uint16_t u; __builtin_memcpy(&u, &h, 2); return u; }\n";
      } else if (is_bf16) {
        helpers << "static __device__ __forceinline__ float moe_u16_to_f32(uint16_t u) { return bf16_to_f32(u); }\n"
                << "static __device__ __forceinline__ uint16_t moe_f32_to_u16(float f) { return f32_to_bf16(f); }\n";
      }

      body << "  const int64_t tok = static_cast<int64_t>(blockIdx.x);\n"
           << "  const int64_t col_blk = static_cast<int64_t>(blockIdx.y) * " << block_ce << "LL;\n"
           << "  const int64_t H64 = static_cast<int64_t>(" << h_sc << ");\n"
           << "  const int64_t rem = H64 - col_blk;\n"
           << "  const int64_t n_valid = (rem < " << block_ce << "LL) ? rem : " << block_ce << "LL;\n"
           << "  if (n_valid <= 0) return;\n"
           << "  const int tk = " << tk_expr << ";\n"
           << "  " << et << "* __restrict__ dst = " << outp << " + tok * H64 + col_blk;\n";

      if (kind == "combine_k2_vec" && (is_f16 || is_bf16)) {
        body << "  const int64_t p0 = static_cast<int64_t>(" << ipp << "[tok * 2 + 0]);\n"
             << "  const int64_t p1 = static_cast<int64_t>(" << ipp << "[tok * 2 + 1]);\n"
             << "  const float w0 = static_cast<float>(" << wp << "[tok * 2 + 0]);\n"
             << "  const float w1 = static_cast<float>(" << wp << "[tok * 2 + 1]);\n"
             << "  const " << et << "* __restrict__ s0 = " << ysp << " + p0 * H64 + col_blk;\n"
             << "  const " << et << "* __restrict__ s1 = " << ysp << " + p1 * H64 + col_blk;\n"
             << "  const bool vec_ok = ((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(s0) | reinterpret_cast<uintptr_t>(s1)) & 15) == 0 && (n_valid & 7) == 0;\n"
             << "  if (vec_ok) {\n"
             << "    const int n_vec = static_cast<int>(n_valid >> 3);\n"
             << "    for (int v = static_cast<int>(threadIdx.x); v < n_vec; v += 256) {\n"
             << "      const int64_t vo = static_cast<int64_t>(v) << 3;\n"
             << "      uint4 u0 = *reinterpret_cast<const uint4*>(s0 + vo);\n"
             << "      uint4 u1 = *reinterpret_cast<const uint4*>(s1 + vo);\n"
             << "      uint16_t a0[8], a1[8], ao[8];\n"
             << "      __builtin_memcpy(a0, &u0, 16); __builtin_memcpy(a1, &u1, 16);\n"
             << "      #pragma unroll\n"
             << "      for (int k = 0; k < 8; ++k) ao[k] = moe_f32_to_u16(moe_u16_to_f32(a0[k]) * w0 + moe_u16_to_f32(a1[k]) * w1);\n"
             << "      uint4 uo; __builtin_memcpy(&uo, ao, 16);\n"
             << "      *reinterpret_cast<uint4*>(dst + vo) = uo;\n"
             << "    }\n"
             << "  } else {\n"
             << "    for (int64_t c = static_cast<int64_t>(threadIdx.x); c < n_valid; c += 256) {\n"
             << "      float f0 = " << emit_ld_base(args[0], "s0", "c") << ";\n"
             << "      float f1 = " << emit_ld_base(args[0], "s1", "c") << ";\n"
             << "      float acc = f0 * w0 + f1 * w1;\n"
             << "      " << (is_bf16 ? "dst[c] = f32_to_bf16(acc);" : "dst[c] = static_cast<_Float16>(acc);") << "\n"
             << "    }\n"
             << "  }\n";
      } else if (is_f16 || is_bf16) {
        body << "  const bool vec_ok = ((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(" << ysp << ")) & 15) == 0 && ((H64 | col_blk | n_valid) & 7) == 0 && (tk <= 16);\n"
             << "  if (vec_ok && tk == 4) {\n"
             << "    const int64_t p0 = static_cast<int64_t>(" << ipp << "[tok * 4 + 0]);\n"
             << "    const int64_t p1 = static_cast<int64_t>(" << ipp << "[tok * 4 + 1]);\n"
             << "    const int64_t p2 = static_cast<int64_t>(" << ipp << "[tok * 4 + 2]);\n"
             << "    const int64_t p3 = static_cast<int64_t>(" << ipp << "[tok * 4 + 3]);\n"
             << "    const float w0 = static_cast<float>(" << wp << "[tok * 4 + 0]);\n"
             << "    const float w1 = static_cast<float>(" << wp << "[tok * 4 + 1]);\n"
             << "    const float w2 = static_cast<float>(" << wp << "[tok * 4 + 2]);\n"
             << "    const float w3 = static_cast<float>(" << wp << "[tok * 4 + 3]);\n"
             << "    const " << et << "* __restrict__ s0 = " << ysp << " + p0 * H64 + col_blk;\n"
             << "    const " << et << "* __restrict__ s1 = " << ysp << " + p1 * H64 + col_blk;\n"
             << "    const " << et << "* __restrict__ s2 = " << ysp << " + p2 * H64 + col_blk;\n"
             << "    const " << et << "* __restrict__ s3 = " << ysp << " + p3 * H64 + col_blk;\n"
             << "    const int n_vec = static_cast<int>(n_valid >> 3);\n"
             << "    for (int v = static_cast<int>(threadIdx.x); v < n_vec; v += 256) {\n"
             << "      const int64_t vo = static_cast<int64_t>(v) << 3;\n"
             << "      uint4 u0 = *reinterpret_cast<const uint4*>(s0 + vo);\n"
             << "      uint4 u1 = *reinterpret_cast<const uint4*>(s1 + vo);\n"
             << "      uint4 u2 = *reinterpret_cast<const uint4*>(s2 + vo);\n"
             << "      uint4 u3 = *reinterpret_cast<const uint4*>(s3 + vo);\n"
             << "      uint16_t a0[8], a1[8], a2[8], a3[8], ao[8];\n"
             << "      __builtin_memcpy(a0, &u0, 16); __builtin_memcpy(a1, &u1, 16);\n"
             << "      __builtin_memcpy(a2, &u2, 16); __builtin_memcpy(a3, &u3, 16);\n"
             << "      #pragma unroll\n"
             << "      for (int k = 0; k < 8; ++k) {\n"
             << "        float s = moe_u16_to_f32(a0[k]) * w0 + moe_u16_to_f32(a1[k]) * w1\n"
             << "                + moe_u16_to_f32(a2[k]) * w2 + moe_u16_to_f32(a3[k]) * w3;\n"
             << "        ao[k] = moe_f32_to_u16(s);\n"
             << "      }\n"
             << "      uint4 uo; __builtin_memcpy(&uo, ao, 16);\n"
             << "      *reinterpret_cast<uint4*>(dst + vo) = uo;\n"
             << "    }\n"
             << "  } else if (vec_ok) {\n"
             << "    int64_t pj[16]; float wj[16];\n"
             << "    for (int j = 0; j < tk; ++j) {\n"
             << "      pj[j] = static_cast<int64_t>(" << ipp << "[tok * tk + j]);\n"
             << "      wj[j] = static_cast<float>(" << wp << "[tok * tk + j]);\n"
             << "    }\n"
             << "    const int n_vec = static_cast<int>(n_valid >> 3);\n"
             << "    for (int v = static_cast<int>(threadIdx.x); v < n_vec; v += 256) {\n"
             << "      const int64_t vo = (static_cast<int64_t>(v) << 3) + col_blk;\n"
             << "      float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};\n"
             << "      for (int j = 0; j < tk; ++j) {\n"
             << "        uint4 uv = *reinterpret_cast<const uint4*>(" << ysp << " + pj[j] * H64 + vo);\n"
             << "        uint16_t av[8]; __builtin_memcpy(av, &uv, 16);\n"
             << "        const float w_cur = wj[j];\n"
             << "        #pragma unroll\n"
             << "        for (int k = 0; k < 8; ++k) acc[k] += moe_u16_to_f32(av[k]) * w_cur;\n"
             << "      }\n"
             << "      uint16_t ao[8];\n"
             << "      #pragma unroll\n"
             << "      for (int k = 0; k < 8; ++k) ao[k] = moe_f32_to_u16(acc[k]);\n"
             << "      uint4 uo; __builtin_memcpy(&uo, ao, 16);\n"
             << "      *reinterpret_cast<uint4*>(dst + (static_cast<int64_t>(v) << 3)) = uo;\n"
             << "    }\n"
             << "  } else {\n"
             << "    for (int64_t c = static_cast<int64_t>(threadIdx.x); c < n_valid; c += 256) {\n"
             << "      float acc = 0.0f;\n"
             << "      for (int j = 0; j < tk; ++j) {\n"
             << "        int64_t pj = static_cast<int64_t>(" << ipp << "[tok * tk + j]);\n"
             << "        float wj = static_cast<float>(" << wp << "[tok * tk + j]);\n"
             << "        acc += " << emit_ld_base(args[0], ysp, "pj * H64 + col_blk + c") << " * wj;\n"
             << "      }\n"
             << "      " << (is_bf16 ? "dst[c] = f32_to_bf16(acc);" : "dst[c] = static_cast<_Float16>(acc);") << "\n"
             << "    }\n"
             << "  }\n";
      } else {
        body << "  for (int64_t c = static_cast<int64_t>(threadIdx.x); c < n_valid; c += 256) {\n"
             << "    float acc = 0.0f;\n"
             << "    for (int j = 0; j < tk; ++j) {\n"
             << "      int64_t pj = static_cast<int64_t>(" << ipp << "[tok * tk + j]);\n"
             << "      float wj = static_cast<float>(" << wp << "[tok * tk + j]);\n"
             << "      acc += " << emit_ld_base(args[0], ysp, "pj * H64 + col_blk + c") << " * wj;\n"
             << "    }\n"
             << "    dst[c] = static_cast<" << et << ">(acc);\n"
             << "  }\n";
      }
      return true;
    }

    return false;
  }

  bool try_run(TranslateResult &res) {
    bool matched = false, ok = false;
    if (auto ma = entry->getAttrOfType<DictionaryAttr>("tenon.moe_aux")) { matched = true; backend_path = "hip_moe_aux"; ok = emit_moe_aux(ma, res); }
    else if (auto ra = entry->getAttrOfType<DictionaryAttr>("tenon.reduce_axis")) { matched = true; backend_path = "hip_reduce_axis"; ok = emit_reduce_axis(ra); }
    if (!matched) {
      entry.walk([&](Operation *op) {
        if (matched) return;
        if (auto os = mlir::dyn_cast<thl::OnlineSoftmaxOp>(op)) { matched = true; backend_path = "hip_online_softmax"; ok = emit_online_softmax(os); }
        else if (auto wn = mlir::dyn_cast<thl::WelfordNormOp>(op)) { matched = true; backend_path = "hip_welford_norm"; ok = emit_welford_norm(wn); }
        else if (auto pl = mlir::dyn_cast<thl::PoolOp>(op)) { matched = true; backend_path = "hip_pool"; ok = emit_pool(pl); }
        else if (auto rs = mlir::dyn_cast<thl::RowScanOp>(op)) { matched = true; backend_path = "hip_row_scan"; ok = emit_row_scan(rs); }
        else if (auto fl = mlir::dyn_cast<thl::FusedLossOp>(op)) { matched = true; backend_path = "hip_fused_loss"; ok = emit_fused_loss(fl); }
      });
    }
    if (!matched) return false;
    res.launch_spec.kernel_name = entry.getName().str(); res.launch_spec.mlir_bridge_active = true;
    res.launch_spec.target_arch = std::string(spec.arch_name); res.launch_spec.block_x = static_cast<int32_t>(block_x);
    res.launch_spec.block_y = 1; res.launch_spec.block_z = 1; res.launch_spec.vec_width = vec4 ? 4 : 1;
    res.launch_spec.backend_path = backend_path; res.backend_path = backend_path;
    if (auto rn = entry->getAttrOfType<DictionaryAttr>("amd.kb_rn_schedule"))
      if (auto lb = rn.getAs<IntegerAttr>("lds_bytes")) res.launch_spec.static_lds_bytes = static_cast<int32_t>(lb.getInt());
    if (!ok) { res.ok = false; res.error = "Unsupported ReduceNorm/Pool/Scan/Loss op shape"; return true; }
    std::ostringstream sig;
    for (size_t i = 0; i < args.size(); ++i) {
      const ArgInfo &a = args[i];
      ParamSlot slot; slot.name = a.name; slot.is_pointer = a.is_ptr; slot.is_writable = a.is_writable; slot.dtype = a.dtype; slot.align_bytes = a.align;
      res.launch_spec.params.push_back(std::move(slot));
      if (i > 0) sig << ", ";
      if (a.is_ptr) sig << (a.is_writable ? "" : "const ") << ptr_ctype(a.dtype) << "* __restrict__ " << a.name;
      else sig << scalar_arg_ctype(a.dtype) << " " << a.name << "_arg";
    }
    std::ostringstream src;
    src << hip_kernel_preamble(AmdModuleIR{}, spec)
        << "\nstruct __attribute__((packed, aligned(4))) rn_ufloat4 { float x, y, z, w; };\n"
        << "using rn_f32x4 = float __attribute__((ext_vector_type(4)));\n"
        << "static __device__ __forceinline__ void rn_st_nt_f4(float *p, float4 v) {\n"
        << "  __builtin_nontemporal_store((rn_f32x4){v.x, v.y, v.z, v.w}, reinterpret_cast<rn_f32x4*>(p));\n"
        << "}\n"
        << "static __device__ __forceinline__ void rn_st_nt_cond_f4(float *p, float4 v, bool nt) {\n"
        << "  if (nt) rn_st_nt_f4(p, v); else *reinterpret_cast<float4*>(p) = v;\n"
        << "}\n"
        << helpers.str() << "\n"
        << "extern \"C\" __global__ __launch_bounds__(" << block_x << ") void " << res.launch_spec.kernel_name << "(" << sig.str() << ") {\n" << body.str() << "}\n";
    res.hip_source = src.str(); res.ok = true; return true;
  }
};
} // namespace

std::optional<TranslateResult>
try_translate_reduce_norm_func(mlir::func::FuncOp entry, const AmdTargetSpec &spec, const CompileOptions &opts) {
  TranslateResult res; RnTranslator tr(entry, spec, opts);
  if (!tr.try_run(res)) return std::nullopt;
  return res;
}
} // namespace tenon::amd::detail
#endif // TENON_AMD_HAS_MLIR
