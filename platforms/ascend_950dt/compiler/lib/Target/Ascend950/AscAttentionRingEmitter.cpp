#include "AscAttentionRingEmitter.hpp"
#include "tenon-ascend950/Ascend950Passes.h"
#include "tenon-ascend950/PassTelemetry.h"

#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "llvm/ADT/SmallVector.h"

#include <algorithm>
#include <sstream>
#include <string>

using namespace mlir;
using namespace mlir::tenon::ascend950;

namespace tenon::ascend950 {
namespace {

int64_t gI64(DictionaryAttr d, StringRef k, int64_t def = 0) { return (d && d.getAs<IntegerAttr>(k)) ? d.getAs<IntegerAttr>(k).getInt() : def; }
double gF64(DictionaryAttr d, StringRef k, double def = 0.0) {
  if (!d) return def;
  if (auto f = d.getAs<FloatAttr>(k)) return f.getValueAsDouble();
  return d.getAs<IntegerAttr>(k) ? static_cast<double>(d.getAs<IntegerAttr>(k).getInt()) : def;
}
bool gBool(DictionaryAttr d, StringRef k, bool def = false) {
  if (!d) return def;
  if (auto b = d.getAs<BoolAttr>(k)) return b.getValue();
  return d.getAs<IntegerAttr>(k) ? (d.getAs<IntegerAttr>(k).getInt() != 0) : def;
}
StringRef gStr(DictionaryAttr d, StringRef k, StringRef def = "") { return (d && d.getAs<StringAttr>(k)) ? d.getAs<StringAttr>(k).getValue() : def; }

struct KParam { std::string name, cType; bool isMem = false; };
llvm::SmallVector<KParam> getParams(func::FuncOp fn) {
  llvm::SmallVector<KParam> out; int m = 0, s = 0;
  for (Type ty : fn.getArgumentTypes()) {
    if (isa<MemRefType, RankedTensorType>(ty)) out.push_back({"buf_" + std::to_string(m++), mlirElemToAscType(ty), true});
    else out.push_back({"arg_" + std::to_string(s++), ty.isF32() ? "float" : (ty.isInteger(64) ? "int64_t" : "int32_t"), false});
  }
  return out;
}
std::string buildSig(const char *qual, const std::string &fnName, const llvm::SmallVectorImpl<KParam> &params) {
  std::ostringstream os; os << "extern \"C\" __global__ " << qual << " void " << fnName << "(";
  for (size_t i = 0; i < params.size(); ++i) {
    if (i > 0) os << ", ";
    os << (params[i].isMem ? ("__gm__ " + params[i].cType + "* " + params[i].name) : (params[i].cType + " " + params[i].name));
  }
  if (!params.empty()) os << ", ";
  os << "int32_t total_rows)"; return os.str();
}
EmitterResult finishRes(std::string asc, JsonObj &meta, const char *fam, const char *path, const char *br, const char *rsn) {
  EmitterResult r; r.ok = true; r.asc_source = std::move(asc); r.meta_json = meta.finish();
  r.op_family = fam; r.backend_path = path; r.decision_branch = br; r.reason = rsn;
  r.features_json = std::string("{\"ring_kind\":\"") + br + "\"}"; return r;
}

constexpr const char *kPreamble = R"ASC(
#include "c_api/asc_simd.h"
#include "simt_api/asc_bf16.h"
#include "simt_api/asc_fp16.h"
  namespace phylon_attn { inline constexpr uint32_t kL0HalfBytes = 32768u; inline constexpr uint64_t kIntraStride = 16ull;
  __aicore__ inline void sync_notify(pipe_t s, pipe_t d, uint8_t id) { asc_sync_notify(s, d, static_cast<event_t>(id)); }
  __aicore__ inline void sync_wait(pipe_t s, pipe_t d, uint8_t id) { asc_sync_wait(s, d, static_cast<event_t>(id)); } __aicore__ inline void intra_arrive(pipe_t p, uint64_t id) { asc_sync_intra_arrive(p, id); }
  __aicore__ inline void intra_wait(pipe_t p, uint64_t id) { asc_sync_intra_wait(p, id); } __aicore__ inline void aic_sig_both(pipe_t p, uint64_t id) { asc_sync_intra_arrive(p, id); asc_sync_intra_arrive(p, id + kIntraStride); }
  __aicore__ inline void aic_wait_both(pipe_t p, uint64_t id) { asc_sync_intra_wait(p, id); asc_sync_intra_wait(p, id + kIntraStride); }
  template <typename T> __aicore__ inline void gm2l1_nd2nz(__cbuf__ T* dst, __gm__ T* src, uint16_t rows, uint32_t cols, uint64_t stride, asc_load_l2_cache_mode l2) {
  asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(((rows + 15u) / 16u) * 16u), 0); asc_copy_gm2l1_nd2nz(dst, src, stride * sizeof(T), l2, rows, cols, 0, false); }
  template <typename T> __aicore__ inline void gm2l1_nd2nz_strided(__cbuf__ T* dst, __gm__ T* src, uint16_t rows, uint32_t cols, uint64_t stride, uint16_t c0s, asc_load_l2_cache_mode l2) {
  asc_set_gm2l1_nz_para(1, 1, c0s, 0); asc_copy_gm2l1_nd2nz(dst, src, stride * sizeof(T), l2, rows, cols, 0, false); }
  template <typename T> __aicore__ inline void gm2l1_dn2nz(__cbuf__ T* dst, __gm__ T* src, uint32_t rows_seq, uint16_t cols_d, uint64_t stride, asc_load_l2_cache_mode l2) {
  asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(((cols_d + 15u) / 16u) * 16u), 0); asc_copy_gm2l1_dn2nz(dst, src, stride * sizeof(T), l2, cols_d, rows_seq, 0, false); }
  template <int ROWS, int D, typename T> __aicore__ inline void load_nd_padded(__cbuf__ T* dst, __gm__ T* base, int64_t row0, int32_t lim, uint64_t stride, asc_load_l2_cache_mode l2) {
  int64_t off = row0 * static_cast<int64_t>(stride); int32_t v = lim - static_cast<int32_t>(row0); if (v >= ROWS) { gm2l1_nd2nz(dst, base + off, ROWS, D, stride, l2); return; }
  if (v > 0) gm2l1_nd2nz_strided(dst, base + off, static_cast<uint16_t>(v), D, stride, ROWS, l2);
  const int32_t max_c = (lim >= 16) ? (lim & ~15) : (lim > 0 ? lim : 1);
  for (int32_t r16 = ((v > 0 ? v : 0) + 15) & ~15; r16 < ROWS; ) { const int32_t ch = (ROWS - r16 < max_c) ? (ROWS - r16) : max_c;
  gm2l1_nd2nz_strided(dst + r16 * static_cast<int32_t>(32u / sizeof(T)), base, static_cast<uint16_t>(ch), D, stride, ROWS, l2); r16 += (ch + 15) & ~15; } }
  template <int ROWS, int D, typename T> __aicore__ inline void load_dn_padded(__cbuf__ T* dst, __gm__ T* base, int64_t row0, int32_t lim, uint64_t stride, asc_load_l2_cache_mode l2) {
  int64_t off = row0 * static_cast<int64_t>(stride); int32_t v = lim - static_cast<int32_t>(row0); if (v >= ROWS) { gm2l1_dn2nz(dst, base + off, ROWS, D, stride, l2); return; }
  if (v > 0) gm2l1_dn2nz(dst, base + off, static_cast<uint32_t>(v), D, stride, l2);
  const int32_t max_c = (lim >= 16) ? (lim & ~15) : (lim > 0 ? lim : 1);
  for (int32_t r16 = ((v > 0 ? v : 0) + 15) & ~15; r16 < ROWS; ) { const int32_t ch = (ROWS - r16 < max_c) ? (ROWS - r16) : max_c;
  gm2l1_dn2nz(dst + r16 * D, base, static_cast<uint32_t>(ch), D, stride, l2); r16 += (ch + 15) & ~15; } }
  template <int M, int K, int N, int K_SUB, typename InT> __aicore__ inline void gemm_nt_l1(__cc__ float* dst, __cbuf__ InT* la, __cbuf__ InT* lb, bool clear, uint8_t lkb, asc_unit_flag_mode uf) {
  constexpr int kSub = K / K_SUB; constexpr int kMA = M / 16; constexpr int kMB = N / 16; constexpr int kKS = K_SUB / static_cast<int>(32u / sizeof(InT)); constexpr int kHalf = static_cast<int>(kL0HalfBytes / sizeof(InT));
  __ca__ InT* l0a_b = reinterpret_cast<__ca__ InT*>(0); __cb__ InT* l0b_b = reinterpret_cast<__cb__ InT*>(0);
#pragma unroll
  for (int sk = 0; sk < kSub; ++sk) { const int sl = sk & 1; const uint8_t mid = static_cast<uint8_t>(lkb + sl); __ca__ InT* l0a = l0a_b + sl * kHalf; __cb__ InT* l0b = l0b_b + sl * kHalf; asc_lock(PIPE_MTE1, mid, ASC_LOCK_BLOCK);
  asc_copy_l12l0a(l0a, la, 0, static_cast<uint16_t>(sk * kKS), static_cast<uint8_t>(kMA), static_cast<uint8_t>(kKS), static_cast<int16_t>(kMA), static_cast<uint16_t>(kMA));
  asc_copy_l12l0b(l0b, lb, 0, static_cast<uint16_t>(sk * kKS), static_cast<uint8_t>(kMB), static_cast<uint8_t>(kKS), static_cast<int16_t>(kMB), static_cast<uint16_t>(kMB));
  asc_unlock(PIPE_MTE1, mid, ASC_LOCK_BLOCK); asc_lock(PIPE_M, mid, ASC_LOCK_BLOCK); asc_unit_flag_mode suf = (uf == asc_unit_flag_mode::ENABLE_UPDATE && sk + 1 < kSub) ? asc_unit_flag_mode::ENABLE_KEEP : uf;
  asc_mmad(dst, l0a, l0b, static_cast<uint16_t>(M), static_cast<uint16_t>(K_SUB), static_cast<uint16_t>(N), suf, true, false, clear && (sk == 0)); asc_unlock(PIPE_M, mid, ASC_LOCK_BLOCK); } }
  __aicore__ inline void l0c2ub_f32(__ubuf__ float* dst, __cc__ float* src, uint16_t m, uint16_t n, uint32_t dstr, uint16_t srows, asc_dual_dst_mode dm, asc_unit_flag_mode uf, bool nz2nd) {
  asc_set_l0c_copy_nz_para(1, 0, 0); asc_copy_l0c2ub(dst, src, n, m, dstr, srows, 0, dm, uf, QuantMode_t::NoQuant, asc_relu_pre_mode::NONE, false, nz2nd, false, false); }
  template <typename T> __aicore__ inline void gm2ub_1d(__ubuf__ T* dst, __gm__ T* src, uint32_t elems) { asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(dst), reinterpret_cast<__gm__ uint8_t*>(src), static_cast<uint32_t>(elems * sizeof(T))); }
  template <typename T> __aicore__ inline void ub2gm_1d(__gm__ T* dst, __ubuf__ T* src, uint32_t elems, asc_store_l2_cache_mode l2) { asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(dst), reinterpret_cast<__ubuf__ uint8_t*>(src), 1, static_cast<uint32_t>(elems * sizeof(T)), l2, 0, 0); }
  template <typename T> __aicore__ inline void ub2gm_2d(__gm__ T* dst, __ubuf__ T* src, uint32_t rows, uint32_t cols, uint64_t dstr, uint32_t sstr, asc_store_l2_cache_mode l2) { asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(dst), reinterpret_cast<__ubuf__ uint8_t*>(src), rows, static_cast<uint32_t>(cols * sizeof(T)), l2, dstr * sizeof(T), static_cast<uint32_t>(sstr * sizeof(T))); }
  template <int HALF_Q, int D, typename T> __aicore__ inline void store_o_tile(__gm__ T* o_head, __ubuf__ T* ub_o, int32_t row0, int32_t lim, uint64_t stride) {
  int32_t v = lim - row0; if (v <= 0) return; int64_t off = static_cast<int64_t>(row0) * static_cast<int64_t>(stride);
  if (v >= HALF_Q && stride == static_cast<uint64_t>(D)) ub2gm_1d(o_head + off, ub_o, HALF_Q * D, asc_store_l2_cache_mode::NOTALLOC_CLEAN);
  else ub2gm_2d(o_head + off, ub_o, static_cast<uint32_t>(v < HALF_Q ? v : HALF_Q), D, stride, D, asc_store_l2_cache_mode::NOTALLOC_CLEAN); }
  __simd_callee__ inline void store_f16x(__ubuf__ bfloat16_t* dst, vector_float src, vector_bool m) {
  vector_bfloat16_t v = asc_float2bfloat16_rn(src, m, ASC_POSITION_EVEN); asc_storealign_pack(reinterpret_cast<__ubuf__ uint32_t*>(dst), reinterpret_cast<vector_uint32_t>(v), m);
  } __simd_callee__ inline void store_f16x(__ubuf__ half* dst, vector_float src, vector_bool m) {
  vector_half v = asc_float2half_rn(src, m, ASC_POSITION_EVEN); asc_storealign_pack(reinterpret_cast<__ubuf__ uint32_t*>(dst), reinterpret_cast<vector_uint32_t>(v), m);
  } __simd_callee__ inline void store_f16x(__ubuf__ float* dst, vector_float src, vector_bool m) { asc_storealign(dst, src, m);
  } __aicore__ inline void init_idx_tables(__ubuf__ int32_t* ub_cmr, __ubuf__ int32_t* ub_col, __ubuf__ float* ub_colf) {
  for (int rr = 0; rr < 4; ++rr) for (int c = 0; c < 16; ++c) { ub_cmr[rr * 16 + c] = c - rr; ub_col[rr * 16 + c] = c; if (ub_colf) ub_colf[rr * 16 + c] = static_cast<float>(c); } asc_sync_pipe(PIPE_S); }
  template <int D, bool IS_FIRST> __simd_vf__ inline void o_upd_prebrc_vf(__ubuf__ float* __restrict__ ub_o, __ubuf__ float* __restrict__ ub_pv, __ubuf__ float* __restrict__ ub_ar) {
  uint32_t m64 = 64; vector_bool mask64 = asc_update_mask_b32(m64); if constexpr (IS_FIRST) {
  for (int32_t v = 0; v < D; v += 4) { asc_storealign(ub_o + (v+0)*64, asc_loadalign(ub_pv + (v+0)*64), mask64); asc_storealign(ub_o + (v+1)*64, asc_loadalign(ub_pv + (v+1)*64), mask64); asc_storealign(ub_o + (v+2)*64, asc_loadalign(ub_pv + (v+2)*64), mask64); asc_storealign(ub_o + (v+3)*64, asc_loadalign(ub_pv + (v+3)*64), mask64); }
  } else { for (int32_t r = 0; r < 64; r += 2) { vector_float a0 = asc_loadalign_brc_elem(ub_ar + (r+0)*16), a1 = asc_loadalign_brc_elem(ub_ar + (r+1)*16);
  for (int32_t d = 0; d < D; d += 64) { asc_storealign(ub_o + (r+0)*D + d, asc_fma(asc_loadalign(ub_o + (r+0)*D + d), a0, asc_loadalign(ub_pv + (r+0)*D + d), mask64), mask64); asc_storealign(ub_o + (r+1)*D + d, asc_fma(asc_loadalign(ub_o + (r+1)*D + d), a1, asc_loadalign(ub_pv + (r+1)*D + d), mask64), mask64); }
  } } }
  template <int D, typename OutT, bool IS_FIRST, bool WRITE_LSE = false> __simd_vf__ inline void o_fused_fin_vf(__ubuf__ OutT* __restrict__ ub_out, __ubuf__ float* __restrict__ ub_o, __ubuf__ float* __restrict__ ub_pv, __ubuf__ float* __restrict__ ub_l, __ubuf__ float* __restrict__ ub_a, __ubuf__ float* __restrict__ ub_ir, __ubuf__ float* __restrict__ ub_air, __ubuf__ float* __restrict__ ub_m = nullptr, __ubuf__ float* __restrict__ ub_lse = nullptr) {
  uint32_t m64 = 64, m8 = 8; vector_bool mask64 = asc_update_mask_b32(m64), mask8 = asc_update_mask_b32(m8); vector_float vone = asc_duplicate_scalar(1.0f); (void)ub_m; (void)ub_lse;
  for (int32_t rg = 0; rg < 16; ++rg) {
  vector_float vl_s = asc_max_scalar(asc_loadalign(ub_l + rg * 8), 1.0e-20f, mask8);
  if constexpr (WRITE_LSE) { vector_float vln = vl_s; asc_ln(vln, vln, mask8); asc_storealign(ub_lse + rg * 8, asc_add(asc_loadalign(ub_m + rg * 8), vln, mask8), mask8); }
  vector_float inv = asc_div(vone, vl_s, mask8); asc_storealign(ub_l + rg * 8, inv, mask8);
  if constexpr (!IS_FIRST) asc_storealign(ub_a + rg * 8, asc_mul(asc_loadalign(ub_a + rg * 8), inv, mask8), mask8); } asc_mem_bar(VST_VLD);
  if constexpr (WRITE_LSE) { vector_float lse64, lsed; asc_deintlv(lse64, lsed, asc_loadalign(ub_lse), asc_loadalign(ub_lse + 64)); asc_storealign(ub_lse, lse64, mask64); }
  for (int32_t rg = 0; rg < 16; ++rg) { asc_storealign(ub_ir + rg * 64, asc_loadalign_brc_elem2datablock(ub_l + rg * 8), mask64); if constexpr (!IS_FIRST) asc_storealign(ub_air + rg * 64, asc_loadalign_brc_elem2datablock(ub_a + rg * 8), mask64); }
  asc_mem_bar(VST_VLD); for (int32_t r = 0; r < 64; r += 2) { vector_float i0 = asc_loadalign_brc_elem(ub_ir + (r+0)*16), i1 = asc_loadalign_brc_elem(ub_ir + (r+1)*16); if constexpr (IS_FIRST) {
  for (int32_t d = 0; d < D; d += 64) { store_f16x(ub_out + (r+0)*D + d, asc_mul(asc_loadalign(ub_pv + (r+0)*D + d), i0, mask64), mask64); store_f16x(ub_out + (r+1)*D + d, asc_mul(asc_loadalign(ub_pv + (r+1)*D + d), i1, mask64), mask64); }
  } else { vector_float a0 = asc_loadalign_brc_elem(ub_air + (r+0)*16), a1 = asc_loadalign_brc_elem(ub_air + (r+1)*16);
  for (int32_t d = 0; d < D; d += 64) { store_f16x(ub_out + (r+0)*D + d, asc_fma(asc_loadalign(ub_o + (r+0)*D + d), a0, asc_mul(asc_loadalign(ub_pv + (r+0)*D + d), i0, mask64), mask64), mask64); store_f16x(ub_out + (r+1)*D + d, asc_fma(asc_loadalign(ub_o + (r+1)*D + d), a1, asc_mul(asc_loadalign(ub_pv + (r+1)*D + d), i1, mask64), mask64), mask64); }
  } } }
  template <typename InT, bool IS_FIRST, int32_t VBLKS = 4> __simd_vf__ inline void sm256_p1_vf(__ubuf__ float* __restrict__ ub_s, __ubuf__ InT* __restrict__ ub_ph, __ubuf__ float* __restrict__ ub_m, __ubuf__ float* __restrict__ ub_l, __ubuf__ float* __restrict__ ub_a, __ubuf__ float* __restrict__ ub_ar, float scale) {
  constexpr int32_t VCB = VBLKS * 4; uint32_t m64 = 64, m8 = 8, m4 = 4; vector_bool mask64 = asc_update_mask_b32(m64), mask8 = asc_update_mask_b32(m8), mask4 = asc_update_mask_b32(m4); vector_float vzero = asc_duplicate_scalar(0.0f);
  for (int32_t rg = 0; rg < 16; ++rg) { const int32_t r = rg * 64;
  vector_float m0 = asc_max(asc_loadalign(ub_s + 0*1024 + r), asc_loadalign(ub_s + 1*1024 + r), mask64), m1 = asc_max(asc_loadalign(ub_s + 2*1024 + r), asc_loadalign(ub_s + 3*1024 + r), mask64);
  if constexpr (VCB >= 8) { m0 = asc_max(m0, asc_max(asc_loadalign(ub_s + 4*1024 + r), asc_loadalign(ub_s + 5*1024 + r), mask64), mask64); m1 = asc_max(m1, asc_max(asc_loadalign(ub_s + 6*1024 + r), asc_loadalign(ub_s + 7*1024 + r), mask64), mask64); }
  if constexpr (VCB >= 12) { m0 = asc_max(m0, asc_max(asc_loadalign(ub_s + 8*1024 + r), asc_loadalign(ub_s + 9*1024 + r), mask64), mask64); m1 = asc_max(m1, asc_max(asc_loadalign(ub_s + 10*1024 + r), asc_loadalign(ub_s + 11*1024 + r), mask64), mask64); }
  if constexpr (VCB >= 16) { m0 = asc_max(m0, asc_max(asc_loadalign(ub_s + 12*1024 + r), asc_loadalign(ub_s + 13*1024 + r), mask64), mask64); m1 = asc_max(m1, asc_max(asc_loadalign(ub_s + 14*1024 + r), asc_loadalign(ub_s + 15*1024 + r), mask64), mask64); }
  vector_float dmax = asc_reduce_max_datablock(asc_max(m0, m1, mask64), mask64), lo, hi, vm4, vm8, d0; asc_deintlv(lo, hi, dmax, dmax); vm4 = asc_mul_scalar(asc_max(lo, hi, mask4), scale, mask4); asc_intlv(vm8, d0, vm4, vm4);
  if constexpr (IS_FIRST) asc_storealign(ub_m + rg * 8, vm8, mask8);
  else { vector_float vo = asc_loadalign(ub_m + rg * 8), vn = asc_max(vo, vm8, mask8); asc_storealign(ub_m + rg * 8, vn, mask8); asc_storealign(ub_a + rg * 8, asc_exp_sub(vo, vn, mask8), mask8); }
  } asc_mem_bar(VST_VLD); for (int32_t rg = 0; rg < 16; ++rg) { const int32_t r = rg * 64; vector_float vmb = asc_loadalign_brc_elem2datablock(ub_m + rg * 8), s0 = vzero, s1 = vzero;
  if constexpr (!IS_FIRST) asc_storealign(ub_ar + rg * 64, asc_loadalign_brc_elem2datablock(ub_a + rg * 8), mask64);
#pragma unroll
  for (int c = 0; c < (VCB < 8 ? VCB : 8); c += 2) {
  vector_float p0 = asc_exp_sub(asc_mul_scalar(asc_loadalign(ub_s + (c+0)*1024 + r), scale, mask64), vmb, mask64); store_f16x(ub_ph + (c+0)*1024 + r, p0, mask64); s0 = asc_add(s0, p0, mask64);
  vector_float p1 = asc_exp_sub(asc_mul_scalar(asc_loadalign(ub_s + (c+1)*1024 + r), scale, mask64), vmb, mask64); store_f16x(ub_ph + (c+1)*1024 + r, p1, mask64); s1 = asc_add(s1, p1, mask64);
  } if constexpr (VCB < 8) { for (int c = VCB; c < 8; ++c) store_f16x(ub_ph + c*1024 + r, vzero, mask64); }
  vector_float vl4 = asc_pair_reduce_sum(asc_reduce_sum_datablock(asc_add(s0, s1, mask64), mask64), mask8), vl8, d1; asc_intlv(vl8, d1, vl4, vl4); if constexpr (IS_FIRST) asc_storealign(ub_l + rg * 8, vl8, mask8);
  else asc_storealign(ub_l + rg * 8, asc_fma(asc_loadalign(ub_l + rg * 8), asc_loadalign(ub_a + rg * 8), vl8, mask8), mask8); } }
  template <typename InT, int32_t VBLKS = 4> __simd_vf__ inline void sm256_p2_vf(__ubuf__ float* __restrict__ ub_s, __ubuf__ InT* __restrict__ ub_ph, __ubuf__ float* __restrict__ ub_m, __ubuf__ float* __restrict__ ub_l, float scale) {
  constexpr int32_t VCB = VBLKS * 4; uint32_t m64 = 64, m8 = 8; vector_bool mask64 = asc_update_mask_b32(m64), mask8 = asc_update_mask_b32(m8); vector_float vzero = asc_duplicate_scalar(0.0f);
  if constexpr (VCB <= 8) { __ubuf__ float* pf = reinterpret_cast<__ubuf__ float*>(ub_ph); for (int32_t i = 0; i < 64; ++i) asc_storealign(pf + i * 64, vzero, mask64); return; } for (int32_t rg = 0; rg < 16; ++rg) {
  const int32_t r = rg * 64; vector_float vmb = asc_loadalign_brc_elem2datablock(ub_m + rg * 8), s0 = vzero, s1 = vzero;
#pragma unroll
  for (int c = 8; c < VCB; c += 2) { vector_float p0 = asc_exp_sub(asc_mul_scalar(asc_loadalign(ub_s + (c+0)*1024 + r), scale, mask64), vmb, mask64); store_f16x(ub_ph + (c-8)*1024 + r, p0, mask64); s0 = asc_add(s0, p0, mask64);
  vector_float p1 = asc_exp_sub(asc_mul_scalar(asc_loadalign(ub_s + (c+1)*1024 + r), scale, mask64), vmb, mask64); store_f16x(ub_ph + (c-7)*1024 + r, p1, mask64); s1 = asc_add(s1, p1, mask64);
  } if constexpr (VCB < 16) { for (int c = VCB - 8; c < 8; ++c) store_f16x(ub_ph + c*1024 + r, vzero, mask64); } vector_float vl4 = asc_pair_reduce_sum(asc_reduce_sum_datablock(asc_add(s0, s1, mask64), mask64), mask8), vl8, d1;
  asc_intlv(vl8, d1, vl4, vl4); asc_storealign(ub_l + rg * 8, asc_add(asc_loadalign(ub_l + rg * 8), vl8, mask8), mask8); } }
  template <typename InT, bool IS_FIRST, bool CAUSAL, bool SCORE_MOD, bool HAS_CAP> __simd_vf__ inline void gen_mask256_p1_vf(__ubuf__ float* __restrict__ ub_s, __ubuf__ InT* __restrict__ ub_ph0, __ubuf__ float* __restrict__ ub_m, __ubuf__ float* __restrict__ ub_l, __ubuf__ float* __restrict__ ub_a, __ubuf__ float* __restrict__ ub_ar, __ubuf__ int32_t* __restrict__ ub_cmr, __ubuf__ int32_t* __restrict__ ub_col, float s_eff, float two_cap, float slope, int32_t rel_q, int32_t win, int32_t vcols) {
  uint32_t m64 = 64, m8 = 8, m4 = 4; vector_bool mask64 = asc_update_mask_b32(m64), mask8 = asc_update_mask_b32(m8), mask4 = asc_update_mask_b32(m4);
  vector_float vneg = asc_duplicate_scalar(-1.0e30f), vzero = asc_duplicate_scalar(0.0f), v2c = asc_duplicate_scalar(two_cap);
  vector_int32_t vcmr = asc_loadalign(ub_cmr), vcol = asc_loadalign(ub_col); for (int32_t rg = 0; rg < 16; ++rg) {
  const int32_t r = rg * 64, row0 = rel_q + rg * 4; vector_float vmax = asc_duplicate_scalar(-1.0e20f); for (int32_t cb = 0; cb < 16; ++cb) { vector_float raw = asc_loadalign(ub_s + cb * 1024 + r), vs;
  if constexpr (SCORE_MOD && HAS_CAP) { vector_float z = asc_min_scalar(asc_max_scalar(asc_mul_scalar(raw, s_eff, mask64), -20.0f, mask64), 20.0f, mask64); vs = asc_div(v2c, asc_add_scalar(asc_exp(z, mask64), 1.0f, mask64), mask64); }
  else { vs = asc_mul_scalar(raw, s_eff, mask64); } vector_int32_t vcr = asc_add_scalar(vcmr, cb * 16 - row0, mask64); if constexpr (SCORE_MOD) vs = asc_add(vs, asc_mul_scalar(asc_int322float_rn(vcr, mask64), slope, mask64), mask64);
  if (vcols < 256) vs = asc_select(vs, vneg, asc_lt_scalar(vcol, vcols - cb * 16, mask64)); if constexpr (CAUSAL || SCORE_MOD) vs = asc_select(vs, vneg, asc_le_scalar(vcr, 0, mask64));
  if constexpr (SCORE_MOD) vs = asc_select(vs, vneg, asc_gt_scalar(vcr, -win, mask64)); asc_storealign(ub_s + cb * 1024 + r, vs, mask64); vmax = asc_max(vmax, vs, mask64); }
  vector_float dmax = asc_reduce_max_datablock(vmax, mask64), lo, hi, vm4, vm8, d0; asc_deintlv(lo, hi, dmax, dmax); vm4 = asc_max(lo, hi, mask4); asc_intlv(vm8, d0, vm4, vm4);
  if constexpr (IS_FIRST) asc_storealign(ub_m + rg * 8, vm8, mask8);
  else { vector_float vo = asc_loadalign(ub_m + rg * 8), vn = asc_max(vo, vm8, mask8); asc_storealign(ub_m + rg * 8, vn, mask8); asc_storealign(ub_a + rg * 8, asc_exp_sub(vo, vn, mask8), mask8); }
  } asc_mem_bar(VST_VLD); for (int32_t rg = 0; rg < 16; ++rg) { const int32_t r = rg * 64; vector_float vmb = asc_loadalign_brc_elem2datablock(ub_m + rg * 8), vsum = vzero;
  if constexpr (!IS_FIRST) asc_storealign(ub_ar + rg * 64, asc_loadalign_brc_elem2datablock(ub_a + rg * 8), mask64);
  for (int32_t cb = 0; cb < 8; ++cb) { vector_float xs = asc_loadalign(ub_s + cb * 1024 + r); vector_float vp = asc_select(asc_exp_sub(xs, vmb, mask64), vzero, asc_gt_scalar(xs, -1.0e25f, mask64)); store_f16x(ub_ph0 + cb * 1024 + r, vp, mask64); vsum = asc_add(vsum, vp, mask64); }
  vector_float vl4 = asc_pair_reduce_sum(asc_reduce_sum_datablock(vsum, mask64), mask8), vl8, d1; asc_intlv(vl8, d1, vl4, vl4); if constexpr (IS_FIRST) asc_storealign(ub_l + rg * 8, vl8, mask8);
  else asc_storealign(ub_l + rg * 8, asc_fma(asc_loadalign(ub_l + rg * 8), asc_loadalign(ub_a + rg * 8), vl8, mask8), mask8); } }
  template <typename InT> __simd_vf__ inline void gen_mask256_p2_vf(__ubuf__ float* __restrict__ ub_s, __ubuf__ InT* __restrict__ ub_ph1, __ubuf__ float* __restrict__ ub_m, __ubuf__ float* __restrict__ ub_l) {
  uint32_t m64 = 64, m8 = 8; vector_bool mask64 = asc_update_mask_b32(m64), mask8 = asc_update_mask_b32(m8); vector_float vzero = asc_duplicate_scalar(0.0f);
  for (int32_t rg = 0; rg < 16; ++rg) { const int32_t r = rg * 64; vector_float vmb = asc_loadalign_brc_elem2datablock(ub_m + rg * 8), vsum = vzero;
  for (int32_t cb = 8; cb < 16; ++cb) { vector_float xs = asc_loadalign(ub_s + cb * 1024 + r); vector_float vp = asc_select(asc_exp_sub(xs, vmb, mask64), vzero, asc_gt_scalar(xs, -1.0e25f, mask64)); store_f16x(ub_ph1 + (cb - 8) * 1024 + r, vp, mask64); vsum = asc_add(vsum, vp, mask64); }
  vector_float vl4 = asc_pair_reduce_sum(asc_reduce_sum_datablock(vsum, mask64), mask8), vl8, d1; asc_intlv(vl8, d1, vl4, vl4); asc_storealign(ub_l + rg * 8, asc_add(asc_loadalign(ub_l + rg * 8), vl8, mask8), mask8); } }
} using namespace phylon_attn;
)ASC";

constexpr const char *kDepth2Helpers = R"ASC(
  template <typename InT, bool IS_FIRST, int QQ> __simd_vf__ inline void fa2_diag4_p1_vf(__ubuf__ float* __restrict__ ub_s, __ubuf__ InT* __restrict__ ub_ph0, __ubuf__ float* __restrict__ ub_m, __ubuf__ float* __restrict__ ub_l, __ubuf__ float* __restrict__ ub_a, __ubuf__ float* __restrict__ ub_ar, __ubuf__ int32_t* __restrict__ ub_cmr, float scale, int32_t q_base) {
  constexpr int FE = QQ * 4; uint32_t m64 = 64, m8 = 8, m4 = 4; vector_bool mask64 = asc_update_mask_b32(m64), mask8 = asc_update_mask_b32(m8), mask4 = asc_update_mask_b32(m4);
  vector_float vneg = asc_duplicate_scalar(-1.0e20f), vzero = asc_duplicate_scalar(0.0f); vector_int32_t vcmr = asc_loadalign(ub_cmr);
  for (int32_t rg = 0; rg < 16; ++rg) { const int32_t r = rg * 64, row0 = q_base + rg * 4; vector_float vmax = vneg;
#pragma unroll
  for (int cb = 0; cb < FE; ++cb) vmax = asc_max(vmax, asc_loadalign(ub_s + cb*1024 + r), mask64);
#pragma unroll
  for (int cb = FE; cb < FE + 4; ++cb) vmax = asc_max(vmax, asc_select(asc_loadalign(ub_s + cb*1024 + r), vneg, asc_le_scalar(vcmr, row0 - cb*16, mask64)), mask64);
  vector_float dmax = asc_reduce_max_datablock(vmax, mask64), lo, hi, vm4, vm8, d0; asc_deintlv(lo, hi, dmax, dmax); vm4 = asc_mul_scalar(asc_max(lo, hi, mask4), scale, mask4); asc_intlv(vm8, d0, vm4, vm4);
  if constexpr (IS_FIRST) asc_storealign(ub_m + rg * 8, vm8, mask8);
  else { vector_float vo = asc_loadalign(ub_m + rg * 8), vn = asc_max(vo, vm8, mask8); asc_storealign(ub_m + rg * 8, vn, mask8); asc_storealign(ub_a + rg * 8, asc_exp_sub(vo, vn, mask8), mask8); }
  } asc_mem_bar(VST_VLD); for (int32_t rg = 0; rg < 16; ++rg) { const int32_t r = rg * 64, row0 = q_base + rg * 4; vector_float vmb = asc_loadalign_brc_elem2datablock(ub_m + rg * 8), s0 = vzero, s1 = vzero;
  if constexpr (!IS_FIRST) asc_storealign(ub_ar + rg * 64, asc_loadalign_brc_elem2datablock(ub_a + rg * 8), mask64);
#pragma unroll
  for (int c = 0; c < (FE < 8 ? FE : 8); c += 2) {
  vector_float p0 = asc_exp_sub(asc_mul_scalar(asc_loadalign(ub_s + (c+0)*1024 + r), scale, mask64), vmb, mask64); store_f16x(ub_ph0 + (c+0)*1024 + r, p0, mask64); s0 = asc_add(s0, p0, mask64);
  vector_float p1 = asc_exp_sub(asc_mul_scalar(asc_loadalign(ub_s + (c+1)*1024 + r), scale, mask64), vmb, mask64); store_f16x(ub_ph0 + (c+1)*1024 + r, p1, mask64); s1 = asc_add(s1, p1, mask64); } if constexpr (QQ <= 1) {
#pragma unroll
  for (int cb = FE; cb < FE + 4; ++cb) { vector_float vp = asc_select(asc_exp_sub(asc_mul_scalar(asc_loadalign(ub_s + cb*1024 + r), scale, mask64), vmb, mask64), vzero, asc_le_scalar(vcmr, row0 - cb*16, mask64)); store_f16x(ub_ph0 + cb*1024 + r, vp, mask64); s0 = asc_add(s0, vp, mask64); }
  if constexpr (QQ == 0) { for (int c = 4; c < 8; ++c) store_f16x(ub_ph0 + c*1024 + r, vzero, mask64); } }
  vector_float vl4 = asc_pair_reduce_sum(asc_reduce_sum_datablock(asc_add(s0, s1, mask64), mask64), mask8), vl8, d1; asc_intlv(vl8, d1, vl4, vl4); if constexpr (IS_FIRST) asc_storealign(ub_l + rg * 8, vl8, mask8);
  else asc_storealign(ub_l + rg * 8, asc_fma(asc_loadalign(ub_l + rg * 8), asc_loadalign(ub_a + rg * 8), vl8, mask8), mask8); } }
  template <typename InT, int QQ> __simd_vf__ inline void fa2_diag4_p2_vf(__ubuf__ float* __restrict__ ub_s, __ubuf__ InT* __restrict__ ub_ph1, __ubuf__ float* __restrict__ ub_m, __ubuf__ float* __restrict__ ub_l, __ubuf__ int32_t* __restrict__ ub_cmr, float scale, int32_t q_base) {
  uint32_t m64 = 64, m8 = 8; vector_bool mask64 = asc_update_mask_b32(m64), mask8 = asc_update_mask_b32(m8); vector_float vzero = asc_duplicate_scalar(0.0f);
  if constexpr (QQ <= 1) { __ubuf__ float* pf = reinterpret_cast<__ubuf__ float*>(ub_ph1); for (int32_t i = 0; i < 64; ++i) asc_storealign(pf + i * 64, vzero, mask64); return; }
  vector_int32_t vcmr = asc_loadalign(ub_cmr); for (int32_t rg = 0; rg < 16; ++rg) { const int32_t r = rg * 64, row0 = q_base + rg * 4; vector_float vmb = asc_loadalign_brc_elem2datablock(ub_m + rg * 8), s0 = vzero, s1 = vzero;
  if constexpr (QQ == 3) {
#pragma unroll
  for (int c = 8; c < 12; c += 2) { vector_float p0 = asc_exp_sub(asc_mul_scalar(asc_loadalign(ub_s + (c+0)*1024 + r), scale, mask64), vmb, mask64); store_f16x(ub_ph1 + (c-8)*1024 + r, p0, mask64); s0 = asc_add(s0, p0, mask64);
  vector_float p1 = asc_exp_sub(asc_mul_scalar(asc_loadalign(ub_s + (c+1)*1024 + r), scale, mask64), vmb, mask64); store_f16x(ub_ph1 + (c-7)*1024 + r, p1, mask64); s1 = asc_add(s1, p1, mask64); } }
#pragma unroll
  for (int cb = QQ * 4; cb < QQ * 4 + 4; ++cb) { vector_float vp = asc_select(asc_exp_sub(asc_mul_scalar(asc_loadalign(ub_s + cb*1024 + r), scale, mask64), vmb, mask64), vzero, asc_le_scalar(vcmr, row0 - cb*16, mask64)); store_f16x(ub_ph1 + (cb-8)*1024 + r, vp, mask64); s0 = asc_add(s0, vp, mask64); }
  if constexpr (QQ == 2) { for (int c = 4; c < 8; ++c) store_f16x(ub_ph1 + c*1024 + r, vzero, mask64); } vector_float vl4 = asc_pair_reduce_sum(asc_reduce_sum_datablock(asc_add(s0, s1, mask64), mask64), mask8), vl8, d1;
  asc_intlv(vl8, d1, vl4, vl4); asc_storealign(ub_l + rg * 8, asc_add(asc_loadalign(ub_l + rg * 8), vl8, mask8), mask8); } }
  template <typename InT, bool IS_FIRST> __simd_vf__ inline void tail_mask256_p1_vf(__ubuf__ float* __restrict__ ub_s, __ubuf__ InT* __restrict__ ub_ph0, __ubuf__ float* __restrict__ ub_m, __ubuf__ float* __restrict__ ub_l, __ubuf__ float* __restrict__ ub_a, __ubuf__ float* __restrict__ ub_ar, __ubuf__ int32_t* __restrict__ ub_col, float scale, int32_t vcols) {
  const int32_t full_cb = vcols >> 4, tail_rem = vcols & 15, vcb = (vcols + 15) >> 4;
  uint32_t m64 = 64, m8 = 8, m4 = 4; vector_bool mask64 = asc_update_mask_b32(m64), mask8 = asc_update_mask_b32(m8), mask4 = asc_update_mask_b32(m4);
  vector_float vneg = asc_duplicate_scalar(-1.0e20f), vzero = asc_duplicate_scalar(0.0f);
  vector_bool mtail = asc_lt_scalar(asc_loadalign(ub_col), tail_rem, mask64);
  for (int32_t rg = 0; rg < 16; ++rg) { const int32_t r = rg * 64; vector_float vmax = vneg;
  for (int32_t cb = 0; cb < full_cb; ++cb) vmax = asc_max(vmax, asc_loadalign(ub_s + cb*1024 + r), mask64);
  if (tail_rem > 0 && full_cb < 16) vmax = asc_max(vmax, asc_select(asc_loadalign(ub_s + full_cb*1024 + r), vneg, mtail), mask64);
  vector_float dmax = asc_reduce_max_datablock(vmax, mask64), lo, hi, vm4, vm8, d0; asc_deintlv(lo, hi, dmax, dmax); vm4 = asc_mul_scalar(asc_max(lo, hi, mask4), scale, mask4); asc_intlv(vm8, d0, vm4, vm4);
  if constexpr (IS_FIRST) asc_storealign(ub_m + rg * 8, vm8, mask8);
  else { vector_float vo = asc_loadalign(ub_m + rg * 8), vn = asc_max(vo, vm8, mask8); asc_storealign(ub_m + rg * 8, vn, mask8); asc_storealign(ub_a + rg * 8, asc_exp_sub(vo, vn, mask8), mask8); }
  } asc_mem_bar(VST_VLD); const int32_t f0 = (full_cb < 8) ? full_cb : 8, z0 = (vcb < 8) ? vcb : 8;
  for (int32_t rg = 0; rg < 16; ++rg) { const int32_t r = rg * 64; vector_float vmb = asc_loadalign_brc_elem2datablock(ub_m + rg * 8), s0 = vzero;
  if constexpr (!IS_FIRST) asc_storealign(ub_ar + rg * 64, asc_loadalign_brc_elem2datablock(ub_a + rg * 8), mask64);
  for (int32_t cb = 0; cb < f0; ++cb) { vector_float p = asc_exp_sub(asc_mul_scalar(asc_loadalign(ub_s + cb*1024 + r), scale, mask64), vmb, mask64); store_f16x(ub_ph0 + cb*1024 + r, p, mask64); s0 = asc_add(s0, p, mask64); }
  if (tail_rem > 0 && full_cb < 8) { vector_float p = asc_select(asc_exp_sub(asc_mul_scalar(asc_loadalign(ub_s + full_cb*1024 + r), scale, mask64), vmb, mask64), vzero, mtail); store_f16x(ub_ph0 + full_cb*1024 + r, p, mask64); s0 = asc_add(s0, p, mask64); }
  for (int32_t cb = z0; cb < 8; ++cb) store_f16x(ub_ph0 + cb*1024 + r, vzero, mask64);
  vector_float vl4 = asc_pair_reduce_sum(asc_reduce_sum_datablock(s0, mask64), mask8), vl8, d1; asc_intlv(vl8, d1, vl4, vl4);
  if constexpr (IS_FIRST) asc_storealign(ub_l + rg * 8, vl8, mask8);
  else asc_storealign(ub_l + rg * 8, asc_fma(asc_loadalign(ub_l + rg * 8), asc_loadalign(ub_a + rg * 8), vl8, mask8), mask8); } }
  template <typename InT> __simd_vf__ inline void tail_mask256_p2_vf(__ubuf__ float* __restrict__ ub_s, __ubuf__ InT* __restrict__ ub_ph1, __ubuf__ float* __restrict__ ub_m, __ubuf__ float* __restrict__ ub_l, __ubuf__ int32_t* __restrict__ ub_col, float scale, int32_t vcols) {
  const int32_t full_cb = vcols >> 4, tail_rem = vcols & 15, vcb = (vcols + 15) >> 4;
  uint32_t m64 = 64, m8 = 8; vector_bool mask64 = asc_update_mask_b32(m64), mask8 = asc_update_mask_b32(m8); vector_float vzero = asc_duplicate_scalar(0.0f);
  if (vcb <= 8) { __ubuf__ float* pf = reinterpret_cast<__ubuf__ float*>(ub_ph1); for (int32_t i = 0; i < 64; ++i) asc_storealign(pf + i * 64, vzero, mask64); } else {
  vector_bool mtail = asc_lt_scalar(asc_loadalign(ub_col), tail_rem, mask64);
  for (int32_t rg = 0; rg < 16; ++rg) { const int32_t r = rg * 64; vector_float vmb = asc_loadalign_brc_elem2datablock(ub_m + rg * 8), s0 = vzero;
  for (int32_t cb = 8; cb < full_cb; ++cb) { vector_float p = asc_exp_sub(asc_mul_scalar(asc_loadalign(ub_s + cb*1024 + r), scale, mask64), vmb, mask64); store_f16x(ub_ph1 + (cb-8)*1024 + r, p, mask64); s0 = asc_add(s0, p, mask64); }
  if (tail_rem > 0 && full_cb >= 8 && full_cb < 16) { vector_float p = asc_select(asc_exp_sub(asc_mul_scalar(asc_loadalign(ub_s + full_cb*1024 + r), scale, mask64), vmb, mask64), vzero, mtail); store_f16x(ub_ph1 + (full_cb-8)*1024 + r, p, mask64); s0 = asc_add(s0, p, mask64); }
  for (int32_t cb = vcb; cb < 16; ++cb) store_f16x(ub_ph1 + (cb-8)*1024 + r, vzero, mask64);
  vector_float vl4 = asc_pair_reduce_sum(asc_reduce_sum_datablock(s0, mask64), mask8), vl8, d1; asc_intlv(vl8, d1, vl4, vl4);
  asc_storealign(ub_l + rg * 8, asc_add(asc_loadalign(ub_l + rg * 8), vl8, mask8), mask8); } } }
  template <bool IS_CURR, int QQ> struct Sp3Quad { static constexpr int ACT_S = IS_CURR ? 0 : (QQ * 4); static constexpr int ACT_E = IS_CURR ? ((QQ + 1) * 4) : 16;
  static constexpr int UNM_S = IS_CURR ? 0 : ((QQ + 1) * 4); static constexpr int UNM_E = IS_CURR ? (QQ * 4) : 16; static constexpr int MSK_S = QQ * 4; static constexpr int MSK_E = (QQ + 1) * 4;
  static constexpr int H0_S = (ACT_S < 8) ? ACT_S : 8; static constexpr int H0_E = (ACT_E < 8) ? ACT_E : 8; static constexpr int H1_S = (ACT_S > 8) ? ACT_S : 8; static constexpr int H1_E = (ACT_E > 8) ? ACT_E : 8; };
  template <typename InT, bool IS_FIRST, bool IS_CURR, int QQ> __simd_vf__ inline void sp3_fast_p1_vf(__ubuf__ float* __restrict__ ub_s, __ubuf__ InT* __restrict__ ub_ph0, __ubuf__ float* __restrict__ ub_m, __ubuf__ float* __restrict__ ub_l, __ubuf__ float* __restrict__ ub_a, __ubuf__ int32_t* __restrict__ ub_cmr, __ubuf__ float* __restrict__ ub_colf, float n2sc, float two_cap, float slope, float slope16, float bbias) {
  using Q = Sp3Quad<IS_CURR, QQ>; constexpr int32_t Q_LOC = QQ * 64; uint32_t m64 = 64, m8 = 8, m4 = 4; vector_bool mask64 = asc_update_mask_b32(m64), mask8 = asc_update_mask_b32(m8), mask4 = asc_update_mask_b32(m4);
  vector_float v2c = asc_duplicate_scalar(two_cap), vneg = asc_duplicate_scalar(-1.0e30f), vzero = asc_duplicate_scalar(0.0f);
  vector_float vcs = asc_add_scalar(asc_mul_scalar(asc_loadalign(ub_colf), slope, mask64), bbias, mask64); vector_int32_t vcmr = asc_loadalign(ub_cmr);
  vector_float ku0 = vcs, km0 = vcs; for (int32_t k = 0; k < Q::UNM_S; ++k) ku0 = asc_add_scalar(ku0, slope16, mask64);
  for (int32_t k = 0; k < Q::MSK_S; ++k) km0 = asc_add_scalar(km0, slope16, mask64); for (int32_t rg = 0; rg < 16; ++rg) {
  const int32_t r = rg * 64, row0 = Q_LOC + rg * 4; vector_float vm0 = asc_duplicate_scalar(-1.0e20f), vm1 = vm0; if constexpr (Q::UNM_S < Q::UNM_E) { vector_float kb0 = ku0; for (int32_t cb = Q::UNM_S; cb < Q::UNM_E; cb += 2) {
  vector_float z0 = asc_min_scalar(asc_max_scalar(asc_mul_scalar(asc_loadalign(ub_s + (cb+0)*1024 + r), n2sc, mask64), -20.0f, mask64), 20.0f, mask64);
  vector_float z1 = asc_min_scalar(asc_max_scalar(asc_mul_scalar(asc_loadalign(ub_s + (cb+1)*1024 + r), n2sc, mask64), -20.0f, mask64), 20.0f, mask64); vector_float kb1 = asc_add_scalar(kb0, slope16, mask64);
  vector_float s0 = asc_add(asc_div(v2c, asc_add_scalar(asc_exp(z0, mask64), 1.0f, mask64), mask64), kb0, mask64); vector_float s1 = asc_add(asc_div(v2c, asc_add_scalar(asc_exp(z1, mask64), 1.0f, mask64), mask64), kb1, mask64);
  asc_storealign(ub_s + (cb+0)*1024 + r, s0, mask64); asc_storealign(ub_s + (cb+1)*1024 + r, s1, mask64);
  vm0 = asc_max(vm0, s0, mask64); vm1 = asc_max(vm1, s1, mask64); kb0 = asc_add_scalar(kb1, slope16, mask64); } } { vector_float kb0 = km0; for (int32_t cb = Q::MSK_S; cb < Q::MSK_E; cb += 2) {
  vector_float z0 = asc_min_scalar(asc_max_scalar(asc_mul_scalar(asc_loadalign(ub_s + (cb+0)*1024 + r), n2sc, mask64), -20.0f, mask64), 20.0f, mask64);
  vector_float z1 = asc_min_scalar(asc_max_scalar(asc_mul_scalar(asc_loadalign(ub_s + (cb+1)*1024 + r), n2sc, mask64), -20.0f, mask64), 20.0f, mask64); vector_float kb1 = asc_add_scalar(kb0, slope16, mask64);
  vector_float s0 = asc_add(asc_div(v2c, asc_add_scalar(asc_exp(z0, mask64), 1.0f, mask64), mask64), kb0, mask64); vector_float s1 = asc_add(asc_div(v2c, asc_add_scalar(asc_exp(z1, mask64), 1.0f, mask64), mask64), kb1, mask64);
  if constexpr (IS_CURR) { s0 = asc_select(s0, vneg, asc_le_scalar(vcmr, row0 - (cb+0)*16, mask64)); s1 = asc_select(s1, vneg, asc_le_scalar(vcmr, row0 - (cb+1)*16, mask64)); }
  else { s0 = asc_select(s0, vneg, asc_gt_scalar(vcmr, row0 - (cb+0)*16, mask64)); s1 = asc_select(s1, vneg, asc_gt_scalar(vcmr, row0 - (cb+1)*16, mask64)); }
  asc_storealign(ub_s + (cb+0)*1024 + r, s0, mask64); asc_storealign(ub_s + (cb+1)*1024 + r, s1, mask64); vm0 = asc_max(vm0, s0, mask64); vm1 = asc_max(vm1, s1, mask64); kb0 = asc_add_scalar(kb1, slope16, mask64); } }
  vector_float dmax = asc_reduce_max_datablock(asc_max(vm0, vm1, mask64), mask64), lo, hi, vm4, vm8, dd0; asc_deintlv(lo, hi, dmax, dmax); vm4 = asc_max(lo, hi, mask4); asc_intlv(vm8, dd0, vm4, vm4);
  if constexpr (IS_FIRST) asc_storealign(ub_m + rg * 8, vm8, mask8);
  else { vector_float mo = asc_loadalign(ub_m + rg * 8), mn = asc_max(mo, vm8, mask8), al = asc_exp_sub(mo, mn, mask8); asc_storealign(ub_m + rg * 8, mn, mask8); asc_storealign(ub_a + rg * 8, al, mask8); asc_storealign(ub_l + rg * 8, asc_mul(asc_loadalign(ub_l + rg * 8), al, mask8), mask8); }
  } asc_mem_bar(VST_VLD); if constexpr (Q::H0_S < Q::H0_E) { for (int32_t cb = 0; cb < Q::H0_S; ++cb) for (int32_t i = 0; i < 16; ++i) store_f16x(ub_ph0 + cb*1024 + i*64, vzero, mask64);
  for (int32_t cb = Q::H0_E; cb < 8; ++cb) for (int32_t i = 0; i < 16; ++i) store_f16x(ub_ph0 + cb*1024 + i*64, vzero, mask64); for (int32_t rg = 0; rg < 16; ++rg) {
  const int32_t r = rg * 64; vector_float mb = asc_loadalign_brc_elem2datablock(ub_m + rg * 8), s0 = vzero, s1 = vzero;
  for (int32_t cb = Q::H0_S; cb < Q::H0_E; cb += 2) { vector_float p0 = asc_exp_sub(asc_loadalign(ub_s + (cb+0)*1024 + r), mb, mask64), p1 = asc_exp_sub(asc_loadalign(ub_s + (cb+1)*1024 + r), mb, mask64); store_f16x(ub_ph0 + (cb+0)*1024 + r, p0, mask64); store_f16x(ub_ph0 + (cb+1)*1024 + r, p1, mask64); s0 = asc_add(s0, p0, mask64); s1 = asc_add(s1, p1, mask64); }
  vector_float vl4 = asc_pair_reduce_sum(asc_reduce_sum_datablock(asc_add(s0, s1, mask64), mask64), mask8), vl8, d1; asc_intlv(vl8, d1, vl4, vl4); if constexpr (IS_FIRST) asc_storealign(ub_l + rg * 8, vl8, mask8);
  else asc_storealign(ub_l + rg * 8, asc_add(asc_loadalign(ub_l + rg * 8), vl8, mask8), mask8); } } else { for (int32_t i = 0; i < 128; ++i) store_f16x(ub_ph0 + i * 64, vzero, mask64);
  if constexpr (IS_FIRST) for (int32_t rg = 0; rg < 16; ++rg) asc_storealign(ub_l + rg * 8, vzero, mask8); } }
  template <typename InT, bool IS_CURR, int QQ> __simd_vf__ inline void sp3_fast_p2_vf(__ubuf__ float* __restrict__ ub_s, __ubuf__ InT* __restrict__ ub_ph1, __ubuf__ float* __restrict__ ub_m, __ubuf__ float* __restrict__ ub_l) {
  using Q = Sp3Quad<IS_CURR, QQ>; uint32_t m64 = 64, m8 = 8; vector_bool mask64 = asc_update_mask_b32(m64), mask8 = asc_update_mask_b32(m8); vector_float vzero = asc_duplicate_scalar(0.0f); if constexpr (Q::H1_S < Q::H1_E) {
  for (int32_t cb = 8; cb < Q::H1_S; ++cb) for (int32_t i = 0; i < 16; ++i) store_f16x(ub_ph1 + (cb-8)*1024 + i*64, vzero, mask64);
  for (int32_t cb = Q::H1_E; cb < 16; ++cb) for (int32_t i = 0; i < 16; ++i) store_f16x(ub_ph1 + (cb-8)*1024 + i*64, vzero, mask64); for (int32_t rg = 0; rg < 16; ++rg) {
  const int32_t r = rg * 64; vector_float mb = asc_loadalign_brc_elem2datablock(ub_m + rg * 8), s0 = vzero, s1 = vzero;
  for (int32_t cb = Q::H1_S; cb < Q::H1_E; cb += 2) { vector_float p0 = asc_exp_sub(asc_loadalign(ub_s + (cb+0)*1024 + r), mb, mask64), p1 = asc_exp_sub(asc_loadalign(ub_s + (cb+1)*1024 + r), mb, mask64); store_f16x(ub_ph1 + (cb-8)*1024 + r, p0, mask64); store_f16x(ub_ph1 + (cb-7)*1024 + r, p1, mask64); s0 = asc_add(s0, p0, mask64); s1 = asc_add(s1, p1, mask64); }
  vector_float vl4 = asc_pair_reduce_sum(asc_reduce_sum_datablock(asc_add(s0, s1, mask64), mask64), mask8), vl8, d2;
  asc_intlv(vl8, d2, vl4, vl4); asc_storealign(ub_l + rg * 8, asc_add(asc_loadalign(ub_l + rg * 8), vl8, mask8), mask8); } } else { for (int32_t i = 0; i < 128; ++i) store_f16x(ub_ph1 + i * 64, vzero, mask64); } }
)ASC";

constexpr const char *kDepth2RingBody = R"ASC(
  struct D2Step { int32_t tid, qh, qm, kn, kv_idx, num_kv, q_iter, step; int64_t qo, kvo; bool is_curr, valid; };
  auto make_step = [&](int32_t tid, int32_t kn, int32_t qi, int32_t stp) __aicore__ -> D2Step { D2Step s{tid, 0, 0, kn, 0, 1, qi, stp, 0, 0, true, tid < total_tiles};
  if (!s.valid) return s; s.qh = tid / num_q_tiles; s.qm = ((tid - s.qh * num_q_tiles) + s.qh * 7) % num_q_tiles; if constexpr (IS_SP3) { const int32_t q0 = s.qm * BQ, q1 = (q0 + BQ - 1 < s_q) ? (q0 + BQ - 1) : (s_q - 1);
  const int32_t ks = (q0 > WIN - 1) ? ((q0 - (WIN - 1)) / BKV) : 0, ke = (q1 / BKV < max_kv_tiles) ? (q1 / BKV) : (max_kv_tiles - 1);
  s.num_kv = (ke >= ks) ? (ke - ks + 1) : 1; s.kv_idx = ks + kn; s.is_curr = (s.kv_idx == (s.qm >> 1)); } else {
  s.num_kv = IS_CAUSAL ? (((s.qm / 2) + 1 < max_kv_tiles) ? ((s.qm / 2) + 1) : max_kv_tiles) : max_kv_tiles; if (s.num_kv < 1) s.num_kv = 1;
  s.kv_idx = kn; s.is_curr = (s.kv_idx == (s.qm >> 1)); } const int32_t bi = s.qh / h_q, hql = s.qh - bi * h_q, hkvl = hql / GQA;
  s.qo = static_cast<int64_t>(bi) * sqb + static_cast<int64_t>(hql) * sqh; s.kvo = static_cast<int64_t>(bi) * skb + static_cast<int64_t>(hkvl) * skh;
  return s; }; auto next_step = [&](const D2Step &c) __aicore__ -> D2Step { if (!c.valid) return c; return (c.kn + 1 == c.num_kv) ? make_step(c.tid + grid, 0, c.q_iter + 1, c.step + 1) : make_step(c.tid, c.kn + 1, c.q_iter, c.step + 1); };
  auto load_q = [&](int32_t tid, uint8_t qs) __aicore__ { if (tid >= total_tiles) return; D2Step ts = make_step(tid, 0, 0, 0); sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<uint8_t>(4 + qs));
  load_nd_padded<BQ, D>(reinterpret_cast<__cbuf__ InT*>(kL1QOff + qs * kQBytes), buf_0 + ts.qo, static_cast<int64_t>(ts.qm) * BQ, s_q, static_cast<uint64_t>(sqm), asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
  sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<uint8_t>(4 + qs)); }; auto load_k = [&](const D2Step &st) __aicore__ { if (!st.valid) return; const uint8_t sl = static_cast<uint8_t>(st.step & 1); sync_wait(PIPE_MTE1, PIPE_MTE2, sl);
  load_nd_padded<BKV, D>(reinterpret_cast<__cbuf__ InT*>(kL1KOff + sl * kKVBytes), buf_1 + st.kvo, static_cast<int64_t>(st.kv_idx) * BKV, s_kv, static_cast<uint64_t>(skn), asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
  sync_notify(PIPE_MTE2, PIPE_MTE1, sl); }; auto load_v = [&](const D2Step &st) __aicore__ { if (!st.valid) return; const uint8_t sl = static_cast<uint8_t>(st.step & 1); sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<uint8_t>(2 + sl));
  load_dn_padded<BKV, D>(reinterpret_cast<__cbuf__ InT*>(kL1VOff + sl * kKVBytes), buf_2 + st.kvo, static_cast<int64_t>(st.kv_idx) * BKV, s_kv, static_cast<uint64_t>(skn), asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
  sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<uint8_t>(2 + sl)); }; auto run_qkt = [&](__cc__ float* l0c_s, const D2Step &st, const D2Step &kpf) __aicore__ {
  const uint8_t sl = static_cast<uint8_t>(st.step & 1), qs = static_cast<uint8_t>(st.q_iter & 1);
  if (st.kn == 0) sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<uint8_t>(4 + qs)); sync_wait(PIPE_FIX, PIPE_M, 0); sync_wait(PIPE_MTE2, PIPE_MTE1, sl);
  gemm_nt_l1<BQ, D, BKV, 64>(l0c_s, reinterpret_cast<__cbuf__ InT*>(kL1QOff + qs * kQBytes), reinterpret_cast<__cbuf__ InT*>(kL1KOff + sl * kKVBytes), true, 0, asc_unit_flag_mode::ENABLE_UPDATE); sync_notify(PIPE_MTE1, PIPE_MTE2, sl);
  if (st.kn + 1 == st.num_kv) { sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<uint8_t>(4 + qs)); load_q(st.tid + 2 * grid, qs); } load_k(kpf); aic_wait_both(PIPE_FIX, 0u + sl);
  l0c2ub_f32(reinterpret_cast<__ubuf__ float*>(kUbSOff + sl * 65536u), l0c_s, BQ, BKV, 1024, BQ, asc_dual_dst_mode::DUAL_DST_SPLIT_M, asc_unit_flag_mode::ENABLE_UPDATE, false);
  aic_sig_both(PIPE_FIX, 2u + sl); sync_notify(PIPE_FIX, PIPE_M, 0); }; if ASC_IS_AIC { __cc__ float* l0c_s = reinterpret_cast<__cc__ float*>(0); __cc__ float* l0c_o = reinterpret_cast<__cc__ float*>(BQ * BKV * 4);
  aic_sig_both(PIPE_MTE1, 4); aic_sig_both(PIPE_MTE1, 5); for (uint8_t e = 0; e < 6; ++e) sync_notify(PIPE_MTE1, PIPE_MTE2, e); sync_notify(PIPE_FIX, PIPE_M, 0); sync_notify(PIPE_FIX, PIPE_M, 1); sync_notify(PIPE_FIX, PIPE_M, 2);
  D2Step st0 = make_step(bid, 0, 0, 0), st1 = next_step(st0), st2 = next_step(st1), st3 = next_step(st2), st4 = next_step(st3), st5 = next_step(st4);
  load_q(bid, 0); load_k(st0); load_q(bid + grid, 1); load_k(st1); if (st0.valid) { run_qkt(l0c_s, st0, st2); load_v(st0); } if (st1.valid) { run_qkt(l0c_s, st1, st3); load_v(st1); } if (st2.valid) { run_qkt(l0c_s, st2, st4); }
  D2Step pv_st = st0, v_pf = st2, qk_st = st3, k_pf = st5; while (pv_st.valid) { const uint8_t s0 = static_cast<uint8_t>(pv_st.step & 1); __cc__ float* l0c_o0 = l0c_o + s0 * (BQ * D);
  sync_wait(PIPE_FIX, PIPE_M, static_cast<uint8_t>(1 + s0)); aic_wait_both(PIPE_MTE1, 6u + s0); sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<uint8_t>(2 + s0));
  gemm_nt_l1<BQ, BKV, D, 128>(l0c_o0, reinterpret_cast<__cbuf__ InT*>(kL1POff + s0 * kPBytes), reinterpret_cast<__cbuf__ InT*>(kL1VOff + s0 * kKVBytes), true, 0, asc_unit_flag_mode::ENABLE_UPDATE);
  aic_sig_both(PIPE_MTE1, 4u + s0); sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<uint8_t>(2 + s0)); load_v(v_pf);
  aic_wait_both(PIPE_FIX, 8u); l0c2ub_f32(reinterpret_cast<__ubuf__ float*>(kUbPVOff), l0c_o0, BQ, D, D, BQ, asc_dual_dst_mode::DUAL_DST_SPLIT_M, asc_unit_flag_mode::ENABLE_UPDATE, true);
  aic_sig_both(PIPE_FIX, 9u); sync_notify(PIPE_FIX, PIPE_M, static_cast<uint8_t>(1 + s0)); if (qk_st.valid) run_qkt(l0c_s, qk_st, k_pf);
  pv_st = next_step(pv_st); v_pf = next_step(v_pf); qk_st = next_step(qk_st); k_pf = next_step(k_pf); } for (uint8_t e = 0; e < 6; ++e) sync_wait(PIPE_MTE1, PIPE_MTE2, e);
  sync_wait(PIPE_FIX, PIPE_M, 0); sync_wait(PIPE_FIX, PIPE_M, 1); sync_wait(PIPE_FIX, PIPE_M, 2);
  aic_wait_both(PIPE_FIX, 0); aic_wait_both(PIPE_FIX, 1); aic_wait_both(PIPE_FIX, 8); } if ASC_IS_AIV { const int32_t sid = asc_get_sub_block_id();
  __ubuf__ InT* ub_ph0 = reinterpret_cast<__ubuf__ InT*>(kUbPH0Off); __ubuf__ InT* ub_ph1 = reinterpret_cast<__ubuf__ InT*>(kUbPH1Off);
  __ubuf__ float* ub_pv = reinterpret_cast<__ubuf__ float*>(kUbPVOff); __ubuf__ float* ub_o = reinterpret_cast<__ubuf__ float*>(kUbOAccOff);
  __ubuf__ int32_t* ub_cmr = reinterpret_cast<__ubuf__ int32_t*>(kUbCmrOff); __ubuf__ int32_t* ub_col = reinterpret_cast<__ubuf__ int32_t*>(kUbColOff); __ubuf__ float* ub_colf = reinterpret_cast<__ubuf__ float*>(kUbColfOff);
  init_idx_tables(ub_cmr, ub_col, ub_colf); intra_arrive(PIPE_V, 0); intra_arrive(PIPE_V, 1); intra_arrive(PIPE_V, 8); sync_notify(PIPE_MTE3, PIPE_V, 0); sync_notify(PIPE_MTE3, PIPE_V, 1); auto run_sm = [&](const D2Step &st) __aicore__ {
  const uint8_t sl = static_cast<uint8_t>(st.step & 1), qs = static_cast<uint8_t>(st.q_iter & 1); const bool fst = (st.kn == 0);
  const int32_t qq = ((st.qm & 1) << 1) + sid, vcols = s_kv - st.kv_idx * BKV, rel_q = st.qm * BQ + sid * HALF_Q - st.kv_idx * BKV;
  __ubuf__ float* ub_s = reinterpret_cast<__ubuf__ float*>(kUbSOff + sl * 65536u); __ubuf__ float* ub_m = reinterpret_cast<__ubuf__ float*>(kUbMOff + qs * 512u);
  __ubuf__ float* ub_l = reinterpret_cast<__ubuf__ float*>(kUbLOff + qs * 512u); __ubuf__ float* ub_a = reinterpret_cast<__ubuf__ float*>(kUbAlphaOff + sl * 512u);
  __ubuf__ float* ub_ar = reinterpret_cast<__ubuf__ float*>(kUbARowOff + sl * 4096u); __cbuf__ InT* l1_p = reinterpret_cast<__cbuf__ InT*>(kL1POff + sl * kPBytes);
  intra_wait(PIPE_V, 2u + sl); sync_wait(PIPE_MTE3, PIPE_V, 0); if constexpr (IS_SP3) { const float slope = sp_slopes[st.qh % h_q], sl16 = 16.0f * slope, bb = (st.kn != 0) ? (256.0f * slope) : 0.0f;
  const bool fast_sp3 = HAS_CAP && (WIN == 256) && ((s_q & 255) == 0); if (fast_sp3) { if (fst) {
  if (st.is_curr) { if (qq==0) asc_vf_call<sp3_fast_p1_vf<InT,true,true,0>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_cmr,ub_colf,s_eff,two_cap,slope,sl16,bb); else if (qq==1) asc_vf_call<sp3_fast_p1_vf<InT,true,true,1>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_cmr,ub_colf,s_eff,two_cap,slope,sl16,bb); else if (qq==2) asc_vf_call<sp3_fast_p1_vf<InT,true,true,2>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_cmr,ub_colf,s_eff,two_cap,slope,sl16,bb); else asc_vf_call<sp3_fast_p1_vf<InT,true,true,3>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_cmr,ub_colf,s_eff,two_cap,slope,sl16,bb); }
  else            { if (qq==0) asc_vf_call<sp3_fast_p1_vf<InT,true,false,0>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_cmr,ub_colf,s_eff,two_cap,slope,sl16,bb); else if (qq==1) asc_vf_call<sp3_fast_p1_vf<InT,true,false,1>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_cmr,ub_colf,s_eff,two_cap,slope,sl16,bb); else if (qq==2) asc_vf_call<sp3_fast_p1_vf<InT,true,false,2>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_cmr,ub_colf,s_eff,two_cap,slope,sl16,bb); else asc_vf_call<sp3_fast_p1_vf<InT,true,false,3>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_cmr,ub_colf,s_eff,two_cap,slope,sl16,bb); }
  } else { if (qq==0) asc_vf_call<sp3_fast_p1_vf<InT,false,true,0>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_cmr,ub_colf,s_eff,two_cap,slope,sl16,bb); else if (qq==1) asc_vf_call<sp3_fast_p1_vf<InT,false,true,1>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_cmr,ub_colf,s_eff,two_cap,slope,sl16,bb); else if (qq==2) asc_vf_call<sp3_fast_p1_vf<InT,false,true,2>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_cmr,ub_colf,s_eff,two_cap,slope,sl16,bb); else asc_vf_call<sp3_fast_p1_vf<InT,false,true,3>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_cmr,ub_colf,s_eff,two_cap,slope,sl16,bb); }
  sync_notify(PIPE_V, PIPE_MTE3, 0); sync_wait(PIPE_V, PIPE_MTE3, 0); intra_wait(PIPE_MTE3, 4u + sl); asc_copy_ub2l1(l1_p + sid * 1024, ub_ph0, 8, 64, 0, 64); sync_notify(PIPE_MTE3, PIPE_V, 0); sync_wait(PIPE_MTE3, PIPE_V, 1);
  if (st.is_curr) { if (qq==0) asc_vf_call<sp3_fast_p2_vf<InT,true,0>>(ub_s,ub_ph1,ub_m,ub_l); else if (qq==1) asc_vf_call<sp3_fast_p2_vf<InT,true,1>>(ub_s,ub_ph1,ub_m,ub_l); else if (qq==2) asc_vf_call<sp3_fast_p2_vf<InT,true,2>>(ub_s,ub_ph1,ub_m,ub_l); else asc_vf_call<sp3_fast_p2_vf<InT,true,3>>(ub_s,ub_ph1,ub_m,ub_l); }
  else            { if (qq==0) asc_vf_call<sp3_fast_p2_vf<InT,false,0>>(ub_s,ub_ph1,ub_m,ub_l); else if (qq==1) asc_vf_call<sp3_fast_p2_vf<InT,false,1>>(ub_s,ub_ph1,ub_m,ub_l); else if (qq==2) asc_vf_call<sp3_fast_p2_vf<InT,false,2>>(ub_s,ub_ph1,ub_m,ub_l); else asc_vf_call<sp3_fast_p2_vf<InT,false,3>>(ub_s,ub_ph1,ub_m,ub_l); }
  } else { if (fst) asc_vf_call<gen_mask256_p1_vf<InT,true,true,true,HAS_CAP>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_ar,ub_cmr,ub_col,s_eff,two_cap,slope,rel_q,WIN,vcols);
  else     asc_vf_call<gen_mask256_p1_vf<InT,false,true,true,HAS_CAP>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_ar,ub_cmr,ub_col,s_eff,two_cap,slope,rel_q,WIN,vcols);
  sync_notify(PIPE_V, PIPE_MTE3, 0); sync_wait(PIPE_V, PIPE_MTE3, 0); intra_wait(PIPE_MTE3, 4u + sl); asc_copy_ub2l1(l1_p + sid * 1024, ub_ph0, 8, 64, 0, 64); sync_notify(PIPE_MTE3, PIPE_V, 0);
  sync_wait(PIPE_MTE3, PIPE_V, 1); asc_vf_call<gen_mask256_p2_vf<InT>>(ub_s,ub_ph1,ub_m,ub_l); } } else {
  const bool is_diag = IS_CAUSAL && st.is_curr, full = (!is_diag) && (vcols >= BKV), fast_d = is_diag && ((s_kv & 255) == 0), fast_tail = (!is_diag) && (vcols < BKV) && (vcols > 0); const int32_t qb = (st.qm & 1) * BQ + sid * HALF_Q;
  if (full) { if (fst) asc_vf_call<sm256_p1_vf<InT,true,4>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_ar,sc_val); else asc_vf_call<sm256_p1_vf<InT,false,4>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_ar,sc_val); } else if (fast_d) {
  if (fst) { if (qq==0) asc_vf_call<fa2_diag4_p1_vf<InT,true,0>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_ar,ub_cmr,sc_val,qb); else if (qq==1) asc_vf_call<fa2_diag4_p1_vf<InT,true,1>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_ar,ub_cmr,sc_val,qb); else if (qq==2) asc_vf_call<fa2_diag4_p1_vf<InT,true,2>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_ar,ub_cmr,sc_val,qb); else asc_vf_call<fa2_diag4_p1_vf<InT,true,3>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_ar,ub_cmr,sc_val,qb); }
  else     { if (qq==0) asc_vf_call<fa2_diag4_p1_vf<InT,false,0>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_ar,ub_cmr,sc_val,qb); else if (qq==1) asc_vf_call<fa2_diag4_p1_vf<InT,false,1>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_ar,ub_cmr,sc_val,qb); else if (qq==2) asc_vf_call<fa2_diag4_p1_vf<InT,false,2>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_ar,ub_cmr,sc_val,qb); else asc_vf_call<fa2_diag4_p1_vf<InT,false,3>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_ar,ub_cmr,sc_val,qb); }
  } else if (fast_tail) { if (fst) asc_vf_call<tail_mask256_p1_vf<InT,true>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_ar,ub_col,sc_val,vcols);
  else asc_vf_call<tail_mask256_p1_vf<InT,false>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_ar,ub_col,sc_val,vcols);
  } else { if (fst) asc_vf_call<gen_mask256_p1_vf<InT,true,IS_CAUSAL,false,false>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_ar,ub_cmr,ub_col,sc_val,0.0f,0.0f,rel_q,0,vcols);
  else     asc_vf_call<gen_mask256_p1_vf<InT,false,IS_CAUSAL,false,false>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_ar,ub_cmr,ub_col,sc_val,0.0f,0.0f,rel_q,0,vcols); }
  sync_notify(PIPE_V, PIPE_MTE3, 0); sync_wait(PIPE_V, PIPE_MTE3, 0); intra_wait(PIPE_MTE3, 4u + sl); asc_copy_ub2l1(l1_p + sid * 1024, ub_ph0, 8, 64, 0, 64); sync_notify(PIPE_MTE3, PIPE_V, 0); sync_wait(PIPE_MTE3, PIPE_V, 1);
  if (full)        asc_vf_call<sm256_p2_vf<InT,4>>(ub_s,ub_ph1,ub_m,ub_l,sc_val);
  else if (fast_d) { if (qq==0) asc_vf_call<fa2_diag4_p2_vf<InT,0>>(ub_s,ub_ph1,ub_m,ub_l,ub_cmr,sc_val,qb); else if (qq==1) asc_vf_call<fa2_diag4_p2_vf<InT,1>>(ub_s,ub_ph1,ub_m,ub_l,ub_cmr,sc_val,qb); else if (qq==2) asc_vf_call<fa2_diag4_p2_vf<InT,2>>(ub_s,ub_ph1,ub_m,ub_l,ub_cmr,sc_val,qb); else asc_vf_call<fa2_diag4_p2_vf<InT,3>>(ub_s,ub_ph1,ub_m,ub_l,ub_cmr,sc_val,qb); }
  else if (fast_tail) asc_vf_call<tail_mask256_p2_vf<InT>>(ub_s,ub_ph1,ub_m,ub_l,ub_col,sc_val,vcols);
  else             asc_vf_call<gen_mask256_p2_vf<InT>>(ub_s,ub_ph1,ub_m,ub_l); } intra_arrive(PIPE_V, 0u + sl); sync_notify(PIPE_V, PIPE_MTE3, 1); sync_wait(PIPE_V, PIPE_MTE3, 1);
  asc_copy_ub2l1(l1_p + sid * 1024 + 8 * 2048, ub_ph1, 8, 64, 0, 64); intra_arrive(PIPE_MTE3, 6u + sl); sync_notify(PIPE_MTE3, PIPE_V, 1); };
  D2Step o_st = make_step(bid, 0, 0, 0), sm1 = next_step(o_st), sm_st = next_step(sm1); if (o_st.valid) run_sm(o_st); if (sm1.valid) run_sm(sm1); while (o_st.valid) {
  const uint8_t s0 = static_cast<uint8_t>(o_st.step & 1), qs0 = static_cast<uint8_t>(o_st.q_iter & 1); const bool is_last = (o_st.kn + 1 == o_st.num_kv); intra_wait(PIPE_V, 9u); if (!is_last) {
  if (o_st.kn == 0) asc_vf_call<o_upd_prebrc_vf<D, true>>(ub_o, ub_pv, reinterpret_cast<__ubuf__ float*>(kUbARowOff + s0 * 4096u));
  else              asc_vf_call<o_upd_prebrc_vf<D, false>>(ub_o, ub_pv, reinterpret_cast<__ubuf__ float*>(kUbARowOff + s0 * 4096u)); intra_arrive(PIPE_V, 8u); } else { sync_wait(PIPE_MTE3, PIPE_V, 1);
  __ubuf__ float* ub_m0 = reinterpret_cast<__ubuf__ float*>(kUbMOff + qs0 * 512u); __ubuf__ float* ub_lse = reinterpret_cast<__ubuf__ float*>(kUbLseOff);
  if (o_st.kn == 0) asc_vf_call<o_fused_fin_vf<D, InT, true, HAS_LSE>>(ub_ph1, ub_o, ub_pv, reinterpret_cast<__ubuf__ float*>(kUbLOff + qs0 * 512u), reinterpret_cast<__ubuf__ float*>(kUbAlphaOff + s0 * 512u), reinterpret_cast<__ubuf__ float*>(kUbARowOff), reinterpret_cast<__ubuf__ float*>(kUbARowOff + 4096u), ub_m0, ub_lse);
  else              asc_vf_call<o_fused_fin_vf<D, InT, false, HAS_LSE>>(ub_ph1, ub_o, ub_pv, reinterpret_cast<__ubuf__ float*>(kUbLOff + qs0 * 512u), reinterpret_cast<__ubuf__ float*>(kUbAlphaOff + s0 * 512u), reinterpret_cast<__ubuf__ float*>(kUbARowOff), reinterpret_cast<__ubuf__ float*>(kUbARowOff + 4096u), ub_m0, ub_lse);
  intra_arrive(PIPE_V, 8u); sync_notify(PIPE_V, PIPE_MTE3, 1); sync_wait(PIPE_V, PIPE_MTE3, 1);
  store_o_tile<HALF_Q, D>(buf_3 + o_st.qo, ub_ph1, o_st.qm * BQ + sid * HALF_Q, s_q, static_cast<uint64_t>(sqm));
  if constexpr (HAS_LSE) { const int32_t lr0 = o_st.qm * BQ + sid * HALF_Q, lv = s_q - lr0; if (lv > 0) ub2gm_1d(lse_out + static_cast<int64_t>(o_st.qh) * s_q + lr0, ub_lse, static_cast<uint32_t>(lv < HALF_Q ? lv : HALF_Q), asc_store_l2_cache_mode::NOTALLOC_CLEAN); }
  sync_notify(PIPE_MTE3, PIPE_V, 1); } if (sm_st.valid) run_sm(sm_st); o_st = next_step(o_st); sm_st = next_step(sm_st); }
  sync_wait(PIPE_MTE3, PIPE_V, 0); sync_wait(PIPE_MTE3, PIPE_V, 1); intra_wait(PIPE_MTE3, 4); intra_wait(PIPE_MTE3, 5); } }
)ASC";

static std::string emitDepth1SerialBody(bool noUf, bool noPrefetch, bool noFastSm) {
  std::string uf = noUf ? "asc_unit_flag_mode::DISABLE" : "asc_unit_flag_mode::ENABLE_UPDATE";
  std::string m2fix0 = noUf ? " sync_notify(PIPE_M, PIPE_FIX, 0); sync_wait(PIPE_M, PIPE_FIX, 0);" : "";
  std::string m2fix1 = noUf ? " sync_notify(PIPE_M, PIPE_FIX, 1); sync_wait(PIPE_M, PIPE_FIX, 1);" : "";
  std::string sp3Cond = noFastSm ? "false" : "HAS_CAP && (WIN == 256) && ((s_q & 255) == 0)";
  std::string fa2Cond = noFastSm ? "false" : "is_diag && ((s_kv & 255) == 0)";
  std::ostringstream b;
  b << R"ASC(
  struct D2Step { int32_t tid, qh, qm, kn, kv_idx, num_kv, q_iter, step; int64_t qo, kvo; bool is_curr, valid; };
  auto make_step = [&](int32_t tid, int32_t kn, int32_t qi, int32_t stp) __aicore__ -> D2Step { D2Step s{tid, 0, 0, kn, 0, 1, qi, stp, 0, 0, true, tid < total_tiles};
  if (!s.valid) return s; s.qh = tid / num_q_tiles; s.qm = ((tid - s.qh * num_q_tiles) + s.qh * 7) % num_q_tiles; if constexpr (IS_SP3) { const int32_t q0 = s.qm * BQ, q1 = (q0 + BQ - 1 < s_q) ? (q0 + BQ - 1) : (s_q - 1);
  const int32_t ks = (q0 > WIN - 1) ? ((q0 - (WIN - 1)) / BKV) : 0, ke = (q1 / BKV < max_kv_tiles) ? (q1 / BKV) : (max_kv_tiles - 1);
  s.num_kv = (ke >= ks) ? (ke - ks + 1) : 1; s.kv_idx = ks + kn; s.is_curr = (s.kv_idx == (s.qm >> 1)); } else {
  s.num_kv = IS_CAUSAL ? (((s.qm / 2) + 1 < max_kv_tiles) ? ((s.qm / 2) + 1) : max_kv_tiles) : max_kv_tiles; if (s.num_kv < 1) s.num_kv = 1;
  s.kv_idx = kn; s.is_curr = (s.kv_idx == (s.qm >> 1)); } const int32_t bi = s.qh / h_q, hql = s.qh - bi * h_q, hkvl = hql / GQA;
  s.qo = static_cast<int64_t>(bi) * sqb + static_cast<int64_t>(hql) * sqh; s.kvo = static_cast<int64_t>(bi) * skb + static_cast<int64_t>(hkvl) * skh;
  return s; }; auto next_step = [&](const D2Step &c) __aicore__ -> D2Step { if (!c.valid) return c; return (c.kn + 1 == c.num_kv) ? make_step(c.tid + grid, 0, c.q_iter + 1, c.step + 1) : make_step(c.tid, c.kn + 1, c.q_iter, c.step + 1); };
)ASC";
  if (noPrefetch) {
    b << "  if ASC_IS_AIC { __cc__ float* l0c_s = reinterpret_cast<__cc__ float*>(0); __cc__ float* l0c_o = reinterpret_cast<__cc__ float*>(BQ * BKV * 4);\n"
      << "  aic_sig_both(PIPE_MTE1, 4); sync_notify(PIPE_MTE1, PIPE_MTE2, 0); sync_notify(PIPE_MTE1, PIPE_MTE2, 2); sync_notify(PIPE_MTE1, PIPE_MTE2, 4); sync_notify(PIPE_FIX, PIPE_M, 0); sync_notify(PIPE_FIX, PIPE_M, 1);\n"
      << "  for (D2Step st = make_step(bid, 0, 0, 0); st.valid; st = next_step(st)) {\n"
      << "    if (st.kn == 0) { sync_wait(PIPE_MTE1, PIPE_MTE2, 4); load_nd_padded<BQ, D>(reinterpret_cast<__cbuf__ InT*>(kL1QOff), buf_0 + st.qo, static_cast<int64_t>(st.qm) * BQ, s_q, static_cast<uint64_t>(sqm), asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM); sync_notify(PIPE_MTE2, PIPE_MTE1, 4); sync_wait(PIPE_MTE2, PIPE_MTE1, 4); }\n"
      << "    sync_wait(PIPE_MTE1, PIPE_MTE2, 0); load_nd_padded<BKV, D>(reinterpret_cast<__cbuf__ InT*>(kL1KOff), buf_1 + st.kvo, static_cast<int64_t>(st.kv_idx) * BKV, s_kv, static_cast<uint64_t>(skn), asc_load_l2_cache_mode::NORMAL_LAST_VICTIM); sync_notify(PIPE_MTE2, PIPE_MTE1, 0);\n"
      << "    sync_wait(PIPE_FIX, PIPE_M, 0); sync_wait(PIPE_MTE2, PIPE_MTE1, 0);\n"
      << "    gemm_nt_l1<BQ, D, BKV, 64>(l0c_s, reinterpret_cast<__cbuf__ InT*>(kL1QOff), reinterpret_cast<__cbuf__ InT*>(kL1KOff), true, 0, " << uf << "); sync_notify(PIPE_MTE1, PIPE_MTE2, 0);" << m2fix0 << "\n"
      << "    if (st.kn + 1 == st.num_kv) sync_notify(PIPE_MTE1, PIPE_MTE2, 4);\n"
      << "    aic_wait_both(PIPE_FIX, 0u); l0c2ub_f32(reinterpret_cast<__ubuf__ float*>(kUbSOff), l0c_s, BQ, BKV, 1024, BQ, asc_dual_dst_mode::DUAL_DST_SPLIT_M, " << uf << ", false); aic_sig_both(PIPE_FIX, 2u); sync_notify(PIPE_FIX, PIPE_M, 0);\n"
      << "    sync_wait(PIPE_MTE1, PIPE_MTE2, 2); load_dn_padded<BKV, D>(reinterpret_cast<__cbuf__ InT*>(kL1VOff), buf_2 + st.kvo, static_cast<int64_t>(st.kv_idx) * BKV, s_kv, static_cast<uint64_t>(skn), asc_load_l2_cache_mode::NORMAL_LAST_VICTIM); sync_notify(PIPE_MTE2, PIPE_MTE1, 2);\n"
      << "    sync_wait(PIPE_FIX, PIPE_M, 1); aic_wait_both(PIPE_MTE1, 6u); sync_wait(PIPE_MTE2, PIPE_MTE1, 2);\n"
      << "    gemm_nt_l1<BQ, BKV, D, 128>(l0c_o, reinterpret_cast<__cbuf__ InT*>(kL1POff), reinterpret_cast<__cbuf__ InT*>(kL1VOff), true, 0, " << uf << "); aic_sig_both(PIPE_MTE1, 4u); sync_notify(PIPE_MTE1, PIPE_MTE2, 2);" << m2fix1 << "\n"
      << "    aic_wait_both(PIPE_FIX, 8u); l0c2ub_f32(reinterpret_cast<__ubuf__ float*>(kUbPVOff), l0c_o, BQ, D, D, BQ, asc_dual_dst_mode::DUAL_DST_SPLIT_M, " << uf << ", true); aic_sig_both(PIPE_FIX, 9u); sync_notify(PIPE_FIX, PIPE_M, 1);\n"
      << "  }\n"
      << "  sync_wait(PIPE_MTE1, PIPE_MTE2, 0); sync_wait(PIPE_MTE1, PIPE_MTE2, 2); sync_wait(PIPE_MTE1, PIPE_MTE2, 4); sync_wait(PIPE_FIX, PIPE_M, 0); sync_wait(PIPE_FIX, PIPE_M, 1); aic_wait_both(PIPE_FIX, 0); aic_wait_both(PIPE_FIX, 8); }\n";
  } else {
    b << "  auto load_q = [&](int32_t tid, uint8_t qs) __aicore__ { if (tid >= total_tiles) return; D2Step ts = make_step(tid, 0, 0, 0); sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<uint8_t>(4 + qs));\n"
      << "  load_nd_padded<BQ, D>(reinterpret_cast<__cbuf__ InT*>(kL1QOff + qs * kQBytes), buf_0 + ts.qo, static_cast<int64_t>(ts.qm) * BQ, s_q, static_cast<uint64_t>(sqm), asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM); sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<uint8_t>(4 + qs)); };\n"
      << "  auto load_k = [&](const D2Step &st) __aicore__ { if (!st.valid) return; const uint8_t sl = static_cast<uint8_t>(st.step & 1); sync_wait(PIPE_MTE1, PIPE_MTE2, sl);\n"
      << "  load_nd_padded<BKV, D>(reinterpret_cast<__cbuf__ InT*>(kL1KOff + sl * kKVBytes), buf_1 + st.kvo, static_cast<int64_t>(st.kv_idx) * BKV, s_kv, static_cast<uint64_t>(skn), asc_load_l2_cache_mode::NORMAL_LAST_VICTIM); sync_notify(PIPE_MTE2, PIPE_MTE1, sl); };\n"
      << "  auto load_v = [&](const D2Step &st) __aicore__ { if (!st.valid) return; const uint8_t sl = static_cast<uint8_t>(st.step & 1); sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<uint8_t>(2 + sl));\n"
      << "  load_dn_padded<BKV, D>(reinterpret_cast<__cbuf__ InT*>(kL1VOff + sl * kKVBytes), buf_2 + st.kvo, static_cast<int64_t>(st.kv_idx) * BKV, s_kv, static_cast<uint64_t>(skn), asc_load_l2_cache_mode::NORMAL_LAST_VICTIM); sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<uint8_t>(2 + sl)); };\n"
      << "  if ASC_IS_AIC { __cc__ float* l0c_s = reinterpret_cast<__cc__ float*>(0); __cc__ float* l0c_o = reinterpret_cast<__cc__ float*>(BQ * BKV * 4);\n"
      << "  aic_sig_both(PIPE_MTE1, 4); for (uint8_t e = 0; e < 6; ++e) sync_notify(PIPE_MTE1, PIPE_MTE2, e); sync_notify(PIPE_FIX, PIPE_M, 0); sync_notify(PIPE_FIX, PIPE_M, 1);\n"
      << "  D2Step st = make_step(bid, 0, 0, 0), nxt = next_step(st); load_q(bid, 0); load_q(bid + grid, 1); load_k(st); load_v(st);\n"
      << "  while (st.valid) { const uint8_t sl = static_cast<uint8_t>(st.step & 1), qs = static_cast<uint8_t>(st.q_iter & 1);\n"
      << "    if (st.kn == 0) sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<uint8_t>(4 + qs)); sync_wait(PIPE_FIX, PIPE_M, 0); sync_wait(PIPE_MTE2, PIPE_MTE1, sl);\n"
      << "    gemm_nt_l1<BQ, D, BKV, 64>(l0c_s, reinterpret_cast<__cbuf__ InT*>(kL1QOff + qs * kQBytes), reinterpret_cast<__cbuf__ InT*>(kL1KOff + sl * kKVBytes), true, 0, " << uf << "); sync_notify(PIPE_MTE1, PIPE_MTE2, sl);" << m2fix0 << "\n"
      << "    if (st.kn + 1 == st.num_kv) { sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<uint8_t>(4 + qs)); load_q(st.tid + 2 * grid, qs); } load_k(nxt);\n"
      << "    aic_wait_both(PIPE_FIX, 0u); l0c2ub_f32(reinterpret_cast<__ubuf__ float*>(kUbSOff), l0c_s, BQ, BKV, 1024, BQ, asc_dual_dst_mode::DUAL_DST_SPLIT_M, " << uf << ", false); aic_sig_both(PIPE_FIX, 2u); sync_notify(PIPE_FIX, PIPE_M, 0);\n"
      << "    sync_wait(PIPE_FIX, PIPE_M, 1); aic_wait_both(PIPE_MTE1, 6u); sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<uint8_t>(2 + sl));\n"
      << "    gemm_nt_l1<BQ, BKV, D, 128>(l0c_o, reinterpret_cast<__cbuf__ InT*>(kL1POff), reinterpret_cast<__cbuf__ InT*>(kL1VOff + sl * kKVBytes), true, 0, " << uf << "); aic_sig_both(PIPE_MTE1, 4u); sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<uint8_t>(2 + sl));" << m2fix1 << " load_v(nxt);\n"
      << "    aic_wait_both(PIPE_FIX, 8u); l0c2ub_f32(reinterpret_cast<__ubuf__ float*>(kUbPVOff), l0c_o, BQ, D, D, BQ, asc_dual_dst_mode::DUAL_DST_SPLIT_M, " << uf << ", true); aic_sig_both(PIPE_FIX, 9u); sync_notify(PIPE_FIX, PIPE_M, 1);\n"
      << "    st = nxt; nxt = next_step(nxt); }\n"
      << "  for (uint8_t e = 0; e < 6; ++e) sync_wait(PIPE_MTE1, PIPE_MTE2, e); sync_wait(PIPE_FIX, PIPE_M, 0); sync_wait(PIPE_FIX, PIPE_M, 1); aic_wait_both(PIPE_FIX, 0); aic_wait_both(PIPE_FIX, 8); }\n";
  }
  b << "  if ASC_IS_AIV { const int32_t sid = asc_get_sub_block_id();\n"
    << "  __ubuf__ InT* ub_ph0 = reinterpret_cast<__ubuf__ InT*>(kUbPH0Off); __ubuf__ InT* ub_ph1 = reinterpret_cast<__ubuf__ InT*>(kUbPH1Off);\n"
    << "  __ubuf__ float* ub_pv = reinterpret_cast<__ubuf__ float*>(kUbPVOff); __ubuf__ float* ub_o = reinterpret_cast<__ubuf__ float*>(kUbOAccOff);\n"
    << "  __ubuf__ int32_t* ub_cmr = reinterpret_cast<__ubuf__ int32_t*>(kUbCmrOff); __ubuf__ int32_t* ub_col = reinterpret_cast<__ubuf__ int32_t*>(kUbColOff); __ubuf__ float* ub_colf = reinterpret_cast<__ubuf__ float*>(kUbColfOff);\n"
    << "  __ubuf__ float* ub_s = reinterpret_cast<__ubuf__ float*>(kUbSOff); __ubuf__ float* ub_m = reinterpret_cast<__ubuf__ float*>(kUbMOff); __ubuf__ float* ub_l = reinterpret_cast<__ubuf__ float*>(kUbLOff);\n"
    << "  __ubuf__ float* ub_a = reinterpret_cast<__ubuf__ float*>(kUbAlphaOff); __ubuf__ float* ub_ar = reinterpret_cast<__ubuf__ float*>(kUbARowOff); __cbuf__ InT* l1_p = reinterpret_cast<__cbuf__ InT*>(kL1POff);\n"
    << "  init_idx_tables(ub_cmr, ub_col, ub_colf); intra_arrive(PIPE_V, 0); intra_arrive(PIPE_V, 8); sync_notify(PIPE_MTE3, PIPE_V, 0); sync_notify(PIPE_MTE3, PIPE_V, 1);\n"
    << "  for (D2Step st = make_step(bid, 0, 0, 0); st.valid; st = next_step(st)) {\n"
    << "    const bool fst = (st.kn == 0), is_last = (st.kn + 1 == st.num_kv);\n"
    << "    const int32_t qq = ((st.qm & 1) << 1) + sid, vcols = s_kv - st.kv_idx * BKV, rel_q = st.qm * BQ + sid * HALF_Q - st.kv_idx * BKV;\n"
    << "    intra_wait(PIPE_V, 2u); sync_wait(PIPE_MTE3, PIPE_V, 0);\n"
    << "    if constexpr (IS_SP3) { const float slope = sp_slopes[st.qh % h_q], sl16 = 16.0f * slope, bb = (st.kn != 0) ? (256.0f * slope) : 0.0f;\n"
    << "      const bool fast_sp3 = " << sp3Cond << ";\n"
    << "      if (fast_sp3) { if (fst) { if (st.is_curr) { if (qq==0) asc_vf_call<sp3_fast_p1_vf<InT,true,true,0>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_cmr,ub_colf,s_eff,two_cap,slope,sl16,bb); else if (qq==1) asc_vf_call<sp3_fast_p1_vf<InT,true,true,1>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_cmr,ub_colf,s_eff,two_cap,slope,sl16,bb); else if (qq==2) asc_vf_call<sp3_fast_p1_vf<InT,true,true,2>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_cmr,ub_colf,s_eff,two_cap,slope,sl16,bb); else asc_vf_call<sp3_fast_p1_vf<InT,true,true,3>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_cmr,ub_colf,s_eff,two_cap,slope,sl16,bb); }\n"
    << "      else { if (qq==0) asc_vf_call<sp3_fast_p1_vf<InT,true,false,0>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_cmr,ub_colf,s_eff,two_cap,slope,sl16,bb); else if (qq==1) asc_vf_call<sp3_fast_p1_vf<InT,true,false,1>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_cmr,ub_colf,s_eff,two_cap,slope,sl16,bb); else if (qq==2) asc_vf_call<sp3_fast_p1_vf<InT,true,false,2>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_cmr,ub_colf,s_eff,two_cap,slope,sl16,bb); else asc_vf_call<sp3_fast_p1_vf<InT,true,false,3>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_cmr,ub_colf,s_eff,two_cap,slope,sl16,bb); } }\n"
    << "      else { if (qq==0) asc_vf_call<sp3_fast_p1_vf<InT,false,true,0>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_cmr,ub_colf,s_eff,two_cap,slope,sl16,bb); else if (qq==1) asc_vf_call<sp3_fast_p1_vf<InT,false,true,1>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_cmr,ub_colf,s_eff,two_cap,slope,sl16,bb); else if (qq==2) asc_vf_call<sp3_fast_p1_vf<InT,false,true,2>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_cmr,ub_colf,s_eff,two_cap,slope,sl16,bb); else asc_vf_call<sp3_fast_p1_vf<InT,false,true,3>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_cmr,ub_colf,s_eff,two_cap,slope,sl16,bb); }\n"
    << "      sync_notify(PIPE_V, PIPE_MTE3, 0); sync_wait(PIPE_V, PIPE_MTE3, 0); intra_wait(PIPE_MTE3, 4u); asc_copy_ub2l1(l1_p + sid * 1024, ub_ph0, 8, 64, 0, 64); sync_notify(PIPE_MTE3, PIPE_V, 0); sync_wait(PIPE_MTE3, PIPE_V, 1);\n"
    << "      if (st.is_curr) { if (qq==0) asc_vf_call<sp3_fast_p2_vf<InT,true,0>>(ub_s,ub_ph1,ub_m,ub_l); else if (qq==1) asc_vf_call<sp3_fast_p2_vf<InT,true,1>>(ub_s,ub_ph1,ub_m,ub_l); else if (qq==2) asc_vf_call<sp3_fast_p2_vf<InT,true,2>>(ub_s,ub_ph1,ub_m,ub_l); else asc_vf_call<sp3_fast_p2_vf<InT,true,3>>(ub_s,ub_ph1,ub_m,ub_l); }\n"
    << "      else { if (qq==0) asc_vf_call<sp3_fast_p2_vf<InT,false,0>>(ub_s,ub_ph1,ub_m,ub_l); else if (qq==1) asc_vf_call<sp3_fast_p2_vf<InT,false,1>>(ub_s,ub_ph1,ub_m,ub_l); else if (qq==2) asc_vf_call<sp3_fast_p2_vf<InT,false,2>>(ub_s,ub_ph1,ub_m,ub_l); else asc_vf_call<sp3_fast_p2_vf<InT,false,3>>(ub_s,ub_ph1,ub_m,ub_l); }\n"
    << "      } else { if (fst) asc_vf_call<gen_mask256_p1_vf<InT,true,true,true,HAS_CAP>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_ar,ub_cmr,ub_col,s_eff,two_cap,slope,rel_q,WIN,vcols);\n"
    << "      else asc_vf_call<gen_mask256_p1_vf<InT,false,true,true,HAS_CAP>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_ar,ub_cmr,ub_col,s_eff,two_cap,slope,rel_q,WIN,vcols);\n"
    << "      sync_notify(PIPE_V, PIPE_MTE3, 0); sync_wait(PIPE_V, PIPE_MTE3, 0); intra_wait(PIPE_MTE3, 4u); asc_copy_ub2l1(l1_p + sid * 1024, ub_ph0, 8, 64, 0, 64); sync_notify(PIPE_MTE3, PIPE_V, 0); sync_wait(PIPE_MTE3, PIPE_V, 1); asc_vf_call<gen_mask256_p2_vf<InT>>(ub_s,ub_ph1,ub_m,ub_l); }\n"
    << "    } else { const bool is_diag = IS_CAUSAL && st.is_curr, full = (!is_diag) && (vcols >= BKV), fast_d = " << fa2Cond << ", fast_tail = (!is_diag) && (vcols < BKV) && (vcols > 0); const int32_t qb = (st.qm & 1) * BQ + sid * HALF_Q;\n"
    << "      if (full) { if (fst) asc_vf_call<sm256_p1_vf<InT,true,4>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_ar,sc_val); else asc_vf_call<sm256_p1_vf<InT,false,4>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_ar,sc_val); } else if (fast_d) {\n"
    << "      if (fst) { if (qq==0) asc_vf_call<fa2_diag4_p1_vf<InT,true,0>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_ar,ub_cmr,sc_val,qb); else if (qq==1) asc_vf_call<fa2_diag4_p1_vf<InT,true,1>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_ar,ub_cmr,sc_val,qb); else if (qq==2) asc_vf_call<fa2_diag4_p1_vf<InT,true,2>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_ar,ub_cmr,sc_val,qb); else asc_vf_call<fa2_diag4_p1_vf<InT,true,3>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_ar,ub_cmr,sc_val,qb); }\n"
    << "      else { if (qq==0) asc_vf_call<fa2_diag4_p1_vf<InT,false,0>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_ar,ub_cmr,sc_val,qb); else if (qq==1) asc_vf_call<fa2_diag4_p1_vf<InT,false,1>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_ar,ub_cmr,sc_val,qb); else if (qq==2) asc_vf_call<fa2_diag4_p1_vf<InT,false,2>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_ar,ub_cmr,sc_val,qb); else asc_vf_call<fa2_diag4_p1_vf<InT,false,3>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_ar,ub_cmr,sc_val,qb); }\n"
    << "      } else if (fast_tail) { if (fst) asc_vf_call<tail_mask256_p1_vf<InT,true>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_ar,ub_col,sc_val,vcols); else asc_vf_call<tail_mask256_p1_vf<InT,false>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_ar,ub_col,sc_val,vcols); }\n"
    << "      else { if (fst) asc_vf_call<gen_mask256_p1_vf<InT,true,IS_CAUSAL,false,false>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_ar,ub_cmr,ub_col,sc_val,0.0f,0.0f,rel_q,0,vcols); else asc_vf_call<gen_mask256_p1_vf<InT,false,IS_CAUSAL,false,false>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_ar,ub_cmr,ub_col,sc_val,0.0f,0.0f,rel_q,0,vcols); }\n"
    << "      sync_notify(PIPE_V, PIPE_MTE3, 0); sync_wait(PIPE_V, PIPE_MTE3, 0); intra_wait(PIPE_MTE3, 4u); asc_copy_ub2l1(l1_p + sid * 1024, ub_ph0, 8, 64, 0, 64); sync_notify(PIPE_MTE3, PIPE_V, 0); sync_wait(PIPE_MTE3, PIPE_V, 1);\n"
    << "      if (full) asc_vf_call<sm256_p2_vf<InT,4>>(ub_s,ub_ph1,ub_m,ub_l,sc_val); else if (fast_d) { if (qq==0) asc_vf_call<fa2_diag4_p2_vf<InT,0>>(ub_s,ub_ph1,ub_m,ub_l,ub_cmr,sc_val,qb); else if (qq==1) asc_vf_call<fa2_diag4_p2_vf<InT,1>>(ub_s,ub_ph1,ub_m,ub_l,ub_cmr,sc_val,qb); else if (qq==2) asc_vf_call<fa2_diag4_p2_vf<InT,2>>(ub_s,ub_ph1,ub_m,ub_l,ub_cmr,sc_val,qb); else asc_vf_call<fa2_diag4_p2_vf<InT,3>>(ub_s,ub_ph1,ub_m,ub_l,ub_cmr,sc_val,qb); }\n"
    << "      else if (fast_tail) asc_vf_call<tail_mask256_p2_vf<InT>>(ub_s,ub_ph1,ub_m,ub_l,ub_col,sc_val,vcols); else asc_vf_call<gen_mask256_p2_vf<InT>>(ub_s,ub_ph1,ub_m,ub_l); }\n"
    << "    intra_arrive(PIPE_V, 0u); sync_notify(PIPE_V, PIPE_MTE3, 1); sync_wait(PIPE_V, PIPE_MTE3, 1); asc_copy_ub2l1(l1_p + sid * 1024 + 8 * 2048, ub_ph1, 8, 64, 0, 64); intra_arrive(PIPE_MTE3, 6u); sync_notify(PIPE_MTE3, PIPE_V, 1);\n"
    << "    intra_wait(PIPE_V, 9u);\n"
    << "    if (!is_last) { if (fst) asc_vf_call<o_upd_prebrc_vf<D, true>>(ub_o, ub_pv, ub_ar); else asc_vf_call<o_upd_prebrc_vf<D, false>>(ub_o, ub_pv, ub_ar); intra_arrive(PIPE_V, 8u); }\n"
    << "    else { sync_wait(PIPE_MTE3, PIPE_V, 1); __ubuf__ float* ub_lse = reinterpret_cast<__ubuf__ float*>(kUbLseOff);\n"
    << "      if (fst) asc_vf_call<o_fused_fin_vf<D, InT, true, HAS_LSE>>(ub_ph1, ub_o, ub_pv, ub_l, ub_a, ub_ar, reinterpret_cast<__ubuf__ float*>(kUbARowOff + 4096u), ub_m, ub_lse);\n"
    << "      else asc_vf_call<o_fused_fin_vf<D, InT, false, HAS_LSE>>(ub_ph1, ub_o, ub_pv, ub_l, ub_a, ub_ar, reinterpret_cast<__ubuf__ float*>(kUbARowOff + 4096u), ub_m, ub_lse);\n"
    << "      intra_arrive(PIPE_V, 8u); sync_notify(PIPE_V, PIPE_MTE3, 1); sync_wait(PIPE_V, PIPE_MTE3, 1); store_o_tile<HALF_Q, D>(buf_3 + st.qo, ub_ph1, st.qm * BQ + sid * HALF_Q, s_q, static_cast<uint64_t>(sqm));\n"
    << "      if constexpr (HAS_LSE) { const int32_t lr0 = st.qm * BQ + sid * HALF_Q, lv = s_q - lr0; if (lv > 0) ub2gm_1d(lse_out + static_cast<int64_t>(st.qh) * s_q + lr0, ub_lse, static_cast<uint32_t>(lv < HALF_Q ? lv : HALF_Q), asc_store_l2_cache_mode::NOTALLOC_CLEAN); }\n"
    << "      sync_notify(PIPE_MTE3, PIPE_V, 1); } }\n"
    << "  sync_wait(PIPE_MTE3, PIPE_V, 0); sync_wait(PIPE_MTE3, PIPE_V, 1); intra_wait(PIPE_MTE3, 4); } }\n";
  return b.str();
}

EmitterResult emitDepth2Ring(func::FuncOp fn, DictionaryAttr lp, bool isSp3) {
  auto abl = fn->getAttrOfType<DictionaryAttr>("ascend950.ablation_opts");
  bool ablDepth1 = gBool(abl, "attn_depth1_serial", false);
  bool ablNoUf = gBool(abl, "attn_disable_unit_flag", false);
  bool ablNoPrefetch = gBool(abl, "attn_disable_l1_prefetch", false);
  bool ablNoFastSm = gBool(abl, "attn_disable_fast_score_mod", false);
  std::string fnName = sanitizeIdent(fn.getSymName()); auto params = getParams(fn);
  int64_t d = gI64(lp, "head_dim", 128), gqa = isSp3 ? 1 : gI64(lp, "gqa_group", 1), win = gI64(lp, "window_size", 256);
  double cap = gF64(lp, "softcap", 0.0); bool isCausal = isSp3 || gBool(lp, "is_causal", true), hasCap = isSp3 && (cap > 0.0);
  bool hasLse = !isSp3 && gBool(lp, "has_lse", false);
  StringRef dtype = gStr(lp, "dtype", "bf16_f32"); std::string inTy = (dtype == "f32_f32") ? "float" : ((dtype == "f16_f32") ? "half" : "bfloat16_t");
  llvm::SmallVector<std::string> sc; for (auto &p : params) if (!p.isMem) sc.push_back(p.name);
  std::string sLen = sc.size() > 0 ? sc[0] : "4096", hQ = sc.size() > 1 ? sc[1] : "16";
  std::string sQb = isSp3 ? (sc.size() > 2 ? sc[2] : "0") : (sc.size() >= 9 ? sc[2] : "0");
  std::string sQh = isSp3 ? (sc.size() > 3 ? sc[3] : "0") : (sc.size() >= 9 ? sc[3] : (sc.size() >= 7 ? sc[2] : "0"));
  std::string sQm = isSp3 ? (sc.size() > 4 ? sc[4] : std::to_string(d)) : (sc.size() >= 9 ? sc[4] : (sc.size() >= 7 ? sc[3] : std::to_string(d)));
  std::string sKb = isSp3 ? sQb : (sc.size() >= 9 ? sc[5] : "0"), sKh = isSp3 ? sQh : (sc.size() >= 9 ? sc[6] : (sc.size() >= 7 ? sc[4] : "0"));
  std::string sKn = isSp3 ? sQm : (sc.size() >= 9 ? sc[7] : (sc.size() >= 7 ? sc[5] : std::to_string(d))), scale = !sc.empty() ? sc.back() : "0.0883883476f";
  int64_t l1B = (d == 128) ? 458752 : 294912, l0cB = (d == 128) ? 262144 : 196608, ubPVB = 64 * d * 4;
  int64_t ubOOff = 163840 + ubPVB, ubAROff = ubOOff + ubPVB, ubMOff = ubAROff + 8192, ubLOff = ubMOff + 1024, ubAOff = ubLOff + 1024;
  int64_t ubCmrOff = ubAOff + 1024, ubColOff = ubCmrOff + 256, ubColfOff = ubColOff + 256, ubLseOff = ubColfOff + 256, ubTot = ubLseOff + (hasLse ? 512 : 0);
  std::string bodyStr;
  if (ablDepth1) {
    bodyStr = emitDepth1SerialBody(ablNoUf, ablNoPrefetch, ablNoFastSm);
  } else {
    bodyStr = kDepth2RingBody;
    if (ablNoFastSm) {
      auto repl = [&](const std::string &from, const std::string &to) {
        size_t pos = bodyStr.find(from);
        if (pos != std::string::npos) bodyStr.replace(pos, from.size(), to);
      };
      repl("const bool fast_sp3 = HAS_CAP && (WIN == 256) && ((s_q & 255) == 0);", "const bool fast_sp3 = false;");
      repl("fast_d = is_diag && ((s_kv & 255) == 0)", "fast_d = false");
    }
    if (ablNoUf) {
      std::string from = "asc_unit_flag_mode::ENABLE_UPDATE", to = "asc_unit_flag_mode::DISABLE";
      for (size_t pos = 0; (pos = bodyStr.find(from, pos)) != std::string::npos; pos += to.size())
        bodyStr.replace(pos, from.size(), to);
      auto ins = [&](const std::string &anchor, const std::string &extra) {
        size_t pos = bodyStr.find(anchor);
        if (pos != std::string::npos) bodyStr.insert(pos, extra);
      };
      ins("aic_wait_both(PIPE_FIX, 0u + sl);", "sync_notify(PIPE_M, PIPE_FIX, 0); sync_wait(PIPE_M, PIPE_FIX, 0); ");
      ins("aic_wait_both(PIPE_FIX, 8u);", "sync_notify(PIPE_M, PIPE_FIX, 1); sync_wait(PIPE_M, PIPE_FIX, 1); ");
    }
  }
  std::ostringstream os;
  os << kPreamble << kDepth2Helpers << "\n" << buildSig("__mix__(1, 2)", fnName, params) << " {\n"
     << "  asc_init(); using InT = " << inTy << ";\n"
     << "  constexpr int32_t BQ = 128; constexpr int32_t HALF_Q = 64; constexpr int32_t BKV = 256; constexpr int32_t D = " << d << "; constexpr int32_t GQA = " << gqa << "; constexpr int32_t WIN = " << win << ";\n"
     << "  constexpr bool IS_SP3 = " << (isSp3 ? "true" : "false") << "; constexpr bool IS_CAUSAL = " << (isCausal ? "true" : "false") << "; constexpr bool HAS_CAP = " << (hasCap ? "true" : "false") << "; constexpr bool HAS_LSE = " << (hasLse ? "true" : "false") << ";\n"
     << "  constexpr uint32_t kQBytes = BQ*D*2u; constexpr uint32_t kKVBytes = BKV*D*2u; constexpr uint32_t kPBytes = BQ*BKV*2u;\n"
     << "  constexpr uint32_t kL1QOff = 0u; constexpr uint32_t kL1KOff = 2u*kQBytes; constexpr uint32_t kL1VOff = kL1KOff + 2u*kKVBytes; constexpr uint32_t kL1POff = kL1VOff + 2u*kKVBytes;\n"
     << "  constexpr uint32_t kUbSOff = 0u; constexpr uint32_t kUbPH0Off = 131072u; constexpr uint32_t kUbPH1Off = 147456u; constexpr uint32_t kUbPVOff = 163840u;\n"
     << "  constexpr uint32_t kUbOAccOff = " << ubOOff << "u; constexpr uint32_t kUbARowOff = " << ubAROff << "u; constexpr uint32_t kUbMOff = " << ubMOff << "u; constexpr uint32_t kUbLOff = " << ubLOff << "u; constexpr uint32_t kUbAlphaOff = " << ubAOff << "u; constexpr uint32_t kUbCmrOff = " << ubCmrOff << "u; constexpr uint32_t kUbColOff = " << ubColOff << "u; constexpr uint32_t kUbColfOff = " << ubColfOff << "u; constexpr uint32_t kUbLseOff = " << ubLseOff << "u;\n"
     << "  const int32_t s_q = static_cast<int32_t>(" << sLen << "), h_q = static_cast<int32_t>(" << hQ << ");\n"
     << "  const int64_t sqb = static_cast<int64_t>(" << sQb << "), sqh = static_cast<int64_t>(" << sQh << "), sqm = static_cast<int64_t>(" << sQm << ");\n"
     << "  const int64_t skb = static_cast<int64_t>(" << sKb << "), skh = static_cast<int64_t>(" << sKh << "), skn = static_cast<int64_t>(" << sKn << ");\n"
     << "  const float sc_val = static_cast<float>(" << scale << "), cap_val = " << fmtFloat(cap) << ", two_cap = 2.0f * cap_val, s_eff = HAS_CAP ? (-2.0f * sc_val / cap_val) : sc_val;\n"
     << "  __gm__ float* sp_slopes = " << (isSp3 ? "buf_4" : "reinterpret_cast<__gm__ float*>(0)") << ";\n"
     << "  __gm__ float* lse_out = " << (hasLse ? "buf_4" : "reinterpret_cast<__gm__ float*>(0)") << "; (void)lse_out;\n"
     << "  const int32_t bh_q = (total_rows > 0 && s_q > 0) ? (total_rows / s_q) : h_q;\n"
     << "  const int32_t s_kv = (!IS_CAUSAL && skn == D && skh >= D && (skh % D == 0) && (skh / D) <= 65536) ? static_cast<int32_t>(skh / D) : s_q;\n"
     << "  const int32_t num_q_tiles = (s_q + BQ - 1) / BQ, max_kv_tiles = (s_kv + BKV - 1) / BKV, total_tiles = bh_q * num_q_tiles;\n"
     << "  const int32_t bid = static_cast<int32_t>(block_idx), grid = static_cast<int32_t>(block_num);\n"
     << "  if (bid >= total_tiles || s_q <= 0 || s_kv <= 0) return;\n" << bodyStr;
  JsonObj meta; const char *br = isSp3 ? "hybrid_nz_score_mod_3in1" : "hybrid_nz_continuous_fa2";
  meta.str("entry_name", fnName).str("arch", "dav-3510").str("core_kind", "mix").str("skeleton", "StaggeredChainedRing")
      .boolean("enable_nz2nd", false).str("vector_mode", "simd").str("dtype", dtype).i64("bm", 128).i64("bn", 256).i64("bk", d)
      .i64("row_elems", d).i64("l1_bytes", l1B).i64("l0a_bytes", 16384).i64("l0b_bytes", 32768).i64("l0c_bytes", l0cB)
      .i64("used_ub_bytes", ubTot).i64("ub_ceiling_bytes", kUbSimdCeilingBytes).i64("dyn_ubuf_size", 0).i64("default_block_dim", kNumAicCores);
  return finishRes(os.str(), meta, isSp3 ? "sparse_attention" : "flash_attention", "asc950_attn_depth2_hybrid_nz", br, "Depth-2 QK^T(k+3)||PV(k) + async ub_P_h0/h1 + fused O_finalize");
}

constexpr const char *kCsrHelpersAndBody = R"ASC(
  __simd_vf__ inline void zero_16k_vf(__ubuf__ float* __restrict__ ub_z) { uint32_t m64 = 64; vector_bool mask64 = asc_update_mask_b32(m64); vector_float vz = asc_duplicate_scalar(0.0f);
  for (int32_t i = 0; i < 64; ++i) asc_storealign(ub_z + i * 64, vz, mask64); }
  template <typename InT> __aicore__ inline void csr_load_k4(__cbuf__ InT* dst, __gm__ InT* kh, __gm__ int32_t* idx_p, int32_t sb0, int32_t vblks, int32_t s_q, uint64_t skn) {
  const int32_t last_b = idx_p[sb0 + vblks - 1]; for (int32_t j = 0; j < 4; ++j) { const int32_t bi = (j < vblks) ? idx_p[sb0 + j] : last_b;
  const int64_t r0 = static_cast<int64_t>(bi) * 64; const int32_t v = s_q - static_cast<int32_t>(r0);
  if (v >= 64) gm2l1_nd2nz_strided(dst + j * 64 * 16, kh + r0 * static_cast<int64_t>(skn), 64, 128, skn, 256, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM); else {
  if (v > 0) gm2l1_nd2nz_strided(dst + j * 64 * 16, kh + r0 * static_cast<int64_t>(skn), static_cast<uint16_t>(v), 128, skn, 256, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
  const uint16_t pad = static_cast<uint16_t>(s_q < 16 ? (s_q > 0 ? s_q : 1) : 16);
  for (int32_t r16 = ((v > 0 ? v : 0) + 15) & ~15; r16 < 64; r16 += 16) gm2l1_nd2nz_strided(dst + (j * 64 + r16) * 16, kh, pad, 128, skn, 256, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM); } } }
  template <typename InT> __aicore__ inline void csr_load_k2(__cbuf__ InT* dst, __gm__ InT* kh, __gm__ int32_t* idx_p, int32_t sb0, int32_t vblks, int32_t s_q, uint64_t skn) {
  const int32_t last_b = idx_p[sb0 + vblks - 1]; for (int32_t j = 0; j < 2; ++j) { const int32_t bi = (j < vblks) ? idx_p[sb0 + j] : last_b;
  const int64_t r0 = static_cast<int64_t>(bi) * 64; const int32_t v = s_q - static_cast<int32_t>(r0);
  if (v >= 64) gm2l1_nd2nz_strided(dst + j * 64 * 16, kh + r0 * static_cast<int64_t>(skn), 64, 128, skn, 128, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM); else {
  if (v > 0) gm2l1_nd2nz_strided(dst + j * 64 * 16, kh + r0 * static_cast<int64_t>(skn), static_cast<uint16_t>(v), 128, skn, 128, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
  const uint16_t pad = static_cast<uint16_t>(s_q < 16 ? (s_q > 0 ? s_q : 1) : 16);
  for (int32_t r16 = ((v > 0 ? v : 0) + 15) & ~15; r16 < 64; r16 += 16) gm2l1_nd2nz_strided(dst + (j * 64 + r16) * 16, kh, pad, 128, skn, 128, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM); } } }
  template <typename InT> __aicore__ inline void csr_load_v4(__cbuf__ InT* dst, __gm__ InT* vh, __gm__ int32_t* idx_p, int32_t sb0, int32_t vblks, int32_t s_q, uint64_t skn) { const int32_t last_b = idx_p[sb0 + vblks - 1];
  for (int32_t j = 0; j < 4; ++j) { const int32_t bi = (j < vblks) ? idx_p[sb0 + j] : last_b; load_dn_padded<64, 128>(dst + j * 64 * 128, vh, static_cast<int64_t>(bi) * 64, s_q, skn, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM); } }
  template <typename InT> __aicore__ inline void csr_load_v2(__cbuf__ InT* dst, __gm__ InT* vh, __gm__ int32_t* idx_p, int32_t sb0, int32_t vblks, int32_t s_q, uint64_t skn) { const int32_t last_b = idx_p[sb0 + vblks - 1];
  for (int32_t j = 0; j < 2; ++j) { const int32_t bi = (j < vblks) ? idx_p[sb0 + j] : last_b; load_dn_padded<64, 128>(dst + j * 64 * 128, vh, static_cast<int64_t>(bi) * 64, s_q, skn, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM); } }
)ASC";

constexpr const char *kCsrMainBody = R"ASC(
  const int32_t nb = (s_q + 63) / 64, num_pairs = (nb + 1) / 2, total_pairs = bh_q * num_pairs; const int32_t bid = static_cast<int32_t>(block_idx), grid = static_cast<int32_t>(block_num); if (s_q <= 0 || total_pairs <= 0) return;
  bool is_1d_ptr = false; int32_t max_keep = KNOWN_MAX_KEEP;
  if constexpr (KNOWN_MAX_KEEP == 0) {
    is_1d_ptr = (buf_4[0] == 0);
    if (is_1d_ptr) { for (int32_t i = 0; i < nb; ++i) if (buf_4[i] > buf_4[i + 1]) { is_1d_ptr = false; break; } if (is_1d_ptr && buf_4[nb] == 0) is_1d_ptr = false; }
    if (!is_1d_ptr) {
      const int32_t sn = bh_q * nb;
      int32_t m0 = 0, m1 = 0, m2 = 0, m3 = 0, i = 0;
      for (; i + 4 <= sn; i += 4) {
        const int32_t v0 = buf_4[i], v1 = buf_4[i + 1], v2 = buf_4[i + 2], v3 = buf_4[i + 3];
        if (v0 > m0) m0 = v0; if (v1 > m1) m1 = v1; if (v2 > m2) m2 = v2; if (v3 > m3) m3 = v3;
      }
      max_keep = (m0 > m1) ? m0 : m1; const int32_t m23 = (m2 > m3) ? m2 : m3; if (m23 > max_keep) max_keep = m23;
      for (; i < sn; ++i) { const int32_t v = buf_4[i]; if (v > max_keep) max_keep = v; }
    }
  }
  const bool aligned_64 = ((s_q & 63) == 0); bool local_has_zero = false;
  auto row_info = [&](int32_t qh, int32_t rl, int32_t &cnt, __gm__ int32_t* &ip) __aicore__ { if (rl >= nb) { cnt = 0; ip = buf_5; return; } if (is_1d_ptr) { cnt = buf_4[rl + 1] - buf_4[rl]; ip = buf_5 + static_cast<int64_t>(buf_4[rl]); }
  else { const int32_t r = qh * nb + rl; cnt = buf_4[r]; ip = buf_5 + static_cast<int64_t>(r) * max_keep; } };
  auto head_off = [&](int32_t qh) __aicore__ -> int64_t { const int32_t bi = qh / h_q, hl = qh - bi * h_q; return static_cast<int64_t>(bi) * sqb + static_cast<int64_t>(hl) * sqh; };
  struct CsrSub { int32_t pid, sub, qh, qp, rl, cnt, nsb, wmask; int64_t ho; __gm__ int32_t* ip; bool valid; };
  auto find_sub = [&](int32_t pid, int32_t sub) __aicore__ -> CsrSub {
    while (pid < total_pairs) {
      const int32_t qh = pid / num_pairs, qp = ((pid - qh * num_pairs) + qh * 7) % num_pairs;
      int32_t c0 = 0, c1 = 0; __gm__ int32_t *p0 = buf_5, *p1 = buf_5; row_info(qh, qp * 2, c0, p0); row_info(qh, qp * 2 + 1, c1, p1);
      if (c0 <= 0 || (qp * 2 + 1 < nb && c1 <= 0)) local_has_zero = true;
      bool eq = (qp * 2 + 1 < nb) && (c0 == c1); if (eq) { for (int32_t j = 0; j < c0; ++j) if (p0[j] != p1[j]) { eq = false; break; } }
      const int64_t ho = head_off(qh);
      if (eq) { if (sub == 0 && c0 > 0) return {pid, 1, qh, qp, qp * 2, c0, (c0 + 3) >> 2, 3, ho, p0, true}; }
      else { if (sub == 0) { if (c0 > 0) return {pid, 0, qh, qp, qp * 2, c0, (c0 + 3) >> 2, 1, ho, p0, true}; sub = 1; }
             if (sub == 1 && c1 > 0) return {pid, 1, qh, qp, qp * 2 + 1, c1, (c1 + 3) >> 2, 2, ho, p1, true}; }
      pid += grid; sub = 0;
    }
    return {0, 0, 0, 0, 0, 0, 0, 0, 0, buf_5, false};
  };
  auto adv_sub = [&](const CsrSub &c) __aicore__ -> CsrSub { if (!c.valid) return c; return find_sub((c.sub == 0) ? c.pid : (c.pid + grid), (c.sub == 0) ? 1 : 0); };
  struct CsrStep { CsrSub cs; int32_t sb, vb, q_iter, step; bool valid; };
  auto make_step = [&](const CsrSub &cs, int32_t sb, int32_t qi, int32_t stp) __aicore__ -> CsrStep {
    if (!cs.valid) return {cs, 0, 0, qi, stp, false};
    const int32_t rem = cs.cnt - sb * 4; return {cs, sb, (rem >= 4) ? 4 : rem, qi, stp, true};
  };
  auto next_step = [&](const CsrStep &c) __aicore__ -> CsrStep {
    if (!c.valid) return c;
    if (c.sb + 1 < c.cs.nsb) return make_step(c.cs, c.sb + 1, c.q_iter, c.step + 1);
    CsrSub ns = adv_sub(c.cs); return make_step(ns, 0, c.q_iter + 1, c.step + 1);
  };
  CsrSub q0 = find_sub(bid, 0);
  if ASC_IS_AIC { if (q0.valid) {
    __cc__ float* l0c_s = reinterpret_cast<__cc__ float*>(0); __cc__ float* l0c_o = reinterpret_cast<__cc__ float*>(128 * 256 * 4);
    aic_sig_both(PIPE_MTE1, 4); aic_sig_both(PIPE_MTE1, 5); for (uint8_t e = 0; e < 6; ++e) sync_notify(PIPE_MTE1, PIPE_MTE2, e);
    sync_notify(PIPE_FIX, PIPE_M, 0); sync_notify(PIPE_FIX, PIPE_M, 1); sync_notify(PIPE_FIX, PIPE_M, 2);
    CsrSub q1 = adv_sub(q0), q_pf = adv_sub(q1);
    auto load_q = [&](const CsrSub &cs, uint8_t qs) __aicore__ { if (!cs.valid) return; sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<uint8_t>(4 + qs));
      load_nd_padded<128, 128>(reinterpret_cast<__cbuf__ InT*>(kL1QOff + qs * kQBytes), buf_0 + cs.ho, static_cast<int64_t>(cs.qp) * 128, s_q, static_cast<uint64_t>(sqm), asc_load_l2_cache_mode::NOTALLOC_KEEP);
      sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<uint8_t>(4 + qs)); };
    auto load_k = [&](const CsrStep &st) __aicore__ { if (!st.valid) return; const uint8_t sl = static_cast<uint8_t>(st.step & 1); const bool half = aligned_64 && (st.vb <= 2);
      sync_wait(PIPE_MTE1, PIPE_MTE2, sl);
      if (half) csr_load_k2(reinterpret_cast<__cbuf__ InT*>(kL1KOff + sl * kKVBytes), buf_1 + st.cs.ho, st.cs.ip, st.sb * 4, st.vb, s_q, static_cast<uint64_t>(sqm));
      else      csr_load_k4(reinterpret_cast<__cbuf__ InT*>(kL1KOff + sl * kKVBytes), buf_1 + st.cs.ho, st.cs.ip, st.sb * 4, st.vb, s_q, static_cast<uint64_t>(sqm));
      sync_notify(PIPE_MTE2, PIPE_MTE1, sl); };
    auto load_v = [&](const CsrStep &st) __aicore__ { if (!st.valid) return; const uint8_t sl = static_cast<uint8_t>(st.step & 1); const bool half = aligned_64 && (st.vb <= 2);
      sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<uint8_t>(2 + sl));
      if (half) csr_load_v2(reinterpret_cast<__cbuf__ InT*>(kL1VOff + sl * kKVBytes), buf_2 + st.cs.ho, st.cs.ip, st.sb * 4, st.vb, s_q, static_cast<uint64_t>(sqm));
      else      csr_load_v4(reinterpret_cast<__cbuf__ InT*>(kL1VOff + sl * kKVBytes), buf_2 + st.cs.ho, st.cs.ip, st.sb * 4, st.vb, s_q, static_cast<uint64_t>(sqm));
      sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<uint8_t>(2 + sl)); };
    auto run_qkt = [&](const CsrStep &st, const CsrStep &kpf) __aicore__ {
      const uint8_t sl = static_cast<uint8_t>(st.step & 1), qs = static_cast<uint8_t>(st.q_iter & 1); const bool half = aligned_64 && (st.vb <= 2);
      if (st.sb == 0) sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<uint8_t>(4 + qs)); sync_wait(PIPE_FIX, PIPE_M, 0); sync_wait(PIPE_MTE2, PIPE_MTE1, sl);
      if (half) gemm_nt_l1<128, 128, 128, 64>(l0c_s, reinterpret_cast<__cbuf__ InT*>(kL1QOff + qs * kQBytes), reinterpret_cast<__cbuf__ InT*>(kL1KOff + sl * kKVBytes), true, 0, asc_unit_flag_mode::ENABLE_UPDATE);
      else      gemm_nt_l1<128, 128, 256, 64>(l0c_s, reinterpret_cast<__cbuf__ InT*>(kL1QOff + qs * kQBytes), reinterpret_cast<__cbuf__ InT*>(kL1KOff + sl * kKVBytes), true, 0, asc_unit_flag_mode::ENABLE_UPDATE);
      sync_notify(PIPE_MTE1, PIPE_MTE2, sl);
      if (st.sb + 1 == st.cs.nsb) { sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<uint8_t>(4 + qs)); if (q_pf.valid) { load_q(q_pf, qs); q_pf = adv_sub(q_pf); } }
      load_k(kpf); aic_wait_both(PIPE_FIX, 0u + sl);
      l0c2ub_f32(reinterpret_cast<__ubuf__ float*>(kUbSOff + sl * 65536u), l0c_s, 128, half ? 128 : 256, 1024, 128, asc_dual_dst_mode::DUAL_DST_SPLIT_M, asc_unit_flag_mode::ENABLE_UPDATE, false);
      aic_sig_both(PIPE_FIX, 2u + sl); sync_notify(PIPE_FIX, PIPE_M, 0); };
    CsrStep ring[8]; ring[0] = make_step(q0, 0, 0, 0); for (int32_t k = 1; k < 6; ++k) ring[k] = next_step(ring[k - 1]);
    load_q(q0, 0); load_k(ring[0]); load_q(q1, 1); load_k(ring[1]);
    if (ring[0].valid) { run_qkt(ring[0], ring[2]); load_v(ring[0]); } if (ring[1].valid) { run_qkt(ring[1], ring[3]); load_v(ring[1]); } if (ring[2].valid) { run_qkt(ring[2], ring[4]); }
    int32_t s_cur = 0;
    while (ring[s_cur & 7].valid) {
      const CsrStep &pv_st = ring[s_cur & 7], &v_pf = ring[(s_cur + 2) & 7], &qk_st = ring[(s_cur + 3) & 7], &k_pf = ring[(s_cur + 5) & 7];
      const uint8_t s0 = static_cast<uint8_t>(pv_st.step & 1); const bool half = aligned_64 && (pv_st.vb <= 2); __cc__ float* l0c_o0 = l0c_o + s0 * (128 * 128);
      sync_wait(PIPE_FIX, PIPE_M, static_cast<uint8_t>(1 + s0)); aic_wait_both(PIPE_MTE1, 6u + s0); sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<uint8_t>(2 + s0));
      if (half) gemm_nt_l1<128, 128, 128, 128>(l0c_o0, reinterpret_cast<__cbuf__ InT*>(kL1POff + s0 * kPBytes), reinterpret_cast<__cbuf__ InT*>(kL1VOff + s0 * kKVBytes), true, 0, asc_unit_flag_mode::ENABLE_UPDATE);
      else      gemm_nt_l1<128, 256, 128, 128>(l0c_o0, reinterpret_cast<__cbuf__ InT*>(kL1POff + s0 * kPBytes), reinterpret_cast<__cbuf__ InT*>(kL1VOff + s0 * kKVBytes), true, 0, asc_unit_flag_mode::ENABLE_UPDATE);
      aic_sig_both(PIPE_MTE1, 4u + s0); sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<uint8_t>(2 + s0)); load_v(v_pf);
      aic_wait_both(PIPE_FIX, 8u); l0c2ub_f32(reinterpret_cast<__ubuf__ float*>(kUbPVOff), l0c_o0, 128, 128, 128, 128, asc_dual_dst_mode::DUAL_DST_SPLIT_M, asc_unit_flag_mode::ENABLE_UPDATE, true);
      aic_sig_both(PIPE_FIX, 9u); sync_notify(PIPE_FIX, PIPE_M, static_cast<uint8_t>(1 + s0));
      if (qk_st.valid) run_qkt(qk_st, k_pf);
      ring[(s_cur + 6) & 7] = next_step(ring[(s_cur + 5) & 7]); ++s_cur;
    }
    for (uint8_t e = 0; e < 6; ++e) sync_wait(PIPE_MTE1, PIPE_MTE2, e);
    sync_wait(PIPE_FIX, PIPE_M, 0); sync_wait(PIPE_FIX, PIPE_M, 1); sync_wait(PIPE_FIX, PIPE_M, 2);
    aic_wait_both(PIPE_FIX, 0); aic_wait_both(PIPE_FIX, 1); aic_wait_both(PIPE_FIX, 8);
  } }
  if ASC_IS_AIV { const int32_t sid = asc_get_sub_block_id();
    __ubuf__ InT* ub_ph0 = reinterpret_cast<__ubuf__ InT*>(kUbPH0Off); __ubuf__ InT* ub_ph1 = reinterpret_cast<__ubuf__ InT*>(kUbPH1Off);
    __ubuf__ float* ub_pv = reinterpret_cast<__ubuf__ float*>(kUbPVOff); __ubuf__ float* ub_o = reinterpret_cast<__ubuf__ float*>(kUbOAccOff);
    if (q0.valid) {
      __ubuf__ int32_t* ub_cmr = reinterpret_cast<__ubuf__ int32_t*>(kUbCmrOff); __ubuf__ int32_t* ub_col = reinterpret_cast<__ubuf__ int32_t*>(kUbColOff);
      if (!aligned_64) init_idx_tables(ub_cmr, ub_col, nullptr);
      intra_arrive(PIPE_V, 0); intra_arrive(PIPE_V, 1); intra_arrive(PIPE_V, 8);
      sync_notify(PIPE_MTE3, PIPE_V, 0); sync_notify(PIPE_MTE3, PIPE_V, 1);
      auto sb_vcols = [&](const CsrStep &st) __aicore__ -> int32_t {
        if (aligned_64) return st.vb * 64;
        const int32_t lv = s_q - st.cs.ip[st.sb * 4 + st.vb - 1] * 64; return (lv < 64) ? ((st.vb - 1) * 64 + (lv > 0 ? lv : 0)) : (st.vb * 64); };
      auto run_sm = [&](const CsrStep &st) __aicore__ {
        const uint8_t sl = static_cast<uint8_t>(st.step & 1), qs = static_cast<uint8_t>(st.q_iter & 1);
        const bool fst = (st.sb == 0), half = aligned_64 && (st.vb <= 2);
        __ubuf__ float* ub_s = reinterpret_cast<__ubuf__ float*>(kUbSOff + sl * 65536u); __ubuf__ float* ub_m = reinterpret_cast<__ubuf__ float*>(kUbMOff + qs * 512u);
        __ubuf__ float* ub_l = reinterpret_cast<__ubuf__ float*>(kUbLOff + qs * 512u); __ubuf__ float* ub_a = reinterpret_cast<__ubuf__ float*>(kUbAlphaOff + sl * 512u);
        __ubuf__ float* ub_ar = reinterpret_cast<__ubuf__ float*>(kUbARowOff + sl * 4096u); __cbuf__ InT* l1_p = reinterpret_cast<__cbuf__ InT*>(kL1POff + sl * kPBytes);
        intra_wait(PIPE_V, 2u + sl); sync_wait(PIPE_MTE3, PIPE_V, 0);
        if (half) {
          if (fst) { if (st.vb == 2) asc_vf_call<sm256_p1_vf<InT,true,2>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_ar,sc_val); else asc_vf_call<sm256_p1_vf<InT,true,1>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_ar,sc_val); }
          else     { if (st.vb == 2) asc_vf_call<sm256_p1_vf<InT,false,2>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_ar,sc_val); else asc_vf_call<sm256_p1_vf<InT,false,1>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_ar,sc_val); }
          intra_arrive(PIPE_V, 0u + sl); sync_notify(PIPE_V, PIPE_MTE3, 0); sync_wait(PIPE_V, PIPE_MTE3, 0); intra_wait(PIPE_MTE3, 4u + sl);
          asc_copy_ub2l1(l1_p + sid * 1024, ub_ph0, 8, 64, 0, 64); intra_arrive(PIPE_MTE3, 6u + sl); sync_notify(PIPE_MTE3, PIPE_V, 0);
        } else {
          const int32_t vc = sb_vcols(st);
          if (vc < st.vb * 64) { if (fst) asc_vf_call<gen_mask256_p1_vf<InT,true,false,false,false>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_ar,ub_cmr,ub_col,sc_val,0.0f,0.0f,0,0,vc); else asc_vf_call<gen_mask256_p1_vf<InT,false,false,false,false>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_ar,ub_cmr,ub_col,sc_val,0.0f,0.0f,0,0,vc); }
          else if (fst) { if (st.vb==4) asc_vf_call<sm256_p1_vf<InT,true,4>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_ar,sc_val); else if (st.vb==3) asc_vf_call<sm256_p1_vf<InT,true,3>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_ar,sc_val); else if (st.vb==2) asc_vf_call<sm256_p1_vf<InT,true,2>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_ar,sc_val); else asc_vf_call<sm256_p1_vf<InT,true,1>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_ar,sc_val); }
          else          { if (st.vb==4) asc_vf_call<sm256_p1_vf<InT,false,4>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_ar,sc_val); else if (st.vb==3) asc_vf_call<sm256_p1_vf<InT,false,3>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_ar,sc_val); else if (st.vb==2) asc_vf_call<sm256_p1_vf<InT,false,2>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_ar,sc_val); else asc_vf_call<sm256_p1_vf<InT,false,1>>(ub_s,ub_ph0,ub_m,ub_l,ub_a,ub_ar,sc_val); }
          sync_notify(PIPE_V, PIPE_MTE3, 0); sync_wait(PIPE_V, PIPE_MTE3, 0); intra_wait(PIPE_MTE3, 4u + sl); asc_copy_ub2l1(l1_p + sid * 1024, ub_ph0, 8, 64, 0, 64); sync_notify(PIPE_MTE3, PIPE_V, 0); sync_wait(PIPE_MTE3, PIPE_V, 1);
          if (vc < st.vb * 64) asc_vf_call<gen_mask256_p2_vf<InT>>(ub_s,ub_ph1,ub_m,ub_l); else if (st.vb==4) asc_vf_call<sm256_p2_vf<InT,4>>(ub_s,ub_ph1,ub_m,ub_l,sc_val); else if (st.vb==3) asc_vf_call<sm256_p2_vf<InT,3>>(ub_s,ub_ph1,ub_m,ub_l,sc_val); else if (st.vb==2) asc_vf_call<sm256_p2_vf<InT,2>>(ub_s,ub_ph1,ub_m,ub_l,sc_val); else asc_vf_call<sm256_p2_vf<InT,1>>(ub_s,ub_ph1,ub_m,ub_l,sc_val);
          intra_arrive(PIPE_V, 0u + sl); sync_notify(PIPE_V, PIPE_MTE3, 1); sync_wait(PIPE_V, PIPE_MTE3, 1);
          asc_copy_ub2l1(l1_p + sid * 1024 + 8 * 2048, ub_ph1, 8, 64, 0, 64); intra_arrive(PIPE_MTE3, 6u + sl); sync_notify(PIPE_MTE3, PIPE_V, 1);
        } };
      CsrStep ring[4]; ring[0] = make_step(q0, 0, 0, 0); ring[1] = next_step(ring[0]); ring[2] = next_step(ring[1]);
      if (ring[0].valid) run_sm(ring[0]); if (ring[1].valid) run_sm(ring[1]);
      int32_t s_cur = 0;
      while (ring[s_cur & 3].valid) {
        const CsrStep &o_st = ring[s_cur & 3], &sm_st = ring[(s_cur + 2) & 3];
        const uint8_t s0 = static_cast<uint8_t>(o_st.step & 1), qs0 = static_cast<uint8_t>(o_st.q_iter & 1);
        const bool is_last = (o_st.sb + 1 == o_st.cs.nsb);
        intra_wait(PIPE_V, 9u);
        if (!is_last) {
          if (o_st.sb == 0) asc_vf_call<o_upd_prebrc_vf<128, true>>(ub_o, ub_pv, reinterpret_cast<__ubuf__ float*>(kUbARowOff + s0 * 4096u));
          else              asc_vf_call<o_upd_prebrc_vf<128, false>>(ub_o, ub_pv, reinterpret_cast<__ubuf__ float*>(kUbARowOff + s0 * 4096u));
          intra_arrive(PIPE_V, 8u);
        } else {
          if ((o_st.cs.wmask & (1 << sid)) != 0) {
            sync_wait(PIPE_MTE3, PIPE_V, 1);
            if (o_st.sb == 0) asc_vf_call<o_fused_fin_vf<128, InT, true, false>>(ub_ph1, ub_o, ub_pv, reinterpret_cast<__ubuf__ float*>(kUbLOff + qs0 * 512u), reinterpret_cast<__ubuf__ float*>(kUbAlphaOff + s0 * 512u), reinterpret_cast<__ubuf__ float*>(kUbARowOff), reinterpret_cast<__ubuf__ float*>(kUbARowOff + 4096u), reinterpret_cast<__ubuf__ float*>(0), reinterpret_cast<__ubuf__ float*>(0));
            else              asc_vf_call<o_fused_fin_vf<128, InT, false, false>>(ub_ph1, ub_o, ub_pv, reinterpret_cast<__ubuf__ float*>(kUbLOff + qs0 * 512u), reinterpret_cast<__ubuf__ float*>(kUbAlphaOff + s0 * 512u), reinterpret_cast<__ubuf__ float*>(kUbARowOff), reinterpret_cast<__ubuf__ float*>(kUbARowOff + 4096u), reinterpret_cast<__ubuf__ float*>(0), reinterpret_cast<__ubuf__ float*>(0));
            intra_arrive(PIPE_V, 8u); sync_notify(PIPE_V, PIPE_MTE3, 1); sync_wait(PIPE_V, PIPE_MTE3, 1);
            store_o_tile<64, 128>(buf_3 + o_st.cs.ho, ub_ph1, o_st.cs.qp * 128 + sid * 64, s_q, static_cast<uint64_t>(sqm)); sync_notify(PIPE_MTE3, PIPE_V, 1);
          } else { intra_arrive(PIPE_V, 8u); }
        }
        if (sm_st.valid) run_sm(sm_st);
        ring[(s_cur + 3) & 3] = next_step(ring[(s_cur + 2) & 3]); ++s_cur;
      }
      sync_wait(PIPE_MTE3, PIPE_V, 0); sync_wait(PIPE_MTE3, PIPE_V, 1); intra_wait(PIPE_MTE3, 4); intra_wait(PIPE_MTE3, 5);
    }
    if (local_has_zero) {
      bool z_init = false;
      for (int32_t pid = bid; pid < total_pairs; pid += grid) {
        const int32_t qh = pid / num_pairs, qp = ((pid - qh * num_pairs) + qh * 7) % num_pairs, rl = qp * 2 + sid;
        if (rl < nb) { int32_t cnt = 0; __gm__ int32_t* ip = buf_5; row_info(qh, rl, cnt, ip); if (cnt <= 0) {
          if (!z_init) { asc_vf_call<zero_16k_vf>(reinterpret_cast<__ubuf__ float*>(ub_ph0)); sync_notify(PIPE_V, PIPE_MTE3, 3); sync_wait(PIPE_V, PIPE_MTE3, 3); z_init = true; }
          store_o_tile<64, 128>(buf_3 + head_off(qh), ub_ph0, rl * 64, s_q, static_cast<uint64_t>(sqm)); } }
      }
      if (z_init) asc_sync_pipe(PIPE_MTE3);
    }
  } }
)ASC";

EmitterResult emitCsrRing(func::FuncOp fn, DictionaryAttr lp) {
  std::string fnName = sanitizeIdent(fn.getSymName()); auto params = getParams(fn);
  StringRef dtype = gStr(lp, "dtype", "bf16_f32"); std::string inTy = (dtype == "f16_f32") ? "half" : "bfloat16_t";
  int64_t knownMaxKeep = gI64(fn->getAttrOfType<DictionaryAttr>("tenon.constexprs"), "MAX_KEEP", 0);
  llvm::SmallVector<std::string> sc; for (auto &p : params) if (!p.isMem) sc.push_back(p.name);
  std::string sLen = sc.size() > 0 ? sc[0] : "4096", hQ = sc.size() > 1 ? sc[1] : "16";
  std::string sQb = sc.size() > 2 ? sc[2] : "0", sQh = sc.size() > 3 ? sc[3] : "0", sQm = sc.size() > 4 ? sc[4] : "128", scale = !sc.empty() ? sc.back() : "0.0883883476f";
  std::ostringstream os;
  os << kPreamble << kCsrHelpersAndBody << "\n" << buildSig("__mix__(1, 2)", fnName, params) << " {\n"
     << "  asc_init(); using InT = " << inTy << "; constexpr int32_t KNOWN_MAX_KEEP = " << knownMaxKeep << ";\n"
     << "  constexpr uint32_t kQBytes = 32768u; constexpr uint32_t kKVBytes = 65536u; constexpr uint32_t kPBytes = 65536u;\n"
     << "  constexpr uint32_t kL1QOff = 0u; constexpr uint32_t kL1KOff = 65536u; constexpr uint32_t kL1VOff = 196608u; constexpr uint32_t kL1POff = 327680u;\n"
     << "  constexpr uint32_t kUbSOff = 0u; constexpr uint32_t kUbPH0Off = 131072u; constexpr uint32_t kUbPH1Off = 147456u; constexpr uint32_t kUbPVOff = 163840u; constexpr uint32_t kUbOAccOff = 196608u;\n"
     << "  constexpr uint32_t kUbARowOff = 229376u; constexpr uint32_t kUbMOff = 237568u; constexpr uint32_t kUbLOff = 238592u; constexpr uint32_t kUbAlphaOff = 239616u; constexpr uint32_t kUbCmrOff = 240640u; constexpr uint32_t kUbColOff = 240896u;\n"
     << "  const int32_t s_q = static_cast<int32_t>(" << sLen << "), h_q = static_cast<int32_t>(" << hQ << "), bh_q = (total_rows > 0 && s_q > 0) ? (total_rows / s_q) : h_q;\n"
     << "  const int64_t sqb = static_cast<int64_t>(" << sQb << "), sqh = static_cast<int64_t>(" << sQh << "), sqm = static_cast<int64_t>(" << sQm << ");\n"
     << "  const float sc_val = static_cast<float>(" << scale << ");\n" << kCsrMainBody;
  JsonObj meta;
  meta.str("entry_name", fnName).str("arch", "dav-3510").str("core_kind", "mix").str("skeleton", "StaggeredChainedRing")
      .boolean("enable_nz2nd", false).str("vector_mode", "simd").str("dtype", dtype).i64("bm", 128).i64("bn", 256).i64("bk", 128)
      .i64("row_elems", 128).i64("l1_bytes", 458752).i64("l0a_bytes", 16384).i64("l0b_bytes", 32768).i64("l0c_bytes", 262144)
      .i64("used_ub_bytes", 241152).i64("ub_ceiling_bytes", kUbSimdCeilingBytes).i64("dyn_ubuf_size", 0).i64("default_block_dim", kNumAicCores);
  return finishRes(os.str(), meta, "sparse_attention", "asc950_attn_csr_superblock", "hybrid_nz_csr_superblock", "4-block nz_c0_stride=256 CSR super-tiling + blk=64 pair coalescing");
}

constexpr const char *kDecodeStage1Helpers = R"ASC(
  __simd_vf__ inline void dec_zero_p_vf(__ubuf__ float* __restrict__ p_f32) { uint32_t m64 = 64; vector_bool mask64 = asc_update_mask_b32(m64); vector_float vz = asc_duplicate_scalar(0.0f);
  for (int32_t i = 0; i < 128; ++i) asc_storealign(p_f32 + i * 64, vz, mask64); } template <typename InT, int GQA, bool IS_FIRST, bool MASKED>
  __simd_vf__ inline void dec_sm_vf(__ubuf__ float* __restrict__ ub_s, __ubuf__ InT* __restrict__ ub_p, __ubuf__ float* __restrict__ ub_m, __ubuf__ float* __restrict__ ub_l, __ubuf__ float* __restrict__ ub_a, __ubuf__ int32_t* __restrict__ ub_col, float scale, int32_t vcols) {
  constexpr int kRg = (GQA + 3) / 4; uint32_t m64 = 64, m8 = 8, m4 = 4; vector_bool mask64 = asc_update_mask_b32(m64), mask8 = asc_update_mask_b32(m8), mask4 = asc_update_mask_b32(m4);
  vector_float vneg = asc_duplicate_scalar(-1.0e30f), vzero = asc_duplicate_scalar(0.0f); vector_int32_t vcol = asc_loadalign(ub_col);
  for (int32_t rg = 0; rg < kRg; ++rg) { const int32_t r = rg * 64; vector_float m0 = vneg, m1 = vneg; if constexpr (!MASKED) {
#pragma unroll
  for (int b = 0; b < 32; b += 2) { m0 = asc_max(m0, asc_loadalign(ub_s + (b+0)*256 + r), mask64); m1 = asc_max(m1, asc_loadalign(ub_s + (b+1)*256 + r), mask64); } } else {
  for (int b = 0; b < 32; ++b) m0 = asc_max(m0, asc_select(asc_loadalign(ub_s + b*256 + r), vneg, asc_lt_scalar(vcol, vcols - b*16, mask64)), mask64); }
  vector_float dmax = asc_reduce_max_datablock(asc_max(m0, m1, mask64), mask64), lo, hi, vm4, vm8, d0; asc_deintlv(lo, hi, dmax, dmax); vm4 = asc_mul_scalar(asc_max(lo, hi, mask4), scale, mask4); asc_intlv(vm8, d0, vm4, vm4);
  if constexpr (IS_FIRST) asc_storealign(ub_m + rg * 8, vm8, mask8);
  else { vector_float vo = asc_loadalign(ub_m + rg * 8), vn = asc_max(vo, vm8, mask8); asc_storealign(ub_m + rg * 8, vn, mask8); asc_storealign(ub_a + rg * 8, asc_exp_sub(vo, vn, mask8), mask8); }
  } asc_mem_bar(VST_VLD); for (int32_t rg = 0; rg < kRg; ++rg) { const int32_t r = rg * 64; vector_float vmb = asc_loadalign_brc_elem2datablock(ub_m + rg * 8), s0 = vzero, s1 = vzero; if constexpr (!MASKED) {
#pragma unroll
  for (int b = 0; b < 32; b += 2) { vector_float p0 = asc_exp_sub(asc_mul_scalar(asc_loadalign(ub_s + (b+0)*256 + r), scale, mask64), vmb, mask64); store_f16x(ub_p + (b+0)*256 + r, p0, mask64); s0 = asc_add(s0, p0, mask64);
  vector_float p1 = asc_exp_sub(asc_mul_scalar(asc_loadalign(ub_s + (b+1)*256 + r), scale, mask64), vmb, mask64); store_f16x(ub_p + (b+1)*256 + r, p1, mask64); s1 = asc_add(s1, p1, mask64); } } else {
  for (int b = 0; b < 32; ++b) { vector_float vp = asc_select(asc_exp_sub(asc_mul_scalar(asc_loadalign(ub_s + b*256 + r), scale, mask64), vmb, mask64), vzero, asc_lt_scalar(vcol, vcols - b*16, mask64)); store_f16x(ub_p + b*256 + r, vp, mask64); s0 = asc_add(s0, vp, mask64); }
  } vector_float vl4 = asc_pair_reduce_sum(asc_reduce_sum_datablock(asc_add(s0, s1, mask64), mask64), mask8), vl8, d1; asc_intlv(vl8, d1, vl4, vl4); if constexpr (IS_FIRST) asc_storealign(ub_l + rg * 8, vl8, mask8);
  else asc_storealign(ub_l + rg * 8, asc_fma(asc_loadalign(ub_l + rg * 8), asc_loadalign(ub_a + rg * 8), vl8, mask8), mask8); } } template <int GQA, int D, bool IS_FIRST>
  __simd_vf__ inline void dec_o_upd_vf(__ubuf__ float* __restrict__ ub_o, __ubuf__ float* __restrict__ ub_pv, __ubuf__ float* __restrict__ ub_a, __ubuf__ float* __restrict__ ub_ar) {
  constexpr int kRg = (GQA + 3) / 4, kVecs = (GQA * D + 63) / 64; uint32_t m64 = 64; vector_bool mask64 = asc_update_mask_b32(m64);
  if constexpr (IS_FIRST) { for (int i = 0; i < kVecs; ++i) asc_storealign(ub_o + i * 64, asc_loadalign(ub_pv + i * 64), mask64); } else {
  for (int rg = 0; rg < kRg; ++rg) asc_storealign(ub_ar + rg * 64, asc_loadalign_brc_elem2datablock(ub_a + rg * 8), mask64); asc_mem_bar(VST_VLD);
  for (int r = 0; r < GQA; ++r) { vector_float a0 = asc_loadalign_brc_elem(ub_ar + r * 16); for (int d = 0; d < D; d += 64) asc_storealign(ub_o + r*D + d, asc_fma(asc_loadalign(ub_o + r*D + d), a0, asc_loadalign(ub_pv + r*D + d), mask64), mask64); }
  } } template <int GQA, int D> __simd_vf__ inline void dec_o_norm_f32_vf(__ubuf__ float* __restrict__ ub_o, __ubuf__ float* __restrict__ ub_m, __ubuf__ float* __restrict__ ub_l, __ubuf__ float* __restrict__ ub_lse_vec, __ubuf__ float* __restrict__ ub_ir) {
  constexpr int kRg = (GQA + 3) / 4; uint32_t m64 = 64, m8 = 8; vector_bool mask64 = asc_update_mask_b32(m64), mask8 = asc_update_mask_b32(m8); vector_float vone = asc_duplicate_scalar(1.0f);
  for (int rg = 0; rg < kRg; ++rg) {
    vector_float vm = asc_loadalign(ub_m + rg * 8);
    vector_float vl = asc_max_scalar(asc_loadalign(ub_l + rg * 8), 1.0e-20f, mask8);
    vector_float vln = vl; asc_ln(vln, vl, mask8);
    asc_storealign(ub_lse_vec + rg * 8, asc_add(vm, vln, mask8), mask8);
    asc_storealign(ub_l + rg * 8, asc_div(vone, vl, mask8), mask8);
  }
  asc_mem_bar(VST_VLD); for (int rg = 0; rg < kRg; ++rg) asc_storealign(ub_ir + rg * 64, asc_loadalign_brc_elem2datablock(ub_l + rg * 8), mask64); asc_mem_bar(VST_VLD);
  for (int r = 0; r < GQA; ++r) { vector_float inv = asc_loadalign_brc_elem(ub_ir + r * 16); for (int d = 0; d < D; d += 64) asc_storealign(ub_o + r*D + d, asc_mul(asc_loadalign(ub_o + r*D + d), inv, mask64), mask64); }
  asc_mem_bar(VST_VLD); for (int rg = 0; rg < kRg; ++rg) asc_storealign(ub_ir + rg * 64, asc_loadalign_brc_elem2datablock(ub_lse_vec + rg * 8), mask64); }
  template <typename OutT, int GQA, int D> __simd_vf__ inline void dec_o_norm_store_vf(__ubuf__ OutT* __restrict__ ub_out, __ubuf__ float* __restrict__ ub_o, __ubuf__ float* __restrict__ ub_l, __ubuf__ float* __restrict__ ub_ir) {
  constexpr int kRg = (GQA + 3) / 4; uint32_t m64 = 64, m8 = 8; vector_bool mask64 = asc_update_mask_b32(m64), mask8 = asc_update_mask_b32(m8); vector_float vone = asc_duplicate_scalar(1.0f);
  for (int rg = 0; rg < kRg; ++rg) asc_storealign(ub_l + rg * 8, asc_div(vone, asc_max_scalar(asc_loadalign(ub_l + rg * 8), 1.0e-20f, mask8), mask8), mask8);
  asc_mem_bar(VST_VLD); for (int rg = 0; rg < kRg; ++rg) asc_storealign(ub_ir + rg * 64, asc_loadalign_brc_elem2datablock(ub_l + rg * 8), mask64); asc_mem_bar(VST_VLD);
  for (int r = 0; r < GQA; ++r) { vector_float inv = asc_loadalign_brc_elem(ub_ir + r * 16); for (int d = 0; d < D; d += 64) store_f16x(ub_out + r*D + d, asc_mul(asc_loadalign(ub_o + r*D + d), inv, mask64), mask64); } }
)ASC";

constexpr const char *kDecodeStage1Body = R"ASC(
  const int32_t b_cnt = (h_q > 0) ? (bh_q / h_q) : 1, h_kv = h_q / GQA, bh_kv = b_cnt * h_kv; const int32_t bid = static_cast<int32_t>(block_idx), grid = static_cast<int32_t>(block_num); if (bh_kv <= 0 || l_kv <= 0) return;
  const int32_t total_steps_h = (l_kv + BKV - 1) / BKV;
  int32_t active_splits = 1;
  if (bh_kv < 16 && NUM_SPLITS > 1 && total_steps_h > 1) {
    int32_t max_sp = 32 / bh_kv;
    if (max_sp > NUM_SPLITS) max_sp = NUM_SPLITS;
    if (max_sp > total_steps_h) max_sp = total_steps_h;
    for (int32_t cand = max_sp; cand >= 2; --cand) {
      if (total_steps_h % cand == 0) { active_splits = cand; break; }
    }
  }
  const int32_t total_work = bh_kv * active_splits;
  if (bid >= total_work) return;
  const int32_t local_tiles = (total_work - 1 - bid) / grid + 1, steps_per_h = total_steps_h / active_splits, total_steps = local_tiles * steps_per_h, total_loads = total_steps * 2;
  auto q_ptr_of = [&](int32_t kvh) __aicore__ -> __gm__ InT* { const int32_t bi = kvh / h_kv, kl = kvh - bi * h_kv; return buf_0 + static_cast<int64_t>(bi) * sqb + static_cast<int64_t>(kl * GQA) * sqh; };
  auto kv_off_of = [&](int32_t kvh) __aicore__ -> int64_t { const int32_t bi = kvh / h_kv, kl = kvh - bi * h_kv; return static_cast<int64_t>(bi) * skb + static_cast<int64_t>(kl) * skh; }; auto issue_kv = [&](int32_t t_idx) __aicore__ {
  const int32_t stp = t_idx >> 1, is_v = t_idx & 1, lt = stp / steps_per_h, ls = stp - lt * steps_per_h, wid = bid + lt * grid, kvh = wid / active_splits, sp = wid - kvh * active_splits;
  const int64_t kvo = kv_off_of(kvh), row0 = static_cast<int64_t>(sp * steps_per_h + ls) * BKV; const uint8_t slot = static_cast<uint8_t>(t_idx % 3);
  __cbuf__ InT* dst = reinterpret_cast<__cbuf__ InT*>(kL1KVOff + slot * kKVBytes); sync_wait(PIPE_MTE1, PIPE_MTE2, slot);
  if (is_v == 0) load_nd_padded<BKV, D>(dst, buf_1 + kvo, row0, l_kv, static_cast<uint64_t>(skn), asc_load_l2_cache_mode::NOTALLOC_KEEP);
  else           load_dn_padded<BKV, D>(dst, buf_2 + kvo, row0, l_kv, static_cast<uint64_t>(skn), asc_load_l2_cache_mode::NOTALLOC_KEEP); sync_notify(PIPE_MTE2, PIPE_MTE1, slot); }; if ASC_IS_AIC {
  __cc__ float* l0c_s = reinterpret_cast<__cc__ float*>(0); __cc__ float* l0c_o = reinterpret_cast<__cc__ float*>(2 * M_PAD * BKV * 4); intra_arrive(PIPE_MTE1, 4); intra_arrive(PIPE_MTE1, 5);
  sync_notify(PIPE_MTE1, PIPE_MTE2, 0); sync_notify(PIPE_MTE1, PIPE_MTE2, 1); sync_notify(PIPE_MTE1, PIPE_MTE2, 2); sync_notify(PIPE_MTE1, PIPE_MTE2, 4); sync_notify(PIPE_MTE1, PIPE_MTE2, 5);
  for (uint8_t e = 0; e < 4; ++e) sync_notify(PIPE_FIX, PIPE_M, e);
  sync_wait(PIPE_MTE1, PIPE_MTE2, 4); gm2l1_nd2nz(reinterpret_cast<__cbuf__ InT*>(kL1QOff), q_ptr_of(bid / active_splits), GQA, D, static_cast<uint64_t>(sqh), asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM); sync_notify(PIPE_MTE2, PIPE_MTE1, 4);
  for (int32_t t = 0; t < (total_loads < 3 ? total_loads : 3); ++t) issue_kv(t); { sync_wait(PIPE_MTE2, PIPE_MTE1, 4); sync_wait(PIPE_FIX, PIPE_M, 0); sync_wait(PIPE_MTE2, PIPE_MTE1, 0);
  gemm_nt_l1<M_PAD, D, BKV, 32>(l0c_s, reinterpret_cast<__cbuf__ InT*>(kL1QOff), reinterpret_cast<__cbuf__ InT*>(kL1KVOff), true, 0, asc_unit_flag_mode::ENABLE_UPDATE);
  sync_notify(PIPE_MTE1, PIPE_MTE2, 0); if (3 < total_loads) issue_kv(3);
  intra_wait(PIPE_FIX, 0); l0c2ub_f32(reinterpret_cast<__ubuf__ float*>(kUbSOff), l0c_s, M_PAD, BKV, 256, M_PAD, asc_dual_dst_mode::DUAL_DST_DISABLE, asc_unit_flag_mode::ENABLE_UPDATE, false);
  intra_arrive(PIPE_FIX, 2); sync_notify(PIPE_FIX, PIPE_M, 0); } for (int32_t stp = 0; stp < total_steps; ++stp) { const uint8_t s0 = static_cast<uint8_t>(stp & 1), s1 = static_cast<uint8_t>((stp + 1) & 1);
  const int32_t ct = stp / steps_per_h, cl = stp - ct * steps_per_h; const bool c_last = (cl + 1 == steps_per_h); const uint8_t c_qs = static_cast<uint8_t>(ct & 1);
  if (stp + 1 < total_steps) { const int32_t ns = stp + 1, nt = ns / steps_per_h; const uint8_t n_qs = static_cast<uint8_t>(nt & 1); __cbuf__ InT* l1_qn = reinterpret_cast<__cbuf__ InT*>(kL1QOff + n_qs * kQBytes);
  if (nt != ct) { sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<uint8_t>(4 + n_qs)); gm2l1_nd2nz(l1_qn, q_ptr_of((bid + nt * grid) / active_splits), GQA, D, static_cast<uint64_t>(sqh), asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM); sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<uint8_t>(4 + n_qs)); sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<uint8_t>(4 + n_qs)); }
  const uint8_t ks = static_cast<uint8_t>((2 * ns) % 3); __cc__ float* l0c_s1 = l0c_s + s1 * (M_PAD * BKV); sync_wait(PIPE_FIX, PIPE_M, s1); sync_wait(PIPE_MTE2, PIPE_MTE1, ks);
  gemm_nt_l1<M_PAD, D, BKV, 32>(l0c_s1, l1_qn, reinterpret_cast<__cbuf__ InT*>(kL1KVOff + ks * kKVBytes), true, 0, asc_unit_flag_mode::ENABLE_UPDATE);
  sync_notify(PIPE_MTE1, PIPE_MTE2, ks); if (2 * ns + 3 < total_loads) issue_kv(2 * ns + 3);
  intra_wait(PIPE_FIX, 0u + s1); l0c2ub_f32(reinterpret_cast<__ubuf__ float*>(kUbSOff + s1 * 32768u), l0c_s1, M_PAD, BKV, 256, M_PAD, asc_dual_dst_mode::DUAL_DST_DISABLE, asc_unit_flag_mode::ENABLE_UPDATE, false);
  intra_arrive(PIPE_FIX, 2u + s1); sync_notify(PIPE_FIX, PIPE_M, s1); } const uint8_t vs = static_cast<uint8_t>((2 * stp + 1) % 3); __cc__ float* l0c_o0 = l0c_o + s0 * (M_PAD * D);
  intra_wait(PIPE_MTE1, 6u + s0); sync_wait(PIPE_FIX, PIPE_M, static_cast<uint8_t>(2 + s0)); sync_wait(PIPE_MTE2, PIPE_MTE1, vs);
  gemm_nt_l1<M_PAD, BKV, D, 128>(l0c_o0, reinterpret_cast<__cbuf__ InT*>(kL1POff + s0 * kPBytes), reinterpret_cast<__cbuf__ InT*>(kL1KVOff + vs * kKVBytes), true, 0, asc_unit_flag_mode::ENABLE_UPDATE);
  intra_arrive(PIPE_MTE1, 4u + s0); sync_notify(PIPE_MTE1, PIPE_MTE2, vs); if (c_last) sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<uint8_t>(4 + c_qs)); if (2 * stp + 4 < total_loads) issue_kv(2 * stp + 4);
  intra_wait(PIPE_FIX, 8u + s0); l0c2ub_f32(reinterpret_cast<__ubuf__ float*>(kUbPVOff + s0 * kPVSlotBytes), l0c_o0, M_PAD, D, D, M_PAD, asc_dual_dst_mode::DUAL_DST_DISABLE, asc_unit_flag_mode::ENABLE_UPDATE, true);
  intra_arrive(PIPE_FIX, 10u + s0); sync_notify(PIPE_FIX, PIPE_M, static_cast<uint8_t>(2 + s0)); }
  sync_wait(PIPE_MTE1, PIPE_MTE2, 0); sync_wait(PIPE_MTE1, PIPE_MTE2, 1); sync_wait(PIPE_MTE1, PIPE_MTE2, 2); sync_wait(PIPE_MTE1, PIPE_MTE2, 4); sync_wait(PIPE_MTE1, PIPE_MTE2, 5);
  for (uint8_t e = 0; e < 4; ++e) sync_wait(PIPE_FIX, PIPE_M, e); intra_wait(PIPE_FIX, 0); intra_wait(PIPE_FIX, 1); intra_wait(PIPE_FIX, 8); intra_wait(PIPE_FIX, 9); } if ASC_IS_AIV { if (asc_get_sub_block_id() != 0) return;
  __ubuf__ InT* ub_p = reinterpret_cast<__ubuf__ InT*>(kUbPOff); __ubuf__ float* ub_o = reinterpret_cast<__ubuf__ float*>(kUbOAccOff);
  __ubuf__ float* ub_ar = reinterpret_cast<__ubuf__ float*>(kUbARowOff); __ubuf__ int32_t* ub_cmr = reinterpret_cast<__ubuf__ int32_t*>(kUbCmrOff);
  __ubuf__ int32_t* ub_col = reinterpret_cast<__ubuf__ int32_t*>(kUbColOff); __ubuf__ float* ub_lse_vec = reinterpret_cast<__ubuf__ float*>(kUbLseVecOff); __ubuf__ float* ub_lse = reinterpret_cast<__ubuf__ float*>(kUbLseOff); __ubuf__ float* ub_neg = reinterpret_cast<__ubuf__ float*>(kUbNegOff);
  asc_vf_call<dec_zero_p_vf>(reinterpret_cast<__ubuf__ float*>(ub_p)); asc_sync_pipe(PIPE_V); init_idx_tables(ub_cmr, ub_col, reinterpret_cast<__ubuf__ float*>(0));
  for (int g = 0; g < GQA; ++g) { ub_lse[g * NUM_SPLITS] = 0.0f; for (int sp = 1; sp < NUM_SPLITS; ++sp) ub_lse[g * NUM_SPLITS + sp] = -1.0e30f; }
  for (int sp = 0; sp < NUM_SPLITS; ++sp) ub_neg[sp] = -1.0e30f;
  asc_dcci_entire_ub(); asc_sync_pipe(PIPE_S); intra_arrive(PIPE_V, 0); intra_arrive(PIPE_V, 1); intra_arrive(PIPE_V, 8); intra_arrive(PIPE_V, 9); sync_notify(PIPE_MTE3, PIPE_V, 0); sync_notify(PIPE_MTE3, PIPE_V, 1); sync_notify(PIPE_MTE3, PIPE_V, 2);
  auto run_dec_sm = [&](uint8_t sl, uint8_t qs, bool fst, int32_t vcols) __aicore__ { __ubuf__ float* us = reinterpret_cast<__ubuf__ float*>(kUbSOff + sl * 32768u); __ubuf__ InT* up = reinterpret_cast<__ubuf__ InT*>(kUbPOff + sl * 16384u);
  __ubuf__ float* um = reinterpret_cast<__ubuf__ float*>(kUbMOff + qs * 128u); __ubuf__ float* ul = reinterpret_cast<__ubuf__ float*>(kUbLOff + qs * 128u); __ubuf__ float* ua = reinterpret_cast<__ubuf__ float*>(kUbAOff + sl * 128u);
  intra_wait(PIPE_V, 2u + sl); sync_wait(PIPE_MTE3, PIPE_V, sl);
  if (vcols >= BKV) { if (fst) asc_vf_call<dec_sm_vf<InT,GQA,true,false>>(us,up,um,ul,ua,ub_col,sc_val,BKV); else asc_vf_call<dec_sm_vf<InT,GQA,false,false>>(us,up,um,ul,ua,ub_col,sc_val,BKV); }
  else              { if (fst) asc_vf_call<dec_sm_vf<InT,GQA,true,true>>(us,up,um,ul,ua,ub_col,sc_val,vcols); else asc_vf_call<dec_sm_vf<InT,GQA,false,true>>(us,up,um,ul,ua,ub_col,sc_val,vcols); }
  intra_arrive(PIPE_V, 0u + sl); sync_notify(PIPE_V, PIPE_MTE3, sl); sync_wait(PIPE_V, PIPE_MTE3, sl); intra_wait(PIPE_MTE3, 4u + sl); asc_copy_ub2l1(reinterpret_cast<__cbuf__ InT*>(kL1POff + sl * kPBytes), up, kPBytes);
  intra_arrive(PIPE_MTE3, 6u + sl); sync_notify(PIPE_MTE3, PIPE_V, sl); };
  { const int32_t sp0 = bid % active_splits; run_dec_sm(0, 0, true, l_kv - sp0 * steps_per_h * BKV); }
  for (int32_t stp = 0; stp < total_steps; ++stp) {
  const uint8_t s0 = static_cast<uint8_t>(stp & 1), s1 = static_cast<uint8_t>((stp + 1) & 1);
  const int32_t ct = stp / steps_per_h, cl = stp - ct * steps_per_h; const bool c_fst = (cl == 0), c_last = (cl + 1 == steps_per_h); const uint8_t c_qs = static_cast<uint8_t>(ct & 1);
  if (stp + 1 < total_steps) { const int32_t ns = stp + 1, nt = ns / steps_per_h, nl = ns - nt * steps_per_h, nsp = (bid + nt * grid) % active_splits; run_dec_sm(s1, static_cast<uint8_t>(nt & 1), nl == 0, l_kv - (nsp * steps_per_h + nl) * BKV); }
  __ubuf__ float* upv = reinterpret_cast<__ubuf__ float*>(kUbPVOff + s0 * kPVSlotBytes); intra_wait(PIPE_V, 10u + s0);
  if (c_fst) { sync_wait(PIPE_MTE3, PIPE_V, 2); asc_vf_call<dec_o_upd_vf<GQA, D, true>>(ub_o, upv, reinterpret_cast<__ubuf__ float*>(kUbAOff + s0 * 128u), ub_ar); }
  else       { asc_vf_call<dec_o_upd_vf<GQA, D, false>>(ub_o, upv, reinterpret_cast<__ubuf__ float*>(kUbAOff + s0 * 128u), ub_ar); }
  intra_arrive(PIPE_V, 8u + s0); if (c_last) { const int32_t wid = bid + ct * grid, kvh = wid / active_splits, sp = wid - kvh * active_splits; const int64_t qbase = static_cast<int64_t>(kvh) * GQA * NUM_SPLITS;
  asc_vf_call<dec_o_norm_f32_vf<GQA, D>>(ub_o, reinterpret_cast<__ubuf__ float*>(kUbMOff + c_qs * 128u), reinterpret_cast<__ubuf__ float*>(kUbLOff + c_qs * 128u), ub_lse_vec, ub_ar);
  sync_notify(PIPE_V, PIPE_MTE3, 2); sync_wait(PIPE_V, PIPE_MTE3, 2);
  ub2gm_2d(buf_3 + (qbase + static_cast<int64_t>(sp)) * D, ub_o, GQA, D, NUM_SPLITS * D, D, asc_store_l2_cache_mode::NORMAL_LAST_VICTIM);
  if (active_splits == 1) {
    if constexpr ((GQA * NUM_SPLITS * 4) % 32 == 0) { ub2gm_1d(buf_4 + qbase, ub_lse, GQA * NUM_SPLITS, asc_store_l2_cache_mode::NORMAL_LAST_VICTIM);
    } else { for (int i = 0; i < GQA * NUM_SPLITS; ++i) buf_4[qbase + i] = (i % NUM_SPLITS == 0) ? 0.0f : -1.0e30f; }
  } else {
    for (int g = 0; g < GQA; ++g) {
      int64_t lse_g = qbase + static_cast<int64_t>(g) * NUM_SPLITS;
      asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(buf_4 + lse_g + sp), reinterpret_cast<__ubuf__ uint8_t*>(ub_ar + g * 16), 1, 4, asc_store_l2_cache_mode::NORMAL_LAST_VICTIM, 0, 0);
      if (sp == 0 && active_splits < NUM_SPLITS) {
        asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(buf_4 + lse_g + active_splits), reinterpret_cast<__ubuf__ uint8_t*>(ub_neg), 1, static_cast<uint32_t>((NUM_SPLITS - active_splits) * 4), asc_store_l2_cache_mode::NORMAL_LAST_VICTIM, 0, 0);
      }
    }
  }
  sync_notify(PIPE_MTE3, PIPE_V, 2); } }
  sync_wait(PIPE_MTE3, PIPE_V, 0); sync_wait(PIPE_MTE3, PIPE_V, 1); sync_wait(PIPE_MTE3, PIPE_V, 2); intra_wait(PIPE_MTE3, 4); intra_wait(PIPE_MTE3, 5); } }
)ASC";

EmitterResult emitDecodeSplitKv(func::FuncOp fn, DictionaryAttr lp) {
  std::string fnName = sanitizeIdent(fn.getSymName()); auto params = getParams(fn);
  int64_t d = gI64(lp, "head_dim", 128), gqa = gI64(lp, "gqa_group", 8), splits = gI64(lp, "num_splits", 8);
  StringRef dtype = gStr(lp, "dtype", "bf16_f32"); std::string inTy = (dtype == "f16_f32") ? "half" : "bfloat16_t";
  llvm::SmallVector<std::string> sc; for (auto &p : params) if (!p.isMem) sc.push_back(p.name);
  std::string lKv = sc.size() > 0 ? sc[0] : "4096", hQ = sc.size() > 1 ? sc[1] : "32";
  std::string sQb = sc.size() > 2 ? sc[2] : "0", sQh = sc.size() > 3 ? sc[3] : std::to_string(d);
  std::string sKb = sc.size() > 4 ? sc[4] : "0", sKh = sc.size() > 5 ? sc[5] : "0", sKn = sc.size() > 6 ? sc[6] : std::to_string(d), scale = !sc.empty() ? sc.back() : "0.0883883476f";
  int64_t pvSlot = 16 * d * 4;
  std::ostringstream os;
  os << kPreamble << kDecodeStage1Helpers << "\n" << buildSig("__mix__(1, 2)", fnName, params) << " {\n"
     << "  asc_init(); using InT = " << inTy << ";\n"
     << "  constexpr int32_t M_PAD = 16; constexpr int32_t GQA = " << gqa << "; constexpr int32_t BKV = 512; constexpr int32_t D = " << d << "; constexpr int32_t NUM_SPLITS = " << splits << ";\n"
     << "  constexpr uint32_t kQBytes = M_PAD*D*2u; constexpr uint32_t kPBytes = M_PAD*BKV*2u; constexpr uint32_t kKVBytes = BKV*D*2u; constexpr uint32_t kPVSlotBytes = " << pvSlot << "u;\n"
     << "  constexpr uint32_t kL1QOff = 0u; constexpr uint32_t kL1POff = 2u*kQBytes; constexpr uint32_t kL1KVOff = kL1POff + 2u*kPBytes;\n"
     << "  constexpr uint32_t kUbSOff = 0u; constexpr uint32_t kUbPOff = 65536u; constexpr uint32_t kUbPVOff = 98304u; constexpr uint32_t kUbOAccOff = 114688u;\n"
     << "  constexpr uint32_t kUbARowOff = 122880u; constexpr uint32_t kUbMOff = 123904u; constexpr uint32_t kUbLOff = 124160u; constexpr uint32_t kUbAOff = 124416u; constexpr uint32_t kUbCmrOff = 124672u; constexpr uint32_t kUbColOff = 124928u; constexpr uint32_t kUbLseVecOff = 125184u; constexpr uint32_t kUbLseOff = 125440u; constexpr uint32_t kUbNegOff = 125952u;\n"
     << "  const int32_t l_kv = static_cast<int32_t>(" << lKv << "), h_q = static_cast<int32_t>(" << hQ << "), bh_q = (total_rows > 0) ? total_rows : h_q;\n"
     << "  const int64_t sqb = static_cast<int64_t>(" << sQb << "), sqh = static_cast<int64_t>(" << sQh << "), skb = static_cast<int64_t>(" << sKb << "), skh = static_cast<int64_t>(" << sKh << "), skn = static_cast<int64_t>(" << sKn << ");\n"
     << "  const float sc_val = static_cast<float>(" << scale << ");\n" << kDecodeStage1Body;
  JsonObj meta;
  meta.str("entry_name", fnName).str("arch", "dav-3510").str("core_kind", "mix").str("skeleton", "StaggeredChainedRing")
      .boolean("enable_nz2nd", false).str("vector_mode", "simd").str("dtype", dtype).i64("bm", 16).i64("bn", 512).i64("bk", d)
      .i64("row_elems", d).i64("l1_bytes", 434176).i64("l0a_bytes", 1024).i64("l0b_bytes", 32768).i64("l0c_bytes", 81920)
      .i64("used_ub_bytes", 129280).i64("ub_ceiling_bytes", kUbSimdCeilingBytes).i64("dyn_ubuf_size", 0).i64("default_block_dim", kNumAicCores);
  return finishRes(os.str(), meta, "flash_attention", "asc950_cube_gqa_decode_ring", "cube_gqa_decode_splitkv", "Law-13 M_PAD=16 Cube + 384 KiB 3-slot L1 KV ring");
}

EmitterResult emitPagedKvDecode(func::FuncOp fn, DictionaryAttr lp) {
  std::string fnName = sanitizeIdent(fn.getSymName()); auto params = getParams(fn);
  int64_t d = gI64(lp, "head_dim", 128), numPages = gI64(lp, "num_pages", 64), pageSize = gI64(lp, "page_size", 16);
  StringRef dtype = gStr(lp, "dtype", "bf16_f32"); std::string inTy = (dtype == "f16_f32") ? "half" : "bfloat16_t";
  llvm::SmallVector<std::string> sc; for (auto &p : params) if (!p.isMem) sc.push_back(p.name);
  std::string sQh = sc.size() > 0 ? sc[0] : std::to_string(d);
  std::string sKp = sc.size() > 1 ? sc[1] : std::to_string(pageSize * d);
  std::string sKn = sc.size() > 2 ? sc[2] : std::to_string(d);
  std::string scale = sc.size() > 3 ? sc[3] : "0.0883883476f";
  int64_t pvSlot = 16 * d * 4;
  std::ostringstream os;
  os << kPreamble << kDecodeStage1Helpers << "\n" << buildSig("__mix__(1, 2)", fnName, params) << " {\n"
     << "  asc_init(); using InT = " << inTy << ";\n"
     << "  constexpr int32_t M_PAD = 16; constexpr int32_t GQA = 1; constexpr int32_t BKV = 512; constexpr int32_t D = " << d << ";\n"
     << "  constexpr int32_t NUM_PAGES = " << numPages << "; constexpr int32_t PAGE_SIZE = " << pageSize << "; constexpr int32_t PAGES_PER_STEP = BKV / PAGE_SIZE;\n"
     << "  constexpr uint32_t kQBytes = M_PAD*D*2u; constexpr uint32_t kPBytes = M_PAD*BKV*2u; constexpr uint32_t kKVBytes = BKV*D*2u; constexpr uint32_t kPVSlotBytes = " << pvSlot << "u;\n"
     << "  constexpr uint32_t kL1QOff = 0u; constexpr uint32_t kL1POff = 2u*kQBytes; constexpr uint32_t kL1KVOff = kL1POff + 2u*kPBytes;\n"
     << "  constexpr uint32_t kUbSOff = 0u; constexpr uint32_t kUbPOff = 65536u; constexpr uint32_t kUbPVOff = 98304u; constexpr uint32_t kUbOAccOff = 114688u;\n"
     << "  constexpr uint32_t kUbARowOff = 122880u; constexpr uint32_t kUbMOff = 123904u; constexpr uint32_t kUbLOff = 124160u; constexpr uint32_t kUbAOff = 124416u; constexpr uint32_t kUbCmrOff = 124672u; constexpr uint32_t kUbColOff = 124928u; constexpr uint32_t kUbOutOff = 125184u;\n"
     << "  const int32_t h_q = (total_rows > 0) ? total_rows : 16, l_kv = NUM_PAGES * PAGE_SIZE;\n"
     << "  const int64_t sqh = static_cast<int64_t>(" << sQh << "), skp = static_cast<int64_t>(" << sKp << "), skn = static_cast<int64_t>(" << sKn << ");\n"
     << "  const float sc_val = static_cast<float>(" << scale << ");\n"
     << R"ASC(
  const int32_t bid = static_cast<int32_t>(block_idx), grid = static_cast<int32_t>(block_num);
  if (bid >= h_q || l_kv <= 0) return;
  const int32_t local_tiles = (h_q - 1 - bid) / grid + 1, steps_per_h = (NUM_PAGES + PAGES_PER_STEP - 1) / PAGES_PER_STEP;
  const int32_t total_steps = local_tiles * steps_per_h, total_loads = total_steps * 2;
  const int64_t page_elems = static_cast<int64_t>(PAGE_SIZE) * skn;
  auto head_off_of = [&](int32_t hq) __aicore__ -> int64_t {
    return (skp > page_elems) ? (static_cast<int64_t>(hq) * page_elems) : 0LL;
  };
  auto issue_paged_kv = [&](int32_t t_idx) __aicore__ {
    const int32_t stp = t_idx >> 1, is_v = t_idx & 1, lt = stp / steps_per_h, ls = stp - lt * steps_per_h, hq = bid + lt * grid;
    const int32_t pg0 = ls * PAGES_PER_STEP, rem_pg = NUM_PAGES - pg0, cur_pg = (rem_pg < PAGES_PER_STEP) ? rem_pg : PAGES_PER_STEP;
    const int64_t hoff = head_off_of(hq);
    const uint8_t slot = static_cast<uint8_t>(t_idx % 3);
    __cbuf__ InT* dst = reinterpret_cast<__cbuf__ InT*>(kL1KVOff + slot * kKVBytes);
    sync_wait(PIPE_MTE1, PIPE_MTE2, slot);
    if (is_v == 0) {
      for (int32_t pi = 0; pi < PAGES_PER_STEP; ++pi) {
        int32_t pg_idx = (pi < cur_pg) ? (pg0 + pi) : 0;
        int64_t phys = static_cast<int64_t>(buf_3[pg_idx]);
        int64_t k_off = phys * skp + hoff;
        gm2l1_nd2nz_strided(dst + pi * 16 * 16, buf_1 + k_off, 16, D, static_cast<uint64_t>(skn), BKV, asc_load_l2_cache_mode::NOTALLOC_KEEP);
      }
    } else {
      for (int32_t pi = 0; pi < PAGES_PER_STEP; ++pi) {
        int32_t pg_idx = (pi < cur_pg) ? (pg0 + pi) : 0;
        int64_t phys = static_cast<int64_t>(buf_3[pg_idx]);
        int64_t v_off = phys * skp + hoff;
        gm2l1_dn2nz(dst + pi * 16 * D, buf_2 + v_off, 16, D, static_cast<uint64_t>(skn), asc_load_l2_cache_mode::NOTALLOC_KEEP);
      }
    }
    sync_notify(PIPE_MTE2, PIPE_MTE1, slot);
  };
  if ASC_IS_AIC {
    __cc__ float* l0c_s = reinterpret_cast<__cc__ float*>(0); __cc__ float* l0c_o = reinterpret_cast<__cc__ float*>(2 * M_PAD * BKV * 4);
    intra_arrive(PIPE_MTE1, 4); intra_arrive(PIPE_MTE1, 5);
    sync_notify(PIPE_MTE1, PIPE_MTE2, 0); sync_notify(PIPE_MTE1, PIPE_MTE2, 1); sync_notify(PIPE_MTE1, PIPE_MTE2, 2); sync_notify(PIPE_MTE1, PIPE_MTE2, 4); sync_notify(PIPE_MTE1, PIPE_MTE2, 5);
    for (uint8_t e = 0; e < 4; ++e) sync_notify(PIPE_FIX, PIPE_M, e);
    int64_t q0_off = static_cast<int64_t>(bid) * sqh;
    sync_wait(PIPE_MTE1, PIPE_MTE2, 4); gm2l1_nd2nz(reinterpret_cast<__cbuf__ InT*>(kL1QOff), buf_0 + q0_off, 1, D, static_cast<uint64_t>(sqh), asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM); sync_notify(PIPE_MTE2, PIPE_MTE1, 4);
    for (int32_t t = 0; t < (total_loads < 3 ? total_loads : 3); ++t) issue_paged_kv(t);
    { sync_wait(PIPE_MTE2, PIPE_MTE1, 4); sync_wait(PIPE_FIX, PIPE_M, 0); sync_wait(PIPE_MTE2, PIPE_MTE1, 0);
      gemm_nt_l1<M_PAD, D, BKV, 32>(l0c_s, reinterpret_cast<__cbuf__ InT*>(kL1QOff), reinterpret_cast<__cbuf__ InT*>(kL1KVOff), true, 0, asc_unit_flag_mode::ENABLE_UPDATE);
      sync_notify(PIPE_MTE1, PIPE_MTE2, 0); if (3 < total_loads) issue_paged_kv(3);
      intra_wait(PIPE_FIX, 0); l0c2ub_f32(reinterpret_cast<__ubuf__ float*>(kUbSOff), l0c_s, M_PAD, BKV, 256, M_PAD, asc_dual_dst_mode::DUAL_DST_DISABLE, asc_unit_flag_mode::ENABLE_UPDATE, false);
      intra_arrive(PIPE_FIX, 2); sync_notify(PIPE_FIX, PIPE_M, 0); }
    for (int32_t stp = 0; stp < total_steps; ++stp) {
      const uint8_t s0 = static_cast<uint8_t>(stp & 1), s1 = static_cast<uint8_t>((stp + 1) & 1);
      const int32_t ct = stp / steps_per_h, cl = stp - ct * steps_per_h; const bool c_last = (cl + 1 == steps_per_h); const uint8_t c_qs = static_cast<uint8_t>(ct & 1);
      if (stp + 1 < total_steps) {
        const int32_t ns = stp + 1, nt = ns / steps_per_h; const uint8_t n_qs = static_cast<uint8_t>(nt & 1); __cbuf__ InT* l1_qn = reinterpret_cast<__cbuf__ InT*>(kL1QOff + n_qs * kQBytes);
        if (nt != ct) {
          int64_t qn_off = static_cast<int64_t>(bid + nt * grid) * sqh;
          sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<uint8_t>(4 + n_qs)); gm2l1_nd2nz(l1_qn, buf_0 + qn_off, 1, D, static_cast<uint64_t>(sqh), asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM); sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<uint8_t>(4 + n_qs)); sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<uint8_t>(4 + n_qs));
        }
        const uint8_t ks = static_cast<uint8_t>((2 * ns) % 3); __cc__ float* l0c_s1 = l0c_s + s1 * (M_PAD * BKV); sync_wait(PIPE_FIX, PIPE_M, s1); sync_wait(PIPE_MTE2, PIPE_MTE1, ks);
        gemm_nt_l1<M_PAD, D, BKV, 32>(l0c_s1, l1_qn, reinterpret_cast<__cbuf__ InT*>(kL1KVOff + ks * kKVBytes), true, 0, asc_unit_flag_mode::ENABLE_UPDATE);
        sync_notify(PIPE_MTE1, PIPE_MTE2, ks); if (2 * ns + 3 < total_loads) issue_paged_kv(2 * ns + 3);
        intra_wait(PIPE_FIX, 0u + s1); l0c2ub_f32(reinterpret_cast<__ubuf__ float*>(kUbSOff + s1 * 32768u), l0c_s1, M_PAD, BKV, 256, M_PAD, asc_dual_dst_mode::DUAL_DST_DISABLE, asc_unit_flag_mode::ENABLE_UPDATE, false);
        intra_arrive(PIPE_FIX, 2u + s1); sync_notify(PIPE_FIX, PIPE_M, s1);
      }
      const uint8_t vs = static_cast<uint8_t>((2 * stp + 1) % 3); __cc__ float* l0c_o0 = l0c_o + s0 * (M_PAD * D);
      intra_wait(PIPE_MTE1, 6u + s0); sync_wait(PIPE_FIX, PIPE_M, static_cast<uint8_t>(2 + s0)); sync_wait(PIPE_MTE2, PIPE_MTE1, vs);
      gemm_nt_l1<M_PAD, BKV, D, 128>(l0c_o0, reinterpret_cast<__cbuf__ InT*>(kL1POff + s0 * kPBytes), reinterpret_cast<__cbuf__ InT*>(kL1KVOff + vs * kKVBytes), true, 0, asc_unit_flag_mode::ENABLE_UPDATE);
      intra_arrive(PIPE_MTE1, 4u + s0); sync_notify(PIPE_MTE1, PIPE_MTE2, vs); if (c_last) sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<uint8_t>(4 + c_qs)); if (2 * stp + 4 < total_loads) issue_paged_kv(2 * stp + 4);
      intra_wait(PIPE_FIX, 8u + s0); l0c2ub_f32(reinterpret_cast<__ubuf__ float*>(kUbPVOff + s0 * kPVSlotBytes), l0c_o0, M_PAD, D, D, M_PAD, asc_dual_dst_mode::DUAL_DST_DISABLE, asc_unit_flag_mode::ENABLE_UPDATE, true);
      intra_arrive(PIPE_FIX, 10u + s0); sync_notify(PIPE_FIX, PIPE_M, static_cast<uint8_t>(2 + s0));
    }
    sync_wait(PIPE_MTE1, PIPE_MTE2, 0); sync_wait(PIPE_MTE1, PIPE_MTE2, 1); sync_wait(PIPE_MTE1, PIPE_MTE2, 2); sync_wait(PIPE_MTE1, PIPE_MTE2, 4); sync_wait(PIPE_MTE1, PIPE_MTE2, 5);
    for (uint8_t e = 0; e < 4; ++e) sync_wait(PIPE_FIX, PIPE_M, e); intra_wait(PIPE_FIX, 0); intra_wait(PIPE_FIX, 1); intra_wait(PIPE_FIX, 8); intra_wait(PIPE_FIX, 9);
  }
  if ASC_IS_AIV {
    if (asc_get_sub_block_id() != 0) return;
    __ubuf__ InT* ub_p = reinterpret_cast<__ubuf__ InT*>(kUbPOff); __ubuf__ float* ub_o = reinterpret_cast<__ubuf__ float*>(kUbOAccOff);
    __ubuf__ float* ub_ar = reinterpret_cast<__ubuf__ float*>(kUbARowOff); __ubuf__ int32_t* ub_cmr = reinterpret_cast<__ubuf__ int32_t*>(kUbCmrOff);
    __ubuf__ int32_t* ub_col = reinterpret_cast<__ubuf__ int32_t*>(kUbColOff); __ubuf__ InT* ub_out = reinterpret_cast<__ubuf__ InT*>(kUbOutOff);
    asc_vf_call<dec_zero_p_vf>(reinterpret_cast<__ubuf__ float*>(ub_p)); asc_sync_pipe(PIPE_V); init_idx_tables(ub_cmr, ub_col, reinterpret_cast<__ubuf__ float*>(0));
    intra_arrive(PIPE_V, 0); intra_arrive(PIPE_V, 1); intra_arrive(PIPE_V, 8); intra_arrive(PIPE_V, 9); sync_notify(PIPE_MTE3, PIPE_V, 0); sync_notify(PIPE_MTE3, PIPE_V, 1); sync_notify(PIPE_MTE3, PIPE_V, 2);
    auto run_dec_sm = [&](uint8_t sl, uint8_t qs, bool fst, int32_t vcols) __aicore__ {
      __ubuf__ float* us = reinterpret_cast<__ubuf__ float*>(kUbSOff + sl * 32768u); __ubuf__ InT* up = reinterpret_cast<__ubuf__ InT*>(kUbPOff + sl * 16384u);
      __ubuf__ float* um = reinterpret_cast<__ubuf__ float*>(kUbMOff + qs * 128u); __ubuf__ float* ul = reinterpret_cast<__ubuf__ float*>(kUbLOff + qs * 128u); __ubuf__ float* ua = reinterpret_cast<__ubuf__ float*>(kUbAOff + sl * 128u);
      intra_wait(PIPE_V, 2u + sl); sync_wait(PIPE_MTE3, PIPE_V, sl);
      if (vcols >= BKV) { if (fst) asc_vf_call<dec_sm_vf<InT,GQA,true,false>>(us,up,um,ul,ua,ub_col,sc_val,BKV); else asc_vf_call<dec_sm_vf<InT,GQA,false,false>>(us,up,um,ul,ua,ub_col,sc_val,BKV); }
      else              { if (fst) asc_vf_call<dec_sm_vf<InT,GQA,true,true>>(us,up,um,ul,ua,ub_col,sc_val,vcols); else asc_vf_call<dec_sm_vf<InT,GQA,false,true>>(us,up,um,ul,ua,ub_col,sc_val,vcols); }
      intra_arrive(PIPE_V, 0u + sl); sync_notify(PIPE_V, PIPE_MTE3, sl); sync_wait(PIPE_V, PIPE_MTE3, sl); intra_wait(PIPE_MTE3, 4u + sl); asc_copy_ub2l1(reinterpret_cast<__cbuf__ InT*>(kL1POff + sl * kPBytes), up, kPBytes);
      intra_arrive(PIPE_MTE3, 6u + sl); sync_notify(PIPE_MTE3, PIPE_V, sl);
    };
    run_dec_sm(0, 0, true, l_kv);
    for (int32_t stp = 0; stp < total_steps; ++stp) {
      const uint8_t s0 = static_cast<uint8_t>(stp & 1), s1 = static_cast<uint8_t>((stp + 1) & 1);
      const int32_t ct = stp / steps_per_h, cl = stp - ct * steps_per_h; const bool c_fst = (cl == 0), c_last = (cl + 1 == steps_per_h); const uint8_t c_qs = static_cast<uint8_t>(ct & 1);
      if (stp + 1 < total_steps) { const int32_t ns = stp + 1, nt = ns / steps_per_h, nl = ns - nt * steps_per_h; run_dec_sm(s1, static_cast<uint8_t>(nt & 1), nl == 0, l_kv - nl * BKV); }
      __ubuf__ float* upv = reinterpret_cast<__ubuf__ float*>(kUbPVOff + s0 * kPVSlotBytes); intra_wait(PIPE_V, 10u + s0);
      if (c_fst) { sync_wait(PIPE_MTE3, PIPE_V, 2); asc_vf_call<dec_o_upd_vf<GQA, D, true>>(ub_o, upv, reinterpret_cast<__ubuf__ float*>(kUbAOff + s0 * 128u), ub_ar); }
      else       { asc_vf_call<dec_o_upd_vf<GQA, D, false>>(ub_o, upv, reinterpret_cast<__ubuf__ float*>(kUbAOff + s0 * 128u), ub_ar); }
      intra_arrive(PIPE_V, 8u + s0);
      if (c_last) {
        const int32_t hq = bid + ct * grid;
        int64_t o_off = static_cast<int64_t>(hq) * sqh;
        asc_vf_call<dec_o_norm_store_vf<InT, GQA, D>>(ub_out, ub_o, reinterpret_cast<__ubuf__ float*>(kUbLOff + c_qs * 128u), ub_ar);
        sync_notify(PIPE_V, PIPE_MTE3, 2); sync_wait(PIPE_V, PIPE_MTE3, 2);
        ub2gm_1d(buf_4 + o_off, ub_out, D, asc_store_l2_cache_mode::NOTALLOC_CLEAN);
        sync_notify(PIPE_MTE3, PIPE_V, 2);
      }
    }
    sync_wait(PIPE_MTE3, PIPE_V, 0); sync_wait(PIPE_MTE3, PIPE_V, 1); sync_wait(PIPE_MTE3, PIPE_V, 2); intra_wait(PIPE_MTE3, 4); intra_wait(PIPE_MTE3, 5);
  }
}
)ASC";
  JsonObj meta;
  meta.str("entry_name", fnName).str("arch", "dav-3510").str("core_kind", "mix").str("skeleton", "StaggeredChainedRing")
      .boolean("enable_nz2nd", false).str("vector_mode", "simd").str("dtype", dtype).i64("bm", 16).i64("bn", 512).i64("bk", d)
      .i64("row_elems", d).i64("l1_bytes", 434176).i64("l0a_bytes", 1024).i64("l0b_bytes", 32768).i64("l0c_bytes", 81920)
      .i64("used_ub_bytes", 125952).i64("ub_ceiling_bytes", kUbSimdCeilingBytes).i64("dyn_ubuf_size", 0).i64("default_block_dim", kNumAicCores);
  return finishRes(os.str(), meta, "flash_attention", "asc950_cube_paged_kv_decode_ring", "cube_paged_kv_decode", "Single-dispatch direct paged-KV M_PAD=16 Cube + 3-slot L1 KV ring");
}

EmitterResult emitDecodeDirect(func::FuncOp fn, DictionaryAttr lp) {
  std::string fnName = sanitizeIdent(fn.getSymName()); auto params = getParams(fn);
  int64_t d = gI64(lp, "head_dim", 128), gqa = gI64(lp, "gqa_group", 4);
  StringRef dtype = gStr(lp, "dtype", "bf16_f32"); std::string inTy = (dtype == "f16_f32") ? "half" : "bfloat16_t";
  llvm::SmallVector<std::string> sc; for (auto &p : params) if (!p.isMem) sc.push_back(p.name);
  std::string lKv = sc.size() > 0 ? sc[0] : "2048", hQ = sc.size() > 1 ? sc[1] : "16";
  std::string sQh = sc.size() > 2 ? sc[2] : std::to_string(d);
  std::string sKh = sc.size() > 3 ? sc[3] : "0", sKn = sc.size() > 4 ? sc[4] : std::to_string(d);
  std::string scale = sc.size() > 5 ? sc[5] : "0.0883883476f";
  int64_t pvSlot = 16 * d * 4;
  std::ostringstream os;
  os << kPreamble << kDecodeStage1Helpers << "\n" << buildSig("__mix__(1, 2)", fnName, params) << " {\n"
     << "  asc_init(); using InT = " << inTy << ";\n"
     << "  constexpr int32_t M_PAD = 16; constexpr int32_t GQA = " << gqa << "; constexpr int32_t BKV = 512; constexpr int32_t D = " << d << ";\n"
     << "  constexpr uint32_t kQBytes = M_PAD*D*2u; constexpr uint32_t kPBytes = M_PAD*BKV*2u; constexpr uint32_t kKVBytes = BKV*D*2u; constexpr uint32_t kPVSlotBytes = " << pvSlot << "u;\n"
     << "  constexpr uint32_t kL1QOff = 0u; constexpr uint32_t kL1POff = 2u*kQBytes; constexpr uint32_t kL1KVOff = kL1POff + 2u*kPBytes;\n"
     << "  constexpr uint32_t kUbSOff = 0u; constexpr uint32_t kUbPOff = 65536u; constexpr uint32_t kUbPVOff = 98304u; constexpr uint32_t kUbOAccOff = 114688u;\n"
     << "  constexpr uint32_t kUbARowOff = 122880u; constexpr uint32_t kUbMOff = 123904u; constexpr uint32_t kUbLOff = 124160u; constexpr uint32_t kUbAOff = 124416u; constexpr uint32_t kUbCmrOff = 124672u; constexpr uint32_t kUbColOff = 124928u; constexpr uint32_t kUbOutOff = 125184u;\n"
     << "  const int32_t l_kv = static_cast<int32_t>(" << lKv << "), h_q = static_cast<int32_t>(" << hQ << "), h_kv = h_q / GQA;\n"
     << "  const int64_t sqh = static_cast<int64_t>(" << sQh << "), skh = static_cast<int64_t>(" << sKh << "), skn = static_cast<int64_t>(" << sKn << ");\n"
     << "  const float sc_val = static_cast<float>(" << scale << ");\n"
     << R"ASC(
  const int32_t bid = static_cast<int32_t>(block_idx), grid = static_cast<int32_t>(block_num);
  if (bid >= h_kv || l_kv <= 0) return;
  const int32_t local_tiles = (h_kv - 1 - bid) / grid + 1, steps_per_h = (l_kv + BKV - 1) / BKV;
  const int32_t total_steps = local_tiles * steps_per_h, total_loads = total_steps * 2;
  auto issue_kv = [&](int32_t t_idx) __aicore__ {
    const int32_t stp = t_idx >> 1, is_v = t_idx & 1, lt = stp / steps_per_h, ls = stp - lt * steps_per_h, kvh = bid + lt * grid;
    const int64_t kvo = static_cast<int64_t>(kvh) * skh, row0 = static_cast<int64_t>(ls) * BKV;
    const uint8_t slot = static_cast<uint8_t>(t_idx % 3);
    __cbuf__ InT* dst = reinterpret_cast<__cbuf__ InT*>(kL1KVOff + slot * kKVBytes);
    sync_wait(PIPE_MTE1, PIPE_MTE2, slot);
    if (is_v == 0) load_nd_padded<BKV, D>(dst, buf_1 + kvo, row0, l_kv, static_cast<uint64_t>(skn), asc_load_l2_cache_mode::NOTALLOC_KEEP);
    else           load_dn_padded<BKV, D>(dst, buf_2 + kvo, row0, l_kv, static_cast<uint64_t>(skn), asc_load_l2_cache_mode::NOTALLOC_KEEP);
    sync_notify(PIPE_MTE2, PIPE_MTE1, slot);
  };
  if ASC_IS_AIC {
    __cc__ float* l0c_s = reinterpret_cast<__cc__ float*>(0); __cc__ float* l0c_o = reinterpret_cast<__cc__ float*>(2 * M_PAD * BKV * 4);
    intra_arrive(PIPE_MTE1, 4); intra_arrive(PIPE_MTE1, 5);
    sync_notify(PIPE_MTE1, PIPE_MTE2, 0); sync_notify(PIPE_MTE1, PIPE_MTE2, 1); sync_notify(PIPE_MTE1, PIPE_MTE2, 2); sync_notify(PIPE_MTE1, PIPE_MTE2, 4); sync_notify(PIPE_MTE1, PIPE_MTE2, 5);
    for (uint8_t e = 0; e < 4; ++e) sync_notify(PIPE_FIX, PIPE_M, e);
    int64_t q0_off = static_cast<int64_t>(bid * GQA) * sqh;
    sync_wait(PIPE_MTE1, PIPE_MTE2, 4); gm2l1_nd2nz(reinterpret_cast<__cbuf__ InT*>(kL1QOff), buf_0 + q0_off, GQA, D, static_cast<uint64_t>(sqh), asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM); sync_notify(PIPE_MTE2, PIPE_MTE1, 4);
    for (int32_t t = 0; t < (total_loads < 3 ? total_loads : 3); ++t) issue_kv(t);
    { sync_wait(PIPE_MTE2, PIPE_MTE1, 4); sync_wait(PIPE_FIX, PIPE_M, 0); sync_wait(PIPE_MTE2, PIPE_MTE1, 0);
      gemm_nt_l1<M_PAD, D, BKV, 32>(l0c_s, reinterpret_cast<__cbuf__ InT*>(kL1QOff), reinterpret_cast<__cbuf__ InT*>(kL1KVOff), true, 0, asc_unit_flag_mode::ENABLE_UPDATE);
      sync_notify(PIPE_MTE1, PIPE_MTE2, 0); if (3 < total_loads) issue_kv(3);
      intra_wait(PIPE_FIX, 0); l0c2ub_f32(reinterpret_cast<__ubuf__ float*>(kUbSOff), l0c_s, M_PAD, BKV, 256, M_PAD, asc_dual_dst_mode::DUAL_DST_DISABLE, asc_unit_flag_mode::ENABLE_UPDATE, false);
      intra_arrive(PIPE_FIX, 2); sync_notify(PIPE_FIX, PIPE_M, 0); }
    for (int32_t stp = 0; stp < total_steps; ++stp) {
      const uint8_t s0 = static_cast<uint8_t>(stp & 1), s1 = static_cast<uint8_t>((stp + 1) & 1);
      const int32_t ct = stp / steps_per_h, cl = stp - ct * steps_per_h; const bool c_last = (cl + 1 == steps_per_h); const uint8_t c_qs = static_cast<uint8_t>(ct & 1);
      if (stp + 1 < total_steps) {
        const int32_t ns = stp + 1, nt = ns / steps_per_h; const uint8_t n_qs = static_cast<uint8_t>(nt & 1); __cbuf__ InT* l1_qn = reinterpret_cast<__cbuf__ InT*>(kL1QOff + n_qs * kQBytes);
        if (nt != ct) {
          int64_t qn_off = static_cast<int64_t>((bid + nt * grid) * GQA) * sqh;
          sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<uint8_t>(4 + n_qs)); gm2l1_nd2nz(l1_qn, buf_0 + qn_off, GQA, D, static_cast<uint64_t>(sqh), asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM); sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<uint8_t>(4 + n_qs)); sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<uint8_t>(4 + n_qs));
        }
        const uint8_t ks = static_cast<uint8_t>((2 * ns) % 3); __cc__ float* l0c_s1 = l0c_s + s1 * (M_PAD * BKV); sync_wait(PIPE_FIX, PIPE_M, s1); sync_wait(PIPE_MTE2, PIPE_MTE1, ks);
        gemm_nt_l1<M_PAD, D, BKV, 32>(l0c_s1, l1_qn, reinterpret_cast<__cbuf__ InT*>(kL1KVOff + ks * kKVBytes), true, 0, asc_unit_flag_mode::ENABLE_UPDATE);
        sync_notify(PIPE_MTE1, PIPE_MTE2, ks); if (2 * ns + 3 < total_loads) issue_kv(2 * ns + 3);
        intra_wait(PIPE_FIX, 0u + s1); l0c2ub_f32(reinterpret_cast<__ubuf__ float*>(kUbSOff + s1 * 32768u), l0c_s1, M_PAD, BKV, 256, M_PAD, asc_dual_dst_mode::DUAL_DST_DISABLE, asc_unit_flag_mode::ENABLE_UPDATE, false);
        intra_arrive(PIPE_FIX, 2u + s1); sync_notify(PIPE_FIX, PIPE_M, s1);
      }
      const uint8_t vs = static_cast<uint8_t>((2 * stp + 1) % 3); __cc__ float* l0c_o0 = l0c_o + s0 * (M_PAD * D);
      intra_wait(PIPE_MTE1, 6u + s0); sync_wait(PIPE_FIX, PIPE_M, static_cast<uint8_t>(2 + s0)); sync_wait(PIPE_MTE2, PIPE_MTE1, vs);
      gemm_nt_l1<M_PAD, BKV, D, 128>(l0c_o0, reinterpret_cast<__cbuf__ InT*>(kL1POff + s0 * kPBytes), reinterpret_cast<__cbuf__ InT*>(kL1KVOff + vs * kKVBytes), true, 0, asc_unit_flag_mode::ENABLE_UPDATE);
      intra_arrive(PIPE_MTE1, 4u + s0); sync_notify(PIPE_MTE1, PIPE_MTE2, vs); if (c_last) sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<uint8_t>(4 + c_qs)); if (2 * stp + 4 < total_loads) issue_kv(2 * stp + 4);
      intra_wait(PIPE_FIX, 8u + s0); l0c2ub_f32(reinterpret_cast<__ubuf__ float*>(kUbPVOff + s0 * kPVSlotBytes), l0c_o0, M_PAD, D, D, M_PAD, asc_dual_dst_mode::DUAL_DST_DISABLE, asc_unit_flag_mode::ENABLE_UPDATE, true);
      intra_arrive(PIPE_FIX, 10u + s0); sync_notify(PIPE_FIX, PIPE_M, static_cast<uint8_t>(2 + s0));
    }
    sync_wait(PIPE_MTE1, PIPE_MTE2, 0); sync_wait(PIPE_MTE1, PIPE_MTE2, 1); sync_wait(PIPE_MTE1, PIPE_MTE2, 2); sync_wait(PIPE_MTE1, PIPE_MTE2, 4); sync_wait(PIPE_MTE1, PIPE_MTE2, 5);
    for (uint8_t e = 0; e < 4; ++e) sync_wait(PIPE_FIX, PIPE_M, e); intra_wait(PIPE_FIX, 0); intra_wait(PIPE_FIX, 1); intra_wait(PIPE_FIX, 8); intra_wait(PIPE_FIX, 9);
  }
  if ASC_IS_AIV {
    if (asc_get_sub_block_id() != 0) return;
    __ubuf__ InT* ub_p = reinterpret_cast<__ubuf__ InT*>(kUbPOff); __ubuf__ float* ub_o = reinterpret_cast<__ubuf__ float*>(kUbOAccOff);
    __ubuf__ float* ub_ar = reinterpret_cast<__ubuf__ float*>(kUbARowOff); __ubuf__ int32_t* ub_cmr = reinterpret_cast<__ubuf__ int32_t*>(kUbCmrOff);
    __ubuf__ int32_t* ub_col = reinterpret_cast<__ubuf__ int32_t*>(kUbColOff); __ubuf__ InT* ub_out = reinterpret_cast<__ubuf__ InT*>(kUbOutOff);
    asc_vf_call<dec_zero_p_vf>(reinterpret_cast<__ubuf__ float*>(ub_p)); asc_sync_pipe(PIPE_V); init_idx_tables(ub_cmr, ub_col, reinterpret_cast<__ubuf__ float*>(0));
    intra_arrive(PIPE_V, 0); intra_arrive(PIPE_V, 1); intra_arrive(PIPE_V, 8); intra_arrive(PIPE_V, 9); sync_notify(PIPE_MTE3, PIPE_V, 0); sync_notify(PIPE_MTE3, PIPE_V, 1); sync_notify(PIPE_MTE3, PIPE_V, 2);
    auto run_dec_sm = [&](uint8_t sl, uint8_t qs, bool fst, int32_t vcols) __aicore__ {
      __ubuf__ float* us = reinterpret_cast<__ubuf__ float*>(kUbSOff + sl * 32768u); __ubuf__ InT* up = reinterpret_cast<__ubuf__ InT*>(kUbPOff + sl * 16384u);
      __ubuf__ float* um = reinterpret_cast<__ubuf__ float*>(kUbMOff + qs * 128u); __ubuf__ float* ul = reinterpret_cast<__ubuf__ float*>(kUbLOff + qs * 128u); __ubuf__ float* ua = reinterpret_cast<__ubuf__ float*>(kUbAOff + sl * 128u);
      intra_wait(PIPE_V, 2u + sl); sync_wait(PIPE_MTE3, PIPE_V, sl);
      if (vcols >= BKV) { if (fst) asc_vf_call<dec_sm_vf<InT,GQA,true,false>>(us,up,um,ul,ua,ub_col,sc_val,BKV); else asc_vf_call<dec_sm_vf<InT,GQA,false,false>>(us,up,um,ul,ua,ub_col,sc_val,BKV); }
      else              { if (fst) asc_vf_call<dec_sm_vf<InT,GQA,true,true>>(us,up,um,ul,ua,ub_col,sc_val,vcols); else asc_vf_call<dec_sm_vf<InT,GQA,false,true>>(us,up,um,ul,ua,ub_col,sc_val,vcols); }
      intra_arrive(PIPE_V, 0u + sl); sync_notify(PIPE_V, PIPE_MTE3, sl); sync_wait(PIPE_V, PIPE_MTE3, sl); intra_wait(PIPE_MTE3, 4u + sl); asc_copy_ub2l1(reinterpret_cast<__cbuf__ InT*>(kL1POff + sl * kPBytes), up, kPBytes);
      intra_arrive(PIPE_MTE3, 6u + sl); sync_notify(PIPE_MTE3, PIPE_V, sl);
    };
    run_dec_sm(0, 0, true, l_kv);
    for (int32_t stp = 0; stp < total_steps; ++stp) {
      const uint8_t s0 = static_cast<uint8_t>(stp & 1), s1 = static_cast<uint8_t>((stp + 1) & 1);
      const int32_t ct = stp / steps_per_h, cl = stp - ct * steps_per_h; const bool c_fst = (cl == 0), c_last = (cl + 1 == steps_per_h); const uint8_t c_qs = static_cast<uint8_t>(ct & 1);
      if (stp + 1 < total_steps) { const int32_t ns = stp + 1, nt = ns / steps_per_h, nl = ns - nt * steps_per_h; run_dec_sm(s1, static_cast<uint8_t>(nt & 1), nl == 0, l_kv - nl * BKV); }
      __ubuf__ float* upv = reinterpret_cast<__ubuf__ float*>(kUbPVOff + s0 * kPVSlotBytes); intra_wait(PIPE_V, 10u + s0);
      if (c_fst) { sync_wait(PIPE_MTE3, PIPE_V, 2); asc_vf_call<dec_o_upd_vf<GQA, D, true>>(ub_o, upv, reinterpret_cast<__ubuf__ float*>(kUbAOff + s0 * 128u), ub_ar); }
      else       { asc_vf_call<dec_o_upd_vf<GQA, D, false>>(ub_o, upv, reinterpret_cast<__ubuf__ float*>(kUbAOff + s0 * 128u), ub_ar); }
      intra_arrive(PIPE_V, 8u + s0);
      if (c_last) {
        const int32_t kvh = bid + ct * grid;
        int64_t o_off = static_cast<int64_t>(kvh * GQA) * sqh;
        asc_vf_call<dec_o_norm_store_vf<InT, GQA, D>>(ub_out, ub_o, reinterpret_cast<__ubuf__ float*>(kUbLOff + c_qs * 128u), ub_ar);
        sync_notify(PIPE_V, PIPE_MTE3, 2); sync_wait(PIPE_V, PIPE_MTE3, 2);
        ub2gm_2d(buf_3 + o_off, ub_out, GQA, D, static_cast<uint64_t>(sqh), D, asc_store_l2_cache_mode::NOTALLOC_CLEAN);
        sync_notify(PIPE_MTE3, PIPE_V, 2);
      }
    }
    sync_wait(PIPE_MTE3, PIPE_V, 0); sync_wait(PIPE_MTE3, PIPE_V, 1); sync_wait(PIPE_MTE3, PIPE_V, 2); intra_wait(PIPE_MTE3, 4); intra_wait(PIPE_MTE3, 5);
  }
}
)ASC";
  JsonObj meta;
  meta.str("entry_name", fnName).str("arch", "dav-3510").str("core_kind", "mix").str("skeleton", "StaggeredChainedRing")
      .boolean("enable_nz2nd", false).str("vector_mode", "simd").str("dtype", dtype).i64("bm", 16).i64("bn", 512).i64("bk", d)
      .i64("row_elems", d).i64("l1_bytes", 434176).i64("l0a_bytes", 1024).i64("l0b_bytes", 32768).i64("l0c_bytes", 81920)
      .i64("used_ub_bytes", 129280).i64("ub_ceiling_bytes", kUbSimdCeilingBytes).i64("dyn_ubuf_size", 0).i64("default_block_dim", kNumAicCores);
  return finishRes(os.str(), meta, "flash_attention", "asc950_cube_gqa_decode_direct_ring", "cube_gqa_decode_direct", "Single-dispatch direct GQA decode M_PAD=16 Cube + 3-slot L1 KV ring");
}

EmitterResult emitDecodeCombine(func::FuncOp fn, DictionaryAttr lp) {
  std::string fnName = sanitizeIdent(fn.getSymName()); auto params = getParams(fn);
  int64_t d = gI64(lp, "head_dim", 128), splits = gI64(lp, "num_splits", 8);
  StringRef dtype = gStr(lp, "dtype", "bf16_f32"); std::string inTy = (dtype == "f16_f32") ? "half" : "bfloat16_t";
  std::ostringstream os;
  os << R"ASC(
#include "c_api/asc_simd.h"
#include "simt_api/asc_bf16.h"
#include "simt_api/asc_fp16.h"
  __aicore__ inline void sync_notify(pipe_t s, pipe_t d, uint8_t id) { asc_sync_notify(s, d, static_cast<event_t>(id)); }
  __aicore__ inline void sync_wait(pipe_t s, pipe_t d, uint8_t id) { asc_sync_wait(s, d, static_cast<event_t>(id)); }
  template <typename T> __aicore__ inline void gm2ub_1d(__ubuf__ T* dst, __gm__ T* src, uint32_t elems) { asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(dst), reinterpret_cast<__gm__ uint8_t*>(src), static_cast<uint32_t>(elems * sizeof(T))); }
  template <typename T> __aicore__ inline void ub2gm_1d(__gm__ T* dst, __ubuf__ T* src, uint32_t elems, asc_store_l2_cache_mode l2) { asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(dst), reinterpret_cast<__ubuf__ uint8_t*>(src), 1, static_cast<uint32_t>(elems * sizeof(T)), l2, 0, 0); }
  __simd_callee__ inline void store_f16x(__ubuf__ bfloat16_t* dst, vector_float src, vector_bool m) { vector_bfloat16_t v = asc_float2bfloat16_rn(src, m, ASC_POSITION_EVEN); asc_storealign_pack(reinterpret_cast<__ubuf__ uint32_t*>(dst), reinterpret_cast<vector_uint32_t>(v), m); }
  __simd_callee__ inline void store_f16x(__ubuf__ half* dst, vector_float src, vector_bool m) { vector_half v = asc_float2half_rn(src, m, ASC_POSITION_EVEN); asc_storealign_pack(reinterpret_cast<__ubuf__ uint32_t*>(dst), reinterpret_cast<vector_uint32_t>(v), m); }
  template <typename OutT, int D> __simd_vf__ inline void comb_batch_vf(__ubuf__ OutT* __restrict__ ub_out, __ubuf__ float* __restrict__ ub_po, __ubuf__ float* __restrict__ ub_w, int32_t cnt, int32_t nsp) {
  uint32_t m64 = 64; vector_bool mask64 = asc_update_mask_b32(m64); for (int32_t r = 0; r < cnt; ++r) { __ubuf__ float* po_r = ub_po + r * nsp * D; __ubuf__ float* w_r = ub_w + r * 64; for (int32_t c = 0; c < D; c += 64) {
  vector_float acc = asc_mul(asc_loadalign(po_r + c), asc_loadalign_brc_elem(w_r + 0), mask64); for (int32_t s = 1; s < nsp; ++s) acc = asc_fma(asc_loadalign(po_r + s * D + c), asc_loadalign_brc_elem(w_r + s * 8), acc, mask64);
  store_f16x(ub_out + r * D + c, acc, mask64); } } } template <int SPLITS> __simd_vf__ inline void comb_weights_vf(__ubuf__ float* __restrict__ ub_lse, __ubuf__ float* __restrict__ ub_w, int32_t cnt) {
  uint32_t ms = SPLITS, m1 = 1; vector_bool mask_s = asc_update_mask_b32(ms), mask1 = asc_update_mask_b32(m1);
  vector_float vone = asc_duplicate_scalar(1.0f); for (int32_t r = 0; r < cnt; ++r) { vector_float vl = asc_loadalign(ub_lse + r * 64); asc_storealign(ub_w + r * 64, asc_reduce_max(vl, mask_s), mask1); asc_mem_bar(VST_VLD);
  vector_float vw = asc_exp_sub(vl, asc_loadalign_brc_elem(ub_w + r * 64), mask_s); asc_storealign(ub_w + r * 64, asc_div(vone, asc_max_scalar(asc_reduce_sum(vw, mask_s), 1.0e-20f, mask1), mask1), mask1); asc_mem_bar(VST_VLD);
  vector_float vn = asc_mul(vw, asc_loadalign_brc_elem(ub_w + r * 64), mask_s); asc_storealign(ub_lse + r * 64, vn, mask_s); asc_mem_bar(VST_VLD); } }
)ASC"
     << buildSig("__vector__", fnName, params) << " {\n"
     << "  asc_init(); using OutT = " << inTy << ";\n"
     << "  constexpr int32_t D = " << d << "; constexpr int32_t SPLITS = " << splits << ";\n"
     << "  constexpr uint32_t kUbPoOff = 0u; constexpr uint32_t kUbLseRawOff = 65536u; constexpr uint32_t kUbLsePadOff = 69632u; constexpr uint32_t kUbWOff = 73728u; constexpr uint32_t kUbOutOff = 77824u;\n"
     << R"ASC(
  const int32_t bid = static_cast<int32_t>(block_idx), grid = static_cast<int32_t>(block_num), rows = (total_rows > 0) ? total_rows : grid;
  __ubuf__ float* ub_po = reinterpret_cast<__ubuf__ float*>(kUbPoOff); __ubuf__ float* ub_lr = reinterpret_cast<__ubuf__ float*>(kUbLseRawOff);
  __ubuf__ float* ub_lp = reinterpret_cast<__ubuf__ float*>(kUbLsePadOff); __ubuf__ float* ub_w = reinterpret_cast<__ubuf__ float*>(kUbWOff);
  __ubuf__ OutT* ub_out = reinterpret_cast<__ubuf__ OutT*>(kUbOutOff); for (int32_t r0 = bid * 16; r0 < rows; r0 += grid * 16) { const int32_t cnt = (r0 + 16 <= rows) ? 16 : (rows - r0);
  gm2ub_1d(ub_po, buf_0 + static_cast<int64_t>(r0) * SPLITS * D, static_cast<uint32_t>(cnt * SPLITS * D)); if constexpr ((SPLITS * 4) % 32 == 0) {
  gm2ub_1d(ub_lr, buf_1 + static_cast<int64_t>(r0) * SPLITS, static_cast<uint32_t>(cnt * SPLITS)); sync_notify(PIPE_MTE2, PIPE_S, 0); sync_wait(PIPE_MTE2, PIPE_S, 0);
  for (int32_t r = 0; r < cnt; ++r) for (int32_t s = 0; s < SPLITS; ++s) ub_lp[r * 64 + s] = ub_lr[r * SPLITS + s]; } else { sync_notify(PIPE_MTE2, PIPE_S, 0); sync_wait(PIPE_MTE2, PIPE_S, 0);
  for (int32_t r = 0; r < cnt; ++r) for (int32_t s = 0; s < SPLITS; ++s) ub_lp[r * 64 + s] = buf_1[static_cast<int64_t>(r0 + r) * SPLITS + s]; }
  sync_notify(PIPE_S, PIPE_V, 0); sync_wait(PIPE_S, PIPE_V, 0); asc_vf_call<comb_weights_vf<SPLITS>>(ub_lp, ub_w, cnt); sync_notify(PIPE_V, PIPE_S, 0); sync_wait(PIPE_V, PIPE_S, 0);
  for (int32_t r = 0; r < cnt; ++r) for (int32_t s = 0; s < SPLITS; ++s) ub_w[r * 64 + s * 8] = ub_lp[r * 64 + s];
  sync_notify(PIPE_S, PIPE_V, 1); sync_wait(PIPE_S, PIPE_V, 1); asc_vf_call<comb_batch_vf<OutT, D>>(ub_out, ub_po, ub_w, cnt, SPLITS); sync_notify(PIPE_V, PIPE_MTE3, 0); sync_wait(PIPE_V, PIPE_MTE3, 0);
  ub2gm_1d(buf_2 + static_cast<int64_t>(r0) * D, ub_out, static_cast<uint32_t>(cnt * D), asc_store_l2_cache_mode::NOTALLOC_CLEAN); sync_notify(PIPE_MTE3, PIPE_V, 0); sync_wait(PIPE_MTE3, PIPE_V, 0); } }
)ASC";
  JsonObj meta;
  meta.str("entry_name", fnName).str("arch", "dav-3510").str("core_kind", "vector").boolean("enable_nz2nd", true)
      .str("vector_mode", "simd").str("dtype", dtype).i64("stages", 2).i64("row_elems", splits * d)
      .i64("used_ub_bytes", 81920).i64("ub_ceiling_bytes", kUbSimdCeilingBytes).i64("dyn_ubuf_size", 0).i64("default_block_dim", kNumAivCores);
  return finishRes(os.str(), meta, "flash_attention", "asc950_simd_splitkv_combine", "simd_splitkv_combine", "64-AIV batched SimdVF Split-KV LSE combine");
}

EmitterResult emitNdFallback(func::FuncOp fn, DictionaryAttr lp) {
  std::string fnName = sanitizeIdent(fn.getSymName()); auto params = getParams(fn);
  int64_t d = gI64(lp, "head_dim", 128), gqa = gI64(lp, "gqa_group", 1), win = gI64(lp, "window_size", 256);
  double cap = gF64(lp, "softcap", 0.0);
  bool isCausal = gBool(lp, "is_causal", false), hasSm = gBool(lp, "has_score_mod", false), hasCsr = gBool(lp, "has_csr", false), hasCap = hasSm && (cap > 0.0);
  StringRef dtype = gStr(lp, "dtype", "bf16_f32"); std::string inTy = (dtype == "f32_f32" || (!params.empty() && params[0].cType == "float")) ? "float" : ((dtype == "f16_f32") ? "half" : "bfloat16_t");
  llvm::SmallVector<std::string> sc; for (auto &p : params) if (!p.isMem) sc.push_back(p.name);
  bool multiB = (!hasSm && !hasCsr && sc.size() >= 9);
  std::string sLen = sc.size() > 0 ? sc[0] : "4096", hQ = sc.size() > 1 ? sc[1] : "16";
  std::string sQh = multiB ? sc[3] : (sc.size() > 3 ? (hasSm || hasCsr ? sc[3] : sc[2]) : "0");
  std::string sQm = multiB ? sc[4] : (sc.size() > 4 ? (hasSm || hasCsr ? sc[4] : sc[3]) : std::to_string(d));
  std::string sKh = multiB ? sc[6] : (sc.size() >= 7 && !hasSm && !hasCsr ? sc[4] : sQh);
  std::string sQb = multiB ? sc[2] : ((hasSm || hasCsr) && sc.size() > 2 ? sc[2] : ("(" + hQ + "*" + sQh + ")"));
  std::string sKb = multiB ? sc[5] : ((hasSm || hasCsr) ? sQb : ("(" + hQ + "*" + sKh + ")"));
  std::string sKn = multiB ? sc[7] : (sc.size() >= 7 && !hasSm && !hasCsr ? sc[5] : sQm), scale = !sc.empty() ? sc.back() : "0.0883883476f";
  std::ostringstream os;
  os << kPreamble << R"ASC(
  template <typename InT, int D, bool CAUSAL, bool SM, bool HAS_CAP>
  __simd_vf__ inline void nd_soft_vf(__ubuf__ float* u_s, __ubuf__ InT* u_p, __ubuf__ float* u_o, __ubuf__ float* u_m, __ubuf__ float* u_l, __ubuf__ int32_t* u_col, float s_eff, float cap, float slope, int32_t q_off, int32_t k_off, int32_t win, int32_t s_kv, int32_t first_kv) {
  uint32_t n64 = 64, n4 = 4, n1 = 1; vector_bool full = asc_update_mask_b32(n64), m4 = asc_update_mask_b32(n4), m1 = asc_update_mask_b32(n1); vector_float vneg = asc_duplicate_scalar(-1.0e30f), vz = asc_duplicate_scalar(0.0f), vone = asc_duplicate_scalar(1.0f);
  vector_int32_t vcol = asc_add_scalar(asc_loadalign(u_col), k_off, full); vector_int32_t vncol = asc_loadalign(u_col + 64);
  for (int32_t r = 0; r < 32; ++r) { const int32_t qr = q_off + r; vector_float vs = asc_loadalign(u_s + r * 64);
  if constexpr (SM && HAS_CAP) { vector_float z = asc_min_scalar(asc_max_scalar(asc_mul_scalar(vs, s_eff, full), -20.0f, full), 20.0f, full); vector_float ez = asc_exp(z, full); vs = asc_mul_scalar(asc_div(asc_sub(ez, vone, full), asc_add(ez, vone, full), full), cap, full); }
  else { vs = asc_mul_scalar(vs, s_eff, full); } vector_int32_t vd = asc_add_scalar(vncol, qr - k_off, full); if constexpr (SM) vs = asc_sub(vs, asc_mul_scalar(asc_int322float_rn(vd, full), slope, full), full);
  vs = asc_select(vs, vneg, asc_lt_scalar(vcol, s_kv, full)); if constexpr (CAUSAL || SM) vs = asc_select(vs, vneg, asc_ge_scalar(vd, 0, full));
  if constexpr (SM) vs = asc_select(vs, vneg, asc_lt_scalar(vd, win, full));
  vector_float dm8 = asc_reduce_max_datablock(vs, full), el, eh, dm4, dm2, rmax, mo, mn, al, lo; asc_deintlv(el, eh, dm8, dm8); dm4 = asc_max(el, eh, m4); asc_deintlv(el, eh, dm4, dm4); dm2 = asc_max(el, eh, m4); asc_deintlv(el, eh, dm2, dm2); rmax = asc_max(el, eh, m1);
  if (first_kv != 0) { mo = vneg; mn = rmax; al = vz; lo = vz; } else { mo = asc_loadalign(u_m + r * 8); mn = asc_max(mo, rmax, m1); al = asc_select(asc_exp_sub(mo, mn, full), vz, asc_gt_scalar(mo, -1.0e20f, full)); lo = asc_loadalign(u_l + r * 8); }
  asc_storealign(u_m + r * 8, mn, m1); asc_storealign(u_m + 32 * 8 + r * 8, al, m1); asc_mem_bar(VST_VLD); vector_float mb = asc_loadalign_brc_elem(u_m + r * 8), alb = asc_loadalign_brc_elem(u_m + 32 * 8 + r * 8);
  vector_float vp = asc_select(asc_exp_sub(vs, mb, full), vz, asc_gt_scalar(vs, -1.0e25f, full)); store_f16x(u_p + r * 64, vp, full);
  vector_float ds8 = asc_reduce_sum_datablock(vp, full); vector_float rsum = asc_pair_reduce_sum(asc_pair_reduce_sum(asc_pair_reduce_sum(ds8, full), full), full); asc_storealign(u_l + r * 8, asc_fma(lo, al, rsum, m1), m1);
  for (int32_t d = 0; d < D; d += 64) { if (first_kv != 0) asc_storealign(u_o + r * D + d, vz, full); else asc_storealign(u_o + r * D + d, asc_mul(asc_loadalign(u_o + r * D + d), alb, full), full); } } }
  template <typename InT, int D> __simd_vf__ inline void nd_fin_vf(__ubuf__ float* u_o, __ubuf__ float* u_pv, __ubuf__ float* u_l, __ubuf__ InT* u_out, int32_t mode) {
  uint32_t n64 = 64, n1 = 1; vector_bool full = asc_update_mask_b32(n64), m1 = asc_update_mask_b32(n1); vector_float vone = asc_duplicate_scalar(1.0f);
  if (mode == 2) { vector_float vz = asc_duplicate_scalar(0.0f); for (int32_t r = 0; r < 32; ++r) for (int32_t d = 0; d < D; d += 64) store_f16x(u_out + r * D + d, vz, full); return; } for (int32_t r = 0; r < 32; ++r) {
  if (mode == 0) { for (int32_t d = 0; d < D; d += 64) asc_storealign(u_o + r * D + d, asc_add(asc_loadalign(u_o + r * D + d), asc_loadalign(u_pv + r * D + d), full), full); }
  else { asc_storealign(u_l + r * 8, asc_div(vone, asc_max_scalar(asc_loadalign(u_l + r * 8), 1.0e-20f, m1), m1), m1); asc_mem_bar(VST_VLD); vector_float inv = asc_loadalign_brc_elem(u_l + r * 8);
  for (int32_t d = 0; d < D; d += 64) store_f16x(u_out + r * D + d, asc_mul(asc_loadalign(u_o + r * D + d), inv, full), full); } } }
)ASC"
     << buildSig("__mix__(1, 2)", fnName, params) << " {\n"
     << "  asc_init(); using InT = " << inTy << ";\n"
     << "  constexpr int32_t BM = 64; constexpr int32_t HM = 32; constexpr int32_t BN = 64; constexpr int32_t D = " << d << "; constexpr int32_t GQA = " << gqa << "; constexpr int32_t WIN = " << win << ";\n"
     << "  constexpr bool IS_CAUSAL = " << ((isCausal || hasSm) ? "true" : "false") << "; constexpr bool HAS_SM = " << (hasSm ? "true" : "false") << "; constexpr bool HAS_CSR = " << (hasCsr ? "true" : "false") << "; constexpr bool HAS_CAP = " << (hasCap ? "true" : "false") << ";\n"
     << "  constexpr uint32_t kL1QOff = 0u; constexpr uint32_t kL1KOff = 32768u; constexpr uint32_t kL1VOff = 65536u; constexpr uint32_t kL1POff = 98304u;\n"
     << "  constexpr uint32_t kUbSOff = 0u; constexpr uint32_t kUbPOff = 8192u; constexpr uint32_t kUbOOff = 16384u; constexpr uint32_t kUbPVOff = 32768u; constexpr uint32_t kUbMOff = 49152u; constexpr uint32_t kUbLOff = 51200u; constexpr uint32_t kUbColOff = 53248u;\n"
     << "  const int32_t s_q = static_cast<int32_t>(" << sLen << "), h_q = static_cast<int32_t>(" << hQ << "), bh_q = (total_rows > 0 && s_q > 0) ? (total_rows / s_q) : h_q;\n"
     << "  const int64_t sqb = static_cast<int64_t>(" << sQb << "), sqh = static_cast<int64_t>(" << sQh << "), sqm = static_cast<int64_t>(" << sQm << ");\n"
     << "  const int64_t skb = static_cast<int64_t>(" << sKb << "), skh = static_cast<int64_t>(" << sKh << "), skn = static_cast<int64_t>(" << sKn << ");\n"
     << "  const float sc_val = static_cast<float>(" << scale << "), cap_val = " << fmtFloat(cap) << ", s_eff = HAS_CAP ? (2.0f * sc_val / cap_val) : sc_val;\n"
     << "  __gm__ float* sp_sl = " << (hasSm ? "buf_4" : "reinterpret_cast<__gm__ float*>(0)") << ";\n"
     << "  __gm__ int32_t* csr_r = " << (hasCsr ? "buf_4" : "reinterpret_cast<__gm__ int32_t*>(0)") << ";\n"
     << "  __gm__ int32_t* csr_c = " << (hasCsr ? "buf_5" : "reinterpret_cast<__gm__ int32_t*>(0)") << ";\n"
     << R"ASC(
  const int32_t s_kv = (!IS_CAUSAL && !HAS_CSR && skn == D && skh >= D && (skh % D == 0) && (skh / D) <= 65536) ? static_cast<int32_t>(skh / D) : s_q;
  const int32_t q_tiles = (s_q + BM - 1) / BM, kv_tiles = (s_kv + BN - 1) / BN, total_t = bh_q * q_tiles;
  const int32_t bid = static_cast<int32_t>(block_idx), grid = static_cast<int32_t>(block_num); bool is_1d_ptr = false; int32_t max_keep = 0; if constexpr (HAS_CSR) { is_1d_ptr = (csr_r[0] == 0);
  if (is_1d_ptr) { for (int32_t i = 0; i < q_tiles; ++i) if (csr_r[i] > csr_r[i + 1]) { is_1d_ptr = false; break; } if (is_1d_ptr && csr_r[q_tiles] == 0) is_1d_ptr = false; }
  if (!is_1d_ptr) { for (int32_t i = 0; i < bh_q * q_tiles; ++i) if (csr_r[i] > max_keep) max_keep = csr_r[i]; } }
  if ASC_IS_AIV { __ubuf__ int32_t* uc = reinterpret_cast<__ubuf__ int32_t*>(kUbColOff); for (int i = 0; i < 64; ++i) { uc[i] = i; uc[64 + i] = -i; } asc_sync_pipe(PIPE_S); } for (int32_t tid = bid; tid < total_t; tid += grid) {
  const int32_t qh = tid / q_tiles, qm = tid - qh * q_tiles, bi = qh / h_q, hql = qh - bi * h_q, hkvl = hql / GQA;
  const int64_t qo = static_cast<int64_t>(bi) * sqb + static_cast<int64_t>(hql) * sqh, kvo = static_cast<int64_t>(bi) * skb + static_cast<int64_t>(hkvl) * skh; int32_t ks = 0, nkv = kv_tiles; __gm__ int32_t* c_idx = csr_c;
  if constexpr (HAS_CSR) { if (is_1d_ptr) { nkv = csr_r[qm + 1] - csr_r[qm]; c_idx = csr_c + static_cast<int64_t>(csr_r[qm]); } else { const int32_t r = qh * q_tiles + qm; nkv = csr_r[r]; c_idx = csr_c + static_cast<int64_t>(r) * max_keep; } }
  else if constexpr (HAS_SM) { ks = (qm * BM > WIN - 1) ? ((qm * BM - (WIN - 1)) / BN) : 0; const int32_t ke = (qm < kv_tiles - 1) ? qm : (kv_tiles - 1); nkv = (ke >= ks) ? (ke - ks + 1) : 0; }
  else if constexpr (IS_CAUSAL) { nkv = (qm + 1 < kv_tiles) ? (qm + 1) : kv_tiles; } if (nkv <= 0) {
  if ASC_IS_AIV { const int32_t sid = asc_get_sub_block_id(); __ubuf__ InT* uo = reinterpret_cast<__ubuf__ InT*>(kUbSOff); asc_vf_call<nd_fin_vf<InT, D>>(reinterpret_cast<__ubuf__ float*>(kUbOOff), reinterpret_cast<__ubuf__ float*>(kUbPVOff), reinterpret_cast<__ubuf__ float*>(kUbLOff), uo, 2); sync_notify(PIPE_V, PIPE_MTE3, 1); sync_wait(PIPE_V, PIPE_MTE3, 1); store_o_tile<HM, D>(buf_3 + qo, uo, qm * BM + sid * HM, s_q, static_cast<uint64_t>(sqm)); }
  continue; } if ASC_IS_AIC { __cc__ float* l0c_s = reinterpret_cast<__cc__ float*>(0); __cc__ float* l0c_o = reinterpret_cast<__cc__ float*>(65536);
  load_nd_padded<BM, D>(reinterpret_cast<__cbuf__ InT*>(kL1QOff), buf_0 + qo, static_cast<int64_t>(qm) * BM, s_q, static_cast<uint64_t>(sqm), asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
  sync_notify(PIPE_MTE2, PIPE_MTE1, 0); sync_wait(PIPE_MTE2, PIPE_MTE1, 0); for (int32_t ki = 0; ki < nkv; ++ki) { const int32_t kb = HAS_CSR ? c_idx[ki] : (ks + ki);
  load_nd_padded<BN, D>(reinterpret_cast<__cbuf__ InT*>(kL1KOff), buf_1 + kvo, static_cast<int64_t>(kb) * BN, s_kv, static_cast<uint64_t>(skn), asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
  sync_notify(PIPE_MTE2, PIPE_MTE1, 1); sync_wait(PIPE_MTE2, PIPE_MTE1, 1); gemm_nt_l1<BM, D, BN, 64>(l0c_s, reinterpret_cast<__cbuf__ InT*>(kL1QOff), reinterpret_cast<__cbuf__ InT*>(kL1KOff), true, 0, asc_unit_flag_mode::DISABLE);
  sync_notify(PIPE_M, PIPE_FIX, 0); sync_wait(PIPE_M, PIPE_FIX, 0); l0c2ub_f32(reinterpret_cast<__ubuf__ float*>(kUbSOff), l0c_s, BM, BN, BN, BM, asc_dual_dst_mode::DUAL_DST_SPLIT_M, asc_unit_flag_mode::DISABLE, true);
  aic_sig_both(PIPE_FIX, 0); load_dn_padded<BN, D>(reinterpret_cast<__cbuf__ InT*>(kL1VOff), buf_2 + kvo, static_cast<int64_t>(kb) * BN, s_kv, static_cast<uint64_t>(skn), asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
  aic_wait_both(PIPE_MTE1, 1); sync_notify(PIPE_MTE2, PIPE_MTE1, 2); sync_wait(PIPE_MTE2, PIPE_MTE1, 2);
  gemm_nt_l1<BM, BN, D, 64>(l0c_o, reinterpret_cast<__cbuf__ InT*>(kL1POff), reinterpret_cast<__cbuf__ InT*>(kL1VOff), true, 2, asc_unit_flag_mode::DISABLE); sync_notify(PIPE_M, PIPE_FIX, 1); sync_wait(PIPE_M, PIPE_FIX, 1);
  l0c2ub_f32(reinterpret_cast<__ubuf__ float*>(kUbPVOff), l0c_o, BM, D, D, BM, asc_dual_dst_mode::DUAL_DST_SPLIT_M, asc_unit_flag_mode::DISABLE, true); aic_sig_both(PIPE_FIX, 2); aic_wait_both(PIPE_M, 3); asc_sync_pipe(PIPE_ALL); } } if ASC_IS_AIV {
  const int32_t sid = asc_get_sub_block_id(); const float slp = HAS_SM ? sp_sl[qh % h_q] : 0.0f; __ubuf__ float* us = reinterpret_cast<__ubuf__ float*>(kUbSOff); __ubuf__ InT* up = reinterpret_cast<__ubuf__ InT*>(kUbPOff);
  __ubuf__ float* uo = reinterpret_cast<__ubuf__ float*>(kUbOOff); __ubuf__ float* upv = reinterpret_cast<__ubuf__ float*>(kUbPVOff);
  __ubuf__ float* um = reinterpret_cast<__ubuf__ float*>(kUbMOff); __ubuf__ float* ul = reinterpret_cast<__ubuf__ float*>(kUbLOff); __ubuf__ int32_t* uc = reinterpret_cast<__ubuf__ int32_t*>(kUbColOff);
  for (int32_t ki = 0; ki < nkv; ++ki) { const int32_t kb = HAS_CSR ? c_idx[ki] : (ks + ki); intra_wait(PIPE_V, 0);
  asc_vf_call<nd_soft_vf<InT, D, IS_CAUSAL, HAS_SM, HAS_CAP>>(us, up, uo, um, ul, uc, s_eff, cap_val, slp, qm * BM + sid * HM, kb * BN, WIN, s_kv, ki == 0 ? 1 : 0); sync_notify(PIPE_V, PIPE_MTE3, 0); sync_wait(PIPE_V, PIPE_MTE3, 0);
  constexpr int32_t kC0P = static_cast<int32_t>(32u / sizeof(InT)); for (int32_t pb = 0; pb < BN / kC0P; ++pb) asc_copy_ub2l1(reinterpret_cast<__cbuf__ InT*>(kL1POff) + (pb * BM + sid * HM) * kC0P, up + pb * kC0P, HM, 1, static_cast<uint16_t>(BN / kC0P - 1), 0); intra_arrive(PIPE_MTE3, 1); intra_wait(PIPE_V, 2);
  asc_vf_call<nd_fin_vf<InT, D>>(uo, upv, ul, reinterpret_cast<__ubuf__ InT*>(us), 0); asc_sync_pipe(PIPE_ALL); intra_arrive(PIPE_V, 3); }
  asc_vf_call<nd_fin_vf<InT, D>>(uo, upv, ul, reinterpret_cast<__ubuf__ InT*>(us), 1); sync_notify(PIPE_V, PIPE_MTE3, 2); sync_wait(PIPE_V, PIPE_MTE3, 2);
  store_o_tile<HM, D>(buf_3 + qo, reinterpret_cast<__ubuf__ InT*>(us), qm * BM + sid * HM, s_q, static_cast<uint64_t>(sqm)); } } }
)ASC";
  JsonObj meta;
  meta.str("entry_name", fnName).str("arch", "dav-3510").str("core_kind", "mix").str("skeleton", "StaggeredChainedRing")
      .boolean("enable_nz2nd", true).str("vector_mode", "simd").str("dtype", dtype).i64("bm", 64).i64("bn", 64).i64("bk", d)
      .i64("row_elems", d).i64("l1_bytes", 65536).i64("l0a_bytes", 8192).i64("l0b_bytes", 8192).i64("l0c_bytes", 131072)
      .i64("used_ub_bytes", 49664).i64("ub_ceiling_bytes", kUbSimdCeilingBytes).i64("dyn_ubuf_size", 0).i64("default_block_dim", kNumAicCores);
  return finishRes(os.str(), meta, (hasSm || hasCsr) ? "sparse_attention" : "flash_attention", "asc950_attn_ring_nd_fallback", "nd_fallback", "enable_nz2nd=true ND StaggeredChainedRing fallback");
}

constexpr const char *kFa2BwdHelpers = R"ASC(
  __simd_vf__ inline void prep_row_brc_vf(__ubuf__ float* __restrict__ ub_lse, __ubuf__ float* __restrict__ ub_d,
      __ubuf__ float* __restrict__ ub_lse_pair, __ubuf__ float* __restrict__ ub_d_pair) {
    uint32_t m64 = 64; vector_bool mask64 = asc_update_mask_b32(m64);
    vector_float vlo, vhi;
    vector_float vl = asc_loadalign(ub_lse);
    asc_intlv(vlo, vhi, vl, vl);
    asc_storealign(ub_lse_pair, vlo, mask64);
    asc_storealign(ub_lse_pair + 64, vhi, mask64);
    vector_float vd = asc_loadalign(ub_d);
    asc_intlv(vlo, vhi, vd, vd);
    asc_storealign(ub_d_pair, vlo, mask64);
    asc_storealign(ub_d_pair + 64, vhi, mask64);
  }
  template <typename InT, bool IS_CAUSAL>
  __simd_vf__ inline void bwd_dkv_nz_vf(__ubuf__ float* __restrict__ ub_st, __ubuf__ float* __restrict__ ub_dpt,
      __ubuf__ float* __restrict__ ub_lse, __ubuf__ float* __restrict__ ub_d,
      __ubuf__ float* __restrict__ ub_lse_rep, __ubuf__ float* __restrict__ ub_d_rep,
      __ubuf__ InT* __restrict__ ub_pt, __ubuf__ InT* __restrict__ ub_dst,
      __ubuf__ int32_t* __restrict__ ub_cmr, __ubuf__ int32_t* __restrict__ ub_col, __ubuf__ int32_t* __restrict__ ub_row,
      float scale, int32_t k_base, int32_t q_base, int32_t s_kv, int32_t s_q) {
    uint32_t m64 = 64, m16 = 16;
    vector_bool mask64 = asc_update_mask_b32(m64), mask16 = asc_update_mask_b32(m16);
    for (int32_t cb = 0; cb < 8; ++cb) {
      vector_float vl = asc_loadalign(ub_lse + cb * 16), vd = asc_loadalign(ub_d + cb * 16);
      const int32_t ro = cb * 64;
      asc_storealign(ub_lse_rep + ro + 0, vl, mask16); asc_storealign(ub_lse_rep + ro + 16, vl, mask16);
      asc_storealign(ub_lse_rep + ro + 32, vl, mask16); asc_storealign(ub_lse_rep + ro + 48, vl, mask16);
      asc_storealign(ub_d_rep + ro + 0, vd, mask16); asc_storealign(ub_d_rep + ro + 16, vd, mask16);
      asc_storealign(ub_d_rep + ro + 32, vd, mask16); asc_storealign(ub_d_rep + ro + 48, vd, mask16);
    }
    asc_mem_bar(VST_VLD);
    const bool interior = (k_base + 64 <= s_kv) && (q_base + 128 <= s_q) && (!IS_CAUSAL || q_base >= k_base + 63);
    if (interior) {
      for (int32_t cb = 0; cb < 8; ++cb) {
        vector_float vlse = asc_loadalign(ub_lse_rep + cb * 64);
        vector_float vd = asc_loadalign(ub_d_rep + cb * 64);
        const int32_t co = cb * 1024;
        for (int32_t rg = 0; rg < 16; rg += 2) {
          const int32_t o0 = co + rg * 64, o1 = o0 + 64;
          vector_float vp0 = asc_exp_sub(asc_mul_scalar(asc_loadalign(ub_st + o0), scale, mask64), vlse, mask64);
          vector_float vp1 = asc_exp_sub(asc_mul_scalar(asc_loadalign(ub_st + o1), scale, mask64), vlse, mask64);
          store_f16x(ub_pt + o0, vp0, mask64); store_f16x(ub_pt + o1, vp1, mask64);
          vector_float vds0 = asc_mul_scalar(asc_mul(vp0, asc_sub(asc_loadalign(ub_dpt + o0), vd, mask64), mask64), scale, mask64);
          vector_float vds1 = asc_mul_scalar(asc_mul(vp1, asc_sub(asc_loadalign(ub_dpt + o1), vd, mask64), mask64), scale, mask64);
          store_f16x(ub_dst + o0, vds0, mask64); store_f16x(ub_dst + o1, vds1, mask64);
        }
      }
      return;
    }
    vector_float vzero = asc_duplicate_scalar(0.0f);
    vector_int32_t vcmr = asc_loadalign(ub_cmr), vcol = asc_loadalign(ub_col), vrow = asc_loadalign(ub_row);
    const int32_t q_lim = s_q - q_base, k_lim = s_kv - k_base;
    for (int32_t cb = 0; cb < 8; ++cb) {
      const int32_t co = cb * 1024, qb_c = q_base + cb * 16;
      if (qb_c >= s_q || (IS_CAUSAL && (qb_c + 15 < k_base))) {
        for (int32_t rg = 0; rg < 16; ++rg) { store_f16x(ub_pt + co + rg * 64, vzero, mask64); store_f16x(ub_dst + co + rg * 64, vzero, mask64); }
        continue;
      }
      vector_float vlse = asc_loadalign(ub_lse_rep + cb * 64), vd = asc_loadalign(ub_d_rep + cb * 64);
      const bool q_full = (qb_c + 16 <= s_q);
      vector_bool mq = asc_lt_scalar(vcol, q_lim - cb * 16, mask64);
      for (int32_t rg = 0; rg < 16; ++rg) {
        const int32_t o = co + rg * 64, kb_r = k_base + rg * 4;
        if (kb_r >= s_kv || (IS_CAUSAL && (qb_c + 15 < kb_r))) {
          store_f16x(ub_pt + o, vzero, mask64); store_f16x(ub_dst + o, vzero, mask64);
          continue;
        }
        vector_float vp = asc_exp_sub(asc_mul_scalar(asc_loadalign(ub_st + o), scale, mask64), vlse, mask64);
        bool masked = false;
        vector_bool mc = mq;
        if (!q_full) { masked = true; }
        if (kb_r + 4 > s_kv) {
          vector_bool mk = asc_lt_scalar(vrow, k_lim - rg * 4, mask64);
          mc = masked ? asc_and(mc, mk, mask64) : mk;
          masked = true;
        }
        if constexpr (IS_CAUSAL) {
          if (qb_c < kb_r + 3) {
            vector_bool mge = asc_ge_scalar(vcmr, (kb_r - q_base) - cb * 16, mask64);
            mc = masked ? asc_and(mc, mge, mask64) : mge;
            masked = true;
          }
        }
        if (masked) vp = asc_select(vp, vzero, mc);
        store_f16x(ub_pt + o, vp, mask64);
        vector_float vds = asc_mul_scalar(asc_mul(vp, asc_sub(asc_loadalign(ub_dpt + o), vd, mask64), mask64), scale, mask64);
        if (masked) vds = asc_select(vds, vzero, mc);
        store_f16x(ub_dst + o, vds, mask64);
      }
    }
  }
  template <typename InT, bool IS_CAUSAL>
  __simd_vf__ inline void bwd_dq_nz_vf(__ubuf__ float* __restrict__ ub_s, __ubuf__ float* __restrict__ ub_dp,
      __ubuf__ float* __restrict__ ub_lse_pair, __ubuf__ float* __restrict__ ub_d_pair,
      __ubuf__ InT* __restrict__ ub_ds,
      __ubuf__ int32_t* __restrict__ ub_cmr, __ubuf__ int32_t* __restrict__ ub_col, __ubuf__ int32_t* __restrict__ ub_row,
      float scale, int32_t q_base, int32_t k_base, int32_t s_q, int32_t s_kv) {
    uint32_t m64 = 64; vector_bool mask64 = asc_update_mask_b32(m64);
    const bool interior = (q_base + 64 <= s_q) && (k_base + 128 <= s_kv) && (!IS_CAUSAL || k_base + 127 <= q_base);
    if (interior) {
      for (int32_t rg = 0; rg < 16; ++rg) {
        vector_float vlse = asc_loadalign_brc_elem2datablock(ub_lse_pair + rg * 8);
        vector_float vd = asc_loadalign_brc_elem2datablock(ub_d_pair + rg * 8);
        const int32_t ro = rg * 64;
#pragma unroll
        for (int32_t cb = 0; cb < 8; cb += 2) {
          const int32_t o0 = cb * 1024 + ro, o1 = (cb + 1) * 1024 + ro;
          vector_float vp0 = asc_exp_sub(asc_mul_scalar(asc_loadalign(ub_s + o0), scale, mask64), vlse, mask64);
          vector_float vp1 = asc_exp_sub(asc_mul_scalar(asc_loadalign(ub_s + o1), scale, mask64), vlse, mask64);
          vector_float vds0 = asc_mul_scalar(asc_mul(vp0, asc_sub(asc_loadalign(ub_dp + o0), vd, mask64), mask64), scale, mask64);
          vector_float vds1 = asc_mul_scalar(asc_mul(vp1, asc_sub(asc_loadalign(ub_dp + o1), vd, mask64), mask64), scale, mask64);
          store_f16x(ub_ds + o0, vds0, mask64); store_f16x(ub_ds + o1, vds1, mask64);
        }
      }
      return;
    }
    vector_float vzero = asc_duplicate_scalar(0.0f);
    vector_int32_t vcmr = asc_loadalign(ub_cmr), vcol = asc_loadalign(ub_col), vrow = asc_loadalign(ub_row);
    const int32_t q_lim = s_q - q_base, k_lim = s_kv - k_base;
    for (int32_t rg = 0; rg < 16; ++rg) {
      const int32_t ro = rg * 64, qb_r = q_base + rg * 4;
      if (qb_r >= s_q || (IS_CAUSAL && (k_base > qb_r + 3))) {
        for (int32_t cb = 0; cb < 8; ++cb) store_f16x(ub_ds + cb * 1024 + ro, vzero, mask64);
        continue;
      }
      vector_float vlse = asc_loadalign_brc_elem2datablock(ub_lse_pair + rg * 8);
      vector_float vd = asc_loadalign_brc_elem2datablock(ub_d_pair + rg * 8);
      const bool q_full = (qb_r + 4 <= s_q);
      vector_bool mq = asc_lt_scalar(vrow, q_lim - rg * 4, mask64);
      for (int32_t cb = 0; cb < 8; ++cb) {
        const int32_t o = cb * 1024 + ro, kb_c = k_base + cb * 16;
        if (kb_c >= s_kv || (IS_CAUSAL && (kb_c > qb_r + 3))) {
          store_f16x(ub_ds + o, vzero, mask64);
          continue;
        }
        vector_float vp = asc_exp_sub(asc_mul_scalar(asc_loadalign(ub_s + o), scale, mask64), vlse, mask64);
        bool masked = false;
        vector_bool mc = mq;
        if (!q_full) { masked = true; }
        if (kb_c + 16 > s_kv) {
          vector_bool mk = asc_lt_scalar(vcol, k_lim - cb * 16, mask64);
          mc = masked ? asc_and(mc, mk, mask64) : mk;
          masked = true;
        }
        if constexpr (IS_CAUSAL) {
          if (kb_c + 15 > qb_r) {
            vector_bool mle = asc_le_scalar(vcmr, (qb_r - k_base) - cb * 16, mask64);
            mc = masked ? asc_and(mc, mle, mask64) : mle;
            masked = true;
          }
        }
        if (masked) vp = asc_select(vp, vzero, mc);
        vector_float vds = asc_mul_scalar(asc_mul(vp, asc_sub(asc_loadalign(ub_dp + o), vd, mask64), mask64), scale, mask64);
        if (masked) vds = asc_select(vds, vzero, mc);
        store_f16x(ub_ds + o, vds, mask64);
      }
    }
  }
)ASC";

EmitterResult emitFa2BwdDkv(func::FuncOp fn, DictionaryAttr lp) {
  std::string fnName = sanitizeIdent(fn.getSymName()); auto params = getParams(fn);
  int64_t d = gI64(lp, "head_dim", 128), gqa = std::max<int64_t>(1, gI64(lp, "gqa_group", 1));
  bool isCausal = gBool(lp, "is_causal", true);
  StringRef dtype = gStr(lp, "dtype", "bf16_f32");
  std::string inTy = (dtype == "f16_f32") ? "half" : "bfloat16_t";
  std::string qm = (dtype == "f16_f32") ? "QuantMode_t::F322F16" : "QuantMode_t::F322BF16";
  llvm::SmallVector<std::string> sc; for (auto &p : params) if (!p.isMem) sc.push_back(p.name);
  std::string sLen = sc.size() > 0 ? sc[0] : "1024", hQ = sc.size() > 1 ? sc[1] : "16";
  std::string sQb = sc.size() >= 9 ? sc[2] : "0", sQh = sc.size() >= 9 ? sc[3] : "0", sQm = sc.size() >= 9 ? sc[4] : std::to_string(d);
  std::string sKb = sc.size() >= 9 ? sc[5] : "0", sKh = sc.size() >= 9 ? sc[6] : "0", sKn = sc.size() >= 9 ? sc[7] : std::to_string(d);
  std::string scale = !sc.empty() ? sc.back() : "0.0883883476f";
  int64_t kvB = 128 * d * 2, qB = 128 * d * 2, pB = 128 * 128 * 2;
  int64_t l1B = 2 * kvB + 8 * qB + 4 * pB;
  int64_t l0cB = 2 * 128 * d * 4 + 2 * 128 * 128 * 4;
  int64_t ubTot = 203520;
  std::ostringstream os;
  os << kPreamble << kFa2BwdHelpers << "\n" << buildSig("__mix__(1, 2)", fnName, params) << " {\n"
     << "  asc_init(); using InT = " << inTy << ";\n"
     << "  constexpr int32_t BKV = 128; constexpr int32_t HALF_KV = 64; constexpr int32_t BQ = 128; constexpr int32_t D = " << d << "; constexpr int32_t GQA = " << gqa << ";\n"
     << "  constexpr int32_t K_SUB_D = (D == 128) ? 64 : 32; constexpr bool IS_CAUSAL = " << (isCausal ? "true" : "false") << ";\n"
     << "  constexpr uint32_t kKVBytes = BKV*D*2u; constexpr uint32_t kQBytes = BQ*D*2u; constexpr uint32_t kPBytes = BKV*BQ*2u;\n"
     << "  constexpr uint32_t kL1KOff = 0u; constexpr uint32_t kL1VOff = kKVBytes;\n"
     << "  constexpr uint32_t kL1QndOff = 2u*kKVBytes; constexpr uint32_t kL1QdnOff = kL1QndOff + 2u*kQBytes;\n"
     << "  constexpr uint32_t kL1dOndOff = kL1QdnOff + 2u*kQBytes; constexpr uint32_t kL1dOdnOff = kL1dOndOff + 2u*kQBytes;\n"
     << "  constexpr uint32_t kL1PTOff = kL1dOdnOff + 2u*kQBytes; constexpr uint32_t kL1dSTOff = kL1PTOff + 2u*kPBytes;\n"
     << "  constexpr uint32_t kUbStOff = 0u; constexpr uint32_t kUbDptOff = 65536u; constexpr uint32_t kUbPtOff = 131072u; constexpr uint32_t kUbDstOff = 163840u;\n"
     << "  constexpr uint32_t kUbLseOff = 196608u; constexpr uint32_t kUbDOff = 197632u;\n"
     << "  constexpr uint32_t kUbLseRepOff = 198656u; constexpr uint32_t kUbDRepOff = 200704u;\n"
     << "  constexpr uint32_t kUbCmrOff = 202752u; constexpr uint32_t kUbColOff = 203008u; constexpr uint32_t kUbRowOff = 203264u;\n"
     << "  const int32_t s_q = static_cast<int32_t>(" << sLen << "), h_q = static_cast<int32_t>(" << hQ << "), h_kv = h_q / GQA;\n"
     << "  const int64_t sqb = static_cast<int64_t>(" << sQb << "), sqh = static_cast<int64_t>(" << sQh << "), sqm = static_cast<int64_t>(" << sQm << ");\n"
     << "  const int64_t skb = static_cast<int64_t>(" << sKb << "), skh = static_cast<int64_t>(" << sKh << "), skn = static_cast<int64_t>(" << sKn << ");\n"
     << "  const float sc_val = static_cast<float>(" << scale << ");\n"
     << "  const int32_t bh_q = (total_rows > 0 && s_q > 0) ? (total_rows / s_q) : h_q, bh_kv = bh_q / GQA;\n"
     << "  const int32_t s_kv = s_q;\n"
     << "  const int32_t num_kv_tiles = (s_kv + BKV - 1) / BKV, num_q_tiles = (s_q + BQ - 1) / BQ, total_tiles = bh_kv * num_kv_tiles;\n"
     << "  const int32_t bid = static_cast<int32_t>(block_idx), grid = static_cast<int32_t>(block_num);\n"
     << "  if (bid >= total_tiles || s_q <= 0 || s_kv <= 0) return;\n"
     << "  if ASC_IS_AIC {\n"
     << "    __cc__ float* l0c_dk = reinterpret_cast<__cc__ float*>(0);\n"
     << "    __cc__ float* l0c_dv = reinterpret_cast<__cc__ float*>(BKV * D * 4);\n"
     << "    __cc__ float* l0c_st = reinterpret_cast<__cc__ float*>(2 * BKV * D * 4);\n"
     << "    __cc__ float* l0c_dpt = reinterpret_cast<__cc__ float*>(2 * BKV * D * 4 + BKV * BQ * 4);\n"
     << "    aic_sig_both(PIPE_MTE1, 4); aic_sig_both(PIPE_MTE1, 5);\n"
     << "    sync_notify(PIPE_MTE1, PIPE_MTE2, 0); sync_notify(PIPE_MTE1, PIPE_MTE2, 1); sync_notify(PIPE_MTE1, PIPE_MTE2, 2);\n"
     << "    sync_notify(PIPE_FIX, PIPE_M, 0); sync_notify(PIPE_FIX, PIPE_M, 1); sync_notify(PIPE_FIX, PIPE_M, 2);\n"
     << "    for (int32_t tid = bid; tid < total_tiles; tid += grid) {\n"
     << "      const int32_t kvh = tid / num_kv_tiles, kv_blk = ((tid - kvh * num_kv_tiles) + kvh * 7) % num_kv_tiles;\n"
     << "      const int32_t bi = kvh / h_kv, hkvl = kvh - bi * h_kv;\n"
     << "      const int64_t kvo = static_cast<int64_t>(bi) * skb + static_cast<int64_t>(hkvl) * skh;\n"
     << "      const int32_t kv_row0 = kv_blk * BKV, act_kv = (s_kv - kv_row0 < BKV) ? (s_kv - kv_row0) : BKV;\n"
     << "      const int32_t qi_start = IS_CAUSAL ? kv_blk : 0;\n"
     << "      const int32_t num_q_steps = num_q_tiles - qi_start, total_steps = GQA * num_q_steps;\n"
     << "      if (total_steps <= 0 || act_kv <= 0) continue;\n"
     << "      auto load_q_step = [&](int32_t stp) __aicore__ {\n"
     << "        const int32_t gq = stp / num_q_steps, qi = qi_start + (stp - gq * num_q_steps);\n"
     << "        const int32_t hql = hkvl * GQA + gq, q_row0 = qi * BQ;\n"
     << "        const int64_t qo = static_cast<int64_t>(bi) * sqb + static_cast<int64_t>(hql) * sqh;\n"
     << "        const uint8_t s = static_cast<uint8_t>(stp & 1);\n"
     << "        sync_wait(PIPE_MTE1, PIPE_MTE2, s);\n"
     << "        load_nd_padded<BQ, D>(reinterpret_cast<__cbuf__ InT*>(kL1QndOff + s * kQBytes), buf_0 + qo, q_row0, s_q, static_cast<uint64_t>(sqm), asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);\n"
     << "        load_nd_padded<BQ, D>(reinterpret_cast<__cbuf__ InT*>(kL1dOndOff + s * kQBytes), buf_3 + qo, q_row0, s_q, static_cast<uint64_t>(sqm), asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);\n"
     << "        load_dn_padded<BQ, D>(reinterpret_cast<__cbuf__ InT*>(kL1QdnOff + s * kQBytes), buf_0 + qo, q_row0, s_q, static_cast<uint64_t>(sqm), asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);\n"
     << "        load_dn_padded<BQ, D>(reinterpret_cast<__cbuf__ InT*>(kL1dOdnOff + s * kQBytes), buf_3 + qo, q_row0, s_q, static_cast<uint64_t>(sqm), asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);\n"
     << "        sync_notify(PIPE_MTE2, PIPE_MTE1, s);\n"
     << "      };\n"
     << "      sync_wait(PIPE_MTE1, PIPE_MTE2, 2);\n"
     << "      load_nd_padded<BKV, D>(reinterpret_cast<__cbuf__ InT*>(kL1KOff), buf_1 + kvo, kv_row0, s_kv, static_cast<uint64_t>(skn), asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);\n"
     << "      load_nd_padded<BKV, D>(reinterpret_cast<__cbuf__ InT*>(kL1VOff), buf_2 + kvo, kv_row0, s_kv, static_cast<uint64_t>(skn), asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);\n"
     << "      sync_notify(PIPE_MTE2, PIPE_MTE1, 2);\n"
     << "      load_q_step(0);\n"
     << "      sync_wait(PIPE_MTE2, PIPE_MTE1, 2);\n"
     << "      for (int32_t step = 0; step < total_steps; ++step) {\n"
     << "        const uint8_t sl = static_cast<uint8_t>(step & 1), ps = static_cast<uint8_t>((step - 1) & 1);\n"
     << "        sync_wait(PIPE_MTE2, PIPE_MTE1, sl);\n"
     << "        sync_wait(PIPE_FIX, PIPE_M, 0);\n"
     << "        gemm_nt_l1<BKV, D, BQ, K_SUB_D>(l0c_st, reinterpret_cast<__cbuf__ InT*>(kL1KOff), reinterpret_cast<__cbuf__ InT*>(kL1QndOff + sl * kQBytes), true, 0, asc_unit_flag_mode::ENABLE_UPDATE);\n"
     << "        aic_wait_both(PIPE_FIX, 0u + sl);\n"
     << "        l0c2ub_f32(reinterpret_cast<__ubuf__ float*>(kUbStOff + sl * 32768u), l0c_st, BKV, BQ, 1024, BKV, asc_dual_dst_mode::DUAL_DST_SPLIT_M, asc_unit_flag_mode::ENABLE_UPDATE, false);\n"
     << "        sync_notify(PIPE_FIX, PIPE_M, 0);\n"
     << "        sync_wait(PIPE_FIX, PIPE_M, 2);\n"
     << "        gemm_nt_l1<BKV, D, BQ, K_SUB_D>(l0c_dpt, reinterpret_cast<__cbuf__ InT*>(kL1VOff), reinterpret_cast<__cbuf__ InT*>(kL1dOndOff + sl * kQBytes), true, 0, asc_unit_flag_mode::ENABLE_UPDATE);\n"
     << "        l0c2ub_f32(reinterpret_cast<__ubuf__ float*>(kUbDptOff + sl * 32768u), l0c_dpt, BKV, BQ, 1024, BKV, asc_dual_dst_mode::DUAL_DST_SPLIT_M, asc_unit_flag_mode::ENABLE_UPDATE, false);\n"
     << "        aic_sig_both(PIPE_FIX, 2u + sl); sync_notify(PIPE_FIX, PIPE_M, 2);\n"
     << "        if (step == 0 && total_steps > 1) load_q_step(1);\n"
     << "        if (step > 0) {\n"
     << "          if (step == 1) sync_wait(PIPE_FIX, PIPE_M, 1);\n"
     << "          aic_wait_both(PIPE_MTE1, 6u + ps);\n"
     << "          gemm_nt_l1<BKV, BQ, D, 64>(l0c_dv, reinterpret_cast<__cbuf__ InT*>(kL1PTOff + ps * kPBytes), reinterpret_cast<__cbuf__ InT*>(kL1dOdnOff + ps * kQBytes), step == 1, 0, asc_unit_flag_mode::DISABLE);\n"
     << "          gemm_nt_l1<BKV, BQ, D, 64>(l0c_dk, reinterpret_cast<__cbuf__ InT*>(kL1dSTOff + ps * kPBytes), reinterpret_cast<__cbuf__ InT*>(kL1QdnOff + ps * kQBytes), step == 1, 0, asc_unit_flag_mode::DISABLE);\n"
     << "          aic_sig_both(PIPE_MTE1, 4u + ps); sync_notify(PIPE_MTE1, PIPE_MTE2, ps);\n"
     << "          if (step + 1 < total_steps) load_q_step(step + 1);\n"
     << "        }\n"
     << "      }\n"
     << "      { const uint8_t ps = static_cast<uint8_t>((total_steps - 1) & 1);\n"
     << "        if (total_steps == 1) sync_wait(PIPE_FIX, PIPE_M, 1);\n"
     << "        aic_wait_both(PIPE_MTE1, 6u + ps);\n"
     << "        gemm_nt_l1<BKV, BQ, D, 64>(l0c_dv, reinterpret_cast<__cbuf__ InT*>(kL1PTOff + ps * kPBytes), reinterpret_cast<__cbuf__ InT*>(kL1dOdnOff + ps * kQBytes), total_steps == 1, 0, asc_unit_flag_mode::DISABLE);\n"
     << "        gemm_nt_l1<BKV, BQ, D, 64>(l0c_dk, reinterpret_cast<__cbuf__ InT*>(kL1dSTOff + ps * kPBytes), reinterpret_cast<__cbuf__ InT*>(kL1QdnOff + ps * kQBytes), total_steps == 1, 0, asc_unit_flag_mode::DISABLE);\n"
     << "        aic_sig_both(PIPE_MTE1, 4u + ps); sync_notify(PIPE_MTE1, PIPE_MTE2, ps); }\n"
     << "      sync_notify(PIPE_MTE1, PIPE_MTE2, 2);\n"
     << "      sync_notify(PIPE_M, PIPE_FIX, 1); sync_wait(PIPE_M, PIPE_FIX, 1);\n"
     << "      asc_set_l0c_copy_nz_para(1, 0, 0);\n"
     << "      asc_copy_l0c2gm(buf_6 + kvo + static_cast<int64_t>(kv_row0) * skn, l0c_dk, D, static_cast<uint16_t>(act_kv), static_cast<uint32_t>(skn), BKV, asc_store_l2_cache_mode::NOTALLOC_CLEAN, asc_unit_flag_mode::DISABLE, " << qm << ", asc_relu_pre_mode::NONE, false, true, false, false);\n"
     << "      asc_copy_l0c2gm(buf_7 + kvo + static_cast<int64_t>(kv_row0) * skn, l0c_dv, D, static_cast<uint16_t>(act_kv), static_cast<uint32_t>(skn), BKV, asc_store_l2_cache_mode::NOTALLOC_CLEAN, asc_unit_flag_mode::DISABLE, " << qm << ", asc_relu_pre_mode::NONE, false, true, false, false);\n"
     << "      sync_notify(PIPE_FIX, PIPE_M, 1);\n"
     << "    }\n"
     << "    sync_wait(PIPE_MTE1, PIPE_MTE2, 0); sync_wait(PIPE_MTE1, PIPE_MTE2, 1); sync_wait(PIPE_MTE1, PIPE_MTE2, 2);\n"
     << "    sync_wait(PIPE_FIX, PIPE_M, 0); sync_wait(PIPE_FIX, PIPE_M, 1); sync_wait(PIPE_FIX, PIPE_M, 2);\n"
     << "    aic_wait_both(PIPE_FIX, 0); aic_wait_both(PIPE_FIX, 1);\n"
     << "  }\n"
     << "  if ASC_IS_AIV {\n"
     << "    const int32_t sid = asc_get_sub_block_id();\n"
     << "    __ubuf__ int32_t* ub_cmr = reinterpret_cast<__ubuf__ int32_t*>(kUbCmrOff);\n"
     << "    __ubuf__ int32_t* ub_col = reinterpret_cast<__ubuf__ int32_t*>(kUbColOff);\n"
     << "    __ubuf__ int32_t* ub_row = reinterpret_cast<__ubuf__ int32_t*>(kUbRowOff);\n"
     << "    __ubuf__ float* ub_lse_rep = reinterpret_cast<__ubuf__ float*>(kUbLseRepOff);\n"
     << "    __ubuf__ float* ub_d_rep = reinterpret_cast<__ubuf__ float*>(kUbDRepOff);\n"
     << "    for (int32_t rr = 0; rr < 4; ++rr) for (int32_t c = 0; c < 16; ++c) { ub_cmr[rr * 16 + c] = c - rr; ub_col[rr * 16 + c] = c; ub_row[rr * 16 + c] = rr; }\n"
     << "    asc_dcci_entire_ub(); sync_notify(PIPE_S, PIPE_V, 3); sync_wait(PIPE_S, PIPE_V, 3);\n"
     << "    intra_arrive(PIPE_V, 0); intra_arrive(PIPE_V, 1);\n"
     << "    sync_notify(PIPE_V, PIPE_MTE2, 0); sync_notify(PIPE_V, PIPE_MTE2, 1);\n"
     << "    sync_notify(PIPE_MTE3, PIPE_V, 0); sync_notify(PIPE_MTE3, PIPE_V, 1);\n"
     << "    for (int32_t tid = bid; tid < total_tiles; tid += grid) {\n"
     << "      const int32_t kvh = tid / num_kv_tiles, kv_blk = ((tid - kvh * num_kv_tiles) + kvh * 7) % num_kv_tiles;\n"
     << "      const int32_t bi = kvh / h_kv, hkvl = kvh - bi * h_kv;\n"
     << "      const int32_t kv_row0 = kv_blk * BKV, act_kv = (s_kv - kv_row0 < BKV) ? (s_kv - kv_row0) : BKV;\n"
     << "      const int32_t qi_start = IS_CAUSAL ? kv_blk : 0;\n"
     << "      const int32_t num_q_steps = num_q_tiles - qi_start, total_steps = GQA * num_q_steps;\n"
     << "      if (total_steps <= 0 || act_kv <= 0) continue;\n"
     << "      for (int32_t step = 0; step < total_steps; ++step) {\n"
     << "        const int32_t gq = step / num_q_steps, qi = qi_start + (step - gq * num_q_steps);\n"
     << "        const int32_t qh = bi * h_q + hkvl * GQA + gq;\n"
     << "        const uint8_t sl = static_cast<uint8_t>(step & 1);\n"
     << "        const int32_t q_row0 = qi * BQ, act_q = (s_q - q_row0 < BQ) ? (s_q - q_row0) : BQ;\n"
     << "        __ubuf__ float* ub_st = reinterpret_cast<__ubuf__ float*>(kUbStOff + sl * 32768u);\n"
     << "        __ubuf__ float* ub_dpt = reinterpret_cast<__ubuf__ float*>(kUbDptOff + sl * 32768u);\n"
     << "        __ubuf__ InT* ub_pt = reinterpret_cast<__ubuf__ InT*>(kUbPtOff + sl * 16384u);\n"
     << "        __ubuf__ InT* ub_dst = reinterpret_cast<__ubuf__ InT*>(kUbDstOff + sl * 16384u);\n"
     << "        __ubuf__ float* ub_lse = reinterpret_cast<__ubuf__ float*>(kUbLseOff + sl * 512u);\n"
     << "        __ubuf__ float* ub_d = reinterpret_cast<__ubuf__ float*>(kUbDOff + sl * 512u);\n"
     << "        sync_wait(PIPE_V, PIPE_MTE2, sl);\n"
     << "        gm2ub_1d(ub_lse, buf_4 + static_cast<int64_t>(qh) * s_q + q_row0, static_cast<uint32_t>(act_q));\n"
     << "        gm2ub_1d(ub_d, buf_5 + static_cast<int64_t>(qh) * s_q + q_row0, static_cast<uint32_t>(act_q));\n"
     << "        sync_notify(PIPE_MTE2, PIPE_V, sl); sync_wait(PIPE_MTE2, PIPE_V, sl);\n"
     << "        intra_wait(PIPE_V, 2u + sl); sync_wait(PIPE_MTE3, PIPE_V, sl);\n"
     << "        asc_vf_call<bwd_dkv_nz_vf<InT, IS_CAUSAL>>(ub_st, ub_dpt, ub_lse, ub_d, ub_lse_rep, ub_d_rep, ub_pt, ub_dst, ub_cmr, ub_col, ub_row, sc_val, kv_row0 + sid * HALF_KV, q_row0, s_kv, s_q);\n"
     << "        sync_notify(PIPE_V, PIPE_MTE2, sl); intra_arrive(PIPE_V, 0u + sl);\n"
     << "        sync_notify(PIPE_V, PIPE_MTE3, sl); sync_wait(PIPE_V, PIPE_MTE3, sl);\n"
     << "        intra_wait(PIPE_MTE3, 4u + sl);\n"
     << "        asc_copy_ub2l1(reinterpret_cast<__cbuf__ InT*>(kL1PTOff + sl * kPBytes) + sid * 1024, ub_pt, 8, 64, 0, 64);\n"
     << "        asc_copy_ub2l1(reinterpret_cast<__cbuf__ InT*>(kL1dSTOff + sl * kPBytes) + sid * 1024, ub_dst, 8, 64, 0, 64);\n"
     << "        intra_arrive(PIPE_MTE3, 6u + sl); sync_notify(PIPE_MTE3, PIPE_V, sl);\n"
     << "      }\n"
     << "    }\n"
     << "    sync_wait(PIPE_V, PIPE_MTE2, 0); sync_wait(PIPE_V, PIPE_MTE2, 1);\n"
     << "    sync_wait(PIPE_MTE3, PIPE_V, 0); sync_wait(PIPE_MTE3, PIPE_V, 1);\n"
     << "    intra_wait(PIPE_MTE3, 4); intra_wait(PIPE_MTE3, 5);\n"
     << "  }\n"
     << "}\n";
  JsonObj meta;
  meta.str("entry_name", fnName).str("arch", "dav-3510").str("core_kind", "mix").str("skeleton", "StaggeredChainedRing")
      .boolean("enable_nz2nd", false).str("vector_mode", "simd").str("dtype", dtype).i64("bm", 128).i64("bn", 128).i64("bk", d)
      .i64("row_elems", d).i64("l1_bytes", l1B).i64("l0a_bytes", 16384).i64("l0b_bytes", 16384).i64("l0c_bytes", l0cB)
      .i64("used_ub_bytes", ubTot).i64("ub_ceiling_bytes", kUbSimdCeilingBytes).i64("dyn_ubuf_size", 0).i64("default_block_dim", kNumAicCores);
  return finishRes(os.str(), meta, "flash_attention", "asc950_fa2_bwd_dkv", "fa2_bwd_dkv", "128x128 Proof-7 NZ16 L0C-resident 2-stage FA2 backward dK/dV");
}

EmitterResult emitFa2BwdDq(func::FuncOp fn, DictionaryAttr lp) {
  std::string fnName = sanitizeIdent(fn.getSymName()); auto params = getParams(fn);
  int64_t d = gI64(lp, "head_dim", 128), gqa = std::max<int64_t>(1, gI64(lp, "gqa_group", 1));
  bool isCausal = gBool(lp, "is_causal", true);
  StringRef dtype = gStr(lp, "dtype", "bf16_f32");
  std::string inTy = (dtype == "f16_f32") ? "half" : "bfloat16_t";
  std::string qm = (dtype == "f16_f32") ? "QuantMode_t::F322F16" : "QuantMode_t::F322BF16";
  llvm::SmallVector<std::string> sc; for (auto &p : params) if (!p.isMem) sc.push_back(p.name);
  std::string sLen = sc.size() > 0 ? sc[0] : "1024", hQ = sc.size() > 1 ? sc[1] : "16";
  std::string sQb = sc.size() >= 9 ? sc[2] : "0", sQh = sc.size() >= 9 ? sc[3] : "0", sQm = sc.size() >= 9 ? sc[4] : std::to_string(d);
  std::string sKb = sc.size() >= 9 ? sc[5] : "0", sKh = sc.size() >= 9 ? sc[6] : "0", sKn = sc.size() >= 9 ? sc[7] : std::to_string(d);
  std::string scale = !sc.empty() ? sc.back() : "0.0883883476f";
  int64_t qB = 128 * d * 2, kvB = 128 * d * 2, pB = 128 * 128 * 2;
  int64_t l1B = 2 * qB + 6 * kvB + 2 * pB;
  int64_t l0cB = 128 * d * 4 + 2 * 128 * 128 * 4;
  int64_t ubTot = 166144;
  std::ostringstream os;
  os << kPreamble << kFa2BwdHelpers << "\n" << buildSig("__mix__(1, 2)", fnName, params) << " {\n"
     << "  asc_init(); using InT = " << inTy << ";\n"
     << "  constexpr int32_t BQ = 128; constexpr int32_t HALF_Q = 64; constexpr int32_t BKV = 128; constexpr int32_t D = " << d << "; constexpr int32_t GQA = " << gqa << ";\n"
     << "  constexpr int32_t K_SUB_D = (D == 128) ? 64 : 32; constexpr bool IS_CAUSAL = " << (isCausal ? "true" : "false") << ";\n"
     << "  constexpr uint32_t kQBytes = BQ*D*2u; constexpr uint32_t kKVBytes = BKV*D*2u; constexpr uint32_t kPBytes = BQ*BKV*2u;\n"
     << "  constexpr uint32_t kL1QOff = 0u; constexpr uint32_t kL1dOOff = kQBytes;\n"
     << "  constexpr uint32_t kL1KndOff = 2u*kQBytes; constexpr uint32_t kL1KdnOff = kL1KndOff + 2u*kKVBytes;\n"
     << "  constexpr uint32_t kL1VndOff = kL1KdnOff + 2u*kKVBytes; constexpr uint32_t kL1dSOff = kL1VndOff + 2u*kKVBytes;\n"
     << "  constexpr uint32_t kUbSOff = 0u; constexpr uint32_t kUbDpOff = 65536u; constexpr uint32_t kUbDsOff = 131072u;\n"
     << "  constexpr uint32_t kUbLseOff = 163840u; constexpr uint32_t kUbDOff = 164096u;\n"
     << "  constexpr uint32_t kUbLsePairOff = 164352u; constexpr uint32_t kUbDPairOff = 164864u;\n"
     << "  constexpr uint32_t kUbCmrOff = 165376u; constexpr uint32_t kUbColOff = 165632u; constexpr uint32_t kUbRowOff = 165888u;\n"
     << "  const int32_t s_q = static_cast<int32_t>(" << sLen << "), h_q = static_cast<int32_t>(" << hQ << ");\n"
     << "  const int64_t sqb = static_cast<int64_t>(" << sQb << "), sqh = static_cast<int64_t>(" << sQh << "), sqm = static_cast<int64_t>(" << sQm << ");\n"
     << "  const int64_t skb = static_cast<int64_t>(" << sKb << "), skh = static_cast<int64_t>(" << sKh << "), skn = static_cast<int64_t>(" << sKn << ");\n"
     << "  const float sc_val = static_cast<float>(" << scale << ");\n"
     << "  const int32_t bh_q = (total_rows > 0 && s_q > 0) ? (total_rows / s_q) : h_q, s_kv = s_q;\n"
     << "  const int32_t num_q_tiles = (s_q + BQ - 1) / BQ, num_kv_tiles = (s_kv + BKV - 1) / BKV, total_tiles = bh_q * num_q_tiles;\n"
     << "  const int32_t bid = static_cast<int32_t>(block_idx), grid = static_cast<int32_t>(block_num);\n"
     << "  if (bid >= total_tiles || s_q <= 0 || s_kv <= 0) return;\n"
     << "  if ASC_IS_AIC {\n"
     << "    __cc__ float* l0c_dq = reinterpret_cast<__cc__ float*>(0);\n"
     << "    __cc__ float* l0c_s = reinterpret_cast<__cc__ float*>(BQ * D * 4);\n"
     << "    __cc__ float* l0c_dp = reinterpret_cast<__cc__ float*>(BQ * D * 4 + BQ * BKV * 4);\n"
     << "    aic_sig_both(PIPE_MTE1, 4); aic_sig_both(PIPE_MTE1, 5);\n"
     << "    sync_notify(PIPE_MTE1, PIPE_MTE2, 0); sync_notify(PIPE_MTE1, PIPE_MTE2, 1); sync_notify(PIPE_MTE1, PIPE_MTE2, 2);\n"
     << "    sync_notify(PIPE_FIX, PIPE_M, 0); sync_notify(PIPE_FIX, PIPE_M, 1); sync_notify(PIPE_FIX, PIPE_M, 2);\n"
     << "    for (int32_t tid = bid; tid < total_tiles; tid += grid) {\n"
     << "      const int32_t qh = tid / num_q_tiles, q_blk = ((tid - qh * num_q_tiles) + qh * 7) % num_q_tiles;\n"
     << "      const int32_t bi = qh / h_q, hql = qh - bi * h_q, hkvl = hql / GQA;\n"
     << "      const int64_t qo = static_cast<int64_t>(bi) * sqb + static_cast<int64_t>(hql) * sqh;\n"
     << "      const int64_t kvo = static_cast<int64_t>(bi) * skb + static_cast<int64_t>(hkvl) * skh;\n"
     << "      const int32_t q_row0 = q_blk * BQ, act_q = (s_q - q_row0 < BQ) ? (s_q - q_row0) : BQ;\n"
     << "      const int32_t k_end = IS_CAUSAL ? ((q_blk + 1 < num_kv_tiles) ? (q_blk + 1) : num_kv_tiles) : num_kv_tiles;\n"
     << "      if (k_end <= 0 || act_q <= 0) continue;\n"
     << "      auto load_kv_step = [&](int32_t k_idx) __aicore__ {\n"
     << "        const uint8_t s = static_cast<uint8_t>(k_idx & 1);\n"
     << "        const int32_t k_row0 = k_idx * BKV;\n"
     << "        sync_wait(PIPE_MTE1, PIPE_MTE2, s);\n"
     << "        load_nd_padded<BKV, D>(reinterpret_cast<__cbuf__ InT*>(kL1KndOff + s * kKVBytes), buf_1 + kvo, k_row0, s_kv, static_cast<uint64_t>(skn), asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);\n"
     << "        load_nd_padded<BKV, D>(reinterpret_cast<__cbuf__ InT*>(kL1VndOff + s * kKVBytes), buf_2 + kvo, k_row0, s_kv, static_cast<uint64_t>(skn), asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);\n"
     << "        load_dn_padded<BKV, D>(reinterpret_cast<__cbuf__ InT*>(kL1KdnOff + s * kKVBytes), buf_1 + kvo, k_row0, s_kv, static_cast<uint64_t>(skn), asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);\n"
     << "        sync_notify(PIPE_MTE2, PIPE_MTE1, s);\n"
     << "      };\n"
     << "      sync_wait(PIPE_MTE1, PIPE_MTE2, 2);\n"
     << "      load_nd_padded<BQ, D>(reinterpret_cast<__cbuf__ InT*>(kL1QOff), buf_0 + qo, q_row0, s_q, static_cast<uint64_t>(sqm), asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);\n"
     << "      load_nd_padded<BQ, D>(reinterpret_cast<__cbuf__ InT*>(kL1dOOff), buf_3 + qo, q_row0, s_q, static_cast<uint64_t>(sqm), asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);\n"
     << "      sync_notify(PIPE_MTE2, PIPE_MTE1, 2);\n"
     << "      load_kv_step(0);\n"
     << "      sync_wait(PIPE_MTE2, PIPE_MTE1, 2);\n"
     << "      for (int32_t ki = 0; ki < k_end; ++ki) {\n"
     << "        const uint8_t sl = static_cast<uint8_t>(ki & 1), ps = static_cast<uint8_t>((ki - 1) & 1);\n"
     << "        sync_wait(PIPE_MTE2, PIPE_MTE1, sl);\n"
     << "        sync_wait(PIPE_FIX, PIPE_M, 0);\n"
     << "        gemm_nt_l1<BQ, D, BKV, K_SUB_D>(l0c_s, reinterpret_cast<__cbuf__ InT*>(kL1QOff), reinterpret_cast<__cbuf__ InT*>(kL1KndOff + sl * kKVBytes), true, 0, asc_unit_flag_mode::ENABLE_UPDATE);\n"
     << "        aic_wait_both(PIPE_FIX, 0u + sl);\n"
     << "        l0c2ub_f32(reinterpret_cast<__ubuf__ float*>(kUbSOff + sl * 32768u), l0c_s, BQ, BKV, 1024, BQ, asc_dual_dst_mode::DUAL_DST_SPLIT_M, asc_unit_flag_mode::ENABLE_UPDATE, false);\n"
     << "        sync_notify(PIPE_FIX, PIPE_M, 0);\n"
     << "        sync_wait(PIPE_FIX, PIPE_M, 2);\n"
     << "        gemm_nt_l1<BQ, D, BKV, K_SUB_D>(l0c_dp, reinterpret_cast<__cbuf__ InT*>(kL1dOOff), reinterpret_cast<__cbuf__ InT*>(kL1VndOff + sl * kKVBytes), true, 0, asc_unit_flag_mode::ENABLE_UPDATE);\n"
     << "        l0c2ub_f32(reinterpret_cast<__ubuf__ float*>(kUbDpOff + sl * 32768u), l0c_dp, BQ, BKV, 1024, BQ, asc_dual_dst_mode::DUAL_DST_SPLIT_M, asc_unit_flag_mode::ENABLE_UPDATE, false);\n"
     << "        aic_sig_both(PIPE_FIX, 2u + sl); sync_notify(PIPE_FIX, PIPE_M, 2);\n"
     << "        if (ki == 0 && k_end > 1) load_kv_step(1);\n"
     << "        if (ki > 0) {\n"
     << "          if (ki == 1) sync_wait(PIPE_FIX, PIPE_M, 1);\n"
     << "          aic_wait_both(PIPE_MTE1, 6u + ps);\n"
     << "          gemm_nt_l1<BQ, BKV, D, 64>(l0c_dq, reinterpret_cast<__cbuf__ InT*>(kL1dSOff + ps * kPBytes), reinterpret_cast<__cbuf__ InT*>(kL1KdnOff + ps * kKVBytes), ki == 1, 0, asc_unit_flag_mode::DISABLE);\n"
     << "          aic_sig_both(PIPE_MTE1, 4u + ps); sync_notify(PIPE_MTE1, PIPE_MTE2, ps);\n"
     << "          if (ki + 1 < k_end) load_kv_step(ki + 1);\n"
     << "        }\n"
     << "      }\n"
     << "      { const uint8_t ps = static_cast<uint8_t>((k_end - 1) & 1);\n"
     << "        if (k_end == 1) sync_wait(PIPE_FIX, PIPE_M, 1);\n"
     << "        aic_wait_both(PIPE_MTE1, 6u + ps);\n"
     << "        gemm_nt_l1<BQ, BKV, D, 64>(l0c_dq, reinterpret_cast<__cbuf__ InT*>(kL1dSOff + ps * kPBytes), reinterpret_cast<__cbuf__ InT*>(kL1KdnOff + ps * kKVBytes), k_end == 1, 0, asc_unit_flag_mode::DISABLE);\n"
     << "        aic_sig_both(PIPE_MTE1, 4u + ps); sync_notify(PIPE_MTE1, PIPE_MTE2, ps); }\n"
     << "      sync_notify(PIPE_MTE1, PIPE_MTE2, 2);\n"
     << "      sync_notify(PIPE_M, PIPE_FIX, 1); sync_wait(PIPE_M, PIPE_FIX, 1);\n"
     << "      asc_set_l0c_copy_nz_para(1, 0, 0);\n"
     << "      asc_copy_l0c2gm(buf_6 + qo + static_cast<int64_t>(q_row0) * sqm, l0c_dq, D, static_cast<uint16_t>(act_q), static_cast<uint32_t>(sqm), BQ, asc_store_l2_cache_mode::NOTALLOC_CLEAN, asc_unit_flag_mode::DISABLE, " << qm << ", asc_relu_pre_mode::NONE, false, true, false, false);\n"
     << "      sync_notify(PIPE_FIX, PIPE_M, 1);\n"
     << "    }\n"
     << "    sync_wait(PIPE_MTE1, PIPE_MTE2, 0); sync_wait(PIPE_MTE1, PIPE_MTE2, 1); sync_wait(PIPE_MTE1, PIPE_MTE2, 2);\n"
     << "    sync_wait(PIPE_FIX, PIPE_M, 0); sync_wait(PIPE_FIX, PIPE_M, 1); sync_wait(PIPE_FIX, PIPE_M, 2);\n"
     << "    aic_wait_both(PIPE_FIX, 0); aic_wait_both(PIPE_FIX, 1);\n"
     << "  }\n"
     << "  if ASC_IS_AIV {\n"
     << "    const int32_t sid = asc_get_sub_block_id();\n"
     << "    __ubuf__ int32_t* ub_cmr = reinterpret_cast<__ubuf__ int32_t*>(kUbCmrOff);\n"
     << "    __ubuf__ int32_t* ub_col = reinterpret_cast<__ubuf__ int32_t*>(kUbColOff);\n"
     << "    __ubuf__ int32_t* ub_row = reinterpret_cast<__ubuf__ int32_t*>(kUbRowOff);\n"
     << "    __ubuf__ float* ub_lse = reinterpret_cast<__ubuf__ float*>(kUbLseOff);\n"
     << "    __ubuf__ float* ub_d = reinterpret_cast<__ubuf__ float*>(kUbDOff);\n"
     << "    __ubuf__ float* ub_lse_pair = reinterpret_cast<__ubuf__ float*>(kUbLsePairOff);\n"
     << "    __ubuf__ float* ub_d_pair = reinterpret_cast<__ubuf__ float*>(kUbDPairOff);\n"
     << "    for (int32_t rr = 0; rr < 4; ++rr) for (int32_t c = 0; c < 16; ++c) { ub_cmr[rr * 16 + c] = c - rr; ub_col[rr * 16 + c] = c; ub_row[rr * 16 + c] = rr; }\n"
     << "    asc_dcci_entire_ub(); sync_notify(PIPE_S, PIPE_V, 3); sync_wait(PIPE_S, PIPE_V, 3);\n"
     << "    intra_arrive(PIPE_V, 0); intra_arrive(PIPE_V, 1);\n"
     << "    sync_notify(PIPE_V, PIPE_MTE2, 2);\n"
     << "    sync_notify(PIPE_MTE3, PIPE_V, 0); sync_notify(PIPE_MTE3, PIPE_V, 1);\n"
     << "    for (int32_t tid = bid; tid < total_tiles; tid += grid) {\n"
     << "      const int32_t qh = tid / num_q_tiles, q_blk = ((tid - qh * num_q_tiles) + qh * 7) % num_q_tiles;\n"
     << "      const int32_t q_row0 = q_blk * BQ, act_q = (s_q - q_row0 < BQ) ? (s_q - q_row0) : BQ;\n"
     << "      const int32_t k_end = IS_CAUSAL ? ((q_blk + 1 < num_kv_tiles) ? (q_blk + 1) : num_kv_tiles) : num_kv_tiles;\n"
     << "      if (k_end <= 0 || act_q <= 0) continue;\n"
     << "      const int32_t my_q0 = q_row0 + sid * HALF_Q, my_aq = (s_q - my_q0 > 0) ? ((s_q - my_q0 < HALF_Q) ? (s_q - my_q0) : HALF_Q) : 0;\n"
     << "      if (my_aq > 0) {\n"
     << "        sync_wait(PIPE_V, PIPE_MTE2, 2);\n"
     << "        gm2ub_1d(ub_lse, buf_4 + static_cast<int64_t>(qh) * s_q + my_q0, static_cast<uint32_t>(my_aq));\n"
     << "        gm2ub_1d(ub_d, buf_5 + static_cast<int64_t>(qh) * s_q + my_q0, static_cast<uint32_t>(my_aq));\n"
     << "        sync_notify(PIPE_MTE2, PIPE_V, 2); sync_wait(PIPE_MTE2, PIPE_V, 2);\n"
     << "        asc_vf_call<prep_row_brc_vf>(ub_lse, ub_d, ub_lse_pair, ub_d_pair);\n"
     << "        sync_notify(PIPE_V, PIPE_MTE2, 2);\n"
     << "      }\n"
     << "      for (int32_t ki = 0; ki < k_end; ++ki) {\n"
     << "        const uint8_t sl = static_cast<uint8_t>(ki & 1);\n"
     << "        __ubuf__ float* ub_s = reinterpret_cast<__ubuf__ float*>(kUbSOff + sl * 32768u);\n"
     << "        __ubuf__ float* ub_dp = reinterpret_cast<__ubuf__ float*>(kUbDpOff + sl * 32768u);\n"
     << "        __ubuf__ InT* ub_ds = reinterpret_cast<__ubuf__ InT*>(kUbDsOff + sl * 16384u);\n"
     << "        intra_wait(PIPE_V, 2u + sl); sync_wait(PIPE_MTE3, PIPE_V, sl);\n"
     << "        asc_vf_call<bwd_dq_nz_vf<InT, IS_CAUSAL>>(ub_s, ub_dp, ub_lse_pair, ub_d_pair, ub_ds, ub_cmr, ub_col, ub_row, sc_val, my_q0, ki * BKV, s_q, s_kv);\n"
     << "        intra_arrive(PIPE_V, 0u + sl);\n"
     << "        sync_notify(PIPE_V, PIPE_MTE3, sl); sync_wait(PIPE_V, PIPE_MTE3, sl);\n"
     << "        intra_wait(PIPE_MTE3, 4u + sl);\n"
     << "        asc_copy_ub2l1(reinterpret_cast<__cbuf__ InT*>(kL1dSOff + sl * kPBytes) + sid * 1024, ub_ds, 8, 64, 0, 64);\n"
     << "        intra_arrive(PIPE_MTE3, 6u + sl); sync_notify(PIPE_MTE3, PIPE_V, sl);\n"
     << "      }\n"
     << "    }\n"
     << "    sync_wait(PIPE_V, PIPE_MTE2, 2);\n"
     << "    sync_wait(PIPE_MTE3, PIPE_V, 0); sync_wait(PIPE_MTE3, PIPE_V, 1);\n"
     << "    intra_wait(PIPE_MTE3, 4); intra_wait(PIPE_MTE3, 5);\n"
     << "  }\n"
     << "}\n";
  JsonObj meta;
  meta.str("entry_name", fnName).str("arch", "dav-3510").str("core_kind", "mix").str("skeleton", "StaggeredChainedRing")
      .boolean("enable_nz2nd", false).str("vector_mode", "simd").str("dtype", dtype).i64("bm", 128).i64("bn", 128).i64("bk", d)
      .i64("row_elems", d).i64("l1_bytes", l1B).i64("l0a_bytes", 16384).i64("l0b_bytes", 16384).i64("l0c_bytes", l0cB)
      .i64("used_ub_bytes", ubTot).i64("ub_ceiling_bytes", kUbSimdCeilingBytes).i64("dyn_ubuf_size", 0).i64("default_block_dim", kNumAicCores);
  return finishRes(os.str(), meta, "flash_attention", "asc950_fa2_bwd_dq", "fa2_bwd_dq", "128x128 Proof-7 NZ16 L0C-resident 2-stage FA2 backward dQ");
}

} // namespace

EmitterResult emitAscAttentionRingKernel(func::FuncOp fn) {
  auto lp = fn->getAttrOfType<DictionaryAttr>("ascend950.layout_plan");
  if (!lp) { EmitterResult e; e.error = "missing ascend950.layout_plan on attention entry kernel"; return e; }
  StringRef kind = gStr(lp, "ring_kind", "nd_fallback");
  if (kind == "hybrid_nz_continuous_fa2") return emitDepth2Ring(fn, lp, false);
  if (kind == "hybrid_nz_score_mod_3in1") return emitDepth2Ring(fn, lp, true);
  if (kind == "fa2_bwd_dkv")              return emitFa2BwdDkv(fn, lp);
  if (kind == "fa2_bwd_dq")               return emitFa2BwdDq(fn, lp);
  if (kind == "hybrid_nz_csr_superblock") return emitCsrRing(fn, lp);
  if (kind == "cube_gqa_decode_splitkv")  return emitDecodeSplitKv(fn, lp);
  if (kind == "cube_gqa_decode_direct")   return emitDecodeDirect(fn, lp);
  if (kind == "cube_paged_kv_decode")     return emitPagedKvDecode(fn, lp);
  if (kind == "simd_splitkv_combine")     return emitDecodeCombine(fn, lp);
  return emitNdFallback(fn, lp);
}

} // namespace tenon::ascend950
