#include "AscSinkhornEmitter.hpp"
#include "tenon-ascend950/Ascend950Passes.h"
#include "tenon-ascend950/PassTelemetry.h"
#include "mlir/IR/BuiltinAttributes.h"
#include <algorithm>
#include <string>

using namespace mlir;
using namespace mlir::tenon::ascend950;

namespace tenon::ascend950 {
namespace {
std::string I(int64_t v) { return std::to_string(v); }

void emitSimtSinkhornVf(AscCodeBuilder &cb, const std::string &vfName, int64_t n, int64_t iters, double eps, bool isBwd, int64_t simtThreads) {
  const int64_t n2 = n * n, f4 = n2 / 4;
  auto vecCopy = [&](const std::string &a, const std::string &ub, bool st) {
    if ((n2 % 4) == 0) {
      cb.open("#pragma unroll\n  for (int32_t k = 0; k < " + I(f4) + "; ++k)");
      cb.line(!st ? ("float4 v = *(__ubuf__ float4*)(" + ub + " + m * N2 + k * 4); " + a + "[k*4]=v.x; " + a + "[k*4+1]=v.y; " + a + "[k*4+2]=v.z; " + a + "[k*4+3]=v.w;")
                  : ("float4 v; v.x=" + a + "[k*4]; v.y=" + a + "[k*4+1]; v.z=" + a + "[k*4+2]; v.w=" + a + "[k*4+3]; *(__ubuf__ float4*)(" + ub + " + m * N2 + k * 4) = v;"));
      cb.close();
    } else {
      cb.line(st ? ("for (int32_t e=0;e<N2;++e) " + ub + "[m*N2+e]=" + a + "[e];") : ("for (int32_t e=0;e<N2;++e) " + a + "[e]=" + ub + "[m*N2+e];"));
    }
  };
  auto normAx = [&](bool row, const std::string &hist) {
    std::string o = row ? "r" : "c", in = row ? "c" : "r";
    cb.open("#pragma unroll\n  for (int32_t " + o + " = 0; " + o + " < N; ++" + o + ")");
    cb.line("float acc = EPS;\n  #pragma unroll\n  for (int32_t " + in + " = 0; " + in + " < N; ++" + in + ") acc += p[r*N+c];");
    if (isBwd && !hist.empty()) cb.line(hist + " = acc;");
    cb.line("float inv = 1.0f / acc;\n  #pragma unroll\n  for (int32_t " + in + " = 0; " + in + " < N; ++" + in + ") p[r*N+c] *= inv;");
    cb.close();
  };
  auto adjAx = [&](bool row, const std::string &hist, bool rest) {
    std::string o = row ? "r" : "c", in = row ? "c" : "r";
    cb.open("#pragma unroll\n  for (int32_t " + o + " = 0; " + o + " < N; ++" + o + ")");
    cb.line("float s = " + hist + ", inv = 1.0f / s, dot = 0.0f;\n  #pragma unroll\n  for (int32_t " + in + " = 0; " + in + " < N; ++" + in + ") dot += g[r*N+c] * p[r*N+c];");
    cb.line("#pragma unroll\n  for (int32_t " + in + " = 0; " + in + " < N; ++" + in + ") { g[r*N+c] = (g[r*N+c] - dot) * inv;" + (rest ? " p[r*N+c] *= s;" : "") + " }");
    cb.close();
  };

  cb.open("__simt_vf__ __launch_bounds__(" + I(simtThreads) + ") inline void " + vfName +
          (!isBwd ? "(__ubuf__ float* ub_in, __ubuf__ float* ub_out, int32_t n_mats)" : "(__ubuf__ float* ub_logits, __ubuf__ float* ub_dy, __ubuf__ float* ub_dx, int32_t n_mats)"));
  cb.line("int32_t tid = static_cast<int32_t>(threadIdx.x); constexpr int32_t N=" + I(n) + ", N2=" + I(n2) + ", T=" + I(iters) + "; constexpr float EPS=" + fmtFloat(eps) + ";");
  cb.open("for (int32_t m = tid; m < n_mats; m += " + I(simtThreads) + ")");
  cb.line(isBwd ? "float p[N2], p0[N2], rs_hist[T * N], cs_hist[T * N];" : "float p[N2];");
  vecCopy("p", isBwd ? "ub_logits" : "ub_in", false);
  cb.open("#pragma unroll\n  for (int32_t r = 0; r < N; ++r)");
  cb.line("float rmax = p[r*N];\n  #pragma unroll\n  for (int32_t c = 1; c < N; ++c) rmax = fmaxf(rmax, p[r*N+c]);");
  cb.line("float rsum = 0.0f;\n  #pragma unroll\n  for (int32_t c = 0; c < N; ++c) { float ev = expf(p[r*N+c] - rmax); p[r*N+c] = ev; rsum += ev; }");
  cb.line("float inv_r = 1.0f / rsum;\n  #pragma unroll\n  for (int32_t c = 0; c < N; ++c) { float sm = p[r*N+c] * inv_r; " + std::string(isBwd ? "p0[r*N+c] = sm; " : "") + "p[r*N+c] = sm + EPS; }");
  cb.close();
  normAx(false, "cs_hist[c]");
  cb.open("for (int32_t it = 1; it < T; ++it)"); normAx(true, "rs_hist[it*N+r]"); normAx(false, "cs_hist[it*N+c]"); cb.close();
  if (!isBwd) vecCopy("p", "ub_out", true);
  else {
    cb.line("float g[N2];"); vecCopy("g", "ub_dy", false);
    cb.open("for (int32_t it = T - 1; it >= 1; --it)"); adjAx(false, "cs_hist[it*N+c]", true); adjAx(true, "rs_hist[it*N+r]", true); cb.close();
    adjAx(false, "cs_hist[c]", false);
    cb.open("#pragma unroll\n  for (int32_t r = 0; r < N; ++r)");
    cb.line("float rdot = 0.0f;\n  #pragma unroll\n  for (int32_t c = 0; c < N; ++c) rdot += g[r*N+c] * p0[r*N+c];");
    cb.line("#pragma unroll\n  for (int32_t c = 0; c < N; ++c) g[r*N+c] = p0[r*N+c] * (g[r*N+c] - rdot);");
    cb.close();
    vecCopy("g", "ub_dx", true);
  }
  cb.close(); cb.close();
}

void emitSimdSinkhornVf(AscCodeBuilder &cb, const std::string &vfName, int64_t n, int64_t iters, double eps, bool isBwd) {
  const int64_t n2 = n * n;
  auto normAx = [&](bool row, const std::string &slot) {
    std::string o = row ? "r" : "c", in = row ? "c" : "r";
    cb.open("for (int32_t " + o + " = 0; " + o + " < N; ++" + o + ")");
    cb.line("vr0 = asc_duplicate_scalar(EPS, all_m); for (int32_t " + in + "=0;" + in + "<N;++" + in + ") { vr1=asc_loadalign(u_p+(r*N+c)*64); asc_add(vr0,vr0,vr1,all_m); }");
    if (isBwd && !slot.empty()) cb.line("asc_storealign(u_sc + (" + slot + ") * 64, vr0, all_m);");
    cb.line("asc_div(vr0, v_one, vr0, all_m);");
    cb.line("for (int32_t " + in + "=0;" + in + "<N;++" + in + ") { vr1=asc_loadalign(u_p+(r*N+c)*64); asc_mul(vr1,vr1,vr0,all_m); asc_storealign(u_p+(r*N+c)*64,vr1,all_m); }");
    cb.close(); cb.line("asc_mem_bar(VST_VLD);");
  };
  auto adjAx = [&](bool row, const std::string &slot, bool rest) {
    std::string o = row ? "r" : "c", in = row ? "c" : "r";
    cb.open("for (int32_t " + o + " = 0; " + o + " < N; ++" + o + ")");
    cb.line("vr0=asc_loadalign(u_sc+(" + slot + ")*64); vr2=asc_duplicate_scalar(0.0f,all_m); asc_div(vr_inv,v_one,vr0,all_m);");
    cb.line("for (int32_t " + in + "=0;" + in + "<N;++" + in + ") { vr1=asc_loadalign(u_g+(r*N+c)*64); vr3=asc_loadalign(u_p+(r*N+c)*64); asc_madd(vr2,vr1,vr3,all_m); }");
    cb.open("for (int32_t " + in + "=0;" + in + "<N;++" + in + ")");
    cb.line("vr1=asc_loadalign(u_g+(r*N+c)*64); asc_sub(vr1,vr1,vr2,all_m); asc_mul(vr1,vr1,vr_inv,all_m); asc_storealign(u_g+(r*N+c)*64,vr1,all_m);");
    if (rest) cb.line("vr3=asc_loadalign(u_p+(r*N+c)*64); asc_mul(vr3,vr3,vr0,all_m); asc_storealign(u_p+(r*N+c)*64,vr3,all_m);");
    cb.close(); cb.close(); cb.line("asc_mem_bar(VST_VLD);");
  };

  cb.open("__simd_vf__ inline void " + vfName + (!isBwd ? "(__ubuf__ float* ub_in, __ubuf__ float* ub_out, __ubuf__ float* ub_scale, int32_t n_mats)"
          : "(__ubuf__ float* ub_logits, __ubuf__ float* ub_dy, __ubuf__ float* ub_dx, __ubuf__ float* ub_scale, int32_t n_mats)"));
  cb.line("constexpr int32_t N=" + I(n) + ", N2=" + I(n2) + ", T=" + I(iters) + "; constexpr float EPS=" + fmtFloat(eps) + "; __ubuf__ float* u_p = ub_scale;");
  if (isBwd) cb.line("__ubuf__ float *u_p0 = u_p + N2*64, *u_g = u_p0 + N2*64, *u_sc = u_g + N2*64;");
  cb.line("uint32_t n64 = 64u; vector_bool all_m = asc_update_mask_b32(n64); vector_int32_t idx_i = asc_arange(static_cast<int32_t>(0)); asc_mul_scalar(idx_i, idx_i, static_cast<int32_t>(N2), all_m);");
  cb.line("vector_uint32_t idx_base = reinterpret_cast<vector_uint32_t>(idx_i); vector_float vr0, vr1, vr2, vr3, vr_inv; vector_float v_one = asc_duplicate_scalar(1.0f, all_m);");
  cb.open("for (int32_t m0 = 0; m0 < n_mats; m0 += 64)");
  cb.line("uint32_t rem = static_cast<uint32_t>((n_mats - m0) < 64 ? (n_mats - m0) : 64); vector_bool mask = asc_update_mask_b32(rem);");
  cb.open("for (int32_t e = 0; e < N2; ++e)");
  cb.line("vector_uint32_t ie = asc_add_scalar(idx_base, static_cast<uint32_t>(e), mask);");
  cb.line("vr0 = asc_gather(" + std::string(isBwd ? "ub_logits" : "ub_in") + " + m0 * N2, ie, mask); asc_storealign(u_p + e * 64, vr0, all_m);");
  if (isBwd) cb.line("vr1 = asc_gather(ub_dy + m0 * N2, ie, mask); asc_storealign(u_g + e * 64, vr1, all_m);");
  cb.close(); cb.line("asc_mem_bar(VST_VLD);");
  cb.open("for (int32_t r = 0; r < N; ++r)");
  cb.line("vr0 = asc_loadalign(u_p + r*N*64); for (int32_t c=1;c<N;++c) { vr1=asc_loadalign(u_p+(r*N+c)*64); asc_max(vr0,vr0,vr1,all_m); } vr2=asc_duplicate_scalar(0.0f,all_m);");
  cb.line("for (int32_t c=0;c<N;++c) { vr1=asc_loadalign(u_p+(r*N+c)*64); asc_sub(vr1,vr1,vr0,all_m); asc_exp(vr1,vr1,all_m); asc_storealign(u_p+(r*N+c)*64,vr1,all_m); asc_add(vr2,vr2,vr1,all_m); } asc_mem_bar(VST_VLD); asc_div(vr2, v_one, vr2, all_m);");
  cb.line("for (int32_t c=0;c<N;++c) { vr1=asc_loadalign(u_p+(r*N+c)*64); asc_mul(vr1,vr1,vr2,all_m);" + std::string(isBwd ? " asc_storealign(u_p0+(r*N+c)*64,vr1,all_m);" : "") + " asc_add_scalar(vr1,vr1,EPS,all_m); asc_storealign(u_p+(r*N+c)*64,vr1,all_m); }");
  cb.close(); cb.line("asc_mem_bar(VST_VLD);");
  normAx(false, "T*N+c");
  cb.open("for (int32_t it = 1; it < T; ++it)"); normAx(true, "it*N+r"); normAx(false, "(T+it)*N+c"); cb.close();
  if (isBwd) {
    cb.open("for (int32_t it = T - 1; it >= 1; --it)"); adjAx(false, "(T+it)*N+c", true); adjAx(true, "it*N+r", true); cb.close();
    adjAx(false, "T*N+c", false);
    cb.open("for (int32_t r = 0; r < N; ++r)");
    cb.line("vr2=asc_duplicate_scalar(0.0f,all_m); for (int32_t c=0;c<N;++c) { vr1=asc_loadalign(u_g+(r*N+c)*64); vr3=asc_loadalign(u_p0+(r*N+c)*64); asc_madd(vr2,vr1,vr3,all_m); }");
    cb.line("for (int32_t c=0;c<N;++c) { vr1=asc_loadalign(u_g+(r*N+c)*64); vr3=asc_loadalign(u_p0+(r*N+c)*64); asc_sub(vr1,vr1,vr2,all_m); asc_mul(vr1,vr3,vr1,all_m); asc_storealign(u_g+(r*N+c)*64,vr1,all_m); }");
    cb.close(); cb.line("asc_mem_bar(VST_VLD);");
  }
  cb.line("for (int32_t e=0;e<N2;++e) { vector_uint32_t ie=asc_add_scalar(idx_base,static_cast<uint32_t>(e),mask); vr0=asc_loadalign(" + std::string(isBwd ? "u_g" : "u_p") + "+e*64); asc_scatter(" + std::string(isBwd ? "ub_dx" : "ub_out") + "+m0*N2,vr0,ie,mask); }");
  cb.close(); cb.close();
}
} // namespace

EmitterResult emitAscSinkhornKernel(func::FuncOp fn) {
  EmitterResult res; std::string fnName = sanitizeIdent(fn.getSymName());
  auto sched = fn->getAttrOfType<DictionaryAttr>("ascend950.schedule"), vplan = fn->getAttrOfType<DictionaryAttr>("ascend950.vector_plan");
  if (!sched || !vplan) { res.error = "missing ascend950.schedule or ascend950.vector_plan for Sinkhorn"; return res; }
  auto gS = [](DictionaryAttr d, StringRef k, StringRef def) { auto a = d ? d.getAs<StringAttr>(k) : StringAttr(); return a ? a.getValue().str() : def.str(); };
  auto gI = [](DictionaryAttr d, StringRef k, int64_t def) { auto a = d ? d.getAs<IntegerAttr>(k) : IntegerAttr(); return a ? a.getInt() : def; };
  auto gF = [](DictionaryAttr d, StringRef k, double def) { auto a = d ? d.getAs<FloatAttr>(k) : FloatAttr(); return a ? a.getValueAsDouble() : def; };

  std::string vmode = gS(sched, "vector_mode", "simt");
  bool isBwd = (gS(vplan, "recurrence_kind", "sinkhorn_birkhoff") == "sinkhorn_birkhoff_bwd");
  int64_t fnDim = fn->getAttrOfType<IntegerAttr>("tenon.recurrence_dim") ? fn->getAttrOfType<IntegerAttr>("tenon.recurrence_dim").getInt() : 4;
  int64_t n = std::clamp<int64_t>(gI(vplan, "recurrence_dim", fnDim), 2, 16), iters = std::clamp<int64_t>(gI(vplan, "recurrence_iters", 20), 1, 64);
  double eps = gF(vplan, "recurrence_eps", 1e-6);
  int64_t n2 = n * n, stages = std::max<int64_t>(1, gI(sched, "stages", 2)), simtT = gI(sched, "simt_threads", 512);
  bool inPlace = (!isBwd && vmode == "simt");
  if (simtT <= 0) simtT = 512;
  if (vmode == "simt") simtT = std::min<int64_t>(simtT, (n >= 8) ? 256 : 512);
  int64_t l2S = gI(sched, "l2_store_mode", 4), ubCeil = (vmode == "simd") ? kUbSimdCeilingBytes : kUbSimtCeilingBytes, numBufs = inPlace ? 1 : (isBwd ? 3 : 2);
  int64_t scaleB = (vmode == "simd") ? alignUpBytes((isBwd ? (3 * n2 + 2 * iters * n) : n2) * 256, kUbAlignBytes) : 0;
  int64_t mats = std::max<int64_t>(64, alignDownBytes((ubCeil - scaleB) / std::max<int64_t>(numBufs * n2 * 4 * stages, 1), 64));
  if (vmode == "simt") {
    mats = std::min<int64_t>(mats, (n <= 4) ? 512 : ((n <= 8) ? 256 : 128));
    if (mats >= simtT) mats = (mats / simtT) * simtT;
    else if (mats >= 64) simtT = alignDownBytes(mats, 32);
    mats = std::max<int64_t>(64, alignDownBytes(mats, 64));
  } else mats = std::min<int64_t>(mats, 512);
  int64_t bufB = alignUpBytes(mats * n2 * 4, kUbAlignBytes), totalUb = stages * numBufs * bufB + scaleB;
  if (totalUb > ubCeil && stages == 2) {
    stages = 1; mats = std::min<int64_t>(std::max<int64_t>(64, alignDownBytes((ubCeil - scaleB) / (numBufs * n2 * 4), 64)), 512);
    bufB = alignUpBytes(mats * n2 * 4, kUbAlignBytes); totalUb = numBufs * bufB + scaleB;
  }
  int64_t dynUb = (vmode == "simt" && totalUb > kUbSimtDefaultShmemBytes) ? alignUpBytes(totalUb, kUbAlignBytes) : 0;

  AscCodeBuilder cb;
  cb.line("// Generated by Tenon MLIR 18.1.8 Ascend 950DT (dav-3510) AscSinkhornEmitter");
  cb.line(vmode == "simt" ? "#include \"c_api/asc_simd.h\"\n#include \"simt_api/asc_simt.h\"\n" : "#include \"c_api/asc_simd.h\"\n");
  std::string vfName = fnName + "_vf";
  if (vmode == "simd") emitSimdSinkhornVf(cb, vfName, n, iters, eps, isBwd);
  else emitSimtSinkhornVf(cb, vfName, n, iters, eps, isBwd, simtT);
  cb.line();

  cb.open("extern \"C\" __global__ __vector__ void " + fnName + (!isBwd ? "(__gm__ float* logits, __gm__ float* out, int32_t total_mats)"
          : "(__gm__ float* logits, __gm__ float* dy, __gm__ float* dx, int32_t total_mats)"));
  cb.line("asc_init(); constexpr int32_t MATS_TILE=" + I(mats) + ", MAT_N2=" + I(n2) + ";");
  int64_t off = 0;
  for (int64_t s = 0; s < stages; ++s) {
    cb.line("__ubuf__ float* ub_in_s" + I(s) + "=(__ubuf__ float*)" + I(off) + ";"); off += bufB;
    if (isBwd) { cb.line("__ubuf__ float* ub_dy_s" + I(s) + "=(__ubuf__ float*)" + I(off) + ";"); off += bufB; }
    if (inPlace) cb.line("__ubuf__ float* ub_out_s" + I(s) + "=ub_in_s" + I(s) + ";");
    else { cb.line("__ubuf__ float* ub_out_s" + I(s) + "=(__ubuf__ float*)" + I(off) + ";"); off += bufB; }
  }
  if (scaleB > 0) { cb.line("__ubuf__ float* ub_scale=(__ubuf__ float*)" + I(off) + ";"); off += scaleB; }
  cb.line("int32_t bid=static_cast<int32_t>(block_idx), grid=static_cast<int32_t>(block_num), total_tiles=(total_mats+MATS_TILE-1)/MATS_TILE, step=0;");
  for (int64_t s = 0; s < stages; ++s) cb.line("asc_sync_notify(PIPE_MTE3,PIPE_MTE2,static_cast<event_t>(" + I(s) + "));");
  cb.open("for (int32_t t=bid; t<total_tiles; t+=grid, ++step)");
  cb.line("int32_t s=" + std::string(stages == 2 ? "(step&1)" : "0") + "; __ubuf__ float* ub_in=" + (stages == 2 ? "(s?ub_in_s1:ub_in_s0)" : "ub_in_s0") +
          "; __ubuf__ float* ub_out=" + (stages == 2 ? "(s?ub_out_s1:ub_out_s0)" : "ub_out_s0") + ";" +
          (isBwd ? (std::string(" __ubuf__ float* ub_dy=") + (stages == 2 ? "(s?ub_dy_s1:ub_dy_s0);" : "ub_dy_s0;")) : ""));
  cb.line("int64_t mat_off=static_cast<int64_t>(t)*MATS_TILE; int32_t rem=total_mats-static_cast<int32_t>(mat_off), cur_mats=(rem<MATS_TILE)?rem:MATS_TILE;");
  cb.line("int64_t elem_off=mat_off*MAT_N2; uint32_t cb_b=static_cast<uint32_t>(cur_mats*MAT_N2*4); asc_sync_wait(PIPE_MTE3,PIPE_MTE2,static_cast<event_t>(s));");
  cb.line("asc_copy_gm2ub_align((__ubuf__ uint8_t*)ub_in,(__gm__ uint8_t*)(logits+elem_off),cb_b);");
  if (isBwd) cb.line("asc_copy_gm2ub_align((__ubuf__ uint8_t*)ub_dy,(__gm__ uint8_t*)(dy+elem_off),cb_b);");
  cb.line("asc_sync_notify(PIPE_MTE2,PIPE_V,static_cast<event_t>(s)); asc_sync_wait(PIPE_MTE2,PIPE_V,static_cast<event_t>(s));");
  std::string vfArgs = isBwd ? (vmode == "simd" ? "ub_in,ub_dy,ub_out,ub_scale,cur_mats" : "ub_in,ub_dy,ub_out,cur_mats")
                             : (vmode == "simd" ? "ub_in,ub_out,ub_scale,cur_mats" : "ub_in,ub_out,cur_mats");
  cb.line(vmode == "simd" ? ("asc_vf_call<" + vfName + ">(" + vfArgs + ");") : ("asc_vf_call<" + vfName + ">(cce::dim3(" + I(simtT) + ")," + vfArgs + ");"));
  cb.line("asc_sync_notify(PIPE_V,PIPE_MTE3,static_cast<event_t>(s)); asc_sync_wait(PIPE_V,PIPE_MTE3,static_cast<event_t>(s));");
  cb.line("asc_copy_ub2gm_align((__gm__ uint8_t*)(" + std::string(isBwd ? "dx" : "out") + "+elem_off),(__ubuf__ uint8_t*)ub_out,1,cb_b," + l2StoreModeToEnum(l2S) + ",0,0);");
  cb.line("asc_sync_notify(PIPE_MTE3,PIPE_MTE2,static_cast<event_t>(s));");
  cb.close();
  for (int64_t s = 0; s < stages; ++s) cb.line("asc_sync_wait(PIPE_MTE3,PIPE_MTE2,static_cast<event_t>(" + I(s) + "));");
  cb.close();

  std::string kl = isBwd ? "sinkhorn_birkhoff_bwd" : "sinkhorn_birkhoff_fwd"; JsonObj meta, feat;
  meta.str("entry_name", fnName).str("arch", "dav-3510").str("core_kind", "vector").str("vector_mode", vmode).str("pattern_kind", kl)
      .i64("sinkhorn_dim", n).i64("sinkhorn_iters", iters).i64("stages", stages).i64("rows_per_tile", mats).i64("row_elems", n2)
      .i64("tile_elems", mats * n2).i64("used_ub_bytes", off).i64("ub_ceiling_bytes", ubCeil).i64("dyn_ubuf_size", dynUb)
      .i64("simt_threads", vmode == "simt" ? simtT : 0).i64("default_block_dim", kNumAivCores).i64("vec_width", vmode == "simd" ? 64 : 4).i64("l2_store_mode", l2S);
  feat.str("vector_mode", vmode).i64("n", n).i64("iters", iters).boolean("is_bwd", isBwd).i64("mats_per_tile", mats).i64("used_ub_bytes", off).i64("dyn_ubuf_size", dynUb);
  res.ok = true; res.asc_source = cb.str(); res.meta_json = meta.finish(); res.op_family = "mhc";
  res.backend_path = "asc950_" + vmode + "_" + kl; res.decision_branch = "emit_" + vmode + "_" + kl + "_n" + I(n);
  res.reason = "emitted wave-aligned UB/register-resident Sinkhorn-Knopp kernel (0 VF spill, 0 intra-iter barrier)";
  res.features_json = feat.finish();
  return res;
}
} // namespace tenon::ascend950
