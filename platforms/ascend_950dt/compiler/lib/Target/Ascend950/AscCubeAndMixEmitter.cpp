#include "AscCubeAndMixEmitter.hpp"
#include "AscConvEmitter.hpp"
#include "tenon-ascend950/Ascend950Passes.h"
#include "tenon-ascend950/PassTelemetry.h"
#include "tenon-mlir/Dialects/TenonHL/TenonHLOps.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "llvm/ADT/SmallVector.h"
#include <algorithm>
#include <functional>
#include <sstream>
#include <string>

using namespace mlir;
using namespace mlir::tenon::hl;
using namespace mlir::tenon::ascend950;

namespace tenon::ascend950 {
namespace {
std::string I(int64_t v) { return std::to_string(v); }
int64_t getI64(DictionaryAttr d, StringRef k, int64_t def = 0) { return (d && d.getAs<IntegerAttr>(k)) ? d.getAs<IntegerAttr>(k).getInt() : def; }
bool getBool(DictionaryAttr d, StringRef k, bool def = false) { return (d && d.getAs<BoolAttr>(k)) ? d.getAs<BoolAttr>(k).getValue() : def; }
StringRef getStr(DictionaryAttr d, StringRef k, StringRef def = "") { return (d && d.getAs<StringAttr>(k)) ? d.getAs<StringAttr>(k).getValue() : def; }

struct KernelParam { Value val; std::string name, cType; bool isMemref = false; };

llvm::SmallVector<KernelParam> collectParams(func::FuncOp fn) {
  llvm::SmallVector<KernelParam> out; int m = 0, s = 0;
  for (BlockArgument arg : fn.getArguments()) {
    Type ty = arg.getType();
    if (isa<MemRefType, RankedTensorType>(ty)) out.push_back({arg, "buf_" + I(m++), mlirElemToAscType(ty), true});
    else out.push_back({arg, "arg_" + I(s++), ty.isF32() ? "float" : (ty.isInteger(64) ? "int64_t" : "int32_t"), false});
  }
  return out;
}

int findOutputParamIdx(func::FuncOp fn, const llvm::SmallVectorImpl<KernelParam> &params) {
  int found = -1;
  fn.walk([&](Operation *op) {
    Value base = isa<StoreOp>(op) ? cast<StoreOp>(op).getBase() : (isa<AtomicAddOp>(op) ? cast<AtomicAddOp>(op).getBase() : Value());
    if (!base) return;
    for (size_t i = 0; i < params.size(); ++i) if (params[i].val == base) found = static_cast<int>(i);
  });
  return found;
}

std::string buildEntrySig(const std::string &qual, const std::string &fnName, const llvm::SmallVectorImpl<KernelParam> &params,
                          bool standalone, const std::string &inTy, const std::string &accTy) {
  std::ostringstream os; os << "extern \"C\" __global__ " << qual << " void " << fnName << "(";
  if (standalone) return os.str() + "__gm__ " + inTy + "* A, __gm__ " + inTy + "* B, __gm__ " + accTy + "* C, int32_t M, int32_t N, int32_t K)";
  for (size_t i = 0; i < params.size(); ++i) {
    if (i > 0) os << ", ";
    os << (params[i].isMemref ? ("__gm__ " + params[i].cType + "* ") : (params[i].cType + " ")) << params[i].name;
  }
  return os.str() + ")";
}

void emitPipeSync(AscCodeBuilder &cb, const char *p0, const char *p1, const std::string &ev) {
  cb.line(std::string("asc_sync_notify(") + p0 + "," + p1 + ",static_cast<event_t>(" + ev + ")); asc_sync_wait(" + p0 + "," + p1 + ",static_cast<event_t>(" + ev + "));");
}

std::string quantModeForOut(const std::string &outTy) {
  return (outTy == "bfloat16_t") ? "QuantMode_t::F322BF16" : (outTy == "half" ? "QuantMode_t::F322F16" : "QuantMode_t::NoQuant");
}

EmitterResult finishCube(AscCodeBuilder &cb, const std::string &fnName, const std::string &coreKind, const std::string &skel,
                         const std::string &vmode, const std::string &dtype, int64_t bm, int64_t bn, int64_t bk,
                         int64_t l1B, int64_t l0aB, int64_t l0bB, int64_t l0cB, int64_t ubB, int64_t ubCeil, int64_t dynUb,
                         const std::string &fam, const std::string &path, const std::string &br, const std::string &rsn,
                         const std::string &feat, int64_t l1St = 0, int64_t l0cSt = 0) {
  JsonObj meta;
  meta.str("entry_name", fnName).str("arch", "dav-3510").str("core_kind", coreKind).str("skeleton", skel).str("dtype", dtype)
      .i64("bm", bm).i64("bn", bn).i64("bk", bk).i64("l1_bytes", l1B).i64("l0a_bytes", l0aB).i64("l0b_bytes", l0bB)
      .i64("l0c_bytes", l0cB).i64("used_ub_bytes", ubB).i64("dyn_ubuf_size", dynUb).i64("default_block_dim", kNumAicCores);
  if (coreKind == "mix") meta.boolean("enable_nz2nd", true).str("vector_mode", vmode).i64("ub_ceiling_bytes", ubCeil);
  if (l1St > 0) meta.i64("stages", l1St);
  if (l0cSt > 0) meta.i64("l0c_stages", l0cSt);
  EmitterResult r; r.ok = true; r.asc_source = cb.str(); r.meta_json = meta.finish(); r.op_family = fam;
  r.backend_path = path; r.decision_branch = br; r.reason = rsn; r.features_json = feat;
  return r;
}

void emitDav3510CubeHelpers(AscCodeBuilder &cb, bool needMix, bool needBf16Simd, bool needF16Simd, bool needAtomic = false) {
  cb.line("#include \"c_api/asc_simd.h\"\n#include \"simt_api/asc_bf16.h\"\n#include \"simt_api/asc_fp16.h\"");
  if (needAtomic) cb.line("#include \"c_api/atomic/datamove_atomic.h\"");
  cb.line(R"ASC(
template <typename T> __aicore__ inline void phylon_gm2l1_nd2nz(__cbuf__ T* dst, __gm__ T* src, uint16_t rows, uint32_t cols, uint64_t stride, asc_load_l2_cache_mode l2 = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, uint16_t nz_s = 0) {
  uint16_t nz = nz_s ? nz_s : static_cast<uint16_t>(((rows + 15u) / 16u) * 16u);
  asc_set_gm2l1_nz_para(1, 1, nz, 0); asc_copy_gm2l1_nd2nz(dst, src, stride * sizeof(T), l2, rows, cols, 0, false);
}
template <typename T> __aicore__ inline void phylon_gm2l1_dn2nz(__cbuf__ T* dst, __gm__ T* src, uint32_t rows_d, uint16_t cols_n, uint64_t stride, asc_load_l2_cache_mode l2 = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, uint16_t nz_s = 0) {
  uint16_t nz = nz_s ? nz_s : static_cast<uint16_t>(((cols_n + 15u) / 16u) * 16u);
  asc_set_gm2l1_nz_para(1, 1, nz, 0); asc_copy_gm2l1_dn2nz(dst, src, stride * sizeof(T), l2, cols_n, rows_d, 0, false);
}
template <int M, int K, int N, int K_SUB, typename InT, typename AccT = float>
__aicore__ inline void phylon_gemm_l1(__cc__ AccT* dst_l0c, __cbuf__ InT* l1_a, __cbuf__ InT* l1_b, bool clear_acc, uint8_t lock_base, asc_unit_flag_mode uf, uint32_t act_k = K, uint16_t m_cube = M, uint16_t n_cube = N) {
  constexpr int kC0 = static_cast<int>(32u / sizeof(InT)), kKS = K_SUB / kC0, kHalf = static_cast<int>(32768u / sizeof(InT));
  uint8_t kMA = static_cast<uint8_t>(m_cube >> 4), kMB = static_cast<uint8_t>(n_cube >> 4);
  int mm_tot = static_cast<int>(((act_k + kC0 - 1u) / kC0) * kC0), kSub = (mm_tot + K_SUB - 1) / K_SUB;
  __ca__ InT* l0a0 = reinterpret_cast<__ca__ InT*>(0); __cb__ InT* l0b0 = reinterpret_cast<__cb__ InT*>(0);
  for (int sk = 0; sk < kSub; ++sk) {
    int slot = sk & 1, cur_k = (mm_tot - sk * K_SUB < K_SUB) ? (mm_tot - sk * K_SUB) : K_SUB; uint8_t mid = static_cast<uint8_t>(lock_base + slot), cks = static_cast<uint8_t>(cur_k / kC0);
    __ca__ InT* l0a = l0a0 + slot * kHalf; __cb__ InT* l0b = l0b0 + slot * kHalf; asc_lock(PIPE_MTE1, mid, ASC_LOCK_BLOCK);
    asc_copy_l12l0a(l0a, l1_a, 0, static_cast<uint16_t>(sk * kKS), kMA, cks, static_cast<int16_t>(kMA), static_cast<uint16_t>(kMA));
    asc_copy_l12l0b(l0b, l1_b, 0, static_cast<uint16_t>(sk * kKS), kMB, cks, static_cast<int16_t>(kMB), static_cast<uint16_t>(kMB));
    asc_unlock(PIPE_MTE1, mid, ASC_LOCK_BLOCK); asc_lock(PIPE_M, mid, ASC_LOCK_BLOCK);
    asc_unit_flag_mode su = (uf == asc_unit_flag_mode::ENABLE_UPDATE && sk + 1 < kSub) ? asc_unit_flag_mode::ENABLE_KEEP : uf;
    asc_mmad(dst_l0c, l0a, l0b, m_cube, static_cast<uint16_t>(cur_k), n_cube, su, true, false, clear_acc && (sk == 0));
    asc_unlock(PIPE_M, mid, ASC_LOCK_BLOCK);
  }
}
__aicore__ inline void phylon_swizzle_2d(int32_t lin, int32_t tm_cnt, int32_t tn_cnt, int32_t gm, int32_t& om, int32_t& on) {
  int32_t tpg = gm * tn_cnt, gid = lin / tpg, fm = gid * gm, agm = (fm + gm <= tm_cnt) ? gm : (tm_cnt - fm), ig = lin - gid * tpg;
  om = fm + (ig % agm); on = ig / agm;
})ASC");
  if (needMix) {
    cb.line(R"ASC(__aicore__ inline void phylon_l0c2ub_f32(__ubuf__ float* dst_ub, __cc__ float* src_l0c, uint16_t m, uint16_t n, uint32_t dst_stride, uint16_t src_rows, asc_dual_dst_mode dm, asc_unit_flag_mode uf, bool nz2nd, bool nz2dn = false, bool clip_relu = false) {
  asc_set_l0c_copy_nz_para(1, 0, 0); asc_copy_l0c2ub(dst_ub, src_l0c, n, m, dst_stride, src_rows, 0, dm, uf, static_cast<asc_quant_mode>(0), asc_relu_pre_mode::NONE, false, nz2nd, nz2dn, clip_relu);
}
__aicore__ inline void phylon_intra_arrive(pipe_t p, uint64_t id) { asc_sync_intra_arrive(p, id); }
__aicore__ inline void phylon_intra_wait(pipe_t p, uint64_t id) { asc_sync_intra_wait(p, id); }
__aicore__ inline void phylon_aic_signal_both(pipe_t p, uint64_t id) { phylon_intra_arrive(p, id); phylon_intra_arrive(p, id + 16ull); }
__aicore__ inline void phylon_aic_wait_both(pipe_t p, uint64_t id) { phylon_intra_wait(p, id); phylon_intra_wait(p, id + 16ull); })ASC");
    if (needBf16Simd) emitBf16SimdHelpers(cb);
    if (needF16Simd) emitF16SimdHelpers(cb);
  }
  cb.line();
}

// Skeleton 1: PureCube (__global__ __cube__, M3.1 High-SOL L1x8, continuous L0, unit_flag, Fixpipe ReLU, atomic Split-K)
EmitterResult emitPureCube(func::FuncOp fn, DictionaryAttr rplan, DictionaryAttr sram, DictionaryAttr cplan, DictionaryAttr l2sched) {
  std::string fnName = sanitizeIdent(fn.getSymName()); auto params = collectParams(fn); bool standalone = !fn.getResultTypes().empty();
  int64_t bm = getI64(sram, "bm", 128), bn = getI64(sram, "bn", 256), bk = getI64(sram, "bk", 64), kSub = getI64(sram, "k_sub", std::min<int64_t>(bk, 64));
  int64_t l1St = getI64(sram, "l1_stages", 8), l0cSt = getI64(sram, "l0c_stages", 2), l2Sw = getI64(sram, "l2_swizzle_m", (bm >= 256) ? 4 : 8), splitK = getI64(rplan, "split_k", 1);
  bool fixRelu = getBool(rplan, "fixpipe_relu") || getBool(l2sched, "fixpipe_relu"), allowHf32 = getBool(rplan, "allow_hf32"), contL0 = getBool(l2sched, "continuous_l0", (kSub == bk && l1St >= 2)), contig = getBool(l2sched, "contig_core_chunk", false);
  std::string l2A = l2LoadModeToEnum(getI64(l2sched, "l2_load_a", 0)), l2B = l2LoadModeToEnum(getI64(l2sched, "l2_load_b", 1));
  std::string dtype = getStr(rplan, "dtype", "bf16_f32").str(), inTy = getStr(cplan, "c_type", "bfloat16_t").str(), accTy = getStr(cplan, "acc_type", "float").str();
  int64_t inB = (dtype == "f32_f32") ? 4 : ((dtype == "i8_i32" || dtype == "fp8_e4m3_f32" || dtype == "fp8_e5m2_f32") ? 1 : 2);
  int outIdx = standalone ? -1 : findOutputParamIdx(fn, params);
  std::string pA = standalone ? "A" : "buf_0", pB = standalone ? "B" : "buf_1", pC = standalone ? "C" : (outIdx >= 0 ? params[outIdx].name : "buf_2");
  std::string outTy = standalone ? accTy : (outIdx >= 0 ? params[outIdx].cType : (params.size() >= 3 ? params[2].cType : inTy));

  llvm::SmallVector<std::string> sc; for (const auto &kp : params) if (!kp.isMemref) sc.push_back(kp.name);
  auto cexpr = fn->getAttrOfType<DictionaryAttr>("tenon.constexprs");
  bool isBatched = !standalone && getBool(cexpr, "BATCHED", false) && sc.size() >= 13;
  std::string sB = isBatched ? sc[0] : "1";
  std::string sM = standalone ? "M" : (isBatched ? sc[1] : (sc.size() > 0 ? sc[0] : "arg_0"));
  std::string sN = standalone ? "N" : (isBatched ? sc[2] : (sc.size() > 1 ? sc[1] : "arg_1"));
  std::string sK = standalone ? "K" : (isBatched ? sc[3] : (sc.size() > 2 ? sc[2] : "arg_2"));
  std::string sAb = isBatched ? ("static_cast<int64_t>(" + sc[4] + ")") : "0LL";
  std::string sAm = "static_cast<int64_t>(" + (isBatched ? sc[5] : ((!standalone && sc.size() >= 4) ? sc[3] : sK)) + ")";
  std::string sAk = "static_cast<int64_t>(" + (isBatched ? sc[6] : ((!standalone && sc.size() >= 5) ? sc[4] : "1")) + ")";
  std::string sBb = isBatched ? ("static_cast<int64_t>(" + sc[7] + ")") : "0LL";
  std::string sBk = "static_cast<int64_t>(" + (isBatched ? sc[8] : ((!standalone && sc.size() >= 6) ? sc[5] : sN)) + ")";
  std::string sBn = "static_cast<int64_t>(" + (isBatched ? sc[9] : ((!standalone && sc.size() >= 7) ? sc[6] : "1")) + ")";
  std::string sCb = isBatched ? ("static_cast<int64_t>(" + sc[10] + ")") : "0LL";
  std::string sCm = "static_cast<int64_t>(" + (isBatched ? sc[11] : ((!standalone && sc.size() >= 8) ? sc[7] : sN)) + ")";
  if (isBatched) splitK = 1;
  int64_t l1A = alignUpBytes(bm * bk * inB, 512), l1StB = l1A + alignUpBytes(bk * bn * inB, 512), l0c1 = alignUpBytes(bm * bn * 4, 1024);
  if (l0cSt * l0c1 > kL0CCeilingBytes) l0cSt = 1;
  bool splitN = (bm == 256 && bn == 256 && inB == 2 && splitK == 1 && !isBatched && bk == 128 && kSub == 64 && !contL0);
  bool bNdTr = (inB == 2);
  bool useAtomic = (splitK > 1 && outTy == "float");

  AscCodeBuilder cb;
  cb.line("// Generated by Tenon MLIR 18.1.8 Ascend 950DT (dav-3510) AscCubeAndMixEmitter [PureCube M3.1]");
  emitDav3510CubeHelpers(cb, false, false, false, useAtomic);
  cb.open(buildEntrySig("__cube__", fnName, params, standalone, inTy, accTy));
  cb.line("asc_init();" + std::string((inB == 4 && allowHf32) ? " asc_set_hf32_round_mode(asc_hf32_round_mode::NEAREST_EVEN); asc_enable_hf32();" : "") + " constexpr int32_t BM=" + I(bm) + ", BN=" + I(bn) + ", BK=" + I(bk) + ", K_SUB=" + I(kSub) + ", L1_STAGES=" + I(l1St) + ", GM_SWIZ=" + I(l2Sw) + ", SPLIT_K=" + I(splitK) + ";");
  cb.line("constexpr int32_t L1_A_ELEMS=" + I(l1A / inB) + ", L1_STAGE_ELEMS=" + I(l1StB / inB) + ", L0C_STAGE_ELEMS=" + I(l0c1 / 4) + ", L0_HALF_ELEMS=" + I(kL0HalfStrideBytes / inB) + ", M_STEP_A=" + I(bm / 16) + ", M_STEP_B=" + I(bn / 16) + ", K_STEP=" + I(bk / (32 / inB)) + ";");
  cb.line("__cbuf__ " + inTy + "* l1_base=(__cbuf__ " + inTy + "*)0; __ca__ " + inTy + "* l0a_base=(__ca__ " + inTy + "*)0; __cb__ " + inTy + "* l0b_base=(__cb__ " + inTy + "*)0; __cc__ " + accTy + "* l0c_base=(__cc__ " + accTy + "*)0;");
  cb.line("int32_t bid=static_cast<int32_t>(block_idx), grid=static_cast<int32_t>(block_num), tm_cnt=(" + sM + "+BM-1)/BM, tn_cnt=(" + sN + "+BN-1)/BN, mn_tiles=tm_cnt*tn_cnt;");
  if (isBatched) {
    cb.line("int32_t eff_sk=1, total_tiles=(" + sK + ">0)?(" + sB + "*mn_tiles):0, l1_step=0, l0_step=0, tile_step=0;");
  } else {
    cb.line("int32_t eff_sk=(SPLIT_K>1&&mn_tiles<64)?SPLIT_K:1, total_tiles=(" + sK + ">0)?(mn_tiles*eff_sk):0, l1_step=0, l0_step=0, tile_step=0;");
  }
  if (useAtomic) cb.line("if (eff_sk > 1) { asc_set_atomic_add_float(); }");
  cb.line("#pragma unroll\n  for (uint8_t s=0;s<L1_STAGES;++s) asc_sync_notify(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(s));");
  if (splitN) {
    cb.line("asc_sync_notify(PIPE_FIX,PIPE_M,static_cast<event_t>(0)); asc_sync_notify(PIPE_FIX,PIPE_M,static_cast<event_t>(1));");
  } else if (l0cSt == 2) {
    cb.line("for (uint8_t cs=0;cs<2;++cs) asc_sync_notify(PIPE_FIX,PIPE_M,static_cast<event_t>(cs));");
  }
  if (contig && splitK == 1 && !isBatched) {
    cb.line("int32_t t_base=total_tiles/grid, t_rem=total_tiles%grid, t_start=bid*t_base+(bid<t_rem?bid:t_rem), t_end=t_start+t_base+(bid<t_rem?1:0);");
    cb.open("for (int32_t tile=t_start; tile<t_end; ++tile, ++tile_step)");
  } else cb.open("for (int32_t tile=bid; tile<total_tiles; tile+=grid, ++tile_step)");
  if (isBatched) {
    cb.line("int32_t sk_id=0, b_id=tile/mn_tiles, mn_lin=tile-b_id*mn_tiles, tm=0, tn=0; phylon_swizzle_2d(mn_lin,tm_cnt,tn_cnt,GM_SWIZ,tm,tn);");
    cb.line("int64_t a_boff=static_cast<int64_t>(b_id)*" + sAb + ";");
    cb.line("int64_t b_boff=static_cast<int64_t>(b_id)*" + sBb + ";");
    cb.line("int64_t c_boff=static_cast<int64_t>(b_id)*" + sCb + ";");
    cb.line("__gm__ " + inTy + "* pA_cur=" + pA + "+a_boff;");
    cb.line("__gm__ " + inTy + "* pB_cur=" + pB + "+b_boff;");
    cb.line("__gm__ " + outTy + "* pC_cur=" + pC + "+c_boff;");
  } else {
    cb.line("int32_t sk_id=tile%eff_sk, mn_lin=tile/eff_sk, tm=0, tn=0; phylon_swizzle_2d(mn_lin,tm_cnt,tn_cnt,GM_SWIZ,tm,tn);");
  }
  std::string curA = isBatched ? "pA_cur" : pA;
  std::string curB = isBatched ? "pB_cur" : pB;
  std::string curC = isBatched ? "pC_cur" : pC;
  cb.line("int64_t m0=static_cast<int64_t>(tm)*BM, n0=static_cast<int64_t>(tn)*BN;");
  cb.line("uint16_t act_m=static_cast<uint16_t>((" + sM + "-m0<BM)?(" + sM + "-m0):BM), act_n=static_cast<uint16_t>((" + sN + "-n0<BN)?(" + sN + "-n0):BN); uint16_t m_cube=static_cast<uint16_t>((act_m+15u)&~15u), n_cube=static_cast<uint16_t>((act_n+15u)&~15u); uint8_t m_sa=static_cast<uint8_t>(m_cube>>4), n_sb=static_cast<uint8_t>(n_cube>>4);");
  cb.line("int32_t kps=((" + sK + "+eff_sk-1)/eff_sk+BK-1)/BK*BK, kb=sk_id*kps, ke=(kb+kps<" + sK + ")?(kb+kps):" + sK + ", k_tiles=(ke>kb)?((ke-kb+BK-1)/BK):0;");
  if (splitN) {
    cb.line("uint16_t act_n0=(act_n<128u)?act_n:128u, act_n1=(act_n>128u)?static_cast<uint16_t>(act_n-128u):0u; uint16_t n_cube0=static_cast<uint16_t>((act_n0+15u)&~15u), n_cube1=static_cast<uint16_t>((act_n1+15u)&~15u); uint8_t n_sb0=static_cast<uint8_t>(n_cube0>>4), n_sb1=static_cast<uint8_t>(n_cube1>>4);");
    cb.line("__cc__ " + accTy + "* l0c_0=l0c_base; __cc__ " + accTy + "* l0c_1=l0c_base+32768;");
  } else {
    cb.line("uint8_t c_slot=static_cast<uint8_t>(" + std::string(l0cSt == 2 ? "(tile_step&1)" : "0") + "); __cc__ " + accTy + "* l0c=l0c_base+static_cast<int32_t>(c_slot)*L0C_STAGE_ELEMS;");
  }
  cb.line("asc_load_l2_cache_mode la=(tm_cnt<=2)?asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM:" + l2A + ", lb=(tm_cnt<=2)?asc_load_l2_cache_mode::NOTALLOC_KEEP:" + l2B + "; bool a_row=(" + sAk + "==1), b_row=(" + sBn + "==1);");
  cb.open("for (int32_t kt=0; kt<k_tiles; ++kt, ++l1_step)");
  cb.line("uint8_t s=static_cast<uint8_t>(l1_step&(L1_STAGES-1)); __cbuf__ " + inTy + "* l1_a=l1_base+static_cast<int32_t>(s)*L1_STAGE_ELEMS; __cbuf__ " + inTy + "* l1_b=l1_a+L1_A_ELEMS;");
  cb.line("int64_t k0=static_cast<int64_t>(kb)+static_cast<int64_t>(kt)*BK; uint32_t act_k=static_cast<uint32_t>((ke-k0<BK)?(ke-k0):BK); asc_sync_wait(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(s));");
  if (bNdTr) cb.line("uint16_t k_nz=static_cast<uint16_t>((act_k+15u)&~15u); int16_t k_nz_f=static_cast<int16_t>(k_nz>>4);");
  cb.line("if (a_row) phylon_gm2l1_nd2nz(l1_a," + curA + "+m0*" + sAm + "+k0,act_m,act_k,static_cast<uint64_t>(" + sAm + "),la,m_cube); else phylon_gm2l1_dn2nz(l1_a," + curA + "+k0*" + sAk + "+m0,act_k,act_m,static_cast<uint64_t>(" + sAk + "),la,m_cube);");
  if (bNdTr) {
    cb.line("if (b_row) phylon_gm2l1_nd2nz(l1_b," + curB + "+k0*" + sBk + "+n0,static_cast<uint16_t>(act_k),act_n,static_cast<uint64_t>(" + sBk + "),lb,k_nz); else phylon_gm2l1_nd2nz(l1_b," + curB + "+n0*" + sBn + "+k0,act_n,act_k,static_cast<uint64_t>(" + sBn + "),lb,n_cube);");
  } else {
    cb.line("if (b_row) phylon_gm2l1_dn2nz(l1_b," + curB + "+k0*" + sBk + "+n0,act_k,act_n,static_cast<uint64_t>(" + sBk + "),lb,n_cube); else phylon_gm2l1_nd2nz(l1_b," + curB + "+n0*" + sBn + "+k0,act_n,act_k,static_cast<uint64_t>(" + sBn + "),lb,n_cube);");
  }
  emitPipeSync(cb, "PIPE_MTE2", "PIPE_MTE1", "s");
  if (splitN) {
    std::string qMode = quantModeForOut(outTy), rMode = fixRelu ? "asc_relu_pre_mode::NORMAL" : "asc_relu_pre_mode::NONE";
    cb.line("constexpr uint32_t K_C0=16u; uint16_t k_cube=(act_k==128u)?128u:static_cast<uint16_t>(((act_k+15u)>>4)<<4); int32_t k_sub_cnt=(k_cube>64u)?2:1;");
    cb.open("for (int32_t sk=0; sk<k_sub_cnt; ++sk, ++l0_step)");
    cb.line("uint8_t l0s=static_cast<uint8_t>(l0_step&1); uint16_t sk_k=(sk==0&&k_cube>64u)?64u:static_cast<uint16_t>(k_cube-sk*64); uint8_t sk_step=static_cast<uint8_t>(sk_k>>4); uint16_t k_frac=static_cast<uint16_t>(sk*4);");
    cb.line("__ca__ " + inTy + "* l0a=l0a_base+static_cast<int32_t>(l0s)*L0_HALF_ELEMS; __cb__ " + inTy + "* l0b_0=l0b_base+static_cast<int32_t>(l0s)*L0_HALF_ELEMS; __cb__ " + inTy + "* l0b_1=l0b_0+8192;");
    cb.line("asc_lock(PIPE_MTE1,l0s,ASC_LOCK_BLOCK); asc_copy_l12l0a(l0a,l1_a,0,k_frac,m_sa,sk_step,m_sa,m_sa); if (b_row) { asc_copy_l12l0b_transpose(l0b_0,l1_b,k_frac,0,sk_step,n_sb0,k_nz_f,n_sb0); if (act_n1>0u) asc_copy_l12l0b_transpose(l0b_1,l1_b,k_frac,8,sk_step,n_sb1,k_nz_f,n_sb1); } else { asc_copy_l12l0b(l0b_0,l1_b,0,k_frac,n_sb0,sk_step,n_sb,n_sb0); if (act_n1>0u) asc_copy_l12l0b(l0b_1,l1_b,8,k_frac,n_sb1,sk_step,n_sb,n_sb1); } asc_unlock(PIPE_MTE1,l0s,ASC_LOCK_BLOCK);");
    cb.line("bool last_k=(kt+1==k_tiles&&sk+1==k_sub_cnt); asc_unit_flag_mode uf=last_k?asc_unit_flag_mode::ENABLE_UPDATE:asc_unit_flag_mode::ENABLE_KEEP;");
    cb.line("asc_lock(PIPE_M,l0s,ASC_LOCK_BLOCK); if (kt==0&&sk==0) asc_sync_wait(PIPE_FIX,PIPE_M,static_cast<event_t>(0)); asc_mmad(l0c_0,l0a,l0b_0,m_cube,sk_k,n_cube0,uf,true,false,kt==0&&sk==0);");
    cb.line("if (last_k) { asc_set_l0c_copy_nz_para(1,0,0); asc_copy_l0c2gm(" + curC + "+m0*" + sCm + "+n0,l0c_0,act_n0,act_m,static_cast<uint32_t>(" + sCm + "),m_cube,asc_store_l2_cache_mode::NOTALLOC_CLEAN,asc_unit_flag_mode::ENABLE_UPDATE," + qMode + "," + rMode + ",false,true,false,false); asc_sync_notify(PIPE_FIX,PIPE_M,static_cast<event_t>(0)); }");
    cb.line("if (act_n1>0u) { if (kt==0&&sk==0) asc_sync_wait(PIPE_FIX,PIPE_M,static_cast<event_t>(1)); asc_mmad(l0c_1,l0a,l0b_1,m_cube,sk_k,n_cube1,uf,true,false,kt==0&&sk==0); } asc_unlock(PIPE_M,l0s,ASC_LOCK_BLOCK);");
    cb.line("if (last_k&&act_n1>0u) { asc_set_l0c_copy_nz_para(1,0,0); asc_copy_l0c2gm(" + curC + "+m0*" + sCm + "+n0+128,l0c_1,act_n1,act_m,static_cast<uint32_t>(" + sCm + "),m_cube,asc_store_l2_cache_mode::NOTALLOC_CLEAN,asc_unit_flag_mode::ENABLE_UPDATE," + qMode + "," + rMode + ",false,true,false,false); asc_sync_notify(PIPE_FIX,PIPE_M,static_cast<event_t>(1)); }");
    cb.close();
    cb.line("asc_sync_notify(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(s));");
  } else if (contL0) {
    cb.line("uint8_t l0s=static_cast<uint8_t>(l1_step&1); __ca__ " + inTy + "* l0a=l0a_base+static_cast<int32_t>(l0s)*L0_HALF_ELEMS; __cb__ " + inTy + "* l0b=l0b_base+static_cast<int32_t>(l0s)*L0_HALF_ELEMS;");
    cb.line("constexpr uint32_t K_C0=" + I(32 / inB) + "u; uint16_t mm_k=(act_k==static_cast<uint32_t>(BK))?static_cast<uint16_t>(BK):static_cast<uint16_t>(((act_k+K_C0-1u)/K_C0)*K_C0); uint8_t cks=static_cast<uint8_t>(mm_k/K_C0);");
    cb.line("asc_lock(PIPE_MTE1,l0s,ASC_LOCK_BLOCK); asc_copy_l12l0a(l0a,l1_a,0,0,m_sa,cks,m_sa,m_sa); " +
            std::string(bNdTr ? "if (b_row) asc_copy_l12l0b_transpose(l0b,l1_b,0,0,cks,n_sb,k_nz_f,n_sb); else asc_copy_l12l0b(l0b,l1_b,0,0,n_sb,cks,n_sb,n_sb);"
                              : "asc_copy_l12l0b(l0b,l1_b,0,0,n_sb,cks,n_sb,n_sb);") +
            " asc_unlock(PIPE_MTE1,l0s,ASC_LOCK_BLOCK); asc_sync_notify(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(s));");
    if (l0cSt == 2) cb.line("if (kt==0) asc_sync_wait(PIPE_FIX,PIPE_M,static_cast<event_t>(c_slot));");
    cb.line("asc_lock(PIPE_M,l0s,ASC_LOCK_BLOCK); asc_mmad(l0c,l0a,l0b,m_cube,mm_k,n_cube,(kt+1==k_tiles)?asc_unit_flag_mode::ENABLE_UPDATE:asc_unit_flag_mode::ENABLE_KEEP,true,false,kt==0); asc_unlock(PIPE_M,l0s,ASC_LOCK_BLOCK);");
  } else {
    cb.line("constexpr uint32_t K_C0=" + I(32 / inB) + "u;");
    if (l0cSt == 2) cb.line("if (kt==0) asc_sync_wait(PIPE_FIX,PIPE_M,static_cast<event_t>(c_slot));");
    if (bk == 2 * kSub) {
      int64_t ksStep = kSub / (32 / inB);
      cb.open("if (act_k==static_cast<uint32_t>(BK))");
      cb.line("uint8_t l0s0=static_cast<uint8_t>(l0_step&1), l0s1=l0s0^1u;");
      cb.line("__ca__ " + inTy + "* l0a0=l0a_base+static_cast<int32_t>(l0s0)*L0_HALF_ELEMS; __cb__ " + inTy + "* l0b0=l0b_base+static_cast<int32_t>(l0s0)*L0_HALF_ELEMS;");
      cb.line("asc_lock(PIPE_MTE1,l0s0,ASC_LOCK_BLOCK); asc_copy_l12l0a(l0a0,l1_a,0,0,m_sa," + I(ksStep) + ",m_sa,m_sa); " +
              std::string(bNdTr ? ("if (b_row) asc_copy_l12l0b_transpose(l0b0,l1_b,0,0," + I(ksStep) + ",n_sb,k_nz_f,n_sb); else asc_copy_l12l0b(l0b0,l1_b,0,0,n_sb," + I(ksStep) + ",n_sb,n_sb);")
                                : ("asc_copy_l12l0b(l0b0,l1_b,0,0,n_sb," + I(ksStep) + ",n_sb,n_sb);")) +
              " asc_unlock(PIPE_MTE1,l0s0,ASC_LOCK_BLOCK);");
      cb.line("asc_lock(PIPE_M,l0s0,ASC_LOCK_BLOCK); asc_mmad(l0c,l0a0,l0b0,m_cube,K_SUB,n_cube,asc_unit_flag_mode::ENABLE_KEEP,true,false,kt==0); asc_unlock(PIPE_M,l0s0,ASC_LOCK_BLOCK);");
      cb.line("__ca__ " + inTy + "* l0a1=l0a_base+static_cast<int32_t>(l0s1)*L0_HALF_ELEMS; __cb__ " + inTy + "* l0b1=l0b_base+static_cast<int32_t>(l0s1)*L0_HALF_ELEMS;");
      cb.line("asc_lock(PIPE_MTE1,l0s1,ASC_LOCK_BLOCK); asc_copy_l12l0a(l0a1,l1_a,0," + I(ksStep) + ",m_sa," + I(ksStep) + ",m_sa,m_sa); " +
              std::string(bNdTr ? ("if (b_row) asc_copy_l12l0b_transpose(l0b1,l1_b," + I(ksStep) + ",0," + I(ksStep) + ",n_sb,k_nz_f,n_sb); else asc_copy_l12l0b(l0b1,l1_b,0," + I(ksStep) + ",n_sb," + I(ksStep) + ",n_sb,n_sb);")
                                : ("asc_copy_l12l0b(l0b1,l1_b,0," + I(ksStep) + ",n_sb," + I(ksStep) + ",n_sb,n_sb);")) +
              " asc_unlock(PIPE_MTE1,l0s1,ASC_LOCK_BLOCK);");
      cb.line("asc_lock(PIPE_M,l0s1,ASC_LOCK_BLOCK); asc_mmad(l0c,l0a1,l0b1,m_cube,K_SUB,n_cube,(kt+1==k_tiles)?asc_unit_flag_mode::ENABLE_UPDATE:asc_unit_flag_mode::ENABLE_KEEP,true,false,false); asc_unlock(PIPE_M,l0s1,ASC_LOCK_BLOCK); l0_step+=2;");
      cb.close();
      cb.open("else");
    }
    cb.line("uint16_t k_cube=static_cast<uint16_t>(((act_k+K_C0-1u)/K_C0)*K_C0); int32_t k_sub_cnt=(static_cast<int32_t>(k_cube)+K_SUB-1)/K_SUB;");
    cb.open("for (int32_t sk=0; sk<k_sub_cnt; ++sk, ++l0_step)");
    cb.line("uint8_t l0s=static_cast<uint8_t>(l0_step&1); int32_t sk_off=sk*K_SUB; uint16_t sk_k=(static_cast<int32_t>(k_cube)-sk_off<K_SUB)?static_cast<uint16_t>(static_cast<int32_t>(k_cube)-sk_off):static_cast<uint16_t>(K_SUB); uint8_t sk_step=static_cast<uint8_t>(sk_k/K_C0); uint16_t k_frac=static_cast<uint16_t>(sk*(K_SUB/static_cast<int32_t>(K_C0)));");
    cb.line("__ca__ " + inTy + "* l0a=l0a_base+static_cast<int32_t>(l0s)*L0_HALF_ELEMS; __cb__ " + inTy + "* l0b=l0b_base+static_cast<int32_t>(l0s)*L0_HALF_ELEMS;");
    cb.line("asc_lock(PIPE_MTE1,l0s,ASC_LOCK_BLOCK); asc_copy_l12l0a(l0a,l1_a,0,k_frac,m_sa,sk_step,m_sa,m_sa); " +
            std::string(bNdTr ? "if (b_row) asc_copy_l12l0b_transpose(l0b,l1_b,k_frac,0,sk_step,n_sb,k_nz_f,n_sb); else asc_copy_l12l0b(l0b,l1_b,0,k_frac,n_sb,sk_step,n_sb,n_sb);"
                              : "asc_copy_l12l0b(l0b,l1_b,0,k_frac,n_sb,sk_step,n_sb,n_sb);") +
            " asc_unlock(PIPE_MTE1,l0s,ASC_LOCK_BLOCK);");
    cb.line("asc_unit_flag_mode uf=(kt+1==k_tiles&&sk+1==k_sub_cnt)?asc_unit_flag_mode::ENABLE_UPDATE:asc_unit_flag_mode::ENABLE_KEEP; asc_lock(PIPE_M,l0s,ASC_LOCK_BLOCK); asc_mmad(l0c,l0a,l0b,m_cube,sk_k,n_cube,uf,true,false,kt==0&&sk==0); asc_unlock(PIPE_M,l0s,ASC_LOCK_BLOCK);");
    cb.close();
    if (bk == 2 * kSub) cb.close();
    cb.line("asc_sync_notify(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(s));");
  }
  cb.close();
  if (!splitN) {
    cb.line("asc_set_l0c_copy_nz_para(1,0,0); asc_copy_l0c2gm(" + curC + "+m0*" + sCm + "+n0,l0c,act_n,act_m,static_cast<uint32_t>(" + sCm + "),m_cube,asc_store_l2_cache_mode::NOTALLOC_CLEAN,asc_unit_flag_mode::ENABLE_UPDATE," +
            quantModeForOut(outTy) + "," + std::string(fixRelu ? "asc_relu_pre_mode::NORMAL" : "asc_relu_pre_mode::NONE") + ",false,true,false,false);");
    if (l0cSt == 2) cb.line("asc_sync_notify(PIPE_FIX,PIPE_M,static_cast<event_t>(c_slot));");
  }
  cb.close();
  cb.line("#pragma unroll\n  for (uint8_t s=0;s<L1_STAGES;++s) asc_sync_wait(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(s));");
  if (splitN) {
    cb.line("asc_sync_wait(PIPE_FIX,PIPE_M,static_cast<event_t>(0)); asc_sync_wait(PIPE_FIX,PIPE_M,static_cast<event_t>(1));");
  } else {
    cb.line(l0cSt == 2 ? "for (uint8_t cs=0;cs<2;++cs) asc_sync_wait(PIPE_FIX,PIPE_M,static_cast<event_t>(cs));" : "asc_sync_pipe(PIPE_FIX);");
  }
  if (useAtomic) cb.line("if (eff_sk > 1) { asc_set_atomic_none(); }");
  if (inB == 4 && allowHf32) cb.line("asc_disable_hf32();");
  cb.close();
  return finishCube(cb, fnName, "cube", "PureCube", "none", dtype, bm, bn, bk, l1St * l1StB, getI64(sram, "l0a_bytes"), getI64(sram, "l0b_bytes"), l0cSt * l0c1, 0, 0, 0,
                    "gemm", "asc950_cube_pure_" + dtype + (fixRelu ? "_fixrelu" : ""),
                    "emit_pure_cube_" + I(bm) + "x" + I(bn) + "_l1x" + I(l1St) + "_l0cx" + I(l0cSt),
                    "emitted M3.1 high-SOL PureCube (L1x8, continuous L0, unit_flag, 2D L2 swizzle, BF16/FP16/FixpipeReLU)",
                    "{\"skeleton\":\"PureCube\",\"bm\":" + I(bm) + ",\"bn\":" + I(bn) + ",\"l1_stages\":" + I(l1St) + ",\"l0c_stages\":" + I(l0cSt) + ",\"fixpipe_relu\":" + (fixRelu ? "true" : "false") + "}", l1St, l0cSt);
}


// Skeleton 1B: Native Micro-Scaled PureCube (MXFP8 E4M3/E5M2 & MXFP4 E2M1 + E8M0 scales via asc_mmad_mx)
EmitterResult emitPureCubeMx(func::FuncOp fn, DictionaryAttr rplan, DictionaryAttr sram, DictionaryAttr /*cplan*/, DictionaryAttr l2sched) {
  std::string fnName = sanitizeIdent(fn.getSymName()); auto params = collectParams(fn);
  int64_t bm = getI64(sram, "bm", 128), bn = getI64(sram, "bn", 256), bk = getI64(sram, "bk", 256);
  int64_t kSub = getI64(sram, "k_sub", std::min<int64_t>(bk, 256));
  int64_t l1St = getI64(sram, "l1_stages", 4), l0cSt = getI64(sram, "l0c_stages", 2);
  int64_t l2Sw = getI64(sram, "l2_swizzle_m", (bm >= 256) ? 4 : 8);
  bool contL0 = getBool(l2sched, "continuous_l0", false), contig = getBool(l2sched, "contig_core_chunk", bm >= 256 && bn >= 256);
  std::string dtype = getStr(rplan, "dtype", "mxfp4_e2m1_f32").str();
  bool isFp4 = (dtype == "mxfp4_e2m1_f32");
  bool isE5m2 = (dtype == "mxfp8_e5m2_f32");
  std::string l0Ty = isFp4 ? "fp4x2_e2m1_t" : (isE5m2 ? "fp8_e5m2_t" : "fp8_e4m3fn_t");
  std::string dmaTy = isFp4 ? "uint8_t" : l0Ty;
  int64_t inBits = isFp4 ? 4 : 8;
  int64_t kC0 = isFp4 ? 64 : 32;

  int outIdx = findOutputParamIdx(fn, params);
  std::string pA = "buf_0", pB = "buf_1", pSA = "buf_2", pSB = "buf_3";
  std::string pC = (outIdx >= 0) ? params[outIdx].name : "buf_4";
  std::string outTy = (outIdx >= 0) ? params[outIdx].cType : (params.size() >= 5 ? params[4].cType : "bfloat16_t");

  llvm::SmallVector<std::string> sc; for (const auto &kp : params) if (!kp.isMemref) sc.push_back(kp.name);
  std::string sM = (sc.size() > 0) ? sc[0] : "arg_0", sN = (sc.size() > 1) ? sc[1] : "arg_1", sK = (sc.size() > 2) ? sc[2] : "arg_2";
  std::string sAm = "static_cast<int64_t>(" + ((sc.size() >= 4) ? sc[3] : (isFp4 ? ("(" + sK + ">>1)") : sK)) + ")";
  std::string sAk = "static_cast<int64_t>(" + ((sc.size() >= 5) ? sc[4] : "1") + ")";
  std::string sBk = "static_cast<int64_t>(" + ((sc.size() >= 6) ? sc[5] : sN) + ")";
  std::string sBn = "static_cast<int64_t>(" + ((sc.size() >= 7) ? sc[6] : "1") + ")";
  std::string sCm = "static_cast<int64_t>(" + ((sc.size() >= 8) ? sc[7] : sN) + ")";

  int64_t l1AB = alignUpBytes((bm * bk * inBits) / 8, 512);
  int64_t l1BB = alignUpBytes((bn * bk * inBits) / 8, 512);
  int64_t l1SAB = alignUpBytes((bm / 16) * (bk / 64) * 32, 512);
  int64_t l1SBB = alignUpBytes((bn / 16) * (bk / 64) * 32, 512);
  int64_t l1StB = l1AB + l1BB + l1SAB + l1SBB;
  int64_t l0c1 = alignUpBytes(bm * bn * 4, 1024);
  if (l0cSt * l0c1 > kL0CCeilingBytes) l0cSt = 1;
  while (l1St > 1 && l1St * l1StB > kL1CeilingBytes) l1St /= 2;
  int64_t l0aB = alignUpBytes((bm * kSub * inBits) / 8, 512);
  int64_t l0bB = alignUpBytes((bn * kSub * inBits) / 8, 512);
  contL0 = (kSub == bk) && (l0aB <= kL0HalfStrideBytes) && (l0bB <= kL0HalfStrideBytes);

  std::ostringstream sig;
  sig << "extern \"C\" __global__ __cube__ void " << fnName << "(";
  for (size_t i = 0; i < params.size(); ++i) {
    if (i > 0) sig << ", ";
    if (params[i].isMemref) {
      std::string ct = params[i].cType;
      if (params[i].name == pA || params[i].name == pB) ct = dmaTy;
      else if (params[i].name == pSA || params[i].name == pSB) ct = "uint8_t";
      sig << "__gm__ " << ct << "* " << params[i].name;
    } else {
      sig << params[i].cType << " " << params[i].name;
    }
  }
  sig << ")";

  AscCodeBuilder cb;
  cb.line("// Generated by Tenon MLIR 18.1.8 Ascend 950DT (dav-3510) AscCubeAndMixEmitter [PureCubeMX " + dtype + "]");
  emitDav3510CubeHelpers(cb, false, false, false, false);
  cb.line("template <int BM, int BK, int BN, int K_SUB, int K_C0, typename L0T, typename DmaT>");
  cb.open("__aicore__ inline void phylon_gemm_mx_l1(__cc__ float* dst, __cbuf__ DmaT* l1_a, __cbuf__ DmaT* l1_b, __cbuf__ uint8_t* l1_sa, __cbuf__ uint8_t* l1_sb, bool clear, asc_unit_flag_mode uf, uint32_t act_k, uint16_t m_cube, uint16_t n_cube)");
  cb.line("uint8_t kMA = static_cast<uint8_t>(m_cube >> 4), kMB = static_cast<uint8_t>(n_cube >> 4);");
  cb.line("int mm_tot = static_cast<int>(((act_k + 63u) / 64u) * 64u), kSubCnt = (mm_tot + K_SUB - 1) / K_SUB;");
  cb.line("uint16_t tot_sf = static_cast<uint16_t>(mm_tot >> 6);");
  cb.open("for (int sk = 0; sk < kSubCnt; ++sk)");
  cb.line("int slot = sk & 1, cur_k = (mm_tot - sk * K_SUB < K_SUB) ? (mm_tot - sk * K_SUB) : K_SUB;");
  cb.line("uint8_t mid = static_cast<uint8_t>(slot), cks = static_cast<uint8_t>(cur_k / K_C0), cks_mx = static_cast<uint8_t>(cur_k >> 6);");
  cb.line("__ca__ L0T* l0a = reinterpret_cast<__ca__ L0T*>(static_cast<uint64_t>(slot) * 32768ULL);");
  cb.line("__cb__ L0T* l0b = reinterpret_cast<__cb__ L0T*>(static_cast<uint64_t>(slot) * 32768ULL);");
  cb.line("uint64_t l0a_mx = static_cast<uint64_t>(slot) * 2048ULL, l0b_mx = static_cast<uint64_t>(slot) * 2048ULL;");
  cb.line("asc_lock(PIPE_MTE1, mid, ASC_LOCK_BLOCK);");
  cb.line("asc_copy_l12l0a(l0a, reinterpret_cast<__cbuf__ L0T*>(l1_a), 0, static_cast<uint16_t>(sk * (K_SUB / K_C0)), kMA, cks, static_cast<int16_t>(kMA), static_cast<uint16_t>(kMA));");
  cb.line("asc_copy_l12l0b(l0b, reinterpret_cast<__cbuf__ L0T*>(l1_b), 0, static_cast<uint16_t>(sk * (K_SUB / K_C0)), kMB, cks, static_cast<int16_t>(kMB), static_cast<uint16_t>(kMB));");
  cb.line("asc_copy_l12l0a_mx(l0a_mx, reinterpret_cast<__cbuf__ fp8_e8m0_t*>(l1_sa), 0, static_cast<uint16_t>(sk * (K_SUB >> 6)), kMA, cks_mx, tot_sf, static_cast<uint16_t>(cks_mx));");
  cb.line("asc_copy_l12l0b_mx(l0b_mx, reinterpret_cast<__cbuf__ fp8_e8m0_t*>(l1_sb), 0, static_cast<uint16_t>(sk * (K_SUB >> 6)), kMB, cks_mx, tot_sf, static_cast<uint16_t>(cks_mx));");
  cb.line("asc_unlock(PIPE_MTE1, mid, ASC_LOCK_BLOCK); asc_lock(PIPE_M, mid, ASC_LOCK_BLOCK);");
  cb.line("asc_unit_flag_mode suf = (uf == asc_unit_flag_mode::ENABLE_UPDATE && sk + 1 < kSubCnt) ? asc_unit_flag_mode::ENABLE_KEEP : uf;");
  cb.line("asc_mmad_mx(dst, l0a, l0b, m_cube, static_cast<uint16_t>(cur_k), n_cube, suf, true, false, clear && (sk == 0));");
  cb.line("asc_unlock(PIPE_M, mid, ASC_LOCK_BLOCK);");
  cb.close(); cb.close(); cb.line();

  cb.open(sig.str());
  cb.line("asc_init(); constexpr int32_t BM=" + I(bm) + ", BN=" + I(bn) + ", BK=" + I(bk) + ", K_SUB=" + I(kSub) + ", L1_STAGES=" + I(l1St) + ", GM_SWIZ=" + I(l2Sw) + ";");
  cb.line("constexpr int32_t L1_A_BYTES=" + I(l1AB) + ", L1_B_BYTES=" + I(l1BB) + ", L1_SA_BYTES=" + I(l1SAB) + ", L1_STAGE_BYTES=" + I(l1StB) + ", L0C_STAGE_ELEMS=" + I(l0c1 / 4) + ";");
  cb.line("__cc__ float* l0c_base=(__cc__ float*)0;");
  cb.line("int32_t bid=static_cast<int32_t>(block_idx), grid=static_cast<int32_t>(block_num), tm_cnt=(" + sM + "+BM-1)/BM, tn_cnt=(" + sN + "+BN-1)/BN, total_tiles=(" + sK + ">0)?(tm_cnt*tn_cnt):0, l1_step=0, tile_step=0;");
  cb.line("uint32_t k_sf=static_cast<uint32_t>((" + sK + "+63)>>6);");
  cb.line("#pragma unroll\n  for (uint8_t s=0;s<L1_STAGES;++s) asc_sync_notify(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(s));");
  if (l0cSt == 2) cb.line("for (uint8_t cs=0;cs<2;++cs) asc_sync_notify(PIPE_FIX,PIPE_M,static_cast<event_t>(cs));");
  if (contig) {
    cb.line("int32_t t_base=total_tiles/grid, t_rem=total_tiles%grid, t_start=bid*t_base+(bid<t_rem?bid:t_rem), t_end=t_start+t_base+(bid<t_rem?1:0);");
    cb.open("for (int32_t tile=t_start; tile<t_end; ++tile, ++tile_step)");
  } else {
    cb.open("for (int32_t tile=bid; tile<total_tiles; tile+=grid, ++tile_step)");
  }
  cb.line("int32_t tm=0, tn=0; phylon_swizzle_2d(tile,tm_cnt,tn_cnt,GM_SWIZ,tm,tn);");
  cb.line("uint8_t c_slot=" + std::string(l0cSt == 2 ? "static_cast<uint8_t>(tile_step&1)" : "0u") + "; __cc__ float* l0c=l0c_base+static_cast<int32_t>(c_slot)*L0C_STAGE_ELEMS;");
  cb.line("int64_t m0=static_cast<int64_t>(tm)*BM, n0=static_cast<int64_t>(tn)*BN;");
  cb.line("uint16_t act_m=static_cast<uint16_t>((" + sM + "-m0<BM)?(" + sM + "-m0):BM), act_n=static_cast<uint16_t>((" + sN + "-n0<BN)?(" + sN + "-n0):BN);");
  cb.line("uint16_t m_cube=static_cast<uint16_t>((act_m+15u)&~15u), n_cube=static_cast<uint16_t>((act_n+15u)&~15u); uint8_t m_sa=static_cast<uint8_t>(m_cube>>4), n_sb=static_cast<uint8_t>(n_cube>>4);");
  cb.line("asc_load_l2_cache_mode la=(tm_cnt<=2)?asc_load_l2_cache_mode::NORMAL_PERSISTENT:asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, lb=(tm_cnt<=2)?asc_load_l2_cache_mode::NOTALLOC_KEEP:asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;");
  cb.line("bool b_row=(" + sBn + "==1);");
  cb.line("int32_t k_tiles=(" + sK + "+BK-1)/BK;");
  cb.open("for (int32_t kt=0; kt<k_tiles; ++kt, ++l1_step)");
  cb.line("uint8_t s=static_cast<uint8_t>(l1_step&(L1_STAGES-1)); int64_t k0=static_cast<int64_t>(kt)*BK;");
  cb.line("uint32_t act_k=static_cast<uint32_t>((" + sK + "-k0<BK)?(" + sK + "-k0):BK), mm_k=(act_k+63u)&~63u, cur_sf=(mm_k>>6);");
  cb.line("uint64_t st_off=static_cast<uint64_t>(s)*static_cast<uint64_t>(L1_STAGE_BYTES);");
  cb.line("__cbuf__ " + dmaTy + "* l1_a=reinterpret_cast<__cbuf__ " + dmaTy + "*>(st_off);");
  cb.line("__cbuf__ " + dmaTy + "* l1_b=reinterpret_cast<__cbuf__ " + dmaTy + "*>(st_off+L1_A_BYTES);");
  cb.line("__cbuf__ uint8_t* l1_sa=reinterpret_cast<__cbuf__ uint8_t*>(st_off+L1_A_BYTES+L1_B_BYTES);");
  cb.line("__cbuf__ uint8_t* l1_sb=reinterpret_cast<__cbuf__ uint8_t*>(st_off+L1_A_BYTES+L1_B_BYTES+L1_SA_BYTES);");
  cb.line("asc_sync_wait(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(s));");
  if (isFp4) {
    cb.line("phylon_gm2l1_nd2nz(l1_a," + pA + "+m0*" + sAm + "+(k0>>1),act_m,act_k>>1,static_cast<uint64_t>(" + sAm + "),la,m_cube);");
    cb.line("phylon_gm2l1_nd2nz(l1_b," + pB + "+n0*" + sBn + "+(k0>>1),act_n,act_k>>1,static_cast<uint64_t>(" + sBn + "),lb,n_cube);");
  } else {
    cb.line("phylon_gm2l1_nd2nz(l1_a," + pA + "+m0*" + sAm + "+k0,act_m,act_k,static_cast<uint64_t>(" + sAm + "),la,m_cube);");
    cb.line("if (b_row) phylon_gm2l1_dn2nz(l1_b," + pB + "+k0*" + sBk + "+n0,act_k,act_n,static_cast<uint64_t>(" + sBk + "),lb,n_cube); else phylon_gm2l1_nd2nz(l1_b," + pB + "+n0*" + sBn + "+k0,act_n,act_k,static_cast<uint64_t>(" + sBn + "),lb,n_cube);");
  }
  cb.line("asc_copy_gm2l1_align(l1_sa," + pSA + "+((static_cast<int64_t>(m0>>4)*static_cast<int64_t>(k_sf)+(k0>>6))<<5),static_cast<uint32_t>(m_sa),cur_sf<<5,0,0,false,la,static_cast<uint64_t>(k_sf)<<5,cur_sf<<5);");
  cb.line("asc_copy_gm2l1_align(l1_sb," + pSB + "+((static_cast<int64_t>(n0>>4)*static_cast<int64_t>(k_sf)+(k0>>6))<<5),static_cast<uint32_t>(n_sb),cur_sf<<5,0,0,false,lb,static_cast<uint64_t>(k_sf)<<5,cur_sf<<5);");
  emitPipeSync(cb, "PIPE_MTE2", "PIPE_MTE1", "s");
  if (contL0) {
    cb.line("uint8_t l0s=static_cast<uint8_t>(l1_step&1), cks=static_cast<uint8_t>(mm_k/" + I(kC0) + "u), cks_mx=static_cast<uint8_t>(cur_sf);");
    cb.line("__ca__ " + l0Ty + "* l0a=reinterpret_cast<__ca__ " + l0Ty + "*>(static_cast<uint64_t>(l0s)*32768ULL);");
    cb.line("__cb__ " + l0Ty + "* l0b=reinterpret_cast<__cb__ " + l0Ty + "*>(static_cast<uint64_t>(l0s)*32768ULL);");
    cb.line("uint64_t l0a_mx=static_cast<uint64_t>(l0s)*2048ULL, l0b_mx=static_cast<uint64_t>(l0s)*2048ULL;");
    cb.line("asc_lock(PIPE_MTE1,l0s,ASC_LOCK_BLOCK);");
    cb.line("asc_copy_l12l0a(l0a,reinterpret_cast<__cbuf__ " + l0Ty + "*>(l1_a),0,0,m_sa,cks,m_sa,m_sa);");
    cb.line("asc_copy_l12l0b(l0b,reinterpret_cast<__cbuf__ " + l0Ty + "*>(l1_b),0,0,n_sb,cks,n_sb,n_sb);");
    cb.line("asc_copy_l12l0a_mx(l0a_mx,reinterpret_cast<__cbuf__ fp8_e8m0_t*>(l1_sa),0,0,m_sa,cks_mx,cks_mx,cks_mx);");
    cb.line("asc_copy_l12l0b_mx(l0b_mx,reinterpret_cast<__cbuf__ fp8_e8m0_t*>(l1_sb),0,0,n_sb,cks_mx,cks_mx,cks_mx);");
    cb.line("asc_unlock(PIPE_MTE1,l0s,ASC_LOCK_BLOCK); asc_sync_notify(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(s));");
    if (l0cSt == 2) cb.line("if (kt==0) asc_sync_wait(PIPE_FIX,PIPE_M,static_cast<event_t>(c_slot));");
    cb.line("asc_lock(PIPE_M,l0s,ASC_LOCK_BLOCK); asc_mmad_mx(l0c,l0a,l0b,m_cube,static_cast<uint16_t>(mm_k),n_cube,(kt+1==k_tiles)?asc_unit_flag_mode::ENABLE_UPDATE:asc_unit_flag_mode::ENABLE_KEEP,true,false,kt==0); asc_unlock(PIPE_M,l0s,ASC_LOCK_BLOCK);");
  } else {
    if (l0cSt == 2) cb.line("if (kt==0) asc_sync_wait(PIPE_FIX,PIPE_M,static_cast<event_t>(c_slot));");
    cb.line("phylon_gemm_mx_l1<BM,BK,BN,K_SUB," + I(kC0) + "," + l0Ty + "," + dmaTy + ">(l0c,l1_a,l1_b,l1_sa,l1_sb,kt==0,(kt+1==k_tiles)?asc_unit_flag_mode::ENABLE_UPDATE:asc_unit_flag_mode::ENABLE_KEEP,act_k,m_cube,n_cube); asc_sync_notify(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(s));");
  }
  cb.close();
  cb.line("asc_set_l0c_copy_nz_para(1,0,0); asc_copy_l0c2gm(" + pC + "+m0*" + sCm + "+n0,l0c,act_n,act_m,static_cast<uint32_t>(" + sCm + "),m_cube,asc_store_l2_cache_mode::NOTALLOC_CLEAN,asc_unit_flag_mode::ENABLE_UPDATE," +
          quantModeForOut(outTy) + ",asc_relu_pre_mode::NONE,false,true,false,false);");
  if (l0cSt == 2) cb.line("asc_sync_notify(PIPE_FIX,PIPE_M,static_cast<event_t>(c_slot));");
  cb.close();
  cb.line("#pragma unroll\n  for (uint8_t s=0;s<L1_STAGES;++s) asc_sync_wait(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(s));");
  cb.line(l0cSt == 2 ? "for (uint8_t cs=0;cs<2;++cs) asc_sync_wait(PIPE_FIX,PIPE_M,static_cast<event_t>(cs));" : "asc_sync_pipe(PIPE_FIX);");
  cb.close();
  return finishCube(cb, fnName, "cube", "PureCube", "none", dtype, bm, bn, bk, l1St * l1StB, l0aB, l0bB, l0cSt * l0c1, 0, 0, 0,
                    "gemm", "asc950_cube_mx_" + dtype,
                    "emit_pure_cube_mx_" + dtype + "_" + I(bm) + "x" + I(bn) + "x" + I(bk) + "_l1x" + I(l1St),
                    "emitted native dav-3510 PureCubeMX (asc_mmad_mx + L0A_MX/L0B_MX ping-pong + L1 multi-stage ring)",
                    "{\"skeleton\":\"PureCube\",\"is_mx\":true,\"dtype\":\"" + dtype + "\",\"bm\":" + I(bm) + ",\"bn\":" + I(bn) + ",\"bk\":" + I(bk) + ",\"l1_stages\":" + I(l1St) + ",\"l0c_stages\":" + I(l0cSt) + "}", l1St, l0cSt);
}

// Skeleton 2A: High-SOL Pipelined GEMM + Bias + GELU/ReLU (__mix__(1,2))
EmitterResult emitGemmMixDb(func::FuncOp fn, DictionaryAttr rplan, DictionaryAttr sram, DictionaryAttr cplan, DictionaryAttr l2sched) {
  std::string fnName = sanitizeIdent(fn.getSymName()); auto params = collectParams(fn);
  auto abl = fn->getAttrOfType<DictionaryAttr>("ascend950.ablation_opts");
  bool useSimt = getBool(abl, "epilogue_simt");
  bool disableUnitFlag = getBool(abl, "disable_unit_flag") || !getBool(l2sched, "unit_flag", true);
  bool disableBiasHoist = getBool(abl, "disable_bias_hoist");
  bool disableSwizzle = getBool(abl, "disable_l2_swizzle");

  int64_t bm = getI64(sram, "bm", 256), bn = getI64(sram, "bn", 256), bk = getI64(sram, "bk", 64), halfM = std::max<int64_t>(16, bm / 2);
  int64_t l1St = getI64(sram, "l1_stages", 8), l0cSt = getI64(sram, "l0c_stages", (bm >= 256) ? 1 : 2), ubSt = getI64(sram, "ub_stages", l0cSt);
  int64_t l2Sw = disableSwizzle ? 1 : getI64(sram, "l2_swizzle_m", (bm >= 256) ? 4 : 8);
  bool contig = !disableSwizzle && getBool(l2sched, "contig_core_chunk", bm >= 256);
  bool hasBias = getBool(rplan, "has_bias");
  std::string actKind = getStr(rplan, "act_kind", "gelu").str(), dtype = getStr(rplan, "dtype", "bf16_f32").str(), inTy = getStr(cplan, "c_type", "bfloat16_t").str();
  bool isF16 = (inTy == "half"); std::string load16 = isF16 ? "phylon_load_f16" : "phylon_load_bf16", store16 = isF16 ? "phylon_store_f16" : "phylon_store_bf16";

  int64_t ubCeil = useSimt ? kUbSimtCeilingBytes : kUbSimdCeilingBytes;
  int64_t l1A = alignUpBytes(bm * bk * 2, 512), l1StB = l1A + alignUpBytes(bk * bn * 2, 512), l0c1 = alignUpBytes(bm * bn * 4, 1024);
  int64_t ubInB = alignUpBytes(halfM * bn * 4, kUbAlignBytes), ubOutB = alignUpBytes(halfM * bn * 2, kUbAlignBytes), ubBiasF32 = ubSt * (ubInB + ubOutB);
  int64_t maxPN = disableBiasHoist ? bn : std::max<int64_t>(bn, ((std::max<int64_t>(0, ubCeil - ubBiasF32) / (useSimt ? 2 : 6)) / 64) * 64);
  int64_t ubBiasRaw = useSimt ? ubBiasF32 : (ubBiasF32 + alignUpBytes(maxPN * 4, kUbAlignBytes));
  int64_t ubTot = hasBias ? (ubBiasRaw + alignUpBytes(maxPN * 2, kUbAlignBytes)) : ubBiasF32;
  if (ubTot > ubCeil) { maxPN = bn; ubBiasRaw = useSimt ? ubBiasF32 : (ubBiasF32 + alignUpBytes(bn * 4, kUbAlignBytes)); ubTot = ubBiasRaw + alignUpBytes(bn * 2, kUbAlignBytes); }
  int64_t dynUb = (useSimt && ubTot > kUbSimtDefaultShmemBytes) ? alignUpBytes(ubTot, kUbAlignBytes) : 0;

  AscCodeBuilder cb;
  cb.line("// Generated by Tenon MLIR 18.1.8 Ascend 950DT (dav-3510) AscCubeAndMixEmitter [SinglePassMix GEMM-M3.1]");
  if (useSimt) {
    cb.line("#include \"simt_api/asc_simt.h\"\n#include \"simt_api/asc_bf16.h\"\n#include \"simt_api/asc_fp16.h\"");
  }
  emitDav3510CubeHelpers(cb, true, !useSimt && !isF16, !useSimt && isF16);
  std::string vfBias = fnName + "_bias_vf", vfEp = fnName + "_ep_vf";
  if (useSimt) {
    cb.open("__simt_vf__ __launch_bounds__(128) inline void " + vfEp + "(__ubuf__ " + inTy + "* dst_16, __ubuf__ float* src_f32, __ubuf__ " + inTy + "* bias_16)");
    cb.line("int32_t tid = static_cast<int32_t>(threadIdx.x), total = " + I(halfM * bn) + ";");
    cb.open("for (int32_t idx = tid; idx < total; idx += 128)");
    cb.line(hasBias ? "float vx = src_f32[idx] + static_cast<float>(bias_16[idx & " + I(bn - 1) + "]);" : "float vx = src_f32[idx];");
    if (actKind == "gelu") cb.line("float vx3 = vx * vx * vx; float y = 0.5f * vx * (1.0f + tanhf(0.7978845608f * (vx + 0.044715f * vx3))); dst_16[idx] = static_cast<" + inTy + ">(y);");
    else if (actKind == "relu") cb.line("dst_16[idx] = static_cast<" + inTy + ">(vx > 0.0f ? vx : 0.0f);");
    else cb.line("dst_16[idx] = static_cast<" + inTy + ">(vx);");
    cb.close(); cb.close(); cb.line();
  } else {
    if (hasBias) cb.line("__simd_vf__ inline void " + vfBias + "(__ubuf__ float* d, __ubuf__ " + inTy + "* s, int32_t n) { uint32_t m64=64u; vector_bool mk=asc_update_mask_b32(m64); for (int32_t i=0;i<n;i+=64) asc_storealign(d+i," + load16 + "(s+i,mk),mk); }");
    cb.open("__simd_callee__ inline void " + fnName + "_chunk64(__ubuf__ " + inTy + "* dst, __ubuf__ float* src, vector_float vb, vector_float c1, vector_float c2, vector_bool mask)");
    cb.line(hasBias ? "vector_float vx = asc_add(asc_loadalign(src), vb, mask);" : "vector_float vx = asc_loadalign(src);");
    if (actKind == "gelu") cb.line("vector_float vx2=asc_mul(vx,vx,mask), va=asc_min_scalar(asc_mul(vx,asc_fma(vx2,c2,c1,mask),mask),80.0f,mask); " + store16 + "(dst,asc_div(vx,asc_add_scalar(asc_exp(va,mask),1.0f,mask),mask),mask);");
    else if (actKind == "relu") cb.line(store16 + "(dst, asc_max(vx, c1, mask), mask);");
    else cb.line(store16 + "(dst, vx, mask);");
    cb.close();
    cb.open("__simd_vf__ inline void " + vfEp + "(__ubuf__ " + inTy + "* dst_16, __ubuf__ float* src_f32, __ubuf__ float* bias_f32)");
    cb.line("uint32_t m64=64u; vector_bool mask=asc_update_mask_b32(m64); " + std::string(actKind == "relu" ? "vector_float c1=asc_duplicate_scalar(0.0f), c2=c1;" : "vector_float c1=asc_duplicate_scalar(-1.5957691216f), c2=asc_duplicate_scalar(-0.0713548163f);"));
    int64_t nCh = std::max<int64_t>(1, bn / 64);
    for (int64_t c = 0; c < nCh; ++c) cb.line("vector_float b" + I(c) + "=" + (hasBias ? ("asc_loadalign(bias_f32+" + I(c * 64) + ")") : "asc_duplicate_scalar(0.0f)") + ";");
    cb.open("for (int32_t r=0; r<" + I(halfM) + "; ++r)");
    cb.line("__ubuf__ float* ri=src_f32+r*" + I(bn) + "; __ubuf__ " + inTy + "* ro=dst_16+r*" + I(bn) + ";");
    for (int64_t c = 0; c < nCh; ++c) cb.line(fnName + "_chunk64(ro+" + I(c * 64) + ",ri+" + I(c * 64) + ",b" + I(c) + ",c1,c2,mask);");
    cb.close(); cb.close(); cb.line();
  }

  int outIdx = findOutputParamIdx(fn, params); std::string pOut = (outIdx >= 0) ? params[outIdx].name : "buf_3";
  std::string l2A = l2LoadModeToEnum(getI64(l2sched, "l2_load_a", 0)), l2B = l2LoadModeToEnum(getI64(l2sched, "l2_load_b", 1));
  int64_t kSub = getI64(sram, "k_sub", bk);
  bool contL0 = (kSub == bk);
  cb.open(buildEntrySig("__mix__(1, 2)", fnName, params, false, inTy, "float"));
  cb.line("asc_init(); constexpr int32_t BM=" + I(bm) + ", BN=" + I(bn) + ", BK=" + I(bk) + ", K_SUB=" + I(kSub) + ", HALF_M=" + I(halfM) + ", L1_STAGES=" + I(l1St) + ", GM_SWIZ=" + I(l2Sw) + ";");
  cb.line("constexpr int32_t L1_A_ELEMS=" + I(l1A / 2) + ", L1_STAGE_ELEMS=" + I(l1StB / 2) + ", L0C_STAGE_ELEMS=" + I(l0c1 / 4) + ", L0_HALF_ELEMS=" + I(kL0HalfStrideBytes / 2) + ", M_STEP_A=" + I(bm / 16) + ", M_STEP_B=" + I(bn / 16) + ", K_STEP=" + I(bk / 16) + ";");
  cb.line("int32_t M_dim=arg_0, N_dim=arg_1, K_dim=arg_2, tm_cnt=(M_dim+BM-1)/BM, tn_cnt=(N_dim+BN-1)/BN, total_tiles=(K_dim>0)?(tm_cnt*tn_cnt):0, k_tiles=(K_dim+BK-1)/BK, bid=static_cast<int32_t>(block_idx), grid=static_cast<int32_t>(block_num);");
  if (contig) cb.line("int32_t t_base=total_tiles/grid, t_rem=total_tiles%grid, t_start=bid*t_base+(bid<t_rem?bid:t_rem), t_end=t_start+t_base+(bid<t_rem?1:0);");
  std::string tileFor = contig ? "for (int32_t tile=t_start; tile<t_end; ++tile, ++tile_step)" : "for (int32_t tile=bid; tile<total_tiles; tile+=grid, ++tile_step)";
  std::string cSlotExpr = (l0cSt == 2) ? "(tile_step&1)" : "0";
  std::string uSlotExpr = (ubSt == 2) ? "(tile_step&1)" : "0";

  cb.open("if ASC_IS_AIC");
  cb.line("__cbuf__ " + inTy + "* l1_base=(__cbuf__ " + inTy + "*)0; __ca__ " + inTy + "* l0a_base=(__ca__ " + inTy + "*)0; __cb__ " + inTy + "* l0b_base=(__cb__ " + inTy + "*)0; __cc__ float* l0c_base=(__cc__ float*)0;");
  cb.line("#pragma unroll\n    for (uint8_t s=0;s<L1_STAGES;++s) asc_sync_notify(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(s));");
  cb.line("for (uint8_t cs=0;cs<" + I(l0cSt) + ";++cs) asc_sync_notify(PIPE_FIX,PIPE_M,static_cast<event_t>(cs)); int32_t l1_step=0, l0_step=0, tile_step=0;");
  cb.open(tileFor);
  cb.line("int32_t tm=0, tn=0; phylon_swizzle_2d(tile,tm_cnt,tn_cnt,GM_SWIZ,tm,tn); uint8_t c_slot=static_cast<uint8_t>(" + cSlotExpr + "), u_slot=static_cast<uint8_t>(" + uSlotExpr + "); __cc__ float* l0c=l0c_base+static_cast<int32_t>(c_slot)*L0C_STAGE_ELEMS;");
  cb.line("int64_t m0=static_cast<int64_t>(tm)*BM, n0=static_cast<int64_t>(tn)*BN; uint16_t act_m=static_cast<uint16_t>((M_dim-m0<BM)?(M_dim-m0):BM), act_n=static_cast<uint16_t>((N_dim-n0<BN)?(N_dim-n0):BN);");
  cb.open("for (int32_t kt=0; kt<k_tiles; ++kt, ++l1_step)");
  if (contL0) {
    cb.line("uint8_t s=static_cast<uint8_t>(l1_step&(L1_STAGES-1)), l0s=static_cast<uint8_t>(l1_step&1);");
    cb.line("__cbuf__ " + inTy + "* l1_a=l1_base+static_cast<int32_t>(s)*L1_STAGE_ELEMS; __cbuf__ " + inTy + "* l1_b=l1_a+L1_A_ELEMS;");
    cb.line("__ca__ " + inTy + "* l0a=l0a_base+static_cast<int32_t>(l0s)*L0_HALF_ELEMS; __cb__ " + inTy + "* l0b=l0b_base+static_cast<int32_t>(l0s)*L0_HALF_ELEMS;");
    cb.line("int64_t k0=static_cast<int64_t>(kt)*BK; uint32_t act_k=static_cast<uint32_t>((K_dim-k0<BK)?(K_dim-k0):BK); asc_sync_wait(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(s));");
    cb.line("uint16_t mm_k=(act_k==static_cast<uint32_t>(BK))?static_cast<uint16_t>(BK):static_cast<uint16_t>((act_k+15u)&~15u); uint8_t cks=static_cast<uint8_t>(mm_k>>4);");
    cb.line("phylon_gm2l1_nd2nz(l1_a,buf_0+m0*static_cast<int64_t>(K_dim)+k0,act_m,act_k,static_cast<uint64_t>(K_dim)," + l2A + ",static_cast<uint16_t>(BM));");
    cb.line("phylon_gm2l1_nd2nz(l1_b,buf_1+k0*static_cast<int64_t>(N_dim)+n0,static_cast<uint16_t>(act_k),act_n,static_cast<uint64_t>(N_dim)," + l2B + ",mm_k);");
    emitPipeSync(cb, "PIPE_MTE2", "PIPE_MTE1", "s");
    cb.line("asc_lock(PIPE_MTE1,l0s,ASC_LOCK_BLOCK); asc_copy_l12l0a(l0a,l1_a,0,0,M_STEP_A,cks,M_STEP_A,M_STEP_A); asc_copy_l12l0b_transpose(l0b,l1_b,0,0,cks,M_STEP_B,static_cast<int16_t>(cks),M_STEP_B); asc_unlock(PIPE_MTE1,l0s,ASC_LOCK_BLOCK); asc_sync_notify(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(s));");
    cb.line("if (kt==0) asc_sync_wait(PIPE_FIX,PIPE_M,static_cast<event_t>(c_slot)); asc_lock(PIPE_M,l0s,ASC_LOCK_BLOCK);");
    if (disableUnitFlag) {
      cb.line("asc_mmad(l0c,l0a,l0b,static_cast<uint16_t>(BM),mm_k,static_cast<uint16_t>(BN),asc_unit_flag_mode::DISABLE,true,false,kt==0); asc_unlock(PIPE_M,l0s,ASC_LOCK_BLOCK);");
    } else {
      cb.line("asc_mmad(l0c,l0a,l0b,static_cast<uint16_t>(BM),mm_k,static_cast<uint16_t>(BN),(kt+1==k_tiles)?asc_unit_flag_mode::ENABLE_UPDATE:asc_unit_flag_mode::ENABLE_KEEP,true,false,kt==0); asc_unlock(PIPE_M,l0s,ASC_LOCK_BLOCK);");
    }
  } else {
    cb.line("uint8_t s=static_cast<uint8_t>(l1_step&(L1_STAGES-1)); __cbuf__ " + inTy + "* l1_a=l1_base+static_cast<int32_t>(s)*L1_STAGE_ELEMS; __cbuf__ " + inTy + "* l1_b=l1_a+L1_A_ELEMS;");
    cb.line("int64_t k0=static_cast<int64_t>(kt)*BK; uint32_t act_k=static_cast<uint32_t>((K_dim-k0<BK)?(K_dim-k0):BK); asc_sync_wait(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(s));");
    cb.line("uint16_t k_cube=(act_k==static_cast<uint32_t>(BK))?static_cast<uint16_t>(BK):static_cast<uint16_t>((act_k+15u)&~15u); int32_t k_sub_cnt=(static_cast<int32_t>(k_cube)+K_SUB-1)/K_SUB; int16_t k_cube_f=static_cast<int16_t>(k_cube>>4);");
    cb.line("phylon_gm2l1_nd2nz(l1_a,buf_0+m0*static_cast<int64_t>(K_dim)+k0,act_m,act_k,static_cast<uint64_t>(K_dim)," + l2A + ",static_cast<uint16_t>(BM));");
    cb.line("phylon_gm2l1_nd2nz(l1_b,buf_1+k0*static_cast<int64_t>(N_dim)+n0,static_cast<uint16_t>(act_k),act_n,static_cast<uint64_t>(N_dim)," + l2B + ",k_cube);");
    emitPipeSync(cb, "PIPE_MTE2", "PIPE_MTE1", "s");
    cb.open("for (int32_t sk=0; sk<k_sub_cnt; ++sk, ++l0_step)");
    cb.line("uint8_t l0s=static_cast<uint8_t>(l0_step&1); int32_t sk_off=sk*K_SUB; uint16_t sk_k=(static_cast<int32_t>(k_cube)-sk_off<K_SUB)?static_cast<uint16_t>(static_cast<int32_t>(k_cube)-sk_off):static_cast<uint16_t>(K_SUB); uint8_t sk_step=static_cast<uint8_t>(sk_k>>4); uint16_t k_frac=static_cast<uint16_t>(sk*(K_SUB>>4));");
    cb.line("__ca__ " + inTy + "* l0a=l0a_base+static_cast<int32_t>(l0s)*L0_HALF_ELEMS; __cb__ " + inTy + "* l0b=l0b_base+static_cast<int32_t>(l0s)*L0_HALF_ELEMS;");
    cb.line("asc_lock(PIPE_MTE1,l0s,ASC_LOCK_BLOCK); asc_copy_l12l0a(l0a,l1_a,0,k_frac,M_STEP_A,sk_step,M_STEP_A,M_STEP_A); asc_copy_l12l0b_transpose(l0b,l1_b,k_frac,0,sk_step,M_STEP_B,k_cube_f,M_STEP_B); asc_unlock(PIPE_MTE1,l0s,ASC_LOCK_BLOCK); if (sk+1==k_sub_cnt) asc_sync_notify(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(s));");
    cb.line("if (kt==0&&sk==0) asc_sync_wait(PIPE_FIX,PIPE_M,static_cast<event_t>(c_slot)); asc_lock(PIPE_M,l0s,ASC_LOCK_BLOCK);");
    if (disableUnitFlag) {
      cb.line("asc_mmad(l0c,l0a,l0b,static_cast<uint16_t>(BM),sk_k,static_cast<uint16_t>(BN),asc_unit_flag_mode::DISABLE,true,false,kt==0&&sk==0); asc_unlock(PIPE_M,l0s,ASC_LOCK_BLOCK);");
    } else {
      cb.line("asc_unit_flag_mode uf=(kt+1==k_tiles&&sk+1==k_sub_cnt)?asc_unit_flag_mode::ENABLE_UPDATE:asc_unit_flag_mode::ENABLE_KEEP; asc_mmad(l0c,l0a,l0b,static_cast<uint16_t>(BM),sk_k,static_cast<uint16_t>(BN),uf,true,false,kt==0&&sk==0); asc_unlock(PIPE_M,l0s,ASC_LOCK_BLOCK);");
    }
    cb.close();
  }
  cb.close();
  if (disableUnitFlag) emitPipeSync(cb, "PIPE_M", "PIPE_FIX", "c_slot");
  cb.line("phylon_aic_wait_both(PIPE_FIX,4ull+u_slot); phylon_l0c2ub_f32((__ubuf__ float*)(static_cast<int32_t>(u_slot)*" + I(ubInB) + "),l0c,static_cast<uint16_t>(BM),static_cast<uint16_t>(BN),static_cast<uint32_t>(BN),static_cast<uint16_t>(BM),asc_dual_dst_mode::DUAL_DST_SPLIT_M," + std::string(disableUnitFlag ? "asc_unit_flag_mode::DISABLE" : "asc_unit_flag_mode::ENABLE_UPDATE") + ",true);");
  cb.line("phylon_aic_signal_both(PIPE_FIX,u_slot); asc_sync_notify(PIPE_FIX,PIPE_M,static_cast<event_t>(c_slot));");
  cb.close();
  cb.line("#pragma unroll\n    for (uint8_t s=0;s<L1_STAGES;++s) asc_sync_wait(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(s));");
  for (int64_t u = 0; u < ubSt; ++u) cb.line("phylon_aic_wait_both(PIPE_FIX," + I(4 + u) + "ull);");
  cb.line("for (uint8_t cs=0;cs<" + I(l0cSt) + ";++cs) asc_sync_wait(PIPE_FIX,PIPE_M,static_cast<event_t>(cs));");
  cb.close();

  cb.open("if ASC_IS_AIV");
  cb.line("int32_t sid=static_cast<int32_t>(asc_get_sub_block_id()), last_tn=-1, tile_step=0; __ubuf__ float* ub_bias_f32=(__ubuf__ float*)" + I(ubBiasF32) + ";");
  for (int64_t u = 0; u < ubSt; ++u) cb.line("phylon_intra_arrive(PIPE_V," + I(4 + u) + "ull);");
  if (hasBias) {
    cb.line("constexpr int32_t MAX_PRELOAD_N=" + I(maxPN) + "; __ubuf__ " + inTy + "* ub_bias_raw=(__ubuf__ " + inTy + "*)" + I(ubBiasRaw) + "; bool preload_all=" + std::string(disableBiasHoist ? "false" : "(N_dim<=MAX_PRELOAD_N)") + ";");
    if (!disableBiasHoist) {
      cb.open("if (preload_all)");
      cb.line("asc_copy_gm2ub_align((__ubuf__ uint8_t*)ub_bias_raw,(__gm__ uint8_t*)buf_2,static_cast<uint32_t>(N_dim*2));");
      emitPipeSync(cb, "PIPE_MTE2", "PIPE_V", "2");
      if (!useSimt) cb.line("asc_vf_call<" + vfBias + ">(ub_bias_f32,ub_bias_raw,((N_dim+63)/64)*64); asc_sync_pipe(PIPE_V);");
      cb.close();
    }
    cb.line("asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(2));");
  }
  cb.line("for (uint8_t bs=0;bs<" + I(ubSt) + ";++bs) asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(bs));");
  cb.open(tileFor);
  cb.line("int32_t tm=0, tn=0; phylon_swizzle_2d(tile,tm_cnt,tn_cnt,GM_SWIZ,tm,tn); uint8_t slot=static_cast<uint8_t>(" + uSlotExpr + "); int64_t m0=static_cast<int64_t>(tm)*BM, n0=static_cast<int64_t>(tn)*BN;");
  cb.line("int32_t act_m=(M_dim-m0<BM)?static_cast<int32_t>(M_dim-m0):BM, act_n=(N_dim-n0<BN)?static_cast<int32_t>(N_dim-n0):BN;");
  cb.line("__ubuf__ float* ub_in=(__ubuf__ float*)(static_cast<int32_t>(slot)*" + I(ubInB) + "); __ubuf__ " + inTy + "* ub_out=(__ubuf__ " + inTy + "*)(" + I(ubSt * ubInB) + "+static_cast<int32_t>(slot)*" + I(ubOutB) + ");");
  if (hasBias) {
    if (useSimt && hasBias && !disableBiasHoist) cb.line("bool bias_loaded=false;");
    cb.open(disableBiasHoist ? "if (true)" : "if (!preload_all && tn!=last_tn)");
    cb.line("asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(2)); asc_copy_gm2ub_align((__ubuf__ uint8_t*)ub_bias_raw,(__gm__ uint8_t*)(buf_2+n0),static_cast<uint32_t>(act_n*2));");
    emitPipeSync(cb, "PIPE_MTE2", "PIPE_V", "2");
    if (!useSimt) {
      cb.line("asc_vf_call<" + vfBias + ">(ub_bias_f32,ub_bias_raw,BN); asc_sync_pipe(PIPE_V);");
      cb.line("asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(2)); last_tn=tn;");
    } else {
      cb.line(disableBiasHoist ? "last_tn=tn;" : "last_tn=tn; bias_loaded=true;");
    }
    cb.close();
  }
  cb.line("phylon_intra_wait(PIPE_V,slot); asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(slot));");
  if (useSimt) {
    cb.line("asc_vf_call<" + vfEp + ">(cce::dim3(128),ub_out,ub_in," + std::string(hasBias ? "(preload_all?(ub_bias_raw+n0):ub_bias_raw)" : "(__ubuf__ " + inTy + "*)0") + "); phylon_intra_arrive(PIPE_V,4ull+slot);");
    if (hasBias) cb.line(disableBiasHoist ? "asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(2));" : "if (bias_loaded) asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(2));");
  } else {
    cb.line("asc_vf_call<" + vfEp + ">(ub_out,ub_in," + std::string(hasBias ? "(preload_all?(ub_bias_f32+n0):ub_bias_f32)" : "ub_bias_f32") + "); phylon_intra_arrive(PIPE_V,4ull+slot);");
  }
  emitPipeSync(cb, "PIPE_V", "PIPE_MTE3", "slot");
  cb.line("int32_t sid_rem=act_m-sid*HALF_M, sid_rows=(sid_rem<=0)?0:((sid_rem<HALF_M)?sid_rem:HALF_M);");
  cb.line("if (sid_rows>0) asc_copy_ub2gm_align((__gm__ uint8_t*)(" + pOut + "+(m0+static_cast<int64_t>(sid*HALF_M))*static_cast<int64_t>(N_dim)+n0),(__ubuf__ uint8_t*)ub_out,static_cast<uint32_t>(sid_rows),static_cast<uint32_t>(act_n*2),asc_store_l2_cache_mode::NOTALLOC_CLEAN,static_cast<uint64_t>(N_dim)*2,static_cast<uint32_t>(BN*2));");
  cb.line("asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(slot));");
  cb.close();
  cb.line("for (uint8_t bs=0;bs<" + I(ubSt) + ";++bs) asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(bs));");
  if (hasBias) cb.line("asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(2));");
  cb.close(); cb.close();
  return finishCube(cb, fnName, "mix", "SinglePassMix", useSimt ? "simt" : "simd", dtype, bm, bn, bk, l1St * l1StB, getI64(sram, "l0a_bytes"), getI64(sram, "l0b_bytes"), l0cSt * l0c1, ubTot, ubCeil, dynUb,
                    "gemm_epilogue", "asc950_mix_gemm_" + I(bm) + "x" + I(bn) + "_" + actKind,
                    "emit_mix_gemm_" + I(bm) + "x" + I(bn) + "_l1x" + I(l1St) + "_l0cx" + I(l0cSt) + "_ubx" + I(ubSt) + (useSimt ? "_simt_" : "_simd_") + actKind,
                    "emitted M3.1 high-AI GEMM+Epilogue (L1x8, continuous L0, unit_flag, preloaded bias, PK_B32)",
                    "{\"skeleton\":\"SinglePassMix\",\"bm\":" + I(bm) + ",\"l1_stages\":" + I(l1St) + ",\"l0c_stages\":" + I(l0cSt) + ",\"ub_stages\":" + I(ubSt) + ",\"unit_flag\":" + (disableUnitFlag ? "false" : "true") + ",\"epilogue_mode\":\"" + (useSimt ? "simt" : "simd") + "\",\"bias_hoist\":" + (disableBiasHoist ? "false" : "true") + ",\"l2_swizzle_m\":" + I(l2Sw) + ",\"used_ub_bytes\":" + I(ubTot) + "}", l1St, l0cSt);
}

// Silicon Law #15: High-AI Grouped MoE Emitter (BM=256, BN=128 Dual-Dot SwiGLU / BN=256 Down, BK=128 L1x4, 2x32KiB L0, K_SUB=64).
EmitterResult emitMoeGroupedKernel(func::FuncOp fn, DictionaryAttr rplan, DictionaryAttr sram, DictionaryAttr cplan) {
  std::string fnName = sanitizeIdent(fn.getSymName()); auto params = collectParams(fn);
  bool siblingDual = getBool(rplan, "sibling_dual_dot");
  std::string dtype = getStr(rplan, "dtype", "bf16_f32").str(), inTy = getStr(cplan, "c_type", "bfloat16_t").str();
  bool isF16 = (inTy == "half"); std::string store16 = isF16 ? "phylon_store_f16" : "phylon_store_bf16";
  int64_t bm = getI64(sram, "bm", 256), bn = getI64(sram, "bn", siblingDual ? 128 : 256), bk = getI64(sram, "bk", 128), kSub = getI64(sram, "k_sub", std::min<int64_t>(bk, 64)), l1St = getI64(sram, "l1_stages", 4), numE = 8;
  if (auto go = fn->getAttrOfType<DictionaryAttr>("tenon.grouped_offsets")) numE = getI64(go, "num_experts", numE);
  if (auto cs = fn->getAttrOfType<DictionaryAttr>("tenon.constexprs")) numE = getI64(cs, "NUM_EXPERTS", numE);

  int outIdx = findOutputParamIdx(fn, params), offIdx = -1; llvm::SmallVector<int> inM; llvm::SmallVector<std::string> sc;
  for (int i = 0; i < static_cast<int>(params.size()); ++i) {
    if (!params[i].isMemref) { sc.push_back(params[i].name); continue; }
    if (i == outIdx) continue;
    if (params[i].cType == "int32_t" || params[i].cType == "int64_t") offIdx = i; else inM.push_back(i);
  }
  std::string pX = !inM.empty() ? params[inM[0]].name : "buf_0", pW0 = inM.size() >= 2 ? params[inM[1]].name : "buf_1";
  bool packedW13 = siblingDual && (inM.size() == 2), hasScale = !siblingDual && (inM.size() >= 3);
  std::string pW1 = (siblingDual && inM.size() >= 3) ? params[inM[2]].name : pW0;
  std::string pWSc = hasScale ? params[inM[2]].name : "", wScTy = hasScale ? params[inM[2]].cType : "float";
  std::string pOut = (outIdx >= 0) ? params[outIdx].name : "buf_3", pOff = (offIdx >= 0) ? params[offIdx].name : "buf_4";
  std::string sK = !sc.empty() ? sc[0] : "arg_0", sN = sc.size() >= 2 ? sc[1] : "arg_1";
  int64_t l1X = bm * bk * 2, l1W = bk * bn * 2, l1StB = l1X + (siblingDual ? 2 : 1) * l1W;
  bool isPureCube = !siblingDual && !hasScale;

  AscCodeBuilder cb;
  cb.line("// Generated by Tenon MLIR 18.1.8 Ascend 950DT (dav-3510) AscCubeAndMixEmitter [M3.2 Law #15 MoE]");
  emitDav3510CubeHelpers(cb, !isPureCube, !isPureCube && !isF16, !isPureCube && isF16);
  std::string vfName = fnName + "_moe_vf";
  if (siblingDual) {
    cb.line("__simd_vf__ inline void " + vfName + "(__ubuf__ " + inTy + "* ub_out, __ubuf__ float* ub_gate, __ubuf__ float* ub_up, int32_t total_elems) {\n"
            "  uint32_t m64=64u; vector_bool mask=asc_update_mask_b32(m64); vector_float vz=asc_duplicate_scalar(0.0f);\n"
            "  for (int32_t i=0; i<total_elems; i+=256) {\n    #pragma unroll\n"
            "    for (int32_t u=0; u<4; ++u) { int32_t off=i+u*64; vector_float g=asc_loadalign(ub_gate+off), up=asc_loadalign(ub_up+off);\n"
            "      " + store16 + "(ub_out+off, asc_mul(asc_div(g, asc_add_scalar(asc_exp(asc_sub(vz,g,mask),mask),1.0f,mask), mask), up, mask), mask); } }\n}\n");
  } else if (hasScale) {
    cb.line("__simd_vf__ inline void " + vfName + "(__ubuf__ " + inTy + "* ub_out, __ubuf__ float* ub_in, __ubuf__ float* ub_w, int32_t rows, int32_t cols) {\n"
            "  uint32_t m64=64u; vector_bool mask=asc_update_mask_b32(m64);\n"
            "  for (int32_t r=0; r<rows; ++r) { float rw=ub_w[r]; __ubuf__ float* ri=ub_in+r*cols; __ubuf__ " + inTy + "* ro=ub_out+r*cols;\n"
            "    for (int32_t c=0; c<cols; c+=64) " + store16 + "(ro+c, asc_mul_scalar(asc_loadalign(ri+c), rw, mask), mask); }\n}\n");
  }

  auto emitSched = [&](const std::function<void()> &body) {
    cb.line("int32_t m_start[64], m_len[64], tid=0, global_rot=0, group_m=(E_NUM<=16)?8:4;");
    cb.open("for (int32_t e=0; e<E_NUM; ++e)");
    cb.line("int32_t es=static_cast<int32_t>(" + pOff + "[e]), ee=static_cast<int32_t>(" + pOff + "[e+1]), cnt=ee-es; if (cnt<=0) continue; int32_t nt_m=(cnt+BM-1)/BM;");
    cb.open("for (int32_t blk0=0; blk0<nt_m; blk0+=64)");
    cb.line("int32_t blk_nt=(nt_m-blk0<64)?(nt_m-blk0):64, blk_es=es+blk0*BM, blk_ee=(blk0+blk_nt==nt_m)?ee:(blk_es+blk_nt*BM), cur_r=blk_es;");
    cb.line("for (int32_t lt=0; lt<blk_nt; ++lt) { int32_t rem=blk_ee-cur_r, rt=blk_nt-lt, am=rem; if (rt>1) { int32_t id=(((rem+rt-1)/rt)+31)&~31; if (id>BM) id=BM; int32_t mn=rem-(rt-1)*BM, mx=rem-(rt-1); if (id<mn) id=BM; if (id>mx) id=mx; am=id; } m_start[lt]=cur_r; m_len[lt]=am; cur_r+=am; }");
    cb.open("for (int32_t m0=0; m0<blk_nt; m0+=group_m)");
    cb.line("int32_t gm_cur=(m0+group_m<=blk_nt)?group_m:(blk_nt-m0), rot=global_rot%gm_cur;");
    cb.open("for (int32_t tn=0; tn<tiles_n; ++tn)");
    cb.line("int32_t dm=rot; if (++rot>=gm_cur) rot=0;");
    cb.open("for (int32_t ss=0; ss<gm_cur; ++ss)");
    cb.line("int32_t lt=m0+dm; if (++dm>=gm_cur) dm=0; int32_t my_tid=tid++; if ((my_tid%grid)!=bid) continue;");
    cb.line("int32_t row_off=m_start[lt], actual_m=m_len[lt], n_off=tn*BN, rem_n=N_dim-n_off, bn_cur=(rem_n<BN)?rem_n:BN, n_cube=(bn_cur+15)&~15; uint8_t n_step_b=static_cast<uint8_t>(n_cube>>4);");
    body();
    cb.close(); cb.close(); cb.line("global_rot += 7;"); cb.close(); cb.close(); cb.close();
  };

  cb.open(buildEntrySig(isPureCube ? "__cube__" : "__mix__(1, 2)", fnName, params, false, inTy, "float"));
  cb.line("asc_init(); constexpr int32_t BM=" + I(bm) + ", BN=" + I(bn) + ", BK=" + I(bk) + ", K_SUB=" + I(kSub) + ", E_NUM=" + I(numE) + ", L1_STAGES=" + I(l1St) + ", L1_X_ELEMS=" + I(l1X / 2) + ", L1_W_ELEMS=" + I(l1W / 2) + ", L1_STAGE_ELEMS=" + I(l1StB / 2) + ", L0B_SUB_ELEMS=" + I(bn * kSub) + ", L0_HALF_ELEMS=16384;");
  cb.line("int32_t K_dim=" + sK + ", N_dim=" + sN + ", num_k=(K_dim+BK-1)/BK, tiles_n=(N_dim+BN-1)/BN, bid=static_cast<int32_t>(block_idx), grid=static_cast<int32_t>(block_num), w_stride_n=" + std::string(packedW13 ? "(2*N_dim)" : "N_dim") + ";");
  cb.line("int64_t w_stride_e=static_cast<int64_t>(K_dim)*static_cast<int64_t>(w_stride_n);");

  if (!isPureCube) cb.open("if ASC_IS_AIC");
  cb.line("__cbuf__ " + inTy + "* l1_base=(__cbuf__ " + inTy + "*)0; __ca__ " + inTy + "* l0a_base=(__ca__ " + inTy + "*)0; __cb__ " + inTy + "* l0b_base=(__cb__ " + inTy + "*)0; __cc__ float* l0c_0=(__cc__ float*)0;");
  if (siblingDual) cb.line("__cc__ float* l0c_1=l0c_0+" + I(bm * bn) + ";");
  cb.line("#pragma unroll\n  for (uint8_t s=0;s<L1_STAGES;++s) asc_sync_notify(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(s)); asc_sync_notify(PIPE_FIX,PIPE_M,static_cast<event_t>(0)); int32_t l1_step=0, l0_step=0;");
  emitSched([&]() {
    cb.line(std::string("int32_t m_cube=(actual_m+") + (isPureCube ? "15)&~15;" : "31)&~31;") + " uint8_t m_step_a=static_cast<uint8_t>(m_cube>>4);");
    cb.line("asc_load_l2_cache_mode w_l2=(nt_m>1)?asc_load_l2_cache_mode::NORMAL_LAST_VICTIM:asc_load_l2_cache_mode::NOTALLOC_KEEP;");
    cb.line("__gm__ " + inTy + "* x_gm=" + pX + "+static_cast<int64_t>(row_off)*K_dim; __gm__ " + inTy + "* w0_gm=" + pW0 + "+static_cast<int64_t>(e)*w_stride_e+n_off;");
    if (siblingDual) cb.line("__gm__ " + inTy + "* w1_gm=" + (packedW13 ? "(w0_gm+N_dim)" : (pW1 + "+static_cast<int64_t>(e)*w_stride_e+n_off")) + ";");
    cb.open("for (int32_t kt=0; kt<num_k; ++kt, ++l1_step)");
    cb.line("uint8_t s=static_cast<uint8_t>(l1_step&(L1_STAGES-1));");
    cb.line("__cbuf__ " + inTy + "* l1_x=l1_base+static_cast<int32_t>(s)*L1_STAGE_ELEMS; __cbuf__ " + inTy + "* l1_w0=l1_x+L1_X_ELEMS;" + (siblingDual ? (" __cbuf__ " + inTy + "* l1_w1=l1_w0+L1_W_ELEMS;") : ""));
    cb.line("int64_t k0=static_cast<int64_t>(kt)*BK; uint32_t act_k=static_cast<uint32_t>((K_dim-k0<BK)?(K_dim-k0):BK); uint16_t k_cube=(act_k==BK)?static_cast<uint16_t>(BK):static_cast<uint16_t>((act_k+15u)&~15u); int32_t k_sub_cnt=(static_cast<int32_t>(k_cube)+K_SUB-1)/K_SUB; int16_t k_cube_f=static_cast<int16_t>(k_cube>>4);");
    cb.line("asc_sync_wait(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(s)); phylon_gm2l1_nd2nz(l1_x,x_gm+k0,static_cast<uint16_t>(actual_m),act_k,static_cast<uint64_t>(K_dim),asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,static_cast<uint16_t>(m_cube));");
    cb.line("phylon_gm2l1_nd2nz(l1_w0,w0_gm+k0*static_cast<int64_t>(w_stride_n),static_cast<uint16_t>(act_k),static_cast<uint16_t>(bn_cur),static_cast<uint64_t>(w_stride_n),w_l2,k_cube);");
    if (siblingDual) cb.line("phylon_gm2l1_nd2nz(l1_w1,w1_gm+k0*static_cast<int64_t>(w_stride_n),static_cast<uint16_t>(act_k),static_cast<uint16_t>(bn_cur),static_cast<uint64_t>(w_stride_n),w_l2,k_cube);");
    emitPipeSync(cb, "PIPE_MTE2", "PIPE_MTE1", "s");
    cb.open("for (int32_t sk=0; sk<k_sub_cnt; ++sk, ++l0_step)");
    cb.line("uint8_t l0s=static_cast<uint8_t>(l0_step&1); int32_t sk_off=sk*K_SUB; uint16_t sk_k=(static_cast<int32_t>(k_cube)-sk_off<K_SUB)?static_cast<uint16_t>(static_cast<int32_t>(k_cube)-sk_off):static_cast<uint16_t>(K_SUB); uint8_t sk_step=static_cast<uint8_t>(sk_k>>4); uint16_t k_frac=static_cast<uint16_t>(sk*(K_SUB>>4));");
    cb.line("__ca__ " + inTy + "* l0a=l0a_base+static_cast<int32_t>(l0s)*L0_HALF_ELEMS; __cb__ " + inTy + "* l0b0=l0b_base+static_cast<int32_t>(l0s)*L0_HALF_ELEMS;" + (siblingDual ? (" __cb__ " + inTy + "* l0b1=l0b0+L0B_SUB_ELEMS;") : ""));
    cb.line("asc_lock(PIPE_MTE1,l0s,ASC_LOCK_BLOCK); asc_copy_l12l0a(l0a,l1_x,0,k_frac,m_step_a,sk_step,m_step_a,m_step_a); asc_copy_l12l0b_transpose(l0b0,l1_w0,k_frac,0,sk_step,n_step_b,k_cube_f,n_step_b);");
    if (siblingDual) cb.line("asc_copy_l12l0b_transpose(l0b1,l1_w1,k_frac,0,sk_step,n_step_b,k_cube_f,n_step_b);");
    cb.line("asc_unlock(PIPE_MTE1,l0s,ASC_LOCK_BLOCK); if (sk+1==k_sub_cnt) asc_sync_notify(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(s)); if (kt==0&&sk==0) asc_sync_wait(PIPE_FIX,PIPE_M,static_cast<event_t>(0));");
    cb.line("asc_unit_flag_mode uf=(kt+1==num_k&&sk+1==k_sub_cnt)?asc_unit_flag_mode::ENABLE_UPDATE:asc_unit_flag_mode::ENABLE_KEEP; asc_lock(PIPE_M,l0s,ASC_LOCK_BLOCK);");
    cb.line("asc_mmad(l0c_0,l0a,l0b0,static_cast<uint16_t>(m_cube),sk_k,static_cast<uint16_t>(n_cube),uf,true,false,kt==0&&sk==0);");
    if (siblingDual) cb.line("asc_mmad(l0c_1,l0a,l0b1,static_cast<uint16_t>(m_cube),sk_k,static_cast<uint16_t>(n_cube),uf,true,false,kt==0&&sk==0);");
    cb.line("asc_unlock(PIPE_M,l0s,ASC_LOCK_BLOCK);");
    cb.close();
    cb.close();
    if (isPureCube) {
      cb.line("asc_set_l0c_copy_nz_para(1,0,0); asc_copy_l0c2gm(" + pOut + "+static_cast<int64_t>(row_off)*N_dim+n_off,l0c_0,static_cast<uint16_t>(bn_cur),static_cast<uint16_t>(actual_m),static_cast<uint32_t>(N_dim),static_cast<uint16_t>(m_cube),asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,asc_unit_flag_mode::ENABLE_UPDATE," + quantModeForOut(inTy) + ",asc_relu_pre_mode::NONE,false,true,false,false); asc_sync_notify(PIPE_FIX,PIPE_M,static_cast<event_t>(0));");
    } else {
      cb.line("phylon_aic_wait_both(PIPE_FIX,0ull); phylon_l0c2ub_f32((__ubuf__ float*)0,l0c_0,static_cast<uint16_t>(m_cube),static_cast<uint16_t>(n_cube),static_cast<uint32_t>(n_cube),static_cast<uint16_t>(m_cube),asc_dual_dst_mode::DUAL_DST_SPLIT_M,asc_unit_flag_mode::ENABLE_UPDATE,true);");
      if (siblingDual) cb.line("phylon_l0c2ub_f32((__ubuf__ float*)65536,l0c_1,static_cast<uint16_t>(m_cube),static_cast<uint16_t>(n_cube),static_cast<uint32_t>(n_cube),static_cast<uint16_t>(m_cube),asc_dual_dst_mode::DUAL_DST_SPLIT_M,asc_unit_flag_mode::ENABLE_UPDATE,true);");
      cb.line("phylon_aic_signal_both(PIPE_FIX,2ull); asc_sync_notify(PIPE_FIX,PIPE_M,static_cast<event_t>(0));");
    }
  });
  cb.line("#pragma unroll\n  for (uint8_t s=0;s<L1_STAGES;++s) asc_sync_wait(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(s));");
  if (!isPureCube) cb.line("phylon_aic_wait_both(PIPE_FIX,0ull);");
  cb.line("asc_sync_wait(PIPE_FIX,PIPE_M,static_cast<event_t>(0));");
  if (!isPureCube) {
    cb.close(); cb.open("if ASC_IS_AIV");
    cb.line("int32_t sid=static_cast<int32_t>(asc_get_sub_block_id()), tile_step=0; phylon_intra_arrive(PIPE_V,0ull);");
    cb.line(siblingDual ? "asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(0)); asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(1));"
                        : "asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(0)); asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(2));");
    emitSched([&]() {
      cb.line("int32_t m_cube=(actual_m+31)&~31, half_m=m_cube>>1, sid_rem=actual_m-sid*half_m, sid_rows=(sid_rem>0)?((sid_rem<half_m)?sid_rem:half_m):0;");
      if (siblingDual) {
        cb.line("uint8_t slot=static_cast<uint8_t>(tile_step&1); ++tile_step; __ubuf__ " + inTy + "* ub_out=(__ubuf__ " + inTy + "*)(131072+static_cast<int32_t>(slot)*32768);");
        cb.line("phylon_intra_wait(PIPE_V,2ull); asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(slot)); asc_vf_call<" + vfName + ">(ub_out,(__ubuf__ float*)0,(__ubuf__ float*)65536,half_m*n_cube); phylon_intra_arrive(PIPE_V,0ull);");
        emitPipeSync(cb, "PIPE_V", "PIPE_MTE3", "slot");
        cb.line("if (sid_rows>0) asc_copy_ub2gm_align((__gm__ uint8_t*)(" + pOut + "+static_cast<int64_t>(row_off+sid*half_m)*N_dim+n_off),(__ubuf__ uint8_t*)ub_out,static_cast<uint32_t>(sid_rows),static_cast<uint32_t>(bn_cur*2),asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,static_cast<uint64_t>(N_dim)*2,static_cast<uint32_t>(n_cube*2)); asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(slot));");
      } else {
        cb.line("__ubuf__ " + inTy + "* ub_out=(__ubuf__ " + inTy + "*)131072; __ubuf__ float* ub_w=(__ubuf__ float*)196608; asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(2));");
        cb.line("if (sid_rows>0) { asc_copy_gm2ub_align((__ubuf__ uint8_t*)ub_w,(__gm__ uint8_t*)(" + pWSc + "+static_cast<int64_t>(row_off)+static_cast<int64_t>(sid)*half_m),static_cast<uint32_t>(sid_rows*" + std::string(wScTy == "float" ? "4" : "2") + ")); asc_sync_notify(PIPE_MTE2,PIPE_S,static_cast<event_t>(2)); asc_sync_wait(PIPE_MTE2,PIPE_S,static_cast<event_t>(2)); asc_sync_notify(PIPE_MTE2,PIPE_V,static_cast<event_t>(2)); asc_sync_wait(PIPE_MTE2,PIPE_V,static_cast<event_t>(2)); }");
        cb.line("phylon_intra_wait(PIPE_V,2ull); asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(0)); if (sid_rows>0) asc_vf_call<" + vfName + ">(ub_out,(__ubuf__ float*)0,ub_w,sid_rows,n_cube); asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(2)); phylon_intra_arrive(PIPE_V,0ull);");
        emitPipeSync(cb, "PIPE_V", "PIPE_MTE3", "0");
        cb.line("if (sid_rows>0) asc_copy_ub2gm_align((__gm__ uint8_t*)(" + pOut + "+static_cast<int64_t>(row_off+sid*half_m)*N_dim+n_off),(__ubuf__ uint8_t*)ub_out,static_cast<uint32_t>(sid_rows),static_cast<uint32_t>(bn_cur*2),asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,static_cast<uint64_t>(N_dim)*2,static_cast<uint32_t>(n_cube*2)); asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(0));");
      }
    });
    cb.line(siblingDual ? "asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(0)); asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(1));"
                        : "asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(0)); asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(2));");
    cb.close();
  }
  cb.close();
  int64_t ubUsed = isPureCube ? 0 : (siblingDual ? 196608 : 197632);
  return finishCube(cb, fnName, isPureCube ? "cube" : "mix", isPureCube ? "PureCube" : "SinglePassMix", isPureCube ? "none" : "simd", dtype, bm, bn, bk,
                    l1St * l1StB, 32768, 32768, 262144, ubUsed, kUbSimdCeilingBytes, 0, "fused_moe",
                    siblingDual ? "asc950_moe_dual_dot_swiglu_l1x4" : (isPureCube ? "asc950_moe_down_cube_l1x4" : "asc950_moe_down_scale_l1x4"),
                    "emit_moe_law15_" + I(bm) + "x" + I(bn) + "_k" + I(bk) + "_l1x" + I(l1St),
                    "emitted M3.2 Silicon Law #15 grouped MoE (balanced M-split, cyclic dm, BK=128 L1x4, 2x32KiB L0, unit_flag, adaptive L2)",
                    "{\"skeleton\":\"" + std::string(isPureCube ? "PureCube" : "SinglePassMix") + "\",\"sibling_dual_dot\":" + (siblingDual ? "true" : "false") + ",\"bm\":" + I(bm) + ",\"bn\":" + I(bn) + ",\"bk\":" + I(bk) + ",\"l1_stages\":" + I(l1St) + "}");
}

// Skeleton 2B: General SinglePassMix (fallback for NHWC Conv2D / SIMT / non-DB epilogue)
EmitterResult emitSinglePassMix(func::FuncOp fn, DictionaryAttr rplan, DictionaryAttr sram, DictionaryAttr cplan, DictionaryAttr l2sched) {
  bool siblingDual = getBool(rplan, "sibling_dual_dot"), hasConv = getBool(rplan, "has_conv_map"), preDotUb = getBool(rplan, "pre_dot_ub_gather");
  if (!siblingDual && !hasConv && !preDotUb && getI64(sram, "l1_stages", 1) >= 2 && (getStr(rplan, "epilogue_vector_mode", "simd") == "simd" || fn->hasAttr("ascend950.ablation_opts")))
    return emitGemmMixDb(fn, rplan, sram, cplan, l2sched);

  std::string fnName = sanitizeIdent(fn.getSymName()); auto params = collectParams(fn);
  int64_t bm = getI64(sram, "bm", 128), bn = getI64(sram, "bn", 128), bk = getI64(sram, "bk", 64), kSub = getI64(sram, "k_sub", std::min<int64_t>(bk, 64)), halfM = std::max<int64_t>(16, bm / 2);
  bool hasBias = getBool(rplan, "has_bias");
  std::string actKind = getStr(rplan, "act_kind", "none").str(), dualMode = getStr(rplan, "dual_dst_mode", "DUAL_DST_SPLIT_M").str();
  std::string epMode = getStr(rplan, "epilogue_vector_mode", "simd").str(), inTy = getStr(cplan, "c_type", "bfloat16_t").str(), dtype = getStr(rplan, "dtype", "bf16_f32").str();
  int64_t inB = (dtype == "f32_f32") ? 4 : 2; bool useSimt = (epMode == "simt"), isF16 = (inTy == "half");
  auto convAttr = fn->getAttrOfType<DictionaryAttr>("tenon.implicit_conv_map");
  int64_t ubInB = alignUpBytes(halfM * bn * 4, kUbAlignBytes), ubOutB = alignUpBytes(halfM * bn * inB, kUbAlignBytes);
  int64_t ubBiasB = hasBias ? alignUpBytes(bn * 4, kUbAlignBytes) : 0, ubGatherB = preDotUb ? alignUpBytes(bm * bk * inB, kUbAlignBytes) : 0;
  int64_t ubTot = ubInB * (siblingDual ? 2 : 1) + ubOutB + ubBiasB + ubGatherB, ubCeil = useSimt ? kUbSimtCeilingBytes : kUbSimdCeilingBytes;
  int64_t dynUb = (useSimt && ubTot > kUbSimtDefaultShmemBytes) ? alignUpBytes(ubTot, kUbAlignBytes) : 0;

  AscCodeBuilder cb;
  cb.line("// Generated by Tenon MLIR 18.1.8 Ascend 950DT (dav-3510) AscCubeAndMixEmitter [SinglePassMix]");
  if (useSimt) cb.line("#include \"simt_api/asc_simt.h\"");
  emitDav3510CubeHelpers(cb, true, !useSimt && !isF16, !useSimt && isF16);

  std::string vfName = fnName + "_ep_vf";
  if (!useSimt) {
    cb.open("__simd_vf__ inline void " + vfName + "(__ubuf__ float* u_a, __ubuf__ float* u_b, __ubuf__ float* u_bias, __ubuf__ " + inTy + "* u_out, int32_t rows, int32_t cols)");
    cb.line("vector_float vr0, vr1, vr2; for (int32_t r=0;r<rows;++r) for (int32_t c=0;c<cols;c+=64) { uint32_t rem=static_cast<uint32_t>((cols-c)<64?(cols-c):64); vector_bool mask=asc_update_mask_b32(rem); vr0=asc_loadalign(u_a+r*cols+c);");
    if (siblingDual && actKind == "swiglu") cb.line("  vr1=asc_loadalign(u_b+r*cols+c); asc_neg(vr2,vr0,mask); asc_exp(vr2,vr2,mask); asc_add_scalar(vr2,vr2,1.0f,mask); asc_div(vr2,vr0,vr2,mask); asc_mul(vr0,vr2,vr1,mask);");
    else { if (hasBias) cb.line("  vr1=asc_loadalign(u_bias+c); asc_add(vr0,vr0,vr1,mask);"); if (actKind == "relu") cb.line("  asc_relu(vr0,vr0,mask);"); }
    cb.line("  " + std::string(inTy == "bfloat16_t" ? "phylon_store_bf16" : (inTy == "half" ? "phylon_store_f16" : "asc_storealign")) + "(u_out+r*cols+c,vr0,mask); }");
    cb.close();
  } else {
    cb.line("__simt_vf__ __launch_bounds__(256) inline void " + vfName + "(__ubuf__ float* u_a, __ubuf__ float* u_b, __ubuf__ float* u_bias, __ubuf__ " + inTy + "* u_out, int32_t rows, int32_t cols) {\n"
            "  for (int32_t idx=static_cast<int32_t>(threadIdx.x); idx<rows*cols; idx+=256) { float x=u_a[idx]; " +
            std::string((siblingDual && actKind == "swiglu") ? "x=(x/(1.0f+expf(-x)))*u_b[idx];" : (actKind == "relu" ? "x=fmaxf(x,0.0f);" : "")) +
            " u_out[idx]=static_cast<" + inTy + ">(x); }\n}");
  }
  cb.line();

  cb.open(buildEntrySig("__mix__(1, 2)", fnName, params, false, inTy, "float"));
  cb.line("asc_init(); constexpr int32_t BM=" + I(bm) + ", BN=" + I(bn) + ", BK=" + I(bk) + ", K_SUB=" + I(kSub) + ", HALF_M=" + I(halfM) + ";");
  std::string pB1 = siblingDual ? "buf_2" : "buf_1", pBias = hasBias ? "buf_2" : "nullptr", pOut = (!hasConv && !(params.size() >= 4 && params[3].isMemref)) ? "buf_2" : "buf_3";
  std::string dimK = hasConv ? I(((getI64(convAttr, "kh", 3) * getI64(convAttr, "kw", 3) * getI64(convAttr, "c", 16) + 15) / 16) * 16) : "arg_2";
  int64_t l1A = alignUpBytes(bm * bk * inB, 512), l1B = alignUpBytes(bk * bn * inB, 512), l0c1 = alignUpBytes(bm * bn * 4, 1024);
  cb.line("__cbuf__ " + inTy + "* l1_a=(__cbuf__ " + inTy + "*)0; __cbuf__ " + inTy + "* l1_b0=(__cbuf__ " + inTy + "*)" + I(l1A) + "; __cc__ float* l0c_0=(__cc__ float*)0;");
  if (siblingDual) cb.line("__cbuf__ " + inTy + "* l1_b1=(__cbuf__ " + inTy + "*)" + I(l1A + l1B) + "; __cc__ float* l0c_1=(__cc__ float*)" + I(l0c1) + ";");
  int64_t uOff = ubInB; cb.line("__ubuf__ float* ub_a=(__ubuf__ float*)0; __ubuf__ float* ub_b=(__ubuf__ float*)" + I(siblingDual ? uOff : 0) + ";"); if (siblingDual) uOff += ubInB;
  cb.line("__ubuf__ " + inTy + "* ub_out=(__ubuf__ " + inTy + "*)" + I(uOff) + ";"); uOff += ubOutB;
  cb.line("__ubuf__ float* ub_bias=(__ubuf__ float*)" + I(hasBias ? uOff : 0) + ";"); if (hasBias) uOff += ubBiasB;
  if (preDotUb) cb.line("__ubuf__ " + inTy + "* ub_im2col=(__ubuf__ " + inTy + "*)" + I(uOff) + ";");

  cb.line("int32_t bid=static_cast<int32_t>(block_idx), grid=static_cast<int32_t>(block_num), M_dim=arg_0, N_dim=arg_1, K_dim=" + dimK + ", tm_cnt=(M_dim+BM-1)/BM, tn_cnt=(N_dim+BN-1)/BN, k_tiles=(K_dim+BK-1)/BK, total_tiles=tm_cnt*tn_cnt;");
  cb.open("for (int32_t tile=bid; tile<total_tiles; tile+=grid)");
  cb.line("int32_t tm=0, tn=0; phylon_swizzle_2d(tile,tm_cnt,tn_cnt,8,tm,tn); int64_t m0=static_cast<int64_t>(tm)*BM, n0=static_cast<int64_t>(tn)*BN; int32_t act_m=(M_dim-m0<BM)?static_cast<int32_t>(M_dim-m0):BM, act_n=(N_dim-n0<BN)?static_cast<int32_t>(N_dim-n0):BN;");
  cb.open("if ASC_IS_AIC");
  cb.open("for (int32_t kt=0; kt<k_tiles; ++kt)");
  cb.line("int64_t k0=static_cast<int64_t>(kt)*BK; uint32_t act_k=static_cast<uint32_t>((K_dim-k0<BK)?(K_dim-k0):BK);");
  cb.line(preDotUb ? "phylon_aic_wait_both(PIPE_MTE1,2);" : "phylon_gm2l1_nd2nz(l1_a,buf_0+m0*static_cast<int64_t>(K_dim)+k0,static_cast<uint16_t>(act_m),act_k,static_cast<uint64_t>(K_dim));");
  cb.line("phylon_gm2l1_dn2nz(l1_b0,buf_1+k0*static_cast<int64_t>(N_dim)+n0,act_k,static_cast<uint16_t>(act_n),static_cast<uint64_t>(N_dim));");
  if (siblingDual) cb.line("phylon_gm2l1_dn2nz(l1_b1," + pB1 + "+k0*static_cast<int64_t>(N_dim)+n0,act_k,static_cast<uint16_t>(act_n),static_cast<uint64_t>(N_dim));");
  emitPipeSync(cb, "PIPE_MTE2", "PIPE_MTE1", "0");
  cb.line("phylon_gemm_l1<BM,BK,BN,K_SUB>(l0c_0,l1_a,l1_b0,kt==0,0,asc_unit_flag_mode::DISABLE);");
  if (siblingDual) cb.line("phylon_gemm_l1<BM,BK,BN,K_SUB>(l0c_1,l1_a,l1_b1,kt==0,2,asc_unit_flag_mode::DISABLE);");
  emitPipeSync(cb, "PIPE_MTE1", "PIPE_MTE2", "0");
  if (preDotUb) cb.line("phylon_aic_signal_both(PIPE_MTE1,3);");
  cb.close();
  emitPipeSync(cb, "PIPE_M", "PIPE_FIX", "0");
  cb.line("phylon_l0c2ub_f32(ub_a,l0c_0,static_cast<uint16_t>(BM),static_cast<uint16_t>(BN),static_cast<uint32_t>(BN),static_cast<uint16_t>(BM),asc_dual_dst_mode::" + dualMode + ",asc_unit_flag_mode::DISABLE,true);");
  if (siblingDual) cb.line("phylon_l0c2ub_f32(ub_b,l0c_1,static_cast<uint16_t>(BM),static_cast<uint16_t>(BN),static_cast<uint32_t>(BN),static_cast<uint16_t>(BM),asc_dual_dst_mode::" + dualMode + ",asc_unit_flag_mode::DISABLE,true);");
  cb.line("phylon_aic_signal_both(PIPE_FIX,0); phylon_aic_wait_both(PIPE_M,1);");
  cb.close();
  cb.open("if ASC_IS_AIV");
  cb.line("int32_t sid=static_cast<int32_t>(asc_get_sub_block_id());");
  if (preDotUb) cb.line("for (int32_t kt=0;kt<k_tiles;++kt) { if (sid==0) asc_copy_ub2l1(l1_a,ub_im2col,static_cast<uint32_t>(BM*BK*" + I(inB) + ")); phylon_intra_arrive(PIPE_MTE3,2); phylon_intra_wait(PIPE_MTE2,3); }");
  if (hasBias) { cb.line("asc_copy_gm2ub_align((__ubuf__ uint8_t*)ub_bias,(__gm__ uint8_t*)(" + pBias + "+n0),static_cast<uint32_t>(act_n*4));"); emitPipeSync(cb, "PIPE_MTE2", "PIPE_V", "0"); }
  cb.line("phylon_intra_wait(PIPE_V,0); asc_vf_call<" + vfName + ">(" + std::string(useSimt ? "cce::dim3(256)," : "") + "ub_a,ub_b,ub_bias,ub_out,HALF_M,BN);");
  emitPipeSync(cb, "PIPE_V", "PIPE_MTE3", "0");
  cb.line("int32_t sid_rem=act_m-sid*HALF_M, sid_rows=(sid_rem<=0)?0:((sid_rem<HALF_M)?sid_rem:HALF_M);");
  cb.line("if (sid_rows>0) asc_copy_ub2gm_align((__gm__ uint8_t*)(" + pOut + "+(m0+static_cast<int64_t>(sid*HALF_M))*static_cast<int64_t>(N_dim)+n0),(__ubuf__ uint8_t*)ub_out,static_cast<uint32_t>(sid_rows),static_cast<uint32_t>(act_n*" + I(inB) + "),asc_store_l2_cache_mode::NOTALLOC_CLEAN,static_cast<uint64_t>(N_dim)*" + I(inB) + ",static_cast<uint32_t>(BN*" + I(inB) + ")); phylon_intra_arrive(PIPE_MTE3,1);");
  cb.close(); cb.close(); cb.close();
  return finishCube(cb, fnName, "mix", "SinglePassMix", epMode, dtype, bm, bn, bk, l1A + l1B * (siblingDual ? 2 : 1), getI64(sram, "l0a_bytes"), getI64(sram, "l0b_bytes"), l0c1 * (siblingDual ? 2 : 1), ubTot, ubCeil, dynUb,
                    hasConv ? "conv2d" : "gemm_epilogue", "asc950_mix_single_pass_" + actKind, "emit_single_pass_mix_" + epMode + "_" + actKind,
                    "emitted Hybrid B+A SinglePassMix (L0C->UB FP32, PK_B32, unconditional ragged intra sync)",
                    "{\"skeleton\":\"SinglePassMix\",\"sibling_dual_dot\":" + std::string(siblingDual ? "true" : "false") + ",\"pre_dot_ub_gather\":" + (preDotUb ? "true" : "false") + ",\"used_ub_bytes\":" + I(ubTot) + "}");
}
} // namespace

EmitterResult emitAscCubeAndMixKernel(func::FuncOp fn) {
  auto rplan = fn->getAttrOfType<DictionaryAttr>("ascend950.region_plan"), sram = fn->getAttrOfType<DictionaryAttr>("ascend950.sram_plan");
  auto cplan = fn->getAttrOfType<DictionaryAttr>("ascend950.cube_plan"), l2sched = fn->getAttrOfType<DictionaryAttr>("ascend950.l2_schedule");
  if (!rplan || !sram) { EmitterResult e; e.error = "missing ascend950.region_plan / sram_plan on Cube/Mix entry kernel"; return e; }
  if (getBool(rplan, "grouped_offsets")) return emitMoeGroupedKernel(fn, rplan, sram, cplan);
  if (auto convPlan = fn->getAttrOfType<DictionaryAttr>("ascend950.conv_plan")) {
    auto cr = emitAscConvKernel(fn, rplan, cplan, convPlan);
    if (cr.ok) return cr;
  }
  if (getBool(rplan, "is_mx")) return emitPureCubeMx(fn, rplan, sram, cplan, l2sched);
  return (getStr(rplan, "skeleton", "PureCube") == "SinglePassMix") ? emitSinglePassMix(fn, rplan, sram, cplan, l2sched)
                                                                   : emitPureCube(fn, rplan, sram, cplan, l2sched);
}
} // namespace tenon::ascend950
