#include "AscConvEmitter.hpp"
#include "tenon-ascend950/Ascend950Passes.h"
#include "tenon-ascend950/PassTelemetry.h"
#include "mlir/IR/BuiltinTypes.h"
#include "llvm/ADT/SmallVector.h"
#include <algorithm>
#include <sstream>
#include <string>

using namespace mlir;
using namespace mlir::tenon::ascend950;

namespace tenon::ascend950 {
namespace {

struct KParam {
  std::string name, cType;
  bool isMemref = false;
  int64_t elemBytes = 4;
};

int64_t getI64(DictionaryAttr d, StringRef k, int64_t def = 0) {
  auto a = d ? d.getAs<IntegerAttr>(k) : IntegerAttr();
  return a ? a.getInt() : def;
}
bool getBool(DictionaryAttr d, StringRef k, bool def = false) {
  auto a = d ? d.getAs<BoolAttr>(k) : BoolAttr();
  return a ? a.getValue() : def;
}
StringRef getStr(DictionaryAttr d, StringRef k, StringRef def = "") {
  auto a = d ? d.getAs<StringAttr>(k) : StringAttr();
  return a ? a.getValue() : def;
}
std::string I(int64_t v) { return std::to_string(v); }

llvm::SmallVector<KParam> collectParams(func::FuncOp fn) {
  llvm::SmallVector<KParam> out;
  unsigned bi = 0, si = 0;
  for (Type t : fn.getFunctionType().getInputs()) {
    KParam p;
    if (auto mr = dyn_cast<MemRefType>(t)) {
      p.isMemref = true;
      p.name = "buf_" + std::to_string(bi++);
      p.cType = mlirElemToAscType(mr.getElementType());
      p.elemBytes = mlirElemBytes(mr.getElementType());
    } else {
      p.name = "arg_" + std::to_string(si++);
      p.cType = mlirElemToAscType(t);
      p.elemBytes = mlirElemBytes(t);
    }
    out.push_back(std::move(p));
  }
  return out;
}

std::string buildConvSig(const std::string &coreAttr, const std::string &fnName,
                         const llvm::SmallVector<KParam> &params) {
  std::ostringstream os;
  os << "extern \"C\" __global__ " << coreAttr << " void " << fnName << "(";
  for (size_t i = 0; i < params.size(); ++i) {
    if (i > 0) os << ", ";
    os << (params[i].isMemref ? ("__gm__ " + params[i].cType + "* ") : (params[i].cType + " "))
       << params[i].name;
  }
  return os.str() + ")";
}

void emitPipeSync(AscCodeBuilder &cb, const char *p0, const char *p1, const std::string &ev) {
  cb.line(std::string("asc_sync_notify(") + p0 + "," + p1 + ",static_cast<event_t>(" + ev +
          ")); asc_sync_wait(" + p0 + "," + p1 + ",static_cast<event_t>(" + ev + "));");
}

std::string quantModeForOut(const std::string &outTy) {
  return (outTy == "bfloat16_t") ? "QuantMode_t::F322BF16"
                                 : (outTy == "half" ? "QuantMode_t::F322F16" : "QuantMode_t::NoQuant");
}

EmitterResult finishConv(AscCodeBuilder &cb, const std::string &fnName, const std::string &coreKind,
                         const std::string &skel, const std::string &vmode, const std::string &dtype,
                         int64_t bm, int64_t bn, int64_t bk, int64_t l1B, int64_t l0aB, int64_t l0bB,
                         int64_t l0cB, int64_t ubB, int64_t ubCeil, const std::string &path,
                         const std::string &br, const std::string &rsn, const std::string &feat) {
  JsonObj meta;
  meta.str("entry_name", fnName).str("arch", "dav-3510").str("core_kind", coreKind)
      .str("skeleton", skel).str("dtype", dtype).i64("bm", bm).i64("bn", bn).i64("bk", bk)
      .i64("l1_bytes", l1B).i64("l0a_bytes", l0aB).i64("l0b_bytes", l0bB).i64("l0c_bytes", l0cB)
      .i64("used_ub_bytes", ubB).i64("dyn_ubuf_size", 0).i64("default_block_dim", kNumAicCores);
  if (coreKind == "mix") {
    meta.boolean("enable_nz2nd", true).str("vector_mode", vmode).i64("ub_ceiling_bytes", ubCeil);
  }
  EmitterResult r;
  r.ok = true;
  r.asc_source = cb.str();
  r.meta_json = meta.finish();
  r.op_family = "conv2d";
  r.backend_path = path;
  r.decision_branch = br;
  r.reason = rsn;
  r.features_json = feat;
  return r;
}

void emitConvCubeHelpers(AscCodeBuilder &cb, bool needMix, bool needBf16Simd, bool needF16Simd) {
  cb.line("#include \"c_api/asc_simd.h\"\n#include \"simt_api/asc_bf16.h\"\n#include \"simt_api/asc_fp16.h\"");
  cb.line(R"ASC(
template <typename T> __aicore__ inline void phylon_gm2l1_nd2nz(__cbuf__ T* dst, __gm__ T* src, uint16_t rows, uint32_t cols, uint64_t stride, asc_load_l2_cache_mode l2 = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, uint16_t nz_s = 0) {
  uint16_t nz = nz_s ? nz_s : static_cast<uint16_t>(((rows + 15u) / 16u) * 16u);
  asc_set_gm2l1_nz_para(1, 1, nz, 0); asc_copy_gm2l1_nd2nz(dst, src, stride * sizeof(T), l2, rows, cols, 0, false);
}
template <typename T> __aicore__ inline void phylon_gm2l1_dn2nz(__cbuf__ T* dst, __gm__ T* src, uint32_t rows_d, uint16_t cols_n, uint64_t stride, asc_load_l2_cache_mode l2 = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, uint16_t nz_s = 0) {
  uint16_t nz = nz_s ? nz_s : static_cast<uint16_t>(((cols_n + 15u) / 16u) * 16u);
  asc_set_gm2l1_nz_para(1, 1, nz, 0); asc_copy_gm2l1_dn2nz(dst, src, stride * sizeof(T), l2, cols_n, rows_d, 0, false);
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

// Emit a single SIMD 64-lane FP32 pointwise activation step on variable `v` with mask `m64`.
void emitSimdPointwiseOp(AscCodeBuilder &cb, const std::string &op, const std::string &v,
                         const std::string &p0, const std::string &p1) {
  if (op == "none" || op.empty()) return;
  if (op == "relu") {
    cb.line(v + " = asc_max(" + v + ", v_zero, m64);");
  } else if (op == "leaky_relu") {
    cb.line(v + " = asc_select(" + v + ", asc_mul_scalar(" + v + ", " + p0 + ", m64), asc_ge(" + v + ", v_zero, m64));");
  } else if (op == "sigmoid") {
    cb.line("{ vector_float vn = asc_min_scalar(asc_max_scalar(asc_sub(v_zero, " + v + ", m64), -80.0f, m64), 80.0f, m64); " +
            v + " = asc_div(v_one, asc_add_scalar(asc_exp(vn, m64), 1.0f, m64), m64); }");
  } else if (op == "silu" || op == "swish") {
    cb.line("{ vector_float vn = asc_min_scalar(asc_max_scalar(asc_sub(v_zero, " + v + ", m64), -80.0f, m64), 80.0f, m64); " +
            v + " = asc_div(" + v + ", asc_add_scalar(asc_exp(vn, m64), 1.0f, m64), m64); }");
  } else if (op == "tanh") {
    cb.line("{ vector_float vc = asc_min_scalar(asc_max_scalar(" + v + ", -10.0f, m64), 10.0f, m64); "
            "vector_float vexp = asc_exp(asc_mul_scalar(vc, -2.0f, m64), m64); "
            "vector_float vp = asc_add_scalar(vexp, 1.0f, m64); "
            "vector_float vm = asc_sub(v_one, vexp, m64); " +
            v + " = asc_div(vm, vp, m64); }");
  } else if (op == "gelu") {
    cb.line("{ vector_float vx2 = asc_mul(" + v + ", " + v + ", m64); "
            "vector_float va = asc_min_scalar(asc_max_scalar(asc_mul(" + v + ", asc_fma(vx2, v_gc2, v_gc1, m64), m64), -80.0f, m64), 80.0f, m64); " +
            v + " = asc_div(" + v + ", asc_add_scalar(asc_exp(va, m64), 1.0f, m64), m64); }");
  } else if (op == "hardswish") {
    cb.line("{ vector_float vh = asc_min_scalar(asc_max_scalar(asc_add_scalar(" + v + ", 3.0f, m64), 0.0f, m64), 6.0f, m64); " +
            v + " = asc_mul_scalar(asc_mul(" + v + ", vh, m64), 0.16666667f, m64); }");
  } else if (op == "hardsigmoid") {
    cb.line(v + " = asc_mul_scalar(asc_min_scalar(asc_max_scalar(asc_add_scalar(" + v + ", 3.0f, m64), 0.0f, m64), 6.0f, m64), 0.16666667f, m64);");
  } else if (op == "mish") {
    cb.line("{ vector_float vc = asc_min_scalar(" + v + ", 20.0f, m64); "
            "vector_float vln; asc_ln(vln, asc_add_scalar(asc_exp(vc, m64), 1.0f, m64), m64); "
            "vector_float sp = asc_select(vln, " + v + ", asc_lt(" + v + ", asc_duplicate_scalar(20.0f), m64)); "
            "vector_float spc = asc_min_scalar(sp, 10.0f, m64); "
            "vector_float vexp = asc_exp(asc_mul_scalar(spc, -2.0f, m64), m64); "
            "vector_float th = asc_div(asc_sub(v_one, vexp, m64), asc_add_scalar(vexp, 1.0f, m64), m64); " +
            v + " = asc_mul(" + v + ", th, m64); }");
  } else if (op == "clamp" || op == "hardtanh") {
    cb.line(v + " = asc_min_scalar(asc_max_scalar(" + v + ", " + p0 + ", m64), " + p1 + ", m64);");
  } else if (op == "mul_scalar" || op == "scale") {
    cb.line(v + " = asc_mul_scalar(" + v + ", " + p0 + ", m64);");
  } else if (op == "add_scalar") {
    cb.line(v + " = asc_add_scalar(" + v + ", " + p0 + ", m64);");
  } else if (op == "min_scalar") {
    cb.line(v + " = asc_min_scalar(" + v + ", " + p0 + ", m64);");
  } else if (op == "max_scalar") {
    cb.line(v + " = asc_max_scalar(" + v + ", " + p0 + ", m64);");
  }
}

// ============================================================================
// Regime 1: Direct 1x1 NCHW/NCDHW GEMM (BF16/FP16 & FP32-HF32, Law #24, optional Bias+Act)
// ============================================================================
EmitterResult emitDirect1x1Conv(func::FuncOp fn, DictionaryAttr rplan, DictionaryAttr cplan,
                                DictionaryAttr convPlan, const llvm::SmallVector<KParam> &params) {
  std::string fnName = sanitizeIdent(fn.getSymName());
  std::string dtype = getStr(rplan, "dtype", "bf16_f32").str();
  std::string inTy = getStr(cplan, "c_type", "bfloat16_t").str();
  bool isF32 = (inTy == "float"), isF16 = (inTy == "half");
  int64_t inB = isF32 ? 4 : 2;
  int64_t kC0 = 32 / inB;
  bool hasBias = getBool(convPlan, "has_bias");
  bool fuseRelu = getBool(convPlan, "fuse_relu");
  std::string ep1 = getStr(convPlan, "ep_op1", fuseRelu ? "relu" : "none").str();
  std::string ep2 = getStr(convPlan, "ep_op2", "none").str();
  bool pureFix = !hasBias && (ep2 == "none") && (ep1 == "none" || ep1 == "relu");

  int64_t Ci = getI64(convPlan, "ci", 64);
  int64_t OD = getI64(convPlan, "od", 1), OH = getI64(convPlan, "oh", 28), OW = getI64(convPlan, "ow", 28);
  int64_t hw = OD * OH * OW;
  int64_t bk = isF32 ? 32 : 64;
  int64_t bm = getI64(convPlan, "bm", isF32 ? 128 : 256);
  int64_t bn = getI64(convPlan, "bn", isF32 ? 256 : ((hw % 112 == 0) ? 112 : 128));
  if (!pureFix && bm * bn * 4 > 131072) bm = 128; // keep L0C <= 128 KiB and UB halfM*BN*4 <= 64 KiB
  if (!pureFix && (bm / 2) * bn * 4 > 65536) bn = 128;
  int64_t numK = (Ci + bk - 1) / bk;
  int64_t l1A = bm * bk * inB, l1B = bk * bn * inB;
  bool pinX = pureFix && (numK * l1B <= 131072) && (l1A * 6 + 2 * numK * l1B <= kL1CeilingBytes);
  int64_t l1ASt = pinX ? 6 : std::min<int64_t>(8, kL1CeilingBytes / std::max<int64_t>(1, l1A + l1B));
  if (l1ASt < 2) l1ASt = 2;
  int64_t l1Tot = pinX ? (l1ASt * l1A + 2 * numK * l1B) : (l1ASt * (l1A + l1B));
  int64_t l0c1 = bm * bn * 4;
  int64_t l0cSt = (2 * l0c1 <= kL0CCeilingBytes) ? 2 : 1;
  std::string qm = quantModeForOut(inTy);
  std::string rm = (pureFix && ep1 == "relu") ? "asc_relu_pre_mode::NORMAL" : "asc_relu_pre_mode::NONE";

  if (pureFix) {
    int64_t l1XSt = std::min<int64_t>(8, (kL1CeilingBytes - numK * l1A) / std::max<int64_t>(1, l1B));
    bool canPinW = (numK * l1A <= 196608) && (l1XSt >= 2);
    AscCodeBuilder cb;
    cb.line("// Generated by Tenon MLIR 18.1.8 Ascend 950DT (dav-3510) AscConvEmitter [1x1 PureCube Law #24]");
    emitConvCubeHelpers(cb, false, false, false);
    cb.open(buildConvSig("__cube__", fnName, params));
    cb.line("asc_init();");
    if (isF32) cb.line("asc_set_hf32_round_mode(asc_hf32_round_mode::NEAREST_EVEN); asc_enable_hf32();");
    cb.line("constexpr int32_t BM=" + I(bm) + ", BN=" + I(bn) + ", BK=" + I(bk) + ", K_C0=" + I(kC0) +
            ", CI=" + I(Ci) + ", HW=" + I(hw) + ", NUM_K=" + I(numK) + ", L1_A_ST=" + I(l1ASt) + ", L1_X_ST=" + I(std::max<int64_t>(2, l1XSt)) +
            ", L0C_STAGES=" + I(l0cSt) + ", L1_A_ELEMS=" + I(l1A / inB) + ", L1_B_ELEMS=" + I(l1B / inB) +
            ", L0C_STAGE_ELEMS=" + I(l0c1 / 4) + ", L0_HALF_ELEMS=" + I(32768 / inB) + ";");
    cb.line("int32_t N_batch=arg_0/HW, Co=arg_1, tm_cnt=(Co+BM-1)/BM, tn_cnt=(HW+BN-1)/BN, total_ntn=N_batch*tn_cnt, bid=static_cast<int32_t>(block_idx), grid=static_cast<int32_t>(block_num);");
    cb.line("__cbuf__ " + inTy + "* l1_base=(__cbuf__ " + inTy + "*)0; __ca__ " + inTy + "* l0a_base=(__ca__ " + inTy + "*)0; __cb__ " + inTy + "* l0b_base=(__cb__ " + inTy + "*)0; __cc__ float* l0c_base=(__cc__ float*)0;");
    if (canPinW) {
      cb.open("if (tm_cnt == 1)");
      cb.line("int32_t act_m=(Co<BM)?Co:BM, m_cube=(act_m+15)&~15; uint8_t m_sa=static_cast<uint8_t>(m_cube>>4);");
      cb.open("for (int32_t kt=0; kt<NUM_K; ++kt)");
      cb.line("int64_t k0=static_cast<int64_t>(kt)*BK; uint32_t act_k=static_cast<uint32_t>((CI-k0<BK)?(CI-k0):BK);");
      cb.line("phylon_gm2l1_nd2nz(l1_base+kt*L1_A_ELEMS,buf_1+k0,static_cast<uint16_t>(act_m),act_k,static_cast<uint64_t>(CI),asc_load_l2_cache_mode::NORMAL_PERSISTENT,static_cast<uint16_t>(m_cube));");
      cb.close();
      emitPipeSync(cb, "PIPE_MTE2", "PIPE_MTE1", "0");
      cb.line("__cbuf__ " + inTy + "* l1_x_base=l1_base+NUM_K*L1_A_ELEMS;");
      cb.line("#pragma unroll\n    for (uint8_t s=0;s<L1_X_ST;++s) asc_sync_notify(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(s));");
      cb.line("for (uint8_t cs=0;cs<L0C_STAGES;++cs) asc_sync_notify(PIPE_FIX,PIPE_M,static_cast<event_t>(cs)); int32_t x_step=0, tile_step=0;");
      cb.open("for (int32_t ntn=bid; ntn<total_ntn; ntn+=grid, ++tile_step)");
      cb.line("int32_t n=ntn/tn_cnt, tn=ntn%tn_cnt, n0=tn*BN, act_n=(HW-n0<BN)?(HW-n0):BN, n_cube=(act_n+15)&~15; uint8_t n_sb=static_cast<uint8_t>(n_cube>>4);");
      cb.line("uint8_t c_slot=static_cast<uint8_t>(" + std::string(l0cSt == 2 ? "(tile_step&1)" : "0") + "); __cc__ float* l0c=l0c_base+static_cast<int32_t>(c_slot)*L0C_STAGE_ELEMS;");
      cb.line("int64_t x_gm_off=static_cast<int64_t>(n)*CI*HW+n0;");
      cb.line("__gm__ " + inTy + "* x_gm=buf_0+x_gm_off;");
      cb.open("for (int32_t kt=0; kt<NUM_K; ++kt, ++x_step)");
      cb.line("uint8_t s=static_cast<uint8_t>(x_step%L1_X_ST), l0s=static_cast<uint8_t>(x_step&1); __cbuf__ " + inTy + "* l1_a=l1_base+kt*L1_A_ELEMS; __cbuf__ " + inTy + "* l1_b=l1_x_base+static_cast<int32_t>(s)*L1_B_ELEMS;");
      cb.line("__ca__ " + inTy + "* l0a=l0a_base+static_cast<int32_t>(l0s)*L0_HALF_ELEMS; __cb__ " + inTy + "* l0b=l0b_base+static_cast<int32_t>(l0s)*L0_HALF_ELEMS;");
      cb.line("int64_t k0=static_cast<int64_t>(kt)*BK; uint32_t act_k=static_cast<uint32_t>((CI-k0<BK)?(CI-k0):BK); uint16_t k_cube=static_cast<uint16_t>(((act_k+K_C0-1u)/K_C0)*K_C0); uint8_t k_st=static_cast<uint8_t>(k_cube/K_C0);");
      cb.line("asc_sync_wait(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(s)); phylon_gm2l1_dn2nz(l1_b,x_gm+k0*HW,act_k,static_cast<uint16_t>(act_n),static_cast<uint64_t>(HW),asc_load_l2_cache_mode::NOTALLOC_KEEP,static_cast<uint16_t>(n_cube));");
      emitPipeSync(cb, "PIPE_MTE2", "PIPE_MTE1", "s");
      cb.line("asc_lock(PIPE_MTE1,l0s,ASC_LOCK_BLOCK); asc_copy_l12l0a(l0a,l1_a,0,0,m_sa,k_st,m_sa,m_sa); asc_copy_l12l0b(l0b,l1_b,0,0,n_sb,k_st,n_sb,n_sb); asc_unlock(PIPE_MTE1,l0s,ASC_LOCK_BLOCK); asc_sync_notify(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(s));");
      cb.line("if (kt==0) asc_sync_wait(PIPE_FIX,PIPE_M,static_cast<event_t>(c_slot)); asc_lock(PIPE_M,l0s,ASC_LOCK_BLOCK); asc_mmad(l0c,l0a,l0b,static_cast<uint16_t>(m_cube),k_cube,static_cast<uint16_t>(n_cube),(kt+1==NUM_K)?asc_unit_flag_mode::ENABLE_UPDATE:asc_unit_flag_mode::ENABLE_KEEP,true,false,kt==0); asc_unlock(PIPE_M,l0s,ASC_LOCK_BLOCK);");
      cb.close();
      cb.line("int64_t y_gm_off=static_cast<int64_t>(n)*Co*HW+n0;");
      cb.line("asc_set_l0c_copy_nz_para(1,0,0); asc_copy_l0c2gm(buf_3+y_gm_off,l0c,static_cast<uint16_t>(act_n),static_cast<uint16_t>(act_m),static_cast<uint32_t>(HW),static_cast<uint16_t>(m_cube),asc_store_l2_cache_mode::NOTALLOC_CLEAN,asc_unit_flag_mode::ENABLE_UPDATE," + qm + "," + rm + ",false,true,false,false); asc_sync_notify(PIPE_FIX,PIPE_M,static_cast<event_t>(c_slot));");
      cb.close();
      cb.line("#pragma unroll\n    for (uint8_t s=0;s<L1_X_ST;++s) asc_sync_wait(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(s));");
      cb.line("for (uint8_t cs=0;cs<L0C_STAGES;++cs) asc_sync_wait(PIPE_FIX,PIPE_M,static_cast<event_t>(cs));");
      cb.close();
      cb.open("else");
    }
    cb.line("#pragma unroll\n  for (uint8_t s=0;s<L1_A_ST;++s) asc_sync_notify(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(s));");
    if (pinX) cb.line("asc_sync_notify(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(6)); asc_sync_notify(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(7)); __cbuf__ " + inTy + "* l1_b_base=l1_base+L1_A_ST*L1_A_ELEMS;");
    cb.line("for (uint8_t cs=0;cs<L0C_STAGES;++cs) asc_sync_notify(PIPE_FIX,PIPE_M,static_cast<event_t>(cs)); int32_t l1_step=0, tile_step=0, ntn_step=0;");
    cb.open("for (int32_t ntn=bid; ntn<total_ntn; ntn+=grid, ++ntn_step)");
    cb.line("int32_t n=ntn/tn_cnt, tn=ntn%tn_cnt, n0=tn*BN, act_n=(HW-n0<BN)?(HW-n0):BN, n_cube=(act_n+15)&~15; uint8_t n_sb=static_cast<uint8_t>(n_cube>>4); __gm__ " + inTy + "* x_gm=buf_0+static_cast<int64_t>(n)*CI*HW+n0;");
    if (pinX) {
      cb.line("uint8_t b_slot=static_cast<uint8_t>(ntn_step&1), b_ev=static_cast<uint8_t>(6+b_slot); __cbuf__ " + inTy + "* l1_b_all=l1_b_base+static_cast<int32_t>(b_slot)*NUM_K*L1_B_ELEMS; asc_sync_wait(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(b_ev));");
      cb.line("#pragma unroll\n    for (int32_t kt=0;kt<NUM_K;++kt) { int64_t k0=static_cast<int64_t>(kt)*BK; phylon_gm2l1_dn2nz(l1_b_all+kt*L1_B_ELEMS,x_gm+k0*HW,static_cast<uint32_t>((CI-k0<BK)?(CI-k0):BK),static_cast<uint16_t>(act_n),static_cast<uint64_t>(HW),asc_load_l2_cache_mode::NOTALLOC_KEEP,static_cast<uint16_t>(n_cube)); }");
      emitPipeSync(cb, "PIPE_MTE2", "PIPE_MTE1", "b_ev");
    }
    cb.open("for (int32_t tm=0; tm<tm_cnt; ++tm, ++tile_step)");
    cb.line("int32_t m0=tm*BM, act_m=(Co-m0<BM)?(Co-m0):BM, m_cube=(act_m+15)&~15; uint8_t m_sa=static_cast<uint8_t>(m_cube>>4), c_slot=static_cast<uint8_t>(" + std::string(l0cSt == 2 ? "(tile_step&1)" : "0") + "); __cc__ float* l0c=l0c_base+static_cast<int32_t>(c_slot)*L0C_STAGE_ELEMS; __gm__ " + inTy + "* w_gm=buf_1+static_cast<int64_t>(m0)*CI;");
    cb.open("for (int32_t kt=0; kt<NUM_K; ++kt, ++l1_step)");
    cb.line("uint8_t s=static_cast<uint8_t>(l1_step%L1_A_ST), l0s=static_cast<uint8_t>(l1_step&1); __cbuf__ " + inTy + "* l1_a=l1_base+static_cast<int32_t>(s)*" + (pinX ? "L1_A_ELEMS; __cbuf__ " + inTy + "* l1_b=l1_b_all+kt*L1_B_ELEMS;" : "(L1_A_ELEMS+L1_B_ELEMS); __cbuf__ " + inTy + "* l1_b=l1_a+L1_A_ELEMS;"));
    cb.line("__ca__ " + inTy + "* l0a=l0a_base+static_cast<int32_t>(l0s)*L0_HALF_ELEMS; __cb__ " + inTy + "* l0b=l0b_base+static_cast<int32_t>(l0s)*L0_HALF_ELEMS; int64_t k0=static_cast<int64_t>(kt)*BK; uint32_t act_k=static_cast<uint32_t>((CI-k0<BK)?(CI-k0):BK); uint16_t k_cube=static_cast<uint16_t>(((act_k+K_C0-1u)/K_C0)*K_C0); uint8_t k_st=static_cast<uint8_t>(k_cube/K_C0);");
    cb.line("asc_sync_wait(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(s)); phylon_gm2l1_nd2nz(l1_a,w_gm+k0,static_cast<uint16_t>(act_m),act_k,static_cast<uint64_t>(CI),asc_load_l2_cache_mode::NORMAL_PERSISTENT,static_cast<uint16_t>(m_cube));");
    if (!pinX) cb.line("phylon_gm2l1_dn2nz(l1_b,x_gm+k0*HW,act_k,static_cast<uint16_t>(act_n),static_cast<uint64_t>(HW),asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,static_cast<uint16_t>(n_cube));");
    emitPipeSync(cb, "PIPE_MTE2", "PIPE_MTE1", "s");
    cb.line("asc_lock(PIPE_MTE1,l0s,ASC_LOCK_BLOCK); asc_copy_l12l0a(l0a,l1_a,0,0,m_sa,k_st,m_sa,m_sa); asc_copy_l12l0b(l0b,l1_b,0,0,n_sb,k_st,n_sb,n_sb); asc_unlock(PIPE_MTE1,l0s,ASC_LOCK_BLOCK); asc_sync_notify(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(s));");
    if (pinX) cb.line("if (tm+1==tm_cnt && kt+1==NUM_K) asc_sync_notify(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(b_ev));");
    cb.line("if (kt==0) asc_sync_wait(PIPE_FIX,PIPE_M,static_cast<event_t>(c_slot)); asc_lock(PIPE_M,l0s,ASC_LOCK_BLOCK); asc_mmad(l0c,l0a,l0b,static_cast<uint16_t>(m_cube),k_cube,static_cast<uint16_t>(n_cube),(kt+1==NUM_K)?asc_unit_flag_mode::ENABLE_UPDATE:asc_unit_flag_mode::ENABLE_KEEP,true,false,kt==0); asc_unlock(PIPE_M,l0s,ASC_LOCK_BLOCK);");
    cb.close();
    cb.line("asc_set_l0c_copy_nz_para(1,0,0); asc_copy_l0c2gm(buf_3+(static_cast<int64_t>(n)*Co+m0)*HW+n0,l0c,static_cast<uint16_t>(act_n),static_cast<uint16_t>(act_m),static_cast<uint32_t>(HW),static_cast<uint16_t>(m_cube),asc_store_l2_cache_mode::NOTALLOC_CLEAN,asc_unit_flag_mode::ENABLE_UPDATE," + qm + "," + rm + ",false,true,false,false); asc_sync_notify(PIPE_FIX,PIPE_M,static_cast<event_t>(c_slot));");
    cb.close(); cb.close();
    cb.line("#pragma unroll\n  for (uint8_t s=0;s<L1_A_ST;++s) asc_sync_wait(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(s));");
    if (pinX) cb.line("asc_sync_wait(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(6)); asc_sync_wait(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(7));");
    cb.line("for (uint8_t cs=0;cs<L0C_STAGES;++cs) asc_sync_wait(PIPE_FIX,PIPE_M,static_cast<event_t>(cs));");
    if (canPinW) cb.close();
    if (isF32) cb.line("asc_disable_hf32();");
    cb.close();
    return finishConv(cb, fnName, "cube", "PureCube", "none", dtype, bm, bn, bk, l1Tot, 32768, 32768,
                      l0cSt * l0c1, 0, 0, "asc950_conv2d_1x1_nchw_cube", "emit_conv2d_1x1_nchw_cube",
                      "emitted algebraic 1x1 NCHW PureCube batched GEMM (BF16/FP16/HF32, Law #24, unit_flag)",
                      "{\"regime\":\"direct_1x1_gemm\",\"bm\":" + I(bm) + ",\"bn\":" + I(bn) + "}");
  }

  // __mix__(1, 2) 1x1 with fused Bias + Activation (L0C -> UB -> GM)
  int64_t halfM = bm / 2;
  int64_t ubInB = alignUpBytes(halfM * bn * 4, kUbAlignBytes);
  int64_t ubOutB = isF32 ? 0 : alignUpBytes(halfM * bn * 2, kUbAlignBytes);
  int64_t ubSt = (2 * (ubInB + ubOutB) + 8192 <= kUbSimdCeilingBytes) ? 2 : 1;
  int64_t ubBiasF32 = ubSt * (ubInB + ubOutB);
  int64_t ubBiasRaw = ubBiasF32 + 4096;
  int64_t ubTot = ubBiasRaw + 4096;
  std::string load16 = isF16 ? "phylon_load_f16" : "phylon_load_bf16";
  std::string store16 = isF16 ? "phylon_store_f16" : "phylon_store_bf16";
  AscCodeBuilder cb;
  cb.line("// Generated by Tenon MLIR 18.1.8 Ascend 950DT (dav-3510) AscConvEmitter [1x1 Mix Bias+Act Law #24]");
  emitConvCubeHelpers(cb, true, !isF32 && !isF16, !isF32 && isF16);
  if (hasBias && !isF32) {
    cb.line("__simd_vf__ inline void " + fnName + "_bias_vf(__ubuf__ float* d, __ubuf__ " + inTy + "* s, int32_t n) { uint32_t c64=64u; vector_bool mk=asc_update_mask_b32(c64); for (int32_t i=0;i<n;i+=64) asc_storealign(d+i," + load16 + "(s+i,mk),mk); }");
  }
  cb.open("__simd_vf__ inline void " + fnName + "_ep_vf(__ubuf__ " + inTy + "* dst, __ubuf__ float* src, __ubuf__ float* bf, int32_t rows, int32_t bn_cols, float p0, float p1)");
  cb.line("uint32_t c64=64u; vector_bool m64=asc_update_mask_b32(c64); vector_float v_zero=asc_duplicate_scalar(0.0f), v_one=asc_duplicate_scalar(1.0f), v_gc1=asc_duplicate_scalar(-1.5957691216f), v_gc2=asc_duplicate_scalar(-0.0713548163f); (void)v_zero; (void)v_one; (void)v_gc1; (void)v_gc2; (void)p0; (void)p1; (void)bf;");
  cb.open("for (int32_t r=0; r<rows; ++r)");
  cb.line(hasBias ? "float bv=bf[r];" : "float bv=0.0f;");
  cb.line("__ubuf__ float* ri=src+r*bn_cols; __ubuf__ " + inTy + "* ro=dst+r*bn_cols;");
  cb.open("for (int32_t c=0; c<bn_cols; c+=64)");
  cb.line(hasBias ? "vector_float vx=asc_add_scalar(asc_loadalign(ri+c),bv,m64);" : "vector_float vx=asc_loadalign(ri+c);");
  bool ep1Uses1 = (ep1 == "leaky_relu" || ep1 == "mul_scalar" || ep1 == "scale" ||
                   ep1 == "add_scalar" || ep1 == "min_scalar" || ep1 == "max_scalar");
  emitSimdPointwiseOp(cb, ep1, "vx", "p0", "p1");
  emitSimdPointwiseOp(cb, ep2, "vx", ep1Uses1 ? "p1" : "p0", "p1");
  cb.line(isF32 ? "asc_storealign(ro+c,vx,m64);" : (store16 + "(ro+c,vx,m64);"));
  cb.close(); cb.close(); cb.close();

  cb.open(buildConvSig("__mix__(1, 2)", fnName, params));
  cb.line("asc_init(); constexpr int32_t BM=" + I(bm) + ", HALF_M=" + I(halfM) + ", BN=" + I(bn) + ", BK=" + I(bk) + ", K_C0=" + I(kC0) +
          ", CI=" + I(Ci) + ", HW=" + I(hw) + ", NUM_K=" + I(numK) + ", L1_STAGES=" + I(l1ASt) +
          ", L1_A_ELEMS=" + I(l1A / inB) + ", L1_B_ELEMS=" + I(l1B / inB) + ", L1_STAGE_ELEMS=" + I((l1A + l1B) / inB) +
          ", L0C_STAGE_ELEMS=" + I(l0c1 / 4) + ", L0_HALF_ELEMS=" + I(32768 / inB) + ", UB_STAGES=" + I(ubSt) + ";");
  cb.line("int32_t N_batch=arg_0/HW, Co=arg_1, tm_cnt=(Co+BM-1)/BM, tn_cnt=(HW+BN-1)/BN, total_tiles=N_batch*tm_cnt*tn_cnt, bid=static_cast<int32_t>(block_idx), grid=static_cast<int32_t>(block_num);");
  cb.line("int32_t base_t=total_tiles/grid, rem_t=total_tiles%grid, t_beg=bid*base_t+(bid<rem_t?bid:rem_t), t_end=t_beg+base_t+(bid<rem_t?1:0);");
  cb.open("if ASC_IS_AIC");
  if (isF32) cb.line("asc_set_hf32_round_mode(asc_hf32_round_mode::NEAREST_EVEN); asc_enable_hf32();");
  cb.line("__cbuf__ " + inTy + "* l1_base=(__cbuf__ " + inTy + "*)0; __ca__ " + inTy + "* l0a_base=(__ca__ " + inTy + "*)0; __cb__ " + inTy + "* l0b_base=(__cb__ " + inTy + "*)0; __cc__ float* l0c_base=(__cc__ float*)0;");
  cb.line("for (uint8_t s=0;s<L1_STAGES;++s) asc_sync_notify(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(s));");
  cb.line("for (uint8_t cs=0;cs<" + I(l0cSt) + ";++cs) asc_sync_notify(PIPE_FIX,PIPE_M,static_cast<event_t>(cs)); int32_t l1_step=0, tile_step=0;");
  cb.open("for (int32_t tid=t_beg; tid<t_end; ++tid, ++tile_step)");
  cb.line("int32_t tm=tid%tm_cnt, rem=tid/tm_cnt, tn=rem%tn_cnt, n=rem/tn_cnt, m0=tm*BM, n0=tn*BN;");
  cb.line("int32_t act_m=(Co-m0<BM)?(Co-m0):BM, act_n=(HW-n0<BN)?(HW-n0):BN, m_cube=(act_m+15)&~15, n_cube=(act_n+15)&~15; if (m_cube<32) m_cube=32;");
  cb.line("uint8_t m_sa=static_cast<uint8_t>(m_cube>>4), n_sb=static_cast<uint8_t>(n_cube>>4), c_slot=static_cast<uint8_t>(" + std::string(l0cSt == 2 ? "(tile_step&1)" : "0") + "), u_slot=static_cast<uint8_t>(" + std::string(ubSt == 2 ? "(tile_step&1)" : "0") + ");");
  cb.line("__cc__ float* l0c=l0c_base+static_cast<int32_t>(c_slot)*L0C_STAGE_ELEMS; __gm__ " + inTy + "* w_gm=buf_1+static_cast<int64_t>(m0)*CI; __gm__ " + inTy + "* x_gm=buf_0+static_cast<int64_t>(n)*CI*HW+n0;");
  cb.open("for (int32_t kt=0; kt<NUM_K; ++kt, ++l1_step)");
  cb.line("uint8_t s=static_cast<uint8_t>(l1_step%L1_STAGES), l0s=static_cast<uint8_t>(l1_step&1); __cbuf__ " + inTy + "* l1_a=l1_base+static_cast<int32_t>(s)*L1_STAGE_ELEMS; __cbuf__ " + inTy + "* l1_b=l1_a+L1_A_ELEMS;");
  cb.line("__ca__ " + inTy + "* l0a=l0a_base+static_cast<int32_t>(l0s)*L0_HALF_ELEMS; __cb__ " + inTy + "* l0b=l0b_base+static_cast<int32_t>(l0s)*L0_HALF_ELEMS; int64_t k0=static_cast<int64_t>(kt)*BK; uint32_t act_k=static_cast<uint32_t>((CI-k0<BK)?(CI-k0):BK); uint16_t k_cube=static_cast<uint16_t>(((act_k+K_C0-1u)/K_C0)*K_C0); uint8_t k_st=static_cast<uint8_t>(k_cube/K_C0);");
  cb.line("asc_sync_wait(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(s)); phylon_gm2l1_nd2nz(l1_a,w_gm+k0,static_cast<uint16_t>(act_m),act_k,static_cast<uint64_t>(CI),asc_load_l2_cache_mode::NORMAL_PERSISTENT,static_cast<uint16_t>(m_cube));");
  cb.line("phylon_gm2l1_dn2nz(l1_b,x_gm+k0*HW,act_k,static_cast<uint16_t>(act_n),static_cast<uint64_t>(HW),asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,static_cast<uint16_t>(n_cube));");
  emitPipeSync(cb, "PIPE_MTE2", "PIPE_MTE1", "s");
  cb.line("asc_lock(PIPE_MTE1,l0s,ASC_LOCK_BLOCK); asc_copy_l12l0a(l0a,l1_a,0,0,m_sa,k_st,m_sa,m_sa); asc_copy_l12l0b(l0b,l1_b,0,0,n_sb,k_st,n_sb,n_sb); asc_unlock(PIPE_MTE1,l0s,ASC_LOCK_BLOCK); asc_sync_notify(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(s));");
  cb.line("if (kt==0) asc_sync_wait(PIPE_FIX,PIPE_M,static_cast<event_t>(c_slot)); asc_lock(PIPE_M,l0s,ASC_LOCK_BLOCK); asc_mmad(l0c,l0a,l0b,static_cast<uint16_t>(m_cube),k_cube,static_cast<uint16_t>(n_cube),(kt+1==NUM_K)?asc_unit_flag_mode::ENABLE_UPDATE:asc_unit_flag_mode::ENABLE_KEEP,true,false,kt==0); asc_unlock(PIPE_M,l0s,ASC_LOCK_BLOCK);");
  cb.close();
  cb.line("phylon_aic_wait_both(PIPE_FIX,4ull+u_slot); phylon_l0c2ub_f32((__ubuf__ float*)(static_cast<uintptr_t>(static_cast<uint32_t>(u_slot)*" + I(ubInB) + "u)),l0c,static_cast<uint16_t>(m_cube),static_cast<uint16_t>(n_cube),static_cast<uint32_t>(BN),static_cast<uint16_t>(m_cube),asc_dual_dst_mode::DUAL_DST_SPLIT_M,asc_unit_flag_mode::ENABLE_UPDATE,true);");
  cb.line("phylon_aic_signal_both(PIPE_FIX,u_slot); asc_sync_notify(PIPE_FIX,PIPE_M,static_cast<event_t>(c_slot));");
  cb.close();
  cb.line("for (uint8_t s=0;s<L1_STAGES;++s) asc_sync_wait(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(s));");
  for (int64_t u = 0; u < ubSt; ++u) cb.line("phylon_aic_wait_both(PIPE_FIX," + I(4 + u) + "ull);");
  cb.line("for (uint8_t cs=0;cs<" + I(l0cSt) + ";++cs) asc_sync_wait(PIPE_FIX,PIPE_M,static_cast<event_t>(cs));");
  if (isF32) cb.line("asc_disable_hf32();");
  cb.close();

  cb.open("if ASC_IS_AIV");
  cb.line("int32_t sid=static_cast<int32_t>(asc_get_sub_block_id()), tile_step=0; __ubuf__ float* ub_bf32=(__ubuf__ float*)" + I(ubBiasF32) + ";");
  for (int64_t u = 0; u < ubSt; ++u) {
    cb.line("phylon_intra_arrive(PIPE_V," + I(4 + u) + "ull); asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(" + I(u) + "));");
  }
  if (hasBias) {
    if (isF32) {
      cb.line("asc_copy_gm2ub_align((__ubuf__ uint8_t*)ub_bf32,(__gm__ uint8_t*)buf_2,static_cast<uint32_t>(Co*4));");
      emitPipeSync(cb, "PIPE_MTE2", "PIPE_S", "2");
    } else {
      cb.line("__ubuf__ " + inTy + "* ub_braw=(__ubuf__ " + inTy + "*)" + I(ubBiasRaw) + "; asc_copy_gm2ub_align((__ubuf__ uint8_t*)ub_braw,(__gm__ uint8_t*)buf_2,static_cast<uint32_t>(Co*2));");
      emitPipeSync(cb, "PIPE_MTE2", "PIPE_V", "2");
      cb.line("asc_vf_call<" + fnName + "_bias_vf>(ub_bf32,ub_braw,((Co+63)/64)*64);");
      emitPipeSync(cb, "PIPE_V", "PIPE_S", "2");
    }
  }
  cb.open("for (int32_t tid=t_beg; tid<t_end; ++tid, ++tile_step)");
  cb.line("int32_t tm=tid%tm_cnt, rem=tid/tm_cnt, tn=rem%tn_cnt, n=rem/tn_cnt, m0=tm*BM, n0=tn*BN, act_m=(Co-m0<BM)?(Co-m0):BM, act_n=(HW-n0<BN)?(HW-n0):BN, m_cube=(act_m+15)&~15; if (m_cube<32) m_cube=32; int32_t half_m=m_cube>>1;");
  cb.line("uint8_t u_slot=static_cast<uint8_t>(" + std::string(ubSt == 2 ? "(tile_step&1)" : "0") + "); __ubuf__ float* ub_in=(__ubuf__ float*)(static_cast<uintptr_t>(static_cast<uint32_t>(u_slot)*" + I(ubInB) + "u));");
  cb.line(isF32 ? "__ubuf__ float* ub_out=ub_in;" : ("__ubuf__ " + inTy + "* ub_out=(__ubuf__ " + inTy + "*)(static_cast<uintptr_t>(" + I(ubSt * ubInB) + "u+static_cast<uint32_t>(u_slot)*" + I(ubOutB) + "u));"));
  cb.line("int32_t r0=m0+sid*half_m, sid_rows=act_m-sid*half_m; if (sid_rows<0) sid_rows=0; if (sid_rows>half_m) sid_rows=half_m;");
  cb.line("phylon_intra_wait(PIPE_V,u_slot); asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(u_slot));");
  int numScalarArgs1x1 = 0;
  for (const auto &kp : params) if (!kp.isMemref) ++numScalarArgs1x1;
  std::string epP0Expr1x1 = (numScalarArgs1x1 >= 3) ? "static_cast<float>(arg_2)" : "0.0f";
  std::string epP1Expr1x1 = (numScalarArgs1x1 >= 4) ? "static_cast<float>(arg_3)" : "0.0f";
  cb.line("if (sid_rows>0) asc_vf_call<" + fnName + "_ep_vf>(ub_out,ub_in,ub_bf32+r0,sid_rows,BN," + epP0Expr1x1 + "," + epP1Expr1x1 + ");");
  emitPipeSync(cb, "PIPE_V", "PIPE_MTE3", "u_slot");
  cb.line("if (sid_rows>0) asc_copy_ub2gm_align((__gm__ uint8_t*)(buf_3+(static_cast<int64_t>(n)*Co+r0)*HW+n0),(__ubuf__ uint8_t*)ub_out,static_cast<uint32_t>(sid_rows),static_cast<uint32_t>(act_n*" + I(inB) + "),asc_store_l2_cache_mode::NOTALLOC_CLEAN,static_cast<uint64_t>(HW)*" + I(inB) + ",static_cast<uint32_t>(BN*" + I(inB) + "));");
  cb.line("phylon_intra_arrive(PIPE_MTE3,4ull+u_slot); asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(u_slot));");
  cb.close();
  for (int64_t u = 0; u < ubSt; ++u) cb.line("asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(" + I(u) + "));");
  cb.close(); cb.close();
  return finishConv(cb, fnName, "mix", "SinglePassMix", "simd", dtype, bm, bn, bk, l1Tot, 32768, 32768,
                    l0cSt * l0c1, ubTot, kUbSimdCeilingBytes, "asc950_conv2d_1x1_nchw_mix",
                    "emit_conv2d_1x1_nchw_mix",
                    "emitted algebraic 1x1 NCHW Mix GEMM with fused Bias+Act (BF16/FP16/HF32, Law #24)",
                    "{\"regime\":\"direct_1x1_gemm\",\"bm\":" + I(bm) + ",\"bn\":" + I(bn) + "}");
}

// ============================================================================
// Regime 2: Persistent Single-Dispatch Winograd F(2x2, 3x3) (__mix__(1, 2))
// Verified on dav-3510 NPU 0: 485-515 eff TF on C512 (1.46-1.51x aclnn),
// 392 eff TF on C256 (1.01-1.11x aclnn), 1 dispatch, single WS_ptr scratch.
// ============================================================================
EmitterResult emitWinogradF2x2Conv3x3(func::FuncOp fn, DictionaryAttr rplan, DictionaryAttr cplan,
                                      DictionaryAttr convPlan, const llvm::SmallVector<KParam> &params) {
  std::string fnName = sanitizeIdent(fn.getSymName());
  std::string dtype = getStr(rplan, "dtype", "bf16_f32").str();
  std::string inTy = getStr(cplan, "c_type", "bfloat16_t").str();
  bool isF16 = (inTy == "half");
  bool hasBias = getBool(convPlan, "has_bias");
  bool fuseRelu = getBool(convPlan, "fuse_relu");
  int64_t H = getI64(convPlan, "h", 28), W = getI64(convPlan, "w", 28), Ci = getI64(convPlan, "ci", 256);
  std::string qm = quantModeForOut(inTy);

  AscCodeBuilder cb;
  cb.line("// Generated by Tenon MLIR 18.1.8 Ascend 950DT (dav-3510) AscConvEmitter [M8 Persistent Winograd F(2x2,3x3)]");
  emitConvCubeHelpers(cb, true, false, false);
  // Type-specialized SIMD pack/unpack helpers
  if (isF16) {
    cb.line(R"ASC(
__simd_callee__ inline vector_float wino_u16_to_f32_even(vector_uint16_t v, vector_bool m16) { return asc_half2float(reinterpret_cast<vector_half>(v), m16, ASC_POSITION_EVEN); }
__simd_callee__ inline vector_float wino_u16_to_f32_odd(vector_uint16_t v, vector_bool m16) { return asc_half2float(reinterpret_cast<vector_half>(v), m16, ASC_POSITION_ODD); }
__simd_callee__ inline vector_float wino_unpack_f32(__ubuf__ half* s, vector_bool m32) { return asc_half2float(asc_loadalign_unpack(s), m32, ASC_POSITION_EVEN); }
__simd_callee__ inline vector_uint16_t wino_pack_eo(vector_float ve, vector_float vo, vector_bool m32, vector_bool m16) {
  return asc_or(reinterpret_cast<vector_uint16_t>(asc_float2half_rn(ve, m32, ASC_POSITION_EVEN)),
                reinterpret_cast<vector_uint16_t>(asc_float2half_rn(vo, m32, ASC_POSITION_ODD)), m16);
})ASC");
  } else {
    cb.line(R"ASC(
__simd_callee__ inline vector_float wino_u16_to_f32_even(vector_uint16_t v, vector_bool m16) { return asc_bfloat162float(reinterpret_cast<vector_bfloat16_t>(v), m16, ASC_POSITION_EVEN); }
__simd_callee__ inline vector_float wino_u16_to_f32_odd(vector_uint16_t v, vector_bool m16) { return asc_bfloat162float(reinterpret_cast<vector_bfloat16_t>(v), m16, ASC_POSITION_ODD); }
__simd_callee__ inline vector_float wino_unpack_f32(__ubuf__ bfloat16_t* s, vector_bool m32) { return asc_bfloat162float(asc_loadalign_unpack(s), m32, ASC_POSITION_EVEN); }
__simd_callee__ inline vector_uint16_t wino_pack_eo(vector_float ve, vector_float vo, vector_bool m32, vector_bool m16) {
  return asc_or(reinterpret_cast<vector_uint16_t>(asc_float2bfloat16_rn(ve, m32, ASC_POSITION_EVEN)),
                reinterpret_cast<vector_uint16_t>(asc_float2bfloat16_rn(vo, m32, ASC_POSITION_ODD)), m16);
})ASC");
  }

  cb.line(R"ASC(
__simd_vf__ inline void wino_build_idx16_vf(
    __ubuf__ uint16_t* ub_idx16, __ubuf__ int16_t* ub_ghw, __ubuf__ int16_t* ub_th2,
    __ubuf__ int16_t* ub_tw2, int32_t H_sp, int32_t W_sp) {
  uint32_t c16 = 128u;
  vector_bool m16 = asc_update_mask_b16(c16);
  vector_int16_t vz = asc_duplicate_scalar(static_cast<int16_t>(0));
  vector_int16_t vh = asc_duplicate_scalar(static_cast<int16_t>(H_sp));
  vector_int16_t vw = asc_duplicate_scalar(static_cast<int16_t>(W_sp));
  vector_int16_t vzs = asc_duplicate_scalar(static_cast<int16_t>(3136));
  for (int32_t v = 0; v < 7; ++v) {
    int32_t off = v * 128;
    vector_int16_t vghw = asc_loadalign(ub_ghw + off);
    vector_int16_t vth2 = asc_loadalign(ub_th2 + off);
    vector_int16_t vtw2 = asc_loadalign(ub_tw2 + off);
    vector_bool m_valid_slot = asc_ge(vghw, vz, m16);
    #pragma unroll
    for (int32_t r = 0; r < 4; ++r) {
      vector_int16_t vih = asc_add_scalar(vth2, static_cast<int16_t>(r - 1), m16);
      vector_bool mh = asc_and(m_valid_slot, asc_and(asc_ge(vih, vz, m16), asc_lt(vih, vh, m16), m16), m16);
      vector_int16_t vrow = asc_add(vghw, asc_mul(vih, vw, m16), m16);
      #pragma unroll
      for (int32_t c = 0; c < 4; ++c) {
        vector_int16_t viw = asc_add_scalar(vtw2, static_cast<int16_t>(c - 1), m16);
        vector_bool mok = asc_and(mh, asc_and(asc_ge(viw, vz, m16), asc_lt(viw, vw, m16), m16), m16);
        vector_int16_t vout = asc_select(asc_add(vrow, viw, m16), vzs, mok);
        asc_storealign(ub_idx16 + (r * 4 + c) * 896 + off, reinterpret_cast<vector_uint16_t>(vout), m16);
      }
    }
  }
}
__simd_vf__ inline void wino_build_idx9_vf(__ubuf__ uint16_t* ub_idx9, __ubuf__ int16_t* ub_0_127) {
  uint32_t c16 = 128u;
  vector_bool m16 = asc_update_mask_b16(c16);
  vector_int16_t vl9 = asc_mul(asc_loadalign(ub_0_127), asc_duplicate_scalar(static_cast<int16_t>(9)), m16);
  #pragma unroll
  for (int32_t k = 0; k < 9; ++k) {
    asc_storealign(ub_idx9 + k * 128, reinterpret_cast<vector_uint16_t>(asc_add_scalar(vl9, static_cast<int16_t>(k), m16)), m16);
  }
}
__simd_vf__ inline void wino_zero_u16_128_vf(__ubuf__ uint16_t* dst) {
  uint32_t c16 = 128u; vector_bool m16 = asc_update_mask_b16(c16);
  asc_storealign(dst, asc_duplicate_scalar(static_cast<uint16_t>(0)), m16);
})ASC");
  if (hasBias) {
    cb.line("__simd_vf__ inline void wino_bias_f32_vf(__ubuf__ float* d, __ubuf__ " + inTy +
            "* s, int32_t Co) { uint32_t c32=64u; vector_bool m32=asc_update_mask_b32(c32); "
            "for (int32_t i=0;i<Co;i+=64) asc_storealign(d+i,wino_unpack_f32(s+i,m32),m32); }");
  }

  cb.line(R"ASC(
__simd_vf__ inline void wino_flt_row_t_vf(__ubuf__ float* ub_t, __ubuf__ uint16_t* ub_w, __ubuf__ uint16_t* ub_idx9, int32_t Ci) {
  uint32_t c16 = 128u, c32 = 64u;
  vector_bool m16 = asc_update_mask_b16(c16), m32 = asc_update_mask_b32(c32);
  for (int32_t c0 = 0; c0 < Ci; c0 += 128) {
    __ubuf__ uint16_t* ws = ub_w + c0 * 9;
    for (int32_t col = 0; col < 3; ++col) {
      vector_uint16_t r0 = asc_gather(ws, asc_loadalign(ub_idx9 + (0 * 3 + col) * 128), m16);
      vector_uint16_t r1 = asc_gather(ws, asc_loadalign(ub_idx9 + (1 * 3 + col) * 128), m16);
      vector_uint16_t r2 = asc_gather(ws, asc_loadalign(ub_idx9 + (2 * 3 + col) * 128), m16);
      vector_float g0 = wino_u16_to_f32_even(r0, m16), g1 = wino_u16_to_f32_even(r1, m16), g2 = wino_u16_to_f32_even(r2, m16);
      vector_float s02 = asc_add(g0, g2, m32);
      asc_storealign(ub_t + ((0 * 3 + col) * 512) + c0, g0, m32);
      asc_storealign(ub_t + ((1 * 3 + col) * 512) + c0, asc_mul_scalar(asc_add(s02, g1, m32), 0.5f, m32), m32);
      asc_storealign(ub_t + ((2 * 3 + col) * 512) + c0, asc_mul_scalar(asc_sub(s02, g1, m32), 0.5f, m32), m32);
      asc_storealign(ub_t + ((3 * 3 + col) * 512) + c0, g2, m32);
      g0 = wino_u16_to_f32_odd(r0, m16); g1 = wino_u16_to_f32_odd(r1, m16); g2 = wino_u16_to_f32_odd(r2, m16);
      s02 = asc_add(g0, g2, m32);
      asc_storealign(ub_t + ((0 * 3 + col) * 512) + c0 + 64, g0, m32);
      asc_storealign(ub_t + ((1 * 3 + col) * 512) + c0 + 64, asc_mul_scalar(asc_add(s02, g1, m32), 0.5f, m32), m32);
      asc_storealign(ub_t + ((2 * 3 + col) * 512) + c0 + 64, asc_mul_scalar(asc_sub(s02, g1, m32), 0.5f, m32), m32);
      asc_storealign(ub_t + ((3 * 3 + col) * 512) + c0 + 64, g2, m32);
    }
  }
}

__simd_vf__ inline void wino_flt_col_u_vf(__ubuf__ uint16_t* ub_u, __ubuf__ float* ub_t, int32_t Ci) {
  uint32_t c16 = 128u, c32 = 64u;
  vector_bool m16 = asc_update_mask_b16(c16), m32 = asc_update_mask_b32(c32);
  for (int32_t c0 = 0; c0 < Ci; c0 += 128) {
    for (int32_t i = 0; i < 4; ++i) {
      vector_float t0e = asc_loadalign(ub_t + ((i * 3 + 0) * 512) + c0);
      vector_float t1e = asc_loadalign(ub_t + ((i * 3 + 1) * 512) + c0);
      vector_float t2e = asc_loadalign(ub_t + ((i * 3 + 2) * 512) + c0);
      vector_float t0o = asc_loadalign(ub_t + ((i * 3 + 0) * 512) + c0 + 64);
      vector_float t1o = asc_loadalign(ub_t + ((i * 3 + 1) * 512) + c0 + 64);
      vector_float t2o = asc_loadalign(ub_t + ((i * 3 + 2) * 512) + c0 + 64);
      vector_float se = asc_add(t0e, t2e, m32), so = asc_add(t0o, t2o, m32);
      asc_storealign(ub_u + (i * 4 + 0) * Ci + c0, wino_pack_eo(t0e, t0o, m32, m16), m16);
      asc_storealign(ub_u + (i * 4 + 1) * Ci + c0, wino_pack_eo(asc_mul_scalar(asc_add(se, t1e, m32), 0.5f, m32), asc_mul_scalar(asc_add(so, t1o, m32), 0.5f, m32), m32, m16), m16);
      asc_storealign(ub_u + (i * 4 + 2) * Ci + c0, wino_pack_eo(asc_mul_scalar(asc_sub(se, t1e, m32), 0.5f, m32), asc_mul_scalar(asc_sub(so, t1o, m32), 0.5f, m32), m32, m16), m16);
      asc_storealign(ub_u + (i * 4 + 3) * Ci + c0, wino_pack_eo(t2e, t2o, m32, m16), m16);
    }
  }
}

__simd_vf__ inline void wino_in_fused_vf(__ubuf__ uint16_t* ub_v, __ubuf__ float* ub_tmp8k, __ubuf__ uint16_t* ub_x, __ubuf__ uint16_t* ub_idx16) {
  uint32_t c16 = 128u, c32 = 64u;
  vector_bool m16 = asc_update_mask_b16(c16), m32 = asc_update_mask_b32(c32);
  for (int32_t v = 0; v < 7; ++v) {
    const int32_t off16 = v * 128;
    #pragma unroll
    for (int32_t c = 0; c < 4; ++c) {
      vector_uint16_t r0 = asc_gather(ub_x, asc_loadalign(ub_idx16 + (0 * 4 + c) * 896 + off16), m16);
      vector_uint16_t r1 = asc_gather(ub_x, asc_loadalign(ub_idx16 + (1 * 4 + c) * 896 + off16), m16);
      vector_uint16_t r2 = asc_gather(ub_x, asc_loadalign(ub_idx16 + (2 * 4 + c) * 896 + off16), m16);
      vector_uint16_t r3 = asc_gather(ub_x, asc_loadalign(ub_idx16 + (3 * 4 + c) * 896 + off16), m16);
      vector_float d0 = wino_u16_to_f32_even(r0, m16), d1 = wino_u16_to_f32_even(r1, m16), d2 = wino_u16_to_f32_even(r2, m16), d3 = wino_u16_to_f32_even(r3, m16);
      asc_storealign(ub_tmp8k + (0 * 4 + c) * 128, asc_sub(d0, d2, m32), m32);
      asc_storealign(ub_tmp8k + (1 * 4 + c) * 128, asc_add(d1, d2, m32), m32);
      asc_storealign(ub_tmp8k + (2 * 4 + c) * 128, asc_sub(d2, d1, m32), m32);
      asc_storealign(ub_tmp8k + (3 * 4 + c) * 128, asc_sub(d1, d3, m32), m32);
      d0 = wino_u16_to_f32_odd(r0, m16); d1 = wino_u16_to_f32_odd(r1, m16); d2 = wino_u16_to_f32_odd(r2, m16); d3 = wino_u16_to_f32_odd(r3, m16);
      asc_storealign(ub_tmp8k + (0 * 4 + c) * 128 + 64, asc_sub(d0, d2, m32), m32);
      asc_storealign(ub_tmp8k + (1 * 4 + c) * 128 + 64, asc_add(d1, d2, m32), m32);
      asc_storealign(ub_tmp8k + (2 * 4 + c) * 128 + 64, asc_sub(d2, d1, m32), m32);
      asc_storealign(ub_tmp8k + (3 * 4 + c) * 128 + 64, asc_sub(d1, d3, m32), m32);
    }
    asc_mem_bar(VST_VLD);
    #pragma unroll
    for (int32_t r = 0; r < 4; ++r) {
      vector_float t0e = asc_loadalign(ub_tmp8k + (r * 4 + 0) * 128), t1e = asc_loadalign(ub_tmp8k + (r * 4 + 1) * 128);
      vector_float t2e = asc_loadalign(ub_tmp8k + (r * 4 + 2) * 128), t3e = asc_loadalign(ub_tmp8k + (r * 4 + 3) * 128);
      vector_float t0o = asc_loadalign(ub_tmp8k + (r * 4 + 0) * 128 + 64), t1o = asc_loadalign(ub_tmp8k + (r * 4 + 1) * 128 + 64);
      vector_float t2o = asc_loadalign(ub_tmp8k + (r * 4 + 2) * 128 + 64), t3o = asc_loadalign(ub_tmp8k + (r * 4 + 3) * 128 + 64);
      asc_storealign(ub_v + (r * 4 + 0) * 896 + off16, wino_pack_eo(asc_sub(t0e, t2e, m32), asc_sub(t0o, t2o, m32), m32, m16), m16);
      asc_storealign(ub_v + (r * 4 + 1) * 896 + off16, wino_pack_eo(asc_add(t1e, t2e, m32), asc_add(t1o, t2o, m32), m32, m16), m16);
      asc_storealign(ub_v + (r * 4 + 2) * 896 + off16, wino_pack_eo(asc_sub(t2e, t1e, m32), asc_sub(t2o, t1o, m32), m32, m16), m16);
      asc_storealign(ub_v + (r * 4 + 3) * 896 + off16, wino_pack_eo(asc_sub(t1e, t3e, m32), asc_sub(t1o, t3o, m32), m32, m16), m16);
    }
    asc_mem_bar(VLD_VST);
  }
})ASC");

  cb.open("__simd_vf__ inline void wino_out_fused_vf(__ubuf__ uint16_t* ub_y, __ubuf__ uint16_t* ub_eo, __ubuf__ " + inTy +
          "* ub_m, __ubuf__ uint16_t* ub_perm, float bval)");
  cb.line("uint32_t c16 = 128u, c32 = 64u; vector_bool m16 = asc_update_mask_b16(c16), m32 = asc_update_mask_b32(c32); vector_float vz = asc_duplicate_scalar(0.0f); (void)vz;");
  cb.open("for (int32_t k = 0; k < 13; ++k)");
  cb.line("const int32_t off = k * 64;");
  cb.line("vector_float m0=wino_unpack_f32(ub_m+0*896+off,m32), m1=wino_unpack_f32(ub_m+4*896+off,m32), m2=wino_unpack_f32(ub_m+8*896+off,m32), m3=wino_unpack_f32(ub_m+12*896+off,m32);");
  cb.line("vector_float y00=asc_add_scalar(asc_add(asc_add(m0,m1,m32),m2,m32),bval,m32), y10=asc_add_scalar(asc_sub(asc_sub(m1,m2,m32),m3,m32),bval,m32);");
  cb.line("m0=wino_unpack_f32(ub_m+1*896+off,m32); m1=wino_unpack_f32(ub_m+5*896+off,m32); m2=wino_unpack_f32(ub_m+9*896+off,m32); m3=wino_unpack_f32(ub_m+13*896+off,m32);");
  cb.line("vector_float s0=asc_add(asc_add(m0,m1,m32),m2,m32), s1=asc_sub(asc_sub(m1,m2,m32),m3,m32); y00=asc_add(y00,s0,m32); y10=asc_add(y10,s1,m32); vector_float y01=asc_add_scalar(s0,bval,m32), y11=asc_add_scalar(s1,bval,m32);");
  cb.line("m0=wino_unpack_f32(ub_m+2*896+off,m32); m1=wino_unpack_f32(ub_m+6*896+off,m32); m2=wino_unpack_f32(ub_m+10*896+off,m32); m3=wino_unpack_f32(ub_m+14*896+off,m32);");
  cb.line("s0=asc_add(asc_add(m0,m1,m32),m2,m32); s1=asc_sub(asc_sub(m1,m2,m32),m3,m32); y00=asc_add(y00,s0,m32); y10=asc_add(y10,s1,m32); y01=asc_sub(y01,s0,m32); y11=asc_sub(y11,s1,m32);");
  cb.line("m0=wino_unpack_f32(ub_m+3*896+off,m32); m1=wino_unpack_f32(ub_m+7*896+off,m32); m2=wino_unpack_f32(ub_m+11*896+off,m32); m3=wino_unpack_f32(ub_m+15*896+off,m32);");
  cb.line("s0=asc_add(asc_add(m0,m1,m32),m2,m32); s1=asc_sub(asc_sub(m1,m2,m32),m3,m32); y01=asc_sub(y01,s0,m32); y11=asc_sub(y11,s1,m32);");
  if (fuseRelu) cb.line("y00=asc_max(y00,vz,m32); y01=asc_max(y01,vz,m32); y10=asc_max(y10,vz,m32); y11=asc_max(y11,vz,m32);");
  cb.line("asc_storealign(ub_eo+0*1664+k*128,wino_pack_eo(y00,y01,m32,m16),m16); asc_storealign(ub_eo+1*1664+k*128,wino_pack_eo(y10,y11,m32,m16),m16);");
  cb.close();
  cb.line("asc_mem_bar(VST_VLD); for (int32_t q=0;q<3200;q+=128) asc_storealign(ub_y+q,asc_gather(ub_eo,asc_loadalign(ub_perm+q),m16),m16);");
  cb.close();

  // Persistent kernel helpers (Filter / Input / Output / AIC Batched GEMM)
  cb.open("__aicore__ inline void wino_run_filter(__gm__ " + inTy + "* W, __gm__ " + inTy +
          "* U, __ubuf__ uint16_t* ub_idx9, int32_t Co, int32_t Ci, int32_t aid, int32_t agrid)");
  cb.line("constexpr uint32_t kWB=9216u, kUBase=18432u, kUB=16384u; __ubuf__ float* ub_t=(__ubuf__ float*)51200; int64_t up=static_cast<int64_t>(Co)*Ci;");
  cb.line("asc_sync_notify(PIPE_MTE3,PIPE_MTE2,static_cast<event_t>(0)); asc_sync_notify(PIPE_MTE3,PIPE_MTE2,static_cast<event_t>(1)); int32_t step=0;");
  cb.open("for (int32_t co=aid; co<Co; co+=agrid, ++step)");
  cb.line("uint8_t s=static_cast<uint8_t>(step&1); __ubuf__ uint16_t* ub_w=(__ubuf__ uint16_t*)(static_cast<uintptr_t>(static_cast<uint32_t>(s)*kWB)); __ubuf__ uint16_t* ub_u=(__ubuf__ uint16_t*)(static_cast<uintptr_t>(kUBase+static_cast<uint32_t>(s)*kUB));");
  cb.line("asc_sync_wait(PIPE_MTE3,PIPE_MTE2,static_cast<event_t>(s)); asc_copy_gm2ub_align((__ubuf__ uint8_t*)ub_w,(__gm__ uint8_t*)(W+static_cast<int64_t>(co)*Ci*9),1,static_cast<uint32_t>(Ci*9*2),0,0,false,asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,0,0);");
  emitPipeSync(cb, "PIPE_MTE2", "PIPE_V", "s");
  cb.line("asc_vf_call<wino_flt_row_t_vf>(ub_t,ub_w,ub_idx9,Ci); asc_sync_pipe(PIPE_V); asc_vf_call<wino_flt_col_u_vf>(ub_u,ub_t,Ci);");
  emitPipeSync(cb, "PIPE_V", "PIPE_MTE3", "s");
  cb.line("asc_copy_ub2gm_align((__gm__ uint8_t*)(U+static_cast<int64_t>(co)*Ci),(__ubuf__ uint8_t*)ub_u,16,static_cast<uint32_t>(Ci*2),asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,static_cast<uint64_t>(up)*2,static_cast<uint32_t>(Ci*2)); asc_sync_notify(PIPE_MTE3,PIPE_MTE2,static_cast<event_t>(s));");
  cb.close();
  cb.line("asc_sync_wait(PIPE_MTE3,PIPE_MTE2,static_cast<event_t>(0)); asc_sync_wait(PIPE_MTE3,PIPE_MTE2,static_cast<event_t>(1));");
  cb.close();

  cb.open("__aicore__ inline void wino_run_in(__gm__ " + inTy + "* Xc, __gm__ " + inTy +
          "* Vb, __ubuf__ uint16_t* ub_idx16, int32_t N_sub, int32_t Ci, int32_t H_sp, int32_t W_sp, int32_t P_str, int32_t aid, int32_t agrid)");
  cb.line("int32_t tpi=(H_sp>>1)*(W_sp>>1), g_img=784/tpi, ng_cnt=N_sub/g_img, tot=Ci*ng_cnt, hw=H_sp*W_sp; int64_t xs=static_cast<int64_t>(Ci)*hw, vs=static_cast<int64_t>(Ci)*P_str; __ubuf__ float* ub_tmp=(__ubuf__ float*)70144;");
  cb.line("asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(0)); asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(1)); asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(0)); asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(1)); int32_t step=0;");
  cb.open("for (int32_t u=aid; u<tot; u+=agrid, ++step)");
  cb.line("uint8_t s=static_cast<uint8_t>(step&1); int32_t ci=u/ng_cnt, ng=u-ci*ng_cnt, n0=ng*g_img;");
  cb.line("__ubuf__ uint16_t* ub_x=(__ubuf__ uint16_t*)(static_cast<uintptr_t>(211456u+static_cast<uint32_t>(s)*6400u)); __ubuf__ uint16_t* ub_v=(__ubuf__ uint16_t*)(static_cast<uintptr_t>(12800u+static_cast<uint32_t>(s)*28672u));");
  cb.line("asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(s)); asc_copy_gm2ub_align((__ubuf__ uint8_t*)ub_x,(__gm__ uint8_t*)(Xc+static_cast<int64_t>(n0)*xs+static_cast<int64_t>(ci)*hw),static_cast<uint32_t>(g_img),static_cast<uint32_t>(hw*2),0,0,false,asc_load_l2_cache_mode::NOTALLOC_KEEP,static_cast<uint64_t>(xs)*2,static_cast<uint32_t>(hw*2));");
  emitPipeSync(cb, "PIPE_MTE2", "PIPE_V", "s");
  cb.line("asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(s)); asc_vf_call<wino_in_fused_vf>(ub_v,ub_tmp,ub_x,ub_idx16); asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(s));");
  emitPipeSync(cb, "PIPE_V", "PIPE_MTE3", "s");
  cb.line("asc_copy_ub2gm_align((__gm__ uint8_t*)(Vb+static_cast<int64_t>(ci)*P_str+static_cast<int64_t>(ng)*784),(__ubuf__ uint8_t*)ub_v,16,784*2,asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,static_cast<uint64_t>(vs)*2,896*2); asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(s));");
  cb.close();
  cb.line("asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(0)); asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(1)); asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(0)); asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(1));");
  cb.close();

  cb.open("__aicore__ inline void wino_run_out(__gm__ " + inTy + "* Mb, __gm__ " + inTy +
          "* Yc, __ubuf__ float* ub_bf, __ubuf__ uint16_t* ub_perm, int32_t N_sub, int32_t Co, int32_t H_sp, int32_t W_sp, int32_t P_str, int32_t aid, int32_t agrid)");
  cb.line("int32_t tpi=(H_sp>>1)*(W_sp>>1), g_img=784/tpi, ng_cnt=N_sub/g_img, tot=Co*ng_cnt, hw=H_sp*W_sp; int64_t ys=static_cast<int64_t>(Co)*hw, ms=static_cast<int64_t>(Co)*P_str; __ubuf__ uint16_t* ub_eo=(__ubuf__ uint16_t*)96768; (void)ub_bf;");
  cb.line("asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(0)); asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(1)); asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(0)); asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(1)); int32_t step=0;");
  cb.open("for (int32_t u=aid; u<tot; u+=agrid, ++step)");
  cb.line("uint8_t s=static_cast<uint8_t>(step&1); int32_t co=u/ng_cnt, ng=u-co*ng_cnt, n0=ng*g_img; float bval=" + std::string(hasBias ? "ub_bf[co];" : "0.0f;"));
  cb.line("__ubuf__ " + inTy + "* ub_m=(__ubuf__ " + inTy + "*)(static_cast<uintptr_t>(static_cast<uint32_t>(s)*28672u)); __ubuf__ uint16_t* ub_y=(__ubuf__ uint16_t*)(static_cast<uintptr_t>(57344u+static_cast<uint32_t>(s)*6400u));");
  cb.line("asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(s)); asc_copy_gm2ub_align((__ubuf__ uint8_t*)ub_m,(__gm__ uint8_t*)(Mb+static_cast<int64_t>(co)*P_str+static_cast<int64_t>(ng)*784),16,784*2,0,0,false,asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,static_cast<uint64_t>(ms)*2,896*2);");
  emitPipeSync(cb, "PIPE_MTE2", "PIPE_V", "s");
  cb.line("asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(s)); asc_vf_call<wino_out_fused_vf>(ub_y,ub_eo,ub_m,ub_perm,bval); asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(s));");
  emitPipeSync(cb, "PIPE_V", "PIPE_MTE3", "s");
  cb.line("asc_copy_ub2gm_align((__gm__ uint8_t*)(Yc+static_cast<int64_t>(n0)*ys+static_cast<int64_t>(co)*hw),(__ubuf__ uint8_t*)ub_y,static_cast<uint32_t>(g_img),static_cast<uint32_t>(hw*2),asc_store_l2_cache_mode::NOTALLOC_CLEAN,static_cast<uint64_t>(ys)*2,static_cast<uint32_t>(hw*2)); asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(s));");
  cb.close();
  cb.line("asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(0)); asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(1)); asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(0)); asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(1));");
  cb.close();

  cb.open("__aicore__ inline void wino_run_aic_gemm(__gm__ " + inTy + "* U, __gm__ " + inTy + "* Vb, __gm__ " + inTy +
          "* Mb, int32_t Co, int32_t Ci, int32_t P_str, int32_t bid, int32_t grid)");
  cb.line("constexpr int32_t BM=256, BN=112, BK=64, L1_STAGES=8, L1_A_ELEMS=BM*BK, L1_B_ELEMS=BK*BN, L1_STAGE_ELEMS=L1_A_ELEMS+L1_B_ELEMS, L0_HALF_ELEMS=16384, L0C_STAGE_ELEMS=BM*BN;");
  cb.line("int32_t tm_c=Co/BM, tn_c=P_str/BN, tpa=tm_c*tn_c, tot=16*tpa, num_k=Ci/BK; int64_t us=static_cast<int64_t>(Co)*Ci; int64_t vs=static_cast<int64_t>(Ci)*P_str; int64_t ms=static_cast<int64_t>(Co)*P_str;");
  cb.line("__cbuf__ " + inTy + "* l1_base=(__cbuf__ " + inTy + "*)0; __ca__ " + inTy + "* l0a_base=(__ca__ " + inTy + "*)0; __cb__ " + inTy + "* l0b_base=(__cb__ " + inTy + "*)0; __cc__ float* l0c_base=(__cc__ float*)0;");
  cb.line("#pragma unroll\n  for (uint8_t s=0;s<L1_STAGES;++s) asc_sync_notify(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(s));");
  cb.line("asc_sync_notify(PIPE_FIX,PIPE_M,static_cast<event_t>(0)); asc_sync_notify(PIPE_FIX,PIPE_M,static_cast<event_t>(1)); int32_t l1_step=0, tile_step=0;");
  cb.open("for (int32_t tid=bid; tid<tot; tid+=grid, ++tile_step)");
  cb.line("int32_t alpha=tid/tpa, rem=tid-alpha*tpa, tm=rem%tm_c, tn=rem/tm_c; uint8_t slot=static_cast<uint8_t>(tile_step&1); __cc__ float* l0c=l0c_base+static_cast<int32_t>(slot)*L0C_STAGE_ELEMS;");
  cb.line("__gm__ " + inTy + "* u_gm=U+static_cast<int64_t>(alpha)*us+static_cast<int64_t>(tm)*BM*Ci; __gm__ " + inTy + "* v_gm=Vb+static_cast<int64_t>(alpha)*vs+static_cast<int64_t>(tn)*BN;");
  cb.open("for (int32_t k=0; k<num_k; ++k, ++l1_step)");
  cb.line("uint8_t s=static_cast<uint8_t>(l1_step&(L1_STAGES-1)), l0s=static_cast<uint8_t>(l1_step&1); __cbuf__ " + inTy + "* l1_a=l1_base+static_cast<int32_t>(s)*L1_STAGE_ELEMS; __cbuf__ " + inTy + "* l1_b=l1_a+L1_A_ELEMS;");
  cb.line("__ca__ " + inTy + "* l0a=l0a_base+static_cast<int32_t>(l0s)*L0_HALF_ELEMS; __cb__ " + inTy + "* l0b=l0b_base+static_cast<int32_t>(l0s)*L0_HALF_ELEMS;");
  cb.line("asc_sync_wait(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(s)); phylon_gm2l1_nd2nz(l1_a,u_gm+static_cast<int64_t>(k)*BK,BM,BK,static_cast<uint64_t>(Ci),asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,BM);");
  cb.line("phylon_gm2l1_dn2nz(l1_b,v_gm+static_cast<int64_t>(k)*BK*P_str,BK,BN,static_cast<uint64_t>(P_str),(tm_c==1)?asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM:asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,BN);");
  emitPipeSync(cb, "PIPE_MTE2", "PIPE_MTE1", "s");
  cb.line("asc_lock(PIPE_MTE1,l0s,ASC_LOCK_BLOCK); asc_copy_l12l0a(l0a,l1_a,0,0,16,4,16,16); asc_copy_l12l0b(l0b,l1_b,0,0,7,4,7,7); asc_unlock(PIPE_MTE1,l0s,ASC_LOCK_BLOCK); asc_sync_notify(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(s));");
  cb.line("if (k==0) asc_sync_wait(PIPE_FIX,PIPE_M,static_cast<event_t>(slot)); asc_lock(PIPE_M,l0s,ASC_LOCK_BLOCK); asc_mmad(l0c,l0a,l0b,BM,BK,BN,(k+1==num_k)?asc_unit_flag_mode::ENABLE_UPDATE:asc_unit_flag_mode::ENABLE_KEEP,true,false,k==0); asc_unlock(PIPE_M,l0s,ASC_LOCK_BLOCK);");
  cb.close();
  cb.line("asc_set_l0c_copy_nz_para(1,0,0); asc_copy_l0c2gm(Mb+static_cast<int64_t>(alpha)*ms+static_cast<int64_t>(tm)*BM*P_str+static_cast<int64_t>(tn)*BN,l0c,BN,BM,static_cast<uint32_t>(P_str),BM,asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,asc_unit_flag_mode::ENABLE_UPDATE," + qm + ",asc_relu_pre_mode::NONE,false,true,false,false); asc_sync_notify(PIPE_FIX,PIPE_M,static_cast<event_t>(slot));");
  cb.close();
  cb.line("#pragma unroll\n  for (uint8_t s=0;s<L1_STAGES;++s) asc_sync_wait(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(s));");
  cb.line("asc_sync_wait(PIPE_FIX,PIPE_M,static_cast<event_t>(0)); asc_sync_wait(PIPE_FIX,PIPE_M,static_cast<event_t>(1));");
  cb.close();

  // Persistent entry: buf_0=X, buf_1=W, buf_2=Bias, buf_3=Y, buf_4=WS, arg_0=N*H*W, arg_1=Co
  cb.open(buildConvSig("__mix__(1, 2)", fnName, params));
  cb.line("asc_init(); constexpr int32_t H_SP=" + I(H) + ", W_SP=" + I(W) + ", CI=" + I(Ci) +
          ", HW=H_SP*W_SP, TPI=(H_SP>>1)*(W_SP>>1), G_IMG=784/TPI;");
  cb.line("int32_t N_batch=arg_0/HW, Co=arg_1, N_sub=(H_SP==56)?((N_batch%2==0)?2:1):G_IMG;");
  cb.line("int32_t num_chunks=N_batch/N_sub, P_sub=N_sub*TPI, P_str=((P_sub+111)/112)*112;");
  cb.line("int64_t u_elems=static_cast<int64_t>(16)*Co*CI; int64_t v_buf_elems=static_cast<int64_t>(16)*CI*P_str; int64_t m_buf_elems=static_cast<int64_t>(16)*Co*P_str;");
  cb.line("__gm__ " + inTy + "* U_ws=buf_4; __gm__ " + inTy + "* V_ws=U_ws+u_elems; __gm__ " + inTy + "* M_ws=V_ws+static_cast<int64_t>(2)*v_buf_elems;");
  cb.line("int64_t x_ce=static_cast<int64_t>(N_sub)*CI*HW; int64_t y_ce=static_cast<int64_t>(N_sub)*Co*HW; int32_t bid=static_cast<int32_t>(block_idx), grid=static_cast<int32_t>(block_num);");

  cb.open("if ASC_IS_AIC");
  cb.line("phylon_aic_wait_both(PIPE_MTE2,14ull);");
  cb.open("for (int32_t c=0; c<num_chunks; ++c)");
  cb.line("int64_t buf=static_cast<int64_t>(c&1); int64_t f_aic=c&7; uint64_t im=8ull+static_cast<uint64_t>(c&3), iv=static_cast<uint64_t>(c&3);");
  cb.line("wino_run_aic_gemm(U_ws,V_ws+buf*v_buf_elems,M_ws+buf*m_buf_elems,Co,CI,P_str,bid,grid);");
  cb.line("asc_sync_inter_arrive(PIPE_FIX,f_aic); asc_sync_inter_wait(PIPE_FIX,f_aic); phylon_aic_signal_both(PIPE_FIX,im);");
  cb.line("if (c+1<num_chunks) phylon_aic_wait_both(PIPE_MTE2,iv);");
  cb.close(); cb.close();

  cb.open("if ASC_IS_AIV");
  cb.line("int32_t sid=static_cast<int32_t>(asc_get_sub_block_id()), aid=bid*2+sid, agrid=grid*2;");
  cb.line("__ubuf__ uint16_t *ub_idx16=(__ubuf__ uint16_t*)172032, *ub_perm=(__ubuf__ uint16_t*)200704, *ub_idx9=(__ubuf__ uint16_t*)209152, *ub_x0=(__ubuf__ uint16_t*)211456, *ub_x1=(__ubuf__ uint16_t*)217856;");
  cb.line("__ubuf__ float* ub_bf=(__ubuf__ float*)207104;");
  // Build the 3 tiny LUTs on-device ONCE at prologue (0 extra kernel args!)
  // Zero-divide nested-loop tiny table init (~3 KiB) + 128-lane SIMD expansion of ub_idx16 & ub_idx9 (<3 us total!)
  cb.line("constexpr int32_t TH_C=H_SP>>1, TW_C=W_SP>>1; __ubuf__ int16_t *ub_ghw=(__ubuf__ int16_t*)102400, *ub_th2=(__ubuf__ int16_t*)104192, *ub_tw2=(__ubuf__ int16_t*)105984, *ub_0_127=(__ubuf__ int16_t*)107776;");
  cb.line("for (int32_t l=0;l<128;++l) ub_0_127[l]=static_cast<int16_t>(l);");
  cb.line("int32_t ii=0; for (int32_t g=0;g<G_IMG;++g) for (int32_t th=0;th<TH_C;++th) for (int32_t tw=0;tw<TW_C;++tw,++ii) { ub_ghw[ii]=static_cast<int16_t>(g*HW); ub_th2[ii]=static_cast<int16_t>(th*2); ub_tw2[ii]=static_cast<int16_t>(tw*2); }");
  cb.line("for (;ii<896;++ii) { ub_ghw[ii]=-1; ub_th2[ii]=0; ub_tw2[ii]=0; }");
  cb.line("int32_t pp=0; for (int32_t rg=0;rg<G_IMG*H_SP;++rg) { uint16_t rb=static_cast<uint16_t>(((rg&1)?1664:0)+(rg>>1)*W_SP); for (int32_t cl=0;cl<W_SP;++cl,++pp) ub_perm[pp]=static_cast<uint16_t>(rb+cl); }");
  cb.line("for (;pp<3200;++pp) ub_perm[pp]=0u;");
  cb.line("asc_dcci_entire_ub();");
  emitPipeSync(cb, "PIPE_S", "PIPE_V", "2");
  cb.line("asc_vf_call<wino_build_idx9_vf>(ub_idx9,ub_0_127); asc_vf_call<wino_build_idx16_vf>(ub_idx16,ub_ghw,ub_th2,ub_tw2,H_SP,W_SP);");
  cb.line("asc_vf_call<wino_zero_u16_128_vf>(ub_x0+3072); asc_vf_call<wino_zero_u16_128_vf>(ub_x1+3072); asc_sync_pipe(PIPE_V);");
  if (hasBias) {
    cb.line("__ubuf__ " + inTy + "* ub_br=(__ubuf__ " + inTy + "*)0; asc_copy_gm2ub_align((__ubuf__ uint8_t*)ub_br,(__gm__ uint8_t*)buf_2,1,static_cast<uint32_t>(Co*2),0,0,false,asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,0,0);");
    emitPipeSync(cb, "PIPE_MTE2", "PIPE_V", "2");
    cb.line("asc_vf_call<wino_bias_f32_vf>(ub_bf,ub_br,Co);");
    emitPipeSync(cb, "PIPE_V", "PIPE_S", "2");
    emitPipeSync(cb, "PIPE_V", "PIPE_MTE2", "2");
  } else {
    emitPipeSync(cb, "PIPE_V", "PIPE_MTE2", "2");
    emitPipeSync(cb, "PIPE_MTE2", "PIPE_V", "2");
  }
  cb.line("wino_run_filter(buf_1,U_ws,ub_idx9,Co,CI,aid,agrid); wino_run_in(buf_0,V_ws,ub_idx16,N_sub,CI,H_SP,W_SP,P_str,aid,agrid);");
  cb.line("asc_sync_inter_arrive(PIPE_MTE3,14); asc_sync_inter_wait(PIPE_MTE3,14); phylon_intra_arrive(PIPE_MTE3,14ull);");
  cb.open("for (int32_t c=0; c<num_chunks; ++c)");
  cb.line("int64_t prev=static_cast<int64_t>((c&1)^1); int64_t nxt=prev; int64_t f_aiv=c&7; uint64_t iv=static_cast<uint64_t>(c&3), im=8ull+static_cast<uint64_t>(c&3);");
  cb.line("if (c>0) wino_run_out(M_ws+prev*m_buf_elems,buf_3+static_cast<int64_t>(c-1)*y_ce,ub_bf,ub_perm,N_sub,Co,H_SP,W_SP,P_str,aid,agrid);");
  cb.open("if (c+1<num_chunks)");
  cb.line("wino_run_in(buf_0+static_cast<int64_t>(c+1)*x_ce,V_ws+nxt*v_buf_elems,ub_idx16,N_sub,CI,H_SP,W_SP,P_str,aid,agrid);");
  cb.line("asc_sync_inter_arrive(PIPE_MTE3,f_aiv); asc_sync_inter_wait(PIPE_MTE3,f_aiv); phylon_intra_arrive(PIPE_MTE3,iv);");
  cb.close();
  cb.line("phylon_intra_wait(PIPE_MTE2,im);");
  cb.close();
  cb.line("wino_run_out(M_ws+static_cast<int64_t>((num_chunks-1)&1)*m_buf_elems,buf_3+static_cast<int64_t>(num_chunks-1)*y_ce,ub_bf,ub_perm,N_sub,Co,H_SP,W_SP,P_str,aid,agrid);");
  cb.close(); cb.close();

  return finishConv(cb, fnName, "mix", "SinglePassMix", "simd", dtype, 256, 112, 64, 376832, 32768, 14336,
                    229376, 224256, kUbSimdCeilingBytes, "asc950_conv2d_winograd_f2x2_3x3",
                    "emit_conv2d_winograd_f2x2_3x3",
                    "emitted M8 persistent single-dispatch Winograd F(2x2,3x3) (Law #16 transitive FFTS, fused Bias+ReLU, L1x8)",
                    "{\"regime\":\"winograd_f2x2_3x3\",\"h\":" + I(H) + ",\"w\":" + I(W) + ",\"ci\":" + I(Ci) + "}");
}

// ============================================================================
// Regime 3: Pre-Dot UB->L1 7x7 s=2 C3->64 H224 (Upgraded: single-dcci SIMD border mask!)
// ============================================================================
EmitterResult emitPreDot7x7S2(func::FuncOp fn, DictionaryAttr rplan, DictionaryAttr cplan,
                              DictionaryAttr convPlan, const llvm::SmallVector<KParam> &params) {
  std::string fnName = sanitizeIdent(fn.getSymName());
  std::string dtype = getStr(rplan, "dtype", "bf16_f32").str();
  std::string inTy = getStr(cplan, "c_type", "bfloat16_t").str();
  bool fuseRelu = getBool(convPlan, "fuse_relu");
  std::string qm = quantModeForOut(inTy);
  std::string rm = fuseRelu ? "asc_relu_pre_mode::NORMAL" : "asc_relu_pre_mode::NONE";

  AscCodeBuilder cb;
  cb.line("// Generated by Tenon MLIR 18.1.8 Ascend 950DT (dav-3510) AscConvEmitter [M8 Law #18 7x7 s=2 single-dcci]");
  emitConvCubeHelpers(cb, true, false, false);
  cb.line("__simd_vf__ inline void " + fnName + "_zero_vf(__ubuf__ uint16_t* dst, int32_t n) { uint32_t c=128u; vector_bool m=asc_update_mask_b16(c); vector_uint16_t z=asc_duplicate_scalar(static_cast<uint16_t>(0)); for (int32_t i=0;i<n;i+=128) asc_storealign(dst+i,z,m); }");
  cb.line("__simd_vf__ inline void " + fnName + "_gather_vf(__ubuf__ uint16_t* dst, __ubuf__ uint16_t* src, __ubuf__ uint16_t* idx, int32_t n) { uint32_t c=128u; vector_bool m=asc_update_mask_b16(c); for (int32_t i=0;i<n;i+=128) asc_storealign(dst+i,asc_gather(src,asc_loadalign(idx+i),m),m); }");
  // Ultra-fast SIMD LUT expander: expands 160-entry compact base/kw tables into 35,840 uint16_t indices (~1 us!)
  cb.open("__simd_vf__ inline void " + fnName + "_bidx_vf(__ubuf__ uint16_t* ub_idx, __ubuf__ uint16_t* ub_v0, __ubuf__ uint16_t* ub_kw, __ubuf__ uint16_t* ub_mod16, __ubuf__ uint16_t* ub_p2)");
  cb.line("uint32_t c=128u; vector_bool m=asc_update_mask_b16(c); vector_uint16_t vz=asc_duplicate_scalar(static_cast<uint16_t>(6048)), vs16=asc_duplicate_scalar(static_cast<uint16_t>(16));");
  cb.line("vector_uint16_t vm16=asc_loadalign(ub_mod16), vp2=asc_loadalign(ub_p2), v_r1=asc_duplicate_scalar(static_cast<uint16_t>(448));");
  cb.line("vector_bool mp0=asc_eq(vp2,asc_duplicate_scalar(static_cast<uint16_t>(0)),m), mp1=asc_eq(vp2,asc_duplicate_scalar(static_cast<uint16_t>(2)),m), mp7=asc_eq(vp2,asc_duplicate_scalar(static_cast<uint16_t>(14)),m);");
  cb.open("for (int32_t kc=0;kc<10;++kc)");
  cb.line("vector_uint16_t vbase0=asc_gather(ub_v0+kc*16,vm16,m), vkw=asc_gather(ub_kw+kc*16,vm16,m);");
  cb.line("vector_bool m_pad=asc_ge(vkw,asc_duplicate_scalar(static_cast<uint16_t>(7)),m);");
  cb.line("vector_uint16_t vs=asc_select(asc_duplicate_scalar(static_cast<uint16_t>(0)),vs16,m_pad);");
  cb.line("vector_bool m0=asc_or(m_pad,asc_or(asc_and(mp0,asc_lt(vkw,asc_duplicate_scalar(static_cast<uint16_t>(3)),m),m),asc_and(mp1,asc_eq(vkw,asc_duplicate_scalar(static_cast<uint16_t>(0)),m),m),m),m);");
  cb.line("vector_bool m13=asc_or(m_pad,asc_and(mp7,asc_ge(vkw,asc_duplicate_scalar(static_cast<uint16_t>(5)),m),m),m);");
  cb.open("for (int32_t rl=0;rl<2;++rl)");
  cb.line("vector_uint16_t vc=asc_select(vz,asc_add(asc_add(vbase0,vp2,m),rl?v_r1:asc_duplicate_scalar(static_cast<uint16_t>(0)),m),m_pad);");
  cb.line("__ubuf__ uint16_t* d=ub_idx+(kc*224+rl*112)*16;");
  cb.line("asc_storealign(d,asc_select(vz,vc,m0),m); vc=asc_add(vc,vs,m);");
  cb.line("#pragma unroll\n      for (int32_t wb=1;wb<13;++wb) { asc_storealign(d+wb*128,vc,m); vc=asc_add(vc,vs,m); }");
  cb.line("asc_storealign(d+13*128,asc_select(vz,vc,m13),m);");
  cb.close(); cb.close(); cb.close();

  cb.open(buildConvSig("__mix__(1, 2)", fnName, params));
  cb.line("asc_init(); constexpr int32_t M_CO=64, K_RAW=147, K_PAD=160, K_SUB=32, BN_PIX=448, L1_STAGES=3, L1_W_ELEMS=16384, L1_B_STAGE_ELEMS=K_PAD*BN_PIX, L0B_HALF_ELEMS=16384, L0C_STAGE_ELEMS=M_CO*BN_PIX;");
  cb.line("int32_t N_batch=arg_0/12544, bid=static_cast<int32_t>(block_idx), grid=static_cast<int32_t>(block_num), tot_t=N_batch*28, base_t=tot_t/grid, rem_t=tot_t%grid;");
  cb.line("int32_t t_start=bid*base_t+((bid<rem_t)?bid:rem_t), my_tiles=base_t+((bid<rem_t)?1:0);");

  cb.open("if ASC_IS_AIC");
  cb.line("__cbuf__ " + inTy + "* l1_w=(__cbuf__ " + inTy + "*)0; __cbuf__ " + inTy + "* l1_b_base=l1_w+L1_W_ELEMS; __ca__ " + inTy + "* l0a_base=(__ca__ " + inTy + "*)0; __cb__ " + inTy + "* l0b_base=(__cb__ " + inTy + "*)0; __cc__ float* l0c_base=(__cc__ float*)0;");
  cb.line("for (int32_t s=0;s<L1_STAGES;++s) phylon_aic_signal_both(PIPE_MTE1,static_cast<uint64_t>(s)); phylon_gm2l1_nd2nz(l1_w,buf_1,M_CO,K_RAW,K_RAW,asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,M_CO);");
  emitPipeSync(cb, "PIPE_MTE2", "PIPE_MTE1", "0");
  cb.line("for (int32_t sk=0;sk<5;++sk) asc_copy_l12l0a(l0a_base+sk*2048,l1_w,0,static_cast<uint16_t>(sk*2),4,2,4,4);");
  emitPipeSync(cb, "PIPE_MTE1", "PIPE_M", "0");
  cb.line("asc_sync_notify(PIPE_FIX,PIPE_M,static_cast<event_t>(0)); asc_sync_notify(PIPE_FIX,PIPE_M,static_cast<event_t>(1));");
  cb.open("for (int32_t ts=0; ts<my_tiles; ++ts)");
  cb.line("uint8_t l1s=static_cast<uint8_t>(ts%L1_STAGES), slot=static_cast<uint8_t>(ts&1); int32_t gt=t_start+ts, n=gt/28, rq=gt%28;");
  cb.line("__cbuf__ " + inTy + "* l1_b=l1_b_base+static_cast<int32_t>(l1s)*L1_B_STAGE_ELEMS; __cc__ float* l0c=l0c_base+static_cast<int32_t>(slot)*L0C_STAGE_ELEMS; phylon_aic_wait_both(PIPE_MTE1,4ull+l1s); asc_sync_wait(PIPE_FIX,PIPE_M,static_cast<event_t>(slot));");
  cb.line("#pragma unroll\n      for (int32_t sk=0;sk<5;++sk) { uint8_t l0s=static_cast<uint8_t>(sk&1); __cb__ " + inTy + "* l0b=l0b_base+static_cast<int32_t>(l0s)*L0B_HALF_ELEMS; asc_lock(PIPE_MTE1,l0s,ASC_LOCK_BLOCK); asc_copy_l12l0b(l0b,l1_b,0,static_cast<uint16_t>(sk*2),28,2,28,28); asc_unlock(PIPE_MTE1,l0s,ASC_LOCK_BLOCK); if (sk==4) phylon_aic_signal_both(PIPE_MTE1,static_cast<uint64_t>(l1s)); asc_lock(PIPE_M,l0s,ASC_LOCK_BLOCK); asc_mmad(l0c,l0a_base+sk*2048,l0b,M_CO,K_SUB,BN_PIX,(sk==4)?asc_unit_flag_mode::ENABLE_UPDATE:asc_unit_flag_mode::ENABLE_KEEP,true,false,sk==0); asc_unlock(PIPE_M,l0s,ASC_LOCK_BLOCK); }");
  cb.line("asc_set_l0c_copy_nz_para(1,0,0); asc_copy_l0c2gm(buf_3+static_cast<int64_t>(n)*64*12544+static_cast<int64_t>(rq)*BN_PIX,l0c,BN_PIX,M_CO,12544,M_CO,asc_store_l2_cache_mode::NOTALLOC_CLEAN,asc_unit_flag_mode::ENABLE_UPDATE," + qm + "," + rm + ",false,true,false,false); asc_sync_notify(PIPE_FIX,PIPE_M,static_cast<event_t>(slot));");
  cb.close();
  cb.line("asc_sync_wait(PIPE_FIX,PIPE_M,static_cast<event_t>(0)); asc_sync_wait(PIPE_FIX,PIPE_M,static_cast<event_t>(1));");
  cb.close();

  cb.open("if ASC_IS_AIV");
  cb.line("int32_t sid=static_cast<int32_t>(asc_get_sub_block_id()), k=0; __cbuf__ " + inTy + "* l1_b_base=(__cbuf__ " + inTy + "*)0+L1_W_ELEMS;");
  // Tiny 576-u16 scalar prologue (160 v0 + 160 kw + 128 mod16 + 128 p2) aliased in ub_nz0, expanded via 128-lane SIMD!
  cb.line("__ubuf__ uint16_t *ub_raw0=(__ubuf__ uint16_t*)0, *ub_raw1=(__ubuf__ uint16_t*)12288, *ub_v0=(__ubuf__ uint16_t*)24576, *ub_kw=(__ubuf__ uint16_t*)25088, *ub_mod16=(__ubuf__ uint16_t*)25600, *ub_p2=(__ubuf__ uint16_t*)25856, *ub_idx=(__ubuf__ uint16_t*)167936;");
  cb.line("for (int32_t ci=0;ci<3;++ci) for (int32_t kh=0;kh<7;++kh) { int32_t r0=(ci*9+kh)*224-3; for (int32_t kw=0;kw<7;++kw,++k) { ub_v0[k]=static_cast<uint16_t>(r0+kw); ub_kw[k]=static_cast<uint16_t>(kw); } }");
  cb.line("for (;k<160;++k) { ub_v0[k]=6048u; ub_kw[k]=7u; }");
  cb.line("for (int32_t p=0;p<8;++p) for (int32_t c0=0;c0<16;++c0) { ub_mod16[p*16+c0]=static_cast<uint16_t>(c0); ub_p2[p*16+c0]=static_cast<uint16_t>(p*2); }");
  cb.line("asc_dcci_entire_ub();");
  emitPipeSync(cb, "PIPE_S", "PIPE_V", "3");
  cb.line("asc_vf_call<" + fnName + "_bidx_vf>(ub_idx,ub_v0,ub_kw,ub_mod16,ub_p2); asc_vf_call<" + fnName + "_zero_vf>(ub_raw0,6144); asc_vf_call<" + fnName + "_zero_vf>(ub_raw1,6144); asc_sync_pipe(PIPE_V);");
  cb.line("asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(0)); asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(1)); asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(0)); asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(1)); bool dirty[2]={false,false};");
  cb.open("for (int32_t ts=0; ts<my_tiles; ++ts)");
  cb.line("uint8_t l1s=static_cast<uint8_t>(ts%L1_STAGES), slot=static_cast<uint8_t>(ts&1); int32_t gt=t_start+ts, n=gt/28, rq=gt%28, ho0=rq*4+sid*2, ih_top=ho0*2-3, ih_lo=(ih_top<0)?0:ih_top, ih_hi=(ih_top+9>224)?224:(ih_top+9), n_rows=ih_hi-ih_lo, r_buf=ih_lo-ih_top; bool is_b=(ih_top<0)||(ih_top+9>224);");
  cb.line("__ubuf__ uint16_t* ub_raw=(__ubuf__ uint16_t*)(static_cast<uintptr_t>(static_cast<uint32_t>(slot)*12288u)); __ubuf__ uint16_t* ub_nz=(__ubuf__ uint16_t*)(static_cast<uintptr_t>(24576u+static_cast<uint32_t>(slot)*71680u)); __gm__ uint16_t* x_img=(__gm__ uint16_t*)buf_0+static_cast<int64_t>(n)*3*224*224;");
  cb.line("asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(slot)); if (is_b&&dirty[slot]) { asc_sync_notify(PIPE_MTE2,PIPE_V,static_cast<event_t>(slot)); asc_sync_wait(PIPE_MTE2,PIPE_V,static_cast<event_t>(slot)); asc_vf_call<" + fnName + "_zero_vf>(ub_raw,6144); asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(slot)); asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(slot)); } dirty[slot]=true;");
  cb.line("#pragma unroll\n      for (int32_t ci=0;ci<3;++ci) asc_copy_gm2ub_align((__ubuf__ uint8_t*)(ub_raw+(ci*9+r_buf)*224),(__gm__ uint8_t*)(x_img+static_cast<int64_t>(ci*224+ih_lo)*224),1,static_cast<uint32_t>(n_rows*224*2),0,0,false,asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,0,0);");
  emitPipeSync(cb, "PIPE_MTE2", "PIPE_V", "slot");
  cb.line("asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(slot)); asc_vf_call<" + fnName + "_gather_vf>(ub_nz,ub_raw,ub_idx,35840); asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(slot)); asc_sync_notify(PIPE_V,PIPE_MTE3,static_cast<event_t>(slot)); asc_sync_wait(PIPE_V,PIPE_MTE3,static_cast<event_t>(slot));");
  cb.line("phylon_intra_wait(PIPE_MTE3,static_cast<uint64_t>(l1s)); asc_copy_ub2l1(l1_b_base+static_cast<int32_t>(l1s)*L1_B_STAGE_ELEMS+sid*224*16,ub_nz,10,224,0,224); phylon_intra_arrive(PIPE_MTE3,4ull+l1s); asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(slot));");
  cb.close();
  cb.line("for (int32_t s=0;s<L1_STAGES;++s) phylon_intra_wait(PIPE_MTE3,static_cast<uint64_t>(s)); asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(0)); asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(1)); asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(0)); asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(1));");
  cb.close(); cb.close();
  return finishConv(cb, fnName, "mix", "SinglePassMix", "simd", dtype, 64, 448, 160, 462848, 20480, 28672,
                    229376, 239616, kUbSimdCeilingBytes, "asc950_conv2d_7x7_s2_ub2l1",
                    "emit_conv2d_7x7_s2_pre_dot_ub2l1",
                    "emitted M8 Law #17/#18 Pre-Dot UB->L1 7x7 s=2 im2col (single-dcci SIMD border mask, 1 dispatch)",
                    "{\"regime\":\"pre_dot_ub_7x7_s2\",\"bn_pix\":448,\"l1_stages\":3}");
}

// ============================================================================
// Regime 4: Pre-Dot UB->L1 3x3 BK=144 (BN224 / Dual-Co fallback when no WS_ptr)
// ============================================================================
EmitterResult emitPreDot3x3K144(func::FuncOp fn, DictionaryAttr rplan, DictionaryAttr cplan,
                                DictionaryAttr convPlan, const llvm::SmallVector<KParam> &params) {
  std::string fnName = sanitizeIdent(fn.getSymName());
  std::string dtype = getStr(rplan, "dtype", "bf16_f32").str();
  std::string inTy = getStr(cplan, "c_type", "bfloat16_t").str();
  bool isF16 = (inTy == "half"), hasBias = getBool(convPlan, "has_bias"), fuseRelu = getBool(convPlan, "fuse_relu");
  std::string load16 = isF16 ? "phylon_load_f16" : "phylon_load_bf16", store16 = isF16 ? "phylon_store_f16" : "phylon_store_bf16";
  int64_t H = getI64(convPlan, "h", 28), W = getI64(convPlan, "w", 28), Ci = getI64(convPlan, "ci", 64);
  int64_t SH = getI64(convPlan, "sh", 1), SW = getI64(convPlan, "sw", 1), PH = getI64(convPlan, "ph", 0), PW = getI64(convPlan, "pw", 0);
  int64_t OH = getI64(convPlan, "oh", 28), OW = getI64(convPlan, "ow", 28);
  std::string qm = quantModeForOut(inTy), rm = fuseRelu ? "asc_relu_pre_mode::NORMAL" : "asc_relu_pre_mode::NONE";
    int64_t hwOut = OH * OW, bm = 256, bk = 144;
    bool useBn224 = (SH == 1 && SW == 1 && (hwOut % 224 == 0) && (112 % OW == 0) && (W <= 64)), useDualCo = (!useBn224 && SH == 1 && SW == 1 && Ci >= 256);
    int64_t bn = useBn224 ? 224 : 112, halfN = bn / 2, nFrac = bn / 16, wbCnt = halfN / 8, l1St = useBn224 ? 3 : 4;
    int64_t wStride = (W + 15) & ~15, rowsSid = halfN / OW, inRows = (rowsSid - 1) * SH + 3, zeroSlot = 16 * inRows * wStride;
    int64_t rawU16 = ((zeroSlot + 128) + 127) & ~127, rawB = rawU16 * 2, nzAl = alignUpBytes(9 * halfN * 32, kUbAlignBytes);
    int64_t idxOff = 2 * rawB + 2 * nzAl, epIn0 = idxOff + nzAl, epSz = alignUpBytes(128 * bn * 4, kUbAlignBytes);
    int64_t epIn1 = useBn224 ? epIn0 : (epIn0 + epSz), epOut = useBn224 ? epIn0 : (epIn1 + epSz);
    int64_t bF32 = useBn224 ? (epIn0 + epSz) : (epOut + alignUpBytes(128 * bn * 2, kUbAlignBytes)), bRaw = bF32 + 4096;
    int64_t ubUsed = hasBias ? (bRaw + 2048) : epIn0, l1B = (useDualCo ? 4 : l1St) * (bm * bk + bk * bn) * 2, l0cSt = useBn224 ? 1 : 2;

    AscCodeBuilder cb;
    cb.line("// Generated by Tenon MLIR 18.1.8 Ascend 950DT (dav-3510) AscCubeAndMixEmitter [M3.3 Law #18 3x3 BK=144]");
    emitConvCubeHelpers(cb, true, hasBias && !isF16, hasBias && isF16);
    cb.line("__simd_vf__ inline void " + fnName + "_zero_vf(__ubuf__ uint16_t* d, int32_t n) { uint32_t c=128u; vector_bool m=asc_update_mask_b16(c); vector_uint16_t z=asc_duplicate_scalar(static_cast<uint16_t>(0)); for (int32_t i=0;i<n;i+=128) asc_storealign(d+i,z,m); }");
    cb.line("__simd_vf__ inline void " + fnName + "_gather_vf(__ubuf__ uint16_t* d, __ubuf__ uint16_t* s, __ubuf__ uint16_t* x, int32_t n) { uint32_t c=128u; vector_bool m=asc_update_mask_b16(c); for (int32_t i=0;i<n;i+=128) asc_storealign(d+i,asc_gather(s,asc_loadalign(x+i),m),m); }");
    cb.line("__simd_vf__ inline void " + fnName + "_bidx3_vf(__ubuf__ uint16_t* idx, __ubuf__ uint16_t* kr, __ubuf__ uint16_t* po) { uint32_t c=128u; vector_bool m=asc_update_mask_b16(c); for (int32_t kc=0;kc<9;++kc) { vector_uint16_t vk=asc_loadalign(kr+kc*128); for (int32_t wb=0;wb<" + I(wbCnt) + ";++wb) asc_storealign(idx+(kc*" + I(wbCnt) + "+wb)*128,asc_add(vk,asc_loadalign(po+wb*128),m),m); } }");
    if (hasBias) {
      cb.line("__simd_vf__ inline void " + fnName + "_bias_vf(__ubuf__ float* d, __ubuf__ " + inTy + "* s, int32_t n) { uint32_t m64=64u; vector_bool mk=asc_update_mask_b32(m64); for (int32_t i=0;i<n;i+=64) asc_storealign(d+i," + load16 + "(s+i,mk),mk); }");
      cb.open("__simd_vf__ inline void " + fnName + "_ep_vf(__ubuf__ " + inTy + "* d, __ubuf__ float* s, __ubuf__ float* bf, int32_t rows)");
      cb.line("uint32_t c64=64u, cT=" + I(useBn224 ? 32 : 48) + "u; vector_bool m64=asc_update_mask_b32(c64), mT=asc_update_mask_b32(cT); vector_float vz=asc_duplicate_scalar(0.0f);");
      cb.open("for (int32_t r=0; r<rows; ++r)");
      cb.line("float bv=bf[r]; __ubuf__ float* ri=s+r*" + I(bn) + "; __ubuf__ " + inTy + "* ro=d+r*" + I(bn) + ";");
      if (useBn224) {
        cb.line("vector_float v0=asc_add_scalar(asc_loadalign(ri),bv,m64), v1=asc_add_scalar(asc_loadalign(ri+64),bv,m64), v2=asc_add_scalar(asc_loadalign(ri+128),bv,m64), v3=asc_add_scalar(asc_loadalign(ri+192),bv,mT);");
        if (fuseRelu) cb.line("v0=asc_max(v0,vz,m64); v1=asc_max(v1,vz,m64); v2=asc_max(v2,vz,m64); v3=asc_max(v3,vz,mT);");
        cb.line(store16 + "(ro,v0,m64); " + store16 + "(ro+64,v1,m64); " + store16 + "(ro+128,v2,m64); " + store16 + "(ro+192,v3,mT);");
      } else {
        cb.line("vector_float v0=asc_add_scalar(asc_loadalign(ri),bv,m64), v1=asc_add_scalar(asc_loadalign(ri+64),bv,mT);");
        if (fuseRelu) cb.line("v0=asc_max(v0,vz,m64); v1=asc_max(v1,vz,mT);");
        cb.line(store16 + "(ro,v0,m64); " + store16 + "(ro+64,v1,mT);");
      }
      cb.close(); cb.close();
    }
    cb.open(buildConvSig("__mix__(1, 2)", fnName, params));
    cb.line("asc_init(); constexpr int32_t BM=256, BN=" + I(bn) + ", HALF_N=" + I(halfN) + ", BK=144, K_SUB=48, L1_STAGES=" + I(l1St) + ", H_IN=" + I(H) + ", W_IN=" + I(W) + ", CI=" + I(Ci) + ", OH=" + I(OH) + ", OW=" + I(OW) + ", HW_OUT=" + I(hwOut) + ", SH=" + I(SH) + ", SW=" + I(SW) + ", PH=" + I(PH) + ", PW=" + I(PW) + ";");
    cb.line("constexpr int32_t ROWS_SID=" + I(rowsSid) + ", IN_ROWS=" + I(inRows) + ", W_STRIDE=" + I(wStride) + ", ZERO_SLOT=" + I(zeroSlot) + ", RAW_U16=" + I(rawU16) + ", L1_A_ELEMS=BM*BK, L1_B_ELEMS=BK*BN, L1_STAGE_ELEMS=L1_A_ELEMS+L1_B_ELEMS, L0_HALF_ELEMS=16384, L0C_STAGE_ELEMS=BM*BN;");
    cb.line("int32_t N_batch=arg_0/HW_OUT, Co=arg_1, tm_cnt=(Co+BM-1)/BM, tn_cnt=HW_OUT/BN, num_k=CI/16, K_tot=CI*9;" + std::string(useDualCo ? " bool dual_co=((Co&511)==0); int32_t tm_groups=dual_co?(Co/512):tm_cnt, total_tiles=N_batch*tn_cnt*tm_groups;" : " int32_t total_tiles=N_batch*tm_cnt*tn_cnt;"));
    cb.line("int32_t bid=static_cast<int32_t>(block_idx), grid=static_cast<int32_t>(block_num), base_t=total_tiles/grid, rem_t=total_tiles%grid, t_beg=bid*base_t+((bid<rem_t)?bid:rem_t), t_end=t_beg+base_t+((bid<rem_t)?1:0);");

    auto emitStdAic = [&](bool splitL1) {
      cb.line("int32_t m0=" + std::string(splitL1 ? "tg" : "tm") + "*BM, act_m=(Co-m0<BM)?(Co-m0):BM, m_cube=(act_m+15)&~15; uint8_t m_sa=static_cast<uint8_t>(m_cube>>4), c_slot=static_cast<uint8_t>(" + (l0cSt == 2 ? "(tile_step&1)" : "0") + "); __cc__ float* l0c=l0c_base+static_cast<int32_t>(c_slot)*L0C_STAGE_ELEMS; __gm__ " + inTy + "* w_gm=buf_1+static_cast<int64_t>(m0)*K_tot;");
      cb.open("for (int32_t kt=0; kt<num_k; ++kt, ++l1_step)");
      cb.line("uint8_t s=static_cast<uint8_t>(l1_step%L1_STAGES); __cbuf__ " + inTy + "* l1_a=l1_base+static_cast<int32_t>(s)*" + (splitL1 ? "L1_A_ELEMS; __cbuf__ " + inTy + "* l1_b=l1_base+4*L1_A_ELEMS+static_cast<int32_t>(s)*L1_B_ELEMS;" : "L1_STAGE_ELEMS; __cbuf__ " + inTy + "* l1_b=l1_a+L1_A_ELEMS;"));
      cb.line("asc_sync_wait(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(s)); phylon_gm2l1_nd2nz(l1_a,w_gm+static_cast<int64_t>(kt)*BK,static_cast<uint16_t>(act_m),BK,static_cast<uint64_t>(K_tot),asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,static_cast<uint16_t>(m_cube));");
      emitPipeSync(cb, "PIPE_MTE2", "PIPE_MTE1", "s");
      cb.line("phylon_aic_wait_both(PIPE_MTE1,4ull+s); if (kt==0) asc_sync_wait(PIPE_FIX,PIPE_M,static_cast<event_t>(c_slot));");
      cb.line("for (int32_t sk=0;sk<3;++sk) { uint8_t l0s=static_cast<uint8_t>((l1_step*3+sk)&1); __ca__ " + inTy + "* l0a=l0a_base+static_cast<int32_t>(l0s)*L0_HALF_ELEMS; __cb__ " + inTy + "* l0b=l0b_base+static_cast<int32_t>(l0s)*L0_HALF_ELEMS; asc_lock(PIPE_MTE1,l0s,ASC_LOCK_BLOCK); asc_copy_l12l0a(l0a,l1_a,0,static_cast<uint16_t>(sk*3),m_sa,3,m_sa,m_sa); asc_copy_l12l0b(l0b,l1_b,0,static_cast<uint16_t>(sk*3)," + I(nFrac) + ",3," + I(nFrac) + "," + I(nFrac) + "); asc_unlock(PIPE_MTE1,l0s,ASC_LOCK_BLOCK); if (sk==2) { asc_sync_notify(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(s)); phylon_aic_signal_both(PIPE_MTE1,static_cast<uint64_t>(s)); } asc_lock(PIPE_M,l0s,ASC_LOCK_BLOCK); asc_mmad(l0c,l0a,l0b,static_cast<uint16_t>(m_cube),K_SUB,BN,(kt+1==num_k&&sk==2)?asc_unit_flag_mode::ENABLE_UPDATE:asc_unit_flag_mode::ENABLE_KEEP,true,false,kt==0&&sk==0); asc_unlock(PIPE_M,l0s,ASC_LOCK_BLOCK); }");
      cb.close();
      cb.line(!hasBias ? ("asc_set_l0c_copy_nz_para(1,0,0); asc_copy_l0c2gm(buf_3+(static_cast<int64_t>(n)*Co+m0)*HW_OUT+p0,l0c,BN,static_cast<uint16_t>(act_m),static_cast<uint32_t>(HW_OUT),static_cast<uint16_t>(m_cube),asc_store_l2_cache_mode::NOTALLOC_CLEAN,asc_unit_flag_mode::ENABLE_UPDATE," + qm + "," + rm + ",false,true,false,false); asc_sync_notify(PIPE_FIX,PIPE_M,static_cast<event_t>(c_slot));")
                       : ("phylon_aic_wait_both(PIPE_FIX,8ull+static_cast<uint64_t>(c_slot)); phylon_l0c2ub_f32((__ubuf__ float*)(static_cast<uintptr_t>(c_slot?" + I(epIn1) + "u:" + I(epIn0) + "u)),l0c,static_cast<uint16_t>(m_cube),BN,BN,static_cast<uint16_t>(m_cube),asc_dual_dst_mode::DUAL_DST_SPLIT_M,asc_unit_flag_mode::ENABLE_UPDATE,true); phylon_aic_signal_both(PIPE_FIX,10ull+static_cast<uint64_t>(c_slot)); asc_sync_notify(PIPE_FIX,PIPE_M,static_cast<event_t>(c_slot));"));
    };

    cb.open("if ASC_IS_AIC");
    cb.line("__cbuf__ " + inTy + "* l1_base=(__cbuf__ " + inTy + "*)0; __ca__ " + inTy + "* l0a_base=(__ca__ " + inTy + "*)0; __cb__ " + inTy + "* l0b_base=(__cb__ " + inTy + "*)0; __cc__ float* l0c_base=(__cc__ float*)0;");
    cb.line("for (int32_t s=0;s<L1_STAGES;++s) { asc_sync_notify(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(s)); phylon_aic_signal_both(PIPE_MTE1,static_cast<uint64_t>(s)); }");
    cb.line(l0cSt == 2 ? "asc_sync_notify(PIPE_FIX,PIPE_M,static_cast<event_t>(0)); asc_sync_notify(PIPE_FIX,PIPE_M,static_cast<event_t>(1)); int32_t l1_step=0, w_step=0, tile_step=0;" : "asc_sync_notify(PIPE_FIX,PIPE_M,static_cast<event_t>(0)); int32_t l1_step=0, w_step=0, tile_step=0;");
    cb.open("for (int32_t tile=t_beg; tile<t_end; ++tile, ++tile_step)");
    if (useDualCo) {
      cb.line("int32_t tg=tile%tm_groups, tmp=tile/tm_groups, tn=tmp%tn_cnt, n=tmp/tn_cnt, p0=tn*BN;");
      cb.open("if (dual_co)");
      cb.line("int32_t m0=tg*512; __gm__ " + inTy + "* w0_gm=buf_1+static_cast<int64_t>(m0)*K_tot; __gm__ " + inTy + "* w1_gm=w0_gm+static_cast<int64_t>(256)*K_tot; __cc__ float* l0c0=l0c_base; __cc__ float* l0c1=l0c_base+L0C_STAGE_ELEMS; __cbuf__ " + inTy + "* l1_b_base=l1_base+4*L1_A_ELEMS;");
      cb.open("for (int32_t kt=0; kt<num_k; ++kt, ++l1_step)");
      cb.line("uint8_t bs=static_cast<uint8_t>(l1_step&3), ws0=static_cast<uint8_t>(w_step&3), ws1=static_cast<uint8_t>((w_step+1)&3); w_step+=2;");
      cb.line("__cbuf__ " + inTy + "* l1_a0=l1_base+static_cast<int32_t>(ws0)*L1_A_ELEMS; __cbuf__ " + inTy + "* l1_a1=l1_base+static_cast<int32_t>(ws1)*L1_A_ELEMS; __cbuf__ " + inTy + "* l1_b=l1_b_base+static_cast<int32_t>(bs)*L1_B_ELEMS;");
      cb.line("asc_sync_wait(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(ws0)); phylon_gm2l1_nd2nz(l1_a0,w0_gm+static_cast<int64_t>(kt)*BK,256,BK,static_cast<uint64_t>(K_tot),asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,256); asc_sync_notify(PIPE_MTE2,PIPE_MTE1,static_cast<event_t>(ws0));");
      cb.line("asc_sync_wait(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(ws1)); phylon_gm2l1_nd2nz(l1_a1,w1_gm+static_cast<int64_t>(kt)*BK,256,BK,static_cast<uint64_t>(K_tot),asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,256); asc_sync_notify(PIPE_MTE2,PIPE_MTE1,static_cast<event_t>(ws1));");
      cb.line("asc_sync_wait(PIPE_MTE2,PIPE_MTE1,static_cast<event_t>(ws0)); phylon_aic_wait_both(PIPE_MTE1,4ull+bs);");
      cb.line("for (int32_t sk=0;sk<3;++sk) { uint8_t l0s=static_cast<uint8_t>((l1_step*3+sk)&1); __ca__ " + inTy + "* l0a0=l0a_base; __ca__ " + inTy + "* l0a1=l0a_base+L0_HALF_ELEMS; __cb__ " + inTy + "* l0b=l0b_base+static_cast<int32_t>(l0s)*L0_HALF_ELEMS; asc_lock(PIPE_MTE1,0,ASC_LOCK_BLOCK); asc_copy_l12l0a(l0a0,l1_a0,0,static_cast<uint16_t>(sk*3),16,3,16,16); asc_copy_l12l0b(l0b,l1_b,0,static_cast<uint16_t>(sk*3),7,3,7,7); asc_unlock(PIPE_MTE1,0,ASC_LOCK_BLOCK); if (sk==2) { asc_sync_notify(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(ws0)); phylon_aic_signal_both(PIPE_MTE1,static_cast<uint64_t>(bs)); } if (kt==0&&sk==0) asc_sync_wait(PIPE_FIX,PIPE_M,static_cast<event_t>(0)); asc_lock(PIPE_M,0,ASC_LOCK_BLOCK); asc_mmad(l0c0,l0a0,l0b,256,K_SUB,BN,(kt+1==num_k&&sk==2)?asc_unit_flag_mode::ENABLE_UPDATE:asc_unit_flag_mode::ENABLE_KEEP,true,false,kt==0&&sk==0); asc_unlock(PIPE_M,0,ASC_LOCK_BLOCK); if (sk==0) asc_sync_wait(PIPE_MTE2,PIPE_MTE1,static_cast<event_t>(ws1)); asc_lock(PIPE_MTE1,1,ASC_LOCK_BLOCK); asc_copy_l12l0a(l0a1,l1_a1,0,static_cast<uint16_t>(sk*3),16,3,16,16); asc_unlock(PIPE_MTE1,1,ASC_LOCK_BLOCK); if (sk==2) asc_sync_notify(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(ws1)); if (kt==0&&sk==0) asc_sync_wait(PIPE_FIX,PIPE_M,static_cast<event_t>(1)); asc_lock(PIPE_M,1,ASC_LOCK_BLOCK); asc_mmad(l0c1,l0a1,l0b,256,K_SUB,BN,(kt+1==num_k&&sk==2)?asc_unit_flag_mode::ENABLE_UPDATE:asc_unit_flag_mode::ENABLE_KEEP,true,false,kt==0&&sk==0); asc_unlock(PIPE_M,1,ASC_LOCK_BLOCK); }");
      cb.close();
      if (!hasBias) {
        cb.line("asc_set_l0c_copy_nz_para(1,0,0); asc_copy_l0c2gm(buf_3+(static_cast<int64_t>(n)*Co+m0)*HW_OUT+p0,l0c0,BN,256,static_cast<uint32_t>(HW_OUT),256,asc_store_l2_cache_mode::NOTALLOC_CLEAN,asc_unit_flag_mode::ENABLE_UPDATE," + qm + "," + rm + ",false,true,false,false); asc_sync_notify(PIPE_FIX,PIPE_M,static_cast<event_t>(0));");
        cb.line("asc_copy_l0c2gm(buf_3+(static_cast<int64_t>(n)*Co+m0+256)*HW_OUT+p0,l0c1,BN,256,static_cast<uint32_t>(HW_OUT),256,asc_store_l2_cache_mode::NOTALLOC_CLEAN,asc_unit_flag_mode::ENABLE_UPDATE," + qm + "," + rm + ",false,true,false,false); asc_sync_notify(PIPE_FIX,PIPE_M,static_cast<event_t>(1));");
      } else {
        cb.line("phylon_aic_wait_both(PIPE_FIX,8ull); phylon_l0c2ub_f32((__ubuf__ float*)" + I(epIn0) + ",l0c0,256,BN,BN,256,asc_dual_dst_mode::DUAL_DST_SPLIT_M,asc_unit_flag_mode::ENABLE_UPDATE,true); phylon_aic_signal_both(PIPE_FIX,10ull); asc_sync_notify(PIPE_FIX,PIPE_M,static_cast<event_t>(0));");
        cb.line("phylon_aic_wait_both(PIPE_FIX,9ull); phylon_l0c2ub_f32((__ubuf__ float*)" + I(epIn1) + ",l0c1,256,BN,BN,256,asc_dual_dst_mode::DUAL_DST_SPLIT_M,asc_unit_flag_mode::ENABLE_UPDATE,true); phylon_aic_signal_both(PIPE_FIX,11ull); asc_sync_notify(PIPE_FIX,PIPE_M,static_cast<event_t>(1));");
      }
      cb.close(); cb.open("else"); emitStdAic(true); cb.close();
    } else { cb.line("int32_t tm=tile%tm_cnt, tmp=tile/tm_cnt, tn=tmp%tn_cnt, n=tmp/tn_cnt, p0=tn*BN;"); emitStdAic(false); }
    cb.close();
    cb.line("for (int32_t s=0;s<L1_STAGES;++s) asc_sync_wait(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(s));");
    if (hasBias) cb.line(l0cSt == 2 ? "phylon_aic_wait_both(PIPE_FIX,8ull); phylon_aic_wait_both(PIPE_FIX,9ull);" : "phylon_aic_wait_both(PIPE_FIX,8ull);");
    cb.line(l0cSt == 2 ? "asc_sync_wait(PIPE_FIX,PIPE_M,static_cast<event_t>(0)); asc_sync_wait(PIPE_FIX,PIPE_M,static_cast<event_t>(1));" : "asc_sync_wait(PIPE_FIX,PIPE_M,static_cast<event_t>(0));");
    cb.close();

    auto emitEpDrain = [&](const std::string &slE, const std::string &mE) {
      cb.line("{ uint8_t ps=static_cast<uint8_t>(" + slE + "); __ubuf__ float* es=(__ubuf__ float*)(static_cast<uintptr_t>(ps?" + I(epIn1) + "u:" + I(epIn0) + "u)); phylon_intra_wait(PIPE_V,10ull+static_cast<uint64_t>(ps)); asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(2));");
      cb.line("  if (prev_rows>0) asc_vf_call<" + fnName + "_ep_vf>((__ubuf__ " + inTy + "*)" + I(epOut) + ",es,ub_bf32+" + mE + "+sid*prev_half,prev_rows); " + std::string(!useBn224 ? "phylon_intra_arrive(PIPE_V,8ull+static_cast<uint64_t>(ps)); " : "") + "asc_sync_notify(PIPE_V,PIPE_MTE3,static_cast<event_t>(2)); asc_sync_wait(PIPE_V,PIPE_MTE3,static_cast<event_t>(2));");
      cb.line("  if (prev_rows>0) asc_copy_ub2gm_align((__gm__ uint8_t*)(buf_3+(static_cast<int64_t>(prev_n)*Co+" + mE + "+sid*prev_half)*HW_OUT+prev_p0),(__ubuf__ uint8_t*)" + I(epOut) + ",static_cast<uint32_t>(prev_rows)," + I(bn * 2) + "u,asc_store_l2_cache_mode::NOTALLOC_CLEAN,static_cast<uint64_t>(HW_OUT)*2," + I(bn * 2) + "u); " + std::string(useBn224 ? "phylon_intra_arrive(PIPE_MTE3,8ull+static_cast<uint64_t>(ps)); " : "") + "asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(2)); }");
    };

    cb.open("if ASC_IS_AIV");
    cb.line("int32_t sid=static_cast<int32_t>(asc_get_sub_block_id()), k=0; __cbuf__ " + inTy + "* l1_base=(__cbuf__ " + inTy + "*)0; __ubuf__ uint16_t *ub_raw0=(__ubuf__ uint16_t*)0, *ub_raw1=(__ubuf__ uint16_t*)" + I(rawB) + ", *ub_idx=(__ubuf__ uint16_t*)" + I(idxOff) + ", *ub_krep=ub_raw0, *ub_poff=ub_raw0+1152; int16_t kw_lut[144];");
    cb.line("for (int32_t ci=0;ci<16;++ci) for (int32_t kh=0;kh<3;++kh) { int32_t rb=(ci*IN_ROWS+kh)*W_STRIDE-PW; for (int32_t kw=0;kw<3;++kw,++k) { kw_lut[k]=static_cast<int16_t>(kw); uint16_t bk0=static_cast<uint16_t>(rb+kw); int32_t off=(k>>4)*128+(k&15); for (int32_t p=0;p<8;++p) ub_krep[off+p*16]=bk0; } }");
    cb.line("for (int32_t pix=0;pix<HALF_N;++pix) { uint16_t po=static_cast<uint16_t>((pix/OW)*SH*W_STRIDE+(pix%OW)*SW); for (int32_t c0=0;c0<16;++c0) ub_poff[pix*16+c0]=po; }");
    cb.line("asc_dcci_entire_ub(); asc_sync_notify(PIPE_S,PIPE_V,static_cast<event_t>(3)); asc_sync_wait(PIPE_S,PIPE_V,static_cast<event_t>(3)); asc_vf_call<" + fnName + "_bidx3_vf>(ub_idx,ub_krep,ub_poff); asc_sync_pipe(PIPE_V); asc_vf_call<" + fnName + "_zero_vf>(ub_raw0,RAW_U16); asc_vf_call<" + fnName + "_zero_vf>(ub_raw1,RAW_U16); asc_sync_notify(PIPE_V,PIPE_S,static_cast<event_t>(3)); asc_sync_wait(PIPE_V,PIPE_S,static_cast<event_t>(3));");
    cb.line("for (int32_t rl=0;rl<ROWS_SID;++rl) for (int32_t b=0;b<2;++b) { int32_t wo=(b==0)?0:(OW-1), pix=rl*OW+wo; for (int32_t kk=0;kk<144;++kk) { int32_t iw=wo*SW-PW+static_cast<int32_t>(kw_lut[kk]); if (iw<0||iw>=W_IN) ub_idx[((kk>>4)*HALF_N+pix)*16+(kk&15)]=static_cast<uint16_t>(ZERO_SLOT); } }");
    cb.line("asc_dcci_entire_ub(); asc_sync_notify(PIPE_S,PIPE_V,static_cast<event_t>(3)); asc_sync_wait(PIPE_S,PIPE_V,static_cast<event_t>(3));");
    if (hasBias) {
      cb.line("__ubuf__ float* ub_bf32=(__ubuf__ float*)" + I(bF32) + "; __ubuf__ " + inTy + "* ub_braw=(__ubuf__ " + inTy + "*)" + I(bRaw) + "; asc_copy_gm2ub_align((__ubuf__ uint8_t*)ub_braw,(__gm__ uint8_t*)buf_2,static_cast<uint32_t>(Co*2));");
      emitPipeSync(cb, "PIPE_MTE2", "PIPE_V", "2");
      cb.line("asc_vf_call<" + fnName + "_bias_vf>(ub_bf32,ub_braw,((Co+63)/64)*64); asc_sync_notify(PIPE_V,PIPE_S,static_cast<event_t>(2)); asc_sync_wait(PIPE_V,PIPE_S,static_cast<event_t>(2)); " + std::string(l0cSt == 2 ? "phylon_intra_arrive(PIPE_V,8ull); phylon_intra_arrive(PIPE_V,9ull);" : "phylon_intra_arrive(PIPE_V,8ull);") + " asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(2)); int32_t prev_n=0, prev_m0=0, prev_p0=0, prev_half=0, prev_rows=0;");
    }
    cb.line("asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(0)); asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(1)); asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(0)); asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(1)); bool dirty[2]={false,false}; int32_t l1_step=0, tile_step=0;");
    cb.open("for (int32_t tile=t_beg; tile<t_end; ++tile, ++tile_step)");
    cb.line(useDualCo ? "int32_t tg=tile%tm_groups, tmp=tile/tm_groups, tn=tmp%tn_cnt, n=tmp/tn_cnt, m0=dual_co?(tg*512):(tg*BM), p0=tn*BN, act_m=dual_co?256:((Co-m0<BM)?(Co-m0):BM);"
                      : "int32_t tm=tile%tm_cnt, tmp=tile/tm_cnt, tn=tmp%tn_cnt, n=tmp/tn_cnt, m0=tm*BM, p0=tn*BN, act_m=(Co-m0<BM)?(Co-m0):BM;");
    cb.line("int32_t m_cube=(act_m+15)&~15, half_m=m_cube>>1, ho0=(p0+sid*HALF_N)/OW, ih_top=ho0*SH-PH, ih_lo=(ih_top<0)?0:ih_top, ih_hi=(ih_top+IN_ROWS>H_IN)?H_IN:(ih_top+IN_ROWS), n_rows=ih_hi-ih_lo, r_buf=ih_lo-ih_top; bool is_b=(ih_top<0)||(ih_top+IN_ROWS>H_IN); __gm__ uint16_t* x_img=(__gm__ uint16_t*)buf_0+static_cast<int64_t>(n)*CI*H_IN*W_IN;");
    cb.open("for (int32_t kt=0; kt<num_k; ++kt, ++l1_step)");
    cb.line("uint8_t l1s=static_cast<uint8_t>(l1_step%L1_STAGES), slot=static_cast<uint8_t>(l1_step&1); __ubuf__ uint16_t* ub_raw=(__ubuf__ uint16_t*)(static_cast<uintptr_t>(static_cast<uint32_t>(slot)*" + I(rawB) + "u)); __ubuf__ uint16_t* ub_nz=(__ubuf__ uint16_t*)(static_cast<uintptr_t>(" + I(2 * rawB) + "u+static_cast<uint32_t>(slot)*" + I(nzAl) + "u));");
    cb.line("asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(slot)); if (is_b&&dirty[slot]) { asc_sync_notify(PIPE_MTE2,PIPE_V,static_cast<event_t>(slot)); asc_sync_wait(PIPE_MTE2,PIPE_V,static_cast<event_t>(slot)); asc_vf_call<" + fnName + "_zero_vf>(ub_raw,RAW_U16); asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(slot)); asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(slot)); } dirty[slot]=true;");
    cb.line("for (int32_t c=0;c<16;++c) asc_copy_gm2ub_align((__ubuf__ uint8_t*)(ub_raw+(c*IN_ROWS+r_buf)*W_STRIDE),(__gm__ uint8_t*)(x_img+static_cast<int64_t>((kt*16+c)*H_IN+ih_lo)*W_IN),static_cast<uint16_t>(n_rows),static_cast<uint32_t>(W_IN*2),0,0,false,asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,static_cast<uint64_t>(W_IN*2),static_cast<uint32_t>(W_STRIDE*2));");
    emitPipeSync(cb, "PIPE_MTE2", "PIPE_V", "slot");
    cb.line("asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(slot)); asc_vf_call<" + fnName + "_gather_vf>(ub_nz,ub_raw,ub_idx," + I(9 * halfN * 16) + "); asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(slot));");
    emitPipeSync(cb, "PIPE_V", "PIPE_MTE3", "slot");
    cb.line("phylon_intra_wait(PIPE_MTE3,static_cast<uint64_t>(l1s)); asc_copy_ub2l1(" + std::string(useDualCo ? "l1_base+4*L1_A_ELEMS+static_cast<int32_t>(l1s)*L1_B_ELEMS" : "l1_base+static_cast<int32_t>(l1s)*L1_STAGE_ELEMS+L1_A_ELEMS") + "+sid*HALF_N*16,ub_nz,9,HALF_N,0,HALF_N); phylon_intra_arrive(PIPE_MTE3,4ull+l1s); asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(slot));");
    if (hasBias) {
      if (useDualCo) { cb.open("if (tile_step>0 && kt==1)"); emitEpDrain("dual_co?0:((tile_step-1)&1)", "prev_m0"); cb.close(); cb.open("if (tile_step>0 && dual_co && kt==3)"); emitEpDrain("1", "(prev_m0+256)"); cb.close(); }
      else { cb.open("if (tile_step>0 && kt==1)"); emitEpDrain(l0cSt == 2 ? "((tile_step-1)&1)" : "0", "prev_m0"); cb.close(); }
    }
    cb.close();
    if (hasBias) cb.line("int32_t sid_rem=act_m-sid*half_m; prev_n=n; prev_m0=m0; prev_p0=p0; prev_half=half_m; prev_rows=(sid_rem>0)?((sid_rem<half_m)?sid_rem:half_m):0;");
    cb.close();
    if (hasBias) {
      cb.open("if (tile_step>0)"); emitEpDrain(useDualCo ? "dual_co?0:((tile_step-1)&1)" : (l0cSt == 2 ? "((tile_step-1)&1)" : "0"), "prev_m0");
      if (useDualCo) { cb.open("if (dual_co)"); emitEpDrain("1", "(prev_m0+256)"); cb.close(); }
      cb.close(); cb.line("asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(2));");
    }
    cb.line("for (int32_t s=0;s<L1_STAGES;++s) phylon_intra_wait(PIPE_MTE3,static_cast<uint64_t>(s)); asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(0)); asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(1)); asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(0)); asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(1));");
    cb.close(); cb.close();
    return finishConv(cb, fnName, "mix", "SinglePassMix", "simd", dtype, bm, bn, bk, l1B, 24576, 48 * bn * 2, l0cSt * bm * bn * 4, ubUsed, kUbSimdCeilingBytes,
                      "asc950_conv2d_3x3_k144_ub2l1", useDualCo ? "emit_conv2d_3x3_dual_co" : (useBn224 ? "emit_conv2d_3x3_bn224" : "emit_conv2d_3x3_k144_ub2l1"),
                      "emitted M3.3 Law #18 Pre-Dot UB->L1 3x3 BK=144 (image-local slices, BN=224 High-AI / Sibling Dual-Co + overlapped Bias+ReLU)",
                      "{\"regime\":\"" + std::string(useBn224 ? "pre_dot_ub_3x3_bn224" : "pre_dot_ub_3x3_k144") + "\",\"bn\":" + I(bn) + ",\"dual_co\":" + (useDualCo ? "true" : "false") + ",\"used_ub_bytes\":" + I(ubUsed) + "}");
}

// ============================================================================
// Regime 5: Universal Conv1D/2D/3D Pre-Dot SimdVF + Cube (HF32 / BF16 / FP16)
// Supports: arbitrary D/H/W/KD/KH/KW/SD/SH/SW/PD/PH/PW/DD/DH/DW/groups,
// explicit asymmetric output dims (for Phase-Split ConvTranspose),
// adaptive BM/BN + 1-row horizontal-span vs multi-row linear packing,
// zero-dcci K-loop, Law #24 exact m_cube/n_cube, fused Bias + 2-op Activation!
// ============================================================================
EmitterResult emitUniversalConvNd(func::FuncOp fn, DictionaryAttr rplan, DictionaryAttr cplan,
                                  DictionaryAttr convPlan, const llvm::SmallVector<KParam> &params) {
  std::string fnName = sanitizeIdent(fn.getSymName());
  std::string dtype = getStr(rplan, "dtype", "f32_f32").str();
  std::string inTy = getStr(cplan, "c_type", "float").str();
  bool isF32 = (inTy == "float"), isF16 = (inTy == "half");
  int64_t inB = isF32 ? 4 : 2;
  int64_t kC0 = 32 / inB; // 8 for f32, 16 for bf16/f16

  int64_t D_in = getI64(convPlan, "d", 1), H_in = getI64(convPlan, "h", 1), W_in = getI64(convPlan, "w", 1);
  int64_t OD = getI64(convPlan, "od", 1), OH = getI64(convPlan, "oh", 1), OW = getI64(convPlan, "ow", 1);
  int64_t CiG = getI64(convPlan, "ci_g", getI64(convPlan, "ci", 64));
  int64_t CoG = getI64(convPlan, "co_g", 128);
  int64_t groups = getI64(convPlan, "groups", 1);
  int64_t CoTot = CoG * groups;
  int64_t KD = getI64(convPlan, "kd", 1), KH = getI64(convPlan, "kh", 3), KW = getI64(convPlan, "kw", 3);
  int64_t SD = getI64(convPlan, "sd", 1), SH = getI64(convPlan, "sh", 1), SW = getI64(convPlan, "sw", 1);
  int64_t PD = getI64(convPlan, "pd", 0), PH = getI64(convPlan, "ph", 0), PW = getI64(convPlan, "pw", 0);
  int64_t DD = getI64(convPlan, "dd", 1), DH = getI64(convPlan, "dh", 1), DW = getI64(convPlan, "dw", 1);
  bool hasBias = getBool(convPlan, "has_bias");
  bool fuseRelu = getBool(convPlan, "fuse_relu");
  std::string ep1 = getStr(convPlan, "ep_op1", fuseRelu ? "relu" : "none").str();
  std::string ep2 = getStr(convPlan, "ep_op2", "none").str();
  int64_t subpixD = getI64(convPlan, "subpix_d", 1), subpixH = getI64(convPlan, "subpix_h", 1), subpixW = getI64(convPlan, "subpix_w", 1);
  int64_t subpixYD = getI64(convPlan, "subpix_yd", 0), subpixYH = getI64(convPlan, "subpix_yh", 0), subpixYW = getI64(convPlan, "subpix_yw", 0);
  bool isSubpix = (subpixW == 2);
  int64_t nPh = subpixD * subpixH * subpixW;
  int64_t nPhShift = (nPh == 8) ? 3 : ((nPh == 4) ? 2 : 1);
  int64_t subpixHShift = (subpixH == 2) ? 1 : 0;
  int64_t CoRealTot = isSubpix ? (CoTot / nPh) : CoTot;
  bool pureFix = !isSubpix && !hasBias && (ep2 == "none") && (ep1 == "none" || ep1 == "relu");

  // Decide tiling mode: multi-row contiguous linear packing vs 1-row horizontal span
  int64_t hwOut = OH * OW;
  int64_t kVol = KD * KH * KW;
  int64_t K_tot = CiG * kVol;
  int64_t bk = isF32 ? 32 : 64;
  bool is3d = (KD > 1 || D_in > 1 || OD > 1);
  int64_t nKTabs = is3d ? 4 : 3;
  bool usePeriodicK = (kVol <= 1024) && (K_tot > 2 * (kVol + 64));
  bool streamBias = (!pureFix && hasBias && CoRealTot > 1024);

  auto calcKTabTotalB = [&](int64_t candBk, bool &outStreamK, bool &outHasTail, int64_t &outKTabCap, int64_t &outKTabBytes, int64_t &outKTabSlotB, int64_t &outKTailBytes) {
    int64_t nK = (K_tot + candBk - 1) / candBk;
    int64_t kp = nK * candBk;
    outHasTail = usePeriodicK && ((K_tot % candBk) != 0);
    outStreamK = !usePeriodicK && (nKTabs * alignUpBytes(std::max<int64_t>(kp, 64), 64) * (isF32 ? 4 : 2) > 52 * 1024);
    outKTabCap = usePeriodicK ? alignUpBytes(kVol + candBk + 64, 64)
                              : (outStreamK ? alignUpBytes(candBk, 64) : alignUpBytes(std::max<int64_t>(kp, 64), 64));
    outKTabBytes = outKTabCap * (isF32 ? 4 : 2);
    outKTabSlotB = nKTabs * outKTabBytes;
    outKTailBytes = alignUpBytes(candBk, 64) * (isF32 ? 4 : 2);
    return usePeriodicK ? (outKTabSlotB + (outHasTail ? (nKTabs * outKTailBytes) : 0))
                        : (outStreamK ? (2 * outKTabSlotB) : outKTabSlotB);
  };

  int64_t maxPlanes = std::min<int64_t>(CiG * KD, (bk + KH * KW - 1) / std::max<int64_t>(1, KH * KW) + 1);
  int64_t padLeftAl = (PW > 0) ? alignUpBytes(PW, kC0) : 0;
  int64_t padRightNeed = std::max<int64_t>(0, (OW - 1) * SW - PW + (KW - 1) * DW + 1 - W_in);
  int64_t padRightAl = (padRightNeed > 0) ? alignUpBytes(padRightNeed, kC0) : 0;
  int64_t wAlPlain = alignUpBytes(W_in, kC0);
  int64_t wAlHPad = alignUpBytes(padLeftAl + W_in + padRightAl, kC0);
  int64_t estMultiRows = (OW > 0) ? ((128 + OW - 1) / OW + 1) : 1;
  int64_t estMultiInRows = (estMultiRows - 1) * SH + (KH - 1) * DH + 1;
  bool useMultiRow = (OH > 1) && (OW <= 128) && (W_in <= 256) && (maxPlanes * estMultiInRows * wAlPlain * inB <= 48 * 1024);
  bool useHPad = useMultiRow && (padLeftAl > 0 || padRightAl > 0) &&
                 (padRightNeed == 0 || (W_in % kC0) == 0) &&
                 (maxPlanes * estMultiInRows * wAlHPad * inB <= 48 * 1024) &&
                 (isF32 || (maxPlanes * estMultiInRows * wAlHPad <= 31000));
  int64_t wAl = useHPad ? wAlHPad : wAlPlain;
  int64_t estMultiBytes = maxPlanes * estMultiInRows * wAl * inB;

  int64_t estMulti512Rows = (OW > 0) ? ((256 + OW - 1) / OW + 1) : 1;
  int64_t estMulti512Bytes = maxPlanes * ((estMulti512Rows - 1) * SH + (KH - 1) * DH + 1) * wAl * inB;

  bool streamKTabs = false, hasKTail = false;
  int64_t kTabCap = 0, kTabBytes = 0, kTabSlotB = 0, kTailBytes = 0;
  int64_t kTabTotalB = calcKTabTotalB(bk, streamKTabs, hasKTail, kTabCap, kTabBytes, kTabSlotB, kTailBytes);

  bool useBn512 = isF32 && (CoG <= 64) && !(isSubpix && useMultiRow) &&
                  ((!useMultiRow && OW >= 320 && K_tot < 64) || (useMultiRow && hwOut >= 384 && estMulti512Bytes <= (pureFix ? 56 * 1024 : 36 * 1024)));
  int64_t bm = (CoG <= 32) ? 32 : ((CoG <= 64) ? 64 : 128);
  int64_t bn = useBn512 ? 512 : ((useMultiRow && hwOut <= 128) ? 128 : 256);
  if (!isF32 && CoG >= 192 && bn <= 128 && pureFix) bm = 256;
  int64_t owAlign = 32 / (2 * inB);
  int64_t owTile = OW;
  int64_t subpixRPT = 0;
  if (isSubpix && useMultiRow) {
    int64_t candOwTile = alignUpBytes(OW, owAlign);
    int64_t candRPT = (candOwTile <= bn) ? (bn / candOwTile) : 0;
    int64_t candRows = (candOwTile > 0) ? ((bn / 2 + candOwTile - 1) / candOwTile + 1) : 1;
    int64_t candInRows = (candRows - 1) * SH + (KH - 1) * DH + 1;
    int64_t candBytes = maxPlanes * candInRows * wAl * inB;
    if (candRPT >= 2 && candBytes <= 48 * 1024) {
      owTile = candOwTile;
      subpixRPT = candRPT;
      estMultiRows = candRows;
      estMultiInRows = candInRows;
      estMultiBytes = candBytes;
    } else {
      useMultiRow = false;
      useHPad = false;
      wAl = wAlPlain;
      useBn512 = isF32 && (CoG <= 64) && (K_tot < 64) && (OW >= 320);
      bn = useBn512 ? 512 : 256;
    }
  }
  bool subpixMulti = (isSubpix && useMultiRow);
  if (!useMultiRow) {
    useHPad = false;
    wAl = wAlPlain;
    int64_t halfN0 = bn / 2;
    int64_t spanH0 = (KH - 1) * DH + 1;
    int64_t spanW0 = alignUpBytes((halfN0 - 1) * SW + (KW - 1) * DW + 1, kC0);
    if (maxPlanes * spanH0 * spanW0 * inB > (pureFix ? 64 * 1024 : 44 * 1024)) {
      bn = 128;
      useBn512 = false;
    }
  }
  if (useBn512 && !pureFix) {
    int64_t nz512 = alignUpBytes(bk * 256 * inB, 512);
    int64_t pix512 = useMultiRow ? 3 * alignUpBytes(256 * kC0 * (isF32 ? 4 : 2), 256) : 0;
    int64_t epIn512 = alignUpBytes((std::max<int64_t>(bm, 32) / 2) * 512 * 4, 512);
    int64_t bias512 = hasBias ? (streamBias ? 512 : 4096) : 0;
    int64_t pair512 = (isSubpix && isF32) ? alignUpBytes(2 * 512 * 4, 512) : 0;
    int64_t offRaw512 = alignUpBytes(2 * nz512 + 512 + kTabTotalB + pix512 + epIn512 + bias512 + pair512, 512);
    int64_t rem512 = kUbSimdCeilingBytes - offRaw512 - 1024;
    if (rem512 < 49152) {
      bn = 256;
      useBn512 = false;
    }
  }
  // Promote FP32 BK from 32 -> 64 when UB + L1 comfortably fit (halves AIC/AIV syncs and K-iterations)
  if (isF32 && K_tot >= 64 && !useBn512 && bm <= 128 && bn <= 256 && ((bm * 64 + 64 * bn) * 4 <= kL1CeilingBytes / 2)) {
    bool sk64 = false, ht64 = false;
    int64_t cap64 = 0, kb64 = 0, ks64 = 0, kt64 = 0;
    int64_t ktot64 = calcKTabTotalB(64, sk64, ht64, cap64, kb64, ks64, kt64);
    int64_t mp64 = std::min<int64_t>(CiG * KD, (64 + KH * KW - 1) / std::max<int64_t>(1, KH * KW) + 1);
    int64_t nz64 = alignUpBytes(64 * (bn / 2) * 4, 512);
    int64_t pix64 = useMultiRow ? 3 * alignUpBytes((bn / 2) * kC0 * 4, 256) : 0;
    int64_t epIn64 = pureFix ? 0 : alignUpBytes((std::max<int64_t>(bm, 32) / 2) * bn * 4, 512);
    int64_t bias64 = pureFix ? 0 : (hasBias ? (streamBias ? 512 : 4096) : 0);
    int64_t pair64 = isSubpix ? alignUpBytes(2 * bn * 4, 512) : 0;
    int64_t needRaw64 = useMultiRow
        ? alignUpBytes(mp64 * estMultiInRows * wAl * 4 + 4096, 512)
        : alignUpBytes(mp64 * ((KH - 1) * DH + 1) * alignUpBytes(((bn / 2) - 1) * SW + (KW - 1) * DW + 1, kC0) * 4 + 4096, 512);
    int64_t offRaw64 = alignUpBytes(2 * nz64 + 512 + ktot64 + pix64 + epIn64 + bias64 + pair64, 512);
    int64_t rem64 = kUbSimdCeilingBytes - offRaw64 - 1024;
    if (rem64 >= std::max<int64_t>(49152, 2 * needRaw64)) {
      bk = 64;
      maxPlanes = mp64;
      estMultiBytes = mp64 * estMultiInRows * wAl * 4;
      kTabTotalB = ktot64; streamKTabs = sk64; hasKTail = ht64; kTabCap = cap64; kTabBytes = kb64; kTabSlotB = ks64; kTailBytes = kt64;
    }
  }
  int64_t kbBlks = bk / kC0;
  int64_t halfN = bn / 2;
  int64_t kSub = (bm * bk * inB <= 32768 && bk * bn * inB <= 32768) ? bk : (bk / 2);
  int64_t l1A = bm * bk * inB, l1B = bk * bn * inB, l1Stage = l1A + l1B;
  int64_t l1St = std::min<int64_t>(6, kL1CeilingBytes / std::max<int64_t>(1, l1Stage));
  if (l1St < 2) l1St = 2;
  int64_t l0c1 = bm * bn * 4;
  int64_t l0cSt = (2 * l0c1 <= kL0CCeilingBytes) ? 2 : 1;

  int64_t nzBytes = alignUpBytes(bk * halfN * inB, 512);
  int64_t offPStep = 2 * nzBytes;
  int64_t offMod = offPStep + 256;
  int64_t offK0 = offMod + 256;
  int64_t offKTail = offK0 + kTabSlotB;
  int64_t offAfterK = offK0 + kTabTotalB;
  int64_t pixTabSlotB = useMultiRow ? alignUpBytes(halfN * kC0 * (isF32 ? 4 : 2), 256) : 0;
  int64_t offPixOh = offAfterK;
  int64_t offPixOw = offPixOh + pixTabSlotB;
  int64_t offPixBase = offPixOw + pixTabSlotB;
  int64_t offAfterPix = offAfterK + (useMultiRow ? 3 * pixTabSlotB : 0);

  int64_t offEpIn = offAfterPix;
  int64_t epInBytes = pureFix ? 0 : alignUpBytes((std::max<int64_t>(bm, 32) / 2) * bn * 4, 512);
  int64_t epOutBytes = (pureFix || isF32) ? 0 : alignUpBytes((std::max<int64_t>(bm, 32) / 2) * bn * 2, 512);
  int64_t epStageStride = epInBytes + epOutBytes;
  int64_t offEpOut = offEpIn + epInBytes;
  int64_t biasBytes = pureFix ? 0 : (hasBias ? (streamBias ? (isF32 ? 512 : 1024) : (isF32 ? 4096 : 6144)) : 0);
  int64_t pairBytes = (isSubpix && isF32) ? alignUpBytes(2 * bn * 4, 512) : 0;
  int64_t neededRaw = useMultiRow
      ? alignUpBytes((useBn512 ? estMulti512Bytes : estMultiBytes) + 4096, 512)
      : alignUpBytes(maxPlanes * ((KH - 1) * DH + 1) * alignUpBytes((halfN - 1) * SW + (KW - 1) * DW + 1, kC0) * inB + 4096, 512);
  int64_t epStages = 1;
  if (!pureFix && epStageStride > 0) {
    int64_t offRawWith2 = alignUpBytes(offAfterPix + 2 * epStageStride + biasBytes + pairBytes, 512);
    int64_t remWith2 = kUbSimdCeilingBytes - offRawWith2 - 1024;
    if (remWith2 >= std::max<int64_t>(49152, 2 * neededRaw)) epStages = 2;
  }
  int64_t offBiasF32 = offAfterPix + (pureFix ? 0 : epStages * epStageStride);
  int64_t offPair = offBiasF32 + biasBytes;
  int64_t offRawBase = alignUpBytes(offPair + pairBytes, 512);
  int64_t remForRaw = kUbSimdCeilingBytes - offRawBase - 1024;
  // If !pureFix and remForRaw < 2 * 24 KiB, alias ub_ep on top of ub_raw (still 100% safe with barrier)
  bool aliasEpRaw = (!pureFix && remForRaw < 49152);
  if (aliasEpRaw) {
    epStages = 1;
    offBiasF32 = offAfterPix;
    offPair = offBiasF32 + biasBytes;
    offRawBase = alignUpBytes(offPair + pairBytes, 512);
    offEpIn = offRawBase;
    offEpOut = offEpIn + epInBytes;
    remForRaw = kUbSimdCeilingBytes - offRawBase - 1024;
  }
  int64_t rawSlotBytes = alignDownBytes(remForRaw / 2, 512);
  if (useHPad && (neededRaw > rawSlotBytes || (!isF32 && (neededRaw / 2) > 31000))) {
    useHPad = false;
  }
  int64_t ubUsed = offRawBase + 2 * rawSlotBytes;
  int64_t zeroSlot = (rawSlotBytes / inB) - kC0;

  // Check if BF16/FP16 needs 16-bit gather or float cast; for BF16/FP16 we can use 128-lane uint16_t gather!
  std::string qm = quantModeForOut(inTy);
  std::string rm = (pureFix && ep1 == "relu") ? "asc_relu_pre_mode::NORMAL" : "asc_relu_pre_mode::NONE";
  std::string load16 = isF16 ? "phylon_load_f16" : "phylon_load_bf16";
  std::string store16 = isF16 ? "phylon_store_f16" : "phylon_store_bf16";

  AscCodeBuilder cb;
  cb.line("// Generated by Tenon MLIR 18.1.8 Ascend 950DT (dav-3510) AscConvEmitter [M8 Universal ConvND Pre-Dot SimdVF + Law #24]");
  emitConvCubeHelpers(cb, true, !isF32 && !isF16, !isF32 && isF16);

  // ---- Emit SimdVF gather function (FP32 64-lane or BF16/FP16 128-lane) ----
  if (isF32) {
    if (!useMultiRow) {
      cb.open("__simd_vf__ inline void " + fnName + "_gather_vf(__ubuf__ float* ub_nz, __ubuf__ float* ub_raw, "
              "__ubuf__ float* uk_ckd, __ubuf__ float* uk_kh, __ubuf__ float* uk_kw, __ubuf__ float* uk_kd, "
              "__ubuf__ int32_t* ub_pstep, __ubuf__ uint32_t* ub_mod8, int32_t k0, int32_t ckd_lo, "
              "int32_t id_base, int32_t D_in, int32_t ih_d, int32_t span_h, int32_t iw_d, int32_t span_w, "
              "int32_t row_str, int32_t pln_str, int32_t zslot, int32_t n_pblk, int32_t SW_x8)");
      cb.line("uint32_t c64=64u; vector_bool m64=asc_update_mask_b32(c64); vector_int32_t vz=asc_duplicate_scalar(0), vsh=asc_duplicate_scalar(span_h), vsw=asc_duplicate_scalar(span_w), vzs=asc_duplicate_scalar(zslot);");
      cb.line("vector_int32_t vpstep=asc_loadalign(ub_pstep), vinc=asc_duplicate_scalar(SW_x8), vcilo=asc_duplicate_scalar(ckd_lo), vpstr=asc_duplicate_scalar(pln_str), vrstr=asc_duplicate_scalar(row_str), vihd=asc_duplicate_scalar(ih_d), viwd=asc_duplicate_scalar(iw_d);");
      cb.line("(void)uk_kd; (void)id_base; (void)D_in;");
      cb.open("for (int32_t kb=0; kb<" + I(kbBlks) + "; ++kb)");
      cb.line("int32_t koff=k0+kb*8; vector_uint32_t vm8=asc_loadalign(ub_mod8);");
      cb.line("vector_int32_t vckd=asc_sub(reinterpret_cast<vector_int32_t>(asc_gather(uk_ckd+koff,vm8,m64)),vcilo,m64);");
      cb.line("vector_int32_t vih=asc_add(reinterpret_cast<vector_int32_t>(asc_gather(uk_kh+koff,vm8,m64)),vihd,m64);");
      cb.line("vector_int32_t viwb=asc_add(reinterpret_cast<vector_int32_t>(asc_gather(uk_kw+koff,vm8,m64)),viwd,m64);");
      cb.line("vector_bool m_ok_h=asc_and(asc_ge(vih,vz,m64),asc_lt(vih,vsh,m64),m64);");
      if (is3d) {
        cb.line("vector_int32_t vid=asc_add(reinterpret_cast<vector_int32_t>(asc_gather(uk_kd+koff,vm8,m64)),asc_duplicate_scalar(id_base),m64);");
        cb.line("m_ok_h=asc_and(m_ok_h,asc_and(asc_ge(vid,vz,m64),asc_lt(vid,asc_duplicate_scalar(D_in),m64),m64),m64);");
      }
      cb.line("vector_int32_t vroff=asc_add(asc_mul(vckd,vpstr,m64),asc_mul(vih,vrstr,m64),m64); vector_int32_t viw=asc_add(viwb,vpstep,m64); __ubuf__ float* dst=ub_nz+kb*(n_pblk*64);");
      cb.open("for (int32_t pb=0; pb<n_pblk; ++pb)");
      cb.line("vector_bool mok=asc_and(m_ok_h,asc_and(asc_ge(viw,vz,m64),asc_lt(viw,vsw,m64),m64),m64);");
      cb.line("vector_int32_t vidx=asc_select(asc_add(vroff,viw,m64),vzs,mok); asc_storealign(dst+pb*64,asc_gather(ub_raw,reinterpret_cast<vector_uint32_t>(vidx),m64),m64); viw=asc_add(viw,vinc,m64);");
      cb.close(); cb.close(); cb.close();

      // Fast interior 2x-unrolled SimdVF gather (3 vector ops per pb, zero bounds checks)
      cb.open("__simd_vf__ inline void " + fnName + "_gather_fast_vf(__ubuf__ float* ub_nz, __ubuf__ float* ub_raw, "
              "__ubuf__ float* uk_ckd, __ubuf__ float* uk_kh, __ubuf__ float* uk_kw, "
              "__ubuf__ int32_t* ub_pstep, __ubuf__ uint32_t* ub_mod8, int32_t k0, int32_t ckd_lo, "
              "int32_t row_str, int32_t pln_str, int32_t n_pblk, int32_t SW_x8)");
      cb.line("uint32_t c64=64u; vector_bool m64=asc_update_mask_b32(c64);");
      cb.line("vector_int32_t vpstep=asc_loadalign(ub_pstep), vinc=asc_duplicate_scalar(SW_x8), vinc2=asc_duplicate_scalar(SW_x8*2), vcilo=asc_duplicate_scalar(ckd_lo), vpstr=asc_duplicate_scalar(pln_str), vrstr=asc_duplicate_scalar(row_str);");
      cb.open("for (int32_t kb=0; kb<" + I(kbBlks) + "; ++kb)");
      cb.line("int32_t koff=k0+kb*8; vector_uint32_t vm8=asc_loadalign(ub_mod8);");
      cb.line("vector_int32_t vckd=asc_sub(reinterpret_cast<vector_int32_t>(asc_gather(uk_ckd+koff,vm8,m64)),vcilo,m64);");
      cb.line("vector_int32_t vkh=reinterpret_cast<vector_int32_t>(asc_gather(uk_kh+koff,vm8,m64));");
      cb.line("vector_int32_t vkw=reinterpret_cast<vector_int32_t>(asc_gather(uk_kw+koff,vm8,m64));");
      cb.line("vector_int32_t vidx0=asc_add(asc_add(asc_mul(vckd,vpstr,m64),asc_mul(vkh,vrstr,m64),m64),asc_add(vkw,vpstep,m64),m64);");
      cb.line("vector_int32_t vidx1=asc_add(vidx0,vinc,m64); __ubuf__ float* dst=ub_nz+kb*(n_pblk*64);");
      cb.open("for (int32_t pb=0; pb<n_pblk; pb+=2)");
      cb.line("asc_storealign(dst+pb*64,asc_gather(ub_raw,reinterpret_cast<vector_uint32_t>(vidx0),m64),m64);");
      cb.line("asc_storealign(dst+(pb+1)*64,asc_gather(ub_raw,reinterpret_cast<vector_uint32_t>(vidx1),m64),m64);");
      cb.line("vidx0=asc_add(vidx0,vinc2,m64); vidx1=asc_add(vidx1,vinc2,m64);");
      cb.close(); cb.close(); cb.close();
    } else {
      if (useHPad) {
        cb.open("__simd_vf__ inline void " + fnName + "_zero_raw_vf(__ubuf__ float* ub_raw, int32_t n_vec)");
        cb.line("uint32_t c64=64u; vector_bool m64=asc_update_mask_b32(c64); vector_float vz=asc_duplicate_scalar(0.0f);");
        cb.line("for (int32_t i=0; i<n_vec; ++i) asc_storealign(ub_raw+i*64,vz,m64);");
        cb.close();
      }
      // Precompute (oh, ow) -> (pix_oh, pix_ow, pix_base) once per tile, reducing inner gather_vf pb loop to ~10 ops!
      cb.open("__simd_vf__ inline void " + fnName + "_prep_pix_vf(__ubuf__ int32_t* ub_oh_s, __ubuf__ int32_t* ub_ow_s, "
              "__ubuf__ int32_t* ub_pbase, __ubuf__ int32_t* ub_p07, int32_t oh0, int32_t ow0, int32_t OW_v, int32_t OH_v, "
              "int32_t SH_v, int32_t SW_v, int32_t PH_v, int32_t PW_v, int32_t ih_c_lo, int32_t row_str, int32_t n_pblk)");
      cb.line("uint32_t c64=64u; vector_bool m64=asc_update_mask_b32(c64); vector_int32_t vz=asc_duplicate_scalar(0), vsent=asc_duplicate_scalar(-1000000);");
      cb.line("vector_int32_t vp07=asc_loadalign(ub_p07), vow_lim=asc_duplicate_scalar(OW_v), voh_lim=asc_duplicate_scalar(OH_v), vshs=asc_duplicate_scalar(SH_v), vsws=asc_duplicate_scalar(SW_v);");
      cb.line("vector_int32_t vph=asc_duplicate_scalar(PH_v+ih_c_lo), vpw=asc_duplicate_scalar(PW_v), vrstr=asc_duplicate_scalar(row_str);");
      if (subpixMulti && owTile > OW) cb.line("vector_int32_t vow_max=asc_duplicate_scalar(" + I(OW - 1) + ");");
      if (subpixMulti) cb.line("vector_int32_t voh_max=asc_duplicate_scalar(OH_v-1);");
      cb.line("vector_int32_t voh=asc_duplicate_scalar(oh0), vow=asc_add(asc_duplicate_scalar(ow0),vp07,m64);");
      cb.line("for (int32_t w=0;w<8;++w) { vector_bool mw=asc_ge(vow,vow_lim,m64); vow=asc_select(asc_sub(vow,vow_lim,m64),vow,mw); voh=asc_select(asc_add_scalar(voh,1,m64),voh,mw); if (OW_v>=8) break; }");
      cb.open("for (int32_t pb=0; pb<n_pblk; ++pb)");
      cb.line("vector_bool mok_o=asc_lt(voh,voh_lim,m64);");
      cb.line("vector_int32_t vpoh_in=asc_sub(asc_mul(voh,vshs,m64),vph,m64);");
      cb.line("vector_int32_t vpoh=asc_select(vpoh_in,vsent,mok_o);");
      std::string vowExpr = (subpixMulti && owTile > OW) ? "asc_min(vow,vow_max,m64)" : "vow";
      cb.line("vector_int32_t vpow=asc_sub(asc_mul(" + vowExpr + ",vsws,m64),vpw,m64);");
      std::string vpowBaseExpr = useHPad ? ("asc_add_scalar(vpow," + I(padLeftAl) + ",m64)") : "vpow";
      if (subpixMulti) {
        cb.line("vector_int32_t vpoh_c=asc_sub(asc_mul(asc_min(voh,voh_max,m64),vshs,m64),vph,m64);");
        cb.line("vector_int32_t vpbase=asc_add(asc_mul(vpoh_c,vrstr,m64)," + vpowBaseExpr + ",m64);");
      } else {
        cb.line("vector_int32_t vpbase=asc_select(asc_add(asc_mul(vpoh,vrstr,m64)," + vpowBaseExpr + ",m64),vz,mok_o);");
      }
      cb.line("asc_storealign(ub_oh_s+pb*64,vpoh,m64); asc_storealign(ub_ow_s+pb*64,vpow,m64); asc_storealign(ub_pbase+pb*64,vpbase,m64);");
      cb.line("vow=asc_add_scalar(vow,8,m64); for (int32_t w=0;w<8;++w) { vector_bool mwr=asc_ge(vow,vow_lim,m64); vow=asc_select(asc_sub(vow,vow_lim,m64),vow,mwr); voh=asc_select(asc_add_scalar(voh,1,m64),voh,mwr); if (OW_v>=8) break; }");
      cb.close(); cb.close();

      cb.open("__simd_vf__ inline void " + fnName + "_gather_vf(__ubuf__ float* ub_nz, __ubuf__ float* ub_raw, "
              "__ubuf__ float* uk_ckd, __ubuf__ float* uk_kh, __ubuf__ float* uk_kw, __ubuf__ float* uk_kd, "
              "__ubuf__ int32_t* ub_oh_s, __ubuf__ int32_t* ub_ow_s, __ubuf__ int32_t* ub_pbase, __ubuf__ uint32_t* ub_mod8, "
              "int32_t k0, int32_t ckd_lo, int32_t id_base, int32_t D_in, int32_t span_h, int32_t W_in_v, "
              "int32_t row_str, int32_t pln_str, int32_t zslot, int32_t n_pblk)");
      cb.line("uint32_t c64=64u; vector_bool m64=asc_update_mask_b32(c64); vector_int32_t vz=asc_duplicate_scalar(0), vsh=asc_duplicate_scalar(span_h), vwin=asc_duplicate_scalar(W_in_v), vzs=asc_duplicate_scalar(zslot);");
      cb.line("vector_int32_t vcilo=asc_duplicate_scalar(ckd_lo), vpstr=asc_duplicate_scalar(pln_str), vrstr=asc_duplicate_scalar(row_str);");
      cb.line("(void)uk_kd; (void)id_base; (void)D_in;");
      cb.open("for (int32_t kb=0; kb<" + I(kbBlks) + "; ++kb)");
      cb.line("int32_t koff=k0+kb*8; vector_uint32_t vm8=asc_loadalign(ub_mod8);");
      cb.line("vector_int32_t vpoff=asc_mul(asc_sub(reinterpret_cast<vector_int32_t>(asc_gather(uk_ckd+koff,vm8,m64)),vcilo,m64),vpstr,m64);");
      cb.line("vector_int32_t vkh=reinterpret_cast<vector_int32_t>(asc_gather(uk_kh+koff,vm8,m64));");
      cb.line("vector_int32_t vkw=reinterpret_cast<vector_int32_t>(asc_gather(uk_kw+koff,vm8,m64));");
      cb.line("vector_int32_t vpkoff=asc_add(vpoff,asc_add(asc_mul(vkh,vrstr,m64),vkw,m64),m64);");
      if (is3d) {
        cb.line("vector_int32_t vid=asc_add(reinterpret_cast<vector_int32_t>(asc_gather(uk_kd+koff,vm8,m64)),asc_duplicate_scalar(id_base),m64);");
        cb.line("vector_bool m_dok=asc_and(asc_ge(vid,vz,m64),asc_lt(vid,asc_duplicate_scalar(D_in),m64),m64);");
      }
      cb.line("__ubuf__ float* dst=ub_nz+kb*(n_pblk*64);");
      cb.open("for (int32_t pb=0; pb<n_pblk; ++pb)");
      cb.line("vector_int32_t vih=asc_add(asc_loadalign(ub_oh_s+pb*64),vkh,m64), viw=asc_add(asc_loadalign(ub_ow_s+pb*64),vkw,m64);");
      cb.line("vector_bool mh=asc_and(asc_ge(vih,vz,m64),asc_lt(vih,vsh,m64),m64), mw=asc_and(asc_ge(viw,vz,m64),asc_lt(viw,vwin,m64),m64);");
      cb.line(is3d ? "vector_bool mok=asc_and(m_dok,asc_and(mh,mw,m64),m64);" : "vector_bool mok=asc_and(mh,mw,m64);");
      cb.line("vector_int32_t vidx=asc_select(asc_add(vpkoff,asc_loadalign(ub_pbase+pb*64),m64),vzs,mok);");
      cb.line("asc_storealign(dst+pb*64,asc_gather(ub_raw,reinterpret_cast<vector_uint32_t>(vidx),m64),m64);");
      cb.close(); cb.close(); cb.close();

      // Fast interior 2x-unrolled multi-row SimdVF gather (4 vector ops per pb, zero bounds checks)
      cb.open("__simd_vf__ inline void " + fnName + "_gather_fast_vf(__ubuf__ float* ub_nz, __ubuf__ float* ub_raw, "
              "__ubuf__ float* uk_ckd, __ubuf__ float* uk_kh, __ubuf__ float* uk_kw, "
              "__ubuf__ int32_t* ub_pbase, __ubuf__ uint32_t* ub_mod8, int32_t k0, int32_t ckd_lo, "
              "int32_t row_str, int32_t pln_str, int32_t n_pblk)");
      cb.line("uint32_t c64=64u; vector_bool m64=asc_update_mask_b32(c64);");
      cb.line("vector_int32_t vcilo=asc_duplicate_scalar(ckd_lo), vpstr=asc_duplicate_scalar(pln_str), vrstr=asc_duplicate_scalar(row_str);");
      cb.open("for (int32_t kb=0; kb<" + I(kbBlks) + "; ++kb)");
      cb.line("int32_t koff=k0+kb*8; vector_uint32_t vm8=asc_loadalign(ub_mod8);");
      cb.line("vector_int32_t vpoff=asc_mul(asc_sub(reinterpret_cast<vector_int32_t>(asc_gather(uk_ckd+koff,vm8,m64)),vcilo,m64),vpstr,m64);");
      cb.line("vector_int32_t vkh=reinterpret_cast<vector_int32_t>(asc_gather(uk_kh+koff,vm8,m64));");
      cb.line("vector_int32_t vkw=reinterpret_cast<vector_int32_t>(asc_gather(uk_kw+koff,vm8,m64));");
      cb.line("vector_int32_t vpkoff=asc_add(vpoff,asc_add(asc_mul(vkh,vrstr,m64),vkw,m64),m64); __ubuf__ float* dst=ub_nz+kb*(n_pblk*64);");
      cb.open("for (int32_t pb=0; pb<n_pblk; pb+=2)");
      cb.line("vector_int32_t vi0=asc_add(vpkoff,asc_loadalign(ub_pbase+pb*64),m64), vi1=asc_add(vpkoff,asc_loadalign(ub_pbase+(pb+1)*64),m64);");
      cb.line("asc_storealign(dst+pb*64,asc_gather(ub_raw,reinterpret_cast<vector_uint32_t>(vi0),m64),m64);");
      cb.line("asc_storealign(dst+(pb+1)*64,asc_gather(ub_raw,reinterpret_cast<vector_uint32_t>(vi1),m64),m64);");
      cb.close(); cb.close(); cb.close();
    }
  } else {
    // BF16 / FP16 128-lane uint16_t SimdVF gather (8 pixels x 16 k-values per cycle!)
    // Use int16_t vector ops (guaranteed <= 32767 element offsets inside <= 64 KiB raw slot = 32768 u16!)
    if (rawSlotBytes > 64512) { rawSlotBytes = 64512; ubUsed = offRawBase + 2 * rawSlotBytes; zeroSlot = (rawSlotBytes / 2) - 16; }
    if (!useMultiRow) {
      cb.open("__simd_vf__ inline void " + fnName + "_gather_vf(__ubuf__ uint16_t* ub_nz, __ubuf__ uint16_t* ub_raw, "
              "__ubuf__ uint16_t* uk_ckd, __ubuf__ uint16_t* uk_kh, __ubuf__ uint16_t* uk_kw, __ubuf__ uint16_t* uk_kd, "
              "__ubuf__ int16_t* ub_pstep, __ubuf__ uint16_t* ub_mod16, int32_t k0, int32_t ckd_lo, "
              "int32_t id_base, int32_t D_in, int32_t ih_d, int32_t span_h, int32_t iw_d, int32_t span_w, "
              "int32_t row_str, int32_t pln_str, int32_t zslot, int32_t n_pblk, int32_t SW_x8)");
      cb.line("uint32_t c128=128u; vector_bool m128=asc_update_mask_b16(c128); vector_int16_t vz=asc_duplicate_scalar(static_cast<int16_t>(0)), vsh=asc_duplicate_scalar(static_cast<int16_t>(span_h)), vsw=asc_duplicate_scalar(static_cast<int16_t>(span_w)), vzs=asc_duplicate_scalar(static_cast<int16_t>(zslot));");
      cb.line("vector_int16_t vpstep=asc_loadalign(ub_pstep), vinc=asc_duplicate_scalar(static_cast<int16_t>(SW_x8)), vcilo=asc_duplicate_scalar(static_cast<int16_t>(ckd_lo)), vpstr=asc_duplicate_scalar(static_cast<int16_t>(pln_str)), vrstr=asc_duplicate_scalar(static_cast<int16_t>(row_str)), vihd=asc_duplicate_scalar(static_cast<int16_t>(ih_d)), viwd=asc_duplicate_scalar(static_cast<int16_t>(iw_d));");
      cb.line("(void)uk_kd; (void)id_base; (void)D_in;");
      cb.open("for (int32_t kb=0; kb<" + I(kbBlks) + "; ++kb)");
      cb.line("int32_t koff=k0+kb*16; vector_uint16_t vm16=asc_loadalign(ub_mod16);");
      cb.line("vector_int16_t vckd=asc_sub(reinterpret_cast<vector_int16_t>(asc_gather(uk_ckd+koff,vm16,m128)),vcilo,m128);");
      cb.line("vector_int16_t vih=asc_add(reinterpret_cast<vector_int16_t>(asc_gather(uk_kh+koff,vm16,m128)),vihd,m128);");
      cb.line("vector_int16_t viwb=asc_add(reinterpret_cast<vector_int16_t>(asc_gather(uk_kw+koff,vm16,m128)),viwd,m128);");
      cb.line("vector_bool m_ok_h=asc_and(asc_ge(vih,vz,m128),asc_lt(vih,vsh,m128),m128);");
      if (is3d) {
        cb.line("vector_int16_t vid=asc_add(reinterpret_cast<vector_int16_t>(asc_gather(uk_kd+koff,vm16,m128)),asc_duplicate_scalar(static_cast<int16_t>(id_base)),m128);");
        cb.line("m_ok_h=asc_and(m_ok_h,asc_and(asc_ge(vid,vz,m128),asc_lt(vid,asc_duplicate_scalar(static_cast<int16_t>(D_in)),m128),m128),m128);");
      }
      cb.line("vector_int16_t vroff=asc_add(asc_mul(vckd,vpstr,m128),asc_mul(vih,vrstr,m128),m128); vector_int16_t viw=asc_add(viwb,vpstep,m128); __ubuf__ uint16_t* dst=ub_nz+kb*(n_pblk*128);");
      cb.open("for (int32_t pb=0; pb<n_pblk; ++pb)");
      cb.line("vector_bool mok=asc_and(m_ok_h,asc_and(asc_ge(viw,vz,m128),asc_lt(viw,vsw,m128),m128),m128);");
      cb.line("vector_int16_t vidx=asc_select(asc_add(vroff,viw,m128),vzs,mok); asc_storealign(dst+pb*128,asc_gather(ub_raw,reinterpret_cast<vector_uint16_t>(vidx),m128),m128); viw=asc_add(viw,vinc,m128);");
      cb.close(); cb.close(); cb.close();

      cb.open("__simd_vf__ inline void " + fnName + "_gather_fast_vf(__ubuf__ uint16_t* ub_nz, __ubuf__ uint16_t* ub_raw, "
              "__ubuf__ uint16_t* uk_ckd, __ubuf__ uint16_t* uk_kh, __ubuf__ uint16_t* uk_kw, "
              "__ubuf__ int16_t* ub_pstep, __ubuf__ uint16_t* ub_mod16, int32_t k0, int32_t ckd_lo, "
              "int32_t row_str, int32_t pln_str, int32_t n_pblk, int32_t SW_x8)");
      cb.line("uint32_t c128=128u; vector_bool m128=asc_update_mask_b16(c128);");
      cb.line("vector_int16_t vpstep=asc_loadalign(ub_pstep), vinc=asc_duplicate_scalar(static_cast<int16_t>(SW_x8)), vinc2=asc_duplicate_scalar(static_cast<int16_t>(SW_x8*2)), vcilo=asc_duplicate_scalar(static_cast<int16_t>(ckd_lo)), vpstr=asc_duplicate_scalar(static_cast<int16_t>(pln_str)), vrstr=asc_duplicate_scalar(static_cast<int16_t>(row_str));");
      cb.open("for (int32_t kb=0; kb<" + I(kbBlks) + "; ++kb)");
      cb.line("int32_t koff=k0+kb*16; vector_uint16_t vm16=asc_loadalign(ub_mod16);");
      cb.line("vector_int16_t vckd=asc_sub(reinterpret_cast<vector_int16_t>(asc_gather(uk_ckd+koff,vm16,m128)),vcilo,m128);");
      cb.line("vector_int16_t vkh=reinterpret_cast<vector_int16_t>(asc_gather(uk_kh+koff,vm16,m128));");
      cb.line("vector_int16_t vkw=reinterpret_cast<vector_int16_t>(asc_gather(uk_kw+koff,vm16,m128));");
      cb.line("vector_int16_t vidx0=asc_add(asc_add(asc_mul(vckd,vpstr,m128),asc_mul(vkh,vrstr,m128),m128),asc_add(vkw,vpstep,m128),m128);");
      cb.line("vector_int16_t vidx1=asc_add(vidx0,vinc,m128); __ubuf__ uint16_t* dst=ub_nz+kb*(n_pblk*128);");
      cb.open("for (int32_t pb=0; pb<n_pblk; pb+=2)");
      cb.line("asc_storealign(dst+pb*128,asc_gather(ub_raw,reinterpret_cast<vector_uint16_t>(vidx0),m128),m128);");
      cb.line("asc_storealign(dst+(pb+1)*128,asc_gather(ub_raw,reinterpret_cast<vector_uint16_t>(vidx1),m128),m128);");
      cb.line("vidx0=asc_add(vidx0,vinc2,m128); vidx1=asc_add(vidx1,vinc2,m128);");
      cb.close(); cb.close(); cb.close();
    } else {
      if (useHPad) {
        cb.open("__simd_vf__ inline void " + fnName + "_zero_raw_vf(__ubuf__ uint16_t* ub_raw, int32_t n_vec)");
        cb.line("uint32_t c128=128u; vector_bool m128=asc_update_mask_b16(c128); vector_uint16_t vz=asc_duplicate_scalar(static_cast<uint16_t>(0));");
        cb.line("for (int32_t i=0; i<n_vec; ++i) asc_storealign(ub_raw+i*128,vz,m128);");
        cb.close();
      }
      cb.open("__simd_vf__ inline void " + fnName + "_prep_pix_vf(__ubuf__ int16_t* ub_oh_s, __ubuf__ int16_t* ub_ow_s, "
              "__ubuf__ int16_t* ub_pbase, __ubuf__ int16_t* ub_p07, int32_t oh0, int32_t ow0, int32_t OW_v, int32_t OH_v, "
              "int32_t SH_v, int32_t SW_v, int32_t PH_v, int32_t PW_v, int32_t ih_c_lo, int32_t row_str, int32_t n_pblk)");
      cb.line("uint32_t c128=128u; vector_bool m128=asc_update_mask_b16(c128); vector_int16_t vz=asc_duplicate_scalar(static_cast<int16_t>(0)), vsent=asc_duplicate_scalar(static_cast<int16_t>(-10000));");
      cb.line("vector_int16_t vp07=asc_loadalign(ub_p07), vow_lim=asc_duplicate_scalar(static_cast<int16_t>(OW_v)), voh_lim=asc_duplicate_scalar(static_cast<int16_t>(OH_v)), vshs=asc_duplicate_scalar(static_cast<int16_t>(SH_v)), vsws=asc_duplicate_scalar(static_cast<int16_t>(SW_v));");
      cb.line("vector_int16_t vph=asc_duplicate_scalar(static_cast<int16_t>(PH_v+ih_c_lo)), vpw=asc_duplicate_scalar(static_cast<int16_t>(PW_v)), vrstr=asc_duplicate_scalar(static_cast<int16_t>(row_str));");
      if (subpixMulti && owTile > OW) cb.line("vector_int16_t vow_max=asc_duplicate_scalar(static_cast<int16_t>(" + I(OW - 1) + "));");
      if (subpixMulti) cb.line("vector_int16_t voh_max=asc_duplicate_scalar(static_cast<int16_t>(OH_v-1));");
      cb.line("vector_int16_t voh=asc_duplicate_scalar(static_cast<int16_t>(oh0)), vow=asc_add(asc_duplicate_scalar(static_cast<int16_t>(ow0)),vp07,m128);");
      cb.line("for (int32_t w=0;w<8;++w) { vector_bool mw=asc_ge(vow,vow_lim,m128); vow=asc_select(asc_sub(vow,vow_lim,m128),vow,mw); voh=asc_select(asc_add_scalar(voh,static_cast<int16_t>(1),m128),voh,mw); if (OW_v>=8) break; }");
      cb.open("for (int32_t pb=0; pb<n_pblk; ++pb)");
      cb.line("vector_bool mok_o=asc_lt(voh,voh_lim,m128);");
      cb.line("vector_int16_t vpoh=asc_select(asc_sub(asc_mul(voh,vshs,m128),vph,m128),vsent,mok_o);");
      std::string vowExpr16 = (subpixMulti && owTile > OW) ? "asc_min(vow,vow_max,m128)" : "vow";
      cb.line("vector_int16_t vpow=asc_sub(asc_mul(" + vowExpr16 + ",vsws,m128),vpw,m128);");
      std::string vpowBase16 = useHPad ? ("asc_add_scalar(vpow,static_cast<int16_t>(" + I(padLeftAl) + "),m128)") : "vpow";
      if (subpixMulti) {
        cb.line("vector_int16_t vpoh_c=asc_sub(asc_mul(asc_min(voh,voh_max,m128),vshs,m128),vph,m128);");
        cb.line("vector_int16_t vpbase=asc_add(asc_mul(vpoh_c,vrstr,m128)," + vpowBase16 + ",m128);");
      } else {
        cb.line("vector_int16_t vpbase=asc_select(asc_add(asc_mul(vpoh,vrstr,m128)," + vpowBase16 + ",m128),vz,mok_o);");
      }
      cb.line("asc_storealign(ub_oh_s+pb*128,vpoh,m128); asc_storealign(ub_ow_s+pb*128,vpow,m128); asc_storealign(ub_pbase+pb*128,vpbase,m128);");
      cb.line("vow=asc_add_scalar(vow,static_cast<int16_t>(8),m128); for (int32_t w=0;w<8;++w) { vector_bool mwr=asc_ge(vow,vow_lim,m128); vow=asc_select(asc_sub(vow,vow_lim,m128),vow,mwr); voh=asc_select(asc_add_scalar(voh,static_cast<int16_t>(1),m128),voh,mwr); if (OW_v>=8) break; }");
      cb.close(); cb.close();

      cb.open("__simd_vf__ inline void " + fnName + "_gather_vf(__ubuf__ uint16_t* ub_nz, __ubuf__ uint16_t* ub_raw, "
              "__ubuf__ uint16_t* uk_ckd, __ubuf__ uint16_t* uk_kh, __ubuf__ uint16_t* uk_kw, __ubuf__ uint16_t* uk_kd, "
              "__ubuf__ int16_t* ub_oh_s, __ubuf__ int16_t* ub_ow_s, __ubuf__ int16_t* ub_pbase, __ubuf__ uint16_t* ub_mod16, "
              "int32_t k0, int32_t ckd_lo, int32_t id_base, int32_t D_in, int32_t span_h, int32_t W_in_v, "
              "int32_t row_str, int32_t pln_str, int32_t zslot, int32_t n_pblk)");
      cb.line("uint32_t c128=128u; vector_bool m128=asc_update_mask_b16(c128); vector_int16_t vz=asc_duplicate_scalar(static_cast<int16_t>(0)), vsh=asc_duplicate_scalar(static_cast<int16_t>(span_h)), vwin=asc_duplicate_scalar(static_cast<int16_t>(W_in_v)), vzs=asc_duplicate_scalar(static_cast<int16_t>(zslot));");
      cb.line("vector_int16_t vcilo=asc_duplicate_scalar(static_cast<int16_t>(ckd_lo)), vpstr=asc_duplicate_scalar(static_cast<int16_t>(pln_str)), vrstr=asc_duplicate_scalar(static_cast<int16_t>(row_str));");
      cb.line("(void)uk_kd; (void)id_base; (void)D_in;");
      cb.open("for (int32_t kb=0; kb<" + I(kbBlks) + "; ++kb)");
      cb.line("int32_t koff=k0+kb*16; vector_uint16_t vm16=asc_loadalign(ub_mod16);");
      cb.line("vector_int16_t vpoff=asc_mul(asc_sub(reinterpret_cast<vector_int16_t>(asc_gather(uk_ckd+koff,vm16,m128)),vcilo,m128),vpstr,m128);");
      cb.line("vector_int16_t vkh=reinterpret_cast<vector_int16_t>(asc_gather(uk_kh+koff,vm16,m128));");
      cb.line("vector_int16_t vkw=reinterpret_cast<vector_int16_t>(asc_gather(uk_kw+koff,vm16,m128));");
      cb.line("vector_int16_t vpkoff=asc_add(vpoff,asc_add(asc_mul(vkh,vrstr,m128),vkw,m128),m128);");
      if (is3d) {
        cb.line("vector_int16_t vid=asc_add(reinterpret_cast<vector_int16_t>(asc_gather(uk_kd+koff,vm16,m128)),asc_duplicate_scalar(static_cast<int16_t>(id_base)),m128);");
        cb.line("vector_bool m_dok=asc_and(asc_ge(vid,vz,m128),asc_lt(vid,asc_duplicate_scalar(static_cast<int16_t>(D_in)),m128),m128);");
      }
      cb.line("__ubuf__ uint16_t* dst=ub_nz+kb*(n_pblk*128);");
      cb.open("for (int32_t pb=0; pb<n_pblk; ++pb)");
      cb.line("vector_int16_t vih=asc_add(asc_loadalign(ub_oh_s+pb*128),vkh,m128), viw=asc_add(asc_loadalign(ub_ow_s+pb*128),vkw,m128);");
      cb.line("vector_bool mh=asc_and(asc_ge(vih,vz,m128),asc_lt(vih,vsh,m128),m128), mw=asc_and(asc_ge(viw,vz,m128),asc_lt(viw,vwin,m128),m128);");
      cb.line(is3d ? "vector_bool mok=asc_and(m_dok,asc_and(mh,mw,m128),m128);" : "vector_bool mok=asc_and(mh,mw,m128);");
      cb.line("vector_int16_t vidx=asc_select(asc_add(vpkoff,asc_loadalign(ub_pbase+pb*128),m128),vzs,mok);");
      cb.line("asc_storealign(dst+pb*128,asc_gather(ub_raw,reinterpret_cast<vector_uint16_t>(vidx),m128),m128);");
      cb.close(); cb.close(); cb.close();

      cb.open("__simd_vf__ inline void " + fnName + "_gather_fast_vf(__ubuf__ uint16_t* ub_nz, __ubuf__ uint16_t* ub_raw, "
              "__ubuf__ uint16_t* uk_ckd, __ubuf__ uint16_t* uk_kh, __ubuf__ uint16_t* uk_kw, "
              "__ubuf__ int16_t* ub_pbase, __ubuf__ uint16_t* ub_mod16, int32_t k0, int32_t ckd_lo, "
              "int32_t row_str, int32_t pln_str, int32_t n_pblk)");
      cb.line("uint32_t c128=128u; vector_bool m128=asc_update_mask_b16(c128);");
      cb.line("vector_int16_t vcilo=asc_duplicate_scalar(static_cast<int16_t>(ckd_lo)), vpstr=asc_duplicate_scalar(static_cast<int16_t>(pln_str)), vrstr=asc_duplicate_scalar(static_cast<int16_t>(row_str));");
      cb.open("for (int32_t kb=0; kb<" + I(kbBlks) + "; ++kb)");
      cb.line("int32_t koff=k0+kb*16; vector_uint16_t vm16=asc_loadalign(ub_mod16);");
      cb.line("vector_int16_t vpoff=asc_mul(asc_sub(reinterpret_cast<vector_int16_t>(asc_gather(uk_ckd+koff,vm16,m128)),vcilo,m128),vpstr,m128);");
      cb.line("vector_int16_t vkh=reinterpret_cast<vector_int16_t>(asc_gather(uk_kh+koff,vm16,m128));");
      cb.line("vector_int16_t vkw=reinterpret_cast<vector_int16_t>(asc_gather(uk_kw+koff,vm16,m128));");
      cb.line("vector_int16_t vpkoff=asc_add(vpoff,asc_add(asc_mul(vkh,vrstr,m128),vkw,m128),m128); __ubuf__ uint16_t* dst=ub_nz+kb*(n_pblk*128);");
      cb.open("for (int32_t pb=0; pb<n_pblk; pb+=2)");
      cb.line("vector_int16_t vi0=asc_add(vpkoff,asc_loadalign(ub_pbase+pb*128),m128), vi1=asc_add(vpkoff,asc_loadalign(ub_pbase+(pb+1)*128),m128);");
      cb.line("asc_storealign(dst+pb*128,asc_gather(ub_raw,reinterpret_cast<vector_uint16_t>(vi0),m128),m128);");
      cb.line("asc_storealign(dst+(pb+1)*128,asc_gather(ub_raw,reinterpret_cast<vector_uint16_t>(vi1),m128),m128);");
      cb.close(); cb.close(); cb.close();
    }
  }

  // ---- Emit fused epilogue VF if !pureFix ----
  if (!pureFix) {
    if (hasBias && !isF32) {
      cb.line("__simd_vf__ inline void " + fnName + "_bias_vf(__ubuf__ float* d, __ubuf__ " + inTy + "* s, int32_t n) { uint32_t c64=64u; vector_bool mk=asc_update_mask_b32(c64); for (int32_t i=0;i<n;i+=64) asc_storealign(d+i," + load16 + "(s+i,mk),mk); }");
    }
    bool ep1Uses1 = (ep1 == "leaky_relu" || ep1 == "mul_scalar" || ep1 == "scale" ||
                     ep1 == "add_scalar" || ep1 == "min_scalar" || ep1 == "max_scalar");
    if (isSubpix) {
      cb.open("__simd_vf__ inline void " + fnName + "_subpix_ep_vf(__ubuf__ " + inTy + "* dst, __ubuf__ float* src, __ubuf__ float* ub_pair, __ubuf__ float* bf, int32_t r0, int32_t rows, int32_t bn_cols, float p0, float p1)");
      cb.line("uint32_t c64=64u; vector_bool m64=asc_update_mask_b32(c64); vector_float v_zero=asc_duplicate_scalar(0.0f), v_one=asc_duplicate_scalar(1.0f), v_gc1=asc_duplicate_scalar(-1.5957691216f), v_gc2=asc_duplicate_scalar(-0.0713548163f); (void)v_zero; (void)v_one; (void)v_gc1; (void)v_gc2; (void)p0; (void)p1; (void)bf; (void)ub_pair; (void)r0;");
      cb.line("int32_t n_pairs = rows >> 1;");
      cb.open("for (int32_t p=0; p<n_pairs; ++p)");
      cb.line(hasBias ? ("float bv=bf[(r0+(p<<1))>>" + I(nPhShift) + "];") : "float bv=0.0f;");
      cb.line("__ubuf__ float* re=src+(p*2)*bn_cols; __ubuf__ float* ro=re+bn_cols; __ubuf__ " + inTy + "* rd=dst+(p*2)*bn_cols;");
      cb.open("for (int32_t c=0; c<bn_cols; c+=64)");
      cb.line(hasBias ? "vector_float v_even=asc_add_scalar(asc_loadalign(re+c),bv,m64), v_odd=asc_add_scalar(asc_loadalign(ro+c),bv,m64);" : "vector_float v_even=asc_loadalign(re+c), v_odd=asc_loadalign(ro+c);");
      emitSimdPointwiseOp(cb, ep1, "v_even", "p0", "p1");
      emitSimdPointwiseOp(cb, ep2, "v_even", ep1Uses1 ? "p1" : "p0", "p1");
      emitSimdPointwiseOp(cb, ep1, "v_odd", "p0", "p1");
      emitSimdPointwiseOp(cb, ep2, "v_odd", ep1Uses1 ? "p1" : "p0", "p1");
      cb.line("vector_float vlo, vhi; asc_intlv(vlo, vhi, v_even, v_odd);");
      if (isF32) {
        cb.line("asc_storealign(ub_pair+c*2,vlo,m64); asc_storealign(ub_pair+c*2+64,vhi,m64);");
      } else {
        cb.line(store16 + "(rd+c*2,vlo,m64); " + store16 + "(rd+c*2+64,vhi,m64);");
      }
      cb.close();
      if (isF32) {
        cb.line("asc_mem_bar(VST_VLD);");
        cb.line("for (int32_t c=0; c<bn_cols*2; c+=64) asc_storealign(rd+c,asc_loadalign(ub_pair+c),m64);");
        cb.line("asc_mem_bar(VST_VLD);");
      }
      cb.close(); cb.close();
    } else {
      cb.open("__simd_vf__ inline void " + fnName + "_ep_vf(__ubuf__ " + inTy + "* dst, __ubuf__ float* src, __ubuf__ float* bf, int32_t rows, int32_t bn_cols, float p0, float p1)");
      cb.line("uint32_t c64=64u; vector_bool m64=asc_update_mask_b32(c64); vector_float v_zero=asc_duplicate_scalar(0.0f), v_one=asc_duplicate_scalar(1.0f), v_gc1=asc_duplicate_scalar(-1.5957691216f), v_gc2=asc_duplicate_scalar(-0.0713548163f); (void)v_zero; (void)v_one; (void)v_gc1; (void)v_gc2; (void)p0; (void)p1; (void)bf;");
      cb.open("for (int32_t r=0; r<rows; ++r)");
      cb.line(hasBias ? "float bv=bf[r];" : "float bv=0.0f;");
      cb.line("__ubuf__ float* ri=src+r*bn_cols; __ubuf__ " + inTy + "* ro=dst+r*bn_cols;");
      cb.open("for (int32_t c=0; c<bn_cols; c+=64)");
      cb.line(hasBias ? "vector_float vx=asc_add_scalar(asc_loadalign(ri+c),bv,m64);" : "vector_float vx=asc_loadalign(ri+c);");
      emitSimdPointwiseOp(cb, ep1, "vx", "p0", "p1");
      emitSimdPointwiseOp(cb, ep2, "vx", ep1Uses1 ? "p1" : "p0", "p1");
      cb.line(isF32 ? "asc_storealign(ro+c,vx,m64);" : (store16 + "(ro+c,vx,m64);"));
      cb.close(); cb.close(); cb.close();
    }
  }

  // ---- Kernel Entry: buf_0=X, buf_1=W, buf_2=Bias, buf_3=Y, arg_0=N*OD*OH*OW, arg_1=Co_tot, [optional arg_2=p0, arg_3=p1] ----
  cb.open(buildConvSig("__mix__(1, 2)", fnName, params));
  cb.line("asc_init();");
  cb.line("constexpr int32_t BM=" + I(bm) + ", BN=" + I(bn) + ", HALF_N=" + I(halfN) + ", BK=" + I(bk) +
          ", K_SUB=" + I(kSub) + ", K_C0=" + I(kC0) + ", L1_STAGES=" + I(l1St) + ", L0C_STAGES=" + I(l0cSt) + ";");
  cb.line("constexpr int32_t D_IN=" + I(D_in) + ", H_IN=" + I(H_in) + ", W_IN=" + I(W_in) + ", OD=" + I(OD) +
          ", OH=" + I(OH) + ", OW=" + I(OW) + ", HW_OUT=" + I(hwOut) + ", DHW_OUT=" + I(OD * hwOut) + ";");
  cb.line("constexpr int32_t GROUPS=" + I(groups) + ", CI_G=" + I(CiG) + ", KD=" + I(KD) + ", KH=" + I(KH) +
          ", KW=" + I(KW) + ", KHW=" + I(KH * KW) + ", K_VOL=" + I(KD * KH * KW) + ", K_TOT=" + I(K_tot) + ";");
  cb.line("constexpr int32_t SD=" + I(SD) + ", SH=" + I(SH) + ", SW=" + I(SW) + ", PD=" + I(PD) +
          ", PH=" + I(PH) + ", PW=" + I(PW) + ", DD=" + I(DD) + ", DH=" + I(DH) + ", DW=" + I(DW) + ";");
  if (isSubpix) {
    cb.line("constexpr int32_t SUBPIX_D=" + I(subpixD) + ", SUBPIX_H=" + I(subpixH) + ", SUBPIX_YD=" + I(subpixYD) +
            ", SUBPIX_YH=" + I(subpixYH) + ", SUBPIX_YW=" + I(subpixYW) + ", N_PH=" + I(nPh) +
            ", N_PH_SHIFT=" + I(nPhShift) + ", SUBPIX_H_SHIFT=" + I(subpixHShift) + ";");
  }
  if (subpixMulti) {
    cb.line("constexpr int32_t OW_TILE=" + I(owTile) + ", SUBPIX_RPT=" + I(subpixRPT) + ";");
  }
  if (useHPad) {
    cb.line("constexpr int32_t HPAD_L=" + I(padLeftAl) + ", HPAD_ROW_STR=" + I(wAlHPad) + ";");
  }
  cb.line("constexpr int32_t L1_A_ELEMS=BM*BK, L1_B_ELEMS=BK*BN, L1_STAGE_ELEMS=L1_A_ELEMS+L1_B_ELEMS, L0_HALF_ELEMS=" + I(32768 / inB) + ", L0C_STAGE_ELEMS=BM*BN;");
  int numScalarArgs = 0;
  for (const auto &kp : params) if (!kp.isMemref) ++numScalarArgs;
  std::string epP0Expr = (numScalarArgs >= 3) ? "static_cast<float>(arg_2)" : "0.0f";
  std::string epP1Expr = (numScalarArgs >= 4) ? "static_cast<float>(arg_3)" : "0.0f";
  cb.line("int32_t N_batch=arg_0/DHW_OUT, Co_tot=arg_1, Co_g=Co_tot/GROUPS, num_k=(K_TOT+BK-1)/BK, tm_cnt=(Co_g+BM-1)/BM;");
  if (isSubpix) {
    cb.line("int32_t Co_real_tot=Co_tot>>N_PH_SHIFT, Co_real_g=Co_g>>N_PH_SHIFT; (void)Co_real_tot; (void)Co_real_g;");
  }
  if (!useMultiRow) {
    cb.line("int32_t tw_cnt=(OW+BN-1)/BN, sp_tiles=OD*OH*tw_cnt;");
  } else if (subpixMulti) {
    cb.line("int32_t tp_cnt=(OH+SUBPIX_RPT-1)/SUBPIX_RPT, sp_tiles=OD*tp_cnt;");
  } else {
    cb.line("int32_t tp_cnt=(HW_OUT+BN-1)/BN, sp_tiles=OD*tp_cnt;");
  }
  cb.line("int32_t total_tiles=N_batch*GROUPS*sp_tiles*tm_cnt, bid=static_cast<int32_t>(block_idx), grid=static_cast<int32_t>(block_num);");
  cb.line("int32_t base_t=total_tiles/grid, rem_t=total_tiles%grid, t_beg=bid*base_t+((bid<rem_t)?bid:rem_t), t_end=t_beg+base_t+((bid<rem_t)?1:0);");

  // ---- AIC Side ----
  cb.open("if ASC_IS_AIC");
  if (isF32) cb.line("asc_set_hf32_round_mode(asc_hf32_round_mode::NEAREST_EVEN); asc_enable_hf32();");
  cb.line("__cbuf__ " + inTy + "* l1_base=(__cbuf__ " + inTy + "*)0; __ca__ " + inTy + "* l0a_base=(__ca__ " + inTy + "*)0; __cb__ " + inTy + "* l0b_base=(__cb__ " + inTy + "*)0; __cc__ float* l0c_base=(__cc__ float*)0;");
  cb.line("for (int32_t s=0;s<L1_STAGES;++s) { asc_sync_notify(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(s)); phylon_aic_signal_both(PIPE_MTE1,static_cast<uint64_t>(s)); }");
  cb.line("for (int32_t cs=0;cs<L0C_STAGES;++cs) asc_sync_notify(PIPE_FIX,PIPE_M,static_cast<event_t>(cs)); int32_t l1_step=0, tile_step=0;");
  cb.open("for (int32_t tid=t_beg; tid<t_end; ++tid, ++tile_step)");
  cb.line("int32_t tm=tid%tm_cnt, r1=tid/tm_cnt, sp=r1%sp_tiles, r2=r1/sp_tiles, g=r2%GROUPS, n=r2/GROUPS;");
  if (!useMultiRow) {
    cb.line("int32_t tw=sp%tw_cnt, oh=(sp/tw_cnt)%OH, od=(sp/tw_cnt)/OH, w0=tw*BN, act_n=(OW-w0<BN)?(OW-w0):BN;");
    cb.line("int64_t y_sp_off=(static_cast<int64_t>(od)*OH+oh)*OW+w0;");
  } else if (subpixMulti) {
    cb.line("int32_t tp=sp%tp_cnt, od=sp/tp_cnt, oh_t0=tp*SUBPIX_RPT, act_rows=(OH-oh_t0<SUBPIX_RPT)?(OH-oh_t0):SUBPIX_RPT, act_n=act_rows*OW_TILE;");
    cb.line("int64_t y_sp_off=0; (void)y_sp_off;");
  } else {
    cb.line("int32_t tp=sp%tp_cnt, od=sp/tp_cnt, p0=tp*BN, act_n=(HW_OUT-p0<BN)?(HW_OUT-p0):BN;");
    cb.line("int64_t y_sp_off=static_cast<int64_t>(od)*HW_OUT+p0;");
  }
  cb.line("int32_t m0=tm*BM, act_m=(Co_g-m0<BM)?(Co_g-m0):BM; uint16_t m_cube=static_cast<uint16_t>((act_m+15)&~15), n_cube=static_cast<uint16_t>((act_n+15)&~15);" + std::string(!pureFix ? " if (m_cube<32u) m_cube=32u;" : ""));
  cb.line("uint8_t m_sa=static_cast<uint8_t>(m_cube>>4), n_sb=static_cast<uint8_t>(n_cube>>4), c_slot=static_cast<uint8_t>(" + std::string(l0cSt == 2 ? "(tile_step&1)" : "0") + ");");
  cb.line("__cc__ float* l0c=l0c_base+static_cast<int32_t>(c_slot)*L0C_STAGE_ELEMS; __gm__ " + inTy + "* w_gm=buf_1+static_cast<int64_t>(g*Co_g+m0)*K_TOT;");
  cb.open("for (int32_t kt=0; kt<num_k; ++kt, ++l1_step)");
  cb.line("uint8_t s=static_cast<uint8_t>(l1_step%L1_STAGES); __cbuf__ " + inTy + "* l1_a=l1_base+static_cast<int32_t>(s)*L1_STAGE_ELEMS; __cbuf__ " + inTy + "* l1_b=l1_a+L1_A_ELEMS;");
  cb.line("int64_t k0=static_cast<int64_t>(kt)*BK; uint32_t act_k=static_cast<uint32_t>((K_TOT-k0<BK)?(K_TOT-k0):BK); uint16_t k_cube=static_cast<uint16_t>(((act_k+K_C0-1u)/K_C0)*K_C0);");
  cb.line("asc_sync_wait(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(s)); phylon_gm2l1_nd2nz(l1_a,w_gm+k0,static_cast<uint16_t>(act_m),act_k,static_cast<uint64_t>(K_TOT),asc_load_l2_cache_mode::NORMAL_PERSISTENT,m_cube);");
  emitPipeSync(cb, "PIPE_MTE2", "PIPE_MTE1", "s");
  cb.line("phylon_aic_wait_both(PIPE_MTE1,8ull+s); if (kt==0) asc_sync_wait(PIPE_FIX,PIPE_M,static_cast<event_t>(c_slot));");
  if (kSub == bk) {
    cb.line("uint8_t l0s=static_cast<uint8_t>(l1_step&1), k_st=static_cast<uint8_t>(k_cube/K_C0); __ca__ " + inTy + "* l0a=l0a_base+static_cast<int32_t>(l0s)*L0_HALF_ELEMS; __cb__ " + inTy + "* l0b=l0b_base+static_cast<int32_t>(l0s)*L0_HALF_ELEMS;");
    cb.line("asc_lock(PIPE_MTE1,l0s,ASC_LOCK_BLOCK); asc_copy_l12l0a(l0a,l1_a,0,0,m_sa,k_st,m_sa,m_sa); asc_copy_l12l0b(l0b,l1_b,0,0,n_sb,k_st," + I(bn / 16) + ",n_sb); asc_unlock(PIPE_MTE1,l0s,ASC_LOCK_BLOCK);");
    cb.line("asc_sync_notify(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(s)); phylon_aic_signal_both(PIPE_MTE1,static_cast<uint64_t>(s));");
    cb.line("asc_lock(PIPE_M,l0s,ASC_LOCK_BLOCK); asc_mmad(l0c,l0a,l0b,m_cube,k_cube,n_cube,(kt+1==num_k)?asc_unit_flag_mode::ENABLE_UPDATE:asc_unit_flag_mode::ENABLE_KEEP,true,false,kt==0); asc_unlock(PIPE_M,l0s,ASC_LOCK_BLOCK);");
  } else {
    cb.line("int32_t n_sub=(static_cast<int32_t>(k_cube)+K_SUB-1)/K_SUB;");
    cb.open("for (int32_t sk=0; sk<n_sub; ++sk)");
    cb.line("uint8_t l0s=static_cast<uint8_t>((l1_step*2+sk)&1); uint16_t ck=static_cast<uint16_t>((k_cube-sk*K_SUB<K_SUB)?(k_cube-sk*K_SUB):K_SUB); uint8_t cks=static_cast<uint8_t>(ck/K_C0);");
    cb.line("__ca__ " + inTy + "* l0a=l0a_base+static_cast<int32_t>(l0s)*L0_HALF_ELEMS; __cb__ " + inTy + "* l0b=l0b_base+static_cast<int32_t>(l0s)*L0_HALF_ELEMS;");
    cb.line("asc_lock(PIPE_MTE1,l0s,ASC_LOCK_BLOCK); asc_copy_l12l0a(l0a,l1_a,0,static_cast<uint16_t>(sk*(K_SUB/K_C0)),m_sa,cks,m_sa,m_sa); asc_copy_l12l0b(l0b,l1_b,0,static_cast<uint16_t>(sk*(K_SUB/K_C0)),n_sb,cks," + I(bn / 16) + ",n_sb); asc_unlock(PIPE_MTE1,l0s,ASC_LOCK_BLOCK);");
    cb.line("if (sk+1==n_sub) { asc_sync_notify(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(s)); phylon_aic_signal_both(PIPE_MTE1,static_cast<uint64_t>(s)); }");
    cb.line("asc_lock(PIPE_M,l0s,ASC_LOCK_BLOCK); asc_mmad(l0c,l0a,l0b,m_cube,ck,n_cube,(kt+1==num_k&&sk+1==n_sub)?asc_unit_flag_mode::ENABLE_UPDATE:asc_unit_flag_mode::ENABLE_KEEP,true,false,kt==0&&sk==0); asc_unlock(PIPE_M,l0s,ASC_LOCK_BLOCK);");
    cb.close();
  }
  cb.close();
  if (pureFix) {
    cb.line("int64_t y_base=(static_cast<int64_t>(n)*Co_tot+g*Co_g+m0)*DHW_OUT+y_sp_off;");
    cb.line("asc_set_l0c_copy_nz_para(1,0,0); asc_copy_l0c2gm(buf_3+y_base,l0c,static_cast<uint16_t>(act_n),static_cast<uint16_t>(act_m),static_cast<uint32_t>(DHW_OUT),m_cube,asc_store_l2_cache_mode::NOTALLOC_CLEAN,asc_unit_flag_mode::ENABLE_UPDATE," + qm + "," + rm + ",false,true,false,false); asc_sync_notify(PIPE_FIX,PIPE_M,static_cast<event_t>(c_slot));");
  } else {
    std::string esExpr = (epStages == 2) ? "(tile_step&1)" : "0";
    cb.line("uint8_t es=static_cast<uint8_t>(" + esExpr + "); uint32_t epInAddr=" + I(offEpIn) + "u+static_cast<uint32_t>(es)*" + I(epStageStride) + "u;");
    cb.line("phylon_aic_wait_both(PIPE_FIX,6ull+es); phylon_l0c2ub_f32((__ubuf__ float*)static_cast<uintptr_t>(epInAddr),l0c,m_cube,n_cube,BN,m_cube,asc_dual_dst_mode::DUAL_DST_SPLIT_M,asc_unit_flag_mode::ENABLE_UPDATE,true); phylon_aic_signal_both(PIPE_FIX,14ull+es); asc_sync_notify(PIPE_FIX,PIPE_M,static_cast<event_t>(c_slot));");
  }
  cb.close();
  cb.line("for (int32_t s=0;s<L1_STAGES;++s) asc_sync_wait(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(s));");
  if (!pureFix) cb.line("for (int32_t es=0;es<" + I(epStages) + ";++es) phylon_aic_wait_both(PIPE_FIX,6ull+es);");
  cb.line("for (int32_t cs=0;cs<L0C_STAGES;++cs) asc_sync_wait(PIPE_FIX,PIPE_M,static_cast<event_t>(cs));");
  if (isF32) cb.line("asc_disable_hf32();");
  cb.close();

  // ---- AIV Side ----
  cb.open("if ASC_IS_AIV");
  cb.line("int32_t sid=static_cast<int32_t>(asc_get_sub_block_id()), l1_step=0, tile_step=0; __cbuf__ " + inTy + "* l1_base=(__cbuf__ " + inTy + "*)0;");
  cb.line("constexpr uint32_t kNzB=" + I(nzBytes) + "u, kRawBase=" + I(offRawBase) + "u, kRawSlotB=" + I(rawSlotBytes) + "u; constexpr int32_t kZeroSlot=" + I(zeroSlot) + ";");
  std::string idxTy = isF32 ? "int32_t" : "int16_t";
  std::string uidxTy = isF32 ? "uint32_t" : "uint16_t";
  std::string rawEltTy = isF32 ? "float" : "uint16_t";
  cb.line("__ubuf__ " + idxTy + "* ub_pstep=(__ubuf__ " + idxTy + "*)" + I(offPStep) + "; __ubuf__ " + uidxTy + "* ub_mod=(__ubuf__ " + uidxTy + "*)" + I(offMod) + ";");
  cb.line("for (int32_t p=0;p<8;++p) for (int32_t dk=0;dk<" + I(kC0) + ";++dk) { ub_pstep[p*" + I(kC0) + "+dk]=static_cast<" + idxTy + ">(" + std::string(useMultiRow ? "p" : "p*SW") + "); ub_mod[p*" + I(kC0) + "+dk]=static_cast<" + uidxTy + ">(dk); }");
  if (useMultiRow) {
    cb.line("__ubuf__ " + idxTy + "* ub_pix_oh=(__ubuf__ " + idxTy + "*)" + I(offPixOh) + "; __ubuf__ " + idxTy + "* ub_pix_ow=(__ubuf__ " + idxTy + "*)" + I(offPixOw) + "; __ubuf__ " + idxTy + "* ub_pix_base=(__ubuf__ " + idxTy + "*)" + I(offPixBase) + ";");
  }
  if (usePeriodicK) {
    cb.line("__ubuf__ " + idxTy + "* ub_k_ckd=(__ubuf__ " + idxTy + "*)" + I(offK0) + "; __ubuf__ " + idxTy + "* ub_k_kh=(__ubuf__ " + idxTy + "*)" + I(offK0 + kTabBytes) + "; __ubuf__ " + idxTy + "* ub_k_kw=(__ubuf__ " + idxTy + "*)" + I(offK0 + 2 * kTabBytes) + ";");
    cb.line("__ubuf__ " + idxTy + "* ub_k_kd=(__ubuf__ " + idxTy + "*)" + I(is3d ? (offK0 + 3 * kTabBytes) : offK0) + ";");
    cb.open("for (int32_t t=0; t<K_VOL+BK; ++t)");
    cb.line("int32_t ckd=t/KHW, rk=t-ckd*KHW, kh=rk/KW, kw=rk-kh*KW; ub_k_ckd[t]=static_cast<" + idxTy + ">(ckd); ub_k_kh[t]=static_cast<" + idxTy + ">(kh*DH); ub_k_kw[t]=static_cast<" + idxTy + ">(kw*DW);");
    if (is3d) cb.line("ub_k_kd[t]=static_cast<" + idxTy + ">((ckd%KD)*DD);");
    cb.close();
    if (hasKTail) {
      cb.line("__ubuf__ " + idxTy + "* ub_kt_ckd=(__ubuf__ " + idxTy + "*)" + I(offKTail) + "; __ubuf__ " + idxTy + "* ub_kt_kh=(__ubuf__ " + idxTy + "*)" + I(offKTail + kTailBytes) + "; __ubuf__ " + idxTy + "* ub_kt_kw=(__ubuf__ " + idxTy + "*)" + I(offKTail + 2 * kTailBytes) + ";");
      cb.line("__ubuf__ " + idxTy + "* ub_kt_kd=(__ubuf__ " + idxTy + "*)" + I(is3d ? (offKTail + 3 * kTailBytes) : offKTail) + ";");
      cb.line("int32_t last_k0=(num_k-1)*BK, last_actk=K_TOT-last_k0;");
      cb.open("for (int32_t kj=0; kj<BK; ++kj)");
      cb.open("if (kj<last_actk)");
      cb.line("int32_t kk=last_k0+kj, ckd=kk/KHW, rk=kk-ckd*KHW, kh=rk/KW, kw=rk-kh*KW; ub_kt_ckd[kj]=static_cast<" + idxTy + ">(ckd); ub_kt_kh[kj]=static_cast<" + idxTy + ">(kh*DH); ub_kt_kw[kj]=static_cast<" + idxTy + ">(kw*DW);");
      if (is3d) cb.line("ub_kt_kd[kj]=static_cast<" + idxTy + ">((ckd%KD)*DD);");
      cb.close(); cb.open("else");
      cb.line("ub_kt_ckd[kj]=0; ub_kt_kh[kj]=static_cast<" + idxTy + ">(" + std::string(isF32 ? "-1000000" : "-10000") + "); ub_kt_kw[kj]=0;");
      if (is3d) cb.line("ub_kt_kd[kj]=0;");
      cb.close(); cb.close();
    }
  } else if (!streamKTabs) {
    cb.line("__ubuf__ " + idxTy + "* ub_k_ckd=(__ubuf__ " + idxTy + "*)" + I(offK0) + "; __ubuf__ " + idxTy + "* ub_k_kh=(__ubuf__ " + idxTy + "*)" + I(offK0 + kTabBytes) + "; __ubuf__ " + idxTy + "* ub_k_kw=(__ubuf__ " + idxTy + "*)" + I(offK0 + 2 * kTabBytes) + ";");
    cb.line("__ubuf__ " + idxTy + "* ub_k_kd=(__ubuf__ " + idxTy + "*)" + I(is3d ? (offK0 + 3 * kTabBytes) : offK0) + ";");
    cb.line("int32_t K_pad=num_k*BK;");
    cb.open("for (int32_t k=0; k<K_pad; ++k)");
    cb.open("if (k<K_TOT)");
    cb.line("int32_t ckd=k/KHW, rk=k-ckd*KHW, kh=rk/KW, kw=rk-kh*KW; ub_k_ckd[k]=static_cast<" + idxTy + ">(ckd); ub_k_kh[k]=static_cast<" + idxTy + ">(kh*DH); ub_k_kw[k]=static_cast<" + idxTy + ">(kw*DW);");
    if (is3d) cb.line("ub_k_kd[k]=static_cast<" + idxTy + ">((ckd%KD)*DD);");
    cb.close(); cb.open("else");
    cb.line("ub_k_ckd[k]=0; ub_k_kh[k]=static_cast<" + idxTy + ">(" + std::string(isF32 ? "-1000000" : "-10000") + "); ub_k_kw[k]=0;");
    if (is3d) cb.line("ub_k_kd[k]=0;");
    cb.close(); cb.close();
  } else {
    cb.line("asc_sync_notify(PIPE_V,PIPE_S,static_cast<event_t>(5)); asc_sync_notify(PIPE_V,PIPE_S,static_cast<event_t>(6));");
  }
  cb.line("((__ubuf__ " + rawEltTy + "*)kRawBase)[kZeroSlot]=0; ((__ubuf__ " + rawEltTy + "*)(kRawBase+kRawSlotB))[kZeroSlot]=0;");
  cb.line("asc_dcci_entire_ub();");
  emitPipeSync(cb, "PIPE_S", "PIPE_V", "3");
  if (useHPad) {
    cb.line("asc_vf_call<" + fnName + "_zero_raw_vf>((__ubuf__ " + rawEltTy + "*)kRawBase," + I((2 * rawSlotBytes) / 256) + ");");
  }
  if (!pureFix) {
    cb.line("__ubuf__ float* ub_bf=(__ubuf__ float*)" + I(offBiasF32) + "; (void)ub_bf;");
    if (isSubpix) cb.line("__ubuf__ float* ub_pair=(__ubuf__ float*)" + I(offPair) + "; (void)ub_pair;");
    if (hasBias && !streamBias) {
      std::string biasCntExpr = isSubpix ? "Co_real_tot" : "Co_tot";
      if (isF32) {
        cb.line("asc_copy_gm2ub_align((__ubuf__ uint8_t*)ub_bf,(__gm__ uint8_t*)buf_2,static_cast<uint32_t>(" + biasCntExpr + "*4));");
        emitPipeSync(cb, "PIPE_MTE2", "PIPE_S", "2");
      } else {
        cb.line("__ubuf__ " + inTy + "* ub_br=(__ubuf__ " + inTy + "*)" + I(offBiasF32 + 4096) + "; asc_copy_gm2ub_align((__ubuf__ uint8_t*)ub_br,(__gm__ uint8_t*)buf_2,static_cast<uint32_t>(" + biasCntExpr + "*2));");
        emitPipeSync(cb, "PIPE_MTE2", "PIPE_V", "2");
        cb.line("asc_vf_call<" + fnName + "_bias_vf>(ub_bf,ub_br,((" + biasCntExpr + "+63)/64)*64);");
        emitPipeSync(cb, "PIPE_V", "PIPE_S", "2");
      }
    }
    if (!aliasEpRaw) {
      cb.line("for (int32_t es=0;es<" + I(epStages) + ";++es) phylon_intra_arrive(PIPE_V,6ull+es);");
      if (streamBias && hasBias) cb.line("asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(7));");
      cb.line("bool has_prev_ep=false; uint8_t prev_es=0; int32_t prev_n=0, prev_g=0, prev_r0=0, prev_rr=0, prev_act_n=0; int64_t prev_y_off=0;");
      if (isSubpix) cb.line("int32_t prev_od=0, prev_oh0=0, prev_w0=0;");
    }
  }
  cb.line("asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(0)); asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(1)); asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(0)); asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(1));");

  auto emitDrainEp = [&](bool deferred) {
    std::string vEs = deferred ? "prev_es" : "0u";
    std::string vN = deferred ? "prev_n" : "n";
    std::string vG = deferred ? "prev_g" : "g";
    std::string vR0 = deferred ? "prev_r0" : "r0";
    std::string vRR = deferred ? "prev_rr" : "rr";
    std::string vY = deferred ? "prev_y_off" : "y_sp_off";
    std::string vActN = deferred ? "prev_act_n" : "act_n_tot";
    std::string vOd = deferred ? "prev_od" : "cur_od";
    std::string vOh = deferred ? "prev_oh0" : "cur_oh0";
    std::string vW0 = deferred ? "prev_w0" : "cur_w0";
    cb.line("phylon_intra_wait(PIPE_V,14ull+" + vEs + ");");
    cb.line("__ubuf__ float* ub_ep_in=(__ubuf__ float*)(static_cast<uintptr_t>(" + I(offEpIn) + "u+static_cast<uint32_t>(" + vEs + ")*" + I(epStageStride) + "u));");
    cb.line("__ubuf__ " + inTy + "* ub_ep_out=" + (isF32 ? "ub_ep_in;" : ("(__ubuf__ " + inTy + "*)(static_cast<uintptr_t>(" + I(offEpOut) + "u+static_cast<uint32_t>(" + vEs + ")*" + I(epStageStride) + "u));")));
    cb.open("if (" + vRR + ">0)");
    if (isSubpix) {
      std::string bfArg = hasBias ? ("ub_bf+" + vG + "*Co_real_g") : "ub_bf";
      cb.line("asc_vf_call<" + fnName + "_subpix_ep_vf>(ub_ep_out,ub_ep_in,ub_pair," + bfArg + "," + vR0 + "," + vRR + ",BN," + epP0Expr + "," + epP1Expr + ");");
      cb.line("asc_sync_notify(PIPE_V,PIPE_MTE3,static_cast<event_t>(2+" + vEs + ")); asc_sync_wait(PIPE_V,PIPE_MTE3,static_cast<event_t>(2+" + vEs + "));");
      cb.open("for (int32_t p=0; p<(" + vRR + ">>1); ++p)");
      cb.line("int32_t c_pack=" + vR0 + "+(p<<1), p_idx=c_pack&(N_PH-1), co_l=c_pack>>N_PH_SHIFT;");
      cb.line("int32_t ph_p=(p_idx>>1)&(SUBPIX_H-1), pd_p=(p_idx>>1)>>SUBPIX_H_SHIFT, yd=" + vOd + "*SUBPIX_D+pd_p;");
      cb.open("if (yd < SUBPIX_YD)");
      if (!useMultiRow) {
        cb.line("int32_t yh=" + vOh + "*SUBPIX_H+ph_p, yw0=" + vW0 + "*2, act_yw=(SUBPIX_YW-yw0<2*" + vActN + ")?(SUBPIX_YW-yw0):(2*" + vActN + ");");
        cb.line("if (yh<SUBPIX_YH && act_yw>0) asc_copy_ub2gm_align((__gm__ uint8_t*)(buf_3+(((static_cast<int64_t>(" + vN + ")*Co_real_tot+" + vG + "*Co_real_g+co_l)*SUBPIX_YD+yd)*SUBPIX_YH+yh)*SUBPIX_YW+yw0),(__ubuf__ uint8_t*)(ub_ep_out+p*2*BN),1,static_cast<uint32_t>(act_yw*" + I(inB) + "),asc_store_l2_cache_mode::NOTALLOC_CLEAN,0,0);");
      } else {
        cb.line("int32_t yh0=" + vOh + "*SUBPIX_H+ph_p, n_rows=" + vActN + "/OW_TILE;");
        cb.line("int32_t max_r=(yh0<SUBPIX_YH)?(((SUBPIX_YH-1-yh0)/SUBPIX_H)+1):0; if (max_r<n_rows) n_rows=max_r;");
        cb.line("int32_t act_yw=(SUBPIX_YW<2*OW)?SUBPIX_YW:(2*OW);");
        cb.line("if (n_rows>0 && act_yw>0) asc_copy_ub2gm_align((__gm__ uint8_t*)(buf_3+(((static_cast<int64_t>(" + vN + ")*Co_real_tot+" + vG + "*Co_real_g+co_l)*SUBPIX_YD+yd)*SUBPIX_YH+yh0)*SUBPIX_YW),(__ubuf__ uint8_t*)(ub_ep_out+p*2*BN),static_cast<uint32_t>(n_rows),static_cast<uint32_t>(act_yw*" + I(inB) + "),asc_store_l2_cache_mode::NOTALLOC_CLEAN,static_cast<uint64_t>(SUBPIX_H*SUBPIX_YW)*" + I(inB) + ",static_cast<uint32_t>(2*OW_TILE*" + I(inB) + "));");
      }
      cb.close();
      cb.close();
    } else {
      if (streamBias && hasBias) {
        if (deferred) cb.line("asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(7));");
        if (isF32) {
          cb.line("asc_copy_gm2ub_align((__ubuf__ uint8_t*)ub_bf,(__gm__ uint8_t*)(buf_2+" + vG + "*Co_g+" + vR0 + "),1,static_cast<uint32_t>(" + vRR + "*4),0,0,false,asc_load_l2_cache_mode::NORMAL_PERSISTENT,0,0);");
          cb.line("asc_sync_notify(PIPE_MTE2,PIPE_S,static_cast<event_t>(7)); asc_sync_wait(PIPE_MTE2,PIPE_S,static_cast<event_t>(7)); asc_dcci_entire_ub();");
        } else {
          cb.line("__ubuf__ " + inTy + "* ub_br=(__ubuf__ " + inTy + "*)" + I(offBiasF32 + 512) + "; asc_copy_gm2ub_align((__ubuf__ uint8_t*)ub_br,(__gm__ uint8_t*)(buf_2+" + vG + "*Co_g+" + vR0 + "),1,static_cast<uint32_t>(" + vRR + "*2),0,0,false,asc_load_l2_cache_mode::NORMAL_PERSISTENT,0,0);");
          cb.line("asc_sync_notify(PIPE_MTE2,PIPE_V,static_cast<event_t>(7)); asc_sync_wait(PIPE_MTE2,PIPE_V,static_cast<event_t>(7)); asc_vf_call<" + fnName + "_bias_vf>(ub_bf,ub_br,((" + vRR + "+63)/64)*64); asc_sync_notify(PIPE_V,PIPE_S,static_cast<event_t>(7)); asc_sync_wait(PIPE_V,PIPE_S,static_cast<event_t>(7)); asc_dcci_entire_ub();");
        }
        cb.line("asc_vf_call<" + fnName + "_ep_vf>(ub_ep_out,ub_ep_in,ub_bf," + vRR + ",BN," + epP0Expr + "," + epP1Expr + ");");
        if (deferred) cb.line("asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(7));");
      } else {
        std::string bfArg = hasBias ? ("ub_bf+" + vG + "*Co_g+" + vR0) : "ub_bf";
        cb.line("asc_vf_call<" + fnName + "_ep_vf>(ub_ep_out,ub_ep_in," + bfArg + "," + vRR + ",BN," + epP0Expr + "," + epP1Expr + ");");
      }
      cb.line("asc_sync_notify(PIPE_V,PIPE_MTE3,static_cast<event_t>(2+" + vEs + ")); asc_sync_wait(PIPE_V,PIPE_MTE3,static_cast<event_t>(2+" + vEs + "));");
      cb.line("asc_copy_ub2gm_align((__gm__ uint8_t*)(buf_3+(static_cast<int64_t>(" + vN + ")*Co_tot+" + vG + "*Co_g+" + vR0 + ")*DHW_OUT+" + vY + "),(__ubuf__ uint8_t*)ub_ep_out,static_cast<uint32_t>(" + vRR + "),static_cast<uint32_t>(" + vActN + "*" + I(inB) + "),asc_store_l2_cache_mode::NOTALLOC_CLEAN,static_cast<uint64_t>(DHW_OUT)*" + I(inB) + ",static_cast<uint32_t>(BN*" + I(inB) + "));");
    }
    if (!deferred) {
      cb.line("asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(2)); asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(2));");
    }
    cb.close();
    if (deferred) {
      cb.line("phylon_intra_arrive(PIPE_MTE3,6ull+" + vEs + ");");
    }
  };

  cb.open("for (int32_t tid=t_beg; tid<t_end; ++tid, ++tile_step)");
  cb.line("int32_t tm=tid%tm_cnt, r1=tid/tm_cnt, sp=r1%sp_tiles, r2=r1/sp_tiles, g=r2%GROUPS, n=r2/GROUPS; (void)tm;");
  if (!useMultiRow) {
    cb.line("int32_t tw=sp%tw_cnt, oh=(sp/tw_cnt)%OH, od=(sp/tw_cnt)/OH, w0=tw*BN, ow0=w0+sid*HALF_N, act_w=(ow0<OW)?((OW-ow0<HALF_N)?(OW-ow0):HALF_N):0;");
    cb.line("int32_t ih_rlo=oh*SH-PH, ih_rhi=ih_rlo+(KH-1)*DH+1, ih_clo=(ih_rlo<0)?0:ih_rlo, ih_chi=(ih_rhi>H_IN)?H_IN:ih_rhi, span_h=(act_w>0&&ih_chi>ih_clo)?(ih_chi-ih_clo):0;");
    cb.line("int32_t iw_rlo=ow0*SW-PW, iw_rhi=(ow0+(act_w>0?act_w-1:0))*SW-PW+(KW-1)*DW+1, iw_clo=(iw_rlo<0)?0:iw_rlo, iw_chi=(iw_rhi>W_IN)?W_IN:iw_rhi, span_w=(act_w>0&&iw_chi>iw_clo)?(iw_chi-iw_clo):0;");
    cb.line("int32_t row_str=(span_w+K_C0-1)&~(K_C0-1); if (row_str<K_C0) row_str=K_C0; int32_t pln_str=span_h*row_str;");
    cb.line("int64_t y_sp_off=(static_cast<int64_t>(od)*OH+oh)*OW+w0; int32_t act_n_tot=(OW-w0<BN)?(OW-w0):BN; (void)y_sp_off; (void)act_n_tot;");
    if (isSubpix) cb.line("int32_t cur_od=od, cur_oh0=oh, cur_w0=w0; (void)cur_od; (void)cur_oh0; (void)cur_w0;");
  } else if (subpixMulti) {
    cb.line("int32_t tp=sp%tp_cnt, od=sp/tp_cnt, oh_t0=tp*SUBPIX_RPT, act_rows=(OH-oh_t0<SUBPIX_RPT)?(OH-oh_t0):SUBPIX_RPT, act_n_tot=act_rows*OW_TILE;");
    cb.line("int32_t p_loc=sid*HALF_N, act_p=(p_loc<act_n_tot)?((act_n_tot-p_loc<HALF_N)?(act_n_tot-p_loc):HALF_N):0;");
    cb.line("int32_t p_l0=(p_loc<act_n_tot)?p_loc:(act_n_tot-1), p_l1=(p_loc+act_p-1<act_n_tot&&act_p>0)?(p_loc+act_p-1):p_l0;");
    cb.line("int32_t oh0=oh_t0+p_l0/OW_TILE, ow0=p_l0%OW_TILE, oh1=oh_t0+p_l1/OW_TILE;");
    cb.line("int32_t ih_rlo=oh0*SH-PH, ih_rhi=oh1*SH-PH+(KH-1)*DH+1, ih_clo=(ih_rlo<0)?0:ih_rlo, ih_chi=(ih_rhi>H_IN)?H_IN:ih_rhi, span_h=(act_p>0&&ih_chi>ih_clo)?(ih_chi-ih_clo):0;");
    cb.line("int32_t span_w=W_IN, row_str=" + std::string(useHPad ? "HPAD_ROW_STR" : "((W_IN+K_C0-1)&~(K_C0-1))") + "; if (row_str<K_C0) row_str=K_C0; int32_t pln_str=span_h*row_str;");
    cb.line("int64_t y_sp_off=0; (void)y_sp_off; int32_t cur_od=od, cur_oh0=oh_t0, cur_w0=0; (void)cur_od; (void)cur_oh0; (void)cur_w0;");
    cb.line("asc_vf_call<" + fnName + "_prep_pix_vf>(ub_pix_oh,ub_pix_ow,ub_pix_base,ub_pstep,oh0,ow0,OW_TILE,oh_t0+act_rows,SH,SW,PH,PW,ih_clo,row_str,HALF_N/8);");
  } else {
    cb.line("int32_t tp=sp%tp_cnt, od=sp/tp_cnt, p0_tile=tp*BN, p0=p0_tile+sid*HALF_N, act_p=(p0<HW_OUT)?((HW_OUT-p0<HALF_N)?(HW_OUT-p0):HALF_N):0;");
    cb.line("int32_t p0c=(p0<HW_OUT)?p0:(HW_OUT-1), p1c=(p0+act_p-1<HW_OUT&&act_p>0)?(p0+act_p-1):p0c, oh0=p0c/OW, ow0=p0c-oh0*OW, oh1=p1c/OW;");
    cb.line("int32_t ih_rlo=oh0*SH-PH, ih_rhi=oh1*SH-PH+(KH-1)*DH+1, ih_clo=(ih_rlo<0)?0:ih_rlo, ih_chi=(ih_rhi>H_IN)?H_IN:ih_rhi, span_h=(act_p>0&&ih_chi>ih_clo)?(ih_chi-ih_clo):0;");
    cb.line("int32_t span_w=W_IN, row_str=" + std::string(useHPad ? "HPAD_ROW_STR" : "((W_IN+K_C0-1)&~(K_C0-1))") + "; if (row_str<K_C0) row_str=K_C0; int32_t pln_str=span_h*row_str;");
    cb.line("int64_t y_sp_off=static_cast<int64_t>(od)*HW_OUT+p0_tile; int32_t act_n_tot=(HW_OUT-p0_tile<BN)?(HW_OUT-p0_tile):BN; (void)y_sp_off; (void)act_n_tot;");
    cb.line("asc_vf_call<" + fnName + "_prep_pix_vf>(ub_pix_oh,ub_pix_ow,ub_pix_base,ub_pstep,oh0,ow0,OW,OH,SH,SW,PH,PW,ih_clo,row_str,HALF_N/8);");
  }
  cb.line("int32_t id_base=od*SD-PD; __gm__ " + inTy + "* x_img=buf_0+static_cast<int64_t>(n*GROUPS+g)*CI_G*D_IN*H_IN*W_IN;");
  std::string dOkExpr = is3d ? "&&(id_base>=0)&&(id_base+(KD-1)*DD<D_IN)" : "";
  if (!useMultiRow) {
    cb.line("bool sp_interior=(act_w==HALF_N)&&(ih_rlo>=0)&&(ih_rhi<=H_IN)&&(iw_rlo>=0)&&(iw_rlo+(HALF_N-1)*SW+(KW-1)*DW<W_IN)" + dOkExpr + ";");
  } else if (useHPad) {
    std::string actPCheck = subpixMulti ? "(act_p>0)" : "(act_p==HALF_N)";
    cb.line("bool sp_interior=(ih_rlo>=0)&&(ih_rhi<=H_IN)&&" + actPCheck + dOkExpr + ";");
  } else {
    std::string actPCheck = subpixMulti ? "(act_p>0)" : "(act_p==HALF_N)";
    cb.line("bool sp_interior=(PW==0)&&((OW-1)*SW+(KW-1)*DW<W_IN)&&(ih_rlo>=0)&&(ih_rhi<=H_IN)&&" + actPCheck + dOkExpr + ";");
  }
  if (usePeriodicK) cb.line("int32_t kv0=0;");

  cb.open("for (int32_t kt=0; kt<num_k; ++kt, ++l1_step)");
  cb.line("uint8_t s=static_cast<uint8_t>(l1_step%L1_STAGES), slot=static_cast<uint8_t>(l1_step&1); int32_t k0_v=kt*BK; int32_t act_k=(K_TOT-k0_v<BK)?(K_TOT-k0_v):BK;");
  cb.line("int32_t ckd_lo=k0_v/KHW, ckd_hi=(k0_v+act_k-1)/KHW, n_planes=ckd_hi-ckd_lo+1;");
  cb.line("__ubuf__ " + rawEltTy + "* ub_raw=(__ubuf__ " + rawEltTy + "*)(static_cast<uintptr_t>(kRawBase+static_cast<uint32_t>(slot)*kRawSlotB)); __ubuf__ " + rawEltTy + "* ub_nz=(__ubuf__ " + rawEltTy + "*)(static_cast<uintptr_t>(static_cast<uint32_t>(slot)*kNzB));");
  cb.line("asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(slot));");
  cb.open("if (span_h>0 && span_w>0)");
  cb.open("for (int32_t p=0; p<n_planes; ++p)");
  cb.line("int32_t ckd=ckd_lo+p, ci=ckd/KD, kd=ckd-ci*KD, id_i=id_base+kd*DD;");
  std::string iwStartExpr = useMultiRow ? "0" : "iw_clo";
  std::string ubDstOff = useHPad ? "+HPAD_L" : "";
  std::string xL2Mode = (CoG <= bm) ? "asc_load_l2_cache_mode::NOTALLOC_KEEP" : "asc_load_l2_cache_mode::NORMAL_LAST_VICTIM";
  cb.line("if (id_i>=0 && id_i<D_IN) asc_copy_gm2ub_align((__ubuf__ uint8_t*)(ub_raw+p*pln_str" + ubDstOff + "),(__gm__ uint8_t*)(x_img+(((static_cast<int64_t>(ci)*D_IN+id_i)*H_IN+ih_clo)*W_IN+" + iwStartExpr + ")),static_cast<uint32_t>(span_h),static_cast<uint32_t>(span_w*" + I(inB) + "),0,0,false," + xL2Mode + ",static_cast<uint64_t>(W_IN)*" + I(inB) + ",static_cast<uint32_t>(row_str*" + I(inB) + "));");
  cb.close(); cb.close();
  if (!pureFix && !aliasEpRaw) {
    cb.open("if (has_prev_ep && kt==1)");
    emitDrainEp(true);
    cb.line("has_prev_ep=false;");
    cb.close();
  }
  emitPipeSync(cb, "PIPE_MTE2", "PIPE_V", "slot");
  cb.line("asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(slot));");
  if (streamKTabs) {
    cb.line("asc_sync_wait(PIPE_V,PIPE_S,static_cast<event_t>(5+slot));");
    cb.line("uintptr_t kTabBase=static_cast<uintptr_t>(" + I(offK0) + ")+static_cast<uintptr_t>(slot)*" + I(kTabSlotB) + "u;");
    cb.line("__ubuf__ " + idxTy + "* ub_k_ckd=(__ubuf__ " + idxTy + "*)(kTabBase); __ubuf__ " + idxTy + "* ub_k_kh=(__ubuf__ " + idxTy + "*)(kTabBase+" + I(kTabBytes) + "u); __ubuf__ " + idxTy + "* ub_k_kw=(__ubuf__ " + idxTy + "*)(kTabBase+" + I(2 * kTabBytes) + "u);");
    cb.line("__ubuf__ " + idxTy + "* ub_k_kd=(__ubuf__ " + idxTy + "*)(kTabBase+" + I(is3d ? 3 * kTabBytes : 0) + "u);");
    cb.open("for (int32_t kj=0; kj<BK; ++kj)");
    cb.open("if (kj<act_k)");
    cb.line("int32_t kk=k0_v+kj, ckd=kk/KHW, rk=kk-ckd*KHW, kh=rk/KW, kw=rk-kh*KW; ub_k_ckd[kj]=static_cast<" + idxTy + ">(ckd); ub_k_kh[kj]=static_cast<" + idxTy + ">(kh*DH); ub_k_kw[kj]=static_cast<" + idxTy + ">(kw*DW);");
    if (is3d) cb.line("ub_k_kd[kj]=static_cast<" + idxTy + ">((ckd%KD)*DD);");
    cb.close(); cb.open("else");
    cb.line("ub_k_ckd[kj]=0; ub_k_kh[kj]=static_cast<" + idxTy + ">(" + std::string(isF32 ? "-1000000" : "-10000") + "); ub_k_kw[kj]=0;");
    if (is3d) cb.line("ub_k_kd[kj]=0;");
    cb.close(); cb.close();
    cb.line("asc_dcci_entire_ub(); asc_sync_notify(PIPE_S,PIPE_V,static_cast<event_t>(5+slot)); asc_sync_wait(PIPE_S,PIPE_V,static_cast<event_t>(5+slot));");
  }
  std::string k0Pass, ckdBasePass, tkCkd = "ub_k_ckd", tkKh = "ub_k_kh", tkKw = "ub_k_kw", tkKd = "ub_k_kd";
  if (usePeriodicK) {
    if (hasKTail) {
      cb.line("bool use_ktail=(kt+1==num_k && act_k<BK);");
      cb.line("__ubuf__ " + idxTy + "* tk_ckd=use_ktail?ub_kt_ckd:ub_k_ckd; __ubuf__ " + idxTy + "* tk_kh=use_ktail?ub_kt_kh:ub_k_kh; __ubuf__ " + idxTy + "* tk_kw=use_ktail?ub_kt_kw:ub_k_kw; __ubuf__ " + idxTy + "* tk_kd=use_ktail?ub_kt_kd:ub_k_kd;");
      cb.line("int32_t k0_arg=use_ktail?0:kv0, ckd_arg=use_ktail?ckd_lo:(kv0/KHW);");
      tkCkd = "tk_ckd"; tkKh = "tk_kh"; tkKw = "tk_kw"; tkKd = "tk_kd";
      k0Pass = "k0_arg"; ckdBasePass = "ckd_arg";
    } else {
      cb.line("int32_t ckd_arg=kv0/KHW;");
      k0Pass = "kv0"; ckdBasePass = "ckd_arg";
    }
  } else {
    k0Pass = streamKTabs ? "0" : "k0_v";
    ckdBasePass = "ckd_lo";
  }
  cb.open("if (sp_interior && act_k==BK)");
  if (!useMultiRow) {
    cb.line("asc_vf_call<" + fnName + "_gather_fast_vf>(ub_nz,ub_raw,(__ubuf__ " + rawEltTy + "*)" + tkCkd + ",(__ubuf__ " + rawEltTy + "*)" + tkKh + ",(__ubuf__ " + rawEltTy + "*)" + tkKw + ",ub_pstep,ub_mod," + k0Pass + "," + ckdBasePass + ",row_str,pln_str,HALF_N/8,SW*8);");
  } else {
    cb.line("asc_vf_call<" + fnName + "_gather_fast_vf>(ub_nz,ub_raw,(__ubuf__ " + rawEltTy + "*)" + tkCkd + ",(__ubuf__ " + rawEltTy + "*)" + tkKh + ",(__ubuf__ " + rawEltTy + "*)" + tkKw + ",ub_pix_base,ub_mod," + k0Pass + "," + ckdBasePass + ",row_str,pln_str,HALF_N/8);");
  }
  cb.close(); cb.open("else");
  if (!useMultiRow) {
    cb.line("asc_vf_call<" + fnName + "_gather_vf>(ub_nz,ub_raw,(__ubuf__ " + rawEltTy + "*)" + tkCkd + ",(__ubuf__ " + rawEltTy + "*)" + tkKh + ",(__ubuf__ " + rawEltTy + "*)" + tkKw + ",(__ubuf__ " + rawEltTy + "*)" + tkKd + ",ub_pstep,ub_mod," + k0Pass + "," + ckdBasePass + ",id_base,D_IN,ih_rlo-ih_clo,span_h,iw_rlo-iw_clo,span_w,row_str,pln_str,kZeroSlot,HALF_N/8,SW*8);");
  } else {
    cb.line("asc_vf_call<" + fnName + "_gather_vf>(ub_nz,ub_raw,(__ubuf__ " + rawEltTy + "*)" + tkCkd + ",(__ubuf__ " + rawEltTy + "*)" + tkKh + ",(__ubuf__ " + rawEltTy + "*)" + tkKw + ",(__ubuf__ " + rawEltTy + "*)" + tkKd + ",ub_pix_oh,ub_pix_ow,ub_pix_base,ub_mod," + k0Pass + "," + ckdBasePass + ",id_base,D_IN,span_h,W_IN,row_str,pln_str,kZeroSlot,HALF_N/8);");
  }
  cb.close();
  if (usePeriodicK) cb.line("kv0+=BK; while (kv0>=K_VOL) kv0-=K_VOL;");
  cb.line("asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(slot)); asc_sync_notify(PIPE_V,PIPE_MTE3,static_cast<event_t>(slot)); asc_sync_wait(PIPE_V,PIPE_MTE3,static_cast<event_t>(slot));" + std::string(streamKTabs ? " asc_sync_notify(PIPE_V,PIPE_S,static_cast<event_t>(5+slot));" : ""));
  cb.line("phylon_intra_wait(PIPE_MTE3,static_cast<uint64_t>(s)); asc_copy_ub2l1(l1_base+static_cast<int32_t>(s)*L1_STAGE_ELEMS+L1_A_ELEMS+sid*HALF_N*K_C0,(__ubuf__ " + inTy + "*)ub_nz," + I(bk / kC0) + ",HALF_N,0,HALF_N); phylon_intra_arrive(PIPE_MTE3,8ull+s); asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(slot));");
  if (!pureFix && !aliasEpRaw) {
    cb.open("if (has_prev_ep && num_k==1 && kt==0)");
    emitDrainEp(true);
    cb.line("has_prev_ep=false;");
    cb.close();
  }
  cb.close(); // kt loop

  if (!pureFix) {
    cb.line("int32_t m0=tm*BM, act_m=(Co_g-m0<BM)?(Co_g-m0):BM, m_cube=(act_m+15)&~15; if (m_cube<32) m_cube=32; int32_t hm=m_cube>>1, r0=m0+sid*hm, rr=act_m-sid*hm; if (rr<0) rr=0; if (rr>hm) rr=hm;");
    if (aliasEpRaw) {
      cb.line("asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(0)); asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(1)); phylon_intra_arrive(PIPE_MTE2,6ull);");
      emitDrainEp(false);
      cb.line("((__ubuf__ " + rawEltTy + "*)kRawBase)[kZeroSlot]=0; ((__ubuf__ " + rawEltTy + "*)(kRawBase+kRawSlotB))[kZeroSlot]=0; asc_dcci_entire_ub(); asc_sync_notify(PIPE_S,PIPE_V,static_cast<event_t>(4)); asc_sync_wait(PIPE_S,PIPE_V,static_cast<event_t>(4));" + (useHPad ? (" asc_vf_call<" + fnName + "_zero_raw_vf>((__ubuf__ " + rawEltTy + "*)kRawBase," + I((2 * rawSlotBytes) / 256) + ");") : std::string("")) + " asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(0)); asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(1));");
    } else {
      cb.line("prev_es=static_cast<uint8_t>(" + std::string(epStages == 2 ? "(tile_step&1)" : "0") + "); prev_n=n; prev_g=g; prev_r0=r0; prev_rr=rr; prev_y_off=y_sp_off; prev_act_n=act_n_tot;" + std::string(isSubpix ? " prev_od=cur_od; prev_oh0=cur_oh0; prev_w0=cur_w0;" : "") + " has_prev_ep=true;");
    }
  }
  cb.close(); // tid loop
  if (!pureFix) {
    if (aliasEpRaw) {
      cb.line("phylon_intra_arrive(PIPE_MTE2,6ull);");
    } else {
      cb.open("if (has_prev_ep)");
      emitDrainEp(true);
      cb.line("has_prev_ep=false;");
      cb.close();
      if (streamBias && hasBias) cb.line("asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(7));");
    }
  }
  cb.line("for (int32_t s=0;s<L1_STAGES;++s) phylon_intra_wait(PIPE_MTE3,static_cast<uint64_t>(s));");
  cb.line("asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(0)); asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(1)); asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(0)); asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(1));");
  if (streamKTabs) {
    cb.line("asc_sync_wait(PIPE_V,PIPE_S,static_cast<event_t>(5)); asc_sync_wait(PIPE_V,PIPE_S,static_cast<event_t>(6));");
  }
  cb.close(); cb.close();

  return finishConv(cb, fnName, "mix", "SinglePassMix", "simd", dtype, bm, bn, bk, l1St * l1Stage,
                    32768, 32768, l0cSt * l0c1, ubUsed, kUbSimdCeilingBytes,
                    "asc950_conv_nd_pre_dot_" + std::string(isF32 ? "hf32" : inTy),
                    isSubpix ? (useMultiRow ? "emit_conv_nd_subpix_multirow" : "emit_conv_nd_subpix_rowspan")
                             : (useMultiRow ? "emit_conv_nd_pre_dot_multirow" : "emit_conv_nd_pre_dot_rowspan"),
                    "emitted M13 universal Conv1D/2D/3D Pre-Dot SimdVF + Cube (periodic K_VOL, fast interior gather, sub-pixel ConvTransposeND)",
                    "{\"regime\":\"universal_conv_nd_pre_dot\",\"bm\":" + I(bm) + ",\"bn\":" + I(bn) + ",\"bk\":" + I(bk) + ",\"multirow\":" + (useMultiRow ? "true" : "false") + ",\"is3d\":" + (is3d ? "true" : "false") + ",\"periodic_k\":" + (usePeriodicK ? "true" : "false") + ",\"subpix\":" + (isSubpix ? "true" : "false") + "}");
}


// ============================================================================
// Regime 6: Vectorized SimdVF 2D Depthwise Conv (__global__ __vector__, 48 AIV)
// Fast path (SW==1): asc_loadunalign + asc_fma, TW up to 512 (1-burst contiguous gm2ub_1d!),
// true MTE2(t+1) || V(t) || MTE3(t-1) double-buffering (HBM bandwidth bound!).
// ============================================================================
EmitterResult emitSimdDepthwiseConv2d(func::FuncOp fn, DictionaryAttr rplan, DictionaryAttr cplan,
                                      DictionaryAttr convPlan, const llvm::SmallVector<KParam> &params) {
  (void)cplan;
  std::string fnName = sanitizeIdent(fn.getSymName());
  std::string dtype = getStr(rplan, "dtype", "f32_f32").str();
  int64_t KH = getI64(convPlan, "kh", 3), KW = getI64(convPlan, "kw", 3);
  int64_t SH = getI64(convPlan, "sh", 1), SW = getI64(convPlan, "sw", 1);
  int64_t PH = getI64(convPlan, "ph", 0), PW = getI64(convPlan, "pw", 0);
  int64_t DH = getI64(convPlan, "dh", 1), DW = getI64(convPlan, "dw", 1);
  int64_t cMult = getI64(convPlan, "c_mult", 1);
  bool hasBias = getBool(convPlan, "has_bias");
  bool fastUnalign = (SW == 1);

  int64_t tw = fastUnalign ? 512 : 256;
  int64_t th = fastUnalign ? 16 : 8;
  auto estInBytes = [&](int64_t hT, int64_t wT) {
    int64_t sH = (hT - 1) * SH + (KH - 1) * DH + 1;
    int64_t padL = alignUpBytes(PW, 8);
    int64_t sW = alignUpBytes(padL + (wT - 1) * SW + (KW - 1) * DW + 1 + PW + 64, 64);
    return sH * sW * 4;
  };
  if (estInBytes(th, tw) > 62 * 1024) { th = 12; }
  if (estInBytes(th, tw) > 62 * 1024) { th = 8; }
  if (estInBytes(th, tw) > 62 * 1024) { tw = 256; th = 16; }
  if (estInBytes(th, tw) > 62 * 1024) { tw = 256; th = 8; }
  if (estInBytes(th, tw) > 62 * 1024) { tw = 128; th = 4; }

  int64_t outSlotB = alignUpBytes(th * tw * 4, 256); // <= 32768 B
  // UB layout: ub_in[0..1] (2*64 KiB = 128 KiB), ub_out[0..1] (2*<=32 KiB = <=64 KiB), ub_w[0..1] (2*4 KiB), ub_pstep (256 B)
  // Total UB <= 201 KiB <= 248 KiB!
  int64_t outBase = 131072;
  int64_t wBase = outBase + 2 * outSlotB;
  int64_t pStepOff = wBase + 8192;
  int64_t wAllBase = pStepOff + 256; // 20 KiB weights (5120 floats) + 4 KiB bias (1024 floats)
  int64_t totalUb = wAllBase + 24576;

  AscCodeBuilder cb;
  cb.line("// Generated by Tenon MLIR 18.1.8 Ascend 950DT (dav-3510) AscConvEmitter [M8 SimdVF Depthwise Conv2D]");
  cb.line("#include \"c_api/asc_simd.h\"\n");

  if (fastUnalign) {
    cb.open("__simd_vf__ inline void " + fnName + "_zero_vf(__ubuf__ float* ub_in, int32_t n_vec64)");
    cb.line("uint32_t c64=64u; vector_bool m64=asc_update_mask_b32(c64); vector_float vz=asc_duplicate_scalar(0.0f);");
    cb.open("for (int32_t i=0; i<n_vec64; ++i)");
    cb.line("asc_storealign(ub_in + i * 64, vz, m64);");
    cb.close(); cb.close();

    cb.open("__simd_vf__ inline void " + fnName + "_fix_pad_vf(__ubuf__ float* ub_in, int32_t span_h, int32_t row_str, int32_t dst_off, int32_t span_w, int32_t left_pad, int32_t right_pad)");
    cb.line("uint32_t rem = static_cast<uint32_t>(span_w & 7), c8 = 8u;");
    cb.line("vector_bool m_keep = asc_update_mask_b32(rem), m8 = asc_update_mask_b32(c8);");
    cb.line("vector_float vp = asc_duplicate_scalar(0.0f);");
    cb.line("int32_t tail_off = dst_off + (span_w & ~7);");
    cb.line("int32_t r_start = dst_off + ((span_w + 7) & ~7);");
    cb.open("for (int32_t ih = 0; ih < span_h; ++ih)");
    cb.line("__ubuf__ float* row = ub_in + ih * row_str;");
    cb.open("if (span_w == 0)");
    cb.line("for (int32_t j = 0; j < row_str; j += 8) asc_storealign(row + j, vp, m8);");
    cb.close();
    cb.open("else");
    cb.open("if (left_pad > 0)");
    cb.line("for (int32_t j = 0; j < dst_off; j += 8) asc_storealign(row + j, vp, m8);");
    cb.close();
    cb.open("if (right_pad > 0)");
    cb.open("if (rem != 0u)");
    cb.line("__ubuf__ float* p = row + tail_off;");
    cb.line("vector_float xv = asc_loadalign(p);");
    cb.line("xv = asc_select(xv, vp, m_keep);");
    cb.line("asc_storealign(p, xv, m8);");
    cb.close();
    cb.line("for (int32_t j = r_start; j < row_str; j += 8) asc_storealign(row + j, vp, m8);");
    cb.close();
    cb.close();
    cb.close();
    cb.line("asc_mem_bar(VST_VLD);");
    cb.close();

    cb.open("__simd_vf__ inline void " + fnName + "_dw_vf(__ubuf__ float* ub_out, __ubuf__ float* ub_in, "
            "__ubuf__ float* ub_w, float bval, int32_t act_h, int32_t n_vec, "
            "int32_t ih_d, int32_t span_h, int32_t base_x, int32_t row_str, int32_t out_str)");
    cb.line("uint32_t c64=64u; vector_bool m64=asc_update_mask_b32(c64);");
    bool unrollK = (KH * KW <= 9);
    bool use2Row = (SH == 1 && DH == 1 && KH >= 2 && KH <= 7);
    bool constKwUnroll = (KH * KW <= 25);
    bool staticAlign = (PW == 0) && constKwUnroll;
    if (unrollK) {
      for (int64_t k = 0; k < KH * KW; ++k)
        cb.line("vector_float vw_" + I(k) + " = asc_duplicate_scalar(ub_w[" + I(k) + "]);");
    } else {
      cb.line("float wreg[" + I(KH * KW) + "];");
      cb.line("#pragma unroll");
      cb.line("for (int32_t k=0; k<" + I(KH * KW) + "; ++k) wreg[k] = ub_w[k];");
    }
    cb.line("vector_float vbias = asc_duplicate_scalar(bval);");
    cb.line("int32_t main_vb = n_vec & ~3;");
    cb.line("int32_t r = 0;");

    if (use2Row) {
      cb.open("for (; r + 1 < act_h; r += 2)");
      cb.line("__ubuf__ float* ro0 = ub_out + r * out_str;");
      cb.line("__ubuf__ float* ro1 = ub_out + (r + 1) * out_str;");
      cb.open("for (int32_t vb=0; vb<main_vb; vb+=4)");
      cb.line("vector_float a0 = vbias, a1 = vbias, a2 = vbias, a3 = vbias;");
      cb.line("vector_float b0 = vbias, b1 = vbias, b2 = vbias, b3 = vbias;");
      for (int64_t d = 0; d <= KH; ++d) {
        bool hasA = (d < KH);
        bool hasB = (d > 0);
        cb.line("int32_t ih2_" + I(d) + " = r + " + I(d) + " + ih_d;");
        cb.open("if (ih2_" + I(d) + " >= 0 && ih2_" + I(d) + " < span_h)");
        cb.line("__ubuf__ float* ri = ub_in + ih2_" + I(d) + " * row_str + base_x + vb * 64;");
        auto emitKw2Row4 = [&](int64_t kwVal, bool isConstKw) {
          std::string pOff = isConstKw ? I(kwVal * DW) : ("kw * " + I(DW));
          std::string wtA, wtB;
          cb.open("");
          if (hasA) {
            if (unrollK && isConstKw) {
              wtA = "vw_" + I(d * KW + kwVal);
            } else {
              std::string idxA = isConstKw ? I(d * KW + kwVal) : (I(d * KW) + " + kw");
              cb.line("vector_float wta = asc_duplicate_scalar(" + std::string(unrollK ? "ub_w[" : "wreg[") + idxA + "]);");
              wtA = "wta";
            }
          }
          if (hasB) {
            if (unrollK && isConstKw) {
              wtB = "vw_" + I((d - 1) * KW + kwVal);
            } else {
              std::string idxB = isConstKw ? I((d - 1) * KW + kwVal) : (I((d - 1) * KW) + " + kw");
              cb.line("vector_float wtb = asc_duplicate_scalar(" + std::string(unrollK ? "ub_w[" : "wreg[") + idxB + "]);");
              wtB = "wtb";
            }
          }
          cb.line("__ubuf__ float* p = ri + " + pOff + ";");
          auto emitAligned2Row4 = [&]() {
            cb.line("vector_float xv0 = asc_loadalign(p), xv1 = asc_loadalign(p + 64);");
            if (hasA) cb.line("a0 = asc_fma(xv0, " + wtA + ", a0, m64); a1 = asc_fma(xv1, " + wtA + ", a1, m64);");
            if (hasB) cb.line("b0 = asc_fma(xv0, " + wtB + ", b0, m64); b1 = asc_fma(xv1, " + wtB + ", b1, m64);");
            cb.line("xv0 = asc_loadalign(p + 128); xv1 = asc_loadalign(p + 192);");
            if (hasA) cb.line("a2 = asc_fma(xv0, " + wtA + ", a2, m64); a3 = asc_fma(xv1, " + wtA + ", a3, m64);");
            if (hasB) cb.line("b2 = asc_fma(xv0, " + wtB + ", b2, m64); b3 = asc_fma(xv1, " + wtB + ", b3, m64);");
          };
          auto emitUnalign2Row4 = [&]() {
            cb.line("vector_load_unalign ul; asc_loadunalign_pre(ul, p); vector_float xv0, xv1;");
            cb.line("asc_loadunalign_postupdate(xv0, ul, p, 64u);");
            if (hasA) cb.line("a0 = asc_fma(xv0, " + wtA + ", a0, m64);");
            if (hasB) cb.line("b0 = asc_fma(xv0, " + wtB + ", b0, m64);");
            cb.line("asc_loadunalign_postupdate(xv1, ul, p, 64u);");
            if (hasA) cb.line("a1 = asc_fma(xv1, " + wtA + ", a1, m64);");
            if (hasB) cb.line("b1 = asc_fma(xv1, " + wtB + ", b1, m64);");
            cb.line("asc_loadunalign_postupdate(xv0, ul, p, 64u);");
            if (hasA) cb.line("a2 = asc_fma(xv0, " + wtA + ", a2, m64);");
            if (hasB) cb.line("b2 = asc_fma(xv0, " + wtB + ", b2, m64);");
            cb.line("asc_loadunalign_postupdate(xv1, ul, p, 64u);");
            if (hasA) cb.line("a3 = asc_fma(xv1, " + wtA + ", a3, m64);");
            if (hasB) cb.line("b3 = asc_fma(xv1, " + wtB + ", b3, m64);");
          };
          if (staticAlign && isConstKw) {
            if ((kwVal * DW) % 8 == 0) emitAligned2Row4();
            else emitUnalign2Row4();
          } else {
            cb.open("if ((reinterpret_cast<uintptr_t>(p) & 31u) == 0u)");
            emitAligned2Row4();
            cb.close();
            cb.open("else");
            emitUnalign2Row4();
            cb.close();
          }
          cb.close();
        };
        if (constKwUnroll) {
          for (int64_t kw = 0; kw < KW; ++kw) emitKw2Row4(kw, true);
        } else {
          cb.line("#pragma unroll");
          cb.open("for (int32_t kw=0; kw<" + I(KW) + "; ++kw)");
          emitKw2Row4(0, false);
          cb.close();
        }
        cb.close();
      }
      cb.line("asc_storealign(ro0 + vb * 64, a0, m64); asc_storealign(ro0 + (vb + 1) * 64, a1, m64);");
      cb.line("asc_storealign(ro0 + (vb + 2) * 64, a2, m64); asc_storealign(ro0 + (vb + 3) * 64, a3, m64);");
      cb.line("asc_storealign(ro1 + vb * 64, b0, m64); asc_storealign(ro1 + (vb + 1) * 64, b1, m64);");
      cb.line("asc_storealign(ro1 + (vb + 2) * 64, b2, m64); asc_storealign(ro1 + (vb + 3) * 64, b3, m64);");
      cb.close();

      cb.open("for (int32_t vb=main_vb; vb<n_vec; ++vb)");
      cb.line("vector_float a0 = vbias, b0 = vbias;");
      for (int64_t d = 0; d <= KH; ++d) {
        bool hasA = (d < KH);
        bool hasB = (d > 0);
        cb.line("int32_t ih2t_" + I(d) + " = r + " + I(d) + " + ih_d;");
        cb.open("if (ih2t_" + I(d) + " >= 0 && ih2t_" + I(d) + " < span_h)");
        cb.line("__ubuf__ float* ri = ub_in + ih2t_" + I(d) + " * row_str + base_x + vb * 64;");
        cb.line("#pragma unroll");
        cb.open("for (int32_t kw=0; kw<" + I(KW) + "; ++kw)");
        std::string wSrc = unrollK ? "ub_w[" : "wreg[";
        if (hasA) cb.line("vector_float wta = asc_duplicate_scalar(" + wSrc + I(d * KW) + " + kw]);");
        if (hasB) cb.line("vector_float wtb = asc_duplicate_scalar(" + wSrc + I((d - 1) * KW) + " + kw]);");
        cb.line("__ubuf__ float* p = ri + kw * " + I(DW) + ";");
        cb.line("vector_float xv;");
        cb.open("if ((reinterpret_cast<uintptr_t>(p) & 31u) == 0u)");
        cb.line("xv = asc_loadalign(p);");
        cb.close();
        cb.open("else");
        cb.line("vector_load_unalign ul; asc_loadunalign_pre(ul, p); asc_loadunalign_postupdate(xv, ul, p, 64u);");
        cb.close();
        if (hasA) cb.line("a0 = asc_fma(xv, wta, a0, m64);");
        if (hasB) cb.line("b0 = asc_fma(xv, wtb, b0, m64);");
        cb.close(); cb.close();
      }
      cb.line("asc_storealign(ro0 + vb * 64, a0, m64); asc_storealign(ro1 + vb * 64, b0, m64);");
      cb.close();
      cb.close();
    }

    cb.open("for (; r<act_h; ++r)");
    cb.line("__ubuf__ float* ro = ub_out + r * out_str;");
    cb.open("for (int32_t vb=0; vb<main_vb; vb+=4)");
    cb.line("vector_float a0 = vbias, a1 = vbias, a2 = vbias, a3 = vbias;");
    auto emitDwBlock4 = [&](int64_t khExpr, bool constKh) {
      if (!constKh) {
        cb.line("#pragma unroll");
        cb.open("for (int32_t kh=0; kh<" + I(KH) + "; ++kh)");
        cb.line("int32_t ih = r * " + I(SH) + " + kh * " + I(DH) + " + ih_d;");
      } else {
        cb.line("int32_t ih_" + I(khExpr) + " = r * " + I(SH) + " + " + I(khExpr * DH) + " + ih_d;");
      }
      std::string ihVar = constKh ? ("ih_" + I(khExpr)) : "ih";
      cb.open("if (" + ihVar + " >= 0 && " + ihVar + " < span_h)");
      cb.line("__ubuf__ float* ri = ub_in + " + ihVar + " * row_str + base_x + vb * 64;");
      auto emitKw4 = [&](int64_t kwExpr, bool constKw) {
        std::string vwtExpr = constKw
            ? ("vw_" + I(khExpr * KW + kwExpr))
            : "asc_duplicate_scalar(wreg[kh * " + I(KW) + " + kw])";
        std::string pOff = constKw ? I(kwExpr * DW) : ("kw * " + I(DW));
        if (!constKw) cb.line("vector_float vwt = " + vwtExpr + ";");
        std::string wt = constKw ? vwtExpr : "vwt";
        cb.line("{ __ubuf__ float* p = ri + " + pOff + ";");
        cb.open("if ((reinterpret_cast<uintptr_t>(p) & 31u) == 0u)");
        cb.line("a0 = asc_fma(asc_loadalign(p), " + wt + ", a0, m64);");
        cb.line("a1 = asc_fma(asc_loadalign(p + 64), " + wt + ", a1, m64);");
        cb.line("a2 = asc_fma(asc_loadalign(p + 128), " + wt + ", a2, m64);");
        cb.line("a3 = asc_fma(asc_loadalign(p + 192), " + wt + ", a3, m64);");
        cb.close();
        cb.open("else");
        cb.line("vector_load_unalign ul; asc_loadunalign_pre(ul, p); vector_float xv0, xv1;");
        cb.line("asc_loadunalign_postupdate(xv0, ul, p, 64u); a0 = asc_fma(xv0, " + wt + ", a0, m64);");
        cb.line("asc_loadunalign_postupdate(xv1, ul, p, 64u); a1 = asc_fma(xv1, " + wt + ", a1, m64);");
        cb.line("asc_loadunalign_postupdate(xv0, ul, p, 64u); a2 = asc_fma(xv0, " + wt + ", a2, m64);");
        cb.line("asc_loadunalign_postupdate(xv1, ul, p, 64u); a3 = asc_fma(xv1, " + wt + ", a3, m64);");
        cb.close();
        cb.line("}");
      };
      if (constKh) {
        for (int64_t kw = 0; kw < KW; ++kw) emitKw4(kw, true);
      } else {
        cb.line("#pragma unroll");
        cb.open("for (int32_t kw=0; kw<" + I(KW) + "; ++kw)");
        emitKw4(0, false);
        cb.close();
      }
      cb.close();
      if (!constKh) cb.close();
    };
    if (unrollK) {
      for (int64_t kh = 0; kh < KH; ++kh) emitDwBlock4(kh, true);
    } else {
      emitDwBlock4(0, false);
    }
    cb.line("asc_storealign(ro + vb * 64, a0, m64);");
    cb.line("asc_storealign(ro + (vb + 1) * 64, a1, m64);");
    cb.line("asc_storealign(ro + (vb + 2) * 64, a2, m64);");
    cb.line("asc_storealign(ro + (vb + 3) * 64, a3, m64);");
    cb.close();
    cb.open("for (int32_t vb=main_vb; vb<n_vec; ++vb)");
    cb.line("vector_float a0 = vbias;");
    cb.line("#pragma unroll");
    cb.open("for (int32_t kh=0; kh<" + I(KH) + "; ++kh)");
    cb.line("int32_t ih = r * " + I(SH) + " + kh * " + I(DH) + " + ih_d;");
    cb.open("if (ih >= 0 && ih < span_h)");
    cb.line("__ubuf__ float* ri = ub_in + ih * row_str + base_x + vb * 64;");
    auto emitKw1 = [&](int64_t kwExpr, bool constKw) {
      std::string pOff = constKw ? I(kwExpr * DW) : ("kw * " + I(DW));
      if (!constKw) {
        std::string vwtInit = unrollK ? ("ub_w[kh * " + I(KW) + " + kw]") : ("wreg[kh * " + I(KW) + " + kw]");
        cb.line("vector_float vwt = asc_duplicate_scalar(" + vwtInit + ");");
      }
      cb.line("__ubuf__ float* p = ri + " + pOff + ";");
      cb.open("if ((reinterpret_cast<uintptr_t>(p) & 31u) == 0u)");
      cb.line("a0 = asc_fma(asc_loadalign(p), vwt, a0, m64);");
      cb.close();
      cb.open("else");
      cb.line("vector_load_unalign ul; asc_loadunalign_pre(ul, p); vector_float xv;");
      cb.line("asc_loadunalign_postupdate(xv, ul, p, 64u); a0 = asc_fma(xv, vwt, a0, m64);");
      cb.close();
    };
    cb.line("#pragma unroll");
    cb.open("for (int32_t kw=0; kw<" + I(KW) + "; ++kw)");
    emitKw1(0, false);
    cb.close(); cb.close(); cb.close();
    cb.line("asc_storealign(ro + vb * 64, a0, m64);");
    cb.close(); cb.close(); cb.close();
  } else {
    cb.open("__simd_vf__ inline void " + fnName + "_dw_vf(__ubuf__ float* ub_out, __ubuf__ float* ub_in, "
            "__ubuf__ float* ub_w, __ubuf__ int32_t* ub_pstep, float bval, "
            "int32_t act_h, int32_t n_vec, int32_t ih_d, int32_t span_h, int32_t iw_d, int32_t span_w, "
            "int32_t row_str, int32_t zslot, int32_t out_str)");
    cb.line("uint32_t c64=64u; vector_bool m64=asc_update_mask_b32(c64);");
    cb.line("vector_int32_t vz=asc_duplicate_scalar(0), vsw=asc_duplicate_scalar(span_w), vzs=asc_duplicate_scalar(zslot);");
    cb.line("vector_int32_t vpstep=asc_loadalign(ub_pstep);");
    cb.open("for (int32_t r=0; r<act_h; ++r)");
    cb.line("__ubuf__ float* ro = ub_out + r * out_str;");
    cb.open("for (int32_t v=0; v<n_vec; ++v)");
    cb.line("vector_float acc = asc_duplicate_scalar(bval);");
    cb.line("vector_int32_t viw_base = asc_add_scalar(vpstep, iw_d + v * " + I(64 * SW) + ", m64);");
    cb.open("for (int32_t kh=0; kh<" + I(KH) + "; ++kh)");
    cb.line("int32_t ih = r * " + I(SH) + " + kh * " + I(DH) + " + ih_d;");
    cb.open("if (ih >= 0 && ih < span_h)");
    cb.line("int32_t roff = ih * row_str;");
    cb.open("for (int32_t kw=0; kw<" + I(KW) + "; ++kw)");
    cb.line("vector_float vwt = asc_duplicate_scalar(ub_w[kh * " + I(KW) + " + kw]);");
    cb.line("vector_int32_t viw = asc_add_scalar(viw_base, kw * " + I(DW) + ", m64);");
    cb.line("vector_bool mok = asc_and(asc_ge(viw, vz, m64), asc_lt(viw, vsw, m64), m64);");
    cb.line("vector_int32_t vidx = asc_select(asc_add_scalar(viw, roff, m64), vzs, mok);");
    cb.line("vector_float xv = asc_gather(ub_in, reinterpret_cast<vector_uint32_t>(vidx), m64);");
    cb.line("acc = asc_fma(xv, vwt, acc, m64);");
    cb.close(); cb.close(); cb.close();
    cb.line("asc_storealign(ro + v * 64, acc, m64);");
    cb.close(); cb.close(); cb.close();
  }

  // Signature: buf_0=X, buf_1=W, buf_2=Bias, buf_3=Y, arg_0=TOTAL_OUT, arg_1=C_IN, arg_2=C_OUT, arg_3=H_IN, arg_4=W_IN, arg_5=H_OUT, arg_6=W_OUT
  cb.open(buildConvSig("__vector__", fnName, params));
  cb.line("asc_init(); constexpr int32_t TH=" + I(th) + ", TW=" + I(tw) + ", KH=" + I(KH) + ", KW=" + I(KW) +
          ", SH=" + I(SH) + ", SW=" + I(SW) + ", PH=" + I(PH) + ", PW=" + I(PW) + ", DH=" + I(DH) + ", DW=" + I(DW) + ", C_MULT=" + I(cMult) + ";");
  cb.line("constexpr uint32_t kInSlotB=65536u, kOutBase=" + I(outBase) + "u, kOutSlotB=" + I(outSlotB) + "u, kWBase=" + I(wBase) + "u, kWSlotB=4096u, kPStepOff=" + I(pStepOff) + "u, kWAllBase=" + I(wAllBase) + "u;");
  cb.line("int32_t C_in=arg_1, C_out=arg_2, H_in=arg_3, W_in=arg_4, H_out=arg_5, W_out=arg_6;");
  cb.line("int32_t out_str = " + std::string(fastUnalign ? "((W_out <= 256 && TW == 512) ? 256 : TW);" : "TW;"));
  cb.line("int32_t eff_th = TH;");
  if (fastUnalign) {
    cb.open("if (out_str == 256)");
    cb.line("int32_t cand_th = static_cast<int32_t>(kOutSlotB / 1024u);");
    cb.line("int32_t row_est = (W_in + PW * 2 + KW * DW + 64 + 7) & ~7;");
    cb.line("int32_t max_in_rows = static_cast<int32_t>((kInSlotB - 512u) / static_cast<uint32_t>(row_est * 4));");
    cb.line("int32_t max_th_in = (max_in_rows >= (KH - 1) * DH + 1) ? (((max_in_rows - (KH - 1) * DH - 1) / SH) + 1) : 1;");
    cb.line("if (max_th_in < cand_th) cand_th = max_th_in;");
    cb.line("if (cand_th > eff_th) eff_th = cand_th;");
    cb.close();
  }
  cb.line("int32_t N_batch=arg_0/(C_out*H_out*W_out), th_cnt=(H_out+eff_th-1)/eff_th, tw_cnt=(W_out+TW-1)/TW;");
  cb.line("int32_t sp_tiles=th_cnt*tw_cnt, total_tiles=N_batch*C_out*sp_tiles;");
  cb.line("int32_t bid=static_cast<int32_t>(block_idx), grid=static_cast<int32_t>(block_num);");
  cb.line("int32_t base_t=total_tiles/grid, rem_t=total_tiles%grid, t_beg=bid*base_t+((bid<rem_t)?bid:rem_t), t_end=t_beg+base_t+((bid<rem_t)?1:0);");
  cb.line("bool preload_all = (C_out * KH * KW <= 5120)" + std::string(hasBias ? " && (C_out <= 1024);" : ";"));
  cb.line("__ubuf__ float* ub_wall = (__ubuf__ float*)kWAllBase; __ubuf__ float* ub_ball = (__ubuf__ float*)(kWAllBase + 20480u); (void)ub_ball;");
  cb.open("if (preload_all)");
  cb.line("asc_copy_gm2ub_align((__ubuf__ uint8_t*)ub_wall,(__gm__ uint8_t*)buf_1,1,static_cast<uint32_t>(C_out*KH*KW*4),0,0,false,asc_load_l2_cache_mode::NORMAL_PERSISTENT,0,0);");
  if (hasBias) cb.line("asc_copy_gm2ub_align((__ubuf__ uint8_t*)ub_ball,(__gm__ uint8_t*)buf_2,1,static_cast<uint32_t>(C_out*4),0,0,false,asc_load_l2_cache_mode::NORMAL_PERSISTENT,0,0);");
  cb.line("asc_sync_notify(PIPE_MTE2,PIPE_S,static_cast<event_t>(2)); asc_sync_wait(PIPE_MTE2,PIPE_S,static_cast<event_t>(2));");
  cb.line("asc_dcci_entire_ub();");
  cb.line("asc_sync_notify(PIPE_S,PIPE_V,static_cast<event_t>(3)); asc_sync_wait(PIPE_S,PIPE_V,static_cast<event_t>(3));");
  cb.close();
  if (!fastUnalign) {
    cb.line("constexpr int32_t kZeroSlot=(kInSlotB/4)-8;");
    cb.line("__ubuf__ int32_t* ub_pstep=(__ubuf__ int32_t*)kPStepOff; for (int32_t i=0;i<64;++i) ub_pstep[i]=i*SW;");
    cb.line("((__ubuf__ float*)0)[kZeroSlot]=0.0f; ((__ubuf__ float*)kInSlotB)[kZeroSlot]=0.0f;");
    cb.line("asc_dcci_entire_ub();");
    emitPipeSync(cb, "PIPE_S", "PIPE_V", "3");
  } else if (PW > 0) {
    cb.line("asc_vf_call<" + fnName + "_zero_vf>((__ubuf__ float*)0, 512);");
    emitPipeSync(cb, "PIPE_V", "PIPE_MTE2", "4");
  }
  cb.line("asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(0)); asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(1));");
  cb.line("asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(0)); asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(1));");

  // Unified 2-slot software-pipelined loop (MTE2(t) || V(t-1) || MTE3(t-2)) with 100% balanced syncs
  std::string xL2Mode = (cMult == 1) ? "asc_load_l2_cache_mode::NOTALLOC_KEEP" : "asc_load_l2_cache_mode::NORMAL_LAST_VICTIM";
  cb.line("int32_t s_n[2], s_co[2], s_oh0[2], s_ow0[2], s_acth[2], s_actw[2], s_nvec[2], s_ihd[2], s_spanh[2], s_bx[2], s_rstr[2], s_iwd[2], s_spanw[2], s_dstoff[2], s_lpad[2], s_rpad[2];");
  cb.line("int32_t prev_rstr[2]={-1,-1}, prev_dstoff[2]={-1,-1}, prev_spanw[2]={-1,-1}; uint8_t s_needfix[2]={0,0};");
  cb.line("float s_bias[2] = {0.0f, 0.0f}; int32_t last_co[2] = {-1, -1};");
  cb.line("int32_t n_tiles = t_end - t_beg;");
  cb.open("for (int32_t step=0; step<=n_tiles; ++step)");
  cb.open("if (step < n_tiles)");
  cb.line("uint8_t sl = static_cast<uint8_t>(step & 1); int32_t tid = t_beg + step;");
  cb.line("int32_t sp=tid%sp_tiles, r1=tid/sp_tiles, co=r1%C_out, n=r1/C_out, ci=co/C_MULT;");
  cb.line("int32_t oh0=(sp/tw_cnt)*eff_th, ow0=(sp%tw_cnt)*TW;");
  cb.line("int32_t act_h=(H_out-oh0<eff_th)?(H_out-oh0):eff_th, act_w=(W_out-ow0<TW)?(W_out-ow0):TW, n_vec=(act_w+63)/64;");
  cb.line("int32_t ih_rlo=oh0*SH-PH, ih_rhi=(oh0+act_h-1)*SH-PH+(KH-1)*DH+1;");
  cb.line("int32_t ih_clo=(ih_rlo<0)?0:ih_rlo, ih_chi=(ih_rhi>H_in)?H_in:ih_rhi, span_h=(ih_chi>ih_clo)?(ih_chi-ih_clo):0;");
  cb.line("int32_t iw_rlo=ow0*SW-PW, iw_rhi=(ow0+act_w-1)*SW-PW+(KW-1)*DW+1;");
  cb.line("int32_t iw_clo=(iw_rlo<0)?0:iw_rlo, iw_chi=(iw_rhi>W_in)?W_in:iw_rhi, span_w=(iw_chi>iw_clo)?(iw_chi-iw_clo):0;");
  cb.line("__ubuf__ float* ub_in=(__ubuf__ float*)(static_cast<uintptr_t>(static_cast<uint32_t>(sl)*kInSlotB));");
  cb.line("__ubuf__ float* ub_w=(__ubuf__ float*)(static_cast<uintptr_t>(kWBase+static_cast<uint32_t>(sl)*kWSlotB));");
  cb.line("asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(sl));");
  cb.open("if (preload_all)");
  if (hasBias) cb.line("s_bias[sl]=ub_ball[co];");
  cb.close(); cb.open("else if (co != last_co[sl])");
  cb.line("asc_copy_gm2ub_align((__ubuf__ uint8_t*)ub_w,(__gm__ uint8_t*)(buf_1+static_cast<int64_t>(co)*KH*KW),1,static_cast<uint32_t>(KH*KW*4),0,0,false,asc_load_l2_cache_mode::NORMAL_PERSISTENT,0,0);");
  if (hasBias) {
    cb.line("__ubuf__ float* ub_b1=ub_w+512; asc_copy_gm2ub_align((__ubuf__ uint8_t*)ub_b1,(__gm__ uint8_t*)(buf_2+co),1,4,0,0,false,asc_load_l2_cache_mode::NORMAL_PERSISTENT,0,0);");
  }
  emitPipeSync(cb, "PIPE_MTE2", "PIPE_S", "2");
  cb.line("asc_dcci_entire_ub();");
  if (hasBias) cb.line("s_bias[sl]=ub_b1[0];");
  cb.line("last_co[sl]=co;");
  cb.close();
  if (fastUnalign) {
    cb.line("int32_t left_pad=(iw_rlo<0)?(-iw_rlo):0, right_pad=(iw_rhi>W_in)?(iw_rhi-W_in):0;");
    cb.line("int32_t dst_off=(left_pad+7)&~7, base_x=dst_off-left_pad;");
    cb.line("bool full_row=(left_pad==0)&&(right_pad==0)&&(iw_clo==0)&&(span_w==W_in)&&((W_in&7)==0);");
    cb.line("int32_t row_str=full_row ? W_in : ((base_x+act_w+(KW-1)*DW+7)&~7);");
    cb.line("bool layout_clean = false;");
    if (PW > 0) {
      cb.open("if (span_h > 0 && span_w > 0)");
      cb.open("if (prev_rstr[sl] == -1)");
      cb.line("prev_rstr[sl]=row_str; prev_dstoff[sl]=dst_off; prev_spanw[sl]=span_w; layout_clean=((span_w&7)==0);");
      cb.close(); cb.open("else if (prev_rstr[sl]==row_str && prev_dstoff[sl]==dst_off && prev_spanw[sl]==span_w)");
      cb.line("layout_clean=((span_w&7)==0);");
      cb.close(); cb.open("else");
      cb.line("prev_rstr[sl]=-2;");
      cb.close(); cb.close();
    }
    cb.open("if (span_h>0 && span_w>0)");
    cb.line("if (full_row) asc_copy_gm2ub_align((__ubuf__ uint8_t*)ub_in,(__gm__ uint8_t*)(buf_0+((static_cast<int64_t>(n)*C_in+ci)*H_in+ih_clo)*W_in),1,static_cast<uint32_t>(span_h*W_in*4),0,0,false," + xL2Mode + ",0,0);");
    cb.line("else asc_copy_gm2ub_align((__ubuf__ uint8_t*)(ub_in+dst_off),(__gm__ uint8_t*)(buf_0+((static_cast<int64_t>(n)*C_in+ci)*H_in+ih_clo)*W_in+iw_clo),static_cast<uint32_t>(span_h),static_cast<uint32_t>(span_w*4),0,0,false," + xL2Mode + ",static_cast<uint64_t>(W_in)*4,static_cast<uint32_t>(row_str*4));");
    cb.close();
    cb.line("s_bx[sl]=base_x; s_rstr[sl]=row_str; s_spanw[sl]=span_w; s_dstoff[sl]=dst_off; s_lpad[sl]=left_pad; s_rpad[sl]=right_pad; s_needfix[sl]=((left_pad>0||right_pad>0)&&!layout_clean)?1:0;");
  } else {
    cb.line("int32_t row_str=(span_w+7)&~7; if (row_str<8) row_str=8;");
    cb.line("if (span_h>0 && span_w>0) asc_copy_gm2ub_align((__ubuf__ uint8_t*)ub_in,(__gm__ uint8_t*)(buf_0+((static_cast<int64_t>(n)*C_in+ci)*H_in+ih_clo)*W_in+iw_clo),static_cast<uint32_t>(span_h),static_cast<uint32_t>(span_w*4),0,0,false," + xL2Mode + ",static_cast<uint64_t>(W_in)*4,static_cast<uint32_t>(row_str*4));");
    cb.line("s_bx[sl]=0; s_rstr[sl]=row_str; s_iwd[sl]=iw_rlo-iw_clo; s_spanw[sl]=span_w; s_dstoff[sl]=0; s_lpad[sl]=0; s_rpad[sl]=0; s_needfix[sl]=0;");
  }
  cb.line("asc_sync_notify(PIPE_MTE2,PIPE_V,static_cast<event_t>(sl));");
  cb.line("s_n[sl]=n; s_co[sl]=co; s_oh0[sl]=oh0; s_ow0[sl]=ow0;");
  cb.line("s_acth[sl]=act_h; s_actw[sl]=act_w; s_nvec[sl]=n_vec; s_ihd[sl]=ih_rlo-ih_clo; s_spanh[sl]=span_h;");
  cb.close();
  cb.open("if (step > 0)");
  cb.line("uint8_t sl = static_cast<uint8_t>((step - 1) & 1);");
  cb.line("__ubuf__ float* ub_in=(__ubuf__ float*)(static_cast<uintptr_t>(static_cast<uint32_t>(sl)*kInSlotB));");
  cb.line("__ubuf__ float* ub_out=(__ubuf__ float*)(static_cast<uintptr_t>(kOutBase+static_cast<uint32_t>(sl)*kOutSlotB));");
  cb.line("__ubuf__ float* ub_w=preload_all ? (ub_wall+static_cast<int64_t>(s_co[sl])*KH*KW) : ((__ubuf__ float*)(static_cast<uintptr_t>(kWBase+static_cast<uint32_t>(sl)*kWSlotB)));");
  cb.line("asc_sync_wait(PIPE_MTE2,PIPE_V,static_cast<event_t>(sl));");
  if (fastUnalign) {
    cb.line("if (s_needfix[sl] && s_spanh[sl] > 0) asc_vf_call<" + fnName + "_fix_pad_vf>(ub_in, s_spanh[sl], s_rstr[sl], s_dstoff[sl], s_spanw[sl], s_lpad[sl], s_rpad[sl]);");
  }
  cb.line("asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(sl));");
  if (fastUnalign) {
    cb.line("asc_vf_call<" + fnName + "_dw_vf>(ub_out,ub_in,ub_w,s_bias[sl],s_acth[sl],s_nvec[sl],s_ihd[sl],s_spanh[sl],s_bx[sl],s_rstr[sl],out_str);");
  } else {
    cb.line("asc_vf_call<" + fnName + "_dw_vf>(ub_out,ub_in,ub_w,ub_pstep,s_bias[sl],s_acth[sl],s_nvec[sl],s_ihd[sl],s_spanh[sl],s_iwd[sl],s_spanw[sl],s_rstr[sl],kZeroSlot,out_str);");
  }
  cb.line("asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(sl));");
  cb.line("asc_sync_notify(PIPE_V,PIPE_MTE3,static_cast<event_t>(sl));");
  cb.line("asc_sync_wait(PIPE_V,PIPE_MTE3,static_cast<event_t>(sl));");
  cb.line("if (s_ow0[sl]==0 && s_actw[sl]==W_out && W_out==out_str) asc_copy_ub2gm_align((__gm__ uint8_t*)(buf_3+((static_cast<int64_t>(s_n[sl])*C_out+s_co[sl])*H_out+s_oh0[sl])*W_out),(__ubuf__ uint8_t*)ub_out,1,static_cast<uint32_t>(s_acth[sl]*W_out*4),asc_store_l2_cache_mode::NOTALLOC_CLEAN,0,0);");
  cb.line("else asc_copy_ub2gm_align((__gm__ uint8_t*)(buf_3+((static_cast<int64_t>(s_n[sl])*C_out+s_co[sl])*H_out+s_oh0[sl])*W_out+s_ow0[sl]),(__ubuf__ uint8_t*)ub_out,static_cast<uint32_t>(s_acth[sl]),static_cast<uint32_t>(s_actw[sl]*4),asc_store_l2_cache_mode::NOTALLOC_CLEAN,static_cast<uint64_t>(W_out)*4,static_cast<uint32_t>(out_str*4));");
  cb.line("asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(sl));");
  cb.close();
  cb.close();
  cb.line("asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(0)); asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(1));");
  cb.line("asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(0)); asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(1));");
  cb.close();

  JsonObj meta;
  meta.str("entry_name", fnName).str("arch", "dav-3510").str("core_kind", "vector")
      .str("skeleton", "PureVector").str("vector_mode", "simd").str("dtype", dtype)
      .i64("used_ub_bytes", totalUb).i64("ub_ceiling_bytes", kUbSimdCeilingBytes)
      .i64("dyn_ubuf_size", 0).i64("default_block_dim", kNumAivCores);
  EmitterResult r;
  r.ok = true; r.asc_source = cb.str(); r.meta_json = meta.finish();
  r.op_family = "conv2d"; r.backend_path = "asc950_depthwise_conv2d_simd";
  r.decision_branch = fastUnalign ? "emit_simd_depthwise_conv2d_unalign" : "emit_simd_depthwise_conv2d_gather";
  r.reason = "emitted M8 vectorized 64-lane SimdVF 2D depthwise convolution (asc_loadunalign + asc_fma + true double-buffer)";
  r.features_json = "{\"regime\":\"simd_depthwise_conv2d\",\"kh\":" + I(KH) + ",\"kw\":" + I(KW) + "}";
  return r;
}

// ============================================================================
// Regime 7: Vectorized SimdVF 1D/2D/3D MaxPool / AvgPool (__global__ __vector__, 48 AIV)
// Fast path (SW==1): asc_loadunalign + 4-way unrolled asc_max/asc_add;
// General path (SW>=2): asc_gather; full KD accumulation + MTE2 || V || MTE3 double-buffer.
// ============================================================================
EmitterResult emitSimdPoolNd(func::FuncOp fn, DictionaryAttr rplan, DictionaryAttr cplan,
                             DictionaryAttr convPlan, const llvm::SmallVector<KParam> &params) {
  (void)cplan;
  std::string fnName = sanitizeIdent(fn.getSymName());
  std::string dtype = getStr(rplan, "dtype", "f32_f32").str();
  std::string poolKind = getStr(convPlan, "pool_kind", "max").str();
  bool isMax = (poolKind == "max");
  int64_t KD = getI64(convPlan, "kd", 1), KH = getI64(convPlan, "kh", 2), KW = getI64(convPlan, "kw", 2);
  int64_t SD = getI64(convPlan, "sd", 1), SH = getI64(convPlan, "sh", 2), SW = getI64(convPlan, "sw", 2);
  int64_t PD = getI64(convPlan, "pd", 0), PH = getI64(convPlan, "ph", 0), PW = getI64(convPlan, "pw", 0);
  int64_t DD = getI64(convPlan, "dd", 1), DH = getI64(convPlan, "dh", 1), DW = getI64(convPlan, "dw", 1);
  bool fastUnalign = (SW == 1);
  bool isDeintlv2 = (SW == 2 && DW == 1 && KW == 2 && PW == 0);
  bool isDeintlv4 = (SW == 4 && DW == 1 && KW == 4 && PW == 0);
  bool isDeintlv2K3P1 = (SW == 2 && DW == 1 && KW == 3 && PW == 1);
  bool usePaddedUb = fastUnalign || isDeintlv2 || isDeintlv4 || isDeintlv2K3P1;

  bool is1D = (KD == 1 && KH == 1 && SD == 1 && SH == 1 && PD == 0 && PH == 0);
  bool usePow2Tree = is1D && fastUnalign && (DW == 1) && (PW <= 64) && (KW == 2 || KW == 4 || KW == 8 || KW == 16);
  int64_t tw = usePow2Tree ? ((KW == 4 || KW == 16) ? 7680 : 8192) : ((is1D && fastUnalign) ? 4096 : (fastUnalign ? 512 : 256));
  int64_t th = (is1D && fastUnalign) ? 1 : (fastUnalign ? 16 : 8);
  auto estInBytes = [&](int64_t hT, int64_t wT) {
    int64_t sH = (hT - 1) * SH + (KH - 1) * DH + 1;
    int64_t padL = alignUpBytes(PW, 8) + 8;
    int64_t rawW = usePaddedUb && !fastUnalign
        ? (padL + alignUpBytes(wT, 64) * SW + (KW - 1) * DW + 64 + PW)
        : (padL + (wT - 1) * SW + (KW - 1) * DW + 1 + PW + 64);
    int64_t sW = alignUpBytes(rawW, 64);
    return sH * sW * 4;
  };
  if (estInBytes(th, tw) > 62 * 1024) { th = 12; }
  if (estInBytes(th, tw) > 62 * 1024) { th = 8; }
  if (estInBytes(th, tw) > 62 * 1024) { tw = 256; th = 16; }
  if (estInBytes(th, tw) > 62 * 1024) { tw = 256; th = 8; }
  if (estInBytes(th, tw) > 62 * 1024) { tw = 128; th = 4; }
  if (estInBytes(th, tw) > 62 * 1024) { tw = 128; th = 2; }
  if (estInBytes(th, tw) > 62 * 1024) { tw = 64; th = 1; }

  int64_t inSlotB = (usePaddedUb && !usePow2Tree && !is1D) ? 81920 : 65536;
  int64_t outSlotB = usePow2Tree ? alignUpBytes((tw + 64) * 4, 256)
                                 : std::max<int64_t>(alignUpBytes(th * tw * 4, 256), (!is1D && usePaddedUb) ? 16384 : 0);
  int64_t outBase = 2 * inSlotB;
  int64_t pStepOff = outBase + 2 * outSlotB;
  int64_t totalUb = pStepOff + 256;
  std::string padVal = isMax ? "-3.4e38f" : "0.0f";
  double invKVol = 1.0 / static_cast<double>(std::max<int64_t>(1, KD * KH * KW));

  AscCodeBuilder cb;
  cb.line("// Generated by Tenon MLIR 18.1.8 Ascend 950DT (dav-3510) AscConvEmitter [SimdVF Pool1D/2D/3D]");
  cb.line("#include \"c_api/asc_simd.h\"\n");

  std::string comb = isMax ? "asc_max" : "asc_add";
  if (usePaddedUb) {
    if (!usePow2Tree) {
      cb.open("__simd_vf__ inline void " + fnName + "_pad_vf(__ubuf__ float* ub_in, int32_t n_vec64)");
      cb.line("uint32_t c64=64u; vector_bool m64=asc_update_mask_b32(c64); vector_float vp=asc_duplicate_scalar(" + padVal + ");");
      cb.open("for (int32_t i=0; i<n_vec64; ++i)");
      cb.line("asc_storealign(ub_in + i * 64, vp, m64);");
      cb.close(); cb.close();
    }
    cb.open("__simd_vf__ inline void " + fnName + "_fix_pad_vf(__ubuf__ float* ub_in, int32_t span_h, int32_t row_str, int32_t dst_off, int32_t span_w, int32_t left_pad, int32_t right_pad)");
    cb.line("uint32_t rem = static_cast<uint32_t>(span_w & 7), c8 = 8u, c64 = 64u;");
    cb.line("vector_bool m_keep = asc_update_mask_b32(rem), m8 = asc_update_mask_b32(c8), m64 = asc_update_mask_b32(c64);");
    cb.line("vector_float vp = asc_duplicate_scalar(" + padVal + ");");
    cb.line("int32_t tail_off = dst_off + (span_w & ~7);");
    cb.line("int32_t r_start = dst_off + ((span_w + 7) & ~7);");
    cb.open("for (int32_t ih = 0; ih < span_h; ++ih)");
    cb.line("__ubuf__ float* row = ub_in + ih * row_str;");
    cb.open("if (span_w == 0)");
    cb.line("int32_t j = 0; for (; j + 64 <= row_str; j += 64) asc_storealign(row + j, vp, m64);");
    cb.line("for (; j < row_str; j += 8) asc_storealign(row + j, vp, m8);");
    cb.close();
    cb.open("else");
    cb.open("if (left_pad > 0)");
    cb.line("for (int32_t j = 0; j < dst_off; j += 8) asc_storealign(row + j, vp, m8);");
    cb.close();
    cb.open("if (right_pad > 0)");
    cb.open("if (rem != 0u)");
    cb.line("__ubuf__ float* p = row + tail_off;");
    cb.line("vector_float xv = asc_loadalign(p);");
    cb.line("xv = asc_select(xv, vp, m_keep);");
    cb.line("asc_storealign(p, xv, m8);");
    cb.close();
    cb.line("int32_t j = r_start; for (; j + 64 <= row_str; j += 64) asc_storealign(row + j, vp, m64);");
    cb.line("for (; j < row_str; j += 8) asc_storealign(row + j, vp, m8);");
    cb.close();
    cb.close();
    cb.close();
    cb.line("asc_mem_bar(VST_VLD);");
    cb.close();

    if (usePow2Tree) {
      int log2K = (KW == 2) ? 1 : (KW == 4) ? 2 : (KW == 8) ? 3 : 4;
      std::ostringstream osInv; osInv << std::setprecision(9) << invKVol << "f";
      cb.open("__simd_vf__ inline void " + fnName + "_pool_vf(__ubuf__ float* ub_out, __ubuf__ float* ub_in, "
              "int32_t act_w, int32_t n_vec, int32_t base_x)");
      cb.line("uint32_t c64=64u; vector_bool m64=asc_update_mask_b32(c64);");
      auto emitStageLoop = [&](const std::string &srcExpr, const std::string &dstExpr, int64_t stepS,
                               const std::string &nvExpr, bool srcMaybeUnalign, bool applyScale) {
        auto emitPairBody = [&](bool p0Al, bool p1Al) {
          if (!p0Al) cb.line("vector_load_unalign ul0; asc_loadunalign_pre(ul0, p0);");
          if (!p1Al) cb.line("vector_load_unalign ul1; asc_loadunalign_pre(ul1, p1);");
          cb.line("int32_t nv2 = " + nvExpr + " & ~1;");
          cb.open("for (int32_t v=0; v<nv2; v+=2)");
          cb.line("vector_float x0a, x1a, x0b, x1b;");
          if (p0Al) cb.line("x0a = asc_loadalign(p0 + v * 64);");
          else cb.line("asc_loadunalign_postupdate(x0a, ul0, p0, 64u);");
          if (p1Al) cb.line("x1a = asc_loadalign(p1 + v * 64);");
          else cb.line("asc_loadunalign_postupdate(x1a, ul1, p1, 64u);");
          if (p0Al) cb.line("x0b = asc_loadalign(p0 + (v + 1) * 64);");
          else cb.line("asc_loadunalign_postupdate(x0b, ul0, p0, 64u);");
          if (p1Al) cb.line("x1b = asc_loadalign(p1 + (v + 1) * 64);");
          else cb.line("asc_loadunalign_postupdate(x1b, ul1, p1, 64u);");
          cb.line(comb + "(x0a, x0a, x1a, m64); " + comb + "(x0b, x0b, x1b, m64);");
          if (applyScale) {
            cb.line("x0a = asc_mul_scalar(x0a, " + osInv.str() + ", m64); x0b = asc_mul_scalar(x0b, " + osInv.str() + ", m64);");
          }
          cb.line("asc_storealign(dst + v * 64, x0a, m64); asc_storealign(dst + (v + 1) * 64, x0b, m64);");
          cb.close();
          cb.open("if (nv2 < " + nvExpr + ")");
          cb.line("vector_float x0, x1;");
          if (p0Al) cb.line("x0 = asc_loadalign(p0 + nv2 * 64);");
          else cb.line("asc_loadunalign_postupdate(x0, ul0, p0, 64u);");
          if (p1Al) cb.line("x1 = asc_loadalign(p1 + nv2 * 64);");
          else cb.line("asc_loadunalign_postupdate(x1, ul1, p1, 64u);");
          cb.line(comb + "(x0, x0, x1, m64);");
          if (applyScale) cb.line("x0 = asc_mul_scalar(x0, " + osInv.str() + ", m64);");
          cb.line("asc_storealign(dst + nv2 * 64, x0, m64);");
          cb.close();
        };
        cb.open("");
        cb.line("__ubuf__ float* p0 = " + srcExpr + "; __ubuf__ float* p1 = p0 + " + I(stepS) + "; __ubuf__ float* dst = " + dstExpr + ";");
        if (srcMaybeUnalign) {
          cb.open("if ((reinterpret_cast<uintptr_t>(p0) & 31u) == 0u)");
          emitPairBody(true, (stepS % 8 == 0));
          cb.close();
          cb.open("else if ((reinterpret_cast<uintptr_t>(p1) & 31u) == 0u)");
          emitPairBody(false, true);
          cb.close();
          cb.open("else");
          cb.line("{ vector_load_unalign ul0; asc_loadunalign_pre(ul0, p0); int32_t nv2 = " + nvExpr + " & ~1;");
          cb.open("for (int32_t v=0; v<nv2; v+=2)");
          cb.line("vector_float xa, xb; asc_loadunalign_postupdate(xa, ul0, p0, 64u); asc_loadunalign_postupdate(xb, ul0, p0, 64u);");
          cb.line("asc_storealign(dst + v * 64, xa, m64); asc_storealign(dst + (v + 1) * 64, xb, m64);");
          cb.close();
          cb.line("if (nv2 < " + nvExpr + ") { vector_float x0; asc_loadunalign_postupdate(x0, ul0, p0, 64u); asc_storealign(dst + nv2 * 64, x0, m64); } }");
          cb.line("asc_mem_bar(VST_VLD);");
          cb.line("{ vector_load_unalign ul1; asc_loadunalign_pre(ul1, p1); int32_t nv2 = " + nvExpr + " & ~1;");
          cb.open("for (int32_t v=0; v<nv2; v+=2)");
          cb.line("vector_float x0a = asc_loadalign(dst + v * 64), x1a, x0b = asc_loadalign(dst + (v + 1) * 64), x1b;");
          cb.line("asc_loadunalign_postupdate(x1a, ul1, p1, 64u); asc_loadunalign_postupdate(x1b, ul1, p1, 64u);");
          cb.line(comb + "(x0a, x0a, x1a, m64); " + comb + "(x0b, x0b, x1b, m64);");
          if (applyScale) {
            cb.line("x0a = asc_mul_scalar(x0a, " + osInv.str() + ", m64); x0b = asc_mul_scalar(x0b, " + osInv.str() + ", m64);");
          }
          cb.line("asc_storealign(dst + v * 64, x0a, m64); asc_storealign(dst + (v + 1) * 64, x0b, m64);");
          cb.close();
          cb.open("if (nv2 < " + nvExpr + ")");
          cb.line("vector_float x0 = asc_loadalign(dst + nv2 * 64), x1; asc_loadunalign_postupdate(x1, ul1, p1, 64u);");
          cb.line(comb + "(x0, x0, x1, m64);");
          if (applyScale) cb.line("x0 = asc_mul_scalar(x0, " + osInv.str() + ", m64);");
          cb.line("asc_storealign(dst + nv2 * 64, x0, m64);");
          cb.close();
          cb.line("}");
          cb.close();
        } else {
          emitPairBody(true, (stepS % 8 == 0));
        }
        cb.close();
      };
      std::vector<std::string> stageSrc, stageDst;
      if (log2K % 2 == 1) {
        stageSrc.push_back("ub_in + base_x"); stageDst.push_back("ub_out");
        for (int st = 1; st < log2K; ++st) {
          stageSrc.push_back((st % 2 == 1) ? "ub_out" : "ub_in");
          stageDst.push_back((st % 2 == 1) ? "ub_in" : "ub_out");
        }
      } else {
        stageSrc.push_back("ub_in + base_x"); stageDst.push_back("ub_in + 8192");
        stageSrc.push_back("ub_in + 8192"); stageDst.push_back("ub_out");
        for (int st = 2; st < log2K; ++st) {
          stageSrc.push_back((st % 2 == 0) ? "ub_out" : "ub_in");
          stageDst.push_back((st % 2 == 0) ? "ub_in" : "ub_out");
        }
      }
      for (int st = 0; st < log2K; ++st) {
        int64_t stepS = 1LL << st;
        int64_t remW = KW - (1LL << (st + 1));
        bool isLast = (st + 1 == log2K);
        std::string nvExpr = isLast ? "n_vec" : ("nv_" + I(st));
        if (!isLast) cb.line("int32_t " + nvExpr + " = (act_w + " + I(remW + 63) + ") / 64;");
        emitStageLoop(stageSrc[st], stageDst[st], stepS, nvExpr, st == 0, isLast && !isMax);
        if (!isLast) cb.line("asc_mem_bar(VST_VLD);");
      }
      cb.close();
    } else {
    cb.open("__simd_vf__ inline void " + fnName + "_pool_vf(__ubuf__ float* ub_out, __ubuf__ float* ub_in, "
            "int32_t act_h, int32_t n_vec, int32_t ih_d, int32_t span_h, int32_t base_x, int32_t row_str, int32_t out_str, int32_t is_first_kd, int32_t is_last_kd)");
    cb.line("uint32_t c64=64u; vector_bool m64=asc_update_mask_b32(c64); vector_float vinit=asc_duplicate_scalar(" + padVal + "); (void)is_last_kd;");
    if (isDeintlv2K3P1 && SH == 2 && KH == 3 && DH == 1) {
      std::ostringstream osInv; osInv << std::setprecision(9) << invKVol << "f";
      auto emitHorizRow = [&](const std::string &dstVar, const std::string &ihVar, int alignMode) {
        cb.line("vector_float " + dstVar + " = vinit;");
        cb.open("if (" + ihVar + " >= 0 && " + ihVar + " < span_h)");
        cb.line("__ubuf__ float* p = ub_in + " + ihVar + " * row_str + base_x + v * 128;");
        cb.line("vector_float s0, s1, s2, s3, e0, o0, e2, o2;");
        if (alignMode == 0) {
          cb.line("s0 = asc_loadalign(p); s1 = asc_loadalign(p + 64); asc_deintlv(e0, o0, s0, s1);");
          cb.line("__ubuf__ float* p2 = p + 2; vector_load_unalign ul2; asc_loadunalign_pre(ul2, p2);");
          cb.line("asc_loadunalign_postupdate(s2, ul2, p2, 64u); asc_loadunalign_postupdate(s3, ul2, p2, 64u); asc_deintlv(e2, o2, s2, s3);");
        } else if (alignMode == 1) {
          cb.line("s2 = asc_loadalign(p + 1); s3 = asc_loadalign(p + 65); asc_deintlv(o0, e2, s2, s3);");
          cb.line("vector_load_unalign ul0; asc_loadunalign_pre(ul0, p);");
          cb.line("asc_loadunalign_postupdate(s0, ul0, p, 64u); asc_loadunalign_postupdate(s1, ul0, p, 64u); asc_deintlv(e0, o2, s0, s1);");
        } else {
          cb.line("__ubuf__ float* p2 = p + 2; vector_load_unalign ul0; asc_loadunalign_pre(ul0, p);");
          cb.line("asc_loadunalign_postupdate(s0, ul0, p, 64u); asc_loadunalign_postupdate(s1, ul0, p, 64u); asc_deintlv(e0, o0, s0, s1);");
          cb.line("vector_load_unalign ul2; asc_loadunalign_pre(ul2, p2);");
          cb.line("asc_loadunalign_postupdate(s2, ul2, p2, 64u); asc_loadunalign_postupdate(s3, ul2, p2, 64u); asc_deintlv(e2, o2, s2, s3);");
        }
        cb.line(comb + "(" + dstVar + ", e0, o0, m64); " + comb + "(" + dstVar + ", " + dstVar + ", e2, m64);");
        cb.close();
      };
      auto emitModeLoop = [&](int alignMode) {
        cb.open("for (int32_t v=0; v<n_vec; ++v)");
        emitHorizRow("h_prev", "ih_d", alignMode);
        cb.open("for (int32_t r=0; r<act_h; ++r)");
        cb.line("int32_t ih1 = r * 2 + 1 + ih_d, ih2 = ih1 + 1;");
        emitHorizRow("h_mid", "ih1", alignMode);
        emitHorizRow("h_bot", "ih2", alignMode);
        cb.line("__ubuf__ float* rp = ub_out + r * out_str + v * 64;");
        cb.line("vector_float a0 = is_first_kd ? h_prev : asc_loadalign(rp);");
        cb.line("if (!is_first_kd) " + comb + "(a0, a0, h_prev, m64);");
        cb.line(comb + "(a0, a0, h_mid, m64); " + comb + "(a0, a0, h_bot, m64);");
        if (!isMax) cb.line("if (is_last_kd) a0 = asc_mul_scalar(a0, " + osInv.str() + ", m64);");
        cb.line("asc_storealign(rp, a0, m64);");
        cb.line("h_prev = h_bot;");
        cb.close(); cb.close();
      };
      cb.open("if (span_h <= 0)");
      cb.open("for (int32_t r=0; r<act_h; ++r)");
      cb.line("__ubuf__ float* ro = ub_out + r * out_str;");
      cb.open("for (int32_t v=0; v<n_vec; ++v)");
      cb.line("vector_float a0 = is_first_kd ? vinit : asc_loadalign(ro + v * 64);");
      if (!isMax) cb.line("if (is_last_kd) a0 = asc_mul_scalar(a0, " + osInv.str() + ", m64);");
      cb.line("asc_storealign(ro + v * 64, a0, m64);");
      cb.close(); cb.close();
      cb.close();
      cb.open("else if ((base_x & 7) == 0)");
      emitModeLoop(0);
      cb.close();
      cb.open("else if (((base_x + 1) & 7) == 0)");
      emitModeLoop(1);
      cb.close();
      cb.open("else");
      emitModeLoop(2);
      cb.close();
      cb.close();
    } else if (isDeintlv2 || isDeintlv4 || isDeintlv2K3P1) {
      cb.open("for (int32_t r=0; r<act_h; ++r)");
      cb.line("__ubuf__ float* ro = ub_out + r * out_str;");
      cb.open("for (int32_t v=0; v<n_vec; ++v)");
      cb.line("vector_float a0 = is_first_kd ? vinit : asc_loadalign(ro + v * 64);");
      cb.open("if (span_h > 0)");
      cb.line("#pragma unroll");
      cb.open("for (int32_t kh=0; kh<" + I(KH) + "; ++kh)");
      cb.line("int32_t ih = r * " + I(SH) + " + kh * " + I(DH) + " + ih_d;");
      cb.open("if (ih >= 0 && ih < span_h)");
      if (isDeintlv2) {
        cb.line("__ubuf__ float* p = ub_in + ih * row_str + base_x + v * 128;");
        cb.line("vector_float e0, o0;");
        cb.line("asc_deintlv(e0, o0, asc_loadalign(p), asc_loadalign(p + 64));");
        cb.line(comb + "(a0, a0, e0, m64); " + comb + "(a0, a0, o0, m64);");
      } else if (isDeintlv4) {
        cb.line("__ubuf__ float* p = ub_in + ih * row_str + base_x + v * 256;");
        cb.line("vector_float e0, o0, e1, o1, q0, q1, q2, q3;");
        cb.line("asc_deintlv(e0, o0, asc_loadalign(p), asc_loadalign(p + 64));");
        cb.line("asc_deintlv(e1, o1, asc_loadalign(p + 128), asc_loadalign(p + 192));");
        cb.line("asc_deintlv(q0, q2, e0, e1); asc_deintlv(q1, q3, o0, o1);");
        cb.line(comb + "(a0, a0, q0, m64); " + comb + "(a0, a0, q1, m64); " + comb + "(a0, a0, q2, m64); " + comb + "(a0, a0, q3, m64);");
      } else {
        cb.line("__ubuf__ float* p = ub_in + ih * row_str + base_x + v * 128;");
        cb.line("vector_float s0, s1, s2, s3, e0, o0, e2, o2;");
        cb.open("if ((reinterpret_cast<uintptr_t>(p) & 31u) == 0u)");
        cb.line("s0 = asc_loadalign(p); s1 = asc_loadalign(p + 64); asc_deintlv(e0, o0, s0, s1);");
        cb.line("__ubuf__ float* p2 = p + 2; vector_load_unalign ul2; asc_loadunalign_pre(ul2, p2);");
        cb.line("asc_loadunalign_postupdate(s2, ul2, p2, 64u); asc_loadunalign_postupdate(s3, ul2, p2, 64u); asc_deintlv(e2, o2, s2, s3);");
        cb.close();
        cb.open("else if ((reinterpret_cast<uintptr_t>(p + 1) & 31u) == 0u)");
        cb.line("s2 = asc_loadalign(p + 1); s3 = asc_loadalign(p + 65); asc_deintlv(o0, e2, s2, s3);");
        cb.line("vector_load_unalign ul0; asc_loadunalign_pre(ul0, p);");
        cb.line("asc_loadunalign_postupdate(s0, ul0, p, 64u); asc_loadunalign_postupdate(s1, ul0, p, 64u); asc_deintlv(e0, o2, s0, s1);");
        cb.close();
        cb.open("else");
        cb.line("__ubuf__ float* p2 = p + 2; vector_load_unalign ul0; asc_loadunalign_pre(ul0, p);");
        cb.line("asc_loadunalign_postupdate(s0, ul0, p, 64u); asc_loadunalign_postupdate(s1, ul0, p, 64u); asc_deintlv(e0, o0, s0, s1);");
        cb.line("vector_load_unalign ul2; asc_loadunalign_pre(ul2, p2);");
        cb.line("asc_loadunalign_postupdate(s2, ul2, p2, 64u); asc_loadunalign_postupdate(s3, ul2, p2, 64u); asc_deintlv(e2, o2, s2, s3);");
        cb.close();
        cb.line(comb + "(a0, a0, e0, m64); " + comb + "(a0, a0, o0, m64); " + comb + "(a0, a0, e2, m64);");
      }
      cb.close(); cb.close(); cb.close();
      if (!isMax) {
        std::ostringstream osInv; osInv << std::setprecision(9) << invKVol << "f";
        cb.line("if (is_last_kd) a0 = asc_mul_scalar(a0, " + osInv.str() + ", m64);");
      }
      cb.line("asc_storealign(ro + v * 64, a0, m64);");
      cb.close(); cb.close(); cb.close();
    } else {
      cb.line("int32_t main_vb = n_vec & ~3;");
      cb.open("for (int32_t r=0; r<act_h; ++r)");
      cb.line("__ubuf__ float* ro = ub_out + r * out_str;");
      cb.open("for (int32_t vb=0; vb<main_vb; vb+=4)");
      cb.line("vector_float a0 = is_first_kd ? vinit : asc_loadalign(ro + vb * 64);");
      cb.line("vector_float a1 = is_first_kd ? vinit : asc_loadalign(ro + (vb + 1) * 64);");
      cb.line("vector_float a2 = is_first_kd ? vinit : asc_loadalign(ro + (vb + 2) * 64);");
      cb.line("vector_float a3 = is_first_kd ? vinit : asc_loadalign(ro + (vb + 3) * 64);");
      cb.open("if (span_h > 0)");
      cb.line("#pragma unroll");
      cb.open("for (int32_t kh=0; kh<" + I(KH) + "; ++kh)");
      cb.line("int32_t ih = r * " + I(SH) + " + kh * " + I(DH) + " + ih_d;");
      cb.open("if (ih >= 0 && ih < span_h)");
      cb.line("__ubuf__ float* ri = ub_in + ih * row_str + base_x + vb * 64;");
      cb.line("#pragma unroll");
      cb.open("for (int32_t kw=0; kw<" + I(KW) + "; ++kw)");
      cb.line("__ubuf__ float* p = ri + kw * " + I(DW) + ";");
      cb.open("if ((reinterpret_cast<uintptr_t>(p) & 31u) == 0u)");
      cb.line(comb + "(a0, a0, asc_loadalign(p), m64);");
      cb.line(comb + "(a1, a1, asc_loadalign(p + 64), m64);");
      cb.line(comb + "(a2, a2, asc_loadalign(p + 128), m64);");
      cb.line(comb + "(a3, a3, asc_loadalign(p + 192), m64);");
      cb.close();
      cb.open("else");
      cb.line("vector_load_unalign ul; asc_loadunalign_pre(ul, p); vector_float xv0, xv1;");
      cb.line("asc_loadunalign_postupdate(xv0, ul, p, 64u); " + comb + "(a0, a0, xv0, m64);");
      cb.line("asc_loadunalign_postupdate(xv1, ul, p, 64u); " + comb + "(a1, a1, xv1, m64);");
      cb.line("asc_loadunalign_postupdate(xv0, ul, p, 64u); " + comb + "(a2, a2, xv0, m64);");
      cb.line("asc_loadunalign_postupdate(xv1, ul, p, 64u); " + comb + "(a3, a3, xv1, m64);");
      cb.close();
      cb.close(); cb.close(); cb.close(); cb.close();
      if (!isMax) {
        std::ostringstream osInv; osInv << std::setprecision(9) << invKVol << "f";
        cb.open("if (is_last_kd)");
        cb.line("float ik = " + osInv.str() + "; a0 = asc_mul_scalar(a0, ik, m64); a1 = asc_mul_scalar(a1, ik, m64); a2 = asc_mul_scalar(a2, ik, m64); a3 = asc_mul_scalar(a3, ik, m64);");
        cb.close();
      }
      cb.line("asc_storealign(ro + vb * 64, a0, m64); asc_storealign(ro + (vb + 1) * 64, a1, m64);");
      cb.line("asc_storealign(ro + (vb + 2) * 64, a2, m64); asc_storealign(ro + (vb + 3) * 64, a3, m64);");
      cb.close();
      cb.open("for (int32_t vb=main_vb; vb<n_vec; ++vb)");
      cb.line("vector_float a0 = is_first_kd ? vinit : asc_loadalign(ro + vb * 64);");
      cb.open("if (span_h > 0)");
      cb.line("#pragma unroll");
      cb.open("for (int32_t kh=0; kh<" + I(KH) + "; ++kh)");
      cb.line("int32_t ih = r * " + I(SH) + " + kh * " + I(DH) + " + ih_d;");
      cb.open("if (ih >= 0 && ih < span_h)");
      cb.line("__ubuf__ float* ri = ub_in + ih * row_str + base_x + vb * 64;");
      cb.line("#pragma unroll");
      cb.open("for (int32_t kw=0; kw<" + I(KW) + "; ++kw)");
      cb.line("__ubuf__ float* p = ri + kw * " + I(DW) + ";");
      cb.open("if ((reinterpret_cast<uintptr_t>(p) & 31u) == 0u)");
      cb.line(comb + "(a0, a0, asc_loadalign(p), m64);");
      cb.close();
      cb.open("else");
      cb.line("vector_load_unalign ul; asc_loadunalign_pre(ul, p); vector_float xv;");
      cb.line("asc_loadunalign_postupdate(xv, ul, p, 64u); " + comb + "(a0, a0, xv, m64);");
      cb.close();
      cb.close(); cb.close(); cb.close(); cb.close();
      if (!isMax) {
        std::ostringstream osInv; osInv << std::setprecision(9) << invKVol << "f";
        cb.line("if (is_last_kd) a0 = asc_mul_scalar(a0, " + osInv.str() + ", m64);");
      }
      cb.line("asc_storealign(ro + vb * 64, a0, m64);");
      cb.close(); cb.close(); cb.close();
    }
    }
  } else {
    cb.open("__simd_vf__ inline void " + fnName + "_pool_vf(__ubuf__ float* ub_out, __ubuf__ float* ub_in, __ubuf__ int32_t* ub_pstep, "
            "int32_t act_h, int32_t n_vec, int32_t ih_d, int32_t span_h, int32_t iw_d, int32_t span_w, "
            "int32_t row_str, int32_t out_str, int32_t zslot, int32_t is_first_kd, int32_t is_last_kd)");
    cb.line("uint32_t c64=64u; vector_bool m64=asc_update_mask_b32(c64);");
    cb.line("vector_int32_t vz=asc_duplicate_scalar(0), vsw=asc_duplicate_scalar(span_w), vzs=asc_duplicate_scalar(zslot);");
    cb.line("vector_int32_t vpstep=asc_loadalign(ub_pstep); vector_float vinit=asc_duplicate_scalar(" + padVal + "); (void)is_last_kd;");
    if (KW <= 8) {
      cb.open("for (int32_t v=0; v<n_vec; ++v)");
      cb.line("vector_int32_t viw_base = asc_add_scalar(vpstep, iw_d + v * " + I(64 * SW) + ", m64);");
      for (int64_t kw = 0; kw < KW; ++kw) {
        cb.line("vector_int32_t viw_" + I(kw) + " = asc_add_scalar(viw_base, " + I(kw * DW) + ", m64);");
        cb.line("vector_bool mok_" + I(kw) + " = asc_and(asc_ge(viw_" + I(kw) + ", vz, m64), asc_lt(viw_" + I(kw) + ", vsw, m64), m64);");
      }
      cb.open("for (int32_t r=0; r<act_h; ++r)");
      cb.line("__ubuf__ float* ro = ub_out + r * out_str;");
      cb.line("vector_float acc = is_first_kd ? vinit : asc_loadalign(ro + v * 64);");
      cb.open("if (span_h > 0)");
      cb.open("for (int32_t kh=0; kh<" + I(KH) + "; ++kh)");
      cb.line("int32_t ih = r * " + I(SH) + " + kh * " + I(DH) + " + ih_d;");
      cb.open("if (ih >= 0 && ih < span_h)");
      cb.line("int32_t roff = ih * row_str;");
      for (int64_t kw = 0; kw < KW; ++kw) {
        cb.line("{ vector_int32_t vidx = asc_select(asc_add_scalar(viw_" + I(kw) + ", roff, m64), vzs, mok_" + I(kw) + ");");
        cb.line(comb + "(acc, acc, asc_gather(ub_in, reinterpret_cast<vector_uint32_t>(vidx), m64), m64); }");
      }
      cb.close(); cb.close(); cb.close();
      if (!isMax) {
        std::ostringstream osInv; osInv << std::setprecision(9) << invKVol << "f";
        cb.line("if (is_last_kd) acc = asc_mul_scalar(acc, " + osInv.str() + ", m64);");
      }
      cb.line("asc_storealign(ro + v * 64, acc, m64);");
      cb.close(); cb.close(); cb.close();
    } else {
      cb.open("for (int32_t r=0; r<act_h; ++r)");
      cb.line("__ubuf__ float* ro = ub_out + r * out_str;");
      cb.open("for (int32_t v=0; v<n_vec; ++v)");
      cb.line("vector_float acc = is_first_kd ? vinit : asc_loadalign(ro + v * 64);");
      cb.open("if (span_h > 0)");
      cb.line("vector_int32_t viw_base = asc_add_scalar(vpstep, iw_d + v * " + I(64 * SW) + ", m64);");
      cb.open("for (int32_t kh=0; kh<" + I(KH) + "; ++kh)");
      cb.line("int32_t ih = r * " + I(SH) + " + kh * " + I(DH) + " + ih_d;");
      cb.open("if (ih >= 0 && ih < span_h)");
      cb.line("int32_t roff = ih * row_str;");
      cb.open("for (int32_t kw=0; kw<" + I(KW) + "; ++kw)");
      cb.line("vector_int32_t viw = asc_add_scalar(viw_base, kw * " + I(DW) + ", m64);");
      cb.line("vector_bool mok = asc_and(asc_ge(viw, vz, m64), asc_lt(viw, vsw, m64), m64);");
      cb.line("vector_int32_t vidx = asc_select(asc_add_scalar(viw, roff, m64), vzs, mok);");
      cb.line("vector_float xv = asc_gather(ub_in, reinterpret_cast<vector_uint32_t>(vidx), m64);");
      cb.line(comb + "(acc, acc, xv, m64);");
      cb.close(); cb.close(); cb.close(); cb.close();
      if (!isMax) {
        std::ostringstream osInv; osInv << std::setprecision(9) << invKVol << "f";
        cb.line("if (is_last_kd) acc = asc_mul_scalar(acc, " + osInv.str() + ", m64);");
      }
      cb.line("asc_storealign(ro + v * 64, acc, m64);");
      cb.close(); cb.close(); cb.close();
    }
  }

  // Signature: buf_0=X, buf_1=Y, arg_0=TOTAL_OUT, arg_1=D_IN, arg_2=H_IN, arg_3=W_IN, arg_4=D_OUT, arg_5=H_OUT, arg_6=W_OUT
  cb.open(buildConvSig("__vector__", fnName, params));
  cb.line("asc_init(); constexpr int32_t TH=" + I(th) + ", TW=" + I(tw) + ", KD=" + I(KD) + ", KH=" + I(KH) + ", KW=" + I(KW) +
          ", SD=" + I(SD) + ", SH=" + I(SH) + ", SW=" + I(SW) + ", PD=" + I(PD) + ", PH=" + I(PH) + ", PW=" + I(PW) + ", DD=" + I(DD) + ", DH=" + I(DH) + ", DW=" + I(DW) + ";");
  cb.line("constexpr uint32_t kInSlotB=" + I(inSlotB) + "u, kOutBase=" + I(outBase) + "u, kOutSlotB=" + I(outSlotB) + "u, kPStepOff=" + I(pStepOff) + "u;");
  cb.line("int32_t D_in=arg_1, H_in=arg_2, W_in=arg_3, D_out=arg_4, H_out=arg_5, W_out=arg_6;");
  if (!is1D) {
    cb.line("int32_t out_str = (W_out <= TW) ? ((W_out + 63) & ~63) : TW; if (out_str < 64) out_str = 64;");
    cb.line("int32_t eff_th = TH;");
    cb.open("if (out_str < TW)");
    cb.line("int32_t max_th_out = static_cast<int32_t>(kOutSlotB / static_cast<uint32_t>(out_str * 4));");
    cb.line("int32_t row_str_est = (((PW + 7) & ~7) + 8 + out_str * SW + " + I(isDeintlv2K3P1 ? 16 : (KW > SW ? 64 : (KW - 1) * DW)) + " + 16 + 7) & ~7;");
    cb.line("int32_t max_in_rows = static_cast<int32_t>((kInSlotB - 512u) / static_cast<uint32_t>(row_str_est * 4));");
    cb.line("int32_t max_th_in = (max_in_rows >= (KH - 1) * DH + 1) ? (((max_in_rows - (KH - 1) * DH - 1) / SH) + 1) : 1;");
    cb.line("int32_t cand = (max_th_out < max_th_in) ? max_th_out : max_th_in; if (cand > 32) cand = 32;");
    cb.line("if (cand > eff_th) eff_th = cand;");
    cb.close();
  } else {
    cb.line("int32_t out_str = TW, eff_th = TH;");
  }
  cb.line("int32_t NC_tot=arg_0/(D_out*H_out*W_out), th_cnt=(H_out+eff_th-1)/eff_th, tw_cnt=(W_out+TW-1)/TW;");
  cb.line("int32_t sp_tiles=D_out*th_cnt*tw_cnt, total_tiles=NC_tot*sp_tiles;");
  cb.line("int32_t bid=static_cast<int32_t>(block_idx), grid=static_cast<int32_t>(block_num);");
  cb.line("int32_t base_t=total_tiles/grid, rem_t=total_tiles%grid, t_beg=bid*base_t+((bid<rem_t)?bid:rem_t), t_end=t_beg+base_t+((bid<rem_t)?1:0);");
  if (!usePaddedUb) {
    cb.line("constexpr int32_t kZeroSlot=(kInSlotB/4)-8;");
    cb.line("__ubuf__ int32_t* ub_pstep=(__ubuf__ int32_t*)kPStepOff; for (int32_t i=0;i<64;++i) ub_pstep[i]=i*SW;");
    cb.line("((__ubuf__ float*)0)[kZeroSlot]=" + padVal + "; ((__ubuf__ float*)kInSlotB)[kZeroSlot]=" + padVal + ";");
    cb.line("asc_dcci_entire_ub();");
    emitPipeSync(cb, "PIPE_S", "PIPE_V", "5");
  } else if (!usePow2Tree) {
    cb.line("asc_vf_call<" + fnName + "_pad_vf>((__ubuf__ float*)0, " + I((2 * inSlotB) / 256) + ");");
    emitPipeSync(cb, "PIPE_V", "PIPE_MTE2", "4");
  }
  cb.line("asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(0)); asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(1));");
  cb.line("asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(2)); asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(3));");

  std::string xL2Mode = (KD > SD) ? "asc_load_l2_cache_mode::NORMAL_LAST_VICTIM" : "asc_load_l2_cache_mode::NOTALLOC_KEEP";
  cb.line("int32_t s_nc[2], s_od[2], s_oh0[2], s_ow0[2], s_acth[2], s_actw[2], s_nvec[2], s_ihd[2], s_spanh[2], s_bx[2], s_rstr[2], s_iwd[2], s_spanw[2], s_dstoff[2], s_lpad[2], s_rpad[2];");
  cb.line("int32_t prev_rstr[2]={-1,-1}, prev_dstoff[2]={-1,-1}, prev_spanw[2]={-1,-1}; uint8_t s_needfix[2]={0,0}; (void)prev_rstr; (void)prev_dstoff; (void)prev_spanw;");
  cb.line("int32_t n_tiles = t_end - t_beg, n_steps = n_tiles * KD;");
  cb.open("for (int32_t step=0; step<=n_steps; ++step)");
  cb.open("if (step < n_steps)");
  cb.line("uint8_t sl = static_cast<uint8_t>(step & 1); int32_t t_rel = step / KD, kd = step % KD, tid = t_beg + t_rel;");
  cb.line("int32_t tw=tid%tw_cnt, r1=tid/tw_cnt, th_i=r1%th_cnt, r2=r1/th_cnt, od=r2%D_out, nc=r2/D_out;");
  cb.line("int32_t oh0=th_i*eff_th, ow0=tw*TW, act_h=(H_out-oh0<eff_th)?(H_out-oh0):eff_th, act_w=(W_out-ow0<TW)?(W_out-ow0):TW, n_vec=(act_w+63)/64;");
  cb.line("int32_t id_=od*SD-PD+kd*DD; bool d_ok=(id_>=0 && id_<D_in);");
  cb.line("int32_t ih_rlo=oh0*SH-PH, ih_rhi=(oh0+act_h-1)*SH-PH+(KH-1)*DH+1;");
  cb.line("int32_t ih_clo=(ih_rlo<0)?0:ih_rlo, ih_chi=(ih_rhi>H_in)?H_in:ih_rhi, span_h=(d_ok && ih_chi>ih_clo)?(ih_chi-ih_clo):0;");
  cb.line("int32_t iw_rlo=ow0*SW-PW, iw_rhi=(ow0+act_w-1)*SW-PW+(KW-1)*DW+1;");
  cb.line("int32_t iw_clo=(iw_rlo<0)?0:iw_rlo, iw_chi=(iw_rhi>W_in)?W_in:iw_rhi, span_w=(d_ok && iw_chi>iw_clo)?(iw_chi-iw_clo):0;");
  cb.line("__ubuf__ float* ub_in=(__ubuf__ float*)(static_cast<uintptr_t>(static_cast<uint32_t>(sl)*kInSlotB));");
  cb.line("asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(sl));");
  if (usePaddedUb) {
    cb.line("int32_t left_pad=(iw_rlo<0)?(-iw_rlo):0, right_pad=(iw_rhi>W_in)?(iw_rhi-W_in):0;");
    if (fastUnalign) {
      cb.line("int32_t al_shift=(left_pad==0 && iw_clo>0 && span_w>0)?(iw_clo&7):0;");
      cb.line("iw_clo-=al_shift; span_w+=al_shift;");
      cb.line("int32_t dst_off=(left_pad+7)&~7, base_x=dst_off-left_pad+al_shift;");
    } else {
      cb.line("int32_t dst_off=(left_pad+7)&~7, base_x=dst_off-left_pad;");
    }
    cb.line("bool full_row=" + std::string(fastUnalign ? "(left_pad==0)&&(right_pad==0)&&(iw_clo==0)&&(span_w==W_in)&&((W_in&7)==0);" : "false;"));
    std::string minWExpr = usePow2Tree
        ? ("(n_vec*64+" + I(KW) + ")")
        : (fastUnalign ? "(act_w+(KW-1)*DW)" : ("(n_vec*" + I(64 * SW) + std::string(isDeintlv2K3P1 ? "+16" : (KW > SW ? "+64" : "")) + ")"));
    cb.line("int32_t row_str=full_row ? W_in : ((base_x+" + minWExpr + "+7)&~7);");
    cb.line("bool layout_clean = false;");
    if (!usePow2Tree) {
      cb.open("if (span_h > 0 && span_w > 0)");
      cb.open("if (prev_rstr[sl] == -1)");
      cb.line("prev_rstr[sl]=row_str; prev_dstoff[sl]=dst_off; prev_spanw[sl]=span_w; layout_clean=((span_w&7)==0);");
      cb.close(); cb.open("else if (prev_rstr[sl]==row_str && prev_dstoff[sl]==dst_off && prev_spanw[sl]==span_w)");
      cb.line("layout_clean=((span_w&7)==0);");
      cb.close(); cb.open("else");
      cb.line("prev_rstr[sl]=-2;");
      cb.close(); cb.close();
    }
    cb.open("if (span_h>0 && span_w>0)");
    cb.line("if (full_row) asc_copy_gm2ub_align((__ubuf__ uint8_t*)ub_in,(__gm__ uint8_t*)(buf_0+((static_cast<int64_t>(nc)*D_in+id_)*H_in+ih_clo)*W_in),1,static_cast<uint32_t>(span_h*W_in*4),0,0,false," + xL2Mode + ",0,0);");
    cb.line("else asc_copy_gm2ub_align((__ubuf__ uint8_t*)(ub_in+dst_off),(__gm__ uint8_t*)(buf_0+((static_cast<int64_t>(nc)*D_in+id_)*H_in+ih_clo)*W_in+iw_clo),static_cast<uint32_t>(span_h),static_cast<uint32_t>(span_w*4),0,0,false," + xL2Mode + ",static_cast<uint64_t>(W_in)*4,static_cast<uint32_t>(row_str*4));");
    cb.close();
    cb.line("s_bx[sl]=base_x; s_rstr[sl]=row_str; s_spanw[sl]=span_w; s_dstoff[sl]=dst_off; s_lpad[sl]=left_pad; s_rpad[sl]=right_pad; s_needfix[sl]=((left_pad>0||right_pad>0)&&!layout_clean)?1:0;");
  } else {
    cb.line("int32_t row_str=(span_w+7)&~7; if (row_str<8) row_str=8;");
    cb.line("if (span_h>0 && span_w>0) asc_copy_gm2ub_align((__ubuf__ uint8_t*)ub_in,(__gm__ uint8_t*)(buf_0+((static_cast<int64_t>(nc)*D_in+id_)*H_in+ih_clo)*W_in+iw_clo),static_cast<uint32_t>(span_h),static_cast<uint32_t>(span_w*4),0,0,false," + xL2Mode + ",static_cast<uint64_t>(W_in)*4,static_cast<uint32_t>(row_str*4));");
    cb.line("s_bx[sl]=0; s_rstr[sl]=row_str; s_iwd[sl]=iw_rlo-iw_clo; s_spanw[sl]=span_w; s_dstoff[sl]=0; s_lpad[sl]=0; s_rpad[sl]=0; s_needfix[sl]=0;");
  }
  cb.line("asc_sync_notify(PIPE_MTE2,PIPE_V,static_cast<event_t>(sl));");
  cb.line("s_nc[sl]=nc; s_od[sl]=od; s_oh0[sl]=oh0; s_ow0[sl]=ow0;");
  cb.line("s_acth[sl]=act_h; s_actw[sl]=act_w; s_nvec[sl]=n_vec; s_ihd[sl]=ih_rlo-ih_clo; s_spanh[sl]=span_h;");
  cb.close();

  cb.open("if (step > 0)");
  cb.line("int32_t pstep=step-1, pt_rel=pstep/KD, pkd=pstep%KD;");
  cb.line("uint8_t sl = static_cast<uint8_t>(pstep & 1), osl = static_cast<uint8_t>(pt_rel & 1);");
  cb.line("__ubuf__ float* ub_in=(__ubuf__ float*)(static_cast<uintptr_t>(static_cast<uint32_t>(sl)*kInSlotB));");
  cb.line("__ubuf__ float* ub_out=(__ubuf__ float*)(static_cast<uintptr_t>(kOutBase+static_cast<uint32_t>(osl)*kOutSlotB));");
  cb.line("asc_sync_wait(PIPE_MTE2,PIPE_V,static_cast<event_t>(sl));");
  if (usePaddedUb) {
    cb.line("if (s_needfix[sl] && s_spanh[sl] > 0) asc_vf_call<" + fnName + "_fix_pad_vf>(ub_in, s_spanh[sl], s_rstr[sl], s_dstoff[sl], s_spanw[sl], s_lpad[sl], s_rpad[sl]);");
  }
  cb.line("if (pkd == 0) asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(2+osl));");
  if (usePow2Tree) {
    cb.line("asc_vf_call<" + fnName + "_pool_vf>(ub_out,ub_in,s_actw[sl],s_nvec[sl],s_bx[sl]);");
  } else if (usePaddedUb) {
    cb.line("asc_vf_call<" + fnName + "_pool_vf>(ub_out,ub_in,s_acth[sl],s_nvec[sl],s_ihd[sl],s_spanh[sl],s_bx[sl],s_rstr[sl],out_str,(pkd==0)?1:0,(pkd+1==KD)?1:0);");
  } else {
    cb.line("asc_vf_call<" + fnName + "_pool_vf>(ub_out,ub_in,ub_pstep,s_acth[sl],s_nvec[sl],s_ihd[sl],s_spanh[sl],s_iwd[sl],s_spanw[sl],s_rstr[sl],out_str,kZeroSlot,(pkd==0)?1:0,(pkd+1==KD)?1:0);");
  }
  cb.line("asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(sl));");
  cb.open("if (pkd + 1 == KD)");
  cb.line("asc_sync_notify(PIPE_V,PIPE_MTE3,static_cast<event_t>(2+osl));");
  cb.line("asc_sync_wait(PIPE_V,PIPE_MTE3,static_cast<event_t>(2+osl));");
  cb.line("if (s_ow0[sl]==0 && s_actw[sl]==W_out && W_out==out_str) asc_copy_ub2gm_align((__gm__ uint8_t*)(buf_1+((static_cast<int64_t>(s_nc[sl])*D_out+s_od[sl])*H_out+s_oh0[sl])*W_out),(__ubuf__ uint8_t*)ub_out,1,static_cast<uint32_t>(s_acth[sl]*W_out*4),asc_store_l2_cache_mode::NOTALLOC_CLEAN,0,0);");
  cb.line("else asc_copy_ub2gm_align((__gm__ uint8_t*)(buf_1+((static_cast<int64_t>(s_nc[sl])*D_out+s_od[sl])*H_out+s_oh0[sl])*W_out+s_ow0[sl]),(__ubuf__ uint8_t*)ub_out,static_cast<uint32_t>(s_acth[sl]),static_cast<uint32_t>(s_actw[sl]*4),asc_store_l2_cache_mode::NOTALLOC_CLEAN,static_cast<uint64_t>(W_out)*4,static_cast<uint32_t>(out_str*4));");
  cb.line("asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(2+osl));");
  cb.close();
  cb.close();
  cb.close();
  cb.line("asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(2)); asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(3));");
  cb.line("asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(0)); asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(1));");
  cb.close();

  std::string poolBranch = isDeintlv2 ? "emit_simd_pool_nd_deintlv2"
      : isDeintlv4 ? "emit_simd_pool_nd_deintlv4"
      : isDeintlv2K3P1 ? "emit_simd_pool_nd_deintlv2_k3p1"
      : fastUnalign ? "emit_simd_pool_nd_unalign" : "emit_simd_pool_nd_gather";
  JsonObj meta;
  meta.str("entry_name", fnName).str("arch", "dav-3510").str("core_kind", "vector")
      .str("skeleton", "PureVector").str("vector_mode", "simd").str("dtype", dtype)
      .i64("used_ub_bytes", totalUb).i64("ub_ceiling_bytes", kUbSimdCeilingBytes)
      .i64("dyn_ubuf_size", 0).i64("default_block_dim", kNumAivCores);
  EmitterResult r;
  r.ok = true; r.asc_source = cb.str(); r.meta_json = meta.finish();
  r.op_family = "pool"; r.backend_path = "asc950_pool_nd_simd";
  r.decision_branch = poolBranch;
  r.reason = "emitted M11 vectorized 64-lane SimdVF 1D/2D/3D Max/AvgPool (asc_loadunalign/gather + double-buffer)";
  r.features_json = "{\"regime\":\"simd_pool_nd\",\"pool_kind\":\"" + poolKind + "\",\"kd\":" + I(KD) + ",\"kh\":" + I(KH) + ",\"kw\":" + I(KW) + "}";
  return r;
}

} // namespace

EmitterResult emitAscConvKernel(func::FuncOp fn, DictionaryAttr rplan, DictionaryAttr cplan,
                                DictionaryAttr convPlan) {
  auto params = collectParams(fn);
  std::string regime = getStr(convPlan, "regime", "universal_conv_nd_pre_dot").str();
  std::string layout = getStr(convPlan, "layout", "nchw").str();
  int64_t KH = getI64(convPlan, "kh", 3), KW = getI64(convPlan, "kw", 3), Ci = getI64(convPlan, "ci", 64);
  int64_t OH = getI64(convPlan, "oh", 28), OW = getI64(convPlan, "ow", 28);

  if (regime == "direct_1x1_gemm" && layout == "nchw")
    return emitDirect1x1Conv(fn, rplan, cplan, convPlan, params);
  if (regime == "winograd_f2x2_3x3" && layout == "nchw")
    return emitWinogradF2x2Conv3x3(fn, rplan, cplan, convPlan, params);
  if (regime == "pre_dot_ub_7x7_s2")
    return emitPreDot7x7S2(fn, rplan, cplan, convPlan, params);
  if ((regime == "pre_dot_ub_3x3_k144" || regime == "pre_dot_ub_3x3_bn224") &&
      layout == "nchw" && KH == 3 && KW == 3 && (Ci % 16 == 0) && (OH * OW % 112 == 0))
    return emitPreDot3x3K144(fn, rplan, cplan, convPlan, params);
  if (regime == "universal_conv_nd_pre_dot" && layout == "nchw")
    return emitUniversalConvNd(fn, rplan, cplan, convPlan, params);
  if (regime == "simd_depthwise_conv2d")
    return emitSimdDepthwiseConv2d(fn, rplan, cplan, convPlan, params);
  if (regime == "simd_pool_nd")
    return emitSimdPoolNd(fn, rplan, cplan, convPlan, params);

  EmitterResult none;
  none.ok = false;
  return none;
}

} // namespace tenon::ascend950
