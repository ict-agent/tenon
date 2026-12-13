#include "AscVectorEmitter.hpp"
#include "AscSinkhornEmitter.hpp"
#include "tenon-ascend950/Ascend950Passes.h"
#include "tenon-ascend950/PassTelemetry.h"
#include "tenon-mlir/Dialects/TenonHL/TenonHLOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include <algorithm>
#include <array>
#include <functional>
#include <limits>
#include <set>
#include <sstream>
#include <string>

using namespace mlir;
using namespace mlir::tenon::hl;
using namespace mlir::tenon::ascend950;

namespace tenon::ascend950 {
namespace {
std::string I(int64_t v) { return std::to_string(v); }

struct BufferBinding {
  Value mlirVal; std::string name, cType; int64_t elemBytes = 4;
  bool isInput = false, isOutput = false, isRowScalarIn = false, isRowScalarOut = false, isRowConstVec = false;
};
struct ScalarBinding { Value mlirVal; std::string name, cType; };

std::string rawParamDecl(const std::pair<BlockArgument, std::string> &p) {
  Type ty = p.first.getType();
  return (isa<MemRefType>(ty) ? ("__gm__ " + mlirElemToAscType(ty) + "* ") : (ty.isF32() ? "float " : (ty.isInteger(64) ? "int64_t " : "int32_t "))) + p.second;
}
void collectRawParams(func::FuncOp fn, llvm::SmallVectorImpl<std::pair<BlockArgument, std::string>> &all, llvm::DenseMap<Value, std::string> &an, llvm::DenseMap<Value, std::string> &bt, int &sIdx) {
  int bIdx = 0;
  for (BlockArgument arg : fn.getArguments()) {
    Type ty = arg.getType(); std::string nm = isa<MemRefType>(ty) ? ("buf_" + I(bIdx++)) : ("arg_" + I(sIdx++));
    all.push_back({arg, nm}); an[arg] = nm; if (isa<MemRefType>(ty)) bt[arg] = mlirElemToAscType(ty);
  }
}
std::string buildRawEntrySig(const std::string &fnName, const llvm::SmallVectorImpl<std::pair<BlockArgument, std::string>> &params) {
  std::ostringstream os; os << "extern \"C\" __global__ __vector__ void " << fnName << "(";
  for (size_t i = 0; i < params.size(); ++i) os << (i ? ", " : "") << rawParamDecl(params[i]);
  return os.str() + ")";
}
void emitRawSimtLaunch(AscCodeBuilder &cb, const std::string &fnName, const std::string &vfName, int64_t simtT, const llvm::SmallVectorImpl<std::pair<BlockArgument, std::string>> &all) {
  std::ostringstream call; call << "asc_vf_call<" << vfName << ">(cce::dim3(" << simtT << "),";
  for (const auto &p : all) call << p.second << ",";
  cb.open(buildRawEntrySig(fnName, all)); cb.line("asc_init(); " + call.str() + "static_cast<int32_t>(block_idx),static_cast<int32_t>(block_num));"); cb.close();
}
void emitDbSync(AscCodeBuilder &cb, int64_t stages, bool decDB, bool isInit) {
  for (int64_t s = 0; s < stages; ++s)
    cb.line(decDB ? (isInit ? ("asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(" + I(s) + ")); asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(" + I(s) + "));")
                            : ("asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(" + I(s) + ")); asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(" + I(s) + "));"))
                  : (std::string(isInit ? "asc_sync_notify" : "asc_sync_wait") + "(PIPE_MTE3,PIPE_MTE2,static_cast<event_t>(" + I(s) + "));"));
}

EmitterResult finishVec(AscCodeBuilder &cb, const std::string &fnName, const std::string &vmode, const std::string &pat,
                        int64_t stages, int64_t tileE, int64_t rowE, int64_t rowsT, int64_t ubB, int64_t ubCeil,
                        int64_t dynUb, int64_t simtT, int64_t vw, int64_t l2S, const std::string &fam,
                        const std::string &path, const std::string &br, const std::string &rsn, const std::string &feat) {
  JsonObj meta;
  meta.str("entry_name", fnName).str("arch", "dav-3510").str("core_kind", "vector").str("vector_mode", vmode)
      .str("pattern_kind", pat).i64("stages", stages).i64("tile_elems", tileE).i64("row_elems", rowE)
      .i64("rows_per_tile", rowsT).i64("used_ub_bytes", ubB).i64("ub_ceiling_bytes", ubCeil).i64("dyn_ubuf_size", dynUb)
      .i64("simt_threads", simtT).i64("default_block_dim", kNumAivCores).i64("vec_width", vw).i64("l2_store_mode", l2S);
  EmitterResult r; r.ok = true; r.asc_source = cb.str(); r.meta_json = meta.finish(); r.op_family = fam;
  r.backend_path = path; r.decision_branch = br; r.reason = rsn; r.features_json = feat;
  return r;
}

bool collectBindings(func::FuncOp fn, llvm::SmallVectorImpl<BufferBinding> &bufs, llvm::SmallVectorImpl<ScalarBinding> &scalars) {
  llvm::DenseMap<Value, size_t> argToBuf; int bIdx = 0, sIdx = 0;
  for (BlockArgument arg : fn.getArguments()) {
    Type ty = arg.getType();
    if (isa<MemRefType, RankedTensorType>(ty)) {
      argToBuf[arg] = bufs.size();
      bufs.push_back({arg, "buf_" + I(bIdx++), mlirElemToAscType(ty), mlirElemBytes(ty), isa<RankedTensorType>(ty), false});
    } else if (ty.isF32() || ty.isInteger(32) || ty.isInteger(64) || ty.isIndex()) {
      scalars.push_back({arg, "arg_" + I(sIdx++), ty.isF32() ? "float" : (ty.isInteger(64) ? "int64_t" : "int32_t")});
    }
  }
  bool sawLS = false;
  fn.walk([&](Operation *op) {
    if (auto ld = dyn_cast<LoadOp>(op)) { sawLS = true; if (auto it = argToBuf.find(ld.getBase()); it != argToBuf.end()) bufs[it->second].isInput = true; }
    else if (auto st = dyn_cast<StoreOp>(op)) { sawLS = true; if (auto it = argToBuf.find(st.getBase()); it != argToBuf.end()) bufs[it->second].isOutput = true; }
  });
  if (!sawLS && !bufs.empty() && fn.getResultTypes().empty()) { for (size_t i = 0; i + 1 < bufs.size(); ++i) bufs[i].isInput = true; bufs.back().isOutput = true; }
  for (size_t i = 0; i < fn.getResultTypes().size(); ++i)
    if (Type rt = fn.getResultTypes()[i]; isa<RankedTensorType>(rt)) bufs.push_back({Value(), "out_" + I(i), mlirElemToAscType(rt), mlirElemBytes(rt), false, true});
  return !bufs.empty();
}

const char *cmpFPredToC(arith::CmpFPredicate p) {
  using P = arith::CmpFPredicate;
  return (p == P::OGE || p == P::UGE) ? ">=" : (p == P::OLT || p == P::ULT) ? "<" : (p == P::OLE || p == P::ULE) ? "<=" : (p == P::OEQ || p == P::UEQ) ? "==" : (p == P::ONE || p == P::UNE) ? "!=" : ">";
}
const char *cmpIPredToC(arith::CmpIPredicate p) {
  using P = arith::CmpIPredicate;
  return (p == P::sgt || p == P::ugt) ? ">" : (p == P::sge || p == P::uge) ? ">=" : (p == P::sle || p == P::ule) ? "<=" : (p == P::eq) ? "==" : (p == P::ne) ? "!=" : "<";
}
const char *cmpFPredToSimd(arith::CmpFPredicate p) {
  using P = arith::CmpFPredicate;
  return (p == P::OGE || p == P::UGE) ? "asc_ge" : (p == P::OLT || p == P::ULT) ? "asc_lt" : (p == P::OLE || p == P::ULE) ? "asc_le" : (p == P::OEQ || p == P::UEQ) ? "asc_eq" : (p == P::ONE || p == P::UNE) ? "asc_ne" : "asc_gt";
}
bool isElemF32(Type t) { if (auto sh = dyn_cast<ShapedType>(t)) t = sh.getElementType(); return t.isF32() || t.isBF16() || t.isF16(); }

struct SimtBufMeta {
  llvm::DenseMap<Value, std::string> names, types;
  llvm::DenseMap<Value, bool> rowScalIn, rowConstVec;
};

void emitSimtScalarOp(Operation *op, const SimtBufMeta &bm, llvm::DenseMap<Value, std::string> &valMap, AscCodeBuilder &cb, int &tmpId,
                      const std::string &idxExpr, const std::string &colExpr = "c", const std::string &rowExpr = "r", bool skipTensor = false) {
  if (skipTensor && op->getNumResults() == 1 && isa<RankedTensorType>(op->getResult(0).getType())) return;
  auto get = [&](Value v) -> std::string { auto it = valMap.find(v); return it != valMap.end() ? it->second : "0.0f"; };
  auto bind = [&](Value res, const std::string &ty, const std::string &expr) {
    std::string var("v"); var += I(tmpId++); cb.line(ty + " " + var + " = " + expr + ";"); valMap[res] = var;
  };
  auto isI64 = [](Type t) { if (auto sh = dyn_cast<ShapedType>(t)) t = sh.getElementType(); return t.isInteger(64); };
  auto binI = [&](const char *s) {
    std::string ty = isI64(op->getResult(0).getType()) ? "int64_t" : "int32_t";
    bind(op->getResult(0), ty, "static_cast<" + ty + ">(" + get(op->getOperand(0)) + ")" + s + "static_cast<" + ty + ">(" + get(op->getOperand(1)) + ")");
  };
  auto binF = [&](const char *s) { bind(op->getResult(0), "float", get(op->getOperand(0)) + s + get(op->getOperand(1))); };
  auto call1 = [&](const char *f) { bind(op->getResult(0), "float", std::string(f) + "(" + get(op->getOperand(0)) + ")"); };
  auto call2 = [&](const char *f) { bind(op->getResult(0), "float", std::string(f) + "(" + get(op->getOperand(0)) + "," + get(op->getOperand(1)) + ")"); };

  if (auto cst = dyn_cast<arith::ConstantOp>(op)) {
    if (auto fa = dyn_cast<FloatAttr>(cst.getValue())) valMap[cst.getResult()] = fmtFloat(fa.getValueAsDouble());
    else if (auto ia = dyn_cast<IntegerAttr>(cst.getValue())) valMap[cst.getResult()] = I(ia.getInt());
  } else if (isa<ProgramIdOp>(op)) valMap[op->getResult(0)] = "0";
  else if (isa<ArangeOp>(op) || op->getName().getStringRef() == "tenon_hl.iota") valMap[op->getResult(0)] = colExpr;
  else if (isa<SplatOp, BroadcastOp, ExpandDimsOp, arith::TruncFOp>(op)) valMap[op->getResult(0)] = get(op->getOperand(0));
  else if (auto ic = dyn_cast<arith::IndexCastOp>(op)) valMap[ic.getResult()] = "static_cast<int32_t>(" + get(ic.getIn()) + ")";
  else if (auto o = dyn_cast<arith::ExtFOp>(op)) valMap[o.getResult()] = "static_cast<float>(" + get(o.getIn()) + ")";
  else if (auto o = dyn_cast<arith::ExtSIOp>(op)) bind(o.getResult(), "int64_t", "static_cast<int64_t>(" + get(o.getIn()) + ")");
  else if (auto o = dyn_cast<arith::TruncIOp>(op)) bind(o.getResult(), "int32_t", "static_cast<int32_t>(" + get(o.getIn()) + ")");
  else if (auto o = dyn_cast<arith::SIToFPOp>(op)) bind(o.getResult(), "float", "static_cast<float>(" + get(o.getIn()) + ")");
  else if (auto o = dyn_cast<arith::UIToFPOp>(op)) bind(o.getResult(), "float", "static_cast<float>(static_cast<uint32_t>(" + get(o.getIn()) + "))");
  else if (auto ld = dyn_cast<LoadOp>(op)) {
    if (auto it = bm.names.find(ld.getBase()); it != bm.names.end()) {
      bool isScal = !isa<RankedTensorType>(ld.getResult().getType());
      std::string bt = bm.types.count(ld.getBase()) ? bm.types.lookup(ld.getBase()) : "float";
      if (isScal && bm.rowScalIn.lookup(ld.getBase())) bind(ld.getResult(), bt, "ub_" + it->second + "[" + rowExpr + "]");
      else if (isScal) {
        std::string g("g"); g += I(tmpId++);
        cb.line("int32_t " + g + "=static_cast<int32_t>(" + get(ld.getOffset()) + ");");
        bind(ld.getResult(), isElemF32(ld.getResult().getType()) ? "float" : bt, "(" + g + ">=0&&" + g + "<row_elems)?static_cast<" + (isElemF32(ld.getResult().getType()) ? "float" : bt) + ">(ub_" + it->second + "[r_off+" + g + "]):0");
      } else {
        std::string vIdx = bm.rowConstVec.lookup(ld.getBase()) ? colExpr : idxExpr;
        bind(ld.getResult(), "float", "static_cast<float>(ub_" + it->second + "[" + vIdx + "])");
      }
    }
  } else if (auto st = dyn_cast<StoreOp>(op)) {
    if (auto it = bm.names.find(st.getBase()); it != bm.names.end())
      cb.line("ub_" + it->second + "[" + idxExpr + "] = static_cast<" + (bm.types.count(st.getBase()) ? bm.types.lookup(st.getBase()) : "float") + ">(" + get(st.getValue()) + ");");
  } else if (isa<arith::AddIOp>(op)) binI("+"); else if (isa<arith::SubIOp>(op)) binI("-"); else if (isa<arith::MulIOp>(op)) binI("*");
  else if (isa<arith::DivSIOp>(op)) binI("/"); else if (isa<arith::RemSIOp>(op)) binI("%");
  else if (isa<arith::AndIOp>(op)) bind(op->getResult(0), "bool", "(" + get(op->getOperand(0)) + ")&&(" + get(op->getOperand(1)) + ")");
  else if (isa<arith::OrIOp>(op)) bind(op->getResult(0), "bool", "(" + get(op->getOperand(0)) + ")||(" + get(op->getOperand(1)) + ")");
  else if (auto o = dyn_cast<arith::CmpIOp>(op)) {
    std::string ct = isI64(o.getLhs().getType()) ? "int64_t" : "int32_t";
    bind(o.getResult(), "bool", "(static_cast<" + ct + ">(" + get(o.getLhs()) + ")" + cmpIPredToC(o.getPredicate()) + "static_cast<" + ct + ">(" + get(o.getRhs()) + "))");
  } else if (isa<arith::AddFOp>(op)) binF("+"); else if (isa<arith::SubFOp>(op)) binF("-"); else if (isa<arith::MulFOp>(op)) binF("*"); else if (isa<arith::DivFOp>(op)) binF("/");
  else if (isa<arith::NegFOp>(op)) bind(op->getResult(0), "float", "-(" + get(op->getOperand(0)) + ")");
  else if (isa<arith::MaximumFOp>(op)) call2("fmaxf"); else if (isa<arith::MinimumFOp>(op)) call2("fminf");
  else if (auto o = dyn_cast<arith::CmpFOp>(op)) bind(o.getResult(), "bool", "(" + get(o.getLhs()) + cmpFPredToC(o.getPredicate()) + get(o.getRhs()) + ")");
  else if (auto o = dyn_cast<arith::SelectOp>(op)) bind(o.getResult(), isElemF32(o.getType()) ? "float" : (isI64(o.getType()) ? "int64_t" : "int32_t"), "(" + get(o.getCondition()) + ")?(" + get(o.getTrueValue()) + "):(" + get(o.getFalseValue()) + ")");
  else if (isa<math::ExpOp>(op)) call1("expf"); else if (isa<math::TanhOp>(op)) call1("tanhf"); else if (isa<math::RsqrtOp>(op)) call1("rsqrtf");
  else if (isa<math::SqrtOp>(op)) call1("sqrtf"); else if (isa<math::LogOp>(op)) call1("logf"); else if (isa<math::AbsFOp>(op)) call1("fabsf");
}

void emitTreeReduce(AscCodeBuilder &cb, int64_t simtThreads, const std::string &kind) {
  std::string body = (kind == "max") ? "fmaxf(ub_scratch[tid],ub_scratch[tid+st])" : (kind == "min" ? "fminf(ub_scratch[tid],ub_scratch[tid+st])" : "ub_scratch[tid]+ub_scratch[tid+st]");
  cb.line("__syncthreads(); for (int32_t st=" + I(simtThreads / 2) + "; st>0; st>>=1) { if (tid<st) ub_scratch[tid]=" + body + "; __syncthreads(); }");
}

// Liveness-based 6-slot vr0..vr5 pool enforcing bisheng's 6,144 B VF stack cap + alias liveness extension (#47 Fix #1).
class SimdRegPool {
public:
  explicit SimdRegPool(const llvm::DenseMap<Value, int> &lu, int maxSlots = 6) : lastUse_(lu), maxSlots_(maxSlots) {}
  int allocIdx(Value v, int cur) {
    releaseDead(cur); int lu = lastUse_.count(v) ? lastUse_.lookup(v) : cur;
    for (int s = 0; s < maxSlots_; ++s) if (!inUse_[s]) { inUse_[s] = true; slotLast_[s] = lu; valSlot_[v] = s; return s; }
    overflowed_ = true;
    int fb = maxSlots_ - 1;
    inUse_[fb] = true; slotLast_[fb] = lu; valSlot_[v] = fb; return fb;
  }
  std::string alloc(Value v, int cur) { return "vr" + I(allocIdx(v, cur)); }
  int allocTempIdx(int cur) {
    releaseDead(cur);
    for (int s = maxSlots_ - 1; s >= 0; --s) if (!inUse_[s]) return s;
    overflowed_ = true;
    return maxSlots_ - 1;
  }
  std::string allocTemp(int cur) { return "vr" + I(allocTempIdx(cur)); }
  int getIdx(Value v) const { auto it = valSlot_.find(v); return it != valSlot_.end() ? it->second : 0; }
  std::string get(Value v) const { return "vr" + I(getIdx(v)); }
  bool has(Value v) const { return valSlot_.count(v) > 0; }
  bool overflowed() const { return overflowed_; }
  void alias(Value dst, Value src) { if (auto it = valSlot_.find(src); it != valSlot_.end()) { int s = it->second; valSlot_[dst] = s; if (auto du = lastUse_.find(dst); du != lastUse_.end() && du->second > slotLast_[s]) slotLast_[s] = du->second; } }
  void releaseDead(int cur) { for (int s = 0; s < maxSlots_; ++s) if (inUse_[s] && slotLast_[s] < cur) { inUse_[s] = false; slotLast_[s] = -1; } }
private:
  const llvm::DenseMap<Value, int> &lastUse_; int maxSlots_; bool overflowed_ = false; std::array<bool, 6> inUse_{false, false, false, false, false, false}; std::array<int, 6> slotLast_{-1, -1, -1, -1, -1, -1}; llvm::DenseMap<Value, int> valSlot_;
};

void emitSimdSsaBody(llvm::ArrayRef<Operation *> ops,
                     const llvm::DenseMap<Value, std::string> &bufNames,
                     const llvm::DenseMap<Value, std::string> &bufTypes,
                     llvm::DenseMap<Value, std::string> &scalMap,
                     AscCodeBuilder &cb,
                     const std::string &idxTok = "i",
                     const llvm::DenseMap<Value, std::string> *extBrcSlots = nullptr,
                     Value captureVal = Value(),
                     std::string *captureVar = nullptr,
                     int maxRegSlots = 6,
                     const llvm::DenseSet<Value> *rowConstBufs = nullptr) {
  llvm::DenseMap<Value, std::string> boolMap;
  llvm::DenseMap<Value, int> lastUse;
  for (int idx = 0; idx < static_cast<int>(ops.size()); ++idx) {
    for (Value o : ops[idx]->getOperands()) lastUse[o] = idx;
  }
  if (captureVal) lastUse[captureVal] = static_cast<int>(ops.size());
  SimdRegPool pool(lastUse, maxRegSlots);
  int bTmp = 0;
  auto asVec = [&](Value v, int idx) -> std::string {
    if (pool.has(v)) return pool.get(v);
    if (extBrcSlots && extBrcSlots->count(v)) {
      std::string d = pool.alloc(v, idx);
      cb.line(d + " = asc_loadalign_brc_elem(" + extBrcSlots->lookup(v) + ");");
      return d;
    }
    std::string d = pool.alloc(v, idx);
    cb.line(d + " = asc_duplicate_scalar(static_cast<float>(" + (scalMap.count(v) ? scalMap[v] : "0.0f") + "), mask);");
    return d;
  };
  auto isPureScal = [&](Value v) { return !pool.has(v) && !(extBrcSlots && extBrcSlots->count(v)) && scalMap.count(v) > 0; };
  auto simdBin = [&](Operation *o, int idx, const char *f) {
    std::string a = asVec(o->getOperand(0), idx), b = asVec(o->getOperand(1), idx);
    cb.line(std::string(f) + "(" + pool.alloc(o->getResult(0), idx) + "," + a + "," + b + ",mask);");
  };
  auto simdUn = [&](Operation *o, int idx, const char *f) {
    std::string a = asVec(o->getOperand(0), idx);
    cb.line(std::string(f) + "(" + pool.alloc(o->getResult(0), idx) + "," + a + ",mask);");
  };

  for (int idx = 0; idx < static_cast<int>(ops.size()); ++idx) {
    Operation *op = ops[idx];
    if (auto cst = dyn_cast<arith::ConstantOp>(op)) {
      if (auto fa = dyn_cast<FloatAttr>(cst.getValue())) scalMap[cst.getResult()] = fmtFloat(fa.getValueAsDouble());
      else if (auto ia = dyn_cast<IntegerAttr>(cst.getValue())) scalMap[cst.getResult()] = I(ia.getInt());
    } else if (auto sp = dyn_cast<SplatOp>(op)) {
      if (isElemF32(sp.getType())) {
        if (extBrcSlots && extBrcSlots->count(sp.getInput())) { pool.alloc(sp.getResult(), idx); cb.line(pool.get(sp.getResult()) + " = asc_loadalign_brc_elem(" + extBrcSlots->lookup(sp.getInput()) + ");"); }
        else if (scalMap.count(sp.getInput())) scalMap[sp.getResult()] = scalMap[sp.getInput()];
        else if (pool.has(sp.getInput())) pool.alias(sp.getResult(), sp.getInput());
      }
    } else if (auto br = dyn_cast<BroadcastOp>(op)) {
      if (pool.has(br.getInput())) pool.alias(br.getResult(), br.getInput());
      else if (extBrcSlots && extBrcSlots->count(br.getInput())) { pool.alloc(br.getResult(), idx); cb.line(pool.get(br.getResult()) + " = asc_loadalign_brc_elem(" + extBrcSlots->lookup(br.getInput()) + ");"); }
      else if (scalMap.count(br.getInput())) scalMap[br.getResult()] = scalMap[br.getInput()];
    } else if (isa<arith::ExtFOp, arith::TruncFOp>(op)) {
      if (pool.has(op->getOperand(0))) pool.alias(op->getResult(0), op->getOperand(0));
      else if (extBrcSlots && extBrcSlots->count(op->getOperand(0))) { pool.alloc(op->getResult(0), idx); cb.line(pool.get(op->getResult(0)) + " = asc_loadalign_brc_elem(" + extBrcSlots->lookup(op->getOperand(0)) + ");"); }
      else if (scalMap.count(op->getOperand(0))) scalMap[op->getResult(0)] = scalMap[op->getOperand(0)];
    } else if (auto ld = dyn_cast<LoadOp>(op)) {
      if (!isa<RankedTensorType>(ld.getResult().getType())) continue;
      if (auto it = bufNames.find(ld.getBase()); it != bufNames.end()) {
        std::string d = pool.alloc(ld.getResult(), idx), bt = bufTypes.lookup(ld.getBase());
        std::string idxStr = (rowConstBufs && rowConstBufs->count(ld.getBase())) ? "c" : idxTok;
        cb.line(d + (bt == "bfloat16_t" ? (" = phylon_load_bf16(ub_" + it->second + "+" + idxStr + ",mask);") : bt == "half" ? (" = phylon_load_f16(ub_" + it->second + "+" + idxStr + ",mask);") : (" = asc_loadalign(ub_" + it->second + "+" + idxStr + ");")));
      }
    } else if (isa<arith::AddFOp>(op)) {
      Value lhs = op->getOperand(0), rhs = op->getOperand(1);
      if (pool.has(lhs) && isPureScal(rhs)) {
        std::string a = pool.get(lhs), d = pool.alloc(op->getResult(0), idx);
        cb.line("asc_add_scalar(" + d + "," + a + ",static_cast<float>(" + scalMap[rhs] + "),mask);");
      } else if (isPureScal(lhs) && pool.has(rhs)) {
        std::string b = pool.get(rhs), d = pool.alloc(op->getResult(0), idx);
        cb.line("asc_add_scalar(" + d + "," + b + ",static_cast<float>(" + scalMap[lhs] + "),mask);");
      } else simdBin(op, idx, "asc_add");
    } else if (isa<arith::SubFOp>(op)) {
      Value lhs = op->getOperand(0), rhs = op->getOperand(1);
      if (pool.has(lhs) && isPureScal(rhs)) {
        std::string a = pool.get(lhs), d = pool.alloc(op->getResult(0), idx);
        cb.line("asc_add_scalar(" + d + "," + a + ",-static_cast<float>(" + scalMap[rhs] + "),mask);");
      } else simdBin(op, idx, "asc_sub");
    } else if (isa<arith::MulFOp>(op)) {
      Value lhs = op->getOperand(0), rhs = op->getOperand(1);
      if (pool.has(lhs) && isPureScal(rhs)) {
        std::string a = pool.get(lhs), d = pool.alloc(op->getResult(0), idx);
        cb.line("asc_mul_scalar(" + d + "," + a + ",static_cast<float>(" + scalMap[rhs] + "),mask);");
      } else if (isPureScal(lhs) && pool.has(rhs)) {
        std::string b = pool.get(rhs), d = pool.alloc(op->getResult(0), idx);
        cb.line("asc_mul_scalar(" + d + "," + b + ",static_cast<float>(" + scalMap[lhs] + "),mask);");
      } else simdBin(op, idx, "asc_mul");
    } else if (isa<arith::DivFOp>(op)) {
      simdBin(op, idx, "asc_div");
    } else if (isa<arith::MaximumFOp>(op)) {
      simdBin(op, idx, "asc_max");
    } else if (isa<arith::MinimumFOp>(op)) {
      simdBin(op, idx, "asc_min");
    } else if (isa<arith::NegFOp>(op)) {
      simdUn(op, idx, "asc_neg");
    } else if (isa<math::AbsFOp>(op)) {
      simdUn(op, idx, "asc_abs");
    } else if (isa<math::SqrtOp>(op)) {
      simdUn(op, idx, "asc_sqrt");
    } else if (isa<math::ExpOp>(op)) {
      simdUn(op, idx, "asc_exp");
    } else if (isa<math::LogOp>(op)) {
      simdUn(op, idx, "asc_ln");
    } else if (auto o = dyn_cast<math::RsqrtOp>(op)) {
      std::string a = asVec(o.getOperand(), idx), d = pool.alloc(o.getResult(), idx), t = pool.allocTemp(idx);
      cb.line("asc_sqrt(" + d + "," + a + ",mask); " + t + "=asc_duplicate_scalar(1.0f,mask); asc_div(" + d + "," + t + "," + d + ",mask);");
    } else if (auto o = dyn_cast<math::TanhOp>(op)) {
      std::string a = asVec(o.getOperand(), idx), d = pool.alloc(o.getResult(), idx), t = pool.allocTemp(idx);
      cb.line(d + "=asc_min_scalar(" + a + ",10.0f,mask); " + d + "=asc_max_scalar(" + d + ",-10.0f,mask); asc_mul_scalar(" + d + "," + d + ",2.0f,mask); asc_exp(" + d + "," + d + ",mask); asc_add_scalar(" + d + "," + d + ",1.0f,mask); " + t + "=asc_duplicate_scalar(2.0f,mask); asc_div(" + d + "," + t + "," + d + ",mask); " + t + "=asc_duplicate_scalar(1.0f,mask); asc_sub(" + d + "," + t + "," + d + ",mask);");
    } else if (auto o = dyn_cast<arith::CmpFOp>(op)) {
      std::string a = asVec(o.getLhs(), idx), b = asVec(o.getRhs(), idx), bm = "bm" + I(bTmp++);
      cb.line("vector_bool " + bm + "=" + cmpFPredToSimd(o.getPredicate()) + "(" + a + "," + b + ",mask);");
      boolMap[o.getResult()] = bm;
    } else if (auto o = dyn_cast<arith::SelectOp>(op)) {
      std::string tv = asVec(o.getTrueValue(), idx), fv = asVec(o.getFalseValue(), idx), d = pool.alloc(o.getResult(), idx);
      cb.line("asc_select(" + d + "," + tv + "," + fv + "," + (boolMap.count(o.getCondition()) ? boolMap[o.getCondition()] : "mask") + ");");
    } else if (auto st = dyn_cast<StoreOp>(op)) {
      if (!captureVal) {
        if (auto it = bufNames.find(st.getBase()); it != bufNames.end()) {
          std::string v = asVec(st.getValue(), idx), bt = bufTypes.lookup(st.getBase());
          cb.line((bt == "bfloat16_t" ? "phylon_store_bf16" : bt == "half" ? "phylon_store_f16" : "asc_storealign") + std::string("(ub_") + it->second + "+" + idxTok + "," + v + ",mask);");
        }
      }
    }
  }
  if (captureVal && captureVar) *captureVar = asVec(captureVal, static_cast<int>(ops.size()));
}

// Check if SSA ops can run in 128-lane wide BF16/FP16 mode (vr0..vr2 EVEN + vr3..vr5 ODD, <= 6 vector_float regs, Law #1).
bool canEmitWide128(llvm::ArrayRef<Operation *> ops,
                    const llvm::DenseMap<Value, std::string> &bufNames,
                    const llvm::DenseMap<Value, std::string> &bufTypes,
                    const llvm::DenseMap<Value, std::string> &scalInit,
                    const llvm::DenseMap<Value, std::string> *extBrcSlots,
                    std::string &outTy16) {
  outTy16.clear();
  int nLd = 0, nSt = 0;
  for (Operation *op : ops) {
    if (auto ld = dyn_cast<LoadOp>(op)) {
      if (!isa<RankedTensorType>(ld.getResult().getType())) continue;
      if (!bufNames.count(ld.getBase())) return false;
      std::string bt = bufTypes.lookup(ld.getBase());
      if (bt != "bfloat16_t" && bt != "half") return false;
      if (outTy16.empty()) outTy16 = bt;
      else if (outTy16 != bt) return false;
      ++nLd;
    } else if (auto st = dyn_cast<StoreOp>(op)) {
      if (!bufNames.count(st.getBase())) return false;
      std::string bt = bufTypes.lookup(st.getBase());
      if (bt != "bfloat16_t" && bt != "half") return false;
      if (outTy16.empty()) outTy16 = bt;
      else if (outTy16 != bt) return false;
      ++nSt;
    }
  }
  if (nLd == 0 || nSt == 0 || outTy16.empty()) return false;
  llvm::DenseMap<Value, int> lastUse;
  for (int idx = 0; idx < static_cast<int>(ops.size()); ++idx)
    for (Value o : ops[idx]->getOperands()) lastUse[o] = idx;
  SimdRegPool pool(lastUse, 3);
  llvm::DenseMap<Value, std::string> scalMap = scalInit;
  auto isPureScal = [&](Value v) { return !pool.has(v) && !(extBrcSlots && extBrcSlots->count(v)) && scalMap.count(v) > 0; };
  auto asVecSim = [&](Value v, int idx) { if (!pool.has(v)) pool.allocIdx(v, idx); };
  for (int idx = 0; idx < static_cast<int>(ops.size()); ++idx) {
    Operation *op = ops[idx];
    if (auto cst = dyn_cast<arith::ConstantOp>(op)) {
      if (auto fa = dyn_cast<FloatAttr>(cst.getValue())) scalMap[cst.getResult()] = "c";
      else if (auto ia = dyn_cast<IntegerAttr>(cst.getValue())) scalMap[cst.getResult()] = "c";
    } else if (auto sp = dyn_cast<SplatOp>(op)) {
      if (isElemF32(sp.getType())) {
        if (extBrcSlots && extBrcSlots->count(sp.getInput())) pool.allocIdx(sp.getResult(), idx);
        else if (scalMap.count(sp.getInput())) scalMap[sp.getResult()] = "c";
        else if (pool.has(sp.getInput())) pool.alias(sp.getResult(), sp.getInput());
      }
    } else if (auto br = dyn_cast<BroadcastOp>(op)) {
      if (pool.has(br.getInput())) pool.alias(br.getResult(), br.getInput());
      else if (extBrcSlots && extBrcSlots->count(br.getInput())) pool.allocIdx(br.getResult(), idx);
      else if (scalMap.count(br.getInput())) scalMap[br.getResult()] = "c";
    } else if (isa<arith::ExtFOp, arith::TruncFOp>(op)) {
      if (pool.has(op->getOperand(0))) pool.alias(op->getResult(0), op->getOperand(0));
      else if (extBrcSlots && extBrcSlots->count(op->getOperand(0))) pool.allocIdx(op->getResult(0), idx);
      else if (scalMap.count(op->getOperand(0))) scalMap[op->getResult(0)] = "c";
    } else if (auto ld = dyn_cast<LoadOp>(op)) {
      if (isa<RankedTensorType>(ld.getResult().getType())) pool.allocIdx(ld.getResult(), idx);
    } else if (isa<arith::AddFOp, arith::MulFOp>(op)) {
      Value lhs = op->getOperand(0), rhs = op->getOperand(1);
      if (!((pool.has(lhs) && isPureScal(rhs)) || (isPureScal(lhs) && pool.has(rhs)))) { asVecSim(lhs, idx); asVecSim(rhs, idx); }
      pool.allocIdx(op->getResult(0), idx);
    } else if (isa<arith::SubFOp>(op)) {
      Value lhs = op->getOperand(0), rhs = op->getOperand(1);
      if (!(pool.has(lhs) && isPureScal(rhs))) { asVecSim(lhs, idx); asVecSim(rhs, idx); }
      pool.allocIdx(op->getResult(0), idx);
    } else if (isa<arith::DivFOp, arith::MaximumFOp, arith::MinimumFOp>(op)) {
      asVecSim(op->getOperand(0), idx); asVecSim(op->getOperand(1), idx); pool.allocIdx(op->getResult(0), idx);
    } else if (isa<arith::NegFOp, math::AbsFOp, math::SqrtOp, math::ExpOp, math::LogOp>(op)) {
      asVecSim(op->getOperand(0), idx); pool.allocIdx(op->getResult(0), idx);
    } else if (isa<math::RsqrtOp, math::TanhOp>(op)) {
      asVecSim(op->getOperand(0), idx); pool.allocIdx(op->getResult(0), idx); pool.allocTempIdx(idx);
    } else if (auto o = dyn_cast<arith::CmpFOp>(op)) {
      asVecSim(o.getLhs(), idx); asVecSim(o.getRhs(), idx);
    } else if (auto o = dyn_cast<arith::SelectOp>(op)) {
      asVecSim(o.getTrueValue(), idx); asVecSim(o.getFalseValue(), idx); pool.allocIdx(o.getResult(), idx);
    } else if (auto st = dyn_cast<StoreOp>(op)) {
      asVecSim(st.getValue(), idx);
    }
    if (pool.overflowed()) return false;
  }
  return !pool.overflowed();
}

void emitSimdSsaBodyWide128(llvm::ArrayRef<Operation *> ops,
                            const llvm::DenseMap<Value, std::string> &bufNames,
                            const llvm::DenseMap<Value, std::string> &bufTypes,
                            llvm::DenseMap<Value, std::string> &scalMap,
                            const std::string &ty16,
                            AscCodeBuilder &cb,
                            const std::string &idxTok = "i",
                            const llvm::DenseMap<Value, std::string> *extBrcSlots = nullptr,
                            const llvm::DenseSet<Value> *rowConstBufs = nullptr) {
  (void)bufTypes;
  bool isF16 = (ty16 == "half");
  std::string vTy16 = isF16 ? "vector_half" : "vector_bfloat16_t";
  std::string toF16 = isF16 ? "asc_half2float" : "asc_bfloat162float";
  std::string frF16 = isF16 ? "asc_float2half_rn" : "asc_float2bfloat16_rn";
  llvm::DenseMap<Value, int> boolMap;
  llvm::DenseMap<Value, int> lastUse;
  for (int idx = 0; idx < static_cast<int>(ops.size()); ++idx)
    for (Value o : ops[idx]->getOperands()) lastUse[o] = idx;
  SimdRegPool pool(lastUse, 3);
  int bTmp = 0, rawTmp = 0;
  auto regE = [](int s) { return "vr" + I(s); };
  auto regO = [](int s) { return "vr" + I(s + 3); };
  auto asVec = [&](Value v, int idx) -> int {
    if (pool.has(v)) return pool.getIdx(v);
    int d = pool.allocIdx(v, idx);
    if (extBrcSlots && extBrcSlots->count(v)) {
      cb.line(regE(d) + " = asc_loadalign_brc_elem(" + extBrcSlots->lookup(v) + "); " + regO(d) + " = " + regE(d) + ";");
    } else {
      cb.line(regE(d) + " = asc_duplicate_scalar(static_cast<float>(" + (scalMap.count(v) ? scalMap[v] : "0.0f") + "), m64); " + regO(d) + " = " + regE(d) + ";");
    }
    return d;
  };
  auto isPureScal = [&](Value v) { return !pool.has(v) && !(extBrcSlots && extBrcSlots->count(v)) && scalMap.count(v) > 0; };
  auto simdBin = [&](Operation *o, int idx, const char *f) {
    int a = asVec(o->getOperand(0), idx), b = asVec(o->getOperand(1), idx), d = pool.allocIdx(o->getResult(0), idx);
    cb.line(std::string(f) + "(" + regE(d) + "," + regE(a) + "," + regE(b) + ",m64); " + std::string(f) + "(" + regO(d) + "," + regO(a) + "," + regO(b) + ",m64);");
  };
  auto simdUn = [&](Operation *o, int idx, const char *f) {
    int a = asVec(o->getOperand(0), idx), d = pool.allocIdx(o->getResult(0), idx);
    cb.line(std::string(f) + "(" + regE(d) + "," + regE(a) + ",m64); " + std::string(f) + "(" + regO(d) + "," + regO(a) + ",m64);");
  };

  for (int idx = 0; idx < static_cast<int>(ops.size()); ++idx) {
    Operation *op = ops[idx];
    if (auto cst = dyn_cast<arith::ConstantOp>(op)) {
      if (auto fa = dyn_cast<FloatAttr>(cst.getValue())) scalMap[cst.getResult()] = fmtFloat(fa.getValueAsDouble());
      else if (auto ia = dyn_cast<IntegerAttr>(cst.getValue())) scalMap[cst.getResult()] = I(ia.getInt());
    } else if (auto sp = dyn_cast<SplatOp>(op)) {
      if (isElemF32(sp.getType())) {
        if (extBrcSlots && extBrcSlots->count(sp.getInput())) { int d = pool.allocIdx(sp.getResult(), idx); cb.line(regE(d) + " = asc_loadalign_brc_elem(" + extBrcSlots->lookup(sp.getInput()) + "); " + regO(d) + " = " + regE(d) + ";"); }
        else if (scalMap.count(sp.getInput())) scalMap[sp.getResult()] = scalMap[sp.getInput()];
        else if (pool.has(sp.getInput())) pool.alias(sp.getResult(), sp.getInput());
      }
    } else if (auto br = dyn_cast<BroadcastOp>(op)) {
      if (pool.has(br.getInput())) pool.alias(br.getResult(), br.getInput());
      else if (extBrcSlots && extBrcSlots->count(br.getInput())) { int d = pool.allocIdx(br.getResult(), idx); cb.line(regE(d) + " = asc_loadalign_brc_elem(" + extBrcSlots->lookup(br.getInput()) + "); " + regO(d) + " = " + regE(d) + ";"); }
      else if (scalMap.count(br.getInput())) scalMap[br.getResult()] = scalMap[br.getInput()];
    } else if (isa<arith::ExtFOp, arith::TruncFOp>(op)) {
      if (pool.has(op->getOperand(0))) pool.alias(op->getResult(0), op->getOperand(0));
      else if (extBrcSlots && extBrcSlots->count(op->getOperand(0))) { int d = pool.allocIdx(op->getResult(0), idx); cb.line(regE(d) + " = asc_loadalign_brc_elem(" + extBrcSlots->lookup(op->getOperand(0)) + "); " + regO(d) + " = " + regE(d) + ";"); }
      else if (scalMap.count(op->getOperand(0))) scalMap[op->getResult(0)] = scalMap[op->getOperand(0)];
    } else if (auto ld = dyn_cast<LoadOp>(op)) {
      if (!isa<RankedTensorType>(ld.getResult().getType())) continue;
      if (auto it = bufNames.find(ld.getBase()); it != bufNames.end()) {
        int d = pool.allocIdx(ld.getResult(), idx);
        std::string idxStr = (rowConstBufs && rowConstBufs->count(ld.getBase())) ? "c" : idxTok;
        std::string rn = "rw" + I(rawTmp++);
        cb.line(vTy16 + " " + rn + " = asc_loadalign(ub_" + it->second + "+" + idxStr + "); " + regE(d) + " = " + toF16 + "(" + rn + ",m16,ASC_POSITION_EVEN); " + regO(d) + " = " + toF16 + "(" + rn + ",m16,ASC_POSITION_ODD);");
      }
    } else if (isa<arith::AddFOp>(op)) {
      Value lhs = op->getOperand(0), rhs = op->getOperand(1);
      if (pool.has(lhs) && isPureScal(rhs)) {
        int a = pool.getIdx(lhs), d = pool.allocIdx(op->getResult(0), idx);
        cb.line("asc_add_scalar(" + regE(d) + "," + regE(a) + ",static_cast<float>(" + scalMap[rhs] + "),m64); asc_add_scalar(" + regO(d) + "," + regO(a) + ",static_cast<float>(" + scalMap[rhs] + "),m64);");
      } else if (isPureScal(lhs) && pool.has(rhs)) {
        int b = pool.getIdx(rhs), d = pool.allocIdx(op->getResult(0), idx);
        cb.line("asc_add_scalar(" + regE(d) + "," + regE(b) + ",static_cast<float>(" + scalMap[lhs] + "),m64); asc_add_scalar(" + regO(d) + "," + regO(b) + ",static_cast<float>(" + scalMap[lhs] + "),m64);");
      } else simdBin(op, idx, "asc_add");
    } else if (isa<arith::SubFOp>(op)) {
      Value lhs = op->getOperand(0), rhs = op->getOperand(1);
      if (pool.has(lhs) && isPureScal(rhs)) {
        int a = pool.getIdx(lhs), d = pool.allocIdx(op->getResult(0), idx);
        cb.line("asc_add_scalar(" + regE(d) + "," + regE(a) + ",-static_cast<float>(" + scalMap[rhs] + "),m64); asc_add_scalar(" + regO(d) + "," + regO(a) + ",-static_cast<float>(" + scalMap[rhs] + "),m64);");
      } else simdBin(op, idx, "asc_sub");
    } else if (isa<arith::MulFOp>(op)) {
      Value lhs = op->getOperand(0), rhs = op->getOperand(1);
      if (pool.has(lhs) && isPureScal(rhs)) {
        int a = pool.getIdx(lhs), d = pool.allocIdx(op->getResult(0), idx);
        cb.line("asc_mul_scalar(" + regE(d) + "," + regE(a) + ",static_cast<float>(" + scalMap[rhs] + "),m64); asc_mul_scalar(" + regO(d) + "," + regO(a) + ",static_cast<float>(" + scalMap[rhs] + "),m64);");
      } else if (isPureScal(lhs) && pool.has(rhs)) {
        int b = pool.getIdx(rhs), d = pool.allocIdx(op->getResult(0), idx);
        cb.line("asc_mul_scalar(" + regE(d) + "," + regE(b) + ",static_cast<float>(" + scalMap[lhs] + "),m64); asc_mul_scalar(" + regO(d) + "," + regO(b) + ",static_cast<float>(" + scalMap[lhs] + "),m64);");
      } else simdBin(op, idx, "asc_mul");
    } else if (isa<arith::DivFOp>(op)) {
      simdBin(op, idx, "asc_div");
    } else if (isa<arith::MaximumFOp>(op)) {
      simdBin(op, idx, "asc_max");
    } else if (isa<arith::MinimumFOp>(op)) {
      simdBin(op, idx, "asc_min");
    } else if (isa<arith::NegFOp>(op)) {
      simdUn(op, idx, "asc_neg");
    } else if (isa<math::AbsFOp>(op)) {
      simdUn(op, idx, "asc_abs");
    } else if (isa<math::SqrtOp>(op)) {
      simdUn(op, idx, "asc_sqrt");
    } else if (isa<math::ExpOp>(op)) {
      simdUn(op, idx, "asc_exp");
    } else if (isa<math::LogOp>(op)) {
      simdUn(op, idx, "asc_ln");
    } else if (auto o = dyn_cast<math::RsqrtOp>(op)) {
      int a = asVec(o.getOperand(), idx), d = pool.allocIdx(o.getResult(), idx), t = pool.allocTempIdx(idx);
      cb.line("asc_sqrt(" + regE(d) + "," + regE(a) + ",m64); asc_sqrt(" + regO(d) + "," + regO(a) + ",m64); " + regE(t) + "=asc_duplicate_scalar(1.0f,m64); asc_div(" + regE(d) + "," + regE(t) + "," + regE(d) + ",m64); asc_div(" + regO(d) + "," + regE(t) + "," + regO(d) + ",m64);");
    } else if (auto o = dyn_cast<math::TanhOp>(op)) {
      int a = asVec(o.getOperand(), idx), d = pool.allocIdx(o.getResult(), idx), t = pool.allocTempIdx(idx);
      cb.line(regE(d) + "=asc_min_scalar(" + regE(a) + ",10.0f,m64); " + regO(d) + "=asc_min_scalar(" + regO(a) + ",10.0f,m64); " + regE(d) + "=asc_max_scalar(" + regE(d) + ",-10.0f,m64); " + regO(d) + "=asc_max_scalar(" + regO(d) + ",-10.0f,m64); asc_mul_scalar(" + regE(d) + "," + regE(d) + ",2.0f,m64); asc_mul_scalar(" + regO(d) + "," + regO(d) + ",2.0f,m64); asc_exp(" + regE(d) + "," + regE(d) + ",m64); asc_exp(" + regO(d) + "," + regO(d) + ",m64); asc_add_scalar(" + regE(d) + "," + regE(d) + ",1.0f,m64); asc_add_scalar(" + regO(d) + "," + regO(d) + ",1.0f,m64); " + regE(t) + "=asc_duplicate_scalar(2.0f,m64); asc_div(" + regE(d) + "," + regE(t) + "," + regE(d) + ",m64); asc_div(" + regO(d) + "," + regE(t) + "," + regO(d) + ",m64); " + regE(t) + "=asc_duplicate_scalar(1.0f,m64); asc_sub(" + regE(d) + "," + regE(t) + "," + regE(d) + ",m64); asc_sub(" + regO(d) + "," + regE(t) + "," + regO(d) + ",m64);");
    } else if (auto o = dyn_cast<arith::CmpFOp>(op)) {
      int a = asVec(o.getLhs(), idx), b = asVec(o.getRhs(), idx), bi = bTmp++;
      cb.line("vector_bool bme" + I(bi) + "=" + cmpFPredToSimd(o.getPredicate()) + "(" + regE(a) + "," + regE(b) + ",m64), bmo" + I(bi) + "=" + cmpFPredToSimd(o.getPredicate()) + "(" + regO(a) + "," + regO(b) + ",m64);");
      boolMap[o.getResult()] = bi;
    } else if (auto o = dyn_cast<arith::SelectOp>(op)) {
      int tv = asVec(o.getTrueValue(), idx), fv = asVec(o.getFalseValue(), idx), d = pool.allocIdx(o.getResult(), idx);
      std::string ce = boolMap.count(o.getCondition()) ? ("bme" + I(boolMap[o.getCondition()])) : "m64";
      std::string co = boolMap.count(o.getCondition()) ? ("bmo" + I(boolMap[o.getCondition()])) : "m64";
      cb.line("asc_select(" + regE(d) + "," + regE(tv) + "," + regE(fv) + "," + ce + "); asc_select(" + regO(d) + "," + regO(tv) + "," + regO(fv) + "," + co + ");");
    } else if (auto st = dyn_cast<StoreOp>(op)) {
      if (auto it = bufNames.find(st.getBase()); it != bufNames.end()) {
        int v = asVec(st.getValue(), idx);
        std::string oe = "oe" + I(rawTmp++), oo = "oo" + I(rawTmp++);
        cb.line(vTy16 + " " + oe + "=" + frF16 + "(" + regE(v) + ",m64,ASC_POSITION_EVEN), " + oo + "=" + frF16 + "(" + regO(v) + ",m64,ASC_POSITION_ODD); asc_storealign(ub_" + it->second + "+" + idxTok + ",reinterpret_cast<" + vTy16 + ">(asc_or(reinterpret_cast<vector_uint16_t>(" + oe + "),reinterpret_cast<vector_uint16_t>(" + oo + "),m16)),m16);");
      }
    }
  }
}

void emitSimdElemVf(func::FuncOp fn, const std::string &vfName, const llvm::SmallVectorImpl<BufferBinding> &bufs,
                    const llvm::SmallVectorImpl<ScalarBinding> &scalars, AscCodeBuilder &cb) {
  std::ostringstream sig; sig << "__simd_vf__ inline void " << vfName << "(";
  for (const auto &b : bufs) sig << "__ubuf__ " << b.cType << "* ub_" << b.name << ", ";
  for (const auto &s : scalars) sig << s.cType << " " << s.name << ", ";
  cb.open(sig.str() + "int32_t n_elems)");
  cb.line("vector_float vr0, vr1, vr2, vr3, vr4, vr5;");
  cb.line("uint32_t c64=64u; vector_bool m64=asc_update_mask_b32(c64); int32_t main64=n_elems&~63;");

  llvm::DenseMap<Value, std::string> bufNames, bufTypes, baseScalMap;
  for (const auto &b : bufs) if (b.mlirVal) { bufNames[b.mlirVal] = b.name; bufTypes[b.mlirVal] = b.cType; }
  for (const auto &s : scalars) baseScalMap[s.mlirVal] = s.name;

  llvm::SmallVector<Operation *> ops;
  for (Operation &op : fn.front().getOperations()) ops.push_back(&op);
  std::string ty16;
  bool useWide = canEmitWide128(ops, bufNames, bufTypes, baseScalMap, nullptr, ty16);
  if (useWide) {
    cb.line("uint32_t c16=128u; vector_bool m16=asc_update_mask_b16(c16); int32_t main128=n_elems&~127;");
    cb.open("for (int32_t i=0; i<main128; i+=128)");
    llvm::DenseMap<Value, std::string> sW = baseScalMap;
    emitSimdSsaBodyWide128(ops, bufNames, bufTypes, sW, ty16, cb, "i");
    cb.close();
    cb.open("for (int32_t i=main128; i<main64; i+=64)");
    cb.line("vector_bool mask=m64;");
    llvm::DenseMap<Value, std::string> s64 = baseScalMap;
    emitSimdSsaBody(ops, bufNames, bufTypes, s64, cb, "i");
    cb.close();
  } else {
    cb.open("for (int32_t i=0; i<main64; i+=64)");
    cb.line("vector_bool mask=m64;");
    llvm::DenseMap<Value, std::string> s64 = baseScalMap;
    emitSimdSsaBody(ops, bufNames, bufTypes, s64, cb, "i");
    cb.close();
  }
  cb.open("if (main64 < n_elems)");
  cb.line("int32_t i=main64; uint32_t rem=static_cast<uint32_t>(n_elems-main64); vector_bool mask=asc_update_mask_b32(rem);");
  llvm::DenseMap<Value, std::string> sTail = baseScalMap;
  emitSimdSsaBody(ops, bufNames, bufTypes, sTail, cb, "i");
  cb.close();
  cb.close();
}

// General 2D-Grid Nested scf.for Strided-Stream Mix Lowering (SimdVF, 248 KiB DB)
struct AffineEvalCtx {
  Value pid0, pid1, iv0, iv1; llvm::DenseMap<Value, std::string> scalarArgNames;
  bool dependsOn(Value v, Value t) const {
    if (!v || !t) return false; else if (v == t) return true;
    Operation *d = v.getDefiningOp(); if (!d || isa<arith::ConstantOp, ProgramIdOp, ArangeOp>(d)) return false;
    for (Value o : d->getOperands()) { if (dependsOn(o, t)) return true; }
    return false;
  }
  bool dependsOnArange(Value v) const {
    Operation *d = v ? v.getDefiningOp() : nullptr; if (!d) return false; else if (isa<ArangeOp>(d)) return true;
    for (Value o : d->getOperands()) { if (dependsOnArange(o)) return true; }
    return false;
  }
  Value unwrapSplat(Value v) const { return v.getDefiningOp<SplatOp>() ? v.getDefiningOp<SplatOp>().getInput() : (v.getDefiningOp<BroadcastOp>() ? v.getDefiningOp<BroadcastOp>().getInput() : v); }
  Value stripVecContigOffset(Value v) const {
    auto a = v ? v.getDefiningOp<arith::AddIOp>() : nullptr; if (!a) return Value();
    bool la = dependsOnArange(a.getLhs()), ra = dependsOnArange(a.getRhs());
    return (ra && !la) ? unwrapSplat(a.getLhs()) : ((la && !ra) ? unwrapSplat(a.getRhs()) : Value());
  }
  std::string evalI64(Value v, const std::string &tok, const std::string &i0, const std::string &i1) const {
    if (!v) return "0LL";
    if (v == pid0) return "static_cast<int64_t>(" + tok + ")";
    if (v == iv0) return "static_cast<int64_t>(" + i0 + ")";
    if (v == iv1) return "static_cast<int64_t>(" + i1 + ")";
    if (auto it = scalarArgNames.find(v); it != scalarArgNames.end()) return "static_cast<int64_t>(" + it->second + ")";
    Operation *d = v.getDefiningOp(); if (!d) return "0LL";
    if (auto c = dyn_cast<arith::ConstantOp>(d)) if (auto ia = dyn_cast<IntegerAttr>(c.getValue())) return I(ia.getInt()) + "LL";
    if (auto ic = dyn_cast<arith::IndexCastOp>(d)) return evalI64(ic.getIn(), tok, i0, i1);
    if (auto sp = dyn_cast<SplatOp>(d)) return evalI64(sp.getInput(), tok, i0, i1);
    if (isa<arith::AddIOp, arith::SubIOp, arith::MulIOp>(d))
      return "(" + evalI64(d->getOperand(0), tok, i0, i1) + (isa<arith::AddIOp>(d) ? "+" : (isa<arith::SubIOp>(d) ? "-" : "*")) + evalI64(d->getOperand(1), tok, i0, i1) + ")";
    return "0LL";
  }
  int64_t evalConstOffset(Value v, int64_t v0, int64_t v1) const {
    if (!v || v == pid0 || scalarArgNames.count(v)) return 0;
    if (v == iv0) return v0;
    else if (v == iv1) return v1;
    Operation *d = v.getDefiningOp(); if (!d) return 0;
    if (auto c = dyn_cast<arith::ConstantOp>(d)) if (auto ia = dyn_cast<IntegerAttr>(c.getValue())) return ia.getInt();
    if (auto ic = dyn_cast<arith::IndexCastOp>(d)) return evalConstOffset(ic.getIn(), v0, v1);
    if (auto o = dyn_cast<arith::AddIOp>(d)) return evalConstOffset(o.getLhs(), v0, v1) + evalConstOffset(o.getRhs(), v0, v1);
    if (auto o = dyn_cast<arith::SubIOp>(d)) return evalConstOffset(o.getLhs(), v0, v1) - evalConstOffset(o.getRhs(), v0, v1);
    if (auto o = dyn_cast<arith::MulIOp>(d)) return (dependsOn(o.getLhs(), pid0) || dependsOn(o.getRhs(), pid0)) ? 0 : evalConstOffset(o.getLhs(), v0, v1) * evalConstOffset(o.getRhs(), v0, v1);
    return 0;
  }
};

struct StreamBufInfo { Value memref, sampleBaseVal; std::string name, cType; int64_t elemBytes = 2, numSlots = 1, minRel = 0; bool isInput = false, isOutput = false, isCoeff = false, hoist = false; int ivAxis = -1, aliasOf = -1; };

EmitterResult emitStridedStreamMixKernel(func::FuncOp fn, DictionaryAttr sched) {
  std::string fnName = sanitizeIdent(fn.getSymName());
  int64_t l2S = (sched && sched.getAs<IntegerAttr>("l2_store_mode")) ? sched.getAs<IntegerAttr>("l2_store_mode").getInt() : 4;
  AffineEvalCtx ctx; llvm::SmallVector<std::pair<BlockArgument, std::string>> allParams;
  llvm::SmallVector<StreamBufInfo> bufs; llvm::DenseMap<Value, size_t> memToIdx; int bIdx = 0, sIdx = 0;
  for (BlockArgument arg : fn.getArguments()) {
    Type ty = arg.getType();
    if (isa<MemRefType>(ty)) { std::string nm = "buf_" + I(bIdx++); allParams.push_back({arg, nm}); memToIdx[arg] = bufs.size(); bufs.push_back({arg, Value(), nm, mlirElemToAscType(ty), mlirElemBytes(ty), 1, 0, false, false, false, false, -1, -1}); }
    else { std::string nm = "arg_" + I(sIdx++); allParams.push_back({arg, nm}); ctx.scalarArgNames[arg] = nm; }
  }
  int64_t m0 = 1, m1 = 1; scf::ForOp outerFor, innerFor;
  fn.walk<WalkOrder::PreOrder>([&](Operation *op) {
    if (auto pid = dyn_cast<ProgramIdOp>(op)) { if (pid.getAxis() == 0) ctx.pid0 = pid.getResult(); if (pid.getAxis() == 1) ctx.pid1 = pid.getResult(); }
    else if (auto f = dyn_cast<scf::ForOp>(op)) {
      auto lb = f.getLowerBound().getDefiningOp<arith::ConstantIndexOp>(), ub = f.getUpperBound().getDefiningOp<arith::ConstantIndexOp>();
      int64_t trip = (lb && ub) ? (ub.value() - lb.value()) : 4;
      if (!outerFor) { outerFor = f; ctx.iv0 = f.getInductionVar(); m0 = trip; } else if (!innerFor) { innerFor = f; ctx.iv1 = f.getInductionVar(); m1 = trip; }
    }
  });
  std::string nTokArg = "arg_0", dDimArg = "arg_1";
  fn.walk([&](arith::CmpIOp cmp) {
    if (cmp.getLhs() == ctx.pid0 && ctx.scalarArgNames.count(cmp.getRhs())) nTokArg = ctx.scalarArgNames[cmp.getRhs()];
    else if (ctx.dependsOnArange(cmp.getLhs())) if (Value r = ctx.unwrapSplat(cmp.getRhs()); ctx.scalarArgNames.count(r)) dDimArg = ctx.scalarArgNames[r];
  });
  auto setAxis = [&](StreamBufInfo &info, Value base) {
    info.sampleBaseVal = base;
    if (ctx.dependsOn(base, ctx.iv0)) { info.numSlots = m0; info.ivAxis = 0; }
    else if (ctx.dependsOn(base, ctx.iv1)) { info.numSlots = m1; info.ivAxis = 1; }
    else { info.numSlots = 1; info.ivAxis = -1; }
  };
  fn.walk([&](Operation *op) {
    if (auto ld = dyn_cast<LoadOp>(op)) {
      auto it = memToIdx.find(ld.getBase()); if (it == memToIdx.end()) return;
      auto &info = bufs[it->second]; info.isInput = true;
      if (isa<RankedTensorType>(ld.getResult().getType())) setAxis(info, ctx.stripVecContigOffset(ld.getOffset()));
      else {
        info.isCoeff = true; info.sampleBaseVal = ld.getOffset();
        int64_t lo = std::numeric_limits<int64_t>::max(), hi = std::numeric_limits<int64_t>::min();
        for (int64_t a = 0; a < m0; ++a) for (int64_t b = 0; b < m1; ++b) { int64_t r = ctx.evalConstOffset(ld.getOffset(), a, b); lo = std::min(lo, r); hi = std::max(hi, r); }
        info.minRel = (lo <= hi) ? lo : 0; info.numSlots = std::max<int64_t>(1, hi - lo + 1);
      }
    } else if (auto st = dyn_cast<StoreOp>(op)) {
      if (auto it = memToIdx.find(st.getBase()); it != memToIdx.end()) { bufs[it->second].isOutput = true; setAxis(bufs[it->second], ctx.stripVecContigOffset(st.getOffset())); }
    }
  });

  constexpr int64_t kCB = 256; int64_t vecBPE = 0, coeffTot = 0, hoistSlots = 0;
  bool anyBf16 = false, anyF16 = false, hasCoeff = false, all16 = true, inPlace = false; std::string ty16;
  for (auto &sb : bufs) {
    anyBf16 |= (sb.cType == "bfloat16_t"); anyF16 |= (sb.cType == "half"); inPlace |= (sb.isInput && sb.isOutput);
    if (sb.isCoeff) { hasCoeff = true; coeffTot += alignUpBytes(kCB * sb.numSlots * sb.elemBytes, kUbAlignBytes); continue; }
    vecBPE += sb.numSlots * sb.elemBytes;
    if (sb.cType != "bfloat16_t" && sb.cType != "half") all16 = false; else if (ty16.empty()) ty16 = sb.cType; else if (ty16 != sb.cType) all16 = false;
    if (outerFor && sb.isInput && !sb.isOutput && (sb.ivAxis == -1 || (innerFor && sb.ivAxis == 1)) && sb.numSlots <= 4) { sb.hoist = true; hoistSlots += sb.numSlots; }
  }
  bool staticUnroll = (m0 <= 4 && m1 <= 4); if (ty16.empty()) all16 = false;
  for (auto &sb : bufs) if (hoistSlots > 5 || (!staticUnroll && sb.ivAxis == 1)) sb.hoist = false;
  // Dead-input UB buffer aliasing: only alias when non-aliased double-buffering cannot reach >=2048 elements per chunk,
  // since aliasing disables decoupled MTE2/V/MTE3 double-buffering (decDB=false).
  int64_t noAliasChunkD = alignDownBytes((kUbSimdCeilingBytes - coeffTot) / (2 * std::max<int64_t>(vecBPE, 2)), 64);
  bool anyAliased = false;
  if (noAliasChunkD < 2048) {
    for (size_t oi = 0; oi < bufs.size(); ++oi) {
      auto &ob = bufs[oi];
      if (!ob.isOutput || ob.isInput || ob.isCoeff) continue;
      for (size_t ii = 0; ii < bufs.size(); ++ii) {
        auto &ib = bufs[ii];
        if (!ib.isInput || ib.isOutput || ib.isCoeff || !ib.hoist) continue;
        if (ib.numSlots == ob.numSlots && ib.cType == ob.cType && ib.numSlots >= 2) {
          ob.aliasOf = static_cast<int>(ii);
          vecBPE -= ob.numSlots * ob.elemBytes;
          anyAliased = true;
          break;
        }
      }
    }
  }
  vecBPE = std::max<int64_t>(vecBPE, 2); int64_t stages = 2;
  int64_t chunkD = alignDownBytes((kUbSimdCeilingBytes - coeffTot) / (2 * vecBPE), 64);
  if (chunkD < 64) { stages = 1; chunkD = alignDownBytes((kUbSimdCeilingBytes - coeffTot) / vecBPE, 64); }
  chunkD = std::clamp<int64_t>(chunkD, 64, 8192);

  AscCodeBuilder cb;
  cb.line("// Generated by Tenon MLIR 18.1.8 Ascend 950DT (dav-3510) AscVectorEmitter [strided_stream_mix SimdVF]");
  cb.line("#include \"c_api/asc_simd.h\"");
  if (anyBf16) { cb.line("#include \"simt_api/asc_bf16.h\""); emitBf16SimdHelpers(cb); }
  if (anyF16) { cb.line("#include \"simt_api/asc_fp16.h\""); emitF16SimdHelpers(cb); }
  cb.line();

  std::string vfName = fnName + "_vf"; std::ostringstream vs; vs << "__simd_vf__ inline void " << vfName << "(";
  for (const auto &sb : bufs) vs << "__ubuf__ " << sb.cType << "* ub_" << sb.name << ", ";
  cb.open(vs.str() + "int32_t cur_d, int32_t SLOT_STRIDE)");
  cb.line("int32_t i=0;");
  // Hoist all loop-invariant scalar coefficient loads out of the inner vector loop
  for (const auto &sb : bufs) if (sb.isCoeff && sb.numSlots <= 32)
    for (int64_t sl = 0; sl < sb.numSlots; ++sl)
      cb.line("float c_" + sb.name + "_" + I(sl) + "=static_cast<float>(ub_" + sb.name + "[" + I(sl) + "]);");
  bool isF16W = (ty16 == "half");
  std::string vTy16 = isF16W ? "vector_half" : "vector_bfloat16_t", toF16 = isF16W ? "asc_half2float" : "asc_bfloat162float", frF16 = isF16W ? "asc_float2half_rn" : "asc_float2bfloat16_rn";

  auto emitLoopBody = [&](bool wide128) {
    int nH = wide128 ? 2 : 1; std::string mV = wide128 ? "m32" : "mask";
    auto L = [&](const std::string &nm, int h) -> std::string { return wide128 ? (nm + (h ? "_o" : "_e")) : nm; };
    auto emitLoadVec = [&](const std::string &nm, const StreamBufInfo &sb, const std::string &ptr) {
      if (wide128) cb.line(vTy16 + " " + nm + "_r=asc_loadalign(" + ptr + "); vector_float " + nm + "_e=" + toF16 + "(" + nm + "_r,m16,ASC_POSITION_EVEN), " + nm + "_o=" + toF16 + "(" + nm + "_r,m16,ASC_POSITION_ODD);");
      else cb.line("vector_float " + nm + (sb.cType == "bfloat16_t" ? ("=phylon_load_bf16(" + ptr + ",mask);") : sb.cType == "half" ? ("=phylon_load_f16(" + ptr + ",mask);") : ("=asc_loadalign(" + ptr + ");")));
    };
    for (const auto &sb : bufs) if (sb.hoist) for (int64_t sl = 0; sl < sb.numSlots; ++sl) emitLoadVec("hr_" + sb.name + "_" + I(sl), sb, "ub_" + sb.name + "+" + I(sl) + "*SLOT_STRIDE+i");
    llvm::DenseMap<Value, std::string> vecVar, scalVar;
    llvm::DenseSet<Value> zeroScalVals;
    std::set<std::string> uninitZeroAccs;
    int tmpId = 0;
    auto nV = [&]() { return "vr_" + I(tmpId++); }; auto nS = [&]() { return "sc_" + I(tmpId++); };
    auto materializeIfUninit = [&](const std::string &accNm) {
      if (uninitZeroAccs.erase(accNm)) {
        for (int h = 0; h < nH; ++h) cb.line("asc_duplicate_scalar(" + L(accNm, h) + ",0.0f);");
      }
    };
    std::function<void(Block &, const std::string &, const std::string &)> emitBlk = [&](Block &blk, const std::string &i0, const std::string &i1) {
      auto getV = [&](Value v) -> std::string {
        if (auto it = vecVar.find(v); it != vecVar.end()) { materializeIfUninit(it->second); return it->second; }
        std::string nm = nV(), sc = scalVar.count(v) ? scalVar[v] : "0.0f";
        for (int h = 0; h < nH; ++h) cb.line("vector_float " + L(nm, h) + "=asc_duplicate_scalar(" + sc + "," + mV + ");");
        return vecVar[v] = nm;
      };
      for (Operation &op : blk.getOperations()) {
        if (auto c = dyn_cast<arith::ConstantOp>(op)) {
          if (auto fa = dyn_cast<FloatAttr>(c.getValue())) {
            scalVar[c.getResult()] = fmtFloat(fa.getValueAsDouble());
            if (fa.getValueAsDouble() == 0.0) zeroScalVals.insert(c.getResult());
          }
          else if (auto ia = dyn_cast<IntegerAttr>(c.getValue())) scalVar[c.getResult()] = I(ia.getInt());
        } else if (auto sp = dyn_cast<SplatOp>(op)) {
          if (isElemF32(sp.getType())) {
            scalVar[sp.getResult()] = scalVar.count(sp.getInput()) ? scalVar[sp.getInput()] : "0.0f";
            if (zeroScalVals.count(sp.getInput())) zeroScalVals.insert(sp.getResult());
          }
        }
        else if (isa<arith::ExtFOp, arith::TruncFOp>(op)) { if (vecVar.count(op.getOperand(0))) vecVar[op.getResult(0)] = vecVar[op.getOperand(0)]; else if (scalVar.count(op.getOperand(0))) scalVar[op.getResult(0)] = scalVar[op.getOperand(0)]; }
        else if (auto ld = dyn_cast<LoadOp>(op)) {
          auto it = memToIdx.find(ld.getBase()); if (it == memToIdx.end()) continue;
          const auto &sb = bufs[it->second];
          if (sb.isCoeff) {
            if (sb.numSlots <= 32 && staticUnroll) {
              int64_t iv0v = std::strtoll(i0.c_str(), nullptr, 10), iv1v = std::strtoll(i1.c_str(), nullptr, 10);
              int64_t rel = ctx.evalConstOffset(ld.getOffset(), iv0v, iv1v) - sb.minRel;
              if (rel >= 0 && rel < sb.numSlots) { scalVar[ld.getResult()] = "c_" + sb.name + "_" + I(rel); continue; }
            }
            std::string nm = nS(); cb.line("float " + nm + "=static_cast<float>(ub_" + sb.name + "[(" + ctx.evalI64(ld.getOffset(), "0", i0, i1) + "-" + I(sb.minRel) + "LL)]);"); scalVar[ld.getResult()] = nm;
          }
          else {
            std::string sl = (sb.ivAxis == 0) ? i0 : ((sb.ivAxis == 1) ? i1 : "0");
            if (sb.hoist) { vecVar[ld.getResult()] = "hr_" + sb.name + "_" + sl; continue; }
            std::string nm = nV(); emitLoadVec(nm, sb, "ub_" + sb.name + "+(" + sl + ")*SLOT_STRIDE+i"); vecVar[ld.getResult()] = nm;
          }
        } else if (auto o = dyn_cast<arith::MulFOp>(op)) {
          if (o.getResult().hasOneUse() && isa<arith::AddFOp>(*o.getResult().user_begin()) && ((scalVar.count(o.getLhs()) && vecVar.count(o.getRhs())) || (scalVar.count(o.getRhs()) && vecVar.count(o.getLhs())))) continue;
          std::string nm = nV();
          if (scalVar.count(o.getLhs()) && vecVar.count(o.getRhs())) { for (int h = 0; h < nH; ++h) cb.line("vector_float " + L(nm, h) + "; asc_mul_scalar(" + L(nm, h) + "," + L(vecVar[o.getRhs()], h) + "," + scalVar[o.getLhs()] + "," + mV + ");"); }
          else if (scalVar.count(o.getRhs()) && vecVar.count(o.getLhs())) { for (int h = 0; h < nH; ++h) cb.line("vector_float " + L(nm, h) + "; asc_mul_scalar(" + L(nm, h) + "," + L(vecVar[o.getLhs()], h) + "," + scalVar[o.getRhs()] + "," + mV + ");"); }
          else { std::string a = getV(o.getLhs()), b = getV(o.getRhs()); for (int h = 0; h < nH; ++h) cb.line("vector_float " + L(nm, h) + "; asc_mul(" + L(nm, h) + "," + L(a, h) + "," + L(b, h) + "," + mV + ");"); }
          vecVar[o.getResult()] = nm;
        } else if (auto o = dyn_cast<arith::AddFOp>(op)) {
          auto tryAxpy = [&](Value accV, Value mulV) {
            auto m = mulV.getDefiningOp<arith::MulFOp>(); if (!m || !vecVar.count(accV)) return false;
            std::string w, x;
            if (scalVar.count(m.getLhs()) && vecVar.count(m.getRhs())) { w = scalVar[m.getLhs()]; x = vecVar[m.getRhs()]; }
            else if (scalVar.count(m.getRhs()) && vecVar.count(m.getLhs())) { w = scalVar[m.getRhs()]; x = vecVar[m.getLhs()]; } else return false;
            std::string accNm = vecVar[accV];
            if (uninitZeroAccs.erase(accNm)) {
              for (int h = 0; h < nH; ++h) cb.line("asc_mul_scalar(" + L(accNm, h) + "," + L(x, h) + "," + w + "," + mV + ");");
            } else {
              for (int h = 0; h < nH; ++h) cb.line("asc_axpy(" + L(accNm, h) + "," + L(x, h) + "," + w + "," + mV + ");");
            }
            vecVar[o.getResult()] = accNm; return true;
          };
          if (tryAxpy(o.getLhs(), o.getRhs()) || tryAxpy(o.getRhs(), o.getLhs())) continue;
          std::string nm = nV(), a = getV(o.getLhs()), b = getV(o.getRhs());
          for (int h = 0; h < nH; ++h) cb.line("vector_float " + L(nm, h) + "; asc_add(" + L(nm, h) + "," + L(a, h) + "," + L(b, h) + "," + mV + ");");
          vecVar[o.getResult()] = nm;
        } else if (auto o = dyn_cast<arith::SubFOp>(op)) {
          std::string nm = nV(), a = getV(o.getLhs()), b = getV(o.getRhs());
          for (int h = 0; h < nH; ++h) cb.line("vector_float " + L(nm, h) + "; asc_sub(" + L(nm, h) + "," + L(a, h) + "," + L(b, h) + "," + mV + ");");
          vecVar[o.getResult()] = nm;
        } else if (auto f = dyn_cast<scf::ForOp>(op)) {
          auto lb = f.getLowerBound().getDefiningOp<arith::ConstantIndexOp>(), ub = f.getUpperBound().getDefiningOp<arith::ConstantIndexOp>(), st = f.getStep().getDefiningOp<arith::ConstantIndexOp>();
          int64_t lbV = lb ? lb.value() : 0, ubV = ub ? ub.value() : 4, stV = st ? st.value() : 1;
          bool canUnroll = (staticUnroll && (ubV - lbV) <= 4 && stV > 0);
          llvm::SmallVector<std::string> accs;
          for (unsigned k = 0; k < f.getInitArgs().size(); ++k) {
            std::string an = nV();
            Value initArg = f.getInitArgs()[k];
            bool isZeroSplat = !vecVar.count(initArg) && zeroScalVals.count(initArg);
            if (canUnroll && isZeroSplat) {
              for (int h = 0; h < nH; ++h) cb.line("vector_float " + L(an, h) + ";");
              uninitZeroAccs.insert(an);
            } else {
              std::string iv = getV(initArg);
              for (int h = 0; h < nH; ++h) cb.line("vector_float " + L(an, h) + "=" + L(iv, h) + ";");
            }
            vecVar[f.getRegionIterArgs()[k]] = vecVar[f.getResult(k)] = an; accs.push_back(an);
          }
          auto copyYield = [&]() {
            if (auto yld = dyn_cast<scf::YieldOp>(f.getBody()->getTerminator()))
              for (unsigned k = 0; k < yld.getOperands().size() && k < accs.size(); ++k) {
                std::string yv = vecVar.count(yld.getOperand(k)) ? vecVar[yld.getOperand(k)] : getV(yld.getOperand(k));
                materializeIfUninit(yv);
                if (yv != accs[k]) { uninitZeroAccs.erase(accs[k]); for (int h = 0; h < nH; ++h) cb.line(L(accs[k], h) + "=" + L(yv, h) + ";"); }
                vecVar[f.getRegionIterArgs()[k]] = accs[k];
              }
          };
          if (canUnroll) {
            for (int64_t kv = lbV; kv < ubV; kv += stV) { emitBlk(*f.getBody(), (f.getInductionVar() == ctx.iv0) ? I(kv) : i0, (f.getInductionVar() == ctx.iv1) ? I(kv) : i1); copyYield(); }
            for (const auto &an : accs) materializeIfUninit(an);
          } else {
            std::string ivNm = (f.getInductionVar() == ctx.iv0) ? "iv0" : "iv1";
            cb.open("#pragma unroll\n    for (int32_t " + ivNm + "=" + I(lbV) + ";" + ivNm + "<" + I(ubV) + ";" + ivNm + "+=" + I(stV) + ")");
            emitBlk(*f.getBody(), (f.getInductionVar() == ctx.iv0) ? ivNm : i0, (f.getInductionVar() == ctx.iv1) ? ivNm : i1);
            copyYield();
            cb.close();
          }
        } else if (auto st = dyn_cast<StoreOp>(op)) {
          auto it = memToIdx.find(st.getBase()); if (it == memToIdx.end()) continue;
          const auto &sb = bufs[it->second]; std::string sl = (sb.ivAxis == 0) ? i0 : ((sb.ivAxis == 1) ? i1 : "0"), ptr = "ub_" + sb.name + "+(" + sl + ")*SLOT_STRIDE+i", v = getV(st.getValue());
          if (wide128) { std::string oe = nV(), oo = nV(); cb.line(vTy16 + " " + oe + "=" + frF16 + "(" + v + "_e,m32,ASC_POSITION_EVEN), " + oo + "=" + frF16 + "(" + v + "_o,m32,ASC_POSITION_ODD); asc_storealign(" + ptr + ",reinterpret_cast<" + vTy16 + ">(asc_or(reinterpret_cast<vector_uint16_t>(" + oe + "),reinterpret_cast<vector_uint16_t>(" + oo + "),m16)),m16);"); }
          else cb.line((sb.cType == "bfloat16_t" ? "phylon_store_bf16" : sb.cType == "half" ? "phylon_store_f16" : "asc_storealign") + std::string("(") + ptr + "," + v + ",mask);");
        }
      }
    };
    emitBlk(fn.front(), "0", "0");
  };

  if (all16) { cb.line("uint32_t c16=128u, c32=64u; vector_bool m16=asc_update_mask_b16(c16), m32=asc_update_mask_b32(c32);"); cb.open("for (; i+128<=cur_d; i+=128)"); emitLoopBody(true); cb.close(); }
  cb.open("for (; i<cur_d; i+=64)"); cb.line("uint32_t rem=static_cast<uint32_t>((cur_d-i)<64?(cur_d-i):64); vector_bool mask=asc_update_mask_b32(rem);"); emitLoopBody(false); cb.close(); cb.close(); cb.line();

  cb.open(buildRawEntrySig(fnName, allParams));
  cb.line("asc_init(); constexpr int32_t CHUNK_D=" + I(chunkD) + ";");
  int64_t ubOff = 0;
  for (int64_t s = 0; s < stages; ++s) for (size_t bi = 0; bi < bufs.size(); ++bi) {
    const auto &sb = bufs[bi]; if (sb.isCoeff) continue;
    if (sb.aliasOf >= 0) {
      cb.line("__ubuf__ " + sb.cType + "* ub_" + sb.name + "_s" + I(s) + "=ub_" + bufs[sb.aliasOf].name + "_s" + I(s) + ";");
    } else {
      cb.line("__ubuf__ " + sb.cType + "* ub_" + sb.name + "_s" + I(s) + "=(__ubuf__ " + sb.cType + "*)" + I(ubOff) + ";");
      ubOff += alignUpBytes(sb.numSlots * chunkD * sb.elemBytes, kUbAlignBytes);
    }
  }
  for (const auto &sb : bufs) if (sb.isCoeff) {
    cb.line("__ubuf__ " + sb.cType + "* ub_c_" + sb.name + "=(__ubuf__ " + sb.cType + "*)" + I(ubOff) + ";");
    ubOff += alignUpBytes(kCB * sb.numSlots * sb.elemBytes, kUbAlignBytes);
  }
  cb.line("int32_t bid=static_cast<int32_t>(block_idx), grid=static_cast<int32_t>(block_num), n_tok=" + nTokArg + ", d_dim=" + dDimArg + ", chunks_per_tok=(d_dim+CHUNK_D-1)/CHUNK_D;");
  cb.line("int32_t eff_chunk=(chunks_per_tok>1)?(((d_dim+chunks_per_tok-1)/chunks_per_tok+127)&~127):CHUNK_D; if (eff_chunk>CHUNK_D) eff_chunk=CHUNK_D;");
  cb.line("int32_t tok_base=n_tok/grid, tok_rem=n_tok%grid, tok_start=bid*tok_base+(bid<tok_rem?bid:tok_rem), tok_end=tok_start+tok_base+(bid<tok_rem?1:0), step=0;");
  bool decDB = (stages == 2 && !inPlace && !anyAliased);
  emitDbSync(cb, stages, decDB, true);
  cb.open("for (int32_t tb=tok_start; tb<tok_end; tb+=" + I(kCB) + ")");
  cb.line("int32_t te=(tb+" + I(kCB) + "<tok_end)?(tb+" + I(kCB) + "):tok_end, b_cnt=te-tb;");
  if (hasCoeff) {
    cb.line("asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(3)); asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(3));");
    for (const auto &sb : bufs) if (sb.isCoeff && sb.isInput) {
      std::string o0 = "(" + ctx.evalI64(sb.sampleBaseVal, "tb", "0", "0") + "+" + I(sb.minRel) + "LL)", rs = "(" + ctx.evalI64(sb.sampleBaseVal, "(tb+1)", "0", "0") + "-" + ctx.evalI64(sb.sampleBaseVal, "tb", "0", "0") + ")";
      cb.line("if (" + rs + "==" + I(sb.numSlots) + "LL) asc_copy_gm2ub_align((__ubuf__ uint8_t*)ub_c_" + sb.name + ",(__gm__ uint8_t*)(" + sb.name + "+" + o0 + "),static_cast<uint32_t>(b_cnt*" + I(sb.numSlots * sb.elemBytes) + ")); else for (int32_t j=0;j<b_cnt;++j) asc_copy_gm2ub_align((__ubuf__ uint8_t*)(ub_c_" + sb.name + "+j*" + I(sb.numSlots) + "),(__gm__ uint8_t*)(" + sb.name + "+" + o0 + "+static_cast<int64_t>(j)*" + rs + "),static_cast<uint32_t>(" + I(sb.numSlots * sb.elemBytes) + "));");
    }
    cb.line("asc_sync_notify(PIPE_MTE2,PIPE_S,static_cast<event_t>(3)); asc_sync_wait(PIPE_MTE2,PIPE_S,static_cast<event_t>(3));");
  }
  cb.open("for (int32_t tok=tb; tok<te; ++tok)");
  cb.open("for (int32_t ch=0; ch<chunks_per_tok; ++ch, ++step)");
  cb.line("int32_t s=" + std::string(stages == 2 ? "(step&1)" : "0") + ";");
  for (const auto &sb : bufs)
    cb.line("__ubuf__ " + sb.cType + "* ub_" + sb.name + "=" + (sb.isCoeff ? ("ub_c_" + sb.name + "+(tok-tb)*" + I(sb.numSlots)) : (stages == 2 ? ("s?ub_" + sb.name + "_s1:ub_" + sb.name + "_s0") : ("ub_" + sb.name + "_s0"))) + ";");
  cb.line("int64_t d0=static_cast<int64_t>(ch)*eff_chunk; int32_t rem_d=d_dim-static_cast<int32_t>(d0), cur_d=(rem_d<eff_chunk)?rem_d:eff_chunk; bool full_tok=(chunks_per_tok==1&&(d_dim&127)==0); int32_t slot_st=full_tok?d_dim:eff_chunk; " + std::string(decDB ? "asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(s));" : "asc_sync_wait(PIPE_MTE3,PIPE_MTE2,static_cast<event_t>(s));"));
  for (const auto &sb : bufs) if (sb.isInput && !sb.isCoeff) {
    if (sb.numSlots > 1) {
      std::string b0 = ctx.evalI64(sb.sampleBaseVal, "tok", "0", "0");
      std::string b1 = ctx.evalI64(sb.sampleBaseVal, "tok", sb.ivAxis == 0 ? "1" : "0", sb.ivAxis == 1 ? "1" : "0");
      cb.open("if (full_tok && ((" + b1 + "-" + b0 + ")==static_cast<int64_t>(d_dim)))");
      cb.line("asc_copy_gm2ub_align((__ubuf__ uint8_t*)ub_" + sb.name + ",(__gm__ uint8_t*)(" + sb.name + "+" + b0 + "),1,static_cast<uint32_t>(d_dim*" + I(sb.numSlots * sb.elemBytes) + "),0,0,false,asc_load_l2_cache_mode::NOTALLOC_KEEP,0,0);");
      cb.close(); cb.open("else if (((cur_d*" + I(sb.elemBytes) + ")&31)==0 && ((" + b1 + "-" + b0 + ")==static_cast<int64_t>(d_dim)))");
      cb.line("asc_copy_gm2ub_align((__ubuf__ uint8_t*)ub_" + sb.name + ",(__gm__ uint8_t*)(" + sb.name + "+" + b0 + "+d0)," + I(sb.numSlots) + ",static_cast<uint32_t>(cur_d*" + I(sb.elemBytes) + "),0,0,false,asc_load_l2_cache_mode::NOTALLOC_KEEP,static_cast<uint64_t>(d_dim)*" + I(sb.elemBytes) + ",static_cast<uint32_t>(slot_st*" + I(sb.elemBytes) + "));");
      cb.close(); cb.open("else");
      for (int64_t sl = 0; sl < sb.numSlots; ++sl)
        cb.line("asc_copy_gm2ub_align((__ubuf__ uint8_t*)(ub_" + sb.name + "+" + I(sl) + "*slot_st),(__gm__ uint8_t*)(" + sb.name + "+(" + ctx.evalI64(sb.sampleBaseVal, "tok", sb.ivAxis == 0 ? I(sl) : "0", sb.ivAxis == 1 ? I(sl) : "0") + "+d0)),1,static_cast<uint32_t>(cur_d*" + I(sb.elemBytes) + "),0,0,false,asc_load_l2_cache_mode::NOTALLOC_KEEP,0,0);");
      cb.close();
    } else {
      cb.line("asc_copy_gm2ub_align((__ubuf__ uint8_t*)ub_" + sb.name + ",(__gm__ uint8_t*)(" + sb.name + "+(" + ctx.evalI64(sb.sampleBaseVal, "tok", "0", "0") + "+d0)),1,static_cast<uint32_t>(cur_d*" + I(sb.elemBytes) + "),0,0,false,asc_load_l2_cache_mode::NOTALLOC_KEEP,0,0);");
    }
  }
  cb.line("asc_sync_notify(PIPE_MTE2,PIPE_V,static_cast<event_t>(s)); asc_sync_wait(PIPE_MTE2,PIPE_V,static_cast<event_t>(s));" + std::string(decDB ? " asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(s));" : ""));
  std::ostringstream vc; vc << "asc_vf_call<" << vfName << ">("; for (const auto &sb : bufs) vc << "ub_" << sb.name << ","; cb.line(vc.str() + "cur_d,slot_st);");
  cb.line((decDB ? "asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(s)); " : "") + std::string("asc_sync_notify(PIPE_V,PIPE_MTE3,static_cast<event_t>(s)); asc_sync_wait(PIPE_V,PIPE_MTE3,static_cast<event_t>(s));"));
  for (const auto &sb : bufs) if (sb.isOutput) {
    if (sb.numSlots > 1) {
      std::string b0 = ctx.evalI64(sb.sampleBaseVal, "tok", "0", "0");
      std::string b1 = ctx.evalI64(sb.sampleBaseVal, "tok", sb.ivAxis == 0 ? "1" : "0", sb.ivAxis == 1 ? "1" : "0");
      cb.open("if (full_tok && ((" + b1 + "-" + b0 + ")==static_cast<int64_t>(d_dim)))");
      cb.line("asc_copy_ub2gm_align((__gm__ uint8_t*)(" + sb.name + "+" + b0 + "),(__ubuf__ uint8_t*)ub_" + sb.name + ",1,static_cast<uint32_t>(d_dim*" + I(sb.numSlots * sb.elemBytes) + ")," + l2StoreModeToEnum(l2S) + ",0,0);");
      cb.close(); cb.open("else if (((cur_d*" + I(sb.elemBytes) + ")&31)==0 && ((" + b1 + "-" + b0 + ")==static_cast<int64_t>(d_dim)))");
      cb.line("asc_copy_ub2gm_align((__gm__ uint8_t*)(" + sb.name + "+" + b0 + "+d0),(__ubuf__ uint8_t*)ub_" + sb.name + "," + I(sb.numSlots) + ",static_cast<uint32_t>(cur_d*" + I(sb.elemBytes) + ")," + l2StoreModeToEnum(l2S) + ",static_cast<uint64_t>(d_dim)*" + I(sb.elemBytes) + ",static_cast<uint32_t>(slot_st*" + I(sb.elemBytes) + "));");
      cb.close(); cb.open("else");
      for (int64_t sl = 0; sl < sb.numSlots; ++sl)
        cb.line("asc_copy_ub2gm_align((__gm__ uint8_t*)(" + sb.name + "+(" + ctx.evalI64(sb.sampleBaseVal, "tok", sb.ivAxis == 0 ? I(sl) : "0", sb.ivAxis == 1 ? I(sl) : "0") + "+d0)),(__ubuf__ uint8_t*)(ub_" + sb.name + "+" + I(sl) + "*slot_st),1,static_cast<uint32_t>(cur_d*" + I(sb.elemBytes) + ")," + l2StoreModeToEnum(l2S) + ",0,0);");
      cb.close();
    } else {
      cb.line("asc_copy_ub2gm_align((__gm__ uint8_t*)(" + sb.name + "+(" + ctx.evalI64(sb.sampleBaseVal, "tok", "0", "0") + "+d0)),(__ubuf__ uint8_t*)ub_" + sb.name + ",1,static_cast<uint32_t>(cur_d*" + I(sb.elemBytes) + ")," + l2StoreModeToEnum(l2S) + ",0,0);");
    }
  }
  cb.line(decDB ? "asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(s));" : "asc_sync_notify(PIPE_MTE3,PIPE_MTE2,static_cast<event_t>(s));");
  cb.close(); cb.close(); cb.close();
  emitDbSync(cb, stages, decDB, false);
  cb.close();
  return finishVec(cb, fnName, "simd", "strided_stream_mix", stages, chunkD, 0, 1, ubOff, kUbSimdCeilingBytes, 0, 0, all16 ? 128 : 64, l2S,
                   "mhc", "asc950_simd_strided_stream_mix", "emit_simd_db_strided_stream_mix",
                   "emitted decoupled double-buffered 248 KiB 128-wide SimdVF strided stream-mix kernel (hoisted loads + unrolled asc_axpy)",
                   "{\"vector_mode\":\"simd\",\"used_ub_bytes\":" + I(ubOff) + ",\"stages\":" + I(stages) + ",\"chunk_d\":" + I(chunkD) + "}");
}

// General 1D-Grid Small-Tensor Recursive scf.for Emitter (SimtVF, 0 UB, #47 Fix #2)
EmitterResult emitGeneralScfSimtKernel(func::FuncOp fn, DictionaryAttr sched) {
  std::string fnName = sanitizeIdent(fn.getSymName());
  int64_t simtT = (sched && sched.getAs<IntegerAttr>("simt_threads") && sched.getAs<IntegerAttr>("simt_threads").getInt() > 0)
                      ? std::clamp<int64_t>(sched.getAs<IntegerAttr>("simt_threads").getInt(), 32, 512) : 256;
  llvm::SmallVector<std::pair<BlockArgument, std::string>> allParams; llvm::DenseMap<Value, std::string> argName, bufType; int sIdx = 0;
  collectRawParams(fn, allParams, argName, bufType, sIdx);
  Value pid0Val; std::string totalPid = (sIdx > 0) ? "arg_0" : "grid";
  fn.walk([&](ProgramIdOp pid) { if (pid.getAxis() == 0) pid0Val = pid.getResult(); });
  fn.walk([&](arith::CmpIOp cmp) { if (cmp.getLhs() == pid0Val && argName.count(cmp.getRhs())) totalPid = argName[cmp.getRhs()]; });

  AscCodeBuilder cb;
  cb.line("// Generated by Tenon MLIR 18.1.8 Ascend 950DT (dav-3510) AscVectorEmitter [general_scf_program SimtVF]");
  cb.line("#include \"c_api/asc_simd.h\"\n#include \"simt_api/asc_simt.h\"\n#include \"simt_api/asc_bf16.h\"\n#include \"simt_api/asc_fp16.h\"\n");
  std::string vfName = fnName + "_vf"; std::ostringstream vs; vs << "__simt_vf__ __launch_bounds__(" << simtT << ") inline void " << vfName << "(";
  for (const auto &p : allParams) vs << rawParamDecl(p) << ", ";
  cb.open(vs.str() + "int32_t bid, int32_t grid)");
  cb.line("int32_t tid=static_cast<int32_t>(threadIdx.x);");
  cb.open("for (int32_t pid0=bid*" + I(simtT) + "+tid; pid0<" + totalPid + "; pid0+=grid*" + I(simtT) + ")");

  llvm::DenseMap<Value, std::string> valMap = argName; if (pid0Val) valMap[pid0Val] = "pid0"; int tmpId = 0;
  auto nextV = [&]() { std::string r("t"); r += I(tmpId++); return r; };
  auto cElem = [](Type t) -> std::string { if (auto sh = dyn_cast<ShapedType>(t)) t = sh.getElementType(); return (t.isF32() || t.isBF16() || t.isF16()) ? "float" : (t.isInteger(1) ? "bool" : (t.isInteger(64) ? "int64_t" : "int32_t")); };
  auto nElems = [](Type t) -> int64_t { auto sh = dyn_cast<RankedTensorType>(t); return (sh && sh.hasStaticShape()) ? sh.getNumElements() : 0; };
  auto getE = [&](Value v, const std::string &idx) -> std::string { std::string nm = valMap.count(v) ? valMap[v] : "0"; return nElems(v.getType()) > 0 ? (nm + "[" + idx + "]") : nm; };

  std::function<void(Block &)> emitBlk = [&](Block &blk) {
    for (Operation &op : blk.getOperations()) {
      if (auto pid = dyn_cast<ProgramIdOp>(op)) valMap[pid.getResult()] = (pid.getAxis() == 0) ? "pid0" : "0";
      else if (auto c = dyn_cast<arith::ConstantOp>(op)) {
        if (auto fa = dyn_cast<FloatAttr>(c.getValue())) valMap[c.getResult()] = fmtFloat(fa.getValueAsDouble());
        else if (auto ia = dyn_cast<IntegerAttr>(c.getValue())) valMap[c.getResult()] = I(ia.getInt());
      } else if (auto ic = dyn_cast<arith::IndexCastOp>(op)) valMap[ic.getResult()] = "static_cast<int32_t>(" + getE(ic.getIn(), "0") + ")";
      else if (auto ar = dyn_cast<ArangeOp>(op)) {
        std::string nm = nextV(); int64_t len = ar.getEnd() - ar.getStart();
        cb.line("int32_t " + nm + "[" + I(len) + "]; for (int32_t _k=0;_k<" + I(len) + ";++_k) " + nm + "[_k]=" + I(ar.getStart()) + "+_k;"); valMap[ar.getResult()] = nm;
      } else if (auto sp = dyn_cast<SplatOp>(op)) {
        int64_t n = nElems(sp.getType()); std::string nm = nextV();
        cb.line(cElem(sp.getType()) + " " + nm + "[" + I(n) + "]; for (int32_t _k=0;_k<" + I(n) + ";++_k) " + nm + "[_k]=" + getE(sp.getInput(), "0") + ";"); valMap[sp.getResult()] = nm;
      } else if (auto ex = dyn_cast<ExpandDimsOp>(op)) valMap[ex.getResult()] = valMap.lookup(ex.getInput());
      else if (auto br = dyn_cast<BroadcastOp>(op)) {
        auto inSh = dyn_cast<RankedTensorType>(br.getInput().getType()), outSh = dyn_cast<RankedTensorType>(br.getType()); std::string nm = nextV();
        cb.line(cElem(outSh) + " " + nm + "[" + I(outSh.getNumElements()) + "];");
        if (inSh && inSh.getRank() == 2 && outSh.getRank() == 2) {
          int64_t R = outSh.getDimSize(0), C = outSh.getDimSize(1), iR = inSh.getDimSize(0), iC = inSh.getDimSize(1);
          cb.line("for (int32_t _r=0;_r<" + I(R) + ";++_r) for (int32_t _c=0;_c<" + I(C) + ";++_c) " + nm + "[_r*" + I(C) + "+_c]=" + getE(br.getInput(), std::string(iR == 1 ? "0" : "_r") + "*" + I(iC) + "+" + (iC == 1 ? "0" : "_c")) + ";");
        } else { int64_t nIn = inSh ? inSh.getNumElements() : 1; cb.line("for (int32_t _k=0;_k<" + I(outSh.getNumElements()) + ";++_k) " + nm + "[_k]=" + getE(br.getInput(), nIn == 1 ? "0" : "_k") + ";"); }
        valMap[br.getResult()] = nm;
      } else if (auto ld = dyn_cast<LoadOp>(op)) {
        std::string base = argName.lookup(ld.getBase()), nm = nextV(); int64_t n = nElems(ld.getResult().getType());
        auto rhs = [&](const std::string &k) { std::string v = "static_cast<float>(" + base + "[static_cast<int64_t>(" + getE(ld.getOffset(), k) + ")])"; return ld.getMask() ? ("(" + getE(ld.getMask(), k) + ")?" + v + ":(" + (ld.getOther() ? getE(ld.getOther(), k) : "0.0f") + ")") : v; };
        cb.line(n > 0 ? ("float " + nm + "[" + I(n) + "]; for (int32_t _k=0;_k<" + I(n) + ";++_k) " + nm + "[_k]=" + rhs("_k") + ";") : ("float " + nm + "=" + rhs("0") + ";"));
        valMap[ld.getResult()] = nm;
      } else if (auto st = dyn_cast<StoreOp>(op)) {
        std::string base = argName.lookup(st.getBase()), bty = bufType.count(st.getBase()) ? bufType.lookup(st.getBase()) : "float"; int64_t n = nElems(st.getValue().getType());
        auto stmt = [&](const std::string &k) { std::string s = base + "[static_cast<int64_t>(" + getE(st.getOffset(), k) + ")]=static_cast<" + bty + ">(" + getE(st.getValue(), k) + ");"; return st.getMask() ? ("if (" + getE(st.getMask(), k) + ") " + s) : s; };
        cb.line(n > 0 ? ("for (int32_t _k=0;_k<" + I(n) + ";++_k) { " + stmt("_k") + " }") : stmt("0"));
      } else if (auto red = dyn_cast<ReduceOp>(op)) {
        auto inSh = dyn_cast<RankedTensorType>(red.getInput().getType());
        int64_t R = (inSh.getRank() == 2) ? inSh.getDimSize(0) : 1, C = (inSh.getRank() == 2) ? inSh.getDimSize(1) : inSh.getDimSize(0), nOut = nElems(red.getType());
        std::string kind = red.getKind().str(), initL = (kind == "max") ? "-1.0e30f" : (kind == "min" ? "1.0e30f" : "0.0f"), nm = nextV();
        auto step = [&](const std::string &a, const std::string &e) { return kind == "max" ? (a + "=fmaxf(" + a + "," + e + ");") : (kind == "min" ? (a + "=fminf(" + a + "," + e + ");") : (a + "+=" + e + ";")); };
        cb.line(nOut > 0 ? ("float " + nm + "[" + I(nOut) + "];") : ("float " + nm + "=" + initL + ";"));
        if (inSh.getRank() == 2 && red.getAxis() == 1) cb.line("for (int32_t _r=0;_r<" + I(R) + ";++_r){float _a=" + initL + ";for (int32_t _c=0;_c<" + I(C) + ";++_c){" + step("_a", getE(red.getInput(), "_r*" + I(C) + "+_c")) + "}" + nm + "[_r]=_a;}");
        else if (inSh.getRank() == 2 && red.getAxis() == 0) cb.line("for (int32_t _c=0;_c<" + I(C) + ";++_c){float _a=" + initL + ";for (int32_t _r=0;_r<" + I(R) + ";++_r){" + step("_a", getE(red.getInput(), "_r*" + I(C) + "+_c")) + "}" + nm + "[_c]=_a;}");
        else cb.line("for (int32_t _k=0;_k<" + I(C) + ";++_k){" + step(nm, getE(red.getInput(), "_k")) + "}");
        valMap[red.getResult()] = nm;
      } else if (auto f = dyn_cast<scf::ForOp>(op)) {
        std::string ivNm = nextV(); llvm::SmallVector<std::pair<std::string, int64_t>> accs;
        for (unsigned k = 0; k < f.getInitArgs().size(); ++k) {
          Value iv = f.getInitArgs()[k]; int64_t n = nElems(iv.getType()); std::string an = nextV(), ct = cElem(iv.getType());
          cb.line(n > 0 ? (ct + " " + an + "[" + I(n) + "]; for (int32_t _k=0;_k<" + I(n) + ";++_k) " + an + "[_k]=" + getE(iv, "_k") + ";") : (ct + " " + an + "=" + getE(iv, "0") + ";"));
          valMap[f.getRegionIterArgs()[k]] = valMap[f.getResult(k)] = an; accs.push_back({an, n});
        }
        valMap[f.getInductionVar()] = ivNm;
        cb.open("for (int32_t " + ivNm + "=" + getE(f.getLowerBound(), "0") + ";" + ivNm + "<" + getE(f.getUpperBound(), "0") + ";" + ivNm + "+=" + getE(f.getStep(), "0") + ")");
        emitBlk(*f.getBody());
        if (auto yld = dyn_cast<scf::YieldOp>(f.getBody()->getTerminator()))
          for (unsigned k = 0; k < yld.getOperands().size() && k < accs.size(); ++k)
            cb.line(accs[k].second > 0 ? ("for (int32_t _k=0;_k<" + I(accs[k].second) + ";++_k) " + accs[k].first + "[_k]=" + getE(yld.getOperand(k), "_k") + ";") : (accs[k].first + "=" + getE(yld.getOperand(k), "0") + ";"));
        cb.close();
      } else if (op.getNumResults() == 1 && !isa<scf::YieldOp, func::ReturnOp>(op)) {
        Value rv = op.getResult(0); int64_t n = nElems(rv.getType()); std::string nm = nextV(), ct = cElem(rv.getType());
        auto expr = [&](const std::string &x) -> std::string {
          auto a = [&]() { return getE(op.getOperand(0), x); }; auto b = [&]() { return getE(op.getOperand(1), x); };
          if (isa<arith::AddFOp, arith::AddIOp>(op)) return a() + "+" + b(); else if (isa<arith::SubFOp, arith::SubIOp>(op)) return a() + "-" + b();
          if (isa<arith::MulFOp, arith::MulIOp>(op)) return a() + "*" + b(); else if (isa<arith::DivFOp, arith::DivSIOp, arith::DivUIOp>(op)) return "(" + a() + "/" + b() + ")";
          if (isa<arith::RemSIOp, arith::RemUIOp>(op)) return "(" + a() + "%" + b() + ")"; else if (isa<arith::XOrIOp>(op)) return "(" + a() + "^" + b() + ")";
          if (isa<arith::ShLIOp>(op)) return "(" + a() + "<<" + b() + ")"; else if (isa<arith::ShRSIOp, arith::ShRUIOp>(op)) return "(" + a() + ">>" + b() + ")";
          if (isa<arith::MaximumFOp>(op)) return "fmaxf(" + a() + "," + b() + ")"; else if (isa<arith::MinimumFOp>(op)) return "fminf(" + a() + "," + b() + ")";
          if (isa<arith::FPToSIOp, arith::TruncIOp>(op)) return "static_cast<int32_t>(" + a() + ")"; else if (isa<arith::ExtSIOp>(op)) return "static_cast<int64_t>(" + a() + ")";
          if (isa<arith::NegFOp>(op)) return "-(" + a() + ")"; else if (isa<arith::AndIOp>(op)) return "(" + a() + "&&" + b() + ")"; else if (isa<arith::OrIOp>(op)) return "(" + a() + "||" + b() + ")";
          if (auto o = dyn_cast<arith::CmpIOp>(op)) return "(" + getE(o.getLhs(), x) + cmpIPredToC(o.getPredicate()) + getE(o.getRhs(), x) + ")";
          if (auto o = dyn_cast<arith::CmpFOp>(op)) return "(" + getE(o.getLhs(), x) + cmpFPredToC(o.getPredicate()) + getE(o.getRhs(), x) + ")";
          if (auto o = dyn_cast<arith::SelectOp>(op)) return "(" + getE(o.getCondition(), x) + "?" + getE(o.getTrueValue(), x) + ":" + getE(o.getFalseValue(), x) + ")";
          if (isa<arith::ExtFOp, arith::SIToFPOp>(op)) return "static_cast<float>(" + a() + ")"; else if (isa<arith::TruncFOp>(op)) return a();
          if (isa<math::ExpOp>(op)) return "expf(" + a() + ")"; else if (isa<math::RsqrtOp>(op)) return "rsqrtf(" + a() + ")"; else if (isa<math::SqrtOp>(op)) return "sqrtf(" + a() + ")";
          if (isa<math::LogOp>(op)) return "logf(" + a() + ")"; else if (isa<math::TanhOp>(op)) return "tanhf(" + a() + ")"; else if (isa<math::AbsFOp>(op)) return "fabsf(" + a() + ")";
          return "0";
        };
        cb.line(n > 0 ? (ct + " " + nm + "[" + I(n) + "]; for (int32_t _k=0;_k<" + I(n) + ";++_k) " + nm + "[_k]=" + expr("_k") + ";") : (ct + " " + nm + "=" + expr("0") + ";"));
        valMap[rv] = nm;
      }
    }
  };
  emitBlk(fn.front()); cb.close(); cb.close(); cb.line();

  emitRawSimtLaunch(cb, fnName, vfName, simtT, allParams);
  return finishVec(cb, fnName, "simt", "general_scf_program", 1, 0, 0, 1, 0, kUbSimtCeilingBytes, 0, simtT, 4, 4,
                   "general_scf", "asc950_simt_general_scf_program", "emit_simt_general_scf_1t_per_pid",
                   "emitted general recursive scf.for small-tensor SimtVF kernel (0 UB)",
                   "{\"vector_mode\":\"simt\",\"used_ub_bytes\":0,\"simt_threads\":" + I(simtT) + "}");
}

// General 2D-Grid Coalesced Tile SIMT Emitter (kb_tri_mask_2d_kernel & arbitrary 2D masked tiles, 0 UB)
EmitterResult emitGeneral2DGridSimtKernel(func::FuncOp fn, DictionaryAttr sched) {
  std::string fnName = sanitizeIdent(fn.getSymName());
  int64_t simtT = (sched && sched.getAs<IntegerAttr>("simt_threads") && sched.getAs<IntegerAttr>("simt_threads").getInt() > 0)
                      ? std::clamp<int64_t>(sched.getAs<IntegerAttr>("simt_threads").getInt(), 32, 512) : 256;
  llvm::SmallVector<std::pair<BlockArgument, std::string>> allParams; llvm::DenseMap<Value, std::string> argName, bufType; int sIdx = 0;
  collectRawParams(fn, allParams, argName, bufType, sIdx);
  Value pid0Val, pid1Val; int64_t bm = 64, bn = 64;
  if (auto cs = fn->getAttrOfType<DictionaryAttr>("tenon.constexprs")) { if (auto a = cs.getAs<IntegerAttr>("BM")) bm = a.getInt(); if (auto a = cs.getAs<IntegerAttr>("BN")) bn = a.getInt(); }
  std::function<bool(Value, Value)> usesPid = [&](Value x, Value t) -> bool {
    if (!x || !t) return false; else if (x == t) return true;
    Operation *d = x.getDefiningOp(); if (!d || isa<arith::ConstantOp, ProgramIdOp, ArangeOp>(d)) return false;
    for (Value o : d->getOperands()) { if (usesPid(o, t)) return true; }
    return false;
  };
  std::function<bool(Value, uint64_t)> feedsExpAxis = [&](Value x, uint64_t ax) -> bool {
    for (Operation *u : x.getUsers()) if ((isa<ExpandDimsOp>(u) && cast<ExpandDimsOp>(u).getAxis() == ax) || (isa<arith::AddIOp, arith::SubIOp, arith::MulIOp>(u) && feedsExpAxis(u->getResult(0), ax))) return true;
    return false;
  };
  std::string mBound = (sIdx > 0) ? "arg_0" : "64", nBound = (sIdx > 1) ? "arg_1" : mBound;
  fn.walk([&](ProgramIdOp pid) { if (pid.getAxis() == 0) pid0Val = pid.getResult(); else if (pid.getAxis() == 1) pid1Val = pid.getResult(); });
  fn.walk([&](arith::CmpIOp cmp) {
    if (cmp.getPredicate() != arith::CmpIPredicate::slt) return;
    Value rhs = cmp.getRhs(); if (auto sp = rhs.getDefiningOp<SplatOp>()) rhs = sp.getInput();
    if (!argName.count(rhs)) return;
    if (usesPid(cmp.getLhs(), pid0Val)) mBound = argName[rhs];
    else if (usesPid(cmp.getLhs(), pid1Val)) nBound = argName[rhs];
  });

  AscCodeBuilder cb;
  cb.line("// Generated by Tenon MLIR 18.1.8 Ascend 950DT (dav-3510) AscVectorEmitter [general_2d_simt]");
  cb.line("#include \"c_api/asc_simd.h\"\n#include \"simt_api/asc_simt.h\"\n#include \"simt_api/asc_bf16.h\"\n#include \"simt_api/asc_fp16.h\"\n");
  std::string vfName = fnName + "_vf"; std::ostringstream vs; vs << "__simt_vf__ __launch_bounds__(" << simtT << ") inline void " << vfName << "(";
  for (const auto &p : allParams) vs << rawParamDecl(p) << ", ";
  cb.open(vs.str() + "int32_t bid, int32_t grid)");
  cb.line("int32_t tid=static_cast<int32_t>(threadIdx.x), tm_cnt=(" + mBound + "+" + I(bm - 1) + ")/" + I(bm) + ", tn_cnt=(" + nBound + "+" + I(bn - 1) + ")/" + I(bn) + ", total_tiles=tm_cnt*tn_cnt;");
  cb.open("for (int32_t tile=bid; tile<total_tiles; tile+=grid)");
  cb.line("int32_t pid0=tile/tn_cnt, pid1=tile-pid0*tn_cnt;");
  cb.open("for (int32_t _e=tid; _e<" + I(bm * bn) + "; _e+=" + I(simtT) + ")");
  cb.line("int32_t _rm=_e/" + I(bn) + ", _rn=_e-_rm*" + I(bn) + ";");
  llvm::DenseMap<Value, std::string> vm = argName; int tmpId = 0;
  auto getFor = [&](Value v, Operation *user) -> std::string {
    if (auto ar = v.getDefiningOp<ArangeOp>()) {
      bool isRow = (user && user->getNumResults() == 1 && feedsExpAxis(user->getResult(0), 1u) && !feedsExpAxis(user->getResult(0), 0u));
      if (!isRow && user) { for (Value o : user->getOperands()) if (o != v && usesPid(o, pid0Val)) isRow = true; }
      return (ar.getStart() == 0) ? (isRow ? "_rm" : "_rn") : ("(" + I(ar.getStart()) + "+" + std::string(isRow ? "_rm" : "_rn") + ")");
    }
    auto it = vm.find(v); return it != vm.end() ? it->second : "0";
  };
  auto get = [&](Value v) -> std::string { return getFor(v, nullptr); };
  auto bind = [&](Value res, const std::string &ty, const std::string &expr) { std::string v("v"); v += I(tmpId++); cb.line(ty + " " + v + "=" + expr + ";"); vm[res] = v; };
  auto isI64 = [](Type t) { if (auto sh = dyn_cast<ShapedType>(t)) t = sh.getElementType(); return t.isInteger(64); };
  for (Operation &op : fn.front().getOperations()) {
    if (auto pid = dyn_cast<ProgramIdOp>(op)) vm[pid.getResult()] = (pid.getAxis() == 0) ? "pid0" : "pid1";
    else if (isa<ArangeOp>(op)) continue;
    else if (op.getName().getStringRef() == "tenon_hl.iota") { vm[op.getResult(0)] = "_rn"; }
    else if (auto c = dyn_cast<arith::ConstantOp>(op)) {
      if (auto fa = dyn_cast<FloatAttr>(c.getValue())) vm[c.getResult()] = fmtFloat(fa.getValueAsDouble());
      else if (auto ia = dyn_cast<IntegerAttr>(c.getValue())) vm[c.getResult()] = I(ia.getInt());
    } else if (isa<SplatOp, BroadcastOp, ExpandDimsOp>(op)) vm[op.getResult(0)] = getFor(op.getOperand(0), &op);
    else if (auto ic = dyn_cast<arith::IndexCastOp>(op)) vm[ic.getResult()] = "static_cast<int32_t>(" + get(ic.getIn()) + ")";
    else if (auto o = dyn_cast<arith::ExtSIOp>(op)) bind(o.getResult(), "int64_t", "static_cast<int64_t>(" + get(o.getIn()) + ")");
    else if (auto o = dyn_cast<arith::TruncIOp>(op)) bind(o.getResult(), "int32_t", "static_cast<int32_t>(" + get(o.getIn()) + ")");
    else if (auto o = dyn_cast<arith::SIToFPOp>(op)) bind(o.getResult(), "float", "static_cast<float>(" + get(o.getIn()) + ")");
    else if (isa<arith::ExtFOp, arith::TruncFOp>(op)) vm[op.getResult(0)] = "static_cast<float>(" + get(op.getOperand(0)) + ")";
    else if (auto ld = dyn_cast<LoadOp>(op)) {
      std::string base = argName.lookup(ld.getBase()), bt = bufType.count(ld.getBase()) ? bufType.lookup(ld.getBase()) : "float";
      std::string rt = isElemF32(ld.getResult().getType()) ? "float" : bt;
      std::string valE = "static_cast<" + rt + ">(" + base + "[static_cast<int64_t>(" + get(ld.getOffset()) + ")])";
      bind(ld.getResult(), rt, ld.getMask() ? ("(" + get(ld.getMask()) + ")?" + valE + ":static_cast<" + rt + ">(" + (ld.getOther() ? get(ld.getOther()) : "0") + ")") : valE);
    } else if (auto st = dyn_cast<StoreOp>(op)) {
      std::string base = argName.lookup(st.getBase()), bt = bufType.count(st.getBase()) ? bufType.lookup(st.getBase()) : "float";
      std::string s = base + "[static_cast<int64_t>(" + get(st.getOffset()) + ")]=static_cast<" + bt + ">(" + get(st.getValue()) + ");";
      cb.line(st.getMask() ? ("if (" + get(st.getMask()) + ") { " + s + " }") : s);
    } else if (isa<arith::AddIOp, arith::SubIOp, arith::MulIOp, arith::DivSIOp, arith::RemSIOp>(op)) {
      const char *sym = isa<arith::AddIOp>(op) ? "+" : isa<arith::SubIOp>(op) ? "-" : isa<arith::MulIOp>(op) ? "*" : isa<arith::DivSIOp>(op) ? "/" : "%";
      std::string ty = isI64(op.getResult(0).getType()) ? "int64_t" : "int32_t";
      bind(op.getResult(0), ty, "static_cast<" + ty + ">(" + getFor(op.getOperand(0), &op) + ")" + sym + "static_cast<" + ty + ">(" + getFor(op.getOperand(1), &op) + ")");
    } else if (isa<arith::AddFOp, arith::SubFOp, arith::MulFOp, arith::DivFOp>(op)) {
      const char *sym = isa<arith::AddFOp>(op) ? "+" : isa<arith::SubFOp>(op) ? "-" : isa<arith::MulFOp>(op) ? "*" : "/";
      bind(op.getResult(0), "float", get(op.getOperand(0)) + sym + get(op.getOperand(1)));
    } else if (auto o = dyn_cast<arith::CmpIOp>(op)) bind(o.getResult(), "bool", "(" + get(o.getLhs()) + cmpIPredToC(o.getPredicate()) + get(o.getRhs()) + ")");
    else if (auto o = dyn_cast<arith::CmpFOp>(op)) bind(o.getResult(), "bool", "(" + get(o.getLhs()) + cmpFPredToC(o.getPredicate()) + get(o.getRhs()) + ")");
    else if (isa<arith::AndIOp>(op)) bind(op.getResult(0), "bool", "(" + get(op.getOperand(0)) + ")&&(" + get(op.getOperand(1)) + ")");
    else if (isa<arith::OrIOp>(op)) bind(op.getResult(0), "bool", "(" + get(op.getOperand(0)) + ")||(" + get(op.getOperand(1)) + ")");
    else if (auto o = dyn_cast<arith::SelectOp>(op)) bind(o.getResult(), isElemF32(o.getType()) ? "float" : (isI64(o.getType()) ? "int64_t" : "int32_t"), "(" + get(o.getCondition()) + ")?(" + get(o.getTrueValue()) + "):(" + get(o.getFalseValue()) + ")");
    else if (isa<arith::NegFOp>(op)) bind(op.getResult(0), "float", "-(" + get(op.getOperand(0)) + ")");
    else if (isa<arith::MaximumFOp, arith::MinimumFOp>(op)) bind(op.getResult(0), "float", std::string(isa<arith::MaximumFOp>(op) ? "fmaxf(" : "fminf(") + get(op.getOperand(0)) + "," + get(op.getOperand(1)) + ")");
    else if (isa<math::ExpOp, math::LogOp, math::SqrtOp, math::AbsFOp>(op)) bind(op.getResult(0), "float", std::string(isa<math::ExpOp>(op) ? "expf(" : isa<math::LogOp>(op) ? "logf(" : isa<math::SqrtOp>(op) ? "sqrtf(" : "fabsf(") + get(op.getOperand(0)) + ")");
  }
  cb.close(); cb.close(); cb.close(); cb.line();
  emitRawSimtLaunch(cb, fnName, vfName, simtT, allParams);
  return finishVec(cb, fnName, "simt", "general_2d_simt", 1, bm * bn, 0, 1, 0, kUbSimtCeilingBytes, 0, simtT, 1, 4,
                   "general_2d_simt", "asc950_simt_general_2d_grid", "emit_simt_general_2d_grid",
                   "emitted general 2D-grid coalesced SimtVF kernel (0 UB)",
                   "{\"vector_mode\":\"simt\",\"bm\":" + I(bm) + ",\"bn\":" + I(bn) + ",\"simt_threads\":" + I(simtT) + "}");
}

void emitSimtRowOpBody(const std::string &pk, DictionaryAttr vplan, const llvm::SmallVectorImpl<BufferBinding> &bufs, int64_t simtT, bool smallR, bool warpR, AscCodeBuilder &cb) {
  std::string in0 = bufs.front().name, out0 = bufs.back().name, in1 = bufs.size() >= 3 ? bufs[1].name : in0, outTy = bufs.back().cType;
  std::string forC = smallR ? "for (int32_t c=0; c<row_elems; ++c)" : (warpR ? "for (int32_t c=lane; c<row_elems; c+=32)" : ("for (int32_t c=tid; c<row_elems; c+=" + I(simtT) + ")"));
  auto finRed = [&](const std::string &var, const std::string &kind) -> std::string {
    if (smallR) return var;
    if (warpR) return std::string(kind == "max" ? "asc_reduce_max(" : (kind == "min" ? "asc_reduce_min(" : "asc_reduce_add(")) + var + ")";
    cb.line("ub_scratch[tid]=" + var + ";"); emitTreeReduce(cb, simtT, kind); return "ub_scratch[0]";
  };
  if (pk.rfind("norm_", 0) == 0) {
    std::string nk = (vplan && vplan.getAs<StringAttr>("norm_kind")) ? vplan.getAs<StringAttr>("norm_kind").getValue().str() : "rms_norm";
    double eps = (vplan && vplan.getAs<FloatAttr>("norm_eps")) ? vplan.getAs<FloatAttr>("norm_eps").getValueAsDouble() : 1e-5;
    if (nk == "layer_norm" || nk == "layer" || nk == "instance_norm" || nk == "group_norm" || nk == "batch_norm") {
      cb.line("float lsum=0.0f; " + forC + " lsum+=static_cast<float>(ub_" + in0 + "[r_off+c]);");
      std::string sVal = finRed("lsum", "sum");
      cb.line("float mean=" + sVal + "/static_cast<float>(row_elems), lvar=0.0f; " + forC + " { float d=static_cast<float>(ub_" + in0 + "[r_off+c])-mean; lvar+=d*d; }");
      std::string vVal = finRed("lvar", "sum");
      cb.line("float inv_std=rsqrtf(" + vVal + "/static_cast<float>(row_elems)+" + fmtFloat(eps) + "); " + forC + " ub_" + out0 + "[r_off+c]=static_cast<" + outTy + ">((static_cast<float>(ub_" + in0 + "[r_off+c])-mean)*inv_std);");
    } else {
      cb.line("float lsq=0.0f; " + forC + " { float xv=static_cast<float>(ub_" + in0 + "[r_off+c]); lsq+=xv*xv; }");
      std::string sqVal = finRed("lsq", "sum");
      std::string denom = (nk == "l2_norm" || nk == "frobenius_norm" || nk == "l2") ? sqVal : ("(" + sqVal + "/static_cast<float>(row_elems))");
      cb.line("float inv_rms=rsqrtf(" + denom + "+" + fmtFloat(eps) + "); " + forC + " ub_" + out0 + "[r_off+c]=static_cast<" + outTy + ">(static_cast<float>(ub_" + in0 + "[r_off+c])*inv_rms);");
    }
  } else if (pk == "online_softmax" || pk == "log_softmax" || pk == "recurrence_online_softmax") {
    bool isLog = (pk == "log_softmax");
    double eps = (vplan && vplan.getAs<FloatAttr>("recurrence_eps")) ? vplan.getAs<FloatAttr>("recurrence_eps").getValueAsDouble() : 1e-6;
    cb.line("float lmax=-1.0e30f; " + forC + " lmax=fmaxf(lmax,static_cast<float>(ub_" + in0 + "[r_off+c]));");
    std::string mVal = finRed("lmax", "max");
    cb.line("float rmax=" + mVal + ", lsum=0.0f; " + forC + " { float ev=expf(static_cast<float>(ub_" + in0 + "[r_off+c])-rmax); " + (!isLog ? ("ub_" + out0 + "[r_off+c]=static_cast<" + outTy + ">(ev); ") : "") + "lsum+=ev; }");
    std::string sVal = finRed("lsum", "sum");
    cb.line(isLog ? ("float lse=rmax+logf(fmaxf(" + sVal + "," + fmtFloat(eps) + ")); " + forC + " ub_" + out0 + "[r_off+c]=static_cast<" + outTy + ">(static_cast<float>(ub_" + in0 + "[r_off+c])-lse);")
                  : ("float inv_s=1.0f/fmaxf(" + sVal + "," + fmtFloat(eps) + "); " + forC + " ub_" + out0 + "[r_off+c]=static_cast<" + outTy + ">(static_cast<float>(ub_" + out0 + "[r_off+c])*inv_s);"));
  } else if (pk.rfind("loss_", 0) == 0) {
    std::string lk = (vplan && vplan.getAs<StringAttr>("loss_kind")) ? vplan.getAs<StringAttr>("loss_kind").getValue().str() : "mse";
    double beta = (vplan && vplan.getAs<FloatAttr>("loss_beta")) ? vplan.getAs<FloatAttr>("loss_beta").getValueAsDouble() : 1.0;
    std::string expr = (lk == "l1") ? "fabsf(diff)" : ((lk == "huber" || lk == "smooth_l1") ? ("(fabsf(diff)<" + fmtFloat(beta) + ")?(0.5f*diff*diff/" + fmtFloat(beta) + "):(fabsf(diff)-0.5f*" + fmtFloat(beta) + ")") : "diff*diff");
    cb.line("float lacc=0.0f; " + forC + " { float diff=static_cast<float>(ub_" + in0 + "[r_off+c])-static_cast<float>(ub_" + in1 + "[r_off+c]), lv=" + expr + "; ub_" + out0 + "[r_off+c]=static_cast<" + outTy + ">(lv); lacc+=lv; }");
    if (!smallR && !warpR) { cb.line("ub_scratch[tid]=lacc;"); emitTreeReduce(cb, simtT, "sum"); }
  }
}

void emitSimtVf(func::FuncOp fn, const std::string &vfName, const std::string &pk, DictionaryAttr vplan,
                const llvm::SmallVectorImpl<BufferBinding> &bufs, const llvm::SmallVectorImpl<ScalarBinding> &scalars,
                int64_t simtT, int64_t vw, bool isRowOp, int64_t rowE, bool needScr, AscCodeBuilder &cb) {
  std::ostringstream sig; sig << "__simt_vf__ __launch_bounds__(" << simtT << ") inline void " << vfName << "(";
  for (const auto &b : bufs) sig << "__ubuf__ " << b.cType << "* ub_" << b.name << ", ";
  if (needScr) sig << "__ubuf__ float* ub_scratch, ";
  for (const auto &s : scalars) sig << s.cType << " " << s.name << ", ";
  cb.open(sig.str() + (isRowOp ? "int32_t cur_rows, int32_t row_elems)" : "int32_t n_elems)"));
  cb.line("int32_t tid=static_cast<int32_t>(threadIdx.x);");
  SimtBufMeta bm;
  for (const auto &b : bufs) if (b.mlirVal) { bm.names[b.mlirVal] = b.name; bm.types[b.mlirVal] = b.cType; bm.rowScalIn[b.mlirVal] = b.isRowScalarIn; bm.rowConstVec[b.mlirVal] = b.isRowConstVec; }

  if (isRowOp && (pk.rfind("scan_", 0) == 0 || pk == "recurrence_prefix_scan")) {
    bool isProd = (vplan && vplan.getAs<StringAttr>("scan_kind") && vplan.getAs<StringAttr>("scan_kind").getValue() == "prod");
    bool ex = (vplan && vplan.getAs<BoolAttr>("scan_exclusive")) && vplan.getAs<BoolAttr>("scan_exclusive").getValue();
    bool rev = (vplan && vplan.getAs<BoolAttr>("scan_reverse")) && vplan.getAs<BoolAttr>("scan_reverse").getValue();
    std::string in0 = bufs.front().name, out0 = bufs.back().name, outTy = bufs.back().cType, comb = isProd ? "*" : "+";
    cb.open("for (int32_t r = tid; r < cur_rows; r += " + I(simtT) + ")");
    cb.line("int32_t r_off=r*row_elems; float acc=" + std::string(isProd ? "1.0f" : "0.0f") + ";");
    cb.line((!rev ? "for (int32_t c=0;c<row_elems;++c)" : "for (int32_t c=row_elems-1;c>=0;--c)") + std::string(" { float xv=static_cast<float>(ub_") + in0 + "[r_off+c]); " +
            (ex ? ("ub_" + out0 + "[r_off+c]=static_cast<" + outTy + ">(acc); acc=acc" + comb + "xv;") : ("acc=acc" + comb + "xv; ub_" + out0 + "[r_off+c]=static_cast<" + outTy + ">(acc);")) + " }");
    cb.close(); cb.close(); return;
  }

  if (isRowOp) {
    bool smallR = (rowE > 0 && rowE <= 64);
    bool warpR = !needScr && !smallR && (rowE > 64) && (rowE <= 4096) && (simtT >= 64) && ((simtT & 31) == 0);
    if (warpR) cb.line("int32_t wid=tid>>5, lane=tid&31;");
    cb.open(smallR ? ("for (int32_t r=tid; r<cur_rows; r+=" + I(simtT) + ")") : (warpR ? ("for (int32_t r=wid; r<cur_rows; r+=" + I(simtT >> 5) + ")") : "for (int32_t r=0; r<cur_rows; ++r)"));
    cb.line("int32_t r_off=r*row_elems;");
    if (pk == "elementwise" || pk == "broadcast_elementwise") {
      std::string forC = smallR ? "for (int32_t c=0; c<row_elems; ++c)" : (warpR ? "for (int32_t c=lane; c<row_elems; c+=32)" : ("for (int32_t c=tid; c<row_elems; c+=" + I(simtT) + ")"));
      cb.open(forC);
      llvm::DenseMap<Value, std::string> lv; for (const auto &s : scalars) lv[s.mlirVal] = s.name; int tmpId = 0;
      for (Operation &op : fn.front().getOperations()) emitSimtScalarOp(&op, bm, lv, cb, tmpId, "r_off+c", "c", "r");
      cb.close();
    } else if (pk == "reduction") {
      std::string forC = smallR ? "for (int32_t c=0; c<row_elems; ++c)" : (warpR ? "for (int32_t c=lane; c<row_elems; c+=32)" : ("for (int32_t c=tid; c<row_elems; c+=" + I(simtT) + ")"));
      llvm::SmallVector<Operation *> ops; for (Operation &op : fn.front().getOperations()) ops.push_back(&op);
      llvm::DenseMap<Value, std::string> redVals; for (const auto &s : scalars) redVals[s.mlirVal] = s.name;
      int hTmp = 0, rId = 0;
      for (Operation *op : ops) if (isa<arith::ConstantOp>(op)) emitSimtScalarOp(op, bm, redVals, cb, hTmp, "0", "0", "r", true);
      auto hoistScalars = [&]() {
        for (Operation *op : ops) {
          if (isa<ReduceOp, LoadOp, StoreOp, ArangeOp, ProgramIdOp, SplatOp, BroadcastOp, ExpandDimsOp, func::ReturnOp, arith::ConstantOp>(op)) continue;
          if (op->getNumResults() != 1 || isa<RankedTensorType>(op->getResult(0).getType()) || redVals.count(op->getResult(0))) continue;
          bool ready = true; for (Value o : op->getOperands()) if (!redVals.count(o)) { ready = false; break; }
          if (ready) emitSimtScalarOp(op, bm, redVals, cb, hTmp, "0", "0", "r", true);
        }
      };
      auto buildSlice = [&](ArrayRef<Value> roots, llvm::SmallPtrSetImpl<Operation *> &need) {
        for (llvm::SmallVector<Value, 32> wl(roots.begin(), roots.end()); !wl.empty();) {
          Value v = wl.pop_back_val(); Operation *d = redVals.count(v) ? nullptr : v.getDefiningOp();
          if (d && need.insert(d).second) wl.append(d->operand_begin(), d->operand_end());
        }
      };
      hoistScalars();
      for (Operation *op : ops) {
        auto red = dyn_cast<ReduceOp>(op); if (!red) continue;
        std::string kind = red.getKind().str(), accV = "lacc_" + I(rId), idxV = "lidx_" + I(rId), resV = "red_" + I(rId++);
        bool isArg = (kind == "argmax" || kind == "argmin"), isMax = (kind == "max" || kind == "argmax"), isMin = (kind == "min" || kind == "argmin");
        llvm::SmallPtrSet<Operation *, 32> need; buildSlice({red.getInput()}, need);
        cb.line("float " + accV + "=" + (isMax ? "-3.4e38f" : (isMin ? "3.4e38f" : "0.0f")) + ";" + (isArg ? (" int32_t " + idxV + "=row_elems;") : ""));
        cb.open(forC);
        llvm::DenseMap<Value, std::string> lv = redVals; int tmpId = hTmp;
        for (Operation *prev : ops) { if (prev == op) break; if (need.count(prev) && !isa<ReduceOp, StoreOp>(prev)) emitSimtScalarOp(prev, bm, lv, cb, tmpId, "r_off+c", "c", "r"); }
        std::string inE = lv.count(red.getInput()) ? lv[red.getInput()] : "0.0f";
        if (isArg) {
          std::string cmp = (kind == "argmax") ? ">" : "<";
          cb.line("if ((" + inE + cmp + accV + ")||(" + inE + "==" + accV + "&&c<" + idxV + ")) { " + accV + "=" + inE + "; " + idxV + "=c; }");
        } else cb.line(kind == "max" ? (accV + "=fmaxf(" + accV + "," + inE + ");") : (kind == "min" ? (accV + "=fminf(" + accV + "," + inE + ");") : (accV + "+=" + inE + ";")));
        cb.close();
        if (smallR) cb.line(isArg ? ("int32_t " + resV + "=" + idxV + ";") : ("float " + resV + "=" + accV + ";"));
        else if (warpR && !isArg) cb.line("float " + resV + "=" + (kind == "max" ? "asc_reduce_max(" : (kind == "min" ? "asc_reduce_min(" : "asc_reduce_add(")) + accV + ");");
        else if (warpR && isArg) {
          std::string cmp = (kind == "argmax") ? ">" : "<";
          cb.line("for (int32_t off=16; off>0; off>>=1) { float rv=asc_shfl_xor(" + accV + ",off,32); int32_t ri=asc_shfl_xor(" + idxV + ",off,32); if ((rv" + cmp + accV + ")||(rv==" + accV + "&&ri<" + idxV + ")) { " + accV + "=rv; " + idxV + "=ri; } }");
          cb.line("int32_t " + resV + "=" + idxV + ";");
        } else if (isArg) {
          std::string cmp = (kind == "argmax") ? ">" : "<";
          cb.line("__ubuf__ int32_t* ub_sidx=reinterpret_cast<__ubuf__ int32_t*>(ub_scratch+" + I(simtT) + "); ub_scratch[tid]=" + accV + "; ub_sidx[tid]=" + idxV + "; __syncthreads();");
          cb.line("for (int32_t st=" + I(simtT / 2) + "; st>0; st>>=1) { if (tid<st) { float rv=ub_scratch[tid+st]; int32_t ri=ub_sidx[tid+st]; if ((rv" + cmp + "ub_scratch[tid])||(rv==ub_scratch[tid]&&ri<ub_sidx[tid])) { ub_scratch[tid]=rv; ub_sidx[tid]=ri; } } __syncthreads(); }");
          cb.line("int32_t " + resV + "=ub_sidx[0];");
        } else { cb.line("ub_scratch[tid]=" + accV + ";"); emitTreeReduce(cb, simtT, kind); cb.line("float " + resV + "=ub_scratch[0];"); }
        redVals[red.getResult()] = resV; hoistScalars();
      }
      llvm::SmallPtrSet<Operation *, 32> needOut; llvm::SmallVector<Value, 8> outRoots;
      for (Operation *op : ops) if (auto st = dyn_cast<StoreOp>(op)) { needOut.insert(st); outRoots.append(st->operand_begin(), st->operand_end()); }
      buildSlice(outRoots, needOut);
      bool allScOut = false; for (const auto &b : bufs) if (b.isOutput && b.isRowScalarOut) allScOut = true;
      for (const auto &b : bufs) if (b.isOutput && !b.isRowScalarOut) allScOut = false;
      if (allScOut) {
        if (!smallR) cb.open(warpR ? "if (lane==0)" : "if (tid==0)");
        llvm::DenseMap<Value, std::string> lv = redVals; int tmpId = hTmp;
        for (Operation *op : ops) if (needOut.count(op) && !isa<ReduceOp>(op)) emitSimtScalarOp(op, bm, lv, cb, tmpId, "r", "0", "r", true);
        if (!smallR) cb.close();
      } else {
        cb.open(forC);
        llvm::DenseMap<Value, std::string> lv = redVals; int tmpId = hTmp;
        for (Operation *op : ops) if (needOut.count(op) && !isa<ReduceOp>(op)) emitSimtScalarOp(op, bm, lv, cb, tmpId, "r_off+c", "c", "r");
        cb.close();
      }
    } else emitSimtRowOpBody(pk, vplan, bufs, simtT, smallR, warpR, cb);
    cb.close();
  } else {
    bool allF32 = true; for (const auto &b : bufs) if (b.cType != "float") allF32 = false;
    auto emitOps = [&](const std::string &idx) {
      llvm::DenseMap<Value, std::string> vm; for (const auto &s : scalars) vm[s.mlirVal] = s.name; int tmpId = 0;
      for (Operation &op : fn.front().getOperations()) emitSimtScalarOp(&op, bm, vm, cb, tmpId, idx, idx, "0");
    };
    if (allF32 && vw >= 4) {
      cb.line("int32_t n4=n_elems>>2;"); cb.open("for (int32_t q=tid; q<n4; q+=" + I(simtT) + ")");
      cb.open("#pragma unroll\n    for (int32_t k=0; k<4; ++k)"); cb.line("int32_t idx=(q<<2)+k;"); emitOps("idx"); cb.close(); cb.close();
      cb.open("for (int32_t idx=(n4<<2)+tid; idx<n_elems; idx+=" + I(simtT) + ")"); emitOps("idx"); cb.close();
    } else { cb.open("for (int32_t idx=tid; idx<n_elems; idx+=" + I(simtT) + ")"); emitOps("idx"); cb.close(); }
  }
  cb.close();
}

// High-SOL double-buffered indirect row gather (permute) & Top-K weighted combine (Law #15).
EmitterResult emitIndirectRowKernel(func::FuncOp fn, int64_t kind) {
  std::string fnName = sanitizeIdent(fn.getSymName()); auto cs = fn->getAttrOfType<DictionaryAttr>("tenon.constexprs");
  int64_t H = (cs && cs.getAs<IntegerAttr>("H")) ? cs.getAs<IntegerAttr>("H").getInt() : 4096;
  int64_t topK = (cs && cs.getAs<IntegerAttr>("TOP_K")) ? cs.getAs<IntegerAttr>("TOP_K").getInt() : 2;
  llvm::SmallVector<std::pair<BlockArgument, std::string>> params; llvm::SmallVector<std::string> mems, scals, memTys;
  for (BlockArgument a : fn.getArguments()) {
    if (isa<MemRefType>(a.getType())) { mems.push_back("buf_" + I(mems.size())); params.push_back({a, mems.back()}); memTys.push_back(mlirElemToAscType(a.getType())); }
    else { scals.push_back("arg_" + I(scals.size())); params.push_back({a, scals.back()}); }
  }
  std::string inTy = !memTys.empty() ? memTys[0] : "bfloat16_t", nArg = !scals.empty() ? scals[0] : "arg_0";
  bool isF16 = (inTy == "half"); int64_t elemB = (inTy == "float") ? 4 : 2;

  AscCodeBuilder cb;
  cb.line("// Generated by Tenon MLIR 18.1.8 Ascend 950DT (dav-3510) AscVectorEmitter [indirect_row Law #15]");
  cb.line("#include \"c_api/asc_simd.h\"\n#include \"simt_api/asc_bf16.h\"\n#include \"simt_api/asc_fp16.h\"\n");
  std::string vfComb = fnName + "_comb_vf";
  if (kind == 2) {
    std::string toF = isF16 ? "asc_half2float" : "asc_bfloat162float", frF = isF16 ? "asc_float2half_rn" : "asc_float2bfloat16_rn", vTy = isF16 ? "vector_half" : "vector_bfloat16_t";
    cb.line("__simd_vf__ inline void " + vfComb + "(__ubuf__ " + inTy + "* ub_out, __ubuf__ " + inTy + "* ub_ys, __ubuf__ float* ub_w, int32_t w_off, int32_t h_len) {\n"
            "  uint32_t c16=128u, c32=64u; vector_bool m16=asc_update_mask_b16(c16), m32=asc_update_mask_b32(c32); __ubuf__ float* wp=ub_w+w_off;\n"
            "  for (int32_t col=0; col<h_len; col+=128) {\n"
            "    float w0=wp[0]; " + vTy + " v0=asc_loadalign(ub_ys+col); vector_float ae=asc_mul_scalar(" + toF + "(v0,m16,ASC_POSITION_EVEN),w0,m32), ao=asc_mul_scalar(" + toF + "(v0,m16,ASC_POSITION_ODD),w0,m32);\n"
            "    #pragma unroll\n    for (int32_t k=1; k<" + I(topK) + "; ++k) { float wk=wp[k]; " + vTy + " vk=asc_loadalign(ub_ys+k*h_len+col); ae=asc_add(ae,asc_mul_scalar(" + toF + "(vk,m16,ASC_POSITION_EVEN),wk,m32),m32); ao=asc_add(ao,asc_mul_scalar(" + toF + "(vk,m16,ASC_POSITION_ODD),wk,m32),m32); }\n"
            "    " + vTy + " oe=" + frF + "(ae,m32,ASC_POSITION_EVEN), oo=" + frF + "(ao,m32,ASC_POSITION_ODD);\n"
            "    asc_storealign(ub_out+col, reinterpret_cast<" + vTy + ">(asc_or(reinterpret_cast<vector_uint16_t>(oe),reinterpret_cast<vector_uint16_t>(oo),m16)), m16);\n  }\n}\n");
  }

  cb.open(buildRawEntrySig(fnName, params));
  cb.line("asc_init(); constexpr int32_t H_DIM=" + I(H) + ", TOP_K=" + I(topK) + "; int32_t bid=static_cast<int32_t>(block_idx), grid=static_cast<int32_t>(block_num), N_tot=" + nArg + ";");
  int64_t ubUsed = 0;
  if (kind == 1) {
    int64_t bRows = std::max<int64_t>(1, std::min<int64_t>(8, 180000 / (2 * H * elemB))), slotB = alignUpBytes(bRows * H * elemB, kUbAlignBytes);
    int64_t idxOff = 2 * slotB, maxIds = ((kUbSimdCeilingBytes - idxOff) / 4) & ~7; ubUsed = idxOff + alignUpBytes(maxIds * 4, kUbAlignBytes);
    cb.line("constexpr int32_t B_ROWS=" + I(bRows) + ", MAX_IDS=" + I(maxIds) + "; __ubuf__ " + inTy + " *ub0=(__ubuf__ " + inTy + "*)0, *ub1=(__ubuf__ " + inTy + "*)" + I(slotB) + "; __ubuf__ int32_t* ub_ids=(__ubuf__ int32_t*)" + I(idxOff) + ";");
    cb.line("int32_t per_blk=(N_tot+grid-1)/grid, r_start=bid*per_blk, r_end=(r_start+per_blk<N_tot)?(r_start+per_blk):N_tot; if (r_start>=r_end) return;");
    cb.line("asc_sync_notify(PIPE_MTE3,PIPE_MTE2,static_cast<event_t>(0)); asc_sync_notify(PIPE_MTE3,PIPE_MTE2,static_cast<event_t>(1)); int32_t step=0;");
    cb.open("for (int32_t rb=r_start; rb<r_end; rb+=MAX_IDS)");
    cb.line("int32_t re=(rb+MAX_IDS<r_end)?(rb+MAX_IDS):r_end, cnt_b=re-rb; asc_copy_gm2ub_align((__ubuf__ uint8_t*)ub_ids,(__gm__ uint8_t*)(buf_1+rb),static_cast<uint32_t>(cnt_b*4)); asc_sync_notify(PIPE_MTE2,PIPE_S,static_cast<event_t>(2)); asc_sync_wait(PIPE_MTE2,PIPE_S,static_cast<event_t>(2));");
    cb.open("for (int32_t r0=0; r0<cnt_b; r0+=B_ROWS, ++step)");
    cb.line("uint8_t s=static_cast<uint8_t>(step&1); __ubuf__ " + inTy + "* ub=s?ub1:ub0; int32_t cnt=(r0+B_ROWS<=cnt_b)?B_ROWS:(cnt_b-r0); asc_sync_wait(PIPE_MTE3,PIPE_MTE2,static_cast<event_t>(s));");
    cb.line("for (int32_t j=0;j<cnt;++j) asc_copy_gm2ub_align((__ubuf__ uint8_t*)(ub+j*H_DIM),(__gm__ uint8_t*)(buf_0+static_cast<int64_t>(ub_ids[r0+j])*H_DIM),1,static_cast<uint32_t>(H_DIM*" + I(elemB) + "),0,0,false,asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,0,0);");
    cb.line("asc_sync_notify(PIPE_MTE2,PIPE_MTE3,static_cast<event_t>(s)); asc_sync_wait(PIPE_MTE2,PIPE_MTE3,static_cast<event_t>(s)); asc_copy_ub2gm_align((__gm__ uint8_t*)(buf_2+static_cast<int64_t>(rb+r0)*H_DIM),(__ubuf__ uint8_t*)ub,1,static_cast<uint32_t>(cnt*H_DIM*" + I(elemB) + "),asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,0,0); asc_sync_notify(PIPE_MTE3,PIPE_MTE2,static_cast<event_t>(s));");
    cb.close(); cb.close();
    cb.line("asc_sync_wait(PIPE_MTE3,PIPE_MTE2,static_cast<event_t>(0)); asc_sync_wait(PIPE_MTE3,PIPE_MTE2,static_cast<event_t>(1));");
  } else {
    int64_t hCh = std::max<int64_t>(128, std::min<int64_t>(H, alignDownBytes(180000 / (2 * (topK + 1) * elemB), 128)));
    int64_t ysSl = alignUpBytes(topK * hCh * elemB, kUbAlignBytes), outSl = alignUpBytes(hCh * elemB, kUbAlignBytes), invOff = 2 * (ysSl + outSl);
    int64_t maxBT = std::max<int64_t>(1, (kUbSimdCeilingBytes - invOff) / (8 * topK)), invB = alignUpBytes(maxBT * topK * 4, kUbAlignBytes), wOff = invOff + invB; ubUsed = wOff + invB;
    cb.line("constexpr int32_t H_CHUNK=" + I(hCh) + ", MAX_BTOK=" + I(maxBT) + "; __ubuf__ " + inTy + " *ub_ys0=(__ubuf__ " + inTy + "*)0, *ub_ys1=(__ubuf__ " + inTy + "*)" + I(ysSl) + ", *ub_out0=(__ubuf__ " + inTy + "*)" + I(2 * ysSl) + ", *ub_out1=(__ubuf__ " + inTy + "*)" + I(2 * ysSl + outSl) + "; __ubuf__ int32_t* ub_inv=(__ubuf__ int32_t*)" + I(invOff) + "; __ubuf__ float* ub_w=(__ubuf__ float*)" + I(wOff) + ";");
    cb.line("int32_t per_blk=(N_tot+grid-1)/grid, t_start=bid*per_blk, t_end=(t_start+per_blk<N_tot)?(t_start+per_blk):N_tot; if (t_start>=t_end) return;");
    cb.line("asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(0)); asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(1)); asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(0)); asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(1)); int32_t step=0;");
    cb.open("for (int32_t tb=t_start; tb<t_end; tb+=MAX_BTOK)");
    cb.line("int32_t te=(tb+MAX_BTOK<t_end)?(tb+MAX_BTOK):t_end, bcnt=te-tb; asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(2)); asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(2));");
    cb.line("asc_copy_gm2ub_align((__ubuf__ uint8_t*)ub_inv,(__gm__ uint8_t*)(buf_1+static_cast<int64_t>(tb)*TOP_K),static_cast<uint32_t>(bcnt*TOP_K*4)); asc_copy_gm2ub_align((__ubuf__ uint8_t*)ub_w,(__gm__ uint8_t*)(buf_2+static_cast<int64_t>(tb)*TOP_K),static_cast<uint32_t>(bcnt*TOP_K*4));");
    cb.line("asc_sync_notify(PIPE_MTE2,PIPE_S,static_cast<event_t>(2)); asc_sync_notify(PIPE_MTE2,PIPE_V,static_cast<event_t>(2)); asc_sync_wait(PIPE_MTE2,PIPE_S,static_cast<event_t>(2)); asc_sync_wait(PIPE_MTE2,PIPE_V,static_cast<event_t>(2));");
    cb.open("for (int32_t t=tb; t<te; ++t)");
    cb.line("int32_t loc=(t-tb)*TOP_K;");
    cb.open("for (int32_t h0=0; h0<H_DIM; h0+=H_CHUNK, ++step)");
    cb.line("uint8_t s=static_cast<uint8_t>(step&1); int32_t cur_h=(H_DIM-h0<H_CHUNK)?(H_DIM-h0):H_CHUNK; __ubuf__ " + inTy + " *ub_ys=s?ub_ys1:ub_ys0, *ub_out=s?ub_out1:ub_out0; asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(s));");
    cb.line("for (int32_t k=0;k<TOP_K;++k) asc_copy_gm2ub_align((__ubuf__ uint8_t*)(ub_ys+k*cur_h),(__gm__ uint8_t*)(buf_0+static_cast<int64_t>(ub_inv[loc+k])*H_DIM+h0),1,static_cast<uint32_t>(cur_h*" + I(elemB) + "),0,0,false,asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,0,0);");
    cb.line("asc_sync_notify(PIPE_MTE2,PIPE_V,static_cast<event_t>(s)); asc_sync_wait(PIPE_MTE2,PIPE_V,static_cast<event_t>(s)); asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(s)); asc_vf_call<" + vfComb + ">(ub_out,ub_ys,ub_w,loc,cur_h);");
    cb.line("asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(s)); asc_sync_notify(PIPE_V,PIPE_MTE3,static_cast<event_t>(s)); asc_sync_wait(PIPE_V,PIPE_MTE3,static_cast<event_t>(s)); asc_copy_ub2gm_align((__gm__ uint8_t*)(buf_3+static_cast<int64_t>(t)*H_DIM+h0),(__ubuf__ uint8_t*)ub_out,1,static_cast<uint32_t>(cur_h*" + I(elemB) + "),asc_store_l2_cache_mode::NOTALLOC_CLEAN,0,0); asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(s));");
    cb.close(); cb.close(); cb.close();
    cb.line("asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(0)); asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(1)); asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(0)); asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(1));");
  }
  cb.close();
  return finishVec(cb, fnName, "simd", kind == 1 ? "indirect_row_gather" : "indirect_weighted_combine", 2, 0, 0, 1, ubUsed, kUbSimdCeilingBytes, 0, 0, 128, 4,
                   "fused_moe", kind == 1 ? "asc950_simd_indirect_row_gather" : "asc950_simd_indirect_weighted_combine",
                   kind == 1 ? "emit_indirect_row_gather_db" : "emit_indirect_weighted_combine_db",
                   "emitted double-buffered Law #15 indirect row gather/combine kernel (248 KiB UB)",
                   "{\"vector_mode\":\"simd\",\"stages\":2,\"used_ub_bytes\":" + I(ubUsed) + "}");
}

// General Zero-Copy Streaming 1D/2D/3D Broadcast & Affine Loop Emitter (SimdVF, 248 KiB DB, int64_t GM offsets).
EmitterResult emitStreamBcastKernel(func::FuncOp fn, DictionaryAttr sched) {
  std::string fnName = sanitizeIdent(fn.getSymName());
  int64_t l2S = (sched && sched.getAs<IntegerAttr>("l2_store_mode")) ? sched.getAs<IntegerAttr>("l2_store_mode").getInt() : 4;
  llvm::SmallVector<std::pair<BlockArgument, std::string>> allParams;
  llvm::DenseMap<Value, std::string> argName, bufType;
  llvm::DenseMap<Value, int64_t> bufEB;
  int sIdx = 0;
  collectRawParams(fn, allParams, argName, bufType, sIdx);
  for (const auto &p : allParams) {
    if (isa<MemRefType>(p.first.getType())) bufEB[p.first] = mlirElemBytes(p.first.getType());
  }

  Value pid0Val;
  scf::ForOp mainLoop;
  fn.walk<WalkOrder::PreOrder>([&](Operation *op) {
    if (auto pid = dyn_cast<ProgramIdOp>(op); pid && pid.getAxis() == 0 && !pid0Val) pid0Val = pid.getResult();
    else if (auto f = dyn_cast<scf::ForOp>(op); f && !mainLoop) mainLoop = f;
  });
  Value ivVal = mainLoop ? mainLoop.getInductionVar() : Value();

  auto unwrapBcast = [](Value v) -> Value {
    while (v) {
      if (auto sp = v.getDefiningOp<SplatOp>()) v = sp.getInput();
      else if (auto br = v.getDefiningOp<BroadcastOp>()) v = br.getInput();
      else break;
    }
    return v;
  };
  std::function<bool(Value, Value)> depVal = [&](Value v, Value target) -> bool {
    if (!v || !target) return false;
    if (v == target) return true;
    Operation *d = v.getDefiningOp();
    if (!d || isa<arith::ConstantOp, arith::ConstantIndexOp, ProgramIdOp, ArangeOp>(d)) return false;
    for (Value o : d->getOperands()) if (depVal(o, target)) return true;
    return false;
  };
  std::function<bool(Value)> depArange = [&](Value v) -> bool {
    Operation *d = v ? v.getDefiningOp() : nullptr;
    if (!d) return false;
    if (isa<ArangeOp>(d)) return true;
    for (Value o : d->getOperands()) if (depArange(o)) return true;
    return false;
  };
  auto stripVecOff = [&](Value v) -> Value {
    auto a = v ? v.getDefiningOp<arith::AddIOp>() : nullptr;
    if (!a) return v;
    bool la = depArange(a.getLhs()), ra = depArange(a.getRhs());
    if (ra && !la) return unwrapBcast(a.getLhs());
    if (la && !ra) return unwrapBcast(a.getRhs());
    return v;
  };
  std::function<std::string(Value, const std::string &, const std::string &)> evalI64 =
      [&](Value v, const std::string &pidTok, const std::string &ivTok) -> std::string {
    if (!v) return "0LL";
    if (v == pid0Val) return "static_cast<int64_t>(" + pidTok + ")";
    if (v == ivVal) return "static_cast<int64_t>(" + ivTok + ")";
    if (auto it = argName.find(v); it != argName.end()) return "static_cast<int64_t>(" + it->second + ")";
    Operation *d = v.getDefiningOp();
    if (!d) return "0LL";
    if (auto c = dyn_cast<arith::ConstantIndexOp>(d)) return I(c.value()) + "LL";
    if (auto c = dyn_cast<arith::ConstantOp>(d)) if (auto ia = dyn_cast<IntegerAttr>(c.getValue())) return I(ia.getInt()) + "LL";
    if (auto ic = dyn_cast<arith::IndexCastOp>(d)) return evalI64(ic.getIn(), pidTok, ivTok);
    if (auto ic = dyn_cast<arith::IndexCastUIOp>(d)) return evalI64(ic.getIn(), pidTok, ivTok);
    if (auto ex = dyn_cast<arith::ExtSIOp>(d)) return evalI64(ex.getIn(), pidTok, ivTok);
    if (auto tr = dyn_cast<arith::TruncIOp>(d)) return evalI64(tr.getIn(), pidTok, ivTok);
    if (auto sp = dyn_cast<SplatOp>(d)) return evalI64(sp.getInput(), pidTok, ivTok);
    if (auto br = dyn_cast<BroadcastOp>(d)) return evalI64(br.getInput(), pidTok, ivTok);
    if (isa<arith::AddIOp, arith::SubIOp, arith::MulIOp, arith::DivSIOp, arith::DivUIOp, arith::RemSIOp, arith::RemUIOp>(d)) {
      const char *op = isa<arith::AddIOp>(d) ? "+" : isa<arith::SubIOp>(d) ? "-" : isa<arith::MulIOp>(d) ? "*" : (isa<arith::DivSIOp>(d) || isa<arith::DivUIOp>(d)) ? "/" : "%";
      return "(" + evalI64(d->getOperand(0), pidTok, ivTok) + op + evalI64(d->getOperand(1), pidTok, ivTok) + ")";
    }
    return "0LL";
  };

  std::string totalSlicesExpr = "static_cast<int64_t>(arg_0)";
  fn.walk([&](arith::CmpIOp cmp) {
    Value l = unwrapBcast(cmp.getLhs()), r = unwrapBcast(cmp.getRhs());
    if (depVal(l, pid0Val) && !depArange(l)) totalSlicesExpr = evalI64(r, "0LL", "0LL");
  });
  std::string innerExpr = mainLoop ? evalI64(mainLoop.getUpperBound(), "0LL", "0LL") : "1LL";

  struct VecBuf { Value base; std::string name, cType, sliceBaseExpr; int64_t eb = 4; bool isIn = false, isOut = false, depPid = true; };
  struct ScalLoad { Value res; std::string bufName, cType, offExpr, varName; };
  llvm::SmallVector<VecBuf> vecBufs;
  llvm::DenseMap<Value, size_t> memToVec;
  llvm::SmallVector<ScalLoad> scalLoads;
  llvm::DenseMap<Value, std::string> vfBufNames, vfBufTypes, vfScalMap;
  bool anyBf16 = false, anyF16 = false;
  for (const auto &p : allParams) {
    if (!isa<MemRefType>(p.first.getType())) {
      Type ty = p.first.getType();
      if (ty.isF32()) vfScalMap[p.first] = p.second;
    } else {
      std::string ct = bufType[p.first];
      anyBf16 |= (ct == "bfloat16_t");
      anyF16 |= (ct == "half");
    }
  }
  auto ensureVec = [&](Value base) -> VecBuf & {
    if (auto it = memToVec.find(base); it != memToVec.end()) return vecBufs[it->second];
    size_t idx = vecBufs.size();
    memToVec[base] = idx;
    vecBufs.push_back({base, argName[base], bufType[base], "0LL", bufEB[base], false, false, false});
    vfBufNames[base] = argName[base];
    vfBufTypes[base] = bufType[base];
    return vecBufs.back();
  };

  fn.walk([&](Operation *op) {
    if (auto ld = dyn_cast<LoadOp>(op)) {
      if (isa<RankedTensorType>(ld.getResult().getType())) {
        Value stp = stripVecOff(ld.getOffset());
        VecBuf &vb = ensureVec(ld.getBase());
        vb.isIn = true;
        vb.depPid |= depVal(stp, pid0Val);
        vb.sliceBaseExpr = evalI64(stp, "pid", "0LL");
      } else {
        std::string vn = "sl_" + I(scalLoads.size());
        scalLoads.push_back({ld.getResult(), argName[ld.getBase()], bufType[ld.getBase()], evalI64(ld.getOffset(), "pid", "0LL"), vn});
        vfScalMap[ld.getResult()] = vn;
      }
    } else if (auto st = dyn_cast<StoreOp>(op)) {
      Value stp = stripVecOff(st.getOffset());
      VecBuf &vb = ensureVec(st.getBase());
      vb.isOut = true;
      vb.depPid |= depVal(stp, pid0Val);
      vb.sliceBaseExpr = evalI64(stp, "pid", "0LL");
    }
  });

  int64_t maxEB = 4, nVec = std::max<int64_t>(1, static_cast<int64_t>(vecBufs.size()));
  bool inPlace = false;
  for (const auto &vb : vecBufs) { maxEB = std::max(maxEB, vb.eb); inPlace |= (vb.isIn && vb.isOut); }
  int64_t stages = 2, chunk = alignDownBytes(kUbSimdCeilingBytes / (stages * nVec * maxEB), 64);
  chunk = std::clamp<int64_t>(chunk, 64, 16384);
  if (stages * nVec * alignUpBytes(chunk * maxEB, kUbAlignBytes) > kUbSimdCeilingBytes) {
    stages = 1;
    chunk = std::clamp<int64_t>(alignDownBytes(kUbSimdCeilingBytes / (nVec * maxEB), 64), 64, 16384);
  }

  llvm::SmallVector<Operation *> loopOps;
  for (Operation &op : fn.front().getOperations()) {
    if (&op == mainLoop.getOperation()) {
      if (mainLoop) for (Operation &iop : mainLoop.getBody()->getOperations()) loopOps.push_back(&iop);
    } else if (!isa<LoadOp, ProgramIdOp, scf::YieldOp, func::ReturnOp>(op)) {
      loopOps.push_back(&op);
    }
  }

  AscCodeBuilder cb;
  cb.line("// Generated by Tenon MLIR 18.1.8 Ascend 950DT (dav-3510) AscVectorEmitter [stream_bcast SimdVF]");
  cb.line("#include \"c_api/asc_simd.h\"");
  if (anyBf16) { cb.line("#include \"simt_api/asc_bf16.h\""); emitBf16SimdHelpers(cb); }
  if (anyF16) { cb.line("#include \"simt_api/asc_fp16.h\""); emitF16SimdHelpers(cb); }
  cb.line();

  std::string vfName = fnName + "_vf";
  std::ostringstream vsig;
  vsig << "__simd_vf__ inline void " << vfName << "(";
  for (const auto &vb : vecBufs) vsig << "__ubuf__ " << vb.cType << "* ub_" << vb.name << ", ";
  for (const auto &sl : scalLoads) vsig << "float " << sl.varName << ", ";
  for (const auto &p : allParams) if (!isa<MemRefType>(p.first.getType()) && p.first.getType().isF32()) vsig << "float " << p.second << ", ";
  cb.open(vsig.str() + "int32_t n_elems)");
  cb.line("vector_float vr0, vr1, vr2, vr3, vr4, vr5;");
  cb.line("uint32_t c64=64u; vector_bool m64=asc_update_mask_b32(c64); int32_t main64=n_elems&~63;");
  std::string sbTy16;
  bool sbWide = canEmitWide128(loopOps, vfBufNames, vfBufTypes, vfScalMap, nullptr, sbTy16);
  if (sbWide) {
    cb.line("uint32_t c16=128u; vector_bool m16=asc_update_mask_b16(c16); int32_t main128=n_elems&~127;");
    cb.open("for (int32_t i=0; i<main128; i+=128)");
    llvm::DenseMap<Value, std::string> sW = vfScalMap;
    emitSimdSsaBodyWide128(loopOps, vfBufNames, vfBufTypes, sW, sbTy16, cb, "i");
    cb.close();
    cb.open("for (int32_t i=main128; i<main64; i+=64)");
    cb.line("vector_bool mask=m64;");
    llvm::DenseMap<Value, std::string> s64 = vfScalMap;
    emitSimdSsaBody(loopOps, vfBufNames, vfBufTypes, s64, cb, "i");
    cb.close();
  } else {
    cb.open("for (int32_t i=0; i<main64; i+=64)");
    cb.line("vector_bool mask=m64;");
    llvm::DenseMap<Value, std::string> s64 = vfScalMap;
    emitSimdSsaBody(loopOps, vfBufNames, vfBufTypes, s64, cb, "i");
    cb.close();
  }
  cb.open("if (main64 < n_elems)");
  cb.line("int32_t i=main64; uint32_t rem=static_cast<uint32_t>(n_elems-main64); vector_bool mask=asc_update_mask_b32(rem);");
  llvm::DenseMap<Value, std::string> sTail = vfScalMap;
  emitSimdSsaBody(loopOps, vfBufNames, vfBufTypes, sTail, cb, "i");
  cb.close(); cb.close(); cb.line();

  cb.open(buildRawEntrySig(fnName, allParams));
  cb.line("asc_init(); constexpr int64_t CHUNK=" + I(chunk) + "LL;");
  int64_t ubOff = 0;
  for (int64_t s = 0; s < stages; ++s) {
    for (const auto &vb : vecBufs) {
      cb.line("__ubuf__ " + vb.cType + "* ub_" + vb.name + "_s" + I(s) + "=(__ubuf__ " + vb.cType + "*)" + I(ubOff) + ";");
      ubOff += alignUpBytes(chunk * vb.eb, kUbAlignBytes);
    }
  }
  bool anyHoist = false;
  for (const auto &vb : vecBufs) if (vb.isIn && !vb.isOut && !vb.depPid) anyHoist = true;
  cb.line("int32_t bid=static_cast<int32_t>(block_idx), grid=static_cast<int32_t>(block_num);");
  cb.line("int64_t total_slices=" + totalSlicesExpr + ", in_len=" + innerExpr + ", chunks=(in_len+CHUNK-1)/CHUNK, step=0;");
  if (anyHoist) {
    cb.line("bool hoist_rv=(chunks==1);");
    cb.open("if (hoist_rv)");
    cb.line("int64_t pid=0LL;");
    for (const auto &vb : vecBufs) if (vb.isIn && !vb.isOut && !vb.depPid)
      cb.line("asc_copy_gm2ub_align((__ubuf__ uint8_t*)ub_" + vb.name + "_s0,(__gm__ uint8_t*)(" + vb.name + "+" + vb.sliceBaseExpr + "),1,static_cast<uint32_t>(in_len*" + I(vb.eb) + "),0,0,false,asc_load_l2_cache_mode::NORMAL_PERSISTENT,0,0);");
    cb.line("asc_sync_notify(PIPE_MTE2,PIPE_V,static_cast<event_t>(3)); asc_sync_wait(PIPE_MTE2,PIPE_V,static_cast<event_t>(3));");
    cb.close();
  }
  bool decDB = (stages == 2 && !inPlace);
  emitDbSync(cb, stages, decDB, true);
  for (const auto &sl : scalLoads)
    cb.line("float " + sl.varName + "=0.0f;");
  cb.line("int64_t total_work=total_slices*chunks, base_w=total_work/grid, rem_w=total_work%grid;");
  cb.line("int64_t w_beg=bid*base_w+(bid<rem_w?bid:rem_w), w_end=w_beg+base_w+(bid<rem_w?1:0), prev_pid=-1LL;");
  cb.open("for (int64_t w=w_beg; w<w_end; ++w, ++step)");
  cb.line("int64_t pid=w/chunks, ch=w%chunks;");
  if (!scalLoads.empty()) {
    cb.open("if (pid != prev_pid)");
    for (const auto &sl : scalLoads)
      cb.line(sl.varName + "=static_cast<float>(" + sl.bufName + "[" + sl.offExpr + "]);");
    cb.line("prev_pid=pid;");
    cb.close();
  } else {
    cb.line("(void)prev_pid;");
  }
  cb.line("int32_t s=" + std::string(stages == 2 ? "(step&1)" : "0") + "; int64_t d0=ch*CHUNK; int32_t cur=static_cast<int32_t>((in_len-d0<CHUNK)?(in_len-d0):CHUNK);");
  for (const auto &vb : vecBufs)
    cb.line("__ubuf__ " + vb.cType + "* ub_" + vb.name + "=" + (stages == 2 ? ("s?ub_" + vb.name + "_s1:ub_" + vb.name + "_s0") : ("ub_" + vb.name + "_s0")) + ";");
  cb.line(decDB ? "asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(s));" : "asc_sync_wait(PIPE_MTE3,PIPE_MTE2,static_cast<event_t>(s));");
  for (const auto &vb : vecBufs) if (vb.isIn) {
    std::string dma = "asc_copy_gm2ub_align((__ubuf__ uint8_t*)ub_" + vb.name + ",(__gm__ uint8_t*)(" + vb.name + "+" + vb.sliceBaseExpr + "+d0),1,static_cast<uint32_t>(cur*" + I(vb.eb) + "),0,0,false,asc_load_l2_cache_mode::NOTALLOC_KEEP,0,0);";
    if (!vb.isOut && !vb.depPid) cb.line("if (!hoist_rv) { " + dma + " }");
    else cb.line(dma);
  }
  cb.line("asc_sync_notify(PIPE_MTE2,PIPE_V,static_cast<event_t>(s)); asc_sync_wait(PIPE_MTE2,PIPE_V,static_cast<event_t>(s));" + std::string(decDB ? " asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(s));" : ""));
  std::ostringstream vc; vc << "asc_vf_call<" << vfName << ">(";
  for (const auto &vb : vecBufs)
    vc << ((!vb.isOut && !vb.depPid) ? ("(hoist_rv?ub_" + vb.name + "_s0:ub_" + vb.name + "),") : ("ub_" + vb.name + ","));
  for (const auto &sl : scalLoads) vc << sl.varName << ",";
  for (const auto &p : allParams) if (!isa<MemRefType>(p.first.getType()) && p.first.getType().isF32()) vc << p.second << ",";
  cb.line(vc.str() + "cur);");
  cb.line((decDB ? "asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(s)); " : "") + std::string("asc_sync_notify(PIPE_V,PIPE_MTE3,static_cast<event_t>(s)); asc_sync_wait(PIPE_V,PIPE_MTE3,static_cast<event_t>(s));"));
  for (const auto &vb : vecBufs) if (vb.isOut)
    cb.line("asc_copy_ub2gm_align((__gm__ uint8_t*)(" + vb.name + "+" + vb.sliceBaseExpr + "+d0),(__ubuf__ uint8_t*)ub_" + vb.name + ",1,static_cast<uint32_t>(cur*" + I(vb.eb) + ")," + l2StoreModeToEnum(l2S) + ",0,0);");
  cb.line(decDB ? "asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(s));" : "asc_sync_notify(PIPE_MTE3,PIPE_MTE2,static_cast<event_t>(s));");
  cb.close();
  emitDbSync(cb, stages, decDB, false);
  cb.close();

  JsonObj feat; feat.str("vector_mode", "simd").i64("used_ub_bytes", ubOff).i64("stages", stages).i64("tile_elems", chunk);
  return finishVec(cb, fnName, "simd", "stream_bcast", stages, chunk, 0, 1, ubOff, kUbSimdCeilingBytes, 0, 0, 64, l2S,
                   "stream_bcast", "asc950_simd_stream_bcast", "emit_simd_stream_bcast_db",
                   "emitted zero-copy double-buffered 248 KiB SimdVF stream-broadcast kernel (int64_t offsets)", feat.finish());
}

// 64-lane Resident SimdVF Row-Op Emitter (only active when explicit tlx.vector_mode("simd")).
void emitSimdRowOpVf(func::FuncOp fn, const std::string &vfName, const std::string &pk, DictionaryAttr vplan,
                     const llvm::SmallVectorImpl<BufferBinding> &bufs, const llvm::SmallVectorImpl<ScalarBinding> &scalars,
                     bool allScOut, int64_t rowsT, AscCodeBuilder &cb) {
  std::ostringstream sig; sig << "__simd_vf__ inline void " << vfName << "(";
  for (const auto &b : bufs) sig << "__ubuf__ " << b.cType << "* ub_" << b.name << ", ";
  sig << "__ubuf__ float* ub_scratch, ";
  for (const auto &s : scalars) sig << s.cType << " " << s.name << ", ";
  cb.open(sig.str() + "int32_t cur_rows, int32_t row_elems)");
  cb.line("vector_float vr0, vr1, vr2, vr3, vr4, vr5, vac;");
  cb.line("uint32_t c1=1u, c64=64u; vector_bool m1=asc_update_mask_b32(c1), m64=asc_update_mask_b32(c64);");
  cb.line("__ubuf__ float* ub_row_scr = ub_scratch + 256;");
  cb.line("__ubuf__ int32_t* ub_idx8 = reinterpret_cast<__ubuf__ int32_t*>(ub_row_scr + " + I(rowsT * 8 * 6) + ");");
  cb.line("(void)ub_row_scr; (void)ub_idx8; (void)m1; (void)m64;");

  std::string in0 = bufs.front().name, out0 = bufs.back().name, in1 = bufs.size() >= 3 ? bufs[1].name : in0;
  std::string inTy = bufs.front().cType, outTy = bufs.back().cType;
  auto ldVec = [&](const std::string &buf, const std::string &ct, const std::string &idx) {
    return (ct == "bfloat16_t" ? ("phylon_load_bf16(ub_" + buf + "+" + idx + ",mask)") : ct == "half" ? ("phylon_load_f16(ub_" + buf + "+" + idx + ",mask)") : ("asc_loadalign(ub_" + buf + "+" + idx + ")"));
  };
  auto stVec = [&](const std::string &buf, const std::string &ct, const std::string &idx, const std::string &v) {
    return (ct == "bfloat16_t" ? ("phylon_store_bf16(ub_" + buf + "+" + idx + "," + v + ",mask);") : ct == "half" ? ("phylon_store_f16(ub_" + buf + "+" + idx + "," + v + ",mask);") : ("asc_storealign(ub_" + buf + "+" + idx + "," + v + ",mask);"));
  };

  if (pk == "elementwise" || pk == "broadcast_elementwise") {
    llvm::DenseMap<Value, std::string> bufNames, bufTypes, baseScalMap;
    llvm::DenseSet<Value> rowConstBufs;
    for (const auto &b : bufs) if (b.mlirVal) {
      bufNames[b.mlirVal] = b.name; bufTypes[b.mlirVal] = b.cType;
      if (b.isRowConstVec) rowConstBufs.insert(b.mlirVal);
    }
    for (const auto &s : scalars) baseScalMap[s.mlirVal] = s.name;
    llvm::SmallVector<Operation *> allOps;
    for (Operation &op : fn.front().getOperations()) allOps.push_back(&op);
    cb.line("int32_t main_c = row_elems & ~63; (void)vac;");
    std::string rwTy16;
    bool rwWide = canEmitWide128(allOps, bufNames, bufTypes, baseScalMap, nullptr, rwTy16);
    if (rwWide) cb.line("uint32_t c16=128u; vector_bool m16=asc_update_mask_b16(c16); int32_t main128 = row_elems & ~127;");
    cb.open("for (int32_t r = 0; r < cur_rows; ++r)");
    cb.line("int32_t r_off = r * row_elems;");
    if (rwWide) {
      cb.open("for (int32_t c = 0; c < main128; c += 128)");
      llvm::DenseMap<Value, std::string> sW = baseScalMap;
      emitSimdSsaBodyWide128(allOps, bufNames, bufTypes, sW, rwTy16, cb, "r_off+c", nullptr, &rowConstBufs);
      cb.close();
      cb.open("for (int32_t c = main128; c < main_c; c += 64)");
      cb.line("vector_bool mask = m64;");
      llvm::DenseMap<Value, std::string> localScal = baseScalMap;
      emitSimdSsaBody(allOps, bufNames, bufTypes, localScal, cb, "r_off+c", nullptr, Value(), nullptr, 6, &rowConstBufs);
      cb.close();
    } else {
      cb.open("for (int32_t c = 0; c < main_c; c += 64)");
      cb.line("vector_bool mask = m64;");
      llvm::DenseMap<Value, std::string> localScal = baseScalMap;
      emitSimdSsaBody(allOps, bufNames, bufTypes, localScal, cb, "r_off+c", nullptr, Value(), nullptr, 6, &rowConstBufs);
      cb.close();
    }
    cb.open("if (main_c < row_elems)");
    cb.line("int32_t c = main_c; uint32_t rem = static_cast<uint32_t>(row_elems - main_c); vector_bool mask = asc_update_mask_b32(rem);");
    llvm::DenseMap<Value, std::string> tailScal = baseScalMap;
    emitSimdSsaBody(allOps, bufNames, bufTypes, tailScal, cb, "r_off+c", nullptr, Value(), nullptr, 6, &rowConstBufs);
    cb.close();
    cb.close();
    cb.close();
    return;
  }
  if (pk == "reduction") {
    llvm::DenseMap<Value, std::string> bufNames, bufTypes, baseScalMap, extBrcSlots;
    llvm::DenseMap<Value, int> extBrcSlotIdx;
    llvm::DenseSet<Value> rowConstBufs;
    for (const auto &b : bufs) if (b.mlirVal) {
      bufNames[b.mlirVal] = b.name; bufTypes[b.mlirVal] = b.cType;
      if (b.isRowConstVec) rowConstBufs.insert(b.mlirVal);
    }
    for (const auto &s : scalars) baseScalMap[s.mlirVal] = s.name;

    llvm::SmallVector<Operation *> allOps;
    for (Operation &op : fn.front().getOperations()) allOps.push_back(&op);

    // Check whether loop distribution across reduction stages fits <= 6 row scalar spill slots.
    bool hasRowScalIn = false;
    for (const auto &b : bufs) if (b.isRowScalarIn) hasRowScalIn = true;
    llvm::SmallVector<ReduceOp> redOps;
    for (Operation *op : allOps) if (auto r = dyn_cast<ReduceOp>(op)) redOps.push_back(r);

    auto canDistributedStages = [&]() -> bool {
      if (hasRowScalIn || redOps.empty()) return false;
      llvm::DenseSet<Value> knownScal;
      for (const auto &s : scalars) knownScal.insert(s.mlirVal);
      for (Operation *op : allOps) {
        if (isa<arith::ConstantOp, ProgramIdOp>(op) && op->getNumResults() == 1) knownScal.insert(op->getResult(0));
      }
      int spillCount = 0;
      llvm::SmallPtrSet<Operation *, 32> simDone;
      for (Operation *op : allOps) if (isa<arith::ConstantOp, ProgramIdOp>(op)) simDone.insert(op);
      auto simScal = [&]() {
        bool ch = true;
        while (ch) {
          ch = false;
          for (Operation *op : allOps) {
            if (simDone.count(op) || op->getNumResults() != 1 || isa<RankedTensorType>(op->getResult(0).getType())) continue;
            if (isa<ReduceOp, LoadOp, StoreOp, ArangeOp, SplatOp, BroadcastOp, ExpandDimsOp, func::ReturnOp>(op)) continue;
            bool ok = true;
            for (Value o : op->getOperands()) if (!knownScal.count(o)) { ok = false; break; }
            if (ok) { simDone.insert(op); knownScal.insert(op->getResult(0)); ch = true; }
          }
        }
      };
      simScal();
      for (ReduceOp red : redOps) {
        simDone.insert(red.getOperation());
        llvm::DenseSet<Value> stVals;
        llvm::SmallPtrSet<Operation *, 16> stPost;
        stVals.insert(red.getResult());
        knownScal.insert(red.getResult());
        bool ch = true;
        while (ch) {
          ch = false;
          for (Operation *op : allOps) {
            if (simDone.count(op) || op->getNumResults() != 1 || isa<RankedTensorType>(op->getResult(0).getType())) continue;
            if (isa<ReduceOp, LoadOp, StoreOp, ArangeOp, SplatOp, BroadcastOp, ExpandDimsOp, func::ReturnOp>(op)) continue;
            bool ok = true;
            for (Value o : op->getOperands()) if (!knownScal.count(o)) { ok = false; break; }
            if (!ok) continue;
            if (!isa<arith::ExtFOp, arith::TruncFOp, arith::NegFOp, math::AbsFOp, math::SqrtOp, math::ExpOp,
                     math::LogOp, math::RsqrtOp, arith::AddFOp, arith::SubFOp, arith::MulFOp, arith::DivFOp,
                     arith::MaximumFOp, arith::MinimumFOp>(op)) return false;
            simDone.insert(op); stPost.insert(op);
            stVals.insert(op->getResult(0)); knownScal.insert(op->getResult(0));
            ch = true;
          }
        }
        for (Value v : stVals) {
          bool liveOut = false;
          for (Operation *u : v.getUsers()) if (!stPost.count(u)) { liveOut = true; break; }
          if (liveOut) ++spillCount;
        }
      }
      return spillCount <= 6;
    };

    if (canDistributedStages()) {
      llvm::SmallPtrSet<Operation *, 32> doneOps;
      int nextRowSlot = 0;
      for (Operation *op : allOps) {
        if (auto cst = dyn_cast<arith::ConstantOp>(op)) {
          if (auto fa = dyn_cast<FloatAttr>(cst.getValue())) baseScalMap[cst.getResult()] = fmtFloat(fa.getValueAsDouble());
          else if (auto ia = dyn_cast<IntegerAttr>(cst.getValue())) baseScalMap[cst.getResult()] = I(ia.getInt());
          doneOps.insert(op);
        } else if (isa<ProgramIdOp>(op)) {
          baseScalMap[op->getResult(0)] = "0"; doneOps.insert(op);
        }
      }
      auto evalPureScalars = [&]() {
        bool changed = true;
        while (changed) {
          changed = false;
          for (Operation *op : allOps) {
            if (doneOps.count(op) || op->getNumResults() != 1 || isa<RankedTensorType>(op->getResult(0).getType())) continue;
            if (isa<ReduceOp, LoadOp, StoreOp, ArangeOp, SplatOp, BroadcastOp, ExpandDimsOp, func::ReturnOp>(op)) continue;
            bool ready = true;
            for (Value o : op->getOperands()) if (!baseScalMap.count(o)) { ready = false; break; }
            if (!ready) continue;
            doneOps.insert(op); changed = true; Value rv = op->getResult(0);
            auto g = [&](Value v) { return baseScalMap.count(v) ? baseScalMap[v] : "0.0f"; };
            if (isa<arith::ExtFOp, arith::TruncFOp>(op)) baseScalMap[rv] = g(op->getOperand(0));
            else if (isa<arith::NegFOp>(op)) baseScalMap[rv] = "(-(" + g(op->getOperand(0)) + "))";
            else if (isa<arith::AddFOp>(op)) baseScalMap[rv] = "(" + g(op->getOperand(0)) + "+" + g(op->getOperand(1)) + ")";
            else if (isa<arith::SubFOp>(op)) baseScalMap[rv] = "(" + g(op->getOperand(0)) + "-" + g(op->getOperand(1)) + ")";
            else if (isa<arith::MulFOp>(op)) baseScalMap[rv] = "(" + g(op->getOperand(0)) + "*" + g(op->getOperand(1)) + ")";
            else if (isa<arith::DivFOp>(op)) baseScalMap[rv] = "(" + g(op->getOperand(0)) + "/" + g(op->getOperand(1)) + ")";
            else baseScalMap[rv] = "0.0f";
          }
        }
      };
      auto buildSlice = [&](ArrayRef<Value> roots) {
        llvm::SmallPtrSet<Operation *, 32> need;
        for (llvm::SmallVector<Value, 32> wl(roots.begin(), roots.end()); !wl.empty();) {
          Value v = wl.pop_back_val();
          if (extBrcSlots.count(v) || baseScalMap.count(v)) continue;
          Operation *d = v.getDefiningOp();
          if (d && need.insert(d).second) wl.append(d->operand_begin(), d->operand_end());
        }
        llvm::SmallVector<Operation *> ordered;
        for (Operation *op : allOps) if (need.count(op) && !isa<ReduceOp, StoreOp>(op)) ordered.push_back(op);
        return ordered;
      };

      evalPureScalars();
      cb.line("int32_t main_c = row_elems & ~63; (void)vac;");
      for (ReduceOp red : redOps) {
        std::string kind = red.getKind().str();
        std::string ident = (kind == "max") ? "-3.4e38f" : (kind == "min" ? "3.4e38f" : "0.0f");
        std::string rComb = (kind == "max") ? "asc_max" : (kind == "min" ? "asc_min" : "asc_add");
        std::string rFin = (kind == "max") ? "asc_reduce_max" : (kind == "min" ? "asc_reduce_min" : "asc_reduce_sum");
        auto sliceOps = buildSlice({red.getInput()});

        // Collect all scalar post-ops reachable using baseScalMap + prior extBrcSlots + this reduction's result.
        doneOps.insert(red.getOperation());
        llvm::SmallVector<Operation *> stagePostOps;
        llvm::SmallPtrSet<Operation *, 16> stagePostSet;
        llvm::DenseSet<Value> stageVals;
        stageVals.insert(red.getResult());
        bool ch = true;
        while (ch) {
          ch = false;
          for (Operation *op : allOps) {
            if (doneOps.count(op) || op->getNumResults() != 1 || isa<RankedTensorType>(op->getResult(0).getType())) continue;
            if (isa<ReduceOp, LoadOp, StoreOp, ArangeOp, SplatOp, BroadcastOp, ExpandDimsOp, func::ReturnOp>(op)) continue;
            bool ok = true;
            for (Value o : op->getOperands()) if (!baseScalMap.count(o) && !extBrcSlots.count(o) && !stageVals.count(o)) { ok = false; break; }
            if (!ok) continue;
            doneOps.insert(op); stagePostOps.push_back(op); stagePostSet.insert(op);
            stageVals.insert(op->getResult(0)); ch = true;
          }
        }
        llvm::SmallVector<std::pair<Value, int>> liveOuts;
        auto pushIfLive = [&](Value v) {
          for (Operation *u : v.getUsers()) {
            if (!stagePostSet.count(u)) { liveOuts.push_back({v, nextRowSlot++}); break; }
          }
        };
        pushIfLive(red.getResult());
        for (Operation *op : stagePostOps) pushIfLive(op->getResult(0));

        cb.open("for (int32_t r = 0; r < cur_rows; ++r)");
        cb.line("int32_t r_off = r * row_elems;");
        cb.line("vac = asc_duplicate_scalar(" + ident + ", m64);");
        cb.open("for (int32_t c = 0; c < main_c; c += 64)");
        cb.line("vector_bool mask = m64;");
        llvm::DenseMap<Value, std::string> localScal = baseScalMap;
        std::string rinVar;
        emitSimdSsaBody(sliceOps, bufNames, bufTypes, localScal, cb, "r_off+c", &extBrcSlots, red.getInput(), &rinVar, 6, &rowConstBufs);
        cb.line(rComb + "(vac, vac, " + rinVar + ", m64);");
        cb.close();
        cb.open("if (main_c < row_elems)");
        cb.line("int32_t c = main_c; uint32_t rem = static_cast<uint32_t>(row_elems - main_c); vector_bool mask = asc_update_mask_b32(rem);");
        llvm::DenseMap<Value, std::string> tailScal = baseScalMap;
        std::string tailRin;
        emitSimdSsaBody(sliceOps, bufNames, bufTypes, tailScal, cb, "r_off+c", &extBrcSlots, red.getInput(), &tailRin, 6, &rowConstBufs);
        cb.line(tailRin + " = asc_select(" + tailRin + ", asc_duplicate_scalar(" + ident + ", m64), mask);");
        cb.line(rComb + "(vac, vac, " + tailRin + ", m64);");
        cb.close();

        // Evaluate stage post-reduction scalars purely in registers (vr0..vr4, vr5 scratch) with zero barriers.
        llvm::DenseMap<Value, std::string> regMap;
        llvm::DenseMap<Value, int> lastPostUse;
        for (int idx = 0; idx < static_cast<int>(stagePostOps.size()); ++idx)
          for (Value o : stagePostOps[idx]->getOperands()) lastPostUse[o] = idx;
        for (const auto &lo : liveOuts) lastPostUse[lo.first] = static_cast<int>(stagePostOps.size());
        std::array<bool, 5> busy{true, false, false, false, false};
        std::array<int, 5> lastT{lastPostUse.count(red.getResult()) ? lastPostUse[red.getResult()] : -1, -1, -1, -1, -1};
        cb.line("vr0 = " + rFin + "(vac, m64);");
        regMap[red.getResult()] = "vr0";
        auto allocR = [&](Value rv, int idx) {
          for (int s = 0; s < 5; ++s) if (busy[s] && lastT[s] < idx) { busy[s] = false; lastT[s] = -1; }
          int lu = lastPostUse.count(rv) ? lastPostUse[rv] : idx;
          for (int s = 0; s < 5; ++s) if (!busy[s]) { busy[s] = true; lastT[s] = lu; regMap[rv] = "vr" + I(s); return "vr" + I(s); }
          busy[4] = true; lastT[4] = lu; regMap[rv] = "vr4"; return std::string("vr4");
        };
        auto getR = [&](Value v, int tmpSlot) -> std::string {
          if (regMap.count(v)) return regMap[v];
          std::string t = "vr" + I(tmpSlot);
          if (extBrcSlots.count(v)) cb.line(t + " = asc_loadalign(" + extBrcSlots[v] + ");");
          else cb.line(t + " = asc_duplicate_scalar(static_cast<float>(" + (baseScalMap.count(v) ? baseScalMap[v] : "0.0f") + "), m1);");
          return t;
        };
        for (int idx = 0; idx < static_cast<int>(stagePostOps.size()); ++idx) {
          Operation *op = stagePostOps[idx]; Value rv = op->getResult(0);
          if (isa<arith::ExtFOp, arith::TruncFOp>(op)) {
            Value a0 = op->getOperand(0);
            if (regMap.count(a0)) regMap[rv] = regMap[a0];
            else { std::string d = allocR(rv, idx); std::string s = getR(a0, 5); if (s != d) cb.line(d + " = " + s + ";"); }
            continue;
          }
          if (op->getNumOperands() == 1) {
            std::string s0 = getR(op->getOperand(0), 5), d = allocR(rv, idx);
            if (isa<arith::NegFOp>(op)) cb.line("asc_neg(" + d + "," + s0 + ",m1);");
            else if (isa<math::AbsFOp>(op)) cb.line("asc_abs(" + d + "," + s0 + ",m1);");
            else if (isa<math::SqrtOp>(op)) cb.line("asc_sqrt(" + d + "," + s0 + ",m1);");
            else if (isa<math::ExpOp>(op)) cb.line("asc_exp(" + d + "," + s0 + ",m1);");
            else if (isa<math::LogOp>(op)) cb.line("asc_ln(" + d + "," + s0 + ",m1);");
            else if (isa<math::RsqrtOp>(op)) cb.line("asc_sqrt(" + d + "," + s0 + ",m1); vr5=asc_duplicate_scalar(1.0f,m1); asc_div(" + d + ",vr5," + d + ",m1);");
          } else if (op->getNumOperands() >= 2) {
            std::string s0 = getR(op->getOperand(0), 5);
            std::string s1 = getR(op->getOperand(1), regMap.count(op->getOperand(0)) ? 5 : 4);
            std::string d = allocR(rv, idx);
            if (isa<arith::AddFOp>(op)) cb.line("asc_add(" + d + "," + s0 + "," + s1 + ",m1);");
            else if (isa<arith::SubFOp>(op)) cb.line("asc_sub(" + d + "," + s0 + "," + s1 + ",m1);");
            else if (isa<arith::MulFOp>(op)) cb.line("asc_mul(" + d + "," + s0 + "," + s1 + ",m1);");
            else if (isa<arith::DivFOp>(op)) cb.line("asc_div(" + d + "," + s0 + "," + s1 + ",m1);");
            else if (isa<arith::MaximumFOp>(op)) cb.line("asc_max(" + d + "," + s0 + "," + s1 + ",m1);");
            else if (isa<arith::MinimumFOp>(op)) cb.line("asc_min(" + d + "," + s0 + "," + s1 + ",m1);");
          }
        }
        for (const auto &lo : liveOuts) {
          std::string ptr = "ub_row_scr + " + I(lo.second * rowsT * 8) + " + r * 8";
          cb.line("asc_storealign(" + ptr + ", " + regMap[lo.first] + ", m1);");
        }
        cb.close();
        if (!liveOuts.empty()) cb.line("asc_mem_bar(VST_VLD);");
        for (const auto &lo : liveOuts) {
          extBrcSlots[lo.first] = "ub_row_scr + " + I(lo.second * rowsT * 8) + " + r * 8";
          extBrcSlotIdx[lo.first] = lo.second;
        }
      }

      if (allScOut) {
        bool directSlot = false;
        int directSl = 0;
        llvm::SmallVector<StoreOp> scStores;
        for (Operation *op : allOps) if (auto st = dyn_cast<StoreOp>(op)) scStores.push_back(st);
        if (scStores.size() == 1 && extBrcSlotIdx.count(scStores[0].getValue())) {
          directSlot = true;
          directSl = extBrcSlotIdx[scStores[0].getValue()];
        }
        if (!directSlot) {
          cb.open("for (int32_t r = 0; r < cur_rows; ++r)");
          for (StoreOp st : scStores) {
            Value v = st.getValue();
            if (extBrcSlots.count(v)) cb.line("vr0 = asc_loadalign(" + extBrcSlots[v] + ");");
            else cb.line("vr0 = asc_duplicate_scalar(static_cast<float>(" + (baseScalMap.count(v) ? baseScalMap[v] : "0.0f") + "), m1);");
            cb.line("asc_storealign(ub_row_scr + r * 8, vr0, m1);");
          }
          cb.close();
          cb.line("asc_mem_bar(VST_VLD);");
        }
        cb.line("uint32_t cr=static_cast<uint32_t>(cur_rows); vector_bool mask=asc_update_mask_b32(cr);");
        std::string gSrc = directSlot ? ("ub_row_scr + " + I(directSl * rowsT * 8)) : "ub_row_scr";
        cb.line(stVec(out0, outTy, "0", "asc_gather(" + gSrc + ", reinterpret_cast<vector_uint32_t>(asc_loadalign(ub_idx8)), mask)"));
      } else {
        llvm::SmallVector<StoreOp> vecStores;
        for (Operation *op : allOps) if (auto st = dyn_cast<StoreOp>(op)) vecStores.push_back(st);
        cb.open("for (int32_t r = 0; r < cur_rows; ++r)");
        cb.line("int32_t r_off = r * row_elems;");
        auto emitVecSlice = [&](llvm::ArrayRef<Operation *> sliceOps) {
          std::string stTy16;
          if (canEmitWide128(sliceOps, bufNames, bufTypes, baseScalMap, &extBrcSlots, stTy16)) {
            cb.line("{ uint32_t c16=128u; vector_bool m16=asc_update_mask_b16(c16); int32_t main128=row_elems&~127;");
            cb.open("for (int32_t c = 0; c < main128; c += 128)");
            llvm::DenseMap<Value, std::string> sW = baseScalMap;
            emitSimdSsaBodyWide128(sliceOps, bufNames, bufTypes, sW, stTy16, cb, "r_off+c", &extBrcSlots, &rowConstBufs);
            cb.close();
            cb.open("for (int32_t c = main128; c < main_c; c += 64)");
            cb.line("vector_bool mask = m64;");
            llvm::DenseMap<Value, std::string> localScal = baseScalMap;
            emitSimdSsaBody(sliceOps, bufNames, bufTypes, localScal, cb, "r_off+c", &extBrcSlots, Value(), nullptr, 6, &rowConstBufs);
            cb.close();
            cb.line("}");
          } else {
            cb.open("for (int32_t c = 0; c < main_c; c += 64)");
            cb.line("vector_bool mask = m64;");
            llvm::DenseMap<Value, std::string> localScal = baseScalMap;
            emitSimdSsaBody(sliceOps, bufNames, bufTypes, localScal, cb, "r_off+c", &extBrcSlots, Value(), nullptr, 6, &rowConstBufs);
            cb.close();
          }
          cb.open("if (main_c < row_elems)");
          cb.line("int32_t c = main_c; uint32_t rem = static_cast<uint32_t>(row_elems - main_c); vector_bool mask = asc_update_mask_b32(rem);");
          llvm::DenseMap<Value, std::string> tailScal = baseScalMap;
          emitSimdSsaBody(sliceOps, bufNames, bufTypes, tailScal, cb, "r_off+c", &extBrcSlots, Value(), nullptr, 6, &rowConstBufs);
          cb.close();
        };
        if (vecStores.size() > 1) {
          for (StoreOp st : vecStores) {
            auto sliceOps = buildSlice({st.getValue()});
            sliceOps.push_back(st.getOperation());
            emitVecSlice(sliceOps);
          }
        } else {
          llvm::SmallVector<Value> storeRoots;
          for (StoreOp st : vecStores) storeRoots.push_back(st.getValue());
          auto sliceOps = buildSlice(storeRoots);
          for (StoreOp st : vecStores) sliceOps.push_back(st.getOperation());
          emitVecSlice(sliceOps);
        }
        cb.close();
      }
      cb.close();
      return;
    }
    cb.open("for (int32_t r = 0; r < cur_rows; ++r)");
    cb.line("int32_t r_off = r * row_elems;");
    llvm::SmallPtrSet<Operation *, 32> doneOps;
    int nextSlot = 0;
    auto allocSlot = [&]() { int s = nextSlot; nextSlot = (nextSlot + 1) % 24; return s; };

    for (Operation *op : allOps) {
      if (auto cst = dyn_cast<arith::ConstantOp>(op)) {
        if (auto fa = dyn_cast<FloatAttr>(cst.getValue())) baseScalMap[cst.getResult()] = fmtFloat(fa.getValueAsDouble());
        else if (auto ia = dyn_cast<IntegerAttr>(cst.getValue())) baseScalMap[cst.getResult()] = I(ia.getInt());
        doneOps.insert(op);
      } else if (isa<ProgramIdOp>(op)) {
        baseScalMap[op->getResult(0)] = "0"; doneOps.insert(op);
      } else if (auto ld = dyn_cast<LoadOp>(op)) {
        if (!isa<RankedTensorType>(ld.getResult().getType())) {
          if (auto it = bufNames.find(ld.getBase()); it != bufNames.end()) {
            baseScalMap[ld.getResult()] = "static_cast<float>(ub_" + it->second + "[r])";
          }
          doneOps.insert(op);
        }
      }
    }

    auto emitPostScalars = [&]() {
      bool changed = true;
      while (changed) {
        changed = false;
        for (Operation *op : allOps) {
          if (doneOps.count(op) || op->getNumResults() != 1 || isa<RankedTensorType>(op->getResult(0).getType())) continue;
          if (isa<ReduceOp, LoadOp, StoreOp, ArangeOp, SplatOp, BroadcastOp, ExpandDimsOp, func::ReturnOp>(op)) continue;
          bool ready = true, usesSlot = false;
          for (Value o : op->getOperands()) {
            if (extBrcSlots.count(o)) usesSlot = true;
            else if (!baseScalMap.count(o)) { ready = false; break; }
          }
          if (!ready) continue;
          doneOps.insert(op);
          changed = true;
          Value rv = op->getResult(0);
          if (!usesSlot) {
            auto g = [&](Value v) { return baseScalMap.count(v) ? baseScalMap[v] : "0.0f"; };
            if (isa<arith::ExtFOp, arith::TruncFOp>(op)) baseScalMap[rv] = g(op->getOperand(0));
            else if (isa<arith::NegFOp>(op)) baseScalMap[rv] = "(-(" + g(op->getOperand(0)) + "))";
            else if (isa<arith::AddFOp>(op)) baseScalMap[rv] = "(" + g(op->getOperand(0)) + "+" + g(op->getOperand(1)) + ")";
            else if (isa<arith::SubFOp>(op)) baseScalMap[rv] = "(" + g(op->getOperand(0)) + "-" + g(op->getOperand(1)) + ")";
            else if (isa<arith::MulFOp>(op)) baseScalMap[rv] = "(" + g(op->getOperand(0)) + "*" + g(op->getOperand(1)) + ")";
            else if (isa<arith::DivFOp>(op)) baseScalMap[rv] = "(" + g(op->getOperand(0)) + "/" + g(op->getOperand(1)) + ")";
            else baseScalMap[rv] = "0.0f";
            continue;
          }
          auto loadOp = [&](Value v, const std::string &reg) {
            if (extBrcSlots.count(v)) cb.line(reg + "=asc_loadalign_brc_elem(" + extBrcSlots[v] + ");");
            else cb.line(reg + "=asc_duplicate_scalar(static_cast<float>(" + baseScalMap[v] + "),m1);");
          };
          int sl = allocSlot();
          std::string slPtr = "ub_scratch+" + I(sl * 8);
          if (isa<arith::ExtFOp, arith::TruncFOp>(op)) { extBrcSlots[rv] = extBrcSlots[op->getOperand(0)]; continue; }
          if (op->getNumOperands() == 1) {
            loadOp(op->getOperand(0), "vr0");
            if (isa<arith::NegFOp>(op)) cb.line("asc_neg(vr0,vr0,m1);");
            else if (isa<math::AbsFOp>(op)) cb.line("asc_abs(vr0,vr0,m1);");
            else if (isa<math::SqrtOp>(op)) cb.line("asc_sqrt(vr0,vr0,m1);");
            else if (isa<math::ExpOp>(op)) cb.line("asc_exp(vr0,vr0,m1);");
            else if (isa<math::LogOp>(op)) cb.line("asc_ln(vr0,vr0,m1);");
            else if (isa<math::RsqrtOp>(op)) cb.line("asc_sqrt(vr0,vr0,m1); vr1=asc_duplicate_scalar(1.0f,m1); asc_div(vr0,vr1,vr0,m1);");
          } else if (op->getNumOperands() >= 2) {
            loadOp(op->getOperand(0), "vr0"); loadOp(op->getOperand(1), "vr1");
            if (isa<arith::AddFOp>(op)) cb.line("asc_add(vr0,vr0,vr1,m1);");
            else if (isa<arith::SubFOp>(op)) cb.line("asc_sub(vr0,vr0,vr1,m1);");
            else if (isa<arith::MulFOp>(op)) cb.line("asc_mul(vr0,vr0,vr1,m1);");
            else if (isa<arith::DivFOp>(op)) cb.line("asc_div(vr0,vr0,vr1,m1);");
            else if (isa<arith::MaximumFOp>(op)) cb.line("asc_max(vr0,vr0,vr1,m1);");
            else if (isa<arith::MinimumFOp>(op)) cb.line("asc_min(vr0,vr0,vr1,m1);");
          }
          cb.line("asc_storealign(" + slPtr + ",vr0,m1); asc_mem_bar(VST_VLD);");
          extBrcSlots[rv] = slPtr;
        }
      }
    };

    auto buildSlice = [&](ArrayRef<Value> roots) {
      llvm::SmallPtrSet<Operation *, 32> need;
      for (llvm::SmallVector<Value, 32> wl(roots.begin(), roots.end()); !wl.empty();) {
        Value v = wl.pop_back_val();
        if (extBrcSlots.count(v) || baseScalMap.count(v)) continue;
        Operation *d = v.getDefiningOp();
        if (d && need.insert(d).second) wl.append(d->operand_begin(), d->operand_end());
      }
      llvm::SmallVector<Operation *> ordered;
      for (Operation *op : allOps) if (need.count(op) && !isa<ReduceOp, StoreOp>(op)) ordered.push_back(op);
      return ordered;
    };

    emitPostScalars();
    cb.line("int32_t main_c = row_elems & ~63; (void)vac;");
    for (Operation *op : allOps) {
      auto red = dyn_cast<ReduceOp>(op);
      if (!red) continue;
      std::string kind = red.getKind().str();
      std::string ident = (kind == "max") ? "-3.4e38f" : (kind == "min" ? "3.4e38f" : "0.0f");
      std::string rComb = (kind == "max") ? "asc_max" : (kind == "min" ? "asc_min" : "asc_add");
      std::string rFin = (kind == "max") ? "asc_reduce_max" : (kind == "min" ? "asc_reduce_min" : "asc_reduce_sum");
      auto sliceOps = buildSlice({red.getInput()});
      cb.line("vac = asc_duplicate_scalar(" + ident + ", m64);");
      cb.open("for (int32_t c = 0; c < main_c; c += 64)");
      cb.line("vector_bool mask = m64;");
      llvm::DenseMap<Value, std::string> localScal = baseScalMap;
      std::string rinVar;
      emitSimdSsaBody(sliceOps, bufNames, bufTypes, localScal, cb, "r_off+c", &extBrcSlots, red.getInput(), &rinVar, 6, &rowConstBufs);
      cb.line(rComb + "(vac, vac, " + rinVar + ", m64);");
      cb.close();
      cb.open("if (main_c < row_elems)");
      cb.line("int32_t c = main_c; uint32_t rem = static_cast<uint32_t>(row_elems - main_c); vector_bool mask = asc_update_mask_b32(rem);");
      llvm::DenseMap<Value, std::string> tailScal = baseScalMap;
      std::string tailRin;
      emitSimdSsaBody(sliceOps, bufNames, bufTypes, tailScal, cb, "r_off+c", &extBrcSlots, red.getInput(), &tailRin, 6, &rowConstBufs);
      cb.line(tailRin + " = asc_select(" + tailRin + ", asc_duplicate_scalar(" + ident + ", m64), mask);");
      cb.line(rComb + "(vac, vac, " + tailRin + ", m64);");
      cb.close();
      int sl = allocSlot();
      std::string slPtr = "ub_scratch+" + I(sl * 8);
      cb.line("asc_storealign(" + slPtr + ", " + rFin + "(vac, m64), m1); asc_mem_bar(VST_VLD);");
      extBrcSlots[red.getResult()] = slPtr;
      doneOps.insert(op);
      emitPostScalars();
    }

    if (allScOut) {
      for (Operation *op : allOps) if (auto st = dyn_cast<StoreOp>(op)) {
        Value v = st.getValue();
        if (extBrcSlots.count(v)) cb.line("vr0 = asc_loadalign(" + extBrcSlots[v] + ");");
        else cb.line("vr0 = asc_duplicate_scalar(static_cast<float>(" + (baseScalMap.count(v) ? baseScalMap[v] : "0.0f") + "), m1);");
        cb.line("asc_storealign(ub_row_scr + r * 8, vr0, m1);");
      }
    } else {
      llvm::SmallVector<Value> storeRoots;
      for (Operation *op : allOps) if (auto st = dyn_cast<StoreOp>(op)) { storeRoots.push_back(st.getValue()); }
      auto sliceOps = buildSlice(storeRoots);
      for (Operation *op : allOps) if (isa<StoreOp>(op)) sliceOps.push_back(op);
      cb.open("for (int32_t c = 0; c < main_c; c += 64)");
      cb.line("vector_bool mask = m64;");
      llvm::DenseMap<Value, std::string> localScal = baseScalMap;
      emitSimdSsaBody(sliceOps, bufNames, bufTypes, localScal, cb, "r_off+c", &extBrcSlots, Value(), nullptr, 6, &rowConstBufs);
      cb.close();
      cb.open("if (main_c < row_elems)");
      cb.line("int32_t c = main_c; uint32_t rem = static_cast<uint32_t>(row_elems - main_c); vector_bool mask = asc_update_mask_b32(rem);");
      llvm::DenseMap<Value, std::string> tailScal = baseScalMap;
      emitSimdSsaBody(sliceOps, bufNames, bufTypes, tailScal, cb, "r_off+c", &extBrcSlots, Value(), nullptr, 6, &rowConstBufs);
      cb.close();
    }
  } else if (pk.rfind("norm_", 0) == 0) {
    std::string nk = (vplan && vplan.getAs<StringAttr>("norm_kind")) ? vplan.getAs<StringAttr>("norm_kind").getValue().str() : "rms_norm";
    double eps = (vplan && vplan.getAs<FloatAttr>("norm_eps")) ? vplan.getAs<FloatAttr>("norm_eps").getValueAsDouble() : 1e-5;
    if (nk == "layer_norm" || nk == "layer" || nk == "instance_norm" || nk == "group_norm" || nk == "batch_norm") {
      cb.line("vr5=asc_duplicate_scalar(0.0f,m64);");
      cb.open("for (int32_t c=0; c<row_elems; c+=64)");
      cb.line("uint32_t rem=static_cast<uint32_t>((row_elems-c)<64?(row_elems-c):64); vector_bool mask=asc_update_mask_b32(rem);");
      cb.line("vr0=" + ldVec(in0, inTy, "r_off+c") + "; if (rem<64u) vr0=asc_select(vr0,asc_duplicate_scalar(0.0f,m64),mask); asc_add(vr5,vr5,vr0,m64);");
      cb.close();
      cb.line("asc_storealign(ub_scratch,asc_reduce_sum(vr5,m64),m1); asc_mem_bar(VST_VLD); vr1=asc_mul_scalar(asc_loadalign_brc_elem(ub_scratch),1.0f/static_cast<float>(row_elems),m64); asc_storealign(ub_scratch,vr1,m1); asc_mem_bar(VST_VLD);");
      cb.line("vr5=asc_duplicate_scalar(0.0f,m64);");
      cb.open("for (int32_t c=0; c<row_elems; c+=64)");
      cb.line("uint32_t rem=static_cast<uint32_t>((row_elems-c)<64?(row_elems-c):64); vector_bool mask=asc_update_mask_b32(rem);");
      cb.line("vr0=asc_sub(" + ldVec(in0, inTy, "r_off+c") + ",asc_loadalign_brc_elem(ub_scratch),m64); if (rem<64u) vr0=asc_select(vr0,asc_duplicate_scalar(0.0f,m64),mask); vr5=asc_fma(vr0,vr0,vr5,m64);");
      cb.close();
      cb.line("asc_storealign(ub_scratch+8,asc_reduce_sum(vr5,m64),m1); asc_mem_bar(VST_VLD); vr1=asc_add_scalar(asc_mul_scalar(asc_loadalign_brc_elem(ub_scratch+8),1.0f/static_cast<float>(row_elems),m1)," + fmtFloat(eps) + ",m1); asc_sqrt(vr1,vr1,m1); vr2=asc_duplicate_scalar(1.0f,m1); asc_div(vr1,vr2,vr1,m1); asc_storealign(ub_scratch+8,vr1,m1); asc_mem_bar(VST_VLD);");
      cb.open("for (int32_t c=0; c<row_elems; c+=64)");
      cb.line("uint32_t rem=static_cast<uint32_t>((row_elems-c)<64?(row_elems-c):64); vector_bool mask=asc_update_mask_b32(rem);");
      cb.line("vr0=asc_mul(asc_sub(" + ldVec(in0, inTy, "r_off+c") + ",asc_loadalign_brc_elem(ub_scratch),mask),asc_loadalign_brc_elem(ub_scratch+8),mask); " + stVec(out0, outTy, "r_off+c", "vr0"));
      cb.close();
    } else {
      cb.line("vr5=asc_duplicate_scalar(0.0f,m64);");
      cb.open("for (int32_t c=0; c<row_elems; c+=64)");
      cb.line("uint32_t rem=static_cast<uint32_t>((row_elems-c)<64?(row_elems-c):64); vector_bool mask=asc_update_mask_b32(rem);");
      cb.line("vr0=" + ldVec(in0, inTy, "r_off+c") + "; if (rem<64u) vr0=asc_select(vr0,asc_duplicate_scalar(0.0f,m64),mask); vr5=asc_fma(vr0,vr0,vr5,m64);");
      cb.close();
      std::string mulRms = (nk == "l2_norm" || nk == "frobenius_norm" || nk == "l2") ? "asc_loadalign_brc_elem(ub_scratch)" : ("asc_mul_scalar(asc_loadalign_brc_elem(ub_scratch),1.0f/static_cast<float>(row_elems),m1)");
      cb.line("asc_storealign(ub_scratch,asc_reduce_sum(vr5,m64),m1); asc_mem_bar(VST_VLD); vr1=asc_add_scalar(" + mulRms + "," + fmtFloat(eps) + ",m1); asc_sqrt(vr1,vr1,m1); vr2=asc_duplicate_scalar(1.0f,m1); asc_div(vr1,vr2,vr1,m1); asc_storealign(ub_scratch,vr1,m1); asc_mem_bar(VST_VLD);");
      cb.open("for (int32_t c=0; c<row_elems; c+=64)");
      cb.line("uint32_t rem=static_cast<uint32_t>((row_elems-c)<64?(row_elems-c):64); vector_bool mask=asc_update_mask_b32(rem);");
      cb.line("vr0=asc_mul(" + ldVec(in0, inTy, "r_off+c") + ",asc_loadalign_brc_elem(ub_scratch),mask); " + stVec(out0, outTy, "r_off+c", "vr0"));
      cb.close();
    }
  } else if (pk == "online_softmax" || pk == "log_softmax" || pk == "recurrence_online_softmax") {
    bool isLog = (pk == "log_softmax");
    double eps = (vplan && vplan.getAs<FloatAttr>("recurrence_eps")) ? vplan.getAs<FloatAttr>("recurrence_eps").getValueAsDouble() : 1e-6;
    cb.line("vr5=asc_duplicate_scalar(-3.4e38f,m64);");
    cb.open("for (int32_t c=0; c<row_elems; c+=64)");
    cb.line("uint32_t rem=static_cast<uint32_t>((row_elems-c)<64?(row_elems-c):64); vector_bool mask=asc_update_mask_b32(rem);");
    cb.line("vr0=" + ldVec(in0, inTy, "r_off+c") + "; if (rem<64u) vr0=asc_select(vr0,asc_duplicate_scalar(-3.4e38f,m64),mask); asc_max(vr5,vr5,vr0,m64);");
    cb.close();
    cb.line("asc_storealign(ub_scratch,asc_reduce_max(vr5,m64),m1); asc_mem_bar(VST_VLD);");
    cb.line("vr5=asc_duplicate_scalar(0.0f,m64);");
    cb.open("for (int32_t c=0; c<row_elems; c+=64)");
    cb.line("uint32_t rem=static_cast<uint32_t>((row_elems-c)<64?(row_elems-c):64); vector_bool mask=asc_update_mask_b32(rem);");
    cb.line("vr0=asc_sub(" + ldVec(in0, inTy, "r_off+c") + ",asc_loadalign_brc_elem(ub_scratch),m64); asc_exp(vr0,vr0,m64); if (rem<64u) vr0=asc_select(vr0,asc_duplicate_scalar(0.0f,m64),mask); asc_add(vr5,vr5,vr0,m64);");
    cb.close();
    cb.line("asc_storealign(ub_scratch+8,asc_reduce_sum(vr5,m64),m1); asc_mem_bar(VST_VLD);");
    if (isLog) {
      cb.line("vr1=asc_max_scalar(asc_loadalign_brc_elem(ub_scratch+8)," + fmtFloat(eps) + ",m1); asc_ln(vr1,vr1,m1); asc_add(vr1,asc_loadalign_brc_elem(ub_scratch),vr1,m1); asc_storealign(ub_scratch+8,vr1,m1); asc_mem_bar(VST_VLD);");
      cb.open("for (int32_t c=0; c<row_elems; c+=64)");
      cb.line("uint32_t rem=static_cast<uint32_t>((row_elems-c)<64?(row_elems-c):64); vector_bool mask=asc_update_mask_b32(rem);");
      cb.line("vr0=asc_sub(" + ldVec(in0, inTy, "r_off+c") + ",asc_loadalign_brc_elem(ub_scratch+8),mask); " + stVec(out0, outTy, "r_off+c", "vr0"));
      cb.close();
    } else {
      cb.line("vr1=asc_div(asc_duplicate_scalar(1.0f,m1),asc_max_scalar(asc_loadalign_brc_elem(ub_scratch+8)," + fmtFloat(eps) + ",m1),m1); asc_storealign(ub_scratch+8,vr1,m1); asc_mem_bar(VST_VLD);");
      cb.open("for (int32_t c=0; c<row_elems; c+=64)");
      cb.line("uint32_t rem=static_cast<uint32_t>((row_elems-c)<64?(row_elems-c):64); vector_bool mask=asc_update_mask_b32(rem);");
      cb.line("vr0=asc_sub(" + ldVec(in0, inTy, "r_off+c") + ",asc_loadalign_brc_elem(ub_scratch),mask); asc_exp(vr0,vr0,mask); vr0=asc_mul(vr0,asc_loadalign_brc_elem(ub_scratch+8),mask); " + stVec(out0, outTy, "r_off+c", "vr0"));
      cb.close();
    }
  } else if (pk.rfind("loss_", 0) == 0) {
    std::string lk = (vplan && vplan.getAs<StringAttr>("loss_kind")) ? vplan.getAs<StringAttr>("loss_kind").getValue().str() : "mse";
    double beta = (vplan && vplan.getAs<FloatAttr>("loss_beta")) ? vplan.getAs<FloatAttr>("loss_beta").getValueAsDouble() : 1.0;
    cb.open("for (int32_t c=0; c<row_elems; c+=64)");
    cb.line("uint32_t rem=static_cast<uint32_t>((row_elems-c)<64?(row_elems-c):64); vector_bool mask=asc_update_mask_b32(rem);");
    cb.line("vr0=asc_sub(" + ldVec(in0, inTy, "r_off+c") + "," + ldVec(in1, bufs.size() >= 3 ? bufs[1].cType : inTy, "r_off+c") + ",mask);");
    if (lk == "l1") cb.line("asc_abs(vr0,vr0,mask);");
    else if (lk == "huber" || lk == "smooth_l1") cb.line("asc_abs(vr1,vr0,mask); vector_bool mb=asc_lt_scalar(vr1," + fmtFloat(beta) + ",mask); vr2=asc_mul_scalar(asc_mul(vr1,vr1,mask)," + fmtFloat(0.5 / beta) + ",mask); vr3=asc_add_scalar(vr1," + fmtFloat(-0.5 * beta) + ",mask); vr0=asc_select(vr2,vr3,mb);");
    else cb.line("asc_mul(vr0,vr0,vr0,mask);");
    cb.line(stVec(out0, outTy, "r_off+c", "vr0"));
    cb.close();
  }
  cb.close();
  if (pk == "reduction" && allScOut) {
    cb.line("asc_mem_bar(VST_VLD); uint32_t cr=static_cast<uint32_t>(cur_rows); vector_bool mr=asc_update_mask_b32(cr);");
    cb.line("asc_storealign(ub_" + out0 + ", asc_gather(ub_row_scr, reinterpret_cast<vector_uint32_t>(asc_loadalign(ub_idx8)), mr), mr);");
  }
  cb.close();
}

// Structural 3D Middle-Axis Reduction Emitter (`[OUTER, R_DIM, INNER] -> [OUTER, INNER]`, SimdVF 248 KiB DB).
EmitterResult emitStreamReduceMidKernel(func::FuncOp fn, DictionaryAttr sched) {
  std::string fnName = sanitizeIdent(fn.getSymName());
  int64_t l2S = (sched && sched.getAs<IntegerAttr>("l2_store_mode")) ? sched.getAs<IntegerAttr>("l2_store_mode").getInt() : 4;
  llvm::SmallVector<std::pair<BlockArgument, std::string>> allParams;
  llvm::DenseMap<Value, std::string> argName, bufType;
  int sIdx = 0;
  collectRawParams(fn, allParams, argName, bufType, sIdx);
  std::string inName = "buf_0", outName = "buf_1", inTy = "float", outTy = "float";
  int64_t inEB = 4, outEB = 4;
  llvm::SmallVector<std::string> scalNames;
  for (const auto &p : allParams) {
    if (isa<MemRefType>(p.first.getType())) {
      if (p.second == "buf_0") { inName = p.second; inTy = bufType[p.first]; inEB = mlirElemBytes(p.first.getType()); }
      else { outName = p.second; outTy = bufType[p.first]; outEB = mlirElemBytes(p.first.getType()); }
    } else scalNames.push_back(p.second);
  }
  std::string outerVar = scalNames.size() >= 1 ? scalNames[0] : "1";
  std::string rDimVar = scalNames.size() >= 2 ? scalNames[1] : "1";
  std::string innerVar = scalNames.size() >= 3 ? scalNames[2] : "1";

  scf::ForOp mainLoop;
  fn.walk([&](scf::ForOp f) { if (!mainLoop) mainLoop = f; });
  bool isArg = mainLoop && mainLoop.getInitArgs().size() == 2;
  bool hasMul = false, hasAbs = false, hasMax = false, hasMin = false, hasCmpGt = false;
  if (mainLoop) mainLoop.walk([&](Operation *op) {
    if (isa<arith::MulFOp>(op)) hasMul = true;
    else if (isa<math::AbsFOp>(op)) hasAbs = true;
    else if (isa<arith::MaximumFOp>(op)) hasMax = true;
    else if (isa<arith::MinimumFOp>(op)) hasMin = true;
    else if (auto c = dyn_cast<arith::CmpFOp>(op)) {
      if (c.getPredicate() == arith::CmpFPredicate::OGT || c.getPredicate() == arith::CmpFPredicate::UGT) hasCmpGt = true;
    }
  });
  std::string rKind = isArg ? (hasCmpGt ? "argmax" : "argmin") : hasMax ? "max" : hasMin ? "min" : hasMul ? "sum_sq" : hasAbs ? "l1" : "sum";

  constexpr int64_t CHUNK_I = 2048, B_R = 8;
  int64_t inSlotB = alignUpBytes(B_R * CHUNK_I * inEB, 512);
  int64_t offAcc = 2 * inSlotB;
  int64_t accB = alignUpBytes(CHUNK_I * 4, 512);
  int64_t offIdx = offAcc + accB;
  int64_t offOut = isArg ? (offIdx + accB) : offAcc + (outTy != "float" ? accB : 0);
  int64_t ubUsed = offOut + ((outTy != "float" || isArg) ? alignUpBytes(CHUNK_I * outEB, 512) : accB);

  AscCodeBuilder cb;
  cb.line("// Generated by Tenon MLIR 18.1.8 Ascend 950DT (dav-3510) AscVectorEmitter [stream_reduce_mid SimdVF]");
  cb.line("#include \"c_api/asc_simd.h\"");
  if (inTy == "bfloat16_t" || outTy == "bfloat16_t") { cb.line("#include \"simt_api/asc_bf16.h\""); emitBf16SimdHelpers(cb); }
  if (inTy == "half" || outTy == "half") { cb.line("#include \"simt_api/asc_fp16.h\""); emitF16SimdHelpers(cb); }
  cb.line();

  std::string midVf = fnName + "_mid_vf", finVf = fnName + "_fin_vf";
  cb.open("__simd_vf__ inline void " + midVf + "(__ubuf__ " + inTy + "* ub_in, __ubuf__ float* ub_acc, " +
          std::string(isArg ? "__ubuf__ int32_t* ub_idx, " : "") + "int32_t cur_r, int32_t cur_i, int32_t in_stride, int32_t r0, int32_t is_first)");
  cb.line("vector_float vr0, vr1, vr2, vr3, vr4;");
  cb.line("uint32_t c64=64u; vector_bool m64=asc_update_mask_b32(c64); (void)m64;");
  std::string ident = (rKind == "max" || rKind == "argmax") ? "-3.4e38f" : (rKind == "min" || rKind == "argmin" ? "3.4e38f" : "0.0f");
  if (!isArg) {
    auto emitPair = [&](const std::string &acc, const std::string &vx, const std::string &m) {
      if (rKind == "sum") cb.line("asc_add(" + acc + ", " + acc + ", " + vx + ", " + m + ");");
      else if (rKind == "sum_sq") cb.line(acc + " = asc_fma(" + vx + ", " + vx + ", " + acc + ", " + m + ");");
      else if (rKind == "l1") cb.line("asc_abs(vr4, " + vx + ", " + m + "); asc_add(" + acc + ", " + acc + ", vr4, " + m + ");");
      else if (rKind == "max") cb.line("asc_max(" + acc + ", " + acc + ", " + vx + ", " + m + ");");
      else cb.line("asc_min(" + acc + ", " + acc + ", " + vx + ", " + m + ");");
    };
    auto ldMid = [&](const std::string &ptr, const std::string &m) -> std::string {
      return (inTy == "bfloat16_t") ? ("phylon_load_bf16(" + ptr + ", " + m + ")") : (inTy == "half") ? ("phylon_load_f16(" + ptr + ", " + m + ")") : ("asc_loadalign(" + ptr + ")");
    };
    cb.line("int32_t main_i = cur_i & ~127;");
    cb.open("for (int32_t i=0; i<main_i; i+=128)");
    cb.line("vr0 = is_first ? asc_duplicate_scalar(" + ident + ", m64) : asc_loadalign(ub_acc + i);");
    cb.line("vr2 = is_first ? asc_duplicate_scalar(" + ident + ", m64) : asc_loadalign(ub_acc + i + 64);");
    cb.open("for (int32_t rr=0; rr<cur_r; ++rr)");
    cb.line("vr1 = " + ldMid("ub_in + rr * in_stride + i", "m64") + ";");
    cb.line("vr3 = " + ldMid("ub_in + rr * in_stride + i + 64", "m64") + ";");
    emitPair("vr0", "vr1", "m64");
    emitPair("vr2", "vr3", "m64");
    cb.close();
    cb.line("asc_storealign(ub_acc + i, vr0, m64); asc_storealign(ub_acc + i + 64, vr2, m64);");
    cb.close();
    cb.open("for (int32_t i=main_i; i<cur_i; i+=64)");
    cb.line("uint32_t rem=static_cast<uint32_t>((cur_i-i)<64?(cur_i-i):64); vector_bool mask=asc_update_mask_b32(rem);");
    cb.line("vr0 = is_first ? asc_duplicate_scalar(" + ident + ", mask) : asc_loadalign(ub_acc + i);");
    cb.open("for (int32_t rr=0; rr<cur_r; ++rr)");
    cb.line("vr1 = " + ldMid("ub_in + rr * in_stride + i", "mask") + ";");
    emitPair("vr0", "vr1", "mask");
    cb.close();
    cb.line("asc_storealign(ub_acc + i, vr0, mask);");
    cb.close();
  } else {
    cb.open("for (int32_t i=0; i<cur_i; i+=64)");
    cb.line("uint32_t rem=static_cast<uint32_t>((cur_i-i)<64?(cur_i-i):64); vector_bool mask=asc_update_mask_b32(rem);");
    cb.line("vr0 = is_first ? asc_duplicate_scalar(" + ident + ", mask) : asc_loadalign(ub_acc + i);");
    cb.line("vector_int32_t vi = is_first ? asc_duplicate_scalar(0, mask) : asc_loadalign(ub_idx + i);");
    cb.open("for (int32_t rr=0; rr<cur_r; ++rr)");
    cb.line(std::string("vr1 = ") + (inTy == "bfloat16_t" ? "phylon_load_bf16(ub_in + rr * in_stride + i, mask);" : inTy == "half" ? "phylon_load_f16(ub_in + rr * in_stride + i, mask);" : "asc_loadalign(ub_in + rr * in_stride + i);"));
    cb.line("vector_bool mb = is_first && (rr == 0) ? mask : " + std::string(rKind == "argmax" ? "asc_gt(vr1, vr0, mask)" : "asc_lt(vr1, vr0, mask)") + ";");
    cb.line("vr0 = asc_select(vr1, vr0, mb);");
    cb.line("vi = asc_select(asc_duplicate_scalar(r0 + rr, mask), vi, mb);");
    cb.close();
    cb.line("asc_storealign(ub_acc + i, vr0, mask);");
    cb.line("asc_storealign(ub_idx + i, vi, mask);");
    cb.close();
  }
  cb.close(); cb.line();

  if (isArg) {
    cb.open("__simd_vf__ inline void " + finVf + "(__ubuf__ int64_t* ub_out, __ubuf__ int32_t* ub_idx, int32_t cur_i)");
    cb.line("uint32_t c64=64u; vector_bool m64=asc_update_mask_b32(c64); vector_float vz=asc_duplicate_scalar(0.0f, m64);");
    cb.open("for (int32_t i=0; i<cur_i; i+=64)");
    cb.line("uint32_t rem=static_cast<uint32_t>((cur_i-i)<64?(cur_i-i):64); vector_float v0=reinterpret_cast<vector_float>(asc_loadalign(ub_idx + i)), lo, hi;");
    cb.line("asc_intlv(lo, hi, v0, vz);");
    cb.line("uint32_t rlo=(rem<32u?rem:32u)*2u; asc_storealign((__ubuf__ float*)(ub_out + i), lo, asc_update_mask_b32(rlo));");
    cb.line("if (rem > 32u) { uint32_t rhi=(rem-32u)*2u; asc_storealign((__ubuf__ float*)(ub_out + i + 32), hi, asc_update_mask_b32(rhi)); }");
    cb.close(); cb.close(); cb.line();
  } else if (outTy != "float") {
    cb.open("__simd_vf__ inline void " + finVf + "(__ubuf__ " + outTy + "* ub_out, __ubuf__ float* ub_acc, int32_t cur_i)");
    cb.open("for (int32_t i=0; i<cur_i; i+=64)");
    cb.line("uint32_t rem=static_cast<uint32_t>((cur_i-i)<64?(cur_i-i):64); vector_bool mask=asc_update_mask_b32(rem);");
    cb.line(std::string(outTy == "bfloat16_t" ? "phylon_store_bf16" : "phylon_store_f16") + "(ub_out + i, asc_loadalign(ub_acc + i), mask);");
    cb.close(); cb.close(); cb.line();
  }

  cb.open(buildRawEntrySig(fnName, allParams));
  cb.line("asc_init(); constexpr int64_t CHUNK_I=" + I(CHUNK_I) + "LL, B_R=" + I(B_R) + "LL;");
  cb.line("__ubuf__ " + inTy + " *ub_in0=(__ubuf__ " + inTy + "*)0, *ub_in1=(__ubuf__ " + inTy + "*)" + I(inSlotB) + ";");
  cb.line("__ubuf__ float* ub_acc=(__ubuf__ float*)" + I(offAcc) + ";");
  if (isArg) cb.line("__ubuf__ int32_t* ub_idx=(__ubuf__ int32_t*)" + I(offIdx) + ";");
  cb.line("__ubuf__ " + outTy + "* ub_out=(__ubuf__ " + outTy + "*)" + I(offOut) + ";");
  cb.line("int64_t OUTER_v=static_cast<int64_t>(" + outerVar + "), R_v=static_cast<int64_t>(" + rDimVar + "), INNER_v=static_cast<int64_t>(" + innerVar + ");");
  cb.line("int32_t bid=static_cast<int32_t>(block_idx), grid=static_cast<int32_t>(block_num);");
  cb.line("int64_t eff_ci = CHUNK_I; int64_t min_ci = (R_v <= 64LL) ? 64LL : 256LL; while (eff_ci > min_ci && OUTER_v * ((INNER_v + eff_ci - 1LL) / eff_ci) < static_cast<int64_t>(grid)) eff_ci >>= 1;");
  cb.line("int64_t eff_br = (CHUNK_I * B_R) / eff_ci; if (eff_br > 64LL) eff_br = 64LL; if (eff_br < B_R) eff_br = B_R;");
  cb.line("int64_t n_i=(INNER_v+eff_ci-1LL)/eff_ci, total_tiles=OUTER_v*n_i;");
  cb.line("asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(0)); asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(1)); asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(2));");
  cb.open("for (int64_t tile=bid; tile<total_tiles; tile+=grid)");
  cb.line("int64_t out_i=tile/n_i, i0=(tile%n_i)*eff_ci; int32_t cur_i=static_cast<int32_t>((INNER_v-i0<eff_ci)?(INNER_v-i0):eff_ci); int64_t step_r=0;");
  cb.open("for (int64_t r0=0; r0<R_v; r0+=eff_br, ++step_r)");
  cb.line("int32_t slot=static_cast<int32_t>(step_r&1), cur_r=static_cast<int32_t>((R_v-r0<eff_br)?(R_v-r0):eff_br);");
  cb.line("__ubuf__ " + inTy + "* ub_in=slot?ub_in1:ub_in0;");
  cb.line("asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(slot));");
  cb.line("asc_copy_gm2ub_align((__ubuf__ uint8_t*)ub_in,(__gm__ uint8_t*)(" + inName + "+(out_i*R_v+r0)*INNER_v+i0),static_cast<uint32_t>(cur_r),static_cast<uint32_t>(cur_i*" + I(inEB) + "),0,0,false,asc_load_l2_cache_mode::NOTALLOC_KEEP,static_cast<uint64_t>(INNER_v)*" + I(inEB) + ",static_cast<uint32_t>(eff_ci*" + I(inEB) + "));");
  cb.line("asc_sync_notify(PIPE_MTE2,PIPE_V,static_cast<event_t>(slot)); asc_sync_wait(PIPE_MTE2,PIPE_V,static_cast<event_t>(slot));");
  cb.line("if (r0 == 0) asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(2));");
  cb.line("asc_vf_call<" + midVf + ">(ub_in,ub_acc," + std::string(isArg ? "ub_idx," : "") + "cur_r,cur_i,static_cast<int32_t>(eff_ci),static_cast<int32_t>(r0),(r0==0)?1:0);");
  cb.line("asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(slot));");
  cb.close();
  if (isArg) cb.line("asc_vf_call<" + finVf + ">(ub_out,ub_idx,cur_i);");
  else if (outTy != "float") cb.line("asc_vf_call<" + finVf + ">(ub_out,ub_acc,cur_i);");
  cb.line("asc_sync_notify(PIPE_V,PIPE_MTE3,static_cast<event_t>(2)); asc_sync_wait(PIPE_V,PIPE_MTE3,static_cast<event_t>(2));");
  cb.line("asc_copy_ub2gm_align((__gm__ uint8_t*)(" + outName + "+out_i*INNER_v+i0),(__ubuf__ uint8_t*)ub_out,1,static_cast<uint32_t>(cur_i*" + I(outEB) + ")," + l2StoreModeToEnum(l2S) + ",0,0);");
  cb.line("asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(2));");
  cb.close();
  cb.line("asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(0)); asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(1)); asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(2));");
  cb.close();

  JsonObj feat; feat.str("vector_mode", "simd").str("reduce_kind", rKind).i64("used_ub_bytes", ubUsed).i64("chunk_i", CHUNK_I);
  return finishVec(cb, fnName, "simd", "stream_reduce_mid", 2, CHUNK_I, 0, 1, ubUsed, kUbSimdCeilingBytes, 0, 0, 64, l2S,
                   "reduction", "asc950_simd_stream_reduce_mid", "emit_simd_stream_reduce_mid_db",
                   "emitted zero-copy double-buffered 248 KiB SimdVF 3D middle-axis reduction (" + rKind + ", int64_t offsets)", feat.finish());
}

// General Streaming Wide-Row SimdVF Emitter (`sum`, `sum_sq`, `l1`, `max`, `min`, `mean_invstd`, `softmax`, `log_softmax`, `cross_entropy_idx`, `argmax`, `argmin`).
EmitterResult emitStreamWideRowKernel(func::FuncOp fn, DictionaryAttr sched, DictionaryAttr vplan) {
  std::string fnName = sanitizeIdent(fn.getSymName());
  int64_t l2S = (sched && sched.getAs<IntegerAttr>("l2_store_mode")) ? sched.getAs<IntegerAttr>("l2_store_mode").getInt() : 4;
  std::string wk = (vplan && vplan.getAs<StringAttr>("wide_row_kind")) ? vplan.getAs<StringAttr>("wide_row_kind").getValue().str() : "sum";
  llvm::SmallVector<std::pair<BlockArgument, std::string>> allParams;
  llvm::DenseMap<Value, std::string> argName, bufType;
  int sIdx = 0;
  collectRawParams(fn, allParams, argName, bufType, sIdx);
  std::string inTy = "float", outTy = "float";
  int64_t inEB = 4, outEB = 4;
  llvm::SmallVector<std::string> mems, scals;
  for (const auto &p : allParams) {
    if (isa<MemRefType>(p.first.getType())) {
      if (mems.empty()) { inTy = bufType[p.first]; inEB = mlirElemBytes(p.first.getType()); }
      outTy = bufType[p.first]; outEB = mlirElemBytes(p.first.getType());
      mems.push_back(p.second);
    } else scals.push_back(p.second);
  }
  std::string nRowsVar = scals.size() >= 1 ? scals[0] : "1";
  std::string colsVar = scals.size() >= 2 ? scals[1] : "1";
  std::string epsVar = scals.size() >= 3 ? scals[2] : "1e-5f";
  std::string lSeqVar = scals.size() >= 3 ? scals[2] : colsVar;
  std::string scaleVar = scals.size() >= 4 ? scals[3] : "1.0f";
  bool isCausalSoft = (wk == "causal_scale_softmax");
  bool isSoft = (wk == "softmax" || wk == "log_softmax" || isCausalSoft);
  bool isCE = (wk == "cross_entropy_idx");
  bool isCeFwdBwd = (wk == "cross_entropy_fwd_bwd");
  bool isMeanVar = (wk == "mean_invstd");
  bool isArg = (wk == "argmax" || wk == "argmin");
  bool isGemv = (wk == "gemv");
  bool isSmoothL1 = (wk == "smooth_l1_sum");
  bool isKlDiv = (wk == "kl_div_sum" || wk == "kl_div_log_in_sum");
  bool isKlLogIn = (wk == "kl_div_log_in_sum");
  bool isHinge1D = (wk == "hinge_loss_1d_sum");
  bool isHinge2D = (wk == "hinge_loss_2d_sum");
  bool isHinge = (isHinge1D || isHinge2D);
  bool isTwoIn = (isGemv || isSmoothL1 || isKlDiv || isHinge);

  int64_t CHUNK = isTwoIn ? 12288 : ((isSoft || isCeFwdBwd) ? 8192 : 16384);
  int64_t inSlotB = alignUpBytes(CHUNK * inEB, 512);
  int64_t offIn1 = inSlotB;
  int64_t offX0 = 2 * inSlotB;
  int64_t offX1 = 3 * inSlotB;
  int64_t offOut0 = 2 * inSlotB;
  int64_t outSlotB = (isSoft || isCeFwdBwd) ? alignUpBytes(CHUNK * outEB, 512) : 0;
  int64_t offAcc = isTwoIn ? (4 * inSlotB) : (offOut0 + ((isSoft || isCeFwdBwd) ? 2 * outSlotB : 0));
  int64_t ubUsed = offAcc + 8192;

  AscCodeBuilder cb;
  cb.line("// Generated by Tenon MLIR 18.1.8 Ascend 950DT (dav-3510) AscVectorEmitter [stream_wide_row SimdVF]");
  cb.line("#include \"c_api/asc_simd.h\"");
  if (inTy == "bfloat16_t" || outTy == "bfloat16_t") { cb.line("#include \"simt_api/asc_bf16.h\""); emitBf16SimdHelpers(cb); }
  if (inTy == "half" || outTy == "half") { cb.line("#include \"simt_api/asc_fp16.h\""); emitF16SimdHelpers(cb); }
  cb.line();

  auto ldInM = [&](const std::string &ptr, const std::string &m) {
    return (inTy == "bfloat16_t") ? ("phylon_load_bf16(" + ptr + ", " + m + ")") : (inTy == "half") ? ("phylon_load_f16(" + ptr + ", " + m + ")") : ("asc_loadalign(" + ptr + ")");
  };
  auto stOutM = [&](const std::string &ptr, const std::string &v, const std::string &m) {
    return (outTy == "bfloat16_t") ? ("phylon_store_bf16(" + ptr + ", " + v + ", " + m + ");") : (outTy == "half") ? ("phylon_store_f16(" + ptr + ", " + v + ", " + m + ");") : ("asc_storealign(" + ptr + ", " + v + ", " + m + ");");
  };

  if (isCausalSoft) {
    std::string statVf = fnName + "_cstats_vf", applyVf = fnName + "_capply_vf", batchVf = fnName + "_cbatch_vf";
    cb.open("__simd_vf__ inline void " + batchVf + "(__ubuf__ " + outTy + "* ub_out, __ubuf__ " + inTy + "* ub_in, __ubuf__ float* ub_stat, int32_t cur_rows, int32_t cols, int32_t q0, int32_t l_seq, float scale)");
    cb.line("vector_float vr0, vr1, vr2, vr3, vr4, vr5; uint32_t c1=1u, c64=64u; vector_bool m1=asc_update_mask_b32(c1), m64=asc_update_mask_b32(c64);");
    cb.line("vector_float vz = asc_duplicate_scalar(0.0f, m64), vneg = asc_duplicate_scalar(-3.4e38f, m64);");
    cb.open("for (int32_t r=0; r<cur_rows; ++r)");
    cb.line("int32_t qi = q0 + r; while (qi >= l_seq) qi -= l_seq; int32_t vlen = qi + 1; if (vlen > cols) vlen = cols;");
    cb.line("__ubuf__ " + inTy + "* ri = ub_in + r * cols; __ubuf__ " + outTy + "* ro = ub_out + r * cols;");
    cb.line("vr1 = vneg; vr2 = vneg; int32_t mv = vlen & ~127;");
    cb.open("for (int32_t i=0; i<mv; i+=128)");
    cb.line("vr0 = asc_mul_scalar(" + ldInM("ri + i", "m64") + ", scale, m64); asc_max(vr1, vr1, vr0, m64);");
    cb.line("vr5 = asc_mul_scalar(" + ldInM("ri + i + 64", "m64") + ", scale, m64); asc_max(vr2, vr2, vr5, m64);");
    cb.close();
    cb.line("asc_max(vr1, vr1, vr2, m64);");
    cb.open("for (int32_t i=mv; i<vlen; i+=64)");
    cb.line("uint32_t rem=static_cast<uint32_t>((vlen-i)<64?(vlen-i):64); vector_bool mask=asc_update_mask_b32(rem);");
    cb.line("vr0 = asc_mul_scalar(" + ldInM("ri + i", "mask") + ", scale, m64); if (rem<64u) vr0 = asc_select(vr0, vneg, mask); asc_max(vr1, vr1, vr0, m64);");
    cb.close();
    cb.line("asc_storealign(ub_stat, asc_reduce_max(vr1, m64), m1); asc_mem_bar(VST_VLD);");
    cb.line("vr2 = asc_loadalign_brc_elem(ub_stat); vr1 = vz; vr4 = vz;");
    cb.open("for (int32_t i=0; i<mv; i+=128)");
    cb.line("vr0 = asc_sub(asc_mul_scalar(" + ldInM("ri + i", "m64") + ", scale, m64), vr2, m64);");
    cb.line("vr3 = asc_sub(asc_mul_scalar(" + ldInM("ri + i + 64", "m64") + ", scale, m64), vr2, m64);");
    cb.line("asc_exp(vr0, vr0, m64); asc_exp(vr3, vr3, m64); asc_add(vr1, vr1, vr0, m64); asc_add(vr4, vr4, vr3, m64);");
    cb.close();
    cb.line("asc_add(vr1, vr1, vr4, m64);");
    cb.open("for (int32_t i=mv; i<vlen; i+=64)");
    cb.line("uint32_t rem=static_cast<uint32_t>((vlen-i)<64?(vlen-i):64); vector_bool mask=asc_update_mask_b32(rem);");
    cb.line("vr0 = asc_sub(asc_mul_scalar(" + ldInM("ri + i", "mask") + ", scale, m64), vr2, m64); asc_exp(vr0, vr0, m64); if (rem<64u) vr0 = asc_select(vr0, vz, mask); asc_add(vr1, vr1, vr0, m64);");
    cb.close();
    cb.line("vr3 = asc_max_scalar(asc_reduce_sum(vr1, m64), 1.0e-20f, m1);");
    cb.line("asc_storealign(ub_stat + 8, asc_div(asc_duplicate_scalar(1.0f, m1), vr3, m1), m1); asc_mem_bar(VST_VLD);");
    cb.line("vr3 = asc_loadalign_brc_elem(ub_stat + 8);");
    cb.open("for (int32_t i=0; i<mv; i+=128)");
    cb.line("vr0 = asc_sub(asc_mul_scalar(" + ldInM("ri + i", "m64") + ", scale, m64), vr2, m64);");
    cb.line("vr4 = asc_sub(asc_mul_scalar(" + ldInM("ri + i + 64", "m64") + ", scale, m64), vr2, m64);");
    cb.line("asc_exp(vr0, vr0, m64); asc_exp(vr4, vr4, m64); vr0 = asc_mul(vr0, vr3, m64); vr4 = asc_mul(vr4, vr3, m64);");
    cb.line(stOutM("ro + i", "vr0", "m64") + " " + stOutM("ro + i + 64", "vr4", "m64"));
    cb.close();
    cb.open("for (int32_t i=mv; i<cols; i+=64)");
    cb.line("uint32_t rem=static_cast<uint32_t>((cols-i)<64?(cols-i):64); vector_bool mask=asc_update_mask_b32(rem);");
    cb.open("if (i < vlen)");
    cb.line("uint32_t vr=static_cast<uint32_t>((vlen-i)<64?(vlen-i):64); vector_bool mv_m=asc_update_mask_b32(vr);");
    cb.line("vr0 = asc_sub(asc_mul_scalar(" + ldInM("ri + i", "mask") + ", scale, m64), vr2, m64); asc_exp(vr0, vr0, m64); vr0 = asc_mul(vr0, vr3, m64);");
    cb.line("if (vr < 64u) vr0 = asc_select(vr0, vz, mv_m);");
    cb.line(stOutM("ro + i", "vr0", "mask"));
    cb.close(); cb.open("else");
    cb.line(stOutM("ro + i", "vz", "mask"));
    cb.close(); cb.close(); cb.close(); cb.close(); cb.line();

    cb.open("__simd_vf__ inline void " + statVf + "(__ubuf__ " + inTy + "* ub_in, __ubuf__ float* ub_stat, int32_t vcur, float scale, int32_t is_first)");
    cb.line("vector_float vr0, vr1, vr2, vr3, vr4; uint32_t c1=1u, c64=64u; vector_bool m1=asc_update_mask_b32(c1), m64=asc_update_mask_b32(c64);");
    cb.line("vector_float vneg = asc_duplicate_scalar(-3.4e38f, m64), vz = asc_duplicate_scalar(0.0f, m64); vr1 = vneg;");
    cb.open("for (int32_t i=0; i<vcur; i+=64)");
    cb.line("uint32_t rem=static_cast<uint32_t>((vcur-i)<64?(vcur-i):64); vector_bool mask=asc_update_mask_b32(rem);");
    cb.line("vr0 = asc_mul_scalar(" + ldInM("ub_in + i", "mask") + ", scale, m64); if (rem<64u) vr0 = asc_select(vr0, vneg, mask); asc_max(vr1, vr1, vr0, m64);");
    cb.close();
    cb.line("asc_storealign(ub_stat + 16, asc_reduce_max(vr1, m64), m1); asc_mem_bar(VST_VLD);");
    cb.line("vr2 = asc_loadalign_brc_elem(ub_stat + 16); vr1 = vz;");
    cb.open("for (int32_t i=0; i<vcur; i+=64)");
    cb.line("uint32_t rem=static_cast<uint32_t>((vcur-i)<64?(vcur-i):64); vector_bool mask=asc_update_mask_b32(rem);");
    cb.line("vr0 = asc_sub(asc_mul_scalar(" + ldInM("ub_in + i", "mask") + ", scale, m64), vr2, m64); asc_exp(vr0, vr0, m64); if (rem<64u) vr0 = asc_select(vr0, vz, mask); asc_add(vr1, vr1, vr0, m64);");
    cb.close();
    cb.line("asc_storealign(ub_stat + 24, asc_reduce_sum(vr1, m64), m1); asc_mem_bar(VST_VLD);");
    cb.line("vr0 = asc_loadalign(ub_stat + 16); vr1 = asc_loadalign(ub_stat + 24);");
    cb.open("if (!is_first)");
    cb.line("vr2 = asc_loadalign(ub_stat); vr3 = asc_loadalign(ub_stat + 8);");
    cb.line("vector_float vmn = asc_max(vr2, vr0, m1), vw0 = asc_sub(vr2, vmn, m1), vw1 = asc_sub(vr0, vmn, m1);");
    cb.line("asc_exp(vw0, vw0, m1); asc_exp(vw1, vw1, m1); vr1 = asc_add(asc_mul(vr3, vw0, m1), asc_mul(vr1, vw1, m1), m1); vr0 = vmn;");
    cb.close();
    cb.line("asc_storealign(ub_stat, vr0, m1); asc_storealign(ub_stat + 8, vr1, m1);");
    cb.close(); cb.line();

    cb.open("__simd_vf__ inline void " + applyVf + "(__ubuf__ " + outTy + "* ub_out, __ubuf__ " + inTy + "* ub_in, __ubuf__ float* ub_stat, int32_t cur, int32_t vcur, float scale)");
    cb.line("uint32_t c1=1u, c64=64u; vector_bool m1=asc_update_mask_b32(c1), m64=asc_update_mask_b32(c64); vector_float vz = asc_duplicate_scalar(0.0f, m64);");
    cb.line("asc_mem_bar(VST_VLD); vector_float vm = asc_loadalign(ub_stat), vl = asc_max_scalar(asc_loadalign(ub_stat + 8), 1.0e-20f, m1);");
    cb.line("asc_storealign(ub_stat + 16, vm, m1); asc_storealign(ub_stat + 24, asc_div(asc_duplicate_scalar(1.0f, m1), vl, m1), m1); asc_mem_bar(VST_VLD);");
    cb.line("vector_float vp0 = asc_loadalign_brc_elem(ub_stat + 16), vp1 = asc_loadalign_brc_elem(ub_stat + 24);");
    cb.open("for (int32_t i=0; i<cur; i+=64)");
    cb.line("uint32_t rem=static_cast<uint32_t>((cur-i)<64?(cur-i):64); vector_bool mask=asc_update_mask_b32(rem);");
    cb.open("if (i < vcur)");
    cb.line("uint32_t vr=static_cast<uint32_t>((vcur-i)<64?(vcur-i):64); vector_bool mv_m=asc_update_mask_b32(vr);");
    cb.line("vector_float vx = asc_sub(asc_mul_scalar(" + ldInM("ub_in + i", "mask") + ", scale, m64), vp0, m64); asc_exp(vx, vx, m64); vx = asc_mul(vx, vp1, m64);");
    cb.line("if (vr < 64u) vx = asc_select(vx, vz, mv_m);");
    cb.line(stOutM("ub_out + i", "vx", "mask"));
    cb.close(); cb.open("else");
    cb.line(stOutM("ub_out + i", "vz", "mask"));
    cb.close(); cb.close(); cb.close(); cb.line();
  } else if (isSoft || isCE || isCeFwdBwd) {
    std::string statVf = fnName + "_stats_vf", applyVf = fnName + "_apply_vf", ceFinVf = fnName + "_cefin_vf";
    cb.open("__simd_vf__ inline void " + statVf + "(__ubuf__ " + inTy + "* ub_in, __ubuf__ float* ub_stat, int32_t cur, int32_t is_first)");
    cb.line("vector_float vr0, vr1, vr2, vr3, vr4, vr5; uint32_t c1=1u, c64=64u; vector_bool m1=asc_update_mask_b32(c1), m64=asc_update_mask_b32(c64);");
    cb.line("vr1 = asc_duplicate_scalar(-3.4e38f, m64); vr2 = vr1; vr3 = vr1; vr4 = vr1; int32_t main_n = cur & ~255;");
    cb.open("for (int32_t i=0; i<main_n; i+=256)");
    cb.line("vr0 = " + ldInM("ub_in + i", "m64") + "; asc_max(vr1, vr1, vr0, m64);");
    cb.line("vr5 = " + ldInM("ub_in + i + 64", "m64") + "; asc_max(vr2, vr2, vr5, m64);");
    cb.line("vr0 = " + ldInM("ub_in + i + 128", "m64") + "; asc_max(vr3, vr3, vr0, m64);");
    cb.line("vr5 = " + ldInM("ub_in + i + 192", "m64") + "; asc_max(vr4, vr4, vr5, m64);");
    cb.close();
    cb.line("asc_max(vr1, vr1, vr2, m64); asc_max(vr3, vr3, vr4, m64); asc_max(vr1, vr1, vr3, m64);");
    cb.open("for (int32_t i=main_n; i<cur; i+=64)");
    cb.line("uint32_t rem=static_cast<uint32_t>((cur-i)<64?(cur-i):64); vector_bool mask=asc_update_mask_b32(rem);");
    cb.line("vr0 = " + ldInM("ub_in + i", "mask") + "; if (rem<64u) vr0 = asc_select(vr0, asc_duplicate_scalar(-3.4e38f, m64), mask); asc_max(vr1, vr1, vr0, m64);");
    cb.close();
    cb.line("asc_storealign(ub_stat + 16, asc_reduce_max(vr1, m64), m1); asc_mem_bar(VST_VLD);");
    cb.line("vr1 = asc_duplicate_scalar(0.0f, m64); vr4 = vr1; vr2 = asc_loadalign_brc_elem(ub_stat + 16); int32_t main_s = cur & ~127;");
    cb.open("for (int32_t i=0; i<main_s; i+=128)");
    cb.line("vr0 = asc_sub(" + ldInM("ub_in + i", "m64") + ", vr2, m64); vr3 = asc_sub(" + ldInM("ub_in + i + 64", "m64") + ", vr2, m64);");
    cb.line("asc_exp(vr0, vr0, m64); asc_exp(vr3, vr3, m64);");
    cb.line("asc_add(vr1, vr1, vr0, m64); asc_add(vr4, vr4, vr3, m64);");
    cb.close();
    cb.line("asc_add(vr1, vr1, vr4, m64);");
    cb.open("for (int32_t i=main_s; i<cur; i+=64)");
    cb.line("uint32_t rem=static_cast<uint32_t>((cur-i)<64?(cur-i):64); vector_bool mask=asc_update_mask_b32(rem);");
    cb.line("vr0 = asc_sub(" + ldInM("ub_in + i", "mask") + ", vr2, m64); asc_exp(vr0, vr0, m64); if (rem<64u) vr0 = asc_select(vr0, asc_duplicate_scalar(0.0f, m64), mask); asc_add(vr1, vr1, vr0, m64);");
    cb.close();
    cb.line("asc_storealign(ub_stat + 24, asc_reduce_sum(vr1, m64), m1); asc_mem_bar(VST_VLD);");
    cb.line("vr0 = asc_loadalign(ub_stat + 16); vr1 = asc_loadalign(ub_stat + 24);");
    cb.open("if (!is_first)");
    cb.line("vr2 = asc_loadalign(ub_stat); vr3 = asc_loadalign(ub_stat + 8);");
    cb.line("vector_float vmn = asc_max(vr2, vr0, m1), vw0 = asc_sub(vr2, vmn, m1), vw1 = asc_sub(vr0, vmn, m1);");
    cb.line("asc_exp(vw0, vw0, m1); asc_exp(vw1, vw1, m1);");
    cb.line("vr1 = asc_add(asc_mul(vr3, vw0, m1), asc_mul(vr1, vw1, m1), m1);");
    cb.line("vr0 = vmn;");
    cb.close();
    cb.line("asc_storealign(ub_stat, vr0, m1); asc_storealign(ub_stat + 8, vr1, m1);");
    cb.close(); cb.line();

    if (isSoft) {
      bool isLog = (wk == "log_softmax");
      cb.open("__simd_vf__ inline void " + applyVf + "(__ubuf__ " + outTy + "* ub_out, __ubuf__ " + inTy + "* ub_in, __ubuf__ float* ub_stat, int32_t cur)");
      cb.line("uint32_t c1=1u, c64=64u; vector_bool m1=asc_update_mask_b32(c1), m64=asc_update_mask_b32(c64); (void)m64;");
      cb.line("asc_mem_bar(VST_VLD); vector_float vm = asc_loadalign(ub_stat), vl = asc_max_scalar(asc_loadalign(ub_stat + 8), 1.0e-20f, m1);");
      if (isLog) {
        cb.line("asc_ln(vl, vl, m1); asc_storealign(ub_stat + 16, asc_add(vm, vl, m1), m1);");
      } else {
        cb.line("asc_storealign(ub_stat + 16, vm, m1); asc_storealign(ub_stat + 24, asc_div(asc_duplicate_scalar(1.0f, m1), vl, m1), m1);");
      }
      cb.line("asc_mem_bar(VST_VLD);");
      cb.line("vector_float vp0 = asc_loadalign_brc_elem(ub_stat + 16);");
      if (!isLog) cb.line("vector_float vp1 = asc_loadalign_brc_elem(ub_stat + 24);");
      cb.line("int32_t main_n = cur & ~127;");
      cb.open("for (int32_t i=0; i<main_n; i+=128)");
      cb.line("vector_float vx0 = " + ldInM("ub_in + i", "m64") + ", vx1 = " + ldInM("ub_in + i + 64", "m64") + ";");
      if (isLog) cb.line("vx0 = asc_sub(vx0, vp0, m64); vx1 = asc_sub(vx1, vp0, m64);");
      else cb.line("vx0 = asc_sub(vx0, vp0, m64); vx1 = asc_sub(vx1, vp0, m64); asc_exp(vx0, vx0, m64); asc_exp(vx1, vx1, m64); vx0 = asc_mul(vx0, vp1, m64); vx1 = asc_mul(vx1, vp1, m64);");
      cb.line(stOutM("ub_out + i", "vx0", "m64") + " " + stOutM("ub_out + i + 64", "vx1", "m64"));
      cb.close();
      cb.open("for (int32_t i=main_n; i<cur; i+=64)");
      cb.line("uint32_t rem=static_cast<uint32_t>((cur-i)<64?(cur-i):64); vector_bool mask=asc_update_mask_b32(rem);");
      cb.line("vector_float vx = " + ldInM("ub_in + i", "mask") + ";");
      if (isLog) cb.line("vx = asc_sub(vx, vp0, mask);");
      else cb.line("vx = asc_sub(vx, vp0, mask); asc_exp(vx, vx, mask); vx = asc_mul(vx, vp1, mask);");
      cb.line(stOutM("ub_out + i", "vx", "mask"));
      cb.close(); cb.close(); cb.line();
    } else if (isCeFwdBwd) {
      cb.open("__simd_vf__ inline void " + ceFinVf + "(__ubuf__ float* ub_out_sc, __ubuf__ float* ub_stat, float zt, float inv_rows)");
      cb.line("uint32_t c1=1u; vector_bool m1=asc_update_mask_b32(c1); asc_mem_bar(VST_VLD);");
      cb.line("vector_float vm = asc_loadalign(ub_stat), vl = asc_max_scalar(asc_loadalign(ub_stat + 8), 1.0e-20f, m1);");
      cb.line("asc_ln(vl, vl, m1); vector_float vlse = asc_add(vm, vl, m1);");
      cb.line("asc_storealign(ub_stat + 16, vlse, m1);");
      cb.line("asc_storealign(ub_out_sc, asc_mul_scalar(asc_add_scalar(vlse, -zt, m1), inv_rows, m1), m1);");
      cb.close(); cb.line();

      cb.open("__simd_vf__ inline void " + applyVf + "(__ubuf__ " + outTy + "* ub_out, __ubuf__ " + inTy + "* ub_in, __ubuf__ float* ub_stat, __ubuf__ int32_t* ub_iota, float inv_rows, int32_t local_tgt, int32_t cur)");
      cb.line("uint32_t c64=64u; vector_bool m64=asc_update_mask_b32(c64); (void)m64;");
      cb.line("asc_mem_bar(VST_VLD); vector_float vlse = asc_loadalign_brc_elem(ub_stat + 16);");
      cb.open("if (local_tgt < 0)");
      cb.line("int32_t main_n = cur & ~127;");
      cb.open("for (int32_t i=0; i<main_n; i+=128)");
      cb.line("vector_float vx0 = asc_sub(" + ldInM("ub_in + i", "m64") + ", vlse, m64), vx1 = asc_sub(" + ldInM("ub_in + i + 64", "m64") + ", vlse, m64);");
      cb.line("asc_exp(vx0, vx0, m64); asc_exp(vx1, vx1, m64);");
      cb.line("vx0 = asc_mul_scalar(vx0, inv_rows, m64); vx1 = asc_mul_scalar(vx1, inv_rows, m64);");
      cb.line(stOutM("ub_out + i", "vx0", "m64") + " " + stOutM("ub_out + i + 64", "vx1", "m64"));
      cb.close();
      cb.open("for (int32_t i=main_n; i<cur; i+=64)");
      cb.line("uint32_t rem=static_cast<uint32_t>((cur-i)<64?(cur-i):64); vector_bool mask=asc_update_mask_b32(rem);");
      cb.line("vector_float vx = asc_sub(" + ldInM("ub_in + i", "mask") + ", vlse, mask); asc_exp(vx, vx, mask); vx = asc_mul_scalar(vx, inv_rows, mask);");
      cb.line(stOutM("ub_out + i", "vx", "mask"));
      cb.close();
      cb.close(); cb.open("else");
      cb.line("vector_int32_t viota = asc_loadalign(ub_iota);");
      cb.open("for (int32_t i=0; i<cur; i+=64)");
      cb.line("uint32_t rem=static_cast<uint32_t>((cur-i)<64?(cur-i):64); vector_bool mask=asc_update_mask_b32(rem);");
      cb.line("vector_float vx = asc_sub(" + ldInM("ub_in + i", "mask") + ", vlse, mask); asc_exp(vx, vx, mask); vx = asc_mul_scalar(vx, inv_rows, mask);");
      cb.open("if (local_tgt >= i && local_tgt < i + 64)");
      cb.line("vector_bool mtgt = asc_eq(viota, asc_duplicate_scalar(local_tgt - i, m64), mask);");
      cb.line("vx = asc_select(asc_add_scalar(vx, -inv_rows, mask), vx, mtgt);");
      cb.close();
      cb.line(stOutM("ub_out + i", "vx", "mask"));
      cb.close();
      cb.close(); cb.close(); cb.line();
    } else {
      cb.open("__simd_vf__ inline void " + ceFinVf + "(__ubuf__ float* ub_out_sc, __ubuf__ float* ub_stat, float zt)");
      cb.line("uint32_t c1=1u; vector_bool m1=asc_update_mask_b32(c1); asc_mem_bar(VST_VLD);");
      cb.line("vector_float vm = asc_loadalign(ub_stat), vl = asc_max_scalar(asc_loadalign(ub_stat + 8), 1.0e-20f, m1);");
      cb.line("asc_ln(vl, vl, m1); vector_float vlse = asc_add(vm, vl, m1);");
      cb.line("asc_storealign(ub_out_sc, asc_add_scalar(vlse, -zt, m1), m1);");
      cb.close(); cb.line();
    }
  } else if (isMeanVar) {
    std::string mvVf = fnName + "_mv_vf";
    cb.open("__simd_vf__ inline void " + mvVf + "(__ubuf__ " + inTy + "* ub_in, __ubuf__ float* ub_s1, __ubuf__ float* ub_s2, __ubuf__ float* ub_stat, float x0, float inv_cols, float eps, int32_t cur, int32_t is_first, int32_t is_last)");
    cb.line("uint32_t c1=1u, c64=64u; vector_bool m1=asc_update_mask_b32(c1), m64=asc_update_mask_b32(c64);");
    cb.line("vector_float vs1_0 = is_first ? asc_duplicate_scalar(0.0f, m64) : asc_loadalign(ub_s1);");
    cb.line("vector_float vs1_1 = asc_duplicate_scalar(0.0f, m64);");
    cb.line("vector_float vs2_0 = is_first ? asc_duplicate_scalar(0.0f, m64) : asc_loadalign(ub_s2);");
    cb.line("vector_float vs2_1 = asc_duplicate_scalar(0.0f, m64);");
    cb.line("vector_float vx0 = asc_duplicate_scalar(x0, m64), vd;");
    cb.line("int32_t main_n = cur & ~127;");
    cb.open("for (int32_t i=0; i<main_n; i+=128)");
    cb.line("vd = asc_sub(" + ldInM("ub_in + i", "m64") + ", vx0, m64); asc_add(vs1_0, vs1_0, vd, m64); vs2_0 = asc_fma(vd, vd, vs2_0, m64);");
    cb.line("vd = asc_sub(" + ldInM("ub_in + i + 64", "m64") + ", vx0, m64); asc_add(vs1_1, vs1_1, vd, m64); vs2_1 = asc_fma(vd, vd, vs2_1, m64);");
    cb.close();
    cb.line("vector_float vs1 = asc_add(vs1_0, vs1_1, m64), vs2 = asc_add(vs2_0, vs2_1, m64);");
    cb.open("for (int32_t i=main_n; i<cur; i+=64)");
    cb.line("uint32_t rem=static_cast<uint32_t>((cur-i)<64?(cur-i):64); vector_bool mask=asc_update_mask_b32(rem);");
    cb.line("vd = asc_sub(" + ldInM("ub_in + i", "mask") + ", vx0, m64); if (rem<64u) vd = asc_select(vd, asc_duplicate_scalar(0.0f, m64), mask);");
    cb.line("asc_add(vs1, vs1, vd, m64); vs2 = asc_fma(vd, vd, vs2, m64);");
    cb.close();
    cb.open("if (is_last)");
    cb.line("vector_float vdmu = asc_mul_scalar(asc_reduce_sum(vs1, m64), inv_cols, m1);");
    cb.line("vector_float vmu = asc_add_scalar(vdmu, x0, m1);");
    cb.line("vector_float ve2 = asc_mul_scalar(asc_reduce_sum(vs2, m64), inv_cols, m1);");
    cb.line("vector_float vvar = asc_max_scalar(asc_sub(ve2, asc_mul(vdmu, vdmu, m1), m1), 0.0f, m1);");
    cb.line("vector_float vstd = asc_add_scalar(vvar, eps, m1); asc_sqrt(vstd, vstd, m1);");
    cb.line("vector_float vinvs = asc_div(asc_duplicate_scalar(1.0f, m1), vstd, m1);");
    cb.line("asc_storealign(ub_stat, vmu, m1); asc_storealign(ub_stat + 8, vinvs, m1);");
    cb.close();
    cb.line("else { asc_storealign(ub_s1, vs1, m64); asc_storealign(ub_s2, vs2, m64); }");
    cb.close(); cb.line();
  } else if (isArg) {
    std::string argVf = fnName + "_arg_vf";
    std::string argIdent = (wk == "argmax") ? "-3.4e38f" : "3.4e38f";
    cb.open("__simd_vf__ inline void " + argVf + "(__ubuf__ " + inTy + "* ub_in, __ubuf__ float* ub_acc, __ubuf__ int32_t* ub_idx, __ubuf__ int32_t* ub_iota, int32_t cur, int32_t d0, int32_t is_first)");
    cb.line("uint32_t c64=64u; vector_bool m64=asc_update_mask_b32(c64);");
    cb.line("vector_float vb = is_first ? asc_duplicate_scalar(" + argIdent + ", m64) : asc_loadalign(ub_acc);");
    cb.line("vector_int32_t vi = is_first ? asc_duplicate_scalar(2147483647, m64) : asc_loadalign(ub_idx), viota = asc_loadalign(ub_iota);");
    cb.open("for (int32_t i=0; i<cur; i+=64)");
    cb.line("uint32_t rem=static_cast<uint32_t>((cur-i)<64?(cur-i):64); vector_bool mask=asc_update_mask_b32(rem);");
    cb.line("vector_float vx = " + ldInM("ub_in + i", "mask") + ";");
    cb.line("if (rem < 64u) vx = asc_select(vx, asc_duplicate_scalar(" + argIdent + ", m64), mask);");
    cb.line("vector_bool mb = (is_first && i == 0) ? mask : asc_and(" + std::string(wk == "argmax" ? "asc_gt(vx, vb, mask)" : "asc_lt(vx, vb, mask)") + ", mask, mask);");
    cb.line("vb = asc_select(vx, vb, mb); vi = asc_select(asc_add_scalar(viota, d0 + i, mask), vi, mb);");
    cb.close();
    cb.line("asc_storealign(ub_acc, vb, m64); asc_storealign(ub_idx, vi, m64);");
    cb.close(); cb.line();
  } else if (isGemv) {
    std::string gemvVf = fnName + "_gemv_vf";
    cb.open("__simd_vf__ inline void " + gemvVf + "(__ubuf__ " + inTy + "* ub_a, __ubuf__ " + inTy + "* ub_x, __ubuf__ float* ub_acc, __ubuf__ float* ub_out, int32_t cur, int32_t is_first, int32_t is_last)");
    cb.line("uint32_t c1=1u, c64=64u; vector_bool m1=asc_update_mask_b32(c1), m64=asc_update_mask_b32(c64);");
    cb.line("vector_float va0 = is_first ? asc_duplicate_scalar(0.0f, m64) : asc_loadalign(ub_acc), va1 = asc_duplicate_scalar(0.0f, m64), va2 = va1, va3 = va1;");
    cb.line("int32_t main_n = cur & ~255;");
    cb.open("for (int32_t i=0; i<main_n; i+=256)");
    cb.line("va0 = asc_fma(" + ldInM("ub_a + i", "m64") + ", " + ldInM("ub_x + i", "m64") + ", va0, m64);");
    cb.line("va1 = asc_fma(" + ldInM("ub_a + i + 64", "m64") + ", " + ldInM("ub_x + i + 64", "m64") + ", va1, m64);");
    cb.line("va2 = asc_fma(" + ldInM("ub_a + i + 128", "m64") + ", " + ldInM("ub_x + i + 128", "m64") + ", va2, m64);");
    cb.line("va3 = asc_fma(" + ldInM("ub_a + i + 192", "m64") + ", " + ldInM("ub_x + i + 192", "m64") + ", va3, m64);");
    cb.close();
    cb.line("asc_add(va0, va0, va1, m64); asc_add(va2, va2, va3, m64); asc_add(va0, va0, va2, m64);");
    cb.open("for (int32_t i=main_n; i<cur; i+=64)");
    cb.line("uint32_t rem=static_cast<uint32_t>((cur-i)<64?(cur-i):64); vector_bool mask=asc_update_mask_b32(rem);");
    cb.line("vector_float vx = " + ldInM("ub_a + i", "mask") + ", vy = " + ldInM("ub_x + i", "mask") + ";");
    cb.line("if (rem<64u) { vx = asc_select(vx, asc_duplicate_scalar(0.0f, m64), mask); vy = asc_select(vy, asc_duplicate_scalar(0.0f, m64), mask); }");
    cb.line("va0 = asc_fma(vx, vy, va0, m64);");
    cb.close();
    cb.line("if (is_last) asc_storealign(ub_out, asc_reduce_sum(va0, m64), m1); else asc_storealign(ub_acc, va0, m64);");
    cb.close(); cb.line();
  } else if (isSmoothL1) {
    std::string slVf = fnName + "_sl1_vf";
    cb.open("__simd_vf__ inline void " + slVf + "(__ubuf__ " + inTy + "* ub_p, __ubuf__ " + inTy + "* ub_t, __ubuf__ float* ub_acc, __ubuf__ float* ub_out, float beta, int32_t cur, int32_t is_first, int32_t is_last)");
    cb.line("uint32_t c1=1u, c64=64u; vector_bool m1=asc_update_mask_b32(c1), m64=asc_update_mask_b32(c64);");
    cb.line("float half_inv_b = 0.5f / beta, neg_half_b = -0.5f * beta;");
    cb.line("vector_float va0 = is_first ? asc_duplicate_scalar(0.0f, m64) : asc_loadalign(ub_acc), va1 = asc_duplicate_scalar(0.0f, m64);");
    cb.line("int32_t main_n = cur & ~127;");
    cb.open("for (int32_t i=0; i<main_n; i+=128)");
    cb.line("vector_float d0 = asc_sub(" + ldInM("ub_p + i", "m64") + ", " + ldInM("ub_t + i", "m64") + ", m64); asc_abs(d0, d0, m64);");
    cb.line("vector_bool b0 = asc_lt_scalar(d0, beta, m64);");
    cb.line("vector_float e0 = asc_select(asc_mul_scalar(asc_mul(d0, d0, m64), half_inv_b, m64), asc_add_scalar(d0, neg_half_b, m64), b0);");
    cb.line("asc_add(va0, va0, e0, m64);");
    cb.line("vector_float d1 = asc_sub(" + ldInM("ub_p + i + 64", "m64") + ", " + ldInM("ub_t + i + 64", "m64") + ", m64); asc_abs(d1, d1, m64);");
    cb.line("vector_bool b1 = asc_lt_scalar(d1, beta, m64);");
    cb.line("vector_float e1 = asc_select(asc_mul_scalar(asc_mul(d1, d1, m64), half_inv_b, m64), asc_add_scalar(d1, neg_half_b, m64), b1);");
    cb.line("asc_add(va1, va1, e1, m64);");
    cb.close();
    cb.line("asc_add(va0, va0, va1, m64);");
    cb.open("for (int32_t i=main_n; i<cur; i+=64)");
    cb.line("uint32_t rem=static_cast<uint32_t>((cur-i)<64?(cur-i):64); vector_bool mask=asc_update_mask_b32(rem);");
    cb.line("vector_float d0 = asc_sub(" + ldInM("ub_p + i", "mask") + ", " + ldInM("ub_t + i", "mask") + ", m64); asc_abs(d0, d0, m64);");
    cb.line("vector_bool b0 = asc_lt_scalar(d0, beta, m64);");
    cb.line("vector_float e0 = asc_select(asc_mul_scalar(asc_mul(d0, d0, m64), half_inv_b, m64), asc_add_scalar(d0, neg_half_b, m64), b0);");
    cb.line("if (rem<64u) e0 = asc_select(e0, asc_duplicate_scalar(0.0f, m64), mask); asc_add(va0, va0, e0, m64);");
    cb.close();
    cb.line("if (is_last) asc_storealign(ub_out, asc_reduce_sum(va0, m64), m1); else asc_storealign(ub_acc, va0, m64);");
    cb.close(); cb.line();
  } else if (isKlDiv) {
    std::string klVf = fnName + "_kl_vf";
    cb.open("__simd_vf__ inline void " + klVf + "(__ubuf__ " + inTy + "* ub_p, __ubuf__ " + inTy + "* ub_q, __ubuf__ float* ub_acc, __ubuf__ float* ub_out, int32_t cur, int32_t is_first, int32_t is_last)");
    cb.line("uint32_t c1=1u, c64=64u; vector_bool m1=asc_update_mask_b32(c1), m64=asc_update_mask_b32(c64);");
    cb.line("vector_float vz = asc_duplicate_scalar(0.0f, m64);");
    cb.line("vector_float va0 = is_first ? vz : asc_loadalign(ub_acc), va1 = vz;");
    cb.line("int32_t main_n = cur & ~127;");
    cb.open("for (int32_t i=0; i<main_n; i+=128)");
    cb.line("vector_float lp0 = " + ldInM("ub_p + i", "m64") + ", q0 = " + ldInM("ub_q + i", "m64") + ";");
    if (isKlLogIn) cb.line("lp0 = asc_max_scalar(lp0, 1.0e-30f, m64); asc_ln(lp0, lp0, m64);");
    cb.line("vector_float lq0 = asc_max_scalar(q0, 1.0e-30f, m64); asc_ln(lq0, lq0, m64);");
    cb.line("vector_float e0 = asc_select(asc_mul(q0, asc_sub(lq0, lp0, m64), m64), vz, asc_gt_scalar(q0, 0.0f, m64)); asc_add(va0, va0, e0, m64);");
    cb.line("vector_float lp1 = " + ldInM("ub_p + i + 64", "m64") + ", q1 = " + ldInM("ub_q + i + 64", "m64") + ";");
    if (isKlLogIn) cb.line("lp1 = asc_max_scalar(lp1, 1.0e-30f, m64); asc_ln(lp1, lp1, m64);");
    cb.line("vector_float lq1 = asc_max_scalar(q1, 1.0e-30f, m64); asc_ln(lq1, lq1, m64);");
    cb.line("vector_float e1 = asc_select(asc_mul(q1, asc_sub(lq1, lp1, m64), m64), vz, asc_gt_scalar(q1, 0.0f, m64)); asc_add(va1, va1, e1, m64);");
    cb.close();
    cb.line("asc_add(va0, va0, va1, m64);");
    cb.open("for (int32_t i=main_n; i<cur; i+=64)");
    cb.line("uint32_t rem=static_cast<uint32_t>((cur-i)<64?(cur-i):64); vector_bool mask=asc_update_mask_b32(rem);");
    cb.line("vector_float lp0 = " + ldInM("ub_p + i", "mask") + ", q0 = " + ldInM("ub_q + i", "mask") + ";");
    if (isKlLogIn) cb.line("lp0 = asc_max_scalar(lp0, 1.0e-30f, m64); asc_ln(lp0, lp0, m64);");
    cb.line("vector_float lq0 = asc_max_scalar(q0, 1.0e-30f, m64); asc_ln(lq0, lq0, m64);");
    cb.line("vector_float e0 = asc_select(asc_mul(q0, asc_sub(lq0, lp0, m64), m64), vz, asc_gt_scalar(q0, 0.0f, m64));");
    cb.line("if (rem<64u) e0 = asc_select(e0, vz, mask); asc_add(va0, va0, e0, m64);");
    cb.close();
    cb.line("if (is_last) asc_storealign(ub_out, asc_reduce_sum(va0, m64), m1); else asc_storealign(ub_acc, va0, m64);");
    cb.close(); cb.line();
  } else if (isHinge) {
    std::string hVf = fnName + "_hinge_vf";
    cb.open("__simd_vf__ inline void " + hVf + "(__ubuf__ " + inTy + "* ub_p, __ubuf__ " + inTy + "* ub_t, __ubuf__ float* ub_acc, __ubuf__ float* ub_out, int32_t cur, int32_t is_first, int32_t is_last)");
    cb.line("uint32_t c1=1u, c64=64u; vector_bool m1=asc_update_mask_b32(c1), m64=asc_update_mask_b32(c64);");
    cb.line("vector_float vz = asc_duplicate_scalar(0.0f, m64), vone = asc_duplicate_scalar(1.0f, m64);");
    cb.line("vector_float va0 = is_first ? vz : asc_loadalign(ub_acc), va1 = vz, va2 = vz, va3 = vz;");
    cb.line("int32_t main_n = cur & ~255;");
    cb.open("for (int32_t i=0; i<main_n; i+=256)");
    cb.line("vector_float e0 = asc_max(asc_sub(vone, asc_mul(" + ldInM("ub_p + i", "m64") + ", " + ldInM("ub_t + i", "m64") + ", m64), m64), vz, m64); asc_add(va0, va0, e0, m64);");
    cb.line("vector_float e1 = asc_max(asc_sub(vone, asc_mul(" + ldInM("ub_p + i + 64", "m64") + ", " + ldInM("ub_t + i + 64", "m64") + ", m64), m64), vz, m64); asc_add(va1, va1, e1, m64);");
    cb.line("vector_float e2 = asc_max(asc_sub(vone, asc_mul(" + ldInM("ub_p + i + 128", "m64") + ", " + ldInM("ub_t + i + 128", "m64") + ", m64), m64), vz, m64); asc_add(va2, va2, e2, m64);");
    cb.line("vector_float e3 = asc_max(asc_sub(vone, asc_mul(" + ldInM("ub_p + i + 192", "m64") + ", " + ldInM("ub_t + i + 192", "m64") + ", m64), m64), vz, m64); asc_add(va3, va3, e3, m64);");
    cb.close();
    cb.line("asc_add(va0, va0, va1, m64); asc_add(va2, va2, va3, m64); asc_add(va0, va0, va2, m64);");
    cb.open("for (int32_t i=main_n; i<cur; i+=64)");
    cb.line("uint32_t rem=static_cast<uint32_t>((cur-i)<64?(cur-i):64); vector_bool mask=asc_update_mask_b32(rem);");
    cb.line("vector_float e0 = asc_max(asc_sub(vone, asc_mul(" + ldInM("ub_p + i", "mask") + ", " + ldInM("ub_t + i", "mask") + ", m64), m64), vz, m64);");
    cb.line("if (rem<64u) e0 = asc_select(e0, vz, mask); asc_add(va0, va0, e0, m64);");
    cb.close();
    cb.line("if (is_last) asc_storealign(ub_out, asc_reduce_sum(va0, m64), m1); else asc_storealign(ub_acc, va0, m64);");
    cb.close(); cb.line();
  } else {
    std::string redVf = fnName + "_red_vf";
    std::string ident = (wk == "max") ? "-3.4e38f" : (wk == "min" ? "3.4e38f" : "0.0f");
    std::string rComb = (wk == "max") ? "asc_max" : (wk == "min" ? "asc_min" : "asc_add");
    std::string rFin = (wk == "max") ? "asc_reduce_max" : (wk == "min" ? "asc_reduce_min" : "asc_reduce_sum");
    cb.open("__simd_vf__ inline void " + redVf + "(__ubuf__ " + inTy + "* ub_in, __ubuf__ float* ub_acc, __ubuf__ float* ub_out, int32_t cur, int32_t is_first, int32_t is_last)");
    cb.line("uint32_t c1=1u, c64=64u; vector_bool m1=asc_update_mask_b32(c1), m64=asc_update_mask_b32(c64);");
    cb.line("vector_float vacc = is_first ? asc_duplicate_scalar(" + ident + ", m64) : asc_loadalign(ub_acc), vx;");
    cb.line("int32_t main_n = cur & ~255;");
    cb.open("if (main_n > 0)");
    cb.line("vector_float va0 = vacc, va1 = asc_duplicate_scalar(" + ident + ", m64), va2 = va1, va3 = va1;");
    cb.open("for (int32_t i=0; i<main_n; i+=256)");
    auto emitLane = [&](int32_t off, const std::string &acc) {
      cb.line("vx = " + ldInM("ub_in + i + " + I(off), "m64") + ";");
      if (wk == "sum_sq") cb.line(acc + " = asc_fma(vx, vx, " + acc + ", m64);");
      else if (wk == "l1") cb.line("asc_abs(vx, vx, m64); asc_add(" + acc + ", " + acc + ", vx, m64);");
      else cb.line(rComb + "(" + acc + ", " + acc + ", vx, m64);");
    };
    emitLane(0, "va0"); emitLane(64, "va1"); emitLane(128, "va2"); emitLane(192, "va3");
    cb.close();
    cb.line(rComb + "(va0, va0, va1, m64); " + rComb + "(va2, va2, va3, m64); " + rComb + "(vacc, va0, va2, m64);");
    cb.close();
    cb.open("for (int32_t i=main_n; i<cur; i+=64)");
    cb.line("uint32_t rem=static_cast<uint32_t>((cur-i)<64?(cur-i):64); vector_bool mask=asc_update_mask_b32(rem);");
    cb.line("vx = " + ldInM("ub_in + i", "mask") + ";");
    if (wk == "sum_sq") cb.line("if (rem<64u) vx = asc_select(vx, asc_duplicate_scalar(0.0f, m64), mask); vacc = asc_fma(vx, vx, vacc, m64);");
    else if (wk == "l1") cb.line("asc_abs(vx, vx, m64); if (rem<64u) vx = asc_select(vx, asc_duplicate_scalar(0.0f, m64), mask); asc_add(vacc, vacc, vx, m64);");
    else cb.line("if (rem<64u) vx = asc_select(vx, asc_duplicate_scalar(" + ident + ", m64), mask); " + rComb + "(vacc, vacc, vx, m64);");
    cb.close();
    cb.line("if (is_last) asc_storealign(ub_out, " + rFin + "(vacc, m64), m1); else asc_storealign(ub_acc, vacc, m64);");
    cb.close(); cb.line();
  }

  // Host entry function
  cb.open(buildRawEntrySig(fnName, allParams));
  cb.line("asc_init(); constexpr int64_t CHUNK=" + I(CHUNK) + "LL;");
  cb.line("__ubuf__ " + inTy + " *ub_in0=(__ubuf__ " + inTy + "*)0, *ub_in1=(__ubuf__ " + inTy + "*)" + I(offIn1) + ";");
  if (isTwoIn) cb.line("__ubuf__ " + inTy + " *ub_x0=(__ubuf__ " + inTy + "*)" + I(offX0) + ", *ub_x1=(__ubuf__ " + inTy + "*)" + I(offX1) + ";");
  if (isSoft || isCeFwdBwd) cb.line("__ubuf__ " + outTy + " *ub_out0=(__ubuf__ " + outTy + "*)" + I(offOut0) + ", *ub_out1=(__ubuf__ " + outTy + "*)" + I(offOut0 + outSlotB) + ";");
  cb.line("__ubuf__ float* ub_acc=(__ubuf__ float*)" + I(offAcc) + ";");
  cb.line("__ubuf__ float* ub_stat=ub_acc+64; __ubuf__ float* ub_s1=ub_acc, *ub_s2=ub_acc+128;");
  cb.line("__ubuf__ int32_t* ub_idx=reinterpret_cast<__ubuf__ int32_t*>(ub_acc+128); __ubuf__ int32_t* ub_iota=reinterpret_cast<__ubuf__ int32_t*>(ub_acc+256); __ubuf__ int64_t* ub_oi64=reinterpret_cast<__ubuf__ int64_t*>(ub_acc+384);");
  cb.line("(void)ub_s1; (void)ub_s2; (void)ub_idx; (void)ub_iota; (void)ub_oi64; (void)ub_stat;");
  if (isArg || isCeFwdBwd) {
    cb.line("for (int32_t k=0; k<64; ++k) ub_iota[k]=k; asc_dcci_entire_ub(); asc_sync_notify(PIPE_S,PIPE_V,static_cast<event_t>(3)); asc_sync_wait(PIPE_S,PIPE_V,static_cast<event_t>(3));");
  }
  cb.line("int64_t N_ROWS_v=static_cast<int64_t>(" + nRowsVar + "), COLS_v=static_cast<int64_t>(" + colsVar + "), chunks=(COLS_v+CHUNK-1)/CHUNK;");
  cb.line("int32_t bid=static_cast<int32_t>(block_idx), grid=static_cast<int32_t>(block_num);");

  if (isCausalSoft) {
    cb.line("int64_t L_SEQ_v = static_cast<int64_t>(" + lSeqVar + "); if (L_SEQ_v < 1LL) L_SEQ_v = COLS_v;");
    cb.line("float scale_v = static_cast<float>(" + scaleVar + ");");
    cb.line("int64_t base_r=N_ROWS_v/grid, rem_r=N_ROWS_v%grid, r_beg=bid*base_r+(bid<rem_r?bid:rem_r), r_end=r_beg+base_r+(bid<rem_r?1:0);");
    cb.line("asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(0)); asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(1));");
    cb.line("asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(0)); asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(1));");
    cb.open("if (chunks == 1)");
    cb.line("int64_t rows_b = (((COLS_v * " + I(inEB) + ") & 31) == 0 && ((COLS_v * " + I(outEB) + ") & 31) == 0) ? (CHUNK / COLS_v) : 1LL;");
    cb.line("if (rows_b < 1LL) rows_b = 1LL; if (rows_b > 16LL) rows_b = 16LL; int64_t rstep = 0;");
    cb.open("for (int64_t r0=r_beg; r0<r_end; r0+=rows_b, ++rstep)");
    cb.line("int32_t slot=static_cast<int32_t>(rstep&1), cur_r=static_cast<int32_t>((r_end-r0<rows_b)?(r_end-r0):rows_b);");
    cb.line("__ubuf__ " + inTy + "* ub_in=slot?ub_in1:ub_in0; __ubuf__ " + outTy + "* ub_out=slot?ub_out1:ub_out0;");
    cb.line("asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(slot));");
    cb.line("asc_copy_gm2ub_align((__ubuf__ uint8_t*)ub_in,(__gm__ uint8_t*)(buf_0+r0*COLS_v),1,static_cast<uint32_t>(cur_r*COLS_v*" + I(inEB) + "),0,0,false,asc_load_l2_cache_mode::NOTALLOC_KEEP,0,0);");
    cb.line("asc_sync_notify(PIPE_MTE2,PIPE_V,static_cast<event_t>(slot)); asc_sync_wait(PIPE_MTE2,PIPE_V,static_cast<event_t>(slot)); asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(slot));");
    cb.line("asc_vf_call<" + fnName + "_cbatch_vf>(ub_out,ub_in,ub_stat,cur_r,static_cast<int32_t>(COLS_v),static_cast<int32_t>(r0%L_SEQ_v),static_cast<int32_t>(L_SEQ_v),scale_v);");
    cb.line("asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(slot)); asc_sync_notify(PIPE_V,PIPE_MTE3,static_cast<event_t>(slot)); asc_sync_wait(PIPE_V,PIPE_MTE3,static_cast<event_t>(slot));");
    cb.line("asc_copy_ub2gm_align((__gm__ uint8_t*)(buf_1+r0*COLS_v),(__ubuf__ uint8_t*)ub_out,1,static_cast<uint32_t>(cur_r*COLS_v*" + I(outEB) + ")," + l2StoreModeToEnum(l2S) + ",0,0); asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(slot));");
    cb.close();
    cb.close(); cb.open("else");
    cb.open("for (int64_t row=r_beg; row<r_end; ++row)");
    cb.line("int64_t row_base=row*COLS_v, vlen=(row%L_SEQ_v)+1LL; if (vlen>COLS_v) vlen=COLS_v;");
    cb.line("int64_t vchunks=(vlen+CHUNK-1LL)/CHUNK;");
    cb.open("for (int64_t ch=0; ch<vchunks; ++ch)");
    cb.line("int32_t slot=static_cast<int32_t>(ch&1); int64_t d0=ch*CHUNK; int32_t vcur=static_cast<int32_t>((vlen-d0<CHUNK)?(vlen-d0):CHUNK); __ubuf__ " + inTy + "* ub_in=slot?ub_in1:ub_in0;");
    cb.line("asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(slot));");
    cb.line("asc_copy_gm2ub_align((__ubuf__ uint8_t*)ub_in,(__gm__ uint8_t*)(buf_0+row_base+d0),1,static_cast<uint32_t>(vcur*" + I(inEB) + "),0,0,false,asc_load_l2_cache_mode::NOTALLOC_KEEP,0,0);");
    cb.line("asc_sync_notify(PIPE_MTE2,PIPE_V,static_cast<event_t>(slot)); asc_sync_wait(PIPE_MTE2,PIPE_V,static_cast<event_t>(slot));");
    cb.line("asc_vf_call<" + fnName + "_cstats_vf>(ub_in,ub_stat,vcur,scale_v,(ch==0)?1:0);");
    cb.line("asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(slot));");
    cb.close();
    cb.open("for (int64_t ch=0; ch<chunks; ++ch)");
    cb.line("int32_t slot=static_cast<int32_t>(ch&1); int64_t d0=ch*CHUNK; int32_t cur=static_cast<int32_t>((COLS_v-d0<CHUNK)?(COLS_v-d0):CHUNK);");
    cb.line("int32_t vcur=(d0<vlen)?static_cast<int32_t>((vlen-d0<cur)?(vlen-d0):cur):0; __ubuf__ " + inTy + "* ub_in=slot?ub_in1:ub_in0; __ubuf__ " + outTy + "* ub_out=slot?ub_out1:ub_out0;");
    cb.line("asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(slot));");
    cb.line("if (vcur>0) asc_copy_gm2ub_align((__ubuf__ uint8_t*)ub_in,(__gm__ uint8_t*)(buf_0+row_base+d0),1,static_cast<uint32_t>(vcur*" + I(inEB) + "),0,0,false,asc_load_l2_cache_mode::NOTALLOC_KEEP,0,0);");
    cb.line("asc_sync_notify(PIPE_MTE2,PIPE_V,static_cast<event_t>(slot)); asc_sync_wait(PIPE_MTE2,PIPE_V,static_cast<event_t>(slot)); asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(slot));");
    cb.line("asc_vf_call<" + fnName + "_capply_vf>(ub_out,ub_in,ub_stat,cur,vcur,scale_v);");
    cb.line("asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(slot)); asc_sync_notify(PIPE_V,PIPE_MTE3,static_cast<event_t>(slot)); asc_sync_wait(PIPE_V,PIPE_MTE3,static_cast<event_t>(slot));");
    cb.line("asc_copy_ub2gm_align((__gm__ uint8_t*)(buf_1+row_base+d0),(__ubuf__ uint8_t*)ub_out,1,static_cast<uint32_t>(cur*" + I(outEB) + ")," + l2StoreModeToEnum(l2S) + ",0,0); asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(slot));");
    cb.close();
    cb.close();
    cb.close();
    cb.line("asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(0)); asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(1));");
    cb.line("asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(0)); asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(1));");
  } else if (isSoft) {
    cb.line("asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(0)); asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(1));");
    cb.line("asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(0)); asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(1));");
    cb.open("if (chunks == 1)");
    cb.line("int64_t rstep = 0;");
    cb.open("for (int64_t row=bid; row<N_ROWS_v; row+=grid, ++rstep)");
    cb.line("int32_t slot=static_cast<int32_t>(rstep&1); int64_t row_base=row*COLS_v;");
    cb.line("__ubuf__ " + inTy + "* ub_in=slot?ub_in1:ub_in0; __ubuf__ " + outTy + "* ub_out=slot?ub_out1:ub_out0;");
    cb.line("asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(slot));");
    cb.line("asc_copy_gm2ub_align((__ubuf__ uint8_t*)ub_in,(__gm__ uint8_t*)(buf_0+row_base),1,static_cast<uint32_t>(COLS_v*" + I(inEB) + "),0,0,false,asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,0,0);");
    cb.line("asc_sync_notify(PIPE_MTE2,PIPE_V,static_cast<event_t>(slot)); asc_sync_wait(PIPE_MTE2,PIPE_V,static_cast<event_t>(slot)); asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(slot));");
    cb.line("asc_vf_call<" + fnName + "_stats_vf>(ub_in,ub_stat,static_cast<int32_t>(COLS_v),1);");
    cb.line("asc_vf_call<" + fnName + "_apply_vf>(ub_out,ub_in,ub_stat,static_cast<int32_t>(COLS_v));");
    cb.line("asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(slot)); asc_sync_notify(PIPE_V,PIPE_MTE3,static_cast<event_t>(slot)); asc_sync_wait(PIPE_V,PIPE_MTE3,static_cast<event_t>(slot));");
    cb.line("asc_copy_ub2gm_align((__gm__ uint8_t*)(buf_1+row_base),(__ubuf__ uint8_t*)ub_out,1,static_cast<uint32_t>(COLS_v*" + I(outEB) + ")," + l2StoreModeToEnum(l2S) + ",0,0); asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(slot));");
    cb.close();
    cb.close(); cb.open("else");
    cb.open("for (int64_t row=bid; row<N_ROWS_v; row+=grid)");
    cb.line("int64_t row_base=row*COLS_v;");
    cb.open("for (int64_t ch=0; ch<chunks; ++ch)");
    cb.line("int32_t slot=static_cast<int32_t>(ch&1); int64_t d0=ch*CHUNK; int32_t cur=static_cast<int32_t>((COLS_v-d0<CHUNK)?(COLS_v-d0):CHUNK); __ubuf__ " + inTy + "* ub_in=slot?ub_in1:ub_in0;");
    cb.line("asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(slot));");
    cb.line("asc_copy_gm2ub_align((__ubuf__ uint8_t*)ub_in,(__gm__ uint8_t*)(buf_0+row_base+d0),1,static_cast<uint32_t>(cur*" + I(inEB) + "),0,0,false,asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,0,0);");
    cb.line("asc_sync_notify(PIPE_MTE2,PIPE_V,static_cast<event_t>(slot)); asc_sync_wait(PIPE_MTE2,PIPE_V,static_cast<event_t>(slot));");
    cb.line("asc_vf_call<" + fnName + "_stats_vf>(ub_in,ub_stat,cur,(ch==0)?1:0);");
    cb.line("asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(slot));");
    cb.close();
    cb.open("for (int64_t ch=0; ch<chunks; ++ch)");
    cb.line("int32_t slot=static_cast<int32_t>(ch&1); int64_t d0=ch*CHUNK; int32_t cur=static_cast<int32_t>((COLS_v-d0<CHUNK)?(COLS_v-d0):CHUNK); __ubuf__ " + inTy + "* ub_in=slot?ub_in1:ub_in0; __ubuf__ " + outTy + "* ub_out=slot?ub_out1:ub_out0;");
    cb.line("asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(slot));");
    cb.line("asc_copy_gm2ub_align((__ubuf__ uint8_t*)ub_in,(__gm__ uint8_t*)(buf_0+row_base+d0),1,static_cast<uint32_t>(cur*" + I(inEB) + "),0,0,false,asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,0,0);");
    cb.line("asc_sync_notify(PIPE_MTE2,PIPE_V,static_cast<event_t>(slot)); asc_sync_wait(PIPE_MTE2,PIPE_V,static_cast<event_t>(slot)); asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(slot));");
    cb.line("asc_vf_call<" + fnName + "_apply_vf>(ub_out,ub_in,ub_stat,cur);");
    cb.line("asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(slot)); asc_sync_notify(PIPE_V,PIPE_MTE3,static_cast<event_t>(slot)); asc_sync_wait(PIPE_V,PIPE_MTE3,static_cast<event_t>(slot));");
    cb.line("asc_copy_ub2gm_align((__gm__ uint8_t*)(buf_1+row_base+d0),(__ubuf__ uint8_t*)ub_out,1,static_cast<uint32_t>(cur*" + I(outEB) + ")," + l2StoreModeToEnum(l2S) + ",0,0); asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(slot));");
    cb.close();
    cb.close();
    cb.close();
    cb.line("asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(0)); asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(1));");
    cb.line("asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(0)); asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(1));");
  } else if (isCeFwdBwd) {
    cb.line("asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(0)); asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(1));");
    cb.line("asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(0)); asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(1)); asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(2));");
    cb.line("float inv_rows_v = static_cast<float>(" + epsVar + ");");
    cb.open("for (int64_t row=bid; row<N_ROWS_v; row+=grid)");
    cb.line("int64_t row_base=row*COLS_v, tgt=static_cast<int64_t>(buf_1[row]);");
    if (inTy == "bfloat16_t") {
      cb.line("float zt = 0.0f; if (tgt>=0 && tgt<COLS_v) { union { uint32_t u; float f; } zu; zu.u = static_cast<uint32_t>(*(reinterpret_cast<__gm__ uint16_t*>(buf_0 + row_base + tgt))) << 16; zt = zu.f; }");
    } else {
      cb.line("float zt=(tgt>=0 && tgt<COLS_v) ? static_cast<float>(buf_0[row_base+tgt]) : 0.0f;");
    }
    cb.open("for (int64_t ch=0; ch<chunks; ++ch)");
    cb.line("int32_t slot=static_cast<int32_t>(ch&1); int64_t d0=ch*CHUNK; int32_t cur=static_cast<int32_t>((COLS_v-d0<CHUNK)?(COLS_v-d0):CHUNK); __ubuf__ " + inTy + "* ub_in=slot?ub_in1:ub_in0;");
    cb.line("asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(slot));");
    cb.line("asc_copy_gm2ub_align((__ubuf__ uint8_t*)ub_in,(__gm__ uint8_t*)(buf_0+row_base+d0),1,static_cast<uint32_t>(cur*" + I(inEB) + "),0,0,false,asc_load_l2_cache_mode::NOTALLOC_KEEP,0,0);");
    cb.line("asc_sync_notify(PIPE_MTE2,PIPE_V,static_cast<event_t>(slot)); asc_sync_wait(PIPE_MTE2,PIPE_V,static_cast<event_t>(slot));");
    cb.line("asc_vf_call<" + fnName + "_stats_vf>(ub_in,ub_stat,cur,(ch==0)?1:0);");
    cb.line("asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(slot));");
    cb.close();
    cb.line("asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(2)); asc_vf_call<" + fnName + "_cefin_vf>(ub_stat+32,ub_stat,zt,inv_rows_v);");
    cb.line("asc_sync_notify(PIPE_V,PIPE_MTE3,static_cast<event_t>(2)); asc_sync_wait(PIPE_V,PIPE_MTE3,static_cast<event_t>(2));");
    cb.line("asc_copy_ub2gm_align((__gm__ uint8_t*)(buf_2+row),(__ubuf__ uint8_t*)(ub_stat+32),1,4," + l2StoreModeToEnum(l2S) + ",0,0); asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(2));");
    cb.open("for (int64_t ch=0; ch<chunks; ++ch)");
    cb.line("int32_t slot=static_cast<int32_t>(ch&1); int64_t d0=ch*CHUNK; int32_t cur=static_cast<int32_t>((COLS_v-d0<CHUNK)?(COLS_v-d0):CHUNK); __ubuf__ " + inTy + "* ub_in=slot?ub_in1:ub_in0; __ubuf__ " + outTy + "* ub_out=slot?ub_out1:ub_out0;");
    cb.line("int32_t loc_t=(tgt>=d0 && tgt<d0+cur)?static_cast<int32_t>(tgt-d0):-1;");
    cb.line("asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(slot));");
    cb.line("asc_copy_gm2ub_align((__ubuf__ uint8_t*)ub_in,(__gm__ uint8_t*)(buf_0+row_base+d0),1,static_cast<uint32_t>(cur*" + I(inEB) + "),0,0,false,asc_load_l2_cache_mode::NOTALLOC_KEEP,0,0);");
    cb.line("asc_sync_notify(PIPE_MTE2,PIPE_V,static_cast<event_t>(slot)); asc_sync_wait(PIPE_MTE2,PIPE_V,static_cast<event_t>(slot)); asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(slot));");
    cb.line("asc_vf_call<" + fnName + "_apply_vf>(ub_out,ub_in,ub_stat,ub_iota,inv_rows_v,loc_t,cur);");
    cb.line("asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(slot)); asc_sync_notify(PIPE_V,PIPE_MTE3,static_cast<event_t>(slot)); asc_sync_wait(PIPE_V,PIPE_MTE3,static_cast<event_t>(slot));");
    cb.line("asc_copy_ub2gm_align((__gm__ uint8_t*)(buf_3+row_base+d0),(__ubuf__ uint8_t*)ub_out,1,static_cast<uint32_t>(cur*" + I(outEB) + ")," + l2StoreModeToEnum(l2S) + ",0,0); asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(slot));");
    cb.close();
    cb.close();
    cb.line("asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(0)); asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(1));");
    cb.line("asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(0)); asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(1)); asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(2));");
  } else {
    cb.line("asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(0)); asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(1));");
    cb.line(isArg ? "asc_sync_notify(PIPE_MTE3,PIPE_S,static_cast<event_t>(2));" : "asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(2));");
    cb.open("for (int64_t row=bid; row<N_ROWS_v; row+=grid)");
    cb.line("int64_t row_base=row*COLS_v;");
    if (isCE) {
      cb.line("int64_t tgt = static_cast<int64_t>(buf_1[row]); float zt = (tgt>=0 && tgt<COLS_v) ? static_cast<float>(buf_0[row_base+tgt]) : 0.0f;");
      cb.open("for (int64_t ch=0; ch<chunks; ++ch)");
      cb.line("int32_t slot=static_cast<int32_t>(ch&1); int64_t d0=ch*CHUNK; int32_t cur=static_cast<int32_t>((COLS_v-d0<CHUNK)?(COLS_v-d0):CHUNK); __ubuf__ " + inTy + "* ub_in=slot?ub_in1:ub_in0;");
      cb.line("asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(slot));");
      cb.line("asc_copy_gm2ub_align((__ubuf__ uint8_t*)ub_in,(__gm__ uint8_t*)(buf_0+row_base+d0),1,static_cast<uint32_t>(cur*" + I(inEB) + "),0,0,false,asc_load_l2_cache_mode::NOTALLOC_KEEP,0,0);");
      cb.line("asc_sync_notify(PIPE_MTE2,PIPE_V,static_cast<event_t>(slot)); asc_sync_wait(PIPE_MTE2,PIPE_V,static_cast<event_t>(slot));");
      cb.line("asc_vf_call<" + fnName + "_stats_vf>(ub_in,ub_stat,cur,(ch==0)?1:0);");
      cb.line("asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(slot));");
      cb.close();
      cb.line("asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(2)); asc_vf_call<" + fnName + "_cefin_vf>(ub_stat+32,ub_stat,zt);");
      cb.line("asc_sync_notify(PIPE_V,PIPE_MTE3,static_cast<event_t>(2)); asc_sync_wait(PIPE_V,PIPE_MTE3,static_cast<event_t>(2));");
      cb.line("asc_copy_ub2gm_align((__gm__ uint8_t*)(buf_2+row),(__ubuf__ uint8_t*)(ub_stat+32),1,4," + l2StoreModeToEnum(l2S) + ",0,0); asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(2));");
    } else if (isMeanVar) {
      cb.line("float x0 = static_cast<float>(buf_0[row_base]), inv_cols = 1.0f / static_cast<float>(COLS_v);");
      cb.line("asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(2));");
      cb.open("for (int64_t ch=0; ch<chunks; ++ch)");
      cb.line("int32_t slot=static_cast<int32_t>(ch&1); int64_t d0=ch*CHUNK; int32_t cur=static_cast<int32_t>((COLS_v-d0<CHUNK)?(COLS_v-d0):CHUNK); __ubuf__ " + inTy + "* ub_in=slot?ub_in1:ub_in0;");
      cb.line("asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(slot));");
      cb.line("asc_copy_gm2ub_align((__ubuf__ uint8_t*)ub_in,(__gm__ uint8_t*)(buf_0+row_base+d0),1,static_cast<uint32_t>(cur*" + I(inEB) + "),0,0,false,asc_load_l2_cache_mode::NOTALLOC_KEEP,0,0);");
      cb.line("asc_sync_notify(PIPE_MTE2,PIPE_V,static_cast<event_t>(slot)); asc_sync_wait(PIPE_MTE2,PIPE_V,static_cast<event_t>(slot));");
      cb.line("asc_vf_call<" + fnName + "_mv_vf>(ub_in,ub_s1,ub_s2,ub_stat,x0,inv_cols,static_cast<float>(" + epsVar + "),cur,(ch==0)?1:0,(ch+1==chunks)?1:0);");
      cb.line("asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(slot));");
      cb.close();
      cb.line("asc_sync_notify(PIPE_V,PIPE_MTE3,static_cast<event_t>(2)); asc_sync_wait(PIPE_V,PIPE_MTE3,static_cast<event_t>(2));");
      cb.line("asc_copy_ub2gm_align((__gm__ uint8_t*)(buf_1+row),(__ubuf__ uint8_t*)ub_stat,1,4," + l2StoreModeToEnum(l2S) + ",0,0);");
      cb.line("asc_copy_ub2gm_align((__gm__ uint8_t*)(buf_2+row),(__ubuf__ uint8_t*)(ub_stat+8),1,4," + l2StoreModeToEnum(l2S) + ",0,0);");
      cb.line("asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(2));");
    } else if (isArg) {
      cb.open("for (int64_t ch=0; ch<chunks; ++ch)");
      cb.line("int32_t slot=static_cast<int32_t>(ch&1); int64_t d0=ch*CHUNK; int32_t cur=static_cast<int32_t>((COLS_v-d0<CHUNK)?(COLS_v-d0):CHUNK); __ubuf__ " + inTy + "* ub_in=slot?ub_in1:ub_in0;");
      cb.line("asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(slot));");
      cb.line("asc_copy_gm2ub_align((__ubuf__ uint8_t*)ub_in,(__gm__ uint8_t*)(buf_0+row_base+d0),1,static_cast<uint32_t>(cur*" + I(inEB) + "),0,0,false,asc_load_l2_cache_mode::NOTALLOC_KEEP,0,0);");
      cb.line("asc_sync_notify(PIPE_MTE2,PIPE_V,static_cast<event_t>(slot)); asc_sync_wait(PIPE_MTE2,PIPE_V,static_cast<event_t>(slot));");
      cb.line("asc_vf_call<" + fnName + "_arg_vf>(ub_in,ub_acc,ub_idx,ub_iota,cur,static_cast<int32_t>(d0),(ch==0)?1:0);");
      cb.line("asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(slot));");
      cb.close();
      cb.line("asc_sync_notify(PIPE_V,PIPE_S,static_cast<event_t>(2)); asc_sync_wait(PIPE_V,PIPE_S,static_cast<event_t>(2)); asc_dcci_entire_ub();");
      cb.line("int32_t lim = (COLS_v<64)?static_cast<int32_t>(COLS_v):64; float bv = ub_acc[0]; int32_t bi = ub_idx[0];");
      std::string cmp = (wk == "argmax") ? ">" : "<";
      cb.line("for (int32_t k=1; k<lim; ++k) { float v=ub_acc[k]; int32_t ii=ub_idx[k]; if ((v" + cmp + "bv)||(v==bv&&ii<bi)) { bv=v; bi=ii; } }");
      cb.line("asc_sync_wait(PIPE_MTE3,PIPE_S,static_cast<event_t>(2)); ub_oi64[0]=static_cast<int64_t>(bi); asc_dcci_entire_ub(); asc_sync_notify(PIPE_S,PIPE_MTE3,static_cast<event_t>(2)); asc_sync_wait(PIPE_S,PIPE_MTE3,static_cast<event_t>(2));");
      cb.line("asc_copy_ub2gm_align((__gm__ uint8_t*)(buf_1+row),(__ubuf__ uint8_t*)ub_oi64,1,8," + l2StoreModeToEnum(l2S) + ",0,0); asc_sync_notify(PIPE_MTE3,PIPE_S,static_cast<event_t>(2));");
    } else if (isTwoIn) {
      cb.line("asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(2));");
      cb.open("for (int64_t ch=0; ch<chunks; ++ch)");
      cb.line("int32_t slot=static_cast<int32_t>(ch&1); int64_t d0=ch*CHUNK; int32_t cur=static_cast<int32_t>((COLS_v-d0<CHUNK)?(COLS_v-d0):CHUNK);");
      cb.line("__ubuf__ " + inTy + " *ub_a=slot?ub_in1:ub_in0, *ub_x=slot?ub_x1:ub_x0;");
      cb.line("asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(slot));");
      cb.line("asc_copy_gm2ub_align((__ubuf__ uint8_t*)ub_a,(__gm__ uint8_t*)(buf_0+row_base+d0),1,static_cast<uint32_t>(cur*" + I(inEB) + "),0,0,false,asc_load_l2_cache_mode::NOTALLOC_KEEP,0,0);");
      if (isGemv || isHinge1D) {
        cb.line("asc_copy_gm2ub_align((__ubuf__ uint8_t*)ub_x,(__gm__ uint8_t*)(buf_1+d0),1,static_cast<uint32_t>(cur*" + I(inEB) + "),0,0,false,asc_load_l2_cache_mode::NORMAL_PERSISTENT,0,0);");
      } else {
        cb.line("asc_copy_gm2ub_align((__ubuf__ uint8_t*)ub_x,(__gm__ uint8_t*)(buf_1+row_base+d0),1,static_cast<uint32_t>(cur*" + I(inEB) + "),0,0,false,asc_load_l2_cache_mode::NOTALLOC_KEEP,0,0);");
      }
      cb.line("asc_sync_notify(PIPE_MTE2,PIPE_V,static_cast<event_t>(slot)); asc_sync_wait(PIPE_MTE2,PIPE_V,static_cast<event_t>(slot));");
      if (isGemv) {
        cb.line("asc_vf_call<" + fnName + "_gemv_vf>(ub_a,ub_x,ub_acc,ub_stat,cur,(ch==0)?1:0,(ch+1==chunks)?1:0);");
      } else if (isSmoothL1) {
        cb.line("asc_vf_call<" + fnName + "_sl1_vf>(ub_a,ub_x,ub_acc,ub_stat,static_cast<float>(" + epsVar + "),cur,(ch==0)?1:0,(ch+1==chunks)?1:0);");
      } else if (isHinge) {
        cb.line("asc_vf_call<" + fnName + "_hinge_vf>(ub_a,ub_x,ub_acc,ub_stat,cur,(ch==0)?1:0,(ch+1==chunks)?1:0);");
      } else {
        cb.line("asc_vf_call<" + fnName + "_kl_vf>(ub_a,ub_x,ub_acc,ub_stat,cur,(ch==0)?1:0,(ch+1==chunks)?1:0);");
      }
      cb.line("asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(slot));");
      cb.close();
      cb.line("asc_sync_notify(PIPE_V,PIPE_MTE3,static_cast<event_t>(2)); asc_sync_wait(PIPE_V,PIPE_MTE3,static_cast<event_t>(2));");
      cb.line("asc_copy_ub2gm_align((__gm__ uint8_t*)(buf_2+row),(__ubuf__ uint8_t*)ub_stat,1,4," + l2StoreModeToEnum(l2S) + ",0,0); asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(2));");
    } else {
      cb.line("asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(2));");
      cb.open("for (int64_t ch=0; ch<chunks; ++ch)");
      cb.line("int32_t slot=static_cast<int32_t>(ch&1); int64_t d0=ch*CHUNK; int32_t cur=static_cast<int32_t>((COLS_v-d0<CHUNK)?(COLS_v-d0):CHUNK); __ubuf__ " + inTy + "* ub_in=slot?ub_in1:ub_in0;");
      cb.line("asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(slot));");
      cb.line("asc_copy_gm2ub_align((__ubuf__ uint8_t*)ub_in,(__gm__ uint8_t*)(buf_0+row_base+d0),1,static_cast<uint32_t>(cur*" + I(inEB) + "),0,0,false,asc_load_l2_cache_mode::NOTALLOC_KEEP,0,0);");
      cb.line("asc_sync_notify(PIPE_MTE2,PIPE_V,static_cast<event_t>(slot)); asc_sync_wait(PIPE_MTE2,PIPE_V,static_cast<event_t>(slot));");
      cb.line("asc_vf_call<" + fnName + "_red_vf>(ub_in,ub_acc,ub_stat,cur,(ch==0)?1:0,(ch+1==chunks)?1:0);");
      cb.line("asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(slot));");
      cb.close();
      cb.line("asc_sync_notify(PIPE_V,PIPE_MTE3,static_cast<event_t>(2)); asc_sync_wait(PIPE_V,PIPE_MTE3,static_cast<event_t>(2));");
      cb.line("asc_copy_ub2gm_align((__gm__ uint8_t*)(buf_1+row),(__ubuf__ uint8_t*)ub_stat,1,4," + l2StoreModeToEnum(l2S) + ",0,0); asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(2));");
    }
    cb.close();
    cb.line("asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(0)); asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(1));");
    cb.line(isArg ? "asc_sync_wait(PIPE_MTE3,PIPE_S,static_cast<event_t>(2));" : "asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(2));");
  }
  cb.close();

  JsonObj feat; feat.str("vector_mode", "simd").str("wide_row_kind", wk).i64("used_ub_bytes", ubUsed).i64("chunk_elems", CHUNK);
  return finishVec(cb, fnName, "simd", "stream_wide_row", 2, CHUNK, 0, 1, ubUsed, kUbSimdCeilingBytes, 0, 0, 64, l2S,
                   wk, "asc950_simd_stream_wide_row", "emit_simd_stream_wide_row_db",
                   "emitted arbitrary-width double-buffered 248 KiB SimdVF wide-row kernel (" + wk + ", int64_t offsets)", feat.finish());
}

// Structural 3D Middle-Axis Softmax / LogSoftmax Emitter (`[OUTER, R_DIM, INNER] -> [OUTER, R_DIM, INNER]`, SimdVF 248 KiB DB).
EmitterResult emitStreamSoftmaxMidKernel(func::FuncOp fn, DictionaryAttr sched, DictionaryAttr vplan) {
  std::string fnName = sanitizeIdent(fn.getSymName());
  int64_t l2S = (sched && sched.getAs<IntegerAttr>("l2_store_mode")) ? sched.getAs<IntegerAttr>("l2_store_mode").getInt() : 4;
  bool isLog = (vplan && vplan.getAs<BoolAttr>("log_softmax")) && vplan.getAs<BoolAttr>("log_softmax").getValue();
  bool isLse = (vplan && vplan.getAs<BoolAttr>("mid_logsumexp")) && vplan.getAs<BoolAttr>("mid_logsumexp").getValue();
  llvm::SmallVector<std::pair<BlockArgument, std::string>> allParams;
  llvm::DenseMap<Value, std::string> argName, bufType;
  int sIdx = 0;
  collectRawParams(fn, allParams, argName, bufType, sIdx);
  std::string inName = "buf_0", outName = "buf_1", inTy = "float", outTy = "float";
  int64_t inEB = 4, outEB = 4;
  llvm::SmallVector<std::string> scalNames;
  for (const auto &p : allParams) {
    if (isa<MemRefType>(p.first.getType())) {
      if (p.second == "buf_0") { inName = p.second; inTy = bufType[p.first]; inEB = mlirElemBytes(p.first.getType()); }
      else { outName = p.second; outTy = bufType[p.first]; outEB = mlirElemBytes(p.first.getType()); }
    } else scalNames.push_back(p.second);
  }
  std::string outerVar = scalNames.size() >= 1 ? scalNames[0] : "1";
  std::string rDimVar = scalNames.size() >= 2 ? scalNames[1] : "1";
  std::string innerVar = scalNames.size() >= 3 ? scalNames[2] : "1";

  constexpr int64_t CHUNK_I = 2048, B_R = 6;
  int64_t inSlotB = alignUpBytes(B_R * CHUNK_I * inEB, 512);
  int64_t outSlotB = alignUpBytes(B_R * CHUNK_I * outEB, 512);
  int64_t offOut0 = 2 * inSlotB;
  int64_t offMax = offOut0 + 2 * outSlotB;
  int64_t accB = alignUpBytes(CHUNK_I * 4, 512);
  int64_t offSum = offMax + accB;
  int64_t ubUsed = offSum + accB;

  AscCodeBuilder cb;
  cb.line("// Generated by Tenon MLIR 18.1.8 Ascend 950DT (dav-3510) AscVectorEmitter [stream_softmax_mid SimdVF]");
  cb.line("#include \"c_api/asc_simd.h\"");
  if (inTy == "bfloat16_t" || outTy == "bfloat16_t") { cb.line("#include \"simt_api/asc_bf16.h\""); emitBf16SimdHelpers(cb); }
  if (inTy == "half" || outTy == "half") { cb.line("#include \"simt_api/asc_fp16.h\""); emitF16SimdHelpers(cb); }
  cb.line();

  auto ldMid = [&](const std::string &ptr, const std::string &m) -> std::string {
    return (inTy == "bfloat16_t") ? ("phylon_load_bf16(" + ptr + ", " + m + ")") : (inTy == "half") ? ("phylon_load_f16(" + ptr + ", " + m + ")") : ("asc_loadalign(" + ptr + ")");
  };
  auto stMid = [&](const std::string &ptr, const std::string &v, const std::string &m) -> std::string {
    return (outTy == "bfloat16_t") ? ("phylon_store_bf16(" + ptr + ", " + v + ", " + m + ");") : (outTy == "half") ? ("phylon_store_f16(" + ptr + ", " + v + ", " + m + ");") : ("asc_storealign(" + ptr + ", " + v + ", " + m + ");");
  };

  std::string resVf = fnName + "_res_vf", maxVf = fnName + "_max_vf", sumVf = fnName + "_sum_vf", normVf = fnName + "_norm_vf";
  cb.open("__simd_vf__ inline void " + resVf + "(__ubuf__ " + inTy + "* ub_buf, int32_t r_dim, int32_t cur_i)");
  cb.line("uint32_t c64=64u; vector_bool m64=asc_update_mask_b32(c64); vector_float veps=asc_duplicate_scalar(1.0e-20f,m64), vone=asc_duplicate_scalar(1.0f,m64); (void)m64;");
  cb.open("for (int32_t i=0; i<cur_i; i+=64)");
  cb.line("uint32_t rem=static_cast<uint32_t>((cur_i-i)<64?(cur_i-i):64); vector_bool mask=asc_update_mask_b32(rem);");
  cb.line("vector_float vmax=asc_duplicate_scalar(-3.4e38f,m64), vsum=asc_duplicate_scalar(0.0f,m64);");
  cb.open("for (int32_t r=0; r<r_dim; ++r)");
  cb.line("vector_float xv=" + ldMid("ub_buf+r*" + I(CHUNK_I) + "+i", "mask") + "; asc_max(vmax,vmax,xv,mask);");
  cb.close();
  cb.open("for (int32_t r=0; r<r_dim; ++r)");
  cb.line("vector_float xv=asc_sub(" + ldMid("ub_buf+r*" + I(CHUNK_I) + "+i", "mask") + ",vmax,mask); asc_exp(xv,xv,mask); asc_add(vsum,vsum,xv,mask);");
  if (!isLog && !isLse && inTy == "float") cb.line(stMid("ub_buf+r*" + I(CHUNK_I) + "+i", "xv", "mask"));
  cb.close();
  if (!isLog && !isLse && inTy == "float") cb.line("asc_mem_bar(VST_VLD);");
  cb.line("asc_max(vsum,vsum,veps,mask);");
  if (isLse) {
    cb.line("asc_ln(vsum,vsum,mask); vector_float vlse=asc_add(vmax,vsum,mask);");
    cb.line(stMid("ub_buf+i", "vlse", "mask"));
  } else if (isLog) {
    cb.line("asc_ln(vsum,vsum,mask); vector_float vlse=asc_add(vmax,vsum,mask);");
    cb.open("for (int32_t r=0; r<r_dim; ++r)");
    cb.line("vector_float xv=asc_sub(" + ldMid("ub_buf+r*" + I(CHUNK_I) + "+i", "mask") + ",vlse,mask); " + stMid("ub_buf+r*" + I(CHUNK_I) + "+i", "xv", "mask"));
    cb.close();
  } else {
    cb.line("vector_float vinv; asc_div(vinv,vone,vsum,mask);");
    cb.open("for (int32_t r=0; r<r_dim; ++r)");
    if (inTy == "float") {
      cb.line("vector_float xv=asc_mul(" + ldMid("ub_buf+r*" + I(CHUNK_I) + "+i", "mask") + ",vinv,mask); " + stMid("ub_buf+r*" + I(CHUNK_I) + "+i", "xv", "mask"));
    } else {
      cb.line("vector_float xv=asc_sub(" + ldMid("ub_buf+r*" + I(CHUNK_I) + "+i", "mask") + ",vmax,mask); asc_exp(xv,xv,mask); xv=asc_mul(xv,vinv,mask); " + stMid("ub_buf+r*" + I(CHUNK_I) + "+i", "xv", "mask"));
    }
    cb.close();
  }
  cb.close(); cb.close(); cb.line();

  cb.open("__simd_vf__ inline void " + maxVf + "(__ubuf__ " + inTy + "* ub_in, __ubuf__ float* ub_max, int32_t cur_r, int32_t cur_i, int32_t is_first)");
  cb.line("vector_float vr0, vr1, vr2, vr3; uint32_t c64=64u; vector_bool m64=asc_update_mask_b32(c64);");
  cb.line("int32_t main_i = cur_i & ~127;");
  cb.open("for (int32_t i=0; i<main_i; i+=128)");
  cb.line("vr0 = is_first ? asc_duplicate_scalar(-3.4e38f, m64) : asc_loadalign(ub_max + i);");
  cb.line("vr2 = is_first ? asc_duplicate_scalar(-3.4e38f, m64) : asc_loadalign(ub_max + i + 64);");
  cb.open("for (int32_t rr=0; rr<cur_r; ++rr)");
  cb.line("vr1 = " + ldMid("ub_in + rr * " + I(CHUNK_I) + " + i", "m64") + "; vr3 = " + ldMid("ub_in + rr * " + I(CHUNK_I) + " + i + 64", "m64") + ";");
  cb.line("asc_max(vr0, vr0, vr1, m64); asc_max(vr2, vr2, vr3, m64);");
  cb.close();
  cb.line("asc_storealign(ub_max + i, vr0, m64); asc_storealign(ub_max + i + 64, vr2, m64);");
  cb.close();
  cb.open("for (int32_t i=main_i; i<cur_i; i+=64)");
  cb.line("uint32_t rem=static_cast<uint32_t>((cur_i-i)<64?(cur_i-i):64); vector_bool mask=asc_update_mask_b32(rem);");
  cb.line("vr0 = is_first ? asc_duplicate_scalar(-3.4e38f, mask) : asc_loadalign(ub_max + i);");
  cb.open("for (int32_t rr=0; rr<cur_r; ++rr)");
  cb.line("vr1 = " + ldMid("ub_in + rr * " + I(CHUNK_I) + " + i", "mask") + "; asc_max(vr0, vr0, vr1, mask);");
  cb.close();
  cb.line("asc_storealign(ub_max + i, vr0, mask);");
  cb.close(); cb.close(); cb.line();

  cb.open("__simd_vf__ inline void " + sumVf + "(__ubuf__ " + inTy + "* ub_in, __ubuf__ float* ub_max, __ubuf__ float* ub_sum, int32_t cur_r, int32_t cur_i, int32_t is_first, int32_t is_last)");
  cb.line("vector_float vr0, vr1, vr2, vr3, vm0, vm1; uint32_t c64=64u; vector_bool m64=asc_update_mask_b32(c64); vector_float veps=asc_duplicate_scalar(1.0e-20f,m64), vone=asc_duplicate_scalar(1.0f,m64);");
  cb.line("int32_t main_i = cur_i & ~127;");
  cb.open("for (int32_t i=0; i<main_i; i+=128)");
  cb.line("vr0 = is_first ? asc_duplicate_scalar(0.0f, m64) : asc_loadalign(ub_sum + i);");
  cb.line("vr2 = is_first ? asc_duplicate_scalar(0.0f, m64) : asc_loadalign(ub_sum + i + 64);");
  cb.line("vm0 = asc_loadalign(ub_max + i); vm1 = asc_loadalign(ub_max + i + 64);");
  cb.open("for (int32_t rr=0; rr<cur_r; ++rr)");
  cb.line("vr1 = asc_sub(" + ldMid("ub_in + rr * " + I(CHUNK_I) + " + i", "m64") + ", vm0, m64); vr3 = asc_sub(" + ldMid("ub_in + rr * " + I(CHUNK_I) + " + i + 64", "m64") + ", vm1, m64);");
  cb.line("asc_exp(vr1, vr1, m64); asc_exp(vr3, vr3, m64); asc_add(vr0, vr0, vr1, m64); asc_add(vr2, vr2, vr3, m64);");
  cb.close();
  cb.open("if (is_last)");
  cb.line("asc_max(vr0, vr0, veps, m64); asc_max(vr2, vr2, veps, m64);");
  if (isLog || isLse) {
    cb.line("asc_ln(vr0, vr0, m64); asc_ln(vr2, vr2, m64); asc_add(vr0, vm0, vr0, m64); asc_add(vr2, vm1, vr2, m64);");
  } else {
    cb.line("asc_div(vr0, vone, vr0, m64); asc_div(vr2, vone, vr2, m64);");
  }
  cb.close();
  cb.line("asc_storealign(ub_sum + i, vr0, m64); asc_storealign(ub_sum + i + 64, vr2, m64);");
  cb.close();
  cb.open("for (int32_t i=main_i; i<cur_i; i+=64)");
  cb.line("uint32_t rem=static_cast<uint32_t>((cur_i-i)<64?(cur_i-i):64); vector_bool mask=asc_update_mask_b32(rem);");
  cb.line("vr0 = is_first ? asc_duplicate_scalar(0.0f, mask) : asc_loadalign(ub_sum + i); vm0 = asc_loadalign(ub_max + i);");
  cb.open("for (int32_t rr=0; rr<cur_r; ++rr)");
  cb.line("vr1 = asc_sub(" + ldMid("ub_in + rr * " + I(CHUNK_I) + " + i", "mask") + ", vm0, mask); asc_exp(vr1, vr1, mask); asc_add(vr0, vr0, vr1, mask);");
  cb.close();
  cb.open("if (is_last)");
  cb.line("asc_max(vr0, vr0, veps, mask);");
  if (isLog || isLse) {
    cb.line("asc_ln(vr0, vr0, mask); asc_add(vr0, vm0, vr0, mask);");
  } else {
    cb.line("asc_div(vr0, vone, vr0, mask);");
  }
  cb.close();
  cb.line("asc_storealign(ub_sum + i, vr0, mask);");
  cb.close(); cb.close(); cb.line();

  if (isLse) {
    if (outTy != "float") {
      cb.open("__simd_vf__ inline void " + normVf + "(__ubuf__ " + outTy + "* ub_out, __ubuf__ float* ub_sum, int32_t cur_i)");
      cb.open("for (int32_t i=0; i<cur_i; i+=64)");
      cb.line("uint32_t rem=static_cast<uint32_t>((cur_i-i)<64?(cur_i-i):64); vector_bool mask=asc_update_mask_b32(rem);");
      cb.line("vector_float v0=asc_loadalign(ub_sum+i); " + stMid("ub_out+i", "v0", "mask"));
      cb.close(); cb.close(); cb.line();
    }
  } else {
  cb.open("__simd_vf__ inline void " + normVf + "(__ubuf__ " + outTy + "* ub_out, __ubuf__ " + inTy + "* ub_in, __ubuf__ float* ub_max, __ubuf__ float* ub_sum, int32_t cur_r, int32_t cur_i)");
  cb.line("(void)ub_max; uint32_t c64=64u; vector_bool m64=asc_update_mask_b32(c64); int32_t main_i = cur_i & ~127;");
  cb.open("for (int32_t i=0; i<main_i; i+=128)");
  if (!isLog) cb.line("vector_float vm0=asc_loadalign(ub_max+i), vm1=asc_loadalign(ub_max+i+64);");
  cb.line("vector_float vs0=asc_loadalign(ub_sum+i), vs1=asc_loadalign(ub_sum+i+64);");
  cb.open("for (int32_t rr=0; rr<cur_r; ++rr)");
  cb.line("vector_float v0=" + ldMid("ub_in+rr*" + I(CHUNK_I) + "+i", "m64") + ", v1=" + ldMid("ub_in+rr*" + I(CHUNK_I) + "+i+64", "m64") + ";");
  if (isLog) cb.line("v0=asc_sub(v0,vs0,m64); v1=asc_sub(v1,vs1,m64);");
  else cb.line("v0=asc_sub(v0,vm0,m64); v1=asc_sub(v1,vm1,m64); asc_exp(v0,v0,m64); asc_exp(v1,v1,m64); v0=asc_mul(v0,vs0,m64); v1=asc_mul(v1,vs1,m64);");
  cb.line(stMid("ub_out+rr*" + I(CHUNK_I) + "+i", "v0", "m64") + " " + stMid("ub_out+rr*" + I(CHUNK_I) + "+i+64", "v1", "m64"));
  cb.close(); cb.close();
  cb.open("for (int32_t i=main_i; i<cur_i; i+=64)");
  cb.line("uint32_t rem=static_cast<uint32_t>((cur_i-i)<64?(cur_i-i):64); vector_bool mask=asc_update_mask_b32(rem);");
  if (!isLog) cb.line("vector_float vm0=asc_loadalign(ub_max+i);");
  cb.line("vector_float vs0=asc_loadalign(ub_sum+i);");
  cb.open("for (int32_t rr=0; rr<cur_r; ++rr)");
  cb.line("vector_float v0=" + ldMid("ub_in+rr*" + I(CHUNK_I) + "+i", "mask") + ";");
  if (isLog) cb.line("v0=asc_sub(v0,vs0,mask);");
  else cb.line("v0=asc_sub(v0,vm0,mask); asc_exp(v0,v0,mask); v0=asc_mul(v0,vs0,mask);");
  cb.line(stMid("ub_out+rr*" + I(CHUNK_I) + "+i", "v0", "mask"));
  cb.close(); cb.close(); cb.close(); cb.line();
  }

  cb.open(buildRawEntrySig(fnName, allParams));
  cb.line("asc_init(); constexpr int64_t CHUNK_I=" + I(CHUNK_I) + "LL, B_R=" + I(B_R) + "LL;");
  cb.line("__ubuf__ " + inTy + " *ub_in0=(__ubuf__ " + inTy + "*)0, *ub_in1=(__ubuf__ " + inTy + "*)" + I(inSlotB) + ";");
  cb.line("__ubuf__ " + outTy + " *ub_out0=(__ubuf__ " + outTy + "*)" + I(offOut0) + ", *ub_out1=(__ubuf__ " + outTy + "*)" + I(offOut0 + outSlotB) + "; (void)ub_out0; (void)ub_out1;");
  cb.line("__ubuf__ float *ub_max=(__ubuf__ float*)" + I(offMax) + ", *ub_sum=(__ubuf__ float*)" + I(offSum) + ";");
  cb.line("int64_t OUTER_v=static_cast<int64_t>(" + outerVar + "), R_v=static_cast<int64_t>(" + rDimVar + "), INNER_v=static_cast<int64_t>(" + innerVar + ");");
  cb.line("int64_t n_i=(INNER_v+CHUNK_I-1)/CHUNK_I, total_tiles=OUTER_v*n_i; int32_t bid=static_cast<int32_t>(block_idx), grid=static_cast<int32_t>(block_num);");
  cb.open("if (R_v <= 12 && " + std::string(inEB == outEB ? "1" : "0") + ")");
  cb.line("asc_sync_notify(PIPE_MTE3,PIPE_MTE2,static_cast<event_t>(0)); asc_sync_notify(PIPE_MTE3,PIPE_MTE2,static_cast<event_t>(1)); int64_t tstep=0;");
  cb.open("for (int64_t tile=bid; tile<total_tiles; tile+=grid, ++tstep)");
  cb.line("int32_t slot=static_cast<int32_t>(tstep&1); int64_t out_i=tile/n_i, i0=(tile%n_i)*CHUNK_I; int32_t cur_i=static_cast<int32_t>((INNER_v-i0<CHUNK_I)?(INNER_v-i0):CHUNK_I);");
  cb.line("__ubuf__ " + inTy + "* ub_buf=slot?ub_out0:ub_in0;");
  cb.line("asc_sync_wait(PIPE_MTE3,PIPE_MTE2,static_cast<event_t>(slot));");
  cb.line("asc_copy_gm2ub_align((__ubuf__ uint8_t*)ub_buf,(__gm__ uint8_t*)(" + inName + "+out_i*R_v*INNER_v+i0),static_cast<uint32_t>(R_v),static_cast<uint32_t>(cur_i*" + I(inEB) + "),0,0,false,asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,static_cast<uint64_t>(INNER_v)*" + I(inEB) + ",static_cast<uint32_t>(CHUNK_I*" + I(inEB) + "));");
  cb.line("asc_sync_notify(PIPE_MTE2,PIPE_V,static_cast<event_t>(slot)); asc_sync_wait(PIPE_MTE2,PIPE_V,static_cast<event_t>(slot));");
  cb.line("asc_vf_call<" + resVf + ">(ub_buf,static_cast<int32_t>(R_v),cur_i);");
  cb.line("asc_sync_notify(PIPE_V,PIPE_MTE3,static_cast<event_t>(slot)); asc_sync_wait(PIPE_V,PIPE_MTE3,static_cast<event_t>(slot));");
  if (isLse) {
    cb.line("asc_copy_ub2gm_align((__gm__ uint8_t*)(" + outName + "+out_i*INNER_v+i0),(__ubuf__ uint8_t*)ub_buf,1,static_cast<uint32_t>(cur_i*" + I(outEB) + ")," + l2StoreModeToEnum(l2S) + ",0,0);");
  } else {
    cb.line("asc_copy_ub2gm_align((__gm__ uint8_t*)(" + outName + "+out_i*R_v*INNER_v+i0),(__ubuf__ uint8_t*)ub_buf,static_cast<uint32_t>(R_v),static_cast<uint32_t>(cur_i*" + I(outEB) + ")," + l2StoreModeToEnum(l2S) + ",static_cast<uint64_t>(INNER_v)*" + I(outEB) + ",static_cast<uint32_t>(CHUNK_I*" + I(outEB) + "));");
  }
  cb.line("asc_sync_notify(PIPE_MTE3,PIPE_MTE2,static_cast<event_t>(slot));");
  cb.close();
  cb.line("asc_sync_wait(PIPE_MTE3,PIPE_MTE2,static_cast<event_t>(0)); asc_sync_wait(PIPE_MTE3,PIPE_MTE2,static_cast<event_t>(1));");
  cb.close(); cb.open("else if (R_v <= 16 && " + std::string(inEB == outEB ? "1" : "0") + ")");
  cb.line("asc_sync_notify(PIPE_MTE3,PIPE_MTE2,static_cast<event_t>(0));");
  cb.open("for (int64_t tile=bid; tile<total_tiles; tile+=grid)");
  cb.line("int64_t out_i=tile/n_i, i0=(tile%n_i)*CHUNK_I; int32_t cur_i=static_cast<int32_t>((INNER_v-i0<CHUNK_I)?(INNER_v-i0):CHUNK_I);");
  cb.line("asc_sync_wait(PIPE_MTE3,PIPE_MTE2,static_cast<event_t>(0));");
  cb.line("asc_copy_gm2ub_align((__ubuf__ uint8_t*)ub_in0,(__gm__ uint8_t*)(" + inName + "+out_i*R_v*INNER_v+i0),static_cast<uint32_t>(R_v),static_cast<uint32_t>(cur_i*" + I(inEB) + "),0,0,false,asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,static_cast<uint64_t>(INNER_v)*" + I(inEB) + ",static_cast<uint32_t>(CHUNK_I*" + I(inEB) + "));");
  cb.line("asc_sync_notify(PIPE_MTE2,PIPE_V,static_cast<event_t>(0)); asc_sync_wait(PIPE_MTE2,PIPE_V,static_cast<event_t>(0));");
  cb.line("asc_vf_call<" + resVf + ">(ub_in0,static_cast<int32_t>(R_v),cur_i);");
  cb.line("asc_sync_notify(PIPE_V,PIPE_MTE3,static_cast<event_t>(0)); asc_sync_wait(PIPE_V,PIPE_MTE3,static_cast<event_t>(0));");
  if (isLse) {
    cb.line("asc_copy_ub2gm_align((__gm__ uint8_t*)(" + outName + "+out_i*INNER_v+i0),(__ubuf__ uint8_t*)ub_in0,1,static_cast<uint32_t>(cur_i*" + I(outEB) + ")," + l2StoreModeToEnum(l2S) + ",0,0);");
  } else {
    cb.line("asc_copy_ub2gm_align((__gm__ uint8_t*)(" + outName + "+out_i*R_v*INNER_v+i0),(__ubuf__ uint8_t*)ub_in0,static_cast<uint32_t>(R_v),static_cast<uint32_t>(cur_i*" + I(outEB) + ")," + l2StoreModeToEnum(l2S) + ",static_cast<uint64_t>(INNER_v)*" + I(outEB) + ",static_cast<uint32_t>(CHUNK_I*" + I(outEB) + "));");
  }
  cb.line("asc_sync_notify(PIPE_MTE3,PIPE_MTE2,static_cast<event_t>(0));");
  cb.close();
  cb.line("asc_sync_wait(PIPE_MTE3,PIPE_MTE2,static_cast<event_t>(0));");
  cb.close(); cb.open("else");
  cb.line("asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(0)); asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(1));");
  cb.line("asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(2)); asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(3)); int64_t mstep=0;");
  cb.open("for (int64_t tile=bid; tile<total_tiles; tile+=grid)");
  cb.line("int64_t out_i=tile/n_i, i0=(tile%n_i)*CHUNK_I; int32_t cur_i=static_cast<int32_t>((INNER_v-i0<CHUNK_I)?(INNER_v-i0):CHUNK_I);");
  cb.open("for (int64_t r0=0; r0<R_v; r0+=B_R, ++mstep)");
  cb.line("int32_t slot=static_cast<int32_t>(mstep&1), cur_r=static_cast<int32_t>((R_v-r0<B_R)?(R_v-r0):B_R); __ubuf__ " + inTy + "* ub_in=slot?ub_in1:ub_in0;");
  cb.line("asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(slot));");
  cb.line("asc_copy_gm2ub_align((__ubuf__ uint8_t*)ub_in,(__gm__ uint8_t*)(" + inName + "+(out_i*R_v+r0)*INNER_v+i0),static_cast<uint32_t>(cur_r),static_cast<uint32_t>(cur_i*" + I(inEB) + "),0,0,false,asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,static_cast<uint64_t>(INNER_v)*" + I(inEB) + ",static_cast<uint32_t>(CHUNK_I*" + I(inEB) + "));");
  cb.line("asc_sync_notify(PIPE_MTE2,PIPE_V,static_cast<event_t>(slot)); asc_sync_wait(PIPE_MTE2,PIPE_V,static_cast<event_t>(slot));");
  cb.line("asc_vf_call<" + maxVf + ">(ub_in,ub_max,cur_r,cur_i,(r0==0)?1:0); asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(slot));");
  cb.close();
  if (isLse) cb.line("asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(2));");
  cb.open("for (int64_t r0=0; r0<R_v; r0+=B_R, ++mstep)");
  cb.line("int32_t slot=static_cast<int32_t>(mstep&1), cur_r=static_cast<int32_t>((R_v-r0<B_R)?(R_v-r0):B_R); __ubuf__ " + inTy + "* ub_in=slot?ub_in1:ub_in0;");
  cb.line("asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(slot));");
  cb.line("asc_copy_gm2ub_align((__ubuf__ uint8_t*)ub_in,(__gm__ uint8_t*)(" + inName + "+(out_i*R_v+r0)*INNER_v+i0),static_cast<uint32_t>(cur_r),static_cast<uint32_t>(cur_i*" + I(inEB) + "),0,0,false,asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,static_cast<uint64_t>(INNER_v)*" + I(inEB) + ",static_cast<uint32_t>(CHUNK_I*" + I(inEB) + "));");
  cb.line("asc_sync_notify(PIPE_MTE2,PIPE_V,static_cast<event_t>(slot)); asc_sync_wait(PIPE_MTE2,PIPE_V,static_cast<event_t>(slot));");
  cb.line("asc_vf_call<" + sumVf + ">(ub_in,ub_max,ub_sum,cur_r,cur_i,(r0==0)?1:0,(r0+B_R>=R_v)?1:0); asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(slot));");
  cb.close();
  if (isLse) {
    if (outTy != "float") cb.line("asc_vf_call<" + normVf + ">(ub_out0,ub_sum,cur_i);");
    cb.line("asc_sync_notify(PIPE_V,PIPE_MTE3,static_cast<event_t>(2)); asc_sync_wait(PIPE_V,PIPE_MTE3,static_cast<event_t>(2));");
    cb.line("asc_copy_ub2gm_align((__gm__ uint8_t*)(" + outName + "+out_i*INNER_v+i0),(__ubuf__ uint8_t*)" + std::string(outTy == "float" ? "ub_sum" : "ub_out0") + ",1,static_cast<uint32_t>(cur_i*" + I(outEB) + ")," + l2StoreModeToEnum(l2S) + ",0,0);");
    cb.line("asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(2));");
  } else {
  cb.open("for (int64_t r0=0; r0<R_v; r0+=B_R, ++mstep)");
  cb.line("int32_t slot=static_cast<int32_t>(mstep&1), cur_r=static_cast<int32_t>((R_v-r0<B_R)?(R_v-r0):B_R); __ubuf__ " + inTy + "* ub_in=slot?ub_in1:ub_in0; __ubuf__ " + outTy + "* ub_out=slot?ub_out1:ub_out0;");
  cb.line("asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(slot));");
  cb.line("asc_copy_gm2ub_align((__ubuf__ uint8_t*)ub_in,(__gm__ uint8_t*)(" + inName + "+(out_i*R_v+r0)*INNER_v+i0),static_cast<uint32_t>(cur_r),static_cast<uint32_t>(cur_i*" + I(inEB) + "),0,0,false,asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,static_cast<uint64_t>(INNER_v)*" + I(inEB) + ",static_cast<uint32_t>(CHUNK_I*" + I(inEB) + "));");
  cb.line("asc_sync_notify(PIPE_MTE2,PIPE_V,static_cast<event_t>(slot)); asc_sync_wait(PIPE_MTE2,PIPE_V,static_cast<event_t>(slot)); asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(2+slot));");
  cb.line("asc_vf_call<" + normVf + ">(ub_out,ub_in,ub_max,ub_sum,cur_r,cur_i);");
  cb.line("asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(slot)); asc_sync_notify(PIPE_V,PIPE_MTE3,static_cast<event_t>(2+slot)); asc_sync_wait(PIPE_V,PIPE_MTE3,static_cast<event_t>(2+slot));");
  cb.line("asc_copy_ub2gm_align((__gm__ uint8_t*)(" + outName + "+(out_i*R_v+r0)*INNER_v+i0),(__ubuf__ uint8_t*)ub_out,static_cast<uint32_t>(cur_r),static_cast<uint32_t>(cur_i*" + I(outEB) + ")," + l2StoreModeToEnum(l2S) + ",static_cast<uint64_t>(INNER_v)*" + I(outEB) + ",static_cast<uint32_t>(CHUNK_I*" + I(outEB) + "));");
  cb.line("asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(2+slot));");
  cb.close();
  }
  cb.close();
  cb.line("asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(0)); asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(1)); asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(2)); asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(3));");
  cb.close(); cb.close();

  JsonObj feat; feat.str("vector_mode", "simd").boolean("log_softmax", isLog).boolean("mid_logsumexp", isLse).i64("used_ub_bytes", ubUsed).i64("chunk_i", CHUNK_I);
  return finishVec(cb, fnName, "simd", "stream_softmax_mid", 2, CHUNK_I, 0, 1, ubUsed, kUbSimdCeilingBytes, 0, 0, 64, l2S,
                   isLse ? "logsumexp" : "softmax", "asc950_simd_stream_softmax_mid", "emit_simd_stream_softmax_mid_db",
                   "emitted zero-copy double-buffered 248 KiB SimdVF 3D middle-axis " + std::string(isLse ? "logsumexp" : (isLog ? "log_softmax" : "softmax")), feat.finish());
}

// Single-Dispatch Fused 2D/ND GroupNorm Emitter (`[N, G*CPG]`, 240 KiB SimdVF for FP32 / 192 KiB SimtVF fallback).
EmitterResult emitGroupNorm2dKernel(func::FuncOp fn, DictionaryAttr sched, DictionaryAttr vplan) {
  std::string fnName = sanitizeIdent(fn.getSymName());
  int64_t l2S = (sched && sched.getAs<IntegerAttr>("l2_store_mode")) ? sched.getAs<IntegerAttr>("l2_store_mode").getInt() : 4;
  bool hasW = vplan && vplan.getAs<BoolAttr>("norm_has_weight") && vplan.getAs<BoolAttr>("norm_has_weight").getValue();
  bool hasB = vplan && vplan.getAs<BoolAttr>("norm_has_bias") && vplan.getAs<BoolAttr>("norm_has_bias").getValue();
  llvm::SmallVector<std::pair<BlockArgument, std::string>> allParams;
  llvm::DenseMap<Value, std::string> argName, bufType;
  int sIdx = 0;
  collectRawParams(fn, allParams, argName, bufType, sIdx);
  std::string inTy = "float", wTy = "float", bTy = "float", outTy = "float";
  int64_t elemB = 4, wEB = 4, bEB = 4;
  int bCount = 0;
  llvm::SmallVector<std::string> scalNames;
  for (const auto &p : allParams) {
    if (isa<MemRefType>(p.first.getType())) {
      std::string bt = bufType[p.first];
      int64_t eb = mlirElemBytes(p.first.getType());
      if (bCount == 0) { inTy = bt; elemB = eb; }
      else if (bCount == 1) { wTy = bt; wEB = eb; }
      else if (bCount == 2) { bTy = bt; bEB = eb; }
      else { outTy = bt; }
      ++bCount;
    } else scalNames.push_back(p.second);
  }
  std::string nRowsVar = scalNames.size() >= 1 ? scalNames[0] : "1";
  std::string gVar = scalNames.size() >= 2 ? scalNames[1] : "1";
  std::string cpgVar = scalNames.size() >= 3 ? scalNames[2] : "1";
  std::string epsVar = scalNames.size() >= 4 ? scalNames[3] : "1e-5f";
  bool useSimd = (inTy == "float" && outTy == "float" && wTy == "float" && bTy == "float");

  if (useSimd) {
    int64_t ubBudget = 245760;
    AscCodeBuilder cb;
    cb.line("// Generated by Tenon MLIR 18.1.8 Ascend 950DT (dav-3510) AscVectorEmitter [group_norm_2d SimdVF 240 KiB]");
    cb.line("#include \"c_api/asc_simd.h\"\n");

    std::string vfName = fnName + "_vf";
    cb.open("__simd_vf__ inline void " + vfName + "(__ubuf__ float* ub_in, __ubuf__ float* ub_out, __ubuf__ float* ub_w, __ubuf__ float* ub_b, __ubuf__ float* ub_tmp, int32_t cur_rows, int32_t G_v, int32_t CPG_v, float eps)");
    cb.line("(void)ub_w; (void)ub_b; uint32_t c64=64u, c8=8u, c4=4u, c2=2u, c1=1u;");
    cb.line("vector_bool m64=asc_update_mask_b32(c64), m8=asc_update_mask_b32(c8), m4=asc_update_mask_b32(c4), m2=asc_update_mask_b32(c2), m1=asc_update_mask_b32(c1);");
    cb.line("vector_float vone=asc_duplicate_scalar(1.0f, m64), vz=asc_duplicate_scalar(0.0f, m64); (void)m2;");
    cb.line("int32_t C_v=G_v*CPG_v; float inv_cpg=1.0f/static_cast<float>(CPG_v);");
    cb.open("if (CPG_v == 16 && (G_v & 3) == 0)");
    cb.open("for (int32_t r=0; r<cur_rows; ++r)");
    cb.line("__ubuf__ float *ri=ub_in+r*C_v, *ro=ub_out+r*C_v;");
    cb.open("for (int32_t g=0; g<G_v; g+=4)");
    cb.line("int32_t off=g*16; vector_float vx=asc_loadalign(ri+off), d8, s4, mu4, mu8, d0;");
    cb.line("d8=asc_reduce_sum_datablock(vx, m64); s4=asc_pair_reduce_sum(d8, m8); mu4=asc_mul_scalar(s4, inv_cpg, m4);");
    cb.line("asc_intlv(mu8, d0, mu4, mu4); asc_storealign(ub_tmp, mu8, m8); asc_mem_bar(VST_VLD);");
    cb.line("vector_float vd=asc_sub(vx, asc_loadalign_brc_elem2datablock(ub_tmp), m64);");
    cb.line("d8=asc_reduce_sum_datablock(asc_mul(vd, vd, m64), m64); s4=asc_pair_reduce_sum(d8, m8);");
    cb.line("mu4=asc_add_scalar(asc_mul_scalar(s4, inv_cpg, m4), eps, m4); asc_sqrt(mu4, mu4, m4); mu4=asc_div(vone, mu4, m4);");
    cb.line("asc_intlv(mu8, d0, mu4, mu4); asc_storealign(ub_tmp, mu8, m8); asc_mem_bar(VST_VLD);");
    cb.line("vector_float vo=asc_mul(vd, asc_loadalign_brc_elem2datablock(ub_tmp), m64);");
    if (hasW) cb.line("vo=asc_mul(vo, asc_loadalign(ub_w+off), m64);");
    if (hasB) cb.line("vo=asc_add(vo, asc_loadalign(ub_b+off), m64);");
    cb.line("asc_storealign(ro+off, vo, m64);");
    cb.close(); cb.close();
    cb.close(); cb.open("else if (CPG_v == 32 && (G_v & 1) == 0)");
    cb.open("for (int32_t r=0; r<cur_rows; ++r)");
    cb.line("__ubuf__ float *ri=ub_in+r*C_v, *ro=ub_out+r*C_v;");
    cb.open("for (int32_t g=0; g<G_v; g+=2)");
    cb.line("int32_t off=g*32; vector_float vx=asc_loadalign(ri+off), d8, s4, s2, mu2, mu4, mu8, d0;");
    cb.line("d8=asc_reduce_sum_datablock(vx, m64); s4=asc_pair_reduce_sum(d8, m8); s2=asc_pair_reduce_sum(s4, m4); mu2=asc_mul_scalar(s2, inv_cpg, m2);");
    cb.line("asc_intlv(mu4, d0, mu2, mu2); asc_intlv(mu8, d0, mu4, mu4); asc_storealign(ub_tmp, mu8, m8); asc_mem_bar(VST_VLD);");
    cb.line("vector_float vd=asc_sub(vx, asc_loadalign_brc_elem2datablock(ub_tmp), m64);");
    cb.line("d8=asc_reduce_sum_datablock(asc_mul(vd, vd, m64), m64); s4=asc_pair_reduce_sum(d8, m8); s2=asc_pair_reduce_sum(s4, m4);");
    cb.line("mu2=asc_add_scalar(asc_mul_scalar(s2, inv_cpg, m2), eps, m2); asc_sqrt(mu2, mu2, m2); mu2=asc_div(vone, mu2, m2);");
    cb.line("asc_intlv(mu4, d0, mu2, mu2); asc_intlv(mu8, d0, mu4, mu4); asc_storealign(ub_tmp, mu8, m8); asc_mem_bar(VST_VLD);");
    cb.line("vector_float vo=asc_mul(vd, asc_loadalign_brc_elem2datablock(ub_tmp), m64);");
    if (hasW) cb.line("vo=asc_mul(vo, asc_loadalign(ub_w+off), m64);");
    if (hasB) cb.line("vo=asc_add(vo, asc_loadalign(ub_b+off), m64);");
    cb.line("asc_storealign(ro+off, vo, m64);");
    cb.close(); cb.close();
    cb.close(); cb.open("else if ((CPG_v & 63) == 0)");
    cb.open("for (int32_t r=0; r<cur_rows; ++r)");
    cb.open("for (int32_t g=0; g<G_v; ++g)");
    cb.line("int32_t woff=g*CPG_v; __ubuf__ float *ri=ub_in+r*C_v+woff, *ro=ub_out+r*C_v+woff;");
    cb.line("vector_float vs=vz;");
    cb.line("for (int32_t i=0; i<CPG_v; i+=64) asc_add(vs, vs, asc_loadalign(ri+i), m64);");
    cb.line("asc_storealign(ub_tmp, asc_mul_scalar(asc_reduce_sum(vs, m64), inv_cpg, m1), m1); asc_mem_bar(VST_VLD);");
    cb.line("vector_float vmu=asc_loadalign_brc_elem(ub_tmp); vs=vz;");
    cb.line("for (int32_t i=0; i<CPG_v; i+=64) { vector_float vd=asc_sub(asc_loadalign(ri+i), vmu, m64); vs=asc_fma(vd, vd, vs, m64); }");
    cb.line("vector_float vv=asc_add_scalar(asc_mul_scalar(asc_reduce_sum(vs, m64), inv_cpg, m1), eps, m1); asc_sqrt(vv, vv, m1); vv=asc_div(vone, vv, m1);");
    cb.line("asc_storealign(ub_tmp+8, vv, m1); asc_mem_bar(VST_VLD); vector_float vinvs=asc_loadalign_brc_elem(ub_tmp+8);");
    cb.open("for (int32_t i=0; i<CPG_v; i+=64)");
    cb.line("vector_float vo=asc_mul(asc_sub(asc_loadalign(ri+i), vmu, m64), vinvs, m64);");
    if (hasW) cb.line("vo=asc_mul(vo, asc_loadalign(ub_w+woff+i), m64);");
    if (hasB) cb.line("vo=asc_add(vo, asc_loadalign(ub_b+woff+i), m64);");
    cb.line("asc_storealign(ro+i, vo, m64);");
    cb.close(); cb.close(); cb.close();
    cb.close(); cb.open("else");
    cb.open("for (int32_t r=0; r<cur_rows; ++r)");
    cb.open("for (int32_t g=0; g<G_v; ++g)");
    cb.line("int32_t woff=g*CPG_v; __ubuf__ float *ri=ub_in+r*C_v+woff, *ro=ub_out+r*C_v+woff;");
    cb.line("vector_float vs=vz;");
    cb.open("for (int32_t i=0; i<CPG_v; i+=64)");
    cb.line("uint32_t rem=static_cast<uint32_t>((CPG_v-i)<64?(CPG_v-i):64); vector_bool mk=asc_update_mask_b32(rem);");
    cb.line("vector_float vx=asc_loadalign(ri+i); if (rem<64u) vx=asc_select(vx, vz, mk); asc_add(vs, vs, vx, m64);");
    cb.close();
    cb.line("asc_storealign(ub_tmp, asc_mul_scalar(asc_reduce_sum(vs, m64), inv_cpg, m1), m1); asc_mem_bar(VST_VLD);");
    cb.line("vector_float vmu=asc_loadalign_brc_elem(ub_tmp); vs=vz;");
    cb.open("for (int32_t i=0; i<CPG_v; i+=64)");
    cb.line("uint32_t rem=static_cast<uint32_t>((CPG_v-i)<64?(CPG_v-i):64); vector_bool mk=asc_update_mask_b32(rem);");
    cb.line("vector_float vd=asc_sub(asc_loadalign(ri+i), vmu, m64); if (rem<64u) vd=asc_select(vd, vz, mk); vs=asc_fma(vd, vd, vs, m64);");
    cb.close();
    cb.line("vector_float vv=asc_add_scalar(asc_mul_scalar(asc_reduce_sum(vs, m64), inv_cpg, m1), eps, m1); asc_sqrt(vv, vv, m1); vv=asc_div(vone, vv, m1);");
    cb.line("asc_storealign(ub_tmp+8, vv, m1); asc_mem_bar(VST_VLD); vector_float vinvs=asc_loadalign_brc_elem(ub_tmp+8);");
    cb.open("for (int32_t i=0; i<CPG_v; i+=64)");
    cb.line("uint32_t rem=static_cast<uint32_t>((CPG_v-i)<64?(CPG_v-i):64); vector_bool mk=asc_update_mask_b32(rem);");
    cb.line("vector_float vo=asc_mul(asc_sub(asc_loadalign(ri+i), vmu, mk), vinvs, mk);");
    if (hasW) cb.line("vo=asc_mul(vo, asc_loadalign(ub_w+woff+i), mk);");
    if (hasB) cb.line("vo=asc_add(vo, asc_loadalign(ub_b+woff+i), mk);");
    cb.line("asc_storealign(ro+i, vo, mk);");
    cb.close(); cb.close(); cb.close();
    cb.close(); cb.close(); cb.line();

    cb.open(buildRawEntrySig(fnName, allParams));
    cb.line("asc_init(); int32_t N_rows=" + nRowsVar + ", G_v=" + gVar + ", CPG_v=" + cpgVar + ", C_v=G_v*CPG_v;");
    cb.line("int32_t row_bytes=C_v*4, wb_bytes=((C_v*4+511)&~511);");
    int32_t wbCnt = (hasW ? 1 : 0) + (hasB ? 1 : 0);
    cb.line("int32_t rem_ub=" + I(ubBudget - 512) + "-" + I(wbCnt) + "*wb_bytes, rows_t=((rem_ub/4)&~511)/row_bytes; if (rows_t<1) rows_t=1; if (rows_t>16) rows_t=16;");
    cb.line("int32_t slotB=((rows_t*row_bytes+511)&~511);");
    cb.line("__ubuf__ float *ub_in0=(__ubuf__ float*)0, *ub_in1=(__ubuf__ float*)(uintptr_t)slotB;");
    cb.line("__ubuf__ float *ub_out0=(__ubuf__ float*)(uintptr_t)(2*slotB), *ub_out1=(__ubuf__ float*)(uintptr_t)(3*slotB);");
    cb.line("uintptr_t wb_off=" + I(ubBudget - 512) + "-" + I(wbCnt) + "*wb_bytes;");
    cb.line(std::string("__ubuf__ float* ub_w=") + (hasW ? "(__ubuf__ float*)(wb_off);" : "(__ubuf__ float*)0;"));
    cb.line(std::string("__ubuf__ float* ub_b=") + (hasB ? ("(__ubuf__ float*)(wb_off+" + std::string(hasW ? "wb_bytes" : "0") + ");") : "(__ubuf__ float*)0;"));
    cb.line("__ubuf__ float* ub_tmp=(__ubuf__ float*)" + I(ubBudget - 512) + ";");
    if (hasW) cb.line("asc_copy_gm2ub_align((__ubuf__ uint8_t*)ub_w,(__gm__ uint8_t*)buf_1,1,static_cast<uint32_t>(C_v*4),0,0,false,asc_load_l2_cache_mode::NORMAL_PERSISTENT,0,0);");
    if (hasB) cb.line("asc_copy_gm2ub_align((__ubuf__ uint8_t*)ub_b,(__gm__ uint8_t*)buf_2,1,static_cast<uint32_t>(C_v*4),0,0,false,asc_load_l2_cache_mode::NORMAL_PERSISTENT,0,0);");
    if (hasW || hasB) cb.line("asc_sync_notify(PIPE_MTE2,PIPE_V,static_cast<event_t>(3)); asc_sync_wait(PIPE_MTE2,PIPE_V,static_cast<event_t>(3));");
    cb.line("int32_t bid=static_cast<int32_t>(block_idx), grid=static_cast<int32_t>(block_num);");
    cb.line("int32_t base_r=N_rows/grid, rem_r=N_rows%grid, r_beg=bid*base_r+(bid<rem_r?bid:rem_r), r_end=r_beg+base_r+(bid<rem_r?1:0), step=0;");
    cb.line("asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(0)); asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(1)); asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(0)); asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(1));");
    cb.open("for (int32_t r0=r_beg; r0<r_end; r0+=rows_t, ++step)");
    cb.line("int32_t s=step&1, cur_r=(r_end-r0<rows_t)?(r_end-r0):rows_t; __ubuf__ float *ub_in=s?ub_in1:ub_in0, *ub_out=s?ub_out1:ub_out0;");
    cb.line("int64_t row_gm_off=static_cast<int64_t>(r0)*C_v;");
    cb.line("asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(s));");
    cb.line("asc_copy_gm2ub_align((__ubuf__ uint8_t*)ub_in,(__gm__ uint8_t*)(buf_0+row_gm_off),1,static_cast<uint32_t>(cur_r*row_bytes),0,0,false,asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,0,0);");
    cb.line("asc_sync_notify(PIPE_MTE2,PIPE_V,static_cast<event_t>(s)); asc_sync_wait(PIPE_MTE2,PIPE_V,static_cast<event_t>(s)); asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(s));");
    cb.line("asc_vf_call<" + vfName + ">(ub_in,ub_out,ub_w,ub_b,ub_tmp,cur_r,G_v,CPG_v,static_cast<float>(" + epsVar + "));");
    cb.line("asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(s)); asc_sync_notify(PIPE_V,PIPE_MTE3,static_cast<event_t>(s)); asc_sync_wait(PIPE_V,PIPE_MTE3,static_cast<event_t>(s));");
    cb.line("asc_copy_ub2gm_align((__gm__ uint8_t*)(buf_3+row_gm_off),(__ubuf__ uint8_t*)ub_out,1,static_cast<uint32_t>(cur_r*row_bytes)," + l2StoreModeToEnum(l2S) + ",0,0);");
    cb.line("asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(s));");
    cb.close();
    cb.line("asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(0)); asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(1)); asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(0)); asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(1));");
    cb.close();

    JsonObj feat; feat.str("vector_mode", "simd").i64("used_ub_bytes", ubBudget).i64("dyn_ubuf_size", 0);
    return finishVec(cb, fnName, "simd", "group_norm_2d", 2, 0, 0, 1, ubBudget, kUbSimdCeilingBytes, 0, 0, 64, l2S,
                     "group_norm", "asc950_simd_group_norm_2d", "emit_simd_group_norm_2d_db",
                     "emitted single-dispatch double-buffered 240 KiB SimdVF fused GroupNorm kernel", feat.finish());
  }

  int64_t simtT = 256, ubBudget = 196608;

  AscCodeBuilder cb;
  cb.line("// Generated by Tenon MLIR 18.1.8 Ascend 950DT (dav-3510) AscVectorEmitter [group_norm_2d SimtVF]");
  cb.line("#include \"c_api/asc_simd.h\"\n#include \"simt_api/asc_simt.h\"");
  if (inTy == "bfloat16_t" || wTy == "bfloat16_t" || bTy == "bfloat16_t" || outTy == "bfloat16_t") cb.line("#include \"simt_api/asc_bf16.h\"");
  if (inTy == "half" || wTy == "half" || bTy == "half" || outTy == "half") cb.line("#include \"simt_api/asc_fp16.h\"");
  cb.line();

  std::string vfName = fnName + "_vf";
  cb.open("__simt_vf__ __launch_bounds__(256) inline void " + vfName + "(__ubuf__ " + inTy + "* ub_in, __ubuf__ " + outTy + "* ub_out, __ubuf__ " + wTy + "* ub_w, __ubuf__ " + bTy + "* ub_b, int32_t cur_rows, int32_t G_v, int32_t CPG_v, float eps)");
  cb.line("(void)ub_w; (void)ub_b; int32_t tid=static_cast<int32_t>(threadIdx.x), total_g=cur_rows*G_v, C_v=G_v*CPG_v; float inv_cpg=1.0f/static_cast<float>(CPG_v);");
  cb.open("for (int32_t rg=tid; rg<total_g; rg+=256)");
  cb.line("int32_t r=rg/G_v, g=rg-r*G_v, base=r*C_v+g*CPG_v, woff=g*CPG_v; float s1=0.0f;");
  cb.line("for (int32_t i=0; i<CPG_v; ++i) s1+=static_cast<float>(ub_in[base+i]);");
  cb.line("float mu=s1*inv_cpg, s2=0.0f;");
  cb.line("for (int32_t i=0; i<CPG_v; ++i) { float d=static_cast<float>(ub_in[base+i])-mu; s2+=d*d; }");
  cb.line("float invs=rsqrtf(s2*inv_cpg+eps);");
  cb.open("for (int32_t i=0; i<CPG_v; ++i)");
  std::string normExpr = "(static_cast<float>(ub_in[base+i])-mu)*invs";
  if (hasW) normExpr = "(" + normExpr + "*static_cast<float>(ub_w[woff+i]))";
  if (hasB) normExpr = "(" + normExpr + "+static_cast<float>(ub_b[woff+i]))";
  cb.line("ub_out[base+i]=static_cast<" + outTy + ">(" + normExpr + ");");
  cb.close(); cb.close(); cb.close(); cb.line();

  cb.open(buildRawEntrySig(fnName, allParams));
  cb.line("asc_init(); int32_t N_rows=" + nRowsVar + ", G_v=" + gVar + ", CPG_v=" + cpgVar + ", C_v=G_v*CPG_v;");
  cb.line("int32_t row_bytes=C_v*" + I(elemB) + ", wb_bytes=((C_v*" + I(std::max(wEB, bEB)) + "+511)&~511);");
  int32_t wbCnt = (hasW ? 1 : 0) + (hasB ? 1 : 0);
  cb.line("int32_t rem_ub=" + I(ubBudget) + "-" + I(wbCnt) + "*wb_bytes, rows_t=rem_ub/(4*row_bytes); if (rows_t<1) rows_t=1; if (rows_t>16) rows_t=16;");
  cb.line("int32_t slotB=((rows_t*row_bytes+511)&~511);");
  cb.line("__ubuf__ " + inTy + " *ub_in0=(__ubuf__ " + inTy + "*)0, *ub_in1=(__ubuf__ " + inTy + "*)(uintptr_t)slotB;");
  cb.line("__ubuf__ " + outTy + " *ub_out0=(__ubuf__ " + outTy + "*)(uintptr_t)(2*slotB), *ub_out1=(__ubuf__ " + outTy + "*)(uintptr_t)(3*slotB);");
  cb.line("uintptr_t wb_off=" + I(ubBudget) + "-" + I(wbCnt) + "*wb_bytes;");
  cb.line("__ubuf__ " + wTy + "* ub_w=" + (hasW ? "(__ubuf__ " + wTy + "*)(wb_off);" : "(__ubuf__ " + wTy + "*)0;"));
  cb.line("__ubuf__ " + bTy + "* ub_b=" + (hasB ? ("(__ubuf__ " + bTy + "*)(wb_off+" + std::string(hasW ? "wb_bytes" : "0") + ");") : ("(__ubuf__ " + bTy + "*)0;")));
  if (hasW) cb.line("asc_copy_gm2ub_align((__ubuf__ uint8_t*)ub_w,(__gm__ uint8_t*)buf_1,1,static_cast<uint32_t>(C_v*" + I(wEB) + "),0,0,false,asc_load_l2_cache_mode::NORMAL_PERSISTENT,0,0);");
  if (hasB) cb.line("asc_copy_gm2ub_align((__ubuf__ uint8_t*)ub_b,(__gm__ uint8_t*)buf_2,1,static_cast<uint32_t>(C_v*" + I(bEB) + "),0,0,false,asc_load_l2_cache_mode::NORMAL_PERSISTENT,0,0);");
  if (hasW || hasB) cb.line("asc_sync_notify(PIPE_MTE2,PIPE_V,static_cast<event_t>(3)); asc_sync_wait(PIPE_MTE2,PIPE_V,static_cast<event_t>(3));");
  cb.line("int32_t bid=static_cast<int32_t>(block_idx), grid=static_cast<int32_t>(block_num);");
  cb.line("int32_t base_r=N_rows/grid, rem_r=N_rows%grid, r_beg=bid*base_r+(bid<rem_r?bid:rem_r), r_end=r_beg+base_r+(bid<rem_r?1:0), step=0;");
  cb.line("asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(0)); asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(1)); asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(0)); asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(1));");
  cb.open("for (int32_t r0=r_beg; r0<r_end; r0+=rows_t, ++step)");
  cb.line("int32_t s=step&1, cur_r=(r_end-r0<rows_t)?(r_end-r0):rows_t; __ubuf__ " + inTy + "* ub_in=s?ub_in1:ub_in0; __ubuf__ " + outTy + "* ub_out=s?ub_out1:ub_out0;");
  cb.line("asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(s));");
  cb.line("asc_copy_gm2ub_align((__ubuf__ uint8_t*)ub_in,(__gm__ uint8_t*)(buf_0+static_cast<int64_t>(r0)*C_v),1,static_cast<uint32_t>(cur_r*row_bytes),0,0,false,asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,0,0);");
  cb.line("asc_sync_notify(PIPE_MTE2,PIPE_V,static_cast<event_t>(s)); asc_sync_wait(PIPE_MTE2,PIPE_V,static_cast<event_t>(s)); asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(s));");
  cb.line("asc_vf_call<" + vfName + ">(cce::dim3(256),ub_in,ub_out,ub_w,ub_b,cur_r,G_v,CPG_v,static_cast<float>(" + epsVar + "));");
  cb.line("asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(s)); asc_sync_notify(PIPE_V,PIPE_MTE3,static_cast<event_t>(s)); asc_sync_wait(PIPE_V,PIPE_MTE3,static_cast<event_t>(s));");
  cb.line("asc_copy_ub2gm_align((__gm__ uint8_t*)(buf_3+static_cast<int64_t>(r0)*C_v),(__ubuf__ uint8_t*)ub_out,1,static_cast<uint32_t>(cur_r*row_bytes)," + l2StoreModeToEnum(l2S) + ",0,0);");
  cb.line("asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(s));");
  cb.close();
  cb.line("asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(0)); asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(1)); asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(0)); asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(1));");
  cb.close();

  JsonObj feat; feat.str("vector_mode", "simt").i64("used_ub_bytes", ubBudget).i64("dyn_ubuf_size", ubBudget).i64("simt_threads", simtT);
  return finishVec(cb, fnName, "simt", "group_norm_2d", 2, 0, 0, 1, ubBudget, kUbSimtCeilingBytes, ubBudget, simtT, 1, l2S,
                   "group_norm", "asc950_simt_group_norm_2d", "emit_simt_group_norm_2d_db",
                   "emitted single-dispatch double-buffered 192 KiB SimtVF fused GroupNorm kernel", feat.finish());
}

// Batched SimdVF Stride-2 Width Phase-Interleave Emitter (`asc_intlv`, 248 KiB DB, zero strided PyTorch copies).
EmitterResult emitInterleave2WKernel(func::FuncOp fn, DictionaryAttr sched) {
  std::string fnName = sanitizeIdent(fn.getSymName());
  int64_t l2S = (sched && sched.getAs<IntegerAttr>("l2_store_mode")) ? sched.getAs<IntegerAttr>("l2_store_mode").getInt() : 4;
  llvm::SmallVector<std::pair<BlockArgument, std::string>> allParams;
  llvm::DenseMap<Value, std::string> argName, bufType;
  int sIdx = 0;
  collectRawParams(fn, allParams, argName, bufType, sIdx);
  std::string elemTy = "float";
  int64_t elemB = 4;
  llvm::SmallVector<std::string> scals;
  for (const auto &p : allParams) {
    if (isa<MemRefType>(p.first.getType())) { elemTy = bufType[p.first]; elemB = mlirElemBytes(p.first.getType()); }
    else scals.push_back(p.second);
  }
  constexpr int64_t B_H = 16, CHUNK_E = 256, CHUNK_O = 512;
  int64_t eSlotB = alignUpBytes(B_H * CHUNK_E * elemB, 512);   // 16 KiB
  int64_t oSlotB = alignUpBytes(B_H * CHUNK_O * elemB, 512);   // 32 KiB
  int64_t ubUsed = 4 * eSlotB + 2 * oSlotB;                    // 128 KiB <= 248 KiB

  AscCodeBuilder cb;
  cb.line("// Generated by Tenon MLIR 18.1.8 Ascend 950DT (dav-3510) AscVectorEmitter [interleave2_w SimdVF]");
  cb.line("#include \"c_api/asc_simd.h\"\n");

  std::string vfName = fnName + "_vf";
  cb.open("__simd_vf__ inline void " + vfName + "(__ubuf__ float* ub_out, __ubuf__ float* ub_e, __ubuf__ float* ub_o, int32_t cur_h, int32_t cur_e)");
  cb.line("uint32_t c64=64u; vector_bool m64=asc_update_mask_b32(c64);");
  cb.open("for (int32_t h=0; h<cur_h; ++h)");
  cb.line("__ubuf__ float *pe=ub_e+h*" + I(CHUNK_E) + ", *po=ub_o+h*" + I(CHUNK_E) + ", *pd=ub_out+h*" + I(CHUNK_O) + ";");
  cb.open("for (int32_t i=0; i<cur_e; i+=64)");
  cb.line("vector_float ve=asc_loadalign(pe+i), vo=asc_loadalign(po+i), lo, hi;");
  cb.line("asc_intlv(lo,hi,ve,vo);");
  cb.line("asc_storealign(pd+i*2,lo,m64); asc_storealign(pd+i*2+64,hi,m64);");
  cb.close(); cb.close(); cb.close(); cb.line();

  cb.open(buildRawEntrySig(fnName, allParams));
  cb.line("asc_init(); constexpr int64_t B_H=" + I(B_H) + "LL, CHUNK_E=" + I(CHUNK_E) + "LL, CHUNK_O=" + I(CHUNK_O) + "LL;");
  cb.line("int64_t N_CO_v=" + scals[0] + ", QD_v=" + scals[1] + ", QH_v=" + scals[2] + ", QW_E_v=" + scals[3] + ", QW_O_v=" + scals[4] + ", OD_v=" + scals[5] + ", OH_v=" + scals[6] + ", OW_v=" + scals[7] + ", SD_v=" + scals[8] + ", SH_v=" + scals[9] + ", PD_v=" + scals[10] + ", PH_v=" + scals[11] + ";");
  cb.line("__ubuf__ float *ub_e0=(__ubuf__ float*)0, *ub_e1=(__ubuf__ float*)" + I(eSlotB) + ", *ub_o0=(__ubuf__ float*)" + I(2 * eSlotB) + ", *ub_o1=(__ubuf__ float*)" + I(3 * eSlotB) + ", *ub_out0=(__ubuf__ float*)" + I(4 * eSlotB) + ", *ub_out1=(__ubuf__ float*)" + I(4 * eSlotB + oSlotB) + ";");
  cb.line("int64_t n_ht=(QH_v+B_H-1)/B_H, n_ct=(QW_E_v+CHUNK_E-1)/CHUNK_E, total_tiles=N_CO_v*QD_v*n_ht*n_ct;");
  cb.line("int32_t bid=static_cast<int32_t>(block_idx), grid=static_cast<int32_t>(block_num); int64_t base_t=total_tiles/grid, rem_t=total_tiles%grid, t_beg=bid*base_t+(bid<rem_t?bid:rem_t), t_end=t_beg+base_t+(bid<rem_t?1:0), step=0;");
  cb.line("asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(0)); asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(1)); asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(0)); asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(1));");
  cb.open("for (int64_t t=t_beg; t<t_end; ++t, ++step)");
  cb.line("int32_t s=static_cast<int32_t>(step&1); int64_t ct=t%n_ct, r0=t/n_ct, ht=r0%n_ht, r1=r0/n_ht, qd=r1%QD_v, nc=r1/QD_v;");
  cb.line("int64_t qh0=ht*B_H, c0=ct*CHUNK_E; int32_t cur_h=static_cast<int32_t>((QH_v-qh0<B_H)?(QH_v-qh0):B_H), cur_e=static_cast<int32_t>((QW_E_v-c0<CHUNK_E)?(QW_E_v-c0):CHUNK_E), cur_o=(c0<QW_O_v)?static_cast<int32_t>((QW_O_v-c0<CHUNK_E)?(QW_O_v-c0):CHUNK_E):0, cur_ow=static_cast<int32_t>((OW_v-c0*2<cur_e*2)?(OW_v-c0*2):(cur_e*2));");
  cb.line("int64_t in_row0=(nc*QD_v+qd)*QH_v+qh0;");
  cb.line("int64_t out_row0=(nc*OD_v+qd*SD_v+PD_v)*OH_v+(qh0*SH_v+PH_v);");
  cb.line("int64_t gm_e_off=in_row0*QW_E_v+c0;");
  cb.line("int64_t gm_o_off=in_row0*QW_O_v+c0;");
  cb.line("int64_t gm_y_off=out_row0*OW_v+c0*2LL;");
  cb.line("__ubuf__ float *ub_e=s?ub_e1:ub_e0, *ub_o=s?ub_o1:ub_o0, *ub_out=s?ub_out1:ub_out0;");
  cb.line("asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(s));");
  cb.line("asc_copy_gm2ub_align((__ubuf__ uint8_t*)ub_e,(__gm__ uint8_t*)(buf_0+gm_e_off),static_cast<uint32_t>(cur_h),static_cast<uint32_t>(cur_e*4),0,0,false,asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,static_cast<uint64_t>(QW_E_v)*4,static_cast<uint32_t>(CHUNK_E*4));");
  cb.line("if (cur_o>0) asc_copy_gm2ub_align((__ubuf__ uint8_t*)ub_o,(__gm__ uint8_t*)(buf_1+gm_o_off),static_cast<uint32_t>(cur_h),static_cast<uint32_t>(cur_o*4),0,0,false,asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,static_cast<uint64_t>(QW_O_v)*4,static_cast<uint32_t>(CHUNK_E*4));");
  cb.line("asc_sync_notify(PIPE_MTE2,PIPE_V,static_cast<event_t>(s)); asc_sync_wait(PIPE_MTE2,PIPE_V,static_cast<event_t>(s)); asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(s));");
  cb.line("asc_vf_call<" + vfName + ">(ub_out,ub_e,ub_o,cur_h,cur_e);");
  cb.line("asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(s)); asc_sync_notify(PIPE_V,PIPE_MTE3,static_cast<event_t>(s)); asc_sync_wait(PIPE_V,PIPE_MTE3,static_cast<event_t>(s));");
  cb.line("asc_copy_ub2gm_align((__gm__ uint8_t*)(buf_2+gm_y_off),(__ubuf__ uint8_t*)ub_out,static_cast<uint32_t>(cur_h),static_cast<uint32_t>(cur_ow*4)," + l2StoreModeToEnum(l2S) + ",static_cast<uint64_t>(SH_v*OW_v)*4,static_cast<uint32_t>(CHUNK_O*4));");
  cb.line("asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(s));");
  cb.close();
  cb.line("asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(0)); asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(1)); asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(0)); asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(1));");
  cb.close();

  JsonObj feat; feat.str("vector_mode", "simd").i64("used_ub_bytes", ubUsed);
  return finishVec(cb, fnName, "simd", "interleave2_w", 2, CHUNK_E, 0, B_H, ubUsed, kUbSimdCeilingBytes, 0, 0, 64, l2S,
                   "interleave", "asc950_simd_interleave2_w", "emit_simd_interleave2_w_db",
                   "emitted batched SimdVF stride-2 phase interleave kernel (asc_intlv, 248 KiB DB)", feat.finish());
}

// Batched SimdVF Group-Wise Packed-Nibble Dequantization Emitter (uint8 -> interleaved fp16/bf16, 248 KiB DB).
EmitterResult emitGroupNibbleDequantKernel(func::FuncOp fn, DictionaryAttr sched) {
  std::string fnName = sanitizeIdent(fn.getSymName());
  int64_t l2S = (sched && sched.getAs<IntegerAttr>("l2_store_mode")) ? sched.getAs<IntegerAttr>("l2_store_mode").getInt() : 4;
  llvm::SmallVector<std::pair<BlockArgument, std::string>> allParams;
  llvm::DenseMap<Value, std::string> argName, bufType;
  int sIdx = 0;
  collectRawParams(fn, allParams, argName, bufType, sIdx);
  std::string outTy = "half";
  llvm::SmallVector<std::string> mems, scals;
  for (const auto &p : allParams) {
    if (isa<MemRefType>(p.first.getType())) {
      mems.push_back(p.second);
      if (mems.size() == 4) outTy = bufType[p.first];
    } else {
      scals.push_back(p.second);
    }
  }
  bool isF16 = (outTy == "half");
  std::string vTy16 = isF16 ? "vector_half" : "vector_bfloat16_t";
  std::string frF16 = isF16 ? "asc_float2half_rn" : "asc_float2bfloat16_rn";

  constexpr int64_t B_ROWS = 8, CHUNK_H = 2048, CHUNK_O = 4096;
  int64_t qSlotB = alignUpBytes(B_ROWS * CHUNK_H + 256, 512); // 16,896 B
  int64_t oSlotB = alignUpBytes(B_ROWS * CHUNK_O * 2, 512);   // 65,536 B
  int64_t szRawB = 2048;                                      // up to 1024 half/bf16
  int64_t szF32B = 4096;                                      // up to 1024 floats
  int64_t szPadB = 32768;                                     // up to 1024 32B-aligned groups (8 floats each)
  int64_t offQ1 = qSlotB;
  int64_t offO0 = 2 * qSlotB;
  int64_t offO1 = offO0 + oSlotB;
  int64_t offSRaw = offO1 + oSlotB;
  int64_t offZRaw = offSRaw + szRawB;
  int64_t offSF = offZRaw + szRawB;
  int64_t offZF = offSF + szF32B;
  int64_t offSPad = offZF + szF32B;
  int64_t offZPad = offSPad + szPadB;
  int64_t ubUsed = offZPad + szPadB; // 242,688 B <= 253,952 B

  AscCodeBuilder cb;
  cb.line("// Generated by Tenon MLIR 18.1.8 Ascend 950DT (dav-3510) AscVectorEmitter [group_nibble_dequant SimdVF]");
  cb.line("#include \"c_api/asc_simd.h\"");
  cb.line("#include \"simt_api/asc_fp16.h\"");
  if (!isF16) cb.line("#include \"simt_api/asc_bf16.h\"");
  if (isF16) emitF16SimdHelpers(cb);
  else emitBf16SimdHelpers(cb);
  cb.line();

  std::string ldSz = isF16 ? "phylon_load_f16" : "phylon_load_bf16";
  std::string cvtVf = fnName + "_cvt_sz_vf";
  cb.open("__simd_vf__ inline void " + cvtVf + "(__ubuf__ float* dst_s, __ubuf__ float* dst_z, __ubuf__ " + outTy + "* src_s, __ubuf__ " + outTy + "* src_z, int32_t n_el)");
  cb.line("uint32_t c64=64u; vector_bool m64=asc_update_mask_b32(c64);");
  cb.open("for (int32_t i=0; i<n_el; i+=64)");
  cb.line("asc_storealign(dst_s + i, " + ldSz + "(src_s + i, m64), m64);");
  cb.line("asc_storealign(dst_z + i, " + ldSz + "(src_z + i, m64), m64);");
  cb.close(); cb.close(); cb.line();

  std::string vfName = fnName + "_vf";
  cb.open("__simd_vf__ inline void " + vfName + "(__ubuf__ " + outTy + "* ub_out, __ubuf__ uint8_t* ub_q, __ubuf__ float* ub_sp, __ubuf__ float* ub_zp, int32_t cur_r, int32_t cur_h, int32_t g_half, int32_t n_g, int32_t g0)");
  cb.line("uint32_t c8=256u, c16=128u, c32=64u, c32h=32u;");
  cb.line("vector_bool m8=asc_update_mask_b8(c8), m16=asc_update_mask_b16(c16), m32=asc_update_mask_b32(c32), m32h=asc_update_mask_b32(c32h); (void)m32h;");
  cb.line("vector_uint8_t vmask=asc_duplicate_scalar(static_cast<uint8_t>(15u));");
  cb.line("int32_t main_h = cur_h & ~127;");
  auto emitUnpack128 = [&]() {
    cb.line("vector_uint8_t raw = asc_loadalign(rq + col);");
    cb.line("vector_uint8_t vlo = asc_and(raw, vmask, m8);");
    cb.line("vector_uint8_t vhi = asc_shiftright_scalar(raw, static_cast<uint16_t>(4u), m8);");
    cb.line("vector_int8_t q0_i, q1_i; asc_intlv(q0_i, q1_i, reinterpret_cast<vector_int8_t>(vlo), reinterpret_cast<vector_int8_t>(vhi));");
    cb.line("vector_uint8_t q0 = reinterpret_cast<vector_uint8_t>(q0_i);");
    cb.line("vector_half he = asc_uint82half(q0, m8, ASC_POSITION_EVEN), ho = asc_uint82half(q0, m8, ASC_POSITION_ODD);");
    cb.line("vector_half h0, h1; asc_intlv(h0, h1, he, ho);");
  };
  auto emitScaleStore = [&](const std::string &hReg, const std::string &cExpr, const std::string &vsExpr, const std::string &vzExpr) {
    cb.line("{ vector_float fe = asc_half2float(" + hReg + ", m16, ASC_POSITION_EVEN), fo = asc_half2float(" + hReg + ", m16, ASC_POSITION_ODD);");
    cb.line("  fe = asc_mul(asc_sub(fe, " + vzExpr + ", m32), " + vsExpr + ", m32);");
    cb.line("  fo = asc_mul(asc_sub(fo, " + vzExpr + ", m32), " + vsExpr + ", m32);");
    cb.line("  " + vTy16 + " oe = " + frF16 + "(fe, m32, ASC_POSITION_EVEN), oo = " + frF16 + "(fo, m32, ASC_POSITION_ODD);");
    cb.line("  asc_storealign(ro + (" + cExpr + ") * 2, reinterpret_cast<" + vTy16 + ">(asc_or(reinterpret_cast<vector_uint16_t>(oe), reinterpret_cast<vector_uint16_t>(oo), m16)), m16); }");
  };
  cb.open("if (g_half == 64)");
  cb.open("for (int32_t r=0; r<cur_r; ++r)");
  cb.line("__ubuf__ uint8_t* rq = ub_q + r * " + I(CHUNK_H) + "; __ubuf__ " + outTy + "* ro = ub_out + r * " + I(CHUNK_O) + ";");
  cb.line("__ubuf__ float* rs = ub_sp + r * n_g * 8; __ubuf__ float* rz = ub_zp + r * n_g * 8;");
  cb.open("for (int32_t col=0; col<main_h; col+=128)");
  cb.line("int32_t ga = g0 + (col >> 6);");
  emitUnpack128();
  cb.line("vector_float vs0 = asc_loadalign_brc_elem(rs + ga * 8), vz0 = asc_loadalign_brc_elem(rz + ga * 8);");
  emitScaleStore("h0", "col", "vs0", "vz0");
  cb.line("vector_float vs1 = asc_loadalign_brc_elem(rs + (ga + 1) * 8), vz1 = asc_loadalign_brc_elem(rz + (ga + 1) * 8);");
  emitScaleStore("h1", "col + 64", "vs1", "vz1");
  cb.close();
  cb.open("if (main_h < cur_h)");
  cb.line("int32_t col = main_h; int32_t ga = g0 + (col >> 6);");
  emitUnpack128();
  cb.line("vector_float vs0 = asc_loadalign_brc_elem(rs + ga * 8), vz0 = asc_loadalign_brc_elem(rz + ga * 8);");
  emitScaleStore("h0", "col", "vs0", "vz0");
  cb.close();
  cb.close();
  cb.close(); cb.open("else if (g_half >= 128)");
  cb.open("for (int32_t r=0; r<cur_r; ++r)");
  cb.line("__ubuf__ uint8_t* rq = ub_q + r * " + I(CHUNK_H) + "; __ubuf__ " + outTy + "* ro = ub_out + r * " + I(CHUNK_O) + ";");
  cb.line("__ubuf__ float* rs = ub_sp + r * n_g * 8; __ubuf__ float* rz = ub_zp + r * n_g * 8;");
  cb.open("for (int32_t g=0, c_beg=0; c_beg<cur_h; ++g, c_beg+=g_half)");
  cb.line("vector_float vs0 = asc_loadalign_brc_elem(rs + (g0 + g) * 8), vz0 = asc_loadalign_brc_elem(rz + (g0 + g) * 8);");
  cb.line("int32_t c_end = c_beg + g_half; if (c_end > cur_h) c_end = cur_h;");
  cb.open("for (int32_t col=c_beg; col<c_end; col+=128)");
  emitUnpack128();
  emitScaleStore("h0", "col", "vs0", "vz0");
  cb.open("if (col + 64 < c_end)");
  emitScaleStore("h1", "col + 64", "vs0", "vz0");
  cb.close();
  cb.close(); cb.close(); cb.close();
  cb.close(); cb.open("else");
  cb.open("for (int32_t r=0; r<cur_r; ++r)");
  cb.line("__ubuf__ uint8_t* rq = ub_q + r * " + I(CHUNK_H) + "; __ubuf__ " + outTy + "* ro = ub_out + r * " + I(CHUNK_O) + ";");
  cb.line("__ubuf__ float* rs = ub_sp + r * n_g * 8; __ubuf__ float* rz = ub_zp + r * n_g * 8;");
  cb.open("for (int32_t col=0; col<main_h; col+=128)");
  cb.line("int32_t ga = g0 + (col >> 5);");
  emitUnpack128();
  cb.line("vector_float vs0 = asc_select(asc_loadalign_brc_elem(rs + ga * 8), asc_loadalign_brc_elem(rs + (ga + 1) * 8), m32h);");
  cb.line("vector_float vz0 = asc_select(asc_loadalign_brc_elem(rz + ga * 8), asc_loadalign_brc_elem(rz + (ga + 1) * 8), m32h);");
  emitScaleStore("h0", "col", "vs0", "vz0");
  cb.line("vector_float vs1 = asc_select(asc_loadalign_brc_elem(rs + (ga + 2) * 8), asc_loadalign_brc_elem(rs + (ga + 3) * 8), m32h);");
  cb.line("vector_float vz1 = asc_select(asc_loadalign_brc_elem(rz + (ga + 2) * 8), asc_loadalign_brc_elem(rz + (ga + 3) * 8), m32h);");
  emitScaleStore("h1", "col + 64", "vs1", "vz1");
  cb.close(); cb.close(); cb.close();
  cb.close(); cb.line();

  cb.open(buildRawEntrySig(fnName, allParams));
  cb.line("asc_init(); constexpr int64_t B_ROWS=" + I(B_ROWS) + "LL, CHUNK_H=" + I(CHUNK_H) + "LL, CHUNK_O=" + I(CHUNK_O) + "LL;");
  cb.line("int64_t N_ROWS_v=static_cast<int64_t>(" + scals[0] + "), K_HALF_v=static_cast<int64_t>(" + scals[1] + "), G_HALF_v=static_cast<int64_t>(" + scals[2] + ");");
  cb.line("int64_t N_G_v = (G_HALF_v > 0) ? (K_HALF_v / G_HALF_v) : 1LL; if (N_G_v < 1LL) N_G_v = 1LL;");
  cb.line("__ubuf__ uint8_t *ub_q0=(__ubuf__ uint8_t*)0, *ub_q1=(__ubuf__ uint8_t*)" + I(offQ1) + ";");
  cb.line("__ubuf__ " + outTy + " *ub_o0=(__ubuf__ " + outTy + "*)" + I(offO0) + ", *ub_o1=(__ubuf__ " + outTy + "*)" + I(offO1) + ";");
  cb.line("__ubuf__ " + outTy + " *ub_sr=(__ubuf__ " + outTy + "*)" + I(offSRaw) + ", *ub_zr=(__ubuf__ " + outTy + "*)" + I(offZRaw) + ";");
  cb.line("__ubuf__ float *ub_s=(__ubuf__ float*)" + I(offSF) + ", *ub_z=(__ubuf__ float*)" + I(offZF) + ";");
  cb.line("__ubuf__ float *ub_sp=(__ubuf__ float*)" + I(offSPad) + ", *ub_zp=(__ubuf__ float*)" + I(offZPad) + ";");
  cb.line("int32_t bid=static_cast<int32_t>(block_idx), grid=static_cast<int32_t>(block_num);");
  cb.line("int64_t base_r=N_ROWS_v/grid, rem_r=N_ROWS_v%grid, r_beg=bid*base_r+(bid<rem_r?bid:rem_r), r_end=r_beg+base_r+(bid<rem_r?1:0);");
  cb.line("int64_t s_batch = 960LL / N_G_v; if (s_batch < 1LL) s_batch = 1LL; if (s_batch > 32LL) s_batch = 32LL;");
  cb.line("int32_t g_chunk_step = static_cast<int32_t>(CHUNK_H / G_HALF_v);");
  cb.line("asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(0)); asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(1));");
  cb.line("asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(0)); asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(1)); int64_t step=0;");
  cb.open("for (int64_t rb=r_beg; rb<r_end; rb+=s_batch)");
  cb.line("int64_t cnt_b = (r_end - rb < s_batch) ? (r_end - rb) : s_batch;");
  cb.line("int32_t tot_g = static_cast<int32_t>(cnt_b * N_G_v);");
  cb.line("asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(0)); asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(1));");
  cb.line("asc_copy_gm2ub_align((__ubuf__ uint8_t*)ub_sr,(__gm__ uint8_t*)(buf_1+rb*N_G_v),1,static_cast<uint32_t>(cnt_b*N_G_v*2LL),0,0,false,asc_load_l2_cache_mode::NOTALLOC_KEEP,0,0);");
  cb.line("asc_copy_gm2ub_align((__ubuf__ uint8_t*)ub_zr,(__gm__ uint8_t*)(buf_2+rb*N_G_v),1,static_cast<uint32_t>(cnt_b*N_G_v*2LL),0,0,false,asc_load_l2_cache_mode::NOTALLOC_KEEP,0,0);");
  cb.line("asc_sync_notify(PIPE_MTE2,PIPE_V,static_cast<event_t>(2)); asc_sync_wait(PIPE_MTE2,PIPE_V,static_cast<event_t>(2));");
  cb.line("asc_vf_call<" + cvtVf + ">(ub_s,ub_z,ub_sr,ub_zr,((tot_g+63)/64)*64);");
  cb.line("asc_sync_notify(PIPE_V,PIPE_S,static_cast<event_t>(2)); asc_sync_wait(PIPE_V,PIPE_S,static_cast<event_t>(2)); asc_dcci_entire_ub();");
  cb.line("for (int32_t kg=0; kg<tot_g; ++kg) { ub_sp[kg*8] = ub_s[kg]; ub_zp[kg*8] = ub_z[kg]; }");
  cb.line("asc_dcci_entire_ub(); asc_sync_notify(PIPE_S,PIPE_V,static_cast<event_t>(2)); asc_sync_wait(PIPE_S,PIPE_V,static_cast<event_t>(2));");
  cb.line("asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(0)); asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(1));");
  cb.open("for (int64_t r0=0; r0<cnt_b; r0+=B_ROWS)");
  cb.line("int32_t cur_r = static_cast<int32_t>((cnt_b - r0 < B_ROWS) ? (cnt_b - r0) : B_ROWS);");
  cb.line("int32_t g_c0 = 0;");
  cb.open("for (int64_t c0=0; c0<K_HALF_v; c0+=CHUNK_H, g_c0+=g_chunk_step, ++step)");
  cb.line("int32_t s = static_cast<int32_t>(step & 1); int32_t cur_h = static_cast<int32_t>((K_HALF_v - c0 < CHUNK_H) ? (K_HALF_v - c0) : CHUNK_H);");
  cb.line("__ubuf__ uint8_t* ub_q = s ? ub_q1 : ub_q0; __ubuf__ " + outTy + "* ub_o = s ? ub_o1 : ub_o0;");
  cb.line("asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(s));");
  cb.line("if (c0 == 0 && cur_h == K_HALF_v && K_HALF_v == CHUNK_H) asc_copy_gm2ub_align(ub_q,(__gm__ uint8_t*)(buf_0+(rb+r0)*K_HALF_v),1,static_cast<uint32_t>(cur_r*K_HALF_v),0,0,false,asc_load_l2_cache_mode::NOTALLOC_KEEP,0,0);");
  cb.line("else asc_copy_gm2ub_align(ub_q,(__gm__ uint8_t*)(buf_0+(rb+r0)*K_HALF_v+c0),static_cast<uint32_t>(cur_r),static_cast<uint32_t>(cur_h),0,0,false,asc_load_l2_cache_mode::NOTALLOC_KEEP,static_cast<uint64_t>(K_HALF_v),static_cast<uint32_t>(CHUNK_H));");
  cb.line("asc_sync_notify(PIPE_MTE2,PIPE_V,static_cast<event_t>(s)); asc_sync_wait(PIPE_MTE2,PIPE_V,static_cast<event_t>(s)); asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(s));");
  cb.line("asc_vf_call<" + vfName + ">(ub_o,ub_q,ub_sp+r0*N_G_v*8,ub_zp+r0*N_G_v*8,cur_r,cur_h,static_cast<int32_t>(G_HALF_v),static_cast<int32_t>(N_G_v),g_c0);");
  cb.line("asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(s)); asc_sync_notify(PIPE_V,PIPE_MTE3,static_cast<event_t>(s)); asc_sync_wait(PIPE_V,PIPE_MTE3,static_cast<event_t>(s));");
  cb.line("if (c0 == 0 && cur_h == K_HALF_v && K_HALF_v == CHUNK_H) asc_copy_ub2gm_align((__gm__ uint8_t*)(buf_3+(rb+r0)*K_HALF_v*2LL),(__ubuf__ uint8_t*)ub_o,1,static_cast<uint32_t>(cur_r*K_HALF_v*4LL)," + l2StoreModeToEnum(l2S) + ",0,0);");
  cb.line("else asc_copy_ub2gm_align((__gm__ uint8_t*)(buf_3+(rb+r0)*K_HALF_v*2LL+c0*2LL),(__ubuf__ uint8_t*)ub_o,static_cast<uint32_t>(cur_r),static_cast<uint32_t>(cur_h*4LL)," + l2StoreModeToEnum(l2S) + ",static_cast<uint64_t>(K_HALF_v)*4ULL,static_cast<uint32_t>(CHUNK_O*2));");
  cb.line("asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(s));");
  cb.close(); cb.close(); cb.close();
  cb.line("asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(0)); asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(1));");
  cb.line("asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(0)); asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(1));");
  cb.close();

  JsonObj feat; feat.str("vector_mode", "simd").i64("used_ub_bytes", ubUsed);
  return finishVec(cb, fnName, "simd", "group_nibble_dequant", 2, CHUNK_H, 0, B_ROWS, ubUsed, kUbSimdCeilingBytes, 0, 0, 128, l2S,
                   "dequant", "asc950_simd_group_nibble_dequant", "emit_simd_group_nibble_dequant_db",
                   "emitted batched 128-wide SimdVF group-wise packed-nibble dequantization kernel (248 KiB DB)", feat.finish());
}
} // namespace

EmitterResult emitAscVectorKernel(func::FuncOp fn) {
  auto sched = fn->getAttrOfType<DictionaryAttr>("ascend950.schedule"), vplan = fn->getAttrOfType<DictionaryAttr>("ascend950.vector_plan");
  std::string pk = (vplan && vplan.getAs<StringAttr>("pattern_kind")) ? vplan.getAs<StringAttr>("pattern_kind").getValue().str() : "elementwise";
  if (auto ik = sched ? sched.getAs<IntegerAttr>("indirect_row_kind") : IntegerAttr(); ik && ik.getInt() > 0) return emitIndirectRowKernel(fn, ik.getInt());
  if (pk == "group_nibble_dequant") return emitGroupNibbleDequantKernel(fn, sched);
  if (pk == "strided_stream_mix") return emitStridedStreamMixKernel(fn, sched);
  if (pk == "stream_bcast") return emitStreamBcastKernel(fn, sched);
  if (pk == "stream_reduce_mid") return emitStreamReduceMidKernel(fn, sched);
  if (pk == "stream_softmax_mid") return emitStreamSoftmaxMidKernel(fn, sched, vplan);
  if (pk == "interleave2_w") return emitInterleave2WKernel(fn, sched);
  if (pk == "group_norm_2d") return emitGroupNorm2dKernel(fn, sched, vplan);
  if (pk == "stream_wide_row") return emitStreamWideRowKernel(fn, sched, vplan);
  if (pk == "general_scf_program") return emitGeneralScfSimtKernel(fn, sched);
  if (pk == "general_2d_simt") return emitGeneral2DGridSimtKernel(fn, sched);
  if (pk.rfind("recurrence_sinkhorn", 0) == 0) return emitAscSinkhornKernel(fn);

  EmitterResult res; llvm::SmallVector<BufferBinding> bufs; llvm::SmallVector<ScalarBinding> scalars;
  if (!collectBindings(fn, bufs, scalars)) { res.error = "no buffer operands found in vector entry kernel"; return res; }
  auto sI = [&](StringRef k, int64_t d) { return (sched && sched.getAs<IntegerAttr>(k)) ? sched.getAs<IntegerAttr>(k).getInt() : d; };
  std::string vmode = (sched && sched.getAs<StringAttr>("vector_mode")) ? sched.getAs<StringAttr>("vector_mode").getValue().str() : "simt";
  int64_t stages = sI("stages", 2), tileE = sI("tile_elems", 4096), rowE = sI("row_elems", 0), rowsT = sI("rows_per_tile", 1);
  int64_t simtT = std::max<int64_t>(1, sI("simt_threads", kDefaultSimtThreads)), vw = sI("vec_width", 4), l2S = sI("l2_store_mode", 4);
  if (sI("simt_threads", kDefaultSimtThreads) <= 0) simtT = kDefaultSimtThreads;

  bool isScan = (pk.rfind("scan_", 0) == 0 || pk == "recurrence_prefix_scan");
  bool allScOut = false, anyRowConst = false;
  if (rowE > 0 && (pk == "reduction" || pk == "elementwise" || pk == "broadcast_elementwise")) {
    std::function<bool(Value)> dependsOnPid = [&](Value v) -> bool {
      Operation *d = v ? v.getDefiningOp() : nullptr;
      if (!d) return false;
      if (isa<ProgramIdOp>(d)) return true;
      for (Value o : d->getOperands()) if (dependsOnPid(o)) return true;
      return false;
    };
    for (auto &b : bufs) if (b.mlirVal) {
      bool sawSt = false, allSt = true, sawLd = false, allLd = true, anyVecPid = false, anyVecLd = false;
      fn.walk([&](StoreOp st) { if (st.getBase() == b.mlirVal) { sawSt = true; if (isa<RankedTensorType>(st.getValue().getType())) allSt = false; } });
      fn.walk([&](LoadOp ld) {
        if (ld.getBase() == b.mlirVal) {
          sawLd = true;
          if (isa<RankedTensorType>(ld.getResult().getType())) {
            allLd = false;
            anyVecLd = true;
            if (dependsOnPid(ld.getOffset())) anyVecPid = true;
          }
        }
      });
      if (pk == "reduction" && b.isOutput && sawSt && allSt) b.isRowScalarOut = true;
      if (pk == "reduction" && b.isInput && sawLd && allLd) b.isRowScalarIn = true;
      if (b.isInput && !b.isOutput && anyVecLd && !allLd && !anyVecPid) { b.isRowConstVec = true; anyRowConst = true; }
    }
    if (pk == "reduction") {
      allScOut = true;
      for (const auto &b : bufs) if (b.isOutput && !b.isRowScalarOut) allScOut = false;
    }
  }
  bool isRowOp = (rowE > 0) && (anyRowConst || pk == "reduction" || pk.rfind("norm_", 0) == 0 || pk == "online_softmax" || pk == "log_softmax" || pk.rfind("scan_", 0) == 0 || pk.rfind("loss_", 0) == 0 || pk.rfind("recurrence_", 0) == 0);
  if (isRowOp && (isScan || vmode != "simd")) vmode = "simt";
  bool simdRow = isRowOp && (vmode == "simd");

  bool anyBf16 = false, anyF16 = false, inPlace = false;
  for (const auto &b : bufs) { anyBf16 |= (b.cType == "bfloat16_t"); anyF16 |= (b.cType == "half"); inPlace |= (b.isInput && b.isOutput); }
  bool warpR = isRowOp && !simdRow && !isScan && (rowE > 64) && (rowE <= 4096) && (rowsT >= 4) && (simtT >= 64) && ((simtT & 31) == 0);
  bool needScr = simdRow || (isRowOp && !isScan && !(rowE > 0 && rowE <= 64) && !warpR);
  std::string fnName = sanitizeIdent(fn.getSymName()), vfName = fnName + "_vf";

  AscCodeBuilder cb;
  cb.line("// Generated by Tenon MLIR 18.1.8 Ascend 950DT (dav-3510) AscVectorEmitter");
  cb.line("#include \"c_api/asc_simd.h\"");
  if (vmode == "simt") cb.line("#include \"simt_api/asc_simt.h\"");
  if (warpR) cb.line("#include \"simt_api/device_warp_functions.h\"");
  if (anyBf16) cb.line("#include \"simt_api/asc_bf16.h\"");
  if (anyF16) cb.line("#include \"simt_api/asc_fp16.h\"");
  cb.line();
  if (vmode == "simd" && anyBf16) { emitBf16SimdHelpers(cb); cb.line(); }
  if (vmode == "simd" && anyF16) { emitF16SimdHelpers(cb); cb.line(); }
  if (simdRow) emitSimdRowOpVf(fn, vfName, pk, vplan, bufs, scalars, allScOut, rowsT, cb);
  else if (vmode == "simd") emitSimdElemVf(fn, vfName, bufs, scalars, cb);
  else emitSimtVf(fn, vfName, pk, vplan, bufs, scalars, simtT, vw, isRowOp, rowE, needScr, cb);
  cb.line();

  std::ostringstream entry; entry << "extern \"C\" __global__ __vector__ void " << fnName << "(";
  for (const auto &b : bufs) entry << "__gm__ " << b.cType << "* " << b.name << ", ";
  for (const auto &s : scalars) entry << s.cType << " " << s.name << ", ";
  cb.open(entry.str() + (isRowOp ? "int32_t total_rows)" : "int32_t total_elems)"));
  cb.line("asc_init(); " + (isRowOp ? ("constexpr int32_t ROW_ELEMS=" + I(rowE) + ", ROWS_TILE=" + I(rowsT) + ";") : ("constexpr int32_t TILE=" + I(tileE) + ";")));

  int64_t ubOff = 0, elemsPB = isRowOp ? (rowE * rowsT) : tileE;
  bool anyRowConstVec = false;
  for (const auto &b : bufs) {
    if (b.isRowConstVec) {
      anyRowConstVec = true;
      cb.line("__ubuf__ " + b.cType + "* ub_" + b.name + "=(__ubuf__ " + b.cType + "*)" + I(ubOff) + ";");
      ubOff += alignUpBytes(rowE * b.elemBytes, kUbAlignBytes);
    } else if (!b.isInput && !b.isOutput) {
      cb.line("__ubuf__ " + b.cType + "* ub_" + b.name + "=(__ubuf__ " + b.cType + "*)0;");
    }
  }
  for (int64_t s = 0; s < stages; ++s) for (const auto &b : bufs) {
    if (b.isRowConstVec || (!b.isInput && !b.isOutput)) continue;
    cb.line("__ubuf__ " + b.cType + "* ub_" + b.name + "_s" + I(s) + "=(__ubuf__ " + b.cType + "*)" + I(ubOff) + ";");
    ubOff += alignUpBytes(((b.isRowScalarOut || b.isRowScalarIn) ? rowsT : elemsPB) * b.elemBytes, kUbAlignBytes);
  }
  if (needScr) {
    cb.line("__ubuf__ float* ub_scratch=(__ubuf__ float*)" + I(ubOff) + ";");
    ubOff += simdRow ? alignUpBytes(1024 + rowsT * 32 * 6 + 256, kUbAlignBytes) : alignUpBytes(simtT * 8, kUbAlignBytes);
    if (simdRow && allScOut) {
      cb.line("__ubuf__ int32_t* ub_idx8=reinterpret_cast<__ubuf__ int32_t*>(ub_scratch+256+" + I(rowsT * 8 * 6) + "); for (int32_t k=0;k<64;++k) ub_idx8[k]=k*8; asc_dcci_entire_ub(); asc_sync_notify(PIPE_S,PIPE_V,static_cast<event_t>(3)); asc_sync_wait(PIPE_S,PIPE_V,static_cast<event_t>(3));");
    }
  }
  int64_t ubCeil = (vmode == "simd") ? kUbSimdCeilingBytes : kUbSimtCeilingBytes;
  if (ubOff > ubCeil) { res.error = "emitted UB footprint " + I(ubOff) + " B exceeds " + vmode + " ceiling"; return res; }
  int64_t dynUb = (vmode == "simt" && ubOff > kUbSimtDefaultShmemBytes) ? alignUpBytes(ubOff, kUbAlignBytes) : 0;

  if (anyRowConstVec) {
    for (const auto &b : bufs) if (b.isRowConstVec) {
      cb.line("asc_copy_gm2ub_align((__ubuf__ uint8_t*)ub_" + b.name + ",(__gm__ uint8_t*)" + b.name + ",1,static_cast<uint32_t>(ROW_ELEMS*" + I(b.elemBytes) + "),0,0,false,asc_load_l2_cache_mode::NORMAL_PERSISTENT,0,0);");
    }
    cb.line("asc_sync_notify(PIPE_MTE2,PIPE_V,static_cast<event_t>(3)); asc_sync_wait(PIPE_MTE2,PIPE_V,static_cast<event_t>(3));");
  }

  bool decDB = (stages == 2 && !inPlace);
  cb.line("int32_t bid=static_cast<int32_t>(block_idx), grid=static_cast<int32_t>(block_num), total_tiles=" + std::string(isRowOp ? "(total_rows+ROWS_TILE-1)/ROWS_TILE" : "(total_elems+TILE-1)/TILE") + ";");
  cb.line("int32_t base_t=total_tiles/grid, rem_t=total_tiles%grid, t_beg=bid*base_t+(bid<rem_t?bid:rem_t), t_end=t_beg+base_t+(bid<rem_t?1:0), step=0;");
  emitDbSync(cb, stages, decDB, true);
  cb.open("for (int32_t t=t_beg; t<t_end; ++t, ++step)");
  cb.line("int32_t s=" + std::string(stages == 2 ? "(step&1)" : "0") + ";");
  for (const auto &b : bufs) {
    if (b.isRowConstVec || (!b.isInput && !b.isOutput)) continue;
    cb.line("__ubuf__ " + b.cType + "* ub_" + b.name + "=" + (stages == 2 ? ("s?ub_" + b.name + "_s1:ub_" + b.name + "_s0") : ("ub_" + b.name + "_s0")) + ";");
  }
  cb.line(isRowOp ? "int64_t row_off=static_cast<int64_t>(t)*ROWS_TILE; int32_t rem_rows=total_rows-static_cast<int32_t>(row_off), cur_rows=(rem_rows<ROWS_TILE)?rem_rows:ROWS_TILE; int64_t elem_off=row_off*ROW_ELEMS; int32_t cur_elems=cur_rows*ROW_ELEMS;"
                  : "int64_t elem_off=static_cast<int64_t>(t)*TILE; int64_t rem=static_cast<int64_t>(total_elems)-elem_off; int32_t cur_elems=(rem<TILE)?static_cast<int32_t>(rem):TILE;");
  cb.line(decDB ? "asc_sync_wait(PIPE_V,PIPE_MTE2,static_cast<event_t>(s));" : "asc_sync_wait(PIPE_MTE3,PIPE_MTE2,static_cast<event_t>(s));");
  for (const auto &b : bufs) if (b.isInput && !b.isRowConstVec) cb.line("asc_copy_gm2ub_align((__ubuf__ uint8_t*)ub_" + b.name + ",(__gm__ uint8_t*)(" + b.name + "+" + std::string(b.isRowScalarIn ? "row_off" : "elem_off") + "),1,static_cast<uint32_t>(" + (b.isRowScalarIn ? "cur_rows" : "cur_elems") + "*" + I(b.elemBytes) + "),0,0,false,asc_load_l2_cache_mode::NOTALLOC_KEEP,0,0);");
  cb.line("asc_sync_notify(PIPE_MTE2,PIPE_V,static_cast<event_t>(s)); asc_sync_wait(PIPE_MTE2,PIPE_V,static_cast<event_t>(s));" + std::string(decDB ? " asc_sync_wait(PIPE_MTE3,PIPE_V,static_cast<event_t>(s));" : ""));
  std::ostringstream call; call << "asc_vf_call<" << vfName << ">(" << (vmode == "simd" ? "" : ("cce::dim3(" + I(simtT) + "),"));
  for (const auto &b : bufs) call << "ub_" << b.name << ",";
  if (needScr) call << "ub_scratch,";
  for (const auto &s : scalars) call << s.name << ",";
  cb.line(call.str() + (isRowOp ? "cur_rows,ROW_ELEMS);" : "cur_elems);"));
  cb.line((decDB ? "asc_sync_notify(PIPE_V,PIPE_MTE2,static_cast<event_t>(s)); " : "") + std::string("asc_sync_notify(PIPE_V,PIPE_MTE3,static_cast<event_t>(s)); asc_sync_wait(PIPE_V,PIPE_MTE3,static_cast<event_t>(s));"));
  for (const auto &b : bufs) if (b.isOutput)
    cb.line("asc_copy_ub2gm_align((__gm__ uint8_t*)(" + b.name + "+" + std::string(b.isRowScalarOut ? "row_off" : "elem_off") + "),(__ubuf__ uint8_t*)ub_" + b.name + ",1,static_cast<uint32_t>(" + (b.isRowScalarOut ? "cur_rows" : "cur_elems") + "*" + I(b.elemBytes) + ")," + l2StoreModeToEnum(l2S) + ",0,0);");
  cb.line(decDB ? "asc_sync_notify(PIPE_MTE3,PIPE_V,static_cast<event_t>(s));" : "asc_sync_notify(PIPE_MTE3,PIPE_MTE2,static_cast<event_t>(s));");
  cb.close();
  emitDbSync(cb, stages, decDB, false);
  cb.close();
  JsonObj feat; feat.str("vector_mode", vmode).i64("used_ub_bytes", ubOff).i64("dyn_ubuf_size", dynUb).i64("stages", stages).i64("tile_elems", tileE).i64("rows_per_tile", rowsT);
  return finishVec(cb, fnName, vmode, pk, stages, tileE, rowE, rowsT, ubOff, ubCeil, dynUb, vmode == "simt" ? simtT : 0, vw, l2S,
                   pk, "asc950_" + vmode + "_" + pk, "emit_" + vmode + (stages == 2 ? "_db" : "_sb") + (rowsT > 1 ? "_multirow" : ""),
                   "emitted high-SOL double-buffered dav-3510 " + vmode + " .asc kernel from MLIR SSA", feat.finish());
}
} // namespace tenon::ascend950
