#include "tenon-ascend950/Ascend950Passes.h"
#include "tenon-mlir/Dialects/KAlgebra/KAlgebraDialect.h"
#include "tenon-mlir/Dialects/KAlgebra/KAlgebraOps.h"
#include "tenon-mlir/Dialects/TenonHL/TenonHLDialect.h"
#include "tenon-mlir/Dialects/TenonHL/TenonHLOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/SmallPtrSet.h"
#include <algorithm>

using namespace mlir;
using namespace mlir::tenon::hl;
using namespace mlir::tenon::kalgebra;
using namespace mlir::tenon::ascend950;

namespace {
int64_t alignUp(int64_t v, int64_t a) { return ((v + a - 1) / a) * a; }
int64_t alignDown(int64_t v, int64_t a) { return (v / a) * a; }
int64_t elemBytesOf(Type t) {
  if (auto sh = dyn_cast<ShapedType>(t)) t = sh.getElementType();
  if (t.isF16() || t.isBF16() || t.isInteger(16)) return 2;
  if (t.isInteger(8) || t.isInteger(1)) return 1;
  return (t.isF64() || t.isInteger(64)) ? 8 : 4;
}

bool isBoundsMaskOnly(Value v, llvm::SmallPtrSetImpl<Operation *> &vis) {
  for (OpOperand &use : v.getUses()) {
    Operation *u = use.getOwner();
    if (auto ld = dyn_cast<LoadOp>(u)) { if (ld.getMask() == v) continue; return false; }
    if (auto st = dyn_cast<StoreOp>(u)) { if (st.getMask() == v) continue; return false; }
    if (isa<arith::AndIOp, arith::OrIOp, SplatOp, BroadcastOp>(u)) {
      if (!vis.insert(u).second) continue;
      if (u->getNumResults() == 1 && isBoundsMaskOnly(u->getResult(0), vis)) continue;
    }
    return false;
  }
  return true;
}

int detectIndirectRowPattern(func::FuncOp fn) {
  bool p0 = false, p1 = false, iScal = false, fScal = false, vLd = false, vSt = false, bad = false; int fors = 0;
  fn.walk([&](Operation *op) {
    if (auto pid = dyn_cast<ProgramIdOp>(op)) { p0 |= pid.getAxis() == 0; p1 |= pid.getAxis() == 1; }
    else if (isa<scf::ForOp>(op)) ++fors;
    else if (auto ld = dyn_cast<LoadOp>(op)) {
      Type rt = ld.getResult().getType();
      if (auto sh = dyn_cast<RankedTensorType>(rt)) { if (sh.getRank() == 1 && sh.getNumElements() >= 64) vLd = true; else bad = true; }
      else if (rt.isInteger(32) || rt.isInteger(64)) iScal = true;
      else if (rt.isF32() || rt.isBF16() || rt.isF16()) fScal = true;
    } else if (auto st = dyn_cast<StoreOp>(op)) {
      if (auto sh = dyn_cast<RankedTensorType>(st.getValue().getType()); sh && sh.getRank() == 1 && sh.getNumElements() >= 64) vSt = true;
      else bad = true;
    } else if (isa<ReduceOp, RecurrenceStepOp, OnlineSoftmaxOp, WelfordNormOp, ScanOp, RowScanOp, FusedLossOp, scf::IfOp, scf::WhileOp>(op)) bad = true;
  });
  if (!p0 || !p1 || !iScal || !vLd || !vSt || bad) return 0;
  return (fors == 0 && !fScal) ? 1 : ((fors == 1 && fScal) ? 2 : 0);
}

bool isStridedStreamMixGraph(func::FuncOp fn) {
  bool p0 = false, p1 = false, cFor = false, vLd = false, vSt = false, bad = false;
  fn.walk([&](Operation *op) {
    if (auto pid = dyn_cast<ProgramIdOp>(op)) { p0 |= pid.getAxis() == 0; p1 |= pid.getAxis() == 1; }
    else if (auto f = dyn_cast<scf::ForOp>(op)) {
      auto lb = f.getLowerBound().getDefiningOp<arith::ConstantIndexOp>(), ub = f.getUpperBound().getDefiningOp<arith::ConstantIndexOp>();
      auto st = f.getStep().getDefiningOp<arith::ConstantIndexOp>();
      if (lb && ub && st && st.value() > 0 && (ub.value() - lb.value()) <= 16) cFor = true; else bad = true;
    } else if (auto ld = dyn_cast<LoadOp>(op)) {
      if (auto sh = dyn_cast<RankedTensorType>(ld.getResult().getType())) { if (sh.getRank() == 1 && sh.getNumElements() >= 64) vLd = true; else bad = true; }
    } else if (auto st = dyn_cast<StoreOp>(op)) {
      if (auto sh = dyn_cast<RankedTensorType>(st.getValue().getType())) { if (sh.getRank() == 1 && sh.getNumElements() >= 64) vSt = true; else bad = true; }
    } else if (isa<ReduceOp, RecurrenceStepOp, OnlineSoftmaxOp, WelfordNormOp, ScanOp, RowScanOp, FusedLossOp, scf::IfOp, scf::WhileOp>(op)) bad = true;
  });
  return p0 && p1 && cFor && vLd && vSt && !bad;
}

bool isGeneralScfSmallTileGraph(func::FuncOp fn, int64_t memrefs, bool hasSinkhorn) {
  bool p0 = false, p1 = false; int64_t fors = 0, maxE = 0;
  fn.walk([&](Operation *op) {
    if (auto pid = dyn_cast<ProgramIdOp>(op)) { p0 |= pid.getAxis() == 0; p1 |= pid.getAxis() == 1; }
    else if (isa<scf::ForOp>(op)) ++fors;
    for (Value r : op->getResults()) if (auto sh = dyn_cast<RankedTensorType>(r.getType()); sh && sh.hasStaticShape()) maxE = std::max<int64_t>(maxE, sh.getNumElements());
  });
  return p0 && !p1 && fors > 0 && maxE <= 64 && !(hasSinkhorn && memrefs <= 3 && fors <= 2);
}

bool isGeneral2DGridSimtGraph(func::FuncOp fn) {
  bool p0 = false, p1 = false, has2D = false, bad = false;
  fn.walk([&](Operation *op) {
    if (auto pid = dyn_cast<ProgramIdOp>(op)) { p0 |= pid.getAxis() == 0; p1 |= pid.getAxis() == 1; }
    else if (isa<scf::ForOp, scf::IfOp, scf::WhileOp, ReduceOp, RecurrenceStepOp, OnlineSoftmaxOp, WelfordNormOp, ScanOp, RowScanOp, FusedLossOp, DotOp, TileMatmulOp, MmaAtomOp>(op)) bad = true;
    else if (auto ld = dyn_cast<LoadOp>(op)) { if (auto sh = dyn_cast<RankedTensorType>(ld.getResult().getType()); sh && sh.getRank() == 2) has2D = true; }
    else if (auto st = dyn_cast<StoreOp>(op)) { if (auto sh = dyn_cast<RankedTensorType>(st.getValue().getType()); sh && sh.getRank() == 2) has2D = true; }
  });
  return p0 && p1 && has2D && !bad;
}

bool isStreamBcastLoopGraph(func::FuncOp fn) {
  bool p0 = false, p1 = false, bad = false;
  int64_t fors = 0, vLd = 0, vSt = 0, sLd = 0, maxE = 0;
  fn.walk([&](Operation *op) {
    if (auto pid = dyn_cast<ProgramIdOp>(op)) { p0 |= pid.getAxis() == 0; p1 |= pid.getAxis() == 1; }
    else if (auto f = dyn_cast<scf::ForOp>(op)) {
      ++fors;
      if (!f.getInitArgs().empty()) bad = true;
    } else if (isa<ReduceOp, RecurrenceStepOp, OnlineSoftmaxOp, WelfordNormOp, ScanOp, RowScanOp, FusedLossOp, DotOp, TileMatmulOp, MmaAtomOp, scf::IfOp, scf::WhileOp, ExpandDimsOp>(op)) {
      bad = true;
    } else if (auto ld = dyn_cast<LoadOp>(op)) {
      if (auto sh = dyn_cast<RankedTensorType>(ld.getResult().getType())) {
        if (sh.getRank() == 1 && sh.hasStaticShape()) { ++vLd; maxE = std::max<int64_t>(maxE, sh.getNumElements()); }
        else bad = true;
      } else {
        ++sLd;
      }
    } else if (auto st = dyn_cast<StoreOp>(op)) {
      if (auto sh = dyn_cast<RankedTensorType>(st.getValue().getType())) {
        if (sh.getRank() == 1 && sh.hasStaticShape()) { ++vSt; maxE = std::max<int64_t>(maxE, sh.getNumElements()); }
        else bad = true;
      } else bad = true;
    }
  });
  return p0 && !p1 && fors == 1 && vLd >= 1 && vLd <= 3 && vSt == 1 && maxE >= 64 && (sLd > 0 || vLd >= 2) && !bad;
}

bool isStreamReduceMidGraph(func::FuncOp fn) {
  bool p0 = false, p1 = false, bad = false;
  int64_t fors = 0, vLd = 0, vSt = 0, vecInit = 0;
  fn.walk([&](Operation *op) {
    if (auto pid = dyn_cast<ProgramIdOp>(op)) { p0 |= pid.getAxis() == 0; p1 |= pid.getAxis() == 1; }
    else if (auto f = dyn_cast<scf::ForOp>(op)) {
      ++fors;
      if (f.getInitArgs().empty() || f.getInitArgs().size() > 2) { bad = true; return; }
      for (Value ia : f.getInitArgs()) {
        if (auto sh = dyn_cast<RankedTensorType>(ia.getType()); sh && sh.getRank() == 1 && sh.hasStaticShape() && sh.getNumElements() >= 64) {
          ++vecInit;
        } else bad = true;
      }
    } else if (isa<ReduceOp, RecurrenceStepOp, OnlineSoftmaxOp, WelfordNormOp, ScanOp, RowScanOp, FusedLossOp, DotOp, TileMatmulOp, MmaAtomOp, scf::IfOp, scf::WhileOp, ExpandDimsOp>(op)) {
      bad = true;
    } else if (auto ld = dyn_cast<LoadOp>(op)) {
      if (auto sh = dyn_cast<RankedTensorType>(ld.getResult().getType()); sh && sh.getRank() == 1 && sh.hasStaticShape()) ++vLd;
      else bad = true;
    } else if (auto st = dyn_cast<StoreOp>(op)) {
      if (auto sh = dyn_cast<RankedTensorType>(st.getValue().getType()); sh && sh.getRank() == 1 && sh.hasStaticShape()) ++vSt;
      else bad = true;
    }
  });
  return p0 && !p1 && fors == 1 && vecInit >= 1 && vLd == 1 && vSt == 1 && !bad;
}

bool isStreamWideRowGraph(func::FuncOp fn, const std::string &reqMode) {
  if (reqMode != "simd") return false;
  bool p0 = false, p1 = false, bad = false, hasRedInFor = false;
  int64_t fors = 0;
  fn.walk([&](Operation *op) {
    if (auto pid = dyn_cast<ProgramIdOp>(op)) { p0 |= pid.getAxis() == 0; p1 |= pid.getAxis() == 1; }
    else if (auto f = dyn_cast<scf::ForOp>(op)) {
      ++fors;
      for (Value ia : f.getInitArgs()) if (isa<RankedTensorType>(ia.getType())) bad = true;
      auto st = f.getStep().getDefiningOp<arith::ConstantIndexOp>();
      if (!st || st.value() < 64) bad = true;
      for (Operation &iop : f.getBody()->getOperations()) if (isa<ReduceOp>(&iop)) hasRedInFor = true;
    } else if (isa<RecurrenceStepOp, OnlineSoftmaxOp, WelfordNormOp, ScanOp, RowScanOp, FusedLossOp, DotOp, TileMatmulOp, MmaAtomOp, scf::IfOp, scf::WhileOp, ExpandDimsOp>(op)) {
      bad = true;
    } else if (auto st = dyn_cast<StoreOp>(op)) {
      if (auto sh = dyn_cast<RankedTensorType>(st.getValue().getType()); sh && sh.getRank() > 1) bad = true;
    }
  });
  return p0 && !p1 && fors >= 1 && fors <= 2 && hasRedInFor && !bad;
}

bool isStreamSoftmaxMidGraph(func::FuncOp fn, const std::string &reqMode) {
  if (reqMode != "simd") return false;
  bool p0 = false, p1 = false, bad = false, hasExp = false, hasLog = false;
  int64_t fors = 0, vecInitFors = 0, noInitFors = 0, vLd = 0, vSt = 0;
  fn.walk([&](Operation *op) {
    if (auto pid = dyn_cast<ProgramIdOp>(op)) { p0 |= pid.getAxis() == 0; p1 |= pid.getAxis() == 1; }
    else if (auto f = dyn_cast<scf::ForOp>(op)) {
      ++fors;
      if (f.getInitArgs().size() == 1) {
        if (auto sh = dyn_cast<RankedTensorType>(f.getInitArgs()[0].getType()); sh && sh.getRank() == 1 && sh.hasStaticShape() && sh.getNumElements() >= 64) ++vecInitFors;
        else bad = true;
      } else if (f.getInitArgs().empty()) {
        ++noInitFors;
      } else {
        bad = true;
      }
    } else if (isa<ReduceOp, RecurrenceStepOp, OnlineSoftmaxOp, WelfordNormOp, ScanOp, RowScanOp, FusedLossOp, DotOp, TileMatmulOp, MmaAtomOp, scf::IfOp, scf::WhileOp, ExpandDimsOp>(op)) {
      bad = true;
    } else if (isa<math::ExpOp>(op)) {
      hasExp = true;
    } else if (isa<math::LogOp>(op)) {
      hasLog = true;
    } else if (auto ld = dyn_cast<LoadOp>(op)) {
      if (auto sh = dyn_cast<RankedTensorType>(ld.getResult().getType()); sh && sh.getRank() == 1 && sh.hasStaticShape()) ++vLd;
      else bad = true;
    } else if (auto st = dyn_cast<StoreOp>(op)) {
      if (auto sh = dyn_cast<RankedTensorType>(st.getValue().getType()); sh && sh.getRank() == 1 && sh.hasStaticShape()) ++vSt;
      else bad = true;
    }
  });
  bool isSoft = (fors == 3 && vecInitFors == 2 && noInitFors == 1 && hasExp && vLd == 3 && vSt == 1);
  bool isLse = (fors == 2 && vecInitFors == 2 && noInitFors == 0 && hasExp && hasLog && vLd == 2 && vSt == 1);
  return p0 && !p1 && (isSoft || isLse) && !bad;
}

bool isGroupNorm2dGraph(func::FuncOp fn) {
  bool p0 = false, p1 = false, bad = false, hasRsqrt = false;
  int64_t fors = 0, sLd = 0, sSt = 0, mems = 0, i32Args = 0, f32Args = 0;
  for (BlockArgument a : fn.getArguments()) {
    if (isa<MemRefType>(a.getType())) ++mems;
    else if (a.getType().isF32()) ++f32Args;
    else if (a.getType().isInteger(32) || a.getType().isInteger(64)) ++i32Args;
  }
  if (mems != 4 || f32Args != 1 || i32Args != 3) return false;
  fn.walk([&](Operation *op) {
    if (auto pid = dyn_cast<ProgramIdOp>(op)) { p0 |= pid.getAxis() == 0; p1 |= pid.getAxis() == 1; }
    else if (auto f = dyn_cast<scf::ForOp>(op)) { ++fors; }
    else if (isa<ReduceOp, RecurrenceStepOp, OnlineSoftmaxOp, WelfordNormOp, ScanOp, RowScanOp, FusedLossOp, DotOp, TileMatmulOp, MmaAtomOp, scf::IfOp, scf::WhileOp, ExpandDimsOp, BroadcastOp>(op)) bad = true;
    else if (isa<math::RsqrtOp>(op)) hasRsqrt = true;
    else if (auto ld = dyn_cast<LoadOp>(op)) { if (isa<RankedTensorType>(ld.getResult().getType())) bad = true; else ++sLd; }
    else if (auto st = dyn_cast<StoreOp>(op)) { if (isa<RankedTensorType>(st.getValue().getType())) bad = true; else ++sSt; }
  });
  return p0 && !p1 && fors == 3 && hasRsqrt && sLd >= 3 && sSt >= 1 && !bad;
}

bool isInterleave2WGraph(func::FuncOp fn) {
  bool p0 = false, p1 = false, bad = false;
  int64_t fors = 0, vLd = 0, vSt = 0, mems = 0, i32Args = 0;
  for (BlockArgument a : fn.getArguments()) {
    if (isa<MemRefType>(a.getType())) ++mems;
    else if (a.getType().isInteger(32) || a.getType().isInteger(64)) ++i32Args;
    else return false;
  }
  if (mems != 3 || i32Args != 12) return false;
  fn.walk([&](Operation *op) {
    if (auto pid = dyn_cast<ProgramIdOp>(op)) { p0 |= pid.getAxis() == 0; p1 |= pid.getAxis() == 1; }
    else if (isa<scf::ForOp>(op)) ++fors;
    else if (isa<ReduceOp, RecurrenceStepOp, OnlineSoftmaxOp, WelfordNormOp, ScanOp, RowScanOp, FusedLossOp, DotOp, TileMatmulOp, MmaAtomOp, scf::IfOp, scf::WhileOp, ExpandDimsOp, math::ExpOp, math::RsqrtOp>(op)) bad = true;
    else if (auto ld = dyn_cast<LoadOp>(op)) { if (auto sh = dyn_cast<RankedTensorType>(ld.getResult().getType()); sh && sh.getRank() == 1 && sh.hasStaticShape()) ++vLd; else bad = true; }
    else if (auto st = dyn_cast<StoreOp>(op)) { if (auto sh = dyn_cast<RankedTensorType>(st.getValue().getType()); sh && sh.getRank() == 1 && sh.hasStaticShape()) ++vSt; else bad = true; }
  });
  return p0 && !p1 && fors == 1 && vLd == 2 && vSt == 2 && !bad;
}

bool isGroupNibbleDequantGraph(func::FuncOp fn, const std::string &reqMode) {
  if (reqMode != "simd") return false;
  bool p0 = false, p1 = false, bad = false, firstI8 = false;
  int64_t fors = 0, vSt = 0, mems = 0, i32Args = 0;
  for (BlockArgument a : fn.getArguments()) {
    if (auto mt = dyn_cast<MemRefType>(a.getType())) {
      if (mems == 0 && mt.getElementType().isInteger(8)) firstI8 = true;
      ++mems;
    } else if (a.getType().isInteger(32) || a.getType().isInteger(64)) {
      ++i32Args;
    } else {
      return false;
    }
  }
  if (!firstI8 || mems != 4 || i32Args != 3) return false;
  fn.walk([&](Operation *op) {
    if (auto pid = dyn_cast<ProgramIdOp>(op)) { p0 |= pid.getAxis() == 0; p1 |= pid.getAxis() == 1; }
    else if (isa<scf::ForOp>(op)) ++fors;
    else if (isa<ReduceOp, RecurrenceStepOp, OnlineSoftmaxOp, WelfordNormOp, ScanOp, RowScanOp, FusedLossOp, DotOp, TileMatmulOp, MmaAtomOp, scf::IfOp, scf::WhileOp, ExpandDimsOp, math::ExpOp, math::RsqrtOp>(op)) bad = true;
    else if (auto st = dyn_cast<StoreOp>(op)) {
      if (auto sh = dyn_cast<RankedTensorType>(st.getValue().getType()); sh && sh.getRank() == 1 && sh.hasStaticShape()) ++vSt;
      else bad = true;
    }
  });
  return p0 && !p1 && fors == 1 && vSt == 2 && !bad;
}

int64_t countRowConstVecBufs(func::FuncOp fn) {
  auto dependsOnPid = [](Value root) -> bool {
    llvm::SmallVector<Value, 16> wl;
    llvm::SmallPtrSet<Operation *, 32> vis;
    if (root) wl.push_back(root);
    while (!wl.empty()) {
      Value v = wl.pop_back_val();
      Operation *d = v.getDefiningOp();
      if (!d || !vis.insert(d).second) continue;
      if (isa<ProgramIdOp>(d)) return true;
      for (Value o : d->getOperands()) wl.push_back(o);
    }
    return false;
  };
  struct BufInfo { bool isIn = false, isOut = false, anyVecLd = false, anyVecPid = false; };
  llvm::DenseMap<Value, BufInfo> info;
  bool anyPidVecAccess = false;
  fn.walk([&](Operation *op) {
    if (auto ld = dyn_cast<LoadOp>(op)) {
      auto &bi = info[ld.getBase()];
      bi.isIn = true;
      if (auto sh = dyn_cast<RankedTensorType>(ld.getResult().getType()); sh && sh.getRank() == 1) {
        bi.anyVecLd = true;
        if (dependsOnPid(ld.getOffset())) { bi.anyVecPid = true; anyPidVecAccess = true; }
      }
    } else if (auto st = dyn_cast<StoreOp>(op)) {
      auto &bi = info[st.getBase()];
      bi.isOut = true;
      if (auto sh = dyn_cast<RankedTensorType>(st.getValue().getType()); sh && sh.getRank() == 1) {
        if (dependsOnPid(st.getOffset())) anyPidVecAccess = true;
      }
    }
  });
  if (!anyPidVecAccess) return 0;
  int64_t cnt = 0;
  for (BlockArgument arg : fn.getArguments()) {
    if (!isa<MemRefType, RankedTensorType>(arg.getType())) continue;
    auto it = info.find(arg);
    if (it != info.end() && it->second.isIn && !it->second.isOut && it->second.anyVecLd && !it->second.anyVecPid) ++cnt;
  }
  return cnt;
}

int64_t decodeL2Mode(Attribute attr, int64_t fb, bool isStore) {
  if (auto ia = dyn_cast_or_null<IntegerAttr>(attr)) return (isStore && ia.getInt() == 5) ? 4 : ia.getInt();
  if (auto sa = dyn_cast_or_null<StringAttr>(attr)) {
    StringRef s = sa.getValue();
    if (s == "default" || s == "first_victim") return 0;
    if (s == "keep" || s == "last_victim") return 1;
    if (s == "persistent") return 2;
    if (s == "notalloc_keep" || s == "notalloc_pw" || s == "notalloc_clean" || s == "stream") return 4;
  }
  return fb;
}

struct Ascend950UbCapacityPass : public PassWrapper<Ascend950UbCapacityPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Ascend950UbCapacityPass)
  Ascend950UbCapacityPass() = default;
  explicit Ascend950UbCapacityPass(std::string mode) { vectorMode = std::move(mode); }
  Ascend950UbCapacityPass(const Ascend950UbCapacityPass &o) : PassWrapper(o) {}
  Option<std::string> vectorMode{*this, "vector-mode", llvm::cl::desc("Vector execution mode: auto|simd|simt"), llvm::cl::init("auto")};
  StringRef getArgument() const final { return "tenon-ascend950-ub-capacity"; }
  StringRef getDescription() const final { return "Model Ascend 950DT UB (248 KiB SIMD / 216 KiB SIMT) and calibrated Dual-Vector selection"; }
  void getDependentDialects(DialectRegistry &r) const override { r.insert<TenonHLDialect, KAlgebraDialect, func::FuncDialect>(); }

  void runOnOperation() override {
    OpBuilder b(&getContext());
    for (auto fn : getOperation().getOps<func::FuncOp>()) {
      if (fn.empty()) continue;
      bool hasCube = false, hasRed = false, hasRec = false, hasSink = false, hasNormSoft = false, hasScan = false, hasLoss = false;
      bool hasFor = false, hasSimtOnly = false, hasTanh = false, rowMaxOnly = false, rowSum = false, allF32 = true, has16 = false, hasScalarStore = false;
      int64_t maxElems = 0, expSram = 0, maxEB = 4, sinkDim = 4; llvm::SmallPtrSet<Value, 8> liveMems;

      if (auto rk = fn->getAttrOfType<StringAttr>("tenon.recurrence_kind")) { hasRec = true; hasSink = rk.getValue().starts_with("sinkhorn"); }
      if (auto rd = fn->getAttrOfType<IntegerAttr>("tenon.recurrence_dim")) sinkDim = std::clamp<int64_t>(rd.getInt(), 2, 16);

      fn.walk([&](Operation *op) {
        if (isa<TileMatmulOp, DotOp, MmaAtomOp>(op)) hasCube = true;
        if (auto r = dyn_cast<ReduceOp>(op)) { hasRed = true; rowMaxOnly |= r.getKind() == "max"; rowSum |= r.getKind() == "sum"; }
        if (auto rec = dyn_cast<RecurrenceStepOp>(op)) {
          hasRec = true; hasSink |= rec.getKind().starts_with("sinkhorn");
          if (auto sh = dyn_cast<ShapedType>(rec.getResult().getType()); sh && sh.hasStaticShape() && sh.getRank() >= 2 && sh.getDimSize(sh.getRank() - 1) == sh.getDimSize(sh.getRank() - 2))
            sinkDim = std::clamp<int64_t>(sh.getDimSize(sh.getRank() - 1), 2, 16);
        }
        if (isa<OnlineSoftmaxOp, WelfordNormOp>(op)) hasNormSoft = true;
        if (isa<ScanOp, RowScanOp>(op)) hasScan = true;
        if (isa<FusedLossOp>(op)) hasLoss = true;
        if (isa<scf::ForOp>(op)) hasFor = true;
        if (isa<scf::IfOp, scf::WhileOp, ExpandDimsOp>(op)) hasSimtOnly = true;
        if (isa<math::TanhOp>(op)) hasTanh = true;
        if (auto ci = dyn_cast<arith::CmpIOp>(op)) { llvm::SmallPtrSet<Operation *, 8> vis; if (!isBoundsMaskOnly(ci.getResult(), vis)) hasSimtOnly = true; }
        if (auto ar = dyn_cast<ArangeOp>(op)) maxElems = std::max<int64_t>(maxElems, ar.getEnd() - ar.getStart());
        if (auto ep = dyn_cast<EpilogueFuseOp>(op)) expSram = std::max<int64_t>(expSram, ep.getRequiredSramBytes());
        auto scanMem = [&](Value baseV, Type ty) {
          liveMems.insert(baseV); maxEB = std::max<int64_t>(maxEB, elemBytesOf(ty));
          if (auto sh = dyn_cast<ShapedType>(ty)) {
            if (!sh.getElementType().isF32()) allF32 = false;
            if (sh.getElementType().isBF16() || sh.getElementType().isF16()) has16 = true;
            if (sh.hasStaticShape()) { maxElems = std::max<int64_t>(maxElems, sh.getNumElements()); if (sh.getRank() > 1) hasSimtOnly = true; }
          }
        };
        if (auto ld = dyn_cast<LoadOp>(op)) scanMem(ld.getBase(), ld.getResult().getType());
        if (auto st = dyn_cast<StoreOp>(op)) {
          scanMem(st.getBase(), st.getValue().getType());
          if (!isa<RankedTensorType>(st.getValue().getType())) hasScalarStore = true;
        }
      });
      if (rowSum) rowMaxOnly = false;

      int64_t argBufs = 0, resBufs = 0;
      for (BlockArgument arg : fn.getArguments()) if (isa<MemRefType, RankedTensorType>(arg.getType())) {
        ++argBufs; maxEB = std::max<int64_t>(maxEB, elemBytesOf(arg.getType()));
        if (auto sh = dyn_cast<ShapedType>(arg.getType())) {
          if (!sh.getElementType().isF32()) allF32 = false;
          if (sh.getElementType().isBF16() || sh.getElementType().isF16()) has16 = true;
        }
      }
      for (Type rt : fn.getResultTypes()) if (isa<RankedTensorType>(rt)) ++resBufs;

      if (hasCube) {
        bool epSimd = !hasSimtOnly; std::string epMode = epSimd ? "simd" : "simt";
        int64_t epCeil = epSimd ? kUbSimdCeilingBytes : kUbSimtCeilingBytes;
        if (expSram > epCeil) { fn.emitError() << "epilogue requires " << expSram << " B UB, exceeding dav-3510 " << epMode << " ceiling of " << epCeil << " B"; signalPassFailure(); return; }
        int64_t epDyn = (!epSimd && expSram > kUbSimtDefaultShmemBytes) ? alignUp(expSram, kUbAlignBytes) : 0;
        fn->setAttr("ascend950.schedule", b.getDictionaryAttr({
            b.getNamedAttr("core_kind", b.getStringAttr("cube")), b.getNamedAttr("vector_mode", b.getStringAttr("none")),
            b.getNamedAttr("epilogue_vector_mode", b.getStringAttr(epMode)), b.getNamedAttr("epilogue_is_simd_legal", b.getBoolAttr(epSimd)),
            b.getNamedAttr("has_simt_call", b.getBoolAttr(!epSimd)), b.getNamedAttr("stages", b.getI64IntegerAttr(2)),
            b.getNamedAttr("used_ub_bytes", b.getI64IntegerAttr(expSram)), b.getNamedAttr("ub_ceiling_bytes", b.getI64IntegerAttr(epCeil)),
            b.getNamedAttr("dyn_ubuf_size", b.getI64IntegerAttr(epDyn)), b.getNamedAttr("vec_width", b.getI64IntegerAttr(epSimd ? 64 : 4)),
            b.getNamedAttr("decision_branch", b.getStringAttr("cube_core_delegated")),
            b.getNamedAttr("reason", b.getStringAttr("contraction op routed to Cube/Mix capacity model")),
        }));
        continue;
      }

      std::string reqMode = vectorMode;
      for (const char *k : {"tenon.vector_mode", "tlx.vector_mode", "ascend950.vector_mode"})
        if (auto a = fn->getAttrOfType<StringAttr>(k)) { reqMode = a.getValue().str(); break; }

      int64_t memTot = std::max<int64_t>(static_cast<int64_t>(liveMems.size()), argBufs + resBufs);
      int indKind = detectIndirectRowPattern(fn);
      bool isGroupNibble = (indKind == 0) && isGroupNibbleDequantGraph(fn, reqMode);
      bool isMix = (indKind == 0) && !isGroupNibble && isStridedStreamMixGraph(fn);
      bool isStreamBcast = (indKind == 0) && !isGroupNibble && !isMix && !hasSimtOnly && isStreamBcastLoopGraph(fn);
      bool isStreamRedMid = (indKind == 0) && !isGroupNibble && !isMix && !isStreamBcast && isStreamReduceMidGraph(fn);
      bool isStreamSoftMid = (indKind == 0) && !isGroupNibble && !isMix && !isStreamBcast && !isStreamRedMid && isStreamSoftmaxMidGraph(fn, reqMode);
      bool isInterleave2W = (indKind == 0) && !isGroupNibble && !isMix && !isStreamBcast && !isStreamRedMid && !isStreamSoftMid && isInterleave2WGraph(fn);
      bool isGroupNorm2d = (indKind == 0) && !isGroupNibble && !isMix && !isStreamBcast && !isStreamRedMid && !isStreamSoftMid && !isInterleave2W && isGroupNorm2dGraph(fn);
      bool isStreamWide = (indKind == 0) && !isGroupNibble && !isMix && !isStreamBcast && !isStreamRedMid && !isStreamSoftMid && !isInterleave2W && !isGroupNorm2d && isStreamWideRowGraph(fn, reqMode);
      bool isScf = (indKind == 0) && !isGroupNibble && !isMix && !isStreamBcast && !isStreamRedMid && !isStreamSoftMid && !isInterleave2W && !isGroupNorm2d && !isStreamWide && isGeneralScfSmallTileGraph(fn, memTot, hasSink);
      bool is2D = (indKind == 0) && !isGroupNibble && !isMix && !isStreamBcast && !isStreamRedMid && !isStreamSoftMid && !isInterleave2W && !isGroupNorm2d && !isStreamWide && !isScf && isGeneral2DGridSimtGraph(fn);
      bool isSink = hasSink && !isScf && !is2D && !isGroupNorm2d && !isGroupNibble;
      int64_t simtT = isSink ? ((sinkDim >= 8) ? 256 : 512) : kDefaultSimtThreads;
      if (auto a = fn->getAttrOfType<IntegerAttr>("tenon.simt_threads")) simtT = std::clamp<int64_t>(a.getInt(), 32, 1024);
      if (isSink && sinkDim >= 8 && simtT > 256) simtT = 256;
      int64_t rowConstCnt = (!isGroupNibble && !isMix && !isStreamBcast && !isStreamRedMid && !isStreamSoftMid && !isInterleave2W && !isGroupNorm2d && !isStreamWide && !isScf && !is2D && !hasFor && !hasSimtOnly) ? countRowConstVecBufs(fn) : 0;
      bool isRowOp = !isGroupNibble && !isMix && !isStreamBcast && !isStreamRedMid && !isStreamSoftMid && !isInterleave2W && !isGroupNorm2d && !isStreamWide && !isScf && !is2D && (hasRed || hasNormSoft || hasScan || hasLoss || (hasRec && !isSink) || rowConstCnt > 0);
      bool isSimdLegal = (indKind > 0 || isGroupNibble || isMix || isStreamBcast || isStreamRedMid || isStreamSoftMid || isInterleave2W || isStreamWide || isSink || (reqMode == "simd" && isRowOp && !hasScan && !hasSimtOnly) || (!isScf && !is2D && !isGroupNorm2d && !hasFor && !isRowOp && !hasSimtOnly) || (!isScf && !is2D && !isGroupNorm2d && !hasFor && !hasSimtOnly && rowConstCnt > 0 && !hasRed && !hasNormSoft && !hasScan && !hasLoss && !hasRec) || (!isScf && !is2D && !isGroupNorm2d && rowMaxOnly && maxElems >= 4096 && !hasNormSoft));

      std::string mode = "simt", reason;
      if (isGroupNorm2d) {
        if (allF32) { mode = "simd"; reason = "2D/ND fused GroupNorm graph selects 248 KiB SimdVF"; }
        else { mode = "simt"; reason = "2D/ND fused GroupNorm graph selects SimtVF (192 KiB dyn_ubuf_size)"; }
      }
      else if (reqMode == "simd" && isSimdLegal) { mode = "simd"; reason = isGroupNibble ? "explicit SimdVF requested for group nibble dequant (248 KiB UB)" : isMix ? "explicit SimdVF requested for strided stream mix (248 KiB UB)" : (isStreamBcast ? "explicit SimdVF requested for zero-copy stream broadcast (248 KiB UB)" : isStreamRedMid ? "explicit SimdVF requested for 3D middle-axis reduction (248 KiB UB)" : isStreamSoftMid ? "explicit SimdVF requested for zero-copy middle-axis softmax (248 KiB UB)" : isInterleave2W ? "explicit SimdVF requested for phase interleave-2W (248 KiB UB)" : isStreamWide ? "explicit SimdVF requested for streaming wide-row op (248 KiB UB)" : "explicit SimdVF requested (248 KiB UB)"); }
      else if (reqMode == "simt") { mode = "simt"; reason = "explicit SimtVF requested (216 KiB opt-in dyn_ubuf_size)"; }
      else if (isScf) { mode = "simt"; reason = "1D-grid small-tensor scf.for graph selects SimtVF 1-thread-per-pid"; }
      else if (is2D) { mode = "simt"; reason = "2D-grid tile graph selects SimtVF direct 2D coalesced lowering"; }
      else if (isStreamSoftMid) { mode = "simd"; reason = "streaming middle-axis softmax selects double-buffered SimdVF (248 KiB UB)"; }
      else if (isInterleave2W) { mode = "simd"; reason = "streaming phase interleave-2W selects double-buffered SimdVF (248 KiB UB)"; }
      else if (isStreamRedMid) { mode = "simd"; reason = "streaming middle-axis reduction selects double-buffered SimdVF (248 KiB UB)"; }
      else if (isStreamBcast) { mode = "simd"; reason = "streaming broadcast/affine loop selects double-buffered SimdVF (248 KiB UB)"; }
      else if (isMix) { mode = "simd"; reason = "nested scf.for strided stream mix selects double-buffered SimdVF (248 KiB UB)"; }
      else if (isSink) { mode = "simt"; reason = (sinkDim >= 8) ? "Sinkhorn n>=8 selects SimtVF-256" : "Sinkhorn n<=4 selects SimtVF-512"; }
      else if (isSimdLegal && has16) { mode = "simd"; reason = "BF16/FP16 elementwise selects SimdVF (248 KiB UB)"; }
      else if (isSimdLegal && allF32 && !hasTanh && !isRowOp) { mode = "simd"; reason = "contiguous FP32 elementwise selects SimdVF (248 KiB UB)"; }
      else if (allF32 && hasTanh && !isRowOp) { mode = "simt"; reason = "FP32 tanh/GELU selects SimtVF warp SFU"; }
      else if (isRowOp) { mode = "simt"; reason = "row reduction/norm/softmax/scan/loss selects SimtVF"; }
      else { mode = "simt"; reason = "irregular/non-SIMD-legal DAG selects SimtVF (216 KiB dyn_ubuf_size)"; }

      int64_t ubCeil = (mode == "simd") ? kUbSimdCeilingBytes : kUbSimtCeilingBytes, numBufs = std::max<int64_t>(2, memTot);
      int64_t stages = 2, tileE = 0, rowE = 0, rowsT = 1, scrB = isRowOp ? ((mode == "simd") ? 1024 : alignUp(simtT * 8, kUbAlignBytes)) : 0, usedUb = 0;

      if (isScf || is2D) { stages = 1; tileE = std::max<int64_t>(1, maxElems); usedUb = 0; }
      else if (isGroupNibble) {
        tileE = 2048; stages = 2; usedUb = 196608;
      }
      else if (isGroupNorm2d) {
        stages = 2; tileE = 0; usedUb = (mode == "simd") ? 245760 : 196608;
      }
      else if (isStreamSoftMid) {
        tileE = 2048; stages = 2; usedUb = 212992;
      }
      else if (isInterleave2W) {
        tileE = 2048; stages = 2; usedUb = 131072;
      }
      else if (isStreamRedMid) {
        tileE = 2048; stages = 2; usedUb = alignUp(2 * 8 * tileE * std::min<int64_t>(maxEB, 4) + 32768, kUbAlignBytes);
      }
      else if (isStreamWide) {
        tileE = 8192; stages = 2; usedUb = alignUp(2 * 2 * tileE * std::min<int64_t>(maxEB, 4) + 8192, kUbAlignBytes);
      }
      else if (isStreamBcast) {
        int64_t vecMems = 0;
        fn.walk([&](Operation *op) {
          if (auto ld = dyn_cast<LoadOp>(op); ld && isa<RankedTensorType>(ld.getResult().getType())) ++vecMems;
          if (auto st = dyn_cast<StoreOp>(op); st && isa<RankedTensorType>(st.getValue().getType())) ++vecMems;
        });
        vecMems = std::clamp<int64_t>(vecMems, 2, 4);
        tileE = std::clamp<int64_t>(alignDown(ubCeil / (2 * vecMems * maxEB), 64), 64, 16384);
        usedUb = alignUp(2 * vecMems * alignUp(tileE * maxEB, kUbAlignBytes), kUbAlignBytes);
        if (usedUb > ubCeil) { stages = 1; tileE = std::clamp<int64_t>(alignDown(ubCeil / (vecMems * maxEB), 64), 64, 16384); usedUb = alignUp(vecMems * alignUp(tileE * maxEB, kUbAlignBytes), kUbAlignBytes); }
      }
      else if (isMix) {
        tileE = std::clamp<int64_t>(alignDown(ubCeil / (2 * std::max<int64_t>(numBufs * 2, 4) * maxEB), 64), 64, 4096);
        int64_t pb = alignUp(tileE * maxEB, kUbAlignBytes); usedUb = alignUp(2 * numBufs * pb + 512, kUbAlignBytes);
        if (usedUb > ubCeil) { stages = 1; usedUb = alignUp(numBufs * pb + 512, kUbAlignBytes); }
      } else if (isSink) {
        int64_t n2 = sinkDim * sinkDim, matB = n2 * 4, sBufs = std::clamp<int64_t>(numBufs, 2, 3);
        int64_t alM = (mode == "simd") ? 64 : ((sinkDim <= 4) ? simtT : 64);
        rowE = n2; rowsT = std::min<int64_t>((ubCeil - 32768) / (2 * sBufs * matB), 16384 / n2);
        if (rowsT >= alM) rowsT = alignDown(rowsT, alM);
        if (rowsT < 1) { stages = 1; rowsT = std::max<int64_t>(1, (ubCeil - 32768) / (sBufs * matB)); }
        tileE = rowsT * n2; usedUb = alignUp(stages * sBufs * alignUp(tileE * 4, kUbAlignBytes), kUbAlignBytes);
      } else if (isRowOp) {
        rowE = (maxElems > 0) ? maxElems : 1024;
        int64_t rowUnit = (rowE <= 64 && mode == "simt") ? (rowE * maxEB) : alignUp(rowE * maxEB, kUbAlignBytes);
        int64_t stageBufs = std::max<int64_t>(1, numBufs - rowConstCnt);
        int64_t constUb = rowConstCnt * alignUp(rowE * maxEB, kUbAlignBytes);
        int64_t availUb = std::max<int64_t>(0, ubCeil - constUb);
        int64_t maxRNoScr = std::max<int64_t>(0, availUb - 2 * stageBufs * kUbAlignBytes) / std::max<int64_t>(1, 2 * stageBufs * rowUnit);
        bool warpR = (mode == "simt") && (!hasScan && rowE > 64 && rowE <= 4096 && maxRNoScr >= 4 && simtT >= 64 && (simtT & 31) == 0);
        if (mode == "simt" && (rowE <= 64 || warpR || hasScan)) scrB = 0;
        int64_t maxR = std::max<int64_t>(0, availUb - scrB - 2 * stageBufs * kUbAlignBytes) / std::max<int64_t>(1, 2 * stageBufs * rowUnit);
        if (warpR) simtT = (maxR >= 9) ? 512 : 256;
        if (maxR >= 1) {
          int64_t simdCapR = hasScalarStore ? 64 : 128;
          stages = 2; rowsT = std::min<int64_t>(maxR, (mode == "simd") ? simdCapR : ((rowE <= 64) ? 1024 : (hasScan ? 256 : (rowE <= 512 ? 128 : 64))));
          if (warpR && rowsT >= (simtT >> 5)) rowsT = alignDown(rowsT, simtT >> 5);
        } else { stages = 1; rowsT = 1; }
        if (mode == "simd" && (rowE * maxEB) % kUbAlignBytes != 0) rowsT = 1;
        auto calcRowScrExtra = [&](int64_t rt) { return (mode == "simd") ? alignUp(rt * 32 * 6 + 256, kUbAlignBytes) : 0; };
        while (mode == "simd" && rowsT >= 2 &&
               alignUp(std::max<int64_t>(constUb + stages * stageBufs * alignUp(rowsT * rowE * maxEB, kUbAlignBytes) + scrB + calcRowScrExtra(rowsT), expSram), kUbAlignBytes) > ubCeil) {
          --rowsT;
        }
        int64_t rowScrExtra = calcRowScrExtra(rowsT);
        scrB += rowScrExtra;
        tileE = rowsT * rowE; usedUb = alignUp(std::max<int64_t>(constUb + stages * stageBufs * alignUp(tileE * maxEB, kUbAlignBytes) + scrB, expSram), kUbAlignBytes);
      } else {
        int64_t alE = (mode == "simd") ? 64 : 256;
        tileE = std::clamp<int64_t>(alignDown((ubCeil - scrB) / (2 * numBufs * maxEB), alE), alE, 16384);
        if (2 * numBufs * alignUp(tileE * maxEB, kUbAlignBytes) + scrB > ubCeil) {
          stages = 1; tileE = std::max<int64_t>(alE, alignDown((ubCeil - scrB) / (numBufs * maxEB), alE));
        }
        usedUb = alignUp(std::max<int64_t>(stages * numBufs * alignUp(tileE * maxEB, kUbAlignBytes) + scrB, expSram), kUbAlignBytes);
      }

      if (usedUb > ubCeil) { fn.emitError() << "kernel UB footprint " << usedUb << " B exceeds dav-3510 " << mode << " ceiling of " << ubCeil << " B"; signalPassFailure(); return; }
      int64_t dynUb = (mode == "simt" && usedUb > kUbSimtDefaultShmemBytes) ? alignUp(usedUb, kUbAlignBytes) : 0;
      int64_t vw = (mode == "simd") ? 64 : 4;
      if (mode == "simt") {
        if (auto a = fn->getAttrOfType<IntegerAttr>("tenon.vec_width_hint")) vw = std::clamp<int64_t>(a.getInt(), 1, 4);
        else if (auto a = fn->getAttrOfType<IntegerAttr>("tenon.vec_width")) vw = std::max<int64_t>(1, a.getInt());
      }
      int64_t l2L = 0, l2S = 4;
      if (auto l2 = fn->getAttrOfType<DictionaryAttr>("tenon.l2_cache_hint")) {
        l2L = decodeL2Mode(l2.get("load_mode"), l2L, false); l2S = decodeL2Mode(l2.get("store_mode"), l2S, true);
      }
      std::string branch = mode + (stages == 2 ? "_db" : "_sb") + (isGroupNibble ? "_group_nibble_dequant" : isMix ? "_stream_mix" : isStreamBcast ? "_stream_bcast" : isStreamRedMid ? "_stream_reduce_mid" : isStreamSoftMid ? "_stream_softmax_mid" : isInterleave2W ? "_interleave2_w" : isGroupNorm2d ? "_group_norm_2d" : isStreamWide ? "_stream_wide_row" : isScf ? "_scf_prog" : is2D ? "_2d_grid" : rowsT > 1 ? "_multirow" : "") + (dynUb > 0 ? "_dynub" : "");

      fn->setAttr("ascend950.schedule", b.getDictionaryAttr({
          b.getNamedAttr("core_kind", b.getStringAttr("vector")), b.getNamedAttr("vector_mode", b.getStringAttr(mode)),
          b.getNamedAttr("is_simd_legal", b.getBoolAttr(isSimdLegal)), b.getNamedAttr("has_simt_call", b.getBoolAttr(mode == "simt")),
          b.getNamedAttr("group_nibble_dequant", b.getBoolAttr(isGroupNibble)),
          b.getNamedAttr("strided_stream_mix", b.getBoolAttr(isMix)), b.getNamedAttr("stream_bcast_loop", b.getBoolAttr(isStreamBcast)),
          b.getNamedAttr("stream_reduce_mid", b.getBoolAttr(isStreamRedMid)), b.getNamedAttr("stream_softmax_mid", b.getBoolAttr(isStreamSoftMid)),
          b.getNamedAttr("interleave2_w", b.getBoolAttr(isInterleave2W)), b.getNamedAttr("group_norm_2d", b.getBoolAttr(isGroupNorm2d)),
          b.getNamedAttr("stream_wide_row", b.getBoolAttr(isStreamWide)),
          b.getNamedAttr("indirect_row_kind", b.getI64IntegerAttr(indKind)),
          b.getNamedAttr("general_scf_program", b.getBoolAttr(isScf)), b.getNamedAttr("general_2d_simt", b.getBoolAttr(is2D)), b.getNamedAttr("stages", b.getI64IntegerAttr(stages)),
          b.getNamedAttr("tile_elems", b.getI64IntegerAttr(tileE)), b.getNamedAttr("row_elems", b.getI64IntegerAttr(rowE)),
          b.getNamedAttr("rows_per_tile", b.getI64IntegerAttr(rowsT)), b.getNamedAttr("num_ub_buffers", b.getI64IntegerAttr(numBufs)),
          b.getNamedAttr("scratch_bytes", b.getI64IntegerAttr(scrB)), b.getNamedAttr("used_ub_bytes", b.getI64IntegerAttr(usedUb)),
          b.getNamedAttr("ub_ceiling_bytes", b.getI64IntegerAttr(ubCeil)), b.getNamedAttr("dyn_ubuf_size", b.getI64IntegerAttr(dynUb)),
          b.getNamedAttr("simt_threads", b.getI64IntegerAttr(mode == "simt" ? simtT : 0)), b.getNamedAttr("vec_width", b.getI64IntegerAttr(vw)),
          b.getNamedAttr("l2_load_mode", b.getI64IntegerAttr(l2L)), b.getNamedAttr("l2_store_mode", b.getI64IntegerAttr(l2S)),
          b.getNamedAttr("sinkhorn_dim", b.getI64IntegerAttr(sinkDim)), b.getNamedAttr("decision_branch", b.getStringAttr(branch)),
          b.getNamedAttr("reason", b.getStringAttr(reason)),
      }));
    }
  }
};
} // namespace
std::unique_ptr<Pass> mlir::tenon::ascend950::createAscend950UbCapacityPass(std::string m) { return std::make_unique<Ascend950UbCapacityPass>(std::move(m)); }
