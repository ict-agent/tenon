#include "tenon-ascend950/Ascend950Passes.h"
#include "tenon-mlir/Dialects/KAlgebra/KAlgebraDialect.h"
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

using namespace mlir;
using namespace mlir::tenon::hl;
using namespace mlir::tenon::kalgebra;
using namespace mlir::tenon::ascend950;

namespace {
struct Ascend950GeneralVectorLowerPass : public PassWrapper<Ascend950GeneralVectorLowerPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Ascend950GeneralVectorLowerPass)
  Ascend950GeneralVectorLowerPass() = default;
  explicit Ascend950GeneralVectorLowerPass(std::string mode) { vectorMode = std::move(mode); }
  Ascend950GeneralVectorLowerPass(const Ascend950GeneralVectorLowerPass &o) : PassWrapper(o) {}
  Option<std::string> vectorMode{*this, "vector-mode", llvm::cl::desc("Vector mode hint: auto|simd|simt"), llvm::cl::init("auto")};
  StringRef getArgument() const final { return "tenon-ascend950-general-vector-lower"; }
  StringRef getDescription() const final { return "Analyze general TenonHL/scf/arith/math vector loops"; }
  void getDependentDialects(DialectRegistry &r) const override { r.insert<TenonHLDialect, KAlgebraDialect, func::FuncDialect>(); }

  void runOnOperation() override {
    OpBuilder b(&getContext());
    for (auto fn : getOperation().getOps<func::FuncOp>()) {
      if (fn.empty()) continue;
      auto sched = fn->getAttrOfType<DictionaryAttr>("ascend950.schedule");
      if (sched && sched.getAs<StringAttr>("core_kind") && sched.getAs<StringAttr>("core_kind").getValue() != "vector") continue;

      int64_t loadC = 0, storeC = 0, arithC = 0, mathC = 0, redC = 0, recC = 0, forC = 0, bcastC = 0, recIters = 10;
      double recEps = 1e-6, normEps = 1e-5, lossBeta = 1.0, lossEps = 1e-6;
      std::string recKind, redKinds, normKind, scanKind = "sum", lossKind;
      bool normW = false, normB = false, isSoft = false, logSoft = false, isScan = false, scanEx = false, scanRev = false, isLoss = false;

      if (auto a = fn->getAttrOfType<StringAttr>("tenon.recurrence_kind")) { recKind = a.getValue().str(); recC = 1; }
      if (auto a = fn->getAttrOfType<IntegerAttr>("tenon.recurrence_iters")) recIters = a.getInt();
      if (auto a = fn->getAttrOfType<FloatAttr>("tenon.recurrence_eps")) recEps = a.getValueAsDouble();

      fn.walk([&](Operation *op) {
        if (isa<LoadOp>(op)) ++loadC;
        else if (isa<StoreOp>(op)) ++storeC;
        else if (isa<BroadcastOp, ExpandDimsOp, SplatOp>(op)) ++bcastC;
        else if (isa<scf::ForOp>(op)) ++forC;
        else if (auto red = dyn_cast<ReduceOp>(op)) { ++redC; if (!redKinds.empty()) redKinds += ","; redKinds += red.getKind().str(); }
        else if (auto rec = dyn_cast<RecurrenceStepOp>(op)) { ++recC; recKind = rec.getKind().str(); recIters = rec.getNumIters(); recEps = rec.getEpsClamp().convertToDouble(); }
        else if (auto sm = dyn_cast<OnlineSoftmaxOp>(op)) { isSoft = true; logSoft = sm.getLogSoftmax(); }
        else if (auto wn = dyn_cast<WelfordNormOp>(op)) { normKind = wn.getKind().str(); normEps = wn.getEps().convertToDouble(); normW = wn.getHasWeight(); normB = wn.getHasBias(); }
        else if (auto sc = dyn_cast<ScanOp>(op)) { isScan = true; scanKind = sc.getKind().str(); scanEx = sc.getExclusive(); scanRev = sc.getReverse(); }
        else if (auto rsc = dyn_cast<RowScanOp>(op)) { isScan = true; scanKind = rsc.getOp().str(); scanEx = rsc.getExclusive(); scanRev = rsc.getReverse(); }
        else if (auto fl = dyn_cast<FusedLossOp>(op)) { isLoss = true; lossKind = fl.getKind().str(); lossBeta = fl.getBeta().convertToDouble(); lossEps = fl.getEps().convertToDouble(); }
        else if (op->getDialect()) {
          StringRef d = op->getDialect()->getNamespace();
          if (d == "arith") ++arithC; else if (d == "math") ++mathC;
        }
      });

      std::string vmode = (sched && sched.getAs<StringAttr>("vector_mode")) ? sched.getAs<StringAttr>("vector_mode").getValue().str()
                                                                            : (vectorMode == "simd" ? "simd" : "simt");
      bool isGroupNibble = sched && sched.getAs<BoolAttr>("group_nibble_dequant") && sched.getAs<BoolAttr>("group_nibble_dequant").getValue();
      bool isMix = sched && sched.getAs<BoolAttr>("strided_stream_mix") && sched.getAs<BoolAttr>("strided_stream_mix").getValue();
      bool isStreamBcast = sched && sched.getAs<BoolAttr>("stream_bcast_loop") && sched.getAs<BoolAttr>("stream_bcast_loop").getValue();
      bool isStreamRedMid = sched && sched.getAs<BoolAttr>("stream_reduce_mid") && sched.getAs<BoolAttr>("stream_reduce_mid").getValue();
      bool isStreamSoftMid = sched && sched.getAs<BoolAttr>("stream_softmax_mid") && sched.getAs<BoolAttr>("stream_softmax_mid").getValue();
      bool isInterleave2W = sched && sched.getAs<BoolAttr>("interleave2_w") && sched.getAs<BoolAttr>("interleave2_w").getValue();
      bool isGroupNorm2d = sched && sched.getAs<BoolAttr>("group_norm_2d") && sched.getAs<BoolAttr>("group_norm_2d").getValue();
      bool isStreamWide = sched && sched.getAs<BoolAttr>("stream_wide_row") && sched.getAs<BoolAttr>("stream_wide_row").getValue();
      bool isScf = sched && sched.getAs<BoolAttr>("general_scf_program") && sched.getAs<BoolAttr>("general_scf_program").getValue();
      bool is2D = sched && sched.getAs<BoolAttr>("general_2d_simt") && sched.getAs<BoolAttr>("general_2d_simt").getValue();

      bool midLogSumExp = false;
      if (isStreamSoftMid) {
        fn.walk([&](Operation *op) { if (isa<math::LogOp>(op)) logSoft = true; });
        if (forC == 2) midLogSumExp = true;
      }
      if (isGroupNorm2d) {
        llvm::SmallVector<BlockArgument> memArgs;
        for (BlockArgument a : fn.getArguments()) if (isa<MemRefType>(a.getType())) memArgs.push_back(a);
        fn.walk([&](LoadOp ld) {
          if (memArgs.size() >= 2 && ld.getBase() == memArgs[1]) normW = true;
          if (memArgs.size() >= 3 && ld.getBase() == memArgs[2]) normB = true;
        });
      }

      std::string wideKind;
      if (isStreamWide) {
        bool hasI64Mem = false, hasI64Store = false, hasAbs = false, hasExp = false, hasMul = false, hasSub = false;
        bool hasCmpF = false, hasSelect = false, hasMaxF = false;
        int64_t sumC = 0, maxC = 0, minC = 0, argMaxC = 0, argMinC = 0, outStoreC = 0, logC = 0;
        int64_t pid0DepLoads = 0, totalLoads = 0;
        llvm::SmallPtrSet<Value, 4> inMems;
        for (BlockArgument a : fn.getArguments()) {
          if (auto mt = dyn_cast<MemRefType>(a.getType()); mt && mt.getElementType().isInteger(64)) hasI64Mem = true;
        }
        auto dependsOnPid0 = [](Value root) -> bool {
          llvm::SmallPtrSet<Value, 32> vis;
          llvm::SmallVector<Value, 32> wl{root};
          while (!wl.empty()) {
            Value v = wl.pop_back_val();
            if (!vis.insert(v).second) continue;
            if (Operation *def = v.getDefiningOp()) {
              if (auto pid = dyn_cast<ProgramIdOp>(def); pid && pid.getAxis() == 0) return true;
              for (Value opr : def->getOperands()) wl.push_back(opr);
            }
          }
          return false;
        };
        fn.walk([&](Operation *op) {
          if (auto r = dyn_cast<ReduceOp>(op)) {
            if (r.getKind() == "sum") ++sumC;
            else if (r.getKind() == "max") ++maxC;
            else if (r.getKind() == "min") ++minC;
            else if (r.getKind() == "argmax") ++argMaxC;
            else if (r.getKind() == "argmin") ++argMinC;
          } else if (auto ld = dyn_cast<LoadOp>(op)) {
            inMems.insert(ld.getBase());
            ++totalLoads;
            if (dependsOnPid0(ld.getOffset())) ++pid0DepLoads;
          } else if (isa<math::AbsFOp>(op)) hasAbs = true;
          else if (isa<math::ExpOp>(op)) hasExp = true;
          else if (isa<math::LogOp>(op)) ++logC;
          else if (isa<arith::MulFOp>(op)) hasMul = true;
          else if (isa<arith::SubFOp>(op)) hasSub = true;
          else if (isa<arith::MaximumFOp>(op)) hasMaxF = true;
          else if (isa<arith::CmpFOp>(op)) hasCmpF = true;
          else if (isa<arith::SelectOp>(op)) hasSelect = true;
          else if (auto st = dyn_cast<StoreOp>(op)) {
            ++outStoreC;
            if (st.getValue().getType().isInteger(64)) hasI64Store = true;
          }
        });
        if (forC == 2 && maxC > 0 && hasExp && sumC > 0) {
          if (hasI64Mem && !hasI64Store && outStoreC >= 2) {
            wideKind = "cross_entropy_fwd_bwd";
          } else {
            bool hasDiv = false, hasRem = false;
            fn.walk([&](Operation *op) {
              if (isa<arith::DivFOp>(op)) hasDiv = true;
              if (isa<arith::RemSIOp, arith::RemUIOp>(op)) hasRem = true;
            });
            if (hasDiv && hasRem && hasSelect) wideKind = "causal_scale_softmax";
            else wideKind = hasDiv ? "softmax" : "log_softmax";
          }
        } else if (forC == 1 && maxC > 0 && hasExp && sumC > 0 && hasI64Mem && !hasI64Store) {
          wideKind = "cross_entropy_idx";
        } else if (forC == 1 && argMaxC > 0) {
          wideKind = "argmax";
        } else if (forC == 1 && argMinC > 0) {
          wideKind = "argmin";
        } else if (forC == 1 && sumC >= 2 && outStoreC >= 2) {
          wideKind = "mean_invstd";
        } else if (forC == 1 && sumC == 1 && inMems.size() == 2 && !hasI64Mem && hasAbs && hasCmpF && hasSelect) {
          wideKind = "smooth_l1_sum";
        } else if (forC == 1 && sumC == 1 && inMems.size() == 2 && !hasI64Mem && logC >= 1 && hasCmpF && hasSelect) {
          wideKind = (logC >= 2) ? "kl_div_log_in_sum" : "kl_div_sum";
        } else if (forC == 1 && sumC == 1 && inMems.size() == 2 && !hasI64Mem && hasMaxF && hasSub && hasMul) {
          wideKind = (totalLoads == 2 && pid0DepLoads == 1) ? "hinge_loss_1d_sum" : "hinge_loss_2d_sum";
        } else if (forC == 1 && sumC == 1 && hasMul && inMems.size() == 2 && !hasI64Mem) {
          wideKind = "gemv";
        } else if (maxC > 0) wideKind = "max";
        else if (minC > 0) wideKind = "min";
        else if (hasAbs) wideKind = "l1";
        else if (hasMul) wideKind = "sum_sq";
        else wideKind = "sum";
      }

      std::string pk = isGroupNibble ? "group_nibble_dequant" : isMix ? "strided_stream_mix" : isStreamBcast ? "stream_bcast" : isStreamRedMid ? "stream_reduce_mid" : isStreamSoftMid ? "stream_softmax_mid" : isInterleave2W ? "interleave2_w" : isGroupNorm2d ? "group_norm_2d" : isStreamWide ? "stream_wide_row"
                     : isScf ? "general_scf_program" : is2D ? "general_2d_simt" : recC > 0 ? ("recurrence_" + recKind)
                     : !normKind.empty() ? ("norm_" + normKind) : isSoft ? (logSoft ? "log_softmax" : "online_softmax")
                     : isScan ? ("scan_" + scanKind) : isLoss ? ("loss_" + lossKind)
                     : redC > 0 ? "reduction" : bcastC > 0 ? "broadcast_elementwise" : "elementwise";
      std::string reason = "lowered general MLIR vector graph (" + pk + ", " + std::to_string(loadC) + " loads, " +
                           std::to_string(storeC) + " stores, " + std::to_string(arithC + mathC) + " compute ops)";

      fn->setAttr("ascend950.vector_plan", b.getDictionaryAttr({
          b.getNamedAttr("vector_mode", b.getStringAttr(vmode)), b.getNamedAttr("pattern_kind", b.getStringAttr(pk)),
          b.getNamedAttr("wide_row_kind", b.getStringAttr(wideKind)),
          b.getNamedAttr("load_count", b.getI64IntegerAttr(loadC)), b.getNamedAttr("store_count", b.getI64IntegerAttr(storeC)),
          b.getNamedAttr("broadcast_count", b.getI64IntegerAttr(bcastC)), b.getNamedAttr("arith_op_count", b.getI64IntegerAttr(arithC)),
          b.getNamedAttr("math_op_count", b.getI64IntegerAttr(mathC)), b.getNamedAttr("reduce_count", b.getI64IntegerAttr(redC)),
          b.getNamedAttr("reduce_kinds", b.getStringAttr(redKinds)), b.getNamedAttr("recurrence_count", b.getI64IntegerAttr(recC)),
          b.getNamedAttr("recurrence_kind", b.getStringAttr(recKind)), b.getNamedAttr("recurrence_iters", b.getI64IntegerAttr(recIters)),
          b.getNamedAttr("recurrence_eps", b.getF64FloatAttr(recEps)), b.getNamedAttr("norm_kind", b.getStringAttr(normKind)),
          b.getNamedAttr("norm_eps", b.getF64FloatAttr(normEps)), b.getNamedAttr("norm_has_weight", b.getBoolAttr(normW)),
          b.getNamedAttr("norm_has_bias", b.getBoolAttr(normB)), b.getNamedAttr("log_softmax", b.getBoolAttr(logSoft)),
          b.getNamedAttr("mid_logsumexp", b.getBoolAttr(midLogSumExp)),
          b.getNamedAttr("scan_kind", b.getStringAttr(scanKind)), b.getNamedAttr("scan_exclusive", b.getBoolAttr(scanEx)),
          b.getNamedAttr("scan_reverse", b.getBoolAttr(scanRev)), b.getNamedAttr("loss_kind", b.getStringAttr(lossKind)),
          b.getNamedAttr("loss_beta", b.getF64FloatAttr(lossBeta)), b.getNamedAttr("loss_eps", b.getF64FloatAttr(lossEps)),
          b.getNamedAttr("scf_for_count", b.getI64IntegerAttr(forC)), b.getNamedAttr("decision_branch", b.getStringAttr(vmode + "_" + pk)),
          b.getNamedAttr("reason", b.getStringAttr(reason)),
      }));
    }
  }
};
} // namespace
std::unique_ptr<Pass> mlir::tenon::ascend950::createAscend950GeneralVectorLowerPass(std::string m) { return std::make_unique<Ascend950GeneralVectorLowerPass>(std::move(m)); }
