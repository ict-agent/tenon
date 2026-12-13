#include "tenon-mlir/Passes/Passes.h"
#include "tenon-mlir/Dialects/TenonHL/TenonHLDialect.h"
#include "tenon-mlir/Dialects/TenonHL/TenonHLOps.h"
#include "tenon-mlir/Target/TargetSpec.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"

using namespace mlir;
using namespace mlir::tenon;
using namespace mlir::tenon::hl;

namespace {

struct EpilogueCostFusionPass
    : public PassWrapper<EpilogueCostFusionPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(EpilogueCostFusionPass)

  EpilogueCostFusionPass() = default;
  explicit EpilogueCostFusionPass(llvm::StringRef targetName) {
    target = targetName.str();
  }
  EpilogueCostFusionPass(const EpilogueCostFusionPass &other)
      : PassWrapper(other) {}

  Option<std::string> target{
      *this, "target",
      llvm::cl::desc("Target architecture: amd|mi210|m1|hygon_dcu|ascend_910b3|ascend_950dt|nv_pro6000|nv_a100"),
      llvm::cl::init("amd")};

  StringRef getArgument() const final { return "tenon-epilogue-cost-fusion"; }
  StringRef getDescription() const final {
    return "Enforce target SRAM hard limits and occupancy cliffs while preserving full epilogue DAGs";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<TenonHLDialect, func::FuncDialect>();
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    auto specOpt = lookupTargetSpec(target);
    if (!specOpt) {
      module.emitError("unknown target '")
          << target
          << "'; expected one of amd, mi210, m1, hygon_dcu, ascend_910b3, ascend_950dt, nv_pro6000, nv_a100";
      signalPassFailure();
      return;
    }
    const TargetSpec spec = *specOpt;
    OpBuilder builder(&getContext());
    bool failed = false;

    module.walk([&](EpilogueFuseOp op) {
      int64_t reqBytes = op.getRequiredSramBytes();
      if (reqBytes > spec.hardSramBytes) {
        op.emitError("epilogue requires ")
            << reqBytes << " bytes of SRAM/LDS/UB, exceeding target '"
            << spec.name << "' hard limit of " << spec.hardSramBytes
            << " bytes";
        failed = true;
        return;
      }

      StringRef decision;
      int64_t effectiveSramBytes = 0;
      if (reqBytes <= spec.occupancyCliffBytes) {
        decision = "fused_in_sram";
        effectiveSramBytes = reqBytes;
      } else {
        decision = "register_fallback_avoid_cliff";
        effectiveSramBytes = 0;
      }

      // Preserve every dag_ops element verbatim; attach cost-model decision.
      op->setAttr("tenon.fusion_decision", builder.getStringAttr(decision));
      op->setAttr("tenon.effective_sram_bytes",
                  builder.getI64IntegerAttr(effectiveSramBytes));
      op->setAttr("tenon.target", builder.getStringAttr(spec.name));
      op->setAttr("tenon.preserved_dag_op_count",
                  builder.getI64IntegerAttr(
                      static_cast<int64_t>(op.getDagOps().size())));

      if (auto funcOp = op->getParentOfType<func::FuncOp>()) {
        funcOp->setAttr("tenon.fusion_decision",
                        builder.getStringAttr(decision));
        funcOp->setAttr("tenon.effective_sram_bytes",
                        builder.getI64IntegerAttr(effectiveSramBytes));
      }
    });

    if (failed)
      signalPassFailure();
  }
};

} // namespace

std::unique_ptr<Pass> mlir::tenon::createEpilogueCostFusionPass() {
  return std::make_unique<EpilogueCostFusionPass>();
}

std::unique_ptr<Pass>
mlir::tenon::createEpilogueCostFusionPass(llvm::StringRef target) {
  return std::make_unique<EpilogueCostFusionPass>(target);
}
