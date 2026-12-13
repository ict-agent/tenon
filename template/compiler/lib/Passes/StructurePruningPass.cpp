#include "tenon-mlir/Passes/Passes.h"
#include "tenon-mlir/Dialects/TenonHL/TenonHLDialect.h"
#include "tenon-mlir/Dialects/TenonHL/TenonHLOps.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"

using namespace mlir;
using namespace mlir::tenon;
using namespace mlir::tenon::hl;

namespace {

struct StructurePruningPass
    : public PassWrapper<StructurePruningPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(StructurePruningPass)

  StructurePruningPass() = default;
  StructurePruningPass(const StructurePruningPass &other) : PassWrapper(other) {}

  StringRef getArgument() const final { return "tenon-structure-pruning"; }
  StringRef getDescription() const final {
    return "Verify structural sparsity contracts and reject unsound output_where K-loop pruning";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<TenonHLDialect, func::FuncDialect>();
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    OpBuilder builder(&getContext());
    bool failed = false;

    module.walk([&](StructurePruneOp op) {
      StringRef maskSource = op.getMaskSource();
      if (maskSource == "output_where") {
        op.emitError("cannot clip reduction loop based on 'output_where' "
                     "mask_source: output-only where masks do not imply zero "
                     "input tiles on dense A @ B; require 'input_structure'");
        failed = true;
        return;
      }
      if (maskSource != "input_structure") {
        op.emitError("unsupported mask_source '")
            << maskSource << "'; expected 'input_structure'";
        failed = true;
        return;
      }

      StringRef kind = op.getKind();
      StringRef skipRule;
      StringRef skipRegion;
      if (kind == "causal" || kind == "triangular_lower") {
        skipRule = "k_hi = min(k_tiles, row_tile + diag_offset + 1)";
        skipRegion = "upper_triangle";
      } else if (kind == "triangular_upper") {
        skipRule = "k_lo = max(0, row_tile + diag_offset)";
        skipRegion = "lower_triangle";
      } else if (kind == "block_sparse") {
        skipRule = "k_range = active_block_mask(row_tile, diag_offset)";
        skipRegion = "inactive_blocks";
      } else {
        op.emitError("unsupported structure_prune kind '")
            << kind
            << "'; expected causal, triangular_lower, triangular_upper, or "
               "block_sparse";
        failed = true;
        return;
      }

      op->setAttr("tenon.pruned_verified", builder.getBoolAttr(true));
      op->setAttr("tenon.prune_rule", builder.getStringAttr(skipRule));
      op->setAttr("tenon.prune_skip_region", builder.getStringAttr(skipRegion));
      op->setAttr("tenon.prune_diag_offset",
                  builder.getI64IntegerAttr(op.getDiagOffset()));

      if (auto funcOp = op->getParentOfType<func::FuncOp>()) {
        funcOp->setAttr("tenon.pruned_verified", builder.getBoolAttr(true));
        funcOp->setAttr("tenon.prune_kind", builder.getStringAttr(kind));
        funcOp->setAttr("tenon.prune_rule", builder.getStringAttr(skipRule));
      }
    });

    if (failed)
      signalPassFailure();
  }
};

} // namespace

std::unique_ptr<Pass> mlir::tenon::createStructurePruningPass() {
  return std::make_unique<StructurePruningPass>();
}
