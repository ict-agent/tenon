#include "tenon-mlir/Passes/Passes.h"
#include "mlir/Pass/PassRegistry.h"

void mlir::tenon::registerTenonPasses() {
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> {
    return createStructurePruningPass();
  });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> {
    return createEpilogueCostFusionPass();
  });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> {
    return createLowerToKAlgebraPass();
  });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> {
    return createKAlgebraPipelinePass();
  });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> {
    return createContiguityVec4Pass();
  });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> {
    return createOccupancyCliffCostPass();
  });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> {
    return createAlgebraicNormFoldPass();
  });
}
