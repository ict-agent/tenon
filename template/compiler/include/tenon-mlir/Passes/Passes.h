#ifndef TENON_MLIR_PASSES_PASSES_H
#define TENON_MLIR_PASSES_PASSES_H

#include "mlir/Pass/Pass.h"
#include "llvm/ADT/StringRef.h"
#include <memory>

namespace mlir::tenon {

std::unique_ptr<mlir::Pass> createStructurePruningPass();
std::unique_ptr<mlir::Pass> createEpilogueCostFusionPass();
std::unique_ptr<mlir::Pass>
createEpilogueCostFusionPass(llvm::StringRef target);
std::unique_ptr<mlir::Pass> createLowerToKAlgebraPass();
std::unique_ptr<mlir::Pass> createKAlgebraPipelinePass();
std::unique_ptr<mlir::Pass> createContiguityVec4Pass();
std::unique_ptr<mlir::Pass> createOccupancyCliffCostPass();
std::unique_ptr<mlir::Pass>
createOccupancyCliffCostPass(llvm::StringRef target);
std::unique_ptr<mlir::Pass>
createOccupancyCliffCostPass(llvm::StringRef target, bool inferDotStaging);
std::unique_ptr<mlir::Pass> createAlgebraicNormFoldPass();
std::unique_ptr<mlir::Pass>
createAlgebraicNormFoldPass(llvm::StringRef target);

void registerTenonPasses();

} // namespace mlir::tenon

#endif // TENON_MLIR_PASSES_PASSES_H
