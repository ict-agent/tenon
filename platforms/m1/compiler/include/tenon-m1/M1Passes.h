#ifndef TENON_M1_PASSES_H
#define TENON_M1_PASSES_H

#include "mlir/Pass/Pass.h"
#include "llvm/ADT/StringRef.h"
#include <memory>

namespace mlir::tenon {

std::unique_ptr<mlir::Pass> createM1MatmulSchedulePass();
std::unique_ptr<mlir::Pass>
createM1MatmulSchedulePass(llvm::StringRef target);
std::unique_ptr<mlir::Pass> createM1ConvSchedulePass();
std::unique_ptr<mlir::Pass>
createM1ConvSchedulePass(llvm::StringRef target);
std::unique_ptr<mlir::Pass> createM1AttnSchedulePass();
std::unique_ptr<mlir::Pass>
createM1AttnSchedulePass(llvm::StringRef target);

} // namespace mlir::tenon

#endif // TENON_M1_PASSES_H
