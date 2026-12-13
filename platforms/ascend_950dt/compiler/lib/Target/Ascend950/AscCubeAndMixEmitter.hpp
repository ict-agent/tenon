#pragma once

#include "AscEmitterBase.hpp"
#include "mlir/Dialect/Func/IR/FuncOps.h"

namespace tenon::ascend950 {

EmitterResult emitAscCubeAndMixKernel(mlir::func::FuncOp fn);

} // namespace tenon::ascend950
