#pragma once

#include "MslTelemetry.hpp"

#include "mlir/Dialect/Func/IR/FuncOps.h"

namespace tenon::m1::detail {

TranslateResult translateFuncToMsl(mlir::func::FuncOp funcOp,
                                   const CompileOptions &opts);

} // namespace tenon::m1::detail
