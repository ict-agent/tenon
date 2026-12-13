#pragma once

#include "MslTelemetry.hpp"

#include "mlir/Dialect/Func/IR/FuncOps.h"

#include <optional>

namespace tenon::m1::detail {

std::optional<TranslateResult>
tryTranslateKAlgebraConvFunc(mlir::func::FuncOp funcOp,
                             const CompileOptions &opts);

} // namespace tenon::m1::detail
