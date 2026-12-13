#pragma once

#include "MslScalarTranslator.hpp"

#include "mlir/Dialect/Func/IR/FuncOps.h"

#include <optional>

namespace tenon::m1::detail {

/// Translate a func.func containing one of the fused M2 TenonHL ops
/// (online_softmax, welford_norm, row_scan, pool, fused_loss) into optimized MSL.
/// Returns std::nullopt if funcOp contains none of those ops.
std::optional<TranslateResult>
tryTranslateReduceNormFunc(mlir::func::FuncOp funcOp,
                           const CompileOptions &opts);

} // namespace tenon::m1::detail
