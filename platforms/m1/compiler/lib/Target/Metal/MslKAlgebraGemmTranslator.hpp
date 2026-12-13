#pragma once

#include "MslScalarTranslator.hpp"

#include "mlir/Dialect/Func/IR/FuncOps.h"

#include <optional>

namespace tenon::m1::detail {

/// Translate a func.func containing KAlgebra-scheduled GEMM ops
/// (tenon_hl.dot, tenon_hl.grouped_gemm, tenon_hl.quant_dot) into peak M1 Max
/// simdgroup_matrix MSL. Returns std::nullopt if funcOp does not match.
std::optional<TranslateResult>
tryTranslateKAlgebraGemmFunc(mlir::func::FuncOp funcOp,
                             const CompileOptions &opts);

} // namespace tenon::m1::detail
