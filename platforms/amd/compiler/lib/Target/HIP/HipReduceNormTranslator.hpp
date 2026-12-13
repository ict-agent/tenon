#pragma once

#include "HipBuilder.hpp"
#include "tenon-amd/AmdTargetSpec.hpp"
#include "tenon-amd/TenonAmdPipeline.hpp"

#ifdef TENON_AMD_HAS_MLIR
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include <optional>

namespace tenon::amd::detail {

// Attempt to translate a func.func containing TenonHL reduction/norm/pool/scan/loss
// macro-ops (or tenon.reduce_axis) into Wave64-safe HIP C++.
std::optional<TranslateResult>
try_translate_reduce_norm_func(mlir::func::FuncOp entry,
                               const AmdTargetSpec &spec,
                               const CompileOptions &opts);

} // namespace tenon::amd::detail
#endif
