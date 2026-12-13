#pragma once

#include "HipBuilder.hpp"
#include "tenon-amd/AmdTargetSpec.hpp"
#include "tenon-amd/TenonAmdPipeline.hpp"

#ifdef TENON_AMD_HAS_MLIR
#include "mlir/Dialect/Func/IR/FuncOps.h"

namespace tenon::amd::detail {

// Translate an MLIR func.func containing scalar, Arith/Math, SCF, and 1D/ND TenonHL
// tile/reduce ops into Wave64-safe HIP C++ with optional 128-bit float4 SLP fast path.
TranslateResult translate_mlir_scalar_func(mlir::func::FuncOp entry,
                                           const AmdTargetSpec &spec,
                                           const CompileOptions &opts);

} // namespace tenon::amd::detail
#endif
