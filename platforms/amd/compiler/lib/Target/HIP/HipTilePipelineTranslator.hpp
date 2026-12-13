#pragma once

#include "HipBuilder.hpp"
#include "tenon-amd/AmdTargetSpec.hpp"
#include "tenon-amd/TenonAmdPipeline.hpp"

#ifdef TENON_AMD_HAS_MLIR
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include <optional>

namespace tenon::amd::detail {

// Translates general explicit Triton+TLX MLIR kernels containing `tenon_hl.dot`
// (and general 2D tile loops / online-softmax / paged-gather patterns) into
// Wave64 CDNA2/CDNA3 MFMA HIP C++ kernels with bounded <=32 KiB LDS and
// zero local scratch spills.
std::optional<TranslateResult> try_translate_hip_tile_pipeline_func(
    mlir::func::FuncOp entry, const AmdTargetSpec &spec,
    const CompileOptions &opts);

} // namespace tenon::amd::detail
#endif
