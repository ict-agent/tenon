#pragma once

#include "HipBuilder.hpp"

#ifdef TENON_AMD_HAS_MLIR
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include <optional>

namespace tenon::amd::detail {

std::optional<TranslateResult> try_translate_kb_gemm_conv_func(
    mlir::func::FuncOp entry, const AmdTargetSpec &spec,
    const CompileOptions &opts);

} // namespace tenon::amd::detail
#endif
