#pragma once

#include "HipBuilder.hpp"
#include "tenon-amd/AmdTargetSpec.hpp"
#include "tenon-amd/TenonAmdPipeline.hpp"

#ifdef TENON_AMD_HAS_MLIR
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include <optional>

namespace tenon::amd::detail {

// Structural lowering hooks invoked by HipTilePipelineTranslator on MLIR IR
// annotated and transformed by AmdExtractedPasses. Return std::nullopt if the
// function does not carry the matching structural plan, letting generic
// TilePipelineTranslator handle it.

std::optional<TranslateResult> try_emit_structured_gemm_func(
    mlir::func::FuncOp entry, const AmdTargetSpec &spec,
    const CompileOptions &opts);

std::optional<TranslateResult> try_emit_structured_attn_func(
    mlir::func::FuncOp entry, const AmdTargetSpec &spec,
    const CompileOptions &opts);

std::optional<TranslateResult> try_emit_structured_moe_func(
    mlir::func::FuncOp entry, const AmdTargetSpec &spec,
    const CompileOptions &opts);

std::optional<TranslateResult> try_emit_structured_conv_mhc_func(
    mlir::func::FuncOp entry, const AmdTargetSpec &spec,
    const CompileOptions &opts);

} // namespace tenon::amd::detail
#endif
