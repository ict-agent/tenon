#pragma once

#include "tenon-amd/AmdPasses.hpp"

#ifdef TENON_AMD_HAS_MLIR
#include "mlir/Pass/Pass.h"
#include <memory>

namespace tenon::amd {

// --- Workstream 1: Dense GEMM & FP8 Extracted Passes ---
std::unique_ptr<mlir::Pass> createAmdXcdSwizzlePass(const AmdTargetSpec &spec,
                                                    const CompileOptions &opts);
std::unique_ptr<mlir::Pass> createAmdMfmaRegisterPlanPass(const AmdTargetSpec &spec,
                                                        const CompileOptions &opts);
std::unique_ptr<mlir::Pass> createAmdKLoopSoftwarePipelinePass(const AmdTargetSpec &spec,
                                                              const CompileOptions &opts);

// --- Workstream 2: FlashAttention-2, GQA Decode & Sparse Extracted Passes ---
std::unique_ptr<mlir::Pass> createAmdOnlineAttnLiftPass(const AmdTargetSpec &spec,
                                                        const CompileOptions &opts);
std::unique_ptr<mlir::Pass> createAmdMfmaDualityPass(const AmdTargetSpec &spec,
                                                    const CompileOptions &opts);
std::unique_ptr<mlir::Pass> createAmdSparseLoopPrunePass(const AmdTargetSpec &spec,
                                                         const CompileOptions &opts);
std::unique_ptr<mlir::Pass> createAmdGqaXcdCoschedulePass(const AmdTargetSpec &spec,
                                                          const CompileOptions &opts);

// --- Workstream 3: Grouped FusedMoE & FP8 Block-Scale Extracted Passes ---
std::unique_ptr<mlir::Pass> createAmdRaggedExpertSchedulePass(const AmdTargetSpec &spec,
                                                             const CompileOptions &opts);
std::unique_ptr<mlir::Pass> createAmdDualDotSwiGLUFusionPass(const AmdTargetSpec &spec,
                                                             const CompileOptions &opts);
std::unique_ptr<mlir::Pass> createAmdBlockScaleDequantPass(const AmdTargetSpec &spec,
                                                           const CompileOptions &opts);

// --- Workstream 4: Implicit-GEMM Conv2D & mHC Extracted Passes ---
std::unique_ptr<mlir::Pass> createAmdImplicitGemmGatherHoistPass(const AmdTargetSpec &spec,
                                                                 const CompileOptions &opts);
std::unique_ptr<mlir::Pass> createAmdSmallMatrixRegResidentPass(const AmdTargetSpec &spec,
                                                                const CompileOptions &opts);
std::unique_ptr<mlir::Pass> createAmdVectorStreamFusePass(const AmdTargetSpec &spec,
                                                          const CompileOptions &opts);

} // namespace tenon::amd
#endif
