#pragma once

#include "tenon-amd/AmdPasses.hpp"

#ifdef TENON_AMD_HAS_MLIR
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/Pass.h"
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace tenon::amd {

// Per-op KernelBench MLIR 18 scheduling and SLP analysis passes for AMD CDNA2/CDNA3.
// Each pass inspects TenonHL/KAlgebra/SCF/Arith ops on func.func, computes hardware
// cost-modeled schedules respecting the 32 KiB Wave64 LDS occupancy cliff and
// MFMA/VALU/coalesced-bandwidth tradeoffs, attaches DictionaryAttr contracts, and
// records PassTelemetry v1 entries onto func.func attribute "tenon.pass_events".

std::unique_ptr<mlir::Pass> createAmdKbGemmSchedulePass(const AmdTargetSpec &spec,
                                                      const CompileOptions &opts);

std::unique_ptr<mlir::Pass> createAmdKbConvSchedulePass(const AmdTargetSpec &spec,
                                                      const CompileOptions &opts);

std::unique_ptr<mlir::Pass> createAmdKbReduceNormSchedulePass(const AmdTargetSpec &spec,
                                                            const CompileOptions &opts);

std::unique_ptr<mlir::Pass> createAmdKbSlpAnalysisPass(const AmdTargetSpec &spec,
                                                     const CompileOptions &opts);

bool run_amd_kb_mlir_and_translate(
    const std::string &mlir_text, const AmdTargetSpec &spec,
    const CompileOptions &opts, std::vector<PassEventRecord> &events,
    std::string &pre_ir, std::string &post_ir, bool &handled_by_kb,
    const std::function<bool(mlir::func::FuncOp, std::string &)> &translate_cb,
    std::string &error);

} // namespace tenon::amd
#endif
