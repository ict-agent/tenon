#pragma once

#include "MslTelemetry.hpp"

#include "mlir/Dialect/Func/IR/FuncOps.h"

#include <optional>

namespace tenon::m1::detail {

// Recognizes the explicit online-softmax attention forward idiom purely from
// tile-SSA dataflow (Q tile load, one KV loop carrying (m, l, acc) with
// dot(Q, K^T) -> row max/exp/sum -> dot(P, V, acc * alpha), normalized store)
// and lowers it to the specialized attention SGMM schedules. Returns nullopt
// when the kernel does not match or lifting is disabled.
std::optional<TranslateResult>
tryLiftOnlineAttentionFunc(mlir::func::FuncOp funcOp,
                           const CompileOptions &opts);

} // namespace tenon::m1::detail
