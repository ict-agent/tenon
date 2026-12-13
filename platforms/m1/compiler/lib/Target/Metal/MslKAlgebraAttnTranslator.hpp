#pragma once

#include "MslTelemetry.hpp"

#include "mlir/Dialect/Func/IR/FuncOps.h"

#include <cstdint>
#include <optional>
#include <string>

namespace tenon::m1::detail {

std::optional<TranslateResult>
tryTranslateKAlgebraAttnFunc(mlir::func::FuncOp funcOp,
                             const CompileOptions &opts);

// Online-softmax attention forward recovered from explicit tile-SSA. Base and
// row-stride expressions are MSL `long` expressions over kernel parameters
// and the head coordinates m1_b / m1_hq / m1_hkv.
struct LiftedAttnFwdSpec {
  unsigned qArg = 0, kArg = 0, vArg = 0, oArg = 0;
  std::optional<unsigned> alibiArg;
  std::string lqExpr, lkvExpr, scaleExpr, causalShiftExpr, contigGuard;
  std::string softcapExpr, windowExpr;
  std::string qBaseExpr, kBaseExpr, vBaseExpr, oBaseExpr;
  std::string qRsExpr, kRsExpr, vRsExpr, oRsExpr;
  int64_t headDim = 0, numQHeads = 0, kvGroupSize = 1;
  uint32_t bm = 0, bn = 0, numSg = 0;
  bool causal = false;
};

// Returns nullopt when the lifted shape has no specialized SGMM schedule.
std::optional<TranslateResult>
emitLiftedAttnFwd(mlir::func::FuncOp funcOp, const LiftedAttnFwdSpec &spec,
                  const CompileOptions &opts);

} // namespace tenon::m1::detail
