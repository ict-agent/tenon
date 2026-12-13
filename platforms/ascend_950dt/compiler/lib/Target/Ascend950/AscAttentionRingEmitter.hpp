#pragma once

#include "AscEmitterBase.hpp"
#include "mlir/Dialect/Func/IR/FuncOps.h"

namespace tenon::ascend950 {

/// Emits standalone Ascend 950DT (dav-3510) .asc C++ source from ascend950.layout_plan
/// (Proof-7 NZ16 QK^T + ND PV attention rings, Law-13 Cube GQA decode, and ND fallback).
EmitterResult emitAscAttentionRingKernel(mlir::func::FuncOp fn);

} // namespace tenon::ascend950
