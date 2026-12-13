#pragma once

#include "MslBuilder.hpp"
#include "MslTelemetry.hpp"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Value.h"
#include "llvm/ADT/DenseMap.h"

#include <cstdint>
#include <string>
#include <vector>

namespace tenon::m1::detail {

enum class Role2D { Scalar, Row, Col, Tile2D, Unknown };

llvm::DenseMap<mlir::Value, Role2D> inferRoles2D(mlir::func::FuncOp funcOp,
                                                 int64_t R, int64_t C,
                                                 bool is2D,
                                                 bool hasReduceAxis1);

bool isReduceCols(mlir::Operation *redOpGeneric,
                  const llvm::DenseMap<mlir::Value, Role2D> &roles, bool is2D);

bool canUseLockstepReducePath(
    mlir::func::FuncOp funcOp, int64_t R, int64_t C, bool is2D,
    const llvm::DenseMap<mlir::Value, Role2D> &roles);

bool emitLockstepReduceFunc(
    mlir::func::FuncOp funcOp, const CompileOptions &opts, bool fastMath,
    bool hasMultiD, int64_t block1D, int64_t dimM, int64_t dimN,
    bool hasReduceAxis0, bool hasReduceAxis1, BuiltinUsage builtins,
    const llvm::DenseMap<mlir::Value, Role2D> &roles2D,
    const std::vector<ParamSlot> &slots,
    const llvm::DenseMap<mlir::Value, std::string> &baseEnv, MslBuilder &b,
    LaunchSpec &spec, bool &fastLoopEmitted, int &varCounter,
    std::string &error);

} // namespace tenon::m1::detail
