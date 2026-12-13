#pragma once

#include "MslBuilder.hpp"
#include "tenon-mlir/Dialects/TenonHL/TenonHLOps.h"
#include "tenon-mlir/Passes/ContiguityAnalysis.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

#include <cstdint>
#include <functional>
#include <optional>
#include <string>

namespace tenon::m1::detail {

std::string axisMember(int32_t axis);
bool isTensorValue(mlir::Value v);
llvm::SmallVector<int64_t, 4> getTensorShape(mlir::Type ty);
int64_t getTensorNumElements(mlir::Type ty);
mlir::Type getElemType(mlir::Type ty);
uint32_t chooseThreadgroupSize(int64_t numWorkItems, mlir::func::FuncOp funcOp);
std::string inlineConstantLiteral(mlir::arith::ConstantOp cst);
bool isBaseMemRefAligned16(mlir::func::FuncOp funcOp, mlir::Value base);

std::optional<std::string>
emitArithOrMathExprFromStrings(mlir::Operation *op,
                               llvm::ArrayRef<std::string> ops,
                               int64_t vecWidth, MslBuilder &b,
                               std::string &err, bool fastMath = false);

std::optional<std::string>
emitArithOrMathExpr(mlir::Operation *op,
                    const std::function<std::string(mlir::Value)> &getVal,
                    int64_t vecWidth, MslBuilder &b, std::string &err,
                    bool fastMath = false);

std::string evalInvariantScalar(
    mlir::Value v, const std::function<std::string(mlir::Value)> &getScalar,
    int depth = 0);

std::string buildLane0OffsetExpr(
    const mlir::tenon::Contiguity1D &contig, mlir::Type offsetElemTy,
    const std::string &elemBaseExpr,
    const std::function<std::string(mlir::Value)> &getScalar);

std::optional<std::string> buildAllLanesTrueCond(
    mlir::Value maskVal, int64_t vecWidth, const std::string &elemBaseExpr,
    const std::function<std::string(mlir::Value)> &getScalar,
    const llvm::DenseMap<mlir::Value, std::string> *hoistedLane0 = nullptr,
    int depth = 0);

std::string emitAtomicAddCall(mlir::tenon::hl::AtomicAddOp op, MslBuilder &b,
                              const std::string &baseExpr,
                              const std::string &offExpr,
                              const std::string &valExpr);

std::string vecHorizontalReduce(llvm::StringRef kind, const std::string &v,
                                int64_t W);

void emitCooperativeScan1D(MslBuilder &b, uint32_t tgSize, int64_t nElems,
                           const std::string &smemBytesName,
                           llvm::StringRef kind, bool exclusive, bool reverse,
                           mlir::Type elemTy, const std::string &inArrVar,
                           const std::string &outArrVar, int &varCounter);

} // namespace tenon::m1::detail
