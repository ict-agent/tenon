#pragma once

#include "tenon-mlir/Dialects/TenonHL/TenonHLOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "llvm/ADT/SmallVector.h"

#include <cstdint>
#include <optional>

namespace mlir::tenon {

struct Contiguity1D {
  int64_t blockSize = 0;
  int64_t arangeStart = 0;
  llvm::SmallVector<Value, 4> addTerms;
  llvm::SmallVector<Value, 4> subTerms;
};

inline bool knownDivisibleBy(Value v, int64_t w, int depth = 0) {
  if (w <= 1)
    return true;
  if (!v || depth > 16)
    return false;

  if (auto arg = mlir::dyn_cast<BlockArgument>(v)) {
    Block *owner = arg.getOwner();
    if (!owner)
      return false;
    Operation *parentOp = owner->getParentOp();
    if (auto funcOp = mlir::dyn_cast_or_null<func::FuncOp>(parentOp)) {
      auto divAttr = funcOp.getArgAttrOfType<IntegerAttr>(
          arg.getArgNumber(), "tenon.divisible_by");
      if (!divAttr) {
        divAttr = funcOp.getArgAttrOfType<IntegerAttr>(
            arg.getArgNumber(), "tenon.divisible");
      }
      if (divAttr) {
        int64_t d = divAttr.getInt();
        return d > 0 && (d % w == 0);
      }
      return false;
    }
    if (auto forOp = mlir::dyn_cast_or_null<scf::ForOp>(parentOp)) {
      if (arg == forOp.getInductionVar()) {
        return knownDivisibleBy(forOp.getLowerBound(), w, depth + 1) &&
               knownDivisibleBy(forOp.getStep(), w, depth + 1);
      }
    }
    return false;
  }

  Operation *def = v.getDefiningOp();
  if (!def)
    return false;

  if (auto cst = mlir::dyn_cast<arith::ConstantOp>(def)) {
    if (auto intAttr = mlir::dyn_cast<IntegerAttr>(cst.getValue()))
      return (intAttr.getInt() % w) == 0;
    if (auto dense = mlir::dyn_cast<DenseElementsAttr>(cst.getValue())) {
      if (dense.isSplat() && mlir::isa<IntegerType>(dense.getElementType()))
        return (dense.getSplatValue<APInt>().getSExtValue() % w) == 0;
    }
    return false;
  }
  if (auto splat = mlir::dyn_cast<hl::SplatOp>(def))
    return knownDivisibleBy(splat.getInput(), w, depth + 1);
  if (auto bc = mlir::dyn_cast<hl::BroadcastOp>(def))
    return knownDivisibleBy(bc.getInput(), w, depth + 1);
  if (auto ed = mlir::dyn_cast<hl::ExpandDimsOp>(def))
    return knownDivisibleBy(ed.getInput(), w, depth + 1);
  if (auto ext = mlir::dyn_cast<arith::ExtSIOp>(def))
    return knownDivisibleBy(ext.getIn(), w, depth + 1);
  if (auto ext = mlir::dyn_cast<arith::ExtUIOp>(def))
    return knownDivisibleBy(ext.getIn(), w, depth + 1);
  if (auto cast = mlir::dyn_cast<arith::IndexCastOp>(def))
    return knownDivisibleBy(cast.getIn(), w, depth + 1);
  if (auto cast = mlir::dyn_cast<arith::IndexCastUIOp>(def))
    return knownDivisibleBy(cast.getIn(), w, depth + 1);
  if (auto muli = mlir::dyn_cast<arith::MulIOp>(def)) {
    return knownDivisibleBy(muli.getLhs(), w, depth + 1) ||
           knownDivisibleBy(muli.getRhs(), w, depth + 1);
  }
  if (auto addi = mlir::dyn_cast<arith::AddIOp>(def)) {
    return knownDivisibleBy(addi.getLhs(), w, depth + 1) &&
           knownDivisibleBy(addi.getRhs(), w, depth + 1);
  }
  if (auto subi = mlir::dyn_cast<arith::SubIOp>(def)) {
    return knownDivisibleBy(subi.getLhs(), w, depth + 1) &&
           knownDivisibleBy(subi.getRhs(), w, depth + 1);
  }
  if (auto shli = mlir::dyn_cast<arith::ShLIOp>(def)) {
    if (auto rhsCst = shli.getRhs().getDefiningOp<arith::ConstantOp>()) {
      if (auto intAttr = mlir::dyn_cast<IntegerAttr>(rhsCst.getValue())) {
        int64_t shift = intAttr.getInt();
        if (shift >= 0 && shift < 62 && ((int64_t{1} << shift) % w == 0))
          return true;
      }
    }
    return knownDivisibleBy(shli.getLhs(), w, depth + 1);
  }
  return false;
}

inline bool isLaneInvariant(Value v, int depth = 0) {
  if (!v || depth > 16)
    return false;
  if (!mlir::isa<TensorType>(v.getType()))
    return true;

  Operation *def = v.getDefiningOp();
  if (!def)
    return false;
  if (mlir::isa<hl::SplatOp>(def))
    return true;
  if (auto cst = mlir::dyn_cast<arith::ConstantOp>(def)) {
    if (auto dense = mlir::dyn_cast<DenseElementsAttr>(cst.getValue()))
      return dense.isSplat();
    return false;
  }
  if (auto ext = mlir::dyn_cast<arith::ExtSIOp>(def))
    return isLaneInvariant(ext.getIn(), depth + 1);
  if (auto ext = mlir::dyn_cast<arith::ExtUIOp>(def))
    return isLaneInvariant(ext.getIn(), depth + 1);
  if (auto trunc = mlir::dyn_cast<arith::TruncIOp>(def))
    return isLaneInvariant(trunc.getIn(), depth + 1);
  if (auto cast = mlir::dyn_cast<arith::IndexCastOp>(def))
    return isLaneInvariant(cast.getIn(), depth + 1);
  if (auto cast = mlir::dyn_cast<arith::IndexCastUIOp>(def))
    return isLaneInvariant(cast.getIn(), depth + 1);
  if (auto addi = mlir::dyn_cast<arith::AddIOp>(def))
    return isLaneInvariant(addi.getLhs(), depth + 1) &&
           isLaneInvariant(addi.getRhs(), depth + 1);
  if (auto subi = mlir::dyn_cast<arith::SubIOp>(def))
    return isLaneInvariant(subi.getLhs(), depth + 1) &&
           isLaneInvariant(subi.getRhs(), depth + 1);
  if (auto muli = mlir::dyn_cast<arith::MulIOp>(def))
    return isLaneInvariant(muli.getLhs(), depth + 1) &&
           isLaneInvariant(muli.getRhs(), depth + 1);
  return false;
}

inline std::optional<Contiguity1D> analyzeContiguous1DOffset(Value offsetVal,
                                                             int depth = 0) {
  if (!offsetVal || depth > 16)
    return std::nullopt;
  auto rtt = mlir::dyn_cast<RankedTensorType>(offsetVal.getType());
  if (!rtt || rtt.getRank() != 1 || rtt.isDynamicDim(0) || rtt.getDimSize(0) <= 0)
    return std::nullopt;

  Operation *def = offsetVal.getDefiningOp();
  if (!def)
    return std::nullopt;

  if (auto arange = mlir::dyn_cast<hl::ArangeOp>(def)) {
    Contiguity1D info;
    info.blockSize = arange.getEnd() - arange.getStart();
    info.arangeStart = arange.getStart();
    return info;
  }
  if (auto ext = mlir::dyn_cast<arith::ExtSIOp>(def))
    return analyzeContiguous1DOffset(ext.getIn(), depth + 1);
  if (auto ext = mlir::dyn_cast<arith::ExtUIOp>(def))
    return analyzeContiguous1DOffset(ext.getIn(), depth + 1);
  if (auto cast = mlir::dyn_cast<arith::IndexCastOp>(def))
    return analyzeContiguous1DOffset(cast.getIn(), depth + 1);
  if (auto cast = mlir::dyn_cast<arith::IndexCastUIOp>(def))
    return analyzeContiguous1DOffset(cast.getIn(), depth + 1);

  if (auto addi = mlir::dyn_cast<arith::AddIOp>(def)) {
    if (auto lhsInfo = analyzeContiguous1DOffset(addi.getLhs(), depth + 1)) {
      if (isLaneInvariant(addi.getRhs())) {
        lhsInfo->addTerms.push_back(addi.getRhs());
        return lhsInfo;
      }
    }
    if (auto rhsInfo = analyzeContiguous1DOffset(addi.getRhs(), depth + 1)) {
      if (isLaneInvariant(addi.getLhs())) {
        rhsInfo->addTerms.push_back(addi.getLhs());
        return rhsInfo;
      }
    }
  }
  if (auto subi = mlir::dyn_cast<arith::SubIOp>(def)) {
    if (auto lhsInfo = analyzeContiguous1DOffset(subi.getLhs(), depth + 1)) {
      if (isLaneInvariant(subi.getRhs())) {
        lhsInfo->subTerms.push_back(subi.getRhs());
        return lhsInfo;
      }
    }
  }
  return std::nullopt;
}

inline bool isContigStaticallyAligned(const Contiguity1D &c, int64_t w) {
  if (w <= 1)
    return true;
  if ((c.arangeStart % w) != 0)
    return false;
  for (Value t : c.addTerms) {
    if (!knownDivisibleBy(t, w))
      return false;
  }
  for (Value t : c.subTerms) {
    if (!knownDivisibleBy(t, w))
      return false;
  }
  return true;
}

inline int64_t getBaseAlignmentBytes(func::FuncOp funcOp, Value baseVal) {
  Value cur = baseVal;
  for (int i = 0; i < 8 && cur; ++i) {
    if (auto castOp = cur.getDefiningOp<memref::CastOp>()) {
      cur = castOp.getSource();
      continue;
    }
    break;
  }
  if (auto arg = mlir::dyn_cast<BlockArgument>(cur)) {
    if (arg.getOwner() && arg.getOwner()->getParentOp() == funcOp.getOperation()) {
      if (auto alignAttr = funcOp.getArgAttrOfType<IntegerAttr>(
              arg.getArgNumber(), "tenon.align")) {
        return alignAttr.getInt();
      }
    }
  }
  if (auto alignAttr = funcOp->getAttrOfType<IntegerAttr>("tenon.align"))
    return alignAttr.getInt();
  return 0;
}

inline int64_t requiredVecAlignBytes(Type elemTy, int64_t w) {
  int64_t elemBytes = 0;
  if (elemTy.isF32())
    elemBytes = 4;
  else if (elemTy.isF16())
    elemBytes = 2;
  else
    return 0;
  return (w == 4) ? 16 : (w * elemBytes);
}

} // namespace mlir::tenon
