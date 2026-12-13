#include "MslExprEmitter.hpp"
#include "MslTelemetry.hpp"

#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/TypeUtilities.h"
#include "llvm/ADT/TypeSwitch.h"

#include <algorithm>
#include <tuple>
#include <utility>

using namespace mlir;
using namespace mlir::tenon::hl;

namespace tenon::m1::detail {

std::string axisMember(int32_t axis) {
  if (axis == 1)
    return "y";
  if (axis == 2)
    return "z";
  return "x";
}

bool isTensorValue(Value v) { return mlir::isa<TensorType>(v.getType()); }

SmallVector<int64_t, 4> getTensorShape(Type ty) {
  SmallVector<int64_t, 4> dims;
  if (auto rtt = mlir::dyn_cast<RankedTensorType>(ty)) {
    for (int64_t d : rtt.getShape())
      dims.push_back(d > 0 ? d : 1);
  }
  return dims;
}

int64_t getTensorNumElements(Type ty) {
  auto rtt = mlir::dyn_cast<RankedTensorType>(ty);
  if (!rtt || !rtt.hasStaticShape())
    return 1;
  return std::max<int64_t>(1, rtt.getNumElements());
}

Type getElemType(Type ty) { return getElementTypeOrSelf(ty); }

uint32_t chooseThreadgroupSize(int64_t numWorkItems, func::FuncOp funcOp) {
  if (numWorkItems <= 1)
    return 1;
  int64_t rounded = ((numWorkItems + 31) / 32) * 32;
  int64_t cap = std::clamp<int64_t>(rounded, 32, 256);
  if (auto nw = funcOp->getAttrOfType<IntegerAttr>("tenon.num_warps");
      nw && nw.getInt() > 0) {
    int64_t req = nw.getInt() * 32;
    int64_t p2 = 32;
    while (p2 * 2 <= req && p2 * 2 <= 256)
      p2 *= 2;
    return static_cast<uint32_t>(std::min<int64_t>(p2, cap));
  }
  return static_cast<uint32_t>(cap);
}

std::string inlineConstantLiteral(arith::ConstantOp cst) {
  std::string lit = formatConstantAttr(cst.getValue(), cst.getType(), 1);
  if (!lit.empty() && lit[0] == '-')
    lit = "(" + lit + ")";
  return lit;
}

bool isBaseMemRefAligned16(func::FuncOp funcOp, Value base) {
  while (auto castOp = base.getDefiningOp<memref::CastOp>())
    base = castOp.getSource();
  if (auto arg = mlir::dyn_cast<BlockArgument>(base)) {
    if (arg.getOwner() == &funcOp.front())
      return getArgAlignment(funcOp, arg.getArgNumber()) >= 16;
  }
  return false;
}

static std::string cmpIPredExpr(arith::CmpIPredicate pred, const std::string &a,
                                const std::string &b, Type lhsTy, int64_t w) {
  auto uCast = [&](const std::string &x) {
    return mlirUnsignedTypeToMsl(lhsTy, w) + "(" + x + ")";
  };
  switch (pred) {
  case arith::CmpIPredicate::eq:
    return "(" + a + " == " + b + ")";
  case arith::CmpIPredicate::ne:
    return "(" + a + " != " + b + ")";
  case arith::CmpIPredicate::slt:
    return "(" + a + " < " + b + ")";
  case arith::CmpIPredicate::sle:
    return "(" + a + " <= " + b + ")";
  case arith::CmpIPredicate::sgt:
    return "(" + a + " > " + b + ")";
  case arith::CmpIPredicate::sge:
    return "(" + a + " >= " + b + ")";
  case arith::CmpIPredicate::ult:
    return "(" + uCast(a) + " < " + uCast(b) + ")";
  case arith::CmpIPredicate::ule:
    return "(" + uCast(a) + " <= " + uCast(b) + ")";
  case arith::CmpIPredicate::ugt:
    return "(" + uCast(a) + " > " + uCast(b) + ")";
  case arith::CmpIPredicate::uge:
    return "(" + uCast(a) + " >= " + uCast(b) + ")";
  }
  return "(" + a + " == " + b + ")";
}

static std::string cmpFPredExpr(arith::CmpFPredicate pred, const std::string &a,
                                const std::string &b, Type resTy, int64_t w) {
  using P = arith::CmpFPredicate;
  switch (pred) {
  case P::AlwaysFalse:
    return w > 1 ? (mlirVecTypeToMsl(resTy, w) + "(false)") : "false";
  case P::AlwaysTrue:
    return w > 1 ? (mlirVecTypeToMsl(resTy, w) + "(true)") : "true";
  case P::OEQ:
  case P::UEQ:
    return "(" + a + " == " + b + ")";
  case P::ONE:
  case P::UNE:
    return "(" + a + " != " + b + ")";
  case P::OLT:
  case P::ULT:
    return "(" + a + " < " + b + ")";
  case P::OLE:
  case P::ULE:
    return "(" + a + " <= " + b + ")";
  case P::OGT:
  case P::UGT:
    return "(" + a + " > " + b + ")";
  case P::OGE:
  case P::UGE:
    return "(" + a + " >= " + b + ")";
  case P::ORD:
    return "(!isnan(" + a + ") && !isnan(" + b + "))";
  case P::UNO:
    return "(isnan(" + a + ") || isnan(" + b + "))";
  }
  return "(" + a + " == " + b + ")";
}

static std::optional<int64_t> resolveConstIntSplat(Value v, int depth = 0) {
  if (!v || depth > 8)
    return std::nullopt;
  Operation *def = v.getDefiningOp();
  if (!def)
    return std::nullopt;
  if (auto cst = mlir::dyn_cast<arith::ConstantOp>(def)) {
    if (auto ia = mlir::dyn_cast<IntegerAttr>(cst.getValue()))
      return ia.getInt();
    if (auto de = mlir::dyn_cast<DenseElementsAttr>(cst.getValue());
        de && de.isSplat() && mlir::isa<IntegerType>(de.getElementType()))
      return de.getSplatValue<llvm::APInt>().getSExtValue();
    return std::nullopt;
  }
  if (auto sp = mlir::dyn_cast<SplatOp>(def))
    return resolveConstIntSplat(sp.getInput(), depth + 1);
  if (auto bc = mlir::dyn_cast<BroadcastOp>(def))
    return resolveConstIntSplat(bc.getInput(), depth + 1);
  if (auto ed = mlir::dyn_cast<ExpandDimsOp>(def))
    return resolveConstIntSplat(ed.getInput(), depth + 1);
  return std::nullopt;
}

static bool isKnownNonNegativeInt(Value v, int depth = 0) {
  if (!v || depth > 16)
    return false;
  if (auto c = resolveConstIntSplat(v))
    return *c >= 0;
  if (auto barg = mlir::dyn_cast<BlockArgument>(v)) {
    if (auto forOp = mlir::dyn_cast_or_null<scf::ForOp>(
            barg.getOwner()->getParentOp());
        forOp && barg == forOp.getInductionVar()) {
      auto st = resolveConstIntSplat(forOp.getStep());
      return st && *st > 0 && isKnownNonNegativeInt(forOp.getLowerBound(), depth + 1);
    }
    return false;
  }
  Operation *def = v.getDefiningOp();
  if (!def)
    return false;
  if (mlir::isa<ProgramIdOp, NumProgramsOp>(def))
    return true;
  if (auto ar = mlir::dyn_cast<ArangeOp>(def))
    return ar.getStart() >= 0;
  if (mlir::isa<SplatOp, BroadcastOp, ExpandDimsOp, PermuteOp, ReshapeOp,
                arith::ExtSIOp, arith::ExtUIOp, arith::IndexCastOp,
                arith::IndexCastUIOp, arith::ShRUIOp>(def))
    return isKnownNonNegativeInt(def->getOperand(0), depth + 1);
  if (mlir::isa<arith::AddIOp, arith::MulIOp, arith::MaxSIOp, arith::MinSIOp,
                arith::DivUIOp, arith::RemUIOp>(def))
    return isKnownNonNegativeInt(def->getOperand(0), depth + 1) &&
           isKnownNonNegativeInt(def->getOperand(1), depth + 1);
  if (mlir::isa<arith::DivSIOp, arith::FloorDivSIOp, arith::RemSIOp>(def)) {
    auto d = resolveConstIntSplat(def->getOperand(1));
    return d && *d > 0 && isKnownNonNegativeInt(def->getOperand(0), depth + 1);
  }
  if (auto andOp = mlir::dyn_cast<arith::AndIOp>(def)) {
    auto c0 = resolveConstIntSplat(andOp.getLhs());
    auto c1 = resolveConstIntSplat(andOp.getRhs());
    return (c0 && *c0 >= 0) || (c1 && *c1 >= 0);
  }
  // Recognize quotient-remainder `a - (a / d) * d` where a >= 0 and d > 0.
  if (auto subOp = mlir::dyn_cast<arith::SubIOp>(def)) {
    Value a = subOp.getLhs();
    if (auto mulOp = subOp.getRhs().getDefiningOp<arith::MulIOp>()) {
      auto checkPair = [&](Value qVal, Value dVal) -> bool {
        auto d1 = resolveConstIntSplat(dVal);
        if (!d1 || *d1 <= 0)
          return false;
        Operation *qd = qVal.getDefiningOp();
        if (!qd || !mlir::isa<arith::DivSIOp, arith::FloorDivSIOp>(qd))
          return false;
        auto d2 = resolveConstIntSplat(qd->getOperand(1));
        return d2 && *d2 == *d1 && qd->getOperand(0) == a &&
               isKnownNonNegativeInt(a, depth + 1);
      };
      if (checkPair(mulOp.getLhs(), mulOp.getRhs()) ||
          checkPair(mulOp.getRhs(), mulOp.getLhs()))
        return true;
    }
  }
  return false;
}

std::optional<std::string>
emitArithOrMathExprFromStrings(Operation *op, ArrayRef<std::string> ops,
                               int64_t vecWidth, MslBuilder &b,
                               std::string &err, bool fastMath) {
  if (auto cst = mlir::dyn_cast<arith::ConstantOp>(op))
    return formatConstantAttr(cst.getValue(), cst.getType(), vecWidth);

  Type resTy = op->getNumResults() > 0 ? op->getResult(0).getType() : Type();
  Type resElemTy = resTy ? getElementTypeOrSelf(resTy) : Type();

  return llvm::TypeSwitch<Operation *, std::optional<std::string>>(op)
      .Case<arith::AddIOp, arith::AddFOp>(
          [&](auto) { return "(" + ops[0] + " + " + ops[1] + ")"; })
      .Case<arith::SubIOp, arith::SubFOp>(
          [&](auto) { return "(" + ops[0] + " - " + ops[1] + ")"; })
      .Case<arith::MulIOp, arith::MulFOp>(
          [&](auto) { return "(" + ops[0] + " * " + ops[1] + ")"; })
      .Case<arith::DivFOp>([&](auto) {
        if (fastMath && resElemTy && resElemTy.isF32())
          return "fast::divide(" + ops[0] + ", " + ops[1] + ")";
        return "(" + ops[0] + " / " + ops[1] + ")";
      })
      .Case<arith::RemFOp>(
          [&](auto) { return "fmod(" + ops[0] + ", " + ops[1] + ")"; })
      .Case<arith::DivSIOp, arith::FloorDivSIOp>([&](auto divOp) {
        auto d = resolveConstIntSplat(divOp.getRhs());
        if (d && *d > 0 && isKnownNonNegativeInt(divOp.getLhs())) {
          std::string uTy = mlirUnsignedTypeToMsl(divOp.getType(), vecWidth);
          std::string sTy = mlirVecTypeToMsl(divOp.getType(), vecWidth);
          return sTy + "(" + uTy + "(" + ops[0] + ") / " + uTy + "(" + ops[1] +
                 "))";
        }
        return "(" + ops[0] + " / " + ops[1] + ")";
      })
      .Case<arith::CeilDivSIOp>([&](auto cdOp) {
        std::string one = formatIntLiteral(1, cdOp.getType());
        if (vecWidth > 1)
          one = mlirVecTypeToMsl(cdOp.getType(), vecWidth) + "(" + one + ")";
        return "((" + ops[0] + " + " + ops[1] + " - " + one + ") / " + ops[1] +
               ")";
      })
      .Case<arith::CeilDivUIOp>([&](auto cduOp) {
        std::string uTy = mlirUnsignedTypeToMsl(cduOp.getType(), vecWidth);
        std::string sTy = mlirVecTypeToMsl(cduOp.getType(), vecWidth);
        return sTy + "((" + uTy + "(" + ops[0] + ") + " + uTy + "(" + ops[1] +
               ") - " + uTy + "(1u)) / " + uTy + "(" + ops[1] + "))";
      })
      .Case<arith::DivUIOp>([&](auto duOp) {
        std::string uTy = mlirUnsignedTypeToMsl(duOp.getType(), vecWidth);
        std::string sTy = mlirVecTypeToMsl(duOp.getType(), vecWidth);
        return sTy + "(" + uTy + "(" + ops[0] + ") / " + uTy + "(" + ops[1] +
               "))";
      })
      .Case<arith::RemSIOp>([&](auto remOp) {
        auto d = resolveConstIntSplat(remOp.getRhs());
        if (d && *d > 0 && isKnownNonNegativeInt(remOp.getLhs())) {
          std::string uTy = mlirUnsignedTypeToMsl(remOp.getType(), vecWidth);
          std::string sTy = mlirVecTypeToMsl(remOp.getType(), vecWidth);
          return sTy + "(" + uTy + "(" + ops[0] + ") % " + uTy + "(" + ops[1] +
                 "))";
        }
        return "(" + ops[0] + " % " + ops[1] + ")";
      })
      .Case<arith::RemUIOp>([&](auto ruOp) {
        std::string uTy = mlirUnsignedTypeToMsl(ruOp.getType(), vecWidth);
        std::string sTy = mlirVecTypeToMsl(ruOp.getType(), vecWidth);
        return sTy + "(" + uTy + "(" + ops[0] + ") % " + uTy + "(" + ops[1] +
               "))";
      })
      .Case<arith::NegFOp>([&](auto) { return "(-" + ops[0] + ")"; })
      .Case<arith::AndIOp>([&](auto andOp) {
        if (getElementTypeOrSelf(andOp.getType()).isInteger(1)) {
          if (vecWidth > 1)
            return "select(" + mlirVecTypeToMsl(andOp.getType(), vecWidth) +
                   "(false), " + ops[1] + ", " + ops[0] + ")";
          return "(" + ops[0] + " && " + ops[1] + ")";
        }
        return "(" + ops[0] + " & " + ops[1] + ")";
      })
      .Case<arith::OrIOp>([&](auto orOp) {
        if (getElementTypeOrSelf(orOp.getType()).isInteger(1)) {
          if (vecWidth > 1)
            return "select(" + ops[1] + ", " +
                   mlirVecTypeToMsl(orOp.getType(), vecWidth) + "(true), " +
                   ops[0] + ")";
          return "(" + ops[0] + " || " + ops[1] + ")";
        }
        return "(" + ops[0] + " | " + ops[1] + ")";
      })
      .Case<arith::XOrIOp>([&](auto xorOp) {
        if (getElementTypeOrSelf(xorOp.getType()).isInteger(1))
          return "(" + ops[0] + " != " + ops[1] + ")";
        return "(" + ops[0] + " ^ " + ops[1] + ")";
      })
      .Case<arith::ShLIOp>(
          [&](auto) { return "(" + ops[0] + " << " + ops[1] + ")"; })
      .Case<arith::ShRSIOp>(
          [&](auto) { return "(" + ops[0] + " >> " + ops[1] + ")"; })
      .Case<arith::ShRUIOp>([&](auto shrOp) {
        std::string uTy = mlirUnsignedTypeToMsl(shrOp.getType(), vecWidth);
        std::string sTy = mlirVecTypeToMsl(shrOp.getType(), vecWidth);
        return sTy + "(" + uTy + "(" + ops[0] + ") >> " + uTy + "(" + ops[1] +
               "))";
      })
      .Case<arith::CmpIOp>([&](auto cmpOp) {
        return cmpIPredExpr(cmpOp.getPredicate(), ops[0], ops[1],
                            cmpOp.getLhs().getType(), vecWidth);
      })
      .Case<arith::CmpFOp>([&](auto cmpOp) {
        return cmpFPredExpr(cmpOp.getPredicate(), ops[0], ops[1],
                            cmpOp.getType(), vecWidth);
      })
      .Case<arith::SelectOp>([&](auto selOp) {
        if (vecWidth > 1 && isTensorValue(selOp.getCondition()))
          return "select(" + ops[2] + ", " + ops[1] + ", " + ops[0] + ")";
        return "(" + ops[0] + " ? " + ops[1] + " : " + ops[2] + ")";
      })
      .Case<arith::MaximumFOp, arith::MaxSIOp>(
          [&](auto) { return "max(" + ops[0] + ", " + ops[1] + ")"; })
      .Case<arith::MinimumFOp, arith::MinSIOp>(
          [&](auto) { return "min(" + ops[0] + ", " + ops[1] + ")"; })
      .Case<arith::MaxNumFOp>(
          [&](auto) { return "fmax(" + ops[0] + ", " + ops[1] + ")"; })
      .Case<arith::MinNumFOp>(
          [&](auto) { return "fmin(" + ops[0] + ", " + ops[1] + ")"; })
      .Case<arith::MaxUIOp>([&](auto uOp) {
        std::string uTy = mlirUnsignedTypeToMsl(uOp.getType(), vecWidth);
        std::string sTy = mlirVecTypeToMsl(uOp.getType(), vecWidth);
        return sTy + "(max(" + uTy + "(" + ops[0] + "), " + uTy + "(" + ops[1] +
               ")))";
      })
      .Case<arith::MinUIOp>([&](auto uOp) {
        std::string uTy = mlirUnsignedTypeToMsl(uOp.getType(), vecWidth);
        std::string sTy = mlirVecTypeToMsl(uOp.getType(), vecWidth);
        return sTy + "(min(" + uTy + "(" + ops[0] + "), " + uTy + "(" + ops[1] +
               ")))";
      })
      .Case<arith::SIToFPOp, arith::ExtFOp, arith::TruncFOp, arith::ExtSIOp,
            arith::TruncIOp, arith::IndexCastOp>([&](auto castOp) {
        Type srcElem = getElementTypeOrSelf(castOp.getIn().getType());
        Type dstElem = getElementTypeOrSelf(castOp.getType());
        if (mlir::isa<arith::TruncIOp>(op) && dstElem.isInteger(1)) {
          std::string zero = formatIntLiteral(0, srcElem);
          if (vecWidth > 1)
            zero = mlirVecTypeToMsl(srcElem, vecWidth) + "(" + zero + ")";
          return "((" + ops[0] + " & 1) != " + zero + ")";
        }
        if (mlir::isa<arith::ExtSIOp>(op) && srcElem.isInteger(1)) {
          std::string minusOne = formatIntLiteral(-1, dstElem);
          std::string zero = formatIntLiteral(0, dstElem);
          if (vecWidth > 1) {
            std::string dty = mlirVecTypeToMsl(dstElem, vecWidth);
            return "select(" + dty + "(" + zero + "), " + dty + "(" +
                   minusOne + "), " + ops[0] + ")";
          }
          return "(" + ops[0] + " ? " + minusOne + " : " + zero + ")";
        }
        return mlirVecTypeToMsl(dstElem, vecWidth) + "(" + ops[0] + ")";
      })
      .Case<arith::UIToFPOp, arith::ExtUIOp, arith::IndexCastUIOp>(
          [&](auto castOp) {
            Type srcElem = getElementTypeOrSelf(castOp.getIn().getType());
            Type dstElem = getElementTypeOrSelf(castOp.getType());
            if (srcElem.isInteger(1)) {
              std::string one = dstElem.isF16() ? "half(1.0f)"
                                : dstElem.isF32()
                                    ? "1.0f"
                                    : formatIntLiteral(1, dstElem);
              std::string zero = dstElem.isF16() ? "half(0.0f)"
                                 : dstElem.isF32()
                                     ? "0.0f"
                                     : formatIntLiteral(0, dstElem);
              if (vecWidth > 1) {
                std::string dty = mlirVecTypeToMsl(dstElem, vecWidth);
                return "select(" + dty + "(" + zero + "), " + dty + "(" + one +
                       "), " + ops[0] + ")";
              }
              return "(" + ops[0] + " ? " + one + " : " + zero + ")";
            }
            std::string uSrc = mlirUnsignedTypeToMsl(srcElem, vecWidth);
            std::string dst = mlirVecTypeToMsl(dstElem, vecWidth);
            return dst + "(" + uSrc + "(" + ops[0] + "))";
          })
      .Case<arith::FPToSIOp>([&](auto castOp) {
        return mlirVecTypeToMsl(castOp.getType(), vecWidth) + "(" + ops[0] +
               ")";
      })
      .Case<arith::FPToUIOp>([&](auto castOp) {
        std::string uDst = mlirUnsignedTypeToMsl(castOp.getType(), vecWidth);
        std::string sDst = mlirVecTypeToMsl(castOp.getType(), vecWidth);
        return sDst + "(" + uDst + "(" + ops[0] + "))";
      })
      .Case<arith::BitcastOp>([&](auto bcOp) {
        return "as_type<" + mlirVecTypeToMsl(bcOp.getType(), vecWidth) + ">(" +
               ops[0] + ")";
      })
      .Case<math::ExpOp>([&](auto) {
        return (fastMath && resElemTy && resElemTy.isF32() ? "fast::exp("
                                                           : "exp(") +
               ops[0] + ")";
      })
      .Case<math::Exp2Op>([&](auto) {
        return (fastMath && resElemTy && resElemTy.isF32() ? "fast::exp2("
                                                           : "exp2(") +
               ops[0] + ")";
      })
      .Case<math::ExpM1Op>([&](auto o) {
        bool isF16 = resElemTy && resElemTy.isF16();
        std::string one = formatFloatLiteral(1.0, isF16);
        if (vecWidth > 1)
          one = mlirVecTypeToMsl(o.getType(), vecWidth) + "(" + one + ")";
        std::string fn =
            (fastMath && resElemTy && resElemTy.isF32()) ? "fast::exp(" : "exp(";
        return "(" + fn + ops[0] + ") - " + one + ")";
      })
      .Case<math::LogOp>([&](auto) {
        return (fastMath && resElemTy && resElemTy.isF32() ? "fast::log("
                                                           : "log(") +
               ops[0] + ")";
      })
      .Case<math::Log2Op>([&](auto) {
        return (fastMath && resElemTy && resElemTy.isF32() ? "fast::log2("
                                                           : "log2(") +
               ops[0] + ")";
      })
      .Case<math::Log10Op>([&](auto) {
        return (fastMath && resElemTy && resElemTy.isF32() ? "fast::log10("
                                                           : "log10(") +
               ops[0] + ")";
      })
      .Case<math::Log1pOp>([&](auto o) {
        bool isF16 = resElemTy && resElemTy.isF16();
        std::string one = formatFloatLiteral(1.0, isF16);
        if (vecWidth > 1)
          one = mlirVecTypeToMsl(o.getType(), vecWidth) + "(" + one + ")";
        std::string fn =
            (fastMath && resElemTy && resElemTy.isF32()) ? "fast::log(" : "log(";
        return fn + one + " + " + ops[0] + ")";
      })
      .Case<math::SqrtOp>([&](auto) {
        return (fastMath && resElemTy && resElemTy.isF32() ? "fast::sqrt("
                                                           : "sqrt(") +
               ops[0] + ")";
      })
      .Case<math::RsqrtOp>([&](auto) {
        return (fastMath && resElemTy && resElemTy.isF32() ? "fast::rsqrt("
                                                           : "rsqrt(") +
               ops[0] + ")";
      })
      .Case<math::CbrtOp>([&](auto o) {
        bool isF16 = resElemTy && resElemTy.isF16();
        std::string third = formatFloatLiteral(1.0 / 3.0, isF16);
        if (vecWidth > 1)
          third = mlirVecTypeToMsl(o.getType(), vecWidth) + "(" + third + ")";
        return "copysign(pow(fabs(" + ops[0] + "), " + third + "), " + ops[0] +
               ")";
      })
      .Case<math::AbsFOp>([&](auto) { return "fabs(" + ops[0] + ")"; })
      .Case<math::AbsIOp>([&](auto) { return "abs(" + ops[0] + ")"; })
      .Case<math::SinOp>([&](auto) {
        return (fastMath && resElemTy && resElemTy.isF32() ? "fast::sin("
                                                           : "sin(") +
               ops[0] + ")";
      })
      .Case<math::CosOp>([&](auto) {
        return (fastMath && resElemTy && resElemTy.isF32() ? "fast::cos("
                                                           : "cos(") +
               ops[0] + ")";
      })
      .Case<math::TanOp>([&](auto) {
        return (fastMath && resElemTy && resElemTy.isF32() ? "fast::tan("
                                                           : "tan(") +
               ops[0] + ")";
      })
      .Case<math::AsinOp>([&](auto) { return "asin(" + ops[0] + ")"; })
      .Case<math::AcosOp>([&](auto) { return "acos(" + ops[0] + ")"; })
      .Case<math::AtanOp>([&](auto) { return "atan(" + ops[0] + ")"; })
      .Case<math::Atan2Op>(
          [&](auto) { return "atan2(" + ops[0] + ", " + ops[1] + ")"; })
      .Case<math::SinhOp>([&](auto) { return "sinh(" + ops[0] + ")"; })
      .Case<math::CoshOp>([&](auto) { return "cosh(" + ops[0] + ")"; })
      .Case<math::TanhOp>([&](auto) {
        if (fastMath && resElemTy && resElemTy.isF32())
          return "fast::tanh(clamp(" + ops[0] + ", -10.0f, 10.0f))";
        b.requireTanh();
        return "tenon_tanh(" + ops[0] + ")";
      })
      .Case<math::AcoshOp>([&](auto) { return "acosh(" + ops[0] + ")"; })
      .Case<math::AsinhOp>([&](auto) { return "asinh(" + ops[0] + ")"; })
      .Case<math::AtanhOp>([&](auto) { return "atanh(" + ops[0] + ")"; })
      .Case<math::ErfOp>([&](auto) {
        b.requireErf();
        return "tenon_erf(" + ops[0] + ")";
      })
      .Case<math::FloorOp>([&](auto) { return "floor(" + ops[0] + ")"; })
      .Case<math::CeilOp>([&](auto) { return "ceil(" + ops[0] + ")"; })
      .Case<math::RoundOp>([&](auto) { return "round(" + ops[0] + ")"; })
      .Case<math::RoundEvenOp>([&](auto) { return "rint(" + ops[0] + ")"; })
      .Case<math::TruncOp>([&](auto) { return "trunc(" + ops[0] + ")"; })
      .Case<math::FmaOp>([&](auto) {
        return "fma(" + ops[0] + ", " + ops[1] + ", " + ops[2] + ")";
      })
      .Case<math::PowFOp>(
          [&](auto) { return "pow(" + ops[0] + ", " + ops[1] + ")"; })
      .Case<math::CopySignOp>(
          [&](auto) { return "copysign(" + ops[0] + ", " + ops[1] + ")"; })
      .Case<math::CtPopOp>([&](auto) { return "popcount(" + ops[0] + ")"; })
      .Case<math::CountLeadingZerosOp>(
          [&](auto) { return "clz(" + ops[0] + ")"; })
      .Case<math::CountTrailingZerosOp>(
          [&](auto) { return "ctz(" + ops[0] + ")"; })
      .Case<EpilogueFuseOp>([&](auto epiOp) {
        std::vector<std::string> dag;
        for (Attribute a : epiOp.getDagOps())
          if (auto sa = mlir::dyn_cast<StringAttr>(a))
            dag.push_back(sa.getValue().str());
        return emitEpilogueDag(dag, ops[0], b, vecWidth);
      })
      .Default([&](Operation *unknown) -> std::optional<std::string> {
        err = "unsupported MLIR op in Metal backend: " +
              unknown->getName().getStringRef().str();
        return std::nullopt;
      });
}

std::optional<std::string>
emitArithOrMathExpr(Operation *op,
                    const std::function<std::string(Value)> &getVal,
                    int64_t vecWidth, MslBuilder &b, std::string &err,
                    bool fastMath) {
  if (auto cst = mlir::dyn_cast<arith::ConstantOp>(op))
    return formatConstantAttr(cst.getValue(), cst.getType(), vecWidth);
  SmallVector<std::string, 4> ops;
  ops.reserve(op->getNumOperands());
  for (Value v : op->getOperands())
    ops.push_back(getVal(v));
  return emitArithOrMathExprFromStrings(op, ops, vecWidth, b, err, fastMath);
}

std::string evalInvariantScalar(
    Value v, const std::function<std::string(Value)> &getScalar, int depth) {
  if (!isTensorValue(v))
    return getScalar(v);
  if (depth > 16)
    return "0";
  Operation *def = v.getDefiningOp();
  if (!def)
    return "0";
  if (auto sp = mlir::dyn_cast<SplatOp>(def))
    return getScalar(sp.getInput());
  if (auto cst = mlir::dyn_cast<arith::ConstantOp>(def))
    return formatConstantAttr(cst.getValue(), cst.getType(), 1);
  if (auto ext = mlir::dyn_cast<arith::ExtSIOp>(def))
    return mlirElemTypeToMsl(ext.getType()) + "(" +
           evalInvariantScalar(ext.getIn(), getScalar, depth + 1) + ")";
  if (auto ext = mlir::dyn_cast<arith::ExtUIOp>(def))
    return mlirElemTypeToMsl(ext.getType()) + "(" +
           mlirUnsignedTypeToMsl(ext.getIn().getType(), 1) + "(" +
           evalInvariantScalar(ext.getIn(), getScalar, depth + 1) + "))";
  if (auto tr = mlir::dyn_cast<arith::TruncIOp>(def))
    return mlirElemTypeToMsl(tr.getType()) + "(" +
           evalInvariantScalar(tr.getIn(), getScalar, depth + 1) + ")";
  if (auto ic = mlir::dyn_cast<arith::IndexCastOp>(def))
    return mlirElemTypeToMsl(ic.getType()) + "(" +
           evalInvariantScalar(ic.getIn(), getScalar, depth + 1) + ")";
  if (auto icu = mlir::dyn_cast<arith::IndexCastUIOp>(def))
    return mlirElemTypeToMsl(icu.getType()) + "(" +
           mlirUnsignedTypeToMsl(icu.getIn().getType(), 1) + "(" +
           evalInvariantScalar(icu.getIn(), getScalar, depth + 1) + "))";
  if (auto add = mlir::dyn_cast<arith::AddIOp>(def))
    return "(" + evalInvariantScalar(add.getLhs(), getScalar, depth + 1) +
           " + " + evalInvariantScalar(add.getRhs(), getScalar, depth + 1) +
           ")";
  if (auto sub = mlir::dyn_cast<arith::SubIOp>(def))
    return "(" + evalInvariantScalar(sub.getLhs(), getScalar, depth + 1) +
           " - " + evalInvariantScalar(sub.getRhs(), getScalar, depth + 1) +
           ")";
  if (auto mul = mlir::dyn_cast<arith::MulIOp>(def))
    return "(" + evalInvariantScalar(mul.getLhs(), getScalar, depth + 1) +
           " * " + evalInvariantScalar(mul.getRhs(), getScalar, depth + 1) +
           ")";
  return "0";
}

std::string buildLane0OffsetExpr(
    const mlir::tenon::Contiguity1D &contig, Type offsetElemTy,
    const std::string &elemBaseExpr,
    const std::function<std::string(Value)> &getScalar) {
  std::string idxTy = mlirElemTypeToMsl(offsetElemTy);
  std::string expr = idxTy + "(" + elemBaseExpr + ")";
  if (contig.arangeStart != 0)
    expr = "(" + expr + " + " +
           formatIntLiteral(contig.arangeStart, offsetElemTy) + ")";
  for (Value term : contig.addTerms)
    expr = "(" + evalInvariantScalar(term, getScalar) + " + " + expr + ")";
  for (Value term : contig.subTerms)
    expr = "(" + expr + " - " + evalInvariantScalar(term, getScalar) + ")";
  return expr;
}

std::optional<std::string> buildAllLanesTrueCond(
    Value maskVal, int64_t vecWidth, const std::string &elemBaseExpr,
    const std::function<std::string(Value)> &getScalar,
    const DenseMap<Value, std::string> *hoistedLane0, int depth) {
  if (!maskVal || depth > 12)
    return std::nullopt;
  if (!isTensorValue(maskVal))
    return getScalar(maskVal);

  Operation *def = maskVal.getDefiningOp();
  if (!def)
    return std::nullopt;
  if (auto sp = mlir::dyn_cast<SplatOp>(def))
    return getScalar(sp.getInput());
  if (auto cst = mlir::dyn_cast<arith::ConstantOp>(def)) {
    if (auto de = mlir::dyn_cast<DenseElementsAttr>(cst.getValue());
        de && de.isSplat() && de.getElementType().isInteger(1))
      return de.getSplatValue<bool>() ? std::string("true")
                                      : std::string("false");
    return std::nullopt;
  }
  if (auto andOp = mlir::dyn_cast<arith::AndIOp>(def)) {
    auto a = buildAllLanesTrueCond(andOp.getLhs(), vecWidth, elemBaseExpr,
                                   getScalar, hoistedLane0, depth + 1);
    auto b = buildAllLanesTrueCond(andOp.getRhs(), vecWidth, elemBaseExpr,
                                   getScalar, hoistedLane0, depth + 1);
    if (!a || !b)
      return std::nullopt;
    if (*a == "true")
      return b;
    if (*b == "true")
      return a;
    return "(" + *a + " && " + *b + ")";
  }
  if (auto cmp = mlir::dyn_cast<arith::CmpIOp>(def)) {
    auto lhsC = mlir::tenon::analyzeContiguous1DOffset(cmp.getLhs());
    auto rhsC = mlir::tenon::analyzeContiguous1DOffset(cmp.getRhs());
    std::string stepStr =
        formatIntLiteral(vecWidth - 1, cmp.getLhs().getType());
    std::string sTy = mlirElemTypeToMsl(cmp.getLhs().getType());
    std::string uTy = mlirUnsignedTypeToMsl(cmp.getLhs().getType(), 1);

    auto getLane0 = [&](Value v, const mlir::tenon::Contiguity1D &c) {
      if (hoistedLane0) {
        if (auto it = hoistedLane0->find(v); it != hoistedLane0->end())
          return it->second;
      }
      return buildLane0OffsetExpr(c, v.getType(), elemBaseExpr, getScalar);
    };
    auto signedGuard = [&](const std::string &base) {
      std::string uEnd =
          "(" + uTy + "(" + base + ") + " + uTy + "(" + stepStr + "))";
      std::string sEnd = sTy + "(" + uEnd + ")";
      std::string noWrap = "(" + base + " <= " + sEnd + ")";
      return std::make_pair(sEnd, noWrap);
    };
    auto unsignedGuard = [&](const std::string &base) {
      std::string uBase = uTy + "(" + base + ")";
      std::string uEnd = "(" + uBase + " + " + uTy + "(" + stepStr + "))";
      std::string noWrap = "(" + uBase + " <= " + uEnd + ")";
      return std::make_tuple(uBase, uEnd, noWrap);
    };

    if (lhsC && mlir::tenon::isLaneInvariant(cmp.getRhs())) {
      std::string l0 = getLane0(cmp.getLhs(), *lhsC);
      std::string r = evalInvariantScalar(cmp.getRhs(), getScalar);
      auto [sEnd, sNoWrap] = signedGuard(l0);
      auto [uBase, uEnd, uNoWrap] = unsignedGuard(l0);
      switch (cmp.getPredicate()) {
      case arith::CmpIPredicate::slt:
        return "(" + sNoWrap + " && (" + sEnd + " < " + r + "))";
      case arith::CmpIPredicate::sle:
        return "(" + sNoWrap + " && (" + sEnd + " <= " + r + "))";
      case arith::CmpIPredicate::sgt:
        return "(" + sNoWrap + " && (" + l0 + " > " + r + "))";
      case arith::CmpIPredicate::sge:
        return "(" + sNoWrap + " && (" + l0 + " >= " + r + "))";
      case arith::CmpIPredicate::ult:
        return "(" + uNoWrap + " && (" + uEnd + " < " + uTy + "(" + r + ")))";
      case arith::CmpIPredicate::ule:
        return "(" + uNoWrap + " && (" + uEnd + " <= " + uTy + "(" + r + ")))";
      case arith::CmpIPredicate::ugt:
        return "(" + uNoWrap + " && (" + uBase + " > " + uTy + "(" + r + ")))";
      case arith::CmpIPredicate::uge:
        return "(" + uNoWrap + " && (" + uBase + " >= " + uTy + "(" + r + ")))";
      default:
        return std::nullopt;
      }
    }
    if (rhsC && mlir::tenon::isLaneInvariant(cmp.getLhs())) {
      std::string l = evalInvariantScalar(cmp.getLhs(), getScalar);
      std::string r0 = getLane0(cmp.getRhs(), *rhsC);
      auto [sEnd, sNoWrap] = signedGuard(r0);
      auto [uBase, uEnd, uNoWrap] = unsignedGuard(r0);
      switch (cmp.getPredicate()) {
      case arith::CmpIPredicate::sgt:
        return "(" + sNoWrap + " && (" + l + " > " + sEnd + "))";
      case arith::CmpIPredicate::sge:
        return "(" + sNoWrap + " && (" + l + " >= " + sEnd + "))";
      case arith::CmpIPredicate::slt:
        return "(" + sNoWrap + " && (" + l + " < " + r0 + "))";
      case arith::CmpIPredicate::sle:
        return "(" + sNoWrap + " && (" + l + " <= " + r0 + "))";
      case arith::CmpIPredicate::ugt:
        return "(" + uNoWrap + " && (" + uTy + "(" + l + ") > " + uEnd + "))";
      case arith::CmpIPredicate::uge:
        return "(" + uNoWrap + " && (" + uTy + "(" + l + ") >= " + uEnd + "))";
      case arith::CmpIPredicate::ult:
        return "(" + uNoWrap + " && (" + uTy + "(" + l + ") < " + uBase + "))";
      case arith::CmpIPredicate::ule:
        return "(" + uNoWrap + " && (" + uTy + "(" + l + ") <= " + uBase + "))";
      default:
        return std::nullopt;
      }
    }
  }
  return std::nullopt;
}

std::string emitAtomicAddCall(AtomicAddOp op, MslBuilder &b,
                              const std::string &baseExpr,
                              const std::string &offExpr,
                              const std::string &valExpr) {
  auto memrefTy = mlir::cast<MemRefType>(op.getBase().getType());
  Type elemTy = memrefTy.getElementType();
  std::string addr = "&" + baseExpr + "[" + offExpr + "]";
  if (elemTy.isF32()) {
    b.requireAtomicF32();
    return "tenon_atomic_add_f32(" + addr + ", " + valExpr + ")";
  }
  if (elemTy.isUnsignedInteger(32)) {
    return "atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint*>(" +
           addr + "), " + valExpr + ", memory_order_relaxed)";
  }
  return "atomic_fetch_add_explicit(reinterpret_cast<device atomic_int*>(" +
         addr + "), " + valExpr + ", memory_order_relaxed)";
}

std::string vecHorizontalReduce(StringRef kind, const std::string &v,
                                int64_t W) {
  auto pair = [&](const std::string &a, const std::string &b) {
    if (kind == "sum")
      return "(" + a + " + " + b + ")";
    if (kind == "max")
      return "max(" + a + ", " + b + ")";
    if (kind == "min")
      return "min(" + a + ", " + b + ")";
    if (kind == "prod")
      return "(" + a + " * " + b + ")";
    if (kind == "any")
      return "(" + a + " || " + b + ")";
    return "(" + a + " && " + b + ")";
  };
  std::string lo = pair(v + ".x", v + ".y");
  return (W == 2) ? lo : pair(lo, pair(v + ".z", v + ".w"));
}

void emitCooperativeScan1D(MslBuilder &b, uint32_t tgSize, int64_t nElems,
                           const std::string &smemBytesName, StringRef kind,
                           bool exclusive, bool reverse, Type elemTy,
                           const std::string &inArrVar,
                           const std::string &outArrVar, int &varCounter) {
  bool isProd = (kind == "cumprod" || kind == "prod" || kind == "mul");
  bool isF16 = elemTy.isF16();
  bool isI64 = elemTy.isInteger(64) || elemTy.isIndex();
  std::string accTy =
      isI64 ? "long" : ((elemTy.isF32() || isF16) ? "float" : "int");
  std::string outTy = mlirElemTypeToMsl(elemTy);
  std::string idLit =
      isProd ? (accTy == "float" ? "1.0f" : (isI64 ? "1L" : "1"))
             : (accTy == "float" ? "0.0f" : (isI64 ? "0L" : "0"));
  int64_t quota = (nElems + tgSize - 1) / tgSize;
  std::string sfx = std::to_string(varCounter++);
  std::string opSym = isProd ? " * " : " + ";

  b.line("{");
  b.indent();

  // Forward SIMD scan directly over thread-owned registers without staging
  // nElems through threadgroup memory. Single-simdgroup scans need 0 SRAM and
  // 0 barriers; multi-simdgroup scans ping-pong two numSg-wide slots (1
  // barrier per chunk + 1 trailing barrier before pool reuse).
  if (!reverse && !isI64 && tgSize >= 32) {
    uint32_t numSg = tgSize / 32u;
    std::string prefFn =
        isProd ? "simd_prefix_exclusive_product" : "simd_prefix_exclusive_sum";
    std::string redFn = isProd ? "simd_product" : "simd_sum";
    std::string carryVar = "t_carry_" + sfx;
    b.line(accTy + " " + carryVar + " = " + idLit + ";");
    bool useDoubleBuf = (numSg > 1u && quota > 1 && nElems >= numSg);
    if (numSg > 1u) {
      b.line("threadgroup " + accTy + "* sg_buf = reinterpret_cast<threadgroup " +
             accTy + "*>(" + smemBytesName + ");");
    }
    if (quota <= 8)
      b.line("#pragma unroll");
    b.line("for (uint q = 0u; q < " + std::to_string(quota) + "u; ++q) {");
    b.indent();
    b.line("uint lin = tenon_tid + q * " + std::to_string(tgSize) + "u;");
    b.line(accTy + " v = (lin < " + std::to_string(nElems) + "u) ? " + accTy +
           "(" + inArrVar + "[q]) : " + idLit + ";");
    b.line(accTy + " exc = " + prefFn + "(v);");
    b.line(accTy + " sg_tot = " + redFn + "(v);");
    if (numSg > 1u) {
      std::string bankExpr =
          useDoubleBuf ? ("((q & 1u) * " + std::to_string(numSg) + "u) + ")
                       : "";
      b.line("if (tenon_lane == 0u) sg_buf[" + bankExpr +
             "tenon_sgid] = sg_tot;");
      b.line("threadgroup_barrier(mem_flags::mem_threadgroup);");
      b.line(accTy + " sg_v = (tenon_lane < " + std::to_string(numSg) +
             "u) ? sg_buf[" + bankExpr + "tenon_lane] : " + idLit + ";");
      b.line(accTy + " sg_pre = simd_shuffle(" + prefFn +
             "(sg_v), ushort(tenon_sgid));");
      b.line(accTy + " chunk_tot = " + redFn + "(sg_v);");
      b.line("exc = (" + carryVar + opSym + "sg_pre)" + opSym + "exc;");
      b.line(carryVar + " = " + carryVar + opSym + "chunk_tot;");
      if (!useDoubleBuf && quota > 1)
        b.line("threadgroup_barrier(mem_flags::mem_threadgroup);");
    } else {
      b.line("exc = " + carryVar + opSym + "exc;");
      b.line(carryVar + " = " + carryVar + opSym + "sg_tot;");
    }
    std::string finalV = exclusive ? "exc" : ("(exc" + opSym + "v)");
    b.line("if (lin < " + std::to_string(nElems) + "u) " + outArrVar +
           "[q] = " + outTy + "(" + finalV + ");");
    b.dedent();
    b.line("}");
    if (numSg > 1u)
      b.line("threadgroup_barrier(mem_flags::mem_threadgroup);");
    b.dedent();
    b.line("}");
    return;
  }

  b.line("threadgroup " + accTy + "* t_sc_" + sfx +
         " = reinterpret_cast<threadgroup " + accTy + "*>(" + smemBytesName +
         ");");
  b.line("#pragma unroll");
  b.line("for (uint q = 0u; q < " + std::to_string(quota) + "u; ++q) {");
  b.indent();
  b.line("uint lin = tenon_tid + q * " + std::to_string(tgSize) + "u;");
  b.line("if (lin < " + std::to_string(nElems) + "u) {");
  b.indent();
  std::string dstIdx =
      reverse ? ("(" + std::to_string(nElems - 1) + "u - lin)") : "lin";
  b.line("t_sc_" + sfx + "[" + dstIdx + "] = " + accTy + "(" + inArrVar +
         "[q]);");
  b.dedent();
  b.line("}");
  b.dedent();
  b.line("}");
  b.line("threadgroup_barrier(mem_flags::mem_threadgroup);");

  if (!isI64 && tgSize >= 32) {
    uint32_t numSg = tgSize / 32u;
    std::string carryVar = "t_carry_" + sfx;
    b.line(accTy + " " + carryVar + " = " + idLit + ";");
    std::string prefFn =
        isProd ? "simd_prefix_exclusive_product" : "simd_prefix_exclusive_sum";
    std::string redFn = isProd ? "simd_product" : "simd_sum";
    if (numSg > 1u) {
      b.line("threadgroup " + accTy + "* sg_buf = t_sc_" + sfx + " + " +
             std::to_string(nElems) + "u;");
    }
    b.line("for (uint base = 0u; base < " + std::to_string(nElems) +
           "u; base += " + std::to_string(tgSize) + "u) {");
    b.indent();
    b.line("uint idx = base + tenon_tid;");
    b.line(accTy + " v = (idx < " + std::to_string(nElems) + "u) ? t_sc_" +
           sfx + "[idx] : " + idLit + ";");
    b.line(accTy + " exc = " + prefFn + "(v);");
    b.line(accTy + " sg_tot = " + redFn + "(v);");
    if (numSg > 1u) {
      b.line("if (tenon_lane == 0u) sg_buf[tenon_sgid] = sg_tot;");
      b.line("threadgroup_barrier(mem_flags::mem_threadgroup);");
      b.line(accTy + " sg_v = (tenon_lane < " + std::to_string(numSg) +
             "u) ? sg_buf[tenon_lane] : " + idLit + ";");
      b.line(accTy + " sg_pre = simd_shuffle(" + prefFn +
             "(sg_v), ushort(tenon_sgid));");
      b.line(accTy + " chunk_tot = " + redFn + "(sg_v);");
      b.line("exc = (" + carryVar + opSym + "sg_pre)" + opSym + "exc;");
      b.line(carryVar + " = " + carryVar + opSym + "chunk_tot;");
      b.line("threadgroup_barrier(mem_flags::mem_threadgroup);");
    } else {
      b.line("exc = " + carryVar + opSym + "exc;");
      b.line(carryVar + " = " + carryVar + opSym + "sg_tot;");
    }
    std::string finalV = exclusive ? "exc" : ("(exc" + opSym + "v)");
    b.line("if (idx < " + std::to_string(nElems) + "u) t_sc_" + sfx +
           "[idx] = " + finalV + ";");
    b.dedent();
    b.line("}");
    b.line("threadgroup_barrier(mem_flags::mem_threadgroup);");
  } else {
    b.line("if (tenon_tid == 0u) {");
    b.indent();
    b.line(accTy + " run = " + idLit + ";");
    b.line("for (uint i = 0u; i < " + std::to_string(nElems) + "u; ++i) {");
    b.indent();
    b.line(accTy + " cur = t_sc_" + sfx + "[i];");
    if (exclusive) {
      b.line("t_sc_" + sfx + "[i] = run;");
      b.line("run = run" + opSym + "cur;");
    } else {
      b.line("run = run" + opSym + "cur;");
      b.line("t_sc_" + sfx + "[i] = run;");
    }
    b.dedent();
    b.line("}");
    b.dedent();
    b.line("}");
    b.line("threadgroup_barrier(mem_flags::mem_threadgroup);");
  }

  b.line("#pragma unroll");
  b.line("for (uint q = 0u; q < " + std::to_string(quota) + "u; ++q) {");
  b.indent();
  b.line("uint lin = tenon_tid + q * " + std::to_string(tgSize) + "u;");
  b.line("if (lin < " + std::to_string(nElems) + "u) {");
  b.indent();
  std::string srcIdx =
      reverse ? ("(" + std::to_string(nElems - 1) + "u - lin)") : "lin";
  b.line(outArrVar + "[q] = " + outTy + "(t_sc_" + sfx + "[" + srcIdx + "]);");
  b.dedent();
  b.line("}");
  b.dedent();
  b.line("}");
  b.line("threadgroup_barrier(mem_flags::mem_threadgroup);");
  b.dedent();
  b.line("}");
}

} // namespace tenon::m1::detail
