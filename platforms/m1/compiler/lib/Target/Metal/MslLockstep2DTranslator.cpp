#include "MslLockstep2DTranslator.hpp"
#include "MslExprEmitter.hpp"
#include "tenon-mlir/Passes/ScheduleUtils.h"

#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/TypeUtilities.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"

#include <algorithm>

using namespace mlir;
using namespace mlir::tenon::hl;

namespace tenon::m1::detail {

DenseMap<Value, Role2D> inferRoles2D(func::FuncOp funcOp, int64_t R, int64_t C,
                                     bool is2D, bool hasReduceAxis1) {
  DenseMap<Value, Role2D> roles;

  auto classifyType = [&](Value v) -> Role2D {
    auto rtt = mlir::dyn_cast<RankedTensorType>(v.getType());
    if (!rtt || !rtt.hasStaticShape())
      return Role2D::Scalar;
    if (rtt.getRank() == 2) {
      int64_t d0 = rtt.getDimSize(0), d1 = rtt.getDimSize(1);
      if (d0 == 1 && d1 == 1)
        return Role2D::Scalar;
      if (d0 == 1)
        return Role2D::Col;
      if (d1 == 1)
        return Role2D::Row;
      return Role2D::Tile2D;
    }
    if (rtt.getRank() == 1) {
      int64_t d = rtt.getDimSize(0);
      if (d == 1)
        return Role2D::Scalar;
      if (!is2D)
        return Role2D::Col;
      if (d == R && d != C)
        return Role2D::Row;
      if (d == C && d != R)
        return Role2D::Col;
      return Role2D::Unknown;
    }
    return Role2D::Scalar;
  };

  funcOp.walk([&](Operation *op) {
    for (Value res : op->getResults())
      roles[res] = classifyType(res);
    for (Region &reg : op->getRegions())
      for (Block &blk : reg)
        for (BlockArgument arg : blk.getArguments())
          roles[arg] = classifyType(arg);
  });

  // Seed 1D ExpandDimsOp inputs directly from explicit axis before fixed-point
  // propagation so square R == C tiles never suffer axis ambiguity.
  funcOp.walk([&](ExpandDimsOp ed) {
    if (auto inTy = mlir::dyn_cast<RankedTensorType>(ed.getInput().getType());
        inTy && inTy.getRank() == 1 && inTy.getDimSize(0) > 1) {
      Role2D axRole = (ed.getAxis() == 1) ? Role2D::Row : Role2D::Col;
      roles[ed.getInput()] = axRole;
      roles[ed.getResult()] = axRole;
    }
  });

  for (int iter = 0; iter < 12; ++iter) {
    bool changed = false;
    auto setIfUnknown = [&](Value v, Role2D r) {
      if (r == Role2D::Row || r == Role2D::Col) {
        if (roles.lookup(v) == Role2D::Unknown) {
          roles[v] = r;
          changed = true;
        }
      }
    };
    funcOp.walk([&](Operation *op) {
      if (auto ed = mlir::dyn_cast<ExpandDimsOp>(op)) {
        Role2D axR = (ed.getAxis() == 1) ? Role2D::Row : Role2D::Col;
        setIfUnknown(ed.getInput(), axR);
        setIfUnknown(ed.getResult(), axR);
      } else if (auto red = mlir::dyn_cast<ReduceOp>(op)) {
        if (auto inTy =
                mlir::dyn_cast<RankedTensorType>(red.getInput().getType())) {
          if (inTy.getRank() == 2)
            setIfUnknown(red.getResult(),
                         red.getAxis() == 1 ? Role2D::Row : Role2D::Col);
        }
      } else if (auto forOp = mlir::dyn_cast<scf::ForOp>(op)) {
        auto yieldOp =
            mlir::cast<scf::YieldOp>(forOp.getBody()->getTerminator());
        for (size_t i = 0; i < forOp.getNumResults(); ++i) {
          Role2D r = roles.lookup(forOp.getResult(i));
          if (r == Role2D::Unknown)
            r = roles.lookup(forOp.getInitArgs()[i]);
          if (r == Role2D::Unknown)
            r = roles.lookup(yieldOp.getOperand(i));
          setIfUnknown(forOp.getResult(i), r);
          setIfUnknown(forOp.getRegionIterArgs()[i], r);
          setIfUnknown(forOp.getInitArgs()[i], r);
          setIfUnknown(yieldOp.getOperand(i), r);
        }
      } else if (op->getNumResults() == 1 &&
                 !mlir::isa<BroadcastOp, SplatOp, ArangeOp>(op)) {
        Role2D resR = roles.lookup(op->getResult(0));
        for (Value opnd : op->getOperands()) {
          Role2D opR = roles.lookup(opnd);
          if (resR == Role2D::Unknown &&
              (opR == Role2D::Row || opR == Role2D::Col)) {
            setIfUnknown(op->getResult(0), opR);
            resR = opR;
          } else if (opR == Role2D::Unknown &&
                     (resR == Role2D::Row || resR == Role2D::Col)) {
            setIfUnknown(opnd, resR);
          }
        }
      }
    });
    if (!changed)
      break;
  }

  Role2D fallback = (!is2D || hasReduceAxis1) ? Role2D::Col : Role2D::Row;
  for (auto &kv : roles) {
    if (kv.second == Role2D::Unknown)
      kv.second = fallback;
  }
  return roles;
}

bool isReduceCols(Operation *redOpGeneric,
                  const DenseMap<Value, Role2D> &roles, bool is2D) {
  auto redOp = mlir::cast<ReduceOp>(redOpGeneric);
  auto inTy = mlir::cast<RankedTensorType>(redOp.getInput().getType());
  if (inTy.getRank() == 2)
    return redOp.getAxis() == 1;
  return !is2D || roles.lookup(redOp.getInput()) == Role2D::Col;
}

static bool isSupportedLockstepScan(ScanOp scOp,
                                    const DenseMap<Value, Role2D> &roles,
                                    bool is2D) {
  if (scOp.getReverse())
    return false;
  auto inTy = mlir::dyn_cast<RankedTensorType>(scOp.getInput().getType());
  if (!inTy || !inTy.hasStaticShape())
    return false;
  int64_t rank = inTy.getRank();
  int64_t ax = scOp.getAxis();
  if (rank == 1) {
    if (ax != 0 || (is2D && roles.lookup(scOp.getInput()) != Role2D::Col))
      return false;
  } else if (rank == 2) {
    if (ax != 1)
      return false;
  } else {
    return false;
  }
  if (inTy.getDimSize(ax) < 2)
    return false;
  Type et = inTy.getElementType();
  if (!et.isF32() && !et.isF16() && !et.isInteger(32))
    return false;
  StringRef k = scOp.getKind();
  return k == "cumsum" || k == "sum" || k == "add" || k == "cumprod" ||
         k == "prod" || k == "mul";
}

bool canUseLockstepReducePath(func::FuncOp funcOp, int64_t R, int64_t C,
                              bool is2D,
                              const DenseMap<Value, Role2D> &roles) {
  bool ok = true;
  funcOp.walk([&](Operation *op) {
    if (!ok)
      return;
    if (mlir::isa<DotOp, PermuteOp, ReshapeOp, GatherOp, ConcatOp,
                  scf::WhileOp>(op)) {
      ok = false;
      return;
    }
    if (auto sc = mlir::dyn_cast<ScanOp>(op)) {
      if (!isSupportedLockstepScan(sc, roles, is2D))
        ok = false;
      return;
    }
    for (Value res : op->getResults()) {
      auto rtt = mlir::dyn_cast<RankedTensorType>(res.getType());
      if (!rtt || !rtt.hasStaticShape())
        continue;
      if (rtt.getRank() > 2) {
        ok = false;
        return;
      }
      if (rtt.getRank() == 2) {
        int64_t d0 = rtt.getDimSize(0), d1 = rtt.getDimSize(1);
        if ((d0 > 1 && d0 != R) || (d1 > 1 && d1 != C)) {
          ok = false;
          return;
        }
      } else if (rtt.getRank() == 1) {
        int64_t d = rtt.getDimSize(0);
        if (d > 1) {
          Role2D r = roles.lookup(res);
          int64_t expected = (r == Role2D::Row) ? R : C;
          if (d != expected) {
            ok = false;
            return;
          }
        }
      }
    }
  });
  return ok;
}

namespace {

struct Layout2D {
  bool is2D = false;
  bool useTid3 = false;
  int64_t R = 1, C = 1;
  int64_t vecW = 1, C_vec = 1;
  int64_t numRowGroups = 1, colThreads = 32;
  int64_t subSgRows = 1;
  int64_t ER = 1, EC = 1;
  uint32_t tgX = 32, tgY = 1;
  uint32_t redBankStride = 0;
  bool useRedBank = false;
  std::string baseR = "0", baseC = "int(tenon_lane)";
  bool needRBounds = false, needCBounds = false;
  bool colReduceCrossSg = false, rowReduceCrossSg = false;
};

static bool isColInvariant(Value v, const DenseMap<Value, Role2D> &roles,
                           int depth = 0) {
  if (!v || depth > 8)
    return false;
  Role2D r = roles.lookup(v);
  if (r == Role2D::Scalar || r == Role2D::Row)
    return true;
  if (auto *def = v.getDefiningOp()) {
    if (mlir::isa<arith::ConstantOp>(def))
      return true;
    if (mlir::isa<SplatOp, ExpandDimsOp, BroadcastOp>(def))
      return isColInvariant(def->getOperand(0), roles, depth + 1);
  }
  return false;
}

static bool isConstIntOne(Value x) {
  if (auto c = mlir::tenon::resolveConstInt(x))
    return *c == 1;
  if (auto c = x.getDefiningOp<arith::ConstantOp>()) {
    if (auto ia = mlir::dyn_cast<IntegerAttr>(c.getValue()))
      return ia.getInt() == 1;
    if (auto da = mlir::dyn_cast<DenseElementsAttr>(c.getValue());
        da && da.isSplat() && mlir::isa<IntegerType>(da.getElementType()))
      return da.getSplatValue<APInt>().getSExtValue() == 1;
  }
  return false;
}

static bool isUnitStrideCol(Value v, const DenseMap<Value, Role2D> &roles,
                            int depth = 0) {
  if (!v || depth > 16)
    return false;
  Operation *def = v.getDefiningOp();
  if (!def)
    return false;
  if (mlir::isa<ArangeOp>(def))
    return roles.lookup(v) == Role2D::Col;
  if (mlir::isa<ExpandDimsOp, BroadcastOp, arith::ExtSIOp, arith::ExtUIOp,
                arith::IndexCastOp, arith::IndexCastUIOp>(def))
    return isUnitStrideCol(def->getOperand(0), roles, depth + 1);
  if (auto add = mlir::dyn_cast<arith::AddIOp>(def))
    return (isUnitStrideCol(add.getLhs(), roles, depth + 1) &&
            isColInvariant(add.getRhs(), roles)) ||
           (isUnitStrideCol(add.getRhs(), roles, depth + 1) &&
            isColInvariant(add.getLhs(), roles));
  if (auto sub = mlir::dyn_cast<arith::SubIOp>(def))
    return isUnitStrideCol(sub.getLhs(), roles, depth + 1) &&
           isColInvariant(sub.getRhs(), roles);
  if (auto mul = mlir::dyn_cast<arith::MulIOp>(def)) {
    return (isUnitStrideCol(mul.getLhs(), roles, depth + 1) &&
            isConstIntOne(mul.getRhs())) ||
           (isUnitStrideCol(mul.getRhs(), roles, depth + 1) &&
            isConstIntOne(mul.getLhs()));
  }
  return false;
}

static bool isColOffsetStaticallyAligned(Value v,
                                         const DenseMap<Value, Role2D> &roles,
                                         int64_t W, int depth = 0) {
  if (W <= 1)
    return true;
  if (!v || depth > 16)
    return false;
  if (isColInvariant(v, roles))
    return mlir::tenon::knownDivisibleBy(v, W);
  Operation *def = v.getDefiningOp();
  if (!def)
    return false;
  if (auto ar = mlir::dyn_cast<ArangeOp>(def))
    return roles.lookup(v) == Role2D::Col && (ar.getStart() % W) == 0;
  if (mlir::isa<ExpandDimsOp, BroadcastOp, arith::ExtSIOp, arith::ExtUIOp,
                arith::IndexCastOp, arith::IndexCastUIOp>(def))
    return isColOffsetStaticallyAligned(def->getOperand(0), roles, W,
                                        depth + 1);
  if (auto add = mlir::dyn_cast<arith::AddIOp>(def))
    return isColOffsetStaticallyAligned(add.getLhs(), roles, W, depth + 1) &&
           isColOffsetStaticallyAligned(add.getRhs(), roles, W, depth + 1);
  if (auto sub = mlir::dyn_cast<arith::SubIOp>(def))
    return isColOffsetStaticallyAligned(sub.getLhs(), roles, W, depth + 1) &&
           isColOffsetStaticallyAligned(sub.getRhs(), roles, W, depth + 1);
  if (auto mul = mlir::dyn_cast<arith::MulIOp>(def)) {
    if (isConstIntOne(mul.getRhs()))
      return isColOffsetStaticallyAligned(mul.getLhs(), roles, W, depth + 1);
    if (isConstIntOne(mul.getLhs()))
      return isColOffsetStaticallyAligned(mul.getRhs(), roles, W, depth + 1);
  }
  return false;
}

static bool isSimpleUpperColMask(Value m, const DenseMap<Value, Role2D> &roles,
                                 int depth = 0) {
  if (!m)
    return true;
  if (depth > 12)
    return false;
  if (isColInvariant(m, roles))
    return true;
  if (auto *def = m.getDefiningOp();
      def && mlir::isa<ExpandDimsOp, BroadcastOp>(def))
    return isSimpleUpperColMask(def->getOperand(0), roles, depth + 1);
  if (auto cmp = m.getDefiningOp<arith::CmpIOp>()) {
    auto p = cmp.getPredicate();
    if ((p == arith::CmpIPredicate::slt || p == arith::CmpIPredicate::sle) &&
        isUnitStrideCol(cmp.getLhs(), roles) &&
        isColInvariant(cmp.getRhs(), roles))
      return true;
    if ((p == arith::CmpIPredicate::sgt || p == arith::CmpIPredicate::sge) &&
        isUnitStrideCol(cmp.getRhs(), roles) &&
        isColInvariant(cmp.getLhs(), roles))
      return true;
  }
  if (auto a = m.getDefiningOp<arith::AndIOp>())
    return isSimpleUpperColMask(a.getLhs(), roles, depth + 1) &&
           isSimpleUpperColMask(a.getRhs(), roles, depth + 1);
  return false;
}

static bool isInlineIndexOp(Operation *op) {
  return mlir::isa<ArangeOp, SplatOp, ExpandDimsOp, BroadcastOp, arith::AddIOp,
                   arith::SubIOp, arith::MulIOp, arith::CmpIOp, arith::AndIOp,
                   arith::OrIOp, arith::XOrIOp, arith::ExtSIOp, arith::ExtUIOp,
                   arith::TruncIOp, arith::IndexCastOp, arith::IndexCastUIOp>(
      op);
}

static bool canUseLockstepVec(func::FuncOp funcOp, bool is2D, int64_t R,
                              int64_t C, int64_t W,
                              const DenseMap<Value, Role2D> &roles) {
  int64_t minC = 64;
  if (is2D) {
    bool subWarp16 = (W == 4 && C == 64 && R >= 2 && (R % 2) == 0);
    minC = subWarp16 ? 64 : (32 * W);
  }
  if (C < minC || (C % W) != 0)
    return false;
  auto isVecRole = [](Role2D r) {
    return r == Role2D::Col || r == Role2D::Tile2D;
  };
  auto isColInlineExpr = [&](Value v) {
    if (isColInvariant(v, roles))
      return false;
    if (auto *def = v.getDefiningOp())
      return isInlineIndexOp(def);
    return false;
  };
  bool ok = true;
  funcOp.walk([&](Operation *op) {
    if (!ok || mlir::isa<func::FuncOp, func::ReturnOp, scf::YieldOp,
                         ProgramIdOp, NumProgramsOp, memref::CastOp,
                         arith::ConstantOp, SplatOp, ExpandDimsOp,
                         BroadcastOp>(op))
      return;
    if (auto ar = mlir::dyn_cast<ArangeOp>(op)) {
      if (roles.lookup(ar.getResult()) == Role2D::Col &&
          (ar.getEnd() - ar.getStart()) != C)
        ok = false;
      return;
    }
    if (auto red = mlir::dyn_cast<ReduceOp>(op)) {
      StringRef k = red.getKind();
      Type inEt = getElementTypeOrSelf(red.getInput().getType());
      if (k == "argmax" || k == "argmin" || !isReduceCols(red, roles, is2D) ||
          (!inEt.isF32() && !inEt.isF16()) || isColInlineExpr(red.getInput()))
        ok = false;
      return;
    }
    if (auto sc = mlir::dyn_cast<ScanOp>(op)) {
      Type inEt = getElementTypeOrSelf(sc.getInput().getType());
      if (!isSupportedLockstepScan(sc, roles, is2D) ||
          (!inEt.isF32() && !inEt.isF16()) || isColInlineExpr(sc.getInput()))
        ok = false;
      return;
    }
    if (auto at = mlir::dyn_cast<AtomicAddOp>(op)) {
      if (isVecRole(roles.lookup(at.getOffset())))
        ok = false;
      return;
    }
    if (auto ld = mlir::dyn_cast<LoadOp>(op)) {
      if (!isVecRole(roles.lookup(ld.getResult())))
        return;
      Type et = getElementTypeOrSelf(ld.getType());
      if ((!et.isF32() && !et.isF16()) ||
          !isUnitStrideCol(ld.getOffset(), roles) ||
          !isSimpleUpperColMask(ld.getMask(), roles) ||
          (ld.getOther() && !isColInvariant(ld.getOther(), roles)))
        ok = false;
      return;
    }
    if (auto st = mlir::dyn_cast<StoreOp>(op)) {
      if (!isVecRole(roles.lookup(st.getOffset())))
        return;
      Type et = getElementTypeOrSelf(st.getValue().getType());
      if ((!et.isF32() && !et.isF16()) ||
          !isUnitStrideCol(st.getOffset(), roles) ||
          !isSimpleUpperColMask(st.getMask(), roles))
        ok = false;
      return;
    }
    if (auto fo = mlir::dyn_cast<scf::ForOp>(op)) {
      for (Value r : fo.getResults())
        if (isVecRole(roles.lookup(r))) {
          Type et = getElementTypeOrSelf(r.getType());
          if (!et.isF32() && !et.isF16())
            ok = false;
        }
      return;
    }
    if (auto io = mlir::dyn_cast<scf::IfOp>(op)) {
      for (Value r : io.getResults())
        if (isVecRole(roles.lookup(r)))
          ok = false;
      return;
    }
    if (op->getNumResults() == 1 &&
        isVecRole(roles.lookup(op->getResult(0))) && isInlineIndexOp(op)) {
      bool hasMatVec = false;
      for (Value opnd : op->getOperands()) {
        if (isColInvariant(opnd, roles) || isColInlineExpr(opnd))
          continue;
        hasMatVec = true;
      }
      if (hasMatVec &&
          !getElementTypeOrSelf(op->getResult(0).getType()).isInteger(1)) {
        ok = false;
        return;
      }
      return;
    }
    if (op->getNumResults() == 1 &&
        isVecRole(roles.lookup(op->getResult(0))) && !isInlineIndexOp(op)) {
      Type et = getElementTypeOrSelf(op->getResult(0).getType());
      if (!et.isF32() && !et.isF16() && !et.isInteger(1)) {
        ok = false;
        return;
      }
      for (Value opnd : op->getOperands()) {
        if (isColInvariant(opnd, roles))
          continue;
        Type oet = getElementTypeOrSelf(opnd.getType());
        if (!oet.isF32() && !oet.isF16() && !oet.isInteger(1)) {
          ok = false;
          return;
        }
      }
    }
  });
  return ok;
}

static bool needsRedBankToggle(func::FuncOp funcOp,
                               const DenseMap<Value, Role2D> &roles,
                               bool is2D) {
  int colRedCount = 0;
  bool inLoopOrMultiRow = false;
  funcOp.walk([&](ReduceOp redOp) {
    auto inTy = mlir::dyn_cast<RankedTensorType>(redOp.getInput().getType());
    int64_t ax = redOp.getAxis();
    if (!inTy || !inTy.hasStaticShape() || ax < 0 || ax >= inTy.getRank() ||
        inTy.getDimSize(ax) <= 1)
      return;
    if (!isReduceCols(redOp, roles, is2D))
      return;
    ++colRedCount;
    StringRef k = redOp.getKind();
    if (k == "argmax" || k == "argmin")
      ++colRedCount;
    for (Operation *p = redOp->getParentOp(); p; p = p->getParentOp())
      if (mlir::isa<scf::ForOp>(p))
        inLoopOrMultiRow = true;
    if (roles.lookup(redOp.getResult()) == Role2D::Row)
      inLoopOrMultiRow = true;
  });
  funcOp.walk([&](ScanOp) { inLoopOrMultiRow = true; });
  return inLoopOrMultiRow || colRedCount > 1;
}

class Lockstep2DEmitter {
public:
  Lockstep2DEmitter(func::FuncOp funcOp, const CompileOptions &opts,
                    bool fastMath, MslBuilder &b, bool &fastLoopEmitted,
                    int &varCounter, std::string &error)
      : funcOp_(funcOp), opts_(opts), fastMath_(fastMath), b_(b),
        fastLoopEmitted_(fastLoopEmitted), varCounter_(varCounter),
        error_(error) {}

  std::string freshVar(const std::string &prefix = "v") {
    return prefix + std::to_string(varCounter_++);
  }

  static std::string redBufName(Type redElemTy) {
    if (redElemTy.isInteger(64) || redElemTy.isIndex())
      return "tenon_red_i64";
    if (redElemTy.isF32() || redElemTy.isF16())
      return "tenon_red_f32";
    return "tenon_red_i32";
  }

  void emitSubSimdReduce(const std::string &localVar, const std::string &outVar,
                         StringRef kind, Type redElemTy, int64_t width) {
    std::string redTy =
        redElemTy.isF16() ? "float" : mlirElemTypeToMsl(redElemTy);
    b_.line(redTy + " " + outVar + " = " + localVar + ";");
    for (int64_t d = width / 2; d >= 1; d >>= 1) {
      std::string shuf =
          "simd_shuffle_xor(" + outVar + ", " + std::to_string(d) + "u)";
      b_.line(outVar + " = " + reduceCombineExpr(kind, outVar, shuf) + ";");
    }
  }

  void emitThreadgroupReduce(const std::string &localVar,
                             const std::string &outVar, StringRef kind,
                             Type redElemTy, const Layout2D &L) {
    bool isBool = redElemTy.isInteger(1);
    std::string redTy =
        redElemTy.isF16() ? "float" : mlirElemTypeToMsl(redElemTy);
    std::string declTy = isBool ? "bool" : redTy;
    std::string idExpr = reduceIdentityExpr(
        kind,
        redElemTy.isF16() ? Float32Type::get(funcOp_.getContext()) : redElemTy);
    std::string simdVar = freshVar("sred");
    b_.line(declTy + " " + simdVar + " = " + simdReduceCall(kind, localVar) +
            ";");
    if (L.tgX <= 32) {
      b_.line(declTy + " " + outVar + " = " + simdVar + ";");
      return;
    }
    uint32_t numSg = L.tgX / 32;
    std::string buf = redBufName(redElemTy);
    std::string bankIdx = L.useRedBank ? "tenon_rbank + " : "";
    b_.line("if (tenon_lane == 0u) " + buf + "[" + bankIdx + "tenon_sgid] = " +
            (isBool ? ("(" + simdVar + " ? 1 : 0)") : simdVar) + ";");
    b_.line("threadgroup_barrier(mem_flags::mem_threadgroup);");
    std::string sgVar = freshVar("sg");
    std::string laneLd =
        isBool ? ("(" + buf + "[" + bankIdx + "tenon_lane] != 0)")
               : (buf + "[" + bankIdx + "tenon_lane]");
    b_.line(declTy + " " + sgVar + " = (tenon_lane < " +
            std::to_string(numSg) + "u) ? " + laneLd + " : " + idExpr + ";");
    b_.line(declTy + " " + outVar + " = " + simdReduceCall(kind, sgVar) + ";");
    if (L.useRedBank)
      b_.line("tenon_rbank ^= " + std::to_string(L.redBankStride) + "u;");
  }

  bool emitBlock(Block &block, DenseMap<Value, std::string> &env,
                 const DenseMap<Value, Role2D> &declaredRoles,
                 DenseMap<Value, Role2D> &storageRoles,
                 DenseSet<Value> &inlineVals, DenseSet<Value> &computeInline,
                 const Layout2D &L,
                 const std::vector<std::pair<std::string, Role2D>> *yieldTargets,
                 bool fastUnmaskedAligned = false,
                 const DenseSet<Value> *provenTrueMasks = nullptr) {
    auto roleVecW = [&](Role2D r) -> int64_t {
      return (L.vecW > 1 && (r == Role2D::Col || r == Role2D::Tile2D)) ? L.vecW
                                                                       : 1;
    };
    auto roleWriteGuard = [&](Role2D r) -> std::string {
      if (r == Role2D::Scalar)
        return L.useTid3 ? "(tenon_tid3.x == 0u && tenon_tid3.y == 0u)"
                         : "tenon_tid == 0u";
      if (r == Role2D::Row) {
        if (L.subSgRows > 1)
          return "(tenon_lane & " + std::to_string(L.colThreads - 1) +
                 "u) == 0u";
        return (L.numRowGroups > 1)
                   ? (L.useTid3 ? "tenon_tid3.x == 0u" : "tenon_lane == 0u")
                   : "tenon_tid == 0u";
      }
      if (r == Role2D::Col && L.numRowGroups > 1) {
        if (L.subSgRows > 1) {
          std::string laneOk =
              "tenon_lane < " + std::to_string(L.colThreads) + "u";
          return (L.tgX <= 32) ? laneOk : ("(tenon_sgid == 0u && " + laneOk + ")");
        }
        return L.useTid3 ? "tenon_tid3.y == 0u" : "tenon_sgid == 0u";
      }
      return "";
    };
    auto roleCount = [&](Role2D r) -> int64_t {
      switch (r) {
      case Role2D::Row:
        return L.ER;
      case Role2D::Col:
        return L.EC;
      case Role2D::Tile2D:
        return L.ER * L.EC;
      default:
        return 1;
      }
    };
    auto elemRef = [&](const std::string &var, Role2D r, const std::string &ir,
                       const std::string &ic) -> std::string {
      if (r == Role2D::Row && L.ER > 1)
        return var + "[" + ir + "]";
      if (r == Role2D::Col && L.EC > 1)
        return var + "[" + ic + "]";
      if (r == Role2D::Tile2D && L.ER * L.EC > 1) {
        if (L.ER == 1)
          return var + "[" + ic + "]";
        if (L.EC == 1)
          return var + "[" + ir + "]";
        return var + "[(" + ir + ") * " + std::to_string(L.EC) + " + (" + ic +
               ")]";
      }
      return var;
    };

    bool inlineFailed = false;
    std::function<std::string(Value, const std::string &, const std::string &,
                              const std::string &, const std::string &,
                              int64_t)>
        getAtImpl;
    std::function<std::string(Value, const std::string &, const std::string &,
                              const std::string &, const std::string &)>
        evalInline = [&](Value v, const std::string &ir, const std::string &ic,
                         const std::string &rIdx,
                         const std::string &cIdx) -> std::string {
      if (!inlineVals.contains(v)) {
        if (computeInline.contains(v))
          return getAtImpl(v, ir, ic, rIdx, cIdx, 1);
        return elemRef(env.lookup(v), storageRoles.lookup(v), ir, ic);
      }
      Operation *def = v.getDefiningOp();
      if (auto ar = mlir::dyn_cast<ArangeOp>(def)) {
        Role2D r = declaredRoles.lookup(v);
        std::string ty = mlirElemTypeToMsl(ar.getType());
        std::string idx =
            (r == Role2D::Scalar) ? "0" : ((r == Role2D::Row) ? rIdx : cIdx);
        std::string expr = ty + "(" + idx + ")";
        if (ar.getStart() != 0)
          expr = "(" + formatIntLiteral(ar.getStart(), ar.getType()) + " + " +
                 expr + ")";
        return expr;
      }
      if (auto sp = mlir::dyn_cast<SplatOp>(def))
        return evalInline(sp.getInput(), ir, ic, rIdx, cIdx);
      if (auto ed = mlir::dyn_cast<ExpandDimsOp>(def))
        return evalInline(ed.getInput(), ir, ic, rIdx, cIdx);
      if (auto bc = mlir::dyn_cast<BroadcastOp>(def))
        return evalInline(bc.getInput(), ir, ic, rIdx, cIdx);
      auto exprOpt = emitArithOrMathExpr(
          def, [&](Value x) { return evalInline(x, ir, ic, rIdx, cIdx); }, 1,
          b_, error_, fastMath_);
      if (!exprOpt) {
        inlineFailed = true;
        return "";
      }
      return *exprOpt;
    };

    getAtImpl = [&](Value v, const std::string &ir, const std::string &ic,
                    const std::string &rIdx, const std::string &cIdx,
                    int64_t targetW) -> std::string {
      if (inlineVals.contains(v)) {
        if (targetW <= 1)
          return evalInline(v, ir, ic, rIdx, cIdx);
        if (isColInvariant(v, declaredRoles)) {
          std::string e = evalInline(v, ir, ic, rIdx, cIdx);
          return mlirVecTypeToMsl(v.getType(), targetW) + "(" + e + ")";
        }
        if (provenTrueMasks && provenTrueMasks->contains(v))
          return mlirVecTypeToMsl(v.getType(), targetW) + "(true)";
        std::string vecStr = mlirVecTypeToMsl(v.getType(), targetW) + "(";
        for (int64_t lane = 0; lane < targetW; ++lane) {
          if (lane > 0)
            vecStr += ", ";
          std::string cLane =
              (lane == 0) ? cIdx : ("(" + cIdx + " + " + std::to_string(lane) + ")");
          vecStr += evalInline(v, ir, ic, rIdx, cLane);
        }
        vecStr += ")";
        return vecStr;
      }
      if (computeInline.contains(v)) {
        Operation *def = v.getDefiningOp();
        int64_t opW = roleVecW(declaredRoles.lookup(v));
        if (auto sel = mlir::dyn_cast<arith::SelectOp>(def)) {
          if (provenTrueMasks && provenTrueMasks->contains(sel.getCondition()))
            return getAtImpl(sel.getTrueValue(), ir, ic, rIdx, cIdx, targetW);
        }
        auto exprOpt = emitArithOrMathExpr(
            def,
            [&](Value x) { return getAtImpl(x, ir, ic, rIdx, cIdx, opW); }, opW,
            b_, error_, fastMath_);
        if (!exprOpt) {
          inlineFailed = true;
          return "";
        }
        std::string e = *exprOpt;
        if (targetW > 1 && opW == 1)
          return mlirVecTypeToMsl(v.getType(), targetW) + "(" + e + ")";
        return e;
      }
      Role2D sr = storageRoles.lookup(v);
      std::string e = elemRef(env.lookup(v), sr, ir, ic);
      if (targetW > 1 && roleVecW(sr) == 1)
        return mlirVecTypeToMsl(v.getType(), targetW) + "(" + e + ")";
      return e;
    };

    auto getAt = [&](Value v, const std::string &ir, const std::string &ic,
                     const std::string &rIdx, const std::string &cIdx,
                     int64_t targetW = 1) {
      return getAtImpl(v, ir, ic, rIdx, cIdx, targetW);
    };
    auto declVar = [&](const std::string &ty, const std::string &name,
                       Role2D r) {
      int64_t cnt = roleCount(r);
      if (cnt > 1)
        b_.line(ty + " " + name + "[" + std::to_string(cnt) + "];");
      else
        b_.line(ty + " " + name + " = " + ty + "(0);");
    };
    auto forEachRole =
        [&](Role2D r, bool boundsGuard,
            const std::function<bool(const std::string &, const std::string &,
                                     const std::string &, const std::string &)>
                &fn) -> bool {
      bool useR = (r == Role2D::Row || r == Role2D::Tile2D);
      bool useC = (r == Role2D::Col || r == Role2D::Tile2D);
      std::string irVar = "0", icVar = "0";
      std::string rIdx = L.baseR, vecIdx = L.baseC;
      bool openedR = false, openedC = false, openedGuard = false;
      if (useR && L.ER > 1) {
        irVar = freshVar("ir");
        if (L.ER <= 8)
          b_.line("#pragma unroll");
        b_.line("for (int " + irVar + " = 0; " + irVar + " < " +
                std::to_string(L.ER) + "; ++" + irVar + ") {");
        b_.indent();
        openedR = true;
        rIdx = "(" + L.baseR + " + " + irVar + " * " +
               std::to_string(L.numRowGroups) + ")";
      }
      if (useC && L.EC > 1) {
        icVar = freshVar("ic");
        if (L.EC <= 8)
          b_.line("#pragma unroll");
        b_.line("for (int " + icVar + " = 0; " + icVar + " < " +
                std::to_string(L.EC) + "; ++" + icVar + ") {");
        b_.indent();
        openedC = true;
        vecIdx = "(" + L.baseC + " + " + icVar + " * " +
                 std::to_string(L.colThreads) + ")";
      }
      std::string cIdx = (L.vecW > 1)
                             ? ("(" + vecIdx + " * " + std::to_string(L.vecW) +
                                ")")
                             : vecIdx;
      if (boundsGuard) {
        std::string cond;
        if (useR && L.needRBounds)
          cond = "(" + rIdx + " < " + std::to_string(L.R) + ")";
        if (useC && L.needCBounds) {
          std::string cc = "(" + vecIdx + " < " + std::to_string(L.C_vec) + ")";
          cond = cond.empty() ? cc : (cond + " && " + cc);
        }
        if (!cond.empty()) {
          b_.line("if (" + cond + ") {");
          b_.indent();
          openedGuard = true;
        }
      }
      bool ok = fn(irVar, icVar, rIdx, cIdx);
      if (openedGuard) {
        b_.dedent();
        b_.line("}");
      }
      if (openedC) {
        b_.dedent();
        b_.line("}");
      }
      if (openedR) {
        b_.dedent();
        b_.line("}");
      }
      return ok;
    };

    auto emitPureValOp = [&](Operation &pOp) -> bool {
      if (auto cst = mlir::dyn_cast<arith::ConstantOp>(&pOp)) {
        env[cst.getResult()] = inlineConstantLiteral(cst);
        storageRoles[cst.getResult()] = Role2D::Scalar;
        return true;
      }
      if (auto ar = mlir::dyn_cast<ArangeOp>(&pOp)) {
        Role2D r = declaredRoles.lookup(ar.getResult());
        inlineVals.insert(ar.getResult());
        storageRoles[ar.getResult()] = r;
        return true;
      }
      if (mlir::isa<SplatOp, ExpandDimsOp, BroadcastOp>(&pOp)) {
        Value inV = pOp.getOperand(0), resV = pOp.getResult(0);
        if (inlineVals.contains(inV))
          inlineVals.insert(resV);
        else
          env[resV] = env.lookup(inV);
        storageRoles[resV] = storageRoles.lookup(inV);
        return true;
      }
      if (auto sel = mlir::dyn_cast<arith::SelectOp>(&pOp)) {
        if (provenTrueMasks && provenTrueMasks->contains(sel.getCondition())) {
          Value tv = sel.getTrueValue();
          Value resV = sel.getResult();
          if (inlineVals.contains(tv)) {
            inlineVals.insert(resV);
            storageRoles[resV] = storageRoles.lookup(tv);
            return true;
          }
          if (!computeInline.contains(tv) && env.count(tv)) {
            env[resV] = env.lookup(tv);
            storageRoles[resV] = storageRoles.lookup(tv);
            return true;
          }
        }
      }
      Role2D r = declaredRoles.lookup(pOp.getResult(0));
      if (r != Role2D::Scalar && isInlineIndexOp(&pOp)) {
        bool allInlinable = true;
        for (Value opnd : pOp.getOperands()) {
          Role2D sr = storageRoles.lookup(opnd);
          if (computeInline.contains(opnd) ||
              (sr != Role2D::Scalar && sr != Role2D::Row &&
               !inlineVals.contains(opnd))) {
            allInlinable = false;
            break;
          }
        }
        if (allInlinable) {
          inlineVals.insert(pOp.getResult(0));
          storageRoles[pOp.getResult(0)] = r;
          return true;
        }
      }
      if (r != Role2D::Scalar && roleCount(r) > 1 &&
          pOp.getResult(0).hasOneUse()) {
        Operation *user = *pOp.getResult(0).getUsers().begin();
        if (user->getBlock() == pOp.getBlock() && !isInlineIndexOp(user) &&
            !mlir::isa<scf::ForOp, scf::IfOp, scf::YieldOp, LoadOp, AtomicAddOp,
                       SplatOp, ExpandDimsOp, BroadcastOp>(user)) {
          bool roleMatch = false;
          if (auto st = mlir::dyn_cast<StoreOp>(user))
            roleMatch = (declaredRoles.lookup(st.getOffset()) == r);
          else if (mlir::isa<ReduceOp>(user))
            roleMatch = true;
          else if (user->getNumResults() == 1)
            roleMatch = (declaredRoles.lookup(user->getResult(0)) == r);
          if (roleMatch) {
            computeInline.insert(pOp.getResult(0));
            storageRoles[pOp.getResult(0)] = r;
            return true;
          }
        }
      }
      int64_t opW = roleVecW(r);
      std::string ty = mlirVecTypeToMsl(pOp.getResult(0).getType(), opW);
      std::string v = freshVar();
      if (roleCount(r) == 1) {
        auto getter = [&](Value x) {
          return getAt(x, "0", "0", L.baseR,
                       (L.vecW > 1) ? ("(" + L.baseC + " * " +
                                       std::to_string(L.vecW) + ")")
                                    : L.baseC,
                       opW);
        };
        auto exprOpt =
            emitArithOrMathExpr(&pOp, getter, opW, b_, error_, fastMath_);
        if (!exprOpt)
          return false;
        b_.line(ty + " " + v + " = " + *exprOpt + ";");
      } else {
        declVar(ty, v, r);
        bool ok =
            forEachRole(r, false,
                        [&](const std::string &ir, const std::string &ic,
                            const std::string &rIdx, const std::string &cIdx) {
                          auto getter = [&](Value x) {
                            return getAt(x, ir, ic, rIdx, cIdx, opW);
                          };
                          auto exprOpt = emitArithOrMathExpr(
                              &pOp, getter, opW, b_, error_, fastMath_);
                          if (!exprOpt)
                            return false;
                          b_.line(elemRef(v, r, ir, ic) + " = " + *exprOpt +
                                  ";");
                          return true;
                        });
        if (!ok)
          return false;
      }
      env[pOp.getResult(0)] = v;
      storageRoles[pOp.getResult(0)] = r;
      return true;
    };

    DenseSet<Operation *> emittedSkip;
    for (auto opIt = block.begin(), opEnd = block.end(); opIt != opEnd;
         ++opIt) {
      Operation &op = *opIt;
      if (emittedSkip.contains(&op))
        continue;
      if (mlir::isa<func::ReturnOp>(&op))
        continue;
      if (auto yieldOp = mlir::dyn_cast<scf::YieldOp>(&op)) {
        if (yieldTargets) {
          for (size_t i = 0; i < yieldOp.getNumOperands(); ++i) {
            const auto &[dst, dstR] = (*yieldTargets)[i];
            Value src = yieldOp.getOperand(i);
            int64_t tw = roleVecW(dstR);
            forEachRole(dstR, false,
                        [&](const std::string &ir, const std::string &ic,
                            const std::string &rIdx, const std::string &cIdx) {
                          b_.line(elemRef(dst, dstR, ir, ic) + " = " +
                                  getAt(src, ir, ic, rIdx, cIdx, tw) + ";");
                          return true;
                        });
          }
        }
        continue;
      }
      if (auto pid = mlir::dyn_cast<ProgramIdOp>(&op)) {
        std::string v = freshVar();
        b_.line("int " + v + " = int(tenon_gid." + axisMember(pid.getAxis()) +
                ");");
        env[pid.getResult()] = v;
        storageRoles[pid.getResult()] = Role2D::Scalar;
        continue;
      }
      if (auto np = mlir::dyn_cast<NumProgramsOp>(&op)) {
        std::string v = freshVar();
        b_.line("int " + v + " = int(tenon_npg." + axisMember(np.getAxis()) +
                ");");
        env[np.getResult()] = v;
        storageRoles[np.getResult()] = Role2D::Scalar;
        continue;
      }
      if (mlir::isa<arith::ConstantOp, ArangeOp, SplatOp, ExpandDimsOp,
                    BroadcastOp>(&op)) {
        if (!emitPureValOp(op))
          return false;
        continue;
      }
      if (auto castOp = mlir::dyn_cast<memref::CastOp>(&op)) {
        env[castOp.getResult()] = env.lookup(castOp.getSource());
        storageRoles[castOp.getResult()] = Role2D::Scalar;
        continue;
      }
      if (auto loadOp = mlir::dyn_cast<LoadOp>(&op)) {
        Role2D r = declaredRoles.lookup(loadOp.getResult());
        int64_t lw = roleVecW(r);
        std::string ty = mlirVecTypeToMsl(loadOp.getType(), lw);
        std::string v = freshVar();
        std::string base = env.lookup(loadOp.getBase());
        declVar(ty, v, r);
        if (lw > 1) {
          std::string pty = "packed_" + ty;
          bool useIdx32 = false;
          if (auto pArg = resolvePtrArg(loadOp.getBase())) {
            useIdx32 = isArgIdx32Safe(funcOp_, *pArg) &&
                       getElementTypeOrSelf(loadOp.getOffset().getType())
                           .isInteger(32);
          }
          std::string offTy = useIdx32 ? "int" : "long";
          std::string alignMask =
              std::to_string(lw - 1) + (useIdx32 ? "" : "L");
          std::string zeroLit = useIdx32 ? "0" : "0L";
          std::string oneLit = useIdx32 ? "1" : "1L";
          bool baseAligned = isBaseMemRefAligned16(funcOp_, loadOp.getBase());
          bool staticAligned =
              baseAligned &&
              isColOffsetStaticallyAligned(loadOp.getOffset(), declaredRoles,
                                           lw);
          bool useAlignBranch = !staticAligned && (lw == 4) && baseAligned;
          auto ldVecExpr = [&](const std::string &ov) -> std::string {
            std::string addr = base + " + " + ov;
            if (staticAligned)
              return deviceVec4LoadExpr(ty, pty, addr, true, false);
            if (useAlignBranch)
              return "(((" + ov + ") & " + alignMask + ") == " + zeroLit +
                     " ? " + deviceVec4LoadExpr(ty, pty, addr, true, false) +
                     " : " + deviceVec4LoadExpr(ty, pty, addr, false, false) +
                     ")";
            return deviceVec4LoadExpr(ty, pty, addr, false, false);
          };
          forEachRole(
              r, true,
              [&](const std::string &ir, const std::string &ic,
                  const std::string &rIdx, const std::string &cIdx) {
                std::string offVar = freshVar("off");
                std::string rawOff =
                    getAt(loadOp.getOffset(), ir, ic, rIdx, cIdx);
                b_.line(offTy + " " + offVar + " = " +
                        (useIdx32 ? rawOff : ("long(" + rawOff + ")")) + ";");
                std::string dst = elemRef(v, r, ir, ic);
                bool maskProvenTrue =
                    fastUnmaskedAligned ||
                    (provenTrueMasks && loadOp.getMask() &&
                     provenTrueMasks->contains(loadOp.getMask()));
                if (maskProvenTrue && (fastUnmaskedAligned || staticAligned)) {
                  b_.line(dst + " = " +
                          deviceVec4LoadExpr(ty, pty, base + " + " + offVar,
                                             true, false) +
                          ";");
                } else if (!loadOp.getMask() || maskProvenTrue) {
                  b_.line(dst + " = " + ldVecExpr(offVar) + ";");
                } else {
                  std::string oth =
                      loadOp.getOther()
                          ? getAt(loadOp.getOther(), ir, ic, rIdx, cIdx, lw)
                          : (ty + "(0)");
                  std::string m0 =
                      evalInline(loadOp.getMask(), ir, ic, rIdx, cIdx);
                  std::string mLast = evalInline(
                      loadOp.getMask(), ir, ic, rIdx,
                      "(" + cIdx + " + " + std::to_string(lw - 1) + ")");
                  if (lw == 2) {
                    std::string othS =
                        loadOp.getOther()
                            ? getAt(loadOp.getOther(), ir, ic, rIdx, cIdx, 1)
                            : (mlirElemTypeToMsl(loadOp.getType()) + "(0)");
                    b_.line(dst + " = ((" + m0 + ") && (" + mLast + ")) ? " +
                            ldVecExpr(offVar) + " : " + ty + "((" + m0 +
                            ") ? " + base + "[" + offVar + "] : " + othS +
                            ", (" + mLast + ") ? " + base + "[" + offVar +
                            " + " + oneLit + "] : " + othS + ");");
                  } else {
                    b_.line("if ((" + m0 + ") && (" + mLast + ")) {");
                    b_.indent();
                    b_.line(dst + " = " + ldVecExpr(offVar) + ";");
                    b_.dedent();
                    b_.line("} else if ((" + m0 + ") || (" + mLast + ")) {");
                    b_.indent();
                    b_.line(dst + " = " + oth + ";");
                    std::string eVar = freshVar("e");
                    b_.line("#pragma unroll");
                    b_.line("for (int " + eVar + " = 0; " + eVar + " < " +
                            std::to_string(lw) + "; ++" + eVar + ") {");
                    b_.indent();
                    std::string me = evalInline(loadOp.getMask(), ir, ic, rIdx,
                                                "(" + cIdx + " + " + eVar + ")");
                    std::string stepE =
                        useIdx32 ? eVar : ("long(" + eVar + ")");
                    b_.line("if (" + me + ") " + dst + "[" + eVar + "] = " +
                            base + "[" + offVar + " + " + stepE + "];");
                    b_.dedent();
                    b_.line("}");
                    b_.dedent();
                    b_.line("} else { " + dst + " = " + oth + "; }");
                  }
                }
                return true;
              });
        } else {
          forEachRole(r, true,
                      [&](const std::string &ir, const std::string &ic,
                          const std::string &rIdx, const std::string &cIdx) {
                        std::string off =
                            getAt(loadOp.getOffset(), ir, ic, rIdx, cIdx);
                        std::string dst = elemRef(v, r, ir, ic);
                        if (loadOp.getMask()) {
                          std::string other =
                              loadOp.getOther()
                                  ? getAt(loadOp.getOther(), ir, ic, rIdx, cIdx)
                                  : (ty + "(0)");
                          b_.line(dst + " = " +
                                  getAt(loadOp.getMask(), ir, ic, rIdx, cIdx) +
                                  " ? " + base + "[" + off + "] : " + other +
                                  ";");
                        } else {
                          b_.line(dst + " = " + base + "[" + off + "];");
                        }
                        return true;
                      });
        }
        env[loadOp.getResult()] = v;
        storageRoles[loadOp.getResult()] = r;
        continue;
      }
      if (auto storeOp = mlir::dyn_cast<StoreOp>(&op)) {
        Role2D r = declaredRoles.lookup(storeOp.getOffset());
        int64_t sw = roleVecW(r);
        std::string base = env.lookup(storeOp.getBase());
        std::string guard = roleWriteGuard(r);
        if (!guard.empty()) {
          b_.line("if (" + guard + ") {");
          b_.indent();
        }
        if (sw > 1) {
          Type valElem = getElementTypeOrSelf(storeOp.getValue().getType());
          std::string ty = mlirVecTypeToMsl(valElem, sw);
          std::string pty = "packed_" + ty;
          bool useIdx32 = false;
          if (auto pArg = resolvePtrArg(storeOp.getBase())) {
            useIdx32 = isArgIdx32Safe(funcOp_, *pArg) &&
                       getElementTypeOrSelf(storeOp.getOffset().getType())
                           .isInteger(32);
          }
          std::string offTy = useIdx32 ? "int" : "long";
          std::string alignMask =
              std::to_string(sw - 1) + (useIdx32 ? "" : "L");
          std::string zeroLit = useIdx32 ? "0" : "0L";
          std::string oneLit = useIdx32 ? "1" : "1L";
          bool baseAligned = isBaseMemRefAligned16(funcOp_, storeOp.getBase());
          bool staticAligned =
              baseAligned &&
              isColOffsetStaticallyAligned(storeOp.getOffset(), declaredRoles,
                                           sw);
          bool useAlignBranch = !staticAligned && (sw == 4) && baseAligned;
          auto emitStVec = [&](const std::string &ov, const std::string &sv) {
            if (staticAligned) {
              b_.line("*(device " + ty + "*)(" + base + " + " + ov + ") = " +
                      sv + ";");
            } else if (useAlignBranch) {
              b_.line("if ((" + ov + " & " + alignMask + ") == " + zeroLit +
                      ") " + deviceVec4StoreExpr(valElem, base, ov, sv, true) +
                      ";");
              b_.line("else " +
                      deviceVec4StoreExpr(valElem, base, ov, sv, false) + ";");
            } else {
              b_.line("*(device " + pty + "*)(" + base + " + " + ov + ") = " +
                      pty + "(" + sv + ");");
            }
          };
          forEachRole(
              r, true,
              [&](const std::string &ir, const std::string &ic,
                  const std::string &rIdx, const std::string &cIdx) {
                std::string offVar = freshVar("off");
                std::string rawOff =
                    getAt(storeOp.getOffset(), ir, ic, rIdx, cIdx);
                b_.line(offTy + " " + offVar + " = " +
                        (useIdx32 ? rawOff : ("long(" + rawOff + ")")) + ";");
                std::string sv = freshVar("sv");
                b_.line(ty + " " + sv + " = " +
                        getAt(storeOp.getValue(), ir, ic, rIdx, cIdx, sw) +
                        ";");
                if (!storeOp.getMask()) {
                  emitStVec(offVar, sv);
                } else {
                  std::string m0 =
                      evalInline(storeOp.getMask(), ir, ic, rIdx, cIdx);
                  std::string mLast = evalInline(
                      storeOp.getMask(), ir, ic, rIdx,
                      "(" + cIdx + " + " + std::to_string(sw - 1) + ")");
                  b_.line("if ((" + m0 + ") && (" + mLast + ")) {");
                  b_.indent();
                  emitStVec(offVar, sv);
                  b_.dedent();
                  if (sw == 2) {
                    b_.line("} else { if (" + m0 + ") " + base + "[" + offVar +
                            "] = " + sv + ".x; if (" + mLast + ") " + base +
                            "[" + offVar + " + " + oneLit + "] = " + sv +
                            ".y; }");
                  } else {
                    b_.line("} else if ((" + m0 + ") || (" + mLast + ")) {");
                    b_.indent();
                    std::string eVar = freshVar("e");
                    b_.line("#pragma unroll");
                    b_.line("for (int " + eVar + " = 0; " + eVar + " < " +
                            std::to_string(sw) + "; ++" + eVar + ") {");
                    b_.indent();
                    std::string me = evalInline(storeOp.getMask(), ir, ic, rIdx,
                                                "(" + cIdx + " + " + eVar + ")");
                    std::string stepE =
                        useIdx32 ? eVar : ("long(" + eVar + ")");
                    b_.line("if (" + me + ") " + base + "[" + offVar + " + " +
                            stepE + "] = " + sv + "[" + eVar + "];");
                    b_.dedent();
                    b_.line("}");
                    b_.dedent();
                    b_.line("}");
                  }
                }
                return true;
              });
        } else {
          forEachRole(r, true,
                      [&](const std::string &ir, const std::string &ic,
                          const std::string &rIdx, const std::string &cIdx) {
                        std::string off =
                            getAt(storeOp.getOffset(), ir, ic, rIdx, cIdx);
                        std::string val =
                            getAt(storeOp.getValue(), ir, ic, rIdx, cIdx);
                        if (storeOp.getMask())
                          b_.line("if (" +
                                  getAt(storeOp.getMask(), ir, ic, rIdx, cIdx) +
                                  ") " + base + "[" + off + "] = " + val + ";");
                        else
                          b_.line(base + "[" + off + "] = " + val + ";");
                        return true;
                      });
        }
        if (!guard.empty()) {
          b_.dedent();
          b_.line("}");
        }
        continue;
      }
      if (auto atomOp = mlir::dyn_cast<AtomicAddOp>(&op)) {
        Role2D r = declaredRoles.lookup(atomOp.getOffset());
        std::string ty = mlirElemTypeToMsl(atomOp.getType());
        std::string v = freshVar();
        std::string base = env.lookup(atomOp.getBase());
        declVar(ty, v, r);
        std::string guard = roleWriteGuard(r);
        if (!guard.empty()) {
          b_.line("if (" + guard + ") {");
          b_.indent();
        }
        forEachRole(r, true,
                    [&](const std::string &ir, const std::string &ic,
                        const std::string &rIdx, const std::string &cIdx) {
                      std::string call = emitAtomicAddCall(
                          atomOp, b_, base,
                          getAt(atomOp.getOffset(), ir, ic, rIdx, cIdx),
                          getAt(atomOp.getValue(), ir, ic, rIdx, cIdx));
                      std::string dst = elemRef(v, r, ir, ic);
                      if (atomOp.getMask()) {
                        b_.line(dst + " = " + ty + "(0);");
                        b_.line("if (" +
                                getAt(atomOp.getMask(), ir, ic, rIdx, cIdx) +
                                ") " + dst + " = " + call + ";");
                      } else {
                        b_.line(dst + " = " + call + ";");
                      }
                      return true;
                    });
        if (!guard.empty()) {
          b_.dedent();
          b_.line("}");
        }
        env[atomOp.getResult()] = v;
        storageRoles[atomOp.getResult()] = r;
        continue;
      }
      if (auto scOp = mlir::dyn_cast<ScanOp>(&op)) {
        StringRef k = scOp.getKind();
        bool isProd = (k == "cumprod" || k == "prod" || k == "mul");
        bool exclusive = scOp.getExclusive();
        Type et = getElementTypeOrSelf(scOp.getType());
        Role2D outR = declaredRoles.lookup(scOp.getResult());
        int64_t W = roleVecW(outR);
        std::string accTy = (et.isF32() || et.isF16()) ? "float" : "int";
        std::string accVecTy = (W > 1) ? (accTy + std::to_string(W)) : accTy;
        std::string outVecTy = mlirVecTypeToMsl(et, W);
        std::string idLit =
            isProd ? (accTy == "float" ? "1.0f" : "1")
                   : (accTy == "float" ? "0.0f" : "0");
        std::string opSym = isProd ? " * " : " + ";
        std::string prefFn = isProd ? "simd_prefix_exclusive_product"
                                    : "simd_prefix_exclusive_sum";
        std::string redFn = isProd ? "simd_product" : "simd_sum";

        std::string outVar = freshVar("scan");
        declVar(outVecTy, outVar, outR);

        auto emitRowScan = [&](const std::string &ir,
                               const std::string &rIdx) -> bool {
          std::string carry = freshVar("sc_carry");
          b_.line(accTy + " " + carry + " = " + idLit + ";");
          return forEachRole(
              Role2D::Col, false,
              [&](const std::string &, const std::string &ic,
                  const std::string &, const std::string &cIdx) {
                std::string cur = getAt(scOp.getInput(), ir, ic, rIdx, cIdx, W);
                if (accVecTy != outVecTy)
                  cur = accVecTy + "(" + cur + ")";
                if (L.needCBounds)
                  cur = "((" + cIdx + " < " + std::to_string(L.C) + ") ? " +
                        cur + " : " + accVecTy + "(" + idLit + "))";
                std::string sv = freshVar("scv");
                b_.line(accVecTy + " " + sv + " = " + cur + ";");
                std::string tTot, vLoc;
                if (W == 1) {
                  tTot = sv;
                  vLoc = exclusive ? idLit : sv;
                } else if (W == 2) {
                  std::string p0 = sv + ".x";
                  std::string p1 = freshVar("sp");
                  b_.line(accTy + " " + p1 + " = (" + p0 + opSym + sv + ".y);");
                  tTot = p1;
                  vLoc = freshVar("sloc");
                  b_.line(accVecTy + " " + vLoc + " = " + accVecTy + "(" +
                          (exclusive ? (idLit + ", " + p0)
                                     : (p0 + ", " + p1)) +
                          ");");
                } else {
                  std::string p0 = sv + ".x";
                  std::string p1 = freshVar("sp");
                  std::string p2 = freshVar("sp");
                  std::string p3 = freshVar("sp");
                  b_.line(accTy + " " + p1 + " = (" + p0 + opSym + sv + ".y);");
                  b_.line(accTy + " " + p2 + " = (" + p1 + opSym + sv + ".z);");
                  b_.line(accTy + " " + p3 + " = (" + p2 + opSym + sv + ".w);");
                  tTot = p3;
                  vLoc = freshVar("sloc");
                  b_.line(accVecTy + " " + vLoc + " = " + accVecTy + "(" +
                          (exclusive ? (idLit + ", " + p0 + ", " + p1 + ", " + p2)
                                     : (p0 + ", " + p1 + ", " + p2 + ", " + p3)) +
                          ");");
                }
                std::string sgExc = freshVar("sg_exc");
                std::string sgTot = freshVar("sg_tot");
                if (L.subSgRows > 1) {
                  std::string sgInc = freshVar("sg_inc");
                  std::string subL = freshVar("subl");
                  b_.line("uint " + subL + " = tenon_lane & 15u;");
                  b_.line(accTy + " " + sgInc + " = " + tTot + ";");
                  for (uint32_t d : {1u, 2u, 4u, 8u}) {
                    std::string sh = freshVar("sh");
                    b_.line(accTy + " " + sh + " = simd_shuffle_up(" + sgInc +
                            ", " + std::to_string(d) + "u);");
                    b_.line("if (" + subL + " >= " + std::to_string(d) + "u) " +
                            sgInc + " = (" + sgInc + opSym + sh + ");");
                  }
                  std::string prev = freshVar("sprev");
                  b_.line(accTy + " " + prev + " = simd_shuffle_up(" + sgInc +
                          ", 1u);");
                  b_.line(accTy + " " + sgExc + " = (" + subL + " == 0u) ? " +
                          idLit + " : " + prev + ";");
                  b_.line(accTy + " " + sgTot + " = simd_shuffle(" + sgInc +
                          ", ushort((tenon_lane & 16u) | 15u));");
                } else {
                  b_.line(accTy + " " + sgExc + " = " + prefFn + "(" + tTot +
                          ");");
                  b_.line(accTy + " " + sgTot + " = " + redFn + "(" + tTot +
                          ");");
                }
                std::string totPre = freshVar("sc_pre");
                if (L.colReduceCrossSg) {
                  uint32_t numSg = L.colThreads / 32u;
                  std::string buf =
                      (accTy == "float") ? "tenon_red_f32" : "tenon_red_i32";
                  std::string bankIdx = L.useRedBank ? "tenon_rbank + " : "";
                  b_.line("if (tenon_lane == 0u) " + buf + "[" + bankIdx +
                          "tenon_sgid] = " + sgTot + ";");
                  b_.line("threadgroup_barrier(mem_flags::mem_threadgroup);");
                  std::string sgV = freshVar("sgv");
                  b_.line(accTy + " " + sgV + " = (tenon_lane < " +
                          std::to_string(numSg) + "u) ? " + buf + "[" +
                          bankIdx + "tenon_lane] : " + idLit + ";");
                  std::string sgPre = freshVar("sgp");
                  b_.line(accTy + " " + sgPre + " = simd_shuffle(" + prefFn +
                          "(" + sgV + "), ushort(tenon_sgid));");
                  std::string cTot = freshVar("ctot");
                  b_.line(accTy + " " + cTot + " = " + redFn + "(" + sgV +
                          ");");
                  b_.line(accTy + " " + totPre + " = ((" + carry + opSym +
                          sgPre + ")" + opSym + sgExc + ");");
                  b_.line(carry + " = (" + carry + opSym + cTot + ");");
                  if (L.useRedBank)
                    b_.line("tenon_rbank ^= " +
                            std::to_string(L.redBankStride) + "u;");
                } else {
                  b_.line(accTy + " " + totPre + " = (" + carry + opSym +
                          sgExc + ");");
                  b_.line(carry + " = (" + carry + opSym + sgTot + ");");
                }
                std::string outExpr =
                    (W > 1) ? ("(" + accVecTy + "(" + totPre + ")" + opSym +
                               vLoc + ")")
                            : ("(" + totPre + opSym + vLoc + ")");
                if (outVecTy != accVecTy)
                  outExpr = outVecTy + "(" + outExpr + ")";
                b_.line(elemRef(outVar, outR, ir, ic) + " = " + outExpr + ";");
                return true;
              });
        };

        if (outR == Role2D::Tile2D) {
          forEachRole(Role2D::Row, false,
                      [&](const std::string &ir, const std::string &,
                          const std::string &rIdx, const std::string &) {
                        return emitRowScan(ir, rIdx);
                      });
        } else {
          emitRowScan("0", "0");
        }
        env[scOp.getResult()] = outVar;
        storageRoles[scOp.getResult()] = outR;
        continue;
      }
      if (auto redOp = mlir::dyn_cast<ReduceOp>(&op)) {
        StringRef kind = redOp.getKind();
        auto inTy = mlir::cast<RankedTensorType>(redOp.getInput().getType());
        Type inElemTy = inTy.getElementType();
        Type redElemTy = inElemTy.isF16()
                             ? Float32Type::get(funcOp_.getContext())
                             : inElemTy;
        std::string redTy = mlirElemTypeToMsl(redElemTy);
        std::string resTy = mlirElemTypeToMsl(redOp.getResult().getType());
        Role2D outR = declaredRoles.lookup(redOp.getResult());
        bool isArg = (kind == "argmax" || kind == "argmin");
        StringRef valKind =
            (kind == "argmax") ? "max" : ((kind == "argmin") ? "min" : kind);

        int64_t redAxis = redOp.getAxis();
        if (redAxis >= 0 && redAxis < inTy.getRank() &&
            inTy.getDimSize(redAxis) == 1) {
          std::string outVar = freshVar("red");
          declVar(resTy, outVar, outR);
          std::string inMslTy = mlirElemTypeToMsl(inElemTy);
          forEachRole(outR, false,
                      [&](const std::string &ir, const std::string &ic,
                          const std::string &rIdx, const std::string &cIdx) {
                        std::string valExpr;
                        if (isArg) {
                          valExpr =
                              formatIntLiteral(0, redOp.getResult().getType());
                        } else {
                          std::string cur =
                              getAt(redOp.getInput(), ir, ic, rIdx, cIdx);
                          valExpr = (resTy != inMslTy) ? (resTy + "(" + cur + ")")
                                                       : cur;
                        }
                        b_.line(elemRef(outVar, outR, ir, ic) + " = " +
                                valExpr + ";");
                        return true;
                      });
          env[redOp.getResult()] = outVar;
          storageRoles[redOp.getResult()] = outR;
          continue;
        }

        bool reduceCols = isReduceCols(redOp, declaredRoles, L.is2D);
        bool isFloat = redElemTy.isF32() || redElemTy.isF16();

        // Fuse up to 4 independent same-buffer cross-SG column reductions in
        // the current basic block into a single threadgroup_barrier.
        if (reduceCols && !isArg && L.colReduceCrossSg &&
            outR == Role2D::Scalar) {
          std::string buf0 = redBufName(redElemTy);
          SmallVector<ReduceOp, 4> batch{redOp};
          SmallVector<Operation *, 16> preOps;
          SmallVector<Operation *, 16> pendingPre;
          DenseSet<Value> blocked;
          blocked.insert(redOp.getResult());
          int scanLimit = 32;
          for (auto jt = std::next(opIt);
               jt != opEnd && batch.size() < 4 && scanLimit > 0;
               ++jt, --scanLimit) {
            Operation *cand = &*jt;
            if (emittedSkip.contains(cand))
              continue;
            bool usesBlocked = false;
            for (Value opnd : cand->getOperands())
              if (blocked.contains(opnd)) {
                usesBlocked = true;
                break;
              }
            if (mlir::isa<StoreOp, AtomicAddOp, LoadOp, ScanOp, scf::ForOp,
                          scf::IfOp, scf::YieldOp, func::ReturnOp, ProgramIdOp,
                          NumProgramsOp, memref::CastOp>(cand) ||
                cand->getNumRegions() > 0)
              break;
            if (usesBlocked) {
              for (Value rv : cand->getResults())
                blocked.insert(rv);
              continue;
            }
            if (auto rk = mlir::dyn_cast<ReduceOp>(cand)) {
              auto rInTy =
                  mlir::dyn_cast<RankedTensorType>(rk.getInput().getType());
              int64_t rAx = rk.getAxis();
              StringRef rKind = rk.getKind();
              bool rArg = (rKind == "argmax" || rKind == "argmin");
              if (!rInTy || rAx < 0 || rAx >= rInTy.getRank() ||
                  rInTy.getDimSize(rAx) <= 1 || rArg ||
                  !isReduceCols(rk, declaredRoles, L.is2D) ||
                  declaredRoles.lookup(rk.getResult()) != Role2D::Scalar)
                break;
              Type rInEt = rInTy.getElementType();
              Type rRedEt = rInEt.isF16()
                                ? Float32Type::get(funcOp_.getContext())
                                : rInEt;
              if (redBufName(rRedEt) != buf0)
                break;
              preOps.append(pendingPre.begin(), pendingPre.end());
              pendingPre.clear();
              batch.push_back(rk);
              blocked.insert(rk.getResult());
              continue;
            }
            if (cand->getNumResults() == 1 && mlir::isMemoryEffectFree(cand)) {
              pendingPre.push_back(cand);
              continue;
            }
            break;
          }
          if (batch.size() >= 2) {
            for (Operation *po : preOps) {
              if (!emitPureValOp(*po))
                return false;
              emittedSkip.insert(po);
            }
            uint32_t numSg = L.tgX / 32u;
            std::string bankIdx = L.useRedBank ? "tenon_rbank + " : "";
            struct BatchMeta {
              ReduceOp op;
              StringRef kind;
              Type redElemTy;
              bool isBool;
              std::string declTy;
              std::string resTy;
              std::string idExpr;
              uint32_t slotOff;
            };
            SmallVector<BatchMeta, 4> metas;
            metas.reserve(batch.size());
            for (size_t bi = 0; bi < batch.size(); ++bi) {
              ReduceOp rk = batch[bi];
              if (bi > 0)
                emittedSkip.insert(rk.getOperation());
              StringRef rkKind = rk.getKind();
              auto rInTy =
                  mlir::cast<RankedTensorType>(rk.getInput().getType());
              Type rInEt = rInTy.getElementType();
              Type rRedEt = rInEt.isF16()
                                ? Float32Type::get(funcOp_.getContext())
                                : rInEt;
              bool rBool = rRedEt.isInteger(1);
              std::string rRedTy = mlirElemTypeToMsl(rRedEt);
              std::string rDeclTy = rBool ? "bool" : rRedTy;
              std::string rResTy = mlirElemTypeToMsl(rk.getResult().getType());
              std::string rId = reduceIdentityExpr(rkKind, rRedEt);
              std::string acc = freshVar("racc");
              b_.line(rRedTy + " " + acc + " = " + rId + ";");
              forEachRole(
                  Role2D::Col, true,
                  [&](const std::string &, const std::string &ic,
                      const std::string &, const std::string &cIdx) {
                    if (L.vecW > 1) {
                      std::string cur =
                          getAt(rk.getInput(), "0", ic, "0", cIdx, L.vecW);
                      std::string rvt =
                          rInEt.isF16()
                              ? ("float" + std::to_string(L.vecW))
                              : mlirVecTypeToMsl(rk.getInput().getType(),
                                                 L.vecW);
                      if (rInEt.isF16())
                        cur = rvt + "(" + cur + ")";
                      std::string rv = freshVar("rv");
                      b_.line(rvt + " " + rv + " = " + cur + ";");
                      b_.line(acc + " = " +
                              reduceCombineExpr(
                                  rkKind, acc,
                                  vecHorizontalReduce(rkKind, rv, L.vecW)) +
                              ";");
                    } else {
                      std::string cur = getAt(rk.getInput(), "0", ic, "0", cIdx);
                      if (rInEt.isF16())
                        cur = "float(" + cur + ")";
                      b_.line(acc + " = " +
                              reduceCombineExpr(rkKind, acc, cur) + ";");
                    }
                    return true;
                  });
              std::string sred = freshVar("sred");
              b_.line(rDeclTy + " " + sred + " = " +
                      simdReduceCall(rkKind, acc) + ";");
              uint32_t slotOff = static_cast<uint32_t>(bi) * numSg;
              std::string slotIdx = bankIdx +
                                    (slotOff > 0u
                                         ? (std::to_string(slotOff) + "u + ")
                                         : "") +
                                    "tenon_sgid";
              b_.line("if (tenon_lane == 0u) " + buf0 + "[" + slotIdx + "] = " +
                      (rBool ? ("(" + sred + " ? 1 : 0)") : sred) + ";");
              metas.push_back(
                  BatchMeta{rk, rkKind, rRedEt, rBool, rDeclTy, rResTy, rId,
                            slotOff});
            }
            b_.line("threadgroup_barrier(mem_flags::mem_threadgroup);");
            for (BatchMeta &m : metas) {
              std::string slotIdx = bankIdx +
                                    (m.slotOff > 0u
                                         ? (std::to_string(m.slotOff) + "u + ")
                                         : "") +
                                    "tenon_lane";
              std::string laneLd = m.isBool
                                       ? ("(" + buf0 + "[" + slotIdx + "] != 0)")
                                       : (buf0 + "[" + slotIdx + "]");
              std::string sgV = freshVar("sg");
              b_.line(m.declTy + " " + sgV + " = (tenon_lane < " +
                      std::to_string(numSg) + "u) ? " + laneLd + " : " +
                      m.idExpr + ";");
              std::string rgV = freshVar("red");
              std::string rCall = simdReduceCall(m.kind, sgV);
              b_.line(m.resTy + " " + rgV + " = " +
                      (m.resTy != m.declTy ? (m.resTy + "(" + rCall + ")")
                                           : rCall) +
                      ";");
              env[m.op.getResult()] = rgV;
              storageRoles[m.op.getResult()] = Role2D::Scalar;
            }
            if (L.useRedBank)
              b_.line("tenon_rbank ^= " + std::to_string(L.redBankStride) +
                      "u;");
            continue;
          }
        }

        std::string outVar = freshVar("red");
        if (roleCount(outR) > 1)
          declVar(resTy, outVar, outR);
        auto emitArgUpdate = [&](const std::string &acc,
                                 const std::string &bidx,
                                 const std::string &cur,
                                 const std::string &idxExpr) {
          std::string cmp = (kind == "argmax") ? ">" : "<";
          std::string cond =
              bidx + " == 2147483647 || " +
              (isFloat ? ("(isnan(" + acc + ") && !isnan(" + cur + ")) || ")
                       : "") +
              cur + " " + cmp + " " + acc;
          b_.line("if (" + cond + ") { " + acc + " = " + cur + "; " + bidx +
                  " = " + idxExpr + "; }");
        };

        if (reduceCols) {
          Role2D outerR = (outR == Role2D::Row) ? Role2D::Row : Role2D::Scalar;
          bool singleOut = (roleCount(outR) == 1);
          forEachRole(
              outerR, false,
              [&](const std::string &ir, const std::string &,
                  const std::string &rIdx, const std::string &) {
                std::string acc = freshVar("racc");
                b_.line(redTy + " " + acc + " = " +
                        reduceIdentityExpr(valKind, redElemTy) + ";");
                std::string bidx = isArg ? freshVar("bidx") : "";
                if (isArg)
                  b_.line("int " + bidx + " = 2147483647;");
                forEachRole(
                    Role2D::Col, true,
                    [&](const std::string &, const std::string &ic,
                        const std::string &, const std::string &cIdx) {
                      if (L.vecW > 1) {
                        std::string cur = getAt(redOp.getInput(), ir, ic, rIdx,
                                                cIdx, L.vecW);
                        std::string rvt =
                            inElemTy.isF16()
                                ? ("float" + std::to_string(L.vecW))
                                : mlirVecTypeToMsl(redOp.getInput().getType(),
                                                   L.vecW);
                        if (inElemTy.isF16())
                          cur = rvt + "(" + cur + ")";
                        std::string rv = freshVar("rv");
                        b_.line(rvt + " " + rv + " = " + cur + ";");
                        b_.line(acc + " = " +
                                reduceCombineExpr(
                                    kind, acc,
                                    vecHorizontalReduce(kind, rv, L.vecW)) +
                                ";");
                      } else {
                        std::string cur =
                            getAt(redOp.getInput(), ir, ic, rIdx, cIdx);
                        if (inElemTy.isF16())
                          cur = "float(" + cur + ")";
                        if (isArg)
                          emitArgUpdate(acc, bidx, cur, cIdx);
                        else
                          b_.line(acc + " = " +
                                  reduceCombineExpr(kind, acc, cur) + ";");
                      }
                      return true;
                    });
                std::string reduced = freshVar("rg");
                if (L.colReduceCrossSg) {
                  emitThreadgroupReduce(acc, reduced, valKind, redElemTy, L);
                } else if (L.subSgRows > 1) {
                  emitSubSimdReduce(acc, reduced, valKind, redElemTy,
                                    L.colThreads);
                } else {
                  b_.line(redTy + " " + reduced + " = " +
                          simdReduceCall(valKind, acc) + ";");
                }
                if (isArg) {
                  std::string cand = freshVar("cidx");
                  b_.line("int " + cand + " = (" + bidx + " != 2147483647 && " +
                          acc + " == " + reduced + ") ? " + bidx +
                          " : 2147483647;");
                  std::string gidx = freshVar("gidx");
                  if (L.colReduceCrossSg) {
                    emitThreadgroupReduce(
                        cand, gidx, "min",
                        IntegerType::get(funcOp_.getContext(), 32), L);
                  } else {
                    b_.line("int " + gidx + " = simd_min(" + cand + ");");
                  }
                  std::string clamped =
                      "(" + gidx + " == 2147483647 ? 0 : " + gidx + ")";
                  std::string rhs = resTy + "(" + clamped + ")";
                  if (singleOut)
                    b_.line(resTy + " " + outVar + " = " + rhs + ";");
                  else
                    b_.line(elemRef(outVar, outR, ir, "0") + " = " + rhs + ";");
                } else {
                  std::string rhs =
                      resTy != redTy ? (resTy + "(" + reduced + ")") : reduced;
                  if (singleOut)
                    b_.line(resTy + " " + outVar + " = " + rhs + ";");
                  else
                    b_.line(elemRef(outVar, outR, ir, "0") + " = " + rhs + ";");
                }
                return true;
              });
        } else {
          if (roleCount(outR) == 1)
            declVar(resTy, outVar, outR);
          Role2D outerR = (outR == Role2D::Col) ? Role2D::Col : Role2D::Scalar;
          std::string shBuf = "tenon_col_f32";
          if (redElemTy.isInteger(64) || redElemTy.isIndex())
            shBuf = "tenon_col_i64";
          else if (!redElemTy.isF32() && !redElemTy.isF16())
            shBuf = "tenon_col_i32";
          forEachRole(
              outerR, false,
              [&](const std::string &, const std::string &ic,
                  const std::string &, const std::string &cIdx) {
                std::string acc = freshVar("racc");
                b_.line(redTy + " " + acc + " = " +
                        reduceIdentityExpr(valKind, redElemTy) + ";");
                std::string bidx = isArg ? freshVar("bidx") : "";
                if (isArg)
                  b_.line("int " + bidx + " = 2147483647;");
                forEachRole(Role2D::Row, true,
                            [&](const std::string &ir, const std::string &,
                                const std::string &rIdx, const std::string &) {
                              std::string cur =
                                  getAt(redOp.getInput(), ir, ic, rIdx, cIdx);
                              if (inElemTy.isF16())
                                cur = "float(" + cur + ")";
                              if (isArg)
                                emitArgUpdate(acc, bidx, cur, rIdx);
                              else
                                b_.line(acc + " = " +
                                        reduceCombineExpr(kind, acc, cur) +
                                        ";");
                              return true;
                            });
                std::string finalExpr =
                    isArg ? ("(" + bidx + " == 2147483647 ? 0 : " + bidx + ")")
                          : acc;
                if (L.rowReduceCrossSg) {
                  bool isBool = redElemTy.isInteger(1);
                  b_.line(shBuf + "[tenon_sgid * 32u + tenon_lane] = " +
                          (isBool ? ("(" + acc + " ? 1 : 0)") : acc) + ";");
                  b_.line("threadgroup_barrier(mem_flags::mem_threadgroup);");
                  std::string combV = freshVar("cg");
                  b_.line(redTy + " " + combV + " = " +
                          reduceIdentityExpr(valKind, redElemTy) + ";");
                  std::string gVar = freshVar("g");
                  b_.line("for (int " + gVar + " = 0; " + gVar + " < " +
                          std::to_string(L.numRowGroups) + "; ++" + gVar +
                          ") {");
                  b_.indent();
                  std::string elem =
                      shBuf + "[" + gVar + " * 32 + int(tenon_lane)]";
                  if (isBool)
                    elem = "(" + elem + " != 0)";
                  b_.line(combV + " = " +
                          reduceCombineExpr(valKind, combV, elem) + ";");
                  b_.dedent();
                  b_.line("}");
                  b_.line("threadgroup_barrier(mem_flags::mem_threadgroup);");
                  if (isArg) {
                    b_.line("tenon_col_i32[tenon_sgid * 32u + tenon_lane] = (" +
                            bidx + " != 2147483647 && " + acc + " == " + combV +
                            ") ? " + bidx + " : 2147483647;");
                    b_.line("threadgroup_barrier(mem_flags::mem_threadgroup);");
                    std::string gi = freshVar("gi");
                    b_.line("int " + gi + " = 2147483647;");
                    std::string g2 = freshVar("g");
                    b_.line("for (int " + g2 + " = 0; " + g2 + " < " +
                            std::to_string(L.numRowGroups) + "; ++" + g2 +
                            ") " + gi + " = min(" + gi + ", tenon_col_i32[" +
                            g2 + " * 32 + int(tenon_lane)]);");
                    b_.line("threadgroup_barrier(mem_flags::mem_threadgroup);");
                    finalExpr = "(" + gi + " == 2147483647 ? 0 : " + gi + ")";
                  } else {
                    finalExpr = combV;
                  }
                }
                b_.line(elemRef(outVar, outR, "0", ic) + " = " +
                        (resTy != redTy || isArg ? (resTy + "(" + finalExpr + ")")
                                                 : finalExpr) +
                        ";");
                return true;
              });
        }
        env[redOp.getResult()] = outVar;
        storageRoles[redOp.getResult()] = outR;
        continue;
      }
      if (auto forOp = mlir::dyn_cast<scf::ForOp>(&op)) {
        std::vector<std::pair<std::string, Role2D>> iterTargets;
        for (size_t i = 0; i < forOp.getNumResults(); ++i) {
          Value resVal = forOp.getResult(i);
          Role2D r = declaredRoles.lookup(resVal);
          int64_t tw = roleVecW(r);
          std::string ivar = freshVar("acc");
          declVar(mlirVecTypeToMsl(resVal.getType(), tw), ivar, r);
          forEachRole(dstRInit(r), false,
                      [&](const std::string &ir, const std::string &ic,
                          const std::string &rIdx, const std::string &cIdx) {
                        b_.line(elemRef(ivar, r, ir, ic) + " = " +
                                getAt(forOp.getInitArgs()[i], ir, ic, rIdx,
                                      cIdx, tw) +
                                ";");
                        return true;
                      });
          iterTargets.emplace_back(ivar, r);
        }
        std::string ivName = freshVar("iv");
        std::string ivTy = mlirElemTypeToMsl(forOp.getInductionVar().getType());

        bool allowFastLoop = true;
        if (auto ov = lookupPassOverrideBool(opts_.pass_overrides,
                                             "lockstep_fast_loop"))
          allowFastLoop = *ov;
        int64_t lsUnroll = 4;
        if (auto ov = lookupPassOverride(opts_.pass_overrides,
                                         "lockstep_unroll")) {
          if (*ov == "1" || *ov == "0" || *ov == "off")
            lsUnroll = 1;
          else if (*ov == "2")
            lsUnroll = 2;
          else if (*ov == "4")
            lsUnroll = 4;
          else if (*ov == "8")
            lsUnroll = 8;
        }

        int64_t stepConst =
            mlir::tenon::resolveConstInt(forOp.getStep()).value_or(0);
        auto isDefinedOutsideFor = [&](Value v) -> bool {
          if (!v)
            return false;
          if (auto barg = mlir::dyn_cast<BlockArgument>(v)) {
            Operation *pOp = barg.getOwner()->getParentOp();
            return pOp != forOp.getOperation() && !forOp->isAncestor(pOp);
          }
          Operation *def = v.getDefiningOp();
          return def && !forOp->isAncestor(def);
        };
        struct IvArangeDecomp {
          bool sawIv = false;
          bool sawArange = false;
          int64_t arStart = 0;
          SmallVector<Value, 4> invAdd;
          SmallVector<Value, 4> invSub;
        };
        std::function<bool(Value, IvArangeDecomp &, int)> decompIvArange =
            [&](Value v, IvArangeDecomp &d, int depth) -> bool {
          if (!v || depth > 16)
            return false;
          if (v == forOp.getInductionVar()) {
            if (d.sawIv)
              return false;
            d.sawIv = true;
            return true;
          }
          if (isDefinedOutsideFor(v) &&
              storageRoles.lookup(v) == Role2D::Scalar && env.count(v)) {
            d.invAdd.push_back(v);
            return true;
          }
          Operation *def = v.getDefiningOp();
          if (!def)
            return false;
          if (auto ar = mlir::dyn_cast<ArangeOp>(def)) {
            if (d.sawArange || (ar.getEnd() - ar.getStart()) != L.C)
              return false;
            d.sawArange = true;
            d.arStart = ar.getStart();
            return true;
          }
          if (mlir::isa<SplatOp, ExpandDimsOp, BroadcastOp, arith::ExtSIOp,
                        arith::ExtUIOp, arith::IndexCastOp>(def))
            return decompIvArange(def->getOperand(0), d, depth + 1);
          if (auto add = mlir::dyn_cast<arith::AddIOp>(def))
            return decompIvArange(add.getLhs(), d, depth + 1) &&
                   decompIvArange(add.getRhs(), d, depth + 1);
          if (auto sub = mlir::dyn_cast<arith::SubIOp>(def)) {
            if (!isDefinedOutsideFor(sub.getRhs()) ||
                storageRoles.lookup(sub.getRhs()) != Role2D::Scalar ||
                !env.count(sub.getRhs()))
              return false;
            d.invSub.push_back(sub.getRhs());
            return decompIvArange(sub.getLhs(), d, depth + 1);
          }
          return false;
        };
        auto buildInvExpr = [&](const SmallVector<Value, 4> &adds,
                                const SmallVector<Value, 4> &subs) {
          std::string e = "0L";
          for (Value a : adds)
            e = "(" + e + " + long(" + env.lookup(a) + "))";
          for (Value s : subs)
            e = "(" + e + " - long(" + env.lookup(s) + "))";
          return e;
        };

        std::vector<std::string> fastGuardConds;
        std::vector<std::string> fastEndExprs;
        DenseSet<Value> fastTrueMasks;
        bool loopHasReduce = false;
        bool canEmitFastLoop = allowFastLoop && !fastUnmaskedAligned &&
                               L.vecW == 4 && !L.is2D && L.ER == 1 &&
                               !L.needCBounds && L.C >= 64 && (L.C % 4) == 0 &&
                               stepConst > 0 && (stepConst % 4) == 0;
        if (canEmitFastLoop) {
          bool hasMaskedVecLoad = false;
          DenseSet<Value> seenInvBool;
          DenseSet<Value> seenBoundMask;
          std::function<bool(Value, int)> parseMask = [&](Value m,
                                                          int depth) -> bool {
            if (!m)
              return true;
            if (depth > 12)
              return false;
            if (isDefinedOutsideFor(m) &&
                storageRoles.lookup(m) == Role2D::Scalar && env.count(m)) {
              if (seenInvBool.insert(m).second)
                fastGuardConds.push_back("(" + env.lookup(m) + ")");
              return true;
            }
            Operation *def = m.getDefiningOp();
            if (!def)
              return false;
            if (mlir::isa<SplatOp, ExpandDimsOp, BroadcastOp>(def))
              return parseMask(def->getOperand(0), depth + 1);
            if (auto a = mlir::dyn_cast<arith::AndIOp>(def))
              return parseMask(a.getLhs(), depth + 1) &&
                     parseMask(a.getRhs(), depth + 1);
            if (auto cmp = mlir::dyn_cast<arith::CmpIOp>(def)) {
              if (!seenBoundMask.insert(m).second)
                return true;
              auto pred = cmp.getPredicate();
              Value varSide, boundSide;
              bool isStrict = true;
              if (pred == arith::CmpIPredicate::slt ||
                  pred == arith::CmpIPredicate::sle) {
                varSide = cmp.getLhs();
                boundSide = cmp.getRhs();
                isStrict = (pred == arith::CmpIPredicate::slt);
              } else if (pred == arith::CmpIPredicate::sgt ||
                         pred == arith::CmpIPredicate::sge) {
                varSide = cmp.getRhs();
                boundSide = cmp.getLhs();
                isStrict = (pred == arith::CmpIPredicate::sgt);
              } else {
                return false;
              }
              if (auto sp = boundSide.getDefiningOp<SplatOp>())
                boundSide = sp.getInput();
              if (!isDefinedOutsideFor(boundSide) ||
                  storageRoles.lookup(boundSide) != Role2D::Scalar ||
                  !env.count(boundSide))
                return false;
              IvArangeDecomp d;
              if (!decompIvArange(varSide, d, 0) || !d.sawIv || !d.sawArange)
                return false;
              int64_t maxOff = d.arStart + L.C - 1 + (isStrict ? 0 : -1);
              std::string invE = buildInvExpr(d.invAdd, d.invSub);
              fastEndExprs.push_back("(long(" + env.lookup(boundSide) + ") - " +
                                     invE + " - " + std::to_string(maxOff) +
                                     "L)");
              return true;
            }
            return false;
          };

          for (Operation &bop : *forOp.getBody()) {
            if (mlir::isa<scf::ForOp, scf::IfOp, StoreOp, AtomicAddOp>(&bop)) {
              canEmitFastLoop = false;
              break;
            }
            if (mlir::isa<ReduceOp>(&bop)) {
              loopHasReduce = true;
              continue;
            }
            if (auto ld = mlir::dyn_cast<LoadOp>(&bop)) {
              Role2D lr = declaredRoles.lookup(ld.getResult());
              if (roleVecW(lr) != 4 ||
                  !isBaseMemRefAligned16(funcOp_, ld.getBase())) {
                canEmitFastLoop = false;
                break;
              }
              IvArangeDecomp od;
              if (!decompIvArange(ld.getOffset(), od, 0) || !od.sawIv ||
                  !od.sawArange || (od.arStart % 4) != 0) {
                canEmitFastLoop = false;
                break;
              }
              if (!od.invAdd.empty() || !od.invSub.empty())
                fastGuardConds.push_back("((" +
                                         buildInvExpr(od.invAdd, od.invSub) +
                                         " & 3L) == 0L)");
              if (ld.getMask()) {
                hasMaskedVecLoad = true;
                if (!parseMask(ld.getMask(), 0)) {
                  canEmitFastLoop = false;
                  break;
                }
                fastTrueMasks.insert(ld.getMask());
              }
            }
          }
          if (canEmitFastLoop) {
            for (Operation &bop : *forOp.getBody()) {
              if (auto sel = mlir::dyn_cast<arith::SelectOp>(&bop)) {
                Value cond = sel.getCondition();
                if (!fastTrueMasks.contains(cond) &&
                    isSimpleUpperColMask(cond, declaredRoles)) {
                  size_t prevGuards = fastGuardConds.size();
                  size_t prevEnds = fastEndExprs.size();
                  if (parseMask(cond, 0)) {
                    fastTrueMasks.insert(cond);
                  } else {
                    fastGuardConds.resize(prevGuards);
                    fastEndExprs.resize(prevEnds);
                  }
                }
              }
            }
          }
          if (!hasMaskedVecLoad)
            canEmitFastLoop = false;
        }

        auto emitForRegion = [&](bool fastAligned) -> bool {
          DenseMap<Value, std::string> loopEnv = env;
          DenseMap<Value, Role2D> loopRoles = storageRoles;
          DenseSet<Value> loopInline = inlineVals;
          DenseSet<Value> loopComputeInline = computeInline;
          loopEnv[forOp.getInductionVar()] = ivName;
          loopRoles[forOp.getInductionVar()] = Role2D::Scalar;
          for (size_t i = 0; i < iterTargets.size(); ++i) {
            loopEnv[forOp.getRegionIterArgs()[i]] = iterTargets[i].first;
            loopRoles[forOp.getRegionIterArgs()[i]] = iterTargets[i].second;
          }
          return emitBlock(*forOp.getBody(), loopEnv, declaredRoles, loopRoles,
                           loopInline, loopComputeInline, L, &iterTargets,
                           fastAligned,
                           fastAligned ? &fastTrueMasks : nullptr);
        };

        if (canEmitFastLoop) {
          fastLoopEmitted_ = true;
          std::string lbExpr = env.lookup(forOp.getLowerBound());
          std::string ubExpr = env.lookup(forOp.getUpperBound());
          std::string stExpr = env.lookup(forOp.getStep());
          fastGuardConds.push_back("((long(" + lbExpr + ") & 3L) == 0L)");
          std::string guardExpr = fastGuardConds[0];
          for (size_t gi = 1; gi < fastGuardConds.size(); ++gi)
            guardExpr += " && " + fastGuardConds[gi];
          std::string endVar = freshVar("fend");
          std::string fastEndInit = "long(" + ubExpr + ")";
          for (const std::string &fe : fastEndExprs)
            fastEndInit = "min(" + fastEndInit + ", " + fe + ")";
          b_.line(ivTy + " " + ivName + " = " + lbExpr + ";");
          b_.line("if (" + guardExpr + ") {");
          b_.indent();
          b_.line("const long " + endVar + " = " + fastEndInit + ";");
          if (lsUnroll > 1 && !loopHasReduce)
            b_.line("#pragma unroll " + std::to_string(lsUnroll));
          b_.line("for (; long(" + ivName + ") < " + endVar + "; " + ivName +
                  " += " + stExpr + ") {");
          b_.indent();
          if (!emitForRegion(true))
            return false;
          b_.dedent();
          b_.line("}");
          b_.dedent();
          b_.line("}");
          b_.line("for (; " + ivName + " < " + ubExpr + "; " + ivName +
                  " += " + stExpr + ") {");
          b_.indent();
          if (!emitForRegion(false))
            return false;
          b_.dedent();
          b_.line("}");
        } else {
          b_.line("for (" + ivTy + " " + ivName + " = " +
                  env.lookup(forOp.getLowerBound()) + "; " + ivName + " < " +
                  env.lookup(forOp.getUpperBound()) + "; " + ivName + " += " +
                  env.lookup(forOp.getStep()) + ") {");
          b_.indent();
          if (!emitForRegion(false))
            return false;
          b_.dedent();
          b_.line("}");
        }
        for (size_t i = 0; i < iterTargets.size(); ++i) {
          env[forOp.getResult(i)] = iterTargets[i].first;
          storageRoles[forOp.getResult(i)] = iterTargets[i].second;
        }
        continue;
      }
      if (auto ifOp = mlir::dyn_cast<scf::IfOp>(&op)) {
        std::vector<std::pair<std::string, Role2D>> resTargets;
        for (size_t i = 0; i < ifOp.getNumResults(); ++i) {
          Value resVal = ifOp.getResult(i);
          Role2D r = declaredRoles.lookup(resVal);
          int64_t tw = roleVecW(r);
          std::string rvar = freshVar("ifr");
          declVar(mlirVecTypeToMsl(resVal.getType(), tw), rvar, r);
          resTargets.emplace_back(rvar, r);
        }
        auto emitIfBranch = [&](Block &brBlk) {
          DenseMap<Value, std::string> brEnv = env;
          DenseMap<Value, Role2D> brRoles = storageRoles;
          DenseSet<Value> brInline = inlineVals;
          DenseSet<Value> brCompInline = computeInline;
          return emitBlock(brBlk, brEnv, declaredRoles, brRoles, brInline,
                           brCompInline, L, &resTargets);
        };
        b_.line("if (" + env.lookup(ifOp.getCondition()) + ") {");
        b_.indent();
        if (!emitIfBranch(ifOp.getThenRegion().front()))
          return false;
        b_.dedent();
        if (!ifOp.getElseRegion().empty()) {
          b_.line("} else {");
          b_.indent();
          if (!emitIfBranch(ifOp.getElseRegion().front()))
            return false;
          b_.dedent();
        }
        b_.line("}");
        for (size_t i = 0; i < resTargets.size(); ++i) {
          env[ifOp.getResult(i)] = resTargets[i].first;
          storageRoles[ifOp.getResult(i)] = resTargets[i].second;
        }
        continue;
      }

      if (op.getNumResults() == 1) {
        if (!emitPureValOp(op))
          return false;
      }
      if (inlineFailed)
        return false;
    }
    return !inlineFailed;
  }

private:
  static Role2D dstRInit(Role2D r) { return r; }

  func::FuncOp funcOp_;
  const CompileOptions &opts_;
  bool fastMath_ = false;
  MslBuilder &b_;
  bool &fastLoopEmitted_;
  int &varCounter_;
  std::string &error_;
};

} // namespace

bool emitLockstepReduceFunc(
    func::FuncOp funcOp, const CompileOptions &opts, bool fastMath,
    bool hasMultiD, int64_t block1D, int64_t dimM, int64_t dimN,
    bool hasReduceAxis0, bool hasReduceAxis1, BuiltinUsage builtins,
    const DenseMap<Value, Role2D> &roles2D,
    const std::vector<ParamSlot> &slots,
    const DenseMap<Value, std::string> &baseEnv, MslBuilder &b,
    LaunchSpec &spec, bool &fastLoopEmitted, int &varCounter,
    std::string &error) {
  bool is2D = hasMultiD && dimM > 0 && dimN > 0;
  Layout2D L;
  L.is2D = is2D;
  L.R = is2D ? dimM : 1;
  L.C = is2D ? dimN : std::max<int64_t>(block1D, 1);
  int64_t maxVecW = 4;
  if (auto vwAttr = funcOp->getAttrOfType<IntegerAttr>("tenon.vec_width_hint"))
    maxVecW = std::max<int64_t>(1, vwAttr.getInt());
  if (!is2D) {
    if (maxVecW >= 4 && canUseLockstepVec(funcOp, false, L.R, L.C, 4, roles2D))
      L.vecW = 4;
  } else if (!hasReduceAxis0 && hasReduceAxis1) {
    if (maxVecW >= 4 && canUseLockstepVec(funcOp, true, L.R, L.C, 4, roles2D))
      L.vecW = 4;
    else if (maxVecW >= 2 && canUseLockstepVec(funcOp, true, L.R, L.C, 2, roles2D))
      L.vecW = 2;
  }
  L.C_vec = L.C / L.vecW;
  spec.vec_width = static_cast<uint32_t>(L.vecW);
  if (!is2D || (L.R == 1 && L.C > 64 && !hasReduceAxis0)) {
    L.tgX = chooseThreadgroupSize(L.C_vec, funcOp);
    L.numRowGroups = 1;
    L.colThreads = L.tgX;
    L.ER = 1;
    L.EC = (L.C_vec + L.colThreads - 1) / L.colThreads;
    L.baseR = "0";
    L.baseC = "int(tenon_tid)";
  } else if (hasReduceAxis0 && !hasReduceAxis1 && L.R <= 16) {
    L.tgX = chooseThreadgroupSize(L.C_vec, funcOp);
    L.numRowGroups = 1;
    L.colThreads = L.tgX;
    L.ER = L.R;
    L.EC = (L.C_vec + L.colThreads - 1) / L.colThreads;
    L.baseR = "0";
    L.baseC = "int(tenon_tid)";
  } else if (is2D && !hasReduceAxis0 && hasReduceAxis1 && L.vecW == 4 &&
             L.C_vec == 16 && L.R >= 2 && (L.R % 2) == 0) {
    int64_t maxWarps = 8;
    if (auto nw = funcOp->getAttrOfType<IntegerAttr>("tenon.num_warps");
        nw && nw.getInt() > 0)
      maxWarps = std::clamp<int64_t>(nw.getInt(), 1, 8);
    int64_t numWarps = std::clamp<int64_t>(L.R / 2, 1, maxWarps);
    L.subSgRows = 2;
    L.colThreads = 16;
    L.numRowGroups = numWarps * 2;
    L.tgX = static_cast<uint32_t>(numWarps * 32);
    L.tgY = 1;
    L.baseR = (numWarps == 1)
                  ? "int(tenon_lane >> 4u)"
                  : "int((tenon_sgid << 1u) + (tenon_lane >> 4u))";
    L.baseC = "int(tenon_lane & 15u)";
    L.ER = (L.R + L.numRowGroups - 1) / L.numRowGroups;
    L.EC = 1;
  } else {
    int64_t maxWarps = 8;
    if (auto nw = funcOp->getAttrOfType<IntegerAttr>("tenon.num_warps");
        nw && nw.getInt() > 0)
      maxWarps = std::clamp<int64_t>(nw.getInt(), 1, 8);
    L.numRowGroups = std::clamp<int64_t>(L.R, 1, maxWarps);
    L.colThreads = 32;
    if (!hasReduceAxis0 && L.numRowGroups > 1) {
      L.useTid3 = true;
      L.tgX = 32;
      L.tgY = static_cast<uint32_t>(L.numRowGroups);
      L.baseR = "int(tenon_tid3.y)";
      L.baseC = "int(tenon_tid3.x)";
    } else {
      L.tgX = static_cast<uint32_t>(L.numRowGroups * 32);
      L.tgY = 1;
      L.baseR = (L.numRowGroups == 1) ? "0" : "int(tenon_sgid)";
      L.baseC = "int(tenon_lane)";
    }
    L.ER = (L.R + L.numRowGroups - 1) / L.numRowGroups;
    L.EC = (L.C_vec + 31) / 32;
  }
  L.colReduceCrossSg = (hasReduceAxis1 && L.colThreads > 32);
  L.rowReduceCrossSg = (hasReduceAxis0 && L.numRowGroups > 1);
  L.needRBounds = (L.R % L.numRowGroups != 0 || L.R < L.numRowGroups);
  L.needCBounds = (L.C_vec % L.colThreads != 0 || L.C_vec < L.colThreads);
  if (L.colReduceCrossSg) {
    uint32_t numSg = L.tgX / 32u;
    L.redBankStride = 4u * numSg;
    L.useRedBank = needsRedBankToggle(funcOp, roles2D, is2D);
  }

  spec.tg_x = L.tgX;
  spec.tg_y = L.tgY;
  spec.tg_z = 1;
  if (L.useTid3) {
    builtins.tid3 = true;
    builtins.sgid = false;
    builtins.lane = false;
  } else if (L.tgX <= 32 && !L.rowReduceCrossSg) {
    builtins.sgid = false;
  }
  uint32_t totalTg = L.tgX * L.tgY;
  emitKernelSignature(b, funcOp.getName().str(), slots, builtins,
                      totalTg >= 32u ? totalTg : 0u);

  if (L.colReduceCrossSg || L.rowReduceCrossSg) {
    bool nf = false, ni = false, nl = false;
    funcOp.walk([&](ReduceOp r) {
      Type et = mlir::cast<ShapedType>(r.getInput().getType()).getElementType();
      if (et.isF32() || et.isF16())
        nf = true;
      else if (et.isInteger(64) || et.isIndex())
        nl = true;
      else
        ni = true;
      if (r.getKind() == "argmax" || r.getKind() == "argmin")
        ni = true;
    });
    funcOp.walk([&](ScanOp s) {
      Type et = mlir::cast<ShapedType>(s.getInput().getType()).getElementType();
      if (et.isF32() || et.isF16())
        nf = true;
      else
        ni = true;
    });
    uint32_t offBytes = 0;
    auto allocOff = [&](uint32_t bytes) -> uint32_t {
      offBytes = (offBytes + 15u) & ~15u;
      uint32_t cur = offBytes;
      offBytes += bytes;
      return cur;
    };
    uint32_t rf = 0, ri = 0, rl = 0, cf = 0, ci = 0, cl = 0;
    if (L.colReduceCrossSg) {
      uint32_t redElems =
          L.useRedBank ? (2u * L.redBankStride) : L.redBankStride;
      if (nf)
        rf = allocOff(redElems * 4u);
      if (ni)
        ri = allocOff(redElems * 4u);
      if (nl)
        rl = allocOff(redElems * 8u);
    }
    if (L.rowReduceCrossSg) {
      if (nf)
        cf = allocOff(8u * 32u * 4u);
      if (ni)
        ci = allocOff(8u * 32u * 4u);
      if (nl)
        cl = allocOff(8u * 32u * 8u);
    }
    uint32_t totalSmem = std::max<uint32_t>(16u, (offBytes + 15u) & ~15u);
    b.line("alignas(16) threadgroup uchar tenon_ls_smem[" +
           std::to_string(totalSmem) + "];");
    if (L.colReduceCrossSg) {
      if (nf)
        b.line("threadgroup float* tenon_red_f32 = reinterpret_cast<threadgroup float*>(tenon_ls_smem + " +
               std::to_string(rf) + "u);");
      if (ni)
        b.line("threadgroup int* tenon_red_i32 = reinterpret_cast<threadgroup int*>(tenon_ls_smem + " +
               std::to_string(ri) + "u);");
      if (nl)
        b.line("threadgroup long* tenon_red_i64 = reinterpret_cast<threadgroup long*>(tenon_ls_smem + " +
               std::to_string(rl) + "u);");
      if (L.useRedBank)
        b.line("uint tenon_rbank = 0u;");
    }
    if (L.rowReduceCrossSg) {
      if (nf)
        b.line("threadgroup float* tenon_col_f32 = reinterpret_cast<threadgroup float*>(tenon_ls_smem + " +
               std::to_string(cf) + "u);");
      if (ni)
        b.line("threadgroup int* tenon_col_i32 = reinterpret_cast<threadgroup int*>(tenon_ls_smem + " +
               std::to_string(ci) + "u);");
      if (nl)
        b.line("threadgroup long* tenon_col_i64 = reinterpret_cast<threadgroup long*>(tenon_ls_smem + " +
               std::to_string(cl) + "u);");
    }
  }

  DenseMap<Value, Role2D> storageRoles;
  for (unsigned i = 0; i < funcOp.getNumArguments(); ++i)
    storageRoles[funcOp.getArgument(i)] = Role2D::Scalar;
  DenseMap<Value, std::string> env = baseEnv;
  DenseSet<Value> inlineVals;
  DenseSet<Value> computeInline;

  Lockstep2DEmitter emitter(funcOp, opts, fastMath, b, fastLoopEmitted,
                            varCounter, error);
  if (!emitter.emitBlock(funcOp.front(), env, roles2D, storageRoles, inlineVals,
                         computeInline, L, nullptr))
    return false;

  b.dedent();
  b.line("}");
  return true;
}

} // namespace tenon::m1::detail
