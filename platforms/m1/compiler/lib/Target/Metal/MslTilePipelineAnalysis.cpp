#include "MslTilePipelineInternal.hpp"

#include <algorithm>

using namespace mlir;
using namespace mlir::tenon::hl;

namespace tenon::m1::detail {

bool needsTilePipelineTranslator(func::FuncOp funcOp) {
  bool needed = false;
  int64_t uniqueM = 0, uniqueN = 0;
  funcOp.walk([&](Operation *op) {
    if (needed)
      return;
    if (mlir::isa<DotOp, PermuteOp, GatherOp, ConcatOp, ReshapeOp, ScanOp>(
            op)) {
      needed = true;
      return;
    }
    if (auto whileOp = mlir::dyn_cast<scf::WhileOp>(op)) {
      for (Type ty : whileOp.getResultTypes()) {
        if (mlir::isa<RankedTensorType>(ty)) {
          needed = true;
          return;
        }
      }
    }
    for (Value res : op->getResults()) {
      auto rtt = mlir::dyn_cast<RankedTensorType>(res.getType());
      if (!rtt || !rtt.hasStaticShape())
        continue;
      if (rtt.getRank() >= 3) {
        needed = true;
        return;
      }
      if (rtt.getRank() == 2) {
        int64_t d0 = rtt.getDimSize(0), d1 = rtt.getDimSize(1);
        if (d0 > 1) {
          if (uniqueM != 0 && uniqueM != d0) {
            needed = true;
            return;
          }
          uniqueM = d0;
        }
        if (d1 > 1) {
          if (uniqueN != 0 && uniqueN != d1) {
            needed = true;
            return;
          }
          uniqueN = d1;
        }
      }
    }
  });
  return needed;
}

namespace tile_pipeline {

uint32_t elemSmemBytes(Type elemTy) {
  if (elemTy.isInteger(1))
    return 1u;
  if (elemTy.isF16() || elemTy.isInteger(16))
    return 2u;
  if (elemTy.isInteger(64) || elemTy.isIndex())
    return 8u;
  return 4u;
}

std::string elemSmemMslType(Type elemTy) {
  if (elemTy.isInteger(1))
    return "uchar";
  if (elemTy.isF16())
    return "half";
  if (elemTy.isInteger(64) || elemTy.isIndex())
    return "long";
  if (elemTy.isUnsignedInteger(32))
    return "uint";
  if (elemTy.isInteger(32))
    return "int";
  return "float";
}

uint32_t alignUp16U32(uint32_t bytes) {
  return (bytes + 15u) & ~15u;
}

bool isZeroConstTensor(Value v) {
  if (!v)
    return false;
  if (auto sp = v.getDefiningOp<SplatOp>())
    v = sp.getInput();
  if (auto bc = v.getDefiningOp<BroadcastOp>())
    return isZeroConstTensor(bc.getInput());
  if (auto cst = v.getDefiningOp<arith::ConstantOp>()) {
    if (auto fa = mlir::dyn_cast<FloatAttr>(cst.getValue()))
      return fa.getValueAsDouble() == 0.0;
    if (auto ia = mlir::dyn_cast<IntegerAttr>(cst.getValue()))
      return ia.getInt() == 0;
    if (auto de = mlir::dyn_cast<DenseElementsAttr>(cst.getValue());
        de && de.isSplat()) {
      if (mlir::isa<FloatType>(de.getElementType()))
        return de.getSplatValue<llvm::APFloat>().convertToDouble() == 0.0;
      if (mlir::isa<IntegerType>(de.getElementType()))
        return de.getSplatValue<llvm::APInt>().isZero();
    }
  }
  return false;
}

bool isInlineIndexCandidateOp(Operation *op) {
  return mlir::isa<ArangeOp, SplatOp, ExpandDimsOp, BroadcastOp, PermuteOp,
                   ReshapeOp, arith::ConstantOp, arith::AddIOp, arith::SubIOp,
                   arith::MulIOp, arith::DivSIOp, arith::FloorDivSIOp,
                   arith::RemSIOp, arith::DivUIOp, arith::RemUIOp,
                   arith::ShLIOp, arith::ShRSIOp, arith::ShRUIOp, arith::AndIOp,
                   arith::OrIOp, arith::XOrIOp, arith::CmpIOp, arith::SelectOp,
                   arith::ExtSIOp, arith::ExtUIOp, arith::TruncIOp,
                   arith::IndexCastOp, arith::IndexCastUIOp>(op);
}

SmallVector<std::string, 4>
decomposeFlatIndex(const std::string &linExpr, ArrayRef<int64_t> shape) {
  SmallVector<std::string, 4> coords(shape.size(), "0");
  if (shape.empty())
    return coords;
  if (shape.size() == 1) {
    coords[0] = "int(" + linExpr + ")";
    return coords;
  }
  int64_t stride = 1;
  for (size_t i = shape.size(); i-- > 0;) {
    int64_t dim = std::max<int64_t>(1, shape[i]);
    if (dim == 1) {
      coords[i] = "0";
    } else if (i == 0) {
      coords[i] = (stride == 1)
                      ? ("int(" + linExpr + ")")
                      : ("int((" + linExpr + ") / " + std::to_string(stride) +
                         "u)");
    } else if (stride == 1) {
      coords[i] = "int((" + linExpr + ") % " + std::to_string(dim) + "u)";
    } else {
      coords[i] = "int(((" + linExpr + ") / " + std::to_string(stride) +
                  "u) % " + std::to_string(dim) + "u)";
    }
    stride *= dim;
  }
  return coords;
}

std::string toUintExpr(const std::string &coord) {
  return "static_cast<uint>(" + coord + ")";
}

std::string composeFlatIndex(ArrayRef<std::string> coords,
                                    ArrayRef<int64_t> shape) {
  if (shape.empty() || coords.empty())
    return "0u";
  std::string expr = toUintExpr(coords[0]);
  for (size_t i = 1; i < shape.size(); ++i) {
    int64_t dim = std::max<int64_t>(1, shape[i]);
    if (dim == 1)
      continue;
    expr = "((" + expr + ") * " + std::to_string(dim) + "u + " +
           toUintExpr(coords[i]) + ")";
  }
  return expr;
}

SgmmStepPlan planDotStep(int64_t m64, int64_t n64, int64_t k64,
                         bool lhsF16, bool rhsF16, bool transA,
                         bool transB, uint32_t numSg,
                         uint32_t maxPoolBytes,
                         bool aPreloaded, uint32_t forcedSplitK,
                         bool disableHwTrans) {
  SgmmStepPlan p;
  p.M = static_cast<uint32_t>(std::max<int64_t>(1, m64));
  p.N = static_cast<uint32_t>(std::max<int64_t>(1, n64));
  p.K = static_cast<uint32_t>(std::max<int64_t>(1, k64));
  p.mmaF16 = lhsF16 && rhsF16;
  p.aTransInSmem = transA;
  p.bTransInSmem = transB;
  p.aPreloaded = aPreloaded;
  uint32_t eb = p.mmaF16 ? 2u : 4u;

  if (p.M >= 8u && (p.M % 8u) == 0u && p.N >= 8u && (p.N % 8u) == 0u &&
      p.K >= 8u && (p.K % 8u) == 0u &&
      !(disableHwTrans && (transA || transB))) {
    p.useSgmm = true;
    p.mStep = p.M;
    p.nStep = p.N;
    auto totalTiles = [&](uint32_t ms, uint32_t ns) -> uint32_t {
      return (ms / 8u) * (ns / 8u);
    };
    while ((totalTiles(p.mStep, p.nStep) > numSg * kMaxSgmmFragsPerSg ||
            p.mStep * p.nStep * 4u > maxPoolBytes) &&
           (p.mStep > 8u || p.nStep > 8u)) {
      if (p.nStep >= p.mStep && p.nStep > 8u)
        p.nStep = std::max<uint32_t>(8u, ((p.nStep / 2u) / 8u) * 8u);
      else if (p.mStep > 8u)
        p.mStep = std::max<uint32_t>(8u, ((p.mStep / 2u) / 8u) * 8u);
      else
        break;
    }

    int64_t sgM64 = 1, sgN64 = 1, tm64 = 1, tn64 = 1;
    if (mlir::tenon::factorSgGrid(p.mStep, p.nStep, numSg, 1024, sgM64, sgN64,
                                  tm64, tn64)) {
      p.use2DSubtile = true;
      p.sgM = static_cast<uint32_t>(sgM64);
      p.sgN = static_cast<uint32_t>(sgN64);
      p.tm = static_cast<uint32_t>(tm64);
      p.tn = static_cast<uint32_t>(tn64);
      p.activeSg = p.sgM * p.sgN;
    } else {
      uint32_t tilesM = p.mStep / 8u, tilesN = p.nStep / 8u;
      if (tilesM * tilesN > 0u && tilesM * tilesN < numSg) {
        p.use2DSubtile = true;
        p.sgM = tilesM;
        p.sgN = tilesN;
        p.tm = 1u;
        p.tn = 1u;
        p.activeSg = tilesM * tilesN;
      }
    }

    uint32_t pad = p.mmaF16 ? 8u : 4u;
    uint32_t kStep = p.K;
    auto calcAb = [&](uint32_t ks, uint32_t pd) -> uint32_t {
      uint32_t aBytes = 0u;
      if (!p.aPreloaded) {
        uint32_t aLd = p.aTransInSmem ? (p.mStep + pd) : (ks + pd);
        uint32_t aRows = p.aTransInSmem ? ks : p.mStep;
        aBytes = alignUp16U32(aRows * aLd * eb);
      }
      uint32_t bLd = p.bTransInSmem ? (ks + pd) : (p.nStep + pd);
      uint32_t bRows = p.bTransInSmem ? p.nStep : ks;
      return aBytes + alignUp16U32(bRows * bLd * eb);
    };
    uint32_t singlePassCap =
        std::min<uint32_t>(maxPoolBytes, kSinglePassSoftCapBytes);
    if (calcAb(kStep, pad) > singlePassCap) {
      uint32_t targetAb = std::min<uint32_t>(maxPoolBytes, kOccupancyCliffBytes);
      while (kStep > 8u && calcAb(kStep, pad) > targetAb) {
        kStep = std::max<uint32_t>(8u, ((kStep / 2u) / 8u) * 8u);
      }
    }
    while (kStep > 8u && calcAb(kStep, pad) > maxPoolBytes)
      kStep -= 8u;
    if (calcAb(kStep, pad) > maxPoolBytes)
      pad = 0u;

    p.kStep = kStep;
    p.padA = pad;
    p.padB = pad;
    p.aLd = p.aTransInSmem ? (p.mStep + pad) : (p.kStep + pad);
    p.bLd = p.bTransInSmem ? (p.kStep + pad) : (p.nStep + pad);
    p.abBytes = calcAb(p.kStep, pad);
    // Drop the C-stage bank pad when it alone would push the pool across the
    // occupancy cliff (operand staging already fits under it).
    p.cLd = p.nStep + 4u;
    uint32_t padCBytes = p.mStep * p.cLd * 4u;
    if (padCBytes > maxPoolBytes ||
        (p.abBytes <= kOccupancyCliffBytes &&
         padCBytes > kOccupancyCliffBytes &&
         p.mStep * p.nStep * 4u <= kOccupancyCliffBytes))
      p.cLd = p.nStep;
    uint32_t scSliceBytes = alignUp16U32(p.mStep * p.cLd * 4u);
    p.splitK = 1u;
    if (p.use2DSubtile && p.mStep == p.M && p.nStep == p.N &&
        p.activeSg > 0u && p.activeSg * 2u <= numSg) {
      uint32_t maxSk = numSg / p.activeSg;
      uint32_t capSk = (forcedSplitK == 0u) ? maxSk
                                            : std::min(maxSk, forcedSplitK);
      uint32_t sk = 1u;
      while (sk * 2u <= capSk && ((p.kStep / 8u) % (sk * 2u)) == 0u &&
             ((p.K / 8u) % (sk * 2u)) == 0u &&
             (sk * 2u) * scSliceBytes <= maxPoolBytes) {
        sk *= 2u;
      }
      if (forcedSplitK > 1u && sk != forcedSplitK)
        sk = 1u;
      p.splitK = sk;
    }
    p.cBytes = p.splitK * scSliceBytes;
    p.neededBytes = std::max(p.abBytes, p.cBytes);
    return p;
  }

  p.useSgmm = false;
  p.aTransInSmem = false;
  p.bTransInSmem = false;
  p.mStep = std::min<uint32_t>(p.M, 64u);
  p.nStep = std::min<uint32_t>(p.N, 64u);
  p.kStep = std::min<uint32_t>(p.K, 64u);
  auto calcCoop = [&](uint32_t ms, uint32_t ns, uint32_t ks) -> uint32_t {
    return alignUp16U32(ms * ks * 4u) + alignUp16U32(ks * ns * 4u);
  };
  while (p.kStep > 1u &&
         calcCoop(p.mStep, p.nStep, p.kStep) > kOccupancyCliffBytes)
    p.kStep = std::max<uint32_t>(1u, p.kStep / 2u);
  while (p.nStep > 1u && calcCoop(p.mStep, p.nStep, p.kStep) > maxPoolBytes)
    p.nStep = std::max<uint32_t>(1u, p.nStep / 2u);
  while (p.mStep > 1u && calcCoop(p.mStep, p.nStep, p.kStep) > maxPoolBytes)
    p.mStep = std::max<uint32_t>(1u, p.mStep / 2u);
  p.aLd = p.kStep;
  p.bLd = p.nStep;
  p.abBytes = calcCoop(p.mStep, p.nStep, p.kStep);
  p.neededBytes = p.abBytes;
  return p;
}

bool extractRowBroadcast1D(Value v, Value &src1DOut, int64_t &dimOut) {
  auto bc = v.getDefiningOp<BroadcastOp>();
  if (!bc)
    return false;
  Value cur = bc.getInput();
  if (auto ed = cur.getDefiningOp<ExpandDimsOp>()) {
    if (ed.getAxis() != 1)
      return false;
    auto inTy = mlir::dyn_cast<RankedTensorType>(ed.getInput().getType());
    if (!inTy || inTy.getRank() != 1 || inTy.isDynamicDim(0))
      return false;
    src1DOut = ed.getInput();
    dimOut = inTy.getDimSize(0);
    return true;
  }
  auto inTy = mlir::dyn_cast<RankedTensorType>(cur.getType());
  if (inTy && inTy.getRank() == 2 && !inTy.isDynamicDim(0) &&
      inTy.getDimSize(1) == 1) {
    src1DOut = cur;
    dimOut = inTy.getDimSize(0);
    return true;
  }
  return false;
}

TileLayout TilePipelineEmitter::layoutOf(Type ty) const {
  TileLayout tl;
  auto rtt = mlir::dyn_cast<RankedTensorType>(ty);
  if (!rtt || !rtt.hasStaticShape()) {
    tl.kind = TileLayoutKind::Scalar;
    return tl;
  }
  int64_t rank = rtt.getRank();
  int64_t nsg = static_cast<int64_t>(numSg_);
  if (rank == 1) {
    int64_t d0 = rtt.getDimSize(0);
    if (d0 >= nsg && (d0 % nsg) == 0 && d0 <= nsg * 16) {
      tl.kind = TileLayoutKind::RowOwned1D;
      tl.dim0 = d0;
      tl.rowsPerSg = d0 / nsg;
      tl.qCnt = tl.rowsPerSg;
      return tl;
    }
  } else if (rank == 2) {
    int64_t d0 = rtt.getDimSize(0), d1 = rtt.getDimSize(1);
    if (d1 == 1 && d0 >= nsg && (d0 % nsg) == 0 && d0 <= nsg * 16) {
      tl.kind = TileLayoutKind::RowOwned1D;
      tl.dim0 = d0;
      tl.dim1 = 1;
      tl.rowsPerSg = d0 / nsg;
      tl.qCnt = tl.rowsPerSg;
      return tl;
    }
    if (d0 == 1 && d1 >= nsg && (d1 % nsg) == 0 && d1 <= nsg * 16) {
      tl.kind = TileLayoutKind::RowOwned1D;
      tl.dim0 = 1;
      tl.dim1 = d1;
      tl.rowsPerSg = d1 / nsg;
      tl.qCnt = tl.rowsPerSg;
      return tl;
    }
    if (d0 >= nsg && (d0 % nsg) == 0 && d1 >= 32 && (d1 % 32) == 0) {
      tl.kind = TileLayoutKind::RowOwned2D;
      tl.dim0 = d0;
      tl.dim1 = d1;
      tl.rowsPerSg = d0 / nsg;
      tl.colsPerLane = d1 / 32;
      tl.vecC = (tl.colsPerLane % 4 == 0)
                    ? 4
                    : ((tl.colsPerLane % 2 == 0) ? 2 : 1);
      tl.qCnt = tl.rowsPerSg * tl.colsPerLane;
      return tl;
    }
    if (d0 >= nsg * 2 && (d0 % (nsg * 2)) == 0 && d1 == 16) {
      tl.kind = TileLayoutKind::RowOwned2DHalf;
      tl.dim0 = d0;
      tl.dim1 = 16;
      tl.rowsPerSg = d0 / nsg;
      tl.rowsPerHalf = d0 / (nsg * 2);
      tl.qCnt = tl.rowsPerHalf;
      return tl;
    }
  }
  tl.kind = TileLayoutKind::FlatLinear;
  int64_t nElems = std::max<int64_t>(1, rtt.getNumElements());
  tl.dim0 = (rank >= 1) ? rtt.getDimSize(0) : 1;
  tl.dim1 = (rank >= 2) ? rtt.getDimSize(1) : 1;
  tl.qCnt = std::max<int64_t>(
      1, (nElems + static_cast<int64_t>(tgThreads_) - 1) /
             static_cast<int64_t>(tgThreads_));
  return tl;
}

bool TilePipelineEmitter::isPtrReadOnly(Value base) const {
  auto argIdx = resolvePtrArg(base);
  return argIdx.has_value() && *argIdx < slots_.size() &&
         !slots_[*argIdx].writable;
}

Value TilePipelineEmitter::unwrapFoldedPermute(Value v, bool &transposed) const {
  if (auto perm = v.getDefiningOp<PermuteOp>();
      perm && foldedPermutes_.contains(perm.getOperation())) {
    transposed = !transposed;
    return perm.getInput();
  }
  return v;
}

SgmmStepPlan TilePipelineEmitter::planForDot(DotOp dot, uint32_t maxBytes,
                                             bool aPreloaded,
                                             uint32_t overrideSplitK) const {
  bool ta = false, tb = false;
  if (auto a = dot->getAttrOfType<BoolAttr>("transpose_a"))
    ta = a.getValue();
  if (auto b = dot->getAttrOfType<BoolAttr>("transpose_b"))
    tb = b.getValue();
  Value lhs = unwrapFoldedPermute(dot.getLhs(), ta);
  Value rhs = unwrapFoldedPermute(dot.getRhs(), tb);
  auto lTy = mlir::cast<RankedTensorType>(lhs.getType());
  auto rTy = mlir::cast<RankedTensorType>(rhs.getType());
  int64_t M = ta ? lTy.getDimSize(1) : lTy.getDimSize(0);
  int64_t K = ta ? lTy.getDimSize(0) : lTy.getDimSize(1);
  int64_t N = tb ? rTy.getDimSize(0) : rTy.getDimSize(1);
  uint32_t sk = (overrideSplitK != UINT32_MAX)
                    ? overrideSplitK
                    : std::max<uint32_t>(1u, dotSplitK_.lookup(dot.getOperation()));
  return planDotStep(M, N, K, lTy.getElementType().isF16(),
                     rTy.getElementType().isF16(), ta, tb, numSg_, maxBytes,
                     aPreloaded, sk, ablation_.disableHwTrans);
}

bool TilePipelineEmitter::isPureInlineTensor(Value v, int depth) {
  if (!v || depth > 20)
    return false;
  if (!isTensorValue(v))
    return true;
  Operation *def = v.getDefiningOp();
  if (!def || !isInlineIndexCandidateOp(def))
    return false;
  for (Value opnd : def->getOperands())
    if (!isPureInlineTensor(opnd, depth + 1))
      return false;
  return true;
}

bool TilePipelineEmitter::shouldMaterializeDivRem(Operation *op) const {
  if (ablation_.disableVec4Stage)
    return false;
  if (!mlir::isa<arith::DivSIOp, arith::FloorDivSIOp, arith::RemSIOp,
                 arith::DivUIOp, arith::RemUIOp>(op))
    return false;
  Value res = op->getResult(0);
  auto rtt = mlir::dyn_cast<RankedTensorType>(res.getType());
  if (!rtt || !rtt.hasStaticShape() || rtt.getRank() != 1)
    return false;
  if (layoutOf(rtt).kind != TileLayoutKind::RowOwned1D)
    return false;
  // Keep power-of-2 constant divisors inline (compile to single shift/mask).
  Value rhs = op->getOperand(1);
  if (auto sp = rhs.getDefiningOp<SplatOp>())
    rhs = sp.getInput();
  if (auto c = mlir::tenon::resolveConstInt(rhs)) {
    if (*c > 0 && ((*c) & ((*c) - 1)) == 0)
      return false;
  }
  // Only materialize if every user stays RowOwned1D or becomes zero-SMEM
  // rowBroadcastSrc (never triggers emitSmemRemap).
  int64_t dim0 = rtt.getDimSize(0);
  std::function<bool(Value, int)> usersSafe = [&](Value v, int depth) -> bool {
    if (depth > 8)
      return false;
    for (Operation *u : v.getUsers()) {
      if (mlir::isa<LoadOp, StoreOp, AtomicAddOp, ReduceOp, ScanOp>(u))
        continue;
      if (auto ed = mlir::dyn_cast<ExpandDimsOp>(u)) {
        if (ed.getAxis() != 1)
          return false;
        for (Operation *eu : ed.getResult().getUsers()) {
          auto bc = mlir::dyn_cast<BroadcastOp>(eu);
          if (!bc)
            return false;
          TileLayout dl = layoutOf(bc.getResult().getType());
          if ((dl.kind != TileLayoutKind::RowOwned2D &&
               dl.kind != TileLayoutKind::RowOwned2DHalf) ||
              dl.dim0 != dim0)
            return false;
        }
        continue;
      }
      if (u->getNumResults() == 1 && isTensorValue(u->getResult(0))) {
        auto uTy = mlir::dyn_cast<RankedTensorType>(u->getResult(0).getType());
        if (!uTy || !uTy.hasStaticShape() || uTy.getRank() != 1 ||
            layoutOf(uTy).kind != TileLayoutKind::RowOwned1D)
          return false;
        if (!usersSafe(u->getResult(0), depth + 1))
          return false;
        continue;
      }
      return false;
    }
    return true;
  };
  return usersSafe(res, 0);
}

bool TilePipelineEmitter::valueDependsOnlyOutsideLoop(Value v, scf::ForOp forOp,
                                        int depth) {
  if (!v || depth > 20)
    return false;
  if (auto barg = mlir::dyn_cast<BlockArgument>(v)) {
    if (isTensorValue(v))
      return false;
    Operation *parent = barg.getOwner()->getParentOp();
    return parent != forOp.getOperation() && !forOp->isAncestor(parent);
  }
  Operation *def = v.getDefiningOp();
  if (!def)
    return false;
  if (!isTensorValue(v)) {
    return !forOp->isAncestor(def) || mlir::isa<arith::ConstantOp>(def);
  }
  if (!isInlineIndexCandidateOp(def))
    return false;
  for (Value opnd : def->getOperands())
    if (!valueDependsOnlyOutsideLoop(opnd, forOp, depth + 1))
      return false;
  return true;
}

void TilePipelineEmitter::analyzeForOpPlans(scf::ForOp forOp, uint32_t maxPoolBudget) {
  // 1. Identify loop-invariant read-only tensor LoadOps to hoist before loop.
  int64_t hoistedElemsPerThread = 0;
  for (Operation &op : *forOp.getBody()) {
    auto ld = mlir::dyn_cast<LoadOp>(&op);
    if (!ld || !isTensorValue(ld.getResult()) || !isPtrReadOnly(ld.getBase()))
      continue;
    bool inv = valueDependsOnlyOutsideLoop(ld.getBase(), forOp) &&
               valueDependsOnlyOutsideLoop(ld.getOffset(), forOp) &&
               (!ld.getMask() ||
                valueDependsOnlyOutsideLoop(ld.getMask(), forOp)) &&
               (!ld.getOther() ||
                valueDependsOnlyOutsideLoop(ld.getOther(), forOp));
    if (!inv)
      continue;
    int64_t perThread = layoutOf(ld.getType()).qCnt;
    if (hoistedElemsPerThread + perThread > 32)
      continue;
    hoistedElemsPerThread += perThread;
    hoistedLoopLoads_[forOp.getOperation()].push_back(ld);
    hoistedLoadSet_.insert(ld.getOperation());
  }

  // 2. Identify SGMM-resident iter_args (K-reduction or row-scaled online PV).
  if (ablation_.disableRegAcc)
    return;
  auto yieldOp = mlir::dyn_cast<scf::YieldOp>(forOp.getBody()->getTerminator());
  if (!yieldOp)
    return;
  SmallVector<ForSgmmAccPlan, 4> plans(forOp.getNumResults());
  for (size_t i = 0; i < forOp.getNumResults(); ++i) {
    Value resVal = forOp.getResult(i);
    auto rTy = mlir::dyn_cast<RankedTensorType>(resVal.getType());
    if (!rTy || !rTy.hasStaticShape() || rTy.getRank() != 2 ||
        !rTy.getElementType().isF32())
      continue;
    if (!isZeroConstTensor(forOp.getInitArgs()[i]))
      continue;
    int64_t M = rTy.getDimSize(0), N = rTy.getDimSize(1);
    SgmmStepPlan probe =
        planDotStep(M, N, 8, false, false, false, false, numSg_, maxPoolBudget);
    if (!probe.useSgmm || !probe.use2DSubtile || probe.mStep != M ||
        probe.nStep != N || probe.tm * probe.tn > kMaxSgmmFragsPerSg)
      continue;

    Value regArg = forOp.getRegionIterArgs()[i];
    Value yldVal = yieldOp.getOperand(i);
    if (!regArg.hasOneUse())
      continue;

    ForSgmmAccPlan ap;
    ap.plan = probe;

    // Pattern B: acc_next = dot(P, V, acc = acc * row_vec[:, None])
    Operation *firstUser = *regArg.getUsers().begin();
    if (auto mulOp = mlir::dyn_cast<arith::MulFOp>(firstUser);
        mulOp && mulOp->getBlock() == forOp.getBody() &&
        mulOp.getResult().hasOneUse()) {
      Value otherOpnd =
          (mulOp.getLhs() == regArg) ? mulOp.getRhs() : mulOp.getLhs();
      Value rowVec;
      int64_t rowDim = 0;
      if (extractRowBroadcast1D(otherOpnd, rowVec, rowDim) && rowDim == M &&
          layoutOf(rowVec.getType()).kind == TileLayoutKind::RowOwned1D) {
        Operation *mulUser = *mulOp.getResult().getUsers().begin();
        if (auto dotOp = mlir::dyn_cast<DotOp>(mulUser);
            dotOp && dotOp->getBlock() == forOp.getBody() &&
            dotOp.getAcc() == mulOp.getResult() &&
            dotOp.getResult() == yldVal) {
          SgmmStepPlan dp = planForDot(dotOp, maxPoolBudget);
          if (dp.useSgmm && dp.use2DSubtile && dp.mStep == M &&
              dp.nStep == N && dp.sgM == probe.sgM && dp.sgN == probe.sgN &&
              dp.activeSg == probe.activeSg) {
            ap.eligible = true;
            ap.plan = dp;
            ap.isRowScaled = true;
            ap.scaleMulOp = mulOp.getOperation();
            ap.rowScaleVec = rowVec;
            ap.chainOps.insert(mulOp.getOperation());
            ap.chainOps.insert(dotOp.getOperation());
            rowSmemElems_ =
                std::max<uint32_t>(rowSmemElems_, static_cast<uint32_t>(M));
            plans[i] = std::move(ap);
            continue;
          }
        }
      }
    }

    // Pattern A: acc -> dot -> ... -> yldVal (or acc + dot -> yldVal)
    Value cur = regArg;
    bool chainOk = true;
    bool sawAnyDot = false;
    while (cur != yldVal) {
      if (!cur.hasOneUse()) {
        chainOk = false;
        break;
      }
      Operation *u = *cur.getUsers().begin();
      if (u->getBlock() != forOp.getBody()) {
        chainOk = false;
        break;
      }
      if (auto dotOp = mlir::dyn_cast<DotOp>(u);
          dotOp && dotOp.getAcc() == cur) {
        SgmmStepPlan dp = planForDot(dotOp, maxPoolBudget);
        if (!dp.useSgmm || !dp.use2DSubtile || dp.mStep != M ||
            dp.nStep != N || dp.sgM != probe.sgM || dp.sgN != probe.sgN) {
          chainOk = false;
          break;
        }
        ap.plan = dp;
        ap.chainOps.insert(dotOp.getOperation());
        sawAnyDot = true;
        cur = dotOp.getResult();
      } else if (auto addOp = mlir::dyn_cast<arith::AddFOp>(u)) {
        Value other = (addOp.getLhs() == cur) ? addOp.getRhs() : addOp.getLhs();
        auto dotOp = other.getDefiningOp<DotOp>();
        if (!dotOp || dotOp->getBlock() != forOp.getBody() ||
            dotOp.getAcc() || !dotOp.getResult().hasOneUse()) {
          chainOk = false;
          break;
        }
        SgmmStepPlan dp = planForDot(dotOp, maxPoolBudget);
        if (!dp.useSgmm || !dp.use2DSubtile || dp.mStep != M ||
            dp.nStep != N || dp.sgM != probe.sgM || dp.sgN != probe.sgN) {
          chainOk = false;
          break;
        }
        ap.plan = dp;
        ap.chainOps.insert(dotOp.getOperation());
        ap.chainOps.insert(addOp.getOperation());
        ap.dotAddfFlip[dotOp.getOperation()] = true;
        sawAnyDot = true;
        cur = addOp.getResult();
      } else {
        chainOk = false;
        break;
      }
    }
    if (chainOk && sawAnyDot) {
      ap.eligible = true;
      plans[i] = std::move(ap);
    }
  }
  forAccPlans_[forOp.getOperation()] = std::move(plans);
}

void TilePipelineEmitter::analyzeDotSplitK(uint32_t maxPoolBudget) {
  if (ablation_.disableSplitK || ablation_.disableRegAcc)
    return;
  DenseSet<Operation *> forAccOps;
  for (const auto &kv : forAccPlans_) {
    for (const ForSgmmAccPlan &ap : kv.second) {
      if (ap.eligible)
        forAccOps.insert(ap.chainOps.begin(), ap.chainOps.end());
    }
  }
  funcOp_.walk([&](Block *block) {
    DenseSet<Operation *> visited;
    for (Operation &op : *block) {
      auto root = mlir::dyn_cast<DotOp>(&op);
      if (!root || visited.contains(root.getOperation()) ||
          forAccOps.contains(root.getOperation()))
        continue;
      if (Value acc = root.getAcc()) {
        Operation *accDef = acc.getDefiningOp();
        if (accDef && accDef->getBlock() == block &&
            mlir::isa<DotOp, arith::AddFOp>(accDef))
          continue;
      } else if (root.getResult().hasOneUse()) {
        Operation *u = *root.getResult().getUsers().begin();
        if (auto addOp = mlir::dyn_cast<arith::AddFOp>(u);
            addOp && addOp->getBlock() == block) {
          Value other = (addOp.getLhs() == root.getResult()) ? addOp.getRhs()
                                                             : addOp.getLhs();
          Operation *od = other.getDefiningOp();
          if (od && od->getBlock() == block &&
              mlir::isa<DotOp, arith::AddFOp>(od))
            continue;
        }
      }

      SmallVector<DotOp, 8> chain;
      chain.push_back(root);
      visited.insert(root.getOperation());
      Value cur = root.getResult();
      while (cur.hasOneUse()) {
        Operation *u = *cur.getUsers().begin();
        if (u->getBlock() != block || forAccOps.contains(u))
          break;
        if (auto nd = mlir::dyn_cast<DotOp>(u); nd && nd.getAcc() == cur) {
          chain.push_back(nd);
          visited.insert(nd.getOperation());
          cur = nd.getResult();
        } else if (auto addOp = mlir::dyn_cast<arith::AddFOp>(u)) {
          Value other = (addOp.getLhs() == cur) ? addOp.getRhs()
                                                : addOp.getLhs();
          if (auto od = other.getDefiningOp<DotOp>();
              od && od->getBlock() == block && !od.getAcc() &&
              !forAccOps.contains(od.getOperation()) &&
              od.getResult().hasOneUse()) {
            chain.push_back(od);
            visited.insert(od.getOperation());
            cur = addOp.getResult();
          } else {
            break;
          }
        } else {
          break;
        }
      }

      SgmmStepPlan p0 = planForDot(chain[0], maxPoolBudget, false, 0u);
      if (!p0.useSgmm || !p0.use2DSubtile || p0.mStep != p0.M ||
          p0.nStep != p0.N || p0.splitK <= 1u)
        continue;
      uint32_t chainSk = p0.splitK;
      for (size_t i = 1; i < chain.size(); ++i) {
        SgmmStepPlan pi = planForDot(chain[i], maxPoolBudget, false, 0u);
        if (!pi.useSgmm || !pi.use2DSubtile || pi.mStep != p0.mStep ||
            pi.nStep != p0.nStep || pi.sgM != p0.sgM || pi.sgN != p0.sgN ||
            pi.tm != p0.tm || pi.tn != p0.tn || pi.activeSg != p0.activeSg ||
            pi.splitK <= 1u) {
          chainSk = 1u;
          break;
        }
        chainSk = std::min(chainSk, pi.splitK);
      }
      if (chainSk > 1u) {
        for (DotOp d : chain)
          dotSplitK_[d.getOperation()] = chainSk;
      }
    }
  });
}

void TilePipelineEmitter::analyzeForOpPreloadLhs(scf::ForOp forOp,
                                                 uint32_t maxPoolBudget) {
  if (ablation_.disableRegAcc)
    return;
  // Identify loop-invariant DotOp LHS matrices to preload into
  // simdgroup_matrix registers before the loop (eliminating repeated SMEM
  // staging and simdgroup_load(fa) on every iteration).
  // Scale LHS preload fragment budget inversely with loop-carried SGMM
  // accumulator register pressure to stay below Apple GPU's 128-reg cliff.
  uint32_t loopAccFrags = 0u;
  if (auto it = forAccPlans_.find(forOp.getOperation());
      it != forAccPlans_.end()) {
    for (const ForSgmmAccPlan &ap : it->second) {
      if (ap.eligible)
        loopAccFrags += ap.plan.tm * ap.plan.tn;
    }
  }
  uint32_t kMaxPreloadLhsFrags = (loopAccFrags >= 12u) ? 0u : 16u;
  if (kMaxPreloadLhsFrags == 0u)
    return;
  uint32_t usedPreloadFrags = 0u;
  SmallVector<ForPreloadLhsSpec, 2> preSpecs;
  for (Operation &op : *forOp.getBody()) {
    auto dot = mlir::dyn_cast<DotOp>(&op);
    if (!dot)
      continue;
    bool ta = false;
    if (auto a = dot->getAttrOfType<BoolAttr>("transpose_a"))
      ta = a.getValue();
    Value lhsVal = unwrapFoldedPermute(dot.getLhs(), ta);
    if (isPureInlineTensor(lhsVal))
      continue;
    Operation *lhsDef = lhsVal.getDefiningOp();
    bool isLoopInv =
        lhsDef && (!forOp->isAncestor(lhsDef) ||
                   hoistedLoadSet_.contains(lhsDef));
    if (!isLoopInv)
      continue;

    SgmmStepPlan sp = planForDot(dot, maxPoolBudget, /*aPreloaded=*/true);
    if (!sp.useSgmm || !sp.use2DSubtile || sp.mStep != sp.M ||
        sp.nStep != sp.N || sp.K < 8u || (sp.K % 8u) != 0u)
      continue;
    if (sp.splitK > 1u && sp.kStep != sp.K)
      continue;
    uint32_t kTilesPerSg = (sp.K / 8u) / sp.splitK;
    uint32_t fragCnt = sp.tm * kTilesPerSg;
    if (fragCnt == 0u || fragCnt > kMaxPreloadLhsFrags)
      continue;
    uint32_t eb = sp.mmaF16 ? 2u : 4u;
    uint32_t pad = sp.mmaF16 ? 8u : 4u;
    uint32_t aLdFull = sp.aTransInSmem ? (sp.M + pad) : (sp.K + pad);
    uint32_t aRowsFull = sp.aTransInSmem ? sp.K : sp.M;
    uint32_t aPreBytes = alignUp16U32(aRowsFull * aLdFull * eb);
    if (aPreBytes > maxPoolBudget) {
      aLdFull = sp.aTransInSmem ? sp.M : sp.K;
      aPreBytes = alignUp16U32(aRowsFull * aLdFull * eb);
      if (aPreBytes > maxPoolBudget)
        continue;
    }

    // Check if lhsVal is already scheduled for preloading in this loop.
    bool matchedExisting = false, conflictExisting = false;
    for (const ForPreloadLhsSpec &ex : preSpecs) {
      if (ex.lhsVal == lhsVal) {
        if (ex.plan.sgM == sp.sgM && ex.plan.sgN == sp.sgN &&
            ex.plan.tm == sp.tm && ex.plan.activeSg == sp.activeSg &&
            ex.plan.splitK == sp.splitK &&
            ex.plan.aTransInSmem == sp.aTransInSmem &&
            ex.plan.mmaF16 == sp.mmaF16)
          matchedExisting = true;
        else
          conflictExisting = true;
        break;
      }
    }
    if (conflictExisting)
      continue;
    if (!matchedExisting) {
      if (usedPreloadFrags + fragCnt > kMaxPreloadLhsFrags)
        continue;
      usedPreloadFrags += fragCnt;
      preSpecs.push_back(ForPreloadLhsSpec{lhsVal, sp, aLdFull, aPreBytes});
    }
    preloadLhsDotSet_.insert(dot.getOperation());
  }
  if (!preSpecs.empty())
    forPreloadLhs_[forOp.getOperation()] = std::move(preSpecs);
}

void TilePipelineEmitter::analyzeKernelStructure() {
  builtins_.tid = true;
  builtins_.lane = true;
  builtins_.sgid = true;

  // 1. Fold 2D transpose PermuteOps feeding DotOps directly into native
  // simdgroup_load(..., true).
  if (!ablation_.disableHwTrans) {
    funcOp_.walk([&](PermuteOp perm) {
      auto dims = perm.getDims();
      if (dims.size() != 2 || dims[0] != 1 || dims[1] != 0 || perm.use_empty())
        return;
      bool allDotUsers = true;
      for (Operation *user : perm->getUsers()) {
        auto dot = mlir::dyn_cast<DotOp>(user);
        if (!dot || (dot.getLhs() != perm.getResult() &&
                     dot.getRhs() != perm.getResult()) ||
            dot.getAcc() == perm.getResult()) {
          allDotUsers = false;
          break;
        }
      }
      if (allDotUsers)
        foldedPermutes_.insert(perm.getOperation());
    });
  }

  // 2. Analyze ForOp SGMM accumulators and hoisted read-only loads.
  funcOp_.walk([&](scf::ForOp forOp) {
    analyzeForOpPlans(forOp, kHardMaxSramBytes);
  });
  uint32_t rowSmemBytes = alignUp16U32(rowSmemElems_ * 4u);
  uint32_t availPoolMax =
      (rowSmemBytes < kHardMaxSramBytes) ? (kHardMaxSramBytes - rowSmemBytes)
                                         : 0u;

  // 2b. Assign intra-threadgroup split-K across under-subscribed SGMM dot
  // chains before LHS preloading so preloaded fragments split K symmetrically.
  analyzeDotSplitK(availPoolMax);

  // 2c. Preload loop-invariant DotOp LHS matrices into simdgroup registers.
  funcOp_.walk([&](scf::ForOp forOp) {
    analyzeForOpPreloadLhs(forOp, availPoolMax);
  });

  // 3. Identify single-use LoadOps directly fusable into DotOp GMEM->SMEM.
  if (!ablation_.disableVec4Stage) {
    funcOp_.walk([&](DotOp dot) {
      bool preA = preloadLhsDotSet_.contains(dot.getOperation());
      SgmmStepPlan sp = planForDot(dot, availPoolMax, preA);
      if (!sp.useSgmm)
        return;
      auto tryFuseSide = [&](Value side, bool fitsOneStep) {
        if (!fitsOneStep)
          return;
        bool dummy = false;
        Value raw = unwrapFoldedPermute(side, dummy);
        auto ld = raw.getDefiningOp<LoadOp>();
        if (!ld || hoistedLoadSet_.contains(ld.getOperation()))
          return;
        if (ld->getBlock() != dot->getBlock())
          return;
        if (!ld.getResult().hasOneUse())
          return;
        Operation *ldUser = *ld.getResult().getUsers().begin();
        if (ldUser != dot.getOperation()) {
          if (!foldedPermutes_.contains(ldUser) ||
              !ldUser->getResult(0).hasOneUse() ||
              *ldUser->getResult(0).getUsers().begin() != dot.getOperation())
            return;
        }
        if (!isPtrReadOnly(ld.getBase())) {
          for (Operation *cur = ld->getNextNode(); cur && cur != dot;
               cur = cur->getNextNode()) {
            if (mlir::isa<StoreOp, AtomicAddOp, scf::ForOp, scf::IfOp,
                          scf::WhileOp>(cur))
              return;
          }
        }
        fusedDotLoads_.insert(ld.getOperation());
      };
      if (!preA)
        tryFuseSide(dot.getLhs(), sp.mStep == sp.M && sp.kStep == sp.K);
      tryFuseSide(dot.getRhs(), sp.kStep == sp.K && sp.nStep == sp.N);
    });
  }

  // 3b. Identify single-DotOp K-reduction ForOps eligible for register-
  // prefetched ping-pong double buffering (1 barrier/iter + 100% GMEM-MMA
  // overlap).
  if (!ablation_.disableRegAcc && !ablation_.disableDoubleBuf &&
      !ablation_.disableVec4Stage) {
    funcOp_.walk([&](scf::ForOp forOp) {
      if (forOp.getNumResults() != 1)
        return;
      auto apIt = forAccPlans_.find(forOp.getOperation());
      if (apIt == forAccPlans_.end() || apIt->second.empty() ||
          !apIt->second[0].eligible || apIt->second[0].isRowScaled)
        return;
      auto stepC = mlir::tenon::resolveConstInt(forOp.getStep());
      if (!stepC || *stepC <= 0)
        return;

      DotOp singleDot;
      bool bodyOk = true;
      for (Operation &bop : *forOp.getBody()) {
        if (mlir::isa<scf::YieldOp, arith::ConstantOp>(&bop))
          continue;
        if (auto d = mlir::dyn_cast<DotOp>(&bop)) {
          if (singleDot) {
            bodyOk = false;
            break;
          }
          singleDot = d;
          continue;
        }
        if (apIt->second[0].chainOps.contains(&bop))
          continue;
        if (foldedPermutes_.contains(&bop) || fusedDotLoads_.contains(&bop))
          continue;
        if (bop.getNumResults() == 1 && !isTensorValue(bop.getResult(0)) &&
            !mlir::isa<LoadOp, StoreOp, AtomicAddOp, ReduceOp, ScanOp,
                       scf::ForOp, scf::IfOp, scf::WhileOp>(&bop))
          continue;
        if (bop.getNumResults() == 1 && isTensorValue(bop.getResult(0)) &&
            isInlineIndexCandidateOp(&bop) && !shouldMaterializeDivRem(&bop))
          continue;
        bodyOk = false;
        break;
      }
      if (!bodyOk || !singleDot ||
          preloadLhsDotSet_.contains(singleDot.getOperation()))
        return;

      bool ta = false, tb = false;
      if (auto a = singleDot->getAttrOfType<BoolAttr>("transpose_a"))
        ta = a.getValue();
      if (auto b = singleDot->getAttrOfType<BoolAttr>("transpose_b"))
        tb = b.getValue();
      Value lhsVal = unwrapFoldedPermute(singleDot.getLhs(), ta);
      Value rhsVal = unwrapFoldedPermute(singleDot.getRhs(), tb);
      auto lhsLd = lhsVal.getDefiningOp<LoadOp>();
      auto rhsLd = rhsVal.getDefiningOp<LoadOp>();
      if (!lhsLd || !rhsLd || !fusedDotLoads_.contains(lhsLd.getOperation()) ||
          !fusedDotLoads_.contains(rhsLd.getOperation()))
        return;

      SgmmStepPlan sp = planForDot(singleDot, availPoolMax, false);
      if (!sp.useSgmm || !sp.use2DSubtile || sp.mStep != sp.M ||
          sp.nStep != sp.N || sp.kStep != sp.K || sp.splitK != 1u)
        return;
      uint32_t dbCap = std::min<uint32_t>(availPoolMax, kDoubleBufSoftCapBytes);
      // Probe whether each fused operand load uses contiguous vec4 staging.
      auto probeVec4Load = [&](LoadOp ld, RowContig2DInfo &infoOut) -> bool {
        auto mTy = mlir::cast<RankedTensorType>(ld.getResult().getType());
        if ((mTy.getDimSize(1) % 4) != 0)
          return false;
        DenseMap<Value, std::string> pEnv;
        DenseSet<Value> pInline;
        for (BlockArgument arg : funcOp_.getArguments())
          pEnv[arg] = "1";
        funcOp_.walk([&](Operation *op) {
          if (op->getNumResults() != 1)
            return;
          Value r = op->getResult(0);
          if (!isTensorValue(r))
            pEnv[r] = "1";
          else if (isInlineIndexCandidateOp(op))
            pInline.insert(r);
        });
        pEnv[forOp.getInductionVar()] = "0";
        DenseMap<Value, Value> emptyRb;
        return analyzeRowContig2D(ld.getOffset(), ld.getMask(), ld.getOther(),
                                  mTy.getElementType(), pEnv, pInline, emptyRb,
                                  /*allowRowBroadcastInRowExpr=*/false, infoOut);
      };
      RowContig2DInfo lhsProbe, rhsProbe;
      bool lhsVec4 = probeVec4Load(lhsLd, lhsProbe);
      bool rhsVec4 = probeVec4Load(rhsLd, rhsProbe);

      // For FP32 2D subtile loops with non-transposed A, use K-pipelined
      // tenon_mma2_f32 (float2 SMEM loads). When B is transposed and vec4-
      // staged, transpose B on SMEM write into [K x (N + padB)], avoiding
      // hardware simdgroup_load(..., true) and shrinking B's SRAM footprint.
      uint32_t eb = sp.mmaF16 ? 2u : 4u;
      if (!sp.mmaF16 && !sp.aTransInSmem && (sp.kStep % 8u) == 0u) {
        if (sp.bTransInSmem && rhsVec4 && !ablation_.disableHwTrans) {
          uint32_t aBytes = alignUp16U32(sp.mStep * sp.aLd * eb);
          uint32_t newBLd = sp.nStep + sp.padB;
          uint32_t newBBytes = alignUp16U32(sp.kStep * newBLd * eb);
          if (aBytes + newBBytes <= dbCap) {
            sp.bTransOnWrite = true;
            sp.bTransInSmem = false;
            sp.bLd = newBLd;
            sp.abBytes = aBytes + newBBytes;
          }
        }
        if (!sp.bTransInSmem) {
          sp.useMma2 = true;
          needFragCoords_ = true;
        }
      }

      // Direct-device read-only LHS + double-buffered gather RHS: when LHS is
      // read-only RowContig2D with linear row stride and RHS is a 1-col-per-
      // thread gather, skip staging A into SRAM and use the freed budget for
      // ping-pong B buffering (1 barrier/iter).
      bool directA = false;
      if (!sp.mmaF16 && sp.useMma2 && !sp.aTransInSmem && !sp.bTransInSmem &&
          !sp.bTransOnWrite && lhsVec4 && !rhsVec4 &&
          isPtrReadOnly(lhsLd.getBase()) && lhsProbe.hasLinearRowStride &&
          lhsProbe.colStrideIsOne && tgThreads_ >= sp.nStep &&
          (tgThreads_ % sp.nStep) == 0u) {
        uint32_t sbBytes = alignUp16U32(sp.kStep * sp.bLd * eb);
        if (2u * sbBytes <= kOccupancyCliffBytes && 2u * sbBytes <= dbCap) {
          directA = true;
          sp.abBytes = sbBytes;
          // Prefer a simdgroup grid factorization with smaller tm (fewer
          // direct device reads per MMA) at the same fragment count.
          if (sp.activeSg == numSg_) {
            uint32_t m8 = sp.mStep / 8u, n8 = sp.nStep / 8u;
            uint32_t curFrags = sp.tm * sp.tn;
            for (uint32_t gm = 1u; gm <= numSg_; ++gm) {
              if ((numSg_ % gm) != 0u)
                continue;
              uint32_t gn = numSg_ / gm;
              if ((m8 % gm) != 0u || (n8 % gn) != 0u)
                continue;
              uint32_t tmC = m8 / gm, tnC = n8 / gn;
              if (tmC * tnC == curFrags && (tmC + tnC) <= (sp.tm + sp.tn) &&
                  tmC < sp.tm) {
                sp.sgM = gm;
                sp.sgN = gn;
                sp.tm = tmC;
                sp.tn = tnC;
              }
            }
          }
        }
      }

      // Ping-pong only when two buffers preserve the same concurrent TG/core
      // tier in 32 KB SRAM (never drop from 4-5 TGs/core down to 2 TGs/core!).
      uint32_t maxTgsByThr = std::max<uint32_t>(1u, 1024u / tgThreads_);
      uint32_t tgs1 = std::min(maxTgsByThr, kHardMaxSramBytes / sp.abBytes);
      uint32_t tgs2 =
          (2u * sp.abBytes <= dbCap)
              ? std::min(maxTgsByThr, kHardMaxSramBytes / (2u * sp.abBytes))
              : 0u;
      bool pingPong = directA || (tgs2 > 0u && (tgs2 == tgs1 || tgs1 == 1u));
      // For single-buffer FP32 tiles, test pad=2 on both operands when it
      // unlocks an extra concurrent TG/core below the 4-TG saturation tier
      // (avoid trading float4 SMEM stores / bank-free b_ld for 4->5 TGs/core).
      if (!directA && !pingPong && !sp.mmaF16 && sp.useMma2 &&
          !sp.aTransInSmem && !sp.bTransInSmem && (sp.kStep % 4u) == 0u &&
          (sp.nStep % 4u) == 0u && sp.padA == 4u && sp.padB == 4u) {
        uint32_t satTgs = std::min<uint32_t>(4u, maxTgsByThr);
        uint32_t curTgs = std::min(satTgs, kHardMaxSramBytes / sp.abBytes);
        uint32_t aBytes2 = alignUp16U32(sp.mStep * (sp.kStep + 2u) * eb);
        uint32_t bBytes2 = alignUp16U32(sp.kStep * (sp.nStep + 2u) * eb);
        uint32_t ab2 = aBytes2 + bBytes2;
        uint32_t tgs2Pad = std::min(satTgs, kHardMaxSramBytes / ab2);
        if (tgs2Pad > curTgs) {
          sp.padA = 2u;
          sp.padB = 2u;
          sp.aLd = sp.kStep + 2u;
          sp.bLd = sp.nStep + 2u;
          sp.abBytes = ab2;
        }
      }
      // Prefer a balanced 2D simdgroup grid (e.g. 2x2 over 1x4) at the same
      // fragment count and load/MMA ratio to reduce A-operand SRAM reads.
      if (!directA && !sp.mmaF16 && sp.useMma2 && sp.activeSg == numSg_) {
        uint32_t m8 = sp.mStep / 8u, n8 = sp.nStep / 8u;
        uint32_t curFrags = sp.tm * sp.tn;
        for (uint32_t gm = 1u; gm <= numSg_; ++gm) {
          if ((numSg_ % gm) != 0u)
            continue;
          uint32_t gn = numSg_ / gm;
          if ((m8 % gm) != 0u || (n8 % gn) != 0u)
            continue;
          uint32_t tmC = m8 / gm, tnC = n8 / gn;
          int32_t curImb = std::abs(static_cast<int32_t>(sp.sgM) -
                                    static_cast<int32_t>(sp.sgN));
          int32_t candImb =
              std::abs(static_cast<int32_t>(gm) - static_cast<int32_t>(gn));
          if (tmC * tnC == curFrags && (tmC + tnC) <= (sp.tm + sp.tn) &&
              candImb < curImb) {
            sp.sgM = gm;
            sp.sgN = gn;
            sp.tm = tmC;
            sp.tn = tnC;
          }
        }
      }
      // For single-buffer tiles still just above the 3-TG occupancy cliff,
      // drop A bank padding if doing so unlocks 3 TGs/core.
      if (!directA && !pingPong && !sp.aTransInSmem && sp.padA == 4u &&
          (sp.kStep % 4u) == 0u && sp.abBytes > kThreeTgCliffBytes) {
        uint32_t aNoPad = alignUp16U32(sp.mStep * sp.kStep * eb);
        uint32_t bRows = sp.bTransInSmem ? sp.nStep : sp.kStep;
        uint32_t bBytes = alignUp16U32(bRows * sp.bLd * eb);
        if (aNoPad + bBytes <= kThreeTgCliffBytes) {
          sp.padA = 0u;
          sp.aLd = sp.kStep;
          sp.abBytes = aNoPad + bBytes;
        }
      }
      if ((pingPong ? 2u : 1u) * sp.abBytes > dbCap)
        return;

      // Avoid register prefetch spills on high-accumulator gather loops.
      bool usePrefetch = !directA &&
                         (pingPong || (lhsVec4 && rhsVec4) ||
                          (sp.tm * sp.tn < 16u));

      // Check if ForOp result feeds only an optional 1D row-bias AddFOp and
      // optional float cast into a single StoreOp in the same block, enabling
      // a zero-SMEM direct register epilogue (eliminating cBytes from pool).
      bool directStore = false;
      LoadOp fusedBiasLd;
      SmallVector<Operation *, 3> fusedBiasChain;
      {
        Value cur = forOp.getResult(0);
        Block *parentBlk = forOp->getBlock();
        bool ok = cur.hasOneUse();
        if (ok) {
          Operation *u = *cur.getUsers().begin();
          if (auto addOp = mlir::dyn_cast<arith::AddFOp>(u);
              addOp && addOp->getBlock() == parentBlk &&
              addOp.getResult().hasOneUse()) {
            Value other = (addOp.getLhs() == cur) ? addOp.getRhs()
                                                  : addOp.getLhs();
            Value src1D;
            int64_t rDim = 0;
            if (extractRowBroadcast1D(other, src1D, rDim) &&
                rDim == static_cast<int64_t>(sp.M) && other.hasOneUse()) {
              Operation *bcOp = other.getDefiningOp();
              Operation *edOp =
                  bcOp ? bcOp->getOperand(0).getDefiningOp() : nullptr;
              bool chainSingleUse =
                  bcOp && (!edOp || edOp == src1D.getDefiningOp() ||
                           edOp->getResult(0).hasOneUse());
              if (auto bLd = src1D.getDefiningOp<LoadOp>();
                  chainSingleUse && bLd && bLd->getBlock() == parentBlk &&
                  isPtrReadOnly(bLd.getBase()) &&
                  bLd.getResult().hasOneUse() &&
                  isPureInlineTensor(bLd.getOffset()) &&
                  (!bLd.getMask() || isPureInlineTensor(bLd.getMask())) &&
                  (!bLd.getOther() || isPureInlineTensor(bLd.getOther()))) {
                fusedBiasLd = bLd;
                fusedBiasChain.push_back(bLd.getOperation());
                if (edOp && edOp != bLd.getOperation())
                  fusedBiasChain.push_back(edOp);
                fusedBiasChain.push_back(bcOp);
                cur = addOp.getResult();
              }
            }
          }
        }
        if (ok && cur.hasOneUse()) {
          Operation *u = *cur.getUsers().begin();
          if (mlir::isa<arith::TruncFOp, arith::ExtFOp>(u) &&
              u->getBlock() == parentBlk && u->getResult(0).hasOneUse()) {
            cur = u->getResult(0);
          }
        }
        if (ok && cur.hasOneUse()) {
          if (auto stOp = mlir::dyn_cast<StoreOp>(*cur.getUsers().begin());
              stOp && stOp->getBlock() == parentBlk && stOp.getValue() == cur &&
              isPureInlineTensor(stOp.getOffset()) &&
              (!stOp.getMask() || isPureInlineTensor(stOp.getMask()))) {
            directStore = true;
          }
        }
      }
      if (directStore) {
        directStoreDots_.insert(singleDot.getOperation());
        needFragCoords_ = true;
        for (Operation *bo : fusedBiasChain)
          fusedBiasLoads_.insert(bo);
      }

      uint32_t aRows = sp.aTransInSmem ? sp.kStep : sp.mStep;
      uint32_t sbOff = directA ? 0u : alignUp16U32(aRows * sp.aLd * eb);
      ForDoubleBufPlan plan{true,      0u,         singleDot, lhsVal, rhsVal,
                            sp,        sp.abBytes, sbOff,     *stepC};
      plan.pingPong = pingPong;
      plan.usePrefetch = usePrefetch;
      plan.directStore = directStore;
      plan.directA = directA;
      forDoubleBuf_[forOp.getOperation()] = plan;
    });
  }

  // 4. Compute peak time-multiplexed threadgroup pool size.
  uint32_t needPool = 0u;
  for (const auto &kv : forPreloadLhs_)
    for (const ForPreloadLhsSpec &spec : kv.second)
      needPool = std::max(needPool, spec.aPreloadBytes);
  for (const auto &kv : forDoubleBuf_)
    needPool = std::max(needPool, (kv.second.pingPong ? 2u : 1u) *
                                      kv.second.bufStrideBytes);
  funcOp_.walk([&](Operation *op) {
    if (mlir::isa<ProgramIdOp>(op))
      builtins_.gid = true;
    if (mlir::isa<NumProgramsOp>(op))
      builtins_.npg = true;

    if (auto dot = mlir::dyn_cast<DotOp>(op)) {
      sawDot_ = true;
      bool preA = preloadLhsDotSet_.contains(dot.getOperation());
      SgmmStepPlan sp = planForDot(dot, availPoolMax, preA);
      if (sp.useSgmm)
        sawSgmm_ = true;
      if (directStoreDots_.contains(dot.getOperation()))
        return;
      needPool = std::max(needPool, sp.neededBytes);
      uint32_t pairCap = (sp.abBytes > kOccupancyCliffBytes)
                             ? kSinglePassSoftCapBytes
                             : kOccupancyCliffBytes;
      if (sp.useSgmm && sp.use2DSubtile &&
          sp.abBytes + sp.cBytes <= std::min<uint32_t>(availPoolMax, pairCap)) {
        needPool = std::max(needPool, sp.abBytes + sp.cBytes);
      }
    } else if (auto red = mlir::dyn_cast<ReduceOp>(op)) {
      auto inTy = mlir::cast<RankedTensorType>(red.getInput().getType());
      TileLayout inL = layoutOf(inTy);
      bool scalarOut = !mlir::isa<RankedTensorType>(red.getResult().getType());
      if (!ablation_.disableSimdReduce && !scalarOut && red.getAxis() == 1 &&
          (inL.kind == TileLayoutKind::RowOwned2D ||
           inL.kind == TileLayoutKind::RowOwned2DHalf)) {
        // Pure in-register simdgroup/sub-warp reduction: 0 SMEM required!
        return;
      }
      int64_t E = std::max<int64_t>(1, inTy.getNumElements());
      int64_t ax = red.getAxis();
      int64_t rLen = (ax >= 0 && ax < inTy.getRank()) ? inTy.getDimSize(ax) : 1;
      int64_t mOut = E / std::max<int64_t>(1, rLen);
      if (mOut == 1) {
        needPool = std::max(needPool, alignUp16U32(numSg_ * 16u));
      } else {
        uint32_t eb = std::max<uint32_t>(4u, elemSmemBytes(inTy.getElementType()));
        uint32_t bytes = static_cast<uint32_t>(
            std::min<int64_t>(E * eb, kOccupancyCliffBytes));
        needPool = std::max(needPool, alignUp16U32(bytes));
      }
    } else if (auto sc = mlir::dyn_cast<ScanOp>(op)) {
      auto inTy = mlir::cast<RankedTensorType>(sc.getInput().getType());
      int64_t ax = sc.getAxis();
      int64_t rLen = (ax >= 0 && ax < inTy.getRank()) ? inTy.getDimSize(ax) : 1;
      uint32_t eb = std::max<uint32_t>(4u, elemSmemBytes(inTy.getElementType()));
      int64_t E = std::max<int64_t>(1, inTy.getNumElements());
      uint32_t minSliceBytes =
          alignUp16U32(static_cast<uint32_t>((rLen + numSg_) * eb));
      uint32_t fullBytes = alignUp16U32(static_cast<uint32_t>(
          std::min<int64_t>((E + numSg_) * eb, availPoolMax)));
      needPool = std::max(
          needPool,
          std::max(minSliceBytes, std::min(fullBytes, kOccupancyCliffBytes)));
    } else if (auto bc = mlir::dyn_cast<BroadcastOp>(op)) {
      if (fusedBiasLoads_.contains(op))
        return;
      Value src1D;
      int64_t dim = 0;
      TileLayout dstL = layoutOf(bc.getResult().getType());
      if (!ablation_.disableSimdReduce &&
          extractRowBroadcast1D(bc.getResult(), src1D, dim) &&
          layoutOf(src1D.getType()).kind == TileLayoutKind::RowOwned1D &&
          (dstL.kind == TileLayoutKind::RowOwned2D ||
           dstL.kind == TileLayoutKind::RowOwned2DHalf) &&
          dstL.dim0 == dim)
        return;
      if (auto rtt = mlir::dyn_cast<RankedTensorType>(bc.getInput().getType());
          rtt && rtt.hasStaticShape()) {
        uint32_t eb = elemSmemBytes(rtt.getElementType());
        int64_t rawB = rtt.getNumElements() * static_cast<int64_t>(eb);
        uint32_t capped = static_cast<uint32_t>(
            std::min<int64_t>(rawB, kOccupancyCliffBytes));
        needPool =
            std::max(needPool, alignUp16U32(std::max<uint32_t>(16u, capped)));
      }
    } else if (mlir::isa<PermuteOp, GatherOp, ConcatOp, ReshapeOp>(op)) {
      if (foldedPermutes_.contains(op))
        return;
      if (auto rsh = mlir::dyn_cast<ReshapeOp>(op)) {
        if (layoutOf(rsh.getInput().getType()) ==
            layoutOf(rsh.getResult().getType()))
          return;
      }
      for (Value opnd : op->getOperands()) {
        if (auto rtt = mlir::dyn_cast<RankedTensorType>(opnd.getType());
            rtt && rtt.hasStaticShape()) {
          uint32_t eb = elemSmemBytes(rtt.getElementType());
          int64_t rawB = rtt.getNumElements() * static_cast<int64_t>(eb);
          uint32_t capped = static_cast<uint32_t>(
              std::min<int64_t>(rawB, kOccupancyCliffBytes));
          needPool =
              std::max(needPool, alignUp16U32(std::max<uint32_t>(16u, capped)));
        }
      }
    }
  });

  poolBytes_ = std::min<uint32_t>(alignUp16U32(needPool), availPoolMax);
}

void TilePipelineEmitter::declTileVar(Type valTy, const std::string &name) {
  TileLayout tl = layoutOf(valTy);
  if (tl.kind == TileLayoutKind::Scalar) {
    std::string sTy = mlirElemTypeToMsl(valTy);
    b_.line(sTy + " " + name + " = " + sTy + "(0);");
    return;
  }
  std::string eTy = mlirElemTypeToMsl(getElementTypeOrSelf(valTy));
  b_.line(eTy + " " + name + "[" + std::to_string(tl.qCnt) + "];");
}

void TilePipelineEmitter::emitLayoutLoop(
    Type ty, const std::function<bool(const LayoutElemCtx &)> &body) {
  TileLayout tl = layoutOf(ty);
  auto shape = getTensorShape(ty);

  if (tl.kind == TileLayoutKind::RowOwned1D) {
    std::string irV = freshVar("ir");
    if (tl.rowsPerSg <= 16)
      b_.line("#pragma unroll");
    b_.line("for (uint " + irV + " = 0u; " + irV + " < " +
            std::to_string(tl.rowsPerSg) + "u; ++" + irV + ") {");
    b_.indent();
    std::string idxV = freshVar("idx");
    b_.line("const uint " + idxV + " = tenon_sgid + " + irV + " * " +
            std::to_string(numSg_) + "u;");
    LayoutElemCtx ctx;
    ctx.qExpr = irV;
    ctx.irExpr = irV;
    ctx.linExpr = idxV;
    ctx.layoutKind = TileLayoutKind::RowOwned1D;
    if (shape.size() == 1)
      ctx.coords = {"int(" + idxV + ")"};
    else if (shape.size() == 2 && shape[1] == 1)
      ctx.coords = {"int(" + idxV + ")", "0"};
    else
      ctx.coords = {"0", "int(" + idxV + ")"};
    body(ctx);
    b_.dedent();
    b_.line("}");
    return;
  }

  if (tl.kind == TileLayoutKind::RowOwned2D) {
    std::string irV = freshVar("ir");
    if (tl.rowsPerSg <= 16)
      b_.line("#pragma unroll");
    b_.line("for (uint " + irV + " = 0u; " + irV + " < " +
            std::to_string(tl.rowsPerSg) + "u; ++" + irV + ") {");
    b_.indent();
    std::string rowV = freshVar("row");
    b_.line("const uint " + rowV + " = tenon_sgid + " + irV + " * " +
            std::to_string(numSg_) + "u;");
    std::string icV = freshVar("ic");
    if (tl.colsPerLane <= 16)
      b_.line("#pragma unroll");
    b_.line("for (uint " + icV + " = 0u; " + icV + " < " +
            std::to_string(tl.colsPerLane) + "u; ++" + icV + ") {");
    b_.indent();
    std::string colV = freshVar("col");
    if (tl.vecC == 1) {
      b_.line("const uint " + colV + " = tenon_lane + " + icV + " * 32u;");
    } else if (tl.colsPerLane == tl.vecC) {
      b_.line("const uint " + colV + " = tenon_lane * " +
              std::to_string(tl.vecC) + "u + " + icV + ";");
    } else {
      b_.line("const uint " + colV + " = (" + icV + " / " +
              std::to_string(tl.vecC) + "u) * " +
              std::to_string(32 * tl.vecC) + "u + tenon_lane * " +
              std::to_string(tl.vecC) + "u + (" + icV + " % " +
              std::to_string(tl.vecC) + "u);");
    }
    LayoutElemCtx ctx;
    ctx.qExpr = (tl.colsPerLane == 1)
                    ? irV
                    : ("(" + irV + " * " + std::to_string(tl.colsPerLane) +
                       "u + " + icV + ")");
    ctx.irExpr = irV;
    ctx.linExpr = "(" + rowV + " * " + std::to_string(tl.dim1) + "u + " +
                  colV + ")";
    ctx.coords = {"int(" + rowV + ")", "int(" + colV + ")"};
    ctx.layoutKind = TileLayoutKind::RowOwned2D;
    body(ctx);
    b_.dedent();
    b_.line("}");
    b_.dedent();
    b_.line("}");
    return;
  }

  if (tl.kind == TileLayoutKind::RowOwned2DHalf) {
    std::string qV = freshVar("qh");
    if (tl.rowsPerHalf <= 16)
      b_.line("#pragma unroll");
    b_.line("for (uint " + qV + " = 0u; " + qV + " < " +
            std::to_string(tl.rowsPerHalf) + "u; ++" + qV + ") {");
    b_.indent();
    std::string rowV = freshVar("row");
    std::string colV = freshVar("col");
    b_.line("const uint " + rowV + " = tenon_sgid + (" + qV +
            " * 2u + (tenon_lane >> 4u)) * " + std::to_string(numSg_) + "u;");
    b_.line("const uint " + colV + " = (tenon_lane & 15u);");
    LayoutElemCtx ctx;
    ctx.qExpr = qV;
    ctx.irExpr = "(" + qV + " * 2u + (tenon_lane >> 4u))";
    ctx.linExpr = "(" + rowV + " * 16u + " + colV + ")";
    ctx.coords = {"int(" + rowV + ")", "int(" + colV + ")"};
    ctx.layoutKind = TileLayoutKind::RowOwned2DHalf;
    body(ctx);
    b_.dedent();
    b_.line("}");
    return;
  }

  // FlatLinear
  int64_t numElems = getTensorNumElements(ty);
  bool exact = (numElems == tl.qCnt * static_cast<int64_t>(tgThreads_));
  std::string qV = freshVar("q");
  if (tl.qCnt <= 64)
    b_.line("#pragma unroll");
  b_.line("for (uint " + qV + " = 0u; " + qV + " < " +
          std::to_string(tl.qCnt) + "u; ++" + qV + ") {");
  b_.indent();
  std::string linV = freshVar("lin");
  b_.line("const uint " + linV + " = tenon_tid + " + qV + " * " +
          std::to_string(tgThreads_) + "u;");
  if (!exact) {
    b_.line("if (" + linV + " < " + std::to_string(numElems) + "u) {");
    b_.indent();
  }
  LayoutElemCtx ctx;
  ctx.qExpr = qV;
  ctx.linExpr = linV;
  ctx.coords = decomposeFlatIndex(linV, shape);
  ctx.layoutKind = TileLayoutKind::FlatLinear;
  body(ctx);
  if (!exact) {
    b_.dedent();
    b_.line("}");
  }
  b_.dedent();
  b_.line("}");
}

std::string TilePipelineEmitter::evalRow1DInCtx(Value src1D, const LayoutElemCtx &ctx,
                           const DenseMap<Value, std::string> &env,
                           bool &ok) {
  std::string sv = env.lookup(src1D);
  if (ctx.layoutKind == TileLayoutKind::RowOwned2D)
    return sv + "[" + ctx.irExpr + "]";
  if (ctx.layoutKind == TileLayoutKind::RowOwned2DHalf) {
    return "(((tenon_lane & 16u) == 0u) ? " + sv + "[" + ctx.qExpr +
           " * 2u] : " + sv + "[" + ctx.qExpr + " * 2u + 1u])";
  }
  ok = false;
  error_ = "rowBroadcastSrc evaluated outside RowOwned2D context";
  return "0";
}

std::string TilePipelineEmitter::evalValueInCtx(Value v, ArrayRef<std::string> coords,
                           const LayoutElemCtx &ctx, bool rowMatchesLayout,
                           const DenseMap<Value, std::string> &env,
                           const DenseSet<Value> &inlineVals,
                           const DenseMap<Value, Value> &rowBroadcastSrc,
                           bool &ok) {
  if (!isTensorValue(v))
    return env.lookup(v);
  if (auto rbit = rowBroadcastSrc.find(v); rbit != rowBroadcastSrc.end()) {
    if (rowMatchesLayout)
      return evalRow1DInCtx(rbit->second, ctx, env, ok);
    ok = false;
    error_ = "cannot evaluate rowBroadcastSrc across layout remap";
    return "0";
  }
  if (!inlineVals.contains(v))
    return env.lookup(v) + "[" + ctx.qExpr + "]";

  Operation *def = v.getDefiningOp();
  if (!def) {
    ok = false;
    error_ = "missing defining op for inline tensor value";
    return "0";
  }
  if (auto cst = mlir::dyn_cast<arith::ConstantOp>(def))
    return formatConstantAttr(cst.getValue(), cst.getType(), 1);
  if (auto ar = mlir::dyn_cast<ArangeOp>(def)) {
    std::string ty = mlirElemTypeToMsl(ar.getType());
    std::string idx = coords.empty() ? "0" : coords[0];
    if (ar.getStart() != 0)
      return "(" + formatIntLiteral(ar.getStart(), ar.getType()) + " + " +
             ty + "(" + idx + "))";
    return ty + "(" + idx + ")";
  }
  if (auto sp = mlir::dyn_cast<SplatOp>(def))
    return evalValueInCtx(sp.getInput(), {}, ctx, false, env, inlineVals,
                          rowBroadcastSrc, ok);
  if (auto ed = mlir::dyn_cast<ExpandDimsOp>(def)) {
    int64_t ax = ed.getAxis();
    SmallVector<std::string, 4> subCoords;
    for (size_t i = 0; i < coords.size(); ++i)
      if (static_cast<int64_t>(i) != ax)
        subCoords.push_back(coords[i]);
    return evalValueInCtx(ed.getInput(), subCoords, ctx,
                          rowMatchesLayout && (ax == 1), env, inlineVals,
                          rowBroadcastSrc, ok);
  }
  if (auto bc = mlir::dyn_cast<BroadcastOp>(def)) {
    auto inShape = getTensorShape(bc.getInput().getType());
    SmallVector<std::string, 4> inCoords;
    size_t rankDiff =
        coords.size() >= inShape.size() ? (coords.size() - inShape.size()) : 0;
    for (size_t i = 0; i < inShape.size(); ++i)
      inCoords.push_back(inShape[i] == 1 ? "0" : coords[i + rankDiff]);
    bool keepRow = rowMatchesLayout && inShape.size() == 2 && inShape[0] > 1;
    return evalValueInCtx(bc.getInput(), inCoords, ctx, keepRow, env,
                          inlineVals, rowBroadcastSrc, ok);
  }
  if (auto perm = mlir::dyn_cast<PermuteOp>(def)) {
    auto dims = perm.getDims();
    SmallVector<std::string, 4> inCoords(dims.size(), "0");
    for (size_t outAx = 0; outAx < dims.size() && outAx < coords.size();
         ++outAx) {
      int64_t inAx = dims[outAx];
      if (inAx >= 0 && static_cast<size_t>(inAx) < inCoords.size())
        inCoords[static_cast<size_t>(inAx)] = coords[outAx];
    }
    return evalValueInCtx(perm.getInput(), inCoords, ctx, false, env,
                          inlineVals, rowBroadcastSrc, ok);
  }
  if (auto rsh = mlir::dyn_cast<ReshapeOp>(def)) {
    auto outShape = getTensorShape(rsh.getResult().getType());
    auto inShape = getTensorShape(rsh.getInput().getType());
    std::string flat = composeFlatIndex(coords, outShape);
    auto inCoords = decomposeFlatIndex(flat, inShape);
    return evalValueInCtx(rsh.getInput(), inCoords, ctx, false, env,
                          inlineVals, rowBroadcastSrc, ok);
  }

  SmallVector<std::string, 4> opStrs;
  for (Value opnd : def->getOperands()) {
    opStrs.push_back(evalValueInCtx(opnd, coords, ctx, rowMatchesLayout, env,
                                    inlineVals, rowBroadcastSrc, ok));
    if (!ok)
      return "0";
  }
  auto exprOpt =
      emitArithOrMathExprFromStrings(def, opStrs, 1, b_, error_, fastMath_);
  if (!exprOpt) {
    ok = false;
    return "0";
  }
  return *exprOpt;
}

// Analyze whether a 2D offset & mask are row-contiguous along dim-1 so we
// can emit packed_float4/packed_half4 (or vec2) vectorized memory accesses.
bool TilePipelineEmitter::analyzeRowContig2D(Value offsetVal, Value maskVal, Value otherVal,
                        Type elemTy, const DenseMap<Value, std::string> &env,
                        const DenseSet<Value> &inlineVals,
                        const DenseMap<Value, Value> &rowBroadcastSrc,
                        bool allowRowBroadcastInRowExpr,
                        RowContig2DInfo &out) {
  if (!elemTy.isF32() && !elemTy.isF16())
    return false;
  auto offTy = mlir::dyn_cast<RankedTensorType>(offsetVal.getType());
  if (!offTy || !offTy.hasStaticShape() || offTy.getRank() != 2)
    return false;
  int64_t C = offTy.getDimSize(1);
  if (C < 2 || (C % 2) != 0)
    return false;

  // Check `other` is col-invariant scalar if provided.
  std::string eTy = mlirElemTypeToMsl(elemTy);
  Value othCur = otherVal;
  while (othCur) {
    if (auto bc = othCur.getDefiningOp<BroadcastOp>()) {
      othCur = bc.getInput();
    } else if (auto ed = othCur.getDefiningOp<ExpandDimsOp>()) {
      othCur = ed.getInput();
    } else {
      break;
    }
  }
  if (!othCur) {
    out.otherExpr = eTy + "(0)";
  } else if (!isTensorValue(othCur)) {
    out.otherExpr = eTy + "(" + env.lookup(othCur) + ")";
  } else if (auto sp = othCur.getDefiningOp<SplatOp>()) {
    out.otherExpr = eTy + "(" + env.lookup(sp.getInput()) + ")";
  } else if (auto cst = othCur.getDefiningOp<arith::ConstantOp>()) {
    out.otherExpr =
        eTy + "(" + formatConstantAttr(cst.getValue(), cst.getType(), 1) + ")";
  } else {
    return false;
  }

  using RowExprFn =
      std::function<std::string(const std::string &, const std::string &)>;

  struct Affine2 {
    bool ok = false;
    bool hasCol = false;
    bool hasRow = false;
    bool isColInvScalar = false;
    bool linearRow = true;
    int64_t colConst = 0;
    std::string colStride;
    bool colStrideIsOne = false;
    std::string rowStride;
    std::optional<int64_t> rowStrideConst;
    RowExprFn rowFn;
  };

  auto mkZeroRow = []() -> RowExprFn {
    return [](const std::string &, const std::string &) {
      return std::string("0");
    };
  };

  std::function<Affine2(Value, int, int)> decomp =
      [&](Value v, int activeAxis, int depth) -> Affine2 {
    Affine2 r;
    if (!v || depth > 20)
      return r;
    if (!isTensorValue(v)) {
      std::string s = env.lookup(v);
      r.ok = true;
      r.isColInvScalar = true;
      r.rowFn = [s](const std::string &, const std::string &) { return s; };
      return r;
    }
    if (auto rbit = rowBroadcastSrc.find(v); rbit != rowBroadcastSrc.end()) {
      if (!allowRowBroadcastInRowExpr)
        return r;
      std::string sv = env.lookup(rbit->second);
      r.ok = true;
      r.hasRow = true;
      r.linearRow = false;
      r.rowFn = [sv](const std::string &, const std::string &irExpr) {
        return sv + "[" + irExpr + "]";
      };
      return r;
    }
    if (!inlineVals.contains(v))
      return r;

    Operation *def = v.getDefiningOp();
    if (!def)
      return r;
    if (auto cst = mlir::dyn_cast<arith::ConstantOp>(def)) {
      std::string s = formatConstantAttr(cst.getValue(), cst.getType(), 1);
      r.ok = true;
      r.isColInvScalar = true;
      r.rowFn = [s](const std::string &, const std::string &) { return s; };
      return r;
    }
    if (auto sp = mlir::dyn_cast<SplatOp>(def)) {
      return decomp(sp.getInput(), -1, depth + 1);
    }
    if (auto ar = mlir::dyn_cast<ArangeOp>(def)) {
      std::string tyStr = mlirElemTypeToMsl(ar.getType());
      int64_t st = ar.getStart();
      if (activeAxis == 1) {
        r.ok = true;
        r.hasCol = true;
        r.colConst = st;
        r.colStride = "1";
        r.colStrideIsOne = true;
        r.rowFn = mkZeroRow();
        return r;
      }
      if (activeAxis == 0) {
        r.ok = true;
        r.hasRow = true;
        r.linearRow = true;
        r.rowStride = "1";
        r.rowStrideConst = 1;
        r.rowFn = [st, tyStr, arTy = ar.getType()](const std::string &rowE,
                                                   const std::string &) {
          if (st != 0)
            return "(" + formatIntLiteral(st, arTy) + " + " + tyStr + "(" +
                   rowE + "))";
          return tyStr + "(" + rowE + ")";
        };
        return r;
      }
      return r;
    }
    if (auto ed = mlir::dyn_cast<ExpandDimsOp>(def)) {
      int nextAx = (ed.getAxis() == 1) ? 0 : 1;
      return decomp(ed.getInput(), nextAx, depth + 1);
    }
    if (auto bc = mlir::dyn_cast<BroadcastOp>(def)) {
      return decomp(bc.getInput(), activeAxis, depth + 1);
    }
    if (mlir::isa<arith::ExtSIOp, arith::ExtUIOp, arith::IndexCastOp>(def)) {
      Affine2 inner = decomp(def->getOperand(0), activeAxis, depth + 1);
      if (!inner.ok)
        return r;
      std::string dstTy = mlirElemTypeToMsl(def->getResult(0).getType());
      auto origFn = inner.rowFn;
      inner.rowFn = [origFn, dstTy](const std::string &rowE,
                                    const std::string &irE) {
        return dstTy + "(" + origFn(rowE, irE) + ")";
      };
      if (inner.hasCol && !inner.colStrideIsOne)
        inner.colStride = dstTy + "(" + inner.colStride + ")";
      if (inner.hasRow && inner.linearRow && !inner.rowStride.empty() &&
          inner.rowStride != "1")
        inner.rowStride = dstTy + "(" + inner.rowStride + ")";
      return inner;
    }
    if (auto add = mlir::dyn_cast<arith::AddIOp>(def)) {
      Affine2 a = decomp(add.getLhs(), activeAxis, depth + 1);
      Affine2 b = decomp(add.getRhs(), activeAxis, depth + 1);
      if (!a.ok || !b.ok || (a.hasCol && b.hasCol))
        return r;
      r.ok = true;
      r.hasRow = a.hasRow || b.hasRow;
      r.isColInvScalar = a.isColInvScalar && b.isColInvScalar;
      if (a.hasRow && b.hasRow) {
        r.linearRow = false;
      } else if (a.hasRow) {
        r.linearRow = a.linearRow;
        r.rowStride = a.rowStride;
        r.rowStrideConst = a.rowStrideConst;
      } else if (b.hasRow) {
        r.linearRow = b.linearRow;
        r.rowStride = b.rowStride;
        r.rowStrideConst = b.rowStrideConst;
      }
      r.rowFn = [fa = a.rowFn, fb = b.rowFn](const std::string &rowE,
                                             const std::string &irE) {
        std::string sa = fa(rowE, irE), sb = fb(rowE, irE);
        if (sa == "0")
          return sb;
        if (sb == "0")
          return sa;
        return "(" + sa + " + " + sb + ")";
      };
      if (a.hasCol) {
        r.hasCol = true;
        r.colConst = a.colConst;
        r.colStride = a.colStride;
        r.colStrideIsOne = a.colStrideIsOne;
      } else if (b.hasCol) {
        r.hasCol = true;
        r.colConst = b.colConst;
        r.colStride = b.colStride;
        r.colStrideIsOne = b.colStrideIsOne;
      }
      return r;
    }
    if (auto sub = mlir::dyn_cast<arith::SubIOp>(def)) {
      Affine2 a = decomp(sub.getLhs(), activeAxis, depth + 1);
      Affine2 b = decomp(sub.getRhs(), activeAxis, depth + 1);
      if (!a.ok || !b.ok || b.hasCol)
        return r;
      r.ok = true;
      r.hasRow = a.hasRow || b.hasRow;
      r.isColInvScalar = a.isColInvScalar && b.isColInvScalar;
      if (b.hasRow) {
        r.linearRow = false;
      } else if (a.hasRow) {
        r.linearRow = a.linearRow;
        r.rowStride = a.rowStride;
        r.rowStrideConst = a.rowStrideConst;
      }
      r.hasCol = a.hasCol;
      r.colConst = a.colConst;
      r.colStride = a.colStride;
      r.colStrideIsOne = a.colStrideIsOne;
      r.rowFn = [fa = a.rowFn, fb = b.rowFn](const std::string &rowE,
                                             const std::string &irE) {
        return "(" + fa(rowE, irE) + " - " + fb(rowE, irE) + ")";
      };
      return r;
    }
    if (auto mul = mlir::dyn_cast<arith::MulIOp>(def)) {
      Affine2 a = decomp(mul.getLhs(), activeAxis, depth + 1);
      Affine2 b = decomp(mul.getRhs(), activeAxis, depth + 1);
      if (!a.ok || !b.ok || (a.hasCol && b.hasCol))
        return r;
      if (!a.hasCol && !b.hasCol) {
        r.ok = true;
        r.hasRow = a.hasRow || b.hasRow;
        r.isColInvScalar = a.isColInvScalar && b.isColInvScalar;
        if (a.hasRow && b.hasRow) {
          r.linearRow = false;
        } else if (a.hasRow && b.isColInvScalar) {
          std::string scStr = b.rowFn("0", "0");
          Value scVal = mul.getRhs();
          auto scConst = mlir::tenon::resolveConstInt(scVal);
          if (auto sp = scVal.getDefiningOp<SplatOp>())
            scConst = mlir::tenon::resolveConstInt(sp.getInput());
          r.linearRow = a.linearRow;
          r.rowStride = (a.rowStride == "1")
                            ? scStr
                            : ("(" + a.rowStride + " * " + scStr + ")");
          if (a.rowStrideConst && scConst)
            r.rowStrideConst = (*a.rowStrideConst) * (*scConst);
        } else if (b.hasRow && a.isColInvScalar) {
          std::string scStr = a.rowFn("0", "0");
          Value scVal = mul.getLhs();
          auto scConst = mlir::tenon::resolveConstInt(scVal);
          if (auto sp = scVal.getDefiningOp<SplatOp>())
            scConst = mlir::tenon::resolveConstInt(sp.getInput());
          r.linearRow = b.linearRow;
          r.rowStride = (b.rowStride == "1")
                            ? scStr
                            : ("(" + b.rowStride + " * " + scStr + ")");
          if (b.rowStrideConst && scConst)
            r.rowStrideConst = (*b.rowStrideConst) * (*scConst);
        } else if (r.hasRow) {
          r.linearRow = false;
        }
        r.rowFn = [fa = a.rowFn, fb = b.rowFn](const std::string &rowE,
                                               const std::string &irE) {
          return "(" + fa(rowE, irE) + " * " + fb(rowE, irE) + ")";
        };
        return r;
      }
      Affine2 &colSide = a.hasCol ? a : b;
      Affine2 &scSide = a.hasCol ? b : a;
      Value scVal = a.hasCol ? mul.getRhs() : mul.getLhs();
      if (!scSide.isColInvScalar)
        return r;
      std::string scStr = scSide.rowFn("0", "0");
      auto scConst = mlir::tenon::resolveConstInt(scVal);
      if (auto sp = scVal.getDefiningOp<SplatOp>())
        scConst = mlir::tenon::resolveConstInt(sp.getInput());
      r.ok = true;
      r.hasCol = true;
      r.hasRow = colSide.hasRow;
      r.linearRow = colSide.linearRow;
      if (colSide.hasRow && colSide.linearRow && !colSide.rowStride.empty()) {
        r.rowStride = (colSide.rowStride == "1")
                          ? scStr
                          : ("(" + colSide.rowStride + " * " + scStr + ")");
        if (colSide.rowStrideConst && scConst)
          r.rowStrideConst = (*colSide.rowStrideConst) * (*scConst);
      }
      r.colConst = colSide.colConst;
      if (colSide.colStrideIsOne) {
        r.colStride = scStr;
        r.colStrideIsOne = (scConst && *scConst == 1);
      } else {
        r.colStride = "(" + colSide.colStride + " * " + scStr + ")";
        r.colStrideIsOne = false;
      }
      r.rowFn = [fc = colSide.rowFn, scStr](const std::string &rowE,
                                            const std::string &irE) {
        std::string s = fc(rowE, irE);
        return (s == "0") ? std::string("0") : ("(" + s + " * " + scStr + ")");
      };
      return r;
    }
    return r;
  };

  Affine2 offA = decomp(offsetVal, -1, 0);
  if (!offA.ok || !offA.hasCol)
    return false;

  // Decompose mask into rowMask(row, ir) && colUpperBounds.
  SmallVector<RowExprFn, 4> rowMasks;
  SmallVector<ColUpperBound, 2> colBounds;
  bool rowMaskConvex = true;
  std::function<bool(Value, int, int)> parseMask =
      [&](Value m, int maskAxis, int depth) -> bool {
    if (!m)
      return true;
    if (depth > 16)
      return false;
    if (!isTensorValue(m)) {
      std::string s = env.lookup(m);
      rowMasks.push_back(
          [s](const std::string &, const std::string &) { return s; });
      return true;
    }
    if (auto rbit = rowBroadcastSrc.find(m); rbit != rowBroadcastSrc.end()) {
      if (!allowRowBroadcastInRowExpr)
        return false;
      rowMaskConvex = false;
      std::string sv = env.lookup(rbit->second);
      rowMasks.push_back([sv](const std::string &, const std::string &irE) {
        return sv + "[" + irE + "]";
      });
      return true;
    }
    if (!inlineVals.contains(m))
      return false;
    Operation *def = m.getDefiningOp();
    if (!def)
      return false;
    if (auto sp = mlir::dyn_cast<SplatOp>(def))
      return parseMask(sp.getInput(), -1, depth + 1);
    if (auto bc = mlir::dyn_cast<BroadcastOp>(def))
      return parseMask(bc.getInput(), maskAxis, depth + 1);
    if (auto ed = mlir::dyn_cast<ExpandDimsOp>(def)) {
      int nextAx = (ed.getAxis() == 1) ? 0 : 1;
      return parseMask(ed.getInput(), nextAx, depth + 1);
    }
    if (auto andOp = mlir::dyn_cast<arith::AndIOp>(def))
      return parseMask(andOp.getLhs(), maskAxis, depth + 1) &&
             parseMask(andOp.getRhs(), maskAxis, depth + 1);
    if (auto cmp = mlir::dyn_cast<arith::CmpIOp>(def)) {
      auto pred = cmp.getPredicate();
      Affine2 l = decomp(cmp.getLhs(), maskAxis, 0);
      Affine2 r = decomp(cmp.getRhs(), maskAxis, 0);
      if (!l.ok || !r.ok)
        return false;
      if (!l.hasCol && !r.hasCol) {
        if (pred == arith::CmpIPredicate::eq ||
            pred == arith::CmpIPredicate::ne)
          rowMaskConvex = false;
        rowMasks.push_back([pred, fl = l.rowFn, fr = r.rowFn,
                            lhsTy = cmp.getLhs().getType()](
                               const std::string &rowE,
                               const std::string &irE) {
          std::string a = fl(rowE, irE), b = fr(rowE, irE);
          switch (pred) {
          case arith::CmpIPredicate::slt:
            return "(" + a + " < " + b + ")";
          case arith::CmpIPredicate::sle:
            return "(" + a + " <= " + b + ")";
          case arith::CmpIPredicate::sgt:
            return "(" + a + " > " + b + ")";
          case arith::CmpIPredicate::sge:
            return "(" + a + " >= " + b + ")";
          case arith::CmpIPredicate::eq:
            return "(" + a + " == " + b + ")";
          case arith::CmpIPredicate::ne:
            return "(" + a + " != " + b + ")";
          default: {
            std::string uTy = mlirUnsignedTypeToMsl(lhsTy, 1);
            if (pred == arith::CmpIPredicate::ult)
              return "(" + uTy + "(" + a + ") < " + uTy + "(" + b + "))";
            if (pred == arith::CmpIPredicate::ule)
              return "(" + uTy + "(" + a + ") <= " + uTy + "(" + b + "))";
            if (pred == arith::CmpIPredicate::ugt)
              return "(" + uTy + "(" + a + ") > " + uTy + "(" + b + "))";
            return "(" + uTy + "(" + a + ") >= " + uTy + "(" + b + "))";
          }
          }
        });
        return true;
      }
      if (l.hasCol && !l.hasRow && l.colStrideIsOne && r.isColInvScalar &&
          (pred == arith::CmpIPredicate::slt ||
           pred == arith::CmpIPredicate::sle)) {
        std::string baseE = l.rowFn("0", "0");
        colBounds.push_back(ColUpperBound{
            l.colConst, baseE == "0" ? "" : baseE, r.rowFn("0", "0"),
            pred == arith::CmpIPredicate::sle});
        return true;
      }
      if (r.hasCol && !r.hasRow && r.colStrideIsOne && l.isColInvScalar &&
          (pred == arith::CmpIPredicate::sgt ||
           pred == arith::CmpIPredicate::sge)) {
        std::string baseE = r.rowFn("0", "0");
        colBounds.push_back(ColUpperBound{
            r.colConst, baseE == "0" ? "" : baseE, l.rowFn("0", "0"),
            pred == arith::CmpIPredicate::sge});
        return true;
      }
    }
    return false;
  };

  if (maskVal && !parseMask(maskVal, -1, 0))
    return false;

  out.ok = true;
  out.colStrideExpr = offA.colStride;
  out.colStrideIsOne = offA.colStrideIsOne;
  out.colConst = offA.colConst;
  out.hasLinearRowStride =
      offA.linearRow && offA.hasRow && !offA.rowStride.empty();
  out.rowStrideExpr = offA.rowStride;
  out.rowStrideConst = offA.rowStrideConst;
  out.colBounds = std::move(colBounds);
  out.rowBaseFn = offA.rowFn;
  out.hasRowMask = !rowMasks.empty();
  out.rowMaskConvex = rowMaskConvex;
  if (rowMasks.empty()) {
    out.rowMaskFn = [](const std::string &, const std::string &) {
      return std::string("true");
    };
  } else {
    out.rowMaskFn = [rowMasks](const std::string &rowE,
                               const std::string &irE) {
      std::string res = rowMasks[0](rowE, irE);
      for (size_t i = 1; i < rowMasks.size(); ++i)
        res = "(" + res + " && " + rowMasks[i](rowE, irE) + ")";
      return res;
    };
  }
  return true;
}

std::string TilePipelineEmitter::buildColVecGuard(const RowContig2DInfo &ci,
                                    const std::string &colBaseExpr,
                                    int64_t W) {
  std::string cond;
  for (const ColUpperBound &ub : ci.colBounds) {
    std::string endC =
        ub.colBaseExpr.empty()
            ? ("(int(" + colBaseExpr + ") + " +
               std::to_string(ub.colConst + W - 1) + ")")
            : ("((" + ub.colBaseExpr + ") + int(" + colBaseExpr + ") + " +
               std::to_string(ub.colConst + W - 1) + ")");
    std::string c =
        "(" + endC + (ub.inclusive ? " <= " : " < ") + ub.boundExpr + ")";
    cond = cond.empty() ? c : ("(" + cond + " && " + c + ")");
  }
  return cond;
}

std::string TilePipelineEmitter::buildColElemGuard(const RowContig2DInfo &ci,
                                     const std::string &colExpr) {
  std::string cond;
  for (const ColUpperBound &ub : ci.colBounds) {
    std::string curC;
    if (ub.colBaseExpr.empty()) {
      curC = (ub.colConst == 0)
                 ? ("int(" + colExpr + ")")
                 : ("(int(" + colExpr + ") + " + std::to_string(ub.colConst) +
                    ")");
    } else {
      curC = (ub.colConst == 0)
                 ? ("((" + ub.colBaseExpr + ") + int(" + colExpr + "))")
                 : ("((" + ub.colBaseExpr + ") + int(" + colExpr + ") + " +
                    std::to_string(ub.colConst) + ")");
    }
    std::string c =
        "(" + curC + (ub.inclusive ? " <= " : " < ") + ub.boundExpr + ")";
    cond = cond.empty() ? c : ("(" + cond + " && " + c + ")");
  }
  return cond;
}

void TilePipelineEmitter::emitWriteTileToSmem(Type srcTy, const std::string &srcVar,
                         const std::string &smemPtr, int64_t c0, int64_t cEnd,
                         bool multiPass) {
  Type elemTy = getElementTypeOrSelf(srcTy);
  bool isBool = elemTy.isInteger(1);
  std::string sTy = elemSmemMslType(elemTy);
  TileLayout tl = layoutOf(srcTy);
  if (tl.kind == TileLayoutKind::RowOwned1D) {
    b_.line("if (tenon_lane == 0u) {");
    b_.indent();
  }
  emitLayoutLoop(srcTy, [&](const LayoutElemCtx &ctx) {
    std::string valE =
        isBool ? ("uchar(" + srcVar + "[" + ctx.qExpr + "] ? 1u : 0u)")
               : (sTy + "(" + srcVar + "[" + ctx.qExpr + "])");
    if (!multiPass) {
      b_.line(smemPtr + "[" + ctx.linExpr + "] = " + valE + ";");
    } else {
      b_.line("if (" + ctx.linExpr + " >= " + std::to_string(c0) + "u && " +
              ctx.linExpr + " < " + std::to_string(cEnd) + "u) " + smemPtr +
              "[" + ctx.linExpr + " - " + std::to_string(c0) + "u] = " +
              valE + ";");
    }
    return true;
  });
  if (tl.kind == TileLayoutKind::RowOwned1D) {
    b_.dedent();
    b_.line("}");
  }
}

void TilePipelineEmitter::emitSmemRemap(
    Type srcTy, const std::string &srcVar, Type dstTy,
    const std::string &dstVar,
    const std::function<std::string(const LayoutElemCtx &)> &srcFlatFn) {
  ensureTileSmemFree();
  invalidateTileSmemCache();
  Type elemTy = getElementTypeOrSelf(dstTy);
  std::string sTy = elemSmemMslType(elemTy);
  std::string eTy = mlirElemTypeToMsl(elemTy);
  bool isBool = elemTy.isInteger(1);
  uint32_t eb = elemSmemBytes(elemTy);
  int64_t eIn = getTensorNumElements(srcTy);
  int64_t maxChunk =
      std::max<int64_t>(1, static_cast<int64_t>(poolBytes_ / eb));
  int64_t chunk = std::min<int64_t>(eIn, maxChunk);
  bool multiPass = (chunk < eIn);
  std::string smemPtr = freshVar("sm");

  if (multiPass) {
    TileLayout dstL = layoutOf(dstTy);
    b_.line("#pragma unroll");
    b_.line("for (uint q = 0u; q < " + std::to_string(dstL.qCnt) + "u; ++q) " +
            dstVar + "[q] = " + eTy + "(0);");
  }

  b_.line("{");
  b_.indent();
  b_.line("threadgroup " + sTy + "* " + smemPtr +
          " = reinterpret_cast<threadgroup " + sTy + "*>(tenon_tile_smem);");
  for (int64_t c0 = 0; c0 < eIn; c0 += chunk) {
    int64_t cEnd = std::min<int64_t>(eIn, c0 + chunk);
    emitWriteTileToSmem(srcTy, srcVar, smemPtr, c0, cEnd, multiPass);
    emitBarrier();

    emitLayoutLoop(dstTy, [&](const LayoutElemCtx &ctx) {
      std::string sl = srcFlatFn(ctx);
      auto rdExpr = [&](const std::string &idx) -> std::string {
        if (isBool)
          return "(" + smemPtr + "[" + idx + "] != 0u)";
        return eTy + "(" + smemPtr + "[" + idx + "])";
      };
      if (!multiPass) {
        b_.line(dstVar + "[" + ctx.qExpr + "] = " + rdExpr(sl) + ";");
      } else {
        std::string slV = freshVar("sl");
        b_.line("uint " + slV + " = " + sl + ";");
        b_.line("if (" + slV + " >= " + std::to_string(c0) + "u && " + slV +
                " < " + std::to_string(cEnd) + "u) " + dstVar + "[" +
                ctx.qExpr + "] = " +
                rdExpr(slV + " - " + std::to_string(c0) + "u") + ";");
      }
      return true;
    });
    emitBarrier();
  }
  b_.dedent();
  b_.line("}");
}

// Stage a 2D matrix operand (either fused GMEM LoadOp or register tile)
// directly into `dstSmem` with row stride `ld`.

} // namespace tile_pipeline
} // namespace tenon::m1::detail
