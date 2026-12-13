#include "tenon-ascend950/Ascend950Passes.h"
#include "tenon-mlir/Dialects/TenonHL/TenonHLDialect.h"
#include "tenon-mlir/Dialects/TenonHL/TenonHLOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <string>

using namespace mlir;
using namespace mlir::tenon::hl;
using namespace mlir::tenon::ascend950;

namespace {

int64_t getDictI64(DictionaryAttr d, StringRef k, int64_t def = 0) {
  auto a = d ? d.getAs<IntegerAttr>(k) : IntegerAttr();
  return a ? a.getInt() : def;
}
double getDictF64(DictionaryAttr d, StringRef k, double def = 0.0) {
  if (!d) return def;
  if (auto f = d.getAs<FloatAttr>(k)) return f.getValueAsDouble();
  if (auto i = d.getAs<IntegerAttr>(k)) return static_cast<double>(i.getInt());
  return def;
}
StringRef getDictStr(DictionaryAttr d, StringRef k, StringRef def = "") {
  auto a = d ? d.getAs<StringAttr>(k) : StringAttr();
  return a ? a.getValue() : def;
}

std::optional<int64_t> extractConstInt(Value v) {
  if (!v) return std::nullopt;
  if (auto c = v.getDefiningOp<arith::ConstantIndexOp>()) return c.value();
  if (auto c = v.getDefiningOp<arith::ConstantIntOp>()) return c.value();
  if (auto c = v.getDefiningOp<arith::ConstantOp>()) {
    if (auto ia = dyn_cast<IntegerAttr>(c.getValue())) return ia.getInt();
  }
  if (auto sp = v.getDefiningOp<SplatOp>()) return extractConstInt(sp.getInput());
  if (auto bc = v.getDefiningOp<BroadcastOp>()) return extractConstInt(bc.getInput());
  if (auto ex = v.getDefiningOp<ExpandDimsOp>()) return extractConstInt(ex.getInput());
  return std::nullopt;
}

std::optional<double> extractConstFloat(Value v) {
  if (!v) return std::nullopt;
  if (auto c = v.getDefiningOp<arith::ConstantFloatOp>()) return c.value().convertToDouble();
  if (auto c = v.getDefiningOp<arith::ConstantOp>()) {
    if (auto fa = dyn_cast<FloatAttr>(c.getValue())) return fa.getValueAsDouble();
  }
  if (auto sp = v.getDefiningOp<SplatOp>()) return extractConstFloat(sp.getInput());
  if (auto bc = v.getDefiningOp<BroadcastOp>()) return extractConstFloat(bc.getInput());
  if (auto ex = v.getDefiningOp<ExpandDimsOp>()) return extractConstFloat(ex.getInput());
  return std::nullopt;
}

bool isNegInfValue(Value v) {
  auto f = extractConstFloat(v);
  return f.has_value() && std::isinf(*f) && (*f < 0.0);
}

bool valueFeeds(Value src, Operation *target, llvm::SmallPtrSetImpl<Operation *> &vis) {
  for (Operation *u : src.getUsers()) {
    if (u == target) return true;
    if (!vis.insert(u).second) continue;
    for (Value r : u->getResults())
      if (valueFeeds(r, target, vis)) return true;
  }
  return false;
}

// Check if `val` transitively depends on an op matching `pred` (bounded BFS upward).
template <typename Pred>
bool traceUpstream(Value v, Pred pred, int maxDepth = 14) {
  SmallVector<std::pair<Value, int>, 32> q;
  llvm::SmallPtrSet<Operation *, 32> vis;
  q.push_back({v, 0});
  while (!q.empty()) {
    auto [cur, d] = q.pop_back_val();
    if (!cur || d > maxDepth) continue;
    Operation *def = cur.getDefiningOp();
    if (!def) continue;
    if (pred(def)) return true;
    if (!vis.insert(def).second) continue;
    for (Value opnd : def->getOperands()) q.push_back({opnd, d + 1});
  }
  return false;
}

// ============================================================================
// Pattern 1: Online Softmax Recurrence (2D Prefill/Sparse or 1D Decode SplitKV)
// ============================================================================
struct OnlineSoftmaxMatch {
  scf::ForOp loop;
  bool chainedDualDot = false;
  DotOp qkDot;
  DotOp pvDot;
};

std::optional<OnlineSoftmaxMatch> detectOnlineSoftmaxLoop(func::FuncOp fn) {
  std::optional<OnlineSoftmaxMatch> best;
  fn.walk([&](scf::ForOp loop) {
    if (best.has_value() || loop.getRegionIterArgs().size() < 3) return;
    bool hasMaxRed = false, hasSumRed = false, hasMaxF = false, hasExp = false;
    SmallVector<DotOp, 4> dots;
    loop.getBody()->walk([&](Operation *op) {
      if (auto red = dyn_cast<ReduceOp>(op)) {
        if (red.getKind() == "max") hasMaxRed = true;
        else if (red.getKind() == "sum") hasSumRed = true;
      } else if (isa<arith::MaximumFOp>(op)) {
        hasMaxF = true;
      } else if (isa<math::ExpOp>(op)) {
        hasExp = true;
      } else if (auto d = dyn_cast<DotOp>(op)) {
        dots.push_back(d);
      }
    });
    if (!(hasMaxRed && hasSumRed && hasMaxF && hasExp)) return;

    OnlineSoftmaxMatch m;
    m.loop = loop;
    if (dots.size() >= 2) {
      llvm::SmallPtrSet<Operation *, 32> vis;
      if (valueFeeds(dots[0].getResult(), dots[1], vis)) {
        m.chainedDualDot = true;
        m.qkDot = dots[0];
        m.pvDot = dots[1];
      }
    }
    best = m;
  });
  return best;
}

// ============================================================================
// Pattern 2: Attention Mask Structure (Causal / Sliding Window / CSR Block-Sparse)
//            and Score-Mod (ALiBi + Logit Softcap) lifted directly from SSA math
// ============================================================================
struct AttentionSemantics {
  std::string structureKind; // "", "causal", "sliding_window", "csr_block_sparse"
  int64_t windowSize = 0;
  bool hasSoftcap = false;
  double softcapVal = 0.0;
  bool hasAlibi = false;
};

AttentionSemantics analyzeAttentionLoop(func::FuncOp fn, OnlineSoftmaxMatch &os, DictionaryAttr cs) {
  AttentionSemantics sem;
  if (!os.chainedDualDot) return sem;
  scf::ForOp loop = os.loop;

  // 2a. CSR Block-Sparse detection: loop bounds from i32 tenon_hl.load AND i32 indirect load inside loop
  bool lbFromI32Load = traceUpstream(loop.getLowerBound(), [](Operation *op) {
    auto ld = dyn_cast<LoadOp>(op);
    return ld && ld.getResult().getType().isInteger(32);
  }, 6);
  bool ubFromI32Load = traceUpstream(loop.getUpperBound(), [](Operation *op) {
    auto ld = dyn_cast<LoadOp>(op);
    return ld && ld.getResult().getType().isInteger(32);
  }, 6);
  bool hasIndirectColIdx = false;
  loop.getBody()->walk([&](LoadOp ld) {
    if (ld.getResult().getType().isInteger(32)) {
      // Index derived from induction variable
      if (traceUpstream(ld->getOperand(1), [&](Operation *op) {
            for (Value opnd : op->getOperands())
              if (opnd == loop.getInductionVar()) return true;
            return false;
          }, 4) || ld->getOperand(1) == loop.getInductionVar()) {
        hasIndirectColIdx = true;
      }
    }
  });
  if (lbFromI32Load && ubFromI32Load && hasIndirectColIdx) {
    sem.structureKind = "csr_block_sparse";
  }

  // 2b. Causal & Sliding Window mask detection from arith.select(..., -inf)
  bool hasCausalCmp = false;
  int64_t detectedWin = 0;
  loop.getBody()->walk([&](arith::SelectOp sel) {
    if (!isNegInfValue(sel.getFalseValue()) && !isNegInfValue(sel.getTrueValue())) return;
    auto sh = dyn_cast<RankedTensorType>(sel.getType());
    if (!sh || sh.getRank() != 2) return;
    // Walk predicate DAG
    SmallVector<Value, 16> wl;
    llvm::SmallPtrSet<Operation *, 32> vis;
    wl.push_back(sel.getCondition());
    while (!wl.empty()) {
      Value cur = wl.pop_back_val();
      Operation *def = cur.getDefiningOp();
      if (!def || !vis.insert(def).second) continue;
      if (auto andi = dyn_cast<arith::AndIOp>(def)) {
        wl.push_back(andi.getLhs());
        wl.push_back(andi.getRhs());
      } else if (auto bc = dyn_cast<BroadcastOp>(def)) {
        wl.push_back(bc.getInput());
      } else if (auto cmp = dyn_cast<arith::CmpIOp>(def)) {
        auto csh = dyn_cast<RankedTensorType>(cmp.getLhs().getType());
        if (!csh || csh.getRank() != 2) continue;
        // Row-vs-Col causal compare: (offs_m[:,None] >= col_offs[None,:]) or (col_offs[None,:] <= offs_m[:,None])
        if (cmp.getPredicate() == arith::CmpIPredicate::sge || cmp.getPredicate() == arith::CmpIPredicate::sle) {
          bool lhsExp1 = traceUpstream(cmp.getLhs(), [](Operation *op) {
            auto ex = dyn_cast<ExpandDimsOp>(op);
            return ex && ex.getAxis() == 1;
          }, 4);
          bool rhsExp0 = traceUpstream(cmp.getRhs(), [](Operation *op) {
            auto ex = dyn_cast<ExpandDimsOp>(op);
            return ex && ex.getAxis() == 0;
          }, 4);
          if (lhsExp1 && rhsExp0) hasCausalCmp = true;
        }
        // Sliding window compare: (offs_m[:,None] - col_offs[None,:]) < WINDOW_SIZE
        if (cmp.getPredicate() == arith::CmpIPredicate::slt || cmp.getPredicate() == arith::CmpIPredicate::sle) {
          if (auto sub = cmp.getLhs().getDefiningOp<arith::SubIOp>()) {
            if (auto wC = extractConstInt(cmp.getRhs()); wC.has_value() && *wC > 0) {
              detectedWin = *wC + (cmp.getPredicate() == arith::CmpIPredicate::sle ? 1 : 0);
            }
          }
        }
      }
    }
  });
  if (sem.structureKind.empty()) {
    if (detectedWin > 0) {
      sem.structureKind = "sliding_window";
      sem.windowSize = detectedWin;
    } else if (hasCausalCmp) {
      sem.structureKind = "causal";
    }
  }

  // 2c. Score-Mod detection between QK^T dot and PV dot:
  //     Logit softcap: C * tanh(qk / C)
  //     ALiBi: +/- slope * abs(offs_m - offs_n) or slope * (offs_n - offs_m)
  loop.getBody()->walk([&](math::TanhOp tanhOp) {
    auto sh = dyn_cast<RankedTensorType>(tanhOp.getType());
    if (!sh || sh.getRank() != 2) return;
    llvm::SmallPtrSet<Operation *, 32> vis;
    if (!valueFeeds(os.qkDot.getResult(), tanhOp, vis)) return;
    double capDiv = 0.0, capMul = 0.0;
    if (auto div = tanhOp.getOperand().getDefiningOp<arith::DivFOp>()) {
      if (auto c = extractConstFloat(div.getRhs()); c.has_value() && *c > 0.0) capDiv = *c;
    } else if (auto mul = tanhOp.getOperand().getDefiningOp<arith::MulFOp>()) {
      if (auto c = extractConstFloat(mul.getRhs()); c.has_value() && *c > 0.0) capDiv = 1.0 / (*c);
      else if (auto c2 = extractConstFloat(mul.getLhs()); c2.has_value() && *c2 > 0.0) capDiv = 1.0 / (*c2);
    }
    for (Operation *u : tanhOp.getResult().getUsers()) {
      if (auto mul = dyn_cast<arith::MulFOp>(u)) {
        if (auto c = extractConstFloat(mul.getLhs()); c.has_value() && *c > 0.0) capMul = *c;
        else if (auto c2 = extractConstFloat(mul.getRhs()); c2.has_value() && *c2 > 0.0) capMul = *c2;
      }
    }
    if (capMul > 0.0 || capDiv > 0.0) {
      sem.hasSoftcap = true;
      sem.softcapVal = (capMul > 0.0) ? capMul : capDiv;
    }
  });

  // Check ALiBi slope term: scalar f32 load from extra memref argument multiplied with sitofp(subi) distance
  bool hasExtraF32Memref = false;
  int memCnt = 0;
  for (Type t : fn.getArgumentTypes()) {
    if (auto mr = dyn_cast<MemRefType>(t)) {
      if (memCnt >= 4 && mr.getElementType().isF32()) hasExtraF32Memref = true;
      ++memCnt;
    }
  }
  if (hasExtraF32Memref) {
    loop.getBody()->walk([&](arith::MulFOp mul) {
      auto sh = dyn_cast<RankedTensorType>(mul.getType());
      if (!sh || sh.getRank() != 2) return;
      auto isSlope = [&](Value v) {
        return traceUpstream(v, [](Operation *op) {
          auto ld = dyn_cast<LoadOp>(op);
          return ld && ld.getResult().getType().isF32();
        }, 4);
      };
      auto isDist = [&](Value v) {
        return traceUpstream(v, [](Operation *op) {
          return isa<arith::SIToFPOp>(op) && traceUpstream(op->getOperand(0), [](Operation *o2) {
            return isa<arith::SubIOp>(o2);
          }, 3);
        }, 4);
      };
      if ((isSlope(mul.getLhs()) && isDist(mul.getRhs())) || (isSlope(mul.getRhs()) && isDist(mul.getLhs()))) {
        sem.hasAlibi = true;
      }
    });
  }
  if (sem.hasSoftcap && sem.softcapVal <= 0.0) sem.softcapVal = getDictF64(cs, "SOFTCAP", 50.0);
  return sem;
}

// ============================================================================
// Pattern 3: Sinkhorn-Knopp Birkhoff Recurrence (FWD & BWD)
// ============================================================================
struct SinkhornMatch {
  scf::ForOp fwdLoop;
  bool isBwd = false;
  int64_t dim = 4;
  int64_t iters = 10;
  double eps = 1e-6;
};

std::optional<SinkhornMatch> detectSinkhornRecurrence(func::FuncOp fn) {
  std::optional<SinkhornMatch> res;
  SmallVector<scf::ForOp, 4> loops;
  fn.walk([&](scf::ForOp loop) { loops.push_back(loop); });

  for (size_t i = 0; i < loops.size(); ++i) {
    scf::ForOp loop = loops[i];
    if (loop.getRegionIterArgs().size() != 1) continue;
    auto sh = dyn_cast<RankedTensorType>(loop.getRegionIterArgs()[0].getType());
    if (!sh || sh.getRank() != 2 || !sh.getElementType().isF32()) continue;
    if (sh.getDimSize(0) != sh.getDimSize(1) || sh.getDimSize(0) < 2 || sh.getDimSize(0) > 16) continue;
    // Initial iter_arg comes from math.exp
    if (!traceUpstream(loop.getInitArgs()[0], [](Operation *op) { return isa<math::ExpOp>(op); }, 4)) continue;

    bool hasRowSum = false, hasColSum = false;
    int divCount = 0;
    double epsFound = 1e-6;
    loop.getBody()->walk([&](Operation *op) {
      if (auto red = dyn_cast<ReduceOp>(op)) {
        if (red.getKind() == "sum" && red.getAxis() == 1) hasRowSum = true;
        if (red.getKind() == "sum" && red.getAxis() == 0) hasColSum = true;
      } else if (isa<arith::DivFOp>(op)) {
        ++divCount;
      } else if (auto add = dyn_cast<arith::AddFOp>(op)) {
        if (auto c = extractConstFloat(add.getRhs()); c.has_value() && *c > 0.0 && *c < 1e-2) epsFound = *c;
      }
    });
    if (!(hasRowSum && hasColSum && divCount >= 2)) continue;

    int64_t ub = extractConstInt(loop.getUpperBound()).value_or(10);
    int64_t lb = extractConstInt(loop.getLowerBound()).value_or(0);
    int64_t st = std::max<int64_t>(1, extractConstInt(loop.getStep()).value_or(1));
    int64_t trips = std::max<int64_t>(1, (ub - lb + st - 1) / st);

    SinkhornMatch m;
    m.fwdLoop = loop;
    m.dim = sh.getDimSize(0);
    m.iters = trips;
    m.eps = epsFound;

    // Check for immediately following Sinkhorn backward adjoint loop
    for (size_t j = i + 1; j < loops.size(); ++j) {
      scf::ForOp bloop = loops[j];
      if (bloop.getRegionIterArgs().size() != 1) continue;
      auto bsh = dyn_cast<RankedTensorType>(bloop.getRegionIterArgs()[0].getType());
      if (!bsh || bsh != sh) continue;
      bool bRow = false, bCol = false, bSub = false, usesFwd = false;
      bloop.getBody()->walk([&](Operation *op) {
        for (Value opnd : op->getOperands())
          if (opnd == loop.getResult(0)) usesFwd = true;
        if (auto red = dyn_cast<ReduceOp>(op)) {
          if (red.getKind() == "sum" && red.getAxis() == 1) bRow = true;
          if (red.getKind() == "sum" && red.getAxis() == 0) bCol = true;
        } else if (isa<arith::SubFOp>(op)) {
          bSub = true;
        }
      });
      if (usesFwd && bRow && bCol && bSub) {
        m.isBwd = true;
        break;
      }
    }
    res = m;
    break;
  }
  return res;
}

// ============================================================================
// Pattern 4: Implicit-GEMM Convolution Stencil Lifting (Conv1D/2D/3D)
// ============================================================================
bool detectImplicitConvStencil(DotOp dot, DictionaryAttr cs) {
  if (!cs) return false;
  if (!cs.contains("H") || !cs.contains("W") || !cs.contains("C_IN") ||
      !cs.contains("KH") || !cs.contains("KW") || !cs.contains("STRIDE_H") ||
      !cs.contains("STRIDE_W") || !cs.contains("PAD_H") || !cs.contains("PAD_W"))
    return false;

  // Verify the LHS load feeding `dot` has genuine 2D spatial bounds masking & affine coordinate arithmetic
  auto lhsLd = dot.getLhs().getDefiningOp<LoadOp>();
  if (!lhsLd || !lhsLd.getMask()) return false;

  int cmpSgeCount = 0, cmpSltCount = 0;
  SmallVector<Value, 16> wl;
  llvm::SmallPtrSet<Operation *, 32> vis;
  wl.push_back(lhsLd.getMask());
  while (!wl.empty()) {
    Value cur = wl.pop_back_val();
    Operation *def = cur.getDefiningOp();
    if (!def || !vis.insert(def).second) continue;
    if (auto andi = dyn_cast<arith::AndIOp>(def)) {
      wl.push_back(andi.getLhs());
      wl.push_back(andi.getRhs());
    } else if (auto bc = dyn_cast<BroadcastOp>(def)) {
      wl.push_back(bc.getInput());
    } else if (auto cmp = dyn_cast<arith::CmpIOp>(def)) {
      if (cmp.getPredicate() == arith::CmpIPredicate::sge) ++cmpSgeCount;
      else if (cmp.getPredicate() == arith::CmpIPredicate::slt) ++cmpSltCount;
    }
  }
  // Spatial bounds require in_r >= 0, in_r < H, in_c >= 0, in_c < W -> >= 2 sge + >= 2 slt
  bool hasAffineIndex = traceUpstream(lhsLd->getOperand(1), [](Operation *op) {
    return isa<arith::DivSIOp, arith::RemSIOp>(op);
  }, 16);
  return (cmpSgeCount >= 2 && cmpSltCount >= 2 && hasAffineIndex);
}

struct Ascend950SemanticLiftPass : public PassWrapper<Ascend950SemanticLiftPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Ascend950SemanticLiftPass)
  StringRef getArgument() const final { return "tenon-ascend950-semantic-lift"; }
  StringRef getDescription() const final {
    return "Lift general-purpose Triton+tlx SSA idioms (attention, score_mod, online softmax, Sinkhorn, implicit conv, tile spec) to canonical Tenon attributes";
  }
  void getDependentDialects(DialectRegistry &r) const override {
    r.insert<TenonHLDialect, func::FuncDialect, arith::ArithDialect, math::MathDialect, scf::SCFDialect>();
  }

  void runOnOperation() override {
    OpBuilder b(&getContext());
    for (auto fn : getOperation().getOps<func::FuncOp>()) {
      if (fn.empty()) continue;
      auto cs = fn->getAttrOfType<DictionaryAttr>("tenon.constexprs");

      SmallVector<DotOp, 4> dots;
      bool hasAtomicAdd = false, hasPid2 = false;
      fn.walk([&](Operation *op) {
        if (auto d = dyn_cast<DotOp>(op)) dots.push_back(d);
        else if (isa<AtomicAddOp>(op)) hasAtomicAdd = true;
        else if (auto pid = dyn_cast<ProgramIdOp>(op); pid && pid.getAxis() == 2) hasPid2 = true;
      });

      SmallVector<std::string, 6> lifted;
      bool liftedTileSpec = false, liftedOnlineSoftmax = false, liftedStructure = false;
      bool liftedScoreMod = false, liftedSinkhorn = false, liftedConvMap = false;

      // 1. Lift canonical tenon.tile_spec from DotOp shapes & constexprs when omitted in DSL
      if (!dots.empty() && !fn->hasAttr("tenon.tile_spec")) {
        int64_t bm = getDictI64(cs, "BM", 0), bn = getDictI64(cs, "BN", 0), bk = getDictI64(cs, "BK", 0);
        auto lhsTy = dyn_cast<RankedTensorType>(dots[0].getLhs().getType());
        auto rhsTy = dyn_cast<RankedTensorType>(dots[0].getRhs().getType());
        if (lhsTy && rhsTy && lhsTy.getRank() == 2 && rhsTy.getRank() == 2) {
          if (bm <= 0) bm = lhsTy.getDimSize(0);
          if (bk <= 0) bk = lhsTy.getDimSize(1);
          if (bn <= 0) bn = rhsTy.getDimSize(1);
        }
        if (bk <= 0) bk = getDictI64(cs, "HEAD_DIM", 64);
        int64_t splitK = getDictI64(cs, "SPLIT_K", (hasAtomicAdd && hasPid2) ? 4 : 1);
        int64_t swizzleM = getDictI64(cs, "SWIZZLE_M", (splitK > 1) ? 4 : 8);
        auto tsDict = b.getDictionaryAttr({
            b.getNamedAttr("bm", b.getI64IntegerAttr(bm)),
            b.getNamedAttr("bn", b.getI64IntegerAttr(bn)),
            b.getNamedAttr("bk", b.getI64IntegerAttr(bk)),
            b.getNamedAttr("split_k", b.getI64IntegerAttr(splitK)),
            b.getNamedAttr("swizzle_m", b.getI64IntegerAttr(swizzleM)),
        });
        fn->setAttr("tenon.tile_spec", tsDict);
        for (DotOp d : dots)
          if (!d->hasAttr("tenon.tile_spec")) d->setAttr("tenon.tile_spec", tsDict);
        liftedTileSpec = true;
        lifted.push_back("tile_spec");
      }

      // 2. Lift Online Softmax recurrence, Attention structure (causal/sliding_window/csr), and Score-Mod
      if (auto os = detectOnlineSoftmaxLoop(fn)) {
        if (!fn->hasAttr("tenon.recurrence_kind")) {
          fn->setAttr("tenon.recurrence_kind", b.getStringAttr("online_softmax"));
          fn->setAttr("tenon.recurrence_eps", b.getF64FloatAttr(1e-6));
          fn->setAttr("tenon.recurrence_iters", b.getI64IntegerAttr(1));
          os->loop->setAttr("tenon.recurrence_kind", b.getStringAttr("online_softmax"));
          liftedOnlineSoftmax = true;
          lifted.push_back("online_softmax");
        }
        AttentionSemantics asem = analyzeAttentionLoop(fn, *os, cs);
        if (!asem.structureKind.empty() && !fn->hasAttr("tenon.structure_kind")) {
          fn->setAttr("tenon.structure_kind", b.getStringAttr(asem.structureKind));
          fn->setAttr("tenon.diag_offset", b.getI64IntegerAttr(0));
          fn->setAttr("tenon.mask_source", b.getStringAttr("input_structure"));
          os->loop->setAttr("tenon.structure_kind", b.getStringAttr(asem.structureKind));
          if (asem.structureKind == "sliding_window" && asem.windowSize > 0) {
            fn->setAttr("tenon.window_size", b.getI64IntegerAttr(asem.windowSize));
          } else if (asem.structureKind == "csr_block_sparse") {
            fn->setAttr("tenon.sparse_format", b.getStringAttr("csr"));
            int64_t bn = getDictI64(cs, "BN", 64);
            fn->setAttr("tenon.block_size", b.getI64IntegerAttr(bn));
          }
          bool hasSpOp = false;
          fn.walk([&](StructurePruneOp) { hasSpOp = true; });
          if (!hasSpOp && !fn.empty()) {
            OpBuilder ib(&fn.front(), fn.front().begin());
            Location loc = fn.getLoc();
            Value c0 = ib.create<arith::ConstantIndexOp>(loc, 0);
            Value c1 = ib.create<arith::ConstantIndexOp>(loc, 1);
            StringRef spKind = (asem.structureKind == "causal") ? "causal" : "block_sparse";
            ib.create<StructurePruneOp>(loc, ib.getIndexType(), ib.getIndexType(), c0, c1,
                                        ib.getStringAttr(spKind), ib.getI64IntegerAttr(0),
                                        ib.getStringAttr("input_structure"));
          }
          liftedStructure = true;
          lifted.push_back("structure_" + asem.structureKind);
        }
        if ((asem.hasSoftcap || asem.hasAlibi) && !fn->hasAttr("tenon.score_mod")) {
          int64_t win = asem.windowSize > 0 ? asem.windowSize : getDictI64(cs, "WINDOW_SIZE", 0);
          fn->setAttr("tenon.score_mod", b.getDictionaryAttr({
              b.getNamedAttr("kind", b.getStringAttr("alibi_softcap_sw")),
              b.getNamedAttr("softcap", b.getF64FloatAttr(asem.softcapVal)),
              b.getNamedAttr("alibi", b.getBoolAttr(asem.hasAlibi)),
              b.getNamedAttr("window_size", b.getI64IntegerAttr(win)),
          }));
          liftedScoreMod = true;
          lifted.push_back("score_mod_alibi_softcap");
        }
      }

      // 3. Lift Sinkhorn-Knopp Birkhoff FWD / BWD recurrence from pure Triton alternating sum/div loops
      if (dots.empty() && !fn->hasAttr("tenon.recurrence_kind")) {
        if (auto sk = detectSinkhornRecurrence(fn)) {
          std::string rk = sk->isBwd ? "sinkhorn_birkhoff_bwd" : "sinkhorn_birkhoff";
          fn->setAttr("tenon.recurrence_kind", b.getStringAttr(rk));
          fn->setAttr("tenon.recurrence_dim", b.getI64IntegerAttr(sk->dim));
          fn->setAttr("tenon.recurrence_iters", b.getI64IntegerAttr(sk->iters));
          fn->setAttr("tenon.recurrence_eps", b.getF64FloatAttr(sk->eps));
          sk->fwdLoop->setAttr("tenon.recurrence_kind", b.getStringAttr(rk));
          liftedSinkhorn = true;
          lifted.push_back(rk);
        }
      }

      // 4. Lift Implicit-GEMM Conv1D/2D/3D spatial stencil from pure Triton affine coordinate indexing
      if (dots.size() == 1 && !fn->hasAttr("tenon.implicit_conv_map")) {
        if (detectImplicitConvStencil(dots[0], cs)) {
          int64_t h = getDictI64(cs, "H", 0), w = getDictI64(cs, "W", 0), cIn = getDictI64(cs, "C_IN", 0);
          int64_t kh = getDictI64(cs, "KH", 3), kw = getDictI64(cs, "KW", 3);
          int64_t sh = std::max<int64_t>(1, getDictI64(cs, "STRIDE_H", 1));
          int64_t sw = std::max<int64_t>(1, getDictI64(cs, "STRIDE_W", 1));
          int64_t ph = getDictI64(cs, "PAD_H", 0), pw = getDictI64(cs, "PAD_W", 0);
          int64_t dh = std::max<int64_t>(1, getDictI64(cs, "DIL_H", 1));
          int64_t dw = std::max<int64_t>(1, getDictI64(cs, "DIL_W", 1));
          int64_t oh = cs.contains("OUT_H") ? getDictI64(cs, "OUT_H", 1)
                                            : ((h + 2 * ph - dh * (kh - 1) - 1) / sh + 1);
          int64_t ow = cs.contains("OUT_W") ? getDictI64(cs, "OUT_W", 1)
                                            : ((w + 2 * pw - dw * (kw - 1) - 1) / sw + 1);
          std::string layout = getDictStr(cs, "LAYOUT", "nchw").str();
          fn->setAttr("tenon.implicit_conv_map", b.getDictionaryAttr({
              b.getNamedAttr("h", b.getI64IntegerAttr(h)),
              b.getNamedAttr("w", b.getI64IntegerAttr(w)),
              b.getNamedAttr("c", b.getI64IntegerAttr(cIn)),
              b.getNamedAttr("kh", b.getI64IntegerAttr(kh)),
              b.getNamedAttr("kw", b.getI64IntegerAttr(kw)),
              b.getNamedAttr("stride_h", b.getI64IntegerAttr(sh)),
              b.getNamedAttr("stride_w", b.getI64IntegerAttr(sw)),
              b.getNamedAttr("pad_h", b.getI64IntegerAttr(ph)),
              b.getNamedAttr("pad_w", b.getI64IntegerAttr(pw)),
              b.getNamedAttr("oh", b.getI64IntegerAttr(oh)),
              b.getNamedAttr("ow", b.getI64IntegerAttr(ow)),
              b.getNamedAttr("layout", b.getStringAttr(layout)),
          }));
          liftedConvMap = true;
          lifted.push_back("implicit_conv_map");
        }
      }

      if (!lifted.empty()) {
        std::string branch = "lifted";
        std::string reason = "structurally lifted general-purpose Triton IR idioms: ";
        for (size_t i = 0; i < lifted.size(); ++i) {
          branch += "_" + lifted[i];
          if (i > 0) reason += ", ";
          reason += lifted[i];
        }
        fn->setAttr("ascend950.semantic_lift", b.getDictionaryAttr({
            b.getNamedAttr("lifted_tile_spec", b.getBoolAttr(liftedTileSpec)),
            b.getNamedAttr("lifted_online_softmax", b.getBoolAttr(liftedOnlineSoftmax)),
            b.getNamedAttr("lifted_structure", b.getBoolAttr(liftedStructure)),
            b.getNamedAttr("lifted_score_mod", b.getBoolAttr(liftedScoreMod)),
            b.getNamedAttr("lifted_sinkhorn", b.getBoolAttr(liftedSinkhorn)),
            b.getNamedAttr("lifted_conv_map", b.getBoolAttr(liftedConvMap)),
            b.getNamedAttr("lifted_count", b.getI64IntegerAttr(static_cast<int64_t>(lifted.size()))),
            b.getNamedAttr("decision_branch", b.getStringAttr(branch)),
            b.getNamedAttr("reason", b.getStringAttr(reason)),
        }));
      }
    }
  }
};

} // namespace

std::unique_ptr<Pass> mlir::tenon::ascend950::createAscend950SemanticLiftPass() {
  return std::make_unique<Ascend950SemanticLiftPass>();
}
