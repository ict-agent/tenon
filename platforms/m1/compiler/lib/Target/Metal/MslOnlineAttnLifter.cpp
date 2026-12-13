#include "MslOnlineAttnLifter.hpp"
#include "MslBuilder.hpp"
#include "MslKAlgebraAttnTranslator.hpp"

#include "tenon-mlir/Dialects/TenonHL/TenonHLOps.h"
#include "tenon-mlir/Passes/ScheduleUtils.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "llvm/ADT/SmallVector.h"

#include <cstdlib>
#include <string>

using namespace mlir;
using namespace mlir::tenon::hl;

namespace tenon::m1::detail {
namespace {

Value peelBcast(Value v) {
  while (v)
    if (auto bc = v.getDefiningOp<BroadcastOp>())
      v = bc.getInput();
    else
      break;
  return v;
}

Value splatSrc(Value v) {
  auto sp = v ? v.getDefiningOp<SplatOp>() : SplatOp();
  return sp ? sp.getInput() : Value();
}

Value expandSrc(Value v, int64_t axis) {
  auto ed = v ? v.getDefiningOp<ExpandDimsOp>() : ExpandDimsOp();
  return (ed && ed.getAxis() == axis) ? ed.getInput() : Value();
}

std::optional<int64_t> cInt(Value v) {
  return v ? mlir::tenon::resolveConstInt(v) : std::nullopt;
}

std::optional<double> cFloat(Value v) {
  if (Value s = splatSrc(v))
    v = s;
  auto c = v ? v.getDefiningOp<arith::ConstantOp>() : arith::ConstantOp();
  if (!c)
    return std::nullopt;
  if (auto fa = mlir::dyn_cast<FloatAttr>(c.getValue()))
    return fa.getValueAsDouble();
  if (auto da = mlir::dyn_cast<DenseElementsAttr>(c.getValue());
      da && da.isSplat() && mlir::isa<FloatType>(da.getElementType()))
    return da.getSplatValue<APFloat>().convertToDouble();
  return std::nullopt;
}

// Matches a binary op commutatively: f(lhs, rhs) || f(rhs, lhs).
template <typename OpT, typename F> bool comm(Value v, F &&f) {
  auto op = v ? v.getDefiningOp<OpT>() : OpT();
  return op && (f(op.getLhs(), op.getRhs()) || f(op.getRhs(), op.getLhs()));
}

bool isArange(Value v, int64_t n) {
  auto ar = v ? v.getDefiningOp<ArangeOp>() : ArangeOp();
  return ar && ar.getStart() == 0 && ar.getEnd() == n;
}

bool isProgramId(Value v, int32_t axis) {
  auto pid = v ? v.getDefiningOp<ProgramIdOp>() : ProgramIdOp();
  return pid && static_cast<int32_t>(pid.getAxis()) == axis;
}

// start + arange(n) -> start
Value rowStart(Value rows, int64_t n) {
  Value st;
  comm<arith::AddIOp>(rows, [&](Value a, Value b) {
    Value s = splatSrc(a);
    return isArange(b, n) && s && (st = s);
  });
  return st;
}

template <typename OpT> std::optional<int64_t> constRhsOf(Value v, Value lhs) {
  auto op = v ? v.getDefiningOp<OpT>() : OpT();
  if (!op || op.getLhs() != lhs)
    return std::nullopt;
  return cInt(op.getRhs());
}

// offset = bcast(splat(base) + expand(rows, 1) * splat(rowStride))
//        + bcast(expand(arange(d), 0) [* splat(1)])
struct TileAddr {
  Value base, rowStride, rows;
};

bool unitCols(Value v, int64_t d) {
  if (Value e = expandSrc(v, 0))
    return isArange(e, d);
  return comm<arith::MulIOp>(v, [&](Value a, Value b) {
    Value e = expandSrc(a, 0);
    return e && isArange(e, d) && cInt(splatSrc(b)) == 1;
  });
}

bool matchTileAddr(Value off, int64_t d, TileAddr &out) {
  return comm<arith::AddIOp>(off, [&](Value x, Value y) {
    if (!unitCols(peelBcast(y), d))
      return false;
    return comm<arith::AddIOp>(peelBcast(x), [&](Value a, Value b) {
      Value base = splatSrc(a);
      return base && comm<arith::MulIOp>(b, [&](Value m0, Value m1) {
               Value r = expandSrc(m0, 1), s = splatSrc(m1);
               if (!r || !s)
                 return false;
               out = TileAddr{base, s, r};
               return true;
             });
    });
  });
}

// bcast(expand(rows < splat(bound), axis)) -> bound
Value rowBound(Value mask, Value rows, int64_t axis) {
  Value e = expandSrc(peelBcast(mask), axis);
  auto cmp = e ? e.getDefiningOp<arith::CmpIOp>() : arith::CmpIOp();
  if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::slt ||
      cmp.getLhs() != rows)
    return {};
  return splatSrc(cmp.getRhs());
}

void flattenAdd(Value v, SmallVectorImpl<Value> &leaves, int64_t &cst) {
  if (auto c = cInt(v)) {
    cst += *c;
    return;
  }
  if (auto add = v.getDefiningOp<arith::AddIOp>()) {
    flattenAdd(add.getLhs(), leaves, cst);
    flattenAdd(add.getRhs(), leaves, cst);
    return;
  }
  leaves.push_back(v);
}

class Lifter {
public:
  Lifter(func::FuncOp fn) : fn_(fn), slots_(buildParamSlots(fn)) {}

  std::optional<LiftedAttnFwdSpec> run() {
    if (!collectOps())
      return std::nullopt;
    if (!matchLoop() || !matchQ() || !matchKV() || !matchSoftmax() ||
        !matchEpilogue() || !matchBounds() || !matchGuard())
      return std::nullopt;
    return buildSpec();
  }

private:
  func::FuncOp fn_;
  std::vector<ParamSlot> slots_;
  scf::ForOp loop_;
  SmallVector<LoadOp, 4> loads_;
  StoreOp store_;
  SmallVector<DotOp, 2> dots_;
  LoadOp qLd_, kLd_, vLd_, alibiLd_;
  DotOp qk_, pv_;
  unsigned lIdx_ = 0, mIdx_ = 0, accIdx_ = 0;
  int64_t bm_ = 0, bn_ = 0, d_ = 0, hq_ = 0, grp_ = 1, grpSeen_ = 0;
  Value pid1_, rowsQ_, rowsK_, mStart_, seqQ_, seqKV_, scale_, shift_;
  Value softcap_, winVal_, alibiSlope_;
  Value sQ_[3], sK_[3], sV_[3], sO_[3]; // batch, head, row strides
  bool causal_ = false;
  scf::IfOp guardIf_;

  bool collectOps() {
    unsigned fors = 0, ifs = 0, others = 0;
    fn_.walk([&](Operation *op) {
      if (auto ld = mlir::dyn_cast<LoadOp>(op))
        loads_.push_back(ld);
      else if (auto st = mlir::dyn_cast<StoreOp>(op))
        store_ = (store_ ? (++others, store_) : st);
      else if (auto d = mlir::dyn_cast<DotOp>(op))
        dots_.push_back(d);
      else if (auto f = mlir::dyn_cast<scf::ForOp>(op))
        loop_ = (++fors, f);
      else if (auto i = mlir::dyn_cast<scf::IfOp>(op))
        guardIf_ = (++ifs, i);
      else if (mlir::isa<AtomicAddOp, ScanOp, scf::WhileOp>(op))
        ++others;
    });
    return fors == 1 && ifs <= 1 && others == 0 && store_ &&
           (loads_.size() == 3 || loads_.size() == 4) && dots_.size() == 2;
  }

  // Optional early exit `if (m0 < seq_q) { ... }` wrapping the whole tile.
  bool matchGuard() {
    if (!guardIf_)
      return true;
    auto cmp = guardIf_.getCondition().getDefiningOp<arith::CmpIOp>();
    return guardIf_.getNumResults() == 0 && guardIf_.getElseRegion().empty() &&
           guardIf_->isAncestor(loop_) && guardIf_->isAncestor(store_) && cmp &&
           cmp.getPredicate() == arith::CmpIPredicate::slt &&
           cmp.getLhs() == mStart_ && cmp.getRhs() == seqQ_;
  }

  bool matchLoop() {
    if (loop_.getNumResults() != 3)
      return false;
    for (unsigned i = 0; i < 3; ++i) {
      auto ty = mlir::dyn_cast<RankedTensorType>(loop_.getResult(i).getType());
      if (!ty || !ty.getElementType().isF32())
        return false;
      if (ty.getRank() == 2)
        accIdx_ = i;
    }
    for (DotOp d : dots_) {
      if (d->getParentOp() != loop_.getOperation())
        return false;
      (d.getAcc() ? pv_ : qk_) = d;
    }
    return qk_ && pv_;
  }

  bool matchQ() {
    Value rhs = qk_.getRhs();
    if (auto perm = rhs.getDefiningOp<PermuteOp>()) {
      auto dims = perm.getDims();
      if (dims.size() != 2 || dims[0] != 1 || dims[1] != 0)
        return false;
      rhs = perm.getInput();
    } else {
      auto tb = qk_->getAttrOfType<BoolAttr>("transpose_b");
      if (!tb || !tb.getValue())
        return false;
    }
    if (auto ta = qk_->getAttrOfType<BoolAttr>("transpose_a"); ta && ta.getValue())
      return false;
    qLd_ = qk_.getLhs().getDefiningOp<LoadOp>();
    kLd_ = rhs.getDefiningOp<LoadOp>();
    if (!qLd_ || !kLd_ || loop_->isAncestor(qLd_) || !loop_->isAncestor(kLd_))
      return false;
    auto qTy = mlir::cast<RankedTensorType>(qLd_.getType());
    bm_ = qTy.getDimSize(0);
    d_ = qTy.getDimSize(1);
    TileAddr qa;
    if (!matchTileAddr(qLd_.getOffset(), d_, qa))
      return false;
    rowsQ_ = qa.rows;
    mStart_ = rowStart(rowsQ_, bm_);
    bool startOk = comm<arith::MulIOp>(mStart_, [&](Value a, Value b) {
      return isProgramId(a, 0) && cInt(b) == bm_;
    });
    if (!startOk || !qLd_.getMask() || !isZeroOther(qLd_))
      return false;
    seqQ_ = rowBound(qLd_.getMask(), rowsQ_, 1);
    return seqQ_ && decodeHead(qa.base, false, sQ_) && (sQ_[2] = qa.rowStride);
  }

  bool isZeroOther(LoadOp ld) {
    return !ld.getOther() || cFloat(ld.getOther()) == 0.0;
  }

  // base = (pid1 / HQ) * sB + head * sH, head = pid1 % HQ (q/o) or
  // (pid1 % HQ) / G (k/v).
  bool decodeHead(Value base, bool kv, Value s[3]) {
    return comm<arith::AddIOp>(base, [&](Value x, Value y) {
      Value bIdx, hIdx;
      bool okB = comm<arith::MulIOp>(x, [&](Value i, Value st) {
        auto dv = i.getDefiningOp<arith::DivSIOp>();
        if (!dv || !isProgramId(dv.getLhs(), 1))
          return false;
        bIdx = i;
        s[0] = st;
        return true;
      });
      bool okH = okB && comm<arith::MulIOp>(y, [&](Value i, Value st) {
        if (!i.getDefiningOp<arith::RemSIOp>() &&
            !i.getDefiningOp<arith::DivSIOp>())
          return false;
        hIdx = i;
        s[1] = st;
        return true;
      });
      if (!okH)
        return false;
      auto dv = bIdx.getDefiningOp<arith::DivSIOp>();
      auto hqC = cInt(dv.getRhs());
      if (!hqC || *hqC <= 0)
        return false;
      pid1_ = dv.getLhs();
      Value rem = hIdx;
      int64_t g = 1;
      if (kv) {
        if (auto gdv = hIdx.getDefiningOp<arith::DivSIOp>()) {
          auto gc = cInt(gdv.getRhs());
          if (!gc || *gc <= 0)
            return false;
          g = *gc;
          rem = gdv.getLhs();
        }
      }
      if (constRhsOf<arith::RemSIOp>(rem, pid1_) != *hqC ||
          (hq_ && hq_ != *hqC) || (kv && grpSeen_ && grpSeen_ != g))
        return false;
      hq_ = *hqC;
      if (kv)
        grp_ = grpSeen_ = g;
      return true;
    });
  }

  bool matchKV() {
    vLd_ = pv_.getRhs().getDefiningOp<LoadOp>();
    if (!vLd_ || !loop_->isAncestor(vLd_) || pv_->hasAttr("transpose_b"))
      return false;
    auto kTy = mlir::cast<RankedTensorType>(kLd_.getType());
    auto vTy = mlir::cast<RankedTensorType>(vLd_.getType());
    bn_ = kTy.getDimSize(0);
    if (kTy.getDimSize(1) != d_ || vTy.getDimSize(0) != bn_ ||
        vTy.getDimSize(1) != d_ || cInt(loop_.getStep()) != bn_)
      return false;
    TileAddr ka, va;
    if (!matchTileAddr(kLd_.getOffset(), d_, ka) ||
        !matchTileAddr(vLd_.getOffset(), d_, va) || ka.rows != va.rows)
      return false;
    rowsK_ = ka.rows;
    if (rowStart(rowsK_, bn_) != loop_.getInductionVar() || !kLd_.getMask() ||
        !vLd_.getMask() || !isZeroOther(kLd_) || !isZeroOther(vLd_))
      return false;
    seqKV_ = rowBound(kLd_.getMask(), rowsK_, 1);
    if (!seqKV_ || rowBound(vLd_.getMask(), rowsK_, 1) != seqKV_)
      return false;
    sK_[2] = ka.rowStride;
    sV_[2] = va.rowStride;
    return decodeHead(ka.base, true, sK_) && decodeHead(va.base, true, sV_);
  }

  Value singleUser(Value v) {
    if (!v || !v.hasOneUse())
      return {};
    Operation *u = *v.getUsers().begin();
    return u->getNumResults() == 1 ? u->getResult(0) : Value();
  }

  void flattenAnd(Value v, SmallVectorImpl<Value> &out) {
    if (auto a = v ? v.getDefiningOp<arith::AndIOp>() : arith::AndIOp()) {
      flattenAnd(a.getLhs(), out);
      flattenAnd(a.getRhs(), out);
      return;
    }
    if (v)
      out.push_back(v);
  }

  bool isExpandedK(Value v) { return expandSrc(peelBcast(v), 0) == rowsK_; }
  bool isExpandedQ(Value v) { return expandSrc(peelBcast(v), 1) == rowsQ_; }

  bool matchValid(Value valid) {
    SmallVector<Value, 4> clauses;
    flattenAnd(valid, clauses);
    bool seenKvBound = false;
    for (Value c : clauses) {
      if (rowBound(c, rowsK_, 0) == seqKV_) {
        if (seenKvBound)
          return false;
        seenKvBound = true;
        continue;
      }
      auto cmp = c.getDefiningOp<arith::CmpIOp>();
      if (!cmp)
        return false;
      Value lhs = cmp.getLhs(), rhs = cmp.getRhs();
      if (cmp.getPredicate() == arith::CmpIPredicate::sge)
        std::swap(lhs, rhs);
      else if (cmp.getPredicate() != arith::CmpIPredicate::sle)
        return false;

      // Clause form 1: k <= q [+ shift] (causal upper bound).
      if (isExpandedK(lhs)) {
        if (causal_)
          return false;
        Value q = peelBcast(rhs);
        if (expandSrc(q, 1) == rowsQ_) {
          causal_ = true;
          continue;
        }
        bool okShift = comm<arith::AddIOp>(q, [&](Value a, Value b) {
          if (expandSrc(a, 1) != rowsQ_ || !splatSrc(b))
            return false;
          shift_ = splatSrc(b);
          causal_ = true;
          return true;
        });
        if (okShift)
          continue;
        return false;
      }

      // Clause form 2: (q - k) <= win (sliding-window lower bound).
      if (auto sub = lhs.getDefiningOp<arith::SubIOp>();
          sub && isExpandedQ(sub.getLhs()) && isExpandedK(sub.getRhs())) {
        Value w = splatSrc(peelBcast(rhs));
        if (!w || winVal_)
          return false;
        winVal_ = w;
        continue;
      }

      // Clause form 3: (q - win) <= k (equivalent sliding-window lower bound).
      if (isExpandedK(rhs)) {
        auto sub = peelBcast(lhs).getDefiningOp<arith::SubIOp>();
        Value w = sub ? splatSrc(peelBcast(sub.getRhs())) : Value();
        if (!sub || !isExpandedQ(sub.getLhs()) || !w || winVal_)
          return false;
        winVal_ = w;
        continue;
      }
      return false;
    }
    return seenKvBound;
  }

  bool matchAlibiTerm(Value v) {
    return comm<arith::MulFOp>(v, [&](Value a, Value b) {
      Value sl = splatSrc(peelBcast(a));
      auto cast = b.getDefiningOp<arith::SIToFPOp>();
      auto sub = cast ? cast.getIn().getDefiningOp<arith::SubIOp>() : arith::SubIOp();
      if (!sl || !sub || !isExpandedK(sub.getLhs()) || !isExpandedQ(sub.getRhs()))
        return false;
      Value raw = sl;
      if (auto ext = raw.getDefiningOp<arith::ExtFOp>())
        raw = ext.getIn();
      auto ld = raw.getDefiningOp<LoadOp>();
      if (!ld || loop_->isAncestor(ld) || ld.getMask() || ld.getOther())
        return false;
      if (constRhsOf<arith::RemSIOp>(ld.getOffset(), pid1_) != hq_)
        return false;
      alibiLd_ = ld;
      alibiSlope_ = sl;
      return true;
    });
  }

  bool matchSoftmax() {
    Block *body = loop_.getBody();
    auto yield = mlir::cast<scf::YieldOp>(body->getTerminator());
    Value s = qk_.getResult();

    // Optional scale: s = s * splat(scale)
    if (Value nxt = singleUser(s); nxt && nxt.getDefiningOp<arith::MulFOp>()) {
      bool ok = comm<arith::MulFOp>(nxt, [&](Value a, Value b) {
        return a == s && splatSrc(b) && (scale_ = splatSrc(b));
      });
      if (!ok || !scale_.getType().isF32())
        return false;
      s = nxt;
    }

    // Optional ALiBi bias: s = s + splat(slope[hq]) * float(k - q)
    if (Value nxt = singleUser(s); nxt && nxt.getDefiningOp<arith::AddFOp>()) {
      bool ok = comm<arith::AddFOp>(nxt, [&](Value a, Value b) {
        return a == s && matchAlibiTerm(b);
      });
      if (!ok)
        return false;
      s = nxt;
    }

    // Optional tanh softcap: s = splat(cap) * tanh(s / splat(cap))
    if (Value divV = singleUser(s); divV && divV.getDefiningOp<arith::DivFOp>()) {
      auto dv = divV.getDefiningOp<arith::DivFOp>();
      Value cap1 = splatSrc(peelBcast(dv.getRhs()));
      Value thV = (dv.getLhs() == s && cap1) ? singleUser(divV) : Value();
      auto th = thV ? thV.getDefiningOp<math::TanhOp>() : math::TanhOp();
      Value mulV = th ? singleUser(thV) : Value();
      Value cap2;
      bool mulOk = mulV && comm<arith::MulFOp>(mulV, [&](Value a, Value b) {
        if (a != thV)
          return false;
        cap2 = splatSrc(peelBcast(b));
        return static_cast<bool>(cap2);
      });
      if (!mulOk || !cap1.getType().isF32())
        return false;
      bool capMatch = (cap1 == cap2);
      if (!capMatch) {
        auto c1 = cFloat(cap1), c2 = cFloat(cap2);
        capMatch = c1 && c2 && *c1 == *c2;
      }
      if (!capMatch)
        return false;
      softcap_ = cap1;
      s = mulV;
    }

    // Ensure every load in the function was accounted for (Q, K, V, optional ALiBi).
    if (loads_.size() != (alibiLd_ ? 4u : 3u))
      return false;

    auto sel = s.hasOneUse() ? mlir::dyn_cast<arith::SelectOp>(*s.getUsers().begin())
                             : arith::SelectOp();
    auto negC = sel ? cFloat(sel.getFalseValue()) : std::nullopt;
    if (!sel || sel.getTrueValue() != s || !negC || *negC > -1.0e29 ||
        !matchValid(sel.getCondition()))
      return false;
    Value sm = sel.getResult();

    ReduceOp rmax, rsum;
    Value pRaw;
    for (Operation *u : sm.getUsers()) {
      if (auto r = mlir::dyn_cast<ReduceOp>(u);
          r && r.getKind() == "max" && r.getAxis() == 1)
        rmax = r;
      else if (auto sub = mlir::dyn_cast<arith::SubFOp>(u);
               sub && sub.getLhs() == sm && sub.getResult().hasOneUse())
        pRaw = singleUser(sub.getResult());
    }
    if (!rmax || !pRaw || !pRaw.getDefiningOp<math::ExpOp>())
      return false;
    auto sub = pRaw.getDefiningOp<math::ExpOp>()
                   .getOperand()
                   .getDefiningOp<arith::SubFOp>();
    Value mNew = expandSrc(peelBcast(sub.getRhs()), 1);
    Value mIter;
    bool mOk = mNew && comm<arith::MaximumFOp>(mNew, [&](Value a, Value b) {
      auto arg = mlir::dyn_cast<BlockArgument>(a);
      if (b != rmax.getResult() || !arg || arg.getOwner() != body)
        return false;
      mIter = a;
      return true;
    });
    if (!mOk)
      return false;
    mIdx_ = mlir::cast<BlockArgument>(mIter).getArgNumber() - 1;

    Value alpha;
    for (Operation *u : mIter.getUsers())
      if (auto sb = mlir::dyn_cast<arith::SubFOp>(u);
          sb && sb.getLhs() == mIter && sb.getRhs() == mNew)
        alpha = singleUser(sb.getResult());
    if (!alpha || !alpha.getDefiningOp<math::ExpOp>())
      return false;

    Value p = pRaw;
    if (auto psel = pRaw.hasOneUse()
                        ? mlir::dyn_cast<arith::SelectOp>(*pRaw.getUsers().begin())
                        : arith::SelectOp()) {
      if (psel.getTrueValue() != pRaw || cFloat(psel.getFalseValue()) != 0.0 ||
          psel.getCondition() != sel.getCondition())
        return false;
      p = psel.getResult();
    }
    for (Operation *u : p.getUsers())
      if (auto r = mlir::dyn_cast<ReduceOp>(u);
          r && r.getKind() == "sum" && r.getAxis() == 1)
        rsum = r;
    if (!rsum || pv_.getLhs() != p)
      return false;

    Value lNew = yield.getOperand(0), lIter;
    for (unsigned i = 0; i < 3; ++i) {
      if (i == mIdx_ || i == accIdx_)
        continue;
      lIdx_ = i;
      lNew = yield.getOperand(i);
      lIter = body->getArgument(i + 1);
    }
    bool lOk = comm<arith::AddFOp>(lNew, [&](Value a, Value b) {
      return b == rsum.getResult() && comm<arith::MulFOp>(a, [&](Value x, Value y) {
               return x == lIter && y == alpha;
             });
    });
    Value accIter = body->getArgument(accIdx_ + 1);
    bool accOk = comm<arith::MulFOp>(pv_.getAcc(), [&](Value a, Value b) {
      return a == accIter && expandSrc(peelBcast(b), 1) == alpha;
    });
    if (!lOk || !accOk || yield.getOperand(mIdx_) != mNew ||
        yield.getOperand(accIdx_) != pv_.getResult())
      return false;

    auto inits = loop_.getInitArgs();
    auto mInit = cFloat(inits[mIdx_]);
    return cFloat(inits[lIdx_]) == 0.0 && cFloat(inits[accIdx_]) == 0.0 &&
           mInit && *mInit <= -1.0e29;
  }

  bool matchEpilogue() {
    Value accF = loop_.getResult(accIdx_), lF = loop_.getResult(lIdx_);
    auto isL = [&](Value v) {
      if (v == lF)
        return true;
      return comm<arith::MaximumFOp>(v, [&](Value a, Value b) {
        auto eps = cFloat(b);
        return a == lF && eps && *eps > 0.0 && *eps < 1.0e-6;
      });
    };
    Value out = store_.getValue();
    bool ok = comm<arith::MulFOp>(out, [&](Value a, Value b) {
      auto inv = expandSrc(peelBcast(b), 1);
      auto dv = inv ? inv.getDefiningOp<arith::DivFOp>() : arith::DivFOp();
      return a == accF && dv && cFloat(dv.getLhs()) == 1.0 && isL(dv.getRhs());
    });
    if (!ok) {
      auto dv = out.getDefiningOp<arith::DivFOp>();
      ok = dv && dv.getLhs() == accF && isL(expandSrc(peelBcast(dv.getRhs()), 1));
    }
    TileAddr oa;
    if (!ok || !matchTileAddr(store_.getOffset(), d_, oa) || oa.rows != rowsQ_ ||
        !store_.getMask() || rowBound(store_.getMask(), rowsQ_, 1) != seqQ_)
      return false;
    sO_[2] = oa.rowStride;
    return decodeHead(oa.base, false, sO_);
  }

  // Loop lower bound is 0 or the sliding-window floor max(0, m0 - win)
  // (optionally rounded down to a multiple of BN); upper bound is seq_kv or
  // the causal frontier min(seq_kv, [max(0,)] m0 + BM [+ shift]).
  bool matchWindowFloor(Value v) {
    auto isMaxZeroSub = [&](Value x) {
      return comm<arith::MaxSIOp>(x, [&](Value a, Value z) {
        if (cInt(z) != 0)
          return false;
        auto sub = a.getDefiningOp<arith::SubIOp>();
        return sub && sub.getLhs() == mStart_ && sub.getRhs() == winVal_;
      });
    };
    if (isMaxZeroSub(v))
      return true;
    // ((max(0, m0 - win) / bn) * bn)
    bool divMul = comm<arith::MulIOp>(v, [&](Value a, Value b) {
      if (cInt(b) != bn_)
        return false;
      auto dv = a.getDefiningOp<arith::DivSIOp>();
      return dv && cInt(dv.getRhs()) == bn_ && isMaxZeroSub(dv.getLhs());
    });
    if (divMul)
      return true;
    // max(0, m0 - win) & ~(bn - 1)
    return comm<arith::AndIOp>(v, [&](Value a, Value b) {
      return cInt(b) == ~(bn_ - 1) && isMaxZeroSub(a);
    });
  }

  bool matchBounds() {
    Value lb = loop_.getLowerBound();
    bool lbOk = (cInt(lb) == 0) || (winVal_ && matchWindowFloor(lb));
    if (!lbOk)
      return false;

    Value ub = loop_.getUpperBound();
    if (ub == seqKV_)
      return true;
    auto checkFrontier = [&](Value x) {
      SmallVector<Value, 4> leaves;
      int64_t cst = 0;
      flattenAdd(x, leaves, cst);
      int64_t wantCst = bm_ + (shift_ ? cInt(shift_).value_or(0) : 0);
      bool shiftLeaf = shift_ && !cInt(shift_);
      return causal_ && cst == wantCst &&
             leaves.size() == (shiftLeaf ? 2u : 1u) &&
             llvm::is_contained(leaves, mStart_) &&
             (!shiftLeaf || llvm::is_contained(leaves, shift_));
    };
    return comm<arith::MinSIOp>(ub, [&](Value a, Value b) {
      if (a != seqKV_)
        return false;
      if (checkFrontier(b))
        return true;
      return comm<arith::MaxSIOp>(b, [&](Value x, Value z) {
        return cInt(z) == 0 && checkFrontier(x);
      });
    });
  }

  std::optional<std::string> L(Value v) { return resolveScalarLong(v, slots_); }

  std::optional<LiftedAttnFwdSpec> buildSpec() {
    LiftedAttnFwdSpec sp;
    auto qa = resolvePtrArg(qLd_.getBase()), ka = resolvePtrArg(kLd_.getBase());
    auto va = resolvePtrArg(vLd_.getBase()), oa = resolvePtrArg(store_.getBase());
    if (!qa || !ka || !va || !oa)
      return std::nullopt;
    sp.qArg = *qa;
    sp.kArg = *ka;
    sp.vArg = *va;
    sp.oArg = *oa;
    auto lq = L(seqQ_), lkv = L(seqKV_);
    if (!lq || !lkv)
      return std::nullopt;
    sp.lqExpr = *lq;
    sp.lkvExpr = *lkv;
    if (scale_) {
      if (auto c = cFloat(scale_))
        sp.scaleExpr = formatExactFloatLiteral(*c);
      else if (auto arg = mlir::dyn_cast<BlockArgument>(scale_);
               arg && arg.getOwner() == &fn_.front() &&
               arg.getArgNumber() < slots_.size())
        sp.scaleExpr = slots_[arg.getArgNumber()].name;
      else
        return std::nullopt;
    } else {
      sp.scaleExpr = "1.0f";
    }
    if (alibiLd_) {
      auto aa = resolvePtrArg(alibiLd_.getBase());
      if (!aa)
        return std::nullopt;
      sp.alibiArg = *aa;
    }
    if (softcap_) {
      if (auto c = cFloat(softcap_)) {
        if (*c <= 0.0)
          return std::nullopt;
        sp.softcapExpr = formatExactFloatLiteral(*c);
      } else if (auto arg = mlir::dyn_cast<BlockArgument>(softcap_);
                 arg && arg.getOwner() == &fn_.front() &&
                 arg.getArgNumber() < slots_.size()) {
        sp.softcapExpr = slots_[arg.getArgNumber()].name;
      } else {
        return std::nullopt;
      }
    }
    if (winVal_) {
      auto we = L(winVal_);
      if (!we)
        return std::nullopt;
      sp.windowExpr = *we;
    }
    sp.causal = causal_;
    if (causal_) {
      auto sub = shift_ ? shift_.getDefiningOp<arith::SubIOp>() : arith::SubIOp();
      if (!shift_)
        sp.causalShiftExpr = "0L";
      else if (sub && sub.getLhs() == seqKV_ && sub.getRhs() == seqQ_)
        sp.causalShiftExpr = "m1_Lkv - m1_Lq";
      else if (auto e = L(shift_))
        sp.causalShiftExpr = *e;
      else
        return std::nullopt;
    }
    std::string ds = std::to_string(d_) + "L";
    std::string hq = std::to_string(hq_) + "L";
    std::string hkv = std::to_string(hq_ / grp_) + "L";
    std::string guard;
    auto side = [&](Value s[3], std::string &base, std::string &rs,
                    const char *headIdx, const std::string &heads,
                    const char *len) -> bool {
      auto sb = L(s[0]), sh = L(s[1]), sr = L(s[2]);
      if (!sb || !sh || !sr)
        return false;
      base = "m1_b * " + *sb + " + " + headIdx + " * " + *sh;
      rs = *sr;
      std::string g = *sr + " == " + ds + " && " + *sh + " == " + len + " * " +
                      ds + " && " + *sb + " == " + heads + " * " + len + " * " + ds;
      guard = guard.empty() ? g : (guard + " && " + g);
      return true;
    };
    if (!side(sQ_, sp.qBaseExpr, sp.qRsExpr, "m1_hq", hq, "m1_Lq") ||
        !side(sK_, sp.kBaseExpr, sp.kRsExpr, "m1_hkv", hkv, "m1_Lkv") ||
        !side(sV_, sp.vBaseExpr, sp.vRsExpr, "m1_hkv", hkv, "m1_Lkv") ||
        !side(sO_, sp.oBaseExpr, sp.oRsExpr, "m1_hq", hq, "m1_Lq"))
      return std::nullopt;
    sp.contigGuard = guard;
    sp.headDim = d_;
    sp.numQHeads = hq_;
    sp.kvGroupSize = grp_;
    sp.bm = static_cast<uint32_t>(bm_);
    sp.bn = static_cast<uint32_t>(bn_);
    sp.numSg = 4u;
    if (auto nw = fn_->getAttrOfType<IntegerAttr>("tenon.num_warps");
        nw && nw.getInt() > 0)
      sp.numSg = static_cast<uint32_t>(nw.getInt());
    return sp;
  }
};

bool liftDisabled(const CompileOptions &opts) {
  const char *env = std::getenv("TENON_M1_TILE_DISABLE_ATTN_LIFT");
  if (env && env[0] != '\0' && env[0] != '0')
    return true;
  auto ov = lookupPassOverrideBool(opts.pass_overrides, "attn_idiom_lift");
  return ov && !*ov;
}

} // namespace

std::optional<TranslateResult>
tryLiftOnlineAttentionFunc(func::FuncOp funcOp, const CompileOptions &opts) {
  if (liftDisabled(opts))
    return std::nullopt;
  auto spec = Lifter(funcOp).run();
  if (!spec)
    return std::nullopt;
  return emitLiftedAttnFwd(funcOp, *spec, opts);
}

} // namespace tenon::m1::detail
