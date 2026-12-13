#include "MslKAlgebraGemmTranslator.hpp"
#include "MslBuilder.hpp"

#include "tenon-mlir/Dialects/TenonHL/TenonHLOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "llvm/ADT/DenseMap.h"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace mlir;
using namespace mlir::tenon::hl;

namespace tenon::m1::detail {

namespace {

enum DepFlag : uint8_t { kIv = 1, kP0 = 2, kP1 = 4, kP2 = 8 };

static const char *axisComp(uint32_t ax) { return ax == 0 ? "x" : (ax == 1 ? "y" : "z"); }
static uint32_t dtypeBytes(ScalarDType dt) { return dt == ScalarDType::F16 ? 2u : (dt == ScalarDType::I64 ? 8u : 4u); }
static bool isFloatDType(ScalarDType dt) { return dt == ScalarDType::F32 || dt == ScalarDType::F16; }
static std::string packedVec4(ScalarDType dt) { return dt == ScalarDType::F16 ? "packed_half4" : "packed_float4"; }
static std::string vec4Ty(ScalarDType dt) { return dt == ScalarDType::F16 ? "half4" : "float4"; }
static std::string sgmmTy(ScalarDType dt) { return dt == ScalarDType::F16 ? "simdgroup_half8x8" : "simdgroup_float8x8"; }

struct FusedTailSpec {
  std::string kind = "none";
  int64_t kernelSize = 1, stride = 1;
  double postScale = 1.0;
};

static bool isSupportedSgmmTail(StringRef k) {
  return k == "row_sum" || k == "row_mean" || k == "row_max" || k == "row_min" ||
         k == "row_logsumexp" || k == "pool1d_max" || k == "pool1d_avg";
}
static bool isPool1dTail(StringRef k) { return k == "pool1d_max" || k == "pool1d_avg"; }

static bool parseFusedTailAttr(func::FuncOp fn, FusedTailSpec &out) {
  auto d = fn->getAttrOfType<DictionaryAttr>("tenon.fused_tail");
  if (!d) return false;
  auto k = d.getAs<StringAttr>("kind");
  if (!k) return false;
  std::string kind = toLowerSnake(k.getValue());
  if (kind.empty() || kind == "none") return false;
  out.kind = kind;
  if (auto ia = d.getAs<IntegerAttr>("kernel_size")) out.kernelSize = ia.getInt();
  if (auto ia = d.getAs<IntegerAttr>("stride")) out.stride = ia.getInt();
  if (auto fa = d.getAs<FloatAttr>("post_scale")) out.postScale = fa.getValueAsDouble();
  return true;
}

// ============================================================================
// Section 1: Compact MLIR Scalar / Affine / Mask / DotPlan Analysis
// ============================================================================

struct ScalarInfo {
  bool valid = false;
  uint8_t flags = 0;
  std::string expr;
  std::optional<int64_t> constI64;
  std::optional<uint32_t> pidAx;
  int64_t pidSc = 0, pidOff = 0;
  bool ivLin = false;
  int64_t ivSc = 0, ivOff = 0;
};

class MlirScalarAnalyzer {
public:
  MlirScalarAnalyzer(func::FuncOp fn, const std::vector<ParamSlot> &slots, Value iv) {
    for (unsigned i = 0; i < fn.getNumArguments() && i < slots.size(); ++i)
      if (!slots[i].is_pointer)
        cache_[fn.getArgument(i)] = ScalarInfo{true, 0, slots[i].name, std::nullopt, std::nullopt, 0, 0, false, 0, 0};
    if (iv)
      cache_[iv] = ScalarInfo{true, kIv, "t_iv", std::nullopt, std::nullopt, 0, 0, true, 1, 0};
  }

  ScalarInfo analyze(Value v) {
    if (!v) return {};
    if (auto it = cache_.find(v); it != cache_.end()) return it->second;
    if (mlir::isa<ShapedType>(v.getType())) return cache_[v] = {};
    Operation *op = v.getDefiningOp();
    if (!op) return cache_[v] = {};
    ScalarInfo r;
    Type ty = v.getType();

    if (auto cst = mlir::dyn_cast<arith::ConstantOp>(op)) {
      r.valid = true;
      r.expr = formatConstantAttr(cst.getValue(), ty);
      if (auto ia = mlir::dyn_cast<IntegerAttr>(cst.getValue())) r.constI64 = ia.getInt();
      else if (auto ba = mlir::dyn_cast<BoolAttr>(cst.getValue())) r.constI64 = ba.getValue() ? 1 : 0;
    } else if (auto pid = mlir::dyn_cast<ProgramIdOp>(op)) {
      uint32_t ax = static_cast<uint32_t>(pid.getAxis());
      r.valid = true;
      r.flags = ax == 0 ? kP0 : (ax == 1 ? kP1 : kP2);
      r.expr = mlirElemTypeToMsl(ty) + "(tenon_gid." + axisComp(ax) + ")";
      r.pidAx = ax; r.pidSc = 1;
    } else if (auto np = mlir::dyn_cast<NumProgramsOp>(op)) {
      r.valid = true;
      r.expr = mlirElemTypeToMsl(ty) + "(tenon_npg." + axisComp(static_cast<uint32_t>(np.getAxis())) + ")";
    } else if (mlir::isa<arith::ExtSIOp, arith::ExtUIOp, arith::TruncIOp, arith::IndexCastOp>(op)) {
      ScalarInfo s = analyze(op->getOperand(0));
      if (s.valid) { r = s; r.expr = mlirElemTypeToMsl(ty) + "(" + s.expr + ")"; }
    } else if (auto sel = mlir::dyn_cast<arith::SelectOp>(op)) {
      auto c = analyze(sel.getCondition()), t = analyze(sel.getTrueValue()), f = analyze(sel.getFalseValue());
      if (c.valid && t.valid && f.valid) {
        r.valid = true; r.flags = c.flags | t.flags | f.flags;
        r.expr = "(" + c.expr + " ? " + t.expr + " : " + f.expr + ")";
      }
    } else if (op->getNumOperands() == 2) {
      auto l = analyze(op->getOperand(0)), rv = analyze(op->getOperand(1));
      if (!l.valid || !rv.valid) return cache_[v] = {};
      r.flags = l.flags | rv.flags;
      auto propAdd = [&](int64_t sgn) {
        if (l.pidAx && rv.constI64) { r.pidAx = l.pidAx; r.pidSc = l.pidSc; r.pidOff = l.pidOff + sgn * *rv.constI64; }
        else if (sgn > 0 && rv.pidAx && l.constI64) { r.pidAx = rv.pidAx; r.pidSc = rv.pidSc; r.pidOff = rv.pidOff + *l.constI64; }
        if (l.ivLin && rv.constI64) { r.ivLin = true; r.ivSc = l.ivSc; r.ivOff = l.ivOff + sgn * *rv.constI64; }
        else if (sgn > 0 && rv.ivLin && l.constI64) { r.ivLin = true; r.ivSc = rv.ivSc; r.ivOff = rv.ivOff + *l.constI64; }
      };
      auto propMul = [&](const ScalarInfo &b, int64_t sc) {
        if (b.pidAx) { r.pidAx = b.pidAx; r.pidSc = b.pidSc * sc; r.pidOff = b.pidOff * sc; }
        if (b.ivLin) { r.ivLin = true; r.ivSc = b.ivSc * sc; r.ivOff = b.ivOff * sc; }
      };
      const char *sym = nullptr;
      if (mlir::isa<arith::AddIOp>(op)) { sym = " + "; if (l.constI64 && rv.constI64) r.constI64 = *l.constI64 + *rv.constI64; propAdd(1); }
      else if (mlir::isa<arith::SubIOp>(op)) { sym = " - "; if (l.constI64 && rv.constI64) r.constI64 = *l.constI64 - *rv.constI64; propAdd(-1); }
      else if (mlir::isa<arith::MulIOp>(op)) {
        sym = " * ";
        if (l.constI64 && rv.constI64) r.constI64 = *l.constI64 * *rv.constI64;
        if (rv.constI64) propMul(l, *rv.constI64);
        else if (l.constI64) propMul(rv, *l.constI64);
      } else if (mlir::isa<arith::ShLIOp>(op)) {
        sym = " << ";
        if (rv.constI64 && *rv.constI64 >= 0 && *rv.constI64 <= 30) {
          int64_t sc = int64_t(1) << *rv.constI64;
          if (l.constI64) r.constI64 = *l.constI64 * sc;
          propMul(l, sc);
        }
      } else if (mlir::isa<arith::MinSIOp, arith::MinUIOp>(op)) {
        r.valid = true; r.expr = "min(" + l.expr + ", " + rv.expr + ")";
        if (l.constI64 && rv.constI64) r.constI64 = std::min(*l.constI64, *rv.constI64);
      } else if (mlir::isa<arith::MaxSIOp, arith::MaxUIOp>(op)) {
        r.valid = true; r.expr = "max(" + l.expr + ", " + rv.expr + ")";
        if (l.constI64 && rv.constI64) r.constI64 = std::max(*l.constI64, *rv.constI64);
      } else if (mlir::isa<arith::DivSIOp, arith::DivUIOp>(op)) {
        sym = " / "; if (l.constI64 && rv.constI64 && *rv.constI64 != 0) r.constI64 = *l.constI64 / *rv.constI64;
      } else if (mlir::isa<arith::RemSIOp, arith::RemUIOp>(op)) {
        sym = " % "; if (l.constI64 && rv.constI64 && *rv.constI64 != 0) r.constI64 = *l.constI64 % *rv.constI64;
      } else if (mlir::isa<arith::AndIOp>(op)) sym = " & ";
      else if (mlir::isa<arith::OrIOp>(op)) sym = " | ";
      else if (mlir::isa<arith::XOrIOp>(op)) sym = " ^ ";
      else if (mlir::isa<arith::ShRSIOp, arith::ShRUIOp>(op)) sym = " >> ";
      else if (auto cmp = mlir::dyn_cast<arith::CmpIOp>(op)) {
        switch (cmp.getPredicate()) {
        case arith::CmpIPredicate::eq: sym = " == "; break;
        case arith::CmpIPredicate::ne: sym = " != "; break;
        case arith::CmpIPredicate::slt: case arith::CmpIPredicate::ult: sym = " < "; break;
        case arith::CmpIPredicate::sle: case arith::CmpIPredicate::ule: sym = " <= "; break;
        case arith::CmpIPredicate::sgt: case arith::CmpIPredicate::ugt: sym = " > "; break;
        case arith::CmpIPredicate::sge: case arith::CmpIPredicate::uge: sym = " >= "; break;
        }
      }
      if (sym) { r.valid = true; r.expr = "(" + l.expr + sym + rv.expr + ")"; }
    }
    return cache_[v] = r;
  }

private:
  llvm::DenseMap<Value, ScalarInfo> cache_;
};

struct Affine1D {
  bool valid = false, hasArange = false, hasOuter = false, ivLin = false;
  uint8_t flags = 0;
  int64_t arStart = 0, arEnd = 0, ivSc = 0, ivOff = 0, pidSc = 0, pidOff = 0;
  std::string base = "0", stride = "1", unscaled = "0";
  std::optional<int64_t> strideC;
  std::optional<uint32_t> pidAx;
};

struct Affine2D {
  bool valid = false, scPid2 = false;
  std::string scOff = "0";
  Affine1D row, col;
};

class MlirAffineAnalyzer {
public:
  MlirAffineAnalyzer(MlirScalarAnalyzer &sa, scf::ForOp forOp) : sa_(sa), forOp_(forOp) {}

  std::optional<int64_t> scalarConst(Value v) {
    if (!v) return std::nullopt;
    if (!mlir::isa<ShapedType>(v.getType())) return sa_.analyze(v).constI64;
    if (auto sp = v.getDefiningOp<SplatOp>()) return sa_.analyze(sp.getInput()).constI64;
    if (auto cst = v.getDefiningOp<arith::ConstantOp>())
      if (auto d = mlir::dyn_cast<DenseElementsAttr>(cst.getValue()); d && d.isSplat() && mlir::isa<IntegerType>(d.getElementType()))
        return d.getSplatValue<llvm::APInt>().getSExtValue();
    return std::nullopt;
  }

  static Affine1D fromScalar(const ScalarInfo &s) {
    Affine1D o;
    if (!s.valid) return o;
    o.valid = true; o.flags = s.flags; o.base = s.expr; o.stride = "0"; o.strideC = 0;
    o.ivLin = s.ivLin; o.ivSc = s.ivSc; o.ivOff = s.ivOff;
    o.pidAx = s.pidAx; o.pidSc = s.pidSc; o.pidOff = s.pidOff;
    return o;
  }

  static Affine1D scale1D(Affine1D a, const std::string &scE, std::optional<int64_t> scC) {
    if (!a.hasArange) return a;
    if (!a.hasOuter && a.strideC == 1) {
      a.hasOuter = true; a.unscaled = a.base; a.stride = scE; a.strideC = scC;
    } else {
      a.stride = "(" + a.stride + " * " + scE + ")";
      a.strideC = (a.strideC && scC) ? std::optional<int64_t>(*a.strideC * *scC) : std::nullopt;
    }
    a.base = (a.base == "0") ? "0" : ("(" + a.base + " * " + scE + ")");
    return a;
  }

  Affine1D analyze1D(Value v) {
    if (!v) return {};
    if (auto it = c1_.find(v); it != c1_.end()) return it->second;
    if (!mlir::isa<ShapedType>(v.getType())) return c1_[v] = fromScalar(sa_.analyze(v));
    auto rtt = mlir::dyn_cast<RankedTensorType>(v.getType());
    Operation *op = v.getDefiningOp();
    if (!rtt || rtt.getRank() != 1 || !op) return c1_[v] = {};

    Affine1D out;
    if (auto ar = mlir::dyn_cast<ArangeOp>(op)) {
      out.valid = out.hasArange = true; out.arStart = ar.getStart(); out.arEnd = ar.getEnd(); out.strideC = 1;
    } else if (auto sp = mlir::dyn_cast<SplatOp>(op)) {
      out = fromScalar(sa_.analyze(sp.getInput()));
    } else if (mlir::isa<arith::ConstantOp>(op)) {
      if (auto sc = scalarConst(v)) { ScalarInfo s; s.valid = true; s.constI64 = *sc; s.expr = std::to_string(*sc); out = fromScalar(s); }
    } else if (mlir::isa<arith::ExtSIOp, arith::ExtUIOp, arith::TruncIOp>(op)) {
      out = analyze1D(op->getOperand(0));
    } else if (mlir::isa<arith::AddIOp, arith::SubIOp>(op)) {
      bool isAdd = mlir::isa<arith::AddIOp>(op);
      auto l = analyze1D(op->getOperand(0)), r = analyze1D(op->getOperand(1));
      if (!l.valid || !r.valid || (l.hasArange && r.hasArange) || (!isAdd && r.hasArange)) return c1_[v] = {};
      const Affine1D &ar = l.hasArange ? l : r, &sc = l.hasArange ? r : l;
      out = ar; out.flags = l.flags | r.flags;
      out.base = (l.base == "0" && isAdd) ? r.base : (r.base == "0" ? l.base : ("(" + l.base + (isAdd ? " + " : " - ") + r.base + ")"));
      if (!ar.hasOuter && ar.hasArange && sc.base != "0") {
        out.unscaled = out.base;
        if (!ar.ivLin && sc.ivLin && isAdd) { out.ivLin = true; out.ivSc = sc.ivSc; out.ivOff = sc.ivOff; } else out.ivLin = false;
        if (!ar.pidAx && sc.pidAx && isAdd) { out.pidAx = sc.pidAx; out.pidSc = sc.pidSc; out.pidOff = sc.pidOff; } else out.pidAx.reset();
      }
    } else if (mlir::isa<arith::MulIOp, arith::ShLIOp>(op)) {
      bool isShl = mlir::isa<arith::ShLIOp>(op);
      auto l = analyze1D(op->getOperand(0)), r = analyze1D(op->getOperand(1));
      if (!l.valid || !r.valid || (l.hasArange && r.hasArange) || (isShl && !l.hasArange)) return c1_[v] = {};
      const Affine1D &ar = l.hasArange ? l : r, &sc = l.hasArange ? r : l;
      if (!ar.hasArange || (sc.flags & kIv)) return c1_[v] = {};
      auto scC = scalarConst(op->getOperand(l.hasArange ? 1 : 0));
      std::string scE = sc.base;
      if (isShl) { if (!scC || *scC < 0 || *scC > 30) return c1_[v] = {}; scC = int64_t(1) << *scC; scE = std::to_string(*scC); }
      out = scale1D(ar, scE, scC);
      out.flags = l.flags | r.flags;
    }
    return c1_[v] = out;
  }

  Affine2D analyze2D(Value v) {
    if (!v) return {};
    if (auto it = c2_.find(v); it != c2_.end()) return it->second;
    Affine2D out;
    if (forOp_) {
      auto iargs = forOp_.getRegionIterArgs();
      for (unsigned i = 0; i < iargs.size(); ++i) {
        if (iargs[i] != v) continue;
        Affine2D init = analyze2D(forOp_.getInitArgs()[i]);
        auto yld = mlir::dyn_cast<scf::YieldOp>(forOp_.getBody()->getTerminator());
        auto add = (yld && i < yld.getNumOperands()) ? yld.getOperand(i).getDefiningOp<arith::AddIOp>() : arith::AddIOp();
        ScalarInfo st = sa_.analyze(forOp_.getStep());
        if (!init.valid || !add || (add.getLhs() != v && add.getRhs() != v) || !st.valid || !st.constI64 || *st.constI64 <= 0)
          return c2_[v] = {};
        out = init;
        auto setIv = [&](Affine1D &ax) {
          int64_t sc = (*st.constI64 == 1) ? ax.arEnd : 1;
          ax.flags |= kIv; ax.ivLin = true; ax.ivSc = sc; ax.ivOff = 0;
          ax.unscaled = (sc == 1) ? "t_iv" : ("(t_iv * " + std::to_string(sc) + ")");
          ax.base = "(" + ax.unscaled + " * " + ax.stride + ")";
        };
        if (out.col.hasArange && !(out.col.flags & (kIv | kP0 | kP1))) setIv(out.col);
        else if (out.row.hasArange && !(out.row.flags & (kIv | kP0 | kP1))) setIv(out.row);
        else if (out.col.hasArange && !(out.col.flags & kIv)) setIv(out.col);
        else if (out.row.hasArange && !(out.row.flags & kIv)) setIv(out.row);
        else out.valid = false;
        return c2_[v] = out;
      }
    }
    if (!mlir::isa<ShapedType>(v.getType())) {
      ScalarInfo s = sa_.analyze(v);
      if (s.valid) { out.valid = true; out.scOff = s.expr; out.scPid2 = (s.flags & kP2) != 0; }
      return c2_[v] = out;
    }
    Operation *op = v.getDefiningOp();
    if (!op) return c2_[v] = {};
    if (mlir::isa<arith::ExtSIOp, arith::ExtUIOp, arith::TruncIOp>(op)) return c2_[v] = analyze2D(op->getOperand(0));
    if (auto sp = mlir::dyn_cast<SplatOp>(op)) {
      ScalarInfo s = sa_.analyze(sp.getInput());
      if (s.valid) { out.valid = true; out.scOff = s.expr; out.scPid2 = (s.flags & kP2) != 0; }
    } else if (mlir::isa<arith::ConstantOp>(op)) {
      if (auto sc = scalarConst(v)) { out.valid = true; out.scOff = std::to_string(*sc); }
    } else if (auto ed = mlir::dyn_cast<ExpandDimsOp>(op)) {
      auto ty = mlir::dyn_cast<RankedTensorType>(ed.getInput().getType());
      if (ty && ty.getRank() == 1) {
        Affine1D a1 = analyze1D(ed.getInput());
        if (a1.valid && (ed.getAxis() == 0 || ed.getAxis() == 1)) {
          out.valid = true; (ed.getAxis() == 1 ? out.row : out.col) = a1;
        }
      }
    } else if (auto bc = mlir::dyn_cast<BroadcastOp>(op)) {
      out = analyze2D(bc.getInput());
    } else if (mlir::isa<arith::AddIOp>(op)) {
      auto l = analyze2D(op->getOperand(0)), r = analyze2D(op->getOperand(1));
      if (!l.valid || !r.valid) return c2_[v] = {};
      auto merge = [](const Affine1D &a, const Affine1D &b, Affine1D &d) {
        if (a.valid && b.valid) { if (a.hasArange && b.hasArange) return false; d = a.hasArange ? a : b; }
        else d = a.valid ? a : b;
        return true;
      };
      out.valid = merge(l.row, r.row, out.row) && merge(l.col, r.col, out.col);
      out.scPid2 = l.scPid2 || r.scPid2;
      out.scOff = l.scOff == "0" ? r.scOff : (r.scOff == "0" ? l.scOff : ("(" + l.scOff + " + " + r.scOff + ")"));
    } else if (mlir::isa<arith::MulIOp, arith::ShLIOp>(op)) {
      bool isShl = mlir::isa<arith::ShLIOp>(op);
      auto l = analyze2D(op->getOperand(0)), r = analyze2D(op->getOperand(1));
      bool lh = l.row.hasArange || l.col.hasArange, rh = r.row.hasArange || r.col.hasArange;
      if (!l.valid || !r.valid || lh == rh || (isShl && !lh)) return c2_[v] = {};
      const Affine2D &ax = lh ? l : r, &sc = lh ? r : l;
      if (sc.row.valid || sc.col.valid || sc.scOff == "0") return c2_[v] = {};
      auto scC = scalarConst(op->getOperand(lh ? 1 : 0));
      std::string scE = sc.scOff;
      if (isShl) { if (!scC || *scC < 0 || *scC > 30) return c2_[v] = {}; scC = int64_t(1) << *scC; scE = std::to_string(*scC); }
      out = ax;
      if (out.row.hasArange) out.row = scale1D(out.row, scE, scC);
      if (out.col.hasArange) out.col = scale1D(out.col, scE, scC);
      if (out.scOff != "0") out.scOff = "(" + out.scOff + " * " + scE + ")";
    }
    return c2_[v] = out;
  }

private:
  MlirScalarAnalyzer &sa_;
  scf::ForOp forOp_;
  llvm::DenseMap<Value, Affine1D> c1_;
  llvm::DenseMap<Value, Affine2D> c2_;
};

struct MaskBounds {
  std::optional<std::string> mUp, nUp, kUp, kLo;
  std::string tri;
};
enum class AxisTag { Unk, RowM, ColN, AxisK };

static AxisTag classifyAxis(MlirAffineAnalyzer &aa, Value v, const Affine1D &mR,
                            const Affine1D &nR, const Affine1D &kR, bool *ivOut = nullptr) {
  while (v && mlir::isa<ShapedType>(v.getType())) {
    if (auto bc = v.getDefiningOp<BroadcastOp>()) v = bc.getInput();
    else if (auto ed = v.getDefiningOp<ExpandDimsOp>()) v = ed.getInput();
    else break;
  }
  Affine1D a = aa.analyze1D(v);
  if (!a.valid || !a.hasArange) return AxisTag::Unk;
  if (ivOut) *ivOut = (a.flags & kIv) != 0;
  auto eq = [](const Affine1D &x, const Affine1D &r) {
    return x.arEnd == r.arEnd && x.unscaled == r.unscaled &&
           (x.flags & (kIv | kP0 | kP1)) == (r.flags & (kIv | kP0 | kP1)) &&
           (x.base == r.unscaled || x.base == r.base);
  };
  if (eq(a, mR)) return AxisTag::RowM;
  if (eq(a, nR)) return AxisTag::ColN;
  if (a.arEnd == kR.arEnd && (((a.flags & kIv) == (kR.flags & kIv)) || ((kR.flags & kIv) && !(a.flags & (kIv | kP0 | kP1)))))
    return AxisTag::AxisK;
  return AxisTag::Unk;
}

static bool extractScalarBound(MlirScalarAnalyzer &sa, Value v, std::string &out, bool add1, int64_t ivSubSc) {
  while (v && mlir::isa<ShapedType>(v.getType())) {
    if (auto bc = v.getDefiningOp<BroadcastOp>()) v = bc.getInput();
    else if (auto ed = v.getDefiningOp<ExpandDimsOp>()) v = ed.getInput();
    else if (auto sp = v.getDefiningOp<SplatOp>()) v = sp.getInput();
    else break;
  }
  ScalarInfo s = sa.analyze(v);
  if (s.valid && !(s.flags & kIv)) { out = add1 ? ("(" + s.expr + " + 1)") : s.expr; return true; }
  if (ivSubSc > 0 && v)
    if (auto sub = v.getDefiningOp<arith::SubIOp>()) {
      auto b = sa.analyze(sub.getLhs()), iv = sa.analyze(sub.getRhs());
      if (b.valid && !(b.flags & kIv) && iv.valid && iv.ivLin && iv.ivSc == ivSubSc && iv.ivOff == 0) {
        out = add1 ? ("(" + b.expr + " + 1)") : b.expr;
        return true;
      }
    }
  return false;
}

static bool parseMaskBounds(MlirScalarAnalyzer &sa, MlirAffineAnalyzer &aa, Value v,
                            const Affine1D &mR, const Affine1D &nR, const Affine1D &kR,
                            int64_t kStepE, MaskBounds &out) {
  if (!v) return true;
  if (auto bc = v.getDefiningOp<BroadcastOp>()) return parseMaskBounds(sa, aa, bc.getInput(), mR, nR, kR, kStepE, out);
  if (auto ed = v.getDefiningOp<ExpandDimsOp>()) return parseMaskBounds(sa, aa, ed.getInput(), mR, nR, kR, kStepE, out);
  if (auto a = v.getDefiningOp<arith::AndIOp>())
    return parseMaskBounds(sa, aa, a.getLhs(), mR, nR, kR, kStepE, out) &&
           parseMaskBounds(sa, aa, a.getRhs(), mR, nR, kR, kStepE, out);
  if (auto cmp = v.getDefiningOp<arith::CmpIOp>()) {
    auto p = cmp.getPredicate();
    bool lt = p == arith::CmpIPredicate::slt || p == arith::CmpIPredicate::ult;
    bool le = p == arith::CmpIPredicate::sle || p == arith::CmpIPredicate::ule;
    bool gt = p == arith::CmpIPredicate::sgt || p == arith::CmpIPredicate::ugt;
    bool ge = p == arith::CmpIPredicate::sge || p == arith::CmpIPredicate::uge;
    if (!lt && !le && !gt && !ge) return false;
    bool lIv = false, rIv = false;
    AxisTag lT = classifyAxis(aa, cmp.getLhs(), mR, nR, kR, &lIv);
    AxisTag rT = classifyAxis(aa, cmp.getRhs(), mR, nR, kR, &rIv);
    if (lT == AxisTag::RowM && rT == AxisTag::ColN) { out.tri = le ? "upper_triangular" : (ge ? "lower_triangular" : ""); return !out.tri.empty(); }
    if (lT == AxisTag::ColN && rT == AxisTag::RowM) { out.tri = ge ? "upper_triangular" : (le ? "lower_triangular" : ""); return !out.tri.empty(); }
    auto setB = [&](AxisTag t, Value bv, bool up, bool a1, bool uIv) {
      std::string be;
      if (!extractScalarBound(sa, bv, be, a1, (t == AxisTag::AxisK && !uIv) ? kStepE : 0)) return false;
      if (up) { if (t == AxisTag::RowM) out.mUp = be; else if (t == AxisTag::ColN) out.nUp = be; else out.kUp = be; return true; }
      if (t == AxisTag::AxisK) { out.kLo = be; return true; }
      return false;
    };
    if (lT != AxisTag::Unk && rT == AxisTag::Unk) return (lt || le) ? setB(lT, cmp.getRhs(), true, le, lIv) : setB(lT, cmp.getRhs(), false, gt, lIv);
    if (rT != AxisTag::Unk && lT == AxisTag::Unk) return (gt || ge) ? setB(rT, cmp.getLhs(), true, ge, rIv) : setB(rT, cmp.getLhs(), false, lt, rIv);
  }
  return false;
}

static bool isZeroVal(Value v) {
  if (!v) return false;
  if (auto sp = v.getDefiningOp<SplatOp>()) v = sp.getInput();
  if (auto cst = v.getDefiningOp<arith::ConstantOp>()) {
    if (auto fa = mlir::dyn_cast<FloatAttr>(cst.getValue())) return fa.getValueAsDouble() == 0.0;
    if (auto ia = mlir::dyn_cast<IntegerAttr>(cst.getValue())) return ia.getInt() == 0;
    if (auto d = mlir::dyn_cast<DenseElementsAttr>(cst.getValue()); d && d.isSplat())
      return mlir::isa<FloatType>(d.getElementType()) ? d.getSplatValue<llvm::APFloat>().convertToDouble() == 0.0
                                                      : d.getSplatValue<llvm::APInt>().isZero();
  }
  return false;
}

static Value stripCastPermute(Value v, bool &perm) {
  perm = false;
  for (int d = 0; d < 4 && v; ++d) {
    if (auto *op = v.getDefiningOp()) {
      if (mlir::isa<arith::ExtFOp, arith::TruncFOp>(op)) { v = op->getOperand(0); continue; }
      if (auto p = mlir::dyn_cast<PermuteOp>(op)) {
        auto dims = p.getDims();
        if (dims.size() == 2 && dims[0] == 1 && dims[1] == 0) { perm = !perm; v = p.getInput(); continue; }
        return nullptr;
      }
    }
    break;
  }
  return v;
}

struct DotPlan {
  std::vector<ParamSlot> slots;
  SgmmTileConfig cfg;
  uint32_t numBufs = 1, swizzleW = 8, splitK = 1, pidM = 0, pidN = 1;
  bool swizzleAlongN = true, useTm1 = true, interleaveSgmm = true, useMma2 = false;
  bool simple2d = false, isAtomic = false, clipTriK = false;
  bool aAl16 = false, bAl16 = false, aIdx32 = false, bIdx32 = false;
  bool sAmDiv4 = false, sAkDiv4 = false, sBkDiv4 = false, sBnDiv4 = false;
  ScalarDType aDt = ScalarDType::F32, bDt = ScalarDType::F32, cDt = ScalarDType::F32,
              mmaDt = ScalarDType::F32, accDt = ScalarDType::F32;
  std::string aName, bName, cName, aBatch = "0", bBatch = "0", cBatch = "0";
  std::string sAm = "1", sAk = "1", sBk = "1", sBn = "1", sCm = "1", sCn = "1";
  std::optional<int64_t> cAm, cAk, cBk, cBn, cCm, cCn;
  std::string row0 = "0", col0 = "0", kBegin = "0", kEnd = "0", structure = "dense";
  std::optional<std::string> mBound, nBound, kBound, kLoMask;
  int32_t diagOff = 0, lhsDiag = 0, rhsDiag = 0;
  std::vector<EpilogueStep> epilogue;
  std::optional<FusedTailSpec> tail;
};

static bool matchDotPlan(func::FuncOp fn, DotPlan &p, const CompileOptions &opts) {
  DotOp dotOp; scf::ForOp forOp; Operation *wrOp = nullptr;
  int dC = 0, fC = 0, wC = 0; bool bad = false;
  fn.walk([&](Operation *op) {
    if (mlir::isa<scf::IfOp, ReduceOp, ScanOp, OnlineSoftmaxOp, WelfordNormOp, RowScanOp, PoolOp,
                  FusedLossOp, GroupedGemmOp, QuantDotOp, ImplicitGemmConvOp, FlashAttentionOp>(op)) { bad = true; return; }
    if (auto d = mlir::dyn_cast<DotOp>(op)) { dotOp = d; ++dC; }
    else if (auto f = mlir::dyn_cast<scf::ForOp>(op)) { if (f->getBlock() != &fn.front()) bad = true; forOp = f; ++fC; }
    else if (mlir::isa<StoreOp, AtomicAddOp>(op)) { if (op->getBlock() != &fn.front()) bad = true; wrOp = op; ++wC; }
  });
  if (bad || dC != 1 || fC != 1 || wC != 1 || dotOp->getBlock() != forOp.getBody()) return false;
  auto yld = mlir::dyn_cast<scf::YieldOp>(forOp.getBody()->getTerminator());
  if (!yld) return false;

  Value dotRes = dotOp.getResult(), dotAcc = dotOp.getAcc();
  std::optional<unsigned> accIdx;
  auto iargs = forOp.getRegionIterArgs();
  for (unsigned i = 0; i < iargs.size() && i < yld.getNumOperands(); ++i) {
    if (dotAcc) { if (iargs[i] == dotAcc && yld.getOperand(i) == dotRes) accIdx = i; }
    else if (auto af = yld.getOperand(i).getDefiningOp<arith::AddFOp>())
      if ((af.getLhs() == iargs[i] && af.getRhs() == dotRes) || (af.getRhs() == iargs[i] && af.getLhs() == dotRes))
        accIdx = i;
  }
  if (!accIdx || !isZeroVal(forOp.getInitArgs()[*accIdx])) return false;
  for (unsigned i = 0; i < iargs.size() && i < yld.getNumOperands(); ++i)
    if (i != *accIdx && !yld.getOperand(i).getDefiningOp<arith::AddIOp>()) return false;

  Value accOut = forOp.getResult(*accIdx), epiBase, epiOff, epiVal, epiMask, epiSelC;
  if (auto st = mlir::dyn_cast<StoreOp>(wrOp)) { epiVal = st.getValue(); epiBase = st.getBase(); epiOff = st.getOffset(); epiMask = st.getMask(); }
  else { auto aa = mlir::cast<AtomicAddOp>(wrOp); epiVal = aa.getValue(); epiBase = aa.getBase(); epiOff = aa.getOffset(); epiMask = aa.getMask(); }
  Value curV = epiVal;
  for (int d = 0; d < 3 && curV != accOut; ++d) {
    Operation *vop = curV.getDefiningOp();
    if (!vop) return false;
    if (mlir::isa<arith::ExtFOp, arith::TruncFOp>(vop)) { curV = vop->getOperand(0); continue; }
    if (auto sel = mlir::dyn_cast<arith::SelectOp>(vop); sel && !epiSelC && isZeroVal(sel.getFalseValue())) {
      epiSelC = sel.getCondition(); curV = sel.getTrueValue(); continue;
    }
    return false;
  }
  if (curV != accOut) return false;

  bool pA = false, pB = false;
  Value laR = stripCastPermute(dotOp.getLhs(), pA), lbR = stripCastPermute(dotOp.getRhs(), pB);
  auto la = laR ? laR.getDefiningOp<LoadOp>() : LoadOp(), lb = lbR ? lbR.getDefiningOp<LoadOp>() : LoadOp();
  if (!la || !lb || la->getBlock() != forOp.getBody() || lb->getBlock() != forOp.getBody()) return false;
  for (Operation &op : *forOp.getBody())
    if ((mlir::isa<LoadOp>(&op) && &op != la && &op != lb) || mlir::isa<StoreOp, AtomicAddOp>(&op)) return false;

  auto lty = mlir::dyn_cast<RankedTensorType>(dotOp.getLhs().getType()),
       rty = mlir::dyn_cast<RankedTensorType>(dotOp.getRhs().getType()),
       oty = mlir::dyn_cast<RankedTensorType>(dotRes.getType());
  if (!lty || !rty || !oty || lty.getRank() != 2 || rty.getRank() != 2 || oty.getRank() != 2) return false;
  bool dTa = false, dTb = false;
  if (auto a = dotOp->getAttrOfType<BoolAttr>("transpose_a")) dTa = a.getValue();
  if (auto b = dotOp->getAttrOfType<BoolAttr>("transpose_b")) dTb = b.getValue();
  int64_t bm = dTa ? lty.getDimSize(1) : lty.getDimSize(0), bka = dTa ? lty.getDimSize(0) : lty.getDimSize(1),
          bkb = dTb ? rty.getDimSize(1) : rty.getDimSize(0), bn = dTb ? rty.getDimSize(0) : rty.getDimSize(1);
  if (bka != bkb || bm != oty.getDimSize(0) || bn != oty.getDimSize(1) ||
      bm < 8 || (bm % 8) || bn < 8 || (bn % 8) || bka < 8 || (bka % 8))
    return false;
  if ((la.getOther() && !isZeroVal(la.getOther())) || (lb.getOther() && !isZeroVal(lb.getOther()))) return false;

  auto aA = resolvePtrArg(la.getBase()), bA = resolvePtrArg(lb.getBase()), cA = resolvePtrArg(epiBase);
  if (!aA || !bA || !cA || *aA == *cA || *bA == *cA)
    return false;

  p.slots = buildParamSlots(fn);
  p.slots[*cA].writable = true;
  p.aName = p.slots[*aA].name; p.bName = p.slots[*bA].name; p.cName = p.slots[*cA].name;
  p.aAl16 = (getArgAlignment(fn, *aA) >= 16);
  p.bAl16 = (getArgAlignment(fn, *bA) >= 16);
  p.aIdx32 = isArgIdx32Safe(fn, *aA);
  p.bIdx32 = isArgIdx32Safe(fn, *bA);
  p.aDt = p.slots[*aA].dtype; p.bDt = p.slots[*bA].dtype; p.cDt = p.slots[*cA].dtype;
  p.accDt = mlirTypeToScalarDType(oty.getElementType());
  if (!isFloatDType(p.aDt) || !isFloatDType(p.bDt) || !isFloatDType(p.cDt) || !isFloatDType(p.accDt)) return false;
  if (mlir::isa<AtomicAddOp>(wrOp) && p.cDt != ScalarDType::F32) return false;
  p.mmaDt = (p.aDt == ScalarDType::F16 && p.bDt == ScalarDType::F16) ? ScalarDType::F16 : ScalarDType::F32;

  MlirScalarAnalyzer sa(fn, p.slots, forOp.getInductionVar());
  auto loS = sa.analyze(forOp.getLowerBound()), hiS = sa.analyze(forOp.getUpperBound()), stS = sa.analyze(forOp.getStep());
  if (!loS.valid || !hiS.valid || !stS.valid || !stS.constI64 || *stS.constI64 <= 0) return false;

  MlirAffineAnalyzer aa(sa, forOp);
  auto aAff = aa.analyze2D(la.getOffset()), bAff = aa.analyze2D(lb.getOffset()), cAff = aa.analyze2D(epiOff);
  if (!aAff.valid || !bAff.valid || !cAff.valid) return false;
  p.aBatch = aAff.scOff; p.bBatch = bAff.scOff; p.cBatch = cAff.scOff;

  const Affine1D &aM = (dTa != pA) ? aAff.col : aAff.row, &aK = (dTa != pA) ? aAff.row : aAff.col;
  const Affine1D &bK = (dTb != pB) ? bAff.col : bAff.row, &bN = (dTb != pB) ? bAff.row : bAff.col;
  const Affine1D &cM = cAff.row, &cN = cAff.col;
  if (!aM.hasArange || !aK.hasArange || !bK.hasArange || !bN.hasArange || !cM.hasArange || !cN.hasArange) return false;
  if (aM.arStart || aK.arStart || bK.arStart || bN.arStart || cM.arStart || cN.arStart) return false;
  if (aM.arEnd != bm || cM.arEnd != bm || bN.arEnd != bn || cN.arEnd != bn || aK.arEnd != bka || bK.arEnd != bka) return false;
  if (aM.unscaled != cM.unscaled || bN.unscaled != cN.unscaled || !(aK.flags & kIv) || !(bK.flags & kIv)) return false;

  int64_t kStep = *stS.constI64;
  if (kStep == bka && aK.ivLin && aK.ivSc == 1 && bK.ivLin && bK.ivSc == 1 && aK.ivOff == bK.ivOff) {
    p.kBegin = aK.ivOff ? ("(" + loS.expr + " + " + std::to_string(aK.ivOff) + ")") : loS.expr;
    p.kEnd = aK.ivOff ? ("(" + hiS.expr + " + " + std::to_string(aK.ivOff) + ")") : hiS.expr;
  } else if (kStep == 1 && aK.ivLin && aK.ivSc == bka && bK.ivLin && bK.ivSc == bka && aK.ivOff == bK.ivOff) {
    std::string off = aK.ivOff ? (" + " + std::to_string(aK.ivOff)) : "";
    p.kBegin = "(" + loS.expr + " * " + std::to_string(bka) + off + ")";
    p.kEnd = "(" + hiS.expr + " * " + std::to_string(bka) + off + ")";
  } else return false;

  p.sAm = aM.stride; p.cAm = aM.strideC; p.sAk = aK.stride; p.cAk = aK.strideC;
  p.sBk = bK.stride; p.cBk = bK.strideC; p.sBn = bN.stride; p.cBn = bN.strideC;
  p.sCm = cM.stride; p.cCm = cM.strideC; p.sCn = cN.stride; p.cCn = cN.strideC;
  auto exprDiv4 = [&](const std::string &e, std::optional<int64_t> cVal) -> bool {
    if (cVal) return (*cVal % 4) == 0;
    for (unsigned i = 0; i < fn.getNumArguments() && i < p.slots.size(); ++i)
      if (!p.slots[i].is_pointer && p.slots[i].name == e)
        return getArgDivisibility(fn, i) >= 4;
    return false;
  };
  p.sAmDiv4 = exprDiv4(p.sAm, p.cAm); p.sAkDiv4 = exprDiv4(p.sAk, p.cAk);
  p.sBkDiv4 = exprDiv4(p.sBk, p.cBk); p.sBnDiv4 = exprDiv4(p.sBn, p.cBn);
  p.row0 = cM.hasOuter ? cM.unscaled : cM.base;
  p.col0 = cN.hasOuter ? cN.unscaled : cN.base;
  if (cM.pidAx && cN.pidAx && *cM.pidAx != *cN.pidAx && *cM.pidAx <= 1u && *cN.pidAx <= 1u &&
      cM.pidSc == bm && cN.pidSc == bn && !cM.pidOff && !cN.pidOff) {
    p.simple2d = true; p.pidM = *cM.pidAx; p.pidN = *cN.pidAx;
  }

  MaskBounds mA, mB, mC;
  int64_t ksE = (kStep == 1) ? bka : 1;
  if (!parseMaskBounds(sa, aa, la.getMask(), aM, bN, aK, ksE, mA) ||
      !parseMaskBounds(sa, aa, lb.getMask(), aM, bN, bK, ksE, mB) ||
      !parseMaskBounds(sa, aa, epiMask, cM, cN, aK, ksE, mC) ||
      (epiSelC && !parseMaskBounds(sa, aa, epiSelC, cM, cN, aK, ksE, mC))) return false;
  if ((mA.mUp && mC.mUp && *mA.mUp != *mC.mUp) || (mB.nUp && mC.nUp && *mB.nUp != *mC.nUp) ||
      (mA.kUp && mB.kUp && *mA.kUp != *mB.kUp)) return false;
  p.mBound = mC.mUp ? mC.mUp : mA.mUp; p.nBound = mC.nUp ? mC.nUp : mB.nUp;
  p.kBound = mA.kUp ? mA.kUp : mB.kUp; p.kLoMask = mA.kLo ? mA.kLo : mB.kLo;

  if (auto st = fn->getAttrOfType<DictionaryAttr>("tenon.structure"))
    if (auto k = st.getAs<StringAttr>("kind")) {
      std::string sk = toLowerSnake(k.getValue());
      if (sk == "diagonal" || sk == "causal_mask") return false;
      if (sk == "upper_triangular" || sk == "lower_triangular") {
        p.structure = sk;
        int32_t d = st.getAs<IntegerAttr>("diagonal_offset") ? static_cast<int32_t>(st.getAs<IntegerAttr>("diagonal_offset").getInt()) : 0;
        p.diagOff = d + d; p.lhsDiag = p.rhsDiag = d; p.clipTriK = true;
      }
    }
  if (epiSelC && (p.structure == "dense" || mC.tri != p.structure)) return false;

  parseEpilogueAttr(fn, p.epilogue);
  FusedTailSpec ft;
  if (parseFusedTailAttr(fn, ft)) {
    if (!isSupportedSgmmTail(ft.kind) || p.structure != "dense") return false;
    if (isPool1dTail(ft.kind) && (ft.kernelSize < 1 || ft.stride != ft.kernelSize || (bn % ft.kernelSize))) return false;
    p.tail = ft;
  }

  uint32_t reqSg = static_cast<uint32_t>(std::max<int64_t>(1, (bm / 32) * (bn / 32))), reqSw = 8u, reqSk = 1u;
  bool hasDb = false, expDb = false;
  if (auto ts = fn->getAttrOfType<DictionaryAttr>("tenon.tile_spec")) {
    if (auto a = ts.getAs<IntegerAttr>("num_simdgroups"); a && a.getInt() > 0) reqSg = static_cast<uint32_t>(a.getInt());
    if (auto a = ts.getAs<IntegerAttr>("swizzle_w"); a && a.getInt() > 0) reqSw = static_cast<uint32_t>(a.getInt());
    if (auto a = ts.getAs<IntegerAttr>("split_k"); a && a.getInt() > 0) reqSk = static_cast<uint32_t>(a.getInt());
    if (auto b = ts.getAs<BoolAttr>("double_buffer")) { hasDb = true; expDb = b.getValue(); }
  }
  if (auto ks = fn->getAttrOfType<DictionaryAttr>("kalgebra.schedule")) {
    if (auto a = ks.getAs<IntegerAttr>("num_simdgroups"); a && a.getInt() > 0) reqSg = static_cast<uint32_t>(a.getInt());
    if (auto a = ks.getAs<IntegerAttr>("swizzle_w"); a && a.getInt() > 0) reqSw = static_cast<uint32_t>(a.getInt());
  }

  bool pid2K = ((loS.flags | hiS.flags) & kP2) != 0, pid2Ptr = aAff.scPid2 || bAff.scPid2 || cAff.scPid2;
  if (!pid2K && !pid2Ptr && p.epilogue.empty() && !p.tail && reqSk > 1u) p.splitK = reqSk;
  p.isAtomic = mlir::isa<AtomicAddOp>(wrOp) || (p.splitK > 1u);
  if (p.isAtomic && (!p.epilogue.empty() || p.tail)) return false;

  bool isF16 = (p.mmaDt == ScalarDType::F16);
  std::string err;
  if (!computeSgmmTileConfig(static_cast<uint32_t>(bm), static_cast<uint32_t>(bn), static_cast<uint32_t>(bka),
                             reqSg, isF16, false, 0u, 32768u, p.cfg, err)) return false;
  const auto &c = p.cfg;
  bool tailOk = !p.tail || !isPool1dTail(p.tail->kind) ||
                (p.tail->kernelSize == 1 || p.tail->kernelSize == 2 || p.tail->kernelSize == 4 ||
                 (p.tail->kernelSize >= 8 && ((c.tn * 8u) % static_cast<uint32_t>(p.tail->kernelSize) == 0u)));
  bool shapeOk = (c.bk == 16u) &&
      ((c.bm == 64u && c.bn == 64u && c.numSg == 4u && c.tm == 4u && c.tn == 4u) ||
       (c.bm == 64u && c.bn == 128u && c.numSg == 8u && c.tm == 4u && c.tn == 4u) ||
       (c.bm == 128u && c.bn == 64u && c.numSg == 8u && c.tm == 4u && c.tn == 4u) ||
       (c.bm == 128u && c.bn == 128u && c.numSg == 8u && c.tm == 8u && c.tn == 4u) ||
       (c.bm == 32u && c.bn == 64u && c.numSg == 4u &&
        ((c.tm == 2u && c.tn == 4u) || (c.tm == 4u && c.tn == 2u))) ||
       (c.bm == 64u && c.bn == 32u && c.numSg == 4u &&
        ((c.tm == 4u && c.tn == 2u) || (c.tm == 2u && c.tn == 4u))));
  uint32_t mmaB = dtypeBytes(p.mmaDt), defPad = isF16 ? 8u : 4u;
  uint32_t sgTileB = (c.tm * 8u) * (c.tn * 8u + 4u) * dtypeBytes(p.accDt);
  uint32_t tailB = p.tail ? ((c.tm * 8u) * c.bn * 4u) : 0u;
  bool aCanCm = !(p.cAk == 1) && (!p.cAm || *p.cAm == 1), bCanCm = !(p.cBn == 1) && (!p.cBk || *p.cBk == 1);
  auto calcS = [&](uint32_t nb, uint32_t pad, bool tm1) {
    uint32_t aR = c.bm * (c.bk + pad), aC = (tm1 && aCanCm) ? c.bk * (c.bm + pad) : aR;
    uint32_t bR = c.bk * (c.bn + pad), bC = (tm1 && bCanCm) ? c.bn * (c.bk + pad) : bR;
    return std::max({nb * (std::max(aR, aC) + std::max(bR, bC)) * mmaB, sgTileB, tailB});
  };
  bool wantDb = hasDb ? expDb : (c.bk <= 16u && calcS(2u, defPad, true) <= 20480u);
  if (auto ov = lookupPassOverrideBool(opts.pass_overrides, "gemm_db")) wantDb = *ov;
  bool allowMma2 = true;
  if (auto ov = lookupPassOverrideBool(opts.pass_overrides, "gemm_mma2")) allowMma2 = *ov;

  if (allowMma2 && p.aDt == p.bDt && p.accDt == ScalarDType::F32 && !p.isAtomic && p.structure == "dense" && tailOk && shapeOk && !wantDb) {
    uint32_t aLd = c.bk + defPad, bLd = c.bn + defPad;
    uint32_t m2b = (c.bm * aLd + c.bk * bLd) * mmaB;
    bool saCapOk = true;
    if (p.tail && !isPool1dTail(p.tail->kind) && c.sgN > 1u) {
      bool isLse = (p.tail->kind == "row_logsumexp");
      saCapOk = (c.bm * c.sgN * (isLse ? 2u : 1u) * 4u <= c.bm * aLd * mmaB);
    }
    if (m2b <= 32768u && saCapOk) {
      p.useMma2 = true; p.numBufs = 1u; p.useTm1 = p.interleaveSgmm = false;
      p.cfg.padA = p.cfg.padB = defPad; p.cfg.aLd = aLd; p.cfg.bLd = bLd; p.cfg.smemBytes = m2b;
      p.swizzleW = p.simple2d ? std::max(1u, reqSw) : 1u; p.swizzleAlongN = true;
      return true;
    }
  }
  struct Att { uint32_t nb, pad; bool tm1; };
  std::vector<Att> atts;
  if (wantDb) atts.insert(atts.end(), {{2u, defPad, true}, {2u, defPad, false}, {2u, 0u, true}, {2u, 0u, false}});
  atts.insert(atts.end(), {{1u, defPad, true}, {1u, defPad, false}, {1u, 0u, true}, {1u, 0u, false}});
  for (const auto &a : atts) {
    uint32_t sb = calcS(a.nb, a.pad, a.tm1);
    if (sb <= 32768u) {
      p.numBufs = a.nb; p.cfg.padA = p.cfg.padB = a.pad; p.cfg.aLd = c.bk + a.pad; p.cfg.bLd = c.bn + a.pad;
      p.cfg.smemBytes = sb; p.useTm1 = a.tm1; p.interleaveSgmm = (a.nb == 1u);
      p.swizzleW = p.simple2d ? std::max(1u, reqSw) : 1u; p.swizzleAlongN = (c.bn <= c.bm);
      return true;
    }
  }
  return false;
}

// ============================================================================
// Section 2: Shared Swizzle, Cooperative Load/Store & Prefetched K-Loop
// ============================================================================

static bool isPow2U32(uint32_t x) { return x != 0u && (x & (x - 1u)) == 0u; }
static uint32_t log2Pow2U32(uint32_t x) {
  uint32_t s = 0u;
  while ((x >> s) > 1u) ++s;
  return s;
}

static void emitSwizzle2D(MslBuilder &b, uint32_t pM, uint32_t pN, uint32_t swW,
                          bool alongN, bool serp, uint32_t bm, uint32_t bn) {
  b.line("uint t_num_m = tenon_npg." + std::string(axisComp(pM)) + ", t_num_n = tenon_npg." + axisComp(pN) + ";");
  // Power-of-2 group width (8u for square/tall tiles, 4u for wide-B BN>BM tiles)
  // keeps 8 MB B-panels + 12 MB active A-strips in M1 Max's 48 MB SLC with zero ragged groups.
  uint32_t gwVal = (swW == 8u && alongN && serp) ? ((bn > bm) ? 4u : 8u) : swW;
  b.line("uint t_pid = tenon_gid." + std::string(axisComp(pN)) + " * t_num_m + tenon_gid." + axisComp(pM) + ";");
  auto emitAxisSwizzle = [&](const std::string &numMain, const std::string &numGrp,
                             const std::string &pidMain, const std::string &pidGrp) {
    if (isPow2U32(gwVal)) {
      uint32_t sh = log2Pow2U32(gwVal);
      std::string shS = std::to_string(sh) + "u", gwS = std::to_string(gwVal) + "u", maskS = std::to_string(gwVal - 1u) + "u";
      b.line("uint t_npg = " + numMain + " << " + shS + ", t_gid = t_pid / t_npg, t_fg = t_gid << " + shS +
             ", t_gs = min(" + numGrp + " - t_fg, " + gwS + "), t_rem = t_pid - t_gid * t_npg;");
      b.line("uint " + pidMain + ", " + pidGrp + ";");
      b.line("if (t_gs == " + gwS + ") { " + pidMain + " = t_rem >> " + shS + "; " + pidGrp + " = t_fg + (t_rem & " + maskS + "); } "
             "else { " + pidMain + " = t_rem / t_gs; " + pidGrp + " = t_fg + (t_rem - " + pidMain + " * t_gs); }");
    } else {
      std::string gwS = std::to_string(gwVal) + "u";
      b.line("uint t_npg = " + gwS + " * " + numMain + ", t_gid = t_pid / t_npg, t_fg = t_gid * " + gwS +
             ", t_gs = min(" + numGrp + " - t_fg, " + gwS + "), t_rem = t_pid - t_gid * t_npg;");
      b.line("uint " + pidMain + " = t_rem / t_gs, " + pidGrp + " = t_fg + (t_rem - " + pidMain + " * t_gs);");
    }
    if (serp) b.line("if (t_gid & 1u) " + pidMain + " = " + numMain + " - 1u - " + pidMain + ";");
  };
  if (alongN) emitAxisSwizzle("t_num_m", "t_num_n", "t_pid_m", "t_pid_n");
  else emitAxisSwizzle("t_num_n", "t_num_m", "t_pid_n", "t_pid_m");
  b.line("uint t_row0 = t_pid_m * " + std::to_string(bm) + "u, t_col0 = t_pid_n * " + std::to_string(bn) + "u;");
}

static void emitSerpentineTile(MslBuilder &b, const std::string &idx, const std::string &tM,
                               const std::string &tN, const std::string &pm, const std::string &pn) {
  b.line("uint t_gw = 8u, t_npg = t_gw * " + tN + ", t_gid = " + idx + " / t_npg, t_fm = t_gid * t_gw, t_gsm = min(" + tM + " - t_fm, t_gw), t_rem = " + idx + " % t_npg;");
  b.line(pm + " = t_fm + (t_rem % t_gsm); " + pn + " = t_rem / t_gsm; if (t_gid & 1u) " + pn + " = " + tN + " - 1u - " + pn + ";");
}

static void emitGroupedMInnerTile(MslBuilder &b, const std::string &idx, const std::string &tM,
                                  const std::string &tN, const std::string &pm, const std::string &pn) {
  // M-inner serpentine over 2-tile N-groups (128 cols = 512 KB of W[e] per group)
  // keeps active expert weight strips pinned in M1 Max's L2/SLC across E=4..32.
  b.line("{ uint t_npg_g = " + tM + " << 1u, t_ng = " + idx + " / t_npg_g, t_fn = t_ng << 1u, t_lg = " + idx +
         " - t_ng * t_npg_g; if (t_fn + 1u < " + tN + ") { " + pm + " = t_lg >> 1u; " + pn +
         " = t_fn + ((" + pm + " ^ t_lg) & 1u); } else { " + pm + " = t_lg; " + pn + " = t_fn; } }");
}

static void emitPrefetchedKLoop(
    MslBuilder &b, uint32_t bk, bool usePref, bool trailBar,
    const std::function<void(const std::string &)> &loadA,
    const std::function<void(const std::string &)> &loadB,
    const std::function<void(const std::string &)> &storeA,
    const std::function<void(const std::string &)> &storeB,
    const std::function<void()> &compute,
    const std::function<void()> &setup = nullptr,
    const std::function<void()> &advance = nullptr) {
  if (usePref) {
    b.line("if (t_k0 < t_k_full_end) {"); b.indent();
    if (setup) setup();
    b.line("{"); b.indent();
    loadA("t_pa"); loadB("t_pb"); storeA("t_pa"); storeB("t_pb");
    b.dedent(); b.line("}");
    b.line("threadgroup_barrier(mem_flags::mem_threadgroup);");
    b.line("for (t_k0 += " + std::to_string(bk) + "u; t_k0 < t_k_full_end; t_k0 += " + std::to_string(bk) + "u) {");
    b.indent();
    if (advance) advance();
    loadA("t_ra"); loadB("t_rb"); compute();
    b.line("threadgroup_barrier(mem_flags::mem_threadgroup);");
    storeA("t_ra"); storeB("t_rb");
    b.line("threadgroup_barrier(mem_flags::mem_threadgroup);");
    b.dedent(); b.line("}");
    compute();
    if (trailBar) b.line("threadgroup_barrier(mem_flags::mem_threadgroup);");
    b.dedent(); b.line("}");
  } else {
    b.line("if (t_k0 < t_k_full_end) {"); b.indent();
    if (setup) setup();
    b.line("for (; t_k0 < t_k_full_end; t_k0 += " + std::to_string(bk) + "u) {");
    b.indent();
    loadA("t_ra"); loadB("t_rb");
    if (advance) advance();
    storeA("t_ra"); storeB("t_rb");
    b.line("threadgroup_barrier(mem_flags::mem_threadgroup);");
    compute();
    b.line("threadgroup_barrier(mem_flags::mem_threadgroup);");
    b.dedent(); b.line("}");
    b.dedent(); b.line("}");
  }
}

static void emitVec4GmemLoad(
    MslBuilder &b, ScalarDType srcDt, ScalarDType dstDt, uint32_t nvec, uint32_t vpr,
    uint32_t tgT, const std::string &ptr,
    const std::function<std::string(const std::string &, const std::string &)> &offFn,
    const std::string &pref, const std::string &mLim = "", bool aligned16 = false) {
  std::string v4 = vec4Ty(dstDt), pv4 = packedVec4(srcDt), z = dstDt == ScalarDType::F16 ? "half4(0.0h)" : "float4(0.0f)";
  uint32_t per = (nvec + tgT - 1u) / tgT;
  bool useAl = aligned16 && (srcDt == dstDt) && (srcDt == ScalarDType::F32);
  for (uint32_t p = 0u; p < per; ++p) {
    std::string vi = "(tenon_tid + " + std::to_string(p * tgT) + "u)";
    std::string r = "(" + vi + " / " + std::to_string(vpr) + "u)", c4 = "((" + vi + " % " + std::to_string(vpr) + "u) * 4u)";
    std::string gd = ((p + 1u) * tgT > nvec) ? ("(" + vi + " < " + std::to_string(nvec) + "u)") : "";
    if (!mLim.empty()) { std::string mg = "((t_row0 + " + r + ") < " + mLim + ")"; gd = gd.empty() ? mg : ("(" + gd + " && " + mg + ")"); }
    std::string var = pref + "_" + std::to_string(p);
    std::string ld = deviceVec4LoadExpr(v4, pv4, ptr + " + " + offFn(r, c4), useAl, true);
    if (!gd.empty()) b.line(v4 + " " + var + " = " + gd + " ? " + ld + " : " + z + ";");
    else b.line(v4 + " " + var + " = " + ld + ";");
  }
}

static void emitVec4SramWriteOne(MslBuilder &b, ScalarDType dstDt, const std::string &sram,
                                 uint32_t ld, const std::string &off, const std::string &var,
                                 const std::string &cond) {
  std::string sT = scalarDTypeToMsl(dstDt), v4 = vec4Ty(dstDt);
  std::string v2 = (dstDt == ScalarDType::F16) ? "half2" : "float2";
  if ((ld % 4u) == 0u) {
    b.line(cond + "*(threadgroup " + v4 + "*)(" + sram + " + " + off + ") = " + var + ";");
  } else if ((ld % 2u) == 0u) {
    b.line(cond + "{ threadgroup " + v2 + "* t_sp = reinterpret_cast<threadgroup " + v2 +
           "*>(&(" + sram + ")[" + off + "]); t_sp[0] = " + var + ".xy; t_sp[1] = " + var + ".zw; }");
  } else {
    b.line(cond + "{ uint t_so = " + off + "; " +
           sram + "[t_so + 0u] = " + sT + "(" + var + ".x); " +
           sram + "[t_so + 1u] = " + sT + "(" + var + ".y); " +
           sram + "[t_so + 2u] = " + sT + "(" + var + ".z); " +
           sram + "[t_so + 3u] = " + sT + "(" + var + ".w); }");
  }
}

static void emitVec4SramStore(MslBuilder &b, ScalarDType dstDt, uint32_t nvec, uint32_t vpr,
                              uint32_t tgT, const std::string &sram, uint32_t ld,
                              bool transp, const std::string &pref) {
  std::string sT = scalarDTypeToMsl(dstDt), ldS = std::to_string(ld) + "u";
  uint32_t per = (nvec + tgT - 1u) / tgT;
  for (uint32_t p = 0u; p < per; ++p) {
    std::string vi = "(tenon_tid + " + std::to_string(p * tgT) + "u)";
    std::string r = "(" + vi + " / " + std::to_string(vpr) + "u)", c4 = "((" + vi + " % " + std::to_string(vpr) + "u) * 4u)";
    std::string cond = ((p + 1u) * tgT > nvec) ? ("if (" + vi + " < " + std::to_string(nvec) + "u) ") : "";
    std::string var = pref + "_" + std::to_string(p);
    if (!transp) emitVec4SramWriteOne(b, dstDt, sram, ld, r + " * " + ldS + " + " + c4, var, cond);
    else b.line(cond + "{ " + sram + "[(" + c4 + "+0u)*" + ldS + "+" + r + "]=" + sT + "(" + var + ".x); " +
                sram + "[(" + c4 + "+1u)*" + ldS + "+" + r + "]=" + sT + "(" + var + ".y); " +
                sram + "[(" + c4 + "+2u)*" + ldS + "+" + r + "]=" + sT + "(" + var + ".z); " +
                sram + "[(" + c4 + "+3u)*" + ldS + "+" + r + "]=" + sT + "(" + var + ".w); }");
  }
}

// Zero-spill incremental GMEM offset hoisting: keeps ONLY 1 live offset variable
// (t_<tag>_g0: 1 uint GPR when idx32, 2 GPRs when ulong) per operand across the
// K-loop. Step strides stay uniform shift expressions and threadgroup SRAM store
// offsets are recomputed right before storing (after MMAs) for 0 extra live regs.
struct HoistedVec4Plan {
  std::string tag;
  ScalarDType srcDt = ScalarDType::F32, dstDt = ScalarDType::F32;
  uint32_t nvec = 0, vpr = 0, tgT = 0, ld = 0, bk = 16;
  std::string ptr, sram, idxT, baseCoord, strideExpr, mLim;
  bool kContig = true, transp = false, aligned16 = false;

  bool canHoist() const {
    if (vpr == 0u || (tgT % vpr) != 0u) return false;
    uint32_t p = (nvec + tgT - 1u) / tgT;
    return p * tgT == nvec;
  }
  uint32_t per() const { return (nvec + tgT - 1u) / tgT; }
  uint32_t rStep() const { return tgT / vpr; }

  std::string rowExpr() const {
    if (isPow2U32(vpr))
      return (vpr == 1u) ? "tenon_tid"
                         : ("(tenon_tid >> " + std::to_string(log2Pow2U32(vpr)) + "u)");
    return "(tenon_tid / " + std::to_string(vpr) + "u)";
  }
  std::string col4Expr() const {
    if (isPow2U32(vpr))
      return (vpr == 1u) ? "0u"
                         : ("((tenon_tid & " + std::to_string(vpr - 1u) + "u) << 2u)");
    return "((tenon_tid % " + std::to_string(vpr) + "u) * 4u)";
  }
  std::string scaleStride(uint32_t mult) const {
    if (mult == 1u) return strideExpr;
    if (isPow2U32(mult))
      return "(" + strideExpr + " << " + std::to_string(log2Pow2U32(mult)) + "u)";
    return "(" + idxT + "(" + std::to_string(mult) + "u) * " + strideExpr + ")";
  }

  void emitSetup(MslBuilder &b) const {
    if (!canHoist()) return;
    std::string rE = rowExpr(), cE = col4Expr(), g0 = "t_" + tag + "_g0";
    if (kContig) {
      b.line(idxT + " " + g0 + " = " + idxT + "(" + baseCoord + " + " + rE + ") * " +
             strideExpr + " + " + idxT + "(t_k0 + " + cE + ");");
    } else {
      b.line(idxT + " " + g0 + " = " + idxT + "(t_k0 + " + rE + ") * " + strideExpr +
             " + " + idxT + "(" + baseCoord + " + " + cE + ");");
    }
  }

  void emitAdvance(MslBuilder &b) const {
    if (!canHoist()) return;
    std::string g0 = "t_" + tag + "_g0";
    if (kContig)
      b.line(g0 + " += " + idxT + "(" + std::to_string(bk) + "u);");
    else
      b.line(g0 + " += " + scaleStride(bk) + ";");
  }

  void emitLoad(MslBuilder &b, const std::string &pref) const {
    if (!canHoist()) {
      auto offFn = [&](const std::string &r, const std::string &c4) {
        return kContig ? (idxT + "(" + baseCoord + " + " + r + ") * " + strideExpr + " + " + idxT + "(t_k0 + " + c4 + ")")
                       : (idxT + "(t_k0 + " + r + ") * " + strideExpr + " + " + idxT + "(" + baseCoord + " + " + c4 + ")");
      };
      emitVec4GmemLoad(b, srcDt, dstDt, nvec, vpr, tgT, ptr, offFn, pref, mLim, aligned16);
      return;
    }
    std::string v4 = vec4Ty(dstDt), pv4 = packedVec4(srcDt);
    std::string z = dstDt == ScalarDType::F16 ? "half4(0.0h)" : "float4(0.0f)";
    bool useAl = aligned16 && (srcDt == dstDt) && (srcDt == ScalarDType::F32);
    std::string g0 = "t_" + tag + "_g0", rE = rowExpr();
    for (uint32_t p = 0u; p < per(); ++p) {
      std::string off = (p == 0u) ? g0 : ("(" + g0 + " + " + scaleStride(p * rStep()) + ")");
      std::string var = pref + "_" + std::to_string(p);
      std::string ldE = deviceVec4LoadExpr(v4, pv4, ptr + " + " + off, useAl, true);
      if (!mLim.empty()) {
        std::string rowE = (p == 0u) ? (baseCoord + " + " + rE)
                                     : (baseCoord + " + " + rE + " + " + std::to_string(p * rStep()) + "u");
        b.line(v4 + " " + var + " = ((" + rowE + ") < " + mLim + ") ? " + ldE + " : " + z + ";");
      } else {
        b.line(v4 + " " + var + " = " + ldE + ";");
      }
    }
  }

  void emitStore(MslBuilder &b, const std::string &pref) const {
    if (!canHoist()) {
      emitVec4SramStore(b, dstDt, nvec, vpr, tgT, sram, ld, transp, pref);
      return;
    }
    std::string sT = scalarDTypeToMsl(dstDt), rE = rowExpr(), cE = col4Expr();
    b.line("{ uint t_sbase = " +
           (transp ? (cE + " * " + std::to_string(ld) + "u + " + rE)
                   : (rE + " * " + std::to_string(ld) + "u + " + cE)) + ";");
    b.indent();
    for (uint32_t p = 0u; p < per(); ++p) {
      std::string var = pref + "_" + std::to_string(p);
      if (!transp) {
        uint32_t delta = p * rStep() * ld;
        std::string off = (delta == 0u) ? "t_sbase" : ("t_sbase + " + std::to_string(delta) + "u");
        emitVec4SramWriteOne(b, dstDt, sram, ld, off, var, "");
      } else {
        uint32_t d0 = p * rStep();
        b.line(sram + "[t_sbase + " + std::to_string(0u * ld + d0) + "u] = " + sT + "(" + var + ".x); " +
               sram + "[t_sbase + " + std::to_string(1u * ld + d0) + "u] = " + sT + "(" + var + ".y); " +
               sram + "[t_sbase + " + std::to_string(2u * ld + d0) + "u] = " + sT + "(" + var + ".z); " +
               sram + "[t_sbase + " + std::to_string(3u * ld + d0) + "u] = " + sT + "(" + var + ".w);");
      }
    }
    b.dedent();
    b.line("}");
  }
};

static void emitMma2DirectStore(MslBuilder &b, const SgmmTileConfig &c, const std::string &outPtr,
                                const std::string &scmU, ScalarDType outDt) {
  if (outDt == ScalarDType::F32) {
    b.line("{ device float* t_c_sg = " + outPtr + " + ulong(t_row0 + t_sg_row) * " + scmU +
           " + ulong(t_col0 + t_sg_col);");
    b.indent();
    for (uint32_t i = 0u; i < c.tm; ++i) {
      std::string rowPtr = (i == 0u) ? "t_c_sg"
                                     : ("(t_c_sg + ulong(" + std::to_string(i * 8u) + "u) * " + scmU + ")");
      b.line("{ device float* t_c_r = " + rowPtr + ";");
      for (uint32_t j = 0u; j < c.tn; ++j)
        b.line("  { simdgroup_float8x8 cm; reinterpret_cast<thread float2&>(cm.thread_elements()) = t_c_" +
               std::to_string(i) + "_" + std::to_string(j) + "; simdgroup_store(cm, t_c_r" +
               (j == 0u ? "" : (" + " + std::to_string(j * 8u) + "u")) + ", " + scmU + "); }");
      b.line("}");
    }
    b.dedent();
    b.line("}");
  } else {
    for (uint32_t i = 0u; i < c.tm; ++i) {
      b.line("{ device half* t_or = " + outPtr + " + ulong(t_row0 + t_sg_row + " + std::to_string(i * 8u) + "u + t_fr) * " + scmU + ";");
      for (uint32_t j = 0u; j < c.tn; ++j)
        b.line("  *(device packed_half2*)(t_or + ulong(t_col0 + t_sg_col + " + std::to_string(j * 8u) +
               "u + t_fc)) = half2(t_c_" + std::to_string(i) + "_" + std::to_string(j) + ");");
      b.line("}");
    }
  }
}

static void emitMma2MaskedStore(MslBuilder &b, const SgmmTileConfig &c, const std::string &outPtr,
                                const std::string &scmE, const std::string &scnE, bool cRm,
                                const std::string &mLim, const std::string &nLim, ScalarDType outDt) {
  std::string outT = scalarDTypeToMsl(outDt);
  for (uint32_t i = 0u; i < c.tm; ++i) {
    b.line("{ uint t_gr = t_row0 + t_sg_row + " + std::to_string(i * 8u) + "u + t_fr;");
    b.indent();
    if (!mLim.empty()) { b.line("if (t_gr < " + mLim + ") {"); b.indent(); }
    if (cRm) b.line("device " + outT + "* t_cr = " + outPtr + " + ulong(t_gr) * ulong(" + scmE + ");");
    for (uint32_t j = 0u; j < c.tn; ++j) {
      std::string cij = "t_c_" + std::to_string(i) + "_" + std::to_string(j);
      std::string s = "{ uint t_gc = t_col0 + t_sg_col + " + std::to_string(j * 8u) + "u + t_fc; ";
      auto st = [&](const std::string &gc, const std::string &comp) {
        std::string lhs = cRm ? ("t_cr[" + gc + "]") : ("(" + outPtr + ")[long(t_gr)*long(" + scmE + ")+long(" + gc + ")*long(" + scnE + ")]");
        return (nLim.empty() ? "" : ("if (" + gc + " < " + nLim + ") ")) + lhs + " = " + outT + "(" + cij + comp + "); ";
      };
      b.line(s + st("t_gc", ".x") + st("t_gc + 1u", ".y") + "}");
    }
    if (!mLim.empty()) { b.dedent(); b.line("}"); }
    b.dedent(); b.line("}");
  }
}

// ============================================================================
// Section 3: Family 1A -- Ultra-Fast Hoisted mma2 Path (f32 & f16)
// ============================================================================

static std::string makeElemIdx(const DotPlan &p, const std::string &gr, const std::string &gc, bool isTail) {
  std::string base = (p.cBatch == "0") ? "" : ("long(" + p.cBatch + ") + ");
  if (isTail) {
    std::string nF = p.nBound ? "long(t_N)" : ("long(tenon_npg." + std::string(axisComp(p.pidN)) + " * " + std::to_string(p.cfg.bn) + "u)");
    return base + "long(" + gr + ") * " + nF + " + long(" + gc + ")";
  }
  std::string rP = (p.cCm == 1) ? ("long(" + gr + ")") : ("long(" + gr + ") * long(" + p.sCm + ")");
  std::string cP = (p.cCn == 1) ? ("long(" + gc + ")") : ("long(" + gc + ") * long(" + p.sCn + ")");
  return base + rP + " + " + cP;
}

static void emitMma2EpilogueRegs(MslBuilder &b, const DotPlan &p, bool ck) {
  if (p.epilogue.empty()) return;
  const auto &c = p.cfg;
  bool hM = ck && p.mBound, hN = ck && p.nBound;
  for (uint32_t i = 0u; i < c.tm; ++i) {
    b.line("{ uint t_gr = t_row0 + t_sg_row + " + std::to_string(i * 8u) + "u + t_fr;");
    b.indent();
    if (hM) { b.line("if (t_gr < t_M) {"); b.indent(); }
    for (uint32_t j = 0u; j < c.tn; ++j) {
      b.line("{ uint t_gc = t_col0 + t_sg_col + " + std::to_string(j * 8u) + "u + t_fc;");
      b.indent();
      for (int ln = 0; ln < 2; ++ln) {
        std::string ce = ln == 0 ? "t_gc" : "(t_gc + 1u)", cij = "t_c_" + std::to_string(i) + "_" + std::to_string(j);
        b.line(hN ? ("if (" + ce + " < t_N) {") : "{"); b.indent();
        b.line("float t_ev = " + cij + (ln == 0 ? ".x;" : ".y;"));
        emitEpilogueDag(b, p.epilogue, "t_ev", ce, makeElemIdx(p, "t_gr", ln == 0 ? "t_gc" : "t_gc + 1u", false), p.slots);
        b.line(cij + (ln == 0 ? ".x" : ".y") + " = t_ev;");
        b.dedent(); b.line("}");
      }
      b.dedent(); b.line("}");
    }
    if (hM) { b.dedent(); b.line("}"); }
    b.dedent(); b.line("}");
  }
}

static void emitMma2FusedTail(MslBuilder &b, const DotPlan &p, const std::string &cPtr, bool ck) {
  const auto &c = p.cfg; const auto &t = *p.tail;
  bool hM = ck && p.mBound, hN = ck && p.nBound;
  std::string scmL = (p.cCm == 1) ? "1l" : ("long(" + p.sCm + ")"), scnL = (p.cCn == 1) ? "1l" : ("long(" + p.sCn + ")");
  std::string outT = scalarDTypeToMsl(p.cDt);
  auto epi = [&](const std::string &v, const std::string &ce, const std::string &gcRaw) {
    if (!p.epilogue.empty()) { b.line("{"); b.indent(); emitEpilogueDag(b, p.epilogue, v, ce, makeElemIdx(p, "t_gr", gcRaw, true), p.slots); b.dedent(); b.line("}"); }
  };

  if (isPool1dTail(t.kind)) {
    uint32_t kp = static_cast<uint32_t>(t.kernelSize);
    bool isMax = (t.kind == "pool1d_max");
    if (isMax) b.requireNanMinMax();
    double sc = isMax ? t.postScale : (t.postScale / static_cast<double>(kp));
    std::string scL = formatExactFloatLiteral(sc);
    auto comb2 = [&](const std::string &x, const std::string &y) { return isMax ? ("tenon_nanmax(" + x + ", " + y + ")") : ("(" + x + " + " + y + ")"); };
    if (kp <= 4u) {
      for (uint32_t i = 0u; i < c.tm; ++i) {
        b.line("{ uint t_gr = t_row0 + t_sg_row + " + std::to_string(i * 8u) + "u + t_fr;"); b.indent();
        if (kp <= 2u && hM) { b.line("if (t_gr < t_M) {"); b.indent(); }
        for (uint32_t j = 0u; j < c.tn; ++j) {
          std::string cij = "t_c_" + std::to_string(i) + "_" + std::to_string(j);
          b.line("{ uint t_gc = t_col0 + t_sg_col + " + std::to_string(j * 8u) + "u + t_fc;"); b.indent();
          if (kp == 1u) {
            for (int ln = 0; ln < 2; ++ln) {
              std::string ce = ln == 0 ? "t_gc" : "(t_gc + 1u)";
              b.line(hN ? ("if (" + ce + " < t_N) {") : "{"); b.indent();
              b.line("float t_ev = " + cij + (ln == 0 ? ".x;" : ".y;"));
              epi("t_ev", ce, ln == 0 ? "t_gc" : "t_gc + 1u");
              if (sc != 1.0) b.line("t_ev *= " + scL + ";");
              b.line("(" + cPtr + ")[long(t_gr)*" + scmL + "+long(" + ce + ")*" + scnL + "] = " + outT + "(t_ev);");
              b.dedent(); b.line("}");
            }
          } else if (kp == 2u) {
            b.line(hN ? "if (t_gc + 1u < t_N) {" : "{"); b.indent();
            b.line("float t_vx = " + cij + ".x, t_vy = " + cij + ".y;");
            epi("t_vx", "t_gc", "t_gc"); epi("t_vy", "(t_gc + 1u)", "t_gc + 1u");
            b.line("float t_pv = " + comb2("t_vx", "t_vy") + ";");
            if (sc != 1.0) b.line("t_pv *= " + scL + ";");
            b.line("(" + cPtr + ")[long(t_gr)*" + scmL + "+long(t_gc >> 1u)*" + scnL + "] = " + outT + "(t_pv);");
            b.dedent(); b.line("}");
          } else {
            std::string cond = (hM ? "(t_gr < t_M)" : std::string("true")) + (hN ? " && (t_w0 + 4u <= t_N)" : "");
            b.line("uint t_w0 = t_gc & ~3u; float t_p2 = " + std::string(isMax ? "-INFINITY;" : "0.0f;"));
            b.line("if (" + cond + ") { float t_vx = " + cij + ".x, t_vy = " + cij + ".y;"); b.indent();
            epi("t_vx", "t_gc", "t_gc"); epi("t_vy", "(t_gc + 1u)", "t_gc + 1u");
            b.line("t_p2 = " + comb2("t_vx", "t_vy") + ";"); b.dedent(); b.line("}");
            b.line("float t_p4 = " + comb2("t_p2", "simd_shuffle_xor(t_p2, 1)") + ";");
            b.line("if (((tenon_lane & 1u) == 0u) && " + cond + ") { " + (sc != 1.0 ? ("t_p4 *= " + scL + "; ") : "") +
                   "(" + cPtr + ")[long(t_gr)*" + scmL + "+long(t_w0 >> 2u)*" + scnL + "] = " + outT + "(t_p4); }");
          }
          b.dedent(); b.line("}");
        }
        if (kp <= 2u && hM) { b.dedent(); b.line("}"); }
        b.dedent(); b.line("}");
      }
      return;
    }
    uint32_t fpw = kp / 8u, wps = (c.tn * 8u) / kp;
    for (uint32_t i = 0u; i < c.tm; ++i) {
      b.line("{ uint t_gr = t_row0 + t_sg_row + " + std::to_string(i * 8u) + "u + t_fr;"); b.indent();
      for (uint32_t w = 0u; w < wps; ++w) {
        std::string cond = (hM ? "(t_gr < t_M)" : std::string("true")) + (hN ? (" && (t_w0 + " + std::to_string(kp) + "u <= t_N)") : "");
        b.line("{ uint t_w0 = t_col0 + t_sg_col + " + std::to_string(w * kp) + "u; float t_a = " + std::string(isMax ? "-INFINITY;" : "0.0f;"));
        b.indent(); b.line("if (" + cond + ") {"); b.indent();
        for (uint32_t jf = 0u; jf < fpw; ++jf) {
          uint32_t j = w * fpw + jf;
          std::string cij = "t_c_" + std::to_string(i) + "_" + std::to_string(j);
          b.line("{ uint t_gc = t_col0 + t_sg_col + " + std::to_string(j * 8u) + "u + t_fc; float t_vx = " + cij + ".x, t_vy = " + cij + ".y;");
          b.indent(); epi("t_vx", "t_gc", "t_gc"); epi("t_vy", "(t_gc + 1u)", "t_gc + 1u");
          b.line("t_a = " + comb2("t_a", comb2("t_vx", "t_vy")) + ";"); b.dedent(); b.line("}");
        }
        b.dedent(); b.line("}");
        b.line("t_a = " + comb2("t_a", "simd_shuffle_xor(t_a, 1)") + "; t_a = " + comb2("t_a", "simd_shuffle_xor(t_a, 8)") + ";");
        b.line("if (((tenon_lane & 9u) == 0u) && " + cond + ") { " + (sc != 1.0 ? ("t_a *= " + scL + "; ") : "") +
               "(" + cPtr + ")[long(t_gr)*" + scmL + "+long(t_w0 / " + std::to_string(kp) + "u)*" + scnL + "] = " + outT + "(t_a); }");
        b.dedent(); b.line("}");
      }
      b.dedent(); b.line("}");
    }
    return;
  }

  bool isLse = (t.kind == "row_logsumexp"), isMax = (t.kind == "row_max"), isMin = (t.kind == "row_min"), isMean = (t.kind == "row_mean");
  if (isLse) b.requireLseMerge(); else if (isMax || isMin) b.requireNanMinMax();
  auto comb = [&](const std::string &a, const std::string &x) {
    return isLse ? ("tenon_lse_merge(" + a + ", " + x + ")")
                 : (isMax ? ("tenon_nanmax(" + a + ", " + x + ")")
                          : (isMin ? ("tenon_nanmin(" + a + ", " + x + ")") : ("(" + a + " + " + x + ")")));
  };
  std::string nTot = p.nBound ? "float(t_N)" : ("float(tenon_npg." + std::string(axisComp(p.pidN)) + " * " + std::to_string(c.bn) + "u)");
  std::string psL = formatExactFloatLiteral(t.postScale);
  auto postSc = [&](const std::string &v) {
    if (isLse) return;
    if (isMean) b.line(v + " *= (" + psL + " / " + nTot + ");");
    else if (!isMax && !isMin && t.postScale != 1.0) b.line(v + " *= " + psL + ";");
    else if ((isMax || isMin) && t.postScale != 1.0)
      b.line("if (tenon_npg." + std::string(axisComp(p.pidN)) + " == 1u) " + v + " *= " + psL + ";");
  };
  auto wrOut = [&](const std::string &gr, const std::string &v) {
    if (isLse) {
      b.line("(" + cPtr + ")[long(" + gr + ")*" + scmL + "+long(t_tile_n)*2l+0l] = " + outT + "(" + v + ".x);");
      b.line("(" + cPtr + ")[long(" + gr + ")*" + scmL + "+long(t_tile_n)*2l+1l] = " + outT + "(" + v + ".y);");
    } else {
      b.line("(" + cPtr + ")[long(" + gr + ")*" + scmL + "+long(t_tile_n)*" + scnL + "] = " + outT + "(" + v + ");");
    }
  };

  b.line("uint t_tile_n = t_col0 / " + std::to_string(c.bn) + "u;");
  if (c.sgN > 1u) b.line("threadgroup_barrier(mem_flags::mem_threadgroup);");
  for (uint32_t i = 0u; i < c.tm; ++i) {
    b.line("{ uint t_gr = t_row0 + t_sg_row + " + std::to_string(i * 8u) + "u + t_fr;"); b.indent();
    b.line(isLse ? "float2 t_ra = float2(-INFINITY, 0.0f);" : (std::string("float t_ra = ") + (isMax ? "-INFINITY;" : (isMin ? "INFINITY;" : "0.0f;"))));
    if (hM) { b.line("if (t_gr < t_M) {"); b.indent(); }
    for (uint32_t j = 0u; j < c.tn; ++j) {
      std::string cij = "t_c_" + std::to_string(i) + "_" + std::to_string(j);
      b.line("{ uint t_gc = t_col0 + t_sg_col + " + std::to_string(j * 8u) + "u + t_fc;"); b.indent();
      for (int ln = 0; ln < 2; ++ln) {
        std::string ce = ln == 0 ? "t_gc" : "(t_gc + 1u)";
        b.line(hN ? ("if (" + ce + " < t_N) {") : "{"); b.indent();
        b.line("float t_ev = " + cij + (ln == 0 ? ".x;" : ".y;"));
        epi("t_ev", ce, ln == 0 ? "t_gc" : "t_gc + 1u");
        b.line("t_ra = " + comb("t_ra", isLse ? "float2(t_ev, 1.0f)" : "t_ev") + ";");
        b.dedent(); b.line("}");
      }
      b.dedent(); b.line("}");
    }
    if (hM) { b.dedent(); b.line("}"); }
    for (int off : {1, 8}) {
      std::string sh = isLse ? ("float2(simd_shuffle_xor(t_ra.x, " + std::to_string(off) + "), simd_shuffle_xor(t_ra.y, " + std::to_string(off) + "))")
                             : ("simd_shuffle_xor(t_ra, " + std::to_string(off) + ")");
      b.line("t_ra = " + comb("t_ra", sh) + ";");
    }
    if (c.sgN == 1u) {
      b.line(std::string("if ((tenon_lane & 9u) == 0u") + (hM ? " && t_gr < t_M" : "") + ") {"); b.indent();
      postSc("t_ra"); wrOut("t_gr", "t_ra"); b.dedent(); b.line("}");
    } else {
      uint32_t f = isLse ? 2u : 1u;
      b.line("if ((tenon_lane & 9u) == 0u) { uint t_o = (t_sg_row+" + std::to_string(i * 8u) + "u+t_fr)*" +
             std::to_string(c.sgN * f) + "u+(tenon_sgid%" + std::to_string(c.sgN) + "u)*" + std::to_string(f) + "u; " +
             (isLse ? "t_sa_f[t_o]=t_ra.x; t_sa_f[t_o+1u]=t_ra.y; }" : "t_sa_f[t_o]=t_ra; }"));
    }
    b.dedent(); b.line("}");
  }
  if (c.sgN > 1u) {
    uint32_t f = isLse ? 2u : 1u;
    std::string stS = std::to_string(c.sgN * f) + "u";
    b.line("threadgroup_barrier(mem_flags::mem_threadgroup);");
    b.line("for (uint t_r = tenon_tid; t_r < " + std::to_string(c.bm) + "u; t_r += " + std::to_string(c.tgThreads) + "u) {");
    b.indent(); b.line("uint t_gr = t_row0 + t_r;");
    if (hM) { b.line("if (t_gr < t_M) {"); b.indent(); }
    b.line(isLse ? ("float2 t_res = float2(t_sa_f[t_r*" + stS + "], t_sa_f[t_r*" + stS + "+1u]);")
                 : ("float t_res = t_sa_f[t_r*" + stS + "];"));
    b.line("for (uint t_s = 1u; t_s < " + std::to_string(c.sgN) + "u; ++t_s) t_res = " +
           comb("t_res", isLse ? ("float2(t_sa_f[t_r*" + stS + "+t_s*2u], t_sa_f[t_r*" + stS + "+t_s*2u+1u])")
                               : ("t_sa_f[t_r*" + stS + "+t_s]")) + ";");
    postSc("t_res"); wrOut("t_gr", "t_res");
    if (hM) { b.dedent(); b.line("}"); }
    b.dedent(); b.line("}");
  }
}

static std::string emitDotMma2Msl(func::FuncOp fn, const DotPlan &p) {
  const auto &c = p.cfg;
  MslBuilder b;
  if (c.isF16) b.requireMma2F16(); else b.requireMma2F32();
  BuiltinUsage bu; bu.gid = bu.npg = bu.tid = bu.lane = bu.sgid = true;
  b.line("[[max_total_threads_per_threadgroup(" + std::to_string(c.tgThreads) + ")]]");
  emitKernelSignature(b, fn.getName().str(), p.slots, bu);
  b.line("(void)tenon_npg;");

  if (p.simple2d && p.swizzleW > 1u) emitSwizzle2D(b, p.pidM, p.pidN, p.swizzleW, p.swizzleAlongN, true, c.bm, c.bn);
  else b.line("uint t_row0 = uint(" + p.row0 + "), t_col0 = uint(" + p.col0 + ");");
  if (p.mBound) b.line("uint t_M = uint(max(0l, long(" + *p.mBound + "))); if (t_row0 >= t_M) return;");
  if (p.nBound) b.line("uint t_N = uint(max(0l, long(" + *p.nBound + "))); if (t_col0 >= t_N) return;");
  bool kBeg0 = (p.kBegin == "0");
  if (!kBeg0) b.line("uint t_k_begin = uint(max(0l, long(" + p.kBegin + ")));");
  b.line("uint t_k_end = uint(max(0l, long(" + p.kEnd + ")));");
  if (p.kBound && *p.kBound != p.kEnd) b.line("t_k_end = min(t_k_end, uint(max(0l, long(" + *p.kBound + "))));");
  if (p.kLoMask) b.line("uint t_k_mask_lo = uint(max(0l, long(" + *p.kLoMask + ")));");

  std::string aPtr = p.aBatch == "0" ? p.aName : ("(" + p.aName + " + long(" + p.aBatch + "))");
  std::string bPtr = p.bBatch == "0" ? p.bName : ("(" + p.bName + " + long(" + p.bBatch + "))");
  std::string cPtr = p.cBatch == "0" ? p.cName : ("(" + p.cName + " + long(" + p.cBatch + "))");
  std::string samU = p.cAm == 1 ? "1ul" : ("ulong(" + p.sAm + ")"), sakU = p.cAk == 1 ? "1ul" : ("ulong(" + p.sAk + ")");
  std::string sbkU = p.cBk == 1 ? "1ul" : ("ulong(" + p.sBk + ")"), sbnU = p.cBn == 1 ? "1ul" : ("ulong(" + p.sBn + ")");
  std::string scmU = p.cCm == 1 ? "1ul" : ("ulong(" + p.sCm + ")"), sramT = scalarDTypeToMsl(p.mmaDt);

  b.line("alignas(16) threadgroup " + sramT + " t_sa[" + std::to_string(c.bm * c.aLd) + "]; alignas(16) threadgroup " + sramT + " t_sb[" + std::to_string(c.bk * c.bLd) + "];");
  if (p.tail && !isPool1dTail(p.tail->kind) && c.sgN > 1u)
    b.line("threadgroup float* t_sa_f = reinterpret_cast<threadgroup float*>(t_sa);");
  emitSgmmLaneCoords(b, c);
  for (uint32_t i = 0u; i < c.tm; ++i)
    for (uint32_t j = 0u; j < c.tn; ++j)
      b.line("float2 t_c_" + std::to_string(i) + "_" + std::to_string(j) + " = float2(0.0f);");

  bool pipeKs = (c.tm * c.tn <= 8u) && (c.bk == 16u);
  auto emitFastLoop = [&](bool aCm, bool bCm, bool regPref, bool trailBar) {
    uint32_t aNv = (c.bm * c.bk) / 4u, aVpr = (!aCm ? c.bk : c.bm) / 4u;
    uint32_t bNv = (c.bk * c.bn) / 4u, bVpr = (!bCm ? c.bn : c.bk) / 4u;
    bool swAligned = p.simple2d;
    bool aAl4 = p.aAl16 && (p.aBatch == "0") && kBeg0 && (!aCm ? p.sAmDiv4 : (p.sAkDiv4 && swAligned)) && ((c.bk % 4u) == 0u) && ((c.bm % 4u) == 0u);
    bool bAl4 = p.bAl16 && (p.bBatch == "0") && kBeg0 && (!bCm ? (p.sBkDiv4 && swAligned) : p.sBnDiv4) && ((c.bn % 4u) == 0u) && ((c.bk % 4u) == 0u);
    std::string aIdxT = p.aIdx32 ? "uint" : "ulong";
    std::string bIdxT = p.bIdx32 ? "uint" : "ulong";
    std::string samI = p.aIdx32 ? (p.cAm == 1 ? "1u" : ("uint(" + p.sAm + ")")) : samU;
    std::string sakI = p.aIdx32 ? (p.cAk == 1 ? "1u" : ("uint(" + p.sAk + ")")) : sakU;
    std::string sbkI = p.bIdx32 ? (p.cBk == 1 ? "1u" : ("uint(" + p.sBk + ")")) : sbkU;
    std::string sbnI = p.bIdx32 ? (p.cBn == 1 ? "1u" : ("uint(" + p.sBn + ")")) : sbnU;
    HoistedVec4Plan aPlan{"a", p.aDt, p.mmaDt, aNv, aVpr, c.tgThreads, c.aLd, c.bk, aPtr, "t_sa",
                          aIdxT, "t_row0", !aCm ? samI : sakI, "", !aCm, aCm, aAl4};
    HoistedVec4Plan bPlan{"b", p.bDt, p.mmaDt, bNv, bVpr, c.tgThreads, c.bLd, c.bk, bPtr, "t_sb",
                          bIdxT, "t_col0", !bCm ? sbkI : sbnI, "", bCm, bCm, bAl4};
    emitPrefetchedKLoop(b, c.bk, regPref, trailBar,
        [&](const std::string &pr) { aPlan.emitLoad(b, pr); },
        [&](const std::string &pr) { bPlan.emitLoad(b, pr); },
        [&](const std::string &pr) { aPlan.emitStore(b, pr); },
        [&](const std::string &pr) { bPlan.emitStore(b, pr); },
        [&]() { emitSgmmMma2Compute(b, c, "t_sa", "t_sb", pipeKs); },
        [&]() { aPlan.emitSetup(b); bPlan.emitSetup(b); },
        [&]() { aPlan.emitAdvance(b); bPlan.emitAdvance(b); });
  };

  auto emitSafeLoads = [&]() {
    std::string mC = p.mBound ? "(t_gr < t_M)" : "true", nC = p.nBound ? "(t_gc < t_N)" : "true";
    std::string kC = p.kLoMask ? "((t_gk < t_k_end) && (t_gk >= t_k_mask_lo))" : "(t_gk < t_k_end)";
    std::string samO = p.cAm == 1 ? "long(t_gr)" : ("long(t_gr)*long(" + p.sAm + ")"), sakO = p.cAk == 1 ? "long(t_gk)" : ("long(t_gk)*long(" + p.sAk + ")");
    std::string sbkO = p.cBk == 1 ? "long(t_gk)" : ("long(t_gk)*long(" + p.sBk + ")"), sbnO = p.cBn == 1 ? "long(t_gc)" : ("long(t_gc)*long(" + p.sBn + ")");
    std::string zS = c.isF16 ? "0.0h" : "0.0f";
    b.line("for (uint i = tenon_tid; i < " + std::to_string(c.bm * c.bk) + "u; i += " + std::to_string(c.tgThreads) + "u) { uint r=i/" + std::to_string(c.bk) + "u, cl=i%" + std::to_string(c.bk) + "u, t_gr=t_row0+r, t_gk=t_k0+cl; t_sa[r*" + std::to_string(c.aLd) + "u+cl]=(" + mC + "&&" + kC + ")?" + sramT + "((" + aPtr + ")[" + samO + "+" + sakO + "]):" + zS + "; }");
    b.line("for (uint i = tenon_tid; i < " + std::to_string(c.bk * c.bn) + "u; i += " + std::to_string(c.tgThreads) + "u) { uint r=i/" + std::to_string(c.bn) + "u, cl=i%" + std::to_string(c.bn) + "u, t_gk=t_k0+r, t_gc=t_col0+cl; t_sb[r*" + std::to_string(c.bLd) + "u+cl]=(" + kC + "&&" + nC + ")?" + sramT + "((" + bPtr + ")[" + sbkO + "+" + sbnO + "]):" + zS + "; }");
  };

  std::string fullM = p.mBound ? ("(t_row0 + " + std::to_string(c.bm) + "u <= t_M)") : "true";
  std::string fullN = p.nBound ? ("(t_col0 + " + std::to_string(c.bn) + "u <= t_N)") : "true";
  std::string kBegS = kBeg0 ? "0u" : "t_k_begin", kMaskG = p.kLoMask ? ("(t_k_mask_lo <= " + kBegS + ")") : "true";
  bool aRm = (p.cAk == 1), aCm = (!aRm && p.cAm == 1), bRm = (p.cBn == 1), bCm = (!bRm && p.cBk == 1), cRm = (p.cCn == 1);
  bool known = (aRm || aCm) && (bRm || bCm), regPref = (c.tm * c.tn <= 16u);

  if (!p.mBound && !p.nBound && !p.kBound && !p.kLoMask && known && cRm && kBeg0) {
    b.line("uint t_k0 = 0u, t_k_full_end = t_k_end & ~" + std::to_string(c.bk - 1u) + "u;");
    emitFastLoop(aCm, bCm, regPref, false);
    b.line("if (t_k_full_end < t_k_end) {"); b.indent();
    if (regPref) b.line("threadgroup_barrier(mem_flags::mem_threadgroup);");
    b.line("t_k0 = t_k_full_end;"); emitSafeLoads();
    b.line("threadgroup_barrier(mem_flags::mem_threadgroup);"); emitSgmmMma2Compute(b, c, "t_sa", "t_sb", pipeKs);
    b.line("threadgroup_barrier(mem_flags::mem_threadgroup);"); b.dedent(); b.line("}");
    if (p.tail) emitMma2FusedTail(b, p, cPtr, false);
    else { emitMma2EpilogueRegs(b, p, false); emitMma2DirectStore(b, c, cPtr, scmU, p.cDt); }
    b.dedent(); b.line("}");
    return b.finish();
  }

  b.line("uint t_k0 = " + kBegS + ";");
  std::string kFDecl = kBeg0 ? ("uint t_k_full_end = t_k_end & ~" + std::to_string(c.bk - 1u) + "u;")
                             : ("uint t_k_full_end = (t_k_end > t_k_begin) ? (t_k_begin + ((t_k_end - t_k_begin) & ~" + std::to_string(c.bk - 1u) + "u)) : t_k_begin;");
  if (known) {
    b.line("if (" + fullM + " && " + fullN + " && " + kMaskG + ") {"); b.indent();
    b.line(kFDecl); emitFastLoop(aCm, bCm, regPref, true); b.dedent(); b.line("}");
  } else {
    bool canARm = !p.cAk || *p.cAk == 1;
    bool canACm = !aRm && (!p.cAm || *p.cAm == 1);
    bool canBRm = !p.cBn || *p.cBn == 1;
    bool canBCm = !bRm && (!p.cBk || *p.cBk == 1);
    bool firstBr = true;
    auto tryDyn = [&](bool useACm, bool useBCm) {
      if ((useACm && !canACm) || (!useACm && !canARm) ||
          (useBCm && !canBCm) || (!useBCm && !canBRm))
        return;
      std::string cond = fullM + " && " + fullN + " && " + kMaskG;
      if (!useACm && !aRm) cond += " && (long(" + p.sAk + ") == 1l)";
      if (useACm && !aCm) cond += " && (long(" + p.sAm + ") == 1l)";
      if (!useBCm && !bRm) cond += " && (long(" + p.sBn + ") == 1l)";
      if (useBCm && !bCm) cond += " && (long(" + p.sBk + ") == 1l)";
      b.line(std::string(firstBr ? "if (" : "} else if (") + cond + ") {");
      b.indent();
      b.line(kFDecl);
      emitFastLoop(useACm, useBCm, regPref, true);
      b.dedent();
      firstBr = false;
    };
    tryDyn(false, false);
    tryDyn(false, true);
    tryDyn(true, false);
    tryDyn(true, true);
    if (!firstBr)
      b.line("}");
  }
  b.line("if (t_k0 < t_k_end) { for (; t_k0 < t_k_end; t_k0 += " + std::to_string(c.bk) + "u) {"); b.indent();
  emitSafeLoads(); b.line("threadgroup_barrier(mem_flags::mem_threadgroup);");
  emitSgmmMma2Compute(b, c, "t_sa", "t_sb", pipeKs); b.line("threadgroup_barrier(mem_flags::mem_threadgroup);");
  b.dedent(); b.line("} }");

  if (p.tail) emitMma2FusedTail(b, p, cPtr, true);
  else {
    b.line("if (" + fullM + " && " + fullN + (cRm ? "" : (" && (long(" + p.sCn + ") == 1l)")) + ") {"); b.indent();
    emitMma2EpilogueRegs(b, p, false); emitMma2DirectStore(b, c, cPtr, scmU, p.cDt);
    b.dedent(); b.line("} else {"); b.indent();
    emitMma2EpilogueRegs(b, p, true);
    emitMma2MaskedStore(b, c, cPtr, p.sCm, p.sCn, cRm, p.mBound ? "t_M" : "", p.nBound ? "t_N" : "", p.cDt);
    b.dedent(); b.line("}");
  }
  b.dedent(); b.line("}");
  return b.finish();
}

// ============================================================================
// Section 4: Family 1B -- General SGMM Path (DB, BK=32, Triangular, Split-K)
// ============================================================================

static void emitGeneralCompute(MslBuilder &b, const DotPlan &p, const std::string &sa,
                               const std::string &sb, const std::string &aLd,
                               const std::string &bLd, bool aCm, bool bCm) {
  const auto &c = p.cfg;
  auto ldA = [&](uint32_t i, uint32_t ks) {
    std::string o = aCm ? (std::to_string(ks) + "u*" + aLd + "+(t_sg_row+" + std::to_string(i * 8u) + "u)")
                        : ("(t_sg_row+" + std::to_string(i * 8u) + "u)*" + aLd + "+" + std::to_string(ks) + "u");
    b.line("simdgroup_load(t_fa[" + std::to_string(i) + "], " + sa + "+" + o + ", " + aLd + (aCm ? ", ulong2(0,0), true);" : ");"));
  };
  auto ldB = [&](uint32_t j, uint32_t ks) {
    std::string o = bCm ? ("(t_sg_col+" + std::to_string(j * 8u) + "u)*" + bLd + "+" + std::to_string(ks) + "u")
                        : (std::to_string(ks) + "u*" + bLd + "+(t_sg_col+" + std::to_string(j * 8u) + "u)");
    b.line("simdgroup_load(t_fb[" + std::to_string(j) + "], " + sb + "+" + o + ", " + bLd + (bCm ? ", ulong2(0,0), true);" : ");"));
  };
  for (uint32_t ks = 0u; ks < c.bk; ks += 8u) {
    b.line("{ " + sgmmTy(p.mmaDt) + " t_fa[" + std::to_string(c.tm) + "], t_fb[" + std::to_string(c.tn) + "];"); b.indent();
    if (p.interleaveSgmm) {
      ldA(0u, ks);
      for (uint32_t j = 0u; j < c.tn; ++j) ldB(j, ks);
      for (uint32_t i = 0u; i < c.tm; ++i) {
        if (i + 1u < c.tm) ldA(i + 1u, ks);
        for (uint32_t j = 0u; j < c.tn; ++j)
          b.line("simdgroup_multiply_accumulate(t_acc[" + std::to_string(i) + "][" + std::to_string(j) + "], t_fa[" + std::to_string(i) + "], t_fb[" + std::to_string(j) + "], t_acc[" + std::to_string(i) + "][" + std::to_string(j) + "]);");
      }
    } else {
      for (uint32_t i = 0u; i < c.tm; ++i) ldA(i, ks);
      for (uint32_t j = 0u; j < c.tn; ++j) ldB(j, ks);
      for (uint32_t i = 0u; i < c.tm; ++i)
        for (uint32_t j = 0u; j < c.tn; ++j)
          b.line("simdgroup_multiply_accumulate(t_acc[" + std::to_string(i) + "][" + std::to_string(j) + "], t_fa[" + std::to_string(i) + "], t_fb[" + std::to_string(j) + "], t_acc[" + std::to_string(i) + "][" + std::to_string(j) + "]);");
    }
    b.dedent(); b.line("}");
  }
}

static std::string emitDotGeneralSgmmMsl(func::FuncOp fn, const DotPlan &p) {
  const auto &c = p.cfg;
  MslBuilder b; b.requireSimdgroupMatrix();
  if (p.isAtomic) b.requireAtomicF32();
  BuiltinUsage bu; bu.gid = bu.npg = bu.tid = bu.sgid = true;
  b.line("[[max_total_threads_per_threadgroup(" + std::to_string(c.tgThreads) + ")]]");
  emitKernelSignature(b, fn.getName().str(), p.slots, bu);
  b.line("(void)tenon_npg;");

  if (p.simple2d && p.swizzleW > 1u) emitSwizzle2D(b, p.pidM, p.pidN, p.swizzleW, p.swizzleAlongN, false, c.bm, c.bn);
  else b.line("uint t_row0 = uint(" + p.row0 + "), t_col0 = uint(" + p.col0 + ");");
  if (p.mBound) b.line("uint t_M = uint(max(0l, long(" + *p.mBound + "))); if (t_row0 >= t_M) return;");
  if (p.nBound) b.line("uint t_N = uint(max(0l, long(" + *p.nBound + "))); if (t_col0 >= t_N) return;");

  b.line("long t_sam=long(" + p.sAm + "), t_sak=long(" + p.sAk + "), t_sbk=long(" + p.sBk + "), t_sbn=long(" + p.sBn + "), t_scm=long(" + p.sCm + "), t_scn=long(" + p.sCn + ");");
  b.line("device const " + scalarDTypeToMsl(p.aDt) + "* t_A = " + p.aName + " + long(" + p.aBatch + ");");
  b.line("device const " + scalarDTypeToMsl(p.bDt) + "* t_B = " + p.bName + " + long(" + p.bBatch + ");");
  b.line("device " + scalarDTypeToMsl(p.cDt) + "* t_C = " + p.cName + " + long(" + p.cBatch + ");");

  if ((p.structure == "upper_triangular" || p.structure == "lower_triangular") && p.epilogue.empty()) {
    std::string cond = (p.structure == "upper_triangular")
        ? ("int(t_row0) >= int(t_col0) + " + std::to_string(static_cast<int32_t>(c.bn) - p.diagOff))
        : ("int(t_col0) >= int(t_row0) + " + std::to_string(static_cast<int32_t>(c.bm) + p.diagOff));
    std::string mE = p.mBound ? ("min(t_M, t_row0+" + std::to_string(c.bm) + "u)") : ("t_row0+" + std::to_string(c.bm) + "u");
    std::string nE = p.nBound ? ("min(t_N, t_col0+" + std::to_string(c.bn) + "u)") : ("t_col0+" + std::to_string(c.bn) + "u");
    b.line("if (" + cond + ") {"); b.indent();
    if (!p.isAtomic) {
      b.line("uint t_rows=" + mE + "-t_row0, t_cols=" + nE + "-t_col0, t_tot=t_rows*t_cols;");
      b.line("for (uint i=tenon_tid; i<t_tot; i+=" + std::to_string(c.tgThreads) + "u) { uint r=i/t_cols, cl=i-r*t_cols; t_C[long(t_row0+r)*t_scm+long(t_col0+cl)*t_scn]=" + scalarDTypeToMsl(p.cDt) + "(0.0f); }");
    }
    b.line("return;"); b.dedent(); b.line("}");
  }

  b.line("uint t_k_begin = uint(max(0l, long(" + p.kBegin + "))), t_k_end = uint(max(0l, long(" + p.kEnd + ")));");
  if (p.kBound) b.line("t_k_end = min(t_k_end, uint(max(0l, long(" + *p.kBound + "))));");
  if (p.kLoMask) b.line("uint t_k_mask_lo = uint(max(0l, long(" + *p.kLoMask + ")));");
  if (p.clipTriK && p.structure == "upper_triangular")
    b.line("t_k_begin = max(t_k_begin, (uint(max(0, int(t_row0)+(" + std::to_string(p.lhsDiag) + ")))/" + std::to_string(c.bk) + "u)*" + std::to_string(c.bk) + "u); t_k_end = min(t_k_end, uint(max(0, int(t_col0)+(" + std::to_string(static_cast<int32_t>(c.bn) - p.rhsDiag) + "))));");
  else if (p.clipTriK && p.structure == "lower_triangular")
    b.line("t_k_begin = max(t_k_begin, (uint(max(0, int(t_col0)-(" + std::to_string(p.rhsDiag) + ")))/" + std::to_string(c.bk) + "u)*" + std::to_string(c.bk) + "u); t_k_end = min(t_k_end, uint(max(0, int(t_row0)+(" + std::to_string(static_cast<int32_t>(c.bm) + p.lhsDiag) + "))));");
  if (p.splitK > 1u) {
    b.line("uint t_sk_step = (((t_k_end>t_k_begin?t_k_end-t_k_begin:0u)+" + std::to_string(p.splitK - 1u) + "u)/" + std::to_string(p.splitK) + "u+" + std::to_string(c.bk - 1u) + "u)&~" + std::to_string(c.bk - 1u) + "u;");
    b.line("uint t_sk_lo = min(t_k_end, t_k_begin + tenon_gid.z * t_sk_step); t_k_begin = t_sk_lo; t_k_end = min(t_k_end, t_sk_lo + t_sk_step);");
  }

  std::string mmaT = scalarDTypeToMsl(p.mmaDt), accT = scalarDTypeToMsl(p.accDt), accSgT = sgmmTy(p.accDt), cT = scalarDTypeToMsl(p.cDt);
  uint32_t aSlot = std::max(c.bm * (c.bk + c.padA), p.useTm1 ? c.bk * (c.bm + c.padA) : c.bm * (c.bk + c.padA));
  b.line("alignas(16) threadgroup float t_smem[" + std::to_string((c.smemBytes + 3u) / 4u) + "];");
  b.line("threadgroup " + mmaT + "* t_tg_a = reinterpret_cast<threadgroup " + mmaT + "*>(t_smem);");
  b.line("threadgroup " + mmaT + "* t_tg_b = reinterpret_cast<threadgroup " + mmaT + "*>(reinterpret_cast<threadgroup uchar*>(t_smem)+" + std::to_string(p.numBufs * aSlot * dtypeBytes(p.mmaDt)) + "u);");
  b.line("uint t_sg_row = (tenon_sgid/" + std::to_string(c.sgN) + "u)*" + std::to_string(c.tm * 8u) + "u, t_sg_col = (tenon_sgid%" + std::to_string(c.sgN) + "u)*" + std::to_string(c.tn * 8u) + "u;");
  b.line(accSgT + " t_acc[" + std::to_string(c.tm) + "][" + std::to_string(c.tn) + "];");
  b.line("for (uint i=0u; i<" + std::to_string(c.tm) + "u; ++i) for (uint j=0u; j<" + std::to_string(c.tn) + "u; ++j) t_acc[i][j] = " + accSgT + "(0.0f);");
  b.line("bool t_full_m = " + std::string(p.mBound ? ("(t_row0+" + std::to_string(c.bm) + "u<=t_M)") : "true") + ", t_full_n = " + std::string(p.nBound ? ("(t_col0+" + std::to_string(c.bn) + "u<=t_N)") : "true") + ";");
  if (p.isAtomic) b.line("if (t_k_begin >= t_k_end) return;");

  auto safeAB = [&](const std::string &sa, const std::string &sb, const std::string &kE, const std::string &aLd, const std::string &bLd, bool stA, bool stB) {
    std::string mCk = p.mBound ? "(t_gr<t_M)" : "true", nCk = p.nBound ? "(t_gc<t_N)" : "true";
    std::string kCk = p.kLoMask ? "(t_gk>=t_k_mask_lo && t_gk<t_k_end)" : "(t_gk<t_k_end)";
    b.line("for (uint i=tenon_tid; i<" + std::to_string(c.bm * c.bk) + "u; i+=" + std::to_string(c.tgThreads) + "u) { uint d0=i/" + std::to_string(stA ? c.bm : c.bk) + "u, d1=i%" + std::to_string(stA ? c.bm : c.bk) + "u, t_gr=t_row0+" + (stA ? "d1" : "d0") + ", t_gk=" + kE + "+" + (stA ? "d0" : "d1") + "; " + sa + "[d0*" + aLd + "+d1]=(" + mCk + "&&" + kCk + ")?" + mmaT + "(t_A[long(t_gr)*t_sam+long(t_gk)*t_sak]):" + mmaT + "(0.0f); }");
    b.line("for (uint i=tenon_tid; i<" + std::to_string(c.bk * c.bn) + "u; i+=" + std::to_string(c.tgThreads) + "u) { uint d0=i/" + std::to_string(stB ? c.bk : c.bn) + "u, d1=i%" + std::to_string(stB ? c.bk : c.bn) + "u, t_gk=" + kE + "+" + (stB ? "d1" : "d0") + ", t_gc=t_col0+" + (stB ? "d0" : "d1") + "; " + sb + "[d0*" + bLd + "+d1]=(" + kCk + "&&" + nCk + ")?" + mmaT + "(t_B[long(t_gk)*t_sbk+long(t_gc)*t_sbn]):" + mmaT + "(0.0f); }");
  };

  auto fastK = [&](bool aCm, bool bCm) {
    bool stA = aCm && p.useTm1, stB = bCm && p.useTm1;
    uint32_t aLd = (stA ? c.bm : c.bk) + c.padA, bLd = (stB ? c.bk : c.bn) + c.padB;
    uint32_t aBE = (stA ? c.bk : c.bm) * aLd, bBE = (stB ? c.bn : c.bk) * bLd;
    std::string aLdS = std::to_string(aLd) + "u", bLdS = std::to_string(bLd) + "u";
    uint32_t aNv = (c.bm * c.bk) / 4u, aVpr = (!aCm ? c.bk : c.bm) / 4u;
    uint32_t bNv = (c.bk * c.bn) / 4u, bVpr = (!bCm ? c.bn : c.bk) / 4u;
    auto oA = [&](const std::string &kE) { return [aCm, kE](const std::string &r, const std::string &c4) { return !aCm ? ("ulong(t_row0+" + r + ")*ulong(t_sam)+ulong(" + kE + "+" + c4 + ")") : ("ulong(" + kE + "+" + r + ")*ulong(t_sak)+ulong(t_row0+" + c4 + ")"); }; };
    auto oB = [&](const std::string &kE) { return [bCm, kE](const std::string &r, const std::string &c4) { return !bCm ? ("ulong(" + kE + "+" + r + ")*ulong(t_sbk)+ulong(t_col0+" + c4 + ")") : ("ulong(t_col0+" + r + ")*ulong(t_sbn)+ulong(" + kE + "+" + c4 + ")"); }; };
    b.line("uint t_k0 = t_k_begin, t_k_full_end = t_k_begin + ((t_k_end - t_k_begin) / " + std::to_string(c.bk) + "u) * " + std::to_string(c.bk) + "u;");
    if (p.numBufs == 1u) {
      b.line("for (; t_k0 < t_k_full_end; t_k0 += " + std::to_string(c.bk) + "u) {"); b.indent();
      emitVec4GmemLoad(b, p.aDt, p.mmaDt, aNv, aVpr, c.tgThreads, "t_A", oA("t_k0"), "t_ra");
      emitVec4GmemLoad(b, p.bDt, p.mmaDt, bNv, bVpr, c.tgThreads, "t_B", oB("t_k0"), "t_rb");
      emitVec4SramStore(b, p.mmaDt, aNv, aVpr, c.tgThreads, "t_tg_a", aLd, aCm && !p.useTm1, "t_ra");
      emitVec4SramStore(b, p.mmaDt, bNv, bVpr, c.tgThreads, "t_tg_b", bLd, bCm && !p.useTm1, "t_rb");
      b.line("threadgroup_barrier(mem_flags::mem_threadgroup);");
      emitGeneralCompute(b, p, "t_tg_a", "t_tg_b", aLdS, bLdS, stA, stB);
      b.line("threadgroup_barrier(mem_flags::mem_threadgroup);"); b.dedent(); b.line("}");
    } else {
      b.line("if (t_k0 < t_k_full_end) { uint t_buf = 0u; {"); b.indent();
      emitVec4GmemLoad(b, p.aDt, p.mmaDt, aNv, aVpr, c.tgThreads, "t_A", oA("t_k0"), "t_pa");
      emitVec4GmemLoad(b, p.bDt, p.mmaDt, bNv, bVpr, c.tgThreads, "t_B", oB("t_k0"), "t_pb");
      emitVec4SramStore(b, p.mmaDt, aNv, aVpr, c.tgThreads, "t_tg_a", aLd, aCm && !p.useTm1, "t_pa");
      emitVec4SramStore(b, p.mmaDt, bNv, bVpr, c.tgThreads, "t_tg_b", bLd, bCm && !p.useTm1, "t_pb");
      b.line("} threadgroup_barrier(mem_flags::mem_threadgroup);");
      b.line("for (; t_k0 + " + std::to_string(c.bk) + "u < t_k_full_end; t_k0 += " + std::to_string(c.bk) + "u) {"); b.indent();
      b.line("uint t_kn = t_k0+" + std::to_string(c.bk) + "u, t_nb = 1u-t_buf;");
      b.line("threadgroup " + mmaT + " *t_sa_cur=t_tg_a+t_buf*" + std::to_string(aBE) + "u, *t_sb_cur=t_tg_b+t_buf*" + std::to_string(bBE) + "u, *t_sa_nxt=t_tg_a+t_nb*" + std::to_string(aBE) + "u, *t_sb_nxt=t_tg_b+t_nb*" + std::to_string(bBE) + "u;");
      emitVec4GmemLoad(b, p.aDt, p.mmaDt, aNv, aVpr, c.tgThreads, "t_A", oA("t_kn"), "t_ra");
      emitVec4GmemLoad(b, p.bDt, p.mmaDt, bNv, bVpr, c.tgThreads, "t_B", oB("t_kn"), "t_rb");
      emitGeneralCompute(b, p, "t_sa_cur", "t_sb_cur", aLdS, bLdS, stA, stB);
      emitVec4SramStore(b, p.mmaDt, aNv, aVpr, c.tgThreads, "t_sa_nxt", aLd, aCm && !p.useTm1, "t_ra");
      emitVec4SramStore(b, p.mmaDt, bNv, bVpr, c.tgThreads, "t_sb_nxt", bLd, bCm && !p.useTm1, "t_rb");
      b.line("threadgroup_barrier(mem_flags::mem_threadgroup); t_buf = t_nb;"); b.dedent(); b.line("}");
      b.line("threadgroup " + mmaT + " *t_sa_cur=t_tg_a+t_buf*" + std::to_string(aBE) + "u, *t_sb_cur=t_tg_b+t_buf*" + std::to_string(bBE) + "u;");
      emitGeneralCompute(b, p, "t_sa_cur", "t_sb_cur", aLdS, bLdS, stA, stB);
      b.line("threadgroup_barrier(mem_flags::mem_threadgroup); t_k0 = t_k_full_end;"); b.dedent(); b.line("}");
    }
    b.line("if (t_k0 < t_k_end) {"); b.indent();
    safeAB("t_tg_a", "t_tg_b", "t_k0", aLdS, bLdS, stA, stB);
    b.line("threadgroup_barrier(mem_flags::mem_threadgroup);");
    emitGeneralCompute(b, p, "t_tg_a", "t_tg_b", aLdS, bLdS, stA, stB);
    b.line("threadgroup_barrier(mem_flags::mem_threadgroup);"); b.dedent(); b.line("}");
  };

  auto safeK = [&]() {
    std::string aLdS = std::to_string(c.bk + c.padA) + "u", bLdS = std::to_string(c.bn + c.padB) + "u";
    b.line("for (uint t_k0=t_k_begin; t_k0<t_k_end; t_k0+=" + std::to_string(c.bk) + "u) {"); b.indent();
    safeAB("t_tg_a", "t_tg_b", "t_k0", aLdS, bLdS, false, false);
    b.line("threadgroup_barrier(mem_flags::mem_threadgroup);");
    emitGeneralCompute(b, p, "t_tg_a", "t_tg_b", aLdS, bLdS, false, false);
    b.line("threadgroup_barrier(mem_flags::mem_threadgroup);"); b.dedent(); b.line("}");
  };

  bool aRm = (p.cAk == 1), aCm = (!aRm && p.cAm == 1), bRm = (p.cBn == 1), bCm = (!bRm && p.cBk == 1);
  bool known = (aRm || aCm) && (bRm || bCm);
  b.line("bool t_arm=(t_sak==1l), t_acm=(!t_arm&&t_sam==1l), t_brm=(t_sbn==1l), t_bcm=(!t_brm&&t_sbk==1l);");
  b.line("if (t_k_begin < t_k_end) { if (t_full_m && t_full_n && " + std::string(p.kLoMask ? "(t_k_mask_lo<=t_k_begin)" : "true") + ") {");
  b.indent();
  bool fb = true;
  auto br = [&](bool ac, bool bc, const char *cond) {
    if (known) { fb = false; fastK(ac, bc); return; }
    b.line(std::string(fb ? "if (" : "} else if (") + cond + ") {"); b.indent(); fb = false; fastK(ac, bc); b.dedent();
  };
  if (!aCm && (!p.cAk || *p.cAk == 1) && !bCm && (!p.cBn || *p.cBn == 1)) br(false, false, "t_arm && t_brm");
  if (!aRm && (!p.cAm || *p.cAm == 1) && !bCm && (!p.cBn || *p.cBn == 1)) br(true, false, "t_acm && t_brm");
  if (!aCm && (!p.cAk || *p.cAk == 1) && !bRm && (!p.cBk || *p.cBk == 1)) br(false, true, "t_arm && t_bcm");
  if (!aRm && (!p.cAm || *p.cAm == 1) && !bRm && (!p.cBk || *p.cBk == 1)) br(true, true, "t_acm && t_bcm");
  if (!known) { if (!fb) { b.line("} else {"); b.indent(); safeK(); b.dedent(); b.line("}"); } else safeK(); }
  b.dedent(); b.line("} else {"); b.indent(); safeK(); b.dedent(); b.line("} }");

  std::string mCk = p.mBound ? "(t_gr < t_M)" : "true", nCk = p.nBound ? "(t_gc < t_N)" : "true";
  if (p.tail) {
    const auto &t = *p.tail;
    uint32_t bandR = c.tm * 8u;
    b.line("threadgroup " + accT + "* t_epi = reinterpret_cast<threadgroup " + accT + "*>(t_smem); uint t_tile_n = t_col0/" + std::to_string(c.bn) + "u;");
    b.line("for (uint t_rb=0u; t_rb<" + std::to_string(c.sgM) + "u; ++t_rb) {"); b.indent();
    b.line("if ((tenon_sgid/" + std::to_string(c.sgN) + "u)==t_rb) {");
    for (uint32_t i = 0u; i < c.tm; ++i)
      for (uint32_t j = 0u; j < c.tn; ++j)
        b.line("  simdgroup_store(t_acc[" + std::to_string(i) + "][" + std::to_string(j) + "], t_epi+" + std::to_string(i * 8u) + "u*" + std::to_string(c.bn) + "u+(t_sg_col+" + std::to_string(j * 8u) + "u), " + std::to_string(c.bn) + "u);");
    b.line("} threadgroup_barrier(mem_flags::mem_threadgroup);");
    if (isPool1dTail(t.kind)) {
      uint32_t kp = static_cast<uint32_t>(t.kernelSize), wins = c.bn / kp;
      bool isMax = (t.kind == "pool1d_max"); if (isMax) b.requireNanMinMax();
      double sc = isMax ? t.postScale : (t.postScale / static_cast<double>(kp));
      b.line("for (uint i=tenon_tid; i<" + std::to_string(bandR * wins) + "u; i+=" + std::to_string(c.tgThreads) + "u) {"); b.indent();
      b.line("uint t_lr=i/" + std::to_string(wins) + "u, t_w=i%" + std::to_string(wins) + "u, t_gr=t_row0+t_rb*" + std::to_string(bandR) + "u+t_lr, t_w0=t_col0+t_w*" + std::to_string(kp) + "u;");
      b.line("if (" + mCk + (p.nBound ? (" && (t_w0+" + std::to_string(kp) + "u<=t_N)") : "") + ") { float t_ap=" + std::string(isMax ? "-INFINITY;" : "0.0f;"));
      b.indent(); b.line("for (uint pk=0u; pk<" + std::to_string(kp) + "u; ++pk) { uint t_gc=t_w0+pk; float t_ev=float(t_epi[t_lr*" + std::to_string(c.bn) + "u+t_w*" + std::to_string(kp) + "u+pk]);");
      if (!p.epilogue.empty()) emitEpilogueDag(b, p.epilogue, "t_ev", "t_gc", makeElemIdx(p, "t_gr", "t_gc", true), p.slots);
      b.line(std::string("  t_ap = ") + (isMax ? "tenon_nanmax(t_ap, t_ev);" : "(t_ap + t_ev);") + " }");
      if (sc != 1.0) b.line("t_ap *= " + formatExactFloatLiteral(sc) + ";");
      b.line("t_C[long(t_gr)*t_scm+long(t_w0/" + std::to_string(kp) + "u)*t_scn] = " + cT + "(t_ap);");
      b.dedent(); b.line("} }"); b.dedent();
    } else {
      bool isLse = (t.kind == "row_logsumexp"), isMax = (t.kind == "row_max"), isMin = (t.kind == "row_min"), isMean = (t.kind == "row_mean");
      if (isLse) b.requireLseMerge(); else if (isMax || isMin) b.requireNanMinMax();
      std::string nT = p.nBound ? "float(t_N)" : ("float(tenon_npg." + std::string(axisComp(p.pidN)) + "*" + std::to_string(c.bn) + "u)");
      std::string psL = formatExactFloatLiteral(t.postScale);
      b.line("for (uint t_lr=tenon_tid; t_lr<" + std::to_string(bandR) + "u; t_lr+=" + std::to_string(c.tgThreads) + "u) { uint t_gr=t_row0+t_rb*" + std::to_string(bandR) + "u+t_lr;"); b.indent();
      b.line("if (" + mCk + ") { " + (isLse ? "float2 t_ra=float2(-INFINITY,0.0f);" : (std::string("float t_ra=") + (isMax ? "-INFINITY;" : (isMin ? "INFINITY;" : "0.0f;")))));
      b.indent(); b.line("for (uint t_lc=0u; t_lc<" + std::to_string(c.bn) + "u; ++t_lc) { uint t_gc=t_col0+t_lc; if (" + nCk + ") { float t_ev=float(t_epi[t_lr*" + std::to_string(c.bn) + "u+t_lc]);");
      if (!p.epilogue.empty()) emitEpilogueDag(b, p.epilogue, "t_ev", "t_gc", makeElemIdx(p, "t_gr", "t_gc", true), p.slots);
      b.line(std::string("  t_ra = ") + (isLse ? "tenon_lse_merge(t_ra, float2(t_ev, 1.0f));" : (isMax ? "tenon_nanmax(t_ra, t_ev);" : (isMin ? "tenon_nanmin(t_ra, t_ev);" : "(t_ra + t_ev);"))) + " } }");
      if (isLse) b.line("t_C[long(t_gr)*t_scm+long(t_tile_n)*2l+0l]=" + cT + "(t_ra.x); t_C[long(t_gr)*t_scm+long(t_tile_n)*2l+1l]=" + cT + "(t_ra.y);");
      else {
        if (isMean) b.line("t_ra *= (" + psL + " / " + nT + ");");
        else if (!isMax && !isMin && t.postScale != 1.0) b.line("t_ra *= " + psL + ";");
        else if ((isMax || isMin) && t.postScale != 1.0) b.line("if (tenon_npg." + std::string(axisComp(p.pidN)) + "==1u) t_ra *= " + psL + ";");
        b.line("t_C[long(t_gr)*t_scm+long(t_tile_n)*t_scn]=" + cT + "(t_ra);");
      }
      b.dedent(); b.line("} }"); b.dedent();
    }
    b.line("threadgroup_barrier(mem_flags::mem_threadgroup);"); b.dedent(); b.line("}");
    b.dedent(); b.line("}");
    return b.finish();
  }

  std::string dCond = (p.structure == "upper_triangular")
      ? (" && (int(t_row0+" + std::to_string(c.bm - 1u) + "u)+" + std::to_string(p.diagOff) + "<=int(t_col0))")
      : ((p.structure == "lower_triangular") ? (" && (int(t_col0+" + std::to_string(c.bn - 1u) + "u)<=int(t_row0)+" + std::to_string(p.diagOff) + ")") : "");
  if (!p.isAtomic && p.accDt == p.cDt && p.epilogue.empty()) {
    b.line("if (t_full_m && t_full_n && (t_scn==1l)" + dCond + ") {");
    for (uint32_t i = 0u; i < c.tm; ++i)
      for (uint32_t j = 0u; j < c.tn; ++j)
        b.line("  simdgroup_store(t_acc[" + std::to_string(i) + "][" + std::to_string(j) + "], t_C+ulong(t_row0+t_sg_row+" + std::to_string(i * 8u) + "u)*ulong(t_scm)+ulong(t_col0+t_sg_col+" + std::to_string(j * 8u) + "u), ulong(t_scm));");
    b.line("  return; }");
  }

  uint32_t sgLd = c.tn * 8u + 4u, sgE = (c.tm * 8u) * sgLd, epsg = (c.tm * 8u) * (c.tn * 8u);
  uint32_t maxSgs = std::max<uint32_t>(1u, (c.smemBytes / dtypeBytes(p.accDt)) / sgE);
  b.line("threadgroup " + accT + "* t_epi = reinterpret_cast<threadgroup " + accT + "*>(t_smem);");
  b.line("for (uint sb=0u; sb<" + std::to_string(c.numSg) + "u; sb+=" + std::to_string(maxSgs) + "u) {"); b.indent();
  b.line("if (tenon_sgid>=sb && tenon_sgid<sb+" + std::to_string(maxSgs) + "u) { threadgroup " + accT + "* sgs=t_epi+(tenon_sgid-sb)*" + std::to_string(sgE) + "u;");
  for (uint32_t i = 0u; i < c.tm; ++i)
    for (uint32_t j = 0u; j < c.tn; ++j)
      b.line("  simdgroup_store(t_acc[" + std::to_string(i) + "][" + std::to_string(j) + "], sgs+" + std::to_string(i * 8u) + "u*" + std::to_string(sgLd) + "u+" + std::to_string(j * 8u) + "u, " + std::to_string(sgLd) + ");");
  b.line("} threadgroup_barrier(mem_flags::mem_threadgroup);");
  b.line("uint act = min(" + std::to_string(maxSgs) + "u, " + std::to_string(c.numSg) + "u - sb);");
  b.line("for (uint idx=tenon_tid; idx<act*" + std::to_string(epsg) + "u; idx+=" + std::to_string(c.tgThreads) + "u) {"); b.indent();
  b.line("uint lsg=idx/" + std::to_string(epsg) + "u, rem=idx%" + std::to_string(epsg) + "u, lr=rem/" + std::to_string(c.tn * 8u) + "u, lc=rem%" + std::to_string(c.tn * 8u) + "u, gsg=sb+lsg;");
  b.line("uint t_gr=t_row0+(gsg/" + std::to_string(c.sgN) + "u)*" + std::to_string(c.tm * 8u) + "u+lr, t_gc=t_col0+(gsg%" + std::to_string(c.sgN) + "u)*" + std::to_string(c.tn * 8u) + "u+lc;");
  b.line("if (" + mCk + " && " + nCk + ") { " + accT + " t_val = t_epi[lsg*" + std::to_string(sgE) + "u+lr*" + std::to_string(sgLd) + "u+lc];"); b.indent();
  std::string triP = (p.structure == "upper_triangular") ? ("int(t_gr)+" + std::to_string(p.diagOff) + "<=int(t_gc)")
                                                         : ((p.structure == "lower_triangular") ? ("int(t_gc)<=int(t_gr)+" + std::to_string(p.diagOff)) : "");
  if (p.isAtomic) {
    b.line((triP.empty() ? "" : ("if (" + triP + ") ")) + std::string("tenon_atomic_add_f32(t_C+long(t_gr)*t_scm+long(t_gc)*t_scn, float(t_val));"));
  } else {
    if (!triP.empty()) b.line("t_val = (" + triP + ") ? t_val : " + accT + "(0.0f);");
    if (!p.epilogue.empty()) { b.line("{ float t_ev=float(t_val);"); emitEpilogueDag(b, p.epilogue, "t_ev", "t_gc", makeElemIdx(p, "t_gr", "t_gc", false), p.slots); b.line("t_val=" + accT + "(t_ev); }"); }
    b.line("t_C[long(t_gr)*t_scm+long(t_gc)*t_scn] = " + cT + "(t_val);");
  }
  b.dedent(); b.line("} } threadgroup_barrier(mem_flags::mem_threadgroup);"); b.dedent(); b.line("}");
  b.dedent(); b.line("}");
  return b.finish();
}

// ============================================================================
// Section 5 & 6: Family 2 (tenon_hl.grouped_gemm) & Family 3 (tenon_hl.quant_dot)
// ============================================================================

static TranslateResult makeL3Result(func::FuncOp fn, MslBuilder &b, uint32_t tgT,
                                    const CompileOptions &opts, std::vector<ParamSlot> slots) {
  TranslateResult tr;
  tr.ok = true; tr.msl_source = b.finish();
  tr.launch_spec.entry_name = fn.getName().str();
  tr.launch_spec.tg_x = tgT; tr.launch_spec.tg_y = tr.launch_spec.tg_z = 1u;
  tr.launch_spec.vec_width = 4u; tr.launch_spec.fast_math = opts.fast_math;
  tr.launch_spec.param_slots = std::move(slots);
  return tr;
}

static TranslateResult translateGroupedGemm(func::FuncOp fn, GroupedGemmOp op, const CompileOptions &opts) {
  TranslateResult tr;
  auto ins = op.getInputs();
  if (ins.size() != 7) { tr.error = "grouped_gemm expects 7 operands"; return tr; }
  auto slots = buildParamSlots(fn);
  auto aI = resolvePtrArg(ins[0]), wI = resolvePtrArg(ins[1]),
       oI = resolvePtrArg(ins[2]), outI = resolvePtrArg(ins[3]);
  auto eE = resolveScalarLong(ins[4], slots), nE = resolveScalarLong(ins[5], slots), kE = resolveScalarLong(ins[6], slots);
  if (!aI || !wI || !oI || !outI || !eE || !nE || !kE || *outI == *aI || *outI == *wI || *outI == *oI) {
    tr.error = "grouped_gemm invalid operands"; return tr;
  }
  slots[*outI].writable = true;
  ScalarDType dt = slots[*aI].dtype;
  if (!isFloatDType(dt) || slots[*wI].dtype != dt || slots[*outI].dtype != dt) {
    tr.error = "grouped_gemm requires matching F32/F16 A/W/Out"; return tr;
  }
  uint32_t bm = resolvePosConstexpr(fn, {"BLOCK_M", "BM"}, static_cast<uint32_t>(op.getBm())),
           bn = resolvePosConstexpr(fn, {"BLOCK_N", "BN"}, static_cast<uint32_t>(op.getBn())),
           bk = resolvePosConstexpr(fn, {"BLOCK_K", "BK"}, static_cast<uint32_t>(op.getBk())),
           nSg = resolvePosConstexpr(fn, {"NUM_SG", "NUM_SIMDGROUPS"}, static_cast<uint32_t>(op.getNumSimdgroups()));
  bool transB = op.getTransposeB(), pers = op.getPersistent();
  if (auto v = lookupConstexprInt(fn, "TRANSPOSE_B")) transB = (*v != 0);
  if (auto v = lookupConstexprInt(fn, "PERSISTENT")) pers = (*v != 0);

  // Stage W transposed into t_sb[k * bLd + n] (bNativeT=false) so fragment loads
  // stay vectorized float2/half2 reads. Use pad=2 on F32 when it unlocks an extra
  // TG/core in 32 KB SRAM (e.g. 32x128x16: 10,624 B <= 10,922 B -> 3 TGs/core).
  uint32_t padOverride = UINT32_MAX;
  if (dt == ScalarDType::F32) {
    uint32_t s4 = (bm * (bk + 4u) + bk * (bn + 4u)) * 4u;
    uint32_t s2 = (bm * (bk + 2u) + bk * (bn + 2u)) * 4u;
    if ((s4 > 32768u && s2 <= 32768u) ||
        (s4 <= 32768u && s2 > 0u &&
         std::min(4u, 32768u / s2) > std::min(4u, 32768u / s4)))
      padOverride = 2u;
  }
  SgmmTileConfig c;
  if (!computeSgmmTileConfig(bm, bn, bk, nSg, dt == ScalarDType::F16,
                             /*bNativeT=*/false, 0u, 32768u, c, tr.error,
                             padOverride))
    return tr;

  bool aAl16 = (getArgAlignment(fn, *aI) >= 16), wAl16 = (getArgAlignment(fn, *wI) >= 16);
  bool aIdx32 = isArgIdx32Safe(fn, *aI), wIdx32 = isArgIdx32Safe(fn, *wI);
  auto valDiv4 = [&](Value v) -> bool {
    if (auto arg = mlir::dyn_cast<BlockArgument>(v))
      return getArgDivisibility(fn, arg.getArgNumber()) >= 4;
    if (auto cst = v.getDefiningOp<arith::ConstantOp>())
      if (auto ia = mlir::dyn_cast<IntegerAttr>(cst.getValue())) return (ia.getInt() % 4) == 0;
    return false;
  };
  bool nDiv4 = valDiv4(ins[5]), kDiv4 = valDiv4(ins[6]);
  bool aAl4 = aAl16 && kDiv4 && ((c.bk % 4u) == 0u);
  bool wAl4 = wAl16 && (transB ? (kDiv4 && ((c.bk % 4u) == 0u)) : (nDiv4 && ((c.bn % 4u) == 0u)));

  MslBuilder b;
  if (c.isF16) b.requireMma2F16(); else b.requireMma2F32();
  BuiltinUsage bu; bu.gid = bu.npg = bu.tid = bu.lane = bu.sgid = true;
  b.line("[[max_total_threads_per_threadgroup(" + std::to_string(c.tgThreads) + ")]]");
  emitKernelSignature(b, fn.getName().str(), slots, bu);
  b.line("(void)tenon_npg;");

  std::string sramT = scalarDTypeToMsl(dt), zS = c.isF16 ? "0.0h" : "0.0f";
  b.line("long t_El=" + *eE + ", t_Nl=" + *nE + ", t_Kl=" + *kE + "; if (t_El<=0L||t_Nl<=0L||t_Kl<0L) return;");
  b.line("uint t_E=uint(t_El), t_N=uint(t_Nl), t_K=uint(t_Kl), t_tiles_n=(t_N+" + std::to_string(c.bn - 1u) + "u)/" + std::to_string(c.bn) + "u;");
  b.line("alignas(16) threadgroup " + sramT + " t_sa[" + std::to_string(c.bm * c.aLd) + "]; alignas(16) threadgroup " + sramT + " t_sb[" + std::to_string(c.sbElems) + "];");
  emitSgmmLaneCoords(b, c);

  auto emitBody = [&]() {
    uint32_t aNv = (c.bm * c.bk) / 4u, aVpr = c.bk / 4u, bNv = (c.bk * c.bn) / 4u, bVpr = (transB ? c.bk : c.bn) / 4u;
    uint32_t totPer = (aNv + c.tgThreads - 1u) / c.tgThreads + (bNv + c.tgThreads - 1u) / c.tgThreads;
    bool usePref = (c.tm * c.tn <= 16u) && (totPer <= 6u);
    bool useTailPref = usePref && (totPer <= (c.bk == 16u ? 6u : 4u));
    bool pipeKs = (c.tm * c.tn <= 8u) && (c.bk == 16u);
    std::string aLdS = std::to_string(c.aLd) + "u", bLdS = std::to_string(c.bLd) + "u";
    std::string aT = aIdx32 ? "uint" : "ulong", wT = wIdx32 ? "uint" : "ulong";
    HoistedVec4Plan aFull{"a", dt, dt, aNv, aVpr, c.tgThreads, c.aLd, c.bk, "t_Ae", "t_sa",
                          aT, "t_row0", aT + "(t_K)", "", true, false, aAl4};
    HoistedVec4Plan aTail = aFull;
    aTail.mLim = "t_m_e";
    HoistedVec4Plan bPlan{"b", dt, dt, bNv, bVpr, c.tgThreads, c.bLd, c.bk, "t_We", "t_sb",
                          wT, "t_col0", wT + (transB ? "(t_K)" : "(t_N)"), "", transB, transB, wAl4};
    b.line("device const " + sramT + " *t_Ae=" + slots[*aI].name + "+ulong(t_s_e)*ulong(t_K), *t_We=" + slots[*wI].name + "+ulong(t_expert)*ulong(t_N)*ulong(t_K);");
    for (uint32_t i = 0u; i < c.tm; ++i)
      for (uint32_t j = 0u; j < c.tn; ++j)
        b.line("float2 t_c_" + std::to_string(i) + "_" + std::to_string(j) + " = float2(0.0f);");
    b.line("bool t_full_m=(t_row0+" + std::to_string(c.bm) + "u<=t_m_e), t_full_n=(t_col0+" + std::to_string(c.bn) + "u<=t_N); uint t_k0=0u;");
    b.line("if (t_full_n) { uint t_k_full_end = t_K & ~" + std::to_string(c.bk - 1u) + "u; if (t_full_m) {"); b.indent();
    emitPrefetchedKLoop(b, c.bk, usePref, pers,
      [&](const std::string &pr) { aFull.emitLoad(b, pr); },
      [&](const std::string &pr) { bPlan.emitLoad(b, pr); },
      [&](const std::string &pr) { aFull.emitStore(b, pr); },
      [&](const std::string &pr) { bPlan.emitStore(b, pr); },
      [&]() { emitSgmmMma2Compute(b, c, "t_sa", "t_sb", pipeKs); },
      [&]() { aFull.emitSetup(b); bPlan.emitSetup(b); },
      [&]() { aFull.emitAdvance(b); bPlan.emitAdvance(b); });
    b.dedent(); b.line("} else {"); b.indent();
    emitPrefetchedKLoop(b, c.bk, useTailPref, pers,
      [&](const std::string &pr) { aTail.emitLoad(b, pr); },
      [&](const std::string &pr) { bPlan.emitLoad(b, pr); },
      [&](const std::string &pr) { aTail.emitStore(b, pr); },
      [&](const std::string &pr) { bPlan.emitStore(b, pr); },
      [&]() { emitSgmmMma2Compute(b, c, "t_sa", "t_sb", pipeKs); },
      [&]() { aTail.emitSetup(b); bPlan.emitSetup(b); },
      [&]() { aTail.emitAdvance(b); bPlan.emitAdvance(b); });
    b.dedent(); b.line("} }");
    b.line("if (t_k0 < t_K) {"); b.indent();
    if (!pers && (usePref || useTailPref))
      b.line("if (t_k0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);");
    b.line("for (; t_k0 < t_K; t_k0 += " + std::to_string(c.bk) + "u) {"); b.indent();
    b.line("for (uint i=tenon_tid; i<" + std::to_string(c.bm * c.bk) + "u; i+=" + std::to_string(c.tgThreads) + "u) { uint r=i/" + std::to_string(c.bk) + "u, cl=i%" + std::to_string(c.bk) + "u, gr=t_row0+r, gk=t_k0+cl; t_sa[r*" + aLdS + "+cl]=(gr<t_m_e&&gk<t_K)?t_Ae[ulong(gr)*ulong(t_K)+ulong(gk)]:" + zS + "; }");
    b.line("for (uint i=tenon_tid; i<" + std::to_string(c.bk * c.bn) + "u; i+=" + std::to_string(c.tgThreads) + "u) { " +
           (transB ? ("uint r=i/" + std::to_string(c.bk) + "u, cl=i%" + std::to_string(c.bk) + "u, gc=t_col0+r, gk=t_k0+cl; t_sb[cl*" + bLdS + "+r]=(gk<t_K&&gc<t_N)?t_We[ulong(gc)*ulong(t_K)+ulong(gk)]:" + zS + "; }")
                   : ("uint r=i/" + std::to_string(c.bn) + "u, cl=i%" + std::to_string(c.bn) + "u, gk=t_k0+r, gc=t_col0+cl; t_sb[r*" + bLdS + "+cl]=(gk<t_K&&gc<t_N)?t_We[ulong(gk)*ulong(t_N)+ulong(gc)]:" + zS + "; }")));
    b.line("threadgroup_barrier(mem_flags::mem_threadgroup);"); emitSgmmMma2Compute(b, c, "t_sa", "t_sb", pipeKs);
    b.line("threadgroup_barrier(mem_flags::mem_threadgroup);"); b.dedent(); b.line("}");
    b.dedent(); b.line("}");
    b.line("device " + sramT + "* t_Oe=" + slots[*outI].name + "+ulong(t_s_e)*ulong(t_N);");
    b.line("if (t_full_m && t_full_n) {"); b.indent(); emitMma2DirectStore(b, c, "t_Oe", "ulong(t_N)", dt);
    b.dedent(); b.line("} else {"); b.indent(); emitMma2MaskedStore(b, c, "t_Oe", "t_N", "1", true, "t_m_e", "t_N", dt);
    b.dedent(); b.line("}");
  };

  std::string offN = slots[*oI].name;
  if (pers) {
    b.line("uint t_pe=0u, t_pts=0u, t_pte=0u, t_pse=0u, t_pme=0u, t_ptme=0u;");
    b.line("for (uint ti=tenon_gid.x; ; ti+=tenon_npg.x) {"); b.indent();
    b.line("while (ti>=t_pte && t_pe<t_E) { long o0=long(" + offN + "[t_pe]), o1=long(" + offN + "[t_pe+1u]); uint mc=(o1>o0)?uint(o1-o0):0u, tmc=(mc+" + std::to_string(c.bm - 1u) + "u)/" + std::to_string(c.bm) + "u; t_pts=t_pte; t_pte+=tmc*t_tiles_n; t_pse=(o0>0L)?uint(o0):0u; t_pme=mc; t_ptme=tmc; t_pe+=1u; }");
    b.line("if (ti>=t_pte) break;");
    b.line("uint lt=ti-t_pts, pm, pn;");
    emitGroupedMInnerTile(b, "lt", "t_ptme", "t_tiles_n", "pm", "pn");
    b.line("uint t_expert=t_pe-1u, t_s_e=t_pse, t_m_e=t_pme, t_row0=pm*" + std::to_string(c.bm) + "u, t_col0=pn*" + std::to_string(c.bn) + "u;");
    emitBody(); b.dedent(); b.line("}");
  } else {
    b.line("uint t_expert=0u, t_s_e=0u, t_m_e=0u, t_row0=0u, t_col0=0u;");
    b.line("if (tenon_npg.z>1u || tenon_npg.y>1u) { t_expert=tenon_gid.z; if (t_expert>=t_E) return; long o0=long(" + offN + "[t_expert]), o1=long(" + offN + "[t_expert+1u]); if (o1<=o0) return; t_s_e=(o0>0L)?uint(o0):0u; t_m_e=uint(o1-o0); t_row0=tenon_gid.y*" + std::to_string(c.bm) + "u; t_col0=tenon_gid.x*" + std::to_string(c.bn) + "u; if (t_row0>=t_m_e||t_col0>=t_N) return; } else {");
    b.indent();
    b.line("uint ts=0u, te=0u, tme=0u; bool fnd=false; long o0=long(" + offN + "[0]);");
    b.line("for (uint e=0u; e<t_E; ++e) { long o1=long(" + offN + "[e+1u]); uint me=(o1>o0)?uint(o1-o0):0u, tmc=(me+" + std::to_string(c.bm - 1u) + "u)/" + std::to_string(c.bm) + "u; ts=te; te+=tmc*t_tiles_n; if (tenon_gid.x<te) { t_expert=e; t_s_e=(o0>0L)?uint(o0):0u; t_m_e=me; tme=tmc; fnd=true; break; } o0=o1; }");
    b.line("if (!fnd) return; uint lt=tenon_gid.x-ts, pm, pn;");
    emitGroupedMInnerTile(b, "lt", "tme", "t_tiles_n", "pm", "pn");
    b.line("t_row0=pm*" + std::to_string(c.bm) + "u; t_col0=pn*" + std::to_string(c.bn) + "u;");
    b.dedent(); b.line("}");
    emitBody();
  }
  b.dedent(); b.line("}");
  auto res = makeL3Result(fn, b, c.tgThreads, opts, std::move(slots));
  res.launch_spec.fast_math = true;
  return res;
}

static TranslateResult translateQuantDot(func::FuncOp fn, QuantDotOp op, const CompileOptions &opts) {
  TranslateResult tr;
  auto ins = op.getInputs();
  uint32_t grp = resolvePosConstexpr(fn, {"GROUP_SIZE"}, static_cast<uint32_t>(op.getGroupSize()));
  if (ins.size() != 8 || op.getBits() != 4 || grp == 0u || (grp % 8u) != 0u) {
    tr.error = "quant_dot requires 8 operands, bits=4, group_size multiple of 8"; return tr;
  }
  auto slots = buildParamSlots(fn);
  auto aI = resolvePtrArg(ins[0]), qwI = resolvePtrArg(ins[1]),
       scI = resolvePtrArg(ins[2]), zpI = resolvePtrArg(ins[3]), outI = resolvePtrArg(ins[4]);
  auto mE = resolveScalarLong(ins[5], slots), nE = resolveScalarLong(ins[6], slots), kE = resolveScalarLong(ins[7], slots);
  if (!aI || !qwI || !scI || !zpI || !outI || !mE || !nE || !kE) { tr.error = "quant_dot invalid operands"; return tr; }
  slots[*outI].writable = true;
  ScalarDType aDt = slots[*aI].dtype, scDt = slots[*scI].dtype, zpDt = slots[*zpI].dtype, outDt = slots[*outI].dtype;
  if (!isFloatDType(aDt) || !isFloatDType(scDt) || !isFloatDType(zpDt) || !isFloatDType(outDt)) {
    tr.error = "quant_dot requires F16/F32 A/Scales/Zeros/Out"; return tr;
  }
  uint32_t bm = resolvePosConstexpr(fn, {"BLOCK_M", "BM"}, static_cast<uint32_t>(op.getBm())),
           bn = resolvePosConstexpr(fn, {"BLOCK_N", "BN"}, static_cast<uint32_t>(op.getBn())),
           bk = resolvePosConstexpr(fn, {"BLOCK_K", "BK"}, static_cast<uint32_t>(op.getBk())),
           nSg = resolvePosConstexpr(fn, {"NUM_SG", "NUM_SIMDGROUPS"}, static_cast<uint32_t>(op.getNumSimdgroups()));
  bool sym = op.getSymmetric();
  if (auto v = lookupConstexprInt(fn, "SYMMETRIC")) sym = (*v != 0);

  SgmmTileConfig c;
  if (!computeSgmmTileConfig(bm, bn, bk, nSg, aDt == ScalarDType::F16, false, 0u, 32768u, c, tr.error)) return tr;

  MslBuilder b;
  if (c.isF16) b.requireMma2F16(); else b.requireMma2F32();
  BuiltinUsage bu; bu.gid = bu.npg = bu.tid = bu.lane = bu.sgid = true;
  b.line("[[max_total_threads_per_threadgroup(" + std::to_string(c.tgThreads) + ")]]");
  emitKernelSignature(b, fn.getName().str(), slots, bu);

  std::string sramT = scalarDTypeToMsl(aDt), dq2 = c.isF16 ? "half2" : "float2", z2 = c.isF16 ? "half2(0.0h)" : "float2(0.0f)";
  std::string symZ = c.isF16 ? "half2(8.0h)" : "float2(8.0f)", zS = c.isF16 ? "0.0h" : "0.0f";
  std::string scP2 = (scDt == ScalarDType::F16) ? "packed_half2" : "packed_float2", zpP2 = (zpDt == ScalarDType::F16) ? "packed_half2" : "packed_float2";
  std::string aLdS = std::to_string(c.aLd) + "u", bLdS = std::to_string(c.bLd) + "u";

  b.line("long t_Ml=" + *mE + ", t_Nl=" + *nE + ", t_Kl=" + *kE + "; if (t_Ml<=0L||t_Nl<=0L||t_Kl<0L) return;");
  b.line("uint t_M=uint(t_Ml), t_N=uint(t_Nl), t_K=uint(t_Kl), t_tm=(t_M+" + std::to_string(c.bm - 1u) + "u)/" + std::to_string(c.bm) + "u, t_tn=(t_N+" + std::to_string(c.bn - 1u) + "u)/" + std::to_string(c.bn) + "u;");
  b.line("uint t_pid=(tenon_npg.y==1u)?tenon_gid.x:(tenon_gid.x*t_tm+tenon_gid.y); if (tenon_npg.y==1u ? (t_pid>=t_tm*t_tn) : (tenon_gid.x>=t_tn||tenon_gid.y>=t_tm)) return;");
  b.line("uint t_pm, t_pn;"); emitSerpentineTile(b, "t_pid", "t_tm", "t_tn", "t_pm", "t_pn");
  b.line("uint t_row0=t_pm*" + std::to_string(c.bm) + "u, t_col0=t_pn*" + std::to_string(c.bn) + "u;");
  b.line("device const uint* t_qw = reinterpret_cast<device const uint*>(" + slots[*qwI].name + ");");
  b.line("alignas(16) threadgroup " + sramT + " t_sa[" + std::to_string(c.bm * c.aLd) + "]; alignas(16) threadgroup " + sramT + " t_sb[" + std::to_string(c.sbElems) + "];");
  emitSgmmLaneCoords(b, c);
  for (uint32_t i = 0u; i < c.tm; ++i)
    for (uint32_t j = 0u; j < c.tn; ++j)
      b.line("float2 t_c_" + std::to_string(i) + "_" + std::to_string(j) + " = float2(0.0f);");

  uint32_t kW = c.bk / 8u, nP = c.bn / 2u, totP = kW * nP, bPer = (totP + c.tgThreads - 1u) / c.tgThreads;
  uint32_t aNv = (c.bm * c.bk) / 4u, aVpr = c.bk / 4u, aPer = (aNv + c.tgThreads - 1u) / c.tgThreads;
  bool usePref = (c.tm * c.tn <= 16u) && (aPer + bPer * 2u <= 10u), sameG = (grp % c.bk) == 0u;
  auto oA = [](const std::string &r, const std::string &c4) { return "ulong(t_row0+" + r + ")*ulong(t_K)+ulong(t_k0+" + c4 + ")"; };
  auto ldB = [&](const std::string &pr) {
    for (uint32_t p = 0u; p < bPer; ++p) {
      std::string vi = "(tenon_tid+" + std::to_string(p * c.tgThreads) + "u)", rw = "(" + vi + "/" + std::to_string(nP) + "u)", c2 = "((" + vi + "%" + std::to_string(nP) + "u)*2u)", ps = std::to_string(p);
      std::string gE = sameG ? ("(t_k0/" + std::to_string(grp) + "u)") : ("((t_k0+" + rw + "*8u)/" + std::to_string(grp) + "u)");
      std::string qO = "ulong((t_k0>>3u)+" + rw + ")*ulong(t_N)+ulong(t_col0+" + c2 + ")", gO = "ulong(" + gE + ")*ulong(t_N)+ulong(t_col0+" + c2 + ")";
      std::string qE = "uint2(*(const device packed_uint2*)(t_qw+" + qO + "))", sE = dq2 + "(*(const device " + scP2 + "*)(" + slots[*scI].name + "+" + gO + "))";
      std::string zE = sym ? symZ : (dq2 + "(*(const device " + zpP2 + "*)(" + slots[*zpI].name + "+" + gO + "))");
      if ((p + 1u) * c.tgThreads > totP) {
        std::string gd = "(" + vi + "<" + std::to_string(totP) + "u)";
        b.line("uint2 " + pr + "_qw_" + ps + "=" + gd + "?" + qE + ":uint2(0u); " + dq2 + " " + pr + "_sc_" + ps + "=" + gd + "?" + sE + ":" + z2 + ", " + pr + "_zp_" + ps + "=" + gd + "?" + zE + ":" + z2 + ";");
      } else {
        b.line("uint2 " + pr + "_qw_" + ps + "=" + qE + "; " + dq2 + " " + pr + "_sc_" + ps + "=" + sE + ", " + pr + "_zp_" + ps + "=" + zE + ";");
      }
    }
  };
  auto stB = [&](const std::string &pr) {
    for (uint32_t p = 0u; p < bPer; ++p) {
      std::string vi = "(tenon_tid+" + std::to_string(p * c.tgThreads) + "u)", rw = "(" + vi + "/" + std::to_string(nP) + "u)", c2 = "((" + vi + "%" + std::to_string(nP) + "u)*2u)", ps = std::to_string(p);
      bool gd = (p + 1u) * c.tgThreads > totP;
      b.line((gd ? ("if (" + vi + "<" + std::to_string(totP) + "u) ") : "") + "{ uint r0=" + rw + "*8u, c2=" + c2 + "; " + dq2 + " zoff=-" + pr + "_zp_" + ps + "*" + pr + "_sc_" + ps + ";\n#pragma unroll");
      b.line("  for (uint j=0u; j<8u; ++j) { " + dq2 + " q=" + dq2 + "((" + pr + "_qw_" + ps + ".x>>(4u*j))&0xFu,(" + pr + "_qw_" + ps + ".y>>(4u*j))&0xFu); *(threadgroup " + dq2 + "*)(t_sb+(r0+j)*" + bLdS + "+c2)=fma(q," + pr + "_sc_" + ps + ",zoff); } }");
    }
  };

  b.line("bool t_full_m=(t_row0+" + std::to_string(c.bm) + "u<=t_M), t_full_n=(t_col0+" + std::to_string(c.bn) + "u<=t_N); uint t_k0=0u;");
  b.line("if (t_full_n) { uint t_k_full_end = t_K & ~" + std::to_string(c.bk - 1u) + "u; if (t_full_m) {"); b.indent();
  emitPrefetchedKLoop(b, c.bk, usePref, true,
    [&](const std::string &pr) { emitVec4GmemLoad(b, aDt, aDt, aNv, aVpr, c.tgThreads, slots[*aI].name, oA, pr); },
    ldB, [&](const std::string &pr) { emitVec4SramStore(b, aDt, aNv, aVpr, c.tgThreads, "t_sa", c.aLd, false, pr); },
    stB, [&]() { emitSgmmMma2Compute(b, c); });
  b.dedent(); b.line("} else {"); b.indent();
  emitPrefetchedKLoop(b, c.bk, false, true,
    [&](const std::string &pr) { emitVec4GmemLoad(b, aDt, aDt, aNv, aVpr, c.tgThreads, slots[*aI].name, oA, pr, "t_M"); },
    ldB, [&](const std::string &pr) { emitVec4SramStore(b, aDt, aNv, aVpr, c.tgThreads, "t_sa", c.aLd, false, pr); },
    stB, [&]() { emitSgmmMma2Compute(b, c); });
  b.dedent(); b.line("} }");

  b.line("if (t_k0 < t_K) { for (; t_k0 < t_K; t_k0 += " + std::to_string(c.bk) + "u) {"); b.indent();
  b.line("for (uint i=tenon_tid; i<" + std::to_string(c.bm * c.bk) + "u; i+=" + std::to_string(c.tgThreads) + "u) { uint r=i/" + std::to_string(c.bk) + "u, cl=i%" + std::to_string(c.bk) + "u, gr=t_row0+r, gk=t_k0+cl; t_sa[r*" + aLdS + "+cl]=(gr<t_M&&gk<t_K)?" + slots[*aI].name + "[ulong(gr)*ulong(t_K)+ulong(gk)]:" + zS + "; }");
  b.line("for (uint i=tenon_tid; i<" + std::to_string(kW * c.bn) + "u; i+=" + std::to_string(c.tgThreads) + "u) { uint rw=i/" + std::to_string(c.bn) + "u, cl=i%" + std::to_string(c.bn) + "u, gc=t_col0+cl, kb=t_k0+rw*8u;");
  b.line("  if (gc<t_N && kb<t_K) { uint qw=t_qw[ulong((t_k0>>3u)+rw)*ulong(t_N)+ulong(gc)], g=kb/" + std::to_string(grp) + "u; float sc=float(" + slots[*scI].name + "[ulong(g)*ulong(t_N)+ulong(gc)]), zp=" + (sym ? std::string("8.0f") : ("float(" + slots[*zpI].name + "[ulong(g)*ulong(t_N)+ulong(gc)])")) + ";\n#pragma unroll");
  b.line("    for (uint j=0u; j<8u; ++j) t_sb[(rw*8u+j)*" + bLdS + "+cl]=" + sramT + "((kb+j<t_K)?((float((qw>>(4u*j))&0xFu)-zp)*sc):0.0f); }");
  b.line("  else {\n#pragma unroll\n    for (uint j=0u; j<8u; ++j) t_sb[(rw*8u+j)*" + bLdS + "+cl]=" + zS + "; } }");
  b.line("threadgroup_barrier(mem_flags::mem_threadgroup);"); emitSgmmMma2Compute(b, c);
  b.line("threadgroup_barrier(mem_flags::mem_threadgroup);"); b.dedent(); b.line("} }");

  b.line("if (t_full_m && t_full_n) {"); b.indent(); emitMma2DirectStore(b, c, slots[*outI].name, "ulong(t_N)", outDt);
  b.dedent(); b.line("} else {"); b.indent(); emitMma2MaskedStore(b, c, slots[*outI].name, "t_N", "1", true, "t_M", "t_N", outDt);
  b.dedent(); b.line("} }");
  return makeL3Result(fn, b, c.tgThreads, opts, std::move(slots));
}

} // namespace

std::optional<TranslateResult>
tryTranslateKAlgebraGemmFunc(mlir::func::FuncOp funcOp, const CompileOptions &opts) {
  GroupedGemmOp groupedOp; QuantDotOp quantOp; bool hasDot = false;
  funcOp.walk([&](Operation *op) {
    if (!groupedOp) groupedOp = mlir::dyn_cast<GroupedGemmOp>(op);
    if (!quantOp) quantOp = mlir::dyn_cast<QuantDotOp>(op);
    if (mlir::isa<DotOp>(op)) hasDot = true;
  });
  if (groupedOp) {
    auto tr = translateGroupedGemm(funcOp, groupedOp, opts);
    tr.telemetry.translator = "MslKAlgebraGemmTranslator";
    tr.telemetry.op_family = "grouped_gemm";
    tr.telemetry.backend_path = "gemm_grouped_sgmm";
    tr.telemetry.decision_branch = "gemm_grouped_sgmm";
    tr.telemetry.reason = "tenon_hl.grouped_gemm";
    JsonObj fj; fj.u64("tg_threads", tr.launch_spec.tg_x);
    tr.telemetry.features_json = fj.finish();
    return tr;
  }
  if (quantOp) {
    auto tr = translateQuantDot(funcOp, quantOp, opts);
    tr.telemetry.translator = "MslKAlgebraGemmTranslator";
    tr.telemetry.op_family = "quant_dot";
    tr.telemetry.backend_path = "gemm_quant_dot_sgmm";
    tr.telemetry.decision_branch = "gemm_quant_dot_sgmm";
    tr.telemetry.reason = "tenon_hl.quant_dot";
    JsonObj fj; fj.u64("tg_threads", tr.launch_spec.tg_x);
    tr.telemetry.features_json = fj.finish();
    return tr;
  }
  if (!hasDot) return std::nullopt;

  DotPlan plan;
  if (!matchDotPlan(funcOp, plan, opts)) return std::nullopt;

  TranslateResult tr;
  tr.ok = true;
  tr.msl_source = plan.useMma2 ? emitDotMma2Msl(funcOp, plan) : emitDotGeneralSgmmMsl(funcOp, plan);
  tr.launch_spec.entry_name = funcOp.getName().str();
  tr.launch_spec.tg_x = plan.cfg.tgThreads; tr.launch_spec.tg_y = tr.launch_spec.tg_z = 1u;
  tr.launch_spec.vec_width = 4u; tr.launch_spec.fast_math = opts.fast_math;
  tr.launch_spec.param_slots = std::move(plan.slots);
  tr.telemetry.translator = "MslKAlgebraGemmTranslator";
  tr.telemetry.op_family = "gemm";
  std::string br = plan.useMma2 ? "gemm_dot_mma2_sgmm"
                                : (plan.numBufs >= 2u ? "gemm_dot_general_sgmm_db" : "gemm_dot_general_sgmm_sb");
  if (plan.splitK > 1u) br += "_splitk";
  if (plan.structure != "dense") br += "_" + plan.structure;
  tr.telemetry.backend_path = br;
  tr.telemetry.decision_branch = br;
  tr.telemetry.reason = "bm=" + std::to_string(plan.cfg.bm) + ",bn=" + std::to_string(plan.cfg.bn) +
                        ",bk=" + std::to_string(plan.cfg.bk) + ",num_sg=" + std::to_string(plan.cfg.numSg) +
                        ",num_bufs=" + std::to_string(plan.numBufs) + ",mma2=" + std::to_string(plan.useMma2 ? 1 : 0);
  JsonObj fj;
  fj.u64("bm", plan.cfg.bm).u64("bn", plan.cfg.bn).u64("bk", plan.cfg.bk)
    .u64("num_sg", plan.cfg.numSg).u64("tg_threads", plan.cfg.tgThreads)
    .u64("num_bufs", plan.numBufs).u64("pad_a", plan.cfg.padA).u64("smem_bytes", plan.cfg.smemBytes)
    .u64("swizzle_w", plan.swizzleW).u64("split_k", plan.splitK)
    .boolean("use_mma2", plan.useMma2).boolean("use_tm1", plan.useTm1)
    .boolean("interleave_sgmm", plan.interleaveSgmm).boolean("simple_2d", plan.simple2d)
    .boolean("is_atomic", plan.isAtomic).boolean("has_epi", !plan.epilogue.empty())
    .boolean("has_tail", plan.tail.has_value()).str("structure", plan.structure);
  tr.telemetry.features_json = fj.finish();
  return tr;
}

} // namespace tenon::m1::detail
