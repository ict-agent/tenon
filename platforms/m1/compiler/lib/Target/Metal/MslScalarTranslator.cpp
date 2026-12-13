#include "MslScalarTranslator.hpp"
#include "MslBuilder.hpp"
#include "MslExprEmitter.hpp"
#include "MslLockstep2DTranslator.hpp"
#include "MslTilePipelineTranslator.hpp"

#include "tenon-mlir/Dialects/TenonHL/TenonHLOps.h"
#include "tenon-mlir/Passes/ContiguityAnalysis.h"
#include "tenon-mlir/Passes/ScheduleUtils.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/TypeUtilities.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"

#include <algorithm>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace mlir;
using namespace mlir::tenon::hl;

namespace tenon::m1::detail {

namespace {

static int64_t getRank1Dim(Type ty) {
  auto rtt = mlir::dyn_cast<RankedTensorType>(ty);
  if (!rtt || rtt.getRank() != 1 || rtt.isDynamicDim(0))
    return 0;
  return rtt.getDimSize(0);
}

static bool onlyFeedsExpandDims(Value root) {
  if (root.use_empty())
    return false;
  SmallVector<Value, 16> worklist;
  DenseSet<Value> visited;
  worklist.push_back(root);
  visited.insert(root);
  bool sawExpand = false;
  while (!worklist.empty()) {
    Value cur = worklist.pop_back_val();
    for (Operation *user : cur.getUsers()) {
      if (mlir::isa<ExpandDimsOp>(user)) {
        sawExpand = true;
        continue;
      }
      if (mlir::isa<StoreOp, AtomicAddOp, BroadcastOp, scf::ForOp, scf::IfOp,
                    scf::WhileOp, scf::YieldOp, func::ReturnOp>(user))
        return false;
      if (user->getNumResults() != 1)
        return false;
      auto rtt = mlir::dyn_cast<RankedTensorType>(user->getResult(0).getType());
      if (!rtt || rtt.getRank() != 1)
        return false;
      if (visited.insert(user->getResult(0)).second)
        worklist.push_back(user->getResult(0));
    }
  }
  return sawExpand;
}

static std::optional<int64_t> matchConstInt(Value v) {
  if (auto sp = v.getDefiningOp<SplatOp>())
    v = sp.getInput();
  if (auto c = mlir::tenon::resolveConstInt(v))
    return *c;
  if (auto co = v.getDefiningOp<arith::ConstantOp>()) {
    if (auto da = mlir::dyn_cast<DenseElementsAttr>(co.getValue());
        da && da.isSplat() && mlir::isa<IntegerType>(da.getElementType()))
      return da.getSplatValue<APInt>().getSExtValue();
  }
  return std::nullopt;
}

static std::pair<Value, int64_t> decomposeConstAddOffset(Value off) {
  if (auto add = off.getDefiningOp<arith::AddIOp>()) {
    if (auto c = matchConstInt(add.getRhs()))
      return {add.getLhs(), *c};
    if (auto c = matchConstInt(add.getLhs()))
      return {add.getRhs(), *c};
  }
  return {off, 0};
}

static std::optional<int64_t> matchConstOffsetDelta(Value a, Value b,
                                                    int depth = 0) {
  if (!a || !b || depth > 8)
    return std::nullopt;
  if (a == b)
    return int64_t{0};
  auto [ra, ca] = decomposeConstAddOffset(a);
  auto [rb, cb] = decomposeConstAddOffset(b);
  if (ra == rb)
    return cb - ca;
  if (ca != 0 || cb != 0) {
    if (auto sub = matchConstOffsetDelta(ra, rb, depth + 1))
      return *sub + (cb - ca);
  }
  auto addA = a.getDefiningOp<arith::AddIOp>();
  auto addB = b.getDefiningOp<arith::AddIOp>();
  if (addA && addB) {
    if (addA.getLhs() == addB.getLhs())
      return matchConstOffsetDelta(addA.getRhs(), addB.getRhs(), depth + 1);
    if (addA.getRhs() == addB.getRhs())
      return matchConstOffsetDelta(addA.getLhs(), addB.getLhs(), depth + 1);
    if (addA.getLhs() == addB.getRhs())
      return matchConstOffsetDelta(addA.getRhs(), addB.getLhs(), depth + 1);
    if (addA.getRhs() == addB.getLhs())
      return matchConstOffsetDelta(addA.getLhs(), addB.getRhs(), depth + 1);
  }
  return std::nullopt;
}

struct KernelPlan {
  bool hasReduce = false;
  bool hasReduceAxis0 = false;
  bool hasReduceAxis1 = false;
  bool hasDot = false;
  bool hasAtomic = false;
  bool hasMultiD = false;
  bool hasAnyTensor = false;
  bool uniform1D = true;
  int64_t block1D = 0;
  int64_t dimM = 0;
  int64_t dimN = 0;
  int64_t annotatedVecWidth = 1;
  bool canUseVecFastPath = false;
  std::string vecRejectReason = "none";
  BuiltinUsage builtins;
  DenseMap<Value, Role2D> roles2D;
};

static KernelPlan analyzeKernel(func::FuncOp funcOp) {
  KernelPlan p;
  if (auto vw = funcOp->getAttrOfType<IntegerAttr>("tenon.vec_width"))
    p.annotatedVecWidth = vw.getInt();

  bool sawTensorMemOp = false;
  bool allMemOpsVecOk = true;
  int64_t W = p.annotatedVecWidth;
  Block &entry = funcOp.front();

  auto checkVecMemOp = [&](Value base, Value offset, Value mask, int64_t opVecW,
                           Block *opBlock, bool isLoad) {
    if (!isTensorValue(offset)) {
      if (isLoad && opBlock == &entry)
        return;
      allMemOpsVecOk = false;
      return;
    }
    sawTensorMemOp = true;
    auto memrefTy = mlir::dyn_cast<MemRefType>(base.getType());
    int64_t reqBytes = memrefTy
                           ? mlir::tenon::requiredVecAlignBytes(
                                 memrefTy.getElementType(), W)
                           : 0;
    bool blockOk = (opBlock == &entry);
    if (!blockOk && mlir::isa_and_nonnull<scf::ForOp>(opBlock->getParentOp()) &&
        opBlock->getParentOp()->getBlock() == &entry) {
      bool maskEntryInv =
          !mask || mlir::isa<BlockArgument>(mask) ||
          (mask.getDefiningOp() && mask.getDefiningOp()->getBlock() == &entry);
      blockOk = maskEntryInv;
    }
    if (W <= 1 || opVecW != W || reqBytes <= 0 ||
        mlir::tenon::getBaseAlignmentBytes(funcOp, base) < reqBytes ||
        !mlir::tenon::analyzeContiguous1DOffset(offset).has_value() ||
        !blockOk) {
      allMemOpsVecOk = false;
    }
  };

  funcOp.walk([&](Operation *op) {
    if (mlir::isa<ProgramIdOp>(op))
      p.builtins.gid = true;
    if (mlir::isa<NumProgramsOp>(op))
      p.builtins.npg = true;
    if (auto redOp = mlir::dyn_cast<ReduceOp>(op)) {
      p.hasReduce = true;
      p.builtins.tid = true;
      p.builtins.lane = true;
      p.builtins.sgid = true;
      if (auto inTy =
              mlir::dyn_cast<RankedTensorType>(redOp.getInput().getType())) {
        int64_t ax = redOp.getAxis();
        if (inTy.getRank() == 2 && ax >= 0 && ax < 2 &&
            inTy.getDimSize(ax) > 1) {
          if (ax == 0)
            p.hasReduceAxis0 = true;
          else
            p.hasReduceAxis1 = true;
        }
      }
    }
    if (auto scOp = mlir::dyn_cast<ScanOp>(op)) {
      p.hasReduce = true;
      p.hasReduceAxis1 = true;
      p.builtins.tid = true;
      p.builtins.lane = true;
      p.builtins.sgid = true;
    }
    if (mlir::isa<DotOp>(op))
      p.hasDot = true;
    if (mlir::isa<AtomicAddOp>(op))
      p.hasAtomic = true;

    for (Value res : op->getResults()) {
      auto rtt = mlir::dyn_cast<RankedTensorType>(res.getType());
      if (!rtt || !rtt.hasStaticShape())
        continue;
      if (rtt.getRank() == 1 && rtt.getNumElements() == 1 &&
          mlir::isa<ReduceOp>(op))
        continue;
      p.hasAnyTensor = true;
      p.builtins.tid = true;
      if (rtt.getRank() == 1) {
        int64_t d = rtt.getDimSize(0);
        if (p.block1D != 0 && p.block1D != d)
          p.uniform1D = false;
        p.block1D = std::max(p.block1D, d);
      } else if (rtt.getRank() == 2) {
        p.hasMultiD = true;
        p.uniform1D = false;
        p.dimM = std::max(p.dimM, rtt.getDimSize(0));
        p.dimN = std::max(p.dimN, rtt.getDimSize(1));
      } else {
        p.hasMultiD = true;
        p.uniform1D = false;
      }
    }

    if (auto loadOp = mlir::dyn_cast<LoadOp>(op))
      checkVecMemOp(loadOp.getBase(), loadOp.getOffset(), loadOp.getMask(),
                    loadOp.getVecWidth(), op->getBlock(), true);
    if (auto storeOp = mlir::dyn_cast<StoreOp>(op))
      checkVecMemOp(storeOp.getBase(), storeOp.getOffset(), storeOp.getMask(),
                    storeOp.getVecWidth(), op->getBlock(), false);
  });

  if (p.hasReduce) {
    bool is2D = p.hasMultiD && p.dimM > 0 && p.dimN > 0;
    int64_t R = is2D ? p.dimM : 1;
    int64_t C = is2D ? p.dimN : std::max<int64_t>(p.block1D, 1);
    p.roles2D = inferRoles2D(funcOp, R, C, is2D, p.hasReduceAxis1);
    funcOp.walk([&](ReduceOp redOp) {
      auto inTy = mlir::dyn_cast<RankedTensorType>(redOp.getInput().getType());
      int64_t ax = redOp.getAxis();
      if (!inTy || !inTy.hasStaticShape() || ax < 0 || ax >= inTy.getRank() ||
          inTy.getDimSize(ax) <= 1)
        return;
      if (isReduceCols(redOp.getOperation(), p.roles2D, is2D))
        p.hasReduceAxis1 = true;
      else
        p.hasReduceAxis0 = true;
    });
  }

  if ((W == 2 || W == 4) && !p.hasReduce && !p.hasDot && !p.hasAtomic &&
      !p.hasMultiD && p.uniform1D && p.block1D >= W && (p.block1D % W) == 0 &&
      sawTensorMemOp && allMemOpsVecOk) {
    bool masksOk = true;
    auto dummyScalar = [](Value) { return std::string("0"); };
    funcOp.walk([&](Operation *op) {
      Value mask;
      if (auto l = mlir::dyn_cast<LoadOp>(op))
        mask = l.getMask();
      else if (auto s = mlir::dyn_cast<StoreOp>(op))
        mask = s.getMask();
      if (mask &&
          !buildAllLanesTrueCond(mask, W, "tenon_ebase", dummyScalar)
               .has_value()) {
        masksOk = false;
      }
    });
    p.canUseVecFastPath = masksOk;
    if (!masksOk)
      p.vecRejectReason = "mask_not_vectorizable";
  } else {
    if (p.hasReduce)
      p.vecRejectReason = "has_reduce";
    else if (p.hasMultiD)
      p.vecRejectReason = "has_multi_d";
    else if (p.hasAtomic)
      p.vecRejectReason = "has_atomic";
    else if (!p.uniform1D)
      p.vecRejectReason = "non_uniform_1d";
    else if (!sawTensorMemOp)
      p.vecRejectReason = "no_tensor_mem_op";
    else if (W <= 1)
      p.vecRejectReason = "annotated_vec_width_1";
    else if (!allMemOpsVecOk)
      p.vecRejectReason = "mem_op_not_aligned_or_in_loop";
    else
      p.vecRejectReason = "block_not_multiple_of_vec";
  }
  return p;
}

class MslKernelTranslator {
public:
  MslKernelTranslator(func::FuncOp funcOp, const CompileOptions &opts)
      : funcOp_(funcOp), opts_(opts), plan_(analyzeKernel(funcOp)) {}

  TranslateResult run() {
    TranslateResult res;
    if (funcOp_.empty()) {
      res.error = "kernel func.func has empty body";
      return res;
    }

    if (plan_.hasReduce) {
      bool is2D = plan_.hasMultiD && plan_.dimM > 0 && plan_.dimN > 0;
      int64_t R = is2D ? plan_.dimM : 1;
      int64_t C = is2D ? plan_.dimN : std::max<int64_t>(plan_.block1D, 1);
      if (!canUseLockstepReducePath(funcOp_, R, C, is2D, plan_.roles2D))
        return translateTilePipelineFunc(funcOp_, opts_);
    }

    slots_ = buildParamSlots(funcOp_);
    fastMath_ = opts_.fast_math;
    if (auto fm = funcOp_->getAttrOfType<BoolAttr>("tenon.fast_math");
        fm && fm.getValue())
      fastMath_ = true;
    res.launch_spec.entry_name = funcOp_.getName().str();
    res.launch_spec.param_slots = slots_;
    res.launch_spec.fast_math = fastMath_;
    res.launch_spec.threadgroup_mem_bytes = 0;

    for (unsigned i = 0; i < funcOp_.getNumArguments(); ++i)
      baseEnv_[funcOp_.getArgument(i)] = slots_[i].name;

    std::string backendBranch;
    if (plan_.canUseVecFastPath) {
      int64_t W = plan_.annotatedVecWidth;
      int64_t numVecs = plan_.block1D / W;
      uint32_t tgX = chooseThreadgroupSize(numVecs, funcOp_);
      res.launch_spec.tg_x = tgX;
      res.launch_spec.vec_width = static_cast<uint32_t>(W);
      backendBranch = (W == 4) ? "scalar_vec4_fast" : "scalar_vec2_fast";
      if (!emitVecFastPath(W, tgX)) {
        res.error = error_;
        return res;
      }
    } else if (plan_.hasReduce) {
      res.launch_spec.vec_width = 1;
      if (!emitLockstepReduceFunc(
              funcOp_, opts_, fastMath_, plan_.hasMultiD, plan_.block1D,
              plan_.dimM, plan_.dimN, plan_.hasReduceAxis0,
              plan_.hasReduceAxis1, plan_.builtins, plan_.roles2D, slots_,
              baseEnv_, b_, res.launch_spec, lockstepFastLoopEmitted_,
              varCounter_, error_)) {
        res.error = error_;
        return res;
      }
      if (plan_.hasMultiD)
        backendBranch = "scalar_lockstep_reduce_2d";
      else
        backendBranch = lockstepFastLoopEmitted_
                            ? "scalar_lockstep_reduce_1d_fastloop"
                            : "scalar_lockstep_reduce_1d";
    } else {
      int64_t totalElems = 1;
      if (plan_.hasMultiD)
        totalElems = std::max<int64_t>(plan_.dimM * plan_.dimN, 1);
      else if (plan_.hasAnyTensor)
        totalElems = std::max<int64_t>(plan_.block1D, 1);
      uint32_t tgX =
          plan_.hasAnyTensor ? chooseThreadgroupSize(totalElems, funcOp_) : 1;
      res.launch_spec.tg_x = tgX;
      res.launch_spec.vec_width = 1;
      if (!emitStreamingElementwise(totalElems, tgX)) {
        res.error = error_;
        return res;
      }
      backendBranch =
          !plan_.hasAnyTensor
              ? "scalar_single_thread"
              : (plan_.hasMultiD ? "scalar_streaming_2d"
                                 : "scalar_streaming_1d");
    }

    res.ok = true;
    res.msl_source = b_.finish();
    res.telemetry.translator = "MslScalarTranslator";
    res.telemetry.op_family = plan_.hasReduce ? "reduce" : "elementwise";
    res.telemetry.backend_path = backendBranch;
    res.telemetry.decision_branch = backendBranch;
    res.telemetry.reason =
        plan_.canUseVecFastPath
            ? ("vec_fast_path_w" + std::to_string(plan_.annotatedVecWidth))
            : ("vec_rejected:" + plan_.vecRejectReason);
    JsonObj fj;
    fj.i64("annotated_vec_width", plan_.annotatedVecWidth)
        .u64("launch_vec_width", res.launch_spec.vec_width)
        .u64("tg_x", res.launch_spec.tg_x)
        .i64("block_1d", plan_.block1D)
        .i64("dim_m", plan_.dimM)
        .i64("dim_n", plan_.dimN)
        .boolean("has_multi_d", plan_.hasMultiD)
        .boolean("has_reduce", plan_.hasReduce)
        .boolean("has_reduce_axis0", plan_.hasReduceAxis0)
        .boolean("has_reduce_axis1", plan_.hasReduceAxis1)
        .boolean("has_atomic", plan_.hasAtomic)
        .boolean("can_use_vec_fast_path", plan_.canUseVecFastPath)
        .boolean("lockstep_fast_loop", lockstepFastLoopEmitted_)
        .str("vec_reject_reason", plan_.vecRejectReason);
    res.telemetry.features_json = fj.finish();
    return res;
  }

private:
  static constexpr const char *kComp[4] = {".x", ".y", ".z", ".w"};

  struct VecLane {
    std::string vecVar;
    int lane = 0;
    Type elemTy;
  };

  struct Vec4YieldGroup {
    int indices[4] = {-1, -1, -1, -1};
    std::string varName;
    std::string vty;
    Type elemTy;
  };

  struct ScalarYieldPlan {
    std::vector<std::string> scalarTargets;
    std::vector<Vec4YieldGroup> vec4Groups;
  };

  struct CoalescedLoad4 {
    LoadOp ops[4];
    Value root;
    int64_t c0 = 0;
    int width = 4;
    bool aligned = false;
  };

  struct CoalescedStore4 {
    StoreOp ops[4];
    Value root;
    int64_t c0 = 0;
    int width = 4;
    bool aligned = false;
  };

  func::FuncOp funcOp_;
  CompileOptions opts_;
  bool fastMath_ = false;
  bool lockstepFastLoopEmitted_ = false;
  KernelPlan plan_;
  std::vector<ParamSlot> slots_;
  MslBuilder b_;
  DenseMap<Value, std::string> baseEnv_;
  int varCounter_ = 0;
  std::string error_;

  std::string freshVar(const std::string &prefix = "v") {
    return prefix + std::to_string(varCounter_++);
  }

  bool isHoistableTopLevelScalar(Operation *op,
                                 const DenseSet<Value> &hoisted) const {
    if (mlir::isa<func::ReturnOp, scf::ForOp, scf::IfOp, scf::WhileOp, LoadOp,
                  StoreOp, AtomicAddOp, ReduceOp, ArangeOp, SplatOp,
                  ExpandDimsOp, BroadcastOp, memref::CastOp>(op) ||
        op->getNumRegions() > 0)
      return false;
    for (Value r : op->getResults()) {
      if (isTensorValue(r))
        return false;
    }
    for (Value operand : op->getOperands()) {
      if (isTensorValue(operand))
        return false;
      if (!mlir::isa<BlockArgument>(operand) && !hoisted.contains(operand))
        return false;
    }
    return true;
  }

  static bool isSlpCandidateOp(Operation *op) {
    if (op->getNumResults() != 1)
      return false;
    Type et = getElementTypeOrSelf(op->getResult(0).getType());
    if (!et.isF32() && !et.isF16())
      return false;
    return mlir::isa<math::ExpOp, math::Exp2Op, math::LogOp, math::Log2Op,
                     math::SqrtOp, math::RsqrtOp, math::AbsFOp, arith::NegFOp,
                     math::SinOp, math::CosOp, math::TanhOp, math::FloorOp,
                     math::CeilOp, math::RoundOp, math::RoundEvenOp,
                     math::TruncOp, arith::AddFOp, arith::SubFOp, arith::MulFOp,
                     arith::DivFOp, arith::MaximumFOp, arith::MinimumFOp,
                     arith::MaxNumFOp, arith::MinNumFOp, math::FmaOp>(op);
  }

  static bool isCommutativeSlpOp(Operation *op) {
    return mlir::isa<arith::AddFOp, arith::MulFOp, arith::MaximumFOp,
                     arith::MinimumFOp, arith::MaxNumFOp, arith::MinNumFOp>(op);
  }

  static Value canonicalizeScalarVal(Value v) {
    for (int d = 0; d < 8 && v; ++d) {
      if (auto sp = v.getDefiningOp<SplatOp>())
        v = sp.getInput();
      else if (auto bc = v.getDefiningOp<BroadcastOp>())
        v = bc.getInput();
      else if (auto ed = v.getDefiningOp<ExpandDimsOp>())
        v = ed.getInput();
      else
        break;
    }
    return v;
  }

  static bool sameBroadcastScalar(Value a, Value b) {
    Value ca = canonicalizeScalarVal(a);
    Value cb = canonicalizeScalarVal(b);
    if (ca == cb)
      return true;
    auto cstA = ca.getDefiningOp<arith::ConstantOp>();
    auto cstB = cb.getDefiningOp<arith::ConstantOp>();
    if (cstA && cstB) {
      Type ta = getElementTypeOrSelf(cstA.getType());
      Type tb = getElementTypeOrSelf(cstB.getType());
      if (ta == tb) {
        return formatConstantAttr(cstA.getValue(), cstA.getType(), 1) ==
               formatConstantAttr(cstB.getValue(), cstB.getType(), 1);
      }
    }
    return false;
  }

  static bool referencesIdentifier(const std::string &expr,
                                   const std::string &ident) {
    if (ident.empty())
      return false;
    auto isIdChar = [](char c) {
      return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
             (c >= '0' && c <= '9') || c == '_';
    };
    size_t pos = 0;
    while ((pos = expr.find(ident, pos)) != std::string::npos) {
      bool leftOk = (pos == 0) || !isIdChar(expr[pos - 1]);
      size_t endPos = pos + ident.size();
      bool rightOk = (endPos >= expr.size()) || !isIdChar(expr[endPos]);
      if (leftOk && rightOk)
        return true;
      pos += 1;
    }
    return false;
  }

  Value findUniformGuardMask() {
    if (!plan_.hasAnyTensor || plan_.hasMultiD || !plan_.uniform1D ||
        plan_.hasReduce || plan_.hasAtomic || plan_.hasDot)
      return Value();

    Value commonMask;
    bool sawStore = false;
    bool ok = true;
    funcOp_.walk([&](Operation *op) {
      if (!ok || op == funcOp_.getOperation())
        return;
      if (mlir::isa<ReduceOp, AtomicAddOp, DotOp, memref::StoreOp>(op)) {
        ok = false;
        return;
      }
      if (auto loadOp = mlir::dyn_cast<LoadOp>(op)) {
        Value m = loadOp.getMask();
        if (!m || (commonMask && commonMask != m))
          ok = false;
        else
          commonMask = m;
        return;
      }
      if (auto storeOp = mlir::dyn_cast<StoreOp>(op)) {
        Value m = storeOp.getMask();
        if (!m || (commonMask && commonMask != m))
          ok = false;
        else {
          commonMask = m;
          sawStore = true;
        }
        return;
      }
      if (mlir::isa<func::ReturnOp, scf::ForOp, scf::IfOp, scf::WhileOp,
                    scf::ConditionOp, scf::YieldOp, ProgramIdOp, NumProgramsOp,
                    ArangeOp, SplatOp, ExpandDimsOp, BroadcastOp,
                    memref::CastOp>(op))
        return;
      if (!mlir::isMemoryEffectFree(op))
        ok = false;
    });

    if (!ok || !sawStore || !commonMask)
      return Value();
    Block &entry = funcOp_.front();
    if (auto arg = mlir::dyn_cast<BlockArgument>(commonMask))
      return (arg.getOwner() == &entry) ? commonMask : Value();
    if (Operation *def = commonMask.getDefiningOp())
      return (def->getBlock() == &entry) ? commonMask : Value();
    return Value();
  }

  bool hoistTopLevelScalars(Block &entry, DenseMap<Value, std::string> &env,
                            DenseSet<Operation *> &hoistedOps) {
    DenseSet<Value> hoistedVals;
    auto getScalar = [&](Value v) -> std::string {
      auto it = env.find(v);
      return (it != env.end()) ? it->second : "0";
    };
    for (Operation &op : entry) {
      if (auto cst = mlir::dyn_cast<arith::ConstantOp>(&op);
          cst && !isTensorValue(cst.getResult())) {
        env[cst.getResult()] = inlineConstantLiteral(cst);
        hoistedVals.insert(cst.getResult());
        hoistedOps.insert(&op);
      } else if (auto pid = mlir::dyn_cast<ProgramIdOp>(&op)) {
        if (pid.getResult().use_empty()) {
          hoistedOps.insert(&op);
          continue;
        }
        std::string v = freshVar();
        b_.line("int " + v + " = int(tenon_gid." + axisMember(pid.getAxis()) +
                ");");
        env[pid.getResult()] = v;
        hoistedVals.insert(pid.getResult());
        hoistedOps.insert(&op);
      } else if (auto np = mlir::dyn_cast<NumProgramsOp>(&op)) {
        if (np.getResult().use_empty()) {
          hoistedOps.insert(&op);
          continue;
        }
        std::string v = freshVar();
        b_.line("int " + v + " = int(tenon_npg." + axisMember(np.getAxis()) +
                ");");
        env[np.getResult()] = v;
        hoistedVals.insert(np.getResult());
        hoistedOps.insert(&op);
      } else if (auto castOp = mlir::dyn_cast<memref::CastOp>(&op)) {
        env[castOp.getResult()] = getScalar(castOp.getSource());
        hoistedVals.insert(castOp.getResult());
        hoistedOps.insert(&op);
      } else if (auto ld = mlir::dyn_cast<LoadOp>(&op);
                 ld && !isTensorValue(ld.getOffset()) &&
                 !isTensorValue(ld.getResult())) {
        auto pArg = resolvePtrArg(ld.getBase());
        bool readOnly =
            pArg && !isMemRefArgWritable(funcOp_.getArgument(*pArg));
        auto isHoisted = [&](Value v) {
          return !v || mlir::isa<BlockArgument>(v) || hoistedVals.contains(v);
        };
        if (readOnly && isHoisted(ld.getBase()) && isHoisted(ld.getOffset()) &&
            isHoisted(ld.getMask()) && isHoisted(ld.getOther())) {
          std::string tyStr = mlirElemTypeToMsl(ld.getType());
          std::string v = freshVar();
          std::string base = getScalar(ld.getBase());
          std::string off = getScalar(ld.getOffset());
          if (ld.getMask()) {
            std::string other =
                ld.getOther() ? getScalar(ld.getOther()) : (tyStr + "(0)");
            b_.line(tyStr + " " + v + " = " + getScalar(ld.getMask()) + " ? " +
                    base + "[" + off + "] : " + other + ";");
          } else {
            b_.line(tyStr + " " + v + " = " + base + "[" + off + "];");
          }
          env[ld.getResult()] = v;
          hoistedVals.insert(ld.getResult());
          hoistedOps.insert(&op);
        }
      } else if (isHoistableTopLevelScalar(&op, hoistedVals)) {
        if (op.getNumResults() == 1 && op.getResult(0).use_empty()) {
          hoistedOps.insert(&op);
          continue;
        }
        auto exprOpt =
            emitArithOrMathExpr(&op, getScalar, 1, b_, error_, fastMath_);
        if (!exprOpt)
          return false;
        if (op.getNumResults() == 1) {
          std::string tyStr = mlirElemTypeToMsl(op.getResult(0).getType());
          std::string v = freshVar();
          b_.line(tyStr + " " + v + " = " + *exprOpt + ";");
          env[op.getResult(0)] = v;
          hoistedVals.insert(op.getResult(0));
          hoistedOps.insert(&op);
        }
      }
    }
    return true;
  }

  void findCoalescedMem4(Block &block, const DenseSet<Operation *> *skipOps,
                         DenseMap<Operation *, CoalescedLoad4> &load4At,
                         DenseSet<Operation *> &load4Skip,
                         DenseMap<Operation *, CoalescedStore4> &store4At,
                         DenseSet<Operation *> &store4Skip) const {
    for (auto it = block.begin(), end = block.end(); it != end; ++it) {
      if (skipOps && skipOps->contains(&*it))
        continue;
      if (auto l0 = mlir::dyn_cast<LoadOp>(&*it);
          l0 && !load4Skip.contains(&*it)) {
        Type et = getElementTypeOrSelf(l0.getType());
        if (!et.isF32() && !et.isF16())
          continue;
        auto [root, c0] = decomposeConstAddOffset(l0.getOffset());
        int64_t dim0 = getRank1Dim(l0.getOffset().getType());
        CoalescedLoad4 grp;
        grp.ops[0] = l0;
        grp.root = root;
        grp.c0 = c0;
        int found = 1;
        for (auto jt = std::next(it); jt != end && found < 4; ++jt) {
          if (skipOps && skipOps->contains(&*jt))
            continue;
          if (mlir::isa<StoreOp, AtomicAddOp, scf::ForOp, scf::IfOp,
                        scf::WhileOp>(&*jt) ||
              (!mlir::isa<LoadOp>(&*jt) && !mlir::isMemoryEffectFree(&*jt)))
            break;
          auto lj = mlir::dyn_cast<LoadOp>(&*jt);
          if (!lj || load4Skip.contains(&*jt) || load4At.contains(&*jt))
            continue;
          if (lj.getBase() != l0.getBase() || lj.getMask() != l0.getMask() ||
              lj.getOther() != l0.getOther() || lj.getType() != l0.getType() ||
              getRank1Dim(lj.getOffset().getType()) != dim0)
            continue;
          if (auto delta = matchConstOffsetDelta(l0.getOffset(), lj.getOffset());
              delta && *delta == found)
            grp.ops[found++] = lj;
        }
        int w = (found == 4) ? 4 : ((found >= 2) ? 2 : 0);
        if (w > 0) {
          grp.width = w;
          if (auto pArg = resolvePtrArg(l0.getBase())) {
            int64_t reqAlign =
                (w == 4) ? (et.isF32() ? 16 : 8) : (et.isF32() ? 8 : 4);
            grp.aligned = (getArgAlignment(funcOp_, *pArg) >= reqAlign) &&
                          mlir::tenon::knownDivisibleBy(root, w) &&
                          ((c0 & (w - 1)) == 0);
          }
          load4At[l0.getOperation()] = grp;
          for (int k = 1; k < w; ++k)
            load4Skip.insert(grp.ops[k].getOperation());
        }
      } else if (auto s0 = mlir::dyn_cast<StoreOp>(&*it);
                 s0 && !store4Skip.contains(&*it) &&
                 !store4At.contains(&*it)) {
        Type et = getElementTypeOrSelf(s0.getValue().getType());
        if ((!et.isF32() && !et.isF16()) ||
            (!isTensorValue(s0.getOffset()) && plan_.hasAnyTensor))
          continue;
        auto [root, c0] = decomposeConstAddOffset(s0.getOffset());
        int64_t dim0 = getRank1Dim(s0.getOffset().getType());
        CoalescedStore4 grp;
        grp.ops[0] = s0;
        grp.root = root;
        grp.c0 = c0;
        int found = 1;
        for (auto jt = std::next(it); jt != end && found < 4; ++jt) {
          if (skipOps && skipOps->contains(&*jt))
            continue;
          if (mlir::isa<LoadOp, AtomicAddOp, scf::ForOp, scf::IfOp,
                        scf::WhileOp>(&*jt) ||
              (!mlir::isa<StoreOp>(&*jt) && !mlir::isMemoryEffectFree(&*jt)))
            break;
          if (auto sj = mlir::dyn_cast<StoreOp>(&*jt)) {
            if (store4Skip.contains(&*jt) || store4At.contains(&*jt) ||
                sj.getBase() != s0.getBase() || sj.getMask() != s0.getMask() ||
                sj.getValue().getType() != s0.getValue().getType() ||
                getRank1Dim(sj.getOffset().getType()) != dim0 ||
                (!isTensorValue(sj.getOffset()) && plan_.hasAnyTensor))
              break;
            if (auto delta =
                    matchConstOffsetDelta(s0.getOffset(), sj.getOffset());
                delta && *delta == found)
              grp.ops[found++] = sj;
            else
              break;
          }
        }
        int w = (found == 4) ? 4 : ((found >= 2) ? 2 : 0);
        if (w > 0) {
          grp.width = w;
          if (auto pArg = resolvePtrArg(s0.getBase())) {
            int64_t reqAlign =
                (w == 4) ? (et.isF32() ? 16 : 8) : (et.isF32() ? 8 : 4);
            grp.aligned = (getArgAlignment(funcOp_, *pArg) >= reqAlign) &&
                          mlir::tenon::knownDivisibleBy(root, w) &&
                          ((c0 & (w - 1)) == 0);
          }
          for (int k = 0; k < w - 1; ++k)
            store4Skip.insert(grp.ops[k].getOperation());
          store4At[grp.ops[w - 1].getOperation()] = grp;
        }
      }
    }
  }

  static DenseSet<Operation *>
  computeLiveOps(Block &block, const DenseSet<Operation *> *skipOps,
                 const DenseMap<Operation *, CoalescedLoad4> &load4At,
                 const DenseSet<Operation *> &load4Skip,
                 const DenseMap<Operation *, CoalescedStore4> &store4At,
                 const DenseSet<Operation *> &store4Skip,
                 Value earlyReturnMask, Value strippedGuardMask) {
    DenseSet<Operation *> liveOps;
    SmallVector<Value, 32> worklist;
    auto markValLive = [&](Value v) {
      if (!v)
        return;
      if (Operation *def = v.getDefiningOp()) {
        if (def->getBlock() == &block && !(skipOps && skipOps->contains(def)) &&
            !load4Skip.contains(def)) {
          if (liveOps.insert(def).second)
            worklist.push_back(v);
        }
      }
    };

    if (earlyReturnMask)
      markValLive(earlyReturnMask);

    for (Operation &op : block) {
      if ((skipOps && skipOps->contains(&op)) || load4Skip.contains(&op) ||
          store4Skip.contains(&op))
        continue;
      if (auto st = mlir::dyn_cast<StoreOp>(&op)) {
        liveOps.insert(&op);
        if (auto sit = store4At.find(&op); sit != store4At.end()) {
          CoalescedStore4 grp = sit->second;
          markValLive(st.getBase());
          markValLive(grp.root);
          for (int k = 0; k < grp.width; ++k)
            markValLive(grp.ops[k].getValue());
        } else {
          markValLive(st.getBase());
          markValLive(st.getOffset());
          markValLive(st.getValue());
        }
        if (st.getMask() && st.getMask() != strippedGuardMask)
          markValLive(st.getMask());
      } else if (auto ld = mlir::dyn_cast<LoadOp>(&op)) {
        liveOps.insert(&op);
        markValLive(ld.getBase());
        if (auto lit = load4At.find(&op); lit != load4At.end())
          markValLive(lit->second.root);
        else
          markValLive(ld.getOffset());
        if (ld.getMask() && ld.getMask() != strippedGuardMask) {
          markValLive(ld.getMask());
          if (ld.getOther())
            markValLive(ld.getOther());
        }
      } else if (mlir::isa<AtomicAddOp, scf::YieldOp, scf::ConditionOp>(&op)) {
        liveOps.insert(&op);
        for (Value opnd : op.getOperands())
          markValLive(opnd);
      } else if (mlir::isa<scf::ForOp, scf::IfOp, scf::WhileOp>(&op)) {
        liveOps.insert(&op);
        for (Value opnd : op.getOperands())
          markValLive(opnd);
        op.walk([&](Operation *nested) {
          if (nested == &op)
            return;
          for (Value opnd : nested->getOperands())
            markValLive(opnd);
        });
      } else if (mlir::isa<func::ReturnOp>(&op)) {
        liveOps.insert(&op);
      }
    }

    while (!worklist.empty()) {
      Value cur = worklist.pop_back_val();
      Operation *def = cur.getDefiningOp();
      if (!def || mlir::isa<LoadOp, StoreOp, AtomicAddOp, scf::ForOp, scf::IfOp,
                            scf::WhileOp>(def))
        continue;
      for (Value opnd : def->getOperands())
        markValLive(opnd);
    }
    return liveOps;
  }

  static bool isProvablyNonNegI32(Value v, int depth = 0) {
    if (!v || depth > 8)
      return false;
    Type et = getElementTypeOrSelf(v.getType());
    if (et.isUnsignedInteger(32))
      return true;
    if (!et.isInteger(32))
      return false;
    if (auto c = matchConstInt(v))
      return *c >= 0 && *c <= 0x7FFFFFFFLL;
    if (v.getDefiningOp<ProgramIdOp>() || v.getDefiningOp<NumProgramsOp>())
      return true;
    if (auto ar = v.getDefiningOp<ArangeOp>())
      return ar.getStart() >= 0 && ar.getEnd() <= 0x7FFFFFFFLL;
    if (auto sp = v.getDefiningOp<SplatOp>())
      return isProvablyNonNegI32(sp.getInput(), depth + 1);
    if (auto bc = v.getDefiningOp<BroadcastOp>())
      return isProvablyNonNegI32(bc.getInput(), depth + 1);
    if (auto ed = v.getDefiningOp<ExpandDimsOp>())
      return isProvablyNonNegI32(ed.getInput(), depth + 1);
    if (auto add = v.getDefiningOp<arith::AddIOp>())
      return isProvablyNonNegI32(add.getLhs(), depth + 1) &&
             isProvablyNonNegI32(add.getRhs(), depth + 1);
    if (auto mul = v.getDefiningOp<arith::MulIOp>()) {
      if (auto c = matchConstInt(mul.getRhs()); c && *c >= 1 && *c <= 0x7FFFFFFFLL)
        return isProvablyNonNegI32(mul.getLhs(), depth + 1);
      if (auto c = matchConstInt(mul.getLhs()); c && *c >= 1 && *c <= 0x7FFFFFFFLL)
        return isProvablyNonNegI32(mul.getRhs(), depth + 1);
    }
    if (auto shl = v.getDefiningOp<arith::ShLIOp>()) {
      if (auto c = matchConstInt(shl.getRhs()); c && *c >= 0 && *c < 31)
        return isProvablyNonNegI32(shl.getLhs(), depth + 1);
    }
    return false;
  }

  static bool isNarrowableU32Def(Operation *def,
                                 const DenseSet<Value> &narrowed) {
    if (!def)
      return false;
    if (auto ext = mlir::dyn_cast<arith::ExtSIOp>(def))
      return isProvablyNonNegI32(ext.getIn());
    if (auto extu = mlir::dyn_cast<arith::ExtUIOp>(def))
      return isProvablyNonNegI32(extu.getIn());
    if (auto add = mlir::dyn_cast<arith::AddIOp>(def)) {
      auto cL = matchConstInt(add.getLhs()), cR = matchConstInt(add.getRhs());
      bool lOk = narrowed.contains(add.getLhs()) ||
                 (cL && *cL >= 0 && *cL <= 0x7FFFFFFFLL);
      bool rOk = narrowed.contains(add.getRhs()) ||
                 (cR && *cR >= 0 && *cR <= 0x7FFFFFFFLL);
      return lOk && rOk &&
             (narrowed.contains(add.getLhs()) ||
              narrowed.contains(add.getRhs()));
    }
    if (auto mul = mlir::dyn_cast<arith::MulIOp>(def)) {
      auto cL = matchConstInt(mul.getLhs()), cR = matchConstInt(mul.getRhs());
      return (narrowed.contains(mul.getLhs()) && cR && *cR >= 1 &&
              *cR <= 0x7FFFFFFFLL) ||
             (narrowed.contains(mul.getRhs()) && cL && *cL >= 1 &&
              *cL <= 0x7FFFFFFFLL);
    }
    if (auto shl = mlir::dyn_cast<arith::ShLIOp>(def)) {
      auto cR = matchConstInt(shl.getRhs());
      return narrowed.contains(shl.getLhs()) && cR && *cR >= 0 && *cR < 31;
    }
    if (mlir::isa<SplatOp, BroadcastOp, ExpandDimsOp>(def))
      return narrowed.contains(def->getOperand(0));
    return false;
  }

  DenseSet<Value>
  computeNarrowedToU32(Block &block, const DenseSet<Operation *> *skipOps,
                       const DenseSet<Operation *> &liveOps,
                       const DenseMap<Operation *, CoalescedLoad4> &load4At,
                       const DenseSet<Operation *> &load4Skip,
                       const DenseMap<Operation *, CoalescedStore4> &store4At,
                       const DenseSet<Operation *> &store4Skip) const {
    DenseSet<Value> narrowed;
    for (Operation &op : block) {
      if ((skipOps && skipOps->contains(&op)) || !liveOps.contains(&op) ||
          op.getNumResults() != 1)
        continue;
      Value res = op.getResult(0);
      if (getElementTypeOrSelf(res.getType()).isInteger(64) &&
          isNarrowableU32Def(&op, narrowed))
        narrowed.insert(res);
    }

    auto isBaseIdx32 = [&](Value base) -> bool {
      if (auto pArg = resolvePtrArg(base))
        return isArgIdx32Safe(funcOp_, *pArg);
      return false;
    };

    for (const auto &kv : load4At) {
      CoalescedLoad4 grp = kv.second;
      if (narrowed.contains(grp.root) &&
          (!isBaseIdx32(grp.ops[0].getBase()) || grp.c0 < 0))
        narrowed.erase(grp.root);
    }
    for (const auto &kv : store4At) {
      CoalescedStore4 grp = kv.second;
      if (narrowed.contains(grp.root) &&
          (!isBaseIdx32(grp.ops[0].getBase()) || grp.c0 < 0))
        narrowed.erase(grp.root);
    }

    bool changed = true;
    while (changed && !narrowed.empty()) {
      changed = false;
      SmallVector<Value, 16> toErase;
      for (Value v : narrowed) {
        if (!isNarrowableU32Def(v.getDefiningOp(), narrowed)) {
          toErase.push_back(v);
          continue;
        }
        bool usersOk = true;
        for (OpOperand &use : v.getUses()) {
          Operation *user = use.getOwner();
          if (user->getBlock() != &block) {
            usersOk = false;
            break;
          }
          if (load4Skip.contains(user) || store4Skip.contains(user) ||
              !liveOps.contains(user))
            continue;
          if (auto ld = mlir::dyn_cast<LoadOp>(user)) {
            if (ld.getOffset() != v || !isBaseIdx32(ld.getBase())) {
              usersOk = false;
              break;
            }
          } else if (auto st = mlir::dyn_cast<StoreOp>(user)) {
            if (st.getOffset() != v || !isBaseIdx32(st.getBase())) {
              usersOk = false;
              break;
            }
          } else if (!(user->getNumResults() == 1 &&
                       narrowed.contains(user->getResult(0)))) {
            usersOk = false;
            break;
          }
        }
        if (!usersOk)
          toErase.push_back(v);
      }
      for (Value v : toErase) {
        narrowed.erase(v);
        changed = true;
      }
    }
    return narrowed;
  }

  void emitScalarYield(scf::YieldOp yieldOp, const ScalarYieldPlan &plan,
                       const DenseMap<Value, std::string> &env,
                       const DenseMap<Value, VecLane> &vecLane) {
    auto getVal = [&](Value v) -> std::string {
      auto it = env.find(v);
      return (it != env.end()) ? it->second : "0";
    };
    std::vector<std::pair<std::string, std::string>> writes;
    std::vector<std::string> writeTypes;
    for (const Vec4YieldGroup &g : plan.vec4Groups) {
      Value ys[4];
      for (int k = 0; k < 4; ++k)
        ys[k] = yieldOp.getOperand(g.indices[k]);
      std::string sameVec;
      bool allFromOneVec = true;
      for (int k = 0; k < 4; ++k) {
        auto vit = vecLane.find(ys[k]);
        if (vit == vecLane.end() || vit->second.lane != k ||
            (k > 0 && vit->second.vecVar != sameVec)) {
          allFromOneVec = false;
          break;
        }
        if (k == 0)
          sameVec = vit->second.vecVar;
      }
      std::string rhs = allFromOneVec
                            ? sameVec
                            : (g.vty + "(" + getVal(ys[0]) + ", " +
                               getVal(ys[1]) + ", " + getVal(ys[2]) + ", " +
                               getVal(ys[3]) + ")");
      writes.emplace_back(g.varName, rhs);
      writeTypes.push_back(g.vty);
    }
    for (size_t i = 0; i < yieldOp.getNumOperands(); ++i) {
      if (i < plan.scalarTargets.size() && !plan.scalarTargets[i].empty()) {
        writes.emplace_back(plan.scalarTargets[i],
                            getVal(yieldOp.getOperand(i)));
        writeTypes.push_back(mlirElemTypeToMsl(yieldOp.getOperand(i).getType()));
      }
    }
    bool hasAlias = false;
    for (size_t j = 1; j < writes.size() && !hasAlias; ++j)
      for (size_t i = 0; i < j; ++i)
        if (referencesIdentifier(writes[j].second, writes[i].first))
          hasAlias = true;

    if (!hasAlias) {
      for (const auto &w : writes)
        b_.line(w.first + " = " + w.second + ";");
    } else {
      std::vector<std::string> tmps;
      tmps.reserve(writes.size());
      for (size_t i = 0; i < writes.size(); ++i) {
        std::string tv = freshVar("ytmp");
        b_.line(writeTypes[i] + " " + tv + " = " + writes[i].second + ";");
        tmps.push_back(tv);
      }
      for (size_t i = 0; i < writes.size(); ++i)
        b_.line(writes[i].first + " = " + tmps[i] + ";");
    }
  }

  bool tryEmitSlpVec4(Block::iterator opIt, Block::iterator opEnd,
                      const DenseSet<Operation *> *skipOps,
                      const DenseSet<Operation *> &liveOps,
                      DenseSet<Operation *> &slpSkip,
                      DenseMap<Value, std::string> &env,
                      DenseMap<Value, VecLane> &vecLane) {
    Operation &op = *opIt;
    unsigned nOpnds = op.getNumOperands();
    SmallVector<bool, 3> isVec(nOpnds, false);
    SmallVector<std::string, 3> vecNames(nOpnds);
    SmallVector<std::string, 3> argExprs(nOpnds);
    int anchorLane = -1;

    for (unsigned k = 0; k < nOpnds; ++k) {
      Value opnd = op.getOperand(k);
      if (auto vit = vecLane.find(opnd); vit != vecLane.end()) {
        isVec[k] = true;
        vecNames[k] = vit->second.vecVar;
        argExprs[k] = vit->second.vecVar;
        if (anchorLane == -1)
          anchorLane = vit->second.lane;
        else if (vit->second.lane != anchorLane)
          return false;
      } else if (auto eit = env.find(opnd); eit != env.end()) {
        argExprs[k] = eit->second;
      } else {
        Value canon = canonicalizeScalarVal(opnd);
        if (auto cit = env.find(canon); cit != env.end())
          argExprs[k] = cit->second;
        else if (auto cst = canon.getDefiningOp<arith::ConstantOp>())
          argExprs[k] = inlineConstantLiteral(cst);
        else
          return false;
      }
    }
    if (anchorLane < 0)
      return false;

    Operation *grpOps[4] = {nullptr, nullptr, nullptr, nullptr};
    grpOps[anchorLane] = &op;
    unsigned foundMask = 1u << static_cast<unsigned>(anchorLane);
    int foundCount = 1;
    bool comm = (nOpnds == 2 && isCommutativeSlpOp(&op));

    auto tryMatchCand = [&](Operation *cand, bool swap01,
                            int &outLane) -> bool {
      outLane = -1;
      for (unsigned k = 0; k < nOpnds; ++k) {
        unsigned ck = (swap01 && k < 2) ? (1u - k) : k;
        Value cv = cand->getOperand(ck);
        if (isVec[k]) {
          auto vit = vecLane.find(cv);
          if (vit == vecLane.end() || vit->second.vecVar != vecNames[k])
            return false;
          if (outLane == -1)
            outLane = vit->second.lane;
          else if (vit->second.lane != outLane)
            return false;
        } else if (!sameBroadcastScalar(cv, op.getOperand(k))) {
          return false;
        }
      }
      return outLane >= 0 &&
             ((foundMask & (1u << static_cast<unsigned>(outLane))) == 0u);
    };

    int scanSteps = 0;
    for (auto jt = std::next(opIt);
         jt != opEnd && foundCount < 4 && scanSteps < 512; ++jt, ++scanSteps) {
      Operation *cand = &*jt;
      if ((skipOps && skipOps->contains(cand)) || slpSkip.contains(cand) ||
          !liveOps.contains(cand))
        continue;
      if (cand->getName() != op.getName() || cand->getNumResults() != 1 ||
          cand->getNumOperands() != nOpnds ||
          cand->getResult(0).getType() != op.getResult(0).getType())
        continue;
      int candLane = -1;
      if (tryMatchCand(cand, false, candLane) ||
          (comm && tryMatchCand(cand, true, candLane))) {
        grpOps[candLane] = cand;
        foundMask |= (1u << static_cast<unsigned>(candLane));
        ++foundCount;
      }
    }
    if (foundCount != 4)
      return false;

    Type elemTy = getElementTypeOrSelf(op.getResult(0).getType());
    std::string vty = mlirElemTypeToMsl(elemTy) + "4";
    SmallVector<std::string, 3> vecArgs(nOpnds);
    for (unsigned k = 0; k < nOpnds; ++k)
      vecArgs[k] = isVec[k] ? argExprs[k] : (vty + "(" + argExprs[k] + ")");
    std::string slpErr;
    auto vecExpr =
        emitArithOrMathExprFromStrings(&op, vecArgs, 4, b_, slpErr, fastMath_);
    if (!vecExpr)
      return false;

    std::string slpVar = freshVar("slp");
    b_.line(vty + " " + slpVar + " = " + *vecExpr + ";");
    for (int l = 0; l < 4; ++l) {
      Value resVal = grpOps[l]->getResult(0);
      env[resVal] = slpVar + kComp[l];
      vecLane[resVal] = VecLane{slpVar, l, elemTy};
      if (grpOps[l] != &op)
        slpSkip.insert(grpOps[l]);
    }
    return true;
  }

  bool emitScalarBlock(Block &block, DenseMap<Value, std::string> &env,
                       const std::string &elemVar, bool multiD,
                       const DenseSet<Operation *> *skipOps = nullptr,
                       const ScalarYieldPlan *yieldPlan = nullptr,
                       DenseMap<Value, VecLane> *parentVecLane = nullptr,
                       Value earlyReturnMask = Value(),
                       bool earlyReturnUseContinue = false,
                       Value strippedGuardMask = Value()) {
    DenseMap<Value, VecLane> localVecLane;
    DenseMap<Value, VecLane> &vecLane =
        parentVecLane ? *parentVecLane : localVecLane;

    DenseMap<std::pair<Value, int>, std::string> coord1DCache;
    std::function<bool(Value, int, std::string &)> eval1DAtCoord =
        [&](Value v, int coordKind, std::string &outExpr) -> bool {
      if (!isTensorValue(v)) {
        auto it = env.find(v);
        if (it == env.end()) {
          error_ = "missing scalar value in 1D coordinate evaluation";
          return false;
        }
        outExpr = it->second;
        return true;
      }
      auto key = std::make_pair(v, coordKind);
      if (auto it = coord1DCache.find(key); it != coord1DCache.end()) {
        outExpr = it->second;
        return true;
      }
      Operation *def = v.getDefiningOp();
      if (!def) {
        error_ = "unexpected block argument tensor in 1D coordinate evaluation";
        return false;
      }
      std::string coordName = (coordKind == 0) ? "tenon_r" : "tenon_c";
      std::string var = freshVar("c");
      std::string tyStr = mlirElemTypeToMsl(v.getType());

      if (auto ar = mlir::dyn_cast<ArangeOp>(def)) {
        std::string expr = (ar.getEnd() - ar.getStart() == 1)
                               ? formatIntLiteral(ar.getStart(), v.getType())
                               : (tyStr + "(" + coordName + ")");
        if (ar.getEnd() - ar.getStart() > 1 && ar.getStart() != 0)
          expr = "(" + formatIntLiteral(ar.getStart(), v.getType()) + " + " +
                 expr + ")";
        b_.line(tyStr + " " + var + " = " + expr + ";");
      } else if (auto sp = mlir::dyn_cast<SplatOp>(def)) {
        std::string inExpr;
        if (!eval1DAtCoord(sp.getInput(), coordKind, inExpr))
          return false;
        b_.line(tyStr + " " + var + " = " + inExpr + ";");
      } else if (auto loadOp = mlir::dyn_cast<LoadOp>(def)) {
        std::string baseExpr = env[loadOp.getBase()];
        std::string offExpr;
        if (!eval1DAtCoord(loadOp.getOffset(), coordKind, offExpr))
          return false;
        if (loadOp.getMask()) {
          std::string maskExpr;
          if (!eval1DAtCoord(loadOp.getMask(), coordKind, maskExpr))
            return false;
          std::string otherExpr = tyStr + "(0)";
          if (loadOp.getOther() &&
              !eval1DAtCoord(loadOp.getOther(), coordKind, otherExpr))
            return false;
          b_.line(tyStr + " " + var + " = " + maskExpr + " ? " + baseExpr +
                  "[" + offExpr + "] : " + otherExpr + ";");
        } else {
          b_.line(tyStr + " " + var + " = " + baseExpr + "[" + offExpr + "];");
        }
      } else {
        DenseMap<Value, std::string> localOperands;
        for (Value opnd : def->getOperands()) {
          std::string oe;
          if (!eval1DAtCoord(opnd, coordKind, oe))
            return false;
          localOperands[opnd] = oe;
        }
        auto getter = [&](Value x) { return localOperands[x]; };
        auto exprOpt =
            emitArithOrMathExpr(def, getter, 1, b_, error_, fastMath_);
        if (!exprOpt)
          return false;
        b_.line(tyStr + " " + var + " = " + *exprOpt + ";");
      }
      coord1DCache[key] = var;
      outExpr = var;
      return true;
    };

    auto getVal = [&](Value v) -> std::string {
      auto it = env.find(v);
      return (it != env.end()) ? it->second : "0";
    };

    DenseMap<Operation *, CoalescedLoad4> load4At;
    DenseSet<Operation *> load4Skip;
    DenseMap<Operation *, CoalescedStore4> store4At;
    DenseSet<Operation *> store4Skip;
    DenseSet<Operation *> liveOps;
    DenseSet<Value> narrowedToU32;
    if (!multiD) {
      findCoalescedMem4(block, skipOps, load4At, load4Skip, store4At,
                        store4Skip);
      liveOps =
          computeLiveOps(block, skipOps, load4At, load4Skip, store4At,
                         store4Skip, earlyReturnMask, strippedGuardMask);
      narrowedToU32 =
          computeNarrowedToU32(block, skipOps, liveOps, load4At, load4Skip,
                               store4At, store4Skip);
    }

    auto maybeEmitEarlyReturn = [&](Operation *op) {
      if (earlyReturnMask && op->getNumResults() == 1 &&
          op->getResult(0) == earlyReturnMask) {
        b_.line("if (!(" + getVal(earlyReturnMask) + ")) " +
                (earlyReturnUseContinue ? "continue;" : "return;"));
      }
    };

    DenseSet<Operation *> slpSkip;
    for (auto opIt = block.begin(), opEnd = block.end(); opIt != opEnd; ++opIt) {
      Operation &op = *opIt;
      if ((skipOps && skipOps->contains(&op)) || load4Skip.contains(&op) ||
          store4Skip.contains(&op) || slpSkip.contains(&op))
        continue;
      if (!multiD && !liveOps.contains(&op))
        continue;
      if (mlir::isa<func::ReturnOp, scf::ConditionOp>(&op))
        continue;

      if (auto cst = mlir::dyn_cast<arith::ConstantOp>(&op)) {
        env[cst.getResult()] = inlineConstantLiteral(cst);
        maybeEmitEarlyReturn(&op);
        continue;
      }
      if (auto yieldOp = mlir::dyn_cast<scf::YieldOp>(&op)) {
        if (yieldPlan)
          emitScalarYield(yieldOp, *yieldPlan, env, vecLane);
        continue;
      }
      if (multiD && op.getNumResults() == 1 &&
          !mlir::isa<ExpandDimsOp, BroadcastOp, StoreOp, AtomicAddOp,
                     scf::ForOp, scf::IfOp, scf::WhileOp>(&op)) {
        if (auto rtt =
                mlir::dyn_cast<RankedTensorType>(op.getResult(0).getType());
            rtt && rtt.getRank() == 1 && onlyFeedsExpandDims(op.getResult(0)))
          continue;
      }

      if (auto pid = mlir::dyn_cast<ProgramIdOp>(&op)) {
        std::string v = freshVar();
        b_.line("int " + v + " = int(tenon_gid." + axisMember(pid.getAxis()) +
                ");");
        env[pid.getResult()] = v;
        continue;
      }
      if (auto np = mlir::dyn_cast<NumProgramsOp>(&op)) {
        std::string v = freshVar();
        b_.line("int " + v + " = int(tenon_npg." + axisMember(np.getAxis()) +
                ");");
        env[np.getResult()] = v;
        continue;
      }
      if (auto ar = mlir::dyn_cast<ArangeOp>(&op)) {
        std::string tyStr = mlirElemTypeToMsl(ar.getType());
        std::string v = freshVar();
        std::string expr = (ar.getEnd() - ar.getStart() == 1)
                               ? formatIntLiteral(ar.getStart(), ar.getType())
                               : (tyStr + "(" + elemVar + ")");
        if (ar.getEnd() - ar.getStart() > 1 && ar.getStart() != 0)
          expr = "(" + formatIntLiteral(ar.getStart(), ar.getType()) + " + " +
                 expr + ")";
        b_.line(tyStr + " " + v + " = " + expr + ";");
        env[ar.getResult()] = v;
        continue;
      }
      if (auto sp = mlir::dyn_cast<SplatOp>(&op)) {
        env[sp.getResult()] = getVal(sp.getInput());
        if (auto vit = vecLane.find(sp.getInput()); vit != vecLane.end())
          vecLane[sp.getResult()] = vit->second;
        maybeEmitEarlyReturn(&op);
        continue;
      }
      if (auto ed = mlir::dyn_cast<ExpandDimsOp>(&op)) {
        if (multiD) {
          std::string expr;
          if (!eval1DAtCoord(ed.getInput(), (ed.getAxis() == 1) ? 0 : 1, expr))
            return false;
          env[ed.getResult()] = expr;
        } else {
          env[ed.getResult()] = getVal(ed.getInput());
          if (auto vit = vecLane.find(ed.getInput()); vit != vecLane.end())
            vecLane[ed.getResult()] = vit->second;
        }
        maybeEmitEarlyReturn(&op);
        continue;
      }
      if (auto bc = mlir::dyn_cast<BroadcastOp>(&op)) {
        env[bc.getResult()] = getVal(bc.getInput());
        if (auto vit = vecLane.find(bc.getInput()); vit != vecLane.end())
          vecLane[bc.getResult()] = vit->second;
        maybeEmitEarlyReturn(&op);
        continue;
      }
      if (auto loadOp = mlir::dyn_cast<LoadOp>(&op)) {
        if (auto lit = load4At.find(&op); lit != load4At.end()) {
          CoalescedLoad4 &grp = lit->second;
          int w = grp.width;
          Type elemTy = getElementTypeOrSelf(loadOp.getType());
          std::string tyStr = mlirElemTypeToMsl(elemTy);
          std::string vty = tyStr + std::to_string(w);
          std::string base = getVal(loadOp.getBase());
          std::string offExpr = getVal(grp.root);
          if (grp.c0 != 0)
            offExpr = "(" + offExpr + " + " +
                      (narrowedToU32.contains(grp.root)
                           ? (std::to_string(static_cast<uint32_t>(grp.c0)) + "u")
                           : formatIntLiteral(grp.c0, grp.root.getType())) +
                      ")";
          int64_t opDim = getRank1Dim(loadOp.getOffset().getType());
          std::string cond;
          if (!multiD && !plan_.uniform1D && opDim > 1 && opDim < plan_.block1D)
            cond = "(" + elemVar + " < " + std::to_string(opDim) + ")";
          if (loadOp.getMask() && loadOp.getMask() != strippedGuardMask) {
            std::string m = getVal(loadOp.getMask());
            cond = cond.empty() ? m : ("(" + cond + " && (" + m + "))");
          }
          std::string ldExpr = deviceVec4LoadExpr(
              vty, "packed_" + vty, base + " + " + offExpr, grp.aligned, false);
          std::string vecV = freshVar(w == 4 ? "vec4_" : "vec2_");
          if (!cond.empty()) {
            std::string other =
                loadOp.getOther() ? getVal(loadOp.getOther()) : (tyStr + "(0)");
            b_.line(vty + " " + vecV + " = " + cond + " ? " + ldExpr + " : " +
                    vty + "(" + other + ");");
          } else {
            b_.line(vty + " " + vecV + " = " + ldExpr + ";");
          }
          for (int k = 0; k < w; ++k) {
            Value resVal = grp.ops[k].getResult();
            env[resVal] = vecV + kComp[k];
            if (w == 4)
              vecLane[resVal] = VecLane{vecV, k, elemTy};
          }
          continue;
        }
        std::string tyStr = mlirElemTypeToMsl(loadOp.getType());
        std::string v = freshVar();
        std::string base = getVal(loadOp.getBase());
        std::string off = getVal(loadOp.getOffset());
        int64_t opDim = getRank1Dim(loadOp.getOffset().getType());
        std::string cond;
        if (!multiD && !plan_.uniform1D && opDim > 1 && opDim < plan_.block1D)
          cond = "(" + elemVar + " < " + std::to_string(opDim) + ")";
        if (loadOp.getMask() && loadOp.getMask() != strippedGuardMask) {
          std::string m = getVal(loadOp.getMask());
          cond = cond.empty() ? m : ("(" + cond + " && (" + m + "))");
        }
        if (!cond.empty()) {
          std::string other =
              loadOp.getOther() ? getVal(loadOp.getOther()) : (tyStr + "(0)");
          b_.line(tyStr + " " + v + " = " + cond + " ? " + base + "[" + off +
                  "] : " + other + ";");
        } else {
          b_.line(tyStr + " " + v + " = " + base + "[" + off + "];");
        }
        env[loadOp.getResult()] = v;
        continue;
      }
      if (auto storeOp = mlir::dyn_cast<StoreOp>(&op)) {
        if (auto sit = store4At.find(&op); sit != store4At.end()) {
          CoalescedStore4 &grp = sit->second;
          int w = grp.width;
          Type elemTy = getElementTypeOrSelf(storeOp.getValue().getType());
          std::string vty = mlirElemTypeToMsl(elemTy) + std::to_string(w);
          std::string base = getVal(storeOp.getBase());
          std::string offExpr = getVal(grp.root);
          if (grp.c0 != 0)
            offExpr = "(" + offExpr + " + " +
                      (narrowedToU32.contains(grp.root)
                           ? (std::to_string(static_cast<uint32_t>(grp.c0)) + "u")
                           : formatIntLiteral(grp.c0, grp.root.getType())) +
                      ")";
          int64_t opDim = getRank1Dim(storeOp.getOffset().getType());
          std::string guard;
          if (!multiD && !plan_.uniform1D && opDim > 0 && opDim < plan_.block1D)
            guard = "(" + elemVar + " < " + std::to_string(opDim) + ")";
          if (storeOp.getMask() && storeOp.getMask() != strippedGuardMask) {
            std::string m = getVal(storeOp.getMask());
            guard = guard.empty() ? m : ("(" + guard + " && (" + m + "))");
          }
          std::string sameVec;
          bool allFromOneVec = (w == 4);
          for (int k = 0; k < w && allFromOneVec; ++k) {
            auto vit = vecLane.find(grp.ops[k].getValue());
            if (vit == vecLane.end() || vit->second.lane != k ||
                (k > 0 && vit->second.vecVar != sameVec)) {
              allFromOneVec = false;
              break;
            }
            if (k == 0)
              sameVec = vit->second.vecVar;
          }
          std::string packExpr;
          if (allFromOneVec) {
            packExpr = sameVec;
          } else {
            packExpr = vty + "(";
            for (int k = 0; k < w; ++k) {
              if (k > 0)
                packExpr += ", ";
              packExpr += getVal(grp.ops[k].getValue());
            }
            packExpr += ")";
          }
          std::string addr = base + " + " + offExpr;
          std::string stStmt =
              grp.aligned
                  ? ("*(device " + vty + "*)(" + addr + ") = " + packExpr + ";")
                  : ("*(device packed_" + vty + "*)(" + addr + ") = packed_" +
                     vty + "(" + packExpr + ");");
          if (!guard.empty()) {
            b_.line("if (" + guard + ") {");
            b_.indent();
            b_.line(stStmt);
            b_.dedent();
            b_.line("}");
          } else {
            b_.line(stStmt);
          }
          continue;
        }
        std::string base = getVal(storeOp.getBase());
        std::string off = getVal(storeOp.getOffset());
        std::string val = getVal(storeOp.getValue());
        int64_t opDim = getRank1Dim(storeOp.getOffset().getType());
        std::string guard;
        if (!isTensorValue(storeOp.getOffset()) && plan_.hasAnyTensor)
          guard = "(" + elemVar + " == 0)";
        else if (!multiD && !plan_.uniform1D && opDim > 0 &&
                 opDim < plan_.block1D)
          guard = "(" + elemVar + " < " + std::to_string(opDim) + ")";
        if (storeOp.getMask() && storeOp.getMask() != strippedGuardMask) {
          std::string m = getVal(storeOp.getMask());
          guard = guard.empty() ? m : ("(" + guard + " && (" + m + "))");
        }
        if (!guard.empty()) {
          b_.line("if (" + guard + ") {");
          b_.indent();
          b_.line(base + "[" + off + "] = " + val + ";");
          b_.dedent();
          b_.line("}");
        } else {
          b_.line(base + "[" + off + "] = " + val + ";");
        }
        continue;
      }
      if (auto atomOp = mlir::dyn_cast<AtomicAddOp>(&op)) {
        std::string tyStr = mlirElemTypeToMsl(atomOp.getType());
        std::string v = freshVar();
        std::string call =
            emitAtomicAddCall(atomOp, b_, getVal(atomOp.getBase()),
                              getVal(atomOp.getOffset()),
                              getVal(atomOp.getValue()));
        int64_t opDim = getRank1Dim(atomOp.getOffset().getType());
        std::string cond;
        if (!isTensorValue(atomOp.getOffset()) && plan_.hasAnyTensor)
          cond = "(" + elemVar + " == 0)";
        else if (!multiD && !plan_.uniform1D && opDim > 0 &&
                 opDim < plan_.block1D)
          cond = "(" + elemVar + " < " + std::to_string(opDim) + ")";
        if (atomOp.getMask()) {
          std::string m = getVal(atomOp.getMask());
          cond = cond.empty() ? m : ("(" + cond + " && (" + m + "))");
        }
        if (!cond.empty()) {
          b_.line(tyStr + " " + v + " = " + tyStr + "(0);");
          b_.line("if (" + cond + ") {");
          b_.indent();
          b_.line(v + " = " + call + ";");
          b_.dedent();
          b_.line("}");
        } else {
          b_.line(tyStr + " " + v + " = " + call + ";");
        }
        env[atomOp.getResult()] = v;
        continue;
      }
      if (auto forOp = mlir::dyn_cast<scf::ForOp>(&op)) {
        size_t numRes = forOp.getNumResults();
        ScalarYieldPlan loopYield;
        loopYield.scalarTargets.resize(numRes);
        std::vector<bool> grouped(numRes, false);

        if (!multiD) {
          for (size_t i = 0; i < numRes; ++i) {
            if (grouped[i])
              continue;
            Value initI = forOp.getInitArgs()[i];
            auto vit = vecLane.find(initI);
            if (vit == vecLane.end() || vit->second.lane != 0)
              continue;
            Type elemTy = vit->second.elemTy;
            if ((!elemTy.isF32() && !elemTy.isF16()) ||
                forOp.getResult(i).getType() != initI.getType())
              continue;
            int idxs[4] = {static_cast<int>(i), -1, -1, -1};
            int found = 1;
            for (size_t j = 0; j < numRes && found < 4; ++j) {
              if (grouped[j] || j == i)
                continue;
              Value initJ = forOp.getInitArgs()[j];
              auto vjt = vecLane.find(initJ);
              if (vjt == vecLane.end() ||
                  vjt->second.vecVar != vit->second.vecVar)
                continue;
              int ln = vjt->second.lane;
              if (ln >= 1 && ln < 4 && idxs[ln] == -1 &&
                  forOp.getResult(j).getType() == initJ.getType()) {
                idxs[ln] = static_cast<int>(j);
                ++found;
              }
            }
            if (found == 4) {
              std::string vty = mlirElemTypeToMsl(elemTy) + "4";
              std::string ivar = freshVar("acc4_");
              b_.line(vty + " " + ivar + " = " + vit->second.vecVar + ";");
              Vec4YieldGroup g;
              for (int k = 0; k < 4; ++k) {
                g.indices[k] = idxs[k];
                grouped[idxs[k]] = true;
              }
              g.varName = ivar;
              g.vty = vty;
              g.elemTy = elemTy;
              loopYield.vec4Groups.push_back(std::move(g));
            }
          }
        }
        for (size_t i = 0; i < numRes; ++i) {
          if (grouped[i])
            continue;
          std::string ivar = freshVar("acc");
          std::string tyStr = mlirElemTypeToMsl(forOp.getResult(i).getType());
          b_.line(tyStr + " " + ivar + " = " +
                  getVal(forOp.getInitArgs()[i]) + ";");
          loopYield.scalarTargets[i] = ivar;
        }
        std::string ivName = freshVar("iv");
        std::string ivTy = mlirElemTypeToMsl(forOp.getInductionVar().getType());
        {
          auto lbC = matchConstInt(forOp.getLowerBound());
          auto ubC = matchConstInt(forOp.getUpperBound());
          auto stC = matchConstInt(forOp.getStep());
          if (lbC && ubC && stC && *stC > 0 && *ubC > *lbC) {
            int64_t trips = (*ubC - *lbC + *stC - 1) / *stC;
            bool pureRegBody = true;
            for (Operation &bop : *forOp.getBody()) {
              if (mlir::isa<LoadOp, StoreOp, AtomicAddOp, scf::ForOp,
                            scf::WhileOp, scf::IfOp>(&bop)) {
                pureRegBody = false;
                break;
              }
            }
            if (pureRegBody && trips > 1 && trips <= 8)
              b_.line("#pragma unroll");
            else if (pureRegBody && trips > 8 && trips <= 32)
              b_.line("#pragma unroll(4)");
          }
        }
        b_.line("for (" + ivTy + " " + ivName + " = " +
                getVal(forOp.getLowerBound()) + "; " + ivName + " < " +
                getVal(forOp.getUpperBound()) + "; " + ivName + " += " +
                getVal(forOp.getStep()) + ") {");
        b_.indent();
        DenseMap<Value, std::string> loopEnv = env;
        DenseMap<Value, VecLane> loopVecLane = vecLane;
        loopEnv[forOp.getInductionVar()] = ivName;
        for (const Vec4YieldGroup &g : loopYield.vec4Groups) {
          for (int k = 0; k < 4; ++k) {
            Value argV = forOp.getRegionIterArgs()[g.indices[k]];
            loopEnv[argV] = g.varName + kComp[k];
            loopVecLane[argV] = VecLane{g.varName, k, g.elemTy};
          }
        }
        for (size_t i = 0; i < numRes; ++i) {
          if (!loopYield.scalarTargets[i].empty())
            loopEnv[forOp.getRegionIterArgs()[i]] = loopYield.scalarTargets[i];
        }
        if (!emitScalarBlock(*forOp.getBody(), loopEnv, elemVar, multiD,
                             nullptr, &loopYield, &loopVecLane, Value(), false,
                             strippedGuardMask))
          return false;
        b_.dedent();
        b_.line("}");
        for (const Vec4YieldGroup &g : loopYield.vec4Groups) {
          for (int k = 0; k < 4; ++k) {
            Value resV = forOp.getResult(g.indices[k]);
            env[resV] = g.varName + kComp[k];
            vecLane[resV] = VecLane{g.varName, k, g.elemTy};
          }
        }
        for (size_t i = 0; i < numRes; ++i) {
          if (!loopYield.scalarTargets[i].empty())
            env[forOp.getResult(i)] = loopYield.scalarTargets[i];
        }
        continue;
      }
      if (auto whileOp = mlir::dyn_cast<scf::WhileOp>(&op)) {
        ScalarYieldPlan wYield;
        wYield.scalarTargets.reserve(whileOp.getNumResults());
        for (size_t i = 0; i < whileOp.getNumResults(); ++i) {
          std::string wvar = freshVar("wacc");
          std::string tyStr = mlirElemTypeToMsl(whileOp.getResult(i).getType());
          b_.line(tyStr + " " + wvar + " = " + getVal(whileOp.getInits()[i]) +
                  ";");
          wYield.scalarTargets.push_back(wvar);
        }
        b_.line("while (true) {");
        b_.indent();
        Block &beforeBlk = whileOp.getBefore().front();
        DenseMap<Value, std::string> befEnv = env;
        DenseMap<Value, VecLane> befVecLane = vecLane;
        for (size_t i = 0; i < beforeBlk.getNumArguments(); ++i)
          befEnv[beforeBlk.getArgument(i)] = wYield.scalarTargets[i];
        if (!emitScalarBlock(beforeBlk, befEnv, elemVar, multiD, nullptr,
                             nullptr, &befVecLane, Value(), false,
                             strippedGuardMask))
          return false;
        auto condOp = mlir::cast<scf::ConditionOp>(beforeBlk.getTerminator());
        b_.line("if (!(" + befEnv.lookup(condOp.getCondition()) + ")) break;");
        Block &afterBlk = whileOp.getAfter().front();
        DenseMap<Value, std::string> aftEnv = env;
        DenseMap<Value, VecLane> aftVecLane = vecLane;
        for (size_t i = 0; i < afterBlk.getNumArguments(); ++i)
          aftEnv[afterBlk.getArgument(i)] = befEnv.lookup(condOp.getArgs()[i]);
        if (!emitScalarBlock(afterBlk, aftEnv, elemVar, multiD, nullptr,
                             &wYield, &aftVecLane, Value(), false,
                             strippedGuardMask))
          return false;
        b_.dedent();
        b_.line("}");
        for (size_t i = 0; i < wYield.scalarTargets.size(); ++i)
          env[whileOp.getResult(i)] = wYield.scalarTargets[i];
        continue;
      }
      if (auto ifOp = mlir::dyn_cast<scf::IfOp>(&op)) {
        ScalarYieldPlan ifYield;
        ifYield.scalarTargets.reserve(ifOp.getNumResults());
        for (size_t i = 0; i < ifOp.getNumResults(); ++i) {
          std::string rvar = freshVar("ifr");
          std::string tyStr = mlirElemTypeToMsl(ifOp.getResult(i).getType());
          b_.line(tyStr + " " + rvar + " = " + tyStr + "(0);");
          ifYield.scalarTargets.push_back(rvar);
        }
        b_.line("if (" + getVal(ifOp.getCondition()) + ") {");
        b_.indent();
        DenseMap<Value, std::string> thenEnv = env;
        DenseMap<Value, VecLane> thenVecLane = vecLane;
        if (!emitScalarBlock(ifOp.getThenRegion().front(), thenEnv, elemVar,
                             multiD, nullptr, &ifYield, &thenVecLane, Value(),
                             false, strippedGuardMask))
          return false;
        b_.dedent();
        if (!ifOp.getElseRegion().empty()) {
          b_.line("} else {");
          b_.indent();
          DenseMap<Value, std::string> elseEnv = env;
          DenseMap<Value, VecLane> elseVecLane = vecLane;
          if (!emitScalarBlock(ifOp.getElseRegion().front(), elseEnv, elemVar,
                               multiD, nullptr, &ifYield, &elseVecLane, Value(),
                               false, strippedGuardMask))
            return false;
          b_.dedent();
        }
        b_.line("}");
        for (size_t i = 0; i < ifYield.scalarTargets.size(); ++i)
          env[ifOp.getResult(i)] = ifYield.scalarTargets[i];
        maybeEmitEarlyReturn(&op);
        continue;
      }
      if (auto castOp = mlir::dyn_cast<memref::CastOp>(&op)) {
        env[castOp.getResult()] = getVal(castOp.getSource());
        continue;
      }

      if (op.getNumResults() == 1 && narrowedToU32.contains(op.getResult(0))) {
        auto getU32 = [&](Value x) -> std::string {
          if (narrowedToU32.contains(x))
            return getVal(x);
          if (auto c = matchConstInt(x))
            return std::to_string(static_cast<uint32_t>(*c)) + "u";
          return "uint(" + getVal(x) + ")";
        };
        std::string v = freshVar("u");
        if (auto add = mlir::dyn_cast<arith::AddIOp>(&op))
          b_.line("uint " + v + " = (" + getU32(add.getLhs()) + " + " +
                  getU32(add.getRhs()) + ");");
        else if (auto mul = mlir::dyn_cast<arith::MulIOp>(&op))
          b_.line("uint " + v + " = (" + getU32(mul.getLhs()) + " * " +
                  getU32(mul.getRhs()) + ");");
        else if (auto shl = mlir::dyn_cast<arith::ShLIOp>(&op))
          b_.line("uint " + v + " = (" + getU32(shl.getLhs()) + " << " +
                  getU32(shl.getRhs()) + ");");
        else
          b_.line("uint " + v + " = uint(" + getVal(op.getOperand(0)) + ");");
        env[op.getResult(0)] = v;
        continue;
      }

      if (!multiD && isSlpCandidateOp(&op) &&
          tryEmitSlpVec4(opIt, opEnd, skipOps, liveOps, slpSkip, env, vecLane))
        continue;

      auto exprOpt = emitArithOrMathExpr(&op, getVal, 1, b_, error_, fastMath_);
      if (!exprOpt)
        return false;
      if (op.getNumResults() == 1) {
        std::string tyStr = mlirElemTypeToMsl(op.getResult(0).getType());
        std::string v = freshVar();
        b_.line(tyStr + " " + v + " = " + *exprOpt + ";");
        env[op.getResult(0)] = v;
        maybeEmitEarlyReturn(&op);
      }
    }
    return true;
  }

  bool emitVecFastPath(int64_t W, uint32_t tgX) {
    emitKernelSignature(b_, funcOp_.getName().str(), slots_, plan_.builtins,
                        tgX >= 32 ? tgX : 0);

    Block &entry = funcOp_.front();
    DenseMap<Value, std::string> scalarEnv = baseEnv_;
    DenseSet<Operation *> hoistedOps;
    if (!hoistTopLevelScalars(entry, scalarEnv, hoistedOps))
      return false;

    auto getScalar = [&](Value v) -> std::string {
      auto it = scalarEnv.find(v);
      return (it != scalarEnv.end()) ? it->second : "0";
    };

    DenseSet<Operation *> liveInFastPath;
    SmallVector<Operation *, 32> worklist;
    funcOp_.walk([&](Operation *op) {
      if (mlir::isa<StoreOp, scf::ForOp, scf::IfOp, scf::WhileOp,
                    scf::YieldOp, scf::ConditionOp>(op) &&
          liveInFastPath.insert(op).second)
        worklist.push_back(op);
    });
    while (!worklist.empty()) {
      Operation *cur = worklist.pop_back_val();
      auto markOperand = [&](Value v) {
        if (!v)
          return;
        if (Operation *def = v.getDefiningOp())
          if (!hoistedOps.contains(def) && liveInFastPath.insert(def).second)
            worklist.push_back(def);
      };
      if (auto loadOp = mlir::dyn_cast<LoadOp>(cur)) {
        markOperand(loadOp.getBase());
        if (!isTensorValue(loadOp.getOffset())) {
          markOperand(loadOp.getOffset());
          markOperand(loadOp.getMask());
          markOperand(loadOp.getOther());
        } else if (loadOp->getBlock() != &entry) {
          if (auto contig =
                  mlir::tenon::analyzeContiguous1DOffset(loadOp.getOffset())) {
            for (Value t : contig->addTerms)
              markOperand(t);
            for (Value t : contig->subTerms)
              markOperand(t);
          }
        }
      } else if (auto storeOp = mlir::dyn_cast<StoreOp>(cur)) {
        markOperand(storeOp.getValue());
        markOperand(storeOp.getBase());
        if (storeOp->getBlock() != &entry) {
          if (auto contig =
                  mlir::tenon::analyzeContiguous1DOffset(storeOp.getOffset())) {
            for (Value t : contig->addTerms)
              markOperand(t);
            for (Value t : contig->subTerms)
              markOperand(t);
          }
        }
      } else {
        for (Value opnd : cur->getOperands())
          markOperand(opnd);
      }
    }

    int64_t block = plan_.block1D;
    int64_t numVecs = block / W;
    int64_t loopIters = (numVecs + static_cast<int64_t>(tgX) - 1) /
                        static_cast<int64_t>(tgX);

    bool allOffsetsStaticAligned = true;
    bool allMasksHaveBlockGuard = true;
    std::vector<std::string> blockFastPreds;
    DenseSet<Value> seenBlockMasks;
    funcOp_.walk([&](Operation *op) {
      Value off, mask;
      if (auto loadOp = mlir::dyn_cast<LoadOp>(op)) {
        if (!isTensorValue(loadOp.getOffset()))
          return;
        off = loadOp.getOffset();
        mask = loadOp.getMask();
      } else if (auto storeOp = mlir::dyn_cast<StoreOp>(op)) {
        off = storeOp.getOffset();
        mask = storeOp.getMask();
      } else {
        return;
      }
      auto contig = mlir::tenon::analyzeContiguous1DOffset(off);
      if (!contig || !mlir::tenon::isContigStaticallyAligned(*contig, W))
        allOffsetsStaticAligned = false;
      if (mask && seenBlockMasks.insert(mask).second) {
        auto bcond = buildAllLanesTrueCond(mask, block, "0", getScalar);
        if (!bcond)
          allMasksHaveBlockGuard = false;
        else if (*bcond != "true")
          blockFastPreds.push_back(*bcond);
      }
    });

    auto emitPerVecBody = [&](bool emitGuard) -> bool {
      DenseMap<Value, std::string> lane0OffsetVars;
      std::vector<std::string> fastPreds;
      DenseSet<Value> seenMasks;
      auto ensureLane0Offset = [&](Value offVal) -> std::string {
        if (auto it = lane0OffsetVars.find(offVal); it != lane0OffsetVars.end())
          return it->second;
        auto contig = mlir::tenon::analyzeContiguous1DOffset(offVal);
        std::string expr = buildLane0OffsetExpr(*contig, offVal.getType(),
                                                "tenon_ebase", getScalar);
        std::string tyStr = mlirElemTypeToMsl(offVal.getType());
        std::string var = freshVar("off");
        b_.line(tyStr + " " + var + " = " + expr + ";");
        if (emitGuard && !mlir::tenon::isContigStaticallyAligned(*contig, W))
          fastPreds.push_back("((" + var + " & " + std::to_string(W - 1) +
                              ") == 0)");
        lane0OffsetVars[offVal] = var;
        return var;
      };
      funcOp_.walk([&](Operation *op) {
        if (auto loadOp = mlir::dyn_cast<LoadOp>(op)) {
          if (!isTensorValue(loadOp.getOffset()))
            return;
          if (op->getBlock() == &entry)
            ensureLane0Offset(loadOp.getOffset());
          if (emitGuard) {
            if (Value m = loadOp.getMask(); m && seenMasks.insert(m).second) {
              auto cond = buildAllLanesTrueCond(m, W, "tenon_ebase", getScalar,
                                                &lane0OffsetVars);
              if (cond && *cond != "true")
                fastPreds.push_back(*cond);
            }
          }
        } else if (auto storeOp = mlir::dyn_cast<StoreOp>(op)) {
          if (op->getBlock() == &entry)
            ensureLane0Offset(storeOp.getOffset());
          if (emitGuard) {
            if (Value m = storeOp.getMask(); m && seenMasks.insert(m).second) {
              auto cond = buildAllLanesTrueCond(m, W, "tenon_ebase", getScalar,
                                                &lane0OffsetVars);
              if (cond && *cond != "true")
                fastPreds.push_back(*cond);
            }
          }
        }
      });

      bool hasFastGuard = emitGuard && !fastPreds.empty();
      if (hasFastGuard) {
        std::string combined = fastPreds[0];
        for (size_t i = 1; i < fastPreds.size(); ++i)
          combined += " && " + fastPreds[i];
        b_.line("if (" + combined + ") {");
        b_.indent();
      }
      DenseMap<Value, std::string> vecEnv = scalarEnv;
      if (!emitVecBlock(entry, vecEnv, W, hoistedOps, liveInFastPath,
                        lane0OffsetVars, nullptr))
        return false;
      if (hasFastGuard) {
        b_.dedent();
        b_.line("} else {");
        b_.indent();
        b_.line("for (int tenon_lane = 0; tenon_lane < " + std::to_string(W) +
                "; ++tenon_lane) {");
        b_.indent();
        b_.line("int tenon_elem = tenon_ebase + tenon_lane;");
        DenseMap<Value, std::string> tailEnv = scalarEnv;
        if (!emitScalarBlock(entry, tailEnv, "tenon_elem", false, &hoistedOps))
          return false;
        b_.dedent();
        b_.line("}");
        b_.dedent();
        b_.line("}");
      }
      return true;
    };

    if (numVecs > static_cast<int64_t>(tgX) && allOffsetsStaticAligned &&
        allMasksHaveBlockGuard && !blockFastPreds.empty()) {
      std::string bGuard = blockFastPreds[0];
      for (size_t i = 1; i < blockFastPreds.size(); ++i)
        bGuard += " && " + blockFastPreds[i];
      b_.line("if (" + bGuard + ") {");
      b_.indent();
      if (loopIters <= 8)
        b_.line("#pragma unroll");
      b_.line("for (int tenon_ebase = int(tenon_tid) * " + std::to_string(W) +
              "; tenon_ebase < " + std::to_string(block) +
              "; tenon_ebase += " + std::to_string(tgX * W) + ") {");
      b_.indent();
      if (!emitPerVecBody(/*emitGuard=*/false))
        return false;
      b_.dedent();
      b_.line("}");
      b_.dedent();
      b_.line("} else {");
      b_.indent();
      b_.line("for (int tenon_ebase = int(tenon_tid) * " + std::to_string(W) +
              "; tenon_ebase < " + std::to_string(block) +
              "; tenon_ebase += " + std::to_string(tgX * W) + ") {");
      b_.indent();
      if (!emitPerVecBody(/*emitGuard=*/true))
        return false;
      b_.dedent();
      b_.line("}");
      b_.dedent();
      b_.line("}");
      b_.dedent();
      b_.line("}");
      return true;
    }

    bool openedScope = false;
    if (numVecs == static_cast<int64_t>(tgX)) {
      b_.line("int tenon_ebase = int(tenon_tid) * " + std::to_string(W) + ";");
    } else if (numVecs < static_cast<int64_t>(tgX)) {
      b_.line("if (int(tenon_tid) < " + std::to_string(numVecs) + ") {");
      b_.indent();
      b_.line("int tenon_ebase = int(tenon_tid) * " + std::to_string(W) + ";");
      openedScope = true;
    } else {
      if (loopIters <= 8 && blockFastPreds.empty() && allOffsetsStaticAligned)
        b_.line("#pragma unroll");
      b_.line("for (int tenon_ebase = int(tenon_tid) * " + std::to_string(W) +
              "; tenon_ebase < " + std::to_string(block) +
              "; tenon_ebase += " + std::to_string(tgX * W) + ") {");
      b_.indent();
      openedScope = true;
    }

    if (!emitPerVecBody(/*emitGuard=*/true))
      return false;

    if (openedScope) {
      b_.dedent();
      b_.line("}");
    }
    b_.dedent();
    b_.line("}");
    return true;
  }

  bool emitVecBlock(Block &block, DenseMap<Value, std::string> &env, int64_t W,
                    const DenseSet<Operation *> &hoistedOps,
                    const DenseSet<Operation *> &liveOps,
                    const DenseMap<Value, std::string> &lane0OffsetVars,
                    const std::vector<std::string> *yieldTargets) {
    auto getVal = [&](Value v) -> std::string {
      auto it = env.find(v);
      return (it != env.end()) ? it->second : "0";
    };

    for (Operation &op : block) {
      if (hoistedOps.contains(&op) || mlir::isa<func::ReturnOp>(&op))
        continue;
      if (auto yieldOp = mlir::dyn_cast<scf::YieldOp>(&op)) {
        if (yieldTargets) {
          for (size_t i = 0; i < yieldOp.getNumOperands(); ++i)
            b_.line((*yieldTargets)[i] + " = " + getVal(yieldOp.getOperand(i)) +
                    ";");
        }
        continue;
      }
      if (!liveOps.empty() && !liveOps.contains(&op))
        continue;

      if (auto ar = mlir::dyn_cast<ArangeOp>(&op)) {
        std::string elemTy = mlirElemTypeToMsl(ar.getType());
        std::string vecTy = mlirVecTypeToMsl(ar.getType(), W);
        std::string v = freshVar();
        std::string init = vecTy + "(";
        for (int64_t lane = 0; lane < W; ++lane) {
          if (lane > 0)
            init += ", ";
          init += elemTy + "(tenon_ebase + " +
                  std::to_string(ar.getStart() + lane) + ")";
        }
        init += ")";
        b_.line(vecTy + " " + v + " = " + init + ";");
        env[ar.getResult()] = v;
        continue;
      }
      if (auto sp = mlir::dyn_cast<SplatOp>(&op)) {
        std::string vecTy = mlirVecTypeToMsl(sp.getType(), W);
        std::string v = freshVar();
        b_.line(vecTy + " " + v + " = " + vecTy + "(" + getVal(sp.getInput()) +
                ");");
        env[sp.getResult()] = v;
        continue;
      }
      if (auto loadOp = mlir::dyn_cast<LoadOp>(&op)) {
        if (!isTensorValue(loadOp.getOffset())) {
          std::string tyStr = mlirElemTypeToMsl(loadOp.getType());
          std::string v = freshVar();
          std::string base = getVal(loadOp.getBase());
          std::string off = getVal(loadOp.getOffset());
          if (loadOp.getMask()) {
            std::string other = loadOp.getOther() ? getVal(loadOp.getOther())
                                                  : (tyStr + "(0)");
            b_.line(tyStr + " " + v + " = " + getVal(loadOp.getMask()) + " ? " +
                    base + "[" + off + "] : " + other + ";");
          } else {
            b_.line(tyStr + " " + v + " = " + base + "[" + off + "];");
          }
          env[loadOp.getResult()] = v;
          continue;
        }
        std::string vecTy = mlirVecTypeToMsl(loadOp.getType(), W);
        std::string v = freshVar();
        std::string base = getVal(loadOp.getBase());
        auto it = lane0OffsetVars.find(loadOp.getOffset());
        if (it != lane0OffsetVars.end()) {
          b_.line(vecTy + " " + v + " = *(reinterpret_cast<device const " +
                  vecTy + "*>(" + base + " + " + it->second + "));");
        } else {
          auto contig =
              mlir::tenon::analyzeContiguous1DOffset(loadOp.getOffset());
          std::string offExpr = buildLane0OffsetExpr(
              *contig, loadOp.getOffset().getType(), "tenon_ebase", getVal);
          bool aligned = mlir::tenon::isContigStaticallyAligned(*contig, W);
          std::string ldExpr = deviceVec4LoadExpr(
              vecTy, "packed_" + vecTy, base + " + " + offExpr, aligned, false);
          b_.line(vecTy + " " + v + " = " + ldExpr + ";");
        }
        env[loadOp.getResult()] = v;
        continue;
      }
      if (auto storeOp = mlir::dyn_cast<StoreOp>(&op)) {
        std::string vecTy = mlirVecTypeToMsl(storeOp.getValue().getType(), W);
        std::string base = getVal(storeOp.getBase());
        std::string valExpr = getVal(storeOp.getValue());
        auto it = lane0OffsetVars.find(storeOp.getOffset());
        if (it != lane0OffsetVars.end()) {
          b_.line("*(reinterpret_cast<device " + vecTy + "*>(" + base + " + " +
                  it->second + ")) = " + valExpr + ";");
        } else {
          auto contig =
              mlir::tenon::analyzeContiguous1DOffset(storeOp.getOffset());
          std::string offExpr = buildLane0OffsetExpr(
              *contig, storeOp.getOffset().getType(), "tenon_ebase", getVal);
          bool aligned = mlir::tenon::isContigStaticallyAligned(*contig, W);
          std::string addr = base + " + " + offExpr;
          if (aligned)
            b_.line("*(device " + vecTy + "*)(" + addr + ") = " + valExpr +
                    ";");
          else
            b_.line("*(device packed_" + vecTy + "*)(" + addr + ") = packed_" +
                    vecTy + "(" + valExpr + ");");
        }
        continue;
      }
      if (auto forOp = mlir::dyn_cast<scf::ForOp>(&op)) {
        std::vector<std::string> iterVars;
        for (size_t i = 0; i < forOp.getNumResults(); ++i) {
          std::string ivar = freshVar("vacc");
          Type rt = forOp.getResult(i).getType();
          std::string tyStr =
              mlirVecTypeToMsl(rt, isTensorValue(forOp.getResult(i)) ? W : 1);
          b_.line(tyStr + " " + ivar + " = " + getVal(forOp.getInitArgs()[i]) +
                  ";");
          iterVars.push_back(ivar);
        }
        std::string ivName = freshVar("iv");
        std::string ivTy = mlirElemTypeToMsl(forOp.getInductionVar().getType());
        {
          auto lbC = matchConstInt(forOp.getLowerBound());
          auto ubC = matchConstInt(forOp.getUpperBound());
          auto stC = matchConstInt(forOp.getStep());
          if (lbC && ubC && stC && *stC > 0 && *ubC > *lbC) {
            int64_t trips = (*ubC - *lbC + *stC - 1) / *stC;
            bool pureRegBody = true;
            for (Operation &bop : *forOp.getBody()) {
              if (mlir::isa<LoadOp, StoreOp, AtomicAddOp, scf::ForOp,
                            scf::WhileOp, scf::IfOp>(&bop)) {
                pureRegBody = false;
                break;
              }
            }
            if (pureRegBody && trips > 1 && trips <= 8)
              b_.line("#pragma unroll");
            else if (pureRegBody && trips > 8 && trips <= 32)
              b_.line("#pragma unroll(4)");
          }
        }
        b_.line("for (" + ivTy + " " + ivName + " = " +
                getVal(forOp.getLowerBound()) + "; " + ivName + " < " +
                getVal(forOp.getUpperBound()) + "; " + ivName + " += " +
                getVal(forOp.getStep()) + ") {");
        b_.indent();
        DenseMap<Value, std::string> loopEnv = env;
        loopEnv[forOp.getInductionVar()] = ivName;
        for (size_t i = 0; i < iterVars.size(); ++i)
          loopEnv[forOp.getRegionIterArgs()[i]] = iterVars[i];
        if (!emitVecBlock(*forOp.getBody(), loopEnv, W, hoistedOps, liveOps,
                          lane0OffsetVars, &iterVars))
          return false;
        b_.dedent();
        b_.line("}");
        for (size_t i = 0; i < iterVars.size(); ++i)
          env[forOp.getResult(i)] = iterVars[i];
        continue;
      }
      if (auto ifOp = mlir::dyn_cast<scf::IfOp>(&op)) {
        std::vector<std::string> resVars;
        for (size_t i = 0; i < ifOp.getNumResults(); ++i) {
          std::string rvar = freshVar("vifr");
          Type rt = ifOp.getResult(i).getType();
          std::string tyStr =
              mlirVecTypeToMsl(rt, isTensorValue(ifOp.getResult(i)) ? W : 1);
          b_.line(tyStr + " " + rvar + " = " + tyStr + "(0);");
          resVars.push_back(rvar);
        }
        b_.line("if (" + getVal(ifOp.getCondition()) + ") {");
        b_.indent();
        DenseMap<Value, std::string> thenEnv = env;
        if (!emitVecBlock(ifOp.getThenRegion().front(), thenEnv, W, hoistedOps,
                          liveOps, lane0OffsetVars, &resVars))
          return false;
        b_.dedent();
        if (!ifOp.getElseRegion().empty()) {
          b_.line("} else {");
          b_.indent();
          DenseMap<Value, std::string> elseEnv = env;
          if (!emitVecBlock(ifOp.getElseRegion().front(), elseEnv, W,
                            hoistedOps, liveOps, lane0OffsetVars, &resVars))
            return false;
          b_.dedent();
        }
        b_.line("}");
        for (size_t i = 0; i < resVars.size(); ++i)
          env[ifOp.getResult(i)] = resVars[i];
        continue;
      }
      if (auto castOp = mlir::dyn_cast<memref::CastOp>(&op)) {
        env[castOp.getResult()] = getVal(castOp.getSource());
        continue;
      }

      int64_t opW =
          (op.getNumResults() > 0 && isTensorValue(op.getResult(0))) ? W : 1;
      auto exprOpt = emitArithOrMathExpr(&op, getVal, opW, b_, error_, fastMath_);
      if (!exprOpt)
        return false;
      if (op.getNumResults() == 1) {
        std::string tyStr = mlirVecTypeToMsl(op.getResult(0).getType(), opW);
        std::string v = freshVar();
        b_.line(tyStr + " " + v + " = " + *exprOpt + ";");
        env[op.getResult(0)] = v;
      }
    }
    return true;
  }

  bool emitStreamingElementwise(int64_t totalElems, uint32_t tgX) {
    emitKernelSignature(b_, funcOp_.getName().str(), slots_, plan_.builtins,
                        tgX >= 32 ? tgX : 0);
    Block &entry = funcOp_.front();
    DenseMap<Value, std::string> env = baseEnv_;

    if (!plan_.hasAnyTensor) {
      if (!emitScalarBlock(entry, env, "0", false))
        return false;
      b_.dedent();
      b_.line("}");
      return true;
    }

    DenseSet<Operation *> hoistedOps;
    if (!hoistTopLevelScalars(entry, env, hoistedOps))
      return false;

    Value uniformGuard = findUniformGuardMask();
    Value earlyReturnInBody;
    Value strippedGuard = uniformGuard;
    if (uniformGuard) {
      bool alreadyDefined =
          mlir::isa<BlockArgument>(uniformGuard) ||
          (uniformGuard.getDefiningOp() &&
           hoistedOps.contains(uniformGuard.getDefiningOp()));
      if (alreadyDefined)
        b_.line("if (!(" + env[uniformGuard] + ")) return;");
      else
        earlyReturnInBody = uniformGuard;
    }

    bool openedScope = false;
    bool inElemLoop = false;
    if (totalElems == static_cast<int64_t>(tgX)) {
      b_.line("int tenon_elem = int(tenon_tid);");
    } else if (totalElems < static_cast<int64_t>(tgX)) {
      b_.line("if (int(tenon_tid) < " + std::to_string(totalElems) + ") {");
      b_.indent();
      b_.line("int tenon_elem = int(tenon_tid);");
      openedScope = true;
    } else {
      b_.line("for (int tenon_elem = int(tenon_tid); tenon_elem < " +
              std::to_string(totalElems) + "; tenon_elem += " +
              std::to_string(tgX) + ") {");
      b_.indent();
      openedScope = true;
      inElemLoop = true;
    }

    if (plan_.hasMultiD && plan_.dimN > 0) {
      b_.line("int tenon_r = tenon_elem / " + std::to_string(plan_.dimN) + ";");
      b_.line("int tenon_c = tenon_elem % " + std::to_string(plan_.dimN) + ";");
    }

    if (!emitScalarBlock(entry, env, "tenon_elem", plan_.hasMultiD, &hoistedOps,
                         nullptr, nullptr, earlyReturnInBody, inElemLoop,
                         strippedGuard))
      return false;

    if (openedScope) {
      b_.dedent();
      b_.line("}");
    }
    b_.dedent();
    b_.line("}");
    return true;
  }
};

} // namespace

static bool canRouteScanOnlyToLockstep(func::FuncOp funcOp) {
  bool hasScan = false;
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
      hasScan = true;
      if (sc.getReverse()) {
        ok = false;
        return;
      }
      auto inTy = mlir::dyn_cast<RankedTensorType>(sc.getInput().getType());
      if (!inTy || !inTy.hasStaticShape() || inTy.getRank() > 2) {
        ok = false;
        return;
      }
      int64_t ax = sc.getAxis();
      if ((inTy.getRank() == 1 && ax != 0) ||
          (inTy.getRank() == 2 && ax != 1) || inTy.getDimSize(ax) < 2) {
        ok = false;
        return;
      }
      Type et = inTy.getElementType();
      if (!et.isF32() && !et.isF16() && !et.isInteger(32))
        ok = false;
    }
  });
  return ok && hasScan;
}

TranslateResult translateFuncToMsl(mlir::func::FuncOp funcOp,
                                   const CompileOptions &opts) {
  if (!funcOp.empty() && needsTilePipelineTranslator(funcOp) &&
      !canRouteScanOnlyToLockstep(funcOp))
    return translateTilePipelineFunc(funcOp, opts);
  MslKernelTranslator translator(funcOp, opts);
  return translator.run();
}

} // namespace tenon::m1::detail
