#include "tenon-mlir/Passes/Passes.h"
#include "tenon-mlir/Dialects/TenonHL/TenonHLDialect.h"
#include "tenon-mlir/Dialects/TenonHL/TenonHLOps.h"
#include "tenon-mlir/Target/TargetSpec.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"

#include <algorithm>
#include <string>

using namespace mlir;
using namespace mlir::tenon;
using namespace mlir::tenon::hl;

namespace {

static int64_t alignUp16(int64_t bytes) {
  if (bytes <= 0)
    return 0;
  return ((bytes + 15) / 16) * 16;
}

static int64_t typeElementBytes(Type ty) {
  if (ty.isF32() || ty.isInteger(32))
    return 4;
  if (ty.isF16() || ty.isBF16() || ty.isInteger(16))
    return 2;
  if (ty.isF64() || ty.isInteger(64) || ty.isIndex())
    return 8;
  if (ty.isInteger(8) || ty.isInteger(1))
    return 1;
  return 4;
}

static bool isThreadgroupMemorySpace(Attribute spaceAttr) {
  if (!spaceAttr)
    return false;
  if (auto intAttr = mlir::dyn_cast<IntegerAttr>(spaceAttr))
    return intAttr.getInt() == 3;
  if (auto strAttr = mlir::dyn_cast<StringAttr>(spaceAttr)) {
    StringRef s = strAttr.getValue();
    return s == "threadgroup" || s == "workgroup" || s == "lds" || s == "shared";
  }
  return false;
}

struct OccupancyCliffCostPass
    : public PassWrapper<OccupancyCliffCostPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(OccupancyCliffCostPass)

  OccupancyCliffCostPass() = default;
  explicit OccupancyCliffCostPass(llvm::StringRef targetName, bool inferStaging = true) {
    inferDotStaging = inferStaging;
    target = targetName.str();
  }
  OccupancyCliffCostPass(const OccupancyCliffCostPass &other)
      : PassWrapper(other) {}

  Option<std::string> target{
      *this, "target",
      llvm::cl::desc("Target architecture: amd|mi210|m1|hygon_dcu|ascend_910b3|ascend_950dt|nv_pro6000|nv_a100"),
      llvm::cl::init("m1")};

  Option<bool> inferDotStaging{
      *this, "infer-dot-staging",
      llvm::cl::desc("Estimate staged dot operands; disable for backend-managed SSA tile storage, whose final resources must be checked after code generation"),
      llvm::cl::init(true)};

  StringRef getArgument() const final { return "tenon-occupancy-cliff-cost"; }
  StringRef getDescription() const final {
    return "Estimate static threadgroup SRAM usage against target occupancy cliff and hard limits";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<TenonHLDialect, func::FuncDialect, memref::MemRefDialect>();
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    auto specOpt = lookupTargetSpec(target);
    if (!specOpt) {
      module.emitError("unknown target '")
          << target
          << "'; expected one of amd, mi210, m1, hygon_dcu, ascend_910b3, ascend_950dt, nv_pro6000, nv_a100";
      signalPassFailure();
      return;
    }
    const TargetSpec spec = *specOpt;
    OpBuilder builder(&getContext());
    bool failed = false;

    module.walk([&](func::FuncOp funcOp) {
      int64_t sramBytes = 0;
      int64_t reduceScratchBytes = 0;
      int64_t dotStageMaxBytes = 0;
      int64_t scheduledSramBytes = -1;
      if (auto sched =
              funcOp->getAttrOfType<DictionaryAttr>("kalgebra.schedule")) {
        if (auto sb = sched.getAs<IntegerAttr>("sram_bytes"))
          scheduledSramBytes = sb.getInt();
      }

      funcOp.walk([&](Operation *op) {
        if (auto allocOp = mlir::dyn_cast<memref::AllocOp>(op)) {
          MemRefType mt = allocOp.getType();
          if (mt.hasStaticShape() &&
              isThreadgroupMemorySpace(mt.getMemorySpace())) {
            sramBytes += alignUp16(mt.getNumElements() *
                                   typeElementBytes(mt.getElementType()));
          }
        } else if (auto allocaOp = mlir::dyn_cast<memref::AllocaOp>(op)) {
          MemRefType mt = allocaOp.getType();
          if (mt.hasStaticShape() &&
              isThreadgroupMemorySpace(mt.getMemorySpace())) {
            sramBytes += alignUp16(mt.getNumElements() *
                                   typeElementBytes(mt.getElementType()));
          }
        } else if (auto redOp = mlir::dyn_cast<ReduceOp>(op)) {
          if (auto rtt =
                  mlir::dyn_cast<RankedTensorType>(redOp.getInput().getType())) {
            int64_t axis = redOp.getAxis();
            int64_t redDim =
                (axis >= 0 && axis < rtt.getRank() && !rtt.isDynamicDim(axis))
                    ? rtt.getDimSize(axis)
                    : 0;
            if (redDim > spec.collectiveWidth) {
              int64_t elemBytes =
                  std::max<int64_t>(4, typeElementBytes(rtt.getElementType()));
              int64_t maxSgs = 32; // up to 1024 threads / 32 lanes
              int64_t needed = alignUp16(maxSgs * elemBytes);
              if (redOp.getKind() == "argmax" || redOp.getKind() == "argmin")
                needed *= 2;
              reduceScratchBytes = std::max(reduceScratchBytes, needed);
            }
          }
        } else if (auto dotOp = mlir::dyn_cast<DotOp>(op)) {
          if (inferDotStaging && scheduledSramBytes < 0) {
            auto lhsTy =
                mlir::dyn_cast<RankedTensorType>(dotOp.getLhs().getType());
            auto rhsTy =
                mlir::dyn_cast<RankedTensorType>(dotOp.getRhs().getType());
            if (lhsTy && rhsTy && lhsTy.hasStaticShape() &&
                rhsTy.hasStaticShape()) {
              int64_t lhsBytes = lhsTy.getNumElements() *
                                 typeElementBytes(lhsTy.getElementType());
              int64_t rhsBytes = rhsTy.getNumElements() *
                                 typeElementBytes(rhsTy.getElementType());
              dotStageMaxBytes =
                  std::max(dotStageMaxBytes, alignUp16(lhsBytes + rhsBytes));
            }
          }
        } else if (auto epiOp = mlir::dyn_cast<EpilogueFuseOp>(op)) {
          int64_t epiBytes = epiOp.getRequiredSramBytes();
          if (auto eff = epiOp->getAttrOfType<IntegerAttr>(
                  "tenon.effective_sram_bytes"))
            epiBytes = eff.getInt();
          sramBytes += alignUp16(epiBytes);
        } else if (mlir::isa<OnlineSoftmaxOp, WelfordNormOp, FusedLossOp>(op)) {
          if (auto sb = op->getAttrOfType<IntegerAttr>("tenon.sram_bytes"))
            sramBytes += alignUp16(sb.getInt());
        } else if (auto mmOp = mlir::dyn_cast<TileMatmulOp>(op)) {
          int64_t eb = elemBytesForDtype(mmOp.getDtype());
          sramBytes += alignUp16((mmOp.getM() * mmOp.getK() +
                                  mmOp.getK() * mmOp.getN()) *
                                 eb);
        }
      });

      sramBytes += std::max(dotStageMaxBytes, reduceScratchBytes);
      if (scheduledSramBytes > 0)
        sramBytes = std::max(sramBytes, alignUp16(scheduledSramBytes));

      if (auto reqAttr =
              funcOp->getAttrOfType<IntegerAttr>("tenon.requested_sram_bytes")) {
        sramBytes = std::max<int64_t>(sramBytes, reqAttr.getInt());
      }

      if (sramBytes > spec.hardSramBytes) {
        funcOp.emitError("estimated threadgroup SRAM ")
            << sramBytes << " bytes exceeds target '" << spec.name
            << "' hard limit of " << spec.hardSramBytes << " bytes";
        failed = true;
        return;
      }

      bool withinCliff = sramBytes <= spec.occupancyCliffBytes;
      funcOp->setAttr("tenon.sram_bytes", builder.getI64IntegerAttr(sramBytes));
      funcOp->setAttr("tenon.within_occupancy_cliff",
                      builder.getBoolAttr(withinCliff));
    });

    if (failed)
      signalPassFailure();
  }
};

} // namespace

std::unique_ptr<Pass> mlir::tenon::createOccupancyCliffCostPass() {
  return std::make_unique<OccupancyCliffCostPass>();
}

std::unique_ptr<Pass>
mlir::tenon::createOccupancyCliffCostPass(llvm::StringRef target) {
  return std::make_unique<OccupancyCliffCostPass>(target);
}

std::unique_ptr<Pass>
mlir::tenon::createOccupancyCliffCostPass(llvm::StringRef target, bool inferDotStaging) {
  return std::make_unique<OccupancyCliffCostPass>(target, inferDotStaging);
}
