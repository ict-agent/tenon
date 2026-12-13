#include "tenon-mlir/Passes/Passes.h"
#include "tenon-mlir/Dialects/KAlgebra/KAlgebraDialect.h"
#include "tenon-mlir/Dialects/KAlgebra/KAlgebraOps.h"
#include "tenon-mlir/Target/TargetSpec.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/SmallVector.h"

using namespace mlir;
using namespace mlir::tenon;
using namespace mlir::tenon::kalgebra;

namespace {

struct KAlgebraPipelinePass
    : public PassWrapper<KAlgebraPipelinePass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(KAlgebraPipelinePass)

  KAlgebraPipelinePass() = default;
  KAlgebraPipelinePass(const KAlgebraPipelinePass &other) : PassWrapper(other) {}

  Option<std::string> target{
      *this, "target",
      llvm::cl::desc("Target architecture: amd|mi210|m1|hygon_dcu|ascend_910b3|ascend_950dt|nv_pro6000|nv_a100"),
      llvm::cl::init("amd")};

  Option<int64_t> stages{
      *this, "stages",
      llvm::cl::desc("Number of software pipeline stages (>= 1)"),
      llvm::cl::init(2)};

  StringRef getArgument() const final { return "tenon-kalgebra-pipeline"; }
  StringRef getDescription() const final {
    return "Schedule KAlgebra MMA stages and insert target-specific pipe_sync barriers";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<KAlgebraDialect, func::FuncDialect>();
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
    if (stages < 1) {
      module.emitError("pipeline stages must be >= 1 (got ") << stages << ")";
      signalPassFailure();
      return;
    }

    const TargetSpec spec = *specOpt;
    const int64_t numStages = stages;
    if (numStages > spec.maxEventIdsPerPair) {
      module.emitError("requested pipeline stages=")
          << numStages << " exceeds target '" << spec.name
          << "' finite hardware EVENT_ID pool limit of "
          << spec.maxEventIdsPerPair << " event IDs per pipe pair";
      signalPassFailure();
      return;
    }

    OpBuilder builder(&getContext());

    module.walk([&](func::FuncOp funcOp) {
      SmallVector<MmaAtomOp> mmaOps;
      funcOp.walk([&](MmaAtomOp op) { mmaOps.push_back(op); });

      for (size_t idx = 0; idx < mmaOps.size(); ++idx) {
        MmaAtomOp mmaOp = mmaOps[idx];
        int64_t stage = static_cast<int64_t>(idx) % numStages;
        mmaOp.setStage(stage);

        Location loc = mmaOp.getLoc();
        if (spec.nonFifoMmaPipe) {
          // Hygon DCU (gfx936): s_waitcnt does NOT wait for v_mmac.
          // Emit explicit wave_barrier before MMA and BOTH pipe_drain_mmac
          // + wave_barrier after MMA so neither hazard is collapsed.
          builder.setInsertionPoint(mmaOp);
          builder.create<PipeSyncOp>(
              loc, builder.getStringAttr(spec.name),
              builder.getStringAttr("wave_barrier"),
              builder.getI64IntegerAttr(0), builder.getI64IntegerAttr(1),
              builder.getI64IntegerAttr(stage));

          builder.setInsertionPointAfter(mmaOp);
          auto drainOp = builder.create<PipeSyncOp>(
              loc, builder.getStringAttr(spec.name),
              builder.getStringAttr("pipe_drain_mmac"),
              builder.getI64IntegerAttr(1), builder.getI64IntegerAttr(2),
              builder.getI64IntegerAttr(stage));

          builder.setInsertionPointAfter(drainOp);
          builder.create<PipeSyncOp>(
              loc, builder.getStringAttr(spec.name),
              builder.getStringAttr("wave_barrier"),
              builder.getI64IntegerAttr(2), builder.getI64IntegerAttr(0),
              builder.getI64IntegerAttr(stage));
        } else {
          // Pre-MMA barrier: producer copy pipe (0) -> consumer MMA pipe (1).
          builder.setInsertionPoint(mmaOp);
          builder.create<PipeSyncOp>(
              loc, builder.getStringAttr(spec.name),
              builder.getStringAttr(spec.syncKind),
              builder.getI64IntegerAttr(0), builder.getI64IntegerAttr(1),
              builder.getI64IntegerAttr(stage));

          // Post-MMA barrier: consumer MMA pipe (1) -> producer copy pipe (0).
          builder.setInsertionPointAfter(mmaOp);
          builder.create<PipeSyncOp>(
              loc, builder.getStringAttr(spec.name),
              builder.getStringAttr(spec.syncKind),
              builder.getI64IntegerAttr(1), builder.getI64IntegerAttr(0),
              builder.getI64IntegerAttr(stage));
        }
      }

      // Ensure hardware-semantic annotations hold even when running pipeline standalone.
      auto peelCastProducer = [](Value v) -> Operation * {
        while (auto *def = v.getDefiningOp()) {
          if (isa<arith::TruncFOp, arith::ExtFOp>(def)) {
            v = def->getOperand(0);
            continue;
          }
          return def;
        }
        return nullptr;
      };

      bool hasRegReduce = false;
      if (spec.opaqueMmaReg) {
        for (MmaAtomOp mmaOp : mmaOps) {
          for (Value operand : mmaOp->getOperands()) {
            if (auto *def = peelCastProducer(operand)) {
              if (auto srcReduce = dyn_cast<RegReduceOp>(def)) {
                srcReduce->setAttr("tenon.sgmm_sram_bounce",
                                   builder.getBoolAttr(true));
                mmaOp->setAttr("tenon.sgmm_sram_bounce",
                               builder.getBoolAttr(true));
                funcOp->setAttr("tenon.sgmm_sram_bounce",
                                builder.getBoolAttr(true));
              }
            }
          }
        }
      }
      funcOp.walk([&](RegReduceOp reduceOp) {
        hasRegReduce = true;
        if (spec.opaqueMmaReg) {
          if (auto *def = peelCastProducer(reduceOp.getInput())) {
            if (auto feedingMma = dyn_cast<MmaAtomOp>(def)) {
              reduceOp->setAttr("tenon.sgmm_sram_bounce",
                                builder.getBoolAttr(true));
              feedingMma->setAttr("tenon.sgmm_sram_bounce",
                                  builder.getBoolAttr(true));
              funcOp->setAttr("tenon.sgmm_sram_bounce",
                              builder.getBoolAttr(true));
            }
          }
        }
      });

      if (spec.disaggregatedAicAiv && !mmaOps.empty() && hasRegReduce) {
        auto shardAttr = builder.getStringAttr("1_aic_2_aiv_gm_l2");
        funcOp->setAttr("tenon.ascend_mix_ffts_shard", shardAttr);
        funcOp.walk([&](RegReduceOp reduceOp) {
          reduceOp->setAttr("tenon.ascend_mix_ffts_shard", shardAttr);
        });
      }

      funcOp->setAttr("tenon.pipeline_stages",
                      builder.getI64IntegerAttr(numStages));
      funcOp->setAttr("tenon.pipeline_sync_kind",
                      builder.getStringAttr(spec.nonFifoMmaPipe
                                                ? "pipe_drain_mmac+wave_barrier"
                                                : spec.syncKind));
      if (spec.nonFifoMmaPipe)
        funcOp->setAttr("tenon.non_fifo_mma_pipe", builder.getBoolAttr(true));
    });
  }
};

} // namespace

std::unique_ptr<Pass> mlir::tenon::createKAlgebraPipelinePass() {
  return std::make_unique<KAlgebraPipelinePass>();
}
