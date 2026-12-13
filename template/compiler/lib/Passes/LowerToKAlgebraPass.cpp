#include "tenon-mlir/Passes/Passes.h"
#include "tenon-mlir/Dialects/KAlgebra/KAlgebraDialect.h"
#include "tenon-mlir/Dialects/KAlgebra/KAlgebraOps.h"
#include "tenon-mlir/Dialects/TenonHL/TenonHLDialect.h"
#include "tenon-mlir/Dialects/TenonHL/TenonHLOps.h"
#include "tenon-mlir/Target/TargetSpec.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/SmallVector.h"

using namespace mlir;
using namespace mlir::tenon;
using namespace mlir::tenon::hl;
using namespace mlir::tenon::kalgebra;

namespace {

struct LowerToKAlgebraPass
    : public PassWrapper<LowerToKAlgebraPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerToKAlgebraPass)

  LowerToKAlgebraPass() = default;
  LowerToKAlgebraPass(const LowerToKAlgebraPass &other) : PassWrapper(other) {}

  Option<std::string> target{
      *this, "target",
      llvm::cl::desc("Target architecture: amd|mi210|m1|hygon_dcu|ascend_910b3|ascend_950dt|nv_pro6000|nv_a100"),
      llvm::cl::init("amd")};

  StringRef getArgument() const final { return "tenon-lower-to-kalgebra"; }
  StringRef getDescription() const final {
    return "Lower TenonHL tile matmuls and recurrences into hardware-grounded KAlgebra atoms";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<TenonHLDialect, KAlgebraDialect, func::FuncDialect>();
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
    IndexType indexTy = builder.getIndexType();

    // 1. Lower every tenon_hl.tile_matmul into layout_map + swizzle (A, B) + mma_atom.
    SmallVector<TileMatmulOp> matmulOps;
    module.walk([&](TileMatmulOp op) { matmulOps.push_back(op); });

    for (TileMatmulOp op : matmulOps) {
      builder.setInsertionPoint(op);
      Location loc = op.getLoc();
      int64_t m = op.getM();
      int64_t n = op.getN();
      int64_t k = op.getK();
      int64_t elemBytes = elemBytesForDtype(op.getDtype());
      auto atomOpt = selectMmaAtom(spec.name, op.getDtype());
      if (!atomOpt) {
        op.emitError() << "target '" << spec.name
                       << "' has no hardware MMA atom for dtype '"
                       << op.getDtype() << "'";
        signalPassFailure();
        return;
      }
      const MmaAtomSelection atom = *atomOpt;

      StringRef swizzleModeA =
          (spec.swizzleMode == "xor8" && !isPowerOfTwo(k)) ? StringRef("pad8")
                                                           : spec.swizzleMode;
      StringRef swizzleModeB =
          (spec.swizzleMode == "xor8" && !isPowerOfTwo(n)) ? StringRef("pad8")
                                                           : spec.swizzleMode;
      int64_t swizzleBitsA = (swizzleModeA == "xor8") ? spec.swizzleBits : 0;
      int64_t swizzleBitsB = (swizzleModeB == "xor8") ? spec.swizzleBits : 0;

      auto layoutA = builder.create<LayoutMapOp>(
          loc, indexTy,
          builder.getDenseI64ArrayAttr({m, k}),
          builder.getDenseI64ArrayAttr({k, 1}),
          builder.getI64IntegerAttr(swizzleBitsA),
          builder.getStringAttr(spec.spaceA));
      layoutA->setAttr("tenon.operand", builder.getStringAttr("A"));

      auto swizzleA = builder.create<SwizzleOp>(
          loc, indexTy, layoutA.getHandle(),
          builder.getStringAttr(swizzleModeA),
          builder.getI64IntegerAttr(spec.sramBanks),
          builder.getI64IntegerAttr(k),
          builder.getI64IntegerAttr(elemBytes));
      swizzleA->setAttr("tenon.operand", builder.getStringAttr("A"));

      auto layoutB = builder.create<LayoutMapOp>(
          loc, indexTy,
          builder.getDenseI64ArrayAttr({k, n}),
          builder.getDenseI64ArrayAttr({n, 1}),
          builder.getI64IntegerAttr(swizzleBitsB),
          builder.getStringAttr(spec.spaceB));
      layoutB->setAttr("tenon.operand", builder.getStringAttr("B"));

      auto swizzleB = builder.create<SwizzleOp>(
          loc, indexTy, layoutB.getHandle(),
          builder.getStringAttr(swizzleModeB),
          builder.getI64IntegerAttr(spec.sramBanks),
          builder.getI64IntegerAttr(n),
          builder.getI64IntegerAttr(elemBytes));
      swizzleB->setAttr("tenon.operand", builder.getStringAttr("B"));

      auto mmaOp = builder.create<MmaAtomOp>(
          loc, op.getD().getType(), op.getA(), op.getB(), op.getC(),
          builder.getStringAttr(spec.name),
          builder.getStringAttr(atom.atomId),
          builder.getI64IntegerAttr(atom.tileM),
          builder.getI64IntegerAttr(atom.tileN),
          builder.getI64IntegerAttr(atom.tileK),
          builder.getI64IntegerAttr(0));

      // Preserve layout/swizzle metadata directly on mma_atom so upstream
      // --canonicalize / --cse cannot drop it even if Index handles are dead.
      mmaOp->setAttr("layout_a_swizzle", builder.getStringAttr(swizzleModeA));
      mmaOp->setAttr("layout_b_swizzle", builder.getStringAttr(swizzleModeB));
      mmaOp->setAttr("sram_space", builder.getStringAttr(spec.sramSpace));
      mmaOp->setAttr("tenon.tile_shape",
                     builder.getDenseI64ArrayAttr({m, n, k}));
      mmaOp->setAttr("tenon.structure", builder.getStringAttr(op.getStructure()));
      mmaOp->setAttr("tenon.diag_offset",
                     builder.getI64IntegerAttr(op.getDiagOffset()));

      op.getD().replaceAllUsesWith(mmaOp.getFragD());
      op.erase();
    }

    // 2. Lower every tenon_hl.recurrence_step into kalgebra.reg_reduce.
    SmallVector<RecurrenceStepOp> recOps;
    module.walk([&](RecurrenceStepOp op) { recOps.push_back(op); });

    for (RecurrenceStepOp op : recOps) {
      builder.setInsertionPoint(op);
      Location loc = op.getLoc();
      auto reduceOp = builder.create<RegReduceOp>(
          loc, op.getNextState().getType(), op.getTileInput(),
          builder.getStringAttr(op.getKind()),
          builder.getI64IntegerAttr(spec.collectiveWidth),
          op.getEpsClampAttr(),
          builder.getI64IntegerAttr(op.getNumIters()));
      reduceOp->setAttr("tenon.arch", builder.getStringAttr(spec.name));

      op.getNextState().replaceAllUsesWith(reduceOp.getOutput());
      op.erase();
    }

    // 3. Hardware-semantic annotations + auxiliary TenonHL metadata reflection.
    module.walk([&](func::FuncOp funcOp) {
      funcOp->setAttr("kalgebra.target", builder.getStringAttr(spec.name));
      funcOp->setAttr("kalgebra.compute_units",
                      builder.getI64IntegerAttr(spec.computeUnits));

      bool hasMma = false;
      bool hasRegReduce = false;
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

      funcOp.walk([&](MmaAtomOp mmaOp) {
        hasMma = true;
        if (spec.opaqueMmaReg) {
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
      });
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

      if (spec.disaggregatedAicAiv && hasMma && hasRegReduce) {
        auto shardAttr = builder.getStringAttr("1_aic_2_aiv_gm_l2");
        funcOp->setAttr("tenon.ascend_mix_ffts_shard", shardAttr);
        funcOp.walk([&](RegReduceOp reduceOp) {
          reduceOp->setAttr("tenon.ascend_mix_ffts_shard", shardAttr);
        });
      }

      funcOp.walk([&](StructurePruneOp op) {
        NamedAttrList attrs;
        attrs.append("kind", builder.getStringAttr(op.getKind()));
        attrs.append("diag_offset",
                     builder.getI64IntegerAttr(op.getDiagOffset()));
        attrs.append("mask_source", builder.getStringAttr(op.getMaskSource()));
        funcOp->setAttr("kalgebra.structure_prune",
                        builder.getDictionaryAttr(attrs));
      });

      funcOp.walk([&](GroupedOffsetsGuardOp op) {
        NamedAttrList attrs;
        attrs.append("num_experts",
                     builder.getI64IntegerAttr(op.getNumExperts()));
        attrs.append("alignment", builder.getI64IntegerAttr(op.getAlignment()));
        funcOp->setAttr("kalgebra.grouped_offsets_guard",
                        builder.getDictionaryAttr(attrs));
      });

      funcOp.walk([&](EpilogueFuseOp op) {
        NamedAttrList attrs;
        attrs.append("dag_ops", op.getDagOpsAttr());
        attrs.append("required_sram_bytes",
                     builder.getI64IntegerAttr(op.getRequiredSramBytes()));
        if (auto decision = op->getAttr("tenon.fusion_decision"))
          attrs.append("fusion_decision", decision);
        if (auto eff = op->getAttr("tenon.effective_sram_bytes"))
          attrs.append("effective_sram_bytes", eff);
        funcOp->setAttr("kalgebra.epilogue", builder.getDictionaryAttr(attrs));
      });

      funcOp.walk([&](ImplicitConvMapOp op) {
        NamedAttrList attrs;
        attrs.append("h", builder.getI64IntegerAttr(op.getH()));
        attrs.append("w", builder.getI64IntegerAttr(op.getW()));
        attrs.append("c", builder.getI64IntegerAttr(op.getC()));
        attrs.append("kh", builder.getI64IntegerAttr(op.getKh()));
        attrs.append("kw", builder.getI64IntegerAttr(op.getKw()));
        attrs.append("stride_h", builder.getI64IntegerAttr(op.getStrideH()));
        attrs.append("stride_w", builder.getI64IntegerAttr(op.getStrideW()));
        attrs.append("pad_h", builder.getI64IntegerAttr(op.getPadH()));
        attrs.append("pad_w", builder.getI64IntegerAttr(op.getPadW()));
        funcOp->setAttr("kalgebra.implicit_conv",
                        builder.getDictionaryAttr(attrs));
      });
    });
  }
};

} // namespace

std::unique_ptr<Pass> mlir::tenon::createLowerToKAlgebraPass() {
  return std::make_unique<LowerToKAlgebraPass>();
}
