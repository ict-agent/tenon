#include "tenon-m1/M1Passes.h"
#include "tenon-mlir/Passes/Passes.h"
#include "tenon-mlir/Passes/ScheduleUtils.h"
#include "tenon-mlir/Dialects/KAlgebra/KAlgebraDialect.h"
#include "tenon-mlir/Dialects/TenonHL/TenonHLDialect.h"
#include "tenon-mlir/Dialects/TenonHL/TenonHLOps.h"
#include "tenon-mlir/Target/TargetSpec.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Pass/Pass.h"

#include <algorithm>
#include <cstdint>
#include <string>

using namespace mlir;
using namespace mlir::tenon;
using namespace mlir::tenon::hl;

namespace {

struct M1MatmulSchedulePass
    : public PassWrapper<M1MatmulSchedulePass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(M1MatmulSchedulePass)

  M1MatmulSchedulePass() = default;
  explicit M1MatmulSchedulePass(llvm::StringRef targetName) {
    target = targetName.str();
  }
  M1MatmulSchedulePass(const M1MatmulSchedulePass &other) : PassWrapper(other) {}

  Option<std::string> target{
      *this, "target",
      llvm::cl::desc("Target architecture: amd|m1|hygon_dcu|ascend_910b3|nv_pro6000|nv_a100"),
      llvm::cl::init("m1")};

  StringRef getArgument() const final { return "tenon-m1-matmul-schedule"; }
  StringRef getDescription() const final {
    return "Attach canonical KAlgebra SGMM schedule metadata for dot, grouped_gemm, and quant_dot";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<TenonHLDialect, kalgebra::KAlgebraDialect,
                    func::FuncDialect>();
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    auto specOpt = lookupTargetSpec(target);
    if (!specOpt) {
      module.emitError("unknown target '")
          << target << "'; expected one of " << kSupportedTargetNames;
      signalPassFailure();
      return;
    }
    const TargetSpec spec = *specOpt;
    constexpr int64_t kAutoDbLimit = 20480;
    constexpr int64_t kMaxTgThreads = 1024;
    OpBuilder builder(&getContext());

    module.walk([&](func::FuncOp funcOp) {
      SmallVector<DotOp, 4> dotOps;
      GroupedGemmOp groupedOp;
      QuantDotOp quantOp;
      bool hasReduceOrScan = false;
      funcOp.walk([&](Operation *op) {
        if (auto d = mlir::dyn_cast<DotOp>(op))
          dotOps.push_back(d);
        if (!groupedOp)
          groupedOp = mlir::dyn_cast<GroupedGemmOp>(op);
        if (!quantOp)
          quantOp = mlir::dyn_cast<QuantDotOp>(op);
        if (mlir::isa<ReduceOp, ScanOp>(op))
          hasReduceOrScan = true;
      });
      if (dotOps.empty() && !groupedOp && !quantOp)
        return;
      DotOp dotOp = dotOps.empty() ? DotOp() : dotOps.front();

      bool isF16 = false;
      int64_t bm = 64, bn = 64, bk = 16;
      int64_t numSg = 4;
      int64_t swizzleW = 8;
      int64_t splitK = 1;
      int64_t stages = 1;
      int64_t padElems = 4;
      int64_t sramBytes = 0;
      std::string structureKind = "dense";
      int64_t diagOffset = 0;

      if (groupedOp) {
        if (!groupedOp.getInputs().empty()) {
          if (auto mt =
                  mlir::dyn_cast<MemRefType>(groupedOp.getInputs()[0].getType()))
            isF16 = mt.getElementType().isF16();
        }
        bm = resolvePosConstexpr(funcOp, {"BLOCK_M", "BM"}, groupedOp.getBm());
        bn = resolvePosConstexpr(funcOp, {"BLOCK_N", "BN"}, groupedOp.getBn());
        bk = resolvePosConstexpr(funcOp, {"BLOCK_K", "BK"}, groupedOp.getBk());
        numSg = resolvePosConstexpr(funcOp, {"NUM_SG", "NUM_SIMDGROUPS"},
                                    groupedOp.getNumSimdgroups());
        // Grouped GEMM always stages B as [BK, BN + pad] so fragment loads stay
        // vectorized float2/half2 reads even when W is stored transposed [E, N, K].
        int64_t eb = isF16 ? 2 : 4;
        auto calcGrouped = [&](int64_t pad) -> int64_t {
          return (bm * (bk + pad) + bk * (bn + pad)) * eb;
        };
        padElems = isF16 ? 8 : 4;
        if (!isF16) {
          int64_t s4 = calcGrouped(4);
          int64_t s2 = calcGrouped(2);
          if (s4 <= spec.hardSramBytes && s2 > 0 &&
              std::min<int64_t>(4, spec.hardSramBytes / s2) >
                  std::min<int64_t>(4, spec.hardSramBytes / s4))
            padElems = 2;
        }
        sramBytes = calcGrouped(padElems);
        if (sramBytes > spec.hardSramBytes && !isF16 && padElems > 2) {
          padElems = 2;
          sramBytes = calcGrouped(2);
        }
        if (sramBytes > spec.hardSramBytes) {
          padElems = 0;
          sramBytes = calcGrouped(0);
        }
        stages = 1;
      } else if (quantOp) {
        if (!quantOp.getInputs().empty()) {
          if (auto mt =
                  mlir::dyn_cast<MemRefType>(quantOp.getInputs()[0].getType()))
            isF16 = mt.getElementType().isF16();
        }
        bm = resolvePosConstexpr(funcOp, {"BLOCK_M", "BM"}, quantOp.getBm());
        bn = resolvePosConstexpr(funcOp, {"BLOCK_N", "BN"}, quantOp.getBn());
        bk = resolvePosConstexpr(funcOp, {"BLOCK_K", "BK"}, quantOp.getBk());
        numSg = resolvePosConstexpr(funcOp, {"NUM_SG", "NUM_SIMDGROUPS"},
                                    quantOp.getNumSimdgroups());
        padElems = isF16 ? 8 : 4;
        int64_t eb = isF16 ? 2 : 4;
        sramBytes = (bm * (bk + padElems) + bk * (bn + padElems)) * eb;
        if (sramBytes > spec.hardSramBytes) {
          padElems = 0;
          sramBytes = (bm * bk + bk * bn) * eb;
        }
        stages = 1;
      } else {
        auto lhsTy = mlir::dyn_cast<RankedTensorType>(dotOp.getLhs().getType());
        auto rhsTy = mlir::dyn_cast<RankedTensorType>(dotOp.getRhs().getType());
        auto outTy =
            mlir::dyn_cast<RankedTensorType>(dotOp.getResult().getType());
        if (!lhsTy || !rhsTy || !lhsTy.hasStaticShape() ||
            !rhsTy.hasStaticShape() || lhsTy.getRank() != 2 ||
            rhsTy.getRank() != 2)
          return;

        bool ta = false, tb = false;
        if (auto a = dotOp->getAttrOfType<BoolAttr>("transpose_a"))
          ta = a.getValue();
        if (auto b = dotOp->getAttrOfType<BoolAttr>("transpose_b"))
          tb = b.getValue();

        bm = ta ? lhsTy.getDimSize(1) : lhsTy.getDimSize(0);
        bk = ta ? lhsTy.getDimSize(0) : lhsTy.getDimSize(1);
        bn = tb ? rhsTy.getDimSize(0) : rhsTy.getDimSize(1);
        isF16 = lhsTy.getElementType().isF16() &&
                rhsTy.getElementType().isF16();
        int64_t accBytes = (outTy && outTy.getElementType().isF16()) ? 2 : 4;
        auto ftDict = funcOp->getAttrOfType<DictionaryAttr>("tenon.fused_tail");
        auto ftKind = ftDict ? ftDict.getAs<StringAttr>("kind") : StringAttr();
        bool hasTail = ftKind && !ftKind.getValue().empty() &&
                       ftKind.getValue() != "none";

        bool hasExplicitDb = false;
        bool explicitDb = false;
        numSg = std::max<int64_t>(1, (bm / 32) * (bn / 32));
        if (auto ts = funcOp->getAttrOfType<DictionaryAttr>("tenon.tile_spec")) {
          if (auto ia = ts.getAs<IntegerAttr>("num_simdgroups");
              ia && ia.getInt() > 0)
            numSg = ia.getInt();
          if (auto ba = ts.getAs<BoolAttr>("double_buffer")) {
            hasExplicitDb = true;
            explicitDb = ba.getValue();
          }
          if (auto ia = ts.getAs<IntegerAttr>("split_k"); ia && ia.getInt() > 0)
            splitK = ia.getInt();
          if (auto ia = ts.getAs<IntegerAttr>("swizzle_w");
              ia && ia.getInt() > 0)
            swizzleW = ia.getInt();
        }
        if (auto st = funcOp->getAttrOfType<DictionaryAttr>("tenon.structure")) {
          if (auto sa = st.getAs<StringAttr>("kind"))
            structureKind = sa.getValue().str();
          if (auto ia = st.getAs<IntegerAttr>("diagonal_offset"))
            diagOffset = ia.getInt();
        } else if (auto ls =
                       dotOp->getAttrOfType<StringAttr>("lhs_structure")) {
          structureKind = ls.getValue().str();
        }

        int64_t sgM = 1, sgN = 1, tm = 4, tn = 4;
        bool multiDotOrFused = (dotOps.size() > 1) || hasReduceOrScan;
        if (multiDotOrFused ||
            !factorSgGrid(bm, bn, numSg, kMaxTgThreads, sgM, sgN, tm, tn)) {
          if (!multiDotOrFused) {
            numSg = std::max<int64_t>(1, (bm / 32) * (bn / 32));
          }
          if (multiDotOrFused ||
              !factorSgGrid(bm, bn, numSg, kMaxTgThreads, sgM, sgN, tm, tn)) {
            int64_t pipeWarps = 4;
            if (auto nw = funcOp->getAttrOfType<IntegerAttr>("tenon.num_warps");
                nw && nw.getInt() > 0)
              pipeWarps = std::clamp<int64_t>(nw.getInt(), 1, 8);
            numSg = pipeWarps;
            stages = 1;
            int64_t maxPoolBytes = numSg * 32 * 4;
            for (DotOp curDot : dotOps) {
              auto lTy = mlir::dyn_cast<RankedTensorType>(curDot.getLhs().getType());
              auto rTy = mlir::dyn_cast<RankedTensorType>(curDot.getRhs().getType());
              if (!lTy || !rTy || !lTy.hasStaticShape() || !rTy.hasStaticShape() ||
                  lTy.getRank() != 2 || rTy.getRank() != 2)
                continue;
              bool cTa = false, cTb = false;
              if (auto a = curDot->getAttrOfType<BoolAttr>("transpose_a"))
                cTa = a.getValue();
              if (auto b = curDot->getAttrOfType<BoolAttr>("transpose_b"))
                cTb = b.getValue();
              int64_t dM = cTa ? lTy.getDimSize(1) : lTy.getDimSize(0);
              int64_t dK = cTa ? lTy.getDimSize(0) : lTy.getDimSize(1);
              int64_t dN = cTb ? rTy.getDimSize(0) : rTy.getDimSize(1);
              bool dF16 = lTy.getElementType().isF16() && rTy.getElementType().isF16();
              int64_t dEb = dF16 ? 2 : 4;
              if (dM >= 8 && (dM % 8) == 0 && dN >= 8 && (dN % 8) == 0 &&
                  dK >= 8 && (dK % 8) == 0) {
                int64_t dPad = dF16 ? 8 : 4;
                int64_t kChunk = dK;
                while (kChunk > 8 &&
                       (dM * (kChunk + dPad) + kChunk * (dN + dPad)) * dEb >
                           spec.occupancyCliffBytes) {
                  kChunk = ((kChunk / 2) / 8) * 8;
                  if (kChunk < 8)
                    kChunk = 8;
                }
                int64_t abB = (dM * (kChunk + dPad) + kChunk * (dN + dPad)) * dEb;
                if (abB > spec.hardSramBytes)
                  abB = (dM * kChunk + kChunk * dN) * dEb;
                int64_t cBounceB = dM * (dN + 4) * 4;
                int64_t needB = std::max(abB, std::min(cBounceB, spec.occupancyCliffBytes));
                if (needB <= spec.hardSramBytes)
                  maxPoolBytes = std::max(maxPoolBytes, needB);
              } else {
                int64_t coopB = std::min<int64_t>(
                    (dM * dK + dK * dN) * dEb, spec.occupancyCliffBytes);
                maxPoolBytes = std::max(maxPoolBytes, coopB);
              }
            }
            sramBytes = ((maxPoolBytes + 15) / 16) * 16;
            padElems = isF16 ? 8 : 4;
          }
        }
        if (sramBytes == 0) {
          int64_t eb = isF16 ? 2 : 4;
          padElems = isF16 ? 8 : 4;
          int64_t sgTileB = (tm * 8) * (tn * 8 + 4) * accBytes;
          int64_t tailB = hasTail ? (tm * 8) * bn * 4 : 0;
          auto calcSram = [&](int64_t stg, int64_t pad) -> int64_t {
            int64_t abBytes = stg * (bm * (bk + pad) + bk * (bn + pad)) * eb;
            return std::max({abBytes, sgTileB, tailB});
          };

          int64_t smem2 = calcSram(2, padElems);
          bool wantDb = hasExplicitDb
                            ? (explicitDb && smem2 <= spec.hardSramBytes)
                            : (bk <= 16 && smem2 <= kAutoDbLimit);
          stages = wantDb ? 2 : 1;
          sramBytes = calcSram(stages, padElems);
          if (sramBytes > spec.hardSramBytes && stages == 2) {
            stages = 1;
            sramBytes = calcSram(1, padElems);
          }
          if (sramBytes > spec.hardSramBytes) {
            padElems = 0;
            sramBytes = calcSram(1, 0);
          }
        }
      }

      StringRef dtypeKey = isF16 ? "f16_f32" : "f32_f32";
      auto atomOpt = selectMmaAtom(spec.name, dtypeKey);
      StringRef atomId = atomOpt ? atomOpt->atomId
                                 : (isF16 ? StringRef("m1_sgmm_f16_8x8x8")
                                          : StringRef("m1_sgmm_f32_8x8x8"));

      SmallVector<NamedAttribute, 12> entries;
      entries.push_back(
          builder.getNamedAttr("atom_id", builder.getStringAttr(atomId)));
      entries.push_back(
          builder.getNamedAttr("bm", builder.getI64IntegerAttr(bm)));
      entries.push_back(
          builder.getNamedAttr("bn", builder.getI64IntegerAttr(bn)));
      entries.push_back(
          builder.getNamedAttr("bk", builder.getI64IntegerAttr(bk)));
      entries.push_back(builder.getNamedAttr("num_simdgroups",
                                             builder.getI64IntegerAttr(numSg)));
      entries.push_back(builder.getNamedAttr(
          "pad_elems", builder.getI64IntegerAttr(padElems)));
      entries.push_back(
          builder.getNamedAttr("stages", builder.getI64IntegerAttr(stages)));
      entries.push_back(builder.getNamedAttr(
          "sram_bytes", builder.getI64IntegerAttr(sramBytes)));
      entries.push_back(builder.getNamedAttr(
          "swizzle_w", builder.getI64IntegerAttr(swizzleW)));
      entries.push_back(
          builder.getNamedAttr("split_k", builder.getI64IntegerAttr(splitK)));
      entries.push_back(builder.getNamedAttr(
          "structure_kind", builder.getStringAttr(structureKind)));
      entries.push_back(builder.getNamedAttr(
          "diag_offset", builder.getI64IntegerAttr(diagOffset)));

      funcOp->setAttr("kalgebra.schedule", builder.getDictionaryAttr(entries));
    });
  }
};

} // namespace

std::unique_ptr<Pass> mlir::tenon::createM1MatmulSchedulePass() {
  return std::make_unique<M1MatmulSchedulePass>();
}

std::unique_ptr<Pass>
mlir::tenon::createM1MatmulSchedulePass(llvm::StringRef target) {
  return std::make_unique<M1MatmulSchedulePass>(target);
}
