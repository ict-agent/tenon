#include "tenon-mlir/Passes/Passes.h"
#include "tenon-mlir/Passes/ContiguityAnalysis.h"
#include "tenon-mlir/Dialects/TenonHL/TenonHLDialect.h"
#include "tenon-mlir/Dialects/TenonHL/TenonHLOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"

#include <algorithm>

using namespace mlir;
using namespace mlir::tenon;
using namespace mlir::tenon::hl;

namespace {

static int64_t selectVecWidth(func::FuncOp funcOp, Value base, Value offset,
                              int64_t maxAllowedWidth, bool hasHint,
                              int64_t hintVal) {
  if (maxAllowedWidth <= 1)
    return 1;

  auto memrefTy = mlir::dyn_cast<MemRefType>(base.getType());
  if (!memrefTy)
    return 1;
  Type elemTy = memrefTy.getElementType();
  if (!elemTy.isF32() && !elemTy.isF16())
    return 1;

  auto contig = analyzeContiguous1DOffset(offset);
  if (!contig)
    return 1;

  int64_t alignBytes = getBaseAlignmentBytes(funcOp, base);
  for (int64_t w : {int64_t{4}, int64_t{2}}) {
    if (w > maxAllowedWidth)
      continue;
    if (contig->blockSize < w || (contig->blockSize % w) != 0)
      continue;
    if ((contig->arangeStart % w) != 0)
      continue;

    int64_t requiredBytes = requiredVecAlignBytes(elemTy, w);
    if (requiredBytes <= 0 || alignBytes < requiredBytes)
      continue;

    if (!isContigStaticallyAligned(*contig, w) && !(hasHint && hintVal >= w))
      continue;

    return w;
  }
  return 1;
}

struct ContiguityVec4Pass
    : public PassWrapper<ContiguityVec4Pass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ContiguityVec4Pass)

  ContiguityVec4Pass() = default;
  ContiguityVec4Pass(const ContiguityVec4Pass &other) : PassWrapper(other) {}

  StringRef getArgument() const final { return "tenon-contiguity-vec4"; }
  StringRef getDescription() const final {
    return "Analyze 1D contiguous tenon_hl.load/store offsets and annotate vec2/vec4 widths";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<TenonHLDialect, func::FuncDialect, arith::ArithDialect,
                    memref::MemRefDialect, scf::SCFDialect>();
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    OpBuilder builder(&getContext());

    module.walk([&](func::FuncOp funcOp) {
      auto kernelAttr = funcOp->getAttrOfType<BoolAttr>("tenon.kernel");
      if (!kernelAttr || !kernelAttr.getValue())
        return;

      bool hasHint = false;
      int64_t hintVal = 0;
      int64_t maxAllowedWidth = 4;
      if (auto hintAttr =
              funcOp->getAttrOfType<IntegerAttr>("tenon.vec_width_hint")) {
        hasHint = true;
        hintVal = hintAttr.getInt();
        if (hintVal <= 1)
          maxAllowedWidth = 1;
        else if (hintVal == 2)
          maxAllowedWidth = 2;
        else
          maxAllowedWidth = 4;
      }

      bool sawTensorMemOp = false;
      int64_t funcVecWidth = 4;

      funcOp.walk([&](Operation *op) {
        if (auto loadOp = mlir::dyn_cast<LoadOp>(op)) {
          int64_t w = selectVecWidth(funcOp, loadOp.getBase(),
                                     loadOp.getOffset(), maxAllowedWidth,
                                     hasHint, hintVal);
          loadOp.setVecWidth(w);
          if (mlir::isa<TensorType>(loadOp.getOffset().getType())) {
            sawTensorMemOp = true;
            funcVecWidth = std::min(funcVecWidth, w);
          }
        } else if (auto storeOp = mlir::dyn_cast<StoreOp>(op)) {
          int64_t w = selectVecWidth(funcOp, storeOp.getBase(),
                                     storeOp.getOffset(), maxAllowedWidth,
                                     hasHint, hintVal);
          storeOp.setVecWidth(w);
          if (mlir::isa<TensorType>(storeOp.getOffset().getType())) {
            sawTensorMemOp = true;
            funcVecWidth = std::min(funcVecWidth, w);
          }
        }
      });

      int64_t finalWidth = sawTensorMemOp ? funcVecWidth : 1;
      funcOp->setAttr("tenon.vec_width", builder.getI64IntegerAttr(finalWidth));
    });
  }
};

} // namespace

std::unique_ptr<Pass> mlir::tenon::createContiguityVec4Pass() {
  return std::make_unique<ContiguityVec4Pass>();
}
