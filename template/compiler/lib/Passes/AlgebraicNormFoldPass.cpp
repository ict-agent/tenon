#include "tenon-mlir/Passes/Passes.h"
#include "tenon-mlir/Dialects/TenonHL/TenonHLDialect.h"
#include "tenon-mlir/Dialects/TenonHL/TenonHLOps.h"
#include "tenon-mlir/Target/TargetSpec.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

using namespace mlir;
using namespace mlir::tenon;
using namespace mlir::tenon::hl;

namespace {

static int64_t selectPreferredTgThreads(const TargetSpec &spec) {
  int64_t simd = std::max<int64_t>(spec.collectiveWidth, 32);
  int64_t tg = simd * 8;
  return std::clamp<int64_t>(tg, simd, 256);
}

static void foldFuncEpilogueAttr(func::FuncOp funcOp, OpBuilder &builder) {
  auto epiAttr = funcOp->getAttrOfType<ArrayAttr>("tenon.epilogue");
  if (!epiAttr || epiAttr.empty())
    return;

  struct Step {
    std::string op;
    double p0 = 0.0;
    double p1 = 0.0;
    int64_t argIdx = -1;
  };
  std::vector<Step> steps;
  steps.reserve(epiAttr.size());
  for (Attribute a : epiAttr) {
    auto d = mlir::dyn_cast<DictionaryAttr>(a);
    if (!d)
      return;
    Step s;
    if (auto opA = d.getAs<StringAttr>("op"))
      s.op = opA.getValue().str();
    if (auto p0A = d.getAs<FloatAttr>("param0"))
      s.p0 = p0A.getValueAsDouble();
    if (auto p1A = d.getAs<FloatAttr>("param1"))
      s.p1 = p1A.getValueAsDouble();
    if (auto aiA = d.getAs<IntegerAttr>("arg_idx"))
      s.argIdx = aiA.getInt();
    steps.push_back(std::move(s));
  }

  bool anyChanged = false;
  for (int iter = 0; iter < 4; ++iter) {
    bool changed = false;
    std::vector<Step> out;
    out.reserve(steps.size());
    for (Step cur : steps) {
      if (cur.op == "sub_const" && std::isfinite(cur.p0)) {
        cur.op = "add_const";
        cur.p0 = -cur.p0;
        changed = true;
      } else if (cur.op == "div_const" && cur.p0 != 0.0 &&
                 std::isfinite(1.0 / cur.p0)) {
        cur.op = "mul_const";
        cur.p0 = 1.0 / cur.p0;
        changed = true;
      }
      if ((cur.op == "add_const" && cur.p0 == 0.0) ||
          (cur.op == "mul_const" && cur.p0 == 1.0)) {
        changed = true;
        continue;
      }
      if (!out.empty()) {
        Step &prev = out.back();
        if (prev.op == "add_const" && cur.op == "add_const") {
          prev.p0 += cur.p0;
          if (prev.p0 == 0.0)
            out.pop_back();
          changed = true;
          continue;
        }
        if (prev.op == "mul_const" && cur.op == "mul_const") {
          prev.p0 *= cur.p0;
          if (prev.p0 == 1.0)
            out.pop_back();
          changed = true;
          continue;
        }
        if (prev.op == "relu" && cur.op == "relu") {
          changed = true;
          continue;
        }
        if (prev.op == "clamp" && cur.op == "clamp") {
          double lo = std::max(prev.p0, cur.p0);
          double hi = std::min(prev.p1, cur.p1);
          if (lo <= hi) {
            prev.p0 = lo;
            prev.p1 = hi;
            changed = true;
            continue;
          }
        }
      }
      out.push_back(std::move(cur));
    }
    if (!changed)
      break;
    steps = std::move(out);
    anyChanged = true;
  }

  if (!anyChanged)
    return;
  if (steps.empty()) {
    funcOp->removeAttr("tenon.epilogue");
    return;
  }
  SmallVector<Attribute, 8> newElems;
  newElems.reserve(steps.size());
  for (const Step &s : steps) {
    SmallVector<NamedAttribute, 4> fields = {
        builder.getNamedAttr("arg_idx", builder.getI64IntegerAttr(s.argIdx)),
        builder.getNamedAttr("op", builder.getStringAttr(s.op)),
        builder.getNamedAttr("param0", builder.getF64FloatAttr(s.p0)),
        builder.getNamedAttr("param1", builder.getF64FloatAttr(s.p1)),
    };
    newElems.push_back(builder.getDictionaryAttr(fields));
  }
  funcOp->setAttr("tenon.epilogue", builder.getArrayAttr(newElems));
}

struct AlgebraicNormFoldPass
    : public PassWrapper<AlgebraicNormFoldPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(AlgebraicNormFoldPass)

  AlgebraicNormFoldPass() = default;
  explicit AlgebraicNormFoldPass(llvm::StringRef targetName) {
    target = targetName.str();
  }
  AlgebraicNormFoldPass(const AlgebraicNormFoldPass &other)
      : PassWrapper(other) {}

  Option<std::string> target{
      *this, "target",
      llvm::cl::desc("Target architecture: amd|mi210|m1|hygon_dcu|ascend_910b3|ascend_950dt|nv_pro6000|nv_a100"),
      llvm::cl::init("m1")};

  StringRef getArgument() const final { return "tenon-algebraic-norm-fold"; }
  StringRef getDescription() const final {
    return "Schedule fused softmax/norm ops against target SRAM occupancy cliff and fold epilogue identities";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<TenonHLDialect, func::FuncDialect>();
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
    const int64_t prefTg = selectPreferredTgThreads(spec);
    const int64_t numSg = prefTg / std::max<int64_t>(spec.collectiveWidth, 1);
    OpBuilder builder(&getContext());

    module.walk([&](func::FuncOp funcOp) {
      foldFuncEpilogueAttr(funcOp, builder);

      funcOp.walk([&](Operation *op) {
        if (auto smOp = mlir::dyn_cast<OnlineSoftmaxOp>(op)) {
          int64_t sramBytes = numSg * 8; // m1_sm[nsg] + m1_sd[nsg] = 64 B
          smOp->setAttr("tenon.tg_threads", builder.getI64IntegerAttr(prefTg));
          smOp->setAttr("tenon.sram_bytes", builder.getI64IntegerAttr(sramBytes));
          funcOp->setAttr("tenon.tg_threads", builder.getI64IntegerAttr(prefTg));
          funcOp->setAttr("tenon.sram_bytes", builder.getI64IntegerAttr(sramBytes));
          funcOp->setAttr("tenon.within_occupancy_cliff",
                          builder.getBoolAttr(sramBytes <= spec.occupancyCliffBytes));
          return;
        }

        if (auto normOp = mlir::dyn_cast<WelfordNormOp>(op)) {
          StringRef kind = normOp.getKind();
          if (kind == "rms_norm") {
            // 64x64 float tile (16384 B) + partial/scale scratch (1280 B) = 17664 B
            // exceeds Apple M1's 16 KB half-occupancy cliff -> enforce 0-SRAM 32-thread register path.
            constexpr int64_t kRmsSramTileBytes = 64 * 64 * 4 + 256 * 4 + 64 * 4;
            bool useSram = (spec.name != "m1") &&
                           (kRmsSramTileBytes <= spec.occupancyCliffBytes);
            int64_t tgThreads = useSram ? prefTg : std::max<int64_t>(spec.collectiveWidth, 32);
            int64_t sramBytes = useSram ? kRmsSramTileBytes : 0;
            normOp->setAttr("tenon.rms_use_sram", builder.getBoolAttr(useSram));
            normOp->setAttr("tenon.tg_threads", builder.getI64IntegerAttr(tgThreads));
            normOp->setAttr("tenon.sram_bytes", builder.getI64IntegerAttr(sramBytes));
            funcOp->setAttr("tenon.rms_use_sram", builder.getBoolAttr(useSram));
            funcOp->setAttr("tenon.tg_threads", builder.getI64IntegerAttr(tgThreads));
            funcOp->setAttr("tenon.sram_bytes", builder.getI64IntegerAttr(sramBytes));
            funcOp->setAttr("tenon.within_occupancy_cliff",
                            builder.getBoolAttr(sramBytes <= spec.occupancyCliffBytes));
            return;
          }

          int64_t sramBytes = numSg * 4; // 32 B for sum scratch
          if (kind == "instance_norm" ||
              ((kind == "batch_norm" || kind == "group_norm" ||
                kind == "layer_norm") &&
               normOp.getStage() == 1)) {
            sramBytes = numSg * 12; // 96 B for Welford {n, mean, m2}[nsg]
          } else if ((kind == "batch_norm" || kind == "group_norm" ||
                      kind == "layer_norm") &&
                     normOp.getStage() == 2) {
            sramBytes = 0; // SIMD-only partial merge, 0 B SRAM
          }
          normOp->setAttr("tenon.tg_threads", builder.getI64IntegerAttr(prefTg));
          normOp->setAttr("tenon.sram_bytes", builder.getI64IntegerAttr(sramBytes));
          funcOp->setAttr("tenon.tg_threads", builder.getI64IntegerAttr(prefTg));
          funcOp->setAttr("tenon.sram_bytes", builder.getI64IntegerAttr(sramBytes));
          funcOp->setAttr("tenon.within_occupancy_cliff",
                          builder.getBoolAttr(sramBytes <= spec.occupancyCliffBytes));
          return;
        }

        if (auto lossOp = mlir::dyn_cast<FusedLossOp>(op)) {
          StringRef kind = lossOp.getKind();
          int64_t sramBytes = numSg * 4;
          if (lossOp.getStage() == 1 && kind == "cross_entropy")
            sramBytes = numSg * 8;
          else if (lossOp.getStage() == 1 &&
                   (kind == "triplet_margin" || kind == "triplet"))
            sramBytes = numSg * 16;
          lossOp->setAttr("tenon.tg_threads", builder.getI64IntegerAttr(prefTg));
          lossOp->setAttr("tenon.sram_bytes", builder.getI64IntegerAttr(sramBytes));
          funcOp->setAttr("tenon.tg_threads", builder.getI64IntegerAttr(prefTg));
          funcOp->setAttr("tenon.sram_bytes", builder.getI64IntegerAttr(sramBytes));
          funcOp->setAttr("tenon.within_occupancy_cliff",
                          builder.getBoolAttr(sramBytes <= spec.occupancyCliffBytes));
        }
      });
    });
  }
};

} // namespace

std::unique_ptr<Pass> mlir::tenon::createAlgebraicNormFoldPass() {
  return std::make_unique<AlgebraicNormFoldPass>();
}

std::unique_ptr<Pass>
mlir::tenon::createAlgebraicNormFoldPass(llvm::StringRef target) {
  return std::make_unique<AlgebraicNormFoldPass>(target);
}
