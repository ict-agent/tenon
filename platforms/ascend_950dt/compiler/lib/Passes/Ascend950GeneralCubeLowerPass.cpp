#include "tenon-ascend950/Ascend950Passes.h"
#include "tenon-mlir/Dialects/KAlgebra/KAlgebraDialect.h"
#include "tenon-mlir/Dialects/KAlgebra/KAlgebraOps.h"
#include "tenon-mlir/Dialects/TenonHL/TenonHLDialect.h"
#include "tenon-mlir/Dialects/TenonHL/TenonHLOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"

using namespace mlir;
using namespace mlir::tenon::hl;
using namespace mlir::tenon::kalgebra;
using namespace mlir::tenon::ascend950;

namespace {
struct AtomMeta { const char *id, *cTy, *accTy; };
AtomMeta atomMetaFor(StringRef dtype) {
  if (dtype == "f16_f32") return {"ascend950dt_cube_f16_16x16x16", "half", "float"};
  if (dtype == "f32_f32") return {"ascend950dt_cube_f32_16x8x16", "float", "float"};
  if (dtype == "i8_i32") return {"ascend950dt_cube_i8_16x32x16", "int8_t", "int32_t"};
  if (dtype == "fp8_e4m3_f32") return {"ascend950dt_cube_fp8e4m3_16x32x16", "fp8_e4m3fn_t", "float"};
  if (dtype == "fp8_e5m2_f32") return {"ascend950dt_cube_fp8e5m2_16x32x16", "fp8_e5m2_t", "float"};
  if (dtype == "mxfp8_e4m3_f32") return {"ascend950dt_cube_mxfp8e4m3_16x32x16", "fp8_e4m3fn_t", "float"};
  if (dtype == "mxfp8_e5m2_f32") return {"ascend950dt_cube_mxfp8e5m2_16x32x16", "fp8_e5m2_t", "float"};
  if (dtype == "mxfp4_e2m1_f32") return {"ascend950dt_cube_mxfp4e2m1_16x64x16", "fp4x2_e2m1_t", "float"};
  return {"ascend950dt_cube_bf16_16x16x16", "bfloat16_t", "float"};
}

struct Ascend950GeneralCubeLowerPass : public PassWrapper<Ascend950GeneralCubeLowerPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Ascend950GeneralCubeLowerPass)
  StringRef getArgument() const final { return "tenon-ascend950-general-cube-lower"; }
  StringRef getDescription() const final { return "Materialize KAlgebra dav-3510 Cube mma_atom & pipe_sync from region_plan"; }
  void getDependentDialects(DialectRegistry &r) const override { r.insert<TenonHLDialect, KAlgebraDialect, func::FuncDialect>(); }

  void runOnOperation() override {
    OpBuilder b(&getContext());
    auto gI = [](DictionaryAttr d, StringRef k, int64_t def) { auto a = d ? d.getAs<IntegerAttr>(k) : IntegerAttr(); return a ? a.getInt() : def; };
    for (auto fn : getOperation().getOps<func::FuncOp>()) {
      if (fn.empty()) continue;
      auto rplan = fn->getAttrOfType<DictionaryAttr>("ascend950.region_plan"), sram = fn->getAttrOfType<DictionaryAttr>("ascend950.sram_plan");
      if (!rplan || !sram) continue;
      auto skelAttr = rplan.getAs<StringAttr>("skeleton");
      if (!skelAttr || skelAttr.getValue() == "PureVector") continue;

      int64_t bm = gI(sram, "bm", 64), bn = gI(sram, "bn", 64), bk = gI(sram, "bk", 64);
      int64_t l1B = gI(sram, "l1_bytes", 0), l1S = gI(sram, "l1_stages", 1);
      int64_t l0aB = gI(sram, "l0a_bytes", 0), l0bB = gI(sram, "l0b_bytes", 0), l0cB = gI(sram, "l0c_bytes", 0);
      auto dtAttr = rplan.getAs<StringAttr>("dtype");
      StringRef dtype = dtAttr ? dtAttr.getValue() : "bf16_f32";
      AtomMeta am = atomMetaFor(dtype);

      SmallVector<TileMatmulOp> tms; fn.walk([&](TileMatmulOp tm) { tms.push_back(tm); });
      for (TileMatmulOp tm : tms) {
        b.setInsertionPoint(tm);
        b.create<PipeSyncOp>(tm.getLoc(), "ascend_950dt", "set_wait_flag_ffts", 0u, 1u, 0u);
        auto mma = b.create<MmaAtomOp>(tm.getLoc(), tm.getResult().getType(), tm.getA(), tm.getB(), tm.getC(),
                                       "ascend_950dt", am.id, static_cast<uint64_t>(bm), static_cast<uint64_t>(bn),
                                       static_cast<uint64_t>(bk), static_cast<uint64_t>(l1S));
        b.create<PipeSyncOp>(tm.getLoc(), "ascend_950dt", "set_wait_flag_ffts", 2u, 3u, 1u);
        tm.replaceAllUsesWith(mma.getResult()); tm.erase();
      }

      std::string branch = skelAttr.getValue().str() + "_" + dtype.str() + (l1S == 2 ? "_l1db" : "_l1sb");
      fn->setAttr("ascend950.cube_plan", b.getDictionaryAttr({
          b.getNamedAttr("skeleton", skelAttr), b.getNamedAttr("atom_id", b.getStringAttr(am.id)),
          b.getNamedAttr("dtype", b.getStringAttr(dtype)), b.getNamedAttr("c_type", b.getStringAttr(am.cTy)),
          b.getNamedAttr("acc_type", b.getStringAttr(am.accTy)), b.getNamedAttr("bm", b.getI64IntegerAttr(bm)),
          b.getNamedAttr("bn", b.getI64IntegerAttr(bn)), b.getNamedAttr("bk", b.getI64IntegerAttr(bk)),
          b.getNamedAttr("l1_bytes", b.getI64IntegerAttr(l1B)), b.getNamedAttr("l1_stages", b.getI64IntegerAttr(l1S)),
          b.getNamedAttr("l0a_bytes", b.getI64IntegerAttr(l0aB)), b.getNamedAttr("l0b_bytes", b.getI64IntegerAttr(l0bB)),
          b.getNamedAttr("l0c_bytes", b.getI64IntegerAttr(l0cB)), b.getNamedAttr("decision_branch", b.getStringAttr(branch)),
          b.getNamedAttr("reason", b.getStringAttr("materialized dav-3510 KAlgebra Cube/Mix plan")),
      }));
    }
  }
};
} // namespace

namespace mlir::tenon::ascend950 {
std::unique_ptr<mlir::Pass> createAscend950GeneralCubeLowerPass() { return std::make_unique<Ascend950GeneralCubeLowerPass>(); }
void registerAscend950Passes() {
  mlir::registerPass([]() { return createAscend950RegionPartitionPass(); });
  mlir::registerPass([]() { return createAscend950L2TileAndSchedulePass(); });
  mlir::registerPass([]() { return createAscend950UbCapacityPass(); });
  mlir::registerPass([]() { return createAscend950GeneralVectorLowerPass(); });
  mlir::registerPass([]() { return createAscend950GeneralCubeLowerPass(); });
  mlir::registerPass([]() { return createAscend950ScheduleVerifierPass(); });
}
} // namespace mlir::tenon::ascend950
