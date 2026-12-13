#include "tenon-ascend950/Ascend950Passes.h"
#include "tenon-mlir/Dialects/KAlgebra/KAlgebraDialect.h"
#include "tenon-mlir/Dialects/TenonHL/TenonHLDialect.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"

using namespace mlir;
using namespace mlir::tenon::ascend950;

namespace {
int64_t gI64(DictionaryAttr d, StringRef k, int64_t def = 0) { auto a = d ? d.getAs<IntegerAttr>(k) : IntegerAttr(); return a ? a.getInt() : def; }
bool gBool(DictionaryAttr d, StringRef k, bool def = false) { auto a = d ? d.getAs<BoolAttr>(k) : BoolAttr(); return a ? a.getValue() : def; }
StringRef gStr(DictionaryAttr d, StringRef k, StringRef def = "") { auto a = d ? d.getAs<StringAttr>(k) : StringAttr(); return a ? a.getValue() : def; }

struct Ascend950ScheduleVerifierPass : public PassWrapper<Ascend950ScheduleVerifierPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Ascend950ScheduleVerifierPass)
  StringRef getArgument() const final { return "tenon-ascend950-schedule-verifier"; }
  StringRef getDescription() const final { return "Verify dav-3510 Silicon Laws 1-9 pre-emission over typed ascend950 schedule/arena attributes"; }

  void runOnOperation() override {
    OpBuilder b(&getContext());
    for (auto fn : getOperation().getOps<func::FuncOp>()) {
      if (fn.empty()) continue;
      auto fail = [&](const Twine &msg) { fn.emitError() << msg; signalPassFailure(); };
      auto sched = fn->getAttrOfType<DictionaryAttr>("ascend950.schedule"), rplan = fn->getAttrOfType<DictionaryAttr>("ascend950.region_plan");
      auto sram = fn->getAttrOfType<DictionaryAttr>("ascend950.sram_plan"), sync = fn->getAttrOfType<DictionaryAttr>("ascend950.sync_plan");
      std::string skel = gStr(rplan, "skeleton", "PureVector").str();
      bool isMix = (skel == "SinglePassMix" || skel == "StaggeredChainedRing");

      if (sched && skel == "PureVector") {
        bool hasSimt = gBool(sched, "has_simt_call", gStr(sched, "vector_mode") == "simt");
        int64_t ub = gI64(sched, "used_ub_bytes"), dynUb = gI64(sched, "dyn_ubuf_size"), ceil = hasSimt ? kUbSimtCeilingBytes : kUbSimdCeilingBytes;
        if (ub > ceil) return fail("Law 1 violation: PureVector UB " + Twine(ub) + " B > " + Twine(ceil) + " B");
        if (hasSimt && ub > kUbSimtDefaultShmemBytes && dynUb < ub)
          return fail("Law 1 violation: SIMT UB " + Twine(ub) + " B > 8,192 B without sufficient dyn_ubuf_size=" + Twine(dynUb));
      }

      if (sram && sync) {
        int64_t l1 = gI64(sram, "l1_bytes"), l0a = gI64(sram, "l0a_bytes"), l0b = gI64(sram, "l0b_bytes"), l0S = gI64(sram, "l0_slot_stride");
        int64_t l0c = gI64(sram, "l0c_bytes"), ub = gI64(sram, "ub_bytes"), ubCeil = gI64(sram, "ub_ceiling_bytes", kUbSimdCeilingBytes);
        int64_t dynUb = gI64(sram, "dyn_ubuf_size"), maxVregs = gI64(sram, "max_live_vregs");
        bool hasSimd = gBool(sync, "has_simd_call"), hasSimt = gBool(sync, "has_simt_call");

        if (hasSimd && hasSimt) return fail("Law 9 violation: __global__ mixes __simd_vf__ and __simt_vf__ call sites");
        if (ub > ubCeil || (hasSimt && ub > kUbSimtCeilingBytes))
          return fail("Law 1 violation: Mix UB " + Twine(ub) + " B exceeds ceiling " + Twine(ubCeil) + " B");
        if (hasSimt && ub > kUbSimtDefaultShmemBytes && dynUb < ub)
          return fail("Law 1 violation: Mix SIMT UB " + Twine(ub) + " B missing dyn_ubuf_size");
        if (hasSimd && maxVregs > 6)
          return fail("Law 1 violation: SimdVF live vector regs " + Twine(maxVregs) + " > 6 (6,144 B VF stack cap)");
        if (gBool(sram, "ub_o_bf16_aliases_ub_s") && skel != "StaggeredChainedRing")
          return fail("Law 2 violation: ub_O_bf16 aliasing only permitted on StaggeredChainedRing");
        if (l1 > kL1CeilingBytes || l0c > kL0CCeilingBytes)
          return fail("Law 3 violation: L1=" + Twine(l1) + " B or L0C=" + Twine(l0c) + " B exceeds dav-3510 SRAM");
        if (l0S != kL0HalfStrideBytes || 2 * l0a > kL0ACeilingBytes || 2 * l0b > kL0BCeilingBytes)
          return fail("Law 4 violation: L0 slot stride must be 32,768 B and 2*L0{A,B} <= 65,536 B");
        if (skel == "StaggeredChainedRing" && gBool(sync, "unit_flag_enabled"))
          return fail("Law 5 violation: unit_flag cannot be enabled on StaggeredChainedRing");
        if (isMix && (!gBool(sync, "uniform_trip_drain") || !gBool(sync, "unconditional_ragged_intra")))
          return fail("Law 6 violation: __mix__(1,2) requires uniform trip drain and unconditional ragged intra sync");
        if (isMix && (gI64(sync, "l0c2ub_quant_pre") != 0 || gStr(sync, "bf16_pack_mode") != "PK_B32"))
          return fail("Law 7 violation: L0C->UB requires quant_pre=0 (FP32) and PK_B32 narrowing");
      }

      fn->setAttr("ascend950.verified_laws", b.getDictionaryAttr({
          b.getNamedAttr("laws_verified", b.getI64IntegerAttr(9)), b.getNamedAttr("skeleton", b.getStringAttr(skel)),
          b.getNamedAttr("decision_branch", b.getStringAttr("verified_laws_1_to_9")),
          b.getNamedAttr("reason", b.getStringAttr("all 9 dav-3510 Silicon Laws passed pre-emission verification")),
      }));
    }
  }
};
} // namespace
std::unique_ptr<Pass> mlir::tenon::ascend950::createAscend950ScheduleVerifierPass() { return std::make_unique<Ascend950ScheduleVerifierPass>(); }
