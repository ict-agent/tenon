#include "tenon-ascend950/Ascend950Passes.h"
#include "tenon-mlir/Dialects/KAlgebra/KAlgebraDialect.h"
#include "tenon-mlir/Dialects/KAlgebra/KAlgebraOps.h"
#include "tenon-mlir/Dialects/TenonHL/TenonHLDialect.h"
#include "tenon-mlir/Dialects/TenonHL/TenonHLOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"

#include <algorithm>
#include <string>

using namespace mlir;
using namespace mlir::tenon::hl;
using namespace mlir::tenon::kalgebra;
using namespace mlir::tenon::ascend950;

namespace {

int64_t aI64(DictionaryAttr d, StringRef k, int64_t def = 0) { return (d && d.getAs<IntegerAttr>(k)) ? d.getAs<IntegerAttr>(k).getInt() : def; }
double aF64(DictionaryAttr d, StringRef k, double def = 0.0) {
  if (!d) return def;
  if (auto f = d.getAs<FloatAttr>(k)) return f.getValueAsDouble();
  return d.getAs<IntegerAttr>(k) ? static_cast<double>(d.getAs<IntegerAttr>(k).getInt()) : def;
}
bool aBool(DictionaryAttr d, StringRef k, bool def = false) {
  if (!d) return def;
  if (auto b = d.getAs<BoolAttr>(k)) return b.getValue();
  return d.getAs<IntegerAttr>(k) ? (d.getAs<IntegerAttr>(k).getInt() != 0) : def;
}
StringRef aStr(DictionaryAttr d, StringRef k, StringRef def = "") { return (d && d.getAs<StringAttr>(k)) ? d.getAs<StringAttr>(k).getValue() : def; }
void setNamed(SmallVectorImpl<NamedAttribute> &v, NamedAttribute na) {
  for (auto &it : v) if (it.getName() == na.getName()) { it = na; return; }
  v.push_back(na);
}

struct Ascend950LayoutLatticePass : public PassWrapper<Ascend950LayoutLatticePass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Ascend950LayoutLatticePass)
  Ascend950LayoutLatticePass() = default;
  explicit Ascend950LayoutLatticePass(bool disNz) { disableNzBridge = disNz; }
  Ascend950LayoutLatticePass(const Ascend950LayoutLatticePass &o) : PassWrapper(o) {}

  Option<bool> disableNzBridge{*this, "disable-nz-bridge",
      llvm::cl::desc("Force enable_nz2nd=true fallback on attention rings"), llvm::cl::init(false)};

  StringRef getArgument() const final { return "tenon-ascend950-layout-lattice"; }
  StringRef getDescription() const final { return "Forward/backward {ND, NZ16, Any} layout lattice & Proof-7 attention planner"; }

  void runOnOperation() override {
    OpBuilder b(&getContext());
    for (auto fn : getOperation().getOps<func::FuncOp>()) {
      if (fn.empty()) continue;
      auto rplan = fn->getAttrOfType<DictionaryAttr>("ascend950.region_plan");
      auto cexpr = fn->getAttrOfType<DictionaryAttr>("tenon.constexprs");
      auto smod = fn->getAttrOfType<DictionaryAttr>("tenon.score_mod");
      StringRef skel = aStr(rplan, "skeleton", "PureVector");
      SmallVector<Type, 8> memTys;
      for (Type t : fn.getArgumentTypes()) if (auto mr = dyn_cast<MemRefType>(t)) memTys.push_back(mr.getElementType());

      if (skel == "StaggeredChainedRing" && !aBool(rplan, "grouped_offsets")) {
        auto sram = fn->getAttrOfType<DictionaryAttr>("ascend950.sram_plan");
        StringRef dtype = aStr(rplan, "dtype", "bf16_f32");
        int64_t d = aI64(cexpr, "HEAD_DIM", aI64(sram, "bk", 128)), gqa = std::max<int64_t>(1, aI64(cexpr, "GQA_GROUP", 1));
        int64_t csrBlk = aI64(cexpr, "BN", 64), win = aI64(cexpr, "WINDOW_SIZE", aI64(smod, "window_size", 0));
        double cap = aF64(cexpr, "SOFTCAP", aF64(smod, "softcap", 0.0));
        bool hasScoreMod = aBool(rplan, "has_score_mod"), hasCsr = aBool(rplan, "has_csr_indirect");
        bool isCausal = aBool(rplan, "is_causal") || aBool(cexpr, "IS_CAUSAL", false);
        bool proof7 = !disableNzBridge && (dtype == "bf16_f32" || dtype == "f16_f32") && (d == 64 || d == 128);

        std::string kind = "nd_fallback";
        int64_t bq = 64, bkv = 64, kSub = 64, l1B = 196608, l0cB = 262144, ubB = 139264;
        int64_t loopDots = 0;
        fn.walk([&](scf::ForOp lp) {
          int64_t c = 0;
          lp.getBody()->walk([&](Operation *op) {
            if (isa<DotOp, TileMatmulOp>(op)) ++c;
          });
          if (c > loopDots) loopDots = c;
        });
        bool hasLse = false;
        if (proof7 && !hasCsr && !hasScoreMod && loopDots == 4 && memTys.size() == 8 &&
            memTys[4].isF32() && memTys[5].isF32()) {
          kind = "fa2_bwd_dkv"; bq = 128; bkv = 128; l1B = (d == 128) ? 458752 : 294912;
          l0cB = (d == 128) ? 262144 : 196608; ubB = 203520;
        } else if (proof7 && !hasCsr && !hasScoreMod && loopDots == 3 && memTys.size() == 7 &&
                   memTys[4].isF32() && memTys[5].isF32()) {
          kind = "fa2_bwd_dq"; bq = 128; bkv = 128; l1B = (d == 128) ? 327680 : 196608;
          l0cB = (d == 128) ? 196608 : 163840; ubB = 166144;
        } else if (proof7 && hasCsr && d == 128 && csrBlk == 64) {
          kind = "hybrid_nz_csr_superblock"; bq = 128; bkv = 256; l1B = 458752; ubB = 252928;
        } else if (proof7 && !hasCsr) {
          kind = hasScoreMod ? "hybrid_nz_score_mod_3in1" : "hybrid_nz_continuous_fa2";
          hasLse = (!hasScoreMod && memTys.size() == 5 && memTys[4].isF32());
          bq = 128; bkv = 256; l1B = (d == 128) ? 458752 : 294912; l0cB = (d == 128) ? 262144 : 196608; ubB = (d == 128) ? (hasLse ? 241920 : 241408) : (hasLse ? 192768 : 192256);
        }
        bool sNz = (kind != "nd_fallback");
        bool isFastAttn = (kind != "nd_fallback");
        SmallVector<NamedAttribute> rp(rplan.begin(), rplan.end());
        setNamed(rp, b.getNamedAttr("enable_nz2nd", b.getBoolAttr(!sNz)));
        setNamed(rp, b.getNamedAttr("decision_branch", b.getStringAttr(kind)));
        fn->setAttr("ascend950.region_plan", b.getDictionaryAttr(rp));
        if (sram && isFastAttn) {
          SmallVector<NamedAttribute> sp(sram.begin(), sram.end());
          for (auto kv : {std::pair{"bm", bq}, {"bn", bkv}, {"bk", d}, {"k_sub", kSub},
                          {"l1_bytes", l1B}, {"l0a_bytes", bq * kSub * 2}, {"l0b_bytes", kSub * d * 2}, {"l0c_bytes", l0cB}, {"ub_bytes", ubB}})
            setNamed(sp, b.getNamedAttr(kv.first, b.getI64IntegerAttr(kv.second)));
          fn->setAttr("ascend950.sram_plan", b.getDictionaryAttr(sp));
        }
        fn->setAttr("ascend950.layout_plan", b.getDictionaryAttr({
            b.getNamedAttr("ring_kind", b.getStringAttr(kind)), b.getNamedAttr("s_layout", b.getStringAttr(sNz ? "NZ16" : "ND")),
            b.getNamedAttr("pv_layout", b.getStringAttr("ND")), b.getNamedAttr("proof7_verified", b.getBoolAttr(sNz)),
            b.getNamedAttr("has_lse", b.getBoolAttr(hasLse)),
            b.getNamedAttr("bq", b.getI64IntegerAttr(bq)), b.getNamedAttr("bkv", b.getI64IntegerAttr(bkv)),
            b.getNamedAttr("head_dim", b.getI64IntegerAttr(d)), b.getNamedAttr("gqa_group", b.getI64IntegerAttr(gqa)),
            b.getNamedAttr("is_causal", b.getBoolAttr(isCausal)), b.getNamedAttr("has_score_mod", b.getBoolAttr(hasScoreMod)),
            b.getNamedAttr("has_csr", b.getBoolAttr(hasCsr)), b.getNamedAttr("window_size", b.getI64IntegerAttr(win)),
            b.getNamedAttr("softcap", b.getF64FloatAttr(cap)), b.getNamedAttr("dtype", b.getStringAttr(dtype)),
            b.getNamedAttr("decision_branch", b.getStringAttr(kind)),
            b.getNamedAttr("reason", b.getStringAttr(sNz ? "Proof-7 NZ16 QK^T + ND PV hybrid lattice" : (isFastAttn ? "Fused L0C-resident FA2 backward ring" : "ND fallback"))),
        }));
        continue;
      }
      if (disableNzBridge || skel != "PureVector") continue;

      auto rec = fn->getAttrOfType<StringAttr>("tenon.recurrence_kind");
      int64_t gqa = aI64(cexpr, "GQA_GROUP", 0), splits = aI64(cexpr, "NUM_SPLITS", 0), d = aI64(cexpr, "HEAD_DIM", 0);
      int64_t numPages = aI64(cexpr, "NUM_PAGES", 0), pageSize = aI64(cexpr, "PAGE_SIZE", 0);
      if (rec && rec.getValue() == "online_softmax" && numPages >= 1 && pageSize == 16 &&
          (d == 64 || d == 128) && memTys.size() == 5 &&
          (memTys[0].isBF16() || memTys[0].isF16()) &&
          (memTys[1].isBF16() || memTys[1].isF16()) &&
          (memTys[2].isBF16() || memTys[2].isF16()) &&
          memTys[3].isSignlessInteger() &&
          (memTys[4].isBF16() || memTys[4].isF16())) {
        std::string dt = memTys[0].isF16() ? "f16_f32" : "bf16_f32";
        fn->removeAttr("ascend950.schedule");
        fn->setAttr("ascend950.region_plan", b.getDictionaryAttr({
            b.getNamedAttr("skeleton", b.getStringAttr("StaggeredChainedRing")), b.getNamedAttr("dtype", b.getStringAttr(dt)),
            b.getNamedAttr("dual_dst_mode", b.getStringAttr("DUAL_DST_DISABLE")), b.getNamedAttr("enable_nz2nd", b.getBoolAttr(false)),
            b.getNamedAttr("epilogue_vector_mode", b.getStringAttr("simd")), b.getNamedAttr("decision_branch", b.getStringAttr("cube_paged_kv_decode")),
            b.getNamedAttr("reason", b.getStringAttr("Direct paged-KV M_PAD=16 Cube + 3-slot L1 KV ring")),
        }));
        fn->setAttr("ascend950.sram_plan", b.getDictionaryAttr({
            b.getNamedAttr("bm", b.getI64IntegerAttr(16)), b.getNamedAttr("bn", b.getI64IntegerAttr(512)), b.getNamedAttr("bk", b.getI64IntegerAttr(d)),
            b.getNamedAttr("k_sub", b.getI64IntegerAttr(32)), b.getNamedAttr("l1_bytes", b.getI64IntegerAttr(434176)), b.getNamedAttr("l1_stages", b.getI64IntegerAttr(3)),
            b.getNamedAttr("l0a_bytes", b.getI64IntegerAttr(1024)), b.getNamedAttr("l0b_bytes", b.getI64IntegerAttr(32768)),
            b.getNamedAttr("l0_slot_stride", b.getI64IntegerAttr(kL0HalfStrideBytes)), b.getNamedAttr("l0c_bytes", b.getI64IntegerAttr(81920)),
            b.getNamedAttr("l0c_slots", b.getI64IntegerAttr(2)), b.getNamedAttr("ub_bytes", b.getI64IntegerAttr(125952)),
            b.getNamedAttr("ub_ceiling_bytes", b.getI64IntegerAttr(kUbSimdCeilingBytes)), b.getNamedAttr("dyn_ubuf_size", b.getI64IntegerAttr(0)),
            b.getNamedAttr("ub_o_bf16_aliases_ub_s", b.getBoolAttr(false)), b.getNamedAttr("max_live_vregs", b.getI64IntegerAttr(6)),
        }));
        fn->setAttr("ascend950.sync_plan", b.getDictionaryAttr({
            b.getNamedAttr("unit_flag_enabled", b.getBoolAttr(false)), b.getNamedAttr("uniform_trip_drain", b.getBoolAttr(true)),
            b.getNamedAttr("unconditional_ragged_intra", b.getBoolAttr(true)), b.getNamedAttr("l0c2ub_quant_pre", b.getI64IntegerAttr(0)),
            b.getNamedAttr("bf16_pack_mode", b.getStringAttr("PK_B32")), b.getNamedAttr("has_simd_call", b.getBoolAttr(true)), b.getNamedAttr("has_simt_call", b.getBoolAttr(false)),
        }));
        fn->setAttr("ascend950.layout_plan", b.getDictionaryAttr({
            b.getNamedAttr("ring_kind", b.getStringAttr("cube_paged_kv_decode")), b.getNamedAttr("s_layout", b.getStringAttr("NZ16")),
            b.getNamedAttr("pv_layout", b.getStringAttr("ND")), b.getNamedAttr("bq", b.getI64IntegerAttr(16)), b.getNamedAttr("bkv", b.getI64IntegerAttr(512)),
            b.getNamedAttr("head_dim", b.getI64IntegerAttr(d)), b.getNamedAttr("num_pages", b.getI64IntegerAttr(numPages)),
            b.getNamedAttr("page_size", b.getI64IntegerAttr(pageSize)), b.getNamedAttr("dtype", b.getStringAttr(dt)),
            b.getNamedAttr("decision_branch", b.getStringAttr("cube_paged_kv_decode")),
            b.getNamedAttr("reason", b.getStringAttr("promoted paged-KV decode to single-dispatch M_PAD=16 Cube + direct paged L1 DMA")),
        }));
        continue;
      }
      if (rec && rec.getValue() == "online_softmax" && gqa >= 1 && gqa <= 16 && splits == 0 && numPages == 0 &&
          (!cexpr || !cexpr.contains("BM")) && (d == 64 || d == 128) && memTys.size() == 4 &&
          (memTys[0].isBF16() || memTys[0].isF16()) &&
          (memTys[1].isBF16() || memTys[1].isF16()) &&
          (memTys[2].isBF16() || memTys[2].isF16()) &&
          (memTys[3].isBF16() || memTys[3].isF16())) {
        std::string dt = memTys[0].isF16() ? "f16_f32" : "bf16_f32";
        fn->removeAttr("ascend950.schedule");
        fn->setAttr("ascend950.region_plan", b.getDictionaryAttr({
            b.getNamedAttr("skeleton", b.getStringAttr("StaggeredChainedRing")), b.getNamedAttr("dtype", b.getStringAttr(dt)),
            b.getNamedAttr("dual_dst_mode", b.getStringAttr("DUAL_DST_DISABLE")), b.getNamedAttr("enable_nz2nd", b.getBoolAttr(false)),
            b.getNamedAttr("epilogue_vector_mode", b.getStringAttr("simd")), b.getNamedAttr("decision_branch", b.getStringAttr("cube_gqa_decode_direct")),
            b.getNamedAttr("reason", b.getStringAttr("Single-dispatch direct GQA decode M_PAD=16 Cube + 3-slot L1 KV ring")),
        }));
        fn->setAttr("ascend950.sram_plan", b.getDictionaryAttr({
            b.getNamedAttr("bm", b.getI64IntegerAttr(16)), b.getNamedAttr("bn", b.getI64IntegerAttr(512)), b.getNamedAttr("bk", b.getI64IntegerAttr(d)),
            b.getNamedAttr("k_sub", b.getI64IntegerAttr(32)), b.getNamedAttr("l1_bytes", b.getI64IntegerAttr(434176)), b.getNamedAttr("l1_stages", b.getI64IntegerAttr(3)),
            b.getNamedAttr("l0a_bytes", b.getI64IntegerAttr(1024)), b.getNamedAttr("l0b_bytes", b.getI64IntegerAttr(32768)),
            b.getNamedAttr("l0_slot_stride", b.getI64IntegerAttr(kL0HalfStrideBytes)), b.getNamedAttr("l0c_bytes", b.getI64IntegerAttr(81920)),
            b.getNamedAttr("l0c_slots", b.getI64IntegerAttr(2)), b.getNamedAttr("ub_bytes", b.getI64IntegerAttr(129280)),
            b.getNamedAttr("ub_ceiling_bytes", b.getI64IntegerAttr(kUbSimdCeilingBytes)), b.getNamedAttr("dyn_ubuf_size", b.getI64IntegerAttr(0)),
            b.getNamedAttr("ub_o_bf16_aliases_ub_s", b.getBoolAttr(false)), b.getNamedAttr("max_live_vregs", b.getI64IntegerAttr(6)),
        }));
        fn->setAttr("ascend950.sync_plan", b.getDictionaryAttr({
            b.getNamedAttr("unit_flag_enabled", b.getBoolAttr(false)), b.getNamedAttr("uniform_trip_drain", b.getBoolAttr(true)),
            b.getNamedAttr("unconditional_ragged_intra", b.getBoolAttr(true)), b.getNamedAttr("l0c2ub_quant_pre", b.getI64IntegerAttr(0)),
            b.getNamedAttr("bf16_pack_mode", b.getStringAttr("PK_B32")), b.getNamedAttr("has_simd_call", b.getBoolAttr(true)), b.getNamedAttr("has_simt_call", b.getBoolAttr(false)),
        }));
        fn->setAttr("ascend950.layout_plan", b.getDictionaryAttr({
            b.getNamedAttr("ring_kind", b.getStringAttr("cube_gqa_decode_direct")), b.getNamedAttr("s_layout", b.getStringAttr("NZ16")),
            b.getNamedAttr("pv_layout", b.getStringAttr("ND")), b.getNamedAttr("bq", b.getI64IntegerAttr(16)), b.getNamedAttr("bkv", b.getI64IntegerAttr(512)),
            b.getNamedAttr("head_dim", b.getI64IntegerAttr(d)), b.getNamedAttr("gqa_group", b.getI64IntegerAttr(gqa)),
            b.getNamedAttr("dtype", b.getStringAttr(dt)),
            b.getNamedAttr("decision_branch", b.getStringAttr("cube_gqa_decode_direct")),
            b.getNamedAttr("reason", b.getStringAttr("promoted direct GQA decode to single-dispatch M_PAD=16 Cube + 3-slot L1 KV ring")),
        }));
        continue;
      }
      if (rec && rec.getValue() == "online_softmax" && gqa >= 1 && gqa <= 16 && splits >= 1 &&
          (d == 64 || d == 128) && memTys.size() == 5 && (memTys[0].isBF16() || memTys[0].isF16()) && memTys[3].isF32() && memTys[4].isF32()) {
        std::string dt = memTys[0].isF16() ? "f16_f32" : "bf16_f32";
        fn->removeAttr("ascend950.schedule");
        fn->setAttr("ascend950.region_plan", b.getDictionaryAttr({
            b.getNamedAttr("skeleton", b.getStringAttr("StaggeredChainedRing")), b.getNamedAttr("dtype", b.getStringAttr(dt)),
            b.getNamedAttr("dual_dst_mode", b.getStringAttr("DUAL_DST_DISABLE")), b.getNamedAttr("enable_nz2nd", b.getBoolAttr(false)),
            b.getNamedAttr("epilogue_vector_mode", b.getStringAttr("simd")), b.getNamedAttr("decision_branch", b.getStringAttr("cube_gqa_decode_splitkv")),
            b.getNamedAttr("reason", b.getStringAttr("Law-13 GQA M_PAD=16 Cube + 3-slot L1 KV ring")),
        }));
        fn->setAttr("ascend950.sram_plan", b.getDictionaryAttr({
            b.getNamedAttr("bm", b.getI64IntegerAttr(16)), b.getNamedAttr("bn", b.getI64IntegerAttr(512)), b.getNamedAttr("bk", b.getI64IntegerAttr(d)),
            b.getNamedAttr("k_sub", b.getI64IntegerAttr(32)), b.getNamedAttr("l1_bytes", b.getI64IntegerAttr(434176)), b.getNamedAttr("l1_stages", b.getI64IntegerAttr(3)),
            b.getNamedAttr("l0a_bytes", b.getI64IntegerAttr(1024)), b.getNamedAttr("l0b_bytes", b.getI64IntegerAttr(32768)),
            b.getNamedAttr("l0_slot_stride", b.getI64IntegerAttr(kL0HalfStrideBytes)), b.getNamedAttr("l0c_bytes", b.getI64IntegerAttr(81920)),
            b.getNamedAttr("l0c_slots", b.getI64IntegerAttr(2)), b.getNamedAttr("ub_bytes", b.getI64IntegerAttr(122880)),
            b.getNamedAttr("ub_ceiling_bytes", b.getI64IntegerAttr(kUbSimdCeilingBytes)), b.getNamedAttr("dyn_ubuf_size", b.getI64IntegerAttr(0)),
            b.getNamedAttr("ub_o_bf16_aliases_ub_s", b.getBoolAttr(false)), b.getNamedAttr("max_live_vregs", b.getI64IntegerAttr(6)),
        }));
        fn->setAttr("ascend950.sync_plan", b.getDictionaryAttr({
            b.getNamedAttr("unit_flag_enabled", b.getBoolAttr(false)), b.getNamedAttr("uniform_trip_drain", b.getBoolAttr(true)),
            b.getNamedAttr("unconditional_ragged_intra", b.getBoolAttr(true)), b.getNamedAttr("l0c2ub_quant_pre", b.getI64IntegerAttr(0)),
            b.getNamedAttr("bf16_pack_mode", b.getStringAttr("PK_B32")), b.getNamedAttr("has_simd_call", b.getBoolAttr(true)), b.getNamedAttr("has_simt_call", b.getBoolAttr(false)),
        }));
        fn->setAttr("ascend950.layout_plan", b.getDictionaryAttr({
            b.getNamedAttr("ring_kind", b.getStringAttr("cube_gqa_decode_splitkv")), b.getNamedAttr("s_layout", b.getStringAttr("NZ16")),
            b.getNamedAttr("pv_layout", b.getStringAttr("ND")), b.getNamedAttr("bq", b.getI64IntegerAttr(16)), b.getNamedAttr("bkv", b.getI64IntegerAttr(512)),
            b.getNamedAttr("head_dim", b.getI64IntegerAttr(d)), b.getNamedAttr("gqa_group", b.getI64IntegerAttr(gqa)),
            b.getNamedAttr("num_splits", b.getI64IntegerAttr(splits)), b.getNamedAttr("dtype", b.getStringAttr(dt)),
            b.getNamedAttr("decision_branch", b.getStringAttr("cube_gqa_decode_splitkv")),
            b.getNamedAttr("reason", b.getStringAttr("promoted GQA decode to M_PAD=16 Cube + 384 KiB L1 KV ring")),
        }));
        continue;
      }

      int64_t forCnt = 0; bool hasMax = false, hasExp = false, hasDiv = false;
      fn.walk([&](Operation *op) {
        if (isa<scf::ForOp>(op)) ++forCnt;
        else if (isa<arith::MaximumFOp>(op)) hasMax = true;
        else if (isa<math::ExpOp>(op)) hasExp = true;
        else if (isa<arith::DivFOp>(op)) hasDiv = true;
      });
      if (forCnt == 2 && hasMax && hasExp && hasDiv && splits >= 2 && splits <= 64 &&
          (d == 64 || d == 128) && memTys.size() == 3 && memTys[0].isF32() && memTys[1].isF32() && (memTys[2].isBF16() || memTys[2].isF16())) {
        std::string dt = memTys[2].isF16() ? "f16_f32" : "bf16_f32";
        fn->setAttr("ascend950.schedule", b.getDictionaryAttr({
            b.getNamedAttr("core_kind", b.getStringAttr("vector")), b.getNamedAttr("vector_mode", b.getStringAttr("simd")),
            b.getNamedAttr("used_ub_bytes", b.getI64IntegerAttr(73728)), b.getNamedAttr("dyn_ubuf_size", b.getI64IntegerAttr(0)),
            b.getNamedAttr("stages", b.getI64IntegerAttr(2)), b.getNamedAttr("has_simd_call", b.getBoolAttr(true)), b.getNamedAttr("has_simt_call", b.getBoolAttr(false)),
            b.getNamedAttr("decision_branch", b.getStringAttr("simd_splitkv_combine")), b.getNamedAttr("reason", b.getStringAttr("64-AIV SimdVF batched LSE combine")),
        }));
        fn->setAttr("ascend950.layout_plan", b.getDictionaryAttr({
            b.getNamedAttr("ring_kind", b.getStringAttr("simd_splitkv_combine")), b.getNamedAttr("head_dim", b.getI64IntegerAttr(d)),
            b.getNamedAttr("num_splits", b.getI64IntegerAttr(splits)), b.getNamedAttr("dtype", b.getStringAttr(dt)),
            b.getNamedAttr("decision_branch", b.getStringAttr("simd_splitkv_combine")), b.getNamedAttr("reason", b.getStringAttr("2-loop LSE combine lowered to 64-AIV SimdVF")),
        }));
      }
    }
  }
};

} // namespace

namespace mlir::tenon::ascend950 {
std::unique_ptr<mlir::Pass> createAscend950LayoutLatticePass(bool disableNzBridge) {
  return std::make_unique<Ascend950LayoutLatticePass>(disableNzBridge);
}
} // namespace mlir::tenon::ascend950
