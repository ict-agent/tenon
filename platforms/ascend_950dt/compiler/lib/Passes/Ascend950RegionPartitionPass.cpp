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
#include "llvm/ADT/SmallPtrSet.h"
#include <algorithm>
#include <string>

using namespace mlir;
using namespace mlir::tenon::hl;
using namespace mlir::tenon::kalgebra;
using namespace mlir::tenon::ascend950;

namespace {
int64_t roundUp(int64_t v, int64_t a) { return ((v + a - 1) / a) * a; }
int64_t dI64(DictionaryAttr d, StringRef k, int64_t def) { auto a = d ? d.getAs<IntegerAttr>(k) : IntegerAttr(); return a ? a.getInt() : def; }
bool dBool(DictionaryAttr d, StringRef k) { auto a = d ? d.getAs<BoolAttr>(k) : BoolAttr(); return a && a.getValue(); }

bool isPureMmadAccumulator(scf::ForOp loop, unsigned idx) {
  BlockArgument iterArg = loop.getRegionIterArgs()[idx];
  auto yld = dyn_cast<scf::YieldOp>(loop.getBody()->getTerminator());
  if (!yld || idx >= yld.getNumOperands()) return false;
  auto dot = yld.getOperand(idx).getDefiningOp<DotOp>();
  if (!dot) return false;
  if (dot.getAcc() == iterArg) return true;
  if (auto prev = dot.getAcc() ? dot.getAcc().getDefiningOp<DotOp>() : DotOp()) return prev.getAcc() == iterArg;
  return false;
}

bool valueFeeds(Value src, Operation *target, llvm::SmallPtrSetImpl<Operation *> &vis) {
  for (Operation *u : src.getUsers()) {
    if (u == target) return true;
    if (!vis.insert(u).second) continue;
    for (Value r : u->getResults()) if (valueFeeds(r, target, vis)) return true;
  }
  return false;
}

std::string inferDtype(Type ty) {
  if (auto sh = dyn_cast<ShapedType>(ty)) {
    Type et = sh.getElementType();
    if (et.isBF16()) return "bf16_f32";
    if (et.isF16()) return "f16_f32";
    if (et.isF32()) return "f32_f32";
    if (isa<Float8E4M3FNType>(et)) return "fp8_e4m3_f32";
    if (isa<Float8E5M2Type>(et)) return "fp8_e5m2_f32";
    if (et.isInteger(8)) return "i8_i32";
  }
  return "bf16_f32";
}

struct Ascend950RegionPartitionPass : public PassWrapper<Ascend950RegionPartitionPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Ascend950RegionPartitionPass)
  StringRef getArgument() const final { return "tenon-ascend950-region-partition"; }
  StringRef getDescription() const final { return "Top-down Hybrid B+A Cube/Vector/Mix region partitioning with dav-3510 SRAM/sync schedule plans"; }
  void getDependentDialects(DialectRegistry &r) const override { r.insert<TenonHLDialect, KAlgebraDialect, func::FuncDialect>(); }

  void runOnOperation() override {
    OpBuilder b(&getContext());
    for (auto fn : getOperation().getOps<func::FuncOp>()) {
      if (fn.empty() || (fn->hasAttr("ascend950.region_plan") && fn->hasAttr("ascend950.sram_plan"))) continue;

      SmallVector<DotOp> dots; SmallVector<TileMatmulOp> tileMatmuls; SmallVector<MmaAtomOp> mmas;
      bool hasGrouped = fn->hasAttr("tenon.grouped_offsets"), hasConvMap = fn->hasAttr("tenon.implicit_conv_map"), hasScoreMod = fn->hasAttr("tenon.score_mod");
      bool hasTanh = false, hasExp = false, hasMaxZero = false, hasDiv = false, hasSimtOnly = false, hasColRed = false, hasCsr = false;
      int64_t postDotOps = 0;

      fn.walk([&](Operation *op) {
        if (auto d = dyn_cast<DotOp>(op)) dots.push_back(d);
        else if (auto tm = dyn_cast<TileMatmulOp>(op)) tileMatmuls.push_back(tm);
        else if (auto m = dyn_cast<MmaAtomOp>(op)) mmas.push_back(m);
        else if (isa<GroupedOffsetsGuardOp>(op)) hasGrouped = true;
        else if (isa<ImplicitConvMapOp>(op)) hasConvMap = true;
        else if (isa<math::TanhOp>(op)) hasTanh = true;
        else if (isa<math::ExpOp>(op)) hasExp = true;
        else if (isa<arith::MaximumFOp>(op)) hasMaxZero = true;
        else if (isa<arith::DivFOp>(op)) hasDiv = true;
        else if (isa<scf::IfOp, scf::WhileOp>(op)) hasSimtOnly = true;
        else if (auto red = dyn_cast<ReduceOp>(op); red && red.getAxis() == 0) hasColRed = true;
      });

      int64_t numDots = static_cast<int64_t>(dots.size() + tileMatmuls.size() + mmas.size());
      if (numDots == 0) {
        fn->setAttr("ascend950.region_plan", b.getDictionaryAttr({
            b.getNamedAttr("skeleton", b.getStringAttr("PureVector")), b.getNamedAttr("num_dots", b.getI64IntegerAttr(0)),
            b.getNamedAttr("decision_branch", b.getStringAttr("pure_vector")),
            b.getNamedAttr("reason", b.getStringAttr("0 contractions -> routed to AIV PureVector")),
        }));
        continue;
      }

      bool allPureAcc = true, siblingDual = false, sharedLhs = false, chainedInLoop = false;
      fn.walk([&](scf::ForOp loop) {
        SmallVector<DotOp> ldots; loop.getBody()->walk([&](DotOp d) { ldots.push_back(d); });
        if (!ldots.empty()) {
          for (unsigned i = 0; i < loop.getRegionIterArgs().size(); ++i) {
            auto sh = dyn_cast<RankedTensorType>(loop.getRegionIterArgs()[i].getType());
            if (sh && sh.getRank() == 2 && sh.getElementType().isF32() && !isPureMmadAccumulator(loop, i)) allPureAcc = false;
          }
          if (ldots.size() >= 2) {
            bool anyChained = false;
            for (size_t a = 0; a < ldots.size() && !anyChained; ++a) {
              for (size_t b = a + 1; b < ldots.size() && !anyChained; ++b) {
                llvm::SmallPtrSet<Operation *, 32> vis;
                if (valueFeeds(ldots[a].getResult(), ldots[b], vis)) anyChained = true;
              }
            }
            if (anyChained) chainedInLoop = true;
            else { siblingDual = true; if (ldots[0].getLhs() == ldots[1].getLhs()) sharedLhs = true; }
          }
          loop.getBody()->walk([&](LoadOp ld) { if (ld.getResult().getType().isInteger(32)) hasCsr = true; });
        }
        if (loop->getParentOp() != fn) return;
        for (Value r : loop.getResults()) {
          auto sh = dyn_cast<RankedTensorType>(r.getType());
          if (!sh || sh.getRank() != 2) continue;
          llvm::SmallPtrSet<Operation *, 32> vis; SmallVector<Value> wl{r};
          while (!wl.empty()) {
            Value cur = wl.pop_back_val();
            for (Operation *u : cur.getUsers()) {
              if (isa<StoreOp, func::ReturnOp, arith::TruncFOp>(u) || !vis.insert(u).second) continue;
              if (isa<arith::AddFOp, arith::MulFOp, arith::SubFOp, arith::DivFOp, arith::MaximumFOp, math::ExpOp, math::TanhOp, ReduceOp>(u)) ++postDotOps;
              for (Value ur : u->getResults()) wl.push_back(ur);
            }
          }
        }
      });

      auto cs = fn->getAttrOfType<DictionaryAttr>("tenon.constexprs"), ts = fn->getAttrOfType<DictionaryAttr>("tenon.tile_spec");
      auto conv = fn->getAttrOfType<DictionaryAttr>("tenon.implicit_conv_map");
      auto skAttr = fn->getAttrOfType<StringAttr>("tenon.structure_kind");

      int64_t bm = 128, bn = 128, bk = 64, splitK = 1, swizzleM = 8; std::string dtype = "bf16_f32";
      bool isMx = false;
      if (!tileMatmuls.empty()) { bm = tileMatmuls[0].getM(); bn = tileMatmuls[0].getN(); bk = tileMatmuls[0].getK(); dtype = tileMatmuls[0].getDtype().str(); }
      else if (!dots.empty()) {
        dtype = inferDtype(dots[0].getLhs().getType());
        if (auto mxFmt = dots[0]->getAttrOfType<StringAttr>("tenon.mx_lhs_fmt")) {
          isMx = true;
          if (auto dtA = dots[0]->getAttrOfType<StringAttr>("tenon.dtype")) dtype = dtA.getValue().str();
        }
        if (auto sh = dyn_cast<ShapedType>(dots[0].getLhs().getType()); sh && sh.hasStaticShape() && sh.getRank() >= 2) { bm = sh.getDimSize(sh.getRank() - 2); bk = sh.getDimSize(sh.getRank() - 1); }
        if (auto sh = dyn_cast<ShapedType>(dots[0].getRhs().getType()); sh && sh.hasStaticShape() && sh.getRank() >= 2) bn = sh.getDimSize(sh.getRank() - 1);
        if (auto kAttr = dots[0]->getAttrOfType<IntegerAttr>("tenon.k")) bk = kAttr.getInt();
      }
      if (ts) {
        bm = dI64(ts, "bm", bm); bn = dI64(ts, "bn", bn); bk = dI64(ts, "bk", bk);
        splitK = std::max<int64_t>(1, dI64(ts, "split_k", splitK)); swizzleM = std::max<int64_t>(1, dI64(ts, "swizzle_m", swizzleM));
      }
      if (cs) splitK = std::max<int64_t>(splitK, std::max(dI64(cs, "SPLIT_K", 1), dI64(cs, "NUM_SPLITS", 1)));

      int64_t inBits = (dtype == "f32_f32") ? 32 : (dtype == "mxfp4_e2m1_f32") ? 4 :
                       (dtype == "i8_i32" || dtype == "fp8_e4m3_f32" || dtype == "fp8_e5m2_f32" ||
                        dtype == "mxfp8_e4m3_f32" || dtype == "mxfp8_e5m2_f32") ? 8 : 16;
      int64_t inB = std::max<int64_t>(1, inBits / 8);
      bool preDotUb = conv && ((dI64(conv, "c", 16) * inB) % 32 != 0);

      bool hasBias = dBool(cs, "HAS_BIAS"), actGelu = dBool(cs, "ACT_GELU") || (hasTanh && !hasScoreMod);
      bool actRelu = dBool(cs, "ACT_RELU") || (hasMaxZero && !actGelu && !siblingDual);
      std::string actKind = (siblingDual && (hasExp || hasDiv)) ? "swiglu" : actGelu ? "gelu" : actRelu ? "relu" : "none";
      bool hasPost = (postDotOps > 0) || hasBias || actKind != "none" || fn->hasAttr("tenon.epilogue_hint");

      std::string skel = (chainedInLoop || !allPureAcc) ? "StaggeredChainedRing" : (siblingDual || hasPost || preDotUb) ? "SinglePassMix" : "PureCube";
      bm = std::clamp<int64_t>(roundUp(bm, 16), 16, (skel == "StaggeredChainedRing") ? 128 : 256);
      bn = std::clamp<int64_t>(roundUp(bn, 16), 16, (skel == "StaggeredChainedRing") ? 128 : 256);
      int64_t maxBk = (inBits <= 8 || isMx) ? 512 : ((bm <= 128 && bn <= 128) ? 256 : 128);
      bk = std::clamp<int64_t>(roundUp(bk, isMx ? 64 : 16), isMx ? 64 : 16, maxBk);
      int64_t kSub = (inBits == 4) ? std::min<int64_t>(bk, 256) : (inBits == 8 ? std::min<int64_t>(bk, 128) : (bk >= 64 ? 64 : bk));
      while ((bm * kSub * inBits) / 8 > kL0HalfStrideBytes || (kSub * bn * inBits) / 8 > kL0HalfStrideBytes) {
        if (kSub > (isMx ? 64 : 16)) kSub /= 2; else if (bn > 64) bn /= 2; else break;
      }

      int64_t l0aB = (bm * kSub * inBits) / 8, l0bB = (kSub * bn * inBits) / 8, l0c1 = bm * bn * 4;
      int64_t l0cSlots = (siblingDual || skel == "StaggeredChainedRing") ? 2 : ((2 * l0c1 <= kL0CCeilingBytes) ? 2 : 1), l0cB = l0cSlots * l0c1;
      if (l0cB > kL0CCeilingBytes) { l0cSlots = 1; l0cB = l0c1; }
      int64_t l1MxB = isMx ? (roundUp((bm / 16) * (bk / 64) * 32, 512) + roundUp((bn / 16) * (bk / 64) * 32, 512)) : 0;
      int64_t l1StageB = ((bm * bk + bk * bn * (siblingDual ? 2 : 1)) * inBits) / 8 + l1MxB;
      int64_t l1Stages = (2 * l1StageB <= kL1CeilingBytes) ? 2 : 1, l1B = l1Stages * l1StageB;

      bool isMix = (skel != "PureCube"), ubAliasO = (skel == "StaggeredChainedRing");
      std::string epMode = isMix ? (!hasSimtOnly ? "simd" : "simt") : "none";
      int64_t ubCeil = (epMode == "simt") ? kUbSimtCeilingBytes : kUbSimdCeilingBytes, halfM = std::max<int64_t>(16, bm / 2), ubB = 0;
      if (skel == "SinglePassMix") {
        int64_t perSlot = halfM * bn * 4 * (siblingDual ? 2 : 1), outB = halfM * bn * inB, gB = preDotUb ? (bm * bk * inB) : 0;
        int64_t ubSt = (2 * (perSlot + outB) + gB <= ubCeil) ? 2 : 1;
        ubB = roundUp(ubSt * (perSlot + outB) + gB + 4096, kUbAlignBytes);
      } else if (ubAliasO) {
        ubB = roundUp(halfM * bn * 6 + halfM * bk * 8 + 8192, kUbAlignBytes);
      }
      int64_t dynUb = (epMode == "simt" && ubB > kUbSimtDefaultShmemBytes) ? roundUp(ubB, kUbAlignBytes) : 0;
      std::string dualMode = isMix ? (hasColRed ? "DUAL_DST_SPLIT_N" : "DUAL_DST_SPLIT_M") : "NONE";
      bool isCausal = skAttr && skAttr.getValue() == "causal", isSW = skAttr && skAttr.getValue() == "sliding_window";
      bool unitFlagOk = (skel == "PureCube" || (skel == "SinglePassMix" && !siblingDual));

      std::string branch = skel + (siblingDual ? "_sibling_dual_dot" : "") + (preDotUb ? "_ub2l1_gather" : "") +
                           (hasGrouped ? "_grouped" : "") + (hasScoreMod ? "_score_mod" : "") + (hasCsr ? "_csr" : "");

      fn->setAttr("ascend950.region_plan", b.getDictionaryAttr({
          b.getNamedAttr("skeleton", b.getStringAttr(skel)), b.getNamedAttr("num_dots", b.getI64IntegerAttr(numDots)),
          b.getNamedAttr("pure_mmad_acc", b.getBoolAttr(allPureAcc)), b.getNamedAttr("sibling_dual_dot", b.getBoolAttr(siblingDual)),
          b.getNamedAttr("shared_lhs_l1", b.getBoolAttr(sharedLhs)), b.getNamedAttr("pre_dot_ub_gather", b.getBoolAttr(preDotUb)),
          b.getNamedAttr("grouped_offsets", b.getBoolAttr(hasGrouped)), b.getNamedAttr("has_conv_map", b.getBoolAttr(hasConvMap)),
          b.getNamedAttr("has_score_mod", b.getBoolAttr(hasScoreMod)), b.getNamedAttr("has_csr_indirect", b.getBoolAttr(hasCsr)),
          b.getNamedAttr("is_causal", b.getBoolAttr(isCausal)), b.getNamedAttr("is_sliding_window", b.getBoolAttr(isSW)),
          b.getNamedAttr("split_k", b.getI64IntegerAttr(splitK)), b.getNamedAttr("has_bias", b.getBoolAttr(hasBias)),
          b.getNamedAttr("act_kind", b.getStringAttr(actKind)), b.getNamedAttr("dtype", b.getStringAttr(dtype)), b.getNamedAttr("is_mx", b.getBoolAttr(isMx)), b.getNamedAttr("allow_hf32", b.getBoolAttr(dBool(cs, "ALLOW_HF32"))),
          b.getNamedAttr("dual_dst_mode", b.getStringAttr(dualMode)), b.getNamedAttr("enable_nz2nd", b.getBoolAttr(true)),
          b.getNamedAttr("nz16_bridge_eligible", b.getBoolAttr(ubAliasO)),
          b.getNamedAttr("prime_nk_bounce_ready", b.getBoolAttr(true)), b.getNamedAttr("epilogue_vector_mode", b.getStringAttr(epMode)),
          b.getNamedAttr("decision_branch", b.getStringAttr(branch)),
          b.getNamedAttr("reason", b.getStringAttr("partitioned contraction graph via isPureMmadAccumulator")),
      }));
      fn->setAttr("ascend950.sram_plan", b.getDictionaryAttr({
          b.getNamedAttr("bm", b.getI64IntegerAttr(bm)), b.getNamedAttr("bn", b.getI64IntegerAttr(bn)), b.getNamedAttr("bk", b.getI64IntegerAttr(bk)),
          b.getNamedAttr("k_sub", b.getI64IntegerAttr(kSub)), b.getNamedAttr("l1_bytes", b.getI64IntegerAttr(l1B)),
          b.getNamedAttr("l1_stages", b.getI64IntegerAttr(l1Stages)), b.getNamedAttr("l0a_bytes", b.getI64IntegerAttr(l0aB)),
          b.getNamedAttr("l0b_bytes", b.getI64IntegerAttr(l0bB)), b.getNamedAttr("l0_slot_stride", b.getI64IntegerAttr(kL0HalfStrideBytes)),
          b.getNamedAttr("l0c_bytes", b.getI64IntegerAttr(l0cB)), b.getNamedAttr("l0c_slots", b.getI64IntegerAttr(l0cSlots)),
          b.getNamedAttr("ub_bytes", b.getI64IntegerAttr(ubB)), b.getNamedAttr("ub_ceiling_bytes", b.getI64IntegerAttr(ubCeil)),
          b.getNamedAttr("dyn_ubuf_size", b.getI64IntegerAttr(dynUb)), b.getNamedAttr("ub_o_bf16_aliases_ub_s", b.getBoolAttr(ubAliasO)),
          b.getNamedAttr("max_live_vregs", b.getI64IntegerAttr(isMix ? 6 : 0)), b.getNamedAttr("l2_swizzle_m", b.getI64IntegerAttr(swizzleM)),
      }));
      fn->setAttr("ascend950.sync_plan", b.getDictionaryAttr({
          b.getNamedAttr("unit_flag_enabled", b.getBoolAttr(unitFlagOk)), b.getNamedAttr("uniform_trip_drain", b.getBoolAttr(true)),
          b.getNamedAttr("unconditional_ragged_intra", b.getBoolAttr(true)), b.getNamedAttr("l0c2ub_quant_pre", b.getI64IntegerAttr(0)),
          b.getNamedAttr("bf16_pack_mode", b.getStringAttr("PK_B32")), b.getNamedAttr("has_simd_call", b.getBoolAttr(epMode == "simd")),
          b.getNamedAttr("has_simt_call", b.getBoolAttr(epMode == "simt")),
      }));
    }
  }
};
} // namespace
std::unique_ptr<Pass> mlir::tenon::ascend950::createAscend950RegionPartitionPass() { return std::make_unique<Ascend950RegionPartitionPass>(); }
