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
#include <optional>
#include <string>

using namespace mlir;
using namespace mlir::tenon;
using namespace mlir::tenon::hl;

namespace {

struct M1AttnSchedulePass
    : public PassWrapper<M1AttnSchedulePass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(M1AttnSchedulePass)
  M1AttnSchedulePass() = default;
  explicit M1AttnSchedulePass(llvm::StringRef t) { target = t.str(); }
  M1AttnSchedulePass(const M1AttnSchedulePass &o) : PassWrapper(o) {}

  Option<std::string> target{
      *this, "target", llvm::cl::desc("Target architecture: amd|m1|hygon_dcu|ascend_910b3|nv_pro6000|nv_a100"),
      llvm::cl::init("m1")};
  StringRef getArgument() const final { return "tenon-m1-attn-schedule"; }
  StringRef getDescription() const final {
    return "Attach canonical KAlgebra schedule metadata for FlashAttention and PagedAttention ops";
  }
  void getDependentDialects(DialectRegistry &r) const override {
    r.insert<TenonHLDialect, kalgebra::KAlgebraDialect, func::FuncDialect>();
  }

  void runOnOperation() override {
    ModuleOp mod = getOperation();
    auto specOpt = lookupTargetSpec(target);
    if (!specOpt) {
      mod.emitError("unknown target '") << target << "'; expected one of " << kSupportedTargetNames;
      signalPassFailure();
      return;
    }
    const TargetSpec spec = *specOpt;
    const int64_t simd = std::max<int64_t>(1, spec.collectiveWidth);
    OpBuilder b(&getContext());
    bool failed = false;

    mod.walk([&](func::FuncOp fn) {
      FlashAttentionOp faOp;
      fn.walk([&](FlashAttentionOp op) { if (!faOp) faOp = op; });
      if (!faOp) return;

      StringRef mode = faOp.getMode();
      double scale = faOp.getScale().convertToDouble();
      bool causal = faOp.getCausal(), retLse = faOp.getReturnLse(), alibi = faOp.getHasAlibi();
      int64_t cOff = static_cast<int64_t>(faOp.getCausalOffset());
      int64_t win = static_cast<int64_t>(faOp.getWindowSize());
      if (win < 0) if (auto v = lookupConstexprInt(fn, "WINDOW_SIZE"); v && *v >= 0) win = *v;
      double scap = faOp.getSoftcap().convertToDouble();
      if (scap <= 0.0) if (auto v = lookupConstexprDouble(fn, "SOFTCAP"); v && *v > 0.0) scap = *v;
      int64_t kvGrp = static_cast<int64_t>(faOp.getKvGroupSize());
      if (kvGrp <= 1) if (auto v = lookupConstexprInt(fn, "KV_GROUP_SIZE"); v && *v > 1) kvGrp = *v;

      bool isF16 = !faOp.getInputs().empty() && mlir::isa<MemRefType>(faOp.getInputs()[0].getType()) &&
                   mlir::cast<MemRefType>(faOp.getInputs()[0].getType()).getElementType().isF16();
      int64_t fastOnly = lookupConstexprInt(fn, "FAST_ONLY").value_or(0);
      int64_t dStatic = lookupConstexprInt(fn, "D_STATIC").value_or(0);
      int64_t lkvStatic = lookupConstexprInt(fn, "LKV_STATIC").value_or(0);
      int64_t blkSz = resolvePosConstexpr(fn, {"BLOCK_SIZE"}, 16);
      int64_t nSplits = std::max<int64_t>(0, lookupConstexprInt(fn, "NUM_SPLITS").value_or(0));
      int64_t alibiH = lookupConstexprInt(fn, "ALIBI_HEADS").value_or(0);
      int64_t warpsFb = 4;
      if (auto nw = fn->getAttrOfType<IntegerAttr>("tenon.num_warps"); nw && nw.getInt() > 0)
        warpsFb = nw.getInt();

      int64_t bm = 32, bn = 32, bd = 64, nSg = 4, tg = 128, sram = 0, gqaPack = 1;
      StringRef sched = "split_m_sgmm";
      if (mode == "fwd") {
        bm = resolvePosConstexpr(fn, {"BLOCK_M", "BM"}, 32);
        bn = resolvePosConstexpr(fn, {"BLOCK_N", "BN"}, 32);
        bd = resolvePosConstexpr(fn, {"BLOCK_D", "BD"}, 64);
        std::optional<int64_t> dSpec;
        if (faOp.getInputs().size() >= 8) dSpec = resolveConstInt(faOp.getInputs()[7]);
        if (dSpec && *dSpec > 0) bd = *dSpec;
        nSg = resolvePosConstexpr(fn, {"NUM_SG", "NUM_SIMDGROUPS"}, warpsFb);
        tg = nSg * simd;
        bool plain = !retLse && !alibi && win < 0 && scap <= 0.0 && kvGrp == 1;
        bool splitOk = !isF16 && nSg <= 8 && bm >= 8 * nSg && (bm % (8 * nSg)) == 0 &&
                       (bm / (8 * nSg)) <= 2 && bn >= 32 && (bn % 32) == 0 && bm * 32 * 4 <= spec.hardSramBytes;
        if (plain && !isF16 && nSg == 16 && bm == 32 && bn >= 512 && 32768 <= spec.hardSramBytes) {
          sched = "two_wave_sgmm"; tg = 512; sram = 32768;
        } else if (splitOk) {
          sched = "split_m_sgmm";
          int64_t mT = (bm / nSg) / 8;
          bool stage64 = !fastOnly && nSg == 4 && tg > 0 && (256 % tg) == 0 && (tg % 16) == 0 &&
                         (!dSpec || *dSpec == 64) && (2 * 16 * 68 * 4) <= spec.hardSramBytes;
          bool stage128 = !fastOnly && nSg == 4 && mT == 1 && tg > 0 && (512 % tg) == 0 &&
                          (tg % 32) == 0 && (!dSpec || *dSpec == 128) &&
                          (2 * 16 * 132 * 4) <= spec.hardSramBytes;
          sram = fastOnly ? 0 : (bm * 32 * 4);
          if (stage64) sram = std::max<int64_t>(sram, 2 * 16 * 68 * 4);
          if (stage128) sram = std::max<int64_t>(sram, 2 * 16 * 132 * 4);
          if (bm == 32 && nSg == 4 && kvGrp > 1 && (stage64 || stage128)) {
            gqaPack = (kvGrp % 4 == 0) ? 4 : ((kvGrp % 2 == 0) ? 2 : 1);
          }
        } else {
          int64_t tn = std::min<int64_t>(bn, 256);
          while (bm * tn * 4 > spec.hardSramBytes && tn > 32) tn /= 2;
          sched = "general_rowwise"; sram = bm * tn * 4;
        }
      } else if (mode == "bwd_dkdv" || mode == "bwd_dq") {
        if (kvGrp > 1 || alibi) {
          faOp.emitError("flash_attention ")
              << mode << " does not support GQA (kv_group_size > 1) or ALiBi";
          failed = true; return;
        }
        bool isDq = (mode == "bwd_dq");
        bm = resolvePosConstexpr(fn, {"BLOCK_M", "BM"}, 32);
        bn = resolvePosConstexpr(fn, {"BLOCK_N", "BN"}, 32);
        nSg = std::clamp<int64_t>(resolvePosConstexpr(fn, {"NUM_SG", "NUM_SIMDGROUPS"}, warpsFb), 1, 1024 / simd);
        tg = nSg * simd;
        int64_t stg = ((isDq ? bn : bm) >= 32) ? 32 : 16, own = isDq ? bm : bn;
        int64_t sb = (isDq ? (2 * stg * 68) : (2 * stg * 68 + 2 * stg)) * 4;
        if (stg == 32 && sb > spec.occupancyCliffBytes) {
          stg = 16;
          sb = (isDq ? (2 * stg * 68) : (2 * stg * 68 + 2 * stg)) * 4;
        }
        bool ok64 = !isF16 && own >= 8 * nSg && (own % (8 * nSg)) == 0 &&
                    (own / (8 * nSg)) <= 2 && sb <= spec.hardSramBytes;
        sched = isDq ? (ok64 ? "bwd_dq_sgmm64" : "bwd_dq_general")
                     : (ok64 ? "bwd_dkdv_sgmm64" : "bwd_dkdv_general");
        sram = ok64 ? sb : 0;
      } else if (mode == "paged_decode") {
        bm = 1; bn = blkSz;
        nSg = std::clamp<int64_t>(resolvePosConstexpr(fn, {"NUM_SG", "NUM_SIMDGROUPS"}, warpsFb), 1, 16);
        tg = nSg * simd; sched = "paged_decode"; sram = (nSg * 2 + nSg * 128) * 4;
      } else {
        faOp.emitError("unsupported flash_attention mode '") << mode << "'";
        failed = true; return;
      }
      if (tg > 1024 || sram > spec.hardSramBytes) {
        faOp.emitError("flash_attention schedule exceeds target threadgroup/SRAM limits");
        failed = true; return;
      }

      auto atomOpt = selectMmaAtom(spec.name, isF16 ? "f16_f32" : "f32_f32");
      StringRef atomId = (mode == "paged_decode") ? StringRef("m1_simd_f32")
                         : (atomOpt ? atomOpt->atomId : StringRef(isF16 ? "m1_sgmm_f16_8x8x8" : "m1_sgmm_f32_8x8x8"));
      SmallVector<NamedAttribute, 24> e = {
          b.getNamedAttr("schedule", b.getStringAttr(sched)), b.getNamedAttr("mode", b.getStringAttr(mode)),
          b.getNamedAttr("atom_id", b.getStringAttr(atomId)), b.getNamedAttr("bm", b.getI64IntegerAttr(bm)),
          b.getNamedAttr("bn", b.getI64IntegerAttr(bn)), b.getNamedAttr("bd", b.getI64IntegerAttr(bd)),
          b.getNamedAttr("num_simdgroups", b.getI64IntegerAttr(nSg)), b.getNamedAttr("tg_threads", b.getI64IntegerAttr(tg)),
          b.getNamedAttr("sram_bytes", b.getI64IntegerAttr(sram)), b.getNamedAttr("fast_only", b.getBoolAttr(fastOnly != 0)),
          b.getNamedAttr("d_static", b.getI64IntegerAttr(dStatic)), b.getNamedAttr("lkv_static", b.getI64IntegerAttr(lkvStatic)),
          b.getNamedAttr("scale", b.getF64FloatAttr(scale)), b.getNamedAttr("causal", b.getBoolAttr(causal)),
          b.getNamedAttr("causal_offset", b.getI64IntegerAttr(cOff)), b.getNamedAttr("window_size", b.getI64IntegerAttr(win)),
          b.getNamedAttr("softcap", b.getF64FloatAttr(scap)), b.getNamedAttr("kv_group_size", b.getI64IntegerAttr(kvGrp)),
          b.getNamedAttr("gqa_pack", b.getI64IntegerAttr(gqaPack)),
          b.getNamedAttr("return_lse", b.getBoolAttr(retLse)), b.getNamedAttr("has_alibi", b.getBoolAttr(alibi)),
          b.getNamedAttr("alibi_heads", b.getI64IntegerAttr(alibiH)), b.getNamedAttr("block_size", b.getI64IntegerAttr(blkSz)),
          b.getNamedAttr("num_splits", b.getI64IntegerAttr(nSplits)),
          b.getNamedAttr("within_occupancy_cliff", b.getBoolAttr(sram <= spec.occupancyCliffBytes)),
      };
      fn->setAttr("kalgebra.schedule", b.getDictionaryAttr(e));
    });
    if (failed) signalPassFailure();
  }
};

} // namespace

std::unique_ptr<Pass> mlir::tenon::createM1AttnSchedulePass() { return std::make_unique<M1AttnSchedulePass>(); }
std::unique_ptr<Pass> mlir::tenon::createM1AttnSchedulePass(llvm::StringRef target) { return std::make_unique<M1AttnSchedulePass>(target); }
