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
#include <array>
#include <cstdint>
#include <numeric>
#include <string>

using namespace mlir;
using namespace mlir::tenon;
using namespace mlir::tenon::hl;

namespace {

struct M1ConvSchedulePass : public PassWrapper<M1ConvSchedulePass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(M1ConvSchedulePass)
  M1ConvSchedulePass() = default;
  explicit M1ConvSchedulePass(llvm::StringRef targetName) { target = targetName.str(); }
  M1ConvSchedulePass(const M1ConvSchedulePass &o) : PassWrapper(o) {}

  Option<std::string> target{*this, "target",
      llvm::cl::desc("Target architecture: amd|m1|hygon_dcu|ascend_910b3|nv_pro6000|nv_a100"), llvm::cl::init("m1")};

  StringRef getArgument() const final { return "tenon-m1-conv-schedule"; }
  StringRef getDescription() const final {
    return "Attach canonical KAlgebra convolution schedule metadata for implicit_gemm_conv";
  }
  void getDependentDialects(DialectRegistry &reg) const override {
    reg.insert<TenonHLDialect, kalgebra::KAlgebraDialect, func::FuncDialect>();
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
    OpBuilder b(&getContext());
    bool failed = false;

    mod.walk([&](func::FuncOp fn) {
      ImplicitGemmConvOp conv;
      fn.walk([&](ImplicitGemmConvOp op) { if (!conv) conv = op; });
      if (!conv) return;

      int64_t nd = static_cast<int64_t>(conv.getNdim()), groups = static_cast<int64_t>(conv.getGroups());
      auto ks = conv.getKernelSize(), st = conv.getStride(), pd = conv.getPadding(), dl = conv.getDilation();
      auto ins = conv.getInputs();
      auto isF16Arg = [&](size_t i) {
        auto mt = i < ins.size() ? mlir::dyn_cast<MemRefType>(ins[i].getType()) : MemRefType();
        return mt && mt.getElementType().isF16();
      };
      bool xF16 = isF16Arg(0), wF16 = isF16Arg(1), outF16 = isF16Arg(2);
      auto ftDict = fn->getAttrOfType<DictionaryAttr>("tenon.fused_tail");
      auto ftKind = ftDict ? ftDict.getAs<StringAttr>("kind") : StringAttr();
      bool hasTail = ftKind && !ftKind.getValue().empty() && ftKind.getValue() != "none";
      int64_t wino = lookupConstexprInt(fn, "WINOGRAD").value_or(0);
      bool winoGeom = nd == 2 && groups == 1 && !xF16 && !wF16 && !outF16 &&
                      dimAt(ks, 0, 1) == 3 && dimAt(ks, 1, 1) == 3 && dimAt(st, 0, 1) == 1 &&
                      dimAt(st, 1, 1) == 1 && dimAt(dl, 0, 1) == 1 && dimAt(dl, 1, 1) == 1;

      SmallVector<NamedAttribute, 16> attrs;
      auto putI = [&](StringRef k, int64_t v) { attrs.push_back(b.getNamedAttr(k, b.getI64IntegerAttr(v))); };
      auto putS = [&](StringRef k, StringRef v) { attrs.push_back(b.getNamedAttr(k, b.getStringAttr(v))); };
      auto putB = [&](StringRef k, bool v) { attrs.push_back(b.getNamedAttr(k, b.getBoolAttr(v))); };

      if (conv.getIsDepthwise() && nd == 2) {
        int64_t kh = dimAt(ks, 0, 3), kw = dimAt(ks, 1, 3), sh = dimAt(st, 0, 1), sw = dimAt(st, 1, 1);
        int64_t dh = dimAt(dl, 0, 1), dw = dimAt(dl, 1, 1);
        int64_t bw = resolvePosConstexpr(fn, {"BLOCK_W"}, 64), bh = resolvePosConstexpr(fn, {"BLOCK_H"}, 32);
        int64_t vecW = resolvePosConstexpr(fn, {"VEC_W"}, 0), rhHint = resolvePosConstexpr(fn, {"ROWS_PER_THREAD"}, 0);
        StringRef var = "direct"; int64_t tx = 32, ty = 8, rh = 1, sram = 0;
        if ((vecW == 4 || bw >= 128) && sh == 1 && sw == 1 && dh == 1 && dw == 1 &&
            kh <= 15 && kw <= 15 && bw >= 4 && bw <= 128 && !(bw % 4)) {
          tx = bw / 4;
          rh = std::clamp<int64_t>(rhHint > 0 ? rhHint : (bh >= 64 ? 16 : (bh >= 32 ? 8 : (bh >= 8 ? 4 : 1))), 1, bh);
          while (rh > 1 && (bh % rh)) --rh;
          ty = bh / rh;
          if (tx * ty <= 1024) var = "reg_sw";
        }
        if (var != "reg_sw") {
          tx = fitDivisor(32, bw); ty = fitDivisor(8, bh);
          int64_t hb = ((bw - 1) * sw + dw * (kw - 1) + 1) * ((bh - 1) * sh + dh * (kh - 1) + 1) * (xF16 ? 2 : 4);
          if (hb <= std::min<int64_t>(spec.occupancyCliffBytes, spec.hardSramBytes)) { var = "sram"; sram = hb; }
        }
        putS("family", "dw2d"); putS("variant", var); putI("sram_bytes", sram); putI("tg_threads", tx * ty);
        putI("tg_x", tx); putI("tg_y", ty); putI("bm", bh); putI("bn", bw); putI("bk", 1);
        putI("num_sg", (tx * ty + 31) / 32); putI("pad", 0); putI("rows_per_thread", rh);
      } else if (winoGeom && (wino == 10 || wino == 11 || wino == 12)) {
        int64_t bm = 0, bn = 0, bk = 0, nSg = 2, pad = 0, sram = 0;
        if (wino == 11) {
          bm = resolvePosConstexpr(fn, {"BLOCK_M", "BM"}, 128);
          bn = resolvePosConstexpr(fn, {"BLOCK_N", "BN"}, 64);
          bk = resolvePosConstexpr(fn, {"BLOCK_K", "BK"}, 32);
          nSg = resolvePosConstexpr(fn, {"NUM_SG", "NUM_SIMDGROUPS"}, 8) >= 8 ? 8 : 4;
          int64_t sgM = (nSg == 8)
                            ? ((bm >= bn && bm >= 32) ? 4 : 2)
                            : (bm == 32 && bn == 128 ? 1 : (bm == 128 && bn == 32 ? 4 : 2));
          int64_t sgN = nSg / sgM;
          auto okT = [](int64_t v) { return v == 16 || v == 32 || v == 64 || v == 128; };
          int64_t fm = bm / (sgM * 8), fnT = bn / (sgN * 8);
          if (!okT(bm) || !okT(bn) || !(bk == 8 || bk == 16 || bk == 32) ||
              bm < sgM * 8 || bn < sgN * 8 || fm * fnT > 16) {
            conv.emitError("Winograd 4x3 BMM tile unsupported; expected bm/bn in {16,32,64,128}, bk in {8,16,32} with fm*fn <= 16");
            failed = true;
            return;
          }
          int64_t sgE = (bm / sgM) * (bn / sgN);
          auto calcB = [&](int64_t p) { return std::max(bm * (bk + p) + bk * (bn + p), sgE) * 4; };
          pad = 4;
          sram = calcB(pad);
          if (bk == 32 && sram > 16384) { bk = 16; sram = calcB(pad); }
          if (sram > spec.hardSramBytes) { pad = 0; sram = calcB(0); }
        }
        putS("family", "wino4x3"); putI("wino_mode", wino); putI("sram_bytes", sram); putI("tg_threads", nSg * 32);
        putI("bm", bm); putI("bn", bn); putI("bk", bk); putI("num_sg", nSg); putI("pad", pad);
      } else if (winoGeom && wino == 1) {
        int64_t bm = resolvePosConstexpr(fn, {"BLOCK_M", "BM"}, 32), bn = resolvePosConstexpr(fn, {"BLOCK_N", "BN"}, 32);
        int64_t bk = resolvePosConstexpr(fn, {"BLOCK_K", "BK"}, 16), nSg = resolvePosConstexpr(fn, {"NUM_SG", "NUM_SIMDGROUPS"}, 8);
        int64_t tth = resolvePosConstexpr(fn, {"TILE_TH"}, 2), ttw = resolvePosConstexpr(fn, {"TILE_TW"}, 16);
        int64_t nt = nSg * 32;
        if (bk == 16 && 8 * bn == nt && 16 * 16 * bn * 4 > 16384) bk = 8;
        bool padOn = lookupConstexprInt(fn, "WINO_PAD").value_or(1) > 0;
        bool useSgmm = (nt >= 512);
        bool useXor = !useSgmm && bn >= 8 && ((bn & (bn - 1)) == 0);
        int64_t pa = !(bn % 8) ? 4 : 0;
        int64_t vPad = (!useXor && padOn && 16 * bk * (bn + pa) * 4 <= spec.hardSramBytes) ? pa : 0;
        int64_t ePad = (!useXor && padOn && 16 * 8 * (bn + pa) * 4 <= spec.hardSramBytes) ? pa : 0;
        int64_t sram = std::max(16 * bk * (bn + vPad), 16 * 8 * (bn + ePad)) * 4;
        putS("family", "wino2x3"); putI("wino_mode", 1); putI("sram_bytes", sram); putI("tg_threads", nt);
        putI("bm", bm); putI("bn", bn); putI("bk", bk); putI("num_sg", nSg); putI("pad", vPad);
        putI("v_pad", vPad); putI("e_pad", ePad); putI("tile_th", tth); putI("tile_tw", ttw);
        putB("use_sgmm", useSgmm); putB("use_xor", useXor);
      } else if (conv.getTransposed()) {
        int64_t bm = resolvePosConstexpr(fn, {"BLOCK_M", "BM"}, 64), bn = resolvePosConstexpr(fn, {"BLOCK_N", "BN"}, 64);
        int64_t bk = resolvePosConstexpr(fn, {"BLOCK_K", "BK"}, 16), nSg = resolvePosConstexpr(fn, {"NUM_SG", "NUM_SIMDGROUPS"}, 4);
        int64_t sgM = 2, sgN = 2, fm = 4, fnT = 4;
        factorSgGrid(bm, bn, nSg, 256, sgM, sgN, fm, fnT, /*maxFragsCap=*/32);
        int64_t wm = bm / std::max<int64_t>(1, sgM), wn = bn / std::max<int64_t>(1, sgN);
        std::array<int64_t, 3> k3{1, 1, 1}, s3{1, 1, 1}, p3{0, 0, 0}, d3{1, 1, 1}, ov3{0, 0, 0}, t3{1, 1, 1};
        const char *tn[3] = {"TILE_D", "TILE_H", "TILE_W"};
        for (int64_t i = 0; i < nd && i < 3; ++i) {
          int64_t a = 3 - nd + i;
          k3[a] = std::max<int64_t>(1, dimAt(ks, i, 1)); s3[a] = std::max<int64_t>(1, dimAt(st, i, 1));
          p3[a] = std::max<int64_t>(0, dimAt(pd, i, 0)); d3[a] = std::max<int64_t>(1, dimAt(dl, i, 1));
          int64_t g = std::gcd(s3[a], d3[a]), step = s3[a] / g, delta = d3[a] / g;
          ov3[a] = ((k3[a] + step - 1) / step - 1) * delta; t3[a] = resolvePosConstexpr(fn, {tn[a]}, a == 2 ? bn : 1);
        }
        bool coExact = false;
        size_t nPtr = conv.getHasBias() ? 4u : 3u;
        if (ins.size() > nPtr + 2u && groups > 0 && bm > 0) {
          auto cinC = resolveConstInt(ins[nPtr + 1u]);
          auto coutC = resolveConstInt(ins[nPtr + 2u]);
          if (cinC && coutC && (*cinC % groups) == 0 && (*coutC % groups) == 0)
            coExact = ((*coutC / groups) % bm) == 0;
        }
        bool wBlk8 = !wF16 && coExact && lookupConstexprInt(fn, "W_BLK8").value_or(0) > 0;
        bool halo = wBlk8 && lookupConstexprInt(fn, "HALO").value_or(0) > 0 &&
                    (t3[0] * t3[1] * t3[2] == bn) && ((t3[2] % 8) == 0);
        bool fuseSw = halo && s3[2] > 1 && !outF16 && lookupConstexprInt(fn, "FUSE_SW").value_or(0) > 0;
        int64_t hplaneLd = 0, smemF = 0, pad = 4;
        if (halo) {
          int64_t nAct = 0, shMin = 0, shMax = 0; bool have = false;
          if (fuseSw) {
            for (int64_t aw = 0; aw < s3[2]; ++aw) {
              bool f = false;
              for (int64_t rw = 0; rw < k3[2]; ++rw) {
                int64_t num = aw + p3[2] - rw * d3[2];
                if (!(num % s3[2])) {
                  int64_t sh = num / s3[2];
                  shMin = have ? std::min(shMin, sh) : sh; shMax = have ? std::max(shMax, sh) : sh; have = f = true;
                }
              }
              if (f) ++nAct;
            }
            if (!nAct || nAct * (wm / 8) * (wn / 8) > 24) fuseSw = false;
          }
          int64_t hp = (t3[0] + ov3[0]) * (t3[1] + ov3[1]) * (t3[2] + (fuseSw ? (shMax - shMin) : ov3[2]));
          pad = !(hp % 16) ? 4 : 0; hplaneLd = hp + pad; int64_t epiF = wm * wn;
          if (fuseSw) {
            int64_t maxE = std::min<int64_t>(2048, spec.hardSramBytes / 4), er = 8;
            for (int64_t c = wm; c >= 8; c -= 8) if (!(wm % c) && c * nAct * bn <= maxE) { er = c; break; }
            epiF = er * nAct * bn;
          }
          smemF = std::max(bk * hplaneLd, epiF);
          if ((smemF + ((hasTail && !fuseSw) ? bm : 0)) * 4 > spec.hardSramBytes) {
            halo = fuseSw = false; hplaneLd = 0; pad = 4;
          }
        }
        if (!halo) smemF = std::max(wBlk8 ? (bk * (bn + 4)) : (bk * (bm + 4) + bk * (bn + 4)), wm * wn);
        putS("family", "ct"); putI("sram_bytes", (smemF + ((hasTail && !fuseSw) ? bm : 0)) * 4);
        putI("tg_threads", nSg * 32); putI("bm", bm); putI("bn", bn); putI("bk", bk); putI("num_sg", nSg);
        putI("pad", pad); putB("w_blk8", wBlk8); putB("halo", halo); putB("fuse_sw", fuseSw); putI("hplane_ld", hplaneLd);
      } else {
        int64_t bm = resolvePosConstexpr(fn, {"BLOCK_M", "BM"}, 64), bn = resolvePosConstexpr(fn, {"BLOCK_N", "BN"}, 64);
        int64_t bk = resolvePosConstexpr(fn, {"BLOCK_K", "BK"}, 16), nSg = resolvePosConstexpr(fn, {"NUM_SG", "NUM_SIMDGROUPS"}, 4) >= 8 ? 8 : 4;
        if (bm == 16 && bn == 16) nSg = 4;
        int64_t sgM = (nSg == 8) ? ((bm >= bn && bm >= 32) ? 4 : 2) : 2, sgN = nSg / sgM;
        int64_t tg = nSg * 32, sgE = (bm / sgM) * (bn / sgN), tF = hasTail ? (bm * sgN) : 0, pad = 4;
        auto calcB = [&](int64_t p) { return (std::max(bm * (bk + p) + bk * (bn + p), sgE) + tF) * 4; };
        int64_t sram = calcB(pad);
        bool pw = conv.getIsPointwise();
        if (!pw) {
          pw = true;
          for (int64_t i = 0; i < nd; ++i) pw = pw && dimAt(ks, i, 1) == 1 && dimAt(st, i, 1) == 1 && dimAt(pd, i, 0) == 0;
        }
        if (bk == 32 && (nSg == 4 || pw) && sram > (bm <= 32 ? 8192 : 16384)) { bk = 16; sram = calcB(pad); }
        if (sram > spec.hardSramBytes && pad > 0) { pad = 0; sram = calcB(pad); }
        putS("family", "std"); putI("sram_bytes", sram); putI("tg_threads", tg);
        putI("bm", bm); putI("bn", bn); putI("bk", bk); putI("num_sg", nSg); putI("pad", pad);
        putB("use_step", ((bk * std::max<int64_t>(1, bn / 4) + tg - 1) / tg) <= 2);
        putB("use_w4", dimAt(st, std::max<int64_t>(0, nd - 1), 1) == 1); putB("is_pointwise", pw);
      }
      fn->setAttr("kalgebra.schedule", b.getDictionaryAttr(attrs));
    });
    if (failed) signalPassFailure();
  }
};

} // namespace

std::unique_ptr<Pass> mlir::tenon::createM1ConvSchedulePass() { return std::make_unique<M1ConvSchedulePass>(); }
std::unique_ptr<Pass> mlir::tenon::createM1ConvSchedulePass(llvm::StringRef target) {
  return std::make_unique<M1ConvSchedulePass>(target);
}
