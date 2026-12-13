#include "tenon-ascend950/Ascend950Passes.h"
#include "tenon-mlir/Dialects/TenonHL/TenonHLDialect.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include <algorithm>
#include <string>

using namespace mlir;
using namespace mlir::tenon::ascend950;

namespace {
int64_t gI64(DictionaryAttr d, StringRef k, int64_t def = 0) { auto a = d ? d.getAs<IntegerAttr>(k) : IntegerAttr(); return a ? a.getInt() : def; }
bool gBool(DictionaryAttr d, StringRef k, bool def = false) { auto a = d ? d.getAs<BoolAttr>(k) : BoolAttr(); return a ? a.getValue() : def; }
StringRef gStr(DictionaryAttr d, StringRef k, StringRef def = "") { auto a = d ? d.getAs<StringAttr>(k) : StringAttr(); return a ? a.getValue() : def; }
int64_t alignUp(int64_t v, int64_t a) { return ((v + a - 1) / a) * a; }

struct Ascend950L2TileAndSchedulePass : public PassWrapper<Ascend950L2TileAndSchedulePass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Ascend950L2TileAndSchedulePass)
  StringRef getArgument() const final { return "tenon-ascend950-l2-tile-schedule"; }
  StringRef getDescription() const final { return "Silicon Law #3/#15 L2 tile & multi-stage L1/L0C/UB ring schedule + Fixpipe ReLU promotion"; }
  void getDependentDialects(DialectRegistry &r) const override { r.insert<mlir::tenon::hl::TenonHLDialect, func::FuncDialect>(); }

  void runOnOperation() override {
    OpBuilder b(&getContext());
    auto mergeDict = [&](DictionaryAttr orig, ArrayRef<NamedAttribute> ups) {
      NamedAttrList list(orig); for (const auto &na : ups) list.set(na.getName(), na.getValue()); return b.getDictionaryAttr(list);
    };
    for (auto fn : getOperation().getOps<func::FuncOp>()) {
      if (fn.empty() || fn->hasAttr("ascend950.l2_schedule")) continue;
      auto rplan = fn->getAttrOfType<DictionaryAttr>("ascend950.region_plan"), sram = fn->getAttrOfType<DictionaryAttr>("ascend950.sram_plan");
      auto sync = fn->getAttrOfType<DictionaryAttr>("ascend950.sync_plan");
      if (!rplan) continue;
      StringRef skel = gStr(rplan, "skeleton", "PureVector");
      if (skel == "PureVector") {
        auto cs = fn->getAttrOfType<DictionaryAttr>("tenon.constexprs");
        auto mt0 = fn.getArgumentTypes().empty() ? MemRefType() : dyn_cast<MemRefType>(fn.getArgumentTypes()[0]);
        bool isF32In = mt0 && mt0.getElementType().isF32();
        if (cs && cs.contains("KH") && cs.contains("KW") && cs.contains("C_MULT") && isF32In && fn.getNumArguments() >= 11) {
          fn->setAttr("ascend950.conv_plan", b.getDictionaryAttr({
              b.getNamedAttr("regime", b.getStringAttr("simd_depthwise_conv2d")),
              b.getNamedAttr("layout", b.getStringAttr("nchw")),
              b.getNamedAttr("kh", b.getI64IntegerAttr(gI64(cs, "KH", 3))),
              b.getNamedAttr("kw", b.getI64IntegerAttr(gI64(cs, "KW", 3))),
              b.getNamedAttr("sh", b.getI64IntegerAttr(gI64(cs, "SH", 1))),
              b.getNamedAttr("sw", b.getI64IntegerAttr(gI64(cs, "SW", 1))),
              b.getNamedAttr("ph", b.getI64IntegerAttr(gI64(cs, "PH", 0))),
              b.getNamedAttr("pw", b.getI64IntegerAttr(gI64(cs, "PW", 0))),
              b.getNamedAttr("dh", b.getI64IntegerAttr(gI64(cs, "DH", 1))),
              b.getNamedAttr("dw", b.getI64IntegerAttr(gI64(cs, "DW", 1))),
              b.getNamedAttr("c_mult", b.getI64IntegerAttr(gI64(cs, "C_MULT", 1))),
              b.getNamedAttr("has_bias", b.getBoolAttr(gBool(cs, "HAS_BIAS", false))),
              b.getNamedAttr("decision_branch", b.getStringAttr("simd_depthwise_conv2d")),
          }));
        } else if (cs && cs.contains("KD") && cs.contains("KH") && cs.contains("KW") && !cs.contains("C_MULT") && isF32In && fn.getNumArguments() >= 9) {
          int64_t kh = gI64(cs, "KH", 2), kw = gI64(cs, "KW", 2);
          int64_t sw = gI64(cs, "SW", 1), dh = gI64(cs, "DH", 1), dw = gI64(cs, "DW", 1);
          int64_t minRowStr = ((63 * sw + (kw - 1) * dw + 17) + 63) & ~63;
          if (((kh - 1) * dh + 1) * minRowStr * 4 <= 65000) {
            bool isMax = false;
            fn.walk([&](Operation *op) { if (op->getName().getStringRef() == "arith.maximumf") isMax = true; });
            fn->setAttr("ascend950.conv_plan", b.getDictionaryAttr({
                b.getNamedAttr("regime", b.getStringAttr("simd_pool_nd")),
                b.getNamedAttr("pool_kind", b.getStringAttr(isMax ? "max" : "avg")),
                b.getNamedAttr("kd", b.getI64IntegerAttr(gI64(cs, "KD", 1))),
                b.getNamedAttr("kh", b.getI64IntegerAttr(kh)),
                b.getNamedAttr("kw", b.getI64IntegerAttr(kw)),
                b.getNamedAttr("sd", b.getI64IntegerAttr(gI64(cs, "SD", 1))),
                b.getNamedAttr("sh", b.getI64IntegerAttr(gI64(cs, "SH", 1))),
                b.getNamedAttr("sw", b.getI64IntegerAttr(sw)),
                b.getNamedAttr("pd", b.getI64IntegerAttr(gI64(cs, "PD", 0))),
                b.getNamedAttr("ph", b.getI64IntegerAttr(gI64(cs, "PH", 0))),
                b.getNamedAttr("pw", b.getI64IntegerAttr(gI64(cs, "PW", 0))),
                b.getNamedAttr("dd", b.getI64IntegerAttr(gI64(cs, "DD", 1))),
                b.getNamedAttr("dh", b.getI64IntegerAttr(dh)),
                b.getNamedAttr("dw", b.getI64IntegerAttr(dw)),
                b.getNamedAttr("decision_branch", b.getStringAttr("simd_pool_nd")),
            }));
          }
        }
        continue;
      }
      if (!sram || !sync || skel == "StaggeredChainedRing" || !sram.contains("bm")) continue;

      auto abl = fn->getAttrOfType<DictionaryAttr>("ascend950.ablation_opts");
      int64_t forcedL1 = gI64(abl, "forced_l1_stages", 0);
      bool ablNoBmProm = gBool(abl, "disable_bm_promote"), ablNoFixRelu = gBool(abl, "disable_fixpipe_relu");
      bool ablSingleL0C = gBool(abl, "force_single_l0c"), ablNoUnitFlag = gBool(abl, "disable_unit_flag");
      bool ablSingleUb = gBool(abl, "force_single_ub"), ablEpiSimt = gBool(abl, "epilogue_simt");
      bool ablNoSwizzle = gBool(abl, "disable_l2_swizzle");

      bool siblingDual = gBool(rplan, "sibling_dual_dot"), grouped = gBool(rplan, "grouped_offsets"), isMx = gBool(rplan, "is_mx");
      bool hasConv = gBool(rplan, "has_conv_map"), preDotUb = gBool(rplan, "pre_dot_ub_gather"), hasBias = gBool(rplan, "has_bias");
      std::string actKind = gStr(rplan, "act_kind", "none").str(), dtype = gStr(rplan, "dtype", "bf16_f32").str();
      int64_t inBits = (dtype == "f32_f32") ? 32 : (dtype == "mxfp4_e2m1_f32") ? 4 :
                       (dtype == "i8_i32" || dtype == "fp8_e4m3_f32" || dtype == "fp8_e5m2_f32" ||
                        dtype == "mxfp8_e4m3_f32" || dtype == "mxfp8_e5m2_f32") ? 8 : 16;
      int64_t inBytes = std::max<int64_t>(1, inBits / 8);
      int64_t bm = gI64(sram, "bm", 128), bn = gI64(sram, "bn", 256), bk = gI64(sram, "bk", 64);
      int64_t defKSub = bk;
      while (defKSub > (isMx ? 64 : 32) &&
             (alignUp((bm * defKSub * inBits) / 8, 512) > kL0HalfStrideBytes ||
              alignUp((bn * defKSub * inBits) / 8, 512) > kL0HalfStrideBytes)) {
        defKSub /= 2;
      }
      int64_t kSub = gI64(sram, "k_sub", defKSub);
      if (kSub < defKSub && !siblingDual && !grouped && !hasConv && !preDotUb) kSub = defKSub;
      int64_t splitK = gI64(rplan, "split_k", 1), swizzleM = gI64(sram, "l2_swizzle_m", (bm >= 256) ? 4 : 8);

      bool plainGemmMix = (skel == "SinglePassMix" && !siblingDual && !grouped && !hasConv && !preDotUb), fixpipeRelu = false;
      std::string newSkel = skel.str();
      if (plainGemmMix && inBits == 16 && bm == 128 && bn == 256 && bk == 64 && !ablNoBmProm) {
        bm = 256; swizzleM = 4;
        if (!hasBias && actKind == "relu" && !ablNoFixRelu) { newSkel = "PureCube"; fixpipeRelu = true; }
      } else if (plainGemmMix && !hasBias && actKind == "relu" && !ablNoFixRelu) { newSkel = "PureCube"; fixpipeRelu = true; }
      else if (grouped && inBits == 16) { bm = 256; bn = siblingDual ? 128 : 256; bk = 128; kSub = 64; }
      else if (inBits == 32 && gBool(rplan, "allow_hf32") && splitK == 1 && !siblingDual && !grouped && !hasConv && !preDotUb) {
        if (bm == 128 && bn == 128) { bm = 256; bn = 256; bk = 32; kSub = 32; swizzleM = 4; }
      }
      // Cold-L2 256B HBM burst alignment:
      // - PureCube 256x256 BF16/FP16 BK=64 -> BK=128 (L1x4, k_sub=64).
      // - plainGemmMix 256x256 BF16/FP16 BK=64 -> BK=128 (L1x4, k_sub=64).
      if (newSkel == "PureCube" && !siblingDual && !grouped && !hasConv && !preDotUb &&
          splitK == 1 && inBits == 16 && bm == 256 && bn == 256 && bk == 64 && !ablNoBmProm) {
        bk = 128; kSub = 64;
      } else if (plainGemmMix && inBits == 16 && bm == 256 && bn == 256 && bk == 64 && !ablNoBmProm) {
        bk = 128; kSub = 64;
      }
      while (kSub > (isMx ? 64 : 32) &&
             (alignUp((bm * kSub * inBits) / 8, 512) > kL0HalfStrideBytes ||
              alignUp((bn * kSub * inBits) / 8, 512) > kL0HalfStrideBytes)) {
        kSub /= 2;
      }

      int64_t l1A = alignUp((bm * bk * inBits) / 8, 512), l1B = alignUp((bk * bn * inBits) / 8, 512) * (siblingDual ? 2 : 1);
      int64_t l1Mx = isMx ? (alignUp((bm / 16) * (bk / 64) * 32, 512) + alignUp((bn / 16) * (bk / 64) * 32, 512)) : 0;
      int64_t stageBytes = l1A + l1B + l1Mx, l1Stages = 1;
      for (int64_t cand : {8, 4, 2}) if (cand * stageBytes <= kL1CeilingBytes) { l1Stages = cand; break; }
      if (forcedL1 > 0 && forcedL1 < l1Stages) l1Stages = forcedL1;
      int64_t l1Bytes = l1Stages * stageBytes, l0aBytes = alignUp((bm * kSub * inBits) / 8, 512);
      int64_t l0bBytes = alignUp((bn * kSub * inBits) / 8 * (siblingDual ? 2 : 1), 512), l0cOne = alignUp(bm * bn * 4, 1024);
      int64_t l0cStages = siblingDual ? 2 : ((2 * l0cOne <= kL0CCeilingBytes) ? 2 : 1), l0cBytes = l0cStages * l0cOne;
      if (l0cBytes > kL0CCeilingBytes || ablSingleL0C) { l0cStages = 1; l0cBytes = l0cOne; }
      bool contL0 = (kSub == bk) && (l0aBytes <= kL0HalfStrideBytes) && (l0bBytes <= kL0HalfStrideBytes);
      bool unitFlag = !ablNoUnitFlag && ((newSkel == "PureCube") || grouped || plainGemmMix);

      int64_t ubStages = 1, ubBytes = gI64(sram, "ub_bytes", 0);
      int64_t ubCeil = (ablEpiSimt && plainGemmMix && newSkel != "PureCube") ? kUbSimtCeilingBytes : kUbSimdCeilingBytes;
      int64_t dynUb = gI64(sram, "dyn_ubuf_size", 0);
      if (newSkel == "PureCube") { ubBytes = 0; dynUb = 0; }
      else if (grouped && newSkel == "SinglePassMix") { ubStages = siblingDual ? 2 : 1; ubBytes = siblingDual ? 196608 : 197632; }
      else if (plainGemmMix) {
        int64_t halfM = std::max<int64_t>(16, bm / 2), oneIn = alignUp(halfM * bn * 4, kUbAlignBytes), oneOut = alignUp(halfM * bn * inBytes, kUbAlignBytes);
        int64_t biasB = hasBias ? (alignUp(bn * 4, kUbAlignBytes) + alignUp(bn * inBytes, kUbAlignBytes)) : 0;
        if (!ablSingleUb && l0cStages == 2 && 2 * (oneIn + oneOut) + biasB <= ubCeil) { ubStages = 2; ubBytes = 2 * (oneIn + oneOut) + biasB; }
        else { ubStages = 1; ubBytes = oneIn + oneOut + biasB; }
        if (ablEpiSimt && ubBytes > kUbSimtDefaultShmemBytes) dynUb = alignUp(ubBytes, kUbAlignBytes);
      }

      int64_t l2LoadA = (splitK > 1) ? 2 : 0, l2LoadB = (splitK > 1) ? 0 : 1;
      if (ablNoSwizzle) swizzleM = 1;
      bool contigCoreChunk = !ablNoSwizzle && (bm >= 256 && bn >= 256 && splitK == 1);
      std::string branch = newSkel + "_" + std::to_string(bm) + "x" + std::to_string(bn) + "_l1x" + std::to_string(l1Stages) +
                           "_l0cx" + std::to_string(l0cStages) + (fixpipeRelu ? "_fixrelu" : (ubStages == 2 ? "_ubdb" : "_ub1x"));

      fn->setAttr("ascend950.region_plan", mergeDict(rplan, {
          b.getNamedAttr("skeleton", b.getStringAttr(newSkel)), b.getNamedAttr("fixpipe_relu", b.getBoolAttr(fixpipeRelu)),
          b.getNamedAttr("epilogue_vector_mode", b.getStringAttr((newSkel == "PureCube") ? "none" : (ablEpiSimt ? "simt" : "simd"))),
      }));
      fn->setAttr("ascend950.sram_plan", mergeDict(sram, {
          b.getNamedAttr("bm", b.getI64IntegerAttr(bm)), b.getNamedAttr("bn", b.getI64IntegerAttr(bn)),
          b.getNamedAttr("bk", b.getI64IntegerAttr(bk)), b.getNamedAttr("k_sub", b.getI64IntegerAttr(kSub)),
          b.getNamedAttr("l1_stages", b.getI64IntegerAttr(l1Stages)), b.getNamedAttr("l1_bytes", b.getI64IntegerAttr(l1Bytes)),
          b.getNamedAttr("l0a_bytes", b.getI64IntegerAttr(l0aBytes)), b.getNamedAttr("l0b_bytes", b.getI64IntegerAttr(l0bBytes)),
          b.getNamedAttr("l0c_stages", b.getI64IntegerAttr(l0cStages)), b.getNamedAttr("l0c_bytes", b.getI64IntegerAttr(l0cBytes)),
          b.getNamedAttr("ub_stages", b.getI64IntegerAttr(ubStages)), b.getNamedAttr("ub_bytes", b.getI64IntegerAttr(ubBytes)),
          b.getNamedAttr("ub_ceiling_bytes", b.getI64IntegerAttr(ubCeil)), b.getNamedAttr("dyn_ubuf_size", b.getI64IntegerAttr(dynUb)),
          b.getNamedAttr("l2_swizzle_m", b.getI64IntegerAttr(swizzleM)),
      }));
      fn->setAttr("ascend950.sync_plan", mergeDict(sync, {
          b.getNamedAttr("unit_flag_enabled", b.getBoolAttr(unitFlag)),
          b.getNamedAttr("has_simd_call", b.getBoolAttr(newSkel != "PureCube" && !ablEpiSimt)),
          b.getNamedAttr("has_simt_call", b.getBoolAttr(newSkel != "PureCube" && ablEpiSimt)),
      }));
      fn->setAttr("ascend950.l2_schedule", b.getDictionaryAttr({
          b.getNamedAttr("skeleton", b.getStringAttr(newSkel)), b.getNamedAttr("l1_stages", b.getI64IntegerAttr(l1Stages)),
          b.getNamedAttr("l0c_stages", b.getI64IntegerAttr(l0cStages)), b.getNamedAttr("ub_stages", b.getI64IntegerAttr(ubStages)),
          b.getNamedAttr("l2_swizzle_m", b.getI64IntegerAttr(swizzleM)), b.getNamedAttr("l2_load_a", b.getI64IntegerAttr(l2LoadA)),
          b.getNamedAttr("l2_load_b", b.getI64IntegerAttr(l2LoadB)), b.getNamedAttr("continuous_l0", b.getBoolAttr(contL0)),
          b.getNamedAttr("unit_flag", b.getBoolAttr(unitFlag)), b.getNamedAttr("fixpipe_relu", b.getBoolAttr(fixpipeRelu)),
          b.getNamedAttr("contig_core_chunk", b.getBoolAttr(contigCoreChunk)), b.getNamedAttr("decision_branch", b.getStringAttr(branch)),
          b.getNamedAttr("reason", b.getStringAttr("scheduled Silicon Law #3 high-AI L1/L0C/UB ring & L2 victim policy")),
      }));
      if (auto conv = fn->getAttrOfType<DictionaryAttr>("tenon.implicit_conv_map"); conv && !fn->hasAttr("ascend950.conv_plan")) {
        auto cs = fn->getAttrOfType<DictionaryAttr>("tenon.constexprs");
        int64_t D = gI64(conv, "d", gI64(cs, "D_IN", 1));
        int64_t H = gI64(conv, "h", gI64(cs, "H", 28)), W = gI64(conv, "w", gI64(cs, "W", 28)), Ci = gI64(conv, "c", gI64(cs, "C_IN", 64));
        int64_t groups = std::max<int64_t>(1, gI64(cs, "GROUPS", 1));
        int64_t CiG = gI64(cs, "C_IN_G", Ci / groups), CoG = gI64(cs, "C_OUT_G", gI64(cs, "C_OUT_HINT", 128));
        int64_t KD = gI64(cs, "KD", 1), KH = gI64(conv, "kh", gI64(cs, "KH", 3)), KW = gI64(conv, "kw", gI64(cs, "KW", 3));
        int64_t SD = gI64(cs, "STRIDE_D", 1), SH = gI64(conv, "stride_h", gI64(cs, "STRIDE_H", 1)), SW = gI64(conv, "stride_w", gI64(cs, "STRIDE_W", 1));
        int64_t PD = gI64(cs, "PAD_D", 0), PH = gI64(conv, "pad_h", gI64(cs, "PAD_H", 0)), PW = gI64(conv, "pad_w", gI64(cs, "PAD_W", 0));
        int64_t DD = gI64(cs, "DIL_D", 1), DH = gI64(cs, "DIL_H", 1), DW = gI64(cs, "DIL_W", 1);
        int64_t OD = gI64(cs, "OUT_D", (D + 2 * PD - DD * (KD - 1) - 1) / SD + 1);
        int64_t OH = gI64(cs, "OUT_H", (H + 2 * PH - DH * (KH - 1) - 1) / SH + 1);
        int64_t OW = gI64(cs, "OUT_W", (W + 2 * PW - DW * (KW - 1) - 1) / SW + 1);
        int64_t subpixD = gI64(cs, "SUBPIX_D", 1), subpixH = gI64(cs, "SUBPIX_H", 1), subpixW = gI64(cs, "SUBPIX_W", 1);
        int64_t subpixYD = gI64(cs, "SUBPIX_YD", 0), subpixYH = gI64(cs, "SUBPIX_YH", 0), subpixYW = gI64(cs, "SUBPIX_YW", 0);
        bool isSubpix = (subpixW > 1);
        int64_t hw = OD * OH * OW;
        bool hasWs = gBool(cs, "HAS_WS", false);
        std::string ep1 = gStr(cs, "EP_OP1", (actKind == "relu") ? "relu" : "none").str();
        std::string ep2 = gStr(cs, "EP_OP2", "none").str();
        std::string layout = gStr(cs, "LAYOUT", gStr(conv, "layout", "nhwc")).str(), regime = "implicit_gemm_im2col";
        int64_t cbm = 128, cbn = 112, cbk = (inBytes == 4) ? 32 : 64, ckSub = cbk, cl1 = 4, cl0c = 2;
        bool is1x1 = (!isSubpix && groups == 1 && KD == 1 && KH == 1 && KW == 1 && SD == 1 && SH == 1 && SW == 1 && PD == 0 && PH == 0 && PW == 0 && OD == D && OH == H && OW == W);
        int64_t tpi = (H / 2) * (W / 2);
        bool canWino = (!isSubpix && layout == "nchw" && hasWs && groups == 1 && inBytes == 2 && KD == 1 && D == 1 && KH == 3 && KW == 3 &&
                        SH == 1 && SW == 1 && PH == 1 && PW == 1 && DH == 1 && DW == 1 &&
                        (H % 2 == 0) && (W % 2 == 0) && tpi > 0 && (784 % tpi == 0) && Ci >= 128 && (Ci % 64 == 0) && ep2 == "none");
        if (is1x1 && layout == "nchw" && (inBytes == 2 || inBytes == 4)) {
          regime = "direct_1x1_gemm";
          cbm = (inBytes == 4) ? 128 : 256;
          cbn = (inBytes == 4) ? 256 : ((hw % 112 == 0) ? 112 : 128);
          cl1 = 8; cl0c = (2 * cbm * cbn * 4 <= kL0CCeilingBytes) ? 2 : 1;
        } else if (canWino) {
          regime = "winograd_f2x2_3x3"; cbm = 256; cbn = 112; cbk = 64; ckSub = 64; cl1 = 8; cl0c = 2;
        } else if (!isSubpix && layout == "nchw" && groups == 1 && !hasBias && inBytes == 2 && KD == 1 && KH == 7 && KW == 7 && SH == 2 && SW == 2 && PH == 3 && PW == 3 && DH == 1 && DW == 1 && Ci == 3 && H == 224 && W == 224) {
          regime = "pre_dot_ub_7x7_s2"; cbm = 64; cbn = 448; cbk = 160; ckSub = 32; cl1 = 3;
        } else if (!isSubpix && layout == "nchw" && groups == 1 && inBytes == 2 && KD == 1 && D == 1 && KH == 3 && KW == 3 && SH == 1 && SW == 1 && PH == 1 && PW == 1 && DH == 1 && DW == 1 && Ci >= 64 && (Ci % 64 == 0) && (hw % 112 == 0) && ep2 == "none") {
          regime = "pre_dot_ub_3x3_bn224"; cbm = 256; cbn = (hw % 224 == 0 && 112 % OW == 0 && W <= 64) ? 224 : 112; cbk = 144; ckSub = 48; cl1 = (cbn == 224) ? 3 : 4; cl0c = (cbn == 224) ? 1 : 2;
        } else if (!isSubpix && layout == "nchw" && groups == 1 && inBytes == 2 && KD == 1 && D == 1 && KH == 3 && KW == 3 && DH == 1 && DW == 1 && (Ci % 16 == 0) && (OW * 2 <= 128) && (hw % (2 * OW) == 0) && (hw % 112 == 0) && ep2 == "none") {
          regime = "pre_dot_ub_3x3_k144"; cbm = 256; cbn = 112; cbk = 144; ckSub = 48;
        } else if (layout == "nchw" && (inBytes == 4 || inBytes == 2)) {
          regime = "universal_conv_nd_pre_dot"; cbm = (CoG <= 64) ? 64 : 128; cbn = 256; cbk = (inBytes == 4) ? 32 : 64; ckSub = cbk; cl1 = 6; cl0c = 2;
        }
        fn->setAttr("ascend950.conv_plan", b.getDictionaryAttr({
            b.getNamedAttr("regime", b.getStringAttr(regime)), b.getNamedAttr("layout", b.getStringAttr(layout)),
            b.getNamedAttr("d", b.getI64IntegerAttr(D)), b.getNamedAttr("h", b.getI64IntegerAttr(H)), b.getNamedAttr("w", b.getI64IntegerAttr(W)),
            b.getNamedAttr("ci", b.getI64IntegerAttr(Ci)), b.getNamedAttr("ci_g", b.getI64IntegerAttr(CiG)), b.getNamedAttr("co_g", b.getI64IntegerAttr(CoG)),
            b.getNamedAttr("groups", b.getI64IntegerAttr(groups)),
            b.getNamedAttr("kd", b.getI64IntegerAttr(KD)), b.getNamedAttr("kh", b.getI64IntegerAttr(KH)), b.getNamedAttr("kw", b.getI64IntegerAttr(KW)),
            b.getNamedAttr("sd", b.getI64IntegerAttr(SD)), b.getNamedAttr("sh", b.getI64IntegerAttr(SH)), b.getNamedAttr("sw", b.getI64IntegerAttr(SW)),
            b.getNamedAttr("pd", b.getI64IntegerAttr(PD)), b.getNamedAttr("ph", b.getI64IntegerAttr(PH)), b.getNamedAttr("pw", b.getI64IntegerAttr(PW)),
            b.getNamedAttr("dd", b.getI64IntegerAttr(DD)), b.getNamedAttr("dh", b.getI64IntegerAttr(DH)), b.getNamedAttr("dw", b.getI64IntegerAttr(DW)),
            b.getNamedAttr("od", b.getI64IntegerAttr(OD)), b.getNamedAttr("oh", b.getI64IntegerAttr(OH)), b.getNamedAttr("ow", b.getI64IntegerAttr(OW)),
            b.getNamedAttr("subpix_d", b.getI64IntegerAttr(subpixD)), b.getNamedAttr("subpix_h", b.getI64IntegerAttr(subpixH)), b.getNamedAttr("subpix_w", b.getI64IntegerAttr(subpixW)),
            b.getNamedAttr("subpix_yd", b.getI64IntegerAttr(subpixYD)), b.getNamedAttr("subpix_yh", b.getI64IntegerAttr(subpixYH)), b.getNamedAttr("subpix_yw", b.getI64IntegerAttr(subpixYW)),
            b.getNamedAttr("bm", b.getI64IntegerAttr(cbm)), b.getNamedAttr("bn", b.getI64IntegerAttr(cbn)), b.getNamedAttr("bk", b.getI64IntegerAttr(cbk)),
            b.getNamedAttr("k_sub", b.getI64IntegerAttr(ckSub)), b.getNamedAttr("l1_stages", b.getI64IntegerAttr(cl1)), b.getNamedAttr("l0c_stages", b.getI64IntegerAttr(cl0c)),
            b.getNamedAttr("has_bias", b.getBoolAttr(hasBias)), b.getNamedAttr("fuse_relu", b.getBoolAttr(actKind == "relu" || ep1 == "relu")),
            b.getNamedAttr("ep_op1", b.getStringAttr(ep1)), b.getNamedAttr("ep_op2", b.getStringAttr(ep2)),
            b.getNamedAttr("decision_branch", b.getStringAttr(regime + "_" + layout)),
        }));
      }
    }
  }
};
} // namespace
std::unique_ptr<Pass> mlir::tenon::ascend950::createAscend950L2TileAndSchedulePass() { return std::make_unique<Ascend950L2TileAndSchedulePass>(); }
