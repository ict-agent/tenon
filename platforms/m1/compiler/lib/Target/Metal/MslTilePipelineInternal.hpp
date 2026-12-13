#pragma once

#include "MslBuilder.hpp"
#include "MslExprEmitter.hpp"
#include "MslTilePipelineTranslator.hpp"
#include "tenon-mlir/Passes/ScheduleUtils.h"

#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/TypeUtilities.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"

#include <climits>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace tenon::m1::detail::tile_pipeline {

constexpr uint32_t kThreeTgCliffBytes = 10922u;
constexpr uint32_t kOccupancyCliffBytes = 16384u;
constexpr uint32_t kSinglePassSoftCapBytes = 21504u;
constexpr uint32_t kDoubleBufSoftCapBytes = 28672u;
constexpr uint32_t kHardMaxSramBytes = 32768u;
constexpr uint32_t kMaxSgmmFragsPerSg = 16u;

struct TileAblationFlags {
  bool disableRegAcc = false;
  bool disableHwTrans = false;
  bool disableVec4Stage = false;
  bool disableSimdReduce = false;
  bool disableSplitK = false;
  bool disableDoubleBuf = false;

  static TileAblationFlags fromEnv() {
    auto flagOn = [](const char *name) {
      const char *v = std::getenv(name);
      return v && v[0] != '\0' && v[0] != '0';
    };
    TileAblationFlags f;
    f.disableRegAcc = flagOn("TENON_M1_TILE_DISABLE_REG_ACC");
    f.disableHwTrans = flagOn("TENON_M1_TILE_DISABLE_HW_TRANS");
    f.disableVec4Stage = flagOn("TENON_M1_TILE_DISABLE_VEC4_STAGE");
    f.disableSimdReduce = flagOn("TENON_M1_TILE_DISABLE_SIMD_REDUCE");
    f.disableSplitK = flagOn("TENON_M1_TILE_DISABLE_SPLIT_K");
    f.disableDoubleBuf = flagOn("TENON_M1_TILE_DISABLE_DOUBLE_BUF");
    return f;
  }
};

struct SmemRange {
  uint32_t lo = 0u;
  uint32_t hi = 0u;
  bool overlaps(uint32_t a, uint32_t b) const {
    return lo < hi && a < hi && lo < b;
  }
};

enum class TileLayoutKind : uint8_t {
  Scalar,
  RowOwned1D,
  RowOwned2D,
  RowOwned2DHalf,
  FlatLinear,
};

struct TileLayout {
  TileLayoutKind kind = TileLayoutKind::Scalar;
  int64_t dim0 = 1;
  int64_t dim1 = 1;
  int64_t rowsPerSg = 1;
  int64_t colsPerLane = 1;
  int64_t vecC = 1;
  int64_t rowsPerHalf = 1;
  int64_t qCnt = 1;

  bool operator==(const TileLayout &o) const {
    return kind == o.kind && dim0 == o.dim0 && dim1 == o.dim1 &&
           vecC == o.vecC && qCnt == o.qCnt;
  }
  bool operator!=(const TileLayout &o) const { return !(*this == o); }
};

struct SgmmStepPlan {
  bool useSgmm = false;
  bool use2DSubtile = false;
  bool mmaF16 = false;
  bool useMma2 = false;
  bool aTransInSmem = false;
  bool bTransInSmem = false;
  bool bTransOnWrite = false;
  bool aPreloaded = false;
  uint32_t M = 0, N = 0, K = 0;
  uint32_t mStep = 0, nStep = 0, kStep = 0;
  uint32_t sgM = 1, sgN = 1, tm = 1, tn = 1;
  uint32_t activeSg = 0;
  uint32_t splitK = 1;
  uint32_t padA = 0, padB = 0, aLd = 0, bLd = 0, cLd = 0;
  uint32_t abBytes = 0, cBytes = 0, neededBytes = 0;
};

struct SgmmFragInfo {
  std::string varName;
  SgmmStepPlan plan;
  bool inPlaceLoopAcc = false;
  mlir::Value pendingRowScaleVec;
  bool isMma2 = false;
  mlir::Value pendingRowAddVec;
  mlir::tenon::hl::LoadOp fusedBiasLoad;
};

struct PreloadedLhsInfo {
  std::string varName;
  SgmmStepPlan plan;
  uint32_t kTiles = 0;
};

struct ForPreloadLhsSpec {
  mlir::Value lhsVal;
  SgmmStepPlan plan;
  uint32_t aLdFull = 0;
  uint32_t aPreloadBytes = 0;
};

struct ColUpperBound {
  int64_t colConst = 0;
  std::string colBaseExpr;
  std::string boundExpr;
  bool inclusive = false;
};

struct RowContig2DInfo {
  bool ok = false;
  std::string colStrideExpr;
  bool colStrideIsOne = false;
  int64_t colConst = 0;
  bool hasLinearRowStride = false;
  std::string rowStrideExpr;
  std::optional<int64_t> rowStrideConst;
  llvm::SmallVector<ColUpperBound, 2> colBounds;
  std::function<std::string(const std::string &, const std::string &)> rowBaseFn;
  std::function<std::string(const std::string &, const std::string &)> rowMaskFn;
  bool hasRowMask = false;
  bool rowMaskConvex = true;
  std::string otherExpr;
};

struct ForSgmmAccPlan {
  bool eligible = false;
  SgmmStepPlan plan;
  bool isRowScaled = false;
  mlir::Operation *scaleMulOp = nullptr;
  mlir::Value rowScaleVec;
  llvm::DenseSet<mlir::Operation *> chainOps;
  llvm::DenseMap<mlir::Operation *, bool> dotAddfFlip;
};

struct ForDoubleBufPlan {
  bool eligible = false;
  size_t accIdx = 0;
  mlir::tenon::hl::DotOp dotOp;
  mlir::Value lhsVal;
  mlir::Value rhsVal;
  SgmmStepPlan plan;
  uint32_t bufStrideBytes = 0;
  uint32_t sbByteOff = 0;
  int64_t stepConst = 0;
  // false: single SRAM buffer + register prefetch (keeps the pool under the
  // occupancy cliff when two buffers would cross it).
  bool pingPong = true;
  // false: direct GMEM->SMEM staging without prefetch registers (avoids
  // register spills for gather operands with high accumulator pressure).
  bool usePrefetch = true;
  // true: ForOp result stays in SGMM fragments for direct register epilogue.
  bool directStore = false;
  // true: read-only RowContig2D LHS is loaded directly from device memory in
  // MMA, eliminating sa staging and freeing SRAM for sb double-buffering.
  bool directA = false;
};

// Bounds already proven by a runtime guard around a staged GMEM load.
// Cols: column/K bounds and unit column stride proven; row masks still
// checked per vector. All: every mask proven.
enum class MaskProof : uint8_t { None, Cols, All };

struct LayoutElemCtx {
  std::string qExpr;
  std::string irExpr;
  std::string linExpr;
  llvm::SmallVector<std::string, 4> coords;
  bool rowMatchesLayout = true;
  TileLayoutKind layoutKind = TileLayoutKind::FlatLinear;
};

struct PrefetchPlan {
  bool isVec4 = false;
  bool transposeWrite = false;
  std::string regVar;
  std::string stgTy;
  std::string stgV4;
  int64_t R = 0, C = 0;
  int64_t qVecs = 0;
  int64_t totalVecs = 0;
  bool exact = false;
  uint32_t ld = 0;
  mlir::Type matTy;
};

uint32_t elemSmemBytes(mlir::Type elemTy);
std::string elemSmemMslType(mlir::Type elemTy);
uint32_t alignUp16U32(uint32_t bytes);
bool isZeroConstTensor(mlir::Value v);
bool isInlineIndexCandidateOp(mlir::Operation *op);
llvm::SmallVector<std::string, 4>
decomposeFlatIndex(const std::string &linExpr, llvm::ArrayRef<int64_t> shape);
std::string toUintExpr(const std::string &coord);
std::string composeFlatIndex(llvm::ArrayRef<std::string> coords,
                             llvm::ArrayRef<int64_t> shape);
SgmmStepPlan planDotStep(int64_t m64, int64_t n64, int64_t k64, bool lhsF16,
                         bool rhsF16, bool transA, bool transB, uint32_t numSg,
                         uint32_t maxPoolBytes, bool aPreloaded = false,
                         uint32_t forcedSplitK = 1u,
                         bool disableHwTrans = false);
bool extractRowBroadcast1D(mlir::Value v, mlir::Value &src1DOut,
                           int64_t &dimOut);

class TilePipelineEmitter {
public:
  TilePipelineEmitter(mlir::func::FuncOp funcOp, const CompileOptions &opts)
      : funcOp_(funcOp), opts_(opts) {}

  TranslateResult run();

private:
  mlir::func::FuncOp funcOp_;
  CompileOptions opts_;
  TileAblationFlags ablation_;
  bool fastMath_ = false;
  uint32_t numSg_ = 4u;
  uint32_t tgThreads_ = 128u;
  uint32_t poolBytes_ = 0u;
  uint32_t rowSmemElems_ = 0u;
  bool sawDot_ = false;
  bool sawSgmm_ = false;
  uint32_t statRegAccDots_ = 0u;
  uint32_t statHwTransDots_ = 0u;
  uint32_t statVec4Stages_ = 0u;
  uint32_t statSimdReduces_ = 0u;
  uint32_t statSplitKDots_ = 0u;
  uint32_t statDoubleBufLoops_ = 0u;
  BuiltinUsage builtins_;
  std::vector<ParamSlot> slots_;
  llvm::DenseSet<mlir::Operation *> foldedPermutes_;
  llvm::DenseSet<mlir::Operation *> fusedDotLoads_;
  llvm::DenseMap<mlir::Operation *, llvm::SmallVector<ForSgmmAccPlan, 4>>
      forAccPlans_;
  llvm::DenseMap<mlir::Operation *, uint32_t> dotSplitK_;
  llvm::DenseMap<mlir::Operation *, llvm::SmallVector<mlir::tenon::hl::LoadOp, 4>>
      hoistedLoopLoads_;
  llvm::DenseSet<mlir::Operation *> hoistedLoadSet_;
  llvm::DenseMap<mlir::Operation *, llvm::SmallVector<ForPreloadLhsSpec, 2>>
      forPreloadLhs_;
  llvm::DenseSet<mlir::Operation *> preloadLhsDotSet_;
  llvm::DenseMap<mlir::Operation *, ForDoubleBufPlan> forDoubleBuf_;
  llvm::DenseSet<mlir::Operation *> directStoreDots_;
  llvm::DenseSet<mlir::Operation *> fusedBiasLoads_;
  bool needFragCoords_ = false;
  mlir::Value cachedRowSmemVal_;
  bool rowSmemDirty_ = false;
  bool tileSmemReadPending_ = false;
  SmemRange tileSmemPendingA_;
  SmemRange tileSmemPendingB_;
  uint32_t tileSmemActiveEnd_ = 0u;
  mlir::Value cachedSaVal_;
  uint32_t cachedSaLd_ = 0u;
  bool cachedSaTrans_ = false;
  bool cachedSaF16_ = false;
  uint32_t cachedSaBytes_ = 0u;
  MslBuilder b_;
  int varCounter_ = 0;
  std::string error_;

  std::string freshVar(const std::string &prefix = "tv") {
    return prefix + std::to_string(varCounter_++);
  }

  void invalidateTileSmemCache() { cachedSaVal_ = mlir::Value(); }

  void emitBarrier() {
    b_.line("threadgroup_barrier(mem_flags::mem_threadgroup);");
    rowSmemDirty_ = false;
    tileSmemReadPending_ = false;
    tileSmemPendingA_ = SmemRange{};
    tileSmemPendingB_ = SmemRange{};
    tileSmemActiveEnd_ = 0u;
  }

  void ensureTileSmemFree() {
    if (tileSmemReadPending_)
      emitBarrier();
  }

  bool tileSmemRangeOverlaps(uint32_t lo, uint32_t hi) const {
    return tileSmemPendingA_.overlaps(lo, hi) ||
           tileSmemPendingB_.overlaps(lo, hi);
  }

  uint32_t tileSmemPendingMaxHi() const {
    return std::max(tileSmemPendingA_.hi, tileSmemPendingB_.hi);
  }

  void markTileSmemPending(uint32_t aLo, uint32_t aHi, uint32_t bLo = 0u,
                           uint32_t bHi = 0u) {
    tileSmemReadPending_ = (aLo < aHi) || (bLo < bHi);
    tileSmemPendingA_ = SmemRange{aLo, aHi};
    tileSmemPendingB_ = SmemRange{bLo, bHi};
    tileSmemActiveEnd_ = std::max(aHi, bHi);
  }

  void markTileSmemPendingAll(bool pending) {
    tileSmemReadPending_ = pending;
    tileSmemPendingA_ = pending ? SmemRange{0u, poolBytes_} : SmemRange{};
    tileSmemPendingB_ = SmemRange{};
    tileSmemActiveEnd_ = pending ? poolBytes_ : 0u;
  }

  uint32_t pickNonOverlappingSmemOff(uint32_t baseOff,
                                     uint32_t needBytes) const {
    if (needBytes == 0u)
      return baseOff;
    if (!tileSmemReadPending_)
      return (baseOff + needBytes <= poolBytes_) ? baseOff : UINT32_MAX;
    if (baseOff + needBytes <= poolBytes_ &&
        !tileSmemRangeOverlaps(baseOff, baseOff + needBytes))
      return baseOff;
    uint32_t hi = alignUp16U32(tileSmemPendingMaxHi());
    uint32_t cand2 = alignUp16U32(std::max(baseOff + needBytes, hi));
    if (cand2 + needBytes <= poolBytes_ &&
        !tileSmemRangeOverlaps(cand2, cand2 + needBytes))
      return cand2;
    uint32_t cand3 = std::max(baseOff, hi);
    if (cand3 + needBytes <= poolBytes_ &&
        !tileSmemRangeOverlaps(cand3, cand3 + needBytes))
      return cand3;
    return UINT32_MAX;
  }

  // Analysis & layout helpers (MslTilePipelineAnalysis.cpp)
  TileLayout layoutOf(mlir::Type ty) const;
  bool isPtrReadOnly(mlir::Value base) const;
  mlir::Value unwrapFoldedPermute(mlir::Value v, bool &transposed) const;
  SgmmStepPlan planForDot(mlir::tenon::hl::DotOp dot, uint32_t maxBytes,
                          bool aPreloaded = false,
                          uint32_t overrideSplitK = UINT32_MAX) const;
  static bool isPureInlineTensor(mlir::Value v, int depth = 0);
  bool shouldMaterializeDivRem(mlir::Operation *op) const;
  static bool valueDependsOnlyOutsideLoop(mlir::Value v, mlir::scf::ForOp forOp,
                                          int depth = 0);
  void analyzeForOpPlans(mlir::scf::ForOp forOp, uint32_t maxPoolBudget);
  void analyzeDotSplitK(uint32_t maxPoolBudget);
  void analyzeForOpPreloadLhs(mlir::scf::ForOp forOp, uint32_t maxPoolBudget);
  void analyzeKernelStructure();
  void declTileVar(mlir::Type valTy, const std::string &name);
  void emitLayoutLoop(mlir::Type ty,
                      const std::function<bool(const LayoutElemCtx &)> &body);
  std::string evalRow1DInCtx(
      mlir::Value src1D, const LayoutElemCtx &ctx,
      const llvm::DenseMap<mlir::Value, std::string> &env, bool &ok);
  std::string evalValueInCtx(
      mlir::Value v, llvm::ArrayRef<std::string> coords,
      const LayoutElemCtx &ctx, bool rowMatchesLayout,
      const llvm::DenseMap<mlir::Value, std::string> &env,
      const llvm::DenseSet<mlir::Value> &inlineVals,
      const llvm::DenseMap<mlir::Value, mlir::Value> &rowBroadcastSrc,
      bool &ok);
  bool analyzeRowContig2D(
      mlir::Value offsetVal, mlir::Value maskVal, mlir::Value otherVal,
      mlir::Type elemTy, const llvm::DenseMap<mlir::Value, std::string> &env,
      const llvm::DenseSet<mlir::Value> &inlineVals,
      const llvm::DenseMap<mlir::Value, mlir::Value> &rowBroadcastSrc,
      bool allowRowBroadcastInRowExpr, RowContig2DInfo &out);
  static std::string buildColVecGuard(const RowContig2DInfo &ci,
                                      const std::string &colBaseExpr,
                                      int64_t W);
  static std::string buildColElemGuard(const RowContig2DInfo &ci,
                                       const std::string &colExpr);
  void emitWriteTileToSmem(mlir::Type srcTy, const std::string &srcVar,
                           const std::string &smemPtr, int64_t c0, int64_t cEnd,
                           bool multiPass);
  void emitSmemRemap(
      mlir::Type srcTy, const std::string &srcVar, mlir::Type dstTy,
      const std::string &dstVar,
      const std::function<std::string(const LayoutElemCtx &)> &srcFlatFn);

  // SGMM DotOp, staging & double-buffered K-loop (MslTilePipelineDotEmitter.cpp)
  bool emitStageMatrixToSmem(
      mlir::Value matVal, bool isTransStorage, uint32_t rowStartStep,
      uint32_t colStartStep, const std::string &r0Var, const std::string &c0Var,
      bool loopR, bool loopC, uint32_t ld, const std::string &dstSmem,
      const std::string &stgTy,
      const llvm::DenseMap<mlir::Value, std::string> &env,
      const llvm::DenseSet<mlir::Value> &inlineVals,
      const llvm::DenseMap<mlir::Value, mlir::Value> &rowBroadcastSrc,
      MaskProof proof = MaskProof::None, bool transposeWrite = false);
  bool emitPrefetchLoadFromGmem(
      mlir::tenon::hl::LoadOp ldOp, uint32_t ld, const std::string &stgTy,
      const llvm::DenseMap<mlir::Value, std::string> &env,
      const llvm::DenseSet<mlir::Value> &inlineVals,
      const llvm::DenseMap<mlir::Value, mlir::Value> &rowBroadcastSrc,
      PrefetchPlan &pf, MaskProof proof = MaskProof::None,
      bool transposeWrite = false);
  void emitPrefetchStoreToSmem(const PrefetchPlan &pf,
                               const std::string &dstSmem);
  bool emitDirectStoreSgmmFrag(
      mlir::tenon::hl::StoreOp storeOp, const SgmmFragInfo &frag,
      const llvm::DenseMap<mlir::Value, std::string> &env,
      const llvm::DenseSet<mlir::Value> &inlineVals,
      const llvm::DenseMap<mlir::Value, mlir::Value> &rowBroadcastSrc);
  void emitSgmm2DMmaStep(const SgmmStepPlan &sp, const std::string &cfVar,
                         const std::string &saPtr, const std::string &sbPtr,
                         const PreloadedLhsInfo *preLhs = nullptr,
                         uint32_t k0Const = 0u);
  void emitSgmm2DMmaDirectAStep(
      const SgmmStepPlan &sp, const std::string &cfVar,
      const std::string &aBase, const RowContig2DInfo &ciA,
      const std::string &sbPtr, MaskProof aProof, bool aIdx32,
      bool isTail, const std::string &tailKExpr = "",
      const std::string &tailUbExpr = "");
  void materializeSgmmFrag(
      const SgmmFragInfo &frag, mlir::Type outTy, const std::string &dstVar,
      mlir::Value addAccVal,
      const llvm::DenseMap<mlir::Value, std::string> &env,
      const llvm::DenseSet<mlir::Value> &inlineVals,
      const llvm::DenseMap<mlir::Value, mlir::Value> &rowBroadcastSrc,
      bool &evalOk);
  void emitSgmmRowScaleStage(mlir::Value rowVec1D,
                             const llvm::DenseMap<mlir::Value, std::string> &env);
  void emitSgmmRowScaleApply(const SgmmFragInfo &frag);
  void emitSgmmRowScale(const SgmmFragInfo &frag, mlir::Value rowVec1D,
                        const llvm::DenseMap<mlir::Value, std::string> &env);
  bool canKeepFragForUsers(
      mlir::Value v, const SgmmStepPlan &sp, bool inPlaceLoopAcc,
      const std::vector<std::optional<SgmmFragInfo>> *yieldSgmmTargets) const;
  bool emitDotOp(
      mlir::tenon::hl::DotOp dotOp, llvm::DenseMap<mlir::Value, std::string> &env,
      const llvm::DenseSet<mlir::Value> &inlineVals,
      const llvm::DenseMap<mlir::Value, mlir::Value> &rowBroadcastSrc,
      llvm::DenseMap<mlir::Value, SgmmFragInfo> &sgmmFrags,
      const llvm::DenseMap<mlir::Value, PreloadedLhsInfo> &preloadedLhs,
      const std::vector<std::optional<SgmmFragInfo>> *yieldSgmmTargets);
  bool emitDotOpGeneralFallback(
      mlir::tenon::hl::DotOp dotOp, mlir::Value lhsVal, mlir::Value rhsVal,
      bool transA, bool transB, const SgmmStepPlan &sp,
      llvm::DenseMap<mlir::Value, std::string> &env,
      const llvm::DenseSet<mlir::Value> &inlineVals,
      const llvm::DenseMap<mlir::Value, mlir::Value> &rowBroadcastSrc);
  bool collectHoistedGatherIndex(
      mlir::scf::ForOp forOp, mlir::tenon::hl::LoadOp lhsLd,
      mlir::tenon::hl::LoadOp rhsLd, const SgmmStepPlan &sp,
      const llvm::DenseMap<mlir::Value, std::string> &env,
      const llvm::DenseSet<mlir::Value> &inlineVals,
      const llvm::DenseMap<mlir::Value, mlir::Value> &rowBroadcastSrc,
      llvm::DenseMap<mlir::Value, std::string> &hoisted);
  bool emitDoubleBufferedForOp(
      mlir::scf::ForOp forOp, const ForDoubleBufPlan &db,
      llvm::DenseMap<mlir::Value, std::string> &env,
      const llvm::DenseSet<mlir::Value> &inlineVals,
      const llvm::DenseMap<mlir::Value, mlir::Value> &rowBroadcastSrc,
      llvm::DenseMap<mlir::Value, SgmmFragInfo> &sgmmFrags);

  // Core block, reduction, scan, load/store emitters (MslTilePipelineTranslator.cpp)
  bool emitReduceOp(
      mlir::tenon::hl::ReduceOp redOp,
      llvm::DenseMap<mlir::Value, std::string> &env,
      const llvm::DenseSet<mlir::Value> &inlineVals,
      const llvm::DenseMap<mlir::Value, mlir::Value> &rowBroadcastSrc);
  bool emitScanOp(
      mlir::tenon::hl::ScanOp scOp,
      llvm::DenseMap<mlir::Value, std::string> &env,
      const llvm::DenseSet<mlir::Value> &inlineVals,
      const llvm::DenseMap<mlir::Value, mlir::Value> &rowBroadcastSrc);
  void assignValueToTarget(
      mlir::Type ty, const std::string &dstVar, mlir::Value srcVal,
      const llvm::DenseMap<mlir::Value, std::string> &env,
      const llvm::DenseSet<mlir::Value> &inlineVals,
      const llvm::DenseMap<mlir::Value, mlir::Value> &rowBroadcastSrc,
      bool &evalOk);
  bool emitLoadOp(
      mlir::tenon::hl::LoadOp loadOp,
      llvm::DenseMap<mlir::Value, std::string> &env,
      const llvm::DenseSet<mlir::Value> &inlineVals,
      const llvm::DenseMap<mlir::Value, mlir::Value> &rowBroadcastSrc);
  bool emitStoreOp(
      mlir::tenon::hl::StoreOp storeOp,
      const llvm::DenseMap<mlir::Value, std::string> &env,
      const llvm::DenseSet<mlir::Value> &inlineVals,
      const llvm::DenseMap<mlir::Value, mlir::Value> &rowBroadcastSrc);
  bool emitBlock(
      mlir::Block &block, llvm::DenseMap<mlir::Value, std::string> &env,
      llvm::DenseSet<mlir::Value> &inlineVals,
      llvm::DenseMap<mlir::Value, mlir::Value> &rowBroadcastSrc,
      llvm::DenseMap<mlir::Value, SgmmFragInfo> &sgmmFrags,
      const llvm::DenseMap<mlir::Value, PreloadedLhsInfo> &preloadedLhs,
      const std::vector<std::pair<std::string, mlir::Type>> *yieldTargets,
      const std::vector<std::optional<SgmmFragInfo>> *yieldSgmmTargets,
      const llvm::DenseMap<mlir::Operation *, std::pair<mlir::Value, mlir::Value>>
          *rowScaleMulMap = nullptr);
};

} // namespace tenon::m1::detail::tile_pipeline
