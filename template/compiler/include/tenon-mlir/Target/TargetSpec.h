#ifndef TENON_MLIR_TARGET_TARGETSPEC_H
#define TENON_MLIR_TARGET_TARGETSPEC_H

#include "llvm/ADT/StringRef.h"
#include <cstdint>
#include <optional>

namespace mlir::tenon {

inline constexpr llvm::StringLiteral kSupportedTargetCliList =
    "amd|mi210|m1|hygon_dcu|ascend_910b3|ascend_950dt|nv_pro6000|nv_a100";
inline constexpr llvm::StringLiteral kSupportedTargetNames =
    "amd, mi210, m1, hygon_dcu, ascend_910b3, ascend_950dt, nv_pro6000, nv_a100";

struct MmaAtomSelection {
  llvm::StringRef atomId;
  int64_t tileM;
  int64_t tileN;
  int64_t tileK;
};

struct TargetSpec {
  llvm::StringRef name;
  int64_t collectiveWidth;
  int64_t occupancyCliffBytes;
  int64_t hardSramBytes;
  int64_t computeUnits;
  int64_t vectorUnits;
  int64_t l1Bytes;
  int64_t l0aBytes;
  int64_t l0bBytes;
  int64_t l0cBytes;
  int64_t ubBytes;
  int64_t maxEventIdsPerPair;
  bool opaqueMmaReg;
  bool nonFifoMmaPipe;
  bool disaggregatedAicAiv;
  llvm::StringRef syncKind;
  llvm::StringRef swizzleMode;
  int64_t swizzleBits;
  int64_t sramBanks;
  llvm::StringRef spaceA;
  llvm::StringRef spaceB;
  llvm::StringRef sramSpace;
};

inline std::optional<TargetSpec> lookupTargetSpec(llvm::StringRef target) {
  if (target == "amd") {
    return TargetSpec{
        "amd",
        /*collectiveWidth=*/64,
        /*occupancyCliffBytes=*/32768,
        /*hardSramBytes=*/65536,
        /*computeUnits=*/304,
        /*vectorUnits=*/304,
        /*l1Bytes=*/32768,
        /*l0aBytes=*/0,
        /*l0bBytes=*/0,
        /*l0cBytes=*/0,
        /*ubBytes=*/65536,
        /*maxEventIdsPerPair=*/16,
        /*opaqueMmaReg=*/false,
        /*nonFifoMmaPipe=*/false,
        /*disaggregatedAicAiv=*/false,
        /*syncKind=*/"s_waitcnt_barrier",
        /*swizzleMode=*/"pad4",
        /*swizzleBits=*/0,
        /*sramBanks=*/32,
        /*spaceA=*/"lds",
        /*spaceB=*/"lds",
        /*sramSpace=*/"lds",
    };
  }
  if (target == "amd_mi210" || target == "mi210") {
    return TargetSpec{
        "amd_mi210",
        /*collectiveWidth=*/64,
        /*occupancyCliffBytes=*/32768,
        /*hardSramBytes=*/65536,
        /*computeUnits=*/104,
        /*vectorUnits=*/104,
        /*l1Bytes=*/16384,
        /*l0aBytes=*/0,
        /*l0bBytes=*/0,
        /*l0cBytes=*/0,
        /*ubBytes=*/65536,
        /*maxEventIdsPerPair=*/16,
        /*opaqueMmaReg=*/false,
        /*nonFifoMmaPipe=*/false,
        /*disaggregatedAicAiv=*/false,
        /*syncKind=*/"s_waitcnt_barrier",
        /*swizzleMode=*/"pad4",
        /*swizzleBits=*/0,
        /*sramBanks=*/32,
        /*spaceA=*/"lds",
        /*spaceB=*/"lds",
        /*sramSpace=*/"lds",
    };
  }
  if (target == "m1") {
    return TargetSpec{
        "m1",
        /*collectiveWidth=*/32,
        /*occupancyCliffBytes=*/16384,
        /*hardSramBytes=*/32768,
        /*computeUnits=*/32,
        /*vectorUnits=*/32,
        /*l1Bytes=*/0,
        /*l0aBytes=*/0,
        /*l0bBytes=*/0,
        /*l0cBytes=*/0,
        /*ubBytes=*/32768,
        /*maxEventIdsPerPair=*/8,
        /*opaqueMmaReg=*/true,
        /*nonFifoMmaPipe=*/false,
        /*disaggregatedAicAiv=*/false,
        /*syncKind=*/"tg_barrier",
        /*swizzleMode=*/"xor8",
        /*swizzleBits=*/3,
        /*sramBanks=*/32,
        /*spaceA=*/"threadgroup",
        /*spaceB=*/"threadgroup",
        /*sramSpace=*/"threadgroup",
    };
  }
  if (target == "hygon_dcu") {
    return TargetSpec{
        "hygon_dcu",
        /*collectiveWidth=*/64,
        /*occupancyCliffBytes=*/32768,
        /*hardSramBytes=*/65536,
        /*computeUnits=*/80,
        /*vectorUnits=*/80,
        /*l1Bytes=*/16384,
        /*l0aBytes=*/0,
        /*l0bBytes=*/0,
        /*l0cBytes=*/0,
        /*ubBytes=*/65536,
        /*maxEventIdsPerPair=*/16,
        /*opaqueMmaReg=*/false,
        /*nonFifoMmaPipe=*/true,
        /*disaggregatedAicAiv=*/false,
        /*syncKind=*/"s_waitcnt_barrier",
        /*swizzleMode=*/"pad4",
        /*swizzleBits=*/0,
        /*sramBanks=*/32,
        /*spaceA=*/"lds",
        /*spaceB=*/"lds",
        /*sramSpace=*/"lds",
    };
  }
  if (target == "ascend_910b3") {
    return TargetSpec{
        "ascend_910b3",
        /*collectiveWidth=*/16,
        /*occupancyCliffBytes=*/131072,
        /*hardSramBytes=*/196608,
        /*computeUnits=*/20,
        /*vectorUnits=*/40,
        /*l1Bytes=*/524288,
        /*l0aBytes=*/65536,
        /*l0bBytes=*/65536,
        /*l0cBytes=*/131072,
        /*ubBytes=*/196608,
        /*maxEventIdsPerPair=*/4,
        /*opaqueMmaReg=*/false,
        /*nonFifoMmaPipe=*/false,
        /*disaggregatedAicAiv=*/true,
        /*syncKind=*/"set_wait_flag_ffts",
        /*swizzleMode=*/"none",
        /*swizzleBits=*/0,
        /*sramBanks=*/16,
        /*spaceA=*/"l1_fractal_zz",
        /*spaceB=*/"l1_fractal_zn",
        /*sramSpace=*/"ub",
    };
  }
  if (target == "ascend_950dt") {
    return TargetSpec{
        "ascend_950dt",
        /*collectiveWidth=*/16,
        /*occupancyCliffBytes=*/110592,
        /*hardSramBytes=*/253952,
        /*computeUnits=*/32,
        /*vectorUnits=*/64,
        /*l1Bytes=*/524288,
        /*l0aBytes=*/65536,
        /*l0bBytes=*/65536,
        /*l0cBytes=*/262144,
        /*ubBytes=*/253952,
        /*maxEventIdsPerPair=*/8,
        /*opaqueMmaReg=*/false,
        /*nonFifoMmaPipe=*/false,
        /*disaggregatedAicAiv=*/true,
        /*syncKind=*/"asc_sync_intra_lock",
        /*swizzleMode=*/"none",
        /*swizzleBits=*/0,
        /*sramBanks=*/16,
        /*spaceA=*/"l1_fractal_zz",
        /*spaceB=*/"l1_fractal_zn",
        /*sramSpace=*/"ub",
    };
  }
  if (target == "nv_pro6000") {
    return TargetSpec{
        "nv_pro6000",
        /*collectiveWidth=*/32,
        /*occupancyCliffBytes=*/50176,
        /*hardSramBytes=*/101376,
        /*computeUnits=*/188,
        /*vectorUnits=*/188,
        /*l1Bytes=*/102400,
        /*l0aBytes=*/0,
        /*l0bBytes=*/0,
        /*l0cBytes=*/0,
        /*ubBytes=*/101376,
        /*maxEventIdsPerPair=*/8,
        /*opaqueMmaReg=*/false,
        /*nonFifoMmaPipe=*/false,
        /*disaggregatedAicAiv=*/false,
        /*syncKind=*/"tma_mbarrier_syncthreads",
        /*swizzleMode=*/"xor8",
        /*swizzleBits=*/3,
        /*sramBanks=*/32,
        /*spaceA=*/"shared",
        /*spaceB=*/"shared",
        /*sramSpace=*/"shared",
    };
  }
  if (target == "nv_a100") {
    return TargetSpec{
        "nv_a100",
        /*collectiveWidth=*/32,
        /*occupancyCliffBytes=*/82944,
        /*hardSramBytes=*/166912,
        /*computeUnits=*/108,
        /*vectorUnits=*/108,
        /*l1Bytes=*/167936,
        /*l0aBytes=*/0,
        /*l0bBytes=*/0,
        /*l0cBytes=*/0,
        /*ubBytes=*/166912,
        /*maxEventIdsPerPair=*/8,
        /*opaqueMmaReg=*/false,
        /*nonFifoMmaPipe=*/false,
        /*disaggregatedAicAiv=*/false,
        /*syncKind=*/"cp_async_syncthreads",
        /*swizzleMode=*/"xor8",
        /*swizzleBits=*/3,
        /*sramBanks=*/32,
        /*spaceA=*/"shared",
        /*spaceB=*/"shared",
        /*sramSpace=*/"shared",
    };
  }
  return std::nullopt;
}

inline std::optional<MmaAtomSelection> selectMmaAtom(llvm::StringRef target,
                                                     llvm::StringRef dtype) {
  if (target == "amd" || target == "amd_mi210" || target == "mi210") {
    if (dtype == "f16_f32")
      return MmaAtomSelection{target == "amd" ? "amd_cdna3_mfma_f16_16x16x16"
                                              : "amd_cdna2_mfma_f16_16x16x16",
                              16, 16, 16};
    if (dtype == "bf16_f32")
      return MmaAtomSelection{target == "amd" ? "amd_cdna3_mfma_bf16_16x16x16"
                                              : "amd_cdna2_mfma_bf16_16x16x16",
                              16, 16, 16};
    if (dtype == "i8_i32" && target == "amd")
      return MmaAtomSelection{"amd_cdna4_mfma_i8_16x16x64", 16, 16, 64};
    return std::nullopt;
  }
  if (target == "m1") {
    if (dtype == "f16_f32")
      return MmaAtomSelection{"m1_sgmm_f16_8x8x8", 8, 8, 8};
    if (dtype == "f32_f32")
      return MmaAtomSelection{"m1_sgmm_f32_8x8x8", 8, 8, 8};
    return std::nullopt;
  }
  if (target == "hygon_dcu") {
    if (dtype == "f16_f32")
      return MmaAtomSelection{"hygon_gfx936_mmac_f16_16x16x16", 16, 16, 16};
    if (dtype == "bf16_f32")
      return MmaAtomSelection{"hygon_gfx936_mmac_bf16_16x16x16", 16, 16, 16};
    return std::nullopt;
  }
  if (target == "ascend_910b3") {
    if (dtype == "f16_f32")
      return MmaAtomSelection{"ascend910b3_cube_f16_16x16x16", 16, 16, 16};
    if (dtype == "i8_i32")
      return MmaAtomSelection{"ascend910b3_cube_i8_16x16x32", 16, 16, 32};
    return std::nullopt;
  }
  if (target == "ascend_950dt") {
    if (dtype == "bf16_f32")
      return MmaAtomSelection{"ascend950dt_cube_bf16_16x16x16", 16, 16, 16};
    if (dtype == "f16_f32")
      return MmaAtomSelection{"ascend950dt_cube_f16_16x16x16", 16, 16, 16};
    if (dtype == "f32_f32")
      return MmaAtomSelection{"ascend950dt_cube_f32_16x16x8", 16, 16, 8};
    if (dtype == "i8_i32")
      return MmaAtomSelection{"ascend950dt_cube_i8_16x16x32", 16, 16, 32};
    if (dtype == "fp8_f32")
      return MmaAtomSelection{"ascend950dt_cube_fp8_16x16x32", 16, 16, 32};
    return std::nullopt;
  }
  if (target == "nv_pro6000") {
    if (dtype == "f16_f32")
      return MmaAtomSelection{"nv_sm120_mma_f16_16x8x16", 16, 8, 16};
    if (dtype == "bf16_f32")
      return MmaAtomSelection{"nv_sm120_mma_bf16_16x8x16", 16, 8, 16};
    if (dtype == "i8_i32")
      return MmaAtomSelection{"nv_sm120_mma_i8_16x8x32", 16, 8, 32};
    return std::nullopt;
  }
  if (target == "nv_a100") {
    if (dtype == "f16_f32")
      return MmaAtomSelection{"nv_sm80_mma_f16_16x8x16", 16, 8, 16};
    if (dtype == "bf16_f32")
      return MmaAtomSelection{"nv_sm80_mma_bf16_16x8x16", 16, 8, 16};
    if (dtype == "i8_i32")
      return MmaAtomSelection{"nv_sm80_mma_i8_16x8x32", 16, 8, 32};
    return std::nullopt;
  }
  return std::nullopt;
}

inline int64_t elemBytesForDtype(llvm::StringRef dtype) {
  if (dtype == "i8_i32" || dtype == "fp8_f32")
    return 1;
  if (dtype == "f32_f32")
    return 4;
  return 2; // f16_f32, bf16_f32
}

inline int64_t ubSimtReserveBytes(llvm::StringRef target,
                                            int64_t simtThreads) {
  if (target == "ascend_950dt" && simtThreads > 0)
    return 32768;
  return 0;
}

inline int64_t ubUsableBytes(const TargetSpec &spec,
                                       int64_t simtThreads = 0) {
  return spec.ubBytes - ubSimtReserveBytes(spec.name, simtThreads);
}

inline bool isPowerOfTwo(int64_t v) { return v > 0 && (v & (v - 1)) == 0; }

} // namespace mlir::tenon

#endif // TENON_MLIR_TARGET_TARGETSPEC_H
