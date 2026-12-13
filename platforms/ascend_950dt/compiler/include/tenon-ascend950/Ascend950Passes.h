#pragma once
#include "mlir/Pass/Pass.h"
#include <cstdint>
#include <memory>
#include <string>

namespace mlir::tenon::ascend950 {
// Ascend 950DT (dav-3510) silicon memory constants (CANN 9.3.0 verified)
inline constexpr int64_t kUbSimdCeilingBytes = 253952;     // 248 KiB SIMD UB
inline constexpr int64_t kUbSimtCeilingBytes = 221184;     // 216 KiB SIMT UB (opt-in dyn_ubuf_size)
inline constexpr int64_t kUbSimtDefaultShmemBytes = 8192;  // 8 KiB default SHMEM_SZ
inline constexpr int64_t kL1CeilingBytes = 524288;         // 512 KiB L1 (__cbuf__)
inline constexpr int64_t kL0ACeilingBytes = 65536;         // 64 KiB L0A (__ca__)
inline constexpr int64_t kL0BCeilingBytes = 65536;         // 64 KiB L0B (__cb__)
inline constexpr int64_t kL0HalfStrideBytes = 32768;       // 32 KiB L0 half-buffer stride (Law 4)
inline constexpr int64_t kL0CCeilingBytes = 262144;        // 256 KiB L0C (__cc__)
inline constexpr int64_t kL2WorkingSetSwitchBytes = 64LL * 1024 * 1024;
inline constexpr int64_t kUbAlignBytes = 32, kNumAicCores = 32, kNumAivCores = 64, kDefaultSimtThreads = 256;

std::unique_ptr<mlir::Pass> createAscend950SemanticLiftPass();
std::unique_ptr<mlir::Pass> createAscend950RegionPartitionPass();
std::unique_ptr<mlir::Pass> createAscend950L2TileAndSchedulePass();
std::unique_ptr<mlir::Pass> createAscend950UbCapacityPass(std::string vectorMode = "auto");
std::unique_ptr<mlir::Pass> createAscend950GeneralVectorLowerPass(std::string vectorMode = "auto");
std::unique_ptr<mlir::Pass> createAscend950GeneralCubeLowerPass();
std::unique_ptr<mlir::Pass> createAscend950LayoutLatticePass(bool disableNzBridge = false);
std::unique_ptr<mlir::Pass> createAscend950ScheduleVerifierPass();
void registerAscend950Passes();
} // namespace mlir::tenon::ascend950
