#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace tenon::amd {

enum class AmdArch : uint8_t {
  Gfx90a = 0, // AMD Instinct MI210 (CDNA2)
  Gfx942 = 1, // AMD Instinct MI300X (CDNA3)
};

struct AmdTargetSpec {
  AmdArch arch = AmdArch::Gfx90a;
  std::string_view arch_name;      // "gfx90a" | "gfx942"
  std::string_view hardware_name;  // "AMD Instinct MI210" | "AMD Instinct MI300X"
  std::string_view isa_family;     // "CDNA2" | "CDNA3"
  int64_t wave_size = 64;
  int64_t compute_units = 104;
  int64_t xcd_count = 1;
  int64_t cus_per_xcd = 104;
  int64_t hard_lds_bytes = 65536;
  int64_t occupancy_cliff_bytes = 32768;
  int64_t lds_banks = 32;
  int64_t l2_cache_bytes = 8 * 1024 * 1024;
  int64_t max_threads_per_wg = 1024;
  int64_t max_vgprs_per_thread = 256;
  int64_t mfma_m = 16;
  int64_t mfma_n = 16;
  int64_t mfma_k = 16;
  std::string_view mfma_f16_atom = "amd_cdna_mfma_f16_16x16x16";
  std::string_view mfma_bf16_atom = "amd_cdna_mfma_bf16_16x16x16";
  std::string_view mfma_f16_intrinsic = "__builtin_amdgcn_mfma_f32_16x16x16f16";
  std::string_view mfma_bf16_intrinsic = "__builtin_amdgcn_mfma_f32_16x16x16bf16_1k";
  int64_t mfma32_m = 32;
  int64_t mfma32_n = 32;
  int64_t mfma32_k = 8;
  std::string_view mfma32_f16_atom = "amd_cdna_mfma_f16_32x32x8";
  std::string_view mfma32_bf16_atom = "amd_cdna_mfma_bf16_32x32x8";
  std::string_view mfma32_f16_intrinsic = "__builtin_amdgcn_mfma_f32_32x32x8f16";
  std::string_view mfma32_bf16_intrinsic = "__builtin_amdgcn_mfma_f32_32x32x8bf16_1k";
  std::string_view swizzle_mode = "xor8";
  std::string_view sync_kind = "s_waitcnt_barrier";
  bool has_fp8_mfma = false;
  bool has_async_global_to_lds = true;
  bool supports_xcd_swizzle = false;
  double empirical_fp16_tflops = 128.26; // Measured on live MI210; 0.0 if hardware_pending
  double empirical_hbm_gbs = 1266.93;    // Measured on live MI210; 0.0 if hardware_pending
  int64_t mfma_fp8_k = 0;
  std::string_view mfma_fp8_atom;
  std::string_view mfma_fp8_intrinsic;
};

std::optional<AmdTargetSpec> lookup_amd_target_spec(std::string_view name);
std::string normalize_amd_arch_name(std::string_view name);

// Canonical 32-bank LDS XOR swizzle index (rows in power-of-two width >= 8 halfs).
inline int64_t lds_xor_swizzle_offset(int64_t row, int64_t col, int64_t ld,
                                      int64_t elem_bytes) {
  const int64_t chunk_elems = (elem_bytes == 2) ? 8 : 4;
  if (ld >= chunk_elems * 2 && (ld & (ld - 1)) == 0) {
    const int64_t mask = (ld / chunk_elems) - 1;
    return row * ld + (col ^ ((row & mask) * chunk_elems));
  }
  return row * (ld + (elem_bytes == 2 ? 4 : 2)) + col;
}

} // namespace tenon::amd
