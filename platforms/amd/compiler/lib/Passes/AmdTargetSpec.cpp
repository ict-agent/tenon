#include "tenon-amd/AmdTargetSpec.hpp"

#include <algorithm>
#include <cctype>

namespace tenon::amd {

namespace {

static std::string to_lower_ascii(std::string_view sv) {
  std::string out(sv);
  std::transform(out.begin(), out.end(), out.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return out;
}

static constexpr AmdTargetSpec kGfx90aSpec{
    /*arch=*/AmdArch::Gfx90a,
    /*arch_name=*/"gfx90a",
    /*hardware_name=*/"AMD Instinct MI210",
    /*isa_family=*/"CDNA2",
    /*wave_size=*/64,
    /*compute_units=*/104,
    /*xcd_count=*/1,
    /*cus_per_xcd=*/104,
    /*hard_lds_bytes=*/65536,
    /*occupancy_cliff_bytes=*/32768,
    /*lds_banks=*/32,
    /*l2_cache_bytes=*/8 * 1024 * 1024,
    /*max_threads_per_wg=*/1024,
    /*max_vgprs_per_thread=*/256,
    /*mfma_m=*/16,
    /*mfma_n=*/16,
    /*mfma_k=*/16,
    /*mfma_f16_atom=*/"amd_cdna2_mfma_f16_16x16x16",
    /*mfma_bf16_atom=*/"amd_cdna2_mfma_bf16_16x16x16",
    /*mfma_f16_intrinsic=*/"__builtin_amdgcn_mfma_f32_16x16x16f16",
    /*mfma_bf16_intrinsic=*/"__builtin_amdgcn_mfma_f32_16x16x16bf16_1k",
    /*mfma32_m=*/32,
    /*mfma32_n=*/32,
    /*mfma32_k=*/8,
    /*mfma32_f16_atom=*/"amd_cdna2_mfma_f16_32x32x8",
    /*mfma32_bf16_atom=*/"amd_cdna2_mfma_bf16_32x32x8",
    /*mfma32_f16_intrinsic=*/"__builtin_amdgcn_mfma_f32_32x32x8f16",
    /*mfma32_bf16_intrinsic=*/"__builtin_amdgcn_mfma_f32_32x32x8bf16_1k",
    /*swizzle_mode=*/"xor8",
    /*sync_kind=*/"s_waitcnt_barrier",
    /*has_fp8_mfma=*/false,
    /*has_async_global_to_lds=*/true,
    /*supports_xcd_swizzle=*/false,
    /*empirical_fp16_tflops=*/128.26,
    /*empirical_hbm_gbs=*/1266.93,
    /*mfma_fp8_k=*/0,
    /*mfma_fp8_atom=*/"",
    /*mfma_fp8_intrinsic=*/"",
};

static constexpr AmdTargetSpec kGfx942Spec{
    /*arch=*/AmdArch::Gfx942,
    /*arch_name=*/"gfx942",
    /*hardware_name=*/"AMD Instinct MI300X",
    /*isa_family=*/"CDNA3",
    /*wave_size=*/64,
    /*compute_units=*/304,
    /*xcd_count=*/8,
    /*cus_per_xcd=*/38,
    /*hard_lds_bytes=*/65536,
    /*occupancy_cliff_bytes=*/32768,
    /*lds_banks=*/32,
    /*l2_cache_bytes=*/256 * 1024 * 1024,
    /*max_threads_per_wg=*/1024,
    /*max_vgprs_per_thread=*/256,
    /*mfma_m=*/16,
    /*mfma_n=*/16,
    /*mfma_k=*/16,
    /*mfma_f16_atom=*/"amd_cdna3_mfma_f16_16x16x16",
    /*mfma_bf16_atom=*/"amd_cdna3_mfma_bf16_16x16x16",
    /*mfma_f16_intrinsic=*/"__builtin_amdgcn_mfma_f32_16x16x16f16",
    /*mfma_bf16_intrinsic=*/"__builtin_amdgcn_mfma_f32_16x16x16bf16_1k",
    /*mfma32_m=*/32,
    /*mfma32_n=*/32,
    /*mfma32_k=*/8,
    /*mfma32_f16_atom=*/"amd_cdna3_mfma_f16_32x32x8",
    /*mfma32_bf16_atom=*/"amd_cdna3_mfma_bf16_32x32x8",
    /*mfma32_f16_intrinsic=*/"__builtin_amdgcn_mfma_f32_32x32x8f16",
    /*mfma32_bf16_intrinsic=*/"__builtin_amdgcn_mfma_f32_32x32x8bf16_1k",
    /*swizzle_mode=*/"xor8",
    /*sync_kind=*/"s_waitcnt_barrier",
    /*has_fp8_mfma=*/true,
    /*has_async_global_to_lds=*/true,
    /*supports_xcd_swizzle=*/true,
    /*empirical_fp16_tflops=*/623.95, // MMABench live MI300X (8192^3 GEMM)
    /*empirical_hbm_gbs=*/3680.42,    // MMABench live MI300X (512 MiB HBM3 stream)
    /*mfma_fp8_k=*/32,
    /*mfma_fp8_atom=*/"amd_cdna3_mfma_fp8_16x16x32",
    /*mfma_fp8_intrinsic=*/"__builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8",
};

} // namespace

std::string normalize_amd_arch_name(std::string_view name) {
  std::string key = to_lower_ascii(name);
  if (key == "gfx90a" || key == "mi210" || key == "mi250" || key == "cdna2" ||
      key == "amd_mi210" || key == "amd_gfx90a") {
    return "gfx90a";
  }
  if (key == "gfx942" || key == "mi300x" || key == "mi300" || key == "cdna3" ||
      key == "amd" || key == "amd_mi300x" || key == "amd_gfx942") {
    return "gfx942";
  }
  return key;
}

std::optional<AmdTargetSpec> lookup_amd_target_spec(std::string_view name) {
  std::string norm = normalize_amd_arch_name(name);
  if (norm == "gfx90a") {
    return kGfx90aSpec;
  }
  if (norm == "gfx942") {
    return kGfx942Spec;
  }
  return std::nullopt;
}

} // namespace tenon::amd
