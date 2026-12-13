#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace tenon::amd {

enum class ScalarDType : uint8_t {
  F32 = 0,
  F16 = 1,
  BF16 = 2,
  FP8E4M3 = 3,
  I64 = 4,
  I32 = 5,
  I16 = 6,
  I8 = 7,
  U32 = 8,
  Bool = 9,
};

struct ParamSlot {
  std::string name;
  bool is_pointer = false;
  bool is_writable = false;
  ScalarDType dtype = ScalarDType::F32;
  int32_t align_bytes = 4;
};

struct LaunchSpec {
  std::string kernel_name;
  std::vector<ParamSlot> params;
  int32_t block_x = 256;
  int32_t block_y = 1;
  int32_t block_z = 1;
  int32_t dynamic_lds_bytes = 0;
  int32_t static_lds_bytes = 0;
  int32_t vec_width = 4;
  int32_t num_stages = 2;
  int32_t tile_m = 0;
  int32_t tile_n = 0;
  int32_t tile_k = 0;
  int32_t split_k = 1;
  int32_t zero_init_arg = -1;
  int32_t mats_per_wg = 16;
  int32_t elems_per_wg = 256;
  bool mlir_bridge_active = false;
  std::string target_arch = "gfx90a";
  std::string backend_path;
};

struct CompileOptions {
  bool verify_ir = true;
  bool dump_ir = false;
  bool fast_math = true;
  std::string target = "gfx90a"; // "gfx90a" (MI210) or "gfx942" (MI300X)
  std::unordered_map<std::string, std::string> pass_overrides;
};

struct CompiledHIP {
  bool ok = false;
  std::string hip_source;
  LaunchSpec launch_spec;
  std::string pre_ir;
  std::string post_ir;
  std::string telemetry_json;
  std::string error;
};

// Pure C++20 ABI boundary (no LLVM/MLIR headers exposed to callers).
#if defined(__GNUC__) || defined(__clang__)
__attribute__((visibility("default")))
#endif
CompiledHIP compile_mlir_to_hip(const std::string &mlir_text,
                                const CompileOptions &opts = {});

} // namespace tenon::amd
