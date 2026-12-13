#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace tenon::m1 {

enum class ScalarDType : uint8_t {
  F32 = 0,
  F16 = 1,
  I32 = 2,
  U32 = 3,
  I64 = 4,
  Bool = 5,
};

struct ParamSlot {
  uint32_t param_index = 0;
  uint32_t buffer_index = 0;
  std::string name;
  bool is_pointer = false;
  bool writable = false;
  ScalarDType dtype = ScalarDType::F32;
};

struct LaunchSpec {
  std::string entry_name;
  uint32_t tg_x = 32;
  uint32_t tg_y = 1;
  uint32_t tg_z = 1;
  uint32_t threadgroup_mem_bytes = 0;
  uint32_t vec_width = 1;
  bool fast_math = false;
  std::vector<ParamSlot> param_slots;
};

struct CompiledMSL {
  bool ok = false;
  std::string msl_source;
  LaunchSpec launch_spec;
  std::string pre_ir;
  std::string post_ir;
  std::string telemetry_json;
  std::string error;
};

struct CompileOptions {
  bool verify_ir = true;
  bool dump_ir = false;
  bool dump_msl = false;
  bool fast_math = false;
  std::string target = "m1";
  std::string pass_overrides;
};

struct M1TargetInfo {
  std::string name = "Apple M1 Max";
  uint32_t simd_width = 32;
  uint32_t max_threads_per_threadgroup = 1024;
  uint32_t max_threadgroup_memory_bytes = 32768;
  uint32_t occupancy_cliff_bytes = 16384;
  uint32_t num_gpu_cores = 32;

  bool fits_threadgroup_memory(uint64_t bytes) const {
    return bytes <= static_cast<uint64_t>(max_threadgroup_memory_bytes);
  }

  static M1TargetInfo apple_m1_max() { return M1TargetInfo{}; }
};

/// Parse MLIR 18.1.8 module text, verify, run real MLIR PassManager (upstream
/// Canonicalize/CSE/LICM + Tenon pure MLIR passes), and translate to Metal MSL.
/// Exposed as a pure C++20 ABI boundary (zero MLIR headers) so RTTI pybind11
/// extensions link cleanly against -fno-rtti LLVM/MLIR libraries.
CompiledMSL compile_mlir_to_msl(const std::string& mlir_text,
                                const CompileOptions& opts = CompileOptions{});

} // namespace tenon::m1
