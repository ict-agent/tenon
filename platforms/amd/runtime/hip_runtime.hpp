#pragma once

#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

namespace tenon::amd::runtime {

enum class ArgKind : uint8_t {
  Ptr = 0,
  I64 = 1,
  I32 = 2,
  U32 = 3,
  F32 = 4,
  F64 = 5,
};

struct ArgValue {
  ArgKind kind = ArgKind::Ptr;
  union {
    uint64_t ptr;
    int64_t i64;
    int32_t i32;
    uint32_t u32;
    float f32;
    double f64;
  };

  ArgValue() noexcept : kind(ArgKind::Ptr), ptr(0) {}

  static ArgValue from_ptr(uint64_t p) noexcept {
    ArgValue v;
    v.kind = ArgKind::Ptr;
    v.ptr = p;
    return v;
  }
  static ArgValue from_i64(int64_t x) noexcept {
    ArgValue v;
    v.kind = ArgKind::I64;
    v.i64 = x;
    return v;
  }
  static ArgValue from_i32(int32_t x) noexcept {
    ArgValue v;
    v.kind = ArgKind::I32;
    v.i32 = x;
    return v;
  }
  static ArgValue from_u32(uint32_t x) noexcept {
    ArgValue v;
    v.kind = ArgKind::U32;
    v.u32 = x;
    return v;
  }
  static ArgValue from_f32(float x) noexcept {
    ArgValue v;
    v.kind = ArgKind::F32;
    v.f32 = x;
    return v;
  }
  static ArgValue from_f64(double x) noexcept {
    ArgValue v;
    v.kind = ArgKind::F64;
    v.f64 = x;
    return v;
  }
};

struct OfflineCompileResult {
  bool ok = false;
  std::string arch;
  std::string asm_text;
  std::string asm_path;
  std::string hsaco_path;
  uint64_t hsaco_bytes = 0;
  std::string error;
};

struct KernelStats {
  std::string arch;
  std::string hsaco_path;
  uint64_t hsaco_bytes = 0;
  std::string build_log;
};

class HipRuntime {
 public:
  static HipRuntime &instance();

  uint64_t compile_hip_source(const std::string &hip_source,
                              const std::string &kernel_name,
                              uint32_t dynamic_lds_bytes = 0,
                              bool fast_math = true,
                              const std::string &arch = "gfx90a");

  OfflineCompileResult compile_hip_offline(const std::string &hip_source,
                                           const std::string &kernel_name,
                                           const std::string &arch = "gfx942",
                                           const std::string &out_dir = "",
                                           bool fast_math = true);

  void launch_kernel(uint64_t kernel_id,
                     uint32_t gx, uint32_t gy, uint32_t gz,
                     uint32_t bx, uint32_t by, uint32_t bz,
                     uint32_t dynamic_lds_bytes,
                     uint64_t stream_ptr,
                     const std::vector<ArgValue> &args);

  void launch_kernel_raw(uint64_t kernel_id,
                         uint32_t gx, uint32_t gy, uint32_t gz,
                         uint32_t bx, uint32_t by, uint32_t bz,
                         uint32_t dynamic_lds_bytes,
                         uint64_t stream_ptr,
                         void **kernel_params);

  uintptr_t get_hip_function_handle(uint64_t kernel_id) const;

  void launch_function_raw(uintptr_t func_handle,
                           uint32_t gx, uint32_t gy, uint32_t gz,
                           uint32_t bx, uint32_t by, uint32_t bz,
                           uint32_t dynamic_lds_bytes,
                           uint64_t stream_ptr,
                           void **kernel_params);

  void synchronize(uint64_t stream_ptr = 0);
  KernelStats get_kernel_stats(uint64_t kernel_id) const;

  uint64_t get_cache_epoch() const noexcept;
  void clear_cache();
  uint64_t get_dispatch_count() const noexcept;
  void reset_dispatch_count() noexcept;

 private:
  HipRuntime() = default;
};

} // namespace tenon::amd::runtime
