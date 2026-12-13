#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace phylon::ascend950 {

// Supported kernel argument kinds for natural-aligned packed host-args marshaling.
enum class ArgKind : uint8_t {
  Ptr = 0,
  Int32 = 1,
  UInt32 = 2,
  Int64 = 3,
  UInt64 = 4,
  Float32 = 5,
  Float64 = 6,
};

struct KernelArg {
  ArgKind kind = ArgKind::Ptr;
  uint64_t bits = 0;

  static KernelArg from_ptr(void* p) {
    return KernelArg{ArgKind::Ptr, reinterpret_cast<uint64_t>(p)};
  }
  static KernelArg from_i32(int32_t v) {
    return KernelArg{ArgKind::Int32, static_cast<uint64_t>(static_cast<uint32_t>(v))};
  }
  static KernelArg from_u32(uint32_t v) {
    return KernelArg{ArgKind::UInt32, static_cast<uint64_t>(v)};
  }
  static KernelArg from_i64(int64_t v) {
    return KernelArg{ArgKind::Int64, static_cast<uint64_t>(v)};
  }
  static KernelArg from_u64(uint64_t v) {
    return KernelArg{ArgKind::UInt64, v};
  }
  static KernelArg from_f32(float v) {
    uint32_t raw = 0;
    __builtin_memcpy(&raw, &v, sizeof(raw));
    return KernelArg{ArgKind::Float32, static_cast<uint64_t>(raw)};
  }
  static KernelArg from_f64(double v) {
    uint64_t raw = 0;
    __builtin_memcpy(&raw, &v, sizeof(raw));
    return KernelArg{ArgKind::Float64, raw};
  }
};

// Packs arbitrary pointer and scalar kernel arguments using standard C struct
// natural alignment (padded to an 8-byte multiple) for aclrtLaunchKernelWithHostArgs.
class HostArgsBuffer {
 public:
  void clear() { buf_.clear(); }
  void append(const KernelArg& arg);
  void finalize();

  void* data() { return buf_.data(); }
  const void* data() const { return buf_.data(); }
  size_t size() const { return buf_.size(); }

 private:
  void align_to(size_t align);
  void append_bytes(const void* src, size_t n);
  std::vector<uint8_t> buf_;
};

struct CompileOptions {
  std::string cache_dir;          // Defaults to ~/.cache/phylon/ascend_950dt
  std::string runtime_include_dir; // Directory containing phylon_dav3510.h
  std::vector<std::string> extra_include_dirs;
  std::vector<std::string> extra_flags;
  bool force_rebuild = false;
};

struct RuntimeStats {
  uint64_t disk_cache_hits = 0;
  uint64_t compilations = 0;
  uint64_t mem_handle_hits = 0;
  uint64_t binaries_loaded = 0;
  uint64_t dispatch_count = 0;
};

class AclRuntime {
 public:
  static AclRuntime& instance();

  // Computes SHA-256 hex digest for arbitrary bytes.
  static std::string sha256_hex(const void* data, size_t len);

  // Compiles standalone .asc source into a content-addressed .aibin on disk.
  bool compile_asc_to_aibin(const std::string& asc_source,
                            const CompileOptions& opts,
                            std::string& out_cache_key,
                            std::string& out_aibin_path,
                            std::string& out_error);

  // Loads an .aibin file (with in-process bin/func handle caching) and resolves func_name.
  bool load_aibin_file(const std::string& cache_key,
                       const std::string& aibin_path,
                       const std::string& func_name,
                       void** out_func_handle,
                       std::string& out_error);

  // Loads raw .aibin bytes directly via aclrtBinaryLoadFromData.
  bool load_aibin_bytes(const std::string& cache_key,
                        const uint8_t* data,
                        size_t len,
                        const std::string& func_name,
                        void** out_func_handle,
                        std::string& out_error);

  // End-to-end compile (cached on disk) + load (cached in process).
  bool compile_and_load(const std::string& asc_source,
                        const std::string& func_name,
                        const CompileOptions& opts,
                        void** out_func_handle,
                        std::string& out_cache_key,
                        std::string& out_aibin_path,
                        std::string& out_error);

  // Zero-copy kernel dispatch using pre-packed host args bytes.
  int launch_raw(void* func_handle,
                 uint32_t num_blocks,
                 const void* host_args,
                 size_t args_size,
                 void* stream_ptr,
                 uint32_t dyn_ubuf_size = 0);

  // Zero-copy kernel dispatch using typed KernelArg array.
  int launch_args(void* func_handle,
                  uint32_t num_blocks,
                  const KernelArg* args,
                  size_t num_args,
                  void* stream_ptr,
                  uint32_t dyn_ubuf_size = 0);

  uint64_t dispatch_count() const;
  void bump_dispatch_count();
  void reset_dispatch_count();
  RuntimeStats stats() const;
  void clear_in_process_cache();

 private:
  AclRuntime() = default;
  ~AclRuntime();
  AclRuntime(const AclRuntime&) = delete;
  AclRuntime& operator=(const AclRuntime&) = delete;
};

}  // namespace phylon::ascend950

extern "C" {

int phylon_acl_compile_and_load(const char* asc_source,
                                size_t source_len,
                                const char* func_name,
                                const char* runtime_include_dir,
                                const char* cache_dir,
                                const char* extra_flags_space_sep,
                                int force_rebuild,
                                void** out_func_handle,
                                char* out_aibin_path,
                                size_t out_aibin_path_len,
                                char* err_buf,
                                size_t err_buf_len);

int phylon_acl_load_aibin_file(const char* cache_key,
                               const char* aibin_path,
                               const char* func_name,
                               void** out_func_handle,
                               char* err_buf,
                               size_t err_buf_len);

int phylon_acl_load_aibin_bytes(const char* cache_key,
                                const uint8_t* data,
                                size_t len,
                                const char* func_name,
                                void** out_func_handle,
                                char* err_buf,
                                size_t err_buf_len);

int phylon_acl_launch_raw(void* func_handle,
                          uint32_t num_blocks,
                          const void* host_args,
                          size_t args_size,
                          void* stream_ptr,
                          uint32_t dyn_ubuf_size);

int phylon_acl_launch_raw_async(void* func_handle,
                                uint32_t num_blocks,
                                const void* host_args,
                                size_t args_size,
                                void* stream_ptr,
                                uint32_t dyn_ubuf_size);

int phylon_acl_launch_packed(void* func_handle,
                             uint32_t num_blocks,
                             uint32_t num_args,
                             const uint8_t* arg_kinds,
                             const uint64_t* arg_bits,
                             void* stream_ptr,
                             uint32_t dyn_ubuf_size);

uint64_t phylon_acl_dispatch_count(void);
void phylon_acl_reset_dispatch_count(void);
void phylon_acl_get_stats(uint64_t* out_5_u64);
void phylon_acl_clear_cache(void);

}  // extern "C"
