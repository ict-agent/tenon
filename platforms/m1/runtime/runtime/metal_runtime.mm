#include "runtime/metal_runtime.hpp"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace tenon::m1::runtime {

namespace {

constexpr uintptr_t kApplePageSize = 16384;
constexpr size_t kScalarBufferAlign = 256;
constexpr NSUInteger kDefaultIcbMaxBindCount = 16;
constexpr NSUInteger kMetalMaxBufferBindings = 31;

bool is_page_aligned(uintptr_t ptr, uint64_t nbytes) {
  return ptr != 0 && (ptr % kApplePageSize) == 0 && nbytes > 0 && (nbytes % kApplePageSize) == 0;
}

bool buffers_overlap(const BufferArg& a, const BufferArg& b) {
  if (a.is_metal_buffer != b.is_metal_buffer) {
    return false;
  }
  if (a.is_metal_buffer) {
    if (a.handle != b.handle) {
      return false;
    }
    if (a.nbytes == 0 || b.nbytes == 0) {
      return true;
    }
    const uint64_t a_end = a.byte_offset + a.nbytes;
    const uint64_t b_end = b.byte_offset + b.nbytes;
    return (a.byte_offset < b_end) && (b.byte_offset < a_end);
  }
  const uint64_t a_start = static_cast<uint64_t>(a.handle) + a.byte_offset;
  const uint64_t b_start = static_cast<uint64_t>(b.handle) + b.byte_offset;
  if (a.nbytes == 0 || b.nbytes == 0) {
    return true;
  }
  const uint64_t a_end = a_start + a.nbytes;
  const uint64_t b_end = b_start + b.nbytes;
  return (a_start < b_end) && (b_start < a_end);
}

size_t align_up(size_t value, size_t alignment) {
  return (value + alignment - 1) & ~(alignment - 1);
}

bool probe_compute_icb(id<MTLDevice> dev) {
  if (dev == nil) {
    return false;
  }
  if (@available(macOS 11.0, *)) {
    MTLIndirectCommandBufferDescriptor* desc = [[MTLIndirectCommandBufferDescriptor alloc] init];
    desc.commandTypes = MTLIndirectCommandTypeConcurrentDispatch;
    desc.inheritBuffers = NO;
    desc.inheritPipelineState = NO;
    desc.maxKernelBufferBindCount = kDefaultIcbMaxBindCount;
    id<MTLIndirectCommandBuffer> icb = [dev newIndirectCommandBufferWithDescriptor:desc
                                                                   maxCommandCount:1
                                                                           options:MTLResourceStorageModeShared];
    return icb != nil;
  }
  return false;
}

double command_buffer_gpu_ms(id<MTLCommandBuffer> cb) {
  const double ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
  return ms > 0.0 ? ms : 0.0;
}

struct CpuCopyBack {
  void* host_ptr = nullptr;
  id<MTLBuffer> mtl_buf = nil;
  uint64_t nbytes = 0;
};

struct CpuBufKey {
  uintptr_t ptr = 0;
  uint64_t nbytes = 0;

  bool operator==(const CpuBufKey& other) const { return ptr == other.ptr && nbytes == other.nbytes; }
};

struct CpuBufKeyHash {
  size_t operator()(const CpuBufKey& key) const {
    return std::hash<uintptr_t>{}(key.ptr) ^ (std::hash<uint64_t>{}(key.nbytes) << 1);
  }
};

inline bool validate_patch_guard(
    const PatchGuardConfig& g,
    const std::vector<BufferArg>& buffers,
    const std::vector<ScalarArg>& scalars,
    const LaunchConfig& cfg,
    std::string* error_out) {
  if (__builtin_expect(buffers.size() != g.expected_num_buffers, 0)) {
    if (error_out) {
      *error_out = "PatchGuard: expected " + std::to_string(g.expected_num_buffers) +
                   " buffer arguments, got " + std::to_string(buffers.size());
    }
    return false;
  }
  if (__builtin_expect(scalars.size() != g.expected_num_scalars, 0)) {
    if (error_out) {
      *error_out = "PatchGuard: expected " + std::to_string(g.expected_num_scalars) +
                   " scalar arguments, got " + std::to_string(scalars.size());
    }
    return false;
  }
  const uint64_t total_tg_mem =
      static_cast<uint64_t>(g.static_tg_mem_bytes) + static_cast<uint64_t>(cfg.threadgroup_mem_bytes);
  if (__builtin_expect(total_tg_mem > static_cast<uint64_t>(g.max_tg_mem_bytes), 0)) {
    if (error_out) {
      *error_out = "PatchGuard: threadgroup SRAM (" + std::to_string(total_tg_mem) +
                   " bytes) exceeds limit (" + std::to_string(g.max_tg_mem_bytes) + " bytes)";
    }
    return false;
  }

  const uint32_t align_mask = g.align16_buffer_mask;
  for (const auto& b : buffers) {
    if (__builtin_expect(b.handle == 0, 0)) {
      if (error_out) {
        *error_out = "PatchGuard: null buffer handle at buffer(" + std::to_string(b.index) + ")";
      }
      return false;
    }
    if (b.index < 32u && ((align_mask & (1u << b.index)) != 0u)) {
      const bool aligned = ((b.byte_offset & 15u) == 0u) && (b.is_metal_buffer || ((b.handle & 15u) == 0u));
      if (__builtin_expect(!aligned, 0)) {
        if (error_out) {
          *error_out = "PatchGuard: buffer(" + std::to_string(b.index) +
                       ") violates 16-byte alignment requirement";
        }
        return false;
      }
    }
  }

  if (__builtin_expect(g.require_k_mult > 0u && g.require_k_scalar_idx != 0xFFFFFFFFu, 0)) {
    bool found_k = false;
    int64_t k_val = 0;
    for (const auto& s : scalars) {
      if (s.index == g.require_k_scalar_idx) {
        if (s.bytes.size() == sizeof(int32_t)) {
          int32_t v32 = 0;
          std::memcpy(&v32, s.bytes.data(), sizeof(int32_t));
          k_val = static_cast<int64_t>(v32);
          found_k = true;
        } else if (s.bytes.size() == sizeof(int64_t)) {
          int64_t v64 = 0;
          std::memcpy(&v64, s.bytes.data(), sizeof(int64_t));
          k_val = v64;
          found_k = true;
        }
        break;
      }
    }
    if (__builtin_expect(!found_k || k_val < 0 || (k_val % static_cast<int64_t>(g.require_k_mult)) != 0, 0)) {
      if (error_out) {
        *error_out = "PatchGuard: K scalar at buffer(" + std::to_string(g.require_k_scalar_idx) +
                     ") failed divisibility by " + std::to_string(g.require_k_mult);
      }
      return false;
    }
  }

  return true;
}

}  // namespace

struct CompiledEntry {
  std::string fn_name;
  id<MTLComputePipelineState> pso = nil;
  uint64_t max_tg_threads = 0;
  bool supports_icb = false;
  std::atomic<bool> patch_guard_enabled{false};
  PatchGuardConfig patch_guard{};
};

struct BatchState {
  bool active = false;
  id<MTLCommandBuffer> cb = nil;
  id<MTLComputeCommandEncoder> enc = nil;
  std::vector<id<MTLBuffer>> temp_buffers;
  std::unordered_map<CpuBufKey, id<MTLBuffer>, CpuBufKeyHash> cpu_buf_cache;
  std::unordered_set<CpuBufKey, CpuBufKeyHash> copy_back_keys;
  std::vector<CpuCopyBack> copy_backs;
  std::vector<BufferArg> pending_buffers;
  bool needs_sync = false;
  uint64_t dispatch_count = 0;
  uint32_t last_tg_mem_bytes = 0;
  double accumulated_gpu_ms = 0.0;
};

struct CapturedDispatch {
  uint64_t kernel_id = 0;
  std::string fn_name;
  id<MTLComputePipelineState> pso = nil;
  std::vector<BufferArg> buffers;
  std::vector<id<MTLBuffer>> retained_buffers;
  std::vector<ScalarArg> scalars;
  LaunchConfig cfg;
};

struct GraphCaptureState {
  bool active = false;
  std::vector<CapturedDispatch> dispatches;
};

struct MetalGraphEntry {
  id<MTLIndirectCommandBuffer> icb = nil;
  id<MTLBuffer> scalar_buf = nil;
  std::vector<id<MTLBuffer>> retained_buffers;
  std::vector<__unsafe_unretained id<MTLResource>> resource_ptrs;
  std::vector<id<MTLComputePipelineState>> retained_psos;
  size_t command_count = 0;
  std::string last_kernel;
};

struct MetalRuntime::Impl {
  static constexpr size_t kKernelChunkShift = 8;
  static constexpr size_t kKernelChunkSize = 1u << kKernelChunkShift;
  static constexpr size_t kKernelMaxChunks = 256;

  struct KernelChunk {
    std::array<CompiledEntry*, kKernelChunkSize> slots{};
  };

  id<MTLDevice> device = nil;
  id<MTLCommandQueue> queue = nil;
  id<MTLBinaryArchive> binary_archive = nil;
  std::string archive_path;
  id<MTLCommandBuffer> last_cmd_buf = nil;
  bool supports_metal3 = false;
  bool supports_icb = false;
  std::atomic<uint64_t> dispatches{0};
  std::atomic<uint64_t> last_kernel_id{0};
  std::atomic<bool> has_pending_cmd_buf{false};
  std::atomic<bool> batch_active{false};
  std::atomic<bool> capturing_graph_active{false};
  std::atomic<size_t> kernel_count{0};
  std::array<std::atomic<KernelChunk*>, kKernelMaxChunks> kernel_chunks{};
  mutable std::mutex mu;
  std::string last_kernel;
  std::unordered_map<std::string, uint64_t> key_to_id;
  std::vector<std::unique_ptr<KernelChunk>> owned_chunks;
  std::vector<std::unique_ptr<CompiledEntry>> owned_kernels;
  BatchState batch;
  GraphCaptureState graph_capture;
  uint64_t next_graph_id = 1;
  std::unordered_map<uint64_t, std::shared_ptr<MetalGraphEntry>> graphs;

  Impl() {
    for (auto& c : kernel_chunks) {
      c.store(nullptr, std::memory_order_relaxed);
    }
  }

  inline CompiledEntry* get_kernel_fast(uint64_t id) const noexcept {
    const size_t cnt = kernel_count.load(std::memory_order_acquire);
    if (__builtin_expect(id == 0 || id >= cnt, 0)) {
      return nullptr;
    }
    const KernelChunk* chunk = kernel_chunks[id >> kKernelChunkShift].load(std::memory_order_acquire);
    return chunk ? chunk->slots[id & (kKernelChunkSize - 1)] : nullptr;
  }

  uint64_t add_kernel_locked(std::unique_ptr<CompiledEntry> entry) {
    const size_t new_id = kernel_count.load(std::memory_order_relaxed);
    const size_t chunk_idx = new_id >> kKernelChunkShift;
    const size_t slot_idx = new_id & (kKernelChunkSize - 1);
    if (chunk_idx >= kKernelMaxChunks) {
      return 0;
    }
    KernelChunk* chunk = kernel_chunks[chunk_idx].load(std::memory_order_relaxed);
    if (chunk == nullptr) {
      auto fresh = std::make_unique<KernelChunk>();
      chunk = fresh.get();
      owned_chunks.push_back(std::move(fresh));
      kernel_chunks[chunk_idx].store(chunk, std::memory_order_release);
    }
    CompiledEntry* raw = entry.get();
    owned_kernels.push_back(std::move(entry));
    chunk->slots[slot_idx] = raw;
    kernel_count.store(new_id + 1, std::memory_order_release);
    return static_cast<uint64_t>(new_id);
  }

  void init_binary_archive() {
    if (device == nil) return;
    // MTLBinaryArchive::serializeToURL leaks Apple gpuarchiver-* temp dirs under
    // $DARWIN_USER_CACHE_DIR/com.apple.gpuarchiver on every call; macOS's own
    // Metal driver cache already persists compiled pipelines. Keep disk
    // MTLBinaryArchive strictly opt-in via TENON_M1_BINARY_ARCHIVE=1.
    const char* enable_archive = std::getenv("TENON_M1_BINARY_ARCHIVE");
    if (!enable_archive || std::string(enable_archive) != "1") {
      return;
    }
    const char* env_dir = std::getenv("TENON_M1_CACHE_DIR");
    if (!env_dir || env_dir[0] == '\0') {
      env_dir = std::getenv("M1TRITON_CACHE_DIR");
    }
    std::filesystem::path cache_dir =
        (env_dir && env_dir[0] != '\0') ? std::filesystem::path(env_dir) : std::filesystem::path(".tenon_m1_cache");
    std::error_code ec;
    std::filesystem::create_directories(cache_dir, ec);
    archive_path = (cache_dir / (supports_metal3 ? "pipelines_metal3.metallib" : "pipelines.metallib")).string();

    MTLBinaryArchiveDescriptor* desc = [[MTLBinaryArchiveDescriptor alloc] init];
    NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:archive_path.c_str()]];
    if (std::filesystem::exists(archive_path)) {
      desc.url = url;
    }
    NSError* err = nil;
    binary_archive = [device newBinaryArchiveWithDescriptor:desc error:&err];
    if (binary_archive == nil && desc.url != nil) {
      desc.url = nil;
      binary_archive = [device newBinaryArchiveWithDescriptor:desc error:&err];
    }
  }

  double commit_and_maybe_wait(
      id<MTLCommandBuffer> cb,
      bool wait,
      const std::vector<CpuCopyBack>* copy_backs,
      const std::string* kernel_name,
      const char* default_error,
      std::string* error_out,
      bool mu_held = false) {
    auto commit_locked = [&]() {
      [cb commit];
      if (kernel_name != nullptr) {
        last_kernel = *kernel_name;
        last_kernel_id.store(0, std::memory_order_release);
      }
      last_cmd_buf = cb;
      has_pending_cmd_buf.store(true, std::memory_order_release);
    };
    if (mu_held) {
      commit_locked();
    } else {
      std::lock_guard<std::mutex> lock(mu);
      commit_locked();
    }

    if (!wait) {
      return 0.0;
    }

    [cb waitUntilCompleted];
    if (mu_held) {
      if (last_cmd_buf == cb) {
        last_cmd_buf = nil;
        has_pending_cmd_buf.store(false, std::memory_order_release);
      }
    } else {
      std::lock_guard<std::mutex> lock(mu);
      if (last_cmd_buf == cb) {
        last_cmd_buf = nil;
        has_pending_cmd_buf.store(false, std::memory_order_release);
      }
    }

    if ([cb status] == MTLCommandBufferStatusError) {
      if (error_out) {
        NSError* err = [cb error];
        *error_out = err ? [[err localizedDescription] UTF8String] : default_error;
      }
      return -1.0;
    }
    if (copy_backs != nullptr) {
      for (const auto& cbk : *copy_backs) {
        if (cbk.nbytes > 0) {
          std::memcpy(cbk.host_ptr, [cbk.mtl_buf contents], static_cast<size_t>(cbk.nbytes));
        }
      }
    }
    return command_buffer_gpu_ms(cb);
  }
};

MetalRuntime::MetalRuntime() : impl_(new Impl()) {
  @autoreleasepool {
    impl_->device = MTLCreateSystemDefaultDevice();
    if (impl_->device != nil) {
      impl_->queue = [impl_->device newCommandQueue];
      if (@available(macOS 13.0, *)) {
        impl_->supports_metal3 = [impl_->device supportsFamily:MTLGPUFamilyMetal3];
      }
      impl_->supports_icb = probe_compute_icb(impl_->device);
      impl_->init_binary_archive();
    }
    impl_->add_kernel_locked(std::make_unique<CompiledEntry>());
  }
}

MetalRuntime::~MetalRuntime() {
  delete impl_;
}

MetalRuntime& MetalRuntime::instance() {
  static MetalRuntime rt;
  return rt;
}

DeviceInfo MetalRuntime::device_info() const {
  DeviceInfo info;
  @autoreleasepool {
    if (impl_->device == nil) {
      return info;
    }
    info.available = true;
    info.name = [[impl_->device name] UTF8String];
    info.max_threads_per_threadgroup = [impl_->device maxThreadsPerThreadgroup].width;
    info.max_threadgroup_memory_bytes = [impl_->device maxThreadgroupMemoryLength];
    info.recommended_max_working_set_bytes = [impl_->device recommendedMaxWorkingSetSize];
    info.has_unified_memory = [impl_->device hasUnifiedMemory];
    info.supports_metal3 = impl_->supports_metal3;
    info.supports_indirect_command_buffers = impl_->supports_icb;
  }
  return info;
}

uint64_t MetalRuntime::dispatch_count() const {
  return impl_->dispatches.load(std::memory_order_acquire);
}

void MetalRuntime::reset_dispatch_count() {
  impl_->dispatches.store(0, std::memory_order_release);
}

std::string MetalRuntime::last_kernel_name() const {
  const uint64_t lid = impl_->last_kernel_id.load(std::memory_order_acquire);
  if (lid != 0) {
    const CompiledEntry* e = impl_->get_kernel_fast(lid);
    if (e != nullptr) {
      return e->fn_name;
    }
  }
  std::lock_guard<std::mutex> lock(impl_->mu);
  return impl_->last_kernel;
}

void MetalRuntime::synchronize() {
  if (!impl_->has_pending_cmd_buf.load(std::memory_order_acquire)) {
    return;
  }
  id<MTLCommandBuffer> pending = nil;
  {
    std::lock_guard<std::mutex> lock(impl_->mu);
    pending = impl_->last_cmd_buf;
  }
  if (pending != nil) {
    [pending waitUntilCompleted];
    std::lock_guard<std::mutex> lock(impl_->mu);
    if (impl_->last_cmd_buf == pending) {
      impl_->last_cmd_buf = nil;
      impl_->has_pending_cmd_buf.store(false, std::memory_order_release);
    }
  }
}

uint64_t MetalRuntime::compile_kernel(
    const std::string& cache_key,
    const std::string& msl_source,
    const std::string& fn_name,
    bool fast_math,
    std::string* error_out) {
  {
    std::lock_guard<std::mutex> lock(impl_->mu);
    auto it = impl_->key_to_id.find(cache_key);
    if (it != impl_->key_to_id.end()) {
      return it->second;
    }
  }

  @autoreleasepool {
    if (impl_->device == nil) {
      if (error_out) *error_out = "No Metal device available";
      return 0;
    }

    NSError* err = nil;
    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
    opts.mathMode = fast_math ? MTLMathModeFast : MTLMathModeSafe;
    if (impl_->supports_metal3) {
      if (@available(macOS 13.0, *)) {
        opts.languageVersion = MTLLanguageVersion3_0;
      }
    }

    id<MTLLibrary> lib = [impl_->device newLibraryWithSource:[NSString stringWithUTF8String:msl_source.c_str()]
                                                     options:opts
                                                       error:&err];
    if (lib == nil) {
      if (error_out) {
        *error_out = err ? [[err localizedDescription] UTF8String] : "Unknown Metal compile error";
      }
      return 0;
    }

    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:fn_name.c_str()]];
    if (fn == nil) {
      if (error_out) *error_out = "Metal function not found: " + fn_name;
      return 0;
    }

    MTLComputePipelineDescriptor* pipe_desc = [[MTLComputePipelineDescriptor alloc] init];
    pipe_desc.computeFunction = fn;
    pipe_desc.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
    if (@available(macOS 11.0, *)) {
      pipe_desc.supportIndirectCommandBuffers = impl_->supports_icb ? YES : NO;
    }
    if (impl_->binary_archive != nil) {
      pipe_desc.binaryArchives = @[ impl_->binary_archive ];
    }

    auto try_create_pso = [&](BOOL tg_mult, BOOL icb) -> id<MTLComputePipelineState> {
      pipe_desc.threadGroupSizeIsMultipleOfThreadExecutionWidth = tg_mult;
      if (@available(macOS 11.0, *)) {
        pipe_desc.supportIndirectCommandBuffers = icb;
      }
      return [impl_->device newComputePipelineStateWithDescriptor:pipe_desc
                                                          options:MTLPipelineOptionNone
                                                       reflection:nil
                                                            error:&err];
    };

    id<MTLComputePipelineState> pso = nil;
    if (impl_->supports_icb) {
      pso = try_create_pso(YES, YES);
      if (pso == nil) {
        pso = try_create_pso(NO, YES);
      }
    }
    if (pso == nil) {
      pso = try_create_pso(YES, NO);
    }
    if (pso == nil) {
      pso = try_create_pso(NO, NO);
    }
    if (pso == nil) {
      if (error_out) {
        *error_out = err ? [[err localizedDescription] UTF8String] : "Pipeline creation failed";
      }
      return 0;
    }

    bool pso_supports_icb = false;
    if (@available(macOS 11.0, *)) {
      pso_supports_icb = ([pso supportIndirectCommandBuffers] == YES);
    }

    const uint64_t max_tg = static_cast<uint64_t>([pso maxTotalThreadsPerThreadgroup]);

    std::lock_guard<std::mutex> lock(impl_->mu);
    auto it = impl_->key_to_id.find(cache_key);
    if (it != impl_->key_to_id.end()) {
      return it->second;
    }
    if (impl_->binary_archive != nil && !impl_->archive_path.empty()) {
      NSError* arch_err = nil;
      [impl_->binary_archive addComputePipelineFunctionsWithDescriptor:pipe_desc error:&arch_err];
      NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:impl_->archive_path.c_str()]];
      [impl_->binary_archive serializeToURL:url error:&arch_err];
    }
    auto entry = std::make_unique<CompiledEntry>();
    entry->fn_name = fn_name;
    entry->pso = pso;
    entry->max_tg_threads = max_tg;
    entry->supports_icb = pso_supports_icb;
    const uint64_t new_id = impl_->add_kernel_locked(std::move(entry));
    if (new_id == 0) {
      if (error_out) *error_out = "Compiled Metal kernel table capacity exceeded";
      return 0;
    }
    impl_->key_to_id.emplace(cache_key, new_id);
    return new_id;
  }
}

uint64_t MetalRuntime::kernel_max_threads_per_threadgroup(uint64_t kernel_id) const {
  const CompiledEntry* entry = impl_->get_kernel_fast(kernel_id);
  return entry ? entry->max_tg_threads : 0;
}

bool MetalRuntime::kernel_supports_icb(uint64_t kernel_id) const {
  const CompiledEntry* entry = impl_->get_kernel_fast(kernel_id);
  return entry ? entry->supports_icb : false;
}

bool MetalRuntime::set_kernel_patch_guard(
    uint64_t kernel_id,
    const PatchGuardConfig& guard,
    std::string* error_out) {
  std::lock_guard<std::mutex> lock(impl_->mu);
  CompiledEntry* entry = impl_->get_kernel_fast(kernel_id);
  if (entry == nullptr) {
    if (error_out) *error_out = "Invalid compiled Metal kernel id";
    return false;
  }
  entry->patch_guard = guard;
  entry->patch_guard_enabled.store(guard.enabled, std::memory_order_release);
  return true;
}

double MetalRuntime::benchmark_patch_guard_ns(
    uint64_t kernel_id,
    const std::vector<BufferArg>& buffers,
    const std::vector<ScalarArg>& scalars,
    const LaunchConfig& cfg,
    uint64_t iters) const {
  PatchGuardConfig guard;
  {
    std::lock_guard<std::mutex> lock(impl_->mu);
    const CompiledEntry* entry = impl_->get_kernel_fast(kernel_id);
    if (entry == nullptr) {
      return -1.0;
    }
    guard = entry->patch_guard;
  }
  if (iters == 0) {
    return 0.0;
  }
  uint64_t ok_count = 0;
  const auto t0 = std::chrono::steady_clock::now();
  for (uint64_t i = 0; i < iters; ++i) {
    const PatchGuardConfig* gp = &guard;
    const LaunchConfig* cp = &cfg;
    asm volatile("" : "+r"(gp), "+r"(cp) : "r"(buffers.data()), "r"(scalars.data()) : "memory");
    ok_count += static_cast<uint64_t>(validate_patch_guard(*gp, buffers, scalars, *cp, nullptr));
  }
  const auto t1 = std::chrono::steady_clock::now();
  volatile uint64_t sink = ok_count;
  (void)sink;
  const double total_ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
  return total_ns / static_cast<double>(iters);
}

bool MetalRuntime::begin_batch(std::string* error_out) {
  @autoreleasepool {
    std::lock_guard<std::mutex> lock(impl_->mu);
    if (impl_->device == nil || impl_->queue == nil) {
      if (error_out) *error_out = "Metal runtime uninitialized";
      return false;
    }
    if (impl_->batch.active) {
      if (error_out) *error_out = "A Metal command batch is already active";
      return false;
    }
    if (impl_->graph_capture.active) {
      if (error_out) *error_out = "Cannot begin command batch while Metal graph capture is active";
      return false;
    }

    id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
    if (cb == nil) {
      if (error_out) *error_out = "Failed to create Metal command buffer for batch";
      return false;
    }
    id<MTLComputeCommandEncoder> enc =
        [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    if (enc == nil) {
      if (error_out) *error_out = "Failed to create Metal compute command encoder for batch";
      return false;
    }

    impl_->batch = BatchState{};
    impl_->batch.active = true;
    impl_->batch.cb = cb;
    impl_->batch.enc = enc;
    impl_->batch_active.store(true, std::memory_order_release);
    return true;
  }
}

double MetalRuntime::end_batch(bool wait, std::string* error_out) {
  @autoreleasepool {
    BatchState finished;
    {
      std::lock_guard<std::mutex> lock(impl_->mu);
      if (!impl_->batch.active) {
        if (error_out) *error_out = "No active Metal command batch";
        return -1.0;
      }
      finished = std::move(impl_->batch);
      impl_->batch = BatchState{};
      impl_->batch_active.store(false, std::memory_order_release);
    }

    if (finished.enc != nil) {
      [finished.enc endEncoding];
    }
    if (finished.dispatch_count == 0) {
      return finished.accumulated_gpu_ms;
    }

    const bool do_sync = wait || finished.needs_sync;
    const double cb_ms = impl_->commit_and_maybe_wait(
        finished.cb, do_sync, &finished.copy_backs, nullptr, "Metal command batch error", error_out);
    if (cb_ms < 0.0) {
      return -1.0;
    }
    return finished.accumulated_gpu_ms + cb_ms;
  }
}

void MetalRuntime::abort_batch() {
  @autoreleasepool {
    BatchState aborted;
    {
      std::lock_guard<std::mutex> lock(impl_->mu);
      if (!impl_->batch.active) {
        return;
      }
      aborted = std::move(impl_->batch);
      impl_->batch = BatchState{};
      impl_->batch_active.store(false, std::memory_order_release);
    }
    if (aborted.enc != nil) {
      [aborted.enc endEncoding];
    }
  }
}

bool MetalRuntime::in_batch() const {
  return impl_->batch_active.load(std::memory_order_acquire);
}

bool MetalRuntime::begin_graph_capture(std::string* error_out) {
  std::lock_guard<std::mutex> lock(impl_->mu);
  if (impl_->device == nil || impl_->queue == nil) {
    if (error_out) *error_out = "Metal runtime uninitialized";
    return false;
  }
  if (!impl_->supports_icb) {
    if (error_out) *error_out = "Metal device does not support Compute Indirect Command Buffers";
    return false;
  }
  if (impl_->graph_capture.active) {
    if (error_out) *error_out = "Metal graph capture is already active";
    return false;
  }
  if (impl_->batch.active) {
    if (error_out) *error_out = "Cannot begin Metal graph capture while a command batch is active";
    return false;
  }
  impl_->graph_capture = GraphCaptureState{};
  impl_->graph_capture.active = true;
  impl_->capturing_graph_active.store(true, std::memory_order_release);
  return true;
}

uint64_t MetalRuntime::end_graph_capture(std::string* error_out) {
  @autoreleasepool {
    std::vector<CapturedDispatch> dispatches;
    {
      std::lock_guard<std::mutex> lock(impl_->mu);
      if (!impl_->graph_capture.active) {
        if (error_out) *error_out = "No active Metal graph capture";
        return 0;
      }
      dispatches = std::move(impl_->graph_capture.dispatches);
      impl_->graph_capture = GraphCaptureState{};
      impl_->capturing_graph_active.store(false, std::memory_order_release);
    }

    if (dispatches.empty()) {
      if (error_out) *error_out = "Cannot finalize empty MetalGraph: no kernels were captured";
      return 0;
    }

    if (@available(macOS 11.0, *)) {
      NSUInteger max_bind = kDefaultIcbMaxBindCount;
      std::vector<uint8_t> scalar_blob;
      std::vector<std::vector<size_t>> scalar_offsets(dispatches.size());

      for (size_t i = 0; i < dispatches.size(); ++i) {
        const auto& d = dispatches[i];
        for (const auto& b : d.buffers) {
          if (b.index + 1 > max_bind) {
            max_bind = static_cast<NSUInteger>(b.index + 1);
          }
        }
        scalar_offsets[i].resize(d.scalars.size(), 0);
        for (size_t si = 0; si < d.scalars.size(); ++si) {
          const auto& s = d.scalars[si];
          if (s.bytes.empty()) {
            continue;
          }
          if (s.index + 1 > max_bind) {
            max_bind = static_cast<NSUInteger>(s.index + 1);
          }
          const size_t offset = align_up(scalar_blob.size(), kScalarBufferAlign);
          const size_t padded_end = offset + align_up(s.bytes.size(), kScalarBufferAlign);
          scalar_blob.resize(padded_end, 0);
          std::memcpy(scalar_blob.data() + offset, s.bytes.data(), s.bytes.size());
          scalar_offsets[i][si] = offset;
        }
      }

      if (max_bind > kMetalMaxBufferBindings) {
        if (error_out) {
          *error_out = "MetalGraph buffer binding index exceeds Metal limit (" +
                       std::to_string(static_cast<uint64_t>(kMetalMaxBufferBindings)) + ")";
        }
        return 0;
      }

      id<MTLBuffer> scalar_buf = nil;
      if (!scalar_blob.empty()) {
        scalar_buf = [impl_->device newBufferWithBytes:scalar_blob.data()
                                                length:static_cast<NSUInteger>(scalar_blob.size())
                                               options:MTLResourceStorageModeShared];
        if (scalar_buf == nil) {
          if (error_out) *error_out = "Failed to allocate scalar constant buffer for MetalGraph";
          return 0;
        }
      }

      MTLIndirectCommandBufferDescriptor* desc = [[MTLIndirectCommandBufferDescriptor alloc] init];
      desc.commandTypes = MTLIndirectCommandTypeConcurrentDispatch;
      desc.inheritBuffers = NO;
      desc.inheritPipelineState = NO;
      desc.maxKernelBufferBindCount = max_bind;

      id<MTLIndirectCommandBuffer> icb =
          [impl_->device newIndirectCommandBufferWithDescriptor:desc
                                                maxCommandCount:static_cast<NSUInteger>(dispatches.size())
                                                        options:MTLResourceStorageModeShared];
      if (icb == nil) {
        if (error_out) *error_out = "Failed to allocate MTLIndirectCommandBuffer";
        return 0;
      }

      auto graph = std::make_shared<MetalGraphEntry>();
      graph->icb = icb;
      graph->scalar_buf = scalar_buf;
      graph->command_count = dispatches.size();
      graph->last_kernel = dispatches.back().fn_name;

      std::unordered_set<uintptr_t> seen_buffers;
      std::unordered_set<uint64_t> seen_kernels;

      for (size_t i = 0; i < dispatches.size(); ++i) {
        const auto& d = dispatches[i];
        if (seen_kernels.insert(d.kernel_id).second) {
          graph->retained_psos.push_back(d.pso);
        }

        id<MTLIndirectComputeCommand> cmd = [icb indirectComputeCommandAtIndex:static_cast<NSUInteger>(i)];
        [cmd reset];
        [cmd setComputePipelineState:d.pso];

        for (size_t bi = 0; bi < d.buffers.size(); ++bi) {
          const auto& b = d.buffers[bi];
          id<MTLBuffer> buf = d.retained_buffers[bi];
          if (seen_buffers.insert(b.handle).second) {
            graph->retained_buffers.push_back(buf);
            graph->resource_ptrs.push_back(buf);
          }
          [cmd setKernelBuffer:buf
                        offset:static_cast<NSUInteger>(b.byte_offset)
                       atIndex:static_cast<NSUInteger>(b.index)];
        }

        for (size_t si = 0; si < d.scalars.size(); ++si) {
          const auto& s = d.scalars[si];
          if (!s.bytes.empty()) {
            [cmd setKernelBuffer:scalar_buf
                          offset:static_cast<NSUInteger>(scalar_offsets[i][si])
                         atIndex:static_cast<NSUInteger>(s.index)];
          }
        }

        if (d.cfg.threadgroup_mem_bytes > 0) {
          [cmd setThreadgroupMemoryLength:static_cast<NSUInteger>(d.cfg.threadgroup_mem_bytes) atIndex:0];
        }

        MTLSize grid = MTLSizeMake(d.cfg.grid_x, d.cfg.grid_y, d.cfg.grid_z);
        MTLSize tg = MTLSizeMake(d.cfg.tg_x, d.cfg.tg_y, d.cfg.tg_z);
        [cmd concurrentDispatchThreadgroups:grid threadsPerThreadgroup:tg];
      }

      size_t range_start = 0;
      std::vector<BufferArg> range_buffers;
      for (size_t i = 0; i < dispatches.size(); ++i) {
        bool has_hazard = false;
        for (const auto& nb : dispatches[i].buffers) {
          for (const auto& pb : range_buffers) {
            if (buffers_overlap(pb, nb) && (pb.writable || nb.writable)) {
              has_hazard = true;
              break;
            }
          }
          if (has_hazard) {
            break;
          }
        }
        if (has_hazard && i > range_start) {
          id<MTLIndirectComputeCommand> barrier_cmd =
              [icb indirectComputeCommandAtIndex:static_cast<NSUInteger>(i)];
          [barrier_cmd setBarrier];
          range_start = i;
          range_buffers.clear();
        }
        for (const auto& nb : dispatches[i].buffers) {
          range_buffers.push_back(nb);
        }
      }

      id<MTLCommandBuffer> opt_cb = [impl_->queue commandBuffer];
      if (opt_cb != nil) {
        id<MTLBlitCommandEncoder> blit = [opt_cb blitCommandEncoder];
        if (blit != nil) {
          [blit optimizeIndirectCommandBuffer:icb
                                    withRange:NSMakeRange(0, static_cast<NSUInteger>(dispatches.size()))];
          [blit endEncoding];
          [opt_cb commit];
          [opt_cb waitUntilCompleted];
        }
      }

      std::lock_guard<std::mutex> lock(impl_->mu);
      const uint64_t gid = impl_->next_graph_id++;
      impl_->graphs.emplace(gid, std::move(graph));
      return gid;
    }

    if (error_out) *error_out = "Compute Indirect Command Buffers require macOS 11.0+";
    return 0;
  }
}

void MetalRuntime::abort_graph_capture() {
  std::lock_guard<std::mutex> lock(impl_->mu);
  impl_->graph_capture = GraphCaptureState{};
  impl_->capturing_graph_active.store(false, std::memory_order_release);
}

bool MetalRuntime::in_graph_capture() const {
  return impl_->capturing_graph_active.load(std::memory_order_acquire);
}

double MetalRuntime::replay_graph(uint64_t graph_id, bool wait, std::string* error_out) {
  std::shared_ptr<MetalGraphEntry> graph;
  {
    std::lock_guard<std::mutex> lock(impl_->mu);
    if (impl_->device == nil || impl_->queue == nil) {
      if (error_out) *error_out = "Metal runtime uninitialized";
      return -1.0;
    }
    if (impl_->graph_capture.active) {
      if (error_out) *error_out = "Cannot replay MetalGraph while graph capture is active";
      return -1.0;
    }
    auto it = impl_->graphs.find(graph_id);
    if (it == impl_->graphs.end()) {
      if (error_out) *error_out = "Invalid or destroyed MetalGraph id";
      return -1.0;
    }
    graph = it->second;
  }

  @autoreleasepool {
    if (@available(macOS 11.0, *)) {
      id<MTLCommandBuffer> cb = wait
          ? [impl_->queue commandBufferWithUnretainedReferences]
          : [impl_->queue commandBuffer];
      if (cb == nil) {
        if (error_out) *error_out = "Failed to create Metal command buffer for graph replay";
        return -1.0;
      }
      id<MTLComputeCommandEncoder> enc =
          [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
      if (enc == nil) {
        if (error_out) *error_out = "Failed to create concurrent compute encoder for graph replay";
        return -1.0;
      }

      if (!graph->resource_ptrs.empty()) {
        [enc useResources:graph->resource_ptrs.data()
                    count:static_cast<NSUInteger>(graph->resource_ptrs.size())
                    usage:(MTLResourceUsageRead | MTLResourceUsageWrite)];
      }
      if (graph->scalar_buf != nil) {
        [enc useResource:graph->scalar_buf usage:MTLResourceUsageRead];
      }

      [enc executeCommandsInBuffer:graph->icb
                         withRange:NSMakeRange(0, static_cast<NSUInteger>(graph->command_count))];
      [enc endEncoding];

      impl_->dispatches.fetch_add(static_cast<uint64_t>(graph->command_count), std::memory_order_acq_rel);
      return impl_->commit_and_maybe_wait(
          cb, wait, nullptr, &graph->last_kernel, "MetalGraph replay command buffer error", error_out);
    }

    if (error_out) *error_out = "Compute Indirect Command Buffers require macOS 11.0+";
    return -1.0;
  }
}

void MetalRuntime::destroy_graph(uint64_t graph_id) {
  std::shared_ptr<MetalGraphEntry> doomed;
  {
    std::lock_guard<std::mutex> lock(impl_->mu);
    auto it = impl_->graphs.find(graph_id);
    if (it != impl_->graphs.end()) {
      doomed = std::move(it->second);
      impl_->graphs.erase(it);
    }
  }
}

size_t MetalRuntime::graph_command_count(uint64_t graph_id) const {
  std::lock_guard<std::mutex> lock(impl_->mu);
  auto it = impl_->graphs.find(graph_id);
  if (it == impl_->graphs.end()) {
    return 0;
  }
  return it->second->command_count;
}

double MetalRuntime::launch_kernel(
    uint64_t kernel_id,
    const std::vector<BufferArg>& buffers,
    const std::vector<ScalarArg>& scalars,
    const LaunchConfig& cfg,
    std::string* error_out) {
  const CompiledEntry* entry = impl_->get_kernel_fast(kernel_id);
  if (__builtin_expect(entry == nullptr, 0)) {
    if (error_out) *error_out = "Invalid compiled Metal kernel id";
    return -1.0;
  }

  if (__builtin_expect(entry->patch_guard_enabled.load(std::memory_order_acquire), 0)) {
    PatchGuardConfig pg;
    {
      std::lock_guard<std::mutex> lock(impl_->mu);
      pg = entry->patch_guard;
    }
    if (pg.enabled && !validate_patch_guard(pg, buffers, scalars, cfg, error_out)) {
      return -1.0;
    }
  }

  if (__builtin_expect(impl_->device == nil || impl_->queue == nil, 0)) {
    if (error_out) *error_out = "Metal runtime uninitialized";
    return -1.0;
  }

  const uint64_t tg_threads = static_cast<uint64_t>(cfg.tg_x) * cfg.tg_y * cfg.tg_z;
  if (__builtin_expect(tg_threads == 0 || tg_threads > entry->max_tg_threads, 0)) {
    if (error_out) {
      *error_out = "Threadgroup size (" + std::to_string(tg_threads) +
                   ") exceeds PSO maxTotalThreadsPerThreadgroup (" +
                   std::to_string(entry->max_tg_threads) + ") for kernel " +
                   entry->fn_name;
    }
    return -1.0;
  }

  const bool capturing_graph = impl_->capturing_graph_active.load(std::memory_order_acquire);
  const bool batching = impl_->batch_active.load(std::memory_order_acquire);

  @autoreleasepool {
    if (__builtin_expect(capturing_graph, 0)) {
      if (cfg.wait) {
        if (error_out) {
          *error_out = "launch_kernel(wait=True) is not supported during MetalGraph capture";
        }
        return -1.0;
      }
      if (!entry->supports_icb) {
        if (error_out) {
          *error_out = "Kernel '" + entry->fn_name + "' pipeline does not support Metal Indirect Command Buffers";
        }
        return -1.0;
      }

      CapturedDispatch rec;
      rec.kernel_id = kernel_id;
      rec.fn_name = entry->fn_name;
      rec.pso = entry->pso;
      rec.buffers = buffers;
      rec.retained_buffers.reserve(buffers.size());
      for (const auto& b : buffers) {
        if (!b.is_metal_buffer || b.handle == 0) {
          if (error_out) {
            *error_out = "MetalGraph capture requires Metal GPU buffers (MPS tensors); non-Metal buffer at index " +
                         std::to_string(b.index) + " is not supported";
          }
          return -1.0;
        }
        if (b.index >= kMetalMaxBufferBindings) {
          if (error_out) {
            *error_out = "MetalGraph buffer index " + std::to_string(b.index) + " exceeds Metal limit";
          }
          return -1.0;
        }
        id<MTLBuffer> buf = (__bridge id<MTLBuffer>)(void*)b.handle;
        rec.retained_buffers.push_back(buf);
      }
      for (const auto& s : scalars) {
        if (!s.bytes.empty() && s.index >= kMetalMaxBufferBindings) {
          if (error_out) {
            *error_out = "MetalGraph scalar index " + std::to_string(s.index) + " exceeds Metal limit";
          }
          return -1.0;
        }
      }
      rec.scalars = scalars;
      rec.cfg = cfg;

      std::lock_guard<std::mutex> lock(impl_->mu);
      if (!impl_->graph_capture.active) {
        if (error_out) *error_out = "MetalGraph capture ended concurrently";
        return -1.0;
      }
      impl_->graph_capture.dispatches.push_back(std::move(rec));
      return 0.0;
    }

    if (__builtin_expect(batching, 0)) {
      if (cfg.wait) {
        if (error_out) {
          *error_out =
              "launch_kernel(wait=True) is not permitted inside an active command_batch; use end_batch(wait=True)";
        }
        return -1.0;
      }

      std::lock_guard<std::mutex> lock(impl_->mu);
      if (!impl_->batch.active || impl_->batch.enc == nil) {
        if (error_out) *error_out = "Command batch ended concurrently";
        return -1.0;
      }

      id<MTLComputeCommandEncoder> enc = impl_->batch.enc;
      bool has_hazard = false;
      for (const auto& nb : buffers) {
        for (const auto& pb : impl_->batch.pending_buffers) {
          if (buffers_overlap(pb, nb) && (pb.writable || nb.writable)) {
            has_hazard = true;
            break;
          }
        }
        if (has_hazard) {
          break;
        }
      }
      bool need_cpu_alias_flush = false;
      if (!impl_->batch.cpu_buf_cache.empty()) {
        for (const auto& b : buffers) {
          if (b.is_metal_buffer) continue;
          const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(reinterpret_cast<uint8_t*>(b.handle) + b.byte_offset);
          const uint64_t alloc_bytes = b.nbytes > 0 ? b.nbytes : 4;
          const CpuBufKey cache_key{raw_addr, alloc_bytes};
          if (impl_->batch.cpu_buf_cache.find(cache_key) != impl_->batch.cpu_buf_cache.end()) {
            continue;
          }
          const uint64_t b_start = static_cast<uint64_t>(raw_addr);
          const uint64_t b_end = b_start + alloc_bytes;
          for (const auto& kv : impl_->batch.cpu_buf_cache) {
            const uint64_t p_start = static_cast<uint64_t>(kv.first.ptr);
            const uint64_t p_end = p_start + kv.first.nbytes;
            if ((b_start < p_end) && (p_start < b_end)) {
              need_cpu_alias_flush = true;
              break;
            }
          }
          if (need_cpu_alias_flush) break;
        }
      }

      if (need_cpu_alias_flush) {
        if (enc != nil) {
          [enc endEncoding];
        }
        const double flush_ms = impl_->commit_and_maybe_wait(
            impl_->batch.cb, true, &impl_->batch.copy_backs, nullptr, "Metal command batch error", error_out,
            /*mu_held=*/true);
        if (flush_ms < 0.0) {
          impl_->batch = BatchState{};
          impl_->batch_active.store(false, std::memory_order_release);
          return -1.0;
        }
        impl_->batch.accumulated_gpu_ms += flush_ms;
        impl_->batch.temp_buffers.clear();
        impl_->batch.cpu_buf_cache.clear();
        impl_->batch.copy_back_keys.clear();
        impl_->batch.copy_backs.clear();
        impl_->batch.pending_buffers.clear();
        impl_->batch.dispatch_count = 0;
        impl_->batch.last_tg_mem_bytes = 0;
        impl_->batch.cb = [impl_->queue commandBuffer];
        if (impl_->batch.cb == nil) {
          if (error_out) *error_out = "Failed to allocate Metal command buffer during CPU alias flush";
          impl_->batch = BatchState{};
          impl_->batch_active.store(false, std::memory_order_release);
          return -1.0;
        }
        impl_->batch.enc = [impl_->batch.cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (impl_->batch.enc == nil) {
          if (error_out) *error_out = "Failed to allocate Metal compute encoder during CPU alias flush";
          impl_->batch = BatchState{};
          impl_->batch_active.store(false, std::memory_order_release);
          return -1.0;
        }
        enc = impl_->batch.enc;
      }

      if (has_hazard && !need_cpu_alias_flush) {
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        impl_->batch.pending_buffers.clear();
      }
      for (const auto& nb : buffers) {
        impl_->batch.pending_buffers.push_back(nb);
      }

      [enc setComputePipelineState:entry->pso];

      for (const auto& b : buffers) {
        if (b.is_metal_buffer) {
          __unsafe_unretained id<MTLBuffer> buf = (__bridge id<MTLBuffer>)(void*)b.handle;
          [enc setBuffer:buf offset:static_cast<NSUInteger>(b.byte_offset) atIndex:b.index];
        } else {
          uint8_t* raw_ptr = reinterpret_cast<uint8_t*>(b.handle) + b.byte_offset;
          const uint64_t alloc_bytes = b.nbytes > 0 ? b.nbytes : 4;
          const CpuBufKey cache_key{reinterpret_cast<uintptr_t>(raw_ptr), alloc_bytes};
          id<MTLBuffer> buf = nil;
          auto it = impl_->batch.cpu_buf_cache.find(cache_key);
          if (it != impl_->batch.cpu_buf_cache.end()) {
            buf = it->second;
            if (b.writable && !is_page_aligned(reinterpret_cast<uintptr_t>(raw_ptr), alloc_bytes)) {
              if (impl_->batch.copy_back_keys.insert(cache_key).second) {
                impl_->batch.copy_backs.push_back(CpuCopyBack{raw_ptr, buf, b.nbytes});
              }
              impl_->batch.needs_sync = true;
            }
          } else if (is_page_aligned(reinterpret_cast<uintptr_t>(raw_ptr), alloc_bytes)) {
            buf = [impl_->device newBufferWithBytesNoCopy:raw_ptr
                                                   length:static_cast<NSUInteger>(alloc_bytes)
                                                  options:MTLResourceStorageModeShared
                                              deallocator:nil];
            impl_->batch.temp_buffers.push_back(buf);
            impl_->batch.cpu_buf_cache.emplace(cache_key, buf);
            impl_->batch.needs_sync = true;
          } else {
            buf = [impl_->device newBufferWithBytes:raw_ptr
                                             length:static_cast<NSUInteger>(alloc_bytes)
                                            options:MTLResourceStorageModeShared];
            impl_->batch.temp_buffers.push_back(buf);
            impl_->batch.cpu_buf_cache.emplace(cache_key, buf);
            if (b.writable) {
              if (impl_->batch.copy_back_keys.insert(cache_key).second) {
                impl_->batch.copy_backs.push_back(CpuCopyBack{raw_ptr, buf, b.nbytes});
              }
              impl_->batch.needs_sync = true;
            }
          }
          [enc setBuffer:buf offset:0 atIndex:b.index];
        }
      }

      for (const auto& s : scalars) {
        if (!s.bytes.empty()) {
          [enc setBytes:s.bytes.data() length:s.bytes.size() atIndex:s.index];
        }
      }

      if (cfg.threadgroup_mem_bytes > 0) {
        [enc setThreadgroupMemoryLength:cfg.threadgroup_mem_bytes atIndex:0];
        impl_->batch.last_tg_mem_bytes = cfg.threadgroup_mem_bytes;
      } else if (impl_->batch.last_tg_mem_bytes > 0) {
        [enc setThreadgroupMemoryLength:0 atIndex:0];
        impl_->batch.last_tg_mem_bytes = 0;
      }

      MTLSize grid = MTLSizeMake(cfg.grid_x, cfg.grid_y, cfg.grid_z);
      MTLSize tg = MTLSizeMake(cfg.tg_x, cfg.tg_y, cfg.tg_z);
      [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];

      impl_->batch.dispatch_count += 1;
      impl_->dispatches.fetch_add(1, std::memory_order_release);
      impl_->last_kernel_id.store(kernel_id, std::memory_order_release);
      return 0.0;
    }

    // Zero-copy Metal fast path: no CPU staging buffers, no mutex on wait=true,
    // unretained command buffer when synchronous, and batched setBuffers:.
    bool all_metal = true;
    const size_t n_bufs = buffers.size();
    for (size_t i = 0; i < n_bufs; ++i) {
      if (__builtin_expect(!buffers[i].is_metal_buffer, 0)) {
        all_metal = false;
        break;
      }
    }

    if (__builtin_expect(all_metal, 1)) {
      id<MTLCommandBuffer> cb = cfg.wait
          ? [impl_->queue commandBufferWithUnretainedReferences]
          : [impl_->queue commandBuffer];
      if (__builtin_expect(cb == nil, 0)) {
        if (error_out) *error_out = "Failed to create Metal command buffer";
        return -1.0;
      }
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      if (__builtin_expect(enc == nil, 0)) {
        if (error_out) *error_out = "Failed to create Metal compute command encoder";
        return -1.0;
      }
      [enc setComputePipelineState:entry->pso];

      if (n_bufs > 0 && n_bufs <= kMetalMaxBufferBindings) {
        bool contiguous = true;
        for (size_t i = 0; i < n_bufs; ++i) {
          if (buffers[i].index != static_cast<uint32_t>(i)) {
            contiguous = false;
            break;
          }
        }
        if (__builtin_expect(contiguous, 1)) {
          __unsafe_unretained id<MTLBuffer> mtl_bufs[kMetalMaxBufferBindings];
          NSUInteger mtl_offs[kMetalMaxBufferBindings];
          for (size_t i = 0; i < n_bufs; ++i) {
            mtl_bufs[i] = (__bridge id<MTLBuffer>)(void*)buffers[i].handle;
            mtl_offs[i] = static_cast<NSUInteger>(buffers[i].byte_offset);
          }
          [enc setBuffers:mtl_bufs
                  offsets:mtl_offs
                withRange:NSMakeRange(0, static_cast<NSUInteger>(n_bufs))];
        } else {
          for (size_t i = 0; i < n_bufs; ++i) {
            __unsafe_unretained id<MTLBuffer> buf = (__bridge id<MTLBuffer>)(void*)buffers[i].handle;
            [enc setBuffer:buf offset:static_cast<NSUInteger>(buffers[i].byte_offset) atIndex:buffers[i].index];
          }
        }
      } else {
        for (const auto& b : buffers) {
          __unsafe_unretained id<MTLBuffer> buf = (__bridge id<MTLBuffer>)(void*)b.handle;
          [enc setBuffer:buf offset:static_cast<NSUInteger>(b.byte_offset) atIndex:b.index];
        }
      }

      for (const auto& s : scalars) {
        if (!s.bytes.empty()) {
          [enc setBytes:s.bytes.data() length:s.bytes.size() atIndex:s.index];
        }
      }

      if (cfg.threadgroup_mem_bytes > 0) {
        [enc setThreadgroupMemoryLength:cfg.threadgroup_mem_bytes atIndex:0];
      }

      const MTLSize grid = MTLSizeMake(cfg.grid_x, cfg.grid_y, cfg.grid_z);
      const MTLSize tg = MTLSizeMake(cfg.tg_x, cfg.tg_y, cfg.tg_z);
      [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
      [enc endEncoding];

      impl_->dispatches.fetch_add(1, std::memory_order_release);
      impl_->last_kernel_id.store(kernel_id, std::memory_order_release);

      if (cfg.wait) {
        id<MTLCommandBuffer> older = nil;
        if (__builtin_expect(impl_->has_pending_cmd_buf.load(std::memory_order_acquire), 0)) {
          std::lock_guard<std::mutex> lock(impl_->mu);
          older = impl_->last_cmd_buf;
        }
        [cb commit];
        [cb waitUntilCompleted];
        if (__builtin_expect(older != nil, 0)) {
          std::lock_guard<std::mutex> lock(impl_->mu);
          if (impl_->last_cmd_buf == older) {
            impl_->last_cmd_buf = nil;
            impl_->has_pending_cmd_buf.store(false, std::memory_order_release);
          }
        }
        if (__builtin_expect([cb status] == MTLCommandBufferStatusError, 0)) {
          if (error_out) {
            NSError* err = [cb error];
            *error_out = err ? [[err localizedDescription] UTF8String] : "Metal command buffer error";
          }
          return -1.0;
        }
        return command_buffer_gpu_ms(cb);
      }

      {
        std::lock_guard<std::mutex> lock(impl_->mu);
        [cb commit];
        impl_->last_cmd_buf = cb;
        impl_->has_pending_cmd_buf.store(true, std::memory_order_release);
      }
      return 0.0;
    }

    std::vector<CpuCopyBack> copy_backs;
    std::vector<id<MTLBuffer>> temp_buffers;
    bool needs_sync = cfg.wait;

    id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:entry->pso];

    for (const auto& b : buffers) {
      if (b.is_metal_buffer) {
        __unsafe_unretained id<MTLBuffer> buf = (__bridge id<MTLBuffer>)(void*)b.handle;
        [enc setBuffer:buf offset:static_cast<NSUInteger>(b.byte_offset) atIndex:b.index];
      } else {
        uint8_t* raw_ptr = reinterpret_cast<uint8_t*>(b.handle) + b.byte_offset;
        uint64_t alloc_bytes = b.nbytes > 0 ? b.nbytes : 4;
        if (is_page_aligned(reinterpret_cast<uintptr_t>(raw_ptr), alloc_bytes)) {
          id<MTLBuffer> buf = [impl_->device newBufferWithBytesNoCopy:raw_ptr
                                                               length:static_cast<NSUInteger>(alloc_bytes)
                                                              options:MTLResourceStorageModeShared
                                                          deallocator:nil];
          temp_buffers.push_back(buf);
          [enc setBuffer:buf offset:0 atIndex:b.index];
          needs_sync = true;
        } else {
          id<MTLBuffer> buf = [impl_->device newBufferWithBytes:raw_ptr
                                                         length:static_cast<NSUInteger>(alloc_bytes)
                                                        options:MTLResourceStorageModeShared];
          temp_buffers.push_back(buf);
          [enc setBuffer:buf offset:0 atIndex:b.index];
          if (b.writable) {
            copy_backs.push_back(CpuCopyBack{raw_ptr, buf, b.nbytes});
            needs_sync = true;
          }
        }
      }
    }

    for (const auto& s : scalars) {
      if (!s.bytes.empty()) {
        [enc setBytes:s.bytes.data() length:s.bytes.size() atIndex:s.index];
      }
    }

    if (cfg.threadgroup_mem_bytes > 0) {
      [enc setThreadgroupMemoryLength:cfg.threadgroup_mem_bytes atIndex:0];
    }

    MTLSize grid = MTLSizeMake(cfg.grid_x, cfg.grid_y, cfg.grid_z);
    MTLSize tg = MTLSizeMake(cfg.tg_x, cfg.tg_y, cfg.tg_z);
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    [enc endEncoding];

    impl_->dispatches.fetch_add(1, std::memory_order_release);
    impl_->last_kernel_id.store(kernel_id, std::memory_order_release);
    return impl_->commit_and_maybe_wait(
        cb, needs_sync, &copy_backs, nullptr, "Metal command buffer error", error_out);
  }
}

bool MetalRuntime::compile_msl_smoke(
    const std::string& msl_source, const std::string& fn_name, std::string* error_out) {
  std::string key = "smoke::" + fn_name + "::" + std::to_string(std::hash<std::string>{}(msl_source));
  return compile_kernel(key, msl_source, fn_name, false, error_out) != 0;
}

}  // namespace tenon::m1::runtime
