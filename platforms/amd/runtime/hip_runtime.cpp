#define __HIP_PLATFORM_AMD__ 1
#include "hip_runtime.hpp"

#include <hip/hip_runtime.h>
#include <array>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace fs = std::filesystem;

namespace tenon::amd::runtime {

namespace {

static std::string fnv1a_hex(const std::string &s) {
  uint64_t h1 = 14695981039346656037ULL;
  uint64_t h2 = 1099511628211ULL;
  for (unsigned char c : s) {
    h1 ^= c;
    h1 *= 1099511628211ULL;
    h2 = (h2 * 1315423911ULL) ^ c;
  }
  std::ostringstream os;
  os << std::hex << std::setfill('0') << std::setw(16) << h1 << std::setw(16) << h2;
  return os.str();
}

static fs::path get_cache_dir() {
  const char *env = std::getenv("TRITON_CACHE_DIR");
  if (env && *env) {
    return fs::path(env) / "tenon_amd_hsaco";
  }
  const char *home = std::getenv("HOME");
  if (home && *home) {
    return fs::path(home) / ".cache" / "tenon_amd" / "hsaco";
  }
  return fs::temp_directory_path() / "tenon_amd_hsaco";
}

static std::string read_file_bytes(const fs::path &p) {
  std::ifstream ifs(p, std::ios::binary);
  if (!ifs) {
    throw std::runtime_error("cannot read file: " + p.string());
  }
  std::ostringstream ss;
  ss << ifs.rdbuf();
  return ss.str();
}

static void write_file_text(const fs::path &p, const std::string &txt) {
  fs::create_directories(p.parent_path());
  std::ofstream ofs(p, std::ios::binary);
  if (!ofs) {
    throw std::runtime_error("cannot write file: " + p.string());
  }
  ofs.write(txt.data(), static_cast<std::streamsize>(txt.size()));
}

static std::string run_cmd_capture(const std::string &cmd, int &rc) {
  std::string full = cmd + " 2>&1";
  FILE *pipe = popen(full.c_str(), "r");
  if (!pipe) {
    rc = -1;
    return "popen failed";
  }
  std::string out;
  std::array<char, 4096> buf{};
  while (fgets(buf.data(), static_cast<int>(buf.size()), pipe) != nullptr) {
    out += buf.data();
  }
  int status = pclose(pipe);
  rc = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
  return out;
}

static void check_hip(hipError_t err, const char *ctx) {
  if (err != hipSuccess) {
    throw std::runtime_error(std::string(ctx) + ": " + hipGetErrorString(err));
  }
}

struct LoadedKernel {
  uint64_t id = 0;
  hipModule_t mod = nullptr;
  hipFunction_t func = nullptr;
  uint32_t dynamic_lds_bytes = 0;
  std::string kernel_name;
  KernelStats stats;
};

struct RuntimeState {
  std::mutex mu;
  uint64_t next_id = 1;
  std::atomic<uint64_t> cache_epoch{1};
  std::atomic<uint64_t> dispatch_count{0};
  std::unordered_map<std::string, uint64_t> key_to_id;
  std::unordered_map<uint64_t, LoadedKernel> kernels;
};

RuntimeState &get_state() {
  static RuntimeState st;
  return st;
}

} // namespace

HipRuntime &HipRuntime::instance() {
  static HipRuntime inst;
  return inst;
}

uint64_t HipRuntime::compile_hip_source(const std::string &hip_source,
                                        const std::string &kernel_name,
                                        uint32_t dynamic_lds_bytes,
                                        bool fast_math,
                                        const std::string &arch) {
  RuntimeState &st = get_state();
  const std::string key =
      arch + "|" + kernel_name + "|" + (fast_math ? "1" : "0") + "|" +
      fnv1a_hex(hip_source);

  {
    std::lock_guard<std::mutex> lk(st.mu);
    auto it = st.key_to_id.find(key);
    if (it != st.key_to_id.end()) {
      return it->second;
    }
  }

  fs::path cache_dir = get_cache_dir();
  fs::create_directories(cache_dir);
  std::string stem = kernel_name + "_" + arch + "_" + fnv1a_hex(key);
  fs::path hip_path = cache_dir / (stem + ".hip");
  fs::path hsaco_path = cache_dir / (stem + ".hsaco");
  std::string build_log;

  if (!fs::exists(hsaco_path) || fs::file_size(hsaco_path) == 0) {
    write_file_text(hip_path, hip_source);
    std::ostringstream cmd;
    cmd << std::quoted(TENON_HIPCC) << " -O3 --genco --offload-arch=" << arch
        << (fast_math ? " -ffast-math" : "")
        << " \"" << hip_path.string() << "\" -o \"" << hsaco_path.string() << "\"";
    int rc = 0;
    build_log = run_cmd_capture(cmd.str(), rc);
    if (rc != 0 || !fs::exists(hsaco_path)) {
      throw std::runtime_error("hipcc compile failed for " + kernel_name +
                               " (" + arch + "):\n" + build_log);
    }
  }

  std::string hsaco_data = read_file_bytes(hsaco_path);
  hipModule_t mod = nullptr;
  hipFunction_t func = nullptr;
  check_hip(hipModuleLoadData(&mod, hsaco_data.data()), "hipModuleLoadData");
  check_hip(hipModuleGetFunction(&func, mod, kernel_name.c_str()),
            "hipModuleGetFunction");

  std::lock_guard<std::mutex> lk(st.mu);
  auto it = st.key_to_id.find(key);
  if (it != st.key_to_id.end()) {
    (void)hipModuleUnload(mod);
    return it->second;
  }

  uint64_t kid = st.next_id++;
  LoadedKernel lk_entry;
  lk_entry.id = kid;
  lk_entry.mod = mod;
  lk_entry.func = func;
  lk_entry.dynamic_lds_bytes = dynamic_lds_bytes;
  lk_entry.kernel_name = kernel_name;
  lk_entry.stats.arch = arch;
  lk_entry.stats.hsaco_path = hsaco_path.string();
  lk_entry.stats.hsaco_bytes = hsaco_data.size();
  lk_entry.stats.build_log = std::move(build_log);
  st.kernels.emplace(kid, std::move(lk_entry));
  st.key_to_id.emplace(key, kid);
  return kid;
}

OfflineCompileResult HipRuntime::compile_hip_offline(
    const std::string &hip_source, const std::string &kernel_name,
    const std::string &arch, const std::string &out_dir, bool fast_math) {
  OfflineCompileResult res;
  res.arch = arch;
  fs::path dir = out_dir.empty() ? (get_cache_dir() / "offline") : fs::path(out_dir);
  fs::create_directories(dir);
  std::string stem = kernel_name + "_" + arch + "_" + fnv1a_hex(hip_source);
  fs::path hip_path = dir / (stem + ".hip");
  fs::path asm_path = dir / (stem + ".s");
  fs::path hsaco_path = dir / (stem + ".hsaco");
  write_file_text(hip_path, hip_source);

  int rc1 = 0;
  std::ostringstream cmd_s;
  cmd_s << std::quoted(TENON_HIPCC) << " -O3 -S --offload-device-only --offload-arch="
        << arch << (fast_math ? " -ffast-math" : "")
        << " \"" << hip_path.string() << "\" -o \"" << asm_path.string() << "\"";
  std::string log_s = run_cmd_capture(cmd_s.str(), rc1);
  if (rc1 != 0 || !fs::exists(asm_path)) {
    res.error = "hipcc -S failed for " + arch + ": " + log_s;
    return res;
  }

  int rc2 = 0;
  std::ostringstream cmd_h;
  cmd_h << std::quoted(TENON_HIPCC) << " -O3 --genco --offload-arch=" << arch
        << (fast_math ? " -ffast-math" : "")
        << " \"" << hip_path.string() << "\" -o \"" << hsaco_path.string() << "\"";
  std::string log_h = run_cmd_capture(cmd_h.str(), rc2);
  if (rc2 != 0 || !fs::exists(hsaco_path)) {
    res.error = "hipcc --genco failed for " + arch + ": " + log_h;
    return res;
  }

  res.ok = true;
  res.asm_path = asm_path.string();
  res.hsaco_path = hsaco_path.string();
  res.asm_text = read_file_bytes(asm_path);
  res.hsaco_bytes = fs::file_size(hsaco_path);
  return res;
}

void HipRuntime::launch_kernel(uint64_t kernel_id,
                               uint32_t gx, uint32_t gy, uint32_t gz,
                               uint32_t bx, uint32_t by, uint32_t bz,
                               uint32_t dynamic_lds_bytes,
                               uint64_t stream_ptr,
                               const std::vector<ArgValue> &args) {
  std::vector<void *> ptrs(args.size());
  for (size_t i = 0; i < args.size(); ++i) {
    switch (args[i].kind) {
    case ArgKind::Ptr: ptrs[i] = const_cast<uint64_t *>(&args[i].ptr); break;
    case ArgKind::I64: ptrs[i] = const_cast<int64_t *>(&args[i].i64); break;
    case ArgKind::I32: ptrs[i] = const_cast<int32_t *>(&args[i].i32); break;
    case ArgKind::U32: ptrs[i] = const_cast<uint32_t *>(&args[i].u32); break;
    case ArgKind::F32: ptrs[i] = const_cast<float *>(&args[i].f32); break;
    case ArgKind::F64: ptrs[i] = const_cast<double *>(&args[i].f64); break;
    }
  }
  launch_kernel_raw(kernel_id, gx, gy, gz, bx, by, bz, dynamic_lds_bytes,
                    stream_ptr, ptrs.empty() ? nullptr : ptrs.data());
}

void HipRuntime::launch_kernel_raw(uint64_t kernel_id,
                                   uint32_t gx, uint32_t gy, uint32_t gz,
                                   uint32_t bx, uint32_t by, uint32_t bz,
                                   uint32_t dynamic_lds_bytes,
                                   uint64_t stream_ptr,
                                   void **kernel_params) {
  hipFunction_t func = nullptr;
  {
    RuntimeState &st = get_state();
    std::lock_guard<std::mutex> lk(st.mu);
    auto it = st.kernels.find(kernel_id);
    if (it == st.kernels.end()) {
      throw std::runtime_error("unknown kernel_id: " + std::to_string(kernel_id));
    }
    func = it->second.func;
  }
  hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
  check_hip(hipModuleLaunchKernel(func, gx, gy, gz, bx, by, bz,
                                  dynamic_lds_bytes, stream, kernel_params,
                                  nullptr),
            "hipModuleLaunchKernel");
  get_state().dispatch_count.fetch_add(1, std::memory_order_relaxed);
}

uintptr_t HipRuntime::get_hip_function_handle(uint64_t kernel_id) const {
  RuntimeState &st = get_state();
  std::lock_guard<std::mutex> lk(st.mu);
  auto it = st.kernels.find(kernel_id);
  if (it == st.kernels.end()) {
    throw std::runtime_error("unknown kernel_id: " + std::to_string(kernel_id));
  }
  return reinterpret_cast<uintptr_t>(it->second.func);
}

void HipRuntime::launch_function_raw(uintptr_t func_handle,
                                     uint32_t gx, uint32_t gy, uint32_t gz,
                                     uint32_t bx, uint32_t by, uint32_t bz,
                                     uint32_t dynamic_lds_bytes,
                                     uint64_t stream_ptr,
                                     void **kernel_params) {
  hipFunction_t func = reinterpret_cast<hipFunction_t>(func_handle);
  hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
  check_hip(hipModuleLaunchKernel(func, gx, gy, gz, bx, by, bz,
                                  dynamic_lds_bytes, stream, kernel_params,
                                  nullptr),
            "hipModuleLaunchKernel");
  get_state().dispatch_count.fetch_add(1, std::memory_order_relaxed);
}

void HipRuntime::synchronize(uint64_t stream_ptr) {
  if (stream_ptr == 0) {
    check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize");
  } else {
    check_hip(hipStreamSynchronize(reinterpret_cast<hipStream_t>(stream_ptr)),
              "hipStreamSynchronize");
  }
}

KernelStats HipRuntime::get_kernel_stats(uint64_t kernel_id) const {
  RuntimeState &st = get_state();
  std::lock_guard<std::mutex> lk(st.mu);
  auto it = st.kernels.find(kernel_id);
  if (it == st.kernels.end())
    return KernelStats{};
  return it->second.stats;
}

uint64_t HipRuntime::get_cache_epoch() const noexcept {
  return get_state().cache_epoch.load(std::memory_order_relaxed);
}

void HipRuntime::clear_cache() {
  RuntimeState &st = get_state();
  std::lock_guard<std::mutex> lk(st.mu);
  for (auto &kv : st.kernels) {
    if (kv.second.mod) {
      (void)hipModuleUnload(kv.second.mod);
    }
  }
  st.kernels.clear();
  st.key_to_id.clear();
  st.cache_epoch.fetch_add(1, std::memory_order_relaxed);
}

uint64_t HipRuntime::get_dispatch_count() const noexcept {
  return get_state().dispatch_count.load(std::memory_order_relaxed);
}

void HipRuntime::reset_dispatch_count() noexcept {
  get_state().dispatch_count.store(0, std::memory_order_relaxed);
}

} // namespace tenon::amd::runtime

extern "C" {

__attribute__((visibility("default")))
uint64_t tenon_amd_c_compile_hip(const char *hip_source, const char *kernel_name,
                                 uint32_t dynamic_lds_bytes, int fast_math,
                                 const char *arch) {
  if (!hip_source || !kernel_name)
    return 0;
  try {
    return tenon::amd::runtime::HipRuntime::instance().compile_hip_source(
        hip_source, kernel_name, dynamic_lds_bytes, fast_math != 0,
        arch ? arch : "gfx90a");
  } catch (...) {
    return 0;
  }
}

__attribute__((visibility("default")))
int tenon_amd_c_launch_raw(uint64_t kernel_id, uint32_t gx, uint32_t gy,
                           uint32_t gz, uint32_t bx, uint32_t by, uint32_t bz,
                           uint32_t dynamic_lds_bytes, uint64_t stream_ptr,
                           void **kernel_params) {
  try {
    tenon::amd::runtime::HipRuntime::instance().launch_kernel_raw(
        kernel_id, gx, gy, gz, bx, by, bz, dynamic_lds_bytes, stream_ptr,
        kernel_params);
    return 0;
  } catch (...) {
    return -1;
  }
}

__attribute__((visibility("default")))
int tenon_amd_c_synchronize(uint64_t stream_ptr) {
  try {
    tenon::amd::runtime::HipRuntime::instance().synchronize(stream_ptr);
    return 0;
  } catch (...) {
    return -1;
  }
}

} // extern "C"
