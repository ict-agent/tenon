#include "acl_runtime.hpp"

#include <acl/acl.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <functional>
#include <memory>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <thread>
#include <unordered_map>

namespace phylon::ascend950 {
namespace {

namespace fs = std::filesystem;

constexpr const char* kDefaultAscendHome = "/usr/local/Ascend/cann-9.3.0";
constexpr const char* kCompilerAbiTag = "phylon-dav3510-cann930-v1";

// Minimal RFC 6234 SHA-256 implementation (zero external crypto dependencies).
class Sha256 {
 public:
  Sha256() { reset(); }

  void reset() {
    state_ = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
              0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    bit_len_ = 0;
    buf_len_ = 0;
  }

  void update(const void* data, size_t len) {
    const auto* bytes = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) {
      buf_[buf_len_++] = bytes[i];
      if (buf_len_ == 64) {
        transform(buf_.data());
        bit_len_ += 512;
        buf_len_ = 0;
      }
    }
  }

  void update_str(const std::string& s) {
    update(s.data(), s.size());
    const uint8_t sep = 0xff;
    update(&sep, 1);
  }

  std::string digest_hex() {
    uint64_t total_bits = bit_len_ + static_cast<uint64_t>(buf_len_) * 8;
    buf_[buf_len_++] = 0x80;
    if (buf_len_ > 56) {
      while (buf_len_ < 64) buf_[buf_len_++] = 0;
      transform(buf_.data());
      buf_len_ = 0;
    }
    while (buf_len_ < 56) buf_[buf_len_++] = 0;
    for (int i = 7; i >= 0; --i) {
      buf_[buf_len_++] = static_cast<uint8_t>((total_bits >> (i * 8)) & 0xffu);
    }
    transform(buf_.data());

    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(64, '0');
    for (size_t i = 0; i < 8; ++i) {
      uint32_t w = state_[i];
      for (int j = 7; j >= 0; --j) {
        out[i * 8 + static_cast<size_t>(j)] = kHex[w & 0xfu];
        w >>= 4;
      }
    }
    return out;
  }

 private:
  static inline uint32_t rotr(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32 - n));
  }

  void transform(const uint8_t block[64]) {
    static constexpr uint32_t kK[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffaU, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
      w[i] = (static_cast<uint32_t>(block[i * 4]) << 24) |
             (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
             (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
             (static_cast<uint32_t>(block[i * 4 + 3]));
    }
    for (int i = 16; i < 64; ++i) {
      uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
    uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
    for (int i = 0; i < 64; ++i) {
      uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      uint32_t ch = (e & f) ^ ((~e) & g);
      uint32_t temp1 = h + S1 + ch + kK[i] + w[i];
      uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      uint32_t temp2 = S0 + maj;
      h = g; g = f; f = e; e = d + temp1;
      d = c; c = b; b = a; a = temp1 + temp2;
    }
    state_[0] += a; state_[1] += b; state_[2] += c; state_[3] += d;
    state_[4] += e; state_[5] += f; state_[6] += g; state_[7] += h;
  }

  std::array<uint32_t, 8> state_{};
  std::array<uint8_t, 64> buf_{};
  uint64_t bit_len_ = 0;
  size_t buf_len_ = 0;
};

struct RuntimeState {
  std::mutex mu;
  std::unordered_map<std::string, aclrtBinHandle> bin_cache;
  std::unordered_map<std::string, aclrtFuncHandle> func_cache;
  std::atomic<uint64_t> dispatch_count{0};
  std::atomic<uint64_t> disk_cache_hits{0};
  std::atomic<uint64_t> compilations{0};
  std::atomic<uint64_t> mem_handle_hits{0};
  std::atomic<uint64_t> binaries_loaded{0};
};

RuntimeState& global_state() {
  static RuntimeState* s = new RuntimeState();
  return *s;
}

std::string get_ascend_home() {
  const char* env = std::getenv("ASCEND_HOME_PATH");
  if (env && env[0] != '\0') return std::string(env);
  return std::string(kDefaultAscendHome);
}

std::string resolve_cache_dir(const std::string& requested) {
  if (!requested.empty()) return requested;
  const char* env = std::getenv("PHYLON_950DT_CACHE_DIR");
  if (env && env[0] != '\0') return std::string(env);
  const char* home = std::getenv("HOME");
  return (fs::path(home && *home ? home : ".") / ".cache/phylon/ascend_950dt").string();
}

bool read_file_bytes(const std::string& path, std::vector<uint8_t>& out, std::string& err) {
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs) {
    err = "Failed to open file: " + path;
    return false;
  }
  const auto sz = ifs.tellg();
  if (sz < 0) {
    err = "Failed to determine file size: " + path;
    return false;
  }
  out.resize(static_cast<size_t>(sz));
  ifs.seekg(0);
  if (sz > 0 && !ifs.read(reinterpret_cast<char*>(out.data()), sz)) {
    err = "Failed to read file bytes: " + path;
    return false;
  }
  return true;
}

int run_subprocess(const std::vector<std::string>& argv, std::string& combined_output) {
  int pipefd[2];
  if (::pipe(pipefd) != 0) {
    combined_output = std::string("pipe() failed: ") + std::strerror(errno);
    return -1;
  }

  pid_t pid = ::fork();
  if (pid < 0) {
    ::close(pipefd[0]);
    ::close(pipefd[1]);
    combined_output = std::string("fork() failed: ") + std::strerror(errno);
    return -1;
  }

  if (pid == 0) {
    ::close(pipefd[0]);
    ::dup2(pipefd[1], STDOUT_FILENO);
    ::dup2(pipefd[1], STDERR_FILENO);
    ::close(pipefd[1]);

    std::vector<char*> c_argv;
    c_argv.reserve(argv.size() + 1);
    for (const auto& s : argv) {
      c_argv.push_back(const_cast<char*>(s.c_str()));
    }
    c_argv.push_back(nullptr);
    ::execv(c_argv[0], c_argv.data());
    _exit(127);
  }

  ::close(pipefd[1]);
  combined_output.clear();
  char buf[4096];
  ssize_t n = 0;
  while ((n = ::read(pipefd[0], buf, sizeof(buf))) > 0) {
    combined_output.append(buf, static_cast<size_t>(n));
  }
  ::close(pipefd[0]);

  int status = 0;
  while (::waitpid(pid, &status, 0) < 0) {
    if (errno != EINTR) {
      combined_output += "\nwaitpid() failed";
      return -1;
    }
  }
  if (WIFEXITED(status)) return WEXITSTATUS(status);
  return -1;
}

void copy_cstr(const std::string& src, char* dst, size_t dst_len) {
  if (!dst || dst_len == 0) return;
  const size_t n = std::min(src.size(), dst_len - 1);
  std::memcpy(dst, src.data(), n);
  dst[n] = '\0';
}

}  // namespace

void HostArgsBuffer::align_to(size_t align) {
  const size_t rem = buf_.size() % align;
  if (rem != 0) {
    buf_.insert(buf_.end(), align - rem, 0);
  }
}

void HostArgsBuffer::append_bytes(const void* src, size_t n) {
  const auto* p = static_cast<const uint8_t*>(src);
  buf_.insert(buf_.end(), p, p + n);
}

void HostArgsBuffer::append(const KernelArg& arg) {
  switch (arg.kind) {
    case ArgKind::Ptr:
    case ArgKind::Int64:
    case ArgKind::UInt64:
    case ArgKind::Float64: {
      align_to(8);
      append_bytes(&arg.bits, 8);
      break;
    }
    case ArgKind::Int32:
    case ArgKind::UInt32:
    case ArgKind::Float32: {
      align_to(4);
      uint32_t v32 = static_cast<uint32_t>(arg.bits & 0xffffffffu);
      append_bytes(&v32, 4);
      break;
    }
  }
}

void HostArgsBuffer::finalize() {
  align_to(8);
}

AclRuntime& AclRuntime::instance() {
  static AclRuntime inst;
  return inst;
}

AclRuntime::~AclRuntime() = default;

std::string AclRuntime::sha256_hex(const void* data, size_t len) {
  Sha256 h;
  h.update(data, len);
  return h.digest_hex();
}

bool AclRuntime::compile_asc_to_aibin(const std::string& asc_source,
                                      const CompileOptions& opts,
                                      std::string& out_cache_key,
                                      std::string& out_aibin_path,
                                      std::string& out_error) {
  const std::string ascend_home = get_ascend_home();
  const std::string cache_dir = resolve_cache_dir(opts.cache_dir);

  std::error_code ec;
  fs::create_directories(cache_dir, ec);
  if (ec) {
    out_error = "Failed to create cache directory " + cache_dir + ": " + ec.message();
    return false;
  }

  // Build content-addressed SHA-256 key incorporating source, device header, and flags.
  Sha256 hasher;
  hasher.update_str(kCompilerAbiTag);
  hasher.update_str(ascend_home);
  hasher.update_str(asc_source);
  if (!opts.runtime_include_dir.empty()) {
    const std::string hdr_path = opts.runtime_include_dir + "/phylon_dav3510.h";
    std::vector<uint8_t> hdr_bytes;
    std::string ignore_err;
    if (read_file_bytes(hdr_path, hdr_bytes, ignore_err)) {
      hasher.update(hdr_bytes.data(), hdr_bytes.size());
    }
  }
  for (const auto& inc : opts.extra_include_dirs) {
    hasher.update_str(inc);
  }
  for (const auto& flg : opts.extra_flags) {
    hasher.update_str(flg);
  }
  out_cache_key = hasher.digest_hex();
  out_aibin_path = cache_dir + "/" + out_cache_key + ".aibin";

  auto& st = global_state();
  if (!opts.force_rebuild && fs::exists(out_aibin_path, ec) && fs::file_size(out_aibin_path, ec) > 0) {
    st.disk_cache_hits.fetch_add(1, std::memory_order_relaxed);
    return true;
  }

  static std::atomic<uint64_t> tmp_seq{0};
  const uint64_t seq = tmp_seq.fetch_add(1, std::memory_order_relaxed);
  const std::string pid_tag = std::to_string(static_cast<long>(::getpid())) + "_" + std::to_string(seq);
  const std::string tmp_asc = cache_dir + "/.tmp_" + out_cache_key.substr(0, 16) + "_" + pid_tag + ".asc";
  const std::string tmp_obj = cache_dir + "/.tmp_" + out_cache_key.substr(0, 16) + "_" + pid_tag + ".rel.o";
  const std::string tmp_bin = cache_dir + "/.tmp_" + out_cache_key.substr(0, 16) + "_" + pid_tag + ".aibin";

  const bool keep_temp = (std::getenv("PHYLON_950DT_KEEP_TEMP") != nullptr);
  auto cleanup = [&]() {
    if (!keep_temp) {
      ::unlink(tmp_asc.c_str());
      ::unlink(tmp_obj.c_str());
    }
    ::unlink(tmp_bin.c_str());
  };

  {
    std::ofstream ofs(tmp_asc, std::ios::binary | std::ios::trunc);
    if (!ofs) {
      out_error = "Failed to write temporary .asc file: " + tmp_asc;
      return false;
    }
    ofs.write(asc_source.data(), static_cast<std::streamsize>(asc_source.size()));
    if (!ofs.good()) {
      out_error = "Failed while writing temporary .asc file: " + tmp_asc;
      cleanup();
      return false;
    }
  }

  const std::string bisheng = ascend_home + "/bin/bisheng";
  const std::string lld = ascend_home + "/bin/ld.lld";
  const std::string asc_inc = ascend_home + "/asc/include";

  std::vector<std::string> compile_argv = {
      bisheng,
      "-O2",
      "-fPIC",
      "-std=c++20",
      "-mllvm",
      "-enable-hiipu-vf-loop-unroll",
      "-mllvm",
      "-cce-aicore-dcpreload-args=false",
      "--npu-arch=dav-3510",
      "--cce-aicore-only",
      "-I" + asc_inc,
  };
  if (!opts.runtime_include_dir.empty()) {
    compile_argv.push_back("-I" + opts.runtime_include_dir);
  }
  for (const auto& inc : opts.extra_include_dirs) {
    if (!inc.empty()) compile_argv.push_back("-I" + inc);
  }
  for (const auto& flg : opts.extra_flags) {
    if (!flg.empty()) compile_argv.push_back(flg);
  }
  compile_argv.push_back(tmp_asc);
  compile_argv.push_back("-o");
  compile_argv.push_back(tmp_obj);

  std::string tool_out;
  int rc = run_subprocess(compile_argv, tool_out);
  if (rc != 0) {
    out_error = "bisheng compilation failed (exit=" + std::to_string(rc) + "):\n" + tool_out;
    cleanup();
    return false;
  }

  std::vector<std::string> link_argv = {
      lld,
      "-m",
      "aicorelinux",
      "-Ttext",
      "0",
      "--no-mmap-output-file",
      tmp_obj,
      "-o",
      tmp_bin,
  };
  rc = run_subprocess(link_argv, tool_out);
  if (rc != 0) {
    out_error = "ld.lld linking failed (exit=" + std::to_string(rc) + "):\n" + tool_out;
    cleanup();
    return false;
  }

  if (::rename(tmp_bin.c_str(), out_aibin_path.c_str()) != 0) {
    out_error = "Failed to atomically move .aibin into cache: " + std::string(std::strerror(errno));
    cleanup();
    return false;
  }
  if (!keep_temp) {
    ::unlink(tmp_asc.c_str());
    ::unlink(tmp_obj.c_str());
  }

  st.compilations.fetch_add(1, std::memory_order_relaxed);
  return true;
}

bool AclRuntime::load_aibin_bytes(const std::string& cache_key,
                                  const uint8_t* data,
                                  size_t len,
                                  const std::string& func_name,
                                  void** out_func_handle,
                                  std::string& out_error) {
  if (!out_func_handle || !data || len == 0 || func_name.empty()) {
    out_error = "Invalid arguments to load_aibin_bytes";
    return false;
  }
  auto& st = global_state();
  const std::string fn_key = cache_key + "::" + func_name;

  std::lock_guard<std::mutex> lock(st.mu);
  if (auto it = st.func_cache.find(fn_key); it != st.func_cache.end()) {
    *out_func_handle = it->second;
    st.mem_handle_hits.fetch_add(1, std::memory_order_relaxed);
    return true;
  }

  aclrtBinHandle bin_handle = nullptr;
  if (auto bit = st.bin_cache.find(cache_key); bit != st.bin_cache.end()) {
    bin_handle = bit->second;
  } else {
    aclError err = aclrtBinaryLoadFromData(data, len, nullptr, &bin_handle);
    if (err != ACL_SUCCESS || !bin_handle) {
      out_error = "aclrtBinaryLoadFromData failed with aclError=" + std::to_string(static_cast<int>(err));
      return false;
    }
    st.bin_cache.emplace(cache_key, bin_handle);
    st.binaries_loaded.fetch_add(1, std::memory_order_relaxed);
  }

  aclrtFuncHandle func_handle = nullptr;
  aclError err = aclrtBinaryGetFunction(bin_handle, func_name.c_str(), &func_handle);
  if (err != ACL_SUCCESS || !func_handle) {
    out_error = "aclrtBinaryGetFunction('" + func_name + "') failed with aclError=" +
                std::to_string(static_cast<int>(err));
    return false;
  }

  st.func_cache.emplace(fn_key, func_handle);
  *out_func_handle = func_handle;
  return true;
}

bool AclRuntime::load_aibin_file(const std::string& cache_key,
                                 const std::string& aibin_path,
                                 const std::string& func_name,
                                 void** out_func_handle,
                                 std::string& out_error) {
  if (!out_func_handle || aibin_path.empty() || func_name.empty()) {
    out_error = "Invalid arguments to load_aibin_file";
    return false;
  }
  auto& st = global_state();
  const std::string effective_key = cache_key.empty() ? aibin_path : cache_key;
  const std::string fn_key = effective_key + "::" + func_name;

  {
    std::lock_guard<std::mutex> lock(st.mu);
    if (auto it = st.func_cache.find(fn_key); it != st.func_cache.end()) {
      *out_func_handle = it->second;
      st.mem_handle_hits.fetch_add(1, std::memory_order_relaxed);
      return true;
    }
  }

  std::vector<uint8_t> bytes;
  if (!read_file_bytes(aibin_path, bytes, out_error)) {
    return false;
  }
  return load_aibin_bytes(effective_key, bytes.data(), bytes.size(), func_name, out_func_handle, out_error);
}

bool AclRuntime::compile_and_load(const std::string& asc_source,
                                  const std::string& func_name,
                                  const CompileOptions& opts,
                                  void** out_func_handle,
                                  std::string& out_cache_key,
                                  std::string& out_aibin_path,
                                  std::string& out_error) {
  if (!compile_asc_to_aibin(asc_source, opts, out_cache_key, out_aibin_path, out_error)) {
    return false;
  }
  if (opts.force_rebuild) {
    // Evict any prior handle for the same cache key when forced to rebuild.
    auto& st = global_state();
    std::lock_guard<std::mutex> lock(st.mu);
    const std::string fn_key = out_cache_key + "::" + func_name;
    st.func_cache.erase(fn_key);
    if (auto it = st.bin_cache.find(out_cache_key); it != st.bin_cache.end()) {
      aclrtBinaryUnLoad(it->second);
      st.bin_cache.erase(it);
    }
  }
  return load_aibin_file(out_cache_key, out_aibin_path, func_name, out_func_handle, out_error);
}

int AclRuntime::launch_raw(void* func_handle,
                           uint32_t num_blocks,
                           const void* host_args,
                           size_t args_size,
                           void* stream_ptr,
                           uint32_t dyn_ubuf_size) {
  if (!func_handle || num_blocks == 0) {
    return -1;
  }
  alignas(8) uint8_t stack_buf[512];
  std::vector<uint8_t> heap_buf;
  void* mutable_args = nullptr;
  if (args_size > 0 && host_args != nullptr) {
    if (args_size <= sizeof(stack_buf)) {
      std::memcpy(stack_buf, host_args, args_size);
      mutable_args = stack_buf;
    } else {
      heap_buf.resize(args_size);
      std::memcpy(heap_buf.data(), host_args, args_size);
      mutable_args = heap_buf.data();
    }
  }

  aclrtLaunchKernelAttr attr{};
  aclrtLaunchKernelCfg cfg{};
  aclrtLaunchKernelCfg* cfg_ptr = nullptr;
  if (dyn_ubuf_size > 0) {
    attr.id = ACL_RT_LAUNCH_KERNEL_ATTR_DYN_UBUF_SIZE;
    attr.value.dynUBufSize = dyn_ubuf_size;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    cfg_ptr = &cfg;
  }

  aclError err = aclrtLaunchKernelWithHostArgs(
      static_cast<aclrtFuncHandle>(func_handle),
      num_blocks,
      static_cast<aclrtStream>(stream_ptr),
      cfg_ptr,
      mutable_args,
      args_size,
      nullptr,
      0);
  if (err == ACL_SUCCESS) {
    global_state().dispatch_count.fetch_add(1, std::memory_order_relaxed);
  }
  return static_cast<int>(err);
}

int AclRuntime::launch_args(void* func_handle,
                            uint32_t num_blocks,
                            const KernelArg* args,
                            size_t num_args,
                            void* stream_ptr,
                            uint32_t dyn_ubuf_size) {
  // Fast stack-allocated packer for up to 32 arguments.
  alignas(8) uint8_t stack_buf[512];
  size_t offset = 0;
  std::vector<uint8_t> heap_buf;
  bool use_heap = false;

  auto append_packed = [&](const KernelArg& a) {
    const bool is_64 = (a.kind == ArgKind::Ptr || a.kind == ArgKind::Int64 ||
                        a.kind == ArgKind::UInt64 || a.kind == ArgKind::Float64);
    const size_t align = is_64 ? 8 : 4;
    const size_t sz = align;
    const size_t pad = (align - (offset % align)) % align;
    if (!use_heap && offset + pad + sz + 8 > sizeof(stack_buf)) {
      heap_buf.assign(stack_buf, stack_buf + offset);
      use_heap = true;
    }
    if (!use_heap) {
      if (pad) std::memset(stack_buf + offset, 0, pad);
      offset += pad;
      if (is_64) {
        std::memcpy(stack_buf + offset, &a.bits, 8);
      } else {
        uint32_t v32 = static_cast<uint32_t>(a.bits & 0xffffffffu);
        std::memcpy(stack_buf + offset, &v32, 4);
      }
      offset += sz;
    } else {
      heap_buf.insert(heap_buf.end(), pad, 0);
      offset += pad;
      const uint8_t* p = reinterpret_cast<const uint8_t*>(&a.bits);
      heap_buf.insert(heap_buf.end(), p, p + sz);
      offset += sz;
    }
  };

  for (size_t i = 0; i < num_args; ++i) {
    append_packed(args[i]);
  }
  const size_t tail_pad = (8 - (offset % 8)) % 8;
  if (tail_pad) {
    if (!use_heap) {
      std::memset(stack_buf + offset, 0, tail_pad);
    } else {
      heap_buf.insert(heap_buf.end(), tail_pad, 0);
    }
    offset += tail_pad;
  }

  void* ptr = use_heap ? heap_buf.data() : stack_buf;
  return launch_raw(func_handle, num_blocks, offset > 0 ? ptr : nullptr, offset, stream_ptr, dyn_ubuf_size);
}

uint64_t AclRuntime::dispatch_count() const {
  return global_state().dispatch_count.load(std::memory_order_relaxed);
}

void AclRuntime::bump_dispatch_count() {
  global_state().dispatch_count.fetch_add(1, std::memory_order_relaxed);
}

void AclRuntime::reset_dispatch_count() {
  global_state().dispatch_count.store(0, std::memory_order_relaxed);
}

RuntimeStats AclRuntime::stats() const {
  const auto& st = global_state();
  return RuntimeStats{
      st.disk_cache_hits.load(std::memory_order_relaxed),
      st.compilations.load(std::memory_order_relaxed),
      st.mem_handle_hits.load(std::memory_order_relaxed),
      st.binaries_loaded.load(std::memory_order_relaxed),
      st.dispatch_count.load(std::memory_order_relaxed),
  };
}

void AclRuntime::clear_in_process_cache() {
  auto& st = global_state();
  std::lock_guard<std::mutex> lock(st.mu);
  st.func_cache.clear();
  for (auto& kv : st.bin_cache) {
    if (kv.second) {
      aclrtBinaryUnLoad(kv.second);
    }
  }
  st.bin_cache.clear();
}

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
                                size_t err_buf_len) {
  if (!asc_source || !func_name || !out_func_handle) {
    phylon::ascend950::copy_cstr("Null argument to phylon_acl_compile_and_load", err_buf, err_buf_len);
    return -1;
  }
  phylon::ascend950::CompileOptions opts;
  if (runtime_include_dir) opts.runtime_include_dir = runtime_include_dir;
  if (cache_dir) opts.cache_dir = cache_dir;
  opts.force_rebuild = (force_rebuild != 0);
  if (extra_flags_space_sep && extra_flags_space_sep[0] != '\0') {
    std::istringstream iss(extra_flags_space_sep);
    std::string tok;
    while (iss >> tok) opts.extra_flags.push_back(tok);
  }
  std::string key, aibin_path, err;
  bool ok = phylon::ascend950::AclRuntime::instance().compile_and_load(
      std::string(asc_source, source_len),
      std::string(func_name),
      opts,
      out_func_handle,
      key,
      aibin_path,
      err);
  if (!ok) {
    phylon::ascend950::copy_cstr(err, err_buf, err_buf_len);
    return -1;
  }
  phylon::ascend950::copy_cstr(aibin_path, out_aibin_path, out_aibin_path_len);
  return 0;
}

int phylon_acl_load_aibin_file(const char* cache_key,
                               const char* aibin_path,
                               const char* func_name,
                               void** out_func_handle,
                               char* err_buf,
                               size_t err_buf_len) {
  std::string err;
  bool ok = phylon::ascend950::AclRuntime::instance().load_aibin_file(
      cache_key ? std::string(cache_key) : std::string(),
      aibin_path ? std::string(aibin_path) : std::string(),
      func_name ? std::string(func_name) : std::string(),
      out_func_handle,
      err);
  if (!ok) {
    phylon::ascend950::copy_cstr(err, err_buf, err_buf_len);
    return -1;
  }
  return 0;
}

int phylon_acl_load_aibin_bytes(const char* cache_key,
                                const uint8_t* data,
                                size_t len,
                                const char* func_name,
                                void** out_func_handle,
                                char* err_buf,
                                size_t err_buf_len) {
  std::string err;
  bool ok = phylon::ascend950::AclRuntime::instance().load_aibin_bytes(
      cache_key ? std::string(cache_key) : std::string(),
      data,
      len,
      func_name ? std::string(func_name) : std::string(),
      out_func_handle,
      err);
  if (!ok) {
    phylon::ascend950::copy_cstr(err, err_buf, err_buf_len);
    return -1;
  }
  return 0;
}

int phylon_acl_launch_raw(void* func_handle,
                          uint32_t num_blocks,
                          const void* host_args,
                          size_t args_size,
                          void* stream_ptr,
                          uint32_t dyn_ubuf_size) {
  return phylon::ascend950::AclRuntime::instance().launch_raw(
      func_handle, num_blocks, host_args, args_size, stream_ptr, dyn_ubuf_size);
}

namespace {
using PhylonTorchNpuEnqueueFn = void (*)(const char*, int (*)(void*), void (*)(void*), void*);

PhylonTorchNpuEnqueueFn resolve_torch_npu_enqueue() {
  static std::once_flag once;
  static PhylonTorchNpuEnqueueFn fn = nullptr;
  std::call_once(once, []() {
    // Bridge .so is only resolved when phylon_acl_launch_raw_async is called from torch_npu.
    if (void* existing = dlsym(RTLD_DEFAULT, "phylon_torch_npu_enqueue")) {
      fn = reinterpret_cast<PhylonTorchNpuEnqueueFn>(existing);
      return;
    }
    Dl_info info{};
    if (dladdr(reinterpret_cast<void*>(&resolve_torch_npu_enqueue), &info) && info.dli_fname) {
      std::string dir(info.dli_fname);
      auto slash = dir.rfind('/');
      if (slash != std::string::npos) {
        std::string bridge_path = dir.substr(0, slash + 1) + "libphylon_torch_npu_bridge.so";
        if (void* h = dlopen(bridge_path.c_str(), RTLD_LAZY | RTLD_LOCAL)) {
          if (void* sym = dlsym(h, "phylon_torch_npu_enqueue")) {
            fn = reinterpret_cast<PhylonTorchNpuEnqueueFn>(sym);
          }
        }
      }
    }
  });
  return fn;
}

struct AsyncLaunchPacket {
  void* func_handle;
  uint32_t num_blocks;
  void* stream_ptr;
  uint32_t dyn_ubuf_size;
  size_t args_size;
  alignas(8) uint8_t inline_args[256];
  std::vector<uint8_t> heap_args;
};

int exec_async_launch_packet(void* raw) {
  auto* pkt = static_cast<AsyncLaunchPacket*>(raw);
  void* mutable_args = nullptr;
  if (pkt->args_size > 0) {
    mutable_args = (pkt->args_size <= sizeof(pkt->inline_args))
                       ? static_cast<void*>(pkt->inline_args)
                       : static_cast<void*>(pkt->heap_args.data());
  }
  aclrtLaunchKernelAttr attr{};
  aclrtLaunchKernelCfg cfg{};
  aclrtLaunchKernelCfg* cfg_ptr = nullptr;
  if (pkt->dyn_ubuf_size > 0) {
    attr.id = ACL_RT_LAUNCH_KERNEL_ATTR_DYN_UBUF_SIZE;
    attr.value.dynUBufSize = pkt->dyn_ubuf_size;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    cfg_ptr = &cfg;
  }
  aclError err = aclrtLaunchKernelWithHostArgs(
      static_cast<aclrtFuncHandle>(pkt->func_handle),
      pkt->num_blocks,
      static_cast<aclrtStream>(pkt->stream_ptr),
      cfg_ptr,
      mutable_args,
      pkt->args_size,
      nullptr,
      0);
  return static_cast<int>(err);
}

void destroy_async_launch_packet(void* raw) {
  delete static_cast<AsyncLaunchPacket*>(raw);
}
}  // namespace

int phylon_acl_launch_raw_async(void* func_handle,
                                uint32_t num_blocks,
                                const void* host_args,
                                size_t args_size,
                                void* stream_ptr,
                                uint32_t dyn_ubuf_size) {
  if (!func_handle || num_blocks == 0) {
    return -1;
  }
  auto enqueue = resolve_torch_npu_enqueue();
  if (!enqueue) {
    return phylon::ascend950::AclRuntime::instance().launch_raw(
        func_handle, num_blocks, host_args, args_size, stream_ptr, dyn_ubuf_size);
  }
  auto* pkt = new AsyncLaunchPacket();
  pkt->func_handle = func_handle;
  pkt->num_blocks = num_blocks;
  pkt->stream_ptr = stream_ptr;
  pkt->dyn_ubuf_size = dyn_ubuf_size;
  pkt->args_size = args_size;
  if (args_size > 0 && host_args != nullptr) {
    if (args_size <= sizeof(pkt->inline_args)) {
      std::memcpy(pkt->inline_args, host_args, args_size);
    } else {
      pkt->heap_args.resize(args_size);
      std::memcpy(pkt->heap_args.data(), host_args, args_size);
    }
  }
  phylon::ascend950::AclRuntime::instance().bump_dispatch_count();
  enqueue(nullptr, &exec_async_launch_packet, &destroy_async_launch_packet, pkt);
  return 0;
}

int phylon_acl_launch_packed(void* func_handle,
                             uint32_t num_blocks,
                             uint32_t num_args,
                             const uint8_t* arg_kinds,
                             const uint64_t* arg_bits,
                             void* stream_ptr,
                             uint32_t dyn_ubuf_size) {
  if (num_args > 0 && (!arg_kinds || !arg_bits)) return -1;
  phylon::ascend950::KernelArg stack_args[32];
  std::vector<phylon::ascend950::KernelArg> heap_args;
  phylon::ascend950::KernelArg* ptr = stack_args;
  if (num_args > 32) {
    heap_args.resize(num_args);
    ptr = heap_args.data();
  }
  for (uint32_t i = 0; i < num_args; ++i) {
    ptr[i] = phylon::ascend950::KernelArg{
        static_cast<phylon::ascend950::ArgKind>(arg_kinds[i]), arg_bits[i]};
  }
  return phylon::ascend950::AclRuntime::instance().launch_args(
      func_handle, num_blocks, ptr, num_args, stream_ptr, dyn_ubuf_size);
}

uint64_t phylon_acl_dispatch_count(void) {
  return phylon::ascend950::AclRuntime::instance().dispatch_count();
}

void phylon_acl_reset_dispatch_count(void) {
  phylon::ascend950::AclRuntime::instance().reset_dispatch_count();
}

void phylon_acl_get_stats(uint64_t* out_5_u64) {
  if (!out_5_u64) return;
  auto s = phylon::ascend950::AclRuntime::instance().stats();
  out_5_u64[0] = s.disk_cache_hits;
  out_5_u64[1] = s.compilations;
  out_5_u64[2] = s.mem_handle_hits;
  out_5_u64[3] = s.binaries_loaded;
  out_5_u64[4] = s.dispatch_count;
}

void phylon_acl_clear_cache(void) {
  phylon::ascend950::AclRuntime::instance().clear_in_process_cache();
}

}  // extern "C"
