#include "HipBuilder.hpp"

#include <algorithm>
#include <cstdio>
#include <sstream>

namespace tenon::amd::detail {

std::string hip_float_lit(double v) {
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.9g", v);
  std::string s(buf);
  if (s.find('.') == std::string::npos && s.find('e') == std::string::npos &&
      s.find('E') == std::string::npos) {
    s += ".0";
  }
  return s + "f";
}

std::string hip_scalar_ctype(ScalarDType dt) {
  switch (dt) {
  case ScalarDType::F32: return "float";
  case ScalarDType::F16: return "_Float16";
  case ScalarDType::BF16: return "uint16_t";
  case ScalarDType::FP8E4M3: return "uint8_t";
  case ScalarDType::I64: return "int64_t";
  case ScalarDType::I32: return "int32_t";
  case ScalarDType::I16: return "int16_t";
  case ScalarDType::I8: return "int8_t";
  case ScalarDType::U32: return "uint32_t";
  case ScalarDType::Bool: return "int32_t";
  }
  return "float";
}

std::string hip_kernel_preamble(const AmdModuleIR &mod, const AmdTargetSpec &spec) {
  std::ostringstream os;
  os << "// Tenon AMD C++20 -> HIP Codegen (" << spec.hardware_name
     << ", " << spec.arch_name << ", " << spec.isa_family << ", wave64)\n"
     << "#include <hip/hip_runtime.h>\n"
     << "#include <hip/hip_fp16.h>\n"
     << "#include <hip/hip_bfloat16.h>\n"
     << "#include <stdint.h>\n"
     << "#include <math.h>\n\n"
     << "using f16x4 = _Float16 __attribute__((ext_vector_type(4)));\n"
     << "using f16x8 = _Float16 __attribute__((ext_vector_type(8)));\n"
     << "using i16x4 = short __attribute__((ext_vector_type(4)));\n"
     << "using i16x8 = short __attribute__((ext_vector_type(8)));\n"
     << "using f32x4 = float __attribute__((ext_vector_type(4)));\n"
     << "using f32x16 = float __attribute__((ext_vector_type(16)));\n"
     << "using i32x4 = int32_t __attribute__((ext_vector_type(4)));\n"
     << "using u32x4 = uint32_t __attribute__((ext_vector_type(4)));\n\n"
     << "__device__ i32x4 tenon_raw_buf_load(u32x4 srsrc, int32_t voff, int32_t soff, int32_t aux) __asm(\"llvm.amdgcn.raw.buffer.load.v4i32\");\n"
     << "__device__ void tenon_raw_buf_store_x2(int64_t val, u32x4 srsrc, int32_t voff, int32_t soff, int32_t aux) __asm(\"llvm.amdgcn.raw.buffer.store.i64\");\n"
     << "__device__ void tenon_raw_buf_store_x4(i32x4 val, u32x4 srsrc, int32_t voff, int32_t soff, int32_t aux) __asm(\"llvm.amdgcn.raw.buffer.store.v4i32\");\n"
     << "__device__ __forceinline__ u32x4 tenon_make_rsrc(const void* ptr, uint32_t bytes) {\n"
     << "  uint64_t a = reinterpret_cast<uint64_t>(ptr);\n"
     << "  u32x4 r;\n"
     << "  r[0] = static_cast<uint32_t>(a & 0xFFFFFFFFULL);\n"
     << "  r[1] = static_cast<uint32_t>((a >> 32) & 0xFFFFULL);\n"
     << "  r[2] = bytes;\n"
     << "  r[3] = 0x00020000U;\n"
     << "  return r;\n"
     << "}\n"
     << "__device__ __forceinline__ int tenon_kp2_lds_off(int r, int c) {\n"
     << "  return r * 64 + ((c ^ (r & 7)) << 3);\n"
     << "}\n";
  if (spec.xcd_count > 1) {
    os << "__device__ __forceinline__ int tenon_xcd_remap(int pid, int total_tiles) {\n"
       << "  if (total_tiles < 16 || pid < 0 || pid >= total_tiles) return pid;\n"
       << "  constexpr int XCD = " << spec.xcd_count << ";\n"
       << "  constexpr int CUS = " << spec.compute_units << ";\n"
       << "  int cu_wave = pid / CUS, cu_slot = pid % CUS, wave_base = cu_wave * CUS;\n"
       << "  int full_end = (total_tiles / CUS) * CUS;\n"
       << "  int wave_sz = (pid < full_end) ? CUS : (total_tiles - full_end);\n"
       << "  int xcc_full = wave_sz / XCD, xcc_tail = wave_sz % XCD;\n"
       << "  int xcc_id = cu_slot % XCD, local = cu_slot / XCD;\n"
       << "  int xcc_sz = xcc_full + (xcc_id < xcc_tail ? 1 : 0);\n"
       << "  int prior_tail = (xcc_id < xcc_tail) ? xcc_id : xcc_tail;\n"
       << "  int xcc_base = xcc_id * xcc_full + prior_tail;\n"
       << "  return (local < xcc_sz) ? (wave_base + xcc_base + local) : pid;\n"
       << "}\n";
  }
  os << "__device__ __forceinline__ void tenon_kp2_hot_sched() {\n"
     << "  #pragma unroll\n"
     << "  for (int i = 0; i < 8; ++i) {\n"
     << "    __builtin_amdgcn_sched_group_barrier(0x100, 1, 0);\n"
     << "    __builtin_amdgcn_sched_group_barrier(0x008, 2, 0);\n"
     << "  }\n"
     << "  #pragma unroll\n"
     << "  for (int i = 0; i < 8; ++i) {\n"
     << "    __builtin_amdgcn_sched_group_barrier(0x200, 1, 0);\n"
     << "    __builtin_amdgcn_sched_group_barrier(0x008, 1, 0);\n"
     << "    __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);\n"
     << "    __builtin_amdgcn_sched_group_barrier(0x008, 3, 0);\n"
     << "  }\n"
     << "  #pragma unroll\n"
     << "  for (int i = 0; i < 8; ++i) {\n"
     << "    __builtin_amdgcn_sched_group_barrier(0x100, 1, 0);\n"
     << "    __builtin_amdgcn_sched_group_barrier(0x008, 2, 0);\n"
     << "  }\n"
     << "}\n\n"
     << "__device__ __forceinline__ float bf16_to_f32(uint16_t b) {\n"
     << "  uint32_t u = uint32_t(b) << 16;\n"
     << "  return __uint_as_float(u);\n"
     << "}\n"
     << "__device__ __forceinline__ uint16_t f32_to_bf16(float x) {\n"
     << "  uint32_t u = __float_as_uint(x);\n"
     << "  uint32_t round_bias = 0x7fffu + ((u >> 16) & 1u);\n"
     << "  return uint16_t((u + round_bias) >> 16);\n"
     << "}\n"
     << "__device__ __forceinline__ uint32_t tenon_pack_bf16x2(float a, float b) {\n"
     << "  uint32_t ua = __float_as_uint(a);\n"
     << "  uint32_t ub = __float_as_uint(b);\n"
     << "  ua += 0x7fffu + ((ua >> 16) & 1u);\n"
     << "  ub += 0x7fffu + ((ub >> 16) & 1u);\n"
     << "  return __builtin_amdgcn_perm(ub, ua, 0x07060302u);\n"
     << "}\n"
     << "__device__ __forceinline__ uint2 shfl_transpose_4x4_u16(uint16_t h0, uint16_t h1, uint16_t h2, uint16_t h3, int lane) {\n"
     << "  int k = lane & 3;\n"
     << "  uint32_t p0 = uint32_t(h0) | (uint32_t(h1) << 16);\n"
     << "  uint32_t p1 = uint32_t(h2) | (uint32_t(h3) << 16);\n"
     << "  uint32_t s1 = (k & 2) ? p0 : p1, r1 = __shfl_xor(s1, 2, 64), m1 = (k & 2) ? p1 : p0;\n"
     << "  uint32_t ev = (k & 2) ? r1 : m1, od = (k & 2) ? m1 : r1;\n"
     << "  uint32_t rlo = (ev & 0xffffu) | ((od & 0xffffu) << 16);\n"
     << "  uint32_t rhi = (ev >> 16) | (od & 0xffff0000u);\n"
     << "  uint32_t s2 = (k & 1) ? rlo : rhi, r2 = __shfl_xor(s2, 1, 64), m2 = (k & 1) ? rhi : rlo;\n"
     << "  uint32_t c02 = (k & 1) ? r2 : m2, c13 = (k & 1) ? m2 : r2;\n"
     << "  return uint2{(c02 & 0xffffu) | ((c13 & 0xffffu) << 16), (c02 >> 16) | (c13 & 0xffff0000u)};\n"
     << "}\n"
     << "__device__ __forceinline__ int lds_swz_b128_idx(int row, int col, int ld) {\n"
     << "  if (ld == 32) return row * 32 + (col ^ ((row & 3) << 3));\n"
     << "  if (ld >= 64 && (ld & (ld - 1)) == 0) return row * ld + (col ^ ((row & 7) << 3));\n"
     << "  return row * (ld + 8) + col;\n"
     << "}\n"
     << "__device__ __forceinline__ int lds_swz_idx(int row, int col, int ld) {\n"
     << "  if (ld == 32) return row * 32 + (col ^ (((row & 7) << 2) ^ ((row & 8) >> 1)));\n"
     << "  if (ld >= 64 && (ld & (ld - 1)) == 0) return row * ld + (col ^ (((row & 7) << 3) ^ ((row & 8) >> 1)));\n"
     << "  return row * (ld + 4) + col;\n"
     << "}\n"
     << "__device__ __forceinline__ float wave64_sum(float v) {\n"
     << "  for (int off = 32; off >= 1; off >>= 1) v += __shfl_xor(v, off, 64);\n"
     << "  return v;\n"
     << "}\n"
     << "__device__ __forceinline__ float wave64_max(float v) {\n"
     << "  for (int off = 32; off >= 1; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 64));\n"
     << "  return v;\n"
     << "}\n\n";
  (void)mod;
  return os.str();
}

std::string hip_param_decl(const AmdModuleIR &mod) {
  std::ostringstream os;
  bool first = true;
  for (const auto &p : mod.params) {
    if (p.is_constexpr)
      continue;
    if (!first)
      os << ", ";
    first = false;
    if (p.is_pointer) {
      os << hip_scalar_ctype(p.dtype) << "* __restrict__ " << p.name;
    } else {
      os << hip_scalar_ctype(p.dtype) << " " << p.name;
    }
  }
  return os.str();
}

LaunchSpec build_launch_spec(const AmdModuleIR &mod, const AmdTargetSpec &spec,
                             const std::string &backend_path) {
  LaunchSpec ls;
  ls.kernel_name = mod.kernel_name;
  ls.block_x = static_cast<int32_t>(mod.schedule.block_x);
  ls.block_y = 1;
  ls.block_z = 1;
  ls.static_lds_bytes = static_cast<int32_t>(mod.schedule.lds_bytes);
  ls.dynamic_lds_bytes = 0;
  ls.vec_width = static_cast<int32_t>(mod.schedule.vec_width);
  ls.num_stages = static_cast<int32_t>(mod.schedule.stages);
  ls.tile_m = static_cast<int32_t>(mod.schedule.bm);
  ls.tile_n = static_cast<int32_t>(mod.schedule.bn);
  ls.tile_k = static_cast<int32_t>(mod.schedule.bk);
  ls.split_k = static_cast<int32_t>(mod.schedule.split_k);
  ls.zero_init_arg = (mod.op_kind == HighLevelOpKind::Gemm && mod.schedule.split_k > 1) ? 2 : -1;
  ls.elems_per_wg = static_cast<int32_t>(mod.schedule.mhc_elems_per_wg);
  ls.mats_per_wg = static_cast<int32_t>(
      mod.schedule.block_x / std::max<int64_t>(1, mod.schedule.mhc_threads_per_mat));
  ls.mlir_bridge_active = mod.mlir_bridge_active;
  ls.target_arch = std::string(spec.arch_name);
  ls.backend_path = backend_path;
  for (const auto &p : mod.params) {
    if (p.is_constexpr)
      continue;
    ParamSlot slot;
    slot.name = p.name;
    slot.is_pointer = p.is_pointer;
    slot.is_writable = p.is_pointer;
    slot.dtype = p.dtype;
    slot.align_bytes = p.alignment;
    ls.params.push_back(std::move(slot));
  }
  return ls;
}

static std::string esc(std::string_view sv) {
  std::string out;
  out.reserve(sv.size() + 8);
  for (char c : sv) {
    if (c == '"') out += "\\\"";
    else if (c == '\\') out += "\\\\";
    else if (c == '\n') out += "\\n";
    else out += c;
  }
  return out;
}

std::string build_telemetry_json(
    const AmdTargetSpec &spec, const AmdModuleIR &mod, const LaunchSpec &ls,
    const std::string &hip_source, const std::vector<PassEventRecord> &events,
    const std::unordered_map<std::string, std::string> &overrides) {
  std::ostringstream os;
  os << "{\"schema_version\":1,\"target\":\"" << esc(spec.arch_name)
     << "\",\"isa\":\"" << esc(spec.isa_family)
     << "\",\"kernel_name\":\"" << esc(ls.kernel_name)
     << "\",\"backend_path\":\"" << esc(ls.backend_path)
     << "\",\"block_x\":" << ls.block_x
     << ",\"lds_bytes\":" << ls.static_lds_bytes
     << ",\"within_occupancy_cliff\":"
     << (mod.schedule.within_occupancy_cliff ? "true" : "false")
     << ",\"num_stages\":" << ls.num_stages
     << ",\"mlir_bridge_active\":" << (mod.mlir_bridge_active ? "true" : "false")
     << ",\"hip_loc\":"
     << (std::count(hip_source.begin(), hip_source.end(), '\n') + 1)
     << ",\"pass_events\":[";
  for (size_t i = 0; i < events.size(); ++i) {
    if (i > 0) os << ',';
    const auto &e = events[i];
    os << "{\"pass\":\"" << esc(e.pass)
       << "\",\"triggered\":" << (e.triggered ? "true" : "false")
       << ",\"ir_mutated\":" << (e.ir_mutated ? "true" : "false")
       << ",\"elapsed_us\":" << e.elapsed_us
       << ",\"decision_branch\":\"" << esc(e.decision_branch)
       << "\",\"reason\":\"" << esc(e.reason)
       << "\",\"features\":" << (e.features_json.empty() ? "{}" : e.features_json)
       << ",\"ir_delta\":" << (e.ir_delta_json.empty() ? "{}" : e.ir_delta_json)
       << "}";
  }
  os << "],\"pass_overrides\":{";
  bool first = true;
  for (const auto &kv : overrides) {
    if (!first) os << ',';
    first = false;
    os << '"' << esc(kv.first) << "\":\"" << esc(kv.second) << '"';
  }
  os << "}}";
  return os.str();
}

} // namespace tenon::amd::detail
