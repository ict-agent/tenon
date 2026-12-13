#include "HipTilePipelineInternal.hpp"

#ifdef TENON_AMD_HAS_MLIR
#include "tenon-mlir/Dialects/TenonHL/TenonHLOps.h"

#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

#include <algorithm>
#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

namespace tenon::amd::detail {
namespace {

using namespace mlir;
namespace thl = ::mlir::tenon::hl;

struct AttnEmitSpec {
  std::string kind = "flash_attn";
  std::string dtype = "f16";
  int64_t head_dim = 128;
  bool causal = false;
  int64_t causal_offset = 0;
  bool has_window = false;
  int64_t window_const = -1;
  std::string window_expr = "-1";
  bool has_softcap = false;
  double softcap_val = 0.0;
  std::string softcap_expr = "0.0f";
  bool has_alibi = false;
  bool alibi_before_softcap = false;
  bool is_block_sparse = false;
  double scale_val = 1.0;
  std::string scale_expr = "1.0f";
  std::string kv_group_expr = "1";
  int64_t kv_group_const = 1;
  std::string lq_expr = "Lq";
  std::string lkv_expr = "Lkv";
  std::string bh_expr = "gridDim.y";
  std::string hq_expr = "1";
  std::string grid_mode = "m_bh";

  // Decode expressions
  std::string b_cnt_expr = "b_cnt";
  std::string h_q_expr = "h_q";
  std::string h_kv_expr = "h_kv";
  std::string lkv_dec_expr = "lkv";
  std::string num_splits_expr = "num_splits";
  std::string bh_comb_expr = "bh";
  std::string d_comb_expr = "d";

  // Resolved pointer names from FuncOp arguments
  std::string p_q = "q_ptr";
  std::string p_k = "k_ptr";
  std::string p_v = "v_ptr";
  std::string p_o = "o_ptr";
  std::string p_alibi = "alibi_ptr";
  std::string p_indptr = "block_indptr_ptr";
  std::string p_indices = "block_indices_ptr";
  std::string p_po = "partial_o_ptr";
  std::string p_plse = "partial_lse_ptr";
  std::string p_out = "out_ptr";
};

ScalarDType to_scalar_dtype(Type ty) {
  if (auto mr = mlir::dyn_cast<MemRefType>(ty))
    ty = mr.getElementType();
  else if (auto rt = mlir::dyn_cast<RankedTensorType>(ty))
    ty = rt.getElementType();
  if (ty.isF32())
    return ScalarDType::F32;
  if (ty.isF16())
    return ScalarDType::F16;
  if (ty.isBF16())
    return ScalarDType::BF16;
  if (ty.isInteger(64))
    return ScalarDType::I64;
  if (ty.isInteger(32))
    return ty.isUnsignedInteger() ? ScalarDType::U32 : ScalarDType::I32;
  if (ty.isInteger(16))
    return ScalarDType::I16;
  if (ty.isInteger(8))
    return ScalarDType::I8;
  if (ty.isInteger(1))
    return ScalarDType::Bool;
  return mlir::isa<FloatType>(ty) ? ScalarDType::F32 : ScalarDType::I32;
}

int32_t elem_bytes_of(Type ty) {
  if (auto mr = mlir::dyn_cast<MemRefType>(ty))
    ty = mr.getElementType();
  else if (auto rt = mlir::dyn_cast<RankedTensorType>(ty))
    ty = rt.getElementType();
  if (ty.isInteger(64) || ty.isIndex() || ty.isF64())
    return 8;
  if (ty.isF32() || ty.isInteger(32))
    return 4;
  if (ty.isF16() || ty.isBF16() || ty.isInteger(16))
    return 2;
  return 1;
}

bool is_arg_writable(BlockArgument arg) {
  SmallVector<Value, 8> wl{arg};
  DenseSet<Value> seen;
  while (!wl.empty()) {
    Value cur = wl.pop_back_val();
    if (!seen.insert(cur).second)
      continue;
    for (OpOperand &u : cur.getUses()) {
      Operation *ow = u.getOwner();
      if (auto st = mlir::dyn_cast<thl::StoreOp>(ow)) {
        if (st.getBase() == cur)
          return true;
      } else if (auto at = mlir::dyn_cast<thl::AtomicAddOp>(ow)) {
        if (at.getBase() == cur)
          return true;
      } else if (auto ms = mlir::dyn_cast<memref::StoreOp>(ow)) {
        if (ms.getMemref() == cur)
          return true;
      } else if (auto mc = mlir::dyn_cast<memref::CastOp>(ow)) {
        wl.push_back(mc.getResult());
      }
    }
  }
  return false;
}

std::string dict_str(DictionaryAttr d, llvm::StringRef k, const std::string &def) {
  if (d) {
    if (auto sa = d.getAs<StringAttr>(k); sa && !sa.getValue().empty())
      return sa.getValue().str();
  }
  return def;
}

int64_t dict_i64(DictionaryAttr d, llvm::StringRef k, int64_t def) {
  if (d) {
    if (auto ia = d.getAs<IntegerAttr>(k))
      return ia.getInt();
  }
  return def;
}

double dict_f64(DictionaryAttr d, llvm::StringRef k, double def) {
  if (d) {
    if (auto fa = d.getAs<FloatAttr>(k))
      return fa.getValueAsDouble();
  }
  return def;
}

bool dict_bool(DictionaryAttr d, llvm::StringRef k, bool def) {
  if (d) {
    if (auto ba = d.getAs<BoolAttr>(k))
      return ba.getValue();
    if (auto ia = d.getAs<IntegerAttr>(k))
      return ia.getInt() != 0;
  }
  return def;
}

bool has_param(const AmdModuleIR &mod, const std::string &name) {
  for (const auto &p : mod.params) {
    if (p.name == name)
      return true;
  }
  return false;
}

std::string resolve_ptr_name(const AmdModuleIR &mod, int64_t arg_idx,
                             const std::string &fallback) {
  if (arg_idx >= 0 && static_cast<size_t>(arg_idx) < mod.params.size())
    return mod.params[arg_idx].name;
  return fallback;
}

void emit_alias_if_missing(std::ostringstream &os, const AmdModuleIR &mod,
                           const char *name, const std::string &type_s,
                           const std::string &expr) {
  if (!has_param(mod, name))
    os << "  const " << type_s << " " << name << " = " << expr << ";\n";
}

void emit_mut_alias_if_missing(std::ostringstream &os, const AmdModuleIR &mod,
                               const char *name, const std::string &type_s,
                               const std::string &expr) {
  if (!has_param(mod, name))
    os << "  " << type_s << " " << name << " = " << expr << ";\n";
}

void emit_attn_helpers(std::ostringstream &os, bool need_exp2,
                       bool need_dpp_xpose, bool need_dpp_add) {
  if (need_exp2) {
    os << "__device__ __forceinline__ float tenon_fast_exp2(float x) {\n"
       << "  float r; asm(\"v_exp_f32 %0, %1\" : \"=v\"(r) : \"v\"(x)); return r;\n"
       << "}\n";
  }
  if (need_dpp_add) {
    os << "template <int CTRL>\n"
       << "__device__ __forceinline__ float tenon_dpp_add(float x) {\n"
       << "  int dx = __builtin_amdgcn_mov_dpp(*reinterpret_cast<const int*>(&x), CTRL, 0xf, 0xf, true);\n"
       << "  return x + *reinterpret_cast<const float*>(&dx);\n"
       << "}\n";
  }
  if (need_dpp_xpose) {
    os << "__device__ __forceinline__ uint2 dpp_transpose_4x4_u32(uint32_t p0, uint32_t p1, int lane) {\n"
       << "  int k = lane & 3;\n"
       << "  uint32_t s1 = (k & 2) ? p0 : p1, m1 = (k & 2) ? p1 : p0;\n"
       << "  uint32_t r1 = uint32_t(__builtin_amdgcn_mov_dpp(int(s1), 0x04e, 0xf, 0xf, true));\n"
       << "  uint32_t ev = (k & 2) ? r1 : m1, od = (k & 2) ? m1 : r1;\n"
       << "  uint32_t rlo = (ev & 0xffffu) | ((od & 0xffffu) << 16);\n"
       << "  uint32_t rhi = (ev >> 16) | (od & 0xffff0000u);\n"
       << "  uint32_t s2 = (k & 1) ? rlo : rhi, m2 = (k & 1) ? rhi : rlo;\n"
       << "  uint32_t r2 = uint32_t(__builtin_amdgcn_mov_dpp(int(s2), 0x0b1, 0xf, 0xf, true));\n"
       << "  uint32_t c02 = (k & 1) ? r2 : m2, c13 = (k & 1) ? m2 : r2;\n"
       << "  return uint2{(c02 & 0xffffu) | ((c13 & 0xffffu) << 16), (c02 >> 16) | (c13 & 0xffff0000u)};\n"
       << "}\n";
  }
  os << "\n";
}

void emit_duality_kv_helpers(std::ostringstream &os, const AmdScheduleIR &sc,
                             const std::string &ctype, const std::string &pK,
                             const std::string &pV, bool use_b128_k,
                             bool single_stage) {
  const int64_t bx = sc.block_x;
  os << "  constexpr int VEC_L = " << sc.vec_load_elems << ";\n"
     << "  constexpr int KV_ITERS = (BN * D + " << bx << " * 8 - 1) / (" << bx << " * 8);\n"
     << "  constexpr int NUM_G4 = " << (bx / 4) << ", G4_COLS = D / 8;\n"
     << "  auto k_idx = [&](int r, int c) __attribute__((always_inline)) -> int {\n"
     << "    if constexpr (USE_B128_K) return lds_swz_b128_idx(r, c, D);\n"
     << "    return USE_XOR ? lds_swz_idx(r, c, D) : (r * K_LD + c);\n"
     << "  };\n"
     << "  auto vt_idx = [&](int r, int c) __attribute__((always_inline)) -> int {\n"
     << "    return USE_XOR ? lds_swz_idx(r, c, BN) : (r * VT_LD + c);\n"
     << "  };\n"
     << "  const int g4_id = tid >> 2, t_sub = tid & 3;\n"
     << "  const u32x4 rsrc_k = tenon_make_rsrc(" << pK << " + kv_base, wg_valid ? static_cast<uint32_t>(int64_t(Lkv) * D * 2) : 0u);\n"
     << "  const u32x4 rsrc_v = tenon_make_rsrc(" << pV << " + kv_base, wg_valid ? static_cast<uint32_t>(int64_t(Lkv) * D * 2) : 0u);\n"
     << "  int32_t k_voff_b[KV_ITERS], v_voff_b[KV_ITERS];\n"
     << "  int k_row_i[KV_ITERS], v_row_i[KV_ITERS];\n"
     << "  #pragma unroll\n"
     << "  for (int u = 0; u < KV_ITERS; ++u) {\n"
     << "    int idx = tid * 8 + u * (" << bx << " * 8), rk = idx / D, ck = idx % D;\n"
     << "    bool in_k = ((BN * D) % (" << bx << " * 8) == 0) || idx < BN * D;\n"
     << "    k_row_i[u] = rk;\n"
     << "    k_voff_b[u] = in_k ? ((rk * D + ck) * 2) : int32_t(0x80000000);\n"
     << "    int p_idx = g4_id + u * NUM_G4, k4 = (p_idx / G4_COLS) * 4, d8 = (p_idx % G4_COLS) * 8, rv = k4 + t_sub;\n"
     << "    bool in_v = ((BN * D) % (" << bx << " * 8) == 0) || p_idx < (BN / 4) * G4_COLS;\n"
     << "    v_row_i[u] = rv;\n"
     << "    v_voff_b[u] = in_v ? ((rv * D + d8) * 2) : int32_t(0x80000000);\n"
     << "  }\n"
     << "  auto load_k_gmem = [&](int k0, bool full_kv, uint4 k_reg[KV_ITERS]) __attribute__((always_inline)) {\n"
     << "    const int32_t soff = k0 * D * 2;\n"
     << "    #pragma unroll\n"
     << "    for (int u = 0; u < KV_ITERS; ++u) {\n"
     << "      int32_t voff = (full_kv || (k0 + k_row_i[u] < Lkv && k0 + k_row_i[u] >= 0)) ? k_voff_b[u] : int32_t(0x80000000);\n"
     << "      k_reg[u] = __builtin_bit_cast(uint4, tenon_raw_buf_load(rsrc_k, voff, soff, 0));\n"
     << "    }\n"
     << "  };\n"
     << "  auto load_v_gmem = [&](int k0, bool full_kv, uint4 v_reg[KV_ITERS]) __attribute__((always_inline)) {\n"
     << "    const int32_t soff = k0 * D * 2;\n"
     << "    #pragma unroll\n"
     << "    for (int u = 0; u < KV_ITERS; ++u) {\n"
     << "      int32_t voff = (full_kv || (k0 + v_row_i[u] < Lkv && k0 + v_row_i[u] >= 0)) ? v_voff_b[u] : int32_t(0x80000000);\n"
     << "      v_reg[u] = __builtin_bit_cast(uint4, tenon_raw_buf_load(rsrc_v, voff, soff, 0));\n"
     << "    }\n"
     << "  };\n"
     << "  auto store_k_lds = [&](int stg, const uint4 k_reg[KV_ITERS]) __attribute__((always_inline)) {\n"
     << "    #pragma unroll\n"
     << "    for (int u = 0; u < KV_ITERS; ++u) {\n"
     << "      int idx = tid * 8 + u * (" << bx << " * 8), r = idx / D, c = idx % D;\n"
     << "      if (((BN * D) % (" << bx << " * 8) == 0) || idx < BN * D) {\n";
  if (use_b128_k) {
    os << "        *reinterpret_cast<uint4*>(&lds_K[stg][k_idx(r, c)]) = k_reg[u];\n";
  } else {
    os << "        *reinterpret_cast<uint2*>(&lds_K[stg][k_idx(r, c)]) = uint2{k_reg[u].x, k_reg[u].y};\n"
       << "        *reinterpret_cast<uint2*>(&lds_K[stg][k_idx(r, c + 4)]) = uint2{k_reg[u].z, k_reg[u].w};\n";
  }
  os << "      }\n"
     << "    }\n"
     << "  };\n"
     << "  auto store_vt_lds = [&](int stg, const uint4 v_reg[KV_ITERS]) __attribute__((always_inline)) {\n"
     << "    #pragma unroll\n"
     << "    for (int u = 0; u < KV_ITERS; ++u) {\n"
     << "      uint2 vt0 = dpp_transpose_4x4_u32(v_reg[u].x, v_reg[u].y, lane);\n"
     << "      uint2 vt1 = dpp_transpose_4x4_u32(v_reg[u].z, v_reg[u].w, lane);\n"
     << "      int p_idx = g4_id + u * NUM_G4, k4 = (p_idx / G4_COLS) * 4, d8 = (p_idx % G4_COLS) * 8;\n"
     << "      if (((BN * D) % (" << bx << " * 8) == 0) || p_idx < (BN / 4) * G4_COLS) {\n"
     << "        *reinterpret_cast<uint2*>(&lds_VT[stg][vt_idx(d8 + t_sub, k4)]) = vt0;\n"
     << "        *reinterpret_cast<uint2*>(&lds_VT[stg][vt_idx(d8 + 4 + t_sub, k4)]) = vt1;\n"
     << "      }\n"
     << "    }\n"
     << "  };\n";
  if (!single_stage) {
    os << "  auto load_kv_gmem = [&](int k0, bool full_kv, uint4 k_reg[KV_ITERS], uint4 v_reg[KV_ITERS]) __attribute__((always_inline)) {\n"
       << "    load_k_gmem(k0, full_kv, k_reg); load_v_gmem(k0, full_kv, v_reg);\n"
       << "  };\n"
       << "  auto store_kv_lds = [&](int stg, const uint4 k_reg[KV_ITERS], const uint4 v_reg[KV_ITERS]) __attribute__((always_inline)) {\n"
       << "    store_k_lds(stg, k_reg); store_vt_lds(stg, v_reg);\n"
       << "  };\n";
  }
  os << "  auto load_store_kv_scalar = [&](int stg, int k0) __attribute__((always_inline)) {\n"
     << "    #pragma nounroll\n"
     << "    for (int idx = tid; idx < BN * D; idx += " << bx << ") {\n"
     << "      int r = idx / D, c = idx % D; bool ok = (wg_valid && k0 + r < Lkv);\n"
     << "      lds_K[stg][k_idx(r, c)] = ok ? " << pK << "[kv_base + int64_t(k0 + r) * D + c] : " << ctype << "(0);\n"
     << "      lds_VT[stg][vt_idx(c, r)] = ok ? " << pV << "[kv_base + int64_t(k0 + r) * D + c] : " << ctype << "(0);\n"
     << "      asm volatile(\"s_waitcnt lgkmcnt(0)\" ::: \"memory\");\n"
     << "    }\n"
     << "  };\n";
}

void emit_duality_compute_16x16(std::ostringstream &os, const AttnEmitSpec &es,
                                const AmdScheduleIR &sc, bool is_bf16,
                                const std::string &in_vec,
                                const std::string &mfma_fn, bool use_b128_k,
                                bool split_phases) {
  const std::string exp_fn = sc.use_fast_exp2 ? "tenon_fast_exp2" : "expf";
  const std::string v8_t = is_bf16 ? "i16x8" : "f16x8";

  auto emit_qk_and_softmax = [&](const char *fn_name) {
    os << "  auto " << fn_name << " = [&](int stg, int k0, bool block_masked, " << in_vec << " pf[QT][N_TILES]) __attribute__((always_inline)) {\n"
       << "    f32x4 s_acc[QT][N_TILES];\n"
       << "    #pragma unroll\n"
       << "    for (int qt = 0; qt < QT; ++qt)\n"
       << "      for (int nb = 0; nb < N_TILES; ++nb) s_acc[qt][nb] = {0, 0, 0, 0};\n";
    if (use_b128_k) {
      if (sc.use_reg_double_buf) {
        os << "    i32x4 kf[2][N_TILES];\n"
           << "    #pragma unroll\n"
           << "    for (int nb = 0; nb < N_TILES; ++nb)\n"
           << "      kf[0][nb] = *reinterpret_cast<const i32x4*>(&lds_K[stg][k_idx(nb * 16 + lane16, qgrp * 8)]);\n"
           << "    #pragma unroll\n"
           << "    for (int dt2 = 0; dt2 < D_TILES / 2; ++dt2) {\n"
           << "      const int cur = dt2 & 1;\n"
           << "      if (dt2 + 1 < D_TILES / 2) {\n"
           << "        #pragma unroll\n"
           << "        for (int nb = 0; nb < N_TILES; ++nb)\n"
           << "          kf[cur ^ 1][nb] = *reinterpret_cast<const i32x4*>(&lds_K[stg][k_idx(nb * 16 + lane16, (dt2 + 1) * 32 + qgrp * 8)]);\n"
           << "      }\n"
           << "      #pragma unroll\n"
           << "      for (int qt = 0; qt < QT; ++qt)\n"
           << "        for (int nb = 0; nb < N_TILES; ++nb) {\n"
           << "          " << v8_t << " kv = __builtin_bit_cast(" << v8_t << ", kf[cur][nb]);\n"
           << "          " << in_vec << " k0_v = {kv[0], kv[1], kv[2], kv[3]};\n"
           << "          s_acc[qt][nb] = " << mfma_fn << "(k0_v, q_frag[qt][2 * dt2], s_acc[qt][nb], 0, 0, 0);\n"
           << "        }\n"
           << "      #pragma unroll\n"
           << "      for (int qt = 0; qt < QT; ++qt)\n"
           << "        for (int nb = 0; nb < N_TILES; ++nb) {\n"
           << "          " << v8_t << " kv = __builtin_bit_cast(" << v8_t << ", kf[cur][nb]);\n"
           << "          " << in_vec << " k1_v = {kv[4], kv[5], kv[6], kv[7]};\n"
           << "          s_acc[qt][nb] = " << mfma_fn << "(k1_v, q_frag[qt][2 * dt2 + 1], s_acc[qt][nb], 0, 0, 0);\n"
           << "        }\n";
        if (sc.use_sched_barrier) {
          os << "      if (dt2 + 1 < D_TILES / 2) __builtin_amdgcn_sched_group_barrier(0x0100, N_TILES, 0);\n"
             << "      __builtin_amdgcn_sched_group_barrier(0x0008, 2 * QT * N_TILES, 0);\n";
        }
        os << "    }\n";
      } else {
        os << "    #pragma unroll\n"
           << "    for (int dt2 = 0; dt2 < D_TILES / 2; ++dt2)\n"
           << "      for (int nb = 0; nb < N_TILES; ++nb) {\n"
           << "        " << v8_t << " kv = __builtin_bit_cast(" << v8_t << ", *reinterpret_cast<const i32x4*>(&lds_K[stg][k_idx(nb * 16 + lane16, dt2 * 32 + qgrp * 8)]));\n"
           << "        " << in_vec << " k0_v = {kv[0], kv[1], kv[2], kv[3]}, k1_v = {kv[4], kv[5], kv[6], kv[7]};\n"
           << "        for (int qt = 0; qt < QT; ++qt) {\n"
           << "          s_acc[qt][nb] = " << mfma_fn << "(k0_v, q_frag[qt][2 * dt2], s_acc[qt][nb], 0, 0, 0);\n"
           << "          s_acc[qt][nb] = " << mfma_fn << "(k1_v, q_frag[qt][2 * dt2 + 1], s_acc[qt][nb], 0, 0, 0);\n"
           << "        }\n"
           << "      }\n";
      }
    } else if (sc.use_reg_double_buf) {
      os << "    " << in_vec << " kf[2][N_TILES];\n"
         << "    #pragma unroll\n"
         << "    for (int nb = 0; nb < N_TILES; ++nb)\n"
         << "      kf[0][nb] = *reinterpret_cast<const " << in_vec << "*>(&lds_K[stg][k_idx(nb * 16 + lane16, qgrp * 4)]);\n"
         << "    #pragma unroll\n"
         << "    for (int dt = 0; dt < D_TILES; ++dt) {\n"
         << "      const int cur = dt & 1;\n"
         << "      if (dt + 1 < D_TILES) {\n"
         << "        #pragma unroll\n"
         << "        for (int nb = 0; nb < N_TILES; ++nb)\n"
         << "          kf[cur ^ 1][nb] = *reinterpret_cast<const " << in_vec << "*>(&lds_K[stg][k_idx(nb * 16 + lane16, (dt + 1) * 16 + qgrp * 4)]);\n"
         << "      }\n"
         << "      #pragma unroll\n"
         << "      for (int qt = 0; qt < QT; ++qt)\n"
         << "        for (int nb = 0; nb < N_TILES; ++nb)\n"
         << "          s_acc[qt][nb] = " << mfma_fn << "(kf[cur][nb], q_frag[qt][dt], s_acc[qt][nb], 0, 0, 0);\n";
      if (sc.use_sched_barrier) {
        os << "      if (dt + 1 < D_TILES) __builtin_amdgcn_sched_group_barrier(0x0100, N_TILES, 0);\n"
           << "      __builtin_amdgcn_sched_group_barrier(0x0008, QT * N_TILES, 0);\n";
      }
      os << "    }\n";
    } else {
      os << "    #pragma unroll\n"
         << "    for (int dt = 0; dt < D_TILES; ++dt)\n"
         << "      for (int nb = 0; nb < N_TILES; ++nb) {\n"
         << "        " << in_vec << " kf = *reinterpret_cast<const " << in_vec << "*>(&lds_K[stg][k_idx(nb * 16 + lane16, dt * 16 + qgrp * 4)]);\n"
         << "        for (int qt = 0; qt < QT; ++qt)\n"
         << "          s_acc[qt][nb] = " << mfma_fn << "(kf, q_frag[qt][dt], s_acc[qt][nb], 0, 0, 0);\n"
         << "      }\n";
    }

    os << "    #pragma unroll\n"
       << "    for (int qt = 0; qt < QT; ++qt) {\n"
       << (es.has_alibi ? "      const float alibi_b = alibi_s * float(k0 - qr[qt]);\n" : "")
       << "      #pragma unroll\n"
       << "      for (int nb = 0; nb < N_TILES; ++nb) {\n"
       << "        #pragma unroll\n"
       << "        for (int i = 0; i < 4; ++i) {\n"
       << "          float sc_v = s_acc[qt][nb][i] * " << (es.has_softcap ? "SCALE" : "QK_SCALE") << ";\n";
    if (es.has_alibi && es.alibi_before_softcap)
      os << "          sc_v += alibi_b + alibi_s * float(nb * 16 + qgrp * 4 + i);\n";
    if (es.has_softcap) {
      os << "          { float z_ = sc_v * INV_SOFTCAP; float ez_ = "
         << (sc.use_fast_exp2 ? "tenon_fast_exp2(-2.88539008f * fabsf(z_))"
                              : "__expf(-2.0f * fabsf(z_))")
         << "; sc_v = SOFTCAP * copysignf((1.0f - ez_) * __builtin_amdgcn_rcpf(1.0f + ez_), z_); }\n";
    }
    if (es.has_alibi && !es.alibi_before_softcap)
      os << "          sc_v += alibi_b + alibi_s * float(nb * 16 + qgrp * 4 + i);\n";
    if (es.has_softcap && sc.use_fast_exp2)
      os << "          sc_v *= LOG2E;\n";
    os << "          s_acc[qt][nb][i] = sc_v;\n"
       << "        }\n"
       << "      }\n"
       << "      if (block_masked) {\n"
       << "        #pragma unroll\n"
       << "        for (int nb = 0; nb < N_TILES; ++nb)\n"
       << "          for (int i = 0; i < 4; ++i) {\n"
       << "            int kc = k0 + nb * 16 + qgrp * 4 + i;\n"
       << "            if (!(q_ok[qt] && (kc < Lkv) && (!CAUSAL || kc <= qr[qt]) && (WIN <= 0 || kc > qr[qt] - WIN))) s_acc[qt][nb][i] = -1e30f;\n"
       << "          }\n"
       << "      }\n"
       << "      float rmax = -1e30f;\n"
       << "      #pragma unroll\n"
       << "      for (int nb = 0; nb < N_TILES; ++nb) for (int i = 0; i < 4; ++i) rmax = fmaxf(rmax, s_acc[qt][nb][i]);\n"
       << "      rmax = fmaxf(rmax, __shfl_xor(rmax, 16, 64)); rmax = fmaxf(rmax, __shfl_xor(rmax, 32, 64));\n"
       << "      const float m_new = fmaxf(m_i[qt], rmax), row_ok = (m_new > -1e29f) ? 1.0f : 0.0f;\n"
       << "      float l_blk = 0.0f;\n"
       << "      #pragma unroll\n"
       << "      for (int nb = 0; nb < N_TILES; ++nb) {\n"
       << "        #pragma unroll\n"
       << "        for (int i = 0; i < 4; ++i) {\n"
       << "          float p = " << exp_fn << "(s_acc[qt][nb][i] - m_new) * row_ok; l_blk += p;\n"
       << (is_bf16 ? "          uint16_t hb = f32_to_bf16(p); pf[qt][nb][i] = *reinterpret_cast<const short*>(&hb);\n"
                    : "          pf[qt][nb][i] = _Float16(p);\n")
       << "        }\n"
       << "      }\n"
       << "      l_blk += __shfl_xor(l_blk, 16, 64); l_blk += __shfl_xor(l_blk, 32, 64);\n"
       << "      { float ae_ = " << exp_fn << "(m_i[qt] - m_new); const float alpha = (m_i[qt] > -1e29f) ? ae_ : 0.0f;\n"
       << "        l_i[qt] = l_i[qt] * alpha + l_blk; m_i[qt] = m_new;\n"
       << "        #pragma unroll\n"
       << "        for (int dt = 0; dt < D_TILES; ++dt) o_acc[qt][dt] *= alpha; }\n"
       << "    }\n"
       << "  };\n";
  };

  auto emit_pv = [&](const char *fn_name) {
    os << "  auto " << fn_name << " = [&](int stg, const " << in_vec << " pf[QT][N_TILES]) __attribute__((always_inline)) {\n";
    if (sc.use_reg_double_buf) {
      os << "    " << in_vec << " vf[2][N_TILES];\n"
         << "    #pragma unroll\n"
         << "    for (int nb = 0; nb < N_TILES; ++nb)\n"
         << "      vf[0][nb] = *reinterpret_cast<const " << in_vec << "*>(&lds_VT[stg][vt_idx(lane16, nb * 16 + qgrp * 4)]);\n"
         << "    #pragma unroll\n"
         << "    for (int dt = 0; dt < D_TILES; ++dt) {\n"
         << "      const int cur = dt & 1;\n"
         << "      if (dt + 1 < D_TILES) {\n"
         << "        #pragma unroll\n"
         << "        for (int nb = 0; nb < N_TILES; ++nb)\n"
         << "          vf[cur ^ 1][nb] = *reinterpret_cast<const " << in_vec << "*>(&lds_VT[stg][vt_idx((dt + 1) * 16 + lane16, nb * 16 + qgrp * 4)]);\n"
         << "      }\n"
         << "      #pragma unroll\n"
         << "      for (int qt = 0; qt < QT; ++qt)\n"
         << "        for (int nb = 0; nb < N_TILES; ++nb)\n"
         << "          o_acc[qt][dt] = " << mfma_fn << "(vf[cur][nb], pf[qt][nb], o_acc[qt][dt], 0, 0, 0);\n";
      if (sc.use_sched_barrier) {
        os << "      if (dt + 1 < D_TILES) __builtin_amdgcn_sched_group_barrier(0x0100, N_TILES, 0);\n"
           << "      __builtin_amdgcn_sched_group_barrier(0x0008, QT * N_TILES, 0);\n";
      }
      os << "    }\n";
    } else {
      os << "    #pragma unroll\n"
         << "    for (int dt = 0; dt < D_TILES; ++dt)\n"
         << "      for (int nb = 0; nb < N_TILES; ++nb) {\n"
         << "        " << in_vec << " vf = *reinterpret_cast<const " << in_vec << "*>(&lds_VT[stg][vt_idx(dt * 16 + lane16, nb * 16 + qgrp * 4)]);\n"
         << "        for (int qt = 0; qt < QT; ++qt)\n"
         << "          o_acc[qt][dt] = " << mfma_fn << "(vf, pf[qt][nb], o_acc[qt][dt], 0, 0, 0);\n"
         << "      }\n";
    }
    os << "  };\n";
  };

  emit_qk_and_softmax("compute_qk_sm");
  emit_pv("compute_pv");
  if (!split_phases) {
    os << "  auto compute_tile = [&](int stg, int k0, bool block_masked) __attribute__((always_inline)) {\n"
       << "    " << in_vec << " pf[QT][N_TILES];\n"
       << "    compute_qk_sm(stg, k0, block_masked, pf);\n"
       << "    compute_pv(stg, pf);\n"
       << "  };\n\n";
  }
}

TranslateResult emit_flash_attn_duality_32x32(const AmdModuleIR &mod,
                                              const AttnEmitSpec &es,
                                              const AmdTargetSpec &spec) {
  const auto &sc = mod.schedule;
  const bool is_bf16 = (es.dtype == "bf16");
  const std::string ctype = is_bf16 ? "uint16_t" : "_Float16";
  const std::string mfma_fn = is_bf16 ? std::string(spec.mfma32_bf16_intrinsic)
                                      : std::string(spec.mfma32_f16_intrinsic);
  const std::string in_vec = is_bf16 ? "i16x4" : "f16x4";
  const std::string v8_t = is_bf16 ? "i16x8" : "f16x8";
  const std::string exp_fn = sc.use_fast_exp2 ? "tenon_fast_exp2" : "expf";

  const bool use_b128_k = (sc.swizzle_mode == "xor8") &&
                          (es.head_dim == 64 || es.head_dim == 128) &&
                          (sc.vec_load_elems == 8);
  const bool is_sparse_backend =
      es.has_window || es.has_softcap || es.has_alibi || es.is_block_sparse;

  std::ostringstream os;
  os << hip_kernel_preamble(mod, spec);
  emit_attn_helpers(os, sc.use_fast_exp2, true, false);
  os << "extern \"C\" __global__ __launch_bounds__(" << sc.block_x << ", "
     << sc.attn_waves_per_eu << ") void " << mod.kernel_name << "("
     << hip_param_decl(mod) << ") {\n"
     << "  constexpr int BM = " << sc.bm << ", BN = " << sc.bn
     << ", D = " << es.head_dim << ", NUM_WAVES = " << sc.num_waves << ";\n"
     << "  constexpr int QT = BM / (NUM_WAVES * 32), D32 = " << (es.head_dim / 32)
     << ", DT2 = " << (es.head_dim / 16) << ", N32 = " << (sc.bn / 32)
     << ", STAGES = " << sc.stages << ";\n"
     << "  constexpr bool USE_XOR = " << (sc.swizzle_mode == "xor8" ? "true" : "false")
     << ", USE_B128_K = " << (use_b128_k ? "true" : "false")
     << ", USE_UNMASKED = " << (sc.use_interior_unmasked ? "true" : "false") << ";\n";

  emit_alias_if_missing(os, mod, "Lq", "int", es.lq_expr);
  emit_alias_if_missing(os, mod, "Lkv", "int", es.lkv_expr);
  emit_alias_if_missing(
      os, mod, "BH", "int",
      es.bh_expr.empty() ? ((es.grid_mode == "bh_m") ? "gridDim.x" : "gridDim.y")
                         : es.bh_expr);
  emit_alias_if_missing(os, mod, "Hq", "int", es.hq_expr);
  os << "  const float SCALE = float(" << es.scale_expr
     << "), LOG2E = 1.4426950408889634f;\n"
     << "  const float QK_SCALE = "
     << (sc.use_fast_exp2 ? "(SCALE * LOG2E)" : "SCALE") << ";\n"
     << "  const float SOFTCAP = float(" << es.softcap_expr
     << "), INV_SOFTCAP = (SOFTCAP > 0.0f) ? (1.0f / SOFTCAP) : 0.0f;\n"
     << "  constexpr int CAUSAL = " << (es.causal ? 1 : 0) << ";\n"
     << "  const int WIN = int(" << es.window_expr << ");\n"
     << "  const int GQA_GRP = int(" << es.kv_group_expr << ");\n"
     << "  const int tid = threadIdx.x, wid = tid >> 6, lane = tid & 63, lane32 = lane & 31, half32 = lane >> 5;\n"
     << "  int q_blk, bh;\n";

  if (es.grid_mode == "bh_m") {
    os << "  q_blk = blockIdx.y; bh = blockIdx.x;\n";
  } else if (spec.xcd_count > 1 && sc.use_xcd_swizzle) {
    os << "  if (gridDim.y >= GQA_GRP && (gridDim.y / GQA_GRP) >= " << spec.xcd_count
       << " && (gridDim.y % " << spec.xcd_count << ") == 0 && (gridDim.y % GQA_GRP) == 0) {\n"
       << "    constexpr int XCD_N = " << spec.xcd_count << ";\n"
       << "    const int kv_per_xcd = int(gridDim.y) / XCD_N;\n"
       << "    const int flat = int(blockIdx.y) * int(gridDim.x) + int(blockIdx.x);\n"
       << "    const int xcd = flat % XCD_N, local = flat / XCD_N;\n"
       << "    const int q_i = local / kv_per_xcd, lbh = local - q_i * kv_per_xcd;\n"
       << "    bh = xcd * kv_per_xcd + lbh;\n"
       << "    q_blk = (CAUSAL && WIN <= 0) ? (int(gridDim.x) - 1 - q_i) : q_i;\n"
       << "  } else if (CAUSAL && WIN <= 0) {\n"
       << "    int flat = blockIdx.y * gridDim.x + blockIdx.x;\n"
       << "    q_blk = gridDim.x - 1 - (flat / gridDim.y);\n"
       << "    bh = flat % gridDim.y;\n"
       << "  } else {\n"
       << "    q_blk = blockIdx.x; bh = blockIdx.y;\n"
       << "  }\n";
  } else {
    os << "  if (CAUSAL && WIN <= 0) {\n"
       << "    int flat = blockIdx.y * gridDim.x + blockIdx.x;\n"
       << "    q_blk = gridDim.x - 1 - (flat / gridDim.y);\n"
       << "    bh = flat % gridDim.y;\n"
       << "  } else {\n"
       << "    q_blk = blockIdx.x; bh = blockIdx.y;\n"
       << "  }\n";
  }

  os << "  const int q0 = q_blk * BM;\n"
     << "  const bool wg_valid = (bh < BH && q0 < Lq);\n"
     << "  const int bh_s = wg_valid ? bh : 0, kv_bh = bh_s / GQA_GRP;\n"
     << "  const int64_t q_base = int64_t(bh_s) * Lq * D, kv_base = int64_t(kv_bh) * Lkv * D;\n";
  if (es.has_alibi) {
    os << "  const float alibi_s = " << es.p_alibi << "[bh_s % Hq]"
       << ((es.softcap_val == 0.0 && sc.use_fast_exp2 && !es.alibi_before_softcap)
               ? " * LOG2E"
               : "")
       << ";\n";
  }

  os << "  constexpr int K_LD = USE_XOR ? D : (D + " << sc.pad_elems
     << "), VT_LD = USE_XOR ? BN : (BN + " << sc.pad_elems << ");\n"
     << "  __shared__ alignas(16) " << ctype << " lds_K[STAGES][BN * K_LD];\n"
     << "  __shared__ alignas(16) " << ctype << " lds_VT[STAGES][D * VT_LD];\n"
     << "  int qr[QT]; bool q_ok[QT];\n"
     << "  " << in_vec << " q_frag[QT][2 * DT2]; f32x16 o_acc[QT][D32]; float m_i[QT], l_i[QT];\n"
     << "  const bool q_al16 = ((reinterpret_cast<uintptr_t>(" << es.p_q << ") & 15) == 0);\n"
     << "  #pragma unroll\n"
     << "  for (int qt = 0; qt < QT; ++qt) {\n"
     << "    qr[qt] = q0 + (qt * NUM_WAVES + wid) * 32 + lane32;\n"
     << "    q_ok[qt] = (wg_valid && qr[qt] < Lq);\n"
     << "    int qrs = q_ok[qt] ? qr[qt] : 0;\n"
     << "    #pragma unroll\n"
     << "    for (int dt2 = 0; dt2 < DT2; ++dt2) {\n"
     << "      int col = dt2 * 16 + half32 * 8;\n"
     << "      uint4 qv{0u, 0u, 0u, 0u};\n"
     << "      if (q_ok[qt] && col + 7 < D) {\n"
     << "        if (q_al16) qv = *reinterpret_cast<const uint4*>(&" << es.p_q << "[q_base + int64_t(qrs) * D + col]);\n"
     << "        else {\n"
     << "          uint2 lo = *reinterpret_cast<const uint2*>(&" << es.p_q << "[q_base + int64_t(qrs) * D + col]);\n"
     << "          uint2 hi = *reinterpret_cast<const uint2*>(&" << es.p_q << "[q_base + int64_t(qrs) * D + col + 4]);\n"
     << "          qv = uint4{lo.x, lo.y, hi.x, hi.y};\n"
     << "        }\n"
     << "      } else {\n"
     << "        uint16_t qh[8] = {0,0,0,0,0,0,0,0};\n"
     << "        for (int qi = 0; qi < 8; ++qi) if (q_ok[qt] && col + qi < D) qh[qi] = *reinterpret_cast<const uint16_t*>(&" << es.p_q << "[q_base + int64_t(qrs) * D + col + qi]);\n"
     << "        qv = uint4{uint32_t(qh[0])|(uint32_t(qh[1])<<16), uint32_t(qh[2])|(uint32_t(qh[3])<<16), uint32_t(qh[4])|(uint32_t(qh[5])<<16), uint32_t(qh[6])|(uint32_t(qh[7])<<16)};\n"
     << "      }\n"
     << "      uint2 q0_u{qv.x, qv.y}, q1_u{qv.z, qv.w};\n"
     << "      q_frag[qt][2 * dt2] = *reinterpret_cast<const " << in_vec << "*>(&q0_u);\n"
     << "      q_frag[qt][2 * dt2 + 1] = *reinterpret_cast<const " << in_vec << "*>(&q1_u);\n"
     << "    }\n"
     << "    #pragma unroll\n"
     << "    for (int d32 = 0; d32 < D32; ++d32) o_acc[qt][d32] = {};\n"
     << "    m_i[qt] = -1e30f; l_i[qt] = 0.0f;\n"
     << "  }\n\n";

  const bool stagger_s1 = (sc.stages == 1 && spec.arch == AmdArch::Gfx942 &&
                           sc.use_pipeline);
  const bool use_reg_db_32 = (spec.arch == AmdArch::Gfx942 && sc.use_pipeline &&
                              sc.use_reg_double_buf);
  emit_duality_kv_helpers(os, sc, ctype, es.p_k, es.p_v, use_b128_k, stagger_s1);

  os << "  using f32x2 = float __attribute__((ext_vector_type(2)));\n";

  auto emit_qk_softmax_body = [&](const char *fn_name, bool fixed_unmasked) {
    os << "  auto " << fn_name << " = [&](int stg, int k0, "
       << (fixed_unmasked ? "" : "bool block_masked, ")
       << in_vec << " pf[QT][N32][4], bool has_vmem) __attribute__((always_inline)) {\n"
       << "    f32x16 s_acc[QT][N32];\n"
       << "    #pragma unroll\n"
       << "    for (int qt = 0; qt < QT; ++qt) for (int nb = 0; nb < N32; ++nb) s_acc[qt][nb] = {};\n";
    if (use_reg_db_32) {
      os << "    " << in_vec << " k0_b[2][N32], k1_b[2][N32];\n"
         << "    auto ld_k_dt = [&](int buf, int dt2) __attribute__((always_inline)) {\n"
         << "      #pragma unroll\n"
         << "      for (int nb = 0; nb < N32; ++nb) {\n";
      if (use_b128_k) {
        os << "        " << v8_t << " kv = __builtin_bit_cast(" << v8_t
           << ", *reinterpret_cast<const i32x4*>(&lds_K[stg][k_idx(nb * 32 + lane32, dt2 * 16 + half32 * 8)]));\n"
           << "        k0_b[buf][nb] = {kv[0], kv[1], kv[2], kv[3]}; k1_b[buf][nb] = {kv[4], kv[5], kv[6], kv[7]};\n";
      } else {
        os << "        k0_b[buf][nb] = *reinterpret_cast<const " << in_vec
           << "*>(&lds_K[stg][k_idx(nb * 32 + lane32, dt2 * 16 + half32 * 8)]);\n"
           << "        k1_b[buf][nb] = *reinterpret_cast<const " << in_vec
           << "*>(&lds_K[stg][k_idx(nb * 32 + lane32, dt2 * 16 + half32 * 8 + 4)]);\n";
      }
      os << "      }\n    };\n"
         << "    ld_k_dt(0, 0);\n"
         << "    #pragma unroll\n"
         << "    for (int dt2 = 0; dt2 < DT2; ++dt2) {\n"
         << "      const int cur = dt2 & 1;\n"
         << "      if (dt2 + 1 < DT2) ld_k_dt(cur ^ 1, dt2 + 1);\n"
         << "      #pragma unroll\n"
         << "      for (int nb = 0; nb < N32; ++nb) {\n"
         << "        #pragma unroll\n"
         << "        for (int qt = 0; qt < QT; ++qt) {\n"
         << "          s_acc[qt][nb] = " << mfma_fn << "(k0_b[cur][nb], q_frag[qt][2 * dt2], s_acc[qt][nb], 0, 0, 0);\n"
         << "          s_acc[qt][nb] = " << mfma_fn << "(k1_b[cur][nb], q_frag[qt][2 * dt2 + 1], s_acc[qt][nb], 0, 0, 0);\n"
         << "        }\n"
         << "      }\n";
      if (sc.use_sched_barrier) {
        os << "      if (has_vmem && dt2 < KV_ITERS) __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);\n"
           << "      __builtin_amdgcn_sched_group_barrier(0x008, 2, 0);\n"
           << "      if (dt2 + 1 < DT2) __builtin_amdgcn_sched_group_barrier(0x100, 1, 0);\n"
           << "      __builtin_amdgcn_sched_group_barrier(0x008, 2, 0);\n"
           << "      if (dt2 + 1 < DT2) __builtin_amdgcn_sched_group_barrier(0x100, 1, 0);\n";
      }
      os << "      (void)has_vmem;\n    }\n";
    } else {
      os << "    (void)has_vmem;\n"
         << "    #pragma unroll\n"
         << "    for (int dt2 = 0; dt2 < DT2; ++dt2) {\n"
         << "      #pragma unroll\n"
         << "      for (int nb = 0; nb < N32; ++nb) {\n"
         << "        " << in_vec << " k0_v, k1_v;\n";
      if (use_b128_k) {
        os << "        " << v8_t << " kv = __builtin_bit_cast(" << v8_t
           << ", *reinterpret_cast<const i32x4*>(&lds_K[stg][k_idx(nb * 32 + lane32, dt2 * 16 + half32 * 8)]));\n"
           << "        k0_v = {kv[0], kv[1], kv[2], kv[3]}; k1_v = {kv[4], kv[5], kv[6], kv[7]};\n";
      } else {
        os << "        k0_v = *reinterpret_cast<const " << in_vec
           << "*>(&lds_K[stg][k_idx(nb * 32 + lane32, dt2 * 16 + half32 * 8)]);\n"
           << "        k1_v = *reinterpret_cast<const " << in_vec
           << "*>(&lds_K[stg][k_idx(nb * 32 + lane32, dt2 * 16 + half32 * 8 + 4)]);\n";
      }
      os << "        #pragma unroll\n"
         << "        for (int qt = 0; qt < QT; ++qt) {\n"
         << "          s_acc[qt][nb] = " << mfma_fn << "(k0_v, q_frag[qt][2 * dt2], s_acc[qt][nb], 0, 0, 0);\n"
         << "          s_acc[qt][nb] = " << mfma_fn << "(k1_v, q_frag[qt][2 * dt2 + 1], s_acc[qt][nb], 0, 0, 0);\n"
         << "        }\n"
         << "      }\n"
         << "    }\n";
    }

    const bool fast_fused_scale = (!es.has_softcap && !es.has_alibi);
    os << "    #pragma unroll\n"
       << "    for (int qt = 0; qt < QT; ++qt) {\n";
    if (fast_fused_scale && fixed_unmasked) {
      os << "      (void)k0;\n"
         << "      float rmax = s_acc[qt][0][0];\n"
         << "      #pragma unroll\n"
         << "      for (int nb = 0; nb < N32; ++nb) {\n"
         << "        #pragma unroll\n"
         << "        for (int idx16 = 0; idx16 < 16; ++idx16)\n"
         << "          rmax = fmaxf(rmax, s_acc[qt][nb][idx16]);\n"
         << "      }\n"
         << "      rmax = fmaxf(rmax, __shfl_xor(rmax, 32, 64)) * QK_SCALE;\n"
         << "      const float m_new = fmaxf(m_i[qt], rmax), neg_m = -m_new;\n"
         << "      float l_blk = 0.0f;\n"
         << "      #pragma unroll\n"
         << "      for (int nb = 0; nb < N32; ++nb) {\n"
         << "        #pragma unroll\n"
         << "        for (int b = 0; b < 4; ++b) {\n"
         << "          float p0 = " << exp_fn << "(fmaf(s_acc[qt][nb][b * 4 + 0], QK_SCALE, neg_m));\n"
         << "          float p1 = " << exp_fn << "(fmaf(s_acc[qt][nb][b * 4 + 1], QK_SCALE, neg_m));\n"
         << "          float p2 = " << exp_fn << "(fmaf(s_acc[qt][nb][b * 4 + 2], QK_SCALE, neg_m));\n"
         << "          float p3 = " << exp_fn << "(fmaf(s_acc[qt][nb][b * 4 + 3], QK_SCALE, neg_m));\n"
         << "          l_blk += (p0 + p1) + (p2 + p3);\n";
      if (is_bf16) {
        os << "          uint2 pk{__builtin_amdgcn_perm(__float_as_uint(p1), __float_as_uint(p0), 0x07060302u),\n"
           << "                   __builtin_amdgcn_perm(__float_as_uint(p3), __float_as_uint(p2), 0x07060302u)};\n"
           << "          pf[qt][nb][b] = __builtin_bit_cast(i16x4, pk);\n";
      } else {
        os << "          pf[qt][nb][b] = f16x4{_Float16(p0), _Float16(p1), _Float16(p2), _Float16(p3)};\n";
      }
      os << "        }\n      }\n"
         << "      l_blk += __shfl_xor(l_blk, 32, 64);\n"
         << "      { const bool upd = (m_new > m_i[qt]);\n"
         << "        const bool any_upd = (__builtin_amdgcn_ballot_w64(upd) != 0);\n"
         << "        const float ae_ = upd ? " << exp_fn << "(m_i[qt] - m_new) : 1.0f;\n"
         << "        const float alpha = (m_i[qt] > -1e29f) ? ae_ : 0.0f;\n"
         << "        l_i[qt] = l_i[qt] * alpha + l_blk; m_i[qt] = m_new;\n"
         << "        if (any_upd) {\n"
         << "          const f32x2 av{alpha, alpha};\n"
         << "          #pragma unroll\n"
         << "          for (int d32 = 0; d32 < D32; ++d32) {\n"
         << "            f32x2* op = reinterpret_cast<f32x2*>(&o_acc[qt][d32]);\n"
         << "            #pragma unroll\n"
         << "            for (int k2 = 0; k2 < 8; ++k2) op[k2] *= av;\n"
         << "          }\n"
         << "        }\n"
         << "      }\n";
    } else {
      os << (es.has_alibi ? "      const float alibi_b = alibi_s * float(k0 - qr[qt]);\n" : "")
         << "      float rmax = -1e30f;\n"
         << "      #pragma unroll\n"
         << "      for (int nb = 0; nb < N32; ++nb) {\n"
         << "        #pragma unroll\n"
         << "        for (int b = 0; b < 4; ++b) {\n"
         << "          #pragma unroll\n"
         << "          for (int i = 0; i < 4; ++i) {\n"
         << "            const int idx16 = b * 4 + i;\n"
         << "            float sc_v = s_acc[qt][nb][idx16] * " << (es.has_softcap ? "SCALE" : "QK_SCALE") << ";\n";
      if (es.has_alibi && es.alibi_before_softcap)
        os << "            sc_v += alibi_b + alibi_s * float(nb * 32 + b * 8 + half32 * 4 + i);\n";
      if (es.has_softcap) {
        os << "            { float z_ = sc_v * INV_SOFTCAP; float ez_ = "
           << (sc.use_fast_exp2 ? "tenon_fast_exp2(-2.88539008f * fabsf(z_))"
                                : "__expf(-2.0f * fabsf(z_))")
           << "; sc_v = SOFTCAP * copysignf((1.0f - ez_) * __builtin_amdgcn_rcpf(1.0f + ez_), z_); }\n";
      }
      if (es.has_alibi && !es.alibi_before_softcap)
        os << "            sc_v += alibi_b + alibi_s * float(nb * 32 + b * 8 + half32 * 4 + i);\n";
      if (es.has_softcap && sc.use_fast_exp2)
        os << "            sc_v *= LOG2E;\n";
      if (!fixed_unmasked) {
        os << "            if (block_masked) {\n"
           << "              int kc = k0 + nb * 32 + b * 8 + half32 * 4 + i;\n"
           << "              if (!(q_ok[qt] && (kc < Lkv) && (!CAUSAL || kc <= qr[qt]) && (WIN <= 0 || kc > qr[qt] - WIN))) sc_v = -1e30f;\n"
           << "            }\n";
      }
      os << "            s_acc[qt][nb][idx16] = sc_v;\n"
         << "            rmax = fmaxf(rmax, sc_v);\n"
         << "          }\n"
         << "        }\n"
         << "      }\n"
         << "      rmax = fmaxf(rmax, __shfl_xor(rmax, 32, 64));\n"
         << "      const float m_new = fmaxf(m_i[qt], rmax), row_ok = (m_new > -1e29f) ? 1.0f : 0.0f;\n"
         << "      float l_blk = 0.0f;\n"
         << "      #pragma unroll\n"
         << "      for (int nb = 0; nb < N32; ++nb) {\n"
         << "        #pragma unroll\n"
         << "        for (int b = 0; b < 4; ++b) {\n"
         << "          float p0 = " << exp_fn << "(s_acc[qt][nb][b * 4 + 0] - m_new) * row_ok;\n"
         << "          float p1 = " << exp_fn << "(s_acc[qt][nb][b * 4 + 1] - m_new) * row_ok;\n"
         << "          float p2 = " << exp_fn << "(s_acc[qt][nb][b * 4 + 2] - m_new) * row_ok;\n"
         << "          float p3 = " << exp_fn << "(s_acc[qt][nb][b * 4 + 3] - m_new) * row_ok;\n"
         << "          l_blk += (p0 + p1) + (p2 + p3);\n";
      if (is_bf16) {
        os << "          uint2 pk{__builtin_amdgcn_perm(__float_as_uint(p1), __float_as_uint(p0), 0x07060302u),\n"
           << "                   __builtin_amdgcn_perm(__float_as_uint(p3), __float_as_uint(p2), 0x07060302u)};\n"
           << "          pf[qt][nb][b] = __builtin_bit_cast(i16x4, pk);\n";
      } else {
        os << "          pf[qt][nb][b] = f16x4{_Float16(p0), _Float16(p1), _Float16(p2), _Float16(p3)};\n";
      }
      os << "        }\n      }\n"
         << "      l_blk += __shfl_xor(l_blk, 32, 64);\n"
         << "      { const bool upd = (m_new > m_i[qt]);\n"
         << "        const bool any_upd = (__builtin_amdgcn_ballot_w64(upd) != 0);\n"
         << "        const float ae_ = upd ? " << exp_fn << "(m_i[qt] - m_new) : 1.0f;\n"
         << "        const float alpha = (m_i[qt] > -1e29f) ? ae_ : 0.0f;\n"
         << "        l_i[qt] = l_i[qt] * alpha + l_blk; m_i[qt] = m_new;\n"
         << "        if (any_upd) {\n"
         << "          const f32x2 av{alpha, alpha};\n"
         << "          #pragma unroll\n"
         << "          for (int d32 = 0; d32 < D32; ++d32) {\n"
         << "            f32x2* op = reinterpret_cast<f32x2*>(&o_acc[qt][d32]);\n"
         << "            #pragma unroll\n"
         << "            for (int k2 = 0; k2 < 8; ++k2) op[k2] *= av;\n"
         << "          }\n"
         << "        }\n"
         << "      }\n";
    }
    os << "    }\n  };\n\n";
  };

  emit_qk_softmax_body("qk_softmax_masked", false);
  if (spec.arch == AmdArch::Gfx942 && sc.use_pipeline && !es.is_block_sparse) {
    emit_qk_softmax_body("qk_softmax_unmasked", true);
  }

  os << "  auto pv_compute = [&](int stg, const " << in_vec << " pf[QT][N32][4], bool has_vmem) __attribute__((always_inline)) {\n";
  if (use_reg_db_32) {
    os << "    constexpr int PV_S = N32 * 4;\n"
       << "    " << in_vec << " vf_b[2][D32];\n"
       << "    auto ld_v_s = [&](int buf, int s) __attribute__((always_inline)) {\n"
       << "      const int k_col = (s >> 2) * 32 + (s & 3) * 8 + half32 * 4;\n"
       << "      #pragma unroll\n"
       << "      for (int d32 = 0; d32 < D32; ++d32)\n"
       << "        vf_b[buf][d32] = *reinterpret_cast<const " << in_vec << "*>(&lds_VT[stg][vt_idx(d32 * 32 + lane32, k_col)]);\n"
       << "    };\n"
       << "    ld_v_s(0, 0);\n"
       << "    #pragma unroll\n"
       << "    for (int s = 0; s < PV_S; ++s) {\n"
       << "      const int cur = s & 1, nb = s >> 2, b = s & 3;\n"
       << "      if (s + 1 < PV_S) ld_v_s(cur ^ 1, s + 1);\n"
       << "      #pragma unroll\n"
       << "      for (int d32 = 0; d32 < D32; ++d32) {\n"
       << "        #pragma unroll\n"
       << "        for (int qt = 0; qt < QT; ++qt)\n"
       << "          o_acc[qt][d32] = " << mfma_fn << "(vf_b[cur][d32], pf[qt][nb][b], o_acc[qt][d32], 0, 0, 0);\n"
       << "      }\n";
    if (sc.use_sched_barrier) {
      os << "      if (has_vmem && s < KV_ITERS) __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);\n"
         << "      __builtin_amdgcn_sched_group_barrier(0x008, 2, 0);\n"
         << "      if (s + 1 < PV_S) __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);\n"
         << "      __builtin_amdgcn_sched_group_barrier(0x008, 2, 0);\n"
         << "      if (s + 1 < PV_S) __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);\n";
    }
    os << "      (void)has_vmem;\n    }\n";
  } else {
    os << "    (void)has_vmem;\n"
       << "    #pragma unroll\n"
       << "    for (int nb = 0; nb < N32; ++nb) {\n"
       << "      #pragma unroll\n"
       << "      for (int b = 0; b < 4; ++b) {\n"
       << "        const int k_col = nb * 32 + b * 8 + half32 * 4;\n"
       << "        #pragma unroll\n"
       << "        for (int d32 = 0; d32 < D32; ++d32) {\n"
       << "          " << in_vec << " vf = *reinterpret_cast<const " << in_vec << "*>(&lds_VT[stg][vt_idx(d32 * 32 + lane32, k_col)]);\n"
       << "          #pragma unroll\n"
       << "          for (int qt = 0; qt < QT; ++qt)\n"
       << "            o_acc[qt][d32] = " << mfma_fn << "(vf, pf[qt][nb][b], o_acc[qt][d32], 0, 0, 0);\n"
       << "        }\n"
       << "      }\n"
       << "    }\n";
  }
  os << "  };\n\n";

  if (es.is_block_sparse) {
    os << "  const int n_q_blks = (Lq + BM - 1) / BM, row_id = bh_s * n_q_blks + q_blk;\n"
       << "  const int b_beg = wg_valid ? " << es.p_indptr << "[row_id] : 0, b_end = wg_valid ? " << es.p_indptr << "[row_id + 1] : 0;\n"
       << "  const int n_blks = b_end - b_beg;\n"
       << "  auto get_k0 = [&](int bi) { return " << es.p_indices << "[b_beg + bi] * BN; };\n";
  } else {
    os << "  const int k_hi = wg_valid ? (CAUSAL ? min(Lkv, q0 + BM) : Lkv) : 0;\n"
       << "  const int k_lo = (WIN > 0 && q0 >= WIN) ? (((q0 - WIN + 1) / BN) * BN) : 0;\n"
       << "  const int n_blks = (k_hi > k_lo) ? ((k_hi - k_lo + BN - 1) / BN) : 0;\n"
       << "  auto get_k0 = [&](int bi) { return k_lo + bi * BN; };\n";
  }

  os << "  const bool fast_kv = (VEC_L == 8) && (D % 8 == 0) && (BN % 8 == 0) && (int64_t(Lkv) * D * 2 < (1LL << 31)) && "
     << "(((reinterpret_cast<uintptr_t>(" << es.p_k << ") | reinterpret_cast<uintptr_t>(" << es.p_v << ")) & 15) == 0);\n"
     << "  auto is_masked = [&](int k0) __attribute__((always_inline)) {\n"
     << "    return !(USE_UNMASKED && (q0 + BM <= Lq) && (k0 + BN <= Lkv) && (!CAUSAL || (k0 + BN <= q0)) && (WIN <= 0 || (k0 >= q0 + BM - WIN)));\n"
     << "  };\n"
     << "  if (n_blks > 0) {\n";
  if (stagger_s1) {
    os << "    if (fast_kv) {\n"
       << "      uint4 kv_reg[KV_ITERS];\n"
       << "      int k0_0 = get_k0(0);\n"
       << "      load_k_gmem(k0_0, k0_0 + BN <= Lkv, kv_reg); store_k_lds(0, kv_reg);\n"
       << "      load_v_gmem(k0_0, k0_0 + BN <= Lkv, kv_reg); __syncthreads();\n";
    if (!es.is_block_sparse) {
      os << "      int bi_unm_lo = 0, bi_unm_hi = 0;\n"
         << "      if (USE_UNMASKED && (q0 + BM <= Lq)) {\n"
         << "        int k_unm_hi = CAUSAL ? min(Lkv, q0) : Lkv;\n"
         << "        bi_unm_hi = (k_unm_hi > k_lo) ? min(n_blks, (k_unm_hi - k_lo) / BN) : 0;\n"
         << "        if (WIN > 0) {\n"
         << "          int k_unm_lo = q0 + BM - WIN;\n"
         << "          bi_unm_lo = (k_unm_lo > k_lo) ? min(bi_unm_hi, (k_unm_lo - k_lo + BN - 1) / BN) : 0;\n"
         << "        }\n"
         << "      }\n"
         << "      auto run_stagger_masked = [&](int bi) __attribute__((always_inline)) {\n"
         << "        int k0 = get_k0(bi);\n"
         << "        " << in_vec << " pf[QT][N32][4];\n"
         << "        qk_softmax_masked(0, k0, true, pf, true);\n"
         << "        store_vt_lds(0, kv_reg); __syncthreads();\n"
         << "        const bool has_nxt = (bi + 1 < n_blks);\n"
         << "        int k0_n = has_nxt ? get_k0(bi + 1) : 0;\n"
         << "        if (has_nxt) load_k_gmem(k0_n, k0_n + BN <= Lkv, kv_reg);\n"
         << "        pv_compute(0, pf, has_nxt);\n"
         << "        if (has_nxt) { store_k_lds(0, kv_reg); __syncthreads(); load_v_gmem(k0_n, k0_n + BN <= Lkv, kv_reg); }\n"
         << "      };\n"
         << "      for (int bi = 0; bi < bi_unm_lo; ++bi) { run_stagger_masked(bi); }\n"
         << "      for (int bi = bi_unm_lo; bi < bi_unm_hi; ++bi) {\n"
         << "        int k0 = get_k0(bi);\n"
         << "        " << in_vec << " pf[QT][N32][4];\n"
         << "        qk_softmax_unmasked(0, k0, pf, true);\n"
         << "        store_vt_lds(0, kv_reg); __syncthreads();\n"
         << "        const bool has_nxt = (bi + 1 < n_blks);\n"
         << "        int k0_n = has_nxt ? get_k0(bi + 1) : 0;\n"
         << "        if (has_nxt) load_k_gmem(k0_n, k0_n + BN <= Lkv, kv_reg);\n"
         << "        pv_compute(0, pf, has_nxt);\n"
         << "        if (has_nxt) { store_k_lds(0, kv_reg); __syncthreads(); load_v_gmem(k0_n, k0_n + BN <= Lkv, kv_reg); }\n"
         << "      }\n"
         << "      for (int bi = bi_unm_hi; bi < n_blks; ++bi) { run_stagger_masked(bi); }\n";
    } else {
      os << "      for (int bi = 0; bi < n_blks; ++bi) {\n"
         << "        int k0 = get_k0(bi);\n"
         << "        " << in_vec << " pf[QT][N32][4];\n"
         << "        qk_softmax_masked(0, k0, is_masked(k0), pf, true);\n"
         << "        store_vt_lds(0, kv_reg); __syncthreads();\n"
         << "        const bool has_nxt = (bi + 1 < n_blks);\n"
         << "        int k0_n = has_nxt ? get_k0(bi + 1) : 0;\n"
         << "        if (has_nxt) load_k_gmem(k0_n, k0_n + BN <= Lkv, kv_reg);\n"
         << "        pv_compute(0, pf, has_nxt);\n"
         << "        if (has_nxt) { store_k_lds(0, kv_reg); __syncthreads(); load_v_gmem(k0_n, k0_n + BN <= Lkv, kv_reg); }\n"
         << "      }\n";
    }
    os << "    } else {\n"
       << "      for (int bi = 0; bi < n_blks; ++bi) {\n"
       << "        int k0 = get_k0(bi); load_store_kv_scalar(0, k0); __syncthreads();\n"
       << "        " << in_vec << " pf[QT][N32][4];\n"
       << "        qk_softmax_masked(0, k0, is_masked(k0), pf, false);\n"
       << "        pv_compute(0, pf, false); __syncthreads();\n"
       << "      }\n"
       << "    }\n";
  } else {
    os << "    uint4 k_reg[KV_ITERS], v_reg[KV_ITERS];\n"
       << "    if (fast_kv) {\n"
       << "      int k0_0 = get_k0(0);\n"
       << "      load_kv_gmem(k0_0, k0_0 + BN <= Lkv, k_reg, v_reg); store_kv_lds(0, k_reg, v_reg); __syncthreads();\n"
       << "      int stg = 0;\n";
    if (spec.arch == AmdArch::Gfx942 && sc.use_pipeline && sc.stages > 1 && !es.is_block_sparse) {
      os << "      int bi_unm_lo = 0, bi_unm_hi = 0;\n"
         << "      if (USE_UNMASKED && (q0 + BM <= Lq)) {\n"
         << "        int k_unm_hi = CAUSAL ? min(Lkv, q0) : Lkv;\n"
         << "        bi_unm_hi = (k_unm_hi > k_lo) ? min(n_blks, (k_unm_hi - k_lo) / BN) : 0;\n"
         << "        if (WIN > 0) {\n"
         << "          int k_unm_lo = q0 + BM - WIN;\n"
         << "          bi_unm_lo = (k_unm_lo > k_lo) ? min(bi_unm_hi, (k_unm_lo - k_lo + BN - 1) / BN) : 0;\n"
         << "        }\n"
         << "      }\n"
         << "      auto run_s2_masked = [&](int bi) __attribute__((always_inline)) {\n"
         << "        int k0 = get_k0(bi);\n"
         << "        const bool has_nxt = (bi + 1 < n_blks);\n"
         << "        int k0_n = has_nxt ? get_k0(bi + 1) : 0;\n"
         << "        int nstg = stg ^ 1;\n"
         << "        if (has_nxt) load_k_gmem(k0_n, k0_n + BN <= Lkv, k_reg);\n"
         << "        " << in_vec << " pf[QT][N32][4];\n"
         << "        qk_softmax_masked(stg, k0, true, pf, has_nxt);\n"
         << "        if (has_nxt) { store_k_lds(nstg, k_reg); load_v_gmem(k0_n, k0_n + BN <= Lkv, k_reg); }\n"
         << "        pv_compute(stg, pf, has_nxt);\n"
         << "        if (has_nxt) { store_vt_lds(nstg, k_reg); __syncthreads(); stg = nstg; }\n"
         << "      };\n"
         << "      for (int bi = 0; bi < bi_unm_lo; ++bi) { run_s2_masked(bi); }\n"
         << "      for (int bi = bi_unm_lo; bi < bi_unm_hi; ++bi) {\n"
         << "        int k0 = get_k0(bi);\n"
         << "        const bool has_nxt = (bi + 1 < n_blks);\n"
         << "        int k0_n = has_nxt ? get_k0(bi + 1) : 0;\n"
         << "        int nstg = stg ^ 1;\n"
         << "        if (has_nxt) load_k_gmem(k0_n, k0_n + BN <= Lkv, k_reg);\n"
         << "        " << in_vec << " pf[QT][N32][4];\n"
         << "        qk_softmax_unmasked(stg, k0, pf, has_nxt);\n"
         << "        if (has_nxt) { store_k_lds(nstg, k_reg); load_v_gmem(k0_n, k0_n + BN <= Lkv, k_reg); }\n"
         << "        pv_compute(stg, pf, has_nxt);\n"
         << "        if (has_nxt) { store_vt_lds(nstg, k_reg); __syncthreads(); stg = nstg; }\n"
         << "      }\n"
         << "      for (int bi = bi_unm_hi; bi < n_blks; ++bi) { run_s2_masked(bi); }\n";
    } else {
      os << "      for (int bi = 0; bi + 1 < n_blks; ++bi) {\n"
         << "        int k0 = get_k0(bi), k0_n = get_k0(bi + 1);\n"
         << "        load_kv_gmem(k0_n, k0_n + BN <= Lkv, k_reg, v_reg);\n"
         << "        " << in_vec << " pf[QT][N32][4];\n"
         << "        qk_softmax_masked(stg, k0, is_masked(k0), pf, true);\n"
         << "        pv_compute(stg, pf, true);\n"
         << "        if constexpr (STAGES == 1) __syncthreads();\n"
         << "        int nstg = (STAGES > 1) ? (stg ^ 1) : 0;\n"
         << "        store_kv_lds(nstg, k_reg, v_reg); __syncthreads(); stg = nstg;\n"
         << "      }\n"
         << "      int k0_e = get_k0(n_blks - 1);\n"
         << "      " << in_vec << " pf_e[QT][N32][4];\n"
         << "      qk_softmax_masked(stg, k0_e, is_masked(k0_e), pf_e, false);\n"
         << "      pv_compute(stg, pf_e, false);\n";
    }
    os << "    } else {\n"
       << "      for (int bi = 0; bi < n_blks; ++bi) {\n"
       << "        int k0 = get_k0(bi); load_store_kv_scalar(0, k0); __syncthreads();\n"
       << "        " << in_vec << " pf[QT][N32][4];\n"
       << "        qk_softmax_masked(0, k0, is_masked(k0), pf, false);\n"
       << "        pv_compute(0, pf, false); __syncthreads();\n"
       << "      }\n"
       << "    }\n";
  }
  os << "  }\n"
     << "  const bool vec_o = (" << (sc.vec_store_elems >= 4 ? "true" : "false")
     << ") && (D % 4 == 0) && ((reinterpret_cast<uintptr_t>(" << es.p_o << ") & 7) == 0);\n"
     << "  #pragma unroll\n"
     << "  for (int qt = 0; qt < QT; ++qt) {\n"
     << "    if (q_ok[qt]) {\n"
     << "      float inv_l = (l_i[qt] > 0.0f) ? __builtin_amdgcn_rcpf(l_i[qt]) : 0.0f;\n"
     << "      #pragma unroll\n"
     << "      for (int d32 = 0; d32 < D32; ++d32) {\n"
     << "        #pragma unroll\n"
     << "        for (int b = 0; b < 4; ++b) {\n"
     << "          int dc = d32 * 32 + b * 8 + half32 * 4;\n"
     << "          if (vec_o && dc + 3 < D) {\n"
     << "            uint16_t oh[4];\n"
     << "            for (int i = 0; i < 4; ++i) {\n"
     << "              float ov = o_acc[qt][d32][b * 4 + i] * inv_l;\n"
     << (is_bf16 ? "              oh[i] = f32_to_bf16(ov);\n"
                  : "              _Float16 hv = _Float16(ov); oh[i] = *reinterpret_cast<const uint16_t*>(&hv);\n")
     << "            }\n"
     << "            *reinterpret_cast<uint2*>(&" << es.p_o << "[q_base + int64_t(qr[qt]) * D + dc]) = uint2{uint32_t(oh[0]) | (uint32_t(oh[1]) << 16), uint32_t(oh[2]) | (uint32_t(oh[3]) << 16)};\n"
     << "          } else {\n"
     << "            for (int i = 0; i < 4; ++i)\n"
     << "              if (dc + i < D) " << es.p_o << "[q_base + int64_t(qr[qt]) * D + dc + i] = "
     << (is_bf16 ? "f32_to_bf16(o_acc[qt][d32][b * 4 + i] * inv_l)"
                 : (ctype + "(o_acc[qt][d32][b * 4 + i] * inv_l)"))
     << ";\n"
     << "          }\n"
     << "        }\n"
     << "      }\n"
     << "    }\n"
     << "  }\n"
     << "}\n";

  TranslateResult tr;
  tr.ok = true;
  tr.hip_source = os.str();
  tr.backend_path = es.is_block_sparse
                        ? "hip_block_sparse_mfma32_duality"
                        : (is_sparse_backend
                               ? "hip_sparse_compositional_mfma32_duality"
                               : "hip_flash_attention_mfma32_duality");
  tr.launch_spec = build_launch_spec(mod, spec, tr.backend_path);
  return tr;
}

TranslateResult emit_flash_attn_prefill(const AmdModuleIR &mod,
                                        const AttnEmitSpec &es,
                                        const AmdTargetSpec &spec) {
  const auto &sc = mod.schedule;
  if (sc.use_attn_duality && sc.mfma_m == 32)
    return emit_flash_attn_duality_32x32(mod, es, spec);

  const bool is_bf16 = (es.dtype == "bf16");
  const std::string ctype = is_bf16 ? "uint16_t" : "_Float16";
  const std::string mfma_fn = is_bf16 ? std::string(spec.mfma_bf16_intrinsic)
                                      : std::string(spec.mfma_f16_intrinsic);
  const std::string in_vec = is_bf16 ? "i16x4" : "f16x4";

  const bool use_b128_k = sc.use_attn_duality && (sc.swizzle_mode == "xor8") &&
                          (es.head_dim == 64 || es.head_dim == 128) &&
                          (sc.vec_load_elems == 8);
  const bool single_stage_stagger = sc.use_attn_duality && sc.use_pipeline &&
                                    (sc.stages == 1) &&
                                    (es.kv_group_const > 1) && !es.is_block_sparse;
  const bool is_sparse_backend =
      es.has_window || es.has_softcap || es.has_alibi || es.is_block_sparse;

  std::ostringstream os;
  os << hip_kernel_preamble(mod, spec);
  emit_attn_helpers(os, sc.use_attn_duality && sc.use_fast_exp2,
                    sc.use_attn_duality, false);
  os << "extern \"C\" __global__ __launch_bounds__(" << sc.block_x << ", "
     << sc.attn_waves_per_eu << ") void " << mod.kernel_name << "("
     << hip_param_decl(mod) << ") {\n"
     << "  constexpr int BM = " << sc.bm << ", BN = " << sc.bn
     << ", D = " << es.head_dim << ", NUM_WAVES = " << sc.num_waves << ";\n"
     << "  constexpr int QT = BM / (NUM_WAVES * 16), D_TILES = " << (es.head_dim / 16)
     << ", N_TILES = " << (sc.bn / 16) << ", STAGES = " << sc.stages << ";\n"
     << "  constexpr bool USE_XOR = " << (sc.swizzle_mode == "xor8" ? "true" : "false")
     << ", USE_B128_K = " << (use_b128_k ? "true" : "false")
     << ", USE_UNMASKED = " << (sc.use_interior_unmasked ? "true" : "false") << ";\n";

  emit_alias_if_missing(os, mod, "Lq", "int", es.lq_expr);
  emit_alias_if_missing(os, mod, "Lkv", "int", es.lkv_expr);
  emit_alias_if_missing(
      os, mod, "BH", "int",
      es.bh_expr.empty() ? ((es.grid_mode == "bh_m") ? "gridDim.x" : "gridDim.y")
                         : es.bh_expr);
  emit_alias_if_missing(os, mod, "Hq", "int", es.hq_expr);
  os << "  const float SCALE = float(" << es.scale_expr
     << "), LOG2E = 1.4426950408889634f;\n"
     << "  const float QK_SCALE = "
     << (sc.use_fast_exp2 ? "(SCALE * LOG2E)" : "SCALE") << ";\n"
     << "  const float SOFTCAP = float(" << es.softcap_expr
     << "), INV_SOFTCAP = (SOFTCAP > 0.0f) ? (1.0f / SOFTCAP) : 0.0f;\n"
     << "  constexpr int CAUSAL = " << (es.causal ? 1 : 0) << ";\n"
     << "  const int WIN = int(" << es.window_expr << ");\n"
     << "  const int GQA_GRP = int(" << es.kv_group_expr << ");\n"
     << "  const int tid = threadIdx.x, wid = tid >> 6, lane = tid & 63, lane16 = lane & 15, qgrp = lane >> 4;\n";

  if (es.grid_mode == "bh_m") {
    os << "  const int q_blk = blockIdx.y, bh = blockIdx.x;\n";
  } else if (spec.xcd_count > 1 && sc.use_xcd_swizzle) {
    os << "  int q_blk, bh;\n"
       << "  if (gridDim.y >= GQA_GRP && (gridDim.y / GQA_GRP) >= " << spec.xcd_count
       << " && (gridDim.y % " << spec.xcd_count << ") == 0 && (gridDim.y % GQA_GRP) == 0) {\n"
       << "    constexpr int XCD_N = " << spec.xcd_count << ";\n"
       << "    const int kv_per_xcd = int(gridDim.y) / XCD_N;\n"
       << "    const int flat = int(blockIdx.y) * int(gridDim.x) + int(blockIdx.x);\n"
       << "    const int xcd = flat % XCD_N, local = flat / XCD_N;\n"
       << "    const int q_i = local / kv_per_xcd, lbh = local - q_i * kv_per_xcd;\n"
       << "    bh = xcd * kv_per_xcd + lbh;\n"
       << "    q_blk = (CAUSAL && WIN <= 0) ? (int(gridDim.x) - 1 - q_i) : q_i;\n"
       << "  } else {\n"
       << "    q_blk = (CAUSAL && WIN <= 0) ? (int(gridDim.x) - 1 - int(blockIdx.x)) : int(blockIdx.x);\n"
       << "    bh = blockIdx.y;\n"
       << "  }\n";
  } else {
    os << "  const int q_blk = (CAUSAL && WIN <= 0) ? (int(gridDim.x) - 1 - int(blockIdx.x)) : int(blockIdx.x);\n"
       << "  const int bh = blockIdx.y;\n";
  }

  os << "  const int q0 = q_blk * BM;\n"
     << "  const bool wg_valid = (bh < BH && q0 < Lq);\n"
     << "  const int bh_s = wg_valid ? bh : 0, kv_bh = bh_s / GQA_GRP;\n"
     << "  const int64_t q_base = int64_t(bh_s) * Lq * D, kv_base = int64_t(kv_bh) * Lkv * D;\n";
  if (es.has_alibi) {
    os << "  const float alibi_s = " << es.p_alibi << "[bh_s % Hq]"
       << ((es.softcap_val == 0.0 && sc.use_fast_exp2 && !es.alibi_before_softcap)
               ? " * LOG2E"
               : "")
       << ";\n";
  }

  if (sc.use_attn_duality) {
    os << "  constexpr int K_LD = USE_XOR ? D : (D + " << sc.pad_elems
       << "), VT_LD = USE_XOR ? BN : (BN + " << sc.pad_elems << ");\n"
       << "  __shared__ alignas(16) " << ctype << " lds_K[STAGES][BN * K_LD];\n"
       << "  __shared__ alignas(16) " << ctype << " lds_VT[STAGES][D * VT_LD];\n"
       << "  int qr[QT]; bool q_ok[QT];\n"
       << "  " << in_vec << " q_frag[QT][D_TILES]; f32x4 o_acc[QT][D_TILES]; float m_i[QT], l_i[QT];\n"
       << "  const bool q_al16 = ((reinterpret_cast<uintptr_t>(" << es.p_q << ") & 15) == 0);\n"
       << "  #pragma unroll\n"
       << "  for (int qt = 0; qt < QT; ++qt) {\n"
       << "    qr[qt] = q0 + (qt * NUM_WAVES + wid) * 16 + lane16;\n"
       << "    q_ok[qt] = (wg_valid && qr[qt] < Lq);\n"
       << "    int qrs = q_ok[qt] ? qr[qt] : 0;\n";
    if (use_b128_k) {
      os << "    #pragma unroll\n"
         << "    for (int dt2 = 0; dt2 < D_TILES / 2; ++dt2) {\n"
         << "      int col = dt2 * 32 + qgrp * 8;\n"
         << "      uint4 qv{0u, 0u, 0u, 0u};\n"
         << "      if (q_ok[qt] && col + 7 < D) {\n"
         << "        if (q_al16) qv = *reinterpret_cast<const uint4*>(&" << es.p_q << "[q_base + int64_t(qrs) * D + col]);\n"
         << "        else {\n"
         << "          uint2 lo = *reinterpret_cast<const uint2*>(&" << es.p_q << "[q_base + int64_t(qrs) * D + col]);\n"
         << "          uint2 hi = *reinterpret_cast<const uint2*>(&" << es.p_q << "[q_base + int64_t(qrs) * D + col + 4]);\n"
         << "          qv = uint4{lo.x, lo.y, hi.x, hi.y};\n"
         << "        }\n"
         << "      }\n"
         << "      uint2 q0_u{qv.x, qv.y}, q1_u{qv.z, qv.w};\n"
         << "      q_frag[qt][2 * dt2] = *reinterpret_cast<const " << in_vec << "*>(&q0_u);\n"
         << "      q_frag[qt][2 * dt2 + 1] = *reinterpret_cast<const " << in_vec << "*>(&q1_u);\n"
         << "      o_acc[qt][2 * dt2] = {0, 0, 0, 0}; o_acc[qt][2 * dt2 + 1] = {0, 0, 0, 0};\n"
         << "    }\n";
    } else {
      os << "    #pragma unroll\n"
         << "    for (int dt = 0; dt < D_TILES; ++dt) {\n"
         << "      int col = dt * 16 + qgrp * 4;\n";
      if (sc.vec_load_elems >= 4) {
        os << "      uint2 qv = (q_ok[qt] && col + 3 < D) ? *reinterpret_cast<const uint2*>(&" << es.p_q << "[q_base + int64_t(qrs) * D + col]) : uint2{0u, 0u};\n";
      } else {
        os << "      uint16_t qh[4] = {0, 0, 0, 0};\n"
           << "      #pragma unroll\n"
           << "      for (int qi = 0; qi < 4; ++qi) if (q_ok[qt] && col + qi < D) qh[qi] = *reinterpret_cast<const uint16_t*>(&" << es.p_q << "[q_base + int64_t(qrs) * D + col + qi]);\n"
           << "      uint2 qv{uint32_t(qh[0]) | (uint32_t(qh[1]) << 16), uint32_t(qh[2]) | (uint32_t(qh[3]) << 16)};\n";
      }
      os << "      q_frag[qt][dt] = *reinterpret_cast<const " << in_vec << "*>(&qv); o_acc[qt][dt] = {0, 0, 0, 0};\n"
         << "    }\n";
    }
    os << "    m_i[qt] = -1e30f; l_i[qt] = 0.0f;\n"
       << "  }\n\n";

    emit_duality_kv_helpers(os, sc, ctype, es.p_k, es.p_v, use_b128_k,
                            single_stage_stagger);
    emit_duality_compute_16x16(os, es, sc, is_bf16, in_vec, mfma_fn,
                               use_b128_k, single_stage_stagger);

    if (es.is_block_sparse) {
      os << "  const int n_q_blks = (Lq + BM - 1) / BM, row_id = bh_s * n_q_blks + q_blk;\n"
         << "  const int b_beg = wg_valid ? " << es.p_indptr << "[row_id] : 0, b_end = wg_valid ? " << es.p_indptr << "[row_id + 1] : 0;\n"
         << "  const int n_blks = b_end - b_beg;\n"
         << "  auto get_k0 = [&](int bi) { return " << es.p_indices << "[b_beg + bi] * BN; };\n";
    } else {
      os << "  const int k_hi = wg_valid ? (CAUSAL ? min(Lkv, q0 + BM) : Lkv) : 0;\n"
         << "  const int k_lo = (WIN > 0 && q0 >= WIN) ? (((q0 - WIN + 1) / BN) * BN) : 0;\n"
         << "  const int n_blks = (k_hi > k_lo) ? ((k_hi - k_lo + BN - 1) / BN) : 0;\n"
         << "  auto get_k0 = [&](int bi) { return k_lo + bi * BN; };\n";
    }
    os << "  const bool fast_kv = (VEC_L == 8) && (D % 8 == 0) && (BN % 8 == 0) && (int64_t(Lkv) * D * 2 < (1LL << 31)) && "
       << "(((reinterpret_cast<uintptr_t>(" << es.p_k << ") | reinterpret_cast<uintptr_t>(" << es.p_v << ")) & 15) == 0);\n"
       << "  auto is_masked = [&](int k0) __attribute__((always_inline)) {\n"
       << "    return !(USE_UNMASKED && (q0 + BM <= Lq) && (k0 + BN <= Lkv) && (!CAUSAL || (k0 + BN <= q0)) && (WIN <= 0 || (k0 >= q0 + BM - WIN)));\n"
       << "  };\n"
       << "  if (n_blks > 0) {\n";
    if (single_stage_stagger) {
      os << "    uint4 kv_reg[KV_ITERS];\n"
         << "    if (fast_kv) {\n"
         << "      " << in_vec << " pf[QT][N_TILES];\n"
         << "      int k0_0 = get_k0(0);\n"
         << "      load_k_gmem(k0_0, k0_0 + BN <= Lkv, kv_reg); store_k_lds(0, kv_reg); __syncthreads();\n"
         << "      for (int bi = 0; bi < n_blks; ++bi) {\n"
         << "        int k0 = get_k0(bi);\n"
         << "        load_v_gmem(k0, k0 + BN <= Lkv, kv_reg);\n"
         << "        compute_qk_sm(0, k0, is_masked(k0), pf);\n"
         << "        store_vt_lds(0, kv_reg);\n"
         << "        __syncthreads();\n"
         << "        if (bi + 1 < n_blks) {\n"
         << "          int k0_n = get_k0(bi + 1);\n"
         << "          load_k_gmem(k0_n, k0_n + BN <= Lkv, kv_reg);\n"
         << "        }\n"
         << "        compute_pv(0, pf);\n"
         << "        if (bi + 1 < n_blks) { store_k_lds(0, kv_reg); __syncthreads(); }\n"
         << "      }\n"
         << "    } else {\n"
         << "      " << in_vec << " pf[QT][N_TILES];\n"
         << "      for (int bi = 0; bi < n_blks; ++bi) {\n"
         << "        int k0 = get_k0(bi); load_store_kv_scalar(0, k0); __syncthreads();\n"
         << "        compute_qk_sm(0, k0, is_masked(k0), pf); compute_pv(0, pf); __syncthreads();\n"
         << "      }\n"
         << "    }\n";
    } else if (sc.use_pipeline) {
      os << "    uint4 k_reg[KV_ITERS], v_reg[KV_ITERS];\n"
         << "    if (fast_kv) {\n"
         << "      int k0_0 = get_k0(0);\n"
         << "      load_kv_gmem(k0_0, k0_0 + BN <= Lkv, k_reg, v_reg); store_kv_lds(0, k_reg, v_reg); __syncthreads();\n"
         << "      int stg = 0;\n"
         << "      for (int bi = 0; bi + 1 < n_blks; ++bi) {\n"
         << "        int k0 = get_k0(bi), k0_n = get_k0(bi + 1);\n"
         << "        load_kv_gmem(k0_n, k0_n + BN <= Lkv, k_reg, v_reg);\n"
         << "        compute_tile(stg, k0, is_masked(k0));\n"
         << "        if constexpr (STAGES == 1) __syncthreads();\n"
         << "        int nstg = (STAGES > 1) ? (stg ^ 1) : 0;\n"
         << "        store_kv_lds(nstg, k_reg, v_reg); __syncthreads(); stg = nstg;\n"
         << "      }\n"
         << "      int k0_e = get_k0(n_blks - 1); compute_tile(stg, k0_e, is_masked(k0_e));\n"
         << "    } else {\n"
         << "      for (int bi = 0; bi < n_blks; ++bi) {\n"
         << "        int k0 = get_k0(bi); load_store_kv_scalar(0, k0); __syncthreads();\n"
         << "        compute_tile(0, k0, is_masked(k0)); __syncthreads();\n"
         << "      }\n"
         << "    }\n";
    } else {
      os << "    uint4 kv_reg[KV_ITERS];\n"
         << "    for (int bi = 0; bi < n_blks; ++bi) {\n"
         << "      int k0 = get_k0(bi);\n"
         << "      if (fast_kv) {\n"
         << "        load_k_gmem(k0, k0 + BN <= Lkv, kv_reg); store_k_lds(0, kv_reg);\n"
         << "        load_v_gmem(k0, k0 + BN <= Lkv, kv_reg); store_vt_lds(0, kv_reg);\n"
         << "      } else load_store_kv_scalar(0, k0);\n"
         << "      __syncthreads(); compute_tile(0, k0, is_masked(k0)); __syncthreads();\n"
         << "    }\n";
    }
    os << "  }\n"
       << "  const bool vec_o = (" << (sc.vec_store_elems >= 4 ? "true" : "false")
       << ") && (D % 4 == 0) && ((reinterpret_cast<uintptr_t>(" << es.p_o << ") & 7) == 0);\n"
       << "  #pragma unroll\n"
       << "  for (int qt = 0; qt < QT; ++qt) {\n"
       << "    if (q_ok[qt]) {\n"
       << "      float inv_l = (l_i[qt] > 0.0f) ? (1.0f / l_i[qt]) : 0.0f;\n"
       << "      #pragma unroll\n"
       << "      for (int dt = 0; dt < D_TILES; ++dt) {\n"
       << "        int dc = dt * 16 + qgrp * 4;\n"
       << "        if (vec_o && dc + 3 < D) {\n"
       << "          uint16_t oh[4];\n"
       << "          for (int i = 0; i < 4; ++i) {\n"
       << "            float ov = o_acc[qt][dt][i] * inv_l;\n"
       << (is_bf16 ? "            oh[i] = f32_to_bf16(ov);\n"
                    : "            _Float16 hv = _Float16(ov); oh[i] = *reinterpret_cast<const uint16_t*>(&hv);\n")
       << "          }\n"
       << "          *reinterpret_cast<uint2*>(&" << es.p_o << "[q_base + int64_t(qr[qt]) * D + dc]) = uint2{uint32_t(oh[0]) | (uint32_t(oh[1]) << 16), uint32_t(oh[2]) | (uint32_t(oh[3]) << 16)};\n"
       << "        } else {\n"
       << "          for (int i = 0; i < 4; ++i)\n"
       << "            if (dc + i < D) " << es.p_o << "[q_base + int64_t(qr[qt]) * D + dc + i] = "
       << (is_bf16 ? "f32_to_bf16(o_acc[qt][dt][i] * inv_l)"
                   : (ctype + "(o_acc[qt][dt][i] * inv_l)"))
       << ";\n"
       << "        }\n"
       << "      }\n"
       << "    }\n"
       << "  }\n"
       << "}\n";
  } else {
    // Non-duality fallback (disable_duality=1 ablation).
    os << "  constexpr int KV_LD = D + " << sc.pad_elems << ";\n"
       << "  __shared__ " << ctype << " lds_K[BN * KV_LD], lds_V[BN * KV_LD];\n"
       << "  " << in_vec << " q_frag[D_TILES]; f32x4 o_acc[D_TILES];\n"
       << "  const int q_row_w = q0 + wid * 16 + lane16; const bool q_row_ok = (wg_valid && q_row_w < Lq);\n"
       << "  for (int dt = 0; dt < D_TILES; ++dt) {\n"
       << "    int col = dt * 16 + qgrp * 4;\n"
       << "    uint2 qv = (q_row_ok && col + 3 < D) ? *reinterpret_cast<const uint2*>(&" << es.p_q << "[q_base + int64_t(q_row_ok ? q_row_w : 0) * D + col]) : uint2{0u, 0u};\n"
       << "    q_frag[dt] = *reinterpret_cast<const " << in_vec << "*>(&qv); o_acc[dt] = {0, 0, 0, 0};\n"
       << "  }\n"
       << "  float m_i[4] = {-1e30f, -1e30f, -1e30f, -1e30f}, l_i[4] = {0, 0, 0, 0};\n"
       << "  auto run_kv_block = [&](int k0) {\n"
       << "    #pragma nounroll\n"
       << "    for (int idx = tid; idx < BN * D; idx += " << sc.block_x << ") {\n"
       << "      int r = idx / D, c = idx % D, gk = k0 + r; bool ok = (wg_valid && gk < Lkv);\n"
       << "      lds_K[r * KV_LD + c] = ok ? " << es.p_k << "[kv_base + int64_t(gk) * D + c] : " << ctype << "(0);\n"
       << "      lds_V[r * KV_LD + c] = ok ? " << es.p_v << "[kv_base + int64_t(gk) * D + c] : " << ctype << "(0);\n"
       << "      asm volatile(\"s_waitcnt lgkmcnt(0)\" ::: \"memory\");\n"
       << "    }\n    __syncthreads();\n"
       << "    f32x4 s_acc[N_TILES];\n"
       << "    #pragma unroll\n"
       << "    for (int nb = 0; nb < N_TILES; ++nb) {\n"
       << "      s_acc[nb] = {0, 0, 0, 0};\n"
       << "      #pragma unroll\n"
       << "      for (int dt = 0; dt < D_TILES; ++dt) {\n"
       << "        " << in_vec << " kf = *reinterpret_cast<const " << in_vec << "*>(&lds_K[(nb * 16 + lane16) * KV_LD + dt * 16 + qgrp * 4]);\n"
       << "        s_acc[nb] = " << mfma_fn << "(q_frag[dt], kf, s_acc[nb], 0, 0, 0);\n"
       << "      }\n    }\n"
       << "    float m_new[4], l_blk[4] = {0, 0, 0, 0}; uint32_t p_u01[N_TILES], p_u23[N_TILES];\n"
       << "    for (int i = 0; i < 4; ++i) {\n"
       << "      int qr = q0 + wid * 16 + qgrp * 4 + i; float rmax = -1e30f;\n"
       << "      for (int nb = 0; nb < N_TILES; ++nb) {\n"
       << "        int kc = k0 + nb * 16 + lane16;\n"
       << "        bool valid = (qr < Lq) && (kc < Lkv) && (!CAUSAL || kc <= qr) && (WIN <= 0 || kc > qr - WIN);\n"
       << "        float sc_v = s_acc[nb][i] * SCALE;\n"
       << (es.has_alibi && es.alibi_before_softcap ? "        sc_v += alibi_s * float(kc - qr);\n" : "")
       << (es.has_softcap ? "        { float z_ = sc_v * INV_SOFTCAP; float ez_ = __expf(-2.0f * fabsf(z_)); sc_v = SOFTCAP * copysignf((1.0f - ez_) / (1.0f + ez_), z_); }\n" : "")
       << (es.has_alibi && !es.alibi_before_softcap ? "        sc_v += alibi_s * float(kc - qr);\n" : "")
       << "        s_acc[nb][i] = valid ? sc_v : -1e30f; rmax = fmaxf(rmax, s_acc[nb][i]);\n"
       << "      }\n"
       << "      for (int off = 8; off >= 1; off >>= 1) rmax = fmaxf(rmax, __shfl_xor(rmax, off, 64));\n"
       << "      m_new[i] = fmaxf(m_i[i], rmax);\n"
       << "    }\n"
       << "    for (int nb = 0; nb < N_TILES; ++nb) {\n"
       << "      uint16_t ph[4];\n"
       << "      for (int i = 0; i < 4; ++i) {\n"
       << "        float p = (m_new[i] > -1e29f && s_acc[nb][i] > -1e29f) ? expf(s_acc[nb][i] - m_new[i]) : 0.0f;\n"
       << "        l_blk[i] += p;\n"
       << "        " << (is_bf16 ? "ph[i] = f32_to_bf16(p);" : "_Float16 hp = _Float16(p); ph[i] = *reinterpret_cast<uint16_t*>(&hp);") << "\n"
       << "      }\n"
       << "      p_u01[nb] = uint32_t(ph[0]) | (uint32_t(ph[1]) << 16); p_u23[nb] = uint32_t(ph[2]) | (uint32_t(ph[3]) << 16);\n"
       << "    }\n"
       << "    for (int i = 0; i < 4; ++i) {\n"
       << "      for (int off = 8; off >= 1; off >>= 1) l_blk[i] += __shfl_xor(l_blk[i], off, 64);\n"
       << "      float alpha = (m_i[i] > -1e29f) ? expf(m_i[i] - m_new[i]) : 0.0f;\n"
       << "      l_i[i] = l_i[i] * alpha + l_blk[i]; m_i[i] = m_new[i];\n"
       << "      for (int dt = 0; dt < D_TILES; ++dt) o_acc[dt][i] *= alpha;\n"
       << "    }\n"
       << "    const int p_item = lane16 & 3;\n"
       << "    #pragma unroll\n"
       << "    for (int nb = 0; nb < N_TILES; ++nb) {\n"
       << "      " << in_vec << " pf;\n"
       << "      #pragma unroll\n"
       << "      for (int t = 0; t < 4; ++t) {\n"
       << "        int src_lane = ((lane16 >> 2) << 4) | (qgrp * 4 + t);\n"
       << "        uint32_t w0 = __shfl(p_u01[nb], src_lane, 64), w1 = __shfl(p_u23[nb], src_lane, 64);\n"
       << "        uint32_t w = (p_item < 2) ? w0 : w1;\n"
       << "        uint16_t hb = uint16_t((p_item & 1) ? (w >> 16) : (w & 0xffffu));\n"
       << "        pf[t] = *reinterpret_cast<" << (is_bf16 ? "short" : "_Float16") << "*>(&hb);\n"
       << "      }\n"
       << "      #pragma unroll\n"
       << "      for (int dt = 0; dt < D_TILES; ++dt) {\n"
       << "        " << in_vec << " vf;\n"
       << "        #pragma unroll\n"
       << "        for (int t = 0; t < 4; ++t) {\n"
       << "          " << ctype << " vv = lds_V[(nb * 16 + qgrp * 4 + t) * KV_LD + dt * 16 + lane16];\n"
       << "          vf[t] = *reinterpret_cast<const " << (is_bf16 ? "short" : "_Float16") << "*>(&vv);\n"
       << "        }\n"
       << "        o_acc[dt] = " << mfma_fn << "(pf, vf, o_acc[dt], 0, 0, 0);\n"
       << "      }\n"
       << "    }\n    __syncthreads();\n  };\n";
    if (es.is_block_sparse) {
      os << "  const int n_q_blks = (Lq + BM - 1) / BM, row_id = bh_s * n_q_blks + q_blk;\n"
         << "  for (int bi = (wg_valid ? " << es.p_indptr << "[row_id] : 0); bi < (wg_valid ? " << es.p_indptr << "[row_id + 1] : 0); ++bi)\n"
         << "    run_kv_block(" << es.p_indices << "[bi] * BN);\n";
    } else {
      os << "  int k_hi = wg_valid ? (CAUSAL ? min(Lkv, q0 + BM) : Lkv) : 0;\n"
         << "  int k_lo = (WIN > 0 && q0 >= WIN) ? (((q0 - WIN) / BN) * BN) : 0;\n"
         << "  for (int k0 = k_lo; k0 < k_hi; k0 += BN) run_kv_block(k0);\n";
    }
    os << "  if (wg_valid) {\n"
       << "    for (int i = 0; i < 4; ++i) {\n"
       << "      int qr = q0 + wid * 16 + qgrp * 4 + i;\n"
       << "      if (qr < Lq) {\n"
       << "        float inv_l = (l_i[i] > 0.0f) ? (1.0f / l_i[i]) : 0.0f;\n"
       << "        for (int dt = 0; dt < D_TILES; ++dt) {\n"
       << "          int dc = dt * 16 + lane16;\n"
       << "          if (dc < D) " << es.p_o << "[q_base + int64_t(qr) * D + dc] = "
       << (is_bf16 ? "f32_to_bf16(o_acc[dt][i] * inv_l)"
                   : (ctype + "(o_acc[dt][i] * inv_l)"))
       << ";\n"
       << "        }\n      }\n    }\n  }\n}\n";
  }

  TranslateResult tr;
  tr.ok = true;
  tr.hip_source = os.str();
  tr.backend_path = es.is_block_sparse
                        ? "hip_block_sparse_mfma"
                        : (is_sparse_backend ? "hip_sparse_compositional_mfma"
                                             : "hip_flash_attention_mfma");
  if (sc.use_attn_duality)
    tr.backend_path += "_duality";
  tr.launch_spec = build_launch_spec(mod, spec, tr.backend_path);
  return tr;
}

void emit_unpack_vec(std::ostringstream &os, bool is_bf16, int vec_e,
                     const char *dst, const char *vreg) {
  os << "      float " << dst << "[" << vec_e << "];\n";
  if (vec_e == 1) {
    os << "      " << dst << "[0] = "
       << (is_bf16 ? "bf16_to_f32" : "float(__builtin_bit_cast(_Float16, uint16_t(")
       << "(" << vreg << ")" << (is_bf16 ? ");\n" : ")));\n");
    return;
  }
  const int nw = (vec_e == 8) ? 4 : 2;
  const char *flds[4] = {".x", ".y", ".z", ".w"};
  for (int i = 0; i < nw; ++i) {
    std::string w = std::string(vreg) + flds[i];
    if (is_bf16) {
      os << "      " << dst << "[" << (2 * i) << "] = bf16_to_f32(uint16_t(" << w << ")); "
         << dst << "[" << (2 * i + 1) << "] = bf16_to_f32(uint16_t(" << w << " >> 16));\n";
    } else {
      os << "      " << dst << "[" << (2 * i) << "] = float(__builtin_bit_cast(_Float16, uint16_t(" << w << "))); "
         << dst << "[" << (2 * i + 1) << "] = float(__builtin_bit_cast(_Float16, uint16_t(" << w << " >> 16)));\n";
    }
  }
}

void emit_f4_store(std::ostringstream &os, const std::string &dst_base,
                   int vec_e, const std::string &src_v,
                   const std::string &inv_l) {
  os << "          *reinterpret_cast<float4*>(&" << dst_base << "[d_off]) = float4{"
     << src_v << "[0]" << inv_l << ", " << src_v << "[1]" << inv_l << ", "
     << src_v << "[2]" << inv_l << ", " << src_v << "[3]" << inv_l << "};\n";
  if (vec_e == 8) {
    os << "          *reinterpret_cast<float4*>(&" << dst_base << "[d_off + 4]) = float4{"
       << src_v << "[4]" << inv_l << ", " << src_v << "[5]" << inv_l << ", "
       << src_v << "[6]" << inv_l << ", " << src_v << "[7]" << inv_l << "};\n";
  }
}

TranslateResult emit_gqa_decode(const AmdModuleIR &mod, const AttnEmitSpec &es,
                                const AmdTargetSpec &spec) {
  const auto &sc = mod.schedule;
  const bool is_bf16 = (es.dtype == "bf16");
  const int64_t nw = sc.num_waves;
  const int64_t vec_e =
      (sc.vec_load_elems == 4 || sc.vec_load_elems == 8) ? sc.vec_load_elems : 1;
  const int64_t sub_t = sc.gqa_sub_t, tok_per_w = 64 / sub_t;
  const std::string vreg_t =
      (vec_e == 8) ? "uint4" : ((vec_e == 4) ? "uint2" : "uint16_t");
  const std::string exp_fn = sc.use_fast_exp2 ? "tenon_fast_exp2" : "expf";
  const std::string ctype_h = is_bf16 ? "uint16_t" : "_Float16";

  std::ostringstream os;
  os << hip_kernel_preamble(mod, spec);
  emit_attn_helpers(os, sc.use_fast_exp2, false,
                    sc.use_gqa_group_coschedule && vec_e >= 4);
  os << "extern \"C\" __global__ __launch_bounds__(" << sc.block_x << ", "
     << sc.attn_waves_per_eu << ") void " << mod.kernel_name << "("
     << hip_param_decl(mod) << ") {\n"
     << "  constexpr int D = " << es.head_dim << ", NUM_WAVES = " << nw
     << ", VEC_E = " << vec_e << ";\n"
     << "  constexpr int SUB_T = " << sub_t << ", TOK_W = " << tok_per_w
     << ", G_CHUNK = 8;\n"
     << "  const float QK_SCALE = float(" << es.scale_expr << ")"
     << (sc.use_fast_exp2 ? " * 1.4426950408889634f" : "")
     << ";\n  constexpr float LN2 = 0.6931471805599453f;\n";
  emit_mut_alias_if_missing(os, mod, "q_ptr", "const " + ctype_h + "*", es.p_q);
  emit_mut_alias_if_missing(os, mod, "k_cache_ptr", "const " + ctype_h + "*", es.p_k);
  emit_mut_alias_if_missing(os, mod, "v_cache_ptr", "const " + ctype_h + "*", es.p_v);
  emit_mut_alias_if_missing(os, mod, "partial_o_ptr", "float*", es.p_po);
  emit_mut_alias_if_missing(os, mod, "partial_lse_ptr", "float*", es.p_plse);
  emit_alias_if_missing(os, mod, "b_cnt", "int", es.b_cnt_expr);
  emit_alias_if_missing(os, mod, "h_q", "int", es.h_q_expr);
  emit_alias_if_missing(os, mod, "h_kv", "int", es.h_kv_expr);
  emit_alias_if_missing(os, mod, "lkv", "int", es.lkv_dec_expr);
  emit_alias_if_missing(os, mod, "num_splits", "int", es.num_splits_expr);
  os << "  const int tid = threadIdx.x, lane = tid & 63, wid = tid >> 6;\n"
     << "  const int b = blockIdx.x / h_kv, hkv = blockIdx.x % h_kv, sp = blockIdx.y;\n"
     << "  if (b >= b_cnt || sp >= num_splits) return;\n"
     << "  const int G = h_q / h_kv, hq_base = hkv * G, chunk = (lkv + num_splits - 1) / num_splits;\n"
     << "  const int k_beg = sp * chunk, k_end = min(lkv, k_beg + chunk);\n"
     << "  const int64_t kv_base = (int64_t(b) * h_kv + hkv) * int64_t(lkv) * D;\n";

  if (sc.use_gqa_group_coschedule && vec_e >= 4 && nw == 2 && es.head_dim <= 256) {
    os << "  using f16x2 = _Float16 __attribute__((ext_vector_type(2)));\n"
       << "  const int sub_id = lane / SUB_T, sub_lane = lane % SUB_T, d_off = sub_lane * VEC_E;\n"
       << "  const int g_half = (G + 1) >> 1;\n"
       << "  const int wg_beg = (wid == 0) ? 0 : g_half;\n"
       << "  const int wg_end = (wid == 0) ? min(G, g_half) : G;\n"
       << "  if (wg_beg >= wg_end) return;\n"
       << "  constexpr int G_WCHUNK = 4;\n"
       << "  for (int g0 = wg_beg; g0 < wg_end; g0 += G_WCHUNK) {\n"
       << "    const int g_cnt = min(G_WCHUNK, wg_end - g0);\n"
       << "    " << vreg_t << " q_u[G_WCHUNK]; float ov[G_WCHUNK][VEC_E], m_i[G_WCHUNK], l_i[G_WCHUNK];\n"
       << "    #pragma unroll\n"
       << "    for (int g = 0; g < G_WCHUNK; ++g) {\n"
       << "      q_u[g] = (g < g_cnt) ? *reinterpret_cast<const " << vreg_t << "*>(&q_ptr[(int64_t(b) * h_q + hq_base + g0 + g) * D + d_off]) : " << vreg_t << "{};\n"
       << "      m_i[g] = -1e30f; l_i[g] = 0.0f;\n"
       << "      #pragma unroll\n      for (int j = 0; j < VEC_E; ++j) ov[g][j] = 0.0f;\n"
       << "    }\n"
       << "    auto process_tok = [&](const " << vreg_t << " &ku, const " << vreg_t << " &vu) __attribute__((always_inline)) {\n"
       << "      float dot_g[G_WCHUNK];\n";
    if (!is_bf16) {
      os << "      #pragma unroll\n      for (int g = 0; g < G_WCHUNK; ++g) {\n"
         << "        float dot = __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2, q_u[g].x), __builtin_bit_cast(f16x2, ku.x), 0.0f, false);\n"
         << "        dot = __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2, q_u[g].y), __builtin_bit_cast(f16x2, ku.y), dot, false);\n";
      if (vec_e == 8) {
        os << "        dot = __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2, q_u[g].z), __builtin_bit_cast(f16x2, ku.z), dot, false);\n"
           << "        dot = __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2, q_u[g].w), __builtin_bit_cast(f16x2, ku.w), dot, false);\n";
      }
      os << "        dot_g[g] = dot;\n      }\n";
    } else {
      emit_unpack_vec(os, true, static_cast<int>(vec_e), "kf", "ku");
      os << "      #pragma unroll\n      for (int g = 0; g < G_WCHUNK; ++g) {\n";
      emit_unpack_vec(os, true, static_cast<int>(vec_e), "qf", "q_u[g]");
      os << "        float dot = 0.0f; for (int j = 0; j < VEC_E; ++j) dot += qf[j] * kf[j]; dot_g[g] = dot;\n"
         << "      }\n";
    }
    os << "      if constexpr (SUB_T >= 2) {\n#pragma unroll\n        for (int g = 0; g < G_WCHUNK; ++g) dot_g[g] = tenon_dpp_add<0x0b1>(dot_g[g]); }\n"
       << "      if constexpr (SUB_T >= 4) {\n#pragma unroll\n        for (int g = 0; g < G_WCHUNK; ++g) dot_g[g] = tenon_dpp_add<0x04e>(dot_g[g]); }\n"
       << "      if constexpr (SUB_T >= 8) {\n#pragma unroll\n        for (int g = 0; g < G_WCHUNK; ++g) dot_g[g] = tenon_dpp_add<0x141>(dot_g[g]); }\n"
       << "      if constexpr (SUB_T >= 16) {\n#pragma unroll\n        for (int g = 0; g < G_WCHUNK; ++g) dot_g[g] = tenon_dpp_add<0x140>(dot_g[g]); }\n"
       << "      for (int off_s = 16; off_s < SUB_T; off_s <<= 1)\n"
       << "        for (int g = 0; g < G_WCHUNK; ++g) dot_g[g] += __shfl_xor(dot_g[g], off_s, 64);\n";
    emit_unpack_vec(os, is_bf16, static_cast<int>(vec_e), "vf", "vu");
    os << "      #pragma unroll\n      for (int g = 0; g < G_WCHUNK; ++g) {\n"
       << "        float dot = dot_g[g] * QK_SCALE, mn = fmaxf(m_i[g], dot), ae_ = " << exp_fn << "(m_i[g] - mn);\n"
       << "        float ag = (m_i[g] > -1e29f) ? ae_ : 0.0f;\n"
       << "        float pg = " << exp_fn << "(dot - mn);\n"
       << "        l_i[g] = l_i[g] * ag + pg; m_i[g] = mn;\n"
       << "        #pragma unroll\n        for (int j = 0; j < VEC_E; ++j) ov[g][j] = ov[g][j] * ag + pg * vf[j];\n"
       << "      }\n"
       << "    };\n"
       << "    constexpr int STEP = TOK_W;\n"
       << "    int k0_t = k_beg + sub_id;\n"
       << "    auto ld_kv = [&](int ki, " << vreg_t << " &ku, " << vreg_t << " &vu) __attribute__((always_inline)) {\n"
       << "      int64_t off = kv_base + int64_t(ki) * D + d_off;\n"
       << "      ku = *reinterpret_cast<const " << vreg_t << "*>(__builtin_assume_aligned(&k_cache_ptr[off], " << (vec_e * 2) << "));\n"
       << "      vu = *reinterpret_cast<const " << vreg_t << "*>(__builtin_assume_aligned(&v_cache_ptr[off], " << (vec_e * 2) << "));\n"
       << "    };\n"
       << "    if (k0_t < k_end) {\n"
       << "      " << vreg_t << " ku_cur, vu_cur; ld_kv(k0_t, ku_cur, vu_cur);\n"
       << "      #pragma nounroll\n"
       << "      for (int kn = k0_t + STEP; kn < k_end; kn += STEP) {\n"
       << "        " << vreg_t << " ku_nxt, vu_nxt; ld_kv(kn, ku_nxt, vu_nxt);\n"
       << "        __builtin_amdgcn_sched_barrier(0);\n"
       << "        process_tok(ku_cur, vu_cur);\n"
       << "        ku_cur = ku_nxt; vu_cur = vu_nxt;\n"
       << "      }\n"
       << "      process_tok(ku_cur, vu_cur);\n"
       << "    }\n"
       << "    #pragma unroll\n    for (int g = 0; g < G_WCHUNK; ++g) {\n"
       << "      for (int off_s = 32; off_s >= SUB_T; off_s >>= 1) {\n"
       << "        float om = __shfl_xor(m_i[g], off_s, 64), ol = __shfl_xor(l_i[g], off_s, 64), nm = fmaxf(m_i[g], om);\n"
       << "        float as = (m_i[g] > -1e29f) ? " << exp_fn << "(m_i[g] - nm) : 0.0f;\n"
       << "        float ao = (om > -1e29f) ? " << exp_fn << "(om - nm) : 0.0f;\n"
       << "        l_i[g] = l_i[g] * as + ol * ao; m_i[g] = nm;\n"
       << "        #pragma unroll\n        for (int j = 0; j < VEC_E; ++j) ov[g][j] = ov[g][j] * as + __shfl_xor(ov[g][j], off_s, 64) * ao;\n"
       << "      }\n    }\n"
       << "    if (sub_id == 0) {\n      #pragma unroll\n      for (int g = 0; g < G_WCHUNK; ++g) if (g < g_cnt) {\n"
       << "        int64_t p_off = (int64_t(b) * h_q + hq_base + g0 + g) * num_splits + sp;\n"
       << "        if (lane == 0) partial_lse_ptr[p_off] = (l_i[g] > 0.0f) ? (" << (sc.use_fast_exp2 ? "m_i[g] * LN2" : "m_i[g]") << " + logf(l_i[g])) : -1e30f;\n"
       << "        float inv_l = (l_i[g] > 0.0f) ? __builtin_amdgcn_rcpf(l_i[g]) : 0.0f;\n";
    emit_f4_store(os, "(partial_o_ptr + p_off * D)", static_cast<int>(vec_e), "ov[g]", "*inv_l");
    os << "      }\n    }\n"
       << "  }\n}\n";
  } else if (sc.use_gqa_group_coschedule && vec_e >= 4) {
    if (nw > 1) {
      os << "  __shared__ float s_reduce[NUM_WAVES][G_CHUNK][D], wm_buf[NUM_WAVES][G_CHUNK], wl_buf[NUM_WAVES][G_CHUNK];\n";
    }
    os << "  using f16x2 = _Float16 __attribute__((ext_vector_type(2)));\n"
       << "  const int sub_id = lane / SUB_T, sub_lane = lane % SUB_T, d_off = sub_lane * VEC_E;\n"
       << "  for (int g0 = 0; g0 < G; g0 += G_CHUNK) {\n"
       << "    const int g_cnt = min(G_CHUNK, G - g0);\n"
       << "    " << vreg_t << " q_u[G_CHUNK]; float ov[G_CHUNK][VEC_E], m_i[G_CHUNK], l_i[G_CHUNK];\n"
       << "    #pragma unroll\n"
       << "    for (int g = 0; g < G_CHUNK; ++g) {\n"
       << "      q_u[g] = (g < g_cnt) ? *reinterpret_cast<const " << vreg_t << "*>(&q_ptr[(int64_t(b) * h_q + hq_base + g0 + g) * D + d_off]) : " << vreg_t << "{};\n"
       << "      m_i[g] = -1e30f; l_i[g] = 0.0f;\n"
       << "      #pragma unroll\n      for (int j = 0; j < VEC_E; ++j) ov[g][j] = 0.0f;\n"
       << "    }\n"
       << "    auto process_tok = [&](const " << vreg_t << " &ku, const " << vreg_t << " &vu) __attribute__((always_inline)) {\n"
       << "      float dot_g[G_CHUNK];\n";
    if (!is_bf16) {
      os << "      #pragma unroll\n      for (int g = 0; g < G_CHUNK; ++g) {\n"
         << "        float dot = __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2, q_u[g].x), __builtin_bit_cast(f16x2, ku.x), 0.0f, false);\n"
         << "        dot = __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2, q_u[g].y), __builtin_bit_cast(f16x2, ku.y), dot, false);\n";
      if (vec_e == 8) {
        os << "        dot = __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2, q_u[g].z), __builtin_bit_cast(f16x2, ku.z), dot, false);\n"
           << "        dot = __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2, q_u[g].w), __builtin_bit_cast(f16x2, ku.w), dot, false);\n";
      }
      os << "        dot_g[g] = dot;\n      }\n";
    } else {
      emit_unpack_vec(os, true, static_cast<int>(vec_e), "kf", "ku");
      os << "      #pragma unroll\n      for (int g = 0; g < G_CHUNK; ++g) {\n";
      emit_unpack_vec(os, true, static_cast<int>(vec_e), "qf", "q_u[g]");
      os << "        float dot = 0.0f; for (int j = 0; j < VEC_E; ++j) dot += qf[j] * kf[j]; dot_g[g] = dot;\n"
         << "      }\n";
    }
    os << "      if constexpr (SUB_T >= 2) {\n        #pragma unroll\n        for (int g = 0; g < G_CHUNK; ++g) dot_g[g] = tenon_dpp_add<0x0b1>(dot_g[g]);\n      }\n"
       << "      if constexpr (SUB_T >= 4) {\n        #pragma unroll\n        for (int g = 0; g < G_CHUNK; ++g) dot_g[g] = tenon_dpp_add<0x04e>(dot_g[g]);\n      }\n"
       << "      if constexpr (SUB_T >= 8) {\n        #pragma unroll\n        for (int g = 0; g < G_CHUNK; ++g) dot_g[g] = tenon_dpp_add<0x141>(dot_g[g]);\n      }\n"
       << "      if constexpr (SUB_T >= 16) {\n        #pragma unroll\n        for (int g = 0; g < G_CHUNK; ++g) dot_g[g] = tenon_dpp_add<0x140>(dot_g[g]);\n      }\n"
       << "      for (int off_s = 16; off_s < SUB_T; off_s <<= 1)\n"
       << "        for (int g = 0; g < G_CHUNK; ++g) dot_g[g] += __shfl_xor(dot_g[g], off_s, 64);\n";
    emit_unpack_vec(os, is_bf16, static_cast<int>(vec_e), "vf", "vu");
    os << "      #pragma unroll\n      for (int g = 0; g < G_CHUNK; ++g) {\n"
       << "        float dot = dot_g[g] * QK_SCALE, mn = fmaxf(m_i[g], dot), ae_ = " << exp_fn << "(m_i[g] - mn);\n"
       << "        float ag = (m_i[g] > -1e29f) ? ae_ : 0.0f;\n"
       << "        float pg = " << exp_fn << "(dot - mn);\n"
       << "        l_i[g] = l_i[g] * ag + pg; m_i[g] = mn;\n"
       << "        #pragma unroll\n        for (int j = 0; j < VEC_E; ++j) ov[g][j] = ov[g][j] * ag + pg * vf[j];\n"
       << "      }\n"
       << "    };\n"
       << "    constexpr int STEP = NUM_WAVES * TOK_W;\n"
       << "    int k0_t = k_beg + wid * TOK_W + sub_id;\n"
       << "    auto ld_kv = [&](int ki, " << vreg_t << " &ku, " << vreg_t << " &vu) __attribute__((always_inline)) {\n"
       << "      int64_t off = kv_base + int64_t(ki) * D + d_off;\n"
       << "      ku = *reinterpret_cast<const " << vreg_t << "*>(__builtin_assume_aligned(&k_cache_ptr[off], " << (vec_e * 2) << "));\n"
       << "      vu = *reinterpret_cast<const " << vreg_t << "*>(__builtin_assume_aligned(&v_cache_ptr[off], " << (vec_e * 2) << "));\n"
       << "    };\n"
       << "    if (k0_t < k_end) {\n"
       << "      " << vreg_t << " ku_cur, vu_cur; ld_kv(k0_t, ku_cur, vu_cur);\n"
       << "      #pragma nounroll\n"
       << "      for (int kn = k0_t + STEP; kn < k_end; kn += STEP) {\n"
       << "        " << vreg_t << " ku_nxt, vu_nxt; ld_kv(kn, ku_nxt, vu_nxt);\n"
       << "        __builtin_amdgcn_sched_barrier(0);\n"
       << "        process_tok(ku_cur, vu_cur);\n"
       << "        ku_cur = ku_nxt; vu_cur = vu_nxt;\n"
       << "      }\n"
       << "      process_tok(ku_cur, vu_cur);\n"
       << "    }\n"
       << "    #pragma unroll\n    for (int g = 0; g < G_CHUNK; ++g) {\n"
       << "      for (int off_s = 32; off_s >= SUB_T; off_s >>= 1) {\n"
       << "        float om = __shfl_xor(m_i[g], off_s, 64), ol = __shfl_xor(l_i[g], off_s, 64), nm = fmaxf(m_i[g], om);\n"
       << "        float as = (m_i[g] > -1e29f) ? " << exp_fn << "(m_i[g] - nm) : 0.0f;\n"
       << "        float ao = (om > -1e29f) ? " << exp_fn << "(om - nm) : 0.0f;\n"
       << "        l_i[g] = l_i[g] * as + ol * ao; m_i[g] = nm;\n"
       << "        #pragma unroll\n        for (int j = 0; j < VEC_E; ++j) ov[g][j] = ov[g][j] * as + __shfl_xor(ov[g][j], off_s, 64) * ao;\n"
       << "      }\n    }\n";
    if (nw == 1) {
      os << "    if (sub_id == 0) {\n      #pragma unroll\n      for (int g = 0; g < G_CHUNK; ++g) if (g < g_cnt) {\n"
         << "        int64_t p_off = (int64_t(b) * h_q + hq_base + g0 + g) * num_splits + sp;\n"
         << "        if (lane == 0) partial_lse_ptr[p_off] = (l_i[g] > 0.0f) ? (" << (sc.use_fast_exp2 ? "m_i[g] * LN2" : "m_i[g]") << " + logf(l_i[g])) : -1e30f;\n"
         << "        float inv_l = (l_i[g] > 0.0f) ? (1.0f / l_i[g]) : 0.0f;\n";
      emit_f4_store(os, "(partial_o_ptr + p_off * D)", static_cast<int>(vec_e), "ov[g]", "*inv_l");
      os << "      }\n    }\n";
    } else {
      os << "    if (sub_id == 0) {\n      #pragma unroll\n      for (int g = 0; g < G_CHUNK; ++g) if (g < g_cnt) {\n"
         << "        if (lane == 0) { wm_buf[wid][g] = m_i[g]; wl_buf[wid][g] = l_i[g]; }\n";
      emit_f4_store(os, "s_reduce[wid][g]", static_cast<int>(vec_e), "ov[g]", "");
      os << "      }\n    }\n    __syncthreads();\n"
         << "    if (sub_id == 0) for (int g = wid; g < g_cnt; g += NUM_WAVES) {\n"
         << "      float gm = wm_buf[0][g]; for (int w = 1; w < NUM_WAVES; ++w) gm = fmaxf(gm, wm_buf[w][g]);\n"
         << "      float gl = 0.0f, aw[NUM_WAVES];\n"
         << "      for (int w = 0; w < NUM_WAVES; ++w) { aw[w] = (wm_buf[w][g] > -1e29f) ? " << exp_fn << "(wm_buf[w][g] - gm) : 0.0f; gl += wl_buf[w][g] * aw[w]; }\n"
         << "      int64_t p_off = (int64_t(b) * h_q + hq_base + g0 + g) * num_splits + sp;\n"
         << "      if (lane == 0) partial_lse_ptr[p_off] = (gl > 0.0f) ? (" << (sc.use_fast_exp2 ? "gm * LN2" : "gm") << " + logf(gl)) : -1e30f;\n"
         << "      float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f; float4 s0{0,0,0,0};\n"
         << (vec_e == 8 ? "      float4 s1{0,0,0,0};\n" : "")
         << "      for (int w = 0; w < NUM_WAVES; ++w) {\n"
         << "        float4 r0 = *reinterpret_cast<const float4*>(&s_reduce[w][g][d_off]); s0.x += r0.x*aw[w]; s0.y += r0.y*aw[w]; s0.z += r0.z*aw[w]; s0.w += r0.w*aw[w];\n"
         << (vec_e == 8 ? "        float4 r1 = *reinterpret_cast<const float4*>(&s_reduce[w][g][d_off + 4]); s1.x += r1.x*aw[w]; s1.y += r1.y*aw[w]; s1.z += r1.z*aw[w]; s1.w += r1.w*aw[w];\n" : "")
         << "      }\n"
         << "      *reinterpret_cast<float4*>(&partial_o_ptr[p_off * D + d_off]) = float4{s0.x*inv_l, s0.y*inv_l, s0.z*inv_l, s0.w*inv_l};\n"
         << (vec_e == 8 ? "      *reinterpret_cast<float4*>(&partial_o_ptr[p_off * D + d_off + 4]) = float4{s1.x*inv_l, s1.y*inv_l, s1.z*inv_l, s1.w*inv_l};\n" : "")
         << "    }\n    if (g0 + G_CHUNK < G) __syncthreads();\n";
    }
    os << "  }\n}\n";
  } else {
    const std::string f_read = is_bf16 ? "bf16_to_f32" : "float";
    os << "  __shared__ float s_fb[NUM_WAVES * D], wm_fb[NUM_WAVES], wl_fb[NUM_WAVES];\n"
       << "  constexpr int ELEMS = (D + 63) / 64;\n"
       << "  for (int g = 0; g < G; ++g) {\n"
       << "    const int hq = hq_base + g; float qv[ELEMS], ov[ELEMS], m_i = -1e30f, l_i = 0.0f;\n"
       << "    for (int i = 0; i < ELEMS; ++i) { int dc = lane + i * 64; qv[i] = (dc < D) ? " << f_read << "(q_ptr[(int64_t(b) * h_q + hq) * D + dc]) : 0.0f; ov[i] = 0.0f; }\n"
       << "    for (int k = k_beg + wid; k < k_end; k += NUM_WAVES) {\n"
       << "      float dot = 0.0f; const int64_t off = kv_base + int64_t(k) * D;\n"
       << "      for (int i = 0; i < ELEMS; ++i) { int dc = lane + i * 64; if (dc < D) dot += qv[i] * " << f_read << "(k_cache_ptr[off + dc]); }\n"
       << "      dot = wave64_sum(dot) * QK_SCALE; float mn = fmaxf(m_i, dot), alpha = (m_i > -1e29f) ? " << exp_fn << "(m_i - mn) : 0.0f, p = " << exp_fn << "(dot - mn);\n"
       << "      l_i = l_i * alpha + p; m_i = mn;\n"
       << "      for (int i = 0; i < ELEMS; ++i) { int dc = lane + i * 64; if (dc < D) ov[i] = ov[i] * alpha + p * " << f_read << "(v_cache_ptr[off + dc]); }\n"
       << "    }\n"
       << "    if (lane == 0) { wm_fb[wid] = m_i; wl_fb[wid] = l_i; }\n"
       << "    for (int i = 0; i < ELEMS; ++i) { int dc = lane + i * 64; if (dc < D) s_fb[wid * D + dc] = ov[i]; }\n"
       << "    __syncthreads();\n"
       << "    if (wid == 0) {\n"
       << "      float gm = wm_fb[0]; for (int w = 1; w < NUM_WAVES; ++w) gm = fmaxf(gm, wm_fb[w]);\n"
       << "      float gl = 0.0f, a[NUM_WAVES];\n"
       << "      for (int w = 0; w < NUM_WAVES; ++w) { a[w] = (wm_fb[w] > -1e29f) ? " << exp_fn << "(wm_fb[w] - gm) : 0.0f; gl += wl_fb[w] * a[w]; }\n"
       << "      int64_t p_off = (int64_t(b) * h_q + hq) * num_splits + sp;\n"
       << "      if (lane == 0) partial_lse_ptr[p_off] = (gl > 0.0f) ? (" << (sc.use_fast_exp2 ? "gm * LN2" : "gm") << " + logf(gl)) : -1e30f;\n"
       << "      float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;\n"
       << "      for (int i = 0; i < ELEMS; ++i) { int dc = lane + i * 64; if (dc < D) { float s = 0.0f; for (int w = 0; w < NUM_WAVES; ++w) s += s_fb[w * D + dc] * a[w]; partial_o_ptr[p_off * D + dc] = s * inv_l; } }\n"
       << "    }\n    __syncthreads();\n  }\n}\n";
  }

  TranslateResult tr;
  tr.ok = true;
  tr.hip_source = os.str();
  tr.backend_path = sc.use_gqa_group_coschedule
                        ? "hip_gqa_decode_coschedule_wave64"
                        : "hip_gqa_decode_wave64";
  tr.launch_spec = build_launch_spec(mod, spec, tr.backend_path);
  return tr;
}

TranslateResult emit_gqa_decode_combine(const AmdModuleIR &mod,
                                        const AttnEmitSpec &es,
                                        const AmdTargetSpec &spec) {
  const auto &sc = mod.schedule;
  const bool is_bf16 = (es.dtype == "bf16");
  const std::string ctype = is_bf16 ? "uint16_t" : "_Float16";
  const std::string exp_fn = sc.use_fast_exp2 ? "tenon_fast_exp2" : "exp2f";

  std::ostringstream os;
  os << hip_kernel_preamble(mod, spec);
  emit_attn_helpers(os, sc.use_fast_exp2, false, false);
  os << "extern \"C\" __global__ __launch_bounds__(" << sc.block_x << ") void "
     << mod.kernel_name << "(" << hip_param_decl(mod) << ") {\n";
  emit_mut_alias_if_missing(os, mod, "partial_o_ptr", "const float*", es.p_po);
  emit_mut_alias_if_missing(os, mod, "partial_lse_ptr", "const float*", es.p_plse);
  emit_mut_alias_if_missing(os, mod, "out_ptr", ctype + "*", es.p_out);
  emit_alias_if_missing(os, mod, "bh", "int", es.bh_comb_expr);
  emit_alias_if_missing(os, mod, "num_splits", "int", es.num_splits_expr);
  emit_alias_if_missing(os, mod, "d", "int", es.d_comb_expr);
  os << "  const int bh_i = blockIdx.x, tid = threadIdx.x;\n"
     << "  if (bh_i >= bh) return;\n";
  if (sc.num_waves == 1 && sc.vec_load_elems == 4) {
    os << "  if (num_splits <= 64 && d <= 128 && (d & 3) == 0 && "
       << "(reinterpret_cast<uintptr_t>(partial_o_ptr) & 15) == 0 && (reinterpret_cast<uintptr_t>(out_ptr) & 7) == 0) {\n"
       << "    float lse = (tid < num_splits) ? float(partial_lse_ptr[int64_t(bh_i) * num_splits + tid]) : -1e30f, gm = wave64_max(lse);\n"
       << "    float we_ = " << exp_fn << "((lse - gm) * 1.4426950408889634f), w = (tid < num_splits && lse > -1e29f) ? we_ : 0.0f;\n"
       << "    float inv = __builtin_amdgcn_rcpf(fmaxf(wave64_sum(w), 1e-30f));\n"
       << "    float w_norm = w * inv;\n"
       << "    const int sub_id = tid >> 5, l32 = tid & 31, d_off = l32 * 4;\n"
       << "    float4 acc{0,0,0,0};\n"
       << "    if (d_off < d) {\n"
       << "      for (int sp = sub_id; sp < num_splits; sp += 2) {\n"
       << "        float ws = __shfl(w_norm, sp, 64);\n"
       << "        float4 po = *reinterpret_cast<const float4*>(&partial_o_ptr[(int64_t(bh_i) * num_splits + sp) * d + d_off]);\n"
       << "        acc.x += ws * po.x; acc.y += ws * po.y; acc.z += ws * po.z; acc.w += ws * po.w;\n"
       << "      }\n"
       << "    }\n"
       << "    acc.x += __shfl_xor(acc.x, 32, 64); acc.y += __shfl_xor(acc.y, 32, 64);\n"
       << "    acc.z += __shfl_xor(acc.z, 32, 64); acc.w += __shfl_xor(acc.w, 32, 64);\n"
       << "    if (sub_id == 0 && d_off < d) {\n";
    if (is_bf16) {
      os << "      uint32_t u0 = uint32_t(f32_to_bf16(acc.x)) | (uint32_t(f32_to_bf16(acc.y)) << 16);\n"
         << "      uint32_t u1 = uint32_t(f32_to_bf16(acc.z)) | (uint32_t(f32_to_bf16(acc.w)) << 16);\n";
    } else {
      os << "      _Float16 h0(acc.x), h1(acc.y), h2(acc.z), h3(acc.w);\n"
         << "      uint32_t u0 = uint32_t(*reinterpret_cast<const uint16_t*>(&h0)) | (uint32_t(*reinterpret_cast<const uint16_t*>(&h1)) << 16);\n"
         << "      uint32_t u1 = uint32_t(*reinterpret_cast<const uint16_t*>(&h2)) | (uint32_t(*reinterpret_cast<const uint16_t*>(&h3)) << 16);\n";
    }
    os << "      *reinterpret_cast<uint2*>(&out_ptr[int64_t(bh_i) * d + d_off]) = uint2{u0, u1};\n"
       << "    }\n    return;\n  }\n";
  } else if (sc.num_waves == 4 && sc.vec_load_elems == 4) {
    os << "  if (num_splits <= 64 && d <= 128 && (d & 3) == 0 && "
       << "(reinterpret_cast<uintptr_t>(partial_o_ptr) & 15) == 0 && (reinterpret_cast<uintptr_t>(out_ptr) & 7) == 0) {\n"
       << "    __shared__ float s_w[64]; __shared__ float4 s_acc[8][32];\n"
       << "    if (tid < 64) {\n"
       << "      float lse = (tid < num_splits) ? float(partial_lse_ptr[int64_t(bh_i) * num_splits + tid]) : -1e30f, gm = wave64_max(lse);\n"
       << "      float we_ = " << exp_fn << "((lse - gm) * 1.4426950408889634f), w = (tid < num_splits && lse > -1e29f) ? we_ : 0.0f;\n"
       << "      float inv = 1.0f / fmaxf(wave64_sum(w), 1e-30f);\n"
       << "      if (tid < num_splits) s_w[tid] = w * inv;\n"
       << "    }\n    __syncthreads();\n"
       << "    const int sub_id = tid >> 5, l32 = tid & 31, d_off = l32 * 4; float4 acc{0,0,0,0};\n"
       << "    if (d_off < d) for (int sp = sub_id; sp < num_splits; sp += 8) {\n"
       << "      float ws = s_w[sp]; float4 po = *reinterpret_cast<const float4*>(&partial_o_ptr[(int64_t(bh_i) * num_splits + sp) * d + d_off]);\n"
       << "      acc.x += ws * po.x; acc.y += ws * po.y; acc.z += ws * po.z; acc.w += ws * po.w;\n"
       << "    }\n    s_acc[sub_id][l32] = acc; __syncthreads();\n"
       << "    if (sub_id == 0 && d_off < d) {\n"
       << "      float4 t{0,0,0,0};\n"
       << "      #pragma unroll\n      for (int s = 0; s < 8; ++s) { float4 v = s_acc[s][l32]; t.x += v.x; t.y += v.y; t.z += v.z; t.w += v.w; }\n";
    if (is_bf16) {
      os << "      uint32_t u0 = uint32_t(f32_to_bf16(t.x)) | (uint32_t(f32_to_bf16(t.y)) << 16);\n"
         << "      uint32_t u1 = uint32_t(f32_to_bf16(t.z)) | (uint32_t(f32_to_bf16(t.w)) << 16);\n";
    } else {
      os << "      _Float16 h0(t.x), h1(t.y), h2(t.z), h3(t.w);\n"
         << "      uint32_t u0 = uint32_t(*reinterpret_cast<const uint16_t*>(&h0)) | (uint32_t(*reinterpret_cast<const uint16_t*>(&h1)) << 16);\n"
         << "      uint32_t u1 = uint32_t(*reinterpret_cast<const uint16_t*>(&h2)) | (uint32_t(*reinterpret_cast<const uint16_t*>(&h3)) << 16);\n";
    }
    os << "      *reinterpret_cast<uint2*>(&out_ptr[int64_t(bh_i) * d + d_off]) = uint2{u0, u1};\n"
       << "    }\n    return;\n  }\n";
  }
  os << "  float gm = -1e30f, gsum = 0.0f;\n"
     << "  for (int sp = 0; sp < num_splits; ++sp) gm = fmaxf(gm, float(partial_lse_ptr[int64_t(bh_i) * num_splits + sp]));\n"
     << "  for (int sp = 0; sp < num_splits; ++sp) { float lse = float(partial_lse_ptr[int64_t(bh_i) * num_splits + sp]); gsum += (lse > -1e29f) ? expf(lse - gm) : 0.0f; }\n"
     << "  float inv = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;\n"
     << "  for (int dc = tid; dc < d; dc += " << sc.block_x << ") {\n"
     << "    float acc = 0.0f;\n"
     << "    for (int sp = 0; sp < num_splits; ++sp) {\n"
     << "      int64_t off = int64_t(bh_i) * num_splits + sp; float lse = float(partial_lse_ptr[off]);\n"
     << "      if (lse > -1e29f) acc += expf(lse - gm) * float(partial_o_ptr[off * d + dc]);\n"
     << "    }\n"
     << "    out_ptr[int64_t(bh_i) * d + dc] = "
     << (is_bf16 ? "f32_to_bf16(acc * inv)" : (ctype + "(acc * inv)")) << ";\n"
     << "  }\n}\n";

  TranslateResult tr;
  tr.ok = true;
  tr.hip_source = os.str();
  tr.backend_path = "hip_gqa_decode_combine_wave64";
  tr.launch_spec = build_launch_spec(mod, spec, tr.backend_path);
  return tr;
}

} // namespace

std::optional<TranslateResult> try_emit_structured_attn_func(
    mlir::func::FuncOp entry, const AmdTargetSpec &spec,
    const CompileOptions &opts) {
  (void)opts;
  if (!entry)
    return std::nullopt;
  auto online_plan = entry->getAttrOfType<DictionaryAttr>("amd.online_attn_plan");
  if (!online_plan)
    return std::nullopt;

  auto duality = entry->getAttrOfType<DictionaryAttr>("amd.mfma_duality");
  auto sparse = entry->getAttrOfType<DictionaryAttr>("amd.sparse_prune_plan");
  auto cosched = entry->getAttrOfType<DictionaryAttr>("amd.gqa_coschedule");

  AmdModuleIR mod;
  mod.kernel_name = entry.getName().str();
  mod.mlir_bridge_active = true;

  auto arg_names = entry->getAttrOfType<ArrayAttr>("tenon.arg_names");
  for (unsigned i = 0; i < entry.getNumArguments(); ++i) {
    BlockArgument arg = entry.getArgument(i);
    ParamIR p;
    p.arg_index = static_cast<int32_t>(i);
    if (auto nm = entry.getArgAttrOfType<StringAttr>(i, "tenon.name")) {
      p.name = nm.getValue().str();
    } else if (arg_names && i < arg_names.size()) {
      if (auto sa = mlir::dyn_cast<StringAttr>(arg_names[i]))
        p.name = sa.getValue().str();
    }
    if (p.name.empty())
      p.name = "arg" + std::to_string(i);
    Type ty = arg.getType();
    p.is_pointer = mlir::isa<MemRefType, UnrankedMemRefType>(ty);
    p.dtype = to_scalar_dtype(ty);
    p.is_constexpr = false;
    if (auto al = entry.getArgAttrOfType<IntegerAttr>(i, "tenon.alignment"))
      p.alignment = static_cast<int32_t>(al.getInt());
    else if (auto al2 = entry.getArgAttrOfType<IntegerAttr>(i, "tenon.align"))
      p.alignment = static_cast<int32_t>(al2.getInt());
    else if (auto dv = entry.getArgAttrOfType<IntegerAttr>(i, "tenon.divisibility"))
      p.alignment = static_cast<int32_t>(dv.getInt());
    else
      p.alignment = elem_bytes_of(ty);
    (void)is_arg_writable(arg);
    mod.params.push_back(std::move(p));
  }

  AttnEmitSpec es;
  es.kind = dict_str(online_plan, "kind", "flash_attn");
  es.dtype = dict_str(online_plan, "dtype", "f16");
  es.head_dim = dict_i64(online_plan, "head_dim", 128);
  es.causal = dict_bool(sparse ? sparse : online_plan, "causal", false);
  es.causal_offset = dict_i64(sparse ? sparse : online_plan, "causal_offset", 0);
  es.has_window = dict_bool(sparse ? sparse : online_plan, "has_window", false);
  es.window_const = dict_i64(sparse ? sparse : online_plan, "window_const", -1);
  es.window_expr = dict_str(sparse ? sparse : online_plan, "window_str", "-1");
  if (es.window_expr.empty())
    es.window_expr = "-1";
  es.has_softcap = dict_bool(sparse ? sparse : online_plan, "has_softcap", false);
  es.softcap_val = dict_f64(sparse ? sparse : online_plan, "softcap_val", 0.0);
  es.softcap_expr = dict_str(sparse ? sparse : online_plan, "softcap_str", "0.0f");
  if (es.softcap_expr.empty())
    es.softcap_expr = "0.0f";
  es.has_alibi = dict_bool(sparse ? sparse : online_plan, "has_alibi", false);
  es.alibi_before_softcap =
      dict_bool(sparse ? sparse : online_plan, "alibi_before_softcap", false);
  es.is_block_sparse =
      dict_bool(sparse ? sparse : online_plan, "is_block_sparse", false);
  es.scale_val = dict_f64(online_plan, "scale_val", 1.0);
  es.scale_expr = dict_str(online_plan, "scale_str", hip_float_lit(es.scale_val));
  es.kv_group_expr = dict_str(online_plan, "kv_group_str", "1");
  es.kv_group_const = dict_i64(online_plan, "kv_group_const", 1);
  es.lq_expr = dict_str(online_plan, "lq_expr", "Lq");
  es.lkv_expr = dict_str(online_plan, "lkv_expr", "Lkv");
  es.bh_expr = dict_str(online_plan, "bh_expr", "gridDim.y");
  es.hq_expr = dict_str(online_plan, "hq_expr", "1");
  es.grid_mode = dict_str(online_plan, "grid_mode", "m_bh");

  es.b_cnt_expr = dict_str(online_plan, "b_cnt_expr", "b_cnt");
  es.h_q_expr = dict_str(online_plan, "h_q_expr", "h_q");
  es.h_kv_expr = dict_str(online_plan, "h_kv_expr", "h_kv");
  es.lkv_dec_expr = dict_str(online_plan, "lkv_expr", "lkv");
  es.num_splits_expr = dict_str(online_plan, "num_splits_expr", "num_splits");
  es.bh_comb_expr = dict_str(online_plan, "bh_expr", "bh");
  es.d_comb_expr = dict_str(online_plan, "d_expr", std::to_string(es.head_dim));

  es.p_q = resolve_ptr_name(mod, dict_i64(online_plan, "arg_q", -1), "q_ptr");
  es.p_k = resolve_ptr_name(mod, dict_i64(online_plan, "arg_k", -1), "k_ptr");
  es.p_v = resolve_ptr_name(mod, dict_i64(online_plan, "arg_v", -1), "v_ptr");
  es.p_o = resolve_ptr_name(mod, dict_i64(online_plan, "arg_o", -1), "o_ptr");
  es.p_alibi = resolve_ptr_name(mod, dict_i64(online_plan, "arg_alibi", -1), "alibi_ptr");
  es.p_indptr = resolve_ptr_name(mod, dict_i64(online_plan, "arg_indptr", -1), "block_indptr_ptr");
  es.p_indices = resolve_ptr_name(mod, dict_i64(online_plan, "arg_indices", -1), "block_indices_ptr");
  es.p_po = resolve_ptr_name(mod, dict_i64(online_plan, "arg_po", -1), "partial_o_ptr");
  es.p_plse = resolve_ptr_name(mod, dict_i64(online_plan, "arg_plse", -1), "partial_lse_ptr");
  es.p_out = resolve_ptr_name(mod, dict_i64(online_plan, "arg_out", -1), "out_ptr");

  AmdScheduleIR &sc = mod.schedule;
  sc.arch = std::string(spec.arch_name);
  sc.op_kind = es.kind;
  sc.dtype = (es.dtype == "bf16") ? "bf16_f32" : "f16_f32";
  sc.bk = es.head_dim;

  if (es.kind == "gqa_decode_combine") {
    mod.op_kind = HighLevelOpKind::GqaDecodeCombine;
    sc.bm = 1;
    sc.bn = 1;
    sc.num_waves = dict_i64(cosched, "num_waves", 1);
    sc.waves_m = 1;
    sc.waves_n = sc.num_waves;
    sc.block_x = dict_i64(cosched, "block_x", sc.num_waves * spec.wave_size);
    sc.stages = 1;
    sc.lds_bytes = std::min<int64_t>(spec.occupancy_cliff_bytes,
                                     dict_i64(cosched, "lds_bytes", 0));
    sc.vec_load_elems = dict_i64(cosched, "vec_load_elems", 4);
    sc.use_fast_exp2 = dict_bool(cosched, "use_fast_exp2", true);
    sc.use_gqa_group_coschedule =
        dict_bool(cosched, "use_gqa_group_coschedule", true);
    sc.attn_waves_per_eu = dict_i64(cosched, "waves_per_eu", 2);
    sc.within_occupancy_cliff = (sc.lds_bytes <= spec.occupancy_cliff_bytes);
    return emit_gqa_decode_combine(mod, es, spec);
  }

  if (es.kind == "gqa_decode") {
    mod.op_kind = HighLevelOpKind::GqaDecode;
    sc.bm = 16;
    sc.bn = 64;
    sc.num_waves = dict_i64(cosched, "num_waves", 1);
    sc.waves_m = 1;
    sc.waves_n = sc.num_waves;
    sc.block_x = dict_i64(cosched, "block_x", sc.num_waves * spec.wave_size);
    sc.stages = 1;
    sc.lds_bytes = std::min<int64_t>(spec.occupancy_cliff_bytes,
                                     dict_i64(cosched, "lds_bytes", 0));
    sc.vec_load_elems = dict_i64(cosched, "vec_load_elems", 8);
    sc.gqa_sub_t = dict_i64(cosched, "gqa_sub_t", 16);
    sc.use_fast_exp2 = dict_bool(cosched, "use_fast_exp2", true);
    sc.use_gqa_group_coschedule =
        dict_bool(cosched, "use_gqa_group_coschedule", true);
    sc.attn_waves_per_eu = dict_i64(cosched, "waves_per_eu", 2);
    sc.within_occupancy_cliff = (sc.lds_bytes <= spec.occupancy_cliff_bytes);
    return emit_gqa_decode(mod, es, spec);
  }

  mod.op_kind = (es.kind == "sparse_attn") ? HighLevelOpKind::SparseAttention
                                           : HighLevelOpKind::FlashAttention;
  sc.use_attn_duality = dict_bool(duality, "use_attn_duality", true);
  sc.mfma_m = dict_i64(duality, "mfma_m", 16);
  sc.mfma_n = dict_i64(duality, "mfma_n", 16);
  sc.mfma_k = dict_i64(duality, "mfma_k", 16);
  sc.atom_id = dict_str(duality, "atom_id", std::string(spec.mfma_f16_atom));
  sc.mfma_intrinsic =
      dict_str(duality, "mfma_intrinsic", std::string(spec.mfma_f16_intrinsic));
  sc.bm = dict_i64(duality, "bm", 64);
  sc.bn = dict_i64(duality, "bn", 64);
  sc.num_waves = dict_i64(duality, "num_waves", 4);
  sc.waves_m = sc.num_waves;
  sc.waves_n = 1;
  sc.block_x = dict_i64(duality, "block_x", sc.num_waves * spec.wave_size);
  sc.stages = dict_i64(duality, "stages", 1);
  const int64_t lds_cap = (sc.num_waves >= 8)
                              ? spec.hard_lds_bytes
                              : spec.occupancy_cliff_bytes;
  sc.lds_bytes = std::min<int64_t>(lds_cap,
                                   dict_i64(duality, "lds_bytes", 32768));
  sc.pad_elems = dict_i64(duality, "pad_elems", 0);
  sc.swizzle_mode = dict_str(duality, "swizzle_mode", "xor8");
  sc.use_fast_exp2 = dict_bool(duality, "use_fast_exp2", true);
  sc.use_pipeline = dict_bool(duality, "use_pipeline", true);
  sc.use_reg_double_buf = dict_bool(duality, "use_reg_double_buf", true);
  sc.use_sched_barrier = dict_bool(duality, "use_sched_barrier", true);
  sc.vec_load_elems = dict_i64(duality, "vec_load_elems", 8);
  sc.vec_store_elems = dict_i64(duality, "vec_store_elems", 4);
  sc.sched_rounds = dict_i64(duality, "sched_rounds", 1);
  sc.attn_waves_per_eu = dict_i64(duality, "waves_per_eu", 2);
  sc.use_interior_unmasked =
      dict_bool(sparse, "use_interior_unmasked", true);
  sc.use_xcd_swizzle = dict_bool(cosched, "use_xcd_swizzle", false);
  sc.within_occupancy_cliff = (sc.lds_bytes <= spec.occupancy_cliff_bytes);

  return emit_flash_attn_prefill(mod, es, spec);
}

} // namespace tenon::amd::detail
#endif
