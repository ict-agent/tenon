#pragma once

// Standalone device helper header for Ascend 950DT (dav-3510).
// Depends exclusively on CANN 9.3.0 c_api and simt_api headers.

#include "c_api/asc_simd.h"
#include "simt_api/asc_bf16.h"
#include "simt_api/asc_fp16.h"
#include "simt_api/asc_simt.h"
#include "simt_api/device_warp_functions.h"

namespace phylon::dav3510 {

// Hardware architectural constants for Ascend 950DT (dav-3510).
inline constexpr uint32_t kL1Bytes = 524288u;        // 512 KiB L1 (__cbuf__)
inline constexpr uint32_t kL0ABytes = 65536u;        // 64 KiB L0A (__ca__)
inline constexpr uint32_t kL0BBytes = 65536u;        // 64 KiB L0B (__cb__)
inline constexpr uint32_t kL0CBytes = 262144u;       // 256 KiB L0C (__cc__)
inline constexpr uint32_t kUbTotalBytes = 253952u;   // 248 KiB UB (__ubuf__)
inline constexpr uint32_t kSimtMaxDynUbBytes = 221184u; // 216 KiB max SHMEM_SZ for __simt_vf__
inline constexpr uint32_t kDataBlockBytes = 32u;
inline constexpr uint32_t kFractalRows = 16u;
inline constexpr uint32_t kAicCount = 32u;
inline constexpr uint32_t kAivCount = 64u;
inline constexpr uint32_t kAivPerAic = 2u;
inline constexpr uint64_t kIntraSubBlockStride = 16ull;

// ---------------------------------------------------------------------------
// Pipe & Cross-Core Synchronization Primitives
// ---------------------------------------------------------------------------

__aicore__ inline void sync_notify(pipe_t src, pipe_t dst, uint8_t event_id) {
  asc_sync_notify(src, dst, static_cast<event_t>(event_id));
}

__aicore__ inline void sync_wait(pipe_t src, pipe_t dst, uint8_t event_id) {
  asc_sync_wait(src, dst, static_cast<event_t>(event_id));
}

__aicore__ inline void sync_pipe(pipe_t pipe) {
  asc_sync_pipe(pipe);
}

__aicore__ inline void lock_l0(pipe_t pipe, uint8_t mutex_id) {
  asc_lock(pipe, mutex_id, ASC_LOCK_BLOCK);
}

__aicore__ inline void unlock_l0(pipe_t pipe, uint8_t mutex_id) {
  asc_unlock(pipe, mutex_id, ASC_LOCK_BLOCK);
}

__aicore__ inline void intra_arrive(pipe_t pipe, uint64_t sync_id) {
  asc_sync_intra_arrive(pipe, sync_id);
}

__aicore__ inline void intra_wait(pipe_t pipe, uint64_t sync_id) {
  asc_sync_intra_wait(pipe, sync_id);
}

// On __mix__(1, 2), AIC sync IDs [0..15] pair with AIV sub-block 0 and
// [16..31] pair with AIV sub-block 1 (using base_id on each AIV).
__aicore__ inline void aic_signal_both_aivs(pipe_t pipe, uint64_t base_id) {
  asc_sync_intra_arrive(pipe, base_id);
  asc_sync_intra_arrive(pipe, base_id + kIntraSubBlockStride);
}

__aicore__ inline void aic_wait_both_aivs(pipe_t pipe, uint64_t base_id) {
  asc_sync_intra_wait(pipe, base_id);
  asc_sync_intra_wait(pipe, base_id + kIntraSubBlockStride);
}

// ---------------------------------------------------------------------------
// GM -> L1 Fractal Loads (ND2NZ and DN2NZ)
// ---------------------------------------------------------------------------

template <typename T>
__aicore__ inline void gm2l1_nd2nz(
    __cbuf__ T* dst_l1,
    __gm__ T* src_gm,
    uint16_t rows,
    uint32_t cols,
    uint64_t src_row_stride_elems,
    asc_load_l2_cache_mode l2_mode = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM) {
  const uint16_t nz_c0_stride = static_cast<uint16_t>(((rows + 15u) / 16u) * 16u);
  asc_set_gm2l1_nz_para(1, 1, nz_c0_stride, 0);
  asc_copy_gm2l1_nd2nz(
      dst_l1,
      src_gm,
      src_row_stride_elems * sizeof(T),
      l2_mode,
      rows,
      cols,
      0,
      false);
}

// Loads a [rows x cols] sub-block into a larger NZ matrix whose Z-column stride is
// `dst_nz_c0_stride` rows (e.g. packing four 64-row CSR blocks into [256 x 128] NZ
// at dst_l1 + j * 64 * 16 with dst_nz_c0_stride = 256).
template <typename T>
__aicore__ inline void gm2l1_nd2nz_strided(
    __cbuf__ T* dst_l1,
    __gm__ T* src_gm,
    uint16_t rows,
    uint32_t cols,
    uint64_t src_row_stride_elems,
    uint16_t dst_nz_c0_stride,
    asc_load_l2_cache_mode l2_mode = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM) {
  asc_set_gm2l1_nz_para(1, 1, dst_nz_c0_stride, 0);
  asc_copy_gm2l1_nd2nz(
      dst_l1,
      src_gm,
      src_row_stride_elems * sizeof(T),
      l2_mode,
      rows,
      cols,
      0,
      false);
}

// Loads a [rows x cols] row-major tile from GM into L1 transposed as [cols x rows] NZ.
// Used for NN matmul right-hand operand B[K, N] -> L1[N, K] NZ so gemm_l1 runs with TRANS_B=true.
template <typename T>
__aicore__ inline void gm2l1_dn2nz(
    __cbuf__ T* dst_l1,
    __gm__ T* src_gm,
    uint32_t rows_d,
    uint16_t cols_n,
    uint64_t src_row_stride_elems,
    asc_load_l2_cache_mode l2_mode = asc_load_l2_cache_mode::NOTALLOC_KEEP) {
  const uint16_t nz_c0_stride = static_cast<uint16_t>(((cols_n + 15u) / 16u) * 16u);
  asc_set_gm2l1_nz_para(1, 1, nz_c0_stride, 0);
  asc_copy_gm2l1_dn2nz(
      dst_l1,
      src_gm,
      src_row_stride_elems * sizeof(T),
      l2_mode,
      cols_n,
      rows_d,
      0,
      false);
}

// ---------------------------------------------------------------------------
// Double-Buffered L1 -> L0A/L0B -> L0C Cube Matmul (asc_mmad)
// ---------------------------------------------------------------------------

// Computes C_l0c[M, N] += A_l1[M, K] * op(B_l1)[K, N] using double-buffered L0A/L0B.
// Mutex IDs [lock_base, lock_base + 1] synchronize PIPE_MTE1 and PIPE_M across sub-K slices.
// When unit_flag == ENABLE_UPDATE, non-final sub-K chunks use ENABLE_KEEP and the final
// sub-K chunk releases the hardware unit flag for PIPE_FIX chaining.
template <int M, int K, int N, int K_SUB, bool TRANS_B, typename InT, typename AccumT = float>
__aicore__ inline void gemm_l1(
    __cc__ AccumT* dst_l0c,
    __cbuf__ InT* l1_a,
    __cbuf__ InT* l1_b,
    bool clear_accum,
    uint8_t lock_base = 0,
    asc_unit_flag_mode unit_flag = asc_unit_flag_mode::DISABLE) {
  constexpr int kC0 = static_cast<int>(kDataBlockBytes / sizeof(InT));
  constexpr int kFracN = static_cast<int>(kFractalRows);
  static_assert(K % K_SUB == 0, "K must be divisible by K_SUB");
  static_assert(K_SUB % kC0 == 0, "K_SUB must be a multiple of C0");
  static_assert(M % kFracN == 0, "M must be a multiple of 16");
  static_assert(N % kFracN == 0, "N must be a multiple of 16");

  constexpr int kSubKSteps = K / K_SUB;
  constexpr int kMStepA = M / kFracN;
  constexpr int kMStepB = N / kFracN;
  constexpr int kKStep = K_SUB / kC0;
  constexpr int kL0AStageElems = M * K_SUB;
  constexpr int kL0BStageElems = N * K_SUB;

  static_assert(static_cast<uint32_t>(2 * kL0AStageElems * sizeof(InT)) <= kL0ABytes,
                "Double-buffered L0A tile exceeds 64 KiB");
  static_assert(static_cast<uint32_t>(2 * kL0BStageElems * sizeof(InT)) <= kL0BBytes,
                "Double-buffered L0B tile exceeds 64 KiB");

  __ca__ InT* l0a_base = reinterpret_cast<__ca__ InT*>(0);
  __cb__ InT* l0b_base = reinterpret_cast<__cb__ InT*>(0);

  #pragma unroll
  for (int sk = 0; sk < kSubKSteps; ++sk) {
    const int slot = sk & 1;
    const uint8_t mid = static_cast<uint8_t>(lock_base + slot);
    // Fixed half-buffer slot stride (32 KiB each) prevents cross-GEMM L0 aliasing
    // when back-to-back contractions (e.g. FA2 QK^T and PV) have different stage sizes.
    constexpr int kL0AHalfElems = static_cast<int>((kL0ABytes / 2) / sizeof(InT));
    constexpr int kL0BHalfElems = static_cast<int>((kL0BBytes / 2) / sizeof(InT));
    __ca__ InT* l0a = l0a_base + slot * kL0AHalfElems;
    __cb__ InT* l0b = l0b_base + slot * kL0BHalfElems;

    asc_lock(PIPE_MTE1, mid, ASC_LOCK_BLOCK);
    asc_copy_l12l0a(l0a, l1_a, 0, static_cast<uint16_t>(sk * kKStep),
                    static_cast<uint8_t>(kMStepA), static_cast<uint8_t>(kKStep),
                    static_cast<int16_t>(kMStepA), static_cast<uint16_t>(kMStepA));

    if constexpr (TRANS_B) {
      asc_copy_l12l0b(l0b, l1_b, 0, static_cast<uint16_t>(sk * kKStep),
                      static_cast<uint8_t>(kMStepB), static_cast<uint8_t>(kKStep),
                      static_cast<int16_t>(kMStepB), static_cast<uint16_t>(kMStepB));
    } else {
      static_assert(sizeof(InT) == 2,
                    "L1->L0B transpose on dav-3510 is restricted to 16-bit types; use gm2l1_dn2nz for fp32");
      // B[K, N] in L1 NZ has src_stride = K/16 fractals between N-blocks.
      // L0B ZN expects K-major fractal layout: each K-block (16 rows) has mStepB
      // contiguous transposed N-fractals (16x16 = 256 b16 elems each).
      constexpr int kSrcStrideNN = K / kFracN;
      constexpr int kFracElems = kFracN * kC0;
      #pragma unroll
      for (int kk = 0; kk < kKStep; ++kk) {
        asc_copy_l12l0b_transpose(
            l0b + kk * kMStepB * kFracElems,
            l1_b,
            static_cast<uint16_t>(sk * kKStep + kk),
            0,
            1,
            static_cast<uint8_t>(kMStepB),
            static_cast<int16_t>(kSrcStrideNN),
            1);
      }
    }
    asc_unlock(PIPE_MTE1, mid, ASC_LOCK_BLOCK);

    asc_lock(PIPE_M, mid, ASC_LOCK_BLOCK);
    const bool is_first = (sk == 0);
    const bool is_last = (sk == kSubKSteps - 1);
    asc_unit_flag_mode step_uf = unit_flag;
    if (step_uf == asc_unit_flag_mode::ENABLE_UPDATE && !is_last) {
      step_uf = asc_unit_flag_mode::ENABLE_KEEP;
    }
    asc_mmad(dst_l0c, l0a, l0b,
             static_cast<uint16_t>(M), static_cast<uint16_t>(K_SUB), static_cast<uint16_t>(N),
             step_uf, true, false, clear_accum && is_first);
    asc_unlock(PIPE_M, mid, ASC_LOCK_BLOCK);
  }
}

// ---------------------------------------------------------------------------
// Fixpipe L0C -> GM and L0C -> UB Transfers
// ---------------------------------------------------------------------------

__aicore__ inline void l0c2gm_bf16(
    __gm__ bfloat16_t* dst_gm,
    __cc__ float* src_l0c,
    uint16_t m_size,
    uint16_t n_size,
    uint32_t dst_row_stride_elems,
    uint16_t src_l0c_rows,
    asc_store_l2_cache_mode l2_mode = asc_store_l2_cache_mode::NOTALLOC_CLEAN,
    asc_unit_flag_mode uf_mode = asc_unit_flag_mode::DISABLE,
    asc_relu_pre_mode relu_mode = asc_relu_pre_mode::NONE) {
  asc_set_l0c_copy_nz_para(1, 0, 0);
  asc_copy_l0c2gm(
      dst_gm,
      src_l0c,
      n_size,
      m_size,
      dst_row_stride_elems,
      src_l0c_rows,
      l2_mode,
      uf_mode,
      QuantMode_t::F322BF16,
      relu_mode,
      false,
      true,
      false,
      false);
}

__aicore__ inline void l0c2gm_f32(
    __gm__ float* dst_gm,
    __cc__ float* src_l0c,
    uint16_t m_size,
    uint16_t n_size,
    uint32_t dst_row_stride_elems,
    uint16_t src_l0c_rows,
    asc_store_l2_cache_mode l2_mode = asc_store_l2_cache_mode::NOTALLOC_CLEAN,
    asc_unit_flag_mode uf_mode = asc_unit_flag_mode::DISABLE,
    asc_relu_pre_mode relu_mode = asc_relu_pre_mode::NONE) {
  asc_set_l0c_copy_nz_para(1, 0, 0);
  asc_copy_l0c2gm(
      dst_gm,
      src_l0c,
      n_size,
      m_size,
      dst_row_stride_elems,
      src_l0c_rows,
      l2_mode,
      uf_mode,
      QuantMode_t::NoQuant,
      relu_mode,
      false,
      true,
      false,
      false);
}

__aicore__ inline void l0c2ub_f32(
    __ubuf__ float* dst_ub,
    __cc__ float* src_l0c,
    uint16_t m_size,
    uint16_t n_size,
    uint32_t dst_row_stride_elems,
    uint16_t src_l0c_rows,
    asc_dual_dst_mode dual_mode = asc_dual_dst_mode::DUAL_DST_SPLIT_M,
    int8_t sub_block_id = 0,
    asc_unit_flag_mode uf_mode = asc_unit_flag_mode::DISABLE,
    bool enable_nz2nd = true) {
  asc_set_l0c_copy_nz_para(1, 0, 0);
  asc_copy_l0c2ub(
      dst_ub,
      src_l0c,
      n_size,
      m_size,
      dst_row_stride_elems,
      src_l0c_rows,
      sub_block_id,
      dual_mode,
      uf_mode,
      QuantMode_t::NoQuant,
      asc_relu_pre_mode::NONE,
      false,
      enable_nz2nd,
      false,
      false);
}

__aicore__ inline void l0c2ub_bf16(
    __ubuf__ bfloat16_t* dst_ub,
    __cc__ float* src_l0c,
    uint16_t m_size,
    uint16_t n_size,
    uint32_t dst_row_stride_elems,
    uint16_t src_l0c_rows,
    asc_dual_dst_mode dual_mode = asc_dual_dst_mode::DUAL_DST_SPLIT_M,
    int8_t sub_block_id = 0,
    asc_unit_flag_mode uf_mode = asc_unit_flag_mode::DISABLE,
    bool enable_nz2nd = true) {
  asc_set_l0c_copy_nz_para(1, 0, 0);
  asc_copy_l0c2ub(
      dst_ub,
      src_l0c,
      n_size,
      m_size,
      dst_row_stride_elems,
      src_l0c_rows,
      sub_block_id,
      dual_mode,
      uf_mode,
      QuantMode_t::F322BF16,
      asc_relu_pre_mode::NONE,
      false,
      enable_nz2nd,
      false,
      false);
}

// ---------------------------------------------------------------------------
// GM <-> UB and UB -> L1 Vector Data Movement
// ---------------------------------------------------------------------------

template <typename T>
__aicore__ inline void gm2ub_1d(__ubuf__ T* dst_ub, __gm__ T* src_gm, uint32_t count_elems) {
  asc_copy_gm2ub_align(
      reinterpret_cast<__ubuf__ uint8_t*>(dst_ub),
      reinterpret_cast<__gm__ uint8_t*>(src_gm),
      static_cast<uint32_t>(count_elems * sizeof(T)));
}

template <typename T>
__aicore__ inline void gm2ub_2d(
    __ubuf__ T* dst_ub,
    __gm__ T* src_gm,
    uint32_t rows,
    uint32_t cols_elems,
    uint64_t src_row_stride_elems,
    uint32_t dst_row_stride_elems,
    asc_load_l2_cache_mode l2_mode = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM) {
  asc_copy_gm2ub_align(
      reinterpret_cast<__ubuf__ uint8_t*>(dst_ub),
      reinterpret_cast<__gm__ uint8_t*>(src_gm),
      rows,
      static_cast<uint32_t>(cols_elems * sizeof(T)),
      0,
      0,
      false,
      l2_mode,
      src_row_stride_elems * sizeof(T),
      static_cast<uint32_t>(dst_row_stride_elems * sizeof(T)));
}

template <typename T>
__aicore__ inline void ub2gm_1d(
    __gm__ T* dst_gm,
    __ubuf__ T* src_ub,
    uint32_t count_elems,
    asc_store_l2_cache_mode l2_mode = asc_store_l2_cache_mode::NOTALLOC_CLEAN) {
  asc_copy_ub2gm_align(
      reinterpret_cast<__gm__ uint8_t*>(dst_gm),
      reinterpret_cast<__ubuf__ uint8_t*>(src_ub),
      1,
      static_cast<uint32_t>(count_elems * sizeof(T)),
      l2_mode,
      0,
      0);
}

template <typename T>
__aicore__ inline void ub2gm_2d(
    __gm__ T* dst_gm,
    __ubuf__ T* src_ub,
    uint32_t rows,
    uint32_t cols_elems,
    uint64_t dst_row_stride_elems,
    uint32_t src_row_stride_elems,
    asc_store_l2_cache_mode l2_mode = asc_store_l2_cache_mode::NOTALLOC_CLEAN) {
  asc_copy_ub2gm_align(
      reinterpret_cast<__gm__ uint8_t*>(dst_gm),
      reinterpret_cast<__ubuf__ uint8_t*>(src_ub),
      rows,
      static_cast<uint32_t>(cols_elems * sizeof(T)),
      l2_mode,
      dst_row_stride_elems * sizeof(T),
      static_cast<uint32_t>(src_row_stride_elems * sizeof(T)));
}

__aicore__ inline void ub2l1_bytes(__cbuf__ void* dst_l1, __ubuf__ void* src_ub, uint32_t size_bytes) {
  asc_copy_ub2l1(dst_l1, src_ub, size_bytes);
}

__aicore__ inline void ub2l1_2d(
    __cbuf__ void* dst_l1,
    __ubuf__ void* src_ub,
    uint16_t burst_count,
    uint16_t burst_len_blocks,
    uint16_t src_gap_blocks,
    uint16_t dst_gap_blocks) {
  asc_copy_ub2l1(dst_l1, src_ub, burst_count, burst_len_blocks, src_gap_blocks, dst_gap_blocks);
}

// ---------------------------------------------------------------------------
// Dual Vector Engine Dispatch Helpers (SimtVF & SimdVF)
// ---------------------------------------------------------------------------

template <auto SimtFn, typename... Args>
__aicore__ inline void launch_simt(uint32_t num_threads, Args&&... args) {
  asc_vf_call<SimtFn>(cce::dim3(num_threads), args...);
}

template <auto SimdFn, typename... Args>
__aicore__ inline void launch_simd(Args&&... args) {
  asc_vf_call<SimdFn>(args...);
}

// Safe register-vector FP32 <-> BF16 load/store helpers for __simd_vf__.
// Note: asc_storealign_pack(__ubuf__ bfloat16_t*, ...) emits PK_B16 (16b->8b).
// Packing 64 EVEN-lane BF16 values from a 256B register into 128B requires PK_B32.
__simd_callee__ inline vector_float load_bf16_as_f32(
    __ubuf__ bfloat16_t* src, vector_bool mask32) {
  vector_bfloat16_t raw = asc_loadalign_unpack(src);
  return asc_bfloat162float(raw, mask32, ASC_POSITION_EVEN);
}

__simd_callee__ inline void store_f32_as_bf16(
    __ubuf__ bfloat16_t* dst, vector_float src, vector_bool mask32) {
  vector_bfloat16_t vbf = asc_float2bfloat16_rn(src, mask32, ASC_POSITION_EVEN);
  asc_storealign_pack(
      reinterpret_cast<__ubuf__ uint32_t*>(dst),
      reinterpret_cast<vector_uint32_t>(vbf),
      mask32);
}

__simd_callee__ inline vector_float load_f16_as_f32(
    __ubuf__ half* src, vector_bool mask32) {
  vector_half raw = asc_loadalign_unpack(src);
  return asc_half2float(raw, mask32, ASC_POSITION_EVEN);
}

__simd_callee__ inline void store_f32_as_f16(
    __ubuf__ half* dst, vector_float src, vector_bool mask32) {
  vector_half vh = asc_float2half_rn(src, mask32, ASC_POSITION_EVEN);
  asc_storealign_pack(
      reinterpret_cast<__ubuf__ uint32_t*>(dst),
      reinterpret_cast<vector_uint32_t>(vh),
      mask32);
}

// Intra-VF UB store-to-load memory barrier (prevents async VST/VLD RAW hazards
// when reading back UB addresses written earlier in the same __simd_vf__).
__simd_callee__ inline void mem_bar_vst_vld() {
  asc_mem_bar(VST_VLD);
}

// Convenience 2D L2 swizzle mapper for persistent Cube GEMM grids.
// Groups `group_m` consecutive M-tiles so B-tiles stay hot in the 128 MiB L2.
__aicore__ inline void swizzle_2d_tile(
    int32_t linear_id,
    int32_t tiles_m,
    int32_t tiles_n,
    int32_t group_m,
    int32_t& out_tm,
    int32_t& out_tn) {
  const int32_t tiles_per_group = group_m * tiles_n;
  const int32_t group_id = linear_id / tiles_per_group;
  const int32_t first_m = group_id * group_m;
  const int32_t actual_group_m = (first_m + group_m <= tiles_m) ? group_m : (tiles_m - first_m);
  const int32_t in_group = linear_id - group_id * tiles_per_group;
  out_tm = first_m + (in_group % actual_group_m);
  out_tn = in_group / actual_group_m;
}

}  // namespace phylon::dav3510
