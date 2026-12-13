"""JIT kernel primitives used by the FX inference frontend."""

from __future__ import annotations

import math
from typing import Any

import ascend950triton as a950
import ascend950triton.language as tl
from ascend950triton import jit, tlx

_CHUNK = 1024
_BLOCK = 4096


# ============================================================================
# 1. Elementwise Unary / Activation / Scalar / Binary / Ternary `@jit` Kernels
# ============================================================================

@jit
def kb_relu_kernel(x_ptr, out_ptr, BLOCK: tl.constexpr = _BLOCK):
    tlx.vector_mode("simd", vec_width=4)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(out_ptr + offs, tl.maximum(tl.load(x_ptr + offs).to(tl.float32), 0.0))


@jit
def kb_leaky_relu_kernel(x_ptr, out_ptr, slope, BLOCK: tl.constexpr = _BLOCK):
    tlx.vector_mode("simd", vec_width=4)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs).to(tl.float32)
    tl.store(out_ptr + offs, tl.where(x >= 0.0, x, x * slope))


@jit
def kb_sigmoid_kernel(x_ptr, out_ptr, BLOCK: tl.constexpr = _BLOCK):
    tlx.vector_mode("simd", vec_width=4)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs).to(tl.float32)
    tl.store(out_ptr + offs, 1.0 / (1.0 + tl.exp(-x)))


@jit
def kb_tanh_kernel(x_ptr, out_ptr, BLOCK: tl.constexpr = _BLOCK):
    tlx.vector_mode("simd", vec_width=4)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(out_ptr + offs, tl.tanh(tl.load(x_ptr + offs).to(tl.float32)))


@jit
def kb_silu_kernel(x_ptr, out_ptr, BLOCK: tl.constexpr = _BLOCK):
    tlx.vector_mode("simd", vec_width=4)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs).to(tl.float32)
    tl.store(out_ptr + offs, x / (1.0 + tl.exp(-x)))


@jit
def kb_gelu_kernel(x_ptr, out_ptr, BLOCK: tl.constexpr = _BLOCK):
    tlx.vector_mode("simd", vec_width=4)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs).to(tl.float32)
    inner = 0.7978845608 * (x + 0.044715 * x * x * x)
    tl.store(out_ptr + offs, 0.5 * x * (1.0 + tl.tanh(inner)))


@jit
def kb_selu_kernel(x_ptr, out_ptr, BLOCK: tl.constexpr = _BLOCK):
    tlx.vector_mode("simd", vec_width=4)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs).to(tl.float32)
    neg = 1.6732632423543772 * (tl.exp(tl.minimum(x, 0.0)) - 1.0)
    tl.store(out_ptr + offs, 1.0507009873554805 * tl.where(x > 0.0, x, neg))


@jit
def kb_elu_kernel(x_ptr, out_ptr, alpha, BLOCK: tl.constexpr = _BLOCK):
    tlx.vector_mode("simd", vec_width=4)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs).to(tl.float32)
    neg = alpha * (tl.exp(tl.minimum(x, 0.0)) - 1.0)
    tl.store(out_ptr + offs, tl.where(x > 0.0, x, neg))


@jit
def kb_hardsigmoid_kernel(x_ptr, out_ptr, BLOCK: tl.constexpr = _BLOCK):
    tlx.vector_mode("simd", vec_width=4)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs).to(tl.float32)
    tl.store(out_ptr + offs, tl.minimum(tl.maximum(x + 3.0, 0.0), 6.0) * (1.0 / 6.0))


@jit
def kb_hardswish_kernel(x_ptr, out_ptr, BLOCK: tl.constexpr = _BLOCK):
    tlx.vector_mode("simd", vec_width=4)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs).to(tl.float32)
    tl.store(out_ptr + offs, x * tl.minimum(tl.maximum(x + 3.0, 0.0), 6.0) * (1.0 / 6.0))


@jit
def kb_softplus_kernel(x_ptr, out_ptr, beta, threshold, BLOCK: tl.constexpr = _BLOCK):
    tlx.vector_mode("simd", vec_width=4)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs).to(tl.float32)
    bx = x * beta
    sp = tl.log(1.0 + tl.exp(tl.minimum(bx, threshold))) / beta
    tl.store(out_ptr + offs, tl.where(bx > threshold, x, sp))


@jit
def kb_softsign_kernel(x_ptr, out_ptr, BLOCK: tl.constexpr = _BLOCK):
    tlx.vector_mode("simd", vec_width=4)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs).to(tl.float32)
    tl.store(out_ptr + offs, x / (1.0 + tl.abs(x)))


@jit
def kb_mish_kernel(x_ptr, out_ptr, BLOCK: tl.constexpr = _BLOCK):
    tlx.vector_mode("simd", vec_width=4)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs).to(tl.float32)
    sp = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(tl.minimum(x, 20.0))))
    tl.store(out_ptr + offs, x * tl.tanh(sp))


@jit
def kb_clamp_kernel(x_ptr, out_ptr, lo, hi, BLOCK: tl.constexpr = _BLOCK):
    tlx.vector_mode("simd", vec_width=4)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs).to(tl.float32)
    tl.store(out_ptr + offs, tl.minimum(tl.maximum(x, lo), hi))


@jit
def kb_abs_kernel(x_ptr, out_ptr, BLOCK: tl.constexpr = _BLOCK):
    tlx.vector_mode("simd", vec_width=4)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(out_ptr + offs, tl.abs(tl.load(x_ptr + offs).to(tl.float32)))


@jit
def kb_exp_kernel(x_ptr, out_ptr, BLOCK: tl.constexpr = _BLOCK):
    tlx.vector_mode("simd", vec_width=4)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(out_ptr + offs, tl.exp(tl.load(x_ptr + offs).to(tl.float32)))


@jit
def kb_log_kernel(x_ptr, out_ptr, BLOCK: tl.constexpr = _BLOCK):
    tlx.vector_mode("simd", vec_width=4)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(out_ptr + offs, tl.log(tl.load(x_ptr + offs).to(tl.float32)))


@jit
def kb_sqrt_kernel(x_ptr, out_ptr, BLOCK: tl.constexpr = _BLOCK):
    tlx.vector_mode("simd", vec_width=4)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(out_ptr + offs, tl.sqrt(tl.load(x_ptr + offs).to(tl.float32)))


@jit
def kb_rsqrt_kernel(x_ptr, out_ptr, BLOCK: tl.constexpr = _BLOCK):
    tlx.vector_mode("simd", vec_width=4)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(out_ptr + offs, tl.rsqrt(tl.load(x_ptr + offs).to(tl.float32)))


@jit
def kb_neg_kernel(x_ptr, out_ptr, BLOCK: tl.constexpr = _BLOCK):
    tlx.vector_mode("simd", vec_width=4)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(out_ptr + offs, -tl.load(x_ptr + offs).to(tl.float32))


@jit
def kb_square_kernel(x_ptr, out_ptr, BLOCK: tl.constexpr = _BLOCK):
    tlx.vector_mode("simd", vec_width=4)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs).to(tl.float32)
    tl.store(out_ptr + offs, x * x)


@jit
def kb_cube_kernel(x_ptr, out_ptr, BLOCK: tl.constexpr = _BLOCK):
    tlx.vector_mode("simd", vec_width=4)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs).to(tl.float32)
    tl.store(out_ptr + offs, x * x * x)


@jit
def kb_add_simt_kernel(a_ptr, b_ptr, out_ptr, BLOCK: tl.constexpr = _BLOCK):
    tlx.vector_mode("simd", vec_width=4)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(out_ptr + offs, tl.load(a_ptr + offs).to(tl.float32) + tl.load(b_ptr + offs).to(tl.float32))


@jit
def kb_add_kernel(a_ptr, b_ptr, out_ptr, BLOCK: tl.constexpr = _BLOCK):
    tlx.vector_mode("simd", vec_width=4)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(out_ptr + offs, tl.load(a_ptr + offs).to(tl.float32) + tl.load(b_ptr + offs).to(tl.float32))


@jit
def kb_sub_kernel(a_ptr, b_ptr, out_ptr, BLOCK: tl.constexpr = _BLOCK):
    tlx.vector_mode("simd", vec_width=4)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(out_ptr + offs, tl.load(a_ptr + offs).to(tl.float32) - tl.load(b_ptr + offs).to(tl.float32))


@jit
def kb_mul_kernel(a_ptr, b_ptr, out_ptr, BLOCK: tl.constexpr = _BLOCK):
    tlx.vector_mode("simd", vec_width=4)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(out_ptr + offs, tl.load(a_ptr + offs).to(tl.float32) * tl.load(b_ptr + offs).to(tl.float32))


@jit
def kb_div_kernel(a_ptr, b_ptr, out_ptr, BLOCK: tl.constexpr = _BLOCK):
    tlx.vector_mode("simd", vec_width=4)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(out_ptr + offs, tl.load(a_ptr + offs).to(tl.float32) / tl.load(b_ptr + offs).to(tl.float32))


@jit
def kb_add_scalar_kernel(x_ptr, out_ptr, scalar, BLOCK: tl.constexpr = _BLOCK):
    tlx.vector_mode("simd", vec_width=4)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(out_ptr + offs, tl.load(x_ptr + offs).to(tl.float32) + scalar)


@jit
def kb_rsub_scalar_kernel(x_ptr, out_ptr, scalar, BLOCK: tl.constexpr = _BLOCK):
    tlx.vector_mode("simd", vec_width=4)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(out_ptr + offs, scalar - tl.load(x_ptr + offs).to(tl.float32))


@jit
def kb_mul_scalar_kernel(x_ptr, out_ptr, scalar, BLOCK: tl.constexpr = _BLOCK):
    tlx.vector_mode("simd", vec_width=4)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(out_ptr + offs, tl.load(x_ptr + offs).to(tl.float32) * scalar)


@jit
def kb_affine_norm_elem_kernel(x_ptr, mean_ptr, var_ptr, w_ptr, b_ptr, out_ptr, eps, BLOCK: tl.constexpr = _BLOCK):
    tlx.vector_mode("simd", vec_width=4)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs).to(tl.float32)
    m = tl.load(mean_ptr + offs).to(tl.float32)
    v = tl.load(var_ptr + offs).to(tl.float32)
    w = tl.load(w_ptr + offs).to(tl.float32)
    b = tl.load(b_ptr + offs).to(tl.float32)
    tl.store(out_ptr + offs, (x - m) * tl.rsqrt(v + eps) * w + b)


@jit
def kb_smooth_l1_elem_kernel(pred_ptr, tgt_ptr, out_ptr, beta, BLOCK: tl.constexpr = _BLOCK):
    tlx.vector_mode("simd", vec_width=4)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ad = tl.abs(tl.load(pred_ptr + offs).to(tl.float32) - tl.load(tgt_ptr + offs).to(tl.float32))
    tl.store(out_ptr + offs, tl.where(ad < beta, 0.5 * ad * ad / beta, ad - 0.5 * beta))


@jit
def kb_kl_div_elem_kernel(log_p_ptr, q_ptr, out_ptr, BLOCK: tl.constexpr = _BLOCK):
    tlx.vector_mode("simd", vec_width=4)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    lp = tl.load(log_p_ptr + offs).to(tl.float32)
    q = tl.load(q_ptr + offs).to(tl.float32)
    term = q * (tl.log(tl.maximum(q, 1e-30)) - lp)
    tl.store(out_ptr + offs, tl.where(q > 0.0, term, 0.0))


@jit
def kb_triplet_elem_kernel(dpos_ptr, dneg_ptr, out_ptr, margin, BLOCK: tl.constexpr = _BLOCK):
    tlx.vector_mode("simd", vec_width=4)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    d = tl.load(dpos_ptr + offs).to(tl.float32) - tl.load(dneg_ptr + offs).to(tl.float32) + margin
    tl.store(out_ptr + offs, tl.maximum(d, 0.0))


@jit
def kb_sq_diff_kernel(a_ptr, b_ptr, out_ptr, BLOCK: tl.constexpr = _BLOCK):
    tlx.vector_mode("simd", vec_width=4)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    d = tl.load(a_ptr + offs).to(tl.float32) - tl.load(b_ptr + offs).to(tl.float32)
    tl.store(out_ptr + offs, d * d)


# ============================================================================
# 2. Row Reduction & Chunked Scan `@jit` Kernels
# ============================================================================

@jit
def kb_row_sum_kernel(x_ptr, out_ptr, BLOCK_N: tl.constexpr = _CHUNK):
    tlx.vector_mode("simd", vec_width=4)
    row = tl.program_id(0)
    base = row * BLOCK_N + tl.arange(0, BLOCK_N)
    x = tl.load(x_ptr + base).to(tl.float32)
    tl.store(out_ptr + row, tl.sum(x, axis=0))


@jit
def kb_row_max_kernel(x_ptr, out_ptr, BLOCK_N: tl.constexpr = _CHUNK):
    tlx.vector_mode("simd", vec_width=4)
    row = tl.program_id(0)
    base = row * BLOCK_N + tl.arange(0, BLOCK_N)
    x = tl.load(x_ptr + base).to(tl.float32)
    tl.store(out_ptr + row, tl.max(x, axis=0))


@jit
def kb_row_min_kernel(x_ptr, out_ptr, BLOCK_N: tl.constexpr = _CHUNK):
    tlx.vector_mode("simd", vec_width=4)
    row = tl.program_id(0)
    base = row * BLOCK_N + tl.arange(0, BLOCK_N)
    x = tl.load(x_ptr + base).to(tl.float32)
    tl.store(out_ptr + row, tl.min(x, axis=0))


@jit
def kb_row_sum_sq_kernel(x_ptr, out_ptr, BLOCK_N: tl.constexpr = _CHUNK):
    tlx.vector_mode("simd", vec_width=4)
    row = tl.program_id(0)
    base = row * BLOCK_N + tl.arange(0, BLOCK_N)
    x = tl.load(x_ptr + base).to(tl.float32)
    tl.store(out_ptr + row, tl.sum(x * x, axis=0))


@jit
def kb_row_l1_sum_kernel(x_ptr, out_ptr, BLOCK_N: tl.constexpr = _CHUNK):
    tlx.vector_mode("simd", vec_width=4)
    row = tl.program_id(0)
    base = row * BLOCK_N + tl.arange(0, BLOCK_N)
    x = tl.load(x_ptr + base).to(tl.float32)
    tl.store(out_ptr + row, tl.sum(tl.abs(x), axis=0))


@jit
def kb_row_softmax_kernel(x_ptr, out_ptr, BLOCK_N: tl.constexpr = _CHUNK):
    tlx.vector_mode("simd", vec_width=4)
    base = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    x = tl.load(x_ptr + base).to(tl.float32)
    ex = tl.exp(x - tl.max(x, axis=0))
    tl.store(out_ptr + base, ex / tl.sum(ex, axis=0))


@jit
def kb_row_log_softmax_kernel(x_ptr, out_ptr, BLOCK_N: tl.constexpr = _CHUNK):
    tlx.vector_mode("simd", vec_width=4)
    base = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    x = tl.load(x_ptr + base).to(tl.float32)
    xm = tl.max(x, axis=0)
    lse = xm + tl.log(tl.sum(tl.exp(x - xm), axis=0))
    tl.store(out_ptr + base, x - lse)


@jit
def kb_row_softmax_simt_kernel(x_ptr, out_ptr, BLOCK_N: tl.constexpr = _CHUNK):
    tlx.vector_mode("simt", simt_threads=256, vec_width=1)
    base = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    x = tl.load(x_ptr + base).to(tl.float32)
    ex = tl.exp(x - tl.max(x, axis=0))
    tl.store(out_ptr + base, ex / tl.sum(ex, axis=0))


@jit
def kb_row_log_softmax_simt_kernel(x_ptr, out_ptr, BLOCK_N: tl.constexpr = _CHUNK):
    tlx.vector_mode("simt", simt_threads=256, vec_width=1)
    base = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    x = tl.load(x_ptr + base).to(tl.float32)
    xm = tl.max(x, axis=0)
    lse = xm + tl.log(tl.sum(tl.exp(x - xm), axis=0))
    tl.store(out_ptr + base, x - lse)


@jit
def kb_row_layer_norm_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr, eps,
    HAS_W: tl.constexpr = True, HAS_B: tl.constexpr = True, BLOCK_N: tl.constexpr = _CHUNK,
):
    tlx.vector_mode("simd", vec_width=4)
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    base = row * BLOCK_N + offs
    inv_n = 1.0 / BLOCK_N
    x = tl.load(x_ptr + base).to(tl.float32)
    diff = x - tl.sum(x, axis=0) * inv_n
    inv_std = tl.rsqrt(tl.sum(diff * diff, axis=0) * inv_n + eps)
    y = diff * inv_std
    if HAS_W:
        y = y * tl.load(w_ptr + offs).to(tl.float32)
    if HAS_B:
        y = y + tl.load(b_ptr + offs).to(tl.float32)
    tl.store(out_ptr + base, y)


@jit
def kb_row_cumsum_kernel(x_ptr, out_ptr, BLOCK_N: tl.constexpr = _CHUNK, REVERSE: tl.constexpr = False, EXCLUSIVE: tl.constexpr = False):
    tlx.vector_mode("simt", simt_threads=256, vec_width=4)
    base = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    x = tl.load(x_ptr + base).to(tl.float32)
    tl.store(out_ptr + base, tl.cumsum(x, axis=0, reverse=REVERSE, exclusive=EXCLUSIVE))


@jit
def kb_row_cumprod_kernel(x_ptr, out_ptr, BLOCK_N: tl.constexpr = _CHUNK, REVERSE: tl.constexpr = False, EXCLUSIVE: tl.constexpr = False):
    tlx.vector_mode("simt", simt_threads=256, vec_width=4)
    base = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    x = tl.load(x_ptr + base).to(tl.float32)
    tl.store(out_ptr + base, tl.cumprod(x, axis=0, reverse=REVERSE, exclusive=EXCLUSIVE))




# ============================================================================
# 2b. General primitives (Bool-Mask, W4A16 Dequant, Im2Col/Col2Im ND,
#     FP32 MatMul, ArgMax/ArgMin, Int64 CrossEntropy, Tri-Mask, FP32 SDPA)
# ============================================================================

@jit
def kb_mask_mul_i8_kernel(x_ptr, mask_i8_ptr, out_ptr, BLOCK: tl.constexpr = _BLOCK):
    tlx.vector_mode("simt", simt_threads=256, vec_width=1)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs).to(tl.float32)
    m = tl.load(mask_i8_ptr + offs).to(tl.float32)
    tl.store(out_ptr + offs, tl.where(m != 0.0, x, 0.0))


@jit
def kb_w4a16_dequant_pair_kernel(
    q_i8_ptr, scale_ptr, zero_ptr, out_lo_ptr, out_hi_ptr, BLOCK: tl.constexpr = _BLOCK
):
    """Bit-exact algebraic 4-bit nibble unpack (int8 -> unsigned [0..255] -> lo/hi [0..15]) + FP16 dequant."""
    tlx.vector_mode("simt", simt_threads=256, vec_width=1)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    raw = tl.load(q_i8_ptr + offs).to(tl.float32)
    u = tl.where(raw < 0.0, raw + 256.0, raw)
    b128 = tl.where(u >= 128.0, 1.0, 0.0)
    r1 = u - b128 * 128.0
    b64 = tl.where(r1 >= 64.0, 1.0, 0.0)
    r2 = r1 - b64 * 64.0
    b32 = tl.where(r2 >= 32.0, 1.0, 0.0)
    r3 = r2 - b32 * 32.0
    b16 = tl.where(r3 >= 16.0, 1.0, 0.0)
    lo = r3 - b16 * 16.0
    hi = b128 * 8.0 + b64 * 4.0 + b32 * 2.0 + b16
    s = tl.load(scale_ptr + offs).to(tl.float32)
    z = tl.load(zero_ptr + offs).to(tl.float32)
    tl.store(out_lo_ptr + offs, (lo - z) * s)
    tl.store(out_hi_ptr + offs, (hi - z) * s)


@jit
def kb_im2col_nd_kernel(
    X_ptr,
    Col_ptr,
    M_PIX,
    K_COL,
    D_IN,
    H_IN,
    W_IN,
    D_OUT,
    H_OUT,
    W_OUT,
    KD,
    KH,
    KW,
    SD,
    SH,
    SW,
    PD,
    PH,
    PW,
    DD,
    DH,
    DW,
    BM: tl.constexpr = 64,
    BN: tl.constexpr = 32,
):
    """Runtime-parametrized single-dispatch 1D/2D/3D im2col gather (0 UB, general_2d_simt)."""
    tlx.vector_mode("simt", simt_threads=256, vec_width=1)
    offs_m = tl.program_id(0) * BM + tl.arange(0, BM)
    offs_k = tl.program_id(1) * BN + tl.arange(0, BN)
    hw_out = H_OUT * W_OUT
    out_vol = D_OUT * hw_out
    n_idx = offs_m // out_vol
    sp_rem = offs_m % out_vol
    od_idx = sp_rem // hw_out
    hw_rem = sp_rem % hw_out
    oh_idx = hw_rem // W_OUT
    ow_idx = hw_rem % W_OUT
    khw = KH * KW
    k_vol = KD * khw
    c_idx = offs_k // k_vol
    k_rem = offs_k % k_vol
    kd_idx = k_rem // khw
    khw_rem = k_rem % khw
    kh_idx = khw_rem // KW
    kw_idx = khw_rem % KW
    id_i = od_idx[:, None] * SD - PD + kd_idx[None, :] * DD
    ih_i = oh_idx[:, None] * SH - PH + kh_idx[None, :] * DH
    iw_i = ow_idx[:, None] * SW - PW + kw_idx[None, :] * DW
    sp_ok = (
        (id_i >= 0) & (id_i < D_IN)
        & (ih_i >= 0) & (ih_i < H_IN)
        & (iw_i >= 0) & (iw_i < W_IN)
    )
    in_b = (offs_m[:, None] < M_PIX) & (offs_k[None, :] < K_COL)
    valid = sp_ok & in_b
    c_per_g = K_COL // k_vol
    in_off = (((n_idx[:, None] * c_per_g + c_idx[None, :]) * D_IN + id_i) * H_IN + ih_i) * W_IN + iw_i
    vals = tl.load(X_ptr + in_off, mask=valid, other=0.0)
    tl.store(Col_ptr + offs_m[:, None] * K_COL + offs_k[None, :], vals, mask=in_b)


@jit
def kb_im2col_transpose_nd_kernel(
    X_ptr,
    Col_ptr,
    M_PIX,
    K_COL,
    D_IN,
    H_IN,
    W_IN,
    D_OUT,
    H_OUT,
    W_OUT,
    KD,
    KH,
    KW,
    SD,
    SH,
    SW,
    PD,
    PH,
    PW,
    DD,
    DH,
    DW,
    BM: tl.constexpr = 64,
    BN: tl.constexpr = 32,
):
    """Direct zero-pad 1D/2D/3D ConvTranspose im2col gather (eliminates dilated x_pad & weight flip)."""
    tlx.vector_mode("simt", simt_threads=256, vec_width=1)
    offs_m = tl.program_id(0) * BM + tl.arange(0, BM)
    offs_k = tl.program_id(1) * BN + tl.arange(0, BN)
    hw_out = H_OUT * W_OUT
    out_vol = D_OUT * hw_out
    n_idx = offs_m // out_vol
    sp_rem = offs_m % out_vol
    od_idx = sp_rem // hw_out
    hw_rem = sp_rem % hw_out
    oh_idx = hw_rem // W_OUT
    ow_idx = hw_rem % W_OUT
    khw = KH * KW
    k_vol = KD * khw
    c_idx = offs_k // k_vol
    k_rem = offs_k % k_vol
    kd_idx = k_rem // khw
    khw_rem = k_rem % khw
    kh_idx = khw_rem // KW
    kw_idx = khw_rem % KW
    td = od_idx[:, None] + PD - kd_idx[None, :] * DD
    th = oh_idx[:, None] + PH - kh_idx[None, :] * DH
    tw = ow_idx[:, None] + PW - kw_idx[None, :] * DW
    id_i = td // SD
    ih_i = th // SH
    iw_i = tw // SW
    sp_ok = (
        (td >= 0) & (td % SD == 0) & (id_i < D_IN)
        & (th >= 0) & (th % SH == 0) & (ih_i < H_IN)
        & (tw >= 0) & (tw % SW == 0) & (iw_i < W_IN)
    )
    in_b = (offs_m[:, None] < M_PIX) & (offs_k[None, :] < K_COL)
    valid = sp_ok & in_b
    c_per_g = K_COL // k_vol
    in_off = (((n_idx[:, None] * c_per_g + c_idx[None, :]) * D_IN + id_i) * H_IN + ih_i) * W_IN + iw_i
    vals = tl.load(X_ptr + in_off, mask=valid, other=0.0)
    tl.store(Col_ptr + offs_m[:, None] * K_COL + offs_k[None, :], vals, mask=in_b)


@jit
def kb_depthwise_conv2d_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    out_ptr,
    TOTAL_OUT,
    C_IN,
    C_OUT,
    H_IN,
    W_IN,
    H_OUT,
    W_OUT,
    KH: tl.constexpr = 3,
    KW: tl.constexpr = 3,
    SH: tl.constexpr = 1,
    SW: tl.constexpr = 1,
    PH: tl.constexpr = 0,
    PW: tl.constexpr = 0,
    DH: tl.constexpr = 1,
    DW: tl.constexpr = 1,
    C_MULT: tl.constexpr = 1,
    HAS_BIAS: tl.constexpr = False,
):
    """Single-dispatch general 2D depthwise convolution (1 SIMT thread per output pixel, 0 UB)."""
    tlx.vector_mode("simt", simt_threads=256, vec_width=1)
    pid = tl.program_id(0)
    hw_out = H_OUT * W_OUT
    nc = pid // hw_out
    rem = pid % hw_out
    oh = rem // W_OUT
    ow = rem % W_OUT
    n = nc // C_OUT
    co = nc % C_OUT
    ci = co // C_MULT
    in_base = (n * C_IN + ci) * H_IN * W_IN
    w_base = co * (KH * KW)
    acc = 0.0
    for kh in range(0, KH):
        ih = oh * SH - PH + kh * DH
        h_ok = (ih >= 0) & (ih < H_IN)
        in_row = in_base + ih * W_IN
        w_row = w_base + kh * KW
        for kw in range(0, KW):
            iw = ow * SW - PW + kw * DW
            ok = h_ok & (iw >= 0) & (iw < W_IN)
            xv = tl.load(x_ptr + in_row + iw, mask=ok, other=0.0).to(tl.float32)
            wv = tl.load(w_ptr + w_row + kw).to(tl.float32)
            acc = acc + xv * wv
    if HAS_BIAS:
        acc = acc + tl.load(b_ptr + co).to(tl.float32)
    tl.store(out_ptr + pid, acc)


@jit
def kb_maxpool_nd_kernel(
    x_ptr,
    out_ptr,
    TOTAL_OUT,
    D_IN,
    H_IN,
    W_IN,
    D_OUT,
    H_OUT,
    W_OUT,
    KD: tl.constexpr = 1,
    KH: tl.constexpr = 2,
    KW: tl.constexpr = 2,
    SD: tl.constexpr = 1,
    SH: tl.constexpr = 2,
    SW: tl.constexpr = 2,
    PD: tl.constexpr = 0,
    PH: tl.constexpr = 0,
    PW: tl.constexpr = 0,
    DD: tl.constexpr = 1,
    DH: tl.constexpr = 1,
    DW: tl.constexpr = 1,
):
    """Single-dispatch general 1D/2D/3D MaxPool (1 SIMT thread per output pixel, 0 UB)."""
    tlx.vector_mode("simt", simt_threads=256, vec_width=1)
    pid = tl.program_id(0)
    hw_out = H_OUT * W_OUT
    dhw_out = D_OUT * hw_out
    nc = pid // dhw_out
    rem = pid % dhw_out
    od = rem // hw_out
    hw_rem = rem % hw_out
    oh = hw_rem // W_OUT
    ow = hw_rem % W_OUT
    in_base = nc * (D_IN * H_IN * W_IN)
    acc = -3.4e38
    for kd in range(0, KD):
        id_ = od * SD - PD + kd * DD
        d_ok = (id_ >= 0) & (id_ < D_IN)
        for kh in range(0, KH):
            ih = oh * SH - PH + kh * DH
            dh_ok = d_ok & (ih >= 0) & (ih < H_IN)
            in_row = in_base + (id_ * H_IN + ih) * W_IN
            for kw in range(0, KW):
                iw = ow * SW - PW + kw * DW
                ok = dh_ok & (iw >= 0) & (iw < W_IN)
                val = tl.load(x_ptr + in_row + iw, mask=ok, other=-3.4e38).to(tl.float32)
                acc = tl.maximum(acc, val)
    tl.store(out_ptr + pid, acc)


@jit
def kb_avgpool_nd_kernel(
    x_ptr,
    out_ptr,
    TOTAL_OUT,
    D_IN,
    H_IN,
    W_IN,
    D_OUT,
    H_OUT,
    W_OUT,
    KD: tl.constexpr = 1,
    KH: tl.constexpr = 2,
    KW: tl.constexpr = 2,
    SD: tl.constexpr = 1,
    SH: tl.constexpr = 2,
    SW: tl.constexpr = 2,
    PD: tl.constexpr = 0,
    PH: tl.constexpr = 0,
    PW: tl.constexpr = 0,
    DD: tl.constexpr = 1,
    DH: tl.constexpr = 1,
    DW: tl.constexpr = 1,
):
    """Single-dispatch general 1D/2D/3D AvgPool (1 SIMT thread per output pixel, 0 UB)."""
    tlx.vector_mode("simt", simt_threads=256, vec_width=1)
    pid = tl.program_id(0)
    hw_out = H_OUT * W_OUT
    dhw_out = D_OUT * hw_out
    nc = pid // dhw_out
    rem = pid % dhw_out
    od = rem // hw_out
    hw_rem = rem % hw_out
    oh = hw_rem // W_OUT
    ow = hw_rem % W_OUT
    in_base = nc * (D_IN * H_IN * W_IN)
    acc = 0.0
    for kd in range(0, KD):
        id_ = od * SD - PD + kd * DD
        d_ok = (id_ >= 0) & (id_ < D_IN)
        for kh in range(0, KH):
            ih = oh * SH - PH + kh * DH
            dh_ok = d_ok & (ih >= 0) & (ih < H_IN)
            in_row = in_base + (id_ * H_IN + ih) * W_IN
            for kw in range(0, KW):
                iw = ow * SW - PW + kw * DW
                ok = dh_ok & (iw >= 0) & (iw < W_IN)
                val = tl.load(x_ptr + in_row + iw, mask=ok, other=0.0).to(tl.float32)
                acc = acc + val
    tl.store(out_ptr + pid, acc * (1.0 / (KD * KH * KW)))


@jit
def kb_fp32_matmul_relu_kernel(
    A_ptr,
    B_ptr,
    C_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BM: tl.constexpr = 128,
    BN: tl.constexpr = 128,
    BK: tl.constexpr = 32,
):
    """General FP32 16x16x8 Cube GEMM with fused Fixpipe ReLU epilogue."""
    tlx.tile_spec(bm=BM, bn=BN, bk=BK, double_buffer_l0c=True, double_buffer_ub=True, num_stages=2, swizzle_m=4)
    A_ptr = tlx.l2_cache_hint(A_ptr, load_mode="keep", swizzle_group_m=4)
    B_ptr = tlx.l2_cache_hint(B_ptr, load_mode="notalloc_keep", swizzle_group_m=4)
    C_ptr = tlx.l2_cache_hint(C_ptr, store_mode="notalloc_pw")
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        a_tile = tl.load(
            A_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak,
            mask=(offs_m[:, None] < M) & (offs_k[None, :] < K),
            other=0.0,
        )
        b_tile = tl.load(
            B_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn,
            mask=(offs_k[:, None] < K) & (offs_n[None, :] < N),
            other=0.0,
        )
        acc = tl.dot(a_tile, b_tile, acc=acc)
    tlx.epilogue("relu")
    acc = tl.maximum(acc, 0.0)
    tl.store(
        C_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn,
        acc,
        mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
    )


@jit
def kb_col2im_nd_kernel(
    Col_ptr,
    Out_ptr,
    M_IN,
    K_COL,
    D_OUT: tl.constexpr = 1,
    H_OUT: tl.constexpr = 32,
    W_OUT: tl.constexpr = 32,
    C_OUT_G: tl.constexpr = 16,
    KD: tl.constexpr = 1,
    KH: tl.constexpr = 3,
    KW: tl.constexpr = 3,
    SD: tl.constexpr = 1,
    SH: tl.constexpr = 1,
    SW: tl.constexpr = 1,
    PD: tl.constexpr = 0,
    PH: tl.constexpr = 1,
    PW: tl.constexpr = 1,
    DD: tl.constexpr = 1,
    DH: tl.constexpr = 1,
    DW: tl.constexpr = 1,
    D_IN: tl.constexpr = 1,
    H_IN: tl.constexpr = 16,
    W_IN: tl.constexpr = 16,
    BLOCK_M: tl.constexpr = 64,
    BLOCK_K: tl.constexpr = 32,
):
    """General 1D/2D/3D col2im atomic scatter for ConvTranspose1d/2d/3d."""
    tlx.vector_mode("simt", simt_threads=256, vec_width=1)
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    in_vol = D_IN * H_IN * W_IN
    n_idx = offs_m // in_vol
    sp_rem = offs_m % in_vol
    id_idx = sp_rem // (H_IN * W_IN)
    hw_rem = sp_rem % (H_IN * W_IN)
    ih_idx = hw_rem // W_IN
    iw_idx = hw_rem % W_IN
    k_vol = KD * KH * KW
    c_idx = offs_k // k_vol
    k_rem = offs_k % k_vol
    kd_idx = k_rem // (KH * KW)
    khw_rem = k_rem % (KH * KW)
    kh_idx = khw_rem // KW
    kw_idx = khw_rem % KW
    od_i = id_idx[:, None] * SD - PD + kd_idx[None, :] * DD
    oh_i = ih_idx[:, None] * SH - PH + kh_idx[None, :] * DH
    ow_i = iw_idx[:, None] * SW - PW + kw_idx[None, :] * DW
    col_ok = (offs_m[:, None] < M_IN) & (offs_k[None, :] < K_COL)
    valid = (
        col_ok
        & (od_i >= 0) & (od_i < D_OUT)
        & (oh_i >= 0) & (oh_i < H_OUT)
        & (ow_i >= 0) & (ow_i < W_OUT)
    )
    vals = tl.load(Col_ptr + offs_m[:, None] * K_COL + offs_k[None, :], mask=col_ok, other=0.0)
    out_off = (((n_idx[:, None] * C_OUT_G + c_idx[None, :]) * D_OUT + od_i) * H_OUT + oh_i) * W_OUT + ow_i
    tl.atomic_add(Out_ptr + out_off, vals, mask=valid)


@jit
def kb_fp32_matmul_kernel(
    A_ptr,
    B_ptr,
    C_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BM: tl.constexpr = 64,
    BN: tl.constexpr = 64,
    BK: tl.constexpr = 32,
    STRUCTURE: tl.constexpr = "dense",
):
    """General FP32 16x16x8 Cube contraction with optional triangular pruning."""
    tlx.tile_spec(bm=BM, bn=BN, bk=BK, double_buffer_l0c=True, double_buffer_ub=True, num_stages=2, swizzle_m=4)
    A_ptr = tlx.l2_cache_hint(A_ptr, load_mode="keep", swizzle_group_m=4)
    B_ptr = tlx.l2_cache_hint(B_ptr, load_mode="notalloc_keep", swizzle_group_m=4)
    C_ptr = tlx.l2_cache_hint(C_ptr, store_mode="notalloc_pw")
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    if STRUCTURE != "dense":
        tlx.structure(pid_m, K // BK, kind=STRUCTURE)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        a_tile = tl.load(
            A_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak,
            mask=(offs_m[:, None] < M) & (offs_k[None, :] < K),
            other=0.0,
        )
        b_tile = tl.load(
            B_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn,
            mask=(offs_k[:, None] < K) & (offs_n[None, :] < N),
            other=0.0,
        )
        acc = tl.dot(a_tile, b_tile, acc=acc)
    tl.store(
        C_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn,
        acc,
        mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
    )


@jit
def kb_fp32_matmul_splitk_kernel(
    A_ptr,
    B_ptr,
    C_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BM: tl.constexpr = 128,
    BN: tl.constexpr = 128,
    BK: tl.constexpr = 32,
    SPLIT_K: tl.constexpr = 8,
):
    """General Split-K FP32 Cube GEMM with GM float atomic accumulation."""
    tlx.tile_spec(bm=BM, bn=BN, bk=BK, double_buffer_l0c=True, double_buffer_ub=True, num_stages=4, split_k=SPLIT_K, swizzle_m=4)
    A_ptr = tlx.l2_cache_hint(A_ptr, load_mode="keep", swizzle_group_m=4)
    B_ptr = tlx.l2_cache_hint(B_ptr, load_mode="notalloc_keep", swizzle_group_m=4)
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_k = tl.program_id(2)
    k_chunk = tl.cdiv(K, SPLIT_K)
    k_start = pid_k * k_chunk
    k_end = min(k_start + k_chunk, K)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(k_start, k_end, BK):
        offs_k = k0 + tl.arange(0, BK)
        a_tile = tl.load(
            A_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak,
            mask=(offs_m[:, None] < M) & (offs_k[None, :] < k_end),
            other=0.0,
        )
        b_tile = tl.load(
            B_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn,
            mask=(offs_k[:, None] < k_end) & (offs_n[None, :] < N),
            other=0.0,
        )
        acc = tl.dot(a_tile, b_tile, acc=acc)
    tl.atomic_add(
        C_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn,
        acc,
        mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
        sem="relaxed",
        scope="gpu",
    )


@jit
def kb_channel_affine_simd_kernel(
    x_ptr,
    scale_ptr,
    shift_ptr,
    out_ptr,
    TOTAL_SLICES,
    C_DIM,
    INNER,
    BLOCK_N: tl.constexpr = 4096,
):
    """Zero-copy 3D `[N, C, INNER]` channel affine `x * scale[c] + shift[c]` in SimdVF."""
    tlx.vector_mode("simd", vec_width=4)
    pid = tl.program_id(0)
    c = pid % C_DIM
    s = tl.load(scale_ptr + c).to(tl.float32)
    b = tl.load(shift_ptr + c).to(tl.float32)
    for i0 in range(0, INNER, BLOCK_N):
        offs = i0 + tl.arange(0, BLOCK_N)
        mask = (pid < TOTAL_SLICES) & (offs < INNER)
        base = pid * INNER + offs
        xv = tl.load(x_ptr + base, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + base, xv * s + b, mask=mask)


@jit
def kb_row_affine_simd_kernel(
    x_ptr,
    scale_ptr,
    shift_ptr,
    out_ptr,
    N_ROWS,
    C_DIM,
    BLOCK_N: tl.constexpr = 4096,
):
    """Zero-copy 2D `[N, C]` feature affine `x * scale[c] + shift[c]` in SimdVF."""
    tlx.vector_mode("simd", vec_width=4)
    row = tl.program_id(0)
    for c0 in range(0, C_DIM, BLOCK_N):
        offs = c0 + tl.arange(0, BLOCK_N)
        mask = (row < N_ROWS) & (offs < C_DIM)
        base = row * C_DIM + offs
        xv = tl.load(x_ptr + base, mask=mask, other=0.0).to(tl.float32)
        sv = tl.load(scale_ptr + offs, mask=mask, other=1.0).to(tl.float32)
        bv = tl.load(shift_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + base, xv * sv + bv, mask=mask)


@jit
def kb_group_affine_simd_kernel(
    x_ptr,
    mean_ptr,
    inv_std_ptr,
    w_ptr,
    b_ptr,
    out_ptr,
    TOTAL_SLICES,
    C_DIM,
    G_DIM,
    CPG,
    INNER,
    HAS_WB: tl.constexpr = True,
    BLOCK_N: tl.constexpr = 4096,
):
    """Zero-copy 4D `[N, G*CPG, INNER]` group/instance affine `(x - mean[n,g]) * inv_std[n,g] * w[c] + b[c]` in SimdVF."""
    tlx.vector_mode("simd", vec_width=4)
    pid = tl.program_id(0)
    n = pid // C_DIM
    c = pid % C_DIM
    g = c // CPG
    ng = n * G_DIM + g
    mv = tl.load(mean_ptr + ng).to(tl.float32)
    isv = tl.load(inv_std_ptr + ng).to(tl.float32)
    wv = tl.load(w_ptr + c).to(tl.float32) if HAS_WB else 1.0
    bv = tl.load(b_ptr + c).to(tl.float32) if HAS_WB else 0.0
    scale = isv * wv
    shift = bv - mv * scale
    for i0 in range(0, INNER, BLOCK_N):
        offs = i0 + tl.arange(0, BLOCK_N)
        mask = (pid < TOTAL_SLICES) & (offs < INNER)
        base = pid * INNER + offs
        xv = tl.load(x_ptr + base, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + base, xv * scale + shift, mask=mask)


@jit
def kb_bcast_binary_3d_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    TOTAL_SLICES,
    MID,
    INNER,
    OP_CODE: tl.constexpr = 0,
    B_HAS_OUTER: tl.constexpr = True,
    REV: tl.constexpr = False,
    BLOCK_N: tl.constexpr = 4096,
):
    """Zero-copy 3D `[OUTER, MID, INNER]` binary broadcast over `INNER` in SimdVF."""
    tlx.vector_mode("simd", vec_width=4)
    pid = tl.program_id(0)
    b_idx = pid if B_HAS_OUTER else (pid % MID)
    bv = tl.load(b_ptr + b_idx).to(tl.float32)
    for i0 in range(0, INNER, BLOCK_N):
        offs = i0 + tl.arange(0, BLOCK_N)
        mask = (pid < TOTAL_SLICES) & (offs < INNER)
        base = pid * INNER + offs
        av = tl.load(a_ptr + base, mask=mask, other=0.0).to(tl.float32)
        if OP_CODE == 0:
            res = av + bv
        elif OP_CODE == 1:
            res = (bv - av) if REV else (av - bv)
        elif OP_CODE == 2:
            res = av * bv
        else:
            res = (bv / av) if REV else (av / bv)
        tl.store(out_ptr + base, res, mask=mask)


@jit
def kb_bcast_rowvec_2d_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    N_ROWS,
    INNER,
    R_DIV,
    OP_CODE: tl.constexpr = 0,
    B_HAS_OUTER: tl.constexpr = False,
    REV: tl.constexpr = False,
    BLOCK_N: tl.constexpr = 4096,
):
    """Zero-copy 2D `[N_ROWS, INNER] op [INNER]` or `[OUTER*R, INNER] op [OUTER, INNER]` broadcast in SimdVF."""
    tlx.vector_mode("simd", vec_width=4)
    row = tl.program_id(0)
    b_row = row // R_DIV if B_HAS_OUTER else 0
    for i0 in range(0, INNER, BLOCK_N):
        offs = i0 + tl.arange(0, BLOCK_N)
        mask = (row < N_ROWS) & (offs < INNER)
        base = row * INNER + offs
        av = tl.load(a_ptr + base, mask=mask, other=0.0).to(tl.float32)
        if B_HAS_OUTER:
            bv = tl.load(b_ptr + b_row * INNER + offs, mask=mask, other=0.0).to(tl.float32)
        else:
            bv = tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        if OP_CODE == 0:
            res = av + bv
        elif OP_CODE == 1:
            res = (bv - av) if REV else (av - bv)
        elif OP_CODE == 2:
            res = av * bv
        else:
            res = (bv / av) if REV else (av / bv)
        tl.store(out_ptr + base, res, mask=mask)


@jit
def kb_argmax_row_kernel(x_ptr, out_idx_ptr, BLOCK_N: tl.constexpr = _CHUNK):
    tlx.vector_mode("simt", simt_threads=256, vec_width=1)
    row = tl.program_id(0)
    base = row * BLOCK_N + tl.arange(0, BLOCK_N)
    x = tl.load(x_ptr + base).to(tl.float32)
    idx = tl.argmax(x, axis=0)
    tl.store(out_idx_ptr + row, idx)


@jit
def kb_argmin_row_kernel(x_ptr, out_idx_ptr, BLOCK_N: tl.constexpr = _CHUNK):
    tlx.vector_mode("simt", simt_threads=256, vec_width=1)
    row = tl.program_id(0)
    base = row * BLOCK_N + tl.arange(0, BLOCK_N)
    x = tl.load(x_ptr + base).to(tl.float32)
    idx = tl.argmin(x, axis=0)
    tl.store(out_idx_ptr + row, idx)


@jit
def kb_cross_entropy_idx_kernel(logits_ptr, target_idx_ptr, out_loss_ptr, BLOCK_N: tl.constexpr = _CHUNK):
    """Row-fused LogSumExp + int64 target gather cross-entropy kernel."""
    tlx.vector_mode("simt", simt_threads=256, vec_width=1)
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    base = row * BLOCK_N + cols
    z = tl.load(logits_ptr + base).to(tl.float32)
    tgt = tl.load(target_idx_ptr + row)
    z_max = tl.max(z, axis=0)
    lse = z_max + tl.log(tl.sum(tl.exp(z - z_max), axis=0))
    tgt_logit = tl.load(logits_ptr + row * BLOCK_N + tgt).to(tl.float32)
    tl.store(out_loss_ptr + row, lse - tgt_logit)


@jit
def kb_mid_sum_kernel(x_ptr, out_ptr, OUTER, R_DIM, INNER, BLOCK_N: tl.constexpr = 2048):
    tlx.vector_mode("simd", vec_width=4)
    pid = tl.program_id(0)
    n_i = tl.cdiv(INNER, BLOCK_N)
    outer = pid // n_i
    i0 = (pid % n_i) * BLOCK_N
    offs = i0 + tl.arange(0, BLOCK_N)
    mask = offs < INNER
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for r in range(0, R_DIM):
        xv = tl.load(x_ptr + (outer * R_DIM + r) * INNER + offs, mask=mask, other=0.0).to(tl.float32)
        acc = acc + xv
    tl.store(out_ptr + outer * INNER + offs, acc, mask=mask)


@jit
def kb_mid_sum_sq_kernel(x_ptr, out_ptr, OUTER, R_DIM, INNER, BLOCK_N: tl.constexpr = 2048):
    tlx.vector_mode("simd", vec_width=4)
    pid = tl.program_id(0)
    n_i = tl.cdiv(INNER, BLOCK_N)
    outer = pid // n_i
    i0 = (pid % n_i) * BLOCK_N
    offs = i0 + tl.arange(0, BLOCK_N)
    mask = offs < INNER
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for r in range(0, R_DIM):
        xv = tl.load(x_ptr + (outer * R_DIM + r) * INNER + offs, mask=mask, other=0.0).to(tl.float32)
        acc = acc + xv * xv
    tl.store(out_ptr + outer * INNER + offs, acc, mask=mask)


@jit
def kb_mid_l1_kernel(x_ptr, out_ptr, OUTER, R_DIM, INNER, BLOCK_N: tl.constexpr = 2048):
    tlx.vector_mode("simd", vec_width=4)
    pid = tl.program_id(0)
    n_i = tl.cdiv(INNER, BLOCK_N)
    outer = pid // n_i
    i0 = (pid % n_i) * BLOCK_N
    offs = i0 + tl.arange(0, BLOCK_N)
    mask = offs < INNER
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for r in range(0, R_DIM):
        xv = tl.abs(tl.load(x_ptr + (outer * R_DIM + r) * INNER + offs, mask=mask, other=0.0).to(tl.float32))
        acc = acc + xv
    tl.store(out_ptr + outer * INNER + offs, acc, mask=mask)


@jit
def kb_mid_max_kernel(x_ptr, out_ptr, OUTER, R_DIM, INNER, BLOCK_N: tl.constexpr = 2048):
    tlx.vector_mode("simd", vec_width=4)
    pid = tl.program_id(0)
    n_i = tl.cdiv(INNER, BLOCK_N)
    outer = pid // n_i
    i0 = (pid % n_i) * BLOCK_N
    offs = i0 + tl.arange(0, BLOCK_N)
    mask = offs < INNER
    acc = tl.full((BLOCK_N,), -3.4e38, dtype=tl.float32)
    for r in range(0, R_DIM):
        xv = tl.load(x_ptr + (outer * R_DIM + r) * INNER + offs, mask=mask, other=-3.4e38).to(tl.float32)
        acc = tl.maximum(acc, xv)
    tl.store(out_ptr + outer * INNER + offs, acc, mask=mask)


@jit
def kb_mid_min_kernel(x_ptr, out_ptr, OUTER, R_DIM, INNER, BLOCK_N: tl.constexpr = 2048):
    tlx.vector_mode("simd", vec_width=4)
    pid = tl.program_id(0)
    n_i = tl.cdiv(INNER, BLOCK_N)
    outer = pid // n_i
    i0 = (pid % n_i) * BLOCK_N
    offs = i0 + tl.arange(0, BLOCK_N)
    mask = offs < INNER
    acc = tl.full((BLOCK_N,), 3.4e38, dtype=tl.float32)
    for r in range(0, R_DIM):
        xv = tl.load(x_ptr + (outer * R_DIM + r) * INNER + offs, mask=mask, other=3.4e38).to(tl.float32)
        acc = tl.minimum(acc, xv)
    tl.store(out_ptr + outer * INNER + offs, acc, mask=mask)


@jit
def kb_mid_argmax_kernel(x_ptr, out_idx_ptr, OUTER, R_DIM, INNER, BLOCK_N: tl.constexpr = 2048):
    tlx.vector_mode("simd", vec_width=4)
    pid = tl.program_id(0)
    n_i = tl.cdiv(INNER, BLOCK_N)
    outer = pid // n_i
    i0 = (pid % n_i) * BLOCK_N
    offs = i0 + tl.arange(0, BLOCK_N)
    mask = offs < INNER
    best_v = tl.full((BLOCK_N,), -3.4e38, dtype=tl.float32)
    best_i = tl.zeros((BLOCK_N,), dtype=tl.int32)
    for r in range(0, R_DIM):
        xv = tl.load(x_ptr + (outer * R_DIM + r) * INNER + offs, mask=mask, other=-3.4e38).to(tl.float32)
        take = xv > best_v
        best_v = tl.where(take, xv, best_v)
        best_i = tl.where(take, r, best_i)
    tl.store(out_idx_ptr + outer * INNER + offs, best_i.to(tl.int64), mask=mask)


@jit
def kb_mid_argmin_kernel(x_ptr, out_idx_ptr, OUTER, R_DIM, INNER, BLOCK_N: tl.constexpr = 2048):
    tlx.vector_mode("simd", vec_width=4)
    pid = tl.program_id(0)
    n_i = tl.cdiv(INNER, BLOCK_N)
    outer = pid // n_i
    i0 = (pid % n_i) * BLOCK_N
    offs = i0 + tl.arange(0, BLOCK_N)
    mask = offs < INNER
    best_v = tl.full((BLOCK_N,), 3.4e38, dtype=tl.float32)
    best_i = tl.zeros((BLOCK_N,), dtype=tl.int32)
    for r in range(0, R_DIM):
        xv = tl.load(x_ptr + (outer * R_DIM + r) * INNER + offs, mask=mask, other=3.4e38).to(tl.float32)
        take = xv < best_v
        best_v = tl.where(take, xv, best_v)
        best_i = tl.where(take, r, best_i)
    tl.store(out_idx_ptr + outer * INNER + offs, best_i.to(tl.int64), mask=mask)


@jit
def kb_wide_row_sum_kernel(x_ptr, out_ptr, N_ROWS, COLS, BLOCK_N: tl.constexpr = 16384):
    tlx.vector_mode("simd", vec_width=4)
    row = tl.program_id(0)
    acc = 0.0
    for c0 in range(0, COLS, BLOCK_N):
        offs = c0 + tl.arange(0, BLOCK_N)
        xv = tl.load(x_ptr + row * COLS + offs, mask=(row < N_ROWS) & (offs < COLS), other=0.0).to(tl.float32)
        acc = acc + tl.sum(xv, axis=0)
    tl.store(out_ptr + row, acc)


@jit
def kb_wide_row_sum_sq_kernel(x_ptr, out_ptr, N_ROWS, COLS, BLOCK_N: tl.constexpr = 16384):
    tlx.vector_mode("simd", vec_width=4)
    row = tl.program_id(0)
    acc = 0.0
    for c0 in range(0, COLS, BLOCK_N):
        offs = c0 + tl.arange(0, BLOCK_N)
        xv = tl.load(x_ptr + row * COLS + offs, mask=(row < N_ROWS) & (offs < COLS), other=0.0).to(tl.float32)
        acc = acc + tl.sum(xv * xv, axis=0)
    tl.store(out_ptr + row, acc)


@jit
def kb_wide_row_l1_kernel(x_ptr, out_ptr, N_ROWS, COLS, BLOCK_N: tl.constexpr = 16384):
    tlx.vector_mode("simd", vec_width=4)
    row = tl.program_id(0)
    acc = 0.0
    for c0 in range(0, COLS, BLOCK_N):
        offs = c0 + tl.arange(0, BLOCK_N)
        xv = tl.abs(tl.load(x_ptr + row * COLS + offs, mask=(row < N_ROWS) & (offs < COLS), other=0.0).to(tl.float32))
        acc = acc + tl.sum(xv, axis=0)
    tl.store(out_ptr + row, acc)


@jit
def kb_wide_row_max_kernel(x_ptr, out_ptr, N_ROWS, COLS, BLOCK_N: tl.constexpr = 16384):
    tlx.vector_mode("simd", vec_width=4)
    row = tl.program_id(0)
    acc = -3.4e38
    for c0 in range(0, COLS, BLOCK_N):
        offs = c0 + tl.arange(0, BLOCK_N)
        xv = tl.load(x_ptr + row * COLS + offs, mask=(row < N_ROWS) & (offs < COLS), other=-3.4e38).to(tl.float32)
        acc = tl.maximum(acc, tl.max(xv, axis=0))
    tl.store(out_ptr + row, acc)


@jit
def kb_wide_row_min_kernel(x_ptr, out_ptr, N_ROWS, COLS, BLOCK_N: tl.constexpr = 16384):
    tlx.vector_mode("simd", vec_width=4)
    row = tl.program_id(0)
    acc = 3.4e38
    for c0 in range(0, COLS, BLOCK_N):
        offs = c0 + tl.arange(0, BLOCK_N)
        xv = tl.load(x_ptr + row * COLS + offs, mask=(row < N_ROWS) & (offs < COLS), other=3.4e38).to(tl.float32)
        acc = tl.minimum(acc, tl.min(xv, axis=0))
    tl.store(out_ptr + row, acc)


@jit
def kb_wide_row_mean_invstd_kernel(x_ptr, mean_ptr, inv_std_ptr, N_ROWS, COLS, eps, BLOCK_N: tl.constexpr = 16384):
    tlx.vector_mode("simd", vec_width=4)
    row = tl.program_id(0)
    s1 = 0.0
    s2 = 0.0
    for c0 in range(0, COLS, BLOCK_N):
        offs = c0 + tl.arange(0, BLOCK_N)
        xv = tl.load(x_ptr + row * COLS + offs, mask=(row < N_ROWS) & (offs < COLS), other=0.0).to(tl.float32)
        s1 = s1 + tl.sum(xv, axis=0)
        s2 = s2 + tl.sum(xv * xv, axis=0)
    mu = s1 / COLS
    var = tl.maximum(s2 / COLS - mu * mu, 0.0)
    tl.store(mean_ptr + row, mu)
    tl.store(inv_std_ptr + row, tl.rsqrt(var + eps))


@jit
def kb_wide_softmax_kernel(x_ptr, out_ptr, N_ROWS, COLS, IS_LOG: tl.constexpr = False, BLOCK_N: tl.constexpr = 8192):
    tlx.vector_mode("simd", vec_width=4)
    row = tl.program_id(0)
    rmax = -3.4e38
    rsum = 0.0
    for c0 in range(0, COLS, BLOCK_N):
        offs = c0 + tl.arange(0, BLOCK_N)
        xv = tl.load(x_ptr + row * COLS + offs, mask=(row < N_ROWS) & (offs < COLS), other=-3.4e38).to(tl.float32)
        cm = tl.max(xv, axis=0)
        m_new = tl.maximum(rmax, cm)
        rsum = rsum * tl.exp(rmax - m_new) + tl.sum(tl.exp(xv - m_new), axis=0)
        rmax = m_new
    for c0 in range(0, COLS, BLOCK_N):
        offs = c0 + tl.arange(0, BLOCK_N)
        mask = (row < N_ROWS) & (offs < COLS)
        xv = tl.load(x_ptr + row * COLS + offs, mask=mask, other=0.0).to(tl.float32)
        if IS_LOG:
            tl.store(out_ptr + row * COLS + offs, xv - (rmax + tl.log(rsum)), mask=mask)
        else:
            tl.store(out_ptr + row * COLS + offs, tl.exp(xv - rmax) / rsum, mask=mask)


@jit
def kb_wide_cross_entropy_idx_kernel(logits_ptr, target_idx_ptr, out_loss_ptr, N_ROWS, C_DIM, BLOCK_N: tl.constexpr = 16384):
    tlx.vector_mode("simd", vec_width=4)
    row = tl.program_id(0)
    tgt = tl.load(target_idx_ptr + row)
    rmax = -3.4e38
    rsum = 0.0
    for c0 in range(0, C_DIM, BLOCK_N):
        offs = c0 + tl.arange(0, BLOCK_N)
        zv = tl.load(logits_ptr + row * C_DIM + offs, mask=(row < N_ROWS) & (offs < C_DIM), other=-3.4e38).to(tl.float32)
        cm = tl.max(zv, axis=0)
        m_new = tl.maximum(rmax, cm)
        rsum = rsum * tl.exp(rmax - m_new) + tl.sum(tl.exp(zv - m_new), axis=0)
        rmax = m_new
    zt = tl.load(logits_ptr + row * C_DIM + tgt).to(tl.float32)
    tl.store(out_loss_ptr + row, rmax + tl.log(rsum) - zt)


@jit
def kb_wide_argmax_kernel(x_ptr, out_idx_ptr, N_ROWS, COLS, BLOCK_N: tl.constexpr = 16384):
    tlx.vector_mode("simd", vec_width=4)
    row = tl.program_id(0)
    best_v = -3.4e38
    best_i = 0
    for c0 in range(0, COLS, BLOCK_N):
        offs = c0 + tl.arange(0, BLOCK_N)
        xv = tl.load(x_ptr + row * COLS + offs, mask=(row < N_ROWS) & (offs < COLS), other=-3.4e38).to(tl.float32)
        cm = tl.max(xv, axis=0)
        ci = tl.argmax(xv, axis=0) + c0
        take = cm > best_v
        best_v = tl.where(take, cm, best_v)
        best_i = tl.where(take, ci, best_i)
    tl.store(out_idx_ptr + row, best_i.to(tl.int64))


@jit
def kb_wide_argmin_kernel(x_ptr, out_idx_ptr, N_ROWS, COLS, BLOCK_N: tl.constexpr = 16384):
    tlx.vector_mode("simd", vec_width=4)
    row = tl.program_id(0)
    best_v = 3.4e38
    best_i = 0
    for c0 in range(0, COLS, BLOCK_N):
        offs = c0 + tl.arange(0, BLOCK_N)
        xv = tl.load(x_ptr + row * COLS + offs, mask=(row < N_ROWS) & (offs < COLS), other=3.4e38).to(tl.float32)
        cm = tl.min(xv, axis=0)
        ci = tl.argmin(xv, axis=0) + c0
        take = cm < best_v
        best_v = tl.where(take, cm, best_v)
        best_i = tl.where(take, ci, best_i)
    tl.store(out_idx_ptr + row, best_i.to(tl.int64))


@jit
def kb_mid_softmax_kernel(
    x_ptr, out_ptr, OUTER, R_DIM, INNER, IS_LOG: tl.constexpr = False, BLOCK_N: tl.constexpr = 2048
):
    tlx.vector_mode("simd", vec_width=4)
    pid = tl.program_id(0)
    n_i = tl.cdiv(INNER, BLOCK_N)
    outer = (pid // n_i) % OUTER
    i0 = (pid % n_i) * BLOCK_N
    offs = i0 + tl.arange(0, BLOCK_N)
    mask = offs < INNER
    vmax = tl.full((BLOCK_N,), -3.4e38, dtype=tl.float32)
    for r in range(0, R_DIM):
        xv = tl.load(x_ptr + (outer * R_DIM + r) * INNER + offs, mask=mask, other=-3.4e38).to(tl.float32)
        vmax = tl.maximum(vmax, xv)
    vsum = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for r in range(0, R_DIM):
        xv = tl.load(x_ptr + (outer * R_DIM + r) * INNER + offs, mask=mask, other=-3.4e38).to(tl.float32)
        vsum = vsum + tl.exp(xv - vmax)
    if IS_LOG:
        lse = vmax + tl.log(tl.maximum(vsum, 1.0e-20))
        for r in range(0, R_DIM):
            xv = tl.load(x_ptr + (outer * R_DIM + r) * INNER + offs, mask=mask, other=0.0).to(tl.float32)
            tl.store(out_ptr + (outer * R_DIM + r) * INNER + offs, xv - lse, mask=mask)
    else:
        inv_s = 1.0 / tl.maximum(vsum, 1.0e-20)
        for r in range(0, R_DIM):
            xv = tl.load(x_ptr + (outer * R_DIM + r) * INNER + offs, mask=mask, other=-3.4e38).to(tl.float32)
            tl.store(out_ptr + (outer * R_DIM + r) * INNER + offs, tl.exp(xv - vmax) * inv_s, mask=mask)


@jit
def kb_mid_logsumexp_kernel(
    x_ptr, out_ptr, OUTER, R_DIM, INNER, BLOCK_N: tl.constexpr = 2048
):
    tlx.vector_mode("simd", vec_width=4)
    pid = tl.program_id(0)
    n_i = tl.cdiv(INNER, BLOCK_N)
    outer = (pid // n_i) % OUTER
    i0 = (pid % n_i) * BLOCK_N
    offs = i0 + tl.arange(0, BLOCK_N)
    mask = offs < INNER
    vmax = tl.full((BLOCK_N,), -3.4e38, dtype=tl.float32)
    for r in range(0, R_DIM):
        xv = tl.load(x_ptr + (outer * R_DIM + r) * INNER + offs, mask=mask, other=-3.4e38).to(tl.float32)
        vmax = tl.maximum(vmax, xv)
    vsum = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for r in range(0, R_DIM):
        xv = tl.load(x_ptr + (outer * R_DIM + r) * INNER + offs, mask=mask, other=-3.4e38).to(tl.float32)
        vsum = vsum + tl.exp(xv - vmax)
    lse = vmax + tl.log(tl.maximum(vsum, 1.0e-20))
    tl.store(out_ptr + outer * INNER + offs, lse, mask=mask)


@jit
def kb_group_norm_2d_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr, N_ROWS, G, CPG, eps,
    HAS_W: tl.constexpr = True, HAS_B: tl.constexpr = True,
):
    tlx.vector_mode("simt", simt_threads=256, vec_width=1)
    pid = tl.program_id(0)
    row = (pid // G) % N_ROWS
    g = pid % G
    base = row * (G * CPG) + g * CPG
    s1 = 0.0
    for i in range(0, CPG):
        s1 = s1 + tl.load(x_ptr + base + i).to(tl.float32)
    mu = s1 / CPG
    s2 = 0.0
    for i in range(0, CPG):
        d = tl.load(x_ptr + base + i).to(tl.float32) - mu
        s2 = s2 + d * d
    inv_std = tl.rsqrt(s2 / CPG + eps)
    for i in range(0, CPG):
        val = (tl.load(x_ptr + base + i).to(tl.float32) - mu) * inv_std
        if HAS_W:
            val = val * tl.load(w_ptr + g * CPG + i).to(tl.float32)
        if HAS_B:
            val = val + tl.load(b_ptr + g * CPG + i).to(tl.float32)
        tl.store(out_ptr + base + i, val)


@jit
def kb_wide_gemv_kernel(a_ptr, x_ptr, out_ptr, N_ROWS, COLS, BLOCK_N: tl.constexpr = 12288):
    tlx.vector_mode("simd", vec_width=4)
    row = tl.program_id(0)
    acc = 0.0
    for c0 in range(0, COLS, BLOCK_N):
        offs = c0 + tl.arange(0, BLOCK_N)
        mask = (row < N_ROWS) & (offs < COLS)
        av = tl.load(a_ptr + row * COLS + offs, mask=mask, other=0.0).to(tl.float32)
        xv = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        acc = acc + tl.sum(av * xv, axis=0)
    tl.store(out_ptr + row, acc)


@jit
def kb_wide_smooth_l1_sum_kernel(p_ptr, t_ptr, out_ptr, N_ROWS, COLS, beta, BLOCK_N: tl.constexpr = 12288):
    tlx.vector_mode("simd", vec_width=4)
    row = tl.program_id(0)
    acc = 0.0
    for c0 in range(0, COLS, BLOCK_N):
        offs = c0 + tl.arange(0, BLOCK_N)
        mask = (row < N_ROWS) & (offs < COLS)
        pv = tl.load(p_ptr + row * COLS + offs, mask=mask, other=0.0).to(tl.float32)
        tv = tl.load(t_ptr + row * COLS + offs, mask=mask, other=0.0).to(tl.float32)
        diff = tl.abs(pv - tv)
        elem = tl.where(diff < beta, 0.5 * diff * diff / beta, diff - 0.5 * beta)
        acc = acc + tl.sum(elem, axis=0)
    tl.store(out_ptr + row, acc)


@jit
def kb_wide_kl_div_sum_kernel(
    p_ptr, q_ptr, out_ptr, N_ROWS, COLS, LOG_IN: tl.constexpr = False, BLOCK_N: tl.constexpr = 12288
):
    tlx.vector_mode("simd", vec_width=4)
    row = tl.program_id(0)
    acc = 0.0
    for c0 in range(0, COLS, BLOCK_N):
        offs = c0 + tl.arange(0, BLOCK_N)
        mask = (row < N_ROWS) & (offs < COLS)
        pv = tl.load(p_ptr + row * COLS + offs, mask=mask, other=0.0).to(tl.float32)
        qv = tl.load(q_ptr + row * COLS + offs, mask=mask, other=0.0).to(tl.float32)
        lp = tl.log(tl.maximum(pv, 1e-30)) if LOG_IN else pv
        lq = tl.log(tl.maximum(qv, 1e-30))
        elem = tl.where(qv > 0.0, qv * (lq - lp), 0.0)
        acc = acc + tl.sum(elem, axis=0)
    tl.store(out_ptr + row, acc)


@jit
def kb_wide_hinge_loss_sum_kernel(p_ptr, t_ptr, out_ptr, N_ROWS, COLS, BLOCK_N: tl.constexpr = 12288):
    tlx.vector_mode("simd", vec_width=4)
    row = tl.program_id(0)
    acc = 0.0
    for c0 in range(0, COLS, BLOCK_N):
        offs = c0 + tl.arange(0, BLOCK_N)
        mask = (row < N_ROWS) & (offs < COLS)
        pv = tl.load(p_ptr + row * COLS + offs, mask=mask, other=0.0).to(tl.float32)
        tv = tl.load(t_ptr + row * COLS + offs, mask=mask, other=0.0).to(tl.float32)
        elem = tl.maximum(1.0 - pv * tv, 0.0)
        acc = acc + tl.sum(elem, axis=0)
    tl.store(out_ptr + row, acc)


@jit
def kb_wide_hinge_1d_tgt_sum_kernel(p_ptr, t_ptr, out_ptr, N_ROWS, COLS, BLOCK_N: tl.constexpr = 12288):
    tlx.vector_mode("simd", vec_width=4)
    row = tl.program_id(0)
    acc = 0.0
    for c0 in range(0, COLS, BLOCK_N):
        offs = c0 + tl.arange(0, BLOCK_N)
        mask = (row < N_ROWS) & (offs < COLS)
        pv = tl.load(p_ptr + row * COLS + offs, mask=mask, other=0.0).to(tl.float32)
        tv = tl.load(t_ptr + offs, mask=offs < COLS, other=0.0).to(tl.float32)
        elem = tl.maximum(1.0 - pv * tv, 0.0)
        acc = acc + tl.sum(elem, axis=0)
    tl.store(out_ptr + row, acc)


@jit
def kb_fp32_bmm_kernel(
    A_ptr,
    B_ptr,
    C_ptr,
    B_DIM,
    M,
    N,
    K,
    stride_ab,
    stride_am,
    stride_ak,
    stride_bb,
    stride_bk,
    stride_bn,
    stride_cb,
    stride_cm,
    stride_cn,
    BM: tl.constexpr = 128,
    BN: tl.constexpr = 128,
    BK: tl.constexpr = 32,
    BATCHED: tl.constexpr = True,
):
    """General FP32 3D batched Cube contraction (`[B, M, K] @ [B, K, N] -> [B, M, N]`)."""
    tlx.tile_spec(bm=BM, bn=BN, bk=BK, double_buffer_l0c=True, double_buffer_ub=True, num_stages=2, swizzle_m=4)
    A_ptr = tlx.l2_cache_hint(A_ptr, load_mode="keep", swizzle_group_m=4)
    B_ptr = tlx.l2_cache_hint(B_ptr, load_mode="notalloc_keep", swizzle_group_m=4)
    C_ptr = tlx.l2_cache_hint(C_ptr, store_mode="notalloc_pw")
    pid_b = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    a_base = A_ptr + pid_b * stride_ab
    b_base = B_ptr + pid_b * stride_bb
    c_base = C_ptr + pid_b * stride_cb
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        a_tile = tl.load(
            a_base + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak,
            mask=(pid_b < B_DIM) & (offs_m[:, None] < M) & (offs_k[None, :] < K),
            other=0.0,
        )
        b_tile = tl.load(
            b_base + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn,
            mask=(pid_b < B_DIM) & (offs_k[:, None] < K) & (offs_n[None, :] < N),
            other=0.0,
        )
        acc = tl.dot(a_tile, b_tile, acc=acc)
    tl.store(
        c_base + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn,
        acc,
        mask=(pid_b < B_DIM) & (offs_m[:, None] < M) & (offs_n[None, :] < N),
    )


@jit
def kb_bmm_kernel(
    A_ptr,
    B_ptr,
    C_ptr,
    B_DIM,
    M,
    N,
    K,
    stride_ab,
    stride_am,
    stride_ak,
    stride_bb,
    stride_bk,
    stride_bn,
    stride_cb,
    stride_cm,
    stride_cn,
    BM: tl.constexpr = 128,
    BN: tl.constexpr = 128,
    BK: tl.constexpr = 64,
    BATCHED: tl.constexpr = True,
):
    """General BF16/FP16/FP32 3D batched Cube contraction (`[B, M, K] @ [B, K, N] -> [B, M, N]`)."""
    tlx.tile_spec(bm=BM, bn=BN, bk=BK, double_buffer_l0c=True, double_buffer_ub=True, num_stages=4, swizzle_m=4)
    A_ptr = tlx.l2_cache_hint(A_ptr, load_mode="notalloc_keep", swizzle_group_m=4)
    B_ptr = tlx.l2_cache_hint(B_ptr, load_mode="keep", swizzle_group_m=4)
    C_ptr = tlx.l2_cache_hint(C_ptr, store_mode="notalloc_pw")
    pid_b = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    a_base = A_ptr + pid_b * stride_ab
    b_base = B_ptr + pid_b * stride_bb
    c_base = C_ptr + pid_b * stride_cb
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        a_tile = tl.load(
            a_base + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak,
            mask=(pid_b < B_DIM) & (offs_m[:, None] < M) & (offs_k[None, :] < K),
            other=0.0,
        )
        b_tile = tl.load(
            b_base + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn,
            mask=(pid_b < B_DIM) & (offs_k[:, None] < K) & (offs_n[None, :] < N),
            other=0.0,
        )
        acc = tl.dot(a_tile, b_tile, acc=acc)
    tl.store(
        c_base + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn,
        acc,
        mask=(pid_b < B_DIM) & (offs_m[:, None] < M) & (offs_n[None, :] < N),
    )


@jit
def kb_wide_causal_scale_softmax_kernel(
    x_ptr,
    out_ptr,
    N_ROWS,
    COLS,
    L_SEQ,
    scale,
    BLOCK_N: tl.constexpr = 8192,
):
    """General fused causal scale + mask + row softmax -> output dtype in SimdVF."""
    tlx.vector_mode("simd", vec_width=4)
    pid = tl.program_id(0)
    q_idx = pid % L_SEQ
    row_max = -3.4e38
    row_sum = 0.0
    for c0 in range(0, COLS, BLOCK_N):
        offs = c0 + tl.arange(0, BLOCK_N)
        valid = (pid < N_ROWS) & (offs < COLS) & (offs <= q_idx)
        xv = tl.load(x_ptr + pid * COLS + offs, mask=valid, other=0.0).to(tl.float32) * scale
        xm = tl.where(valid, xv, -3.4e38)
        m_blk = tl.max(xm, axis=0)
        m_new = tl.maximum(row_max, m_blk)
        row_sum = row_sum * tl.exp(row_max - m_new) + tl.sum(tl.where(valid, tl.exp(xm - m_new), 0.0), axis=0)
        row_max = m_new
    for c0 in range(0, COLS, BLOCK_N):
        offs = c0 + tl.arange(0, BLOCK_N)
        in_row = (pid < N_ROWS) & (offs < COLS)
        valid = in_row & (offs <= q_idx)
        xv = tl.load(x_ptr + pid * COLS + offs, mask=valid, other=0.0).to(tl.float32) * scale
        pv = tl.where(valid, tl.exp(xv - row_max) / row_sum, 0.0)
        tl.store(out_ptr + pid * COLS + offs, pv, mask=in_row)


@jit
def kb_wide_ce_fwd_bwd_simd_kernel(
    logits_ptr,
    target_idx_ptr,
    out_loss_ptr,
    out_dlogits_ptr,
    N_ROWS,
    C_DIM,
    inv_rows,
    BLOCK_N: tl.constexpr = 8192,
):
    """Streaming 2-pass cross-entropy forward loss + backward dlogits kernel."""
    tlx.vector_mode("simd", vec_width=4)
    row = tl.program_id(0)
    tgt = tl.load(target_idx_ptr + row)
    rmax = -3.4e38
    rsum = 0.0
    for c0 in range(0, C_DIM, BLOCK_N):
        offs = c0 + tl.arange(0, BLOCK_N)
        zv = tl.load(logits_ptr + row * C_DIM + offs, mask=(row < N_ROWS) & (offs < C_DIM), other=-3.4e38).to(tl.float32)
        cm = tl.max(zv, axis=0)
        m_new = tl.maximum(rmax, cm)
        rsum = rsum * tl.exp(rmax - m_new) + tl.sum(tl.exp(zv - m_new), axis=0)
        rmax = m_new
    lse = rmax + tl.log(rsum)
    zt = tl.load(logits_ptr + row * C_DIM + tgt).to(tl.float32)
    tl.store(out_loss_ptr + row, (lse - zt) * inv_rows)
    for c0 in range(0, C_DIM, BLOCK_N):
        offs = c0 + tl.arange(0, BLOCK_N)
        mask = (row < N_ROWS) & (offs < C_DIM)
        zv = tl.load(logits_ptr + row * C_DIM + offs, mask=mask, other=0.0).to(tl.float32)
        is_t = tl.where(offs == tgt, 1.0, 0.0)
        tl.store(out_dlogits_ptr + row * C_DIM + offs, (tl.exp(zv - lse) - is_t) * inv_rows, mask=mask)


@jit
def kb_group_nibble_dequant_kernel(
    q_ptr,
    s_ptr,
    z_ptr,
    out_ptr,
    N_ROWS,
    K_HALF,
    G_HALF,
    BLOCK: tl.constexpr = 1024,
):
    """Group-wise packed 4-bit nibble dequantization directly into contiguous interleaved weights."""
    tlx.vector_mode("simd", vec_width=4)
    row = tl.program_id(0)
    n_g = K_HALF // G_HALF
    for c0 in range(0, K_HALF, BLOCK):
        offs = c0 + tl.arange(0, BLOCK)
        mask = (row < N_ROWS) & (offs < K_HALF)
        raw = tl.load(q_ptr + row * K_HALF + offs, mask=mask, other=0).to(tl.float32)
        u = tl.where(raw < 0.0, raw + 256.0, raw)
        b128 = tl.where(u >= 128.0, 1.0, 0.0)
        r1 = u - b128 * 128.0
        b64 = tl.where(r1 >= 64.0, 1.0, 0.0)
        r2 = r1 - b64 * 64.0
        b32 = tl.where(r2 >= 32.0, 1.0, 0.0)
        r3 = r2 - b32 * 32.0
        b16 = tl.where(r3 >= 16.0, 1.0, 0.0)
        lo = r3 - b16 * 16.0
        hi = b128 * 8.0 + b64 * 4.0 + b32 * 2.0 + b16
        g_idx = offs // G_HALF
        sv = tl.load(s_ptr + row * n_g + g_idx, mask=mask, other=1.0).to(tl.float32)
        zv = tl.load(z_ptr + row * n_g + g_idx, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + row * (K_HALF * 2) + offs * 2, (lo - zv) * sv, mask=mask)
        tl.store(out_ptr + row * (K_HALF * 2) + offs * 2 + 1, (hi - zv) * sv, mask=mask)


@jit
def kb_interleave2_w_kernel(
    e_ptr, o_ptr, out_ptr,
    N_CO, QD, QH, QW_E, QW_O, OD, OH, OW, SD, SH, PD, PH,
    BLOCK_N: tl.constexpr = 256,
):
    tlx.vector_mode("simd", vec_width=4)
    pid = tl.program_id(0)
    n_ct = tl.cdiv(QW_E, BLOCK_N)
    ct = pid % n_ct
    r0 = pid // n_ct
    qd = r0 % QD
    nc = (r0 // QD) % N_CO
    c0 = ct * BLOCK_N
    offs = c0 + tl.arange(0, BLOCK_N)
    for qh in range(0, QH):
        ve = tl.load(e_ptr + ((nc * QD + qd) * QH + qh) * QW_E + offs, mask=(offs < QW_E), other=0.0).to(tl.float32)
        vo = tl.load(o_ptr + ((nc * QD + qd) * QH + qh) * QW_O + offs, mask=(offs < QW_O), other=0.0).to(tl.float32)
        out_row = (nc * OD + qd * SD + PD) * OH + (qh * SH + PH)
        tl.store(out_ptr + out_row * OW + offs * 2, ve, mask=(offs * 2 < OW))
        tl.store(out_ptr + out_row * OW + offs * 2 + 1, vo, mask=(offs * 2 + 1 < OW))


@jit
def kb_tri_mask_2d_kernel(
    x_ptr,
    out_ptr,
    M,
    N,
    DIAGONAL: tl.constexpr = 0,
    IS_UPPER: tl.constexpr = True,
    BM: tl.constexpr = 64,
    BN: tl.constexpr = 64,
):
    """2D upper/lower triangular mask kernel (`torch.triu` / `torch.tril`)."""
    tlx.vector_mode("simt", simt_threads=256, vec_width=1)
    offs_m = tl.program_id(0) * BM + tl.arange(0, BM)
    offs_n = tl.program_id(1) * BN + tl.arange(0, BN)
    in_bounds = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    x = tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :], mask=in_bounds, other=0.0)
    keep = (offs_n[None, :] - offs_m[:, None] >= DIAGONAL) if IS_UPPER else (offs_n[None, :] - offs_m[:, None] <= DIAGONAL)
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], tl.where(keep, x, 0.0), mask=in_bounds)


@jit
def kb_fp32_sdpa_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    O_ptr,
    S_LEN,
    H_Q,
    stride_qh,
    stride_qm,
    stride_kh,
    stride_kn,
    scale,
    BM: tl.constexpr = 64,
    BN: tl.constexpr = 64,
    HEAD_DIM: tl.constexpr = 64,
):
    """General FP32 tiled scaled dot-product attention kernel."""
    tlx.tile_spec(bm=BM, bn=BN, bk=HEAD_DIM, double_buffer_l0c=True, double_buffer_ub=True, num_stages=2)
    tlx.recurrence("online_softmax", eps_clamp=1e-6)
    pid_m = tl.program_id(0)
    head_q = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, HEAD_DIM)
    q = tl.load(Q_ptr + head_q * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :], mask=(offs_m[:, None] < S_LEN), other=0.0)
    m_i = tl.full((BM,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((BM,), dtype=tl.float32)
    acc = tl.zeros((BM, HEAD_DIM), dtype=tl.float32)
    for start_n in range(0, S_LEN, BN):
        offs_n = start_n + tl.arange(0, BN)
        k = tl.load(K_ptr + head_q * stride_kh + offs_n[:, None] * stride_kn + offs_d[None, :], mask=(offs_n[:, None] < S_LEN), other=0.0)
        v = tl.load(V_ptr + head_q * stride_kh + offs_n[:, None] * stride_kn + offs_d[None, :], mask=(offs_n[:, None] < S_LEN), other=0.0)
        qk = tl.dot(q, tl.trans(k)) * scale
        m_new = tl.maximum(m_i, tl.max(qk, axis=1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p, v)
        m_i = m_new
    tl.store(O_ptr + head_q * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :], acc / (l_i[:, None] + 1e-6), mask=(offs_m[:, None] < S_LEN))


ALL_KB_PRIMITIVE_KERNELS = (
    kb_relu_kernel,
    kb_leaky_relu_kernel,
    kb_sigmoid_kernel,
    kb_tanh_kernel,
    kb_silu_kernel,
    kb_gelu_kernel,
    kb_selu_kernel,
    kb_elu_kernel,
    kb_hardsigmoid_kernel,
    kb_hardswish_kernel,
    kb_softplus_kernel,
    kb_softsign_kernel,
    kb_mish_kernel,
    kb_clamp_kernel,
    kb_abs_kernel,
    kb_exp_kernel,
    kb_log_kernel,
    kb_sqrt_kernel,
    kb_rsqrt_kernel,
    kb_neg_kernel,
    kb_square_kernel,
    kb_cube_kernel,
    kb_add_kernel,
    kb_add_simt_kernel,
    kb_sub_kernel,
    kb_mul_kernel,
    kb_div_kernel,
    kb_add_scalar_kernel,
    kb_rsub_scalar_kernel,
    kb_mul_scalar_kernel,
    kb_affine_norm_elem_kernel,
    kb_smooth_l1_elem_kernel,
    kb_kl_div_elem_kernel,
    kb_triplet_elem_kernel,
    kb_sq_diff_kernel,
    kb_row_sum_kernel,
    kb_row_max_kernel,
    kb_row_min_kernel,
    kb_row_sum_sq_kernel,
    kb_row_l1_sum_kernel,
    kb_row_softmax_kernel,
    kb_row_log_softmax_kernel,
    kb_row_layer_norm_kernel,
    kb_row_cumsum_kernel,
    kb_row_cumprod_kernel,
    kb_mask_mul_i8_kernel,
    kb_w4a16_dequant_pair_kernel,
    kb_im2col_nd_kernel,
    kb_im2col_transpose_nd_kernel,
    kb_depthwise_conv2d_kernel,
    kb_maxpool_nd_kernel,
    kb_avgpool_nd_kernel,
    kb_fp32_matmul_relu_kernel,
    kb_col2im_nd_kernel,
    kb_fp32_matmul_kernel,
    kb_argmax_row_kernel,
    kb_argmin_row_kernel,
    kb_cross_entropy_idx_kernel,
    kb_tri_mask_2d_kernel,
    kb_fp32_sdpa_kernel,
    kb_fp32_matmul_splitk_kernel,
    kb_channel_affine_simd_kernel,
    kb_row_affine_simd_kernel,
    kb_group_affine_simd_kernel,
    kb_bcast_binary_3d_kernel,
    kb_bcast_rowvec_2d_kernel,
    kb_mid_sum_kernel,
    kb_mid_sum_sq_kernel,
    kb_mid_l1_kernel,
    kb_mid_max_kernel,
    kb_mid_min_kernel,
    kb_mid_argmax_kernel,
    kb_mid_argmin_kernel,
    kb_wide_row_sum_kernel,
    kb_wide_row_sum_sq_kernel,
    kb_wide_row_l1_kernel,
    kb_wide_row_max_kernel,
    kb_wide_row_min_kernel,
    kb_wide_row_mean_invstd_kernel,
    kb_wide_softmax_kernel,
    kb_wide_cross_entropy_idx_kernel,
    kb_wide_argmax_kernel,
    kb_wide_argmin_kernel,
    kb_mid_softmax_kernel,
    kb_mid_logsumexp_kernel,
    kb_row_softmax_simt_kernel,
    kb_row_log_softmax_simt_kernel,
    kb_group_norm_2d_kernel,
    kb_wide_gemv_kernel,
    kb_wide_smooth_l1_sum_kernel,
    kb_wide_kl_div_sum_kernel,
    kb_wide_hinge_loss_sum_kernel,
    kb_wide_hinge_1d_tgt_sum_kernel,
    kb_fp32_bmm_kernel,
    kb_bmm_kernel,
    kb_wide_causal_scale_softmax_kernel,
    kb_wide_ce_fwd_bwd_simd_kernel,
    kb_group_nibble_dequant_kernel,
    kb_interleave2_w_kernel,
)


# ============================================================================
# 3. Composable Zero-Fallback Launchers (ALLOWED_ALLOC_OPS + Native Kernels)
# ============================================================================

def _launch_elem_1(kernel: Any, x: Any, *scalars: float) -> Any:
    import torch
    xc = x.contiguous()
    out = torch.empty_like(xc)
    kernel[(a950.cdiv(xc.numel(), _BLOCK),)](xc, out, *scalars, BLOCK=_BLOCK)
    return out


def _broadcast_pair(a: Any, b: Any) -> tuple[Any, Any]:
    import torch
    if a.shape == b.shape:
        return a.contiguous(), b.contiguous()
    out_shape = torch.broadcast_shapes(a.shape, b.shape)
    return a.expand(out_shape).contiguous(), b.expand(out_shape).contiguous()


_BCAST_BIN_CODE: dict[Any, int] = {
    kb_add_kernel: 0,
    kb_add_simt_kernel: 0,
    kb_sub_kernel: 1,
    kb_mul_kernel: 2,
    kb_div_kernel: 3,
}


def _try_launch_zero_copy_bcast(op_code: int, a: Any, b: Any) -> Any | None:
    import torch

    if a.dtype != b.dtype or a.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        return None
    out_shape = tuple(int(s) for s in torch.broadcast_shapes(a.shape, b.shape))
    nd = len(out_shape)
    sa = (1,) * (nd - a.ndim) + tuple(int(s) for s in a.shape)
    sb = (1,) * (nd - b.ndim) + tuple(int(s) for s in b.shape)

    if sa == out_shape:
        t_full, t_small, rev = a, b, False
        ss = sb
    elif sb == out_shape:
        t_full, t_small, rev = b, a, True
        ss = sa
    else:
        return None

    def _bcast_grid(sl: int, inn: int) -> tuple[int]:
        return (max(sl, min(72, sl * a950.cdiv(inn, _BLOCK))),)

    # Case 1: t_small broadcasts trailing dims `k` (`INNER >= 32`) -> [OUTER, MID, INNER]
    # Suffix of 1s in ss
    k_ones = 0
    while k_ones < nd and ss[nd - 1 - k_ones] == 1 and out_shape[nd - 1 - k_ones] > 1:
        k_ones += 1
    if k_ones >= 1:
        inner = math.prod(out_shape[nd - k_ones:])
        if inner >= 32:
            prefix_s = ss[: nd - k_ones]
            prefix_f = out_shape[: nd - k_ones]
            if prefix_s == prefix_f:
                slices = math.prod(prefix_f) if prefix_f else 1
                if slices >= 1:
                    fc = t_full.contiguous()
                    sc = t_small.contiguous()
                    out = torch.empty_like(fc)
                    kb_bcast_binary_3d_kernel[_bcast_grid(slices, inner)](
                        fc, sc, out, slices, 1, inner,
                        OP_CODE=op_code, B_HAS_OUTER=True, REV=rev, BLOCK_N=_BLOCK,
                    )
                    return out
            # Check single middle dim broadcast: (1, ..., 1, MID, 1, ..., 1)
            non_ones = [i for i, d in enumerate(prefix_s) if d != 1]
            if len(non_ones) == 1 and prefix_s[non_ones[0]] == prefix_f[non_ones[0]] and non_ones[0] == len(prefix_s) - 1:
                mid = int(prefix_f[-1])
                outer = math.prod(prefix_f[:-1]) if len(prefix_f) > 1 else 1
                slices = outer * mid
                fc = t_full.contiguous()
                sc = t_small.contiguous()
                out = torch.empty_like(fc)
                kb_bcast_binary_3d_kernel[_bcast_grid(slices, inner)](
                    fc, sc, out, slices, mid, inner,
                    OP_CODE=op_code, B_HAS_OUTER=False, REV=rev, BLOCK_N=_BLOCK,
                )
                return out

    # Case 2: t_small broadcasts leading dims (1, ..., 1, *tail) matching out_shape -> [N_ROWS, INNER]
    lead_ones = 0
    while lead_ones < nd and ss[lead_ones] == 1 and out_shape[lead_ones] > 1:
        lead_ones += 1
    if lead_ones >= 1 and ss[lead_ones:] == out_shape[lead_ones:]:
        n_rows = math.prod(out_shape[:lead_ones])
        inner = math.prod(out_shape[lead_ones:])
        if inner >= 32 and n_rows >= 2:
            fc = t_full.contiguous()
            sc = t_small.contiguous()
            out = torch.empty_like(fc)
            kb_bcast_rowvec_2d_kernel[_bcast_grid(n_rows, inner)](
                fc, sc, out, n_rows, inner, 1, OP_CODE=op_code, B_HAS_OUTER=False, REV=rev, BLOCK_N=_BLOCK,
            )
            return out

    # Case 3: t_small broadcasts single contiguous middle block `(OUTER, 1.., INNER)` matching outer & inner -> [OUTER*R, INNER]
    first_diff = 0
    while first_diff < nd and ss[first_diff] == out_shape[first_diff]:
        first_diff += 1
    mid_end = first_diff
    while mid_end < nd and ss[mid_end] == 1 and out_shape[mid_end] > 1:
        mid_end += 1
    if mid_end > first_diff and mid_end < nd and ss[mid_end:] == out_shape[mid_end:]:
        outer = math.prod(out_shape[:first_diff]) if first_diff > 0 else 1
        r_dim = math.prod(out_shape[first_diff:mid_end])
        inner = math.prod(out_shape[mid_end:])
        if inner >= 32 and r_dim >= 2:
            fc = t_full.contiguous()
            sc = t_small.contiguous()
            out = torch.empty_like(fc)
            kb_bcast_rowvec_2d_kernel[_bcast_grid(outer * r_dim, inner)](
                fc, sc, out, outer * r_dim, inner, r_dim,
                OP_CODE=op_code, B_HAS_OUTER=True, REV=rev, BLOCK_N=_BLOCK,
            )
            return out
    return None


def _launch_elem_2(kernel: Any, a: Any, b: Any, *scalars: float) -> Any:
    import torch
    if a.shape != b.shape and not scalars:
        op_code = _BCAST_BIN_CODE.get(kernel)
        if op_code is not None:
            res = _try_launch_zero_copy_bcast(op_code, a, b)
            if res is not None:
                return res
    ac, bc = _broadcast_pair(a, b)
    out = torch.empty_like(ac)
    kernel[(a950.cdiv(ac.numel(), _BLOCK),)](ac, bc, out, *scalars, BLOCK=_BLOCK)
    return out


def _choose_chunk(r: int, max_chunk: int = _CHUNK) -> int:
    if r <= max_chunk:
        return r
    for c in (1024, 512, 256, 128, 64, 32):
        if c <= max_chunk and (r % c) == 0:
            return c
    return max_chunk


def _pad_last_dim(x2d: Any, target_cols: int, pad_val: float) -> Any:
    import torch
    rows, cols = x2d.shape
    if cols == target_cols:
        return x2d.contiguous()
    buf = torch.empty((rows, target_cols), device=x2d.device, dtype=x2d.dtype)
    buf.fill_(pad_val)
    buf[:, :cols].copy_(x2d)
    return buf


def reduce_last_dim(x2d: Any, kind: str) -> Any:
    """Arbitrary-width 2D `[outer, R] -> [outer]` reduction using SimdVF wide-row streaming kernels."""
    import torch

    rows, cols = x2d.shape
    if cols == 1:
        if kind == "l1":
            return _launch_elem_1(kb_abs_kernel, x2d).reshape((rows,))
        if kind == "sum_sq":
            return _launch_elem_1(kb_square_kernel, x2d).reshape((rows,))
        return x2d.contiguous().reshape((rows,))

    xc = x2d.contiguous()
    if x2d.dtype in (torch.float32, torch.bfloat16, torch.float16):
        if 64 <= cols <= 1024 and (cols * x2d.element_size()) % 32 == 0 and rows >= 32:
            row_k = {
                "sum": kb_row_sum_kernel,
                "l1": kb_row_l1_sum_kernel,
                "sum_sq": kb_row_sum_sq_kernel,
                "max": kb_row_max_kernel,
                "min": kb_row_min_kernel,
            }[kind]
            out_1d = torch.empty((rows,), device=xc.device, dtype=torch.float32)
            row_k[(rows,)](xc, out_1d, BLOCK_N=cols)
            return out_1d
        wide_first = {
            "sum": kb_wide_row_sum_kernel,
            "l1": kb_wide_row_l1_kernel,
            "sum_sq": kb_wide_row_sum_sq_kernel,
            "max": kb_wide_row_max_kernel,
            "min": kb_wide_row_min_kernel,
        }[kind]
        wide_tree = kb_wide_row_max_kernel if kind == "max" else (kb_wide_row_min_kernel if kind == "min" else kb_wide_row_sum_kernel)
        if rows < 48 and cols >= 65536:
            n_splits = 1
            for cand in (72, 64, 48, 36, 32, 24, 16, 12, 8, 6, 4, 2):
                if rows * cand <= 144 and (cols % cand) == 0 and (cols // cand) >= 16384:
                    n_splits = cand
                    break
            if n_splits > 1:
                sub_c = cols // n_splits
                part = torch.empty((rows * n_splits,), device=xc.device, dtype=torch.float32)
                wide_first[(rows * n_splits,)](xc.reshape((rows * n_splits, sub_c)), part, rows * n_splits, sub_c, BLOCK_N=16384)
                out_1d = torch.empty((rows,), device=xc.device, dtype=torch.float32)
                wide_tree[(rows,)](part.reshape((rows, n_splits)), out_1d, rows, n_splits, BLOCK_N=16384)
                return out_1d
        out_1d = torch.empty((rows,), device=xc.device, dtype=torch.float32)
        wide_first[(rows,)](xc, out_1d, rows, cols, BLOCK_N=16384)
        return out_1d

    pad_ident = {"sum": 0.0, "l1": 0.0, "sum_sq": 0.0, "max": -3.4e38, "min": 3.4e38}[kind]
    first_kernel = {
        "sum": kb_row_sum_kernel,
        "l1": kb_row_l1_sum_kernel,
        "sum_sq": kb_row_sum_sq_kernel,
        "max": kb_row_max_kernel,
        "min": kb_row_min_kernel,
    }[kind]
    tree_kernel = kb_row_max_kernel if kind == "max" else (kb_row_min_kernel if kind == "min" else kb_row_sum_kernel)

    cur = xc
    step = 0
    while cur.shape[1] > 1:
        r_outer, r_cols = cur.shape
        if r_cols <= _CHUNK:
            out_1d = torch.empty((r_outer,), device=cur.device, dtype=torch.float32)
            k = first_kernel if step == 0 else tree_kernel
            k[(r_outer,)](cur, out_1d, BLOCK_N=r_cols)
            return out_1d
        chunk = _choose_chunk(r_cols, _CHUNK)
        n_chunks = (r_cols + chunk - 1) // chunk
        padded = _pad_last_dim(cur, n_chunks * chunk, pad_ident)
        folded = padded.reshape((r_outer * n_chunks, chunk))
        out_flat = torch.empty((r_outer * n_chunks,), device=cur.device, dtype=torch.float32)
        k = first_kernel if step == 0 else tree_kernel
        k[(r_outer * n_chunks,)](folded, out_flat, BLOCK_N=chunk)
        cur = out_flat.reshape((r_outer, n_chunks)).contiguous()
        step += 1
    return cur.reshape((rows,))


def reduce_axis(x: Any, dims: tuple[int, ...] | None, kind: str, *, keepdim: bool = False) -> Any:
    """General N-D axis reduction (`sum`, `mean`, `max`, `min`, `l1`, `sum_sq`), with zero-copy 3D middle-axis fast path."""
    import torch
    ndim = x.ndim
    if dims is None:
        all_dims = tuple(range(ndim))
    else:
        all_dims = tuple(sorted({d % ndim for d in dims}))

    if len(all_dims) > 0 and x.dtype in (torch.float32, torch.bfloat16, torch.float16):
        d0, d1 = all_dims[0], all_dims[-1] + 1
        if d1 < ndim and all_dims == tuple(range(d0, d1)):
            inner = math.prod(int(x.shape[i]) for i in range(d1, ndim))
            if inner >= 32:
                outer = math.prod(int(x.shape[i]) for i in range(0, d0)) if d0 > 0 else 1
                r_size = math.prod(int(x.shape[i]) for i in range(d0, d1))
                mid_k = {
                    "sum": kb_mid_sum_kernel,
                    "mean": kb_mid_sum_kernel,
                    "sum_sq": kb_mid_sum_sq_kernel,
                    "l1": kb_mid_l1_kernel,
                    "max": kb_mid_max_kernel,
                    "min": kb_mid_min_kernel,
                }[kind]
                xc = x.contiguous()
                out_dt = torch.float32 if kind in ("sum", "mean", "sum_sq", "l1") else x.dtype
                out_flat = torch.empty((outer * inner,), device=x.device, dtype=out_dt)
                base_tiles = outer * a950.cdiv(inner, 2048)
                split_r = 1
                if base_tiles < 32 and r_size >= 256:
                    for cand in (64, 32, 16, 8, 4):
                        if r_size % cand == 0 and (r_size // cand) >= 32 and base_tiles * cand <= 256:
                            split_r = cand
                            break
                if split_r > 1:
                    part = torch.empty((outer * split_r * inner,), device=x.device, dtype=out_dt)
                    mid_k[(base_tiles * split_r,)](xc, part, outer * split_r, r_size // split_r, inner, BLOCK_N=2048)
                    stage2_k = kb_mid_sum_kernel if kind in ("sum", "mean", "sum_sq", "l1") else mid_k
                    stage2_k[(max(64, outer * a950.cdiv(inner, 64)),)](part, out_flat, outer, split_r, inner, BLOCK_N=2048)
                else:
                    grid_mid = max(64, outer * a950.cdiv(inner, 256)) if (base_tiles < 64 and inner >= 512) else base_tiles
                    mid_k[(grid_mid,)](xc, out_flat, outer, r_size, inner, BLOCK_N=2048)
                if kind == "mean" and r_size > 1:
                    out_flat = _launch_elem_1(kb_mul_scalar_kernel, out_flat, float(1.0 / r_size))
                out_shape = tuple((1 if i in all_dims else int(x.shape[i])) for i in range(ndim)) if keepdim else (
                    tuple(int(x.shape[i]) for i in range(ndim) if i not in all_dims)
                )
                return out_flat.reshape(out_shape)

    keep_dims = [d for d in range(ndim) if d not in all_dims]
    perm = keep_dims + list(all_dims)
    xp = x.permute(perm).contiguous() if perm != list(range(ndim)) else x.contiguous()
    outer_shape = tuple(x.shape[d] for d in keep_dims)
    outer = math.prod(outer_shape) if outer_shape else 1
    r_size = math.prod(x.shape[d] for d in all_dims) if all_dims else 1

    red_kind = "sum" if kind == "mean" else kind
    out_1d = reduce_last_dim(xp.reshape((outer, r_size)), red_kind)
    if kind == "mean" and r_size > 1:
        out_1d = _launch_elem_1(kb_mul_scalar_kernel, out_1d, float(1.0 / r_size))

    if keepdim:
        out_shape = tuple(1 if d in all_dims else x.shape[d] for d in range(ndim))
    else:
        out_shape = outer_shape
    return out_1d.reshape(out_shape)


def causal_scale_softmax(x: Any, l_seq: int, scale: float, *, out_dtype: Any = None) -> Any:
    """Single-dispatch SimdVF fused causal scale + mask + row softmax -> output dtype."""
    import torch
    xc = x.contiguous()
    cols = int(xc.shape[-1])
    rows = int(xc.numel() // cols)
    odt = xc.dtype if out_dtype is None else out_dtype
    out = torch.empty(xc.shape, device=xc.device, dtype=odt)
    kb_wide_causal_scale_softmax_kernel[(rows,)](
        xc.reshape((rows, cols)), out.reshape((rows, cols)), rows, cols, int(l_seq), float(scale), BLOCK_N=8192,
    )
    return out


def softmax_axis(x: Any, dim: int, *, log_softmax: bool = False) -> Any:
    """General arbitrary-width softmax / log_softmax along any axis."""
    import torch
    ndim = x.ndim
    d = dim % ndim
    if d < ndim - 1 and x.dtype in (torch.float32, torch.bfloat16, torch.float16):
        outer = math.prod(int(s) for s in x.shape[:d])
        r_dim = int(x.shape[d])
        inner = math.prod(int(s) for s in x.shape[d + 1 :])
        if inner >= 32 and outer >= 1 and r_dim >= 1:
            xc = x.contiguous()
            out = torch.empty_like(xc)
            n_i = a950.cdiv(inner, 2048)
            kb_mid_softmax_kernel[(outer * n_i,)](
                xc, out, outer, r_dim, inner, IS_LOG=bool(log_softmax), BLOCK_N=2048,
            )
            return out

    perm = [i for i in range(ndim) if i != d] + [d]
    inv_perm = [0] * ndim
    for idx, p in enumerate(perm):
        inv_perm[p] = idx
    xp = x.permute(perm).contiguous() if d != ndim - 1 else x.contiguous()
    p_shape = xp.shape
    cols = p_shape[-1]
    rows = xp.numel() // cols
    x2d = xp.reshape((rows, cols))

    if x.dtype in (torch.float32, torch.bfloat16, torch.float16) and cols < 64:
        out2d = torch.empty_like(x2d)
        k = kb_row_log_softmax_simt_kernel if log_softmax else kb_row_softmax_simt_kernel
        k[(rows,)](x2d, out2d, BLOCK_N=cols)
    elif x.dtype in (torch.float32, torch.bfloat16, torch.float16) and 64 <= cols <= 1024 and (cols * x.element_size()) % 32 == 0 and rows >= 32:
        out2d = torch.empty_like(x2d)
        k = kb_row_log_softmax_kernel if log_softmax else kb_row_softmax_kernel
        k[(rows,)](x2d, out2d, BLOCK_N=cols)
    elif x.dtype in (torch.float32, torch.bfloat16, torch.float16) and cols >= 32:
        out2d = torch.empty_like(x2d)
        kb_wide_softmax_kernel[(rows,)](x2d, out2d, rows, cols, IS_LOG=bool(log_softmax), BLOCK_N=8192)
    elif cols <= _CHUNK:
        out2d = torch.empty_like(x2d)
        k = kb_row_log_softmax_simt_kernel if log_softmax else kb_row_softmax_simt_kernel
        k[(rows,)](x2d, out2d, BLOCK_N=cols)
    else:
        row_max = reduce_last_dim(x2d, "max").reshape((rows, 1))
        shifted = _launch_elem_2(kb_sub_kernel, x2d, row_max)
        ex = _launch_elem_1(kb_exp_kernel, shifted)
        denom = reduce_last_dim(ex, "sum").reshape((rows, 1))
        if log_softmax:
            log_denom = _launch_elem_1(kb_log_kernel, denom)
            out2d = _launch_elem_2(kb_sub_kernel, shifted, log_denom)
        else:
            out2d = _launch_elem_2(kb_div_kernel, ex, denom)

    out_p = out2d.reshape(p_shape)
    return out_p.permute(inv_perm).contiguous() if d != ndim - 1 else out_p


def logsumexp_axis(x: Any, dims: tuple[int, ...], *, keepdim: bool = False) -> Any:
    import torch

    ndim = x.ndim
    red_set = {d % ndim for d in dims}
    if len(red_set) == 1 and x.dtype in (torch.float32, torch.bfloat16, torch.float16):
        d = next(iter(red_set))
        outer = math.prod(int(s) for s in x.shape[:d]) if d > 0 else 1
        r_dim = int(x.shape[d])
        inner = math.prod(int(s) for s in x.shape[d + 1 :]) if d + 1 < ndim else 1
        if inner >= 32 and r_dim >= 2:
            xc = x.contiguous()
            out_mid = torch.empty((outer, inner), device=xc.device, dtype=xc.dtype)
            n_i = (inner + 2047) // 2048
            kb_mid_logsumexp_kernel[(outer * n_i,)](xc, out_mid, outer, r_dim, inner, BLOCK_N=2048)
            out_shape = tuple(1 if i == d else int(x.shape[i]) for i in range(ndim)) if keepdim else tuple(int(x.shape[i]) for i in range(ndim) if i != d)
            return out_mid.reshape(out_shape)

    m = reduce_axis(x, dims, "max", keepdim=True)
    shifted = _launch_elem_2(kb_sub_kernel, x, m)
    ex = _launch_elem_1(kb_exp_kernel, shifted)
    s = reduce_axis(ex, dims, "sum", keepdim=True)
    lse = _launch_elem_2(kb_add_kernel, m, _launch_elem_1(kb_log_kernel, s))
    if keepdim:
        return lse
    out_shape = tuple(x.shape[d] for d in range(ndim) if d not in red_set)
    return lse.reshape(out_shape)


def scan_axis(x: Any, dim: int, *, kind: str = "sum", reverse: bool = False, exclusive: bool = False) -> Any:
    """Hierarchical chunked block scan (`cumsum`/`cumprod`, forward/reverse, inclusive/exclusive)."""
    import torch
    ndim = x.ndim
    d = dim % ndim
    perm = [i for i in range(ndim) if i != d] + [d]
    inv_perm = [0] * ndim
    for idx, p in enumerate(perm):
        inv_perm[p] = idx
    xp = x.permute(perm).contiguous() if d != ndim - 1 else x.contiguous()
    p_shape = xp.shape
    cols = p_shape[-1]
    rows = xp.numel() // cols
    x2d = xp.reshape((rows, cols))

    scan_k = kb_row_cumprod_kernel if kind == "prod" else kb_row_cumsum_kernel
    comb_k = kb_mul_kernel if kind == "prod" else kb_add_kernel
    ident = 1.0 if kind == "prod" else 0.0

    def _scan_2d(mat: Any, rev: bool, excl: bool) -> Any:
        r_m, c_m = mat.shape
        if c_m <= _CHUNK:
            out = torch.empty_like(mat)
            scan_k[(r_m,)](mat, out, BLOCK_N=c_m, REVERSE=rev, EXCLUSIVE=excl)
            return out
        chunk = _choose_chunk(c_m, _CHUNK)
        n_chunks = (c_m + chunk - 1) // chunk
        padded = _pad_last_dim(mat, n_chunks * chunk, ident)
        folded = padded.reshape((r_m * n_chunks, chunk))
        # Step 1: local scan per chunk
        local = torch.empty_like(folded)
        scan_k[(r_m * n_chunks,)](folded, local, BLOCK_N=chunk, REVERSE=rev, EXCLUSIVE=excl)
        # Step 2: extract inclusive chunk total for each chunk
        if excl:
            # inclusive_total = comb(local_edge, input_edge)
            edge_idx = 0 if rev else (chunk - 1)
            local_3d = local.reshape((r_m, n_chunks, chunk))
            pad_3d = padded.reshape((r_m, n_chunks, chunk))
            totals = _launch_elem_2(comb_k, local_3d[:, :, edge_idx], pad_3d[:, :, edge_idx])
        else:
            edge_idx = 0 if rev else (chunk - 1)
            totals = local.reshape((r_m, n_chunks, chunk))[:, :, edge_idx].contiguous()
        # Step 3: exclusive scan over chunk totals (recursively handles >1024 chunks!)
        offsets = _scan_2d(totals, rev, True)
        # Step 4: combine chunk offsets into every chunk element
        combined = _launch_elem_2(comb_k, local.reshape((r_m, n_chunks, chunk)), offsets.reshape((r_m, n_chunks, 1)))
        full = combined.reshape((r_m, n_chunks * chunk))
        return full[:, :c_m].contiguous() if c_m != n_chunks * chunk else full

    out2d = _scan_2d(x2d, reverse, exclusive)
    out_p = out2d.reshape(p_shape)
    return out_p.permute(inv_perm).contiguous() if d != ndim - 1 else out_p


def group_affine_norm(
    x: Any,
    norm_dims: tuple[int, ...],
    weight: Any | None,
    bias: Any | None,
    eps: float,
    *,
    param_shape: tuple[int, ...] | None = None,
) -> Any:
    """Zero-copy LayerNorm / InstanceNorm / GroupNorm using single-pass wide-row mean/inv_std + SimdVF affine."""
    import torch

    n_elems = math.prod(x.shape[d % x.ndim] for d in norm_dims)
    norm_set = tuple(sorted({d % x.ndim for d in norm_dims}))
    if (
        x.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and x.ndim >= 3
        and norm_set == tuple(range(2, x.ndim))
        and param_shape is not None
        and len(param_shape) == x.ndim
        and math.prod(int(s) for s in x.shape[3:]) == 1
    ):
        n_b, g_dim, cpg = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
        c_tot = g_dim * cpg
        wb_cnt = (1 if weight is not None else 0) + (1 if bias is not None else 0)
        row_al = (c_tot * x.element_size() + 511) & ~511
        gn_fit = (
            (cpg >= 8 and (cpg % 8 == 0) and (4 + wb_cnt) * row_al <= 245760 - 512)
            if x.dtype == torch.float32
            else (cpg >= 2 and 6 * row_al <= 196608)
        )
        if (
            gn_fit
            and int(param_shape[1]) == g_dim
            and int(param_shape[2]) == cpg
            and (weight is None or int(weight.numel()) == c_tot)
            and (bias is None or int(bias.numel()) == c_tot)
        ):
            xc = x.contiguous()
            out = torch.empty_like(xc)
            w1d = weight.reshape((c_tot,)).contiguous() if weight is not None else xc
            b1d = bias.reshape((c_tot,)).contiguous() if bias is not None else xc
            kb_group_norm_2d_kernel[(max(1, n_b),)](
                xc, w1d, b1d, out, n_b, g_dim, cpg, float(eps),
                HAS_W=(weight is not None), HAS_B=(bias is not None),
            )
            return out
    trailing_contig = (len(norm_set) >= 1 and norm_set == tuple(range(norm_set[0], x.ndim)) and n_elems >= 32)
    if trailing_contig and x.dtype in (torch.float32, torch.bfloat16, torch.float16):
        xc = x.contiguous()
        n_rows = xc.numel() // n_elems
        norm_tail = tuple(int(x.shape[d]) for d in norm_set)
        w_ok = (weight is None) or (
            int(weight.numel()) == n_elems
            and (param_shape is None or (math.prod(param_shape) == n_elems and param_shape[-len(norm_set):] == norm_tail))
        )
        b_ok = (bias is None) or (
            int(bias.numel()) == n_elems
            and (param_shape is None or (math.prod(param_shape) == n_elems and param_shape[-len(norm_set):] == norm_tail))
        )
        if 64 <= n_elems <= 1024 and (n_elems * x.element_size()) % 32 == 0 and n_rows >= 32 and w_ok and b_ok:
            out = torch.empty_like(xc)
            w1d = weight.reshape((n_elems,)).contiguous() if weight is not None else xc
            b1d = bias.reshape((n_elems,)).contiguous() if bias is not None else xc
            kb_row_layer_norm_kernel[(n_rows,)](
                xc, w1d, b1d, out, float(eps),
                HAS_W=(weight is not None), HAS_B=(bias is not None), BLOCK_N=n_elems,
            )
            return out
        mean1d = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        inv_std1d = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        kb_wide_row_mean_invstd_kernel[(n_rows,)](xc, mean1d, inv_std1d, n_rows, n_elems, float(eps), BLOCK_N=16384)
        if len(norm_dims) >= 2 and norm_dims == tuple(range(2, x.ndim)):
            if x.ndim >= 3 and param_shape is not None and len(param_shape) == x.ndim and param_shape[1] > 1 and math.prod(param_shape) == int(param_shape[1]):
                n_b, c_dim = int(x.shape[0]), int(x.shape[1])
                inner = math.prod(int(s) for s in x.shape[2:])
                if inner >= 32:
                    out = torch.empty_like(xc)
                    w1 = weight.reshape((c_dim,)).contiguous() if weight is not None else torch.ones((c_dim,), device=x.device, dtype=torch.float32)
                    b1 = bias.reshape((c_dim,)).contiguous() if bias is not None else torch.zeros((c_dim,), device=x.device, dtype=torch.float32)
                    kb_group_affine_simd_kernel[(n_b * c_dim,)](
                        xc, mean1d, inv_std1d,
                        w1, b1, out, n_b * c_dim, c_dim, c_dim, 1, inner,
                        HAS_WB=(weight is not None or bias is not None), BLOCK_N=_BLOCK,
                    )
                    return out
            if x.ndim >= 4 and param_shape is not None and len(param_shape) == x.ndim and int(param_shape[1]) * int(param_shape[2]) > 1:
                n_b, g_dim, cpg = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
                c_dim = g_dim * cpg
                inner = math.prod(int(s) for s in x.shape[3:])
                if inner >= 32:
                    out = torch.empty_like(xc)
                    w1 = weight.reshape((c_dim,)).contiguous() if weight is not None else torch.ones((c_dim,), device=x.device, dtype=torch.float32)
                    b1 = bias.reshape((c_dim,)).contiguous() if bias is not None else torch.zeros((c_dim,), device=x.device, dtype=torch.float32)
                    kb_group_affine_simd_kernel[(n_b * c_dim,)](
                        xc, mean1d, inv_std1d,
                        w1, b1, out, n_b * c_dim, c_dim, g_dim, cpg, inner,
                        HAS_WB=(weight is not None or bias is not None), BLOCK_N=_BLOCK,
                    )
                    return out
        mean_view = mean1d.reshape(tuple(1 if d in norm_set else int(x.shape[d]) for d in range(x.ndim)))
        inv_view = inv_std1d.reshape(mean_view.shape)
        normed = _launch_elem_2(kb_mul_kernel, _launch_elem_2(kb_sub_kernel, xc, mean_view), inv_view)
        if weight is not None:
            wv = weight.reshape(param_shape) if param_shape is not None else weight
            normed = _launch_elem_2(kb_mul_kernel, normed, wv)
        if bias is not None:
            bv = bias.reshape(param_shape) if param_shape is not None else bias
            normed = _launch_elem_2(kb_add_kernel, normed, bv)
        return normed

    mean = reduce_axis(x, norm_dims, "mean", keepdim=True)
    diff = _launch_elem_2(kb_sub_kernel, x, mean)
    var = reduce_axis(diff, norm_dims, "sum_sq", keepdim=True)
    var = _launch_elem_1(kb_mul_scalar_kernel, var, float(1.0 / n_elems))
    inv_std = _launch_elem_1(kb_rsqrt_kernel, _launch_elem_1(kb_add_scalar_kernel, var, float(eps)))

    # Fast zero-copy path A: InstanceNorm [N, C, *sp] (norm_dims == (2..)) or GroupNorm [N, G, CPG, *sp]
    if x.dtype in (torch.float32, torch.bfloat16, torch.float16):
        if len(norm_dims) >= 2 and norm_dims == tuple(range(2, x.ndim)):
            if x.ndim >= 3 and param_shape is not None and len(param_shape) == x.ndim and param_shape[1] > 1 and math.prod(param_shape) == int(param_shape[1]):
                n_b, c_dim = int(x.shape[0]), int(x.shape[1])
                inner = math.prod(int(s) for s in x.shape[2:])
                if inner >= 32:
                    xc = x.contiguous()
                    out = torch.empty_like(xc)
                    w1 = weight.reshape((c_dim,)).contiguous() if weight is not None else torch.ones((c_dim,), device=x.device, dtype=torch.float32)
                    b1 = bias.reshape((c_dim,)).contiguous() if bias is not None else torch.zeros((c_dim,), device=x.device, dtype=torch.float32)
                    kb_group_affine_simd_kernel[(n_b * c_dim,)](
                        xc, mean.reshape((n_b * c_dim,)).contiguous(), inv_std.reshape((n_b * c_dim,)).contiguous(),
                        w1, b1, out, n_b * c_dim, c_dim, c_dim, 1, inner,
                        HAS_WB=(weight is not None or bias is not None), BLOCK_N=_BLOCK,
                    )
                    return out
            if x.ndim >= 4 and param_shape is not None and len(param_shape) == x.ndim and int(param_shape[1]) * int(param_shape[2]) > 1:
                n_b, g_dim, cpg = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
                c_dim = g_dim * cpg
                inner = math.prod(int(s) for s in x.shape[3:])
                if inner >= 32:
                    xc = x.contiguous()
                    out = torch.empty_like(xc)
                    w1 = weight.reshape((c_dim,)).contiguous() if weight is not None else torch.ones((c_dim,), device=x.device, dtype=torch.float32)
                    b1 = bias.reshape((c_dim,)).contiguous() if bias is not None else torch.zeros((c_dim,), device=x.device, dtype=torch.float32)
                    kb_group_affine_simd_kernel[(n_b * c_dim,)](
                        xc, mean.reshape((n_b * g_dim,)).contiguous(), inv_std.reshape((n_b * g_dim,)).contiguous(),
                        w1, b1, out, n_b * c_dim, c_dim, g_dim, cpg, inner,
                        HAS_WB=(weight is not None or bias is not None), BLOCK_N=_BLOCK,
                    )
                    return out
        if n_elems >= 32:
            normed = _launch_elem_2(kb_mul_kernel, diff, inv_std)
            if weight is not None:
                wv = weight.reshape(param_shape) if param_shape is not None else weight
                normed = _launch_elem_2(kb_mul_kernel, normed, wv)
            if bias is not None:
                bv = bias.reshape(param_shape) if param_shape is not None else bias
                normed = _launch_elem_2(kb_add_kernel, normed, bv)
            return normed

    m_exp = mean.expand_as(x).contiguous()
    v_exp = var.expand_as(x).contiguous()
    if weight is not None:
        w_view = weight.reshape(param_shape) if param_shape is not None else weight
        w_exp = w_view.expand_as(x).contiguous()
    else:
        w_exp = torch.ones((1,), device=x.device, dtype=x.dtype).expand_as(x).contiguous()
    if bias is not None:
        b_view = bias.reshape(param_shape) if param_shape is not None else bias
        b_exp = b_view.expand_as(x).contiguous()
    else:
        b_exp = torch.zeros((1,), device=x.device, dtype=x.dtype).expand_as(x).contiguous()

    xc = x.contiguous()
    out = torch.empty_like(xc)
    kb_affine_norm_elem_kernel[(a950.cdiv(xc.numel(), _BLOCK),)](
        xc, m_exp, v_exp, w_exp, b_exp, out, float(eps), BLOCK=_BLOCK,
    )
    return out


def pool_nd(
    x: Any,
    *,
    spatial_dims: int,
    mode: str,
    kernel_size: tuple[int, ...],
    stride: tuple[int, ...],
    padding: tuple[int, ...],
    dilation: tuple[int, ...],
) -> Any:
    """Single-dispatch 1D/2D/3D MaxPool & AvgPool via general_scf_program (0 UB, 0 HBM scratch)."""
    import torch

    n_batch, channels = int(x.shape[0]), int(x.shape[1])
    in_sp = tuple(int(x.shape[2 + i]) for i in range(spatial_dims))
    out_sp = tuple(
        (in_sp[i] + 2 * padding[i] - dilation[i] * (kernel_size[i] - 1) - 1) // stride[i] + 1
        for i in range(spatial_dims)
    )
    # Pad spatial tuples on the left to 3D (D, H, W)
    pad_n = 3 - spatial_dims
    d_in, h_in, w_in = (1,) * pad_n + in_sp
    d_out, h_out, w_out = (1,) * pad_n + out_sp
    kd, kh, kw = (1,) * pad_n + kernel_size
    sd, sh, sw = (1,) * pad_n + stride
    pd, ph, pw = (0,) * pad_n + padding
    dd, dh, dw = (1,) * pad_n + dilation

    kern = kb_maxpool_nd_kernel if mode == "max" else kb_avgpool_nd_kernel
    out = torch.empty((n_batch, channels, *out_sp), device=x.device, dtype=x.dtype)
    in_per_sample = channels * d_in * h_in * w_in
    out_per_sample = channels * d_out * h_out * w_out
    # Keep flat element index int32-safe; SimdVF pool uses int64 input offsets so only output count is bounded
    if x.dtype == torch.float32 and dd == 1 and dh == 1 and dw == 1 and sw in (1, 2) and kw <= 16:
        b_step = max(1, min(n_batch, 1_500_000_000 // max(1, out_per_sample)))
    else:
        b_step = max(1, min(n_batch, 1_000_000_000 // max(1, max(in_per_sample, out_per_sample))))
    for b0 in range(0, n_batch, b_step):
        b1 = min(n_batch, b0 + b_step)
        xb = x.contiguous() if (b0 == 0 and b1 == n_batch) else x[b0:b1].contiguous()
        ob = out if (b0 == 0 and b1 == n_batch) else out[b0:b1]
        tot_out = int(ob.numel())
        kern[(tot_out,)](
            xb, ob, tot_out, d_in, h_in, w_in, d_out, h_out, w_out,
            KD=kd, KH=kh, KW=kw, SD=sd, SH=sh, SW=sw, PD=pd, PH=ph, PW=pw, DD=dd, DH=dh, DW=dw,
        )
    return out


def mask_mul_bool(x: Any, mask: Any) -> Any:
    """Zero-fallback FP32 * bool mask multiply via `int8` view + native SIMT kernel."""
    import torch

    xc, mc = _broadcast_pair(x, mask)
    m_i8 = mc.contiguous()
    out = torch.empty_like(xc)
    kb_mask_mul_i8_kernel[(a950.cdiv(xc.numel(), _BLOCK),)](xc, m_i8, out, BLOCK=_BLOCK)
    return out


def w4a16_dequant(qweight: Any, scales: Any, zeros: Any, group_size: int) -> Any:
    """Zero-fallback group-wise W4A16 nibble dequant (`[N, K//2] uint8 -> [N, K] fp16/bf16`)."""
    import torch

    n_out, k_half = int(qweight.shape[0]), int(qweight.shape[1])
    k_full = k_half * 2
    g_half = group_size // 2
    n_groups = k_full // group_size
    q_i8 = qweight.contiguous()
    if (
        qweight.ndim == 2
        and scales.dtype in (torch.float16, torch.bfloat16)
        and zeros.dtype == scales.dtype
        and g_half >= 32
        and (g_half % 32 == 0)
        and (k_half % 64 == 0)
        and (k_half % g_half == 0)
    ):
        sc = scales.reshape((n_out, n_groups)).contiguous()
        zc = zeros.reshape((n_out, n_groups)).contiguous()
        w_deq = torch.empty((n_out, k_full), device=qweight.device, dtype=scales.dtype)
        kb_group_nibble_dequant_kernel[(n_out,)](
            q_i8, sc, zc, w_deq, n_out, k_half, g_half, BLOCK=1024
        )
        return w_deq
    s_exp = scales.reshape((n_out, n_groups, 1)).expand((n_out, n_groups, g_half)).reshape((n_out, k_half)).contiguous()
    z_exp = zeros.reshape((n_out, n_groups, 1)).expand((n_out, n_groups, g_half)).reshape((n_out, k_half)).contiguous()
    w_lo = torch.empty((n_out, k_half), device=qweight.device, dtype=scales.dtype)
    w_hi = torch.empty((n_out, k_half), device=qweight.device, dtype=scales.dtype)
    kb_w4a16_dequant_pair_kernel[(a950.cdiv(q_i8.numel(), _BLOCK),)](q_i8, s_exp, z_exp, w_lo, w_hi, BLOCK=_BLOCK)
    w_deq = torch.empty((n_out, k_full), device=qweight.device, dtype=scales.dtype)
    w_deq[:, 0::2].copy_(w_lo)
    w_deq[:, 1::2].copy_(w_hi)
    return w_deq


def im2col_nd_view(
    x: Any,
    *,
    spatial_dims: int,
    kernel_size: tuple[int, ...],
    stride: tuple[int, ...],
    padding: tuple[int, ...],
    dilation: tuple[int, ...],
    groups: int = 1,
) -> tuple[Any, tuple[int, ...]]:
    """Zero-fallback 1D/2D/3D im2col materialization using strictly ALLOWED_ALLOC_OPS.

    Returns `(cols, out_spatial)` where `cols` has shape `[groups, N * prod(out_spatial), (C_in // groups) * prod(kernel_size)]`.
    """
    import torch

    n_b, c_in = int(x.shape[0]), int(x.shape[1])
    in_sp = tuple(int(x.shape[2 + i]) for i in range(spatial_dims))
    out_sp = tuple(
        (in_sp[i] + 2 * padding[i] - dilation[i] * (kernel_size[i] - 1) - 1) // stride[i] + 1
        for i in range(spatial_dims)
    )
    if any(p > 0 for p in padding):
        pad_sp = tuple(in_sp[i] + 2 * padding[i] for i in range(spatial_dims))
        xp = torch.zeros((n_b, c_in, *pad_sp), device=x.device, dtype=x.dtype)
        slices = (slice(None), slice(None)) + tuple(
            slice(padding[i], padding[i] + in_sp[i]) for i in range(spatial_dims)
        )
        xp[slices].copy_(x)
    else:
        xp = x.contiguous()

    c_per_g = c_in // groups
    m_pix = n_b * math.prod(out_sp)
    k_col = c_per_g * math.prod(kernel_size)
    cols = torch.empty((groups, m_pix, k_col), device=x.device, dtype=x.dtype)
    # Process per group so tensor rank stays <= 2 + 2*spatial_dims <= 8 (CANN 9.3.0 EZ1001 8D cap!)
    perm = [0] + list(range(2, 2 + spatial_dims)) + [1] + list(range(2 + spatial_dims, 2 + 2 * spatial_dims))
    for g in range(groups):
        xg = xp[:, g * c_per_g : (g + 1) * c_per_g].contiguous()
        st = xg.stride()
        win_shape = (n_b, c_per_g, *out_sp, *kernel_size)
        win_strides = (
            st[0],
            st[1],
            *(st[2 + i] * stride[i] for i in range(spatial_dims)),
            *(st[2 + i] * dilation[i] for i in range(spatial_dims)),
        )
        wins = xg.as_strided(win_shape, win_strides)
        cols[g].copy_(wins.permute(perm).contiguous().reshape((m_pix, k_col)))
    return cols, out_sp


def fp32_matmul(a2: Any, b2: Any, *, relu: bool = False) -> Any:
    """Zero-fallback general FP32 2D GEMM via Cube + automatic Split-K for low-tile large-K."""
    import torch

    m0, k0 = int(a2.shape[0]), int(a2.shape[1])
    _, n0 = int(b2.shape[0]), int(b2.shape[1])
    if (
        not relu
        and n0 == 1
        and m0 * k0 >= 1_048_576
        and a2.dtype == torch.float32
        and b2.dtype == torch.float32
        and a2.stride(1) == 1
    ):
        aa = a2.contiguous()
        xv = b2[:, 0].contiguous()
        cp = torch.empty((m0, 1), device=a2.device, dtype=torch.float32)
        kb_wide_gemv_kernel[(m0,)](aa, xv, cp, m0, k0, BLOCK_N=12288)
        return cp
    aa = a2 if (a2.stride(1) == 1 or a2.stride(0) == 1) else a2.contiguous()
    bb = b2 if (b2.stride(1) == 1 or b2.stride(0) == 1) else b2.contiguous()
    if not relu:
        sk_bm, sk_bn, sk_bk = (128, 128, 32) if (m0 >= 128 and n0 >= 128) else (64, 64, 32)
        mn_tiles = a950.cdiv(m0, sk_bm) * a950.cdiv(n0, sk_bn)
        if mn_tiles < 16 and k0 >= 2048:
            split_k = 1
            for cand in (32, 16, 8, 4, 2):
                if mn_tiles * cand <= 48 and (k0 // cand) >= 256:
                    split_k = cand
                    break
            if split_k > 1:
                cp = torch.zeros((m0, n0), device=a2.device, dtype=torch.float32)
                kb_fp32_matmul_splitk_kernel[(a950.cdiv(m0, sk_bm), a950.cdiv(n0, sk_bn), split_k)](
                    aa, bb, cp, m0, n0, k0,
                    int(aa.stride(0)), int(aa.stride(1)),
                    int(bb.stride(0)), int(bb.stride(1)),
                    int(cp.stride(0)), int(cp.stride(1)),
                    BM=sk_bm, BN=sk_bn, BK=sk_bk, SPLIT_K=split_k,
                )
                return cp

    if m0 >= 256 and n0 >= 256:
        bm, bn, bk = 128, 128, 32
    elif m0 >= 128 and n0 >= 256:
        bm, bn, bk = 128, 256, 32
    elif m0 >= 256 and n0 >= 128:
        bm, bn, bk = 256, 128, 32
    else:
        bm, bn, bk = 64, 64, 32
    cp = torch.empty((m0, n0), device=a2.device, dtype=torch.float32)
    grid = (a950.cdiv(m0, bm) * a950.cdiv(n0, bn),)
    if relu:
        kb_fp32_matmul_relu_kernel[grid](
            aa, bb, cp, m0, n0, k0,
            int(aa.stride(0)), int(aa.stride(1)),
            int(bb.stride(0)), int(bb.stride(1)),
            int(cp.stride(0)), int(cp.stride(1)),
            BM=bm, BN=bn, BK=bk,
        )
    else:
        kb_fp32_matmul_kernel[grid](
            aa, bb, cp, m0, n0, k0,
            int(aa.stride(0)), int(aa.stride(1)),
            int(bb.stride(0)), int(bb.stride(1)),
            int(cp.stride(0)), int(cp.stride(1)),
            BM=bm, BN=bn, BK=bk, STRUCTURE="dense",
        )
    return cp


def argmax_argmin_axis(x: Any, dim: int | None, kind: str = "argmax", keepdim: bool = False) -> Any:
    """Zero-fallback arbitrary-dim `argmax`/`argmin` with SimdVF 3D middle-axis and streaming wide-row kernels."""
    import torch

    assert kind in ("argmax", "argmin")
    kern = kb_argmax_row_kernel if kind == "argmax" else kb_argmin_row_kernel
    wide_kern = kb_wide_argmax_kernel if kind == "argmax" else kb_wide_argmin_kernel
    mid_kern = kb_mid_argmax_kernel if kind == "argmax" else kb_mid_argmin_kernel
    pad_fill = float("-inf") if kind == "argmax" else float("inf")

    if dim is None:
        flat = x.reshape((1, x.numel())).contiguous()
        out_1d = argmax_argmin_axis(flat, 1, kind=kind, keepdim=False)
        return out_1d.reshape(())

    d = dim if dim >= 0 else dim + x.ndim
    if d < x.ndim - 1 and x.dtype in (torch.float32, torch.bfloat16, torch.float16):
        inner = math.prod(int(x.shape[i]) for i in range(d + 1, x.ndim))
        if inner >= 32:
            outer = math.prod(int(x.shape[i]) for i in range(0, d)) if d > 0 else 1
            r_size = int(x.shape[d])
            xc = x.contiguous()
            out_flat = torch.empty((outer * inner,), device=x.device, dtype=torch.int64)
            mid_kern[(outer * a950.cdiv(inner, 2048),)](xc, out_flat, outer, r_size, inner, BLOCK_N=2048)
            out_shape = tuple((1 if i == d else int(x.shape[i])) for i in range(x.ndim)) if keepdim else (
                tuple(int(x.shape[i]) for i in range(x.ndim) if i != d)
            )
            return out_flat.reshape(out_shape)

    if d != x.ndim - 1:
        perm = [i for i in range(x.ndim) if i != d] + [d]
        xp = x.permute(perm).contiguous()
    else:
        xp = x.contiguous()
    outer_shape = tuple(int(s) for s in xp.shape[:-1])
    r = int(xp.shape[-1])
    outer = math.prod(outer_shape) if outer_shape else 1
    x2 = xp.reshape((outer, r))

    if r <= 1024 and (r % 8) == 0 and outer >= 64 and x.dtype == torch.float32:
        out = torch.empty((outer,), device=x.device, dtype=torch.int64)
        kern[(outer,)](x2, out, BLOCK_N=r)
    elif x.dtype in (torch.float32, torch.bfloat16, torch.float16):
        out = torch.empty((outer,), device=x.device, dtype=torch.int64)
        wide_kern[(outer,)](x2, out, outer, r, BLOCK_N=16384)
    elif r <= 8192:
        rp = ((r + 7) // 8) * 8
        buf = torch.full((outer, rp), pad_fill, device=x.device, dtype=x.dtype)
        buf[:, :r].copy_(x2)
        out = torch.empty((outer,), device=x.device, dtype=torch.int64)
        kern[(outer,)](buf, out, BLOCK_N=rp)
    else:
        raise NotImplementedError(f"argmax/argmin R={r} > 8192 unsupported dtype {x.dtype}")

    if keepdim:
        out_shape = list(outer_shape)
        out_shape.insert(d, 1)
        return out.reshape(tuple(out_shape))
    return out.reshape(outer_shape) if outer_shape else out.reshape(())


def cross_entropy_idx(logits: Any, targets: Any, *, reduction: str = "mean") -> Any:
    """Zero-fallback arbitrary-width `F.cross_entropy(logits, int64_targets)` via SimdVF streaming kernel."""
    import torch

    if logits.ndim > 2:
        perm = [0] + list(range(2, logits.ndim)) + [1]
        lp = logits.permute(perm).contiguous()
        outer_shape = tuple(int(s) for s in lp.shape[:-1])
        c_dim = int(lp.shape[-1])
        l2 = lp.reshape((-1, c_dim))
        t1 = targets.reshape((-1,)).contiguous()
    else:
        outer_shape = (int(logits.shape[0]),)
        c_dim = int(logits.shape[-1])
        l2 = logits.contiguous()
        t1 = targets.reshape((-1,)).contiguous()

    n_rows = int(l2.shape[0])
    losses = torch.empty((n_rows,), device=logits.device, dtype=torch.float32)
    kb_wide_cross_entropy_idx_kernel[(n_rows,)](l2, t1, losses, n_rows, c_dim, BLOCK_N=16384)
    if reduction == "none":
        return losses.reshape(outer_shape)
    if reduction == "sum":
        return reduce_axis(losses, None, "sum")
    return reduce_axis(losses, None, "mean")


def tri_mask_2d(x: Any, *, diagonal: int = 0, is_upper: bool = True) -> Any:
    """Zero-fallback `torch.triu`/`torch.tril` via 2D-grid SIMT `kb_tri_mask_2d_kernel`."""
    import torch

    m, n = int(x.shape[-2]), int(x.shape[-1])
    bm, bn = 64, 64
    grid = (a950.cdiv(m, bm), a950.cdiv(n, bn))
    if x.ndim == 2:
        xc = x.contiguous()
        out = torch.empty_like(xc)
        kb_tri_mask_2d_kernel[grid](xc, out, m, n, DIAGONAL=int(diagonal), IS_UPPER=bool(is_upper), BM=bm, BN=bn)
        return out
    lead = tuple(int(s) for s in x.shape[:-2])
    bsz = math.prod(lead)
    x3 = x.reshape((bsz, m, n)).contiguous()
    out3 = torch.empty_like(x3)
    for bi in range(bsz):
        kb_tri_mask_2d_kernel[grid](x3[bi], out3[bi], m, n, DIAGONAL=int(diagonal), IS_UPPER=bool(is_upper), BM=bm, BN=bn)
    return out3.reshape((*lead, m, n))


def fp32_bmm(a3: Any, b3: Any, *, out: Any | None = None) -> Any:
    """Zero-fallback single-dispatch FP32 3D batched GEMM via PureCube batched emitter."""
    import torch

    bsz, m0, k0 = int(a3.shape[0]), int(a3.shape[1]), int(a3.shape[2])
    n0 = int(b3.shape[2])
    aa = a3 if (a3.stride(2) == 1 or a3.stride(1) == 1) else a3.contiguous()
    bb = b3 if (b3.stride(2) == 1 or b3.stride(1) == 1) else b3.contiguous()
    bm, bn, bk = (128, 128, 32) if (m0 >= 128 and n0 >= 128) else (64, 64, 32)
    cp = out if (out is not None and out.stride(2) == 1) else torch.empty((bsz, m0, n0), device=a3.device, dtype=torch.float32)
    grid = (bsz, a950.cdiv(m0, bm), a950.cdiv(n0, bn))
    kb_fp32_bmm_kernel[grid](
        aa, bb, cp, bsz, m0, n0, k0,
        int(aa.stride(0)), int(aa.stride(1)), int(aa.stride(2)),
        int(bb.stride(0)), int(bb.stride(1)), int(bb.stride(2)),
        int(cp.stride(0)), int(cp.stride(1)), int(cp.stride(2)),
        BM=bm, BN=bn, BK=bk, BATCHED=True,
    )
    return cp


def bmm_general(a3: Any, b3: Any, *, out: Any | None = None) -> Any:
    """Zero-fallback single-dispatch BF16/FP16/FP32 3D batched GEMM with zero-copy transpose support."""
    import torch

    if a3.dtype == torch.float32:
        return fp32_bmm(a3, b3, out=out)
    bsz, m0, k0 = int(a3.shape[0]), int(a3.shape[1]), int(a3.shape[2])
    n0 = int(b3.shape[2])
    aa = a3 if (a3.stride(2) == 1 or a3.stride(1) == 1) else a3.contiguous()
    bb = b3 if (b3.stride(2) == 1 or b3.stride(1) == 1) else b3.contiguous()
    if m0 >= 128 and n0 >= 256:
        bm, bn, bk = 128, 256, 64
    elif m0 >= 128 and n0 >= 128:
        bm, bn, bk = 128, 128, 64
    else:
        bm, bn, bk = 64, 64, 64
    cp = out if (out is not None and out.stride(2) == 1) else torch.empty((bsz, m0, n0), device=a3.device, dtype=a3.dtype)
    grid = (bsz, a950.cdiv(m0, bm), a950.cdiv(n0, bn))
    kb_bmm_kernel[grid](
        aa, bb, cp, bsz, m0, n0, k0,
        int(aa.stride(0)), int(aa.stride(1)), int(aa.stride(2)),
        int(bb.stride(0)), int(bb.stride(1)), int(bb.stride(2)),
        int(cp.stride(0)), int(cp.stride(1)), int(cp.stride(2)),
        BM=bm, BN=bn, BK=bk, BATCHED=True,
    )
    return cp


def smooth_l1_reduce(pred: Any, tgt: Any, beta: float, reduction: str) -> Any:
    """Zero-HBM-scratch streaming SmoothL1/Huber reduction via SimdVF stream_wide_row."""
    import torch

    pc = pred.contiguous()
    tc = tgt.contiguous()
    if pc.ndim >= 2:
        n_rows = math.prod(int(s) for s in pc.shape[:-1])
        cols = int(pc.shape[-1])
    else:
        n_rows = 1
        cols = int(pc.numel())
    p2 = pc.reshape((n_rows, cols))
    t2 = tc.reshape((n_rows, cols))
    row_sums = torch.empty((n_rows,), device=pc.device, dtype=torch.float32)
    kb_wide_smooth_l1_sum_kernel[(n_rows,)](p2, t2, row_sums, n_rows, cols, float(beta), BLOCK_N=12288)
    total = reduce_axis(row_sums, None, "sum")
    if reduction == "sum":
        return total
    return _launch_elem_1(kb_mul_scalar_kernel, total, float(1.0 / max(1, int(pc.numel()))))


def kl_div_reduce(x: Any, tgt: Any, reduction: str, *, log_input: bool = False) -> Any:
    """Zero-HBM-scratch streaming KL-divergence reduction via SimdVF stream_wide_row."""
    import torch

    xc = x.contiguous()
    tc = tgt.contiguous()
    if xc.ndim >= 2:
        n_rows = math.prod(int(s) for s in xc.shape[:-1])
        cols = int(xc.shape[-1])
    else:
        n_rows = 1
        cols = int(xc.numel())
    x2 = xc.reshape((n_rows, cols))
    t2 = tc.reshape((n_rows, cols))
    row_sums = torch.empty((n_rows,), device=xc.device, dtype=torch.float32)
    kb_wide_kl_div_sum_kernel[(n_rows,)](x2, t2, row_sums, n_rows, cols, LOG_IN=bool(log_input), BLOCK_N=12288)
    total = reduce_axis(row_sums, None, "sum")
    if reduction == "sum":
        return total
    if reduction == "batchmean":
        return _launch_elem_1(kb_mul_scalar_kernel, total, float(1.0 / max(1, int(xc.shape[0]))))
    return _launch_elem_1(kb_mul_scalar_kernel, total, float(1.0 / max(1, int(xc.numel()))))


def hinge_loss_reduce(pred: Any, tgt: Any, reduction: str = "mean") -> Any:
    """Zero-HBM-scratch streaming Hinge loss reduction via SimdVF stream_wide_row."""
    import torch

    pc = pred.contiguous()
    tc = tgt.contiguous()
    if pc.ndim >= 2:
        n_rows = math.prod(int(s) for s in pc.shape[:-1])
        cols = int(pc.shape[-1])
    else:
        n_rows = 1
        cols = int(pc.numel())
    p2 = pc.reshape((n_rows, cols))
    row_sums = torch.empty((n_rows,), device=pc.device, dtype=torch.float32)
    if tc.shape == pc.shape:
        t2 = tc.reshape((n_rows, cols))
        kb_wide_hinge_loss_sum_kernel[(n_rows,)](p2, t2, row_sums, n_rows, cols, BLOCK_N=12288)
    elif tc.ndim == 1 and int(tc.shape[0]) == cols:
        kb_wide_hinge_1d_tgt_sum_kernel[(n_rows,)](p2, tc, row_sums, n_rows, cols, BLOCK_N=12288)
    else:
        b_p, b_t = torch.broadcast_tensors(pc, tc)
        return hinge_loss_reduce(b_p, b_t, reduction=reduction)
    total = reduce_axis(row_sums, None, "sum")
    if reduction == "sum":
        return total
    return _launch_elem_1(kb_mul_scalar_kernel, total, float(1.0 / max(1, int(pc.numel()))))


def fp32_sdpa(q: Any, k: Any, v: Any, *, scale: float | None = None, is_causal: bool = False) -> Any:
    """Zero-fallback FP32 SDPA: native Cube `kb_fp32_sdpa_kernel` for D in (64, 128), else batched Cube+Softmax."""
    import torch

    b, h_q, l_q, d = (int(s) for s in q.shape)
    _, h_kv, l_kv, _ = (int(s) for s in k.shape)
    sm_scale = (1.0 / math.sqrt(d)) if scale is None else float(scale)

    if (not is_causal) and d in (64, 128) and l_q == l_kv and h_q == h_kv:
        bh = b * h_q
        q3 = q.reshape((bh, l_q, d)).contiguous()
        k3 = k.reshape((bh, l_kv, d)).contiguous()
        v3 = v.reshape((bh, l_kv, d)).contiguous()
        o3 = torch.empty_like(q3)
        kb_fp32_sdpa_kernel[(a950.cdiv(l_q, 64), bh)](
            q3, k3, v3, o3, l_q, bh,
            int(q3.stride(0)), int(q3.stride(1)),
            int(k3.stride(0)), int(k3.stride(1)),
            sm_scale, BM=64, BN=64, HEAD_DIM=d,
        )
        return o3.reshape((b, h_q, l_q, d))

    # General FP32 SDPA for arbitrary head_dim (e.g. D=1024 in KB L1 #97), rectangular, or GQA
    gqa = h_q // h_kv
    q4 = q.contiguous()
    k4 = k.contiguous()
    v4 = v.contiguous()
    if gqa == 1:
        bh = b * h_q
        q3 = q4.reshape((bh, l_q, d))
        k3 = k4.reshape((bh, l_kv, d))
        v3 = v4.reshape((bh, l_kv, d))
        c_bh = min(bh, max(1, (128 * 1024 * 1024) // max(1, l_q * l_kv * 4)))
        if c_bh >= bh:
            scores = fp32_bmm(q3, k3.transpose(1, 2))
            scores = _launch_elem_1(kb_mul_scalar_kernel, scores, sm_scale)
            probs = softmax_axis(scores, -1)
            return fp32_bmm(probs, v3).reshape((b, h_q, l_q, d))
        out3 = torch.empty((bh, l_q, d), device=q.device, dtype=torch.float32)
        for h0 in range(0, bh, c_bh):
            h1 = min(bh, h0 + c_bh)
            scores = fp32_bmm(q3[h0:h1], k3[h0:h1].transpose(1, 2))
            scores = _launch_elem_1(kb_mul_scalar_kernel, scores, sm_scale)
            probs = softmax_axis(scores, -1)
            fp32_bmm(probs, v3[h0:h1], out=out3[h0:h1])
        return out3.reshape((b, h_q, l_q, d))

    out = torch.empty((b, h_q, l_q, d), device=q.device, dtype=torch.float32)
    for bi in range(b):
        scores = torch.empty((h_q, l_q, l_kv), device=q.device, dtype=torch.float32)
        for hi in range(h_q):
            hk = hi // gqa
            s_mat = fp32_matmul(q4[bi, hi], k4[bi, hk].transpose(0, 1))
            scores[hi].copy_(s_mat)
        scores = _launch_elem_1(kb_mul_scalar_kernel, scores, sm_scale)
        probs = softmax_axis(scores, -1)
        for hi in range(h_q):
            hk = hi // gqa
            o_mat = fp32_matmul(probs[hi], v4[bi, hk])
            out[bi, hi].copy_(o_mat)
    return out


def im2col_nd_fast(
    x_group: Any,
    *,
    spatial_dims: int,
    kernel_size: tuple[int, ...],
    stride: tuple[int, ...],
    padding: tuple[int, ...],
    dilation: tuple[int, ...],
    out_sp: tuple[int, ...],
    transposed: bool = False,
) -> Any:
    """Single-dispatch 1D/2D/3D im2col / direct-transpose im2col via runtime general_2d_simt (0 UB, 9x faster than 8D view)."""
    import torch

    n_b, c_per_g = int(x_group.shape[0]), int(x_group.shape[1])
    in_sp = tuple(int(x_group.shape[2 + i]) for i in range(spatial_dims))
    pad_n = 3 - spatial_dims
    d_in, h_in, w_in = (1,) * pad_n + in_sp
    d_out, h_out, w_out = (1,) * pad_n + out_sp
    kd, kh, kw = (1,) * pad_n + kernel_size
    sd, sh, sw = (1,) * pad_n + stride
    pd, ph, pw = (0,) * pad_n + padding
    dd, dh, dw = (1,) * pad_n + dilation
    m_pix = n_b * d_out * h_out * w_out
    k_col = c_per_g * kd * kh * kw
    xc = x_group.contiguous()
    cols = torch.empty((m_pix, k_col), device=x_group.device, dtype=x_group.dtype)
    kern = kb_im2col_transpose_nd_kernel if transposed else kb_im2col_nd_kernel
    bm, bn = 64, 32
    kern[(a950.cdiv(m_pix, bm), a950.cdiv(k_col, bn))](
        xc, cols, m_pix, k_col,
        d_in, h_in, w_in, d_out, h_out, w_out,
        kd, kh, kw, sd, sh, sw, pd, ph, pw, dd, dh, dw,
        BM=bm, BN=bn,
    )
    return cols


def depthwise_conv2d(
    x: Any,
    weight: Any,
    bias: Any | None,
    *,
    stride: tuple[int, int],
    padding: tuple[int, int],
    dilation: tuple[int, int],
) -> Any:
    """Single-dispatch general 2D depthwise conv (`groups == C_in`), eliminating 8,192-dispatch loops."""
    import torch

    n_b, c_in, h_in, w_in = (int(s) for s in x.shape)
    c_out, _, kh, kw = (int(s) for s in weight.shape)
    sh, sw = stride
    ph, pw = padding
    dh, dw = dilation
    h_out = (h_in + 2 * ph - dh * (kh - 1) - 1) // sh + 1
    w_out = (w_in + 2 * pw - dw * (kw - 1) - 1) // sw + 1
    c_mult = c_out // c_in
    w_flat = weight.reshape((c_out, kh * kw)).contiguous()
    has_bias = bias is not None
    b_buf = bias.contiguous() if has_bias else w_flat
    out = torch.empty((n_b, c_out, h_out, w_out), device=x.device, dtype=x.dtype)
    in_per_sample = c_in * h_in * w_in
    out_per_sample = c_out * h_out * w_out
    b_step = max(1, min(n_b, 1_000_000_000 // max(1, max(in_per_sample, out_per_sample))))
    for b0 in range(0, n_b, b_step):
        b1 = min(n_b, b0 + b_step)
        xb = x[b0:b1].contiguous()
        ob = out[b0:b1]
        tot_out = int(ob.numel())
        kb_depthwise_conv2d_kernel[(tot_out,)](
            xb, w_flat, b_buf, ob, tot_out, c_in, c_out, h_in, w_in, h_out, w_out,
            KH=kh, KW=kw, SH=sh, SW=sw, PH=ph, PW=pw, DH=dh, DW=dw, C_MULT=c_mult, HAS_BIAS=has_bias,
        )
    return out


def interleave2_w(
    even_t: Any,
    odd_t: Any,
    out_t: Any,
    qd: int,
    qh: int,
    qw_e: int,
    qw_o: int,
    od: int,
    oh: int,
    ow: int,
    sd: int,
    sh: int,
    pd: int,
    ph: int,
) -> None:
    """Stride-2 width phase interleave on NPU via SimdVF asc_intlv."""
    n_co = int(even_t.shape[0]) * int(even_t.shape[1])
    n_ht = a950.cdiv(qh, 16)
    n_ct = a950.cdiv(qw_e, 256)
    total_tiles = max(1, n_co * qd * n_ht * n_ct)
    kb_interleave2_w_kernel[(total_tiles,)](
        even_t, odd_t, out_t,
        n_co, qd, qh, qw_e, qw_o, od, oh, ow, sd, sh, pd, ph,
        BLOCK_N=256,
    )
