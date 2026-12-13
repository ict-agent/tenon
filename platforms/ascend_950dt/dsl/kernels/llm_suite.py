"""Tiled kernel implementations for FlashInfer-Bench and Liger-Kernel workloads."""

from __future__ import annotations

from typing import Any

import ascend950triton as a950
import ascend950triton.language as tl
from ascend950triton import jit, tlx


# ============================================================================
# Part 1: FlashInfer-Bench (14 Ops: 11 Pure-Vector + 3 Cube+Vec)
# ============================================================================

@jit
def fi_rmsnorm_kernel(x_ptr, w_ptr, out_ptr, eps, BLOCK_N: tl.constexpr = 1024):
    tlx.vector_mode("simd", vec_width=4)
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    base = row * BLOCK_N + offs
    x = tl.load(x_ptr + base).to(tl.float32)
    w = tl.load(w_ptr + offs).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) * (1.0 / BLOCK_N) + eps)
    tl.store(out_ptr + base, x * inv_rms * w)


@jit
def fi_fused_add_rmsnorm_kernel(x_ptr, r_ptr, w_ptr, out_ptr, res_out_ptr, eps, BLOCK_N: tl.constexpr = 1024):
    tlx.vector_mode("simd", vec_width=4)
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    base = row * BLOCK_N + offs
    h = tl.load(x_ptr + base).to(tl.float32) + tl.load(r_ptr + base).to(tl.float32)
    w = tl.load(w_ptr + offs).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(h * h, axis=0) * (1.0 / BLOCK_N) + eps)
    tl.store(res_out_ptr + base, h)
    tl.store(out_ptr + base, h * inv_rms * w)


@jit
def fi_gemma_rmsnorm_kernel(x_ptr, w_ptr, out_ptr, eps, BLOCK_N: tl.constexpr = 1024):
    tlx.vector_mode("simd", vec_width=4)
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    base = row * BLOCK_N + offs
    x = tl.load(x_ptr + base).to(tl.float32)
    w = tl.load(w_ptr + offs).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) * (1.0 / BLOCK_N) + eps)
    tl.store(out_ptr + base, x * inv_rms * (1.0 + w))


@jit
def fi_gemma_fused_add_rmsnorm_kernel(x_ptr, r_ptr, w_ptr, out_ptr, res_out_ptr, eps, BLOCK_N: tl.constexpr = 1024):
    tlx.vector_mode("simd", vec_width=4)
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    base = row * BLOCK_N + offs
    h = tl.load(x_ptr + base).to(tl.float32) + tl.load(r_ptr + base).to(tl.float32)
    w = tl.load(w_ptr + offs).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(h * h, axis=0) * (1.0 / BLOCK_N) + eps)
    tl.store(res_out_ptr + base, h)
    tl.store(out_ptr + base, h * inv_rms * (1.0 + w))


@jit
def fi_silu_and_mul_kernel(g_ptr, u_ptr, out_ptr, BLOCK: tl.constexpr = 4096):
    tlx.vector_mode("simd", vec_width=4)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    g = tl.load(g_ptr + offs).to(tl.float32)
    u = tl.load(u_ptr + offs).to(tl.float32)
    tl.store(out_ptr + offs, (g / (1.0 + tl.exp(-g))) * u)


@jit
def fi_gelu_and_mul_kernel(g_ptr, u_ptr, out_ptr, BLOCK: tl.constexpr = 4096):
    tlx.vector_mode("simd", vec_width=4)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    g = tl.load(g_ptr + offs).to(tl.float32)
    u = tl.load(u_ptr + offs).to(tl.float32)
    inner = 0.7978845608 * (g + 0.044715 * g * g * g)
    tl.store(out_ptr + offs, 0.5 * g * (1.0 + tl.tanh(inner)) * u)


@jit
def fi_gelu_tanh_and_mul_kernel(g_ptr, u_ptr, out_ptr, BLOCK: tl.constexpr = 4096):
    tlx.vector_mode("simd", vec_width=4)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    g = tl.load(g_ptr + offs).to(tl.float32)
    u = tl.load(u_ptr + offs).to(tl.float32)
    inner = 0.7978845608 * g * (1.0 + 0.044715 * g * g)
    tl.store(out_ptr + offs, 0.5 * g * (1.0 + tl.tanh(inner)) * u)


@jit
def fi_rope_neox_kernel(x_lo_ptr, x_hi_ptr, cos_ptr, sin_ptr, y_lo_ptr, y_hi_ptr, BLOCK: tl.constexpr = 4096):
    tlx.vector_mode("simd", vec_width=4)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x0 = tl.load(x_lo_ptr + offs).to(tl.float32)
    x1 = tl.load(x_hi_ptr + offs).to(tl.float32)
    c = tl.load(cos_ptr + offs).to(tl.float32)
    s = tl.load(sin_ptr + offs).to(tl.float32)
    tl.store(y_lo_ptr + offs, x0 * c - x1 * s)
    tl.store(y_hi_ptr + offs, x1 * c + x0 * s)


@jit
def fi_softmax_temperature_kernel(x_ptr, out_ptr, inv_temp, BLOCK_N: tl.constexpr = 1024):
    tlx.vector_mode("simd", vec_width=4)
    row = tl.program_id(0)
    base = row * BLOCK_N + tl.arange(0, BLOCK_N)
    x = tl.load(x_ptr + base).to(tl.float32) * inv_temp
    ex = tl.exp(x - tl.max(x, axis=0))
    tl.store(out_ptr + base, ex / tl.sum(ex, axis=0))


@jit
def fi_min_p_sampling_probs_kernel(x_ptr, out_ptr, min_p, BLOCK_N: tl.constexpr = 1024):
    tlx.vector_mode("simd", vec_width=4)
    row = tl.program_id(0)
    base = row * BLOCK_N + tl.arange(0, BLOCK_N)
    x = tl.load(x_ptr + base).to(tl.float32)
    ex = tl.exp(x - tl.max(x, axis=0))
    p = ex / tl.sum(ex, axis=0)
    thresh = tl.max(p, axis=0) * min_p
    filtered = tl.where(p >= thresh, p, 0.0)
    tl.store(out_ptr + base, filtered / (tl.sum(filtered, axis=0) + 1e-12))


@jit
def fi_renorm_probs_kernel(p_ptr, out_ptr, eps, BLOCK_N: tl.constexpr = 1024):
    tlx.vector_mode("simd", vec_width=4)
    row = tl.program_id(0)
    base = row * BLOCK_N + tl.arange(0, BLOCK_N)
    p = tl.maximum(tl.load(p_ptr + base).to(tl.float32), 0.0)
    tl.store(out_ptr + base, p / (tl.sum(p, axis=0) + eps))


@jit
def fi_single_prefill_gqa_kernel(
    Q_ptr, K_ptr, V_ptr, O_ptr, S_LEN, H_Q, stride_qh, stride_qm, stride_kh, stride_kn, scale,
    BM: tl.constexpr = 64, BN: tl.constexpr = 64, HEAD_DIM: tl.constexpr = 128, GQA_GROUP: tl.constexpr = 4,
):
    tlx.tile_spec(bm=BM, bn=BN, bk=HEAD_DIM, double_buffer_l0c=True, num_stages=2)
    tlx.recurrence("online_softmax", eps_clamp=1e-6)
    pid_m = tl.program_id(0)
    tlx.structure(pid_m, S_LEN // BN, kind="causal")
    head_q = tl.program_id(1)
    head_kv = head_q // GQA_GROUP
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, HEAD_DIM)
    q = tl.load(Q_ptr + head_q * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :],
                mask=(offs_m[:, None] < S_LEN), other=0.0)
    m_i = tl.full((BM,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((BM,), dtype=tl.float32)
    acc = tl.zeros((BM, HEAD_DIM), dtype=tl.float32)
    for start_n in range(0, S_LEN, BN):
        offs_n = start_n + tl.arange(0, BN)
        k = tl.load(K_ptr + head_kv * stride_kh + offs_n[:, None] * stride_kn + offs_d[None, :],
                    mask=(offs_n[:, None] < S_LEN), other=0.0)
        v = tl.load(V_ptr + head_kv * stride_kh + offs_n[:, None] * stride_kn + offs_d[None, :],
                    mask=(offs_n[:, None] < S_LEN), other=0.0)
        qk = tl.dot(q, tl.trans(k)) * scale
        qk = tl.where(offs_m[:, None] >= offs_n[None, :], qk, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(qk, axis=1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
    tl.store(O_ptr + head_q * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :],
             acc / (l_i[:, None] + 1e-6), mask=(offs_m[:, None] < S_LEN))


@jit
def fi_single_decode_gqa_kernel(
    Q_ptr, K_ptr, V_ptr, O_ptr, L_KV, H_Q, stride_qh, stride_kh, stride_kn, scale,
    BN: tl.constexpr = 64, HEAD_DIM: tl.constexpr = 128, GQA_GROUP: tl.constexpr = 4,
):
    tlx.vector_mode("simt", simt_threads=128, vec_width=4)
    tlx.recurrence("online_softmax", eps_clamp=1e-6)
    head_q = tl.program_id(0)
    head_kv = head_q // GQA_GROUP
    offs_d = tl.arange(0, HEAD_DIM)
    q = tl.load(Q_ptr + head_q * stride_qh + offs_d).to(tl.float32)
    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros((HEAD_DIM,), dtype=tl.float32)
    for start_n in range(0, L_KV, BN):
        offs_n = start_n + tl.arange(0, BN)
        k = tl.load(K_ptr + head_kv * stride_kh + offs_n[:, None] * stride_kn + offs_d[None, :],
                    mask=(offs_n[:, None] < L_KV), other=0.0).to(tl.float32)
        v = tl.load(V_ptr + head_kv * stride_kh + offs_n[:, None] * stride_kn + offs_d[None, :],
                    mask=(offs_n[:, None] < L_KV), other=0.0).to(tl.float32)
        scores = tl.sum(k * q[None, :], axis=1) * scale
        scores = tl.where(offs_n < L_KV, scores, -float("inf"))
        m_new = max(m_i, tl.max(scores, axis=0))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(scores - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        m_i = m_new
    tl.store(O_ptr + head_q * stride_qh + offs_d, acc / (l_i + 1e-6))


@jit
def fi_paged_kv_attention_kernel(
    Q_ptr, K_pool_ptr, V_pool_ptr, PageTable_ptr, O_ptr, stride_qh, stride_kp, stride_kn, scale,
    NUM_PAGES: tl.constexpr = 64, PAGE_SIZE: tl.constexpr = 16, HEAD_DIM: tl.constexpr = 128,
):
    tlx.tile_spec(bm=16, bn=PAGE_SIZE, bk=HEAD_DIM, double_buffer_l0c=True, num_stages=2)
    tlx.grouped_offsets(PageTable_ptr, num_experts=NUM_PAGES, alignment=16)
    tlx.recurrence("online_softmax", eps_clamp=1e-6)
    head_q = tl.program_id(0)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_p = tl.arange(0, PAGE_SIZE)
    q = tl.load(Q_ptr + head_q * stride_qh + offs_d).to(tl.float32)
    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros((HEAD_DIM,), dtype=tl.float32)
    for pg in range(0, NUM_PAGES):
        phys = tl.load(PageTable_ptr + pg)
        k = tl.load(K_pool_ptr + phys * stride_kp + head_q * (PAGE_SIZE * stride_kn) + offs_p[:, None] * stride_kn + offs_d[None, :]).to(tl.float32)
        v = tl.load(V_pool_ptr + phys * stride_kp + head_q * (PAGE_SIZE * stride_kn) + offs_p[:, None] * stride_kn + offs_d[None, :]).to(tl.float32)
        scores = tl.sum(k * q[None, :], axis=1) * scale
        m_new = max(m_i, tl.max(scores, axis=0))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(scores - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        m_i = m_new
    tl.store(O_ptr + head_q * stride_qh + offs_d, acc / (l_i + 1e-6))


# ============================================================================
# Part 2: Liger-Kernel (20 Ops: 18 Pure-Vector + 2 Cube+Vec)
# ============================================================================

@jit
def liger_rms_norm_kernel(x_ptr, w_ptr, out_ptr, eps, BLOCK_N: tl.constexpr = 2048):
    tlx.vector_mode("simd", vec_width=4)
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    base = row * BLOCK_N + offs
    x = tl.load(x_ptr + base).to(tl.float32)
    w = tl.load(w_ptr + offs).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) * (1.0 / BLOCK_N) + eps)
    tl.store(out_ptr + base, x * inv_rms * w)


@jit
def liger_layer_norm_kernel(x_ptr, w_ptr, b_ptr, out_ptr, eps, BLOCK_N: tl.constexpr = 1024):
    tlx.vector_mode("simd", vec_width=4)
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    base = row * BLOCK_N + offs
    x = tl.load(x_ptr + base).to(tl.float32)
    w = tl.load(w_ptr + offs).to(tl.float32)
    b = tl.load(b_ptr + offs).to(tl.float32)
    inv_n = 1.0 / BLOCK_N
    diff = x - tl.sum(x, axis=0) * inv_n
    inv_std = tl.rsqrt(tl.sum(diff * diff, axis=0) * inv_n + eps)
    tl.store(out_ptr + base, diff * inv_std * w + b)


@jit
def liger_group_norm_kernel(x_ptr, w_ptr, b_ptr, out_ptr, eps, GROUP_ELEMS: tl.constexpr = 512):
    tlx.vector_mode("simd", vec_width=4)
    grp = tl.program_id(0)
    offs = tl.arange(0, GROUP_ELEMS)
    base = grp * GROUP_ELEMS + offs
    x = tl.load(x_ptr + base).to(tl.float32)
    w = tl.load(w_ptr + offs).to(tl.float32)
    b = tl.load(b_ptr + offs).to(tl.float32)
    inv_g = 1.0 / GROUP_ELEMS
    diff = x - tl.sum(x, axis=0) * inv_g
    inv_std = tl.rsqrt(tl.sum(diff * diff, axis=0) * inv_g + eps)
    tl.store(out_ptr + base, diff * inv_std * w + b)


@jit
def liger_rope_kernel(q_lo_ptr, q_hi_ptr, cos_ptr, sin_ptr, out_lo_ptr, out_hi_ptr, BLOCK: tl.constexpr = 4096):
    tlx.vector_mode("simd", vec_width=4)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    q0 = tl.load(q_lo_ptr + offs).to(tl.float32)
    q1 = tl.load(q_hi_ptr + offs).to(tl.float32)
    c = tl.load(cos_ptr + offs).to(tl.float32)
    s = tl.load(sin_ptr + offs).to(tl.float32)
    tl.store(out_lo_ptr + offs, q0 * c - q1 * s)
    tl.store(out_hi_ptr + offs, q1 * c + q0 * s)


@jit
def liger_swiglu_kernel(gate_ptr, up_ptr, out_ptr, BLOCK: tl.constexpr = 4096):
    tlx.vector_mode("simd", vec_width=4)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    g = tl.load(gate_ptr + offs).to(tl.float32)
    u = tl.load(up_ptr + offs).to(tl.float32)
    tl.store(out_ptr + offs, (g / (1.0 + tl.exp(-g))) * u)


@jit
def liger_geglu_kernel(gate_ptr, up_ptr, out_ptr, BLOCK: tl.constexpr = 4096):
    tlx.vector_mode("simd", vec_width=4)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    g = tl.load(gate_ptr + offs).to(tl.float32)
    u = tl.load(up_ptr + offs).to(tl.float32)
    inner = 0.7978845608 * (g + 0.044715 * g * g * g)
    tl.store(out_ptr + offs, 0.5 * g * (1.0 + tl.tanh(inner)) * u)


@jit
def liger_relu_squared_kernel(x_ptr, out_ptr, BLOCK: tl.constexpr = 4096):
    tlx.vector_mode("simd", vec_width=4)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = tl.maximum(tl.load(x_ptr + offs).to(tl.float32), 0.0)
    tl.store(out_ptr + offs, m * m)


@jit
def liger_cross_entropy_kernel(logits_ptr, target_probs_ptr, out_ptr, BLOCK_N: tl.constexpr = 1024):
    tlx.vector_mode("simd", vec_width=4)
    row = tl.program_id(0)
    base = row * BLOCK_N + tl.arange(0, BLOCK_N)
    z = tl.load(logits_ptr + base).to(tl.float32)
    t = tl.load(target_probs_ptr + base).to(tl.float32)
    z_max = tl.max(z, axis=0)
    lse = z_max + tl.log(tl.sum(tl.exp(z - z_max), axis=0))
    row_ce = tl.sum(t * (lse - z), axis=0)
    tl.store(out_ptr + row, row_ce)


@jit
def liger_kl_div_kernel(log_p_ptr, log_q_ptr, out_ptr, BLOCK_N: tl.constexpr = 1024):
    tlx.vector_mode("simd", vec_width=4)
    row = tl.program_id(0)
    base = row * BLOCK_N + tl.arange(0, BLOCK_N)
    lp = tl.load(log_p_ptr + base).to(tl.float32)
    lq = tl.load(log_q_ptr + base).to(tl.float32)
    kl = tl.sum(tl.exp(lp) * (lp - lq), axis=0)
    tl.store(out_ptr + row, kl)


@jit
def liger_jsd_kernel(log_p_ptr, log_q_ptr, out_ptr, BLOCK_N: tl.constexpr = 1024):
    tlx.vector_mode("simd", vec_width=4)
    row = tl.program_id(0)
    base = row * BLOCK_N + tl.arange(0, BLOCK_N)
    lp = tl.load(log_p_ptr + base).to(tl.float32)
    lq = tl.load(log_q_ptr + base).to(tl.float32)
    p = tl.exp(lp)
    q = tl.exp(lq)
    lm = tl.log(0.5 * (p + q) + 1e-12)
    jsd = 0.5 * tl.sum(p * (lp - lm) + q * (lq - lm), axis=0)
    tl.store(out_ptr + row, jsd)


@jit
def liger_tvd_kernel(p_ptr, q_ptr, out_ptr, BLOCK_N: tl.constexpr = 1024):
    tlx.vector_mode("simd", vec_width=4)
    row = tl.program_id(0)
    base = row * BLOCK_N + tl.arange(0, BLOCK_N)
    p = tl.load(p_ptr + base).to(tl.float32)
    q = tl.load(q_ptr + base).to(tl.float32)
    tvd = 0.5 * tl.sum(tl.abs(p - q), axis=0)
    tl.store(out_ptr + row, tvd)


@jit
def liger_mse_loss_kernel(pred_ptr, tgt_ptr, out_ptr, BLOCK_N: tl.constexpr = 1024):
    tlx.vector_mode("simd", vec_width=4)
    row = tl.program_id(0)
    base = row * BLOCK_N + tl.arange(0, BLOCK_N)
    d = tl.load(pred_ptr + base).to(tl.float32) - tl.load(tgt_ptr + base).to(tl.float32)
    mse = tl.sum(d * d, axis=0) * (1.0 / BLOCK_N)
    tl.store(out_ptr + row, mse)


@jit
def liger_l1_smooth_loss_kernel(pred_ptr, tgt_ptr, out_ptr, beta, BLOCK_N: tl.constexpr = 1024):
    tlx.vector_mode("simd", vec_width=4)
    row = tl.program_id(0)
    base = row * BLOCK_N + tl.arange(0, BLOCK_N)
    ad = tl.abs(tl.load(pred_ptr + base).to(tl.float32) - tl.load(tgt_ptr + base).to(tl.float32))
    elem = tl.where(ad < beta, 0.5 * ad * ad / beta, ad - 0.5 * beta)
    loss = tl.sum(elem, axis=0) * (1.0 / BLOCK_N)
    tl.store(out_ptr + row, loss)


@jit
def liger_dyt_kernel(x_ptr, gamma_ptr, beta_ptr, out_ptr, alpha, BLOCK: tl.constexpr = 4096):
    tlx.vector_mode("simd", vec_width=4)
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    base = row * BLOCK + offs
    x = tl.load(x_ptr + base).to(tl.float32)
    g = tl.load(gamma_ptr + offs).to(tl.float32)
    b = tl.load(beta_ptr + offs).to(tl.float32)
    tl.store(out_ptr + base, g * tl.tanh(alpha * x) + b)


@jit
def liger_qwen2_qknorm_kernel(x_ptr, w_ptr, out_ptr, eps, HEAD_DIM: tl.constexpr = 128):
    tlx.vector_mode("simd", vec_width=4)
    row = tl.program_id(0)
    offs = tl.arange(0, HEAD_DIM)
    base = row * HEAD_DIM + offs
    x = tl.load(x_ptr + base).to(tl.float32)
    w = tl.load(w_ptr + offs).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) * (1.0 / HEAD_DIM) + eps)
    tl.store(out_ptr + base, x * inv_rms * w)


@jit
def liger_fused_res_scale_silu_kernel(x_ptr, scale_ptr, bias_ptr, res_ptr, out_ptr, BLOCK: tl.constexpr = 4096):
    tlx.vector_mode("simd", vec_width=4)
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    base = row * BLOCK + offs
    h = tl.load(x_ptr + base).to(tl.float32) * tl.load(scale_ptr + offs).to(tl.float32) + tl.load(bias_ptr + offs).to(tl.float32)
    r = tl.load(res_ptr + base).to(tl.float32)
    tl.store(out_ptr + base, (h / (1.0 + tl.exp(-h))) + r)


@jit
def liger_softmax_ce_grad_kernel(logits_ptr, target_probs_ptr, grad_ptr, inv_rows, BLOCK_N: tl.constexpr = 1024):
    tlx.vector_mode("simd", vec_width=4)
    row = tl.program_id(0)
    base = row * BLOCK_N + tl.arange(0, BLOCK_N)
    z = tl.load(logits_ptr + base).to(tl.float32)
    t = tl.load(target_probs_ptr + base).to(tl.float32)
    ex = tl.exp(z - tl.max(z, axis=0))
    p = ex / tl.sum(ex, axis=0)
    tl.store(grad_ptr + base, (p - t) * inv_rows)


@jit
def liger_log_softmax_kernel(x_ptr, out_ptr, BLOCK_N: tl.constexpr = 1024):
    tlx.vector_mode("simd", vec_width=4)
    row = tl.program_id(0)
    base = row * BLOCK_N + tl.arange(0, BLOCK_N)
    x = tl.load(x_ptr + base).to(tl.float32)
    x_max = tl.max(x, axis=0)
    lse = x_max + tl.log(tl.sum(tl.exp(x - x_max), axis=0))
    tl.store(out_ptr + base, x - lse)


@jit
def liger_fused_linear_cross_entropy_kernel(
    H_ptr, W_ptr, Target_ptr, Loss_ptr, M, V, D,
    BM: tl.constexpr = 64, BN: tl.constexpr = 128, BK: tl.constexpr = 64,
):
    tlx.tile_spec(bm=BM, bn=BN, bk=BK, double_buffer_l0c=True, num_stages=2)
    tlx.epilogue(required_sram_bytes=8192, fusion_space="l0c_to_ub")
    pid_m = tl.program_id(0)
    offs_m = pid_m * BM + tl.arange(0, BM)
    m_i = tl.full((BM,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((BM,), dtype=tl.float32)
    tgt_acc = tl.zeros((BM,), dtype=tl.float32)
    for n0 in range(0, V, BN):
        offs_n = n0 + tl.arange(0, BN)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, D, BK):
            offs_k = k0 + tl.arange(0, BK)
            h_tile = tl.load(H_ptr + offs_m[:, None] * D + offs_k[None, :], mask=(offs_m[:, None] < M), other=0.0)
            w_tile = tl.load(W_ptr + offs_k[:, None] * V + offs_n[None, :], mask=(offs_n[None, :] < V), other=0.0)
            acc = tl.dot(h_tile, w_tile, acc=acc)
        m_new = tl.maximum(m_i, tl.max(acc, axis=1))
        l_i = l_i * tl.exp(m_i - m_new) + tl.sum(tl.exp(acc - m_new[:, None]), axis=1)
        m_i = m_new
        t_tile = tl.load(Target_ptr + offs_m[:, None] * V + offs_n[None, :], mask=(offs_m[:, None] < M), other=0.0).to(tl.float32)
        tgt_acc = tgt_acc + tl.sum(t_tile * acc, axis=1)
    lse = m_i + tl.log(l_i + 1e-6)
    tl.store(Loss_ptr + offs_m, lse - tgt_acc, mask=(offs_m < M))


@jit
def liger_fused_linear_jsd_kernel(
    H_ptr, W_ptr, Q_prob_ptr, Loss_ptr, M, V, D,
    BM: tl.constexpr = 64, BN: tl.constexpr = 128, BK: tl.constexpr = 64,
):
    tlx.tile_spec(bm=BM, bn=BN, bk=BK, double_buffer_l0c=True, num_stages=2)
    tlx.epilogue(required_sram_bytes=8192, fusion_space="l0c_to_ub")
    pid_m = tl.program_id(0)
    offs_m = pid_m * BM + tl.arange(0, BM)
    jsd_acc = tl.zeros((BM,), dtype=tl.float32)
    for n0 in range(0, V, BN):
        offs_n = n0 + tl.arange(0, BN)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, D, BK):
            offs_k = k0 + tl.arange(0, BK)
            h_tile = tl.load(H_ptr + offs_m[:, None] * D + offs_k[None, :], mask=(offs_m[:, None] < M), other=0.0)
            w_tile = tl.load(W_ptr + offs_k[:, None] * V + offs_n[None, :], mask=(offs_n[None, :] < V), other=0.0)
            acc = tl.dot(h_tile, w_tile, acc=acc)
        p = tl.exp(acc - tl.max(acc, axis=1)[:, None])
        p = p / (tl.sum(p, axis=1)[:, None] + 1e-6)
        q = tl.load(Q_prob_ptr + offs_m[:, None] * V + offs_n[None, :], mask=(offs_m[:, None] < M), other=0.0).to(tl.float32)
        m = 0.5 * (p + q) + 1e-6
        jsd_acc = jsd_acc + 0.5 * tl.sum(p * tl.log((p + 1e-6) / m) + q * tl.log((q + 1e-6) / m), axis=1)
    tl.store(Loss_ptr + offs_m, jsd_acc, mask=(offs_m < M))


# ============================================================================
# Registries & Portable Python Wrappers
# ============================================================================

FLASHINFER_VECTOR_KERNELS = (
    fi_rmsnorm_kernel,
    fi_fused_add_rmsnorm_kernel,
    fi_gemma_rmsnorm_kernel,
    fi_gemma_fused_add_rmsnorm_kernel,
    fi_silu_and_mul_kernel,
    fi_gelu_and_mul_kernel,
    fi_gelu_tanh_and_mul_kernel,
    fi_rope_neox_kernel,
    fi_softmax_temperature_kernel,
    fi_min_p_sampling_probs_kernel,
    fi_renorm_probs_kernel,
)

FLASHINFER_CUBE_KERNELS = (
    fi_single_prefill_gqa_kernel,
    fi_single_decode_gqa_kernel,
    fi_paged_kv_attention_kernel,
)

LIGER_VECTOR_KERNELS = (
    liger_rms_norm_kernel,
    liger_layer_norm_kernel,
    liger_group_norm_kernel,
    liger_rope_kernel,
    liger_swiglu_kernel,
    liger_geglu_kernel,
    liger_relu_squared_kernel,
    liger_cross_entropy_kernel,
    liger_kl_div_kernel,
    liger_jsd_kernel,
    liger_tvd_kernel,
    liger_mse_loss_kernel,
    liger_l1_smooth_loss_kernel,
    liger_dyt_kernel,
    liger_qwen2_qknorm_kernel,
    liger_fused_res_scale_silu_kernel,
    liger_softmax_ce_grad_kernel,
    liger_log_softmax_kernel,
)

LIGER_CUBE_KERNELS = (
    liger_fused_linear_cross_entropy_kernel,
    liger_fused_linear_jsd_kernel,
)

ALL_LLM_VECTOR_KERNELS = FLASHINFER_VECTOR_KERNELS + LIGER_VECTOR_KERNELS  # 29 pure-vector ops
ALL_LLM_CUBE_KERNELS = FLASHINFER_CUBE_KERNELS + LIGER_CUBE_KERNELS        # 5 Cube+Vec ops
ALL_LLM_SUITE_KERNELS = (
    FLASHINFER_VECTOR_KERNELS + FLASHINFER_CUBE_KERNELS + LIGER_VECTOR_KERNELS + LIGER_CUBE_KERNELS
)  # 34 ops (14 FlashInfer-Bench + 20 Liger-Kernel)


def _tile_1d(vec: Any, like: Any) -> Any:
    return vec.expand_as(like).contiguous() if vec.shape != like.shape else vec.contiguous()


def fi_rmsnorm(x: Any, w: Any, *, eps: float = 1e-6) -> Any:
    import torch
    rows, cols = x.shape
    out = torch.empty_like(x)
    fi_rmsnorm_kernel[(rows,)](x, w.contiguous(), out, float(eps), BLOCK_N=cols)
    return out


def fi_fused_add_rmsnorm(x: Any, r: Any, w: Any, *, eps: float = 1e-6) -> tuple[Any, Any]:
    import torch
    rows, cols = x.shape
    out = torch.empty_like(x)
    res_out = torch.empty_like(x)
    fi_fused_add_rmsnorm_kernel[(rows,)](x, r, w.contiguous(), out, res_out, float(eps), BLOCK_N=cols)
    return out, res_out


def fi_gemma_rmsnorm(x: Any, w: Any, *, eps: float = 1e-6) -> Any:
    import torch
    rows, cols = x.shape
    out = torch.empty_like(x)
    fi_gemma_rmsnorm_kernel[(rows,)](x, w.contiguous(), out, float(eps), BLOCK_N=cols)
    return out


def fi_gemma_fused_add_rmsnorm(x: Any, r: Any, w: Any, *, eps: float = 1e-6) -> tuple[Any, Any]:
    import torch
    rows, cols = x.shape
    out = torch.empty_like(x)
    res_out = torch.empty_like(x)
    fi_gemma_fused_add_rmsnorm_kernel[(rows,)](x, r, w.contiguous(), out, res_out, float(eps), BLOCK_N=cols)
    return out, res_out


def fi_silu_and_mul(g: Any, u: Any, *, block: int = 4096) -> Any:
    import torch
    out = torch.empty_like(g)
    fi_silu_and_mul_kernel[(a950.cdiv(g.numel(), block),)](g, u, out, BLOCK=block)
    return out


def fi_gelu_and_mul(g: Any, u: Any, *, block: int = 4096) -> Any:
    import torch
    out = torch.empty_like(g)
    fi_gelu_and_mul_kernel[(a950.cdiv(g.numel(), block),)](g, u, out, BLOCK=block)
    return out


def fi_gelu_tanh_and_mul(g: Any, u: Any, *, block: int = 4096) -> Any:
    import torch
    out = torch.empty_like(g)
    fi_gelu_tanh_and_mul_kernel[(a950.cdiv(g.numel(), block),)](g, u, out, BLOCK=block)
    return out


def fi_rope_neox(x_lo: Any, x_hi: Any, cos_h: Any, sin_h: Any, *, block: int = 4096) -> tuple[Any, Any]:
    import torch
    y_lo = torch.empty_like(x_lo)
    y_hi = torch.empty_like(x_hi)
    fi_rope_neox_kernel[(a950.cdiv(x_lo.numel(), block),)](
        x_lo, x_hi, _tile_1d(cos_h, x_lo), _tile_1d(sin_h, x_lo), y_lo, y_hi, BLOCK=block,
    )
    return y_lo, y_hi


def fi_softmax_temperature(x: Any, *, temperature: float = 0.7) -> Any:
    import torch
    rows, cols = x.shape
    out = torch.empty_like(x)
    fi_softmax_temperature_kernel[(rows,)](x, out, float(1.0 / temperature), BLOCK_N=cols)
    return out


def fi_min_p_sampling_probs(x: Any, *, min_p: float = 0.1) -> Any:
    import torch
    rows, cols = x.shape
    out = torch.empty_like(x)
    fi_min_p_sampling_probs_kernel[(rows,)](x, out, float(min_p), BLOCK_N=cols)
    return out


def fi_renorm_probs(p: Any, *, eps: float = 1e-12) -> Any:
    import torch
    rows, cols = p.shape
    out = torch.empty_like(p)
    fi_renorm_probs_kernel[(rows,)](p, out, float(eps), BLOCK_N=cols)
    return out


def liger_rms_norm(x: Any, w: Any, *, eps: float = 1e-6) -> Any:
    import torch
    rows, cols = x.shape
    out = torch.empty_like(x)
    liger_rms_norm_kernel[(rows,)](x, w.contiguous(), out, float(eps), BLOCK_N=cols)
    return out


def liger_layer_norm(x: Any, w: Any, b: Any, *, eps: float = 1e-5) -> Any:
    import torch
    rows, cols = x.shape
    out = torch.empty_like(x)
    liger_layer_norm_kernel[(rows,)](x, w.contiguous(), b.contiguous(), out, float(eps), BLOCK_N=cols)
    return out


def liger_group_norm(x: Any, w: Any, b: Any, *, eps: float = 1e-5) -> Any:
    import torch
    groups, group_elems = x.shape
    out = torch.empty_like(x)
    liger_group_norm_kernel[(groups,)](x, w.contiguous(), b.contiguous(), out, float(eps), GROUP_ELEMS=group_elems)
    return out


def liger_rope(q_lo: Any, q_hi: Any, cos_h: Any, sin_h: Any, *, block: int = 4096) -> tuple[Any, Any]:
    import torch
    y_lo = torch.empty_like(q_lo)
    y_hi = torch.empty_like(q_hi)
    liger_rope_kernel[(a950.cdiv(q_lo.numel(), block),)](
        q_lo, q_hi, _tile_1d(cos_h, q_lo), _tile_1d(sin_h, q_lo), y_lo, y_hi, BLOCK=block,
    )
    return y_lo, y_hi


def liger_swiglu(gate: Any, up: Any, *, block: int = 4096) -> Any:
    import torch
    out = torch.empty_like(gate)
    liger_swiglu_kernel[(a950.cdiv(gate.numel(), block),)](gate, up, out, BLOCK=block)
    return out


def liger_geglu(gate: Any, up: Any, *, block: int = 4096) -> Any:
    import torch
    out = torch.empty_like(gate)
    liger_geglu_kernel[(a950.cdiv(gate.numel(), block),)](gate, up, out, BLOCK=block)
    return out


def liger_relu_squared(x: Any, *, block: int = 4096) -> Any:
    import torch
    out = torch.empty_like(x)
    liger_relu_squared_kernel[(a950.cdiv(x.numel(), block),)](x, out, BLOCK=block)
    return out


def liger_cross_entropy(logits: Any, target_probs: Any) -> Any:
    import torch
    rows, cols = logits.shape
    out = torch.empty((rows,), device=logits.device, dtype=torch.float32)
    liger_cross_entropy_kernel[(rows,)](logits, target_probs, out, BLOCK_N=cols)
    return out


def liger_kl_div(log_p: Any, log_q: Any) -> Any:
    import torch
    rows, cols = log_p.shape
    out = torch.empty((rows,), device=log_p.device, dtype=torch.float32)
    liger_kl_div_kernel[(rows,)](log_p, log_q, out, BLOCK_N=cols)
    return out


def liger_jsd(log_p: Any, log_q: Any) -> Any:
    import torch
    rows, cols = log_p.shape
    out = torch.empty((rows,), device=log_p.device, dtype=torch.float32)
    liger_jsd_kernel[(rows,)](log_p, log_q, out, BLOCK_N=cols)
    return out


def liger_tvd(p: Any, q: Any) -> Any:
    import torch
    rows, cols = p.shape
    out = torch.empty((rows,), device=p.device, dtype=torch.float32)
    liger_tvd_kernel[(rows,)](p, q, out, BLOCK_N=cols)
    return out


def liger_mse_loss(pred: Any, tgt: Any) -> Any:
    import torch
    rows, cols = pred.shape
    out = torch.empty((rows,), device=pred.device, dtype=torch.float32)
    liger_mse_loss_kernel[(rows,)](pred, tgt, out, BLOCK_N=cols)
    return out


def liger_l1_smooth_loss(pred: Any, tgt: Any, *, beta: float = 1.0) -> Any:
    import torch
    rows, cols = pred.shape
    out = torch.empty((rows,), device=pred.device, dtype=torch.float32)
    liger_l1_smooth_loss_kernel[(rows,)](pred, tgt, out, float(beta), BLOCK_N=cols)
    return out


def liger_dyt(x: Any, gamma: Any, beta: Any, *, alpha: float = 0.5) -> Any:
    import torch
    rows, cols = x.shape
    xc = x.contiguous()
    out = torch.empty_like(xc)
    liger_dyt_kernel[(rows,)](xc, gamma.contiguous(), beta.contiguous(), out, float(alpha), BLOCK=cols)
    return out


def liger_qwen2_qknorm(x: Any, w: Any, *, eps: float = 1e-6) -> Any:
    import torch
    rows, head_dim = x.shape
    out = torch.empty_like(x)
    liger_qwen2_qknorm_kernel[(rows,)](x, w.contiguous(), out, float(eps), HEAD_DIM=head_dim)
    return out


def liger_fused_res_scale_silu(x: Any, scale: Any, bias: Any, res: Any) -> Any:
    import torch
    rows, cols = x.shape
    xc = x.contiguous()
    out = torch.empty_like(xc)
    liger_fused_res_scale_silu_kernel[(rows,)](
        xc, scale.contiguous(), bias.contiguous(), res.contiguous(), out, BLOCK=cols,
    )
    return out


def liger_softmax_ce_grad(logits: Any, target_probs: Any) -> Any:
    import torch
    rows, cols = logits.shape
    out = torch.empty_like(logits)
    liger_softmax_ce_grad_kernel[(rows,)](logits, target_probs, out, float(1.0 / rows), BLOCK_N=cols)
    return out


def liger_log_softmax(x: Any) -> Any:
    import torch
    rows, cols = x.shape
    out = torch.empty_like(x)
    liger_log_softmax_kernel[(rows,)](x, out, BLOCK_N=cols)
    return out




@jit
def fi_paged_kv_gather_kv_kernel(
    k_pool_ptr,
    v_pool_ptr,
    pt_ptr,
    k_out_ptr,
    v_out_ptr,
    TOTAL_ROWS,
    ROW_LEN,
    H_KV,
    NUM_PAGES,
    BM: tl.constexpr = 16,
    BN: tl.constexpr = 64,
):
    """Single-dispatch fused K+V paged-KV gather directly into BNSD contiguous layout (0 UB)."""
    tlx.vector_mode("simt", simt_threads=256, vec_width=1)
    offs_r = tl.program_id(0) * BM + tl.arange(0, BM)
    offs_c = tl.program_id(1) * BN + tl.arange(0, BN)
    in_b = (offs_r[:, None] < TOTAL_ROWS) & (offs_c[None, :] < ROW_LEN)
    h = offs_r // NUM_PAGES
    p = offs_r % NUM_PAGES
    src_p = tl.load(pt_ptr + p[:, None], mask=in_b, other=0)
    src_r = src_p * H_KV + h[:, None]
    kv = tl.load(k_pool_ptr + src_r * ROW_LEN + offs_c[None, :], mask=in_b, other=0.0)
    vv = tl.load(v_pool_ptr + src_r * ROW_LEN + offs_c[None, :], mask=in_b, other=0.0)
    tl.store(k_out_ptr + offs_r[:, None] * ROW_LEN + offs_c[None, :], kv, mask=in_b)
    tl.store(v_out_ptr + offs_r[:, None] * ROW_LEN + offs_c[None, :], vv, mask=in_b)


@jit
def liger_jsd_logits_prob_kernel(logits_ptr, q_prob_ptr, out_ptr, BLOCK_N: tl.constexpr = 1024):
    """Row-fused softmax(logits) vs target probability q_prob Jensen-Shannon Divergence."""
    tlx.vector_mode("simd", vec_width=4)
    row = tl.program_id(0)
    base = row * BLOCK_N + tl.arange(0, BLOCK_N)
    z = tl.load(logits_ptr + base).to(tl.float32)
    q = tl.load(q_prob_ptr + base).to(tl.float32)
    z_max = tl.max(z, axis=0)
    ez = tl.exp(z - z_max)
    p = ez / tl.sum(ez, axis=0)
    m = 0.5 * (p + q) + 1e-6
    jsd = 0.5 * tl.sum(p * tl.log((p + 1e-6) / m) + q * tl.log((q + 1e-6) / m), axis=0)
    tl.store(out_ptr + row, jsd)


def fi_single_prefill_gqa(q: Any, k: Any, v: Any, *, causal: bool = True) -> Any:
    from . import flash_attention as k_fa
    return k_fa.flash_attention_prefill(q, k, v, causal=causal)


def fi_single_decode_gqa(q: Any, k: Any, v: Any) -> Any:
    import math
    import torch
    from . import flash_attention as k_fa

    b, h_q, _, d = (int(s) for s in q.shape)
    _, h_kv, l_kv, _ = (int(s) for s in k.shape)
    gqa = h_q // h_kv
    if b == 1 and d in (64, 128) and 1 <= gqa <= 16 and q.dtype in (torch.bfloat16, torch.float16):
        q_c = q.contiguous()
        k_c = k.contiguous()
        v_c = v.contiguous()
        out = torch.empty_like(q_c)
        sm_scale = 1.0 / math.sqrt(d)
        fi_single_decode_gqa_kernel[(h_q,)](
            q_c, k_c, v_c, out, l_kv, h_q,
            int(q_c.stride(1)), int(k_c.stride(1)), int(k_c.stride(2)),
            sm_scale, BN=64, HEAD_DIM=d, GQA_GROUP=gqa,
        )
        return out
    return k_fa.flash_attention_decode_gqa(q, k, v)


def fi_paged_kv_attention(q: Any, k_pool: Any, v_pool: Any, page_table: Any) -> Any:
    import math
    import torch

    num_pages, h_kv, page_size, d = (int(s) for s in k_pool.shape)
    q_c = q.contiguous()
    k_c = k_pool.contiguous()
    v_c = v_pool.contiguous()
    pt_c = page_table.contiguous()
    out = torch.empty_like(q_c)
    sm_scale = 1.0 / math.sqrt(d)
    fi_paged_kv_attention_kernel[(h_kv,)](
        q_c, k_c, v_c, pt_c, out,
        int(q_c.stride(1)), int(k_c.stride(0)), int(k_c.stride(2)),
        sm_scale, NUM_PAGES=num_pages, PAGE_SIZE=page_size, HEAD_DIM=d,
    )
    return out


def liger_fused_linear_cross_entropy(h: Any, w: Any, target_one_hot: Any) -> Any:
    import torch
    from . import gemm as k_gemm

    logits = k_gemm.gemm_dense(h, w, bm=128, bn=128, bk=64, swizzle_m=4)
    m, v = int(logits.shape[0]), int(logits.shape[1])
    out = torch.empty((m,), device=h.device, dtype=torch.float32)
    liger_cross_entropy_kernel[(m,)](logits, target_one_hot.contiguous(), out, BLOCK_N=v)
    return out


def liger_fused_linear_jsd(h: Any, w: Any, q_prob: Any) -> Any:
    import torch
    from . import gemm as k_gemm

    logits = k_gemm.gemm_dense(h, w, bm=128, bn=128, bk=64, swizzle_m=4)
    m, v = int(logits.shape[0]), int(logits.shape[1])
    out = torch.empty((m,), device=h.device, dtype=torch.float32)
    liger_jsd_logits_prob_kernel[(m,)](logits, q_prob.contiguous(), out, BLOCK_N=v)
    return out


__all__ = [
    "ALL_LLM_CUBE_KERNELS",
    "ALL_LLM_SUITE_KERNELS",
    "ALL_LLM_VECTOR_KERNELS",
    "FLASHINFER_CUBE_KERNELS",
    "FLASHINFER_VECTOR_KERNELS",
    "LIGER_CUBE_KERNELS",
    "LIGER_VECTOR_KERNELS",
    "fi_fused_add_rmsnorm",
    "fi_fused_add_rmsnorm_kernel",
    "fi_gelu_and_mul",
    "fi_gelu_and_mul_kernel",
    "fi_gelu_tanh_and_mul",
    "fi_gelu_tanh_and_mul_kernel",
    "fi_gemma_fused_add_rmsnorm",
    "fi_gemma_fused_add_rmsnorm_kernel",
    "fi_gemma_rmsnorm",
    "fi_gemma_rmsnorm_kernel",
    "fi_min_p_sampling_probs",
    "fi_min_p_sampling_probs_kernel",
    "fi_paged_kv_attention_kernel",
    "fi_renorm_probs",
    "fi_renorm_probs_kernel",
    "fi_rmsnorm",
    "fi_rmsnorm_kernel",
    "fi_rope_neox",
    "fi_rope_neox_kernel",
    "fi_silu_and_mul",
    "fi_silu_and_mul_kernel",
    "fi_single_decode_gqa_kernel",
    "fi_single_prefill_gqa_kernel",
    "fi_softmax_temperature",
    "fi_softmax_temperature_kernel",
    "liger_cross_entropy",
    "liger_cross_entropy_kernel",
    "liger_dyt",
    "liger_dyt_kernel",
    "liger_fused_linear_cross_entropy_kernel",
    "liger_fused_linear_jsd_kernel",
    "liger_fused_res_scale_silu",
    "liger_fused_res_scale_silu_kernel",
    "liger_geglu",
    "liger_geglu_kernel",
    "liger_group_norm",
    "liger_group_norm_kernel",
    "liger_jsd",
    "liger_jsd_kernel",
    "liger_kl_div",
    "liger_kl_div_kernel",
    "liger_l1_smooth_loss",
    "liger_l1_smooth_loss_kernel",
    "liger_layer_norm",
    "liger_layer_norm_kernel",
    "liger_log_softmax",
    "liger_log_softmax_kernel",
    "liger_mse_loss",
    "liger_mse_loss_kernel",
    "liger_qwen2_qknorm",
    "liger_qwen2_qknorm_kernel",
    "liger_relu_squared",
    "liger_relu_squared_kernel",
    "liger_rms_norm",
    "liger_rms_norm_kernel",
    "liger_rope",
    "liger_rope_kernel",
    "liger_softmax_ce_grad",
    "liger_softmax_ce_grad_kernel",
    "liger_swiglu",
    "liger_swiglu_kernel",
    "liger_tvd",
    "liger_tvd_kernel",
    "fi_paged_kv_gather_kv_kernel",
    "liger_jsd_logits_prob_kernel",
    "fi_single_prefill_gqa",
    "fi_single_decode_gqa",
    "fi_paged_kv_attention",
    "liger_fused_linear_cross_entropy",
    "liger_fused_linear_jsd",
]
