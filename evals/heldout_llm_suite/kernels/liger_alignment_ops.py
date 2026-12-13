"""Portable Triton + tlx RLHF preference losses, simplex/RoPE/norm/GLU, and MTA kernels."""

from __future__ import annotations

import torch

import m1triton
import m1triton.language as tl
import m1triton.tlx as tlx

from .liger_chunked_losses import _next_pow2, _reduce_masked_mean


@m1triton.jit
def _grpo_token_loss_kernel(
    logits_ptr,
    ids_ptr,
    old_logps_ptr,
    ref_logps_ptr,
    adv_ptr,
    mask_ptr,
    tok_loss_ptr,
    tok_valid_ptr,
    V,
    clip_lo,
    clip_hi,
    beta,
    stride_lr,
    SEQ_LEN: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    tlx.vec_width(4)
    row = tl.program_id(0)
    b = row // SEQ_LEN
    m_val = tl.load(mask_ptr + row).to(tl.float32)

    if m_val != 0.0:
        row_base = row * stride_lr
        m_v = tl.full((BLOCK_V,), -3.0e4, dtype=tl.float32)
        l_v = tl.zeros((BLOCK_V,), dtype=tl.float32)
        for v0 in range(0, V, BLOCK_V):
            offs = v0 + tl.arange(0, BLOCK_V)
            z = tl.load(logits_ptr + row_base + offs, mask=offs < V, other=-6.5e4).to(tl.float32)
            m_new = tl.maximum(m_v, z)
            l_v = l_v * tl.exp(m_v - m_new) + tl.exp(z - m_new)
            m_v = m_new

        m_i = tl.max(m_v, axis=0)
        l_i = tl.sum(l_v * tl.exp(m_v - m_i), axis=0)
        lse = m_i + tl.log(l_i)
        sel_id = tl.load(ids_ptr + row)
        picked = tl.load(logits_ptr + row_base + sel_id).to(tl.float32)
        logp = picked - lse

        old_lp = tl.load(old_logps_ptr + row).to(tl.float32)
        ref_lp = tl.load(ref_logps_ptr + row).to(tl.float32)
        adv = tl.load(adv_ptr + b).to(tl.float32)

        ratio = tl.exp(logp - old_lp)
        clipped_ratio = tl.minimum(tl.maximum(ratio, clip_lo), clip_hi)
        pg_loss = -tl.minimum(ratio * adv, clipped_ratio * adv)

        diff = ref_lp - logp
        kl3 = tl.exp(diff) - diff - 1.0
        per_tok = pg_loss + beta * kl3

        tl.store(tok_loss_ptr + row, per_tok * m_val)
        tl.store(tok_valid_ptr + row, m_val)
    else:
        tl.store(tok_loss_ptr + row, 0.0)
        tl.store(tok_valid_ptr + row, 0.0)


@m1triton.jit
def _masked_token_logp_kernel(
    logits_ptr,
    ids_ptr,
    mask_ptr,
    out_logp_ptr,
    V,
    stride_lr,
    BLOCK_V: tl.constexpr,
):
    tlx.vec_width(4)
    row = tl.program_id(0)
    m_val = tl.load(mask_ptr + row).to(tl.float32)

    if m_val != 0.0:
        row_base = row * stride_lr
        m_v = tl.full((BLOCK_V,), -3.0e4, dtype=tl.float32)
        l_v = tl.zeros((BLOCK_V,), dtype=tl.float32)
        for v0 in range(0, V, BLOCK_V):
            offs = v0 + tl.arange(0, BLOCK_V)
            z = tl.load(logits_ptr + row_base + offs, mask=offs < V, other=-6.5e4).to(tl.float32)
            m_new = tl.maximum(m_v, z)
            l_v = l_v * tl.exp(m_v - m_new) + tl.exp(z - m_new)
            m_v = m_new
        m_i = tl.max(m_v, axis=0)
        l_i = tl.sum(l_v * tl.exp(m_v - m_i), axis=0)
        lse = m_i + tl.log(l_i)
        sel_id = tl.load(ids_ptr + row)
        picked = tl.load(logits_ptr + row_base + sel_id).to(tl.float32)
        tl.store(out_logp_ptr + row, (picked - lse) * m_val)
    else:
        tl.store(out_logp_ptr + row, 0.0)


@m1triton.jit
def _paired_masked_token_logp_kernel(
    w_logits_ptr,
    l_logits_ptr,
    w_ids_ptr,
    l_ids_ptr,
    w_mask_ptr,
    l_mask_ptr,
    out_logp_ptr,
    rows,
    V,
    stride_wr,
    stride_lr,
    BLOCK_V: tl.constexpr,
):
    tlx.vec_width(4)
    row = tl.program_id(0)
    side = tl.program_id(1)

    if side == 0:
        m_val = tl.load(w_mask_ptr + row).to(tl.float32)
        if m_val != 0.0:
            row_base = row * stride_wr
            m_v = tl.full((BLOCK_V,), -3.0e4, dtype=tl.float32)
            l_v = tl.zeros((BLOCK_V,), dtype=tl.float32)
            for v0 in range(0, V, BLOCK_V):
                offs = v0 + tl.arange(0, BLOCK_V)
                z = tl.load(w_logits_ptr + row_base + offs, mask=offs < V, other=-6.5e4).to(tl.float32)
                m_new = tl.maximum(m_v, z)
                l_v = l_v * tl.exp(m_v - m_new) + tl.exp(z - m_new)
                m_v = m_new
            m_i = tl.max(m_v, axis=0)
            l_i = tl.sum(l_v * tl.exp(m_v - m_i), axis=0)
            lse = m_i + tl.log(l_i)
            sel_id = tl.load(w_ids_ptr + row)
            picked = tl.load(w_logits_ptr + row_base + sel_id).to(tl.float32)
            tl.store(out_logp_ptr + row, (picked - lse) * m_val)
        else:
            tl.store(out_logp_ptr + row, 0.0)
    else:
        m_val = tl.load(l_mask_ptr + row).to(tl.float32)
        if m_val != 0.0:
            row_base = row * stride_lr
            m_v = tl.full((BLOCK_V,), -3.0e4, dtype=tl.float32)
            l_v = tl.zeros((BLOCK_V,), dtype=tl.float32)
            for v0 in range(0, V, BLOCK_V):
                offs = v0 + tl.arange(0, BLOCK_V)
                z = tl.load(l_logits_ptr + row_base + offs, mask=offs < V, other=-6.5e4).to(tl.float32)
                m_new = tl.maximum(m_v, z)
                l_v = l_v * tl.exp(m_v - m_new) + tl.exp(z - m_new)
                m_v = m_new
            m_i = tl.max(m_v, axis=0)
            l_i = tl.sum(l_v * tl.exp(m_v - m_i), axis=0)
            lse = m_i + tl.log(l_i)
            sel_id = tl.load(l_ids_ptr + row)
            picked = tl.load(l_logits_ptr + row_base + sel_id).to(tl.float32)
            tl.store(out_logp_ptr + rows + row, (picked - lse) * m_val)
        else:
            tl.store(out_logp_ptr + rows + row, 0.0)


@m1triton.jit
def _dpo_seq_reduce_kernel(
    pair_logp_ptr,
    ref_w_ptr,
    ref_l_ptr,
    out_ptr,
    rows,
    B,
    inv_b,
    L,
    beta,
    BLOCK_L: tl.constexpr,
):
    pid = tl.program_id(0)
    acc_loss = 0.0
    for b in range(0, B):
        offs = tl.arange(0, BLOCK_L)
        mask = offs < L
        pi_w = tl.sum(tl.load(pair_logp_ptr + b * L + offs, mask=mask, other=0.0), axis=0)
        pi_l = tl.sum(tl.load(pair_logp_ptr + rows + b * L + offs, mask=mask, other=0.0), axis=0)
        rw = tl.load(ref_w_ptr + b).to(tl.float32)
        rl = tl.load(ref_l_ptr + b).to(tl.float32)
        neg_u = -beta * ((pi_w - rw) - (pi_l - rl))
        acc_loss += tl.where(neg_u > 20.0, neg_u, tl.log(1.0 + tl.exp(neg_u)))
    tl.store(out_ptr + pid, acc_loss * inv_b)


@m1triton.jit
def _orpo_seq_reduce_kernel(
    pair_logp_ptr,
    w_mask_ptr,
    l_mask_ptr,
    out_ptr,
    rows,
    B,
    inv_b,
    L,
    beta,
    BLOCK_L: tl.constexpr,
):
    pid = tl.program_id(0)
    acc_loss = 0.0
    for b in range(0, B):
        offs = tl.arange(0, BLOCK_L)
        mask = offs < L
        sum_w = tl.sum(tl.load(pair_logp_ptr + b * L + offs, mask=mask, other=0.0), axis=0)
        sum_l = tl.sum(tl.load(pair_logp_ptr + rows + b * L + offs, mask=mask, other=0.0), axis=0)
        cnt_w = tl.maximum(tl.sum(tl.load(w_mask_ptr + b * L + offs, mask=mask, other=0).to(tl.float32), axis=0), 1.0)
        cnt_l = tl.maximum(tl.sum(tl.load(l_mask_ptr + b * L + offs, mask=mask, other=0).to(tl.float32), axis=0), 1.0)
        avg_w = sum_w / cnt_w
        avg_l = sum_l / cnt_l
        safe_w = tl.minimum(avg_w, -1.0e-7)
        safe_l = tl.minimum(avg_l, -1.0e-7)
        lo_w = safe_w - tl.log(1.0 - tl.exp(safe_w))
        lo_l = safe_l - tl.log(1.0 - tl.exp(safe_l))
        neg_d = -(lo_w - lo_l)
        or_loss = tl.where(neg_d > 20.0, neg_d, tl.log(1.0 + tl.exp(neg_d)))
        acc_loss += (-avg_w) + beta * or_loss
    tl.store(out_ptr + pid, acc_loss * inv_b)


@m1triton.jit
def _cpo_seq_reduce_kernel(
    pair_logp_ptr,
    w_mask_ptr,
    out_ptr,
    rows,
    B,
    inv_b,
    L,
    beta,
    nll_weight,
    BLOCK_L: tl.constexpr,
):
    pid = tl.program_id(0)
    acc_loss = 0.0
    for b in range(0, B):
        offs = tl.arange(0, BLOCK_L)
        mask = offs < L
        sum_w = tl.sum(tl.load(pair_logp_ptr + b * L + offs, mask=mask, other=0.0), axis=0)
        sum_l = tl.sum(tl.load(pair_logp_ptr + rows + b * L + offs, mask=mask, other=0.0), axis=0)
        cnt_w = tl.maximum(tl.sum(tl.load(w_mask_ptr + b * L + offs, mask=mask, other=0).to(tl.float32), axis=0), 1.0)
        neg_u = -beta * (sum_w - sum_l)
        pref = tl.where(neg_u > 20.0, neg_u, tl.log(1.0 + tl.exp(neg_u)))
        sft = -sum_w / cnt_w
        acc_loss += pref + nll_weight * sft
    tl.store(out_ptr + pid, acc_loss * inv_b)


@m1triton.jit
def _simpo_seq_reduce_kernel(
    pair_logp_ptr,
    w_mask_ptr,
    l_mask_ptr,
    out_ptr,
    rows,
    B,
    inv_b,
    L,
    beta,
    gamma,
    BLOCK_L: tl.constexpr,
):
    pid = tl.program_id(0)
    acc_loss = 0.0
    for b in range(0, B):
        offs = tl.arange(0, BLOCK_L)
        mask = offs < L
        sum_w = tl.sum(tl.load(pair_logp_ptr + b * L + offs, mask=mask, other=0.0), axis=0)
        sum_l = tl.sum(tl.load(pair_logp_ptr + rows + b * L + offs, mask=mask, other=0.0), axis=0)
        cnt_w = tl.maximum(tl.sum(tl.load(w_mask_ptr + b * L + offs, mask=mask, other=0).to(tl.float32), axis=0), 1.0)
        cnt_l = tl.maximum(tl.sum(tl.load(l_mask_ptr + b * L + offs, mask=mask, other=0).to(tl.float32), axis=0), 1.0)
        avg_w = sum_w / cnt_w
        avg_l = sum_l / cnt_l
        neg_m = -(beta * (avg_w - avg_l) - gamma)
        acc_loss += tl.where(neg_m > 20.0, neg_m, tl.log(1.0 + tl.exp(neg_m)))
    tl.store(out_ptr + pid, acc_loss * inv_b)


@m1triton.jit
def _kto_seq_reduce_kernel(
    pi_logp_ptr,
    ref_logp_ptr,
    is_des_ptr,
    out_ptr,
    B,
    inv_b,
    L,
    z0,
    beta,
    des_w,
    undes_w,
    BLOCK_L: tl.constexpr,
):
    pid = tl.program_id(0)
    acc_loss = 0.0
    for b in range(0, B):
        offs = tl.arange(0, BLOCK_L)
        mask = offs < L
        pi_lp = tl.sum(tl.load(pi_logp_ptr + b * L + offs, mask=mask, other=0.0), axis=0)
        ref_lp = tl.load(ref_logp_ptr + b).to(tl.float32)
        des = tl.load(is_des_ptr + b)
        log_ratio = pi_lp - ref_lp
        d_loss = des_w * (1.0 - tl.sigmoid(beta * (log_ratio - z0)))
        u_loss = undes_w * (1.0 - tl.sigmoid(beta * (z0 - log_ratio)))
        acc_loss += tl.where(des != 0, d_loss, u_loss)
    tl.store(out_ptr + pid, acc_loss * inv_b)


@m1triton.jit
def _sparsemax_single_kernel(
    x_ptr,
    out_ptr,
    D,
    stride_x,
    stride_o,
    IS_D_ALIGNED: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    tlx.vec_width(4)
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_D)
    if IS_D_ALIGNED:
        xf = tl.load(x_ptr + row * stride_x + cols).to(tl.float32)
    else:
        xf = tl.load(x_ptr + row * stride_x + cols, mask=cols < D, other=-6.5e4).to(tl.float32)
    z_max = tl.max(xf, axis=0)
    z = xf - z_max

    tau = -1.0
    for _ in tl.static_range(0, 12):
        in_sup = z > tau
        cnt = tl.sum(tl.where(in_sup, 1.0, 0.0), axis=0)
        s = tl.sum(tl.where(in_sup, z, 0.0), axis=0)
        tau = (s - 1.0) / tl.maximum(cnt, 1.0)

    out_v = tl.maximum(z - tau, 0.0)
    if IS_D_ALIGNED:
        tl.store(out_ptr + row * stride_o + cols, out_v)
    else:
        tl.store(out_ptr + row * stride_o + cols, out_v, mask=cols < D)


@m1triton.jit
def _sparsemax_chunked_kernel(
    x_ptr,
    out_ptr,
    D,
    stride_x,
    stride_o,
    BLOCK_D: tl.constexpr,
):
    tlx.vec_width(4)
    row = tl.program_id(0)
    row_x = row * stride_x
    z_max_v = tl.full((BLOCK_D,), -6.5e4, dtype=tl.float32)
    for c0 in range(0, D, BLOCK_D):
        cols = c0 + tl.arange(0, BLOCK_D)
        xf = tl.load(x_ptr + row_x + cols, mask=cols < D, other=-6.5e4).to(tl.float32)
        z_max_v = tl.maximum(z_max_v, xf)
    z_max = tl.max(z_max_v, axis=0)

    tau = -1.0
    for _ in range(0, 12):
        cnt_v = tl.zeros((BLOCK_D,), dtype=tl.float32)
        s_v = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for c0 in range(0, D, BLOCK_D):
            cols = c0 + tl.arange(0, BLOCK_D)
            z = tl.load(x_ptr + row_x + cols, mask=cols < D, other=-6.5e4).to(tl.float32) - z_max
            in_sup = z > tau
            cnt_v += tl.where(in_sup, 1.0, 0.0)
            s_v += tl.where(in_sup, z, 0.0)
        tau = (tl.sum(s_v, axis=0) - 1.0) / tl.maximum(tl.sum(cnt_v, axis=0), 1.0)

    row_o = row * stride_o
    for c0 in range(0, D, BLOCK_D):
        cols = c0 + tl.arange(0, BLOCK_D)
        mask = cols < D
        z = tl.load(x_ptr + row_x + cols, mask=mask, other=0.0).to(tl.float32) - z_max
        tl.store(out_ptr + row_o + cols, tl.maximum(z - tau, 0.0), mask=mask)


@m1triton.jit
def _qwen2vl_mrope_3d_gqa_kernel(
    q_ptr,
    k_ptr,
    cos_ptr,
    sin_ptr,
    q_out_ptr,
    k_out_ptr,
    BL,
    H_Q: tl.constexpr,
    H_KV: tl.constexpr,
    GROUP: tl.constexpr,
    HALF_D: tl.constexpr,
    SEC0: tl.constexpr,
    SEC01: tl.constexpr,
):
    tlx.vec_width(4)
    g = tl.program_id(0)
    bl = tl.program_id(1)
    offs = tl.arange(0, HALF_D)
    is_s0 = offs < SEC0
    is_s1 = offs < SEC01
    D = 2 * HALF_D
    stride_cm = BL * D
    c_base = bl * D

    c0_lo = tl.load(cos_ptr + c_base + offs).to(tl.float32)
    c1_lo = tl.load(cos_ptr + stride_cm + c_base + offs).to(tl.float32)
    c2_lo = tl.load(cos_ptr + 2 * stride_cm + c_base + offs).to(tl.float32)
    c_lo = tl.where(is_s0, c0_lo, tl.where(is_s1, c1_lo, c2_lo))

    c0_hi = tl.load(cos_ptr + c_base + HALF_D + offs).to(tl.float32)
    c1_hi = tl.load(cos_ptr + stride_cm + c_base + HALF_D + offs).to(tl.float32)
    c2_hi = tl.load(cos_ptr + 2 * stride_cm + c_base + HALF_D + offs).to(tl.float32)
    c_hi = tl.where(is_s0, c0_hi, tl.where(is_s1, c1_hi, c2_hi))

    s0_lo = tl.load(sin_ptr + c_base + offs).to(tl.float32)
    s1_lo = tl.load(sin_ptr + stride_cm + c_base + offs).to(tl.float32)
    s2_lo = tl.load(sin_ptr + 2 * stride_cm + c_base + offs).to(tl.float32)
    s_lo = tl.where(is_s0, s0_lo, tl.where(is_s1, s1_lo, s2_lo))

    s0_hi = tl.load(sin_ptr + c_base + HALF_D + offs).to(tl.float32)
    s1_hi = tl.load(sin_ptr + stride_cm + c_base + HALF_D + offs).to(tl.float32)
    s2_hi = tl.load(sin_ptr + 2 * stride_cm + c_base + HALF_D + offs).to(tl.float32)
    s_hi = tl.where(is_s0, s0_hi, tl.where(is_s1, s1_hi, s2_hi))

    q_base = bl * (H_Q * D) + g * (GROUP * D)
    for h in tl.static_range(0, GROUP):
        h_off = q_base + h * D
        x_lo = tl.load(q_ptr + h_off + offs).to(tl.float32)
        x_hi = tl.load(q_ptr + h_off + HALF_D + offs).to(tl.float32)
        tl.store(q_out_ptr + h_off + offs, x_lo * c_lo - x_hi * s_lo)
        tl.store(q_out_ptr + h_off + HALF_D + offs, x_hi * c_hi + x_lo * s_hi)

    k_off = bl * (H_KV * D) + g * D
    kx_lo = tl.load(k_ptr + k_off + offs).to(tl.float32)
    kx_hi = tl.load(k_ptr + k_off + HALF_D + offs).to(tl.float32)
    tl.store(k_out_ptr + k_off + offs, kx_lo * c_lo - kx_hi * s_lo)
    tl.store(k_out_ptr + k_off + HALF_D + offs, kx_hi * c_hi + kx_lo * s_hi)


@m1triton.jit
def _qwen2vl_mrope_3d_kernel(
    q_ptr,
    k_ptr,
    cos_ptr,
    sin_ptr,
    q_out_ptr,
    k_out_ptr,
    stride_qbl,
    stride_qh,
    stride_kbl,
    stride_kh,
    stride_cm,
    stride_cbl,
    stride_sm,
    stride_sbl,
    H_Q: tl.constexpr,
    H_KV: tl.constexpr,
    HALF_D: tl.constexpr,
    SEC0: tl.constexpr,
    SEC01: tl.constexpr,
):
    tlx.vec_width(4)
    bl = tl.program_id(0)
    offs = tl.arange(0, HALF_D)
    is_s0 = offs < SEC0
    is_s1 = offs < SEC01

    c_base = bl * stride_cbl
    s_base = bl * stride_sbl
    c0_lo = tl.load(cos_ptr + c_base + offs).to(tl.float32)
    c1_lo = tl.load(cos_ptr + stride_cm + c_base + offs).to(tl.float32)
    c2_lo = tl.load(cos_ptr + 2 * stride_cm + c_base + offs).to(tl.float32)
    c_lo = tl.where(is_s0, c0_lo, tl.where(is_s1, c1_lo, c2_lo))

    c0_hi = tl.load(cos_ptr + c_base + HALF_D + offs).to(tl.float32)
    c1_hi = tl.load(cos_ptr + stride_cm + c_base + HALF_D + offs).to(tl.float32)
    c2_hi = tl.load(cos_ptr + 2 * stride_cm + c_base + HALF_D + offs).to(tl.float32)
    c_hi = tl.where(is_s0, c0_hi, tl.where(is_s1, c1_hi, c2_hi))

    s0_lo = tl.load(sin_ptr + s_base + offs).to(tl.float32)
    s1_lo = tl.load(sin_ptr + stride_sm + s_base + offs).to(tl.float32)
    s2_lo = tl.load(sin_ptr + 2 * stride_sm + s_base + offs).to(tl.float32)
    s_lo = tl.where(is_s0, s0_lo, tl.where(is_s1, s1_lo, s2_lo))

    s0_hi = tl.load(sin_ptr + s_base + HALF_D + offs).to(tl.float32)
    s1_hi = tl.load(sin_ptr + stride_sm + s_base + HALF_D + offs).to(tl.float32)
    s2_hi = tl.load(sin_ptr + 2 * stride_sm + s_base + HALF_D + offs).to(tl.float32)
    s_hi = tl.where(is_s0, s0_hi, tl.where(is_s1, s1_hi, s2_hi))

    q_base = bl * stride_qbl
    for h in tl.static_range(0, H_Q):
        h_off = q_base + h * stride_qh
        x_lo = tl.load(q_ptr + h_off + offs).to(tl.float32)
        x_hi = tl.load(q_ptr + h_off + HALF_D + offs).to(tl.float32)
        tl.store(q_out_ptr + h_off + offs, x_lo * c_lo - x_hi * s_lo)
        tl.store(q_out_ptr + h_off + HALF_D + offs, x_hi * c_hi + x_lo * s_hi)

    k_base = bl * stride_kbl
    for h in tl.static_range(0, H_KV):
        h_off = k_base + h * stride_kh
        x_lo = tl.load(k_ptr + h_off + offs).to(tl.float32)
        x_hi = tl.load(k_ptr + h_off + HALF_D + offs).to(tl.float32)
        tl.store(k_out_ptr + h_off + offs, x_lo * c_lo - x_hi * s_lo)
        tl.store(k_out_ptr + h_off + HALF_D + offs, x_hi * c_hi + x_lo * s_hi)


@m1triton.jit
def _llama4_rope_gqa_kernel(
    q_ptr,
    k_ptr,
    cos_ptr,
    sin_ptr,
    q_out_ptr,
    k_out_ptr,
    H_Q: tl.constexpr,
    H_KV: tl.constexpr,
    GROUP: tl.constexpr,
    QUARTER_D: tl.constexpr,
):
    g = tl.program_id(0)
    bl = tl.program_id(1)
    offs = tl.arange(0, QUARTER_D)
    base_d = 4 * offs
    base_cs = 2 * offs
    D = 4 * QUARTER_D
    HALF_D = 2 * QUARTER_D

    c_base = bl * HALF_D + base_cs
    c0 = tl.load(cos_ptr + c_base).to(tl.float32)
    c1 = tl.load(cos_ptr + c_base + 1).to(tl.float32)
    s0 = tl.load(sin_ptr + c_base).to(tl.float32)
    s1 = tl.load(sin_ptr + c_base + 1).to(tl.float32)

    q_base = bl * (H_Q * D) + g * (GROUP * D) + base_d
    for h in tl.static_range(0, GROUP):
        h_off = q_base + h * D
        x0 = tl.load(q_ptr + h_off).to(tl.float32)
        x1 = tl.load(q_ptr + h_off + 1).to(tl.float32)
        x2 = tl.load(q_ptr + h_off + 2).to(tl.float32)
        x3 = tl.load(q_ptr + h_off + 3).to(tl.float32)
        tl.store(q_out_ptr + h_off, x0 * c0 - x1 * s0)
        tl.store(q_out_ptr + h_off + 1, x0 * s0 + x1 * c0)
        tl.store(q_out_ptr + h_off + 2, x2 * c1 - x3 * s1)
        tl.store(q_out_ptr + h_off + 3, x2 * s1 + x3 * c1)

    k_off = bl * (H_KV * D) + g * D + base_d
    kx0 = tl.load(k_ptr + k_off).to(tl.float32)
    kx1 = tl.load(k_ptr + k_off + 1).to(tl.float32)
    kx2 = tl.load(k_ptr + k_off + 2).to(tl.float32)
    kx3 = tl.load(k_ptr + k_off + 3).to(tl.float32)
    tl.store(k_out_ptr + k_off, kx0 * c0 - kx1 * s0)
    tl.store(k_out_ptr + k_off + 1, kx0 * s0 + kx1 * c0)
    tl.store(k_out_ptr + k_off + 2, kx2 * c1 - kx3 * s1)
    tl.store(k_out_ptr + k_off + 3, kx2 * s1 + kx3 * c1)


@m1triton.jit
def _llama4_interleaved_rope_kernel(
    q_ptr,
    k_ptr,
    cos_ptr,
    sin_ptr,
    q_out_ptr,
    k_out_ptr,
    stride_qbl,
    stride_qh,
    stride_kbl,
    stride_kh,
    stride_cbl,
    stride_sbl,
    H_Q: tl.constexpr,
    H_KV: tl.constexpr,
    QUARTER_D: tl.constexpr,
):
    bl = tl.program_id(0)
    offs = tl.arange(0, QUARTER_D)
    base_d = 4 * offs
    base_cs = 2 * offs

    c_base = bl * stride_cbl + base_cs
    s_base = bl * stride_sbl + base_cs
    c0 = tl.load(cos_ptr + c_base).to(tl.float32)
    c1 = tl.load(cos_ptr + c_base + 1).to(tl.float32)
    s0 = tl.load(sin_ptr + s_base).to(tl.float32)
    s1 = tl.load(sin_ptr + s_base + 1).to(tl.float32)

    q_base = bl * stride_qbl + base_d
    for h in range(0, H_Q):
        h_off = q_base + h * stride_qh
        x0 = tl.load(q_ptr + h_off).to(tl.float32)
        x1 = tl.load(q_ptr + h_off + 1).to(tl.float32)
        x2 = tl.load(q_ptr + h_off + 2).to(tl.float32)
        x3 = tl.load(q_ptr + h_off + 3).to(tl.float32)
        tl.store(q_out_ptr + h_off, x0 * c0 - x1 * s0)
        tl.store(q_out_ptr + h_off + 1, x0 * s0 + x1 * c0)
        tl.store(q_out_ptr + h_off + 2, x2 * c1 - x3 * s1)
        tl.store(q_out_ptr + h_off + 3, x2 * s1 + x3 * c1)

    k_base = bl * stride_kbl + base_d
    for h in range(0, H_KV):
        h_off = k_base + h * stride_kh
        x0 = tl.load(k_ptr + h_off).to(tl.float32)
        x1 = tl.load(k_ptr + h_off + 1).to(tl.float32)
        x2 = tl.load(k_ptr + h_off + 2).to(tl.float32)
        x3 = tl.load(k_ptr + h_off + 3).to(tl.float32)
        tl.store(k_out_ptr + h_off, x0 * c0 - x1 * s0)
        tl.store(k_out_ptr + h_off + 1, x0 * s0 + x1 * c0)
        tl.store(k_out_ptr + h_off + 2, x2 * c1 - x3 * s1)
        tl.store(k_out_ptr + h_off + 3, x2 * s1 + x3 * c1)


@m1triton.jit
def _dynamic_tanh_dyt_kernel(
    x_ptr,
    alpha_ptr,
    w_ptr,
    b_ptr,
    out_ptr,
    D,
    stride_xr,
    stride_or,
    BLOCK_D: tl.constexpr,
):
    tlx.vec_width(4)
    pid_c = tl.program_id(0)
    row = tl.program_id(1)
    cols = pid_c * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = cols < D

    alpha = tl.load(alpha_ptr).to(tl.float32)
    xv = tl.load(x_ptr + row * stride_xr + cols, mask=mask, other=0.0).to(tl.float32)
    wv = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    bv = tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + row * stride_or + cols, tl.tanh(xv * alpha) * wv + bv, mask=mask)


@m1triton.jit
def _modulated_rmsnorm_kernel(
    x_ptr,
    w_ptr,
    scale_mod_ptr,
    shift_mod_ptr,
    out_ptr,
    D,
    inv_d,
    eps,
    stride_xr,
    stride_smb,
    stride_shb,
    stride_or,
    SEQ_LEN: tl.constexpr,
    IS_D_ALIGNED: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    tlx.vec_width(4)
    row = tl.program_id(0)
    b = row // SEQ_LEN
    cols = tl.arange(0, BLOCK_D)

    if IS_D_ALIGNED:
        xv = tl.load(x_ptr + row * stride_xr + cols).to(tl.float32)
        rrms = tl.rsqrt(tl.sum(xv * xv, axis=0) * inv_d + eps)
        normed = xv * rrms
        wv = tl.load(w_ptr + cols).to(tl.float32)
        sm = tl.load(scale_mod_ptr + b * stride_smb + cols).to(tl.float32)
        sh = tl.load(shift_mod_ptr + b * stride_shb + cols).to(tl.float32)
        out_v = normed * ((1.0 + wv) * (1.0 + sm)) + sh
        tl.store(out_ptr + row * stride_or + cols, out_v)
    else:
        mask = cols < D
        xv = tl.load(x_ptr + row * stride_xr + cols, mask=mask, other=0.0).to(tl.float32)
        rrms = tl.rsqrt(tl.sum(xv * xv, axis=0) * inv_d + eps)
        normed = xv * rrms
        wv = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        sm = tl.load(scale_mod_ptr + b * stride_smb + cols, mask=mask, other=0.0).to(tl.float32)
        sh = tl.load(shift_mod_ptr + b * stride_shb + cols, mask=mask, other=0.0).to(tl.float32)
        out_v = normed * ((1.0 + wv) * (1.0 + sm)) + sh
        tl.store(out_ptr + row * stride_or + cols, out_v, mask=mask)


@m1triton.jit
def _geglu_1d_aligned_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    BLOCK: tl.constexpr,
):
    tlx.vec_width(4)
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    av = tl.load(a_ptr + offs).to(tl.float32)
    bv = tl.load(b_ptr + offs).to(tl.float32)
    u = av * (0.7978845608028654 + 0.035677408136300125 * (av * av))
    half_ab = 0.5 * av * bv
    tl.store(out_ptr + offs, half_ab + half_ab * tl.tanh(u))


@m1triton.jit
def _geglu_1d_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    N,
    BLOCK: tl.constexpr,
):
    tlx.vec_width(4)
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    av = tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    bv = tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    u = av * (0.7978845608028654 + 0.035677408136300125 * (av * av))
    half_ab = 0.5 * av * bv
    tl.store(out_ptr + offs, half_ab + half_ab * tl.tanh(u), mask=mask)


@m1triton.jit
def _multi_token_attn_kernel(
    scores_ptr,
    w_ptr,
    bias_ptr,
    out_ptr,
    L_q,
    L_k,
    stride_sb,
    stride_sh,
    stride_sq,
    stride_sk,
    stride_wh,
    stride_wq,
    stride_wk,
    stride_ob,
    stride_oh,
    stride_oq,
    stride_ok,
    H: tl.constexpr,
    K_Q: tl.constexpr,
    K_K: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    tlx.structure("causal_mask")
    qi = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H
    h = bh % H

    offs_k = tl.arange(0, BLOCK_K)
    mask_k = offs_k < L_k

    bias_h = tl.load(bias_ptr + h).to(tl.float32)
    acc = tl.full((BLOCK_K,), bias_h, dtype=tl.float32)
    s_bh = b * stride_sb + h * stride_sh

    for dq in tl.static_range(0, K_Q):
        src_q = qi - (K_Q - 1 - dq)
        q_ok = (src_q >= 0) & (src_q < L_q)
        s_row = s_bh + src_q * stride_sq
        for dk in tl.static_range(0, K_K):
            w_val = tl.load(w_ptr + h * stride_wh + dq * stride_wq + dk * stride_wk).to(tl.float32)
            src_k = offs_k - (K_K - 1 - dk)
            valid_in = mask_k & q_ok & (src_k >= 0) & (src_k <= src_q)
            s_in = tl.load(
                scores_ptr + s_row + src_k * stride_sk,
                mask=valid_in,
                other=0.0,
            ).to(tl.float32)
            acc = acc + s_in * w_val

    valid_out = mask_k & (offs_k <= qi)
    s_masked = tl.where(valid_out, acc, -1.0e30)
    m_row = tl.max(s_masked, axis=0)
    p = tl.where(valid_out, tl.exp(s_masked - m_row), 0.0)
    probs = p / tl.maximum(tl.sum(p, axis=0), 1.0e-30)

    tl.store(
        out_ptr + b * stride_ob + h * stride_oh + qi * stride_oq + offs_k * stride_ok,
        probs,
        mask=mask_k,
    )


def _compute_masked_tok_logps(
    logits: torch.Tensor,
    ids: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    bsz, seq_len, vocab = logits.shape
    rows = bsz * seq_len
    logits_2d = logits.view(rows, vocab)
    out = torch.empty((rows,), device=logits.device, dtype=torch.float32)
    _masked_token_logp_kernel[(rows,)](
        logits_2d,
        ids.view(rows),
        mask.view(rows),
        out,
        vocab,
        logits_2d.stride(0),
        BLOCK_V=1024,
        num_warps=4,
        fast_math=True,
    )
    return out


def _compute_paired_masked_tok_logps(
    chosen_logits: torch.Tensor,
    rejected_logits: torch.Tensor,
    chosen_ids: torch.Tensor,
    rejected_ids: torch.Tensor,
    chosen_mask: torch.Tensor,
    rejected_mask: torch.Tensor,
) -> torch.Tensor:
    bsz, seq_len, vocab = chosen_logits.shape
    rows = bsz * seq_len
    w_2d = chosen_logits.view(rows, vocab)
    l_2d = rejected_logits.view(rows, vocab)
    out = torch.empty((2 * rows,), device=chosen_logits.device, dtype=torch.float32)
    _paired_masked_token_logp_kernel[(rows, 2)](
        w_2d,
        l_2d,
        chosen_ids.view(rows),
        rejected_ids.view(rows),
        chosen_mask.view(rows),
        rejected_mask.view(rows),
        out,
        rows,
        vocab,
        w_2d.stride(0),
        l_2d.stride(0),
        BLOCK_V=1024,
        num_warps=4,
        fast_math=True,
    )
    return out


def op_18_grpo_loss(
    policy_logits: torch.Tensor,
    selected_ids: torch.Tensor,
    old_logps: torch.Tensor,
    ref_logps: torch.Tensor,
    advantages: torch.Tensor,
    completion_mask: torch.Tensor,
    clip_eps: float,
    beta: float,
) -> torch.Tensor:
    bsz, seq_len, vocab = policy_logits.shape
    rows = bsz * seq_len
    logits_2d = policy_logits.view(rows, vocab)
    tok_loss = torch.empty((rows,), device=policy_logits.device, dtype=torch.float32)
    tok_valid = torch.empty((rows,), device=policy_logits.device, dtype=torch.float32)
    ce = float(clip_eps)
    _grpo_token_loss_kernel[(rows,)](
        logits_2d,
        selected_ids.view(rows),
        old_logps.view(rows),
        ref_logps.view(rows),
        advantages,
        completion_mask.view(rows),
        tok_loss,
        tok_valid,
        vocab,
        1.0 - ce,
        1.0 + ce,
        float(beta),
        logits_2d.stride(0),
        SEQ_LEN=seq_len,
        BLOCK_V=1024,
        num_warps=4,
        fast_math=True,
    )
    return _reduce_masked_mean(tok_loss, tok_valid)


def op_19_dpo_loss(
    policy_chosen_logits: torch.Tensor,
    policy_rejected_logits: torch.Tensor,
    ref_chosen_logps: torch.Tensor,
    ref_rejected_logps: torch.Tensor,
    chosen_ids: torch.Tensor,
    rejected_ids: torch.Tensor,
    chosen_mask: torch.Tensor,
    rejected_mask: torch.Tensor,
    beta: float,
) -> torch.Tensor:
    bsz, seq_len, _ = policy_chosen_logits.shape
    rows = bsz * seq_len
    pair_lp = _compute_paired_masked_tok_logps(
        policy_chosen_logits,
        policy_rejected_logits,
        chosen_ids,
        rejected_ids,
        chosen_mask,
        rejected_mask,
    )
    out_buf = torch.empty((1,), device=policy_chosen_logits.device, dtype=torch.float32)
    _dpo_seq_reduce_kernel[(1,)](
        pair_lp,
        ref_chosen_logps,
        ref_rejected_logps,
        out_buf,
        rows,
        bsz,
        1.0 / float(bsz),
        seq_len,
        float(beta),
        BLOCK_L=max(16, _next_pow2(seq_len)),
        num_warps=1,
        fast_math=True,
    )
    return out_buf.reshape(())


def op_20_orpo_loss(
    chosen_logits: torch.Tensor,
    rejected_logits: torch.Tensor,
    chosen_ids: torch.Tensor,
    rejected_ids: torch.Tensor,
    chosen_mask: torch.Tensor,
    rejected_mask: torch.Tensor,
    beta: float,
) -> torch.Tensor:
    bsz, seq_len, _ = chosen_logits.shape
    rows = bsz * seq_len
    pair_lp = _compute_paired_masked_tok_logps(
        chosen_logits,
        rejected_logits,
        chosen_ids,
        rejected_ids,
        chosen_mask,
        rejected_mask,
    )
    out_buf = torch.empty((1,), device=chosen_logits.device, dtype=torch.float32)
    _orpo_seq_reduce_kernel[(1,)](
        pair_lp,
        chosen_mask.view(-1),
        rejected_mask.view(-1),
        out_buf,
        rows,
        bsz,
        1.0 / float(bsz),
        seq_len,
        float(beta),
        BLOCK_L=max(16, _next_pow2(seq_len)),
        num_warps=1,
        fast_math=True,
    )
    return out_buf.reshape(())


def op_21_cpo_loss(
    chosen_logits: torch.Tensor,
    rejected_logits: torch.Tensor,
    chosen_ids: torch.Tensor,
    rejected_ids: torch.Tensor,
    chosen_mask: torch.Tensor,
    rejected_mask: torch.Tensor,
    beta: float,
    nll_weight: float,
) -> torch.Tensor:
    bsz, seq_len, _ = chosen_logits.shape
    rows = bsz * seq_len
    pair_lp = _compute_paired_masked_tok_logps(
        chosen_logits,
        rejected_logits,
        chosen_ids,
        rejected_ids,
        chosen_mask,
        rejected_mask,
    )
    out_buf = torch.empty((1,), device=chosen_logits.device, dtype=torch.float32)
    _cpo_seq_reduce_kernel[(1,)](
        pair_lp,
        chosen_mask.view(-1),
        out_buf,
        rows,
        bsz,
        1.0 / float(bsz),
        seq_len,
        float(beta),
        float(nll_weight),
        BLOCK_L=max(16, _next_pow2(seq_len)),
        num_warps=1,
        fast_math=True,
    )
    return out_buf.reshape(())


def op_22_simpo_loss(
    chosen_logits: torch.Tensor,
    rejected_logits: torch.Tensor,
    chosen_ids: torch.Tensor,
    rejected_ids: torch.Tensor,
    chosen_mask: torch.Tensor,
    rejected_mask: torch.Tensor,
    beta: float,
    gamma: float,
) -> torch.Tensor:
    bsz, seq_len, _ = chosen_logits.shape
    rows = bsz * seq_len
    pair_lp = _compute_paired_masked_tok_logps(
        chosen_logits,
        rejected_logits,
        chosen_ids,
        rejected_ids,
        chosen_mask,
        rejected_mask,
    )
    out_buf = torch.empty((1,), device=chosen_logits.device, dtype=torch.float32)
    _simpo_seq_reduce_kernel[(1,)](
        pair_lp,
        chosen_mask.view(-1),
        rejected_mask.view(-1),
        out_buf,
        rows,
        bsz,
        1.0 / float(bsz),
        seq_len,
        float(beta),
        float(gamma),
        BLOCK_L=max(16, _next_pow2(seq_len)),
        num_warps=1,
        fast_math=True,
    )
    return out_buf.reshape(())


def op_23_kto_loss(
    policy_logits: torch.Tensor,
    ref_logps: torch.Tensor,
    target_ids: torch.Tensor,
    completion_mask: torch.Tensor,
    is_desirable: torch.Tensor,
    kl_ref: float,
    beta: float,
    desirable_weight: float,
    undesirable_weight: float,
) -> torch.Tensor:
    bsz, seq_len, _ = policy_logits.shape
    pi_lp = _compute_masked_tok_logps(policy_logits, target_ids, completion_mask)
    out_buf = torch.empty((1,), device=policy_logits.device, dtype=torch.float32)
    _kto_seq_reduce_kernel[(1,)](
        pi_lp,
        ref_logps,
        is_desirable,
        out_buf,
        bsz,
        1.0 / float(bsz),
        seq_len,
        max(0.0, float(kl_ref)),
        float(beta),
        float(desirable_weight),
        float(undesirable_weight),
        BLOCK_L=max(16, _next_pow2(seq_len)),
        num_warps=1,
        fast_math=True,
    )
    return out_buf.reshape(())


def op_28_sparsemax(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1]
    rows = x.numel() // d
    x_c = x if x.is_contiguous() else x.contiguous()
    out = torch.empty_like(x_c)
    if d <= 4096:
        block_d = max(64, _next_pow2(d))
        warps = 1 if block_d <= 1024 else 4
        _sparsemax_single_kernel[(rows,)](
            x_c,
            out,
            d,
            d,
            d,
            IS_D_ALIGNED=(d == block_d),
            BLOCK_D=block_d,
            num_warps=warps,
            fast_math=True,
        )
    else:
        _sparsemax_chunked_kernel[(rows,)](
            x_c,
            out,
            d,
            d,
            d,
            BLOCK_D=2048,
            num_warps=8,
            fast_math=True,
        )
    return out


def op_29_qwen2vl_mrope_3d(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    bsz, seq_len, hq, d = q.shape
    hkv = k.shape[2]
    bl = bsz * seq_len
    q_c = q if q.is_contiguous() else q.contiguous()
    k_c = k if k.is_contiguous() else k.contiguous()
    cos_c = cos if cos.is_contiguous() else cos.contiguous()
    sin_c = sin if sin.is_contiguous() else sin.contiguous()
    q_out = torch.empty_like(q_c)
    k_out = torch.empty_like(k_c)

    if hkv > 0 and (hq % hkv == 0):
        _qwen2vl_mrope_3d_gqa_kernel[(hkv, bl)](
            q_c,
            k_c,
            cos_c,
            sin_c,
            q_out,
            k_out,
            bl,
            H_Q=hq,
            H_KV=hkv,
            GROUP=hq // hkv,
            HALF_D=d // 2,
            SEC0=16,
            SEC01=40,
            num_warps=1,
            fast_math=True,
        )
        return q_out, k_out

    q_3d = q_c.view(bl, hq, d)
    k_3d = k_c.view(bl, hkv, d)
    cos_3d = cos_c.view(3, bl, d)
    sin_3d = sin_c.view(3, bl, d)
    _qwen2vl_mrope_3d_kernel[(bl,)](
        q_3d,
        k_3d,
        cos_3d,
        sin_3d,
        q_out.view(bl, hq, d),
        k_out.view(bl, hkv, d),
        q_3d.stride(0),
        q_3d.stride(1),
        k_3d.stride(0),
        k_3d.stride(1),
        cos_3d.stride(0),
        cos_3d.stride(1),
        sin_3d.stride(0),
        sin_3d.stride(1),
        H_Q=hq,
        H_KV=hkv,
        HALF_D=d // 2,
        SEC0=16,
        SEC01=40,
        num_warps=1,
        fast_math=True,
    )
    return q_out, k_out


def op_30_llama4_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    freqs_cos: torch.Tensor,
    freqs_sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    bsz, seq_len, hq, d = q.shape
    hkv = k.shape[2]
    bl = bsz * seq_len
    q_c = q if q.is_contiguous() else q.contiguous()
    k_c = k if k.is_contiguous() else k.contiguous()
    cos_c = freqs_cos if freqs_cos.is_contiguous() else freqs_cos.contiguous()
    sin_c = freqs_sin if freqs_sin.is_contiguous() else freqs_sin.contiguous()
    q_out = torch.empty_like(q_c)
    k_out = torch.empty_like(k_c)

    if hkv > 0 and (hq % hkv == 0):
        _llama4_rope_gqa_kernel[(hkv, bl)](
            q_c,
            k_c,
            cos_c,
            sin_c,
            q_out,
            k_out,
            H_Q=hq,
            H_KV=hkv,
            GROUP=hq // hkv,
            QUARTER_D=d // 4,
            num_warps=1,
            fast_math=True,
        )
        return q_out, k_out

    half_d = d // 2
    q_3d = q_c.view(bl, hq, d)
    k_3d = k_c.view(bl, hkv, d)
    cos_2d = cos_c.view(bl, half_d)
    sin_2d = sin_c.view(bl, half_d)
    _llama4_interleaved_rope_kernel[(bl,)](
        q_3d,
        k_3d,
        cos_2d,
        sin_2d,
        q_out.view(bl, hq, d),
        k_out.view(bl, hkv, d),
        q_3d.stride(0),
        q_3d.stride(1),
        k_3d.stride(0),
        k_3d.stride(1),
        cos_2d.stride(0),
        sin_2d.stride(0),
        H_Q=hq,
        H_KV=hkv,
        QUARTER_D=d // 4,
        num_warps=1,
        fast_math=True,
    )
    return q_out, k_out


def op_31_dynamic_tanh_dyt(
    x: torch.Tensor,
    alpha: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor:
    d = x.shape[-1]
    rows = x.numel() // d
    x_c = x if x.is_contiguous() else x.contiguous()
    out = torch.empty_like(x_c)
    block_d = 2048 if d >= 2048 else 1024
    grid = (m1triton.cdiv(d, block_d), rows)
    _dynamic_tanh_dyt_kernel[grid](
        x_c,
        alpha,
        weight,
        bias,
        out,
        d,
        d,
        d,
        BLOCK_D=block_d,
        num_warps=4,
        fast_math=True,
    )
    return out


def op_32_modulated_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale_mod: torch.Tensor,
    shift_mod: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    bsz, seq_len, d = x.shape
    rows = bsz * seq_len
    x_c = x if x.is_contiguous() else x.contiguous()
    out = torch.empty_like(x_c)
    block_d = max(64, _next_pow2(d))
    _modulated_rmsnorm_kernel[(rows,)](
        x_c,
        weight,
        scale_mod,
        shift_mod,
        out,
        d,
        1.0 / float(d),
        float(eps),
        d,
        scale_mod.stride(0),
        shift_mod.stride(0),
        d,
        SEQ_LEN=seq_len,
        IS_D_ALIGNED=(d == block_d),
        BLOCK_D=block_d,
        num_warps=4,
        fast_math=True,
    )
    return out


def op_33_geglu(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    n = a.numel()
    a_c = a if a.is_contiguous() else a.contiguous()
    b_c = b if b.is_contiguous() else b.contiguous()
    out = torch.empty_like(a_c)
    block = 1024
    if n % block == 0:
        _geglu_1d_aligned_kernel[(n // block,)](
            a_c,
            b_c,
            out,
            BLOCK=block,
            num_warps=8,
            fast_math=True,
        )
    else:
        _geglu_1d_kernel[(m1triton.cdiv(n, block),)](
            a_c,
            b_c,
            out,
            n,
            BLOCK=block,
            num_warps=8,
            fast_math=True,
        )
    return out


def op_34_multi_token_attention(
    scores: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_bias: torch.Tensor,
) -> torch.Tensor:
    bsz, heads, l_q, l_k = scores.shape
    k_q, k_k = conv_weight.shape[2], conv_weight.shape[3]
    out = torch.empty_like(scores)
    grid = (l_q, bsz * heads)
    block_k = max(16, _next_pow2(l_k))
    warps = 1 if block_k <= 256 else 4
    _multi_token_attn_kernel[grid](
        scores,
        conv_weight,
        conv_bias,
        out,
        l_q,
        l_k,
        scores.stride(0),
        scores.stride(1),
        scores.stride(2),
        scores.stride(3),
        conv_weight.stride(0),
        conv_weight.stride(2),
        conv_weight.stride(3),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        H=heads,
        K_Q=k_q,
        K_K=k_k,
        BLOCK_K=block_k,
        num_warps=warps,
        fast_math=True,
    )
    return out
