"""Portable Triton + tlx recurrent state-space, RMSNorm, and partial RoPE kernels."""

from __future__ import annotations

import torch

import m1triton
import m1triton.language as tl
import m1triton.tlx as tlx


def _next_pow2(x: int) -> int:
    p = 1
    while p < x:
        p *= 2
    return p


@m1triton.jit(fast_math=True)
def _gdn_ragged_k_last_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    init_state_ptr,
    a_log_ptr,
    a_ptr,
    dt_bias_ptr,
    b_ptr,
    cu_seqlens_ptr,
    out_ptr,
    final_state_ptr,
    scale,
    stride_qt,
    stride_qh,
    stride_kt,
    stride_kh,
    stride_vt,
    stride_vh,
    stride_sb,
    stride_sh,
    stride_sv,
    stride_at,
    stride_ah,
    stride_bt,
    stride_bh,
    stride_ot,
    stride_oh,
    stride_fsb,
    stride_fsh,
    stride_fsv,
    H_V: tl.constexpr,
    REP_QK: tl.constexpr,
    D_V: tl.constexpr,
    D_K: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    tlx.vec_width(4)
    pid_v = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b_idx = pid_bh // H_V
    hv = pid_bh % H_V
    hqk = hv // REP_QK

    offs_v = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
    offs_k = tl.arange(0, D_K)
    mask_v = offs_v < D_V
    mask_vk = mask_v[:, None]

    st = tl.load(
        init_state_ptr + b_idx * stride_sb + hv * stride_sh + offs_v[:, None] * stride_sv + offs_k[None, :],
        mask=mask_vk,
        other=0.0,
    ).to(tl.float32)

    a_exp = tl.exp(tl.load(a_log_ptr + hv).to(tl.float32))
    dtb = tl.load(dt_bias_ptr + hv).to(tl.float32)

    t_start = tl.load(cu_seqlens_ptr + b_idx)
    t_end = tl.load(cu_seqlens_ptr + b_idx + 1)

    for t in range(t_start, t_end):
        a_val = tl.load(a_ptr + t * stride_at + hv * stride_ah).to(tl.float32)
        b_val = tl.load(b_ptr + t * stride_bt + hv * stride_bh).to(tl.float32)
        sp_in = a_val + dtb
        sp = tl.where(sp_in > 20.0, sp_in, tl.log(1.0 + tl.exp(sp_in)))
        alpha = tl.exp(-a_exp * sp)
        beta = tl.sigmoid(b_val)

        kt = tl.load(k_ptr + t * stride_kt + hqk * stride_kh + offs_k).to(tl.float32)
        qt = tl.load(q_ptr + t * stride_qt + hqk * stride_qh + offs_k).to(tl.float32)
        vt = tl.load(v_ptr + t * stride_vt + hv * stride_vh + offs_v, mask=mask_v, other=0.0).to(tl.float32)

        st = st * alpha
        v_pred = tl.sum(st * kt[None, :], axis=1)
        delta = beta * (vt - v_pred)
        st = st + delta[:, None] * kt[None, :]
        ot = tl.sum(st * qt[None, :], axis=1) * scale

        tl.store(out_ptr + t * stride_ot + hv * stride_oh + offs_v, ot, mask=mask_v)

    tl.store(
        final_state_ptr + b_idx * stride_fsb + hv * stride_fsh + offs_v[:, None] * stride_fsv + offs_k[None, :],
        st,
        mask=mask_vk,
    )


@m1triton.jit(fast_math=True)
def _gdn_decode_k_last_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    init_state_ptr,
    a_log_ptr,
    a_ptr,
    dt_bias_ptr,
    b_ptr,
    out_ptr,
    final_state_ptr,
    scale,
    stride_qb,
    stride_qh,
    stride_kb,
    stride_kh,
    stride_vb,
    stride_vh,
    stride_sb,
    stride_sh,
    stride_sv,
    stride_ab,
    stride_ah,
    stride_bb,
    stride_bh,
    stride_ob,
    stride_oh,
    stride_fsb,
    stride_fsh,
    stride_fsv,
    H_V: tl.constexpr,
    REP_QK: tl.constexpr,
    D_V: tl.constexpr,
    D_K: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    tlx.vec_width(4)
    pid_v = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b_idx = pid_bh // H_V
    hv = pid_bh % H_V
    hqk = hv // REP_QK

    offs_v = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
    offs_k = tl.arange(0, D_K)
    mask_v = offs_v < D_V
    mask_vk = mask_v[:, None]

    st = tl.load(
        init_state_ptr + b_idx * stride_sb + hv * stride_sh + offs_v[:, None] * stride_sv + offs_k[None, :],
        mask=mask_vk,
        other=0.0,
    ).to(tl.float32)

    a_exp = tl.exp(tl.load(a_log_ptr + hv).to(tl.float32))
    dtb = tl.load(dt_bias_ptr + hv).to(tl.float32)
    a_val = tl.load(a_ptr + b_idx * stride_ab + hv * stride_ah).to(tl.float32)
    b_val = tl.load(b_ptr + b_idx * stride_bb + hv * stride_bh).to(tl.float32)
    sp_in = a_val + dtb
    sp = tl.where(sp_in > 20.0, sp_in, tl.log(1.0 + tl.exp(sp_in)))
    alpha = tl.exp(-a_exp * sp)
    beta = tl.sigmoid(b_val)

    kt = tl.load(k_ptr + b_idx * stride_kb + hqk * stride_kh + offs_k).to(tl.float32)
    qt = tl.load(q_ptr + b_idx * stride_qb + hqk * stride_qh + offs_k).to(tl.float32)
    vt = tl.load(v_ptr + b_idx * stride_vb + hv * stride_vh + offs_v, mask=mask_v, other=0.0).to(tl.float32)

    st = st * alpha
    v_pred = tl.sum(st * kt[None, :], axis=1)
    delta = beta * (vt - v_pred)
    st = st + delta[:, None] * kt[None, :]
    ot = tl.sum(st * qt[None, :], axis=1) * scale

    tl.store(out_ptr + b_idx * stride_ob + hv * stride_oh + offs_v, ot, mask=mask_v)
    tl.store(
        final_state_ptr + b_idx * stride_fsb + hv * stride_fsh + offs_v[:, None] * stride_fsv + offs_k[None, :],
        st,
        mask=mask_vk,
    )


@m1triton.jit(fast_math=True)
def _gdn_batched_k_last_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    init_state_ptr,
    a_log_ptr,
    a_ptr,
    dt_bias_ptr,
    b_ptr,
    out_ptr,
    final_state_ptr,
    scale,
    seq_len,
    stride_qb,
    stride_qt,
    stride_qh,
    stride_kb,
    stride_kt,
    stride_kh,
    stride_vb,
    stride_vt,
    stride_vh,
    stride_ab,
    stride_at,
    stride_ah,
    stride_bb,
    stride_bt,
    stride_bh,
    stride_ob,
    stride_ot,
    stride_oh,
    H_V: tl.constexpr,
    REP_QK: tl.constexpr,
    D_V: tl.constexpr,
    D_K: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    tlx.vec_width(4)
    pid_v = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b_idx = pid_bh // H_V
    hv = pid_bh % H_V
    hqk = hv // REP_QK

    offs_v = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
    offs_k = tl.arange(0, D_K)
    mask_v = offs_v < D_V
    mask_vk = mask_v[:, None]

    state_off = pid_bh * (D_V * D_K) + offs_v[:, None] * D_K + offs_k[None, :]
    st = tl.load(init_state_ptr + state_off, mask=mask_vk, other=0.0).to(tl.float32)

    a_exp = tl.exp(tl.load(a_log_ptr + hv).to(tl.float32))
    dtb = tl.load(dt_bias_ptr + hv).to(tl.float32)

    q_base = b_idx * stride_qb + hqk * stride_qh
    k_base = b_idx * stride_kb + hqk * stride_kh
    v_base = b_idx * stride_vb + hv * stride_vh
    a_base = b_idx * stride_ab + hv * stride_ah
    b_base = b_idx * stride_bb + hv * stride_bh
    o_base = b_idx * stride_ob + hv * stride_oh

    for t in range(0, seq_len):
        a_val = tl.load(a_ptr + a_base + t * stride_at).to(tl.float32)
        b_val = tl.load(b_ptr + b_base + t * stride_bt).to(tl.float32)
        sp_in = a_val + dtb
        sp = tl.where(sp_in > 20.0, sp_in, tl.log(1.0 + tl.exp(sp_in)))
        alpha = tl.exp(-a_exp * sp)
        beta = tl.sigmoid(b_val)

        kt = tl.load(k_ptr + k_base + t * stride_kt + offs_k).to(tl.float32)
        qt = tl.load(q_ptr + q_base + t * stride_qt + offs_k).to(tl.float32)
        vt = tl.load(v_ptr + v_base + t * stride_vt + offs_v, mask=mask_v, other=0.0).to(tl.float32)

        st = st * alpha
        v_pred = tl.sum(st * kt[None, :], axis=1)
        delta = beta * (vt - v_pred)
        st = st + delta[:, None] * kt[None, :]
        ot = tl.sum(st * qt[None, :], axis=1) * scale

        tl.store(out_ptr + o_base + t * stride_ot + offs_v, ot, mask=mask_v)

    tl.store(final_state_ptr + state_off, st, mask=mask_vk)


@m1triton.jit(fast_math=True)
def _mamba_ssu_decode_kernel(
    state_ptr,
    x_ptr,
    dt_ptr,
    a_ptr,
    b_ssm_ptr,
    c_ssm_ptr,
    d_skip_ptr,
    z_ptr,
    dt_bias_ptr,
    out_ptr,
    next_state_ptr,
    stride_sb,
    stride_sh,
    stride_sp,
    stride_xb,
    stride_xh,
    stride_dtb,
    stride_dth,
    stride_bb,
    stride_bg,
    stride_cb,
    stride_cg,
    stride_zb,
    stride_zh,
    stride_ob,
    stride_oh,
    stride_nsb,
    stride_nsh,
    stride_nsp,
    H: tl.constexpr,
    GROUP_REP: tl.constexpr,
    P_DIM: tl.constexpr,
    N_DIM: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    tlx.vec_width(4)
    pid_p = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh % H
    g = h // GROUP_REP

    offs_p = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
    offs_n = tl.arange(0, N_DIM)
    mask_p = offs_p < P_DIM

    dt_in = tl.load(dt_ptr + b * stride_dtb + h * stride_dth).to(tl.float32) + tl.load(dt_bias_ptr + h).to(tl.float32)
    dt_hat = tl.where(dt_in > 20.0, dt_in, tl.log(1.0 + tl.exp(dt_in)))
    a_val = tl.load(a_ptr + h).to(tl.float32)
    da = tl.exp(dt_hat * a_val)
    d_val = tl.load(d_skip_ptr + h).to(tl.float32)

    st = tl.load(
        state_ptr + b * stride_sb + h * stride_sh + offs_p[:, None] * stride_sp + offs_n[None, :],
        mask=mask_p[:, None],
        other=0.0,
    ).to(tl.float32)
    xv = tl.load(x_ptr + b * stride_xb + h * stride_xh + offs_p, mask=mask_p, other=0.0).to(tl.float32)
    zv = tl.load(z_ptr + b * stride_zb + h * stride_zh + offs_p, mask=mask_p, other=0.0).to(tl.float32)
    bv = tl.load(b_ssm_ptr + b * stride_bb + g * stride_bg + offs_n).to(tl.float32)
    cv = tl.load(c_ssm_ptr + b * stride_cb + g * stride_cg + offs_n).to(tl.float32)

    next_st = st * da + (dt_hat * xv[:, None]) * bv[None, :]
    tl.store(
        next_state_ptr + b * stride_nsb + h * stride_nsh + offs_p[:, None] * stride_nsp + offs_n[None, :],
        next_st,
        mask=mask_p[:, None],
    )

    y = tl.sum(next_st * cv[None, :], axis=1) + d_val * xv
    out_v = y * (zv * tl.sigmoid(zv))
    tl.store(out_ptr + b * stride_ob + h * stride_oh + offs_p, out_v, mask=mask_p)


@m1triton.jit(fast_math=True)
def _fused_add_rmsnorm_single_kernel(
    x_ptr,
    res_ptr,
    w_ptr,
    out_ptr,
    res_out_ptr,
    D,
    inv_d,
    eps,
    stride_x,
    stride_r,
    stride_o,
    stride_ro,
    BLOCK_D: tl.constexpr,
):
    tlx.vec_width(4)
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D

    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    res = tl.load(res_ptr + row * stride_r + cols, mask=mask, other=0.0).to(tl.float32)
    r = x + res
    tl.store(res_out_ptr + row * stride_ro + cols, r, mask=mask)

    rrms = tl.rsqrt(tl.sum(r * r, axis=0) * inv_d + eps)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + row * stride_o + cols, r * rrms * w, mask=mask)


@m1triton.jit(fast_math=True)
def _fused_add_rmsnorm_chunked_kernel(
    x_ptr,
    res_ptr,
    w_ptr,
    out_ptr,
    res_out_ptr,
    D,
    inv_d,
    eps,
    stride_x,
    stride_r,
    stride_o,
    stride_ro,
    BLOCK_D: tl.constexpr,
):
    tlx.vec_width(4)
    row = tl.program_id(0)
    sum_sq = 0.0
    for c0 in range(0, D, BLOCK_D):
        cols = c0 + tl.arange(0, BLOCK_D)
        mask = cols < D
        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        res = tl.load(res_ptr + row * stride_r + cols, mask=mask, other=0.0).to(tl.float32)
        r = x + res
        tl.store(res_out_ptr + row * stride_ro + cols, r, mask=mask)
        sum_sq += tl.sum(r * r, axis=0)

    rrms = tl.rsqrt(sum_sq * inv_d + eps)
    for c0 in range(0, D, BLOCK_D):
        cols = c0 + tl.arange(0, BLOCK_D)
        mask = cols < D
        r = tl.load(res_out_ptr + row * stride_ro + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + row * stride_o + cols, r * rrms * w, mask=mask)


@m1triton.jit(fast_math=True)
def _partial_rope_neox_gqa_kernel(
    q_ptr,
    k_ptr,
    cos_ptr,
    sin_ptr,
    pos_ptr,
    qo_ptr,
    ko_ptr,
    H_Q: tl.constexpr,
    H_KV: tl.constexpr,
    GROUP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HALF_ROT: tl.constexpr,
):
    tlx.vec_width(4)
    g = tl.program_id(0)
    tok = tl.program_id(1)
    pos = tl.load(pos_ptr + tok)
    offs = tl.arange(0, HALF_ROT)

    c = tl.load(cos_ptr + pos * HALF_ROT + offs).to(tl.float32)
    s = tl.load(sin_ptr + pos * HALF_ROT + offs).to(tl.float32)

    q_base = tok * (H_Q * HEAD_DIM) + g * (GROUP * HEAD_DIM)
    for h in tl.static_range(0, GROUP):
        ho = q_base + h * HEAD_DIM
        x1 = tl.load(q_ptr + ho + offs).to(tl.float32)
        x2 = tl.load(q_ptr + ho + HALF_ROT + offs).to(tl.float32)
        tl.store(qo_ptr + ho + offs, x1 * c - x2 * s)
        tl.store(qo_ptr + ho + HALF_ROT + offs, x2 * c + x1 * s)
        for d0 in tl.static_range(2 * HALF_ROT, HEAD_DIM, HALF_ROT):
            tl.store(qo_ptr + ho + d0 + offs, tl.load(q_ptr + ho + d0 + offs))

    ko = tok * (H_KV * HEAD_DIM) + g * HEAD_DIM
    kx1 = tl.load(k_ptr + ko + offs).to(tl.float32)
    kx2 = tl.load(k_ptr + ko + HALF_ROT + offs).to(tl.float32)
    tl.store(ko_ptr + ko + offs, kx1 * c - kx2 * s)
    tl.store(ko_ptr + ko + HALF_ROT + offs, kx2 * c + kx1 * s)
    for d0 in tl.static_range(2 * HALF_ROT, HEAD_DIM, HALF_ROT):
        tl.store(ko_ptr + ko + d0 + offs, tl.load(k_ptr + ko + d0 + offs))


@m1triton.jit(fast_math=True)
def _partial_rope_neox_single_kernel(
    x_ptr,
    cos_ptr,
    sin_ptr,
    pos_ptr,
    out_ptr,
    stride_xt,
    stride_xh,
    stride_cp,
    stride_sp,
    stride_ot,
    stride_oh,
    HEAD_DIM: tl.constexpr,
    HALF_ROT: tl.constexpr,
):
    tlx.vec_width(4)
    tok = tl.program_id(0)
    h = tl.program_id(1)
    pos = tl.load(pos_ptr + tok)
    offs = tl.arange(0, HALF_ROT)

    c = tl.load(cos_ptr + pos * stride_cp + offs).to(tl.float32)
    s = tl.load(sin_ptr + pos * stride_sp + offs).to(tl.float32)

    in_base = x_ptr + tok * stride_xt + h * stride_xh
    out_base = out_ptr + tok * stride_ot + h * stride_oh

    x1 = tl.load(in_base + offs).to(tl.float32)
    x2 = tl.load(in_base + HALF_ROT + offs).to(tl.float32)
    tl.store(out_base + offs, x1 * c - x2 * s)
    tl.store(out_base + HALF_ROT + offs, x2 * c + x1 * s)

    for d0 in tl.static_range(2 * HALF_ROT, HEAD_DIM, HALF_ROT):
        xp = tl.load(in_base + d0 + offs)
        tl.store(out_base + d0 + offs, xp)


def op_05_gdn_prefill_k_last(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    init_state: torch.Tensor,
    a_log: torch.Tensor,
    a: torch.Tensor,
    dt_bias: torch.Tensor,
    b: torch.Tensor,
    cu_seqlens: torch.Tensor,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    q_c = q if q.stride(-1) == 1 else q.contiguous()
    k_c = k if k.stride(-1) == 1 else k.contiguous()
    v_c = v if v.stride(-1) == 1 else v.contiguous()
    s_c = init_state if init_state.stride(-1) == 1 else init_state.contiguous()
    bsz, hv, dv, dk = s_c.shape
    hqk = q_c.shape[1]
    out = torch.empty_like(v_c)
    final_state = torch.empty_like(s_c)
    block_v = 8
    grid = (m1triton.cdiv(dv, block_v), bsz * hv)
    _gdn_ragged_k_last_kernel[grid](
        q_c,
        k_c,
        v_c,
        s_c,
        a_log,
        a,
        dt_bias,
        b,
        cu_seqlens,
        out,
        final_state,
        float(scale),
        q_c.stride(0),
        q_c.stride(1),
        k_c.stride(0),
        k_c.stride(1),
        v_c.stride(0),
        v_c.stride(1),
        s_c.stride(0),
        s_c.stride(1),
        s_c.stride(2),
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        out.stride(0),
        out.stride(1),
        final_state.stride(0),
        final_state.stride(1),
        final_state.stride(2),
        H_V=hv,
        REP_QK=hv // hqk,
        D_V=dv,
        D_K=dk,
        BLOCK_V=block_v,
        num_warps=4,
    )
    return out, final_state


def _run_gdn_batched(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    state: torch.Tensor,
    a_log: torch.Tensor,
    a: torch.Tensor,
    dt_bias: torch.Tensor,
    b: torch.Tensor,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    q_c = q if q.stride(-1) == 1 else q.contiguous()
    k_c = k if k.stride(-1) == 1 else k.contiguous()
    v_c = v if v.stride(-1) == 1 else v.contiguous()
    s_c = state if state.is_contiguous() else state.contiguous()
    bsz, seq_len, hqk, _ = q_c.shape
    _, hv, dv, dk = s_c.shape
    out = torch.empty_like(v_c)
    next_state = torch.empty_like(s_c)
    block_v = 8
    grid = (m1triton.cdiv(dv, block_v), bsz * hv)
    if seq_len == 1:
        _gdn_decode_k_last_kernel[grid](
            q_c,
            k_c,
            v_c,
            s_c,
            a_log,
            a,
            dt_bias,
            b,
            out,
            next_state,
            float(scale),
            q_c.stride(0),
            q_c.stride(2),
            k_c.stride(0),
            k_c.stride(2),
            v_c.stride(0),
            v_c.stride(2),
            s_c.stride(0),
            s_c.stride(1),
            s_c.stride(2),
            a.stride(0),
            a.stride(2),
            b.stride(0),
            b.stride(2),
            out.stride(0),
            out.stride(2),
            next_state.stride(0),
            next_state.stride(1),
            next_state.stride(2),
            H_V=hv,
            REP_QK=hv // hqk,
            D_V=dv,
            D_K=dk,
            BLOCK_V=block_v,
            num_warps=4,
        )
    else:
        _gdn_batched_k_last_kernel[grid](
            q_c,
            k_c,
            v_c,
            s_c,
            a_log,
            a,
            dt_bias,
            b,
            out,
            next_state,
            float(scale),
            seq_len,
            q_c.stride(0),
            q_c.stride(1),
            q_c.stride(2),
            k_c.stride(0),
            k_c.stride(1),
            k_c.stride(2),
            v_c.stride(0),
            v_c.stride(1),
            v_c.stride(2),
            a.stride(0),
            a.stride(1),
            a.stride(2),
            b.stride(0),
            b.stride(1),
            b.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            H_V=hv,
            REP_QK=hv // hqk,
            D_V=dv,
            D_K=dk,
            BLOCK_V=block_v,
            num_warps=4,
        )
    return out, next_state


def op_06_gdn_decode_k_last(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    state: torch.Tensor,
    a_log: torch.Tensor,
    a: torch.Tensor,
    dt_bias: torch.Tensor,
    b: torch.Tensor,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _run_gdn_batched(q, k, v, state, a_log, a, dt_bias, b, scale)


def op_07_gdn_mtp_k_last(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    state: torch.Tensor,
    a_log: torch.Tensor,
    a: torch.Tensor,
    dt_bias: torch.Tensor,
    b: torch.Tensor,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _run_gdn_batched(q, k, v, state, a_log, a, dt_bias, b, scale)


def op_12_mamba_ssu_decode(
    state: torch.Tensor,
    x: torch.Tensor,
    dt: torch.Tensor,
    a: torch.Tensor,
    b_ssm: torch.Tensor,
    c_ssm: torch.Tensor,
    d_skip: torch.Tensor,
    z: torch.Tensor,
    dt_bias: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    s_c = state if state.stride(-1) == 1 else state.contiguous()
    x_c = x if x.stride(-1) == 1 else x.contiguous()
    b_c = b_ssm if b_ssm.stride(-1) == 1 else b_ssm.contiguous()
    c_c = c_ssm if c_ssm.stride(-1) == 1 else c_ssm.contiguous()
    z_c = z if z.stride(-1) == 1 else z.contiguous()
    bsz, h, p_dim, n_dim = s_c.shape
    ngroups = b_c.shape[1]
    out = torch.empty_like(x_c)
    next_state = torch.empty_like(s_c)
    block_p = 16
    grid = (m1triton.cdiv(p_dim, block_p), bsz * h)
    _mamba_ssu_decode_kernel[grid](
        s_c,
        x_c,
        dt,
        a,
        b_c,
        c_c,
        d_skip,
        z_c,
        dt_bias,
        out,
        next_state,
        s_c.stride(0),
        s_c.stride(1),
        s_c.stride(2),
        x_c.stride(0),
        x_c.stride(1),
        dt.stride(0),
        dt.stride(1),
        b_c.stride(0),
        b_c.stride(1),
        c_c.stride(0),
        c_c.stride(1),
        z_c.stride(0),
        z_c.stride(1),
        out.stride(0),
        out.stride(1),
        next_state.stride(0),
        next_state.stride(1),
        next_state.stride(2),
        H=h,
        GROUP_REP=h // ngroups,
        P_DIM=p_dim,
        N_DIM=n_dim,
        BLOCK_P=block_p,
        num_warps=4,
    )
    return out, next_state


def op_13_fused_add_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    d = x.shape[-1]
    num_rows = x.numel() // d
    x_2d = x.view(num_rows, d)
    res_2d = residual.view(num_rows, d)
    out = torch.empty_like(x)
    res_out = torch.empty_like(residual)
    out_2d = out.view(num_rows, d)
    ro_2d = res_out.view(num_rows, d)
    if d <= 4096:
        block_d = max(16, _next_pow2(d))
        _fused_add_rmsnorm_single_kernel[(num_rows,)](
            x_2d,
            res_2d,
            weight,
            out_2d,
            ro_2d,
            d,
            1.0 / float(d),
            float(eps),
            x_2d.stride(0),
            res_2d.stride(0),
            out_2d.stride(0),
            ro_2d.stride(0),
            BLOCK_D=block_d,
            num_warps=8,
        )
    else:
        _fused_add_rmsnorm_chunked_kernel[(num_rows,)](
            x_2d,
            res_2d,
            weight,
            out_2d,
            ro_2d,
            d,
            1.0 / float(d),
            float(eps),
            x_2d.stride(0),
            res_2d.stride(0),
            out_2d.stride(0),
            ro_2d.stride(0),
            BLOCK_D=2048,
            num_warps=8,
        )
    return out, res_out


def op_14_partial_rope_neox(
    q: torch.Tensor,
    k: torch.Tensor,
    cos_cache: torch.Tensor,
    sin_cache: torch.Tensor,
    position_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    q_c = q if q.stride(-1) == 1 else q.contiguous()
    k_c = k if k.stride(-1) == 1 else k.contiguous()
    cc = cos_cache if cos_cache.stride(-1) == 1 else cos_cache.contiguous()
    sc = sin_cache if sin_cache.stride(-1) == 1 else sin_cache.contiguous()
    ntok, hq, d = q_c.shape
    hkv = k_c.shape[1]
    half_rot = cc.shape[1]
    q_out = torch.empty_like(q_c)
    k_out = torch.empty_like(k_c)
    if ntok == 0:
        return q_out, k_out
    if (
        q_c.is_contiguous()
        and k_c.is_contiguous()
        and cc.is_contiguous()
        and sc.is_contiguous()
        and position_ids.is_contiguous()
        and hkv > 0
        and half_rot > 0
        and hq % hkv == 0
        and d % half_rot == 0
    ):
        _partial_rope_neox_gqa_kernel[(hkv, ntok)](
            q_c,
            k_c,
            cc,
            sc,
            position_ids,
            q_out,
            k_out,
            H_Q=hq,
            H_KV=hkv,
            GROUP=hq // hkv,
            HEAD_DIM=d,
            HALF_ROT=half_rot,
            num_warps=1,
        )
        return q_out, k_out
    _partial_rope_neox_single_kernel[(ntok, hq)](
        q_c,
        cc,
        sc,
        position_ids,
        q_out,
        q_c.stride(0),
        q_c.stride(1),
        cc.stride(0),
        sc.stride(0),
        q_out.stride(0),
        q_out.stride(1),
        HEAD_DIM=d,
        HALF_ROT=half_rot,
        num_warps=1,
    )
    _partial_rope_neox_single_kernel[(ntok, hkv)](
        k_c,
        cc,
        sc,
        position_ids,
        k_out,
        k_c.stride(0),
        k_c.stride(1),
        cc.stride(0),
        sc.stride(0),
        k_out.stride(0),
        k_out.stride(1),
        HEAD_DIM=d,
        HALF_ROT=half_rot,
        num_warps=1,
    )
    return q_out, k_out
