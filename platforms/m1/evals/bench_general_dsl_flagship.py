"""Numerical examples of six explicit tile programs on Apple M1 Max."""

from __future__ import annotations

import argparse
import ast
import inspect
import json
import math
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

M1_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(M1_DIR / "dsl"), str(M1_DIR / "verification")]

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "template" / "verification"))
from tenon_artifacts import bind_dump
import m1triton
import m1triton.language as tl
import m1triton.tlx as tlx
from msl_honeycomb_check import verify_msl_safety


ALLOWED_TLX_HINTS = frozenset(
    {"tile_spec", "structure", "vec_width", "persistent_grid", "layout_hint"}
)


@m1triton.jit(fast_math=True)
def general_gemm_2d_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    NUM_SG: tl.constexpr = 4,
    SWIZZLE_W: tl.constexpr = 8,
    ALIGNED_MNK: tl.constexpr = 0,
):
    tlx.tile_spec(
        BLOCK_M,
        BLOCK_N,
        BLOCK_K,
        num_simdgroups=NUM_SG,
        double_buffer=False,
        split_k=1,
        swizzle_w=SWIZZLE_W,
    )

    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        k_idx = k + offs_k
        a_ptrs = a_ptr + offs_m[:, None] * stride_am + k_idx[None, :]
        b_ptrs = b_ptr + k_idx[:, None] * stride_bk + offs_n[None, :]
        if ALIGNED_MNK == 1:
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs)
        else:
            a_mask = (offs_m[:, None] < M) & (k_idx[None, :] < K)
            b_mask = (k_idx[:, None] < K) & (offs_n[None, :] < N)
            a = tl.load(a_ptrs, mask=a_mask, other=0.0)
            b = tl.load(b_ptrs, mask=b_mask, other=0.0)
        acc = tl.dot(a, b, acc=acc)

    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :]
    if ALIGNED_MNK == 1:
        tl.store(c_ptrs, acc)
    else:
        c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        tl.store(c_ptrs, acc, mask=c_mask)


@m1triton.jit(fast_math=True)
def general_fa2_gqa_causal_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    out_ptr,
    sm_scale,
    seq_q,
    seq_kv,
    stride_qb,
    stride_qh,
    stride_qm,
    stride_qd,
    stride_kb,
    stride_kh,
    stride_kn,
    stride_kd,
    stride_vb,
    stride_vh,
    stride_vn,
    stride_vd,
    stride_ob,
    stride_oh,
    stride_om,
    stride_od,
    H_Q: tl.constexpr,
    KV_GROUP: tl.constexpr,
    D_HEAD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_SG: tl.constexpr = 4,
):
    tlx.tile_spec(bm=BLOCK_M, bn=BLOCK_N, bk=D_HEAD, num_simdgroups=NUM_SG)
    tlx.structure("causal_mask")

    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H_Q
    hq = pid_bh % H_Q
    hkv = hq // KV_GROUP

    m_start = pid_m * BLOCK_M
    if m_start >= seq_q:
        return

    offs_m = m_start + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D_HEAD)
    mask_m = offs_m < seq_q

    q_base = q_ptr + b * stride_qb + hq * stride_qh
    q_tile = tl.load(
        q_base + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd,
        mask=mask_m[:, None],
        other=0.0,
    )

    m_i = tl.full((BLOCK_M,), -1.0e30, dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, D_HEAD), dtype=tl.float32)

    causal_shift = seq_kv - seq_q
    n_limit = tl.minimum(seq_kv, tl.maximum(0, m_start + BLOCK_M + causal_shift))

    k_base = k_ptr + b * stride_kb + hkv * stride_kh
    v_base = v_ptr + b * stride_vb + hkv * stride_vh

    for n0 in range(0, n_limit, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        mask_n = offs_n < seq_kv
        k_tile = tl.load(
            k_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd,
            mask=mask_n[:, None],
            other=0.0,
        )
        scores = tl.dot(q_tile, tl.trans(k_tile)) * sm_scale
        valid = mask_n[None, :] & (offs_n[None, :] <= (offs_m[:, None] + causal_shift))
        scores = tl.where(valid, scores, -1.0e30)

        m_ij = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.where(valid, tl.exp(scores - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_new

        v_tile = tl.load(
            v_base + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd,
            mask=mask_n[:, None],
            other=0.0,
        )
        acc = tl.dot(p.to(v_ptr.dtype), v_tile, acc=acc * alpha[:, None])

    inv_l = 1.0 / tl.maximum(l_i, 1.0e-30)
    out_tile = acc * inv_l[:, None]
    out_base = out_ptr + b * stride_ob + hq * stride_oh
    tl.store(
        out_base + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od,
        out_tile.to(out_ptr.dtype),
        mask=mask_m[:, None],
    )


@m1triton.jit(fast_math=True)
def general_moe_grouped_gemm_kernel(
    x_ptr,
    w_ptr,
    indptr_ptr,
    y_ptr,
    N,
    K,
    stride_xm,
    stride_xk,
    stride_we,
    stride_wn,
    stride_wk,
    stride_ym,
    stride_yn,
    E: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    NUM_SG: tl.constexpr = 4,
    GROUP_N: tl.constexpr = 2,
    CONTIGUOUS_K: tl.constexpr = 1,
):
    """Zero-host-sync flattened 1D ragged MoE Grouped GEMM in pure general Triton + TLE."""
    tlx.tile_spec(bm=BLOCK_M, bn=BLOCK_N, bk=BLOCK_K, num_simdgroups=NUM_SG)

    pid = tl.program_id(0)
    tiles_n = (N + BLOCK_N - 1) // BLOCK_N

    expert_id = -1
    seg_start = 0
    seg_len = 0
    seg_etiles = 1
    local_tile = 0
    tile_acc = 0
    s0 = tl.load(indptr_ptr)
    for e in tl.static_range(0, E):
        s1 = tl.load(indptr_ptr + e + 1)
        elen = s1 - s0
        etiles = (elen + BLOCK_M - 1) // BLOCK_M
        expert_tiles = etiles * tiles_n
        hit = (expert_id < 0) & (pid >= tile_acc) & (pid < tile_acc + expert_tiles)
        expert_id = tl.where(hit, e, expert_id)
        seg_start = tl.where(hit, s0, seg_start)
        seg_len = tl.where(hit, elen, seg_len)
        seg_etiles = tl.where(hit, etiles, seg_etiles)
        local_tile = tl.where(hit, pid - tile_acc, local_tile)
        tile_acc = tile_acc + expert_tiles
        s0 = s1

    if expert_id < 0:
        return

    group_size = seg_etiles * GROUP_N
    group_id = local_tile // group_size
    first_n = group_id * GROUP_N
    group_n = tl.minimum(tiles_n - first_n, GROUP_N)
    rem = local_tile - group_id * group_size
    local_pm = rem // group_n
    pid_n = first_n + (rem % group_n)

    m0 = local_pm * BLOCK_M
    offs_m = m0 + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < seg_len
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    w_base = w_ptr + expert_id * stride_we

    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < K
        if CONTIGUOUS_K == 1:
            a_tile = tl.load(
                x_ptr + (seg_start + offs_m[:, None]) * stride_xm + offs_k[None, :],
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            )
            b_tile = tl.load(
                w_base + offs_n[:, None] * stride_wn + offs_k[None, :],
                mask=mask_n[:, None] & mask_k[None, :],
                other=0.0,
            )
        else:
            a_tile = tl.load(
                x_ptr + (seg_start + offs_m[:, None]) * stride_xm + offs_k[None, :] * stride_xk,
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            )
            b_tile = tl.load(
                w_base + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
                mask=mask_n[:, None] & mask_k[None, :],
                other=0.0,
            )
        acc = tl.dot(a_tile, tl.trans(b_tile), acc=acc)

    tl.store(
        y_ptr + (seg_start + offs_m[:, None]) * stride_ym + offs_n[None, :] * stride_yn,
        acc.to(y_ptr.dtype),
        mask=mask_m[:, None] & mask_n[None, :],
    )


@m1triton.jit(fast_math=True)
def general_sparse_attn_swa_alibi_softcap_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    slopes_ptr,
    out_ptr,
    sm_scale,
    softcap,
    seq_len,
    window_left,
    stride_qb,
    stride_qh,
    stride_qm,
    stride_qd,
    stride_kb,
    stride_kh,
    stride_kn,
    stride_kd,
    stride_vb,
    stride_vh,
    stride_vn,
    stride_vd,
    stride_ob,
    stride_oh,
    stride_om,
    stride_od,
    H_Q: tl.constexpr,
    KV_GROUP: tl.constexpr,
    D_HEAD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_SG: tl.constexpr = 4,
):
    """Causal sliding-window attention with ALiBi and a logit soft cap."""
    tlx.tile_spec(bm=BLOCK_M, bn=BLOCK_N, bk=D_HEAD, num_simdgroups=NUM_SG)
    tlx.structure("causal_mask")

    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H_Q
    hq = pid_bh % H_Q
    hkv = hq // KV_GROUP

    m_start = pid_m * BLOCK_M
    if m_start >= seq_len:
        return

    offs_m = m_start + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D_HEAD)
    mask_m = offs_m < seq_len
    slope = tl.load(slopes_ptr + hq).to(tl.float32)

    q_tile = tl.load(
        q_ptr + b * stride_qb + hq * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd,
        mask=mask_m[:, None],
        other=0.0,
    )

    m_i = tl.full((BLOCK_M,), -1.0e30, dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, D_HEAD), dtype=tl.float32)

    n_lo = tl.maximum(0, m_start - window_left)
    n_lo = (n_lo // BLOCK_N) * BLOCK_N
    n_hi = tl.minimum(seq_len, m_start + BLOCK_M)

    k_base = k_ptr + b * stride_kb + hkv * stride_kh
    v_base = v_ptr + b * stride_vb + hkv * stride_vh

    for n0 in range(n_lo, n_hi, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        mask_n = offs_n < seq_len
        k_tile = tl.load(
            k_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd,
            mask=mask_n[:, None],
            other=0.0,
        )
        raw = tl.dot(q_tile, tl.trans(k_tile)) * sm_scale
        dist = (offs_n[None, :] - offs_m[:, None]).to(tl.float32)
        biased = raw + slope * dist
        scores = softcap * tl.math.tanh(biased / softcap)

        in_win = (
            mask_n[None, :]
            & (offs_n[None, :] <= offs_m[:, None])
            & ((offs_m[:, None] - offs_n[None, :]) <= window_left)
        )
        scores = tl.where(in_win, scores, -1.0e30)

        m_ij = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.where(in_win, tl.exp(scores - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_new

        v_tile = tl.load(
            v_base + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd,
            mask=mask_n[:, None],
            other=0.0,
        )
        acc = tl.dot(p.to(v_ptr.dtype), v_tile, acc=acc * alpha[:, None])

    inv_l = 1.0 / tl.maximum(l_i, 1.0e-30)
    out_tile = acc * inv_l[:, None]
    tl.store(
        out_ptr + b * stride_ob + hq * stride_oh + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od,
        out_tile.to(out_ptr.dtype),
        mask=mask_m[:, None],
    )


@m1triton.jit(fast_math=True)
def general_mhc_sinkhorn_4x4_kernel(
    logits_ptr,
    out_ptr,
    n_mats,
    ITERS: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Fused 4x4 Sinkhorn-Knopp doubly-stochastic projection (DeepSeek mHC) in 16 registers."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_mats
    base = offs.to(tl.int64) * 16

    a00 = tl.exp(tl.load(logits_ptr + base + 0, mask=mask, other=0.0))
    a01 = tl.exp(tl.load(logits_ptr + base + 1, mask=mask, other=0.0))
    a02 = tl.exp(tl.load(logits_ptr + base + 2, mask=mask, other=0.0))
    a03 = tl.exp(tl.load(logits_ptr + base + 3, mask=mask, other=0.0))
    a10 = tl.exp(tl.load(logits_ptr + base + 4, mask=mask, other=0.0))
    a11 = tl.exp(tl.load(logits_ptr + base + 5, mask=mask, other=0.0))
    a12 = tl.exp(tl.load(logits_ptr + base + 6, mask=mask, other=0.0))
    a13 = tl.exp(tl.load(logits_ptr + base + 7, mask=mask, other=0.0))
    a20 = tl.exp(tl.load(logits_ptr + base + 8, mask=mask, other=0.0))
    a21 = tl.exp(tl.load(logits_ptr + base + 9, mask=mask, other=0.0))
    a22 = tl.exp(tl.load(logits_ptr + base + 10, mask=mask, other=0.0))
    a23 = tl.exp(tl.load(logits_ptr + base + 11, mask=mask, other=0.0))
    a30 = tl.exp(tl.load(logits_ptr + base + 12, mask=mask, other=0.0))
    a31 = tl.exp(tl.load(logits_ptr + base + 13, mask=mask, other=0.0))
    a32 = tl.exp(tl.load(logits_ptr + base + 14, mask=mask, other=0.0))
    a33 = tl.exp(tl.load(logits_ptr + base + 15, mask=mask, other=0.0))

    for _ in range(0, ITERS):
        r0 = 1.0 / (a00 + a01 + a02 + a03 + EPS)
        a00 = a00 * r0
        a01 = a01 * r0
        a02 = a02 * r0
        a03 = a03 * r0
        r1 = 1.0 / (a10 + a11 + a12 + a13 + EPS)
        a10 = a10 * r1
        a11 = a11 * r1
        a12 = a12 * r1
        a13 = a13 * r1
        r2 = 1.0 / (a20 + a21 + a22 + a23 + EPS)
        a20 = a20 * r2
        a21 = a21 * r2
        a22 = a22 * r2
        a23 = a23 * r2
        r3 = 1.0 / (a30 + a31 + a32 + a33 + EPS)
        a30 = a30 * r3
        a31 = a31 * r3
        a32 = a32 * r3
        a33 = a33 * r3

        c0 = 1.0 / (a00 + a10 + a20 + a30 + EPS)
        a00 = a00 * c0
        a10 = a10 * c0
        a20 = a20 * c0
        a30 = a30 * c0
        c1 = 1.0 / (a01 + a11 + a21 + a31 + EPS)
        a01 = a01 * c1
        a11 = a11 * c1
        a21 = a21 * c1
        a31 = a31 * c1
        c2 = 1.0 / (a02 + a12 + a22 + a32 + EPS)
        a02 = a02 * c2
        a12 = a12 * c2
        a22 = a22 * c2
        a32 = a32 * c2
        c3 = 1.0 / (a03 + a13 + a23 + a33 + EPS)
        a03 = a03 * c3
        a13 = a13 * c3
        a23 = a23 * c3
        a33 = a33 * c3

    tl.store(out_ptr + base + 0, a00, mask=mask)
    tl.store(out_ptr + base + 1, a01, mask=mask)
    tl.store(out_ptr + base + 2, a02, mask=mask)
    tl.store(out_ptr + base + 3, a03, mask=mask)
    tl.store(out_ptr + base + 4, a10, mask=mask)
    tl.store(out_ptr + base + 5, a11, mask=mask)
    tl.store(out_ptr + base + 6, a12, mask=mask)
    tl.store(out_ptr + base + 7, a13, mask=mask)
    tl.store(out_ptr + base + 8, a20, mask=mask)
    tl.store(out_ptr + base + 9, a21, mask=mask)
    tl.store(out_ptr + base + 10, a22, mask=mask)
    tl.store(out_ptr + base + 11, a23, mask=mask)
    tl.store(out_ptr + base + 12, a30, mask=mask)
    tl.store(out_ptr + base + 13, a31, mask=mask)
    tl.store(out_ptr + base + 14, a32, mask=mask)
    tl.store(out_ptr + base + 15, a33, mask=mask)


@m1triton.jit(fast_math=True)
def general_conv2d_implicit_gemm_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    out_ptr,
    N_PIXELS,
    C_OUT: tl.constexpr,
    C_IN: tl.constexpr,
    H_IN: tl.constexpr,
    W_IN: tl.constexpr,
    H_OUT: tl.constexpr,
    W_OUT: tl.constexpr,
    K_H: tl.constexpr,
    K_W: tl.constexpr,
    S_H: tl.constexpr,
    S_W: tl.constexpr,
    P_H: tl.constexpr,
    P_W: tl.constexpr,
    D_H: tl.constexpr,
    D_W: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    NUM_SG: tl.constexpr = 4,
):
    """Pure general explicit implicit-GEMM 2D Convolution (NCHW, zero whole-kernel conv macro)."""
    tlx.tile_spec(bm=BLOCK_M, bn=BLOCK_N, bk=BLOCK_K, num_simdgroups=NUM_SG)

    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_co = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_p = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_co = offs_co < C_OUT
    mask_p = offs_p < N_PIXELS

    hw_out: tl.constexpr = H_OUT * W_OUT
    n_idx = offs_p // hw_out
    rem_p = offs_p - n_idx * hw_out
    ho = rem_p // W_OUT
    wo = rem_p - ho * W_OUT

    kk_spatial: tl.constexpr = K_H * K_W
    k_total: tl.constexpr = C_IN * kk_spatial
    hw_in: tl.constexpr = H_IN * W_IN
    chw_in: tl.constexpr = C_IN * hw_in

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k0 in range(0, k_total, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < k_total

        w_tile = tl.load(
            w_ptr + offs_co[:, None] * k_total + offs_k[None, :],
            mask=mask_co[:, None] & mask_k[None, :],
            other=0.0,
        )

        ci = offs_k // kk_spatial
        rem_k = offs_k - ci * kk_spatial
        kh = rem_k // K_W
        kw = rem_k - kh * K_W

        hi = ho[None, :] * S_H - P_H + kh[:, None] * D_H
        wi = wo[None, :] * S_W - P_W + kw[:, None] * D_W
        in_valid = (
            mask_k[:, None]
            & mask_p[None, :]
            & (hi >= 0)
            & (hi < H_IN)
            & (wi >= 0)
            & (wi < W_IN)
        )
        x_offs = (
            n_idx[None, :] * chw_in
            + ci[:, None] * hw_in
            + hi * W_IN
            + wi
        )
        x_tile = tl.load(x_ptr + x_offs, mask=in_valid, other=0.0)
        acc = tl.dot(w_tile, x_tile, acc=acc)

    if HAS_BIAS == 1:
        b_vec = tl.load(b_ptr + offs_co, mask=mask_co, other=0.0)
        acc = acc + b_vec[:, None]

    out_offs = (
        n_idx[None, :] * (C_OUT * hw_out)
        + offs_co[:, None] * hw_out
        + rem_p[None, :]
    )
    tl.store(out_ptr + out_offs, acc.to(out_ptr.dtype), mask=mask_co[:, None] & mask_p[None, :])


GENERAL_KERNELS = (
    general_gemm_2d_kernel,
    general_fa2_gqa_causal_kernel,
    general_moe_grouped_gemm_kernel,
    general_sparse_attn_swa_alibi_softcap_kernel,
    general_mhc_sinkhorn_4x4_kernel,
    general_conv2d_implicit_gemm_kernel,
)


def audit_zero_macros() -> list[str]:
    """Check the explicit kernels for tlx calls outside the hint allowlist."""
    violations: list[str] = []
    for jit_fn in GENERAL_KERNELS:
        src = inspect.getsource(jit_fn.fn)
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if isinstance(node.func.value, ast.Name) and node.func.value.id == "tlx":
                    if node.func.attr not in ALLOWED_TLX_HINTS:
                        violations.append(
                            f"{jit_fn.__name__}: forbidden whole-kernel macro tlx.{node.func.attr}"
                        )
    return violations


def _mhc_ref(x: torch.Tensor) -> torch.Tensor:
    p = torch.exp(x)
    for _ in range(20):
        p = p / (p.sum(dim=-1, keepdim=True) + 1e-6)
        p = p / (p.sum(dim=-2, keepdim=True) + 1e-6)
    return p


def _randn(generator, *shape):
    return torch.randn(shape, dtype=torch.float32, generator=generator).to("mps")


def gemm(generator):
    m = n = k = 4096
    a = _randn(generator, m, k)
    b = _randn(generator, k, n)
    out = torch.empty((m, n), device="mps", dtype=torch.float32)
    bm, bn, bk = 64, 64, 16
    grid = (m1triton.cdiv(m, bm), m1triton.cdiv(n, bn), 1)
    ck = general_gemm_2d_kernel[grid](
        a, b, out, m, n, k, *a.stride(), *b.stride(), *out.stride(),
        BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, NUM_SG=4, SWIZZLE_W=8,
        ALIGNED_MNK=int(m % bm == 0 and n % bn == 0 and k % bk == 0), wait=True,
    )
    return ck, out, a @ b, 1e-2, 1e-3


def gqa(generator):
    batch, hq, hkv, length, d = 4, 16, 4, 1024, 64
    q = _randn(generator, batch, hq, length, d)
    k = _randn(generator, batch, hkv, length, d)
    v = _randn(generator, batch, hkv, length, d)
    out = torch.empty_like(q)
    scale = 1.0 / math.sqrt(d)
    group = hq // hkv
    bm, bn, nsg = 64, 32, 4
    grid = (m1triton.cdiv(length, bm), batch * hq)
    ck = general_fa2_gqa_causal_kernel[grid](
        q, k, v, out, scale, length, length,
        *q.stride(), *k.stride(), *v.stride(), *out.stride(),
        H_Q=hq, KV_GROUP=group, D_HEAD=d, BLOCK_M=bm, BLOCK_N=bn,
        NUM_SG=nsg, num_warps=nsg, wait=True,
    )
    # Evaluate one batch at a time to bound the size of the dense score matrix.
    pos = torch.arange(length, device="mps")
    future = pos[:, None] < pos[None, :]
    ref = []
    for qi, ki, vi in zip(q, k, v):
        scores = (qi @ ki.repeat_interleave(group, dim=0).transpose(-1, -2)) * scale
        probs = scores.masked_fill(future, -torch.inf).softmax(dim=-1)
        ref.append(probs @ vi.repeat_interleave(group, dim=0))
    return ck, out, torch.stack(ref), 1e-3, 1e-3


def moe(generator):
    experts, tokens, k, n = 8, 2048, 1024, 2048
    x = _randn(generator, tokens, k)
    w = _randn(generator, experts, n, k)
    # A synthetic ragged partition, independent of the original routing driver.
    cuts = torch.randperm(tokens - 1, generator=generator)[:experts - 1] + 1
    boundaries = [0, *sorted(cuts.tolist()), tokens]
    offsets = torch.tensor(boundaries, dtype=torch.int32, device="mps")
    out = torch.empty((tokens, n), dtype=torch.float32, device="mps")
    bm, bn, bk, nsg = 32, 64, 16, 4
    grid = ((m1triton.cdiv(tokens, bm) + experts) * m1triton.cdiv(n, bn),)
    ck = general_moe_grouped_gemm_kernel[grid](
        x, w, offsets, out, n, k, *x.stride(), *w.stride(), *out.stride(),
        E=experts, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, NUM_SG=nsg,
        GROUP_N=16, CONTIGUOUS_K=1, num_warps=nsg, wait=True,
    )
    segments = zip(boundaries, boundaries[1:])
    ref = torch.cat([x[lo:hi] @ w[e].T for e, (lo, hi) in enumerate(segments)])
    return ck, out, ref, 5e-3, 1e-3


def sparse(generator):
    batch, heads, length, d = 2, 8, 1024, 64
    q, k, v = (_randn(generator, batch, heads, length, d) for _ in range(3))
    slopes = torch.tensor([2.0 ** (-i - 1) for i in range(heads)],
                          dtype=torch.float32, device="mps")
    scale, cap, left = 1.0 / math.sqrt(d), 50.0, 128
    out = torch.empty_like(q)
    bm, bn, nsg = 16, 32, 2
    grid = (m1triton.cdiv(length, bm), batch * heads)
    ck = general_sparse_attn_swa_alibi_softcap_kernel[grid](
        q, k, v, slopes, out, scale, cap, length, left,
        *q.stride(), *k.stride(), *v.stride(), *out.stride(),
        H_Q=heads, KV_GROUP=1, D_HEAD=d, BLOCK_M=bm, BLOCK_N=bn,
        NUM_SG=nsg, num_warps=nsg, wait=True,
    )
    pos = torch.arange(length, device="mps", dtype=torch.float32)
    distance = pos[None, :] - pos[:, None]
    scores = (q @ k.transpose(-1, -2)) * scale + slopes[None, :, None, None] * distance
    scores = cap * torch.tanh(scores / cap)
    valid = (distance <= 0) & (distance >= -left)
    ref = scores.masked_fill(~valid, -torch.inf).softmax(dim=-1) @ v
    return ck, out, ref, 1e-3, 1e-3


def mhc(generator):
    count, block = 262144, 256
    logits = _randn(generator, count, 4, 4) * 0.5
    out = torch.empty_like(logits)
    grid = (m1triton.cdiv(count, block),)
    ck = general_mhc_sinkhorn_4x4_kernel[grid](
        logits, out, count, ITERS=20, EPS=1e-6, BLOCK=block, wait=True,
    )
    return ck, out, _mhc_ref(logits), 1e-4, 1e-4


def conv2d(generator):
    # A smaller batch keeps the standalone numerical example light.
    batch, cin, cout, size = 4, 3, 96, 224
    x = _randn(generator, batch, cin, size, size)
    w = _randn(generator, cout, cin, 11, 11)
    bias = _randn(generator, cout)
    ref = F.conv2d(x, w, bias, stride=4, padding=2)
    ho, wo = ref.shape[-2:]
    out = torch.empty(ref.shape, dtype=x.dtype, device=x.device)
    pixels = batch * ho * wo
    bm, bn, bk, nsg = 96, 64, 16, 12
    grid = (m1triton.cdiv(cout, bm), m1triton.cdiv(pixels, bn))
    ck = general_conv2d_implicit_gemm_kernel[grid](
        x, w, bias, out, pixels,
        C_OUT=cout, C_IN=cin, H_IN=size, W_IN=size, H_OUT=ho, W_OUT=wo,
        K_H=11, K_W=11, S_H=4, S_W=4, P_H=2, P_W=2, D_H=1, D_W=1,
        HAS_BIAS=1, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, NUM_SG=nsg,
        num_warps=nsg, wait=True,
    )
    return ck, out, ref, 5e-3, 1e-3


EXAMPLES = {fn.__name__: fn for fn in (gemm, gqa, moe, sparse, mhc, conv2d)}


def dump_kernel(directory: Path, ck: m1triton.CompiledKernel) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, text in (
        ("pre.mlir", ck.pre_ir),
        ("post.mlir", ck.post_ir),
        ("kernel.metal", ck.msl_source),
        ("telemetry.json", ck.telemetry_json),
    ):
        if not text:
            raise RuntimeError(f"The JIT did not supply {name}")
        (directory / name).write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=[*EXAMPLES, "all"], default="gemm", nargs="?")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dump-dir", type=Path, help="Write the JIT artifacts under DIR/<case>/")
    args = parser.parse_args()
    if not torch.backends.mps.is_available():
        parser.error("PyTorch must have access to a Metal device through MPS")
    errors = audit_zero_macros()
    if errors:
        raise RuntimeError("\n".join(errors))
    for name in (EXAMPLES if args.case == "all" else [args.case]):
        m1triton.runtime.reset_dispatch_count()
        generator = torch.Generator(device="cpu").manual_seed(args.seed)
        with torch.no_grad():
            ck, out, reference, atol, rtol = EXAMPLES[name](generator)
        if args.dump_dir is not None:
            dump_kernel(args.dump_dir / name, ck)
            bind_dump(args.dump_dir / name, "m1", name, ck.entry_name, seed=args.seed)
        dispatches = m1triton.runtime.get_dispatch_count()
        if dispatches < 1:
            raise RuntimeError(f"No Metal dispatch recorded for {name}")
        report = verify_msl_safety(ck.msl_source, expected_entry=ck.entry_name)
        if not report.ok:
            raise RuntimeError(f"MSL checks failed for {name}: {report.errors or report.unmodeled}")
        actual, expected = out.cpu(), reference.cpu()
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
        print(json.dumps({
            "case": name,
            "seed": args.seed,
            "shape": list(actual.shape),
            "backend": ck.telemetry.get("backend_path"),
            "dispatches": dispatches,
            "max_abs_error": (actual - expected).abs().max().item(),
        }))


if __name__ == "__main__":
    main()
