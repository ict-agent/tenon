"""Compare explicit Tenon kernels with PyTorch references on AMD Instinct MI300X."""

from __future__ import annotations

import argparse
import ast
import inspect
import json
import math
from pathlib import Path
import shutil
import sys

import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

AMD_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(AMD_ROOT / "dsl"), str(AMD_ROOT / "verification")]

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "template" / "verification"))
from tenon_artifacts import bind_dump
import amd_triton
import amd_triton.language as tl
import amd_triton.runtime as amd_rt
import amd_triton.tlx as tlx
from hip_honeycomb_check import check_hip_and_asm


ALLOWED_TLX_HINTS = frozenset(
    {"tile_spec", "structure", "vec_width", "persistent_grid", "layout_hint"}
)

ALLOC_VIEW_OPS = frozenset(
    {
        "aten.empty.memory_format",
        "aten.empty_strided.default",
        "aten.empty_like.default",
        "aten.zeros.default",
        "aten.zeros_like.default",
        "aten.ones.default",
        "aten.ones_like.default",
        "aten.full.default",
        "aten.full_like.default",
        "aten.empty.out",
        "aten.view.default",
        "aten._unsafe_view.default",
        "aten.reshape.default",
        "aten.as_strided.default",
        "aten.permute.default",
        "aten.transpose.int",
        "aten.t.default",
        "aten.contiguous.default",
        "aten.slice.Tensor",
        "aten.select.int",
        "aten.unsqueeze.default",
        "aten.squeeze.dim",
        "aten.squeeze.dims",
        "aten.squeeze.default",
        "aten.expand.default",
        "aten.detach.default",
        "aten.alias.default",
        "aten.copy_.default",
        "aten.fill_.Scalar",
        "aten.zero_.default",
    }
)


class TorchComputeGuard(TorchDispatchMode):
    def __init__(self) -> None:
        super().__init__()
        self.forbidden_ops: list[str] = []
        self.cpu_fallbacks: list[str] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        op_name = str(func)
        if op_name not in ALLOC_VIEW_OPS and not op_name.startswith("aten.is_"):
            self.forbidden_ops.append(op_name)
        for a in args:
            if isinstance(a, torch.Tensor) and a.device.type != "cuda":
                self.cpu_fallbacks.append(f"{op_name}(arg:{a.device})")
        out = func(*args, **kwargs)
        if isinstance(out, torch.Tensor) and out.device.type != "cuda":
            self.cpu_fallbacks.append(f"{op_name}(out:{out.device})")
        return out


@amd_triton.jit(fast_math=True, target="gfx942")
def general_gemm_2d_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bn,
    stride_bk,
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
        double_buffer=True,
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
        a_ptrs = a_ptr + offs_m[:, None] * stride_am + k_idx[None, :] * stride_ak
        b_ptrs = b_ptr + offs_n[:, None] * stride_bn + k_idx[None, :] * stride_bk
        if ALIGNED_MNK == 1:
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs)
        else:
            a_mask = (offs_m[:, None] < M) & (k_idx[None, :] < K)
            b_mask = (offs_n[:, None] < N) & (k_idx[None, :] < K)
            a = tl.load(a_ptrs, mask=a_mask, other=0.0)
            b = tl.load(b_ptrs, mask=b_mask, other=0.0)
        acc = tl.dot(a, tl.trans(b), acc=acc)

    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    if ALIGNED_MNK == 1:
        tl.store(c_ptrs, acc.to(c_ptr.dtype))
    else:
        c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        tl.store(c_ptrs, acc.to(c_ptr.dtype), mask=c_mask)


@amd_triton.jit(fast_math=True, target="gfx942")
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


@amd_triton.jit(fast_math=True, target="gfx942")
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
    """Zero-host-sync flattened 1D ragged MoE Grouped GEMM in pure general Triton + TLX."""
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


@amd_triton.jit(fast_math=True, target="gfx942")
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
    """Sliding window + ALiBi + Softcap attention in pure general Triton + TLX."""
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


@amd_triton.jit(fast_math=True, target="gfx942")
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


@amd_triton.jit(fast_math=True, target="gfx942")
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
    """Pure general explicit implicit-GEMM 2D Convolution (NHWC-friendly, zero whole-kernel macro)."""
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
        b_vec = tl.load(b_ptr + offs_co, mask=mask_co, other=0.0).to(tl.float32)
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


def gemm(dev, seed, dump_dir, check_asm):
    M = N = K = 4096
    bm, bn, bk = 128, 128, 32

    def make_inputs(seed):
        torch.manual_seed(seed)
        a = torch.randn((M, K), device=dev, dtype=torch.float16) * 0.25
        b = torch.randn((N, K), device=dev, dtype=torch.float16) * 0.25
        return (a, b)

    def reference(a, b):
        return torch.matmul(a.float(), b.float().t()).half()

    def launch(a, b):
        out = torch.empty((M, N), device=dev, dtype=torch.float16)
        grid = (amd_triton.cdiv(M, bm), amd_triton.cdiv(N, bn))
        ck = general_gemm_2d_kernel[grid](
            a, b, out, M, N, K, *a.stride(), *b.stride(), *out.stride(),
            BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, ALIGNED_MNK=1, dump_ir=True,
        )
        return out, ck

    return _check_case(seed, dump_dir, check_asm, make_inputs, reference, launch, atol=5e-2, rtol=1e-2)


def attention(dev, seed, dump_dir, check_asm):
    B, Hq, Hkv, L, D, bm, bn = 4, 32, 8, 2048, 128, 32, 64
    sc = 1.0 / math.sqrt(D)

    def make_inputs(seed):
        torch.manual_seed(seed)
        q = torch.randn((B, Hq, L, D), device=dev, dtype=torch.float16) * 0.35
        k = torch.randn((B, Hkv, L, D), device=dev, dtype=torch.float16) * 0.35
        v = torch.randn((B, Hkv, L, D), device=dev, dtype=torch.float16) * 0.35
        return (q, k, v)

    def reference(q, k, v):
        kr = k.repeat_interleave(Hq // Hkv, dim=1)
        vr = v.repeat_interleave(Hq // Hkv, dim=1)
        return F.scaled_dot_product_attention(q.float(), kr.float(), vr.float(), is_causal=True).half()

    def launch(q, k, v):
        out = torch.empty_like(q)
        grid = (amd_triton.cdiv(L, bm), B * Hq)
        ck = general_fa2_gqa_causal_kernel[grid](
            q, k, v, out, sc, L, L, *q.stride(), *k.stride(), *v.stride(), *out.stride(),
            H_Q=Hq, KV_GROUP=Hq // Hkv, D_HEAD=D, BLOCK_M=bm, BLOCK_N=bn, dump_ir=True,
        )
        return out, ck

    return _check_case(seed, dump_dir, check_asm, make_inputs, reference, launch, atol=2e-2, rtol=1e-2)


def moe(dev, seed, dump_dir, check_asm):
    E, counts, N, K, bm, bn, bk = 8, [512, 768, 384, 640, 256, 896, 512, 640], 2048, 1024, 64, 128, 32
    tot = sum(counts)
    offs_py = [0]
    for c in counts:
        offs_py.append(offs_py[-1] + c)

    def make_inputs(seed):
        torch.manual_seed(seed)
        a = torch.randn((tot, K), device=dev, dtype=torch.float16) * 0.25
        w = torch.randn((E, N, K), device=dev, dtype=torch.float16) * 0.25
        offs = torch.tensor(offs_py, device=dev, dtype=torch.int32)
        return (a, w, offs)

    def reference(a, w, offs):
        ol = offs.tolist()
        parts = [torch.matmul(a[ol[e]:ol[e+1]].float(), w[e].float().t()) for e in range(E)]
        return torch.cat(parts, dim=0).half()

    def launch(a, w, offs):
        out = torch.empty((tot, N), device=dev, dtype=torch.float16)
        max_m = amd_triton.cdiv(tot, bm) + E
        grid = (max_m * amd_triton.cdiv(N, bn),)
        ck = general_moe_grouped_gemm_kernel[grid](
            a, w, offs, out, N, K, *a.stride(), *w.stride(), *out.stride(),
            E=E, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, dump_ir=True,
        )
        return out, ck

    return _check_case(seed, dump_dir, check_asm, make_inputs, reference, launch, atol=5e-2, rtol=1e-2)


def sparse(dev, seed, dump_dir, check_asm):
    B, H, L, D, W, bm, bn = 4, 16, 2048, 128, 256, 32, 64
    sc = 1.0 / math.sqrt(D)
    idx_q = torch.arange(L, device=dev)[:, None]
    idx_k = torch.arange(L, device=dev)[None, :]
    in_w = (idx_k <= idx_q) & ((idx_q - idx_k) <= W)

    def make_inputs(seed):
        torch.manual_seed(seed)
        q = torch.randn((B, H, L, D), device=dev, dtype=torch.float16) * 0.35
        k = torch.randn((B, H, L, D), device=dev, dtype=torch.float16) * 0.35
        v = torch.randn((B, H, L, D), device=dev, dtype=torch.float16) * 0.35
        sl = (2.0 ** (-8.0 * torch.arange(1, H + 1, device=dev, dtype=torch.float32) / H))
        return (q, k, v, sl)

    def reference(q, k, v, sl):
        dist = (idx_k - idx_q).float()[None, None, :, :]
        s = torch.matmul(q.float(), k.float().transpose(-2, -1)) * sc + sl.view(1, H, 1, 1) * dist
        s = 50.0 * torch.tanh(s / 50.0)
        s = torch.where(in_w[None, None, :, :], s, torch.tensor(float("-inf"), device=dev))
        return torch.matmul(torch.softmax(s, dim=-1), v.float()).half()

    def launch(q, k, v, sl):
        out = torch.empty_like(q)
        grid = (amd_triton.cdiv(L, bm), B * H)
        ck = general_sparse_attn_swa_alibi_softcap_kernel[grid](
            q, k, v, sl, out, sc, 50.0, L, W, *q.stride(), *k.stride(), *v.stride(), *out.stride(),
            H_Q=H, KV_GROUP=1, D_HEAD=D, BLOCK_M=bm, BLOCK_N=bn, dump_ir=True,
        )
        return out, ck

    return _check_case(seed, dump_dir, check_asm, make_inputs, reference, launch, atol=2e-2, rtol=1e-2)


def mhc(dev, seed, dump_dir, check_asm):
    N, blk = 65536, 128

    def make_inputs(seed):
        torch.manual_seed(seed)
        return (torch.randn((N, 4, 4), device=dev, dtype=torch.float32) * 1.2,)

    def reference(x):
        p = torch.exp(x)
        for _ in range(20):
            p = p / (p.sum(dim=-1, keepdim=True) + 1e-6)
            p = p / (p.sum(dim=-2, keepdim=True) + 1e-6)
        return p

    def launch(x):
        out = torch.empty_like(x)
        grid = (amd_triton.cdiv(N, blk),)
        ck = general_mhc_sinkhorn_4x4_kernel[grid](x, out, N, ITERS=20, EPS=1e-6, BLOCK=blk, dump_ir=True)
        return out, ck

    return _check_case(seed, dump_dir, check_asm, make_inputs, reference, launch, atol=1e-4, rtol=1e-4)


def conv2d(dev, seed, dump_dir, check_asm):
    N, Ci, Co, H, W, bm, bn, bk = 16, 128, 128, 56, 56, 128, 128, 32
    npix = N * H * W

    def make_inputs(seed):
        torch.manual_seed(seed)
        x = torch.randn((N, Ci, H, W), device=dev, dtype=torch.float16) * 0.25
        w = torch.randn((Co, Ci, 3, 3), device=dev, dtype=torch.float16) * 0.25
        b = torch.randn((Co,), device=dev, dtype=torch.float16) * 0.1
        return (x, w, b)

    def reference(x, w, b):
        return F.conv2d(x.float(), w.float(), bias=b.float(), stride=1, padding=1).half()

    def launch(x, w, b):
        out = torch.empty((N, Co, H, W), device=dev, dtype=torch.float16)
        grid = (amd_triton.cdiv(Co, bm), amd_triton.cdiv(npix, bn))
        ck = general_conv2d_implicit_gemm_kernel[grid](
            x, w, b, out, npix,
            C_OUT=Co, C_IN=Ci, H_IN=H, W_IN=W, H_OUT=H, W_OUT=W,
            K_H=3, K_W=3, S_H=1, S_W=1, P_H=1, P_W=1, D_H=1, D_W=1,
            HAS_BIAS=1, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, dump_ir=True,
        )
        return out, ck

    return _check_case(seed, dump_dir, check_asm, make_inputs, reference, launch, atol=5e-2, rtol=1e-2)


def _dump_kernel(directory, ck):
    directory.mkdir(parents=True, exist_ok=True)
    for name, content in (
        ("pre.mlir", ck.pre_ir),
        ("post.mlir", ck.post_ir),
        ("kernel.hip", ck.hip_source),
        ("telemetry.json", ck.telemetry_json),
    ):
        if not content:
            raise RuntimeError(f"Missing JIT artifact {name}")
        (directory / name).write_text(content, encoding="utf-8")
    # This is the HSACO loaded by the HIP runtime, including on a cache hit.
    shutil.copyfile(ck.stats["hsaco_path"], directory / "kernel.hsaco")


def _inspect_assembly(directory, ck):
    # Recompile the emitted HIP separately. Keep the two binaries distinct.
    offline = amd_rt.compile_hip_offline(
        ck.hip_source, ck.launch_spec.kernel_name, arch=ck.target_arch,
        fast_math=True, out_dir=directory / "offline",
    )
    if not offline.ok:
        raise RuntimeError(offline.error)
    (directory / "offline" / "emitted.s").write_text(offline.asm_text, encoding="utf-8")
    shutil.copyfile(offline.hsaco_path, directory / "offline" / "emitted.hsaco")
    report = check_hip_and_asm(
        ck.hip_source, offline.asm_text, arch=ck.target_arch,
        dynamic_lds_bytes=ck.dynamic_lds_bytes, expected_entry=ck.launch_spec.kernel_name,
    )
    (directory / "offline" / "resources.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def _check_case(seed, dump_dir, check_asm, make_inputs, reference, launch, *, atol, rtol):
    inputs = make_inputs(seed)
    with torch.no_grad():
        expected = reference(*inputs)
    torch.cuda.synchronize()
    amd_rt.reset_dispatch_count()
    with torch.no_grad(), TorchComputeGuard() as guard:
        actual, ck = launch(*inputs)
    torch.cuda.synchronize()
    dispatches = amd_rt.get_dispatch_count()
    if ck.target_arch != "gfx942" or dispatches < 1:
        raise RuntimeError(f"Expected a native gfx942 dispatch, got {ck.target_arch}, {dispatches}")
    if guard.forbidden_ops or guard.cpu_fallbacks:
        raise RuntimeError(f"Unexpected tensor operations: {guard.forbidden_ops}, {guard.cpu_fallbacks}")
    if dump_dir is not None:
        _dump_kernel(dump_dir, ck)
        report = _inspect_assembly(dump_dir, ck) if check_asm else None
        bind_dump(dump_dir, "amd", dump_dir.name, ck.launch_spec.kernel_name, seed=seed,
                  assembly=check_asm, dynamic_lds_bytes=ck.dynamic_lds_bytes)
        if report is not None and not report["ok"]:
            raise RuntimeError(f"Assembly check incomplete: {report['violations'] or report['unmodeled']}")
    if not torch.isfinite(actual).all():
        raise RuntimeError("Kernel output contains nonfinite values")
    torch.testing.assert_close(actual.float(), expected.float(), atol=atol, rtol=rtol)
    return {
        "arch": ck.target_arch,
        "backend": ck.launch_spec.backend_path,
        "dispatches": dispatches,
        "output_shape": list(actual.shape),
        "dtype": str(actual.dtype),
        "max_abs_error": (actual.float() - expected.float()).abs().max().item(),
    }


CASES = {fn.__name__: fn for fn in (gemm, attention, moe, sparse, mhc, conv2d)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=[*CASES, "all"], nargs="?", default="gemm")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dump-dir", type=Path, help="Write launch artifacts under DIR/<case>/")
    parser.add_argument("--check-asm", action="store_true",
                        help="Also compile a separate assembly listing and inspect its resources")
    args = parser.parse_args()
    if args.check_asm and args.dump_dir is None:
        parser.error("--check-asm requires --dump-dir")
    if not torch.version.hip or not torch.cuda.is_available():
        parser.error("This driver requires ROCm PyTorch on an AMD Instinct MI300X")
    props = torch.cuda.get_device_properties(0)
    arch = str(getattr(props, "gcnArchName", "")).split(":")[0]
    if arch != "gfx942" or ("MI300X" not in props.name.upper() and props.multi_processor_count != 304):
        parser.error(f"Expected MI300X (gfx942) as visible device 0, found {props.name} ({arch})")
    violations = audit_zero_macros()
    if violations:
        raise RuntimeError("\n".join(violations))
    for case in (CASES if args.case == "all" else [args.case]):
        directory = args.dump_dir / case if args.dump_dir is not None else None
        result = CASES[case](torch.device("cuda:0"), args.seed, directory, args.check_asm)
        print(json.dumps({"case": case, "seed": args.seed, **result}), flush=True)


if __name__ == "__main__":
    main()
