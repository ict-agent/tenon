"""Flagship 04: Pure general-purpose Triton SparseAttention kernels for Ascend 950DT.

Composable 3-in-1 (Sliding Window + ALiBi + Logit Softcap) and CSR Block-Sparse
attention written purely in standard Triton (zero target-specific intrinsics).
`Ascend950SemanticLiftPass` structurally lifts the softcap/ALiBi score modification,
sliding-window bounds, CSR indirect traversal, and online softmax directly from SSA IR
into the Proof-7 NZ(16) hybrid ring planner.
"""

from __future__ import annotations

import math
from typing import Any

import ascend950triton as a950
import ascend950triton.language as tl
from ascend950triton import jit


@jit
def sparse_attention_3in1_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    O_ptr,
    AlibiSlopes_ptr,
    S_LEN,
    H_Q,
    stride_b,
    stride_h,
    stride_m,
    scale,
    BM: tl.constexpr,
    BN: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    WINDOW_SIZE: tl.constexpr,
    SOFTCAP: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    batch = pid_bh // H_Q
    head = pid_bh % H_Q

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    offs_d = tl.arange(0, HEAD_DIM)

    bh_off = batch * stride_b + head * stride_h
    q = tl.load(Q_ptr + bh_off + offs_m[:, None] * stride_m + offs_d[None, :], mask=(offs_m[:, None] < S_LEN), other=0.0)
    alibi_slope = tl.load(AlibiSlopes_ptr + head).to(tl.float32)

    m_i = tl.full((BM,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((BM,), dtype=tl.float32)
    acc = tl.zeros((BM, HEAD_DIM), dtype=tl.float32)

    num_kv_blocks = tl.cdiv(S_LEN, BN)
    k_lo = max(0, (pid_m * BM - WINDOW_SIZE + 1) // BN)
    k_hi = min(pid_m + 1, num_kv_blocks)

    for kb in range(k_lo, k_hi):
        col_offs = kb * BN + offs_n
        kv_mask = col_offs[:, None] < S_LEN
        k_tile = tl.load(K_ptr + bh_off + col_offs[:, None] * stride_m + offs_d[None, :], mask=kv_mask, other=0.0)
        v_tile = tl.load(V_ptr + bh_off + col_offs[:, None] * stride_m + offs_d[None, :], mask=kv_mask, other=0.0)

        qk = tl.dot(q, k_tile.T) * scale
        dist = (offs_m[:, None] - col_offs[None, :]).to(tl.float32)
        qk = SOFTCAP * tl.tanh(qk / SOFTCAP) - alibi_slope * tl.abs(dist)
        win_mask = (
            (col_offs[None, :] < S_LEN)
            & (offs_m[:, None] >= col_offs[None, :])
            & ((offs_m[:, None] - col_offs[None, :]) < WINDOW_SIZE)
        )
        qk = tl.where(win_mask, qk, -float("inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.exp(qk - m_ij[:, None])
        alpha = tl.exp(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = tl.dot(p.to(q.dtype), v_tile, acc=acc * alpha[:, None])
        m_i = m_ij

    tl.store(
        O_ptr + bh_off + offs_m[:, None] * stride_m + offs_d[None, :],
        acc / (l_i[:, None] + 1e-6),
        mask=(offs_m[:, None] < S_LEN),
    )


@jit
def sparse_attention_csr_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    O_ptr,
    RowPtr_ptr,
    ColIdx_ptr,
    S_LEN,
    H_Q,
    stride_b,
    stride_h,
    stride_m,
    scale,
    BM: tl.constexpr,
    BN: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    MAX_KEEP: tl.constexpr = 0,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    batch = pid_bh // H_Q
    head = pid_bh % H_Q

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    offs_d = tl.arange(0, HEAD_DIM)

    bh_off = batch * stride_b + head * stride_h
    q = tl.load(Q_ptr + bh_off + offs_m[:, None] * stride_m + offs_d[None, :], mask=(offs_m[:, None] < S_LEN), other=0.0)

    m_i = tl.full((BM,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((BM,), dtype=tl.float32)
    acc = tl.zeros((BM, HEAD_DIM), dtype=tl.float32)

    blk_start = tl.load(RowPtr_ptr + pid_m)
    blk_end = tl.load(RowPtr_ptr + pid_m + 1)

    for b_idx in range(blk_start, blk_end):
        kv_blk = tl.load(ColIdx_ptr + b_idx)
        col_offs = kv_blk * BN + offs_n
        kv_mask = col_offs[:, None] < S_LEN
        k_tile = tl.load(K_ptr + bh_off + col_offs[:, None] * stride_m + offs_d[None, :], mask=kv_mask, other=0.0)
        v_tile = tl.load(V_ptr + bh_off + col_offs[:, None] * stride_m + offs_d[None, :], mask=kv_mask, other=0.0)

        qk = tl.dot(q, k_tile.T) * scale
        qk = tl.where(col_offs[None, :] < S_LEN, qk, -float("inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.exp(qk - m_ij[:, None])
        alpha = tl.exp(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = tl.dot(p.to(q.dtype), v_tile, acc=acc * alpha[:, None])
        m_i = m_ij

    tl.store(
        O_ptr + bh_off + offs_m[:, None] * stride_m + offs_d[None, :],
        acc / (l_i[:, None] + 1e-6),
        mask=(offs_m[:, None] < S_LEN),
    )


def sparse_attention_3in1(
    q: Any,
    k: Any,
    v: Any,
    alibi_slopes: Any,
    *,
    window_size: int = 256,
    softcap: float = 50.0,
    scale: float | None = None,
    bm: int = 64,
    bn: int = 64,
) -> Any:
    import torch

    b, h_q, s_len, d = q.shape
    sm_scale = (1.0 / math.sqrt(d)) if scale is None else float(scale)
    out = torch.empty_like(q)
    grid = (a950.cdiv(s_len, bm), b * h_q)
    sparse_attention_3in1_kernel[grid](
        q, k, v, out, alibi_slopes, s_len, h_q, q.stride(0), q.stride(1), q.stride(2),
        sm_scale, BM=bm, BN=bn, HEAD_DIM=d, WINDOW_SIZE=window_size, SOFTCAP=softcap,
    )
    return out


def sparse_attention_csr(
    q: Any,
    k: Any,
    v: Any,
    row_ptr: Any,
    col_idx: Any,
    *,
    scale: float | None = None,
    bm: int = 64,
    bn: int = 64,
) -> Any:
    import torch

    b, h_q, s_len, d = q.shape
    sm_scale = (1.0 / math.sqrt(d)) if scale is None else float(scale)
    out = torch.empty_like(q)
    grid = (a950.cdiv(s_len, bm), b * h_q)
    max_keep = int(col_idx.shape[-1]) if getattr(col_idx, "ndim", 1) >= 2 else 0
    sparse_attention_csr_kernel[grid](
        q, k, v, out, row_ptr, col_idx, s_len, h_q, q.stride(0), q.stride(1), q.stride(2),
        sm_scale, BM=bm, BN=bn, HEAD_DIM=d, MAX_KEEP=max_keep,
    )
    return out


__all__ = [
    "sparse_attention_3in1_kernel",
    "sparse_attention_csr_kernel",
    "sparse_attention_3in1",
    "sparse_attention_csr",
]
