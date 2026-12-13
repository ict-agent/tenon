"""Flagship 02: Pure general-purpose Triton FlashAttention-2 kernels for Ascend 950DT.

Causal MHA/GQA Prefill and two-stage Split-KV GQA Decode expressed purely in standard
Triton (zero target-specific intrinsics). `Ascend950SemanticLiftPass` structurally lifts
the online-softmax recurrence and causal triangle mask from SSA IR and hands them to the
Proof-7 NZ(16) hybrid ring and GQA Cube decode planners.
"""

from __future__ import annotations

import math
from typing import Any

import ascend950triton as a950
import ascend950triton.language as tl
from ascend950triton import jit


@jit
def flash_attention_prefill_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    O_ptr,
    S_LEN,
    H_Q,
    stride_qb,
    stride_qh,
    stride_qm,
    stride_kb,
    stride_kh,
    stride_kn,
    scale,
    BM: tl.constexpr,
    BN: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    GQA_GROUP: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    batch = pid_bh // H_Q
    head_q = pid_bh % H_Q
    head_kv = head_q // GQA_GROUP

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    offs_d = tl.arange(0, HEAD_DIM)

    q_base = Q_ptr + batch * stride_qb + head_q * stride_qh
    k_base = K_ptr + batch * stride_kb + head_kv * stride_kh
    v_base = V_ptr + batch * stride_kb + head_kv * stride_kh
    o_base = O_ptr + batch * stride_qb + head_q * stride_qh

    q = tl.load(q_base + offs_m[:, None] * stride_qm + offs_d[None, :], mask=(offs_m[:, None] < S_LEN), other=0.0)
    m_i = tl.full((BM,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((BM,), dtype=tl.float32)
    acc = tl.zeros((BM, HEAD_DIM), dtype=tl.float32)

    num_kv_blocks = tl.cdiv(S_LEN, BN)
    if IS_CAUSAL:
        k_hi = min(pid_m + 1, num_kv_blocks)
    else:
        k_hi = num_kv_blocks

    for kb in range(0, k_hi):
        col_offs = kb * BN + offs_n
        kv_mask = col_offs[:, None] < S_LEN
        k_tile = tl.load(k_base + col_offs[:, None] * stride_kn + offs_d[None, :], mask=kv_mask, other=0.0)
        v_tile = tl.load(v_base + col_offs[:, None] * stride_kn + offs_d[None, :], mask=kv_mask, other=0.0)

        qk = tl.dot(q, k_tile.T) * scale
        valid_col = col_offs[None, :] < S_LEN
        if IS_CAUSAL:
            valid_col = valid_col & (offs_m[:, None] >= col_offs[None, :])
        qk = tl.where(valid_col, qk, -float("inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.exp(qk - m_ij[:, None])
        alpha = tl.exp(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(q.dtype), v_tile, acc=acc)
        m_i = m_ij

    out = acc / l_i[:, None]
    tl.store(o_base + offs_m[:, None] * stride_qm + offs_d[None, :], out, mask=(offs_m[:, None] < S_LEN))


@jit
def flash_attention_prefill_lse_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    O_ptr,
    LSE_ptr,
    S_LEN,
    H_Q,
    stride_qb,
    stride_qh,
    stride_qm,
    stride_kb,
    stride_kh,
    stride_kn,
    scale,
    BM: tl.constexpr,
    BN: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    GQA_GROUP: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    batch = pid_bh // H_Q
    head_q = pid_bh % H_Q
    head_kv = head_q // GQA_GROUP

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    offs_d = tl.arange(0, HEAD_DIM)

    q_base = Q_ptr + batch * stride_qb + head_q * stride_qh
    k_base = K_ptr + batch * stride_kb + head_kv * stride_kh
    v_base = V_ptr + batch * stride_kb + head_kv * stride_kh
    o_base = O_ptr + batch * stride_qb + head_q * stride_qh

    q = tl.load(q_base + offs_m[:, None] * stride_qm + offs_d[None, :], mask=(offs_m[:, None] < S_LEN), other=0.0)
    m_i = tl.full((BM,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((BM,), dtype=tl.float32)
    acc = tl.zeros((BM, HEAD_DIM), dtype=tl.float32)

    num_kv_blocks = tl.cdiv(S_LEN, BN)
    if IS_CAUSAL:
        k_hi = min(pid_m + 1, num_kv_blocks)
    else:
        k_hi = num_kv_blocks

    for kb in range(0, k_hi):
        col_offs = kb * BN + offs_n
        kv_mask = col_offs[:, None] < S_LEN
        k_tile = tl.load(k_base + col_offs[:, None] * stride_kn + offs_d[None, :], mask=kv_mask, other=0.0)
        v_tile = tl.load(v_base + col_offs[:, None] * stride_kn + offs_d[None, :], mask=kv_mask, other=0.0)

        qk = tl.dot(q, k_tile.T) * scale
        valid_col = col_offs[None, :] < S_LEN
        if IS_CAUSAL:
            valid_col = valid_col & (offs_m[:, None] >= col_offs[None, :])
        qk = tl.where(valid_col, qk, -float("inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.exp(qk - m_ij[:, None])
        alpha = tl.exp(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(q.dtype), v_tile, acc=acc)
        m_i = m_ij

    out = acc / l_i[:, None]
    lse = m_i + tl.log(tl.maximum(l_i, 1.0e-20))
    tl.store(o_base + offs_m[:, None] * stride_qm + offs_d[None, :], out, mask=(offs_m[:, None] < S_LEN))
    tl.store(LSE_ptr + pid_bh * S_LEN + offs_m, lse, mask=(offs_m < S_LEN))


@jit
def flash_attention_bwd_preprocess_kernel(
    dO_ptr,
    O_ptr,
    D_ptr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    do_v = tl.load(dO_ptr + row * BLOCK_D + offs).to(tl.float32)
    o_v = tl.load(O_ptr + row * BLOCK_D + offs).to(tl.float32)
    tl.store(D_ptr + row, tl.sum(do_v * o_v, axis=0))


@jit
def flash_attention_bwd_dkv_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    dO_ptr,
    LSE_ptr,
    D_ptr,
    dK_ptr,
    dV_ptr,
    S_LEN,
    H_Q,
    stride_qb,
    stride_qh,
    stride_qm,
    stride_kb,
    stride_kh,
    stride_kn,
    scale,
    BM: tl.constexpr,
    BN: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    GQA_GROUP: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_bh = tl.program_id(1)
    batch = pid_bh // H_Q
    head_q = pid_bh % H_Q
    head_kv = head_q // GQA_GROUP

    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_m0 = tl.arange(0, BM)
    offs_d = tl.arange(0, HEAD_DIM)

    q_base = Q_ptr + batch * stride_qb + head_q * stride_qh
    do_base = dO_ptr + batch * stride_qb + head_q * stride_qh
    k_base = K_ptr + batch * stride_kb + head_kv * stride_kh
    v_base = V_ptr + batch * stride_kb + head_kv * stride_kh
    dk_base = dK_ptr + batch * stride_kb + head_kv * stride_kh
    dv_base = dV_ptr + batch * stride_kb + head_kv * stride_kh

    k_tile = tl.load(k_base + offs_n[:, None] * stride_kn + offs_d[None, :], mask=(offs_n[:, None] < S_LEN), other=0.0)
    v_tile = tl.load(v_base + offs_n[:, None] * stride_kn + offs_d[None, :], mask=(offs_n[:, None] < S_LEN), other=0.0)
    dk_acc = tl.zeros((BN, HEAD_DIM), dtype=tl.float32)
    dv_acc = tl.zeros((BN, HEAD_DIM), dtype=tl.float32)

    num_q_blocks = tl.cdiv(S_LEN, BM)
    q_lo = (pid_n * BN) // BM if IS_CAUSAL else 0
    for qb in range(q_lo, num_q_blocks):
        m_offs = qb * BM + offs_m0
        m_mask = m_offs[:, None] < S_LEN
        q_tile = tl.load(q_base + m_offs[:, None] * stride_qm + offs_d[None, :], mask=m_mask, other=0.0)
        do_tile = tl.load(do_base + m_offs[:, None] * stride_qm + offs_d[None, :], mask=m_mask, other=0.0)
        lse_i = tl.load(LSE_ptr + pid_bh * S_LEN + m_offs, mask=(m_offs < S_LEN), other=0.0)
        d_i = tl.load(D_ptr + pid_bh * S_LEN + m_offs, mask=(m_offs < S_LEN), other=0.0)

        st = tl.dot(k_tile, q_tile.T) * scale
        valid = (m_offs[None, :] < S_LEN) & (offs_n[:, None] < S_LEN)
        if IS_CAUSAL:
            valid = valid & (m_offs[None, :] >= offs_n[:, None])
        p_t = tl.where(valid, tl.exp(st - lse_i[None, :]), 0.0)
        dv_acc = tl.dot(p_t.to(q_tile.dtype), do_tile, acc=dv_acc)

        dp_t = tl.dot(v_tile, do_tile.T)
        ds_t = p_t * (dp_t - d_i[None, :]) * scale
        dk_acc = tl.dot(ds_t.to(q_tile.dtype), q_tile, acc=dk_acc)

    tl.store(dk_base + offs_n[:, None] * stride_kn + offs_d[None, :], dk_acc, mask=(offs_n[:, None] < S_LEN))
    tl.store(dv_base + offs_n[:, None] * stride_kn + offs_d[None, :], dv_acc, mask=(offs_n[:, None] < S_LEN))


@jit
def flash_attention_bwd_dq_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    dO_ptr,
    LSE_ptr,
    D_ptr,
    dQ_ptr,
    S_LEN,
    H_Q,
    stride_qb,
    stride_qh,
    stride_qm,
    stride_kb,
    stride_kh,
    stride_kn,
    scale,
    BM: tl.constexpr,
    BN: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    GQA_GROUP: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    batch = pid_bh // H_Q
    head_q = pid_bh % H_Q
    head_kv = head_q // GQA_GROUP

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n0 = tl.arange(0, BN)
    offs_d = tl.arange(0, HEAD_DIM)

    q_base = Q_ptr + batch * stride_qb + head_q * stride_qh
    do_base = dO_ptr + batch * stride_qb + head_q * stride_qh
    dq_base = dQ_ptr + batch * stride_qb + head_q * stride_qh
    k_base = K_ptr + batch * stride_kb + head_kv * stride_kh
    v_base = V_ptr + batch * stride_kb + head_kv * stride_kh

    q_tile = tl.load(q_base + offs_m[:, None] * stride_qm + offs_d[None, :], mask=(offs_m[:, None] < S_LEN), other=0.0)
    do_tile = tl.load(do_base + offs_m[:, None] * stride_qm + offs_d[None, :], mask=(offs_m[:, None] < S_LEN), other=0.0)
    lse_i = tl.load(LSE_ptr + pid_bh * S_LEN + offs_m, mask=(offs_m < S_LEN), other=0.0)
    d_i = tl.load(D_ptr + pid_bh * S_LEN + offs_m, mask=(offs_m < S_LEN), other=0.0)
    dq_acc = tl.zeros((BM, HEAD_DIM), dtype=tl.float32)

    num_kv_blocks = tl.cdiv(S_LEN, BN)
    k_hi = min(((pid_m + 1) * BM + BN - 1) // BN, num_kv_blocks) if IS_CAUSAL else num_kv_blocks
    for kb in range(0, k_hi):
        n_offs = kb * BN + offs_n0
        n_mask = n_offs[:, None] < S_LEN
        k_tile = tl.load(k_base + n_offs[:, None] * stride_kn + offs_d[None, :], mask=n_mask, other=0.0)
        v_tile = tl.load(v_base + n_offs[:, None] * stride_kn + offs_d[None, :], mask=n_mask, other=0.0)

        s = tl.dot(q_tile, k_tile.T) * scale
        valid = (offs_m[:, None] < S_LEN) & (n_offs[None, :] < S_LEN)
        if IS_CAUSAL:
            valid = valid & (offs_m[:, None] >= n_offs[None, :])
        p = tl.where(valid, tl.exp(s - lse_i[:, None]), 0.0)
        dp = tl.dot(do_tile, v_tile.T)
        ds = p * (dp - d_i[:, None]) * scale
        dq_acc = tl.dot(ds.to(q_tile.dtype), k_tile, acc=dq_acc)

    tl.store(dq_base + offs_m[:, None] * stride_qm + offs_d[None, :], dq_acc, mask=(offs_m[:, None] < S_LEN))


@jit
def flash_attention_decode_splitkv_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    PartialO_ptr,
    PartialLSE_ptr,
    L_KV,
    H_Q,
    stride_qb,
    stride_qh,
    stride_kb,
    stride_kh,
    stride_kn,
    scale,
    BN: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    GQA_GROUP: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_s = tl.program_id(1)
    batch = pid_bh // H_Q
    head_q = pid_bh % H_Q
    head_kv = head_q // GQA_GROUP

    offs_n = tl.arange(0, BN)
    offs_d = tl.arange(0, HEAD_DIM)
    q = tl.load(Q_ptr + batch * stride_qb + head_q * stride_qh + offs_d).to(tl.float32)

    k_base = K_ptr + batch * stride_kb + head_kv * stride_kh
    v_base = V_ptr + batch * stride_kb + head_kv * stride_kh
    kv_per_split = tl.cdiv(L_KV, NUM_SPLITS)
    k_start = pid_s * kv_per_split
    k_end = min(k_start + kv_per_split, L_KV)

    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros((HEAD_DIM,), dtype=tl.float32)

    for k_pos in range(k_start, k_end, BN):
        cols = k_pos + offs_n
        cmask = cols < k_end
        k_tile = tl.load(k_base + cols[:, None] * stride_kn + offs_d[None, :], mask=cmask[:, None], other=0.0).to(tl.float32)
        v_tile = tl.load(v_base + cols[:, None] * stride_kn + offs_d[None, :], mask=cmask[:, None], other=0.0).to(tl.float32)
        scores = tl.sum(k_tile * q[None, :], axis=1) * scale
        scores = tl.where(cmask, scores, -float("inf"))

        m_new = max(m_i, tl.max(scores, axis=0))
        p = tl.exp(scores - m_new)
        p = tl.where(cmask, p, 0.0)
        alpha = tl.exp(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        acc = acc * alpha + tl.sum(v_tile * p[:, None], axis=0)
        m_i = m_new

    slot = pid_bh * NUM_SPLITS + pid_s
    lse = m_i + tl.log(l_i + 1e-6)
    tl.store(PartialO_ptr + slot * HEAD_DIM + offs_d, acc / (l_i + 1e-6))
    tl.store(PartialLSE_ptr + slot, lse)


@jit
def flash_attention_decode_combine_kernel(
    PartialO_ptr,
    PartialLSE_ptr,
    O_ptr,
    HEAD_DIM: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    offs_d = tl.arange(0, HEAD_DIM)
    base_slot = pid_bh * NUM_SPLITS

    m_global = -float("inf")
    for s in range(0, NUM_SPLITS):
        lse_s = tl.load(PartialLSE_ptr + base_slot + s)
        m_global = max(m_global, lse_s)

    denom = 0.0
    acc = tl.zeros((HEAD_DIM,), dtype=tl.float32)
    for s in range(0, NUM_SPLITS):
        lse_s = tl.load(PartialLSE_ptr + base_slot + s)
        w = tl.exp(lse_s - m_global)
        o_s = tl.load(PartialO_ptr + (base_slot + s) * HEAD_DIM + offs_d)
        acc = acc + o_s * w
        denom = denom + w

    tl.store(O_ptr + pid_bh * HEAD_DIM + offs_d, acc / (denom + 1e-6))


def flash_attention_prefill(
    q: Any,
    k: Any,
    v: Any,
    *,
    causal: bool = True,
    scale: float | None = None,
    bm: int = 64,
    bn: int = 64,
) -> Any:
    import torch

    b, h_q, s_len, d = q.shape
    h_kv = k.shape[1]
    gqa = h_q // h_kv
    sm_scale = (1.0 / math.sqrt(d)) if scale is None else float(scale)
    out = torch.empty_like(q)
    grid = (a950.cdiv(s_len, bm), b * h_q)
    flash_attention_prefill_kernel[grid](
        q, k, v, out, s_len, h_q,
        q.stride(0), q.stride(1), q.stride(2),
        k.stride(0), k.stride(1), k.stride(2),
        sm_scale, BM=bm, BN=bn, HEAD_DIM=d, GQA_GROUP=gqa, IS_CAUSAL=causal,
    )
    return out


def flash_attention_prefill_with_lse(
    q: Any,
    k: Any,
    v: Any,
    *,
    causal: bool = True,
    scale: float | None = None,
    bm: int = 64,
    bn: int = 64,
) -> tuple[Any, Any]:
    import torch

    b, h_q, s_len, d = q.shape
    h_kv = k.shape[1]
    gqa = h_q // h_kv
    sm_scale = (1.0 / math.sqrt(d)) if scale is None else float(scale)
    out = torch.empty_like(q)
    lse = torch.empty((b, h_q, s_len), device=q.device, dtype=torch.float32)
    grid = (a950.cdiv(s_len, bm), b * h_q)
    flash_attention_prefill_lse_kernel[grid](
        q, k, v, out, lse, s_len, h_q,
        q.stride(0), q.stride(1), q.stride(2),
        k.stride(0), k.stride(1), k.stride(2),
        sm_scale, BM=bm, BN=bn, HEAD_DIM=d, GQA_GROUP=gqa, IS_CAUSAL=causal,
    )
    return out, lse


def flash_attention_bwd(
    q: Any,
    k: Any,
    v: Any,
    out: Any,
    do: Any,
    lse: Any,
    *,
    causal: bool = True,
    scale: float | None = None,
) -> tuple[Any, Any, Any]:
    import torch

    b, h_q, s_len, d = q.shape
    h_kv = k.shape[1]
    gqa = h_q // h_kv
    sm_scale = (1.0 / math.sqrt(d)) if scale is None else float(scale)
    qc = q.contiguous()
    kc = k.contiguous()
    vc = v.contiguous()
    oc = out.contiguous()
    doc = do.contiguous()
    lsec = lse.contiguous()
    n_rows = b * h_q * s_len
    d_row = torch.empty((b, h_q, s_len), device=qc.device, dtype=torch.float32)
    flash_attention_bwd_preprocess_kernel[(n_rows,)](
        doc.reshape(n_rows, d), oc.reshape(n_rows, d), d_row.reshape(n_rows), BLOCK_D=d
    )
    dk = torch.empty_like(kc)
    dv = torch.empty_like(vc)
    dq = torch.empty_like(qc)
    flash_attention_bwd_dkv_kernel[(a950.cdiv(s_len, 128), b * h_kv)](
        qc, kc, vc, doc, lsec, d_row, dk, dv, s_len, h_q,
        qc.stride(0), qc.stride(1), qc.stride(2),
        kc.stride(0), kc.stride(1), kc.stride(2),
        sm_scale, BM=128, BN=128, HEAD_DIM=d, GQA_GROUP=gqa, IS_CAUSAL=causal,
    )
    flash_attention_bwd_dq_kernel[(a950.cdiv(s_len, 128), b * h_q)](
        qc, kc, vc, doc, lsec, d_row, dq, s_len, h_q,
        qc.stride(0), qc.stride(1), qc.stride(2),
        kc.stride(0), kc.stride(1), kc.stride(2),
        sm_scale, BM=128, BN=128, HEAD_DIM=d, GQA_GROUP=gqa, IS_CAUSAL=causal,
    )
    return dq, dk, dv


def flash_attention_decode_gqa(
    q: Any,
    k: Any,
    v: Any,
    *,
    scale: float | None = None,
    bn: int = 64,
    num_splits: int = 8,
) -> Any:
    import torch

    b, h_q, _, d = q.shape
    _, h_kv, l_kv, _ = k.shape
    gqa = h_q // h_kv
    sm_scale = (1.0 / math.sqrt(d)) if scale is None else float(scale)
    partial_o = torch.empty((b * h_q, num_splits, d), device=q.device, dtype=torch.float32)
    partial_lse = torch.empty((b * h_q, num_splits), device=q.device, dtype=torch.float32)
    out = torch.empty_like(q)

    flash_attention_decode_splitkv_kernel[(b * h_q, num_splits)](
        q, k, v, partial_o, partial_lse, l_kv, h_q,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), k.stride(2),
        sm_scale, BN=bn, HEAD_DIM=d, GQA_GROUP=gqa, NUM_SPLITS=num_splits,
    )
    flash_attention_decode_combine_kernel[(b * h_q,)](
        partial_o, partial_lse, out, HEAD_DIM=d, NUM_SPLITS=num_splits,
    )
    return out


__all__ = [
    "flash_attention_prefill_kernel",
    "flash_attention_prefill_lse_kernel",
    "flash_attention_bwd_preprocess_kernel",
    "flash_attention_bwd_dkv_kernel",
    "flash_attention_bwd_dq_kernel",
    "flash_attention_decode_splitkv_kernel",
    "flash_attention_decode_combine_kernel",
    "flash_attention_prefill",
    "flash_attention_prefill_with_lse",
    "flash_attention_bwd",
    "flash_attention_decode_gqa",
]
