"""Flagship 03: General-purpose Triton+`tlx` FusedMoE kernels for Ascend 950DT.

Persistent M-grouped expert Gate+Up+SwiGLU and Down projections expressed in standard
Triton plus `tlx.grouped_offsets` (a data-dependent invariant analogous to Triton's
`tl.multiple_of` declaring monotonic, non-overlapping ragged token boundaries).
Dual-dot L1_A sharing, SwiGLU L0C->UB epilogue fusion, and persistent scheduling are
inferred automatically by the compiler.
"""

from __future__ import annotations

from typing import Any

import ascend950triton as a950
import ascend950triton.language as tl
from ascend950triton import jit, tlx


@jit
def fused_moe_gate_up_swiglu_kernel(
    X_ptr,
    W_gate_ptr,
    W_up_ptr,
    Hidden_ptr,
    offsets_ptr,
    H,
    I_DIM,
    NUM_EXPERTS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    tlx.grouped_offsets(offsets_ptr, num_experts=NUM_EXPERTS, alignment=16)

    pid_e = tl.program_id(0)
    pid_m_tile = tl.program_id(1)
    pid_n = tl.program_id(2)

    tok_start = tl.load(offsets_ptr + pid_e)
    tok_end = tl.load(offsets_ptr + pid_e + 1)
    offs_m = tok_start + pid_m_tile * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    gate_acc = tl.zeros((BM, BN), dtype=tl.float32)
    up_acc = tl.zeros((BM, BN), dtype=tl.float32)
    w_base = pid_e * (H * I_DIM)

    for k in range(0, H, BK):
        k_offs = k + offs_k
        x_mask = (offs_m[:, None] < tok_end) & (k_offs[None, :] < H)
        w_mask = (k_offs[:, None] < H) & (offs_n[None, :] < I_DIM)
        x = tl.load(X_ptr + offs_m[:, None] * H + k_offs[None, :], mask=x_mask, other=0.0)
        wg = tl.load(W_gate_ptr + w_base + k_offs[:, None] * I_DIM + offs_n[None, :], mask=w_mask, other=0.0)
        wu = tl.load(W_up_ptr + w_base + k_offs[:, None] * I_DIM + offs_n[None, :], mask=w_mask, other=0.0)
        gate_acc = tl.dot(x, wg, acc=gate_acc)
        up_acc = tl.dot(x, wu, acc=up_acc)

    swiglu = (gate_acc * tl.sigmoid(gate_acc)) * up_acc
    out_mask = (offs_m[:, None] < tok_end) & (offs_n[None, :] < I_DIM)
    tl.store(Hidden_ptr + offs_m[:, None] * I_DIM + offs_n[None, :], swiglu, mask=out_mask)


@jit
def fused_moe_down_kernel(
    Hidden_ptr,
    W_down_ptr,
    Weights_ptr,
    Out_ptr,
    offsets_ptr,
    I_DIM,
    H,
    NUM_EXPERTS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    tlx.grouped_offsets(offsets_ptr, num_experts=NUM_EXPERTS, alignment=16)

    pid_e = tl.program_id(0)
    pid_m_tile = tl.program_id(1)
    pid_n = tl.program_id(2)

    tok_start = tl.load(offsets_ptr + pid_e)
    tok_end = tl.load(offsets_ptr + pid_e + 1)
    offs_m = tok_start + pid_m_tile * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    w_base = pid_e * (I_DIM * H)

    for k in range(0, I_DIM, BK):
        k_offs = k + offs_k
        h_mask = (offs_m[:, None] < tok_end) & (k_offs[None, :] < I_DIM)
        w_mask = (k_offs[:, None] < I_DIM) & (offs_n[None, :] < H)
        h_tile = tl.load(Hidden_ptr + offs_m[:, None] * I_DIM + k_offs[None, :], mask=h_mask, other=0.0)
        wd = tl.load(W_down_ptr + w_base + k_offs[:, None] * H + offs_n[None, :], mask=w_mask, other=0.0)
        acc = tl.dot(h_tile, wd, acc=acc)

    route_w = tl.load(Weights_ptr + offs_m, mask=(offs_m < tok_end), other=0.0).to(tl.float32)
    out = acc * route_w[:, None]
    out_mask = (offs_m[:, None] < tok_end) & (offs_n[None, :] < H)
    tl.store(Out_ptr + offs_m[:, None] * H + offs_n[None, :], out, mask=out_mask)


@jit
def fused_moe_down_plain_kernel(
    Hidden_ptr,
    W_down_ptr,
    Out_ptr,
    offsets_ptr,
    I_DIM,
    H,
    NUM_EXPERTS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    tlx.grouped_offsets(offsets_ptr, num_experts=NUM_EXPERTS, alignment=16)

    pid_e = tl.program_id(0)
    pid_m_tile = tl.program_id(1)
    pid_n = tl.program_id(2)

    tok_start = tl.load(offsets_ptr + pid_e)
    tok_end = tl.load(offsets_ptr + pid_e + 1)
    offs_m = tok_start + pid_m_tile * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    w_base = pid_e * (I_DIM * H)

    for k in range(0, I_DIM, BK):
        k_offs = k + offs_k
        h_mask = (offs_m[:, None] < tok_end) & (k_offs[None, :] < I_DIM)
        w_mask = (k_offs[:, None] < I_DIM) & (offs_n[None, :] < H)
        h_tile = tl.load(Hidden_ptr + offs_m[:, None] * I_DIM + k_offs[None, :], mask=h_mask, other=0.0)
        wd = tl.load(W_down_ptr + w_base + k_offs[:, None] * H + offs_n[None, :], mask=w_mask, other=0.0)
        acc = tl.dot(h_tile, wd, acc=acc)

    out_mask = (offs_m[:, None] < tok_end) & (offs_n[None, :] < H)
    tl.store(Out_ptr + offs_m[:, None] * H + offs_n[None, :], acc, mask=out_mask)


@jit
def moe_token_gather_kernel(
    X_ptr,
    SortedIdx_ptr,
    Out_ptr,
    TOTAL_TOK,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr = 256,
):
    pid_t = tl.program_id(0)
    pid_h = tl.program_id(1)
    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    src_t = tl.load(SortedIdx_ptr + pid_t)
    mask = (pid_t < TOTAL_TOK) & (offs_h < H)
    vals = tl.load(X_ptr + src_t * H + offs_h, mask=mask, other=0.0)
    tl.store(Out_ptr + pid_t * H + offs_h, vals, mask=mask)


@jit
def moe_weighted_combine_kernel(
    Ys_ptr,
    InvPos_ptr,
    Weights_ptr,
    Out_ptr,
    T_ORIG,
    H: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_H: tl.constexpr = 256,
):
    pid_t = tl.program_id(0)
    pid_h = tl.program_id(1)
    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = (pid_t < T_ORIG) & (offs_h < H)
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for k_i in tl.static_range(0, TOP_K):
        slot = tl.load(InvPos_ptr + pid_t * TOP_K + k_i)
        w = tl.load(Weights_ptr + pid_t * TOP_K + k_i).to(tl.float32)
        y_k = tl.load(Ys_ptr + slot * H + offs_h, mask=mask, other=0.0).to(tl.float32)
        acc = acc + y_k * w
    tl.store(Out_ptr + pid_t * H + offs_h, acc, mask=mask)


@jit
def fused_moe_gate_up_swiglu_packed_kernel(
    X_ptr,
    W13_ptr,
    Hidden_ptr,
    Offsets_ptr,
    H,
    I_DIM,
    NUM_EXPERTS: tl.constexpr,
    BM: tl.constexpr = 64,
    BN: tl.constexpr = 64,
    BK: tl.constexpr = 64,
):
    tlx.grouped_offsets(Offsets_ptr, num_experts=NUM_EXPERTS, alignment=16)
    X_ptr = tlx.l2_cache_hint(X_ptr, load_mode="keep", swizzle_group_m=4)
    W13_ptr = tlx.l2_cache_hint(W13_ptr, load_mode="notalloc_keep", swizzle_group_m=4)

    expert_id = tl.program_id(0)
    tile_m = tl.program_id(1)
    tile_n = tl.program_id(2)
    tok_start = tl.load(Offsets_ptr + expert_id)
    tok_end = tl.load(Offsets_ptr + expert_id + 1)

    offs_m = tok_start + tile_m * BM + tl.arange(0, BM)
    offs_n = tile_n * BN + tl.arange(0, BN)
    w_stride = 2 * I_DIM
    w_base = expert_id * H * w_stride

    acc_gate = tl.zeros((BM, BN), dtype=tl.float32)
    acc_up = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, H, BK):
        offs_k = k0 + tl.arange(0, BK)
        x_mask = (offs_m[:, None] < tok_end) & (offs_k[None, :] < H)
        w_mask = (offs_k[:, None] < H) & (offs_n[None, :] < I_DIM)
        x_tile = tl.load(X_ptr + offs_m[:, None] * H + offs_k[None, :], mask=x_mask, other=0.0)
        wg_tile = tl.load(W13_ptr + w_base + offs_k[:, None] * w_stride + offs_n[None, :], mask=w_mask, other=0.0)
        wu_tile = tl.load(W13_ptr + w_base + offs_k[:, None] * w_stride + (I_DIM + offs_n[None, :]), mask=w_mask, other=0.0)
        acc_gate = tl.dot(x_tile, wg_tile, acc=acc_gate)
        acc_up = tl.dot(x_tile, wu_tile, acc=acc_up)

    swiglu = (acc_gate / (1.0 + tl.exp(-acc_gate))) * acc_up
    out_mask = (offs_m[:, None] < tok_end) & (offs_n[None, :] < I_DIM)
    tl.store(Hidden_ptr + offs_m[:, None] * I_DIM + offs_n[None, :], swiglu, mask=out_mask)


def fused_moe_gate_up_swiglu(
    x: Any,
    w_gate: Any,
    w_up: Any,
    expert_offsets: Any,
    *,
    num_experts: int,
    max_tokens_per_expert: int,
    bm: int = 64,
    bn: int = 64,
    bk: int = 64,
) -> Any:
    import torch

    total_tokens, h = x.shape
    i_dim = w_gate.shape[-1]
    hidden = torch.empty((total_tokens, i_dim), device=x.device, dtype=x.dtype)
    grid = (num_experts, a950.cdiv(max_tokens_per_expert, bm), a950.cdiv(i_dim, bn))
    fused_moe_gate_up_swiglu_kernel[grid](
        x, w_gate, w_up, hidden, expert_offsets, h, i_dim,
        NUM_EXPERTS=num_experts, BM=bm, BN=bn, BK=bk,
    )
    return hidden


def fused_moe_down(
    hidden: Any,
    w_down: Any,
    route_weights: Any,
    expert_offsets: Any,
    *,
    num_experts: int,
    max_tokens_per_expert: int,
    bm: int = 64,
    bn: int = 64,
    bk: int = 64,
) -> Any:
    import torch

    total_tokens, i_dim = hidden.shape
    h = w_down.shape[-1]
    out = torch.empty((total_tokens, h), device=hidden.device, dtype=hidden.dtype)
    grid = (num_experts, a950.cdiv(max_tokens_per_expert, bm), a950.cdiv(h, bn))
    fused_moe_down_kernel[grid](
        hidden, w_down, route_weights, out, expert_offsets, i_dim, h,
        NUM_EXPERTS=num_experts, BM=bm, BN=bn, BK=bk,
    )
    return out


def fused_moe_down_plain(
    hidden: Any,
    w_down: Any,
    expert_offsets: Any,
    *,
    num_experts: int,
    max_tokens_per_expert: int,
    bm: int = 64,
    bn: int = 64,
    bk: int = 64,
) -> Any:
    import torch

    total_tokens, i_dim = hidden.shape
    h = w_down.shape[-1]
    out = torch.empty((total_tokens, h), device=hidden.device, dtype=hidden.dtype)
    grid = (num_experts, a950.cdiv(max_tokens_per_expert, bm), a950.cdiv(h, bn))
    fused_moe_down_plain_kernel[grid](
        hidden, w_down, out, expert_offsets, i_dim, h,
        NUM_EXPERTS=num_experts, BM=bm, BN=bn, BK=bk,
    )
    return out


def fused_moe_full(
    x: Any,
    w13: Any,
    w2: Any,
    offsets: Any,
    sorted_token_ids: Any,
    inv_pos: Any,
    topk_weights: Any,
    *,
    max_tokens_per_expert: int,
    bm: int = 64,
    bn: int = 64,
    bk: int = 64,
) -> Any:
    """Zero-fallback full MoE (gather -> packed Gate+Up+SwiGLU -> PureCube Down -> weighted combine)."""
    import torch

    t_orig, h = x.shape
    num_experts, _, two_i = w13.shape
    i_dim = two_i // 2
    total_tok = int(sorted_token_ids.numel())
    top_k = int(topk_weights.shape[-1])

    xs = torch.empty((total_tok, h), device=x.device, dtype=x.dtype)
    moe_token_gather_kernel[(total_tok, a950.cdiv(h, 256))](x, sorted_token_ids, xs, total_tok, H=h, BLOCK_H=256)

    hidden = torch.empty((total_tok, i_dim), device=x.device, dtype=x.dtype)
    fused_moe_gate_up_swiglu_packed_kernel[(num_experts, a950.cdiv(max_tokens_per_expert, bm), a950.cdiv(i_dim, bn))](
        xs, w13, hidden, offsets, h, i_dim, NUM_EXPERTS=num_experts, BM=bm, BN=bn, BK=bk,
    )

    ys = fused_moe_down_plain(
        hidden, w2, offsets, num_experts=num_experts, max_tokens_per_expert=max_tokens_per_expert, bm=bm, bn=bn, bk=bk,
    )

    out = torch.empty((t_orig, h), device=x.device, dtype=x.dtype)
    moe_weighted_combine_kernel[(t_orig, a950.cdiv(h, 256))](
        ys, inv_pos, topk_weights, out, t_orig, H=h, TOP_K=top_k, BLOCK_H=256,
    )
    return out


__all__ = [
    "fused_moe_gate_up_swiglu_kernel",
    "fused_moe_gate_up_swiglu_packed_kernel",
    "fused_moe_down_kernel",
    "fused_moe_down_plain_kernel",
    "moe_token_gather_kernel",
    "moe_weighted_combine_kernel",
    "fused_moe_gate_up_swiglu",
    "fused_moe_down",
    "fused_moe_down_plain",
    "fused_moe_full",
]
