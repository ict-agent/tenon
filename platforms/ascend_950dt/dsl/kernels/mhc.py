"""Flagship 05: Pure general-purpose Triton DeepSeek mHC Sinkhorn & Stream kernels.

Sinkhorn-Knopp Birkhoff projection FWD & BWD (`n in {4, 8}`, `T in {10, 20}`) and
multi-stream BF16 residual mixing (`mhc_post_fwd`, `mhc_pre_apply_mix`, `mhc_pre_big_fuse`)
expressed purely in standard Triton (zero target-specific intrinsics).
`Ascend950SemanticLiftPass` lifts alternating row/col Sinkhorn recurrences from SSA IR,
and `Ascend950UbCapacityPass` automatically selects SimtVF-512/256 vs SimdVF.
"""

from __future__ import annotations

from typing import Any

import ascend950triton as a950
import ascend950triton.language as tl
from ascend950triton import jit


@jit
def mhc_sinkhorn_fwd_kernel(
    Logits_ptr,
    Out_ptr,
    N,
    M_DIM: tl.constexpr,
    T_ITERS: tl.constexpr,
    VECTOR_MODE: tl.constexpr = "auto",
    SIMT_THREADS: tl.constexpr = 0,
):
    pid = tl.program_id(0)
    r_offs = tl.arange(0, M_DIM)
    c_offs = tl.arange(0, M_DIM)
    mat_offs = r_offs[:, None] * M_DIM + c_offs[None, :]
    valid = pid < N

    x = tl.load(Logits_ptr + pid * (M_DIM * M_DIM) + mat_offs, mask=valid, other=0.0).to(tl.float32)
    row_max = tl.max(x, axis=1, keep_dims=True)
    p = tl.exp(x - row_max)

    for _ in tl.static_range(T_ITERS):
        row_sum = tl.sum(p, axis=1, keep_dims=True) + 1e-6
        p = p / row_sum
        col_sum = tl.sum(p, axis=0, keep_dims=True) + 1e-6
        p = p / col_sum

    tl.store(Out_ptr + pid * (M_DIM * M_DIM) + mat_offs, p, mask=valid)


@jit
def mhc_sinkhorn_bwd_kernel(
    Logits_ptr,
    GradOut_ptr,
    GradIn_ptr,
    N,
    M_DIM: tl.constexpr,
    T_ITERS: tl.constexpr,
    VECTOR_MODE: tl.constexpr = "auto",
    SIMT_THREADS: tl.constexpr = 0,
):
    pid = tl.program_id(0)
    r_offs = tl.arange(0, M_DIM)
    c_offs = tl.arange(0, M_DIM)
    mat_offs = r_offs[:, None] * M_DIM + c_offs[None, :]
    valid = pid < N

    base_off = pid * (M_DIM * M_DIM) + mat_offs
    x = tl.load(Logits_ptr + base_off, mask=valid, other=0.0).to(tl.float32)
    g = tl.load(GradOut_ptr + base_off, mask=valid, other=0.0).to(tl.float32)
    p = tl.exp(x - tl.max(x, axis=1, keep_dims=True))

    for _ in tl.static_range(T_ITERS):
        p = p / (tl.sum(p, axis=1, keep_dims=True) + 1e-6)
        p = p / (tl.sum(p, axis=0, keep_dims=True) + 1e-6)
    for _ in tl.static_range(T_ITERS):
        col_dot = tl.sum(p * g, axis=0, keep_dims=True)
        col_norm = tl.sum(p, axis=0, keep_dims=True) + 1e-6
        g = g - col_dot / col_norm
        row_dot = tl.sum(p * g, axis=1, keep_dims=True)
        row_norm = tl.sum(p, axis=1, keep_dims=True) + 1e-6
        g = g - row_dot / row_norm

    grad_logits = p * g
    tl.store(GradIn_ptr + base_off, grad_logits, mask=valid)


@jit
def mhc_stream_mix_kernel(
    X_ptr,
    H_ptr,
    Y_ptr,
    N_TOKENS,
    D_DIM,
    M_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_d = tl.program_id(1)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    d_mask = (pid_t < N_TOKENS) & (offs_d < D_DIM)

    x_tok_base = X_ptr + pid_t * (M_DIM * D_DIM)
    y_tok_base = Y_ptr + pid_t * (M_DIM * D_DIM)
    h_tok_base = H_ptr + pid_t * (M_DIM * M_DIM)

    for i in tl.static_range(M_DIM):
        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for j in tl.static_range(M_DIM):
            w_ij = tl.load(h_tok_base + i * M_DIM + j).to(tl.float32)
            x_j = tl.load(x_tok_base + j * D_DIM + offs_d, mask=d_mask, other=0.0).to(tl.float32)
            acc = acc + w_ij * x_j
        tl.store(y_tok_base + i * D_DIM + offs_d, acc, mask=d_mask)


@jit
def mhc_post_fwd_kernel(
    Comb_ptr,
    Res_ptr,
    Pmix_ptr,
    Xm_ptr,
    Out_ptr,
    N_TOKENS,
    H_DIM,
    M_DIM: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Fused mHC post-layer residual mix: `out[t,j,h] = sum_i comb[t,i,j]*res[t,i,h] + pmix[t,j]*xm[t,h]`."""
    pid_t = tl.program_id(0)
    pid_h = tl.program_id(1)
    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = (pid_t < N_TOKENS) & (offs_h < H_DIM)

    xm = tl.load(Xm_ptr + pid_t * H_DIM + offs_h, mask=h_mask, other=0.0).to(tl.float32)
    comb_base = Comb_ptr + pid_t * (M_DIM * M_DIM)
    res_base = Res_ptr + pid_t * (M_DIM * H_DIM)
    out_base = Out_ptr + pid_t * (M_DIM * H_DIM)
    pmix_base = Pmix_ptr + pid_t * M_DIM

    for j in tl.static_range(M_DIM):
        pm_j = tl.load(pmix_base + j).to(tl.float32)
        acc = pm_j * xm
        for i in tl.static_range(M_DIM):
            c_ij = tl.load(comb_base + i * M_DIM + j).to(tl.float32)
            r_i = tl.load(res_base + i * H_DIM + offs_h, mask=h_mask, other=0.0).to(tl.float32)
            acc = acc + c_ij * r_i
        tl.store(out_base + j * H_DIM + offs_h, acc, mask=h_mask)


@jit
def mhc_pre_apply_mix_kernel(
    Res_ptr,
    Pmix_ptr,
    Out_ptr,
    N_TOKENS,
    H_DIM,
    M_DIM: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Fused mHC pre-layer stream contraction: `out[t,h] = sum_i pmix[t,i] * res[t,i,h]`."""
    pid_t = tl.program_id(0)
    pid_h = tl.program_id(1)
    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = (pid_t < N_TOKENS) & (offs_h < H_DIM)

    res_base = Res_ptr + pid_t * (M_DIM * H_DIM)
    pmix_base = Pmix_ptr + pid_t * M_DIM
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for i in tl.static_range(M_DIM):
        w_i = tl.load(pmix_base + i).to(tl.float32)
        r_i = tl.load(res_base + i * H_DIM + offs_h, mask=h_mask, other=0.0).to(tl.float32)
        acc = acc + w_i * r_i
    tl.store(Out_ptr + pid_t * H_DIM + offs_h, acc, mask=h_mask)


@jit
def mhc_pre_big_fuse_kernel(
    GMul_ptr,
    GSqr_ptr,
    MScale_ptr,
    MBias_ptr,
    Pre_ptr,
    Post_ptr,
    Comb_ptr,
    N_TOKENS,
    NORM_DENOM: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    M_DIM: tl.constexpr,
    T_ITERS: tl.constexpr,
):
    """Fused mHC pre-layer RMS reduction + sigmoid gating + Sinkhorn-Knopp projection."""
    pid_t = tl.program_id(0)
    valid = pid_t < N_TOKENS

    sqr_acc = 0.0
    for g in tl.static_range(NUM_GROUPS):
        sqr_acc = sqr_acc + tl.load(GSqr_ptr + g * N_TOKENS + pid_t, mask=valid, other=0.0).to(tl.float32)
    rms = tl.rsqrt(sqr_acc * (1.0 / NORM_DENOM) + 1e-6)

    offs_m = tl.arange(0, M_DIM)
    s0 = tl.load(MScale_ptr + 0).to(tl.float32)
    s1 = tl.load(MScale_ptr + 1).to(tl.float32)
    s2 = tl.load(MScale_ptr + 2).to(tl.float32)

    pre_sum = tl.zeros((M_DIM,), dtype=tl.float32)
    post_sum = tl.zeros((M_DIM,), dtype=tl.float32)
    for g in tl.static_range(NUM_GROUPS):
        base_g = (g * N_TOKENS + pid_t) * (2 * M_DIM + M_DIM * M_DIM)
        pre_sum = pre_sum + tl.load(GMul_ptr + base_g + offs_m, mask=valid, other=0.0).to(tl.float32)
        post_sum = post_sum + tl.load(GMul_ptr + base_g + M_DIM + offs_m, mask=valid, other=0.0).to(tl.float32)

    b_pre = tl.load(MBias_ptr + offs_m).to(tl.float32)
    b_post = tl.load(MBias_ptr + M_DIM + offs_m).to(tl.float32)
    pre_out = tl.sigmoid(pre_sum * rms * s0 + b_pre) + 1e-6
    post_out = tl.sigmoid(post_sum * rms * s1 + b_post) * 2.0
    tl.store(Pre_ptr + pid_t * M_DIM + offs_m, pre_out, mask=valid)
    tl.store(Post_ptr + pid_t * M_DIM + offs_m, post_out, mask=valid)

    r_offs = tl.arange(0, M_DIM)
    c_offs = tl.arange(0, M_DIM)
    mat_offs = r_offs[:, None] * M_DIM + c_offs[None, :]
    cm_sum = tl.zeros((M_DIM, M_DIM), dtype=tl.float32)
    for g in tl.static_range(NUM_GROUPS):
        base_cm = (g * N_TOKENS + pid_t) * (2 * M_DIM + M_DIM * M_DIM) + 2 * M_DIM
        cm_sum = cm_sum + tl.load(GMul_ptr + base_cm + mat_offs, mask=valid, other=0.0).to(tl.float32)
    b_cm = tl.load(MBias_ptr + 2 * M_DIM + mat_offs).to(tl.float32)
    logits = cm_sum * rms * s2 + b_cm
    p = tl.exp(logits - tl.max(logits, axis=1, keep_dims=True))

    for _ in tl.static_range(T_ITERS):
        p = p / (tl.sum(p, axis=1, keep_dims=True) + 1e-6)
        p = p / (tl.sum(p, axis=0, keep_dims=True) + 1e-6)
    tl.store(Comb_ptr + pid_t * (M_DIM * M_DIM) + mat_offs, p, mask=valid)


def mhc_sinkhorn_fwd(
    logits: Any,
    *,
    num_iters: int = 20,
    eps: float = 1e-6,
    vector_mode: str = "auto",
    simt_threads: int | None = None,
) -> Any:
    import torch

    _ = eps
    n, m_dim, _ = logits.shape
    out = torch.empty_like(logits)
    opts = {}
    if vector_mode != "auto":
        opts["vector_mode"] = vector_mode
    if simt_threads is not None:
        opts["simt_threads"] = int(simt_threads)
    if opts:
        mhc_sinkhorn_fwd_kernel[(n,)](
            logits, out, n, M_DIM=m_dim, T_ITERS=num_iters,
            VECTOR_MODE=vector_mode, SIMT_THREADS=(simt_threads or 0), compiler_options=opts,
        )
    else:
        mhc_sinkhorn_fwd_kernel[(n,)](logits, out, n, M_DIM=m_dim, T_ITERS=num_iters)
    return out


def mhc_sinkhorn(
    logits: Any,
    *,
    num_iters: int = 20,
    eps: float = 1e-6,
    vector_mode: str = "auto",
    simt_threads: int | None = None,
) -> Any:
    return mhc_sinkhorn_fwd(
        logits, num_iters=num_iters, eps=eps, vector_mode=vector_mode, simt_threads=simt_threads
    )


def mhc_sinkhorn_bwd(
    logits: Any,
    grad_out: Any,
    *,
    num_iters: int = 10,
    eps: float = 1e-6,
    vector_mode: str = "auto",
    simt_threads: int | None = None,
) -> Any:
    import torch

    _ = eps
    n, m_dim, _ = logits.shape
    grad_in = torch.empty_like(logits)
    opts = {}
    if vector_mode != "auto":
        opts["vector_mode"] = vector_mode
    if simt_threads is not None:
        opts["simt_threads"] = int(simt_threads)
    if opts:
        mhc_sinkhorn_bwd_kernel[(n,)](
            logits, grad_out, grad_in, n, M_DIM=m_dim, T_ITERS=num_iters,
            VECTOR_MODE=vector_mode, SIMT_THREADS=(simt_threads or 0), compiler_options=opts,
        )
    else:
        mhc_sinkhorn_bwd_kernel[(n,)](logits, grad_out, grad_in, n, M_DIM=m_dim, T_ITERS=num_iters)
    return grad_in


def mhc_stream_mix(x: Any, h_mat: Any, *, block_d: int = 256) -> Any:
    import torch

    n_tokens, m_dim, d_dim = x.shape
    y = torch.empty_like(x)
    grid = (n_tokens, a950.cdiv(d_dim, block_d))
    mhc_stream_mix_kernel[grid](x, h_mat, y, n_tokens, d_dim, M_DIM=m_dim, BLOCK_D=block_d)
    return y


def mhc_post_fwd(comb: Any, res: Any, pmix: Any, xm: Any, *, block_h: int = 256) -> Any:
    import torch

    n_tokens, m_dim, h_dim = res.shape
    out = torch.empty_like(res)
    grid = (n_tokens, a950.cdiv(h_dim, block_h))
    mhc_post_fwd_kernel[grid](comb, res, pmix, xm, out, n_tokens, h_dim, M_DIM=m_dim, BLOCK_H=block_h)
    return out


def mhc_pre_apply_mix(res: Any, pmix: Any, *, block_h: int = 256) -> Any:
    import torch

    n_tokens, m_dim, h_dim = res.shape
    out = torch.empty((n_tokens, h_dim), device=res.device, dtype=res.dtype)
    grid = (n_tokens, a950.cdiv(h_dim, block_h))
    mhc_pre_apply_mix_kernel[grid](res, pmix, out, n_tokens, h_dim, M_DIM=m_dim, BLOCK_H=block_h)
    return out


def mhc_pre_big_fuse(
    g_mul: Any,
    g_sqr: Any,
    m_sc: Any,
    m_ba: Any,
    res: Any,
    *,
    num_iters: int = 10,
    block_h: int = 256,
) -> tuple[Any, Any, Any]:
    import torch

    num_groups, n_tokens, _ = g_mul.shape
    _, m_dim, h_dim = res.shape
    pre = torch.empty((n_tokens, m_dim), device=res.device, dtype=torch.float32)
    post = torch.empty((n_tokens, m_dim), device=res.device, dtype=torch.float32)
    comb = torch.empty((n_tokens, m_dim * m_dim), device=res.device, dtype=torch.float32)
    mhc_pre_big_fuse_kernel[(n_tokens,)](
        g_mul, g_sqr, m_sc, m_ba, pre, post, comb, n_tokens,
        NORM_DENOM=m_dim * h_dim, NUM_GROUPS=num_groups, M_DIM=m_dim, T_ITERS=num_iters,
    )
    lin = mhc_pre_apply_mix(res, pre, block_h=block_h)
    return post, comb, lin


__all__ = [
    "mhc_sinkhorn_fwd_kernel",
    "mhc_sinkhorn_bwd_kernel",
    "mhc_stream_mix_kernel",
    "mhc_post_fwd_kernel",
    "mhc_pre_apply_mix_kernel",
    "mhc_pre_big_fuse_kernel",
    "mhc_sinkhorn",
    "mhc_sinkhorn_fwd",
    "mhc_sinkhorn_bwd",
    "mhc_stream_mix",
    "mhc_post_fwd",
    "mhc_pre_apply_mix",
    "mhc_pre_big_fuse",
]
