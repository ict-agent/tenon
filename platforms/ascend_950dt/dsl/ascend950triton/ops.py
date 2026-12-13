"""Convenience wrappers around kernels in dsl/kernels."""

from __future__ import annotations

from typing import Any

import ascend950triton as a950
from kernels import conv2d as k_conv2d
from kernels import flash_attention as k_fa
from kernels import fused_moe as k_moe
from kernels import gemm as k_gemm
from kernels import mhc as k_mhc
from kernels import sparse_attention as k_sparse


def gemm(a: Any, b: Any, *, bias: Any | None = None, epilogue: str = "none") -> Any:

    m, k = a.shape
    _, n = b.shape
    epi = (epilogue or "none").lower()
    if bias is None and epi == "none":
        if m <= 256 and k >= 2048:
            if m >= 64:
                if n >= 2048 and m <= 128:
                    return k_gemm.gemm_dense(a, b, bm=128, bn=128, bk=256, swizzle_m=4)
                return k_gemm.gemm_dense(a, b, bm=128, bn=256, bk=64, swizzle_m=4)
            return k_gemm.gemm_splitk(a, b, bm=64, bn=128, bk=64, split_k=4)
        ws_bytes = (m * k + k * n + m * n) * a.element_size()
        bm, bn, swizzle_m = (256, 256, 4) if ws_bytes >= 64 * 1024 * 1024 else (128, 256, 8)
        return k_gemm.gemm_dense(a, b, bm=bm, bn=bn, bk=64, swizzle_m=swizzle_m)

    import torch
    c = torch.empty((m, n), device=a.device, dtype=a.dtype)
    bias_buf = bias if bias is not None else torch.empty((n,), device=a.device, dtype=a.dtype)
    bm, bn, bk = 128, 256, 64
    grid = (a950.cdiv(m, bm), a950.cdiv(n, bn))
    k_gemm.gemm_epilogue_kernel[grid](
        a, b, bias_buf, c, m, n, k,
        a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1),
        BM=bm, BN=bn, BK=bk,
        HAS_BIAS=(bias is not None),
        ACT_GELU=(epi == "gelu"),
        ACT_RELU=(epi == "relu"),
    )
    return c


def flash_attention(q: Any, k: Any, v: Any, *, causal: bool = True, scale: float | None = None) -> Any:
    return k_fa.flash_attention_prefill(q, k, v, causal=causal, scale=scale)


def flash_decode(q: Any, k: Any, v: Any, *, scale: float | None = None) -> Any:
    return k_fa.flash_attention_decode_gqa(q, k, v, scale=scale)


def fused_moe(
    x: Any,
    w13: Any,
    w2: Any,
    offsets: Any,
    tile_meta: Any,
    total_m_tiles: Any,
    sorted_token_ids: Any,
    inv_pos: Any,
    topk_weights: Any,
    *,
    max_tiles: int = 128,
    bm: int = 128,
) -> Any:
    _ = (tile_meta, total_m_tiles)
    max_toks = max(bm, max_tiles * bm)
    return k_moe.fused_moe_full(
        x, w13, w2, offsets, sorted_token_ids, inv_pos, topk_weights,
        max_tokens_per_expert=max_toks, bm=min(bm, 64), bn=64, bk=64,
    )


def sparse_attention_3in1(
    q: Any,
    k: Any,
    v: Any,
    *,
    slopes: Any,
    window_size: int = 256,
    softcap: float = 50.0,
    scale: float | None = None,
) -> Any:
    return k_sparse.sparse_attention_3in1(
        q, k, v, slopes, window_size=window_size, softcap=softcap, scale=scale,
    )


def sparse_attention_csr(
    q: Any,
    k: Any,
    v: Any,
    *,
    block_idx: Any,
    block_cnt: Any,
    scale: float | None = None,
) -> Any:
    return k_sparse.sparse_attention_csr(q, k, v, block_cnt, block_idx, scale=scale)


def mhc_sinkhorn(logits: Any, *, num_iters: int = 10, eps: float = 1e-6) -> Any:
    return k_mhc.mhc_sinkhorn(logits, num_iters=num_iters, eps=eps)


def mhc_sinkhorn_bwd(logits: Any, grad_out: Any, *, num_iters: int = 10, eps: float = 1e-6) -> Any:
    return k_mhc.mhc_sinkhorn_bwd(logits, grad_out, num_iters=num_iters, eps=eps)


def mhc_post_fwd(comb: Any, res: Any, pmix: Any, xm: Any) -> Any:
    return k_mhc.mhc_post_fwd(comb, res, pmix, xm)


def mhc_pre_apply_mix(res: Any, pmix: Any) -> Any:
    return k_mhc.mhc_pre_apply_mix(res, pmix)


def mhc_pre_big_fuse(g_mul: Any, g_sqr: Any, m_sc: Any, m_ba: Any, res: Any) -> tuple[Any, Any, Any]:
    return k_mhc.mhc_pre_big_fuse(g_mul, g_sqr, m_sc, m_ba, res)


def conv2d(
    x: Any,
    w: Any,
    *,
    bias: Any | None = None,
    stride: int | tuple[int, int] = (1, 1),
    padding: int | tuple[int, int] = (0, 0),
    fuse_relu: bool = False,
) -> Any:
    return k_conv2d.conv2d_nchw(x, w, bias=bias, stride=stride, padding=padding, relu=fuse_relu)


__all__ = [
    "conv2d",
    "flash_attention",
    "flash_decode",
    "fused_moe",
    "gemm",
    "mhc_post_fwd",
    "mhc_pre_apply_mix",
    "mhc_pre_big_fuse",
    "mhc_sinkhorn",
    "mhc_sinkhorn_bwd",
    "sparse_attention_3in1",
    "sparse_attention_csr",
]
