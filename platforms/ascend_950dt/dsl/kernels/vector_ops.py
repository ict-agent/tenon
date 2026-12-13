"""General portable Triton+`tlx` vector, reduction, normalization, scan, and loss kernels."""

from __future__ import annotations

from typing import Any

import ascend950triton as a950
import ascend950triton.language as tl
from ascend950triton import jit, tlx


@jit
def vec_add_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    BLOCK: tl.constexpr = 4096,
    VECTOR_MODE: tl.constexpr = "simd",
    SIMT_THREADS: tl.constexpr = 256,
):
    tlx.vector_mode(VECTOR_MODE, simt_threads=SIMT_THREADS, vec_width=4)
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    y = tl.load(y_ptr + offs)
    tl.store(out_ptr + offs, x + y)


@jit
def softmax_row_kernel(
    x_ptr,
    out_ptr,
    BLOCK_N: tl.constexpr = 1024,
    SIMT_THREADS: tl.constexpr = 256,
):
    tlx.vector_mode("simt", simt_threads=SIMT_THREADS, vec_width=4)
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    base = row * BLOCK_N + cols
    x = tl.load(x_ptr + base).to(tl.float32)
    x_max = tl.max(x, axis=0)
    ex = tl.exp(x - x_max)
    denom = tl.sum(ex, axis=0)
    tl.store(out_ptr + base, ex / denom)


@jit
def rmsnorm_row_kernel(
    x_ptr,
    out_ptr,
    eps,
    BLOCK_N: tl.constexpr = 1024,
    SIMT_THREADS: tl.constexpr = 256,
):
    tlx.vector_mode("simt", simt_threads=SIMT_THREADS, vec_width=4)
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    base = row * BLOCK_N + cols
    x = tl.load(x_ptr + base).to(tl.float32)
    sq_sum = tl.sum(x * x, axis=0)
    inv_n = 1.0 / BLOCK_N
    inv_rms = tl.rsqrt(sq_sum * inv_n + eps)
    tl.store(out_ptr + base, x * inv_rms)


@jit
def layernorm_row_kernel(
    x_ptr,
    out_ptr,
    eps,
    BLOCK_N: tl.constexpr = 1024,
    SIMT_THREADS: tl.constexpr = 256,
):
    tlx.vector_mode("simt", simt_threads=SIMT_THREADS, vec_width=4)
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    base = row * BLOCK_N + cols
    x = tl.load(x_ptr + base).to(tl.float32)
    inv_n = 1.0 / BLOCK_N
    mean = tl.sum(x, axis=0) * inv_n
    diff = x - mean
    var = tl.sum(diff * diff, axis=0) * inv_n
    inv_std = tl.rsqrt(var + eps)
    tl.store(out_ptr + base, diff * inv_std)


@jit
def prefix_scan_row_kernel(
    x_ptr,
    out_ptr,
    BLOCK_N: tl.constexpr = 256,
    SIMT_THREADS: tl.constexpr = 256,
):
    tlx.vector_mode("simt", simt_threads=SIMT_THREADS, vec_width=4)
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    base = row * BLOCK_N + cols
    x = tl.load(x_ptr + base).to(tl.float32)
    y = tl.cumsum(x, axis=0)
    tl.store(out_ptr + base, y)


@jit
def fused_mse_loss_row_kernel(
    pred_ptr,
    target_ptr,
    out_ptr,
    BLOCK_N: tl.constexpr = 1024,
    SIMT_THREADS: tl.constexpr = 256,
):
    tlx.vector_mode("simt", simt_threads=SIMT_THREADS, vec_width=4)
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    base = row * BLOCK_N + cols
    pred = tl.load(pred_ptr + base).to(tl.float32)
    tgt = tl.load(target_ptr + base).to(tl.float32)
    diff = pred - tgt
    inv_n = 1.0 / BLOCK_N
    row_mse = tl.sum(diff * diff, axis=0) * inv_n
    tl.store(out_ptr + base, row_mse + 0.0 * diff)


def vec_add(x: Any, y: Any, *, vector_mode: str = "simd", simt_threads: int = 256, block: int = 4096) -> Any:
    import torch

    out = torch.empty_like(x)
    grid = (a950.cdiv(x.numel(), block),)
    vec_add_kernel[grid](x, y, out, BLOCK=block, VECTOR_MODE=vector_mode, SIMT_THREADS=simt_threads)
    return out


def softmax_row(x: Any, *, simt_threads: int = 256) -> Any:
    import torch

    rows, cols = x.shape
    out = torch.empty_like(x)
    softmax_row_kernel[(rows,)](x, out, BLOCK_N=cols, SIMT_THREADS=simt_threads)
    return out


def rmsnorm_row(x: Any, *, eps: float = 1e-6, simt_threads: int = 256) -> Any:
    import torch

    rows, cols = x.shape
    out = torch.empty_like(x)
    rmsnorm_row_kernel[(rows,)](x, out, float(eps), BLOCK_N=cols, SIMT_THREADS=simt_threads)
    return out


def layernorm_row(x: Any, *, eps: float = 1e-5, simt_threads: int = 256) -> Any:
    import torch

    rows, cols = x.shape
    out = torch.empty_like(x)
    layernorm_row_kernel[(rows,)](x, out, float(eps), BLOCK_N=cols, SIMT_THREADS=simt_threads)
    return out


def prefix_scan_row(x: Any, *, simt_threads: int = 256) -> Any:
    import torch

    rows, cols = x.shape
    out = torch.empty_like(x)
    prefix_scan_row_kernel[(rows,)](x, out, BLOCK_N=cols, SIMT_THREADS=simt_threads)
    return out


def fused_mse_loss_row(pred: Any, target: Any, *, simt_threads: int = 256) -> Any:
    import torch

    rows, cols = pred.shape
    out = torch.empty_like(pred)
    fused_mse_loss_row_kernel[(rows,)](pred, target, out, BLOCK_N=cols, SIMT_THREADS=simt_threads)
    return out


__all__ = [
    "vec_add_kernel",
    "softmax_row_kernel",
    "rmsnorm_row_kernel",
    "layernorm_row_kernel",
    "prefix_scan_row_kernel",
    "fused_mse_loss_row_kernel",
    "vec_add",
    "softmax_row",
    "rmsnorm_row",
    "layernorm_row",
    "prefix_scan_row",
    "fused_mse_loss_row",
]
