"""Flagship 01: General-purpose Triton+`tlx` GEMM kernels for Ascend 950DT (dav-3510).

Dense BF16/FP16 GEMM, Split-K skinny GEMM, and fused Bias+GELU / Bias+ReLU epilogue
GEMM expressed in standard Triton with optional L2 cache policy hints. All SRAM staging,
double buffering, Cube/Vector partitioning, and L0C->UB epilogue fusion are inferred
automatically by the Tenon MLIR compiler (`Ascend950SemanticLiftPass` + downstream passes).
"""

from __future__ import annotations

from typing import Any

import ascend950triton as a950
import ascend950triton.language as tl
from ascend950triton import jit, tlx


@jit
def gemm_dense_kernel(
    A_ptr,
    B_ptr,
    C_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SWIZZLE_M: tl.constexpr,
):
    A_ptr = tlx.l2_cache_hint(A_ptr, load_mode="notalloc_keep", swizzle_group_m=SWIZZLE_M)
    B_ptr = tlx.l2_cache_hint(B_ptr, load_mode="keep", swizzle_group_m=SWIZZLE_M)
    C_ptr = tlx.l2_cache_hint(C_ptr, store_mode="notalloc_pw")

    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = tl.cdiv(N, BN)
    num_pid_in_group = SWIZZLE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * SWIZZLE_M
    group_size_m = min(num_pid_m - first_pid_m, SWIZZLE_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_ptrs = A_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = B_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
    acc = tl.zeros((BM, BN), dtype=tl.float32)

    for k in range(0, K, BK):
        a_mask = (offs_m[:, None] < M) & ((k + offs_k[None, :]) < K)
        b_mask = ((k + offs_k[:, None]) < K) & (offs_n[None, :] < N)
        a = tl.load(a_ptrs, mask=a_mask, other=0.0)
        b = tl.load(b_ptrs, mask=b_mask, other=0.0)
        acc = tl.dot(a, b, acc=acc)
        a_ptrs += BK * stride_ak
        b_ptrs += BK * stride_bk

    c_ptrs = C_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(c_ptrs, acc, mask=c_mask)


@jit
def gemm_splitk_kernel(
    A_ptr,
    B_ptr,
    C_f32_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    A_ptr = tlx.l2_cache_hint(A_ptr, load_mode="keep", swizzle_group_m=4)
    B_ptr = tlx.l2_cache_hint(B_ptr, load_mode="keep", swizzle_group_m=4)

    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_k = tl.program_id(2)

    k_chunk = tl.cdiv(K, SPLIT_K)
    k_start = pid_k * k_chunk
    k_end = min(k_start + k_chunk, K)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)

    for k in range(k_start, k_end, BK):
        k_cur = k + offs_k
        a_mask = (offs_m[:, None] < M) & (k_cur[None, :] < k_end)
        b_mask = (k_cur[:, None] < k_end) & (offs_n[None, :] < N)
        a = tl.load(A_ptr + offs_m[:, None] * stride_am + k_cur[None, :] * stride_ak, mask=a_mask, other=0.0)
        b = tl.load(B_ptr + k_cur[:, None] * stride_bk + offs_n[None, :] * stride_bn, mask=b_mask, other=0.0)
        acc = tl.dot(a, b, acc=acc)

    c_ptrs = C_f32_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.atomic_add(c_ptrs, acc, mask=c_mask, sem="relaxed", scope="gpu")


@jit
def gemm_epilogue_kernel(
    A_ptr,
    B_ptr,
    Bias_ptr,
    C_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    ACT_GELU: tl.constexpr,
    ACT_RELU: tl.constexpr,
):
    A_ptr = tlx.l2_cache_hint(A_ptr, load_mode="notalloc_keep", swizzle_group_m=8)
    B_ptr = tlx.l2_cache_hint(B_ptr, load_mode="keep", swizzle_group_m=8)
    C_ptr = tlx.l2_cache_hint(C_ptr, store_mode="notalloc_pw")

    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_ptrs = A_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = B_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
    acc = tl.zeros((BM, BN), dtype=tl.float32)

    for k in range(0, K, BK):
        a_mask = (offs_m[:, None] < M) & ((k + offs_k[None, :]) < K)
        b_mask = ((k + offs_k[:, None]) < K) & (offs_n[None, :] < N)
        a = tl.load(a_ptrs, mask=a_mask, other=0.0)
        b = tl.load(b_ptrs, mask=b_mask, other=0.0)
        acc = tl.dot(a, b, acc=acc)
        a_ptrs += BK * stride_ak
        b_ptrs += BK * stride_bk

    x = acc
    if HAS_BIAS:
        bias = tl.load(Bias_ptr + offs_n, mask=(offs_n < N), other=0.0).to(tl.float32)
        x = x + bias[None, :]
    if ACT_GELU:
        inner = 0.7978845608 * (x + 0.044715 * x * x * x)
        x = 0.5 * x * (1.0 + tl.tanh(inner))
    if ACT_RELU:
        x = tl.maximum(x, 0.0)

    c_ptrs = C_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(c_ptrs, x, mask=c_mask)


_GEMM_DENSE_CACHE: dict[tuple[Any, ...], Any] = {}
_TORCH_MOD: Any = None


def gemm_dense(a: Any, b: Any, *, bm: int = 128, bn: int = 256, bk: int = 64, swizzle_m: int = 8) -> Any:
    global _TORCH_MOD
    torch = _TORCH_MOD
    if torch is None:
        import torch as _t
        _TORCH_MOD = torch = _t

    m, k = a.shape
    _, n = b.shape
    dt = a.dtype
    c = torch.empty((m, n), device=a.device, dtype=dt)
    sa0, sa1 = a.stride()
    sb0, sb1 = b.stride()
    ckey = (dt, b.dtype, bm, bn, bk, swizzle_m)
    ck = _GEMM_DENSE_CACHE.get(ckey)
    if ck is None:
        ck = gemm_dense_kernel.compile(
            a, b, c, m, n, k, sa0, sa1, sb0, sb1, n, 1,
            BM=bm, BN=bn, BK=bk, SWIZZLE_M=swizzle_m,
        )
        _GEMM_DENSE_CACHE[ckey] = ck
    grid_n = ((m + bm - 1) // bm) * ((n + bn - 1) // bn)
    ck.launch(grid_n, a, b, c, m, n, k, sa0, sa1, sb0, sb1, n, 1)
    return c


def gemm_splitk(a: Any, b: Any, *, bm: int = 64, bn: int = 128, bk: int = 64, split_k: int = 4) -> Any:
    import torch

    m, k = a.shape
    _, n = b.shape
    c = torch.zeros((m, n), device=a.device, dtype=a.dtype)
    grid = (a950.cdiv(m, bm), a950.cdiv(n, bn), split_k)
    gemm_splitk_kernel[grid](
        a, b, c, m, n, k, a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1),
        BM=bm, BN=bn, BK=bk, SPLIT_K=split_k,
    )
    return c


def gemm_bias_gelu(a: Any, b: Any, bias: Any, *, bm: int = 128, bn: int = 256, bk: int = 64) -> Any:
    import torch

    m, k = a.shape
    _, n = b.shape
    c = torch.empty((m, n), device=a.device, dtype=a.dtype)
    grid = (a950.cdiv(m, bm), a950.cdiv(n, bn))
    gemm_epilogue_kernel[grid](
        a, b, bias, c, m, n, k, a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1),
        BM=bm, BN=bn, BK=bk, HAS_BIAS=True, ACT_GELU=True, ACT_RELU=False,
    )
    return c


def gemm_bias_relu(a: Any, b: Any, bias: Any, *, bm: int = 128, bn: int = 256, bk: int = 64) -> Any:
    import torch

    m, k = a.shape
    _, n = b.shape
    c = torch.empty((m, n), device=a.device, dtype=a.dtype)
    grid = (a950.cdiv(m, bm), a950.cdiv(n, bn))
    gemm_epilogue_kernel[grid](
        a, b, bias, c, m, n, k, a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1),
        BM=bm, BN=bn, BK=bk, HAS_BIAS=True, ACT_GELU=False, ACT_RELU=True,
    )
    return c


__all__ = [
    "gemm_dense_kernel",
    "gemm_splitk_kernel",
    "gemm_epilogue_kernel",
    "gemm_dense",
    "gemm_splitk",
    "gemm_bias_gelu",
    "gemm_bias_relu",
]
