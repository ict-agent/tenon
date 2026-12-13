"""Native FP8, MXFP8, and MXFP4 GEMM kernels for Ascend 950DT (dav-3510).

Written in clean general-purpose Triton (`tl.dot` on `tl.float8e4m3fn` / `tl.float8e5m2`,
and standard Triton 3.x `tl.dot_scaled` for micro-scaled MXFP8 and MXFP4 with E8M0 scales).
The Tenon MLIR compiler automatically lowers these to dav-3510 native `asc_mmad` (865 TF peak)
and `asc_mmad_mx` + `L0A_MX`/`L0B_MX` ping-pong (865 TF MXFP8 / 1,730 TF MXFP4 peak).
"""

from __future__ import annotations

from typing import Any

import ascend950triton as a950
import ascend950triton.language as tl
import ascend950triton.tlx as tlx
from ascend950triton import jit


@jit
def gemm_fp8_kernel(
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
    A_ptr = tlx.l2_cache_hint(A_ptr, load_mode="keep", swizzle_group_m=SWIZZLE_M)
    B_ptr = tlx.l2_cache_hint(B_ptr, load_mode="stream", swizzle_group_m=SWIZZLE_M)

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

    c_ptrs = C_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(c_ptrs, acc, mask=c_mask)


@jit
def gemm_mxfp8_kernel(
    A_ptr,
    B_ptr,
    SA_ptr,
    SB_ptr,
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
    A_ptr = tlx.l2_cache_hint(A_ptr, load_mode="keep", swizzle_group_m=SWIZZLE_M)
    B_ptr = tlx.l2_cache_hint(B_ptr, load_mode="stream", swizzle_group_m=SWIZZLE_M)

    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    offs_ks = tl.arange(0, BK // 32)

    a_ptrs = A_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = B_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
    acc = tl.zeros((BM, BN), dtype=tl.float32)

    for k in range(0, K, BK):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        sa = tl.load(SA_ptr + offs_m[:, None] * (K // 32) + (k // 32) + offs_ks[None, :])
        sb = tl.load(SB_ptr + offs_n[:, None] * (K // 32) + (k // 32) + offs_ks[None, :])
        acc = tl.dot_scaled(a, sa, "e4m3", b, sb, "e4m3", acc=acc)
        a_ptrs += BK * stride_ak
        b_ptrs += BK * stride_bk

    c_ptrs = C_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(c_ptrs, acc, mask=c_mask)


@jit
def gemm_mxfp4_kernel(
    A_ptr,
    B_ptr,
    SA_ptr,
    SB_ptr,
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
    A_ptr = tlx.l2_cache_hint(A_ptr, load_mode="keep", swizzle_group_m=SWIZZLE_M)
    B_ptr = tlx.l2_cache_hint(B_ptr, load_mode="stream", swizzle_group_m=SWIZZLE_M)

    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_kb = tl.arange(0, BK // 2)
    offs_ks = tl.arange(0, BK // 32)

    a_ptrs = A_ptr + offs_m[:, None] * stride_am + offs_kb[None, :] * stride_ak
    b_ptrs = B_ptr + offs_kb[:, None] * stride_bk + offs_n[None, :] * stride_bn
    acc = tl.zeros((BM, BN), dtype=tl.float32)

    for k in range(0, K, BK):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        sa = tl.load(SA_ptr + offs_m[:, None] * (K // 32) + (k // 32) + offs_ks[None, :])
        sb = tl.load(SB_ptr + offs_n[:, None] * (K // 32) + (k // 32) + offs_ks[None, :])
        acc = tl.dot_scaled(a, sa, "e2m1", b, sb, "e2m1", acc=acc)
        a_ptrs += (BK // 2) * stride_ak
        b_ptrs += (BK // 2) * stride_bk

    c_ptrs = C_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(c_ptrs, acc, mask=c_mask)


def pack_mx_scales(scale_raw: Any) -> Any:
    """Pack logical E8M0 scale matrix `[D, K // 32]` into dav-3510 hardware fractal `[D // 16, K // 64, 16, 2]`."""
    d, ks = scale_raw.shape
    if d % 16 != 0 or ks % 2 != 0:
        raise ValueError(f"MX scale shape must be multiple of (16, 2), got {(d, ks)}")
    return scale_raw.view(d // 16, 16, ks // 2, 2).permute(0, 2, 1, 3).contiguous()


def gemm_fp8(
    a: Any,
    b: Any,
    *,
    out_dtype: Any = None,
    bm: int = 256,
    bn: int = 256,
    bk: int = 256,
    swizzle_m: int = 4,
) -> Any:
    import torch

    m, k = a.shape
    k2, n = b.shape
    if k != k2:
        raise AssertionError(f"K mismatch: {k} vs {k2}")
    c = torch.empty((m, n), device=a.device, dtype=(out_dtype or torch.bfloat16))
    sa0, sa1 = a.stride()
    sb0, sb1 = b.stride()
    sc0, sc1 = c.stride()
    grid = (a950.cdiv(m, bm), a950.cdiv(n, bn))
    gemm_fp8_kernel[grid](
        a, b, c, m, n, k, sa0, sa1, sb0, sb1, sc0, sc1,
        BM=bm, BN=bn, BK=bk, SWIZZLE_M=swizzle_m,
    )
    return c


def gemm_mxfp8(
    a: Any,
    b: Any,
    sa_frac: Any,
    sb_frac: Any,
    *,
    out_dtype: Any = None,
    bm: int = 256,
    bn: int = 256,
    bk: int = 256,
    swizzle_m: int = 4,
) -> Any:
    import torch

    m, k = a.shape
    k2, n = b.shape
    if k != k2:
        raise AssertionError(f"K mismatch: {k} vs {k2}")
    c = torch.empty((m, n), device=a.device, dtype=(out_dtype or torch.bfloat16))
    sa0, sa1 = a.stride()
    sb0, sb1 = b.stride()
    sc0, sc1 = c.stride()
    grid = (a950.cdiv(m, bm), a950.cdiv(n, bn))
    gemm_mxfp8_kernel[grid](
        a, b, sa_frac, sb_frac, c, m, n, k, sa0, sa1, sb0, sb1, sc0, sc1,
        BM=bm, BN=bn, BK=bk, SWIZZLE_M=swizzle_m,
    )
    return c


def gemm_mxfp4(
    a_packed: Any,
    b_t_packed: Any,
    sa_frac: Any,
    sb_frac: Any,
    *,
    out_dtype: Any = None,
    bm: int = 256,
    bn: int = 256,
    bk: int = 512,
    swizzle_m: int = 4,
) -> Any:
    """MXFP4 GEMM: `a_packed` `[M, K//2]` uint8, `b_t_packed` `[N, K//2]` uint8 (K-contiguous), E8M0 scales."""
    import torch

    m, k_half = a_packed.shape
    n, k_half2 = b_t_packed.shape
    if k_half != k_half2:
        raise AssertionError(f"K/2 mismatch: {k_half} vs {k_half2}")
    k = k_half * 2
    c = torch.empty((m, n), device=a_packed.device, dtype=(out_dtype or torch.bfloat16))
    sa0, sa1 = a_packed.stride()
    # B is [N, K/2] K-contiguous -> logical [K/2, N] has stride_bk=1, stride_bn=K/2
    sb_k, sb_n = b_t_packed.stride(1), b_t_packed.stride(0)
    sc0, sc1 = c.stride()
    grid = (a950.cdiv(m, bm), a950.cdiv(n, bn))
    gemm_mxfp4_kernel[grid](
        a_packed, b_t_packed, sa_frac, sb_frac, c, m, n, k, sa0, sa1, sb_k, sb_n, sc0, sc1,
        BM=bm, BN=bn, BK=bk, SWIZZLE_M=swizzle_m,
    )
    return c


__all__ = [
    "gemm_fp8_kernel",
    "gemm_mxfp8_kernel",
    "gemm_mxfp4_kernel",
    "pack_mx_scales",
    "gemm_fp8",
    "gemm_mxfp8",
    "gemm_mxfp4",
]
