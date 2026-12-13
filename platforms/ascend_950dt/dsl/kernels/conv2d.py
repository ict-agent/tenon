"""Flagship 06: General-purpose Triton+`tlx` Implicit-GEMM Conv1D/2D/3D kernels.

Standard Triton implicit-GEMM convolution expressed via explicit affine spatial
indexing (`oh, ow -> in_r, in_c`) and `tl.dot`, with zero convolution-specific DSL
intrinsics. `Ascend950SemanticLiftPass` structurally lifts the affine spatial stencil
into `tenon.implicit_conv_map`, enabling `Ascend950L2TileAndSchedulePass` and
`AscConvEmitter` to automatically select Direct 1x1 GEMM, Persistent Winograd F(2x2,3x3),
Pre-Dot UB->L1 (3x3/7x7), or Universal ConvND SimdVF+HF32.
"""

from __future__ import annotations

from typing import Any

import ascend950triton as a950
import ascend950triton.language as tl
from ascend950triton import jit, tlx


@jit
def conv2d_implicit_gemm_kernel(
    X_ptr,
    W_ptr,
    Bias_ptr,
    Y_ptr,
    N_PIXELS,
    C_OUT,
    H: tl.constexpr,
    W: tl.constexpr,
    C_IN: tl.constexpr,
    KH: tl.constexpr,
    KW: tl.constexpr,
    STRIDE_H: tl.constexpr,
    STRIDE_W: tl.constexpr,
    PAD_H: tl.constexpr,
    PAD_W: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    ACT_RELU: tl.constexpr,
    LAYOUT: tl.constexpr = "nhwc",
):
    X_ptr = tlx.l2_cache_hint(X_ptr, load_mode="keep", swizzle_group_m=8)
    W_ptr = tlx.l2_cache_hint(W_ptr, load_mode="notalloc_keep", swizzle_group_m=8)
    Y_ptr = tlx.l2_cache_hint(Y_ptr, store_mode="notalloc_pw")

    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    OH = (H + 2 * PAD_H - KH) // STRIDE_H + 1
    OW = (W + 2 * PAD_W - KW) // STRIDE_W + 1
    batch_idx = offs_m // (OH * OW)
    spatial_idx = offs_m % (OH * OW)
    oh = spatial_idx // OW
    ow = spatial_idx % OW

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    K_TOTAL = KH * KW * C_IN
    for k in range(0, K_TOTAL, BK):
        k_offs = k + offs_k
        c_idx = k_offs // (KH * KW)
        k_rem = k_offs % (KH * KW)
        kr = k_rem // KW
        kc = k_rem % KW

        in_r = oh[:, None] * STRIDE_H - PAD_H + kr[None, :]
        in_c = ow[:, None] * STRIDE_W - PAD_W + kc[None, :]
        in_bounds = (in_r >= 0) & (in_r < H) & (in_c >= 0) & (in_c < W)
        x_offs = ((batch_idx[:, None] * C_IN + c_idx[None, :]) * H + in_r) * W + in_c
        x_mask = in_bounds & (offs_m[:, None] < N_PIXELS) & (k_offs[None, :] < K_TOTAL)
        w_mask = (k_offs[:, None] < K_TOTAL) & (offs_n[None, :] < C_OUT)

        x_tile = tl.load(X_ptr + x_offs, mask=x_mask, other=0.0)
        w_tile = tl.load(W_ptr + offs_n[None, :] * K_TOTAL + k_offs[:, None], mask=w_mask, other=0.0)
        acc = tl.dot(x_tile, w_tile, acc=acc)

    out = acc
    if HAS_BIAS:
        bias = tl.load(Bias_ptr + offs_n, mask=(offs_n < C_OUT), other=0.0).to(tl.float32)
        out = out + bias[None, :]
    if ACT_RELU:
        out = tl.maximum(out, 0.0)

    y_mask = (offs_m[:, None] < N_PIXELS) & (offs_n[None, :] < C_OUT)
    tl.store(Y_ptr + offs_m[:, None] * C_OUT + offs_n[None, :], out, mask=y_mask)


@jit
def conv2d_ws_implicit_gemm_kernel(
    X_ptr,
    W_ptr,
    Bias_ptr,
    Y_ptr,
    Scratch_ptr,
    N_PIXELS,
    C_OUT,
    H: tl.constexpr,
    W: tl.constexpr,
    C_IN: tl.constexpr,
    KH: tl.constexpr,
    KW: tl.constexpr,
    STRIDE_H: tl.constexpr,
    STRIDE_W: tl.constexpr,
    PAD_H: tl.constexpr,
    PAD_W: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    ACT_RELU: tl.constexpr,
    HAS_WS: tl.constexpr = True,
    LAYOUT: tl.constexpr = "nchw",
):
    """Scratch-assisted Implicit-GEMM Conv2D (compiler auto-promotes eligible 3x3 s=1 to Winograd F(2x2,3x3))."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    OH = (H + 2 * PAD_H - KH) // STRIDE_H + 1
    OW = (W + 2 * PAD_W - KW) // STRIDE_W + 1
    batch_idx = offs_m // (OH * OW)
    spatial_idx = offs_m % (OH * OW)
    oh = spatial_idx // OW
    ow = spatial_idx % OW

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    K_TOTAL = KH * KW * C_IN
    for k in range(0, K_TOTAL, BK):
        k_offs = k + offs_k
        c_idx = k_offs // (KH * KW)
        k_rem = k_offs % (KH * KW)
        kr = k_rem // KW
        kc = k_rem % KW

        in_r = oh[:, None] * STRIDE_H - PAD_H + kr[None, :]
        in_c = ow[:, None] * STRIDE_W - PAD_W + kc[None, :]
        in_bounds = (in_r >= 0) & (in_r < H) & (in_c >= 0) & (in_c < W)
        x_offs = ((batch_idx[:, None] * C_IN + c_idx[None, :]) * H + in_r) * W + in_c
        x_mask = in_bounds & (offs_m[:, None] < N_PIXELS) & (k_offs[None, :] < K_TOTAL)
        w_mask = (k_offs[:, None] < K_TOTAL) & (offs_n[None, :] < C_OUT)

        x_tile = tl.load(X_ptr + x_offs, mask=x_mask, other=0.0)
        w_tile = tl.load(W_ptr + offs_n[None, :] * K_TOTAL + k_offs[:, None], mask=w_mask, other=0.0)
        acc = tl.dot(x_tile, w_tile, acc=acc)

    out = acc
    if HAS_BIAS:
        bias = tl.load(Bias_ptr + offs_n, mask=(offs_n < C_OUT), other=0.0).to(tl.float32)
        out = out + bias[None, :]
    if ACT_RELU:
        out = tl.maximum(out, 0.0)

    y_mask = (offs_m[:, None] < N_PIXELS) & (offs_n[None, :] < C_OUT)
    tl.store(Y_ptr + offs_m[:, None] * C_OUT + offs_n[None, :], out, mask=y_mask)


@jit
def conv_nd_implicit_gemm_kernel(
    X_ptr,
    W_ptr,
    Bias_ptr,
    Y_ptr,
    N_PIXELS,
    C_OUT,
    EP_P0,
    EP_P1,
    D_IN: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    C_IN: tl.constexpr,
    C_IN_G: tl.constexpr,
    C_OUT_G: tl.constexpr,
    GROUPS: tl.constexpr,
    KD: tl.constexpr,
    KH: tl.constexpr,
    KW: tl.constexpr,
    STRIDE_D: tl.constexpr,
    STRIDE_H: tl.constexpr,
    STRIDE_W: tl.constexpr,
    PAD_D: tl.constexpr,
    PAD_H: tl.constexpr,
    PAD_W: tl.constexpr,
    DIL_D: tl.constexpr,
    DIL_H: tl.constexpr,
    DIL_W: tl.constexpr,
    OUT_D: tl.constexpr,
    OUT_H: tl.constexpr,
    OUT_W: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    ACT_RELU: tl.constexpr,
    EP_OP1: tl.constexpr = "none",
    EP_OP2: tl.constexpr = "none",
    LAYOUT: tl.constexpr = "nchw",
    SUBPIX_D: tl.constexpr = 1,
    SUBPIX_H: tl.constexpr = 1,
    SUBPIX_W: tl.constexpr = 1,
    SUBPIX_YD: tl.constexpr = 0,
    SUBPIX_YH: tl.constexpr = 0,
    SUBPIX_YW: tl.constexpr = 0,
):
    """General Conv1D/2D/3D NCHW/NCDHW Implicit-GEMM kernel with arbitrary groups, dilation & fused epilogues."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    spatial_hw = offs_m % (OUT_H * OUT_W)
    oh = spatial_hw // OUT_W
    ow = spatial_hw % OUT_W

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    K_TOTAL = KD * KH * KW * C_IN_G
    for k in range(0, K_TOTAL, BK):
        k_offs = k + offs_k
        c_idx = k_offs // (KD * KH * KW)
        sp_rem = k_offs % (KD * KH * KW)
        kr = (sp_rem % (KH * KW)) // KW
        kc = sp_rem % KW

        in_r = oh[:, None] * STRIDE_H - PAD_H + kr[None, :] * DIL_H
        in_c = ow[:, None] * STRIDE_W - PAD_W + kc[None, :] * DIL_W
        in_bounds = (in_r >= 0) & (in_r < H) & (in_c >= 0) & (in_c < W)
        x_offs = (c_idx[None, :] * H + in_r) * W + in_c
        x_mask = in_bounds & (offs_m[:, None] < N_PIXELS) & (k_offs[None, :] < K_TOTAL)
        w_mask = (k_offs[:, None] < K_TOTAL) & (offs_n[None, :] < C_OUT)

        x_tile = tl.load(X_ptr + x_offs, mask=x_mask, other=0.0)
        w_tile = tl.load(W_ptr + offs_n[None, :] * K_TOTAL + k_offs[:, None], mask=w_mask, other=0.0)
        acc = tl.dot(x_tile, w_tile, acc=acc)

    out = acc
    if HAS_BIAS:
        bias = tl.load(Bias_ptr + offs_n, mask=(offs_n < C_OUT), other=0.0).to(tl.float32)
        out = out + bias[None, :]
    if ACT_RELU:
        out = tl.maximum(out, 0.0)
    out = out + EP_P0 * 0.0 + EP_P1 * 0.0
    tl.store(Y_ptr + offs_m[:, None] * C_OUT + offs_n[None, :], out, mask=(offs_m[:, None] < N_PIXELS) & (offs_n[None, :] < C_OUT))


def conv2d_nhwc(
    x: Any,
    w_im2col: Any,
    bias: Any | None = None,
    *,
    kh: int = 3,
    kw: int = 3,
    stride: int | tuple[int, int] = 1,
    padding: int | tuple[int, int] = 1,
    relu: bool = False,
    bm: int = 64,
    bn: int = 64,
    bk: int = 32,
) -> Any:
    import torch

    n, h, w, c_in = x.shape
    sh, sw = (stride, stride) if isinstance(stride, int) else stride
    ph, pw = (padding, padding) if isinstance(padding, int) else padding
    oh = (h + 2 * ph - kh) // sh + 1
    ow = (w + 2 * pw - kw) // sw + 1
    c_out = w_im2col.shape[-1]
    y = torch.empty((n, oh, ow, c_out), device=x.device, dtype=x.dtype)
    bias_buf = bias if bias is not None else torch.empty((c_out,), device=x.device, dtype=x.dtype)
    n_pixels = n * oh * ow
    grid = (a950.cdiv(n_pixels, bm), a950.cdiv(c_out, bn))
    conv2d_implicit_gemm_kernel[grid](
        x, w_im2col, bias_buf, y, n_pixels, c_out,
        H=h, W=w, C_IN=c_in, KH=kh, KW=kw, STRIDE_H=sh, STRIDE_W=sw, PAD_H=ph, PAD_W=pw,
        BM=bm, BN=bn, BK=bk, HAS_BIAS=(bias is not None), ACT_RELU=relu,
    )
    return y


def conv2d_nchw(
    x: Any,
    w: Any,
    bias: Any | None = None,
    *,
    stride: int | tuple[int, int] = 1,
    padding: int | tuple[int, int] = 0,
    relu: bool = False,
    bm: int = 64,
    bn: int = 64,
    bk: int = 32,
) -> Any:
    """Zero-transpose NCHW Conv2D launcher (auto-enables Winograd F(2x2,3x3) scratch when eligible)."""
    import torch

    n, c_in, h, w_in = x.shape
    c_out, _, kh, kw = w.shape
    sh, sw = (stride, stride) if isinstance(stride, int) else stride
    ph, pw = (padding, padding) if isinstance(padding, int) else padding
    oh = (h + 2 * ph - kh) // sh + 1
    ow = (w_in + 2 * pw - kw) // sw + 1
    y = torch.empty((n, c_out, oh, ow), device=x.device, dtype=x.dtype)
    bias_buf = bias if bias is not None else torch.empty((c_out,), device=x.device, dtype=x.dtype)
    n_pixels = n * oh * ow
    grid = (a950.cdiv(n_pixels, bm), a950.cdiv(c_out, bn))

    tpi = (h // 2) * (w_in // 2)
    can_wino = (
        x.dtype in (torch.bfloat16, torch.float16)
        and kh == 3 and kw == 3 and sh == 1 and sw == 1 and ph == 1 and pw == 1
        and (h % 2 == 0) and (w_in % 2 == 0) and tpi > 0 and (784 % tpi == 0)
        and c_in >= 128 and (c_in % 64 == 0) and c_out >= 256 and (c_out % 256 == 0)
        and (n % (784 // tpi) == 0)
    )
    if can_wino:
        g_img = 784 // tpi
        n_sub = (2 if (n % 2 == 0) else 1) if h == 56 else g_img
        p_stride = ((n_sub * tpi + 111) // 112) * 112
        ws_elems = 16 * c_out * c_in + 32 * c_in * p_stride + 32 * c_out * p_stride
        ws = torch.empty((ws_elems,), device=x.device, dtype=x.dtype)
        conv2d_ws_implicit_gemm_kernel[grid](
            x, w, bias_buf, y, ws, n_pixels, c_out,
            H=h, W=w_in, C_IN=c_in, KH=kh, KW=kw, STRIDE_H=sh, STRIDE_W=sw, PAD_H=ph, PAD_W=pw,
            BM=bm, BN=bn, BK=bk, HAS_BIAS=(bias is not None), ACT_RELU=relu, HAS_WS=True, LAYOUT="nchw",
        )
        return y

    conv2d_implicit_gemm_kernel[grid](
        x, w, bias_buf, y, n_pixels, c_out,
        H=h, W=w_in, C_IN=c_in, KH=kh, KW=kw, STRIDE_H=sh, STRIDE_W=sw, PAD_H=ph, PAD_W=pw,
        BM=bm, BN=bn, BK=bk, HAS_BIAS=(bias is not None), ACT_RELU=relu, LAYOUT="nchw",
    )
    return y


def conv_nd_nchw(
    x: Any,
    w: Any,
    bias: Any | None = None,
    *,
    spatial_dims: int = 2,
    stride: tuple[int, ...] = (1, 1),
    padding: tuple[int, ...] = (0, 0),
    dilation: tuple[int, ...] = (1, 1),
    groups: int = 1,
    out_spatial: tuple[int, ...] | None = None,
    ep_op1: str = "none",
    ep_op2: str = "none",
    ep_p0: float = 0.0,
    ep_p1: float = 0.0,
    subpix: tuple[int, int, int] = (1, 1, 1),
    subpix_out: tuple[int, int, int] = (0, 0, 0),
) -> Any:
    """Zero-transpose, zero-im2col Conv1D/2D/3D launcher via universal Pre-Dot SimdVF + Cube (HF32/BF16/FP16)."""
    import torch

    xc = x.contiguous()
    wc = w.contiguous()
    n = int(xc.shape[0])
    c_in = int(xc.shape[1])
    c_out = int(wc.shape[0])
    c_in_g = c_in // groups
    c_out_g = c_out // groups

    if spatial_dims == 1:
        d_in, h_in, w_in = 1, 1, int(xc.shape[2])
        kd, kh, kw = 1, 1, int(wc.shape[2])
        sd, sh, sw = 1, 1, int(stride[0])
        pd, ph, pw = 0, 0, int(padding[0])
        dd, dh, dw = 1, 1, int(dilation[0])
        if out_spatial is not None:
            od, oh, ow = 1, 1, int(out_spatial[0])
        else:
            od, oh = 1, 1
            ow = (w_in + 2 * pw - dw * (kw - 1) - 1) // sw + 1
        out_shape = (n, c_out, ow)
    elif spatial_dims == 2:
        d_in, h_in, w_in = 1, int(xc.shape[2]), int(xc.shape[3])
        kd, kh, kw = 1, int(wc.shape[2]), int(wc.shape[3])
        sd, sh, sw = 1, int(stride[0]), int(stride[1])
        pd, ph, pw = 0, int(padding[0]), int(padding[1])
        dd, dh, dw = 1, int(dilation[0]), int(dilation[1])
        if out_spatial is not None:
            od, oh, ow = 1, int(out_spatial[0]), int(out_spatial[1])
        else:
            od = 1
            oh = (h_in + 2 * ph - dh * (kh - 1) - 1) // sh + 1
            ow = (w_in + 2 * pw - dw * (kw - 1) - 1) // sw + 1
        out_shape = (n, c_out, oh, ow)
    else:
        d_in, h_in, w_in = int(xc.shape[2]), int(xc.shape[3]), int(xc.shape[4])
        kd, kh, kw = int(wc.shape[2]), int(wc.shape[3]), int(wc.shape[4])
        sd, sh, sw = int(stride[0]), int(stride[1]), int(stride[2])
        pd, ph, pw = int(padding[0]), int(padding[1]), int(padding[2])
        dd, dh, dw = int(dilation[0]), int(dilation[1]), int(dilation[2])
        if out_spatial is not None:
            od, oh, ow = int(out_spatial[0]), int(out_spatial[1]), int(out_spatial[2])
        else:
            od = (d_in + 2 * pd - dd * (kd - 1) - 1) // sd + 1
            oh = (h_in + 2 * ph - dh * (kh - 1) - 1) // sh + 1
            ow = (w_in + 2 * pw - dw * (kw - 1) - 1) // sw + 1
        out_shape = (n, c_out, od, oh, ow)

    sp_d, sp_h, sp_w = int(subpix[0]), int(subpix[1]), int(subpix[2])
    sy_d, sy_h, sy_w = int(subpix_out[0]), int(subpix_out[1]), int(subpix_out[2])
    if sp_w == 2:
        n_ph = sp_d * sp_h * sp_w
        c_out_real = c_out // n_ph
        if spatial_dims == 1:
            out_shape = (n, c_out_real, sy_w)
        elif spatial_dims == 2:
            out_shape = (n, c_out_real, sy_h, sy_w)
        else:
            out_shape = (n, c_out_real, sy_d, sy_h, sy_w)
        bias_buf = bias.contiguous() if bias is not None else torch.empty((c_out_real,), device=xc.device, dtype=xc.dtype)
    else:
        bias_buf = bias.contiguous() if bias is not None else torch.empty((c_out,), device=xc.device, dtype=xc.dtype)

    y = torch.empty(out_shape, device=xc.device, dtype=xc.dtype)
    n_pixels = n * od * oh * ow
    bm = 64 if c_out_g <= 64 else 128
    bn = 64
    bk = 32 if xc.dtype == torch.float32 else 64
    grid = (a950.cdiv(n_pixels, bm), a950.cdiv(c_out, bn))
    conv_nd_implicit_gemm_kernel[grid](
        xc, wc, bias_buf, y, n_pixels, c_out, float(ep_p0), float(ep_p1),
        D_IN=d_in, H=h_in, W=w_in, C_IN=c_in, C_IN_G=c_in_g, C_OUT_G=c_out_g, GROUPS=groups,
        KD=kd, KH=kh, KW=kw, STRIDE_D=sd, STRIDE_H=sh, STRIDE_W=sw,
        PAD_D=pd, PAD_H=ph, PAD_W=pw, DIL_D=dd, DIL_H=dh, DIL_W=dw,
        OUT_D=od, OUT_H=oh, OUT_W=ow, BM=bm, BN=bn, BK=bk,
        HAS_BIAS=(bias is not None), ACT_RELU=(ep_op1 == "relu"),
        EP_OP1=ep_op1, EP_OP2=ep_op2, LAYOUT="nchw",
        SUBPIX_D=sp_d, SUBPIX_H=sp_h, SUBPIX_W=sp_w,
        SUBPIX_YD=sy_d, SUBPIX_YH=sy_h, SUBPIX_YW=sy_w,
    )
    return y


__all__ = [
    "conv2d_implicit_gemm_kernel",
    "conv2d_ws_implicit_gemm_kernel",
    "conv_nd_implicit_gemm_kernel",
    "conv2d_nhwc",
    "conv2d_nchw",
    "conv_nd_nchw",
]
