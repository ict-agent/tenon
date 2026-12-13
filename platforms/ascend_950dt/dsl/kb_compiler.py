"""Lower supported PyTorch FX inference graphs to the Ascend 950DT JIT.

Call compile_fx_module on an eval-mode module with fixed parameters.
The returned callable specializes its kernels on demand.
"""

from __future__ import annotations

import math
import operator
from typing import Any, Callable, NamedTuple

import torch
import torch.fx as fx
import torch.nn as nn

import kb_primitives as kbp
from ascend950triton import driver
from ascend950triton.jit import get_compiled_trace
from kernels import conv2d as k_conv2d
from kernels import flash_attention as k_fa
from kernels import gemm as k_gemm


class _ReduceValuesIndices(NamedTuple):
    values: Any
    indices: Any


class CompilerGapError(NotImplementedError):
    """Report a graph operation or parameter the compiler cannot lower."""

    def __init__(self, category: str, detail: str) -> None:
        self.category = category
        self.detail = detail
        super().__init__(f"[{category}] {detail}")


def get_dispatch_count() -> int:
    return int(driver.dispatch_count())


def reset_dispatch_count() -> None:
    driver.reset_dispatch_count()


def get_last_telemetry() -> dict[str, Any]:
    tr = get_compiled_trace()
    if tr:
        return dict(tr[-1].telemetry)
    hist = driver.get_telemetry_history()
    if hist:
        return hist[-1].to_dict()
    return {}


def _is_tensor(v: Any) -> bool:
    return isinstance(v, torch.Tensor)


def _to_tuple(val: Any, ndim: int) -> tuple[int, ...]:
    if isinstance(val, int):
        return (val,) * ndim
    return tuple(int(v) for v in val)


def _fn_name(target: Any) -> str:
    if isinstance(target, str):
        return target
    return getattr(target, "__name__", str(target))


def _normalize_dims(dim: Any, ndim: int) -> tuple[int, ...] | None:
    if dim is None:
        return None
    if isinstance(dim, int):
        return (dim % ndim,)
    return tuple(int(d) % ndim for d in dim)


def _eval_binary(op_name: str, a: Any, b: Any) -> Any:
    if not _is_tensor(a) and not _is_tensor(b):
        if op_name == "add":
            return a + b
        if op_name == "sub":
            return a - b
        if op_name in ("mul", "multiply"):
            return a * b
        if op_name in ("truediv", "div"):
            return a / b
        if op_name == "floordiv":
            return a // b
        if op_name == "pow":
            return a ** b
        raise CompilerGapError("scalar_op", f"unsupported scalar binary op {op_name}")

    # Tensor op Scalar / Scalar op Tensor
    if _is_tensor(a) and not _is_tensor(b):
        s = float(b)
        if op_name == "add":
            return kbp._launch_elem_1(kbp.kb_add_scalar_kernel, a, s)
        if op_name == "sub":
            return kbp._launch_elem_1(kbp.kb_add_scalar_kernel, a, -s)
        if op_name in ("mul", "multiply"):
            return kbp._launch_elem_1(kbp.kb_mul_scalar_kernel, a, s)
        if op_name in ("truediv", "div"):
            return kbp._launch_elem_1(kbp.kb_mul_scalar_kernel, a, 1.0 / s)
        if op_name == "pow":
            if s == 2.0:
                return kbp._launch_elem_1(kbp.kb_square_kernel, a)
            if s == 3.0:
                return kbp._launch_elem_1(kbp.kb_cube_kernel, a)
            if s == 0.5:
                return kbp._launch_elem_1(kbp.kb_sqrt_kernel, a)
            raise CompilerGapError("pow_general", f"non-integer/general pow exponent {s} not yet in vector emitter")
    if not _is_tensor(a) and _is_tensor(b):
        s = float(a)
        if op_name == "add":
            return kbp._launch_elem_1(kbp.kb_add_scalar_kernel, b, s)
        if op_name == "sub":
            return kbp._launch_elem_1(kbp.kb_rsub_scalar_kernel, b, s)
        if op_name in ("mul", "multiply"):
            return kbp._launch_elem_1(kbp.kb_mul_scalar_kernel, b, s)
        if op_name in ("truediv", "div"):
            inv = kbp._launch_elem_1(kbp.kb_mul_scalar_kernel, b, 1.0)
            ones = torch.ones((1,), device=b.device, dtype=b.dtype)
            return kbp._launch_elem_2(kbp.kb_div_kernel, kbp._launch_elem_1(kbp.kb_mul_scalar_kernel, ones, s), inv)

    # Tensor op Tensor: support FP32 * bool mask natively via int8 view
    if op_name in ("mul", "multiply"):
        if a.dtype == torch.float32 and b.dtype == torch.bool:
            return kbp.mask_mul_bool(a, b)
        if b.dtype == torch.float32 and a.dtype == torch.bool:
            return kbp.mask_mul_bool(b, a)
    if a.dtype != torch.float32 or b.dtype != torch.float32:
        if a.dtype == b.dtype and a.dtype in (torch.bfloat16, torch.float16) and op_name in ("add", "sub", "mul", "multiply", "truediv", "div"):
            pass
        else:
            raise CompilerGapError(
                "mixed_or_bool_dtype",
                f"binary {op_name} with dtypes ({a.dtype}, {b.dtype}) requires mixed-dtype lowering in AscVectorEmitter",
            )
    if op_name == "add":
        return kbp._launch_elem_2(kbp.kb_add_kernel if a.dtype == torch.float32 else kbp.kb_add_simt_kernel, a, b)
    if op_name == "sub":
        return kbp._launch_elem_2(kbp.kb_sub_kernel, a, b)
    if op_name in ("mul", "multiply"):
        return kbp._launch_elem_2(kbp.kb_mul_kernel, a, b)
    if op_name in ("truediv", "div"):
        return kbp._launch_elem_2(kbp.kb_div_kernel, a, b)
    raise CompilerGapError("binary_op", f"unsupported binary op {op_name}")



def _pad2d_align(t: torch.Tensor, align_m: int, align_n: int) -> torch.Tensor:
    m, n = int(t.shape[0]), int(t.shape[1])
    mp = ((m + align_m - 1) // align_m) * align_m
    np = ((n + align_n - 1) // align_n) * align_n
    if mp == m and np == n:
        return t.contiguous()
    buf = torch.zeros((mp, np), device=t.device, dtype=t.dtype)
    buf[:m, :n].copy_(t)
    return buf


def matmul_general(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    act: str | None = None,
) -> torch.Tensor:
    """General 2D/3D/4D/BMM/GEMV/Linear contraction with fused Fixpipe ReLU / Bias+GELU epilogues."""
    if a.dtype not in (torch.float32, torch.bfloat16, torch.float16) or b.dtype != a.dtype:
        raise CompilerGapError(
            "cube_unsupported_dtype",
            f"matmul shapes=({tuple(a.shape)}, {tuple(b.shape)}) dtypes=({a.dtype}, {b.dtype}) unsupported",
        )

    def _mm2d(x2: torch.Tensor, y2: torch.Tensor) -> torch.Tensor:
        if x2.dtype == torch.float32:
            use_fix_relu = (act == "relu") and (bias is None)
            c = kbp.fp32_matmul(x2, y2, relu=use_fix_relu)
            if bias is not None:
                c = kbp._launch_elem_2(kbp.kb_add_kernel, c, bias)
            if act == "relu" and not use_fix_relu:
                c = kbp._launch_elem_1(kbp.kb_relu_kernel, c)
            elif act == "gelu":
                c = kbp._launch_elem_1(kbp.kb_gelu_kernel, c)
            return c
        m0 = int(x2.shape[0])
        _, n0 = int(y2.shape[0]), int(y2.shape[1])
        xc = x2 if (x2.stride(1) == 1 or x2.stride(0) == 1) else x2.contiguous()
        yc = y2 if (y2.stride(1) == 1 or y2.stride(0) == 1) else y2.contiguous()
        if act == "gelu" and bias is not None:
            bm, bn, bk = (128, 256, 64) if (m0 >= 128 and n0 >= 256) else (128, 128, 64)
            return k_gemm.gemm_bias_gelu(xc.contiguous(), yc.contiguous(), bias.contiguous(), bm=bm, bn=bn, bk=bk)
        bm, bn, bk = (256, 256, 64) if (m0 >= 256 and n0 >= 256) else ((128, 256, 64) if (m0 >= 128 and n0 >= 256) else (128, 128, 64))
        c = k_gemm.gemm_dense(xc, yc, bm=bm, bn=bn, bk=bk, swizzle_m=4)
        if bias is not None:
            c = kbp._launch_elem_2(kbp.kb_add_simt_kernel, c, bias)
        if act == "relu":
            c = kbp._launch_elem_1(kbp.kb_relu_kernel, c)
        elif act == "gelu":
            c = kbp._launch_elem_1(kbp.kb_gelu_kernel, c)
        return c

    # Handle 1D RHS (GEMV)
    rhs_1d = b.ndim == 1
    b_mat = b.unsqueeze(-1) if rhs_1d else b
    if a.ndim == 2 and b_mat.ndim == 2:
        out = _mm2d(a, b_mat)
        return out.squeeze(-1) if rhs_1d else out
    if a.ndim >= 3 and b_mat.ndim == 2:
        lead = tuple(int(s) for s in a.shape[:-1])
        out2d = _mm2d(a.reshape((-1, a.shape[-1])), b_mat)
        out = out2d.reshape((*lead, int(b_mat.shape[-1])))
        return out.squeeze(-1) if rhs_1d else out
    if a.ndim >= 3 and b_mat.ndim >= 3 and tuple(a.shape[:-2]) == tuple(b_mat.shape[:-2]):
        lead = tuple(int(s) for s in a.shape[:-2])
        bsz = math.prod(lead)
        a3 = a.reshape((bsz, int(a.shape[-2]), int(a.shape[-1])))
        b3 = b_mat.reshape((bsz, int(b_mat.shape[-2]), int(b_mat.shape[-1])))
        if a.dtype == b_mat.dtype and bsz >= 2 and bias is None and act is None:
            out3 = kbp.bmm_general(a3, b3)
        else:
            out3 = torch.empty((bsz, int(a.shape[-2]), int(b_mat.shape[-1])), device=a.device, dtype=a.dtype)
            for bi in range(bsz):
                out3[bi].copy_(_mm2d(a3[bi], b3[bi]))
        out = out3.reshape((*lead, int(a.shape[-2]), int(b_mat.shape[-1])))
        return out.squeeze(-1) if rhs_1d else out
    raise CompilerGapError("matmul_nd_broadcast", f"ND broadcast matmul ({tuple(a.shape)}, {tuple(b.shape)})")


def _eval_einsum(eq: str, *tensors: torch.Tensor) -> torch.Tensor:
    """General 2-operand tensor contraction einsum lowered via permute/reshape + matmul_general."""
    if len(tensors) != 2 or "->" not in eq or "," not in eq:
        raise CompilerGapError("einsum_general", f"einsum('{eq}') requires general contraction lowering")
    lhs_str, out_str = eq.replace(" ", "").split("->", 1)
    a_sub, b_sub = lhs_str.split(",", 1)
    if "..." in a_sub or "..." in b_sub or "..." in out_str:
        raise CompilerGapError("einsum_general", f"ellipsis einsum('{eq}') not yet mapped")
    if len(set(a_sub)) != len(a_sub) or len(set(b_sub)) != len(b_sub) or len(set(out_str)) != len(out_str):
        raise CompilerGapError("einsum_general", f"repeated-index einsum('{eq}') not yet mapped")
    a, b = tensors
    set_a, set_b, set_o = set(a_sub), set(b_sub), set(out_str)
    batch = [ch for ch in out_str if ch in set_a and ch in set_b]
    contract = [ch for ch in a_sub if ch in set_b and ch not in set_o]
    free_a = [ch for ch in a_sub if ch not in set_b and ch in set_o]
    free_b = [ch for ch in b_sub if ch not in set_a and ch in set_o]
    if (
        not contract
        or set(batch + free_a + contract) != set_a
        or set(batch + free_b + contract) != set_b
        or set(batch + free_a + free_b) != set_o
    ):
        raise CompilerGapError("einsum_general", f"non-GEMM einsum('{eq}') not yet mapped")
    a_p = a.permute([a_sub.index(c) for c in (batch + free_a + contract)]).contiguous()
    b_p = b.permute([b_sub.index(c) for c in (batch + contract + free_b)]).contiguous()
    b_shape = tuple(int(a_p.shape[i]) for i in range(len(batch)))
    fa_shape = tuple(int(a_p.shape[len(batch) + i]) for i in range(len(free_a)))
    fb_shape = tuple(int(b_p.shape[len(batch) + len(contract) + i]) for i in range(len(free_b)))
    k_dim = math.prod(int(a_p.shape[len(batch) + len(free_a) + i]) for i in range(len(contract)))
    m_dim = math.prod(fa_shape) if fa_shape else 1
    n_dim = math.prod(fb_shape) if fb_shape else 1
    if b_shape:
        b_tot = math.prod(b_shape)
        res = matmul_general(a_p.reshape((b_tot, m_dim, k_dim)), b_p.reshape((b_tot, k_dim, n_dim)))
        res = res.reshape((*b_shape, *fa_shape, *fb_shape))
    else:
        res = matmul_general(a_p.reshape((m_dim, k_dim)), b_p.reshape((k_dim, n_dim)))
        res = res.reshape((*fa_shape, *fb_shape))
    cur_order = batch + free_a + free_b
    if "".join(cur_order) != out_str:
        res = res.permute([cur_order.index(c) for c in out_str]).contiguous()
    return res


def _flip_transpose_conv_weight(
    weight: torch.Tensor,
    spatial_dims: int,
    groups: int,
) -> torch.Tensor:
    """Reorder ConvTranspose weight `[Ci, Co_g, *K]` -> forward `[Co, Ci_g, *K_rev]` via ALLOWED_ALLOC_OPS."""
    c_in = int(weight.shape[0])
    c_in_g = c_in // groups
    c_out_g = int(weight.shape[1])
    k_sp = tuple(int(weight.shape[2 + i]) for i in range(spatial_dims))
    w_fwd = (
        weight.reshape((groups, c_in_g, c_out_g, *k_sp))
        .transpose(1, 2)
        .reshape((groups * c_out_g, c_in_g, *k_sp))
        .contiguous()
    )
    for ax in range(spatial_dims):
        k_len = k_sp[ax]
        if k_len > 1:
            tmp = torch.empty_like(w_fwd)
            for ki in range(k_len):
                tmp.select(2 + ax, k_len - 1 - ki).copy_(w_fwd.select(2 + ax, ki))
            w_fwd = tmp
    return w_fwd


def _slice_phase_weight(
    w_t: torch.Tensor,
    tap_lists: tuple[list[int], ...],
) -> torch.Tensor:
    """Gather tiny phase-specific kernel taps `tap_lists` from `[Co, Ci_g, *K]` using pure ALLOWED_ALLOC_OPS."""
    cur = w_t
    for ax, taps in enumerate(tap_lists):
        if len(taps) == int(cur.shape[2 + ax]) and taps == list(range(len(taps))):
            continue
        new_shape = list(cur.shape)
        new_shape[2 + ax] = len(taps)
        nxt = torch.empty(tuple(new_shape), device=cur.device, dtype=cur.dtype)
        for j, k_idx in enumerate(taps):
            nxt.select(2 + ax, j).copy_(cur.select(2 + ax, k_idx))
        cur = nxt
    return cur.contiguous()


_EP_ONE_PARAM_OPS = frozenset({"leaky_relu", "mul_scalar", "scale", "add_scalar", "min_scalar", "max_scalar"})


def _apply_epilogue_fallback(x: torch.Tensor, ep1: str, ep2: str, p0: float, p1: float) -> torch.Tensor:
    ep1_uses_1 = ep1 in _EP_ONE_PARAM_OPS
    for idx, op in enumerate((ep1, ep2)):
        if op == "none":
            continue
        q0 = p1 if (idx == 1 and ep1_uses_1) else p0
        q1 = p1
        if op == "relu":
            x = kbp._launch_elem_1(kbp.kb_relu_kernel, x)
        elif op == "leaky_relu":
            x = kbp._launch_elem_1(kbp.kb_leaky_relu_kernel, x, float(q0))
        elif op == "gelu":
            x = kbp._launch_elem_1(kbp.kb_gelu_kernel, x)
        elif op in ("silu", "swish"):
            x = kbp._launch_elem_1(kbp.kb_silu_kernel, x)
        elif op == "sigmoid":
            x = kbp._launch_elem_1(kbp.kb_sigmoid_kernel, x)
        elif op == "tanh":
            x = kbp._launch_elem_1(kbp.kb_tanh_kernel, x)
        elif op == "hardswish":
            x = kbp._launch_elem_1(kbp.kb_hardswish_kernel, x)
        elif op == "hardsigmoid":
            x = kbp._launch_elem_1(kbp.kb_hardsigmoid_kernel, x)
        elif op == "mish":
            x = kbp._launch_elem_1(kbp.kb_mish_kernel, x)
        elif op in ("clamp", "hardtanh"):
            x = kbp._launch_elem_1(kbp.kb_clamp_kernel, x, float(q0), float(q1))
        elif op in ("mul_scalar", "scale"):
            x = kbp._launch_elem_1(kbp.kb_mul_scalar_kernel, x, float(q0))
        elif op == "add_scalar":
            x = kbp._launch_elem_1(kbp.kb_add_scalar_kernel, x, float(q0))
        elif op == "min_scalar":
            x = kbp._launch_elem_1(kbp.kb_clamp_kernel, x, float("-inf"), float(q0))
        elif op == "max_scalar":
            x = kbp._launch_elem_1(kbp.kb_clamp_kernel, x, float(q0), float("inf"))
    return x


def conv_nd_general(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    spatial_dims: int,
    stride: tuple[int, ...],
    padding: tuple[int, ...],
    dilation: tuple[int, ...],
    groups: int = 1,
    transposed: bool = False,
    output_padding: tuple[int, ...] = (),
    ep_op1: str = "none",
    ep_op2: str = "none",
    ep_p0: float = 0.0,
    ep_p1: float = 0.0,
) -> torch.Tensor:
    """General Conv1d/2d/3d & ConvTranspose1d/2d/3d:
    - Depthwise 2D -> single-dispatch depthwise kernel
    - Standard Conv1D/2D/3D -> universal Pre-Dot SimdVF + HF32/BF16/FP16 Cube (1 dispatch, fused Bias+Act)
    - ConvTranspose1D/2D/3D -> zero-inflate algebraic output-phase decomposition directly on un-inflated X!
    """
    import itertools

    if x.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise CompilerGapError(
            "conv2d_general" if (spatial_dims == 2 and not transposed) else "conv_nd_or_transpose",
            f"Conv{'Transpose' if transposed else ''}{spatial_dims}d dtype={x.dtype} unsupported",
        )
    n_b, c_in = int(x.shape[0]), int(x.shape[1])

    # Single-dispatch 2D depthwise conv (groups == c_in > 1)
    if (not transposed) and spatial_dims == 2 and groups == c_in and groups > 1:
        y_dw = kbp.depthwise_conv2d(
            x, weight, bias,
            stride=(stride[0], stride[1]),
            padding=(padding[0], padding[1]),
            dilation=(dilation[0], dilation[1]),
        )
        return _apply_epilogue_fallback(y_dw, ep_op1, ep_op2, ep_p0, ep_p1)

    if transposed:
        in_sp = tuple(int(x.shape[2 + i]) for i in range(spatial_dims))
        k_sp = tuple(int(weight.shape[2 + i]) for i in range(spatial_dims))
        op = output_padding if output_padding else (0,) * spatial_dims
        out_sp = tuple(
            (in_sp[i] - 1) * stride[i] - 2 * padding[i] + dilation[i] * (k_sp[i] - 1) + op[i] + 1
            for i in range(spatial_dims)
        )
        c_in_g = c_in // groups
        c_out_g = int(weight.shape[1])
        c_out = groups * c_out_g
        k_tot = c_in_g * math.prod(k_sp)
        can_native = (k_tot <= 32768) and (bias is None or c_out <= 8192)

        # Case A: stride == (1, ..., 1) -> EXACTLY ONE zero-inflate forward ConvND on un-inflated X!
        if all(s == 1 for s in stride) and can_native:
            w_fwd = _flip_transpose_conv_weight(weight, spatial_dims, groups)
            pad_eff = tuple(dilation[i] * (k_sp[i] - 1) - padding[i] for i in range(spatial_dims))
            return k_conv2d.conv_nd_nchw(
                x, w_fwd, bias,
                spatial_dims=spatial_dims,
                stride=(1,) * spatial_dims,
                padding=pad_eff,
                dilation=dilation,
                groups=groups,
                out_spatial=out_sp,
                ep_op1=ep_op1,
                ep_op2=ep_op2,
                ep_p0=ep_p0,
                ep_p1=ep_p1,
            )

        # Case B: stride > 1 -> Zero-Inflate Algebraic Output-Phase Decomposition!
        # Eliminates stride^D zero-inflation (8x FLOP cut in 3D, 4x in 2D, 2x in 1D) & runs HF32 Cube directly on X!
        if can_native and all(s <= 8 for s in stride):
            w_t = (
                weight.reshape((groups, c_in_g, c_out_g, *k_sp))
                .transpose(1, 2)
                .reshape((c_out, c_in_g, *k_sp))
                .contiguous()
            )
            xc = x.contiguous()
            bc = bias.contiguous() if bias is not None else None
            phase_specs = []
            all_nonempty = True
            for phase in itertools.product(*(range(s) for s in stride)):
                q_sp = tuple((out_sp[i] - 1 - phase[i]) // stride[i] + 1 for i in range(spatial_dims))
                if any(q <= 0 for q in q_sp):
                    continue
                tap_lists = tuple(
                    [k for k in range(k_sp[i] - 1, -1, -1) if (phase[i] + padding[i] - k * dilation[i]) % stride[i] == 0]
                    for i in range(spatial_dims)
                )
                if any(len(tl_) == 0 for tl_ in tap_lists):
                    all_nonempty = False
                phase_specs.append((phase, q_sp, tap_lists))

            # General Sub-Pixel Phase-Packed Stride-2 ConvTransposeND (1 single Cube+SimdVF dispatch!)
            if (
                all_nonempty
                and len(phase_specs) == math.prod(stride)
                and stride[-1] == 2
                and all(s in (1, 2) for s in stride)
                and all(d == 1 for d in dilation)
                and (bc is None or c_out <= 1024)
            ):
                dx_mins = []
                dx_maxs = []
                for i in range(spatial_dims):
                    dxs = [
                        (p + padding[i] - k) // stride[i]
                        for p in range(stride[i])
                        for k in range(k_sp[i])
                        if (p + padding[i] - k) % stride[i] == 0
                    ]
                    dx_mins.append(min(dxs))
                    dx_maxs.append(max(dxs))
                pad_u = tuple(-dm for dm in dx_mins)
                k_u = tuple(dx_maxs[i] - dx_mins[i] + 1 for i in range(spatial_dims))
                n_ph = math.prod(stride)
                c_out_packed = c_out * n_ph
                k_tot_u = c_in_g * math.prod(k_u)
                if all(pu >= 0 for pu in pad_u) and k_tot_u <= 32768 and c_out_packed <= 8192:
                    q_max_sp = tuple((out_sp[i] + stride[i] - 1) // stride[i] for i in range(spatial_dims))
                    w_packed = torch.zeros((groups, c_out_g, n_ph, c_in_g, *k_u), device=xc.device, dtype=xc.dtype)
                    for phase, _q_sp, tap_lists in phase_specs:
                        ph_idx = 0
                        for i in range(spatial_dims):
                            ph_idx = ph_idx * stride[i] + phase[i]
                        w_ph_g = _slice_phase_weight(w_t, tap_lists).reshape(
                            (groups, c_out_g, c_in_g, *(len(tl_) for tl_ in tap_lists))
                        )
                        t_slices = []
                        for i in range(spatial_dims):
                            dx0 = (phase[i] + padding[i] - tap_lists[i][0]) // stride[i]
                            t0 = dx0 + pad_u[i]
                            t_slices.append(slice(t0, t0 + len(tap_lists[i])))
                        w_packed[(slice(None), slice(None), ph_idx, slice(None), *t_slices)].copy_(w_ph_g)
                    w_packed_flat = w_packed.reshape((c_out_packed, c_in_g, *k_u)).contiguous()
                    pad_n = 3 - spatial_dims
                    sp3 = (1,) * pad_n + tuple(stride)
                    out3 = (1,) * pad_n + tuple(out_sp)
                    return k_conv2d.conv_nd_nchw(
                        xc, w_packed_flat, bc,
                        spatial_dims=spatial_dims,
                        stride=(1,) * spatial_dims,
                        padding=pad_u,
                        dilation=(1,) * spatial_dims,
                        groups=groups,
                        out_spatial=q_max_sp,
                        ep_op1=ep_op1,
                        ep_op2=ep_op2,
                        ep_p0=ep_p0,
                        ep_p1=ep_p1,
                        subpix=sp3,
                        subpix_out=out3,
                    )

            out = (torch.empty if all_nonempty else torch.zeros)((n_b, c_out, *out_sp), device=xc.device, dtype=xc.dtype)
            use_intlv2 = (stride[-1] == 2 and xc.dtype == torch.float32 and all_nonempty)
            intlv_pairs: dict[tuple[int, ...], dict[int, tuple[tuple[int, ...], Any]]] = {}
            for phase, q_sp, tap_lists in phase_specs:
                dst_slices = (slice(None), slice(None)) + tuple(
                    slice(phase[i], out_sp[i], stride[i]) for i in range(spatial_dims)
                )
                if any(len(tl_) == 0 for tl_ in tap_lists):
                    if bc is not None or ep_op1 != "none":
                        y_zero = torch.zeros((n_b, c_out, *q_sp), device=xc.device, dtype=xc.dtype)
                        if bc is not None:
                            b_v = bc.reshape((1, c_out) + (1,) * spatial_dims)
                            y_zero = kbp._launch_elem_2(kbp.kb_add_kernel if xc.dtype == torch.float32 else kbp.kb_add_simt_kernel, y_zero, b_v)
                        y_zero = _apply_epilogue_fallback(y_zero, ep_op1, ep_op2, ep_p0, ep_p1)
                        out[dst_slices].copy_(y_zero)
                    continue
                pad_left = tuple(
                    -((phase[i] + padding[i] - tap_lists[i][0] * dilation[i]) // stride[i])
                    for i in range(spatial_dims)
                )
                dil_eff = tuple(
                    (((tap_lists[i][0] - tap_lists[i][1]) * dilation[i]) // stride[i]) if len(tap_lists[i]) >= 2 else 1
                    for i in range(spatial_dims)
                )
                w_ph = _slice_phase_weight(w_t, tap_lists)
                y_ph = k_conv2d.conv_nd_nchw(
                    xc, w_ph, bc,
                    spatial_dims=spatial_dims,
                    stride=(1,) * spatial_dims,
                    padding=pad_left,
                    dilation=dil_eff,
                    groups=groups,
                    out_spatial=q_sp,
                    ep_op1=ep_op1,
                    ep_op2=ep_op2,
                    ep_p0=ep_p0,
                    ep_p1=ep_p1,
                )
                if use_intlv2:
                    pref = phase[:-1]
                    if pref not in intlv_pairs:
                        intlv_pairs[pref] = {}
                    intlv_pairs[pref][phase[-1]] = (q_sp, y_ph)
                else:
                    out[dst_slices].copy_(y_ph)
            if use_intlv2:
                for pref, pw_map in intlv_pairs.items():
                    if 0 in pw_map and 1 in pw_map:
                        q_e, y_e = pw_map[0]
                        q_o, y_o = pw_map[1]
                        if spatial_dims == 1:
                            qd, qh, od, oh, ow = 1, 1, 1, 1, out_sp[0]
                            sd, sh, pd_, ph_ = 1, 1, 0, 0
                        elif spatial_dims == 2:
                            qd, qh, od, oh, ow = 1, q_e[0], 1, out_sp[0], out_sp[1]
                            sd, sh, pd_, ph_ = 1, stride[0], 0, pref[0]
                        else:
                            qd, qh, od, oh, ow = q_e[0], q_e[1], out_sp[0], out_sp[1], out_sp[2]
                            sd, sh, pd_, ph_ = stride[0], stride[1], pref[0], pref[1]
                        qw_e, qw_o = q_e[-1], q_o[-1]
                        if qd > 0 and qh > 0 and qw_e > 0 and qw_o > 0:
                            kbp.interleave2_w(y_e, y_o, out, qd, qh, qw_e, qw_o, od, oh, ow, sd, sh, pd_, ph_)
                            continue
                    for pw_k, (_, y_k) in pw_map.items():
                        full_ph = pref + (pw_k,)
                        dst_slices = (slice(None), slice(None)) + tuple(
                            slice(full_ph[i], out_sp[i], stride[i]) for i in range(spatial_dims)
                        )
                        out[dst_slices].copy_(y_k)
            return out

        # Fallback for extreme stride/K_tot
        pad_sp = tuple(out_sp[i] + dilation[i] * (k_sp[i] - 1) for i in range(spatial_dims))
        x_pad = torch.zeros((n_b, c_in, *pad_sp), device=x.device, dtype=x.dtype)
        src_slices: list[slice] = []
        dst_slices_f: list[slice] = []
        non_empty = True
        for i in range(spatial_dims):
            off = dilation[i] * (k_sp[i] - 1) - padding[i]
            s_i = stride[i]
            i_start = max(0, (-off + s_i - 1) // s_i)
            rem = pad_sp[i] - off
            i_end = 0 if rem <= 0 else min(in_sp[i], (rem + s_i - 1) // s_i)
            if i_start >= i_end:
                non_empty = False
                break
            src_slices.append(slice(i_start, i_end))
            dst_slices_f.append(slice(i_start * s_i + off, (i_end - 1) * s_i + off + 1, s_i))
        if non_empty:
            x_pad[(slice(None), slice(None), *dst_slices_f)].copy_(x[(slice(None), slice(None), *src_slices)])
        w_fwd = _flip_transpose_conv_weight(weight, spatial_dims, groups)
        return conv_nd_general(
            x_pad, w_fwd, bias,
            spatial_dims=spatial_dims, stride=(1,) * spatial_dims, padding=(0,) * spatial_dims,
            dilation=dilation, groups=groups, transposed=False,
            ep_op1=ep_op1, ep_op2=ep_op2, ep_p0=ep_p0, ep_p1=ep_p1,
        )

    c_out = int(weight.shape[0])
    in_sp = tuple(int(x.shape[2 + i]) for i in range(spatial_dims))
    k_sp = tuple(int(weight.shape[2 + i]) for i in range(spatial_dims))
    out_sp = tuple(
        (in_sp[i] + 2 * padding[i] - dilation[i] * (k_sp[i] - 1) - 1) // stride[i] + 1
        for i in range(spatial_dims)
    )
    c_in_g = c_in // groups
    k_tot = c_in_g * math.prod(k_sp)

    # Fast native Universal Pre-Dot SimdVF + Cube (HF32/BF16/FP16) path!
    if k_tot <= 32768 and (bias is None or c_out <= 8192):
        return k_conv2d.conv_nd_nchw(
            x, weight, bias,
            spatial_dims=spatial_dims,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            out_spatial=out_sp,
            ep_op1=ep_op1,
            ep_op2=ep_op2,
            ep_p0=ep_p0,
            ep_p1=ep_p1,
        )

    # Large K_tot fallback via im2col_nd_view + Cube GEMM
    out_vol = math.prod(out_sp)
    c_out_g = c_out // groups
    w_g = weight.reshape((groups, c_out_g, -1))
    w_gt = [w_g[g].transpose(0, 1) for g in range(groups)]
    per_sample_bytes = max(1, out_vol * c_in * math.prod(k_sp) * x.element_size())
    b_step = max(1, min(n_b, 768 * 1024 * 1024 // per_sample_bytes))
    out = torch.empty((n_b, c_out, *out_sp), device=x.device, dtype=x.dtype)
    for b0 in range(0, n_b, b_step):
        b1 = min(n_b, b0 + b_step)
        cur_b = b1 - b0
        cols, _ = kbp.im2col_nd_view(
            x[b0:b1], spatial_dims=spatial_dims, kernel_size=k_sp, stride=stride, padding=padding, dilation=dilation, groups=groups,
        )
        for g in range(groups):
            yg = matmul_general(cols[g], w_gt[g])
            yg_c = yg.reshape((cur_b, out_vol, c_out_g)).transpose(1, 2).contiguous().reshape((cur_b, c_out_g, *out_sp))
            if bias is not None:
                b_g = bias[g * c_out_g : (g + 1) * c_out_g].reshape((1, c_out_g) + (1,) * spatial_dims)
                yg_c = kbp._launch_elem_2(kbp.kb_add_kernel if yg_c.dtype == torch.float32 else kbp.kb_add_simt_kernel, yg_c, b_g)
            yg_c = _apply_epilogue_fallback(yg_c, ep_op1, ep_op2, ep_p0, ep_p1)
            out[b0:b1, g * c_out_g : (g + 1) * c_out_g].copy_(yg_c)
    return out

def w4a16_dequant_gemm(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    group_size: int = 128,
) -> torch.Tensor:
    """W4A16 group dequant + Cube GEMM (`x @ dequant(qweight)^T`)."""
    w_deq = kbp.w4a16_dequant(qweight, scales, zeros, group_size)
    return matmul_general(x, w_deq.transpose(0, 1))


def _eval_module(mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
    x = args[0]
    if isinstance(mod, nn.ReLU):
        return kbp._launch_elem_1(kbp.kb_relu_kernel, x)
    if isinstance(mod, nn.LeakyReLU):
        return kbp._launch_elem_1(kbp.kb_leaky_relu_kernel, x, float(mod.negative_slope))
    if isinstance(mod, nn.Sigmoid):
        return kbp._launch_elem_1(kbp.kb_sigmoid_kernel, x)
    if isinstance(mod, nn.Tanh):
        return kbp._launch_elem_1(kbp.kb_tanh_kernel, x)
    if isinstance(mod, nn.SiLU):
        return kbp._launch_elem_1(kbp.kb_silu_kernel, x)
    if isinstance(mod, nn.GELU):
        return kbp._launch_elem_1(kbp.kb_gelu_kernel, x)
    if isinstance(mod, nn.SELU):
        return kbp._launch_elem_1(kbp.kb_selu_kernel, x)
    if isinstance(mod, nn.ELU):
        return kbp._launch_elem_1(kbp.kb_elu_kernel, x, float(mod.alpha))
    if isinstance(mod, nn.Hardsigmoid):
        return kbp._launch_elem_1(kbp.kb_hardsigmoid_kernel, x)
    if isinstance(mod, nn.Hardswish):
        return kbp._launch_elem_1(kbp.kb_hardswish_kernel, x)
    if isinstance(mod, nn.Softplus):
        return kbp._launch_elem_1(kbp.kb_softplus_kernel, x, float(mod.beta), float(mod.threshold))
    if isinstance(mod, nn.Softsign):
        return kbp._launch_elem_1(kbp.kb_softsign_kernel, x)
    if isinstance(mod, nn.Mish):
        return kbp._launch_elem_1(kbp.kb_mish_kernel, x)
    if isinstance(mod, nn.Hardtanh):
        return kbp._launch_elem_1(kbp.kb_clamp_kernel, x, float(mod.min_val), float(mod.max_val))
    if isinstance(mod, nn.Softmax):
        dim = -1 if mod.dim is None else int(mod.dim)
        return kbp.softmax_axis(x, dim, log_softmax=False)
    if isinstance(mod, nn.LogSoftmax):
        dim = -1 if mod.dim is None else int(mod.dim)
        return kbp.softmax_axis(x, dim, log_softmax=True)
    if isinstance(mod, nn.Dropout):
        return x

    if isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
        c_dim = int(x.shape[1])
        rm1 = mod.running_mean.reshape((c_dim,)).contiguous()
        rv1 = mod.running_var.reshape((c_dim,)).contiguous()
        inv_s = kbp._launch_elem_1(kbp.kb_rsqrt_kernel, kbp._launch_elem_1(kbp.kb_add_scalar_kernel, rv1, float(mod.eps)))
        scale1 = kbp._launch_elem_2(kbp.kb_mul_kernel, inv_s, mod.weight.reshape((c_dim,))) if mod.weight is not None else inv_s
        rm_scaled = kbp._launch_elem_2(kbp.kb_mul_kernel, rm1, scale1)
        if mod.bias is not None:
            shift1 = kbp._launch_elem_2(kbp.kb_sub_kernel, mod.bias.reshape((c_dim,)), rm_scaled)
        else:
            shift1 = kbp._launch_elem_1(kbp.kb_neg_kernel, rm_scaled)
        xc = x.contiguous()
        out = torch.empty_like(xc)
        if x.ndim == 2:
            n_rows = int(x.shape[0])
            kbp.kb_row_affine_simd_kernel[(n_rows,)](xc, scale1, shift1, out, n_rows, c_dim, BLOCK_N=kbp._BLOCK)
        else:
            n_b = int(x.shape[0])
            inner = math.prod(int(s) for s in x.shape[2:])
            total_slices = n_b * c_dim
            kbp.kb_channel_affine_simd_kernel[(total_slices,)](
                xc, scale1, shift1, out, total_slices, c_dim, inner, BLOCK_N=kbp._BLOCK,
            )
        return out

    if isinstance(mod, (nn.InstanceNorm1d, nn.InstanceNorm2d, nn.InstanceNorm3d)):
        sp_dims = tuple(range(2, x.ndim))
        p_shape = (1, int(x.shape[1])) + (1,) * (x.ndim - 2)
        return kbp.group_affine_norm(x, sp_dims, mod.weight, mod.bias, float(mod.eps), param_shape=p_shape)

    if isinstance(mod, nn.GroupNorm):
        n_b, c_tot = int(x.shape[0]), int(x.shape[1])
        g = int(mod.num_groups)
        sp = tuple(int(s) for s in x.shape[2:])
        xg = x.reshape((n_b, g, c_tot // g, *sp))
        norm_dims = tuple(range(2, xg.ndim))
        p_shape = (1, g, c_tot // g) + (1,) * len(sp)
        yg = kbp.group_affine_norm(xg, norm_dims, mod.weight, mod.bias, float(mod.eps), param_shape=p_shape)
        return yg.reshape(x.shape)

    if isinstance(mod, nn.LayerNorm):
        n_norm = len(mod.normalized_shape)
        norm_dims = tuple(range(x.ndim - n_norm, x.ndim))
        p_shape = (1,) * (x.ndim - n_norm) + tuple(int(s) for s in mod.normalized_shape)
        return kbp.group_affine_norm(x, norm_dims, mod.weight, mod.bias, float(mod.eps), param_shape=p_shape)

    if isinstance(mod, (nn.MaxPool1d, nn.MaxPool2d, nn.MaxPool3d)):
        sd = 1 if isinstance(mod, nn.MaxPool1d) else (2 if isinstance(mod, nn.MaxPool2d) else 3)
        if getattr(mod, "return_indices", False) or getattr(mod, "ceil_mode", False):
            raise CompilerGapError("pool_indices_or_ceil", f"{type(mod).__name__} return_indices/ceil_mode")
        return kbp.pool_nd(
            x,
            spatial_dims=sd,
            mode="max",
            kernel_size=_to_tuple(mod.kernel_size, sd),
            stride=_to_tuple(mod.stride if mod.stride is not None else mod.kernel_size, sd),
            padding=_to_tuple(mod.padding, sd),
            dilation=_to_tuple(mod.dilation, sd),
        )

    if isinstance(mod, (nn.AvgPool1d, nn.AvgPool2d, nn.AvgPool3d)):
        sd = 1 if isinstance(mod, nn.AvgPool1d) else (2 if isinstance(mod, nn.AvgPool2d) else 3)
        if getattr(mod, "ceil_mode", False) or not getattr(mod, "count_include_pad", True):
            raise CompilerGapError("avgpool_mode", f"{type(mod).__name__} ceil_mode/exclude_pad")
        return kbp.pool_nd(
            x,
            spatial_dims=sd,
            mode="avg",
            kernel_size=_to_tuple(mod.kernel_size, sd),
            stride=_to_tuple(mod.stride if mod.stride is not None else mod.kernel_size, sd),
            padding=_to_tuple(mod.padding, sd),
            dilation=(1,) * sd,
        )

    if isinstance(mod, (nn.AdaptiveAvgPool2d, nn.AdaptiveAvgPool3d)):
        sd = 2 if isinstance(mod, nn.AdaptiveAvgPool2d) else 3
        out_sz = _to_tuple(mod.output_size, sd)
        if all(s == 1 for s in out_sz):
            return kbp.reduce_axis(x, tuple(range(2, 2 + sd)), "mean", keepdim=True)
        in_sp = tuple(int(x.shape[2 + i]) for i in range(sd))
        if all(in_sp[i] % out_sz[i] == 0 for i in range(sd)):
            ks = tuple(in_sp[i] // out_sz[i] for i in range(sd))
            return kbp.pool_nd(x, spatial_dims=sd, mode="avg", kernel_size=ks, stride=ks, padding=(0,) * sd, dilation=(1,) * sd)
        raise CompilerGapError("adaptive_pool_nondiv", f"{type(mod).__name__} {in_sp}->{out_sz}")

    if isinstance(mod, nn.TripletMarginLoss):
        anchor, pos, neg = args[0], args[1], args[2]
        if float(mod.p) != 2.0:
            raise CompilerGapError("triplet_p", f"TripletMarginLoss p={mod.p}")
        eps = float(mod.eps)
        dp_sq = kbp._launch_elem_2(kbp.kb_sq_diff_kernel, anchor, pos)
        dn_sq = kbp._launch_elem_2(kbp.kb_sq_diff_kernel, anchor, neg)
        dp = kbp._launch_elem_1(kbp.kb_sqrt_kernel, kbp._launch_elem_1(kbp.kb_add_scalar_kernel, kbp.reduce_axis(dp_sq, (1,), "sum"), eps))
        dn = kbp._launch_elem_1(kbp.kb_sqrt_kernel, kbp._launch_elem_1(kbp.kb_add_scalar_kernel, kbp.reduce_axis(dn_sq, (1,), "sum"), eps))
        elem = kbp._launch_elem_2(kbp.kb_triplet_elem_kernel, dp, dn, float(mod.margin))
        if mod.reduction == "none":
            return elem
        return kbp.reduce_axis(elem, None, "sum" if mod.reduction == "sum" else "mean")

    if isinstance(mod, nn.CrossEntropyLoss):
        return kbp.cross_entropy_idx(args[0], args[1], reduction=str(mod.reduction))

    if isinstance(mod, nn.Linear):
        return matmul_general(x, mod.weight.transpose(0, 1), bias=mod.bias)

    if isinstance(mod, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
        sd = 1 if isinstance(mod, nn.Conv1d) else (2 if isinstance(mod, nn.Conv2d) else 3)
        return conv_nd_general(
            x, mod.weight, mod.bias,
            spatial_dims=sd,
            stride=_to_tuple(mod.stride, sd),
            padding=_to_tuple(mod.padding, sd),
            dilation=_to_tuple(mod.dilation, sd),
            groups=int(mod.groups),
            transposed=False,
        )

    if isinstance(mod, (nn.ConvTranspose1d, nn.ConvTranspose2d, nn.ConvTranspose3d)):
        sd = 1 if isinstance(mod, nn.ConvTranspose1d) else (2 if isinstance(mod, nn.ConvTranspose2d) else 3)
        return conv_nd_general(
            x, mod.weight, mod.bias,
            spatial_dims=sd,
            stride=_to_tuple(mod.stride, sd),
            padding=_to_tuple(mod.padding, sd),
            dilation=_to_tuple(mod.dilation, sd),
            groups=int(mod.groups),
            transposed=True,
            output_padding=_to_tuple(mod.output_padding, sd),
        )

    raise CompilerGapError("unsupported_module", f"nn.Module {type(mod).__name__} not yet mapped")


def _eval_function(target: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
    name = _fn_name(target)

    # Structural binary arithmetic
    if target in (operator.add, torch.add) or name == "add":
        return _eval_binary("add", args[0], args[1])
    if target in (operator.sub, torch.sub) or name == "sub":
        return _eval_binary("sub", args[0], args[1])
    if target in (operator.mul, torch.mul, torch.multiply) or name in ("mul", "multiply"):
        return _eval_binary("mul", args[0], args[1])
    if target in (operator.truediv, torch.div) or name in ("truediv", "div"):
        return _eval_binary("truediv", args[0], args[1])
    if target in (operator.pow, torch.pow) or name == "pow":
        return _eval_binary("pow", args[0], args[1])
    if target is operator.neg or name == "neg":
        return -args[0] if not _is_tensor(args[0]) else kbp._launch_elem_1(kbp.kb_neg_kernel, args[0])
    if target is operator.getitem:
        return args[0][args[1]]
    if target is getattr:
        return getattr(args[0], args[1])

    # Pure activations & unary math
    if name == "relu":
        return kbp._launch_elem_1(kbp.kb_relu_kernel, args[0])
    if name == "leaky_relu":
        slope = float(args[1] if len(args) > 1 else kwargs.get("negative_slope", 0.01))
        return kbp._launch_elem_1(kbp.kb_leaky_relu_kernel, args[0], slope)
    if name == "sigmoid":
        return kbp._launch_elem_1(kbp.kb_sigmoid_kernel, args[0])
    if name == "tanh":
        return kbp._launch_elem_1(kbp.kb_tanh_kernel, args[0])
    if name == "silu":
        return kbp._launch_elem_1(kbp.kb_silu_kernel, args[0])
    if name == "gelu":
        return kbp._launch_elem_1(kbp.kb_gelu_kernel, args[0])
    if name == "selu":
        return kbp._launch_elem_1(kbp.kb_selu_kernel, args[0])
    if name == "elu":
        alpha = float(args[1] if len(args) > 1 else kwargs.get("alpha", 1.0))
        return kbp._launch_elem_1(kbp.kb_elu_kernel, args[0], alpha)
    if name == "hardsigmoid":
        return kbp._launch_elem_1(kbp.kb_hardsigmoid_kernel, args[0])
    if name == "hardswish":
        return kbp._launch_elem_1(kbp.kb_hardswish_kernel, args[0])
    if name == "softplus":
        beta = float(kwargs.get("beta", args[1] if len(args) > 1 else 1.0))
        thresh = float(kwargs.get("threshold", args[2] if len(args) > 2 else 20.0))
        return kbp._launch_elem_1(kbp.kb_softplus_kernel, args[0], beta, thresh)
    if name == "softsign":
        return kbp._launch_elem_1(kbp.kb_softsign_kernel, args[0])
    if name == "mish":
        return kbp._launch_elem_1(kbp.kb_mish_kernel, args[0])
    if name == "hardtanh":
        lo = float(args[1] if len(args) > 1 else kwargs.get("min_val", -1.0))
        hi = float(args[2] if len(args) > 2 else kwargs.get("max_val", 1.0))
        return kbp._launch_elem_1(kbp.kb_clamp_kernel, args[0], lo, hi)
    if name == "clamp":
        lo = kwargs.get("min", args[1] if len(args) > 1 else None)
        hi = kwargs.get("max", args[2] if len(args) > 2 else None)
        lo_f = -3.4e38 if lo is None else float(lo)
        hi_f = 3.4e38 if hi is None else float(hi)
        return kbp._launch_elem_1(kbp.kb_clamp_kernel, args[0], lo_f, hi_f)
    if name == "abs":
        return kbp._launch_elem_1(kbp.kb_abs_kernel, args[0])
    if name == "exp":
        return kbp._launch_elem_1(kbp.kb_exp_kernel, args[0])
    if name == "log":
        return kbp._launch_elem_1(kbp.kb_log_kernel, args[0])
    if name == "sqrt":
        return kbp._launch_elem_1(kbp.kb_sqrt_kernel, args[0])
    if name == "rsqrt":
        return kbp._launch_elem_1(kbp.kb_rsqrt_kernel, args[0])

    # Reductions & Softmax
    if name == "sum":
        x = args[0]
        dim = args[1] if len(args) > 1 else kwargs.get("dim", None)
        kd = bool(args[2] if len(args) > 2 else kwargs.get("keepdim", False))
        return kbp.reduce_axis(x, _normalize_dims(dim, x.ndim), "sum", keepdim=kd)
    if name == "mean":
        x = args[0]
        dim = args[1] if len(args) > 1 else kwargs.get("dim", None)
        kd = bool(args[2] if len(args) > 2 else kwargs.get("keepdim", False))
        return kbp.reduce_axis(x, _normalize_dims(dim, x.ndim), "mean", keepdim=kd)
    if name in ("max", "maximum"):
        x = args[0]
        if name == "maximum" or (len(args) == 2 and "dim" not in kwargs and isinstance(args[1], (int, float, torch.Tensor))):
            other = args[1]
            if isinstance(other, (int, float)):
                return kbp._launch_elem_1(kbp.kb_clamp_kernel, x, float(other), 3.4e38)
            s_val = getattr(other, "_kb_scalar_val", None)
            if s_val is not None:
                return kbp._launch_elem_1(kbp.kb_clamp_kernel, x, float(s_val), 3.4e38)
            if other.device != x.device or other.dtype != x.dtype:
                o_dev = torch.empty(other.shape, device=x.device, dtype=x.dtype)
                o_dev.copy_(other)
                other = o_dev
            diff = kbp._launch_elem_2(kbp.kb_sub_kernel, x, other)
            adiff = kbp._launch_elem_1(kbp.kb_abs_kernel, diff)
            sm = kbp._launch_elem_2(kbp.kb_add_kernel, x, other)
            return kbp._launch_elem_1(kbp.kb_mul_scalar_kernel, kbp._launch_elem_2(kbp.kb_add_kernel, sm, adiff), 0.5)
        dim = args[1] if len(args) > 1 else kwargs.get("dim", None)
        kd = bool(args[2] if len(args) > 2 else kwargs.get("keepdim", False))
        if dim is None:
            return kbp.reduce_axis(x, None, "max", keepdim=False)
        return _ReduceValuesIndices(kbp.reduce_axis(x, _normalize_dims(dim, x.ndim), "max", keepdim=kd), None)
    if name in ("min", "minimum"):
        x = args[0]
        if name == "minimum" or (len(args) == 2 and "dim" not in kwargs and isinstance(args[1], (int, float, torch.Tensor))):
            other = args[1]
            if isinstance(other, (int, float)):
                return kbp._launch_elem_1(kbp.kb_clamp_kernel, x, -3.4e38, float(other))
            s_val = getattr(other, "_kb_scalar_val", None)
            if s_val is not None:
                return kbp._launch_elem_1(kbp.kb_clamp_kernel, x, -3.4e38, float(s_val))
            if other.device != x.device or other.dtype != x.dtype:
                o_dev = torch.empty(other.shape, device=x.device, dtype=x.dtype)
                o_dev.copy_(other)
                other = o_dev
            diff = kbp._launch_elem_2(kbp.kb_sub_kernel, x, other)
            adiff = kbp._launch_elem_1(kbp.kb_abs_kernel, diff)
            sm = kbp._launch_elem_2(kbp.kb_add_kernel, x, other)
            return kbp._launch_elem_1(kbp.kb_mul_scalar_kernel, kbp._launch_elem_2(kbp.kb_sub_kernel, sm, adiff), 0.5)
        dim = args[1] if len(args) > 1 else kwargs.get("dim", None)
        kd = bool(args[2] if len(args) > 2 else kwargs.get("keepdim", False))
        if dim is None:
            return kbp.reduce_axis(x, None, "min", keepdim=False)
        return _ReduceValuesIndices(kbp.reduce_axis(x, _normalize_dims(dim, x.ndim), "min", keepdim=kd), None)
    if name == "tensor":
        if len(args) >= 1 and isinstance(args[0], (int, float, bool)):
            dev = kwargs.get("device", None)
            dt = kwargs.get("dtype", torch.float32)
            out_t = torch.empty((), device=dev if dev is not None else torch.device("npu"), dtype=dt)
            out_t.fill_(float(args[0]))
            out_t._kb_scalar_val = float(args[0])
            return out_t
    if name == "norm":
        x = args[0]
        p = kwargs.get("p", args[1] if len(args) > 1 else "fro")
        dim = kwargs.get("dim", args[2] if len(args) > 2 else None)
        kd = bool(kwargs.get("keepdim", args[3] if len(args) > 3 else False))
        dims = _normalize_dims(dim, x.ndim)
        if p in ("fro", 2, 2.0):
            s2 = kbp.reduce_axis(x, dims, "sum_sq", keepdim=kd)
            return kbp._launch_elem_1(kbp.kb_sqrt_kernel, s2)
        if p in (1, 1.0):
            return kbp.reduce_axis(x, dims, "l1", keepdim=kd)
        raise CompilerGapError("norm_p", f"torch.norm p={p}")
    if name == "softmax":
        x = args[0]
        dim = int(args[1] if len(args) > 1 else kwargs.get("dim", -1))
        return kbp.softmax_axis(x, dim, log_softmax=False)
    if name == "log_softmax":
        x = args[0]
        dim = int(args[1] if len(args) > 1 else kwargs.get("dim", -1))
        return kbp.softmax_axis(x, dim, log_softmax=True)
    if name == "logsumexp":
        x = args[0]
        dim = args[1] if len(args) > 1 else kwargs.get("dim", -1)
        kd = bool(args[2] if len(args) > 2 else kwargs.get("keepdim", False))
        dims = _normalize_dims(dim, x.ndim) or tuple(range(x.ndim))
        return kbp.logsumexp_axis(x, dims, keepdim=kd)

    # Scans
    if name == "cumsum":
        x = args[0]
        dim = int(args[1] if len(args) > 1 else kwargs.get("dim", -1))
        return kbp.scan_axis(x, dim, kind="sum", reverse=False, exclusive=False)
    if name == "cumprod":
        x = args[0]
        dim = int(args[1] if len(args) > 1 else kwargs.get("dim", -1))
        return kbp.scan_axis(x, dim, kind="prod", reverse=False, exclusive=False)

    # Losses
    if name == "smooth_l1_loss":
        pred, tgt = args[0], args[1]
        beta = float(kwargs.get("beta", 1.0))
        red = str(kwargs.get("reduction", "mean"))
        if red in ("mean", "sum") and pred.shape == tgt.shape and pred.dtype == torch.float32 and tgt.dtype == torch.float32:
            return kbp.smooth_l1_reduce(pred, tgt, beta, red)
        elem = kbp._launch_elem_2(kbp.kb_smooth_l1_elem_kernel, pred, tgt, beta)
        if red == "none":
            return elem
        return kbp.reduce_axis(elem, None, "sum" if red == "sum" else "mean")
    if name == "kl_div":
        log_p, tgt = args[0], args[1]
        red = str(kwargs.get("reduction", "mean"))
        if kwargs.get("log_target", False):
            raise CompilerGapError("kl_div_log_target", "kl_div(log_target=True)")
        if red in ("mean", "sum", "batchmean") and log_p.shape == tgt.shape and log_p.dtype == torch.float32 and tgt.dtype == torch.float32:
            return kbp.kl_div_reduce(log_p, tgt, red, log_input=False)
        elem = kbp._launch_elem_2(kbp.kb_kl_div_elem_kernel, log_p, tgt)
        if red == "none":
            return elem
        if red == "batchmean":
            total = kbp.reduce_axis(elem, None, "sum")
            return kbp._launch_elem_1(kbp.kb_mul_scalar_kernel, total, float(1.0 / max(1, int(log_p.shape[0]))))
        return kbp.reduce_axis(elem, None, "sum" if red == "sum" else "mean")

    # Allowed allocation helpers
    if name == "zeros_like":
        return torch.zeros_like(args[0])

    # Functional adaptive pooling (missing KB L2 FX alias from #55)
    if name in ("adaptive_avg_pool1d", "adaptive_avg_pool2d", "adaptive_avg_pool3d"):
        sd = 1 if name.endswith("1d") else (2 if name.endswith("2d") else 3)
        x = args[0]
        out_sz = _to_tuple(args[1] if len(args) > 1 else kwargs["output_size"], sd)
        if all(s == 1 for s in out_sz):
            return kbp.reduce_axis(x, tuple(range(2, 2 + sd)), "mean", keepdim=True)
        in_sp = tuple(int(x.shape[2 + i]) for i in range(sd))
        if all(in_sp[i] % out_sz[i] == 0 for i in range(sd)):
            ks = tuple(in_sp[i] // out_sz[i] for i in range(sd))
            return kbp.pool_nd(x, spatial_dims=sd, mode="avg", kernel_size=ks, stride=ks, padding=(0,) * sd, dilation=(1,) * sd)
        raise CompilerGapError("adaptive_pool_nondiv", f"{name} {in_sp}->{out_sz}")

    # Contractions / Linear / Attention
    if name == "linear":
        x, w = args[0], args[1]
        bias = args[2] if len(args) > 2 else kwargs.get("bias", None)
        return matmul_general(x, w.transpose(0, 1), bias=bias)
    if name in ("conv1d", "conv2d", "conv3d"):
        sd = 1 if name.endswith("1d") else (2 if name.endswith("2d") else 3)
        x, w = args[0], args[1]
        bias = args[2] if len(args) > 2 else kwargs.get("bias", None)
        st = _to_tuple(args[3] if len(args) > 3 else kwargs.get("stride", 1), sd)
        pd = _to_tuple(args[4] if len(args) > 4 else kwargs.get("padding", 0), sd)
        dl = _to_tuple(args[5] if len(args) > 5 else kwargs.get("dilation", 1), sd)
        gr = int(args[6] if len(args) > 6 else kwargs.get("groups", 1))
        return conv_nd_general(x, w, bias, spatial_dims=sd, stride=st, padding=pd, dilation=dl, groups=gr, transposed=False)
    if name in ("conv_transpose1d", "conv_transpose2d", "conv_transpose3d"):
        sd = 1 if name.endswith("1d") else (2 if name.endswith("2d") else 3)
        x, w = args[0], args[1]
        bias = args[2] if len(args) > 2 else kwargs.get("bias", None)
        st = _to_tuple(args[3] if len(args) > 3 else kwargs.get("stride", 1), sd)
        pd = _to_tuple(args[4] if len(args) > 4 else kwargs.get("padding", 0), sd)
        op = _to_tuple(args[5] if len(args) > 5 else kwargs.get("output_padding", 0), sd)
        gr = int(args[6] if len(args) > 6 else kwargs.get("groups", 1))
        dl = _to_tuple(args[7] if len(args) > 7 else kwargs.get("dilation", 1), sd)
        return conv_nd_general(x, w, bias, spatial_dims=sd, stride=st, padding=pd, dilation=dl, groups=gr, transposed=True, output_padding=op)
    if name == "einsum":
        return _eval_einsum(str(args[0]), *args[1:])
    if name in ("matmul", "mm", "mv", "bmm"):
        return matmul_general(args[0], args[1])
    if name == "scaled_dot_product_attention":
        q, k, v = args[0], args[1], args[2]
        is_causal = bool(kwargs.get("is_causal", False))
        scale = kwargs.get("scale", None)
        if q.dtype in (torch.bfloat16, torch.float16) and q.shape[-1] in (64, 128) and q.shape[2] == k.shape[2]:
            return k_fa.flash_attention_prefill(q, k, v, causal=is_causal, scale=scale)
        if q.dtype == torch.float32:
            return kbp.fp32_sdpa(q, k, v, scale=scale, is_causal=is_causal)
        raise CompilerGapError("sdpa_unsupported", f"SDPA shape={tuple(q.shape)} dtype={q.dtype}")
    if name in ("argmax", "argmin"):
        dim = args[1] if len(args) > 1 else kwargs.get("dim", None)
        keepdim = bool(args[2] if len(args) > 2 else kwargs.get("keepdim", False))
        return kbp.argmax_argmin_axis(args[0], dim, kind=name, keepdim=keepdim)
    if name == "cross_entropy":
        reduction = str(kwargs.get("reduction", "mean"))
        return kbp.cross_entropy_idx(args[0], args[1], reduction=reduction)
    if name in ("triu", "tril"):
        diag = int(args[1] if len(args) > 1 else kwargs.get("diagonal", 0))
        return kbp.tri_mask_2d(args[0], diagonal=diag, is_upper=(name == "triu"))

    raise CompilerGapError("unsupported_fn", f"FX call_function '{name}' not yet lowered")


def _eval_method(method_name: str, obj: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
    # Pure shape/view ops (100% ALLOWED_ALLOC_OPS)
    if method_name in ("unsqueeze", "squeeze", "view", "reshape", "transpose", "permute", "contiguous", "expand", "clone", "detach", "size", "select", "narrow"):
        return getattr(obj, method_name)(*args, **kwargs)
    if method_name == "mean":
        return _eval_function(torch.mean, (obj, *args), kwargs)
    if method_name == "sum":
        return _eval_function(torch.sum, (obj, *args), kwargs)
    if method_name == "max":
        return _eval_function(torch.max, (obj, *args), kwargs)
    if method_name == "min":
        return _eval_function(torch.min, (obj, *args), kwargs)
    if method_name == "abs":
        return _eval_function(torch.abs, (obj,), {})
    if method_name == "t":
        return obj.transpose(0, 1)
    if method_name in ("add", "sub", "mul", "div"):
        return _eval_binary("truediv" if method_name == "div" else method_name, obj, args[0])
    if method_name in ("relu", "sigmoid", "tanh", "exp", "log", "sqrt", "rsqrt", "clamp", "pow", "softmax", "log_softmax", "cumsum", "cumprod", "argmax", "argmin", "triu", "tril"):
        return _eval_function(method_name, (obj, *args), kwargs)
    raise CompilerGapError("unsupported_method", f"FX call_method '{method_name}' not yet lowered")


def _detect_fused_patterns(gm: fx.GraphModule) -> dict[fx.Node, tuple[str, Any]]:
    """Pure structural FX graph pattern matcher.

    Recognizes algebraic idioms that would otherwise require disallowed `aten.flip`/`aten.cat`:
      1. `flip(x, d) -> cumsum(dim=d) -> flip(dim=d)`  ==>  `scan_axis(x, d, kind='sum', reverse=True)`
      2. `narrow(x, d, 0, L-1) -> cumsum(dim=d) -> cat((zeros_like(...), cumsum), dim=d)`
                                                       ==>  `scan_axis(x, d, kind='sum', exclusive=True)`
    """
    fused: dict[fx.Node, tuple[str, Any]] = {}
    for node in gm.graph.nodes:
        # Pattern 1: flip -> cumsum -> flip (reverse cumsum)
        if node.op == "call_method" and node.target == "flip" and len(node.args) >= 2:
            src = node.args[0]
            dim_out = node.args[1]
            if isinstance(src, fx.Node) and src.op == "call_function" and _fn_name(src.target) == "cumsum":
                cs_in = src.args[0]
                cs_dim = src.args[1] if len(src.args) > 1 else src.kwargs.get("dim", -1)
                if isinstance(cs_in, fx.Node) and cs_in.op == "call_method" and cs_in.target == "flip":
                    dim_in = cs_in.args[1] if len(cs_in.args) > 1 else cs_in.kwargs.get("dims")
                    if dim_in == cs_dim == dim_out:
                        fused[node] = ("reverse_cumsum", (cs_in.args[0], int(cs_dim)))
        # Pattern 2: narrow(0, L-1) -> cumsum -> cat((zeros, cumsum), dim=d) (exclusive cumsum)
        if node.op == "call_function" and _fn_name(node.target) == "cat":
            tensors_arg = node.args[0] if node.args else node.kwargs.get("tensors")
            cat_dim = node.args[1] if len(node.args) > 1 else node.kwargs.get("dim", 0)
            if isinstance(tensors_arg, (tuple, list)) and len(tensors_arg) == 2:
                z_node, cs_node = tensors_arg
                if (
                    isinstance(z_node, fx.Node)
                    and z_node.op == "call_function"
                    and _fn_name(z_node.target) == "zeros_like"
                    and isinstance(cs_node, fx.Node)
                    and cs_node.op == "call_function"
                    and _fn_name(cs_node.target) == "cumsum"
                ):
                    nar = cs_node.args[0]
                    if isinstance(nar, fx.Node) and nar.op == "call_method" and nar.target == "narrow":
                        fused[node] = ("exclusive_cumsum", (nar.args[0], int(cat_dim)))
        # Pattern 3: Structural MatMul/Linear -> ReLU / GELU epilogue fusion
        act_kind: str | None = None
        src_mm: fx.Node | None = None
        if node.op == "call_function" and _fn_name(node.target) in ("relu", "gelu") and len(node.args) >= 1 and isinstance(node.args[0], fx.Node):
            act_kind = _fn_name(node.target)
            src_mm = node.args[0]
        elif node.op == "call_method" and node.target == "relu" and len(node.args) >= 1 and isinstance(node.args[0], fx.Node):
            act_kind = "relu"
            src_mm = node.args[0]
        elif node.op == "call_module" and len(node.args) >= 1 and isinstance(node.args[0], fx.Node):
            sub = gm.get_submodule(str(node.target))
            if isinstance(sub, nn.ReLU):
                act_kind = "relu"
                src_mm = node.args[0]
            elif isinstance(sub, nn.GELU) and getattr(sub, "approximate", "none") == "none":
                act_kind = "gelu"
                src_mm = node.args[0]
        if act_kind is not None and src_mm is not None and len(src_mm.users) == 1:
            if src_mm.op == "call_function" and _fn_name(src_mm.target) in ("matmul", "mm", "bmm") and len(src_mm.args) == 2:
                fused[node] = ("matmul_act", (src_mm.args[0], src_mm.args[1], None, act_kind))
            elif src_mm.op == "call_function" and _fn_name(src_mm.target) == "linear" and len(src_mm.args) >= 2:
                b_node = src_mm.args[2] if len(src_mm.args) > 2 else src_mm.kwargs.get("bias", None)
                fused[node] = ("linear_act", (src_mm.args[0], src_mm.args[1], b_node, act_kind))
            elif src_mm.op == "call_module":
                mm_sub = gm.get_submodule(str(src_mm.target))
                if isinstance(mm_sub, nn.Linear) and len(src_mm.args) >= 1:
                    fused[node] = ("nn_linear_act", (src_mm.args[0], str(src_mm.target), act_kind))

    def _fold_bn_weights(prod_mod: nn.Module, bn_mod: nn.Module, *, pre_scale: float = 1.0) -> tuple[torch.Tensor, torch.Tensor] | None:
        if bn_mod.training or bn_mod.running_mean is None or bn_mod.running_var is None:
            return None
        w = getattr(prod_mod, "weight", None)
        if w is None or not isinstance(w, torch.Tensor):
            return None
        w_d = w.detach()
        out_ch = int(prod_mod.out_channels) if hasattr(prod_mod, "out_channels") else int(prod_mod.out_features)
        if int(bn_mod.num_features) != out_ch or int(bn_mod.running_mean.numel()) != out_ch or int(bn_mod.running_var.numel()) != out_ch:
            return None
        rm = bn_mod.running_mean.detach().to(device=w_d.device, dtype=torch.float32)
        rv = bn_mod.running_var.detach().to(device=w_d.device, dtype=torch.float32)
        inv_std = torch.rsqrt(rv + float(bn_mod.eps))
        gamma = bn_mod.weight.detach().to(device=w_d.device, dtype=torch.float32) if bn_mod.weight is not None else torch.ones_like(rm)
        beta = bn_mod.bias.detach().to(device=w_d.device, dtype=torch.float32) if bn_mod.bias is not None else torch.zeros_like(rm)
        bn_scale = gamma * inv_std
        shift = beta - rm * bn_scale
        scale = float(pre_scale) * bn_scale
        b_raw = getattr(prod_mod, "bias", None)
        b_f32 = b_raw.detach().to(device=w_d.device, dtype=torch.float32) if b_raw is not None else None
        w_f32 = w_d.to(torch.float32)
        if isinstance(prod_mod, (nn.ConvTranspose1d, nn.ConvTranspose2d, nn.ConvTranspose3d)):
            g = int(prod_mod.groups)
            c_in_g = int(w_d.shape[0]) // g
            c_out_g = int(w_d.shape[1])
            k_sp = tuple(int(s) for s in w_d.shape[2:])
            s_view = scale.reshape((g, 1, c_out_g) + (1,) * len(k_sp))
            w_eff = (w_f32.reshape((g, c_in_g, c_out_g, *k_sp)) * s_view).reshape(w_d.shape).to(w_d.dtype).contiguous()
        else:
            w_eff = (w_f32 * scale.reshape((-1,) + (1,) * (w_d.ndim - 1))).to(w_d.dtype).contiguous()
        b_eff = ((b_f32 * scale + shift) if b_f32 is not None else shift).to(w_d.dtype).contiguous()
        return w_eff, b_eff

    def _extract_pre_bn_scale(n_: fx.Node, prev_: fx.Node) -> float | None:
        if n_.kwargs or len(n_.args) != 2:
            return None
        if n_.op == "call_function":
            fn_ = _fn_name(n_.target)
            if (n_.target in (operator.mul, torch.mul, torch.multiply) or fn_ in ("mul", "multiply")):
                other = n_.args[1] if n_.args[0] is prev_ else (n_.args[0] if n_.args[1] is prev_ else None)
                if isinstance(other, (int, float)) and not isinstance(other, bool) and math.isfinite(float(other)) and float(other) != 0.0:
                    return float(other)
            if (n_.target in (operator.truediv, torch.div) or fn_ in ("truediv", "div")) and n_.args[0] is prev_:
                other = n_.args[1]
                if isinstance(other, (int, float)) and not isinstance(other, bool) and math.isfinite(float(other)) and float(other) != 0.0:
                    return 1.0 / float(other)
        elif n_.op == "call_method" and n_.args[0] is prev_:
            m_ = str(n_.target)
            other = n_.args[1]
            if isinstance(other, (int, float)) and not isinstance(other, bool) and math.isfinite(float(other)) and float(other) != 0.0:
                if m_ == "mul":
                    return float(other)
                if m_ == "div":
                    return 1.0 / float(other)
        return None

    # Pattern 3c: Structural `.eval()` BatchNorm Folding (Conv/ConvTranspose/Linear [-> scalar mul/div] -> BatchNorm)
    bn_folded_map: dict[fx.Node, tuple[fx.Node, nn.Module, torch.Tensor, torch.Tensor, torch.Tensor | None, tuple[fx.Node, ...]]] = {}
    for prod_node in gm.graph.nodes:
        if prod_node.op != "call_module" or len(prod_node.users) != 1 or prod_node in fused:
            continue
        prod_sub = gm.get_submodule(str(prod_node.target))
        if not isinstance(prod_sub, (nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.ConvTranspose1d, nn.ConvTranspose2d, nn.ConvTranspose3d, nn.Linear)):
            continue
        nxt_node = next(iter(prod_node.users))
        mid_node: fx.Node | None = None
        pre_s = 1.0
        bn_node = nxt_node
        if bn_node not in fused:
            cand_s = _extract_pre_bn_scale(nxt_node, prod_node)
            if cand_s is not None and len(nxt_node.users) == 1:
                mid_node = nxt_node
                pre_s = cand_s
                bn_node = next(iter(nxt_node.users))
        if bn_node.op != "call_module" or len(bn_node.args) != 1 or bn_node.kwargs or bn_node in fused:
            continue
        bn_sub = gm.get_submodule(str(bn_node.target))
        if not isinstance(bn_sub, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            continue
        folded_wb = _fold_bn_weights(prod_sub, bn_sub, pre_scale=pre_s)
        if folded_wb is None:
            continue
        w_eff, b_eff = folded_wb
        w_eff_t = w_eff.transpose(0, 1).contiguous() if isinstance(prod_sub, nn.Linear) else None
        extra_skips = (mid_node,) if mid_node is not None else ()
        bn_folded_map[bn_node] = (prod_node, prod_sub, w_eff, b_eff, w_eff_t, extra_skips)
        fused[bn_node] = ("bn_folded", (prod_node, str(prod_node.target), w_eff, b_eff, w_eff_t, extra_skips))

    # Pattern 3d: Linear -> folded BN -> ReLU / GELU fusion
    for node in list(gm.graph.nodes):
        if node in fused:
            continue
        ak_f: str | None = None
        if node.op == "call_function" and _fn_name(node.target) in ("relu", "gelu") and len(node.args) >= 1 and isinstance(node.args[0], fx.Node):
            ak_f = _fn_name(node.target)
        elif node.op == "call_method" and node.target == "relu" and len(node.args) >= 1 and isinstance(node.args[0], fx.Node):
            ak_f = "relu"
        elif node.op == "call_module" and len(node.args) >= 1 and isinstance(node.args[0], fx.Node):
            sub_f = gm.get_submodule(str(node.target))
            if isinstance(sub_f, nn.ReLU):
                ak_f = "relu"
            elif isinstance(sub_f, nn.GELU) and getattr(sub_f, "approximate", "none") == "none":
                ak_f = "gelu"
        if ak_f is not None and node.args[0] in bn_folded_map and len(node.args[0].users) == 1:
            bn_n = node.args[0]
            prod_n, prod_m, w_eff, b_eff, w_eff_t, extra_skips = bn_folded_map[bn_n]
            if isinstance(prod_m, nn.Linear) and w_eff_t is not None and not extra_skips:
                fused.pop(bn_n, None)
                bn_folded_map.pop(bn_n, None)
                fused[node] = ("nn_linear_folded_act", (prod_n, bn_n, w_eff_t, b_eff, ak_f))

        # Pattern 3b: Structural RMSNorm `x / sqrt(mean(x^2, dim=d, keepdim=True) + eps)` or `x * rsqrt(...)`
        is_div = (node.op == "call_function" and (node.target in (operator.truediv, torch.div) or _fn_name(node.target) in ("truediv", "div"))) or (node.op == "call_method" and str(node.target) == "div")
        is_mul = (node.op == "call_function" and (node.target in (operator.mul, torch.mul, torch.multiply) or _fn_name(node.target) in ("mul", "multiply"))) or (node.op == "call_method" and str(node.target) == "mul")
        if (is_div or is_mul) and len(node.args) >= 2 and isinstance(node.args[0], fx.Node) and isinstance(node.args[1], fx.Node):
            x_cand, denom_cand = node.args[0], node.args[1]
            for xc, dc, div_form in ((x_cand, denom_cand, True), (denom_cand, x_cand, True)) if False else ((x_cand, denom_cand, is_div), (denom_cand, x_cand, False)):
                if div_form and xc is not node.args[0]:
                    continue
                if len(dc.users) != 1:
                    continue
                add_n = None
                if div_form and ((dc.op == "call_function" and _fn_name(dc.target) == "sqrt") or (dc.op == "call_method" and str(dc.target) == "sqrt")) and dc.args:
                    add_n = dc.args[0]
                elif (not div_form) and ((dc.op == "call_function" and _fn_name(dc.target) == "rsqrt") or (dc.op == "call_method" and str(dc.target) == "rsqrt")) and dc.args:
                    add_n = dc.args[0]
                if not isinstance(add_n, fx.Node) or len(add_n.users) != 1:
                    continue
                is_add_n = (add_n.op == "call_function" and (add_n.target in (operator.add, torch.add) or _fn_name(add_n.target) == "add")) or (add_n.op == "call_method" and str(add_n.target) == "add")
                if not is_add_n or len(add_n.args) < 2:
                    continue
                m_n, eps_v = None, None
                if isinstance(add_n.args[0], fx.Node) and isinstance(add_n.args[1], (int, float)):
                    m_n, eps_v = add_n.args[0], float(add_n.args[1])
                elif isinstance(add_n.args[1], fx.Node) and isinstance(add_n.args[0], (int, float)):
                    m_n, eps_v = add_n.args[1], float(add_n.args[0])
                if m_n is None or len(m_n.users) != 1:
                    continue
                is_mean_n = (m_n.op == "call_function" and _fn_name(m_n.target) == "mean") or (m_n.op == "call_method" and str(m_n.target) == "mean")
                if not is_mean_n or not m_n.args or not isinstance(m_n.args[0], fx.Node):
                    continue
                dims_v = m_n.kwargs.get("dim", m_n.args[1] if len(m_n.args) > 1 else None)
                keepdim_v = bool(m_n.kwargs.get("keepdim", m_n.args[2] if len(m_n.args) > 2 else False))
                sq_n = m_n.args[0]
                if len(sq_n.users) != 1:
                    continue
                is_sq = False
                if ((sq_n.op == "call_function" and (sq_n.target in (operator.mul, torch.mul, torch.multiply) or _fn_name(sq_n.target) in ("mul", "multiply"))) or (sq_n.op == "call_method" and str(sq_n.target) == "mul")) and len(sq_n.args) >= 2 and sq_n.args[0] is xc and sq_n.args[1] is xc:
                    is_sq = True
                elif ((sq_n.op == "call_function" and (sq_n.target in (operator.pow, torch.pow) or _fn_name(sq_n.target) == "pow")) or (sq_n.op == "call_method" and str(sq_n.target) == "pow")) and len(sq_n.args) >= 2 and sq_n.args[0] is xc and sq_n.args[1] == 2:
                    is_sq = True
                if is_sq:
                    dims_t = None if dims_v is None else ((int(dims_v),) if isinstance(dims_v, int) else tuple(int(d) for d in dims_v))
                    if keepdim_v or dims_t is None or len(dims_t) == 1:
                        fused[node] = ("rmsnorm", (xc, dims_t, eps_v, bool(keepdim_v)))
                        break

    # Pattern 4: Structural Conv/ConvTranspose -> [optional BiasAdd] -> 1-2 Pointwise Epilogue Ops
    # General compiler fusion: eliminates 1-2 full GM roundtrips
    # by executing fused bias + pointwise activation(s) inside AscConvEmitter L0C->UB epilogue!
    def _get_attr_obj(gm_: fx.GraphModule, target_: str) -> Any:
        obj_: Any = gm_
        for part_ in target_.split("."):
            obj_ = getattr(obj_, part_)
        return obj_

    def _const_scalar(arg_: Any) -> tuple[bool, float, fx.Node | None]:
        if isinstance(arg_, (int, float)) and not isinstance(arg_, bool):
            return True, float(arg_), None
        if isinstance(arg_, fx.Node):
            if arg_.op == "get_attr":
                obj_ = _get_attr_obj(gm, str(arg_.target))
                if isinstance(obj_, torch.Tensor) and obj_.ndim == 0 and obj_.numel() == 1 and not isinstance(obj_, nn.Parameter):
                    return True, float(obj_.item()), None
            if arg_.op == "call_function" and _fn_name(arg_.target) == "tensor" and len(arg_.args) >= 1:
                v0 = arg_.args[0]
                if isinstance(v0, (int, float)) and not isinstance(v0, bool):
                    return True, float(v0), arg_
        return False, 0.0, None

    def _conv_producer_info(n_: fx.Node) -> tuple[str, int, int | None, bool] | None:
        if n_ in bn_folded_map:
            _, sub_, _, _, _, _ = bn_folded_map[n_]
            if isinstance(sub_, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
                sd_ = 1 if isinstance(sub_, nn.Conv1d) else (2 if isinstance(sub_, nn.Conv2d) else 3)
                if sd_ == 2 and sub_.groups == sub_.in_channels and sub_.groups > 1:
                    return None
                return ("folded_conv", sd_, int(sub_.out_channels), False)
            if isinstance(sub_, (nn.ConvTranspose1d, nn.ConvTranspose2d, nn.ConvTranspose3d)):
                sd_ = 1 if isinstance(sub_, nn.ConvTranspose1d) else (2 if isinstance(sub_, nn.ConvTranspose2d) else 3)
                return ("folded_convt", sd_, int(sub_.out_channels), True)
            return None
        if n_.op == "call_module":
            sub_ = gm.get_submodule(str(n_.target))
            if isinstance(sub_, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
                sd_ = 1 if isinstance(sub_, nn.Conv1d) else (2 if isinstance(sub_, nn.Conv2d) else 3)
                if sd_ == 2 and sub_.groups == sub_.in_channels and sub_.groups > 1:
                    return None  # Keep dedicated SimdVF depthwise kernel cleanly separate
                return ("mod_conv", sd_, int(sub_.out_channels), False)
            if isinstance(sub_, (nn.ConvTranspose1d, nn.ConvTranspose2d, nn.ConvTranspose3d)):
                sd_ = 1 if isinstance(sub_, nn.ConvTranspose1d) else (2 if isinstance(sub_, nn.ConvTranspose2d) else 3)
                return ("mod_convt", sd_, int(sub_.out_channels), True)
        elif n_.op == "call_function":
            fn_ = _fn_name(n_.target)
            if fn_ in ("conv1d", "conv2d", "conv3d"):
                sd_ = 1 if fn_.endswith("1d") else (2 if fn_.endswith("2d") else 3)
                return ("fn_conv", sd_, None, False)
            if fn_ in ("conv_transpose1d", "conv_transpose2d", "conv_transpose3d"):
                sd_ = 1 if fn_.endswith("1d") else (2 if fn_.endswith("2d") else 3)
                return ("fn_convt", sd_, None, True)
        return None

    def _extract_pw_step(n_: fx.Node, prev_: fx.Node) -> tuple[str, tuple[float, ...], list[fx.Node]] | None:
        if n_.op == "call_module" and len(n_.args) == 1 and n_.args[0] is prev_:
            sub_ = gm.get_submodule(str(n_.target))
            if isinstance(sub_, nn.ReLU):
                return ("relu", (), [])
            if isinstance(sub_, nn.LeakyReLU):
                return ("leaky_relu", (float(sub_.negative_slope),), [])
            if isinstance(sub_, nn.GELU):
                return ("gelu", (), [])
            if isinstance(sub_, nn.SiLU):
                return ("silu", (), [])
            if isinstance(sub_, nn.Sigmoid):
                return ("sigmoid", (), [])
            if isinstance(sub_, nn.Tanh):
                return ("tanh", (), [])
            if isinstance(sub_, nn.Hardswish):
                return ("hardswish", (), [])
            if isinstance(sub_, nn.Hardsigmoid):
                return ("hardsigmoid", (), [])
            if isinstance(sub_, nn.Mish):
                return ("mish", (), [])
            if isinstance(sub_, nn.Hardtanh):
                return ("clamp", (float(sub_.min_val), float(sub_.max_val)), [])
            return None
        if n_.op == "call_function" and len(n_.args) >= 1:
            fn_ = _fn_name(n_.target)
            if n_.args[0] is prev_:
                if fn_ in ("relu", "relu_"):
                    return ("relu", (), [])
                if fn_ == "leaky_relu":
                    sl_ = n_.args[1] if len(n_.args) > 1 else n_.kwargs.get("negative_slope", 0.01)
                    if isinstance(sl_, (int, float)):
                        return ("leaky_relu", (float(sl_),), [])
                if fn_ == "gelu":
                    return ("gelu", (), [])
                if fn_ in ("silu", "silu_"):
                    return ("silu", (), [])
                if fn_ in ("sigmoid", "sigmoid_"):
                    return ("sigmoid", (), [])
                if fn_ in ("tanh", "tanh_"):
                    return ("tanh", (), [])
                if fn_ == "hardswish":
                    return ("hardswish", (), [])
                if fn_ == "hardsigmoid":
                    return ("hardsigmoid", (), [])
                if fn_ == "mish":
                    return ("mish", (), [])
                if fn_ == "hardtanh":
                    lo_ = n_.args[1] if len(n_.args) > 1 else n_.kwargs.get("min_val", -1.0)
                    hi_ = n_.args[2] if len(n_.args) > 2 else n_.kwargs.get("max_val", 1.0)
                    if isinstance(lo_, (int, float)) and isinstance(hi_, (int, float)):
                        return ("clamp", (float(lo_), float(hi_)), [])
                if fn_ in ("clamp", "clip"):
                    lo_ = n_.args[1] if len(n_.args) > 1 else n_.kwargs.get("min", None)
                    hi_ = n_.args[2] if len(n_.args) > 2 else n_.kwargs.get("max", None)
                    ok_lo = lo_ is None or (isinstance(lo_, (int, float)) and not isinstance(lo_, bool))
                    ok_hi = hi_ is None or (isinstance(hi_, (int, float)) and not isinstance(hi_, bool))
                    if ok_lo and ok_hi:
                        if lo_ is not None and hi_ is not None:
                            return ("clamp", (float(lo_), float(hi_)), [])
                        if lo_ is not None:
                            return ("max_scalar", (float(lo_),), [])
                        if hi_ is not None:
                            return ("min_scalar", (float(hi_),), [])
                if fn_ in ("clamp_min",):
                    lo_ = n_.args[1] if len(n_.args) > 1 else n_.kwargs.get("min", None)
                    if isinstance(lo_, (int, float)) and not isinstance(lo_, bool):
                        return ("max_scalar", (float(lo_),), [])
                if fn_ in ("clamp_max",):
                    hi_ = n_.args[1] if len(n_.args) > 1 else n_.kwargs.get("max", None)
                    if isinstance(hi_, (int, float)) and not isinstance(hi_, bool):
                        return ("min_scalar", (float(hi_),), [])
            if len(n_.args) == 2 and (n_.args[0] is prev_ or n_.args[1] is prev_):
                other_ = n_.args[1] if n_.args[0] is prev_ else n_.args[0]
                rhs_is_other = n_.args[0] is prev_
                ok_s, val_s, aux_n = _const_scalar(other_)
                if ok_s:
                    aux_l = [aux_n] if aux_n is not None else []
                    if n_.target in (operator.mul, torch.mul, torch.multiply) or fn_ in ("mul", "multiply"):
                        return ("mul_scalar", (val_s,), aux_l)
                    if (n_.target in (operator.truediv, torch.div) or fn_ in ("truediv", "div")) and rhs_is_other and val_s != 0.0:
                        return ("mul_scalar", (1.0 / val_s,), aux_l)
                    if n_.target in (operator.add, torch.add) or fn_ == "add":
                        return ("add_scalar", (val_s,), aux_l)
                    if (n_.target in (operator.sub, torch.sub) or fn_ == "sub") and rhs_is_other:
                        return ("add_scalar", (-val_s,), aux_l)
                    if fn_ in ("min", "minimum"):
                        return ("min_scalar", (val_s,), aux_l)
                    if fn_ in ("max", "maximum"):
                        return ("max_scalar", (val_s,), aux_l)
        if n_.op == "call_method" and len(n_.args) >= 1 and n_.args[0] is prev_:
            m_ = str(n_.target)
            if m_ in ("relu", "relu_"):
                return ("relu", (), [])
            if m_ in ("sigmoid", "sigmoid_"):
                return ("sigmoid", (), [])
            if m_ in ("tanh", "tanh_"):
                return ("tanh", (), [])
            if m_ in ("clamp", "clip"):
                lo_ = n_.args[1] if len(n_.args) > 1 else n_.kwargs.get("min", None)
                hi_ = n_.args[2] if len(n_.args) > 2 else n_.kwargs.get("max", None)
                ok_lo = lo_ is None or (isinstance(lo_, (int, float)) and not isinstance(lo_, bool))
                ok_hi = hi_ is None or (isinstance(hi_, (int, float)) and not isinstance(hi_, bool))
                if ok_lo and ok_hi:
                    if lo_ is not None and hi_ is not None:
                        return ("clamp", (float(lo_), float(hi_)), [])
                    if lo_ is not None:
                        return ("max_scalar", (float(lo_),), [])
                    if hi_ is not None:
                        return ("min_scalar", (float(hi_),), [])
            if len(n_.args) == 2:
                ok_s, val_s, aux_n = _const_scalar(n_.args[1])
                if ok_s:
                    aux_l = [aux_n] if aux_n is not None else []
                    if m_ == "mul":
                        return ("mul_scalar", (val_s,), aux_l)
                    if m_ == "div" and val_s != 0.0:
                        return ("mul_scalar", (1.0 / val_s,), aux_l)
                    if m_ == "add":
                        return ("add_scalar", (val_s,), aux_l)
                    if m_ == "sub":
                        return ("add_scalar", (-val_s,), aux_l)
        return None

    def _try_append_ep(ops_: list[tuple[str, tuple[float, ...]]], op_name: str, ps: tuple[float, ...]) -> bool:
        if ops_:
            prev_op, prev_ps = ops_[-1]
            # Exact algebraic scalar op folding
            if prev_op == "clamp" and op_name == "min_scalar":
                ops_[-1] = ("clamp", (prev_ps[0], min(prev_ps[1], ps[0])))
                return True
            if prev_op == "clamp" and op_name == "max_scalar":
                ops_[-1] = ("clamp", (max(prev_ps[0], ps[0]), prev_ps[1]))
                return True
            if prev_op == "min_scalar" and op_name == "min_scalar":
                ops_[-1] = ("min_scalar", (min(prev_ps[0], ps[0]),))
                return True
            if prev_op == "max_scalar" and op_name == "max_scalar":
                ops_[-1] = ("max_scalar", (max(prev_ps[0], ps[0]),))
                return True
            if prev_op == "max_scalar" and op_name == "min_scalar" and prev_ps[0] <= ps[0]:
                ops_[-1] = ("clamp", (prev_ps[0], ps[0]))
                return True
            if prev_op == "min_scalar" and op_name == "max_scalar" and ps[0] <= prev_ps[0]:
                ops_[-1] = ("clamp", (ps[0], prev_ps[0]))
                return True
            if prev_op == "mul_scalar" and op_name == "mul_scalar":
                ops_[-1] = ("mul_scalar", (prev_ps[0] * ps[0],))
                return True
            if prev_op == "add_scalar" and op_name == "add_scalar":
                ops_[-1] = ("add_scalar", (prev_ps[0] + ps[0],))
                return True
        if len(ops_) == 0:
            ops_.append((op_name, ps))
            return True
        if len(ops_) == 1 and (len(ops_[0][1]) + len(ps) <= 2):
            ops_.append((op_name, ps))
            return True
        return False

    def _extract_ch_attr(arg_: Any, sd_c_: int, c_out_c_: int | None) -> torch.Tensor | None:
        if not (isinstance(arg_, fx.Node) and arg_.op == "get_attr"):
            return None
        t_obj = _get_attr_obj(gm, str(arg_.target))
        if not isinstance(t_obj, torch.Tensor):
            return None
        sh = tuple(t_obj.shape)
        is_ch = (
            (t_obj.ndim == sd_c_ + 1 and (c_out_c_ is None or sh[0] == c_out_c_) and all(d == 1 for d in sh[1:]))
            or (t_obj.ndim == sd_c_ + 2 and sh[0] == 1 and (c_out_c_ is None or sh[1] == c_out_c_) and all(d == 1 for d in sh[2:]))
        )
        if not is_ch:
            return None
        return t_obj.detach().reshape(-1)

    for conv_node in gm.graph.nodes:
        cinfo = _conv_producer_info(conv_node)
        if cinfo is None or len(conv_node.users) != 1:
            continue
        _, sd_c, c_out_c, _ = cinfo
        cur = conv_node
        consumed: list[fx.Node] = [conv_node]
        extra_bias_node: fx.Node | None = None

        # Resolve underlying nn.Module if static channel-affine folding is eligible
        base_mod: nn.Module | None = None
        base_w: torch.Tensor | None = None
        base_b: torch.Tensor | None = None
        if conv_node in bn_folded_map:
            _opn, _bm, _we, _be, _, _ = bn_folded_map[conv_node]
            if isinstance(_bm, (nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.ConvTranspose1d, nn.ConvTranspose2d, nn.ConvTranspose3d)) and not _bm.training:
                base_mod, base_w, base_b = _bm, _we, _be
        elif conv_node.op == "call_module":
            _bm = gm.get_submodule(str(conv_node.target))
            if isinstance(_bm, (nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.ConvTranspose1d, nn.ConvTranspose2d, nn.ConvTranspose3d)) and not _bm.training and isinstance(_bm.weight, torch.Tensor):
                base_mod = _bm
                base_w = _bm.weight.detach()
                base_b = _bm.bias.detach() if _bm.bias is not None else None

        # Step 4a: Fold any consecutive static get_attr per-channel affine chain (add/sub/mul/div) into (W_eff, b_eff)
        aff_folded = False
        aff_s: torch.Tensor | None = None
        aff_b: torch.Tensor | None = None
        if base_mod is not None and base_w is not None and c_out_c is not None:
            aff_s = torch.ones((c_out_c,), device=base_w.device, dtype=torch.float32)
            aff_b = torch.zeros((c_out_c,), device=base_w.device, dtype=torch.float32)
            while len(cur.users) == 1:
                nxt = next(iter(cur.users))
                if nxt in fused or nxt.kwargs or len(nxt.args) != 2:
                    break
                fn_n = _fn_name(nxt.target) if nxt.op == "call_function" else (str(nxt.target) if nxt.op == "call_method" else "")
                is_add = (nxt.op == "call_function" and (nxt.target in (operator.add, torch.add) or fn_n == "add")) or (nxt.op == "call_method" and fn_n == "add")
                is_sub = (nxt.op == "call_function" and (nxt.target in (operator.sub, torch.sub) or fn_n == "sub")) or (nxt.op == "call_method" and fn_n == "sub")
                is_mul = (nxt.op == "call_function" and (nxt.target in (operator.mul, torch.mul, torch.multiply) or fn_n in ("mul", "multiply"))) or (nxt.op == "call_method" and fn_n == "mul")
                is_div = (nxt.op == "call_function" and (nxt.target in (operator.truediv, torch.div) or fn_n in ("truediv", "div"))) or (nxt.op == "call_method" and fn_n == "div")
                if is_add and (nxt.args[0] is cur or nxt.args[1] is cur):
                    other = nxt.args[1] if nxt.args[0] is cur else nxt.args[0]
                    t_ch = _extract_ch_attr(other, sd_c, c_out_c)
                    if t_ch is not None:
                        aff_b = aff_b + t_ch.to(device=base_w.device, dtype=torch.float32)
                        aff_folded = True
                        cur = nxt
                        consumed.append(cur)
                        continue
                elif is_sub and nxt.args[0] is cur:
                    t_ch = _extract_ch_attr(nxt.args[1], sd_c, c_out_c)
                    if t_ch is not None:
                        aff_b = aff_b - t_ch.to(device=base_w.device, dtype=torch.float32)
                        aff_folded = True
                        cur = nxt
                        consumed.append(cur)
                        continue
                elif is_mul and (nxt.args[0] is cur or nxt.args[1] is cur):
                    other = nxt.args[1] if nxt.args[0] is cur else nxt.args[0]
                    t_ch = _extract_ch_attr(other, sd_c, c_out_c)
                    if t_ch is not None:
                        sc = t_ch.to(device=base_w.device, dtype=torch.float32)
                        if bool(torch.isfinite(sc).all()):
                            aff_s = aff_s * sc
                            aff_b = aff_b * sc
                            aff_folded = True
                            cur = nxt
                            consumed.append(cur)
                            continue
                elif is_div and nxt.args[0] is cur:
                    t_ch = _extract_ch_attr(nxt.args[1], sd_c, c_out_c)
                    if t_ch is not None:
                        dv = t_ch.to(device=base_w.device, dtype=torch.float32)
                        if bool(torch.isfinite(dv).all()) and bool((dv != 0).all()):
                            sc = 1.0 / dv
                            aff_s = aff_s * sc
                            aff_b = aff_b * sc
                            aff_folded = True
                            cur = nxt
                            consumed.append(cur)
                            continue
                break
        else:
            # Functional Conv fallback: single optional immediate channel BiasAdd
            nxt = next(iter(cur.users))
            if (
                nxt.op == "call_function"
                and (nxt.target in (operator.add, torch.add) or _fn_name(nxt.target) == "add")
                and len(nxt.args) == 2
                and (nxt.args[0] is cur or nxt.args[1] is cur)
            ):
                other_b = nxt.args[1] if nxt.args[0] is cur else nxt.args[0]
                if _extract_ch_attr(other_b, sd_c, c_out_c) is not None:
                    extra_bias_node = other_b
                    cur = nxt
                    consumed.append(cur)

        # Step 4b: Greedy walk along single-user pointwise epilogue chain (fits 2-op / 2-param SIMD budget)
        ep_ops: list[tuple[str, tuple[float, ...]]] = []
        aux_nodes: list[fx.Node] = []
        while len(cur.users) == 1:
            cand = next(iter(cur.users))
            if cand in fused:
                break
            step = _extract_pw_step(cand, cur)
            if step is None:
                break
            op_name, ps, aux_l = step
            if not _try_append_ep(ep_ops, op_name, ps):
                break
            aux_nodes.extend(aux_l)
            cur = cand
            consumed.append(cur)

        if cur is not conv_node:
            ep1 = ep_ops[0][0] if len(ep_ops) >= 1 else "none"
            ep2 = ep_ops[1][0] if len(ep_ops) >= 2 else "none"
            p0 = 0.0
            p1 = 0.0
            if len(ep_ops) == 1:
                if len(ep_ops[0][1]) >= 1:
                    p0 = ep_ops[0][1][0]
                if len(ep_ops[0][1]) >= 2:
                    p1 = ep_ops[0][1][1]
            elif len(ep_ops) == 2:
                ps1, ps2 = ep_ops[0][1], ep_ops[1][1]
                if len(ps1) == 0:
                    if len(ps2) >= 1:
                        p0 = ps2[0]
                    if len(ps2) >= 2:
                        p1 = ps2[1]
                elif len(ps1) == 1:
                    p0 = ps1[0]
                    if len(ps2) >= 1:
                        p1 = ps2[0]
                else:
                    p0, p1 = ps1[0], ps1[1]
            # consumed[:-1] are skipped intermediate nodes (including conv_node); cur is the fused output node
            skip_set = list(consumed[:-1])
            folded_wb: tuple[torch.Tensor, torch.Tensor] | None = None
            real_conv_n = conv_node
            if conv_node in bn_folded_map:
                orig_pn, _, w_eff, b_eff, _, extra_skips = bn_folded_map[conv_node]
                skip_set.append(orig_pn)
                skip_set.extend(extra_skips)
                fused.pop(conv_node, None)
                real_conv_n = orig_pn
                folded_wb = (w_eff, b_eff)
            if aff_folded and base_mod is not None and base_w is not None and aff_s is not None and aff_b is not None:
                w_f32 = base_w.to(torch.float32)
                b_f32 = base_b.to(device=base_w.device, dtype=torch.float32) if base_b is not None else None
                if isinstance(base_mod, (nn.ConvTranspose1d, nn.ConvTranspose2d, nn.ConvTranspose3d)):
                    g_a = int(base_mod.groups)
                    ci_g = int(base_w.shape[0]) // g_a
                    co_g = int(base_w.shape[1])
                    k_sp = tuple(int(s) for s in base_w.shape[2:])
                    s_view = aff_s.reshape((g_a, 1, co_g) + (1,) * len(k_sp))
                    w_new = (w_f32.reshape((g_a, ci_g, co_g, *k_sp)) * s_view).reshape(base_w.shape).to(base_w.dtype).contiguous()
                else:
                    w_new = (w_f32 * aff_s.reshape((-1,) + (1,) * (base_w.ndim - 1))).to(base_w.dtype).contiguous()
                b_new = ((b_f32 * aff_s + aff_b) if b_f32 is not None else aff_b).to(base_w.dtype).contiguous()
                folded_wb = (w_new, b_new)
            for an in aux_nodes:
                if an.op != "placeholder" and all((u in consumed) for u in an.users):
                    skip_set.append(an)
            fused[cur] = ("conv_epilogue", (real_conv_n, extra_bias_node, ep1, ep2, p0, p1, tuple(skip_set), folded_wb))

    # Pattern 4b: Fused kl_div(log(x), tgt) -> zero-HBM-scratch stream_wide_row kl_div_log_in_sum
    for node in gm.graph.nodes:
        if node in fused or node.op != "call_function" or _fn_name(node.target) != "kl_div":
            continue
        if len(node.args) < 2 or not isinstance(node.args[0], fx.Node) or not isinstance(node.args[1], fx.Node):
            continue
        if node.kwargs.get("log_target", False):
            continue
        red_val = str(node.kwargs.get("reduction", "mean"))
        if red_val not in ("mean", "sum", "batchmean"):
            continue
        log_n = node.args[0]
        is_log = (
            (log_n.op == "call_function" and _fn_name(log_n.target) == "log" and len(log_n.args) == 1 and not log_n.kwargs)
            or (log_n.op == "call_method" and str(log_n.target) == "log" and len(log_n.args) == 1 and not log_n.kwargs)
        )
        if is_log and isinstance(log_n.args[0], fx.Node) and len(log_n.users) == 1 and log_n not in fused:
            fused[node] = ("kl_div_log_in", (log_n, log_n.args[0], node.args[1], red_val))

    # Pattern 4c: Fused HingeLoss: mean/sum(clamp(1 - a * b, min=0)) or mean/sum(relu(1 - a * b))
    for node in gm.graph.nodes:
        if node in fused:
            continue
        red_k: str | None = None
        if node.op == "call_function" and _fn_name(node.target) in ("mean", "sum") and len(node.args) == 1 and not node.kwargs:
            red_k = _fn_name(node.target)
        elif node.op == "call_method" and str(node.target) in ("mean", "sum") and len(node.args) == 1 and not node.kwargs:
            red_k = str(node.target)
        if red_k is None or not isinstance(node.args[0], fx.Node):
            continue
        cl_n = node.args[0]
        if cl_n in fused or len(cl_n.users) != 1:
            continue
        sub_n: fx.Node | None = None
        if cl_n.op == "call_function":
            cfn = _fn_name(cl_n.target)
            if cfn in ("clamp", "clip") and len(cl_n.args) >= 1 and isinstance(cl_n.args[0], fx.Node):
                lo_v = cl_n.args[1] if len(cl_n.args) > 1 else cl_n.kwargs.get("min", None)
                hi_v = cl_n.args[2] if len(cl_n.args) > 2 else cl_n.kwargs.get("max", None)
                if lo_v in (0, 0.0) and hi_v is None:
                    sub_n = cl_n.args[0]
            elif cfn == "clamp_min" and len(cl_n.args) >= 1 and isinstance(cl_n.args[0], fx.Node):
                lo_v = cl_n.args[1] if len(cl_n.args) > 1 else cl_n.kwargs.get("min", None)
                if lo_v in (0, 0.0):
                    sub_n = cl_n.args[0]
            elif cfn in ("relu", "relu_") and len(cl_n.args) == 1 and isinstance(cl_n.args[0], fx.Node):
                sub_n = cl_n.args[0]
        elif cl_n.op == "call_method" and len(cl_n.args) >= 1 and isinstance(cl_n.args[0], fx.Node):
            cmn = str(cl_n.target)
            if cmn in ("clamp", "clip"):
                lo_v = cl_n.args[1] if len(cl_n.args) > 1 else cl_n.kwargs.get("min", None)
                hi_v = cl_n.args[2] if len(cl_n.args) > 2 else cl_n.kwargs.get("max", None)
                if lo_v in (0, 0.0) and hi_v is None:
                    sub_n = cl_n.args[0]
            elif cmn == "clamp_min":
                lo_v = cl_n.args[1] if len(cl_n.args) > 1 else cl_n.kwargs.get("min", None)
                if lo_v in (0, 0.0):
                    sub_n = cl_n.args[0]
            elif cmn in ("relu", "relu_"):
                sub_n = cl_n.args[0]
        if sub_n is None or sub_n in fused or len(sub_n.users) != 1:
            continue
        mul_n: fx.Node | None = None
        if sub_n.op == "call_function" and len(sub_n.args) == 2 and not sub_n.kwargs:
            sfn = _fn_name(sub_n.target)
            if (sub_n.target in (operator.sub, torch.sub) or sfn == "sub") and sub_n.args[0] in (1, 1.0) and isinstance(sub_n.args[1], fx.Node):
                mul_n = sub_n.args[1]
            elif sfn == "rsub" and isinstance(sub_n.args[0], fx.Node) and sub_n.args[1] in (1, 1.0):
                mul_n = sub_n.args[0]
        elif sub_n.op == "call_method" and str(sub_n.target) == "rsub" and len(sub_n.args) == 2 and isinstance(sub_n.args[0], fx.Node) and sub_n.args[1] in (1, 1.0):
            mul_n = sub_n.args[0]
        if mul_n is None or mul_n in fused or len(mul_n.users) != 1:
            continue
        is_m = (
            (mul_n.op == "call_function" and (mul_n.target in (operator.mul, torch.mul, torch.multiply) or _fn_name(mul_n.target) in ("mul", "multiply")) and len(mul_n.args) == 2 and not mul_n.kwargs)
            or (mul_n.op == "call_method" and str(mul_n.target) == "mul" and len(mul_n.args) == 2 and not mul_n.kwargs)
        )
        if is_m and isinstance(mul_n.args[0], fx.Node) and isinstance(mul_n.args[1], fx.Node):
            fused[node] = ("hinge_loss", (mul_n.args[0], mul_n.args[1], red_k, (mul_n, sub_n, cl_n)))

    return fused


def compile_fx_module(ref_model: nn.Module) -> Callable[..., Any]:
    """Trace an inference model, then specialize the supported kernels at call time."""
    if any(module.training for module in ref_model.modules()):
        raise ValueError("This FX frontend supports inference only. Call model.eval() before compilation.")
    if type(ref_model).__module__.startswith("torch.nn.") and not isinstance(ref_model, (nn.Sequential, nn.ModuleList, nn.ModuleDict)):
        return lambda *inputs, **kwargs: _eval_module(ref_model, inputs, kwargs)
    gm = fx.symbolic_trace(ref_model)
    fused_map = _detect_fused_patterns(gm)

    # Identify dead nodes whose only users are consumed by a fused structural pattern
    skip_nodes: set[fx.Node] = set()
    for out_node, (pat_kind, pat_data) in fused_map.items():
        if pat_kind == "conv_epilogue":
            for sn in pat_data[6]:
                skip_nodes.add(sn)
            continue
        if pat_kind == "kl_div_log_in":
            skip_nodes.add(pat_data[0])
            continue
        if pat_kind == "hinge_loss":
            skip_nodes.update(pat_data[3])
            continue
        if pat_kind == "nn_linear_folded_act":
            skip_nodes.add(pat_data[0])
            skip_nodes.add(pat_data[1])
            continue
        if pat_kind == "bn_folded":
            skip_nodes.add(pat_data[0])
            skip_nodes.update(pat_data[5])
            continue
        if pat_kind in ("matmul_act", "linear_act", "nn_linear_act"):
            # Skip only the direct producer node consumed exclusively by out_node
            for inp in out_node.all_input_nodes:
                if inp.op != "placeholder" and all((u is out_node or u in skip_nodes) for u in inp.users):
                    skip_nodes.add(inp)
            continue
        orig_x = pat_data[0]
        stack = [a for a in out_node.all_input_nodes if a is not orig_x]
        while stack:
            cur = stack.pop()
            if cur is orig_x or cur.op == "placeholder" or cur in skip_nodes:
                continue
            if all((u is out_node or u in skip_nodes) for u in cur.users):
                skip_nodes.add(cur)
                for inp in cur.all_input_nodes:
                    if inp is not orig_x:
                        stack.append(inp)

    placeholders = [n for n in gm.graph.nodes if n.op == "placeholder"]
    submodules = dict(gm.named_modules())
    bn_const_affine: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for mod_name, sub_mod in submodules.items():
        if (
            isinstance(sub_mod, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d))
            and not sub_mod.training
            and sub_mod.running_mean is not None
            and sub_mod.running_var is not None
        ):
            with torch.no_grad():
                rm = sub_mod.running_mean.detach().to(dtype=torch.float32)
                rv = sub_mod.running_var.detach().to(dtype=torch.float32)
                inv_s = torch.rsqrt(rv + float(sub_mod.eps))
                sc = (sub_mod.weight.detach().to(dtype=torch.float32) * inv_s) if sub_mod.weight is not None else inv_s
                sh = (sub_mod.bias.detach().to(dtype=torch.float32) - rm * sc) if sub_mod.bias is not None else (-rm * sc)
                bn_const_affine[mod_name] = (sc.reshape((-1,)).contiguous(), sh.reshape((-1,)).contiguous())

    def _resolve(arg: Any, env: dict[fx.Node, Any]) -> Any:
        if isinstance(arg, fx.Node):
            return env[arg]
        if isinstance(arg, tuple):
            return tuple(_resolve(a, env) for a in arg)
        if isinstance(arg, list):
            return [_resolve(a, env) for a in arg]
        if isinstance(arg, dict):
            return {k: _resolve(v, env) for k, v in arg.items()}
        return arg

    def _run(*inputs: Any) -> Any:
        env: dict[fx.Node, Any] = {}
        for ph, val in zip(placeholders, inputs):
            env[ph] = val
        for node in gm.graph.nodes:
            if node.op == "placeholder" or node in skip_nodes:
                continue
            if node in fused_map:
                pat_kind, pat_data = fused_map[node]
                if pat_kind == "reverse_cumsum":
                    src_node, dim_val = pat_data
                    env[node] = kbp.scan_axis(env[src_node], dim_val, kind="sum", reverse=True, exclusive=False)
                elif pat_kind == "exclusive_cumsum":
                    src_node, dim_val = pat_data
                    env[node] = kbp.scan_axis(env[src_node], dim_val, kind="sum", reverse=False, exclusive=True)
                elif pat_kind == "matmul_act":
                    a_n, b_n, _, ak = pat_data
                    env[node] = matmul_general(_resolve(a_n, env), _resolve(b_n, env), act=ak)
                elif pat_kind == "linear_act":
                    x_n, w_n, bias_n, ak = pat_data
                    w_t = _resolve(w_n, env).transpose(0, 1)
                    b_v = _resolve(bias_n, env) if bias_n is not None else None
                    env[node] = matmul_general(_resolve(x_n, env), w_t, bias=b_v, act=ak)
                elif pat_kind == "nn_linear_act":
                    x_n, mod_key, ak = pat_data
                    lin_m = submodules[mod_key]
                    env[node] = matmul_general(_resolve(x_n, env), lin_m.weight.transpose(0, 1), bias=lin_m.bias, act=ak)
                elif pat_kind == "bn_folded":
                    prod_n, mod_key, w_eff, b_eff, w_eff_t, _ = pat_data
                    prod_m = submodules[mod_key]
                    xv = _resolve(prod_n.args[0], env)
                    if isinstance(prod_m, nn.Linear):
                        if xv.ndim == 2 and w_eff_t is not None:
                            env[node] = matmul_general(xv, w_eff_t, bias=b_eff)
                        else:
                            lin_out = _eval_module(prod_m, (xv,), {})
                            env[node] = _eval_module(submodules[node.target], (lin_out,), {})
                    else:
                        is_tr = isinstance(prod_m, (nn.ConvTranspose1d, nn.ConvTranspose2d, nn.ConvTranspose3d))
                        sd = 1 if isinstance(prod_m, (nn.Conv1d, nn.ConvTranspose1d)) else (2 if isinstance(prod_m, (nn.Conv2d, nn.ConvTranspose2d)) else 3)
                        env[node] = conv_nd_general(
                            xv, w_eff, b_eff,
                            spatial_dims=sd,
                            stride=_to_tuple(prod_m.stride, sd),
                            padding=_to_tuple(prod_m.padding, sd),
                            dilation=_to_tuple(prod_m.dilation, sd),
                            groups=int(prod_m.groups),
                            transposed=is_tr,
                            output_padding=_to_tuple(prod_m.output_padding, sd) if is_tr else (),
                        )
                elif pat_kind == "nn_linear_folded_act":
                    prod_n, bn_n, w_eff_t, b_eff, ak = pat_data
                    prod_m = submodules[prod_n.target]
                    xv = _resolve(prod_n.args[0], env)
                    if xv.ndim == 2:
                        env[node] = matmul_general(xv, w_eff_t, bias=b_eff, act=ak)
                    else:
                        lin_out = _eval_module(prod_m, (xv,), {})
                        bn_out = _eval_module(submodules[bn_n.target], (lin_out,), {})
                        env[node] = kbp._launch_elem_1(kbp.kb_relu_kernel if ak == "relu" else kbp.kb_gelu_kernel, bn_out)
                elif pat_kind == "kl_div_log_in":
                    _, x_n, tgt_n, red_v = pat_data
                    xv = _resolve(x_n, env)
                    tv = _resolve(tgt_n, env)
                    if xv.shape == tv.shape and xv.dtype == torch.float32 and tv.dtype == torch.float32:
                        env[node] = kbp.kl_div_reduce(xv, tv, red_v, log_input=True)
                    else:
                        lp = kbp._launch_elem_1(kbp.kb_log_kernel, xv)
                        env[node] = _eval_function(node.target, (lp, tv), dict(node.kwargs))
                elif pat_kind == "hinge_loss":
                    a_n, b_n, red_v, _ = pat_data
                    av = _resolve(a_n, env)
                    bv = _resolve(b_n, env)
                    if av.dtype == torch.float32 and bv.dtype == torch.float32:
                        if av.ndim >= 2 and (bv.shape == av.shape or (bv.ndim == 1 and int(bv.shape[0]) == int(av.shape[-1]))):
                            env[node] = kbp.hinge_loss_reduce(av, bv, red_v)
                        elif bv.ndim >= 2 and (av.ndim == 1 and int(av.shape[0]) == int(bv.shape[-1])):
                            env[node] = kbp.hinge_loss_reduce(bv, av, red_v)
                        else:
                            env[node] = kbp.hinge_loss_reduce(av, bv, red_v)
                    else:
                        raise CompilerGapError("hinge_loss_dtype", "Fused hinge loss requires two FP32 inputs")
                elif pat_kind == "rmsnorm":
                    x_n, dims_t, eps_v, keepdim_v = pat_data
                    xv = _resolve(x_n, env)
                    r_size = xv.numel() if dims_t is None else math.prod(int(xv.shape[d % xv.ndim]) for d in dims_t)
                    sq = kbp.reduce_axis(xv, dims_t, "sum_sq", keepdim=keepdim_v if dims_t is not None else True)
                    inv_r = kbp._launch_elem_1(kbp.kb_rsqrt_kernel, kbp._launch_elem_1(kbp.kb_add_scalar_kernel, kbp._launch_elem_1(kbp.kb_mul_scalar_kernel, sq, float(1.0 / max(1, r_size))), float(eps_v)))
                    env[node] = kbp._launch_elem_2(kbp.kb_mul_kernel, xv, inv_r)
                elif pat_kind == "conv_epilogue":
                    conv_n, extra_b_n, ep1, ep2, p0, p1, _, folded_wb = pat_data
                    r_args = _resolve(conv_n.args, env)
                    r_kw = _resolve(conv_n.kwargs, env)
                    extra_b = _resolve(extra_b_n, env).reshape(-1).contiguous() if extra_b_n is not None else None
                    if conv_n.op == "call_module":
                        cm = submodules[conv_n.target]
                        is_tr = isinstance(cm, (nn.ConvTranspose1d, nn.ConvTranspose2d, nn.ConvTranspose3d))
                        sd = 1 if isinstance(cm, (nn.Conv1d, nn.ConvTranspose1d)) else (2 if isinstance(cm, (nn.Conv2d, nn.ConvTranspose2d)) else 3)
                        cw_eff, eff_b = folded_wb if folded_wb is not None else (cm.weight, cm.bias)
                        if extra_b is not None:
                            eff_b = extra_b if eff_b is None else kbp._launch_elem_2(kbp.kb_add_kernel if eff_b.dtype == torch.float32 else kbp.kb_add_simt_kernel, eff_b, extra_b)
                        env[node] = conv_nd_general(
                            r_args[0], cw_eff, eff_b,
                            spatial_dims=sd,
                            stride=_to_tuple(cm.stride, sd),
                            padding=_to_tuple(cm.padding, sd),
                            dilation=_to_tuple(cm.dilation, sd),
                            groups=int(cm.groups),
                            transposed=is_tr,
                            output_padding=_to_tuple(cm.output_padding, sd) if is_tr else (),
                            ep_op1=ep1, ep_op2=ep2, ep_p0=p0, ep_p1=p1,
                        )
                    else:
                        fn_n = _fn_name(conv_n.target)
                        is_tr = fn_n.startswith("conv_transpose")
                        sd = 1 if fn_n.endswith("1d") else (2 if fn_n.endswith("2d") else 3)
                        cx, cw = r_args[0], r_args[1]
                        cb_ = r_args[2] if len(r_args) > 2 else r_kw.get("bias", None)
                        if extra_b is not None:
                            cb_ = extra_b if cb_ is None else kbp._launch_elem_2(kbp.kb_add_kernel if cb_.dtype == torch.float32 else kbp.kb_add_simt_kernel, cb_, extra_b)
                        st = _to_tuple(r_args[3] if len(r_args) > 3 else r_kw.get("stride", 1), sd)
                        pd = _to_tuple(r_args[4] if len(r_args) > 4 else r_kw.get("padding", 0), sd)
                        if is_tr:
                            op_ = _to_tuple(r_args[5] if len(r_args) > 5 else r_kw.get("output_padding", 0), sd)
                            gr = int(r_args[6] if len(r_args) > 6 else r_kw.get("groups", 1))
                            dl = _to_tuple(r_args[7] if len(r_args) > 7 else r_kw.get("dilation", 1), sd)
                        else:
                            op_ = ()
                            dl = _to_tuple(r_args[5] if len(r_args) > 5 else r_kw.get("dilation", 1), sd)
                            gr = int(r_args[6] if len(r_args) > 6 else r_kw.get("groups", 1))
                        env[node] = conv_nd_general(
                            cx, cw, cb_,
                            spatial_dims=sd, stride=st, padding=pd, dilation=dl,
                            groups=gr, transposed=is_tr, output_padding=op_,
                            ep_op1=ep1, ep_op2=ep2, ep_p0=p0, ep_p1=p1,
                        )
                continue
            if node.op == "get_attr":
                attr_obj: Any = gm
                for part in node.target.split("."):
                    attr_obj = getattr(attr_obj, part)
                env[node] = attr_obj
            elif node.op == "call_module":
                r_args = _resolve(node.args, env)
                r_kw = _resolve(node.kwargs, env)
                if (
                    node.target in bn_const_affine
                    and not submodules[node.target].training
                    and len(r_args) == 1
                    and not r_kw
                    and isinstance(r_args[0], torch.Tensor)
                ):
                    xv = r_args[0]
                    sc1, sh1 = bn_const_affine[node.target]
                    if sc1.device == xv.device:
                        xc = xv.contiguous()
                        out = torch.empty_like(xc)
                        c_dim = int(xc.shape[1])
                        if xc.ndim == 2:
                            n_rows = int(xc.shape[0])
                            kbp.kb_row_affine_simd_kernel[(n_rows,)](xc, sc1, sh1, out, n_rows, c_dim, BLOCK_N=kbp._BLOCK)
                        else:
                            n_b = int(xc.shape[0])
                            inner = math.prod(int(s) for s in xc.shape[2:])
                            total_slices = n_b * c_dim
                            kbp.kb_channel_affine_simd_kernel[(total_slices,)](
                                xc, sc1, sh1, out, total_slices, c_dim, inner, BLOCK_N=kbp._BLOCK,
                            )
                        env[node] = out
                        continue
                env[node] = _eval_module(submodules[node.target], r_args, r_kw)
            elif node.op == "call_function":
                r_args = _resolve(node.args, env)
                r_kw = _resolve(node.kwargs, env)
                env[node] = _eval_function(node.target, r_args, r_kw)
            elif node.op == "call_method":
                r_args = _resolve(node.args, env)
                r_kw = _resolve(node.kwargs, env)
                env[node] = _eval_method(str(node.target), r_args[0], r_args[1:], r_kw)
            elif node.op == "output":
                return _resolve(node.args[0], env)
        raise RuntimeError("FX graph terminated without output node")

    return _run


__all__ = [
    "CompilerGapError",
    "compile_fx_module",
    "get_dispatch_count",
    "conv_nd_general",
    "get_last_telemetry",
    "matmul_general",
    "reset_dispatch_count",
    "w4a16_dequant_gemm",
]
