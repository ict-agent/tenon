"""M1Triton Co-Design DSL extensions and hardware specialization hints (`tlx`)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class StructureHint:
    """Matrix sparsity/symmetry hint lowered to TenonHL structure metadata."""

    kind: str = "dense"
    diagonal_offset: int = 0
    is_unit_diagonal: bool = False


@dataclass(frozen=True)
class TileSpecHint:
    """Explicit M1 Max SIMD-group tile schedule hint."""

    bm: int = 64
    bn: int = 64
    bk: int = 16
    num_simdgroups: int = 4
    double_buffer: bool = False
    split_k: int = 1
    swizzle_w: int = 8


@dataclass(frozen=True)
class VecWidthHint:
    """Memory vectorization width hint (1, 2, or 4)."""

    width: int = 4


@dataclass(frozen=True)
class LayoutHint:
    """Tensor memory layout hint."""

    layout: str = "nchw"
    prefer_vec4: bool = True


@dataclass(frozen=True)
class PersistentGridHint:
    """Persistent threadgroup grid hint for Apple M1 Max GPU cores."""

    enabled: bool = True
    max_tgs_per_core: int = 2
    swizzle_w: int = 8


@dataclass(frozen=True)
class EpilogueStepHint:
    """Single step in a composable register-level epilogue DAG."""

    op: str
    param0: float = 0.0
    param1: float = 0.0
    arg_idx: int = -1


@dataclass(frozen=True)
class EpilogueDAGHint:
    """Composable register-level post-op DAG hint."""

    steps: tuple[EpilogueStepHint, ...] = ()


@dataclass(frozen=True)
class FusedTailHint:
    """Producer-consumer reduction or pooling tail hint."""

    kind: str = "none"
    kernel_size: int = 1
    stride: int = 1
    post_scale: float = 1.0
    keep_dims: bool = True


def _jit_only(name: str) -> Any:
    raise RuntimeError(f"tlx.{name} is a Co-Design DSL primitive and must be called inside an @m1triton.jit kernel.")


def structure(
    tensor_or_kind: Any = None,
    kind: str | None = None,
    *,
    diagonal_offset: int = 0,
    is_unit_diagonal: bool = False,
) -> StructureHint:
    """Annotate a matrix tile or kernel with algebraic structure metadata."""
    if kind is None and isinstance(tensor_or_kind, str):
        return StructureHint(
            kind=tensor_or_kind,
            diagonal_offset=int(diagonal_offset),
            is_unit_diagonal=bool(is_unit_diagonal),
        )
    if kind is not None:
        return StructureHint(
            kind=str(kind),
            diagonal_offset=int(diagonal_offset),
            is_unit_diagonal=bool(is_unit_diagonal),
        )
    return _jit_only("structure")


def tile_spec(
    bm: int = 64,
    bn: int = 64,
    bk: int = 16,
    *,
    num_simdgroups: int = 4,
    double_buffer: bool = False,
    split_k: int = 1,
    swizzle_w: int = 8,
) -> TileSpecHint:
    """Attach an explicit M1 Max tile/SIMD-group schedule hint."""
    return TileSpecHint(
        bm=int(bm),
        bn=int(bn),
        bk=int(bk),
        num_simdgroups=int(num_simdgroups),
        double_buffer=bool(double_buffer),
        split_k=int(split_k),
        swizzle_w=int(swizzle_w),
    )


def vec_width(width: int) -> VecWidthHint:
    """Attach an explicit load/store vectorization width hint (1, 2, or 4)."""
    return VecWidthHint(width=int(width))


def layout_hint(layout: str = "nchw", *, prefer_vec4: bool = True) -> LayoutHint:
    """Attach a memory layout hint (`nchw`, `nhwc`, `ncdhw`, `row_major`, `col_major`)."""
    return LayoutHint(layout=str(layout), prefer_vec4=bool(prefer_vec4))


def persistent_grid(
    enabled: bool = True,
    *,
    max_tgs_per_core: int = 2,
    swizzle_w: int = 8,
) -> PersistentGridHint:
    """Attach a persistent threadgroup scheduling hint for M1 Max's 32 GPU cores."""
    return PersistentGridHint(
        enabled=bool(enabled),
        max_tgs_per_core=int(max_tgs_per_core),
        swizzle_w=int(swizzle_w),
    )


_EPILOGUE_PARAM_REF_OPS = frozenset(
    {
        "add_bias", "sub_bias", "mul_bias", "div_bias", "min_bias", "max_bias",
        "add_scalar", "sub_scalar", "mul_scalar", "div_scalar",
        "add_residual", "sub_residual", "mul_residual",
    }
)

_EPILOGUE_SLOT_OPS = frozenset({"save_reg", "add_saved", "sub_saved", "mul_saved"})


def _normalize_epilogue_steps(
    steps: Any,
    *,
    resolve_param: Any = None,
    unwrap: Any = None,
) -> tuple[EpilogueStepHint, ...]:
    def _u(x: Any) -> Any:
        return unwrap(x) if unwrap is not None else x

    parsed: list[EpilogueStepHint] = []
    for raw in steps:
        if isinstance(raw, EpilogueStepHint):
            parsed.append(raw)
            continue
        if isinstance(raw, str):
            op_key = raw.strip().lower().replace("-", "_")
            if op_key == "softplus":
                parsed.append(EpilogueStepHint(op=raw, param0=1.0, param1=20.0))
            else:
                parsed.append(EpilogueStepHint(op=raw))
            continue
        if not isinstance(raw, (tuple, list)) or not raw:
            raise TypeError(f"Unsupported epilogue step spec: {raw!r}")
        op = str(_u(raw[0]))
        op_key = op.strip().lower().replace("-", "_")
        if op_key in _EPILOGUE_PARAM_REF_OPS:
            if len(raw) < 2:
                raise ValueError(f"tlx.epilogue {op!r} requires a kernel parameter operand")
            ref = _u(raw[1])
            if resolve_param is not None:
                aidx = int(resolve_param(op, ref))
            else:
                if isinstance(ref, bool) or not isinstance(ref, int):
                    raise TypeError(
                        f"tlx.epilogue {op!r} outside @jit body requires integer param/slot index, got {ref!r}"
                    )
                aidx = int(ref)
            parsed.append(EpilogueStepHint(op=op, param0=0.0, param1=0.0, arg_idx=aidx))
        elif op_key in _EPILOGUE_SLOT_OPS:
            if len(raw) < 2:
                raise ValueError(f"tlx.epilogue {op!r} requires a register slot index")
            ref = _u(raw[1])
            if isinstance(ref, bool) or not isinstance(ref, int):
                raise TypeError(f"tlx.epilogue {op!r} register slot index must be an int, got {ref!r}")
            parsed.append(EpilogueStepHint(op=op, param0=0.0, param1=0.0, arg_idx=int(ref)))
        elif op_key == "softplus":
            p0 = float(_u(raw[1])) if len(raw) >= 2 and _u(raw[1]) is not None else 1.0
            p1 = float(_u(raw[2])) if len(raw) >= 3 and _u(raw[2]) is not None else 20.0
            parsed.append(EpilogueStepHint(op=op, param0=p0, param1=p1, arg_idx=-1))
        else:
            p0 = float(_u(raw[1])) if len(raw) >= 2 and _u(raw[1]) is not None else 0.0
            p1 = float(_u(raw[2])) if len(raw) >= 3 and _u(raw[2]) is not None else 0.0
            aidx = int(_u(raw[3])) if len(raw) >= 4 and _u(raw[3]) is not None else -1
            parsed.append(EpilogueStepHint(op=op, param0=p0, param1=p1, arg_idx=aidx))
    return tuple(parsed)


def epilogue(steps: Any) -> EpilogueDAGHint:
    """Attach a composable epilogue DAG (`[("relu",), ("add_const", 1.0), ("mul_bias", ptr), ...]`)."""
    return EpilogueDAGHint(steps=_normalize_epilogue_steps(steps))


def fused_tail(
    kind: str,
    *,
    kernel_size: int = 1,
    stride: int = 1,
    post_scale: float = 1.0,
    keep_dims: bool = True,
) -> FusedTailHint:
    """Attach a producer-consumer reduction or pooling tail hint."""
    return FusedTailHint(
        kind=str(kind),
        kernel_size=int(kernel_size),
        stride=int(stride),
        post_scale=float(post_scale),
        keep_dims=bool(keep_dims),
    )


__all__ = [
    "StructureHint",
    "TileSpecHint",
    "VecWidthHint",
    "LayoutHint",
    "PersistentGridHint",
    "EpilogueStepHint",
    "EpilogueDAGHint",
    "FusedTailHint",
    "structure",
    "tile_spec",
    "vec_width",
    "layout_hint",
    "persistent_grid",
    "epilogue",
    "fused_tail",
]
