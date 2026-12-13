"""AMD CDNA2/CDNA3 (`gfx90a`/`gfx942`) `tlx` tile, layout, scheduling and epilogue hints."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class AsyncStagesHint:
    """CDNA global->LDS software pipeline stage count (1..4)."""

    stages: int = 2


@dataclass(frozen=True)
class LdsSwizzleHint:
    """LDS bank-conflict avoidance swizzle mode (`xor8`, `pad4`, `pad8`, `none`)."""

    mode: str = "xor8"


@dataclass(frozen=True)
class AccumDtypeHint:
    """Matrix accumulator precision (`f32`, `i32`)."""

    dtype: str = "f32"


@dataclass(frozen=True)
class MfmaLayoutHint:
    """Explicit CDNA Wave64 MFMA `16x16x16` tile layout hint."""

    bm: int = 128
    bn: int = 128
    bk: int = 32
    num_waves: int = 4
    split_k: int = 1
    xcd_group_m: int = 8
    matrix_instr_nonkdim: int = 16
    kpack: int = 2
    waves_per_eu: int = 2


@dataclass(frozen=True)
class TileSpecHint:
    """Explicit CTA/workgroup tile schedule hint (`tenon.tile_spec`)."""

    bm: int = 128
    bn: int = 128
    bk: int = 32
    num_waves: int = 4
    double_buffer: bool = True
    split_k: int = 1
    swizzle_w: int = 8


@dataclass(frozen=True)
class StructureHint:
    """Matrix/attention structural sparsity hint lowered to `tenon_hl.structure_prune`."""

    kind: str = "dense"
    diagonal_offset: int = 0
    is_unit_diagonal: bool = False
    mask_source: str = "input_structure"
    window_size: int = -1
    causal: bool = True


@dataclass(frozen=True)
class EpilogueFuseHint:
    """Epilogue fusion hint lowered to `tenon_hl.epilogue_fuse`."""

    dag_ops: tuple[str, ...] = ()
    required_sram_bytes: int = 0


@dataclass(frozen=True)
class EpilogueStepHint:
    """Single step in a composable register-level epilogue DAG."""

    op: str
    param0: float = 0.0
    param1: float = 0.0
    arg_idx: int = -1


@dataclass(frozen=True)
class EpilogueDAGHint:
    """Composable register-level post-op DAG hint (`tenon.epilogue`)."""

    steps: tuple[EpilogueStepHint, ...] = ()


@dataclass(frozen=True)
class VecWidthHint:
    """Memory vectorization width hint (1, 2, or 4)."""

    width: int = 4


_EPILOGUE_PARAM_REF_OPS = frozenset({
    "add_bias", "sub_bias", "mul_bias", "div_bias", "min_bias", "max_bias",
    "add_scalar", "sub_scalar", "mul_scalar", "div_scalar",
    "add_residual", "sub_residual", "mul_residual",
})
_EPILOGUE_SLOT_OPS = frozenset({"save_reg", "add_saved", "sub_saved", "mul_saved"})


def _normalize_epilogue_steps(steps: Any, resolve_param: Any = None) -> tuple[EpilogueStepHint, ...]:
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
        op = str(raw[0])
        op_key = op.strip().lower().replace("-", "_")
        if op_key in _EPILOGUE_PARAM_REF_OPS:
            if len(raw) < 2:
                raise ValueError(f"tlx.epilogue {op!r} requires a kernel parameter operand")
            ref = raw[1]
            aidx = int(resolve_param(op, ref)) if resolve_param is not None else int(ref)
            parsed.append(EpilogueStepHint(op=op, arg_idx=aidx))
        elif op_key in _EPILOGUE_SLOT_OPS:
            if len(raw) < 2:
                raise ValueError(f"tlx.epilogue {op!r} requires a register slot index")
            parsed.append(EpilogueStepHint(op=op, arg_idx=int(raw[1])))
        elif op_key == "softplus":
            p0 = float(raw[1]) if len(raw) >= 2 and raw[1] is not None else 1.0
            p1 = float(raw[2]) if len(raw) >= 3 and raw[2] is not None else 20.0
            parsed.append(EpilogueStepHint(op=op, param0=p0, param1=p1))
        else:
            p0 = float(raw[1]) if len(raw) >= 2 and raw[1] is not None else 0.0
            p1 = float(raw[2]) if len(raw) >= 3 and raw[2] is not None else 0.0
            aidx = int(raw[3]) if len(raw) >= 4 and raw[3] is not None else -1
            parsed.append(EpilogueStepHint(op=op, param0=p0, param1=p1, arg_idx=aidx))
    return tuple(parsed)


def async_stages(stages: int = 2) -> AsyncStagesHint:
    return AsyncStagesHint(stages=int(stages))


def lds_swizzle(mode: str = "xor8") -> LdsSwizzleHint:
    return LdsSwizzleHint(mode=str(mode))


def accum_dtype(dtype: str = "f32") -> AccumDtypeHint:
    return AccumDtypeHint(dtype=str(dtype))


def mfma_layout(
    bm: int = 128,
    bn: int = 128,
    bk: int = 32,
    num_waves: int = 4,
    split_k: int = 1,
    xcd_group_m: int = 8,
    matrix_instr_nonkdim: int = 16,
    kpack: int = 2,
    waves_per_eu: int = 2,
) -> MfmaLayoutHint:
    return MfmaLayoutHint(
        bm=int(bm),
        bn=int(bn),
        bk=int(bk),
        num_waves=int(num_waves),
        split_k=int(split_k),
        xcd_group_m=int(xcd_group_m),
        matrix_instr_nonkdim=int(matrix_instr_nonkdim),
        kpack=int(kpack),
        waves_per_eu=int(waves_per_eu),
    )


def tile_spec(
    bm: int = 128,
    bn: int = 128,
    bk: int = 32,
    *,
    num_waves: int | None = None,
    num_warps: int = 4,
    num_simdgroups: int | None = None,
    double_buffer: bool = True,
    split_k: int = 1,
    swizzle_w: int = 8,
) -> TileSpecHint:
    if num_waves is not None:
        nw = int(num_waves)
    elif num_simdgroups is not None:
        nw = int(num_simdgroups)
    else:
        nw = int(num_warps)
    return TileSpecHint(
        bm=int(bm),
        bn=int(bn),
        bk=int(bk),
        num_waves=nw,
        double_buffer=bool(double_buffer),
        split_k=int(split_k),
        swizzle_w=int(swizzle_w),
    )


def structure(
    *args: Any,
    kind: str = "dense",
    diagonal_offset: int = 0,
    is_unit_diagonal: bool = False,
    diag_offset: int | None = None,
    mask_source: str = "input_structure",
    window_size: int = -1,
    causal: bool = True,
) -> Any:
    """Dual-mode contract: decorator hint outside `@jit`, or `tenon_hl.structure_prune` inside `@jit`."""
    if len(args) > 1 or (len(args) == 1 and not isinstance(args[0], str)):
        return _jit_only("structure")
    eff_kind = str(args[0]) if len(args) == 1 else str(kind)
    eff_diag = int(diag_offset) if diag_offset is not None else int(diagonal_offset)
    return StructureHint(
        kind=eff_kind,
        diagonal_offset=eff_diag,
        is_unit_diagonal=bool(is_unit_diagonal),
        mask_source=str(mask_source),
        window_size=int(window_size),
        causal=bool(causal),
    )


def epilogue(
    steps_or_acc: Any,
    *,
    dag_ops: tuple[str, ...] | list[str] = (),
    required_sram_bytes: int = 0,
) -> Any:
    """Dual-mode contract: decorator hint for step lists, or `tenon_hl.epilogue_fuse` inside `@jit`."""
    if isinstance(steps_or_acc, (list, tuple)) and not dag_ops:
        return EpilogueDAGHint(steps=_normalize_epilogue_steps(steps_or_acc))
    return _jit_only("epilogue")


def epilogue_fuse(
    dag_ops: tuple[str, ...] | list[str] = (),
    required_sram_bytes: int = 0,
) -> EpilogueFuseHint:
    return EpilogueFuseHint(dag_ops=tuple(dag_ops), required_sram_bytes=int(required_sram_bytes))


def vec_width(width: int = 4) -> VecWidthHint:
    return VecWidthHint(width=int(width))


def persistent_grid(*args: Any, **kwargs: Any) -> dict[str, Any]:
    return {"args": args, "kwargs": kwargs}


def layout_hint(*args: Any, **kwargs: Any) -> dict[str, Any]:
    return {"args": args, "kwargs": kwargs}


# Convenience aliases for cross-backend portability
CpAsyncStagesHint = AsyncStagesHint
SmemSwizzleHint = LdsSwizzleHint
MmaLayoutHint = MfmaLayoutHint
cp_async_stages = async_stages
smem_swizzle = lds_swizzle
mma_layout = mfma_layout


def _jit_only(name: str) -> Any:
    raise RuntimeError(f"tlx.{name} can only be called inside @amd_triton.jit")


def grouped_offsets(offsets: Any, *, num_experts: int = 1, alignment: int = 16) -> Any:
    return _jit_only("grouped_offsets")


def implicit_conv_map(
    linear_idx: Any,
    *,
    h: int = 1,
    w: int = 1,
    c: int = 1,
    kh: int = 3,
    kw: int = 3,
    stride_h: int = 1,
    stride_w: int = 1,
    pad_h: int = 0,
    pad_w: int = 0,
) -> Any:
    return _jit_only("implicit_conv_map")


__all__ = [
    "AccumDtypeHint",
    "AsyncStagesHint",
    "CpAsyncStagesHint",
    "EpilogueDAGHint",
    "EpilogueFuseHint",
    "EpilogueStepHint",
    "LdsSwizzleHint",
    "MfmaLayoutHint",
    "MmaLayoutHint",
    "SmemSwizzleHint",
    "StructureHint",
    "TileSpecHint",
    "VecWidthHint",
    "accum_dtype",
    "async_stages",
    "cp_async_stages",
    "epilogue",
    "epilogue_fuse",
    "grouped_offsets",
    "implicit_conv_map",
    "lds_swizzle",
    "mfma_layout",
    "mma_layout",
    "smem_swizzle",
    "structure",
    "layout_hint",
    "persistent_grid",
    "tile_spec",
    "vec_width",
]
