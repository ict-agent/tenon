"""TLE/TIRx-style explicit compiler-guiding DSL extensions for TenonHL."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from .ir import (
    validate_epilogue,
    validate_grouped_offsets,
    validate_implicit_conv_map,
    validate_recurrence,
    validate_structure,
)


@dataclass(frozen=True)
class StructureSpec:
    kind: str
    diag_offset: int = 0
    mask_source: str = "input_structure"

    def __enter__(self) -> StructureSpec:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        return False


@dataclass(frozen=True)
class RecurrenceSpec:
    kind: str
    prev_state: Any
    tile_input: Any
    eps_clamp: float = 1e-12
    num_iters: int = 1


@dataclass(frozen=True)
class GroupedOffsetsSpec:
    offsets_ptr: Any
    num_experts: int
    alignment: int = 16


@dataclass(frozen=True)
class EpilogueSpec:
    acc: Any
    dag_ops: tuple[str, ...] = ()
    required_sram_bytes: int = 0


@dataclass(frozen=True)
class ImplicitConvMapSpec:
    idx: Any
    h: int
    w: int
    c: int
    kh: int
    kw: int
    stride_h: int = 1
    stride_w: int = 1
    pad_h: int = 0
    pad_w: int = 0


def structure(
    kind: str,
    diag_offset: int = 0,
    mask_source: str = "input_structure",
) -> StructureSpec:
    """Declare tile-level structural sparsity geometry for loop-nest pruning."""
    valid_kind, valid_offset, valid_source = validate_structure(
        kind, diag_offset=diag_offset, mask_source=mask_source
    )
    return StructureSpec(
        kind=valid_kind,
        diag_offset=valid_offset,
        mask_source=valid_source,
    )


def recurrence(
    kind: str,
    prev_state: Any,
    tile_input: Any,
    eps_clamp: float = 1e-12,
    num_iters: int = 1,
) -> RecurrenceSpec:
    """Declare a cross-tile online or fixed-point iterative recurrence step."""
    valid_kind, valid_eps, valid_iters = validate_recurrence(
        kind, eps_clamp=eps_clamp, num_iters=num_iters
    )
    return RecurrenceSpec(
        kind=valid_kind,
        prev_state=prev_state,
        tile_input=tile_input,
        eps_clamp=valid_eps,
        num_iters=valid_iters,
    )


def grouped_offsets(
    offsets_ptr: Any,
    num_experts: int,
    alignment: int = 16,
) -> GroupedOffsetsSpec:
    """Declare a monotonic, aligned, disjoint partition contract for ragged MoE offsets."""
    valid_experts, valid_align = validate_grouped_offsets(
        num_experts, alignment=alignment
    )
    return GroupedOffsetsSpec(
        offsets_ptr=offsets_ptr,
        num_experts=valid_experts,
        alignment=valid_align,
    )


def epilogue(
    acc: Any,
    dag_ops: Sequence[str] | None = None,
    required_sram_bytes: int = 0,
) -> EpilogueSpec:
    """Mark a post-accumulation epilogue DAG subject to SRAM occupancy-cliff cost models."""
    valid_ops, valid_sram = validate_epilogue(
        dag_ops, required_sram_bytes=required_sram_bytes
    )
    return EpilogueSpec(
        acc=acc,
        dag_ops=valid_ops,
        required_sram_bytes=valid_sram,
    )


def implicit_conv_map(
    idx: Any,
    h: int,
    w: int,
    c: int,
    kh: int,
    kw: int,
    stride_h: int = 1,
    stride_w: int = 1,
    pad_h: int = 0,
    pad_w: int = 0,
) -> ImplicitConvMapSpec:
    """Declare implicit Conv2D linear-index to (in_row, in_col, in_bounds) coordinate mapping."""
    vh, vw, vc, vkh, vkw, vsh, vsw, vph, vpw = validate_implicit_conv_map(
        h=h,
        w=w,
        c=c,
        kh=kh,
        kw=kw,
        stride_h=stride_h,
        stride_w=stride_w,
        pad_h=pad_h,
        pad_w=pad_w,
    )
    return ImplicitConvMapSpec(
        idx=idx,
        h=vh,
        w=vw,
        c=vc,
        kh=vkh,
        kw=vkw,
        stride_h=vsh,
        stride_w=vsw,
        pad_h=vph,
        pad_w=vpw,
    )


__all__ = [
    "StructureSpec",
    "RecurrenceSpec",
    "GroupedOffsetsSpec",
    "EpilogueSpec",
    "ImplicitConvMapSpec",
    "structure",
    "recurrence",
    "grouped_offsets",
    "epilogue",
    "implicit_conv_map",
]
