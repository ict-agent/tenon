"""TileLang-style DSL adapter (`import tenon_dsl.tilelang as T`) lowering to canonical TenonHL."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterator, Sequence

from .errors import DSLValidationError
from .ir import normalize_dtype
from .tlx import (
    epilogue,
    grouped_offsets,
    implicit_conv_map,
    recurrence,
    structure,
)
from .triton_api import KernelFunction, SymbolicOp, cdiv, constexpr


@dataclass(frozen=True)
class TensorAnnotation:
    shape: tuple[Any, ...]
    dtype: str

    def __post_init__(self) -> None:
        if not isinstance(self.shape, (tuple, list)) or len(self.shape) == 0:
            raise DSLValidationError(f"T.Tensor shape must be non-empty, got {self.shape!r}")
        normalized = normalize_dtype(self.dtype)
        object.__setattr__(self, "shape", tuple(self.shape))
        object.__setattr__(self, "dtype", normalized)


@dataclass(frozen=True)
class MemRefAnnotation:
    shape: tuple[Any, ...]
    dtype: str

    def __post_init__(self) -> None:
        if not isinstance(self.shape, (tuple, list)) or len(self.shape) == 0:
            raise DSLValidationError(f"T.MemRef shape must be non-empty, got {self.shape!r}")
        normalized = normalize_dtype(self.dtype)
        object.__setattr__(self, "shape", tuple(self.shape))
        object.__setattr__(self, "dtype", normalized)


def Tensor(shape: Sequence[Any], dtype: Any) -> TensorAnnotation:
    return TensorAnnotation(tuple(shape), dtype)


def MemRef(shape: Sequence[Any], dtype: Any) -> MemRefAnnotation:
    return MemRefAnnotation(tuple(shape), dtype)


def prim_func(fn: Callable[..., Any] | None = None) -> Any:
    """Decorator marking a TileLang-style Tenon kernel for AST lowering."""
    if fn is not None:
        return KernelFunction(fn, frontend="tilelang")

    def decorator(inner: Callable[..., Any]) -> KernelFunction:
        return KernelFunction(inner, frontend="tilelang")

    return decorator


class Kernel:
    """TileLang grid launch context manager (`with T.Kernel(...) as (bx, by):`)."""

    def __init__(self, *grid: Any, threads: int = 128) -> None:
        if len(grid) == 0:
            raise DSLValidationError("T.Kernel requires at least one grid dimension")
        if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
            raise DSLValidationError(f"T.Kernel threads must be >= 1, got {threads!r}")
        self.grid = grid
        self.threads = threads

    def __enter__(self) -> Any:
        if len(self.grid) == 1:
            return SymbolicOp("block_idx", (0,))
        return tuple(SymbolicOp("block_idx", (i,)) for i in range(len(self.grid)))

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        return False


def ceildiv(x: int, y: int) -> int:
    return cdiv(x, y)


def alloc_shared(shape: Sequence[int], dtype: Any, scope: str = "shared") -> SymbolicOp:
    norm_dtype = normalize_dtype(dtype)
    return SymbolicOp("alloc_shared", (tuple(shape), norm_dtype), (("scope", scope),))


def alloc_fragment(shape: Sequence[int], dtype: Any) -> SymbolicOp:
    norm_dtype = normalize_dtype(dtype)
    return SymbolicOp("alloc_fragment", (tuple(shape), norm_dtype))


def clear(buf: Any) -> SymbolicOp:
    return SymbolicOp("clear", (buf,))


def fill(buf: Any, value: Any) -> SymbolicOp:
    return SymbolicOp("fill", (buf, value))


def copy(src: Any, dst: Any) -> SymbolicOp:
    return SymbolicOp("copy", (src, dst))


def Pipelined(
    start_or_stop: int,
    stop: int | None = None,
    num_stages: int = 0,
) -> Iterator[int]:
    if isinstance(num_stages, bool) or not isinstance(num_stages, int) or num_stages < 0:
        raise DSLValidationError(f"T.Pipelined num_stages must be >= 0, got {num_stages!r}")
    if stop is None:
        return iter(range(0, start_or_stop))
    return iter(range(start_or_stop, stop))


def gemm(
    A: Any,
    B: Any,
    C: Any,
    transpose_A: bool = False,
    transpose_B: bool = False,
) -> SymbolicOp:
    return SymbolicOp(
        "gemm",
        (A, B, C),
        (("transpose_A", bool(transpose_A)), ("transpose_B", bool(transpose_B))),
    )


def cast(x: Any, dtype: Any) -> SymbolicOp:
    norm_dtype = normalize_dtype(dtype)
    return SymbolicOp("cast", (x, norm_dtype))


__all__ = [
    "TensorAnnotation",
    "MemRefAnnotation",
    "Tensor",
    "MemRef",
    "constexpr",
    "prim_func",
    "Kernel",
    "ceildiv",
    "cdiv",
    "alloc_shared",
    "alloc_fragment",
    "clear",
    "fill",
    "copy",
    "Pipelined",
    "gemm",
    "cast",
    "structure",
    "recurrence",
    "grouped_offsets",
    "epilogue",
    "implicit_conv_map",
]
