"""Triton-base DSL surface (`import tenon_dsl.language as tl`) and `@jit` wrapper."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Sequence

from .errors import DSLValidationError
from .ir import KernelIR, normalize_dtype


@dataclass(frozen=True)
class DType:
    name: str
    mlir_name: str
    bits: int

    def __str__(self) -> str:
        return self.mlir_name


float16 = DType("float16", "f16", 16)
bfloat16 = DType("bfloat16", "bf16", 16)
float32 = DType("float32", "f32", 32)
int8 = DType("int8", "i8", 8)
int32 = DType("int32", "i32", 32)
int64 = DType("int64", "i64", 64)


class constexpr:
    """Compile-time constant parameter annotation and wrapper (Triton-compatible)."""

    def __init__(self, value: Any) -> None:
        self.value = value

    def __repr__(self) -> str:
        return f"constexpr({self.value!r})"


@dataclass(frozen=True)
class SymbolicOp:
    op: str
    args: tuple[Any, ...]
    kwargs: tuple[tuple[str, Any], ...] = ()


@dataclass(frozen=True)
class CompiledKernel:
    name: str
    ir: KernelIR
    mlir: str
    target: str | None = None


class KernelFunction:
    """Wrapper around a Python kernel decorated with `@tenon.jit` or `@T.prim_func`."""

    def __init__(self, fn: Callable[..., Any], *, frontend: str = "triton") -> None:
        if not callable(fn):
            raise DSLValidationError(f"Kernel decorator expects a callable, got {fn!r}")
        self.fn = fn
        self.frontend = frontend
        self.__name__ = getattr(fn, "__name__", "kernel")
        self.__qualname__ = getattr(fn, "__qualname__", self.__name__)
        self.__doc__ = getattr(fn, "__doc__", None)
        self.__wrapped__ = fn

    def lower(
        self,
        constexprs: dict[str, Any] | None = None,
        *,
        dtypes: dict[str, Any] | None = None,
        target: str | None = None,
        func_name: str | None = None,
        **kw_constexprs: Any,
    ) -> KernelIR:
        from .ast_lower import lower_function_to_ir

        merged: dict[str, Any] = {}
        if constexprs:
            merged.update(constexprs)
        merged.update(kw_constexprs)
        return lower_function_to_ir(
            self.fn,
            constexprs=merged,
            dtypes=dtypes,
            target=target,
            func_name=func_name,
            frontend=self.frontend,
        )

    def to_mlir(
        self,
        constexprs: dict[str, Any] | None = None,
        *,
        dtypes: dict[str, Any] | None = None,
        target: str | None = None,
        func_name: str | None = None,
        **kw_constexprs: Any,
    ) -> str:
        from .mlir_emitter import emit_mlir

        ir = self.lower(
            constexprs,
            dtypes=dtypes,
            target=target,
            func_name=func_name,
            **kw_constexprs,
        )
        return emit_mlir(ir)

    def compile(
        self,
        constexprs: dict[str, Any] | None = None,
        *,
        dtypes: dict[str, Any] | None = None,
        target: str | None = None,
        func_name: str | None = None,
        **kw_constexprs: Any,
    ) -> CompiledKernel:
        from .mlir_emitter import emit_mlir

        ir = self.lower(
            constexprs,
            dtypes=dtypes,
            target=target,
            func_name=func_name,
            **kw_constexprs,
        )
        mlir = emit_mlir(ir)
        return CompiledKernel(name=ir.name, ir=ir, mlir=mlir, target=ir.target)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.fn(*args, **kwargs)


def jit(fn: Callable[..., Any] | None = None) -> Any:
    """Decorator marking a Triton-style Tenon kernel for AST lowering."""
    if fn is not None:
        return KernelFunction(fn, frontend="triton")

    def decorator(inner: Callable[..., Any]) -> KernelFunction:
        return KernelFunction(inner, frontend="triton")

    return decorator


def cdiv(x: int, y: int) -> int:
    if isinstance(x, bool) or not isinstance(x, int):
        raise DSLValidationError(f"cdiv numerator must be an integer, got {x!r}")
    if isinstance(y, bool) or not isinstance(y, int) or y <= 0:
        raise DSLValidationError(f"cdiv divisor must be a positive integer, got {y!r}")
    return (x + y - 1) // y


def program_id(axis: int) -> SymbolicOp:
    if isinstance(axis, bool) or not isinstance(axis, int) or axis not in (0, 1, 2):
        raise DSLValidationError(f"program_id axis must be 0, 1, or 2, got {axis!r}")
    return SymbolicOp("program_id", (axis,))


def arange(start: int, end: int) -> SymbolicOp:
    if (
        isinstance(start, bool)
        or isinstance(end, bool)
        or not isinstance(start, int)
        or not isinstance(end, int)
    ):
        raise DSLValidationError(f"arange bounds must be integers, got ({start!r}, {end!r})")
    if end <= start:
        raise DSLValidationError(f"arange requires end > start, got ({start}, {end})")
    return SymbolicOp("arange", (start, end))


def load(
    pointer: Any,
    mask: Any = None,
    other: Any = None,
    *,
    shape: Sequence[int] | None = None,
    dtype: Any = None,
) -> SymbolicOp:
    norm_dtype = normalize_dtype(dtype) if dtype is not None else None
    return SymbolicOp(
        "load",
        (pointer,),
        (("mask", mask), ("other", other), ("shape", tuple(shape) if shape is not None else None), ("dtype", norm_dtype)),
    )


def store(pointer: Any, value: Any, mask: Any = None) -> SymbolicOp:
    return SymbolicOp("store", (pointer, value), (("mask", mask),))


def dot(a: Any, b: Any, acc: Any = None, out_dtype: Any = None) -> SymbolicOp:
    norm = normalize_dtype(out_dtype) if out_dtype is not None else None
    return SymbolicOp("dot", (a, b), (("acc", acc), ("out_dtype", norm)))


def zeros(shape: Sequence[int], dtype: Any) -> SymbolicOp:
    norm_dtype = normalize_dtype(dtype)
    return SymbolicOp("zeros", (tuple(shape), norm_dtype))


def cast(x: Any, dtype: Any) -> SymbolicOp:
    norm_dtype = normalize_dtype(dtype)
    return SymbolicOp("cast", (x, norm_dtype))


def sum(x: Any, axis: int | None = None) -> Any:  # noqa: A001
    if isinstance(x, (list, tuple)) and axis is None:
        return math.fsum(x)
    return SymbolicOp("sum", (x,), (("axis", axis),))


def max(x: Any, axis: int | None = None) -> Any:  # noqa: A001
    if isinstance(x, (list, tuple)) and axis is None and len(x) > 0:
        return __builtins__["max"](x) if isinstance(__builtins__, dict) else getattr(__builtins__, "max")(x)
    return SymbolicOp("max", (x,), (("axis", axis),))


def exp(x: Any) -> Any:
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return math.exp(x)
    return SymbolicOp("exp", (x,))


def where(condition: Any, x: Any, y: Any) -> Any:
    if isinstance(condition, bool):
        return x if condition else y
    return SymbolicOp("where", (condition, x, y))


__all__ = [
    "DType",
    "float16",
    "bfloat16",
    "float32",
    "int8",
    "int32",
    "int64",
    "constexpr",
    "SymbolicOp",
    "CompiledKernel",
    "KernelFunction",
    "jit",
    "cdiv",
    "program_id",
    "arange",
    "load",
    "store",
    "dot",
    "zeros",
    "cast",
    "sum",
    "max",
    "exp",
    "where",
]
