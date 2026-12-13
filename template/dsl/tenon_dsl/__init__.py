"""Tenon template/dsl: Canonical reference DSL blueprint (Triton+tlx and TileLang) lowering to TenonHL MLIR."""

from __future__ import annotations

from typing import Any, Callable

from . import language, tilelang, tlx, tx
from .ast_lower import lower_function_to_ir, lower_source_to_ir
from .errors import DSLCompilationError, DSLValidationError
from .ir import (
    CANONICAL_TARGETS,
    PRUNABLE_STRUCTURES,
    SUPPORTED_ELEMENT_DTYPES,
    SUPPORTED_MASK_SOURCES,
    SUPPORTED_MATMUL_DTYPES,
    SUPPORTED_RECURRENCES,
    SUPPORTED_STRUCTURES,
    KernelIR,
    KernelParam,
    MemRefType,
    ScalarType,
    TensorType,
)
from .mlir_emitter import emit_mlir
from .tilelang_api import prim_func
from .triton_api import CompiledKernel, KernelFunction, jit


def lower_to_ir(
    kernel: Callable[..., Any],
    constexprs: dict[str, Any] | None = None,
    *,
    dtypes: dict[str, Any] | None = None,
    target: str | None = None,
    func_name: str | None = None,
    **kw_constexprs: Any,
) -> KernelIR:
    """Lower a `@tenon.jit` or `@T.prim_func` kernel (or plain Python function) into `KernelIR`."""
    merged: dict[str, Any] = {}
    if constexprs:
        merged.update(constexprs)
    merged.update(kw_constexprs)
    return lower_function_to_ir(
        kernel,
        constexprs=merged,
        dtypes=dtypes,
        target=target,
        func_name=func_name,
    )


def compile(  # noqa: A001
    kernel: Callable[..., Any],
    constexprs: dict[str, Any] | None = None,
    *,
    dtypes: dict[str, Any] | None = None,
    target: str | None = None,
    func_name: str | None = None,
    **kw_constexprs: Any,
) -> CompiledKernel:
    """Lower a kernel into canonical `KernelIR` and emit MLIR 18.1.8 `TenonHL` text."""
    ir = lower_to_ir(
        kernel,
        constexprs,
        dtypes=dtypes,
        target=target,
        func_name=func_name,
        **kw_constexprs,
    )
    return CompiledKernel(name=ir.name, ir=ir, mlir=emit_mlir(ir), target=ir.target)


__all__ = [
    "language",
    "tlx",
    "tx",
    "tilelang",
    "jit",
    "prim_func",
    "compile",
    "lower_to_ir",
    "lower_function_to_ir",
    "lower_source_to_ir",
    "emit_mlir",
    "KernelFunction",
    "CompiledKernel",
    "KernelIR",
    "KernelParam",
    "ScalarType",
    "TensorType",
    "MemRefType",
    "DSLValidationError",
    "DSLCompilationError",
    "CANONICAL_TARGETS",
    "SUPPORTED_STRUCTURES",
    "PRUNABLE_STRUCTURES",
    "SUPPORTED_MASK_SOURCES",
    "SUPPORTED_RECURRENCES",
    "SUPPORTED_MATMUL_DTYPES",
    "SUPPORTED_ELEMENT_DTYPES",
]
