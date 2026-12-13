"""Shared SSA value descriptors, MLIR type/attribute formatters, and shape helpers."""

from __future__ import annotations

import ast
import json
import math
import re
import struct
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from ascend950triton import language as tl
from ascend950triton.ast_audit import ASTAuditReport

_MLIR_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.$]*$")


@dataclass(frozen=True)
class ParamSpec:
    """Compile-time parameter description for lowering a `@jit` kernel."""

    name: str
    is_pointer: bool = False
    dtype: tl.dtype = tl.float32
    is_constexpr: bool = False
    constexpr_val: Any = None
    align: int = 32


@dataclass(frozen=True)
class LoweredMLIR:
    """Result of lowering a Python kernel AST into TenonHL MLIR."""

    kernel_name: str
    mlir: str
    runtime_params: tuple[ParamSpec, ...]
    constexprs: Mapping[str, Any]
    tlx_hints: Mapping[str, Any]
    audit: ASTAuditReport


@dataclass
class Val:
    """SSA scalar or ranked tensor value during AST lowering."""

    ssa: str
    dtype: tl.dtype
    shape: tuple[int, ...] = ()

    @property
    def is_tensor(self) -> bool:
        return len(self.shape) > 0

    @property
    def mlir_type(self) -> str:
        return mlir_type(self.dtype, self.shape)


@dataclass
class PtrVal:
    """Base memref + optional SSA element offset + L2 cache hints."""

    base_ssa: str
    base_dtype: tl.dtype
    offset: Val | None = None
    param_idx: int = -1
    l2_hint: dict[str, Any] = field(default_factory=dict)

    @property
    def memref_type(self) -> str:
        return f"memref<?x{self.base_dtype.mlir_type}>"


def unwrap_const(val: Any) -> Any:
    return val.value if isinstance(val, tl.constexpr) else val


def mlir_type(dt: tl.dtype, shape: Sequence[int] = ()) -> str:
    if not shape:
        return dt.mlir_type
    return f"tensor<{'x'.join(str(int(d)) for d in shape)}x{dt.mlir_type}>"


def mlir_str(val: str) -> str:
    return json.dumps(str(val))


def mlir_bool(val: bool) -> str:
    return "true" if val else "false"


def mlir_attr_key(key: str) -> str:
    return key if _MLIR_IDENT_RE.match(key) else mlir_str(key)


def format_float_literal(val: float, dt: tl.dtype) -> str:
    fval = float(val)
    if dt == tl.float64:
        if math.isnan(fval):
            return "0x7FF8000000000000"
        if math.isinf(fval):
            return "0x7FF0000000000000" if fval > 0 else "0xFFF0000000000000"
        return f"{fval:.12e}"
    if dt == tl.float16:
        if math.isnan(fval):
            return "0x7E00"
        if math.isinf(fval):
            return "0x7C00" if fval > 0 else "0xFC00"
        try:
            v16 = struct.unpack("<e", struct.pack("<e", fval))[0]
        except OverflowError:
            return "0x7C00" if fval > 0 else "0xFC00"
        if math.isnan(v16):
            return "0x7E00"
        if math.isinf(v16):
            return "0x7C00" if v16 > 0 else "0xFC00"
        return f"{v16:.6e}"
    if dt == tl.bfloat16:
        if math.isnan(fval):
            return "0x7FC0"
        if math.isinf(fval):
            return "0x7F80" if fval > 0 else "0xFF80"
        try:
            bits32 = struct.unpack("<I", struct.pack("<f", fval))[0]
        except OverflowError:
            return "0x7F80" if fval > 0 else "0xFF80"
        bf_bits = (bits32 + 0x7FFF + ((bits32 >> 16) & 1)) >> 16
        v32 = struct.unpack("<f", struct.pack("<I", (bf_bits & 0xFFFF) << 16))[0]
        if math.isnan(v32):
            return "0x7FC0"
        if math.isinf(v32):
            return "0x7F80" if v32 > 0 else "0xFF80"
        return f"{v32:.6e}"
    if math.isnan(fval):
        return "0x7FC00000"
    if math.isinf(fval):
        return "0x7F800000" if fval > 0 else "0xFF800000"
    try:
        v32 = struct.unpack("<f", struct.pack("<f", fval))[0]
    except OverflowError:
        return "0x7F800000" if fval > 0 else "0xFF800000"
    if math.isnan(v32):
        return "0x7FC00000"
    if math.isinf(v32):
        return "0x7F800000" if v32 > 0 else "0xFF800000"
    return f"{v32:.9e}"


def format_attr_val(val: Any) -> str:
    u = unwrap_const(val)
    if isinstance(u, bool):
        return mlir_bool(u)
    if isinstance(u, int):
        return f"{u} : i64"
    if isinstance(u, float):
        return f"{format_float_literal(u, tl.float64)} : f64"
    if isinstance(u, str):
        return mlir_str(u)
    if isinstance(u, tl.dtype):
        return mlir_str(u.mlir_type)
    if isinstance(u, (list, tuple)):
        return "[" + ", ".join(format_attr_val(e) for e in u) + "]"
    if isinstance(u, Mapping):
        items = ", ".join(f"{mlir_attr_key(str(k))} = {format_attr_val(v)}" for k, v in u.items())
        return "{" + items + "}"
    return mlir_str(repr(u))


def format_attr_dict(attrs: Mapping[str, str]) -> str:
    if not attrs:
        return ""
    body = ", ".join(f"{mlir_attr_key(k)} = {v}" for k, v in attrs.items())
    return " {" + body + "}"


def broadcast_shapes(a: Sequence[int], b: Sequence[int]) -> tuple[int, ...]:
    if not a:
        return tuple(int(d) for d in b)
    if not b:
        return tuple(int(d) for d in a)
    rank = max(len(a), len(b))
    pa = [1] * (rank - len(a)) + [int(d) for d in a]
    pb = [1] * (rank - len(b)) + [int(d) for d in b]
    out: list[int] = []
    for da, db in zip(pa, pb):
        if da == db:
            out.append(da)
        elif da == 1:
            out.append(db)
        elif db == 1:
            out.append(da)
        else:
            raise ValueError(f"Incompatible broadcast shapes {tuple(a)} and {tuple(b)}")
    return tuple(out)


def promote_dtype(a: tl.dtype, b: tl.dtype) -> tl.dtype:
    if a == b:
        return a
    if a.is_bool:
        return b
    if b.is_bool:
        return a
    for cand in (
        tl.float64,
        tl.float32,
        tl.bfloat16,
        tl.float16,
        tl.int64,
        tl.uint64,
        tl.int32,
        tl.uint32,
        tl.int16,
        tl.int8,
        tl.uint8,
    ):
        if cand in (a, b):
            if cand in (tl.bfloat16, tl.float16) and {a, b} == {tl.bfloat16, tl.float16}:
                return tl.float32
            return cand
    return tl.float32


def collect_assigned_names(stmts: Sequence[ast.stmt]) -> list[str]:
    """Collect variable names assigned anywhere in `stmts`, preserving first-seen order."""
    names: list[str] = []
    seen: set[str] = set()

    def _add_target(t: ast.AST) -> None:
        if isinstance(t, ast.Name):
            if t.id not in seen:
                seen.add(t.id)
                names.append(t.id)
        elif isinstance(t, (ast.Tuple, ast.List)):
            for elt in t.elts:
                _add_target(elt)

    def _walk(body: Sequence[ast.stmt]) -> None:
        for st in body:
            if isinstance(st, ast.Assign):
                for tgt in st.targets:
                    _add_target(tgt)
            elif isinstance(st, (ast.AugAssign, ast.AnnAssign)):
                _add_target(st.target)
            elif isinstance(st, ast.For):
                _add_target(st.target)
                _walk(st.body)
                _walk(st.orelse)
            elif isinstance(st, ast.If):
                _walk(st.body)
                _walk(st.orelse)

    _walk(stmts)
    return names


__all__ = [
    "ParamSpec",
    "LoweredMLIR",
    "Val",
    "PtrVal",
    "unwrap_const",
    "mlir_type",
    "mlir_str",
    "mlir_bool",
    "mlir_attr_key",
    "format_float_literal",
    "format_attr_val",
    "format_attr_dict",
    "broadcast_shapes",
    "promote_dtype",
    "collect_assigned_names",
]
