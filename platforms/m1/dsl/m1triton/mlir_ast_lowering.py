"""Python AST (`@m1triton.jit`) to real LLVM/MLIR 18.1.8 textual IR lowering."""

from __future__ import annotations

import ast
import inspect
import json
import math
import operator
import re
import struct
import textwrap
from dataclasses import dataclass
from typing import Any, Sequence

from m1triton import language as tl
from m1triton import tlx

_INT32_MIN = -(1 << 31)
_INT32_MAX = (1 << 31) - 1
_MLIR_BARE_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_$.]*$")

_PY_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.BitAnd: operator.and_,
    ast.BitOr: operator.or_,
    ast.BitXor: operator.xor,
    ast.LShift: operator.lshift,
    ast.RShift: operator.rshift,
}

_PY_CMPOPS = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Is: operator.is_,
    ast.IsNot: operator.is_not,
    ast.In: lambda a, b: a in b,
    ast.NotIn: lambda a, b: a not in b,
}

_FLOAT_ONLY_UNARY_OPS = frozenset(
    {
        "exp",
        "exp2",
        "expm1",
        "log",
        "log2",
        "log1p",
        "sqrt",
        "rsqrt",
        "sigmoid",
        "tanh",
        "erf",
        "floor",
        "ceil",
        "sin",
        "cos",
    }
)

@dataclass(frozen=True)
class ParamSpec:
    """Specialized parameter signature passed from the JIT launcher into MLIR lowering."""

    name: str
    is_constexpr: bool
    constexpr_val: Any = None
    is_pointer: bool = False
    dtype: tl.dtype = tl.float32
    divisibility: int = 1
    idx32: bool = False
    const_val: int | None = None
    eq_val: int | None = None


@dataclass(frozen=True)
class MLIRVal:
    """SSA value in emitted MLIR 18.1.8 IR (scalar when `shape == ()`, else ranked tensor)."""

    ssa_name: str
    mlir_type: str
    elem_dtype: tl.dtype
    shape: tuple[int, ...] = ()
    structure: tlx.StructureHint | None = None

    @property
    def is_scalar(self) -> bool:
        return len(self.shape) == 0

    @property
    def is_tensor(self) -> bool:
        return len(self.shape) > 0

    @property
    def is_float(self) -> bool:
        return self.elem_dtype.is_floating

    @property
    def is_int(self) -> bool:
        return not self.elem_dtype.is_floating and not self.elem_dtype.is_bool

    @property
    def is_bool(self) -> bool:
        return self.elem_dtype.is_bool

    @property
    def is_unsigned(self) -> bool:
        return self.elem_dtype == tl.uint32


@dataclass(frozen=True)
class PtrVal:
    """Tracks a base `memref<?xT>` SSA argument plus its computed element offset."""

    base_ssa: str
    base_memref_type: str
    elem_dtype: tl.dtype
    offset_val: MLIRVal | None = None
    base_param_idx: int | None = None
    structure: tlx.StructureHint | None = None

    @property
    def shape(self) -> tuple[int, ...]:
        return self.offset_val.shape if self.offset_val is not None else ()

    @property
    def is_tensor(self) -> bool:
        return self.offset_val is not None and self.offset_val.is_tensor


def parse_kernel_ast(fn: Any) -> tuple[ast.FunctionDef, str]:
    """Parse a Python `@jit` function into its dedented source and `ast.FunctionDef`."""
    raw_src = inspect.getsource(fn)
    src = textwrap.dedent(raw_src)
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            return node, src
    raise ValueError(f"Could not locate function definition in source of {fn!r}")


def _unwrap_const(val: Any) -> Any:
    return val.value if isinstance(val, tl.constexpr) else val


def _mlir_elem_type(dt: tl.dtype) -> str:
    return dt.mlir_type


def _mlir_type(dt: tl.dtype, shape: Sequence[int] = ()) -> str:
    elem = _mlir_elem_type(dt)
    if not shape:
        return elem
    dims = "x".join(str(int(d)) for d in shape)
    return f"tensor<{dims}x{elem}>"


def _mlir_memref_type(dt: tl.dtype) -> str:
    return f"memref<?x{_mlir_elem_type(dt)}>"


def _mlir_str(value: str) -> str:
    return json.dumps(str(value))


def _mlir_attr_key(name: str) -> str:
    return name if _MLIR_BARE_KEY_RE.match(name) else _mlir_str(name)


def _mlir_bool(value: bool) -> str:
    return "true" if value else "false"


def _format_constexpr_attr(val: Any) -> str | None:
    u = _unwrap_const(val)
    if hasattr(u, "item") and getattr(u, "ndim", -1) == 0:
        u = u.item()
    if isinstance(u, bool):
        return _mlir_bool(u)
    if isinstance(u, int):
        return f"{u} : i64"
    if isinstance(u, float):
        return _format_f64_attr(u)
    if isinstance(u, str):
        return _mlir_str(u)
    return None


_FLOAT_LIT_SPECS: dict[str, tuple[str, str, str, str, str]] = {
    "float16": ("<e", "0x7E00", "0x7C00", "0xFC00", ".6e"),
    "float32": ("<f", "0x7FC00000", "0x7F800000", "0xFF800000", ".9e"),
}


def _format_float_literal(val: float, dt: tl.dtype) -> str:
    fval = float(val)
    pack_fmt, nan_hex, pinf_hex, ninf_hex, fmt_spec = _FLOAT_LIT_SPECS.get(
        dt.name, _FLOAT_LIT_SPECS["float32"]
    )
    if math.isnan(fval):
        return nan_hex
    if math.isinf(fval):
        return pinf_hex if fval > 0 else ninf_hex
    try:
        rounded = struct.unpack(pack_fmt, struct.pack(pack_fmt, fval))[0]
    except OverflowError:
        return pinf_hex if fval > 0 else ninf_hex
    if math.isnan(rounded):
        return nan_hex
    if math.isinf(rounded):
        return pinf_hex if rounded > 0 else ninf_hex
    return format(rounded, fmt_spec)


def _format_f64_attr(val: float) -> str:
    fval = float(val)
    if math.isnan(fval):
        return "0x7FF8000000000000 : f64"
    if math.isinf(fval):
        return ("0x7FF0000000000000" if fval > 0 else "0xFFF0000000000000") + " : f64"
    return f"{fval:.12e} : f64"


def _promote_dtype(a: tl.dtype, b: tl.dtype) -> tl.dtype:
    if a == b:
        return a
    if a.is_bool:
        return b
    if b.is_bool:
        return a
    if tl.float32 in (a, b):
        return tl.float32
    if tl.float16 in (a, b):
        return tl.float16
    if tl.int64 in (a, b):
        return tl.int64
    if tl.uint32 in (a, b):
        return tl.uint32
    return tl.int32


def _broadcast_shapes(shape_a: Sequence[int], shape_b: Sequence[int]) -> tuple[int, ...]:
    if not shape_a:
        return tuple(int(d) for d in shape_b)
    if not shape_b:
        return tuple(int(d) for d in shape_a)
    rank = max(len(shape_a), len(shape_b))
    pad_a = [1] * (rank - len(shape_a)) + [int(d) for d in shape_a]
    pad_b = [1] * (rank - len(shape_b)) + [int(d) for d in shape_b]
    out: list[int] = []
    for da, db in zip(pad_a, pad_b):
        if da == db:
            out.append(da)
        elif da == 1:
            out.append(db)
        elif db == 1:
            out.append(da)
        else:
            raise ValueError(f"Incompatible shapes for broadcasting: {list(shape_a)} and {list(shape_b)}")
    return tuple(out)


def _normalize_structure_kind(kind: str) -> str:
    key = kind.strip().lower().replace("-", "_")
    aliases = {
        "dense": "dense",
        "upper_triangular": "upper_triangular",
        "upper": "upper_triangular",
        "triu": "upper_triangular",
        "lower_triangular": "lower_triangular",
        "lower": "lower_triangular",
        "tril": "lower_triangular",
        "symmetric": "symmetric",
        "sym": "symmetric",
        "diagonal": "diagonal",
        "diag": "diagonal",
        "causal_mask": "causal_mask",
        "causal": "causal_mask",
    }
    if key not in aliases:
        raise ValueError(f"Unknown tlx.structure kind: {kind!r}")
    return aliases[key]


def _collect_target_names(target: ast.AST, out: list[str], seen: set[str]) -> None:
    if isinstance(target, ast.Name):
        if target.id not in seen:
            seen.add(target.id)
            out.append(target.id)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            _collect_target_names(elt, out, seen)


def _collect_assigned_names(stmts: Sequence[ast.stmt]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()

    def walk(body: Sequence[ast.stmt]) -> None:
        for stmt in body:
            if isinstance(stmt, ast.Assign):
                for tgt in stmt.targets:
                    _collect_target_names(tgt, out, seen)
            elif isinstance(stmt, ast.AugAssign):
                _collect_target_names(stmt.target, out, seen)
            elif isinstance(stmt, ast.AnnAssign):
                _collect_target_names(stmt.target, out, seen)
            elif isinstance(stmt, ast.For):
                _collect_target_names(stmt.target, out, seen)
                walk(stmt.body)
                walk(stmt.orelse)
            elif isinstance(stmt, ast.While):
                walk(stmt.body)
                walk(stmt.orelse)
            elif isinstance(stmt, ast.If):
                walk(stmt.body)
                walk(stmt.orelse)
            elif isinstance(stmt, ast.With):
                walk(stmt.body)

    walk(stmts)
    return out


def _strip_terminal_void_return(stmts: Sequence[ast.stmt]) -> list[ast.stmt] | None:
    """If `stmts` ends with a void `return`, return the prefix before that `return`; else `None`."""
    for idx, stmt in enumerate(stmts):
        if isinstance(stmt, ast.Return) and stmt.value is None:
            return list(stmts[:idx])
    return None


def _is_runtime_val(val: Any) -> bool:
    return isinstance(val, (MLIRVal, PtrVal))


def _is_carriable(val: Any) -> bool:
    return isinstance(val, (MLIRVal, PtrVal, bool, int, float))


@dataclass
class _RuntimeParamInfo:
    arg_idx: int
    ssa_name: str
    name: str
    is_pointer: bool
    dtype: tl.dtype
    divisibility: int
    writable: bool = False
    idx32: bool = False
    const_val: int | None = None


@dataclass(frozen=True)
class _CarriedSpec:
    name: str
    ptr_proto: PtrVal | None
    init_mv: MLIRVal
    res_ssa: str
    iter_arg_ssa: str = ""


class _MLIRASTLowerer(ast.NodeVisitor):
    """Lowers a specialized Python `@m1triton.jit` function AST directly into MLIR 18.1.8 text."""

    def __init__(
        self,
        fn: Any,
        func_def: ast.FunctionDef,
        param_specs: Sequence[ParamSpec],
        kernel_name: str,
        *,
        fast_math: bool = False,
        hints: Sequence[Any] = (),
        num_warps: int | None = None,
        num_stages: int | None = None,
    ) -> None:
        self.fn = fn
        self.func_def = func_def
        self.kernel_name = kernel_name
        self.fast_math = bool(fast_math)
        self.num_warps = int(num_warps) if num_warps is not None else None
        self.num_stages = int(num_stages) if num_stages is not None else None

        self._ssa_counter = 0
        self._lines: list[str] = []
        self._indent = 2
        self._terminated = False

        self.env: dict[str, Any] = {}
        self.runtime_params: list[_RuntimeParamInfo] = []
        self.param_by_name: dict[str, _RuntimeParamInfo] = {}
        self.param_by_ssa: dict[str, int] = {}
        self.constexpr_attrs: dict[str, str] = {}

        self.func_hints: dict[str, Any] = {}

        self._seed_globals()
        self._register_params(param_specs)
        for hint in hints:
            self._apply_hint(hint)

    def _fresh_ssa(self, prefix: str = "v") -> str:
        idx = self._ssa_counter
        self._ssa_counter += 1
        return f"%{prefix}{idx}"

    def _emit(self, line: str) -> None:
        self._lines.append(("  " * self._indent) + line)

    def _seed_globals(self) -> None:
        fn_globals = getattr(self.fn, "__globals__", None) or {}
        self.env.update(fn_globals)
        closure = getattr(self.fn, "__closure__", None)
        code = getattr(self.fn, "__code__", None)
        if closure and code:
            for name, cell in zip(code.co_freevars, closure):
                try:
                    self.env[name] = cell.cell_contents
                except ValueError:
                    pass

    def _register_params(self, param_specs: Sequence[ParamSpec]) -> None:
        for ps in param_specs:
            if ps.is_constexpr:
                val = _unwrap_const(ps.constexpr_val)
                self.env[ps.name] = val
                formatted = _format_constexpr_attr(val)
                if formatted is not None:
                    self.constexpr_attrs[ps.name] = formatted
                continue
            arg_idx = len(self.runtime_params)
            ssa = f"%arg{arg_idx}"
            info = _RuntimeParamInfo(
                arg_idx=arg_idx,
                ssa_name=ssa,
                name=ps.name,
                is_pointer=bool(ps.is_pointer),
                dtype=ps.dtype,
                divisibility=int(ps.divisibility),
                writable=False,
                idx32=bool(ps.idx32),
                const_val=ps.const_val,
            )
            self.runtime_params.append(info)
            self.param_by_name[ps.name] = info
            self.param_by_ssa[ssa] = arg_idx
            if ps.is_pointer:
                self.env[ps.name] = PtrVal(
                    base_ssa=ssa,
                    base_memref_type=_mlir_memref_type(ps.dtype),
                    elem_dtype=ps.dtype,
                    offset_val=None,
                    base_param_idx=arg_idx,
                )
            elif ps.eq_val is not None:
                self.env[ps.name] = self._emit_const(int(ps.eq_val), ps.dtype)
            else:
                self.env[ps.name] = MLIRVal(
                    ssa_name=ssa,
                    mlir_type=_mlir_elem_type(ps.dtype),
                    elem_dtype=ps.dtype,
                    shape=(),
                )

    def _mark_writable(self, ptr: PtrVal) -> None:
        if ptr.base_param_idx is not None and 0 <= ptr.base_param_idx < len(self.runtime_params):
            self.runtime_params[ptr.base_param_idx].writable = True

    def _apply_hint(self, hint: Any) -> None:
        if isinstance(hint, tlx.VecWidthHint):
            self.func_hints["vec_width_hint"] = int(hint.width)
        elif isinstance(hint, tlx.TileSpecHint):
            self.func_hints["tile_spec"] = hint
        elif isinstance(hint, tlx.StructureHint):
            self.func_hints["structure"] = tlx.StructureHint(
                kind=_normalize_structure_kind(hint.kind),
                diagonal_offset=int(hint.diagonal_offset),
                is_unit_diagonal=bool(hint.is_unit_diagonal),
            )
        elif isinstance(hint, tlx.LayoutHint):
            self.func_hints["layout_hint"] = hint
        elif isinstance(hint, tlx.PersistentGridHint):
            self.func_hints["persistent_grid"] = hint
        elif isinstance(hint, tlx.EpilogueDAGHint):
            self.func_hints["epilogue"] = hint
        elif isinstance(hint, tlx.FusedTailHint):
            self.func_hints["fused_tail"] = hint
        else:
            raise TypeError(f"Unsupported M1Triton kernel hint: {hint!r}")

    def lower(self) -> str:
        self._lower_stmt_list(self.func_def.body, in_loop=False, allow_branch_return=False)
        if not self._terminated:
            self._emit("return")
        return self._format_module()

    def _format_func_attrs(self) -> list[str]:
        ce_entries = [f"{_mlir_attr_key(k)} = {v}" for k, v in self.constexpr_attrs.items()]
        attrs: list[str] = [
            "tenon.kernel = true",
            f"tenon.fast_math = {_mlir_bool(self.fast_math)}",
            f"tenon.constexprs = {{{', '.join(ce_entries)}}}",
        ]
        if self.num_warps is not None:
            attrs.append(f"tenon.num_warps = {self.num_warps} : i64")
        if self.num_stages is not None:
            attrs.append(f"tenon.num_stages = {self.num_stages} : i64")
        if "vec_width_hint" in self.func_hints:
            attrs.append(f"tenon.vec_width_hint = {int(self.func_hints['vec_width_hint'])} : i64")
        if "tile_spec" in self.func_hints:
            ts: tlx.TileSpecHint = self.func_hints["tile_spec"]
            attrs.append(
                "tenon.tile_spec = {"
                f"bm = {ts.bm} : i64, bn = {ts.bn} : i64, bk = {ts.bk} : i64, "
                f"num_simdgroups = {ts.num_simdgroups} : i64, "
                f"double_buffer = {_mlir_bool(ts.double_buffer)}, "
                f"split_k = {ts.split_k} : i64, swizzle_w = {ts.swizzle_w} : i64"
                "}"
            )
        if "structure" in self.func_hints:
            st: tlx.StructureHint = self.func_hints["structure"]
            attrs.append(
                "tenon.structure = {"
                f"kind = {_mlir_str(st.kind)}, "
                f"diagonal_offset = {st.diagonal_offset} : i64, "
                f"is_unit_diagonal = {_mlir_bool(st.is_unit_diagonal)}"
                "}"
            )
        if "layout_hint" in self.func_hints:
            lh: tlx.LayoutHint = self.func_hints["layout_hint"]
            attrs.append(
                "tenon.layout_hint = {"
                f"layout = {_mlir_str(lh.layout)}, "
                f"prefer_vec4 = {_mlir_bool(lh.prefer_vec4)}"
                "}"
            )
        if "persistent_grid" in self.func_hints:
            pg: tlx.PersistentGridHint = self.func_hints["persistent_grid"]
            attrs.append(
                "tenon.persistent_grid = {"
                f"enabled = {_mlir_bool(pg.enabled)}, "
                f"max_tgs_per_core = {pg.max_tgs_per_core} : i64, "
                f"swizzle_w = {pg.swizzle_w} : i64"
                "}"
            )
        if "epilogue" in self.func_hints:
            dag: tlx.EpilogueDAGHint = self.func_hints["epilogue"]
            step_strs = [
                "{"
                f"op = {_mlir_str(s.op)}, "
                f"param0 = {_format_f64_attr(s.param0)}, "
                f"param1 = {_format_f64_attr(s.param1)}, "
                f"arg_idx = {s.arg_idx} : i64"
                "}"
                for s in dag.steps
            ]
            attrs.append(f"tenon.epilogue = [{', '.join(step_strs)}]")
        if "fused_tail" in self.func_hints:
            ft: tlx.FusedTailHint = self.func_hints["fused_tail"]
            attrs.append(
                "tenon.fused_tail = {"
                f"kind = {_mlir_str(ft.kind)}, "
                f"kernel_size = {ft.kernel_size} : i64, "
                f"stride = {ft.stride} : i64, "
                f"post_scale = {_format_f64_attr(ft.post_scale)}, "
                f"keep_dims = {_mlir_bool(ft.keep_dims)}"
                "}"
            )
        return attrs

    def _format_module(self) -> str:
        param_lines: list[str] = []
        for p in self.runtime_params:
            p_ty = _mlir_memref_type(p.dtype) if p.is_pointer else _mlir_elem_type(p.dtype)
            p_attrs = [f"tenon.name = {_mlir_str(p.name)}"]
            if p.is_pointer and p.divisibility >= 16:
                p_attrs.append("tenon.align = 16 : i64")
            elif not p.is_pointer and p.divisibility >= 4:
                p_attrs.append(f"tenon.divisible = {int(p.divisibility)} : i64")
            if p.is_pointer and p.idx32:
                p_attrs.append("tenon.idx32 = true")
            if not p.is_pointer and p.const_val is not None:
                p_attrs.append(f"tenon.const_val = {int(p.const_val)} : i64")
            if p.dtype == tl.uint32:
                p_attrs.append("tenon.unsigned = true")
            if p.is_pointer and p.writable:
                p_attrs.append("tenon.writable = true")
            param_lines.append(f"    {p.ssa_name}: {p_ty} {{{', '.join(p_attrs)}}}")

        func_attrs = self._format_func_attrs()
        out: list[str] = ["module {"]
        if param_lines:
            out.append(f"  func.func @{self.kernel_name}(")
            for idx, pline in enumerate(param_lines):
                suffix = "," if idx + 1 < len(param_lines) else ""
                out.append(pline + suffix)
            out.append("  ) attributes {")
        else:
            out.append(f"  func.func @{self.kernel_name}() attributes {{")
        for idx, aline in enumerate(func_attrs):
            suffix = "," if idx + 1 < len(func_attrs) else ""
            out.append(f"    {aline}{suffix}")
        out.append("  } {")
        out.extend(self._lines)
        out.append("  }")
        out.append("}")
        return "\n".join(out) + "\n"

    # --- Constants, casts, broadcasting, and pointer arithmetic ---

    def _emit_const(self, val: bool | int | float, dt: tl.dtype) -> MLIRVal:
        if dt.is_bool:
            ssa = self._fresh_ssa("c")
            self._emit(f"{ssa} = arith.constant {_mlir_bool(bool(val))}")
            return MLIRVal(ssa, "i1", tl.bool_, ())
        if dt.is_floating:
            lit = _format_float_literal(float(val), dt)
            ty = _mlir_elem_type(dt)
            ssa = self._fresh_ssa("cst")
            self._emit(f"{ssa} = arith.constant {lit} : {ty}")
            return MLIRVal(ssa, ty, dt, ())
        ty = _mlir_elem_type(dt)
        ival = int(val)
        if dt == tl.uint32:
            ival &= 0xFFFFFFFF
        ssa = self._fresh_ssa("c")
        self._emit(f"{ssa} = arith.constant {ival} : {ty}")
        return MLIRVal(ssa, ty, dt, ())

    def _materialize_val(self, val: Any, hint_dtype: tl.dtype | None = None) -> MLIRVal:
        if isinstance(val, MLIRVal):
            return val
        if isinstance(val, PtrVal):
            raise TypeError("Cannot convert pointer expression to non-pointer tensor/scalar value")
        val = _unwrap_const(val)
        if isinstance(val, bool):
            return self._emit_const(val, hint_dtype if hint_dtype is not None else tl.bool_)
        if isinstance(val, int):
            if hint_dtype is not None:
                return self._emit_const(val, hint_dtype)
            dt = tl.int32 if _INT32_MIN <= val <= _INT32_MAX else tl.int64
            return self._emit_const(val, dt)
        if isinstance(val, float):
            if hint_dtype is not None and hint_dtype.is_floating:
                return self._emit_const(val, hint_dtype)
            return self._emit_const(val, tl.float32)
        raise TypeError(f"Cannot materialize compile-time value {val!r} as MLIR SSA value")

    def _splat_const(self, val: bool | int | float, dt: tl.dtype, shape: tuple[int, ...]) -> MLIRVal:
        c = self._emit_const(val, dt)
        return self._broadcast_to_shape(c, shape) if shape else c

    def _coerce_to_dtype(self, val: Any, target_dt: tl.dtype) -> MLIRVal:
        if not isinstance(val, MLIRVal):
            return self._emit_const(_unwrap_const(val), target_dt)
        cur_dt = val.elem_dtype
        if cur_dt == target_dt:
            return val
        if cur_dt in (tl.int32, tl.uint32) and target_dt in (tl.int32, tl.uint32):
            return MLIRVal(val.ssa_name, val.mlir_type, target_dt, val.shape, val.structure)

        dst_ty = _mlir_type(target_dt, val.shape)
        if target_dt.is_bool:
            zero = self._splat_const(0, cur_dt, val.shape)
            ssa = self._fresh_ssa()
            if cur_dt.is_floating:
                self._emit(f"{ssa} = arith.cmpf une, {val.ssa_name}, {zero.ssa_name} : {val.mlir_type}")
            else:
                self._emit(f"{ssa} = arith.cmpi ne, {val.ssa_name}, {zero.ssa_name} : {val.mlir_type}")
            return MLIRVal(ssa, dst_ty, tl.bool_, val.shape)

        if cur_dt.is_bool:
            cast_op = "arith.uitofp" if target_dt.is_floating else "arith.extui"
        elif cur_dt.is_floating and target_dt.is_floating:
            cast_op = "arith.extf" if target_dt.itemsize > cur_dt.itemsize else "arith.truncf"
        elif cur_dt.is_floating and not target_dt.is_floating:
            cast_op = "arith.fptoui" if target_dt == tl.uint32 else "arith.fptosi"
        elif not cur_dt.is_floating and target_dt.is_floating:
            cast_op = "arith.uitofp" if cur_dt == tl.uint32 else "arith.sitofp"
        else:
            if target_dt.itemsize > cur_dt.itemsize:
                cast_op = "arith.extui" if cur_dt == tl.uint32 else "arith.extsi"
            else:
                cast_op = "arith.trunci"

        ssa = self._fresh_ssa()
        self._emit(f"{ssa} = {cast_op} {val.ssa_name} : {val.mlir_type} to {dst_ty}")
        return MLIRVal(ssa, dst_ty, target_dt, val.shape, val.structure)

    def _emit_expand_dims(self, val: MLIRVal, axis: int) -> MLIRVal:
        rank = len(val.shape)
        ax = int(axis)
        if ax < 0:
            ax += rank + 1
        if ax < 0 or ax > rank:
            raise ValueError(f"expand_dims axis {axis} out of range for rank {rank}")
        new_shape = val.shape[:ax] + (1,) + val.shape[ax:]
        dst_ty = _mlir_type(val.elem_dtype, new_shape)
        ssa = self._fresh_ssa()
        if val.is_scalar:
            self._emit(f"{ssa} = tenon_hl.splat {val.ssa_name} : {val.mlir_type} -> {dst_ty}")
        else:
            self._emit(f"{ssa} = tenon_hl.expand_dims {val.ssa_name} {{axis = {ax} : i64}} : {val.mlir_type} -> {dst_ty}")
        return MLIRVal(ssa, dst_ty, val.elem_dtype, new_shape, val.structure)

    def _broadcast_to_shape(self, val: MLIRVal, target_shape: Sequence[int]) -> MLIRVal:
        target = tuple(int(d) for d in target_shape)
        if not target:
            if val.is_tensor:
                raise ValueError(f"Cannot broadcast tensor of shape {val.shape} down to scalar")
            return val
        if val.is_scalar:
            dst_ty = _mlir_type(val.elem_dtype, target)
            ssa = self._fresh_ssa()
            self._emit(f"{ssa} = tenon_hl.splat {val.ssa_name} : {val.mlir_type} -> {dst_ty}")
            return MLIRVal(ssa, dst_ty, val.elem_dtype, target, val.structure)
        if val.shape == target:
            return val
        cur = val
        while len(cur.shape) < len(target):
            cur = self._emit_expand_dims(cur, 0)
        if len(cur.shape) > len(target):
            raise ValueError(f"Cannot broadcast shape {val.shape} to lower-rank shape {target}")
        for dc, dt in zip(cur.shape, target):
            if dc != dt and dc != 1:
                raise ValueError(f"Cannot broadcast shape {val.shape} to {target}")
        if cur.shape != target:
            dst_ty = _mlir_type(cur.elem_dtype, target)
            ssa = self._fresh_ssa()
            self._emit(f"{ssa} = tenon_hl.broadcast {cur.ssa_name} : {cur.mlir_type} -> {dst_ty}")
            cur = MLIRVal(ssa, dst_ty, cur.elem_dtype, target, cur.structure)
        return cur

    def _ensure_bool(self, val: Any) -> MLIRVal:
        if not isinstance(val, MLIRVal):
            return self._emit_const(bool(_unwrap_const(val)), tl.bool_)
        if val.is_bool:
            return val
        return self._coerce_to_dtype(val, tl.bool_)

    def _match_carried_val(self, name: str, val: Any, ref: MLIRVal, region: str) -> MLIRVal:
        if isinstance(val, PtrVal):
            raise TypeError(
                f"Carried variable {name!r} changed from {ref.mlir_type} to pointer inside {region}"
            )
        if isinstance(val, MLIRVal):
            if val.shape != ref.shape:
                raise TypeError(
                    f"Carried variable {name!r} changed shape from {ref.shape} ({ref.mlir_type}) "
                    f"to {val.shape} ({val.mlir_type}) inside {region}"
                )
            if val.elem_dtype != ref.elem_dtype:
                raise TypeError(
                    f"Carried variable {name!r} changed dtype from {ref.elem_dtype} ({ref.mlir_type}) "
                    f"to {val.elem_dtype} ({val.mlir_type}) inside {region}"
                )
            return val

        u = _unwrap_const(val)
        if not isinstance(u, (bool, int, float)):
            raise TypeError(
                f"Carried variable {name!r} changed from {ref.mlir_type} to {type(u).__name__} inside {region}"
            )
        if ref.is_tensor:
            raise TypeError(
                f"Carried variable {name!r} changed shape from {ref.shape} ({ref.mlir_type}) "
                f"to scalar constant {u!r} inside {region}"
            )
        target_dt = ref.elem_dtype
        if isinstance(u, bool):
            if not target_dt.is_bool:
                raise TypeError(
                    f"Carried variable {name!r} changed dtype from {target_dt} ({ref.mlir_type}) "
                    f"to bool inside {region}"
                )
            return self._emit_const(u, target_dt)
        if isinstance(u, int):
            if target_dt == tl.int32 and _INT32_MIN <= u <= _INT32_MAX:
                return self._emit_const(u, target_dt)
            if target_dt == tl.int64 and -(1 << 63) <= u < (1 << 63):
                return self._emit_const(u, target_dt)
            if target_dt == tl.uint32 and 0 <= u <= 0xFFFFFFFF:
                return self._emit_const(u, target_dt)
            if target_dt.is_floating:
                return self._emit_const(u, target_dt)
            raise TypeError(
                f"Carried variable {name!r} cannot safely coerce integer literal {u!r} "
                f"to {target_dt} ({ref.mlir_type}) inside {region}"
            )
        if target_dt.is_floating:
            return self._emit_const(u, target_dt)
        raise TypeError(
            f"Carried variable {name!r} changed dtype from {target_dt} ({ref.mlir_type}) "
            f"to float ({u!r}) inside {region}"
        )

    def _prepare_carried_specs(
        self,
        var_names: Sequence[str],
        *,
        res_prefix: str,
        with_iter_arg: bool = False,
    ) -> list[_CarriedSpec]:
        specs: list[_CarriedSpec] = []
        for name in var_names:
            cur = self.env[name]
            iter_arg_ssa = self._fresh_ssa("iter") if with_iter_arg else ""
            res_ssa = self._fresh_ssa(res_prefix)
            if isinstance(cur, PtrVal):
                off = self._materialize_ptr_offset(cur)
                ptr_norm = PtrVal(
                    cur.base_ssa,
                    cur.base_memref_type,
                    cur.elem_dtype,
                    off,
                    cur.base_param_idx,
                    cur.structure,
                )
                self.env[name] = ptr_norm
                specs.append(_CarriedSpec(name, ptr_norm, off, res_ssa, iter_arg_ssa))
            else:
                mv = self._materialize_val(cur)
                self.env[name] = mv
                specs.append(_CarriedSpec(name, None, mv, res_ssa, iter_arg_ssa))
        return specs

    def _bind_carried_specs(
        self,
        specs: Sequence[_CarriedSpec],
        *,
        use_iter_arg: bool = False,
    ) -> None:
        for spec in specs:
            ssa = spec.iter_arg_ssa if use_iter_arg else spec.res_ssa
            mv = MLIRVal(
                ssa,
                spec.init_mv.mlir_type,
                spec.init_mv.elem_dtype,
                spec.init_mv.shape,
                spec.init_mv.structure,
            )
            if spec.ptr_proto is not None:
                self.env[spec.name] = PtrVal(
                    spec.ptr_proto.base_ssa,
                    spec.ptr_proto.base_memref_type,
                    spec.ptr_proto.elem_dtype,
                    mv,
                    spec.ptr_proto.base_param_idx,
                    spec.ptr_proto.structure,
                )
            else:
                self.env[spec.name] = mv

    def _emit_carried_yield(self, specs: Sequence[_CarriedSpec], region: str) -> None:
        if not specs:
            return
        yield_ssas: list[str] = []
        yield_types: list[str] = []
        for spec in specs:
            cur = self.env[spec.name]
            if spec.ptr_proto is not None:
                if not isinstance(cur, PtrVal) or cur.base_ssa != spec.ptr_proto.base_ssa:
                    raise TypeError(f"Pointer variable {spec.name!r} changed base memref inside {region}")
                cur_off = 0 if cur.offset_val is None else cur.offset_val
                y_mv = self._match_carried_val(spec.name, cur_off, spec.init_mv, region)
            else:
                y_mv = self._match_carried_val(spec.name, cur, spec.init_mv, region)
            yield_ssas.append(y_mv.ssa_name)
            yield_types.append(spec.init_mv.mlir_type)
        self._emit(f"scf.yield {', '.join(yield_ssas)} : {', '.join(yield_types)}")

    @staticmethod
    def _infer_mixed_const_dtype(
        ssa_dt: tl.dtype,
        py_const: Any,
        *,
        force_float: bool,
        promote_bool_to_int: bool,
    ) -> tl.dtype:
        if isinstance(py_const, float) and not ssa_dt.is_floating:
            return tl.float32
        if force_float and not ssa_dt.is_floating:
            return tl.float32
        if isinstance(py_const, int) and not isinstance(py_const, bool) and ssa_dt.is_bool:
            return tl.int32 if _INT32_MIN <= py_const <= _INT32_MAX else tl.int64
        if (
            isinstance(py_const, int)
            and not isinstance(py_const, bool)
            and ssa_dt == tl.int32
            and not (_INT32_MIN <= py_const <= _INT32_MAX)
        ):
            return tl.int64
        if promote_bool_to_int and ssa_dt.is_bool:
            return tl.int32
        return ssa_dt

    def _align_binary_operands(
        self, lhs: Any, rhs: Any, *, force_float: bool = False, promote_bool_to_int: bool = False
    ) -> tuple[MLIRVal, MLIRVal, tl.dtype]:
        if isinstance(lhs, MLIRVal) and not isinstance(rhs, MLIRVal):
            rhs_c = _unwrap_const(rhs)
            target_dt = self._infer_mixed_const_dtype(
                lhs.elem_dtype, rhs_c, force_float=force_float, promote_bool_to_int=promote_bool_to_int
            )
            lhs_v = self._coerce_to_dtype(lhs, target_dt)
            rhs_v = self._emit_const(rhs_c, target_dt)
        elif not isinstance(lhs, MLIRVal) and isinstance(rhs, MLIRVal):
            lhs_c = _unwrap_const(lhs)
            target_dt = self._infer_mixed_const_dtype(
                rhs.elem_dtype, lhs_c, force_float=force_float, promote_bool_to_int=promote_bool_to_int
            )
            lhs_v = self._emit_const(lhs_c, target_dt)
            rhs_v = self._coerce_to_dtype(rhs, target_dt)
        else:
            lhs_m = self._materialize_val(lhs)
            rhs_m = self._materialize_val(rhs)
            target_dt = _promote_dtype(lhs_m.elem_dtype, rhs_m.elem_dtype)
            if force_float and not target_dt.is_floating:
                target_dt = tl.float32
            elif promote_bool_to_int and target_dt.is_bool:
                target_dt = tl.int32
            lhs_v = self._coerce_to_dtype(lhs_m, target_dt)
            rhs_v = self._coerce_to_dtype(rhs_m, target_dt)

        target_shape = _broadcast_shapes(lhs_v.shape, rhs_v.shape)
        if target_shape:
            lhs_v = self._broadcast_to_shape(lhs_v, target_shape)
            rhs_v = self._broadcast_to_shape(rhs_v, target_shape)
        return lhs_v, rhs_v, target_dt

    def _lower_ptr_offset(self, ptr: PtrVal, off_raw: Any, *, subtract: bool = False) -> PtrVal:
        if isinstance(off_raw, PtrVal):
            raise TypeError("Cannot add or subtract two pointer expressions")
        if isinstance(off_raw, MLIRVal):
            off_v = off_raw if off_raw.is_int else self._coerce_to_dtype(off_raw, tl.int32)
        else:
            ival = int(_unwrap_const(off_raw))
            dt = tl.int32 if _INT32_MIN <= ival <= _INT32_MAX else tl.int64
            off_v = self._emit_const(-ival if subtract else ival, dt)
            subtract = False

        if ptr.offset_val is None:
            if subtract:
                zero = self._splat_const(0, off_v.elem_dtype, off_v.shape)
                ssa = self._fresh_ssa()
                self._emit(f"{ssa} = arith.subi {zero.ssa_name}, {off_v.ssa_name} : {off_v.mlir_type}")
                new_off = MLIRVal(ssa, off_v.mlir_type, off_v.elem_dtype, off_v.shape)
            else:
                new_off = off_v
        else:
            op_node: ast.operator = ast.Sub() if subtract else ast.Add()
            new_off = self._apply_binop(op_node, ptr.offset_val, off_v)

        return PtrVal(
            base_ssa=ptr.base_ssa,
            base_memref_type=ptr.base_memref_type,
            elem_dtype=ptr.elem_dtype,
            offset_val=new_off,
            base_param_idx=ptr.base_param_idx,
            structure=ptr.structure,
        )

    def _materialize_ptr_offset(self, ptr: PtrVal) -> MLIRVal:
        if ptr.offset_val is not None:
            return ptr.offset_val
        return self._emit_const(0, tl.int32)

    def _apply_binop(self, op_node: ast.operator, lhs: Any, rhs: Any) -> Any:
        if not _is_runtime_val(lhs) and not _is_runtime_val(rhs):
            py_fn = _PY_BINOPS.get(type(op_node))
            if py_fn is None:
                raise NotImplementedError(f"Unsupported binary operator: {type(op_node).__name__}")
            return py_fn(_unwrap_const(lhs), _unwrap_const(rhs))

        if isinstance(op_node, ast.Add):
            if isinstance(lhs, PtrVal):
                return self._lower_ptr_offset(lhs, rhs, subtract=False)
            if isinstance(rhs, PtrVal):
                return self._lower_ptr_offset(rhs, lhs, subtract=False)
        if isinstance(op_node, ast.Sub) and isinstance(lhs, PtrVal):
            return self._lower_ptr_offset(lhs, rhs, subtract=True)

        is_true_div = isinstance(op_node, ast.Div)
        is_floor_div = isinstance(op_node, ast.FloorDiv)
        is_arith_op = isinstance(op_node, (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod, ast.Pow, ast.LShift, ast.RShift))
        lhs_v, rhs_v, dt = self._align_binary_operands(
            lhs, rhs, force_float=is_true_div, promote_bool_to_int=is_arith_op
        )
        ty = lhs_v.mlir_type

        if isinstance(op_node, ast.Add):
            op = "arith.addf" if dt.is_floating else "arith.addi"
        elif isinstance(op_node, ast.Sub):
            op = "arith.subf" if dt.is_floating else "arith.subi"
        elif isinstance(op_node, ast.Mult):
            op = "arith.mulf" if dt.is_floating else "arith.muli"
        elif isinstance(op_node, (ast.Div, ast.FloorDiv)):
            if dt.is_floating:
                op = "arith.divf"
            else:
                op = "arith.divui" if dt == tl.uint32 else "arith.divsi"
        elif isinstance(op_node, ast.Mod):
            if dt.is_floating:
                op = "arith.remf"
            else:
                op = "arith.remui" if dt == tl.uint32 else "arith.remsi"
        elif isinstance(op_node, ast.Pow):
            op = "math.powf" if dt.is_floating else "math.ipowi"
        elif isinstance(op_node, ast.BitAnd):
            op = "arith.andi"
        elif isinstance(op_node, ast.BitOr):
            op = "arith.ori"
        elif isinstance(op_node, ast.BitXor):
            op = "arith.xori"
        elif isinstance(op_node, ast.LShift):
            op = "arith.shli"
        elif isinstance(op_node, ast.RShift):
            op = "arith.shrui" if dt == tl.uint32 else "arith.shrsi"
        else:
            raise NotImplementedError(f"Unsupported SSA binary operator: {type(op_node).__name__}")

        ssa = self._fresh_ssa()
        self._emit(f"{ssa} = {op} {lhs_v.ssa_name}, {rhs_v.ssa_name} : {ty}")
        res = MLIRVal(ssa, ty, dt, lhs_v.shape)
        if is_floor_div and dt.is_floating:
            fl_ssa = self._fresh_ssa()
            self._emit(f"{fl_ssa} = math.floor {res.ssa_name} : {ty}")
            return MLIRVal(fl_ssa, ty, dt, lhs_v.shape)
        return res

    def _emit_minmax(self, is_max: bool, lhs: Any, rhs: Any) -> Any:
        if not _is_runtime_val(lhs) and not _is_runtime_val(rhs):
            l_c, r_c = _unwrap_const(lhs), _unwrap_const(rhs)
            return max(l_c, r_c) if is_max else min(l_c, r_c)
        lhs_v, rhs_v, dt = self._align_binary_operands(lhs, rhs)
        if dt.is_floating:
            op = "arith.maximumf" if is_max else "arith.minimumf"
        elif dt == tl.uint32 or dt.is_bool:
            op = "arith.maxui" if is_max else "arith.minui"
        else:
            op = "arith.maxsi" if is_max else "arith.minsi"
        ssa = self._fresh_ssa()
        self._emit(f"{ssa} = {op} {lhs_v.ssa_name}, {rhs_v.ssa_name} : {lhs_v.mlir_type}")
        return MLIRVal(ssa, lhs_v.mlir_type, dt, lhs_v.shape)

    # --- Statement visitors ---

    def _bind_target(self, target: ast.AST, value: Any) -> None:
        if isinstance(target, ast.Name):
            self.env[target.id] = value
        elif isinstance(target, (ast.Tuple, ast.List)):
            if not isinstance(value, (tuple, list)) or len(value) != len(target.elts):
                raise ValueError(f"Cannot unpack {value!r} into {len(target.elts)} targets")
            for elt, v in zip(target.elts, value):
                self._bind_target(elt, v)
        else:
            raise NotImplementedError(f"Unsupported assignment target: {type(target).__name__}")

    def visit_Assign(self, node: ast.Assign) -> None:
        val = self._eval(node.value)
        for target in node.targets:
            self._bind_target(target, val)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.value is None:
            return
        val = self._eval(node.value)
        self._bind_target(node.target, val)

    def _is_tl_dot_without_acc(self, call_node: ast.Call) -> bool:
        resolved = self._resolve_callable(call_node.func)
        if resolved is None or resolved[0] != "tl" or resolved[1] != "dot":
            return False
        if len(call_node.args) >= 3:
            return False
        return all(kw.arg != "acc" for kw in call_node.keywords)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        if not isinstance(node.target, ast.Name):
            raise NotImplementedError("Augmented assignment only supports simple variable names")
        name = node.target.id
        if name not in self.env:
            raise NameError(f"Undefined variable in augmented assignment: {name}")
        cur = self.env[name]

        if (
            isinstance(node.op, ast.Add)
            and isinstance(cur, MLIRVal)
            and isinstance(node.value, ast.Call)
            and self._is_tl_dot_without_acc(node.value)
        ):
            args, kwargs = self._eval_call_args(node.value)
            kwargs["acc"] = cur
            res = self._lower_tl_dot(args, kwargs)
            self._bind_target(node.target, res)
            return

        rhs = self._eval(node.value)
        res = self._apply_binop(node.op, cur, rhs)
        self._bind_target(node.target, res)

    def visit_Expr(self, node: ast.Expr) -> None:
        self._eval(node.value)

    def visit_Pass(self, node: ast.Pass) -> None:
        return None

    def _lower_stmt_list(
        self,
        stmts: Sequence[ast.stmt],
        *,
        in_loop: bool = False,
        allow_branch_return: bool = False,
    ) -> None:
        for idx, stmt in enumerate(stmts):
            if self._terminated:
                return
            if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                continue
            if isinstance(stmt, ast.Return):
                if stmt.value is not None:
                    raise NotImplementedError("GPU kernels cannot return values; write outputs with tl.store")
                if in_loop:
                    raise ValueError(
                        "Early `return` inside `for`/`while` loops is not supported in MLIR SCF lowering; "
                        "use a loop condition or predicate mask instead"
                    )
                if self._indent == 2:
                    self._emit("return")
                    self._terminated = True
                    return
                if allow_branch_return:
                    return
                raise ValueError(
                    "Early `return` inside non-tail nested regions is not supported in MLIR SCF lowering; "
                    "use a predicate mask instead"
                )
            if isinstance(stmt, ast.If) and not in_loop and (self._indent == 2 or allow_branch_return):
                body_pre = _strip_terminal_void_return(stmt.body)
                else_pre = _strip_terminal_void_return(stmt.orelse)
                if body_pre is not None or else_pre is not None:
                    tail = list(stmts[idx + 1 :])
                    if body_pre is not None and else_pre is None:
                        if not body_pre and not stmt.orelse:
                            if tail:
                                inv_if = ast.If(
                                    test=ast.UnaryOp(op=ast.Not(), operand=stmt.test),
                                    body=tail,
                                    orelse=[],
                                )
                                self._lower_if(inv_if, in_loop=False, allow_branch_return=True)
                        else:
                            wrapped = ast.If(
                                test=stmt.test,
                                body=body_pre,
                                orelse=list(stmt.orelse) + tail,
                            )
                            self._lower_if(wrapped, in_loop=False, allow_branch_return=True)
                    elif else_pre is not None and body_pre is None:
                        wrapped = ast.If(
                            test=stmt.test,
                            body=list(stmt.body) + tail,
                            orelse=else_pre,
                        )
                        self._lower_if(wrapped, in_loop=False, allow_branch_return=True)
                    else:
                        assert body_pre is not None and else_pre is not None
                        wrapped = ast.If(test=stmt.test, body=body_pre, orelse=else_pre)
                        self._lower_if(wrapped, in_loop=False, allow_branch_return=True)
                    return
                self._lower_if(stmt, in_loop=False, allow_branch_return=allow_branch_return)
                continue
            if isinstance(stmt, ast.If):
                self._lower_if(stmt, in_loop=in_loop, allow_branch_return=False)
                continue
            if isinstance(stmt, ast.For):
                self._lower_for(stmt)
                continue
            if isinstance(stmt, ast.While):
                self._lower_while(stmt)
                continue
            self.visit(stmt)

    def visit_Return(self, node: ast.Return) -> None:
        self._lower_stmt_list([node], in_loop=self._indent > 2, allow_branch_return=False)

    def visit_Assert(self, node: ast.Assert) -> None:
        cond = self._eval(node.test)
        if _is_runtime_val(cond):
            return
        msg = self._eval(node.msg) if node.msg is not None else "Kernel assertion failed"
        assert bool(cond), str(msg)

    def visit_If(self, node: ast.If) -> None:
        self._lower_if(node, in_loop=self._indent > 2, allow_branch_return=False)

    def _lower_if(
        self,
        node: ast.If,
        *,
        in_loop: bool = False,
        allow_branch_return: bool = False,
    ) -> None:
        test_val = self._eval(node.test)
        if not _is_runtime_val(test_val):
            branch = node.body if bool(_unwrap_const(test_val)) else node.orelse
            self._lower_stmt_list(branch, in_loop=in_loop, allow_branch_return=allow_branch_return)
            return

        cond_v = self._ensure_bool(test_val)
        if cond_v.is_tensor:
            raise TypeError("Runtime `if` condition must be scalar; use `tl.where` for tile predicates")

        assigned = _collect_assigned_names(list(node.body) + list(node.orelse))
        updated_vars = [name for name in assigned if name in self.env and _is_carriable(self.env[name])]
        carried_specs = self._prepare_carried_specs(updated_vars, res_prefix="if")

        with_else = bool(node.orelse) or bool(carried_specs)
        if carried_specs:
            lhs_decl = ", ".join(spec.res_ssa for spec in carried_specs)
            ty_list = ", ".join(spec.init_mv.mlir_type for spec in carried_specs)
            self._emit(f"{lhs_decl} = scf.if {cond_v.ssa_name} -> ({ty_list}) {{")
        else:
            self._emit(f"scf.if {cond_v.ssa_name} {{")

        saved_env = dict(self.env)

        self._indent += 1
        self.env = dict(saved_env)
        self._lower_stmt_list(node.body, in_loop=in_loop, allow_branch_return=allow_branch_return)
        self._emit_carried_yield(carried_specs, "runtime `if`")
        self._indent -= 1

        if with_else:
            self._emit("} else {")
            self._indent += 1
            self.env = dict(saved_env)
            self._lower_stmt_list(node.orelse, in_loop=in_loop, allow_branch_return=allow_branch_return)
            self._emit_carried_yield(carried_specs, "runtime `else`")
            self._indent -= 1
        self._emit("}")

        self.env = saved_env
        self._bind_carried_specs(carried_specs)

    def visit_While(self, node: ast.While) -> None:
        self._lower_while(node)

    def _lower_while(self, node: ast.While) -> None:
        if node.orelse:
            raise NotImplementedError("`while ... else` is not supported in M1Triton kernels")

        assigned = _collect_assigned_names(node.body)
        carried_vars = [name for name in assigned if name in self.env and _is_carriable(self.env[name])]
        if not carried_vars:
            test_preview = self._eval(node.test)
            if not _is_runtime_val(test_preview):
                if bool(_unwrap_const(test_preview)):
                    raise ValueError("Infinite compile-time `while True` loop without carried exit state")
                return

        carried_specs = self._prepare_carried_specs(carried_vars, res_prefix="whl", with_iter_arg=True)
        do_arg_ssas = [self._fresh_ssa("wdo") for _ in carried_specs]
        res_types = ", ".join(spec.init_mv.mlir_type for spec in carried_specs)

        if carried_specs:
            res_decl = ", ".join(spec.res_ssa for spec in carried_specs)
            iter_binds = ", ".join(f"{spec.iter_arg_ssa} = {spec.init_mv.ssa_name}" for spec in carried_specs)
            self._emit(f"{res_decl} = scf.while ({iter_binds}) : ({res_types}) -> ({res_types}) {{")
        else:
            self._emit("scf.while : () -> () {")

        saved_env = dict(self.env)
        self._indent += 1
        self.env = dict(saved_env)
        self._bind_carried_specs(carried_specs, use_iter_arg=True)
        cond_raw = self._eval(node.test)
        cond_v = self._ensure_bool(cond_raw)
        if cond_v.is_tensor:
            raise TypeError("Runtime `while` condition must be scalar")
        if carried_specs:
            cond_args = ", ".join(spec.iter_arg_ssa for spec in carried_specs)
            self._emit(f"scf.condition({cond_v.ssa_name}) {cond_args} : {res_types}")
        else:
            self._emit(f"scf.condition({cond_v.ssa_name})")
        self._indent -= 1

        if carried_specs:
            bb_args = ", ".join(f"{s}: {spec.init_mv.mlir_type}" for s, spec in zip(do_arg_ssas, carried_specs))
            self._emit("} do {")
            self._emit(f"^bb0({bb_args}):")
        else:
            self._emit("} do {")

        self._indent += 1
        self.env = dict(saved_env)
        for s_ssa, spec in zip(do_arg_ssas, carried_specs):
            mv = MLIRVal(s_ssa, spec.init_mv.mlir_type, spec.init_mv.elem_dtype, spec.init_mv.shape)
            if spec.ptr_proto is not None:
                self.env[spec.name] = PtrVal(
                    spec.ptr_proto.base_ssa,
                    spec.ptr_proto.base_memref_type,
                    spec.ptr_proto.elem_dtype,
                    mv,
                    spec.ptr_proto.base_param_idx,
                    spec.ptr_proto.structure,
                )
            else:
                self.env[spec.name] = mv

        self._lower_stmt_list(node.body, in_loop=True, allow_branch_return=False)
        if carried_specs:
            self._emit_carried_yield(carried_specs, "`while` loop")
        else:
            self._emit("scf.yield")
        self._indent -= 1
        self._emit("}")

        self.env = saved_env
        self._bind_carried_specs(carried_specs)

    def visit_For(self, node: ast.For) -> None:
        self._lower_for(node)

    def _lower_for(self, node: ast.For) -> None:
        if not isinstance(node.target, ast.Name):
            raise NotImplementedError("`for` loop target must be a single loop variable name")
        if node.orelse:
            raise NotImplementedError("`for ... else` is not supported in M1Triton kernels")
        loop_var = node.target.id

        if not isinstance(node.iter, ast.Call):
            raise NotImplementedError("`for` loop iterator must be `range(...)` or `tl.static_range(...)`")

        iter_resolved = self._resolve_callable(node.iter.func)
        iter_kind = (iter_resolved[0], iter_resolved[1]) if iter_resolved is not None else None
        args, kwargs = self._eval_call_args(node.iter)
        if kwargs:
            raise NotImplementedError("Keyword arguments to range/static_range are not supported")

        if iter_kind == ("tl", "static_range"):
            py_bounds = [int(_unwrap_const(a)) for a in args]
            for iv in range(*py_bounds):
                self.env[loop_var] = iv
                self._lower_stmt_list(node.body, in_loop=self._indent > 2, allow_branch_return=False)
            return

        if iter_kind != ("builtin", "range"):
            raise NotImplementedError(f"Unsupported `for` iterator: {ast.dump(node.iter)}")

        if len(args) == 1:
            lo_raw, hi_raw, step_raw = 0, args[0], 1
        elif len(args) == 2:
            lo_raw, hi_raw, step_raw = args[0], args[1], 1
        elif len(args) == 3:
            lo_raw, hi_raw, step_raw = args[0], args[1], args[2]
        else:
            raise ValueError(f"range() expects 1 to 3 arguments, got {len(args)}")

        bound_dt = tl.int32
        for b in (lo_raw, hi_raw, step_raw):
            if isinstance(b, MLIRVal) and b.elem_dtype == tl.int64:
                bound_dt = tl.int64
            elif isinstance(b, int) and not isinstance(b, bool) and not (_INT32_MIN <= b <= _INT32_MAX):
                bound_dt = tl.int64

        lo_v = self._coerce_to_dtype(lo_raw, bound_dt)
        hi_v = self._coerce_to_dtype(hi_raw, bound_dt)
        step_v = self._coerce_to_dtype(step_raw, bound_dt)
        bound_ty = _mlir_elem_type(bound_dt)

        assigned = _collect_assigned_names(node.body)
        carried_vars = [
            name
            for name in assigned
            if name in self.env and name != loop_var and _is_carriable(self.env[name])
        ]
        carried_specs = self._prepare_carried_specs(carried_vars, res_prefix="loop", with_iter_arg=True)

        iv_ssa = self._fresh_ssa("iv")
        if carried_specs:
            res_decl = ", ".join(spec.res_ssa for spec in carried_specs)
            iter_binds = ", ".join(f"{spec.iter_arg_ssa} = {spec.init_mv.ssa_name}" for spec in carried_specs)
            res_types = ", ".join(spec.init_mv.mlir_type for spec in carried_specs)
            self._emit(
                f"{res_decl} = scf.for {iv_ssa} = {lo_v.ssa_name} to {hi_v.ssa_name} "
                f"step {step_v.ssa_name} iter_args({iter_binds}) -> ({res_types}) : {bound_ty} {{"
            )
        else:
            self._emit(
                f"scf.for {iv_ssa} = {lo_v.ssa_name} to {hi_v.ssa_name} "
                f"step {step_v.ssa_name} : {bound_ty} {{"
            )

        saved_env = dict(self.env)
        self._indent += 1
        self.env = dict(saved_env)
        self.env[loop_var] = MLIRVal(iv_ssa, bound_ty, bound_dt, ())
        self._bind_carried_specs(carried_specs, use_iter_arg=True)

        self._lower_stmt_list(node.body, in_loop=True, allow_branch_return=False)
        self._emit_carried_yield(carried_specs, "`for` loop")

        self._indent -= 1
        self._emit("}")

        self.env = saved_env
        self._bind_carried_specs(carried_specs)

    # --- Expression visitors ---

    def _eval(self, node: ast.AST) -> Any:
        return self.visit(node)

    def visit_Constant(self, node: ast.Constant) -> Any:
        return node.value

    def visit_Name(self, node: ast.Name) -> Any:
        if node.id in self.env:
            return self.env[node.id]
        if node.id in ("True", "False", "None"):
            return {"True": True, "False": False, "None": None}[node.id]
        raise NameError(f"Undefined symbol in M1Triton kernel: {node.id!r}")

    def visit_Tuple(self, node: ast.Tuple) -> tuple[Any, ...]:
        return tuple(self._eval(elt) for elt in node.elts)

    def visit_List(self, node: ast.List) -> list[Any]:
        return [self._eval(elt) for elt in node.elts]

    def visit_Attribute(self, node: ast.Attribute) -> Any:
        owner = self._eval(node.value)
        if isinstance(owner, PtrVal):
            if node.attr == "shape":
                return owner.shape
            if node.attr == "dtype":
                return owner.elem_dtype
            raise AttributeError(f"Unsupported attribute {node.attr!r} on pointer value")
        if isinstance(owner, MLIRVal):
            if node.attr == "shape":
                return owner.shape
            if node.attr == "dtype":
                return owner.elem_dtype
            if node.attr == "T":
                if len(owner.shape) != 2:
                    raise ValueError(f"`.T` requires a 2D tile, got shape {owner.shape}")
                return self._emit_permute(owner, (1, 0))
            raise AttributeError(f"Unsupported attribute {node.attr!r} on SSA tensor value")
        return getattr(owner, node.attr)

    def _emit_permute(self, val: MLIRVal, dims: Sequence[int]) -> MLIRVal:
        perm = tuple(int(d) for d in dims)
        new_shape = tuple(val.shape[d] for d in perm)
        dst_ty = _mlir_type(val.elem_dtype, new_shape)
        dims_str = ", ".join(str(d) for d in perm)
        ssa = self._fresh_ssa()
        self._emit(
            f'{ssa} = "tenon_hl.permute"({val.ssa_name}) {{dims = array<i64: {dims_str}>}} : ({val.mlir_type}) -> {dst_ty}'
        )
        return MLIRVal(ssa, dst_ty, val.elem_dtype, new_shape, val.structure)

    def visit_UnaryOp(self, node: ast.UnaryOp) -> Any:
        operand = self._eval(node.operand)
        if not _is_runtime_val(operand):
            u = _unwrap_const(operand)
            if isinstance(node.op, ast.USub):
                return -u
            if isinstance(node.op, ast.UAdd):
                return +u
            if isinstance(node.op, ast.Invert):
                return ~u
            if isinstance(node.op, ast.Not):
                return not u
            raise NotImplementedError(f"Unsupported unary operator: {type(node.op).__name__}")

        val = self._materialize_val(operand)
        if isinstance(node.op, ast.UAdd):
            return val
        if isinstance(node.op, ast.USub):
            if val.is_float:
                ssa = self._fresh_ssa()
                self._emit(f"{ssa} = arith.negf {val.ssa_name} : {val.mlir_type}")
                return MLIRVal(ssa, val.mlir_type, val.elem_dtype, val.shape)
            zero = self._splat_const(0, val.elem_dtype, val.shape)
            ssa = self._fresh_ssa()
            self._emit(f"{ssa} = arith.subi {zero.ssa_name}, {val.ssa_name} : {val.mlir_type}")
            return MLIRVal(ssa, val.mlir_type, val.elem_dtype, val.shape)
        if isinstance(node.op, ast.Invert):
            if val.is_bool:
                ones = self._splat_const(True, tl.bool_, val.shape)
            elif val.is_int:
                ones = self._splat_const(-1, val.elem_dtype, val.shape)
            else:
                raise TypeError(f"Bitwise invert not supported on dtype {val.elem_dtype}")
            ssa = self._fresh_ssa()
            self._emit(f"{ssa} = arith.xori {val.ssa_name}, {ones.ssa_name} : {val.mlir_type}")
            return MLIRVal(ssa, val.mlir_type, val.elem_dtype, val.shape)
        if isinstance(node.op, ast.Not):
            bval = self._ensure_bool(val)
            ones = self._splat_const(True, tl.bool_, bval.shape)
            ssa = self._fresh_ssa()
            self._emit(f"{ssa} = arith.xori {bval.ssa_name}, {ones.ssa_name} : {bval.mlir_type}")
            return MLIRVal(ssa, bval.mlir_type, tl.bool_, bval.shape)
        raise NotImplementedError(f"Unsupported SSA unary operator: {type(node.op).__name__}")

    def visit_BinOp(self, node: ast.BinOp) -> Any:
        lhs = self._eval(node.left)
        rhs = self._eval(node.right)
        return self._apply_binop(node.op, lhs, rhs)

    def visit_BoolOp(self, node: ast.BoolOp) -> Any:
        if not isinstance(node.op, (ast.And, ast.Or)):
            raise NotImplementedError(f"Unsupported boolean op: {type(node.op).__name__}")
        is_or = isinstance(node.op, ast.Or)
        mlir_op = "arith.ori" if is_or else "arith.andi"
        acc: Any = None
        for idx, v_node in enumerate(node.values):
            cur = self._eval(v_node)
            if idx == 0:
                acc = cur
                if not _is_runtime_val(acc) and (bool(_unwrap_const(acc)) == is_or):
                    return acc
            elif not _is_runtime_val(acc) and not _is_runtime_val(cur):
                u_acc, u_cur = _unwrap_const(acc), _unwrap_const(cur)
                acc = (u_acc or u_cur) if is_or else (u_acc and u_cur)
                if bool(acc) == is_or:
                    return acc
            else:
                lhs_b, rhs_b, _ = self._align_binary_operands(self._ensure_bool(acc), self._ensure_bool(cur))
                ssa = self._fresh_ssa()
                self._emit(f"{ssa} = {mlir_op} {lhs_b.ssa_name}, {rhs_b.ssa_name} : {lhs_b.mlir_type}")
                acc = MLIRVal(ssa, lhs_b.mlir_type, tl.bool_, lhs_b.shape)
        return acc

    def visit_Compare(self, node: ast.Compare) -> Any:
        int_signed_pred = {
            ast.Eq: "eq",
            ast.NotEq: "ne",
            ast.Lt: "slt",
            ast.LtE: "sle",
            ast.Gt: "sgt",
            ast.GtE: "sge",
        }
        int_unsigned_pred = {
            ast.Eq: "eq",
            ast.NotEq: "ne",
            ast.Lt: "ult",
            ast.LtE: "ule",
            ast.Gt: "ugt",
            ast.GtE: "uge",
        }
        float_pred = {
            ast.Eq: "oeq",
            ast.NotEq: "une",
            ast.Lt: "olt",
            ast.LtE: "ole",
            ast.Gt: "ogt",
            ast.GtE: "oge",
        }

        left = self._eval(node.left)
        acc: Any = None
        for op_node, comp_node in zip(node.ops, node.comparators):
            right = self._eval(comp_node)
            if not _is_runtime_val(left) and not _is_runtime_val(right):
                py_fn = _PY_CMPOPS.get(type(op_node))
                if py_fn is None:
                    raise NotImplementedError(f"Unsupported comparison: {type(op_node).__name__}")
                part: Any = py_fn(_unwrap_const(left), _unwrap_const(right))
            else:
                lhs_v, rhs_v, dt = self._align_binary_operands(left, right)
                out_ty = _mlir_type(tl.bool_, lhs_v.shape)
                ssa = self._fresh_ssa()
                if dt.is_floating:
                    pred = float_pred.get(type(op_node))
                    if pred is None:
                        raise NotImplementedError(f"Unsupported float comparison: {type(op_node).__name__}")
                    self._emit(f"{ssa} = arith.cmpf {pred}, {lhs_v.ssa_name}, {rhs_v.ssa_name} : {lhs_v.mlir_type}")
                else:
                    pred_map = int_unsigned_pred if (dt == tl.uint32 or dt.is_bool) else int_signed_pred
                    pred = pred_map.get(type(op_node))
                    if pred is None:
                        raise NotImplementedError(f"Unsupported integer comparison: {type(op_node).__name__}")
                    self._emit(f"{ssa} = arith.cmpi {pred}, {lhs_v.ssa_name}, {rhs_v.ssa_name} : {lhs_v.mlir_type}")
                part = MLIRVal(ssa, out_ty, tl.bool_, lhs_v.shape)

            if acc is None:
                acc = part
            elif not _is_runtime_val(acc) and not _is_runtime_val(part):
                acc = bool(acc) and bool(part)
            else:
                a_b = self._ensure_bool(acc)
                p_b = self._ensure_bool(part)
                a_b, p_b, _ = self._align_binary_operands(a_b, p_b)
                ssa = self._fresh_ssa()
                self._emit(f"{ssa} = arith.andi {a_b.ssa_name}, {p_b.ssa_name} : {a_b.mlir_type}")
                acc = MLIRVal(ssa, a_b.mlir_type, tl.bool_, a_b.shape)
            left = right
        return acc

    def visit_IfExp(self, node: ast.IfExp) -> Any:
        cond = self._eval(node.test)
        if not _is_runtime_val(cond):
            return self._eval(node.body) if bool(_unwrap_const(cond)) else self._eval(node.orelse)
        t_val = self._eval(node.body)
        f_val = self._eval(node.orelse)
        return self._lower_select(cond, t_val, f_val)

    def visit_Subscript(self, node: ast.Subscript) -> Any:
        base = self._eval(node.value)
        if not _is_runtime_val(base):
            idx = self._eval_slice_or_expr(node.slice)
            return base[idx]

        slice_node = node.slice
        elts = list(slice_node.elts) if isinstance(slice_node, ast.Tuple) else [slice_node]

        def _apply_expand_slice(val: MLIRVal) -> MLIRVal:
            cur = val
            out_axis = 0
            for elt in elts:
                if isinstance(elt, ast.Slice):
                    if elt.lower is None and elt.upper is None and elt.step is None:
                        out_axis += 1
                    else:
                        raise NotImplementedError(
                            f"Only `:` and `None` expand_dims indexing are supported, got {ast.dump(elt)}"
                        )
                elif isinstance(elt, ast.Constant) and elt.value is None:
                    cur = self._emit_expand_dims(cur, out_axis)
                    out_axis += 1
                else:
                    ev = _unwrap_const(self._eval(elt))
                    if ev is None:
                        cur = self._emit_expand_dims(cur, out_axis)
                        out_axis += 1
                    else:
                        raise NotImplementedError(
                            f"Only `:` and `None` expand_dims indexing are supported, got {ast.dump(elt)}"
                        )
            return cur

        if isinstance(base, PtrVal):
            cur_off = _apply_expand_slice(self._materialize_ptr_offset(base))
            return PtrVal(
                base.base_ssa,
                base.base_memref_type,
                base.elem_dtype,
                cur_off,
                base.base_param_idx,
                base.structure,
            )

        return _apply_expand_slice(base)

    def _eval_slice_or_expr(self, node: ast.AST) -> Any:
        if isinstance(node, ast.Slice):
            lo = self._eval(node.lower) if node.lower is not None else None
            hi = self._eval(node.upper) if node.upper is not None else None
            step = self._eval(node.step) if node.step is not None else None
            return slice(lo, hi, step)
        return self._eval(node)

    # --- Call dispatch (`tl.*`, `tlx.*`, SSA methods, Python builtins) ---

    def _eval_call_args(self, call_node: ast.Call) -> tuple[list[Any], dict[str, Any]]:
        args = [self._eval(a) for a in call_node.args]
        kwargs = {kw.arg: self._eval(kw.value) for kw in call_node.keywords if kw.arg is not None}
        return args, kwargs

    def _resolve_callable(self, func_node: ast.AST) -> tuple[str, str, Any] | None:
        if isinstance(func_node, ast.Attribute):
            owner = self._eval(func_node.value)
            if isinstance(owner, (MLIRVal, PtrVal)):
                return ("ssa_method", func_node.attr, owner)
            mod_name = getattr(owner, "__name__", "")
            if owner is tl or owner is tl.math or mod_name in (
                "m1triton.language",
                "m1triton.language.math",
                "triton.language",
                "triton.language.math",
            ):
                return ("tl", func_node.attr, owner)
            if owner is tlx or mod_name == "m1triton.tlx":
                return ("tlx", func_node.attr, owner)
            if mod_name in ("m1triton", "m1triton.triton_compat", "triton") and func_node.attr == "cdiv":
                return ("tl", "cdiv", owner)
            return ("py_attr", func_node.attr, owner)

        if isinstance(func_node, ast.Name):
            if func_node.id in ("range", "min", "max", "abs", "int", "float", "bool", "len", "tuple", "list"):
                if func_node.id not in self.env:
                    return ("builtin", func_node.id, None)
            if func_node.id in self.env:
                obj = self.env[func_node.id]
                obj_mod = getattr(obj, "__module__", "")
                if obj_mod in ("m1triton.language", "m1triton.language.math", "triton.language", "triton.language.math"):
                    return ("tl", getattr(obj, "__name__", func_node.id), obj)
                if obj_mod == "m1triton.tlx":
                    return ("tlx", getattr(obj, "__name__", func_node.id), obj)
        return None

    def visit_Call(self, node: ast.Call) -> Any:
        resolved = self._resolve_callable(node.func)
        args, kwargs = self._eval_call_args(node)

        if resolved is not None:
            ns, name, owner = resolved
            if ns == "ssa_method":
                return self._lower_ssa_method(owner, name, args, kwargs)
            if ns == "tl":
                return self._lower_tl_call(name, args, kwargs)
            if ns == "tlx":
                return self._lower_tlx_call(name, args, kwargs)
            if ns == "builtin":
                return self._lower_builtin_call(name, args, kwargs)
            if ns == "py_attr":
                fn_obj = getattr(owner, name)
                if any(_is_runtime_val(a) for a in args) or any(_is_runtime_val(v) for v in kwargs.values()):
                    raise NotImplementedError(f"Unsupported runtime call on SSA value: {fn_obj!r}")
                return fn_obj(*args, **kwargs)

        fn_obj = self._eval(node.func)
        if any(_is_runtime_val(a) for a in args) or any(_is_runtime_val(v) for v in kwargs.values()):
            raise NotImplementedError(f"Unsupported runtime call on SSA value: {fn_obj!r}")
        return fn_obj(*args, **kwargs)

    def _lower_ssa_method(self, owner: MLIRVal | PtrVal, name: str, args: list[Any], kwargs: dict[str, Any]) -> Any:
        if name == "to":
            dt = _unwrap_const(args[0] if args else kwargs["dtype"])
            if not isinstance(dt, tl.dtype):
                raise TypeError(f"Unsupported `.to(...)` target dtype: {dt!r}")
            if isinstance(owner, PtrVal):
                raise TypeError("Cannot cast pointer expression with `.to()`")
            return self._coerce_to_dtype(owner, dt)
        if name in ("reshape", "view", "trans", "broadcast_to", "expand_dims", "split"):
            return self._lower_tl_call(name, [owner, *args], kwargs)
        if name in ("sum", "max", "min", "argmax", "argmin", "cumsum", "cumprod"):
            if isinstance(owner, PtrVal):
                raise TypeError(f"Cannot invoke `.{name}()` on pointer expression")
            return self._lower_tl_call(name, [owner, *args], kwargs)
        raise AttributeError(f"Unsupported method `.{name}()` on SSA value")

    def _lower_builtin_call(self, name: str, args: list[Any], kwargs: dict[str, Any]) -> Any:
        has_ssa = any(_is_runtime_val(a) for a in args)
        if not has_ssa:
            builtins_map = {
                "min": min,
                "max": max,
                "abs": abs,
                "int": int,
                "float": float,
                "bool": bool,
                "len": len,
                "tuple": tuple,
                "list": list,
                "range": range,
            }
            return builtins_map[name](*args, **kwargs)
        if name == "min" and len(args) == 2:
            return self._emit_minmax(False, args[0], args[1])
        if name == "max" and len(args) == 2:
            return self._emit_minmax(True, args[0], args[1])
        if name == "abs" and len(args) == 1:
            return self._lower_tl_unary("abs", args[0])
        if name == "float" and len(args) == 1:
            return self._coerce_to_dtype(args[0], tl.float32)
        if name == "int" and len(args) == 1:
            return self._coerce_to_dtype(args[0], tl.int32)
        if name == "bool" and len(args) == 1:
            return self._ensure_bool(args[0])
        raise NotImplementedError(f"Unsupported builtin `{name}` on SSA arguments")

    def _lower_select(self, cond: Any, true_val: Any, false_val: Any) -> Any:
        cond_v = self._ensure_bool(cond)
        if isinstance(true_val, PtrVal) or isinstance(false_val, PtrVal):
            if not (isinstance(true_val, PtrVal) and isinstance(false_val, PtrVal)):
                raise TypeError("tl.where cannot mix pointer and non-pointer branches")
            if true_val.base_ssa != false_val.base_ssa:
                raise TypeError("tl.where on pointers requires matching base memref")
            t_off = self._materialize_ptr_offset(true_val)
            f_off = self._materialize_ptr_offset(false_val)
            sel_off = self._lower_select(cond_v, t_off, f_off)
            return PtrVal(
                true_val.base_ssa,
                true_val.base_memref_type,
                true_val.elem_dtype,
                sel_off,
                true_val.base_param_idx,
                true_val.structure,
            )

        t_v, f_v, dt = self._align_binary_operands(true_val, false_val)
        target_shape = _broadcast_shapes(cond_v.shape, t_v.shape)
        if target_shape:
            cond_v = self._broadcast_to_shape(cond_v, target_shape)
            t_v = self._broadcast_to_shape(t_v, target_shape)
            f_v = self._broadcast_to_shape(f_v, target_shape)

        ssa = self._fresh_ssa()
        if target_shape:
            self._emit(f"{ssa} = arith.select {cond_v.ssa_name}, {t_v.ssa_name}, {f_v.ssa_name} : {cond_v.mlir_type}, {t_v.mlir_type}")
        else:
            self._emit(f"{ssa} = arith.select {cond_v.ssa_name}, {t_v.ssa_name}, {f_v.ssa_name} : {t_v.mlir_type}")
        return MLIRVal(ssa, t_v.mlir_type, dt, target_shape)

    def _lower_tl_unary(self, name: str, raw_x: Any) -> MLIRVal:
        x_v = self._materialize_val(raw_x)
        if name in _FLOAT_ONLY_UNARY_OPS and not x_v.is_float:
            x_v = self._coerce_to_dtype(x_v, tl.float32)

        if name == "sigmoid":
            neg_ssa = self._fresh_ssa()
            self._emit(f"{neg_ssa} = arith.negf {x_v.ssa_name} : {x_v.mlir_type}")
            exp_ssa = self._fresh_ssa()
            self._emit(f"{exp_ssa} = math.exp {neg_ssa} : {x_v.mlir_type}")
            one_v = self._splat_const(1.0, x_v.elem_dtype, x_v.shape)
            den_ssa = self._fresh_ssa()
            self._emit(f"{den_ssa} = arith.addf {one_v.ssa_name}, {exp_ssa} : {x_v.mlir_type}")
            out_ssa = self._fresh_ssa()
            self._emit(f"{out_ssa} = arith.divf {one_v.ssa_name}, {den_ssa} : {x_v.mlir_type}")
            return MLIRVal(out_ssa, x_v.mlir_type, x_v.elem_dtype, x_v.shape)

        if name == "abs":
            if x_v.is_float:
                op = "math.absf"
            elif x_v.is_int and not x_v.is_unsigned:
                op = "math.absi"
            else:
                return x_v
        else:
            op = f"math.{name}"

        ssa = self._fresh_ssa()
        self._emit(f"{ssa} = {op} {x_v.ssa_name} : {x_v.mlir_type}")
        return MLIRVal(ssa, x_v.mlir_type, x_v.elem_dtype, x_v.shape)

    def _lower_tl_reduce(self, name: str, args: list[Any], kwargs: dict[str, Any]) -> Any:
        x = args[0] if len(args) > 0 else kwargs["input"]
        axis = _unwrap_const(args[1] if len(args) > 1 else kwargs.get("axis"))
        keep_dims = bool(
            _unwrap_const(args[2] if len(args) > 2 else kwargs.get("keep_dims", kwargs.get("keepdims", False)))
        )
        return_indices = bool(_unwrap_const(args[3] if len(args) > 3 else kwargs.get("return_indices", False)))

        x_v = self._materialize_val(x)
        rank = len(x_v.shape)
        if rank == 0:
            raise ValueError(f"tl.{name} cannot reduce a 0-D scalar")

        if axis is None:
            if rank == 1:
                axes = [0]
            elif name in ("sum", "max", "min") and not return_indices:
                axes = list(range(rank - 1, -1, -1))
            else:
                raise ValueError(f"tl.{name} requires an explicit axis for tiles of rank {rank}")
        else:
            ax = int(axis)
            if ax < 0:
                ax += rank
            if ax < 0 or ax >= rank:
                raise ValueError(f"tl.{name} axis {axis} out of range for tile rank {rank}")
            axes = [ax]

        def _reduced_shape(shape: tuple[int, ...], ax: int) -> tuple[int, ...]:
            if keep_dims:
                return shape[:ax] + (1,) + shape[ax + 1:]
            return shape[:ax] + shape[ax + 1:]

        def _emit_single(cur_v: MLIRVal, kind: str, ax: int, out_dt: tl.dtype) -> MLIRVal:
            out_shape = _reduced_shape(cur_v.shape, ax)
            out_ty = _mlir_type(out_dt, out_shape)
            ssa = self._fresh_ssa()
            self._emit(
                f"{ssa} = tenon_hl.reduce({cur_v.ssa_name}) "
                f"{{kind = {_mlir_str(kind)}, axis = {ax} : i64, keep_dims = {_mlir_bool(keep_dims)}}} "
                f": ({cur_v.mlir_type}) -> {out_ty}"
            )
            return MLIRVal(ssa, out_ty, out_dt, out_shape)

        cur = self._coerce_to_dtype(x_v, tl.int32) if (name == "sum" and x_v.is_bool) else x_v
        for ax in axes:
            if return_indices and name in ("max", "min"):
                val_res = _emit_single(cur, name, ax, cur.elem_dtype)
                idx_kind = "argmax" if name == "max" else "argmin"
                idx_res = _emit_single(cur, idx_kind, ax, tl.int32)
                return (val_res, idx_res)
            out_dt = tl.int32 if name in ("argmax", "argmin") else cur.elem_dtype
            cur = _emit_single(cur, name, ax, out_dt)
        return cur

    def _lower_tl_dot(self, args: list[Any], kwargs: dict[str, Any]) -> MLIRVal:
        lhs = args[0] if len(args) > 0 else kwargs["input"]
        rhs = args[1] if len(args) > 1 else kwargs["other"]
        acc = args[2] if len(args) > 2 else kwargs.get("acc")
        allow_tf32 = bool(_unwrap_const(kwargs.get("allow_tf32", False)))
        out_dtype = _unwrap_const(kwargs.get("out_dtype", tl.float32))
        trans_a = bool(_unwrap_const(kwargs.get("trans_a", kwargs.get("transpose_a", False))))
        trans_b = bool(_unwrap_const(kwargs.get("trans_b", kwargs.get("transpose_b", False))))

        lhs_v = self._materialize_val(lhs)
        rhs_v = self._materialize_val(rhs)
        if len(lhs_v.shape) != 2 or len(rhs_v.shape) != 2:
            raise ValueError(f"tl.dot requires 2D tiles, got {lhs_v.shape} and {rhs_v.shape}")

        m = lhs_v.shape[1] if trans_a else lhs_v.shape[0]
        k_a = lhs_v.shape[0] if trans_a else lhs_v.shape[1]
        k_b = rhs_v.shape[1] if trans_b else rhs_v.shape[0]
        n = rhs_v.shape[0] if trans_b else rhs_v.shape[1]
        if k_a != k_b:
            raise ValueError(f"tl.dot contracting dimension mismatch: {k_a} vs {k_b}")

        out_shape = (m, n)
        operands = [lhs_v.ssa_name, rhs_v.ssa_name]
        op_types = [lhs_v.mlir_type, rhs_v.mlir_type]

        if acc is not None:
            acc_v = self._materialize_val(acc)
            if acc_v.shape != out_shape:
                acc_v = self._broadcast_to_shape(acc_v, out_shape)
            res_dt = acc_v.elem_dtype
            operands.append(acc_v.ssa_name)
            op_types.append(acc_v.mlir_type)
        else:
            res_dt = out_dtype if isinstance(out_dtype, tl.dtype) else tl.float32

        attr_parts: list[str] = []
        if allow_tf32:
            attr_parts.append("allow_tf32 = true")
        if trans_a:
            attr_parts.append("transpose_a = true")
        if trans_b:
            attr_parts.append("transpose_b = true")
        if lhs_v.structure is not None and lhs_v.structure.kind != "dense":
            attr_parts.append(f"lhs_structure = {_mlir_str(lhs_v.structure.kind)}")
        if rhs_v.structure is not None and rhs_v.structure.kind != "dense":
            attr_parts.append(f"rhs_structure = {_mlir_str(rhs_v.structure.kind)}")

        attr_str = f" {{{', '.join(attr_parts)}}}" if attr_parts else ""
        res_ty = _mlir_type(res_dt, out_shape)
        ssa = self._fresh_ssa()
        self._emit(
            f"{ssa} = tenon_hl.dot({', '.join(operands)}){attr_str} : ({', '.join(op_types)}) -> {res_ty}"
        )
        return MLIRVal(ssa, res_ty, res_dt, out_shape)

    @staticmethod
    def _parse_shape_arg(
        args: Sequence[Any],
        kwargs: dict[str, Any],
        start_idx: int = 1,
        *,
        variadic: bool = True,
    ) -> tuple[int, ...]:
        if len(args) > start_idx:
            first = _unwrap_const(args[start_idx])
            if not variadic or len(args) == start_idx + 1 or isinstance(first, (tuple, list)):
                if isinstance(first, int):
                    return (int(first),)
                return tuple(int(_unwrap_const(d)) for d in first)
            return tuple(int(_unwrap_const(d)) for d in args[start_idx:])
        raw_kw = _unwrap_const(kwargs["shape"])
        if isinstance(raw_kw, int):
            return (int(raw_kw),)
        return tuple(int(_unwrap_const(d)) for d in raw_kw)

    def _prepare_ptr_write_operands(
        self,
        op_label: str,
        args: list[Any],
        kwargs: dict[str, Any],
        val_kw: str,
    ) -> tuple[PtrVal, MLIRVal, MLIRVal, MLIRVal | None, tuple[int, ...]]:
        ptr = args[0] if len(args) > 0 else kwargs["pointer"]
        value = args[1] if len(args) > 1 else kwargs[val_kw]
        mask = args[2] if len(args) > 2 else kwargs.get("mask")
        if not isinstance(ptr, PtrVal):
            raise TypeError(f"{op_label} pointer argument must be a pointer or tile of pointers")
        self._mark_writable(ptr)
        off_v = self._materialize_ptr_offset(ptr)
        val_v = self._coerce_to_dtype(value, ptr.elem_dtype)
        mask_v = self._ensure_bool(mask) if mask is not None else None

        target_shape = _broadcast_shapes(off_v.shape, val_v.shape)
        if mask_v is not None:
            target_shape = _broadcast_shapes(target_shape, mask_v.shape)
        if target_shape:
            off_v = self._broadcast_to_shape(off_v, target_shape)
            val_v = self._broadcast_to_shape(val_v, target_shape)
            if mask_v is not None:
                mask_v = self._broadcast_to_shape(mask_v, target_shape)
        return ptr, off_v, val_v, mask_v, target_shape

    def _emit_scan_op(
        self,
        x_v: MLIRVal,
        kind: str,
        axis: int,
        *,
        exclusive: bool = False,
        reverse: bool = False,
    ) -> MLIRVal:
        rank = len(x_v.shape)
        if axis < 0:
            axis += rank
        if axis < 0 or axis >= rank:
            raise ValueError(f"scan axis {axis} out of bounds for tile rank {rank}")
        ssa = self._fresh_ssa()
        self._emit(
            f'{ssa} = "tenon_hl.scan"({x_v.ssa_name}) '
            f"{{kind = {_mlir_str(kind)}, axis = {axis} : i64, "
            f"exclusive = {_mlir_bool(exclusive)}, reverse = {_mlir_bool(reverse)}}} "
            f": ({x_v.mlir_type}) -> {x_v.mlir_type}"
        )
        return MLIRVal(ssa, x_v.mlir_type, x_v.elem_dtype, x_v.shape)

    def _emit_reshape_op(self, x_v: MLIRVal, new_shape: tuple[int, ...]) -> MLIRVal:
        if x_v.shape == new_shape:
            return x_v
        dst_ty = _mlir_type(x_v.elem_dtype, new_shape)
        ssa = self._fresh_ssa()
        self._emit(f'{ssa} = "tenon_hl.reshape"({x_v.ssa_name}) : ({x_v.mlir_type}) -> {dst_ty}')
        return MLIRVal(ssa, dst_ty, x_v.elem_dtype, new_shape, x_v.structure)

    def _emit_concat_op(self, lhs_v: MLIRVal, rhs_v: MLIRVal, axis: int) -> MLIRVal:
        rank = len(lhs_v.shape)
        if rank == 0 or len(rhs_v.shape) != rank:
            raise ValueError(f"tl.cat requires equal non-zero rank tiles, got {lhs_v.shape} and {rhs_v.shape}")
        if axis < 0:
            axis += rank
        if axis < 0 or axis >= rank:
            raise ValueError(f"tl.cat axis {axis} out of range for rank {rank}")
        for d in range(rank):
            if d != axis and lhs_v.shape[d] != rhs_v.shape[d]:
                raise ValueError(f"tl.cat non-concat dims mismatch at axis {d}: {lhs_v.shape} vs {rhs_v.shape}")
        target_dt = _promote_dtype(lhs_v.elem_dtype, rhs_v.elem_dtype)
        lhs_c = self._coerce_to_dtype(lhs_v, target_dt)
        rhs_c = self._coerce_to_dtype(rhs_v, target_dt)
        out_shape = lhs_c.shape[:axis] + (lhs_c.shape[axis] + rhs_c.shape[axis],) + lhs_c.shape[axis + 1 :]
        out_ty = _mlir_type(target_dt, out_shape)
        ssa = self._fresh_ssa()
        self._emit(
            f'{ssa} = "tenon_hl.concat"({lhs_c.ssa_name}, {rhs_c.ssa_name}) '
            f"{{axis = {axis} : i64}} : ({lhs_c.mlir_type}, {rhs_c.mlir_type}) -> {out_ty}"
        )
        return MLIRVal(ssa, out_ty, target_dt, out_shape)

    def _lower_tl_call(self, name: str, args: list[Any], kwargs: dict[str, Any]) -> Any:
        if name == "program_id":
            axis = int(_unwrap_const(args[0] if args else kwargs["axis"]))
            ssa = self._fresh_ssa("pid")
            self._emit(f"{ssa} = tenon_hl.program_id {{axis = {axis} : i32}} : i32")
            return MLIRVal(ssa, "i32", tl.int32, ())

        if name == "num_programs":
            axis = int(_unwrap_const(args[0] if args else kwargs["axis"]))
            ssa = self._fresh_ssa("nprog")
            self._emit(f"{ssa} = tenon_hl.num_programs {{axis = {axis} : i32}} : i32")
            return MLIRVal(ssa, "i32", tl.int32, ())

        if name == "arange":
            start = int(_unwrap_const(args[0] if len(args) > 0 else kwargs["start"]))
            end = int(_unwrap_const(args[1] if len(args) > 1 else kwargs["end"]))
            if end <= start:
                raise ValueError(f"tl.arange requires end > start, got ({start}, {end})")
            length = end - start
            ty = _mlir_type(tl.int32, (length,))
            ssa = self._fresh_ssa("rng")
            self._emit(f"{ssa} = tenon_hl.arange {{start = {start} : i64, end = {end} : i64}} : {ty}")
            return MLIRVal(ssa, ty, tl.int32, (length,))

        if name == "zeros":
            shape_t = self._parse_shape_arg(args, kwargs, start_idx=0, variadic=False)
            dt = _unwrap_const(args[1] if len(args) > 1 else kwargs.get("dtype", tl.float32))
            if not isinstance(dt, tl.dtype):
                raise TypeError(f"Unsupported tl.zeros dtype: {dt!r}")
            return self._splat_const(0, dt, shape_t)

        if name == "zeros_like":
            ref_v = self._materialize_val(args[0] if args else kwargs["input"])
            return self._splat_const(0, ref_v.elem_dtype, ref_v.shape)

        if name == "full":
            shape_t = self._parse_shape_arg(args, kwargs, start_idx=0, variadic=False)
            fill_v = args[1] if len(args) > 1 else kwargs["value"]
            dt = _unwrap_const(args[2] if len(args) > 2 else kwargs.get("dtype"))
            if dt is not None:
                if not isinstance(dt, tl.dtype):
                    raise TypeError(f"Unsupported tl.full dtype: {dt!r}")
                c_val = self._coerce_to_dtype(fill_v, dt)
            else:
                c_val = self._materialize_val(fill_v)
            return self._broadcast_to_shape(c_val, shape_t)

        if name == "full_like":
            ref_v = self._materialize_val(args[0] if len(args) > 0 else kwargs["input"])
            fill_v = args[1] if len(args) > 1 else kwargs["value"]
            dt = _unwrap_const(args[2] if len(args) > 2 else kwargs.get("dtype"))
            target_dt = dt if isinstance(dt, tl.dtype) else ref_v.elem_dtype
            c_val = self._coerce_to_dtype(fill_v, target_dt)
            return self._broadcast_to_shape(c_val, ref_v.shape)

        if name == "load":
            ptr = args[0] if len(args) > 0 else kwargs["pointer"]
            mask = args[1] if len(args) > 1 else kwargs.get("mask")
            other = args[2] if len(args) > 2 else kwargs.get("other")
            volatile = bool(_unwrap_const(kwargs.get("volatile", False)))

            if not isinstance(ptr, PtrVal):
                raise TypeError("tl.load pointer argument must be a pointer or tile of pointers")
            off_v = self._materialize_ptr_offset(ptr)
            pointee_dt = ptr.elem_dtype
            mask_v = self._ensure_bool(mask) if mask is not None else None
            other_v = self._coerce_to_dtype(other, pointee_dt) if other is not None else None

            target_shape = off_v.shape
            if mask_v is not None:
                target_shape = _broadcast_shapes(target_shape, mask_v.shape)
            if other_v is not None:
                target_shape = _broadcast_shapes(target_shape, other_v.shape)

            if target_shape:
                off_v = self._broadcast_to_shape(off_v, target_shape)
                if mask_v is not None:
                    mask_v = self._broadcast_to_shape(mask_v, target_shape)
                if other_v is not None:
                    other_v = self._broadcast_to_shape(other_v, target_shape)

            parts = [f"{ptr.base_ssa}[{off_v.ssa_name}]"]
            op_types = [ptr.base_memref_type, off_v.mlir_type]

            if mask_v is not None:
                parts.append(f"mask {mask_v.ssa_name}")
                op_types.append(mask_v.mlir_type)

            if other_v is not None:
                parts.append(f"other {other_v.ssa_name}")
                op_types.append(other_v.mlir_type)

            attr_str = " {volatile = true}" if volatile else ""
            res_ty = _mlir_type(pointee_dt, target_shape)
            ssa = self._fresh_ssa()
            self._emit(f"{ssa} = tenon_hl.load {' '.join(parts)}{attr_str} : ({', '.join(op_types)}) -> {res_ty}")
            return MLIRVal(ssa, res_ty, pointee_dt, target_shape, ptr.structure)

        if name == "store":
            ptr, off_v, val_v, mask_v, _ = self._prepare_ptr_write_operands("tl.store", args, kwargs, "value")
            op_types = [val_v.mlir_type, ptr.base_memref_type, off_v.mlir_type]
            mask_part = ""
            if mask_v is not None:
                mask_part = f" mask {mask_v.ssa_name}"
                op_types.append(mask_v.mlir_type)
            self._emit(
                f"tenon_hl.store {val_v.ssa_name}, {ptr.base_ssa}[{off_v.ssa_name}]{mask_part} "
                f": {', '.join(op_types)}"
            )
            return None

        if name == "atomic_add":
            ptr, off_v, val_v, mask_v, target_shape = self._prepare_ptr_write_operands(
                "tl.atomic_add", args, kwargs, "val"
            )
            op_types = [ptr.base_memref_type, off_v.mlir_type, val_v.mlir_type]
            mask_part = ""
            if mask_v is not None:
                mask_part = f" mask {mask_v.ssa_name}"
                op_types.append(mask_v.mlir_type)
            ssa = self._fresh_ssa()
            self._emit(
                f"{ssa} = tenon_hl.atomic_add {ptr.base_ssa}[{off_v.ssa_name}], {val_v.ssa_name}{mask_part} "
                f": ({', '.join(op_types)}) -> {val_v.mlir_type}"
            )
            return MLIRVal(ssa, val_v.mlir_type, ptr.elem_dtype, target_shape)

        if name == "dot":
            return self._lower_tl_dot(args, kwargs)

        if name in ("sum", "max", "min", "argmax", "argmin"):
            return self._lower_tl_reduce(name, args, kwargs)

        if name in ("cumsum", "cumprod"):
            x_v = self._materialize_val(args[0] if len(args) > 0 else kwargs["input"])
            axis = int(_unwrap_const(args[1] if len(args) > 1 else kwargs.get("axis", 0)))
            reverse = bool(_unwrap_const(args[2] if len(args) > 2 else kwargs.get("reverse", False)))
            return self._emit_scan_op(x_v, name, axis, exclusive=False, reverse=reverse)

        if name == "where":
            cond = args[0] if len(args) > 0 else kwargs["condition"]
            x = args[1] if len(args) > 1 else kwargs["x"]
            y = args[2] if len(args) > 2 else kwargs["y"]
            return self._lower_select(cond, x, y)

        if name == "cast":
            x = args[0] if len(args) > 0 else kwargs["input"]
            dt = _unwrap_const(args[1] if len(args) > 1 else kwargs["dtype"])
            if not isinstance(dt, tl.dtype):
                raise TypeError(f"Unsupported tl.cast dtype: {dt!r}")
            return self._coerce_to_dtype(x, dt)

        if name == "trans":
            x_v = self._materialize_val(args[0] if len(args) > 0 else kwargs["input"])
            if len(args) == 2 and isinstance(_unwrap_const(args[1]), (tuple, list)):
                dims = [int(_unwrap_const(d)) for d in _unwrap_const(args[1])]
            elif len(args) > 1:
                dims = [int(_unwrap_const(d)) for d in args[1:]]
            else:
                dims = list(reversed(range(len(x_v.shape))))
            return self._emit_permute(x_v, dims)

        if name in ("reshape", "view"):
            x_v = self._materialize_val(args[0] if len(args) > 0 else kwargs["input"])
            new_shape = self._parse_shape_arg(args, kwargs, start_idx=1)
            return self._emit_reshape_op(x_v, new_shape)

        if name == "broadcast_to":
            raw_x = args[0] if len(args) > 0 else kwargs["input"]
            new_shape = self._parse_shape_arg(args, kwargs, start_idx=1)
            if isinstance(raw_x, PtrVal):
                off = self._broadcast_to_shape(self._materialize_ptr_offset(raw_x), new_shape)
                return PtrVal(
                    raw_x.base_ssa,
                    raw_x.base_memref_type,
                    raw_x.elem_dtype,
                    off,
                    raw_x.base_param_idx,
                    raw_x.structure,
                )
            return self._broadcast_to_shape(self._materialize_val(raw_x), new_shape)

        if name == "expand_dims":
            raw_x = args[0] if len(args) > 0 else kwargs["input"]
            axis = int(_unwrap_const(args[1] if len(args) > 1 else kwargs["axis"]))
            if isinstance(raw_x, PtrVal):
                off = self._emit_expand_dims(self._materialize_ptr_offset(raw_x), axis)
                return PtrVal(
                    raw_x.base_ssa,
                    raw_x.base_memref_type,
                    raw_x.elem_dtype,
                    off,
                    raw_x.base_param_idx,
                    raw_x.structure,
                )
            return self._emit_expand_dims(self._materialize_val(raw_x), axis)

        if name == "cat":
            lhs_v = self._materialize_val(args[0] if len(args) > 0 else kwargs["input"])
            rhs_v = self._materialize_val(args[1] if len(args) > 1 else kwargs["other"])
            axis = int(_unwrap_const(args[3] if len(args) > 3 else kwargs.get("axis", 0)))
            return self._emit_concat_op(lhs_v, rhs_v, axis)

        if name == "join":
            a_v, b_v, _ = self._align_binary_operands(
                args[0] if len(args) > 0 else kwargs["a"],
                args[1] if len(args) > 1 else kwargs["b"],
            )
            last_ax = len(a_v.shape)
            return self._emit_concat_op(
                self._emit_expand_dims(a_v, last_ax),
                self._emit_expand_dims(b_v, last_ax),
                last_ax,
            )

        if name == "interleave":
            joined = self._lower_tl_call("join", args, kwargs)
            out_shape = joined.shape[:-2] + (joined.shape[-2] * 2,)
            return self._emit_reshape_op(joined, out_shape)

        if name == "split":
            x_v = self._materialize_val(args[0] if len(args) > 0 else kwargs["a"])
            if not x_v.shape or x_v.shape[-1] != 2:
                raise ValueError(f"tl.split requires trailing dimension of size 2, got shape {x_v.shape}")
            rank = len(x_v.shape)
            base_shape = x_v.shape[:-1]
            idx_shape = base_shape + (1,)
            outs: list[MLIRVal] = []
            for lane_i in (0, 1):
                idx_v = self._splat_const(lane_i, tl.int32, idx_shape)
                g_ty = _mlir_type(x_v.elem_dtype, idx_shape)
                g_ssa = self._fresh_ssa()
                self._emit(
                    f'{g_ssa} = "tenon_hl.gather"({x_v.ssa_name}, {idx_v.ssa_name}) '
                    f"{{axis = {rank - 1} : i64}} : ({x_v.mlir_type}, {idx_v.mlir_type}) -> {g_ty}"
                )
                g_val = MLIRVal(g_ssa, g_ty, x_v.elem_dtype, idx_shape)
                if base_shape:
                    outs.append(self._emit_reshape_op(g_val, base_shape))
                else:
                    outs.append(self._lower_tl_reduce("sum", [g_val, 0], {}))
            return (outs[0], outs[1])

        if name == "gather":
            src_v = self._materialize_val(args[0] if len(args) > 0 else kwargs["src"])
            idx_v = self._coerce_to_dtype(args[1] if len(args) > 1 else kwargs["index"], tl.int32)
            axis = int(_unwrap_const(args[2] if len(args) > 2 else kwargs["axis"]))
            if axis < 0:
                axis += len(src_v.shape)
            out_ty = _mlir_type(src_v.elem_dtype, idx_v.shape)
            ssa = self._fresh_ssa()
            self._emit(
                f'{ssa} = "tenon_hl.gather"({src_v.ssa_name}, {idx_v.ssa_name}) '
                f"{{axis = {axis} : i64}} : ({src_v.mlir_type}, {idx_v.mlir_type}) -> {out_ty}"
            )
            return MLIRVal(ssa, out_ty, src_v.elem_dtype, idx_v.shape)

        if name in _FLOAT_ONLY_UNARY_OPS or name == "abs":
            x = args[0] if args else kwargs["x"]
            return self._lower_tl_unary(name, x)

        if name == "maximum":
            x = args[0] if len(args) > 0 else kwargs["x"]
            y = args[1] if len(args) > 1 else kwargs["y"]
            return self._emit_minmax(True, x, y)

        if name == "minimum":
            x = args[0] if len(args) > 0 else kwargs["x"]
            y = args[1] if len(args) > 1 else kwargs["y"]
            return self._emit_minmax(False, x, y)

        if name == "clamp":
            x = args[0] if len(args) > 0 else kwargs["x"]
            lo = args[1] if len(args) > 1 else kwargs["min"]
            hi = args[2] if len(args) > 2 else kwargs["max"]
            return self._emit_minmax(False, self._emit_minmax(True, x, lo), hi)

        if name == "fma":
            x = args[0] if len(args) > 0 else kwargs["x"]
            y = args[1] if len(args) > 1 else kwargs["y"]
            z = args[2] if len(args) > 2 else kwargs["z"]
            x_v, y_v, dt_xy = self._align_binary_operands(x, y, force_float=True)
            xy_z_dt = _promote_dtype(dt_xy, self._materialize_val(z).elem_dtype if isinstance(z, MLIRVal) else dt_xy)
            if not xy_z_dt.is_floating:
                xy_z_dt = tl.float32
            x_v = self._coerce_to_dtype(x_v, xy_z_dt)
            y_v = self._coerce_to_dtype(y_v, xy_z_dt)
            z_v = self._coerce_to_dtype(z, xy_z_dt)
            target_shape = _broadcast_shapes(_broadcast_shapes(x_v.shape, y_v.shape), z_v.shape)
            if target_shape:
                x_v = self._broadcast_to_shape(x_v, target_shape)
                y_v = self._broadcast_to_shape(y_v, target_shape)
                z_v = self._broadcast_to_shape(z_v, target_shape)
            ssa = self._fresh_ssa()
            self._emit(f"{ssa} = math.fma {x_v.ssa_name}, {y_v.ssa_name}, {z_v.ssa_name} : {x_v.mlir_type}")
            return MLIRVal(ssa, x_v.mlir_type, xy_z_dt, target_shape)

        if name == "cdiv":
            x = args[0] if len(args) > 0 else kwargs["x"]
            y = args[1] if len(args) > 1 else kwargs["y"]
            if not _is_runtime_val(x) and not _is_runtime_val(y):
                return (int(_unwrap_const(x)) + int(_unwrap_const(y)) - 1) // int(_unwrap_const(y))
            num = self._apply_binop(ast.Sub(), self._apply_binop(ast.Add(), x, y), 1)
            return self._apply_binop(ast.FloorDiv(), num, y)

        if name in ("multiple_of", "max_contiguous"):
            return args[0] if args else kwargs["input"]

        if name == "static_assert":
            cond = args[0] if args else kwargs["cond"]
            msg = args[1] if len(args) > 1 else kwargs.get("msg", "")
            assert bool(_unwrap_const(cond)), str(_unwrap_const(msg) or "tl.static_assert failed")
            return None

        raise NotImplementedError(f"Unsupported tl.{name} primitive in MLIR AST lowering")

    def _resolve_epilogue_param(self, op_name: str, ref: Any) -> int:
        if isinstance(ref, PtrVal):
            if ref.base_param_idx is None or ref.offset_val is not None:
                raise ValueError(f"tlx.epilogue {op_name} operand must be a direct kernel parameter")
            return ref.base_param_idx
        if isinstance(ref, MLIRVal):
            if ref.ssa_name not in self.param_by_ssa:
                raise ValueError(f"tlx.epilogue {op_name} operand must be a direct kernel parameter")
            return self.param_by_ssa[ref.ssa_name]
        if isinstance(ref, str):
            if ref not in self.param_by_name:
                raise ValueError(f"tlx.epilogue unknown kernel param {ref!r}")
            return self.param_by_name[ref].arg_idx
        if isinstance(ref, bool) or not isinstance(ref, int):
            raise TypeError(f"tlx.epilogue {op_name} operand must be a param ref, name, or index, got {ref!r}")
        aidx = int(ref)
        if not (0 <= aidx < len(self.runtime_params)):
            raise ValueError(
                f"tlx.epilogue {op_name} runtime arg_idx {aidx} out of range [0, {len(self.runtime_params)})"
            )
        return aidx

    def _lower_tlx_call(self, name: str, args: list[Any], kwargs: dict[str, Any]) -> Any:
        if name == "vec_width":
            width = int(_unwrap_const(args[0] if args else kwargs["width"]))
            hint = tlx.VecWidthHint(width=width)
            self._apply_hint(hint)
            return hint

        if name in ("tile_spec", "layout_hint", "persistent_grid"):
            u_args = [_unwrap_const(a) for a in args]
            u_kwargs = {k: _unwrap_const(v) for k, v in kwargs.items()}
            hint = getattr(tlx, name)(*u_args, **u_kwargs)
            self._apply_hint(hint)
            return hint

        if name == "epilogue":
            raw_steps = _unwrap_const(args[0] if args else kwargs["steps"])
            if not raw_steps:
                return None
            step_hints = tlx._normalize_epilogue_steps(
                raw_steps,
                resolve_param=self._resolve_epilogue_param,
                unwrap=_unwrap_const,
            )
            hint = tlx.EpilogueDAGHint(steps=step_hints)
            self._apply_hint(hint)
            return hint

        if name == "fused_tail":
            u_args = [_unwrap_const(a) for a in args]
            u_kwargs = {k: _unwrap_const(v) for k, v in kwargs.items()}
            if not u_args or u_args[0] is None or str(u_args[0]).lower() == "none":
                return None
            hint = tlx.fused_tail(*u_args, **u_kwargs)
            self._apply_hint(hint)
            return hint

        if name == "structure":
            diag_off = int(_unwrap_const(kwargs.get("diagonal_offset", 0)))
            unit_diag = bool(_unwrap_const(kwargs.get("is_unit_diagonal", False)))
            if args and _is_runtime_val(args[0]):
                val = args[0]
                kind = _normalize_structure_kind(str(_unwrap_const(args[1] if len(args) > 1 else kwargs["kind"])))
                sh = tlx.StructureHint(kind=kind, diagonal_offset=diag_off, is_unit_diagonal=unit_diag)
                if isinstance(val, PtrVal):
                    return PtrVal(val.base_ssa, val.base_memref_type, val.elem_dtype, val.offset_val, val.base_param_idx, sh)
                return MLIRVal(val.ssa_name, val.mlir_type, val.elem_dtype, val.shape, sh)
            raw_kind = _unwrap_const(args[0] if args else kwargs["kind"])
            if raw_kind is None:
                return None
            hint = tlx.StructureHint(kind=str(raw_kind), diagonal_offset=diag_off, is_unit_diagonal=unit_diag)
            self._apply_hint(hint)
            return hint

        raise NotImplementedError(f"Unsupported tlx.{name} primitive in MLIR AST lowering")


def lower_function_to_mlir(
    fn: Any,
    param_specs: Sequence[ParamSpec],
    *,
    func_def: ast.FunctionDef | None = None,
    kernel_name: str | None = None,
    fast_math: bool = False,
    hints: Sequence[Any] = (),
    num_warps: int | None = None,
    num_stages: int | None = None,
) -> str:
    """Lower a Python `@m1triton.jit` function with concrete `ParamSpec`s into MLIR 18.1.8 text."""
    if func_def is None:
        func_def, _ = parse_kernel_ast(fn)
    name = kernel_name or fn.__name__
    lowerer = _MLIRASTLowerer(
        fn,
        func_def,
        param_specs,
        name,
        fast_math=fast_math,
        hints=hints,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return lowerer.lower()


__all__ = [
    "MLIRVal",
    "ParamSpec",
    "PtrVal",
    "lower_function_to_mlir",
    "parse_kernel_ast",
]
