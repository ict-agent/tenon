"""Python AST (`@amd_triton.jit`) -> canonical `TenonHL` + standard MLIR lowering for CDNA2/CDNA3."""

from __future__ import annotations

import ast
import hashlib
import inspect
import json
import math
import operator
import textwrap
from dataclasses import dataclass
from typing import Any, Sequence

from . import language as tl
from . import tlx

_PY_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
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
}

_UNARY_MATH_OPS = {
    "exp": "math.exp",
    "exp2": "math.exp2",
    "expm1": "math.expm1",
    "log": "math.log",
    "log2": "math.log2",
    "log1p": "math.log1p",
    "sqrt": "math.sqrt",
    "rsqrt": "math.rsqrt",
    "tanh": "math.tanh",
    "erf": "math.erf",
    "sin": "math.sin",
    "cos": "math.cos",
    "floor": "math.floor",
    "ceil": "math.ceil",
}

_STRUCTURE_PRUNE_KIND_MAP: dict[str, str] = {
    "causal": "causal",
    "triangular_lower": "triangular_lower",
    "lower_triangular": "triangular_lower",
    "tril": "triangular_lower",
    "lower": "triangular_lower",
    "triangular_upper": "triangular_upper",
    "upper_triangular": "triangular_upper",
    "triu": "triangular_upper",
    "upper": "triangular_upper",
    "block_sparse": "block_sparse",
    "sparse": "block_sparse",
    "sliding_window": "block_sparse",
    "window": "block_sparse",
}


class AmdDSLCompilationError(ValueError):
    """Fail-closed compilation error for unsafe AST patterns."""


@dataclass(frozen=True)
class ParamSpec:
    name: str
    is_constexpr: bool
    constexpr_val: Any = None
    is_pointer: bool = False
    dtype: tl.dtype = tl.float32
    alignment: int = 4
    divisibility: int = 1
    const_val: int | None = None
    idx32: bool = False


@dataclass(frozen=True)
class MLIRVal:
    ssa: str
    mlir_type: str
    dtype: tl.dtype
    shape: tuple[int, ...] = ()

    @property
    def is_tensor(self) -> bool:
        return len(self.shape) > 0

    @property
    def is_float(self) -> bool:
        return self.dtype.is_floating


@dataclass(frozen=True)
class PtrVal:
    base_ssa: str
    base_memref_type: str
    elem_dtype: tl.dtype
    offset: MLIRVal | None = None
    arg_idx: int = -1
    param_name: str = ""


def parse_kernel_ast(fn: Any) -> tuple[ast.FunctionDef, str]:
    raw = inspect.getsource(fn)
    src = textwrap.dedent(raw)
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            return node, src
    raise ValueError(f"Cannot find function definition in {fn!r}")


def _mlir_type(dt: tl.dtype, shape: Sequence[int] = ()) -> str:
    if not shape:
        return dt.mlir_type
    return f"tensor<{'x'.join(str(int(d)) for d in shape)}x{dt.mlir_type}>"


def _fmt_f64(val: float) -> str:
    if math.isnan(val) or math.isinf(val):
        return "0.0"
    s = repr(float(val))
    if "." not in s:
        if "e" in s:
            m, e = s.split("e", 1)
            s = f"{m}.0e{e}"
        elif "E" in s:
            m, e = s.split("E", 1)
            s = f"{m}.0E{e}"
        else:
            s += ".0"
    return s


def _mlir_bool(val: bool) -> str:
    return "true" if val else "false"


def _fmt_i64_array(val: Any, ndim: int, default: int) -> str:
    if val is None:
        items = [default] * ndim
    elif isinstance(val, (tuple, list)):
        items = [int(v) for v in val]
        if len(items) == 1 and ndim > 1:
            items = items * ndim
    else:
        items = [int(val)] * ndim
    return f"array<i64: {', '.join(str(x) for x in items[:ndim])}>"


def _normalize_structure_prune_kind(raw_kind: str) -> str | None:
    key = str(raw_kind).strip().lower().replace("-", "_")
    if key in ("", "dense", "none"):
        return None
    return _STRUCTURE_PRUNE_KIND_MAP.get(key)


def _promote_dtype(a: tl.dtype, b: tl.dtype) -> tl.dtype:
    if a == b:
        return a
    if tl.float64 in (a, b):
        return tl.float64
    if a.is_floating or b.is_floating:
        if tl.float32 in (a, b):
            return tl.float32
        if tl.bfloat16 in (a, b):
            return tl.bfloat16
        return tl.float16
    if tl.int64 in (a, b):
        return tl.int64
    if tl.int32 in (a, b):
        return tl.int32
    if tl.uint32 in (a, b):
        return tl.uint32
    return a


def _broadcast_shape(s1: tuple[int, ...], s2: tuple[int, ...]) -> tuple[int, ...]:
    if not s1:
        return s2
    if not s2:
        return s1
    if s1 == s2:
        return s1
    n = max(len(s1), len(s2))
    p1 = (1,) * (n - len(s1)) + s1
    p2 = (1,) * (n - len(s2)) + s2
    out: list[int] = []
    for a, b in zip(p1, p2):
        if a == b:
            out.append(a)
        elif a == 1:
            out.append(b)
        elif b == 1:
            out.append(a)
        else:
            raise ValueError(f"Incompatible shapes {s1} and {s2}")
    return tuple(out)


class _Lowerer:
    def __init__(
        self,
        fn: Any,
        func_def: ast.FunctionDef,
        param_specs: Sequence[ParamSpec],
        kernel_name: str,
        hints: Sequence[Any],
        fast_math: bool,
        num_warps: int | None,
        num_stages: int | None,
        target: str = "gfx942",
        shape_bucket: dict[str, Any] | None = None,
        is_helper: bool = False,
        helper_return_dtype: tl.dtype | None = None,
    ) -> None:
        self.fn = fn
        self.func_def = func_def
        self.param_specs = list(param_specs)
        self.kernel_name = kernel_name
        self.hints = list(hints)
        self.fast_math = bool(fast_math)
        self.num_warps = num_warps
        self.num_stages = num_stages
        self.target = str(target)
        self.shape_bucket = dict(shape_bucket) if shape_bucket else None
        self.is_helper = bool(is_helper)
        self.helper_return_dtype = helper_return_dtype
        self._auto_tile: bool = False
        self._attn_extra: dict[str, str] | None = None
        self._moe_extra: dict[str, str] | None = None
        self._conv_extra: dict[str, str] | None = None
        self._mhc_extra: dict[str, str] | None = None
        self.func_extra_attrs: list[str] = []
        self.helper_funcs: list[str] = []
        self.lines: list[str] = []
        self.indent = 2
        self.ssa_id = 0
        self.env: dict[str, Any] = {}
        self.const_env: dict[str, Any] = {}
        self.globals_map: dict[str, Any] = dict(getattr(fn, "__globals__", {}))
        self.writable_args: set[int] = set()
        self._runtime_params: list[tuple[int, ParamSpec]] = []
        self._emitted_structure_prune: bool = False
        self._emitted_epilogue_fuse: bool = False
        self._top_level_dot_acc: MLIRVal | None = None
        self._dot_ssa_set: set[str] = set()
        self._dot_var_names: set[str] = set()
        self._saw_grouped_swiglu: bool = False
        self._inlining_helper: bool = False
        self._inline_return_val: Any = None
        self._inline_returned: bool = False
        ptr_specs = [p for p in self.param_specs if not p.is_constexpr and p.is_pointer]
        self._func_all_idx32: bool = bool(ptr_specs) and all(p.idx32 for p in ptr_specs)

    def next_ssa(self) -> str:
        s = f"%{self.ssa_id}"
        self.ssa_id += 1
        return s

    def emit(self, line: str) -> None:
        self.lines.append("  " * self.indent + line)

    def _mark_writable(self, val: Any) -> None:
        if isinstance(val, PtrVal) and val.arg_idx >= 0:
            self.writable_args.add(val.arg_idx)

    def _const_val(self, val: int | float | bool, dt: tl.dtype | None = None) -> MLIRVal:
        if isinstance(val, bool) and dt is None:
            s = self.next_ssa()
            self.emit(f"{s} = arith.constant {_mlir_bool(val)} : i1")
            return MLIRVal(s, "i1", tl.bool_)
        if dt is not None and dt.is_bool:
            s = self.next_ssa()
            self.emit(f"{s} = arith.constant {_mlir_bool(bool(val))} : i1")
            return MLIRVal(s, "i1", tl.bool_)
        if isinstance(val, float) or (dt is not None and dt.is_floating):
            d = dt or tl.float32
            s = self.next_ssa()
            self.emit(f"{s} = arith.constant {_fmt_f64(float(val))} : {d.mlir_type}")
            return MLIRVal(s, d.mlir_type, d)
        d = dt or (tl.int32 if -(1 << 31) <= int(val) <= (1 << 31) - 1 else tl.int64)
        s = self.next_ssa()
        self.emit(f"{s} = arith.constant {int(val)} : {d.mlir_type}")
        return MLIRVal(s, d.mlir_type, d)

    def _try_eval_const(self, node: ast.AST) -> tuple[bool, Any]:
        if isinstance(node, ast.Constant):
            return True, node.value
        if isinstance(node, ast.Name):
            if node.id in self.const_env:
                return True, self.const_env[node.id]
            if node.id in self.globals_map:
                gv = self.globals_map[node.id]
                if isinstance(gv, (int, float, bool, str, tuple, type(None))):
                    return True, gv
            return False, None
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd, ast.Not)):
            ok, v = self._try_eval_const(node.operand)
            if not ok:
                return False, None
            if isinstance(node.op, ast.Not):
                return True, not bool(v)
            if isinstance(v, (int, float)):
                return True, (-v if isinstance(node.op, ast.USub) else +v)
            return False, None
        if isinstance(node, ast.BinOp) and type(node.op) in _PY_BINOPS:
            ok1, v1 = self._try_eval_const(node.left)
            ok2, v2 = self._try_eval_const(node.right)
            if ok1 and ok2:
                return True, _PY_BINOPS[type(node.op)](v1, v2)
            return False, None
        if isinstance(node, ast.Compare):
            ok_l, cur = self._try_eval_const(node.left)
            if not ok_l:
                return False, None
            for op, comp in zip(node.ops, node.comparators):
                ok_r, right = self._try_eval_const(comp)
                if not ok_r:
                    return False, None
                if isinstance(op, ast.Is):
                    ok_cmp = cur is right
                elif isinstance(op, ast.IsNot):
                    ok_cmp = cur is not right
                elif isinstance(op, ast.In):
                    ok_cmp = cur in right
                elif isinstance(op, ast.NotIn):
                    ok_cmp = cur not in right
                elif type(op) in _PY_CMPOPS:
                    ok_cmp = bool(_PY_CMPOPS[type(op)](cur, right))
                else:
                    return False, None
                if not ok_cmp:
                    return True, False
                cur = right
            return True, True
        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                last: Any = True
                for vnode in node.values:
                    ok, val = self._try_eval_const(vnode)
                    if not ok:
                        return False, None
                    last = val
                    if not val:
                        return True, val
                return True, last
            if isinstance(node.op, ast.Or):
                last = False
                for vnode in node.values:
                    ok, val = self._try_eval_const(vnode)
                    if not ok:
                        return False, None
                    last = val
                    if val:
                        return True, val
                return True, last
            return False, None
        if isinstance(node, ast.IfExp):
            ok_t, test_v = self._try_eval_const(node.test)
            if not ok_t:
                return False, None
            return self._try_eval_const(node.body if test_v else node.orelse)
        if isinstance(node, (ast.Tuple, ast.List)):
            items = []
            for elt in node.elts:
                ok, v = self._try_eval_const(elt)
                if not ok:
                    return False, None
                items.append(v)
            return True, tuple(items) if isinstance(node, ast.Tuple) else items
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr == "cdiv" and len(node.args) == 2:
                ok1, a = self._try_eval_const(node.args[0])
                ok2, b = self._try_eval_const(node.args[1])
                if ok1 and ok2:
                    return True, (int(a) + int(b) - 1) // int(b)
            if isinstance(node.func, ast.Name) and node.func.id in ("int", "float", "bool", "max", "min", "abs", "len"):
                vals = []
                for a in node.args:
                    ok, v = self._try_eval_const(a)
                    if not ok:
                        return False, None
                    vals.append(v)
                return True, {"int": int, "float": float, "bool": bool, "max": max, "min": min, "abs": abs, "len": len}[node.func.id](*vals)
        return False, None

    def _const_or_raise(self, node: ast.AST, label: str) -> Any:
        ok, v = self._try_eval_const(node)
        if not ok:
            raise ValueError(f"Expected compile-time constant for {label}: {ast.dump(node)}")
        return v

    def _const_kw(self, kw: dict[str, ast.expr], name: str, default: Any) -> Any:
        if name not in kw:
            return default
        ok, val = self._try_eval_const(kw[name])
        if not ok:
            raise ValueError(f"Keyword '{name}' requires compile-time constant")
        return val

    def _cast_val(self, v: MLIRVal, target_dt: tl.dtype) -> MLIRVal:
        if v.dtype == target_dt:
            return v
        dst_ty = _mlir_type(target_dt, v.shape)
        if target_dt.is_bool:
            zero = self._broadcast_val(self._const_val(0.0 if v.is_float else 0, v.dtype), v.shape)
            s = self.next_ssa()
            op = "arith.cmpf one" if v.is_float else "arith.cmpi ne"
            self.emit(f"{s} = {op}, {v.ssa}, {zero.ssa} : {v.mlir_type}")
            return MLIRVal(s, dst_ty, tl.bool_, v.shape)
        s = self.next_ssa()
        if v.dtype.is_floating and target_dt.is_floating:
            op = "arith.extf" if target_dt.itemsize > v.dtype.itemsize else "arith.truncf"
        elif v.dtype.is_bool and target_dt.is_floating:
            op = "arith.uitofp"
        elif not v.dtype.is_floating and target_dt.is_floating:
            op = "arith.uitofp" if v.dtype.is_unsigned else "arith.sitofp"
        elif v.dtype.is_floating and not target_dt.is_floating:
            op = "arith.fptoui" if target_dt.is_unsigned else "arith.fptosi"
        elif v.dtype.is_bool or target_dt.itemsize > v.dtype.itemsize:
            op = "arith.extui" if (v.dtype.is_bool or v.dtype.is_unsigned) else "arith.extsi"
        elif target_dt.itemsize < v.dtype.itemsize:
            op = "arith.trunci"
        else:
            return MLIRVal(v.ssa, dst_ty, target_dt, v.shape)
        self.emit(f"{s} = {op} {v.ssa} : {v.mlir_type} to {dst_ty}")
        return MLIRVal(s, dst_ty, target_dt, v.shape)

    def _broadcast_val(self, v: MLIRVal, target_shape: tuple[int, ...]) -> MLIRVal:
        if v.shape == target_shape or not target_shape:
            return v
        dst_ty = _mlir_type(v.dtype, target_shape)
        s = self.next_ssa()
        if not v.is_tensor:
            self.emit(f"{s} = tenon_hl.splat {v.ssa} : {v.mlir_type} -> {dst_ty}")
        else:
            cur = v
            while len(cur.shape) < len(target_shape):
                new_sh = (1,) + cur.shape
                ety = _mlir_type(cur.dtype, new_sh)
                es = self.next_ssa()
                self.emit(f"{es} = tenon_hl.expand_dims {cur.ssa} {{axis = 0 : i64}} : {cur.mlir_type} -> {ety}")
                cur = MLIRVal(es, ety, cur.dtype, new_sh)
            if cur.shape == target_shape:
                return cur
            self.emit(f"{s} = tenon_hl.broadcast {cur.ssa} : {cur.mlir_type} -> {dst_ty}")
        return MLIRVal(s, dst_ty, v.dtype, target_shape)

    def _as_val(self, x: Any, hint_dt: tl.dtype | None = None) -> MLIRVal:
        if isinstance(x, MLIRVal):
            return x
        if isinstance(x, (int, float, bool)):
            return self._const_val(x, hint_dt)
        raise TypeError(f"Expected MLIRVal or scalar constant, got {type(x)}")

    def _align_binary(self, lhs: Any, rhs: Any) -> tuple[MLIRVal, MLIRVal]:
        if isinstance(lhs, (int, float, bool)):
            lhs = self._const_val(lhs, rhs.dtype if isinstance(rhs, MLIRVal) else None)
        if isinstance(rhs, (int, float, bool)):
            rhs = self._const_val(rhs, lhs.dtype if isinstance(lhs, MLIRVal) else None)
        assert isinstance(lhs, MLIRVal) and isinstance(rhs, MLIRVal)
        dt = _promote_dtype(lhs.dtype, rhs.dtype)
        sh = _broadcast_shape(lhs.shape, rhs.shape)
        return (
            self._broadcast_val(self._cast_val(lhs, dt), sh),
            self._broadcast_val(self._cast_val(rhs, dt), sh),
        )

    def _build_func_attrs(self, constexpr_attrs: list[str]) -> list[str]:
        attrs: list[str] = [
            "tenon.kernel = true",
            'tenon.target = "amd"',
            f"tenon.arch = {json.dumps(self.target)}",
            f"tenon.fast_math = {_mlir_bool(self.fast_math)}",
        ]
        if self._func_all_idx32:
            attrs.append("tenon.idx32 = true")
        if constexpr_attrs:
            attrs.append(f"tenon.constexprs = {{{', '.join(constexpr_attrs)}}}")
        if self._auto_tile:
            attrs.append("tenon.auto_tile = true")
        if self.shape_bucket:
            sb_parts: list[str] = []
            for k, v in sorted(self.shape_bucket.items()):
                if isinstance(v, bool):
                    sb_parts.append(f"{k} = {_mlir_bool(v)}")
                elif isinstance(v, int):
                    sb_parts.append(f"{k} = {v} : i64")
                elif isinstance(v, float):
                    sb_parts.append(f"{k} = {_fmt_f64(v)} : f64")
                elif isinstance(v, str):
                    sb_parts.append(f"{k} = {json.dumps(v)}")
            attrs.append(f"tenon.shape_bucket = {{{', '.join(sb_parts)}}}")
        if self._attn_extra:
            ae_items = ", ".join(f"{k} = {v}" for k, v in self._attn_extra.items())
            attrs.append(f"tenon.attn_extra = {{{ae_items}}}")
        if self._moe_extra:
            me_items = ", ".join(f"{k} = {v}" for k, v in self._moe_extra.items())
            attrs.append(f"tenon.moe_extra = {{{me_items}}}")
        if self._conv_extra:
            ce_items = ", ".join(f"{k} = {v}" for k, v in self._conv_extra.items())
            attrs.append(f"tenon.conv_extra = {{{ce_items}}}")
        if self._mhc_extra:
            mh_items = ", ".join(f"{k} = {v}" for k, v in self._mhc_extra.items())
            attrs.append(f"tenon.mhc_extra = {{{mh_items}}}")
        for extra_attr in self.func_extra_attrs:
            if extra_attr not in attrs:
                attrs.append(extra_attr)

        num_waves = self.num_warps
        num_stages = self.num_stages
        mfma_map: dict[str, str] = {}
        swizzle_mode: str | None = None
        accum_dt: str | None = None
        structure_attr: str | None = None
        epi_steps: list[tlx.EpilogueStepHint] = []
        vec_w: int | None = None

        for h in self.hints:
            if isinstance(h, tlx.AsyncStagesHint):
                if num_stages is None:
                    num_stages = h.stages
            elif isinstance(h, tlx.LdsSwizzleHint):
                swizzle_mode = h.mode
            elif isinstance(h, tlx.AccumDtypeHint):
                accum_dt = h.dtype
            elif isinstance(h, tlx.MfmaLayoutHint):
                mfma_map = {
                    "bm": f"{h.bm} : i64",
                    "bn": f"{h.bn} : i64",
                    "bk": f"{h.bk} : i64",
                    "num_waves": f"{h.num_waves} : i64",
                    "split_k": f"{h.split_k} : i64",
                    "xcd_group_m": f"{h.xcd_group_m} : i64",
                }
                if num_waves is None:
                    num_waves = h.num_waves
            elif isinstance(h, tlx.TileSpecHint):
                mfma_map = {
                    "bm": f"{h.bm} : i64",
                    "bn": f"{h.bn} : i64",
                    "bk": f"{h.bk} : i64",
                    "num_waves": f"{h.num_waves} : i64",
                    "split_k": f"{h.split_k} : i64",
                    "xcd_group_m": f"{h.swizzle_w} : i64",
                }
                if num_waves is None:
                    num_waves = h.num_waves
            elif isinstance(h, tlx.StructureHint):
                structure_attr = (
                    f"{{kind = {json.dumps(h.kind)}, diagonal_offset = {h.diagonal_offset} : i64, "
                    f"is_unit_diagonal = {_mlir_bool(h.is_unit_diagonal)}}}"
                )
            elif isinstance(h, tlx.EpilogueDAGHint):
                epi_steps.extend(h.steps)
            elif isinstance(h, tlx.VecWidthHint):
                vec_w = h.width
        if num_waves is not None:
            attrs.append(f"tenon.num_waves = {int(num_waves)} : i64")
        if num_stages is not None:
            attrs.append(f"tenon.async_stages = {int(num_stages)} : i64")
        if swizzle_mode is not None:
            attrs.append(f"tenon.lds_swizzle = {json.dumps(swizzle_mode)}")
        if accum_dt is not None:
            attrs.append(f"tenon.accum_dtype = {json.dumps(accum_dt)}")
        if mfma_map:
            attrs.append(f"tenon.mfma_layout = {{{', '.join(f'{k} = {v}' for k, v in mfma_map.items())}}}")
        if structure_attr is not None:
            attrs.append(f"tenon.structure = {structure_attr}")
        if epi_steps:
            step_strs = [
                f"{{arg_idx = {st.arg_idx} : i64, op = {json.dumps(st.op)}, param0 = {_fmt_f64(st.param0)} : f64, param1 = {_fmt_f64(st.param1)} : f64}}"
                for st in epi_steps
            ]
            attrs.append(f"tenon.epilogue = [{', '.join(step_strs)}]")
        if vec_w is not None:
            attrs.append(f"tenon.vec_width_hint = {int(vec_w)} : i64")
        return attrs

    def _emit_structure_prune(self, raw_kind: str, diag_offset: int = 0) -> None:
        if self._emitted_structure_prune:
            return
        norm_kind = _normalize_structure_prune_kind(raw_kind)
        if norm_kind is None:
            return
        c0, c1, klo, khi = self.next_ssa(), self.next_ssa(), self.next_ssa(), self.next_ssa()
        self.emit(f"{c0} = arith.constant 0 : index")
        self.emit(f"{c1} = arith.constant 1 : index")
        self.emit(
            f"{klo}, {khi} = tenon_hl.structure_prune({c0}, {c1}) "
            f"{{kind = {json.dumps(norm_kind)}, diag_offset = {int(diag_offset)} : i64, "
            f'mask_source = "input_structure"}} : (index, index) -> (index, index)'
        )
        self._emitted_structure_prune = True

    def _emit_epilogue_fuse(self, steps: Sequence[tlx.EpilogueStepHint]) -> None:
        if self._emitted_epilogue_fuse or not steps:
            return
        dag_ops = [str(st.op).strip().lower().replace("-", "_") for st in steps if str(st.op).strip()]
        if not dag_ops:
            return
        has_bias = any("bias" in op for op in dag_ops)
        if self._top_level_dot_acc is not None and self._top_level_dot_acc.is_tensor:
            acc_v = self._top_level_dot_acc
            req_sram = (int(acc_v.shape[0]) * int(acc_v.shape[1]) * 2) if len(acc_v.shape) == 2 else 256
            if req_sram > 65536:
                req_sram = int(acc_v.shape[-1]) * 4 if has_bias else 0
        else:
            c0f, anc = self.next_ssa(), self.next_ssa()
            self.emit(f"{c0f} = arith.constant 0.0 : f32")
            self.emit(f"{anc} = tenon_hl.splat {c0f} : f32 -> tensor<1xf32>")
            acc_v = MLIRVal(anc, "tensor<1xf32>", tl.float32, (1,))
            req_sram = 256 if has_bias else 0
        dag_str = ", ".join(json.dumps(op) for op in dag_ops)
        out_s = self.next_ssa()
        self.emit(
            f"{out_s} = tenon_hl.epilogue_fuse({acc_v.ssa}) "
            f"{{dag_ops = [{dag_str}], required_sram_bytes = {int(req_sram)} : i64}} "
            f": ({acc_v.mlir_type}) -> {acc_v.mlir_type}"
        )
        self._emitted_epilogue_fuse = True

    def _lower_score_mod_helper(
        self,
        score_mod_fn: Any,
        extra_arg_vals: Sequence[Any],
    ) -> tuple[str, list[str]]:
        """Lower a Python score_mod(score, q_idx, k_idx, hq_idx, b_idx, *extras) function into private MLIR func."""
        sm_def, sm_src = parse_kernel_ast(score_mod_fn)
        sm_hash = hashlib.sha256(sm_src.encode("utf-8")).hexdigest()[:12]
        sm_name = f"tenon_score_mod_{score_mod_fn.__name__}_{sm_hash}"
        sig = inspect.signature(score_mod_fn)
        pnames = list(sig.parameters.keys())
        if len(pnames) < 5:
            raise ValueError(
                f"score_mod '{score_mod_fn.__name__}' must take at least 5 args (score, q_idx, k_idx, hq_idx, b_idx)"
            )
        specs: list[ParamSpec] = [
            ParamSpec(pnames[0], False, dtype=tl.float32),
            ParamSpec(pnames[1], False, dtype=tl.int32),
            ParamSpec(pnames[2], False, dtype=tl.int32),
            ParamSpec(pnames[3], False, dtype=tl.int32),
            ParamSpec(pnames[4], False, dtype=tl.int32),
        ]
        extra_names: list[str] = []
        for idx, pname in enumerate(pnames[5:]):
            if idx >= len(extra_arg_vals):
                raise ValueError(
                    f"score_mod '{score_mod_fn.__name__}' expects extra arg '{pname}' but only {len(extra_arg_vals)} score_mod_args provided"
                )
            ev = extra_arg_vals[idx]
            if isinstance(ev, PtrVal):
                specs.append(ParamSpec(pname, False, is_pointer=True, dtype=ev.elem_dtype, divisibility=16))
                extra_names.append(ev.param_name or pname)
            elif isinstance(ev, MLIRVal):
                specs.append(ParamSpec(pname, False, is_pointer=False, dtype=ev.dtype, divisibility=1))
                extra_names.append(pname)
            else:
                specs.append(ParamSpec(pname, True, constexpr_val=ev))
        helper = _Lowerer(
            fn=score_mod_fn,
            func_def=sm_def,
            param_specs=specs,
            kernel_name=sm_name,
            hints=(),
            fast_math=self.fast_math,
            num_warps=None,
            num_stages=None,
            target=self.target,
            is_helper=True,
            helper_return_dtype=tl.float32,
        )
        helper_mlir = helper.lower_func_only()
        self.helper_funcs.append(helper_mlir)
        return sm_name, extra_names

    def lower_func_only(self) -> str:
        arg_idx = 0
        for p in self.param_specs:
            if p.is_constexpr:
                self.const_env[p.name] = p.constexpr_val
                continue
            ssa = f"%arg{arg_idx}"
            self._runtime_params.append((arg_idx, p))
            if p.is_pointer:
                mty = f"memref<?x{p.dtype.mlir_type}>"
                self.env[p.name] = PtrVal(ssa, mty, p.dtype, arg_idx=arg_idx, param_name=p.name)
            else:
                self.env[p.name] = MLIRVal(ssa, p.dtype.mlir_type, p.dtype)
            arg_idx += 1

        self._lower_stmts(self.func_def.body)
        if self._inline_return_val is not None:
            ret_v = self._as_val(self._inline_return_val)
            if self.helper_return_dtype is not None and ret_v.dtype != self.helper_return_dtype:
                ret_v = self._cast_val(ret_v, self.helper_return_dtype)
            self.emit(f"return {ret_v.ssa} : {ret_v.mlir_type}")
            ret_sig = f" -> {ret_v.mlir_type}"
        else:
            self.emit("return")
            ret_sig = ""

        arg_parts: list[str] = []
        for idx, p in self._runtime_params:
            ssa = f"%arg{idx}"
            ty = f"memref<?x{p.dtype.mlir_type}>" if p.is_pointer else p.dtype.mlir_type
            arg_parts.append(f"{ssa}: {ty}")
        header = f"  func.func private @{self.kernel_name}({', '.join(arg_parts)}){ret_sig} {{"
        return "\n".join([header] + self.lines + ["  }"])

    def lower(self) -> str:
        constexpr_attrs: list[str] = []
        arg_idx = 0
        for p in self.param_specs:
            if p.is_constexpr:
                val = p.constexpr_val
                if p.name == "AUTO_SCHEDULE" and bool(val):
                    self._auto_tile = True
                    self.const_env[p.name] = val
                elif p.name == "SPLIT_K_ZEROED" and bool(val):
                    self.func_extra_attrs.append("tenon.split_k_zeroed = true")
                    self.const_env[p.name] = val
                elif p.name in ("BM", "BN", "BK", "BLOCK_M", "BLOCK_N", "BLOCK_K") and isinstance(val, int) and val == 0:
                    self._auto_tile = True
                    self.const_env[p.name] = 32 if p.name in ("BK", "BLOCK_K") else 128
                else:
                    self.const_env[p.name] = val
                if isinstance(val, bool):
                    constexpr_attrs.append(f"{p.name} = {_mlir_bool(val)}")
                elif isinstance(val, int):
                    constexpr_attrs.append(f"{p.name} = {val} : i64")
                elif isinstance(val, float):
                    constexpr_attrs.append(f"{p.name} = {_fmt_f64(val)} : f64")
                elif isinstance(val, str):
                    constexpr_attrs.append(f"{p.name} = {json.dumps(val)}")
                continue
            ssa = f"%arg{arg_idx}"
            self._runtime_params.append((arg_idx, p))
            if p.is_pointer:
                mty = f"memref<?x{p.dtype.mlir_type}>"
                self.env[p.name] = PtrVal(ssa, mty, p.dtype, arg_idx=arg_idx, param_name=p.name)
            else:
                self.env[p.name] = MLIRVal(ssa, p.dtype.mlir_type, p.dtype)
            arg_idx += 1

        self._lower_stmts(self.func_def.body)

        if not self._emitted_structure_prune:
            for h in self.hints:
                if isinstance(h, tlx.StructureHint):
                    self._emit_structure_prune(h.kind, h.diagonal_offset)
                    break

        epi_steps: list[tlx.EpilogueStepHint] = []
        for h in self.hints:
            if isinstance(h, tlx.EpilogueDAGHint):
                epi_steps.extend(h.steps)
        if epi_steps:
            self._emit_epilogue_fuse(epi_steps)
        elif self._saw_grouped_swiglu:
            self._emit_epilogue_fuse((tlx.EpilogueStepHint(op="silu"), tlx.EpilogueStepHint(op="mul")))

        self.emit("return")

        arg_parts: list[str] = []
        for idx, p in self._runtime_params:
            ssa = f"%arg{idx}"
            if p.is_pointer:
                mty = f"memref<?x{p.dtype.mlir_type}>"
                a_attrs = [f"tenon.name = {json.dumps(p.name)}", f"tenon.align = {int(p.alignment)} : i64"]
                if p.divisibility > 1:
                    a_attrs.append(f"tenon.divisible_by = {int(p.divisibility)} : i64")
                if p.idx32:
                    a_attrs.append("tenon.idx32 = true")
                if idx in self.writable_args:
                    a_attrs.append("tenon.writable = true")
                arg_parts.append(f"{ssa}: {mty} {{{', '.join(a_attrs)}}}")
            else:
                sty = p.dtype.mlir_type
                a_attrs = [f"tenon.name = {json.dumps(p.name)}", f"tenon.divisible_by = {int(p.divisibility)} : i64"]
                if p.const_val is not None:
                    a_attrs.append(f"tenon.const_val = {int(p.const_val)} : i64")
                arg_parts.append(f"{ssa}: {sty} {{{', '.join(a_attrs)}}}")

        func_attrs = self._build_func_attrs(constexpr_attrs)
        header = [
            f'module attributes {{tenon.target = "amd", tenon.arch = {json.dumps(self.target)}}} {{',
            *self.helper_funcs,
            f"  func.func @{self.kernel_name}({', '.join(arg_parts)}) attributes {{{', '.join(func_attrs)}}} {{",
        ]
        return "\n".join(header + self.lines + ["  }", "}"]) + "\n"

    def _lower_stmts(self, stmts: Sequence[ast.stmt]) -> None:
        for idx, st in enumerate(stmts):
            if self._inline_returned:
                return
            if isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant) and isinstance(st.value.value, str):
                continue
            elif isinstance(st, ast.Pass):
                continue
            elif isinstance(st, ast.Return):
                if st.value is not None and (self.is_helper or self._inlining_helper):
                    self._inline_return_val = self._eval_expr(st.value)
                if self.is_helper or self._inlining_helper:
                    self._inline_returned = True
                    return
                return
            elif (
                not (self.is_helper or self._inlining_helper)
                and isinstance(st, ast.If)
                and not st.orelse
                and len(st.body) >= 1
                and isinstance(st.body[-1], ast.Return)
                and st.body[-1].value is None
                and idx + 1 < len(stmts)
            ):
                ok, cval = self._try_eval_const(st.test)
                if ok:
                    if cval:
                        self._lower_stmts(st.body[:-1])
                        return
                    continue
                cond = self._cast_val(self._as_val(self._eval_expr(st.test)), tl.bool_)
                pre_env = dict(self.env)
                if len(st.body) == 1:
                    true_ssa = self.next_ssa()
                    self.emit(f"{true_ssa} = arith.constant true")
                    not_cond = self.next_ssa()
                    self.emit(f"{not_cond} = arith.xori {cond.ssa}, {true_ssa} : i1")
                    self.emit(f"scf.if {not_cond} {{")
                    self.indent += 1
                    self._lower_stmts(stmts[idx + 1:])
                    self.indent -= 1
                    self.env = dict(pre_env)
                    self.emit("}")
                else:
                    self.emit(f"scf.if {cond.ssa} {{")
                    self.indent += 1
                    self._lower_stmts(st.body[:-1])
                    self.indent -= 1
                    self.env = dict(pre_env)
                    self.emit("} else {")
                    self.indent += 1
                    self._lower_stmts(stmts[idx + 1:])
                    self.indent -= 1
                    self.env = dict(pre_env)
                    self.emit("}")
                return
            elif isinstance(st, ast.Assign):
                val = self._eval_expr(st.value)
                if len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
                    tname = st.targets[0].id
                    self.env[tname] = val
                    ok_c, cval = self._try_eval_const(st.value)
                    if ok_c:
                        self.const_env[tname] = cval
                    else:
                        self.const_env.pop(tname, None)
                    if isinstance(val, MLIRVal) and val.ssa in self._dot_ssa_set:
                        self._dot_var_names.add(tname)
                        if self.indent == 2:
                            self._top_level_dot_acc = val
                elif len(st.targets) == 1 and isinstance(st.targets[0], (ast.Tuple, ast.List)) and isinstance(val, (tuple, list)):
                    for tgt, item in zip(st.targets[0].elts, val):
                        assert isinstance(tgt, ast.Name)
                        self.env[tgt.id] = item
                else:
                    raise NotImplementedError(f"Unsupported assignment: {ast.dump(st)}")
            elif isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name) and st.value is not None:
                self.env[st.target.id] = self._eval_expr(st.value)
                ok_c, cval = self._try_eval_const(st.value)
                if ok_c:
                    self.const_env[st.target.id] = cval
                else:
                    self.const_env.pop(st.target.id, None)
            elif isinstance(st, ast.AugAssign):
                if not isinstance(st.target, ast.Name):
                    raise NotImplementedError("Only variable AugAssign is supported")
                rhs_v = self._eval_expr(st.value)
                res_v = self._lower_binop(st.op, self.env[st.target.id], rhs_v)
                self.env[st.target.id] = res_v
                if isinstance(rhs_v, MLIRVal) and rhs_v.ssa in self._dot_ssa_set and self.indent == 2 and isinstance(res_v, MLIRVal):
                    self._top_level_dot_acc = res_v
            elif isinstance(st, ast.Expr):
                self._eval_expr(st.value)
            elif isinstance(st, ast.For):
                self._lower_for(st)
            elif isinstance(st, ast.If):
                self._lower_if(st)
            else:
                raise NotImplementedError(f"Unsupported statement: {ast.dump(st)}")

    def _lower_if(self, st: ast.If) -> None:
        ok, cval = self._try_eval_const(st.test)
        if ok:
            self._lower_stmts(st.body if cval else st.orelse)
            return
        cond = self._cast_val(self._as_val(self._eval_expr(st.test)), tl.bool_)
        mutated = [
            n.id for n in ast.walk(st)
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
            and n.id in self.env and isinstance(self.env[n.id], MLIRVal)
        ]
        carried = list(dict.fromkeys(mutated))
        pre_env = dict(self.env)
        if not carried:
            self.emit(f"scf.if {cond.ssa} {{")
            self.indent += 1
            self._lower_stmts(st.body)
            self.indent -= 1
            self.env = dict(pre_env)
            if st.orelse:
                self.emit("} else {")
                self.indent += 1
                self._lower_stmts(st.orelse)
                self.indent -= 1
                self.env = dict(pre_env)
            self.emit("}")
            return
        before = {k: self.env[k] for k in carried}
        res_types = ", ".join(before[k].mlir_type for k in carried)
        res_ssa = self.next_ssa()
        lhs = res_ssa if len(carried) == 1 else f"{res_ssa}:{len(carried)}"
        self.emit(f"{lhs} = scf.if {cond.ssa} -> ({res_types}) {{")
        self.indent += 1
        self._lower_stmts(st.body)
        then_y = [self._broadcast_val(self._cast_val(self.env[k], before[k].dtype), before[k].shape) for k in carried]
        self.emit(f"scf.yield {', '.join(v.ssa for v in then_y)} : {res_types}")
        self.indent -= 1
        self.emit("} else {")
        self.env = dict(pre_env)
        self.indent += 1
        if st.orelse:
            self._lower_stmts(st.orelse)
        else_y = [self._broadcast_val(self._cast_val(self.env[k], before[k].dtype), before[k].shape) for k in carried]
        self.emit(f"scf.yield {', '.join(v.ssa for v in else_y)} : {res_types}")
        self.indent -= 1
        self.emit("}")
        self.env = dict(pre_env)
        for idx, k in enumerate(carried):
            iv = before[k]
            ssa = res_ssa if len(carried) == 1 else f"{res_ssa}#{idx}"
            self.env[k] = MLIRVal(ssa, iv.mlir_type, iv.dtype, iv.shape)

    def _lower_for(self, st: ast.For) -> None:
        if not isinstance(st.target, ast.Name):
            raise NotImplementedError("Loop target must be a variable name")
        is_range = isinstance(st.iter, ast.Call) and isinstance(st.iter.func, ast.Name) and st.iter.func.id == "range"
        is_static_range = (
            isinstance(st.iter, ast.Call)
            and isinstance(st.iter.func, ast.Attribute)
            and isinstance(st.iter.func.value, ast.Name)
            and st.iter.func.value.id in ("tl", "triton")
            and st.iter.func.attr == "static_range"
        )
        if not (is_range or is_static_range):
            raise NotImplementedError("Only range(...) and tl.static_range(...) loops are supported")
        rargs = st.iter.args
        lo_n, hi_n, step_n = (ast.Constant(0), rargs[0], ast.Constant(1)) if len(rargs) == 1 else (
            (rargs[0], rargs[1], ast.Constant(1)) if len(rargs) == 2 else (rargs[0], rargs[1], rargs[2])
        )
        if is_static_range:
            ok_lo, v_lo = self._try_eval_const(lo_n)
            ok_hi, v_hi = self._try_eval_const(hi_n)
            ok_st, v_st = self._try_eval_const(step_n)
            if not (ok_lo and ok_hi and ok_st):
                raise ValueError("tl.static_range requires compile-time constant bounds")
            unroll_dt = (
                tl.int64
                if any(not (-(1 << 31) <= int(v) <= (1 << 31) - 1) for v in (v_lo, v_hi, v_st))
                else tl.int32
            )
            for iv_val in range(int(v_lo), int(v_hi), int(v_st)):
                self.const_env[st.target.id] = iv_val
                self.env[st.target.id] = self._const_val(iv_val, unroll_dt)
                self._lower_stmts(st.body)
            self.const_env.pop(st.target.id, None)
            return
        raw_lo = self._as_val(self._eval_expr(lo_n))
        raw_hi = self._as_val(self._eval_expr(hi_n))
        raw_st = self._as_val(self._eval_expr(step_n))
        iv_is_i64 = any(v.dtype in (tl.int64, tl.uint64) for v in (raw_lo, raw_hi, raw_st))
        iv_mlir_ty = "i64" if iv_is_i64 else "i32"
        iv_dtype = tl.int64 if iv_is_i64 else tl.int32
        lo_idx, hi_idx, st_idx = self.next_ssa(), self.next_ssa(), self.next_ssa()
        self.emit(f"{lo_idx} = arith.index_cast {self._cast_val(raw_lo, tl.int64).ssa} : i64 to index")
        self.emit(f"{hi_idx} = arith.index_cast {self._cast_val(raw_hi, tl.int64).ssa} : i64 to index")
        self.emit(f"{st_idx} = arith.index_cast {self._cast_val(raw_st, tl.int64).ssa} : i64 to index")

        # Fail-closed guard against loop-mutated pointers (Case 01 regression lock).
        for n in ast.walk(st):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                if n.id in self.env and isinstance(self.env[n.id], PtrVal):
                    raise AmdDSLCompilationError(f"Loop-mutated pointer '{n.id}' is disallowed; index explicitly with loop IV")

        mutated = [
            n.id for n in ast.walk(st)
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
            and n.id in self.env and n.id != st.target.id and isinstance(self.env[n.id], MLIRVal)
        ]
        carried = list(dict.fromkeys(mutated))
        pre_env = dict(self.env)
        iv_ssa = self.next_ssa()
        if not carried:
            self.emit(f"scf.for {iv_ssa} = {lo_idx} to {hi_idx} step {st_idx} {{")
            self.indent += 1
            iv_cast = self.next_ssa()
            self.emit(f"{iv_cast} = arith.index_cast {iv_ssa} : index to {iv_mlir_ty}")
            self.env[st.target.id] = MLIRVal(iv_cast, iv_mlir_ty, iv_dtype)
            self._lower_stmts(st.body)
            self.indent -= 1
            self.emit("}")
            self.env = dict(pre_env)
            return
        init_vals = [self.env[k] for k in carried]
        iter_ssas = [self.next_ssa() for _ in carried]
        res_ssa = self.next_ssa()
        lhs = res_ssa if len(carried) == 1 else f"{res_ssa}:{len(carried)}"
        iter_decl = ", ".join(f"{is_ssa} = {iv.ssa}" for is_ssa, iv in zip(iter_ssas, init_vals))
        res_types = ", ".join(iv.mlir_type for iv in init_vals)
        self.emit(f"{lhs} = scf.for {iv_ssa} = {lo_idx} to {hi_idx} step {st_idx} iter_args({iter_decl}) -> ({res_types}) {{")
        self.indent += 1
        iv_cast = self.next_ssa()
        self.emit(f"{iv_cast} = arith.index_cast {iv_ssa} : index to {iv_mlir_ty}")
        self.env[st.target.id] = MLIRVal(iv_cast, iv_mlir_ty, iv_dtype)
        for k, is_ssa, iv in zip(carried, iter_ssas, init_vals):
            self.env[k] = MLIRVal(is_ssa, iv.mlir_type, iv.dtype, iv.shape)
        self._lower_stmts(st.body)
        yield_vals = [self._broadcast_val(self._cast_val(self.env[k], iv.dtype), iv.shape) for k, iv in zip(carried, init_vals)]
        self.emit(f"scf.yield {', '.join(v.ssa for v in yield_vals)} : {res_types}")
        self.indent -= 1
        self.emit("}")
        self.env = dict(pre_env)
        for idx, (k, iv) in enumerate(zip(carried, init_vals)):
            ssa = res_ssa if len(carried) == 1 else f"{res_ssa}#{idx}"
            out_v = MLIRVal(ssa, iv.mlir_type, iv.dtype, iv.shape)
            self.env[k] = out_v
            if k in self._dot_var_names and self.indent == 2:
                self._top_level_dot_acc = out_v

    def _lower_binop(self, op: ast.operator, lhs: Any, rhs: Any) -> Any:
        if isinstance(lhs, PtrVal) and isinstance(op, (ast.Add, ast.Sub)):
            off_v = self._as_val(rhs)
            if isinstance(op, ast.Sub):
                off_v = self._lower_binop(ast.Sub(), self._const_val(0, off_v.dtype), off_v)
            new_off = off_v if lhs.offset is None else self._lower_binop(ast.Add(), lhs.offset, off_v)
            return PtrVal(lhs.base_ssa, lhs.base_memref_type, lhs.elem_dtype, new_off, lhs.arg_idx, lhs.param_name)
        if isinstance(rhs, PtrVal) and isinstance(op, ast.Add):
            return self._lower_binop(op, rhs, lhs)
        l, r = self._align_binary(lhs, rhs)
        s = self.next_ssa()
        if l.is_float:
            fmap = {ast.Add: "arith.addf", ast.Sub: "arith.subf", ast.Mult: "arith.mulf", ast.Div: "arith.divf"}
            if isinstance(op, ast.Pow):
                self.emit(f"{s} = math.powf {l.ssa}, {r.ssa} : {l.mlir_type}")
                return MLIRVal(s, l.mlir_type, l.dtype, l.shape)
            self.emit(f"{s} = {fmap[type(op)]} {l.ssa}, {r.ssa} : {l.mlir_type}")
            return MLIRVal(s, l.mlir_type, l.dtype, l.shape)
        if isinstance(op, ast.Div):
            lf, rf = self._cast_val(l, tl.float32), self._cast_val(r, tl.float32)
            self.emit(f"{s} = arith.divf {lf.ssa}, {rf.ssa} : {lf.mlir_type}")
            return MLIRVal(s, lf.mlir_type, tl.float32, lf.shape)
        imap = {
            ast.Add: "arith.addi", ast.Sub: "arith.subi", ast.Mult: "arith.muli",
            ast.FloorDiv: "arith.divui" if l.dtype.is_unsigned else "arith.divsi",
            ast.Mod: "arith.remui" if l.dtype.is_unsigned else "arith.remsi",
            ast.BitAnd: "arith.andi", ast.BitOr: "arith.ori", ast.BitXor: "arith.xori",
            ast.LShift: "arith.shli", ast.RShift: "arith.shrui" if l.dtype.is_unsigned else "arith.shrsi",
        }
        self.emit(f"{s} = {imap[type(op)]} {l.ssa}, {r.ssa} : {l.mlir_type}")
        return MLIRVal(s, l.mlir_type, l.dtype, l.shape)

    def _eval_expr(self, node: ast.AST) -> Any:
        if isinstance(node, ast.Constant):
            return self._const_val(node.value) if isinstance(node.value, (int, float, bool)) else node.value
        if isinstance(node, ast.Name):
            if node.id in self.env:
                return self.env[node.id]
            if node.id in self.const_env:
                v = self.const_env[node.id]
                return self._const_val(v) if isinstance(v, (int, float, bool)) else v
            if node.id in self.globals_map:
                v = self.globals_map[node.id]
                return self._const_val(v) if isinstance(v, (int, float, bool)) else v
            raise NameError(f"Unknown identifier {node.id!r} in kernel {self.kernel_name}")
        if isinstance(node, ast.Attribute):
            if node.attr == "T":
                v = self._as_val(self._eval_expr(node.value))
                if len(v.shape) != 2:
                    raise ValueError(f".T requires 2D tensor, got shape {v.shape}")
                out_sh = (v.shape[1], v.shape[0])
                out_ty = _mlir_type(v.dtype, out_sh)
                s = self.next_ssa()
                self.emit(f'{s} = "tenon_hl.permute"({v.ssa}) {{dims = array<i64: 1, 0>}} : ({v.mlir_type}) -> {out_ty}')
                return MLIRVal(s, out_ty, v.dtype, out_sh)
            if node.attr == "dtype":
                base = self._eval_expr(node.value)
                if isinstance(base, PtrVal):
                    return base.elem_dtype
                if isinstance(base, MLIRVal):
                    return base.dtype
            if isinstance(node.value, ast.Name) and node.value.id in ("tl", "triton"):
                attr = getattr(tl, node.attr, None)
                if isinstance(attr, tl.dtype):
                    return attr
            raise NotImplementedError(f"Unsupported attribute access: {ast.dump(node)}")
        if isinstance(node, ast.UnaryOp):
            v = self._as_val(self._eval_expr(node.operand))
            if isinstance(node.op, ast.UAdd):
                return v
            if isinstance(node.op, ast.USub):
                if v.is_float:
                    s = self.next_ssa()
                    self.emit(f"{s} = arith.negf {v.ssa} : {v.mlir_type}")
                    return MLIRVal(s, v.mlir_type, v.dtype, v.shape)
                return self._lower_binop(ast.Sub(), self._const_val(0, v.dtype), v)
            bv = self._cast_val(v, tl.bool_) if isinstance(node.op, ast.Not) else v
            ones = self._broadcast_val(self._const_val(True if bv.dtype.is_bool else -1, bv.dtype), bv.shape)
            s = self.next_ssa()
            self.emit(f"{s} = arith.xori {bv.ssa}, {ones.ssa} : {bv.mlir_type}")
            return MLIRVal(s, bv.mlir_type, bv.dtype, bv.shape)
        if isinstance(node, ast.BinOp):
            return self._lower_binop(node.op, self._eval_expr(node.left), self._eval_expr(node.right))
        if isinstance(node, ast.BoolOp):
            vals = [self._cast_val(self._as_val(self._eval_expr(v)), tl.bool_) for v in node.values]
            cur = vals[0]
            op_node = ast.BitAnd() if isinstance(node.op, ast.And) else ast.BitOr()
            for nxt in vals[1:]:
                cur = self._lower_binop(op_node, cur, nxt)
            return cur
        if isinstance(node, ast.Compare):
            cur_l = self._eval_expr(node.left)
            acc: MLIRVal | None = None
            for op, comp_node in zip(node.ops, node.comparators):
                cur_r = self._eval_expr(comp_node)
                l, r = self._align_binary(cur_l, cur_r)
                s = self.next_ssa()
                res_ty = _mlir_type(tl.bool_, l.shape)
                if l.is_float:
                    fpred = {ast.Eq: "oeq", ast.NotEq: "one", ast.Lt: "olt", ast.LtE: "ole", ast.Gt: "ogt", ast.GtE: "oge"}[type(op)]
                    self.emit(f"{s} = arith.cmpf {fpred}, {l.ssa}, {r.ssa} : {l.mlir_type}")
                else:
                    ipred = {ast.Eq: "eq", ast.NotEq: "ne", ast.Lt: "slt", ast.LtE: "sle", ast.Gt: "sgt", ast.GtE: "sge"}[type(op)]
                    self.emit(f"{s} = arith.cmpi {ipred}, {l.ssa}, {r.ssa} : {l.mlir_type}")
                cmp_v = MLIRVal(s, res_ty, tl.bool_, l.shape)
                acc = cmp_v if acc is None else self._lower_binop(ast.BitAnd(), acc, cmp_v)
                cur_l = cur_r
            assert acc is not None
            return acc
        if isinstance(node, ast.IfExp):
            ok_t, tv = self._try_eval_const(node.test)
            if ok_t:
                return self._eval_expr(node.body if tv else node.orelse)
            cond = self._cast_val(self._as_val(self._eval_expr(node.test)), tl.bool_)
            t_v, f_v = self._align_binary(self._eval_expr(node.body), self._eval_expr(node.orelse))
            return self._emit_select(cond, t_v, f_v)
        if isinstance(node, ast.Subscript):
            raw_val = self._eval_expr(node.value)
            if isinstance(raw_val, (tuple, list)):
                ok_idx, idx_v = self._try_eval_const(node.slice)
                if ok_idx and isinstance(idx_v, int):
                    return raw_val[idx_v]
                raise NotImplementedError(f"Unsupported tuple subscript {ast.dump(node)}")
            val = self._as_val(raw_val)
            elts = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
            new_shape = list(val.shape)
            cur = val
            for axis, elt in enumerate(elts):
                if isinstance(elt, ast.Constant) and elt.value is None:
                    new_shape.insert(axis, 1)
                    dst_ty = _mlir_type(cur.dtype, tuple(new_shape))
                    s = self.next_ssa()
                    self.emit(f"{s} = tenon_hl.expand_dims {cur.ssa} {{axis = {axis} : i64}} : {cur.mlir_type} -> {dst_ty}")
                    cur = MLIRVal(s, dst_ty, cur.dtype, tuple(new_shape))
            return cur
        if isinstance(node, ast.Tuple):
            return tuple(self._eval_expr(e) for e in node.elts)
        if isinstance(node, ast.Call):
            return self._lower_call(node)
        raise NotImplementedError(f"Unsupported expression: {ast.dump(node)}")

    def _emit_select(self, cond: MLIRVal, t: MLIRVal, f: MLIRVal) -> MLIRVal:
        sh = _broadcast_shape(cond.shape, _broadcast_shape(t.shape, f.shape))
        c = self._broadcast_val(cond, sh) if cond.is_tensor else cond
        t = self._broadcast_val(t, sh)
        f = self._broadcast_val(f, sh)
        s = self.next_ssa()
        if c.is_tensor:
            self.emit(f"{s} = arith.select {c.ssa}, {t.ssa}, {f.ssa} : {c.mlir_type}, {t.mlir_type}")
        else:
            self.emit(f"{s} = arith.select {c.ssa}, {t.ssa}, {f.ssa} : {t.mlir_type}")
        return MLIRVal(s, t.mlir_type, t.dtype, sh)

    def _resolve_dtype_arg(self, node: ast.AST) -> tl.dtype:
        if isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name) and node.value.id in ("tl", "triton"):
                attr = getattr(tl, node.attr, None)
                if isinstance(attr, tl.dtype):
                    return attr
            if node.attr == "dtype":
                val = self._eval_expr(node.value)
                if isinstance(val, PtrVal):
                    return val.elem_dtype
                if isinstance(val, MLIRVal):
                    return val.dtype
            attr = getattr(tl, node.attr, None)
            if isinstance(attr, tl.dtype):
                return attr
        if isinstance(node, ast.Name):
            attr = getattr(tl, node.id, None) or self.const_env.get(node.id) or self.globals_map.get(node.id)
            if isinstance(attr, tl.dtype):
                return attr
        raise ValueError(f"Cannot resolve dtype argument: {ast.dump(node)}")

    def _inline_python_helper(self, helper_obj: Any, call: ast.Call) -> Any:
        py_fn = getattr(helper_obj, "fn", helper_obj)
        h_def, _ = parse_kernel_ast(py_fn)
        sig = inspect.signature(py_fn)
        arg_vals = [self._eval_expr(a) for a in call.args]
        kw_vals = {k.arg: self._eval_expr(k.value) for k in call.keywords if k.arg is not None}
        bound = sig.bind(*arg_vals, **kw_vals)
        bound.apply_defaults()
        saved_env = dict(self.env)
        saved_const = dict(self.const_env)
        saved_globals = dict(self.globals_map)
        saved_ret = self._inline_return_val
        saved_returned = self._inline_returned
        saved_inlining = self._inlining_helper
        self._inline_return_val = None
        self._inline_returned = False
        self._inlining_helper = True
        fn_globals = getattr(py_fn, "__globals__", None)
        if fn_globals:
            self.globals_map = {**saved_globals, **fn_globals}
        try:
            for pname, pval in bound.arguments.items():
                if isinstance(pval, (MLIRVal, PtrVal)):
                    self.env[pname] = pval
                else:
                    self.const_env[pname] = pval
                    if isinstance(pval, (int, float, bool)):
                        self.env[pname] = self._const_val(pval)
                    elif isinstance(pval, tuple):
                        self.env[pname] = pval
            self._lower_stmts(h_def.body)
            return self._inline_return_val
        finally:
            self.env = saved_env
            self.const_env = saved_const
            self.globals_map = saved_globals
            self._inline_return_val = saved_ret
            self._inline_returned = saved_returned
            self._inlining_helper = saved_inlining

    def _lower_call(self, call: ast.Call) -> Any:
        kw = {k.arg: k.value for k in call.keywords if k.arg is not None}
        if isinstance(call.func, ast.Attribute) and call.func.attr == "to":
            return self._cast_val(self._as_val(self._eval_expr(call.func.value)), self._resolve_dtype_arg(call.args[0]))
        if isinstance(call.func, ast.Name):
            fn_id = call.func.id
            if fn_id == "abs":
                x = self._as_val(self._eval_expr(call.args[0]))
                s = self.next_ssa()
                self.emit(f"{s} = {'math.absf' if x.is_float else 'math.absi'} {x.ssa} : {x.mlir_type}")
                return MLIRVal(s, x.mlir_type, x.dtype, x.shape)
            if fn_id in ("max", "min") and len(call.args) == 2:
                return self._lower_minmax(fn_id == "max", self._eval_expr(call.args[0]), self._eval_expr(call.args[1]))
            if fn_id == "cdiv" and len(call.args) == 2:
                a, b = self._eval_expr(call.args[0]), self._eval_expr(call.args[1])
                return self._lower_binop(ast.FloorDiv(), self._lower_binop(ast.Sub(), self._lower_binop(ast.Add(), a, b), 1), b)
            target_obj = self.const_env.get(fn_id, self.globals_map.get(fn_id))
            if target_obj is not None and (callable(target_obj) or hasattr(target_obj, "fn")):
                return self._inline_python_helper(target_obj, call)
            raise NotImplementedError(f"Unsupported bare call: {fn_id}")

        ns, fn_name = "", ""
        if isinstance(call.func, ast.Attribute):
            fn_name = call.func.attr
            if isinstance(call.func.value, ast.Name):
                ns = call.func.value.id
            elif isinstance(call.func.value, ast.Attribute):
                # Support `tl.math.<fn>` and `tl.extra.*.libdevice.<fn>`
                cur = call.func.value
                parts: list[str] = []
                while isinstance(cur, ast.Attribute):
                    parts.append(cur.attr)
                    cur = cur.value
                if isinstance(cur, ast.Name) and cur.id in ("tl", "triton", "raw_tl"):
                    rev = list(reversed(parts))
                    if rev == ["math"] or (len(rev) >= 2 and rev[0] == "extra" and rev[-1] == "libdevice"):
                        ns = "tl"
        if ns in ("tl", "triton", "raw_tl"):
            return self._lower_tl_call(fn_name, call.args, kw)
        if ns == "tlx":
            return self._lower_tlx_call(fn_name, call.args, kw)
        raise NotImplementedError(f"Unsupported call: {ast.dump(call)}")

    def _lower_minmax(self, is_max: bool, lhs: Any, rhs: Any) -> MLIRVal:
        l, r = self._align_binary(lhs, rhs)
        s = self.next_ssa()
        op = ("arith.maximumf" if is_max else "arith.minimumf") if l.is_float else ("arith.maxsi" if is_max else "arith.minsi")
        self.emit(f"{s} = {op} {l.ssa}, {r.ssa} : {l.mlir_type}")
        return MLIRVal(s, l.mlir_type, l.dtype, l.shape)

    def _lower_tl_call(self, fn_name: str, args: Sequence[ast.expr], kw: dict[str, ast.expr]) -> Any:
        if fn_name == "cdiv":
            a, b = self._eval_expr(args[0]), self._eval_expr(args[1])
            return self._lower_binop(ast.FloorDiv(), self._lower_binop(ast.Sub(), self._lower_binop(ast.Add(), a, b), 1), b)
        if fn_name in ("program_id", "num_programs"):
            axis = int(self._const_or_raise(args[0], f"tl.{fn_name}.axis"))
            s = self.next_ssa()
            self.emit(f"{s} = tenon_hl.{fn_name} {{axis = {axis} : i32}} : i32")
            return MLIRVal(s, "i32", tl.int32)
        if fn_name == "arange":
            st, en = int(self._const_or_raise(args[0], "start")), int(self._const_or_raise(args[1], "end"))
            ty = _mlir_type(tl.int32, (en - st,))
            s = self.next_ssa()
            self.emit(f"{s} = tenon_hl.arange {{start = {st} : i64, end = {en} : i64}} : {ty}")
            return MLIRVal(s, ty, tl.int32, (en - st,))
        if fn_name in ("zeros", "full"):
            raw_sh = self._const_or_raise(args[0], "shape")
            sh = tuple(int(d) for d in (raw_sh if isinstance(raw_sh, (tuple, list)) else (raw_sh,)))
            dt_node = kw.get("dtype") or (args[2] if fn_name == "full" and len(args) > 2 else args[1])
            dt = self._resolve_dtype_arg(dt_node)
            fill_v = self._const_val(0.0 if dt.is_floating else 0, dt) if fn_name == "zeros" else self._cast_val(self._as_val(self._eval_expr(args[1]), dt), dt)
            return self._broadcast_val(fill_v, sh)
        if fn_name == "load":
            ptr = self._eval_expr(args[0])
            assert isinstance(ptr, PtrVal)
            off = ptr.offset if ptr.offset is not None else self._const_val(0, tl.int32)
            mask_n = kw.get("mask") or (args[1] if len(args) > 1 else None)
            other_n = kw.get("other") or (args[2] if len(args) > 2 else None)
            mask = self._cast_val(self._as_val(self._eval_expr(mask_n)), tl.bool_) if mask_n is not None else None
            other = self._as_val(self._eval_expr(other_n), ptr.elem_dtype) if other_n is not None else None
            res_sh = off.shape
            if mask is not None: res_sh = _broadcast_shape(res_sh, mask.shape)
            if other is not None: res_sh = _broadcast_shape(res_sh, other.shape)
            off = self._broadcast_val(off, res_sh)
            ops_str, in_tys = f"{ptr.base_ssa}[{off.ssa}]", [ptr.base_memref_type, off.mlir_type]
            if mask is not None:
                mask = self._broadcast_val(mask, res_sh)
                ops_str += f" mask {mask.ssa}"
                in_tys.append(mask.mlir_type)
            if other is not None:
                other = self._broadcast_val(self._cast_val(other, ptr.elem_dtype), res_sh)
                ops_str += f" other {other.ssa}"
                in_tys.append(other.mlir_type)
            res_ty = _mlir_type(ptr.elem_dtype, res_sh)
            s = self.next_ssa()
            self.emit(f"{s} = tenon_hl.load {ops_str} : ({', '.join(in_tys)}) -> {res_ty}")
            return MLIRVal(s, res_ty, ptr.elem_dtype, res_sh)
        if fn_name == "store":
            ptr = self._eval_expr(args[0])
            assert isinstance(ptr, PtrVal)
            self._mark_writable(ptr)
            val = self._as_val(self._eval_expr(args[1]), ptr.elem_dtype)
            off = ptr.offset if ptr.offset is not None else self._const_val(0, tl.int32)
            mask_n = kw.get("mask") or (args[2] if len(args) > 2 else None)
            mask = self._cast_val(self._as_val(self._eval_expr(mask_n)), tl.bool_) if mask_n is not None else None
            sh = _broadcast_shape(off.shape, val.shape)
            if mask is not None:
                sh = _broadcast_shape(sh, mask.shape)
                mask = self._broadcast_val(mask, sh)
            val = self._broadcast_val(self._cast_val(val, ptr.elem_dtype), sh)
            off = self._broadcast_val(off, sh)
            if mask is not None:
                self.emit(f"tenon_hl.store {val.ssa}, {ptr.base_ssa}[{off.ssa}] mask {mask.ssa} : {val.mlir_type}, {ptr.base_memref_type}, {off.mlir_type}, {mask.mlir_type}")
            else:
                self.emit(f"tenon_hl.store {val.ssa}, {ptr.base_ssa}[{off.ssa}] : {val.mlir_type}, {ptr.base_memref_type}, {off.mlir_type}")
            return None
        if fn_name == "atomic_add":
            ptr = self._eval_expr(args[0])
            assert isinstance(ptr, PtrVal)
            self._mark_writable(ptr)
            val = self._as_val(self._eval_expr(args[1]), ptr.elem_dtype)
            off = ptr.offset if ptr.offset is not None else self._const_val(0, tl.int32)
            mask_n = kw.get("mask") or (args[2] if len(args) > 2 else None)
            mask = self._cast_val(self._as_val(self._eval_expr(mask_n)), tl.bool_) if mask_n is not None else None
            sh = _broadcast_shape(off.shape, val.shape)
            if mask is not None:
                sh = _broadcast_shape(sh, mask.shape)
                mask = self._broadcast_val(mask, sh)
            val = self._broadcast_val(self._cast_val(val, ptr.elem_dtype), sh)
            off = self._broadcast_val(off, sh)
            res_ty = _mlir_type(ptr.elem_dtype, sh)
            s = self.next_ssa()
            if mask is not None:
                self.emit(
                    f"{s} = tenon_hl.atomic_add {ptr.base_ssa}[{off.ssa}], {val.ssa} mask {mask.ssa} : "
                    f"({ptr.base_memref_type}, {off.mlir_type}, {val.mlir_type}, {mask.mlir_type}) -> {res_ty}"
                )
            else:
                self.emit(
                    f"{s} = tenon_hl.atomic_add {ptr.base_ssa}[{off.ssa}], {val.ssa} : "
                    f"({ptr.base_memref_type}, {off.mlir_type}, {val.mlir_type}) -> {res_ty}"
                )
            return MLIRVal(s, res_ty, ptr.elem_dtype, sh)
        if fn_name == "dot":
            a = self._as_val(self._eval_expr(args[0]))
            b = self._as_val(self._eval_expr(args[1]))
            acc_n = kw.get("acc") or (args[2] if len(args) > 2 else None)
            acc = self._as_val(self._eval_expr(acc_n)) if acc_n is not None else None
            out_dt = self._resolve_dtype_arg(kw["out_dtype"]) if "out_dtype" in kw else (acc.dtype if acc is not None else tl.float32)
            out_sh = (a.shape[0], b.shape[1])
            out_ty = _mlir_type(out_dt, out_sh)
            s = self.next_ssa()
            if acc is not None:
                self.emit(f"{s} = tenon_hl.dot({a.ssa}, {b.ssa}, {acc.ssa}) : ({a.mlir_type}, {b.mlir_type}, {acc.mlir_type}) -> {out_ty}")
            else:
                self.emit(f"{s} = tenon_hl.dot({a.ssa}, {b.ssa}) : ({a.mlir_type}, {b.mlir_type}) -> {out_ty}")
            res_v = MLIRVal(s, out_ty, out_dt, out_sh)
            self._dot_ssa_set.add(s)
            if self.indent == 2:
                self._top_level_dot_acc = res_v
            return res_v
        if fn_name in ("sum", "max", "min", "argmax", "argmin"):
            x = self._as_val(self._eval_expr(args[0]))
            ax_n = kw.get("axis") or (args[1] if len(args) > 1 else None)
            axis = int(self._const_or_raise(ax_n, "axis")) if ax_n is not None else 0
            if axis < 0: axis += len(x.shape)
            kd = bool(self._const_or_raise(kw["keep_dims"], "keep_dims")) if "keep_dims" in kw else False
            out_sh = tuple(d for d in ((1 if kd else None) if i == axis else d for i, d in enumerate(x.shape)) if d is not None)
            out_dt = tl.int32 if fn_name in ("argmax", "argmin") else x.dtype
            out_ty = _mlir_type(out_dt, out_sh)
            s = self.next_ssa()
            self.emit(f"{s} = tenon_hl.reduce({x.ssa}) {{kind = {json.dumps(fn_name)}, axis = {axis} : i64, keep_dims = {_mlir_bool(kd)}}} : ({x.mlir_type}) -> {out_ty}")
            return MLIRVal(s, out_ty, out_dt, out_sh)
        if fn_name == "where":
            return self._emit_select(self._cast_val(self._as_val(self._eval_expr(args[0])), tl.bool_), *self._align_binary(self._eval_expr(args[1]), self._eval_expr(args[2])))
        if fn_name == "sigmoid":
            x = self._as_val(self._eval_expr(args[0]))
            if not x.is_float: x = self._cast_val(x, tl.float32)
            ns, es = self.next_ssa(), self.next_ssa()
            self.emit(f"{ns} = arith.negf {x.ssa} : {x.mlir_type}")
            self.emit(f"{es} = math.exp {ns} : {x.mlir_type}")
            one = self._broadcast_val(self._const_val(1.0, x.dtype), x.shape)
            return self._lower_binop(ast.Div(), one, self._lower_binop(ast.Add(), one, MLIRVal(es, x.mlir_type, x.dtype, x.shape)))
        if fn_name == "abs":
            x = self._as_val(self._eval_expr(args[0]))
            s = self.next_ssa()
            self.emit(f"{s} = {'math.absf' if x.is_float else 'math.absi'} {x.ssa} : {x.mlir_type}")
            return MLIRVal(s, x.mlir_type, x.dtype, x.shape)
        if fn_name == "pow":
            l, r = self._align_binary(self._eval_expr(args[0]), self._eval_expr(args[1]))
            if not l.is_float:
                l = self._cast_val(l, tl.float32)
                r = self._cast_val(r, tl.float32)
            s = self.next_ssa()
            self.emit(f"{s} = math.powf {l.ssa}, {r.ssa} : {l.mlir_type}")
            return MLIRVal(s, l.mlir_type, l.dtype, l.shape)
        if fn_name in _UNARY_MATH_OPS:
            x = self._as_val(self._eval_expr(args[0]))
            if not x.is_float: x = self._cast_val(x, tl.float32)
            s = self.next_ssa()
            self.emit(f"{s} = {_UNARY_MATH_OPS[fn_name]} {x.ssa} : {x.mlir_type}")
            return MLIRVal(s, x.mlir_type, x.dtype, x.shape)
        if fn_name in ("maximum", "minimum"):
            return self._lower_minmax(fn_name == "maximum", self._eval_expr(args[0]), self._eval_expr(args[1]))
        if fn_name == "cast":
            return self._cast_val(self._as_val(self._eval_expr(args[0])), self._resolve_dtype_arg(kw.get("dtype") or args[1]))
        if fn_name == "trans":
            x = self._as_val(self._eval_expr(args[0]))
            dims = tuple(int(self._const_or_raise(a, "trans.dims")) for a in args[1:]) if len(args) > 1 else tuple(reversed(range(len(x.shape))))
            out_sh = tuple(x.shape[d] for d in dims)
            out_ty = _mlir_type(x.dtype, out_sh)
            s = self.next_ssa()
            dims_s = ", ".join(str(d) for d in dims)
            self.emit(f'{s} = "tenon_hl.permute"({x.ssa}) {{dims = array<i64: {dims_s}>}} : ({x.mlir_type}) -> {out_ty}')
            return MLIRVal(s, out_ty, x.dtype, out_sh)
        if fn_name == "reshape":
            x = self._as_val(self._eval_expr(args[0]))
            raw_sh = self._const_or_raise(kw.get("shape") or args[1], "reshape.shape")
            sh = tuple(int(d) for d in (raw_sh if isinstance(raw_sh, (tuple, list)) else (raw_sh,)))
            out_ty = _mlir_type(x.dtype, sh)
            s = self.next_ssa()
            self.emit(f'{s} = "tenon_hl.reshape"({x.ssa}) : ({x.mlir_type}) -> {out_ty}')
            return MLIRVal(s, out_ty, x.dtype, sh)
        if fn_name == "broadcast_to":
            x = self._as_val(self._eval_expr(args[0]))
            raw_sh = self._const_or_raise(kw.get("shape") or args[1], "broadcast_to.shape")
            sh = tuple(int(d) for d in (raw_sh if isinstance(raw_sh, (tuple, list)) else (raw_sh,)))
            return self._broadcast_val(x, sh)
        if fn_name in ("multiple_of", "max_contiguous"):
            return self._eval_expr(args[0])
        if fn_name == "expand_dims":
            x = self._as_val(self._eval_expr(args[0]))
            axis = int(self._const_or_raise(kw.get("axis") or args[1], "axis"))
            if axis < 0:
                axis += len(x.shape) + 1
            out_sh = x.shape[:axis] + (1,) + x.shape[axis:]
            out_ty = _mlir_type(x.dtype, out_sh)
            s = self.next_ssa()
            self.emit(f"{s} = tenon_hl.expand_dims {x.ssa} {{axis = {axis} : i64}} : {x.mlir_type} -> {out_ty}")
            return MLIRVal(s, out_ty, x.dtype, out_sh)
        raise NotImplementedError(f"Unsupported tl.{fn_name}")

    def _lower_tlx_call(self, fn_name: str, args: Sequence[ast.expr], kw: dict[str, ast.expr]) -> Any:
        if fn_name in ("async_stages", "cp_async_stages"):
            self.hints.append(tlx.AsyncStagesHint(stages=int(self._const_or_raise(args[0] if args else kw["stages"], "async_stages"))))
            return None
        if fn_name in ("lds_swizzle", "smem_swizzle"):
            self.hints.append(tlx.LdsSwizzleHint(mode=str(self._const_or_raise(args[0] if args else kw["mode"], "lds_swizzle"))))
            return None
        if fn_name == "accum_dtype":
            self.hints.append(tlx.AccumDtypeHint(dtype=str(self._const_or_raise(args[0] if args else kw["dtype"], "accum_dtype"))))
            return None
        if fn_name == "vec_width":
            self.hints.append(tlx.VecWidthHint(width=int(self._const_or_raise(args[0] if args else kw["width"], "vec_width"))))
            return None
        if fn_name == "structure":
            is_hint_mode = len(args) == 0
            if len(args) == 1:
                ok_s, s_val = self._try_eval_const(args[0])
                is_hint_mode = ok_s and isinstance(s_val, str)
            if is_hint_mode:
                kind = str(self._const_or_raise(args[0] if args else kw["kind"], "structure.kind"))
                diag = int(self._const_or_raise(kw["diagonal_offset"], "diagonal_offset")) if "diagonal_offset" in kw else (
                    int(self._const_or_raise(kw["diag_offset"], "diag_offset")) if "diag_offset" in kw else 0
                )
                unit = bool(self._const_or_raise(kw["is_unit_diagonal"], "is_unit_diagonal")) if "is_unit_diagonal" in kw else False
                self.hints.append(tlx.StructureHint(kind=kind, diagonal_offset=diag, is_unit_diagonal=unit))
                return None
            row_raw = self._as_val(self._eval_expr(args[0]))
            kt_raw = self._as_val(self._eval_expr(args[1]))
            use_i64 = any(v.dtype == tl.int64 or v.mlir_type == "i64" for v in (row_raw, kt_raw))
            out_dt = tl.int64 if use_i64 else tl.int32
            out_ty = out_dt.mlir_type
            row_v = self._cast_val(row_raw, tl.int64)
            kt_v = self._cast_val(kt_raw, tl.int64)
            kind = str(self._const_kw(kw, "kind", "causal"))
            doff = int(self._const_kw(kw, "diag_offset", 0))
            msrc = str(self._const_kw(kw, "mask_source", "input_structure"))
            r_idx, k_idx = self.next_ssa(), self.next_ssa()
            self.emit(f"{r_idx} = arith.index_cast {row_v.ssa} : i64 to index")
            self.emit(f"{k_idx} = arith.index_cast {kt_v.ssa} : i64 to index")
            pr = self.next_ssa()
            self.emit(
                f"{pr}:2 = tenon_hl.structure_prune({r_idx}, {k_idx}) "
                f"{{kind = {json.dumps(kind)}, diag_offset = {doff} : i64, mask_source = {json.dumps(msrc)}}} "
                f": (index, index) -> (index, index)"
            )
            self._emitted_structure_prune = True
            lo_s, hi_s = self.next_ssa(), self.next_ssa()
            self.emit(f"{lo_s} = arith.index_cast {pr}#0 : index to {out_ty}")
            self.emit(f"{hi_s} = arith.index_cast {pr}#1 : index to {out_ty}")
            return (MLIRVal(lo_s, out_ty, out_dt), MLIRVal(hi_s, out_ty, out_dt))
        if fn_name in ("mfma_layout", "mma_layout"):
            cargs = [self._const_or_raise(a, fn_name) for a in args]
            ckw = {k: self._const_or_raise(v, k) for k, v in kw.items()}
            self.hints.append(tlx.mfma_layout(*cargs, **ckw))
            return None
        if fn_name == "tile_spec":
            cargs = [self._const_or_raise(a, "tile_spec") for a in args]
            ckw = {k: self._const_or_raise(v, k) for k, v in kw.items()}
            self.hints.append(tlx.tile_spec(*cargs, **ckw))
            return None
        if fn_name in ("persistent_grid", "layout_hint"):
            return None
        if fn_name == "epilogue":
            if ("steps" in kw) or (not kw and len(args) == 1 and isinstance(args[0], (ast.List, ast.Tuple))):
                raw = self._eval_epilogue_arg(args[0] if args else kw["steps"])
                self.hints.append(tlx.EpilogueDAGHint(steps=tlx._normalize_epilogue_steps(raw)))
                return None
            acc = self._as_val(self._eval_expr(args[0]))
            raw_dags = self._const_kw(kw, "dag_ops", ())
            dags = (raw_dags,) if isinstance(raw_dags, str) else tuple(str(x) for x in raw_dags)
            req_b = int(self._const_kw(kw, "required_sram_bytes", 0))
            dags_s = ", ".join(json.dumps(d) for d in dags)
            s = self.next_ssa()
            self.emit(
                f"{s} = tenon_hl.epilogue_fuse({acc.ssa}) "
                f"{{dag_ops = [{dags_s}], required_sram_bytes = {req_b} : i64}} "
                f": ({acc.mlir_type}) -> {acc.mlir_type}"
            )
            self._emitted_epilogue_fuse = True
            return MLIRVal(s, acc.mlir_type, acc.dtype, acc.shape)
        if fn_name == "grouped_offsets":
            offs = self._eval_expr(args[0])
            assert isinstance(offs, PtrVal)
            ne = int(self._const_kw(kw, "num_experts", 1))
            al = int(self._const_kw(kw, "alignment", 16))
            s = self.next_ssa()
            self.emit(
                f"{s} = tenon_hl.grouped_offsets_guard({offs.base_ssa}) "
                f"{{num_experts = {ne} : i64, alignment = {al} : i64}} "
                f": ({offs.base_memref_type}) -> i1"
            )
            return MLIRVal(s, "i1", tl.bool_)
        if fn_name == "implicit_conv_map":
            lin_raw = self._as_val(self._eval_expr(args[0]))
            use_i64 = (lin_raw.dtype == tl.int64 or lin_raw.mlir_type == "i64")
            out_dt = tl.int64 if use_i64 else tl.int32
            out_ty = out_dt.mlir_type
            lin_v = self._cast_val(lin_raw, tl.int64)
            l_idx = self.next_ssa()
            self.emit(f"{l_idx} = arith.index_cast {lin_v.ssa} : i64 to index")
            h = int(self._const_kw(kw, "h", 1))
            w = int(self._const_kw(kw, "w", 1))
            c = int(self._const_kw(kw, "c", 1))
            kh = int(self._const_kw(kw, "kh", 3))
            kw_v = int(self._const_kw(kw, "kw", 3))
            sh = int(self._const_kw(kw, "stride_h", 1))
            sw = int(self._const_kw(kw, "stride_w", 1))
            ph = int(self._const_kw(kw, "pad_h", 0))
            pw = int(self._const_kw(kw, "pad_w", 0))
            cm = self.next_ssa()
            self.emit(
                f"{cm}:3 = tenon_hl.implicit_conv_map({l_idx}) "
                f"{{h = {h} : i64, w = {w} : i64, c = {c} : i64, kh = {kh} : i64, kw = {kw_v} : i64, "
                f"stride_h = {sh} : i64, stride_w = {sw} : i64, pad_h = {ph} : i64, pad_w = {pw} : i64}} "
                f": (index) -> (index, index, i1)"
            )
            r_s, c_s = self.next_ssa(), self.next_ssa()
            self.emit(f"{r_s} = arith.index_cast {cm}#0 : index to {out_ty}")
            self.emit(f"{c_s} = arith.index_cast {cm}#1 : index to {out_ty}")
            return (MLIRVal(r_s, out_ty, out_dt), MLIRVal(c_s, out_ty, out_dt), MLIRVal(f"{cm}#2", "i1", tl.bool_))

        raise NotImplementedError(f"Unsupported tlx.{fn_name}")

    def _eval_epilogue_arg(self, node: ast.AST) -> list[Any]:
        if not isinstance(node, (ast.List, ast.Tuple)):
            raise ValueError("tlx.epilogue expects a list/tuple of step specs")
        out: list[Any] = []
        for elt in node.elts:
            ok, cv = self._try_eval_const(elt)
            if ok:
                out.append(cv)
            elif isinstance(elt, (ast.Tuple, ast.List)):
                items = []
                for sub in elt.elts:
                    ok_s, sv = self._try_eval_const(sub)
                    if ok_s:
                        items.append(sv)
                    elif isinstance(sub, ast.Name) and sub.id in self.env:
                        v = self.env[sub.id]
                        items.append(v.arg_idx if isinstance(v, PtrVal) else int(v.ssa[4:]))
                out.append(tuple(items))
        return out


def lower_function_to_mlir(
    fn: Any,
    param_specs: Sequence[ParamSpec],
    *,
    func_def: ast.FunctionDef | None = None,
    kernel_name: str | None = None,
    hints: Sequence[Any] = (),
    fast_math: bool = True,
    num_warps: int | None = None,
    num_stages: int | None = None,
    target: str = "gfx942",
    shape_bucket: dict[str, Any] | None = None,
) -> str:
    if func_def is None:
        func_def, _ = parse_kernel_ast(fn)
    lowerer = _Lowerer(
        fn=fn, func_def=func_def, param_specs=param_specs,
        kernel_name=kernel_name or fn.__name__, hints=hints,
        fast_math=fast_math, num_warps=num_warps, num_stages=num_stages,
        target=target, shape_bucket=shape_bucket,
    )
    return lowerer.lower()
