"""Real Python AST frontend lowering Triton+tlx and TileLang+T/tx kernels to canonical KernelIR."""

from __future__ import annotations

import ast
from dataclasses import dataclass
import inspect
import textwrap
from typing import Any, Callable, Sequence

from .errors import DSLCompilationError, DSLValidationError
from .ir import (
    BinaryIndexOp,
    BinaryTensorOp,
    CastTensorOp,
    ConstIndexOp,
    EpilogueFuseOp,
    ExtractSliceOp,
    ForLoopOp,
    GroupedOffsetsGuardOp,
    IROp,
    IfOp,
    ImplicitConvMapOp,
    KernelIR,
    KernelParam,
    MemRefType,
    RecurrenceStepOp,
    ScalarType,
    StructurePruneOp,
    TensorType,
    TileMatmulOp,
    ValueType,
    ZeroTensorOp,
    normalize_dtype,
    resolve_matmul_dtype,
    validate_epilogue,
    validate_grouped_offsets,
    validate_implicit_conv_map,
    validate_recurrence,
    validate_structure,
    validate_target,
)
from .triton_api import cdiv, constexpr as ConstexprWrapper

_TRITON_NS = frozenset({"tl", "triton", "language"})
_TILELANG_NS = frozenset({"T", "tilelang"})
_EXT_NS = frozenset({"tlx", "tx", "tle", "T", "tilelang"})


@dataclass
class _ConstVal:
    value: Any


@dataclass
class _ShapeVal:
    shape: tuple[int, ...]
    offsets: tuple[Any, ...] | None = None


@dataclass
class _PtrTileVal:
    param_name: str
    shape: tuple[int, ...] | None = None
    dtype: str | None = None
    offsets: tuple[Any, ...] | None = None


@dataclass
class _ProgramIdVal:
    axis: int


@dataclass(frozen=True)
class _IndexExprVal:
    op: str  # "add", "sub", "mul"
    lhs: Any
    rhs: Any


@dataclass
class _SSAVal:
    name: str
    type: ValueType


@dataclass
class _BufferVal:
    type: TensorType
    ssa: str | None = None


@dataclass(frozen=True)
class _StructureContract:
    kind: str
    diag_offset: int
    mask_source: str
    pruned: bool = False


_EnvVal = (
    _ConstVal
    | _ShapeVal
    | _PtrTileVal
    | _ProgramIdVal
    | _IndexExprVal
    | _SSAVal
    | _BufferVal
    | _StructureContract
)


def _broadcast_shapes(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    rank = max(len(a), len(b))
    pa = (1,) * (rank - len(a)) + a
    pb = (1,) * (rank - len(b)) + b
    out: list[int] = []
    for da, db in zip(pa, pb):
        if da == db:
            out.append(da)
        elif da == 1:
            out.append(db)
        elif db == 1:
            out.append(da)
        else:
            raise DSLValidationError(f"Incompatible broadcast shapes {a} and {b}")
    return tuple(out)


def _call_target(node: ast.Call) -> tuple[str | None, str]:
    func = node.func
    if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
        return func.value.id, func.attr
    if isinstance(func, ast.Name):
        return None, func.id
    if isinstance(func, ast.Attribute):
        return "__method__", func.attr
    raise DSLCompilationError(f"Unsupported call expression: {ast.dump(node)}")


def _is_constexpr_annotation(ann: ast.expr | None) -> bool:
    if ann is None:
        return False
    if isinstance(ann, ast.Name) and ann.id == "constexpr":
        return True
    if (
        isinstance(ann, ast.Attribute)
        and isinstance(ann.value, ast.Name)
        and ann.value.id in (_TRITON_NS | _TILELANG_NS)
        and ann.attr == "constexpr"
    ):
        return True
    return False


def _extract_subscript_base_name(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Subscript):
        return _extract_subscript_base_name(node.value)
    return None


def _collect_modified_names(stmts: Sequence[ast.stmt]) -> set[str]:
    """Collect variable names updated inside a block (assignments and mutating TileLang calls)."""
    modified: set[str] = set()

    def _visit_target(target: ast.expr) -> None:
        if isinstance(target, ast.Name):
            modified.add(target.id)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for elt in target.elts:
                _visit_target(elt)

    for stmt in stmts:
        for sub in ast.walk(stmt):
            if isinstance(sub, ast.Assign):
                for tgt in sub.targets:
                    _visit_target(tgt)
            elif isinstance(sub, ast.AugAssign):
                _visit_target(sub.target)
            elif isinstance(sub, ast.AnnAssign):
                _visit_target(sub.target)
            elif isinstance(sub, ast.Call):
                ns, name = _call_target(sub)
                if ns in _TILELANG_NS and name == "gemm":
                    c_arg: ast.expr | None = None
                    if len(sub.args) >= 3:
                        c_arg = sub.args[2]
                    else:
                        for kw in sub.keywords:
                            if kw.arg == "C":
                                c_arg = kw.value
                    if isinstance(c_arg, ast.Name):
                        modified.add(c_arg.id)
                elif ns in _TILELANG_NS and name == "copy":
                    dst_arg: ast.expr | None = None
                    if len(sub.args) >= 2:
                        dst_arg = sub.args[1]
                    else:
                        for kw in sub.keywords:
                            if kw.arg == "dst":
                                dst_arg = kw.value
                    if isinstance(dst_arg, ast.Name):
                        modified.add(dst_arg.id)
                elif ns in _TILELANG_NS and name in ("clear", "fill"):
                    buf_arg: ast.expr | None = None
                    if len(sub.args) >= 1:
                        buf_arg = sub.args[0]
                    else:
                        for kw in sub.keywords:
                            if kw.arg == "buf":
                                buf_arg = kw.value
                    if isinstance(buf_arg, ast.Name):
                        modified.add(buf_arg.id)
    return modified


class _ASTLowerer:
    """Lowers a single Triton+tlx or TileLang+T/tx FunctionDef AST into canonical KernelIR."""

    def __init__(
        self,
        func_def: ast.FunctionDef,
        *,
        constexprs: dict[str, Any],
        dtypes: dict[str, Any] | None = None,
        target: str | None = None,
        func_name: str | None = None,
        frontend: str = "triton",
    ) -> None:
        self.func_def = func_def
        self.frontend = frontend
        self.func_name = func_name or func_def.name
        self.target = validate_target(target) if target is not None else None

        self.const_env: dict[str, Any] = {}
        self.env: dict[str, _EnvVal] = {}
        self.param_order: list[str] = []
        self.param_dtypes: dict[str, str] = {}
        self.param_memrefs: dict[str, MemRefType] = {}

        if dtypes:
            for k, v in dtypes.items():
                self.param_dtypes[k] = normalize_dtype(v)

        # Canonical input parameter registry: key -> (KernelParam, sort_rank)
        self._input_params: dict[str, tuple[KernelParam, tuple[int, int]]] = {}
        self._implicit_param_counter = 0

        # Hoisted deduplicated constants at function entry
        self._index_consts: dict[int, ConstIndexOp] = {}
        self._zero_consts: dict[TensorType, ZeroTensorOp] = {}

        # Internal SSA name generator (canonicalized in final pass)
        self._ssa_counter = 0

        # Active structural sparsity contract
        self._active_structure: _StructureContract | None = None

        # Outputs & live guard tracking
        self._stored_outputs: list[_SSAVal] = []
        self._explicit_returns: list[_SSAVal] = []
        self._guard_results: list[_SSAVal] = []
        self._conv_bound_results: list[_SSAVal] = []
        self._used_guards: set[str] = set()
        self._active_loop_ivs: set[str] = set()

        self._bind_signature(constexprs)

    def _fresh_ssa(self, prefix: str = "v") -> str:
        name = f"%{prefix}{self._ssa_counter}"
        self._ssa_counter += 1
        return name

    def _get_const_index(self, value: int) -> str:
        if isinstance(value, bool) or not isinstance(value, int):
            raise DSLValidationError(f"Index constant must be an int, got {value!r}")
        if value not in self._index_consts:
            res = self._fresh_ssa("cidx")
            self._index_consts[value] = ConstIndexOp(result=res, value=value)
        return self._index_consts[value].result

    def _get_zero_tensor(self, tensor_type: TensorType) -> str:
        if tensor_type not in self._zero_consts:
            res = self._fresh_ssa("zero")
            self._zero_consts[tensor_type] = ZeroTensorOp(result=res, tensor_type=tensor_type)
        return self._zero_consts[tensor_type].result

    def _bind_signature(self, raw_constexprs: dict[str, Any]) -> None:
        args = self.func_def.args.args
        defaults = self.func_def.args.defaults
        num_no_default = len(args) - len(defaults)
        default_map: dict[str, ast.expr] = {}
        for idx, default_expr in enumerate(defaults):
            default_map[args[num_no_default + idx].arg] = default_expr

        # Unwrap constexpr wrapper values passed by caller
        supplied: dict[str, Any] = {}
        for k, v in raw_constexprs.items():
            supplied[k] = v.value if isinstance(v, ConstexprWrapper) else v

        for arg in args:
            name = arg.arg
            ann = arg.annotation
            if _is_constexpr_annotation(ann):
                if name in supplied:
                    val = supplied[name]
                elif name in default_map:
                    val = self._eval_const_expr(default_map[name])
                else:
                    raise DSLValidationError(
                        f"Missing required constexpr parameter '{name}' for kernel '{self.func_name}'"
                    )
                self.const_env[name] = val
                self.env[name] = _ConstVal(val)
                continue

            if name in supplied:
                val = supplied[name]
                self.const_env[name] = val
                self.env[name] = _ConstVal(val)
                continue

            if name in default_map:
                val = self._eval_const_expr(default_map[name])
                self.const_env[name] = val
                self.env[name] = _ConstVal(val)
                continue

            # Parse optional TileLang T.Tensor / T.MemRef parameter annotation
            if isinstance(ann, ast.Call):
                ns, callee = _call_target(ann)
                if ns in (_TILELANG_NS | _TRITON_NS) and callee == "Tensor":
                    if len(ann.args) < 2:
                        raise DSLValidationError(
                            f"T.Tensor annotation on '{name}' requires (shape, dtype)"
                        )
                    dtype_val = self._eval_const_expr(ann.args[1])
                    self.param_dtypes[name] = normalize_dtype(dtype_val)
                elif ns in (_TILELANG_NS | _TRITON_NS) and callee == "MemRef":
                    if len(ann.args) < 2:
                        raise DSLValidationError(
                            f"T.MemRef annotation on '{name}' requires (shape, dtype)"
                        )
                    shape_raw = self._eval_shape_annotation(ann.args[0])
                    dtype_val = self._eval_const_expr(ann.args[1])
                    self.param_memrefs[name] = MemRefType(shape_raw, normalize_dtype(dtype_val))

            self.param_order.append(name)
            self.env[name] = _PtrTileVal(
                param_name=name,
                shape=None,
                dtype=self.param_dtypes.get(name),
            )

        # Register any extra constexprs supplied by caller (useful for symbolic M/N/K in T.Tensor)
        for k, v in supplied.items():
            if k not in self.const_env:
                self.const_env[k] = v

    def _eval_shape_annotation(self, node: ast.expr) -> tuple[int, ...]:
        if isinstance(node, (ast.Tuple, ast.List)):
            dims: list[int] = []
            for elt in node.elts:
                val = self._eval_const_expr(elt, allow_symbolic_str=True)
                if isinstance(val, str):
                    if val in self.const_env and isinstance(self.const_env[val], int):
                        dims.append(self.const_env[val])
                    else:
                        dims.append(-1)
                else:
                    dims.append(val)
            return tuple(dims)
        val = self._eval_const_expr(node, allow_symbolic_str=True)
        if isinstance(val, int):
            return (val,)
        raise DSLValidationError(f"Invalid shape annotation: {ast.dump(node)}")

    def _eval_const_expr(self, node: ast.expr, *, allow_symbolic_str: bool = False) -> Any:
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in self.const_env:
                return self.const_env[node.id]
            val = self.env.get(node.id)
            if isinstance(val, _ConstVal):
                return val.value
            if allow_symbolic_str:
                return node.id
            raise DSLValidationError(
                f"Expected compile-time constant expression, got unbound symbol '{node.id}'"
            )
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            if node.value.id in (_TRITON_NS | _TILELANG_NS):
                return normalize_dtype(node.attr)
            raise DSLValidationError(
                f"Unsupported constant attribute '{node.value.id}.{node.attr}'"
            )
        if isinstance(node, ast.UnaryOp):
            operand = self._eval_const_expr(node.operand)
            if isinstance(node.op, ast.USub):
                return -operand
            if isinstance(node.op, ast.UAdd):
                return +operand
            if isinstance(node.op, ast.Not):
                return not operand
            raise DSLValidationError(f"Unsupported unary op in constant expr: {type(node.op).__name__}")
        if isinstance(node, ast.BinOp):
            left = self._eval_const_expr(node.left)
            right = self._eval_const_expr(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.FloorDiv):
                if right == 0:
                    raise DSLValidationError("Division by zero in constexpr expression")
                return left // right
            if isinstance(node.op, ast.Div):
                if right == 0:
                    raise DSLValidationError("Division by zero in constexpr expression")
                return left / right
            if isinstance(node.op, ast.Mod):
                if right == 0:
                    raise DSLValidationError("Modulo by zero in constexpr expression")
                return left % right
            if isinstance(node.op, ast.LShift):
                return left << right
            if isinstance(node.op, ast.RShift):
                return left >> right
            raise DSLValidationError(f"Unsupported binary op in constant expr: {type(node.op).__name__}")
        if isinstance(node, ast.Tuple):
            return tuple(self._eval_const_expr(e, allow_symbolic_str=allow_symbolic_str) for e in node.elts)
        if isinstance(node, ast.List):
            return [self._eval_const_expr(e, allow_symbolic_str=allow_symbolic_str) for e in node.elts]
        if isinstance(node, ast.Call):
            ns, callee = _call_target(node)
            if (ns in (_TRITON_NS | _TILELANG_NS) or ns is None) and callee in ("cdiv", "ceildiv"):
                if len(node.args) != 2:
                    raise DSLValidationError(f"{callee} expects exactly 2 arguments")
                x = self._eval_const_expr(node.args[0])
                y = self._eval_const_expr(node.args[1])
                return cdiv(x, y)
            if ns is None and callee == "float" and len(node.args) == 1:
                return float(self._eval_const_expr(node.args[0]))
            if ns is None and callee == "int" and len(node.args) == 1:
                return int(self._eval_const_expr(node.args[0]))
        raise DSLValidationError(
            f"Expression is not a compile-time constant: {ast.unparse(node)}"
        )

    def _register_input_param(
        self,
        key: str,
        val_type: ValueType,
        *,
        param_name: str | None = None,
        category: int = 0,
    ) -> _SSAVal:
        if key in self._input_params:
            existing, _ = self._input_params[key]
            if existing.type != val_type:
                raise DSLValidationError(
                    f"Parameter '{key}' referenced with conflicting types: "
                    f"{existing.type.to_mlir()} vs {val_type.to_mlir()}"
                )
            return _SSAVal(existing.name, existing.type)

        ssa = self._fresh_ssa("in")
        if param_name is not None and param_name in self.param_order:
            rank = (0, self.param_order.index(param_name))
        else:
            rank = (category + 1, self._implicit_param_counter)
            self._implicit_param_counter += 1
        self._input_params[key] = (KernelParam(name=ssa, type=val_type), rank)
        return _SSAVal(ssa, val_type)

    def _require_ssa_tensor(self, val: _EnvVal, context: str) -> _SSAVal:
        if isinstance(val, _BufferVal):
            if val.ssa is None:
                raise DSLValidationError(
                    f"Buffer used in {context} before being initialized via T.copy or T.clear"
                )
            return _SSAVal(val.ssa, val.type)
        if isinstance(val, _SSAVal) and isinstance(val.type, TensorType):
            return val
        raise DSLValidationError(f"{context} expects a tensor operand, got {val!r}")

    def _materialize_index_val(
        self, val: _EnvVal, default_implicit_key: str, ops: list[IROp]
    ) -> str:
        if isinstance(val, _SSAVal) and val.type == ScalarType("index"):
            return val.name
        if isinstance(val, _ConstVal) and isinstance(val.value, int) and not isinstance(val.value, bool):
            return self._get_const_index(val.value)
        if isinstance(val, _ProgramIdVal):
            return self._register_input_param(
                f"__implicit_{default_implicit_key}",
                ScalarType("index"),
                category=1,
            ).name
        if isinstance(val, _IndexExprVal):
            lhs_ssa = self._materialize_index_val(val.lhs, default_implicit_key, ops)
            rhs_ssa = self._materialize_index_val(val.rhs, default_implicit_key, ops)
            res = self._fresh_ssa("idx")
            ops.append(BinaryIndexOp(result=res, op=val.op, lhs=lhs_ssa, rhs=rhs_ssa))
            return res
        if isinstance(val, _PtrTileVal):
            return self._register_input_param(
                f"__idx_{val.param_name}",
                ScalarType("index"),
                param_name=val.param_name,
                category=1,
            ).name
        raise DSLValidationError(
            f"Expected index operand for {default_implicit_key}, got {val!r}"
        )

    def _resolve_index_operand(
        self, node: ast.expr, default_implicit_key: str, ops: list[IROp]
    ) -> str:
        val = self._eval_expr(node, ops)
        return self._materialize_index_val(val, default_implicit_key, ops)

    def _eval_expr(self, node: ast.expr, ops: list[IROp]) -> _EnvVal:
        if isinstance(node, ast.Constant):
            return _ConstVal(node.value)

        if isinstance(node, ast.Name):
            if node.id in self.env:
                return self.env[node.id]
            if node.id in self.const_env:
                return _ConstVal(self.const_env[node.id])
            raise DSLValidationError(f"Undefined symbol '{node.id}' in kernel '{self.func_name}'")

        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            if node.value.id in (_TRITON_NS | _TILELANG_NS):
                return _ConstVal(normalize_dtype(node.attr))

        if isinstance(node, ast.Subscript):
            # Handle Triton slice broadcasting: offs_m[:, None], offs_k[None, :]
            base = self._eval_expr(node.value, ops)
            if isinstance(base, _ShapeVal):
                return self._eval_shape_subscript(base, node.slice)
            if isinstance(base, _PtrTileVal):
                return base
            raise DSLCompilationError(f"Unsupported subscript: {ast.unparse(node)}")

        if isinstance(node, ast.UnaryOp):
            operand = self._eval_expr(node.operand, ops)
            if isinstance(operand, _ConstVal):
                return _ConstVal(self._eval_const_expr(node))
            if isinstance(operand, _ShapeVal):
                return operand
            raise DSLCompilationError(f"Unsupported unary op on {operand!r}: {ast.unparse(node)}")

        if isinstance(node, ast.BinOp):
            lhs = self._eval_expr(node.left, ops)
            rhs = self._eval_expr(node.right, ops)
            return self._eval_binop(node.op, lhs, rhs, ops)

        if isinstance(node, ast.Compare):
            if len(node.ops) != 1 or len(node.comparators) != 1:
                raise DSLCompilationError(
                    f"Chained comparisons are not supported in kernel AST: {ast.unparse(node)}"
                )
            lhs = self._eval_expr(node.left, ops)
            rhs = self._eval_expr(node.comparators[0], ops)
            if isinstance(lhs, _ConstVal) and isinstance(rhs, _ConstVal):
                return _ConstVal(self._eval_const_compare(node.ops[0], lhs.value, rhs.value))
            if isinstance(lhs, _ShapeVal) or isinstance(rhs, _ShapeVal):
                lshape = lhs.shape if isinstance(lhs, _ShapeVal) else None
                rshape = rhs.shape if isinstance(rhs, _ShapeVal) else None
                if lshape is not None and rshape is not None:
                    return _ShapeVal(_broadcast_shapes(lshape, rshape))
                if lshape is not None and self._is_scalar_index_val(rhs):
                    return _ShapeVal(lshape)
                if rshape is not None and self._is_scalar_index_val(lhs):
                    return _ShapeVal(rshape)
            raise DSLCompilationError(
                f"Unsupported runtime comparison in TenonHL AST: {ast.unparse(node)}"
            )

        if isinstance(node, ast.BoolOp):
            vals = [self._eval_expr(v, ops) for v in node.values]
            if all(isinstance(v, _ConstVal) for v in vals):
                bools = [bool(v.value) for v in vals]  # type: ignore[union-attr]
                return _ConstVal(all(bools) if isinstance(node.op, ast.And) else any(bools))
            if all(isinstance(v, _ShapeVal) for v in vals):
                acc_shape = vals[0].shape  # type: ignore[union-attr]
                for v in vals[1:]:
                    acc_shape = _broadcast_shapes(acc_shape, v.shape)  # type: ignore[union-attr]
                return _ShapeVal(acc_shape)
            raise DSLCompilationError(
                f"Unsupported boolean op on mixed/runtime operands: {ast.unparse(node)}"
            )

        if isinstance(node, ast.Call):
            return self._eval_call(node, ops)

        if isinstance(node, (ast.Tuple, ast.List)):
            return _ConstVal(self._eval_const_expr(node))

        raise DSLCompilationError(f"Unsupported expression in kernel AST: {ast.unparse(node)}")

    def _eval_const_compare(self, op: ast.cmpop, a: Any, b: Any) -> bool:
        if isinstance(op, ast.Eq):
            return bool(a == b)
        if isinstance(op, ast.NotEq):
            return bool(a != b)
        if isinstance(op, ast.Lt):
            return bool(a < b)
        if isinstance(op, ast.LtE):
            return bool(a <= b)
        if isinstance(op, ast.Gt):
            return bool(a > b)
        if isinstance(op, ast.GtE):
            return bool(a >= b)
        raise DSLCompilationError(f"Unsupported comparison op: {type(op).__name__}")

    def _extract_shape(self, val: _EnvVal) -> tuple[int, ...] | None:
        if isinstance(val, _ShapeVal):
            return val.shape
        if isinstance(val, _PtrTileVal):
            return val.shape
        if isinstance(val, _SSAVal) and isinstance(val.type, TensorType):
            return val.type.shape
        if isinstance(val, _BufferVal):
            return val.type.shape
        return None

    def _eval_shape_subscript(self, base: _ShapeVal, slc: ast.expr) -> _ShapeVal:
        elts = slc.elts if isinstance(slc, ast.Tuple) else [slc]
        base_offs = base.offsets if base.offsets is not None else (None,) * len(base.shape)
        new_dims: list[int] = []
        new_offs: list[Any] = []
        src_idx = 0
        for elt in elts:
            if isinstance(elt, ast.Constant) and elt.value is None:
                new_dims.append(1)
                new_offs.append(None)
            elif isinstance(elt, ast.Slice):
                if src_idx < len(base.shape):
                    new_dims.append(base.shape[src_idx])
                    new_offs.append(base_offs[src_idx])
                    src_idx += 1
                else:
                    raise DSLValidationError(f"Too many slice dimensions for shape {base.shape}")
            else:
                src_idx += 1
        while src_idx < len(base.shape):
            new_dims.append(base.shape[src_idx])
            new_offs.append(base_offs[src_idx])
            src_idx += 1
        return _ShapeVal(tuple(new_dims), tuple(new_offs))

    @staticmethod
    def _broadcast_axis_offsets(
        shape_a: tuple[int, ...],
        offs_a: tuple[Any, ...] | None,
        shape_b: tuple[int, ...],
        offs_b: tuple[Any, ...] | None,
        op: ast.operator,
    ) -> tuple[Any, ...] | None:
        if offs_a is None and offs_b is None:
            return None
        rank = max(len(shape_a), len(shape_b))
        pa = (1,) * (rank - len(shape_a)) + shape_a
        pb = (1,) * (rank - len(shape_b)) + shape_b
        oa = (None,) * (rank - len(shape_a)) + (offs_a if offs_a is not None else (None,) * len(shape_a))
        ob = (None,) * (rank - len(shape_b)) + (offs_b if offs_b is not None else (None,) * len(shape_b))
        merged: list[Any] = []
        for da, va, db, vb in zip(pa, oa, pb, ob):
            if va is None:
                merged.append(vb)
            elif vb is None:
                merged.append(va)
            elif da == 1 and db > 1:
                merged.append(vb)
            elif db == 1 and da > 1:
                merged.append(va)
            elif isinstance(op, ast.Add):
                merged.append(_IndexExprVal("add", va, vb))
            elif isinstance(op, ast.Sub):
                merged.append(_IndexExprVal("sub", va, vb))
            else:
                merged.append(va)
        return tuple(merged)

    def _contains_loop_iv(self, val: Any) -> bool:
        if val is None:
            return False
        if isinstance(val, _SSAVal):
            return val.name in self._active_loop_ivs
        if isinstance(val, _IndexExprVal):
            return self._contains_loop_iv(val.lhs) or self._contains_loop_iv(val.rhs)
        return False

    def _load_tile_from_param(
        self,
        param_name: str,
        ttype: TensorType,
        axis_offsets: tuple[Any, ...] | None,
        ops: list[IROp],
    ) -> _SSAVal:
        if axis_offsets is None or len(axis_offsets) != len(ttype.shape):
            return self._register_input_param(param_name, ttype, param_name=param_name)
        loop_axes = {
            i for i, off in enumerate(axis_offsets) if off is not None and self._contains_loop_iv(off)
        }
        if not loop_axes:
            return self._register_input_param(param_name, ttype, param_name=param_name)

        panel_shape = tuple(-1 if i in loop_axes else d for i, d in enumerate(ttype.shape))
        panel_type = TensorType(panel_shape, ttype.dtype)
        panel_ssa = self._register_input_param(param_name, panel_type, param_name=param_name)
        slice_offsets: list[str | int] = []
        for i in range(len(ttype.shape)):
            if i in loop_axes:
                slice_offsets.append(
                    self._materialize_index_val(axis_offsets[i], f"slice_off_{i}", ops)
                )
            else:
                slice_offsets.append(0)
        tile_ssa = self._fresh_ssa("tile")
        ops.append(
            ExtractSliceOp(
                result=tile_ssa,
                source=panel_ssa.name,
                offsets=tuple(slice_offsets),
                sizes=ttype.shape,
                strides=(1,) * len(ttype.shape),
                src_type=panel_type,
                dst_type=ttype,
            )
        )
        return _SSAVal(tile_ssa, ttype)

    def _is_scalar_index_val(self, val: _EnvVal) -> bool:
        if isinstance(val, (_ProgramIdVal, _IndexExprVal)):
            return True
        if isinstance(val, _SSAVal) and val.type == ScalarType("index"):
            return True
        if isinstance(val, _ConstVal) and isinstance(val.value, int) and not isinstance(val.value, bool):
            return True
        return False

    def _eval_binop(self, op: ast.operator, lhs: _EnvVal, rhs: _EnvVal, ops: list[IROp]) -> _EnvVal:
        # Both compile-time constants
        if isinstance(lhs, _ConstVal) and isinstance(rhs, _ConstVal):
            if isinstance(op, ast.Add):
                return _ConstVal(lhs.value + rhs.value)
            if isinstance(op, ast.Sub):
                return _ConstVal(lhs.value - rhs.value)
            if isinstance(op, ast.Mult):
                return _ConstVal(lhs.value * rhs.value)
            if isinstance(op, ast.FloorDiv):
                if rhs.value == 0:
                    raise DSLValidationError("Division by zero in constant expression")
                return _ConstVal(lhs.value // rhs.value)
            if isinstance(op, ast.Div):
                if rhs.value == 0:
                    raise DSLValidationError("Division by zero in constant expression")
                return _ConstVal(lhs.value / rhs.value)
            if isinstance(op, ast.Mod):
                if rhs.value == 0:
                    raise DSLValidationError("Modulo by zero in constant expression")
                return _ConstVal(lhs.value % rhs.value)
            raise DSLCompilationError(
                f"Unsupported binary op '{type(op).__name__}' on constants ({lhs.value!r}, {rhs.value!r})"
            )

        # Pointer + offset arithmetic (Triton addressing)
        if isinstance(lhs, _PtrTileVal) or isinstance(rhs, _PtrTileVal):
            if isinstance(lhs, _PtrTileVal) and isinstance(rhs, _PtrTileVal):
                raise DSLCompilationError("Cannot apply binary arithmetic between two pointer tiles")
            if not isinstance(op, (ast.Add, ast.Sub)):
                raise DSLCompilationError(
                    f"Unsupported pointer arithmetic operator '{type(op).__name__}'; only '+' and '-' are allowed"
                )
            ptr = lhs if isinstance(lhs, _PtrTileVal) else rhs
            other = rhs if isinstance(lhs, _PtrTileVal) else lhs
            assert isinstance(ptr, _PtrTileVal)
            if isinstance(other, _ShapeVal):
                if ptr.shape is not None:
                    shape = _broadcast_shapes(ptr.shape, other.shape)
                    offs = self._broadcast_axis_offsets(
                        ptr.shape, ptr.offsets, other.shape, other.offsets, op
                    )
                else:
                    shape = other.shape
                    offs = other.offsets
                return _PtrTileVal(
                    param_name=ptr.param_name, shape=shape, dtype=ptr.dtype, offsets=offs
                )
            if self._is_scalar_index_val(other):
                if self._contains_loop_iv(other):
                    if ptr.shape is not None and len(ptr.shape) == 1:
                        cur = ptr.offsets[0] if ptr.offsets else None
                        if isinstance(op, ast.Add):
                            new_off = other if cur is None else _IndexExprVal("add", cur, other)
                        else:
                            new_off = _IndexExprVal("sub", cur if cur is not None else _ConstVal(0), other)
                        return _PtrTileVal(
                            param_name=ptr.param_name,
                            shape=ptr.shape,
                            dtype=ptr.dtype,
                            offsets=(new_off,),
                        )
                    raise DSLCompilationError(
                        f"Loop-varying scalar offset added directly to pointer '{ptr.param_name}' "
                        f"cannot be mapped unambiguously to a tile axis; add the loop offset to the "
                        f"1D axis index vector (e.g. offs_k = k * BLOCK_K + tl.arange(0, BLOCK_K))."
                    )
                return _PtrTileVal(
                    param_name=ptr.param_name,
                    shape=ptr.shape,
                    dtype=ptr.dtype,
                    offsets=ptr.offsets,
                )
            raise DSLCompilationError(
                f"Unsupported pointer offset operand {other!r} for pointer '{ptr.param_name}'"
            )

        # Tensor + Tensor elementwise arithmetic
        lhs_t = lhs if isinstance(lhs, _SSAVal) and isinstance(lhs.type, TensorType) else (
            _SSAVal(lhs.ssa, lhs.type) if isinstance(lhs, _BufferVal) and lhs.ssa else None
        )
        rhs_t = rhs if isinstance(rhs, _SSAVal) and isinstance(rhs.type, TensorType) else (
            _SSAVal(rhs.ssa, rhs.type) if isinstance(rhs, _BufferVal) and rhs.ssa else None
        )
        if lhs_t is not None and rhs_t is not None:
            if lhs_t.type != rhs_t.type:
                raise DSLValidationError(
                    f"Elementwise tensor op type mismatch: {lhs_t.type.to_mlir()} vs {rhs_t.type.to_mlir()}"
                )
            op_map = {ast.Add: "add", ast.Sub: "sub", ast.Mult: "mul"}
            op_name = op_map.get(type(op))
            if op_name is None:
                raise DSLCompilationError(f"Unsupported tensor binary op: {type(op).__name__}")
            assert isinstance(lhs_t.type, TensorType)
            res = self._fresh_ssa("ew")
            ops.append(BinaryTensorOp(res, op_name, lhs_t.name, rhs_t.name, lhs_t.type))
            return _SSAVal(res, lhs_t.type)
        if lhs_t is not None or rhs_t is not None:
            raise DSLCompilationError(
                f"Unsupported mixed tensor/non-tensor binary op '{type(op).__name__}': ({lhs!r}, {rhs!r})"
            )

        # Shape arithmetic (offset broadcasting for Triton pointer index vectors)
        if isinstance(lhs, _ShapeVal) or isinstance(rhs, _ShapeVal):
            if isinstance(lhs, _ShapeVal) and isinstance(rhs, _ShapeVal):
                shape = _broadcast_shapes(lhs.shape, rhs.shape)
                offs = self._broadcast_axis_offsets(
                    lhs.shape, lhs.offsets, rhs.shape, rhs.offsets, op
                )
                return _ShapeVal(shape, offs)
            shape_side = lhs if isinstance(lhs, _ShapeVal) else rhs
            scalar_side = rhs if isinstance(lhs, _ShapeVal) else lhs
            assert isinstance(shape_side, _ShapeVal)
            if self._is_scalar_index_val(scalar_side):
                if isinstance(op, (ast.Add, ast.Sub)):
                    non_unit_axes = [i for i, d in enumerate(shape_side.shape) if d > 1]
                    target_axis = 0 if len(shape_side.shape) == 1 else (non_unit_axes[0] if len(non_unit_axes) == 1 else None)
                    if target_axis is not None:
                        base_offs = list(
                            shape_side.offsets
                            if shape_side.offsets is not None
                            else (None,) * len(shape_side.shape)
                        )
                        cur = base_offs[target_axis]
                        if isinstance(op, ast.Add):
                            base_offs[target_axis] = (
                                scalar_side if cur is None else _IndexExprVal("add", cur, scalar_side)
                            )
                        elif isinstance(lhs, _ShapeVal):
                            base_offs[target_axis] = _IndexExprVal(
                                "sub", cur if cur is not None else _ConstVal(0), scalar_side
                            )
                        elif self._contains_loop_iv(scalar_side):
                            raise DSLCompilationError(
                                "Reversed subtraction (scalar - tile_offset) with loop-varying offset "
                                "implies stride -1 and cannot lower to unit-stride tensor.extract_slice."
                            )
                        return _ShapeVal(shape_side.shape, tuple(base_offs))
                    if self._contains_loop_iv(scalar_side):
                        raise DSLCompilationError(
                            f"Loop-varying scalar offset added to multi-dimensional tile shape {shape_side.shape} "
                            f"is ambiguous; apply the loop offset to the 1D axis vector before broadcasting."
                        )
                # Stride multiplication (e.g. offs_m[:, None] * K) preserves logical tile offsets.
                return _ShapeVal(shape_side.shape, shape_side.offsets)
            raise DSLCompilationError(
                f"Unsupported offset-shape binary operand: ({lhs!r}, {rhs!r})"
            )

        # Index/program_id scalar arithmetic -> tracked lazily as _IndexExprVal and
        # materialized to real arith.addi/subi/muli when consumed as an index operand.
        if self._is_scalar_index_val(lhs) and self._is_scalar_index_val(rhs):
            idx_op_map = {ast.Add: "add", ast.Sub: "sub", ast.Mult: "mul"}
            idx_op = idx_op_map.get(type(op))
            if idx_op is None:
                raise DSLCompilationError(
                    f"Unsupported index arithmetic operator '{type(op).__name__}'; "
                    f"supported: +, -, *"
                )
            return _IndexExprVal(op=idx_op, lhs=lhs, rhs=rhs)

        raise DSLCompilationError(
            f"Unsupported binary operation '{type(op).__name__}' between {lhs!r} and {rhs!r}"
        )

    def _eval_call(self, node: ast.Call, ops: list[IROp]) -> _EnvVal:
        ns, callee = _call_target(node)

        # Method call: tensor.to(tl.float16)
        if ns == "__method__" and callee == "to":
            assert isinstance(node.func, ast.Attribute)
            operand = self._eval_expr(node.func.value, ops)
            if len(node.args) != 1:
                raise DSLValidationError("tensor.to() expects exactly 1 dtype argument")
            dst_dtype = normalize_dtype(self._eval_const_expr(node.args[0]))
            return self._emit_cast(operand, dst_dtype, ops)

        # ------------------------------------------------------------------
        # TLE/TIRx-style extensions (shared across tlx.*, tx.*, tle.*, T.*)
        # ------------------------------------------------------------------
        if ns in _EXT_NS and callee == "structure":
            return self._lower_structure_call(node)
        if ns in _EXT_NS and callee == "recurrence":
            return self._lower_recurrence_call(node, ops)
        if ns in _EXT_NS and callee == "grouped_offsets":
            return self._lower_grouped_offsets_call(node, ops)
        if ns in _EXT_NS and callee == "epilogue":
            return self._lower_epilogue_call(node, ops)
        if ns in _EXT_NS and callee == "implicit_conv_map":
            return self._lower_implicit_conv_map_call(node, ops)

        # ------------------------------------------------------------------
        # Triton-base operations (tl.*)
        # ------------------------------------------------------------------
        if ns in _TRITON_NS:
            if callee == "cdiv":
                return _ConstVal(self._eval_const_expr(node))
            if callee == "program_id":
                if len(node.args) != 1:
                    raise DSLValidationError("tl.program_id expects exactly 1 axis argument")
                axis = self._eval_const_expr(node.args[0])
                if isinstance(axis, bool) or not isinstance(axis, int) or axis not in (0, 1, 2):
                    raise DSLValidationError(f"tl.program_id axis must be 0, 1, or 2, got {axis!r}")
                return _ProgramIdVal(axis)
            if callee == "arange":
                if len(node.args) != 2:
                    raise DSLValidationError("tl.arange expects (start, end)")
                start = self._eval_const_expr(node.args[0])
                end = self._eval_const_expr(node.args[1])
                if (
                    isinstance(start, bool)
                    or isinstance(end, bool)
                    or not isinstance(start, int)
                    or not isinstance(end, int)
                    or end <= start
                ):
                    raise DSLValidationError(f"tl.arange requires integer end > start, got ({start}, {end})")
                return _ShapeVal((end - start,))
            if callee == "zeros":
                return self._lower_zeros_call(node)
            if callee == "load":
                return self._lower_triton_load(node, ops)
            if callee == "store":
                return self._lower_triton_store(node, ops)
            if callee == "dot":
                return self._lower_triton_dot(node, ops)
            if callee == "cast":
                if len(node.args) != 2:
                    raise DSLValidationError("tl.cast expects (tensor, dtype)")
                operand = self._eval_expr(node.args[0], ops)
                dst_dtype = normalize_dtype(self._eval_const_expr(node.args[1]))
                return self._emit_cast(operand, dst_dtype, ops)
            if callee == "where":
                return self._lower_triton_where(node, ops)
            if callee in ("exp", "sum", "max"):
                raise DSLCompilationError(
                    f"Standalone 'tl.{callee}' is not lowered directly to TenonHL; express "
                    f"cross-tile reductions/softmax via 'tlx.recurrence(...)' or post-accumulator "
                    f"elementwise ops via 'tlx.epilogue(..., dag_ops=[...])'."
                )
            raise DSLValidationError(f"Unsupported Triton op 'tl.{callee}'")

        # ------------------------------------------------------------------
        # TileLang-base operations (T.*)
        # ------------------------------------------------------------------
        if ns in _TILELANG_NS:
            if callee in ("ceildiv", "cdiv"):
                return _ConstVal(self._eval_const_expr(node))
            if callee in ("alloc_shared", "alloc_fragment"):
                return self._lower_tilelang_alloc(node, callee)
            if callee in ("clear", "fill"):
                return self._lower_tilelang_clear(node, callee)
            if callee == "copy":
                return self._lower_tilelang_copy(node, ops)
            if callee == "gemm":
                return self._lower_tilelang_gemm(node, ops)
            if callee == "cast":
                if len(node.args) != 2:
                    raise DSLValidationError("T.cast expects (tensor, dtype)")
                operand = self._eval_expr(node.args[0], ops)
                dst_dtype = normalize_dtype(self._eval_const_expr(node.args[1]))
                return self._emit_cast(operand, dst_dtype, ops)
            raise DSLValidationError(f"Unsupported TileLang op 'T.{callee}'")

        raise DSLCompilationError(f"Unsupported function call in kernel AST: {ast.unparse(node)}")

    def _parse_call_kwargs(
        self,
        node: ast.Call,
        positional_names: Sequence[str],
        allowed_names: set[str],
        op_label: str,
    ) -> dict[str, ast.expr]:
        if len(node.args) > len(positional_names):
            raise DSLValidationError(
                f"{op_label} accepts at most {len(positional_names)} positional arguments, "
                f"got {len(node.args)}"
            )
        bound: dict[str, ast.expr] = {}
        for idx, arg_node in enumerate(node.args):
            bound[positional_names[idx]] = arg_node
        for kw in node.keywords:
            if kw.arg is None or kw.arg not in allowed_names:
                raise DSLValidationError(
                    f"{op_label} received unexpected keyword argument '{kw.arg}'"
                )
            if kw.arg in bound:
                raise DSLValidationError(f"{op_label} got multiple values for '{kw.arg}'")
            bound[kw.arg] = kw.value
        return bound

    def _lower_structure_call(self, node: ast.Call) -> _StructureContract:
        bound = self._parse_call_kwargs(
            node,
            ("kind", "diag_offset", "mask_source"),
            {"kind", "diag_offset", "mask_source", "row_tile", "k_tiles"},
            "structure",
        )
        if "kind" not in bound:
            raise DSLValidationError("structure() requires a 'kind' argument")
        kind_raw = self._eval_const_expr(bound["kind"])
        diag_raw = self._eval_const_expr(bound["diag_offset"]) if "diag_offset" in bound else 0
        mask_raw = (
            self._eval_const_expr(bound["mask_source"])
            if "mask_source" in bound
            else "input_structure"
        )
        kind, diag_offset, mask_source = validate_structure(
            kind_raw, diag_offset=diag_raw, mask_source=mask_raw
        )
        contract = _StructureContract(
            kind=kind,
            diag_offset=diag_offset,
            mask_source=mask_source,
            pruned=False,
        )
        self._active_structure = contract
        return contract

    def _lower_recurrence_call(self, node: ast.Call, ops: list[IROp]) -> _SSAVal:
        bound = self._parse_call_kwargs(
            node,
            ("kind", "prev_state", "tile_input", "eps_clamp", "num_iters"),
            {"kind", "prev_state", "tile_input", "eps_clamp", "num_iters"},
            "recurrence",
        )
        for req in ("kind", "prev_state", "tile_input"):
            if req not in bound:
                raise DSLValidationError(f"recurrence() requires '{req}' argument")
        kind_raw = self._eval_const_expr(bound["kind"])
        eps_raw = self._eval_const_expr(bound["eps_clamp"]) if "eps_clamp" in bound else 1e-12
        iters_raw = self._eval_const_expr(bound["num_iters"]) if "num_iters" in bound else 1
        kind, eps_clamp, num_iters = validate_recurrence(
            kind_raw, eps_clamp=eps_raw, num_iters=iters_raw
        )
        prev_val = self._require_ssa_tensor(
            self._eval_expr(bound["prev_state"], ops), "recurrence(prev_state)"
        )
        input_val = self._require_ssa_tensor(
            self._eval_expr(bound["tile_input"], ops), "recurrence(tile_input)"
        )
        assert isinstance(prev_val.type, TensorType) and isinstance(input_val.type, TensorType)
        if prev_val.type != input_val.type:
            raise DSLValidationError(
                f"recurrence operands must have identical tensor types, got "
                f"{prev_val.type.to_mlir()} and {input_val.type.to_mlir()}"
            )
        res = self._fresh_ssa("rec")
        ops.append(
            RecurrenceStepOp(
                result=res,
                prev_state=prev_val.name,
                tile_input=input_val.name,
                state_type=prev_val.type,
                input_type=input_val.type,
                kind=kind,
                eps_clamp=eps_clamp,
                num_iters=num_iters,
            )
        )
        return _SSAVal(res, prev_val.type)

    def _lower_grouped_offsets_call(self, node: ast.Call, ops: list[IROp]) -> _SSAVal:
        bound = self._parse_call_kwargs(
            node,
            ("offsets_ptr", "num_experts", "alignment"),
            {"offsets_ptr", "num_experts", "alignment"},
            "grouped_offsets",
        )
        for req in ("offsets_ptr", "num_experts"):
            if req not in bound:
                raise DSLValidationError(f"grouped_offsets() requires '{req}' argument")
        num_experts_raw = self._eval_const_expr(bound["num_experts"])
        align_raw = self._eval_const_expr(bound["alignment"]) if "alignment" in bound else 16
        num_experts, alignment = validate_grouped_offsets(num_experts_raw, alignment=align_raw)

        offsets_val = self._eval_expr(bound["offsets_ptr"], ops)
        if isinstance(offsets_val, _SSAVal) and isinstance(offsets_val.type, MemRefType):
            memref_ssa = offsets_val
        elif isinstance(offsets_val, _PtrTileVal):
            pname = offsets_val.param_name
            if pname in self.param_memrefs:
                mtype = self.param_memrefs[pname]
            else:
                elem_dtype = self.param_dtypes.get(pname, "i64")
                mtype = MemRefType((num_experts + 1,), elem_dtype)
            memref_ssa = self._register_input_param(pname, mtype, param_name=pname)
        else:
            raise DSLValidationError(
                f"grouped_offsets() expects an offsets pointer/memref parameter, got {offsets_val!r}"
            )
        assert isinstance(memref_ssa.type, MemRefType)
        res = self._fresh_ssa("valid")
        ops.append(
            GroupedOffsetsGuardOp(
                result=res,
                offsets=memref_ssa.name,
                offsets_type=memref_ssa.type,
                num_experts=num_experts,
                alignment=alignment,
            )
        )
        out = _SSAVal(res, ScalarType("i1"))
        self._guard_results.append(out)
        return out

    def _lower_epilogue_call(self, node: ast.Call, ops: list[IROp]) -> _SSAVal:
        bound = self._parse_call_kwargs(
            node,
            ("acc", "dag_ops", "required_sram_bytes"),
            {"acc", "dag_ops", "required_sram_bytes"},
            "epilogue",
        )
        if "acc" not in bound:
            raise DSLValidationError("epilogue() requires 'acc' argument")
        dag_raw = self._eval_const_expr(bound["dag_ops"]) if "dag_ops" in bound else ()
        sram_raw = (
            self._eval_const_expr(bound["required_sram_bytes"])
            if "required_sram_bytes" in bound
            else 0
        )
        dag_ops, required_sram_bytes = validate_epilogue(
            dag_raw, required_sram_bytes=sram_raw
        )
        acc_val = self._require_ssa_tensor(
            self._eval_expr(bound["acc"], ops), "epilogue(acc)"
        )
        assert isinstance(acc_val.type, TensorType)
        res = self._fresh_ssa("epi")
        ops.append(
            EpilogueFuseOp(
                result=res,
                acc=acc_val.name,
                acc_type=acc_val.type,
                dag_ops=dag_ops,
                required_sram_bytes=required_sram_bytes,
            )
        )
        return _SSAVal(res, acc_val.type)

    def _lower_implicit_conv_map_call(self, node: ast.Call, ops: list[IROp]) -> _EnvVal:
        bound = self._parse_call_kwargs(
            node,
            ("idx", "h", "w", "c", "kh", "kw", "stride_h", "stride_w", "pad_h", "pad_w"),
            {"idx", "h", "w", "c", "kh", "kw", "stride_h", "stride_w", "pad_h", "pad_w"},
            "implicit_conv_map",
        )
        for req in ("idx", "h", "w", "c", "kh", "kw"):
            if req not in bound:
                raise DSLValidationError(f"implicit_conv_map() requires '{req}' argument")
        vh, vw, vc, vkh, vkw, vsh, vsw, vph, vpw = validate_implicit_conv_map(
            h=self._eval_const_expr(bound["h"]),
            w=self._eval_const_expr(bound["w"]),
            c=self._eval_const_expr(bound["c"]),
            kh=self._eval_const_expr(bound["kh"]),
            kw=self._eval_const_expr(bound["kw"]),
            stride_h=self._eval_const_expr(bound["stride_h"]) if "stride_h" in bound else 1,
            stride_w=self._eval_const_expr(bound["stride_w"]) if "stride_w" in bound else 1,
            pad_h=self._eval_const_expr(bound["pad_h"]) if "pad_h" in bound else 0,
            pad_w=self._eval_const_expr(bound["pad_w"]) if "pad_w" in bound else 0,
        )
        idx_ssa = self._resolve_index_operand(bound["idx"], "linear_idx", ops)
        in_row = self._fresh_ssa("in_row")
        in_col = self._fresh_ssa("in_col")
        in_bounds = self._fresh_ssa("in_bounds")
        ops.append(
            ImplicitConvMapOp(
                in_row=in_row,
                in_col=in_col,
                in_bounds=in_bounds,
                linear_idx=idx_ssa,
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
        )
        bound_val = _SSAVal(in_bounds, ScalarType("i1"))
        self._conv_bound_results.append(bound_val)
        return _ConstVal(
            (
                _SSAVal(in_row, ScalarType("index")),
                _SSAVal(in_col, ScalarType("index")),
                bound_val,
            )
        )

    def _lower_zeros_call(self, node: ast.Call) -> _SSAVal:
        bound = self._parse_call_kwargs(node, ("shape", "dtype"), {"shape", "dtype"}, "tl.zeros")
        if "shape" not in bound or "dtype" not in bound:
            raise DSLValidationError("tl.zeros requires (shape, dtype)")
        shape_raw = self._eval_const_expr(bound["shape"])
        dtype_raw = self._eval_const_expr(bound["dtype"])
        ttype = TensorType(tuple(shape_raw), normalize_dtype(dtype_raw))
        if any(d < 1 for d in ttype.shape):
            raise DSLValidationError(f"tl.zeros requires positive static shape, got {ttype.shape}")
        return _SSAVal(self._get_zero_tensor(ttype), ttype)

    def _lower_triton_load(self, node: ast.Call, ops: list[IROp]) -> _SSAVal:
        bound = self._parse_call_kwargs(
            node,
            ("pointer", "mask", "other"),
            {"pointer", "mask", "other", "shape", "dtype"},
            "tl.load",
        )
        if "pointer" not in bound:
            raise DSLValidationError("tl.load requires a pointer argument")
        ptr_val = self._eval_expr(bound["pointer"], ops)
        if not isinstance(ptr_val, _PtrTileVal):
            raise DSLValidationError(
                f"tl.load pointer must derive from a kernel pointer parameter, got {ast.unparse(bound['pointer'])}"
            )
        if "shape" in bound:
            shape = tuple(self._eval_const_expr(bound["shape"]))
        elif ptr_val.shape is not None:
            shape = ptr_val.shape
        else:
            raise DSLValidationError(
                f"Cannot infer tile shape for tl.load on '{ptr_val.param_name}'; "
                f"use pointer offset arithmetic with tl.arange or pass shape=(...)"
            )
        if "dtype" in bound:
            dtype = normalize_dtype(self._eval_const_expr(bound["dtype"]))
        elif ptr_val.dtype is not None:
            dtype = ptr_val.dtype
        elif ptr_val.param_name in self.param_dtypes:
            dtype = self.param_dtypes[ptr_val.param_name]
        else:
            dtype = "f16"
        ttype = TensorType(shape, dtype)
        if any(d < 1 for d in ttype.shape):
            raise DSLValidationError(f"tl.load tile shape must be positive static dims, got {ttype.shape}")
        loaded = self._load_tile_from_param(ptr_val.param_name, ttype, ptr_val.offsets, ops)

        if "other" in bound:
            other_val = self._eval_const_expr(bound["other"])
            if other_val is not None:
                if (
                    isinstance(other_val, bool)
                    or not isinstance(other_val, (int, float))
                    or float(other_val) != 0.0
                ):
                    raise DSLValidationError(
                        f"tl.load 'other' only supports zero fallback (0 / 0.0), got {other_val!r}"
                    )

        if "mask" in bound:
            mask_val = self._eval_expr(bound["mask"], ops)
            if isinstance(mask_val, _ConstVal) and mask_val.value is None:
                return loaded
            if isinstance(mask_val, _SSAVal) and mask_val.type == ScalarType("i1"):
                zero_ssa = self._get_zero_tensor(ttype)
                res = self._fresh_ssa("masked_load")
                self._used_guards.add(mask_val.name)
                ops.append(
                    IfOp(
                        condition=mask_val.name,
                        then_body=(),
                        then_yields=(loaded.name,),
                        else_body=(),
                        else_yields=(zero_ssa,),
                        results=(res,),
                        result_types=(ttype,),
                    )
                )
                return _SSAVal(res, ttype)
            if isinstance(mask_val, _ShapeVal):
                _broadcast_shapes(mask_val.shape, ttype.shape)
                return loaded
            raise DSLValidationError(
                f"Unsupported tl.load mask operand: {ast.unparse(bound['mask'])}"
            )
        return loaded

    def _lower_triton_store(self, node: ast.Call, ops: list[IROp]) -> _ConstVal:
        bound = self._parse_call_kwargs(
            node, ("pointer", "value", "mask"), {"pointer", "value", "mask"}, "tl.store"
        )
        if "pointer" not in bound or "value" not in bound:
            raise DSLValidationError("tl.store requires (pointer, value)")
        val = self._require_ssa_tensor(self._eval_expr(bound["value"], ops), "tl.store(value)")
        assert isinstance(val.type, TensorType)
        if "mask" in bound:
            mask_val = self._eval_expr(bound["mask"], ops)
            if isinstance(mask_val, _ConstVal) and mask_val.value is None:
                pass
            elif isinstance(mask_val, _SSAVal) and mask_val.type == ScalarType("i1"):
                zero_ssa = self._get_zero_tensor(val.type)
                res = self._fresh_ssa("masked")
                self._used_guards.add(mask_val.name)
                ops.append(
                    IfOp(
                        condition=mask_val.name,
                        then_body=(),
                        then_yields=(val.name,),
                        else_body=(),
                        else_yields=(zero_ssa,),
                        results=(res,),
                        result_types=(val.type,),
                    )
                )
                val = _SSAVal(res, val.type)
            elif isinstance(mask_val, _ShapeVal):
                _broadcast_shapes(mask_val.shape, val.type.shape)
            else:
                raise DSLValidationError(
                    f"Unsupported tl.store mask operand: {ast.unparse(bound['mask'])}"
                )
        self._stored_outputs.append(val)
        return _ConstVal(None)

    def _lower_triton_dot(self, node: ast.Call, ops: list[IROp]) -> _SSAVal:
        bound = self._parse_call_kwargs(
            node, ("a", "b", "acc", "out_dtype"), {"a", "b", "acc", "out_dtype"}, "tl.dot"
        )
        if "a" not in bound or "b" not in bound:
            raise DSLValidationError("tl.dot requires at least (a, b)")
        a_val = self._require_ssa_tensor(self._eval_expr(bound["a"], ops), "tl.dot(a)")
        b_val = self._require_ssa_tensor(self._eval_expr(bound["b"], ops), "tl.dot(b)")
        assert isinstance(a_val.type, TensorType) and isinstance(b_val.type, TensorType)
        if "acc" in bound:
            c_val = self._require_ssa_tensor(self._eval_expr(bound["acc"], ops), "tl.dot(acc)")
        else:
            if len(a_val.type.shape) != 2 or len(b_val.type.shape) != 2:
                raise DSLValidationError("tl.dot operands must be 2D tiles")
            if "out_dtype" in bound:
                c_dtype = normalize_dtype(self._eval_const_expr(bound["out_dtype"]))
            else:
                c_dtype = "i32" if a_val.type.dtype == "i8" else "f32"
            c_type = TensorType((a_val.type.shape[0], b_val.type.shape[1]), c_dtype)
            c_val = _SSAVal(self._get_zero_tensor(c_type), c_type)
        return self._emit_tile_matmul(a_val, b_val, c_val, ops)

    def _lower_triton_where(self, node: ast.Call, ops: list[IROp]) -> _EnvVal:
        bound = self._parse_call_kwargs(
            node, ("condition", "x", "y"), {"condition", "x", "y"}, "tl.where"
        )
        for req in ("condition", "x", "y"):
            if req not in bound:
                raise DSLValidationError(f"tl.where requires '{req}' argument")
        cond = self._eval_expr(bound["condition"], ops)
        x_val = self._eval_expr(bound["x"], ops)
        y_val = self._eval_expr(bound["y"], ops)
        if isinstance(cond, _SSAVal) and cond.type == ScalarType("i1"):
            xt = self._require_ssa_tensor(x_val, "tl.where(x)")
            yt = self._require_ssa_tensor(y_val, "tl.where(y)")
            if xt.type != yt.type:
                raise DSLValidationError(
                    f"tl.where branch type mismatch: {xt.type.to_mlir()} vs {yt.type.to_mlir()}"
                )
            res = self._fresh_ssa("sel")
            self._used_guards.add(cond.name)
            ops.append(
                IfOp(
                    condition=cond.name,
                    then_body=(),
                    then_yields=(xt.name,),
                    else_body=(),
                    else_yields=(yt.name,),
                    results=(res,),
                    result_types=(xt.type,),
                )
            )
            return _SSAVal(res, xt.type)
        if isinstance(cond, _ConstVal) and isinstance(cond.value, bool):
            return x_val if cond.value else y_val
        raise DSLCompilationError(
            "tl.where() in TenonHL lowering only supports a scalar i1 guard (e.g., from "
            "tlx.grouped_offsets or tlx.implicit_conv_map) or a compile-time constexpr bool; "
            "for tile-level masking/pruning, declare 'tlx.structure(...)' explicitly instead "
            "of output-only tl.where masks."
        )

    def _lower_tilelang_alloc(self, node: ast.Call, callee: str) -> _BufferVal:
        bound = self._parse_call_kwargs(
            node, ("shape", "dtype", "scope"), {"shape", "dtype", "scope"}, f"T.{callee}"
        )
        if "shape" not in bound or "dtype" not in bound:
            raise DSLValidationError(f"T.{callee} requires (shape, dtype)")
        shape_raw = self._eval_const_expr(bound["shape"])
        dtype_raw = self._eval_const_expr(bound["dtype"])
        ttype = TensorType(tuple(shape_raw), normalize_dtype(dtype_raw))
        if any(d < 1 for d in ttype.shape):
            raise DSLValidationError(f"T.{callee} requires positive static shape, got {ttype.shape}")
        return _BufferVal(type=ttype, ssa=None)

    def _lower_tilelang_clear(self, node: ast.Call, callee: str = "clear") -> _ConstVal:
        if len(node.args) < 1 or not isinstance(node.args[0], ast.Name):
            raise DSLValidationError(f"T.{callee} expects a buffer variable name as first arg")
        if callee == "fill":
            if len(node.args) < 2:
                raise DSLValidationError("T.fill expects (buf, value)")
            fill_val = self._eval_const_expr(node.args[1])
            if isinstance(fill_val, bool) or not isinstance(fill_val, (int, float)) or float(fill_val) != 0.0:
                raise DSLValidationError(
                    f"T.fill only supports zero initialization (0 / 0.0) in TenonHL v0.1, got {fill_val!r}"
                )
        buf_name = node.args[0].id
        buf = self.env.get(buf_name)
        if not isinstance(buf, _BufferVal):
            raise DSLValidationError(f"T.{callee} target '{buf_name}' is not an allocated fragment/buffer")
        zero_ssa = self._get_zero_tensor(buf.type)
        self.env[buf_name] = _BufferVal(type=buf.type, ssa=zero_ssa)
        return _ConstVal(None)

    def _lower_tilelang_copy(self, node: ast.Call, ops: list[IROp]) -> _ConstVal:
        if len(node.args) != 2:
            raise DSLValidationError("T.copy expects exactly 2 arguments (src, dst)")
        src_node, dst_node = node.args
        # Case 1: T.copy(global_A[...], A_shared) -> load tile into buffer
        if isinstance(dst_node, ast.Name) and isinstance(self.env.get(dst_node.id), _BufferVal):
            dst_buf = self.env[dst_node.id]
            assert isinstance(dst_buf, _BufferVal)
            src_param = _extract_subscript_base_name(src_node)
            if src_param is None or src_param not in self.param_order:
                # Copy from another local SSA tensor into dst_buf
                src_ssa = self._require_ssa_tensor(self._eval_expr(src_node, ops), "T.copy(src)")
                assert isinstance(src_ssa.type, TensorType)
                self.env[dst_node.id] = _BufferVal(type=src_ssa.type, ssa=src_ssa.name)
                return _ConstVal(None)
            if src_param in self.param_dtypes and self.param_dtypes[src_param] != dst_buf.type.dtype:
                raise DSLValidationError(
                    f"T.copy dtype mismatch: '{src_param}' has dtype '{self.param_dtypes[src_param]}' "
                    f"but buffer '{dst_node.id}' has dtype '{dst_buf.type.dtype}'"
                )
            tile_offsets: tuple[Any, ...] | None = None
            if isinstance(src_node, ast.Subscript):
                slc = src_node.slice
                elts = slc.elts if isinstance(slc, ast.Tuple) else [slc]
                if len(elts) == len(dst_buf.type.shape):
                    parsed_offs: list[Any] = []
                    for e in elts:
                        if isinstance(e, ast.Slice):
                            if e.step is not None:
                                step_val = self._eval_const_expr(e.step)
                                if step_val != 1:
                                    raise DSLCompilationError(
                                        f"T.copy slice step must be 1, got {step_val!r}"
                                    )
                            parsed_offs.append(
                                self._eval_expr(e.lower, ops) if e.lower is not None else None
                            )
                        else:
                            parsed_offs.append(self._eval_expr(e, ops))
                    tile_offsets = tuple(parsed_offs)
                else:
                    for e in elts:
                        expr_node = e.lower if isinstance(e, ast.Slice) else e
                        if expr_node is not None and self._contains_loop_iv(
                            self._eval_expr(expr_node, ops)
                        ):
                            raise DSLCompilationError(
                                f"T.copy rank mismatch: subscript on '{src_param}' has {len(elts)} axes "
                                f"but destination buffer '{dst_node.id}' has rank {len(dst_buf.type.shape)}; "
                                f"cannot preserve loop-varying slice offset."
                            )
            in_ssa = self._load_tile_from_param(src_param, dst_buf.type, tile_offsets, ops)
            self.env[dst_node.id] = _BufferVal(type=dst_buf.type, ssa=in_ssa.name)
            return _ConstVal(None)

        # Case 2: T.copy(C_out, global_C[...]) -> store kernel output
        dst_param = _extract_subscript_base_name(dst_node)
        if dst_param is not None and dst_param in self.param_order:
            src_ssa = self._require_ssa_tensor(self._eval_expr(src_node, ops), "T.copy(src)")
            self._stored_outputs.append(src_ssa)
            return _ConstVal(None)

        raise DSLValidationError(f"Unsupported T.copy operands: {ast.unparse(node)}")

    def _lower_tilelang_gemm(self, node: ast.Call, ops: list[IROp]) -> _SSAVal:
        bound = self._parse_call_kwargs(
            node,
            ("A", "B", "C", "transpose_A", "transpose_B"),
            {"A", "B", "C", "transpose_A", "transpose_B"},
            "T.gemm",
        )
        for req in ("A", "B", "C"):
            if req not in bound:
                raise DSLValidationError(f"T.gemm requires '{req}' argument")
        for flag_name in ("transpose_A", "transpose_B"):
            if flag_name in bound:
                flag_val = self._eval_const_expr(bound[flag_name])
                if not isinstance(flag_val, bool):
                    raise DSLValidationError(
                        f"T.gemm '{flag_name}' must be a bool, got {flag_val!r}"
                    )
                if flag_val:
                    raise DSLValidationError(
                        f"T.gemm '{flag_name}=True' is not supported in TenonHL v0.1; "
                        f"provide tiles with explicit (M, K) x (K, N) layout."
                    )
        a_val = self._require_ssa_tensor(self._eval_expr(bound["A"], ops), "T.gemm(A)")
        b_val = self._require_ssa_tensor(self._eval_expr(bound["B"], ops), "T.gemm(B)")
        c_val = self._require_ssa_tensor(self._eval_expr(bound["C"], ops), "T.gemm(C)")
        result = self._emit_tile_matmul(a_val, b_val, c_val, ops)
        if isinstance(bound["C"], ast.Name):
            c_name = bound["C"].id
            if isinstance(self.env.get(c_name), _BufferVal):
                assert isinstance(result.type, TensorType)
                self.env[c_name] = _BufferVal(type=result.type, ssa=result.name)
            else:
                self.env[c_name] = result
        return result

    def _emit_tile_matmul(
        self, a_val: _SSAVal, b_val: _SSAVal, c_val: _SSAVal, ops: list[IROp]
    ) -> _SSAVal:
        assert (
            isinstance(a_val.type, TensorType)
            and isinstance(b_val.type, TensorType)
            and isinstance(c_val.type, TensorType)
        )
        if len(a_val.type.shape) != 2 or len(b_val.type.shape) != 2 or len(c_val.type.shape) != 2:
            raise DSLValidationError(
                f"tile_matmul requires 2D tiles, got A={a_val.type.shape}, "
                f"B={b_val.type.shape}, C={c_val.type.shape}"
            )
        m, k_a = a_val.type.shape
        k_b, n = b_val.type.shape
        c_m, c_n = c_val.type.shape
        if k_a != k_b:
            raise DSLValidationError(
                f"tile_matmul inner K dimension mismatch: A={a_val.type.shape}, B={b_val.type.shape}"
            )
        if (m, n) != (c_m, c_n):
            raise DSLValidationError(
                f"tile_matmul accumulator shape mismatch: expected ({m}, {n}), got {c_val.type.shape}"
            )
        mm_dtype = resolve_matmul_dtype(a_val.type.dtype, b_val.type.dtype, c_val.type.dtype)
        structure = self._active_structure.kind if self._active_structure is not None else "dense"
        diag_offset = self._active_structure.diag_offset if self._active_structure is not None else 0
        res = self._fresh_ssa("mm")
        ops.append(
            TileMatmulOp(
                result=res,
                a=a_val.name,
                b=b_val.name,
                c=c_val.name,
                a_type=a_val.type,
                b_type=b_val.type,
                c_type=c_val.type,
                m=m,
                n=n,
                k=k_a,
                dtype=mm_dtype,
                structure=structure,
                diag_offset=diag_offset,
            )
        )
        return _SSAVal(res, c_val.type)

    def _emit_cast(self, operand: _EnvVal, dst_dtype: str, ops: list[IROp]) -> _SSAVal:
        src = self._require_ssa_tensor(operand, "cast")
        assert isinstance(src.type, TensorType)
        dst_type = TensorType(src.type.shape, dst_dtype)
        if src.type == dst_type:
            return src
        res = self._fresh_ssa("cast")
        ops.append(CastTensorOp(result=res, operand=src.name, src_type=src.type, dst_type=dst_type))
        return _SSAVal(res, dst_type)

    def _lower_stmts(self, stmts: Sequence[ast.stmt], ops: list[IROp]) -> None:
        for stmt in stmts:
            self._lower_stmt(stmt, ops)

    def _lower_stmt(self, stmt: ast.stmt, ops: list[IROp]) -> None:
        if isinstance(stmt, ast.Pass):
            return

        if isinstance(stmt, ast.Expr):
            # Ignore docstrings
            if isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                return
            self._eval_expr(stmt.value, ops)
            return

        if isinstance(stmt, ast.Assign):
            if len(stmt.targets) != 1:
                raise DSLCompilationError("Chained assignment is not supported in kernel AST")
            target = stmt.targets[0]
            # Special case: explicit tuple unpacking of structure() -> (k_lo, k_hi)
            if (
                isinstance(target, (ast.Tuple, ast.List))
                and isinstance(stmt.value, ast.Call)
                and _call_target(stmt.value)[0] in _EXT_NS
                and _call_target(stmt.value)[1] == "structure"
            ):
                self._lower_explicit_structure_unpack(target, stmt.value, ops)
                return

            val = self._eval_expr(stmt.value, ops)
            self._bind_target(target, val)
            return

        if isinstance(stmt, ast.AnnAssign):
            if stmt.value is not None:
                val = self._eval_expr(stmt.value, ops)
                self._bind_target(stmt.target, val)
            return

        if isinstance(stmt, ast.AugAssign):
            lhs_val = self._eval_expr(stmt.target, ops)
            rhs_val = self._eval_expr(stmt.value, ops)
            res = self._eval_binop(stmt.op, lhs_val, rhs_val, ops)
            self._bind_target(stmt.target, res)
            return

        if isinstance(stmt, ast.With):
            self._lower_with(stmt, ops)
            return

        if isinstance(stmt, ast.For):
            self._lower_for(stmt, ops)
            return

        if isinstance(stmt, ast.If):
            self._lower_if(stmt, ops)
            return

        if isinstance(stmt, ast.Return):
            if stmt.value is not None:
                val = self._eval_expr(stmt.value, ops)
                if isinstance(val, _ConstVal) and isinstance(val.value, tuple):
                    for item in val.value:
                        if isinstance(item, _SSAVal):
                            self._explicit_returns.append(item)
                else:
                    self._explicit_returns.append(
                        self._require_ssa_tensor(val, "return")
                    )
            return

        raise DSLCompilationError(f"Unsupported statement in kernel AST: {type(stmt).__name__}")

    def _bind_target(self, target: ast.expr, val: _EnvVal) -> None:
        if isinstance(target, ast.Name):
            self.env[target.id] = val
            return
        if isinstance(target, (ast.Tuple, ast.List)):
            if not isinstance(val, _ConstVal) or not isinstance(val.value, tuple):
                raise DSLValidationError(
                    f"Cannot unpack non-tuple value into {ast.unparse(target)}"
                )
            if len(target.elts) != len(val.value):
                raise DSLValidationError(
                    f"Unpack arity mismatch: expected {len(target.elts)}, got {len(val.value)}"
                )
            for elt, item in zip(target.elts, val.value):
                if isinstance(elt, ast.Name):
                    self.env[elt.id] = item if isinstance(
                        item,
                        (
                            _ConstVal,
                            _ShapeVal,
                            _PtrTileVal,
                            _ProgramIdVal,
                            _IndexExprVal,
                            _SSAVal,
                            _BufferVal,
                            _StructureContract,
                        ),
                    ) else _ConstVal(item)
                else:
                    raise DSLCompilationError(f"Unsupported nested unpack target: {ast.unparse(elt)}")
            return
        raise DSLCompilationError(f"Unsupported assignment target: {ast.unparse(target)}")

    def _lower_explicit_structure_unpack(
        self, target: ast.Tuple | ast.List, call: ast.Call, ops: list[IROp]
    ) -> None:
        if len(target.elts) != 2 or not all(isinstance(e, ast.Name) for e in target.elts):
            raise DSLValidationError("Unpacking structure() requires exactly 2 target names (k_lo, k_hi)")
        bound = self._parse_call_kwargs(
            call,
            ("kind", "diag_offset", "mask_source"),
            {"kind", "diag_offset", "mask_source", "row_tile", "k_tiles"},
            "structure",
        )
        contract = self._lower_structure_call(call)
        if contract.kind == "dense":
            raise DSLValidationError(
                "structure_prune cannot unpack bounds for 'dense' structure; use a prunable kind"
            )
        row_ssa = (
            self._resolve_index_operand(bound["row_tile"], "row_tile", ops)
            if "row_tile" in bound
            else self._register_input_param("__implicit_row_tile", ScalarType("index"), category=1).name
        )
        if "k_tiles" not in bound:
            raise DSLValidationError(
                "Unpacking k_lo, k_hi = structure(...) requires 'k_tiles' keyword argument"
            )
        k_tiles_ssa = self._resolve_index_operand(bound["k_tiles"], "k_tiles", ops)
        k_lo = self._fresh_ssa("k_lo")
        k_hi = self._fresh_ssa("k_hi")
        ops.append(
            StructurePruneOp(
                k_lo=k_lo,
                k_hi=k_hi,
                row_tile=row_ssa,
                k_tiles=k_tiles_ssa,
                kind=contract.kind,
                diag_offset=contract.diag_offset,
                mask_source=contract.mask_source,
            )
        )
        self._active_structure = _StructureContract(
            kind=contract.kind,
            diag_offset=contract.diag_offset,
            mask_source=contract.mask_source,
            pruned=True,
        )
        lo_name = target.elts[0].id  # type: ignore[union-attr]
        hi_name = target.elts[1].id  # type: ignore[union-attr]
        self.env[lo_name] = _SSAVal(k_lo, ScalarType("index"))
        self.env[hi_name] = _SSAVal(k_hi, ScalarType("index"))

    def _lower_with(self, stmt: ast.With, ops: list[IROp]) -> None:
        prev_structure = self._active_structure
        scoped_structure = False
        for item in stmt.items:
            ctx = item.context_expr
            if not isinstance(ctx, ast.Call):
                raise DSLCompilationError(f"Unsupported 'with' context: {ast.unparse(ctx)}")
            ns, callee = _call_target(ctx)
            if ns in _TILELANG_NS and callee == "Kernel":
                # Validate threads if provided
                for kw in ctx.keywords:
                    if kw.arg == "threads":
                        threads = self._eval_const_expr(kw.value)
                        if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
                            raise DSLValidationError(f"T.Kernel threads must be >= 1, got {threads!r}")
                if item.optional_vars is not None:
                    if isinstance(item.optional_vars, ast.Name):
                        self.env[item.optional_vars.id] = _ProgramIdVal(0)
                    elif isinstance(item.optional_vars, (ast.Tuple, ast.List)):
                        for axis, elt in enumerate(item.optional_vars.elts):
                            if isinstance(elt, ast.Name):
                                self.env[elt.id] = _ProgramIdVal(axis)
            elif ns in _EXT_NS and callee == "structure":
                self._lower_structure_call(ctx)
                scoped_structure = True
            else:
                raise DSLCompilationError(f"Unsupported 'with' manager: {ast.unparse(ctx)}")

        self._lower_stmts(stmt.body, ops)
        if scoped_structure:
            self._active_structure = prev_structure

    def _parse_for_bounds(self, iter_expr: ast.expr, ops: list[IROp]) -> tuple[str, str, str]:
        if not isinstance(iter_expr, ast.Call):
            raise DSLCompilationError(
                f"for-loop iterator must be range(...) or T.Pipelined(...), got {ast.unparse(iter_expr)}"
            )
        ns, callee = _call_target(iter_expr)
        if ns is None and callee == "range":
            if len(iter_expr.args) == 1:
                lower = self._get_const_index(0)
                upper = self._resolve_index_operand(iter_expr.args[0], "loop_upper", ops)
                step = self._get_const_index(1)
            elif len(iter_expr.args) == 2:
                lower = self._resolve_index_operand(iter_expr.args[0], "loop_lower", ops)
                upper = self._resolve_index_operand(iter_expr.args[1], "loop_upper", ops)
                step = self._get_const_index(1)
            elif len(iter_expr.args) == 3:
                lower = self._resolve_index_operand(iter_expr.args[0], "loop_lower", ops)
                upper = self._resolve_index_operand(iter_expr.args[1], "loop_upper", ops)
                step_val = self._eval_const_expr(iter_expr.args[2])
                if isinstance(step_val, bool) or not isinstance(step_val, int) or step_val <= 0:
                    raise DSLValidationError(f"for-loop step must be a positive int, got {step_val!r}")
                step = self._get_const_index(step_val)
            else:
                raise DSLValidationError("range() expects 1 to 3 arguments")
            return lower, upper, step

        if ns in _TILELANG_NS and callee == "Pipelined":
            for kw in iter_expr.keywords:
                if kw.arg == "num_stages":
                    stages = self._eval_const_expr(kw.value)
                    if isinstance(stages, bool) or not isinstance(stages, int) or stages < 0:
                        raise DSLValidationError(
                            f"T.Pipelined num_stages must be >= 0, got {stages!r}"
                        )
                else:
                    raise DSLValidationError(f"Unexpected keyword argument '{kw.arg}' to T.Pipelined")
            if len(iter_expr.args) == 1:
                lower = self._get_const_index(0)
                upper = self._resolve_index_operand(iter_expr.args[0], "loop_upper", ops)
                step = self._get_const_index(1)
            elif len(iter_expr.args) == 2:
                lower = self._resolve_index_operand(iter_expr.args[0], "loop_lower", ops)
                upper = self._resolve_index_operand(iter_expr.args[1], "loop_upper", ops)
                step = self._get_const_index(1)
            else:
                raise DSLValidationError("T.Pipelined expects 1 or 2 positional bound arguments")
            return lower, upper, step

        raise DSLCompilationError(
            f"Unsupported loop iterator '{ast.unparse(iter_expr)}'; expected range() or T.Pipelined()"
        )

    def _lower_for(self, stmt: ast.For, ops: list[IROp]) -> None:
        if not isinstance(stmt.target, ast.Name):
            raise DSLCompilationError("for-loop induction variable must be a simple variable name")
        iv_var = stmt.target.id
        lower_ssa, upper_ssa, step_ssa = self._parse_for_bounds(stmt.iter, ops)

        # If a non-dense structural sparsity contract is active and not yet pruned,
        # emit tenon_hl.structure_prune and prune the loop trip bounds.
        if (
            self._active_structure is not None
            and self._active_structure.kind != "dense"
            and not self._active_structure.pruned
        ):
            row_tile_ssa = self._register_input_param(
                "__implicit_row_tile", ScalarType("index"), category=1
            ).name
            k_lo = self._fresh_ssa("k_lo")
            k_hi = self._fresh_ssa("k_hi")
            ops.append(
                StructurePruneOp(
                    k_lo=k_lo,
                    k_hi=k_hi,
                    row_tile=row_tile_ssa,
                    k_tiles=upper_ssa,
                    kind=self._active_structure.kind,
                    diag_offset=self._active_structure.diag_offset,
                    mask_source=self._active_structure.mask_source,
                )
            )
            lower_ssa = k_lo
            upper_ssa = k_hi
            self._active_structure = _StructureContract(
                kind=self._active_structure.kind,
                diag_offset=self._active_structure.diag_offset,
                mask_source=self._active_structure.mask_source,
                pruned=True,
            )

        # Identify loop-carried variables (iter_args) in deterministic declaration order
        modified = _collect_modified_names(stmt.body)
        carried_vars: list[tuple[str, str, ValueType, bool]] = []
        for var_name, env_val in self.env.items():
            if var_name == iv_var or var_name not in modified:
                continue
            if isinstance(env_val, _SSAVal) and isinstance(env_val.type, TensorType):
                carried_vars.append((var_name, env_val.name, env_val.type, False))
            elif isinstance(env_val, _BufferVal) and env_val.ssa is not None:
                carried_vars.append((var_name, env_val.ssa, env_val.type, True))
            elif isinstance(
                env_val,
                (_PtrTileVal, _ShapeVal, _ProgramIdVal, _IndexExprVal, _ConstVal),
            ) or (isinstance(env_val, _SSAVal) and isinstance(env_val.type, ScalarType)):
                raise DSLCompilationError(
                    f"Loop-mutated address/index variable '{var_name}' is not supported in TenonHL lowering; "
                    f"compute tile addresses directly from the loop variable (e.g. offs_k = k * BLOCK_K + tl.arange(0, BLOCK_K))."
                )

        iv_ssa = self._fresh_ssa("iv")
        iter_args: list[tuple[str, str, ValueType]] = []

        saved_env = dict(self.env)
        self.env[iv_var] = _SSAVal(iv_ssa, ScalarType("index"))
        for var_name, init_ssa, vtype, is_buf in carried_vars:
            barg = self._fresh_ssa("iter")
            iter_args.append((barg, init_ssa, vtype))
            if is_buf:
                assert isinstance(vtype, TensorType)
                self.env[var_name] = _BufferVal(type=vtype, ssa=barg)
            else:
                self.env[var_name] = _SSAVal(barg, vtype)

        body_ops: list[IROp] = []
        self._active_loop_ivs.add(iv_ssa)
        try:
            self._lower_stmts(stmt.body, body_ops)
        finally:
            self._active_loop_ivs.discard(iv_ssa)

        yields: list[str] = []
        results: list[str] = []
        result_types: list[ValueType] = []
        for var_name, _, vtype, _ in carried_vars:
            final_val = self.env[var_name]
            if isinstance(final_val, _BufferVal):
                assert final_val.ssa is not None
                yields.append(final_val.ssa)
            elif isinstance(final_val, _SSAVal):
                yields.append(final_val.name)
            else:
                raise DSLCompilationError(f"Loop-carried variable '{var_name}' lost SSA binding")
            results.append(self._fresh_ssa("loop"))
            result_types.append(vtype)

        ops.append(
            ForLoopOp(
                iv=iv_ssa,
                lower=lower_ssa,
                upper=upper_ssa,
                step=step_ssa,
                iter_args=tuple(iter_args),
                body=tuple(body_ops),
                yields=tuple(yields),
                results=tuple(results),
                result_types=tuple(result_types),
            )
        )

        # Restore outer env and update loop-carried outputs
        self.env = saved_env
        for (var_name, _, vtype, is_buf), res_ssa in zip(carried_vars, results):
            if is_buf:
                assert isinstance(vtype, TensorType)
                self.env[var_name] = _BufferVal(type=vtype, ssa=res_ssa)
            else:
                self.env[var_name] = _SSAVal(res_ssa, vtype)

    def _lower_if(self, stmt: ast.If, ops: list[IROp]) -> None:
        cond = self._eval_expr(stmt.test, ops)
        if isinstance(cond, _ConstVal):
            branch = stmt.body if bool(cond.value) else stmt.orelse
            self._lower_stmts(branch, ops)
            return

        if not (isinstance(cond, _SSAVal) and cond.type == ScalarType("i1")):
            raise DSLValidationError(
                f"Dynamic 'if' condition must be a boolean i1 SSA guard, got {ast.unparse(stmt.test)}"
            )
        self._used_guards.add(cond.name)

        pre_env = dict(self.env)
        modified = _collect_modified_names(stmt.body) | _collect_modified_names(stmt.orelse)

        then_ops: list[IROp] = []
        self.env = dict(pre_env)
        self._lower_stmts(stmt.body, then_ops)
        then_env = dict(self.env)

        else_ops: list[IROp] = []
        self.env = dict(pre_env)
        if stmt.orelse:
            self._lower_stmts(stmt.orelse, else_ops)
        else_env = dict(self.env)

        # Determine tensor SSA results merged across branches
        merged_vars: list[tuple[str, str, str, TensorType, bool]] = []
        for var_name in sorted(modified):
            t_val = then_env.get(var_name)
            e_val = else_env.get(var_name)
            t_ssa = (
                _SSAVal(t_val.ssa, t_val.type)
                if isinstance(t_val, _BufferVal) and t_val.ssa
                else (t_val if isinstance(t_val, _SSAVal) and isinstance(t_val.type, TensorType) else None)
            )
            e_ssa = (
                _SSAVal(e_val.ssa, e_val.type)
                if isinstance(e_val, _BufferVal) and e_val.ssa
                else (e_val if isinstance(e_val, _SSAVal) and isinstance(e_val.type, TensorType) else None)
            )
            if t_ssa is not None and e_ssa is not None:
                assert isinstance(t_ssa.type, TensorType) and isinstance(e_ssa.type, TensorType)
                if t_ssa.type != e_ssa.type:
                    raise DSLValidationError(
                        f"Branch type mismatch for '{var_name}': "
                        f"{t_ssa.type.to_mlir()} vs {e_ssa.type.to_mlir()}"
                    )
                merged_vars.append(
                    (var_name, t_ssa.name, e_ssa.name, t_ssa.type, isinstance(t_val, _BufferVal))
                )
            elif t_ssa is not None or e_ssa is not None:
                defined_side = "then" if t_ssa is not None else "else"
                raise DSLValidationError(
                    f"Variable '{var_name}' is defined only in the '{defined_side}' branch of "
                    f"dynamic 'if'; initialize it before the 'if' or define it in both branches."
                )

        results: list[str] = []
        result_types: list[ValueType] = []
        then_yields: list[str] = []
        else_yields: list[str] = []
        for _, t_name, e_name, ttype, _ in merged_vars:
            results.append(self._fresh_ssa("ifres"))
            result_types.append(ttype)
            then_yields.append(t_name)
            else_yields.append(e_name)

        ops.append(
            IfOp(
                condition=cond.name,
                then_body=tuple(then_ops),
                then_yields=tuple(then_yields),
                else_body=tuple(else_ops),
                else_yields=tuple(else_yields),
                results=tuple(results),
                result_types=tuple(result_types),
            )
        )

        self.env = pre_env
        for (var_name, _, _, ttype, is_buf), res_ssa in zip(merged_vars, results):
            if is_buf:
                self.env[var_name] = _BufferVal(type=ttype, ssa=res_ssa)
            else:
                self.env[var_name] = _SSAVal(res_ssa, ttype)

    def lower(self) -> KernelIR:
        body_ops: list[IROp] = []
        self._lower_stmts(self.func_def.body, body_ops)

        # Assemble final returns: explicit returns or stored outputs + live unused guards
        raw_returns: list[_SSAVal] = []
        seen_ret: set[str] = set()
        source_rets = self._explicit_returns if self._explicit_returns else self._stored_outputs
        for val in source_rets:
            if val.name not in seen_ret:
                raw_returns.append(val)
                seen_ret.add(val.name)
        for guard in self._guard_results:
            if guard.name not in self._used_guards and guard.name not in seen_ret:
                raw_returns.append(guard)
                seen_ret.add(guard.name)
        for conv_b in self._conv_bound_results:
            if conv_b.name not in self._used_guards and conv_b.name not in seen_ret:
                raw_returns.append(conv_b)
                seen_ret.add(conv_b.name)

        # Sort parameters canonically: signature-ordered tensors/memrefs, then implicit indices
        sorted_params = tuple(
            kp for kp, _ in sorted(self._input_params.values(), key=lambda pair: pair[1])
        )

        # Prepend only referenced hoisted constants in deterministic creation order
        used_ssas = _collect_used_ssas(body_ops, [v.name for v in raw_returns])
        full_body: list[IROp] = []
        for idx_op in self._index_consts.values():
            if idx_op.result in used_ssas:
                full_body.append(idx_op)
        for zero_op in self._zero_consts.values():
            if zero_op.result in used_ssas:
                full_body.append(zero_op)
        full_body.extend(body_ops)

        raw_ir = KernelIR(
            name=self.func_name,
            params=sorted_params,
            body=tuple(full_body),
            returns=tuple(v.name for v in raw_returns),
            return_types=tuple(v.type for v in raw_returns),
            target=self.target,
            constexprs=tuple(sorted(self.const_env.items())),
        )
        return _canonicalize_ssa(raw_ir)


def _collect_used_ssas(ops: Sequence[IROp], extra_uses: Sequence[str]) -> set[str]:
    used: set[str] = set(extra_uses)

    def walk(op_list: Sequence[IROp]) -> None:
        for op in op_list:
            if isinstance(op, BinaryIndexOp):
                used.add(op.lhs)
                used.add(op.rhs)
            elif isinstance(op, CastTensorOp):
                used.add(op.operand)
            elif isinstance(op, BinaryTensorOp):
                used.add(op.lhs)
                used.add(op.rhs)
            elif isinstance(op, ExtractSliceOp):
                used.add(op.source)
                for off in op.offsets:
                    if isinstance(off, str):
                        used.add(off)
            elif isinstance(op, TileMatmulOp):
                used.update((op.a, op.b, op.c))
            elif isinstance(op, StructurePruneOp):
                used.update((op.row_tile, op.k_tiles))
            elif isinstance(op, RecurrenceStepOp):
                used.update((op.prev_state, op.tile_input))
            elif isinstance(op, GroupedOffsetsGuardOp):
                used.add(op.offsets)
            elif isinstance(op, EpilogueFuseOp):
                used.add(op.acc)
            elif isinstance(op, ImplicitConvMapOp):
                used.add(op.linear_idx)
            elif isinstance(op, ForLoopOp):
                used.update((op.lower, op.upper, op.step))
                for _, init_ssa, _ in op.iter_args:
                    used.add(init_ssa)
                used.update(op.yields)
                walk(op.body)
            elif isinstance(op, IfOp):
                used.add(op.condition)
                used.update(op.then_yields)
                used.update(op.else_yields)
                walk(op.then_body)
                walk(op.else_body)

    walk(ops)
    return used


def _canonicalize_ssa(ir: KernelIR) -> KernelIR:
    """Alpha-normalize all SSA names deterministically so equivalent kernels match verbatim."""
    mapping: dict[str, str] = {}
    arg_idx = 0
    val_idx = 0
    cst_idx = 0

    def next_arg() -> str:
        nonlocal arg_idx
        s = f"%arg{arg_idx}"
        arg_idx += 1
        return s

    def next_val() -> str:
        nonlocal val_idx
        s = f"%{val_idx}"
        val_idx += 1
        return s

    def next_cst() -> str:
        nonlocal cst_idx
        s = "%cst" if cst_idx == 0 else f"%cst_{cst_idx}"
        cst_idx += 1
        return s

    new_params: list[KernelParam] = []
    for p in ir.params:
        canon = next_arg()
        mapping[p.name] = canon
        new_params.append(KernelParam(name=canon, type=p.type))

    def rename_ops(ops: Sequence[IROp]) -> tuple[IROp, ...]:
        out: list[IROp] = []
        for op in ops:
            if isinstance(op, ConstIndexOp):
                canon = f"%c{op.value}" if op.value >= 0 else f"%cm{-op.value}"
                mapping[op.result] = canon
                out.append(ConstIndexOp(result=canon, value=op.value))
            elif isinstance(op, BinaryIndexOp):
                canon = next_val()
                mapping[op.result] = canon
                out.append(
                    BinaryIndexOp(
                        result=canon,
                        op=op.op,
                        lhs=mapping[op.lhs],
                        rhs=mapping[op.rhs],
                    )
                )
            elif isinstance(op, ZeroTensorOp):
                canon = next_cst()
                mapping[op.result] = canon
                out.append(ZeroTensorOp(result=canon, tensor_type=op.tensor_type))
            elif isinstance(op, CastTensorOp):
                canon = next_val()
                mapping[op.result] = canon
                out.append(
                    CastTensorOp(
                        result=canon,
                        operand=mapping[op.operand],
                        src_type=op.src_type,
                        dst_type=op.dst_type,
                    )
                )
            elif isinstance(op, BinaryTensorOp):
                canon = next_val()
                mapping[op.result] = canon
                out.append(
                    BinaryTensorOp(
                        result=canon,
                        op=op.op,
                        lhs=mapping[op.lhs],
                        rhs=mapping[op.rhs],
                        tensor_type=op.tensor_type,
                    )
                )
            elif isinstance(op, ExtractSliceOp):
                canon = next_val()
                mapping[op.result] = canon
                out.append(
                    ExtractSliceOp(
                        result=canon,
                        source=mapping[op.source],
                        offsets=tuple(mapping[o] if isinstance(o, str) else o for o in op.offsets),
                        sizes=op.sizes,
                        strides=op.strides,
                        src_type=op.src_type,
                        dst_type=op.dst_type,
                    )
                )
            elif isinstance(op, TileMatmulOp):
                canon = next_val()
                mapping[op.result] = canon
                out.append(
                    TileMatmulOp(
                        result=canon,
                        a=mapping[op.a],
                        b=mapping[op.b],
                        c=mapping[op.c],
                        a_type=op.a_type,
                        b_type=op.b_type,
                        c_type=op.c_type,
                        m=op.m,
                        n=op.n,
                        k=op.k,
                        dtype=op.dtype,
                        structure=op.structure,
                        diag_offset=op.diag_offset,
                    )
                )
            elif isinstance(op, StructurePruneOp):
                c_lo = next_val()
                c_hi = next_val()
                mapping[op.k_lo] = c_lo
                mapping[op.k_hi] = c_hi
                out.append(
                    StructurePruneOp(
                        k_lo=c_lo,
                        k_hi=c_hi,
                        row_tile=mapping[op.row_tile],
                        k_tiles=mapping[op.k_tiles],
                        kind=op.kind,
                        diag_offset=op.diag_offset,
                        mask_source=op.mask_source,
                    )
                )
            elif isinstance(op, RecurrenceStepOp):
                canon = next_val()
                mapping[op.result] = canon
                out.append(
                    RecurrenceStepOp(
                        result=canon,
                        prev_state=mapping[op.prev_state],
                        tile_input=mapping[op.tile_input],
                        state_type=op.state_type,
                        input_type=op.input_type,
                        kind=op.kind,
                        eps_clamp=op.eps_clamp,
                        num_iters=op.num_iters,
                    )
                )
            elif isinstance(op, GroupedOffsetsGuardOp):
                canon = next_val()
                mapping[op.result] = canon
                out.append(
                    GroupedOffsetsGuardOp(
                        result=canon,
                        offsets=mapping[op.offsets],
                        offsets_type=op.offsets_type,
                        num_experts=op.num_experts,
                        alignment=op.alignment,
                    )
                )
            elif isinstance(op, EpilogueFuseOp):
                canon = next_val()
                mapping[op.result] = canon
                out.append(
                    EpilogueFuseOp(
                        result=canon,
                        acc=mapping[op.acc],
                        acc_type=op.acc_type,
                        dag_ops=op.dag_ops,
                        required_sram_bytes=op.required_sram_bytes,
                    )
                )
            elif isinstance(op, ImplicitConvMapOp):
                c_r = next_val()
                c_c = next_val()
                c_b = next_val()
                mapping[op.in_row] = c_r
                mapping[op.in_col] = c_c
                mapping[op.in_bounds] = c_b
                out.append(
                    ImplicitConvMapOp(
                        in_row=c_r,
                        in_col=c_c,
                        in_bounds=c_b,
                        linear_idx=mapping[op.linear_idx],
                        h=op.h,
                        w=op.w,
                        c=op.c,
                        kh=op.kh,
                        kw=op.kw,
                        stride_h=op.stride_h,
                        stride_w=op.stride_w,
                        pad_h=op.pad_h,
                        pad_w=op.pad_w,
                    )
                )
            elif isinstance(op, ForLoopOp):
                new_results = tuple(next_val() for _ in op.results)
                c_iv = next_arg()
                mapping[op.iv] = c_iv
                new_iter_args: list[tuple[str, str, ValueType]] = []
                for barg, init_ssa, vtype in op.iter_args:
                    c_barg = next_arg()
                    mapping[barg] = c_barg
                    new_iter_args.append((c_barg, mapping[init_ssa], vtype))
                new_body = rename_ops(op.body)
                new_yields = tuple(mapping[y] for y in op.yields)
                for old_r, new_r in zip(op.results, new_results):
                    mapping[old_r] = new_r
                out.append(
                    ForLoopOp(
                        iv=c_iv,
                        lower=mapping[op.lower],
                        upper=mapping[op.upper],
                        step=mapping[op.step],
                        iter_args=tuple(new_iter_args),
                        body=new_body,
                        yields=new_yields,
                        results=new_results,
                        result_types=op.result_types,
                    )
                )
            elif isinstance(op, IfOp):
                new_results = tuple(next_val() for _ in op.results)
                new_then_body = rename_ops(op.then_body)
                new_then_yields = tuple(mapping[y] for y in op.then_yields)
                new_else_body = rename_ops(op.else_body)
                new_else_yields = tuple(mapping[y] for y in op.else_yields)
                for old_r, new_r in zip(op.results, new_results):
                    mapping[old_r] = new_r
                out.append(
                    IfOp(
                        condition=mapping[op.condition],
                        then_body=new_then_body,
                        then_yields=new_then_yields,
                        else_body=new_else_body,
                        else_yields=new_else_yields,
                        results=new_results,
                        result_types=op.result_types,
                    )
                )
            else:
                raise DSLCompilationError(f"Unhandled IR op during canonicalization: {type(op).__name__}")
        return tuple(out)

    new_body = rename_ops(ir.body)
    new_returns = tuple(mapping[r] for r in ir.returns)
    return KernelIR(
        name=ir.name,
        params=tuple(new_params),
        body=new_body,
        returns=new_returns,
        return_types=ir.return_types,
        target=ir.target,
        constexprs=ir.constexprs,
    )


def lower_source_to_ir(
    source: str,
    *,
    constexprs: dict[str, Any] | None = None,
    dtypes: dict[str, Any] | None = None,
    target: str | None = None,
    func_name: str | None = None,
    frontend: str = "triton",
) -> KernelIR:
    """Parse a Python kernel source string via stdlib `ast` and lower it into canonical `KernelIR`."""
    try:
        tree = ast.parse(textwrap.dedent(source))
    except SyntaxError as exc:
        raise DSLCompilationError(f"Failed to parse kernel Python AST: {exc}") from exc

    func_defs = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    if not func_defs:
        raise DSLCompilationError("No function definition found in kernel source")

    lowerer = _ASTLowerer(
        func_defs[0],
        constexprs=dict(constexprs or {}),
        dtypes=dtypes,
        target=target,
        func_name=func_name,
        frontend=frontend,
    )
    return lowerer.lower()


def lower_function_to_ir(
    fn: Callable[..., Any],
    *,
    constexprs: dict[str, Any] | None = None,
    dtypes: dict[str, Any] | None = None,
    target: str | None = None,
    func_name: str | None = None,
    frontend: str | None = None,
) -> KernelIR:
    """Inspect a Python function (or KernelFunction wrapper) via `inspect.getsource` + `ast`."""
    raw_fn = getattr(fn, "fn", fn)
    resolved_frontend = frontend or getattr(fn, "frontend", "triton")
    try:
        source = inspect.getsource(raw_fn)
    except (OSError, TypeError) as exc:
        raise DSLCompilationError(
            f"Cannot retrieve source for kernel '{getattr(raw_fn, '__name__', raw_fn)}': {exc}"
        ) from exc
    return lower_source_to_ir(
        source,
        constexprs=constexprs,
        dtypes=dtypes,
        target=target,
        func_name=func_name,
        frontend=resolved_frontend,
    )


__all__ = ["lower_source_to_ir", "lower_function_to_ir"]
