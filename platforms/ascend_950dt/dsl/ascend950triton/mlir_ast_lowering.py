"""Real Python AST -> TenonHL MLIR lowering engine for Ascend 950DT.

Lowers standard Triton tile-loop Python kernels augmented only with orthogonal
`tlx` hints directly into valid MLIR 18.1.8 (`func`, `scf`, `arith`, `math`,
`tenon_hl`) that parses cleanly in `tenon-opt` and compiles through
`libTenonAscend950Pipeline.so` without per-operator hardcoded dispatch.
"""

from __future__ import annotations

import ast
import math
from typing import Any, Callable, Sequence

from ascend950triton import language as tl
from ascend950triton import tlx
from ascend950triton.ast_audit import (
    TLX_NS,
    TRITON_NS,
    ASTAuditError,
    ASTAuditReport,
    parse_kernel_ast,
    static_ast_audit_source,
    verify_portable_kernel_ast,
)
from ascend950triton.mlir_ir_utils import (
    LoweredMLIR,
    ParamSpec,
    PtrVal,
    Val,
    broadcast_shapes,
    collect_assigned_names,
    format_attr_dict,
    format_attr_val,
    format_float_literal,
    mlir_bool,
    mlir_str,
    mlir_type,
    promote_dtype,
    unwrap_const,
)


class _MLIRAstLowerer:
    """Stateful AST -> MLIR 18.1.8 (`func`/`scf`/`arith`/`math`/`tenon_hl`) emitter."""

    def __init__(
        self,
        fn_or_src: Callable[..., Any] | str,
        func_def: ast.FunctionDef,
        param_specs: Sequence[ParamSpec],
        extra_hints: Sequence[Any] = (),
    ) -> None:
        self.fn_or_src = fn_or_src
        self.func_def = func_def
        self.param_specs = tuple(param_specs)
        self.env: dict[str, Any] = {}
        self.runtime_params: list[ParamSpec] = []
        self.constexprs: dict[str, Any] = {}
        self.func_attrs: dict[str, str] = {
            "tenon.kernel": "true",
            "tenon.target": mlir_str("ascend_950dt"),
        }
        self.tlx_summary: dict[str, Any] = {}
        self._pending_loop_attrs: dict[str, str] = {}
        self._active_structure_attrs: dict[str, str] = {}
        self._active_tile_attrs: dict[str, str] = {}
        self._global_l2_hint: dict[str, Any] = {}
        self._lines: list[str] = []
        self._indent: int = 2
        self._ssa_id: int = 0

        self._seed_globals()
        self._register_params()
        for hint in extra_hints:
            self._record_hint_obj(hint)

    def _fresh(self, prefix: str = "v") -> str:
        name = f"%{prefix}{self._ssa_id}"
        self._ssa_id += 1
        return name

    def _emit(self, line: str) -> None:
        self._lines.append(("  " * self._indent) + line)

    def _seed_globals(self) -> None:
        self.env.update(
            {
                "tl": tl,
                "tlx": tlx,
                "math": math,
                "float": float,
                "int": int,
                "bool": bool,
                "range": range,
                "min": min,
                "max": max,
                "abs": abs,
            }
        )
        if callable(self.fn_or_src):
            fn_globals = getattr(self.fn_or_src, "__globals__", None) or {}
            self.env.update(fn_globals)
            closure = getattr(self.fn_or_src, "__closure__", None)
            code = getattr(self.fn_or_src, "__code__", None)
            if closure and code:
                for name, cell in zip(code.co_freevars, closure):
                    try:
                        self.env[name] = cell.cell_contents
                    except ValueError:
                        pass

    def _register_params(self) -> None:
        for ps in self.param_specs:
            if ps.is_constexpr:
                val = unwrap_const(ps.constexpr_val)
                self.env[ps.name] = val
                self.constexprs[ps.name] = val
                continue
            idx = len(self.runtime_params)
            self.runtime_params.append(ps)
            ssa = f"%arg{idx}"
            if ps.is_pointer:
                self.env[ps.name] = PtrVal(base_ssa=ssa, base_dtype=(tl.int8 if ps.dtype.is_bool else ps.dtype), param_idx=idx)
            else:
                self.env[ps.name] = Val(ssa=ssa, dtype=ps.dtype, shape=())

    def lower(self) -> str:
        self._lower_block(self.func_def.body)
        self._emit("return")

        arg_strs: list[str] = []
        for idx, ps in enumerate(self.runtime_params):
            if ps.is_pointer:
                ty = f"memref<?x{'i8' if ps.dtype.is_bool else ps.dtype.mlir_type}>"
                attrs = f"{{tenon.arg_name = {mlir_str(ps.name)}, tenon.align = {int(ps.align)} : i64}}"
            else:
                ty = ps.dtype.mlir_type
                attrs = f"{{tenon.arg_name = {mlir_str(ps.name)}}}"
            arg_strs.append(f"%arg{idx}: {ty} {attrs}")

        if self.constexprs:
            self.func_attrs["tenon.constexprs"] = format_attr_val(self.constexprs)

        header = [
            'module attributes {tenon.target = "ascend_950dt", tenon.dsl = "ascend950triton"} {',
            f"  func.func @{self.func_def.name}({', '.join(arg_strs)}) attributes{format_attr_dict(self.func_attrs)} {{",
        ]
        return "\n".join(header + self._lines + ["  }", "}"]) + "\n"

    # --- Materialization, Casting & Broadcasting ---

    def _const_scalar(self, val: int | float | bool, dt: tl.dtype) -> Val:
        ssa = self._fresh("c")
        if dt.is_bool:
            self._emit(f"{ssa} = arith.constant {mlir_bool(bool(val))} : i1")
        elif dt.is_floating:
            self._emit(f"{ssa} = arith.constant {format_float_literal(float(val), dt)} : {dt.mlir_type}")
        else:
            self._emit(f"{ssa} = arith.constant {int(val)} : {dt.mlir_type}")
        return Val(ssa=ssa, dtype=dt, shape=())

    def _const_index(self, val: int) -> str:
        ssa = self._fresh("idx")
        self._emit(f"{ssa} = arith.constant {int(val)} : index")
        return ssa

    def _to_index(self, expr_val: Any) -> str:
        if isinstance(expr_val, (bool, int)):
            return self._const_index(int(expr_val))
        if isinstance(expr_val, Val) and not expr_val.is_tensor and not expr_val.dtype.is_floating:
            ssa = self._fresh("idx")
            op = "arith.index_castui" if not expr_val.dtype.is_signed else "arith.index_cast"
            self._emit(f"{ssa} = {op} {expr_val.ssa} : {expr_val.mlir_type} to index")
            return ssa
        raise TypeError(f"Expected integer scalar for index operand, got {expr_val!r}")

    def _from_index(self, idx_ssa: str, dt: tl.dtype = tl.int32) -> Val:
        ssa = self._fresh("iv")
        op = "arith.index_castui" if not dt.is_signed else "arith.index_cast"
        self._emit(f"{ssa} = {op} {idx_ssa} : index to {dt.mlir_type}")
        return Val(ssa=ssa, dtype=dt, shape=())

    def _materialize(self, val: Any, hint_dtype: tl.dtype | None = None) -> Val:
        if isinstance(val, Val):
            return val
        u = unwrap_const(val)
        if isinstance(u, bool):
            return self._const_scalar(u, tl.bool_)
        if isinstance(u, int):
            dt = hint_dtype if (hint_dtype is not None and not hint_dtype.is_bool) else tl.int32
            return self._const_scalar(u, dt)
        if isinstance(u, float):
            dt = hint_dtype if (hint_dtype is not None and hint_dtype.is_floating) else tl.float32
            return self._const_scalar(u, dt)
        raise TypeError(f"Cannot materialize {val!r} as MLIR SSA value")

    def _cast_val(self, val: Val, target_dt: tl.dtype) -> Val:
        if val.dtype == target_dt:
            return val
        src_dt = val.dtype
        if src_dt.mlir_type == target_dt.mlir_type:
            return Val(ssa=val.ssa, dtype=target_dt, shape=val.shape)
        if {src_dt, target_dt} == {tl.bfloat16, tl.float16}:
            return self._cast_val(self._cast_val(val, tl.float32), target_dt)
        if target_dt.is_bool:
            zero = self._broadcast_to(self._const_scalar(0, src_dt), val.shape)
            ssa = self._fresh("b")
            op = "arith.cmpf one" if src_dt.is_floating else "arith.cmpi ne"
            self._emit(f"{ssa} = {op}, {val.ssa}, {zero.ssa} : {val.mlir_type}")
            return Val(ssa=ssa, dtype=tl.bool_, shape=val.shape)

        dst_ty = mlir_type(target_dt, val.shape)
        ssa = self._fresh("cast")
        if src_dt.is_floating and target_dt.is_floating:
            op = "arith.extf" if target_dt.bitwidth > src_dt.bitwidth else "arith.truncf"
        elif not src_dt.is_floating and not target_dt.is_floating:
            if target_dt.bitwidth > src_dt.bitwidth:
                op = "arith.extui" if (src_dt.is_bool or not src_dt.is_signed) else "arith.extsi"
            else:
                op = "arith.trunci"
        elif not src_dt.is_floating and target_dt.is_floating:
            op = "arith.uitofp" if (src_dt.is_bool or not src_dt.is_signed) else "arith.sitofp"
        else:
            op = "arith.fptoui" if not target_dt.is_signed else "arith.fptosi"
        self._emit(f"{ssa} = {op} {val.ssa} : {val.mlir_type} to {dst_ty}")
        return Val(ssa=ssa, dtype=target_dt, shape=val.shape)

    def _broadcast_to(self, val: Val, target_shape: tuple[int, ...]) -> Val:
        if val.shape == target_shape:
            return val
        if not target_shape:
            raise ValueError(f"Cannot broadcast tensor {val.shape} to scalar")
        cur = val
        if not cur.is_tensor:
            ssa = self._fresh("splat")
            self._emit(f"{ssa} = tenon_hl.splat {cur.ssa} : {cur.mlir_type} -> {mlir_type(cur.dtype, target_shape)}")
            return Val(ssa=ssa, dtype=cur.dtype, shape=target_shape)
        while len(cur.shape) < len(target_shape):
            new_shape = (1,) + cur.shape
            ssa = self._fresh("exp")
            self._emit(
                f"{ssa} = tenon_hl.expand_dims {cur.ssa} {{axis = 0 : i64}} : {cur.mlir_type} -> {mlir_type(cur.dtype, new_shape)}"
            )
            cur = Val(ssa=ssa, dtype=cur.dtype, shape=new_shape)
        if cur.shape != target_shape:
            ssa = self._fresh("bcast")
            self._emit(f"{ssa} = tenon_hl.broadcast {cur.ssa} : {cur.mlir_type} -> {mlir_type(cur.dtype, target_shape)}")
            cur = Val(ssa=ssa, dtype=cur.dtype, shape=target_shape)
        return cur

    def _align_pair(self, lhs: Any, rhs: Any, *, force_float: bool = False) -> tuple[Val, Val]:
        lv = self._materialize(lhs, hint_dtype=rhs.dtype if isinstance(rhs, Val) else None)
        rv = self._materialize(rhs, hint_dtype=lhs.dtype if isinstance(lhs, Val) else None)
        dt = promote_dtype(lv.dtype, rv.dtype)
        if force_float and not dt.is_floating:
            dt = tl.float32
        shape = broadcast_shapes(lv.shape, rv.shape)
        return self._broadcast_to(self._cast_val(lv, dt), shape), self._broadcast_to(self._cast_val(rv, dt), shape)

    # --- Statements ---

    def _lower_block(self, stmts: Sequence[ast.stmt]) -> None:
        for stmt in stmts:
            self._lower_stmt(stmt)

    def _lower_stmt(self, stmt: ast.stmt) -> None:
        if isinstance(stmt, ast.Pass):
            return
        if isinstance(stmt, ast.Expr):
            if not (isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str)):
                self._eval_expr(stmt.value)
            return
        if isinstance(stmt, ast.Assign):
            val = self._eval_expr(stmt.value)
            for tgt in stmt.targets:
                self._assign_target(tgt, val)
            return
        if isinstance(stmt, ast.AnnAssign):
            if stmt.value is not None:
                self._assign_target(stmt.target, self._eval_expr(stmt.value))
            return
        if isinstance(stmt, ast.AugAssign):
            res = self._lower_binop(stmt.op, self._eval_expr(stmt.target), self._eval_expr(stmt.value))
            self._assign_target(stmt.target, res)
            return
        if isinstance(stmt, ast.For):
            self._lower_for(stmt)
            return
        if isinstance(stmt, ast.If):
            self._lower_if(stmt)
            return
        if isinstance(stmt, ast.Return):
            if stmt.value is not None:
                self._eval_expr(stmt.value)
            return
        raise NotImplementedError(f"Unsupported statement at line {stmt.lineno}: {type(stmt).__name__}")

    def _assign_target(self, target: ast.AST, value: Any) -> None:
        if isinstance(target, ast.Name):
            self.env[target.id] = value
            return
        if isinstance(target, (ast.Tuple, ast.List)):
            if not isinstance(value, (tuple, list)) or len(value) != len(target.elts):
                raise ValueError(f"Cannot unpack {value!r} into {len(target.elts)} targets")
            for elt, item in zip(target.elts, value):
                self._assign_target(elt, item)
            return
        raise NotImplementedError(f"Unsupported assignment target: {ast.dump(target)}")

    def _lower_for(self, stmt: ast.For) -> None:
        if not isinstance(stmt.target, ast.Name):
            raise NotImplementedError("for-loop target must be a simple variable name")
        iv_name = stmt.target.id

        is_static_range = False
        if isinstance(stmt.iter, ast.Call):
            ns, fn_name = self._call_target(stmt.iter)
            if (ns is None and fn_name == "range") or (ns in TRITON_NS and fn_name == "static_range"):
                is_static_range = fn_name == "static_range"
                raw_args = [self._eval_expr(a) for a in stmt.iter.args]
                if len(raw_args) == 1:
                    lo_val, hi_val, step_val = 0, raw_args[0], 1
                elif len(raw_args) == 2:
                    lo_val, hi_val, step_val = raw_args[0], raw_args[1], 1
                elif len(raw_args) == 3:
                    lo_val, hi_val, step_val = raw_args[0], raw_args[1], raw_args[2]
                else:
                    raise ValueError("range() expects 1 to 3 arguments")
            else:
                raise NotImplementedError(f"Unsupported for-loop iterator: {ast.dump(stmt.iter)}")
        else:
            raise NotImplementedError(f"Unsupported for-loop iterator: {ast.dump(stmt.iter)}")

        lo_idx, hi_idx, step_idx = self._to_index(lo_val), self._to_index(hi_val), self._to_index(step_val)
        loop_attrs = dict(self._pending_loop_attrs)
        self._pending_loop_attrs.clear()
        if is_static_range:
            loop_attrs.setdefault("tenon.static_range", "true")

        assigned = collect_assigned_names(stmt.body)
        carried: list[tuple[str, str, Any]] = []
        for name in assigned:
            if name == iv_name or name not in self.env or name in self.constexprs:
                continue
            cur = self.env[name]
            if isinstance(cur, (bool, int, float)):
                cur = self._materialize(cur)
                self.env[name] = cur
            if isinstance(cur, Val):
                carried.append((name, "val", cur))
            elif isinstance(cur, PtrVal):
                if cur.offset is None:
                    cur = PtrVal(cur.base_ssa, cur.base_dtype, self._const_scalar(0, tl.int32), cur.param_idx, dict(cur.l2_hint))
                    self.env[name] = cur
                carried.append((name, "ptr", cur))

        iv_idx_ssa = self._fresh("iv")
        loop_res_ssa = self._fresh("loop") if carried else ""
        iter_arg_decls: list[str] = []
        iter_types: list[str] = []
        saved_env = dict(self.env)

        for name, kind, init_obj in carried:
            arg_ssa = self._fresh(f"{name}_arg")
            if kind == "val":
                iter_arg_decls.append(f"{arg_ssa} = {init_obj.ssa}")
                iter_types.append(init_obj.mlir_type)
                self.env[name] = Val(ssa=arg_ssa, dtype=init_obj.dtype, shape=init_obj.shape)
            else:
                iter_arg_decls.append(f"{arg_ssa} = {init_obj.offset.ssa}")
                iter_types.append(init_obj.offset.mlir_type)
                self.env[name] = PtrVal(
                    base_ssa=init_obj.base_ssa,
                    base_dtype=init_obj.base_dtype,
                    offset=Val(ssa=arg_ssa, dtype=init_obj.offset.dtype, shape=init_obj.offset.shape),
                    param_idx=init_obj.param_idx,
                    l2_hint=dict(init_obj.l2_hint),
                )

        if carried:
            lhs_decl = f"{loop_res_ssa}:{len(carried)}" if len(carried) > 1 else loop_res_ssa
            self._emit(
                f"{lhs_decl} = scf.for {iv_idx_ssa} = {lo_idx} to {hi_idx} step {step_idx} "
                f"iter_args({', '.join(iter_arg_decls)}) -> ({', '.join(iter_types)}) {{"
            )
        else:
            self._emit(f"scf.for {iv_idx_ssa} = {lo_idx} to {hi_idx} step {step_idx} {{")

        self._indent += 1
        iv_dt = tl.int64 if any(isinstance(v, Val) and v.dtype == tl.int64 for v in (lo_val, hi_val, step_val)) else tl.int32
        self.env[iv_name] = self._from_index(iv_idx_ssa, iv_dt)
        self._lower_block(stmt.body)

        if carried:
            yield_ssas: list[str] = []
            for name, kind, init_obj in carried:
                cur = self.env[name]
                if kind == "val":
                    v = self._broadcast_to(self._cast_val(self._materialize(cur, init_obj.dtype), init_obj.dtype), init_obj.shape)
                    yield_ssas.append(v.ssa)
                else:
                    assert isinstance(cur, PtrVal) and cur.offset is not None
                    off_v = self._broadcast_to(self._cast_val(cur.offset, init_obj.offset.dtype), init_obj.offset.shape)
                    yield_ssas.append(off_v.ssa)
            self._emit(f"scf.yield {', '.join(yield_ssas)} : {', '.join(iter_types)}")
        self._indent -= 1
        self._emit(f"}}{format_attr_dict(loop_attrs)}")

        self.env = saved_env
        for i, (name, kind, init_obj) in enumerate(carried):
            out_ssa = f"{loop_res_ssa}#{i}" if len(carried) > 1 else loop_res_ssa
            if kind == "val":
                self.env[name] = Val(ssa=out_ssa, dtype=init_obj.dtype, shape=init_obj.shape)
            else:
                self.env[name] = PtrVal(
                    base_ssa=init_obj.base_ssa,
                    base_dtype=init_obj.base_dtype,
                    offset=Val(ssa=out_ssa, dtype=init_obj.offset.dtype, shape=init_obj.offset.shape),
                    param_idx=init_obj.param_idx,
                    l2_hint=dict(init_obj.l2_hint),
                )

    def _lower_if(self, stmt: ast.If) -> None:
        cond = self._eval_expr(stmt.test)
        if not isinstance(cond, Val):
            self._lower_block(stmt.body if bool(unwrap_const(cond)) else stmt.orelse)
            return

        cond_b = self._cast_val(cond, tl.bool_)
        if cond_b.is_tensor:
            raise ValueError("scf.if condition must be a scalar boolean; use tl.where() for tensor masks")

        assigned = collect_assigned_names(list(stmt.body) + list(stmt.orelse))
        carried = [(n, self.env[n]) for n in assigned if n in self.env and isinstance(self.env[n], Val)]
        res_ssa = self._fresh("if") if carried else ""
        res_types = [v.mlir_type for _, v in carried]
        if carried:
            lhs_decl = f"{res_ssa}:{len(carried)}" if len(carried) > 1 else res_ssa
            self._emit(f"{lhs_decl} = scf.if {cond_b.ssa} -> ({', '.join(res_types)}) {{")
        else:
            self._emit(f"scf.if {cond_b.ssa} {{")

        saved_env = dict(self.env)
        self._indent += 1
        self._lower_block(stmt.body)
        if carried:
            then_y = [self._broadcast_to(self._cast_val(self._materialize(self.env[n], v.dtype), v.dtype), v.shape).ssa for n, v in carried]
            self._emit(f"scf.yield {', '.join(then_y)} : {', '.join(res_types)}")
        self._indent -= 1

        if stmt.orelse or carried:
            self._emit("} else {")
            self.env = dict(saved_env)
            self._indent += 1
            if stmt.orelse:
                self._lower_block(stmt.orelse)
            if carried:
                else_y = [self._broadcast_to(self._cast_val(self._materialize(self.env[n], v.dtype), v.dtype), v.shape).ssa for n, v in carried]
                self._emit(f"scf.yield {', '.join(else_y)} : {', '.join(res_types)}")
            self._indent -= 1
        self._emit("}")

        self.env = saved_env
        for i, (n, v) in enumerate(carried):
            self.env[n] = Val(ssa=f"{res_ssa}#{i}" if len(carried) > 1 else res_ssa, dtype=v.dtype, shape=v.shape)

    # --- Expressions ---

    def _eval_expr(self, node: ast.expr) -> Any:
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id not in self.env:
                raise NameError(f"Undefined symbol '{node.id}' at line {node.lineno}")
            return self.env[node.id]
        if isinstance(node, ast.Tuple):
            return tuple(self._eval_expr(e) for e in node.elts)
        if isinstance(node, ast.List):
            return [self._eval_expr(e) for e in node.elts]
        if isinstance(node, ast.UnaryOp):
            return self._lower_unaryop(node.op, self._eval_expr(node.operand))
        if isinstance(node, ast.BinOp):
            return self._lower_binop(node.op, self._eval_expr(node.left), self._eval_expr(node.right))
        if isinstance(node, ast.BoolOp):
            return self._lower_boolop(node)
        if isinstance(node, ast.Compare):
            return self._lower_compare(node)
        if isinstance(node, ast.IfExp):
            return self._lower_ifexp(node)
        if isinstance(node, ast.Subscript):
            return self._lower_subscript(node)
        if isinstance(node, ast.Attribute):
            return self._lower_attribute(node)
        if isinstance(node, ast.Call):
            return self._lower_call(node)
        raise NotImplementedError(f"Unsupported expression at line {node.lineno}: {type(node).__name__}")

    def _lower_unaryop(self, op: ast.unaryop, val: Any) -> Any:
        if not isinstance(val, (Val, PtrVal)):
            u = unwrap_const(val)
            return {ast.USub: lambda x: -x, ast.UAdd: lambda x: +x, ast.Invert: lambda x: ~x, ast.Not: lambda x: not x}[type(op)](u)
        if not isinstance(val, Val):
            raise TypeError(f"Unary op not supported on {val!r}")
        if isinstance(op, ast.UAdd):
            return val
        if isinstance(op, ast.USub):
            ssa = self._fresh("neg")
            if val.dtype.is_floating:
                self._emit(f"{ssa} = arith.negf {val.ssa} : {val.mlir_type}")
            else:
                z = self._broadcast_to(self._const_scalar(0, val.dtype), val.shape)
                self._emit(f"{ssa} = arith.subi {z.ssa}, {val.ssa} : {val.mlir_type}")
            return Val(ssa=ssa, dtype=val.dtype, shape=val.shape)
        b = self._cast_val(val, tl.bool_) if isinstance(op, ast.Not) else val
        ones = self._broadcast_to(self._const_scalar(True if b.dtype.is_bool else -1, b.dtype), b.shape)
        ssa = self._fresh("not")
        self._emit(f"{ssa} = arith.xori {b.ssa}, {ones.ssa} : {b.mlir_type}")
        return Val(ssa=ssa, dtype=b.dtype, shape=b.shape)

    def _lower_binop(self, op: ast.operator, lhs: Any, rhs: Any) -> Any:
        if isinstance(lhs, PtrVal) or isinstance(rhs, PtrVal):
            if isinstance(rhs, PtrVal) and isinstance(op, ast.Add):
                lhs, rhs = rhs, lhs
            if not isinstance(lhs, PtrVal) or not isinstance(op, (ast.Add, ast.Sub)):
                raise TypeError("Only pointer + offset and pointer - offset are supported")
            off_rhs = self._materialize(rhs, tl.int32)
            if isinstance(op, ast.Sub):
                off_rhs = self._lower_unaryop(ast.USub(), off_rhs)
            new_off = off_rhs if lhs.offset is None else self._lower_binop(ast.Add(), lhs.offset, off_rhs)
            return PtrVal(lhs.base_ssa, lhs.base_dtype, new_off, lhs.param_idx, dict(lhs.l2_hint))

        if not isinstance(lhs, Val) and not isinstance(rhs, Val):
            a, b = unwrap_const(lhs), unwrap_const(rhs)
            const_ops = {
                ast.Add: lambda x, y: x + y,
                ast.Sub: lambda x, y: x - y,
                ast.Mult: lambda x, y: x * y,
                ast.Div: lambda x, y: x / y,
                ast.FloorDiv: lambda x, y: x // y,
                ast.Mod: lambda x, y: x % y,
                ast.Pow: lambda x, y: x**y,
                ast.BitAnd: lambda x, y: x & y,
                ast.BitOr: lambda x, y: x | y,
                ast.BitXor: lambda x, y: x ^ y,
                ast.LShift: lambda x, y: x << y,
                ast.RShift: lambda x, y: x >> y,
            }
            if type(op) in const_ops:
                return const_ops[type(op)](a, b)

        lv, rv = self._align_pair(lhs, rhs, force_float=isinstance(op, ast.Div))
        dt, ty = lv.dtype, lv.mlir_type
        ssa = self._fresh("v")
        if isinstance(op, ast.FloorDiv) and dt.is_floating:
            q_ssa = self._fresh("q")
            self._emit(f"{q_ssa} = arith.divf {lv.ssa}, {rv.ssa} : {ty}")
            self._emit(f"{ssa} = math.floor {q_ssa} : {ty}")
            return Val(ssa=ssa, dtype=dt, shape=lv.shape)

        mnem_map = {
            ast.Add: "arith.addf" if dt.is_floating else "arith.addi",
            ast.Sub: "arith.subf" if dt.is_floating else "arith.subi",
            ast.Mult: "arith.mulf" if dt.is_floating else "arith.muli",
            ast.Div: "arith.divf",
            ast.FloorDiv: "arith.divsi" if dt.is_signed else "arith.divui",
            ast.Mod: "arith.remf" if dt.is_floating else ("arith.remsi" if dt.is_signed else "arith.remui"),
            ast.Pow: "math.powf" if dt.is_floating else "math.ipowi",
            ast.BitAnd: "arith.andi",
            ast.BitOr: "arith.ori",
            ast.BitXor: "arith.xori",
            ast.LShift: "arith.shli",
            ast.RShift: "arith.shrsi" if dt.is_signed else "arith.shrui",
        }
        if type(op) not in mnem_map:
            raise NotImplementedError(f"Unsupported binary op: {type(op).__name__}")
        self._emit(f"{ssa} = {mnem_map[type(op)]} {lv.ssa}, {rv.ssa} : {ty}")
        return Val(ssa=ssa, dtype=dt, shape=lv.shape)

    def _lower_boolop(self, node: ast.BoolOp) -> Any:
        vals = [self._eval_expr(v) for v in node.values]
        if all(not isinstance(v, Val) for v in vals):
            return all(unwrap_const(v) for v in vals) if isinstance(node.op, ast.And) else any(unwrap_const(v) for v in vals)
        op = ast.BitAnd() if isinstance(node.op, ast.And) else ast.BitOr()
        acc = self._cast_val(self._materialize(vals[0], tl.bool_), tl.bool_)
        for nxt in vals[1:]:
            acc = self._lower_binop(op, acc, self._cast_val(self._materialize(nxt, tl.bool_), tl.bool_))
        return acc

    def _lower_compare(self, node: ast.Compare) -> Any:
        left = self._eval_expr(node.left)
        rights = [self._eval_expr(c) for c in node.comparators]
        if not isinstance(left, Val) and all(not isinstance(r, Val) for r in rights):
            cur = unwrap_const(left)
            cmps = {ast.Eq: lambda a, b: a == b, ast.NotEq: lambda a, b: a != b, ast.Lt: lambda a, b: a < b,
                    ast.LtE: lambda a, b: a <= b, ast.Gt: lambda a, b: a > b, ast.GtE: lambda a, b: a >= b}
            for op, r in zip(node.ops, rights):
                rv = unwrap_const(r)
                if not cmps[type(op)](cur, rv):
                    return False
                cur = rv
            return True

        acc: Val | None = None
        cur_left = left
        for op, r in zip(node.ops, rights):
            lv, rv = self._align_pair(cur_left, r)
            ssa = self._fresh("cmp")
            if lv.dtype.is_floating:
                pred = {ast.Eq: "oeq", ast.NotEq: "one", ast.Lt: "olt", ast.LtE: "ole", ast.Gt: "ogt", ast.GtE: "oge"}[type(op)]
                self._emit(f"{ssa} = arith.cmpf {pred}, {lv.ssa}, {rv.ssa} : {lv.mlir_type}")
            else:
                s = lv.dtype.is_signed and not lv.dtype.is_bool
                pred = {ast.Eq: "eq", ast.NotEq: "ne", ast.Lt: "slt" if s else "ult",
                        ast.LtE: "sle" if s else "ule", ast.Gt: "sgt" if s else "ugt", ast.GtE: "sge" if s else "uge"}[type(op)]
                self._emit(f"{ssa} = arith.cmpi {pred}, {lv.ssa}, {rv.ssa} : {lv.mlir_type}")
            part = Val(ssa=ssa, dtype=tl.bool_, shape=lv.shape)
            acc = part if acc is None else self._lower_binop(ast.BitAnd(), acc, part)
            cur_left = r
        assert acc is not None
        return acc

    def _lower_ifexp(self, node: ast.IfExp) -> Any:
        cond = self._eval_expr(node.test)
        if not isinstance(cond, Val):
            return self._eval_expr(node.body if bool(unwrap_const(cond)) else node.orelse)
        return self._emit_select(cond, self._eval_expr(node.body), self._eval_expr(node.orelse))

    def _emit_select(self, cond: Any, x: Any, y: Any) -> Val:
        xv, yv = self._align_pair(x, y)
        cv = self._cast_val(self._materialize(cond, tl.bool_), tl.bool_)
        shape = broadcast_shapes(cv.shape, xv.shape)
        xv, yv = self._broadcast_to(xv, shape), self._broadcast_to(yv, shape)
        if cv.is_tensor and cv.shape != shape:
            cv = self._broadcast_to(cv, shape)
        ssa = self._fresh("sel")
        ty_suffix = f"{cv.mlir_type}, {xv.mlir_type}" if cv.is_tensor else xv.mlir_type
        self._emit(f"{ssa} = arith.select {cv.ssa}, {xv.ssa}, {yv.ssa} : {ty_suffix}")
        return Val(ssa=ssa, dtype=xv.dtype, shape=shape)

    def _lower_subscript(self, node: ast.Subscript) -> Any:
        base = self._eval_expr(node.value)
        if isinstance(base, (tuple, list, dict)):
            return base[self._eval_expr(node.slice)]
        if not isinstance(base, Val):
            raise TypeError(f"Unsupported subscript base: {base!r}")
        elts = list(node.slice.elts) if isinstance(node.slice, ast.Tuple) else [node.slice]
        cur, axis = base, 0
        for elt in elts:
            if isinstance(elt, ast.Slice) and elt.lower is None and elt.upper is None and elt.step is None:
                axis += 1
            elif isinstance(elt, ast.Constant) and elt.value is None:
                new_shape = cur.shape[:axis] + (1,) + cur.shape[axis:]
                ssa = self._fresh("exp")
                self._emit(
                    f"{ssa} = tenon_hl.expand_dims {cur.ssa} {{axis = {axis} : i64}} : {cur.mlir_type} -> {mlir_type(cur.dtype, new_shape)}"
                )
                cur = Val(ssa=ssa, dtype=cur.dtype, shape=new_shape)
                axis += 1
            else:
                raise NotImplementedError(f"Unsupported tensor subscript slice at line {node.lineno}: {ast.dump(elt)}")
        return cur

    def _lower_attribute(self, node: ast.Attribute) -> Any:
        val = self._eval_expr(node.value)
        if isinstance(val, Val):
            if node.attr == "T":
                return self._emit_permute(val, tuple(reversed(range(len(val.shape)))))
            if node.attr == "dtype":
                return val.dtype
            if node.attr == "shape":
                return val.shape
        return getattr(val, node.attr)

    def _emit_permute(self, val: Val, dims: Sequence[int]) -> Val:
        dims_t = tuple(int(d) for d in dims)
        new_shape = tuple(val.shape[d] for d in dims_t)
        ssa = self._fresh("perm")
        self._emit(
            f'{ssa} = "tenon_hl.permute"({val.ssa}) {{dims = array<i64: {", ".join(str(d) for d in dims_t)}>}} '
            f": ({val.mlir_type}) -> {mlir_type(val.dtype, new_shape)}"
        )
        return Val(ssa=ssa, dtype=val.dtype, shape=new_shape)

    # --- Calls ---

    def _call_target(self, node: ast.Call) -> tuple[str | None, str]:
        if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
            return node.func.value.id, node.func.attr
        if isinstance(node.func, ast.Name):
            return None, node.func.id
        if isinstance(node.func, ast.Attribute):
            return "__method__", node.func.attr
        raise NotImplementedError(f"Unsupported call expression: {ast.dump(node)}")

    def _lower_call(self, node: ast.Call) -> Any:
        ns, name = self._call_target(node)
        args = [self._eval_expr(a) for a in node.args]
        kwargs = {kw.arg: self._eval_expr(kw.value) for kw in node.keywords if kw.arg is not None}

        if isinstance(node.func, ast.Attribute) and ns not in TRITON_NS and ns not in TLX_NS and ns != "math":
            recv = self._eval_expr(node.func.value)
            if isinstance(recv, Val):
                if name == "to":
                    return self._cast_val(recv, args[0] if args else kwargs["dtype"])
                if name == "reshape":
                    shape = tuple(int(unwrap_const(d)) for d in (args[0] if args else kwargs["shape"]))
                    ssa = self._fresh("rsh")
                    self._emit(f'{ssa} = "tenon_hl.reshape"({recv.ssa}) : ({recv.mlir_type}) -> {mlir_type(recv.dtype, shape)}')
                    return Val(ssa=ssa, dtype=recv.dtype, shape=shape)
                if name == "trans":
                    dims = tuple(int(unwrap_const(d)) for d in args) if args else tuple(reversed(range(len(recv.shape))))
                    return self._emit_permute(recv, dims)
            raise NotImplementedError(f"Unsupported method call .{name}() on {recv!r}")

        if ns is None:
            if name in ("float", "int", "bool"):
                val = args[0]
                if not isinstance(val, Val):
                    return {"float": float, "int": int, "bool": bool}[name](unwrap_const(val))
                return self._cast_val(val, {"float": tl.float32, "int": tl.int32, "bool": tl.bool_}[name])
            if name in ("min", "max"):
                if all(not isinstance(a, Val) for a in args):
                    return (min if name == "min" else max)(*(unwrap_const(a) for a in args))
                return self._emit_minmax(args[0], args[1], is_max=(name == "max"))
            if name == "abs":
                return self._emit_unary_math("abs", args[0])
            if name == "cdiv":
                return self._lower_cdiv(args[0], args[1])
            raise NotImplementedError(f"Unsupported bare function call '{name}()'")

        if ns == "math":
            if all(not isinstance(a, Val) for a in args):
                return getattr(math, name)(*(unwrap_const(a) for a in args))
            return self._emit_unary_math(name, args[0])
        if ns in TRITON_NS:
            return self._lower_tl_call(name, args, kwargs)
        if ns in TLX_NS:
            return self._lower_tlx_call(name, args, kwargs)
        raise NotImplementedError(f"Unsupported call '{ns}.{name}()'")

    def _lower_cdiv(self, x: Any, y: Any) -> Any:
        if not isinstance(x, Val) and not isinstance(y, Val):
            return tl.cdiv(unwrap_const(x), unwrap_const(y))
        return self._lower_binop(ast.FloorDiv(), self._lower_binop(ast.Sub(), self._lower_binop(ast.Add(), x, y), 1), y)

    def _emit_minmax(self, a: Any, b: Any, *, is_max: bool) -> Val:
        lv, rv = self._align_pair(a, b)
        ssa = self._fresh("max" if is_max else "min")
        if lv.dtype.is_floating:
            op = "arith.maximumf" if is_max else "arith.minimumf"
        else:
            op = ("arith.maxsi" if is_max else "arith.minsi") if lv.dtype.is_signed else ("arith.maxui" if is_max else "arith.minui")
        self._emit(f"{ssa} = {op} {lv.ssa}, {rv.ssa} : {lv.mlir_type}")
        return Val(ssa=ssa, dtype=lv.dtype, shape=lv.shape)

    def _emit_unary_math(self, name: str, arg: Any) -> Any:
        if not isinstance(arg, Val):
            u = float(unwrap_const(arg))
            fn_map = {
                "exp": math.exp, "exp2": lambda v: 2.0**v, "log": math.log, "log2": math.log2,
                "tanh": math.tanh, "sqrt": math.sqrt, "rsqrt": lambda v: 1.0 / math.sqrt(v),
                "abs": abs, "sin": math.sin, "cos": math.cos, "floor": math.floor, "ceil": math.ceil,
                "erf": math.erf, "sigmoid": lambda v: 1.0 / (1.0 + math.exp(-v)),
            }
            if name in fn_map:
                return fn_map[name](u)

        v = self._materialize(arg)
        if name == "abs":
            ssa = self._fresh("abs")
            self._emit(f"{ssa} = {'math.absf' if v.dtype.is_floating else 'math.absi'} {v.ssa} : {v.mlir_type}")
            return Val(ssa=ssa, dtype=v.dtype, shape=v.shape)
        if not v.dtype.is_floating:
            v = self._cast_val(v, tl.float32)
        if name == "sigmoid":
            one = self._broadcast_to(self._const_scalar(1.0, v.dtype), v.shape)
            return self._lower_binop(ast.Div(), one, self._lower_binop(ast.Add(), one, self._emit_unary_math("exp", self._lower_unaryop(ast.USub(), v))))
        if name in ("exp", "exp2", "log", "log2", "tanh", "rsqrt", "sqrt", "sin", "cos", "floor", "ceil", "erf"):
            ssa = self._fresh(name)
            self._emit(f"{ssa} = math.{name} {v.ssa} : {v.mlir_type}")
            return Val(ssa=ssa, dtype=v.dtype, shape=v.shape)
        raise NotImplementedError(f"Unsupported unary math op: {name}")

    def _lower_tl_call(self, name: str, args: list[Any], kwargs: dict[str, Any]) -> Any:
        if name == "cdiv":
            return self._lower_cdiv(args[0], args[1])
        if name == "next_power_of_2":
            return tl.next_power_of_2(unwrap_const(args[0]))
        if name in ("program_id", "num_programs"):
            axis = int(unwrap_const(args[0] if args else kwargs["axis"]))
            ssa = self._fresh(f"{'pid' if name == 'program_id' else 'nprog'}{axis}_")
            self._emit(f"{ssa} = tenon_hl.{name} {{axis = {axis} : i32}} : i32")
            return Val(ssa=ssa, dtype=tl.int32, shape=())
        if name == "arange":
            start, end = int(unwrap_const(args[0])), int(unwrap_const(args[1]))
            shape = (end - start,)
            ssa = self._fresh("rng")
            self._emit(f"{ssa} = tenon_hl.arange {{start = {start} : i64, end = {end} : i64}} : {mlir_type(tl.int32, shape)}")
            return Val(ssa=ssa, dtype=tl.int32, shape=shape)
        if name in ("zeros", "full"):
            shape = tuple(int(unwrap_const(d)) for d in (args[0] if args else kwargs["shape"]))
            if name == "zeros":
                dt = args[1] if len(args) > 1 else kwargs.get("dtype", tl.float32)
                fill_val = 0.0 if dt.is_floating else 0
            else:
                fill_val = args[1] if len(args) > 1 else kwargs["value"]
                dt = args[2] if len(args) > 2 else kwargs.get("dtype")
                if dt is None:
                    dt = fill_val.dtype if isinstance(fill_val, Val) else (tl.float32 if isinstance(unwrap_const(fill_val), float) else tl.int32)
            return self._broadcast_to(self._cast_val(self._materialize(fill_val, dt), dt), shape)
        if name == "load":
            return self._emit_load(
                args[0] if args else kwargs["pointer"],
                mask=args[1] if len(args) > 1 else kwargs.get("mask"),
                other=args[2] if len(args) > 2 else kwargs.get("other"),
            )
        if name == "store":
            self._emit_store(
                args[0] if args else kwargs["pointer"],
                args[1] if len(args) > 1 else kwargs["value"],
                mask=args[2] if len(args) > 2 else kwargs.get("mask"),
            )
            return None
        if name == "atomic_add":
            return self._emit_atomic_add(
                args[0] if args else kwargs["pointer"],
                args[1] if len(args) > 1 else kwargs["val"],
                mask=args[2] if len(args) > 2 else kwargs.get("mask"),
                sem=kwargs.get("sem"),
                scope=kwargs.get("scope"),
            )
        if name == "dot":
            return self._emit_dot(
                args[0] if args else kwargs["input"],
                args[1] if len(args) > 1 else kwargs["other"],
                acc=args[2] if len(args) > 2 else kwargs.get("acc"),
                out_dtype=kwargs.get("out_dtype", tl.float32),
            )
        if name == "dot_scaled":
            return self._emit_dot_scaled(
                args[0] if len(args) > 0 else kwargs["lhs"],
                args[1] if len(args) > 1 else kwargs["lhs_scale"],
                args[2] if len(args) > 2 else kwargs["lhs_format"],
                args[3] if len(args) > 3 else kwargs["rhs"],
                args[4] if len(args) > 4 else kwargs["rhs_scale"],
                args[5] if len(args) > 5 else kwargs["rhs_format"],
                acc=args[6] if len(args) > 6 else kwargs.get("acc"),
                out_dtype=kwargs.get("out_dtype", tl.float32),
            )
        if name in ("sum", "max", "min", "argmax", "argmin"):
            return self._emit_reduce(
                args[0] if args else kwargs["input"],
                kind=name,
                axis=args[1] if len(args) > 1 else kwargs.get("axis"),
                keep_dims=bool(args[2] if len(args) > 2 else kwargs.get("keep_dims", False)),
            )
        if name in ("cumsum", "cumprod"):
            return self._emit_scan(
                args[0] if args else kwargs["input"],
                kind="sum" if name == "cumsum" else "prod",
                axis=int(unwrap_const(args[1] if len(args) > 1 else kwargs.get("axis", 0))),
                reverse=bool(unwrap_const(args[2] if len(args) > 2 else kwargs.get("reverse", False))),
                exclusive=bool(unwrap_const(args[3] if len(args) > 3 else kwargs.get("exclusive", False))),
            )
        if name == "where":
            return self._emit_select(args[0], args[1], args[2])
        if name in ("maximum", "minimum"):
            return self._emit_minmax(args[0], args[1], is_max=(name == "maximum"))
        if name == "clamp":
            return self._emit_minmax(self._emit_minmax(args[0], args[1], is_max=True), args[2], is_max=False)
        if name == "cast":
            return self._cast_val(self._materialize(args[0]), args[1] if len(args) > 1 else kwargs["dtype"])
        if name == "trans":
            v = args[0]
            dims = tuple(int(unwrap_const(d)) for d in args[1:]) if len(args) > 1 else tuple(reversed(range(len(v.shape))))
            return self._emit_permute(v, dims)
        if name == "permute":
            return self._emit_permute(args[0], tuple(int(unwrap_const(d)) for d in (args[1] if len(args) > 1 else kwargs["dims"])))
        if name == "reshape":
            v = args[0]
            shape = tuple(int(unwrap_const(d)) for d in (args[1] if len(args) > 1 else kwargs["shape"]))
            ssa = self._fresh("rsh")
            self._emit(f'{ssa} = "tenon_hl.reshape"({v.ssa}) : ({v.mlir_type}) -> {mlir_type(v.dtype, shape)}')
            return Val(ssa=ssa, dtype=v.dtype, shape=shape)
        if name == "broadcast_to":
            return self._broadcast_to(self._materialize(args[0]), tuple(int(unwrap_const(d)) for d in (args[1] if len(args) > 1 else kwargs["shape"])))
        if name == "expand_dims":
            v = args[0]
            ax = int(unwrap_const(args[1] if len(args) > 1 else kwargs["axis"]))
            ax = ax + len(v.shape) + 1 if ax < 0 else ax
            new_shape = v.shape[:ax] + (1,) + v.shape[ax:]
            ssa = self._fresh("exp")
            self._emit(f"{ssa} = tenon_hl.expand_dims {v.ssa} {{axis = {ax} : i64}} : {v.mlir_type} -> {mlir_type(v.dtype, new_shape)}")
            return Val(ssa=ssa, dtype=v.dtype, shape=new_shape)
        if name == "gather":
            inp = args[0]
            idx = self._cast_val(self._materialize(args[1], tl.int32), tl.int32)
            ax = int(unwrap_const(args[2] if len(args) > 2 else kwargs.get("axis", 0)))
            ax = ax + len(inp.shape) if ax < 0 else ax
            ssa = self._fresh("gath")
            self._emit(
                f'{ssa} = "tenon_hl.gather"({inp.ssa}, {idx.ssa}) {{axis = {ax} : i64}} : ({inp.mlir_type}, {idx.mlir_type}) -> {mlir_type(inp.dtype, idx.shape)}'
            )
            return Val(ssa=ssa, dtype=inp.dtype, shape=idx.shape)
        if name in ("exp", "exp2", "log", "log2", "tanh", "rsqrt", "sqrt", "abs", "sin", "cos", "floor", "ceil", "sigmoid", "erf"):
            return self._emit_unary_math(name, args[0])
        raise NotImplementedError(f"Unsupported tl.{name}() call")

    def _emit_load(self, ptr: Any, *, mask: Any = None, other: Any = None) -> Val:
        if not isinstance(ptr, PtrVal):
            raise TypeError(f"tl.load expects a pointer expression, got {ptr!r}")
        off_v = ptr.offset if ptr.offset is not None else self._const_scalar(0, tl.int32)
        shape = off_v.shape
        mask_v: Val | None = None
        if mask is not None:
            mask_v = self._cast_val(self._materialize(mask, tl.bool_), tl.bool_)
            shape = broadcast_shapes(shape, mask_v.shape)
            mask_v = self._broadcast_to(mask_v, shape)
        off_v = self._broadcast_to(off_v, shape)
        other_v = (
            self._broadcast_to(self._cast_val(self._materialize(other, ptr.base_dtype), ptr.base_dtype), shape)
            if other is not None
            else None
        )

        attrs: dict[str, str] = {"vec_width": "1 : i64"}
        l2_src = ptr.l2_hint or self._global_l2_hint
        if l2_src.get("load_mode", "default") != "default":
            attrs["tenon.l2_load_mode"] = mlir_str(l2_src["load_mode"])
            attrs["tenon.l2_load_mode_id"] = f"{int(l2_src['load_mode_code'])} : i64"

        parts = [f"{ptr.base_ssa}[{off_v.ssa}]"]
        op_types = [ptr.memref_type, off_v.mlir_type]
        if mask_v is not None:
            parts.append(f"mask {mask_v.ssa}")
            op_types.append(mask_v.mlir_type)
        if other_v is not None:
            parts.append(f"other {other_v.ssa}")
            op_types.append(other_v.mlir_type)

        ssa = self._fresh("ld")
        self._emit(
            f"{ssa} = tenon_hl.load {' '.join(parts)}{format_attr_dict(attrs)} : ({', '.join(op_types)}) -> {mlir_type(ptr.base_dtype, shape)}"
        )
        return Val(ssa=ssa, dtype=ptr.base_dtype, shape=shape)

    def _emit_store(self, ptr: Any, value: Any, *, mask: Any = None) -> None:
        if not isinstance(ptr, PtrVal):
            raise TypeError(f"tl.store expects a pointer expression, got {ptr!r}")
        off_v = ptr.offset if ptr.offset is not None else self._const_scalar(0, tl.int32)
        val_v = self._cast_val(self._materialize(value, ptr.base_dtype), ptr.base_dtype)
        shape = broadcast_shapes(off_v.shape, val_v.shape)
        mask_v: Val | None = None
        if mask is not None:
            mask_v = self._cast_val(self._materialize(mask, tl.bool_), tl.bool_)
            shape = broadcast_shapes(shape, mask_v.shape)
            mask_v = self._broadcast_to(mask_v, shape)
        off_v, val_v = self._broadcast_to(off_v, shape), self._broadcast_to(val_v, shape)

        attrs: dict[str, str] = {"vec_width": "1 : i64"}
        l2_src = ptr.l2_hint or self._global_l2_hint
        if l2_src.get("store_mode", "default") != "default":
            attrs["tenon.l2_store_mode"] = mlir_str(l2_src["store_mode"])
            attrs["tenon.l2_store_mode_id"] = f"{int(l2_src['store_mode_code'])} : i64"

        mask_part = f" mask {mask_v.ssa}" if mask_v is not None else ""
        ty_list = [val_v.mlir_type, ptr.memref_type, off_v.mlir_type] + ([mask_v.mlir_type] if mask_v is not None else [])
        self._emit(
            f"tenon_hl.store {val_v.ssa}, {ptr.base_ssa}[{off_v.ssa}]{mask_part}{format_attr_dict(attrs)} : {', '.join(ty_list)}"
        )

    def _emit_atomic_add(self, ptr: Any, val: Any, *, mask: Any = None, sem: str | None = None, scope: str | None = None) -> Val:
        if not isinstance(ptr, PtrVal):
            raise TypeError(f"tl.atomic_add expects a pointer expression, got {ptr!r}")
        off_v = ptr.offset if ptr.offset is not None else self._const_scalar(0, tl.int32)
        val_v = self._cast_val(self._materialize(val, ptr.base_dtype), ptr.base_dtype)
        shape = broadcast_shapes(off_v.shape, val_v.shape)
        mask_v: Val | None = None
        if mask is not None:
            mask_v = self._cast_val(self._materialize(mask, tl.bool_), tl.bool_)
            shape = broadcast_shapes(shape, mask_v.shape)
            mask_v = self._broadcast_to(mask_v, shape)
        off_v, val_v = self._broadcast_to(off_v, shape), self._broadcast_to(val_v, shape)

        attrs = {k: mlir_str(v) for k, v in (("sem", sem), ("scope", scope)) if v}
        mask_part = f" mask {mask_v.ssa}" if mask_v is not None else ""
        op_types = [ptr.memref_type, off_v.mlir_type, val_v.mlir_type] + ([mask_v.mlir_type] if mask_v is not None else [])
        ssa = self._fresh("atom")
        self._emit(
            f"{ssa} = tenon_hl.atomic_add {ptr.base_ssa}[{off_v.ssa}], {val_v.ssa}{mask_part}"
            f"{format_attr_dict(attrs)} : ({', '.join(op_types)}) -> {val_v.mlir_type}"
        )
        return Val(ssa=ssa, dtype=ptr.base_dtype, shape=shape)

    def _emit_dot(self, lhs: Val, rhs: Val, *, acc: Val | None = None, out_dtype: tl.dtype = tl.float32) -> Val:
        if not (isinstance(lhs, Val) and isinstance(rhs, Val)) or len(lhs.shape) != 2 or len(rhs.shape) != 2:
            raise ValueError(f"tl.dot requires 2D tensor operands, got {lhs!r} and {rhs!r}")
        m, k1 = lhs.shape
        k2, n = rhs.shape
        if k1 != k2:
            raise ValueError(f"tl.dot inner dimension mismatch: {lhs.shape} x {rhs.shape}")
        res_dt = acc.dtype if acc is not None else out_dtype
        res_shape = (m, n)
        operands, op_types = [lhs.ssa, rhs.ssa], [lhs.mlir_type, rhs.mlir_type]
        if acc is not None:
            acc_v = self._broadcast_to(self._cast_val(acc, res_dt), res_shape)
            operands.append(acc_v.ssa)
            op_types.append(acc_v.mlir_type)

        attrs: dict[str, str] = {
            "tenon.m": f"{m} : i64",
            "tenon.n": f"{n} : i64",
            "tenon.k": f"{k1} : i64",
            "tenon.dtype": mlir_str(f"{lhs.dtype.mlir_type}_{res_dt.mlir_type}"),
        }
        attrs.update(self._active_tile_attrs)
        attrs.update(self._active_structure_attrs)

        ssa = self._fresh("dot")
        self._emit(
            f"{ssa} = tenon_hl.dot({', '.join(operands)}){format_attr_dict(attrs)} : ({', '.join(op_types)}) -> {mlir_type(res_dt, res_shape)}"
        )
        return Val(ssa=ssa, dtype=res_dt, shape=res_shape)

    def _emit_dot_scaled(
        self,
        lhs: Val,
        lhs_scale: Val,
        lhs_format: Any,
        rhs: Val,
        rhs_scale: Val,
        rhs_format: Any,
        *,
        acc: Val | None = None,
        out_dtype: tl.dtype = tl.float32,
    ) -> Val:
        if not (isinstance(lhs, Val) and isinstance(rhs, Val)) or len(lhs.shape) != 2 or len(rhs.shape) != 2:
            raise ValueError(f"tl.dot_scaled requires 2D tensor operands, got {lhs!r} and {rhs!r}")
        lf = str(lhs_format.const_val if isinstance(lhs_format, Val) else lhs_format).lower()
        rf = str(rhs_format.const_val if isinstance(rhs_format, Val) else rhs_format).lower()
        m, k1 = lhs.shape
        k2, n = rhs.shape
        if k1 != k2:
            raise ValueError(f"tl.dot_scaled inner dimension mismatch: {lhs.shape} x {rhs.shape}")
        logical_k = k1 * 2 if (lf == "e2m1" and rf == "e2m1") else k1
        if lf == "e2m1" and rf == "e2m1":
            mx_dtype = "mxfp4_e2m1_f32"
        elif lf == "e5m2" and rf == "e5m2":
            mx_dtype = "mxfp8_e5m2_f32"
        else:
            mx_dtype = "mxfp8_e4m3_f32"
        res_dt = acc.dtype if acc is not None else out_dtype
        res_shape = (m, n)
        operands, op_types = [lhs.ssa, rhs.ssa], [lhs.mlir_type, rhs.mlir_type]
        if acc is not None:
            acc_v = self._broadcast_to(self._cast_val(acc, res_dt), res_shape)
            operands.append(acc_v.ssa)
            op_types.append(acc_v.mlir_type)
        attrs: dict[str, str] = {
            "tenon.m": f"{m} : i64",
            "tenon.n": f"{n} : i64",
            "tenon.k": f"{logical_k} : i64",
            "tenon.dtype": mlir_str(mx_dtype),
            "tenon.mx_lhs_fmt": mlir_str(lf),
            "tenon.mx_rhs_fmt": mlir_str(rf),
        }
        attrs.update(self._active_tile_attrs)
        attrs.update(self._active_structure_attrs)
        ssa = self._fresh("dot_mx")
        self._emit(
            f"{ssa} = tenon_hl.dot({', '.join(operands)}){format_attr_dict(attrs)} : ({', '.join(op_types)}) -> {mlir_type(res_dt, res_shape)}"
        )
        return Val(ssa=ssa, dtype=res_dt, shape=res_shape)

    def _emit_reduce(self, inp: Val, *, kind: str, axis: int | None, keep_dims: bool) -> Val:
        if not isinstance(inp, Val) or not inp.is_tensor:
            raise ValueError(f"tl.{kind} requires a tensor operand, got {inp!r}")
        if axis is None:
            cur = inp
            for ax in reversed(range(len(inp.shape))):
                cur = self._emit_reduce(cur, kind=kind, axis=ax, keep_dims=keep_dims)
            return cur
        ax = int(unwrap_const(axis))
        ax = ax + len(inp.shape) if ax < 0 else ax
        if ax < 0 or ax >= len(inp.shape):
            raise ValueError(f"Reduction axis {axis} out of range for shape {inp.shape}")
        out_shape = (inp.shape[:ax] + (1,) + inp.shape[ax + 1 :]) if keep_dims else (inp.shape[:ax] + inp.shape[ax + 1 :])
        out_dt = tl.int32 if kind in ("argmax", "argmin") else inp.dtype
        ssa = self._fresh("red")
        self._emit(
            f"{ssa} = tenon_hl.reduce({inp.ssa}) {{kind = {mlir_str(kind)}, axis = {ax} : i64, keep_dims = {mlir_bool(keep_dims)}}} : "
            f"({inp.mlir_type}) -> {mlir_type(out_dt, out_shape)}"
        )
        return Val(ssa=ssa, dtype=out_dt, shape=out_shape)

    def _emit_scan(self, inp: Val, *, kind: str, axis: int, reverse: bool, exclusive: bool = False) -> Val:
        if not isinstance(inp, Val) or not inp.is_tensor:
            raise ValueError("tl.cumsum/cumprod requires a tensor operand")
        ax = axis + len(inp.shape) if axis < 0 else axis
        ssa = self._fresh("scan")
        self._emit(
            f'{ssa} = "tenon_hl.scan"({inp.ssa}) {{kind = {mlir_str(kind)}, axis = {ax} : i64, exclusive = {mlir_bool(exclusive)}, reverse = {mlir_bool(reverse)}}} : '
            f"({inp.mlir_type}) -> {inp.mlir_type}"
        )
        return Val(ssa=ssa, dtype=inp.dtype, shape=inp.shape)

    # --- Orthogonal `tlx` Hints ---

    def _record_hint_obj(self, hint: Any) -> None:
        if isinstance(hint, tlx.TileSpecHint):
            spec = {
                "bm": hint.bm, "bn": hint.bn, "bk": hint.bk,
                "double_buffer_l0c": hint.double_buffer_l0c, "double_buffer_ub": hint.double_buffer_ub,
                "num_stages": hint.num_stages, "split_k": hint.split_k, "swizzle_m": hint.swizzle_m,
            }
            fmt = format_attr_val(spec)
            self.func_attrs["tenon.tile_spec"] = fmt
            self._active_tile_attrs = {"tenon.tile_spec": fmt}
            self.tlx_summary["tile_spec"] = spec
        elif isinstance(hint, tlx.StructureHint):
            s_attrs = {
                "tenon.structure_kind": mlir_str(hint.kind),
                "tenon.diag_offset": f"{hint.diag_offset} : i64",
                "tenon.mask_source": mlir_str(hint.mask_source),
            }
            if hint.window_size > 0:
                s_attrs["tenon.window_size"] = f"{hint.window_size} : i64"
            if hint.block_size > 0:
                s_attrs["tenon.block_size"] = f"{hint.block_size} : i64"
            if hint.sparse_format != "none":
                s_attrs["tenon.sparse_format"] = mlir_str(hint.sparse_format)
            self._active_structure_attrs = dict(s_attrs)
            self._pending_loop_attrs.update(s_attrs)
            self.func_attrs.update(s_attrs)
            self.tlx_summary["structure"] = {
                "kind": hint.kind, "diag_offset": hint.diag_offset, "window_size": hint.window_size,
                "mask_source": hint.mask_source, "block_size": hint.block_size, "sparse_format": hint.sparse_format,
            }
        elif isinstance(hint, tlx.RecurrenceHint):
            r_attrs = {
                "tenon.recurrence_kind": mlir_str(hint.kind),
                "tenon.recurrence_eps": f"{format_float_literal(hint.eps_clamp, tl.float64)} : f64",
                "tenon.recurrence_iters": f"{hint.num_iters} : i64",
            }
            if hint.dim > 0:
                r_attrs["tenon.recurrence_dim"] = f"{hint.dim} : i64"
            self._pending_loop_attrs.update(r_attrs)
            self.func_attrs.update(r_attrs)
            self.tlx_summary["recurrence"] = {
                "kind": hint.kind, "eps_clamp": hint.eps_clamp, "num_iters": hint.num_iters, "dim": hint.dim,
            }
        elif isinstance(hint, tlx.VectorModeHint):
            self.func_attrs["tenon.vector_mode"] = mlir_str(hint.mode)
            self.func_attrs["tlx.vector_mode"] = mlir_str(hint.mode)
            self.func_attrs["tenon.simt_threads"] = f"{hint.simt_threads} : i64"
            self.func_attrs["tenon.vec_width_hint"] = f"{hint.vec_width} : i64"
            self.tlx_summary["vector_mode"] = {
                "mode": hint.mode, "simt_threads": hint.simt_threads, "vec_width": hint.vec_width,
            }
        elif isinstance(hint, tlx.L2CacheHint):
            d = {
                "load_mode": hint.load_mode_code,
                "store_mode": hint.store_mode_code,
                "load_mode_name": hint.load_mode,
                "store_mode_name": hint.store_mode,
                "swizzle_group_m": hint.swizzle_group_m,
            }
            self._global_l2_hint = {
                "load_mode": hint.load_mode,
                "store_mode": hint.store_mode,
                "load_mode_code": hint.load_mode_code,
                "store_mode_code": hint.store_mode_code,
            }
            self.func_attrs["tenon.l2_cache_hint"] = format_attr_val(d)
            self.tlx_summary["l2_cache_hint"] = d
        elif isinstance(hint, tlx.ScoreModHint):
            d = {"kind": hint.kind, "softcap": hint.softcap, "alibi": hint.alibi, "window_size": hint.window_size}
            fmt = format_attr_val(d)
            self.func_attrs["tenon.score_mod"] = fmt
            self._pending_loop_attrs["tenon.score_mod"] = fmt
            self.tlx_summary["score_mod"] = d
        elif isinstance(hint, tlx.EpilogueHint):
            d = {"dag_ops": list(hint.dag_ops), "required_sram_bytes": hint.required_sram_bytes, "fusion_space": hint.fusion_space}
            self.func_attrs["tenon.epilogue_hint"] = format_attr_val(d)
            self.tlx_summary["epilogue"] = d
        elif isinstance(hint, tlx.GroupedOffsetsHint):
            d = {"num_experts": hint.num_experts, "alignment": hint.alignment, "monotonic": hint.monotonic, "non_overlapping": hint.non_overlapping}
            fmt = format_attr_val(d)
            self.func_attrs["tenon.grouped_offsets"] = fmt
            self._pending_loop_attrs["tenon.grouped_offsets"] = fmt
            self.tlx_summary["grouped_offsets"] = d
        elif isinstance(hint, tlx.ImplicitConvMapHint):
            d = {
                "h": hint.h, "w": hint.w, "c": hint.c, "kh": hint.kh, "kw": hint.kw,
                "stride_h": hint.stride_h, "stride_w": hint.stride_w, "pad_h": hint.pad_h, "pad_w": hint.pad_w,
                "dilation_h": hint.dilation_h, "dilation_w": hint.dilation_w, "layout": hint.layout,
            }
            self.func_attrs["tenon.implicit_conv_map"] = format_attr_val(d)
            self.tlx_summary["implicit_conv_map"] = d

    def _lower_tlx_call(self, name: str, args: list[Any], kwargs: dict[str, Any]) -> Any:
        if name not in tlx.ALLOWED_TLX_HINTS:
            raise ASTAuditError(f"Disallowed tlx.{name}() call")

        if name in ("tile_spec", "vector_mode"):
            fn = tlx.tile_spec if name == "tile_spec" else tlx.vector_mode
            self._record_hint_obj(fn(*(unwrap_const(a) for a in args), **{k: unwrap_const(v) for k, v in kwargs.items()}))
            return None

        if name == "l2_cache_hint":
            ptr = args[0] if (args and isinstance(args[0], PtrVal)) else kwargs.pop("ptr", None)
            pos_rest = args[1:] if (args and isinstance(args[0], PtrVal)) else args
            hint = tlx.l2_cache_hint(None, *(unwrap_const(a) for a in pos_rest), **{k: unwrap_const(v) for k, v in kwargs.items()})
            self._record_hint_obj(hint)
            if isinstance(ptr, PtrVal):
                ptr.l2_hint.update(
                    {
                        "load_mode": hint.load_mode,
                        "store_mode": hint.store_mode,
                        "load_mode_code": hint.load_mode_code,
                        "store_mode_code": hint.store_mode_code,
                    }
                )
                return ptr
            return None

        if name == "structure":
            row_tile = kwargs.pop("row_tile", None)
            k_tiles = kwargs.pop("k_tiles", None)
            if len(args) >= 2 and not isinstance(args[0], str):
                row_tile, k_tiles = args[0], args[1]
                kind_str = kwargs.get("kind", "causal")
            elif args and isinstance(args[0], str):
                kind_str = args[0]
            else:
                kind_str = kwargs.get("kind", "causal")
            hint = tlx.structure(
                kind=unwrap_const(kind_str),
                diag_offset=unwrap_const(kwargs.get("diag_offset", 0)),
                window_size=unwrap_const(kwargs.get("window_size", -1)),
                mask_source=unwrap_const(kwargs.get("mask_source", "input_structure")),
                block_size=unwrap_const(kwargs.get("block_size", 0)),
                sparse_format=unwrap_const(kwargs.get("sparse_format", "none")),
            )
            self._record_hint_obj(hint)
            if row_tile is not None and k_tiles is not None:
                r_idx, k_idx = self._to_index(row_tile), self._to_index(k_tiles)
                klo_ssa, khi_ssa = self._fresh("klo"), self._fresh("khi")
                self._emit(
                    f"{klo_ssa}, {khi_ssa} = tenon_hl.structure_prune({r_idx}, {k_idx}) "
                    f"{{kind = {mlir_str(tlx.structure_kind_for_prune_op(hint.kind))}, diag_offset = {hint.diag_offset} : i64, "
                    f"mask_source = {mlir_str(hint.mask_source)}}} : (index, index) -> (index, index)"
                )
                return (self._from_index(klo_ssa, tl.int32), self._from_index(khi_ssa, tl.int32))
            return None

        if name == "recurrence":
            prev_state = args[0] if (args and isinstance(args[0], Val)) else kwargs.pop("prev_state", None)
            tile_input = args[1] if (len(args) > 1 and isinstance(args[1], Val)) else kwargs.pop("tile_input", None)
            hint = tlx.recurrence(
                kind=unwrap_const(kwargs.get("kind", "online_softmax")),
                eps_clamp=unwrap_const(kwargs.get("eps_clamp", 1e-6)),
                num_iters=unwrap_const(kwargs.get("num_iters", 1)),
                dim=unwrap_const(kwargs.get("dim", 0)),
            )
            self._record_hint_obj(hint)
            if isinstance(prev_state, Val) and isinstance(tile_input, Val):
                ssa = self._fresh("rec")
                self._emit(
                    f"{ssa} = tenon_hl.recurrence_step({prev_state.ssa}, {tile_input.ssa}) "
                    f"{{kind = {mlir_str(hint.kind)}, eps_clamp = {format_float_literal(hint.eps_clamp, tl.float64)} : f64, "
                    f"num_iters = {hint.num_iters} : i64}} : ({prev_state.mlir_type}, {tile_input.mlir_type}) -> {prev_state.mlir_type}"
                )
                return Val(ssa=ssa, dtype=prev_state.dtype, shape=prev_state.shape)
            return None

        if name == "grouped_offsets":
            offsets_ptr = args[0] if (args and isinstance(args[0], PtrVal)) else kwargs.pop("offsets", None)
            hint = tlx.grouped_offsets(
                num_experts=unwrap_const(kwargs.get("num_experts", 1)),
                alignment=unwrap_const(kwargs.get("alignment", 16)),
                monotonic=unwrap_const(kwargs.get("monotonic", True)),
                non_overlapping=unwrap_const(kwargs.get("non_overlapping", True)),
            )
            self._record_hint_obj(hint)
            if isinstance(offsets_ptr, PtrVal):
                ssa = self._fresh("grp_ok")
                self._emit(
                    f"{ssa} = tenon_hl.grouped_offsets_guard({offsets_ptr.base_ssa}) "
                    f"{{num_experts = {hint.num_experts} : i64, alignment = {hint.alignment} : i64}} : ({offsets_ptr.memref_type}) -> i1"
                )
                return Val(ssa=ssa, dtype=tl.bool_, shape=())
            return None

        if name == "epilogue":
            acc = args[0] if (args and isinstance(args[0], Val)) else kwargs.pop("acc", None)
            hint = tlx.epilogue(
                dag_ops=unwrap_const(kwargs.get("dag_ops", ())),
                required_sram_bytes=unwrap_const(kwargs.get("required_sram_bytes", 0)),
                fusion_space=unwrap_const(kwargs.get("fusion_space", "l0c_to_ub")),
            )
            self._record_hint_obj(hint)
            if isinstance(acc, Val) and hint.dag_ops:
                dag_str = "[" + ", ".join(mlir_str(op) for op in hint.dag_ops) + "]"
                ssa = self._fresh("epi")
                self._emit(
                    f"{ssa} = tenon_hl.epilogue_fuse({acc.ssa}) "
                    f"{{dag_ops = {dag_str}, required_sram_bytes = {hint.required_sram_bytes} : i64}} : ({acc.mlir_type}) -> {acc.mlir_type}"
                )
                return Val(ssa=ssa, dtype=acc.dtype, shape=acc.shape)
            return acc

        if name == "score_mod":
            scores = args[0] if (args and isinstance(args[0], Val)) else kwargs.pop("scores", None)
            hint = tlx.score_mod(
                kind=unwrap_const(kwargs.get("kind", "custom")),
                softcap=unwrap_const(kwargs.get("softcap", 0.0)),
                alibi=unwrap_const(kwargs.get("alibi", False)),
                window_size=unwrap_const(kwargs.get("window_size", -1)),
            )
            self._record_hint_obj(hint)
            return scores

        if name == "implicit_conv_map":
            linear_idx = args[0] if args else kwargs.pop("linear_idx", None)
            hint = tlx.implicit_conv_map(
                h=unwrap_const(kwargs["h"]),
                w=unwrap_const(kwargs["w"]),
                c=unwrap_const(kwargs["c"]),
                kh=unwrap_const(kwargs.get("kh", 3)),
                kw=unwrap_const(kwargs.get("kw", 3)),
                stride_h=unwrap_const(kwargs.get("stride_h", 1)),
                stride_w=unwrap_const(kwargs.get("stride_w", 1)),
                pad_h=unwrap_const(kwargs.get("pad_h", 0)),
                pad_w=unwrap_const(kwargs.get("pad_w", 0)),
                dilation_h=unwrap_const(kwargs.get("dilation_h", 1)),
                dilation_w=unwrap_const(kwargs.get("dilation_w", 1)),
                layout=unwrap_const(kwargs.get("layout", "nhwc")),
            )
            self._record_hint_obj(hint)
            if linear_idx is None:
                return None
            if not isinstance(linear_idx, Val) or not linear_idx.is_tensor:
                idx_ssa = self._to_index(linear_idx)
                r_ssa, c_ssa, ok_ssa = self._fresh("in_r"), self._fresh("in_c"), self._fresh("in_ok")
                self._emit(
                    f"{r_ssa}, {c_ssa}, {ok_ssa} = tenon_hl.implicit_conv_map({idx_ssa}) "
                    f"{{h = {hint.h} : i64, w = {hint.w} : i64, c = {hint.c} : i64, "
                    f"kh = {hint.kh} : i64, kw = {hint.kw} : i64, "
                    f"stride_h = {hint.stride_h} : i64, stride_w = {hint.stride_w} : i64, "
                    f"pad_h = {hint.pad_h} : i64, pad_w = {hint.pad_w} : i64}} : (index) -> (index, index, i1)"
                )
                return (self._from_index(r_ssa, tl.int32), self._from_index(c_ssa, tl.int32), Val(ssa=ok_ssa, dtype=tl.bool_, shape=()))
            oh = (hint.h + 2 * hint.pad_h - hint.dilation_h * (hint.kh - 1) - 1) // hint.stride_h + 1
            ow = (hint.w + 2 * hint.pad_w - hint.dilation_w * (hint.kw - 1) - 1) // hint.stride_w + 1
            rem_spatial = self._lower_binop(ast.Mod(), linear_idx, oh * ow)
            out_y = self._lower_binop(ast.FloorDiv(), rem_spatial, ow)
            out_x = self._lower_binop(ast.Mod(), rem_spatial, ow)
            in_row = self._lower_binop(ast.Sub(), self._lower_binop(ast.Mult(), out_y, hint.stride_h), hint.pad_h)
            in_col = self._lower_binop(ast.Sub(), self._lower_binop(ast.Mult(), out_x, hint.stride_w), hint.pad_w)
            in_bounds = self._lower_binop(
                ast.BitAnd(),
                self._lower_binop(ast.BitAnd(), self._cmp_int("sge", in_row, 0), self._cmp_int("slt", in_row, hint.h)),
                self._lower_binop(ast.BitAnd(), self._cmp_int("sge", in_col, 0), self._cmp_int("slt", in_col, hint.w)),
            )
            return (in_row, in_col, in_bounds)

        raise NotImplementedError(f"Unhandled tlx.{name}()")

    def _cmp_int(self, pred: str, lhs: Val, rhs_int: int) -> Val:
        lv, rv = self._align_pair(lhs, rhs_int)
        ssa = self._fresh("cmp")
        self._emit(f"{ssa} = arith.cmpi {pred}, {lv.ssa}, {rv.ssa} : {lv.mlir_type}")
        return Val(ssa=ssa, dtype=tl.bool_, shape=lv.shape)


def lower_kernel_to_mlir(
    fn_or_src: Callable[..., Any] | str,
    param_specs: Sequence[ParamSpec],
    *,
    hints: Sequence[Any] = (),
    audit: bool = True,
    require_mem_ops: bool = True,
) -> LoweredMLIR:
    """Audit and lower a Triton+`tlx` Python kernel function into TenonHL MLIR."""
    func_def, _ = parse_kernel_ast(fn_or_src)
    if not audit:
        raise ValueError("This frontend requires the kernel AST check")
    report = verify_portable_kernel_ast(fn_or_src, require_mem_ops=require_mem_ops)
    lowerer = _MLIRAstLowerer(fn_or_src, func_def, param_specs, extra_hints=hints)
    return LoweredMLIR(
        kernel_name=func_def.name,
        mlir=lowerer.lower(),
        runtime_params=tuple(lowerer.runtime_params),
        constexprs=dict(lowerer.constexprs),
        tlx_hints=dict(lowerer.tlx_summary),
        audit=report,
    )


__all__ = [
    "ASTAuditError",
    "ASTAuditReport",
    "ParamSpec",
    "LoweredMLIR",
    "parse_kernel_ast",
    "verify_portable_kernel_ast",
    "static_ast_audit_source",
    "lower_kernel_to_mlir",
]
