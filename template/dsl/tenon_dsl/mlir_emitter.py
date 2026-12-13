"""Canonical MLIR 18.1.8 emitter for TenonHL (`KernelIR` -> MLIR text)."""

from __future__ import annotations

from typing import Sequence

from .errors import DSLCompilationError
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
    RecurrenceStepOp,
    StructurePruneOp,
    TensorType,
    TileMatmulOp,
    ZeroTensorOp,
)

_FLOAT_BITS: dict[str, int] = {"f16": 16, "bf16": 16, "f32": 32}
_INT_BITS: dict[str, int] = {"i1": 1, "i8": 8, "i32": 32, "i64": 64}


def _escape_mlir_str(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _format_f64(value: float) -> str:
    return f"{float(value):.6e} : f64"


def _format_str_array(items: Sequence[str]) -> str:
    inner = ", ".join(_escape_mlir_str(s) for s in items)
    return f"[{inner}]"


def _emit_cast_lines(op: CastTensorOp, indent: str) -> list[str]:
    src = op.src_type.dtype
    dst = op.dst_type.dtype
    src_t = op.src_type.to_mlir()
    dst_t = op.dst_type.to_mlir()

    if src in _FLOAT_BITS and dst in _FLOAT_BITS:
        if _FLOAT_BITS[src] > _FLOAT_BITS[dst]:
            return [f"{indent}{op.result} = arith.truncf {op.operand} : {src_t} to {dst_t}"]
        if _FLOAT_BITS[src] < _FLOAT_BITS[dst]:
            return [f"{indent}{op.result} = arith.extf {op.operand} : {src_t} to {dst_t}"]
        # f16 <-> bf16 via f32 intermediate
        mid_t = TensorType(op.src_type.shape, "f32").to_mlir()
        tmp = f"{op.result}_f32"
        return [
            f"{indent}{tmp} = arith.extf {op.operand} : {src_t} to {mid_t}",
            f"{indent}{op.result} = arith.truncf {tmp} : {mid_t} to {dst_t}",
        ]

    if src in _INT_BITS and dst in _INT_BITS:
        if _INT_BITS[src] > _INT_BITS[dst]:
            return [f"{indent}{op.result} = arith.trunci {op.operand} : {src_t} to {dst_t}"]
        if _INT_BITS[src] < _INT_BITS[dst]:
            return [f"{indent}{op.result} = arith.extsi {op.operand} : {src_t} to {dst_t}"]

    if src in _FLOAT_BITS and dst in _INT_BITS:
        return [f"{indent}{op.result} = arith.fptosi {op.operand} : {src_t} to {dst_t}"]
    if src in _INT_BITS and dst in _FLOAT_BITS:
        return [f"{indent}{op.result} = arith.sitofp {op.operand} : {src_t} to {dst_t}"]

    raise DSLCompilationError(f"Unsupported cast from {src_t} to {dst_t}")


def _emit_ops(ops: Sequence[IROp], indent_level: int) -> list[str]:
    indent = "  " * indent_level
    lines: list[str] = []
    for op in ops:
        if isinstance(op, ConstIndexOp):
            lines.append(f"{indent}{op.result} = arith.constant {op.value} : index")
        elif isinstance(op, BinaryIndexOp):
            mnemonic = {"add": "arith.addi", "sub": "arith.subi", "mul": "arith.muli"}[op.op]
            lines.append(f"{indent}{op.result} = {mnemonic} {op.lhs}, {op.rhs} : index")
        elif isinstance(op, ZeroTensorOp):
            zero_lit = "0.000000e+00" if op.tensor_type.dtype in _FLOAT_BITS else "0"
            lines.append(
                f"{indent}{op.result} = arith.constant dense<{zero_lit}> : {op.tensor_type.to_mlir()}"
            )
        elif isinstance(op, CastTensorOp):
            lines.extend(_emit_cast_lines(op, indent))
        elif isinstance(op, BinaryTensorOp):
            is_float = op.tensor_type.dtype in _FLOAT_BITS
            mnemonic = {
                ("add", True): "arith.addf",
                ("sub", True): "arith.subf",
                ("mul", True): "arith.mulf",
                ("add", False): "arith.addi",
                ("sub", False): "arith.subi",
                ("mul", False): "arith.muli",
            }[(op.op, is_float)]
            lines.append(
                f"{indent}{op.result} = {mnemonic} {op.lhs}, {op.rhs} : {op.tensor_type.to_mlir()}"
            )
        elif isinstance(op, ExtractSliceOp):
            offs_s = ", ".join(str(o) for o in op.offsets)
            sizes_s = ", ".join(str(s) for s in op.sizes)
            strides_s = ", ".join(str(st) for st in op.strides)
            lines.append(
                f"{indent}{op.result} = tensor.extract_slice {op.source}[{offs_s}] "
                f"[{sizes_s}] [{strides_s}] : {op.src_type.to_mlir()} to {op.dst_type.to_mlir()}"
            )
        elif isinstance(op, TileMatmulOp):
            attrs = (
                f"diag_offset = {op.diag_offset} : i64, "
                f"dtype = {_escape_mlir_str(op.dtype)}, "
                f"k = {op.k} : i64, "
                f"m = {op.m} : i64, "
                f"n = {op.n} : i64, "
                f"structure = {_escape_mlir_str(op.structure)}"
            )
            in_types = f"{op.a_type.to_mlir()}, {op.b_type.to_mlir()}, {op.c_type.to_mlir()}"
            lines.append(
                f'{indent}{op.result} = "tenon_hl.tile_matmul"({op.a}, {op.b}, {op.c}) '
                f"{{{attrs}}} : ({in_types}) -> {op.c_type.to_mlir()}"
            )
        elif isinstance(op, StructurePruneOp):
            attrs = (
                f"diag_offset = {op.diag_offset} : i64, "
                f"kind = {_escape_mlir_str(op.kind)}, "
                f"mask_source = {_escape_mlir_str(op.mask_source)}"
            )
            lines.append(
                f'{indent}{op.k_lo}, {op.k_hi} = "tenon_hl.structure_prune"'
                f"({op.row_tile}, {op.k_tiles}) {{{attrs}}} : (index, index) -> (index, index)"
            )
        elif isinstance(op, RecurrenceStepOp):
            attrs = (
                f"eps_clamp = {_format_f64(op.eps_clamp)}, "
                f"kind = {_escape_mlir_str(op.kind)}, "
                f"num_iters = {op.num_iters} : i64"
            )
            in_types = f"{op.state_type.to_mlir()}, {op.input_type.to_mlir()}"
            lines.append(
                f'{indent}{op.result} = "tenon_hl.recurrence_step"'
                f"({op.prev_state}, {op.tile_input}) {{{attrs}}} : "
                f"({in_types}) -> {op.state_type.to_mlir()}"
            )
        elif isinstance(op, GroupedOffsetsGuardOp):
            attrs = (
                f"alignment = {op.alignment} : i64, "
                f"num_experts = {op.num_experts} : i64"
            )
            lines.append(
                f'{indent}{op.result} = "tenon_hl.grouped_offsets_guard"'
                f"({op.offsets}) {{{attrs}}} : ({op.offsets_type.to_mlir()}) -> i1"
            )
        elif isinstance(op, EpilogueFuseOp):
            attrs = (
                f"dag_ops = {_format_str_array(op.dag_ops)}, "
                f"required_sram_bytes = {op.required_sram_bytes} : i64"
            )
            acc_t = op.acc_type.to_mlir()
            lines.append(
                f'{indent}{op.result} = "tenon_hl.epilogue_fuse"'
                f"({op.acc}) {{{attrs}}} : ({acc_t}) -> {acc_t}"
            )
        elif isinstance(op, ImplicitConvMapOp):
            attrs = (
                f"c = {op.c} : i64, "
                f"h = {op.h} : i64, "
                f"kh = {op.kh} : i64, "
                f"kw = {op.kw} : i64, "
                f"pad_h = {op.pad_h} : i64, "
                f"pad_w = {op.pad_w} : i64, "
                f"stride_h = {op.stride_h} : i64, "
                f"stride_w = {op.stride_w} : i64, "
                f"w = {op.w} : i64"
            )
            lines.append(
                f'{indent}{op.in_row}, {op.in_col}, {op.in_bounds} = "tenon_hl.implicit_conv_map"'
                f"({op.linear_idx}) {{{attrs}}} : (index) -> (index, index, i1)"
            )
        elif isinstance(op, ForLoopOp):
            if op.iter_args:
                res_prefix = ", ".join(op.results) + " = "
                iter_str = ", ".join(f"{barg} = {init}" for barg, init, _ in op.iter_args)
                ret_types = ", ".join(t.to_mlir() for t in op.result_types)
                header = (
                    f"{indent}{res_prefix}scf.for {op.iv} = {op.lower} to {op.upper} "
                    f"step {op.step} iter_args({iter_str}) -> ({ret_types}) {{"
                )
            else:
                header = f"{indent}scf.for {op.iv} = {op.lower} to {op.upper} step {op.step} {{"
            lines.append(header)
            lines.extend(_emit_ops(op.body, indent_level + 1))
            if op.yields:
                y_vals = ", ".join(op.yields)
                y_types = ", ".join(t.to_mlir() for t in op.result_types)
                lines.append(f"{indent}  scf.yield {y_vals} : {y_types}")
            lines.append(f"{indent}}}")
        elif isinstance(op, IfOp):
            if op.results:
                res_prefix = ", ".join(op.results) + " = "
                ret_types = ", ".join(t.to_mlir() for t in op.result_types)
                lines.append(f"{indent}{res_prefix}scf.if {op.condition} -> ({ret_types}) {{")
            else:
                lines.append(f"{indent}scf.if {op.condition} {{")
            lines.extend(_emit_ops(op.then_body, indent_level + 1))
            if op.then_yields:
                y_vals = ", ".join(op.then_yields)
                y_types = ", ".join(t.to_mlir() for t in op.result_types)
                lines.append(f"{indent}  scf.yield {y_vals} : {y_types}")
            if op.else_body or op.else_yields:
                lines.append(f"{indent}}} else {{")
                lines.extend(_emit_ops(op.else_body, indent_level + 1))
                if op.else_yields:
                    e_vals = ", ".join(op.else_yields)
                    e_types = ", ".join(t.to_mlir() for t in op.result_types)
                    lines.append(f"{indent}  scf.yield {e_vals} : {e_types}")
            lines.append(f"{indent}}}")
        else:
            raise DSLCompilationError(f"Unsupported IR op for MLIR emission: {type(op).__name__}")
    return lines


def emit_mlir(ir: KernelIR) -> str:
    """Emit canonical MLIR 18.1.8 text (standard dialects + generic `tenon_hl` ops)."""
    lines: list[str] = []
    if ir.target is not None:
        lines.append(f"module attributes {{tenon.target = {_escape_mlir_str(ir.target)}}} {{")
    else:
        lines.append("module {")

    params_str = ", ".join(f"{p.name}: {p.type.to_mlir()}" for p in ir.params)
    if len(ir.return_types) == 0:
        sig_ret = ""
    elif len(ir.return_types) == 1:
        sig_ret = f" -> {ir.return_types[0].to_mlir()}"
    else:
        joined = ", ".join(t.to_mlir() for t in ir.return_types)
        sig_ret = f" -> ({joined})"

    lines.append(f"  func.func @{ir.name}({params_str}){sig_ret} {{")
    lines.extend(_emit_ops(ir.body, 2))

    if len(ir.returns) == 0:
        lines.append("    return")
    else:
        ret_vals = ", ".join(ir.returns)
        ret_types = ", ".join(t.to_mlir() for t in ir.return_types)
        lines.append(f"    return {ret_vals} : {ret_types}")

    lines.append("  }")
    lines.append("}")
    return "\n".join(lines) + "\n"


__all__ = ["emit_mlir"]
