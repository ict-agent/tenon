"""Canonical internal IR (KernelIR) shared by Triton+tlx and TileLang frontends."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Union

from .errors import DSLValidationError

CANONICAL_TARGETS: tuple[str, ...] = (
    "amd",
    "m1",
    "hygon_dcu",
    "ascend_910b3",
    "nv_pro6000",
    "nv_a100",
)

SUPPORTED_STRUCTURES: tuple[str, ...] = (
    "dense",
    "causal",
    "triangular_lower",
    "triangular_upper",
    "block_sparse",
)

PRUNABLE_STRUCTURES: tuple[str, ...] = (
    "causal",
    "triangular_lower",
    "triangular_upper",
    "block_sparse",
)

SUPPORTED_MASK_SOURCES: tuple[str, ...] = (
    "input_structure",
    "output_where",
)

SUPPORTED_RECURRENCES: tuple[str, ...] = (
    "online_softmax",
    "sinkhorn_birkhoff",
    "prefix_scan",
)

SUPPORTED_MATMUL_DTYPES: tuple[str, ...] = (
    "f16_f32",
    "bf16_f32",
    "f32_f32",
    "i8_i32",
)

_DTYPE_ALIASES: dict[str, str] = {
    "float16": "f16",
    "fp16": "f16",
    "f16": "f16",
    "bfloat16": "bf16",
    "bf16": "bf16",
    "float32": "f32",
    "fp32": "f32",
    "f32": "f32",
    "int8": "i8",
    "i8": "i8",
    "int32": "i32",
    "i32": "i32",
    "int64": "i64",
    "i64": "i64",
    "bool": "i1",
    "i1": "i1",
    "index": "index",
}

SUPPORTED_ELEMENT_DTYPES: tuple[str, ...] = (
    "f16",
    "bf16",
    "f32",
    "i8",
    "i32",
    "i64",
    "i1",
)

_MATMUL_DTYPE_MAP: dict[tuple[str, str, str], str] = {
    ("f16", "f16", "f32"): "f16_f32",
    ("bf16", "bf16", "f32"): "bf16_f32",
    ("f32", "f32", "f32"): "f32_f32",
    ("i8", "i8", "i32"): "i8_i32",
}


def _require_int(value: Any, name: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise DSLValidationError(f"'{name}' must be an integer, got {value!r}")
    if min_value is not None and value < min_value:
        raise DSLValidationError(
            f"'{name}' must be >= {min_value}, got {value}"
        )
    return value


def validate_target(target: str) -> str:
    if not isinstance(target, str) or target not in CANONICAL_TARGETS:
        raise DSLValidationError(
            f"Unknown target {target!r}; expected one of {CANONICAL_TARGETS}"
        )
    return target


def normalize_dtype(dtype: Any) -> str:
    if hasattr(dtype, "mlir_name") and isinstance(dtype.mlir_name, str):
        key = dtype.mlir_name
    elif isinstance(dtype, str):
        key = dtype.strip().lower()
    else:
        raise DSLValidationError(f"Unsupported dtype: {dtype!r}")
    if key not in _DTYPE_ALIASES:
        raise DSLValidationError(
            f"Unknown dtype {dtype!r}; supported: {SUPPORTED_ELEMENT_DTYPES}"
        )
    return _DTYPE_ALIASES[key]


def resolve_matmul_dtype(a_dtype: str, b_dtype: str, c_dtype: str) -> str:
    key = (normalize_dtype(a_dtype), normalize_dtype(b_dtype), normalize_dtype(c_dtype))
    if key not in _MATMUL_DTYPE_MAP:
        raise DSLValidationError(
            f"Unsupported tile_matmul operand dtypes (A={key[0]}, B={key[1]}, C={key[2]}); "
            f"supported combinations: {tuple(_MATMUL_DTYPE_MAP.keys())}"
        )
    return _MATMUL_DTYPE_MAP[key]


def validate_structure(
    kind: Any,
    diag_offset: Any = 0,
    mask_source: Any = "input_structure",
) -> tuple[str, int, str]:
    if not isinstance(kind, str) or kind not in SUPPORTED_STRUCTURES:
        raise DSLValidationError(
            f"Invalid structure kind {kind!r}; expected one of {SUPPORTED_STRUCTURES}"
        )
    offset = _require_int(diag_offset, "diag_offset")
    if not isinstance(mask_source, str) or mask_source not in SUPPORTED_MASK_SOURCES:
        raise DSLValidationError(
            f"Invalid mask_source {mask_source!r}; expected one of {SUPPORTED_MASK_SOURCES}"
        )
    return kind, offset, mask_source


def validate_recurrence(
    kind: Any,
    eps_clamp: Any = 1e-12,
    num_iters: Any = 1,
) -> tuple[str, float, int]:
    if not isinstance(kind, str) or kind not in SUPPORTED_RECURRENCES:
        raise DSLValidationError(
            f"Invalid recurrence kind {kind!r}; expected one of {SUPPORTED_RECURRENCES}"
        )
    if isinstance(eps_clamp, bool) or not isinstance(eps_clamp, (int, float)):
        raise DSLValidationError(
            f"'eps_clamp' must be a positive finite float, got {eps_clamp!r}"
        )
    eps = float(eps_clamp)
    if not math.isfinite(eps) or eps <= 0.0:
        raise DSLValidationError(
            f"'eps_clamp' must be finite and > 0.0, got {eps_clamp!r}"
        )
    iters = _require_int(num_iters, "num_iters", min_value=1)
    return kind, eps, iters


def validate_grouped_offsets(
    num_experts: Any,
    alignment: Any = 16,
) -> tuple[int, int]:
    experts = _require_int(num_experts, "num_experts", min_value=1)
    align = _require_int(alignment, "alignment", min_value=1)
    if (align & (align - 1)) != 0:
        raise DSLValidationError(
            f"'alignment' must be a positive power of 2, got {alignment}"
        )
    return experts, align


def validate_epilogue(
    dag_ops: Any,
    required_sram_bytes: Any = 0,
) -> tuple[tuple[str, ...], int]:
    if dag_ops is None:
        ops_tuple: tuple[str, ...] = ()
    elif isinstance(dag_ops, (list, tuple)):
        validated: list[str] = []
        for idx, op_name in enumerate(dag_ops):
            if not isinstance(op_name, str) or not op_name.strip():
                raise DSLValidationError(
                    f"dag_ops[{idx}] must be a non-empty string, got {op_name!r}"
                )
            if any(ord(ch) < 32 for ch in op_name):
                raise DSLValidationError(
                    f"dag_ops[{idx}] contains control characters: {op_name!r}"
                )
            validated.append(op_name)
        ops_tuple = tuple(validated)
    else:
        raise DSLValidationError(
            f"'dag_ops' must be a list or tuple of strings, got {dag_ops!r}"
        )
    sram = _require_int(required_sram_bytes, "required_sram_bytes", min_value=0)
    return ops_tuple, sram


def validate_implicit_conv_map(
    h: Any,
    w: Any,
    c: Any,
    kh: Any,
    kw: Any,
    stride_h: Any = 1,
    stride_w: Any = 1,
    pad_h: Any = 0,
    pad_w: Any = 0,
) -> tuple[int, int, int, int, int, int, int, int, int]:
    return (
        _require_int(h, "h", min_value=1),
        _require_int(w, "w", min_value=1),
        _require_int(c, "c", min_value=1),
        _require_int(kh, "kh", min_value=1),
        _require_int(kw, "kw", min_value=1),
        _require_int(stride_h, "stride_h", min_value=1),
        _require_int(stride_w, "stride_w", min_value=1),
        _require_int(pad_h, "pad_h", min_value=0),
        _require_int(pad_w, "pad_w", min_value=0),
    )


@dataclass(frozen=True)
class ScalarType:
    dtype: str

    def __post_init__(self) -> None:
        normalized = normalize_dtype(self.dtype)
        object.__setattr__(self, "dtype", normalized)

    def to_mlir(self) -> str:
        return self.dtype


@dataclass(frozen=True)
class TensorType:
    shape: tuple[int, ...]
    dtype: str

    def __post_init__(self) -> None:
        if not isinstance(self.shape, (tuple, list)) or len(self.shape) == 0:
            raise DSLValidationError(f"Tensor shape must be non-empty, got {self.shape!r}")
        dims: list[int] = []
        for d in self.shape:
            val = _require_int(d, "tensor_dim")
            if val == 0 or val < -1:
                raise DSLValidationError(
                    f"Tensor dimension must be > 0 or -1 (dynamic), got {val}"
                )
            dims.append(val)
        normalized = normalize_dtype(self.dtype)
        if normalized == "index":
            raise DSLValidationError("Tensor element dtype cannot be 'index'")
        object.__setattr__(self, "shape", tuple(dims))
        object.__setattr__(self, "dtype", normalized)

    def to_mlir(self) -> str:
        dims = "x".join("?" if d == -1 else str(d) for d in self.shape)
        return f"tensor<{dims}x{self.dtype}>"


@dataclass(frozen=True)
class MemRefType:
    shape: tuple[int, ...]
    dtype: str

    def __post_init__(self) -> None:
        if not isinstance(self.shape, (tuple, list)) or len(self.shape) == 0:
            raise DSLValidationError(f"MemRef shape must be non-empty, got {self.shape!r}")
        dims: list[int] = []
        for d in self.shape:
            val = _require_int(d, "memref_dim")
            if val == 0 or val < -1:
                raise DSLValidationError(
                    f"MemRef dimension must be > 0 or -1 (dynamic), got {val}"
                )
            dims.append(val)
        normalized = normalize_dtype(self.dtype)
        if normalized == "index":
            raise DSLValidationError("MemRef element dtype cannot be 'index'")
        object.__setattr__(self, "shape", tuple(dims))
        object.__setattr__(self, "dtype", normalized)

    def to_mlir(self) -> str:
        dims = "x".join("?" if d == -1 else str(d) for d in self.shape)
        return f"memref<{dims}x{self.dtype}>"


ValueType = Union[ScalarType, TensorType, MemRefType]


@dataclass(frozen=True)
class KernelParam:
    name: str
    type: ValueType


@dataclass(frozen=True)
class ConstIndexOp:
    result: str
    value: int


@dataclass(frozen=True)
class BinaryIndexOp:
    result: str
    op: str  # "add", "sub", "mul"
    lhs: str
    rhs: str


@dataclass(frozen=True)
class ZeroTensorOp:
    result: str
    tensor_type: TensorType


@dataclass(frozen=True)
class CastTensorOp:
    result: str
    operand: str
    src_type: TensorType
    dst_type: TensorType


@dataclass(frozen=True)
class BinaryTensorOp:
    result: str
    op: str  # "add", "sub", "mul"
    lhs: str
    rhs: str
    tensor_type: TensorType


@dataclass(frozen=True)
class ExtractSliceOp:
    result: str
    source: str
    offsets: tuple[str | int, ...]
    sizes: tuple[int, ...]
    strides: tuple[int, ...]
    src_type: TensorType
    dst_type: TensorType


@dataclass(frozen=True)
class TileMatmulOp:
    result: str
    a: str
    b: str
    c: str
    a_type: TensorType
    b_type: TensorType
    c_type: TensorType
    m: int
    n: int
    k: int
    dtype: str
    structure: str = "dense"
    diag_offset: int = 0


@dataclass(frozen=True)
class StructurePruneOp:
    k_lo: str
    k_hi: str
    row_tile: str
    k_tiles: str
    kind: str
    diag_offset: int = 0
    mask_source: str = "input_structure"


@dataclass(frozen=True)
class RecurrenceStepOp:
    result: str
    prev_state: str
    tile_input: str
    state_type: TensorType
    input_type: TensorType
    kind: str
    eps_clamp: float = 1e-12
    num_iters: int = 1


@dataclass(frozen=True)
class GroupedOffsetsGuardOp:
    result: str
    offsets: str
    offsets_type: MemRefType
    num_experts: int
    alignment: int = 16


@dataclass(frozen=True)
class EpilogueFuseOp:
    result: str
    acc: str
    acc_type: TensorType
    dag_ops: tuple[str, ...] = ()
    required_sram_bytes: int = 0


@dataclass(frozen=True)
class ImplicitConvMapOp:
    in_row: str
    in_col: str
    in_bounds: str
    linear_idx: str
    h: int
    w: int
    c: int
    kh: int
    kw: int
    stride_h: int = 1
    stride_w: int = 1
    pad_h: int = 0
    pad_w: int = 0


@dataclass(frozen=True)
class ForLoopOp:
    iv: str
    lower: str
    upper: str
    step: str
    iter_args: tuple[tuple[str, str, ValueType], ...]  # (block_arg, init_ssa, type)
    body: tuple[IROp, ...]
    yields: tuple[str, ...]
    results: tuple[str, ...]
    result_types: tuple[ValueType, ...]


@dataclass(frozen=True)
class IfOp:
    condition: str
    then_body: tuple[IROp, ...]
    then_yields: tuple[str, ...]
    else_body: tuple[IROp, ...]
    else_yields: tuple[str, ...]
    results: tuple[str, ...]
    result_types: tuple[ValueType, ...]


IROp = Union[
    ConstIndexOp,
    BinaryIndexOp,
    ZeroTensorOp,
    CastTensorOp,
    BinaryTensorOp,
    ExtractSliceOp,
    TileMatmulOp,
    StructurePruneOp,
    RecurrenceStepOp,
    GroupedOffsetsGuardOp,
    EpilogueFuseOp,
    ImplicitConvMapOp,
    ForLoopOp,
    IfOp,
]


@dataclass(frozen=True)
class KernelIR:
    name: str
    params: tuple[KernelParam, ...]
    body: tuple[IROp, ...]
    returns: tuple[str, ...]
    return_types: tuple[ValueType, ...]
    target: str | None = None
    constexprs: tuple[tuple[str, Any], ...] = field(default_factory=tuple)

    def with_name(self, name: str) -> KernelIR:
        return KernelIR(
            name=name,
            params=self.params,
            body=self.body,
            returns=self.returns,
            return_types=self.return_types,
            target=self.target,
            constexprs=self.constexprs,
        )

    def structurally_equal(self, other: KernelIR) -> bool:
        """Compare two KernelIR instances ignoring function symbol name and raw constexpr dict."""
        return (
            self.params == other.params
            and self.body == other.body
            and self.returns == other.returns
            and self.return_types == other.return_types
        )
