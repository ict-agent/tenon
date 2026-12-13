"""Standard Triton-compatible language surface for Tenon Ascend 950DT.

Import as `import ascend950triton.language as tl`. Every user-facing kernel is
written in explicit Triton tile-loop syntax using only these primitives plus
orthogonal `tlx` hints; no whole-operator pass-through stubs exist here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence


@dataclass(frozen=True)
class dtype:
    """Scalar element type descriptor mapped directly to MLIR builtin types."""

    name: str
    itemsize: int
    is_floating: bool
    is_signed: bool
    is_bool: bool
    mlir_type: str

    @property
    def bitwidth(self) -> int:
        return 1 if self.is_bool else self.itemsize * 8

    def __repr__(self) -> str:
        return f"ascend950triton.language.{self.name}"


float8e4m3fn = dtype("float8e4m3fn", 1, True, True, False, "f8E4M3FN")
float8e5m2 = dtype("float8e5m2", 1, True, True, False, "f8E5M2")
bfloat16 = dtype("bfloat16", 2, True, True, False, "bf16")
float16 = dtype("float16", 2, True, True, False, "f16")
float32 = dtype("float32", 4, True, True, False, "f32")
float64 = dtype("float64", 8, True, True, False, "f64")
int8 = dtype("int8", 1, False, True, False, "i8")
uint8 = dtype("uint8", 1, False, False, False, "i8")
int16 = dtype("int16", 2, False, True, False, "i16")
int32 = dtype("int32", 4, False, True, False, "i32")
uint32 = dtype("uint32", 4, False, False, False, "i32")
int64 = dtype("int64", 8, False, True, False, "i64")
uint64 = dtype("uint64", 8, False, False, False, "i64")
bool_ = dtype("bool_", 1, False, False, True, "i1")
int1 = bool_

_DTYPE_BY_NAME: dict[str, dtype] = {
    "f8e4m3fn": float8e4m3fn,
    "fp8e4m3fn": float8e4m3fn,
    "float8e4m3fn": float8e4m3fn,
    "float8_e4m3fn": float8e4m3fn,
    "f8e5m2": float8e5m2,
    "fp8e5m2": float8e5m2,
    "float8e5m2": float8e5m2,
    "float8_e5m2": float8e5m2,
    "bf16": bfloat16,
    "bfloat16": bfloat16,
    "f16": float16,
    "fp16": float16,
    "float16": float16,
    "half": float16,
    "f32": float32,
    "fp32": float32,
    "float32": float32,
    "float": float32,
    "f64": float64,
    "fp64": float64,
    "float64": float64,
    "double": float64,
    "i8": int8,
    "int8": int8,
    "u8": uint8,
    "uint8": uint8,
    "i16": int16,
    "int16": int16,
    "i32": int32,
    "int32": int32,
    "int": int32,
    "u32": uint32,
    "uint32": uint32,
    "i64": int64,
    "int64": int64,
    "u64": uint64,
    "uint64": uint64,
    "i1": bool_,
    "bool": bool_,
    "bool_": bool_,
    "int1": bool_,
}


def dtype_from_str(name: str) -> dtype:
    """Resolve a dtype string or MLIR scalar type name to a `tl.dtype`."""
    key = name.strip().lower().removeprefix("torch.")
    if key not in _DTYPE_BY_NAME:
        raise ValueError(f"Unsupported dtype name: {name!r}")
    return _DTYPE_BY_NAME[key]


def dtype_from_torch(torch_dtype: Any) -> dtype:
    """Map a PyTorch / NumPy dtype object or `tl.dtype` to `tl.dtype`."""
    if isinstance(torch_dtype, dtype):
        return torch_dtype
    return dtype_from_str(str(torch_dtype))


class constexpr:
    """Compile-time specialization parameter marker (`BLOCK_M: tl.constexpr`)."""

    def __init__(self, value: Any) -> None:
        self.value = value

    def __eq__(self, other: object) -> bool:
        if isinstance(other, constexpr):
            return type(self.value) is type(other.value) and self.value == other.value
        return False

    def __hash__(self) -> int:
        return hash((type(self.value), self.value))

    def __repr__(self) -> str:
        return f"constexpr({self.value!r})"


def cdiv(x: int, y: int) -> int:
    """Ceiling integer division `(x + y - 1) // y`."""
    return (int(x) + int(y) - 1) // int(y)


def next_power_of_2(n: int) -> int:
    """Return the smallest power of two >= `n`."""
    n = int(n)
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def _jit_only(name: str) -> Any:
    raise RuntimeError(
        f"tl.{name} is a symbolic Triton primitive and must only be called inside an @ascend950triton.jit kernel."
    )


# --- Grid & Indexing ---
def program_id(axis: int) -> Any:
    return _jit_only("program_id")


def num_programs(axis: int) -> Any:
    return _jit_only("num_programs")


def arange(start: int, end: int) -> Any:
    return _jit_only("arange")


def static_range(*args: Any, **kwargs: Any) -> Any:
    return _jit_only("static_range")


# --- Memory ---
def load(
    pointer: Any,
    mask: Any = None,
    other: Any = None,
    boundary_check: tuple[int, ...] = (),
    padding_option: str = "",
    eviction_policy: str = "",
    volatile: bool = False,
) -> Any:
    return _jit_only("load")


def store(
    pointer: Any,
    value: Any,
    mask: Any = None,
    boundary_check: tuple[int, ...] = (),
    eviction_policy: str = "",
) -> Any:
    return _jit_only("store")


def atomic_add(
    pointer: Any,
    val: Any,
    mask: Any = None,
    sem: str | None = None,
    scope: str | None = None,
) -> Any:
    return _jit_only("atomic_add")


# --- Tensor Construction & Shape Manipulation ---
def zeros(shape: Sequence[int], dtype: dtype = float32) -> Any:
    return _jit_only("zeros")


def full(shape: Sequence[int], value: Any, dtype: dtype | None = None) -> Any:
    return _jit_only("full")


def cast(input: Any, dtype: dtype) -> Any:
    return _jit_only("cast")


def trans(input: Any, *dims: int) -> Any:
    return _jit_only("trans")


def permute(input: Any, dims: Sequence[int]) -> Any:
    return _jit_only("permute")


def reshape(input: Any, shape: Sequence[int]) -> Any:
    return _jit_only("reshape")


def broadcast_to(input: Any, shape: Sequence[int]) -> Any:
    return _jit_only("broadcast_to")


def expand_dims(input: Any, axis: int) -> Any:
    return _jit_only("expand_dims")


def gather(input: Any, indices: Any, axis: int = 0) -> Any:
    return _jit_only("gather")


# --- Matrix Contraction, Reductions & Scans ---
def dot(
    input: Any,
    other: Any,
    acc: Any = None,
    allow_tf32: bool = False,
    out_dtype: dtype = float32,
    input_precision: str | None = None,
) -> Any:
    return _jit_only("dot")


def dot_scaled(
    lhs: Any,
    lhs_scale: Any,
    lhs_format: str,
    rhs: Any,
    rhs_scale: Any,
    rhs_format: str,
    acc: Any = None,
    fast_math: bool = False,
    lhs_k_pack: bool = True,
    rhs_k_pack: bool = True,
    out_dtype: dtype = float32,
) -> Any:
    return _jit_only("dot_scaled")


def sum(input: Any, axis: int | None = None, keep_dims: bool = False) -> Any:
    return _jit_only("sum")


def max(
    input: Any,
    axis: int | None = None,
    keep_dims: bool = False,
    return_indices: bool = False,
) -> Any:
    return _jit_only("max")


def min(
    input: Any,
    axis: int | None = None,
    keep_dims: bool = False,
    return_indices: bool = False,
) -> Any:
    return _jit_only("min")


def argmax(input: Any, axis: int, keep_dims: bool = False) -> Any:
    return _jit_only("argmax")


def argmin(input: Any, axis: int, keep_dims: bool = False) -> Any:
    return _jit_only("argmin")


def cumsum(input: Any, axis: int = 0, reverse: bool = False, exclusive: bool = False) -> Any:
    return _jit_only("cumsum")


def cumprod(input: Any, axis: int = 0, reverse: bool = False, exclusive: bool = False) -> Any:
    return _jit_only("cumprod")


# --- Elementwise Math & Selection ---
def where(condition: Any, x: Any, y: Any) -> Any:
    return _jit_only("where")


def maximum(x: Any, y: Any) -> Any:
    return _jit_only("maximum")


def minimum(x: Any, y: Any) -> Any:
    return _jit_only("minimum")


def clamp(x: Any, min_val: Any, max_val: Any) -> Any:
    return _jit_only("clamp")


def exp(x: Any) -> Any:
    return _jit_only("exp")


def exp2(x: Any) -> Any:
    return _jit_only("exp2")


def log(x: Any) -> Any:
    return _jit_only("log")


def log2(x: Any) -> Any:
    return _jit_only("log2")


def tanh(x: Any) -> Any:
    return _jit_only("tanh")


def rsqrt(x: Any) -> Any:
    return _jit_only("rsqrt")


def sqrt(x: Any) -> Any:
    return _jit_only("sqrt")


def abs(x: Any) -> Any:
    return _jit_only("abs")


def sin(x: Any) -> Any:
    return _jit_only("sin")


def cos(x: Any) -> Any:
    return _jit_only("cos")


def floor(x: Any) -> Any:
    return _jit_only("floor")


def ceil(x: Any) -> Any:
    return _jit_only("ceil")


def sigmoid(x: Any) -> Any:
    return _jit_only("sigmoid")


def erf(x: Any) -> Any:
    return _jit_only("erf")


__all__ = [
    "dtype",
    "bfloat16",
    "float16",
    "float32",
    "float64",
    "int8",
    "uint8",
    "int16",
    "int32",
    "uint32",
    "int64",
    "uint64",
    "bool_",
    "int1",
    "constexpr",
    "cdiv",
    "next_power_of_2",
    "dtype_from_str",
    "dtype_from_torch",
    "program_id",
    "num_programs",
    "arange",
    "static_range",
    "load",
    "store",
    "atomic_add",
    "zeros",
    "full",
    "cast",
    "trans",
    "permute",
    "reshape",
    "broadcast_to",
    "expand_dims",
    "gather",
    "dot",
    "sum",
    "max",
    "min",
    "argmax",
    "argmin",
    "cumsum",
    "cumprod",
    "where",
    "maximum",
    "minimum",
    "clamp",
    "exp",
    "exp2",
    "log",
    "log2",
    "tanh",
    "rsqrt",
    "sqrt",
    "abs",
    "sin",
    "cos",
    "floor",
    "ceil",
    "sigmoid",
    "erf",
]
