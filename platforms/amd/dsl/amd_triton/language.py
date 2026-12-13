"""Triton-compatible language symbols and dtypes for `amd_triton` (CDNA2 gfx90a / CDNA3 gfx942)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class dtype:
    name: str
    mlir_type: str
    itemsize: int
    is_floating: bool = False
    is_bool: bool = False
    is_unsigned: bool = False


float32 = dtype("float32", "f32", 4, is_floating=True)
float16 = dtype("float16", "f16", 2, is_floating=True)
bfloat16 = dtype("bfloat16", "bf16", 2, is_floating=True)
float64 = dtype("float64", "f64", 8, is_floating=True)
float8e4nv = dtype("float8e4nv", "f8E4M3FNUZ", 1, is_floating=True)
fp8e4m3 = float8e4nv
int64 = dtype("int64", "i64", 8)
int32 = dtype("int32", "i32", 4)
int16 = dtype("int16", "i16", 2)
int8 = dtype("int8", "i8", 1)
uint32 = dtype("uint32", "ui32", 4, is_unsigned=True)
uint64 = dtype("uint64", "ui64", 8, is_unsigned=True)
uint16 = dtype("uint16", "ui16", 2, is_unsigned=True)
uint8 = dtype("uint8", "ui8", 1, is_unsigned=True)
int1 = dtype("bool", "i1", 1, is_bool=True)
bool_ = int1


class constexpr:
    """Compile-time constant marker compatible with Triton `tl.constexpr`."""

    def __init__(self, value: Any = None) -> None:
        self.value = value

    def __repr__(self) -> str:
        return f"constexpr({self.value!r})"


def cdiv(x: int, div: int) -> int:
    return (int(x) + int(div) - 1) // int(div)


def _jit_only(name: str) -> Any:
    raise RuntimeError(f"tl.{name} can only be called inside @amd_triton.jit")


def program_id(axis: int) -> Any: return _jit_only("program_id")
def num_programs(axis: int) -> Any: return _jit_only("num_programs")
def arange(start: int, end: int) -> Any: return _jit_only("arange")
def static_range(*args: Any) -> Any: return _jit_only("static_range")
def full(shape: Any, value: Any, dtype: Any = None) -> Any: return _jit_only("full")
def zeros(shape: Any, dtype: Any = None) -> Any: return _jit_only("zeros")
def load(pointer: Any, mask: Any = None, other: Any = None) -> Any: return _jit_only("load")
def store(pointer: Any, value: Any, mask: Any = None) -> Any: return _jit_only("store")
def atomic_add(pointer: Any, val: Any, mask: Any = None) -> Any: return _jit_only("atomic_add")
def dot(a: Any, b: Any, acc: Any = None, allow_tf32: bool = False, out_dtype: Any = None) -> Any: return _jit_only("dot")
def sum(x: Any, axis: int = 0, keep_dims: bool = False) -> Any: return _jit_only("sum")
def max(x: Any, axis: int = 0, keep_dims: bool = False) -> Any: return _jit_only("max")
def min(x: Any, axis: int = 0, keep_dims: bool = False) -> Any: return _jit_only("min")
def argmax(x: Any, axis: int = 0, keep_dims: bool = False) -> Any: return _jit_only("argmax")
def argmin(x: Any, axis: int = 0, keep_dims: bool = False) -> Any: return _jit_only("argmin")
def cumsum(x: Any, axis: int = 0, reverse: bool = False) -> Any: return _jit_only("cumsum")
def cumprod(x: Any, axis: int = 0, reverse: bool = False) -> Any: return _jit_only("cumprod")
def where(condition: Any, x: Any, y: Any) -> Any: return _jit_only("where")
def exp(x: Any) -> Any: return _jit_only("exp")
def exp2(x: Any) -> Any: return _jit_only("exp2")
def expm1(x: Any) -> Any: return _jit_only("expm1")
def log(x: Any) -> Any: return _jit_only("log")
def log2(x: Any) -> Any: return _jit_only("log2")
def log1p(x: Any) -> Any: return _jit_only("log1p")
def pow(x: Any, y: Any) -> Any: return _jit_only("pow")
def sqrt(x: Any) -> Any: return _jit_only("sqrt")
def rsqrt(x: Any) -> Any: return _jit_only("rsqrt")
def abs(x: Any) -> Any: return _jit_only("abs")
def sigmoid(x: Any) -> Any: return _jit_only("sigmoid")
def tanh(x: Any) -> Any: return _jit_only("tanh")
def erf(x: Any) -> Any: return _jit_only("erf")
def sin(x: Any) -> Any: return _jit_only("sin")
def cos(x: Any) -> Any: return _jit_only("cos")
def floor(x: Any) -> Any: return _jit_only("floor")
def ceil(x: Any) -> Any: return _jit_only("ceil")
def maximum(x: Any, y: Any) -> Any: return _jit_only("maximum")
def minimum(x: Any, y: Any) -> Any: return _jit_only("minimum")
def trans(x: Any, *dims: int) -> Any: return _jit_only("trans")
def reshape(x: Any, *shape: Any) -> Any: return _jit_only("reshape")
def broadcast_to(x: Any, *shape: Any) -> Any: return _jit_only("broadcast_to")
def expand_dims(x: Any, axis: int) -> Any: return _jit_only("expand_dims")
def cast(x: Any, dtype: Any) -> Any: return _jit_only("cast")
def multiple_of(x: Any, values: Any) -> Any: return _jit_only("multiple_of")
def max_contiguous(x: Any, values: Any) -> Any: return _jit_only("max_contiguous")


class _MathNamespace:
    exp = staticmethod(exp)
    exp2 = staticmethod(exp2)
    expm1 = staticmethod(expm1)
    log = staticmethod(log)
    log2 = staticmethod(log2)
    log1p = staticmethod(log1p)
    pow = staticmethod(pow)
    sqrt = staticmethod(sqrt)
    rsqrt = staticmethod(rsqrt)
    abs = staticmethod(abs)
    sigmoid = staticmethod(sigmoid)
    tanh = staticmethod(tanh)
    erf = staticmethod(erf)
    sin = staticmethod(sin)
    cos = staticmethod(cos)
    floor = staticmethod(floor)
    ceil = staticmethod(ceil)


math = _MathNamespace()
