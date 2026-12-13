"""Atomic numerical contracts with separately supplied native routing.

An MMA access map is a hardware contract: its iteration domain names native
output slots and reduction steps.  The interpreter never canonicalizes operands
or recovers a conventional matrix multiplication to evaluate the instruction.
"""

from dataclasses import dataclass
import math
from numbers import Integral, Real

from .maps import IndexMap
from .representation import Representation
from .space import Space


class ContractError(ValueError):
    """An instruction or program violates its declared semantic contract."""


I8_MIN, I8_MAX = -(1 << 7), (1 << 7) - 1
I32_MIN, I32_MAX = -(1 << 31), (1 << 31) - 1
INT_POLICIES = ("checked_i32", "wrap_i32")
FLOAT_POLICIES = ("f16_f32", "bf16_f32", "f32_f32", "fp8_f32")
NUMERIC_POLICIES = INT_POLICIES + FLOAT_POLICIES


def is_float_policy(policy: str) -> bool:
    return policy in FLOAT_POLICIES


def checked_integer(value, low, high, label):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ContractError(f"{label} must be an integer, got {value!r}")
    value = int(value)
    if not low <= value <= high:
        raise ContractError(f"{label} {value} outside [{low}, {high}]")
    return value


def checked_float(value, label):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ContractError(f"{label} must be a finite real number, got {value!r}")
    val = float(value)
    if not math.isfinite(val):
        raise ContractError(f"{label} must be finite, got {value!r}")
    return val


def pack_i8(values, *, signed_words=False):
    """Pack four signed I8 values per little-endian 32-bit storage word.

    Unsigned bit patterns are returned by default, making hexadecimal inspection
    unambiguous. ``signed_words=True`` returns their signed I32 interpretation.
    No implicit padding is performed. IDs used by the debugger are not I8 data.
    """
    values = list(values)
    if len(values) % 4:
        raise ContractError("I8 packing requires a multiple of four scalar bytes")
    words = []
    for base in range(0, len(values), 4):
        word = 0
        for byte in range(4):
            value = checked_integer(values[base + byte], I8_MIN, I8_MAX, "I8 value")
            word |= (value & 255) << (8 * byte)
        if signed_words and word >= (1 << 31):
            word -= 1 << 32
        words.append(word)
    return words


def accumulator_result(value, policy):
    if policy == "checked_i32":
        return checked_integer(value, I32_MIN, I32_MAX, "MMA I32 result")
    if policy == "wrap_i32":
        return ((value + (1 << 31)) % (1 << 32)) - (1 << 31)
    if policy in FLOAT_POLICIES:
        return checked_float(value, f"MMA {policy} result")
    raise ContractError(f"unsupported accumulator policy {policy}")


def unpack_i8(words):
    """Unpack signed I8 lanes from signed or unsigned 32-bit word values."""
    result = []
    for raw in words:
        word = checked_integer(raw, I32_MIN, (1 << 32) - 1, "packed word")
        word &= (1 << 32) - 1
        for byte in range(4):
            value = (word >> (8 * byte)) & 255
            result.append(value - 256 if value >= 128 else value)
    return result


@dataclass(frozen=True)
class MmaAtom:
    """An exact signed I8 x I8 -> I32 multiply-accumulate atomic contract.

    ``a``, ``b`` and ``c`` label physical port slots with logical elements.
    ``*_access`` maps intrinsic-native iteration points to those physical slots.
    Slot order, logical ownership and arithmetic are distinct parts of the model.
    The default checked_i32 rejects overflow. wrap_i32 explicitly models signed
    two's-complement modulo2^32 results for documented non-saturating opcodes.
    """

    name: str
    m: int
    n: int
    k: int
    a: Representation
    b: Representation
    c: Representation
    iteration: Space
    a_access: IndexMap
    b_access: IndexMap
    c_access: IndexMap
    numeric_policy: str = "checked_i32"

    def __post_init__(self):
        if self.numeric_policy not in NUMERIC_POLICIES:
            raise ContractError(
                f"MMA policy must be one of {', '.join(NUMERIC_POLICIES)}; got {self.numeric_policy!r}"
            )
        for label, value in (("m", self.m), ("n", self.n), ("k", self.k)):
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ContractError(f"{label} must be a positive integer")
        expected = ((self.a, (self.m, self.k), "A"),
                    (self.b, (self.k, self.n), "B"),
                    (self.c, (self.m, self.n), "C"))
        for rep, shape, label in expected:
            if rep.logical.shape != shape:
                raise ContractError(f"{label} logical shape must be {shape}")
        for rep, access, label in ((self.a, self.a_access, "A"),
                                   (self.b, self.b_access, "B"),
                                   (self.c, self.c_access, "C")):
            if access.source != self.iteration or access.target != rep.slots:
                raise ContractError(f"{label} access map has incompatible spaces")
            owners = rep.owner.table_values()
            for slot in set(access.table_values()):
                if slot is None or owners[slot] is None:
                    raise ContractError(f"{label} access uses a missing/padded slot")

    def execute(self, a_slots, b_slots, c_slots=None, *, initialize=True):
        """Evaluate one instruction using its native access maps."""
        # A one-instance program reuses the same validation and reset semantics.
        from .program import MmaInstance, MmaProgram

        instance = MmaInstance(
            self,
            IndexMap.from_function(self.a.slots, self.a.slots, lambda i: i),
            IndexMap.from_function(self.b.slots, self.b.slots, lambda i: i),
            IndexMap.from_function(self.c.slots, self.c.slots, lambda i: i),
            initialize=initialize,
        )
        return MmaProgram(self.a, self.b, self.c, (instance,), self.name).execute(
            a_slots, b_slots, c_slots
        )
