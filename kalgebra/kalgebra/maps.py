"""Typed maps, exact finite fallbacks, and compact bit-affine composition."""
from dataclasses import dataclass, field
from math import prod
from operator import index as integer
from .space import Space
from .expr import Expr, index, as_expr, coordinate
from .gf2 import BitMatrix


class MapError(ValueError): pass


@dataclass(frozen=True)
class IndexMap:
    source: Space
    target: Space
    expr: Expr | None = None
    table: tuple[int | None, ...] | None = None
    name: str = ""
    bit_matrix: BitMatrix | None = None
    bit_bias: int = 0
    _validated: bool = field(default=False, init=False, repr=False, compare=False, hash=False)
    _table_cache: tuple[int | None, ...] | None = field(default=None, init=False, repr=False, compare=False, hash=False)

    def __post_init__(self):
        if (self.expr is None) == (self.table is None):
            raise MapError("supply exactly one expression or table")
        if self.expr is not None:
            object.__setattr__(self, "expr", as_expr(self.expr))
        if self.table is not None:
            object.__setattr__(self, "table", tuple(self.table))
            if len(self.table) != self.source.size:
                raise MapError("map table length differs from source size")
            if any(v is not None and (type(v) is not int or not 0 <= v < self.target.size)
                   for v in self.table):
                raise MapError("map table has an out-of-range target")
            object.__setattr__(self, "_validated", True)
        if self.bit_matrix is not None:
            if (self.source.size != 1 << self.bit_matrix.ncols
                    or self.target.size != 1 << self.bit_matrix.nrows
                    or not 0 <= self.bit_bias < self.target.size):
                raise MapError("bit-map domain or bias mismatch")
            expected = self.bit_matrix.expression(index) ^ self.bit_bias
            if self.expr is not None and self.expr != expected:
                raise MapError("bit metadata must match the canonical expression")
            if self.table is not None and any(
                v != self.bit_matrix(i) ^ self.bit_bias for i, v in enumerate(self.table)
            ):
                raise MapError("bit metadata differs from finite map values")
            object.__setattr__(self, "_validated", True)

    def __call__(self, i):
        i = integer(i)
        if not 0 <= i < self.source.size:
            raise IndexError(f"source ordinal {i} outside {self.source.name}")
        result = self.expr.evaluate(i) if self.expr is not None else self.table[i]
        if result is not None and (type(result) is not int or not 0 <= result < self.target.size):
            raise MapError(f"{self.name or 'map'} produces out-of-range ordinal {result}")
        return result

    def table_values(self, max_size=1_000_000):
        if self.table is not None:
            return self.table
        if self._table_cache is not None:
            return self._table_cache
        if self.source.size > max_size:
            raise MapError("finite enumeration bound exceeded")
        values = tuple(self(i) for i in range(self.source.size))
        object.__setattr__(self, "_table_cache", values)
        object.__setattr__(self, "_validated", True)
        return values

    def validate(self, max_size=1_000_000):
        if not self._validated:
            if self.source.size > max_size:
                raise MapError("finite validation bound exceeded")
            for i in range(self.source.size): self(i)
            object.__setattr__(self, "_validated", True)
        return self

    @classmethod
    def from_function(cls, source, target, fn, name="", max_size=1_000_000):
        if source.size > max_size:
            raise MapError("finite map construction bound exceeded")
        return cls(source, target, table=tuple(fn(i) for i in range(source.size)), name=name)

    @classmethod
    def identity(cls, space):
        return cls(space, space, expr=index, name="identity")

    def __matmul__(self, inner):
        if inner.target != self.source:
            raise MapError(f"typed composition mismatch: {inner.target} != {self.source}")
        self.validate(); inner.validate()
        label = f"{self.name or 'map'} @ {inner.name or 'map'}"
        if self.bit_matrix is not None and inner.bit_matrix is not None:
            return bit_affine(inner.source, self.target, self.bit_matrix @ inner.bit_matrix,
                              self.bit_matrix(inner.bit_bias) ^ self.bit_bias, label)
        if self.expr is not None and inner.expr is not None:
            return IndexMap(inner.source, self.target, expr=self.expr.substitute(inner.expr), name=label)
        return IndexMap.from_function(inner.source, self.target,
            lambda i: None if inner(i) is None else self(inner(i)), label)

    def then(self, outer): return outer @ self

    def inverse(self, max_size=1_000_000):
        if self.source.size != self.target.size:
            raise MapError("inverse requires equal cardinalities and a full bijection")
        if self.bit_matrix is not None:
            matrix = self.bit_matrix.inverse()
            return bit_affine(self.target, self.source, matrix, matrix(self.bit_bias), f"inverse({self.name})")
        if self.source.size > max_size:
            raise MapError("finite inverse bound exceeded; use a compact algebraic map")
        inverse = [None] * self.target.size
        for i, value in enumerate(self.table_values()):
            if value is None or inverse[value] is not None:
                raise MapError("inverse requires a full bijection, not masks or replicas")
            inverse[value] = i
        result = IndexMap(self.target, self.source, table=tuple(inverse), name=f"inverse({self.name})")
        return result.as_bit_affine() or result

    def preimages(self):
        result = [[] for _ in range(self.target.size)]
        for i, v in enumerate(self.table_values()):
            if v is not None: result[v].append(i)
        return tuple(tuple(x) for x in result)

    def as_bit_affine(self):
        """Infer AND validate on the whole finite domain; no carry assumptions."""
        if self.bit_matrix is not None:
            return self
        if (self.source.size & (self.source.size - 1)
                or self.target.size & (self.target.size - 1)):
            return None
        values = self.table_values()
        if any(v is None for v in values): return None
        ni = (self.source.size - 1).bit_length()
        no = (self.target.size - 1).bit_length()
        bias = values[0]
        columns = [values[1 << i] ^ bias for i in range(ni)]
        matrix = BitMatrix(tuple(sum(((col >> out) & 1) << inp
                                    for inp, col in enumerate(columns))
                                 for out in range(no)), ni)
        if any(matrix(i) ^ bias != value for i, value in enumerate(values)):
            return None
        return bit_affine(self.source, self.target, matrix, bias, self.name)

    def python(self, var="i"):
        return self.expr.python(var) if self.expr is not None else f"{self.table!r}[{var}]"

    def equivalent(self, other):
        return self.source == other.source and self.target == other.target and self.table_values() == other.table_values()


def bit_affine(source, target, matrix, bias=0, name="bit-affine"):
    return IndexMap(source, target, expr=matrix.expression(index) ^ bias,
                    name=name, bit_matrix=matrix, bit_bias=bias)


def reshape(source, target):
    if source.size != target.size:
        raise MapError("reshape changes cardinality")
    return IndexMap(source, target, expr=index, name="reshape")


def permute_axes(source, order, target_name=None):
    order = tuple(order)
    if sorted(order) != list(range(len(source.shape))):
        raise MapError("axis order must be a permutation")
    target = Space(target_name or f"permute({source.name})", tuple(source.shape[a] for a in order))
    result = as_expr(0)
    for a in order:
        result = result * source.shape[a] + coordinate(source.shape, a)
    return IndexMap(source, target, expr=result, name="permute-axes")


def product_maps(left, right, source_name=None, target_name=None):
    left.validate(); right.validate()
    source = Space(source_name or f"{left.source.name}×{right.source.name}", left.source.shape + right.source.shape)
    target = Space(target_name or f"{left.target.name}×{right.target.name}", left.target.shape + right.target.shape)
    if left.expr is not None and right.expr is not None:
        expr = left.expr.substitute(index // right.source.size) * right.target.size + right.expr.substitute(index % right.source.size)
        return IndexMap(source, target, expr=expr, name="product")
    def fn(i):
        a, b = left(i // right.source.size), right(i % right.source.size)
        return None if a is None or b is None else a * right.target.size + b
    return IndexMap.from_function(source, target, fn, "product")


def xor_swizzle(space, bits, base, shift):
    """CuTe-style bit-field XOR. Overlap is allowed; inverse uses actual rank."""
    if any(type(x) is not int for x in (bits, base, shift)) or bits < 0 or base < 0:
        raise MapError("invalid swizzle parameters")
    if space.size & (space.size - 1):
        raise MapError("bit swizzle requires a power-of-two space")
    width = (space.size - 1).bit_length()
    dest_base = base + max(0, -shift)
    source_base = base + max(0, shift)
    if max(dest_base, source_base) + bits > width:
        raise MapError("swizzle fields exceed space")
    rows = list(BitMatrix.identity(width).rows)
    for j in range(bits):
        rows[dest_base + j] ^= 1 << (source_base + j)
    return bit_affine(space, space, BitMatrix(tuple(rows), width), name=f"swizzle({bits},{base},{shift})")


def conjugate(operation, frame):
    if operation.source != operation.target or operation.source != frame.source:
        raise MapError("conjugation needs an endomorphism and a compatible frame")
    return frame @ operation @ frame.inverse()
