"""Compact linear maps over GF(2), with row bitmask representation."""
from dataclasses import dataclass


@dataclass(frozen=True)
class BitMatrix:
    rows: tuple[int, ...]
    ncols: int

    def __post_init__(self):
        object.__setattr__(self, "rows", tuple(self.rows))
        if type(self.ncols) is not int or self.ncols < 0 or any(
            type(row) is not int or not 0 <= row < 1 << self.ncols
            for row in self.rows
        ):
            raise ValueError("invalid GF2 matrix")

    @property
    def nrows(self): return len(self.rows)

    @classmethod
    def identity(cls, width):
        return cls(tuple(1 << i for i in range(width)), width)

    def __call__(self, value):
        if type(value) is not int or not 0 <= value < 1 << self.ncols:
            raise ValueError("bit vector out of range")
        return sum(((row & value).bit_count() & 1) << i
                   for i, row in enumerate(self.rows))

    def __matmul__(self, inner):
        if self.ncols != inner.nrows:
            raise ValueError("GF2 composition dimension mismatch")
        rows = []
        for row in self.rows:
            merged = 0
            for bit, incoming in enumerate(inner.rows):
                if row >> bit & 1:
                    merged ^= incoming
            rows.append(merged)
        return BitMatrix(tuple(rows), inner.ncols)

    def _rref(self):
        rows, pivots, next_row = list(self.rows), [], 0
        for col in range(self.ncols):
            pivot = next((j for j in range(next_row, len(rows))
                          if rows[j] >> col & 1), None)
            if pivot is None:
                continue
            rows[next_row], rows[pivot] = rows[pivot], rows[next_row]
            for j in range(len(rows)):
                if j != next_row and rows[j] >> col & 1:
                    rows[j] ^= rows[next_row]
            pivots.append(col)
            next_row += 1
        return rows, pivots

    @property
    def rank(self): return len(self._rref()[1])

    def inverse(self):
        if self.nrows != self.ncols:
            raise ValueError("inverse requires a square matrix")
        n = self.ncols
        rows = [row | (1 << (n + i)) for i, row in enumerate(self.rows)]
        for col in range(n):
            pivot = next((j for j in range(col, n) if rows[j] >> col & 1), None)
            if pivot is None:
                raise ValueError("singular GF2 matrix")
            rows[col], rows[pivot] = rows[pivot], rows[col]
            for j in range(n):
                if j != col and rows[j] >> col & 1:
                    rows[j] ^= rows[col]
        return BitMatrix(tuple(row >> n for row in rows), n)

    def nullspace(self):
        rows, pivots = self._rref()
        basis = []
        for free in range(self.ncols):
            if free in pivots:
                continue
            vector = 1 << free
            for row, pivot in zip(rows, pivots):
                if row >> free & 1:
                    vector |= 1 << pivot
            basis.append(vector)
        return tuple(basis)

    def stack(self, other):
        if self.ncols != other.ncols:
            raise ValueError("stack dimension mismatch")
        return BitMatrix(self.rows + other.rows, self.ncols)

    def kernel_is_subset_of(self, other):
        if self.ncols != other.ncols:
            raise ValueError("kernel dimension mismatch")
        return all(other(v) == 0 for v in self.nullspace())

    def expression(self, value):
        from .expr import as_expr
        result = as_expr(0)
        for out, row in enumerate(self.rows):
            parity = as_expr(0)
            for bit in range(self.ncols):
                if row >> bit & 1:
                    parity ^= (value >> bit) & 1
            result |= parity << out
        return result
