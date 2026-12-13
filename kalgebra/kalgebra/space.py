"""Typed finite Cartesian charts; flat ordinals always use row-major order."""
from dataclasses import dataclass
from math import prod
from operator import index as integer


@dataclass(frozen=True)
class Space:
    name: str
    shape: tuple[int, ...]

    def __post_init__(self):
        object.__setattr__(self, "shape", tuple(integer(n) for n in self.shape))
        if not self.name or not self.shape or any(n <= 0 for n in self.shape):
            raise ValueError("a space needs a name and positive dimensions")

    @property
    def size(self):
        return prod(self.shape)

    def coords(self, ordinal):
        ordinal = integer(ordinal)
        if not 0 <= ordinal < self.size:
            raise IndexError(f"ordinal {ordinal} outside {self.name}")
        result = []
        for extent in reversed(self.shape):
            result.append(ordinal % extent)
            ordinal //= extent
        return tuple(reversed(result))

    def ordinal(self, coords):
        coords = tuple(integer(c) for c in coords)
        if len(coords) != len(self.shape):
            raise ValueError("coordinate rank mismatch")
        result = 0
        for c, extent in zip(coords, self.shape):
            if not 0 <= c < extent:
                raise IndexError(f"coordinate {coords} outside {self.name}")
            result = result * extent + c
        return result


def matrix_space(role, rows, cols):
    return Space(f"{role}[{rows},{cols}]", (rows, cols))
