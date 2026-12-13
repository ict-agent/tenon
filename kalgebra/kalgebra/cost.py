"""An exact, finite copy-cover solver with an explicit cost contract.

The certificate is about the enumerated command grammar, not an architecture's
whole instruction set or its measured latency. A copy command reads from the
original source; commands may not overlap in destination slots.
"""

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from typing import Callable, Sequence, TypeVar


@dataclass(frozen=True, order=True)
class CopyCommand:
    dst_start: int
    src_start: int
    repeats: int
    src_stride: int = 1
    dst_gap: int = 0

    def __post_init__(self):
        if any(type(value) is not int for value in (self.dst_start, self.src_start, self.repeats, self.src_stride, self.dst_gap)):
            raise ValueError("Copy command parameters must be integers")
        if any(type(value) is not int for value in (
                self.dst_start, self.src_start, self.repeats, self.src_stride, self.dst_gap)):
            raise ValueError("Copy command parameters must be integers")
        if min(self.dst_start, self.src_start, self.src_stride, self.dst_gap) < 0:
            raise ValueError("Copy command offsets, stride and gap must be nonnegative")
        if self.repeats <= 0:
            raise ValueError("Copy command repeats must be positive")

    def pairs(self):
        """Yield (destination, source) scalar or block ordinals."""
        for i in range(self.repeats):
            yield (self.dst_start + i * (self.dst_gap + 1),
                   self.src_start + i * self.src_stride)


@dataclass(frozen=True)
class CopyScope:
    destination_count: int
    max_repeats: int
    max_src_stride: int
    max_dst_gap: int
    cost_description: str
    parameterization_bound: int = 0
    grammar: str = "nontransposing affine repeated gathers with disjoint destinations"


T = TypeVar("T")


@dataclass(frozen=True)
class CopyPlan:
    mapping: tuple[int, ...]
    commands: tuple[CopyCommand, ...]
    cost: Fraction
    scope: CopyScope
    explored_states: int
    candidate_count: int

    def execute(self, source: Sequence[T]) -> list[T]:
        if self.mapping and max(self.mapping) >= len(source):
            raise ValueError("Source is too small for the copy plan")
        result = [None] * len(self.mapping)
        written = set()
        for command in self.commands:
            for destination, source_index in command.pairs():
                if destination in written:
                    raise ValueError("Copy plan has overlapping destinations")
                if not 0 <= destination < len(result):
                    raise ValueError("Copy plan destination is out of bounds")
                if self.mapping[destination] != source_index:
                    raise ValueError("Copy plan does not implement its declared map")
                result[destination] = source[source_index]
                written.add(destination)
        if len(written) != len(result):
            raise ValueError("Copy plan does not cover its destination")
        return result


def _exact_positive_cost(value) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (int, Fraction)):
        raise TypeError("Costs must be int or Fraction; floating-point costs are not exact")
    result = Fraction(value)
    if result <= 0:
        raise ValueError("Each candidate copy command must have positive cost")
    return result


def solve_copy(mapping: Sequence[int], *, max_repeats: int | None = None,
               max_src_stride: int | None = None, max_dst_gap: int | None = None,
               command_cost: int | Fraction | Callable[[CopyCommand], int | Fraction] = 1,
               cost_description: str | None = None,
               max_destinations: int = 20,
               max_parameterizations: int = 1_000_000) -> CopyPlan:
    """Find the minimum-cost exact cover in a fully enumerated finite grammar.

    ``mapping[d]`` is the source ordinal required by destination ``d``. One
    ordinal may denote a scalar or a fixed-size instruction block. The solver
    does not infer that unit. Bounds include zero stride (broadcast). Ties are
    broken by command count and then lexicographic command parameters.
    """
    mapping = tuple(mapping)
    if any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in mapping):
        raise ValueError("The copy mapping must contain nonnegative integer source ordinals")
    n = len(mapping)
    if any(type(value) is not int or value <= 0
           for value in (max_destinations, max_parameterizations)):
        raise ValueError("Search limits must be positive integers")
    if n > max_destinations:
        raise ValueError(f"Exact cover is limited to {max_destinations} destinations; got {n}")
    max_repeats = n if max_repeats is None else max_repeats
    source_span = max(mapping, default=0) - min(mapping, default=0)
    max_src_stride = source_span if max_src_stride is None else max_src_stride
    max_dst_gap = max(n - 1, 0) if max_dst_gap is None else max_dst_gap
    if any(isinstance(x, bool) or not isinstance(x, int) or x < 0
           for x in (max_repeats, max_src_stride, max_dst_gap)):
        raise ValueError("Copy grammar bounds must be nonnegative integers")
    if n and max_repeats == 0:
        raise ValueError("A nonempty copy needs at least one permitted repeat")
    if callable(command_cost):
        cost_fn = lambda command: _exact_positive_cost(command_cost(command))
        description = cost_description or "user-supplied additive exact command cost"
    else:
        fixed_cost = _exact_positive_cost(command_cost)
        cost_fn = lambda command: fixed_cost
        description = cost_description or f"{fixed_cost} per command"
    parameter_bound = n * (max_src_stride + 1) * (max_dst_gap + 1) * min(max_repeats, n)
    if parameter_bound > max_parameterizations:
        raise ValueError(f"Copy grammar has up to {parameter_bound} parameterizations; "
                         f"limit is {max_parameterizations}. Specify tighter bounds.")
    scope = CopyScope(n, max_repeats, max_src_stride, max_dst_gap, description, parameter_bound)
    if not n:
        return CopyPlan(mapping, (), Fraction(0), scope, 1, 0)

    # A mask is a command's destination footprint. All commands implementing
    # one footprint have the same data effect. Keep the cheapest representative
    # while still evaluating every admissible parameterization's declared cost.
    by_mask = {}
    candidate_count = 0
    for dst_start in range(n):
        src_start = mapping[dst_start]
        for gap in range(max_dst_gap + 1):
            limit = min(max_repeats, (n - 1 - dst_start) // (gap + 1) + 1)
            for stride in range(max_src_stride + 1):
                mask = 0
                for repeats in range(1, limit + 1):
                    destination = dst_start + (repeats - 1) * (gap + 1)
                    source_index = src_start + (repeats - 1) * stride
                    if mapping[destination] != source_index:
                        break
                    mask |= 1 << destination
                    command = CopyCommand(dst_start, src_start, repeats, stride, gap)
                    cost = cost_fn(command)
                    candidate_count += 1
                    previous = by_mask.get(mask)
                    if previous is None or (cost, command) < previous:
                        by_mask[mask] = (cost, command)
    containing = [[] for _ in range(n)]
    for mask, (cost, command) in by_mask.items():
        for d in range(n):
            if mask & (1 << d):
                containing[d].append((mask, cost, command))

    @lru_cache(maxsize=None)
    def best(remaining):
        if remaining == 0:
            return Fraction(0), ()
        first = (remaining & -remaining).bit_length() - 1
        result = None
        for mask, cost, command in containing[first]:
            if mask & remaining != mask:
                continue
            suffix_cost, suffix_commands = best(remaining ^ mask)
            commands = tuple(sorted((command,) + suffix_commands))
            candidate = cost + suffix_cost, commands
            if result is None or (candidate[0], len(commands), commands) < (
                    result[0], len(result[1]), result[1]):
                result = candidate
        if result is None:
            raise ValueError("No exact cover in the bounded copy grammar")
        return result

    cost, commands = best((1 << n) - 1)
    return CopyPlan(mapping, commands, cost, scope, best.cache_info().currsize,
                    candidate_count)


# Explicit name for callers who prefer to distinguish it from hardware tuning.
solve_copy_cover = solve_copy
