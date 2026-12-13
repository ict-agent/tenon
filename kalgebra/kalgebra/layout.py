"""Hierarchical shape/stride charts and blocked layouts (row-major ordinals)."""
from dataclasses import dataclass
from math import prod
from .space import Space
from .expr import index, as_expr, coordinate
from .maps import IndexMap


def _leaves(tree):
    if isinstance(tree, int): return (tree,)
    if not isinstance(tree, tuple) or not tree:
        raise ValueError("layout trees contain integers and nonempty tuples")
    return tuple(v for child in tree for v in _leaves(child))


def _profile(shape, stride):
    if isinstance(shape, int): return isinstance(stride, int)
    return isinstance(shape, tuple) and isinstance(stride, tuple) and len(shape) == len(stride) and all(
        _profile(a, b) for a, b in zip(shape, stride))


@dataclass(frozen=True)
class Layout:
    shape: int | tuple
    stride: int | tuple

    def __post_init__(self):
        if not _profile(self.shape, self.stride):
            raise ValueError("shape and stride need the same hierarchical profile")
        if any(n <= 0 for n in _leaves(self.shape)) or any(s < 0 for s in _leaves(self.stride)):
            raise ValueError("positive shapes and nonnegative integer strides required")

    @property
    def size(self): return prod(_leaves(self.shape))

    @property
    def capacity(self):
        return 1 + sum((n - 1) * s for n, s in zip(_leaves(self.shape), _leaves(self.stride)))

    def __call__(self, *coords):
        shape = _leaves(self.shape)
        if len(coords) == 1 and isinstance(coords[0], int):
            flat = Space("layout-chart", shape).coords(coords[0])
        else:
            tree = coords[0] if len(coords) == 1 else coords
            if not _profile(self.shape, tree):
                raise ValueError("coordinate tree must match shape")
            flat = _leaves(tree)
            Space("layout-chart", shape).ordinal(flat)
        return sum(c * s for c, s in zip(flat, _leaves(self.stride)))

    def as_map(self, source=None, target=None):
        source = source or Space("layout-logical", _leaves(self.shape))
        target = target or Space("layout-offsets", (self.capacity,))
        if source.size != self.size or target.size < self.capacity:
            raise ValueError("layout map space mismatch")
        expression = as_expr(0)
        for axis, stride in enumerate(_leaves(self.stride)):
            expression += coordinate(_leaves(self.shape), axis) * stride
        return IndexMap(source, target, expr=expression, name="shape-stride")


def row_major(shape):
    shape = tuple(shape)
    return Layout(shape, tuple(prod(shape[i + 1:]) for i in range(len(shape))))


def column_major(shape):
    shape = tuple(shape)
    return Layout(shape, tuple(prod(shape[:i]) for i in range(len(shape))))


def coalesce(layout):
    """Merge contiguous adjacent modes while preserving row-major ordinals."""
    pairs = [(n, s) for n, s in zip(_leaves(layout.shape), _leaves(layout.stride)) if n != 1]
    if not pairs: return Layout(1, 0)
    result = []
    for n, stride in pairs:
        if result and result[-1][1] == n * stride:
            prev, _ = result.pop()
            result.append((prev * n, stride))
        else:
            result.append((n, stride))
    if len(result) == 1: return Layout(*result[0])
    return Layout(tuple(n for n, _ in result), tuple(s for _, s in result))


def logical_divide(layout, factors):
    """Split each flat mode into (outer, inner), with exact divisibility."""
    shape, strides = _leaves(layout.shape), _leaves(layout.stride)
    factors = tuple(factors)
    if len(factors) != len(shape) or any(f <= 0 or n % f for n, f in zip(shape, factors)):
        raise ValueError("divide factors must divide each mode exactly")
    return Layout(tuple((n // f, f) for n, f in zip(shape, factors)),
                  tuple((s * f, s) for s, f in zip(strides, factors)))


def _compose_single_mode(outer_pairs: list[tuple[int, int]], m: int, d: int) -> tuple[int | tuple, int | tuple]:
    if m == 1 or d == 0:
        return m, 0
    rem_shape = m
    rem_stride = d
    emitted: list[tuple[int, int]] = []
    # Walk row-major modes from rightmost (fastest-varying) to leftmost.
    for s_k, t_k in reversed(outer_pairs):
        if rem_shape == 1:
            break
        if rem_stride >= s_k:
            if rem_stride % s_k != 0:
                raise ValueError(
                    f"non-divisible composition stride {rem_stride} across outer mode {s_k}"
                )
            rem_stride //= s_k
            continue
        if s_k % rem_stride != 0:
            raise ValueError(
                f"outer mode {s_k} is not divisible by inner stride {rem_stride}"
            )
        avail = s_k // rem_stride
        if rem_shape <= avail:
            emitted.append((rem_shape, t_k * rem_stride))
            rem_shape = 1
            break
        if rem_shape % avail != 0:
            raise ValueError(
                f"inner shape {rem_shape} does not divide cleanly across mode extent {avail}"
            )
        emitted.append((avail, t_k * rem_stride))
        rem_shape //= avail
        rem_stride = 1
    if rem_shape != 1:
        raise ValueError("inner layout exceeds outer layout domain")
    emitted.reverse()
    if len(emitted) == 1:
        return emitted[0]
    return tuple(n for n, _ in emitted), tuple(s for _, s in emitted)


def composition(outer_layout: Layout, inner_layout: Layout) -> Layout:
    """CuTe row-major layout composition `R = outer_layout o inner_layout`.

    Satisfies `R(i) == outer_layout(inner_layout(i))` for all ordinals
    `0 <= i < inner_layout.size`.
    """
    if not isinstance(outer_layout, Layout) or not isinstance(inner_layout, Layout):
        raise TypeError("composition requires two Layout operands")
    if inner_layout.capacity > outer_layout.size:
        raise ValueError(
            f"inner layout codomain capacity {inner_layout.capacity} exceeds outer size {outer_layout.size}"
        )
    coal_outer = coalesce(outer_layout)
    outer_pairs = list(zip(_leaves(coal_outer.shape), _leaves(coal_outer.stride)))

    def _recurse(sh, st):
        if isinstance(sh, int):
            return _compose_single_mode(outer_pairs, sh, st)
        sub = [_recurse(a, b) for a, b in zip(sh, st)]
        return tuple(a for a, _ in sub), tuple(b for _, b in sub)

    res_shape, res_stride = _recurse(inner_layout.shape, inner_layout.stride)
    result = Layout(res_shape, res_stride)
    # Guard against nonlinear cross-mode carries on bounded domains.
    if inner_layout.size <= 65536:
        for i in range(inner_layout.size):
            if result(i) != outer_layout(inner_layout(i)):
                raise ValueError(
                    f"composition produces nonlinear cross-mode carry at ordinal {i}: "
                    f"got {result(i)}, expected {outer_layout(inner_layout(i))}"
                )
    return result


def complement(layout: Layout, cotarget_size: int) -> Layout:
    """CuTe row-major layout complement with respect to `cotarget_size`.

    Produces a layout `C` disjoint from `layout` such that `(C, layout)` covers
    `[0, cotarget_size)` (bijectively when `layout` divides `cotarget_size`).
    """
    if not isinstance(layout, Layout):
        raise TypeError("complement requires a Layout")
    if isinstance(cotarget_size, bool) or not isinstance(cotarget_size, int) or cotarget_size <= 0:
        raise ValueError("cotarget_size must be a positive integer")
    active = sorted(
        ((n, s) for n, s in zip(_leaves(layout.shape), _leaves(layout.stride)) if n > 1 and s > 0),
        key=lambda pair: pair[1],
    )
    gaps: list[tuple[int, int]] = []
    cur = 1
    for n, s in active:
        if s < cur:
            raise ValueError(f"layout modes overlap in codomain (stride {s} < extent {cur})")
        if s % cur != 0:
            raise ValueError(f"layout stride {s} is not divisible by preceding extent {cur}")
        gap = s // cur
        if gap > 1:
            gaps.append((gap, cur))
        cur = n * s
    if cur < cotarget_size:
        outer = (cotarget_size + cur - 1) // cur
        if outer > 1:
            gaps.append((outer, cur))
    if not gaps:
        return Layout(1, 0)
    # Row-major canonical order: slowest (largest stride) on the left.
    gaps.reverse()
    if len(gaps) == 1:
        return Layout(gaps[0][0], gaps[0][1])
    return coalesce(Layout(tuple(n for n, _ in gaps), tuple(s for _, s in gaps)))


def logical_product(tiler: Layout, block: Layout) -> Layout:
    """CuTe row-major logical product replicating `block` across `tiler`.

    Outer mode (left) indexes tiles via `composition(complement(block, M), tiler)`;
    inner mode (right) indexes elements within `block`.
    """
    if not isinstance(tiler, Layout) or not isinstance(block, Layout):
        raise TypeError("logical_product requires two Layout operands")
    cotarget = block.size * tiler.capacity
    comp = complement(block, cotarget)
    outer = composition(comp, tiler)
    return Layout((outer.shape, block.shape), (outer.stride, block.stride))


def zipped_divide(layout: Layout, tile_shape) -> Layout:
    """CuTe row-major zipped divide separating `(outer_tiles, inner_tile)` modes.

    Accepts either a per-mode tile shape tuple/int or a `Layout` tiler.
    """
    if not isinstance(layout, Layout):
        raise TypeError("zipped_divide requires a Layout")
    if isinstance(tile_shape, Layout):
        comp = complement(tile_shape, layout.size)
        outer = composition(layout, comp)
        inner = composition(layout, tile_shape)
        return Layout((outer.shape, inner.shape), (outer.stride, inner.stride))
    shape, strides = _leaves(layout.shape), _leaves(layout.stride)
    if isinstance(tile_shape, int) and not isinstance(tile_shape, bool):
        if len(shape) != 1 or tile_shape <= 0 or shape[0] % tile_shape != 0:
            raise ValueError("scalar tile_shape requires a 1D layout divisible by tile_shape")
        return Layout((shape[0] // tile_shape, tile_shape), (strides[0] * tile_shape, strides[0]))
    factors = tuple(tile_shape)
    if len(factors) != len(shape) or any(
        isinstance(f, bool) or not isinstance(f, int) or f <= 0 or n % f != 0
        for n, f in zip(shape, factors)
    ):
        raise ValueError("tile_shape must divide each flat mode of layout exactly")
    outer_shape = tuple(n // f for n, f in zip(shape, factors))
    outer_stride = tuple(s * f for s, f in zip(strides, factors))
    inner_shape = factors
    inner_stride = tuple(strides)
    return Layout((outer_shape, inner_shape), (outer_stride, inner_stride))


def check_bank_conflicts(
    lane_coords,
    ld_elems: int,
    elem_bytes: int,
    banks: int = 32,
    swizzle: str = "none",
    *,
    bank_bytes: int = 4,
    phase_lanes: int | None = None,
    words_per_lane: int = 1,
) -> dict:
    """Compute exact SRAM/LDS bank conflict degree for a lane coordinate pattern.

    Models 4-byte (`bank_bytes=4`) multi-bank memories (AMD/Hygon 32-bank LDS
    and Apple M1 32-bank threadgroup SRAM) with broadcast-aware word deduplication.
    """
    if swizzle not in ("none", "pad4", "pad8", "xor8"):
        raise ValueError(f"Unknown swizzle mode {swizzle!r}; expected none|pad4|pad8|xor8")
    for label, val in (
        ("ld_elems", ld_elems),
        ("elem_bytes", elem_bytes),
        ("banks", banks),
        ("bank_bytes", bank_bytes),
        ("words_per_lane", words_per_lane),
    ):
        if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
            raise ValueError(f"{label} must be a positive integer")
    if swizzle == "xor8" and (ld_elems & (ld_elems - 1)) != 0:
        raise ValueError(f"xor8 swizzle requires power-of-two ld_elems, got {ld_elems}")
    coords = tuple((int(r), int(c)) for r, c in lane_coords)
    if not coords:
        raise ValueError("lane_coords must be non-empty")
    phase_size = phase_lanes if phase_lanes is not None else min(len(coords), banks)
    if isinstance(phase_size, bool) or not isinstance(phase_size, int) or phase_size <= 0:
        raise ValueError("phase_lanes must be a positive integer")

    lane_banks: list[int] = []
    lane_words: list[tuple[int, ...]] = []
    for r, c in coords:
        if swizzle == "none":
            byte_addr = (r * ld_elems + c) * elem_bytes
        elif swizzle == "pad4":
            byte_addr = (r * (ld_elems + 4) + c) * elem_bytes
        elif swizzle == "pad8":
            byte_addr = (r * (ld_elems + 8) + c) * elem_bytes
        else:
            byte_addr = ((r * ld_elems + c) ^ ((r & 7) * 8)) * elem_bytes
        base_word = byte_addr // bank_bytes
        words = tuple(base_word + w for w in range(words_per_lane))
        lane_words.append(words)
        lane_banks.append(base_word % banks)

    phase_conflicts: list[int] = []
    worst_hist = [0] * banks
    worst_conflict = 0
    for start in range(0, len(coords), phase_size):
        bank_sets = [set() for _ in range(banks)]
        for words in lane_words[start : start + phase_size]:
            for w in words:
                bank_sets[w % banks].add(w)
        hist = [len(s) for s in bank_sets]
        c_deg = max(hist)
        phase_conflicts.append(c_deg)
        if c_deg > worst_conflict:
            worst_conflict = c_deg
            worst_hist = hist

    return {
        "swizzle": swizzle,
        "ld_elems": ld_elems,
        "elem_bytes": elem_bytes,
        "banks": banks,
        "phase_lanes": phase_size,
        "words_per_lane": words_per_lane,
        "max_conflict": worst_conflict,
        "conflict_free": worst_conflict == 1,
        "lane_banks": tuple(lane_banks),
        "bank_histogram": tuple(worst_hist),
        "phase_conflicts": tuple(phase_conflicts),
    }


def blocked_layout(logical, blocks, outer_order=None, inner_order=None, slot_name=None):
    """logical coords -> packed block offsets, with independent block/inner orders."""
    rank = len(logical.shape)
    blocks = tuple(blocks)
    outer_order = tuple(range(rank)) if outer_order is None else tuple(outer_order)
    inner_order = tuple(range(rank)) if inner_order is None else tuple(inner_order)
    if (len(blocks) != rank or any(b <= 0 or n % b for n, b in zip(logical.shape, blocks))
            or sorted(outer_order) != list(range(rank)) or sorted(inner_order) != list(range(rank))):
        raise ValueError("invalid blocked-layout dimensions or axis order")
    result = as_expr(0)
    for a in outer_order:
        result = result * (logical.shape[a] // blocks[a]) + coordinate(logical.shape, a) // blocks[a]
    for a in inner_order:
        result = result * blocks[a] + coordinate(logical.shape, a) % blocks[a]
    target = Space(slot_name or f"blocked:{logical.name}", (logical.size,))
    return IndexMap(logical, target, expr=result, name="blocked-layout")
