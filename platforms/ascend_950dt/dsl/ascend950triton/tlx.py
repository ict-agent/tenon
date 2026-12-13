"""Orthogonal Tenon `tlx` hints for Ascend 950DT (dav-3510).

Strict anti-overfitting contract: ONLY orthogonal semantic and hardware hints
that static analysis cannot reliably infer belong in `tlx`. Whole-operator
pass-through stubs (e.g., `tlx.gemm`, `tlx.flash_attention`, `tlx.softmax`) are
explicitly forbidden and rejected by `verify_portable_kernel_ast`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

ALLOWED_TLX_HINTS: frozenset[str] = frozenset(
    {
        "tile_spec",
        "structure",
        "recurrence",
        "grouped_offsets",
        "epilogue",
        "score_mod",
        "implicit_conv_map",
        "l2_cache_hint",
        "vector_mode",
    }
)

VALID_STRUCTURE_KINDS: frozenset[str] = frozenset(
    {
        "dense",
        "causal",
        "sliding_window",
        "triangular_lower",
        "triangular_upper",
        "block_sparse",
        "csr_block_sparse",
    }
)
VALID_MASK_SOURCES: frozenset[str] = frozenset({"input_structure", "output_where"})
VALID_RECURRENCE_KINDS: frozenset[str] = frozenset(
    {"online_softmax", "sinkhorn_birkhoff", "sinkhorn_birkhoff_bwd", "prefix_scan"}
)
L2_CACHE_MODE_CODES: dict[str, int] = {
    "default": 0,
    "keep": 1,
    "notalloc_keep": 2,
    "notalloc_pw": 3,
    "stream": 4,
}
_L2_CODE_TO_MODE: dict[int, str] = {v: k for k, v in L2_CACHE_MODE_CODES.items()}
VALID_L2_CACHE_MODES: frozenset[str] = frozenset(L2_CACHE_MODE_CODES.keys())
VALID_VECTOR_MODES: frozenset[str] = frozenset({"auto", "simt", "simd"})
VALID_FUSION_SPACES: frozenset[str] = frozenset({"l0c_to_ub", "ub_only", "auto"})
VALID_CONV_LAYOUTS: frozenset[str] = frozenset({"nhwc", "nchw"})


def normalize_structure_kind(kind: str) -> str:
    """Normalize a user-supplied sparsity/structure kind."""
    key = str(kind).strip().lower().replace("-", "_")
    aliases = {
        "dense": "dense",
        "causal": "causal",
        "causal_mask": "causal",
        "sliding_window": "sliding_window",
        "window": "sliding_window",
        "sw": "sliding_window",
        "triangular_lower": "triangular_lower",
        "lower_triangular": "triangular_lower",
        "tril": "triangular_lower",
        "triangular_upper": "triangular_upper",
        "upper_triangular": "triangular_upper",
        "triu": "triangular_upper",
        "block_sparse": "block_sparse",
        "csr_block_sparse": "csr_block_sparse",
        "csr": "csr_block_sparse",
    }
    if key not in aliases:
        raise ValueError(
            f"Unsupported tlx.structure kind {kind!r}; expected one of {sorted(VALID_STRUCTURE_KINDS)}"
        )
    return aliases[key]


def structure_kind_for_prune_op(kind: str) -> str:
    """Map rich Ascend structure kind to canonical `tenon_hl.structure_prune` kind."""
    norm = normalize_structure_kind(kind)
    return "block_sparse" if norm in ("sliding_window", "csr_block_sparse", "dense") else norm


def normalize_l2_cache_mode(mode: str | int) -> tuple[str, int]:
    """Normalize either a string name or integer code into `(mode_name, mode_code)`."""
    if isinstance(mode, bool):
        raise ValueError(f"Unsupported L2 cache mode {mode!r}")
    if isinstance(mode, int):
        if mode not in _L2_CODE_TO_MODE:
            raise ValueError(f"Unsupported L2 cache mode code {mode}; expected one of {sorted(_L2_CODE_TO_MODE)}")
        return _L2_CODE_TO_MODE[mode], mode
    key = str(mode).strip().lower()
    if key not in L2_CACHE_MODE_CODES:
        raise ValueError(f"Unsupported L2 cache mode {mode!r}; expected one of {sorted(VALID_L2_CACHE_MODES)}")
    return key, L2_CACHE_MODE_CODES[key]


@dataclass(frozen=True)
class TileSpecHint:
    """Cube/Vector tile schedule hint for Ascend 950DT L1/L0/L0C/UB hierarchy."""

    bm: int = 128
    bn: int = 256
    bk: int = 64
    double_buffer_l0c: bool = True
    double_buffer_ub: bool = True
    num_stages: int = 2
    split_k: int = 1
    swizzle_m: int = 8

    def __post_init__(self) -> None:
        if self.bm <= 0 or self.bn <= 0 or self.bk <= 0:
            raise ValueError(f"tlx.tile_spec requires positive bm, bn, bk (got {self.bm}, {self.bn}, {self.bk})")
        if self.num_stages < 1 or self.split_k < 1 or self.swizzle_m < 1:
            raise ValueError("tlx.tile_spec requires num_stages >= 1, split_k >= 1, swizzle_m >= 1")


@dataclass(frozen=True)
class StructureHint:
    """Algebraic sparsity/masking structure hint for tile pruning."""

    kind: str = "dense"
    diag_offset: int = 0
    window_size: int = -1
    mask_source: str = "input_structure"
    block_size: int = 0
    sparse_format: str = "none"

    def __post_init__(self) -> None:
        object.__setattr__(self, "kind", normalize_structure_kind(self.kind))
        if self.mask_source not in VALID_MASK_SOURCES:
            raise ValueError(
                f"Invalid mask_source {self.mask_source!r}; expected one of {sorted(VALID_MASK_SOURCES)}"
            )


@dataclass(frozen=True)
class RecurrenceHint:
    """Loop-carried recurrence invariant (online softmax, Sinkhorn FWD/BWD, scan)."""

    kind: str = "online_softmax"
    eps_clamp: float = 1e-6
    num_iters: int = 1
    dim: int = 0

    def __post_init__(self) -> None:
        if self.kind not in VALID_RECURRENCE_KINDS:
            raise ValueError(
                f"Unsupported tlx.recurrence kind {self.kind!r}; expected one of {sorted(VALID_RECURRENCE_KINDS)}"
            )
        if not (self.eps_clamp > 0.0):
            raise ValueError(f"tlx.recurrence requires eps_clamp > 0.0 (got {self.eps_clamp})")
        if self.num_iters < 1:
            raise ValueError(f"tlx.recurrence requires num_iters >= 1 (got {self.num_iters})")


@dataclass(frozen=True)
class GroupedOffsetsHint:
    """Ragged/MoE expert offset monotonicity and alignment invariant."""

    num_experts: int = 1
    alignment: int = 16
    monotonic: bool = True
    non_overlapping: bool = True

    def __post_init__(self) -> None:
        if self.num_experts < 1 or self.alignment < 1:
            raise ValueError("tlx.grouped_offsets requires num_experts >= 1 and alignment >= 1")


@dataclass(frozen=True)
class EpilogueHint:
    """Hint marking a post-dot epilogue DAG eligible for L0C->UB fusion."""

    dag_ops: tuple[str, ...] = ()
    required_sram_bytes: int = 0
    fusion_space: str = "l0c_to_ub"

    def __post_init__(self) -> None:
        if self.required_sram_bytes < 0:
            raise ValueError("tlx.epilogue requires required_sram_bytes >= 0")
        if self.fusion_space not in VALID_FUSION_SPACES:
            raise ValueError(
                f"Unsupported fusion_space {self.fusion_space!r}; expected one of {sorted(VALID_FUSION_SPACES)}"
            )


@dataclass(frozen=True)
class ScoreModHint:
    """Hint annotating attention score modification (ALiBi, softcap, window)."""

    kind: str = "custom"
    softcap: float = 0.0
    alibi: bool = False
    window_size: int = -1


@dataclass(frozen=True)
class ImplicitConvMapHint:
    """Implicit-GEMM Conv2D spatial coordinate and layout geometry invariant."""

    h: int
    w: int
    c: int
    kh: int = 3
    kw: int = 3
    stride_h: int = 1
    stride_w: int = 1
    pad_h: int = 0
    pad_w: int = 0
    dilation_h: int = 1
    dilation_w: int = 1
    layout: str = "nhwc"

    def __post_init__(self) -> None:
        if any(
            v <= 0
            for v in (self.h, self.w, self.c, self.kh, self.kw, self.stride_h, self.stride_w, self.dilation_h, self.dilation_w)
        ):
            raise ValueError("tlx.implicit_conv_map requires positive spatial/kernel/stride/dilation dimensions")
        if self.pad_h < 0 or self.pad_w < 0:
            raise ValueError("tlx.implicit_conv_map requires non-negative padding")
        lay = str(self.layout).strip().lower()
        if lay not in VALID_CONV_LAYOUTS:
            raise ValueError(f"Unsupported conv layout {self.layout!r}; expected one of {sorted(VALID_CONV_LAYOUTS)}")
        object.__setattr__(self, "layout", lay)


@dataclass(frozen=True)
class L2CacheHint:
    """Ascend 950DT 128 MiB L2 cache load/store policy and CTA swizzle hint."""

    load_mode: str = "default"
    store_mode: str = "default"
    load_mode_code: int = 0
    store_mode_code: int = 0
    swizzle_group_m: int = 0

    def __post_init__(self) -> None:
        lm_name, lm_code = normalize_l2_cache_mode(self.load_mode)
        sm_name, sm_code = normalize_l2_cache_mode(self.store_mode)
        object.__setattr__(self, "load_mode", lm_name)
        object.__setattr__(self, "store_mode", sm_name)
        object.__setattr__(self, "load_mode_code", lm_code)
        object.__setattr__(self, "store_mode_code", sm_code)
        if self.swizzle_group_m < 0:
            raise ValueError("tlx.l2_cache_hint requires swizzle_group_m >= 0")


@dataclass(frozen=True)
class VectorModeHint:
    """Dual vector engine selector (`SimdVF` vs `SimtVF`) for dav-3510 AIV."""

    mode: str = "auto"
    simt_threads: int = 128
    vec_width: int = 4

    def __post_init__(self) -> None:
        if self.mode not in VALID_VECTOR_MODES:
            raise ValueError(f"Unsupported vector_mode {self.mode!r}; expected one of {sorted(VALID_VECTOR_MODES)}")
        if self.simt_threads not in (32, 64, 128, 256, 512):
            raise ValueError(f"simt_threads must be in {{32, 64, 128, 256, 512}}, got {self.simt_threads}")
        if self.vec_width not in (1, 2, 4):
            raise ValueError(f"vec_width must be in {{1, 2, 4}}, got {self.vec_width}")


def tile_spec(
    bm: int = 128,
    bn: int = 256,
    bk: int = 64,
    *,
    double_buffer_l0c: bool = True,
    double_buffer_ub: bool = True,
    num_stages: int = 2,
    split_k: int = 1,
    swizzle_m: int = 8,
) -> TileSpecHint:
    return TileSpecHint(
        bm=int(bm),
        bn=int(bn),
        bk=int(bk),
        double_buffer_l0c=bool(double_buffer_l0c),
        double_buffer_ub=bool(double_buffer_ub),
        num_stages=int(num_stages),
        split_k=int(split_k),
        swizzle_m=int(swizzle_m),
    )


def structure(
    kind_or_row_tile: Any = "dense",
    k_tiles: Any = None,
    *,
    kind: str | None = None,
    diag_offset: int = 0,
    window_size: int = -1,
    mask_source: str = "input_structure",
    block_size: int = 0,
    sparse_format: str = "none",
) -> StructureHint:
    resolved = kind if kind is not None else (kind_or_row_tile if isinstance(kind_or_row_tile, str) else "causal")
    return StructureHint(
        kind=resolved,
        diag_offset=int(diag_offset),
        window_size=int(window_size),
        mask_source=str(mask_source),
        block_size=int(block_size),
        sparse_format=str(sparse_format),
    )


def recurrence(
    prev_state: Any = None,
    tile_input: Any = None,
    *,
    kind: str = "online_softmax",
    eps_clamp: float = 1e-6,
    num_iters: int = 1,
    dim: int = 0,
) -> RecurrenceHint:
    return RecurrenceHint(kind=str(kind), eps_clamp=float(eps_clamp), num_iters=int(num_iters), dim=int(dim))


def grouped_offsets(
    offsets: Any = None,
    *,
    num_experts: int = 1,
    alignment: int = 16,
    monotonic: bool = True,
    non_overlapping: bool = True,
) -> GroupedOffsetsHint:
    return GroupedOffsetsHint(
        num_experts=int(num_experts),
        alignment=int(alignment),
        monotonic=bool(monotonic),
        non_overlapping=bool(non_overlapping),
    )


def epilogue(
    acc: Any = None,
    *,
    dag_ops: Sequence[str] = (),
    required_sram_bytes: int = 0,
    fusion_space: str = "l0c_to_ub",
) -> EpilogueHint:
    return EpilogueHint(
        dag_ops=tuple(str(op) for op in dag_ops),
        required_sram_bytes=int(required_sram_bytes),
        fusion_space=str(fusion_space),
    )


def score_mod(
    scores: Any = None,
    *,
    kind: str = "custom",
    softcap: float = 0.0,
    alibi: bool = False,
    window_size: int = -1,
) -> ScoreModHint:
    return ScoreModHint(kind=str(kind), softcap=float(softcap), alibi=bool(alibi), window_size=int(window_size))


def implicit_conv_map(
    linear_idx: Any = None,
    *,
    h: int = 1,
    w: int = 1,
    c: int = 1,
    kh: int = 3,
    kw: int = 3,
    stride_h: int = 1,
    stride_w: int = 1,
    pad_h: int = 0,
    pad_w: int = 0,
    dilation_h: int = 1,
    dilation_w: int = 1,
    layout: str = "nhwc",
) -> ImplicitConvMapHint:
    return ImplicitConvMapHint(
        h=int(h),
        w=int(w),
        c=int(c),
        kh=int(kh),
        kw=int(kw),
        stride_h=int(stride_h),
        stride_w=int(stride_w),
        pad_h=int(pad_h),
        pad_w=int(pad_w),
        dilation_h=int(dilation_h),
        dilation_w=int(dilation_w),
        layout=str(layout),
    )


def l2_cache_hint(
    ptr: Any = None,
    *,
    load_mode: str | int = "default",
    store_mode: str | int = "default",
    swizzle_group_m: int = 0,
) -> L2CacheHint:
    lm_name, lm_code = normalize_l2_cache_mode(load_mode)
    sm_name, sm_code = normalize_l2_cache_mode(store_mode)
    return L2CacheHint(
        load_mode=lm_name,
        store_mode=sm_name,
        load_mode_code=lm_code,
        store_mode_code=sm_code,
        swizzle_group_m=int(swizzle_group_m),
    )


def vector_mode(mode: str = "auto", *, simt_threads: int = 128, vec_width: int = 4) -> VectorModeHint:
    return VectorModeHint(mode=str(mode), simt_threads=int(simt_threads), vec_width=int(vec_width))


__all__ = [
    "ALLOWED_TLX_HINTS",
    "L2_CACHE_MODE_CODES",
    "VALID_STRUCTURE_KINDS",
    "VALID_MASK_SOURCES",
    "VALID_RECURRENCE_KINDS",
    "VALID_L2_CACHE_MODES",
    "VALID_VECTOR_MODES",
    "VALID_FUSION_SPACES",
    "VALID_CONV_LAYOUTS",
    "normalize_structure_kind",
    "structure_kind_for_prune_op",
    "normalize_l2_cache_mode",
    "TileSpecHint",
    "StructureHint",
    "RecurrenceHint",
    "GroupedOffsetsHint",
    "EpilogueHint",
    "ScoreModHint",
    "ImplicitConvMapHint",
    "L2CacheHint",
    "VectorModeHint",
    "tile_spec",
    "structure",
    "recurrence",
    "grouped_offsets",
    "epilogue",
    "score_mod",
    "implicit_conv_map",
    "l2_cache_hint",
    "vector_mode",
]
