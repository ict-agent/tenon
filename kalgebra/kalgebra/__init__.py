"""kalgebra: CPU-only intrinsic-native algebra and verified tensorization."""
from .space import Space, matrix_space
from .expr import Expr, index, coordinate
from .gf2 import BitMatrix
from .maps import IndexMap, MapError, bit_affine, reshape, permute_axes, product_maps, xor_swizzle, conjugate
from .layout import (
    Layout,
    row_major,
    column_major,
    coalesce,
    logical_divide,
    composition,
    complement,
    logical_product,
    zipped_divide,
    check_bank_conflicts,
    blocked_layout,
)
from .representation import Representation, RepresentationError, from_address, canonical_representation, derive_transfer, transfer_values
from .memory import CopyAtom, LoadAtom, StoreAtom, CopyInstruction, lower_copy_plan, Pipeline
from .atoms import (
    MmaAtom,
    ContractError,
    INT_POLICIES,
    FLOAT_POLICIES,
    NUMERIC_POLICIES,
    is_float_policy,
    checked_float,
    pack_i8,
    unpack_i8,
)
from .program import MmaInstance, MmaProgram
from .tensorize import recover_gemm, tile_to_atom, tensorize, TensorizationError
from .cost import CopyCommand, CopyPlan, solve_copy
from .codegen import generate_python, compile_python, generate_copy_python
from .pipeline_codegen import generate_pipeline_python
