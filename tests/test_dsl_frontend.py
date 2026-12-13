"""Comprehensive behavioral, equivalence, and boundary tests for Tenon template/dsl."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess

import pytest

import tenon_dsl as tenon
from tenon_dsl import (
    CANONICAL_TARGETS,
    DSLCompilationError,
    DSLValidationError,
    SUPPORTED_STRUCTURES,
    examples,
    language as tl,
    tilelang as T,
    tlx,
    tx,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
TENON_OPT = REPO_ROOT / "build" / "tenon-opt"
MLIR_OPT = shutil.which("mlir-opt") or shutil.which("mlir-opt-18")


# ============================================================================
# 1. All 6 Case Studies (Triton + tlx) AST Lowering & TenonHL MLIR Verification
# ============================================================================


def test_case_study_1_gemm_triton_tlx() -> None:
    compiled = examples.gemm_kernel.compile()
    mlir = compiled.mlir
    assert "func.func @gemm_kernel(%arg0: tensor<64x?xf16>, %arg1: tensor<?x64xf16>) -> tensor<64x64xf32>" in mlir
    assert "scf.for" in mlir
    assert "tensor.extract_slice %arg0[0," in mlir
    assert "tensor.extract_slice %arg1[" in mlir
    assert '"tenon_hl.tile_matmul"' in mlir
    assert 'dtype = "f16_f32"' in mlir
    assert 'm = 64 : i64, n = 64 : i64' in mlir
    assert 'k = 16 : i64' in mlir
    assert 'structure = "dense"' in mlir
    assert '"tenon_hl.epilogue_fuse"' in mlir
    assert 'dag_ops = ["bias_add", "gelu"]' in mlir
    assert "required_sram_bytes = 8192 : i64" in mlir


def test_case_study_1_gemm_constexpr_specialization() -> None:
    mlir = examples.gemm_kernel.to_mlir(
        {"M": 2048, "N": 2048, "K": 512, "BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32}
    )
    assert "tensor<128x?xf16>, %arg1: tensor<?x128xf16>) -> tensor<128x128xf32>" in mlir
    assert "tensor.extract_slice %arg0[0," in mlir
    assert "tensor.extract_slice %arg1[" in mlir
    assert "%c16 = arith.constant 16 : index" in mlir  # cdiv(512, 32) = 16
    assert "k = 32 : i64, m = 128 : i64, n = 128 : i64" in mlir


def test_case_study_2_flash_attention_triton_tlx() -> None:
    mlir = examples.flash_attention_kernel.to_mlir()
    assert '"tenon_hl.structure_prune"' in mlir
    assert 'kind = "causal"' in mlir
    assert 'mask_source = "input_structure"' in mlir
    assert 'diag_offset = 0 : i64' in mlir
    assert mlir.count('"tenon_hl.tile_matmul"') == 2
    assert 'structure = "causal"' in mlir
    assert '"tenon_hl.recurrence_step"' in mlir
    assert 'kind = "online_softmax"' in mlir
    assert "eps_clamp = 1.000000e-06 : f64" in mlir
    assert "num_iters = 1 : i64" in mlir
    assert "arith.truncf" in mlir
    assert '"tenon_hl.epilogue_fuse"' in mlir
    assert 'dag_ops = ["rescale_inv_l"]' in mlir


def test_case_study_3_fused_moe_triton_tlx() -> None:
    mlir = examples.fused_moe_kernel.to_mlir()
    assert "memref<9xi64>" in mlir
    assert '"tenon_hl.grouped_offsets_guard"' in mlir
    assert "alignment = 16 : i64, num_experts = 8 : i64" in mlir
    assert '"tenon_hl.tile_matmul"' in mlir
    assert '"tenon_hl.epilogue_fuse"' in mlir
    assert 'dag_ops = ["silu", "gate_mul", "router_weight_scale"]' in mlir
    assert "required_sram_bytes = 12288 : i64" in mlir
    assert "scf.if" in mlir


def test_case_study_4_sparse_attention_triton_tlx() -> None:
    mlir = examples.sparse_attention_kernel.to_mlir()
    assert '"tenon_hl.structure_prune"' in mlir
    assert 'kind = "block_sparse"' in mlir
    assert 'mask_source = "input_structure"' in mlir
    assert mlir.count('"tenon_hl.tile_matmul"') == 2
    assert 'structure = "block_sparse"' in mlir
    assert '"tenon_hl.recurrence_step"' in mlir
    assert 'kind = "online_softmax"' in mlir


def test_case_study_5_mhc_sinkhorn_triton_tlx() -> None:
    mlir = examples.mhc_sinkhorn_kernel.to_mlir()
    assert '"tenon_hl.recurrence_step"' in mlir
    assert 'kind = "sinkhorn_birkhoff"' in mlir
    assert "eps_clamp = 1.000000e-12 : f64" in mlir
    assert "num_iters = 20 : i64" in mlir
    assert "arith.truncf" in mlir
    assert '"tenon_hl.tile_matmul"' in mlir
    assert '"tenon_hl.epilogue_fuse"' in mlir
    assert 'dag_ops = ["residual_add"]' in mlir


def test_case_study_6_conv2d_implicit_gemm_triton_tlx() -> None:
    mlir = examples.conv2d_implicit_gemm_kernel.to_mlir()
    assert '"tenon_hl.implicit_conv_map"' in mlir
    assert (
        "c = 64 : i64, h = 56 : i64, kh = 3 : i64, kw = 3 : i64, "
        "pad_h = 1 : i64, pad_w = 1 : i64, stride_h = 1 : i64, stride_w = 1 : i64, w = 56 : i64"
    ) in mlir
    assert "%c36 = arith.constant 36 : index" in mlir  # cdiv(64*3*3, 16) = 36
    assert '"tenon_hl.tile_matmul"' in mlir
    assert '"tenon_hl.epilogue_fuse"' in mlir
    assert 'dag_ops = ["bias_add", "relu"]' in mlir
    assert "scf.if" in mlir


# ============================================================================
# 2. Triton+tlx vs TileLang Exact KernelIR & MLIR Equivalence
# ============================================================================


@pytest.mark.parametrize(
    ("triton_kernel", "tilelang_kernel", "canonical_name", "overrides"),
    [
        (examples.gemm_kernel, examples.tilelang_gemm_kernel, "gemm", {}),
        (
            examples.gemm_kernel,
            examples.tilelang_gemm_kernel,
            "gemm_custom",
            {"M": 512, "N": 512, "K": 256, "BLOCK_M": 32, "BLOCK_N": 32, "BLOCK_K": 16},
        ),
        (
            examples.flash_attention_kernel,
            examples.tilelang_flash_attention_kernel,
            "flash_attn",
            {},
        ),
        (
            examples.flash_attention_kernel,
            examples.tilelang_flash_attention_kernel,
            "flash_attn_2k",
            {"SEQ_LEN": 2048, "HEAD_DIM": 64, "BLOCK_M": 64, "BLOCK_N": 64},
        ),
        (examples.mhc_sinkhorn_kernel, examples.tilelang_mhc_kernel, "mhc", {}),
        (
            examples.mhc_sinkhorn_kernel,
            examples.tilelang_mhc_kernel,
            "mhc_12iters",
            {"K": 128, "BLOCK_M": 32, "BLOCK_N": 32, "BLOCK_K": 16, "SINKHORN_ITERS": 12},
        ),
    ],
)
def test_triton_and_tilelang_emit_identical_tenon_hl_mlir(
    triton_kernel,
    tilelang_kernel,
    canonical_name: str,
    overrides: dict[str, int],
) -> None:
    triton_ir = triton_kernel.lower(overrides, func_name=canonical_name)
    tilelang_ir = tilelang_kernel.lower(overrides, func_name=canonical_name)
    assert triton_ir.structurally_equal(tilelang_ir)
    assert tenon.emit_mlir(triton_ir) == tenon.emit_mlir(tilelang_ir)


def test_tilelang_with_tx_namespace_matches_triton_tlx() -> None:
    @T.prim_func
    def tx_gemm(
        A: T.Tensor(("M", "K"), "float16"),
        B: T.Tensor(("K", "N"), "float16"),
        C: T.Tensor(("M", "N"), "float32"),
        M: T.constexpr = 1024,
        N: T.constexpr = 1024,
        K: T.constexpr = 1024,
        BLOCK_M: T.constexpr = 64,
        BLOCK_N: T.constexpr = 64,
        BLOCK_K: T.constexpr = 16,
    ):
        with T.Kernel(T.ceildiv(N, BLOCK_N), T.ceildiv(M, BLOCK_M), threads=128) as (bx, by):
            A_s = T.alloc_shared((BLOCK_M, BLOCK_K), "float16")
            B_s = T.alloc_shared((BLOCK_K, BLOCK_N), "float16")
            C_f = T.alloc_fragment((BLOCK_M, BLOCK_N), "float32")
            T.clear(C_f)
            for ko in T.Pipelined(T.ceildiv(K, BLOCK_K), num_stages=2):
                T.copy(A[by * BLOCK_M, ko * BLOCK_K], A_s)
                T.copy(B[ko * BLOCK_K, bx * BLOCK_N], B_s)
                T.gemm(A_s, B_s, C_f)
            C_out = tx.epilogue(C_f, dag_ops=["bias_add", "gelu"], required_sram_bytes=8192)
            T.copy(C_out, C[by * BLOCK_M, bx * BLOCK_N])

    ir_tx = tx_gemm.lower(func_name="gemm")
    ir_tl = examples.gemm_kernel.lower(func_name="gemm")
    assert ir_tx.structurally_equal(ir_tl)
    assert tenon.emit_mlir(ir_tx) == tenon.emit_mlir(ir_tl)


# ============================================================================
# 3. Additional DSL Surface: DTypes, Structures, Recurrences, Targets, Helpers
# ============================================================================


@pytest.mark.parametrize(
    ("in_dtype", "acc_dtype", "expected_mm_dtype"),
    [
        ("tl.float16", "tl.float32", "f16_f32"),
        ("tl.bfloat16", "tl.float32", "bf16_f32"),
        ("tl.float32", "tl.float32", "f32_f32"),
        ("tl.int8", "tl.int32", "i8_i32"),
    ],
)
def test_all_contract_matmul_dtypes(
    in_dtype: str, acc_dtype: str, expected_mm_dtype: str
) -> None:
    src = f"""
    def typed_gemm(A_ptr, B_ptr, C_ptr, K: tl.constexpr = 64, BM: tl.constexpr = 32, BN: tl.constexpr = 32, BK: tl.constexpr = 16):
        acc = tl.zeros((BM, BN), dtype={acc_dtype})
        for k in range(0, tl.cdiv(K, BK)):
            a = tl.load(A_ptr, shape=(BM, BK), dtype={in_dtype})
            b = tl.load(B_ptr, shape=(BK, BN), dtype={in_dtype})
            acc = tl.dot(a, b, acc)
        tl.store(C_ptr, acc)
    """
    mlir = tenon.emit_mlir(tenon.lower_source_to_ir(src))
    assert f'dtype = "{expected_mm_dtype}"' in mlir


@pytest.mark.parametrize(
    ("kind", "diag_offset"),
    [
        ("causal", 0),
        ("triangular_lower", -1),
        ("triangular_upper", 2),
        ("block_sparse", 0),
    ],
)
def test_structure_context_manager_and_explicit_unpack(kind: str, diag_offset: int) -> None:
    src_with = f"""
    def with_struct(A_ptr, B_ptr, C_ptr, K: tl.constexpr = 128, BM: tl.constexpr = 32, BN: tl.constexpr = 32, BK: tl.constexpr = 16):
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        with tlx.structure("{kind}", diag_offset={diag_offset}, mask_source="input_structure"):
            for k in range(0, tl.cdiv(K, BK)):
                a = tl.load(A_ptr, shape=(BM, BK), dtype=tl.float16)
                b = tl.load(B_ptr, shape=(BK, BN), dtype=tl.float16)
                acc = tl.dot(a, b, acc)
        tl.store(C_ptr, acc)
    """
    src_unpack = f"""
    def unpack_struct(A_ptr, B_ptr, C_ptr, K: tl.constexpr = 128, BM: tl.constexpr = 32, BN: tl.constexpr = 32, BK: tl.constexpr = 16):
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        k_lo, k_hi = tlx.structure("{kind}", diag_offset={diag_offset}, mask_source="input_structure", k_tiles=tl.cdiv(K, BK))
        for k in range(k_lo, k_hi):
            a = tl.load(A_ptr, shape=(BM, BK), dtype=tl.float16)
            b = tl.load(B_ptr, shape=(BK, BN), dtype=tl.float16)
            acc = tl.dot(a, b, acc)
        tl.store(C_ptr, acc)
    """
    ir1 = tenon.lower_source_to_ir(src_with, func_name="struct_k")
    ir2 = tenon.lower_source_to_ir(src_unpack, func_name="struct_k")
    assert ir1.structurally_equal(ir2)
    mlir = tenon.emit_mlir(ir1)
    assert f'kind = "{kind}"' in mlir
    assert f"diag_offset = {diag_offset} : i64" in mlir


def test_prefix_scan_recurrence_and_dense_structure_no_prune() -> None:
    src = """
    def scan_kernel(X_ptr, Out_ptr, T_LEN: tl.constexpr = 64, BM: tl.constexpr = 16, BN: tl.constexpr = 16):
        state = tl.zeros((BM, BN), dtype=tl.float32)
        tlx.structure("dense", diag_offset=0, mask_source="input_structure")
        for step in range(0, tl.cdiv(T_LEN, BN)):
            x = tl.load(X_ptr, shape=(BM, BN), dtype=tl.float32)
            state = tlx.recurrence("prefix_scan", state, x, eps_clamp=1e-9, num_iters=2)
        tl.store(Out_ptr, state)
    """
    mlir = tenon.emit_mlir(tenon.lower_source_to_ir(src))
    assert "tenon_hl.structure_prune" not in mlir
    assert '"tenon_hl.recurrence_step"' in mlir
    assert 'kind = "prefix_scan"' in mlir
    assert "num_iters = 2 : i64" in mlir


@pytest.mark.parametrize("target", CANONICAL_TARGETS)
def test_all_canonical_targets_accepted(target: str) -> None:
    compiled = examples.gemm_kernel.compile(target=target)
    assert compiled.target == target
    assert f'tenon.target = "{target}"' in compiled.mlir


def test_triton_runtime_helpers() -> None:
    assert tl.cdiv(100, 16) == 7
    assert T.ceildiv(100, 16) == 7
    assert tl.sum([1.0, 2.5, 3.5]) == 7.0
    assert tl.max([1.0, 9.0, 3.0]) == 9.0
    assert pytest.approx(tl.exp(0.0)) == 1.0
    assert tl.where(True, 10, 20) == 10
    assert tl.where(False, 10, 20) == 20
    assert tl.constexpr(64).value == 64


# ============================================================================
# 4. Boundary Discipline (Principle 5): Strict Rejection of Invalid Inputs
# ============================================================================


@pytest.mark.parametrize("bad_eps", [0.0, -1e-12, -1.0, float("nan"), float("inf"), float("-inf"), True, "1e-6"])
def test_reject_invalid_eps_clamp_direct(bad_eps) -> None:
    with pytest.raises(DSLValidationError, match="eps_clamp"):
        tlx.recurrence("online_softmax", None, None, eps_clamp=bad_eps, num_iters=1)


@pytest.mark.parametrize("bad_iters", [0, -1, -10, 1.5, True, False, "2"])
def test_reject_invalid_num_iters_direct(bad_iters) -> None:
    with pytest.raises(DSLValidationError, match="num_iters"):
        tlx.recurrence("sinkhorn_birkhoff", None, None, eps_clamp=1e-12, num_iters=bad_iters)


@pytest.mark.parametrize("bad_kind", ["diagonal", "band", "sliding_window", "", 42, None])
def test_reject_unknown_structure_kind_direct(bad_kind) -> None:
    with pytest.raises(DSLValidationError, match="structure kind"):
        tlx.structure(bad_kind)


@pytest.mark.parametrize("bad_mask_source", ["heuristic", "where", "", 0])
def test_reject_unknown_mask_source_direct(bad_mask_source) -> None:
    with pytest.raises(DSLValidationError, match="mask_source"):
        tlx.structure("causal", mask_source=bad_mask_source)


@pytest.mark.parametrize("bad_offset", [1.5, True, "0"])
def test_reject_invalid_diag_offset_direct(bad_offset) -> None:
    with pytest.raises(DSLValidationError, match="diag_offset"):
        tlx.structure("causal", diag_offset=bad_offset)


def test_reject_invalid_recurrence_epilogue_grouped_conv_and_dtypes() -> None:
    with pytest.raises(DSLValidationError, match="recurrence kind"):
        tlx.recurrence("kalman_filter", None, None)
    with pytest.raises(DSLValidationError, match="required_sram_bytes"):
        tlx.epilogue(None, dag_ops=["relu"], required_sram_bytes=-1)
    with pytest.raises(DSLValidationError, match="dag_ops"):
        tlx.epilogue(None, dag_ops=[123], required_sram_bytes=0)  # type: ignore[list-item]
    with pytest.raises(DSLValidationError, match="dag_ops"):
        tlx.epilogue(None, dag_ops=[""], required_sram_bytes=0)
    with pytest.raises(DSLValidationError, match="num_experts"):
        tlx.grouped_offsets(None, num_experts=0)
    with pytest.raises(DSLValidationError, match="alignment"):
        tlx.grouped_offsets(None, num_experts=8, alignment=12)
    with pytest.raises(DSLValidationError, match="'h'"):
        tlx.implicit_conv_map(0, h=0, w=56, c=64, kh=3, kw=3)
    with pytest.raises(DSLValidationError, match="'pad_h'"):
        tlx.implicit_conv_map(0, h=56, w=56, c=64, kh=3, kw=3, pad_h=-1)
    with pytest.raises(DSLValidationError, match="dtype"):
        T.Tensor(("M", "K"), "float128")
    with pytest.raises(DSLValidationError, match="target"):
        examples.gemm_kernel.compile(target="cuda_h100")


def test_reject_malformed_tlx_structure_inside_ast() -> None:
    bad_kind_src = """
    def bad_struct(A_ptr, B_ptr, C_ptr, BLOCK: tl.constexpr = 16):
        tlx.structure("band_diagonal", diag_offset=0)
        acc = tl.zeros((BLOCK, BLOCK), dtype=tl.float32)
        tl.store(C_ptr, acc)
    """
    with pytest.raises(DSLValidationError, match="structure kind"):
        tenon.lower_source_to_ir(bad_kind_src)

    missing_kind_src = """
    def missing_struct(C_ptr, BLOCK: tl.constexpr = 16):
        tlx.structure()
        acc = tl.zeros((BLOCK, BLOCK), dtype=tl.float32)
        tl.store(C_ptr, acc)
    """
    with pytest.raises(DSLValidationError, match="kind"):
        tenon.lower_source_to_ir(missing_kind_src)

    unexpected_kw_src = """
    def bad_kw_struct(C_ptr, BLOCK: tl.constexpr = 16):
        tlx.structure("causal", bogus_arg=99)
        acc = tl.zeros((BLOCK, BLOCK), dtype=tl.float32)
        tl.store(C_ptr, acc)
    """
    with pytest.raises(DSLValidationError, match="unexpected keyword"):
        tenon.lower_source_to_ir(unexpected_kw_src)


def test_reject_invalid_recurrence_and_epilogue_inside_ast() -> None:
    bad_eps_src = """
    def bad_eps(X_ptr, Out_ptr, B: tl.constexpr = 16):
        x = tl.load(X_ptr, shape=(B, B), dtype=tl.float32)
        y = tlx.recurrence("sinkhorn_birkhoff", x, x, eps_clamp=0.0, num_iters=10)
        tl.store(Out_ptr, y)
    """
    with pytest.raises(DSLValidationError, match="eps_clamp"):
        tenon.lower_source_to_ir(bad_eps_src)

    bad_iters_src = """
    def bad_iters(X_ptr, Out_ptr, B: tl.constexpr = 16):
        x = tl.load(X_ptr, shape=(B, B), dtype=tl.float32)
        y = tlx.recurrence("online_softmax", x, x, eps_clamp=1e-6, num_iters=0)
        tl.store(Out_ptr, y)
    """
    with pytest.raises(DSLValidationError, match="num_iters"):
        tenon.lower_source_to_ir(bad_iters_src)

    bad_sram_src = """
    def bad_sram(C_ptr, B: tl.constexpr = 16):
        acc = tl.zeros((B, B), dtype=tl.float32)
        out = tlx.epilogue(acc, dag_ops=["relu"], required_sram_bytes=-128)
        tl.store(C_ptr, out)
    """
    with pytest.raises(DSLValidationError, match="required_sram_bytes"):
        tenon.lower_source_to_ir(bad_sram_src)


def test_reject_missing_required_constexpr_and_shape_or_dtype_mismatch() -> None:
    @tenon.jit
    def needs_constexpr(A_ptr, B_ptr, C_ptr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        tl.store(C_ptr, acc)

    with pytest.raises(DSLValidationError, match="BLOCK_N"):
        needs_constexpr.lower({"BLOCK_M": 64})

    # Succeeds once all required constexprs are supplied
    ir = needs_constexpr.lower({"BLOCK_M": 64, "BLOCK_N": tl.constexpr(32)})
    assert "tensor<64x32xf32>" in tenon.emit_mlir(ir)

    # K dimension mismatch in tile_matmul
    bad_shape_src = """
    def bad_k(A_ptr, B_ptr, C_ptr):
        a = tl.load(A_ptr, shape=(64, 16), dtype=tl.float16)
        b = tl.load(B_ptr, shape=(32, 64), dtype=tl.float16)
        acc = tl.zeros((64, 64), dtype=tl.float32)
        out = tl.dot(a, b, acc)
        tl.store(C_ptr, out)
    """
    with pytest.raises(DSLValidationError, match="inner K dimension mismatch"):
        tenon.lower_source_to_ir(bad_shape_src)

    # Incompatible operand dtypes in tile_matmul
    bad_dtype_src = """
    def bad_mm_dtype(A_ptr, B_ptr, C_ptr):
        a = tl.load(A_ptr, shape=(64, 16), dtype=tl.float16)
        b = tl.load(B_ptr, shape=(16, 64), dtype=tl.int8)
        acc = tl.zeros((64, 64), dtype=tl.float32)
        out = tl.dot(a, b, acc)
        tl.store(C_ptr, out)
    """
    with pytest.raises(DSLValidationError, match="Unsupported tile_matmul operand dtypes"):
        tenon.lower_source_to_ir(bad_dtype_src)


@pytest.mark.parametrize("op_expr", ["tl.exp(acc)", "tl.sum(acc, axis=1)", "tl.max(acc, axis=1)"])
def test_reject_standalone_triton_exp_sum_max_without_contract(op_expr: str) -> None:
    src = f"""
    def bad_elem(C_ptr):
        acc = tl.zeros((64, 64), dtype=tl.float32)
        out = {op_expr}
        tl.store(C_ptr, out)
    """
    with pytest.raises(DSLCompilationError, match="not lowered directly to TenonHL"):
        tenon.lower_source_to_ir(src)


def test_reject_tile_mask_where_but_allow_i1_guard_where() -> None:
    tile_mask_src = """
    def bad_where(C_ptr, BM: tl.constexpr = 64, BN: tl.constexpr = 64):
        offs_m = tl.arange(0, BM)
        offs_n = tl.arange(0, BN)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        out = tl.where(offs_m[:, None] >= offs_n[None, :], acc, -1e9)
        tl.store(C_ptr, out)
    """
    with pytest.raises(DSLCompilationError, match="tl.where"):
        tenon.lower_source_to_ir(tile_mask_src)

    guard_where_src = """
    def ok_where(offsets_ptr, C_ptr):
        valid = tlx.grouped_offsets(offsets_ptr, num_experts=4, alignment=16)
        a = tl.zeros((32, 32), dtype=tl.float32)
        b = tl.zeros((32, 32), dtype=tl.float32)
        out = tl.where(valid, a, b)
        tl.store(C_ptr, out)
    """
    mlir = tenon.emit_mlir(tenon.lower_source_to_ir(guard_where_src))
    assert "scf.if" in mlir
    assert "-> tensor<32x32xf32>" in mlir


@pytest.mark.parametrize("flag", ["transpose_A=True", "transpose_B=True"])
def test_reject_tilelang_gemm_transpose_flags(flag: str) -> None:
    src = f"""
    def bad_transpose(
        A: T.Tensor(("M", "K"), "float16"),
        B: T.Tensor(("K", "N"), "float16"),
        C: T.Tensor(("M", "N"), "float32"),
    ):
        with T.Kernel(1, threads=128) as bx:
            A_s = T.alloc_shared((64, 16), "float16")
            B_s = T.alloc_shared((16, 64), "float16")
            C_f = T.alloc_fragment((64, 64), "float32")
            T.clear(C_f)
            T.copy(A[0, 0], A_s)
            T.copy(B[0, 0], B_s)
            T.gemm(A_s, B_s, C_f, {flag})
            T.copy(C_f, C[0, 0])
    """
    with pytest.raises(DSLValidationError, match="not supported in TenonHL v0.1"):
        tenon.lower_source_to_ir(src, frontend="tilelang")


@pytest.mark.parametrize(
    "bad_expr",
    [
        "acc + 5",
        "A_ptr * B_ptr",
        "valid + 1",
        "pid_m / 2",
    ],
)
def test_reject_unsupported_binop_operands_zero_silent_fallback(bad_expr: str) -> None:
    src = f"""
    def bad_binop(A_ptr, B_ptr, offsets_ptr, C_ptr):
        pid_m = tl.program_id(0)
        valid = tlx.grouped_offsets(offsets_ptr, num_experts=4, alignment=16)
        acc = tl.zeros((16, 16), dtype=tl.float32)
        x = {bad_expr}
        tl.store(C_ptr, acc)
    """
    with pytest.raises(DSLCompilationError):
        tenon.lower_source_to_ir(src)


def test_index_scalar_arithmetic_materializes_arith_ops() -> None:
    src = """
    def idx_arith(Img_ptr, Flt_ptr, Out_ptr):
        pid_m = tl.program_id(0)
        lin = pid_m * 64 + 1
        in_row, in_col, in_bounds = tlx.implicit_conv_map(lin, h=56, w=56, c=64, kh=3, kw=3)
        img = tl.load(Img_ptr, shape=(64, 16), dtype=tl.float16, mask=in_bounds, other=0.0)
        flt = tl.load(Flt_ptr, shape=(16, 64), dtype=tl.float16)
        acc = tl.dot(img, flt)
        tl.store(Out_ptr, acc)
    """
    mlir = tenon.emit_mlir(tenon.lower_source_to_ir(src))
    assert "arith.muli" in mlir
    assert "arith.addi" in mlir
    assert '"tenon_hl.implicit_conv_map"' in mlir
    assert "scf.if" in mlir
    assert "-> tensor<64x64xf32>" in mlir
    if MLIR_OPT is not None:
        proc = subprocess.run(
            [str(MLIR_OPT), "--allow-unregistered-dialect"],
            input=mlir,
            text=True,
            capture_output=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr


def test_triton_load_other_nonzero_and_tilelang_fill_nonzero_rejected() -> None:
    bad_other_src = """
    def bad_other(A_ptr, C_ptr):
        a = tl.load(A_ptr, shape=(32, 32), dtype=tl.float32, other=1.0)
        tl.store(C_ptr, a)
    """
    with pytest.raises(DSLValidationError, match="zero fallback"):
        tenon.lower_source_to_ir(bad_other_src)

    bad_fill_src = """
    def bad_fill(C: T.Tensor((32, 32), "float32")):
        with T.Kernel(1, threads=128) as bx:
            buf = T.alloc_fragment((32, 32), "float32")
            T.fill(buf, 1.0)
            T.copy(buf, C[0, 0])
    """
    with pytest.raises(DSLValidationError, match="zero initialization"):
        tenon.lower_source_to_ir(bad_fill_src, frontend="tilelang")


def test_dynamic_if_tracks_tilelang_copy_and_rejects_single_branch_def() -> None:
    else_only_src = """
    def bad_else_only(offsets_ptr, C_ptr):
        valid = tlx.grouped_offsets(offsets_ptr, num_experts=4, alignment=16)
        if valid:
            pass
        else:
            only_else = tl.zeros((16, 16), dtype=tl.float32)
        tl.store(C_ptr, tl.zeros((16, 16), dtype=tl.float32))
    """
    with pytest.raises(DSLValidationError, match="only in the 'else' branch"):
        tenon.lower_source_to_ir(else_only_src)

    tilelang_if_copy_src = """
    def tl_if_copy(
        X: T.Tensor((32, 32), "float32"),
        offsets: T.MemRef((5,), "int64"),
        Y: T.Tensor((32, 32), "float32"),
    ):
        with T.Kernel(1, threads=128) as bx:
            valid = T.grouped_offsets(offsets, num_experts=4, alignment=16)
            buf = T.alloc_fragment((32, 32), "float32")
            T.clear(buf)
            if valid:
                T.copy(X[0, 0], buf)
            T.copy(buf, Y[0, 0])
    """
    mlir = tenon.emit_mlir(tenon.lower_source_to_ir(tilelang_if_copy_src, frontend="tilelang"))
    assert "scf.if" in mlir
    assert "-> (tensor<32x32xf32>)" in mlir
    assert "-> tensor<32x32xf32>" in mlir


def test_readme_structure_kinds_match_ir_contract() -> None:
    readme = (REPO_ROOT / "template" / "dsl" / "README.md").read_text()
    assert "sliding_window" not in readme
    for kind in SUPPORTED_STRUCTURES:
        assert f"`{kind}`" in readme


# ============================================================================
# 5. Live MLIR 18.1.8 & tenon-opt End-to-End Integration Checks
# ============================================================================


@pytest.mark.skipif(MLIR_OPT is None, reason="mlir-opt 18.1.8 not installed")
@pytest.mark.parametrize(
    "kernel",
    examples.ALL_TRITON_CASE_STUDIES + examples.ALL_TILELANG_EQUIVALENTS,
    ids=lambda k: k.__name__,
)
def test_emitted_mlir_parses_cleanly_in_mlir_opt_18(kernel) -> None:
    assert MLIR_OPT is not None
    mlir = kernel.to_mlir()
    proc = subprocess.run(
        [str(MLIR_OPT), "--allow-unregistered-dialect"],
        input=mlir,
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, f"mlir-opt rejected {kernel.__name__}:\n{proc.stderr}\n{mlir}"


@pytest.mark.skipif(not TENON_OPT.exists(), reason="build/tenon-opt not built")
@pytest.mark.parametrize("target", CANONICAL_TARGETS)
@pytest.mark.parametrize(
    "kernel",
    examples.ALL_TRITON_CASE_STUDIES + examples.ALL_TILELANG_EQUIVALENTS,
    ids=lambda k: k.__name__,
)
def test_emitted_mlir_passes_full_tenon_opt_pipeline(kernel, target: str) -> None:
    mlir = kernel.to_mlir(target=target)
    proc = subprocess.run(
        [
            str(TENON_OPT),
            "--tenon-structure-pruning",
            f"--tenon-epilogue-cost-fusion=target={target}",
            f"--tenon-lower-to-kalgebra=target={target}",
            f"--tenon-kalgebra-pipeline=target={target} stages=2",
        ],
        input=mlir,
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"tenon-opt failed for {kernel.__name__} on {target}:\n{proc.stderr}\n{mlir}"
    )
    assert "kalgebra.mma_atom" in proc.stdout


@pytest.mark.skipif(not TENON_OPT.exists(), reason="build/tenon-opt not built")
def test_output_where_mask_source_rejected_by_tenon_structure_pruning() -> None:
    src = """
    def output_where_kernel(Q_ptr, K_ptr, O_ptr, SEQ: tl.constexpr = 256, BM: tl.constexpr = 64, BN: tl.constexpr = 64):
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        tlx.structure("causal", diag_offset=0, mask_source="output_where")
        for kv in range(0, tl.cdiv(SEQ, BN)):
            q = tl.load(Q_ptr, shape=(BM, BN), dtype=tl.float16)
            kt = tl.load(K_ptr, shape=(BN, BN), dtype=tl.float16)
            acc = tl.dot(q, kt, acc)
        tl.store(O_ptr, acc)
    """
    mlir = tenon.emit_mlir(tenon.lower_source_to_ir(src))
    assert 'mask_source = "output_where"' in mlir
    proc = subprocess.run(
        [str(TENON_OPT), "--tenon-structure-pruning"],
        input=mlir,
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "output_where" in proc.stderr


@pytest.mark.skipif(not TENON_OPT.exists(), reason="build/tenon-opt not built")
@pytest.mark.parametrize(
    ("target", "in_dtype", "acc_dtype"),
    [
        ("amd", "tl.bfloat16", "tl.float32"),
        ("hygon_dcu", "tl.bfloat16", "tl.float32"),
        ("m1", "tl.float32", "tl.float32"),
        ("amd", "tl.int8", "tl.int32"),
        ("ascend_910b3", "tl.int8", "tl.int32"),
    ],
)
def test_target_supported_specialized_dtypes_pass_tenon_opt(
    target: str, in_dtype: str, acc_dtype: str
) -> None:
    src = f"""
    def specialized_gemm(A_ptr, B_ptr, C_ptr, K: tl.constexpr = 64, BM: tl.constexpr = 32, BN: tl.constexpr = 32, BK: tl.constexpr = 16):
        acc = tl.zeros((BM, BN), dtype={acc_dtype})
        for k in range(0, tl.cdiv(K, BK)):
            a = tl.load(A_ptr, shape=(BM, BK), dtype={in_dtype})
            b = tl.load(B_ptr, shape=(BK, BN), dtype={in_dtype})
            acc = tl.dot(a, b, acc)
        tl.store(C_ptr, acc)
    """
    mlir = tenon.emit_mlir(tenon.lower_source_to_ir(src, target=target))
    proc = subprocess.run(
        [
            str(TENON_OPT),
            "--tenon-structure-pruning",
            f"--tenon-epilogue-cost-fusion=target={target}",
            f"--tenon-lower-to-kalgebra=target={target}",
            f"--tenon-kalgebra-pipeline=target={target} stages=2",
        ],
        input=mlir,
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, f"tenon-opt failed on {target} ({in_dtype}):\n{proc.stderr}"
    assert "kalgebra.mma_atom" in proc.stdout
