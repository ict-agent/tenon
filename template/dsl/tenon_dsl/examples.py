"""Six Triton-style examples and three corresponding TileLang-style examples."""

from __future__ import annotations

import tenon_dsl as tenon
import tenon_dsl.language as tl
import tenon_dsl.tilelang as T
import tenon_dsl.tlx as tlx


# ============================================================================
# Case Study 1: Dense GEMM + Epilogue (Triton+tlx and TileLang)
# ============================================================================

@tenon.jit
def gemm_kernel(
    A_ptr,
    B_ptr,
    C_ptr,
    M: tl.constexpr = 1024,
    N: tl.constexpr = 1024,
    K: tl.constexpr = 1024,
    BLOCK_M: tl.constexpr = 64,
    BLOCK_N: tl.constexpr = 64,
    BLOCK_K: tl.constexpr = 16,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        offs_k = k * BLOCK_K + tl.arange(0, BLOCK_K)
        a = tl.load(A_ptr + offs_m[:, None] * K + offs_k[None, :], dtype=tl.float16)
        b = tl.load(B_ptr + offs_k[:, None] * N + offs_n[None, :], dtype=tl.float16)
        acc = tl.dot(a, b, acc)
    out = tlx.epilogue(acc, dag_ops=["bias_add", "gelu"], required_sram_bytes=8192)
    tl.store(C_ptr + offs_m[:, None] * N + offs_n[None, :], out)


@T.prim_func
def tilelang_gemm_kernel(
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
        A_shared = T.alloc_shared((BLOCK_M, BLOCK_K), "float16")
        B_shared = T.alloc_shared((BLOCK_K, BLOCK_N), "float16")
        C_local = T.alloc_fragment((BLOCK_M, BLOCK_N), "float32")
        T.clear(C_local)
        for ko in T.Pipelined(T.ceildiv(K, BLOCK_K), num_stages=2):
            T.copy(A[by * BLOCK_M, ko * BLOCK_K], A_shared)
            T.copy(B[ko * BLOCK_K, bx * BLOCK_N], B_shared)
            T.gemm(A_shared, B_shared, C_local)
        C_out = T.epilogue(C_local, dag_ops=["bias_add", "gelu"], required_sram_bytes=8192)
        T.copy(C_out, C[by * BLOCK_M, bx * BLOCK_N])


# ============================================================================
# Case Study 2: FlashAttention (Causal + Online Softmax) (Triton+tlx and TileLang)
# ============================================================================

@tenon.jit
def flash_attention_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    O_ptr,
    SEQ_LEN: tl.constexpr = 1024,
    HEAD_DIM: tl.constexpr = 64,
    BLOCK_M: tl.constexpr = 64,
    BLOCK_N: tl.constexpr = 64,
):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    state = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    o_acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    tlx.structure("causal", diag_offset=0, mask_source="input_structure")
    for kv_idx in range(0, tl.cdiv(SEQ_LEN, BLOCK_N)):
        offs_n = kv_idx * BLOCK_N + tl.arange(0, BLOCK_N)
        q = tl.load(Q_ptr + offs_m[:, None] * HEAD_DIM + offs_d[None, :], dtype=tl.float16)
        kt = tl.load(K_ptr + offs_d[:, None] * SEQ_LEN + offs_n[None, :], dtype=tl.float16)
        v = tl.load(V_ptr + offs_n[:, None] * HEAD_DIM + offs_d[None, :], dtype=tl.float16)
        s = tl.dot(q, kt)
        state = tlx.recurrence("online_softmax", state, s, eps_clamp=1e-6, num_iters=1)
        p_f16 = tl.cast(state, tl.float16)
        o_acc = tl.dot(p_f16, v, o_acc)
    out = tlx.epilogue(o_acc, dag_ops=["rescale_inv_l"], required_sram_bytes=4096)
    tl.store(O_ptr + offs_m[:, None] * HEAD_DIM + offs_d[None, :], out)


@T.prim_func
def tilelang_flash_attention_kernel(
    Q: T.Tensor(("SEQ_LEN", "HEAD_DIM"), "float16"),
    K: T.Tensor(("HEAD_DIM", "SEQ_LEN"), "float16"),
    V: T.Tensor(("SEQ_LEN", "HEAD_DIM"), "float16"),
    O: T.Tensor(("SEQ_LEN", "HEAD_DIM"), "float32"),
    SEQ_LEN: T.constexpr = 1024,
    HEAD_DIM: T.constexpr = 64,
    BLOCK_M: T.constexpr = 64,
    BLOCK_N: T.constexpr = 64,
):
    with T.Kernel(T.ceildiv(SEQ_LEN, BLOCK_M), threads=128) as bx:
        Q_shared = T.alloc_shared((BLOCK_M, HEAD_DIM), "float16")
        K_shared = T.alloc_shared((HEAD_DIM, BLOCK_N), "float16")
        V_shared = T.alloc_shared((BLOCK_N, HEAD_DIM), "float16")
        S_local = T.alloc_fragment((BLOCK_M, BLOCK_N), "float32")
        state_local = T.alloc_fragment((BLOCK_M, BLOCK_N), "float32")
        O_local = T.alloc_fragment((BLOCK_M, HEAD_DIM), "float32")
        T.clear(state_local)
        T.clear(O_local)
        T.structure("causal", diag_offset=0, mask_source="input_structure")
        for ko in T.Pipelined(T.ceildiv(SEQ_LEN, BLOCK_N), num_stages=2):
            T.copy(Q[bx * BLOCK_M, 0], Q_shared)
            T.copy(K[0, ko * BLOCK_N], K_shared)
            T.copy(V[ko * BLOCK_N, 0], V_shared)
            T.clear(S_local)
            T.gemm(Q_shared, K_shared, S_local)
            state_local = T.recurrence(
                "online_softmax", state_local, S_local, eps_clamp=1e-6, num_iters=1
            )
            p_f16 = T.cast(state_local, "float16")
            T.gemm(p_f16, V_shared, O_local)
        O_out = T.epilogue(O_local, dag_ops=["rescale_inv_l"], required_sram_bytes=4096)
        T.copy(O_out, O[bx * BLOCK_M, 0])


# ============================================================================
# Case Study 3: FusedMoE (Grouped Offsets + SwiGLU Router Epilogue)
# ============================================================================

@tenon.jit
def fused_moe_kernel(
    X_ptr,
    W_ptr,
    offsets_ptr,
    Y_ptr,
    NUM_EXPERTS: tl.constexpr = 8,
    K: tl.constexpr = 1024,
    BLOCK_M: tl.constexpr = 64,
    BLOCK_N: tl.constexpr = 64,
    BLOCK_K: tl.constexpr = 16,
    ALIGNMENT: tl.constexpr = 16,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    valid = tlx.grouped_offsets(offsets_ptr, num_experts=NUM_EXPERTS, alignment=ALIGNMENT)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        offs_k = k * BLOCK_K + tl.arange(0, BLOCK_K)
        x_tile = tl.load(X_ptr + offs_m[:, None] * K + offs_k[None, :], dtype=tl.float16)
        w_tile = tl.load(W_ptr + offs_k[:, None] * BLOCK_N + offs_n[None, :], dtype=tl.float16)
        acc = tl.dot(x_tile, w_tile, acc)
    out = tlx.epilogue(
        acc,
        dag_ops=["silu", "gate_mul", "router_weight_scale"],
        required_sram_bytes=12288,
    )
    tl.store(Y_ptr + offs_m[:, None] * BLOCK_N + offs_n[None, :], out, mask=valid)


# ============================================================================
# Case Study 4: Block-Sparse Attention
# ============================================================================

@tenon.jit
def sparse_attention_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    O_ptr,
    SEQ_LEN: tl.constexpr = 2048,
    HEAD_DIM: tl.constexpr = 64,
    BLOCK_M: tl.constexpr = 64,
    BLOCK_N: tl.constexpr = 64,
):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    state = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    o_acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    tlx.structure("block_sparse", diag_offset=0, mask_source="input_structure")
    for kv_idx in range(0, tl.cdiv(SEQ_LEN, BLOCK_N)):
        offs_n = kv_idx * BLOCK_N + tl.arange(0, BLOCK_N)
        q = tl.load(Q_ptr + offs_m[:, None] * HEAD_DIM + offs_d[None, :], dtype=tl.float16)
        kt = tl.load(K_ptr + offs_d[:, None] * SEQ_LEN + offs_n[None, :], dtype=tl.float16)
        v = tl.load(V_ptr + offs_n[:, None] * HEAD_DIM + offs_d[None, :], dtype=tl.float16)
        s = tl.dot(q, kt)
        state = tlx.recurrence("online_softmax", state, s, eps_clamp=1e-6, num_iters=1)
        p_f16 = tl.cast(state, tl.float16)
        o_acc = tl.dot(p_f16, v, o_acc)
    out = tlx.epilogue(o_acc, dag_ops=["rescale_inv_l"], required_sram_bytes=4096)
    tl.store(O_ptr + offs_m[:, None] * HEAD_DIM + offs_d[None, :], out)


# ============================================================================
# Case Study 5: DeepSeek mHC Sinkhorn-Knopp (Triton+tlx and TileLang)
# ============================================================================

@tenon.jit
def mhc_sinkhorn_kernel(
    H_init_ptr,
    H_logits_ptr,
    X_ptr,
    Y_ptr,
    K: tl.constexpr = 256,
    BLOCK_M: tl.constexpr = 64,
    BLOCK_N: tl.constexpr = 64,
    BLOCK_K: tl.constexpr = 16,
    SINKHORN_ITERS: tl.constexpr = 20,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k0 = tl.arange(0, BLOCK_K)
    h_init = tl.load(H_init_ptr + offs_m[:, None] * BLOCK_K + offs_k0[None, :], dtype=tl.float32)
    h_logits = tl.load(H_logits_ptr + offs_m[:, None] * BLOCK_K + offs_k0[None, :], dtype=tl.float32)
    h_proj = tlx.recurrence(
        "sinkhorn_birkhoff", h_init, h_logits, eps_clamp=1e-12, num_iters=SINKHORN_ITERS
    )
    h_f16 = tl.cast(h_proj, tl.float16)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        offs_k = k * BLOCK_K + tl.arange(0, BLOCK_K)
        x_tile = tl.load(X_ptr + offs_k[:, None] * BLOCK_N + offs_n[None, :], dtype=tl.float16)
        acc = tl.dot(h_f16, x_tile, acc)
    out = tlx.epilogue(acc, dag_ops=["residual_add"], required_sram_bytes=4096)
    tl.store(Y_ptr + offs_m[:, None] * BLOCK_N + offs_n[None, :], out)


@T.prim_func
def tilelang_mhc_kernel(
    H_init: T.Tensor(("M", "BLOCK_K"), "float32"),
    H_logits: T.Tensor(("M", "BLOCK_K"), "float32"),
    X: T.Tensor(("K", "N"), "float16"),
    Y: T.Tensor(("M", "N"), "float32"),
    K: T.constexpr = 256,
    BLOCK_M: T.constexpr = 64,
    BLOCK_N: T.constexpr = 64,
    BLOCK_K: T.constexpr = 16,
    SINKHORN_ITERS: T.constexpr = 20,
):
    with T.Kernel(T.ceildiv(K, BLOCK_K), threads=128) as bx:
        H_init_s = T.alloc_shared((BLOCK_M, BLOCK_K), "float32")
        H_logits_s = T.alloc_shared((BLOCK_M, BLOCK_K), "float32")
        X_s = T.alloc_shared((BLOCK_K, BLOCK_N), "float16")
        Y_local = T.alloc_fragment((BLOCK_M, BLOCK_N), "float32")
        T.copy(H_init[bx * BLOCK_M, 0], H_init_s)
        T.copy(H_logits[bx * BLOCK_M, 0], H_logits_s)
        H_proj = T.recurrence(
            "sinkhorn_birkhoff",
            H_init_s,
            H_logits_s,
            eps_clamp=1e-12,
            num_iters=SINKHORN_ITERS,
        )
        H_f16 = T.cast(H_proj, "float16")
        T.clear(Y_local)
        for ko in T.Pipelined(T.ceildiv(K, BLOCK_K), num_stages=2):
            T.copy(X[ko * BLOCK_K, 0], X_s)
            T.gemm(H_f16, X_s, Y_local)
        Y_out = T.epilogue(Y_local, dag_ops=["residual_add"], required_sram_bytes=4096)
        T.copy(Y_out, Y[bx * BLOCK_M, 0])


# ============================================================================
# Case Study 6: Conv2D Implicit GEMM
# ============================================================================

@tenon.jit
def conv2d_implicit_gemm_kernel(
    Img_ptr,
    Flt_ptr,
    Out_ptr,
    H: tl.constexpr = 56,
    W: tl.constexpr = 56,
    C: tl.constexpr = 64,
    KH: tl.constexpr = 3,
    KW: tl.constexpr = 3,
    STRIDE_H: tl.constexpr = 1,
    STRIDE_W: tl.constexpr = 1,
    PAD_H: tl.constexpr = 1,
    PAD_W: tl.constexpr = 1,
    BLOCK_M: tl.constexpr = 64,
    BLOCK_N: tl.constexpr = 64,
    BLOCK_K: tl.constexpr = 16,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    in_row, in_col, in_bounds = tlx.implicit_conv_map(
        pid_m,
        h=H,
        w=W,
        c=C,
        kh=KH,
        kw=KW,
        stride_h=STRIDE_H,
        stride_w=STRIDE_W,
        pad_h=PAD_H,
        pad_w=PAD_W,
    )
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(C * KH * KW, BLOCK_K)):
        offs_k = k * BLOCK_K + tl.arange(0, BLOCK_K)
        img = tl.load(Img_ptr + offs_m[:, None] * BLOCK_K + offs_k[None, :], dtype=tl.float16)
        flt = tl.load(Flt_ptr + offs_k[:, None] * BLOCK_N + offs_n[None, :], dtype=tl.float16)
        acc = tl.dot(img, flt, acc)
    out = tlx.epilogue(acc, dag_ops=["bias_add", "relu"], required_sram_bytes=4096)
    tl.store(Out_ptr + offs_m[:, None] * BLOCK_N + offs_n[None, :], out, mask=in_bounds)


ALL_TRITON_CASE_STUDIES = (
    gemm_kernel,
    flash_attention_kernel,
    fused_moe_kernel,
    sparse_attention_kernel,
    mhc_sinkhorn_kernel,
    conv2d_implicit_gemm_kernel,
)

ALL_TILELANG_EQUIVALENTS = (
    tilelang_gemm_kernel,
    tilelang_flash_attention_kernel,
    tilelang_mhc_kernel,
)

__all__ = [
    "gemm_kernel",
    "flash_attention_kernel",
    "fused_moe_kernel",
    "sparse_attention_kernel",
    "mhc_sinkhorn_kernel",
    "conv2d_implicit_gemm_kernel",
    "tilelang_gemm_kernel",
    "tilelang_flash_attention_kernel",
    "tilelang_mhc_kernel",
    "ALL_TRITON_CASE_STUDIES",
    "ALL_TILELANG_EQUIVALENTS",
]
