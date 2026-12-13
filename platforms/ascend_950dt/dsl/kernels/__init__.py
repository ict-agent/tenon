"""Portable Triton+`tlx` flagship and general vector kernel library for Tenon Ascend 950DT."""

from __future__ import annotations

from kernels import conv2d, flash_attention, fused_moe, gemm, llm_suite, mhc, sparse_attention, vector_ops

ALL_FLAGSHIP_KERNELS = (
    gemm.gemm_dense_kernel,
    gemm.gemm_splitk_kernel,
    gemm.gemm_epilogue_kernel,
    flash_attention.flash_attention_prefill_kernel,
    flash_attention.flash_attention_decode_splitkv_kernel,
    flash_attention.flash_attention_decode_combine_kernel,
    fused_moe.fused_moe_gate_up_swiglu_kernel,
    fused_moe.fused_moe_gate_up_swiglu_packed_kernel,
    fused_moe.fused_moe_down_kernel,
    fused_moe.moe_token_gather_kernel,
    fused_moe.moe_weighted_combine_kernel,
    sparse_attention.sparse_attention_3in1_kernel,
    sparse_attention.sparse_attention_csr_kernel,
    mhc.mhc_sinkhorn_fwd_kernel,
    mhc.mhc_sinkhorn_bwd_kernel,
    mhc.mhc_stream_mix_kernel,
    mhc.mhc_post_fwd_kernel,
    mhc.mhc_pre_apply_mix_kernel,
    mhc.mhc_pre_big_fuse_kernel,
    conv2d.conv2d_implicit_gemm_kernel,
)

ALL_LLM_SUITE_KERNELS = llm_suite.ALL_LLM_SUITE_KERNELS

ALL_VECTOR_KERNELS = (
    vector_ops.vec_add_kernel,
    vector_ops.softmax_row_kernel,
    vector_ops.rmsnorm_row_kernel,
    vector_ops.layernorm_row_kernel,
    vector_ops.prefix_scan_row_kernel,
    vector_ops.fused_mse_loss_row_kernel,
)

__all__ = [
    "ALL_FLAGSHIP_KERNELS",
    "ALL_LLM_SUITE_KERNELS",
    "ALL_VECTOR_KERNELS",
    "llm_suite",
    "gemm",
    "flash_attention",
    "fused_moe",
    "sparse_attention",
    "mhc",
    "conv2d",
    "vector_ops",
]
