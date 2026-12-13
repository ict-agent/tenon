"""Registry of all 34 portable Triton + tlx kernels for the Held-Out LLM Suite."""

from __future__ import annotations

from typing import Any, Callable

from .liger_alignment_ops import (
    op_18_grpo_loss,
    op_19_dpo_loss,
    op_20_orpo_loss,
    op_21_cpo_loss,
    op_22_simpo_loss,
    op_23_kto_loss,
    op_28_sparsemax,
    op_29_qwen2vl_mrope_3d,
    op_30_llama4_rope,
    op_31_dynamic_tanh_dyt,
    op_32_modulated_rmsnorm,
    op_33_geglu,
    op_34_multi_token_attention,
)
from .liger_chunked_losses import (
    op_15_fused_linear_cross_entropy,
    op_16_fused_linear_jsd,
    op_17_fused_linear_kl_div,
    op_24_cross_entropy_zloss_smooth,
    op_25_jsd_loss,
    op_26_kl_div_loss,
    op_27_tvd_loss,
)
from .serving_attn import (
    op_01_mla_ragged_prefill_causal,
    op_02_mla_paged_decode_ps1,
    op_03_mla_paged_decode_ps64,
    op_04_mla_paged_prefill_causal,
    op_08_dsa_paged_sparse_attn,
    op_09_gqa_ragged_prefill_d128,
    op_10_gqa_ragged_prefill_d64,
    op_11_gqa_paged_decode_ps16,
)
from .serving_recurrent_norm import (
    op_05_gdn_prefill_k_last,
    op_06_gdn_decode_k_last,
    op_07_gdn_mtp_k_last,
    op_12_mamba_ssu_decode,
    op_13_fused_add_rmsnorm,
    op_14_partial_rope_neox,
)

KERNEL_REGISTRY: dict[str, Callable[..., Any]] = {
    "01_mla_ragged_prefill_causal": op_01_mla_ragged_prefill_causal,
    "02_mla_paged_decode_ps1": op_02_mla_paged_decode_ps1,
    "03_mla_paged_decode_ps64": op_03_mla_paged_decode_ps64,
    "04_mla_paged_prefill_causal": op_04_mla_paged_prefill_causal,
    "05_gdn_prefill_k_last": op_05_gdn_prefill_k_last,
    "06_gdn_decode_k_last": op_06_gdn_decode_k_last,
    "07_gdn_mtp_k_last": op_07_gdn_mtp_k_last,
    "08_dsa_paged_sparse_attn": op_08_dsa_paged_sparse_attn,
    "09_gqa_ragged_prefill_d128": op_09_gqa_ragged_prefill_d128,
    "10_gqa_ragged_prefill_d64": op_10_gqa_ragged_prefill_d64,
    "11_gqa_paged_decode_ps16": op_11_gqa_paged_decode_ps16,
    "12_mamba_ssu_decode": op_12_mamba_ssu_decode,
    "13_fused_add_rmsnorm": op_13_fused_add_rmsnorm,
    "14_partial_rope_neox": op_14_partial_rope_neox,
    "15_fused_linear_cross_entropy": op_15_fused_linear_cross_entropy,
    "16_fused_linear_jsd": op_16_fused_linear_jsd,
    "17_fused_linear_kl_div": op_17_fused_linear_kl_div,
    "18_grpo_loss": op_18_grpo_loss,
    "19_dpo_loss": op_19_dpo_loss,
    "20_orpo_loss": op_20_orpo_loss,
    "21_cpo_loss": op_21_cpo_loss,
    "22_simpo_loss": op_22_simpo_loss,
    "23_kto_loss": op_23_kto_loss,
    "24_cross_entropy_zloss_smooth": op_24_cross_entropy_zloss_smooth,
    "25_jsd_loss": op_25_jsd_loss,
    "26_kl_div_loss": op_26_kl_div_loss,
    "27_tvd_loss": op_27_tvd_loss,
    "28_sparsemax": op_28_sparsemax,
    "29_qwen2vl_mrope_3d": op_29_qwen2vl_mrope_3d,
    "30_llama4_rope": op_30_llama4_rope,
    "31_dynamic_tanh_dyt": op_31_dynamic_tanh_dyt,
    "32_modulated_rmsnorm": op_32_modulated_rmsnorm,
    "33_geglu": op_33_geglu,
    "34_multi_token_attention": op_34_multi_token_attention,
}


def get_kernel_registry() -> dict[str, Callable[..., Any]]:
    return dict(KERNEL_REGISTRY)


__all__ = ["KERNEL_REGISTRY", "get_kernel_registry"]
