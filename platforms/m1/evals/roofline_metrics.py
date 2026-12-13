"""Analytical Roofline, MFU, MBU, and SOL% metrics for Apple M1 Max (34 held-out operators)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch


@dataclass(frozen=True)
class M1MaxRooflineSpec:
    """Hardware theoretical and empirical probe Roofline ceilings for Apple M1 Max (32-core AGX GPU)."""

    theoretical_fp32_tflops: float = 10.4
    theoretical_fp16_tflops: float = 10.4
    theoretical_bw_gbs: float = 400.0
    empirical_fp32_sgmm_tflops: float = 10.171
    empirical_fp16_sgmm_tflops: float = 9.634
    empirical_stream_bw_gbs: float = 373.83

    def theoretical_peak_tflops(self, dtype: str | torch.dtype) -> float:
        return self.theoretical_fp16_tflops if _norm_dtype(dtype) == "float16" else self.theoretical_fp32_tflops

    def empirical_peak_tflops(self, dtype: str | torch.dtype) -> float:
        return self.empirical_fp16_sgmm_tflops if _norm_dtype(dtype) == "float16" else self.empirical_fp32_sgmm_tflops

    def empirical_ridge_point(self, dtype: str | torch.dtype) -> float:
        return (self.empirical_peak_tflops(dtype) * 1e3) / self.empirical_stream_bw_gbs

    def theoretical_ridge_point(self, dtype: str | torch.dtype) -> float:
        return (self.theoretical_peak_tflops(dtype) * 1e3) / self.theoretical_bw_gbs

    def as_dict(self) -> dict[str, float]:
        return {
            "theoretical_fp32_tflops": self.theoretical_fp32_tflops,
            "theoretical_fp16_tflops": self.theoretical_fp16_tflops,
            "theoretical_bw_gbs": self.theoretical_bw_gbs,
            "empirical_fp32_sgmm_tflops": self.empirical_fp32_sgmm_tflops,
            "empirical_fp16_sgmm_tflops": self.empirical_fp16_sgmm_tflops,
            "empirical_stream_bw_gbs": self.empirical_stream_bw_gbs,
            "empirical_fp32_ridge_flop_per_byte": round(self.empirical_ridge_point("float32"), 4),
            "empirical_fp16_ridge_flop_per_byte": round(self.empirical_ridge_point("float16"), 4),
        }


M1_MAX_ROOFLINE = M1MaxRooflineSpec()


@dataclass(frozen=True)
class WorkloadSpec:
    """Exact analytical FLOPs and minimum algorithmic memory traffic for a single operator."""

    op_id: str
    flops: float
    min_alg_bytes: float
    dtype: str
    formula_note: str

    def __post_init__(self) -> None:
        if not (math.isfinite(self.flops) and self.flops > 0.0):
            raise ValueError(f"{self.op_id}: invalid flops={self.flops}")
        if not (math.isfinite(self.min_alg_bytes) and self.min_alg_bytes > 0.0):
            raise ValueError(f"{self.op_id}: invalid min_alg_bytes={self.min_alg_bytes}")
        if self.dtype not in ("float32", "float16"):
            raise ValueError(f"{self.op_id}: unsupported dtype={self.dtype!r}")

    @property
    def arith_intensity(self) -> float:
        return self.flops / self.min_alg_bytes


def _norm_dtype(dtype: str | torch.dtype) -> str:
    if isinstance(dtype, torch.dtype):
        if dtype == torch.float16:
            return "float16"
        if dtype == torch.float32:
            return "float32"
        raise ValueError(f"Unsupported torch dtype for Roofline metrics: {dtype}")
    s = str(dtype).strip().lower().split(".")[-1]
    if s in ("fp16", "float16", "half"):
        return "float16"
    if s in ("fp32", "float32", "float"):
        return "float32"
    raise ValueError(f"Unsupported dtype name for Roofline metrics: {dtype!r}")


def _elem_bytes(dtype: str) -> int:
    return 2 if dtype == "float16" else 4


def _torch_dtype(dtype: str) -> torch.dtype:
    return torch.float16 if dtype == "float16" else torch.float32


def compute_roofline_metrics(
    workload: WorkloadSpec,
    latency_ms: float,
    spec: M1MaxRooflineSpec = M1_MAX_ROOFLINE,
) -> dict[str, Any]:
    """Compute achieved TFLOPS, GB/s, AI, regime, MFU%, MBU%, empirical SOL%, and theoretical SOL%."""
    if not (math.isfinite(latency_ms) and latency_ms > 0.0):
        raise ValueError(f"{workload.op_id}: latency_ms must be finite and > 0, got {latency_ms}")

    t_sec = float(latency_ms) * 1e-3
    achieved_tflops = workload.flops / t_sec / 1e12
    achieved_gbs = workload.min_alg_bytes / t_sec / 1e9
    ai = workload.arith_intensity

    emp_tf = spec.empirical_peak_tflops(workload.dtype)
    theo_tf = spec.theoretical_peak_tflops(workload.dtype)
    emp_bw = spec.empirical_stream_bw_gbs
    theo_bw = spec.theoretical_bw_gbs
    emp_ridge = spec.empirical_ridge_point(workload.dtype)

    regime = "compute-bound" if ai >= emp_ridge else "memory-bound"
    mfu_pct = 100.0 * achieved_tflops / theo_tf
    mbu_pct = 100.0 * achieved_gbs / theo_bw

    emp_sol_ms = max(workload.flops / (emp_tf * 1e12), workload.min_alg_bytes / (emp_bw * 1e9)) * 1e3
    theo_sol_ms = max(workload.flops / (theo_tf * 1e12), workload.min_alg_bytes / (theo_bw * 1e9)) * 1e3
    roofline_sol_pct = 100.0 * emp_sol_ms / float(latency_ms)
    theoretical_sol_pct = 100.0 * theo_sol_ms / float(latency_ms)

    # Unit & algebraic invariant assertions
    assert math.isclose(achieved_tflops / (achieved_gbs * 1e-3), ai, rel_tol=1e-9), "AI unit mismatch"
    assert math.isclose(theoretical_sol_pct, max(mfu_pct, mbu_pct), rel_tol=1e-9), "Theoretical SOL mismatch"
    assert roofline_sol_pct + 1e-9 >= theoretical_sol_pct, "Empirical SOL must be >= theoretical SOL"

    return {
        "dtype": workload.dtype,
        "flops": int(round(workload.flops)),
        "min_alg_bytes": int(round(workload.min_alg_bytes)),
        "achieved_tflops": round(achieved_tflops, 4),
        "achieved_gbs": round(achieved_gbs, 3),
        "arith_intensity": round(ai, 3),
        "regime": regime,
        "mfu_pct": round(mfu_pct, 2),
        "mbu_pct": round(mbu_pct, 2),
        "roofline_sol_pct": round(roofline_sol_pct, 2),
        "theoretical_sol_pct": round(theoretical_sol_pct, 2),
        "empirical_sol_ms": round(emp_sol_ms, 5),
        "theoretical_sol_ms": round(theo_sol_ms, 5),
        "formula_note": workload.formula_note,
    }


def _causal_pairs(lq: int, lkv: int) -> int:
    offset = lkv - lq
    return sum(min(lkv, max(0, i + offset + 1)) for i in range(lq))


def _load_cpu_inputs(op_id: str, seed: int, dtype: str) -> tuple[Any, ...]:
    from evals.heldout_llm_suite.definitions import get_op_spec

    spec = get_op_spec(op_id)
    return spec.make_inputs(seed, "cpu", _torch_dtype(dtype))


def heldout_workload(
    op_id: str,
    inputs: tuple[Any, ...] | None = None,
    *,
    seed: int = 42,
    dtype: str | torch.dtype = "float32",
) -> WorkloadSpec:
    """Compute exact analytical (flops, min_alg_bytes) for any of the 34 Held-Out LLM operators."""
    if inputs is None:
        dt = _norm_dtype(dtype)
        inputs = _load_cpu_inputs(op_id, seed, dt)
    else:
        dt = _norm_dtype(inputs[0].dtype if op_id != "12_mamba_ssu_decode" else inputs[1].dtype)
    eb = _elem_bytes(dt)

    if op_id == "01_mla_ragged_prefill_causal":
        q, k, v, qo_indptr, kv_indptr, _ = inputs
        tq, hq, dqk = q.shape
        tkv, _, dvo = v.shape
        qo_b = qo_indptr.detach().cpu().tolist()
        kv_b = kv_indptr.detach().cpu().tolist()
        bsz = len(qo_b) - 1
        pairs = sum(_causal_pairs(qo_b[i + 1] - qo_b[i], kv_b[i + 1] - kv_b[i]) for i in range(bsz))
        flops = 2.0 * hq * pairs * (dqk + dvo)
        min_bytes = (tq * hq * (dqk + dvo) + tkv * hq * (dqk + dvo)) * eb + 2 * (bsz + 1) * 4
        return WorkloadSpec(op_id, flops, float(min_bytes), dt, "2*Hq*causal_pairs*(Dqk+Dvo); bytes=(Q+K+V+O)*eb+indptr")

    if op_id == "02_mla_paged_decode_ps1":
        qn, qp, _, _, kv_indptr, kv_indices, _ = inputs
        bsz, hq, ckv_d = qn.shape
        kpe_d = qp.shape[-1]
        total_kv = int(kv_indices.numel())
        flops = 2.0 * hq * total_kv * (ckv_d + kpe_d + ckv_d)
        min_bytes = (bsz * hq * (2 * ckv_d + kpe_d) + total_kv * (ckv_d + kpe_d)) * eb + (bsz + 1 + total_kv) * 4
        return WorkloadSpec(op_id, flops, float(min_bytes), dt, "2*Hq*total_kv*(2*ckv+kpe); bytes=(Q+O+active_pages)*eb+idx")

    if op_id == "03_mla_paged_decode_ps64":
        qn, qp, ckv_cache, _, kv_indptr, kv_indices, kv_last, _ = inputs
        bsz, hq, ckv_d = qn.shape
        kpe_d = qp.shape[-1]
        ps = int(ckv_cache.shape[1])
        bounds = kv_indptr.detach().cpu().tolist()
        last_l = kv_last.detach().cpu().tolist()
        total_kv = sum((bounds[i + 1] - bounds[i] - 1) * ps + last_l[i] for i in range(bsz))
        flops = 2.0 * hq * total_kv * (ckv_d + kpe_d + ckv_d)
        min_bytes = (bsz * hq * (2 * ckv_d + kpe_d) + total_kv * (ckv_d + kpe_d)) * eb + (2 * bsz + 1 + kv_indices.numel()) * 4
        return WorkloadSpec(op_id, flops, float(min_bytes), dt, "2*Hq*total_kv*(2*ckv+kpe); bytes=(Q+O+valid_kv)*eb+idx")

    if op_id == "04_mla_paged_prefill_causal":
        qn, qp, ckv_cache, _, qo_indptr, kv_indptr, kv_indices, kv_last, _ = inputs
        tq, hq, ckv_d = qn.shape
        kpe_d = qp.shape[-1]
        ps = int(ckv_cache.shape[1])
        qo_b = qo_indptr.detach().cpu().tolist()
        kv_b = kv_indptr.detach().cpu().tolist()
        last_l = kv_last.detach().cpu().tolist()
        bsz = len(qo_b) - 1
        total_kv = 0
        pairs = 0
        for i in range(bsz):
            lq = qo_b[i + 1] - qo_b[i]
            lkv = (kv_b[i + 1] - kv_b[i] - 1) * ps + last_l[i]
            total_kv += lkv
            pairs += _causal_pairs(lq, lkv)
        flops = 2.0 * hq * pairs * (ckv_d + kpe_d + ckv_d)
        min_bytes = (tq * hq * (2 * ckv_d + kpe_d) + total_kv * (ckv_d + kpe_d)) * eb + (3 * bsz + 2 + kv_indices.numel()) * 4
        return WorkloadSpec(op_id, flops, float(min_bytes), dt, "2*Hq*causal_pairs*(2*ckv+kpe); bytes=(Q+O+valid_kv)*eb+idx")

    if op_id == "05_gdn_prefill_k_last":
        q, _, v, init_state, _, _, _, _, cu_seqlens, _ = inputs
        total_t, hqk, d = q.shape
        hv = v.shape[1]
        bsz = init_state.shape[0]
        flops = float(total_t) * hv * (7.0 * d * d + 3.0 * d)
        min_bytes = (total_t * (2 * hqk * d + 2 * hv * d + 2 * hv)) * eb + (2 * bsz * hv * d * d + 2 * hv + cu_seqlens.numel()) * 4
        return WorkloadSpec(op_id, flops, float(min_bytes), dt, "T*Hv*(7*D^2+3*D); bytes=(Q,K,V,O,a,b)*eb+(2*S_f32+params)")

    if op_id in ("06_gdn_decode_k_last", "07_gdn_mtp_k_last"):
        q, _, v, state, _, _, _, _, _ = inputs
        bsz, seq_len, hqk, d = q.shape
        hv = v.shape[2]
        flops = float(bsz * seq_len) * hv * (7.0 * d * d + 3.0 * d)
        min_bytes = (bsz * seq_len * (2 * hqk * d + 2 * hv * d + 2 * hv)) * eb + (2 * bsz * hv * d * d + 2 * hv) * 4
        return WorkloadSpec(op_id, flops, float(min_bytes), dt, "B*T*Hv*(7*D^2+3*D); bytes=(Q,K,V,O,a,b)*eb+(2*S_f32+params)")

    if op_id == "08_dsa_paged_sparse_attn":
        qn, qp, _, _, page_table, topk_indices, _ = inputs
        bsz, hq, ckv_d = qn.shape
        kpe_d = qp.shape[-1]
        active_k = int((topk_indices.detach().cpu() >= 0).sum().item())
        flops = 2.0 * hq * active_k * (ckv_d + kpe_d + ckv_d)
        min_bytes = (bsz * hq * (2 * ckv_d + kpe_d) + active_k * (ckv_d + kpe_d)) * eb + (page_table.numel() + topk_indices.numel()) * 4
        return WorkloadSpec(op_id, flops, float(min_bytes), dt, "2*Hq*active_topk*(2*ckv+kpe); bytes=(Q+O+sel_kv)*eb+tables")

    if op_id in ("09_gqa_ragged_prefill_d128", "10_gqa_ragged_prefill_d64"):
        q, k, _, cu_q, cu_k, _ = inputs
        tq, hq, d = q.shape
        tkv, hkv, _ = k.shape
        qb = cu_q.detach().cpu().tolist()
        kb = cu_k.detach().cpu().tolist()
        bsz = len(qb) - 1
        pairs = sum(_causal_pairs(qb[i + 1] - qb[i], kb[i + 1] - kb[i]) for i in range(bsz))
        flops = 4.0 * hq * pairs * d
        min_bytes = (2 * tq * hq * d + 2 * tkv * hkv * d) * eb + 2 * (bsz + 1) * 4
        return WorkloadSpec(op_id, flops, float(min_bytes), dt, "4*Hq*causal_pairs*D; bytes=(Q+O+K+V)*eb+indptr")

    if op_id == "11_gqa_paged_decode_ps16":
        q, kc, _, kv_indptr, kv_indices, kv_last, _ = inputs
        bsz, hq, d = q.shape
        ps, hkv = int(kc.shape[1]), int(kc.shape[2])
        bounds = kv_indptr.detach().cpu().tolist()
        last_l = kv_last.detach().cpu().tolist()
        total_kv = sum((bounds[i + 1] - bounds[i] - 1) * ps + last_l[i] for i in range(bsz))
        flops = 4.0 * hq * total_kv * d
        min_bytes = (2 * bsz * hq * d + 2 * total_kv * hkv * d) * eb + (2 * bsz + 1 + kv_indices.numel()) * 4
        return WorkloadSpec(op_id, flops, float(min_bytes), dt, "4*Hq*total_kv*D; bytes=(Q+O+valid_KV)*eb+idx")

    if op_id == "12_mamba_ssu_decode":
        state, x, _, _, b_ssm, _, _, _, _ = inputs
        bsz, h, p, n = state.shape
        g = b_ssm.shape[1]
        flops = float(bsz * h) * (5.0 * p * n + 6.0 * p)
        min_bytes = (3 * bsz * h * p + bsz * h + 2 * bsz * g * n) * eb + (2 * bsz * h * p * n + 3 * h) * 4
        return WorkloadSpec(op_id, flops, float(min_bytes), dt, "B*H*(5*P*N+6*P); bytes=(x,z,o,dt,B,C)*eb+(2*S_f32+params)")

    if op_id == "13_fused_add_rmsnorm":
        x, _, _, _ = inputs
        m, d = x.shape
        flops = 5.0 * m * d
        min_bytes = (4 * m * d + d) * eb
        return WorkloadSpec(op_id, flops, float(min_bytes), dt, "5*M*D; bytes=(x+res+w+out+res_out)*eb")

    if op_id == "14_partial_rope_neox":
        q, k, cos_c, _, _ = inputs
        ntok, hq, d = q.shape
        hkv = k.shape[1]
        half = cos_c.shape[-1]
        rot = 2 * half
        flops = 3.0 * rot * ntok * (hq + hkv)
        min_bytes = (2 * ntok * (hq + hkv) * d) * eb + (ntok + 2 * ntok * half) * 4
        return WorkloadSpec(op_id, flops, float(min_bytes), dt, "3*rot*N*(Hq+Hkv); bytes=2*(Q+K)*eb+(pos+cos/sin)*4")

    if op_id == "15_fused_linear_cross_entropy":
        hidden, weight, _, _ = inputs
        bt, h = hidden.shape
        v = weight.shape[0]
        flops = 2.0 * bt * v * h + 4.0 * bt * v
        min_bytes = (bt * h + v * h) * eb + (bt + 1) * 4
        assert min_bytes < (bt * h + v * h + 2 * bt * v) * eb, "15 min_alg_bytes must exclude [BT, V] logits"
        return WorkloadSpec(op_id, flops, float(min_bytes), dt, "2*BT*V*H+4*BT*V; min_bytes=(H+W)*eb+tgt (NO [BT,V] mat)")

    if op_id == "16_fused_linear_jsd":
        sh, sw, _, _, _, _, _ = inputs
        bt, h = sh.shape
        v = sw.shape[0]
        flops = 4.0 * bt * v * h + 16.0 * bt * v
        min_bytes = 2 * (bt * h + v * h) * eb + (bt + 1) * 4
        assert min_bytes < (2 * (bt * h + v * h) + 4 * bt * v) * eb, "16 min_alg_bytes must exclude [BT, V] logits"
        return WorkloadSpec(op_id, flops, float(min_bytes), dt, "4*BT*V*H+16*BT*V; min_bytes=2*(H+W)*eb+lbl (NO [BT,V] mat)")

    if op_id == "17_fused_linear_kl_div":
        sh, sw, _, _, _, _, _ = inputs
        bt, h = sh.shape
        v = sw.shape[0]
        flops = 4.0 * bt * v * h + 10.0 * bt * v
        min_bytes = 2 * (bt * h + v * h) * eb + (bt + 1) * 4
        assert min_bytes < (2 * (bt * h + v * h) + 4 * bt * v) * eb, "17 min_alg_bytes must exclude [BT, V] logits"
        return WorkloadSpec(op_id, flops, float(min_bytes), dt, "4*BT*V*H+10*BT*V; min_bytes=2*(H+W)*eb+lbl (NO [BT,V] mat)")

    if op_id == "18_grpo_loss":
        plogits = inputs[0]
        bsz, t, v = plogits.shape
        ntok = bsz * t
        flops = float(ntok) * (4.0 * v + 16.0)
        min_bytes = ntok * v * eb + (4 * ntok + bsz + 1) * 4
        return WorkloadSpec(op_id, flops, float(min_bytes), dt, "B*T*(4*V+16); bytes=logits*eb+(ids,old,ref,mask,adv,loss)*4")

    if op_id == "19_dpo_loss":
        cw = inputs[0]
        bsz, t, v = cw.shape
        flops = 2.0 * bsz * t * (4.0 * v + 4.0) + 8.0 * bsz
        min_bytes = 2 * bsz * t * v * eb + (4 * bsz * t + 2 * bsz + 1) * 4
        return WorkloadSpec(op_id, flops, float(min_bytes), dt, "2*B*T*(4*V+4)+8*B; bytes=2*logits*eb+meta")

    if op_id in ("20_orpo_loss", "21_cpo_loss", "22_simpo_loss"):
        cw = inputs[0]
        bsz, t, v = cw.shape
        tail = 16.0 if op_id == "20_orpo_loss" else 10.0
        flops = 2.0 * bsz * t * (4.0 * v + 4.0) + tail * bsz
        min_bytes = 2 * bsz * t * v * eb + (4 * bsz * t + 1) * 4
        return WorkloadSpec(op_id, flops, float(min_bytes), dt, f"2*B*T*(4*V+4)+{int(tail)}*B; bytes=2*logits*eb+meta")

    if op_id == "23_kto_loss":
        plogits = inputs[0]
        bsz, t, v = plogits.shape
        flops = float(bsz * t) * (4.0 * v + 4.0) + 10.0 * bsz
        min_bytes = bsz * t * v * eb + (2 * bsz * t + 2 * bsz + 1) * 4
        return WorkloadSpec(op_id, flops, float(min_bytes), dt, "B*T*(4*V+4)+10*B; bytes=logits*eb+meta")

    if op_id == "24_cross_entropy_zloss_smooth":
        logits = inputs[0]
        bt, v = logits.shape
        flops = 8.0 * bt * v
        min_bytes = bt * v * eb + (bt + 1) * 4
        return WorkloadSpec(op_id, flops, float(min_bytes), dt, "8*BT*V (softcap+LSE+smooth+zloss); bytes=logits*eb+tgt")

    if op_id == "25_jsd_loss":
        lq = inputs[0]
        bt, v = lq.shape
        flops = 12.0 * bt * v
        min_bytes = 2 * bt * v * eb + (bt + 1) * 4
        return WorkloadSpec(op_id, flops, float(min_bytes), dt, "12*BT*V; bytes=(log_q+log_p)*eb+lbl")

    if op_id == "26_kl_div_loss":
        lq = inputs[0]
        bt, v = lq.shape
        flops = 4.0 * bt * v
        min_bytes = 2 * bt * v * eb + (bt + 1) * 4
        return WorkloadSpec(op_id, flops, float(min_bytes), dt, "4*BT*V; bytes=(log_q+log_p)*eb+lbl")

    if op_id == "27_tvd_loss":
        p = inputs[0]
        bt, v = p.shape
        flops = 3.0 * bt * v
        min_bytes = 2 * bt * v * eb + (bt + 1) * 4
        return WorkloadSpec(op_id, flops, float(min_bytes), dt, "3*BT*V; bytes=(p+q)*eb+lbl")

    if op_id == "28_sparsemax":
        x = inputs[0]
        m, d = x.shape
        flops = float(m) * (d * math.log2(float(d)) + 5.0 * d)
        min_bytes = 2 * m * d * eb
        return WorkloadSpec(op_id, flops, float(min_bytes), dt, "M*(D*log2(D)+5*D); bytes=2*M*D*eb")

    if op_id == "29_qwen2vl_mrope_3d":
        q, k, _, _ = inputs
        bsz, seq_len, hq, d = q.shape
        hkv = k.shape[2]
        flops = 3.0 * bsz * seq_len * (hq + hkv) * d
        min_bytes = 2 * bsz * seq_len * (hq + hkv) * d * eb + 2 * bsz * seq_len * d * 4
        return WorkloadSpec(op_id, flops, float(min_bytes), dt, "3*B*L*(Hq+Hkv)*D; bytes=2*(Q+K)*eb+2*B*L*D*4")

    if op_id == "30_llama4_rope":
        q, k, fc, _ = inputs
        bsz, seq_len, hq, d = q.shape
        hkv = k.shape[2]
        half = fc.shape[-1]
        flops = 3.0 * bsz * seq_len * (hq + hkv) * d
        min_bytes = 2 * bsz * seq_len * (hq + hkv) * d * eb + 2 * bsz * seq_len * half * 4
        return WorkloadSpec(op_id, flops, float(min_bytes), dt, "3*B*L*(Hq+Hkv)*D; bytes=2*(Q+K)*eb+2*B*L*(D/2)*4")

    if op_id == "31_dynamic_tanh_dyt":
        x = inputs[0]
        bsz, seq_len, d = x.shape
        flops = 4.0 * bsz * seq_len * d
        min_bytes = (2 * bsz * seq_len * d + 2 * d + 1) * eb
        return WorkloadSpec(op_id, flops, float(min_bytes), dt, "4*B*L*D; bytes=(2*B*L*D+2*D+1)*eb")

    if op_id == "32_modulated_rmsnorm":
        x = inputs[0]
        bsz, seq_len, d = x.shape
        flops = 7.0 * bsz * seq_len * d
        min_bytes = (2 * bsz * seq_len * d + d + 2 * bsz * d) * eb
        return WorkloadSpec(op_id, flops, float(min_bytes), dt, "7*B*L*D; bytes=(2*B*L*D+D+2*B*D)*eb")

    if op_id == "33_geglu":
        a = inputs[0]
        numel = a.numel()
        flops = 10.0 * numel
        min_bytes = 3 * numel * eb
        return WorkloadSpec(op_id, flops, float(min_bytes), dt, "10*numel; bytes=3*numel*eb")

    if op_id == "34_multi_token_attention":
        scores, cw, _ = inputs
        bsz, heads, lq, lk = scores.shape
        kq, kk = cw.shape[2], cw.shape[3]
        causal_pairs = _causal_pairs(lq, lk)
        flops = float(bsz * heads * causal_pairs) * (2.0 * kq * kk + 5.0)
        min_bytes = (2 * bsz * heads * lq * lk + heads * kq * kk + heads) * eb
        return WorkloadSpec(op_id, flops, float(min_bytes), dt, "B*H*causal*(2*Kq*Kk+5); bytes=(2*B*H*L^2+W+B)*eb")

    raise KeyError(f"Unknown held-out op_id {op_id!r}")


def attach_heldout_roofline(
    op_id: str,
    bench_dict: dict[str, Any],
    *,
    inputs: tuple[Any, ...] | None = None,
    seed: int = 42,
    dtype: str | torch.dtype = "float32",
) -> dict[str, Any]:
    """Attach Roofline/MFU/MBU/SOL metrics for Tenon and all baselines onto a held-out bench dict."""
    wl = heldout_workload(op_id, inputs=inputs, seed=seed, dtype=dtype)
    out = dict(bench_dict)
    out["workload"] = {
        "dtype": wl.dtype,
        "flops": int(round(wl.flops)),
        "min_alg_bytes": int(round(wl.min_alg_bytes)),
        "arith_intensity": round(wl.arith_intensity, 3),
        "regime": "compute-bound" if wl.arith_intensity >= M1_MAX_ROOFLINE.empirical_ridge_point(wl.dtype) else "memory-bound",
        "formula_note": wl.formula_note,
    }
    tenon_rf = compute_roofline_metrics(wl, float(out["tenon_ms"]))
    out["roofline"] = {
        "tenon": tenon_rf,
        "pytorch_eager": compute_roofline_metrics(wl, float(out["pytorch_eager_ms"])),
        "mlx": compute_roofline_metrics(wl, float(out["mlx_ms"])),
    }
    if out.get("torch_compile_ms") is not None:
        out["roofline"]["torch_compile"] = compute_roofline_metrics(wl, float(out["torch_compile_ms"]))
    # Mirror key Tenon metrics at top-level of bench_dict for flat table access
    for k in (
        "achieved_tflops",
        "achieved_gbs",
        "arith_intensity",
        "regime",
        "mfu_pct",
        "mbu_pct",
        "roofline_sol_pct",
        "theoretical_sol_pct",
    ):
        out[k] = tenon_rf[k]
    return out


def enrich_heldout_receipt(payload: dict[str, Any]) -> dict[str, Any]:
    """Offline CPU enrichment of an existing held-out benchmark JSON receipt with Roofline/MFU/MBU/SOL."""
    seeds = payload.get("seeds") or [42]
    seed0 = int(seeds[0])
    dtypes = payload.get("dtypes") or ["float32"]
    dt0 = _norm_dtype(dtypes[0])
    enriched = dict(payload)
    enriched["roofline_spec"] = M1_MAX_ROOFLINE.as_dict()
    new_ops = []
    for row in payload.get("operators", []):
        item = dict(row)
        if item.get("passed") and "bench" in item:
            item["bench"] = attach_heldout_roofline(item["op_id"], item["bench"], seed=seed0, dtype=dt0)
        new_ops.append(item)
    enriched["operators"] = new_ops
    return enriched
