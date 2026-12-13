"""Compare scheduling options on the same tiled BF16 GEMM and epilogue source."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401

PLATFORM_ROOT = Path(__file__).resolve().parents[1]
for sub in ("dsl", "evals", "runtime", "verification"):
    p = str(PLATFORM_ROOT / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

from ascend950triton import driver as rt
from ascend950_honeycomb_check import check_compiled_kernel
from ascend950triton.driver import TorchComputeGuard
from common import RUN_DIR, SKU_BF16_PEAK_TF, assert_950dt_device, bench_interleaved_do_bench
from kernels import gemm as k_gemm

GELU_LADDER: list[tuple[str, str, dict[str, Any]]] = [
    (
        "S0_base_128x256_simt_1l0c_1ub_l1x2_noswiz",
        "128x256x64, SimtVF(128t), 1xL0C, unit_flag=OFF, 1xUB, unhoisted bias, L1x2, no L2 swizzle",
        {
            "disable_bm_promote": True, "forced_l1_stages": 2, "force_single_l0c": True,
            "disable_unit_flag": True, "force_single_ub": True, "epilogue_simt": True,
            "disable_bias_hoist": True, "disable_l2_swizzle": True,
        },
    ),
    (
        "S1_plus_l2_swizzle",
        "+ 2D M-group L2 cache swizzle (eliminates row-major L2 thrashing)",
        {
            "disable_bm_promote": True, "forced_l1_stages": 2, "force_single_l0c": True,
            "disable_unit_flag": True, "force_single_ub": True, "epilogue_simt": True,
            "disable_bias_hoist": True, "disable_l2_swizzle": False,
        },
    ),
    (
        "S2_plus_l1x8_ring",
        "+ Deep 8-stage L1 prefetch ring (512 KiB SRAM, hides HBM/L2 latency)",
        {
            "disable_bm_promote": True, "forced_l1_stages": 0, "force_single_l0c": True,
            "disable_unit_flag": True, "force_single_ub": True, "epilogue_simt": True,
            "disable_bias_hoist": True, "disable_l2_swizzle": False,
        },
    ),
    (
        "S3_plus_simdvf_bias_hoist",
        "+ 64-lane SimdVF (PK_B32) epilogue + UB bias hoisting (removes scalar SIMT & 16x bias reload)",
        {
            "disable_bm_promote": True, "forced_l1_stages": 0, "force_single_l0c": True,
            "disable_unit_flag": True, "force_single_ub": True, "epilogue_simt": False,
            "disable_bias_hoist": False, "disable_l2_swizzle": False,
        },
    ),
    (
        "S4_plus_l0c_db_unit_flag_ub_db",
        "+ Cross-tile 2xL0C + unit_flag(ENABLE_UPDATE) + 2xUB double-buffering (128x256 peak)",
        {
            "disable_bm_promote": True, "forced_l1_stages": 0, "force_single_l0c": False,
            "disable_unit_flag": False, "force_single_ub": False, "epilogue_simt": False,
            "disable_bias_hoist": False, "disable_l2_swizzle": False,
        },
    ),
    (
        "S5_full_phylon_auto_bm256",
        "+ Compiler auto BM=128->256 promotion & contiguous core chunking (Full Tenon default)",
        {},
    ),
]

GELU_LEAVE_ONE_OUT_S5: list[tuple[str, str, dict[str, Any]]] = [
    ("LOO_no_l2_swizzle", "Full Tenon minus 2D L2 swizzle & contiguous core chunking", {"disable_l2_swizzle": True}),
    ("LOO_l1x2_only", "Full Tenon minus deep L1 ring (clamped to L1x2)", {"forced_l1_stages": 2}),
    ("LOO_epilogue_simt", "Full Tenon minus 64-lane SimdVF (reverted to 128-thread SimtVF)", {"epilogue_simt": True}),
    ("LOO_no_unit_flag", "Full Tenon minus hardware unit_flag(ENABLE_UPDATE)", {"disable_unit_flag": True}),
    ("LOO_no_bias_hoist", "Full Tenon minus UB bias hoisting (reload bias every tile)", {"disable_bias_hoist": True}),
    ("LOO_no_bm256_promote", "Full Tenon minus automatic BM=128->256 promotion", {"disable_bm_promote": True}),
]

RELU_LADDER: list[tuple[str, str, dict[str, Any]]] = [
    (
        "R0_mix_ub_simdvf_relu",
        "SinglePassMix (L0C -> UB -> 64-lane SimdVF ReLU -> GM, disable Fixpipe promotion)",
        {"disable_fixpipe_relu": True},
    ),
    (
        "R1_fixpipe_relu_purecube",
        "Full Tenon automatic Fixpipe ReLU promotion (PureCube asc_relu_pre_mode::NORMAL, zero AIV)",
        {},
    ),
]


def _inspect_asc_features(asc: str) -> dict[str, Any]:
    return {
        "asc_lines": len(asc.splitlines()),
        "has_simt_vf": "__simt_vf__" in asc,
        "has_simd_vf": "__simd_vf__" in asc,
        "has_unit_flag_update": "asc_unit_flag_mode::ENABLE_UPDATE" in asc,
        "has_fixpipe_relu": "asc_relu_pre_mode::NORMAL" in asc,
        "is_pure_cube": "__cube__" in asc and "__mix__" not in asc,
    }


def _run_stage(
    stage_id: str,
    desc: str,
    opts: dict[str, Any],
    *,
    M: int,
    N: int,
    K: int,
    has_bias: bool,
    epi: str,
    peak_tf: float,
    dev: torch.device,
) -> dict[str, Any]:
    flops = 2.0 * M * N * K
    bm, bn, bk = 128, 256, 64
    grid = ((M + bm - 1) // bm, (N + bn - 1) // bn)

    # 3-seed numerical parity + compile + Honeycomb audit
    worst_abs = 0.0
    compiled_ck = None
    for seed in (42, 123, 999):
        torch.manual_seed(seed)
        A = torch.randn((M, K), device=dev, dtype=torch.bfloat16) * 0.05
        B = torch.randn((K, N), device=dev, dtype=torch.bfloat16) * 0.05
        bias = (torch.randn((N,), device=dev, dtype=torch.bfloat16) * 0.05) if has_bias else torch.empty((N,), device=dev, dtype=torch.bfloat16)
        C = torch.empty((M, N), device=dev, dtype=torch.bfloat16)

        ref = torch.matmul(A, B)
        if has_bias:
            ref = ref + bias
        ref = F.gelu(ref) if epi == "gelu" else F.relu(ref)

        if compiled_ck is None:
            compiled_ck = k_gemm.gemm_epilogue_kernel.compile(
                A, B, bias, C, M, N, K,
                A.stride(0), A.stride(1), B.stride(0), B.stride(1), C.stride(0), C.stride(1),
                compiler_options=(opts if opts else None),
                BM=bm, BN=bn, BK=bk,
                HAS_BIAS=has_bias, ACT_GELU=(epi == "gelu"), ACT_RELU=(epi == "relu"),
            )
            hc = check_compiled_kernel(compiled_ck)
            if not hc.ok:
                raise RuntimeError(f"{stage_id}: Honeycomb FAILED: {hc.violations}")

        rt.reset_dispatch_count()
        with torch.no_grad():
            guard = TorchComputeGuard(strict=True)
            with guard:
                compiled_ck.launch(
                    grid, A, B, bias, C, M, N, K,
                    A.stride(0), A.stride(1), B.stride(0), B.stride(1), C.stride(0), C.stride(1),
                )
            torch.npu.synchronize()
            if rt.dispatch_count() <= 0:
                raise RuntimeError(f"{stage_id}: zero ACL dispatch")
        err = float((C.float() - ref.float()).abs().max().item())
        worst_abs = max(worst_abs, err)
        if not math.isfinite(err) or err > 0.08:
            raise RuntimeError(f"{stage_id} seed={seed}: parity FAILED max_abs_err={err}")

    # Live interleaved timing (both warm L2 and cold L2)
    torch.manual_seed(42)
    A = torch.randn((M, K), device=dev, dtype=torch.bfloat16) * 0.05
    B = torch.randn((K, N), device=dev, dtype=torch.bfloat16) * 0.05
    bias = (torch.randn((N,), device=dev, dtype=torch.bfloat16) * 0.05) if has_bias else torch.empty((N,), device=dev, dtype=torch.bfloat16)

    def ref_fn():
        y = torch.matmul(A, B)
        if has_bias:
            y = y + bias
        return F.gelu(y) if epi == "gelu" else F.relu(y)

    def cand_fn():
        c = torch.empty((M, N), device=dev, dtype=torch.bfloat16)
        compiled_ck.launch(
            grid, A, B, bias, c, M, N, K,
            A.stride(0), A.stride(1), B.stride(0), B.stride(1), c.stride(0), c.stride(1),
        )
        return c

    t_warm = bench_interleaved_do_bench(ref_fn, cand_fn, warmup=15, iters=50, flush_l2=False)
    t_cold = bench_interleaved_do_bench(ref_fn, cand_fn, warmup=15, iters=50, flush_l2=True)
    p_warm_tf = flops / (t_warm["cand_median_ms"] * 1e9)
    r_warm_tf = flops / (t_warm["ref_median_ms"] * 1e9)
    p_cold_tf = flops / (t_cold["cand_median_ms"] * 1e9)
    r_cold_tf = flops / (t_cold["ref_median_ms"] * 1e9)

    meta = dict(compiled_ck.compile_output.metadata)
    feats = _inspect_asc_features(compiled_ck.asc_source)
    row = {
        "stage_id": stage_id,
        "description": desc,
        "compiler_options": opts,
        "parity_3seed_max_abs_err": round(worst_abs, 6),
        "honeycomb_ok": True,
        "asc_features": feats,
        "metadata": {
            "skeleton": meta.get("skeleton"),
            "vector_mode": meta.get("vector_mode"),
            "l1_stages": meta.get("l1_stages"),
            "l0c_stages": meta.get("l0c_stages"),
            "ub_bytes": meta.get("ub_bytes"),
            "dyn_ubuf_size": meta.get("dyn_ubuf_size"),
        },
        "warm_l2": {
            "phylon_ms": t_warm["cand_median_ms"],
            "phylon_tflops": round(p_warm_tf, 2),
            "pct_sku_peak": round(100.0 * p_warm_tf / peak_tf, 2),
            "torch_unfused_ms": t_warm["ref_median_ms"],
            "torch_unfused_tflops": round(r_warm_tf, 2),
            "speedup_vs_torch": t_warm["speedup"],
        },
        "cold_l2": {
            "phylon_ms": t_cold["cand_median_ms"],
            "phylon_tflops": round(p_cold_tf, 2),
            "pct_sku_peak": round(100.0 * p_cold_tf / peak_tf, 2),
            "torch_unfused_ms": t_cold["ref_median_ms"],
            "torch_unfused_tflops": round(r_cold_tf, 2),
            "speedup_vs_torch": t_cold["speedup"],
        },
    }
    print(
        f"  {stage_id:30s} | err={worst_abs:.4f} | warm={p_warm_tf:6.2f} TF ({100*p_warm_tf/peak_tf:5.1f}% peak, torch={r_warm_tf:6.2f}) "
        f"| cold={p_cold_tf:6.2f} TF ({100*p_cold_tf/peak_tf:5.1f}% peak, torch={r_cold_tf:6.2f})",
        flush=True,
    )
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RUN_DIR / "case_study_gemm_epilogue_950dt.json")
    out_path = parser.parse_args().output
    hw = assert_950dt_device()
    peak_tf = SKU_BF16_PEAK_TF
    dev = torch.device("npu:0")
    M = N = K = 4096

    print(f"=== Case Study A: 4096^3 BF16 GEMM + Bias + GELU (nominal BF16 peak={peak_tf:.2f} TF) ===", flush=True)
    gelu_rows = [
        _run_stage(sid, desc, opts, M=M, N=N, K=K, has_bias=True, epi="gelu", peak_tf=peak_tf, dev=dev)
        for sid, desc, opts in GELU_LADDER
    ]

    print("=== Case Study A2: Leave-One-Out from Full Tenon (4096^3 BF16 + Bias + GELU) ===", flush=True)
    loo_rows = [
        _run_stage(sid, desc, opts, M=M, N=N, K=K, has_bias=True, epi="gelu", peak_tf=peak_tf, dev=dev)
        for sid, desc, opts in GELU_LEAVE_ONE_OUT_S5
    ]

    print(f"=== Case Study B: 4096^3 BF16 GEMM + ReLU (nominal BF16 peak={peak_tf:.2f} TF) ===", flush=True)
    relu_rows = [
        _run_stage(sid, desc, opts, M=M, N=N, K=K, has_bias=False, epi="relu", peak_tf=peak_tf, dev=dev)
        for sid, desc, opts in RELU_LADDER
    ]

    report = {
        "schema_version": 1,
        "target": "ascend_950dt",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware": hw,
        "sku_bf16_peak_tflops": peak_tf,
        "shape": [M, N, K],
        "bias_gelu_ablation": gelu_rows,
        "bias_gelu_leave_one_out": loo_rows,
        "relu_fixpipe_ablation": relu_rows,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote Case Study receipt -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
