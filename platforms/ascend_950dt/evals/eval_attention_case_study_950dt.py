"""Compare schedule choices for BF16 causal attention on one Ascend 950DT."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401

EVAL_DIR = Path(__file__).resolve().parent
PLATFORM_ROOT = EVAL_DIR.parent
for sub in ("dsl", "evals", "runtime", "verification"):
    p = str(PLATFORM_ROOT / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

from common import L2_FLUSH_BYTES, RUN_DIR, SKU_BF16_PEAK_TF, assert_950dt_device, bench_do_bench
from ascend950triton import driver as rt
from ascend950triton.driver import TorchComputeGuard
from ascend950_honeycomb_check import check_compiled_kernel
from kernels import flash_attention as k_fa


def _tf(flops: float, ms: float) -> float:
    return round(flops / (ms * 1e-3) / 1e12, 2) if ms > 0 else 0.0


def _pct(tf: float) -> float:
    return round(100.0 * tf / SKU_BF16_PEAK_TF, 2)


def _run_fa2_stage(stage_id, desc, opts, *, dev, B, H, S, D, flops):
    scale = 1.0 / math.sqrt(D)
    bm, bn = 64, 64
    grid = ((S + bm - 1) // bm, B * H)
    worst_abs = 0.0
    compiled_ck = None
    for seed in (42, 123, 999):
        torch.manual_seed(seed)
        q = torch.randn((B, H, S, D), device=dev, dtype=torch.bfloat16) * 0.25
        k = torch.randn((B, H, S, D), device=dev, dtype=torch.bfloat16) * 0.25
        v = torch.randn((B, H, S, D), device=dev, dtype=torch.bfloat16) * 0.25
        out = torch.empty_like(q)
        ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        if compiled_ck is None:
            compiled_ck = k_fa.flash_attention_prefill_kernel.compile(
                q, k, v, out, S, H,
                q.stride(0), q.stride(1), q.stride(2),
                k.stride(0), k.stride(1), k.stride(2),
                scale,
                compiler_options=(opts if opts else None),
                BM=bm, BN=bn, HEAD_DIM=D, GQA_GROUP=1, IS_CAUSAL=True,
            )
            hc = check_compiled_kernel(compiled_ck)
            if not hc.ok:
                raise RuntimeError(f"{stage_id}: Honeycomb FAILED: {hc.violations}")
        rt.reset_dispatch_count()
        with torch.no_grad():
            guard = TorchComputeGuard(strict=True)
            with guard:
                compiled_ck.launch(
                    grid, q, k, v, out, S, H,
                    q.stride(0), q.stride(1), q.stride(2),
                    k.stride(0), k.stride(1), k.stride(2), scale,
                )
            torch.npu.synchronize()
            if rt.dispatch_count() <= 0:
                raise RuntimeError(f"{stage_id}: zero ACL dispatch")
        err = float((out.float() - ref.float()).abs().max().item())
        worst_abs = max(worst_abs, err)
        if not math.isfinite(err) or err > 0.04:
            raise RuntimeError(f"{stage_id} seed={seed}: parity FAILED err={err}")

    torch.manual_seed(42)
    q = torch.randn((B, H, S, D), device=dev, dtype=torch.bfloat16) * 0.25
    k = torch.randn((B, H, S, D), device=dev, dtype=torch.bfloat16) * 0.25
    v = torch.randn((B, H, S, D), device=dev, dtype=torch.bfloat16) * 0.25
    out = torch.empty_like(q)

    def _run():
        compiled_ck.launch(
            grid, q, k, v, out, S, H,
            q.stride(0), q.stride(1), q.stride(2),
            k.stride(0), k.stride(1), k.stride(2), scale,
        )
        return out

    with torch.no_grad():
        tw = bench_do_bench(_run, warmup=15, iters=50, flush_l2=False)
        tc = bench_do_bench(_run, warmup=15, iters=50, flush_l2=True)
    wtf, ctf = _tf(flops, tw["median_ms"]), _tf(flops, tc["median_ms"])
    print(f"  [PASS] {stage_id:38s} | err={worst_abs:.5f} | warm={wtf:6.2f} TF ({_pct(wtf):5.1f}%) | cold={ctf:6.2f} TF ({_pct(ctf):5.1f}%)", flush=True)
    return {
        "stage_id": stage_id, "description": desc, "compiler_options": opts,
        "parity_3seed_max_abs_err": round(worst_abs, 6), "honeycomb_ok": True,
        "warm": {**tw, "tflops": wtf, "pct_sku_peak": _pct(wtf)},
        "cold": {**tc, "tflops": ctf, "pct_sku_peak": _pct(ctf)},
    }



def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RUN_DIR / "case_study_attention_950dt.json")
    out_path = parser.parse_args().output
    hw = assert_950dt_device()
    dev = torch.device("npu:0")
    fa2_ladder = []
    B1, H1, S1, D1 = 2, 16, 8192, 128
    flops_fa2 = 4.0 * B1 * H1 * S1 * S1 * D1 * 0.5
    for sid, desc, opts in [
        ("F1_fixpipe_ring_depth1_serial", "1:2 Fixpipe Ring + NZ(16), serialized Depth-1, sync L1, unit_flag=OFF, generic mask",
         {"attn_depth1_serial": True, "attn_disable_unit_flag": True, "attn_disable_l1_prefetch": True, "attn_disable_fast_score_mod": True}),
        ("F2_plus_async_l1_prefetch", "+ Async double-buffered L1 Q/K/V prefetch",
         {"attn_depth1_serial": True, "attn_disable_unit_flag": True, "attn_disable_l1_prefetch": False, "attn_disable_fast_score_mod": True}),
        ("F3_plus_unit_flag_and_fast_diag", "+ Hardware unit_flag(ENABLE_UPDATE) + branchless diagonal SimdVF",
         {"attn_depth1_serial": True, "attn_disable_unit_flag": False, "attn_disable_l1_prefetch": False, "attn_disable_fast_score_mod": False}),
        ("F4_full_phylon_depth2_ring", "+ Depth-2 QK^T(k+3) || PV(k) ring overlap & 2x L0C_O (Full Tenon default)", {}),
    ]:
        fa2_ladder.append(_run_fa2_stage(sid, desc, opts, dev=dev, B=B1, H=H1, S=S1, D=D1, flops=flops_fa2))

    report = {
        "schema_version": 1,
        "target": "ascend_950dt",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware": hw,
        "sku_bf16_peak_tflops": SKU_BF16_PEAK_TF,
        "protocol": {"cold_l2_flush_bytes": L2_FLUSH_BYTES, "parity_seeds": [42, 123, 999]},
        "c1_fa2_s8192": {
            "shape": {"B": B1, "H": H1, "S": S1, "D": D1, "causal": True, "dtype": "bf16"},
            "phylon_ablation_ladder": fa2_ladder,
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote attention results to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
