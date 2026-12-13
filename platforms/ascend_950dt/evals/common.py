"""Target checks and event timing for the two standalone Ascend examples."""

from __future__ import annotations

import os
import statistics
from pathlib import Path
from typing import Any, Callable

import torch
import torch_npu

RUN_DIR = Path("runs") / "ascend_950dt"
SKU_BF16_PEAK_TF = 432.54

# 264 MiB flush buffer (> 2x 128 MiB L2 cache on Ascend950DT_9582)
L2_FLUSH_BYTES = 264 * 1024 * 1024
_FLUSH_BUF_CACHE: dict[int, torch.Tensor] = {}


def assert_950dt_device() -> dict[str, Any]:
    """Assert execution on Ascend950DT silicon and return hardware properties."""
    if not torch.npu.is_available():
        raise RuntimeError("torch.npu is not available")
    torch.npu.set_device(0)
    name = torch.npu.get_device_name(0)
    if "Ascend950DT" not in name:
        raise RuntimeError(f"Expected Ascend950DT device on npu:0, got {name!r}")
    props = torch.npu.get_device_properties(0)
    return {
        "device_name": name,
        "cube_core_num": int(getattr(props, "cube_core_num", 32)),
        "vector_core_num": int(getattr(props, "vector_core_num", 64)),
        "l2_bytes": int(getattr(props, "L2_cache_size", 128 * 1024 * 1024)),
        "total_memory_bytes": int(getattr(props, "total_memory", 0)),
        "ascend_rt_visible_devices": os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "unset"),
        "torch_version": str(torch.__version__),
        "torch_npu_version": str(torch_npu.__version__),
    }


def get_l2_flush_buf(flush_l2: bool) -> torch.Tensor | None:
    if not flush_l2:
        return None
    dev_idx = torch.npu.current_device()
    buf = _FLUSH_BUF_CACHE.get(dev_idx)
    if buf is None:
        buf = torch.empty((L2_FLUSH_BYTES // 4,), dtype=torch.int32, device=f"npu:{dev_idx}")
        _FLUSH_BUF_CACHE[dev_idx] = buf
    return buf


def _summarize_times(times: list[float]) -> dict[str, float]:
    s = sorted(times)
    med = statistics.median(times)
    p10 = s[max(0, int(0.10 * len(s)))]
    p90 = s[min(len(s) - 1, int(0.90 * len(s)))]
    return {
        "median_ms": round(med, 5),
        "min_ms": round(s[0], 5),
        "p10_ms": round(p10, 5),
        "p90_ms": round(p90, 5),
        "spread_pct": round(100.0 * (p90 - p10) / med, 3) if med > 0 else 0.0,
        "n_iters": len(times),
    }


def bench_do_bench(
    fn: Callable[[], Any],
    *,
    warmup: int = 15,
    iters: int = 50,
    flush_l2: bool = False,
) -> dict[str, float]:
    """Stream-pipelined NPU-event timing (no per-iter host sync bubble)."""
    flush_buf = get_l2_flush_buf(flush_l2)
    for _ in range(warmup):
        if flush_buf is not None:
            flush_buf.zero_()
        fn()
    torch.npu.synchronize()

    starts = [torch.npu.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.npu.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        if flush_buf is not None:
            flush_buf.zero_()
        starts[i].record()
        fn()
        ends[i].record()
    torch.npu.synchronize()
    times = [float(s.elapsed_time(e)) for s, e in zip(starts, ends)]
    return _summarize_times(times)


def bench_interleaved_do_bench(
    fn_ref: Callable[[], Any],
    fn_cand: Callable[[], Any],
    *,
    warmup: int = 15,
    iters: int = 50,
    flush_l2: bool = False,
) -> dict[str, Any]:
    """Interleaved stream-pipelined A/B NPU-event timing with optional >= 256 MiB L2 flush."""
    flush_buf = get_l2_flush_buf(flush_l2)
    for _ in range(warmup):
        if flush_buf is not None:
            flush_buf.zero_()
        fn_ref()
        if flush_buf is not None:
            flush_buf.zero_()
        fn_cand()
    torch.npu.synchronize()

    r_starts = [torch.npu.Event(enable_timing=True) for _ in range(iters)]
    r_ends = [torch.npu.Event(enable_timing=True) for _ in range(iters)]
    c_starts = [torch.npu.Event(enable_timing=True) for _ in range(iters)]
    c_ends = [torch.npu.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        if i % 2 == 0:
            if flush_buf is not None:
                flush_buf.zero_()
            r_starts[i].record()
            fn_ref()
            r_ends[i].record()
            if flush_buf is not None:
                flush_buf.zero_()
            c_starts[i].record()
            fn_cand()
            c_ends[i].record()
        else:
            if flush_buf is not None:
                flush_buf.zero_()
            c_starts[i].record()
            fn_cand()
            c_ends[i].record()
            if flush_buf is not None:
                flush_buf.zero_()
            r_starts[i].record()
            fn_ref()
            r_ends[i].record()
    torch.npu.synchronize()

    r_sum = _summarize_times([float(s.elapsed_time(e)) for s, e in zip(r_starts, r_ends)])
    c_sum = _summarize_times([float(s.elapsed_time(e)) for s, e in zip(c_starts, c_ends)])
    return {
        "ref_median_ms": r_sum["median_ms"],
        "cand_median_ms": c_sum["median_ms"],
        "speedup": round(r_sum["median_ms"] / c_sum["median_ms"], 4) if c_sum["median_ms"] > 0 else 0.0,
        "ref_spread_pct": r_sum["spread_pct"],
        "cand_spread_pct": c_sum["spread_pct"],
        "n_iters": iters,
    }
