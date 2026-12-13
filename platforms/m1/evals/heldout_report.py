"""Latency comparisons and roofline estimates for held-out operators on M1 Max."""

from __future__ import annotations

from collections import defaultdict
import math
import os
import statistics
import sys
from typing import Any

from roofline_metrics import (
    attach_heldout_roofline,
    enrich_heldout_receipt,
)


ANSI_RED = "\033[1;31m"
ANSI_YELLOW = "\033[1;33m"
ANSI_GREEN = "\033[1;32m"
ANSI_DIM = "\033[2m"
ANSI_RESET = "\033[0m"


def geomean(vals: list[float]) -> float | None:
    pos = [v for v in vals if v is not None and v > 0.0]
    if not pos:
        return None
    return math.exp(sum(math.log(v) for v in pos) / len(pos))


def enrich_bench_entry(
    bench: dict[str, Any],
    *,
    op_id: str | None = None,
    seed: int = 42,
    dtype: str = "float32",
) -> dict[str, Any]:
    """Compute strongest-baseline ratios, lagging flags, and optional Roofline/SOL metrics."""
    t_ms = float(bench["tenon_ms"])
    pt_ms = float(bench["pytorch_eager_ms"])
    mlx_ms = float(bench["mlx_ms"])
    tc_ms = bench.get("torch_compile_ms")

    candidates: list[tuple[str, float]] = [("pytorch_eager", pt_ms), ("mlx", mlx_ms)]
    if tc_ms is not None and float(tc_ms) > 0.0:
        candidates.append(("torch_compile", float(tc_ms)))
    best_name, best_ms = min(candidates, key=lambda kv: kv[1])

    sp_pt = round(pt_ms / t_ms, 3)
    sp_mlx = round(mlx_ms / t_ms, 3)
    sp_tc = round(float(tc_ms) / t_ms, 3) if tc_ms is not None else None
    sp_best = round(best_ms / t_ms, 3)

    lagging_vs: list[str] = []
    if sp_pt < 1.0:
        lagging_vs.append("pytorch_eager")
    if sp_tc is not None and sp_tc < 1.0:
        lagging_vs.append("torch_compile")
    if sp_mlx < 1.0:
        lagging_vs.append("mlx")

    out = dict(bench)
    out.update(
        {
            "speedup_vs_pytorch_eager": sp_pt,
            "speedup_vs_torch_compile": sp_tc,
            "speedup_vs_mlx": sp_mlx,
            "best_baseline_name": best_name,
            "best_baseline_ms": round(best_ms, 4),
            "speedup_vs_best": sp_best,
            "lagging_vs": lagging_vs,
            "is_lagging": sp_best < 1.0,
        }
    )
    if op_id is not None and "roofline_sol_pct" not in out:
        out = attach_heldout_roofline(op_id, out, seed=seed, dtype=dtype)
    return out


def summarize_bench_group(
    entries: list[dict[str, Any]],
    *,
    seed: int = 42,
    dtype: str = "float32",
) -> dict[str, Any]:
    """Compute GeoMean, Min-Max interval, win counts, SOL/MFU/MBU stats, and lagging op list."""
    benches = [
        enrich_bench_entry(r["bench"], op_id=r["op_id"], seed=seed, dtype=dtype)
        for r in entries
        if r.get("passed") and "bench" in r
    ]
    sp_pt = [b["speedup_vs_pytorch_eager"] for b in benches]
    sp_tc = [b["speedup_vs_torch_compile"] for b in benches if b["speedup_vs_torch_compile"] is not None]
    sp_mlx = [b["speedup_vs_mlx"] for b in benches]
    sp_best = [b["speedup_vs_best"] for b in benches]
    sols = [float(b["roofline_sol_pct"]) for b in benches if "roofline_sol_pct" in b]
    theo_sols = [float(b["theoretical_sol_pct"]) for b in benches if "theoretical_sol_pct" in b]
    mfus = [float(b["mfu_pct"]) for b in benches if "mfu_pct" in b]
    mbus = [float(b["mbu_pct"]) for b in benches if "mbu_pct" in b]

    gm_pt = geomean(sp_pt)
    gm_tc = geomean(sp_tc)
    gm_mlx = geomean(sp_mlx)
    gm_best = geomean(sp_best)

    lagging_pairs = sorted(
        (
            (enrich_bench_entry(r["bench"])["speedup_vs_best"], r["op_id"])
            for r in entries
            if r.get("passed") and "bench" in r and enrich_bench_entry(r["bench"])["is_lagging"]
        ),
        key=lambda kv: kv[0],
    )
    return {
        "count": len(benches),
        "geomean_vs_pytorch_eager": round(gm_pt, 3) if gm_pt is not None else None,
        "geomean_vs_torch_compile": round(gm_tc, 3) if gm_tc is not None else None,
        "geomean_vs_mlx": round(gm_mlx, 3) if gm_mlx is not None else None,
        "geomean_vs_best": round(gm_best, 3) if gm_best is not None else None,
        "min_vs_best": round(min(sp_best), 3) if sp_best else None,
        "max_vs_best": round(max(sp_best), 3) if sp_best else None,
        "wins_vs_pytorch_eager": sum(1 for v in sp_pt if v >= 1.0),
        "wins_vs_torch_compile": sum(1 for v in sp_tc if v >= 1.0),
        "torch_compile_supported": len(sp_tc),
        "wins_vs_mlx": sum(1 for v in sp_mlx if v >= 1.0),
        "wins_vs_best": sum(1 for v in sp_best if v >= 1.0),
        "lagging_count": len(lagging_pairs),
        "lagging_ops": [op_id for _, op_id in lagging_pairs],
        "mean_roofline_sol_pct": round(statistics.mean(sols), 2) if sols else None,
        "median_roofline_sol_pct": round(statistics.median(sols), 2) if sols else None,
        "mean_theoretical_sol_pct": round(statistics.mean(theo_sols), 2) if theo_sols else None,
        "mean_mfu_pct": round(statistics.mean(mfus), 2) if mfus else None,
        "mean_mbu_pct": round(statistics.mean(mbus), 2) if mbus else None,
    }


def _sort_key_val(bench: dict[str, Any], sort_by: str) -> float:
    if sort_by == "mlx":
        return float(bench["speedup_vs_mlx"])
    if sort_by == "pt":
        return float(bench["speedup_vs_pytorch_eager"])
    if sort_by == "inductor":
        v = bench.get("speedup_vs_torch_compile")
        return float(v) if v is not None else 1e9
    if sort_by == "sol":
        return float(bench.get("roofline_sol_pct", 1e9))
    return float(bench["speedup_vs_best"])


def rank_bottlenecks(
    operators: list[dict[str, Any]],
    *,
    sort_by: str = "best",
    seed: int = 42,
    dtype: str = "float32",
) -> list[dict[str, Any]]:
    ranked: list[dict[str, Any]] = []
    for row in operators:
        if not row.get("passed") or "bench" not in row:
            continue
        item = dict(row)
        item["bench"] = enrich_bench_entry(row["bench"], op_id=row["op_id"], seed=seed, dtype=dtype)
        ranked.append(item)
    ranked.sort(key=lambda r: (_sort_key_val(r["bench"], sort_by), r["op_id"]))
    return ranked


def _use_ansi(color_mode: str) -> bool:
    if color_mode == "always":
        return True
    if color_mode == "never":
        return False
    return bool(getattr(sys.stdout, "isatty", lambda: False)())


def _fmt_ratio(val: float | None, width: int, use_color: bool) -> str:
    if val is None:
        raw = f"{'N/A':>{width}}"
        return f"{ANSI_DIM}{raw}{ANSI_RESET}" if use_color else raw
    raw = f"{val:>{width - 1}.2f}x"
    if not use_color:
        return f"{raw}*" if val < 1.0 else raw
    if val < 1.0:
        return f"{ANSI_RED}{raw}{ANSI_RESET}"
    if val < 1.15:
        return f"{ANSI_YELLOW}{raw}{ANSI_RESET}"
    return f"{ANSI_GREEN}{raw}{ANSI_RESET}"


def format_bottleneck_ranking(
    payload: dict[str, Any],
    *,
    sort_by: str = "best",
    color_mode: str = "auto",
) -> str:
    """Render an ASCII/ANSI bottleneck ranking table with MFU/MBU/SOL% and red lag highlights."""
    use_color = _use_ansi(color_mode)
    seed0 = int((payload.get("seeds") or [42])[0])
    dt0 = str((payload.get("dtypes") or ["float32"])[0])
    ops = payload.get("operators", [])
    ranked = rank_bottlenecks(ops, sort_by=sort_by, seed=seed0, dtype=dt0)
    if not ranked:
        return "[bottleneck-ranking] No benchmarked operators found in payload."

    ov = summarize_bench_group(ops, seed=seed0, dtype=dt0)
    fi = summarize_bench_group([r for r in ops if r.get("suite") == "flashinfer_bench"], seed=seed0, dtype=dt0)
    lg = summarize_bench_group([r for r in ops if r.get("suite") == "liger_kernel"], seed=seed0, dtype=dt0)

    lines: list[str] = []
    lines.append(f"=== Held-Out 34-Op Bottleneck & Roofline Ranking (sorted ascending by {sort_by}; * / RED = lagging < 1.00x) ===")
    lines.append(
        f"Overall ({ov['count']} ops): GeoMean vs PT={ov['geomean_vs_pytorch_eager']}x "
        f"(wins {ov['wins_vs_pytorch_eager']}/{ov['count']}) | "
        f"vs Ind={ov['geomean_vs_torch_compile']}x (wins {ov['wins_vs_torch_compile']}/{ov['torch_compile_supported']}) | "
        f"vs MLX={ov['geomean_vs_mlx']}x (wins {ov['wins_vs_mlx']}/{ov['count']}) | "
        f"vs Best={ov['geomean_vs_best']}x [{ov['min_vs_best']}..{ov['max_vs_best']}x] "
        f"(wins {ov['wins_vs_best']}/{ov['count']}, lagging={ov['lagging_count']})"
    )
    lines.append(
        f"  Roofline SOL: Overall mean={ov['mean_roofline_sol_pct']}% (median={ov['median_roofline_sol_pct']}%, "
        f"theo={ov['mean_theoretical_sol_pct']}%) | "
        f"FlashInfer={fi['mean_roofline_sol_pct']}% | Liger={lg['mean_roofline_sol_pct']}%"
    )
    lines.append(
        f"  FlashInfer ({fi['count']}): PT={fi['geomean_vs_pytorch_eager']}x, Ind={fi['geomean_vs_torch_compile']}x, "
        f"MLX={fi['geomean_vs_mlx']}x, Best={fi['geomean_vs_best']}x (lag={fi['lagging_count']}) | "
        f"Liger ({lg['count']}): PT={lg['geomean_vs_pytorch_eager']}x, Ind={lg['geomean_vs_torch_compile']}x, "
        f"MLX={lg['geomean_vs_mlx']}x, Best={lg['geomean_vs_best']}x (lag={lg['lagging_count']})"
    )
    lines.append("")
    hdr = (
        f"{'Rk':>2} {'Tag':<9} {'Operator':<31} {'Tenon':>7} {'PT':>7} {'Ind':>7} {'MLX':>7} "
        f"{'vsPT':>7} {'vsInd':>7} {'vsMLX':>7} {'vsBest':>7} {'Reg':>3} {'MFU%':>6} {'MBU%':>6} {'SOL%':>6}  Backend Path(s)"
    )
    lines.append(hdr)
    lines.append("-" * len(hdr))

    by_path: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for idx, row in enumerate(ranked, start=1):
        b = row["bench"]
        is_lag = bool(b["is_lagging"])
        is_tight = (not is_lag) and (b["speedup_vs_best"] < 1.15)
        if is_lag:
            tag = f"{ANSI_RED}[RED/LAG]{ANSI_RESET}" if use_color else "[RED/LAG]"
        elif is_tight:
            tag = f"{ANSI_YELLOW}[TIGHT]  {ANSI_RESET}" if use_color else "[TIGHT]  "
        else:
            tag = f"{ANSI_GREEN}[WIN]    {ANSI_RESET}" if use_color else "[WIN]    "

        ind_ms_s = f"{b['torch_compile_ms']:>7.3f}" if b["torch_compile_ms"] is not None else f"{'ERR':>7}"
        reg_s = "CMP" if b.get("regime") == "compute-bound" else "MEM"
        paths_s = ",".join(row.get("backend_paths", []))
        by_path[paths_s or "unknown"].append(row)
        lines.append(
            f"{idx:>2} {tag} {row['op_id']:<31} "
            f"{b['tenon_ms']:>7.3f} {b['pytorch_eager_ms']:>7.3f} {ind_ms_s} {b['mlx_ms']:>7.3f} "
            f"{_fmt_ratio(b['speedup_vs_pytorch_eager'], 7, use_color)} "
            f"{_fmt_ratio(b['speedup_vs_torch_compile'], 7, use_color)} "
            f"{_fmt_ratio(b['speedup_vs_mlx'], 7, use_color)} "
            f"{_fmt_ratio(b['speedup_vs_best'], 7, use_color)} "
            f"{reg_s:>3} {b['mfu_pct']:>6.1f} {b['mbu_pct']:>6.1f} {b['roofline_sol_pct']:>6.1f}  {paths_s}"
        )

    lines.append("")
    lines.append("=== Bottleneck Summary by Compiler Backend Path ===")
    path_rows = []
    for pkey, items in by_path.items():
        g_best = geomean([it["bench"]["speedup_vs_best"] for it in items]) or 0.0
        g_mlx = geomean([it["bench"]["speedup_vs_mlx"] for it in items]) or 0.0
        g_pt = geomean([it["bench"]["speedup_vs_pytorch_eager"] for it in items]) or 0.0
        avg_sol = statistics.mean([it["bench"]["roofline_sol_pct"] for it in items])
        n_lag = sum(1 for it in items if it["bench"]["is_lagging"])
        path_rows.append((g_best, pkey, len(items), n_lag, g_pt, g_mlx, avg_sol))
    path_rows.sort(key=lambda x: x[0])
    for g_best, pkey, cnt, n_lag, g_pt, g_mlx, avg_sol in path_rows:
        lag_tag = f"{ANSI_RED}{n_lag}/{cnt} LAGGING{ANSI_RESET}" if (use_color and n_lag > 0) else f"{n_lag}/{cnt} lagging"
        lines.append(
            f"  {pkey:<50} ops={cnt:>2}  {lag_tag:<14}  "
            f"GeoMean: vs_best={g_best:.2f}x  vs_mlx={g_mlx:.2f}x  vs_pt={g_pt:.2f}x  mean_SOL={avg_sol:.1f}%"
        )
    return "\n".join(lines)


def format_comparison_table(before: dict[str, Any], after: dict[str, Any], color_mode: str = "auto") -> str:
    """Compare two benchmark JSON receipts operator-by-operator including SOL% delta."""
    use_color = _use_ansi(color_mode)
    b_en = enrich_heldout_receipt(before)
    a_en = enrich_heldout_receipt(after)
    b_map = {r["op_id"]: r for r in b_en.get("operators", []) if r.get("passed") and "bench" in r}
    a_map = {r["op_id"]: r for r in a_en.get("operators", []) if r.get("passed") and "bench" in r}
    common = sorted(set(b_map) & set(a_map))
    if not common:
        return "[compare] No overlapping benchmarked operators between the two JSON files."

    ov_b = summarize_bench_group([b_map[k] for k in common])
    ov_a = summarize_bench_group([a_map[k] for k in common])
    lines = [
        f"=== Held-Out Benchmark Diff ({len(common)} shared ops) ===",
        f"  vs PT  : {ov_b['geomean_vs_pytorch_eager']}x -> {ov_a['geomean_vs_pytorch_eager']}x "
        f"(wins {ov_b['wins_vs_pytorch_eager']} -> {ov_a['wins_vs_pytorch_eager']})",
        f"  vs Ind : {ov_b['geomean_vs_torch_compile']}x -> {ov_a['geomean_vs_torch_compile']}x "
        f"(wins {ov_b['wins_vs_torch_compile']} -> {ov_a['wins_vs_torch_compile']})",
        f"  vs MLX : {ov_b['geomean_vs_mlx']}x -> {ov_a['geomean_vs_mlx']}x "
        f"(wins {ov_b['wins_vs_mlx']} -> {ov_a['wins_vs_mlx']})",
        f"  vs Best: {ov_b['geomean_vs_best']}x -> {ov_a['geomean_vs_best']}x "
        f"(wins {ov_b['wins_vs_best']} -> {ov_a['wins_vs_best']}, lagging {ov_b['lagging_count']} -> {ov_a['lagging_count']})",
        f"  MeanSOL: {ov_b['mean_roofline_sol_pct']}% -> {ov_a['mean_roofline_sol_pct']}%",
        "",
        f"{'Operator':<33} {'Old ms':>8} {'New ms':>8} {'Gain':>7} {'OldBest':>8} {'NewBest':>8} {'OldSOL':>7} {'NewSOL':>7} {'Flip'}",
        "-" * 105,
    ]
    rows = []
    for op in common:
        bb = enrich_bench_entry(b_map[op]["bench"], op_id=op)
        ab = enrich_bench_entry(a_map[op]["bench"], op_id=op)
        gain = bb["tenon_ms"] / ab["tenon_ms"]
        rows.append((gain, op, bb, ab))
    rows.sort(key=lambda x: x[0], reverse=True)
    for gain, op, bb, ab in rows:
        flip = ""
        if bb["is_lagging"] and not ab["is_lagging"]:
            flip = "LAG->WIN"
        elif not bb["is_lagging"] and ab["is_lagging"]:
            flip = "WIN->LAG!"
        elif ab["is_lagging"]:
            flip = "STILL_LAG"
        lines.append(
            f"{op:<33} {bb['tenon_ms']:>8.3f} {ab['tenon_ms']:>8.3f} "
            f"{_fmt_ratio(gain, 7, use_color)} "
            f"{bb['speedup_vs_best']:>7.2f}x {ab['speedup_vs_best']:>7.2f}x "
            f"{bb['roofline_sol_pct']:>6.1f}% {ab['roofline_sol_pct']:>6.1f}%  {flip}"
        )
    return "\n".join(lines)
