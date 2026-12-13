English | [中文](README.zh.md)

# Tenon compiler and timing records

Start with [flagship.csv](flagship.csv) for individual timings and backend names. Each row links to a JSON record through the `record` column. The six M1 Max rows use GPU events. The six AMD Instinct MI300X rows come from explicit DSL kernels. The 56 Ascend 950DT rows use NPU events and span six workload families. The shapes, precisions and work counts differ by platform. Read each metric with its unit, especially full versus effective TFLOPS.

These are archived measurements. No compiler, test or benchmark ran during export. A recorded pass means the original driver marked that case as passing. The archive covers more workloads than the source examples in this release. It contains compilation metadata and pass decisions where available. It does not include device binaries, full IR dumps or a replay environment.

## Find the source and configuration

- [index.json](index.json) maps each of the 22 records to its original Git path, blob ID, original SHA-256, omitted fields and SHA-256 of the distributed bytes. The latter covers the gzip file itself for compressed records. The last commit touching a record identifies its history. The compiler revision used at measurement time may differ.
- [frozen.json](frozen.json) keeps settings extracted from each record under `recorded`. Separate `snapshot_driver_context` entries identify source paths, corresponding line ranges and file hashes. CLI defaults there may have been overridden. Missing settings are unknown. Per-case tolerances, schedules, compiler options and precision are retained in the corresponding JSON when present.
- The export reads Git snapshots `7f0e70f` for M1 and MI300X, and `cbe2bf1` for 950DT. The last change under `platforms/amd` in that snapshot is `82caa24`. The M1 GPU-event record reports `git_head=1225f63`. Its warm-up and trial counts are unknown. The separate general DSL run reports 8 warm-ups and 20 trials.
- The export removes local candidate and assembly paths, verifier locations, device slot numbers, battery status and raw GPU system counters. The M1 pass report is limited to L1 and L2 summaries. All retained values match the source JSON, including failures and missing measurements. Historical field names are preserved.

## What each record contains

| Record | Scope and interpretation |
|---|---|
| [M1 GPU events](../platforms/m1/results/flagship.json) | Six cases with schedule parameters, Metal translator, threadgroup size, static storage, barrier counts, errors by seed and external timings. Inspect `cases[].compiler_info` and `cases[].phylon`. |
| [M1 general DSL](../platforms/m1/results/general_dsl.json) | Separate six-case comparison with earlier kernel implementations. Keep its timings separate from the GPU-event run. |
| [M1 held-out timing](../platforms/m1/results/heldout.json.gz) and [correctness](../platforms/m1/results/heldout_correctness.json) | 34 operators in each file. The timing run uses FP32. The correctness run covers FP32 and FP16. |
| [M1 L1](../platforms/m1/results/kb_l1.json.gz), [L2](../platforms/m1/results/kb_l2.json.gz) and [pass summaries](../platforms/m1/results/pass_summary.json) | 100 tasks per level. L1 task 46 uses a CPU reference because MPS lacked support. L1 uses chunked CPU comparison on 24 large tasks. The pass summaries come from a different run and have different timings. |
| [950DT six families](../platforms/ascend_950dt/results/flagship.json.gz) | 56 shapes, 71 kernel records and 994 pass events. Use `cases.<family>.<shape>` for parity, specification and timing, then `kernels[].pass_events` for individual compiler decisions. The top-level tasks and kernels repeat the traces for indexing. |
| [950DT GEMM](../platforms/ascend_950dt/results/gemm_epilogue.json) | 14 warm/cold measurements of compiler configurations across three groups, including single-option removals, on a 4096³ GEMM. |
| [950DT attention](../platforms/ascend_950dt/results/attention.json) | Two five-stage studies with warm/cold timings. The file retains a failed TileLang comparison and a separate compilation diagnostic. |
| [950DT held-out timing](../platforms/ascend_950dt/results/heldout.json.gz) | 34 operator records with pass events. Workload definitions vary by platform. Compare operator IDs and shapes before comparing times. |
| [950DT L1](../platforms/ascend_950dt/results/kb_l1.json.gz) and [L2](../platforms/ascend_950dt/results/kb_l2.json.gz) | 100 tasks per level. L1 task 90 has a candidate time and a reference timeout. Its zero speedup is a placeholder. There are 99 paired L1 and 100 paired L2 timings, each with 15 iterations. |
| [MI300X explicit DSL](../platforms/amd/results/flagship.json) | Six kernels and 164 pass events. The CSV uses `tenon_ms` and `perf.general_dsl_metric`. The separate `co_full` fields describe a different implementation. |
| [MI300X six families](../platforms/amd/results/six_families.json.gz) | 19 workloads with 20 kernel records. This batch reports 10 warm-ups and 30 timed iterations. |
| [MI300X L1](../platforms/amd/results/kb_l1.json.gz) and [L2](../platforms/amd/results/kb_l2.json.gz) | 100 tasks per level. The historical drivers map task IDs to hand-selected operators. They do not measure automatic FX coverage. |
| [MI300X held-out](../platforms/amd/results/heldout.json.gz) and [datacenter shapes](../platforms/amd/results/heldout_dc.json) | Two independent sets of 34 results. Keep the shape profiles separate. |
| [MI300X probe](../platforms/amd/results/probe.json), [AVE comparison](../platforms/amd/results/ave.json) and [FX](../platforms/amd/results/fx.json) | Hardware probes, 15 comparison points using archived baseline timings, and six FX examples. The AVE results apply only to those 15 points. |

## Limits of the MI300X records

Use the individual `sync_verify_audit[].sync_verify_status` fields to determine synchronization coverage. The six explicit DSL kernels and the two held-out runs (44 and 43 kernel entries) report `SKIPPED`. The L1 and L2 logs contain 130 and 327 `NOT_CHECKED` entries respectively. The driver could still mark `sync_verify_ok` true. The 19-workload batch joins existing `VERIFIED` records by workload name, without checking a hash of the timed binary.

For the three-in-one sparse attention case in that separate 19-workload batch, the candidate adds ALiBi before the tanh soft cap while the reference adds it afterwards. The archived timing and error remain available. The check cannot establish equivalence of both expressions.

## Limits of the 950DT records

The six-family timing label states a 256 MiB L2 flush. The snapshot driver allocates 264 MiB in `evals/common.py`. The actual size for that run is unknown. The attention record explicitly reports 264 MiB. Its Torch and torch_npu versions also differ from the six-family run.

The attention driver's F0 stage compares once and sets `honeycomb_ok` directly. P0 uses the full causal window without a reference check. For P1 through P4, seed 42 covers the whole batch while seeds 123 and 999 check the first batch element. Interpret the historical `parity_3seed_max_abs_err` field with those limits. The stage options and the source locations are in [frozen.json](frozen.json).

## Inspect a record offline

Run this example from the benchmarks directory. It reads the index and the corresponding platform log. It checks the file digest and prints the first kernel's pass decisions.

```python
import gzip, hashlib, json
from pathlib import Path

index = json.loads(Path("index.json").read_bytes())
entry = next(r for r in index["entries"] if r["path"] == "../platforms/ascend_950dt/results/flagship.json.gz")
data = Path(entry["path"]).read_bytes()
assert hashlib.sha256(data).hexdigest() == entry["sha256"]
kernel = json.loads(gzip.decompress(data))["kernels"][0]
for event in kernel["pass_events"]:
    print(event["pass"], event["triggered"], event["decision_branch"])
```
