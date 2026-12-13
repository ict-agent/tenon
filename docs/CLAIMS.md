English | [中文](CLAIMS.zh.md)

# Tenon paper claims and evidence

Tenon moves compiler development offline. Once built, each backend compiles a supplied kernel without calling an LLM. This release includes three backends and records from earlier runs. The extracted sources have undergone static review only. The paper's eight-target evaluation, offline agent sessions and model-serving experiments extend beyond this package.

## 1. Hardware measurements and shared IR

The [MI300X probe](../platforms/amd/results/probe.json) distinguishes instruction throughput from complete kernel throughput. It records 1,091.04 TFLOP/s for FP16 MFMA and 623.95 TFLOP/s for an 8192³ FP16 GEMM. The [CDNA profile](../platforms/amd/compiler/lib/Passes/AmdTargetSpec.cpp) uses the GEMM value and a measured 3,680.42 GB/s for HBM. Its 64 KiB LDS capacity and 32 KiB occupancy threshold also appear in the [shared TargetSpec](../template/compiler/include/tenon-mlir/Target/TargetSpec.h). The compiler reads compiled-in profiles. The archive does not reconstruct every probe or the agent process that populated them.

Follow the [tile GEMM](../template/compiler/test/gemm.mlir) through [layout and matrix-atom lowering](../template/compiler/lib/Passes/LowerToKAlgebraPass.cpp) and [pipeline synchronization](../template/compiler/lib/Passes/KAlgebraPipelinePass.cpp). The [KAlgebra dialect](../template/compiler/include/tenon-mlir/Dialects/KAlgebra/KAlgebraDialect.td) records shape, stride and memory space on layout operations. Device backends can also recognize loops directly. A particular JIT compilation may therefore have a different sequence of operations from this shared example.

## 2. From a tile program to target code

The paper calls the frontend extensions KSpec. The examples use `tlx` for hints and express computation with loads, arithmetic, loops and stores. Target passes recognize repeated patterns and choose schedules.

| Target | Source to inspect | Evidence from the recorded run |
|---|---|---|
| M1 Max | The [attention kernels](../platforms/m1/evals/bench_general_dsl_flagship.py) update the running maximum and normalization sum. The [Metal lifter](../platforms/m1/compiler/lib/Target/Metal/MslOnlineAttnLifter.cpp) recognizes these updates and checks mask bounds. | The [GPU-event log](../platforms/m1/results/flagship.json) records the same `ssa_idiom_lift_split_m_sgmm` path for causal GQA and sliding-window attention. |
| MI300X | The [sparse example](../platforms/amd/evals/bench_general_dsl_flagship_mi300x.py) expresses the window in loop bounds and a mask, with ALiBi applied before tanh. The [attention passes](../platforms/amd/compiler/lib/Passes/AmdAttnCodegenPasses.cpp) derive a schedule from this pattern. | The [sparse case](../platforms/amd/results/flagship.json) records online-attention lifting, sparse loop pruning, MFMA scheduling and placement across eight XCDs. The example uses `tlx.structure("causal_mask")` and an explicit tile hint. |
| Ascend 950DT | The [GEMM driver](../platforms/ascend_950dt/evals/eval_gemm_epilogue_case_study_950dt.py) varies compiler options on one [annotated kernel](../platforms/ascend_950dt/dsl/kernels/gemm.py). The [scheduler](../platforms/ascend_950dt/compiler/lib/Passes/Ascend950L2TileAndSchedulePass.cpp) selects tile order and buffering. | For 4096³ BF16 GEMM with bias and GELU, the [cold-L2 measurements](../platforms/ascend_950dt/results/gemm_epilogue.json) give 402.46 TFLOP/s with `disable_l2_swizzle` and 416.43 by default. The switch also changes contiguous tile assignment across cores. This comparison cannot isolate the source hint alone. |

For the MI300X example, `window_left=256` includes the key exactly 256 positions before the query. The paper’s illustrative loop uses a strict lower bound. This distinction affects the first valid key.

## 3. Verification scope

The [Lean-MLIR example](../template/verification/lean-mlir/TenonTile.lean) models a dense tile rewrite. Both sides use the same accumulator update and traverse K in the same order. The [standalone AMD Lean models](../platforms/amd/verification/lean_mlir/index.json) cover separate properties such as [MFMA lane-to-tile coordinates](../platforms/amd/verification/lean_mlir/TenonAmd/KAlgebraCdna.lean). See the [verification guide](../template/verification/README.md) for assumptions and available checks.

The Honeycomb-style checkers inspect [Metal source](../platforms/m1/verification/msl_honeycomb_check.py), [HIP and offline AMDGCN assembly](../platforms/amd/verification/hip_honeycomb_check.py), or [Ascend source and metadata](../platforms/ascend_950dt/verification/ascend950_honeycomb_check.py). For a new dump, [check_dump.py](../template/verification/check_dump.py) checks digests and kernel identity before running the target checks. All six archived MI300X examples mark synchronization verification `SKIPPED`. Numerical agreement, static checks and formal proofs answer separate questions. The package cannot establish translation equivalence or bounds for every kernel reported in the paper.

## 4. Interpreting the evaluation

The [timing table](../benchmarks/flagship.csv) contains 6 M1 Max, 6 MI300X and 56 Ascend 950DT measurements across six families. Shapes, precisions and timing methods vary. The [measurement guide](../benchmarks/README.md) explains the different runs and missing comparisons.

**KernelBench.** The paper asks whether a target compiler can reuse its passes across 200 tasks without per-task LLM search. The logs measure execution of supplied candidates. Each archived level reports 100 passing tasks. The package includes a [subset of inference FX lowering](../platforms/ascend_950dt/dsl/kb_compiler.py) and omits the complete historical candidate drivers.

| Target | L1 and L2 records | How to read them |
|---|---|---|
| M1 Max | [L1](../platforms/m1/results/kb_l1.json.gz) · [L2](../platforms/m1/results/kb_l2.json.gz) | The paper's 1.94× and 3.07× match the [pass summaries](../platforms/m1/results/pass_summary.json). The separate task logs report 1.9245× and 3.0208×. |
| MI300X | [L1](../platforms/amd/results/kb_l1.json.gz) · [L2](../platforms/amd/results/kb_l2.json.gz) | The historical driver selected operator implementations by task ID. The records report 1.5236× and 1.7845× over Eager. |
| Ascend 950DT | [L1](../platforms/ascend_950dt/results/kb_l1.json.gz) · [L2](../platforms/ascend_950dt/results/kb_l2.json.gz) | L1 task 90 passed parity but its Eager reference timed out. There are 199 paired timings across 200 tasks. |

**Held-out operators.** The [M1 driver](../platforms/m1/evals/bench_osdi_heldout.py) uses [34 frozen specifications](../evals/heldout_llm_suite/manifest_sha256.json). Its [FP32 log](../platforms/m1/results/heldout.json.gz) reports 4.386× over Eager. The [950DT log](../platforms/ascend_950dt/results/heldout.json.gz) also reports 34 passes, with a different workload list and 3.2491× over Eager. It does not reproduce the paper's 3.22× exactly. [MI300X](../platforms/amd/results/heldout.json.gz) and [larger shapes](../platforms/amd/results/heldout_dc.json) are separate runs.

**AVE comparison.** The [MI300X archive](../platforms/amd/results/ave.json) reports 1.1828× over AVE across 15 shapes. Taking the geometric mean of the archived ratios for GEMM and attention at 4096, 8192 and 16384, and MoE at 2048, 8192 and 16384, gives about 1.222×. The paper reports 1.27×. This archive alone cannot reproduce that comparison.
