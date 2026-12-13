English | [中文](README.zh.md)

# Tenon

Tenon compiles tiled Python kernels for Apple M1 Max, AMD Instinct MI300X and Huawei Ascend 950DT. The three backends share MLIR dialects and optimization passes. Each has its own frontend, scheduling rules, code generator and runtime.

[Browse compiler results](docs/PERFORMANCE_REPORT.html) · [Read the measurement guide](benchmarks/README.md) · [Inspect the shared DSL](template/dsl/README.md)

[Claim map](docs/CLAIMS.md) · [Verification](template/verification/README.md) · [MIT license](LICENSE)

## Inspect existing results

Open `docs/PERFORMANCE_REPORT.html` locally in a recent browser. Select a device and expand a workload to see its launch parameters, generated code metadata or pass decisions. The page works offline. No accelerator or Python environment is required.

| Platform | Example from the archived logs | Time | Throughput | Recorded backend |
|---|---|---:|---:|---|
| [M1 Max](platforms/m1/README.md) | 4096³ FP32 GEMM | 16.8794 ms | 8.142 TFLOP/s | `gemm_dot_mma2_sgmm` |
| [MI300X](platforms/amd/README.md) | 4096³ FP16 GEMM | 0.3648 ms | 376.75 TFLOP/s | `hip_mfma_16x16x16_kp2_cdna3_wide` |
| [950DT](platforms/ascend_950dt/README.md) | 4096³ BF16 GEMM | 0.32455 ms | 423.48 TFLOP/s | `asc950_cube_pure_bf16_f32` |

These rows illustrate how to find a compiler decision in each log. Precision and timing methods vary. Use the [68-row table](benchmarks/flagship.csv) and its `record` column to locate the exact JSON. [Frozen settings](benchmarks/frozen.json) distinguish recorded parameters from driver defaults. [The index](benchmarks/index.json) identifies the source of each record, redactions and file digests. Each platform's `results/` directory holds its logs. Some JSON files use gzip compression.

## Compile a kernel

Use a separate environment for each device. Follow the platform link above for prerequisites. The shared build uses CMake 3.24+, a C++20 compiler and an LLVM/MLIR development installation with TableGen. LLVM 18.1.8 is the reference version. Point `LLVM_DIR` and `MLIR_DIR` to the directories containing their CMake package files.

From the repository root, choose **one** platform. Each command pair builds the corresponding compiler and runtime in place, then runs a numerical example and saves the generated source and metadata.

### Apple M1 Max · Metal

```sh
python3 tools/build.py m1
python3 platforms/m1/evals/bench_general_dsl_flagship.py gemm --dump-dir out/m1
```

### AMD Instinct MI300X · ROCm

```sh
python3 tools/build.py mi300x
python3 platforms/amd/evals/bench_general_dsl_flagship_mi300x.py gemm --dump-dir out/mi300x
```

### Huawei Ascend 950DT · CANN

```sh
python3 tools/build.py ascend_950dt
python3 platforms/ascend_950dt/evals/run.py gemm --dump-dir out/ascend_950dt
```

## Explore the compiler without a device

The [Python reference frontend](template/dsl/README.md) emits TenonHL. The [KAlgebra reference package](kalgebra/README.md) models address maps and tiled layouts on a CPU. To examine the C++ passes independently, build the shared optimizer and use the bundled GEMM input.

```sh
python3 tools/build.py core
build/tenon-opt template/compiler/test/gemm.mlir \
  --tenon-lower-to-kalgebra=target=m1 \
  '--tenon-kalgebra-pipeline=target=m1 stages=2'
ctest --test-dir build --output-on-failure
python3 -m pytest -q tests
```

The last command requires pytest. The optimizer example lowers a tile contraction to a matrix instruction and inserts synchronization. The device JITs also use their own MLIR operations and target emission paths. See [the shared compiler](template/compiler/README.md) for the distinction.

## Scope

The examples start from explicit kernels. The Ascend frontend also provides a subset of inference-mode FX lowering. The archive contains additional workloads, including KernelBench L1 and L2. This source snapshot does not include the complete historical benchmark harnesses, model-serving integrations or an automated compiler evolution service.

The exported sources have undergone static checks only. Historical results describe the original runs. Hardware validation of this distribution remains pending. See [measurement limits](benchmarks/README.md) for unavailable checks and missing timing pairs. Legacy field names, library symbols and configuration variables retain their original spelling for compatibility.

## Verification and license

The [verification guide](template/verification/README.md) covers the shared tile rewrite and the per-device manifests. Add `--check-asm` to the MI300X example to save the offline listing. See the [archived reports](template/verification/evidence/README.md) for earlier runs.

Tenon is distributed under the [MIT license](LICENSE). External dependencies retain their respective licenses.

Copyright (c) 2026 SKLP, Institute of Computing Technology, CAS
