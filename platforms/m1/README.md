English | [中文](README.zh.md)

# Tenon on Apple M1 Max

Start with [the GEMM kernel](evals/bench_general_dsl_flagship.py) to trace a tiled Python program through the [AST frontend](dsl/m1triton/mlir_ast_lowering.py), [MLIR passes and Metal translator](compiler/lib/Target/Metal/TenonM1Pipeline.cpp) and [Metal runtime](runtime/runtime/metal_runtime.mm). The implementation keeps the original names `m1triton`, `tlx` and `TenonHL`.

## Build on macOS

Run commands from the release root. Use an Apple Silicon Mac with the macOS SDK, Apple Clang with C++20 and Objective-C++ support, CMake 3.24 or newer, and matching LLVM and MLIR development packages with CMake configs and TableGen. Use an arm64 Python 3.10+ environment with development headers and an MPS-enabled PyTorch build. These examples target M1 Max. The release has not been built or run on a clean machine.

```sh
python3 -m pip install pybind11 numpy torch
export LLVM_DIR="$(brew --prefix llvm)/lib/cmake/llvm"
export MLIR_DIR="$(brew --prefix llvm)/lib/cmake/mlir"
python3 tools/build.py m1
```

The two exports illustrate a Homebrew layout. If using another LLVM distribution, point them at the directories containing `LLVMConfig.cmake` and `MLIRConfig.cmake`. The build first creates `build/libTenonM1Pipeline.dylib`, then builds the Python extension under `platforms/m1/build/m1triton/`. The examples locate both components in the source tree.

## Inspect a compiled kernel

```sh
python3 platforms/m1/evals/bench_general_dsl_flagship.py gemm --dump-dir out/m1
python3 platforms/m1/evals/bench_general_dsl_flagship.py all --seed 123
```

The first command runs FP32 GEMM on two 4096 × 4096 matrices. Compare `out/m1/gemm/pre.mlir` and `post.mlir` to see the pass effects. The same directory holds the generated `kernel.metal` and `telemetry.json` from that launch. Reusing a directory replaces the files for the selected example.

The six choices are `gemm`, `gqa` (causal grouped-query attention), `moe` (ragged grouped GEMM), `sparse` (sliding-window attention with ALiBi and a logit soft cap), `mhc` (20 Sinkhorn iterations on 4 × 4 matrices) and `conv2d` (11 × 11 filter, stride 4). Each example checks native dispatch, inspects generated Metal source and compares output with a PyTorch reference. These standalone drivers use synthetic inputs, including new expert partitions and a four-image convolution batch. They do not reproduce the paper's performance comparisons.

## Evaluate the held-out suite

```sh
python3 platforms/m1/evals/bench_osdi_heldout.py --correctness-only --no-write
python3 platforms/m1/evals/bench_osdi_heldout.py --ops 1-14 --dtype both --out out/m1/attention.json
python3 -m pip install mlx
python3 platforms/m1/evals/bench_osdi_heldout.py --bench --out out/m1/heldout.json
```

The [suite](../../evals/heldout_llm_suite/) includes 14 FlashInfer-Bench and 20 Liger-Kernel specifications, their input generators and references, and a [registry of explicit DSL implementations](../../evals/heldout_llm_suite/kernels/__init__.py). The driver checks the six definition files against the frozen SHA-256 manifest. It defaults to FP32 and seeds 42, 123 and 999. Use `--dtype both` for FP32 and FP16. MLX is needed only for `--bench` and `--ref-selfcheck`. Timings use the first requested dtype and seed with synchronized wall-clock measurements. The driver records unavailable `torch.compile` comparisons separately. Report fields retain the original `tenon` prefix.

These examples start from explicit kernel programs. They omit the historical KernelBench adapters and whole-operator candidate drivers. The [MSL checker](verification/msl_honeycomb_check.py) inspects buffer declarations, threadgroup memory, alignment and conditional barriers in source. Its scope ends before Metal binary generation.

## Inspect a saved dump

With `--dump-dir`, the example writes `<case>.artifacts.json` with SHA-256 digests for the emitted files. Use the offline commands in the [verification guide](../../template/verification/README.md) to recheck the same export.
