# Metal on M1 Max

[简体中文](README.zh.md)

Use an arm64 Python 3.10+ environment on macOS with Apple Clang, the macOS SDK and [LLVM/MLIR](../../template/compiler/README.md). The commands below assume Homebrew's LLVM layout and a PyTorch build with MPS support. Run them from the repository root.

```sh
export LLVM_DIR="$(brew --prefix llvm)/lib/cmake/llvm"
export MLIR_DIR="$(brew --prefix llvm)/lib/cmake/mlir"
python3 -m pip install pybind11 numpy torch
python3 tools/build.py m1

python3 platforms/m1/evals/bench_general_dsl_flagship.py gemm --dump-dir out/m1
```

The [example](evals/bench_general_dsl_flagship.py) multiplies two 4096 × 4096 FP32 matrices and checks the result against PyTorch. Open `out/m1/gemm/kernel.metal` to see the generated Metal code. Compare `pre.mlir` and `post.mlir` in the same directory to inspect the [compiler passes](compiler/lib/Target/Metal/TenonM1Pipeline.cpp).

Replace `gemm` with `gqa`, `moe`, `sparse`, `mhc`, `conv2d` or `all`. Set `--seed` to change the inputs.

## Run the operator suite

```sh
python3 platforms/m1/evals/bench_osdi_heldout.py --correctness-only
```

Use `--ops 1-14` to select a range from the [operator list](../../evals/heldout_llm_suite/kernels/__init__.py). Timing comparisons with `--bench` also require `mlx`.
