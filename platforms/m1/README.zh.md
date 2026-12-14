# 在 M1 Max 上运行 Metal 内核

[English](README.md)

在 macOS 上使用 arm64 版 Python 3.10+，准备好 Apple Clang、macOS SDK 和 [LLVM/MLIR](../../template/compiler/README.zh.md)。以下命令使用 Homebrew 的 LLVM 安装路径，PyTorch 需要支持 MPS。请在仓库根目录执行。

```sh
export LLVM_DIR="$(brew --prefix llvm)/lib/cmake/llvm"
export MLIR_DIR="$(brew --prefix llvm)/lib/cmake/mlir"
python3 -m pip install pybind11 numpy torch
python3 tools/build.py m1

python3 platforms/m1/evals/bench_general_dsl_flagship.py gemm --dump-dir out/m1
```

[示例](evals/bench_general_dsl_flagship.py)将两个 4096 × 4096 的 FP32 矩阵相乘，并用 PyTorch 核对结果。生成的 Metal 代码在 `out/m1/gemm/kernel.metal`。对比同目录的 `pre.mlir` 和 `post.mlir`，可以看到[编译器](compiler/lib/Target/Metal/TenonM1Pipeline.cpp)改写了哪些操作。

把 `gemm` 换成 `gqa`、`moe`、`sparse`、`mhc`、`conv2d` 或 `all` 即可切换示例。用 `--seed` 更换输入。

## 批量检查算子

```sh
python3 platforms/m1/evals/bench_osdi_heldout.py --correctness-only
```

用 `--ops 1-14` 从[算子列表](../../evals/heldout_llm_suite/kernels/__init__.py)选择范围。使用 `--bench` 对比耗时还需要安装 `mlx`。
