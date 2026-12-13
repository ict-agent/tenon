[English](README.md) | 中文

# Apple M1 Max 上的 Tenon

从 [GEMM 内核](evals/bench_general_dsl_flagship.py) 入手，可以依次查看分块计算的 Python 代码、[AST 前端](dsl/m1triton/mlir_ast_lowering.py)、[MLIR 优化与 Metal 代码生成](compiler/lib/Target/Metal/TenonM1Pipeline.cpp) 和 [Metal 运行时](runtime/runtime/metal_runtime.mm)。源码沿用 `m1triton`、`tlx` 和 `TenonHL` 等名称。

## 在 macOS 上构建

以下命令均从发布包根目录执行。需要 Apple Silicon Mac、macOS SDK、支持 C++20 和 Objective-C++ 的 Apple Clang、CMake 3.24 或更新版本，以及版本匹配、含 CMake 配置和 TableGen 的 LLVM 与 MLIR 开发包。使用带开发头文件的 arm64 Python 3.10+ 和支持 MPS 的 PyTorch。示例面向 M1 Max，这份整理版尚未在干净环境构建或运行。

```sh
python3 -m pip install pybind11 numpy torch
export LLVM_DIR="$(brew --prefix llvm)/lib/cmake/llvm"
export MLIR_DIR="$(brew --prefix llvm)/lib/cmake/mlir"
python3 tools/build.py m1
```

上面的环境变量以 Homebrew 安装布局为例。使用其他 LLVM 发行版时，将两个变量分别指向含有 `LLVMConfig.cmake` 和 `MLIRConfig.cmake` 的目录。脚本先生成 `build/libTenonM1Pipeline.dylib`，再在 `platforms/m1/build/m1triton/` 下构建 Python 扩展。示例会在源码目录中查找这两个组件。

## 查看编译产物

```sh
python3 platforms/m1/evals/bench_general_dsl_flagship.py gemm --dump-dir out/m1
python3 platforms/m1/evals/bench_general_dsl_flagship.py all --seed 123
```

第一条命令用两个 4096 × 4096 的 FP32 矩阵计算 GEMM。对照 `out/m1/gemm/pre.mlir` 和 `post.mlir` 可以查看优化前后的变化。同一目录下的 `kernel.metal` 和 `telemetry.json` 来自本次内核调用。重复使用同一目录会覆盖所选示例的同名文件。

六个示例分别是 `gemm`、`gqa`（因果分组查询注意力）、`moe`（不同专家分配不同数量的 token，分组执行矩阵乘）、`sparse`（含 ALiBi 和分数软截断的滑窗注意力）、`mhc`（对 4 × 4 矩阵迭代 20 次 Sinkhorn）和 `conv2d`（11 × 11 卷积核，步长为 4）。每个示例检查原生调度次数、生成的 Metal 源码，并将输出与 PyTorch 参考结果比较。独立驱动使用合成输入，重新生成专家分组，卷积批量缩至 4 张图。这些数值示例不复现论文性能对比。

## 运行留出算子集

```sh
python3 platforms/m1/evals/bench_osdi_heldout.py --correctness-only --no-write
python3 platforms/m1/evals/bench_osdi_heldout.py --ops 1-14 --dtype both --out out/m1/attention.json
python3 -m pip install mlx
python3 platforms/m1/evals/bench_osdi_heldout.py --bench --out out/m1/heldout.json
```

[留出算子集](../../evals/heldout_llm_suite/) 收录 14 个 FlashInfer-Bench 和 20 个 Liger-Kernel 算子的定义、输入生成器、参考实现及[显式 DSL 实现列表](../../evals/heldout_llm_suite/kernels/__init__.py)。驱动按冻结的 SHA-256 清单核对六个定义文件，默认检查 FP32，使用随机种子 42、123 和 999。`--dtype both` 同时检查 FP32 和 FP16。只有 `--bench` 和 `--ref-selfcheck` 需要 MLX。计时采用首个指定精度和种子，测量同步后的墙钟时间。`torch.compile` 无法运行时，驱动单独记录错误。输出字段沿用 `tenon` 前缀。

示例从显式内核程序开始，省略了早期 KernelBench 适配和整算子宏候选驱动。[MSL 检查器](verification/msl_honeycomb_check.py) 检查生成源码中的缓冲区声明、线程组内存、对齐和条件分支内的同步屏障。检查范围不包括 Metal 二进制。

## 产物核对

示例用 `--dump-dir` 写出源码和 `<算例名>.artifacts.json`，其中记录各文件的 SHA-256。使用[验证指南](../../template/verification/README.zh.md)中的离线命令检查同一次导出的文件。
