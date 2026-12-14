# 构建 tenon-opt

[English](README.md)

`tenon-opt` 可以直接对 MLIR 文件运行 Tenon 的编译器 pass，无需 GPU 或 NPU。

## 构建

需要 Python 3.10+、C++20 编译器、CMake 3.24+，以及版本匹配、包含 TableGen 的 LLVM 和 MLIR 开发包。参考版本是 LLVM 18.1.8。将下面两个变量分别指向 `LLVMConfig.cmake` 和 `MLIRConfig.cmake` 所在目录。以下命令以 Linux 为例，在仓库根目录执行。

```sh
export LLVM_DIR=/usr/lib/llvm-18/lib/cmake/llvm
export MLIR_DIR=/usr/lib/llvm-18/lib/cmake/mlir
python3 tools/build.py core
```

## 查看矩阵乘的降级过程

```sh
build/tenon-opt template/compiler/test/gemm.mlir \
  --tenon-lower-to-kalgebra=target=m1 \
  '--tenon-kalgebra-pipeline=target=m1 stages=2'
```

[第一个 pass](lib/Passes/LowerToKAlgebraPass.cpp) 将 `tenon_hl.tile_matmul` 降到 `kalgebra.mma_atom`。[第二个 pass](lib/Passes/KAlgebraPipelinePass.cpp) 在矩阵指令前后插入 `kalgebra.pipe_sync`。将命令中两处 `m1` 都换成 `amd` 或 `ascend_950dt`，再将输出中的 `atom_id` 和 `sync_kind` 与 [TargetSpec.h](include/tenon-mlir/Target/TargetSpec.h) 对照。

用 `ctest --test-dir build --output-on-failure` 运行 [IR 测试](test/check.cmake)，用 `python3 -m pytest -q tests` 运行 Python 测试。
