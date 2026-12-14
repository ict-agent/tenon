# 在 MI300X 上运行 HIP 内核

[English](README.md)

在 Linux 上将 MI300X 设为首个可见设备。安装带 `hipcc` 的 ROCm 和匹配的 PyTorch，激活带开发头文件的 Python 3.10+ 环境。在仓库根目录按本机安装位置设置 [LLVM/MLIR](../../template/compiler/README.zh.md) 和 ROCm 路径。

```sh
export ROCM_PATH=/opt/rocm
export LLVM_DIR=/usr/lib/llvm-18/lib/cmake/llvm
export MLIR_DIR=/usr/lib/llvm-18/lib/cmake/mlir
python3 -m pip install pybind11
python3 tools/build.py mi300x

example=platforms/amd/evals/bench_general_dsl_flagship_mi300x.py
python3 "$example" gemm --dump-dir out/mi300x
```

[矩阵乘示例](evals/bench_general_dsl_flagship_mi300x.py)用 FP16 计算 A × Bᵀ，并与 PyTorch 的参考结果对比。`out/mi300x/gemm/` 下的 `kernel.hip` 是生成的源码，`kernel.hsaco` 是运行时加载的二进制文件。

## 查看汇编

```sh
python3 "$example" attention --dump-dir out/mi300x --check-asm
```

这个命令会单独调用一次 `hipcc`，把汇编和资源用量写入 `out/mi300x/attention/offline/`。两个二进制文件的比对方法见[验证指南](../../template/verification/README.zh.md)。

还可以选 `moe`、`sparse`、`mhc` 和 `conv2d`，或用 `all` 一次运行六个示例。
