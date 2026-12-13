[English](README.md) | 中文

# Tenon 共享 DSL 教程

共享 Python 前端将两种写法的分块计算转换为同一种中间表示 `KernelIR`。前端通过 Python 标准库解析源码，再输出 TenonHL 的 MLIR 文本。以下命令从仓库根目录执行。Python 部分无需加速卡、上游 Triton 或 TileLang 包，也不依赖 Python KAlgebra 模块。

## 查看分块矩阵乘法

```sh
export PYTHONPATH="$PWD/template/dsl${PYTHONPATH:+:$PYTHONPATH}"
python - <<'PY'
from tenon_dsl.examples import gemm_kernel, tilelang_gemm_kernel

a = gemm_kernel.lower(func_name="gemm")
b = tilelang_gemm_kernel.lower(func_name="gemm")
print("Matching KernelIR:", a.structurally_equal(b))
print(gemm_kernel.to_mlir())
PY
```

对照 [examples.py](tenon_dsl/examples.py) 中的两个函数。第一个用 `tl.load` 读取数据块，再用 `tl.dot` 相乘。第二个用 `T.copy` 搬运数据块，再用 `T.gemm` 相乘。两者都计算一个 64 × 64 的输出块，沿 K 维每次累加 16 个元素的乘积。在输出中可依次查找 `scf.for`、`tenon_hl.tile_matmul` 和 `tenon_hl.epilogue_fuse`。最后一项记录了偏置加法和 GELU，供编译器判断是否融合。

[中间表示](tenon_dsl/ir.py)支持五种输入结构，分别是 `dense`、`causal`、`triangular_lower`、`triangular_upper` 和 `block_sparse`。仅凭输出掩码无法证明某个归约块可以跳过。

## 查看共享编译流程

按[仓库说明](../../README.zh.md)配置 LLVM/MLIR 18.1.8 后，在已设置 `PYTHONPATH` 的终端中执行下列命令，通过 [C++ 优化器](../compiler/tools/tenon-opt.cpp)查看 KAlgebra 方言。

```sh
python tools/build.py core
python -c 'from tenon_dsl.examples import gemm_kernel; print(gemm_kernel.to_mlir(target="m1"))' |
  build/tenon-opt --tenon-structure-pruning \
    --tenon-epilogue-cost-fusion=target=m1 \
    --tenon-lower-to-kalgebra=target=m1 \
    '--tenon-kalgebra-pipeline=target=m1 stages=2'
```

这里的 `@tenon.jit` 只生成中间表示和文本。目标名称用于选择编译规则，不会启动设备内核。需要在真机上编译和执行时，请使用 [M1](../../platforms/m1/README.zh.md)、[MI300X](../../platforms/amd/README.zh.md) 或 [Ascend 950DT](../../platforms/ascend_950dt/README.zh.md) 各自的前端。共享教程的目标列表不包含 `ascend_950dt`。

## 检查前端

安装 pytest 后，在同一终端执行 `python -m pytest -q -rs tests/test_dsl_frontend.py`。[测试](../../tests/test_dsl_frontend.py)覆盖中间表示结构、两种写法的输出一致性，以及对不支持表达式的拒绝。可选的解析检查在 `PATH` 中查找 MLIR 18 的 `mlir-opt` 或 `mlir-opt-18`。优化器检查需要 `build/tenon-opt`。缺少工具时会跳过对应检查。
