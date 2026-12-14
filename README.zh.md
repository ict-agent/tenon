# Tenon

[English](README.md)

Tenon 将用 Python 编写的分块内核编译成 Metal、HIP 或 AscendC 代码。三个后端共享 MLIR 方言和通用优化，各自实现调度器和运行时。

## 先看一段矩阵乘的中间表示

只需要 Python 3.10 或更高版本。参考前端可以直接输出 MLIR，无需构建 LLVM 或安装设备 SDK。

```sh
git clone https://github.com/ict-agent/tenon.git
cd tenon
PYTHONPATH=template/dsl python3 - <<'PY'
from tenon_dsl.examples import gemm_kernel

print(gemm_kernel.to_mlir())
PY
```

[矩阵乘示例](template/dsl/tenon_dsl/examples.py)的循环每轮将一个 64 × 16 的块与一个 16 × 64 的块相乘。对应的 `tenon_hl.tile_matmul` 在 `scf.for` 循环体内。把调用改成 `gemm_kernel.to_mlir(BLOCK_K=32)`，再看这段循环。每轮沿 K 维处理的元素数翻倍，迭代次数减半。

## 在设备上运行

各设备有独立的 Python JIT。点击设备名查看构建和运行步骤。

| 构建指南 | 后端 | Python | 示例 |
| --- | --- | --- | --- |
| [Apple M1 Max](platforms/m1/README.zh.md) | Metal | [`m1triton`](platforms/m1/dsl/m1triton/) | [内核源码](platforms/m1/evals/bench_general_dsl_flagship.py) |
| [AMD Instinct MI300X](platforms/amd/README.zh.md) | HIP (gfx942) | [`amd_triton`](platforms/amd/dsl/amd_triton/) | [内核源码](platforms/amd/evals/bench_general_dsl_flagship_mi300x.py) |
| [华为昇腾 950DT](platforms/ascend_950dt/README.zh.md) | AscendC | [`ascend950triton`](platforms/ascend_950dt/dsl/ascend950triton/) | [内核源码](platforms/ascend_950dt/evals/run.py) |

## 开发编译器

- [用参考前端编写分块内核](template/dsl/README.zh.md)，对比 Triton 和 TileLang 两种写法。
- [构建 tenon-opt](template/compiler/README.zh.md)，查看矩阵乘如何降到 [KAlgebra](kalgebra/README.zh.md)。
- [检查一次 IR 改写或设备编译产物](template/verification/README.zh.md)。

[MIT 许可证](LICENSE)
