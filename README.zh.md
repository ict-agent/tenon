[English](README.md) | 中文

# Tenon

Tenon 把 Python 中显式编写的分块内核编译到 Apple M1 Max、AMD Instinct MI300X 和华为 Ascend 950DT。三个后端共享 MLIR 方言和通用优化 pass，各自实现前端、调度、代码生成和运行时。

[浏览编译器结果](docs/PERFORMANCE_REPORT.html) · [查看实验记录说明](benchmarks/README.zh.md) · [阅读共享 DSL 示例](template/dsl/README.zh.md)

[论文主张与实现](docs/CLAIMS.zh.md) · [验证指南](template/verification/README.zh.md) · [MIT 许可证](LICENSE)

## 先看已有结果

用浏览器打开 `docs/PERFORMANCE_REPORT.html`，选择中文，切换设备后展开算例，可以查看日志中保存的启动参数、代码生成信息或逐项 pass 决策。页面离线可用，无需安装 Python 或设备环境。

| 平台 | 历史输入示例 | 耗时 | 吞吐量 | 日志记录的后端路径 |
|---|---|---:|---:|---|
| [M1 Max](platforms/m1/README.zh.md) | 4096³ FP32 GEMM | 16.8794 ms | 8.142 TFLOP/s | `gemm_dot_mma2_sgmm` |
| [MI300X](platforms/amd/README.zh.md) | 4096³ FP16 GEMM | 0.3648 ms | 376.75 TFLOP/s | `hip_mfma_16x16x16_kp2_cdna3_wide` |
| [950DT](platforms/ascend_950dt/README.zh.md) | 4096³ BF16 GEMM | 0.32455 ms | 423.48 TFLOP/s | `asc950_cube_pure_bf16_f32` |

三行分别展示各平台编译器选择的实现，精度和计时方法各异。查看 [68 行结果表](benchmarks/flagship.csv) 的 `record` 列即可定位原始测量对应的 JSON。[冻结配置](benchmarks/frozen.json) 区分日志实录与当时驱动的默认参数。[记录索引](benchmarks/index.json) 列出文件来源、删去的字段与校验值。日志存放在各平台自己的 `results/` 下，部分 JSON 采用 gzip 压缩。

## 编译一个算例

先按上表中的平台链接准备独立的设备环境。共享编译器需要 CMake 3.24 或更新版本、支持 C++20 的编译器，以及含 TableGen 的 LLVM/MLIR 开发包。参考版本为 LLVM 18.1.8。将 `LLVM_DIR` 和 `MLIR_DIR` 分别指向对应 CMake 配置文件所在的目录。

从仓库根目录选择**一组**命令。第一条在源码树内构建该平台的编译器和运行时，第二条用生成的输入做数值检查，并导出目标源码和编译记录。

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

### 华为 Ascend 950DT · CANN

```sh
python3 tools/build.py ascend_950dt
python3 platforms/ascend_950dt/evals/run.py gemm --dump-dir out/ascend_950dt
```

## 无设备时查看中间表示

[Python 参考前端](template/dsl/README.zh.md) 可以输出 TenonHL。[KAlgebra 参考包](kalgebra/README.zh.md) 用 CPU 计算地址映射和分块布局。下面的命令可单独查看 C++ 优化器如何处理矩阵乘。

```sh
python3 tools/build.py core
build/tenon-opt template/compiler/test/gemm.mlir \
  --tenon-lower-to-kalgebra=target=m1 \
  '--tenon-kalgebra-pipeline=target=m1 stages=2'
ctest --test-dir build --output-on-failure
python3 -m pytest -q tests
```

最后一条需要安装 pytest。优化器示例把分块矩阵乘降到矩阵指令并插入同步。各设备 JIT 还会使用平台自己的 MLIR 操作和发射路径，详见[共享编译器说明](template/compiler/README.zh.md)。

## 覆盖范围

算例从显式内核开始。950DT 还提供部分推理图的 FX 降级。归档日志覆盖了更多工作负载，包括 KernelBench L1 和 L2。完整历史评测环境、模型服务接入和自动演化系统不在本版范围内。

导出副本仅经过静态检查，尚未重新构建和上卡。页面数据来自历史记录。[实验记录说明](benchmarks/README.zh.md) 列出缺失的检查与计时配对。为了兼容已有记录，旧版字段、库符号和环境变量保留原名。

## 验证与许可

[验证指南](template/verification/README.zh.md)说明如何复核共享矩阵乘改写和各平台的产物清单。MI300X 如需离线汇编，请给上面的示例加 `--check-asm`。[已有报告](template/verification/evidence/README.zh.md)和本次新增的检查入口分开记录。

Tenon 采用 [MIT 许可证](LICENSE)。外部依赖沿用各自的许可。

Copyright (c) 2026 SKLP, Institute of Computing Technology, CAS
