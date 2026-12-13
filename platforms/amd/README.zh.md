[English](README.md) | 中文

# AMD Instinct MI300X 上的 Tenon

[六个示例](evals/bench_general_dsl_flagship_mi300x.py) 用 Python 显式表达分块计算。可以沿着 [AST 前端](dsl/amd_triton/mlir_ast_lowering.py)、[MLIR 优化流程](compiler/lib/Passes/AmdMlirBridge.cpp)、[HIP 代码生成](compiler/lib/Target/HIP/TenonAmdPipeline.cpp) 和 [HIP 运行时](runtime/hip_runtime.cpp) 查看内核如何编译和执行。运行时调用 `hipcc` 生成 HSACO 代码对象，再通过 HIP 模块接口加载。

## 构建

在 Linux 上将 MI300X 设为首个可见设备，安装匹配的 ROCm 驱动、开发包和 ROCm 版 PyTorch。驱动通过 PyTorch 的 `torch.cuda` 接口访问 ROCm 设备，执行前会核对架构为 `gfx942`。

构建需要 C++20 编译器、CMake 3.24 或更新版本、带开发头文件的 Python 3.10+、pybind11，以及版本匹配且包含 TableGen 的 LLVM 与 MLIR 开发包。ROCm 需要提供 HIP 头文件、`libamdhip64` 和 `hipcc`。以下命令从仓库根目录执行，环境变量按本机安装位置调整。

```sh
export ROCM_PATH=/opt/rocm
export LLVM_DIR=/usr/lib/llvm-18/lib/cmake/llvm
export MLIR_DIR=/usr/lib/llvm-18/lib/cmake/mlir
python3 -m pip install pybind11
python3 tools/build.py mi300x
```

CMake 在配置时定位 `hipcc`。示例从 `platforms/amd/build/amd_triton/` 加载本地扩展，无需另装 Triton 或下载外部评测仓库。这份整理版目前只做过静态检查。

## 运行和查看产物

```sh
python3 platforms/amd/evals/bench_general_dsl_flagship_mi300x.py gemm --dump-dir out/mi300x
python3 platforms/amd/evals/bench_general_dsl_flagship_mi300x.py attention --dump-dir out/mi300x --check-asm
python3 platforms/amd/evals/bench_general_dsl_flagship_mi300x.py all --seed 123
```

| 示例 | 计算内容 |
|---|---|
| `gemm` | FP16 矩阵乘 A × Bᵀ，M = N = K = 4096 |
| `attention` | 因果分组查询注意力，32 个查询头、8 个 KV 头，序列长度 2048 |
| `moe` | 八个专家的分组矩阵乘，各组 token 数量不同 |
| `sparse` | 含 ALiBi 和分数软截断的因果滑窗注意力 |
| `mhc` | 对 65,536 个 4 × 4 的 FP32 矩阵执行 20 次 Sinkhorn 迭代 |
| `conv2d` | 对 16 × 128 × 56 × 56 的输入执行含偏置的 3 × 3 卷积 |

每次调用使用一个随机种子，默认为 42。驱动核对原生 HIP 调度次数，检查候选实现中是否出现额外的 PyTorch 计算，再与 PyTorch 的 FP32 参考计算比较。FP16 示例先把参考输出转换为 FP16。驱动报告数值误差和调度次数，不测量加速比。

指定 `--dump-dir` 后，驱动在 `<目录>/<示例名>/` 下写入 `pre.mlir`、`post.mlir`、`kernel.hip`、`telemetry.json` 和运行时加载的 `kernel.hsaco`。重复使用同一目录会覆盖对应文件。加上 `--check-asm` 会单独离线编译，在 `offline/` 子目录保存汇编、对应代码对象和 `resources.json`。[检查器](verification/hip_honeycomb_check.py) 检查寄存器、LDS 用量、溢出及写回指令。同步证明状态保留为 `NOT_CHECKED`。

共享 CDNA 编译器保留了面向不同设备的调度和代码生成实现。发布包仅提供 MI300X 示例，省略逐题 KernelBench 驱动、FX 后端、整算子 DSL 宏和外部验证服务。

## 产物核对

示例用 `--dump-dir` 写出源码和 `<算例名>.artifacts.json`，其中记录各文件的 SHA-256。使用[验证指南](../../template/verification/README.zh.md)中的离线命令检查同一次导出的文件。另见 [AMD Lean 4 模型](verification/lean_mlir/README.zh.md)。
