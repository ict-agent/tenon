[English](README.md) | 中文

# 在 Ascend 950DT 上使用 Tenon

[两个示例](evals/run.py)在单张 950DT 上分别编译和执行带偏置及 GELU 的 BF16 矩阵乘法、因果注意力。输入由示例生成。以下命令均从仓库根目录执行。

## 构建

需要 Linux、Python 3.10 及以上、CMake 3.24 及以上、支持 C++20 的 GCC，以及带开发库和 TableGen 的 LLVM/MLIR 18.1.8。请使用彼此兼容的昇腾驱动、CANN 9.3.0 工具包、PyTorch 和 `torch_npu`。运行时依赖 `ASCEND_HOME_PATH` 下的 AscendCL 头文件和库、`asc/include`、`bin/bisheng` 和 `bin/ld.lld`。前端自带 Triton 风格的语法实现。

加载 CANN 环境并激活 Python 环境。将 `LLVM_DIR` 和 `MLIR_DIR` 分别设为包含 `LLVMConfig.cmake` 和 `MLIRConfig.cmake` 的目录。若采用常见的安装布局，将 `LLVM_PREFIX` 设为安装前缀后执行

```sh
export LLVM_DIR="$LLVM_PREFIX/lib/cmake/llvm"
export MLIR_DIR="$LLVM_PREFIX/lib/cmake/mlir"
python tools/build.py ascend_950dt
```

[构建脚本](../../tools/build.py)会引入 [template/compiler](../../template/compiler) 的共享方言，分别在 `platforms/ascend_950dt/compiler/build` 和 `platforms/ascend_950dt/runtime/build` 构建编译器和运行时。Python JIT 使用 `libTenonAscend950Pipeline.so` 和 `libphylon_ascend950_runtime.so`。若存在匹配的开发头文件，构建时还会生成 PyTorch NPU 异步入队桥接库。MLIR 方言和库接口保留了 Tenon 名称。

## 查看编译结果

通过 `ASCEND_RT_VISIBLE_DEVICES` 选择一张可用的 950DT。示例使用逻辑设备 `npu:0`。

```sh
target=platforms/ascend_950dt
python "$target/evals/run.py" gemm --dump-dir runs/ascend_950dt
python "$target/evals/run.py" attention --dump-dir runs/ascend_950dt
```

矩阵乘法的三个维度均为 4096。注意力的批量为 2，头数为 16，序列长度为 8192，每头维度为 128。示例使用随机种子 42，检查 ACL 派发计数是否增加，同步设备后与 PyTorch 参考实现比较。两个示例的最大绝对误差上限分别为 0.08 和 0.04。

指定 `--dump-dir` 后，示例在派发前保存前端 MLIR（`gemm.mlir` 或 `attention.mlir`）、生成的 `.asc` 源码、`.metadata.json` 和 `.telemetry.json`。数值检查结果以退出状态和终端输出的 JSON 为准。设备二进制缓存默认位于 `~/.cache/phylon/ascend_950dt`。切换工具链时，可用 `PHYLON_950DT_CACHE_DIR` 指定新的缓存目录。

## 比较调度方案

```sh
python platforms/ascend_950dt/evals/eval_gemm_epilogue_case_study_950dt.py
python platforms/ascend_950dt/evals/eval_attention_case_study_950dt.py
```

两个驱动均使用 42、123 和 999 三个随机种子检查数值，预热 15 次，再用 NPU 事件计时 50 次。冷缓存测量会在每次迭代前写入 264 MiB 缓冲区。峰值占比按标称 BF16 峰值 432.54 TFLOP/s 计算。JSON 默认写入 `runs/ascend_950dt/`，也可通过 `--output` 指定文件。重复使用同一路径会覆盖已有结果。

矩阵乘法驱动对[同一份带提示的源码](dsl/kernels/gemm.py)切换编译选项，并与未融合的 PyTorch 实现交替计时。L2 对照在编译器中关闭分块重排。注意力驱动对[同一个因果注意力内核](dsl/kernels/flash_attention.py)比较四种调度。两个驱动均不包含外部基准套件和模型服务集成。

## 源码与适用范围

- [前端](dsl/ascend950triton)检查 Python 语法并将内核降至 TenonHL。[MLIR 编译流程](compiler/lib/Target/Ascend950/TenonAscend950Pipeline.cpp)负责调度并生成设备源码。[源码检查器](verification/ascend950_honeycomb_check.py)必须返回 `ok=True`，[JIT 驱动](dsl/ascend950triton/driver.py)才会将源码交给[运行时](runtime/acl_runtime.cpp)。检查范围包括部分内存、布局和同步规则。该检查无法证明任意输入的功能等价性及访存边界。
- 使用 FX 推理时，将 `platforms/ascend_950dt/dsl` 加入 `PYTHONPATH`，从 [kb_compiler](dsl/kb_compiler.py) 导入 `compile_fx_module`，对参数固定的模型调用 `compile_fx_module(model.eval())`。在 `torch.no_grad()` 下传入 NPU 张量调用返回的函数。只有支持的图模式会降至 [JIT 原语](dsl/kb_primitives.py)。融合的铰链损失仅支持 FP32 输入。此版本移除了直接生成逐点 MLIR 的融合路径和基准专用适配器，不支持训练，也不承诺完整基准覆盖率。
- 此次整理只做了静态检查，尚未验证导出版本的构建和设备执行结果。

## 产物核对

示例用 `--dump-dir` 写出源码和 `<算例名>.artifacts.json`，其中记录各文件的 SHA-256。使用[验证指南](../../template/verification/README.zh.md)中的离线命令检查同一次导出的文件。
