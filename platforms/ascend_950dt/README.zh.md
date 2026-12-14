# 在昇腾 950DT 上运行 AscendC 内核

[English](README.md)

在 Linux 上准备 Python 3.10+、GCC、[LLVM/MLIR](../../template/compiler/README.zh.md)、CANN 9.3，以及版本匹配的 PyTorch 和 `torch_npu`。加载 CANN 环境，确认 `ASCEND_HOME_PATH` 指向工具包目录。用 `ASCEND_RT_VISIBLE_DEVICES` 选择一张 950DT，在仓库根目录执行以下命令。

```sh
python3 tools/build.py ascend_950dt
python3 platforms/ascend_950dt/evals/run.py gemm --dump-dir out/ascend_950dt
```

[示例](evals/run.py)运行融合偏置和 GELU 的 BF16 矩阵乘。对照 [Python 内核](dsl/kernels/gemm.py)和生成的 `out/ascend_950dt/gemm.asc`，可以在同目录的 `gemm.telemetry.json` 中找到调度决策。把 `gemm` 换成 `attention` 即可运行因果注意力。

## 编译 PyTorch 模块

将 `platforms/ascend_950dt/dsl` 加入 `PYTHONPATH`，把模型和输入放到 NPU 上。对于参数固定的推理模型，可以调用 [FX 前端](dsl/kb_compiler.py)。

```python
import torch
from kb_compiler import compile_fx_module

run = compile_fx_module(model.eval())
with torch.no_grad():
    output = run(*inputs)
```

支持的图模式以 FX 前端的实现为准。更换工具链后，可将 `PHYLON_950DT_CACHE_DIR` 指向新目录，避免复用旧二进制。
