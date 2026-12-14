# AscendC on Ascend 950DT

[简体中文](README.zh.md)

Use Linux with Python 3.10+, GCC, [LLVM/MLIR](../../template/compiler/README.md), CANN 9.3 and matching builds of PyTorch and `torch_npu`. Load the CANN environment so `ASCEND_HOME_PATH` points to the toolkit. Select a 950DT with `ASCEND_RT_VISIBLE_DEVICES` and run these commands from the repository root.

```sh
python3 tools/build.py ascend_950dt
python3 platforms/ascend_950dt/evals/run.py gemm --dump-dir out/ascend_950dt
```

The [example](evals/run.py) runs a BF16 matrix multiply with bias and GELU. Compare [the Python kernel](dsl/kernels/gemm.py) with `out/ascend_950dt/gemm.asc`. The compiler records its scheduling decisions in `gemm.telemetry.json`. Use `attention` in place of `gemm` for causal attention.

## Compile a PyTorch module

Add `platforms/ascend_950dt/dsl` to `PYTHONPATH`. Given a model and its inputs on the NPU, use the [FX frontend](dsl/kb_compiler.py) for inference with fixed parameters.

```python
import torch
from kb_compiler import compile_fx_module

run = compile_fx_module(model.eval())
with torch.no_grad():
    output = run(*inputs)
```

Only the graph patterns implemented in the frontend are supported. To use a fresh binary cache after changing toolchains, set `PHYLON_950DT_CACHE_DIR` to a new directory.
