# Tenon

[简体中文](README.zh.md)

Tenon compiles tiled Python kernels to Metal, HIP, and AscendC. The backends share MLIR dialects and passes, with a separate scheduler and runtime for each device.

## Try the frontend

The reference frontend needs only Python 3.10 or later. You can inspect the IR without building LLVM or installing a device SDK.

```sh
git clone https://github.com/ict-agent/tenon.git
cd tenon
PYTHONPATH=template/dsl python3 - <<'PY'
from tenon_dsl.examples import gemm_kernel

print(gemm_kernel.to_mlir())
PY
```

In the [GEMM kernel](template/dsl/tenon_dsl/examples.py), each iteration of the loop multiplies a 64 × 16 tile by a 16 × 64 tile. Look for `tenon_hl.tile_matmul` inside `scf.for`. Change the call to `gemm_kernel.to_mlir(BLOCK_K=32)` to double the tile depth and halve the iteration count.

## Run on hardware

Each device has its own Python JIT. Follow the build guide for your hardware.

| Build guide | Backend | Python | Examples |
| --- | --- | --- | --- |
| [Apple M1 Max](platforms/m1/README.md) | Metal | [`m1triton`](platforms/m1/dsl/m1triton/) | [Kernels](platforms/m1/evals/bench_general_dsl_flagship.py) |
| [AMD Instinct MI300X](platforms/amd/README.md) | HIP (gfx942) | [`amd_triton`](platforms/amd/dsl/amd_triton/) | [Kernels](platforms/amd/evals/bench_general_dsl_flagship_mi300x.py) |
| [Huawei Ascend 950DT](platforms/ascend_950dt/README.md) | AscendC | [`ascend950triton`](platforms/ascend_950dt/dsl/ascend950triton/) | [Kernels](platforms/ascend_950dt/evals/run.py) |

## Compiler development

- [Write a tiled kernel](template/dsl/README.md) using the Triton or TileLang syntax supported by the reference frontend.
- [Build tenon-opt](template/compiler/README.md) and inspect how a matrix multiply lowers to [KAlgebra](kalgebra/README.md).
- [Check a rewrite or a compiled kernel](template/verification/README.md).

[MIT License](LICENSE)
