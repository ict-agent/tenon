# HIP on MI300X

[简体中文](README.zh.md)

Use Linux with an MI300X as visible device 0, ROCm with `hipcc`, and a matching ROCm build of PyTorch. Activate a Python 3.10+ environment with development headers. Adjust the [LLVM/MLIR](../../template/compiler/README.md) and ROCm paths for your installation. Run the following commands from the repository root.

```sh
export ROCM_PATH=/opt/rocm
export LLVM_DIR=/usr/lib/llvm-18/lib/cmake/llvm
export MLIR_DIR=/usr/lib/llvm-18/lib/cmake/mlir
python3 -m pip install pybind11
python3 tools/build.py mi300x

example=platforms/amd/evals/bench_general_dsl_flagship_mi300x.py
python3 "$example" gemm --dump-dir out/mi300x
```

The [GEMM example](evals/bench_general_dsl_flagship_mi300x.py) computes A × Bᵀ in FP16 and compares the output with a PyTorch reference. In `out/mi300x/gemm/`, `kernel.hip` is the generated source and `kernel.hsaco` is the code object loaded by the runtime.

## Inspect the assembly

```sh
python3 "$example" attention --dump-dir out/mi300x --check-asm
```

This invokes `hipcc` separately and saves the assembly and resource counts under `out/mi300x/attention/offline/`. See [verification](../../template/verification/README.md) for how to compare the two code objects.

Other examples include `moe`, `sparse`, `mhc` and `conv2d`. Use `all` to run all six.
