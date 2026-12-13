English | [中文](README.zh.md)

# Tenon on AMD Instinct MI300X

The [six examples](evals/bench_general_dsl_flagship_mi300x.py) use explicit Python tile programs. Follow a kernel through [AST lowering](dsl/amd_triton/mlir_ast_lowering.py), the [MLIR pass pipeline](compiler/lib/Passes/AmdMlirBridge.cpp), [HIP translation](compiler/lib/Target/HIP/TenonAmdPipeline.cpp) and [HIP runtime](runtime/hip_runtime.cpp). The runtime uses `hipcc` to build an HSACO code object and loads it through the HIP module API.

## Build

Use Linux with an MI300X visible as device 0, a compatible ROCm driver and development installation, and a matching ROCm build of PyTorch. The driver uses PyTorch's `torch.cuda` interface on ROCm. It checks for `gfx942` before launching.

Build requirements include a C++20 compiler, CMake 3.24 or newer, Python 3.10+ with development headers, pybind11, and corresponding LLVM and MLIR development packages with TableGen. ROCm must provide HIP headers, `libamdhip64` and `hipcc`. Run the commands at the repository root, adjusting the example paths to your installation.

```sh
export ROCM_PATH=/opt/rocm
export LLVM_DIR=/usr/lib/llvm-18/lib/cmake/llvm
export MLIR_DIR=/usr/lib/llvm-18/lib/cmake/mlir
python3 -m pip install pybind11
python3 tools/build.py mi300x
```

CMake resolves `hipcc` at configure time. The driver loads the in-tree extension from `platforms/amd/build/amd_triton/`. No stock Triton installation or external benchmark checkout is needed. This extracted version has only been inspected statically.

## Run and inspect

```sh
python3 platforms/amd/evals/bench_general_dsl_flagship_mi300x.py gemm --dump-dir out/mi300x
python3 platforms/amd/evals/bench_general_dsl_flagship_mi300x.py attention --dump-dir out/mi300x --check-asm
python3 platforms/amd/evals/bench_general_dsl_flagship_mi300x.py all --seed 123
```

| Case | Computation |
|---|---|
| `gemm` | FP16 A × Bᵀ with M = N = K = 4096 |
| `attention` | Causal GQA with 32 query heads, 8 KV heads and sequence length 2048 |
| `moe` | Ragged grouped GEMM for eight experts |
| `sparse` | Causal sliding-window attention with ALiBi and a logit soft cap |
| `mhc` | 20 Sinkhorn iterations on 65,536 FP32 matrices of size 4 × 4 |
| `conv2d` | 3 × 3 convolution with bias on 16 × 128 × 56 × 56 inputs |

Each invocation uses the specified seed (default 42). It checks native HIP dispatch and unexpected PyTorch operations inside the candidate, then compares outputs with PyTorch references computed in FP32. The FP16 cases round the reference to FP16 before comparison. The numbers printed are errors and dispatch counts. The driver does not measure speedups.

With `--dump-dir`, the driver writes `pre.mlir`, `post.mlir`, `kernel.hip`, `telemetry.json` and the runtime's `kernel.hsaco` beneath `<directory>/<case>/`. Reusing a directory overwrites the corresponding files. For a separate offline compilation, `--check-asm` adds an `offline/` subdirectory with the assembly listing, its code object and `resources.json`. The [checker](verification/hip_honeycomb_check.py) inspects register and LDS usage, spills and writeback instructions. Synchronization certification remains `NOT_CHECKED`.

The shared CDNA compiler retains scheduling and translation code for multiple targets. This release exposes MI300X examples and omits task-specific KernelBench drivers, the FX backend, whole-operator DSL shortcuts and external verification services.

## Inspect a saved dump

With `--dump-dir`, the example writes `<case>.artifacts.json` with SHA-256 digests for the emitted files. Use the offline commands in the [verification guide](../../template/verification/README.md) to recheck the same export. See also the [AMD Lean 4 models](verification/lean_mlir/README.md).
