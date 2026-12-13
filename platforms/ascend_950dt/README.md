English | [中文](README.zh.md)

# Tenon on Ascend 950DT

[Two examples](evals/run.py) compile and launch BF16 GEMM with bias and GELU, or causal attention, on one 950DT. The examples use generated inputs. Run all commands below from the repository root.

## Build

Use Linux, Python 3.10 or newer, CMake 3.24 or newer, a C++20 GCC toolchain and LLVM/MLIR 18.1.8 with the development libraries and TableGen. Install the matching Ascend driver, CANN 9.3.0 toolkit, PyTorch and `torch_npu` from your platform distribution. The runtime needs AscendCL headers and libraries, `asc/include`, `bin/bisheng` and `bin/ld.lld` under `ASCEND_HOME_PATH`. The frontend provides its own Triton-style syntax.

Load the CANN environment and activate the Python environment. Set `LLVM_DIR` and `MLIR_DIR` to the directories containing `LLVMConfig.cmake` and `MLIRConfig.cmake`. For a common LLVM installation layout, set `LLVM_PREFIX` to the installation prefix and run

```sh
export LLVM_DIR="$LLVM_PREFIX/lib/cmake/llvm"
export MLIR_DIR="$LLVM_PREFIX/lib/cmake/mlir"
python tools/build.py ascend_950dt
```

The [build helper](../../tools/build.py) builds the shared dialects from [template/compiler](../../template/compiler), the target compiler in `platforms/ascend_950dt/compiler/build`, and the native runtime in `platforms/ascend_950dt/runtime/build`. The Python JIT uses `libTenonAscend950Pipeline.so` and `libphylon_ascend950_runtime.so`. An optional PyTorch NPU enqueue bridge is built when the matching development headers are available. The internal Tenon names identify the MLIR dialect and library ABI.

## Inspect a kernel

Select one available 950DT using `ASCEND_RT_VISIBLE_DEVICES`. The examples use logical device `npu:0`.

```sh
target=platforms/ascend_950dt
python "$target/evals/run.py" gemm --dump-dir runs/ascend_950dt
python "$target/evals/run.py" attention --dump-dir runs/ascend_950dt
```

The GEMM dimensions are 4096 × 4096 × 4096. Attention uses two batches, 16 heads, 8192 tokens and a head dimension of 128. Each example uses seed 42, checks that the ACL dispatch count increases, synchronizes the device, and compares the output with a PyTorch reference. The maximum absolute error limits are 0.08 and 0.04 respectively.

The optional dump contains frontend MLIR (`gemm.mlir` or `attention.mlir`), emitted `.asc` source, `.metadata.json` and `.telemetry.json`. It is written before launch. Check the exit status and the output JSON for the numerical result. The device binary cache defaults to `~/.cache/phylon/ascend_950dt`. Set `PHYLON_950DT_CACHE_DIR` to a fresh directory when changing toolchains.

## Compare schedules

```sh
python platforms/ascend_950dt/evals/eval_gemm_epilogue_case_study_950dt.py
python platforms/ascend_950dt/evals/eval_attention_case_study_950dt.py
```

Each driver checks seeds 42, 123 and 999, then times 50 iterations after 15 warmups using NPU events. Cold-cache measurements touch a 264 MiB buffer before each iteration. Percentages use the nominal BF16 peak of 432.54 TFLOP/s. The drivers write fresh JSON to `runs/ascend_950dt/` or the file specified by `--output`. Reusing a path replaces its previous output.

The GEMM study varies compiler options on the [same annotated source](dsl/kernels/gemm.py) and times an unfused PyTorch reference. The L2 comparison disables swizzling in the compiler. The attention study varies four schedules on the [same causal kernel](dsl/kernels/flash_attention.py). External benchmark suites and model-serving integrations are outside the scope of these drivers.

## Source and limits

- The [frontend](dsl/ascend950triton) checks Python syntax and lowers the kernel into TenonHL. The [MLIR pipeline](compiler/lib/Target/Ascend950/TenonAscend950Pipeline.cpp) schedules and emits device source. The [source checker](verification/ascend950_honeycomb_check.py) must return `ok=True` before the [JIT driver](dsl/ascend950triton/driver.py) can pass the source to the [runtime](runtime/acl_runtime.cpp). Its checks cover selected memory, layout and synchronization rules. Full functional equivalence and bounds for arbitrary inputs remain unproven.
- For FX inference, add `platforms/ascend_950dt/dsl` to `PYTHONPATH`, import `compile_fx_module` from [kb_compiler](dsl/kb_compiler.py), and call `compile_fx_module(model.eval())` on a fixed-parameter model. Call the result under `torch.no_grad()` with NPU inputs. Only supported graph patterns lower to the [JIT primitives](dsl/kb_primitives.py). This subset omits direct pointwise MLIR synthesis and the benchmark-specific adapters. Fused hinge loss requires FP32 inputs. Training and full benchmark coverage are outside its scope.
- The packaged source has undergone static review only. The build and device results of this extracted version have not been verified.

## Inspect a saved dump

With `--dump-dir`, the example writes `<case>.artifacts.json` with SHA-256 digests for the emitted files. Use the offline commands in the [verification guide](../../template/verification/README.md) to recheck the same export.
