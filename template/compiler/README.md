# Building tenon-opt

[简体中文](README.zh.md)

`tenon-opt` runs Tenon passes on MLIR files. It works without a GPU or NPU.

## Build

Use Python 3.10+, a C++20 compiler, CMake 3.24+ and matching LLVM and MLIR development packages with TableGen. Tenon targets LLVM 18.1.8. Set the two paths to the directories containing `LLVMConfig.cmake` and `MLIRConfig.cmake`. This example uses the Debian package layout. Run it from the repository root.

```sh
export LLVM_DIR=/usr/lib/llvm-18/lib/cmake/llvm
export MLIR_DIR=/usr/lib/llvm-18/lib/cmake/mlir
python3 tools/build.py core
```

## Lower a matrix multiply

```sh
build/tenon-opt template/compiler/test/gemm.mlir \
  --tenon-lower-to-kalgebra=target=m1 \
  '--tenon-kalgebra-pipeline=target=m1 stages=2'
```

The [first pass](lib/Passes/LowerToKAlgebraPass.cpp) lowers `tenon_hl.tile_matmul` to `kalgebra.mma_atom`. The [second](lib/Passes/KAlgebraPipelinePass.cpp) inserts `kalgebra.pipe_sync` around it. Change both occurrences of `m1` to `amd` or `ascend_950dt` and compare the `atom_id` and `sync_kind` attributes with [TargetSpec.h](include/tenon-mlir/Target/TargetSpec.h).

Run `ctest --test-dir build --output-on-failure` for the [IR tests](test/check.cmake). Run `python3 -m pytest -q tests` for the Python suite.
