English | [中文](README.zh.md)

# Shared MLIR compiler

[TenonHL](include/tenon-mlir/Dialects/TenonHL/TenonHLDialect.td) represents tensor and memory operations, control-flow contracts and tile metadata. [KAlgebra](include/tenon-mlir/Dialects/KAlgebra/KAlgebraDialect.td) describes layout maps, swizzles, matrix atoms, copies, synchronization and reductions. [TargetSpec](include/tenon-mlir/Target/TargetSpec.h) supplies instruction and memory constraints. Some shared profiles describe additional targets. The device backends in this distribution are M1 Max, MI300X and 950DT.

The [optimizer](tools/tenon-opt.cpp) registers [seven passes](lib/Passes/RegisterPasses.cpp). In the [GEMM walkthrough](../../README.md), the first pass turns `tenon_hl.tile_matmul` into layout operations and a `kalgebra.mma_atom`. The second assigns stages and places `kalgebra.pipe_sync` around the atom. Try the same two options with target `amd` and `ascend_950dt` to inspect MFMA and Cube instruction selection.

The [checks](test/check.cmake) cover three positive examples, an invalid XOR layout and a mismatched synchronization kind. These checks apply to shared IR. To see a device kernel generated from Python, use the platform driver and inspect its dump. In particular, a `tenon_hl.dot` in a loop may be recognized and translated by a target pass directly.
