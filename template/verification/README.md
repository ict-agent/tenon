# Checking kernels

[简体中文](README.zh.md)

## Check a device dump

Run a [device example](../../platforms/README.md) with `--dump-dir`. On MI300X, add `--check-asm` to generate the offline assembly. You can copy the dump to another machine and run the checker with just Python.

```sh
python3 template/verification/check_dump.py out/m1/gemm/gemm.artifacts.json
```

The [checker](check_dump.py) verifies file hashes and kernel names, then checks the target code.

| Target | Input and checks |
| --- | --- |
| [M1](../../platforms/m1/verification/msl_honeycomb_check.py) | Metal address spaces, threadgroup storage, vector alignment and conditional barriers |
| [MI300X](../../platforms/amd/verification/hip_honeycomb_check.py) | HIP entry point, AMDGCN registers, LDS, spills and writeback. The report also compares the offline and loaded HSACO files. |
| [950DT](../../platforms/ascend_950dt/verification/ascend950_honeycomb_check.py) | AscendC source and launch metadata, local memory allocations, types and synchronization pairs |

## Check a matrix multiply rewrite

Build [tenon-opt](../compiler/README.md), install `z3-solver` and [prepare Lean-MLIR](lean-mlir/README.md). Run from the repository root with a new output directory.

```sh
python3 template/verification/validate_tile.py m1 --shape 64 64 16 \
  --lean-mlir "$LEAN_MLIR_DIR" --out runs/tile-m1
```

[validate_tile.py](validate_tile.py) saves the input MLIR, lowered MLIR and `report.json`. It accepts a single dense `f16_f32` contraction. The Lean model assumes the same update function and traversal order on both sides of the rewrite. Z3 checks that the logical A and B layouts fit their tiles and map distinct coordinates to distinct positions.

Both commands return 0 for a pass, 1 for a failed check, 2 for a skipped or unsupported check and 3 for a tool or input error. A pass covers only the checks listed in the JSON.

See also [AMD Lean models](../../platforms/amd/verification/lean_mlir/README.md) and [archived checks](evidence/README.md).
