English | [中文](README.zh.md)

# Verification in Tenon

Start with the [claim map](../../docs/CLAIMS.md) and the [historical reports](evidence/README.md). The new adapters and Lean-MLIR example have received static review only. The commands below describe how to check the exported code independently.

| Question | Input | Scope |
|---|---|---|
| Does a tile rewrite preserve its logical result? | A pair of complete MLIR modules in a restricted form | The [Lean-MLIR model](lean-mlir/README.md) assumes a shared update function and traversal order |
| Does each logical element fit its layout? | Two static operand charts | Z3 checks the capacity and injectivity of the A and B maps |
| Which constraints hold on emitted code? | Source, compiler metadata and optionally offline assembly from a device example | [Per-platform checks](check_dump.py) cover recognized structures and resource declarations |
| What assumptions support an individual theorem? | [Standalone AMD Lean 4 library](../../platforms/amd/verification/lean_mlir/README.md) | 62 public declarations, 42 archived axiom reports. The library uses Lean core independently of upstream Lean-MLIR |

## Check a shared pass

Work from the repository root. Follow the [build guide](../../README.md) for the shared optimizer. Use Python 3.10+, `z3-solver` and a [prepared Lean-MLIR checkout](lean-mlir/README.md) at `LEAN_MLIR_DIR`. The AMD library has a separate Lean toolchain.

```sh
python3 tools/build.py core
python3 template/verification/validate_tile.py m1 --shape 64 64 16 \
  --lean-mlir "$LEAN_MLIR_DIR" --out runs/tile-m1
```

The [driver](validate_tile.py) generates a function containing one dense `tenon_hl.tile_matmul`, applies [LowerToKAlgebraPass](../compiler/lib/Passes/LowerToKAlgebraPass.cpp) and saves `before.mlir`, `after.mlir` and `report.json`. Choose a new output directory for each invocation. The other target names are `amd` and `ascend_950dt`. Supply `--before FILE --after FILE` together to check an existing pair.

1. The driver compares the generic MLIR printer output for each entire module with a target-specific template. It accepts one pure function named `@dense`, three operands, `f16_f32` data and full hardware tiles. The comparison includes operand order, shapes, result uses, layouts and atom attributes. Extra operations or attributes cause abstention. Parse errors are reported separately.
2. The wrapper instantiates `TenonTile.dense_rewrite` using M, N and K. Lean-MLIR compares two typed SSA expressions for every valuation under [the stated semantics](lean-mlir/TenonTile.lean). The MLIR parser and printer, target descriptions and correspondence to the model remain trusted. The theorem does not cover arbitrary C++ pass behavior, floating-point reassociation or device instruction semantics.
3. For each operand, the driver models the [layout formulas](../../kalgebra/kalgebra/layout.py) with unsigned 32-bit bit-vectors. It checks byte positions against widened 64-bit arithmetic and asks whether distinct in-tile coordinates can coincide. Each chart starts at zero, has a capacity derived from its pitch and uses two-byte elements. A satisfiable violation includes witness coordinates. The model excludes global pointer arithmetic, masked tails, physical Ascend fractal layouts and actual runtime allocations.

## Inspect device output

The device examples write a [SHA-256 manifest](tenon_artifacts.py) with `--dump-dir`. Use the three GEMM commands in the main guide and add `--check-asm` when exporting on MI300X. Reading a completed dump requires only the Python standard library and this source tree.

```sh
python3 template/verification/check_dump.py out/m1/gemm/gemm.artifacts.json
python3 template/verification/check_dump.py out/mi300x/gemm/gemm.artifacts.json
python3 template/verification/check_dump.py out/ascend_950dt/gemm.artifacts.json
```

- [M1 Max](../../platforms/m1/verification/msl_honeycomb_check.py) checks the Metal entry, address spaces, static threadgroup allocations, vector alignment and selected conditional barriers. The example runs these source checks after dispatch.
- [MI300X](../../platforms/amd/verification/hip_honeycomb_check.py) checks the HIP entry, a single AMDHSA descriptor, LDS, registers, spill metadata and writeback instruction presence. Incomplete resource metadata cannot pass. The offline HSACO and the file loaded at runtime have separate hashes and an explicit byte comparison. Offline assembly does not establish synchronization correctness of the loaded binary.
- [950DT](../../platforms/ascend_950dt/verification/ascend950_honeycomb_check.py) checks the AscendC entry and metadata, recognized UB, L1 and L0 allocations, types and synchronization pairs. The JIT requires a positive `ok` before loading. Unknown array types and dimensions are reported separately. Matching counts do not prove ordering on every path.

Hashes detect changes to the file set or contents relative to the manifest. They do not establish trust in the compiler. The report treats numerical parity, translation validation and synchronization proofs as separate questions.

## Interpret the result

Both drivers emit JSON. Exit 0 means `PASS` for the specified scope only. Exit 1 means `FAIL` for a witness or a known violation. Exit 2 means `ABSTAIN` for an unsupported model or `NOT_CHECKED` for a missing check. Exit 3 means `ERROR`, for example a digest mismatch or failed tool invocation. Individual obligations retain their own status. [Regression cases](../../tests/test_verification.py) cover artifact binding, incomplete evidence and layout properties.

The archive lacks individual input pairs and results for all eight targets, the complete per-access bounds claims and the 13 reported algebraic rejections. The examples here support narrower statements.
