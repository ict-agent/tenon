English | [中文](README.zh.md)

# One dense Tenon rewrite in Lean-MLIR

**Status.** Static source review only. Lean has not checked this copy. The example models a single result-producing operation. It does not certify a compiler binary or a device run.

## What the theorem says

[LowerToKAlgebraPass.cpp](../../compiler/lib/Passes/LowerToKAlgebraPass.cpp) constructs `kalgebra.mma_atom` with the original A, B and C operands in order, copies the result type, records `tenon.tile_shape`, then replaces uses of the original `tenon_hl.tile_matmul` result. The [target description](../../compiler/include/tenon-mlir/Target/TargetSpec.h) separately selects the hardware atom.

[TenonTile.lean](TenonTile.lean) models a dense `f16_f32` contraction. M, N and K describe the logical tensor extents. A and B contain opaque 16-bit values, C and D contain 32-bit values. The two operations share a pure update function `fma(a,b,acc)` and visit the K indices in the same order. The source composes those updates, and the target threads the accumulator through them. Induction on the sequence and function extensionality give pointwise equality without assuming associative floating-point addition.

The combined dialect uses the upstream `TyDenote`, `DialectSignature` and `DialectDenote` interfaces. The proposition `TenonTile.Equivalent m n k` compares `Expr.denoteOp` for all typed SSA operands and valuations and every shared update function. Its proposed proof is `TenonTile.dense_rewrite m n k`.

The proof takes the operand correspondence, update function and traversal order as modeling assumptions. It does not parse MLIR or verify the C++ implementation. Actual rounding, instruction selection, masking, layouts, address bounds, synchronization and scheduling need separate evidence. A change to reduction order requires a different argument.

## Check in a prepared checkout

Use [opencompl/lean-mlir](https://github.com/opencompl/lean-mlir/tree/b8c4a771319a044854a4bbb49b8821381ef86ff8) at the commit in [lean-mlir.rev](lean-mlir.rev) with [the pinned toolchain](lean-toolchain). Use its root Lake workspace, locked packages and a prebuilt `LeanMLIR.Framework.Basic` module. This example reuses that Lake environment directly. No upstream sources are bundled.

From the Tenon root, set `LEAN_MLIR_DIR` to the prepared checkout root. Run either command.

```sh
proof=template/verification/lean-mlir
bash "$proof/check.sh" "$LEAN_MLIR_DIR"
bash "$proof/check.sh" "$LEAN_MLIR_DIR" 64 64 16
```

The first command runs `lake env lean` on the source. The second also asks Lean to check the following specialization in the same input.

```lean
example : TenonTile.Equivalent 64 64 16 := TenonTile.dense_rewrite 64 64 16
```

The wrapper checks the Git revision, toolchain file and presence of the upstream module before calling Lean. It relies on the caller to provide an unmodified checkout and matching build products. A zero exit status applies to the Lean statements in this file. Dimensions alone cannot identify a concrete IR pair.
