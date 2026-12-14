# Dense matrix multiplication in Lean-MLIR

[简体中文](README.zh.md)

[TenonTile.lean](TenonTile.lean) models the rewrite from `tenon_hl.tile_matmul` to `kalgebra.mma_atom` in [LowerToKAlgebraPass](../../compiler/lib/Passes/LowerToKAlgebraPass.cpp). Both operations must use the same operands, accumulator update and K traversal order. The theorem concerns the result of those updates. Memory layout and instruction rounding are outside the model.

Use [Lean-MLIR](https://github.com/opencompl/lean-mlir/tree/b8c4a771319a044854a4bbb49b8821381ef86ff8) at the [pinned revision](lean-mlir.rev) with the matching [Lean toolchain](lean-toolchain). Set `LEAN_MLIR_DIR` to the checkout root and build `LeanMLIR.Framework.Basic` there. Run the check from the Tenon root.

```sh
bash template/verification/lean-mlir/check.sh "$LEAN_MLIR_DIR"
```

Append `64 64 16` to instantiate `TenonTile.dense_rewrite` at those dimensions. To check a [concrete IR pair](../README.md), use `validate_tile.py`.
