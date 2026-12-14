# 用 Lean-MLIR 表达稠密矩阵乘

[English](README.md)

[TenonTile.lean](TenonTile.lean) 为 [LowerToKAlgebraPass](../../compiler/lib/Passes/LowerToKAlgebraPass.cpp) 中从 `tenon_hl.tile_matmul` 到 `kalgebra.mma_atom` 的改写建模。两侧须使用相同的操作数、累加更新函数和 K 维遍历顺序。定理只比较更新后的结果，未涉及内存布局或硬件指令的舍入行为。

使用[固定提交](lean-mlir.rev)的 [Lean-MLIR](https://github.com/opencompl/lean-mlir/tree/b8c4a771319a044854a4bbb49b8821381ef86ff8) 和相应的 [Lean 工具链](lean-toolchain)。将 `LEAN_MLIR_DIR` 指向上游仓库根目录，在那里构建 `LeanMLIR.Framework.Basic`。回到 Tenon 根目录运行以下命令。

```sh
bash template/verification/lean-mlir/check.sh "$LEAN_MLIR_DIR"
```

在命令末尾加 `64 64 16` 可将 `TenonTile.dense_rewrite` 实例化为指定尺寸。检查[具体的 IR 对](../README.zh.md)时用 `validate_tile.py`。
