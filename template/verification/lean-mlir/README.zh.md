[English](README.md) | 中文

# 用 Lean-MLIR 描述一条 Tenon 稠密矩阵改写

**当前状态**　只做了源码静态核对，尚未用 Lean 检查这份文件。示例只对单个操作的返回值建模，不能据此判断编译器二进制或设备运行是否正确。

## 命题的范围

[LowerToKAlgebraPass.cpp](../../compiler/lib/Passes/LowerToKAlgebraPass.cpp) 按原顺序将 A、B、C 传给 `kalgebra.mma_atom`，沿用结果类型并记录 `tenon.tile_shape`，随后用新结果替换对 `tenon_hl.tile_matmul` 结果的引用。硬件指令块由[目标描述](../../compiler/include/tenon-mlir/Target/TargetSpec.h)另行选择。

[TenonTile.lean](TenonTile.lean) 对稠密 `f16_f32` 矩阵乘加建模。M、N、K 表示逻辑张量维度。A 和 B 的元素用 16 位数据表示，C 和 D 的元素用 32 位数据表示。模型要求两个操作使用相同的纯函数 `fma(a,b,acc)`，并按相同顺序访问 K 维坐标。源操作先组合更新函数再作用于初始值，目标操作逐项更新累加器。证明按更新序列归纳，再用函数外延性得到各输出位置的等价性，无需假设浮点加法满足结合律。

示例用上游的 `TyDenote`、`DialectSignature` 和 `DialectDenote` 在同一方言中定义两个操作。命题 `TenonTile.Equivalent m n k` 比较两侧的 `Expr.denoteOp`，量化所有类型正确的 SSA 操作数、赋值和共用的更新函数。对应的证明项是 `TenonTile.dense_rewrite m n k`。

操作数对应关系、更新函数和遍历顺序是建模前提。Lean 文件不读取 MLIR，也不核验 C++ 实现。实际舍入、指令选择、掩码、布局、地址边界、同步和调度都需要单独的证据。若实际指令改变了归约次序，需另行论证。

## 使用已准备好的上游环境

使用 [opencompl/lean-mlir](https://github.com/opencompl/lean-mlir/tree/b8c4a771319a044854a4bbb49b8821381ef86ff8) 在 [lean-mlir.rev](lean-mlir.rev) 指定的提交及[固定工具链](lean-toolchain)。上游仓库根目录的 Lake 环境需要具备其锁定的依赖和已构建的 `LeanMLIR.Framework.Basic` 模块。本示例直接复用这个环境，不随包分发上游代码。

在 Tenon 根目录将 `LEAN_MLIR_DIR` 设为已准备好的上游仓库根路径。以下命令任选其一。

```sh
proof=template/verification/lean-mlir
bash "$proof/check.sh" "$LEAN_MLIR_DIR"
bash "$proof/check.sh" "$LEAN_MLIR_DIR" 64 64 16
```

第一条调用 `lake env lean` 检查通用命题。第二条在同一份输入末尾追加以下具体尺寸的命题。

```lean
example : TenonTile.Equivalent 64 64 16 := TenonTile.dense_rewrite 64 64 16
```

脚本在调用 Lean 前核对 Git 提交、工具链文件和上游模块是否存在。调用方需保证上游工作树未修改且构建产物匹配。退出码为零只说明 Lean 接受了这份文件中的命题。仅凭尺寸无法识别一对实际 IR。
