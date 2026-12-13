[English](README.md) | 中文

# KAlgebra

[Python 包](kalgebra/) 用 CPU 表达坐标、内存布局、复制计划和矩阵乘，只依赖 Python 标准库。在仓库根目录设置 `PYTHONPATH=kalgebra` 即可导入 `kalgebra`。

将 8 × 8 的行主序矩阵划分成 4 × 4 的块后，同一元素的物理地址保持不变。第一个坐标选择块，第二个坐标选择块内位置。

```python
from kalgebra import row_major, zipped_divide

matrix = row_major((8, 8))
tiles = zipped_divide(matrix, (4, 4))
assert tiles((1, 0), (2, 3)) == matrix(6, 3) == 51
```

[布局示例](../tests/test_kalgebra_core.py) 覆盖组合和完整性检查。编译器单独构建 [MLIR 方言](../template/compiler/include/tenon-mlir/Dialects/KAlgebra/)。CPU 计算的结果仅用于核对代数语义。
