# KAlgebra 布局

[English](README.md)

布局把坐标映射到内存偏移量。将一个 8 × 8 的行主序矩阵分成 4 × 4 的块，可以用两种坐标找到同一个元素。

```sh
PYTHONPATH=kalgebra python3 - <<'PY'
from kalgebra import row_major, zipped_divide

matrix = row_major((8, 8))
tiles = zipped_divide(matrix, (4, 4))
assert tiles((1, 0), (2, 3)) == matrix(6, 3) == 51
PY
```

块 `(1, 0)` 的起点是第 4 行、第 0 列，行列都从 0 开始计数。往下两行、往右三列，得到偏移量 `6 * 8 + 3`。

Python 实现见 [layout.py](kalgebra/layout.py)，更多示例见[布局测试](../tests/test_kalgebra_core.py)。
