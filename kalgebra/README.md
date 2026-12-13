English | [中文](README.zh.md)

# KAlgebra

The [Python package](kalgebra/) models coordinates, memory layouts, copy plans and matrix multiplication on a CPU. Its only runtime dependency is the Python standard library. From the repository root, set `PYTHONPATH=kalgebra` and import `kalgebra`.

An 8 × 8 row-major matrix split into 4 × 4 tiles keeps its physical addresses. The first index selects a tile and the second selects a position inside that tile.

```python
from kalgebra import row_major, zipped_divide

matrix = row_major((8, 8))
tiles = zipped_divide(matrix, (4, 4))
assert tiles((1, 0), (2, 3)) == matrix(6, 3) == 51
```

See the [layout examples](../tests/test_kalgebra_core.py) for composition and coverage checks. The compiler builds the [MLIR dialect](../template/compiler/include/tenon-mlir/Dialects/KAlgebra/) separately. These CPU calculations make no device performance or certification claims.
