# KAlgebra layouts

[简体中文](README.zh.md)

A layout maps a coordinate to its offset in memory. Split an 8 × 8 row-major matrix into 4 × 4 tiles and look up the same element two ways.

```sh
PYTHONPATH=kalgebra python3 - <<'PY'
from kalgebra import row_major, zipped_divide

matrix = row_major((8, 8))
tiles = zipped_divide(matrix, (4, 4))
assert tiles((1, 0), (2, 3)) == matrix(6, 3) == 51
PY
```

The tile at `(1, 0)` starts at row 4, column 0. Moving down two rows and right three columns gives offset `6 * 8 + 3`.

See [layout.py](kalgebra/layout.py) for the Python implementation and [the layout tests](../tests/test_kalgebra_core.py) for more examples.
