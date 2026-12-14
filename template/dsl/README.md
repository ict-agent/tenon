# Writing a tile kernel

[简体中文](README.zh.md)

The reference frontend reads Python source with `inspect.getsource`. Save this example as `tile.py` so the compiler can read the function body.

```python
import tenon_dsl as tenon
import tenon_dsl.language as tl

@tenon.jit
def matmul(A, B, C):
    a = tl.load(A, shape=(64, 16), dtype=tl.float16)
    b = tl.load(B, shape=(16, 64), dtype=tl.float16)
    c = tl.dot(a, b)
    tl.store(C, c)

print(matmul.to_mlir())
```

Run `PYTHONPATH=template/dsl python3 tile.py` from the repository root. The result type is `tensor<64x64xf32>`. Try changing the shape of B to `(32, 64)`. The frontend rejects the multiply because the inner dimensions differ.

## Compare frontends

[examples.py](tenon_dsl/examples.py) implements the same tiled GEMM with Triton-style loads and TileLang-style copies. Give the two kernels the same function name to compare their output.

```sh
PYTHONPATH=template/dsl python3 - <<'PY'
from tenon_dsl.examples import gemm_kernel, tilelang_gemm_kernel

a = gemm_kernel.to_mlir(func_name="gemm")
b = tilelang_gemm_kernel.to_mlir(func_name="gemm")
assert a == b
PY
```

Use [tenon-opt](../compiler/README.md) to transform the IR or a [device backend](../../platforms/README.md) to run a kernel.
