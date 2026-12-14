# 编写分块内核

[English](README.md)

参考前端通过 `inspect.getsource` 读取 Python 函数体。先将下面的例子保存为 `tile.py`。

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

在仓库根目录运行 `PYTHONPATH=template/dsl python3 tile.py`，输出中矩阵乘的结果类型是 `tensor<64x64xf32>`。试着把 B 的形状改成 `(32, 64)`。这时两矩阵的内维不匹配，前端会拒绝这次乘法。

## 对比两种写法

[examples.py](tenon_dsl/examples.py) 里有两种分块矩阵乘实现，一种用 Triton 风格的加载操作，另一种用 TileLang 风格的复制操作。将两者的函数名设成相同的值，就能直接比较输出。

```sh
PYTHONPATH=template/dsl python3 - <<'PY'
from tenon_dsl.examples import gemm_kernel, tilelang_gemm_kernel

a = gemm_kernel.to_mlir(func_name="gemm")
b = tilelang_gemm_kernel.to_mlir(func_name="gemm")
assert a == b
PY
```

继续处理 IR 可用 [tenon-opt](../compiler/README.zh.md)。要在设备上执行内核，请使用对应的[设备后端](../../platforms/README.zh.md)。
