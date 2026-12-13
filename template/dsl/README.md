English | [中文](README.zh.md)

# Tenon reference DSL

The shared Python frontend maps two styles of tiled code to the same intermediate representation, `KernelIR`. It parses Python source with the standard library and emits TenonHL MLIR text. To follow the examples, run the commands below from the repository root. The Python step needs no accelerator, upstream Triton or TileLang package, or Python KAlgebra module.

## Inspect a tiled GEMM

```sh
export PYTHONPATH="$PWD/template/dsl${PYTHONPATH:+:$PYTHONPATH}"
python - <<'PY'
from tenon_dsl.examples import gemm_kernel, tilelang_gemm_kernel

a = gemm_kernel.lower(func_name="gemm")
b = tilelang_gemm_kernel.lower(func_name="gemm")
print("Matching KernelIR:", a.structurally_equal(b))
print(gemm_kernel.to_mlir())
PY
```

Compare the two functions in [examples.py](tenon_dsl/examples.py). The first loads tiles with `tl.load` and multiplies them with `tl.dot`. The second copies tiles with `T.copy` and multiplies them with `T.gemm`. Both describe a 64 × 64 output tile and accumulate across K in steps of 16. In the emitted text, look for `scf.for`, `tenon_hl.tile_matmul` and `tenon_hl.epilogue_fuse`. The epilogue records bias and GELU as operations for the compiler to consider.

The [IR definition](tenon_dsl/ir.py) recognizes five input structures, `dense`, `causal`, `triangular_lower`, `triangular_upper` and `block_sparse`. A mask on the output alone does not establish that a reduction tile can be skipped.

## Inspect the shared passes

With LLVM/MLIR 18.1.8 configured as described in the [repository guide](../../README.md), use the [C++ optimizer](../compiler/tools/tenon-opt.cpp) to inspect the KAlgebra dialect. Run this in the shell where you set `PYTHONPATH`.

```sh
python tools/build.py core
python -c 'from tenon_dsl.examples import gemm_kernel; print(gemm_kernel.to_mlir(target="m1"))' |
  build/tenon-opt --tenon-structure-pruning \
    --tenon-epilogue-cost-fusion=target=m1 \
    --tenon-lower-to-kalgebra=target=m1 \
    '--tenon-kalgebra-pipeline=target=m1 stages=2'
```

The reference `@tenon.jit` wrapper returns IR and text. The target name selects compiler rules. It does not launch a device kernel. For hardware compilation and execution use the separate [M1](../../platforms/m1/README.md), [MI300X](../../platforms/amd/README.md) or [Ascend 950DT](../../platforms/ascend_950dt/README.md) frontend. The reference target list does not include `ascend_950dt`.

## Check the frontend

With pytest installed and the same `PYTHONPATH`, run `python -m pytest -q -rs tests/test_dsl_frontend.py`. The [tests](../../tests/test_dsl_frontend.py) check IR structure, matching frontend output and rejection of unsupported expressions. Optional parser checks look for MLIR 18's `mlir-opt` or `mlir-opt-18` on `PATH`. Optimizer checks require `build/tenon-opt`. Missing tools cause the corresponding checks to be skipped.
