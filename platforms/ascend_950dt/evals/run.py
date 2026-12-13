"""Compile one BF16 kernel, optionally export the generated code, then check one NPU launch."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "dsl"), str(ROOT / "evals")]

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "template" / "verification"))
from tenon_artifacts import bind_dump
from ascend950triton import CompiledKernel, TorchComputeGuard, driver
from common import assert_950dt_device
from kernels.flash_attention import flash_attention_prefill_kernel
from kernels.gemm import gemm_epilogue_kernel


def random_input(shape, scale):
    return torch.randn(shape, device="npu:0", dtype=torch.bfloat16) * scale


def gemm():
    m = n = k = 4096
    a, b = random_input((m, k), 0.05), random_input((k, n), 0.05)
    bias = random_input((n,), 0.05)
    ref = F.gelu(a @ b + bias)
    out = torch.empty_like(ref)
    args = (a, b, bias, out, m, n, k, *a.stride(), *b.stride(), *out.stride())
    kernel = gemm_epilogue_kernel.compile(
        *args, BM=128, BN=256, BK=64, HAS_BIAS=True, ACT_GELU=True, ACT_RELU=False
    )
    return kernel, (m // 128, n // 256), args, out, ref, 0.08


def attention():
    batch, heads, seq, dim = 2, 16, 8192, 128
    q, k, v = (random_input((batch, heads, seq, dim), 0.25) for _ in range(3))
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    out = torch.empty_like(q)
    args = (q, k, v, out, seq, heads, *q.stride()[:3], *k.stride()[:3], 1 / math.sqrt(dim))
    kernel = flash_attention_prefill_kernel.compile(
        *args, BM=64, BN=64, HEAD_DIM=dim, GQA_GROUP=1, IS_CAUSAL=True
    )
    return kernel, (seq // 64, batch * heads), args, out, ref, 0.04


def dump_kernel(kernel: CompiledKernel, directory: Path, case: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{case}.mlir").write_text(kernel.mlir, encoding="utf-8")
    (directory / f"{case}.asc").write_text(kernel.asc_source, encoding="utf-8")
    for name, data in (("metadata", kernel.compile_output.metadata), ("telemetry", kernel.telemetry.to_dict())):
        (directory / f"{case}.{name}.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("gemm", "attention"))
    parser.add_argument("--dump-dir", type=Path, help="Write frontend MLIR, source, metadata and compiler events")
    options = parser.parse_args()
    hardware = assert_950dt_device()
    torch.manual_seed(42)
    kernel, grid, args, out, ref, tolerance = gemm() if options.case == "gemm" else attention()
    if options.dump_dir:
        dump_kernel(kernel, options.dump_dir, options.case)
        bind_dump(options.dump_dir, "ascend_950dt", options.case, kernel.compile_output.func_name, seed=42)
    driver.reset_dispatch_count()
    with TorchComputeGuard(strict=True):
        kernel.launch(grid, *args)
    torch.npu.synchronize()
    dispatches = driver.dispatch_count()
    if dispatches <= 0:
        raise RuntimeError("The ACL runtime did not dispatch a kernel")
    error = (out.float() - ref.float()).abs().max().item()
    if not math.isfinite(error) or error > tolerance:
        raise RuntimeError(f"Maximum absolute error {error} exceeds {tolerance} or is nonfinite")
    print(json.dumps({"case": options.case, "device": hardware["device_name"], "dispatches": dispatches,
                      "shape": list(out.shape), "max_abs_err": error, "atol": tolerance}))


if __name__ == "__main__":
    main()
