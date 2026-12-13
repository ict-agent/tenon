#!/usr/bin/env python3
"""Evaluate 34 held-out operators on Apple M1 Max."""

from __future__ import annotations

import argparse
import ast
import gc
import importlib.util
import json
import math
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode

TENON_ROOT = Path(__file__).resolve().parents[3]
M1_DSL = TENON_ROOT / "platforms" / "m1" / "dsl"
M1_BUILD = TENON_ROOT / "platforms" / "m1" / "build"
M1_VERIF = TENON_ROOT / "platforms" / "m1" / "verification"
M1_EVALS = Path(__file__).resolve().parent
SUITE_DIR = TENON_ROOT / "evals" / "heldout_llm_suite"
KERNELS_DIR = SUITE_DIR / "kernels"

for _p in (str(M1_DSL), str(M1_BUILD), str(M1_VERIF), str(M1_EVALS), str(TENON_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
if str(M1_DSL) != sys.path[0]:
    sys.path.insert(0, str(M1_DSL))

import m1triton
from m1triton.jit import JITFunction
import m1triton.runtime as m1_rt
from heldout_report import (
    enrich_bench_entry,
    format_bottleneck_ranking,
    format_comparison_table,
    summarize_bench_group,
)
from msl_honeycomb_check import verify_msl_safety
from roofline_metrics import M1_MAX_ROOFLINE, attach_heldout_roofline

from evals.heldout_llm_suite.definitions import (
    DEFAULT_SEEDS,
    HELDOUT_OPS,
    HELDOUT_OPS_BY_ID,
    MANIFEST_PATH,
    OpSpec,
    verify_manifest_sha256,
)
from evals.heldout_llm_suite.mlx_baselines import build_mlx_runner, mlx_output_to_numpy

assert Path(m1triton.__file__).resolve().is_relative_to(M1_DSL.resolve()), (
    f"Expected Tenon MLIR m1triton under {M1_DSL}, got {m1triton.__file__}"
)

ALLOWED_TLX_HINTS = frozenset(
    {
        "tile_spec",
        "structure",
        "vec_width",
        "persistent_grid",
        "layout_hint",
        "TileSpecHint",
        "StructureHint",
        "VecWidthHint",
        "PersistentGridHint",
        "LayoutHint",
    }
)

FORBIDDEN_TORCH_CALLS = frozenset(
    {
        "matmul", "mm", "bmm", "addmm", "baddbmm", "mv", "dot", "outer", "einsum", "linear",
        "conv1d", "conv2d", "conv3d", "conv_transpose1d", "conv_transpose2d", "conv_transpose3d",
        "scaled_dot_product_attention", "layer_norm", "rms_norm", "group_norm", "batch_norm",
        "instance_norm", "normalize", "softmax", "log_softmax", "cross_entropy", "nll_loss",
        "kl_div", "mse_loss", "l1_loss", "smooth_l1_loss", "huber_loss", "cosine_similarity",
        "relu", "leaky_relu", "gelu", "silu", "sigmoid", "tanh", "softplus", "softsign", "mish",
        "elu", "selu", "erf", "exp", "expm1", "log", "log1p", "logsumexp", "logaddexp", "sqrt",
        "rsqrt", "sin", "cos", "abs", "sum", "mean", "max", "min", "amax", "amin", "argmax",
        "argmin", "cumsum", "cumprod", "prod", "clamp", "clip", "minimum", "maximum", "where",
        "gather", "index_select", "topk", "sort", "argsort", "triu", "tril", "pad", "repeat_interleave",
    }
)

FORBIDDEN_HOST_TENSOR_METHODS = frozenset(
    {
        "matmul", "mm", "bmm", "softmax", "log_softmax", "sum", "mean", "amax", "amin",
        "exp", "expm1", "log", "log1p", "logsumexp", "tanh", "sigmoid", "rsqrt", "sqrt",
        "sin", "cos", "abs", "clamp", "clip", "cumsum", "sort", "topk", "gather",
        "repeat_interleave", "masked_fill", "masked_fill_", "cpu", "numpy", "item", "tolist",
    }
)

FORBIDDEN_IMPORT_ROOTS = frozenset(
    {"mlx", "numpy", "scipy", "ctypes", "cffi", "subprocess", "importlib"}
)

FORBIDDEN_M1TRITON_SUBMODULES = frozenset({"runtime", "_C", "mlir_ast_lowering"})

ALLOC_TRACKED_OPS = frozenset(
    {
        "aten.empty.memory_format",
        "aten.empty_strided.default",
        "aten.empty_like.default",
        "aten.zeros.default",
        "aten.zeros_like.default",
        "aten.ones.default",
        "aten.ones_like.default",
        "aten.full.default",
        "aten.full_like.default",
        "aten.new_empty.default",
        "aten.new_zeros.default",
        "aten.new_ones.default",
        "aten.new_full.default",
        "aten.clone.default",
    }
)

CHUNKED_LINEAR_LOSS_OPS = frozenset(
    {
        "15_fused_linear_cross_entropy",
        "16_fused_linear_jsd",
        "17_fused_linear_kl_div",
    }
)

ALLOWED_ALLOC_VIEW_OPS = frozenset(
    {
        "aten.empty.memory_format",
        "aten.empty_strided.default",
        "aten.empty_like.default",
        "aten.empty.out",
        "aten.zeros.default",
        "aten.zeros_like.default",
        "aten.ones.default",
        "aten.ones_like.default",
        "aten.full.default",
        "aten.full_like.default",
        "aten.new_empty.default",
        "aten.new_zeros.default",
        "aten.new_ones.default",
        "aten.new_full.default",
        "aten.view.default",
        "aten._unsafe_view.default",
        "aten.reshape.default",
        "aten.as_strided.default",
        "aten.permute.default",
        "aten.transpose.int",
        "aten.t.default",
        "aten.contiguous.default",
        "aten.slice.Tensor",
        "aten.select.int",
        "aten.unsqueeze.default",
        "aten.squeeze.dim",
        "aten.squeeze.dims",
        "aten.squeeze.default",
        "aten.expand.default",
        "aten.detach.default",
        "aten.alias.default",
        "aten.clone.default",
        "aten.copy_.default",
        "aten.fill_.Scalar",
        "aten.zero_.default",
    }
)


def _attr_chain(node: ast.AST) -> list[str]:
    parts: list[str] = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
    parts.reverse()
    return parts


def _is_jit_decorated(fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for dec in fn_node.decorator_list:
        target = dec.func if isinstance(dec, ast.Call) else dec
        chain = _attr_chain(target)
        if chain and chain[-1] == "jit":
            return True
    return False


def _has_direct_jit_mem_op(fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    def _walk_body(stmts: list[ast.stmt]) -> bool:
        for stmt in stmts:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            for sub in ast.walk(stmt):
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                if isinstance(sub, ast.Call) and _attr_chain(sub.func)[-1:] in (["load"], ["store"], ["atomic_add"]):
                    return True
        return False

    return _walk_body(fn_node.body)


class _KernelASTAuditor(ast.NodeVisitor):
    def __init__(self, file_label: str) -> None:
        self.file_label = file_label
        self.violations: list[str] = []
        self.inside_jit: bool = False
        self.tlx_aliases: set[str] = {"tlx"}
        self.m1triton_aliases: set[str] = {"m1triton"}
        self.torch_fn_aliases: set[str] = {"F", "functional"}
        self.forbidden_call_names: set[str] = {"__import__", "eval", "exec", "getattr"}

    def _err(self, lineno: int, msg: str) -> None:
        self.violations.append(f"{self.file_label}:{lineno}: {msg}")

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            name = alias.name
            root = name.split(".")[0]
            bound = alias.asname or root
            if root in FORBIDDEN_IMPORT_ROOTS:
                self._err(node.lineno, f"forbidden bypass import '{name}'")
            elif name == "evals.heldout_llm_suite" or (
                name.startswith("evals.heldout_llm_suite.")
                and not name.startswith("evals.heldout_llm_suite.kernels")
            ):
                self._err(node.lineno, f"forbidden reference suite import '{name}'")
            elif name in ("m1triton.runtime", "m1triton._C") or name.endswith((".runtime", "._C")):
                self._err(node.lineno, f"forbidden low-level runtime import '{name}'")
            if name == "m1triton":
                self.m1triton_aliases.add(bound)
            if name.endswith(".tlx") or name == "tlx":
                self.tlx_aliases.add(alias.asname or "tlx")
            if name == "torch.nn.functional":
                self.torch_fn_aliases.add(alias.asname or name)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        mod = node.module or ""
        root = mod.split(".")[0] if mod else ""
        if node.level and node.level >= 2:
            self._err(node.lineno, "forbidden parent-escaping relative import outside kernels/")
            return
        if root in FORBIDDEN_IMPORT_ROOTS:
            self._err(node.lineno, f"forbidden bypass import from '{mod}'")
            return
        if mod == "evals.heldout_llm_suite":
            for alias in node.names:
                if alias.name != "kernels":
                    self._err(node.lineno, f"forbidden reference suite import 'evals.heldout_llm_suite.{alias.name}'")
            return
        if mod.startswith("evals.heldout_llm_suite.") and not mod.startswith("evals.heldout_llm_suite.kernels"):
            self._err(node.lineno, f"forbidden reference suite import from '{mod}'")
            return
        if mod in ("m1triton.runtime", "m1triton._C") or mod.endswith((".runtime", "._C")):
            self._err(node.lineno, f"forbidden low-level runtime import from '{mod}'")
            return
        if mod in ("m1triton", "triton") or mod.endswith((".m1triton", ".triton")):
            for alias in node.names:
                if alias.name in FORBIDDEN_M1TRITON_SUBMODULES:
                    self._err(node.lineno, f"forbidden runtime import '{mod}.{alias.name}'")
                    self.forbidden_call_names.add(alias.asname or alias.name)
                elif alias.name == "tlx":
                    self.tlx_aliases.add(alias.asname or "tlx")
        elif mod.endswith(".tlx") or mod == "tlx":
            for alias in node.names:
                if alias.name not in ALLOWED_TLX_HINTS:
                    self._err(
                        node.lineno,
                        f"forbidden tlx import '{alias.name}' (only orthogonal hints {sorted(ALLOWED_TLX_HINTS)} allowed)",
                    )
        elif mod == "torch" or mod.startswith("torch."):
            for alias in node.names:
                if alias.name in FORBIDDEN_TORCH_CALLS:
                    self.forbidden_call_names.add(alias.asname or alias.name)
                    self._err(node.lineno, f"forbidden import '{mod}.{alias.name}'")
                if mod == "torch.nn" and alias.name == "functional":
                    self.torch_fn_aliases.add(alias.asname or "functional")

    def _visit_fn(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        prev = self.inside_jit
        self.inside_jit = False
        for dec in node.decorator_list:
            self.visit(dec)
        self.visit(node.args)
        if node.returns is not None:
            self.visit(node.returns)
        fn_is_jit = _is_jit_decorated(node)
        if fn_is_jit and not _has_direct_jit_mem_op(node):
            self._err(node.lineno, f"@jit function '{node.name}' contains no tl.load/store/atomic_add")
        self.inside_jit = fn_is_jit
        for stmt in node.body:
            self.visit(stmt)
        self.inside_jit = prev

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_fn(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_fn(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        prev = self.inside_jit
        self.inside_jit = False
        self.generic_visit(node)
        self.inside_jit = prev

    def visit_BinOp(self, node: ast.BinOp) -> None:
        if not self.inside_jit and isinstance(node.op, ast.MatMult):
            self._err(node.lineno, "forbidden '@' matrix multiply outside @jit kernel")
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        chain = _attr_chain(node)
        if len(chain) >= 2 and chain[0] in self.m1triton_aliases and chain[1] in FORBIDDEN_M1TRITON_SUBMODULES:
            self._err(node.lineno, f"forbidden low-level runtime access '{'.'.join(chain)}'")
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Name) and node.func.id in self.forbidden_call_names:
            self._err(node.lineno, f"forbidden call '{node.func.id}'")
        else:
            chain = _attr_chain(node.func)
            if len(chain) >= 2:
                head, tail = chain[0], chain[-1]
                prefix = ".".join(chain[:-1])
                if head in self.tlx_aliases or prefix.endswith(".tlx"):
                    if tail not in ALLOWED_TLX_HINTS:
                        self._err(node.lineno, f"forbidden whole-kernel/non-hint tlx call '{'.'.join(chain)}'")
                elif head in self.m1triton_aliases:
                    if len(chain) > 2 or tail not in ("jit", "cdiv"):
                        self._err(node.lineno, f"forbidden direct m1triton call '{'.'.join(chain)}'")
                elif head in ("torch", "nn") or head in self.torch_fn_aliases or prefix in ("torch.nn.functional", "nn.functional"):
                    if tail in FORBIDDEN_TORCH_CALLS:
                        self._err(node.lineno, f"forbidden PyTorch compute call '{'.'.join(chain)}'")
                elif not self.inside_jit and head not in ("tl", "math", "os"):
                    if tail in FORBIDDEN_HOST_TENSOR_METHODS:
                        self._err(node.lineno, f"forbidden host/tensor fallback method '.{tail}()'")
        self.generic_visit(node)


def audit_kernel_source_ast(source_code: str, file_label: str = "<kernel>") -> list[str]:
    """Static AST audit enforcing: (1) zero whole-kernel tlx macros, (2) zero bypass/PyTorch fallbacks."""
    tree = ast.parse(source_code, filename=file_label)
    auditor = _KernelASTAuditor(file_label)
    auditor.visit(tree)
    return sorted(set(auditor.violations))


def _iter_tensors(obj: Any):
    if isinstance(obj, torch.Tensor):
        yield obj
    elif isinstance(obj, (tuple, list)):
        for item in obj:
            yield from _iter_tensors(item)
    elif isinstance(obj, dict):
        for item in obj.values():
            yield from _iter_tensors(item)


class TorchComputeGuard(TorchDispatchMode):
    """Runtime dispatch guard catching ATen compute ops, CPU tensor fallbacks, and oversized allocations."""

    def __init__(self) -> None:
        super().__init__()
        self.forbidden_ops: list[str] = []
        self.cpu_fallbacks: list[str] = []
        self.max_alloc_numel: int = 0
        self.total_alloc_numel: int = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        op_name = str(func)
        if op_name not in ALLOWED_ALLOC_VIEW_OPS and not op_name.startswith("aten.is_"):
            self.forbidden_ops.append(op_name)
        for t in _iter_tensors(args):
            if t.device.type != "mps":
                self.cpu_fallbacks.append(f"{op_name}(arg:{t.device})")
        out = func(*args, **kwargs)
        is_alloc = op_name in ALLOC_TRACKED_OPS
        for t in _iter_tensors(out):
            if t.device.type != "mps":
                self.cpu_fallbacks.append(f"{op_name}(out:{t.device})")
            if is_alloc:
                n = int(t.numel())
                if n > self.max_alloc_numel:
                    self.max_alloc_numel = n
                self.total_alloc_numel += n
        return out


def discover_candidate_kernels(
    kernels_dir: Path = KERNELS_DIR,
) -> tuple[dict[str, Callable[..., Any]], list[Any], dict[str, list[str]]]:
    """Load candidate kernel callables and run static AST audits across all files in kernels_dir."""
    registry: dict[str, Callable[..., Any]] = {}
    loaded_modules: list[Any] = []
    ast_violations: dict[str, list[str]] = {}

    if not kernels_dir.is_dir():
        return registry, loaded_modules, ast_violations

    py_files = sorted(p for p in kernels_dir.rglob("*.py") if "__pycache__" not in p.parts)
    for py_path in py_files:
        rel = str(py_path.relative_to(TENON_ROOT))
        viols = audit_kernel_source_ast(py_path.read_text(encoding="utf-8"), file_label=rel)
        if viols:
            ast_violations[rel] = viols

    init_file = kernels_dir / "__init__.py"
    ordered_files = ([init_file] if init_file.is_file() else []) + [p for p in py_files if p != init_file]

    for py_path in ordered_files:
        rel_stem = ".".join(py_path.relative_to(TENON_ROOT).with_suffix("").parts)
        mod_name = rel_stem[:-9] if rel_stem.endswith(".__init__") else rel_stem
        if mod_name in sys.modules:
            mod = sys.modules[mod_name]
        else:
            spec = importlib.util.spec_from_file_location(
                mod_name,
                py_path,
                submodule_search_locations=[str(kernels_dir)] if py_path == init_file else None,
            )
            if spec is None or spec.loader is None:
                continue
            mod = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = mod
            spec.loader.exec_module(mod)
        loaded_modules.append(mod)

        if hasattr(mod, "get_kernel_registry") and callable(mod.get_kernel_registry):
            sub_reg = mod.get_kernel_registry()
            if isinstance(sub_reg, dict):
                for k, fn in sub_reg.items():
                    if k in HELDOUT_OPS_BY_ID and callable(fn):
                        registry[k] = fn
        for attr_name in ("KERNEL_REGISTRY", "REGISTRY"):
            sub_reg = getattr(mod, attr_name, None)
            if isinstance(sub_reg, dict):
                for k, fn in sub_reg.items():
                    if k in HELDOUT_OPS_BY_ID and callable(fn):
                        registry[k] = fn
        for op_id in HELDOUT_OPS_BY_ID:
            for cand_attr in (op_id, f"op_{op_id}", f"run_{op_id}"):
                fn = getattr(mod, cand_attr, None)
                if callable(fn) and op_id not in registry:
                    registry[op_id] = fn

    return registry, loaded_modules, ast_violations


def _collect_jit_functions(modules: list[Any]) -> list[JITFunction]:
    seen: set[int] = set()
    jits: list[JITFunction] = []
    for mod in modules:
        for val in vars(mod).values():
            if isinstance(val, JITFunction) and id(val) not in seen:
                seen.add(id(val))
                jits.append(val)
    return jits


def _clone_inputs(inputs: tuple[Any, ...]) -> tuple[Any, ...]:
    return tuple(x.clone() if isinstance(x, torch.Tensor) else x for x in inputs)


def _to_cpu_fp64_inputs(inputs: tuple[Any, ...]) -> tuple[Any, ...]:
    out = []
    for x in inputs:
        if isinstance(x, torch.Tensor):
            if x.is_floating_point():
                out.append(x.detach().cpu().to(dtype=torch.float64))
            else:
                out.append(x.detach().cpu())
        else:
            out.append(x)
    return tuple(out)


def _as_tuple(out: Any) -> tuple[Any, ...]:
    return tuple(out) if isinstance(out, (tuple, list)) else (out,)


def _compare_outputs(
    ref_out: Any,
    cand_out: Any,
    atol: float,
    rtol: float,
    *,
    require_mps: bool = True,
) -> tuple[bool, dict[str, Any]]:
    r_tup = _as_tuple(ref_out)
    c_tup = _as_tuple(cand_out)
    if len(r_tup) != len(c_tup):
        return False, {"reason": f"output arity mismatch: expected {len(r_tup)}, got {len(c_tup)}"}

    max_abs = 0.0
    max_rel = 0.0
    for idx, (r, c) in enumerate(zip(r_tup, c_tup)):
        if not isinstance(c, torch.Tensor):
            return False, {"reason": f"output[{idx}] is not a torch.Tensor ({type(c).__name__})"}
        if require_mps and c.device.type != "mps":
            return False, {"reason": f"output[{idx}] on {c.device}, expected mps"}
        if tuple(r.shape) != tuple(c.shape):
            return False, {"reason": f"output[{idx}] shape {tuple(c.shape)} != expected {tuple(r.shape)}"}
        if r.dtype != c.dtype:
            return False, {"reason": f"output[{idx}] dtype {c.dtype} != expected {r.dtype}"}

        rc = r.detach().cpu().to(dtype=torch.float64)
        cc = c.detach().cpu().to(dtype=torch.float64)
        if torch.isnan(cc).any():
            return False, {"reason": f"output[{idx}] contains NaN"}
        if torch.isinf(cc).any():
            return False, {"reason": f"output[{idx}] contains Inf"}
        if not torch.isfinite(rc).all():
            return False, {"reason": f"reference output[{idx}] contains NaN/Inf"}

        diff = (cc - rc).abs()
        cur_abs = float(diff.max().item()) if diff.numel() > 0 else 0.0
        denom = rc.abs().clamp_min(1e-8)
        cur_rel = float((diff / denom).max().item()) if diff.numel() > 0 else 0.0
        max_abs = max(max_abs, cur_abs)
        max_rel = max(max_rel, cur_rel)
        if not bool(torch.allclose(cc, rc, atol=atol, rtol=rtol)):
            return False, {
                "reason": f"output[{idx}] allclose failed (max_abs={cur_abs:.6g}, max_rel={cur_rel:.6g}, atol={atol}, rtol={rtol})",
                "max_abs_err": cur_abs,
                "max_rel_err": cur_rel,
            }

    return True, {"max_abs_err": max_abs, "max_rel_err": max_rel}


def _select_ops(selector: str) -> list[OpSpec]:
    if selector.strip().lower() == "all":
        return list(HELDOUT_OPS)
    wanted: list[OpSpec] = []
    seen: set[str] = set()
    for raw in selector.split(","):
        tok = raw.strip()
        if not tok:
            continue
        if tok in HELDOUT_OPS_BY_ID:
            if tok not in seen:
                seen.add(tok)
                wanted.append(HELDOUT_OPS_BY_ID[tok])
            continue
        if "-" in tok and all(p.isdigit() for p in tok.split("-", 1)):
            lo, hi = (int(p) for p in tok.split("-", 1))
            for spec in HELDOUT_OPS:
                num = int(spec.op_id.split("_", 1)[0])
                if lo <= num <= hi and spec.op_id not in seen:
                    seen.add(spec.op_id)
                    wanted.append(spec)
            continue
        if tok.isdigit():
            target_num = int(tok)
            for spec in HELDOUT_OPS:
                if int(spec.op_id.split("_", 1)[0]) == target_num and spec.op_id not in seen:
                    seen.add(spec.op_id)
                    wanted.append(spec)
            continue
        for spec in HELDOUT_OPS:
            if spec.op_id.startswith(tok) and spec.op_id not in seen:
                seen.add(spec.op_id)
                wanted.append(spec)
    if not wanted:
        raise ValueError(f"No operators matched --ops={selector!r}")
    return wanted


def _ramp_gpu_clock(dev: torch.device) -> None:
    a = torch.randn((4096, 4096), device=dev, dtype=torch.float32)
    b = torch.randn((4096, 4096), device=dev, dtype=torch.float32)
    for _ in range(5):
        _ = torch.matmul(a, b)
    torch.mps.synchronize()
    del a, b


def _bench_group_interleaved(
    runners: list[tuple[str, Callable[[], Any], Callable[[Any], None]]],
    dev: torch.device,
    warmup: int,
    trials: int,
) -> dict[str, float]:
    _ramp_gpu_clock(dev)
    for _, fn, sync_fn in runners:
        for _ in range(warmup):
            out = fn()
            sync_fn(out)
    _ramp_gpu_clock(dev)
    samples: dict[str, list[float]] = {name: [] for name, _, _ in runners}
    n = len(runners)
    for t in range(trials):
        for k in range(n):
            name, fn, sync_fn = runners[(t + k) % n]
            prime = fn()
            sync_fn(prime)
            t0 = time.perf_counter()
            out = fn()
            sync_fn(out)
            samples[name].append((time.perf_counter() - t0) * 1e3)
    return {name: float(statistics.median(ts)) for name, ts in samples.items()}


def run_ref_selfcheck(ops: list[OpSpec], seeds: list[int], verify_mlx: bool = True) -> int:
    """Validate all 34 OpSpecs (FP32 + FP16 MPS vs CPU FP64 golden, plus MLX baselines & anti-cheat unit checks)."""
    manifest_hashes = verify_manifest_sha256()
    dev = torch.device("mps")
    print(f"[ref-selfcheck] Verified {len(manifest_hashes)} SHA-256 manifest files; checking {len(ops)} ops x {len(seeds)} seeds...")

    # Self-test AST & runtime anti-cheat guards
    bad_tlx = "import m1triton\nimport m1triton.tlx as tlx\n@m1triton.jit\ndef k(x):\n    tlx.flash_attention_tile(x, x, x, x)\n"
    assert audit_kernel_source_ast(bad_tlx, "test_tlx.py"), "AST guard failed to catch forbidden tlx macro"
    bad_pt = "import torch\ndef f(a, b):\n    return torch.matmul(a, b)\n"
    assert audit_kernel_source_ast(bad_pt, "test_pt.py"), "AST guard failed to catch torch.matmul"
    bad_nested = (
        "import torch\nclass Wrapper:\n    def run(self, a, b):\n"
        "        if True:\n            def inner(x, y):\n                return torch.matmul(x, y)\n"
        "            return inner(a, b)\n"
    )
    assert audit_kernel_source_ast(bad_nested, "test_nested.py"), "AST guard failed to catch nested/class torch.matmul"
    for bad_imp in (
        "import mlx.core as mx\n",
        "import numpy as np\n",
        "from m1triton import runtime as m1_rt\n",
        "import m1triton\ndef f(s): return m1triton.runtime.compile_kernel(s, 'k')\n",
        "from evals.heldout_llm_suite import definitions\n",
    ):
        assert audit_kernel_source_ast(bad_imp, "test_imp.py"), f"AST guard failed to catch bypass import: {bad_imp!r}"
    good_src = (
        "import m1triton\nimport m1triton.language as tl\nimport m1triton.tlx as tlx\n"
        "@m1triton.jit\ndef k(x_ptr, y_ptr, n, BLOCK: tl.constexpr):\n"
        "    tlx.vec_width(4)\n"
        "    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)\n"
        "    tl.store(y_ptr + offs, tl.load(x_ptr + offs, mask=offs < n), mask=offs < n)\n"
    )
    assert not audit_kernel_source_ast(good_src, "test_ok.py"), "AST guard false-positive on clean kernel"

    x_g = torch.randn(64, device=dev)
    with TorchComputeGuard() as g_bad:
        _ = torch.softmax(x_g, dim=-1)
        _ = torch.empty((512, 16384), device=dev)
    assert g_bad.forbidden_ops, "TorchComputeGuard failed to catch torch.softmax"
    assert g_bad.max_alloc_numel == 512 * 16384, "TorchComputeGuard failed to track max_alloc_numel"

    failures = 0
    for spec in ops:
        op_ok = True
        max_f32_vs_f64 = 0.0
        max_f16_vs_f64 = 0.0
        max_mlx_err = 0.0
        err_msg = ""
        try:
            for seed in seeds:
                # Determinism check
                inp_a = spec.make_inputs(seed, dev, torch.float32)
                inp_b = spec.make_inputs(seed, dev, torch.float32)
                for ta, tb in zip(_iter_tensors(inp_a), _iter_tensors(inp_b)):
                    if not torch.equal(ta.cpu(), tb.cpu()):
                        raise RuntimeError(f"Non-deterministic make_inputs on seed={seed}")

                cpu64_in = _to_cpu_fp64_inputs(inp_a)
                with torch.no_grad():
                    ref64 = spec.ref_fn(*cpu64_in)
                    ref32 = spec.ref_fn(*inp_a)
                torch.mps.synchronize()

                for r64, r32 in zip(_as_tuple(ref64), _as_tuple(ref32)):
                    assert torch.isfinite(r64).all(), f"CPU FP64 NaN/Inf on seed={seed}"
                    assert torch.isfinite(r32).all(), f"MPS FP32 NaN/Inf on seed={seed}"
                    d32 = float((r32.detach().cpu().double() - r64).abs().max().item())
                    max_f32_vs_f64 = max(max_f32_vs_f64, d32)
                    atol32, rtol32 = spec.tolerances(torch.float32)
                    if not torch.allclose(r32.detach().cpu().double(), r64, atol=atol32, rtol=rtol32):
                        raise RuntimeError(f"MPS FP32 vs CPU FP64 drift {d32:.6g} > tol ({atol32})")

                # FP16 check
                inp16 = spec.make_inputs(seed, dev, torch.float16)
                with torch.no_grad():
                    ref16 = spec.ref_fn(*inp16)
                torch.mps.synchronize()
                atol16, rtol16 = spec.tolerances(torch.float16)
                for r64, r16 in zip(_as_tuple(ref64), _as_tuple(ref16)):
                    assert torch.isfinite(r16).all(), f"MPS FP16 NaN/Inf on seed={seed}"
                    d16 = float((r16.detach().cpu().double() - r64).abs().max().item())
                    max_f16_vs_f64 = max(max_f16_vs_f64, d16)
                    if not torch.allclose(r16.detach().cpu().double(), r64, atol=atol16, rtol=rtol16):
                        raise RuntimeError(f"MPS FP16 vs CPU FP64 drift {d16:.6g} > tol ({atol16})")

                # MLX baseline parity on first seed
                if verify_mlx and seed == seeds[0]:
                    mlx_fn = build_mlx_runner(spec.op_id, inp_a)
                    mlx_np = mlx_output_to_numpy(mlx_fn())
                    mlx_tup = mlx_np if isinstance(mlx_np, tuple) else (mlx_np,)
                    for r64, m_arr in zip(_as_tuple(ref64), mlx_tup):
                        mt = torch.from_numpy(np.asarray(m_arr, dtype=np.float64))
                        assert torch.isfinite(mt).all(), "MLX baseline produced NaN/Inf"
                        dm = float((mt - r64).abs().max().item())
                        max_mlx_err = max(max_mlx_err, dm)
                        atol32, rtol32 = spec.tolerances(torch.float32)
                        if not torch.allclose(mt, r64, atol=atol32, rtol=rtol32):
                            raise RuntimeError(f"MLX baseline vs CPU FP64 drift {dm:.6g} > tol ({atol32})")
                del inp_a, inp_b, cpu64_in, ref64, ref32, inp16, ref16
        except Exception as exc:
            op_ok = False
            failures += 1
            err_msg = f"{type(exc).__name__}: {exc}"
        finally:
            gc.collect()
            torch.mps.empty_cache()

        status = "PASS" if op_ok else "FAIL"
        extra = f"err={err_msg}" if not op_ok else f"f32_err={max_f32_vs_f64:.2e} f16_err={max_f16_vs_f64:.2e} mlx_err={max_mlx_err:.2e}"
        print(f"  [{status}] {spec.op_id:<34} ({spec.suite:<16}) {extra}", flush=True)

    print(f"[ref-selfcheck] Summary: {len(ops) - failures}/{len(ops)} PASSED, {failures} FAILED.")
    return 0 if failures == 0 else 1


def evaluate_candidates(
    ops: list[OpSpec],
    seeds: list[int],
    dtypes: list[torch.dtype],
    *,
    bench: bool,
    warmup: int,
    trials: int,
    out_path: Path | None,
    sort_by: str = "best",
    color_mode: str = "auto",
) -> int:
    manifest_hashes = verify_manifest_sha256()
    registry, loaded_mods, ast_violations = discover_candidate_kernels()
    all_jits = _collect_jit_functions(loaded_mods)
    dev = torch.device("mps")

    results: list[dict[str, Any]] = []
    passed_count = 0
    zero_fallback_count = 0
    telemetry_hit_count = 0
    honeycomb_clean_count = 0

    outer_telem_log = os.environ.get("TENON_PASS_TELEMETRY_LOG", "").strip()
    with tempfile.TemporaryDirectory(prefix="tenon_heldout_telem_") as td:
        telem_log = Path(td) / "telemetry.jsonl"
        telem_log.touch()

        for spec in ops:
            op_id = spec.op_id
            entry: dict[str, Any] = {
                "op_id": op_id,
                "suite": spec.suite,
                "category": spec.category,
                "signature": spec.signature,
                "passed": False,
                "status": "unimplemented",
                "seeds_tested": [],
                "dtypes_tested": [str(dt).split(".")[-1] for dt in dtypes],
                "max_abs_err": None,
                "max_rel_err": None,
                "dispatch_count_per_call": 0,
                "zero_fallback": False,
                "telemetry_hit": False,
                "backend_paths": [],
                "honeycomb_ok": False,
                "max_static_tg_bytes": 0,
                "error": None,
            }

            if ast_violations:
                entry["status"] = "ast_audit_failed"
                first_file, first_errs = next(iter(ast_violations.items()))
                entry["error"] = f"AST audit failed in {first_file}: {first_errs[:3]}"
                results.append(entry)
                print(f"  [FAIL] {op_id:<34} {entry['status']}: {entry['error']}", flush=True)
                continue

            cand_fn = registry.get(op_id)
            if cand_fn is None:
                entry["error"] = f"Operator {op_id!r} not found in evals/heldout_llm_suite/kernels registry"
                results.append(entry)
                print(f"  [MISS] {op_id:<34} not registered", flush=True)
                continue

            max_abs = 0.0
            max_rel = 0.0
            total_dispatches = 0
            telem_records: list[dict[str, Any]] = []
            op_failed = False

            # Snapshot cached CompiledKernels before running this op
            pre_ck_ids = {
                (id(jf), ck_key)
                for jf in all_jits
                for ck_key in jf._cache.keys()
            }

            try:
                for dt in dtypes:
                    dt_tag = str(dt).split(".")[-1]
                    atol, rtol = spec.tolerances(dt)
                    for s_idx, seed in enumerate(seeds):
                        ref_inputs = spec.make_inputs(seed, dev, dt)
                        cand_inputs = _clone_inputs(ref_inputs)

                        with torch.no_grad():
                            ref_out = spec.ref_fn(*ref_inputs)
                            if s_idx == 0:
                                ref64 = spec.ref_fn(*_to_cpu_fp64_inputs(ref_inputs))
                                ok_ref, m_ref = _compare_outputs(ref64, _to_cpu_fp64_inputs(_as_tuple(ref_out)), atol * 2.0, rtol * 2.0, require_mps=False)
                                if not ok_ref:
                                    raise RuntimeError(f"Reference self-consistency failed: {m_ref}")
                        torch.mps.synchronize()

                        task_tag = f"heldout_{op_id}_{dt_tag}_s{seed}"
                        os.environ["TENON_PASS_TELEMETRY_LOG"] = str(telem_log)
                        os.environ["TENON_TELEMETRY_TASK_TAG"] = task_tag
                        m1_rt.reset_dispatch_count()

                        with torch.no_grad(), TorchComputeGuard() as guard:
                            cand_out = cand_fn(*cand_inputs)
                        m1_rt.synchronize()
                        torch.mps.synchronize()
                        dispatches = m1_rt.get_dispatch_count()

                        os.environ.pop("TENON_PASS_TELEMETRY_LOG", None)
                        os.environ.pop("TENON_TELEMETRY_TASK_TAG", None)

                        if guard.forbidden_ops:
                            raise RuntimeError(f"Forbidden PyTorch compute fallback: {guard.forbidden_ops[:5]}")
                        if guard.cpu_fallbacks:
                            raise RuntimeError(f"Forbidden CPU tensor fallback: {guard.cpu_fallbacks[:5]}")
                        if op_id in CHUNKED_LINEAR_LOSS_OPS:
                            full_bt_v = int(cand_inputs[0].shape[0]) * int(cand_inputs[1].shape[0])
                            if guard.max_alloc_numel >= full_bt_v:
                                raise RuntimeError(
                                    f"Chunked linear loss materialized full [BT, V] logits buffer "
                                    f"(max_alloc_numel={guard.max_alloc_numel} >= {full_bt_v})"
                                )
                        if dispatches <= 0:
                            raise RuntimeError("Zero native Metal kernel dispatches recorded (dispatch_count == 0)")

                        cur_telem = [
                            json.loads(ln)
                            for ln in telem_log.read_text(encoding="utf-8").splitlines()
                            if ln.strip() and f'"task_tag":"{task_tag}"' in ln
                        ]
                        if not cur_telem:
                            raise RuntimeError(f"Zero PassTelemetry records emitted for {task_tag}")
                        for rec in cur_telem:
                            tdict = rec.get("telemetry", {})
                            if tdict.get("target") != "m1" or not tdict.get("backend_path"):
                                raise RuntimeError(f"Malformed PassTelemetry payload: {tdict}")
                        telem_records.extend(cur_telem)

                        ok_num, metrics = _compare_outputs(ref_out, cand_out, atol=atol, rtol=rtol, require_mps=True)
                        if not ok_num:
                            raise RuntimeError(f"Seed {seed} ({dt_tag}): {metrics['reason']}")

                        max_abs = max(max_abs, float(metrics["max_abs_err"]))
                        max_rel = max(max_rel, float(metrics["max_rel_err"]))
                        total_dispatches = dispatches
                        if seed not in entry["seeds_tested"]:
                            entry["seeds_tested"].append(seed)

                        del ref_inputs, cand_inputs, ref_out, cand_out

                # Honeycomb static MSL safety verification on all CompiledKernels used/cached
                all_jits = _collect_jit_functions(loaded_mods)
                touched_cks = [
                    ck
                    for jf in all_jits
                    for ck_key, ck in jf._cache.items()
                    if (id(jf), ck_key) not in pre_ck_ids
                ]
                if not touched_cks:
                    touched_kernels = {rec.get("kernel_fn", "").split(".")[-1] for rec in telem_records}
                    touched_cks = [
                        ck
                        for jf in all_jits
                        if jf.__name__ in touched_kernels
                        for ck in jf._cache.values()
                    ]
                if not touched_cks:
                    raise RuntimeError("Could not locate compiled Metal kernel specializations for Honeycomb audit")

                max_tg = 0
                for ck in touched_cks:
                    rep = verify_msl_safety(ck.msl_source)
                    max_tg = max(max_tg, rep.static_tg_bytes)
                    if not rep.ok:
                        raise RuntimeError(f"Honeycomb MSL safety violation in {ck.entry_name}: {rep.errors or rep.unmodeled}")

                backend_paths = sorted(
                    {
                        str(rec["telemetry"]["backend_path"])
                        for rec in telem_records
                        if "telemetry" in rec and "backend_path" in rec["telemetry"]
                    }
                )
                entry.update(
                    {
                        "passed": True,
                        "status": "passed",
                        "max_abs_err": round(max_abs, 7),
                        "max_rel_err": round(max_rel, 7),
                        "dispatch_count_per_call": int(total_dispatches),
                        "zero_fallback": True,
                        "telemetry_hit": True,
                        "backend_paths": backend_paths,
                        "honeycomb_ok": True,
                        "max_static_tg_bytes": int(max_tg),
                    }
                )

                if bench:
                    os.environ.pop("TENON_PASS_TELEMETRY_LOG", None)
                    os.environ.pop("TENON_TELEMETRY_TASK_TAG", None)
                    b_dt = dtypes[0]
                    b_inputs = spec.make_inputs(seeds[0], dev, b_dt)
                    sync_torch = lambda _o=None: torch.mps.synchronize()
                    sync_tenon = lambda _o=None: (m1_rt.synchronize(), torch.mps.synchronize())
                    import mlx.core as mx

                    sync_mx = lambda o: mx.eval(*(o if isinstance(o, (tuple, list)) else (o,)))
                    mlx_fn = build_mlx_runner(op_id, b_inputs)

                    runners: list[tuple[str, Callable[[], Any], Callable[[Any], None]]] = [
                        ("pytorch_eager", lambda inp=b_inputs: spec.ref_fn(*inp), sync_torch),
                        ("mlx", mlx_fn, sync_mx),
                        ("tenon", lambda inp=b_inputs: cand_fn(*inp), sync_tenon),
                    ]
                    tc_err = None
                    try:
                        tc_fn = torch.compile(spec.ref_fn, dynamic=False)
                        with torch.no_grad():
                            _ = tc_fn(*b_inputs)
                        torch.mps.synchronize()
                        runners.insert(1, ("torch_compile", lambda inp=b_inputs, f=tc_fn: f(*inp), sync_torch))
                    except Exception as exc_tc:
                        tc_err = f"{type(exc_tc).__name__}: {exc_tc}"

                    with torch.no_grad():
                        ts = _bench_group_interleaved(runners, dev, warmup=warmup, trials=trials)

                    t_ms = ts["tenon"]
                    pt_ms = ts["pytorch_eager"]
                    mlx_ms = ts["mlx"]
                    tc_ms = ts.get("torch_compile")
                    b_raw = enrich_bench_entry(
                        {
                            "tenon_ms": round(t_ms, 4),
                            "pytorch_eager_ms": round(pt_ms, 4),
                            "torch_compile_ms": round(tc_ms, 4) if tc_ms is not None else None,
                            "torch_compile_error": tc_err,
                            "mlx_ms": round(mlx_ms, 4),
                        }
                    )
                    entry["bench"] = attach_heldout_roofline(
                        op_id,
                        b_raw,
                        inputs=b_inputs,
                        seed=seeds[0],
                        dtype=b_dt,
                    )
                    del b_inputs

                passed_count += 1
                zero_fallback_count += 1
                telemetry_hit_count += 1
                honeycomb_clean_count += 1

            except Exception as exc:
                op_failed = True
                os.environ.pop("TENON_PASS_TELEMETRY_LOG", None)
                os.environ.pop("TENON_TELEMETRY_TASK_TAG", None)
                entry["passed"] = False
                entry["status"] = "failed"
                entry["error"] = f"{type(exc).__name__}: {exc}"
            finally:
                gc.collect()
                torch.mps.empty_cache()

            if not op_failed:
                b_str = ""
                if "bench" in entry:
                    b = entry["bench"]
                    lag_flag = " [RED/LAG]" if b.get("is_lagging") else " [WIN]"
                    ind_s = f" vs_ind={b['speedup_vs_torch_compile']:.2f}x" if b.get("speedup_vs_torch_compile") is not None else ""
                    b_str = (
                        f" | tenon={b['tenon_ms']:.3f}ms vs_pt={b['speedup_vs_pytorch_eager']:.2f}x"
                        f"{ind_s} vs_mlx={b['speedup_vs_mlx']:.2f}x vs_best={b['speedup_vs_best']:.2f}x{lag_flag}"
                    )
                print(
                    f"  [PASS] {op_id:<34} err={entry['max_abs_err']:.2e} disp={entry['dispatch_count_per_call']} "
                    f"paths={entry['backend_paths']}{b_str}",
                    flush=True,
                )
            else:
                print(f"  [FAIL] {op_id:<34} {entry['error']}", flush=True)

            results.append(entry)

        if outer_telem_log and telem_log.is_file():
            telem_payload = telem_log.read_text(encoding="utf-8")
            if telem_payload:
                with open(outer_telem_log, "a", encoding="utf-8") as outer_fp:
                    outer_fp.write(telem_payload)
        if outer_telem_log:
            os.environ["TENON_PASS_TELEMETRY_LOG"] = outer_telem_log

    summary: dict[str, Any] = {
        "total_ops": len(ops),
        "passed": passed_count,
        "failed": len(ops) - passed_count,
        "pass_rate": round(passed_count / max(len(ops), 1), 4),
        "zero_fallback_count": zero_fallback_count,
        "telemetry_hit_count": telemetry_hit_count,
        "honeycomb_clean_count": honeycomb_clean_count,
        "ast_violation_files": len(ast_violations),
        "flashinfer_passed": sum(1 for r in results if r["suite"] == "flashinfer_bench" and r["passed"]),
        "flashinfer_total": sum(1 for r in results if r["suite"] == "flashinfer_bench"),
        "liger_passed": sum(1 for r in results if r["suite"] == "liger_kernel" and r["passed"]),
        "liger_total": sum(1 for r in results if r["suite"] == "liger_kernel"),
    }

    if bench:
        for grp_name, pred in (
            ("overall", lambda _r: True),
            ("flashinfer_bench", lambda r: r["suite"] == "flashinfer_bench"),
            ("liger_kernel", lambda r: r["suite"] == "liger_kernel"),
        ):
            summary[f"bench_{grp_name}"] = summarize_bench_group(
                [r for r in results if pred(r)],
                seed=seeds[0],
                dtype=str(dtypes[0]).split(".")[-1],
            )

    payload: dict[str, Any] = {
        "schema_version": 1,
        "mode": "bench" if bench else "correctness_only",
        "platform": "apple_m1_max",
        "torch_version": torch.__version__,
        "roofline_spec": M1_MAX_ROOFLINE.as_dict(),
        "seeds": seeds,
        "dtypes": [str(dt).split(".")[-1] for dt in dtypes],
        "manifest_sha256": manifest_hashes,
        "ast_violations": ast_violations,
        "summary": summary,
        "operators": results,
    }

    if out_path is not None:
        if out_path.resolve() == MANIFEST_PATH.resolve():
            raise ValueError("Output would replace the held-out definition manifest")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"[heldout] Wrote report to {out_path}", flush=True)

    if bench:
        print("", flush=True)
        print(format_bottleneck_ranking(payload, sort_by=sort_by, color_mode=color_mode), flush=True)

    print("[heldout] SUMMARY:", json.dumps(summary), flush=True)
    return 0 if passed_count == len(ops) and not ast_violations else 1


def _parse_dtypes(spec: str) -> list[torch.dtype]:
    key = spec.strip().lower()
    if key in ("fp32", "float32"):
        return [torch.float32]
    if key in ("fp16", "float16"):
        return [torch.float16]
    if key == "both":
        return [torch.float32, torch.float16]
    raise ValueError(f"Unsupported --dtype={spec!r}; choose fp32, fp16, or both")


def main() -> int:
    ap = argparse.ArgumentParser(description="Tenon on Apple M1 Max, 34 held-out operators")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--correctness-only", action="store_true", help="Run 3-seed correctness, 0-fallback, PassTelemetry & Honeycomb checks")
    mode.add_argument("--bench", action="store_true", help="Run correctness checks + interleaved latency vs PyTorch MPS, torch.compile, and MLX")
    mode.add_argument("--ref-selfcheck", action="store_true", help="Verify all 34 OpSpecs (FP32/FP16 MPS vs CPU FP64) and MLX baselines")
    mode.add_argument("--analyze", type=Path, default=None, help="Render bottleneck & Roofline SOL table offline from a benchmark JSON receipt")
    mode.add_argument("--compare", nargs=2, type=Path, metavar=("BEFORE_JSON", "AFTER_JSON"), default=None, help="Compare two benchmark JSON receipts")

    ap.add_argument("--ops", default="all", help="all, comma-separated op IDs, numeric indices, or ranges (e.g. 1-14,15)")
    ap.add_argument("--seeds", default=",".join(str(s) for s in DEFAULT_SEEDS), help="Comma-separated seeds (default: 42,123,999)")
    ap.add_argument("--dtype", default="fp32", help="fp32, fp16, or both (default: fp32)")
    ap.add_argument("--warmup", type=int, default=8, help="Warmup iterations per runner in --bench mode")
    ap.add_argument("--trials", type=int, default=20, help="Interleaved timed trials per runner in --bench mode")
    ap.add_argument("--sort-by", choices=("best", "mlx", "pt", "inductor", "sol"), default="best", help="Sort metric for bottleneck ranking table")
    ap.add_argument("--color", choices=("auto", "always", "never"), default="auto", help="ANSI color mode for bottleneck table")
    ap.add_argument("--out", type=Path, default=None, help="Write JSON to this path (default: console only)")
    ap.add_argument("--no-write", action="store_true", help="Skip writing JSON receipt to disk")
    args = ap.parse_args()

    if args.analyze is not None:
        payload = json.loads(args.analyze.read_text(encoding="utf-8"))
        print(format_bottleneck_ranking(payload, sort_by=args.sort_by, color_mode=args.color))
        return 0

    if args.compare is not None:
        before_p = json.loads(args.compare[0].read_text(encoding="utf-8"))
        after_p = json.loads(args.compare[1].read_text(encoding="utf-8"))
        print(format_comparison_table(before_p, after_p, color_mode=args.color))
        return 0

    ops = _select_ops(args.ops)
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    dtypes = _parse_dtypes(args.dtype)

    if not seeds:
        ap.error("--seeds must specify at least one seed")
    if args.trials < 1 or args.warmup < 0:
        ap.error("--trials must be positive and --warmup must be nonnegative")
    if args.ref_selfcheck:
        return run_ref_selfcheck(ops, seeds, verify_mlx=True)

    is_bench = bool(args.bench)
    out_path = None if args.no_write else args.out

    return evaluate_candidates(
        ops,
        seeds,
        dtypes,
        bench=is_bench,
        warmup=args.warmup,
        trials=args.trials,
        out_path=out_path,
        sort_by=args.sort_by,
        color_mode=args.color,
    )


if __name__ == "__main__":
    raise SystemExit(main())
