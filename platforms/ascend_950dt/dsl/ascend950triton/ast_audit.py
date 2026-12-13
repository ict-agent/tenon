"""Static AST portability and anti-cheat auditor for Tenon Ascend 950DT kernels."""

from __future__ import annotations

import ast
import inspect
import textwrap
from dataclasses import dataclass
from typing import Callable, Any

from ascend950triton import tlx

TRITON_NS = frozenset({"tl", "language"})
TLX_NS = frozenset({"tlx"})
_FORBIDDEN_CALL_NS = frozenset({"torch", "F", "nn", "torch_npu", "triton_ascend"})
_FORBIDDEN_WRAPPER_CALLS = frozenset(
    {
        "matmul",
        "mm",
        "bmm",
        "addmm",
        "linear",
        "conv1d",
        "conv2d",
        "conv3d",
        "conv_transpose1d",
        "conv_transpose2d",
        "conv_transpose3d",
        "scaled_dot_product_attention",
        "layer_norm",
        "group_norm",
        "batch_norm",
        "instance_norm",
        "rms_norm",
        "softmax",
        "log_softmax",
        "cross_entropy",
        "max_pool1d",
        "max_pool2d",
        "max_pool3d",
        "avg_pool1d",
        "avg_pool2d",
        "avg_pool3d",
    }
)


class ASTAuditError(ValueError):
    """Raised when a kernel fails Tenon's static portability/anti-cheat audit."""


@dataclass(frozen=True)
class ASTAuditReport:
    """Summary emitted by `verify_portable_kernel_ast`."""

    passed: bool
    kernel_name: str
    load_count: int
    store_count: int
    atomic_count: int
    dot_count: int
    loop_count: int
    tlx_hints: tuple[str, ...]
    violations: tuple[str, ...] = ()


def parse_kernel_ast(fn_or_src: Callable[..., Any] | str) -> tuple[ast.FunctionDef, str]:
    """Parse a Python kernel callable (or `@jit` wrapper) or source string into its `ast.FunctionDef`."""
    target = getattr(fn_or_src, "fn", fn_or_src)
    raw = target if isinstance(target, str) else inspect.getsource(target)
    src = textwrap.dedent(raw)
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            return node, src
    raise ValueError(f"Could not find a top-level function definition in {fn_or_src!r}")


def verify_portable_kernel_ast(
    fn_or_src: Callable[..., Any] | str,
    *,
    require_mem_ops: bool = True,
) -> ASTAuditReport:
    """Statically audit a kernel AST against Tenon anti-overfitting rules.

    Enforces:
    1. Only allowlisted orthogonal `tlx.*` hints may appear (no whole-op stubs).
    2. No `variant="..."`, no `func_name == ...` dispatch, no `torch`/`F`/`torch_npu` calls.
    3. Explicit `tl.load` and `tl.store` (or `tl.atomic_add`) memory ops exist.
    """
    func_def, _ = parse_kernel_ast(fn_or_src)
    violations: list[str] = []
    loads = stores = atomics = dots = loops = 0
    hints: list[str] = []

    for node in ast.walk(func_def):
        if isinstance(node, ast.For):
            loops += 1
        elif isinstance(node, ast.Compare):
            for part in [node.left, *node.comparators]:
                if isinstance(part, ast.Name) and part.id in ("func_name", "__name__"):
                    violations.append(
                        f"Line {node.lineno}: forbidden function-name string dispatch ({part.id})"
                    )
        elif isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg == "variant":
                    violations.append(
                        f"Line {node.lineno}: forbidden per-operator variant='...' dispatch keyword"
                    )
            if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                ns, attr = node.func.value.id, node.func.attr
                if ns in TLX_NS:
                    if attr not in tlx.ALLOWED_TLX_HINTS:
                        violations.append(
                            f"Line {node.lineno}: disallowed whole-op stub 'tlx.{attr}()'; "
                            f"allowed orthogonal hints: {sorted(tlx.ALLOWED_TLX_HINTS)}"
                        )
                    else:
                        hints.append(attr)
                elif ns in _FORBIDDEN_CALL_NS:
                    violations.append(
                        f"Line {node.lineno}: forbidden host/framework fallback call '{ns}.{attr}()' inside kernel"
                    )
                elif ns in TRITON_NS:
                    if attr == "load":
                        loads += 1
                    elif attr == "store":
                        stores += 1
                    elif attr == "atomic_add":
                        atomics += 1
                    elif attr == "dot":
                        dots += 1

    if require_mem_ops:
        if loads == 0:
            violations.append(
                f"Kernel '{func_def.name}' must contain at least one explicit tl.load() operation"
            )
        if (stores + atomics) == 0:
            violations.append(
                f"Kernel '{func_def.name}' must contain at least one explicit tl.store() or tl.atomic_add() operation"
            )

    report = ASTAuditReport(
        passed=(len(violations) == 0),
        kernel_name=func_def.name,
        load_count=loads,
        store_count=stores,
        atomic_count=atomics,
        dot_count=dots,
        loop_count=loops,
        tlx_hints=tuple(dict.fromkeys(hints)),
        violations=tuple(violations),
    )
    if not report.passed:
        raise ASTAuditError(
            f"Portable kernel AST audit failed for '{func_def.name}':\n  - "
            + "\n  - ".join(violations)
        )
    return report


def static_ast_audit_source(source: str) -> list[str]:
    """Audit a Python module/wrapper source string for forbidden framework compute fallbacks."""
    violations: list[str] = []
    tree = ast.parse(textwrap.dedent(source))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg == "variant":
                    violations.append(f"Line {node.lineno}: forbidden variant='...' dispatch")
            if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                ns, attr = node.func.value.id, node.func.attr
                if ns in TLX_NS and attr not in tlx.ALLOWED_TLX_HINTS:
                    violations.append(f"Line {node.lineno}: disallowed tlx.{attr}() stub")
                if ns == "torch_npu" and attr.startswith("npu_"):
                    violations.append(f"Line {node.lineno}: forbidden torch_npu.{attr}() fallback")
                if ns in ("torch", "F") and attr in _FORBIDDEN_WRAPPER_CALLS:
                    violations.append(f"Line {node.lineno}: forbidden {ns}.{attr}() compute fallback")
    return violations


__all__ = [
    "TRITON_NS",
    "TLX_NS",
    "ASTAuditError",
    "ASTAuditReport",
    "parse_kernel_ast",
    "verify_portable_kernel_ast",
    "static_ast_audit_source",
]
