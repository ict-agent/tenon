"""Compiler pipeline, zero-copy ACL runtime bridge, PassTelemetry v1, and TorchComputeGuard.

Provides the interface connecting `ascend950triton` (frontend) to:
1. `platforms/ascend_950dt/compiler/` (`libTenonAscend950Pipeline.so`),
2. `platforms/ascend_950dt/verification/ascend950_honeycomb_check.py` (Layer-2 static safety),
3. `platforms/ascend_950dt/runtime/ascend950_runtime.py` (zero-copy AscendCL launcher).
"""

from __future__ import annotations

import ctypes
import importlib.util
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from ascend950triton.mlir_ast_lowering import LoweredMLIR

_PLATFORM_DIR = Path(__file__).resolve().parents[2]
_DEFAULT_PIPELINE_SO_CANDIDATES = (
    _PLATFORM_DIR / "compiler" / "build" / "libTenonAscend950Pipeline.so",
    _PLATFORM_DIR / "build" / "libTenonAscend950Pipeline.so",
)
_RUNTIME_PY = _PLATFORM_DIR / "runtime" / "ascend950_runtime.py"
_HONEYCOMB_PY = _PLATFORM_DIR / "verification" / "ascend950_honeycomb_check.py"


class AntiCheatViolation(RuntimeError):
    """Raised when a forbidden PyTorch/ATen/torch_npu compute fallback executes."""


_ALLOWED_NON_COMPUTE_ATEN: frozenset[str] = frozenset(
    {
        "aten.empty.memory_format",
        "aten.empty_strided.default",
        "aten.empty_like.default",
        "aten.new_empty.default",
        "aten.new_empty_strided.default",
        "aten.zeros.default",
        "aten.zeros_like.default",
        "aten.ones.default",
        "aten.full.default",
        "aten.fill_.Scalar",
        "aten.zero_.default",
        "aten.copy_.default",
        "aten.view.default",
        "aten._unsafe_view.default",
        "aten.reshape.default",
        "aten.as_strided.default",
        "aten.slice.Tensor",
        "aten.select.int",
        "aten.unsqueeze.default",
        "aten.squeeze.default",
        "aten.squeeze.dim",
        "aten.expand.default",
        "aten.permute.default",
        "aten.transpose.int",
        "aten.t.default",
        "aten.contiguous.default",
        "aten.alias.default",
        "aten.detach.default",
        "aten.clone.default",
        "aten.narrow.default",
        "aten.split.Tensor",
        "aten.chunk.default",
        "aten.cat.default",
        "aten.stack.default",
        "aten.is_same_size.default",
        "aten._local_scalar_dense.default",
        "aten.item.default",
        "aten.scalar_tensor.default",
        "aten.lift_fresh_copy.default",
        "aten.to.dtype",
        "aten._to_copy.default",
    }
)


def _make_torch_compute_guard_cls() -> type:
    try:
        from torch.utils._python_dispatch import TorchDispatchMode

        class _TorchComputeGuard(TorchDispatchMode):
            """Blocks any disallowed ATen or torch_npu compute op during kernel dispatch."""

            def __init__(self, strict: bool = True) -> None:
                super().__init__()
                self.strict = strict
                self.disallowed_calls: list[str] = []

            def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
                name = str(func)
                allowed = (
                    name in _ALLOWED_NON_COMPUTE_ATEN
                    or name.startswith("aten.empty")
                    or name.startswith("aten.new_empty")
                )
                if not allowed:
                    self.disallowed_calls.append(name)
                    if self.strict:
                        raise AntiCheatViolation(
                            f"TorchComputeGuard blocked disallowed compute fallback: {name}"
                        )
                return func(*args, **(kwargs or {}))

        return _TorchComputeGuard
    except ImportError:
        class _UnavailableGuard:
            def __init__(self, strict: bool = True) -> None:
                raise RuntimeError("TorchComputeGuard requires PyTorch with TorchDispatchMode")

        return _UnavailableGuard


TorchComputeGuard = _make_torch_compute_guard_cls()


# ---------------------------------------------------------------------------
# PassTelemetry v1
# ---------------------------------------------------------------------------


@dataclass
class PassEvent:
    """Single pass or selector decision entry in PassTelemetry v1."""

    pass_name: str
    triggered: bool
    decision_branch: str
    reason: str
    features: dict[str, Any] = field(default_factory=dict)
    ir_delta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "pass": self.pass_name,
            "triggered": bool(self.triggered),
            "decision_branch": str(self.decision_branch),
            "reason": str(self.reason),
            "features": dict(self.features),
            "ir_delta": dict(self.ir_delta),
        }


@dataclass
class PassTelemetryRecord:
    """Per-kernel PassTelemetry v1 JSON payload."""

    kernel_name: str
    op_family: str = "general"
    backend_path: str = "ascend950_mlir"
    target: str = "ascend_950dt"
    schema_version: int = 1
    pass_events: list[PassEvent] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "target": self.target,
            "kernel_name": self.kernel_name,
            "op_family": self.op_family,
            "backend_path": self.backend_path,
            "pass_events": [e.to_dict() for e in self.pass_events],
        }

    def to_json(self, *, indent: int | None = None) -> str:
        return json.dumps(self.to_dict(), indent=indent)


_TELEMETRY_HISTORY: list[PassTelemetryRecord] = []


def record_telemetry(rec: PassTelemetryRecord) -> None:
    _TELEMETRY_HISTORY.append(rec)


def get_telemetry_history() -> list[PassTelemetryRecord]:
    return list(_TELEMETRY_HISTORY)


def clear_telemetry_history() -> None:
    _TELEMETRY_HISTORY.clear()


def export_telemetry_json(path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = [rec.to_dict() for rec in _TELEMETRY_HISTORY]
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out


def _build_frontend_telemetry(lowered: LoweredMLIR) -> PassTelemetryRecord:
    audit = lowered.audit
    has_dot = audit.dot_count > 0
    hints = sorted(lowered.tlx_hints.keys())
    event = PassEvent(
        pass_name="Ascend950FrontendAstLoweringPass",
        triggered=True,
        decision_branch="cube_and_vector" if has_dot else "general_vector",
        reason=(
            f"lowered {audit.load_count} loads, {audit.store_count + audit.atomic_count} stores, "
            f"{audit.dot_count} dots, {audit.loop_count} loops"
        ),
        features={
            "ast_loads": audit.load_count,
            "ast_stores": audit.store_count,
            "ast_atomics": audit.atomic_count,
            "ast_dots": audit.dot_count,
            "ast_loops": audit.loop_count,
            "tlx_hints": hints,
            "mlir_bytes": len(lowered.mlir.encode("utf-8")),
        },
        ir_delta={
            "num_runtime_params": len(lowered.runtime_params),
            "num_constexprs": len(lowered.constexprs),
        },
    )
    return PassTelemetryRecord(
        kernel_name=lowered.kernel_name,
        op_family="general_cube" if has_dot else "general_vector",
        backend_path="ascend950_mlir",
        pass_events=[event],
    )


def _merge_compiler_telemetry(rec: PassTelemetryRecord, raw_json: str | Mapping[str, Any] | None) -> None:
    if not raw_json:
        return
    data = json.loads(raw_json) if isinstance(raw_json, str) else dict(raw_json)
    if "op_family" in data:
        rec.op_family = str(data["op_family"])
    if "backend_path" in data:
        rec.backend_path = str(data["backend_path"])
    for ev in data.get("pass_events", ()):
        rec.pass_events.append(
            PassEvent(
                pass_name=str(ev.get("pass", "unknown")),
                triggered=bool(ev.get("triggered", False)),
                decision_branch=str(ev.get("decision_branch", "default")),
                reason=str(ev.get("reason", "")),
                features=dict(ev.get("features", {})),
                ir_delta=dict(ev.get("ir_delta", {})),
            )
        )


# ---------------------------------------------------------------------------
# Compiler Backend (`libTenonAscend950Pipeline.so`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CompileOutput:
    """Output artifact produced by the Ascend 950DT MLIR compiler pipeline."""

    asc_source: str
    func_name: str
    metadata: dict[str, Any]
    telemetry: PassTelemetryRecord
    backend: str


_PIPELINE_LIB_CACHE: ctypes.CDLL | None = None
_LIBC_FREE: Any = None


def _find_pipeline_so() -> Path | None:
    env_p = os.environ.get("PHYLON_ASCEND950_LIB", "").strip()
    if env_p:
        p = Path(env_p)
        if not p.is_file():
            raise RuntimeError(f"Missing compiler library: {p}")
        return p.resolve()
    for cand in _DEFAULT_PIPELINE_SO_CANDIDATES:
        if cand.is_file():
            return cand
    return None


def _free_c_str(lib: ctypes.CDLL, ptr: ctypes.c_void_p) -> None:
    global _LIBC_FREE
    if not ptr.value:
        return
    if hasattr(lib, "tenon_ascend950_free_str"):
        lib.tenon_ascend950_free_str(ptr)
        return
    if hasattr(lib, "tenon_ascend950_free_string"):
        lib.tenon_ascend950_free_string(ptr)
        return
    if _LIBC_FREE is None:
        libc = ctypes.CDLL(None)
        libc.free.argtypes = [ctypes.c_void_p]
        libc.free.restype = None
        _LIBC_FREE = libc.free
    _LIBC_FREE(ptr)


def _compile_via_shared_lib(so_path: Path, mlir: str, options: Mapping[str, Any]) -> tuple[str, dict[str, Any], str]:
    global _PIPELINE_LIB_CACHE
    if _PIPELINE_LIB_CACHE is None or getattr(_PIPELINE_LIB_CACHE, "_name", "") != str(so_path):
        lib = ctypes.CDLL(str(so_path))
        lib.tenon_ascend950_compile_mlir.argtypes = [
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.tenon_ascend950_compile_mlir.restype = ctypes.c_int
        for free_sym in ("tenon_ascend950_free_str", "tenon_ascend950_free_string"):
            if hasattr(lib, free_sym):
                fn = getattr(lib, free_sym)
                fn.argtypes = [ctypes.c_void_p]
                fn.restype = None
        _PIPELINE_LIB_CACHE = lib
    lib = _PIPELINE_LIB_CACHE

    out_asc = ctypes.c_void_p()
    out_meta = ctypes.c_void_p()
    out_tel = ctypes.c_void_p()
    out_err = ctypes.c_void_p()
    try:
        rc = lib.tenon_ascend950_compile_mlir(
            mlir.encode("utf-8"),
            json.dumps(dict(options)).encode("utf-8"),
            ctypes.byref(out_asc),
            ctypes.byref(out_meta),
            ctypes.byref(out_tel),
            ctypes.byref(out_err),
        )
        err_str = ctypes.string_at(out_err.value).decode("utf-8", errors="replace") if out_err.value else ""
        if rc != 0:
            raise RuntimeError(f"libTenonAscend950Pipeline.so compilation failed (rc={rc}): {err_str}")
        asc_src = ctypes.string_at(out_asc.value).decode("utf-8") if out_asc.value else ""
        meta_txt = ctypes.string_at(out_meta.value).decode("utf-8") if out_meta.value else "{}"
        tel_txt = ctypes.string_at(out_tel.value).decode("utf-8") if out_tel.value else "{}"
        return asc_src, json.loads(meta_txt or "{}"), tel_txt
    finally:
        for ptr in (out_asc, out_meta, out_tel, out_err):
            _free_c_str(lib, ptr)


def verify_emitted_asc(asc_source: str, metadata: Mapping[str, Any]) -> None:
    """Require a positive result from the bundled checker before loading device code."""
    if not asc_source.strip():
        raise RuntimeError("The compiler returned empty Ascend source")
    if not _HONEYCOMB_PY.is_file():
        raise RuntimeError(f"Missing Ascend source checker: {_HONEYCOMB_PY}")
    spec = importlib.util.spec_from_file_location("phylon_ascend950_checker", _HONEYCOMB_PY)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load Ascend source checker: {_HONEYCOMB_PY}")
    checker = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = checker
    spec.loader.exec_module(checker)
    report = checker.check_asc_source(asc_source, dict(metadata))
    if report.ok is not True:
        raise RuntimeError(f"Ascend source check failed: {report.violations}")


def compile_mlir_to_asc(
    lowered: LoweredMLIR,
    options: Mapping[str, Any] | None = None,
) -> CompileOutput:
    """Compile TenonHL MLIR into standalone `.asc` + metadata + PassTelemetry v1."""
    opts = dict(options or {})
    opts.setdefault("target", "ascend_950dt")
    opts.setdefault("kernel_name", lowered.kernel_name)
    telemetry = _build_frontend_telemetry(lowered)

    so_path = _find_pipeline_so()
    if so_path is None:
        raise RuntimeError(
            "Build platforms/ascend_950dt/compiler or set PHYLON_ASCEND950_LIB "
            "to the path of libTenonAscend950Pipeline.so."
        )
    asc_src, meta, raw_tel = _compile_via_shared_lib(so_path, lowered.mlir, opts)
    verify_emitted_asc(asc_src, meta)
    _merge_compiler_telemetry(telemetry, raw_tel)
    record_telemetry(telemetry)

    func_name = str(meta.get("entry_name") or meta.get("func_name") or lowered.kernel_name)
    return CompileOutput(
        asc_source=asc_src,
        func_name=func_name,
        metadata=meta,
        telemetry=telemetry,
        backend=so_path.name,
    )


# ---------------------------------------------------------------------------
# Zero-Copy ACL Runtime Bridge (`platforms/ascend_950dt/runtime/`)
# ---------------------------------------------------------------------------

_LOADED_RUNTIME_MOD: Any = None


def load_acl_runtime() -> Any:
    """Load the AscendCL binding shipped with this target."""
    global _LOADED_RUNTIME_MOD
    if _LOADED_RUNTIME_MOD is not None:
        return _LOADED_RUNTIME_MOD

    rt_path = _RUNTIME_PY
    if not rt_path.is_file():
        raise RuntimeError(f"Missing ACL runtime module: {rt_path}")
    spec = importlib.util.spec_from_file_location("phylon_ascend950_runtime_mod", rt_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load runtime module from {rt_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["phylon_ascend950_runtime_mod"] = mod
    spec.loader.exec_module(mod)
    build_dir = os.environ.get("PHYLON_ASCEND950_RUNTIME_BUILD_DIR")
    if build_dir:
        mod.DEFAULT_BUILD_DIR = Path(build_dir).resolve()
        if not (mod.DEFAULT_BUILD_DIR / mod.DEFAULT_LIB_NAME).is_file():
            raise RuntimeError(f"Missing native runtime in {mod.DEFAULT_BUILD_DIR}")
    _LOADED_RUNTIME_MOD = mod
    return mod


def dispatch_count() -> int:
    """Return native ACL kernel dispatch count (for zero-fallback verification)."""
    return int(load_acl_runtime().dispatch_count())


def reset_dispatch_count() -> None:
    """Reset native ACL kernel dispatch counter."""
    load_acl_runtime().reset_dispatch_count()


def compile_and_load_asc(
    asc_source: str,
    func_name: str,
    *,
    arg_types: Sequence[str | int] | None = None,
    dyn_ubuf_size: int | None = None,
) -> Any:
    """Compile standalone `.asc` via CANN 9.3.0 `bisheng` + `ld.lld` and load `.aibin` via ACL."""
    rt = load_acl_runtime()
    return rt.compile_asc(
        asc_source,
        func_name,
        arg_types=arg_types,
        dyn_ubuf_size=dyn_ubuf_size,
    )


__all__ = [
    "AntiCheatViolation",
    "TorchComputeGuard",
    "PassEvent",
    "PassTelemetryRecord",
    "CompileOutput",
    "record_telemetry",
    "get_telemetry_history",
    "clear_telemetry_history",
    "export_telemetry_json",
    "load_acl_runtime",
    "compile_mlir_to_asc",
    "compile_and_load_asc",
    "verify_emitted_asc",
    "dispatch_count",
    "reset_dispatch_count",
]
