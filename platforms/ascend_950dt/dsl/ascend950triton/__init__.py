"""Tenon unified Triton+`tlx` frontend for Huawei Ascend 950DT (dav-3510)."""

from __future__ import annotations

import sys
import types

from ascend950triton import driver, language, tlx
runtime = driver
from ascend950triton.driver import (
    AntiCheatViolation,
    PassEvent,
    PassTelemetryRecord,
    TorchComputeGuard,
    clear_telemetry_history,
    dispatch_count,
    export_telemetry_json,
    get_telemetry_history,
    reset_dispatch_count,
)
from ascend950triton.jit import (
    Autotuner, CompiledKernel, Config, Heuristics, JITFunction, TraceKernelEntry,
    autotune, clear_compiled_trace, get_compiled_trace, heuristics, jit, set_trace_enabled,
)
from ascend950triton.language import cdiv, next_power_of_2
from ascend950triton.mlir_ast_lowering import (
    ASTAuditError,
    ASTAuditReport,
    LoweredMLIR,
    ParamSpec,
    lower_kernel_to_mlir,
    static_ast_audit_source,
    verify_portable_kernel_ast,
)


def _make_triton_compat_module() -> types.ModuleType:
    mod = types.ModuleType("ascend950triton.triton_compat")
    mod.__doc__ = "Drop-in Triton compatibility namespace (`import ascend950triton.triton_compat as triton`)."
    mod.jit = jit
    mod.autotune = autotune
    mod.heuristics = heuristics
    mod.Heuristics = Heuristics
    mod.Config = Config
    mod.cdiv = cdiv
    mod.next_power_of_2 = next_power_of_2
    mod.language = language
    mod.tl = language
    mod.tlx = tlx
    mod.driver = driver
    sys.modules.setdefault("ascend950triton.triton_compat", mod)
    return mod


triton_compat = _make_triton_compat_module()

__all__ = [
    "ASTAuditError",
    "ASTAuditReport",
    "AntiCheatViolation",
    "Autotuner",
    "CompiledKernel",
    "TraceKernelEntry",
    "clear_compiled_trace",
    "get_compiled_trace",
    "set_trace_enabled",
    "Config",
    "Heuristics",
    "JITFunction",
    "LoweredMLIR",
    "ParamSpec",
    "PassEvent",
    "PassTelemetryRecord",
    "TorchComputeGuard",
    "autotune",
    "cdiv",
    "clear_telemetry_history",
    "dispatch_count",
    "driver",
    "export_telemetry_json",
    "get_telemetry_history",
    "heuristics",
    "jit",
    "language",
    "lower_kernel_to_mlir",
    "next_power_of_2",
    "reset_dispatch_count",
    "static_ast_audit_source",
    "tlx",
    "triton_compat",
    "verify_portable_kernel_ast",
]
def __getattr__(name: str):
    if name == "ops":
        import importlib
        return importlib.import_module('ascend950triton.ops')
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__version__ = "0.1.0-mlir"
