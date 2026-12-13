"""Tenon AMD CDNA2/CDNA3 (`gfx90a` MI210 / `gfx942` MI300X) unified Triton + tlx frontend."""

from __future__ import annotations

import os
from pathlib import Path

# Resolve only this package's native extension, even alongside other backends.
_build = os.environ.get("TENON_AMD_BUILD_DIR") or Path(__file__).resolve().parents[2] / "build"
for _dir in (Path(_build) / "amd_triton", Path(_build)):
    if _dir.is_dir():
        __path__.append(str(_dir))

from . import language
from . import language as tl
from . import runtime
from . import tlx
from .jit import CompiledHipKernel, JITFunction, cdiv, jit
from .autotune import (
    Autotuner,
    Config,
    Heuristics,
    autotune,
    heuristics,
    roofline_filter_configs,
)

__all__ = [
    "Autotuner",
    "CompiledHipKernel",
    "Config",
    "Heuristics",
    "JITFunction",
    "autotune",
    "cdiv",
    "heuristics",
    "jit",
    "language",
    "roofline_filter_configs",
    "runtime",
    "tl",
    "tlx",
]
