"""Thin Python wrapper around the native `_C` AMD C++20 compiler and HIP runtime."""

from __future__ import annotations

import fcntl
import importlib
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

# AMD CDNA2 (gfx90a) & CDNA3 (gfx942) architectural constants
CDNA_WAVE_SIZE = 64
CDNA_MAX_THREADS_PER_BLOCK = 1024
CDNA_OCCUPANCY_CLIFF_BYTES = 32768   # 32 KiB 2-WGP/CU occupancy cliff
CDNA_HARD_LDS_BYTES = 65536          # 64 KiB hard LDS ceiling per CU/WGP

PASS_OVERRIDES_ENV_VAR = "TENON_AMD_PASS_OVERRIDES"
TELEMETRY_LOG_ENV_VAR = "TENON_PASS_TELEMETRY_LOG"
TELEMETRY_TASK_TAG_ENV_VAR = "TENON_TELEMETRY_TASK_TAG"

_C_MOD: Any = None
_DETECTED_AMD_ARCH: str | None = None
_LAST_TELEMETRY_JSON: str = ""
_PY_CACHE_EPOCH: int = 0
_PY_CACHE_EPOCH_INIT: bool = False
_TELEM_LOG_ACTIVE: bool = bool(os.environ.get(TELEMETRY_LOG_ENV_VAR, "").strip())
_TELEMETRY_LOGGED_KEYS: set[tuple[Any, ...]] = set()


def detect_amd_arch(default: str = "gfx942") -> str:
    """Detect target CDNA architecture (`gfx942` for MI300X or `gfx90a` for MI210)."""
    global _DETECTED_AMD_ARCH
    env_arch = os.environ.get("TENON_AMD_ARCH", "").strip().lower()
    if env_arch in ("gfx90a", "gfx942"):
        return env_arch
    if _DETECTED_AMD_ARCH is not None:
        return _DETECTED_AMD_ARCH
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            gcn_arch = str(getattr(props, "gcnArchName", "") or "").lower()
            if "gfx942" in gcn_arch:
                _DETECTED_AMD_ARCH = "gfx942"
                return _DETECTED_AMD_ARCH
            if "gfx90a" in gcn_arch:
                _DETECTED_AMD_ARCH = "gfx90a"
                return _DETECTED_AMD_ARCH
    except Exception:
        pass
    return default


def _require_C() -> Any:
    global _C_MOD
    if _C_MOD is not None:
        return _C_MOD

    _C_MOD = importlib.import_module("amd_triton._C")
    return _C_MOD


def native_library_available() -> bool:
    """Return True if the compiled AMD native C++ extension (_C) is importable."""
    try:
        _require_C()
        return True
    except Exception:
        return False


def _parse_pass_overrides(pass_overrides: Mapping[str, Any] | str | None) -> dict[str, str]:
    if not pass_overrides:
        return {}
    if isinstance(pass_overrides, Mapping):
        return {str(k).strip(): str(v).strip() for k, v in pass_overrides.items() if str(k).strip()}
    out: dict[str, str] = {}
    for item in str(pass_overrides).split(","):
        item = item.strip()
        if not item:
            continue
        if "=" in item:
            k, v = item.split("=", 1)
            if k.strip():
                out[k.strip()] = v.strip()
        else:
            out[item] = "1"
    return out


def _normalize_pass_overrides(
    pass_overrides: Mapping[str, Any] | str | None,
    *,
    include_env: bool = True,
) -> dict[str, str]:
    merged: dict[str, str] = {}
    if include_env:
        raw = os.environ.get(PASS_OVERRIDES_ENV_VAR, "")
        if raw:
            merged.update(_parse_pass_overrides(raw))
    if pass_overrides:
        merged.update(_parse_pass_overrides(pass_overrides))
    return merged


def get_env_pass_overrides_key() -> tuple[tuple[str, str], ...]:
    raw = os.environ.get(PASS_OVERRIDES_ENV_VAR, "")
    if not raw:
        return ()
    return tuple(sorted(_parse_pass_overrides(raw).items()))


def _is_telemetry_env_set() -> bool:
    return bool(os.environ.get(TELEMETRY_LOG_ENV_VAR, "").strip())


def refresh_telemetry_env() -> bool:
    global _TELEM_LOG_ACTIVE
    _TELEM_LOG_ACTIVE = _is_telemetry_env_set()
    return _TELEM_LOG_ACTIVE


def log_bound_telemetry(
    telemetry_json: str | Mapping[str, Any],
    kernel_fn: str,
    cache_key: Any,
    *,
    qualname: str | None = None,
    pass_overrides: str = "",
) -> bool:
    telem_log_path = os.environ.get(TELEMETRY_LOG_ENV_VAR, "").strip()
    if not telem_log_path or not telemetry_json:
        return False
    task_tag = os.environ.get(TELEMETRY_TASK_TAG_ENV_VAR, "")
    qname = qualname if qualname is not None else str(kernel_fn)
    dedup_key = (telem_log_path, task_tag, qname, repr(cache_key))
    if dedup_key in _TELEMETRY_LOGGED_KEYS:
        return False
    telemetry_dict = json.loads(telemetry_json) if isinstance(telemetry_json, str) else dict(telemetry_json)
    if not telemetry_dict:
        return False
    _TELEMETRY_LOGGED_KEYS.add(dedup_key)
    rec = {
        "event": "compile",
        "pid": os.getpid(),
        "task_tag": task_tag,
        "kernel_fn": str(kernel_fn),
        "pass_overrides": pass_overrides,
        "telemetry": telemetry_dict,
    }
    try:
        with open(telem_log_path, "a", encoding="utf-8") as fp:
            fcntl.flock(fp.fileno(), fcntl.LOCK_EX)
            try:
                fp.write(json.dumps(rec, separators=(",", ":")) + "\n")
                fp.flush()
            finally:
                fcntl.flock(fp.fileno(), fcntl.LOCK_UN)
        return True
    except OSError:
        return False


def compile_mlir_to_hip(
    mlir_text: str,
    *,
    verify_ir: bool = True,
    dump_ir: bool = False,
    fast_math: bool = True,
    target: str | None = None,
    pass_overrides: Mapping[str, Any] | str | None = None,
) -> Any:
    global _LAST_TELEMETRY_JSON
    refresh_telemetry_env()
    c = _require_C()
    eff_target = str(target) if target else detect_amd_arch()
    res = c.compile_mlir_to_hip(
        str(mlir_text),
        bool(verify_ir),
        bool(dump_ir),
        bool(fast_math),
        eff_target,
        _normalize_pass_overrides(pass_overrides, include_env=True),
    )
    if getattr(res, "telemetry_json", ""):
        _LAST_TELEMETRY_JSON = str(res.telemetry_json)
    return res


def compile_hip_kernel(
    hip_source: str,
    kernel_name: str,
    *,
    dynamic_lds_bytes: int = 0,
    fast_math: bool = True,
    arch: str | None = None,
) -> int:
    eff_arch = str(arch) if arch else detect_amd_arch()
    return int(
        _require_C().compile_hip_kernel(
            str(hip_source),
            str(kernel_name),
            int(dynamic_lds_bytes),
            bool(fast_math),
            eff_arch,
        )
    )


def compile_hip_offline(
    hip_source: str,
    kernel_name: str,
    *,
    arch: str = "gfx942",
    out_dir: str | Path = "",
    fast_math: bool = True,
) -> Any:
    return _require_C().compile_hip_offline(
        str(hip_source),
        str(kernel_name),
        str(arch),
        str(out_dir),
        bool(fast_math),
    )


def create_fast_launcher(
    kernel_id: int,
    kinds: Sequence[str],
    block: Sequence[int] | int,
    dynamic_lds_bytes: int = 0,
) -> Any:
    b = (int(block), 1, 1) if isinstance(block, int) else tuple(int(x) for x in block)
    return _require_C().create_fast_launcher(int(kernel_id), list(kinds), list(b), int(dynamic_lds_bytes))


def launch_kernel(
    kernel_id: int,
    grid: Sequence[int] | int,
    block: Sequence[int] | int,
    dynamic_lds_bytes: int,
    stream_ptr: int,
    args: Sequence[tuple[str, Any]],
) -> None:
    g = (int(grid), 1, 1) if isinstance(grid, int) else tuple(int(x) for x in grid)
    b = (int(block), 1, 1) if isinstance(block, int) else tuple(int(x) for x in block)
    _require_C().launch_kernel(int(kernel_id), list(g), list(b), int(dynamic_lds_bytes), int(stream_ptr), list(args))


def get_kernel_stats(kernel_id: int) -> dict[str, Any]:
    st = _require_C().get_kernel_stats(int(kernel_id))
    return {
        "arch": st.arch,
        "hsaco_path": st.hsaco_path,
        "hsaco_bytes": st.hsaco_bytes,
        "build_log": st.build_log,
    }


def get_dispatch_count() -> int:
    return int(_require_C().get_dispatch_count())


dispatch_count = get_dispatch_count


def reset_dispatch_count() -> None:
    _require_C().reset_dispatch_count()


def synchronize(stream_ptr: int = 0) -> None:
    _require_C().synchronize(int(stream_ptr))


def clear_cache() -> None:
    global _PY_CACHE_EPOCH, _PY_CACHE_EPOCH_INIT
    c = _require_C()
    c.clear_cache()
    _PY_CACHE_EPOCH = int(c.get_cache_epoch())
    _PY_CACHE_EPOCH_INIT = True


def get_cache_epoch() -> int:
    global _PY_CACHE_EPOCH, _PY_CACHE_EPOCH_INIT
    if not _PY_CACHE_EPOCH_INIT:
        _PY_CACHE_EPOCH = int(_require_C().get_cache_epoch())
        _PY_CACHE_EPOCH_INIT = True
    return _PY_CACHE_EPOCH


def fast_cache_epoch() -> int:
    return _PY_CACHE_EPOCH if _PY_CACHE_EPOCH_INIT else get_cache_epoch()


def set_last_telemetry(telemetry_json: str) -> None:
    global _LAST_TELEMETRY_JSON
    _LAST_TELEMETRY_JSON = str(telemetry_json or "")


def get_last_telemetry() -> dict[str, Any] | None:
    if not _LAST_TELEMETRY_JSON:
        return None
    try:
        return json.loads(_LAST_TELEMETRY_JSON)
    except ValueError:
        return None
