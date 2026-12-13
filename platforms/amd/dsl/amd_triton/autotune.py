"""Roofline-guided `@amd_triton.autotune`, `@heuristics`, and persistent cache for CDNA2/CDNA3."""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import statistics
import tempfile
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch

from . import language as tl
from . import runtime as rt
from .jit import CompiledHipKernel, JITFunction

_DISK_CACHE_VERSION = 1


def _is_disk_cache_disabled() -> bool:
    return os.environ.get("AMD_DISABLE_AUTOTUNE_CACHE", "").strip().lower() in {"1", "true", "yes", "on"}


def get_autotune_cache_dir() -> Path:
    env_dir = os.environ.get("TENON_AMD_CACHE_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser() / "autotune"
    tr_dir = os.environ.get("TRITON_CACHE_DIR", "").strip()
    if tr_dir:
        return Path(tr_dir).expanduser() / "tenon_amd_autotune"
    return Path.home() / ".cache" / "tenon_amd" / "autotune"


def _canonicalize_json(val: Any) -> Any:
    if isinstance(val, tl.constexpr):
        val = val.value
    if val is None or isinstance(val, (bool, int, float, str)):
        return val
    if isinstance(val, tl.dtype):
        return f"dtype:{val.name}"
    if isinstance(val, (tuple, list)):
        return [_canonicalize_json(x) for x in val]
    if isinstance(val, Mapping):
        return {str(k): _canonicalize_json(v) for k, v in sorted(val.items(), key=lambda kv: str(kv[0]))}
    return repr(val)


def _unwrap_jit(fn: Any) -> JITFunction:
    cur = fn
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, JITFunction):
            return cur
        cur = getattr(cur, "fn", None)
    raise TypeError("Expected an @amd_triton.jit function")


def _wrap_grid(grid: Any, extra_meta: Mapping[str, Any]) -> Any:
    if not callable(grid) or not extra_meta:
        return grid
    snap = dict(extra_meta)

    def _wrapped(meta: dict[str, Any]) -> Any:
        merged = dict(snap)
        merged.update(meta)
        return grid(merged)

    return _wrapped


class Config:
    """Autotuning candidate schedule configuration compatible with `triton.Config`."""

    def __init__(
        self,
        kwargs: dict[str, Any],
        *,
        num_warps: int = 4,
        num_stages: int = 2,
        waves_per_eu: int = 2,
        matrix_instr_nonkdim: int = 16,
        kpack: int = 2,
        pre_hook: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.kwargs = dict(kwargs)
        self.num_warps = int(num_warps)
        self.num_stages = int(num_stages)
        self.waves_per_eu = int(waves_per_eu)
        self.matrix_instr_nonkdim = int(matrix_instr_nonkdim)
        self.kpack = int(kpack)
        self.pre_hook = pre_hook

    def all_kwargs(self) -> dict[str, Any]:
        merged = dict(self.kwargs)
        merged["num_warps"] = self.num_warps
        merged["num_stages"] = self.num_stages
        return merged

    def signature(self) -> dict[str, Any]:
        return {
            "kwargs": _canonicalize_json(self.kwargs),
            "num_warps": self.num_warps,
            "num_stages": self.num_stages,
            "waves_per_eu": self.waves_per_eu,
            "matrix_instr_nonkdim": self.matrix_instr_nonkdim,
            "kpack": self.kpack,
        }

    def __repr__(self) -> str:
        items = ", ".join(f"{k}={v!r}" for k, v in self.kwargs.items())
        return f"Config({{{items}}}, num_warps={self.num_warps}, num_stages={self.num_stages})"


def _estimate_lds_bytes(cfg: Config, elem_bytes: int) -> int:
    kw = cfg.kwargs
    if "lds_bytes" in kw:
        return int(kw["lds_bytes"])
    bm = kw.get("BLOCK_M", kw.get("BM"))
    bn = kw.get("BLOCK_N", kw.get("BN"))
    bk = kw.get("BLOCK_K", kw.get("BK"))
    if bm is not None and bn is not None and bk is not None:
        stages = max(1, int(cfg.num_stages))
        return (int(bm) * int(bk) + int(bk) * int(bn)) * elem_bytes * stages
    return 0


def roofline_filter_configs(
    configs: Sequence[Config],
    *,
    elem_bytes: int = 2,
    hard_lds_bytes: int = rt.CDNA_HARD_LDS_BYTES,
    max_threads: int = rt.CDNA_MAX_THREADS_PER_BLOCK,
) -> list[Config]:
    """Prune configs exceeding CDNA 1024-thread WG or 64 KiB LDS hard ceilings."""
    if not configs:
        return []
    feasible: list[Config] = []
    for cfg in configs:
        waves = int(cfg.kwargs.get("NUM_WAVES", cfg.num_warps))
        if waves * rt.CDNA_WAVE_SIZE > max_threads or waves < 1:
            continue
        if _estimate_lds_bytes(cfg, elem_bytes) > hard_lds_bytes:
            continue
        feasible.append(cfg)
    return feasible or [min(configs, key=lambda c: _estimate_lds_bytes(c, elem_bytes))]


class _HeuristicsGridLauncher:
    __slots__ = ("_h", "_grid")

    def __init__(self, h: Heuristics, grid: Any) -> None:
        self._h = h
        self._grid = grid

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._h._run(self._grid, args, kwargs)


class Heuristics:
    def __init__(self, fn: JITFunction | Autotuner | Heuristics, values: Mapping[str, Callable[[dict[str, Any]], Any]]) -> None:
        self._jit_fn = _unwrap_jit(fn)
        self.fn = fn
        self.values = dict(values)
        self.__name__ = fn.__name__
        self.__doc__ = fn.__doc__

    def __getitem__(self, grid: Any) -> _HeuristicsGridLauncher:
        return _HeuristicsGridLauncher(self, grid)

    def clear_cache(self) -> None:
        if hasattr(self.fn, "clear_cache"):
            self.fn.clear_cache()

    def _compute(self, args: Sequence[Any], kwargs: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        named: dict[str, Any] = {}
        for name, param in self._jit_fn._sig.parameters.items():
            if param.default is not inspect.Parameter.empty:
                v = param.default
                named[name] = v.value if isinstance(v, tl.constexpr) else v
        for name, val in zip(self._jit_fn._param_names, args):
            named[name] = val.value if isinstance(val, tl.constexpr) else val
        for name, val in kwargs.items():
            named[name] = val.value if isinstance(val, tl.constexpr) else val
        derived: dict[str, Any] = {}
        for k, fn in self.values.items():
            v = fn(named)
            named[k] = v.value if isinstance(v, tl.constexpr) else v
            derived[k] = v
        merged = dict(kwargs)
        merged.update(derived)
        return merged, derived

    def _run(self, grid: Any, args: Sequence[Any], kwargs: dict[str, Any]) -> Any:
        merged, derived = self._compute(args, kwargs)
        return self.fn[_wrap_grid(grid, derived)](*args, **merged)


def heuristics(values: Mapping[str, Callable[[dict[str, Any]], Any]]):
    def _wrap(fn: JITFunction | Autotuner | Heuristics) -> Heuristics:
        return Heuristics(fn, values=values)
    return _wrap


class _AutotuneGridLauncher:
    __slots__ = ("_tuner", "_grid")

    def __init__(self, tuner: Autotuner, grid: Any) -> None:
        self._tuner = tuner
        self._grid = grid

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._tuner._run(self._grid, args, kwargs)


class Autotuner:
    def __init__(
        self,
        fn: JITFunction | Heuristics,
        configs: Sequence[Config],
        key: Sequence[str],
        *,
        warmup: int = 5,
        rep: int = 20,
        prune_configs_by: dict[str, Any] | None = None,
        reset_to_zero: Sequence[str] | None = None,
        restore_value: Sequence[str] | None = None,
        post_hook: Callable[[dict[str, Any], bool], None] | None = None,
        use_disk_cache: bool = True,
    ) -> None:
        if not configs:
            raise ValueError("@autotune requires at least one Config")
        self.fn = fn
        self._jit_fn = _unwrap_jit(fn)
        self.configs = list(configs)
        self.key = tuple(key)
        self.warmup = max(1, int(warmup))
        self.rep = max(1, int(rep))
        self.prune_configs_by = prune_configs_by or {}
        self.reset_to_zero = tuple(reset_to_zero or ())
        self.restore_value = tuple(restore_value or ())
        self.post_hook = post_hook
        self.use_disk_cache = bool(use_disk_cache)
        self.cache: dict[tuple[Any, ...], Config] = {}
        self.best_config: Config | None = None
        self.__name__ = fn.__name__
        self.__doc__ = fn.__doc__

    def clear_cache(self) -> None:
        self.cache.clear()
        self.best_config = None

    def __getitem__(self, grid: Any) -> _AutotuneGridLauncher:
        return _AutotuneGridLauncher(self, grid)

    def _named_args(self, args: Sequence[Any], kwargs: dict[str, Any]) -> dict[str, Any]:
        named: dict[str, Any] = {
            n: p.default
            for n, p in self._jit_fn._sig.parameters.items()
            if p.default is not inspect.Parameter.empty
        }
        for n, v in zip(self._jit_fn._param_names, args):
            named[n] = v
        named.update(kwargs)
        return named

    def _disk_key(self, named: dict[str, Any], candidates: Sequence[Config]) -> str:
        payload = {
            "version": _DISK_CACHE_VERSION,
            "fn": self._jit_fn.__name__,
            "src": self._jit_fn._src_hash,
            "key": [_canonicalize_json(named.get(k)) for k in self.key],
            "dtypes": [[k, str(v.dtype)] for k, v in sorted(named.items()) if isinstance(v, torch.Tensor)],
            "candidates": [c.signature() for c in candidates],
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()

    def _load_disk(self, h: str, candidates: Sequence[Config]) -> Config | None:
        if not self.use_disk_cache or _is_disk_cache_disabled():
            return None
        path = get_autotune_cache_dir() / f"{h}.json"
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        sig = data.get("best_config")
        for cfg in candidates:
            if cfg.signature() == sig:
                return cfg
        return None

    def _save_disk(self, h: str, chosen: Config) -> None:
        if not self.use_disk_cache or _is_disk_cache_disabled():
            return
        cdir = get_autotune_cache_dir()
        path = cdir / f"{h}.json"
        tmp_path: str | None = None
        try:
            cdir.mkdir(parents=True, exist_ok=True)
            fd, tmp_path = tempfile.mkstemp(prefix=".at_", suffix=".tmp", dir=str(cdir))
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump({"version": _DISK_CACHE_VERSION, "best_config": chosen.signature()}, fh, sort_keys=True)
            os.replace(tmp_path, path)
        except OSError:
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    def _bench_cfg(self, cfg: Config, grid: Any, args: Sequence[Any], base_kw: dict[str, Any], named: dict[str, Any], saved: dict[str, tuple[Any, Any]]) -> float:
        merged = dict(base_kw)
        merged.update(cfg.all_kwargs())
        wgrid = _wrap_grid(grid, cfg.all_kwargs())

        def _prep() -> None:
            for buf, orig in saved.values():
                buf.copy_(orig)
            if cfg.pre_hook is not None:
                cfg.pre_hook(named)
            for name in self.reset_to_zero:
                buf = named.get(name)
                if buf is not None and hasattr(buf, "zero_"):
                    buf.zero_()

        for _ in range(self.warmup):
            _prep()
            self.fn[wgrid](*args, **merged)
            if self.post_hook is not None:
                self.post_hook(named, False)
        torch.cuda.synchronize()
        starts = [torch.cuda.Event(enable_timing=True) for _ in range(self.rep)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(self.rep)]
        for i in range(self.rep):
            _prep()
            starts[i].record()
            self.fn[wgrid](*args, **merged)
            ends[i].record()
            if self.post_hook is not None:
                self.post_hook(named, False)
        torch.cuda.synchronize()
        return float(statistics.median(s.elapsed_time(e) for s, e in zip(starts, ends)))

    def _select_config(self, grid: Any, args: Sequence[Any], kwargs: dict[str, Any]) -> tuple[Config, dict[str, Any]]:
        named = self._named_args(args, kwargs)
        ckey = (
            tuple(named.get(k) for k in self.key),
            tuple((n, v.dtype) for n, v in named.items() if isinstance(v, torch.Tensor)),
        )
        if ckey in self.cache:
            self.best_config = self.cache[ckey]
            return self.best_config, named
        elem_bytes = next((int(v.element_size()) for v in named.values() if isinstance(v, torch.Tensor)), 2)
        candidates = roofline_filter_configs(self.configs, elem_bytes=elem_bytes)
        dhash = self._disk_key(named, candidates)
        cached = self._load_disk(dhash, candidates)
        if cached is not None:
            self.cache[ckey] = cached
            self.best_config = cached
            return cached, named
        if len(candidates) == 1:
            chosen = candidates[0]
        else:
            saved = {n: (named[n], named[n].detach().clone()) for n in self.restore_value if n in named and isinstance(named[n], torch.Tensor)}
            best_cfg, best_ms, last_err = None, float("inf"), None
            for cfg in candidates:
                try:
                    ms = self._bench_cfg(cfg, grid, args, kwargs, named, saved)
                    if ms < best_ms:
                        best_ms, best_cfg = ms, cfg
                except Exception as exc:
                    last_err = exc
            for buf, orig in saved.values():
                buf.copy_(orig)
            if best_cfg is None:
                raise RuntimeError(f"All autotune configs failed for '{self.__name__}'") from last_err
            chosen = best_cfg
            self._save_disk(dhash, chosen)
        self.cache[ckey] = chosen
        self.best_config = chosen
        return chosen, named

    def _run(self, grid: Any, args: Sequence[Any], kwargs: dict[str, Any]) -> Any:
        chosen, named = self._select_config(grid, args, kwargs)
        if chosen.pre_hook is not None:
            chosen.pre_hook(named)
        chosen = self.best_config
        assert chosen is not None
        merged = dict(kwargs)
        merged.update(chosen.all_kwargs())
        res = self.fn[_wrap_grid(grid, chosen.all_kwargs())](*args, **merged)
        self.last_amdgcn = getattr(self._jit_fn, "last_amdgcn", "")
        self.last_compiled = getattr(self._jit_fn, "last_compiled", None)
        return res

    def __getattr__(self, name: str) -> Any:
        return getattr(self._jit_fn, name)


def autotune(
    configs: Sequence[Config],
    key: Sequence[str],
    *,
    warmup: int = 5,
    rep: int = 20,
    prune_configs_by: dict[str, Any] | None = None,
    reset_to_zero: Sequence[str] | None = None,
    restore_value: Sequence[str] | None = None,
    post_hook: Callable[[dict[str, Any], bool], None] | None = None,
    use_disk_cache: bool = True,
):
    def _wrap(fn: JITFunction | Heuristics) -> Autotuner:
        return Autotuner(
            fn, configs=configs, key=key, warmup=warmup, rep=rep,
            prune_configs_by=prune_configs_by, reset_to_zero=reset_to_zero,
            restore_value=restore_value, post_hook=post_hook, use_disk_cache=use_disk_cache,
        )
    return _wrap
