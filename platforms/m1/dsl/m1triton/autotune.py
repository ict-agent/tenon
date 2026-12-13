"""Roofline-guided `@m1triton.autotune`, `@m1triton.heuristics`, and persistent cache for Apple M1 Max."""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import statistics
import sys
import tempfile
import textwrap
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from m1triton import language as tl
from m1triton import runtime as rt
from m1triton.jit import CompiledKernel, JITFunction, _freeze_constexpr, _is_buffer_arg, _is_mps_tensor

_DISK_CACHE_VERSION = 4
_COMPILER_FINGERPRINT: str | None = None
_AUTOTUNE_FAST_SCALAR_TYPES = (int, float, bool)
_AUTOTUNE_FAST_KW_TYPES = (int, float, bool, str, type(None))


class _PSOInfeasibleError(RuntimeError):
    """Raised internally when a compiled PSO cannot support a config's threadgroup size."""


def _is_disk_cache_disabled() -> bool:
    return os.environ.get("M1TRITON_DISABLE_AUTOTUNE_CACHE", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def get_autotune_cache_dir() -> Path:
    """Return the persistent autotune cache directory."""
    env_dir = (
        os.environ.get("TENON_M1_CACHE_DIR", "").strip()
        or os.environ.get("M1TRITON_CACHE_DIR", "").strip()
    )
    if env_dir:
        return Path(env_dir).expanduser() / "autotune"
    return Path.home() / ".cache" / "tenon_m1" / "autotune"


def _canonicalize_json_value(val: Any) -> Any:
    if isinstance(val, tl.constexpr):
        val = val.value
    if val is None or isinstance(val, (bool, int, float, str)):
        return val
    if isinstance(val, tl.dtype):
        return f"dtype:{val.name}"
    if isinstance(val, (tuple, list)):
        return [_canonicalize_json_value(item) for item in val]
    if isinstance(val, Mapping):
        return {str(k): _canonicalize_json_value(v) for k, v in sorted(val.items(), key=lambda kv: str(kv[0]))}
    return repr(val)


def _unwrap_jit_function(fn: Any) -> JITFunction:
    cur = fn
    visited: set[int] = set()
    while cur is not None and id(cur) not in visited:
        visited.add(id(cur))
        if isinstance(cur, JITFunction):
            return cur
        cur = getattr(cur, "fn", None)
    raise TypeError("Expected an @m1triton.jit function (optionally wrapped by @autotune or @heuristics)")


def _wrap_grid_with_meta(grid: Any, extra_meta: Mapping[str, Any]) -> Any:
    if not callable(grid) or not extra_meta:
        return grid
    snapshot = dict(extra_meta)

    def _wrapped(meta: dict[str, Any]) -> Any:
        merged = dict(snapshot)
        merged.update(meta)
        return grid(merged)

    return _wrapped


def _get_fn_source_hash(jit_fn: JITFunction) -> str:
    try:
        src = textwrap.dedent(inspect.getsource(jit_fn.fn))
        return hashlib.sha256(src.encode("utf-8")).hexdigest()
    except (OSError, TypeError):
        existing = getattr(jit_fn, "_source_hash", "")
        if existing:
            return str(existing)
        return hashlib.sha256(jit_fn.__name__.encode("utf-8")).hexdigest()


def _get_gpu_name() -> str:
    try:
        info = rt.device_info()
        name = getattr(info, "name", "")
        return str(name) if name else "unknown"
    except Exception:
        return "unknown"


def _get_compiler_fingerprint() -> str:
    """Return a cached SHA-256 fingerprint of the native M1 MLIR+Metal backend binaries."""
    global _COMPILER_FINGERPRINT
    if _COMPILER_FINGERPRINT is not None:
        return _COMPILER_FINGERPRINT
    try:
        c_mod = rt._require_C()
        so_path = getattr(c_mod, "__file__", None)
        candidates: list[Path] = []
        if so_path and os.path.isfile(so_path):
            p = Path(so_path).resolve()
            candidates.append(p)
            # Also hash libTenonM1Pipeline.dylib if built alongside the repo root.
            for parent in p.parents:
                dylib = parent / "build" / "libTenonM1Pipeline.dylib"
                if dylib.is_file():
                    candidates.append(dylib)
                    break
        if candidates:
            h = hashlib.sha256()
            for cand in candidates:
                with cand.open("rb") as fh:
                    for chunk in iter(lambda: fh.read(1 << 20), b""):
                        h.update(chunk)
            _COMPILER_FINGERPRINT = h.hexdigest()[:24]
            return _COMPILER_FINGERPRINT
    except Exception:
        pass
    _COMPILER_FINGERPRINT = "unknown"
    return _COMPILER_FINGERPRINT


def _sync_mps_if_loaded() -> None:
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and hasattr(torch_mod, "mps") and hasattr(torch_mod.mps, "synchronize"):
        torch_mod.mps.synchronize()


def _zero_buffer(buf: Any) -> None:
    if buf is None:
        return
    if hasattr(buf, "zero_"):
        buf.zero_()
    elif hasattr(buf, "fill"):
        buf.fill(0)


class Config:
    """Autotuning candidate schedule configuration compatible with `triton.Config`."""

    def __init__(
        self,
        kwargs: dict[str, Any],
        *,
        num_warps: int = 4,
        num_stages: int = 1,
        pre_hook: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.kwargs = dict(kwargs)
        self.num_warps = int(num_warps)
        self.num_stages = int(num_stages)
        self.pre_hook = pre_hook

    def all_kwargs(self) -> dict[str, Any]:
        merged = dict(self.kwargs)
        merged["num_warps"] = self.num_warps
        merged["num_stages"] = self.num_stages
        return merged

    def signature(self) -> dict[str, Any]:
        return {
            "kwargs": _canonicalize_json_value(self.kwargs),
            "num_warps": int(self.num_warps),
            "num_stages": int(self.num_stages),
        }

    def __repr__(self) -> str:
        items = ", ".join(f"{k}={v!r}" for k, v in self.kwargs.items())
        return f"Config({{{items}}}, num_warps={self.num_warps}, num_stages={self.num_stages})"


def _estimate_config_tg_bytes(cfg: Config, elem_bytes: int) -> int:
    kw = cfg.kwargs
    if "threadgroup_mem_bytes" in kw:
        return int(kw["threadgroup_mem_bytes"])

    bm = kw.get("BLOCK_M", kw.get("BM"))
    bn = kw.get("BLOCK_N", kw.get("BN"))
    bk = kw.get("BLOCK_K", kw.get("BK"))
    if bm is not None and bn is not None and bk is not None:
        stages = max(1, int(cfg.num_stages))
        if kw.get("double_buffer"):
            stages = max(stages, 2)
        pad = 8 if elem_bytes == 2 else 4
        if kw.get("TRANSPOSE_B"):
            b_elems = int(bn) * (int(bk) + pad)
        else:
            b_elems = int(bk) * (int(bn) + pad)
        return (int(bm) * (int(bk) + pad) + b_elems) * elem_bytes * stages

    return 0


def _config_effective_warps(cfg: Config) -> int:
    kw = cfg.kwargs
    sg = kw.get("NUM_SG", kw.get("NUM_SIMDGROUPS"))
    if sg is not None:
        try:
            return max(1, int(sg))
        except (TypeError, ValueError):
            pass
    return max(1, int(cfg.num_warps))


def roofline_filter_configs(
    configs: Sequence[Config],
    *,
    elem_bytes: int = 4,
    target: Any = None,
) -> list[Config]:
    """Prune schedules violating M1 Max threadgroup size or 32 KB threadgroup SRAM limits."""
    if not configs:
        return []
    spec = target if target is not None else rt.target_spec()
    simd_w = int(spec.simd_width)
    max_threads = int(spec.max_threads_per_threadgroup)

    feasible: list[Config] = []
    for cfg in configs:
        threads = _config_effective_warps(cfg) * simd_w
        if threads > max_threads:
            continue
        est_bytes = _estimate_config_tg_bytes(cfg, elem_bytes)
        if not spec.fits_threadgroup_memory(est_bytes):
            continue
        feasible.append(cfg)

    if feasible:
        return feasible
    return [min(configs, key=lambda c: _estimate_config_tg_bytes(c, elem_bytes))]


class _HeuristicsGridLauncher:
    __slots__ = ("_heuristics", "_grid")

    def __init__(self, heuristics_fn: Heuristics, grid: Any) -> None:
        self._heuristics = heuristics_fn
        self._grid = grid

    def __call__(self, *args: Any, **kwargs: Any) -> CompiledKernel:
        return self._heuristics._run(self._grid, args, kwargs)


class Heuristics:
    """Triton-compatible `@m1triton.heuristics` wrapper deriving constexpr kwargs before launch."""

    def __init__(
        self,
        fn: JITFunction | Autotuner | Heuristics,
        values: Mapping[str, Callable[[dict[str, Any]], Any]],
    ) -> None:
        self._jit_fn = _unwrap_jit_function(fn)
        if not isinstance(values, Mapping) or not values:
            raise ValueError("@heuristics requires a non-empty mapping of parameter names to callables")
        for key, value_fn in values.items():
            if not isinstance(key, str) or not callable(value_fn):
                raise TypeError(f"@heuristics entry for {key!r} must map a str name to a callable")
        self.fn = fn
        self.values: dict[str, Callable[[dict[str, Any]], Any]] = dict(values)
        self._param_names = self._jit_fn._param_names
        self.__name__ = fn.__name__
        self.__doc__ = fn.__doc__

    @property
    def best_config(self) -> Config | None:
        return getattr(self.fn, "best_config", None)

    def clear_cache(self) -> None:
        if hasattr(self.fn, "clear_cache"):
            self.fn.clear_cache()

    def __getitem__(self, grid: Any) -> _HeuristicsGridLauncher:
        return _HeuristicsGridLauncher(self, grid)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError(
            f"Heuristics kernel '{self.__name__}' must be launched with grid syntax: `{self.__name__}[grid](*args)`."
        )

    def _compute_heuristics(
        self,
        args: Sequence[Any],
        kwargs: Mapping[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        named: dict[str, Any] = {}
        for name, param in self._jit_fn._sig.parameters.items():
            if param.default is not inspect.Parameter.empty:
                val = param.default
                named[name] = val.value if isinstance(val, tl.constexpr) else val
        for name, val in zip(self._param_names, args):
            named[name] = val.value if isinstance(val, tl.constexpr) else val
        for name, val in kwargs.items():
            named[name] = val.value if isinstance(val, tl.constexpr) else val

        heur_kwargs: dict[str, Any] = {}
        for name, value_fn in self.values.items():
            computed = value_fn(named)
            unwrapped = computed.value if isinstance(computed, tl.constexpr) else computed
            named[name] = unwrapped
            heur_kwargs[name] = computed

        merged = dict(kwargs)
        merged.update(heur_kwargs)
        return merged, heur_kwargs

    def _run(self, grid: Any, args: Sequence[Any], kwargs: dict[str, Any]) -> CompiledKernel:
        merged, heur_kwargs = self._compute_heuristics(args, kwargs)
        wrapped_grid = _wrap_grid_with_meta(grid, heur_kwargs)
        return self.fn[wrapped_grid](*args, **merged)

    def compile(self, *args: Any, **kwargs: Any) -> CompiledKernel:
        merged, _ = self._compute_heuristics(args, kwargs)
        return self.fn.compile(*args, **merged)

    def inspect_ir(self, *args: Any, **kwargs: Any) -> tuple[str, str]:
        merged, _ = self._compute_heuristics(args, kwargs)
        return self.fn.inspect_ir(*args, **merged)

    def inspect_msl(self, *args: Any, **kwargs: Any) -> str:
        merged, _ = self._compute_heuristics(args, kwargs)
        return self.fn.inspect_msl(*args, **merged)


def heuristics(
    values: Mapping[str, Callable[[dict[str, Any]], Any]],
) -> Callable[[JITFunction | Autotuner | Heuristics], Heuristics]:
    """Decorator computing derived constexpr kwargs from runtime arguments before grid evaluation."""

    def decorator(fn: JITFunction | Autotuner | Heuristics) -> Heuristics:
        return Heuristics(fn, values=values)

    return decorator


class _AutotuneGridLauncher:
    __slots__ = ("_tuner", "_grid")

    def __init__(self, tuner: Autotuner, grid: Any) -> None:
        self._tuner = tuner
        self._grid = grid

    def __call__(self, *args: Any, **kwargs: Any) -> CompiledKernel:
        return self._tuner._run(self._grid, args, kwargs)


class Autotuner:
    """Autotuning wrapper with roofline/PSO pruning, tensor restoration, and persistent disk caching."""

    def __init__(
        self,
        fn: JITFunction | Heuristics,
        configs: Sequence[Config],
        key: Sequence[str],
        *,
        warmup: int = 3,
        rep: int = 10,
        prune_configs_by: dict[str, Any] | None = None,
        reset_to_zero: Sequence[str] | None = None,
        restore_value: Sequence[str] | None = None,
        post_hook: Callable[[dict[str, Any], bool], None] | None = None,
        use_disk_cache: bool = True,
    ) -> None:
        if not isinstance(fn, (JITFunction, Heuristics)):
            raise TypeError("@autotune must decorate an @m1triton.jit or @m1triton.heuristics kernel")
        if not configs:
            raise ValueError("@autotune requires at least one Config")
        self.fn = fn
        self._jit_fn = _unwrap_jit_function(fn)
        self._is_direct_jit = isinstance(fn, JITFunction)
        self._param_names = self._jit_fn._param_names
        self._param_index = self._jit_fn._param_index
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
        self._best_config: Config | None = None
        self.bench_count: int = 0
        self.disk_cache_hits: int = 0
        self._default_named: dict[str, Any] = {
            name: param.default
            for name, param in self._jit_fn._sig.parameters.items()
            if param.default is not inspect.Parameter.empty
        }
        self._key_spec = tuple(
            (k, self._param_index.get(k, -1), k in self._default_named, self._default_named.get(k))
            for k in self.key
        )
        self._fast_cache: dict[tuple[Any, ...], tuple[Config, dict[str, Any], bool]] = {}
        self._fast_layout: tuple[int, tuple[int, ...], tuple[int, ...], Any] | None = None
        self._c_autotune: Any = None
        self._c_factory: Any = None
        self.__name__ = fn.__name__
        self.__doc__ = fn.__doc__

    @property
    def best_config(self) -> Config | None:
        c_at = self._c_autotune
        if c_at is not None:
            cfg = c_at.get_best_config()
            if cfg is not None:
                return cfg
        return self._best_config

    @best_config.setter
    def best_config(self, value: Config | None) -> None:
        self._best_config = value
        c_at = self._c_autotune
        if c_at is not None:
            c_at.set_best_config(value)

    def clear_cache(self) -> None:
        self.cache.clear()
        self._best_config = None
        self._fast_cache.clear()
        self._fast_layout = None
        if self._c_autotune is not None:
            self._c_autotune.clear()
        self._c_factory = None

    def __getitem__(self, grid: Any) -> Any:
        factory = self._c_factory
        if factory is not None and self.fn is self._jit_fn:
            return factory(self, grid)
        return _AutotuneGridLauncher(self, grid)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError(
            f"Autotuned kernel '{self.__name__}' must be launched with grid syntax: `{self.__name__}[grid](*args)`."
        )

    def _named_args(self, args: Sequence[Any], kwargs: dict[str, Any]) -> dict[str, Any]:
        named = dict(self._default_named)
        for name, val in zip(self._param_names, args):
            named[name] = val
        if kwargs:
            named.update(kwargs)
        return named

    def _infer_elem_bytes(self, args: Sequence[Any], kwargs: dict[str, Any]) -> int:
        for val in list(args) + list(kwargs.values()):
            if _is_buffer_arg(val):
                if hasattr(val, "element_size"):
                    return int(val.element_size())
                if hasattr(val, "itemsize"):
                    return int(val.itemsize)
        return 4

    def _build_cache_key(self, named_args: dict[str, Any]) -> tuple[Any, ...]:
        key_vals = tuple(_freeze_constexpr(named_args.get(k)) for k in self.key)
        dtype_tags = tuple(
            (name, v.dtype, "mps" if _is_mps_tensor(v) else "cpu")
            for name in self._param_names
            if (v := named_args.get(name)) is not None and _is_buffer_arg(v)
        )
        return (key_vals, dtype_tags)

    def _build_disk_cache_identity(
        self,
        named_args: dict[str, Any],
        candidates: Sequence[Config],
    ) -> tuple[str, dict[str, Any]]:
        key_vals = [_canonicalize_json_value(named_args.get(k)) for k in self.key]
        dtype_tags = [
            [k, str(v.dtype), "mps" if _is_mps_tensor(v) else "cpu"]
            for k, v in sorted(named_args.items())
            if _is_buffer_arg(v)
        ]
        candidate_sigs = [cfg.signature() for cfg in candidates]
        key_payload: dict[str, Any] = {
            "version": _DISK_CACHE_VERSION,
            "compiler_sha256": _get_compiler_fingerprint(),
            "fn_name": self._jit_fn.__name__,
            "source_sha256": _get_fn_source_hash(self._jit_fn),
            "gpu_name": _get_gpu_name(),
            "key_names": list(self.key),
            "key_vals": key_vals,
            "dtype_tags": dtype_tags,
            "candidate_configs": candidate_sigs,
        }
        canonical = json.dumps(key_payload, sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        return digest, key_payload

    def _disk_cache_enabled(self) -> bool:
        return self.use_disk_cache and not _is_disk_cache_disabled()

    def _load_disk_cache(
        self,
        cache_hash: str,
        candidates: Sequence[Config],
    ) -> Config | None:
        if not self._disk_cache_enabled():
            return None
        cache_path = get_autotune_cache_dir() / f"{cache_hash}.json"
        if not cache_path.is_file():
            return None
        try:
            with cache_path.open("r", encoding="utf-8") as fh:
                payload = json.load(fh)
        except (OSError, ValueError, TypeError):
            return None

        if not isinstance(payload, dict):
            return None
        if payload.get("version") != _DISK_CACHE_VERSION:
            return None
        if payload.get("cache_hash") != cache_hash:
            return None
        saved_sig = payload.get("best_config")
        if not isinstance(saved_sig, dict):
            return None

        valid_pool = list(candidates) if candidates else list(self.configs)
        for cfg in valid_pool:
            if cfg.signature() == saved_sig:
                return cfg
        return None

    def _save_disk_cache(
        self,
        cache_hash: str,
        key_payload: dict[str, Any],
        chosen: Config,
    ) -> None:
        if not self._disk_cache_enabled():
            return
        cache_dir = get_autotune_cache_dir()
        cache_path = cache_dir / f"{cache_hash}.json"
        record = {
            "version": _DISK_CACHE_VERSION,
            "cache_hash": cache_hash,
            "key": key_payload,
            "best_config": chosen.signature(),
        }
        tmp_path: str | None = None
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            fd, tmp_path = tempfile.mkstemp(prefix=".autotune_", suffix=".tmp", dir=str(cache_dir))
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(record, fh, sort_keys=True, indent=2)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, cache_path)
        except OSError:
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    def _snapshot_restore_buffers(self, named_args: dict[str, Any]) -> dict[str, tuple[Any, Any]]:
        if not self.restore_value:
            return {}
        has_mps = any(_is_mps_tensor(named_args.get(name)) for name in self.restore_value)
        rt.synchronize()
        if has_mps:
            _sync_mps_if_loaded()
        saved: dict[str, tuple[Any, Any]] = {}
        for name in self.restore_value:
            buf = named_args.get(name)
            if buf is None:
                continue
            if hasattr(buf, "detach") and hasattr(buf, "clone") and hasattr(buf, "copy_"):
                saved[name] = (buf, buf.detach().clone())
            elif hasattr(buf, "copy") and hasattr(buf, "__setitem__"):
                saved[name] = (buf, buf.copy())
        if has_mps and saved:
            _sync_mps_if_loaded()
        return saved

    def _restore_buffers(self, saved: Mapping[str, tuple[Any, Any]]) -> None:
        if not saved:
            return
        rt.synchronize()
        restored_mps = False
        for buf, orig in saved.values():
            if hasattr(buf, "copy_"):
                buf.copy_(orig)
                if _is_mps_tensor(buf):
                    restored_mps = True
            else:
                buf[...] = orig
        if restored_mps:
            _sync_mps_if_loaded()

    def _check_pso_feasible(
        self,
        cfg: Config,
        args: Sequence[Any],
        base_kwargs: dict[str, Any],
    ) -> None:
        max_tg_fn = getattr(rt, "kernel_max_threads_per_threadgroup", None)
        if not callable(max_tg_fn):
            return
        compile_kwargs = dict(base_kwargs)
        compile_kwargs.update(cfg.all_kwargs())
        compiled = self.fn.compile(*args, **compile_kwargs)
        spec = compiled.launch_spec
        tg_threads = int(spec.tg_x) * int(spec.tg_y) * int(spec.tg_z)
        max_tg_threads = int(max_tg_fn(compiled.kernel_id))
        if max_tg_threads > 0 and tg_threads > max_tg_threads:
            raise _PSOInfeasibleError(
                f"Config {cfg!r} requires {tg_threads} threads/threadgroup, "
                f"exceeding compiled PSO limit {max_tg_threads}"
            )

    def _bench_config(
        self,
        cfg: Config,
        grid: Any,
        args: Sequence[Any],
        base_kwargs: dict[str, Any],
        named_args: dict[str, Any],
        saved_buffers: Mapping[str, tuple[Any, Any]] | None = None,
        *,
        skip_pso_check: bool = False,
    ) -> float:
        if not skip_pso_check:
            self._check_pso_feasible(cfg, args, base_kwargs)

        cfg_kwargs = cfg.all_kwargs()
        merged_kwargs = dict(base_kwargs)
        merged_kwargs.update(cfg_kwargs)
        merged_kwargs["wait"] = True
        merged_kwargs["sync_mps"] = False
        wrapped_grid = _wrap_grid_with_meta(grid, cfg_kwargs)

        def _prepare_trial() -> None:
            if saved_buffers:
                self._restore_buffers(saved_buffers)
            if cfg.pre_hook is not None:
                cfg.pre_hook(named_args)
            for name in self.reset_to_zero:
                _zero_buffer(named_args.get(name))

        self.bench_count += 1

        for _ in range(self.warmup):
            _prepare_trial()
            try:
                self.fn[wrapped_grid](*args, **merged_kwargs)
            except Exception:
                if self.post_hook is not None:
                    self.post_hook(named_args, True)
                raise
            if self.post_hook is not None:
                self.post_hook(named_args, False)

        times_ms: list[float] = []
        for _ in range(self.rep):
            _prepare_trial()
            t0 = time.perf_counter()
            try:
                compiled = self.fn[wrapped_grid](*args, **merged_kwargs)
            except Exception:
                if self.post_hook is not None:
                    self.post_hook(named_args, True)
                raise
            wall_ms = (time.perf_counter() - t0) * 1000.0
            if self.post_hook is not None:
                self.post_hook(named_args, False)
            gpu_ms = compiled.last_gpu_ms if compiled.last_gpu_ms > 0.0 else wall_ms
            times_ms.append(gpu_ms)
        return float(statistics.median(times_ms))

    def _select_config_with_status(
        self,
        grid: Any,
        args: Sequence[Any],
        kwargs: dict[str, Any],
        *,
        named_args: dict[str, Any] | None = None,
    ) -> tuple[Config, bool]:
        if named_args is None:
            named_args = self._named_args(args, kwargs)
        ckey = self._build_cache_key(named_args)
        cached = self.cache.get(ckey)
        if cached is not None:
            self.best_config = cached
            return cached, False

        elem_bytes = self._infer_elem_bytes(args, kwargs)
        candidates = roofline_filter_configs(self.configs, elem_bytes=elem_bytes)

        early_prune = self.prune_configs_by.get("early_config_prune")
        if callable(early_prune):
            pruned = early_prune(candidates, named_args)
            if pruned:
                candidates = list(pruned)

        disk_hash, disk_key_payload = self._build_disk_cache_identity(named_args, candidates)
        disk_cached = self._load_disk_cache(disk_hash, candidates)
        if disk_cached is not None:
            self.cache[ckey] = disk_cached
            self.best_config = disk_cached
            self.disk_cache_hits += 1
            return disk_cached, False

        ran_tuning = False
        if len(candidates) == 1:
            chosen = candidates[0]
        else:
            saved_buffers = self._snapshot_restore_buffers(named_args)
            best_cfg: Config | None = None
            best_ms = float("inf")
            last_err: Exception | None = None
            ran_tuning = True
            feasible: list[Config] = []
            for cfg in candidates:
                try:
                    self._check_pso_feasible(cfg, args, kwargs)
                    feasible.append(cfg)
                except (_PSOInfeasibleError, RuntimeError, Exception) as exc:
                    last_err = exc
            if any(_is_mps_tensor(v) for v in named_args.values()):
                _sync_mps_if_loaded()
            try:
                # Warm GPU clocks after PSO compilation so feasible[0] is not penalized by DVFS ramp.
                if feasible:
                    warm_cfg = feasible[0]
                    warm_kwargs = dict(kwargs)
                    warm_kwargs.update(warm_cfg.all_kwargs())
                    warm_kwargs["wait"] = True
                    warm_kwargs["sync_mps"] = False
                    warm_grid = _wrap_grid_with_meta(grid, warm_cfg.all_kwargs())
                    for _ in range(2):
                        try:
                            if saved_buffers:
                                self._restore_buffers(saved_buffers)
                            if warm_cfg.pre_hook is not None:
                                warm_cfg.pre_hook(named_args)
                            for name in self.reset_to_zero:
                                _zero_buffer(named_args.get(name))
                            self.fn[warm_grid](*args, **warm_kwargs)
                        except Exception:
                            if self.post_hook is not None:
                                self.post_hook(named_args, True)
                            break
                        if self.post_hook is not None:
                            self.post_hook(named_args, False)
                scored: list[tuple[float, Config]] = []
                for cfg in feasible:
                    try:
                        med_ms = self._bench_config(
                            cfg,
                            grid,
                            args,
                            kwargs,
                            named_args,
                            saved_buffers=saved_buffers,
                            skip_pso_check=True,
                        )
                    except (_PSOInfeasibleError, RuntimeError, Exception) as exc:
                        last_err = exc
                        continue
                    scored.append((med_ms, cfg))
                    if med_ms < best_ms:
                        best_ms = med_ms
                        best_cfg = cfg
                # Re-verify close top-2 finalists in interleaved order to eliminate DVFS drift.
                if len(scored) >= 2:
                    scored.sort(key=lambda item: item[0])
                    t0, c0 = scored[0]
                    t1, c1 = scored[1]
                    if t0 > 0.0 and (t1 - t0) / t0 <= 0.10:
                        pair_times: dict[int, list[float]] = {0: [], 1: []}
                        tie_reps = max(6, self.rep)
                        for r_idx in range(tie_reps):
                            order = (0, 1) if (r_idx % 2 == 0) else (1, 0)
                            for pick in order:
                                pcfg = c0 if pick == 0 else c1
                                pkw = dict(kwargs)
                                pkw.update(pcfg.all_kwargs())
                                pkw["wait"] = True
                                pkw["sync_mps"] = False
                                pgrid = _wrap_grid_with_meta(grid, pcfg.all_kwargs())
                                if saved_buffers:
                                    self._restore_buffers(saved_buffers)
                                if pcfg.pre_hook is not None:
                                    pcfg.pre_hook(named_args)
                                for name in self.reset_to_zero:
                                    _zero_buffer(named_args.get(name))
                                t_start = time.perf_counter()
                                try:
                                    compiled = self.fn[pgrid](*args, **pkw)
                                except Exception:
                                    if self.post_hook is not None:
                                        self.post_hook(named_args, True)
                                    raise
                                w_ms = (time.perf_counter() - t_start) * 1000.0
                                if self.post_hook is not None:
                                    self.post_hook(named_args, False)
                                pair_times[pick].append(
                                    compiled.last_gpu_ms if compiled.last_gpu_ms > 0.0 else w_ms
                                )
                        if pair_times[0] and pair_times[1]:
                            best_cfg = (
                                c0
                                if statistics.median(pair_times[0]) <= statistics.median(pair_times[1])
                                else c1
                            )
            finally:
                self._restore_buffers(saved_buffers)
            if best_cfg is None:
                raise RuntimeError(f"All autotune configs failed for '{self.__name__}'") from last_err
            chosen = best_cfg

        self.cache[ckey] = chosen
        self.best_config = chosen
        self._save_disk_cache(disk_hash, disk_key_payload, chosen)
        return chosen, ran_tuning

    def _select_config(
        self,
        grid: Any,
        args: Sequence[Any],
        kwargs: dict[str, Any],
    ) -> Config:
        chosen, _ = self._select_config_with_status(grid, args, kwargs)
        return chosen

    def _maybe_register_fast_config(
        self,
        args: Sequence[Any],
        kwargs: dict[str, Any],
        cfg: Config,
        cfg_kwargs: dict[str, Any],
        skip_grid_wrap: bool,
    ) -> None:
        if not self._is_direct_jit:
            return
        torch_mod = sys.modules.get("torch")
        if torch_mod is None or not hasattr(torch_mod, "Tensor"):
            return
        tensor_type = torch_mod.Tensor
        if kwargs:
            for kv in kwargs.values():
                if type(kv) not in _AUTOTUNE_FAST_KW_TYPES:
                    return
        buf_idxs: list[int] = []
        scal_idxs: list[int] = []
        for i, a in enumerate(args):
            at = type(a)
            if at is tensor_type:
                buf_idxs.append(i)
            elif at in _AUTOTUNE_FAST_SCALAR_TYPES:
                scal_idxs.append(i)
            else:
                return
        nargs = len(args)
        fkey_parts: list[Any] = []
        for kname, kidx, has_def, def_val in self._key_spec:
            if kname in kwargs:
                kv = kwargs[kname]
            elif 0 <= kidx < nargs:
                kv = args[kidx]
            elif has_def:
                kv = def_val
            else:
                kv = None
            kt = type(kv)
            if kt not in _AUTOTUNE_FAST_KW_TYPES:
                return
            fkey_parts.append(kt)
            fkey_parts.append(kv)
        for bi in buf_idxs:
            bv = args[bi]
            fkey_parts.append(bv.dtype)
            fkey_parts.append(bv.is_mps)

        layout = (nargs, tuple(buf_idxs), tuple(scal_idxs), tensor_type)
        if self._fast_layout is None:
            self._fast_layout = layout
        elif self._fast_layout != layout:
            return
        self._fast_cache[tuple(fkey_parts)] = (cfg, cfg_kwargs, skip_grid_wrap)

    def _maybe_register_fast_autotune(
        self,
        args: Sequence[Any],
        kwargs: dict[str, Any],
        cfg: Config,
        cfg_kwargs: dict[str, Any],
        compiled: CompiledKernel,
    ) -> None:
        if not self._is_direct_jit or self.fn is not self._jit_fn:
            return
        jit_fn = self._jit_fn
        c_jit = getattr(jit_fn, "_c_dispatcher", None)
        fast_plan = getattr(compiled, "_fast_plan", None)
        meta_info = getattr(compiled, "_fast_meta_info", None)
        if c_jit is None or fast_plan is None or meta_info is None:
            return
        c_mod = rt._require_C()
        c_at_cls = getattr(c_mod, "FastAutotuneDispatcher", None)
        if c_at_cls is None:
            return

        ce_pairs, meta_dict, fast_math, _, _, buf_arg_positions = meta_info
        nargs = len(args)
        key_pairs_list: list[tuple[int, Any]] = []
        autotune_key_parts: list[Any] = []
        for kname, kidx, has_def, def_val in self._key_spec:
            if kidx < 0:
                return
            if kname in kwargs:
                kv = kwargs[kname]
            elif kidx < nargs:
                kv = args[kidx]
            elif has_def:
                kv = def_val
            else:
                return
            if type(kv) not in _AUTOTUNE_FAST_KW_TYPES:
                return
            key_pairs_list.append((kidx, kv))
            autotune_key_parts.append((kidx, type(kv), kv))

        cfg_extra_pairs: list[tuple[int, Any]] = []
        for k, v in cfg_kwargs.items():
            if k == "num_warps" or k == "num_stages":
                continue
            pidx = self._param_index.get(k)
            if pidx is None:
                return
            cfg_extra_pairs.append((pidx, v))

        merged_kwargs = dict(kwargs)
        merged_kwargs.update(cfg_kwargs)
        kernel_kwargs, _ = jit_fn._split_launch_kwargs(merged_kwargs)
        bound_vals = jit_fn._bind_fast(args, kernel_kwargs)
        torch_mod = sys.modules.get("torch")
        if torch_mod is None or not hasattr(torch_mod, "Tensor"):
            return
        tensor_type = torch_mod.Tensor
        buf_is_mps: list[bool] = []
        for pos in buf_arg_positions:
            bv = bound_vals[pos]
            if type(bv) is not tensor_type:
                return
            buf_is_mps.append(bool(bv.is_mps))

        c_at = self._c_autotune
        if c_at is None:
            c_at = c_at_cls(c_jit)
            c_at.set_best_config(cfg)
            self._c_autotune = c_at
        if c_at.register_entry(
            cfg,
            tuple(autotune_key_parts),
            tuple(key_pairs_list),
            tuple(cfg_extra_pairs),
            tuple(buf_is_mps),
            fast_plan,
            compiled,
            meta_dict,
            ce_pairs,
            bool(fast_math),
            compiled.cache_key,
        ):
            c_at.set_best_config(cfg)
            if self._c_factory is None:
                self._c_factory = c_at.make_factory()

    def _run_slow(self, grid: Any, args: Sequence[Any], kwargs: dict[str, Any]) -> CompiledKernel:
        return self._run(grid, args, kwargs, _skip_fast=True)

    def _run(
        self,
        grid: Any,
        args: Sequence[Any],
        kwargs: dict[str, Any],
        *,
        _skip_fast: bool = False,
    ) -> CompiledKernel:
        layout = self._fast_layout
        if not _skip_fast and layout is not None and self._is_direct_jit and self.fn is self._jit_fn:
            exp_nargs, buf_idxs, scal_idxs, tensor_type = layout
            nargs = len(args)
            if nargs == exp_nargs:
                fast_ok = True
                for si in scal_idxs:
                    if type(args[si]) not in _AUTOTUNE_FAST_SCALAR_TYPES:
                        fast_ok = False
                        break
                if fast_ok and kwargs:
                    for kv in kwargs.values():
                        if type(kv) not in _AUTOTUNE_FAST_KW_TYPES:
                            fast_ok = False
                            break
                if fast_ok:
                    fkey_parts: list[Any] = []
                    for kname, kidx, has_def, def_val in self._key_spec:
                        if kname in kwargs:
                            kv = kwargs[kname]
                        elif 0 <= kidx < nargs:
                            kv = args[kidx]
                        elif has_def:
                            kv = def_val
                        else:
                            kv = None
                        kt = type(kv)
                        if kt not in _AUTOTUNE_FAST_KW_TYPES:
                            fast_ok = False
                            break
                        fkey_parts.append(kt)
                        fkey_parts.append(kv)
                    if fast_ok:
                        for bi in buf_idxs:
                            bv = args[bi]
                            if type(bv) is not tensor_type:
                                fast_ok = False
                                break
                            fkey_parts.append(bv.dtype)
                            fkey_parts.append(bv.is_mps)
                    if fast_ok:
                        entry = self._fast_cache.get(tuple(fkey_parts))
                        if entry is not None:
                            cfg, cfg_kwargs, skip_grid_wrap = entry
                            self.best_config = cfg
                            target_grid = (
                                grid if skip_grid_wrap else _wrap_grid_with_meta(grid, cfg_kwargs)
                            )
                            compiled = self.fn._launch(target_grid, args, kwargs, extra_kwargs=cfg_kwargs)
                            if skip_grid_wrap and self._c_factory is None:
                                self._maybe_register_fast_autotune(args, kwargs, cfg, cfg_kwargs, compiled)
                            return compiled

        named_args = self._named_args(args, kwargs)
        cfg, ran_tuning = self._select_config_with_status(grid, args, kwargs, named_args=named_args)
        if ran_tuning:
            if cfg.pre_hook is not None:
                cfg.pre_hook(named_args)
            for name in self.reset_to_zero:
                _zero_buffer(named_args.get(name))
        cfg_kwargs = cfg.all_kwargs()
        if self._is_direct_jit and self.fn is self._jit_fn:
            ce_names = self._jit_fn._ce_param_names
            skip_grid_wrap = all(
                (k in ce_names or k == "num_warps" or k == "num_stages") for k in cfg_kwargs
            )
            self._maybe_register_fast_config(args, kwargs, cfg, cfg_kwargs, skip_grid_wrap)
            target_grid = grid if skip_grid_wrap else _wrap_grid_with_meta(grid, cfg_kwargs)
            compiled = self.fn._launch(target_grid, args, kwargs, extra_kwargs=cfg_kwargs)
            if skip_grid_wrap:
                self._maybe_register_fast_autotune(args, kwargs, cfg, cfg_kwargs, compiled)
            return compiled
        merged = dict(kwargs)
        merged.update(cfg_kwargs)
        wrapped_grid = _wrap_grid_with_meta(grid, cfg_kwargs)
        return self.fn[wrapped_grid](*args, **merged)

    def compile(self, *args: Any, **kwargs: Any) -> CompiledKernel:
        cfg = self.best_config or roofline_filter_configs(self.configs)[0]
        merged = dict(kwargs)
        merged.update(cfg.all_kwargs())
        return self.fn.compile(*args, **merged)

    def inspect_ir(self, *args: Any, **kwargs: Any) -> tuple[str, str]:
        cfg = self.best_config or roofline_filter_configs(self.configs)[0]
        merged = dict(kwargs)
        merged.update(cfg.all_kwargs())
        return self.fn.inspect_ir(*args, **merged)

    def inspect_msl(self, *args: Any, **kwargs: Any) -> str:
        cfg = self.best_config or roofline_filter_configs(self.configs)[0]
        merged = dict(kwargs)
        merged.update(cfg.all_kwargs())
        return self.fn.inspect_msl(*args, **merged)


def autotune(
    configs: Sequence[Config],
    key: Sequence[str],
    *,
    warmup: int = 3,
    rep: int = 10,
    prune_configs_by: dict[str, Any] | None = None,
    reset_to_zero: Sequence[str] | None = None,
    restore_value: Sequence[str] | None = None,
    post_hook: Callable[[dict[str, Any], bool], None] | None = None,
    use_disk_cache: bool = True,
) -> Callable[[JITFunction | Heuristics], Autotuner]:
    """Decorator attaching roofline-pruned GPU autotuning over an `@m1triton.jit` or `@heuristics` kernel."""

    def decorator(fn: JITFunction | Heuristics) -> Autotuner:
        return Autotuner(
            fn,
            configs=configs,
            key=key,
            warmup=warmup,
            rep=rep,
            prune_configs_by=prune_configs_by,
            reset_to_zero=reset_to_zero,
            restore_value=restore_value,
            post_hook=post_hook,
            use_disk_cache=use_disk_cache,
        )

    return decorator


__all__ = [
    "Autotuner",
    "Config",
    "Heuristics",
    "autotune",
    "get_autotune_cache_dir",
    "heuristics",
    "roofline_filter_configs",
]
