"""Triton-compatible `@jit`, `@autotune`, `@heuristics`, and `Config` for Ascend 950DT."""

from __future__ import annotations

import inspect
import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

from ascend950triton import driver
from ascend950triton import language as tl
from ascend950triton.mlir_ast_lowering import LoweredMLIR, ParamSpec, lower_kernel_to_mlir


def _is_tensor_arg(val: Any) -> bool:
    return hasattr(val, "data_ptr") and hasattr(val, "dtype")


def _infer_arg_spec(name: str, val: Any, is_constexpr: bool) -> ParamSpec:
    if is_constexpr or isinstance(val, tl.constexpr):
        raw = val.value if isinstance(val, tl.constexpr) else val
        return ParamSpec(name=name, is_constexpr=True, constexpr_val=raw)
    if _is_tensor_arg(val):
        dt = tl.dtype_from_torch(val.dtype)
        ptr_addr = int(val.data_ptr()) if callable(val.data_ptr) else 0
        align = 32 if (ptr_addr == 0 or ptr_addr % 32 == 0) else (16 if ptr_addr % 16 == 0 else 4)
        return ParamSpec(name=name, is_pointer=True, dtype=dt, align=align)
    if isinstance(val, bool):
        return ParamSpec(name=name, is_pointer=False, dtype=tl.bool_)
    if isinstance(val, int):
        dt = tl.int64 if abs(val) > 0x7FFFFFFF else tl.int32
        return ParamSpec(name=name, is_pointer=False, dtype=dt)
    if isinstance(val, float):
        return ParamSpec(name=name, is_pointer=False, dtype=tl.float32)
    raise TypeError(f"Unsupported kernel argument '{name}' of type {type(val).__name__}")


def _is_constexpr_param(param: inspect.Parameter) -> bool:
    ann = param.annotation
    if ann is tl.constexpr:
        return True
    if isinstance(ann, str) and ann.strip().endswith("constexpr"):
        return True
    return False


def _grid_to_num_blocks(grid: int | Sequence[int]) -> int:
    if isinstance(grid, int):
        return int(grid)
    dims = [int(d) for d in grid]
    if not dims:
        raise ValueError("Grid must be non-empty")
    return int(math.prod(dims))


@dataclass(frozen=True)
class Config:
    """Autotuning candidate configuration (`@ascend950triton.autotune`)."""

    kwargs: dict[str, Any] = field(default_factory=dict)
    num_stages: int = 2
    num_warps: int = 4
    extra: dict[str, Any] = field(default_factory=dict)

    def __init__(
        self,
        kwargs: Mapping[str, Any],
        num_stages: int = 2,
        num_warps: int = 4,
        **extra: Any,
    ) -> None:
        object.__setattr__(self, "kwargs", dict(kwargs))
        object.__setattr__(self, "num_stages", int(num_stages))
        object.__setattr__(self, "num_warps", int(num_warps))
        object.__setattr__(self, "extra", dict(extra))

    def all_kwargs(self) -> dict[str, Any]:
        merged = dict(self.kwargs)
        merged.update(self.extra)
        return merged



@dataclass(frozen=True)
class TraceKernelEntry:
    """Record a compiled kernel and its compiler telemetry."""

    kernel_id: str
    entry_name: str
    asc_source: str
    metadata: dict[str, Any]
    telemetry: dict[str, Any]


_TRACE_ENABLED: bool = False
_COMPILED_TRACE: list[TraceKernelEntry] = []


def set_trace_enabled(enabled: bool) -> None:
    global _TRACE_ENABLED
    _TRACE_ENABLED = bool(enabled)


def clear_compiled_trace() -> None:
    _COMPILED_TRACE.clear()


def get_compiled_trace() -> list[TraceKernelEntry]:
    return list(_COMPILED_TRACE)


def _record_compiled_trace(compiled: "CompiledKernel") -> None:
    if not _TRACE_ENABLED:
        return
    comp = compiled.compile_output
    _COMPILED_TRACE.append(
        TraceKernelEntry(
            kernel_id=f"{comp.func_name}:{id(compiled)}",
            entry_name=comp.func_name,
            asc_source=comp.asc_source,
            metadata=dict(comp.metadata),
            telemetry=compiled.telemetry.to_dict(),
        )
    )


@dataclass
class CompiledKernel:
    """Cached compiled Ascend 950DT kernel ready for zero-copy ACL launch."""

    lowered: LoweredMLIR
    compile_output: driver.CompileOutput
    runtime_handle: Any
    runtime_params: tuple[ParamSpec, ...]

    @property
    def mlir(self) -> str:
        return self.lowered.mlir

    @property
    def asc_source(self) -> str:
        return self.compile_output.asc_source

    @property
    def telemetry(self) -> driver.PassTelemetryRecord:
        return self.compile_output.telemetry

    def __post_init__(self) -> None:
        meta = self.compile_output.metadata
        arg_kinds = getattr(self.runtime_handle, "arg_kinds", None)
        object.__setattr__(self, "_is_native_acl", getattr(self.runtime_handle, "_lib", None) is not None)
        object.__setattr__(self, "_default_blocks", int(meta.get("default_block_dim", 0) or 0))
        object.__setattr__(self, "_dyn_ubuf", meta.get("dyn_ubuf_size"))
        object.__setattr__(self, "_row_elems", int(meta.get("row_elems", 0) or 0))
        object.__setattr__(self, "_arg_kinds_len", len(arg_kinds) if arg_kinds is not None else -1)
        object.__setattr__(self, "_rt_launch", self.runtime_handle.launch)

    def _resolve_launch_args(self, runtime_args: tuple[Any, ...]) -> tuple[Any, ...]:
        if self._arg_kinds_len == len(runtime_args) + 1:
            row_elems = self._row_elems
            total_extent = 0
            for arg in runtime_args:
                fn_numel = getattr(arg, "numel", None)
                if fn_numel is not None:
                    numel = int(fn_numel())
                    total_extent = (numel // row_elems) if row_elems > 0 else numel
                    break
            return (*runtime_args, total_extent)
        return runtime_args

    def launch(
        self,
        grid: int | Sequence[int],
        *runtime_args: Any,
        stream: Any = None,
        guard_zero_fallback: bool = True,
    ) -> None:
        logical_blocks = grid if isinstance(grid, int) else (grid[0] if len(grid) == 1 else _grid_to_num_blocks(grid))
        default_blocks = self._default_blocks
        num_blocks = logical_blocks if (default_blocks <= 0 or logical_blocks < default_blocks) else default_blocks
        launch_args = runtime_args if (self._arg_kinds_len != len(runtime_args) + 1) else self._resolve_launch_args(runtime_args)
        if _TRACE_ENABLED:
            _record_compiled_trace(self)
        if self._is_native_acl:
            # Native AscendCL launch never invokes PyTorch ops and atomically advances ACL dispatch_count
            self._rt_launch(num_blocks, *launch_args, stream=stream, dyn_ubuf_size=self._dyn_ubuf)
            return
        before = driver.dispatch_count() if guard_zero_fallback else 0
        if guard_zero_fallback:
            with driver.TorchComputeGuard(strict=True):
                self._rt_launch(num_blocks, *launch_args, stream=stream, dyn_ubuf_size=self._dyn_ubuf)
            after = driver.dispatch_count()
            if after <= before:
                raise driver.AntiCheatViolation(
                    f"Zero-fallback check failed for '{self.lowered.kernel_name}': native ACL dispatch_count did not advance"
                )
        else:
            self._rt_launch(num_blocks, *launch_args, stream=stream, dyn_ubuf_size=self._dyn_ubuf)


class _KernelLauncher:
    """Bound `kernel[grid]` launcher matching Triton's `fn[grid](*args, **kwargs)` syntax."""
    __slots__ = ("_jit_fn", "_grid")

    def __init__(self, jit_fn: "JITFunction", grid: Any) -> None:
        self._jit_fn = jit_fn
        self._grid = grid

    def __call__(self, *args: Any, stream: Any = None, guard_zero_fallback: bool = True, **kwargs: Any) -> CompiledKernel:
        jf = self._jit_fn
        grid = self._grid
        ptr_idx = jf._ptr_arg_indices
        if (
            ptr_idx is not None
            and len(args) == jf._runtime_param_count
            and "compiler_options" not in kwargs
            and not callable(grid)
        ):
            fkey = (
                tuple(getattr(args[i], "dtype", type(args[i])) for i in ptr_idx),
                tuple(kwargs.items()),
            )
            hit = jf._fast_cache.get(fkey)
            if hit is not None:
                ck = hit[0]
                if ck._is_native_acl and not _TRACE_ENABLED and ck._arg_kinds_len == len(args):
                    logical = grid if type(grid) is int else (grid[0] if len(grid) == 1 else _grid_to_num_blocks(grid))
                    db = ck._default_blocks
                    nb = logical if (db <= 0 or logical < db) else db
                    ck._rt_launch(nb, *args, stream=stream, dyn_ubuf_size=ck._dyn_ubuf)
                    return ck
                ck.launch(grid, *args, stream=stream, guard_zero_fallback=guard_zero_fallback)
                return ck
        compiled, runtime_args, meta = jf._prepare_and_compile(*args, **kwargs)
        resolved_grid = grid(meta) if callable(grid) else grid
        compiled.launch(resolved_grid, *runtime_args, stream=stream, guard_zero_fallback=guard_zero_fallback)
        return compiled


class JITFunction:
    """Compiled Triton+`tlx` kernel entry point for Ascend 950DT."""

    def __init__(
        self,
        fn: Callable[..., Any],
        *,
        hints: Sequence[Any] = (),
        audit: bool = True,
    ) -> None:
        self.fn = fn
        self.__name__ = fn.__name__
        self.__doc__ = fn.__doc__
        self._sig = inspect.signature(fn)
        self._hints = tuple(hints)
        self._audit = bool(audit)
        self._cache: dict[tuple[Any, ...], CompiledKernel] = {}
        self._runtime_param_count = sum(1 for p in self._sig.parameters.values() if not _is_constexpr_param(p))
        self._fast_cache: dict[tuple[Any, ...], tuple[CompiledKernel, dict[str, Any]]] = {}
        self._ptr_arg_indices: tuple[int, ...] | None = None

    def _bind_specs(self, *args: Any, **kwargs: Any) -> tuple[list[ParamSpec], list[Any], dict[str, Any]]:
        bound = self._sig.bind(*args, **kwargs)
        bound.apply_defaults()
        specs: list[ParamSpec] = []
        runtime_vals: list[Any] = []
        meta: dict[str, Any] = {}
        for pname, param in self._sig.parameters.items():
            val = bound.arguments[pname]
            is_c = _is_constexpr_param(param) or isinstance(val, tl.constexpr)
            spec = _infer_arg_spec(pname, val, is_c)
            specs.append(spec)
            if spec.is_constexpr:
                meta[pname] = spec.constexpr_val
            else:
                runtime_vals.append(val)
                if not spec.is_pointer:
                    meta[pname] = val
        return specs, runtime_vals, meta

    def _cache_key(self, specs: Sequence[ParamSpec]) -> tuple[Any, ...]:
        key: list[Any] = []
        for s in specs:
            if s.is_constexpr:
                key.append((s.name, "const", repr(s.constexpr_val)))
            else:
                key.append((s.name, "ptr" if s.is_pointer else "val", s.dtype.mlir_type, s.align))
        return tuple(key)

    def inspect_mlir(self, *args: Any, **kwargs: Any) -> LoweredMLIR:
        """Lower this kernel AST to TenonHL MLIR without invoking the backend compiler or NPU."""
        specs, _, _ = self._bind_specs(*args, **kwargs)
        return lower_kernel_to_mlir(self.fn, specs, hints=self._hints, audit=self._audit)

    def _prepare_and_compile(
        self,
        *args: Any,
        compiler_options: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> tuple[CompiledKernel, list[Any] | tuple[Any, ...], dict[str, Any]]:
        ptr_idx = self._ptr_arg_indices
        if compiler_options is None and len(args) == self._runtime_param_count:
            if ptr_idx is not None:
                fkey = (
                    tuple(getattr(args[i], "dtype", type(args[i])) for i in ptr_idx),
                    tuple(kwargs.items()),
                )
                hit = self._fast_cache.get(fkey)
                if hit is not None:
                    return hit[0], args, hit[1]
            fkey = None
        else:
            fkey = None

        specs, runtime_vals, meta = self._bind_specs(*args, **kwargs)
        ckey = self._cache_key(specs)
        if compiler_options:
            ckey = (*ckey, ("__opts__", tuple(sorted((str(k), repr(v)) for k, v in compiler_options.items()))))
        cached = self._cache.get(ckey)
        if cached is not None:
            if compiler_options is None and len(args) == self._runtime_param_count:
                if self._ptr_arg_indices is None:
                    self._ptr_arg_indices = tuple(
                        i for i, s in enumerate(s for s in specs if not s.is_constexpr) if s.is_pointer
                    )
                fkey = (
                    tuple(getattr(args[i], "dtype", type(args[i])) for i in self._ptr_arg_indices),
                    tuple(kwargs.items()),
                )
                self._fast_cache[fkey] = (cached, meta)
            return cached, runtime_vals, meta

        lowered = lower_kernel_to_mlir(self.fn, specs, hints=self._hints, audit=self._audit)
        comp_out = driver.compile_mlir_to_asc(lowered, options=compiler_options)
        dyn_ubuf = comp_out.metadata.get("dyn_ubuf_size")
        rt_handle = driver.compile_and_load_asc(
            comp_out.asc_source,
            comp_out.func_name,
            arg_types=None,
            dyn_ubuf_size=dyn_ubuf,
        )
        compiled = CompiledKernel(
            lowered=lowered,
            compile_output=comp_out,
            runtime_handle=rt_handle,
            runtime_params=lowered.runtime_params,
        )
        self._cache[ckey] = compiled
        if compiler_options is None and len(args) == self._runtime_param_count:
            if self._ptr_arg_indices is None:
                self._ptr_arg_indices = tuple(
                    i for i, s in enumerate(s for s in specs if not s.is_constexpr) if s.is_pointer
                )
            fkey = (
                tuple(getattr(args[i], "dtype", type(args[i])) for i in self._ptr_arg_indices),
                tuple(kwargs.items()),
            )
            self._fast_cache[fkey] = (compiled, meta)
        return compiled, runtime_vals, meta

    def compile(
        self,
        *args: Any,
        compiler_options: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> CompiledKernel:
        compiled, _, _ = self._prepare_and_compile(*args, compiler_options=compiler_options, **kwargs)
        return compiled

    def __getitem__(self, grid: Any) -> _KernelLauncher:
        return _KernelLauncher(self, grid)


def jit(
    fn: Callable[..., Any] | None = None,
    *,
    hints: Sequence[Any] = (),
    audit: bool = True,
) -> Any:
    """Decorator compiling a Triton+`tlx` Python kernel through TenonHL MLIR -> `.asc` -> ACL."""
    if fn is not None:
        return JITFunction(fn, hints=hints, audit=audit)

    def _decorator(target_fn: Callable[..., Any]) -> JITFunction:
        return JITFunction(target_fn, hints=hints, audit=audit)

    return _decorator


class Heuristics:
    """Computes derived constexpr kwargs before kernel dispatch."""

    def __init__(self, fn: JITFunction | "Autotuner", values: Mapping[str, Callable[[Mapping[str, Any]], Any]]) -> None:
        self.fn = fn
        self.values = dict(values)

    def __getitem__(self, grid: Any) -> Callable[..., Any]:
        def _launch(*args: Any, **kwargs: Any) -> Any:
            meta = dict(kwargs)
            for k, compute in self.values.items():
                meta[k] = compute(meta)
            return self.fn[grid](*args, **meta)

        return _launch


def heuristics(values: Mapping[str, Callable[[Mapping[str, Any]], Any]]) -> Callable[[Any], Heuristics]:
    def _decorator(fn: Any) -> Heuristics:
        return Heuristics(fn, values)

    return _decorator


class Autotuner:
    """Benchmarks candidate `Config` schedules and caches the fastest config per key."""

    def __init__(
        self,
        fn: JITFunction,
        configs: Sequence[Config],
        key: Sequence[str],
        *,
        warmup: int = 5,
        rep: int = 20,
    ) -> None:
        if not configs:
            raise ValueError("@autotune requires at least one Config")
        self.fn = fn
        self.configs = tuple(configs)
        self.key = tuple(key)
        self.warmup = int(warmup)
        self.rep = int(rep)
        self.cache: dict[tuple[Any, ...], Config] = {}
        self.best_config: Config | None = None

    def _bench_config(self, cfg: Config, grid: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> float:
        merged = dict(kwargs)
        merged.update(cfg.all_kwargs())
        launcher = self.fn[grid]
        for _ in range(self.warmup):
            launcher(*args, **merged)
        try:
            import torch
            import torch_npu  # noqa: F401

            if hasattr(torch, "npu") and torch.npu.is_available():
                start = torch.npu.Event(enable_timing=True)
                end = torch.npu.Event(enable_timing=True)
                start.record()
                for _ in range(self.rep):
                    launcher(*args, **merged)
                end.record()
                torch.npu.synchronize()
                return float(start.elapsed_time(end)) / max(self.rep, 1)
        except Exception:
            pass
        t0 = time.perf_counter()
        for _ in range(self.rep):
            launcher(*args, **merged)
        return (time.perf_counter() - t0) * 1000.0 / max(self.rep, 1)

    def _extract_key(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[Any, ...]:
        bound = self.fn._sig.bind_partial(*args, **kwargs)
        return tuple(bound.arguments.get(k) for k in self.key)

    def __getitem__(self, grid: Any) -> Callable[..., Any]:
        def _launch(*args: Any, **kwargs: Any) -> CompiledKernel:
            ckey = self._extract_key(args, kwargs)
            best = self.cache.get(ckey)
            if best is None:
                best_ms = float("inf")
                for cfg in self.configs:
                    ms = self._bench_config(cfg, grid, args, kwargs)
                    if ms < best_ms:
                        best_ms = ms
                        best = cfg
                assert best is not None
                self.cache[ckey] = best
                self.best_config = best
            merged = dict(kwargs)
            merged.update(best.all_kwargs())
            return self.fn[grid](*args, **merged)

        return _launch


def autotune(
    configs: Sequence[Config],
    key: Sequence[str],
    *,
    warmup: int = 5,
    rep: int = 20,
) -> Callable[[JITFunction], Autotuner]:
    def _decorator(fn: JITFunction) -> Autotuner:
        return Autotuner(fn, configs=configs, key=key, warmup=warmup, rep=rep)

    return _decorator


__all__ = [
    "Config",
    "CompiledKernel",
    "JITFunction",
    "Heuristics",
    "Autotuner",
    "jit",
    "heuristics",
    "autotune",
    "TraceKernelEntry",
    "clear_compiled_trace",
    "get_compiled_trace",
    "set_trace_enabled",
]
