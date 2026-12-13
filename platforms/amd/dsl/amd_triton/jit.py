"""Tenon JIT for explicit AMD CDNA kernels lowered through MLIR to HIP."""

from __future__ import annotations

import ast
import hashlib
import inspect
import json
import math
import os
import textwrap
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import torch

from . import language as tl
from . import runtime as rt
from .mlir_ast_lowering import ParamSpec, lower_function_to_mlir, parse_kernel_ast

_INT32_MAX = (1 << 31) - 1

_LAUNCH_ONLY_KWARGS = frozenset({
    "num_warps",
    "num_stages",
    "waves_per_eu",
    "matrix_instr_nonkdim",
    "kpack",
    "fast_math",
    "dump_ir",
    "verify_ir",
    "pass_overrides",
    "target",
    "sync",
    "stream",
})
_FAST_CACHE_SAFE_LKW = frozenset({
    "num_warps",
    "num_stages",
    "waves_per_eu",
    "matrix_instr_nonkdim",
    "kpack",
    "fast_math",
    "verify_ir",
    "target",
})

_DTYPE_MAP: dict[Any, tl.dtype] = {
    torch.float32: tl.float32,
    torch.float16: tl.float16,
    torch.bfloat16: tl.bfloat16,
    torch.float64: tl.float64,
    torch.int64: tl.int64,
    torch.int32: tl.int32,
    torch.int16: tl.int16,
    torch.int8: tl.int8,
    torch.uint8: tl.uint8,
    torch.bool: tl.bool_,
}
if hasattr(torch, "float8_e4m3fnuz"):
    _DTYPE_MAP[torch.float8_e4m3fnuz] = tl.float8e4nv
if hasattr(torch, "float8_e4m3fn"):
    _DTYPE_MAP[torch.float8_e4m3fn] = tl.float8e4nv

_SCALAR_TAG_MAP = {
    "F32": ("f32", float),
    "F64": ("f64", float),
    "I64": ("i64", int),
    "I32": ("i32", int),
    "I16": ("i32", int),
    "I8": ("i32", int),
    "U32": ("u32", int),
    "Bool": ("i32", int),
}

_TRACE_ENABLED: bool = False
_EXECUTED_KERNELS: list[Any] = []
_ENV_PASS_OVERRIDES: str = os.environ.get("TENON_AMD_PASS_OVERRIDES", "")
_ZERO_FILL_LAUNCHERS: dict[tuple[int, str], Any] = {}


def set_pass_overrides(overrides: str) -> None:
    """Update active pass_overrides in-process (mirrors TENON_AMD_PASS_OVERRIDES)."""
    global _ENV_PASS_OVERRIDES
    _ENV_PASS_OVERRIDES = str(overrides)


def get_pass_overrides() -> str:
    """Return active in-process pass_overrides string."""
    return _ENV_PASS_OVERRIDES


def set_trace_enabled(enabled: bool) -> None:
    global _TRACE_ENABLED
    _TRACE_ENABLED = bool(enabled)


def clear_compiled_trace() -> None:
    _EXECUTED_KERNELS.clear()


def get_compiled_trace() -> list[Any]:
    return list(_EXECUTED_KERNELS)


def _freeze_constexpr(val: Any) -> Any:
    if isinstance(val, tl.constexpr):
        val = val.value
    fn_obj = getattr(val, "fn", None)
    if callable(val) or callable(fn_obj):
        target = fn_obj if callable(fn_obj) else val
        try:
            src = textwrap.dedent(inspect.getsource(target))
            h = hashlib.sha256(src.encode("utf-8")).hexdigest()[:16]
        except (OSError, TypeError):
            h = str(id(target))
        return ("callable", getattr(target, "__name__", "fn"), h)
    if isinstance(val, list):
        return tuple(_freeze_constexpr(x) for x in val)
    if isinstance(val, tuple):
        return tuple(_freeze_constexpr(x) for x in val)
    return val


def cdiv(x: int, div: int) -> int:
    return (int(x) + int(div) - 1) // int(div)


def _is_constexpr_ann(ann: Any) -> bool:
    if ann is tl.constexpr:
        return True
    if isinstance(ann, str) and ann.strip().split(".")[-1] == "constexpr":
        return True
    return False


def _infer_scalar_dtype(val: Any) -> tl.dtype:
    if isinstance(val, bool):
        return tl.bool_
    if isinstance(val, int):
        return tl.int32 if -(1 << 31) <= val <= (1 << 31) - 1 else tl.int64
    if isinstance(val, float):
        return tl.float32
    raise TypeError(f"Unsupported scalar kernel argument type: {type(val)}")


def _pointer_alignment(ptr: int, itemsize: int) -> int:
    if ptr == 0:
        return max(16, itemsize)
    if ptr % 16 == 0:
        return 16
    if ptr % 8 == 0:
        return 8
    if ptr % 4 == 0:
        return 4
    return max(1, itemsize)


def _scalar_divisibility(val: Any) -> int:
    if isinstance(val, int) and not isinstance(val, bool):
        for d in (16, 8, 4, 2):
            if val % d == 0:
                return d
    return 1


def _is_ptr_idx32_safe(val: Any) -> bool:
    if isinstance(val, torch.Tensor):
        if int(val.numel()) > _INT32_MAX:
            return False
        if val.is_contiguous():
            return True
        elem_max = 0
        for s, st in zip(val.shape, val.stride()):
            if st < 0:
                return False
            if s > 1:
                elem_max += (int(s) - 1) * int(st)
        return elem_max <= _INT32_MAX
    return False


def _scalar_regime(v: int) -> str:
    if v >= 2048:
        return "large"
    if v >= 512:
        return "medium"
    return "small"


def _infer_shape_bucket(
    runtime_vals: dict[str, Any],
    tensor_args: Sequence[torch.Tensor],
) -> dict[str, Any]:
    t0_rows = int(tensor_args[0].shape[0]) if (tensor_args and tensor_args[0].ndim >= 2) else 0
    t0_cols = int(tensor_args[0].shape[-1]) if (tensor_args and tensor_args[0].ndim >= 2) else 0
    t1_rows = int(tensor_args[1].shape[0]) if (len(tensor_args) > 1 and tensor_args[1].ndim >= 2) else 0
    m_v = int(runtime_vals.get("M", runtime_vals.get("m", t0_rows)))
    n_v = int(runtime_vals.get("N", runtime_vals.get("n", t1_rows)))
    k_v = int(runtime_vals.get("K", runtime_vals.get("k", t0_cols)))
    tok_v = t0_rows if t0_rows > 0 else m_v
    bucket: dict[str, Any] = {
        "m_regime": _scalar_regime(m_v),
        "n_regime": _scalar_regime(n_v),
        "k_regime": _scalar_regime(k_v),
        "tok_regime": "large" if tok_v >= 2048 else "small",
    }
    if m_v > 0 and n_v > 0:
        bucket["m_tiles128"] = int(min(128, max(1, cdiv(m_v, 128))))
        bucket["n_tiles128"] = int(min(128, max(1, cdiv(n_v, 128))))
    return bucket


def _fast_shape_bucket_tuple(
    args: Sequence[Any],
    m_pos: int,
    n_pos: int,
    k_pos: int,
) -> tuple[Any, ...]:
    a0 = args[0] if args else None
    a1 = args[1] if len(args) > 1 else None
    t0_rows = int(a0.shape[0]) if (isinstance(a0, torch.Tensor) and a0.ndim >= 2) else 0
    t0_cols = int(a0.shape[-1]) if (isinstance(a0, torch.Tensor) and a0.ndim >= 2) else 0
    t1_rows = int(a1.shape[0]) if (isinstance(a1, torch.Tensor) and a1.ndim >= 2) else 0
    m_v = int(args[m_pos]) if m_pos >= 0 else t0_rows
    n_v = int(args[n_pos]) if n_pos >= 0 else t1_rows
    k_v = int(args[k_pos]) if k_pos >= 0 else t0_cols
    tok_v = t0_rows if t0_rows > 0 else m_v
    return (
        _scalar_regime(m_v),
        _scalar_regime(n_v),
        _scalar_regime(k_v),
        "large" if tok_v >= 2048 else "small",
        int(min(128, max(1, cdiv(m_v, 128)))) if (m_v > 0 and n_v > 0) else 0,
        int(min(128, max(1, cdiv(n_v, 128)))) if (m_v > 0 and n_v > 0) else 0,
    )


def _normalize_grid(grid: Any, meta: dict[str, Any]) -> tuple[int, int, int]:
    raw = grid(meta) if callable(grid) else grid
    if isinstance(raw, int):
        return (int(raw), 1, 1)
    dims = tuple(int(d) for d in raw)
    if len(dims) == 1:
        return (dims[0], 1, 1)
    if len(dims) == 2:
        return (dims[0], dims[1], 1)
    if len(dims) == 3:
        return (dims[0], dims[1], dims[2])
    raise ValueError(f"Grid must be 1D..3D, got {dims!r}")


_GET_RAW_STREAM = getattr(torch._C, "_cuda_getCurrentRawStream", None)


def _compute_kb_shape_bucket(
    param_set: frozenset[str],
    named_vals: dict[str, Any],
    ce_map: dict[str, Any],
) -> dict[str, Any]:
    """Bounded shape-regime summary for KB GEMM/Conv AUTO_SCHEDULE passes."""
    bucket: dict[str, Any] = {}
    if "M" in param_set and "N" in param_set and "K" in param_set:
        m = named_vals.get("M")
        n = named_vals.get("N")
        k = named_vals.get("K")
        if isinstance(m, int) and isinstance(n, int) and isinstance(k, int) and m > 0 and n > 0 and k > 0:
            batch = 1
            for bk in ("batch", "BATCH"):
                bv = named_vals.get(bk)
                if isinstance(bv, int) and bv > 0:
                    batch = bv
                    break
            bucket["m_regime"] = (
                "le_192" if m <= 192 else
                ("le_256" if m <= 256 else
                 ("le_768" if m <= 768 else
                  ("ge_2048" if m >= 2048 else "mid")))
            )
            bucket["n_regime"] = (
                "ge_4096" if n >= 4096 else
                ("ge_2048" if n >= 2048 else
                 ("ge_1024" if n >= 1024 else "small"))
            )
            bucket["k_regime"] = (
                "ge_8192" if k >= 8192 else
                ("ge_1024" if k >= 1024 else
                 ("ge_256" if k >= 256 else "small"))
            )
            mn = m * n
            bucket["mn_regime"] = (
                "ge_256m" if mn >= 268435456 else
                ("ge_16m" if mn >= 16777216 else
                 ("le_256k" if mn <= 262144 else "mid"))
            )
            t32 = batch * cdiv(m, 32) * cdiv(n, 32)
            t64 = batch * cdiv(m, 64) * cdiv(n, 64)
            t128 = batch * cdiv(m, 128) * cdiv(n, 128)
            t128x64 = batch * cdiv(m, 128) * cdiv(n, 64)
            if batch > 1:
                wave = "large_128x64" if t128x64 >= 192 else ("mid_64x64" if t64 >= 72 else "small_32x32")
            else:
                if m <= 192 and t32 <= 64:
                    wave = "tiny_16x32"
                elif t64 < 72:
                    wave = "small_32x32"
                elif t128 < 192:
                    wave = "mid_64x64"
                else:
                    wave = "large_128x64"
            bucket["wave_regime"] = wave
            bucket["tiles128_cap"] = int(min(64, max(1, t128)))
            bucket["tiles64_cap"] = int(min(65, max(1, t64)))
            bucket["m_tiles128"] = int(min(128, max(1, cdiv(m, 128))))
            bucket["n_tiles128"] = int(min(128, max(1, cdiv(n, 128))))
            bucket["tok_regime"] = "large" if m >= 2048 else "small"
            return bucket

    if "Ci" in param_set and "Co" in param_set:
        ci = named_vals.get("Ci")
        co = named_vals.get("Co")
        if isinstance(ci, int) and isinstance(co, int) and ci > 0 and co > 0:
            n_b = named_vals.get("N", 1)
            n_b = n_b if isinstance(n_b, int) and n_b > 0 else 1
            g = named_vals.get("G", 1)
            g = g if isinstance(g, int) and g > 0 else 1
            co_g = max(1, co // g)
            bucket["co_regime"] = (
                "le_16" if co_g <= 16 else
                ("le_32" if co_g <= 32 else
                 ("eq_64" if co_g == 64 else
                  ("ge_256" if co_g >= 256 else
                   ("ge_64" if co_g >= 64 else "mid"))))
            )
            sp_dims: list[int] = []
            for dn in ("D_out", "H_out", "W_out", "L_out", "Ho", "Wo"):
                dv = named_vals.get(dn)
                if isinstance(dv, int) and dv > 0:
                    sp_dims.append(dv)
            sp_out = math.prod(sp_dims) if sp_dims else 1
            is_trp = bool(ce_map.get("TRP", False))
            st_dims = [int(ce_map[sn]) for sn in ("S0", "S1", "S2") if sn in ce_map and isinstance(ce_map[sn], int)]
            s_prod = math.prod(st_dims) if st_dims else 1
            if is_trp and s_prod > 1 and len(st_dims) == len(sp_dims):
                q_sp_max = math.prod(cdiv(d_v, s_v) for d_v, s_v in zip(sp_dims, st_dims))
                vol = n_b * q_sp_max * g * s_prod
            else:
                vol = n_b * sp_out * g
            bucket["vol_ge_4096"] = bool(vol >= 4096)
            bucket["grid128_ge_162"] = bool(cdiv(n_b * sp_out, 128) * cdiv(co_g, 128) * g >= 162)
            return bucket

    return bucket


def _current_stream_ptr(explicit_stream: Any = None, dev_idx: int = -1) -> int:
    if explicit_stream is not None:
        if isinstance(explicit_stream, int):
            return explicit_stream
        return int(getattr(explicit_stream, "cuda_stream", 0))
    if _GET_RAW_STREAM is not None:
        return int(_GET_RAW_STREAM(dev_idx if dev_idx >= 0 else torch.cuda.current_device()))
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        return int(torch.cuda.current_stream().cuda_stream)
    return 0


def current_cuda_stream_ptr(device_index: int = -1) -> int:
    return _current_stream_ptr(None, device_index)


def _zero_fill_tensor(tensor: torch.Tensor, target_arch: str, stream_ptr: int) -> None:
    n_u32 = (int(tensor.numel()) * int(tensor.element_size()) + 3) >> 2
    if n_u32 <= 0:
        return
    if hasattr(rt, "memset_zero_u32"):
        rt.memset_zero_u32(int(tensor.data_ptr()), n_u32, stream_ptr)
        return
    dev_idx = int(tensor.device.index) if tensor.device.index is not None else 0
    key = (dev_idx, str(target_arch))
    launcher = _ZERO_FILL_LAUNCHERS.get(key)
    if launcher is None:
        hip_src = (
            "#include <hip/hip_runtime.h>\n"
            'extern "C" __global__ void _tenon_amd_zero_u32('
            "unsigned int* __restrict__ dst, unsigned long long n) {\n"
            "  unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;\n"
            "  if (i < n) dst[i] = 0u;\n"
            "}\n"
        )
        kid = rt.compile_hip_kernel(
            hip_src,
            "_tenon_amd_zero_u32",
            dynamic_lds_bytes=0,
            fast_math=True,
            arch=str(target_arch),
        )
        launcher = rt.create_fast_launcher(kid, ["ptr", "i64"], [256, 1, 1], 0)
        _ZERO_FILL_LAUNCHERS[key] = launcher
    gx = (n_u32 + 255) // 256
    launcher.launch_tuple(gx, 1, 1, (int(tensor.data_ptr()), int(n_u32)), stream_ptr)


@dataclass
class CompiledHipKernel:
    kernel_id: int
    cache_key: tuple[Any, ...]
    target_arch: str
    pre_ir: str
    post_ir: str
    hip_source: str
    telemetry_json: str
    launch_spec: Any
    param_packers: list[tuple[str, bool, str, Callable[[Any], Any]]]
    block_dims: tuple[int, int, int]
    dynamic_lds_bytes: int
    fast_launcher: Any = None
    param_pos: tuple[int, ...] = ()
    pass_overrides: tuple[tuple[str, str], ...] = ()
    ce_meta: dict[str, Any] = field(default_factory=dict)
    auto_tile: bool = False
    shape_bucket: tuple[Any, ...] = ()
    m_pos: int = -1
    n_pos: int = -1
    k_pos: int = -1
    tensor_guards: tuple[tuple[int, Any, int], ...] = ()
    scalar_guards: tuple[tuple[int, type, int, bool], ...] = ()
    ce_guards: tuple[tuple[int, Any], ...] = ()
    args_in_order: bool = False
    dev_idx: int = -1
    zero_init_pos: int = -1
    auto_kb: bool = False
    pass_overrides_str: str = ""
    kb_mnk_only: bool = False
    last_mnk: tuple[Any, Any, Any] | None = None

    @property
    def telemetry(self) -> dict[str, Any]:
        return json.loads(self.telemetry_json) if self.telemetry_json else {}

    @property
    def stats(self) -> dict[str, Any]:
        return rt.get_kernel_stats(self.kernel_id) if self.kernel_id > 0 else {}


class _GridLauncher:
    __slots__ = ("_fn", "_grid")

    def __init__(self, fn: JITFunction, grid: Any) -> None:
        self._fn = fn
        self._grid = grid

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._fn._launch(self._grid, args, kwargs)


class JITFunction:
    def __init__(
        self,
        fn: Callable[..., Any],
        *,
        fast_math: bool = True,
        hints: Sequence[Any] = (),
        verify_ir: bool = True,
        target: str | None = None,
    ) -> None:
        self.fn = fn
        self.__name__ = fn.__name__
        self.__qualname__ = getattr(fn, "__qualname__", fn.__name__)
        self.__module__ = getattr(fn, "__module__", "")
        self.__doc__ = fn.__doc__
        self.fast_math = bool(fast_math)
        self.hints = tuple(hints)
        self.verify_ir = bool(verify_ir)
        self.target = str(target) if target else None
        self._sig = inspect.signature(fn)
        self._param_names = tuple(self._sig.parameters.keys())
        self._param_index = {n: i for i, n in enumerate(self._param_names)}
        self._param_set = frozenset(self._param_names)
        self._ce_names = frozenset(
            n for n, p in self._sig.parameters.items() if _is_constexpr_ann(p.annotation)
        )
        self._non_ce_names = tuple(n for n in self._param_names if n not in self._ce_names)
        self._non_ce_index = {n: i for i, n in enumerate(self._non_ce_names)}
        self._func_def, self._source = parse_kernel_ast(fn)
        self._src_hash = hashlib.sha256(self._source.encode("utf-8")).hexdigest()[:16]
        self._cache: dict[tuple[Any, ...], CompiledHipKernel] = {}
        self._fast_cache: dict[Any, CompiledHipKernel] = {}
        self._cache_epoch: int = -1

    def clear_cache(self) -> None:
        self._cache.clear()
        self._fast_cache.clear()
        self._cache_epoch = -1

    def _sync_cache_epoch(self) -> None:
        ep = rt.get_cache_epoch()
        if self._cache_epoch != ep:
            self._cache.clear()
            self._fast_cache.clear()
            self._cache_epoch = ep

    def __getitem__(self, grid: Any) -> _GridLauncher:
        return _GridLauncher(self, grid)

    def run(self, grid: Any, *args: Any) -> CompiledHipKernel:
        return self._launch(grid, args, {})

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError(f"JIT kernel '{self.__name__}' must be launched with grid syntax: `{self.__name__}[grid](*args)`.")

    def _split_kwargs(self, kwargs: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        k_kw: dict[str, Any] = {}
        l_kw: dict[str, Any] = {}
        for k, v in kwargs.items():
            if k in _LAUNCH_ONLY_KWARGS and k not in self._param_set:
                l_kw[k] = v
            else:
                k_kw[k] = v
        return k_kw, l_kw

    def _specialize(
        self,
        args: Sequence[Any],
        k_kw: dict[str, Any],
        l_kw: dict[str, Any],
        *,
        require_device: bool = True,
    ):
        bound = self._sig.bind(*args, **k_kw)
        bound.apply_defaults()
        specs: list[ParamSpec] = []
        runtime_vals: dict[str, Any] = {}
        constexpr_map: dict[str, Any] = {}
        target = str(l_kw.get("target") or self.target or rt.detect_amd_arch())
        key_parts: list[Any] = [self.__name__, self._src_hash, target]

        for name, param in self._sig.parameters.items():
            val = bound.arguments[name]
            if _is_constexpr_ann(param.annotation) or isinstance(val, tl.constexpr):
                cv = val.value if isinstance(val, tl.constexpr) else val
                constexpr_map[name] = cv
                specs.append(ParamSpec(name=name, is_constexpr=True, constexpr_val=cv))
                key_parts.append((name, "ce", _freeze_constexpr(cv)))
            elif isinstance(val, torch.Tensor):
                if require_device and not val.is_cuda:
                    raise ValueError(f"Tensor argument {name!r} must reside on HIP/CUDA device")
                if val.dtype not in _DTYPE_MAP:
                    raise TypeError(f"Unsupported tensor dtype {val.dtype} for argument {name!r}")
                dt = _DTYPE_MAP[val.dtype]
                align = _pointer_alignment(int(val.data_ptr()), dt.itemsize)
                idx32 = _is_ptr_idx32_safe(val)
                specs.append(
                    ParamSpec(
                        name=name, is_constexpr=False, is_pointer=True,
                        dtype=dt, alignment=align, divisibility=align, idx32=idx32,
                    )
                )
                runtime_vals[name] = val
                key_parts.append((name, "ptr", dt.name, align, idx32))
            else:
                dt = _infer_scalar_dtype(val)
                div = _scalar_divisibility(val)
                specs.append(
                    ParamSpec(
                        name=name, is_constexpr=False, is_pointer=False,
                        dtype=dt, divisibility=div,
                    )
                )
                runtime_vals[name] = val
                key_parts.append((name, "sc", dt.name, div))

        fast_math = bool(l_kw.get("fast_math", self.fast_math))
        num_warps = l_kw.get("num_warps")
        num_stages = l_kw.get("num_stages")
        raw_ov = l_kw.get("pass_overrides") if "pass_overrides" in l_kw else (_ENV_PASS_OVERRIDES or None)
        pass_ov = rt._normalize_pass_overrides(raw_ov, include_env=True)
        key_parts.extend([fast_math, num_warps, num_stages, tuple(sorted(pass_ov.items()))])
        return tuple(key_parts), specs, runtime_vals, constexpr_map, fast_math, num_warps, num_stages, pass_ov, target

    def lower(self, *args: Any, **kwargs: Any) -> str:
        """Lower this kernel to canonical `TenonHL` MLIR text without invoking `_C`."""
        k_kw, l_kw = self._split_kwargs(kwargs)
        _, specs, rv, ce_map, fast_math, num_warps, num_stages, _, target = self._specialize(
            args, k_kw, l_kw, require_device=False
        )
        auto_kb = bool(ce_map.get("AUTO_SCHEDULE"))
        auto_zero = any(
            isinstance(ce_map.get(k), int) and ce_map.get(k) == 0
            for k in ("BM", "BN", "BK", "BLOCK_M", "BLOCK_N", "BLOCK_K")
        )
        if auto_kb:
            sb = _compute_kb_shape_bucket(self._param_set, rv, ce_map) or None
        elif auto_zero:
            sb = _infer_shape_bucket(rv, [v for v in rv.values() if isinstance(v, torch.Tensor)])
        else:
            sb = None
        return lower_function_to_mlir(
            self.fn,
            specs,
            func_def=self._func_def,
            kernel_name=self.__name__,
            hints=self.hints,
            fast_math=fast_math,
            num_warps=num_warps,
            num_stages=num_stages,
            target=target,
            shape_bucket=sb,
        )

    def _get_or_compile(
        self,
        args: Sequence[Any],
        k_kw: dict[str, Any],
        l_kw: dict[str, Any],
        *,
        compile_device_binary: bool = True,
        raw_kwargs: dict[str, Any] | None = None,
    ) -> tuple[CompiledHipKernel, dict[str, Any], dict[str, Any]]:
        if compile_device_binary:
            self._sync_cache_epoch()
        key, specs, runtime_vals, ce_map, fast_math, num_warps, num_stages, pass_ov, target = self._specialize(
            args, k_kw, l_kw, require_device=compile_device_binary
        )
        tensor_list = [v for v in runtime_vals.values() if isinstance(v, torch.Tensor)]
        auto_kb = bool(ce_map.get("AUTO_SCHEDULE"))
        auto_zero = any(
            isinstance(ce_map.get(k), int) and ce_map.get(k) == 0
            for k in ("BM", "BN", "BK", "BLOCK_M", "BLOCK_N", "BLOCK_K")
        )
        is_auto = auto_kb or auto_zero
        if auto_kb:
            sb = _compute_kb_shape_bucket(self._param_set, runtime_vals, ce_map) or None
        elif auto_zero:
            sb = _infer_shape_bucket(runtime_vals, tensor_list)
        else:
            sb = None
        if sb is not None:
            key = key + (("shape_bucket", tuple(sorted(sb.items()))),)
        compiled = self._cache.get(key)
        if compiled is not None and (not compile_device_binary or compiled.kernel_id > 0):
            return compiled, runtime_vals, ce_map

        mlir_text = lower_function_to_mlir(
            self.fn,
            specs,
            func_def=self._func_def,
            kernel_name=self.__name__,
            hints=self.hints,
            fast_math=fast_math,
            num_warps=num_warps,
            num_stages=num_stages,
            target=target,
            shape_bucket=sb,
        )
        res = rt.compile_mlir_to_hip(
            mlir_text,
            verify_ir=bool(l_kw.get("verify_ir", self.verify_ir)),
            dump_ir=bool(l_kw.get("dump_ir", False)),
            fast_math=fast_math,
            target=target,
            pass_overrides=pass_ov,
        )
        if not res.ok:
            raise RuntimeError(f"Tenon AMD MLIR-to-HIP compile failed for '{self.__name__}':\n{res.error}")

        spec = res.launch_spec
        kernel_id = 0
        fast_launcher = None
        packers: list[tuple[str, bool, str, Callable[[Any], Any]]] = []
        fast_kinds: list[str] = []
        param_pos_list: list[int] = []
        non_ce_pos_list: list[int] = []
        for slot in spec.params:
            pname = str(slot.name)
            pidx = self._param_index.get(pname, -1)
            param_pos_list.append(pidx)
            non_ce_pos_list.append(self._non_ce_index.get(pname, -1))
            if slot.is_pointer:
                packers.append((pname, True, "ptr", int))
                fast_kinds.append("ptr")
            else:
                dt_name = str(slot.dtype).split(".")[-1]
                tag, conv = _SCALAR_TAG_MAP.get(dt_name, ("i32", int))
                packers.append((pname, False, tag, conv))
                fast_kinds.append(tag)

        block_dims = (int(spec.block_x), int(spec.block_y), int(spec.block_z))
        dyn_lds = int(spec.dynamic_lds_bytes)

        if compile_device_binary:
            kernel_id = rt.compile_hip_kernel(
                res.hip_source,
                spec.kernel_name,
                dynamic_lds_bytes=dyn_lds,
                fast_math=fast_math,
                arch=spec.target_arch,
            )
            fast_launcher = rt.create_fast_launcher(kernel_id, fast_kinds, block_dims, dyn_lds)

        ce_meta = dict(ce_map)
        tm = int(getattr(spec, "tile_m", 0))
        tn = int(getattr(spec, "tile_n", 0))
        tk = int(getattr(spec, "tile_k", 0))
        sk = int(getattr(spec, "split_k", 1))
        if tm > 0:
            ce_meta["_TILE_M"] = tm
            if ce_meta.get("BM", 0) == 0:
                ce_meta["BM"] = tm
            if ce_meta.get("BLOCK_M", 0) == 0:
                ce_meta["BLOCK_M"] = tm
        if tn > 0:
            ce_meta["_TILE_N"] = tn
            if ce_meta.get("BN", 0) == 0:
                ce_meta["BN"] = tn
            if ce_meta.get("BLOCK_N", 0) == 0:
                ce_meta["BLOCK_N"] = tn
        if tk > 0:
            ce_meta["_TILE_K"] = tk
            if ce_meta.get("BK", 0) == 0:
                ce_meta["BK"] = tk
            if ce_meta.get("BLOCK_K", 0) == 0:
                ce_meta["BLOCK_K"] = tk
        ce_meta["_SPLIT_K"] = max(1, sk)
        ce_meta.setdefault("SPLIT_K", max(1, sk))
        ce_meta.setdefault("MATS_PER_WG", int(getattr(spec, "mats_per_wg", 16)))
        ce_meta.setdefault("ELEMS_PER_WG", int(getattr(spec, "elems_per_wg", 256)))

        t_guards: list[tuple[int, Any, int]] = []
        s_guards: list[tuple[int, type, int, bool]] = []
        c_guards: list[tuple[int, Any]] = []
        pos_args_ok = (
            len(args) == len(self._non_ce_names)
            and self._ce_names.issuperset(k_kw)
            and all(0 <= p < len(args) for p in non_ce_pos_list)
        )
        args_in_order = (
            pos_args_ok
            and tuple(non_ce_pos_list) == tuple(range(len(self._non_ce_names)))
        )
        full_args_in_order = (
            len(args) == len(self._param_names)
            and not k_kw
            and all(p >= 0 for p in param_pos_list)
        )
        launch_pos_list = non_ce_pos_list if pos_args_ok else param_pos_list
        if pos_args_ok:
            for pos, sp in enumerate(p for p in specs if not p.is_constexpr):
                val = args[pos]
                if sp.is_pointer and isinstance(val, torch.Tensor):
                    amask = min(15, max(0, int(sp.alignment) - 1))
                    t_guards.append((pos, val.dtype, amask))
                elif not sp.is_pointer:
                    div = max(1, int(sp.divisibility))
                    dmask = (div - 1) if (div & (div - 1)) == 0 else 0
                    exp_i32 = (type(val) is int) and (-(1 << 31) <= val <= (1 << 31) - 1)
                    s_guards.append((pos, type(val), dmask, exp_i32))
        elif full_args_in_order:
            for sp in specs:
                pos = self._param_index[sp.name]
                val = args[pos]
                if sp.is_constexpr:
                    c_guards.append((pos, _freeze_constexpr(ce_map[sp.name])))
                elif sp.is_pointer and isinstance(val, torch.Tensor):
                    amask = min(15, max(0, int(sp.alignment) - 1))
                    t_guards.append((pos, val.dtype, amask))
                else:
                    div = max(1, int(sp.divisibility))
                    dmask = (div - 1) if (div & (div - 1)) == 0 else 0
                    exp_i32 = (type(val) is int) and (-(1 << 31) <= val <= (1 << 31) - 1)
                    s_guards.append((pos, type(val), dmask, exp_i32))

        zero_init_slot = int(getattr(spec, "zero_init_arg", -1))
        zero_init_pos = -1
        if 0 <= zero_init_slot < len(launch_pos_list):
            zero_init_pos = launch_pos_list[zero_init_slot]

        if sb is None:
            sb_tuple: tuple[Any, ...] = ()
        elif auto_kb:
            sb_tuple = tuple(sorted(sb.items()))
        else:
            sb_tuple = (
                sb["m_regime"],
                sb["n_regime"],
                sb["k_regime"],
                sb["tok_regime"],
                int(sb.get("m_tiles128", 0)),
                int(sb.get("n_tiles128", 0)),
            )

        if full_args_in_order:
            m_pos = self._param_index.get("M", self._param_index.get("m", -1))
            n_pos = self._param_index.get("N", self._param_index.get("n", -1))
            k_pos = self._param_index.get("K", self._param_index.get("k", -1))
        else:
            def _non_ce_pos(u_name: str, l_name: str) -> int:
                if u_name in self._non_ce_names:
                    return self._non_ce_names.index(u_name)
                return self._non_ce_names.index(l_name) if l_name in self._non_ce_names else -1
            m_pos = _non_ce_pos("M", "m")
            n_pos = _non_ce_pos("N", "n")
            k_pos = _non_ce_pos("K", "k")
        dev_idx = int(tensor_list[0].device.index) if (tensor_list and tensor_list[0].device.index is not None) else -1
        kb_mnk_only = (
            auto_kb
            and m_pos >= 0 and n_pos >= 0 and k_pos >= 0
            and "M" in self._param_set and "N" in self._param_set and "K" in self._param_set
            and "batch" not in self._param_set and "BATCH" not in self._param_set
        )
        init_mnk = (runtime_vals["M"], runtime_vals["N"], runtime_vals["K"]) if kb_mnk_only else None

        compiled = CompiledHipKernel(
            kernel_id=kernel_id,
            cache_key=key,
            target_arch=spec.target_arch,
            pre_ir=res.pre_ir or mlir_text,
            post_ir=res.post_ir,
            hip_source=res.hip_source,
            telemetry_json=res.telemetry_json,
            launch_spec=spec,
            param_packers=packers,
            block_dims=block_dims,
            dynamic_lds_bytes=dyn_lds,
            fast_launcher=fast_launcher,
            param_pos=tuple(launch_pos_list),
            pass_overrides=tuple(sorted(pass_ov.items())),
            ce_meta=ce_meta,
            auto_tile=is_auto,
            shape_bucket=sb_tuple,
            m_pos=m_pos,
            n_pos=n_pos,
            k_pos=k_pos,
            tensor_guards=tuple(t_guards),
            scalar_guards=tuple(s_guards),
            ce_guards=tuple(c_guards),
            args_in_order=args_in_order,
            dev_idx=dev_idx,
            zero_init_pos=zero_init_pos,
            auto_kb=auto_kb,
            pass_overrides_str=_ENV_PASS_OVERRIDES,
            kb_mnk_only=kb_mnk_only,
            last_mnk=init_mnk,
        )
        self._cache[key] = compiled
        if (
            compile_device_binary
            and fast_launcher is not None
            and (pos_args_ok or full_args_in_order)
            and not (l_kw.keys() - _FAST_CACHE_SAFE_LKW)
            and self._ce_names.issuperset(k_kw)
        ):
            kw_src = raw_kwargs if raw_kwargs is not None else k_kw
            def _fc_add(fk: Any) -> None:
                prev = self._fast_cache.get(fk, ())
                if any(c.cache_key == compiled.cache_key for c in prev):
                    return
                if len(prev) < 8:
                    self._fast_cache[fk] = (compiled,) + prev
            try:
                if not kw_src:
                    _fc_add(len(args))
                else:
                    _fc_add((len(args), tuple(kw_src.items())))
                    _fc_add(
                        (len(args), tuple((k, _freeze_constexpr(v)) for k, v in sorted(kw_src.items())))
                    )
            except TypeError:
                pass
        if rt._TELEM_LOG_ACTIVE or rt._is_telemetry_env_set():
            rt.log_bound_telemetry(compiled.telemetry_json, self.__name__, key, qualname=self.__qualname__)
        return compiled, runtime_vals, ce_map

    def compile(self, *args: Any, **kwargs: Any) -> CompiledHipKernel:
        k_kw, l_kw = self._split_kwargs(kwargs)
        compiled, _, _ = self._get_or_compile(args, k_kw, l_kw, compile_device_binary=False)
        return compiled

    def compile_offline(self, *args: Any, out_dir: str = "", **kwargs: Any) -> Any:
        compiled = self.compile(*args, **kwargs)
        return rt.compile_hip_offline(
            compiled.hip_source,
            compiled.launch_spec.kernel_name,
            arch=compiled.target_arch,
            out_dir=out_dir,
            fast_math=self.fast_math,
        )

    def inspect_ir(self, *args: Any, **kwargs: Any) -> tuple[str, str]:
        compiled = self.compile(*args, **kwargs)
        return compiled.pre_ir, compiled.post_ir

    def inspect_hip(self, *args: Any, **kwargs: Any) -> str:
        return self.compile(*args, **kwargs).hip_source

    def inspect_telemetry(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return self.compile(*args, **kwargs).telemetry

    def _launch(self, grid: Any, args: Sequence[Any], kwargs: dict[str, Any]) -> CompiledHipKernel:
        if self._cache_epoch == rt.fast_cache_epoch() and self._fast_cache:
            n_args = len(args)
            if not kwargs:
                fkey: Any = n_args
            else:
                try:
                    fkey = (n_args, tuple(kwargs.items()))
                except TypeError:
                    fkey = None
            if fkey is not None:
                entries = self._fast_cache.get(fkey, ())
                for idx, compiled in enumerate(entries):
                    if compiled.pass_overrides_str != _ENV_PASS_OVERRIDES:
                        continue
                    ok = True
                    for pos, edt, amask in compiled.tensor_guards:
                        t = args[pos]
                        if (
                            not isinstance(t, torch.Tensor)
                            or t.dtype is not edt
                            or (amask and (t.data_ptr() & amask) != 0)
                            or (compiled.dev_idx >= 0 and t.get_device() != compiled.dev_idx)
                        ):
                            ok = False
                            break
                    if ok:
                        for pos, ety, dmask, exp_i32 in compiled.scalar_guards:
                            v = args[pos]
                            if type(v) is not ety or (dmask and (v & dmask) != 0):
                                ok = False
                                break
                            if exp_i32 and not (-2147483648 <= v <= 2147483647):
                                ok = False
                                break
                    if ok and compiled.ce_guards:
                        for pos, frozen_val in compiled.ce_guards:
                            if _freeze_constexpr(args[pos]) != frozen_val:
                                ok = False
                                break
                    if ok and compiled.auto_tile:
                        if compiled.auto_kb:
                            if compiled.kb_mnk_only:
                                mnk = (args[compiled.m_pos], args[compiled.n_pos], args[compiled.k_pos])
                                if mnk != compiled.last_mnk:
                                    sb = _compute_kb_shape_bucket(
                                        self._param_set, {"M": mnk[0], "N": mnk[1], "K": mnk[2]}, compiled.ce_meta
                                    )
                                    if tuple(sorted(sb.items())) != compiled.shape_bucket:
                                        ok = False
                                    else:
                                        compiled.last_mnk = mnk
                            else:
                                if len(args) == len(self._non_ce_names):
                                    rt_vals = {self._non_ce_names[i]: args[i] for i in range(len(args))}
                                else:
                                    rt_vals = {self._param_names[p]: args[p] for p in compiled.param_pos if 0 <= p < len(args)}
                                sb = _compute_kb_shape_bucket(self._param_set, rt_vals, compiled.ce_meta)
                                if tuple(sorted(sb.items())) != compiled.shape_bucket:
                                    ok = False
                        elif _fast_shape_bucket_tuple(args, compiled.m_pos, compiled.n_pos, compiled.k_pos) != compiled.shape_bucket:
                            ok = False
                    if ok:
                        if idx > 0:
                            self._fast_cache[fkey] = (compiled,) + entries[:idx] + entries[idx + 1:]
                        raw = grid(compiled.ce_meta) if callable(grid) else grid
                        if type(raw) is int:
                            gx, gy, gz = raw, 1, 1
                        elif len(raw) == 1:
                            gx, gy, gz = int(raw[0]), 1, 1
                        elif len(raw) == 2:
                            gx, gy, gz = int(raw[0]), int(raw[1]), 1
                        else:
                            gx, gy, gz = int(raw[0]), int(raw[1]), int(raw[2])
                        stream_ptr = (
                            int(_GET_RAW_STREAM(compiled.dev_idx))
                            if (_GET_RAW_STREAM is not None and compiled.dev_idx >= 0)
                            else _current_stream_ptr(None, compiled.dev_idx)
                        )
                        if compiled.zero_init_pos >= 0:
                            _zero_fill_tensor(args[compiled.zero_init_pos], compiled.target_arch, stream_ptr)
                        rt._LAST_TELEMETRY_JSON = compiled.telemetry_json
                        launch_args = args if compiled.args_in_order else tuple(args[p] for p in compiled.param_pos)
                        compiled.fast_launcher.launch_tuple(gx, gy, gz, launch_args, stream_ptr)
                        if _TRACE_ENABLED:
                            _EXECUTED_KERNELS.append(compiled)
                        return compiled

        k_kw, l_kw = self._split_kwargs(kwargs)
        compiled, runtime_vals, _ = self._get_or_compile(
            args, k_kw, l_kw, compile_device_binary=True, raw_kwargs=kwargs
        )
        gx, gy, gz = _normalize_grid(grid, compiled.ce_meta)
        stream_ptr = _current_stream_ptr(l_kw.get("stream"), compiled.dev_idx)
        zero_init_slot = int(getattr(compiled.launch_spec, "zero_init_arg", -1))
        if 0 <= zero_init_slot < len(compiled.param_packers):
            zt = runtime_vals[compiled.param_packers[zero_init_slot][0]]
            if isinstance(zt, torch.Tensor):
                _zero_fill_tensor(zt, compiled.target_arch, stream_ptr)
        rt.set_last_telemetry(compiled.telemetry_json)
        if compiled.fast_launcher is not None:
            raw_vals = tuple(runtime_vals[pname] for pname, _, _, _ in compiled.param_packers)
            compiled.fast_launcher.launch_tuple(gx, gy, gz, raw_vals, stream_ptr)
        else:
            packed = []
            for pname, is_ptr, tag, conv in compiled.param_packers:
                v = runtime_vals[pname]
                packed.append(("ptr", int(v.data_ptr())) if is_ptr else (tag, conv(v)))
            rt.launch_kernel(compiled.kernel_id, (gx, gy, gz), compiled.block_dims, compiled.dynamic_lds_bytes, stream_ptr, packed)
        if l_kw.get("sync", False):
            rt.synchronize(stream_ptr)
        if _TRACE_ENABLED:
            _EXECUTED_KERNELS.append(compiled)
        return compiled


def jit(
    fn: Callable[..., Any] | None = None,
    *,
    fast_math: bool = True,
    hints: Sequence[Any] = (),
    verify_ir: bool = True,
    target: str | None = None,
):
    def _wrap(f: Callable[..., Any]) -> JITFunction:
        return JITFunction(f, fast_math=fast_math, hints=hints, verify_ir=verify_ir, target=target)

    return _wrap(fn) if fn is not None else _wrap
