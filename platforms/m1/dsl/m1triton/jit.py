"""`@m1triton.jit` decorator, specialization cache, MLIR lowering, and Metal UMA dispatch."""

from __future__ import annotations

import ast
import fcntl
import hashlib
import inspect
import json
import os
import struct
import sys
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from m1triton import language as tl
from m1triton import runtime as rt
from m1triton import tlx
from m1triton.mlir_ast_lowering import ParamSpec, lower_function_to_mlir, parse_kernel_ast

_INT32_MIN = -(1 << 31)
_INT32_MAX = (1 << 31) - 1

_LAUNCH_ONLY_KWARGS = frozenset(
    {
        "num_warps",
        "num_stages",
        "num_ctas",
        "fast_math",
        "dump_ir",
        "dump_msl",
        "verify_ir",
        "strict_occupancy",
        "wait",
        "sync_mps",
    }
)

_SPECIALIZED_HEAD_DIMS = frozenset({64, 128})
_SPECIALIZED_MUL_INT_VALS = frozenset({0, 1})
_TLX_HEAD_DIM_POS_CACHE: dict[str, int | None] = {}


def _resolve_tlx_head_dim_pos(attr_name: str) -> int | None:
    if attr_name in _TLX_HEAD_DIM_POS_CACHE:
        return _TLX_HEAD_DIM_POS_CACHE[attr_name]
    fn_obj = getattr(tlx, attr_name, None)
    pos: int | None = None
    if callable(fn_obj):
        try:
            params = list(inspect.signature(fn_obj).parameters.values())
            for idx, p in enumerate(params):
                if p.name.lower() in ("d", "head_dim") and p.kind in (
                    inspect.Parameter.POSITIONAL_ONLY,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                ):
                    pos = idx
                    break
        except (TypeError, ValueError):
            pos = None
    _TLX_HEAD_DIM_POS_CACHE[attr_name] = pos
    return pos


def _extract_head_dim_param_names(func_def: ast.FunctionDef, param_names: frozenset[str]) -> frozenset[str]:
    found: set[str] = set()
    for node in ast.walk(func_def):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        pos_idx = _resolve_tlx_head_dim_pos(node.func.attr)
        if pos_idx is None:
            continue
        d_arg: ast.AST | None = None
        if len(node.args) > pos_idx:
            d_arg = node.args[pos_idx]
        else:
            for kw in node.keywords:
                if kw.arg and kw.arg.lower() in ("d", "head_dim"):
                    d_arg = kw.value
                    break
        if isinstance(d_arg, ast.Name) and d_arg.id in param_names:
            found.add(d_arg.id)
    return frozenset(found)


def _extract_mul_param_names(
    func_def: ast.FunctionDef,
    param_names: frozenset[str],
    ce_param_names: frozenset[str],
) -> frozenset[str]:
    reassigned: set[str] = set()
    for node in ast.walk(func_def):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            reassigned.add(node.id)
    eligible = param_names - ce_param_names - reassigned
    if not eligible:
        return frozenset()
    found: set[str] = set()
    for node in ast.walk(func_def):
        if not isinstance(node, ast.BinOp) or not isinstance(node.op, ast.Mult):
            continue
        for operand in (node.left, node.right):
            if isinstance(operand, ast.UnaryOp) and isinstance(operand.op, ast.USub):
                operand = operand.operand
            if isinstance(operand, ast.Name) and operand.id in eligible:
                found.add(operand.id)
    return frozenset(found)


_EMPTY = object()
_TRUTHY_ENV = frozenset({"1", "true", "yes", "on"})
_FAST_CE_TYPES = (bool, int, float, str, type(None), tl.dtype)
_TELEMETRY_LOGGED_KEYS: set[tuple[str, str, str, tuple[Any, ...]]] = set()
_TILE_DISABLE_ENV_VARS = (
    "TENON_M1_TILE_DISABLE_REG_ACC",
    "TENON_M1_TILE_DISABLE_HW_TRANS",
    "TENON_M1_TILE_DISABLE_VEC4_STAGE",
    "TENON_M1_TILE_DISABLE_SIMD_REDUCE",
    "TENON_M1_TILE_DISABLE_SPLIT_K",
    "TENON_M1_TILE_DISABLE_DOUBLE_BUF",
    "TENON_M1_TILE_DISABLE_ATTN_LIFT",
)
_B_TELEM_LOG = b"TENON_PASS_TELEMETRY_LOG"
_B_TELEM_TAG = b"TENON_TELEMETRY_TASK_TAG"
_B_PASS_OVERRIDES = b"TENON_M1_PASS_OVERRIDES"
_B_FORCE_PRECISE = b"TENON_FORCE_PRECISE_MATH"
_B_TILE_DISABLE_VARS = tuple(name.encode("ascii") for name in _TILE_DISABLE_ENV_VARS)
_OS_ENVIRON_REF = os.environ
_OS_ENVIRON_DATA: dict[bytes, bytes] | None = (
    os.environ._data if isinstance(getattr(os.environ, "_data", None), dict) else None
)
_WATCHED_ENV_BYTES = frozenset(
    (
        _B_TELEM_LOG,
        _B_TELEM_TAG,
        _B_PASS_OVERRIDES,
        _B_FORCE_PRECISE,
        *_B_TILE_DISABLE_VARS,
    )
)
_ENV_KEYS_ISDISJOINT = _OS_ENVIRON_DATA.keys().isdisjoint if _OS_ENVIRON_DATA is not None else None


def _env_flag(name: str) -> bool:
    val = os.environ.get(name)
    return val is not None and val.strip().lower() in _TRUTHY_ENV


def _force_precise_math() -> bool:
    return _env_flag("TENON_FORCE_PRECISE_MATH")


def _tile_env_flag(name: str) -> bool:
    val = os.environ.get(name)
    return bool(val) and val[0] != "0"


def _tile_disable_env_flags() -> tuple[bool, ...]:
    return tuple(_tile_env_flag(name) for name in _TILE_DISABLE_ENV_VARS)


def _compile_env_key() -> tuple[str, tuple[bool, ...], bool]:
    return (
        os.environ.get("TENON_M1_PASS_OVERRIDES", "").strip(),
        _tile_disable_env_flags(),
        _force_precise_math(),
    )


def _fast_dispatch_env_state() -> tuple[Any, ...]:
    if os.environ is _OS_ENVIRON_REF and _OS_ENVIRON_DATA is not None:
        g = _OS_ENVIRON_DATA.get
        return (
            g(_B_TELEM_LOG),
            g(_B_TELEM_TAG),
            g(_B_PASS_OVERRIDES),
            g(_B_FORCE_PRECISE),
            g(_B_TILE_DISABLE_VARS[0]),
            g(_B_TILE_DISABLE_VARS[1]),
            g(_B_TILE_DISABLE_VARS[2]),
            g(_B_TILE_DISABLE_VARS[3]),
            g(_B_TILE_DISABLE_VARS[4]),
            g(_B_TILE_DISABLE_VARS[5]),
            g(_B_TILE_DISABLE_VARS[6]),
        )
    g = os.environ.get
    return (
        g("TENON_PASS_TELEMETRY_LOG"),
        g("TENON_TELEMETRY_TASK_TAG"),
        g("TENON_M1_PASS_OVERRIDES"),
        g("TENON_FORCE_PRECISE_MATH"),
        g(_TILE_DISABLE_ENV_VARS[0]),
        g(_TILE_DISABLE_ENV_VARS[1]),
        g(_TILE_DISABLE_ENV_VARS[2]),
        g(_TILE_DISABLE_ENV_VARS[3]),
        g(_TILE_DISABLE_ENV_VARS[4]),
        g(_TILE_DISABLE_ENV_VARS[5]),
        g(_TILE_DISABLE_ENV_VARS[6]),
    )


def _is_buffer_arg(val: Any) -> bool:
    if hasattr(val, "untyped_storage") and hasattr(val, "device") and hasattr(val, "dtype"):
        return True
    if hasattr(val, "__array_interface__") and hasattr(val, "dtype") and getattr(val, "ndim", 0) > 0:
        return True
    return False


def _is_mps_tensor(val: Any) -> bool:
    return hasattr(val, "device") and getattr(val.device, "type", None) == "mps"


def _is_ptr_idx32_safe(val: Any) -> bool:
    if hasattr(val, "untyped_storage") and hasattr(val, "device"):
        if _is_mps_tensor(val):
            if val.is_contiguous():
                return int(val.numel()) <= 0x7FFFFFFF
            elem_max = 0
            for s, st in zip(val.shape, val.stride()):
                if st < 0:
                    return False
                if s > 1:
                    elem_max += (int(s) - 1) * int(st)
            return elem_max <= 0x7FFFFFFF
        return int(val.numel()) <= 0x7FFFFFFF
    if hasattr(val, "__array_interface__"):
        return int(getattr(val, "size", 0)) <= 0x7FFFFFFF
    return False


def _is_ptr_16b_aligned(val: Any) -> bool:
    if hasattr(val, "untyped_storage") and hasattr(val, "device"):
        if _is_mps_tensor(val):
            byte_offset = int(val.storage_offset()) * int(val.element_size())
            return (byte_offset % 16) == 0
        return (int(val.data_ptr()) % 16) == 0
    if hasattr(val, "__array_interface__"):
        return (int(val.__array_interface__["data"][0]) % 16) == 0
    return False


_DTYPE_OBJ_CACHE: dict[Any, tl.dtype] = {}
_DTYPE_NAME_MAP: dict[str, tl.dtype] = {
    "float32": tl.float32,
    "float": tl.float32,
    "float16": tl.float16,
    "half": tl.float16,
    "int32": tl.int32,
    "uint32": tl.uint32,
    "int64": tl.int64,
    "bool": tl.bool_,
    "bool_": tl.bool_,
}


def _dtype_from_tensor_or_scalar_dtype(dtype_obj: Any) -> tl.dtype:
    cached = _DTYPE_OBJ_CACHE.get(dtype_obj)
    if cached is not None:
        return cached
    name = str(dtype_obj)
    if "." in name:
        name = name.split(".")[-1]
    res = _DTYPE_NAME_MAP.get(name)
    if res is None:
        raise TypeError(f"Unsupported tensor/scalar dtype for M1Triton kernel: {dtype_obj!r}")
    _DTYPE_OBJ_CACHE[dtype_obj] = res
    return res


def _scalar_divisibility(val: Any) -> int:
    if isinstance(val, int) and not isinstance(val, bool):
        return 4 if (val & 3) == 0 else 1
    return 1


def _infer_scalar_dtype(val: Any, annotation: Any = None) -> tl.dtype:
    if isinstance(annotation, tl.dtype):
        return annotation
    if isinstance(val, bool):
        return tl.bool_
    if isinstance(val, int):
        return tl.int32 if _INT32_MIN <= val <= _INT32_MAX else tl.int64
    if isinstance(val, float):
        return tl.float32
    if hasattr(val, "dtype"):
        return _dtype_from_tensor_or_scalar_dtype(val.dtype)
    raise TypeError(f"Unsupported runtime scalar argument type: {type(val)} ({val!r})")


def _freeze_constexpr(val: Any) -> Any:
    if isinstance(val, tl.constexpr):
        val = val.value
    if isinstance(val, (bool, int, float, str, bytes, type(None), tl.dtype)):
        return (type(val).__name__, val)
    if isinstance(val, (tuple, list)):
        return (type(val).__name__, tuple(_freeze_constexpr(x) for x in val))
    if isinstance(val, dict):
        return ("dict", tuple(sorted(((_freeze_constexpr(k), _freeze_constexpr(v)) for k, v in val.items()), key=repr)))
    return repr(val)


def _is_constexpr_annotation(ann: Any) -> bool:
    if ann is tl.constexpr:
        return True
    if isinstance(ann, str) and ann.strip().split(".")[-1] == "constexpr":
        return True
    return False


_SCALAR_PACK_MAP: dict[str, str] = {
    "I32": "i32",
    "INT32": "i32",
    "U32": "u32",
    "UINT32": "u32",
    "I64": "i64",
    "INT64": "i64",
    "U64": "u64",
    "F32": "f32",
    "FLOAT32": "f32",
    "F16": "f16",
    "FLOAT16": "f16",
    "BOOL": "bool",
    "BOOL_": "bool",
    "I1": "bool",
}


_SCALAR_KIND_MAP: dict[str, int] = {
    "i32": 0,
    "u32": 1,
    "i64": 2,
    "u64": 3,
    "f32": 4,
    "f16": 5,
    "bool": 6,
}


_SPACK_FLAG = 0x80000000
_SPACK_DEAD_FLAG = 0x40000000


def _resolve_scalar_pack_kind(dtype_obj: Any) -> int:
    if isinstance(dtype_obj, tl.dtype):
        key = dtype_obj.ir_enum_name.upper()
    else:
        raw_name = getattr(dtype_obj, "name", str(dtype_obj))
        key = str(raw_name).split(".")[-1].upper()
    pack_dt = _SCALAR_PACK_MAP.get(key)
    if pack_dt is None:
        raise ValueError(f"Unsupported scalar dtype for Metal launch: {dtype_obj!r}")
    return _SCALAR_KIND_MAP[pack_dt]


def _pack_spack_word(val: Any, skind: int) -> int:
    if skind in (0, 1):
        return int(val) & 0xFFFFFFFF
    if skind in (2, 3):
        return int(val) & 0xFFFFFFFFFFFFFFFF
    if skind == 4:
        return struct.unpack("<I", struct.pack("<f", float(val)))[0]
    if skind == 5:
        return struct.unpack("<H", struct.pack("<e", float(val)))[0]
    return 1 if val else 0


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
    raise ValueError(f"Grid must have 1 to 3 dimensions, got {dims!r}")


@dataclass
class CompiledKernel:
    """Cached compiled Tenon MLIR-M1 specialization artifact and Metal pipeline handle."""

    kernel_id: int
    cache_key: tuple[Any, ...]
    pre_ir: str
    post_ir: str
    msl_source: str
    launch_spec: Any
    fast_math: bool
    last_gpu_ms: float = 0.0
    slot_plan: tuple[tuple[str, int, bool, bool, int], ...] = ()
    tg_dims: tuple[int, int, int] = (1, 1, 1)
    tg_mem_bytes: int = 0
    entry_name: str = ""
    vec_width: int = 1
    telemetry_json: str = ""
    telemetry: dict[str, Any] = field(default_factory=dict)
    spack_plan: tuple[int, tuple[tuple[str, int], ...]] | None = None
    _fast_plan: Any = None
    _fast_meta_info: Any = None


class _GridLauncher:
    """Callable returned by `kernel[grid]` to specialize and launch on Metal."""

    __slots__ = ("_jit_fn", "_grid")

    def __init__(self, jit_fn: JITFunction, grid: Any) -> None:
        self._jit_fn = jit_fn
        self._grid = grid

    def __call__(self, *args: Any, **kwargs: Any) -> CompiledKernel:
        return self._jit_fn._launch(self._grid, args, kwargs)


class JITFunction:
    """Compiled Triton-compatible / Co-designed kernel backed by Tenon MLIR 18.1.8 and Metal."""

    def __init__(
        self,
        fn: Callable[..., Any],
        *,
        fast_math: bool = False,
        dump_ir: bool = False,
        dump_msl: bool = False,
        verify_ir: bool = True,
        strict_occupancy: bool = False,
        hints: Sequence[Any] = (),
    ) -> None:
        self.fn = fn
        self.__name__ = fn.__name__
        self.__doc__ = fn.__doc__
        self.__module__ = fn.__module__
        self.__qualname__ = getattr(fn, "__qualname__", fn.__name__)

        self.fast_math = bool(fast_math)
        self._dump_ir = bool(dump_ir)
        self._dump_msl = bool(dump_msl)
        self.verify_ir = bool(verify_ir)
        self.strict_occupancy = bool(strict_occupancy)
        self.hints = tuple(hints)

        self._sig = inspect.signature(fn)
        self._param_names = tuple(self._sig.parameters.keys())
        self._param_name_set = frozenset(self._param_names)
        self._param_defs = tuple(
            (
                name,
                param.default is not inspect.Parameter.empty,
                param.default,
                _is_constexpr_annotation(param.annotation),
                param.annotation,
                param.kind,
            )
            for name, param in self._sig.parameters.items()
        )
        self._simple_sig = all(
            kind == inspect.Parameter.POSITIONAL_OR_KEYWORD
            for _, _, _, _, _, kind in self._param_defs
        )
        self._param_index = {name: i for i, name in enumerate(self._param_names)}
        self._num_params = len(self._param_names)
        self._default_vals = tuple(
            def_val if has_def else _EMPTY
            for _, has_def, def_val, _, _, _ in self._param_defs
        )
        self._ce_indices = tuple(
            i for i, (_, _, _, is_ce, _, _) in enumerate(self._param_defs) if is_ce
        )
        self._ce_param_names = frozenset(self._param_names[i] for i in self._ce_indices)
        self._non_ce_count = self._num_params - len(self._ce_indices)
        self._func_def, self._source = parse_kernel_ast(fn)
        self._head_dim_params = _extract_head_dim_param_names(self._func_def, self._param_name_set)
        self._mul_int_params = _extract_mul_param_names(
            self._func_def, self._param_name_set, self._ce_param_names
        )
        self._source_hash = hashlib.sha256(self._source.encode("utf-8")).hexdigest()
        self._fn_id = f"{self.__module__}.{self.__qualname__}@{id(fn)}"
        self._cache: dict[tuple[Any, ...], CompiledKernel] = {}
        self._fast_cache: dict[tuple[Any, ...], list[tuple[CompiledKernel, Any, dict[str, Any]]]] = {}
        self._spack_fast_cache: dict[tuple[Any, ...], list[tuple[CompiledKernel, Any, dict[str, Any]]]] = {}
        self._c_dispatcher: Any = None
        self._c_factory: Any = None
        self._c_dispatcher_env_key: tuple[tuple[str, tuple[bool, ...], bool], str] | None = None
        self._c_dispatch_env_state: tuple[Any, ...] | None = None
        self._c_dispatch_clean: bool = False

    @property
    def dump_ir(self) -> bool:
        return self._dump_ir

    @dump_ir.setter
    def dump_ir(self, value: bool) -> None:
        self._dump_ir = bool(value)
        if self._c_dispatcher is not None:
            self._c_dispatcher.set_dump_flags(self._dump_ir, self._dump_msl)

    @property
    def dump_msl(self) -> bool:
        return self._dump_msl

    @dump_msl.setter
    def dump_msl(self, value: bool) -> None:
        self._dump_msl = bool(value)
        if self._c_dispatcher is not None:
            self._c_dispatcher.set_dump_flags(self._dump_ir, self._dump_msl)

    @property
    def cache_size(self) -> int:
        return len(self._cache)

    def clear_cache(self) -> None:
        self._cache.clear()
        self._fast_cache.clear()
        self._spack_fast_cache.clear()
        if self._c_dispatcher is not None:
            self._c_dispatcher.clear()
        self._c_dispatcher = None
        self._c_factory = None
        self._c_dispatcher_env_key = None
        self._c_dispatch_env_state = None
        self._c_dispatch_clean = False

    def __getitem__(self, grid: Any) -> Any:
        factory = self._c_factory
        if factory is not None:
            if self._c_dispatch_clean and _ENV_KEYS_ISDISJOINT is not None and os.environ is _OS_ENVIRON_REF:
                if _ENV_KEYS_ISDISJOINT(_WATCHED_ENV_BYTES):
                    return factory(self, grid)
            elif self._c_dispatch_env_state == _fast_dispatch_env_state():
                return factory(self, grid)
        return _GridLauncher(self, grid)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError(
            f"M1Triton kernel '{self.__name__}' must be launched with grid syntax: `{self.__name__}[grid](*args)`."
        )

    def _split_launch_kwargs(self, kwargs: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        kernel_kwargs: dict[str, Any] = {}
        launch_opts: dict[str, Any] = {}
        for k, v in kwargs.items():
            if k in _LAUNCH_ONLY_KWARGS and k not in self._param_name_set:
                launch_opts[k] = v
            else:
                kernel_kwargs[k] = v
        return kernel_kwargs, launch_opts

    def _bind_fast(self, args: Sequence[Any], kernel_kwargs: dict[str, Any]) -> list[Any]:
        if self._simple_sig and len(args) <= self._num_params:
            vals: list[Any] = [inspect.Parameter.empty] * self._num_params
            for i, v in enumerate(args):
                vals[i] = v
            ok = True
            for k, v in kernel_kwargs.items():
                idx = self._param_index.get(k)
                if idx is None or vals[idx] is not inspect.Parameter.empty:
                    ok = False
                    break
                vals[idx] = v
            if ok:
                for i, (_, has_def, def_val, _, _, _) in enumerate(self._param_defs):
                    if vals[i] is inspect.Parameter.empty:
                        if has_def:
                            vals[i] = def_val
                        else:
                            ok = False
                            break
            if ok:
                return vals
        bound = self._sig.bind(*args, **kernel_kwargs)
        bound.apply_defaults()
        return [bound.arguments[name] for name in self._param_names]

    def _prepare_specialization(
        self,
        args: Sequence[Any],
        kernel_kwargs: dict[str, Any],
        launch_opts: dict[str, Any],
        *,
        build_specs: bool = True,
    ) -> tuple[
        tuple[Any, ...],
        list[ParamSpec] | None,
        dict[str, Any],
        dict[str, Any],
        bool,
        int | None,
        int | None,
    ]:
        bound_vals = self._bind_fast(args, kernel_kwargs)

        param_specs: list[ParamSpec] | None = [] if build_specs else None
        constexpr_map: dict[str, Any] = {}
        runtime_by_name: dict[str, Any] = {}
        constexpr_key_parts: list[Any] = []
        arg_dtypes: list[Any] = []
        ptr_aligned_flags: list[bool] = []
        ptr_idx32_flags: list[bool] = []
        scalar_div4_flags: list[bool] = []
        scalar_const_spec: list[tuple[str, int]] = []
        scalar_eq_spec: list[tuple[str, int]] = []
        has_neg_int_scalar = any(
            not (is_ce_ann or isinstance(val, tl.constexpr))
            and not _is_buffer_arg(val)
            and isinstance(val, int)
            and not isinstance(val, bool)
            and val < 0
            for val, (_, _, _, is_ce_ann, _, _) in zip(bound_vals, self._param_defs)
        )

        for val, (name, _, _, is_ce_ann, ann, _) in zip(bound_vals, self._param_defs):
            if is_ce_ann or isinstance(val, tl.constexpr):
                cval = val.value if isinstance(val, tl.constexpr) else val
                constexpr_map[name] = cval
                constexpr_key_parts.append((name, _freeze_constexpr(cval)))
                if param_specs is not None:
                    param_specs.append(ParamSpec(name=name, is_constexpr=True, constexpr_val=cval))
            elif _is_buffer_arg(val):
                dt = _dtype_from_tensor_or_scalar_dtype(val.dtype)
                aligned = _is_ptr_16b_aligned(val)
                idx32 = (not has_neg_int_scalar) and _is_ptr_idx32_safe(val)
                ptr_aligned_flags.append(aligned)
                ptr_idx32_flags.append(idx32)
                arg_dtypes.append((True, dt.name))
                runtime_by_name[name] = val
                if param_specs is not None:
                    param_specs.append(
                        ParamSpec(
                            name=name,
                            is_constexpr=False,
                            is_pointer=True,
                            dtype=dt,
                            divisibility=16 if aligned else 1,
                            idx32=idx32,
                        )
                    )
            else:
                dt = _infer_scalar_dtype(val, ann)
                div = _scalar_divisibility(val)
                scalar_div4_flags.append(div >= 4)
                const_val: int | None = None
                eq_val: int | None = None
                if (
                    name in self._head_dim_params
                    and isinstance(val, int)
                    and not isinstance(val, bool)
                    and int(val) in _SPECIALIZED_HEAD_DIMS
                ):
                    const_val = int(val)
                    scalar_const_spec.append((name, const_val))
                elif (
                    name in self._mul_int_params
                    and isinstance(val, int)
                    and not isinstance(val, bool)
                    and int(val) in _SPECIALIZED_MUL_INT_VALS
                ):
                    eq_val = int(val)
                    scalar_eq_spec.append((name, eq_val))
                arg_dtypes.append((False, dt.name))
                runtime_by_name[name] = val
                if param_specs is not None:
                    param_specs.append(
                        ParamSpec(
                            name=name,
                            is_constexpr=False,
                            is_pointer=False,
                            dtype=dt,
                            divisibility=div,
                            const_val=const_val,
                            eq_val=eq_val,
                        )
                    )

        force_precise = _force_precise_math()
        effective_fast_math = False if force_precise else bool(launch_opts.get("fast_math", self.fast_math))
        num_warps = int(launch_opts["num_warps"]) if "num_warps" in launch_opts else None
        num_stages = int(launch_opts["num_stages"]) if "num_stages" in launch_opts else None
        if num_warps is not None:
            constexpr_map.setdefault("num_warps", num_warps)
        if num_stages is not None:
            constexpr_map.setdefault("num_stages", num_stages)

        pass_overrides = os.environ.get("TENON_M1_PASS_OVERRIDES", "").strip()
        tile_disable_flags = _tile_disable_env_flags()
        cache_key = (
            self._fn_id,
            self._source_hash,
            tuple(constexpr_key_parts),
            tuple(arg_dtypes),
            tuple(ptr_aligned_flags),
            tuple(ptr_idx32_flags),
            tuple(scalar_div4_flags),
            tuple(scalar_const_spec),
            effective_fast_math,
            num_warps,
            num_stages,
            pass_overrides,
            tuple(scalar_eq_spec),
            tile_disable_flags,
            force_precise,
        )
        return (
            cache_key,
            param_specs,
            runtime_by_name,
            constexpr_map,
            effective_fast_math,
            num_warps,
            num_stages,
        )

    def _maybe_log_telemetry(self, compiled: CompiledKernel) -> None:
        telem_log_path = os.environ.get("TENON_PASS_TELEMETRY_LOG", "").strip()
        if not telem_log_path or not compiled.telemetry:
            return
        task_tag = os.environ.get("TENON_TELEMETRY_TASK_TAG", "")
        dedup_key = (telem_log_path, task_tag, self.__qualname__, compiled.cache_key)
        if dedup_key in _TELEMETRY_LOGGED_KEYS:
            return
        _TELEMETRY_LOGGED_KEYS.add(dedup_key)
        rec = {
            "event": "compile",
            "pid": os.getpid(),
            "task_tag": task_tag,
            "kernel_fn": f"{self.__module__}.{self.__qualname__}",
            "pass_overrides": os.environ.get("TENON_M1_PASS_OVERRIDES", "").strip(),
            "force_precise_math": _force_precise_math(),
            "tile_disable_flags": [
                name for name, on in zip(_TILE_DISABLE_ENV_VARS, _tile_disable_env_flags()) if on
            ],
            "telemetry": compiled.telemetry,
        }
        try:
            with open(telem_log_path, "a", encoding="utf-8") as fp:
                fcntl.flock(fp.fileno(), fcntl.LOCK_EX)
                fp.write(json.dumps(rec, separators=(",", ":")) + "\n")
                fp.flush()
                fcntl.flock(fp.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass

    def _compile_specialized(
        self,
        cache_key: tuple[Any, ...],
        param_specs: Sequence[ParamSpec],
        effective_fast_math: bool,
        *,
        dump_ir: bool,
        dump_msl: bool,
        verify_ir: bool,
        compile_metal: bool = True,
        num_warps: int | None = None,
        num_stages: int | None = None,
    ) -> CompiledKernel:
        cached = self._cache.get(cache_key)
        if cached is not None and (not compile_metal or cached.kernel_id != 0):
            if dump_ir:
                sys.stderr.write(
                    f"=== M1Triton Pre-Pass MLIR (cached) ===\n{cached.pre_ir}\n"
                    f"=== M1Triton Post-Pass MLIR (cached) ===\n{cached.post_ir}\n"
                )
            if dump_msl:
                sys.stderr.write(
                    f"=== M1Triton Generated MSL (cached: {cached.launch_spec.entry_name}) ===\n"
                    f"{cached.msl_source}\n"
                )
            return cached

        force_precise = _force_precise_math()
        if force_precise:
            effective_fast_math = False
        mlir_text = lower_function_to_mlir(
            self.fn,
            param_specs,
            func_def=self._func_def,
            kernel_name=self.__name__,
            fast_math=effective_fast_math,
            hints=self.hints,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        pass_overrides = os.environ.get("TENON_M1_PASS_OVERRIDES", "").strip()
        compiled_msl = rt._require_C().compile_mlir_to_msl(
            mlir_text,
            verify_ir=verify_ir,
            dump_ir=dump_ir,
            dump_msl=dump_msl,
            fast_math=effective_fast_math,
            pass_overrides=pass_overrides,
        )
        if not compiled_msl.ok:
            raise RuntimeError(f"MLIR-to-Metal compilation failed for kernel '{self.__name__}': {compiled_msl.error}")

        pre_ir = compiled_msl.pre_ir or mlir_text
        post_ir = compiled_msl.post_ir
        telemetry_json = str(getattr(compiled_msl, "telemetry_json", "") or "")
        telemetry_dict: dict[str, Any] = {}
        if telemetry_json:
            try:
                telemetry_dict = json.loads(telemetry_json)
            except Exception:
                telemetry_dict = {}
        use_fast_math = False if force_precise else bool(effective_fast_math or compiled_msl.launch_spec.fast_math)
        if telemetry_dict:
            if force_precise and isinstance(telemetry_dict.get("launch_spec"), dict):
                telemetry_dict["launch_spec"]["fast_math"] = False
            active_tile_disables = [
                name for name, on in zip(_TILE_DISABLE_ENV_VARS, _tile_disable_env_flags()) if on
            ]
            ablation_meta: dict[str, Any] = {}
            if force_precise:
                ablation_meta["force_precise_math"] = True
            if active_tile_disables:
                ablation_meta["tile_disable_flags"] = active_tile_disables
            if ablation_meta:
                telemetry_dict["ablation_env"] = ablation_meta
        kernel_id = 0
        if compile_metal:
            key_digest = hashlib.sha256(
                f"{cache_key!r}\n{int(use_fast_math)}\n{compiled_msl.msl_source}".encode("utf-8")
            ).hexdigest()
            rt_key = f"{compiled_msl.launch_spec.entry_name}_{key_digest[:24]}"
            kernel_id = rt.compile_kernel(
                compiled_msl.msl_source,
                compiled_msl.launch_spec.entry_name,
                cache_key=rt_key,
                fast_math=use_fast_math,
            )

        spec = compiled_msl.launch_spec
        slot_plan = tuple(
            (
                str(slot.name),
                int(slot.buffer_index),
                bool(slot.is_pointer),
                bool(slot.writable),
                -1 if slot.is_pointer else _resolve_scalar_pack_kind(slot.dtype),
            )
            for slot in spec.param_slots
        )
        spack_plan: tuple[int, tuple[tuple[str, int], ...]] | None = None
        packed_entries = [
            (buf_idx & 0xFFFF, slot_name, skind)
            for slot_name, buf_idx, is_ptr, _, skind in slot_plan
            if not is_ptr and (buf_idx & _SPACK_FLAG) != 0 and (buf_idx & _SPACK_DEAD_FLAG) == 0
        ]
        if packed_entries:
            packed_entries.sort(key=lambda item: item[0])
            first_buf = next(
                buf_idx
                for _, buf_idx, is_ptr, _, _ in slot_plan
                if not is_ptr and (buf_idx & _SPACK_FLAG) != 0 and (buf_idx & _SPACK_DEAD_FLAG) == 0
            )
            spack_buf_idx = (first_buf >> 16) & 0x3FFF
            spack_plan = (spack_buf_idx, tuple((sname, sk) for _, sname, sk in packed_entries))
        compiled = CompiledKernel(
            kernel_id=kernel_id,
            cache_key=cache_key,
            pre_ir=pre_ir,
            post_ir=post_ir,
            msl_source=compiled_msl.msl_source,
            launch_spec=spec,
            fast_math=use_fast_math,
            slot_plan=slot_plan,
            tg_dims=(int(spec.tg_x), int(spec.tg_y), int(spec.tg_z)),
            tg_mem_bytes=int(spec.threadgroup_mem_bytes),
            entry_name=str(spec.entry_name),
            vec_width=int(spec.vec_width),
            telemetry_json=telemetry_json,
            telemetry=telemetry_dict,
            spack_plan=spack_plan,
        )
        if compile_metal:
            self._cache[cache_key] = compiled
        self._maybe_log_telemetry(compiled)
        return compiled

    def compile(self, *args: Any, **kwargs: Any) -> CompiledKernel:
        """Lower to MLIR, optimize, translate to MSL, and compile a Metal pipeline without launching."""
        kernel_kwargs, launch_opts = self._split_launch_kwargs(kwargs)
        cache_key, param_specs, _, _, fast_math, num_warps, num_stages = self._prepare_specialization(
            args, kernel_kwargs, launch_opts
        )
        assert param_specs is not None
        dump_ir = bool(launch_opts.get("dump_ir", self.dump_ir or _env_flag("M1TRITON_DUMP_IR")))
        dump_msl = bool(launch_opts.get("dump_msl", self.dump_msl or _env_flag("M1TRITON_DUMP_MSL")))
        verify_ir = bool(launch_opts.get("verify_ir", self.verify_ir))
        return self._compile_specialized(
            cache_key,
            param_specs,
            fast_math,
            dump_ir=dump_ir,
            dump_msl=dump_msl,
            verify_ir=verify_ir,
            compile_metal=True,
            num_warps=num_warps,
            num_stages=num_stages,
        )

    def _compile_for_inspect(self, args: Sequence[Any], kwargs: dict[str, Any]) -> CompiledKernel:
        kernel_kwargs, launch_opts = self._split_launch_kwargs(kwargs)
        cache_key, param_specs, _, _, fast_math, num_warps, num_stages = self._prepare_specialization(
            args, kernel_kwargs, launch_opts
        )
        assert param_specs is not None
        verify_ir = bool(launch_opts.get("verify_ir", self.verify_ir))
        return self._compile_specialized(
            cache_key,
            param_specs,
            fast_math,
            dump_ir=False,
            dump_msl=False,
            verify_ir=verify_ir,
            compile_metal=False,
            num_warps=num_warps,
            num_stages=num_stages,
        )

    def inspect_mlir(self, *args: Any, **kwargs: Any) -> str:
        """Return frontend-emitted MLIR 18.1.8 textual IR for the specialization matching `*args, **kwargs`."""
        kernel_kwargs, launch_opts = self._split_launch_kwargs(kwargs)
        _, param_specs, _, _, fast_math, num_warps, num_stages = self._prepare_specialization(
            args, kernel_kwargs, launch_opts
        )
        assert param_specs is not None
        return lower_function_to_mlir(
            self.fn,
            param_specs,
            func_def=self._func_def,
            kernel_name=self.__name__,
            fast_math=fast_math,
            hints=self.hints,
            num_warps=num_warps,
            num_stages=num_stages,
        )

    def inspect_telemetry(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        """Return structured PassTelemetry v1 dict for the specialization matching `*args, **kwargs`."""
        return dict(self._compile_for_inspect(args, kwargs).telemetry)

    def inspect_ir(self, *args: Any, **kwargs: Any) -> tuple[str, str]:
        """Return `(pre_pass_mlir, post_pass_mlir)` for the specialization matching `*args, **kwargs`."""
        compiled = self._compile_for_inspect(args, kwargs)
        return compiled.pre_ir, compiled.post_ir

    def inspect_msl(self, *args: Any, **kwargs: Any) -> str:
        """Return generated MSL source for the specialization matching `*args, **kwargs`."""
        return self._compile_for_inspect(args, kwargs).msl_source

    def _register_spack_fast_entry(
        self,
        compiled: CompiledKernel,
        bound_vals: Sequence[Any],
        cache_key: tuple[Any, ...],
        constexpr_map: dict[str, Any],
        fast_key: tuple[Any, ...],
    ) -> None:
        torch_mod = sys.modules.get("torch")
        if torch_mod is None or not hasattr(torch_mod, "Tensor"):
            return
        tensor_type = torch_mod.Tensor

        ptr_aligned_flags = cache_key[4]
        ptr_idx32_flags = cache_key[5]
        scalar_div4_flags = cache_key[6]
        scalar_const_map = dict(cache_key[7])
        scalar_eq_map = dict(cache_key[12])

        ptr_flags_by_idx: dict[int, tuple[bool, bool]] = {}
        scalar_div4_by_idx: dict[int, bool] = {}
        p_i = 0
        s_i = 0
        for i, (val, (_, _, _, is_ce_ann, _, _)) in enumerate(zip(bound_vals, self._param_defs)):
            if is_ce_ann or isinstance(val, tl.constexpr):
                continue
            if _is_buffer_arg(val):
                ptr_flags_by_idx[i] = (bool(ptr_aligned_flags[p_i]), bool(ptr_idx32_flags[p_i]))
                p_i += 1
            else:
                scalar_div4_by_idx[i] = bool(scalar_div4_flags[s_i])
                s_i += 1

        buf_specs: list[tuple[int, int, bool, Any, bool, bool]] = []
        scalar_checks: list[tuple[int, int, bool, bool, int | None, frozenset[int] | None]] = []
        for slot_name, buf_idx, is_ptr, writable, skind in compiled.slot_plan:
            param_idx = self._param_index.get(slot_name)
            if param_idx is None:
                return
            val = bound_vals[param_idx]
            if is_ptr:
                if type(val) is not tensor_type:
                    return
                aligned_flag, idx32_flag = ptr_flags_by_idx[param_idx]
                buf_specs.append((param_idx, buf_idx, writable, val.dtype, aligned_flag, idx32_flag))
            else:
                if skind not in (0, 2, 4, 6):
                    return
                ann = self._param_defs[param_idx][4]
                explicit_ann = isinstance(ann, tl.dtype)
                div4_flag = scalar_div4_by_idx[param_idx]
                exact_val: int | None = None
                forbid_vals: frozenset[int] | None = None
                if slot_name in scalar_const_map:
                    exact_val = int(scalar_const_map[slot_name])
                elif slot_name in scalar_eq_map:
                    exact_val = int(scalar_eq_map[slot_name])
                else:
                    forbid: set[int] = set()
                    if slot_name in self._head_dim_params:
                        forbid.update(_SPECIALIZED_HEAD_DIMS)
                    if slot_name in self._mul_int_params:
                        forbid.update(_SPECIALIZED_MUL_INT_VALS)
                    if forbid:
                        forbid_vals = frozenset(forbid)
                scalar_checks.append((param_idx, skind, explicit_ann, div4_flag, exact_val, forbid_vals))

        spack_buf_idx = -1
        spack_pack_items: tuple[tuple[int, int], ...] = ()
        spack_struct: struct.Struct | None = None
        if compiled.spack_plan is not None:
            spack_buf_idx, spack_items = compiled.spack_plan
            pack_list: list[tuple[int, int]] = []
            for sname, sk in spack_items:
                pidx = self._param_index.get(sname)
                if pidx is None:
                    return
                pack_list.append((pidx, sk))
            spack_pack_items = tuple(pack_list)
            spack_struct = struct.Struct(f"<{len(spack_pack_items)}Q")

        plan = (
            tensor_type,
            tuple(buf_specs),
            tuple(scalar_checks),
            spack_buf_idx,
            spack_pack_items,
            spack_struct,
        )
        meta_copy = dict(constexpr_map)
        entries = self._spack_fast_cache.get(fast_key)
        if entries is None:
            self._spack_fast_cache[fast_key] = [(compiled, plan, meta_copy)]
        else:
            for existing, _, _ in entries:
                if existing.cache_key == compiled.cache_key:
                    break
            else:
                entries.insert(0, (compiled, plan, meta_copy))

    def _try_launch_spack_plan(
        self,
        compiled: CompiledKernel,
        plan: tuple[Any, ...],
        bound: Sequence[Any],
        grid_3d: tuple[int, int, int],
        wait: bool,
        sync_mps: bool,
    ) -> float | None:
        tensor_type, buf_specs, scalar_checks, spack_buf_idx, spack_pack_items, spack_struct = plan
        has_neg_int = False
        for pidx, skind, explicit_ann, div4_flag, exact_val, forbid_vals in scalar_checks:
            val = bound[pidx]
            if skind == 0:
                if type(val) is not int or not (_INT32_MIN <= val <= _INT32_MAX):
                    return None
                if val < 0:
                    has_neg_int = True
                if ((val & 3) == 0) != div4_flag:
                    return None
                if exact_val is not None:
                    if val != exact_val:
                        return None
                elif forbid_vals is not None and val in forbid_vals:
                    return None
            elif skind == 2:
                if type(val) is not int:
                    return None
                if not explicit_ann and (_INT32_MIN <= val <= _INT32_MAX):
                    return None
                if val < 0:
                    has_neg_int = True
                if ((val & 3) == 0) != div4_flag:
                    return None
                if exact_val is not None:
                    if val != exact_val:
                        return None
                elif forbid_vals is not None and val in forbid_vals:
                    return None
            elif skind == 4:
                if type(val) is not float:
                    return None
            elif skind == 6:
                if type(val) is not bool:
                    return None
            else:
                return None

        buffers: list[tuple[int, int, int, int, bool, bool]] = []
        has_mps_buffer = False
        for pidx, buf_idx, writable, exp_dtype, aligned_flag, idx32_flag in buf_specs:
            val = bound[pidx]
            if type(val) is not tensor_type or val.dtype is not exp_dtype:
                return None
            if _is_ptr_16b_aligned(val) != aligned_flag:
                return None
            if ((not has_neg_int) and _is_ptr_idx32_safe(val)) != idx32_flag:
                return None
            bt = rt.make_buffer_tuple(val, buf_idx, writable=writable)
            if bt[4]:
                has_mps_buffer = True
            buffers.append(bt)

        scalars: list[tuple[int, int, Any]] = []
        if spack_struct is not None:
            words = [_pack_spack_word(bound[pidx], sk) for pidx, sk in spack_pack_items]
            scalars.append((spack_buf_idx, 5, spack_struct.pack(*words)))

        if sync_mps and has_mps_buffer and not rt.in_graph_capture():
            rt._sync_torch_mps()

        return rt.launch_kernel_packed(
            compiled.kernel_id,
            buffers,
            scalars,
            grid=grid_3d,
            threads_per_threadgroup=compiled.tg_dims,
            threadgroup_mem_bytes=compiled.tg_mem_bytes,
            wait=wait,
        )

    def _maybe_register_fast_entry(
        self,
        compiled: CompiledKernel,
        args: Sequence[Any],
        kernel_kwargs: dict[str, Any],
        cache_key: tuple[Any, ...],
        constexpr_map: dict[str, Any],
        fast_math: bool,
        num_warps: int | None,
        num_stages: int | None,
        *,
        dispatch_fast_math: bool | None = None,
    ) -> None:
        if not self._simple_sig or compiled.kernel_id == 0:
            return
        if len(compiled.slot_plan) != self._non_ce_count:
            return
        if os.environ.get("TENON_TELEMETRY_TASK_TAG"):
            return

        bound_vals = self._bind_fast(args, kernel_kwargs)
        force_precise = _force_precise_math()
        env_key = _compile_env_key()
        telem_log = os.environ.get("TENON_PASS_TELEMETRY_LOG", "").strip()
        key_parts: list[Any] = [fast_math, num_warps, num_stages, env_key, telem_log]
        ce_pairs_list: list[tuple[int, Any]] = []
        ce_idx_set = set(self._ce_indices)
        for ci in self._ce_indices:
            cv = bound_vals[ci]
            ct = type(cv)
            if ct not in _FAST_CE_TYPES:
                return
            key_parts.append(ct)
            key_parts.append(cv)
            ce_pairs_list.append((ci, cv))
        for i, val in enumerate(bound_vals):
            if i not in ce_idx_set and isinstance(val, tl.constexpr):
                return

        fast_key = tuple(key_parts)
        has_dead_scalar = any(
            (not is_ptr) and (buf_idx & _SPACK_DEAD_FLAG) != 0
            for _, buf_idx, is_ptr, _, _ in compiled.slot_plan
        )
        if compiled.spack_plan is not None or has_dead_scalar:
            self._register_spack_fast_entry(compiled, bound_vals, cache_key, constexpr_map, fast_key)
            return

        c_mod = rt._require_C()
        fast_plan_cls = getattr(c_mod, "FastLaunchPlan", None)
        if fast_plan_cls is None:
            return

        buf_arg_positions: tuple[int, ...]
        fast_plan = compiled._fast_plan
        if fast_plan is None:
            torch_mod = sys.modules.get("torch")
            if torch_mod is None or not hasattr(torch_mod, "Tensor"):
                return
            tensor_type = torch_mod.Tensor
            mps_mod = getattr(torch_mod, "mps", None)
            sync_mps_fn = getattr(mps_mod, "synchronize", None) if mps_mod is not None else None

            ptr_aligned_flags = cache_key[4]
            ptr_idx32_flags = cache_key[5]
            scalar_div4_flags = cache_key[6]
            scalar_const_map = dict(cache_key[7])
            scalar_eq_map = dict(cache_key[12])

            ptr_flags_by_idx: dict[int, tuple[bool, bool]] = {}
            scalar_div4_by_idx: dict[int, bool] = {}
            p_i = 0
            s_i = 0
            for i, (val, (_, _, _, is_ce_ann, _, _)) in enumerate(zip(bound_vals, self._param_defs)):
                if is_ce_ann or isinstance(val, tl.constexpr):
                    continue
                if _is_buffer_arg(val):
                    ptr_flags_by_idx[i] = (bool(ptr_aligned_flags[p_i]), bool(ptr_idx32_flags[p_i]))
                    p_i += 1
                else:
                    scalar_div4_by_idx[i] = bool(scalar_div4_flags[s_i])
                    s_i += 1

            buf_specs: list[tuple[Any, ...]] = []
            scalar_specs: list[tuple[Any, ...]] = []
            for slot_name, buf_idx, is_ptr, writable, skind in compiled.slot_plan:
                param_idx = self._param_index.get(slot_name)
                if param_idx is None:
                    return
                val = bound_vals[param_idx]
                if is_ptr:
                    if type(val) is not tensor_type:
                        return
                    aligned_flag, idx32_flag = ptr_flags_by_idx[param_idx]
                    buf_specs.append(
                        (
                            param_idx,
                            buf_idx,
                            writable,
                            int(val.element_size()),
                            val.dtype,
                            aligned_flag,
                            idx32_flag,
                        )
                    )
                else:
                    if skind not in (0, 2, 4, 6):
                        return
                    ann = self._param_defs[param_idx][4]
                    explicit_ann = isinstance(ann, tl.dtype)
                    check_div4 = skind in (0, 2)
                    div4_flag = scalar_div4_by_idx[param_idx]
                    is_eq_spec = slot_name in scalar_eq_map
                    is_head_dim = (slot_name in self._head_dim_params) or is_eq_spec
                    has_const = (slot_name in scalar_const_map) or is_eq_spec
                    if slot_name in scalar_const_map:
                        cval = int(scalar_const_map[slot_name])
                    elif is_eq_spec:
                        cval = int(scalar_eq_map[slot_name])
                    else:
                        cval = 0
                    scalar_specs.append(
                        (
                            param_idx,
                            buf_idx,
                            skind,
                            explicit_ann,
                            check_div4,
                            div4_flag,
                            is_head_dim,
                            has_const,
                            cval,
                        )
                    )

            tg_x, tg_y, tg_z = compiled.tg_dims
            fast_plan = fast_plan_cls(
                compiled.kernel_id,
                tg_x,
                tg_y,
                tg_z,
                compiled.tg_mem_bytes,
                buf_specs,
                scalar_specs,
                tensor_type,
                sync_mps_fn,
            )
            compiled._fast_plan = fast_plan
            buf_arg_positions = tuple(b[0] for b in buf_specs)
        else:
            existing_info = compiled._fast_meta_info
            if existing_info is not None:
                buf_arg_positions = existing_info[5]
            else:
                buf_arg_positions = tuple(
                    self._param_index[slot_name]
                    for slot_name, _, is_ptr, _, _ in compiled.slot_plan
                    if is_ptr and slot_name in self._param_index
                )

        ce_pairs = tuple(ce_pairs_list)
        meta_copy = dict(constexpr_map)
        c_disp_default_fm = False if force_precise else self.fast_math
        c_disp_expected_fm = fast_math if dispatch_fast_math is None else dispatch_fast_math
        compiled._fast_meta_info = (ce_pairs, meta_copy, c_disp_expected_fm, num_warps, num_stages, buf_arg_positions)

        entries = self._fast_cache.get(fast_key)
        if entries is None:
            self._fast_cache[fast_key] = [(compiled, fast_plan, meta_copy)]
        else:
            for existing, _, _ in entries:
                if existing.cache_key == compiled.cache_key:
                    break
            else:
                entries.insert(0, (compiled, fast_plan, meta_copy))

        c_disp_cls = getattr(c_mod, "FastJitDispatcher", None)
        if c_disp_cls is not None:
            c_disp = self._c_dispatcher
            c_disp_scope = (env_key, telem_log)
            if c_disp is not None and self._c_dispatcher_env_key != c_disp_scope:
                c_disp.clear()
                self._c_dispatcher = None
                self._c_factory = None
                self._c_dispatch_env_state = None
                self._c_dispatch_clean = False
                c_disp = None
            if c_disp is None:
                c_disp = c_disp_cls(
                    self._num_params,
                    self._param_index,
                    self._default_vals,
                    _EMPTY,
                    c_disp_default_fm,
                    self._dump_ir,
                    self._dump_msl,
                )
                self._c_dispatcher = c_disp
                self._c_dispatcher_env_key = c_disp_scope
            if c_disp.register_entry(
                fast_plan,
                compiled,
                meta_copy,
                ce_pairs,
                c_disp_expected_fm,
                num_warps,
                num_stages,
                (compiled.cache_key, c_disp_expected_fm),
            ):
                if self._c_factory is None:
                    self._c_factory = c_disp.make_factory()
                env_state = _fast_dispatch_env_state()
                self._c_dispatch_env_state = env_state
                self._c_dispatch_clean = all(v is None for v in env_state)

    def _launch_fast(
        self,
        grid: Any,
        args: Sequence[Any],
        kwargs: dict[str, Any],
        extra_kwargs: dict[str, Any] | None,
    ) -> CompiledKernel | None:
        nargs = len(args)
        if nargs > self._num_params:
            return None
        bound = list(self._default_vals)
        if nargs:
            bound[:nargs] = args

        force_precise = _force_precise_math()
        fast_math = False if force_precise else self.fast_math
        num_warps: int | None = None
        num_stages: int | None = None
        wait = False
        sync_mps = True
        param_index = self._param_index

        for kw_map in (kwargs, extra_kwargs):
            if not kw_map:
                continue
            for k, v in kw_map.items():
                idx = param_index.get(k)
                if idx is not None:
                    if idx < nargs:
                        return None
                    bound[idx] = v
                elif k == "wait":
                    wait = bool(v)
                elif k == "sync_mps":
                    sync_mps = bool(v)
                elif k == "num_warps":
                    if type(v) is not int:
                        return None
                    num_warps = v
                elif k == "num_stages":
                    if type(v) is not int:
                        return None
                    num_stages = v
                elif k == "fast_math":
                    fast_math = False if force_precise else bool(v)
                elif k in _LAUNCH_ONLY_KWARGS:
                    if (k == "dump_ir" or k == "dump_msl") and v:
                        return None
                else:
                    return None

        if _EMPTY in bound:
            return None

        env_key = _compile_env_key()
        telem_log = os.environ.get("TENON_PASS_TELEMETRY_LOG", "").strip()
        ce_indices = self._ce_indices
        if ce_indices:
            key_parts: list[Any] = [fast_math, num_warps, num_stages, env_key, telem_log]
            for ci in ce_indices:
                cv = bound[ci]
                ct = type(cv)
                if ct not in _FAST_CE_TYPES:
                    return None
                key_parts.append(ct)
                key_parts.append(cv)
            fast_key = tuple(key_parts)
        else:
            fast_key = (fast_math, num_warps, num_stages, env_key, telem_log)

        entries = self._fast_cache.get(fast_key)
        spack_entries = self._spack_fast_cache.get(fast_key) if entries is None else None
        active_entries = entries if entries is not None else spack_entries
        if active_entries is None:
            return None

        raw_grid = grid(active_entries[0][2]) if callable(grid) else grid
        if type(raw_grid) is tuple:
            gl = len(raw_grid)
            if gl == 1:
                gx, gy, gz = int(raw_grid[0]), 1, 1
            elif gl == 2:
                gx, gy, gz = int(raw_grid[0]), int(raw_grid[1]), 1
            elif gl == 3:
                gx, gy, gz = int(raw_grid[0]), int(raw_grid[1]), int(raw_grid[2])
            else:
                return None
        elif type(raw_grid) is int:
            gx, gy, gz = raw_grid, 1, 1
        else:
            return None

        if gx <= 0 or gy <= 0 or gz <= 0:
            return None

        if entries is not None:
            for idx, (compiled, fast_plan, _) in enumerate(entries):
                gpu_ms = fast_plan.try_launch(bound, gx, gy, gz, wait, sync_mps)
                if gpu_ms is not None:
                    if idx > 0:
                        entries[0], entries[idx] = entries[idx], entries[0]
                    compiled.last_gpu_ms = gpu_ms
                    return compiled
            return None

        assert spack_entries is not None
        grid_3d = (gx, gy, gz)
        for idx, (compiled, spack_plan_entry, _) in enumerate(spack_entries):
            gpu_ms = self._try_launch_spack_plan(compiled, spack_plan_entry, bound, grid_3d, wait, sync_mps)
            if gpu_ms is not None:
                if idx > 0:
                    spack_entries[0], spack_entries[idx] = spack_entries[idx], spack_entries[0]
                compiled.last_gpu_ms = gpu_ms
                return compiled
        return None

    def _launch_slow(
        self,
        grid: Any,
        args: Sequence[Any],
        kwargs: dict[str, Any],
    ) -> CompiledKernel:
        return self._launch(grid, args, kwargs, _skip_fast=True)

    def _launch(
        self,
        grid: Any,
        args: Sequence[Any],
        kwargs: dict[str, Any],
        *,
        extra_kwargs: dict[str, Any] | None = None,
        _skip_fast: bool = False,
    ) -> CompiledKernel:
        if (
            not _skip_fast
            and (self._spack_fast_cache or (self._fast_cache and self._c_factory is None))
            and self._simple_sig
            and not self._dump_ir
            and not self._dump_msl
            and os.environ.get("M1TRITON_DUMP_IR") is None
            and os.environ.get("M1TRITON_DUMP_MSL") is None
            and os.environ.get("M1TRITON_PROFILE") != "1"
            and not os.environ.get("TENON_TELEMETRY_TASK_TAG")
        ):
            fast_hit = self._launch_fast(grid, args, kwargs, extra_kwargs)
            if fast_hit is not None:
                return fast_hit

        if extra_kwargs:
            merged_kwargs = dict(kwargs)
            merged_kwargs.update(extra_kwargs)
            kwargs = merged_kwargs

        kernel_kwargs, launch_opts = self._split_launch_kwargs(kwargs)
        (
            cache_key,
            _,
            runtime_by_name,
            constexpr_map,
            fast_math,
            num_warps,
            num_stages,
        ) = self._prepare_specialization(args, kernel_kwargs, launch_opts, build_specs=False)

        compiled = self._cache.get(cache_key)
        dump_ir = bool(launch_opts.get("dump_ir", self.dump_ir or _env_flag("M1TRITON_DUMP_IR")))
        dump_msl = bool(launch_opts.get("dump_msl", self.dump_msl or _env_flag("M1TRITON_DUMP_MSL")))
        if compiled is None or compiled.kernel_id == 0 or dump_ir or dump_msl:
            _, param_specs, _, _, _, _, _ = self._prepare_specialization(
                args, kernel_kwargs, launch_opts, build_specs=True
            )
            assert param_specs is not None
            verify_ir = bool(launch_opts.get("verify_ir", self.verify_ir))
            compiled = self._compile_specialized(
                cache_key,
                param_specs,
                fast_math,
                dump_ir=dump_ir,
                dump_msl=dump_msl,
                verify_ir=verify_ir,
                compile_metal=True,
                num_warps=num_warps,
                num_stages=num_stages,
            )
        else:
            self._maybe_log_telemetry(compiled)

        wait = bool(launch_opts.get("wait", False))
        sync_mps = bool(launch_opts.get("sync_mps", True))

        grid_3d = _normalize_grid(grid, constexpr_map)
        if grid_3d[0] <= 0 or grid_3d[1] <= 0 or grid_3d[2] <= 0:
            compiled.last_gpu_ms = 0.0
            return compiled

        buffers: list[tuple[int, int, int, int, bool, bool]] = []
        scalars: list[tuple[int, int, Any]] = []
        has_mps_buffer = False

        if compiled.spack_plan is not None:
            spack_buf_idx, spack_items = compiled.spack_plan
            for slot_name, buf_idx, is_ptr, writable, _ in compiled.slot_plan:
                if is_ptr:
                    bt = rt.make_buffer_tuple(runtime_by_name[slot_name], buf_idx, writable=writable)
                    if bt[4]:
                        has_mps_buffer = True
                    buffers.append(bt)
            words = [_pack_spack_word(runtime_by_name[sname], sk) for sname, sk in spack_items]
            scalars.append((spack_buf_idx, 5, struct.pack(f"<{len(words)}Q", *words)))
        else:
            for slot_name, buf_idx, is_ptr, writable, skind in compiled.slot_plan:
                if not is_ptr and (buf_idx & _SPACK_DEAD_FLAG) != 0:
                    continue
                val = runtime_by_name[slot_name]
                if is_ptr:
                    bt = rt.make_buffer_tuple(val, buf_idx, writable=writable)
                    if bt[4]:
                        has_mps_buffer = True
                    buffers.append(bt)
                elif skind == 5:
                    scalars.append((buf_idx, 5, struct.pack("<e", float(val))))
                elif skind == 4:
                    scalars.append((buf_idx, 4, float(val)))
                elif skind == 6:
                    scalars.append((buf_idx, 6, bool(val)))
                else:
                    scalars.append((buf_idx, skind, int(val)))

        if sync_mps and has_mps_buffer and not rt.in_graph_capture():
            rt._sync_torch_mps()

        profile_enabled = os.environ.get("M1TRITON_PROFILE", "0") == "1"
        gpu_ms = rt.launch_kernel_packed(
            compiled.kernel_id,
            buffers,
            scalars,
            grid=grid_3d,
            threads_per_threadgroup=compiled.tg_dims,
            threadgroup_mem_bytes=compiled.tg_mem_bytes,
            wait=bool(wait or profile_enabled),
        )
        if profile_enabled:
            tg_x, tg_y, tg_z = compiled.tg_dims
            print(
                f"[M1TRITON_PROFILE] kernel={compiled.entry_name} grid={grid_3d} "
                f"tg=({tg_x},{tg_y},{tg_z}) vec={compiled.vec_width} gpu_ms={gpu_ms:.4f}",
                file=sys.stderr,
            )
        compiled.last_gpu_ms = gpu_ms
        if not dump_ir and not dump_msl:
            force_precise = _force_precise_math()
            c_disp_default_fm = False if force_precise else self.fast_math
            dispatch_fast_math = (
                bool(launch_opts["fast_math"]) if "fast_math" in launch_opts else c_disp_default_fm
            )
            self._maybe_register_fast_entry(
                compiled,
                args,
                kernel_kwargs,
                cache_key,
                constexpr_map,
                fast_math,
                num_warps,
                num_stages,
                dispatch_fast_math=dispatch_fast_math,
            )
        return compiled


def jit(
    fn: Callable[..., Any] | None = None,
    *,
    fast_math: bool = False,
    dump_ir: bool = False,
    dump_msl: bool = False,
    verify_ir: bool = True,
    strict_occupancy: bool = False,
    hints: Sequence[Any] = (),
) -> JITFunction | Callable[[Callable[..., Any]], JITFunction]:
    """Decorator compiling a Python kernel function through Tenon MLIR 18.1.8 to Metal."""

    def decorator(target_fn: Callable[..., Any]) -> JITFunction:
        return JITFunction(
            target_fn,
            fast_math=fast_math,
            dump_ir=dump_ir,
            dump_msl=dump_msl,
            verify_ir=verify_ir,
            strict_occupancy=strict_occupancy,
            hints=hints,
        )

    if fn is not None:
        return decorator(fn)
    return decorator


__all__ = ["CompiledKernel", "JITFunction", "jit"]
