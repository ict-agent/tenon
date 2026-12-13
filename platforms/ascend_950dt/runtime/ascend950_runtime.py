"""Zero-copy AscendCL runtime binding for Ascend 950DT (dav-3510)."""

from __future__ import annotations

import ctypes
import os
import re
import struct
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

RUNTIME_DIR = Path(__file__).resolve().parent
RUNTIME_INCLUDE_DIR = RUNTIME_DIR / "include"
DEFAULT_BUILD_DIR = RUNTIME_DIR / "build"
DEFAULT_LIB_NAME = "libphylon_ascend950_runtime.so"
DEFAULT_CACHE_DIR = os.environ.get("PHYLON_950DT_CACHE_DIR", str(Path.home() / ".cache" / "phylon" / "ascend_950dt"))


class ArgKind:
    PTR = 0
    INT32 = 1
    UINT32 = 2
    INT64 = 3
    UINT64 = 4
    FLOAT32 = 5
    FLOAT64 = 6


@dataclass(frozen=True)
class TypedArg:
    kind: int
    value: Any


class Arg:
    """Explicit scalar/pointer type wrappers for dynamic kernel dispatch."""

    @staticmethod
    def ptr(value: int) -> TypedArg:
        return TypedArg(ArgKind.PTR, int(value))

    @staticmethod
    def i32(value: int) -> TypedArg:
        return TypedArg(ArgKind.INT32, int(value))

    @staticmethod
    def u32(value: int) -> TypedArg:
        return TypedArg(ArgKind.UINT32, int(value))

    @staticmethod
    def i64(value: int) -> TypedArg:
        return TypedArg(ArgKind.INT64, int(value))

    @staticmethod
    def u64(value: int) -> TypedArg:
        return TypedArg(ArgKind.UINT64, int(value))

    @staticmethod
    def f32(value: float) -> TypedArg:
        return TypedArg(ArgKind.FLOAT32, float(value))

    @staticmethod
    def f64(value: float) -> TypedArg:
        return TypedArg(ArgKind.FLOAT64, float(value))


_KIND_MAP = {
    "ptr": ArgKind.PTR,
    "p": ArgKind.PTR,
    "i32": ArgKind.INT32,
    "int32": ArgKind.INT32,
    "int": ArgKind.INT32,
    "u32": ArgKind.UINT32,
    "uint32": ArgKind.UINT32,
    "i64": ArgKind.INT64,
    "int64": ArgKind.INT64,
    "u64": ArgKind.UINT64,
    "uint64": ArgKind.UINT64,
    "f32": ArgKind.FLOAT32,
    "float": ArgKind.FLOAT32,
    "float32": ArgKind.FLOAT32,
    "f64": ArgKind.FLOAT64,
    "double": ArgKind.FLOAT64,
    "float64": ArgKind.FLOAT64,
}

_KIND_STRUCT_SPEC = {
    ArgKind.PTR: ("Q", 8),
    ArgKind.INT32: ("i", 4),
    ArgKind.UINT32: ("I", 4),
    ArgKind.INT64: ("q", 8),
    ArgKind.UINT64: ("Q", 8),
    ArgKind.FLOAT32: ("f", 4),
    ArgKind.FLOAT64: ("d", 8),
}


def _build_struct_packer(arg_kinds: Sequence[int]) -> struct.Struct:
    """Builds a natural-aligned little-endian struct.Struct padded to 8 bytes."""
    parts = ["<"]
    offset = 0
    for kind in arg_kinds:
        fmt, size = _KIND_STRUCT_SPEC[kind]
        pad = (size - (offset % size)) % size
        if pad:
            parts.append(f"{pad}x")
            offset += pad
        parts.append(fmt)
        offset += size
    tail_pad = (8 - (offset % 8)) % 8
    if tail_pad:
        parts.append(f"{tail_pad}x")
    return struct.Struct("".join(parts))


def _parse_kernel_arg_kinds(asc_source: str, func_name: str) -> tuple[int, ...] | None:
    """Parses the C parameter list of `void <func_name>(...)` into ArgKind entries."""
    # Strip line and block comments so signatures inside comments do not confuse matching.
    cleaned = re.sub(r"//[^\n]*", "", asc_source)
    cleaned = re.sub(r"/\*.*?\*/", "", cleaned, flags=re.S)
    pattern = re.compile(
        r"\bvoid\s+" + re.escape(func_name) + r"\s*\(([^)]*)\)",
        flags=re.S,
    )
    m = pattern.search(cleaned)
    if not m:
        return None
    params_str = m.group(1).strip()
    if not params_str or params_str == "void":
        return ()

    kinds: list[int] = []
    for raw_param in params_str.split(","):
        param = raw_param.strip()
        if not param:
            continue
        if "*" in param:
            kinds.append(ArgKind.PTR)
            continue
        tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", param)
        # Drop the trailing parameter identifier if present.
        type_tokens = set(tokens[:-1]) if len(tokens) > 1 else set(tokens)
        if "int64_t" in type_tokens or ("long" in type_tokens and "unsigned" not in type_tokens):
            kinds.append(ArgKind.INT64)
        elif "uint64_t" in type_tokens or "size_t" in type_tokens or (
            "long" in type_tokens and "unsigned" in type_tokens
        ):
            kinds.append(ArgKind.UINT64)
        elif "uint32_t" in type_tokens or ("unsigned" in type_tokens and "int" in type_tokens):
            kinds.append(ArgKind.UINT32)
        elif "double" in type_tokens:
            kinds.append(ArgKind.FLOAT64)
        elif "float" in type_tokens:
            kinds.append(ArgKind.FLOAT32)
        elif "int32_t" in type_tokens or "int" in type_tokens:
            kinds.append(ArgKind.INT32)
        else:
            return None
    return tuple(kinds)


_TORCH_NPU_MOD: Any | None = None
_NPU_INITIALIZED: bool = False


def _get_torch_npu() -> Any:
    global _TORCH_NPU_MOD
    if _TORCH_NPU_MOD is None:
        import torch
        import torch_npu  # noqa: F401
        _TORCH_NPU_MOD = torch.npu
    return _TORCH_NPU_MOD


def _ensure_npu_initialized() -> None:
    global _NPU_INITIALIZED
    if not _NPU_INITIALIZED:
        tn = _get_torch_npu()
        tn.set_device(tn.current_device())
        _NPU_INITIALIZED = True


_GET_RAW_STREAM: Any = None
_GET_RAW_STREAM_NOWAIT: Any = None
_GET_TASK_QUEUE_ENABLE: Any = None
_GET_CURR_DEV: Any = None


def _init_torch_npu_fast_hooks() -> None:
    global _GET_RAW_STREAM, _GET_RAW_STREAM_NOWAIT, _GET_TASK_QUEUE_ENABLE, _GET_CURR_DEV
    if _GET_RAW_STREAM is not None:
        return
    tnpu = _get_torch_npu()
    import torch_npu as _tnpu_pkg
    c_mod = getattr(_tnpu_pkg, "_C", None)
    fn_sync = getattr(c_mod, "_npu_getCurrentRawStream", None) if c_mod is not None else None
    fn_nowait = getattr(c_mod, "_npu_getCurrentRawStreamNoWait", None) if c_mod is not None else None
    fn_tq = getattr(c_mod, "_npu_get_task_queue_enable", None) if c_mod is not None else None
    fn_dev = getattr(c_mod, "_npu_getDevice", None) if c_mod is not None else None
    if fn_sync is None:
        fn_sync = lambda _dev=0: int(tnpu.current_stream().npu_stream)
    _GET_RAW_STREAM = fn_sync
    _GET_RAW_STREAM_NOWAIT = fn_nowait
    _GET_TASK_QUEUE_ENABLE = fn_tq
    _GET_CURR_DEV = fn_dev if fn_dev is not None else (lambda: 0)


def _extract_npu_stream(stream: Any | None) -> int:
    if stream is not None:
        if type(stream) is int:
            return stream
        if hasattr(stream, "npu_stream"):
            return int(stream.npu_stream)
        return int(stream)
    fn = _GET_RAW_STREAM
    if fn is None:
        _init_torch_npu_fast_hooks()
        fn = _GET_RAW_STREAM
    return int(fn(_GET_CURR_DEV()))


def _extract_ptr(arg: Any) -> int:
    if isinstance(arg, TypedArg):
        return int(arg.value)
    if hasattr(arg, "data_ptr"):
        dev = getattr(arg, "device", None)
        if dev is not None and getattr(dev, "type", None) != "npu":
            raise ValueError(f"Zero-copy runtime requires NPU tensors, got device={dev}")
        return int(arg.data_ptr())
    if isinstance(arg, int):
        return arg
    raise TypeError(f"Expected NPU tensor or integer device pointer, got {type(arg).__name__}")


def _coerce_arg_for_struct(kind: int, arg: Any) -> Any:
    if isinstance(arg, TypedArg):
        arg = arg.value
    if kind == ArgKind.PTR:
        return _extract_ptr(arg)
    if kind in (ArgKind.INT32, ArgKind.UINT32, ArgKind.INT64, ArgKind.UINT64):
        return int(arg)
    if kind in (ArgKind.FLOAT32, ArgKind.FLOAT64):
        return float(arg)
    raise ValueError(f"Unknown ArgKind={kind}")


def build_runtime(build_dir: Path | str = DEFAULT_BUILD_DIR, rebuild: bool = False) -> Path:
    """Configures and builds libphylon_ascend950_runtime.so with CMake."""
    bdir = Path(build_dir)
    lib_path = bdir / DEFAULT_LIB_NAME
    if lib_path.exists() and not rebuild:
        return lib_path
    bdir.mkdir(parents=True, exist_ok=True)
    cmake_cmd = ["cmake", "-S", str(RUNTIME_DIR), "-B", str(bdir)]
    if subprocess.run(["which", "ninja"], capture_output=True).returncode == 0:
        cmake_cmd.extend(["-G", "Ninja"])
    subprocess.run(cmake_cmd, check=True)
    subprocess.run(["cmake", "--build", str(bdir), "--parallel"], check=True)
    if not lib_path.exists():
        raise RuntimeError(f"Runtime build succeeded but {lib_path} was not produced")
    return lib_path


class _NativeLib:
    def __init__(self, lib_path: Path):
        self.lib_path = lib_path
        lib = ctypes.CDLL(str(lib_path))
        self._lib = lib

        lib.phylon_acl_compile_and_load.argtypes = [
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.phylon_acl_compile_and_load.restype = ctypes.c_int

        lib.phylon_acl_load_aibin_file.argtypes = [
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.phylon_acl_load_aibin_file.restype = ctypes.c_int

        lib.phylon_acl_load_aibin_bytes.argtypes = [
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_size_t,
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.phylon_acl_load_aibin_bytes.restype = ctypes.c_int

        lib.phylon_acl_launch_raw.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_uint32,
        ]
        lib.phylon_acl_launch_raw.restype = ctypes.c_int

        lib.phylon_acl_launch_raw_async.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_uint32,
        ]
        lib.phylon_acl_launch_raw_async.restype = ctypes.c_int

        lib.phylon_acl_launch_packed.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_void_p,
            ctypes.c_uint32,
        ]
        lib.phylon_acl_launch_packed.restype = ctypes.c_int

        lib.phylon_acl_dispatch_count.argtypes = []
        lib.phylon_acl_dispatch_count.restype = ctypes.c_uint64

        lib.phylon_acl_reset_dispatch_count.argtypes = []
        lib.phylon_acl_reset_dispatch_count.restype = None

        lib.phylon_acl_get_stats.argtypes = [ctypes.POINTER(ctypes.c_uint64)]
        lib.phylon_acl_get_stats.restype = None

        lib.phylon_acl_clear_cache.argtypes = []
        lib.phylon_acl_clear_cache.restype = None


_SINGLETON_LIB: _NativeLib | None = None


def _get_lib() -> _NativeLib:
    global _SINGLETON_LIB
    if _SINGLETON_LIB is not None:
        return _SINGLETON_LIB
    candidates = [
        DEFAULT_BUILD_DIR / DEFAULT_LIB_NAME,
        RUNTIME_DIR / DEFAULT_LIB_NAME,
    ]
    for path in candidates:
        if path.exists():
            _SINGLETON_LIB = _NativeLib(path)
            return _SINGLETON_LIB
    built = build_runtime()
    _SINGLETON_LIB = _NativeLib(built)
    return _SINGLETON_LIB



def _build_fast_packer(arg_kinds: tuple[int, ...], pack_fn: Any) -> Any:
    n = len(arg_kinds)
    if n == 0:
        return lambda args: b""
    lines = [
        "def _pack_args(args):",
        f"    if len(args) != {n}: raise ValueError(f'Expected {n} args, got {{len(args)}}')",
    ]
    exprs = []
    for i, k in enumerate(arg_kinds):
        if k == 0:
            lines.append(f"    _a{i} = args[{i}]")
            lines.append(
                f"    _v{i} = _a{i}.data_ptr() if (_a{i}.__class__ is _Tensor and _a{i}.device.type == 'npu') else _coerce(0, _a{i})"
            )
            exprs.append(f"_v{i}")
        elif k in (1, 2, 3, 4):
            lines.append(f"    _a{i} = args[{i}]")
            lines.append(f"    _v{i} = _a{i} if _a{i}.__class__ is int else _coerce({k}, _a{i})")
            exprs.append(f"_v{i}")
        else:
            lines.append(f"    _a{i} = args[{i}]")
            lines.append(f"    _v{i} = _a{i} if _a{i}.__class__ is float else _coerce({k}, _a{i})")
            exprs.append(f"_v{i}")
    lines.append(f"    return _pack({', '.join(exprs)})")
    try:
        import torch
        tensor_cls = torch.Tensor
    except Exception:
        tensor_cls = type(None)
    ns = {"_pack": pack_fn, "_coerce": _coerce_arg_for_struct, "_Tensor": tensor_cls}
    exec("\n".join(lines), ns)
    return ns["_pack_args"]


class CompiledKernel:
    """Handle to a loaded dav-3510 .aibin kernel with fast zero-copy launch."""

    def __init__(
        self,
        func_handle: int,
        func_name: str,
        aibin_path: str,
        arg_kinds: Sequence[int] | None = None,
        dyn_ubuf_size: int = 0,
    ) -> None:
        self.func_handle = int(func_handle)
        self.func_name = func_name
        self.aibin_path = aibin_path
        self.dyn_ubuf_size = int(dyn_ubuf_size)
        self.arg_kinds: tuple[int, ...] | None = tuple(arg_kinds) if arg_kinds is not None else None
        self._packer: struct.Struct | None = (
            _build_struct_packer(self.arg_kinds) if self.arg_kinds is not None else None
        )
        self._lib = _get_lib()._lib
        self._launch_raw = self._lib.phylon_acl_launch_raw
        self._launch_raw_async = self._lib.phylon_acl_launch_raw_async
        self._pack_fn = self._packer.pack if self._packer is not None else None
        self._fast_pack = (
            _build_fast_packer(self.arg_kinds, self._pack_fn)
            if self._pack_fn is not None and self.arg_kinds is not None
            else None
        )

    def launch(
        self,
        num_blocks: int,
        *args: Any,
        stream: Any | None = None,
        dyn_ubuf_size: int | None = None,
    ) -> None:
        if num_blocks <= 0:
            raise ValueError(f"num_blocks must be positive, got {num_blocks}")
        ub_sz = self.dyn_ubuf_size if dyn_ubuf_size is None else int(dyn_ubuf_size)
        use_async = False
        if stream is None:
            if _GET_RAW_STREAM is None:
                _init_torch_npu_fast_hooks()
            if _GET_RAW_STREAM_NOWAIT is not None and _GET_TASK_QUEUE_ENABLE is not None and _GET_TASK_QUEUE_ENABLE() != 0:
                stream_ptr = int(_GET_RAW_STREAM_NOWAIT(_GET_CURR_DEV()))
                use_async = True
            else:
                stream_ptr = int(_GET_RAW_STREAM(_GET_CURR_DEV()))
        else:
            stream_ptr = _extract_npu_stream(stream)

        fast_pack = self._fast_pack
        if fast_pack is not None:
            packed = fast_pack(args)
            launch_fn = self._launch_raw_async if use_async else self._launch_raw
            rc = launch_fn(
                self.func_handle,
                num_blocks,
                packed if packed else None,
                len(packed),
                stream_ptr,
                ub_sz,
            )
            if rc != 0:
                raise RuntimeError(
                    f"aclrtLaunchKernelWithHostArgs failed for {self.func_name} (aclError={rc})"
                )
            return

        # Dynamic marshaling fallback when argument signature was not specified.
        n = len(args)
        kinds_arr = (ctypes.c_uint8 * max(n, 1))()
        bits_arr = (ctypes.c_uint64 * max(n, 1))()
        for idx, arg in enumerate(args):
            if isinstance(arg, TypedArg):
                k = arg.kind
                v = arg.value
            elif hasattr(arg, "data_ptr"):
                k = ArgKind.PTR
                v = _extract_ptr(arg)
            elif isinstance(arg, float):
                k = ArgKind.FLOAT32
                v = arg
            elif isinstance(arg, int):
                k = ArgKind.INT32
                v = arg
            else:
                raise TypeError(f"Unsupported kernel argument type: {type(arg).__name__}")

            kinds_arr[idx] = k
            if k == ArgKind.FLOAT32:
                bits_arr[idx] = struct.unpack("<I", struct.pack("<f", float(v)))[0]
            elif k == ArgKind.FLOAT64:
                bits_arr[idx] = struct.unpack("<Q", struct.pack("<d", float(v)))[0]
            elif k == ArgKind.INT32:
                bits_arr[idx] = int(v) & 0xFFFFFFFF
            elif k == ArgKind.UINT32:
                bits_arr[idx] = int(v) & 0xFFFFFFFF
            else:
                bits_arr[idx] = int(v) & 0xFFFFFFFFFFFFFFFF

        rc = self._lib.phylon_acl_launch_packed(
            ctypes.c_void_p(self.func_handle),
            ctypes.c_uint32(num_blocks),
            ctypes.c_uint32(n),
            kinds_arr if n > 0 else None,
            bits_arr if n > 0 else None,
            ctypes.c_void_p(stream_ptr),
            ctypes.c_uint32(ub_sz),
        )
        if rc != 0:
            raise RuntimeError(
                f"aclrtLaunchKernelWithHostArgs failed for {self.func_name} (aclError={rc})"
            )

    def __call__(
        self,
        num_blocks: int,
        *args: Any,
        stream: Any | None = None,
        dyn_ubuf_size: int | None = None,
    ) -> None:
        self.launch(num_blocks, *args, stream=stream, dyn_ubuf_size=dyn_ubuf_size)


def _normalize_arg_types(arg_types: Iterable[str | int] | None) -> tuple[int, ...] | None:
    if arg_types is None:
        return None
    out: list[int] = []
    for item in arg_types:
        if isinstance(item, int):
            out.append(item)
        else:
            key = item.strip().lower()
            if key not in _KIND_MAP:
                raise ValueError(f"Unsupported arg_type {item}")
            out.append(_KIND_MAP[key])
    return tuple(out)


def compile_asc(
    asc_source: str,
    func_name: str,
    *,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    extra_flags: Sequence[str] = (),
    arg_types: Iterable[str | int] | None = None,
    dyn_ubuf_size: int | None = None,
    force_rebuild: bool = False,
) -> CompiledKernel:
    """Compiles standalone .asc source into cached .aibin and returns a launchable handle."""
    _ensure_npu_initialized()
    lib = _get_lib()._lib
    src_bytes = asc_source.encode("utf-8")
    func_handle = ctypes.c_void_p()
    aibin_buf = ctypes.create_string_buffer(4096)
    err_buf = ctypes.create_string_buffer(32768)

    flags_str = " ".join(extra_flags).encode("utf-8")
    rc = lib.phylon_acl_compile_and_load(
        src_bytes,
        ctypes.c_size_t(len(src_bytes)),
        func_name.encode("utf-8"),
        str(RUNTIME_INCLUDE_DIR).encode("utf-8"),
        str(cache_dir).encode("utf-8"),
        flags_str,
        ctypes.c_int(1 if force_rebuild else 0),
        ctypes.byref(func_handle),
        aibin_buf,
        ctypes.c_size_t(len(aibin_buf)),
        err_buf,
        ctypes.c_size_t(len(err_buf)),
    )
    if rc != 0:
        raise RuntimeError(
            f"compile_asc({func_name}) failed:\n{err_buf.value.decode('utf-8', errors='replace')}"
        )

    parsed_kinds = _normalize_arg_types(arg_types)
    if parsed_kinds is None:
        parsed_kinds = _parse_kernel_arg_kinds(asc_source, func_name)
    return CompiledKernel(
        func_handle=func_handle.value,
        func_name=func_name,
        aibin_path=aibin_buf.value.decode("utf-8"),
        arg_kinds=parsed_kinds,
        dyn_ubuf_size=(221184 if (dyn_ubuf_size is None and "__simt_vf__" in asc_source) else int(dyn_ubuf_size or 0)),
    )


def compile_asc_file(
    asc_path: str | Path,
    func_name: str,
    *,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    extra_flags: Sequence[str] = (),
    arg_types: Iterable[str | int] | None = None,
    dyn_ubuf_size: int | None = None,
    force_rebuild: bool = False,
) -> CompiledKernel:
    """Reads an .asc file from disk and compiles + loads it."""
    source = Path(asc_path).read_text(encoding="utf-8")
    return compile_asc(
        source,
        func_name,
        cache_dir=cache_dir,
        extra_flags=extra_flags,
        arg_types=arg_types,
        dyn_ubuf_size=dyn_ubuf_size,
        force_rebuild=force_rebuild,
    )


def load_aibin(
    aibin_path: str | Path,
    func_name: str,
    *,
    cache_key: str | None = None,
    arg_types: Iterable[str | int] | None = None,
    dyn_ubuf_size: int = 0,
) -> CompiledKernel:
    """Loads a pre-built .aibin file via AscendCL with in-process handle caching."""
    _ensure_npu_initialized()
    lib = _get_lib()._lib
    path_str = str(Path(aibin_path).resolve())
    key_str = cache_key if cache_key is not None else path_str
    func_handle = ctypes.c_void_p()
    err_buf = ctypes.create_string_buffer(4096)

    rc = lib.phylon_acl_load_aibin_file(
        key_str.encode("utf-8"),
        path_str.encode("utf-8"),
        func_name.encode("utf-8"),
        ctypes.byref(func_handle),
        err_buf,
        ctypes.c_size_t(len(err_buf)),
    )
    if rc != 0:
        raise RuntimeError(
            f"load_aibin({path_str}, {func_name}) failed: "
            f"{err_buf.value.decode('utf-8', errors='replace')}"
        )
    return CompiledKernel(
        func_handle=func_handle.value,
        func_name=func_name,
        aibin_path=path_str,
        arg_kinds=_normalize_arg_types(arg_types),
        dyn_ubuf_size=dyn_ubuf_size,
    )


def dispatch_count() -> int:
    """Returns total successful native ACL kernel dispatches since last reset."""
    return int(_get_lib()._lib.phylon_acl_dispatch_count())


def reset_dispatch_count() -> None:
    """Resets the native ACL kernel dispatch counter to zero."""
    _get_lib()._lib.phylon_acl_reset_dispatch_count()


def runtime_stats() -> dict[str, int]:
    """Returns runtime compilation, cache-hit, and dispatch counters."""
    arr = (ctypes.c_uint64 * 5)()
    _get_lib()._lib.phylon_acl_get_stats(arr)
    return {
        "disk_cache_hits": int(arr[0]),
        "compilations": int(arr[1]),
        "mem_handle_hits": int(arr[2]),
        "binaries_loaded": int(arr[3]),
        "dispatch_count": int(arr[4]),
    }


def clear_cache() -> None:
    """Unloads in-process ACL binary handles and clears handle maps."""
    _get_lib()._lib.phylon_acl_clear_cache()
