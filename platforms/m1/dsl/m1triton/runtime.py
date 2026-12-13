"""Runtime bridge to the native Objective-C++ Metal + MLIR backend (`m1triton._C`)."""

from __future__ import annotations

import hashlib
import struct
import sys
from typing import Any, Sequence

try:
    from m1triton import _C
except ImportError:
    _C = None


def _require_C() -> Any:
    global _C
    if _C is None:
        from m1triton import _C as native_mod
        _C = native_mod
    return _C


def _sync_torch_mps() -> None:
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and hasattr(torch_mod, "mps"):
        torch_mod.mps.synchronize()


def device_info() -> Any:
    return _require_C().device_info()


def target_spec() -> Any:
    c = _require_C()
    if hasattr(c, "target_spec"):
        return c.target_spec()
    if hasattr(c, "TargetSpec"):
        return c.TargetSpec.apple_m1_max()
    if hasattr(c, "M1TargetInfo"):
        return c.M1TargetInfo.apple_m1_max()
    raise AttributeError("Native _C module does not expose target_spec / TargetSpec / M1TargetInfo")


def get_dispatch_count() -> int:
    return int(_require_C().get_dispatch_count())


def reset_dispatch_count() -> None:
    _require_C().reset_dispatch_count()


def get_last_kernel_name() -> str:
    return str(_require_C().get_last_kernel_name())


def synchronize() -> None:
    _require_C().synchronize()


def compile_msl_smoke(source: str, fn_name: str) -> bool:
    return bool(_require_C().compile_msl_smoke(source, fn_name))


def compile_kernel(msl_source: str, fn_name: str, *, cache_key: str | None = None, fast_math: bool = False) -> int:
    if cache_key is None:
        digest = hashlib.sha256(f"{fn_name}\n{int(fast_math)}\n{msl_source}".encode("utf-8")).hexdigest()
        cache_key = f"{fn_name}_{digest[:24]}"
    return int(_require_C().compile_kernel(cache_key, msl_source, fn_name, fast_math))


def kernel_max_threads_per_threadgroup(kernel_id: int) -> int:
    return int(_require_C().kernel_max_threads_per_threadgroup(int(kernel_id)))


def kernel_supports_icb(kernel_id: int) -> bool:
    return bool(_require_C().kernel_supports_icb(int(kernel_id)))


def make_patch_guard_config(
    *,
    enabled: bool = True,
    expected_num_buffers: int = 0,
    expected_num_scalars: int = 0,
    align16_buffer_mask: int = 0,
    static_tg_mem_bytes: int = 0,
    max_tg_mem_bytes: int = 32768,
    require_k_scalar_idx: int = 0xFFFFFFFF,
    require_k_mult: int = 0,
) -> Any:
    c = _require_C()
    cfg = c.PatchGuardConfig()
    cfg.enabled = bool(enabled)
    cfg.expected_num_buffers = int(expected_num_buffers)
    cfg.expected_num_scalars = int(expected_num_scalars)
    cfg.align16_buffer_mask = int(align16_buffer_mask)
    cfg.static_tg_mem_bytes = int(static_tg_mem_bytes)
    cfg.max_tg_mem_bytes = int(max_tg_mem_bytes)
    cfg.require_k_scalar_idx = int(require_k_scalar_idx)
    cfg.require_k_mult = int(require_k_mult)
    return cfg


def set_kernel_patch_guard(
    kernel_id: int,
    guard: Any = None,
    *,
    enabled: bool = True,
    expected_num_buffers: int = 0,
    expected_num_scalars: int = 0,
    align16_buffer_mask: int = 0,
    static_tg_mem_bytes: int = 0,
    max_tg_mem_bytes: int = 32768,
    require_k_scalar_idx: int = 0xFFFFFFFF,
    require_k_mult: int = 0,
) -> bool:
    c = _require_C()
    if guard is None:
        cfg = make_patch_guard_config(
            enabled=enabled,
            expected_num_buffers=expected_num_buffers,
            expected_num_scalars=expected_num_scalars,
            align16_buffer_mask=align16_buffer_mask,
            static_tg_mem_bytes=static_tg_mem_bytes,
            max_tg_mem_bytes=max_tg_mem_bytes,
            require_k_scalar_idx=require_k_scalar_idx,
            require_k_mult=require_k_mult,
        )
    elif hasattr(c, "PatchGuardConfig") and isinstance(guard, c.PatchGuardConfig):
        cfg = guard
    elif hasattr(guard, "align16_buffer_mask") and hasattr(guard, "expected_num_buffers"):
        cfg = make_patch_guard_config(
            enabled=enabled,
            expected_num_buffers=int(guard.expected_num_buffers),
            expected_num_scalars=int(guard.expected_num_scalars),
            align16_buffer_mask=int(guard.align16_buffer_mask),
            static_tg_mem_bytes=int(guard.static_tg_mem_bytes),
            max_tg_mem_bytes=int(max_tg_mem_bytes),
            require_k_scalar_idx=int(getattr(guard, "require_k_scalar_idx", require_k_scalar_idx)),
            require_k_mult=int(getattr(guard, "require_k_mult", require_k_mult)),
        )
    else:
        raise TypeError(f"Unsupported PatchGuard config type: {type(guard)}")
    return bool(c.set_kernel_patch_guard(int(kernel_id), cfg))


def benchmark_patch_guard_ns(
    kernel_id: int,
    buffers: Sequence[Any],
    scalars: Sequence[Any],
    cfg: Any = None,
    *,
    grid: tuple[int, int, int] = (1, 1, 1),
    threads_per_threadgroup: tuple[int, int, int] = (1, 1, 1),
    threadgroup_mem_bytes: int = 0,
    iters: int = 100000,
) -> float:
    c = _require_C()
    if cfg is None:
        cfg = c.LaunchConfig()
        cfg.grid_x, cfg.grid_y, cfg.grid_z = int(grid[0]), int(grid[1]), int(grid[2])
        cfg.tg_x, cfg.tg_y, cfg.tg_z = (
            int(threads_per_threadgroup[0]),
            int(threads_per_threadgroup[1]),
            int(threads_per_threadgroup[2]),
        )
        cfg.threadgroup_mem_bytes = int(threadgroup_mem_bytes)
        cfg.wait = False
    return float(c.benchmark_patch_guard_ns(int(kernel_id), list(buffers), list(scalars), cfg, int(iters)))


def begin_batch() -> None:
    _require_C().begin_batch()


def end_batch(wait: bool = True) -> float:
    return float(_require_C().end_batch(bool(wait)))


def in_batch() -> bool:
    return bool(_require_C().in_batch())


class _CommandBatch:
    """Context manager encoding multiple kernel dispatches onto one MTLCommandBuffer."""

    def __init__(self, wait: bool = True, sync_mps: bool = True) -> None:
        self.wait = bool(wait)
        self.sync_mps = bool(sync_mps)
        self.gpu_ms: float = 0.0
        self._active: bool = False

    def __enter__(self) -> _CommandBatch:
        if self.sync_mps:
            _sync_torch_mps()
        begin_batch()
        self._active = True
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        if not self._active:
            return False
        self._active = False
        if exc_type is not None:
            _require_C().abort_batch()
            return False
        self.gpu_ms = end_batch(wait=self.wait)
        return False


def command_batch(wait: bool = True, sync_mps: bool = True) -> _CommandBatch:
    """Batch subsequent kernel launches into a single Metal command buffer."""
    return _CommandBatch(wait=wait, sync_mps=sync_mps)


def begin_graph_capture() -> None:
    _require_C().begin_graph_capture()


def end_graph_capture() -> int:
    return int(_require_C().end_graph_capture())


def in_graph_capture() -> bool:
    return bool(_require_C().in_graph_capture())


def replay_graph(graph_id: int, wait: bool = True) -> float:
    return float(_require_C().replay_graph(int(graph_id), bool(wait)))


def destroy_graph(graph_id: int) -> None:
    _require_C().destroy_graph(int(graph_id))


def graph_command_count(graph_id: int) -> int:
    return int(_require_C().graph_command_count(int(graph_id)))


class MetalGraph:
    """Captured Metal Compute Indirect Command Buffer (ICB) execution graph."""

    def __init__(self, *, sync_mps: bool = True) -> None:
        self.sync_mps = bool(sync_mps)
        self._graph_id: int = 0
        self._capturing: bool = False
        self.last_gpu_ms: float = 0.0

    @property
    def graph_id(self) -> int:
        return self._graph_id

    @property
    def command_count(self) -> int:
        if self._graph_id == 0:
            return 0
        return graph_command_count(self._graph_id)

    def __enter__(self) -> MetalGraph:
        if self._graph_id != 0:
            raise RuntimeError("MetalGraph has already been captured; construct a new MetalGraph")
        if self.sync_mps:
            _sync_torch_mps()
        begin_graph_capture()
        self._capturing = True
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        if not self._capturing:
            return False
        self._capturing = False
        if exc_type is not None:
            _require_C().abort_graph_capture()
            return False
        self._graph_id = end_graph_capture()
        return False

    def replay(self, wait: bool = True, *, sync_mps: bool | None = None) -> float:
        if self._graph_id == 0:
            raise RuntimeError("MetalGraph is not captured or has been closed")
        do_sync = self.sync_mps if sync_mps is None else bool(sync_mps)
        if do_sync:
            _sync_torch_mps()
        gpu_ms = replay_graph(self._graph_id, wait=bool(wait))
        self.last_gpu_ms = gpu_ms
        return gpu_ms

    def close(self) -> None:
        if self._graph_id != 0:
            gid = self._graph_id
            self._graph_id = 0
            destroy_graph(gid)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def make_buffer_arg(tensor_or_array: Any, index: int, *, writable: bool = False) -> Any:
    arg = _require_C().BufferArg()
    arg.index = index
    arg.writable = writable

    if hasattr(tensor_or_array, "untyped_storage") and hasattr(tensor_or_array, "device"):
        is_mps = tensor_or_array.device.type == "mps"
        arg.is_metal_buffer = is_mps
        if is_mps:
            arg.handle = int(tensor_or_array.untyped_storage().data_ptr())
            elem_size = int(tensor_or_array.element_size())
            arg.byte_offset = int(tensor_or_array.storage_offset()) * elem_size
            if tensor_or_array.is_contiguous():
                arg.nbytes = int(tensor_or_array.numel()) * elem_size
            else:
                numel = int(tensor_or_array.numel())
                if numel == 0:
                    arg.nbytes = 0
                else:
                    max_elem_offset = 0
                    for dim_size, dim_stride in zip(tensor_or_array.shape, tensor_or_array.stride()):
                        if dim_stride < 0:
                            raise ValueError(
                                "Negative-stride MPS tensor views are not supported; "
                                "call .contiguous() before Metal dispatch"
                            )
                        if dim_size > 1:
                            max_elem_offset += (int(dim_size) - 1) * int(dim_stride)
                    arg.nbytes = (max_elem_offset + 1) * elem_size
        else:
            if not tensor_or_array.is_contiguous():
                raise ValueError("Non-contiguous CPU tensor views must be made contiguous before Metal dispatch")
            arg.handle = int(tensor_or_array.data_ptr())
            arg.byte_offset = 0
            arg.nbytes = int(tensor_or_array.numel()) * int(tensor_or_array.element_size())
        return arg

    if hasattr(tensor_or_array, "__array_interface__"):
        iface = tensor_or_array.__array_interface__
        c_contiguous = getattr(getattr(tensor_or_array, "flags", None), "c_contiguous", None)
        if c_contiguous is False or (c_contiguous is None and iface.get("strides") is not None):
            raise ValueError(
                "Non-contiguous NumPy arrays must be made C-contiguous (np.ascontiguousarray) before Metal dispatch"
            )
        arg.is_metal_buffer = False
        arg.handle = int(iface["data"][0])
        arg.byte_offset = 0
        arg.nbytes = int(tensor_or_array.nbytes)
        return arg

    raise TypeError(f"Unsupported buffer argument type: {type(tensor_or_array)}")


def make_scalar_arg(value: int | float | bool, index: int, dtype: str = "i32") -> Any:
    arg = _require_C().ScalarArg()
    arg.index = index
    if dtype == "i32":
        raw = struct.pack("<i", int(value))
    elif dtype == "u32":
        raw = struct.pack("<I", int(value))
    elif dtype == "i64":
        raw = struct.pack("<q", int(value))
    elif dtype == "u64":
        raw = struct.pack("<Q", int(value))
    elif dtype == "f32":
        raw = struct.pack("<f", float(value))
    elif dtype == "f16":
        raw = struct.pack("<e", float(value))
    elif dtype in ("bool", "i1"):
        raw = struct.pack("<?", bool(value))
    else:
        raise ValueError(f"Unsupported scalar dtype: {dtype}")
    arg.bytes = list(raw)
    return arg


def make_buffer_tuple(tensor_or_array: Any, index: int, *, writable: bool = False) -> tuple[int, int, int, int, bool, bool]:
    if hasattr(tensor_or_array, "untyped_storage") and hasattr(tensor_or_array, "device"):
        is_mps = tensor_or_array.device.type == "mps"
        if is_mps:
            handle = int(tensor_or_array.untyped_storage().data_ptr())
            elem_size = int(tensor_or_array.element_size())
            byte_offset = int(tensor_or_array.storage_offset()) * elem_size
            if tensor_or_array.is_contiguous():
                nbytes = int(tensor_or_array.numel()) * elem_size
            else:
                numel = int(tensor_or_array.numel())
                if numel == 0:
                    nbytes = 0
                else:
                    max_elem_offset = 0
                    for dim_size, dim_stride in zip(tensor_or_array.shape, tensor_or_array.stride()):
                        if dim_stride < 0:
                            raise ValueError(
                                "Negative-stride MPS tensor views are not supported; "
                                "call .contiguous() before Metal dispatch"
                            )
                        if dim_size > 1:
                            max_elem_offset += (int(dim_size) - 1) * int(dim_stride)
                    nbytes = (max_elem_offset + 1) * elem_size
            return (handle, byte_offset, nbytes, index, True, writable)
        if not tensor_or_array.is_contiguous():
            raise ValueError("Non-contiguous CPU tensor views must be made contiguous before Metal dispatch")
        return (
            int(tensor_or_array.data_ptr()),
            0,
            int(tensor_or_array.numel()) * int(tensor_or_array.element_size()),
            index,
            False,
            writable,
        )

    if hasattr(tensor_or_array, "__array_interface__"):
        iface = tensor_or_array.__array_interface__
        c_contiguous = getattr(getattr(tensor_or_array, "flags", None), "c_contiguous", None)
        if c_contiguous is False or (c_contiguous is None and iface.get("strides") is not None):
            raise ValueError(
                "Non-contiguous NumPy arrays must be made C-contiguous (np.ascontiguousarray) before Metal dispatch"
            )
        return (int(iface["data"][0]), 0, int(tensor_or_array.nbytes), index, False, writable)

    raise TypeError(f"Unsupported buffer argument type: {type(tensor_or_array)}")


def launch_kernel_packed(
    kernel_id: int,
    buf_tuples: list[tuple[int, int, int, int, bool, bool]],
    scalar_tuples: list[tuple[int, int, Any]],
    *,
    grid: tuple[int, int, int],
    threads_per_threadgroup: tuple[int, int, int],
    threadgroup_mem_bytes: int = 0,
    wait: bool = False,
) -> float:
    return float(
        _require_C().launch_kernel_packed(
            int(kernel_id),
            buf_tuples,
            scalar_tuples,
            int(grid[0]),
            int(grid[1]),
            int(grid[2]),
            int(threads_per_threadgroup[0]),
            int(threads_per_threadgroup[1]),
            int(threads_per_threadgroup[2]),
            int(threadgroup_mem_bytes),
            bool(wait),
        )
    )


def launch_kernel(
    kernel_id: int,
    buffers: Sequence[Any],
    scalars: Sequence[Any],
    *,
    grid: tuple[int, int, int],
    threads_per_threadgroup: tuple[int, int, int],
    threadgroup_mem_bytes: int = 0,
    wait: bool = False,
) -> float:
    c = _require_C()
    cfg = c.LaunchConfig()
    cfg.grid_x, cfg.grid_y, cfg.grid_z = int(grid[0]), int(grid[1]), int(grid[2])
    cfg.tg_x, cfg.tg_y, cfg.tg_z = (
        int(threads_per_threadgroup[0]),
        int(threads_per_threadgroup[1]),
        int(threads_per_threadgroup[2]),
    )
    cfg.threadgroup_mem_bytes = int(threadgroup_mem_bytes)
    cfg.wait = bool(wait)
    return float(c.launch_kernel(int(kernel_id), list(buffers), list(scalars), cfg))


__all__ = [
    "MetalGraph",
    "_sync_torch_mps",
    "begin_batch",
    "begin_graph_capture",
    "benchmark_patch_guard_ns",
    "command_batch",
    "compile_kernel",
    "compile_msl_smoke",
    "destroy_graph",
    "device_info",
    "end_batch",
    "end_graph_capture",
    "get_dispatch_count",
    "get_last_kernel_name",
    "graph_command_count",
    "in_batch",
    "in_graph_capture",
    "kernel_max_threads_per_threadgroup",
    "kernel_supports_icb",
    "launch_kernel",
    "make_buffer_arg",
    "make_patch_guard_config",
    "make_scalar_arg",
    "replay_graph",
    "reset_dispatch_count",
    "set_kernel_patch_guard",
    "synchronize",
    "target_spec",
]
