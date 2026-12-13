"""Layer-2 Honeycomb static safety checker for Ascend 950DT (dav-3510) .asc kernels.

Independently verifies every emitted .asc source and optional metadata JSON before
bisheng compilation / NPU execution:
  1. Valid `extern "C" __global__ (__vector__|__cube__|__mix__(...))` entry + `asc_init()`.
  2. UB ceiling:
       - `__simt_vf__`: UB <= 221,184 B (216 KiB) AND `dyn_ubuf_size >= used_ub_bytes`
         whenever `used_ub_bytes > 8,192 B` (default SHMEM_SZ trap guard).
       - `__simd_vf__` / pure vector: UB <= 253,952 B (248 KiB).
  3. Cube SRAM ceilings:
       - L1 (__cbuf__) <= 524,288 B (512 KiB)
       - L0A (__ca__)  <=  65,536 B (64 KiB)
       - L0B (__cb__)  <=  65,536 B (64 KiB)
       - L0C (__cc__)  <= 262,144 B (256 KiB)
  4. Balanced synchronization pairing (zero leaked flags):
       - `asc_sync_notify(src, dst, id)` <-> `asc_sync_wait(src, dst, id)`
       - `asc_lock(pipe, mutex_id)`      <-> `asc_unlock(pipe, mutex_id)`
       - `asc_sync_intra_arrive(pipe, id)` <-> `asc_sync_intra_wait(pipe, id)`
  5. `asc_copy_l12l0b_transpose` strictly forbidden on `float` / `fp32` (b16/b8-only ISA rule),
     and `asc_copy_l0c2ub` under `asc_dual_dst_mode(1)` requires FP32->FP32 (`quant_pre=0`, no cast).
  6. 64-bit GM offset arithmetic (`int64_t`) & 32B UB / 512B L0A/L0B / 1024B L0C alignment checks.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
import sys
from typing import Any

DAV3510_UB_SIMD_CEILING = 253_952
DAV3510_UB_SIMT_CEILING = 221_184
DAV3510_UB_SIMT_DEFAULT_SHMEM = 8_192
DAV3510_L1_CEILING = 524_288
DAV3510_L0A_CEILING = 65_536
DAV3510_L0B_CEILING = 65_536
DAV3510_L0C_CEILING = 262_144

_TYPE_BYTES: dict[str, int] = {
    "char": 1, "int8_t": 1, "uint8_t": 1, "bool": 1,
    "fp8_e4m3fn_t": 1, "fp8_e5m2_t": 1, "hifloat8_t": 1,
    "short": 2, "int16_t": 2, "uint16_t": 2, "half": 2, "bfloat16_t": 2,
    "int": 4, "int32_t": 4, "uint32_t": 4, "float": 4,
    "int64_t": 8, "uint64_t": 8, "double": 8, "float2": 8,
    "float4": 16, "int4": 16, "uint4": 16,
}

_DEFINE_RE = re.compile(r"^\s*#\s*define\s+([A-Za-z_][A-Za-z0-9_]*)(?!\()\s+(.+?)\s*$", re.MULTILINE)
_CONSTEXPR_RE = re.compile(
    r"\b(?:static\s+)?constexpr\s+(?:unsigned\s+|signed\s+)?"
    r"(?:int|long|size_t|int32_t|uint32_t|int64_t|uint64_t)\s+"
    r"([A-Za-z_][A-Za-z0-9_]*)\s*=\s*([^;]+);"
)
_KERNEL_ENTRY_RE = re.compile(
    r"\b__global__\b[^{;]*\b(__vector__|__cube__|__mix__\s*\([^)]*\))[^{;]*\bvoid\s+([A-Za-z_][A-Za-z0-9_]*)\s*\("
)
_SPACE_PTR_CAST_RE = re.compile(
    r"\(\s*(?P<space>__ubuf__|__cbuf__|__ca__|__cb__|__cc__)\s+"
    r"(?P<ty>[A-Za-z_][A-Za-z0-9_]*)\s*\*\s*\)\s*(?P<expr>\([^;{}]+\)|\d+)"
)
_SPACE_ARRAY_RE = re.compile(
    r"\b(?P<space>__ubuf__|__cbuf__|__ca__|__cb__|__cc__)\s+"
    r"(?P<ty>[A-Za-z_][A-Za-z0-9_]*)\s+(?P<name>[A-Za-z_][A-Za-z0-9_]*)"
    r"\s*(?P<dims>(?:\[\s*[^\]]+\s*\])+)\s*;"
)
_PTR_VAR_DECL_RE = re.compile(
    r"\b(?P<space>__gm__|__ubuf__|__cbuf__|__ca__|__cb__|__cc__)\s+"
    r"(?:const\s+)?(?P<ty>[A-Za-z_][A-Za-z0-9_]*)\s*\*\s*(?P<name>[A-Za-z_][A-Za-z0-9_]*)"
)
_SCALAR_VAR_DECL_RE = re.compile(
    r"\b(?P<ty>int32_t|uint32_t|int|int64_t|uint64_t|size_t)\s+"
    r"(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s*(?:=\s*(?P<init>[^;]+))?;"
)


@dataclass(frozen=True)
class AscSafetyReport:
    ok: bool
    kernel_name: str
    core_kind: str
    uses_simt_vf: bool
    uses_simd_vf: bool
    ub_bytes: int
    dyn_ubuf_size: int
    l1_bytes: int
    l0a_bytes: int
    l0b_bytes: int
    l0c_bytes: int
    sync_notify_count: int
    sync_wait_count: int
    lock_count: int
    unlock_count: int
    intra_arrive_count: int
    intra_wait_count: int
    errors: tuple[str, ...]
    warnings: tuple[str, ...]
    unmodeled: tuple[str, ...] = ()

    @property
    def violations(self) -> list[str]:
        return [*self.errors, *self.unmodeled]


def _strip_comments_and_strings(src: str) -> str:
    out: list[str] = []
    i, n = 0, len(src)
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            continue
        if ch == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
            continue
        if ch in ('"', "'"):
            quote = ch
            out.append(" ")
            i += 1
            while i < n and src[i] != quote:
                if src[i] == "\\" and i + 1 < n:
                    i += 2
                else:
                    if src[i] == "\n":
                        out.append("\n")
                    i += 1
            i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _safe_eval_int(expr: str, env: dict[str, int]) -> int | None:
    """Safely evaluate integer arithmetic expressions using ast.parse (no eval, no **)."""
    cleaned = expr.strip()
    if not cleaned:
        return None
    cleaned = re.sub(
        r"\bsizeof\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)",
        lambda m: str(_TYPE_BYTES.get(m.group(1), 4)),
        cleaned,
    )
    cleaned = re.sub(r"\bstatic_cast\s*<[^>]+>\s*\(", "(", cleaned)
    cleaned = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", cleaned)
    cleaned = cleaned.replace("/", "//")
    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError:
        return None

    def _eval(node: ast.AST) -> int | None:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
            return int(node.value)
        if isinstance(node, ast.Name):
            return env.get(node.id)
        if isinstance(node, ast.UnaryOp):
            v = _eval(node.operand)
            if v is None:
                return None
            if isinstance(node.op, ast.UAdd):
                return +v
            if isinstance(node.op, ast.USub):
                return -v
            return None
        if isinstance(node, ast.BinOp):
            l = _eval(node.left)
            r = _eval(node.right)
            if l is None or r is None:
                return None
            if isinstance(node.op, ast.Add):
                return l + r
            if isinstance(node.op, ast.Sub):
                return l - r
            if isinstance(node.op, ast.Mult):
                return l * r
            if isinstance(node.op, ast.FloorDiv) and r != 0:
                return l // r
            if isinstance(node.op, ast.Mod) and r != 0:
                return l % r
            if isinstance(node.op, ast.LShift) and 0 <= r <= 32:
                return l << r
            if isinstance(node.op, ast.RShift) and 0 <= r <= 32:
                return l >> r
            if isinstance(node.op, ast.BitAnd):
                return l & r
            if isinstance(node.op, ast.BitOr):
                return l | r
        return None

    return _eval(tree)


def _extract_constants(clean_src: str) -> dict[str, int]:
    raw_exprs: list[tuple[str, str]] = []
    for m in _DEFINE_RE.finditer(clean_src):
        raw_exprs.append((m.group(1), m.group(2)))
    for m in _CONSTEXPR_RE.finditer(clean_src):
        raw_exprs.append((m.group(1), m.group(2)))
    env: dict[str, int] = {}
    for _ in range(4):
        progressed = False
        for name, expr in raw_exprs:
            if name in env:
                continue
            val = _safe_eval_int(expr, env)
            if val is not None:
                env[name] = val
                progressed = True
        if not progressed:
            break
    return env


def _extract_calls(clean_src: str, func_name: str) -> list[list[str]]:
    calls: list[list[str]] = []
    pat = re.compile(r"\b" + re.escape(func_name) + r"\s*\(")
    for m in pat.finditer(clean_src):
        i = m.end()
        depth = 1
        arg_start = i
        args: list[str] = []
        n = len(clean_src)
        while i < n and depth > 0:
            ch = clean_src[i]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    args.append(clean_src[arg_start:i].strip())
                    break
            elif ch == "," and depth == 1:
                args.append(clean_src[arg_start:i].strip())
                arg_start = i + 1
            i += 1
        if depth == 0:
            calls.append(args)
    return calls


def _normalize_id(expr: str, env: dict[str, int]) -> tuple[str, int | None]:
    val = _safe_eval_int(expr, env)
    if val is not None:
        return (str(val), val)
    compact = re.sub(r"\s+", "", expr)
    compact = re.sub(r"static_cast<[^>]+>\(([^)]+)\)", r"\1", compact)
    return (compact, None)


def check_asc_source(src: str, meta: dict[str, Any] | None = None) -> AscSafetyReport:
    errors: list[str] = []
    warnings: list[str] = []
    clean = _strip_comments_and_strings(src)
    env = _extract_constants(clean)
    meta = meta or {}

    # 1. Entry signature & core kind
    unmodeled: list[str] = []
    entries = list(_KERNEL_ENTRY_RE.finditer(clean))
    entry_m = entries[0] if entries else None
    if len(entries) > 1:
        unmodeled.append("This report supports one Ascend entry per translation unit")
    if not entry_m:
        errors.append("missing valid __global__ (__vector__|__cube__|__mix__) kernel entry signature")
        core_kind = str(meta.get("core_kind", "unknown"))
        kernel_name = str(meta.get("entry_name", "unknown"))
    else:
        if meta.get("entry_name") and meta["entry_name"] != entry_m.group(2):
            errors.append("Ascend entry and launch metadata disagree")
        if meta.get("arch") and meta["arch"] != "dav-3510":
            errors.append("Expected a dav-3510 compilation")
        raw_kind = entry_m.group(1)
        kernel_name = entry_m.group(2)
        if "__cube__" in raw_kind:
            core_kind = "cube"
        elif "__mix__" in raw_kind:
            core_kind = "mix"
        else:
            core_kind = "vector"

    if not re.search(r"\basc_init\s*\(\s*\)", clean):
        errors.append("missing mandatory asc_init() call inside kernel entry")

    uses_simt = bool(re.search(r"\b__simt_vf__\b", clean))
    uses_simd = bool(re.search(r"\b__simd_vf__\b", clean))

    # 2 & 3. Static SRAM footprint + alignment checks
    space_arrays: dict[str, int] = {k: 0 for k in ("__ubuf__", "__cbuf__", "__ca__", "__cb__", "__cc__")}
    space_offsets: dict[str, list[int]] = {k: [] for k in space_arrays}

    for m in _SPACE_ARRAY_RE.finditer(clean):
        sp, ty, dims_str = m.group("space"), m.group("ty"), m.group("dims")
        if ty not in _TYPE_BYTES:
            unmodeled.append(f"Unknown {sp} element type {ty}")
            continue
        eb = _TYPE_BYTES[ty]
        total = eb
        for d in re.findall(r"\[\s*([^\]]+)\s*\]", dims_str):
            dv = _safe_eval_int(d, env)
            if dv is None or dv <= 0:
                unmodeled.append(f"non-constant {sp} array dimension '{d}'")
                total = 0
                break
            total *= dv
        space_arrays[sp] += total

    for m in _SPACE_PTR_CAST_RE.finditer(clean):
        sp, expr = m.group("space"), m.group("expr")
        off = _safe_eval_int(expr, env)
        if off is not None:
            if off < 0:
                errors.append(f"negative {sp} byte offset {off}")
            else:
                space_offsets[sp].append(off)
                if sp == "__ubuf__" and (off % 32) != 0:
                    errors.append(f"UB pointer offset {off} is not 32-byte aligned")
                elif sp in ("__ca__", "__cb__") and (off % 512) != 0:
                    errors.append(f"{sp} pointer offset {off} is not 512-byte aligned")
                elif sp == "__cc__" and (off % 1024) != 0:
                    errors.append(f"L0C (__cc__) pointer offset {off} is not 1024-byte aligned")

    def _estimate_space_bytes(sp: str, meta_key: str) -> int:
        arr_bytes = space_arrays[sp]
        offs = sorted(set(space_offsets[sp]))
        meta_val = int(meta.get(meta_key, 0) or 0)
        off_est = 0
        if offs:
            # Highest static byte offset is a strict lower bound on footprint;
            # only extrapolate stride when metadata does not declare an exact end > offs[-1].
            if meta_val > offs[-1]:
                off_est = offs[-1]
            elif len(offs) >= 2:
                off_est = offs[-1] + (offs[-1] - offs[-2])
            else:
                off_est = offs[-1] + 32
        return max(arr_bytes, off_est, meta_val)

    ub_bytes = _estimate_space_bytes("__ubuf__", "used_ub_bytes")
    l1_bytes = _estimate_space_bytes("__cbuf__", "l1_bytes")
    l0a_bytes = _estimate_space_bytes("__ca__", "l0a_bytes")
    l0b_bytes = _estimate_space_bytes("__cb__", "l0b_bytes")
    l0c_bytes = _estimate_space_bytes("__cc__", "l0c_bytes")
    dyn_ubuf_size = int(meta.get("dyn_ubuf_size", 0) or 0)

    # 2b. Silicon Law #9 (Mixed-VF Prologue Law):
    # Any __global__ entry linking even an unexecuted __simt_vf__ call site compiles with
    # the SIMT prologue (carving 32 KiB at [SHMEM_SZ, SHMEM_SZ + 32 KiB)).
    if uses_simd and uses_simt:
        if ub_bytes > DAV3510_UB_SIMT_CEILING or (
            ub_bytes > DAV3510_UB_SIMT_DEFAULT_SHMEM and dyn_ubuf_size < ub_bytes
        ):
            errors.append(
                f"Silicon Law #9 (Mixed-VF prologue): kernel mixes __simd_vf__ and __simt_vf__ "
                f"(ub={ub_bytes} B, dyn_ubuf_size={dyn_ubuf_size} B); SIMT prologue carves 32 KiB "
                f"and requires UB <= {DAV3510_UB_SIMT_CEILING} B plus DYN_UBUF_SIZE >= UB"
            )
        else:
            warnings.append(
                "Silicon Law #9 (Mixed-VF prologue): mixing __simd_vf__ and __simt_vf__ in one "
                "__global__ triggers the 32 KiB SIMT prologue reserve even on unexecuted branches"
            )

    if uses_simt:
        if ub_bytes > DAV3510_UB_SIMT_CEILING:
            errors.append(
                f"SIMT UB footprint {ub_bytes} B exceeds dav-3510 SIMT ceiling {DAV3510_UB_SIMT_CEILING} B"
            )
        if ub_bytes > DAV3510_UB_SIMT_DEFAULT_SHMEM:
            if dyn_ubuf_size < ub_bytes:
                errors.append(
                    f"SIMT kernel uses {ub_bytes} B UB (> default 8192 B SHMEM_SZ) but "
                    f"metadata dyn_ubuf_size={dyn_ubuf_size} B < {ub_bytes} B "
                    f"(will trap errcode 341 without ACL_RT_LAUNCH_KERNEL_ATTR_DYN_UBUF_SIZE)"
                )
            elif dyn_ubuf_size > DAV3510_UB_SIMT_CEILING:
                errors.append(
                    f"metadata dyn_ubuf_size={dyn_ubuf_size} B exceeds SIMT ceiling {DAV3510_UB_SIMT_CEILING} B"
                )
            elif (dyn_ubuf_size % 32) != 0:
                errors.append(f"metadata dyn_ubuf_size={dyn_ubuf_size} B is not 32-byte aligned")
    else:
        if ub_bytes > DAV3510_UB_SIMD_CEILING:
            errors.append(
                f"SIMD UB footprint {ub_bytes} B exceeds dav-3510 SIMD ceiling {DAV3510_UB_SIMD_CEILING} B"
            )

    if l1_bytes > DAV3510_L1_CEILING:
        errors.append(f"L1 (__cbuf__) footprint {l1_bytes} B exceeds {DAV3510_L1_CEILING} B")
    if l0a_bytes > DAV3510_L0A_CEILING:
        errors.append(f"L0A (__ca__) footprint {l0a_bytes} B exceeds {DAV3510_L0A_CEILING} B")
    if l0b_bytes > DAV3510_L0B_CEILING:
        errors.append(f"L0B (__cb__) footprint {l0b_bytes} B exceeds {DAV3510_L0B_CEILING} B")
    if l0c_bytes > DAV3510_L0C_CEILING:
        errors.append(f"L0C (__cc__) footprint {l0c_bytes} B exceeds {DAV3510_L0C_CEILING} B")

    # 4. Sync flag pairing (notify/wait, lock/unlock, intra_arrive/intra_wait)
    notifies = _extract_calls(clean, "asc_sync_notify")
    waits = _extract_calls(clean, "asc_sync_wait")
    notify_pairs: Counter[tuple[str, str]] = Counter()
    wait_pairs: Counter[tuple[str, str]] = Counter()
    notify_exact: Counter[tuple[str, str, str]] = Counter()
    wait_exact: Counter[tuple[str, str, str]] = Counter()

    for args in notifies:
        if len(args) < 3:
            errors.append(f"malformed asc_sync_notify call with {len(args)} args")
            continue
        p0, p1 = args[0].strip(), args[1].strip()
        id_norm, id_val = _normalize_id(args[2], env)
        if id_val is not None and not (0 <= id_val <= 7):
            errors.append(f"asc_sync_notify event_id {id_val} out of dav-3510 range [0, 7]")
        notify_pairs[(p0, p1)] += 1
        notify_exact[(p0, p1, id_norm)] += 1

    for args in waits:
        if len(args) < 3:
            errors.append(f"malformed asc_sync_wait call with {len(args)} args")
            continue
        p0, p1 = args[0].strip(), args[1].strip()
        id_norm, id_val = _normalize_id(args[2], env)
        if id_val is not None and not (0 <= id_val <= 7):
            errors.append(f"asc_sync_wait event_id {id_val} out of dav-3510 range [0, 7]")
        wait_pairs[(p0, p1)] += 1
        wait_exact[(p0, p1, id_norm)] += 1

    for pair in sorted(set(notify_pairs) | set(wait_pairs)):
        nc, wc = notify_pairs[pair], wait_pairs[pair]
        if nc != wc:
            errors.append(
                f"unbalanced asc_sync_notify/wait for pipe pair ({pair[0]}, {pair[1]}): "
                f"notify={nc}, wait={wc}"
            )
    for key in sorted(set(notify_exact) | set(wait_exact)):
        nc, wc = notify_exact[key], wait_exact[key]
        if nc != wc:
            errors.append(
                f"unbalanced asc_sync_notify/wait for ({key[0]}, {key[1]}, id={key[2]}): "
                f"notify={nc}, wait={wc}"
            )

    locks = _extract_calls(clean, "asc_lock")
    unlocks = _extract_calls(clean, "asc_unlock")
    lock_map: Counter[tuple[str, str]] = Counter()
    unlock_map: Counter[tuple[str, str]] = Counter()
    for args in locks:
        if len(args) < 2:
            errors.append(f"malformed asc_lock call with {len(args)} args")
            continue
        id_norm, id_val = _normalize_id(args[1], env)
        if id_val is not None and not (0 <= id_val <= 31):
            errors.append(f"asc_lock mutex_id {id_val} out of range [0, 31]")
        lock_map[(args[0].strip(), id_norm)] += 1
    for args in unlocks:
        if len(args) < 2:
            errors.append(f"malformed asc_unlock call with {len(args)} args")
            continue
        id_norm, id_val = _normalize_id(args[1], env)
        if id_val is not None and not (0 <= id_val <= 31):
            errors.append(f"asc_unlock mutex_id {id_val} out of range [0, 31]")
        unlock_map[(args[0].strip(), id_norm)] += 1
    for key in sorted(set(lock_map) | set(unlock_map)):
        if lock_map[key] != unlock_map[key]:
            errors.append(
                f"unbalanced asc_lock/unlock for ({key[0]}, mutex={key[1]}): "
                f"lock={lock_map[key]}, unlock={unlock_map[key]}"
            )

    arrives = _extract_calls(clean, "asc_sync_intra_arrive")
    intra_waits = _extract_calls(clean, "asc_sync_intra_wait")
    arrive_ids: Counter[str] = Counter()
    iwait_ids: Counter[str] = Counter()
    for args in arrives:
        if len(args) >= 2:
            arrive_ids[_normalize_id(args[1], env)[0]] += 1
    for args in intra_waits:
        if len(args) >= 2:
            iwait_ids[_normalize_id(args[1], env)[0]] += 1
    for sid in sorted(set(arrive_ids) | set(iwait_ids)):
        if arrive_ids[sid] != iwait_ids[sid]:
            errors.append(
                f"unbalanced asc_sync_intra_arrive/wait for sync_id={sid}: "
                f"arrive={arrive_ids[sid]}, wait={iwait_ids[sid]}"
            )

    # 5. asc_copy_l12l0b_transpose strictly forbidden on float/fp32
    ptr_types: dict[str, tuple[str, str]] = {}
    for m in _PTR_VAR_DECL_RE.finditer(clean):
        ptr_types[m.group("name")] = (m.group("space"), m.group("ty"))

    for args in _extract_calls(clean, "asc_copy_l12l0b_transpose"):
        for idx in range(min(2, len(args))):
            a = args[idx]
            if re.search(r"\bfloat\s*\*", a):
                errors.append(
                    f"forbidden asc_copy_l12l0b_transpose on float/fp32 pointer '{a}' (b16/b8-only on dav-3510)"
                )
                break
            ident_m = re.match(r"^(?:&\s*)?([A-Za-z_][A-Za-z0-9_]*)", a)
            if ident_m and ident_m.group(1) in ptr_types:
                _, ty = ptr_types[ident_m.group(1)]
                if ty == "float":
                    errors.append(
                        f"forbidden asc_copy_l12l0b_transpose on float/fp32 variable '{ident_m.group(1)}' (b16/b8-only on dav-3510)"
                    )
                    break

    # 5b. asc_copy_l0c2ub under asc_dual_dst_mode(1) must stay FP32->FP32 (quant_pre=0, no cast)
    has_dual_dst = bool(re.search(r"\basc_dual_dst_mode\s*\(\s*(?:1|true)\s*\)", clean))
    for args in _extract_calls(clean, "asc_copy_l0c2ub"):
        if not has_dual_dst:
            continue
        dst_arg = args[0] if args else ""
        non_fp32_cast = re.search(
            r"\b(?:bfloat16_t|__bf16|half|float16_t|int8_t|uint8_t|int16_t)\s*\*", dst_arg
        )
        dst_var_bad = False
        ident_m = re.match(r"^(?:&\s*)?([A-Za-z_][A-Za-z0-9_]*)", dst_arg)
        if ident_m and ident_m.group(1) in ptr_types:
            _, ty = ptr_types[ident_m.group(1)]
            if ty != "float":
                dst_var_bad = True
        quant_bad = any(
            re.search(r"\b(?:F322(?:BF16|F16|S8|U8)|DEQ|VDEQ|QUANT)\b", a, re.IGNORECASE)
            or re.search(r"quant_pre\s*=\s*(?!0\b)\S+", a)
            for a in args[2:]
        )
        if non_fp32_cast or dst_var_bad or quant_bad:
            errors.append(
                f"forbidden non-FP32 / quant_pre cast on asc_copy_l0c2ub with asc_dual_dst_mode(1) "
                f"(dst='{dst_arg}'); dav-3510 requires FP32->FP32 handoff with quant_pre=0"
            )

    # 5c. asc_storealign_pack on bfloat16_t/half invokes PK_B16 (16b->8b truncation); require uint32_t* (PK_B32)
    for args in _extract_calls(clean, "asc_storealign_pack"):
        for idx in range(min(2, len(args))):
            a = args[idx]
            if re.search(r"\b(?:bfloat16_t|__bf16|half|float16_t)\s*\*", a):
                errors.append(
                    f"forbidden asc_storealign_pack on 16-bit float pointer '{a}' (triggers PK_B16 16b->8b truncation); cast to uint32_t* for PK_B32"
                )
                break
            ident_m = re.match(r"^(?:&\s*)?([A-Za-z_][A-Za-z0-9_]*)", a)
            if ident_m and ident_m.group(1) in ptr_types:
                _, ty = ptr_types[ident_m.group(1)]
                if ty in ("bfloat16_t", "__bf16", "half", "float16_t"):
                    errors.append(
                        f"forbidden asc_storealign_pack on 16-bit float variable '{ident_m.group(1)}' ({ty}*); cast to uint32_t* for PK_B32"
                    )
                    break

    # 4b. Silicon Law #6: Unconditional ragged/sub-block asc_sync_intra_* in __mix__ kernels
    if core_kind == "mix":
        ragged_if_re = re.compile(
            r"\bif\s*\((?P<cond>[^)]*(?:\bsid_rows\b|\bactual_m\b|\bactual_rows\b|\bvalid_rows\b|"
            r"\btail_rows\b|\bsid\s*==\s*[01]\b|\bsub_block_idx\s*==\s*[01]\b)[^)]*)\)\s*\{"
        )
        for m in ragged_if_re.finditer(clean):
            cond = m.group("cond").strip()
            # Extract balanced brace block for the `if` body
            pos = m.end()
            depth = 1
            while pos < len(clean) and depth > 0:
                if clean[pos] == "{":
                    depth += 1
                elif clean[pos] == "}":
                    depth -= 1
                pos += 1
            body = clean[m.end() : max(m.end(), pos - 1)]
            if re.search(r"\basc_sync_intra_(?:wait|arrive)\s*\(", body):
                # Check if an immediate symmetric `else` block also performs intra sync
                tail = clean[pos:].lstrip()
                has_symmetric_else = False
                if tail.startswith("else"):
                    else_brace = tail.find("{")
                    if else_brace != -1:
                        epos = else_brace + 1
                        edepth = 1
                        while epos < len(tail) and edepth > 0:
                            if tail[epos] == "{":
                                edepth += 1
                            elif tail[epos] == "}":
                                edepth -= 1
                            epos += 1
                        else_body = tail[else_brace + 1 : max(else_brace + 1, epos - 1)]
                        if re.search(r"\basc_sync_intra_(?:wait|arrive)\s*\(", else_body):
                            has_symmetric_else = True
                if not has_symmetric_else:
                    errors.append(
                        f"Silicon Law #6 (ragged __mix__ deadlock): asc_sync_intra_* gated inside "
                        f"conditional 'if ({cond})' without symmetric else; both sid in {{0,1}} "
                        f"must execute intra sync unconditionally when actual_m <= BM/2"
                    )

    # 5d. Silicon Law #8: NZ(16) 4x16 row-disjoint reduction check (forbid whole-64-lane reduce)
    nz16_active = (
        meta.get("enable_nz2nd") is False
        or meta.get("nz16_ub_layout") is True
        or str(meta.get("ub_layout", "")).upper() == "NZ"
        or bool(re.search(r"\b(?:enable_nz2nd|nz2nd)\s*=\s*false\b", src))
    )
    if not nz16_active:
        for args in _extract_calls(clean, "asc_copy_l0c2ub"):
            # CANN 9.3.0 15-arg asc_copy_l0c2ub trailing flags are (enable_nz2nd, enable_nz2dn, enable_clip_relu_pre)
            if len(args) >= 13:
                nz2nd_arg = args[-3].strip()
                if re.fullmatch(r"false|0|NZ_NATIVE|ASC_NZ_NATIVE", nz2nd_arg, re.IGNORECASE):
                    nz16_active = True
                    break
            elif len(args) >= 8:
                if re.fullmatch(r"false|NZ_NATIVE|ASC_NZ_NATIVE", args[-1].strip(), re.IGNORECASE):
                    nz16_active = True
                    break
    if nz16_active and uses_simd:
        bad_whole_reduces = (
            _extract_calls(clean, "asc_reduce_max")
            + _extract_calls(clean, "asc_reduce_sum")
            + _extract_calls(clean, "asc_vcmax")
            + _extract_calls(clean, "asc_vcadd")
        )
        if bad_whole_reduces:
            errors.append(
                "Silicon Law #8 (NZ(16) 4x16 row-mixing): whole-vector asc_reduce_{max,sum} "
                "under enable_nz2nd=false mixes 4 rows inside one 64-lane vector_float; "
                "use row-disjoint 16-lane reduce_{max,sum}_4x16"
            )

    # 5e. Bare __simd_vf__ / __simt_vf__ invocation check: VF entry symbols must be
    # launched via `asc_vf_call<vf_name>(...)`, never called as bare scalar C++ functions.
    vf_defs: dict[str, str] = {}
    vf_def_re = re.compile(
        r"\b(?P<kind>__simd_vf__|__simt_vf__)\b[^{;]*?\bvoid\s+(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s*\("
    )
    for m in vf_def_re.finditer(clean):
        vf_defs[m.group("name")] = m.group("kind")
    if entry_m and vf_defs:
        # Inspect body starting after the __global__ entry signature
        entry_body = clean[entry_m.end():]
        for vf_name, vf_kind in sorted(vf_defs.items()):
            for cm in re.finditer(r"(?<![A-Za-z0-9_<>])" + re.escape(vf_name) + r"\s*\(", entry_body):
                prefix = entry_body[max(0, cm.start() - 24):cm.start()]
                if not re.search(r"asc_vf_call\s*<\s*$", prefix):
                    errors.append(
                        f"bare call to {vf_kind} symbol '{vf_name}(...)' inside __global__ entry; "
                        f"dav-3510 requires asc_vf_call<{vf_name}>(...)"
                    )
                    break

    # 5f. CANN 9.3.0 L2 cache mode enum domain check (c_api/defs/enum.h):
    #   asc_store_l2_cache_mode valid codes: {0, 1, 2, 4, 12} (5 is out-of-domain!)
    #   asc_load_l2_cache_mode  valid codes: {0, 1, 2, 4, 5, 6}
    valid_store_l2 = {0, 1, 2, 4, 12}
    valid_load_l2 = {0, 1, 2, 4, 5, 6}
    for m in re.finditer(
        r"(?:static_cast\s*<\s*asc_store_l2_cache_mode\s*>|\(\s*asc_store_l2_cache_mode\s*\))\s*\(\s*([^)]+)\)",
        clean,
    ):
        val = _safe_eval_int(m.group(1), env)
        if val is not None and val not in valid_store_l2:
            errors.append(
                f"out-of-domain asc_store_l2_cache_mode({val}); valid CANN 9.3.0 codes are "
                f"{sorted(valid_store_l2)} (use asc_store_l2_cache_mode::NOTALLOC_CLEAN=4)"
            )
    for m in re.finditer(
        r"(?:static_cast\s*<\s*asc_load_l2_cache_mode\s*>|\(\s*asc_load_l2_cache_mode\s*\))\s*\(\s*([^)]+)\)",
        clean,
    ):
        val = _safe_eval_int(m.group(1), env)
        if val is not None and val not in valid_load_l2:
            errors.append(
                f"out-of-domain asc_load_l2_cache_mode({val}); valid CANN 9.3.0 codes are "
                f"{sorted(valid_load_l2)}"
            )

    # 6. 64-bit GM offset arithmetic check
    gm_ptrs = {name for name, (sp, _) in ptr_types.items() if sp == "__gm__"}
    i32_vars: dict[str, str] = {}
    i64_vars: set[str] = set()
    for m in _SCALAR_VAR_DECL_RE.finditer(clean):
        ty, name, init = m.group("ty"), m.group("name"), m.group("init") or ""
        if ty in ("int64_t", "uint64_t", "size_t"):
            i64_vars.add(name)
        else:
            i32_vars[name] = init

    for gm in sorted(gm_ptrs):
        for m in re.finditer(r"\b" + re.escape(gm) + r"\s*\+\s*([^,;)\]]+)", clean):
            off_expr = m.group(1).strip()
            if "*" in off_expr and not re.search(r"\b(int64_t|uint64_t|size_t)\b", off_expr):
                toks = set(re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\b", off_expr))
                if not (toks & i64_vars):
                    errors.append(
                        f"32-bit GM offset arithmetic '{gm} + {off_expr}' risks overflow >2 GiB; use int64_t"
                    )
            else:
                ident_m = re.fullmatch(r"([A-Za-z_][A-Za-z0-9_]*)", off_expr)
                if ident_m and ident_m.group(1) in i32_vars:
                    init = i32_vars[ident_m.group(1)]
                    if "*" in init and not re.search(r"\b(int64_t|uint64_t|size_t)\b", init):
                        errors.append(
                            f"GM pointer '{gm}' indexed by 32-bit multiplied variable '{ident_m.group(1)} = {init}'; use int64_t"
                        )

    return AscSafetyReport(
        ok=not errors and not unmodeled,
        unmodeled=tuple(unmodeled),
        kernel_name=kernel_name,
        core_kind=core_kind,
        uses_simt_vf=uses_simt,
        uses_simd_vf=uses_simd,
        ub_bytes=ub_bytes,
        dyn_ubuf_size=dyn_ubuf_size,
        l1_bytes=l1_bytes,
        l0a_bytes=l0a_bytes,
        l0b_bytes=l0b_bytes,
        l0c_bytes=l0c_bytes,
        sync_notify_count=len(notifies),
        sync_wait_count=len(waits),
        lock_count=len(locks),
        unlock_count=len(unlocks),
        intra_arrive_count=len(arrives),
        intra_wait_count=len(intra_waits),
        errors=tuple(errors),
        warnings=tuple(warnings),
    )


def check_compiled_kernel(ck: Any) -> AscSafetyReport:
    """Inspect the source and metadata of a compiled kernel or trace entry."""
    comp = getattr(ck, "compile_output", None)
    asc_src = getattr(ck, "asc_source", None)
    if asc_src is None and comp is not None:
        asc_src = getattr(comp, "asc_source", "")
    meta = getattr(ck, "metadata", None)
    if meta is None and comp is not None:
        meta = getattr(comp, "metadata", None)
    return check_asc_source(str(asc_src or ""), meta if isinstance(meta, dict) else None)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Layer-2 Honeycomb static safety checker for Ascend 950DT .asc kernels")
    ap.add_argument("asc_file", type=Path, help="Path to emitted .asc file")
    ap.add_argument("--meta", type=Path, default=None, help="Optional metadata JSON path")
    ap.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON report")
    args = ap.parse_args(argv)

    src = args.asc_file.read_text(encoding="utf-8")
    meta = json.loads(args.meta.read_text(encoding="utf-8")) if args.meta else None
    rep = check_asc_source(src, meta)

    if args.as_json:
        print(json.dumps(asdict(rep), indent=2))
    else:
        status = "PASS" if rep.ok else ("FAIL" if rep.errors else "ABSTAIN")
        print(
            f"[{status}] {rep.kernel_name} ({rep.core_kind}, simt={rep.uses_simt_vf}, simd={rep.uses_simd_vf}) "
            f"UB={rep.ub_bytes}B (dyn={rep.dyn_ubuf_size}B) L1={rep.l1_bytes}B L0C={rep.l0c_bytes}B "
            f"sync={rep.sync_notify_count}/{rep.sync_wait_count} lock={rep.lock_count}/{rep.unlock_count}"
        )
        for w in rep.warnings:
            print(f"  WARN: {w}")
        for reason in rep.unmodeled:
            print(f"  ABSTAIN: {reason}")
        for e in rep.errors:
            print(f"  ERROR: {e}")
    return 0 if rep.ok else (1 if rep.errors else 2)


if __name__ == "__main__":
    sys.exit(main())
