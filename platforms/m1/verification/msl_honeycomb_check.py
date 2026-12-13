"""Layer-2 Honeycomb-style static safety checker for emitted Apple M1 Metal (MSL) kernels.

Checks final generated MSL output independently of compiler passes, per kernel entry:
  1. Valid Metal `kernel void <name>(...)` signature and explicit `device`/`constant`/`threadgroup`
     address-space qualifiers on every `[[buffer(...)]]` pointer parameter.
  2. Static threadgroup SRAM budget <= 32,768 B per kernel (Apple M1 Max hard limit), expanding
     `#define` / `constexpr` integer expressions via safe integer AST (no `eval`, no `**`),
     handling comma-separated multi-declarator statements.
  3. Vector pointer casts (`float4*`, `int4*`, `uint4*` -> >= 16 B; `half4*` -> >= 8 B) on
     threadgroup buffers and their pointer aliases require matching `alignas(...)`.
  4. No `threadgroup_barrier(...)` inside thread-dependent conditional branches (`if`/`else`,
     braced or braceless, including `tenon_tid` / `tenon_sgid` / `tid` / `lane` / `simd_lane_id`).
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
import re

M1_TG_HARD_LIMIT_BYTES = 32768
M1_TG_OCCUPANCY_CLIFF_BYTES = 16384

_TYPE_BYTES: dict[str, int] = {
    "char": 1,
    "uchar": 1,
    "int8_t": 1,
    "uint8_t": 1,
    "bool": 1,
    "short": 2,
    "ushort": 2,
    "int16_t": 2,
    "uint16_t": 2,
    "half": 2,
    "bfloat": 2,
    "int": 4,
    "uint": 4,
    "int32_t": 4,
    "uint32_t": 4,
    "float": 4,
    "half2": 4,
    "long": 8,
    "ulong": 8,
    "int64_t": 8,
    "uint64_t": 8,
    "float2": 8,
    "half4": 8,
    "float4": 16,
    "int4": 16,
    "uint4": 16,
    "tenon_wf": 16,
}

_VEC_MIN_ALIGN: dict[str, int] = {
    "float4": 16,
    "int4": 16,
    "uint4": 16,
    "half4": 8,
}

_DEFINE_RE = re.compile(r"^\s*#\s*define\s+([A-Za-z_][A-Za-z0-9_]*)(?!\()\s+(.+?)\s*$", re.MULTILINE)
_CONSTEXPR_STMT_RE = re.compile(
    r"\b(?:static\s+)?(?:constexpr|constant)\s+(?:unsigned\s+|signed\s+)?"
    r"(?:int|uint|long|ulong|size_t|int32_t|uint32_t|int64_t|uint64_t)\s+"
    r"([^;]+);"
)
_BARRIER_CALL_RE = re.compile(r"\bthreadgroup_barrier\s*\(")
_KERNEL_HDR_RE = re.compile(r"\bkernel\s+void\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(")
_TG_STMT_RE = re.compile(
    r"(?:alignas\s*\(\s*(?P<align_val>\d+)\s*\)\s*)?"
    r"\bthreadgroup\s+(?P<ty>[A-Za-z_][A-Za-z0-9_]*)\s+"
    r"(?P<decls>[A-Za-z_][A-Za-z0-9_]*\s*(?:\[\s*[^\]]+\s*\])+"
    r"(?:\s*,\s*[A-Za-z_][A-Za-z0-9_]*\s*(?:\[\s*[^\]]+\s*\])+)*)\s*;"
)
_TG_DECL_ITEM_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*((?:\[\s*[^\]]+\s*\])+)")
_TG_ALIAS_RE = re.compile(
    r"\b(?:const\s+)?threadgroup\s+(?:const\s+)?[A-Za-z_][A-Za-z0-9_]*\s*\*\s*"
    r"([A-Za-z_][A-Za-z0-9_]*)\s*=\s*([A-Za-z_][A-Za-z0-9_]*)\b"
)
_CPP_VEC_CAST_RE = re.compile(
    r"reinterpret_cast\s*<\s*(?:const\s+)?threadgroup\s+(?:const\s+)?"
    r"(?P<vty>float4|int4|uint4|half4)\s*\*\s*>\s*\(\s*(?:&\s*)?(?P<name>[A-Za-z_][A-Za-z0-9_]*)"
)
_C_VEC_CAST_RE = re.compile(
    r"\(\s*(?:const\s+)?threadgroup\s+(?:const\s+)?"
    r"(?P<vty>float4|int4|uint4|half4)\s*\*\s*\)\s*\(?\s*(?:&\s*)?(?P<name>[A-Za-z_][A-Za-z0-9_]*)"
)
_THREAD_DEP_IDENT_RE = re.compile(
    r"\b(?:tid|lid|lane|tenon_tid|tenon_sgid|simd_lane_id|"
    r"thread_position_in_threadgroup|thread_index_in_threadgroup|"
    r"simdgroup_index_in_threadgroup)\b"
)


@dataclass(frozen=True)
class MslSafetyReport:
    ok: bool
    static_tg_bytes: int
    exceeds_occupancy_cliff: bool
    barrier_count: int
    errors: tuple[str, ...]
    warnings: tuple[str, ...]
    unmodeled: tuple[str, ...] = ()


def _strip_comments_and_strings(src: str) -> str:
    """Remove // comments, /* */ comments, and string/char literals while preserving newlines."""
    out: list[str] = []
    i = 0
    n = len(src)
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
                    continue
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _eval_int_ast(node: ast.AST) -> int | None:
    if isinstance(node, ast.Expression):
        return _eval_int_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return int(node.value)
    if isinstance(node, ast.UnaryOp):
        v = _eval_int_ast(node.operand)
        if v is None:
            return None
        if isinstance(node.op, ast.UAdd):
            return +v
        if isinstance(node.op, ast.USub):
            return -v
        return None
    if isinstance(node, ast.BinOp):
        lhs = _eval_int_ast(node.left)
        rhs = _eval_int_ast(node.right)
        if lhs is None or rhs is None:
            return None
        if isinstance(node.op, ast.Add):
            return lhs + rhs
        if isinstance(node.op, ast.Sub):
            return lhs - rhs
        if isinstance(node.op, ast.Mult):
            return lhs * rhs
        if isinstance(node.op, (ast.FloorDiv, ast.Div)):
            return (lhs // rhs) if rhs != 0 else None
        if isinstance(node.op, ast.Mod):
            return (lhs % rhs) if rhs != 0 else None
        if isinstance(node.op, ast.LShift) and 0 <= rhs <= 30:
            return lhs << rhs
        if isinstance(node.op, ast.RShift) and 0 <= rhs <= 30:
            return lhs >> rhs
        return None
    return None


def _parse_int_expr(expr: str, int_env: dict[str, int]) -> int | None:
    s = expr.strip()
    if not s or "**" in s:
        return None
    # Strip C/MSL scalar casts like uint(X), int(X), ulong(X) and integer suffixes (16u, 4ul).
    s = re.sub(r"\b(?:u?int|u?long|size_t)\s*\(", "(", s)
    s = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", s)
    # Substitute known macro/constexpr identifiers (fixed-point bounded to 8 rounds).
    for _ in range(8):
        changed = False
        def _repl(m: re.Match[str]) -> str:
            nonlocal changed
            ident = m.group(0)
            if ident in int_env:
                changed = True
                return f"({int_env[ident]})"
            return ident
        s = re.sub(r"\b[A-Za-z_][A-Za-z0-9_]*\b", _repl, s)
        if not changed:
            break
    if re.search(r"\b[A-Za-z_][A-Za-z0-9_]*\b", s) or "**" in s:
        return None
    try:
        tree = ast.parse(s, mode="eval")
    except SyntaxError:
        return None
    return _eval_int_ast(tree)


def _extract_constexpr_pairs(text: str) -> list[tuple[str, str]]:
    """Parse single or comma-separated `constexpr int a = 1, b = 2;` declarators."""
    pairs: list[tuple[str, str]] = []
    for m in _CONSTEXPR_STMT_RE.finditer(text):
        decls = m.group(1)
        items: list[str] = []
        cur: list[str] = []
        depth = 0
        for ch in decls:
            if ch in "([<":
                depth += 1
            elif ch in ")]>":
                depth = max(0, depth - 1)
            if ch == "," and depth == 0:
                items.append("".join(cur).strip())
                cur = []
            else:
                cur.append(ch)
        if cur:
            items.append("".join(cur).strip())
        for item in items:
            eq = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+)$", item)
            if eq:
                pairs.append((eq.group(1), eq.group(2).strip()))
    return pairs


def _extract_constants(clean_src: str) -> tuple[dict[str, int], dict[str, str]]:
    raw_defs: list[tuple[str, str]] = []
    type_macros: dict[str, str] = {}
    for m in _DEFINE_RE.finditer(clean_src):
        name, val = m.group(1), m.group(2).strip()
        if val in _TYPE_BYTES:
            type_macros[name] = val
        else:
            raw_defs.append((name, val))
    raw_defs.extend(_extract_constexpr_pairs(clean_src))

    int_env: dict[str, int] = {}
    for _ in range(8):
        progressed = False
        for name, expr in raw_defs:
            if name in int_env:
                continue
            val = _parse_int_expr(expr, int_env)
            if val is not None:
                int_env[name] = val
                progressed = True
        if not progressed:
            break
    return int_env, type_macros


def _find_matching(src: str, start: int, open_ch: str, close_ch: str) -> int:
    depth = 1
    i = start + 1
    n = len(src)
    while i < n and depth > 0:
        if src[i] == open_ch:
            depth += 1
        elif src[i] == close_ch:
            depth -= 1
        i += 1
    return i - 1 if depth == 0 else -1


def _extract_kernels(clean_src: str) -> list[tuple[str, str, str]]:
    """Return list of (kernel_name, params_str, body_str) for each kernel void entry."""
    kernels: list[tuple[str, str, str]] = []
    for m in _KERNEL_HDR_RE.finditer(clean_src):
        name = m.group(1)
        lparen = m.end() - 1
        rparen = _find_matching(clean_src, lparen, "(", ")")
        if rparen < 0:
            continue
        params = clean_src[lparen + 1 : rparen]
        lbrace = clean_src.find("{", rparen + 1)
        if lbrace < 0:
            continue
        rbrace = _find_matching(clean_src, lbrace, "{", "}")
        if rbrace < 0:
            continue
        kernels.append((name, params, clean_src[lbrace + 1 : rbrace]))
    return kernels


def _skip_ws(src: str, i: int) -> int:
    n = len(src)
    while i < n and src[i].isspace():
        i += 1
    return i


def _extract_stmt_span(src: str, start: int) -> tuple[str, int]:
    """Extract a single braced block or semicolon-terminated statement starting at `start`."""
    i = _skip_ws(src, start)
    n = len(src)
    if i >= n:
        return "", n
    if src[i] == "{":
        end = _find_matching(src, i, "{", "}")
        if end < 0:
            return src[i:], n
        return src[i + 1 : end], end + 1
    # Single braceless statement (handle nested for/if parens before ';')
    j = i
    while j < n:
        if src[j] == "(":
            end_p = _find_matching(src, j, "(", ")")
            j = (end_p + 1) if end_p >= 0 else n
            continue
        if src[j] == "{":
            end_b = _find_matching(src, j, "{", "}")
            return src[i : (end_b + 1 if end_b >= 0 else n)], (end_b + 1 if end_b >= 0 else n)
        if src[j] == ";":
            return src[i : j + 1], j + 1
        j += 1
    return src[i:], n


def _check_kernel_buffer_params(kname: str, params: str, errors: list[str]) -> None:
    """Verify every pointer parameter carrying [[buffer(...)]] has a Metal address-space qualifier."""
    # Split top-level comma-separated parameters
    parts: list[str] = []
    cur: list[str] = []
    depth = 0
    for ch in params:
        if ch in "([<":
            depth += 1
        elif ch in ")]>":
            depth = max(0, depth - 1)
        if ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        parts.append("".join(cur).strip())

    for p in parts:
        if not p or "[[buffer(" not in p:
            continue
        if "*" in p and not re.search(r"\b(?:device|constant|threadgroup)\b", p):
            errors.append(
                f"Kernel '{kname}' buffer pointer parameter lacks Metal address-space qualifier (device/constant/threadgroup): `{p}`."
            )


def _check_divergent_barriers(kname: str, body: str, errors: list[str]) -> None:
    """Check if `threadgroup_barrier(...)` occurs inside any thread-dependent `if` or `else` branch."""
    for m in re.finditer(r"\bif\s*\(", body):
        lparen = m.end() - 1
        rparen = _find_matching(body, lparen, "(", ")")
        if rparen < 0:
            continue
        cond = body[lparen + 1 : rparen]
        if not _THREAD_DEP_IDENT_RE.search(cond):
            continue
        then_body, after_then = _extract_stmt_span(body, rparen + 1)
        if _BARRIER_CALL_RE.search(then_body):
            errors.append(
                f"Kernel '{kname}': potential divergent threadgroup_barrier inside thread-dependent `if ({cond.strip()})`."
            )
        nxt = _skip_ws(body, after_then)
        if body[nxt : nxt + 4] == "else" and (nxt + 4 >= len(body) or not (body[nxt + 4].isalnum() or body[nxt + 4] == "_")):
            else_body, _ = _extract_stmt_span(body, nxt + 4)
            if _BARRIER_CALL_RE.search(else_body):
                errors.append(
                    f"Kernel '{kname}': potential divergent threadgroup_barrier inside `else` of thread-dependent `if ({cond.strip()})`."
                )


def verify_msl_safety(msl_source: str, *, expected_entry: str | None = None) -> MslSafetyReport:
    clean = _strip_comments_and_strings(msl_source)
    int_env, type_macros = _extract_constants(clean)
    kernels = _extract_kernels(clean)

    errors: list[str] = []
    warnings: list[str] = []
    unmodeled: list[str] = []
    if expected_entry and [k[0] for k in kernels] != [expected_entry]:
        errors.append(f"Expected a single Metal entry named {expected_entry}")
    if not kernels:
        errors.append("Missing valid Metal `kernel void <name>(...)` entry point.")
        return MslSafetyReport(
            ok=False,
            static_tg_bytes=0,
            exceeds_occupancy_cliff=False,
            barrier_count=0,
            errors=tuple(errors),
            warnings=tuple(warnings),
        )

    max_tg_bytes = 0
    total_barriers = 0

    for kname, params, body in kernels:
        _check_kernel_buffer_params(kname, params, errors)

        # Kernel-local constexpr constants (supports comma-separated declarators & chained expressions)
        local_env = dict(int_env)
        local_pairs = _extract_constexpr_pairs(body)
        for _ in range(4):
            progressed = False
            for cname, cexpr in local_pairs:
                if cname in local_env:
                    continue
                v = _parse_int_expr(cexpr, local_env)
                if v is not None:
                    local_env[cname] = v
                    progressed = True
            if not progressed:
                break

        # 1. Static threadgroup SRAM budget + alignas tracking (per kernel, multi-declarator aware)
        kernel_tg_bytes = 0
        tg_align: dict[str, int] = {}
        for stmt_m in _TG_STMT_RE.finditer(body):
            raw_ty = stmt_m.group("ty")
            ty = type_macros.get(raw_ty, raw_ty)
            elem_bytes = _TYPE_BYTES.get(ty)
            if elem_bytes is None:
                unmodeled.append(f"Kernel '{kname}': unknown threadgroup element type '{raw_ty}'.")
                continue
            declared_align = int(stmt_m.group("align_val")) if stmt_m.group("align_val") else elem_bytes
            for item_m in _TG_DECL_ITEM_RE.finditer(stmt_m.group("decls")):
                buf_name = item_m.group(1)
                dims_str = item_m.group(2)
                elems = 1
                valid_dims = True
                for dim_m in re.finditer(r"\[\s*([^\]]+)\s*\]", dims_str):
                    dim_val = _parse_int_expr(dim_m.group(1), local_env)
                    if dim_val is None or dim_val <= 0:
                        errors.append(
                            f"Kernel '{kname}': non-constant or invalid threadgroup dimension '{dim_m.group(1)}' on '{buf_name}'."
                        )
                        valid_dims = False
                        break
                    elems *= dim_val
                if valid_dims:
                    kernel_tg_bytes += elems * elem_bytes
                tg_align[buf_name] = max(tg_align.get(buf_name, 0), declared_align)

        # Propagate alignment to local threadgroup pointer aliases (`threadgroup float* k_sw = k_sm;`)
        for alias_m in _TG_ALIAS_RE.finditer(body):
            alias, base = alias_m.group(1), alias_m.group(2)
            if base in tg_align:
                tg_align[alias] = tg_align[base]

        max_tg_bytes = max(max_tg_bytes, kernel_tg_bytes)
        if kernel_tg_bytes > M1_TG_HARD_LIMIT_BYTES:
            errors.append(
                f"Kernel '{kname}': static threadgroup SRAM {kernel_tg_bytes} B exceeds Apple M1 Max 32 KB hard limit ({M1_TG_HARD_LIMIT_BYTES} B)."
            )
        elif kernel_tg_bytes > M1_TG_OCCUPANCY_CLIFF_BYTES:
            warnings.append(
                f"Kernel '{kname}': static threadgroup SRAM {kernel_tg_bytes} B crosses 16 KB occupancy cliff ({M1_TG_OCCUPANCY_CLIFF_BYTES} B)."
            )

        # 2. Vector cast alignment check on threadgroup buffers & aliases
        for pat in (_CPP_VEC_CAST_RE, _C_VEC_CAST_RE):
            for cast_m in pat.finditer(body):
                vty = cast_m.group("vty")
                buf_name = cast_m.group("name")
                req_align = _VEC_MIN_ALIGN[vty]
                if buf_name in tg_align and tg_align[buf_name] < req_align:
                    errors.append(
                        f"Kernel '{kname}': {req_align}-byte `{vty}*` cast on threadgroup buffer '{buf_name}' "
                        f"with alignment {tg_align[buf_name]} B (< {req_align} B); add alignas({req_align})."
                    )

        # 3. Divergent barrier structural check
        total_barriers += len(_BARRIER_CALL_RE.findall(body))
        _check_divergent_barriers(kname, body, errors)

    return MslSafetyReport(
        ok=not errors and not unmodeled,
        unmodeled=tuple(unmodeled),
        static_tg_bytes=max_tg_bytes,
        exceeds_occupancy_cliff=max_tg_bytes > M1_TG_OCCUPANCY_CLIFF_BYTES,
        barrier_count=total_barriers,
        errors=tuple(errors),
        warnings=tuple(warnings),
    )
