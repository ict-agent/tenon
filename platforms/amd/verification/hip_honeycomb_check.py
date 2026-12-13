"""Layer-2 Honeycomb-style static safety & ISA audit for AMD CDNA2/CDNA3 (HIP + AMDGCN).

Checks resources and instructions in HIP and AMDGCN assembly.
Synchronization is outside this resource check.
  1. LDS hard ceiling <= 65,536 B (64 KiB on gfx90a/gfx942) + 32,768 B (32 KiB)
     2-WGP occupancy cliff flag.
  2. Zero scratch / register spills (`private_segment_fixed_size == 0`,
     `vgpr_spill_count == 0`, `sgpr_spill_count == 0`).
  3. CDNA2/CDNA3 architectural register limits (`vgpr_count <= 256`,
     `sgpr_count <= 104`, `vgpr_count + agpr_count <= 512`).
  4. Global memory writeback instruction presence (`global_store|buffer_store|flat_store|atomic`).
  5. Architecture-legal ISA guard (no CDNA3-only FP8/transpose instructions on `gfx90a`).
"""

from __future__ import annotations

import re
from typing import Any

from amdgcn_sync_verify import parse_asm_resource_metadata

CDNA_LDS_HARD_LIMIT_BYTES = 65536
CDNA_LDS_OCCUPANCY_CLIFF = 32768
CDNA_MAX_VGPRS = 256
CDNA_MAX_SGPRS = 104
CDNA_MAX_COMBINED_VAGPRS = 512

_ASM_WRITEBACK_RE = re.compile(
    r"\b(?:global_store|buffer_store|flat_store|global_atomic|buffer_atomic|flat_atomic)[A-Za-z0-9_]*\b"
)
_ASM_FORBIDDEN_GFX90A_RE = re.compile(
    r"\b(?:v_mfma_f32_\d+x\d+x\d+_f8f8|v_mfma_f32_\d+x\d+x\d+_fp8|ds_read_tr\d+)[A-Za-z0-9_]*\b"
)
_HIP_VEC16_CAST_RE = re.compile(
    r"reinterpret_cast<\s*(?:const\s+)?(?:float4|uint4|int4|double2)\s*\*>"
)
_HIP_ALIGN_RE = re.compile(r"\b(?:alignas|__align__)\s*\(\s*(\d+)\s*\)")
_HIP_SHARED_RE = re.compile(r"\b__shared__\b")


def _strip_hip_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), src, flags=re.DOTALL)
    return re.sub(r"//[^\n]*", "", src)


def check_hip_and_asm(
    hip_source: str,
    asm_text: str,
    *,
    arch: str = "gfx942",
    dynamic_lds_bytes: int = 0,
    expected_entry: str | None = None,
) -> dict[str, Any]:
    """Run Layer-2 Honeycomb/AMDGCN audit on emitted HIP and AMDGCN `.s`."""
    # Limit this check to the current listing. A historical certificate is not
    # evidence for a separate compilation, even if the entry names coincide.
    assembly = re.sub(r"(?m)(?://|;).*?$", "", asm_text)
    meta = parse_asm_resource_metadata(assembly)
    static_lds = int(meta.get("lds_size", 0))
    total_lds = static_lds + max(0, int(dynamic_lds_bytes))
    vgpr = int(meta.get("vgpr_count", 0))
    agpr = int(meta.get("agpr_count", 0))
    sgpr = int(meta.get("sgpr_count", 0))
    priv_size = int(meta.get("private_segment_fixed_size", 0))
    vgpr_spill = int(meta.get("vgpr_spill_count", 0))
    sgpr_spill = int(meta.get("sgpr_spill_count", 0))
    scratch_free = meta["scratch_free"]

    violations: list[str] = []
    warnings: list[str] = []

    unmodeled = [f"Missing AMDGCN metadata: {x}" for x in meta["missing_fields"]]
    if type(dynamic_lds_bytes) is not int or dynamic_lds_bytes < 0:
        violations.append("Invalid dynamic LDS allocation")
    if not hip_source.strip():
        violations.append("Missing generated HIP")
    if expected_entry:
        symbol = re.escape(expected_entry)
        if not re.search(r"\bvoid\s+" + symbol + r"\s*\(", _strip_hip_comments(hip_source)):
            violations.append("HIP entry differs from the requested kernel")
        entries = re.findall(r"(?m)^\s*\.amdhsa_kernel\s+([\w.$]+)", assembly)
        if not entries:
            unmodeled.append("No AMDHSA kernel descriptor")
        elif entries != [expected_entry]:
            violations.append("Expected one AMDHSA descriptor for the requested kernel")
    if not assembly.strip():
        violations.append("Empty AMDGCN assembly output")

    if total_lds > CDNA_LDS_HARD_LIMIT_BYTES:
        violations.append(
            f"Total LDS {total_lds} B (static={static_lds} + dynamic={dynamic_lds_bytes}) "
            f"exceeds CDNA 64 KiB limit ({CDNA_LDS_HARD_LIMIT_BYTES} B)"
        )
    elif total_lds > CDNA_LDS_OCCUPANCY_CLIFF:
        warnings.append(
            f"Total LDS {total_lds} B crosses CDNA 32 KiB ({CDNA_LDS_OCCUPANCY_CLIFF} B) occupancy cliff"
        )

    if priv_size or vgpr_spill or sgpr_spill:
        violations.append(
            f"Non-zero scratch/register spill detected: private_segment={priv_size} B, "
            f"vgpr_spill={vgpr_spill}, sgpr_spill={sgpr_spill}"
        )

    if vgpr > CDNA_MAX_VGPRS:
        violations.append(f"VGPR count {vgpr} exceeds CDNA limit {CDNA_MAX_VGPRS}")
    if sgpr > CDNA_MAX_SGPRS:
        violations.append(f"SGPR count {sgpr} exceeds CDNA limit {CDNA_MAX_SGPRS}")
    if (vgpr + agpr) > CDNA_MAX_COMBINED_VAGPRS:
        violations.append(
            f"Combined VGPR+AGPR count {vgpr + agpr} exceeds CDNA limit {CDNA_MAX_COMBINED_VAGPRS}"
        )

    if assembly.strip() and not _ASM_WRITEBACK_RE.search(assembly):
        violations.append("Missing AMDGCN global/buffer/flat writeback instruction in assembly")

    if arch == "gfx90a":
        bad_isa = _ASM_FORBIDDEN_GFX90A_RE.findall(asm_text)
        if bad_isa:
            violations.append(f"Forbidden CDNA3-only instructions on gfx90a: {sorted(set(bad_isa))}")

    cleaned_hip = _strip_hip_comments(hip_source or "")
    if _HIP_SHARED_RE.search(cleaned_hip) and _HIP_VEC16_CAST_RE.search(cleaned_hip):
        align_vals = [int(x) for x in _HIP_ALIGN_RE.findall(cleaned_hip)]
        if not any(a >= 16 for a in align_vals):
            warnings.append("16B vector cast present alongside __shared__ without explicit alignas(16)")

    return {
        "ok": not violations and not unmodeled,
        "unmodeled": unmodeled,
        "arch": arch,
        "static_lds_bytes": static_lds,
        "dynamic_lds_bytes": max(0, int(dynamic_lds_bytes)),
        "total_lds_bytes": total_lds,
        "crosses_32k_cliff": bool(total_lds > CDNA_LDS_OCCUPANCY_CLIFF),
        "vgpr_count": vgpr,
        "agpr_count": agpr,
        "sgpr_count": sgpr,
        "private_segment_fixed_size": priv_size,
        "vgpr_spill_count": vgpr_spill,
        "sgpr_spill_count": sgpr_spill,
        "scratch_free": scratch_free,
        "sync_verify_status": "NOT_CHECKED",
        "sync_verify_cert_ok": None,
        "sync_verify_violations": None,
        "violations": violations,
        "warnings": warnings,
    }
