"""Read AMDGCN resource metadata from a local assembly listing."""

from __future__ import annotations

import re
from typing import Any


def parse_asm_resource_metadata(asm_text: str) -> dict[str, Any]:
    """Parse VGPR/AGPR/SGPR counts, LDS bytes, and scratch/spill metadata from AMDGCN `.s`."""
    def _max_int(pattern: str, default: int = 0) -> int:
        vals = [int(m.group(1)) for m in re.finditer(pattern, asm_text)]
        return max(vals) if vals else default

    priv_size = max(
        _max_int(r"\.private_segment_fixed_size:\s*(\d+)"),
        _max_int(r"\.amdhsa_private_segment_fixed_size\s+(\d+)"),
    )
    lds_size = max(
        _max_int(r"\.group_segment_fixed_size:\s*(\d+)"),
        _max_int(r"\.amdhsa_group_segment_fixed_size\s+(\d+)"),
    )
    vgpr_count = max(
        _max_int(r"\.vgpr_count:\s*(\d+)"),
        _max_int(r"\.num_vgpr,\s*(\d+)"),
    )
    agpr_count = max(
        _max_int(r"\.agpr_count:\s*(\d+)"),
        _max_int(r"\.num_agpr,\s*(\d+)"),
    )
    sgpr_count = _max_int(r"\.sgpr_count:\s*(\d+)")
    vgpr_spill = _max_int(r"\.vgpr_spill_count:\s*(\d+)")
    sgpr_spill = _max_int(r"\.sgpr_spill_count:\s*(\d+)")
    flat_scratch = _max_int(r"\.uses_flat_scratch,\s*(\d+)")
    # Missing assembler fields must not silently become evidence of zero usage.
    patterns = {
        "lds": r"\.(?:group_segment_fixed_size:\s*|amdhsa_group_segment_fixed_size\s+)\d+",
        "private": r"\.(?:private_segment_fixed_size:\s*|amdhsa_private_segment_fixed_size\s+)\d+",
        "vgpr": r"\.(?:vgpr_count:|num_vgpr,)\s*\d+",
        "sgpr": r"\.sgpr_count:\s*\d+",
        "agpr": r"\.(?:agpr_count:|num_agpr,)\s*\d+",
        "vgpr_spill": r"\.vgpr_spill_count:\s*\d+",
        "sgpr_spill": r"\.sgpr_spill_count:\s*\d+",
    }
    missing = [field for field, pattern in patterns.items() if not re.search(pattern, asm_text)]
    return {
        "missing_fields": missing,
        "private_segment_fixed_size": priv_size,
        "lds_size": lds_size,
        "vgpr_count": vgpr_count,
        "agpr_count": agpr_count,
        "sgpr_count": sgpr_count,
        "vgpr_spill_count": vgpr_spill,
        "sgpr_spill_count": sgpr_spill,
        "uses_flat_scratch": flat_scratch,
        "scratch_free": (priv_size == 0 and vgpr_spill == 0 and sgpr_spill == 0)
            if not {"private", "vgpr_spill", "sgpr_spill"}.intersection(missing) else None,
    }
