"""Unified 34-operator cross-platform Held-Out LLM Suite definitions and SHA-256 manifest."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .flashinfer_ops import FLASHINFER_OPS
from .liger_ops import LIGER_OPS
from .schema import OpSpec

SUITE_DIR = Path(__file__).resolve().parent
MANIFEST_PATH = SUITE_DIR / "manifest_sha256.json"
LOCKED_DEFINITION_FILES: tuple[str, ...] = (
    "__init__.py",
    "schema.py",
    "flashinfer_ops.py",
    "liger_ops.py",
    "mlx_baselines.py",
    "definitions.py",
)

HELDOUT_OPS: tuple[OpSpec, ...] = FLASHINFER_OPS + LIGER_OPS
assert len(FLASHINFER_OPS) == 14, f"Expected 14 FlashInfer-Bench ops, got {len(FLASHINFER_OPS)}"
assert len(LIGER_OPS) == 20, f"Expected 20 Liger-Kernel ops, got {len(LIGER_OPS)}"
assert len(HELDOUT_OPS) == 34, f"Expected 34 Held-Out ops, got {len(HELDOUT_OPS)}"

HELDOUT_OPS_BY_ID: dict[str, OpSpec] = {spec.op_id: spec for spec in HELDOUT_OPS}
assert len(HELDOUT_OPS_BY_ID) == 34, "Duplicate op_id detected in HELDOUT_OPS"

FLASHINFER_OP_IDS: tuple[str, ...] = tuple(spec.op_id for spec in FLASHINFER_OPS)
LIGER_OP_IDS: tuple[str, ...] = tuple(spec.op_id for spec in LIGER_OPS)
DEFAULT_SEEDS: tuple[int, ...] = (42, 123, 999)


def get_op_spec(op_id: str) -> OpSpec:
    if op_id not in HELDOUT_OPS_BY_ID:
        raise KeyError(f"Unknown held-out operator id {op_id!r}. Valid IDs: {list(HELDOUT_OPS_BY_ID)}")
    return HELDOUT_OPS_BY_ID[op_id]


def list_op_ids(suite: str | None = None) -> list[str]:
    if suite is None or suite == "all":
        return [spec.op_id for spec in HELDOUT_OPS]
    return [spec.op_id for spec in HELDOUT_OPS if spec.suite == suite]


def compute_definition_hashes() -> dict[str, str]:
    hashes: dict[str, str] = {}
    for rel in LOCKED_DEFINITION_FILES:
        path = SUITE_DIR / rel
        hashes[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def write_manifest_sha256(path: Path = MANIFEST_PATH) -> dict[str, object]:
    payload: dict[str, object] = {
        "schema_version": 1,
        "suite_name": "tenon_heldout_llm_suite",
        "total_ops": len(HELDOUT_OPS),
        "flashinfer_bench_ops": len(FLASHINFER_OPS),
        "liger_kernel_ops": len(LIGER_OPS),
        "default_seeds": list(DEFAULT_SEEDS),
        "files_sha256": compute_definition_hashes(),
        "operators": [
            {
                "op_id": s.op_id,
                "suite": s.suite,
                "category": s.category,
                "signature": s.signature,
                "fp32_atol": s.fp32_atol,
                "fp32_rtol": s.fp32_rtol,
                "fp16_atol": s.fp16_atol,
                "fp16_rtol": s.fp16_rtol,
            }
            for s in HELDOUT_OPS
        ],
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def verify_manifest_sha256(path: Path = MANIFEST_PATH) -> dict[str, str]:
    if not path.is_file():
        raise RuntimeError(f"Missing frozen Held-Out suite SHA-256 manifest: {path}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    expected = manifest.get("files_sha256", {})
    actual = compute_definition_hashes()
    for rel, exp_hash in expected.items():
        act_hash = actual.get(rel)
        if act_hash != exp_hash:
            raise RuntimeError(f"Held-Out definition file tampered ({rel}): expected {exp_hash}, got {act_hash}")
    for rel in LOCKED_DEFINITION_FILES:
        if rel not in expected:
            raise RuntimeError(f"Manifest {path} missing required definition file {rel}")
    return actual


__all__ = [
    "DEFAULT_SEEDS",
    "FLASHINFER_OPS",
    "FLASHINFER_OP_IDS",
    "HELDOUT_OPS",
    "HELDOUT_OPS_BY_ID",
    "LIGER_OPS",
    "LIGER_OP_IDS",
    "LOCKED_DEFINITION_FILES",
    "MANIFEST_PATH",
    "OpSpec",
    "compute_definition_hashes",
    "get_op_spec",
    "list_op_ids",
    "verify_manifest_sha256",
    "write_manifest_sha256",
]
