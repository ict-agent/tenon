"""Tests for the verification adapters. No device runtime or compiler is imported."""

import json
from pathlib import Path
import sys
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "template" / "verification"))
from check_dump import inspect_dump
from tenon_artifacts import bind_dump, required_paths
from validate_tile import layout_check, modules


def fixture(directory, target, name, source, *, metadata=None):
    paths = required_paths(target, "gemm", False)
    values = {
        "source": source,
        "pre": "module {}",
        "post": "module {}",
        "telemetry": json.dumps({"kernel_name": name, "target": "gfx942" if target == "amd" else target,
                                 "backend_path": "fixture", "pass_events": []}),
        "loaded_binary": "placeholder for a bundle without an assembly listing",
        "metadata": json.dumps(metadata),
    }
    for key, path in paths.items():
        (directory / path).write_text(values[key])
    return bind_dump(directory, target, "gemm", name, seed=42, dynamic_lds_bytes=0)


def test_record_binding(tmp_path):
    path = fixture(tmp_path, "m1", "tile", "kernel void tile() {}")
    assert inspect_dump(path)["status"] == "PASS"
    (tmp_path / "post.mlir").write_text("module @different {}")
    with pytest.raises(ValueError, match="digest mismatch"):
        inspect_dump(path)


def test_source_entry_identity(tmp_path):
    path = fixture(tmp_path, "m1", "tile", "kernel void other() {}")
    assert inspect_dump(path)["status"] == "FAIL"


def test_unknown_storage_type(tmp_path):
    path = fixture(tmp_path, "m1", "tile", "kernel void tile() { threadgroup Sample tmp[4]; }")
    assert inspect_dump(path)["status"] == "ABSTAIN"


def test_offline_listing_required(tmp_path):
    path = fixture(tmp_path, "amd", "tile", "extern \"C\" __global__ void tile() {}")
    report = inspect_dump(path)
    assert report["status"] == "NOT_CHECKED"
    assert report["synchronization_proof"] == "NOT_CHECKED"


def test_incomplete_assembler_record(tmp_path):
    source = 'extern "C" __global__ void tile() {}'
    fixture(tmp_path, "amd", "tile", source)
    (tmp_path / "offline").mkdir()
    (tmp_path / "offline/emitted.s").write_text(".amdhsa_kernel tile\n global_store_dword v0, v1, off\n")
    (tmp_path / "offline/emitted.hsaco").write_text("separate offline image placeholder")
    path = bind_dump(tmp_path, "amd", "gemm", "tile", seed=42, assembly=True, dynamic_lds_bytes=0)
    report = inspect_dump(path)
    assert report["status"] == "ABSTAIN"
    assert report["offline_matches_loaded_bytes"] is False
    assert report["details"]["scratch_free"] is None


def test_wrong_ascend_metadata(tmp_path):
    path = fixture(tmp_path, "ascend_950dt", "tile", "__global__ __cube__ void tile() { asc_init(); }",
                   metadata={"arch": "dav-3510", "entry_name": "another"})
    with pytest.raises(ValueError, match="metadata"):
        inspect_dump(path)


@pytest.mark.parametrize("target", ["amd", "m1", "ascend_950dt"])
def test_dense_template(target):
    before, after = modules(target, 64, 64, 16)
    assert b"tenon_hl.tile_matmul(%a, %b, %c)" in before
    assert b"kalgebra.mma_atom(%a, %b, %c)" in after
    assert after.count(b"kalgebra.layout_map") == 2


def test_layout_obligations():
    pytest.importorskip("z3")
    for swizzle in ("none", "pad4", "pad8", "xor8"):
        assert layout_check(64, 16, swizzle)["status"] == "PASS"
    # With pitch eight, XOR by eight times the row collapses the low row bits.
    failed = layout_check(8, 8, "xor8")
    assert failed["status"] == "FAIL" and failed["injectivity"] == "sat"
    assert "witness" in failed
