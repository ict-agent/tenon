"""Recheck a Tenon example dump without importing the JIT or invoking a device."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import re
import sys

from tenon_artifacts import digest, required_paths

ROOT = Path(__file__).resolve().parents[2]
TARGETS = {"m1": "m1", "amd": "gfx942", "ascend_950dt": "ascend_950dt"}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def read_bound(manifest, directory):
    target, case = manifest["target"], manifest["case"]
    require(manifest["schema"] == "tenon.artifacts.v1", "unknown manifest format")
    require(re.fullmatch(r"[a-zA-Z0-9_]+", case), "invalid case")
    files = manifest["files"]
    paths = required_paths(target, case, "assembly" in files)
    require(set(files) == set(paths), "incomplete or unrecognized set of artifacts")
    data = {}
    for role, expected in paths.items():
        info = files[role]
        require(expected == info["path"], f"wrong filename for {role}")
        path = (directory / expected).resolve(strict=True)
        require(path.is_relative_to(directory.resolve()), "invalid artifact location")
        data[role] = path.read_bytes()
        require(data[role] and digest(data[role]) == info["sha256"], f"digest mismatch: {role}")
    return data


def inspect_dump(path):
    raw = path.read_bytes()
    manifest = json.loads(raw)
    data = read_bound(manifest, path.parent)
    target, entry = manifest["target"], manifest["entry"]
    require(re.fullmatch(r"[a-zA-Z_]\w*", entry), "invalid kernel symbol")
    trace = json.loads(data["telemetry"])
    require(trace["target"] == TARGETS[target], "target differs from telemetry")
    require(trace["kernel_name"] == entry, "entry differs from telemetry")
    source = data["source"].decode()
    out = {"schema": "tenon.check.v1", "target": target, "entry": entry,
           "manifest_sha256": digest(raw), "source_sha256": digest(data["source"]),
           "backend": trace["backend_path"], "status": "NOT_CHECKED",
           "translation_validation": "NOT_CHECKED", "binary_equivalence": "NOT_CHECKED",
           "numerical_parity": "NOT_CHECKED", "synchronization_proof": "NOT_CHECKED"}
    sys.path.insert(0, str(ROOT / "platforms" / target / "verification"))
    if target == "m1":
        from msl_honeycomb_check import verify_msl_safety
        out["scope"] = "Metal source"
        result = asdict(verify_msl_safety(source, expected_entry=entry))
    elif target == "ascend_950dt":
        from ascend950_honeycomb_check import check_asc_source
        meta = json.loads(data["metadata"])
        require(meta.get("entry_name") == entry and meta.get("arch") == "dav-3510",
                "Ascend metadata does not match this kernel")
        out["scope"] = "Ascend source and compile metadata"
        result = asdict(check_asc_source(source, meta))
        require(result["kernel_name"] == entry, "Ascend source entry differs from metadata")
    else:
        out["scope"] = "HIP and separately generated gfx942 assembly"
        if "assembly" not in data:
            out["reason"] = "No offline listing in this dump. Export with --check-asm."
            return out
        from hip_honeycomb_check import check_hip_and_asm
        dynamic = manifest["dynamic_lds_bytes"]
        require(type(dynamic) is int and dynamic >= 0, "invalid dynamic LDS size")
        out["offline_matches_loaded_bytes"] = data["loaded_binary"] == data["offline_binary"]
        out["assembly_sha256"] = digest(data["assembly"])
        result = check_hip_and_asm(source, data["assembly"].decode(), arch="gfx942",
                                   dynamic_lds_bytes=dynamic, expected_entry=entry)
    out["details"] = result
    out["status"] = "PASS" if result["ok"] else "FAIL"
    if result.get("unmodeled") and not result.get("violations", result.get("errors")):
        out["status"] = "ABSTAIN"
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    try:
        report = inspect_dump(args.manifest)
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, ImportError) as exc:
        report = {"schema": "tenon.check.v1", "status": "ERROR", "reason": str(exc)}
    print(json.dumps(report, indent=2))
    return {"PASS": 0, "FAIL": 1, "ABSTAIN": 2, "NOT_CHECKED": 2, "ERROR": 3}[report["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
