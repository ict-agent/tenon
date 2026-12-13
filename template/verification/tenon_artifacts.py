"""Bind the compiler output files belonging to one device example."""

import hashlib
import json
from pathlib import Path


def digest(data):
    return hashlib.sha256(data).hexdigest()


def required_paths(target, case, assembly):
    if target == "m1":
        return {"pre": "pre.mlir", "post": "post.mlir", "source": "kernel.metal",
                "telemetry": "telemetry.json"}
    if target == "amd":
        files = {"pre": "pre.mlir", "post": "post.mlir", "source": "kernel.hip",
                 "telemetry": "telemetry.json", "loaded_binary": "kernel.hsaco"}
        if assembly:
            files.update(assembly="offline/emitted.s", offline_binary="offline/emitted.hsaco")
        return files
    if target == "ascend_950dt":
        return {"pre": f"{case}.mlir", "source": f"{case}.asc",
                "telemetry": f"{case}.telemetry.json", "metadata": f"{case}.metadata.json"}
    raise ValueError("unknown target")


def bind_dump(directory, target, case, entry, *, seed, assembly=False, dynamic_lds_bytes=None):
    """Write last, so an interrupted export cannot validate with stale metadata."""
    directory = Path(directory)
    files = {}
    for role, name in required_paths(target, case, assembly).items():
        data = (directory / name).read_bytes()
        if not data:
            raise ValueError(f"missing content for {name}")
        files[role] = {"path": name, "sha256": digest(data)}
    manifest = {"schema": "tenon.artifacts.v1", "target": target, "case": case,
                "entry": entry, "seed": seed, "files": files}
    if target == 'amd':
        manifest["dynamic_lds_bytes"] = dynamic_lds_bytes
    dest = directory / f"{case}.artifacts.json"
    dest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return dest
