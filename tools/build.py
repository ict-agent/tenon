"""Build one Tenon target in place. No downloads or benchmark execution."""

import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    command = list(map(str, args))
    print("+", shlex.join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=["core", "m1", "mi300x", "ascend_950dt"])
    parser.add_argument("-j", "--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("jobs must be positive")
    if args.target == "m1" and sys.platform != "darwin":
        parser.error("the M1 backend requires macOS")
    if args.target in {"ascend_950dt", "mi300x"} and sys.platform != "linux":
        parser.error("the 950DT and MI300X backends require Linux")
    llvm_args = []
    for name in ("LLVM_DIR", "MLIR_DIR"):
        if os.environ.get(name):
            path = Path(os.environ[name]).expanduser().resolve()
            if not (path / (name.split("_")[0] + "Config.cmake")).is_file():
                parser.error(f"{name} must point to the directory containing the CMake package")
            llvm_args.append(f"-D{name}={path}")

    def build(source, *definitions, target=None):
        output = source / "build"
        run("cmake", "-S", source, "-B", output, "-DCMAKE_BUILD_TYPE=Release", *definitions)
        targets = ["--target", target] if target else []
        run("cmake", "--build", output, "--config", "Release", "--parallel", args.jobs, *targets)

    python = f"-DPython3_EXECUTABLE={sys.executable}"
    if args.target == "ascend_950dt":
        platform = ROOT / "platforms" / "ascend_950dt"
        build(platform / "compiler", *llvm_args)
        build(platform / "runtime", python)
    elif args.target == "mi300x":
        rocm = os.environ.get("ROCM_PATH", "/opt/rocm")
        build(ROOT / "platforms" / "amd", *llvm_args, python,
              "-DTENON_AMD_ENABLE_MLIR=ON", f"-DROCM_PATH={rocm}")
    elif args.target == "m1":
        build(ROOT, *llvm_args, "-DTENON_BUILD_PLATFORM_M1=ON", target="TenonM1Pipeline")
        pipeline = ROOT / "build" / "libTenonM1Pipeline.dylib"
        build(ROOT / "platforms" / "m1", python, f"-DTENON_M1_PIPELINE_LIB={pipeline}")
    else:
        build(ROOT, *llvm_args, "-DTENON_BUILD_PLATFORM_M1=OFF", target="tenon-opt")


if __name__ == "__main__":
    main()
