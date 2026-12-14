# Device backends

[简体中文](README.zh.md)

Pick the guide for your device. Run the commands from the repository root.

| Device | Build and run | Python package | Code generator |
| --- | --- | --- | --- |
| M1 Max | [macOS and Metal](m1/README.md) | [m1triton](m1/dsl/m1triton/) | [Metal](m1/compiler/lib/Target/Metal/) |
| MI300X | [Linux and ROCm](amd/README.md) | [amd_triton](amd/dsl/amd_triton/) | [HIP](amd/compiler/lib/Target/HIP/) |
| Ascend 950DT | [Linux and CANN](ascend_950dt/README.md) | [ascend950triton](ascend_950dt/dsl/ascend950triton/) | [AscendC](ascend_950dt/compiler/lib/Target/Ascend950/) |

All three builds use CMake 3.24+, C++20 and LLVM/MLIR development libraries with TableGen. See [LLVM setup](../template/compiler/README.md) for a custom installation. The [build script](../tools/build.py) uses the Python interpreter you invoke it with.
