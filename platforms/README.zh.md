# 设备后端

[English](README.md)

选择对应设备的指南，在仓库根目录执行命令。

| 设备 | 构建和运行 | Python 包 | 代码生成 |
| --- | --- | --- | --- |
| M1 Max | [macOS 和 Metal](m1/README.zh.md) | [m1triton](m1/dsl/m1triton/) | [Metal](m1/compiler/lib/Target/Metal/) |
| MI300X | [Linux 和 ROCm](amd/README.zh.md) | [amd_triton](amd/dsl/amd_triton/) | [HIP](amd/compiler/lib/Target/HIP/) |
| Ascend 950DT | [Linux 和 CANN](ascend_950dt/README.zh.md) | [ascend950triton](ascend_950dt/dsl/ascend950triton/) | [AscendC](ascend_950dt/compiler/lib/Target/Ascend950/) |

三个后端都需要 CMake 3.24+、C++20 和包含 TableGen 的 LLVM/MLIR 开发包。自定义安装路径见 [LLVM 配置](../template/compiler/README.zh.md)。[构建脚本](../tools/build.py)使用当前调用它的 Python 解释器。
