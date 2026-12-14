# 检查内核

[English](README.md)

## 检查设备编译产物

运行[设备示例](../../platforms/README.zh.md)时加上 `--dump-dir`。MI300X 还需加 `--check-asm` 生成离线汇编。导出后可将整个目录复制到另一台机器上，只用 Python 就能复核。

```sh
python3 template/verification/check_dump.py out/m1/gemm/gemm.artifacts.json
```

[检查器](check_dump.py)先核对文件哈希和内核名称，再检查目标代码。

| 设备 | 检查项 |
| --- | --- |
| [M1](../../platforms/m1/verification/msl_honeycomb_check.py) | Metal 地址空间、线程组存储、向量对齐和条件分支中的屏障 |
| [MI300X](../../platforms/amd/verification/hip_honeycomb_check.py) | HIP 入口、AMDGCN 寄存器、LDS、溢出和写回指令。另比较离线生成与运行时加载的 HSACO 文件 |
| [950DT](../../platforms/ascend_950dt/verification/ascend950_honeycomb_check.py) | AscendC 源码与启动参数、片上存储分配、数据类型和同步配对 |

## 检查一次矩阵乘改写

先构建 [tenon-opt](../compiler/README.zh.md)，安装 `z3-solver` 并[配置 Lean-MLIR](lean-mlir/README.zh.md)。在仓库根目录执行命令，每次指定一个新的输出目录。

```sh
python3 template/verification/validate_tile.py m1 --shape 64 64 16 \
  --lean-mlir "$LEAN_MLIR_DIR" --out runs/tile-m1
```

[validate_tile.py](validate_tile.py) 保存降级前后的 MLIR 和 `report.json`。当前只接受单个稠密 `f16_f32` 矩阵乘。Lean 模型要求改写前后使用相同的累加更新函数和遍历顺序。Z3 检查 A、B 的逻辑布局能否放入各自的块，以及不同坐标是否映射到不同位置。

两个命令的退出码含义相同。0 表示通过，1 表示检查失败，2 表示跳过或不支持，3 表示输入或工具错误。通过只覆盖 JSON 中列出的检查项。

另见 [AMD Lean 模型](../../platforms/amd/verification/lean_mlir/README.zh.md)和[历史检查记录](evidence/README.zh.md)。
