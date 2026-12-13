[English](README.md) | 中文

# Tenon 验证指南

先看[论文主张和实现](../../docs/CLAIMS.zh.md)及[历史检查记录](evidence/README.zh.md)。本次发布新增的驱动和 Lean-MLIR 示例仅做过静态核对。下面的命令供后续复核使用，历史报告不能作为这些命令的执行结果。

| 要回答的问题 | 输入 | 证据边界 |
|---|---|---|
| 一次分块矩阵乘改写是否保留逻辑结果 | 一对符合限定形式的完整 MLIR 模块 | [Lean-MLIR 模型](lean-mlir/README.zh.md)假设两侧使用同一个累加更新函数和相同的 K 维顺序 |
| 一个静态输入布局能否在规定的空间里表示所有元素 | A、B 各自的二维布局及映射规则 | Z3 检查块内坐标映射、容量和单射性 |
| 设备编译器输出是否符合已编码的约束 | 由示例导出的源码、编译元数据或离线汇编 | [分平台检查](check_dump.py)只覆盖对应格式中可识别的结构与资源字段 |
| 一条数学性质依赖哪些假设 | [AMD 独立 Lean 4 模型](../../platforms/amd/verification/lean_mlir/README.zh.md) | 62 个定理声明与 42 条历史公理报告分列。该库不使用上游 Lean-MLIR |

## 核对一个真实的共享 pass

从仓库根目录操作。先按[构建指南](../../README.zh.md)准备共享优化器。环境需要 Python 3.10+、`z3-solver` 和[指定提交及工具链](lean-mlir/README.zh.md)的上游 Lean-MLIR，`LEAN_MLIR_DIR` 指向已构建依赖的仓库根目录。AMD 独立库有自己的 Lean 版本。

```sh
python3 tools/build.py core
python3 template/verification/validate_tile.py m1 --shape 64 64 16 \
  --lean-mlir "$LEAN_MLIR_DIR" --out runs/tile-m1
```

[驱动](validate_tile.py)生成只有一个稠密 `tenon_hl.tile_matmul` 的函数，运行 [LowerToKAlgebraPass](../compiler/lib/Passes/LowerToKAlgebraPass.cpp)，保存 `before.mlir`、`after.mlir` 和 `report.json`。每次指定新的输出目录。把目标换成 `amd` 或 `ascend_950dt` 可检查同一改写的另一种原语选择。也可同时给出 `--before 文件 --after 文件`，核对已有模块对。

1. 用本地 `tenon-opt` 的通用打印形式逐份对照完整模块。限定为 `@dense`、三个输入、无外部副作用、`f16_f32`、完整硬件块。核对操作数顺序、形状、结果用途、布局及原语属性。任何额外操作、额外属性或不匹配的模块都会使该规则放弃判定。解析失败单独报错。
2. 以匹配到的 M、N、K 实例化 `TenonTile.dense_rewrite`。Lean-MLIR 比较两条有类型 SSA 表达式在任意输入赋值下的含义。范围受[具体定义](lean-mlir/TenonTile.lean)约束。原始 MLIR 到模型的对应关系、解析打印器和目标描述仍需信任。该命题没有证明 C++ pass 的所有分支、浮点重排或真实硬件指令。
3. 对 A 和 B 分别按 [KAlgebra 布局公式](../../kalgebra/kalgebra/layout.py)构造 32 位无符号位向量，用 64 位计算检查字节位置是否一致，并核对任意两个不同块内坐标是否映射到不同位置。布局以零为基址，容量按行距推导，每个元素占两字节。若找到违反条件的坐标，报告会列出见证。此处不覆盖任意全局指针、尾块掩码、Ascend 物理分形布局或实际分配的缓冲区。

## 复核三平台的设备输出

示例带 `--dump-dir` 时会写入 [SHA-256 清单](tenon_artifacts.py)。下列命令分别对应三个平台的 GEMM 示例。MI300X 需要在导出时加 `--check-asm`。复核时只需 Python 标准库、当前源码树和导出文件。

```sh
python3 template/verification/check_dump.py out/m1/gemm/gemm.artifacts.json
python3 template/verification/check_dump.py out/mi300x/gemm/gemm.artifacts.json
python3 template/verification/check_dump.py out/ascend_950dt/gemm.artifacts.json
```

- [M1 Max](../../platforms/m1/verification/msl_honeycomb_check.py) 核对 Metal 入口、地址空间声明、能静态计算的线程组分配、向量对齐和部分条件屏障。示例的检查发生在派发之后。
- [MI300X](../../platforms/amd/verification/hip_honeycomb_check.py) 核对 HIP 入口与单一 AMDHSA 描述、LDS、寄存器、溢出字段和写回指令。缺少资源字段时不作通过判定。离线生成的 HSACO 与运行时加载的文件分别取哈希并比较字节。离线汇编没有证明实际二进制的同步正确性。
- [950DT](../../platforms/ascend_950dt/verification/ascend950_honeycomb_check.py) 核对 AscendC 入口与元数据，检查可识别的 UB、L1、L0 分配、数据类型及同步配对。JIT 在加载前读取 `ok`。未识别的数组类型和维度单列。同步计数相等不能证明所有路径上的执行顺序。

哈希只能发现文件组合或内容改变，不能证明编译器本身可信。设备报告不从数值通过推断等价性，也不根据已有的 `honeycomb_ok` 标记签发证明。

## 读报告

两个驱动均输出 JSON。退出码 0 对应 `PASS`，仅表示列明的检查通过。1 表示 `FAIL`，发现反例或明确违反已检查条件。2 表示 `ABSTAIN` 或 `NOT_CHECKED`，分别表示模型不适用或缺少必要检查。3 表示 `ERROR`，例如文件哈希不符或工具调用失败。单项检查可能保留自己的状态。新增[回归用例](../../tests/test_verification.py)覆盖产物绑定、缺项和布局映射。

原稿所述的八平台逐内核翻译验证、所有访存的边界证明及 13 次代数不等价拒绝，尚缺逐条对应的原始模块对和检查输出。本包没有把上述有限检查外推到这些范围。
