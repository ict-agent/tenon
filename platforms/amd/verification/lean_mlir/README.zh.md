[English](README.md) | 中文

# Tenon AMD 编译器的 Lean 4 模型

[TenonAmd.lean](TenonAmd.lean) 引入 10 个本地模块，共有 62 个公开定理声明，涉及索引映射、算术恒等式、调度条件和抽象状态机。目录沿用历史名称 `lean_mlir`。本库只依赖 Lean 4 核心和本地模块，不依赖上游 Lean-MLIR，也不解析 MLIR、HIP 或 AMDGCN。

## 如何核对定理

[index.json](index.json) 逐条列出定理陈述、文件、行号、模型假设和相关编译器代码。路径以本目录为基准。`source_anchors` 供对照阅读，现有证明没有建立 C++ 实现与 Lean 定义之间的等价关系。空列表表示没有指定直接对应的实现。

| 问题 | 模型和适用范围 |
|---|---|
| 能否按因果掩码或滑窗限制循环范围？ | [StructurePruning](TenonAmd/StructurePruning.lean) 证明整数求和与索引关系。[StaggerAndMoe](TenonAmd/StaggerAndMoe.lean) 给出仅凭输出掩码裁剪的 2 × 2 反例。可对照[注意力调度代码](../../compiler/lib/Passes/AmdAttnCodegenPasses.cpp)中的 `amd-sparse-loop-prune`。 |
| 覆盖了哪些布局和调度？ | [KAlgebraCdna](TenonAmd/KAlgebraCdna.lean) 定义有限范围的 MFMA 和 LDS 映射。[TargetSpec](TenonAmd/TargetSpec.lean) 固定架构参数。[EvolvedPasses](TenonAmd/EvolvedPasses.lean) 涵盖注意力转置、1 × 1 NHWC 索引、存储体冲突、分组头偏移和 16 通道整数归约。 |
| 算术推导用了什么假设？ | [OnlineSoftmaxField](TenonAmd/OnlineSoftmaxField.lean) 要求精确代数运算、指数恒正且将加法映射到乘法。[SoftmaxSinkhornSwiglu](TenonAmd/SoftmaxSinkhornSwiglu.lean) 使用整数恒等式。两者都没有给出浮点误差界。 |
| 缓冲区在循环结束时能否排空？ | [PipelineSoundness](TenonAmd/PipelineSoundness.lean) 讨论双缓冲整数累加。[SlotBPipeFifo](TenonAmd/SlotBPipeFifo.lean) 给出按奇偶性排空在 K=5 时的反例，并证明按最后一次迭代排空对正整数 K 成立。设备访存顺序和实际生成的等待指令仍需单独检查。 |
| 四次转换都通过检查意味着什么？ | [Dialect](TenonAmd/Dialect.lean) 要求每个验证器已经有可靠性证明，并且四步检查都接受。本库没有为真实编译器 pass 提供完整的验证器实例。 |

## 历史证据和本地检查

- [较早的构建日志](evidence/build-25.log) 记录了 Lake 构建成功及 25 条公理依赖报告。摘录删去主机信息和后续诊断，其中的可执行目标属于早期软件包。
- [后续公理报告](evidence/axioms-42.json) 的 42 项名称与当前入口的 `#print axioms` 指令逐一对应。其余 20 个公开定理没有单列报告。索引中 `null` 表示缺少报告，`[]` 表示报告未列出公理。两者都不能免除定理的显式假设和类型类条件。
- [来源索引](index.json) 保留原始 Git 对象 ID、原文件和发布文件的 SHA-256 及摘录范围。历史报告未把本次发布的源码哈希与一次构建绑定。本次仅静态核对，未运行 Lean 编译。

安装[指定版本的工具链](lean-toolchain)后，可在本目录执行 `lake build TenonAmd` 检查证明库。[Lake 配置](lakefile.toml)保留了将警告视为错误的选项。旧版命令行程序及其构建目标已排除。它读取外部填写的键值参数，连合约哈希是否相符都由布尔字段传入，其输出无法证明真实 IR 转换链的等价性。
