# AMD 编译器的 Lean 4 模型

[English](README.md)

安装[指定版本的 Lean](lean-toolchain)，在本目录执行 `lake build TenonAmd`。这个库只依赖 Lean 核心库，无需上游 Lean-MLIR。

掩码语义见 [StructurePruning.lean](TenonAmd/StructurePruning.lean)，MFMA 和 LDS 布局见 [KAlgebraCdna.lean](TenonAmd/KAlgebraCdna.lean)，缓冲区复用见 [SlotBPipeFifo.lean](TenonAmd/SlotBPipeFifo.lean)。

[定理索引](index.json)列出假设和相关编译器源码位置。证明适用于 Lean 中定义的模型，未检查生成的 HIP 或 AMDGCN。
