[English](README.md) | 中文

# 共享 MLIR 编译器

[TenonHL](include/tenon-mlir/Dialects/TenonHL/TenonHLDialect.td) 表达张量和访存操作、控制流约束及分块元数据。[KAlgebra](include/tenon-mlir/Dialects/KAlgebra/KAlgebraDialect.td) 表达布局映射、地址置换、矩阵指令、复制、同步与归约。[TargetSpec](include/tenon-mlir/Target/TargetSpec.h) 提供指令与存储约束。共享描述保留了部分其他硬件的信息，本版只包含 M1 Max、MI300X、950DT 三个设备后端。

[优化器](tools/tenon-opt.cpp) 注册了[七个通用 pass](lib/Passes/RegisterPasses.cpp)。在 [GEMM 示例](../../README.zh.md) 中，第一步把 `tenon_hl.tile_matmul` 转成布局操作和 `kalgebra.mma_atom`，第二步分配流水级并在矩阵指令前后插入 `kalgebra.pipe_sync`。将两处目标同时换为 `amd` 或 `ascend_950dt` 可以观察 MFMA 和 Cube 指令的选择。

[共享 IR 检查](test/check.cmake) 包含三个正常算例，以及 XOR 布局和同步类型不匹配的反例。要查看从 Python 实际生成的设备内核，请使用各平台驱动导出编译产物。循环里的 `tenon_hl.dot` 可以由平台 pass 直接识别和翻译。
