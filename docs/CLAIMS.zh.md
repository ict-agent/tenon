[English](CLAIMS.md) | 中文

# Tenon 论文主张与证据

Tenon 把编译器开发放在离线阶段。编译器构建完成后，各后端可以直接编译给定的内核，无需调用大模型。发布包包含三个后端和历史运行记录。整理后的源码只做过静态检查，论文中的八平台完整评测、离线智能体开发过程和模型服务实验均超出本包范围。

## 1. 从硬件测量到共享中间表示

[MI300X 探测记录](../platforms/amd/results/probe.json)区分了指令吞吐量和完整内核吞吐量。FP16 MFMA 指令测得 1,091.04 TFLOP/s，8192³ FP16 GEMM 测得 623.95 TFLOP/s。[CDNA 硬件规格](../platforms/amd/compiler/lib/Passes/AmdTargetSpec.cpp)采用后一个数值和实测的 3,680.42 GB/s HBM 带宽。64 KiB 的 LDS 容量和 32 KiB 的驻留率阈值也见于[共享 TargetSpec](../template/compiler/include/tenon-mlir/Target/TargetSpec.h)。编译器使用编入源码的规格。归档未包含全套探测脚本和智能体填写规格的过程。

从[分块 GEMM](../template/compiler/test/gemm.mlir) 出发，可以查看编译器怎样[生成布局和矩阵指令原语](../template/compiler/lib/Passes/LowerToKAlgebraPass.cpp)，再[插入流水线同步](../template/compiler/lib/Passes/KAlgebraPipelinePass.cpp)。[KAlgebra 方言](../template/compiler/include/tenon-mlir/Dialects/KAlgebra/KAlgebraDialect.td)在布局操作上记录形状、步长和存储空间。设备后端也能直接识别循环，因此具体内核的 JIT 编译过程可能与这个共享示例不同。

## 2. 从分块程序到设备代码

论文把前端扩展称为 KSpec。示例用 `tlx` 提供提示，用加载、算术、循环和存储表达计算。各后端的优化过程识别反复出现的计算模式，再选择调度方式。

| 设备 | 源码中的机制 | 历史运行记录 |
|---|---|---|
| M1 Max | [注意力内核](../platforms/m1/evals/bench_general_dsl_flagship.py)逐块更新最大值和归一化求和项。[Metal 后端](../platforms/m1/compiler/lib/Target/Metal/MslOnlineAttnLifter.cpp)识别这些更新并检查掩码边界。 | [GPU 事件计时记录](../platforms/m1/results/flagship.json)显示，因果分组查询注意力和滑窗注意力都使用了 `ssa_idiom_lift_split_m_sgmm`。 |
| MI300X | [稀疏注意力示例](../platforms/amd/evals/bench_general_dsl_flagship_mi300x.py)用循环边界和掩码表达窗口，先加 ALiBi 再做 tanh 软截断。[注意力优化流程](../platforms/amd/compiler/lib/Passes/AmdAttnCodegenPasses.cpp)从中提取调度信息。 | [稀疏注意力记录](../platforms/amd/results/flagship.json)列出了在线注意力识别、稀疏循环裁剪、MFMA 调度和跨 8 个 XCD 的工作组分配。源码使用 `tlx.structure("causal_mask")` 及显式分块提示。 |
| Ascend 950DT | [GEMM 驱动](../platforms/ascend_950dt/evals/eval_gemm_epilogue_case_study_950dt.py)对同一份[带标注的内核](../platforms/ascend_950dt/dsl/kernels/gemm.py)改变编译选项。[调度器](../platforms/ascend_950dt/compiler/lib/Passes/Ascend950L2TileAndSchedulePass.cpp)选择分块顺序和缓冲方案。 | 在 4096³ BF16 GEMM 加偏置和 GELU 上，[冷 L2 测量](../platforms/ascend_950dt/results/gemm_epilogue.json)中 `disable_l2_swizzle` 对应 402.46 TFLOP/s，默认配置为 416.43 TFLOP/s。这个开关还会改变各核分到的连续分块，无法单独量出源码提示的影响。 |

MI300X 示例中，`window_left=256` 包含位于查询位置之前恰好 256 步的键。论文示意循环使用严格下界，两者在窗口最左端相差一个键。

## 3. 验证范围

[Lean-MLIR 示例](../template/verification/lean-mlir/TenonTile.lean)为稠密分块矩阵乘的变换建模。变换两端使用相同的累加更新函数，沿 K 维以相同顺序访问元素。[AMD 独立 Lean 模型](../platforms/amd/verification/lean_mlir/index.json)研究其他性质，例如 [MFMA 波前线程与矩阵分块元素的坐标映射](../platforms/amd/verification/lean_mlir/TenonAmd/KAlgebraCdna.lean)。模型假设和可用检查见[验证指南](../template/verification/README.zh.md)。

借鉴 Honeycomb 的检查器分别读取 [Metal 源码](../platforms/m1/verification/msl_honeycomb_check.py)、[HIP 源码与离线生成的 AMDGCN 汇编](../platforms/amd/verification/hip_honeycomb_check.py)、[Ascend 源码与元数据](../platforms/ascend_950dt/verification/ascend950_honeycomb_check.py)。对于新导出的文件，[check_dump.py](../template/verification/check_dump.py) 在运行设备相关的静态检查前核对摘要和内核身份。MI300X 六个历史示例的同步验证均标为 `SKIPPED`。数值对照、静态检查和形式证明各有适用范围。本包无法证明论文中每个内核变换前后的语义等价性或全部访存边界。

## 4. 如何解读评测

[计时表](../benchmarks/flagship.csv)覆盖六类工作负载，包含 M1 Max 和 MI300X 各 6 条、Ascend 950DT 56 条测量。各平台的形状、精度和计时方法有所不同。[测量说明](../benchmarks/README.zh.md)列出了各轮记录和缺失的对照。

**KernelBench**　论文考察同一设备编译器能否跨 200 项任务复用优化，无需逐题调用大模型搜索。日志记录给定候选实现的执行表现，三个设备的 L1、L2 均各有 100 题通过。发布包保留[部分推理图的 FX 编译路径](../platforms/ascend_950dt/dsl/kb_compiler.py)，未附历次完整的候选驱动。

| 设备 | 分级记录 | 解读 |
|---|---|---|
| M1 Max | [L1](../platforms/m1/results/kb_l1.json.gz) · [L2](../platforms/m1/results/kb_l2.json.gz) | 论文的 1.94× 和 3.07× 可在[优化过程汇总](../platforms/m1/results/pass_summary.json)中对应。另一轮逐题记录给出 1.9245× 和 3.0208×。 |
| MI300X | [L1](../platforms/amd/results/kb_l1.json.gz) · [L2](../platforms/amd/results/kb_l2.json.gz) | 原驱动按题号选取算子实现。记录中相对 Eager 的加速比分别为 1.5236× 和 1.7845×。 |
| Ascend 950DT | [L1](../platforms/ascend_950dt/results/kb_l1.json.gz) · [L2](../platforms/ascend_950dt/results/kb_l2.json.gz) | L1 第 90 题通过数值对照，Eager 计时超时。200 题中有 199 题具备成对计时。 |

**留出算子**　[M1 驱动](../platforms/m1/evals/bench_osdi_heldout.py)使用 [34 个冻结定义](../evals/heldout_llm_suite/manifest_sha256.json)，[FP32 记录](../platforms/m1/results/heldout.json.gz)中相对 Eager 为 4.386×。[950DT 记录](../platforms/ascend_950dt/results/heldout.json.gz)也有 34 项通过，算子列表有所不同。它记录的 3.2491× 与论文的 3.22× 未完全对应。[MI300X 常规形状](../platforms/amd/results/heldout.json.gz)和[较大形状](../platforms/amd/results/heldout_dc.json)来自两次独立运行。

**与 AVE 比较**　[MI300X 归档](../platforms/amd/results/ave.json)的 15 个形状相对 AVE 的几何平均加速比为 1.1828×。按论文表格选取 GEMM 和注意力各 4096、8192、16384 三档，以及 MoE 的 2048、8192、16384 三档，归档中这九个比值的几何平均约为 1.222×。仅凭该记录无法复现论文给出的 1.27×。
