[English](README.md) | 中文

# Tenon 历史编译和计时记录

从 [flagship.csv](flagship.csv) 可以直接查到每个工作负载的耗时、吞吐量和后端名称。`record` 列指向对应的 JSON。M1 Max 的 6 行采用 GPU 事件计时，AMD Instinct MI300X 的 6 行来自显式 DSL 内核，Ascend 950DT 的 56 行采用 NPU 事件计时，覆盖六类算子。各平台的形状、精度和工作量定义有差异，比较时要同时看单位，尤其要区分完整计算量和有效计算量对应的 TFLOPS。

本目录收录已有测量。整理时没有运行编译器、测试或基准程序。“通过”表示原评测驱动给出了通过标记。记录覆盖的工作负载多于本次发布的源码示例。文件保留了原始记录中已有的编译信息和各个 pass 的决策，未包含设备二进制、完整 IR 或可直接重放的环境。

## 查来源和配置

- [index.json](index.json) 列出 22 份记录在原仓库中的路径、Git 对象 ID、原文件 SHA-256、删去的字段和发布文件 SHA-256。压缩文件按压缩后的字节校验。最后一次修改记录的提交只能追溯该文件的历史，实际测量所用的编译器可能来自其他版本。
- [frozen.json](frozen.json) 把各份记录中的参数放在 `recorded`，将驱动里的相关设置及其路径、行号、文件哈希单列在 `snapshot_driver_context`。命令行默认值可能被覆盖。记录缺失的参数按未知处理。每个算例的容差、调度、编译选项和精度按原文件保留。
- M1 和 MI300X 从 `7f0e70f` 导出，其中 `platforms/amd` 最后一次变更为 `82caa24`。950DT 从 `cbe2bf1` 导出。M1 的 GPU 事件记录自报 `git_head=1225f63`，没有记录预热和计时次数。另一次通用 DSL 评测明确记录了 8 次预热、20 次计时。
- 已删去本地候选文件和汇编路径、验证器位置、设备槽位编号、电池状态和 GPU 系统计数器原文。M1 的 pass 报告仅保留 L1、L2 汇总。保留字段与原 JSON 一致，包括失败和缺测。字段名称保持原样。

## 逐份查看

| 记录 | 记录内容和使用范围 |
|---|---|
| [M1 GPU 事件](../platforms/m1/results/flagship.json) | 六个算例包括调度参数、Metal 翻译器、线程组大小、静态存储量、屏障数、逐种子误差和外部基线。编译和性能分别见 `cases[].compiler_info`、`cases[].phylon`。 |
| [M1 通用 DSL](../platforms/m1/results/general_dsl.json) | 单独一次六算例对照，保留旧实现的结果。计时与 GPU 事件记录分开使用。 |
| [M1 留出集计时](../platforms/m1/results/heldout.json.gz)和[正确性](../platforms/m1/results/heldout_correctness.json) | 每份 34 项。计时用 FP32，正确性覆盖 FP32 和 FP16。 |
| [M1 L1](../platforms/m1/results/kb_l1.json.gz)、[L2](../platforms/m1/results/kb_l2.json.gz) 和 [pass 汇总](../platforms/m1/results/pass_summary.json) | 每级 100 题。L1 第 46 题的基线因 MPS 不支持改用 CPU，另有 24 个大任务在 CPU 上分块比较输出。pass 汇总来自另一轮测量，耗时有差异。 |
| [950DT 六类算子](../platforms/ascend_950dt/results/flagship.json.gz) | 56 个形状，71 条内核记录，994 个 pass 事件。用 `cases.<family>.<shape>` 查误差、规格和计时，用 `kernels[].pass_events` 看各 pass 的决策。顶层 tasks 和 kernels 重复收录了这些信息，计数时只取一份。 |
| [950DT GEMM](../platforms/ascend_950dt/results/gemm_epilogue.json) | 4096³ GEMM，三组共 14 个编译配置，含逐项关闭优化的对照，分别记录冷、热缓存耗时。 |
| [950DT 注意力](../platforms/ascend_950dt/results/attention.json) | 两组各五个阶段，分别报告冷、热缓存耗时。保留一项 TileLang 对照的正确性失败和一项独立编译诊断。 |
| [950DT 留出集计时](../platforms/ascend_950dt/results/heldout.json.gz) | 34 项算子及其 pass 事件。各平台的留出集定义有差异，比较前应核对算子 ID 和形状。 |
| [950DT L1](../platforms/ascend_950dt/results/kb_l1.json.gz) 和 [L2](../platforms/ascend_950dt/results/kb_l2.json.gz) | 每级 100 题。L1 第 90 题只测得候选耗时，参考实现超时，原记录中加速比为零是占位值。L1 有 99 项配对计时，L2 有 100 项，均记录了 15 次迭代。 |
| [MI300X 显式 DSL](../platforms/amd/results/flagship.json) | 6 个内核，164 个 pass 事件。CSV 采用 `tenon_ms` 和 `perf.general_dsl_metric`。同一文件里的 `co_full` 对应另一种实现。 |
| [MI300X 六类算子](../platforms/amd/results/six_families.json.gz) | 19 个工作负载，20 条内核记录。日志记录了 10 次预热、30 次计时。 |
| [MI300X L1](../platforms/amd/results/kb_l1.json.gz) 和 [L2](../platforms/amd/results/kb_l2.json.gz) | 每级 100 题。历史驱动按题号选择人工指定的算子，不能据此推断 FX 自动编译覆盖率。 |
| [MI300X 留出集](../platforms/amd/results/heldout.json.gz)和[数据中心规模](../platforms/amd/results/heldout_dc.json) | 两份记录各 34 项，使用不同形状，统计时分开处理。 |
| [MI300X 硬件探测](../platforms/amd/results/probe.json)、[AVE 对照](../platforms/amd/results/ave.json)和 [FX](../platforms/amd/results/fx.json) | 硬件探测结果、使用已有基线耗时的 15 个对照点和 6 个 FX 样例。AVE 统计仅适用于该文件的 15 个点。 |

## MI300X 的证据边界

同步验证要查每条记录的 `sync_verify_audit[].sync_verify_status`。显式 DSL 的 6 个内核和两份留出集的 44、43 条内核记录均标为 `SKIPPED`。L1、L2 分别有 130、327 条 `NOT_CHECKED`。遇到这些状态时，历史驱动仍可能把 `sync_verify_ok` 标为真。另一批 19 个工作负载的评测按工作负载名称关联已有的 `VERIFIED` 记录，未用当次计时二进制的哈希逐一核对。

这批 19 项中的三合一稀疏注意力，候选实现在 tanh 软截断之前加 ALiBi，参考实现在软截断之后加。日志保留原耗时和误差，该检查无法证明两个表达式等价。

## 950DT 的证据边界

六类算子的日志把 L2 冲刷量写为 256 MiB，快照中的 `evals/common.py` 分配了 264 MiB 缓冲区。这次测量的实际冲刷量未知。注意力案例明确记录了 264 MiB，其 Torch 和 torch_npu 版本也与六类算子评测不同。

注意力驱动中，F0 只做了一次参考比较，直接写入 `honeycomb_ok`。P0 采用完整因果窗口，未做参考比较。P1 到 P4 的种子 42 比较整个批次，种子 123 和 999 仅比较批次中的第一个样本。解读原记录的 `parity_3seed_max_abs_err` 时要考虑这些限制。各阶段参数和源码位置见 [frozen.json](frozen.json)。

## 离线查看编译决策

在 benchmarks 目录运行以下示例。它读取索引和相应平台的归档日志，校验文件哈希后打印首个内核的 pass 决策。

```python
import gzip, hashlib, json
from pathlib import Path

index = json.loads(Path("index.json").read_bytes())
entry = next(r for r in index["entries"] if r["path"] == "../platforms/ascend_950dt/results/flagship.json.gz")
data = Path(entry["path"]).read_bytes()
assert hashlib.sha256(data).hexdigest() == entry["sha256"]
kernel = json.loads(gzip.decompress(data))["kernels"][0]
for event in kernel["pass_events"]:
    print(event["pass"], event["triggered"], event["decision_branch"])
```
