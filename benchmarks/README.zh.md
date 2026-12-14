# 基准数据

[English](README.md)

[flagship.csv](flagship.csv) 列出内核耗时、吞吐量和后端名称。`record` 列的路径相对本目录，指向 [M1](../platforms/m1/results/)、[MI300X](../platforms/amd/results/) 或 [950DT](../platforms/ascend_950dt/results/) 的对应日志。

[冻结配置](frozen.json)把当时记录的参数和驱动默认值分开列出。[索引](index.json)提供历史文件的来源和哈希。

比较前先核对输入、数据类型、计时方法和吞吐量单位。各设备的留出算子清单不同。KernelBench L1 中，M1 第 46 题的参考实现在 CPU 上运行，950DT 第 90 题缺少参考耗时。
