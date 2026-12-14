# Benchmark data

[简体中文](README.zh.md)

[flagship.csv](flagship.csv) lists kernel times, throughput and backend names. Follow the `record` column relative to this directory to open the corresponding [M1](../platforms/m1/results/), [MI300X](../platforms/amd/results/) or [950DT](../platforms/ascend_950dt/results/) log.

Use [frozen.json](frozen.json) for the recorded settings and [index.json](index.json) for file hashes and provenance. The logs come from earlier runs. Driver defaults are listed separately from recorded options.

When comparing results, match the workload, dtype, timing method and throughput unit. The held-out operator lists differ by device. For KernelBench, M1 L1 task 46 uses a CPU reference and 950DT L1 task 90 has no reference time.
