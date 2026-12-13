English | [中文](README.zh.md)

# Tenon historical static checks

These extracts preserve selected fields from earlier runs. No checker or benchmark was rerun. [The index](index.json) identifies each source by Git snapshot, path, blob and SHA-256, and gives the selection and SHA-256 of the published file. These hashes cover reports only. No archived binary or original proof certificate is bound to the released compiler.

| Record | What the original report says |
|---|---|
| [AMD MI300X](amd-gfx942.json) | 19 gfx942 Track 1 HIP entries report `VERIFIED` and `cert_ok`. Each row gives a relative assembly name, instruction counts, register allocation and LDS usage. These results apply only to those entries. The independent six-kernel DSL run still reports `SKIPPED`. |
| [Ascend 950DT](ascend-950dt.json) | The report at base `33a754a` lists 8 model checks, including 6 tile resource configurations. It aggregates static checks for 337 workloads and 1,057 kernel records across seven suites. It provides suite counts, without per-kernel identities. Later benchmark logs have different coverage. |
| [M1 Max flagship](m1-flagship.json) and [held-out operators](m1-heldout.json) | Six cases report Metal translator, threadgroup allocation, barrier counts and checker status. Another 34 operators report backend paths, peak static threadgroup bytes and checker status. All 40 entries carry `honeycomb_ok=true`. |

Field names follow each source report. The export omits environment identifiers, tool locations, diagnostics and test inputs. Relative assembly names are identifiers only. The three platforms have different checks and reporting units.
