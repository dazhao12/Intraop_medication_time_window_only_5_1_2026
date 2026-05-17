# Code_final / 最终代码

## 中文

这里保留术中用药最终可用代码，按处理顺序编号。每个处理做法只保留当前最终版本；编号前的旧文件名备份在 `Archive_5_16_2026/code_archive/pre_numbering_Code_final_5_17_2026/`。

推荐入口：

```bash
python3 RUN_all_v6_5x_cql_medication_chain.py --check-paths-only
python3 RUN_all_v6_5x_cql_medication_chain.py
```

顺序：

1. `01_extract_layer1_intraop_meds_time_window.py`
2. `02_build_v3_1_medication_semantic_events.py`
3. `03_build_v4_1_2_core_medication_minutes.py`
4. `04_build_v5_extended_medication_minutes.py`
5. `05_build_v6_merged_all_medications_wide.py`
6. `06_build_v6_5_7_modeling_interface.py`
7. `07_build_v6_5_8_patch_and_initial_core_cql.py`
8. `08_build_v6_5_11_epinephrine_systemic_iv_core.py`
9. `09_build_v6_5_12_add_iv_cardiac_meds_core.py`
10. `10_build_v6_5_15_shared_cql_part_builder.py`
11. `11_build_v6_5_15_final_core_cql_meds.py`
12. `12_build_v6_5_15_final_auxiliary_cql_meds.py`

`SCRIPT_ORDER_MAP.csv` 记录当前文件名与旧文件名对应关系。

## English

Final code is numbered by processing order. Previous filenames are backed up under `Archive_5_16_2026/code_archive/pre_numbering_Code_final_5_17_2026/`.

Recommended entry:

```bash
python3 RUN_all_v6_5x_cql_medication_chain.py --check-paths-only
python3 RUN_all_v6_5x_cql_medication_chain.py
```
