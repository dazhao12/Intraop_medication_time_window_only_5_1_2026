#!/usr/bin/env python3
"""
Final v6.5.15 core CQL intraoperative medication entry.

This compatibility/reconstructed entry keeps the historical final script name
and uses the reorganized project layout:

Inputs:
  - Archive_5_16_2026/Data/Archive_intermediate_data_5_16_2026/
      p0_cql_alignment_v6_5_14_ordered_cql_core_epi_fix_all_med_active_5_15_2026/
      core_intraop_meds_cql_part_v6_5_14_ordered.csv
  - Archive_5_16_2026/Data/Archive_intermediate_data_5_16_2026/
      v3_1_medication_semantic_5_4_2026/v3_model_med_event_all.csv
    (kept as path-checked lineage input; the reconstructed builder uses the
     archived v6.5.15 epinephrine correction QC generated from it.)

Output:
  - Data_final/core_intraop_meds_cql_part_v6_5_15_ordered.csv
  - Archive_5_16_2026/final_regeneration_qc/core_v6_5_15/

Set CHECK_PATHS_ONLY=1 to only validate paths.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE_DIR = ROOT / "Code_final"
DELEGATE = CODE_DIR / "10_build_v6_5_15_shared_cql_part_builder.py"
DATA_FINAL = ROOT / "Data_final"
QC_DIR = ROOT / "Archive_5_16_2026/final_regeneration_qc/core_v6_5_15"
PATH_CHECK_JSON = ROOT / "PATH_CHECK_SUMMARY_5_16_2026.json"

REQUIRED_PATHS = {
    "delegate_reconstructed_builder": DELEGATE,
    "v6_5_14_core_input": ROOT / "Archive_5_16_2026/Data/Archive_intermediate_data_5_16_2026/p0_cql_alignment_v6_5_14_ordered_cql_core_epi_fix_all_med_active_5_15_2026/core_intraop_meds_cql_part_v6_5_14_ordered.csv",
    "v3_event_lineage_input": ROOT / "Archive_5_16_2026/Data/Archive_intermediate_data_5_16_2026/v3_1_medication_semantic_5_4_2026/v3_model_med_event_all.csv",
    "epinephrine_correction_qc_input": ROOT / "Archive_5_16_2026/FINAL_CQL_MEDICATION_RELEASE_v6_5_15_5_16_2026/01_final_cql_parts/core_qc/epinephrine_bolus_correction_qc_v6_5_15.csv",
    "core_column_order_input": ROOT / "Archive_5_16_2026/FINAL_CQL_MEDICATION_RELEASE_v6_5_15_5_16_2026/01_final_cql_parts/core_qc/cql_medication_part_column_order_v6_5_15.csv",
    "data_final_output_dir": DATA_FINAL,
    "qc_output_dir": QC_DIR,
}


def path_check():
    QC_DIR.mkdir(parents=True, exist_ok=True)
    DATA_FINAL.mkdir(parents=True, exist_ok=True)
    status = {}
    for name, path in REQUIRED_PATHS.items():
        status[name] = {"path": str(path), "exists": path.exists()}
    ok = all(v["exists"] for v in status.values())
    payload = {"script": Path(__file__).name, "ok": ok, "paths": status}
    PATH_CHECK_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (QC_DIR / "PATH_CHECK_SUMMARY_5_16_2026.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0 if ok else 1


def main():
    if os.environ.get("CHECK_PATHS_ONLY") == "1" or "--check-paths-only" in sys.argv:
        return path_check()
    args = [a for a in sys.argv[1:] if a != "--check-paths-only"]
    if not any(a == "--output-dir" or a.startswith("--output-dir=") for a in args):
        args = ["--output-dir", str(DATA_FINAL)] + args
    cmd = [sys.executable, str(DELEGATE), "--build", "core"] + args
    rc = subprocess.call(cmd)
    if rc != 0:
        return rc
    QC_DIR.mkdir(parents=True, exist_ok=True)
    summary = DATA_FINAL / "qc_reconstructed_v6_5_15_summary.json"
    if summary.exists():
        shutil.copy2(str(summary), str(QC_DIR / "qc_v6_5_15_final_core_meds_summary.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
