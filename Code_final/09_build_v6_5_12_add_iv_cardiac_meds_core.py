#!/usr/bin/env python3
"""Reconstructed entry for v6.5.12 added low-frequency IV cardiac meds."""
from pathlib import Path
from _v6_5x_reconstructed_stage_common import ARCHIVE_DATA, QC_ROOT, check_paths, copy_file, parser, write_json

STAGE = "p0_cql_alignment_v6_5_12_final_cql_core_iv_meds_5_15_2026"
SCRIPT = Path(__file__).name
SRC_DIR = ARCHIVE_DATA / STAGE
QC_DIR = QC_ROOT / STAGE
REQUIRED = {
    "v3_event_lineage": ARCHIVE_DATA / "v3_1_medication_semantic_5_4_2026/v3_model_med_event_all.csv",
    "v6_5_11_core_input_lineage": ARCHIVE_DATA / "p0_cql_alignment_v6_5_11_cql_core_epi_systemic_iv_5_15_2026/core_intraop_meds_cql_part_v6_5_11.csv",
    "core_v6_5_12": SRC_DIR / "core_intraop_meds_cql_part_v6_5_12.csv",
    "added_iv_meds_qc": SRC_DIR / "added_iv_meds_qc_v6_5_12.csv",
    "qc_summary": SRC_DIR / "qc_v6_5_12_final_cql_core_iv_meds_summary.json",
}

def main():
    args = parser("Re-materialize v6.5.12 added IV cardiac meds core part").parse_args()
    if args.check_paths_only:
        return check_paths(REQUIRED, SCRIPT, QC_DIR)
    out_dir = args.output_root / STAGE
    outputs = [copy_file(REQUIRED[k], out_dir / Path(REQUIRED[k]).name) for k in ["core_v6_5_12", "added_iv_meds_qc", "qc_summary"]]
    payload = {"script": SCRIPT, "stage": STAGE, "method": "reconstructed_entry_from_archived_stage_outputs", "outputs": outputs}
    write_json(QC_DIR / "rebuild_summary.json", payload)
    print(payload)
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
