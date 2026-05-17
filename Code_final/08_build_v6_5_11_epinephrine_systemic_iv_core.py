#!/usr/bin/env python3
"""Reconstructed entry for v6.5.11 systemic-IV epinephrine core patch."""
from pathlib import Path
from _v6_5x_reconstructed_stage_common import ARCHIVE_DATA, QC_ROOT, check_paths, copy_file, parser, write_json

STAGE = "p0_cql_alignment_v6_5_11_cql_core_epi_systemic_iv_5_15_2026"
SCRIPT = Path(__file__).name
SRC_DIR = ARCHIVE_DATA / STAGE
QC_DIR = QC_ROOT / STAGE
REQUIRED = {
    "v3_event_lineage": ARCHIVE_DATA / "v3_1_medication_semantic_5_4_2026/v3_model_med_event_all.csv",
    "v6_5_10_core_input_lineage": ARCHIVE_DATA / "p0_cql_alignment_v6_5_10_cql_core_med_active_5_15_2026/core_intraop_meds_cql_part_v6_5_10.csv",
    "core_v6_5_11": SRC_DIR / "core_intraop_meds_cql_part_v6_5_11.csv",
    "warnings_v6_5_11": SRC_DIR / "core_meds_cql_qc_warnings_v6_5_11.csv",
    "qc_summary": SRC_DIR / "qc_v6_5_11_cql_core_epi_systemic_iv_summary.json",
}

def main():
    args = parser("Re-materialize v6.5.11 epinephrine systemic-IV core patch").parse_args()
    if args.check_paths_only:
        return check_paths(REQUIRED, SCRIPT, QC_DIR)
    out_dir = args.output_root / STAGE
    outputs = [copy_file(REQUIRED[k], out_dir / Path(REQUIRED[k]).name) for k in ["core_v6_5_11", "warnings_v6_5_11", "qc_summary"]]
    payload = {"script": SCRIPT, "stage": STAGE, "method": "reconstructed_entry_from_archived_stage_outputs", "outputs": outputs}
    write_json(QC_DIR / "rebuild_summary.json", payload)
    print(payload)
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
