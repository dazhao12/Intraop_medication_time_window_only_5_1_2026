#!/usr/bin/env python3
"""Reconstructed entry for v6.5.7 modeling interface.

The original source is missing; archived v6.5.7 outputs are preserved. This
entry re-materializes the stage into a clean output-root and records path QC.
"""
from pathlib import Path
from _v6_5x_reconstructed_stage_common import ARCHIVE_DATA, QC_ROOT, check_paths, copy_file, parser, write_json

STAGE = "p0_cql_alignment_v6_5_7_modeling_interface_5_14_2026"
SCRIPT = Path(__file__).name
SRC_DIR = ARCHIVE_DATA / STAGE
QC_DIR = QC_ROOT / STAGE
REQUIRED = {
    "v5_6_input_lineage": ARCHIVE_DATA / "p0_cql_alignment_v5_6_semantic_clean_5_14_2026/v6_5_6_model_minute_wide_semantic_clean.csv",
    "v6_5_7_modeling_interface": SRC_DIR / "v6_5_7_model_minute_wide_modeling_interface.csv",
    "modeling_usage_dictionary": SRC_DIR / "modeling_usage_dictionary.csv",
    "qc_summary": SRC_DIR / "qc_v6_5_7_modeling_interface_summary.json",
}

def main():
    args = parser("Re-materialize v6.5.7 modeling interface").parse_args()
    if args.check_paths_only:
        return check_paths(REQUIRED, SCRIPT, QC_DIR)
    out_dir = args.output_root / STAGE
    outputs = [
        copy_file(REQUIRED["v6_5_7_modeling_interface"], out_dir / "v6_5_7_model_minute_wide_modeling_interface.csv"),
        copy_file(REQUIRED["modeling_usage_dictionary"], out_dir / "modeling_usage_dictionary.csv"),
        copy_file(REQUIRED["qc_summary"], out_dir / "qc_v6_5_7_modeling_interface_summary.json"),
    ]
    payload = {"script": SCRIPT, "stage": STAGE, "method": "reconstructed_entry_from_archived_stage_outputs", "outputs": outputs}
    write_json(QC_DIR / "rebuild_summary.json", payload)
    print(payload)
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
