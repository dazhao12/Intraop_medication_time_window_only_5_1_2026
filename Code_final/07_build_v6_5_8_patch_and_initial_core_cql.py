#!/usr/bin/env python3
"""Reconstructed entry for v6.5.8 patches and initial core CQL part."""
from pathlib import Path
from _v6_5x_reconstructed_stage_common import ARCHIVE_DATA, QC_ROOT, check_paths, copy_file, parser, write_json

STAGE = "p0_cql_alignment_v6_5_8_patched_cql_core_5_15_2026"
SCRIPT = Path(__file__).name
SRC_DIR = ARCHIVE_DATA / STAGE
QC_DIR = QC_ROOT / STAGE
REQUIRED = {
    "v6_5_7_input_lineage": ARCHIVE_DATA / "p0_cql_alignment_v6_5_7_modeling_interface_5_14_2026/v6_5_7_model_minute_wide_modeling_interface.csv",
    "v6_5_8_modeling_interface_patched": SRC_DIR / "v6_5_8_model_minute_wide_modeling_interface_patched.csv",
    "core_v6_5_8": SRC_DIR / "core_intraop_meds_cql_part_v6_5_8.csv",
    "modeling_usage_dictionary_v6_5_8": SRC_DIR / "modeling_usage_dictionary_v6_5_8.csv",
    "qc_summary": SRC_DIR / "qc_v6_5_8_patch_and_cql_summary.json",
}

def main():
    args = parser("Re-materialize v6.5.8 patched interface and initial core CQL part").parse_args()
    if args.check_paths_only:
        return check_paths(REQUIRED, SCRIPT, QC_DIR)
    out_dir = args.output_root / STAGE
    outputs = [copy_file(src, out_dir / Path(src).name) for src in REQUIRED.values() if Path(src).name != "v6_5_7_model_minute_wide_modeling_interface.csv"]
    payload = {"script": SCRIPT, "stage": STAGE, "method": "reconstructed_entry_from_archived_stage_outputs", "outputs": outputs}
    write_json(QC_DIR / "rebuild_summary.json", payload)
    print(payload)
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
