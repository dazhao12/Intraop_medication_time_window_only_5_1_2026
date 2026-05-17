import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Dict, List

import pandas as pd


BASE = Path("/N/project/analgesia_perioperation")
DEFAULT_COHORT_FILE = BASE / "data/MOVER/processed/final_single_mrn_single_login_with_definable_intraop_time.csv"
DEFAULT_SOURCE_FILE = BASE / "data/MOVER/raw/EPIC_EMR/patient_medications.csv"
DEFAULT_OUTDIR = (
    BASE
    / "projects/data_process_ZZ/MOVER/Intraop_medication_time_window_only_5_1_2026/Data/layer1_raw_extract_5_3_2026"
)
DEFAULT_REPORT_DIR = (
    BASE
    / "projects/data_process_ZZ/MOVER/Intraop_medication_time_window_only_5_1_2026/Reports/layer1_raw_extract_5_3_2026"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Layer-1 intraop medication extraction: keep all raw medication fields, "
            "filter only by cohort LOG_ID and intraop time window."
        )
    )
    parser.add_argument("--cohort-file", type=Path, default=DEFAULT_COHORT_FILE)
    parser.add_argument("--source-file", type=Path, default=DEFAULT_SOURCE_FILE)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--chunksize", type=int, default=200_000)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_cohort_windows(cohort_file: Path) -> pd.DataFrame:
    usecols = [
        "LOG_ID",
        "OR_CASE_ID",
        "or_in_time",
        "or_out_time",
        "anesthesia_start_time",
        "anesthesia_stop_time",
    ]
    cohort = pd.read_csv(cohort_file, usecols=usecols, dtype=str, low_memory=False)
    cohort["LOG_ID"] = cohort["LOG_ID"].astype(str).str.strip()

    for col in ["or_in_time", "or_out_time", "anesthesia_start_time", "anesthesia_stop_time"]:
        cohort[col] = pd.to_datetime(cohort[col], errors="coerce")

    cohort["intraop_start"] = cohort["anesthesia_start_time"].fillna(cohort["or_in_time"])
    cohort["intraop_end"] = cohort["anesthesia_stop_time"].fillna(cohort["or_out_time"])

    cohort = cohort.dropna(subset=["LOG_ID"]).drop_duplicates(subset=["LOG_ID"], keep="first")
    return cohort


def safe_unlink(path: Path, overwrite: bool) -> None:
    if path.exists():
        if not overwrite:
            raise FileExistsError(f"{path} exists. Re-run with --overwrite to replace it.")
        path.unlink()


def counter_rows(counter: Counter, denominator: int, group: str) -> List[Dict]:
    rows: List[Dict] = []
    for key, n in counter.most_common():
        rows.append(
            {
                "group": group,
                "level": str(key),
                "n": int(n),
                "pct_of_source_rows": (float(n) / denominator * 100.0) if denominator else None,
            }
        )
    return rows


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)

    included_file = args.outdir / "intraop_medications_layer1_time_window_raw.csv"
    excluded_file = args.outdir / "intraop_medications_layer1_outside_window_or_invalid_time.csv"
    summary_json = args.report_dir / "layer1_extraction_summary.json"
    summary_csv = args.report_dir / "layer1_extraction_counts.csv"

    for path in [included_file, excluded_file, summary_json, summary_csv]:
        safe_unlink(path, args.overwrite)

    cohort = load_cohort_windows(args.cohort_file)
    cohort_ids = set(cohort["LOG_ID"].dropna().astype(str))

    counts = Counter()
    source_record_type = Counter()
    included_record_type = Counter()
    excluded_record_type = Counter()
    included_actions = Counter()
    excluded_actions = Counter()

    source_log_ids = set()
    matched_log_ids = set()
    included_log_ids = set()
    excluded_log_ids = set()

    first_included = True
    first_excluded = True

    for chunk in pd.read_csv(args.source_file, dtype=str, chunksize=args.chunksize, low_memory=False):
        counts["source_total_rows"] += len(chunk)
        chunk["LOG_ID"] = chunk["LOG_ID"].astype(str).str.strip()
        source_log_ids.update(chunk["LOG_ID"].dropna().unique())
        source_record_type.update(chunk["RECORD_TYPE"].fillna("BLANK"))

        chunk = chunk[chunk["LOG_ID"].isin(cohort_ids)].copy()
        counts["source_rows_after_cohort_log_id_filter"] += len(chunk)
        matched_log_ids.update(chunk["LOG_ID"].dropna().unique())
        if chunk.empty:
            continue

        df = chunk.merge(
            cohort[
                [
                    "LOG_ID",
                    "OR_CASE_ID",
                    "or_in_time",
                    "or_out_time",
                    "anesthesia_start_time",
                    "anesthesia_stop_time",
                    "intraop_start",
                    "intraop_end",
                ]
            ],
            on="LOG_ID",
            how="left",
        )

        event_time = pd.to_datetime(df["MED_ACTION_TIME"], errors="coerce")
        in_window = (event_time >= df["intraop_start"]) & (event_time <= df["intraop_end"])
        invalid_time_or_window = event_time.isna() | df["intraop_start"].isna() | df["intraop_end"].isna()

        included = df.loc[in_window].copy()
        excluded = df.loc[~in_window].copy()

        included["event_time"] = event_time.loc[included.index]
        included["minutes_from_intraop_start"] = (
            (included["event_time"] - included["intraop_start"]).dt.total_seconds() / 60.0
        )
        included["minutes_to_intraop_end"] = (
            (included["intraop_end"] - included["event_time"]).dt.total_seconds() / 60.0
        )

        excluded["event_time"] = event_time.loc[excluded.index]
        excluded["minutes_from_intraop_start"] = (
            (excluded["event_time"] - excluded["intraop_start"]).dt.total_seconds() / 60.0
        )
        excluded["minutes_to_intraop_end"] = (
            (excluded["intraop_end"] - excluded["event_time"]).dt.total_seconds() / 60.0
        )

        counts["included_rows"] += len(included)
        counts["excluded_rows"] += len(excluded)
        counts["excluded_invalid_time_or_window_rows"] += int(invalid_time_or_window.sum())

        included_record_type.update(included["RECORD_TYPE"].fillna("BLANK"))
        excluded_record_type.update(excluded["RECORD_TYPE"].fillna("BLANK"))
        included_actions.update(included["MAR_ACTION_NM"].fillna("BLANK"))
        excluded_actions.update(excluded["MAR_ACTION_NM"].fillna("BLANK"))

        included_log_ids.update(included["LOG_ID"].dropna().unique())
        excluded_log_ids.update(excluded["LOG_ID"].dropna().unique())

        included.to_csv(included_file, mode="a", header=first_included, index=False)
        first_included = False
        if not excluded.empty:
            excluded.to_csv(excluded_file, mode="a", header=first_excluded, index=False)
            first_excluded = False

    summary = {
        "inputs": {
            "cohort_file": str(args.cohort_file),
            "source_file": str(args.source_file),
        },
        "outputs": {
            "included_file": str(included_file),
            "excluded_file": str(excluded_file),
            "summary_json": str(summary_json),
            "summary_csv": str(summary_csv),
        },
        "time_window_definition": {
            "intraop_start": "anesthesia_start_time, fallback to or_in_time",
            "intraop_end": "anesthesia_stop_time, fallback to or_out_time",
            "keep_if": "MED_ACTION_TIME between [intraop_start, intraop_end] (inclusive)",
            "record_type_used_for_inclusion": False,
        },
        "counts": {
            "source_total_rows": int(counts["source_total_rows"]),
            "source_rows_after_cohort_log_id_filter": int(counts["source_rows_after_cohort_log_id_filter"]),
            "included_rows": int(counts["included_rows"]),
            "excluded_rows": int(counts["excluded_rows"]),
            "excluded_invalid_time_or_window_rows": int(counts["excluded_invalid_time_or_window_rows"]),
            "included_pct_of_filtered_rows": (
                float(counts["included_rows"]) / counts["source_rows_after_cohort_log_id_filter"] * 100.0
                if counts["source_rows_after_cohort_log_id_filter"]
                else None
            ),
            "excluded_pct_of_filtered_rows": (
                float(counts["excluded_rows"]) / counts["source_rows_after_cohort_log_id_filter"] * 100.0
                if counts["source_rows_after_cohort_log_id_filter"]
                else None
            ),
            "unique_log_id_in_source": int(len(source_log_ids)),
            "unique_log_id_in_cohort_matched_rows": int(len(matched_log_ids)),
            "unique_log_id_included": int(len(included_log_ids)),
            "unique_log_id_excluded": int(len(excluded_log_ids)),
        },
        "top_counts": {
            "record_type_source_top25": dict(source_record_type.most_common(25)),
            "record_type_included_top25": dict(included_record_type.most_common(25)),
            "record_type_excluded_top25": dict(excluded_record_type.most_common(25)),
            "mar_action_included_top25": dict(included_actions.most_common(25)),
            "mar_action_excluded_top25": dict(excluded_actions.most_common(25)),
        },
    }

    with summary_json.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    rows = []
    denom = int(counts["source_total_rows"])
    rows.extend(counter_rows(source_record_type, denom, "record_type_source"))
    rows.extend(counter_rows(included_record_type, denom, "record_type_included"))
    rows.extend(counter_rows(excluded_record_type, denom, "record_type_excluded"))
    rows.extend(counter_rows(included_actions, denom, "mar_action_included"))
    rows.extend(counter_rows(excluded_actions, denom, "mar_action_excluded"))
    pd.DataFrame(rows).to_csv(summary_csv, index=False)

    print(json.dumps(summary["counts"], indent=2))


if __name__ == "__main__":
    main()
