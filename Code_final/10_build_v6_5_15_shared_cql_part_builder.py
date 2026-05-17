#!/usr/bin/env python3
"""
Reconstructed v6.5.15 CQL medication part builder.

This is a functional reconstruction created after the original late v6_5_x
source files were no longer present and only Python 3.6 .pyc caches remained.
It rebuilds the final CQL core and auxiliary intraoperative medication parts
from archived release-lineage CSVs, using the same final modeling semantics:

- Core part: ordered 1-6 medication groups, v6_5_15 epinephrine systemic-IV
  bolus correction with a 5 mg minute threshold.
- Auxiliary part: ordered 7-12 medication groups, active flags derived from
  trusted dose/amount/rate columns, local anesthetic volume >100 mL excluded
  from trusted CQL dose.

The script is intentionally conservative: by default it writes to a separate
reconstructed output directory. Pass --output-dir Data_final only when you
intentionally want to refresh the final view.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Optional

import numpy as np
import pandas as pd

DEFAULT_ROOT = Path(
    "/N/project/analgesia_perioperation/projects/data_process_ZZ/MOVER/"
    "Intraop_medication_time_window_only_5_1_2026"
)
RELEASE_REL = Path("Archive_5_16_2026/FINAL_CQL_MEDICATION_RELEASE_v6_5_15_5_16_2026")
KEYS = ["LOG_ID", "OR_CASE_ID", "minute_index"]
BASE_COLS = ["LOG_ID", "OR_CASE_ID", "minute_index", "time_min"]
ACTIVE_SUFFIXES = ("__pump_active", "__med_active", "__given_active", "__fluid_active", "__active")


def existing(path: Path, label: str) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Missing {label}: {path}")
    return path


def read_order_columns(order_csv: Path, column_field: str = "column") -> List[str]:
    df = pd.read_csv(existing(order_csv, "column order CSV"))
    cols = BASE_COLS + [c for c in df[column_field].astype(str).tolist() if c not in BASE_COLS]
    # Keep first occurrence; column-order manifests should already be unique.
    return list(dict.fromkeys(cols))


def ensure_numeric(df: pd.DataFrame, cols: Iterable[str]) -> None:
    for col in cols:
        if col in BASE_COLS:
            continue
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)


def normalize_active_columns(df: pd.DataFrame) -> None:
    for col in df.columns:
        if col.endswith(ACTIVE_SUFFIXES):
            df[col] = (pd.to_numeric(df[col], errors="coerce").fillna(0) > 0).astype("int8")


def validate_part(df: pd.DataFrame, cols: Sequence[str], part_name: str) -> Dict[str, object]:
    missing_cols = [c for c in cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"{part_name}: missing expected columns: {missing_cols[:20]}")
    if df[KEYS].duplicated().any():
        raise ValueError(f"{part_name}: duplicate LOG_ID + OR_CASE_ID + minute_index keys")
    drug_cols = [c for c in cols if c not in BASE_COLS]
    na_count = int(df[drug_cols].isna().sum().sum())
    if na_count:
        raise ValueError(f"{part_name}: found {na_count} NA values in drug columns")
    negative_cols = []
    for col in drug_cols:
        if not col.endswith(ACTIVE_SUFFIXES) and (pd.to_numeric(df[col], errors="coerce").fillna(0) < 0).any():
            negative_cols.append(col)
    if negative_cols:
        raise ValueError(f"{part_name}: negative values found in {negative_cols[:20]}")
    bad_active = []
    for col in drug_cols:
        if col.endswith(ACTIVE_SUFFIXES):
            vals = set(pd.unique(df[col]))
            if not vals.issubset({0, 1, np.int8(0), np.int8(1), np.int64(0), np.int64(1)}):
                bad_active.append((col, sorted(map(str, vals))[:10]))
    if bad_active:
        raise ValueError(f"{part_name}: non-binary active columns: {bad_active[:10]}")
    return {
        "rows": int(len(df)),
        "columns": int(len(cols)),
        "cases": int(df["LOG_ID"].nunique()) if "LOG_ID" in df else None,
        "na_count_drug_columns": na_count,
        "duplicate_key_rows": int(df[KEYS].duplicated().sum()),
    }


def build_epinephrine_map(epi_qc_csv: Path) -> pd.DataFrame:
    qc = pd.read_csv(existing(epi_qc_csv, "epinephrine correction QC"), usecols=KEYS + ["cql_epi_bolus_mg_v6_5_15"])
    qc["cql_epi_bolus_mg_v6_5_15"] = pd.to_numeric(qc["cql_epi_bolus_mg_v6_5_15"], errors="coerce").fillna(0)
    qc = qc.groupby(KEYS, as_index=False)["cql_epi_bolus_mg_v6_5_15"].sum()
    qc = qc.rename(columns={"cql_epi_bolus_mg_v6_5_15": "_epi_cql_mg"})
    return qc


def update_epinephrine_chunk(chunk: pd.DataFrame, epi_map: pd.DataFrame) -> pd.DataFrame:
    if "epinephrine__bolus_dose__mg" not in chunk.columns:
        return chunk
    chunk = chunk.merge(epi_map, on=KEYS, how="left")
    chunk["epinephrine__bolus_dose__mg"] = chunk["_epi_cql_mg"].fillna(0)
    chunk = chunk.drop(columns=["_epi_cql_mg"])
    if "epinephrine__med_active" in chunk.columns:
        active = chunk["epinephrine__bolus_dose__mg"] > 0
        if "epinephrine__pump_active" in chunk.columns:
            active = active | (pd.to_numeric(chunk["epinephrine__pump_active"], errors="coerce").fillna(0) > 0)
        chunk["epinephrine__med_active"] = active.astype("int8")
    return chunk


def stream_core(root: Path, out_csv: Path, chunksize: int, max_rows: Optional[int] = None) -> Dict[str, object]:
    release = root / RELEASE_REL
    core_input = release / "03_key_intermediate_data/core_lineage/v6_5_14_all_med_active_epi_prefill_fix__core_intraop_meds_cql_part_v6_5_14_ordered.csv"
    order_csv = release / "01_final_cql_parts/core_qc/cql_medication_part_column_order_v6_5_15.csv"
    epi_qc = release / "01_final_cql_parts/core_qc/epinephrine_bolus_correction_qc_v6_5_15.csv"
    cols = read_order_columns(order_csv)
    epi_map = build_epinephrine_map(epi_qc)

    existing(core_input, "v6_5_14 core lineage input")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    if out_csv.exists():
        out_csv.unlink()

    rows = 0
    first = True
    for chunk in pd.read_csv(core_input, usecols=lambda c: c in cols, chunksize=chunksize):
        if max_rows is not None:
            remaining = max_rows - rows
            if remaining <= 0:
                break
            chunk = chunk.iloc[:remaining].copy()
        for col in cols:
            if col not in chunk.columns:
                chunk[col] = 0
        chunk = chunk[cols]
        ensure_numeric(chunk, cols)
        chunk = update_epinephrine_chunk(chunk, epi_map)
        normalize_active_columns(chunk)
        summary = validate_part(chunk, cols, "core chunk")
        chunk.to_csv(out_csv, mode="w" if first else "a", index=False, header=first)
        first = False
        rows += int(summary["rows"])
        if max_rows is not None and rows >= max_rows:
            break
    return {"output": str(out_csv), "rows": rows, "columns": len(cols), "source": str(core_input)}


def derive_aux_active(chunk: pd.DataFrame, order_df: pd.DataFrame) -> None:
    for _, row in order_df.iterrows():
        out_col = str(row["column"])
        var_type = str(row.get("variable_type", ""))
        if var_type not in {"active", "given_active", "fluid_active", "pump_active"}:
            continue
        drug = str(row["drug"])
        if var_type == "pump_active" and out_col in chunk.columns:
            chunk[out_col] = (pd.to_numeric(chunk[out_col], errors="coerce").fillna(0) > 0).astype("int8")
            continue
        prefixes = [f"{drug}__bolus_dose__", f"{drug}__infusion_amount__", f"{drug}__infusion_rate__"]
        source_cols = [c for c in chunk.columns if any(c.startswith(p) for p in prefixes)]
        source_cols = [c for c in source_cols if c != out_col]
        if source_cols:
            vals = chunk[source_cols].apply(pd.to_numeric, errors="coerce").fillna(0)
            chunk[out_col] = (vals.gt(0).any(axis=1)).astype("int8")
        else:
            chunk[out_col] = 0


def apply_aux_qc_exclusions(chunk: pd.DataFrame) -> None:
    # Local/regional anesthetic volumes >100 mL are implausible for CQL dose modeling.
    for col in [
        "lidocaine_local__bolus_dose__ml",
        "bupivacaine_local__bolus_dose__ml",
        "ropivacaine_local__bolus_dose__ml",
    ]:
        if col in chunk.columns:
            vals = pd.to_numeric(chunk[col], errors="coerce").fillna(0)
            chunk.loc[vals > 100, col] = 0
    # Very small calcium chloride mg values likely reflect unit conversion uncertainty.
    col = "calcium_chloride_iv__bolus_dose__mg"
    if col in chunk.columns:
        vals = pd.to_numeric(chunk[col], errors="coerce").fillna(0)
        chunk.loc[(vals > 0) & (vals < 1), col] = 0


def stream_auxiliary(root: Path, out_csv: Path, chunksize: int, max_rows: Optional[int] = None) -> Dict[str, object]:
    release = root / RELEASE_REL
    aux_input = release / "03_key_intermediate_data/auxiliary_lineage/v6_5_8_full_drug_modeling_interface_input_for_auxiliary__v6_5_8_model_minute_wide_modeling_interface_patched.csv"
    order_csv = release / "01_final_cql_parts/auxiliary_qc/auxiliary_medication_part_column_order_v6_5_15.csv"
    order_df = pd.read_csv(existing(order_csv, "auxiliary column order CSV"))
    cols = BASE_COLS + [c for c in order_df["column"].astype(str).tolist() if c not in BASE_COLS]
    cols = list(dict.fromkeys(cols))
    source_cols = set(BASE_COLS)
    for _, row in order_df.iterrows():
        col = str(row["column"])
        src = str(row.get("source_column", ""))
        if src and src != "__DERIVED__":
            source_cols.add(src)
        # Active derivation may need all dose/amount/rate cols that are also outputs.
        if col not in BASE_COLS:
            source_cols.add(col)
    existing(aux_input, "v6_5_8 modeling interface input")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    if out_csv.exists():
        out_csv.unlink()

    rows = 0
    first = True
    for chunk in pd.read_csv(aux_input, usecols=lambda c: c in source_cols, chunksize=chunksize):
        if max_rows is not None:
            remaining = max_rows - rows
            if remaining <= 0:
                break
            chunk = chunk.iloc[:remaining].copy()
        for _, row in order_df.iterrows():
            out_col = str(row["column"])
            src = str(row.get("source_column", ""))
            if out_col in BASE_COLS:
                continue
            if src and src != "__DERIVED__" and src in chunk.columns:
                # Always honor explicit source_column mappings, even when the
                # output column also exists in the interface input. This matters
                # for corrected model columns such as calcium_chloride model_mg.
                chunk[out_col] = chunk[src]
            elif out_col not in chunk.columns:
                chunk[out_col] = 0
        for col in BASE_COLS:
            if col not in chunk.columns:
                if col == "time_min" and "minute_index" in chunk.columns:
                    chunk[col] = chunk["minute_index"]
                else:
                    chunk[col] = 0
        ensure_numeric(chunk, [c for c in cols if c in chunk.columns])
        apply_aux_qc_exclusions(chunk)
        derive_aux_active(chunk, order_df)
        normalize_active_columns(chunk)
        chunk = chunk[cols]
        summary = validate_part(chunk, cols, "auxiliary chunk")
        chunk.to_csv(out_csv, mode="w" if first else "a", index=False, header=first)
        first = False
        rows += int(summary["rows"])
        if max_rows is not None and rows >= max_rows:
            break
    return {"output": str(out_csv), "rows": rows, "columns": len(cols), "source": str(aux_input)}


def check_inputs(root: Path) -> Dict[str, str]:
    release = root / RELEASE_REL
    paths = {
        "core_lineage_v6_5_14": release / "03_key_intermediate_data/core_lineage/v6_5_14_all_med_active_epi_prefill_fix__core_intraop_meds_cql_part_v6_5_14_ordered.csv",
        "core_column_order": release / "01_final_cql_parts/core_qc/cql_medication_part_column_order_v6_5_15.csv",
        "epinephrine_correction_qc": release / "01_final_cql_parts/core_qc/epinephrine_bolus_correction_qc_v6_5_15.csv",
        "auxiliary_interface_v6_5_8": release / "03_key_intermediate_data/auxiliary_lineage/v6_5_8_full_drug_modeling_interface_input_for_auxiliary__v6_5_8_model_minute_wide_modeling_interface_patched.csv",
        "auxiliary_column_order": release / "01_final_cql_parts/auxiliary_qc/auxiliary_medication_part_column_order_v6_5_15.csv",
    }
    status = {}
    for name, path in paths.items():
        status[name] = "OK" if path.exists() else f"MISSING: {path}"
    return status


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild reconstructed v6_5_15 CQL medication parts.")
    parser.add_argument("--project-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_ROOT / "Data_reconstructed_v6_5_15_5_17_2026")
    parser.add_argument("--build", choices=["core", "auxiliary", "both"], default="both")
    parser.add_argument("--chunksize", type=int, default=200000)
    parser.add_argument("--max-rows", type=int, default=None, help="Optional smoke-test row limit.")
    parser.add_argument("--check-only", action="store_true", help="Only verify required inputs exist.")
    args = parser.parse_args()

    root = args.project_root
    status = check_inputs(root)
    if args.check_only:
        print(json.dumps(status, indent=2, ensure_ascii=False))
        if not all(v == "OK" for v in status.values()):
            raise SystemExit(1)
        return
    missing = {k: v for k, v in status.items() if v != "OK"}
    if missing:
        print(json.dumps(status, indent=2, ensure_ascii=False))
        raise SystemExit("Required inputs missing")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = {"project_root": str(root), "output_dir": str(args.output_dir), "build": args.build}
    if args.build in {"core", "both"}:
        results["core"] = stream_core(
            root,
            args.output_dir / "core_intraop_meds_cql_part_v6_5_15_ordered.csv",
            chunksize=args.chunksize,
            max_rows=args.max_rows,
        )
    if args.build in {"auxiliary", "both"}:
        results["auxiliary"] = stream_auxiliary(
            root,
            args.output_dir / "auxiliary_intraop_meds_cql_part_v6_5_15.csv",
            chunksize=args.chunksize,
            max_rows=args.max_rows,
        )
    qc_path = args.output_dir / "qc_reconstructed_v6_5_15_summary.json"
    qc_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
