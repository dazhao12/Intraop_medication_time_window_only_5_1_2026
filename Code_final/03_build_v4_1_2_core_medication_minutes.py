"""
v4.1.2 - 全局适用 Given -> Bolus 规则
改动：
  - 移除专属丙泊酚的上下文判断逻辑。
  - 对于所有药物，只要其动作属于 BOLUS_ACTIONS（包含 given）且单位不是速率单位，
    无论其是否处于泵注期间，都强制将其计入 bolus_dose 推注列。
基于：build_v4_1_1_core_from_v3_events.py
解决问题：满足用户要求，认同输液泵单次给定(bolus)的临床事实，对所有药物一视同仁。
"""
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


BASE = Path("/N/project/analgesia_perioperation")
PROJECT_DIR = BASE / "projects/data_process_ZZ/MOVER/Intraop_medication_time_window_only_5_1_2026"

COHORT_FILE = BASE / "data/MOVER/processed/final_single_mrn_single_login_with_definable_intraop_time.csv"
V3_EVENT_FILE = PROJECT_DIR / "Data/v3_1_medication_semantic_5_4_2026/v3_model_med_event_all.csv"
V3_NONCORE_SPARSE = PROJECT_DIR / "Data/v3_1_medication_semantic_5_4_2026/v3_model_minute_noncore_sparse.csv"
V3_NONCORE_GROUP = PROJECT_DIR / "Data/v3_1_medication_semantic_5_4_2026/v3_model_minute_noncore_grouped_wide.csv"

OUT_DIR = PROJECT_DIR / "Data/v4_1_2_medication_core_refined_5_4_2026"
REPORT_DIR = PROJECT_DIR / "Reports/v4_1_2_medication_core_refined_5_4_2026"

CORE_WIDE_FILE = OUT_DIR / "v4_1_model_minute_wide_core.csv"
UNIT_DEF_FILE = REPORT_DIR / "v4_1_core_unit_definition_mode.csv"
AUDIT_FILE = OUT_DIR / "v4_1_core_unit_semantic_audit.csv"
RECLASS_FILE = OUT_DIR / "v4_1_propofol_mg_reclass_events.csv"
SUMMARY_FILE = REPORT_DIR / "v4_1_core_pipeline_summary.json"

# Keep non-core from v3 to avoid recomputation drift.
NONCORE_SPARSE_FILE = OUT_DIR / "v4_1_model_minute_noncore_sparse.csv"
NONCORE_GROUP_FILE = OUT_DIR / "v4_1_model_minute_noncore_grouped_wide.csv"


CORE_DRUGS = [
    "Propofol",
    "Remifentanil",
    "Fentanyl",
    "Sufentanil",
    "Midazolam",
    "Dexmedetomidine",
    "Ketamine",
    "Norepinephrine",
    "Phenylephrine",
    "Vasopressin",
    "Ephedrine",
    "Epinephrine",
    "Dopamine",
    "Dobutamine",
    "Lactated ringer",
    "Plasmalyte",
    "Albumin",
    "Packed RBC",
    "Plasma",
    "Sodium chloride 0.9%__true_fluid",
    "Sodium chloride 0.9%__flush",
    "Sodium chloride 0.9%__irrigation",
    "Sodium chloride 0.9%__carrier",
]

INFUSION_ACTIONS = {
    "started",
    "new bag",
    "rate change",
    "rate verify",
    "restarted",
    "restart",
    "stopped",
    "paused",
    "completed",
    "rate change dual sign",
    "rate verify dual sign",
}
INFUSION_STOP_ACTIONS = {"stopped", "paused", "completed"}
BOLUS_ACTIONS = {"given", "bolus", "given by other", "bolus from bag", "fluid - given by anesthesia"}
RATE_ANCHOR_ACTIONS = {
    "rate change",
    "rate verify",
    "restarted",
    "restart",
    "new bag",
    "started",
    "rate change dual sign",
    "rate verify dual sign",
    "iv resume",
    "iv resume dual sign",
    "ed continuing infusion",
}


def norm_text(v: object) -> str:
    if pd.isna(v):
        return ""
    return re.sub(r"\s+", " ", str(v).strip().lower())


def norm_unit(v: object) -> str:
    return norm_text(v)


def slugify(s: str) -> str:
    s = s.lower().strip().replace("%", "pct")
    s = re.sub(r"[^a-z0-9]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s if s else "na"


def load_cohort_windows() -> pd.DataFrame:
    usecols = [
        "LOG_ID",
        "OR_CASE_ID",
        "MRN",
        "or_in_time",
        "or_out_time",
        "anesthesia_start_time",
        "anesthesia_stop_time",
    ]
    c = pd.read_csv(COHORT_FILE, usecols=usecols, dtype=str, low_memory=False)
    for col in ["or_in_time", "or_out_time", "anesthesia_start_time", "anesthesia_stop_time"]:
        c[col] = pd.to_datetime(c[col], errors="coerce")
    c["intraop_start"] = c["anesthesia_start_time"].fillna(c["or_in_time"])
    c["intraop_end"] = c["anesthesia_stop_time"].fillna(c["or_out_time"])
    c = c.dropna(subset=["LOG_ID", "intraop_start", "intraop_end"]).copy()
    c["duration_min"] = ((c["intraop_end"] - c["intraop_start"]).dt.total_seconds() / 60.0).clip(lower=0)
    c["n_minutes"] = c["duration_min"].apply(lambda x: int(np.floor(x)) + 1).astype(int)
    c = c[c["n_minutes"] > 0].copy()
    return c


def build_minute_grid(cohort: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Tuple[int, int]]]:
    log_ids: List[str] = []
    case_ids: List[str] = []
    mrns: List[str] = []
    minute_idx_arrays: List[np.ndarray] = []
    loc: Dict[str, Tuple[int, int]] = {}
    cursor = 0

    for _, r in cohort.iterrows():
        log_id = str(r["LOG_ID"])
        n = int(r["n_minutes"])
        loc[log_id] = (cursor, n)
        cursor += n
        log_ids.extend([log_id] * n)
        case_ids.extend([str(r["OR_CASE_ID"])] * n)
        mrns.extend([str(r["MRN"])] * n)
        minute_idx_arrays.append(np.arange(n, dtype=np.int32))

    grid = pd.DataFrame(
        {
            "LOG_ID": log_ids,
            "OR_CASE_ID": case_ids,
            "MRN": mrns,
            "minute_index": np.concatenate(minute_idx_arrays) if minute_idx_arrays else np.array([], dtype=np.int32),
        }
    )
    return grid, loc


def safe_convert(value: float, src_unit: str, target_unit: str) -> Tuple[Optional[float], str]:
    s = norm_unit(src_unit)
    t = norm_unit(target_unit)
    if pd.isna(value):
        return None, "no_value"
    if not t:
        return None, "no_target_unit"
    if s == t:
        return float(value), "same_unit"
    if s == "mg" and t == "mcg":
        return float(value) * 1000.0, "safe_mg_to_mcg"
    if s == "mcg" and t == "mg":
        return float(value) / 1000.0, "safe_mcg_to_mg"
    if s == "g" and t == "mg":
        return float(value) * 1000.0, "safe_g_to_mg"
    if s == "mg" and t == "g":
        return float(value) / 1000.0, "safe_mg_to_g"
    return None, "unsafe_or_unknown_conversion"


def is_rate_like_unit(u: str) -> bool:
    uu = norm_unit(u)
    if uu in {"", "mg", "mcg", "ml", "g", "units"}:
        return False
    if ("/" in uu) or ("hr" in uu) or ("min" in uu):
        return True
    return uu in {"mcg/kg/min", "mcg/min", "mg/hr", "ml/hr", "units/min", "mcg/kg/hr", "mg/kg/hr"}


def choose_mode_unit(df: pd.DataFrame, mode: str, mode_col: str = "dosing_mode_v41") -> pd.Series:
    sub = df[df[mode_col] == mode].copy()
    sub = sub[sub["admin_sig_num"].notna()].copy()
    sub["unit_n"] = sub["DOSE_UNIT_NM"].map(norm_unit)
    sub = sub[sub["unit_n"] != ""].copy()
    if mode == "infusion":
        sub = sub[sub["action_n"].isin(RATE_ANCHOR_ACTIONS)].copy()
        sub = sub[sub["unit_n"].map(is_rate_like_unit)].copy()
    if len(sub) == 0:
        return pd.Series(dtype="object")
    m = (
        sub.groupby(["drug_model", "unit_n"], dropna=False)
        .size()
        .reset_index(name="n")
        .sort_values(["drug_model", "n"], ascending=[True, False])
    )
    mode_unit = m.drop_duplicates(subset=["drug_model"], keep="first").set_index("drug_model")["unit_n"]
    return mode_unit


def build_distribution(df: pd.DataFrame, unit_map: Dict[str, str], mode: str, mode_col: str = "dosing_mode_v41") -> Dict[str, Tuple[float, float]]:
    out: Dict[str, Tuple[float, float]] = {}
    sub = df[(df[mode_col] == mode) & (df["admin_sig_num"].notna())].copy()
    sub["unit_n"] = sub["DOSE_UNIT_NM"].map(norm_unit)
    for drug in CORE_DRUGS:
        target = unit_map.get(drug, "")
        if not target:
            continue
        d = sub[(sub["drug_model"] == drug) & (sub["unit_n"] == target)]["admin_sig_num"]
        if len(d) < 20:
            continue
        q1 = float(d.quantile(0.01))
        q99 = float(d.quantile(0.99))
        out[drug] = (q1, q99)
    return out


def in_plausible_range(value: float, bounds: Optional[Tuple[float, float]]) -> bool:
    if bounds is None or pd.isna(value):
        return False
    lo, hi = bounds
    return lo <= float(value) <= hi


def build_propofol_active_context(core: pd.DataFrame) -> Tuple[Dict[str, List[Tuple[int, int]]], Dict[str, List[int]]]:
    p = core[(core["drug_model"] == "Propofol") & (core["dosing_mode"] == "infusion")].copy()
    p = p.sort_values(["LOG_ID", "minute_index", "event_time"])

    intervals_by_log: Dict[str, List[Tuple[int, int]]] = {}
    anchors_by_log: Dict[str, List[int]] = {}

    for log_id, sub in p.groupby("LOG_ID", dropna=False):
        log_id = str(log_id)
        active = False
        start = None
        intervals: List[Tuple[int, int]] = []
        anchors: List[int] = []

        for _, r in sub.iterrows():
            if pd.isna(r.get("minute_index")):
                continue
            m = int(r["minute_index"])
            action = r["action_n"]
            val = r.get("admin_sig_num")
            unit_n = r["unit_n"]

            is_anchor = pd.notna(val) and action in RATE_ANCHOR_ACTIONS and is_rate_like_unit(unit_n)
            is_stop = action in INFUSION_STOP_ACTIONS and (pd.isna(val) or float(val) == 0.0)

            if is_anchor:
                anchors.append(m)
                if not active:
                    active = True
                    start = m
            if is_stop:
                if active and start is not None:
                    intervals.append((start, m))
                active = False
                start = None

        if active and start is not None:
            intervals.append((start, 10**9))

        intervals_by_log[log_id] = intervals
        anchors_by_log[log_id] = anchors

    return intervals_by_log, anchors_by_log


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    usecols = [
        "OR_CASE_ID",
        "LOG_ID",
        "MRN",
        "event_time",
        "minute_index",
        "drug_model",
        "semantic_channel",
        "dosing_mode",
        "MAR_ACTION_NM",
        "DOSE_UNIT_NM",
        "admin_sig_num",
        "DISPLAY_NAME",
        "MED_ROUTE_NM",
        "is_core",
        "is_systemic_for_quant",
    ]
    ev = pd.read_csv(V3_EVENT_FILE, usecols=usecols, low_memory=False)
    ev["is_core"] = ev["is_core"].astype(str).str.lower().isin(["true", "1"])
    ev["is_systemic_for_quant"] = ev["is_systemic_for_quant"].astype(str).str.lower().isin(["true", "1"])
    ev["admin_sig_num"] = pd.to_numeric(ev["admin_sig_num"], errors="coerce")
    ev["minute_index"] = pd.to_numeric(ev["minute_index"], errors="coerce")
    ev["event_time"] = pd.to_datetime(ev["event_time"], errors="coerce")
    ev["action_n"] = ev["MAR_ACTION_NM"].map(norm_text)
    ev["unit_n"] = ev["DOSE_UNIT_NM"].map(norm_unit)

    core = ev[
        (ev["is_core"])
        & (ev["is_systemic_for_quant"])
        & (ev["drug_model"].isin(CORE_DRUGS))
        & (ev["dosing_mode"].isin(["bolus", "infusion"]))
        & (ev["minute_index"].notna())
    ].copy()

    # V4.1.2: User global rule: ALL actions in BOLUS_ACTIONS (including 'given') 
    # with a non-rate numeric unit are strictly treated as 'bolus', 
    # regardless of drug or infusion context.
    core["dosing_mode_v41"] = core["dosing_mode"]
    
    global_bolus_mask = (
        core["action_n"].isin(BOLUS_ACTIONS)
        & core["admin_sig_num"].notna()
        & (~core["unit_n"].map(is_rate_like_unit))
    )
    core.loc[global_bolus_mask, "dosing_mode_v41"] = "bolus"

    # Write an empty reclass file to avoid breaking pipeline dependencies
    pd.DataFrame(columns=["LOG_ID", "propofol_reclass_flag"]).to_csv(RECLASS_FILE, index=False)

    bolus_mode = choose_mode_unit(core, "bolus", mode_col="dosing_mode_v41").to_dict()
    inf_mode = choose_mode_unit(core, "infusion", mode_col="dosing_mode_v41").to_dict()
    bolus_bounds = build_distribution(core, bolus_mode, "bolus", mode_col="dosing_mode_v41")
    inf_bounds = build_distribution(core, inf_mode, "infusion", mode_col="dosing_mode_v41")

    # Ensure every core drug has keys.
    for d in CORE_DRUGS:
        bolus_mode.setdefault(d, "")
        inf_mode.setdefault(d, "")

    unit_rows = []
    for d in CORE_DRUGS:
        unit_rows.append(
            {
                "drug_model": d,
                "bolus_primary_unit_mode": bolus_mode.get(d, ""),
                "infusion_primary_unit_mode": inf_mode.get(d, ""),
                "bolus_bounds_p01_p99": bolus_bounds.get(d, None),
                "infusion_bounds_p01_p99": inf_bounds.get(d, None),
            }
        )
    pd.DataFrame(unit_rows).to_csv(UNIT_DEF_FILE, index=False)

    cohort = load_cohort_windows()
    case_n_by_log = {str(k): int(v) for k, v in zip(cohort["LOG_ID"], cohort["n_minutes"])}
    grid, loc = build_minute_grid(cohort)
    n_rows = len(grid)

    col_map = {}
    arrays: Dict[str, np.ndarray] = {}
    for drug in CORE_DRUGS:
        dslug = slugify(drug)
        bunit = slugify(bolus_mode.get(drug, ""))
        iunit = slugify(inf_mode.get(drug, ""))
        col_map[drug] = {
            "bolus_dose": f"{dslug}__bolus_dose__{bunit}",
            "bolus_count": f"{dslug}__bolus_count",
            "inf_rate": f"{dslug}__inf_rate__{iunit}",
            "inf_on": f"{dslug}__inf_on",
        }
        arrays[col_map[drug]["bolus_dose"]] = np.zeros(n_rows, dtype=np.float32)
        arrays[col_map[drug]["bolus_count"]] = np.zeros(n_rows, dtype=np.int16)
        arrays[col_map[drug]["inf_rate"]] = np.zeros(n_rows, dtype=np.float32)
        arrays[col_map[drug]["inf_on"]] = np.zeros(n_rows, dtype=np.int8)

    # Keep a dedicated event-amount channel for reclassified propofol infusion mg events.
    propofol_inf_event_amount_col = "propofol__inf_event_amount__mg"
    arrays[propofol_inf_event_amount_col] = np.zeros(n_rows, dtype=np.float32)

    audit_rows = []

    core_b = core[core["dosing_mode_v41"] == "bolus"].copy()
    for _, r in core_b.iterrows():
        log_id = str(r["LOG_ID"])
        drug = r["drug_model"]
        if drug not in col_map or log_id not in loc:
            continue
        m = int(r["minute_index"])
        base, n = loc[log_id]
        if m < 0 or m >= n:
            continue
        idx = base + m
        cols = col_map[drug]
        arrays[cols["bolus_count"]][idx] += 1

        val = r["admin_sig_num"]
        if pd.isna(val):
            audit_rows.append(
                {
                    "LOG_ID": log_id,
                    "OR_CASE_ID": r.get("OR_CASE_ID"),
                    "drug_model": drug,
                    "dosing_mode": "bolus",
                    "event_time": r.get("event_time"),
                    "raw_value": val,
                    "raw_unit": r.get("DOSE_UNIT_NM"),
                    "target_unit": bolus_mode.get(drug, ""),
                    "audit_channel": "status_semantic",
                    "audit_reason": "bolus_missing_numeric",
                }
            )
            continue

        converted, reason = safe_convert(val, r.get("DOSE_UNIT_NM", ""), bolus_mode.get(drug, ""))
        if converted is not None:
            arrays[cols["bolus_dose"]][idx] += float(converted)
            continue

        # Distribution-based typo correction to primary unit scale (no conversion factor).
        if in_plausible_range(float(val), bolus_bounds.get(drug)) and r["action_n"] in BOLUS_ACTIONS:
            arrays[cols["bolus_dose"]][idx] += float(val)
            audit_rows.append(
                {
                    "LOG_ID": log_id,
                    "OR_CASE_ID": r.get("OR_CASE_ID"),
                    "drug_model": drug,
                    "dosing_mode": "bolus",
                    "event_time": r.get("event_time"),
                    "raw_value": val,
                    "raw_unit": r.get("DOSE_UNIT_NM"),
                    "target_unit": bolus_mode.get(drug, ""),
                    "audit_channel": "status_semantic",
                    "audit_reason": "unit_typo_corrected_by_distribution",
                }
            )
        else:
            audit_rows.append(
                {
                    "LOG_ID": log_id,
                    "OR_CASE_ID": r.get("OR_CASE_ID"),
                    "drug_model": drug,
                    "dosing_mode": "bolus",
                    "event_time": r.get("event_time"),
                    "raw_value": val,
                    "raw_unit": r.get("DOSE_UNIT_NM"),
                    "target_unit": bolus_mode.get(drug, ""),
                    "audit_channel": "true_conversion_issue",
                    "audit_reason": reason,
                }
            )

    # Reclassified infusion-event amount (propofol mg) channel:
    core_ie = core[(core["dosing_mode_v41"] == "infusion_event_amount") & (core["drug_model"] == "Propofol")].copy()
    for _, r in core_ie.iterrows():
        log_id = str(r["LOG_ID"])
        if log_id not in loc:
            continue
        m = int(r["minute_index"])
        base, n = loc[log_id]
        if m < 0 or m >= n:
            continue
        idx = base + m
        v = r["admin_sig_num"]
        if pd.notna(v):
            arrays[propofol_inf_event_amount_col][idx] += float(v)
            # Keep infusion exposure signal at that minute.
            arrays[col_map["Propofol"]["inf_on"]][idx] = 1
        audit_rows.append(
            {
                "LOG_ID": log_id,
                "OR_CASE_ID": r.get("OR_CASE_ID"),
                "drug_model": "Propofol",
                "dosing_mode": "infusion_event_amount",
                "event_time": r.get("event_time"),
                "raw_value": v,
                "raw_unit": r.get("DOSE_UNIT_NM"),
                "target_unit": "mg",
                "audit_channel": "status_semantic",
                "audit_reason": r.get("propofol_reclass_flag", "propofol_infusion_event_amount"),
            }
        )

    core_i = core[core["dosing_mode_v41"] == "infusion"].sort_values(["LOG_ID", "drug_model", "event_time"]).copy()
    for (log_id, drug), sub in core_i.groupby(["LOG_ID", "drug_model"], dropna=False):
        log_id = str(log_id)
        if drug not in col_map or log_id not in loc:
            continue
        case_n = case_n_by_log.get(log_id)
        if case_n is None:
            continue

        base, _ = loc[log_id]
        cols = col_map[drug]

        current_on = 0
        current_rate = np.nan
        current_unit = ""
        current_start = None

        for _, evr in sub.iterrows():
            ev_m = evr.get("minute_index")
            if pd.isna(ev_m):
                continue
            ev_m = int(ev_m)

            if current_start is not None and ev_m > current_start:
                s = max(0, current_start)
                e = min(case_n, ev_m)
                if e > s:
                    if current_on == 1:
                        arrays[cols["inf_on"]][base + s : base + e] = 1
                    if current_on == 1 and pd.notna(current_rate):
                        arrays[cols["inf_rate"]][base + s : base + e] = float(current_rate)

            action = evr["action_n"]
            val = evr["admin_sig_num"]
            unit_raw = evr.get("DOSE_UNIT_NM", "")
            target = inf_mode.get(drug, "")

            if action in INFUSION_STOP_ACTIONS and (pd.isna(val) or float(val) == 0.0):
                current_on = 0
                current_rate = np.nan
                current_unit = ""
                current_start = ev_m
                audit_rows.append(
                    {
                        "LOG_ID": log_id,
                        "OR_CASE_ID": evr.get("OR_CASE_ID"),
                        "drug_model": drug,
                        "dosing_mode": "infusion",
                        "event_time": evr.get("event_time"),
                        "raw_value": val,
                        "raw_unit": unit_raw,
                        "target_unit": target,
                        "audit_channel": "status_semantic",
                        "audit_reason": "stop_event_semantic",
                    }
                )
                continue

            if action == "new bag" and pd.isna(val):
                # Keep prior rate if exists; otherwise exposure starts with unknown rate.
                if current_start is None:
                    current_on = 1
                    current_rate = np.nan
                current_start = ev_m
                audit_rows.append(
                    {
                        "LOG_ID": log_id,
                        "OR_CASE_ID": evr.get("OR_CASE_ID"),
                        "drug_model": drug,
                        "dosing_mode": "infusion",
                        "event_time": evr.get("event_time"),
                        "raw_value": val,
                        "raw_unit": unit_raw,
                        "target_unit": target,
                        "audit_channel": "status_semantic",
                        "audit_reason": "new_bag_missing_rate_carry_forward",
                    }
                )
                continue

            if pd.notna(val):
                converted, reason = safe_convert(float(val), unit_raw, target)
                if converted is not None:
                    current_on = 1
                    current_rate = float(converted)
                    current_unit = target
                    current_start = ev_m
                    continue

                # Distribution-based typo correction.
                if in_plausible_range(float(val), inf_bounds.get(drug)) and action in INFUSION_ACTIONS.union({"given"}):
                    current_on = 1
                    current_rate = float(val)
                    current_unit = target
                    current_start = ev_m
                    audit_rows.append(
                        {
                            "LOG_ID": log_id,
                            "OR_CASE_ID": evr.get("OR_CASE_ID"),
                            "drug_model": drug,
                            "dosing_mode": "infusion",
                            "event_time": evr.get("event_time"),
                            "raw_value": val,
                            "raw_unit": unit_raw,
                            "target_unit": target,
                            "audit_channel": "status_semantic",
                            "audit_reason": "unit_typo_corrected_by_distribution",
                        }
                    )
                else:
                    current_on = 1
                    current_rate = np.nan
                    current_unit = ""
                    current_start = ev_m
                    audit_rows.append(
                        {
                            "LOG_ID": log_id,
                            "OR_CASE_ID": evr.get("OR_CASE_ID"),
                            "drug_model": drug,
                            "dosing_mode": "infusion",
                            "event_time": evr.get("event_time"),
                            "raw_value": val,
                            "raw_unit": unit_raw,
                            "target_unit": target,
                            "audit_channel": "true_conversion_issue",
                            "audit_reason": reason,
                        }
                    )
            else:
                # Missing numeric but infusion semantic event.
                current_on = 1 if action in INFUSION_ACTIONS or action == "given" else current_on
                if current_start is None:
                    current_start = ev_m
                else:
                    current_start = ev_m
                audit_rows.append(
                    {
                        "LOG_ID": log_id,
                        "OR_CASE_ID": evr.get("OR_CASE_ID"),
                        "drug_model": drug,
                        "dosing_mode": "infusion",
                        "event_time": evr.get("event_time"),
                        "raw_value": val,
                        "raw_unit": unit_raw,
                        "target_unit": target,
                        "audit_channel": "status_semantic",
                        "audit_reason": "infusion_semantic_missing_rate",
                    }
                )

        if current_start is not None and current_start < case_n:
            s = max(0, current_start)
            e = case_n
            if current_on == 1:
                arrays[cols["inf_on"]][base + s : base + e] = 1
            if current_on == 1 and pd.notna(current_rate):
                arrays[cols["inf_rate"]][base + s : base + e] = float(current_rate)

    for c, arr in arrays.items():
        grid[c] = arr
    grid.to_csv(CORE_WIDE_FILE, index=False)

    pd.DataFrame(audit_rows).to_csv(AUDIT_FILE, index=False)

    # Carry forward non-core outputs from v3 unchanged.
    pd.read_csv(V3_NONCORE_SPARSE, low_memory=False).to_csv(NONCORE_SPARSE_FILE, index=False)
    pd.read_csv(V3_NONCORE_GROUP, low_memory=False).to_csv(NONCORE_GROUP_FILE, index=False)

    aud = pd.DataFrame(audit_rows)
    summary = {
        "inputs": {
            "cohort": str(COHORT_FILE),
            "v3_event_all": str(V3_EVENT_FILE),
            "v3_noncore_sparse": str(V3_NONCORE_SPARSE),
            "v3_noncore_grouped": str(V3_NONCORE_GROUP),
        },
        "outputs": {
            "core_wide": str(CORE_WIDE_FILE),
            "audit": str(AUDIT_FILE),
            "propofol_reclass": str(RECLASS_FILE),
            "unit_definition": str(UNIT_DEF_FILE),
            "noncore_sparse": str(NONCORE_SPARSE_FILE),
            "noncore_grouped": str(NONCORE_GROUP_FILE),
        },
        "counts": {
            "core_event_rows_input": int(len(core)),
            "core_cases_input": int(core["LOG_ID"].nunique()),
            "core_wide_rows": int(len(grid)),
            "global_forced_to_bolus": int(global_bolus_mask.sum()),
            "audit_rows": int(len(aud)),
            "audit_status_semantic": int((aud["audit_channel"] == "status_semantic").sum()) if len(aud) else 0,
            "audit_true_conversion_issue": int((aud["audit_channel"] == "true_conversion_issue").sum()) if len(aud) else 0,
        },
    }
    with SUMMARY_FILE.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary["counts"], indent=2))


if __name__ == "__main__":
    main()
