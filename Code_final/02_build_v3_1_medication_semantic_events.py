"""
v3.1 - 将 Fluid - Given by Anesthesia 显式加入到动作分类列表中
改动：
  - BOLUS_ACTIONS 中增加 'fluid - given by anesthesia'
基于：build_v3_intraop_medication_pipeline.py
解决问题：防止由麻醉科系统录入的晶体/胶体补液记录因动作名称不匹配而被静默丢弃
"""
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


BASE = Path("/N/project/analgesia_perioperation")
PROJECT_DIR = BASE / "projects/data_process_ZZ/MOVER/Intraop_medication_time_window_only_5_1_2026"

def first_existing_path(*candidates: Path) -> Path:
    for p in candidates:
        if p.exists():
            return p
    return candidates[0]

COHORT_FILE = BASE / "data/MOVER/processed/final_single_mrn_single_login_with_definable_intraop_time.csv"
ARCHIVE_INTERMEDIATE_DIR = PROJECT_DIR / "Archive_5_16_2026/Data/Archive_intermediate_data_5_16_2026"
LAYER1_FILE = first_existing_path(
    PROJECT_DIR / "Data/layer1_raw_extract_5_3_2026/intraop_medications_layer1_time_window_raw.csv",
    ARCHIVE_INTERMEDIATE_DIR / "layer1_raw_extract_5_3_2026/intraop_medications_layer1_time_window_raw.csv",
)
MAP_FILE = first_existing_path(
    PROJECT_DIR / "Data/output/time_window_medications_ai_style_raw_formula_summary.csv",
    ARCHIVE_INTERMEDIATE_DIR / "output/time_window_medications_ai_style_raw_formula_summary.csv",
)

OUT_DIR = PROJECT_DIR / "Data/v3_1_medication_semantic_5_4_2026"
REPORT_DIR = PROJECT_DIR / "Reports/v3_1_medication_semantic_5_4_2026"

EVENT_ALL_FILE = OUT_DIR / "v3_model_med_event_all.csv"
CORE_WIDE_FILE = OUT_DIR / "v3_model_minute_wide_core.csv"
NONCORE_SPARSE_FILE = OUT_DIR / "v3_model_minute_noncore_sparse.csv"
NONCORE_GROUP_WIDE_FILE = OUT_DIR / "v3_model_minute_noncore_grouped_wide.csv"
AUDIT_FILE = OUT_DIR / "v3_unit_semantic_audit.csv"
SUMMARY_FILE = REPORT_DIR / "v3_pipeline_summary.json"
RULE_NOTE_FILE = REPORT_DIR / "v3_rules_and_notes.md"


RATE_UNITS = {
    "ml/hr",
    "mcg/kg/min",
    "mcg/min",
    "units/min",
    "units/hr",
    "mg/hr",
    "mg/kg/hr",
    "mcg/kg/hr",
    "mcg/hr",
    "g/hr",
    "mg/min",
    "mg/kg/min",
    "units/kg/hr",
    "units/kg/min",
    "ml/min",
}

INFUSION_ACTIONS = {
    "started",
    "new bag",
    "rate change",
    "rate verify",
    "restarted",
    "restart",
    "stopped",
    "paused",
    "rate change dual sign",
    "rate verify dual sign",
    "completed",
}
INFUSION_STOP_ACTIONS = {"stopped", "paused", "completed"}
BOLUS_ACTIONS = {"given", "bolus", "given by other", "bolus from bag", "fluid - given by anesthesia"}
STATUS_ACTIONS = {
    "mar hold",
    "mar unhold",
    "automatically held",
    "due",
    "missed",
    "held",
    "canceled entry",
    "see anesthesia documentation",
    "manual mar hold",
    "canceled entry",
    "pending",
}

LOCAL_ROUTE_TOKENS = [
    "infiltration",
    "subcutaneous",
    "subcut",
    "topical",
    "ophthalmic",
    "intravitreal",
    "intracameral",
    "intrathecal",
    "epidural",
    "perineural",
    "nerve block",
    "intranasal",
    "transdermal",
    "intralesional",
]

FLUSH_ROUTE_TOKENS = ["flush", "intracatheter"]
IRRIGATION_ROUTE_TOKENS = ["irrigation"]

CORE_CANONICAL_DRUGS = [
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

GENERIC_TO_CANONICAL = {
    "propofol": "Propofol",
    "remifentanil": "Remifentanil",
    "fentanyl": "Fentanyl",
    "sufentanil": "Sufentanil",
    "midazolam": "Midazolam",
    "dexmedetomidine": "Dexmedetomidine",
    "ketamine": "Ketamine",
    "norepinephrine": "Norepinephrine",
    "phenylephrine": "Phenylephrine",
    "vasopressin": "Vasopressin",
    "ephedrine": "Ephedrine",
    "epinephrine": "Epinephrine",
    "dopamine": "Dopamine",
    "dobutamine": "Dobutamine",
    "lactated ringer": "Lactated ringer",
    "plasmalyte": "Plasmalyte",
    "sodium chloride 0.9%": "Sodium chloride 0.9%",
    "albumin": "Albumin",
    "packed red blood cells": "Packed RBC",
    "red blood cells": "Packed RBC",
    "plasma": "Plasma",
}

CORE_PATTERNS = {
    "Propofol": re.compile(r"\bpropofol\b|diprivan", re.I),
    "Remifentanil": re.compile(r"\bremifentanil\b|ultiva", re.I),
    "Fentanyl": re.compile(r"\bfentanyl\b|sublimaze", re.I),
    "Sufentanil": re.compile(r"\bsufentanil\b|sufenta", re.I),
    "Midazolam": re.compile(r"\bmidazolam\b|versed", re.I),
    "Dexmedetomidine": re.compile(r"\bdexmedetomidine\b|precedex", re.I),
    "Ketamine": re.compile(r"\bketamine\b", re.I),
    "Norepinephrine": re.compile(r"\bnorepinephrine\b|levophed", re.I),
    "Phenylephrine": re.compile(r"\bphenylephrine\b|neo-synephrine", re.I),
    "Vasopressin": re.compile(r"\bvasopressin\b", re.I),
    "Ephedrine": re.compile(r"\bephedrine\b", re.I),
    "Epinephrine": re.compile(r"\bepinephrine\b|\badrenalin\b", re.I),
    "Dopamine": re.compile(r"\bdopamine\b|intropin", re.I),
    "Dobutamine": re.compile(r"\bdobutamine\b|dobutrex", re.I),
    "Lactated ringer": re.compile(r"lactated ringers?|(?<![a-z])lr(?![a-z])", re.I),
    "Sodium chloride 0.9%": re.compile(r"sodium chloride 0\.9|normal saline|(?<![a-z])ns(?![a-z])", re.I),
    "Plasmalyte": re.compile(r"plasma-lyte|plasmalyte", re.I),
    "Albumin": re.compile(r"\balbumin\b", re.I),
    "Packed RBC": re.compile(r"packed red blood cells?|prbc|red blood cells?", re.I),
    "Plasma": re.compile(r"fresh frozen plasma|ffp|plasma", re.I),
}

BOLUS_PREFERRED_UNIT = {
    "Propofol": "mg",
    "Remifentanil": "mcg",
    "Fentanyl": "mcg",
    "Sufentanil": "mcg",
    "Midazolam": "mg",
    "Dexmedetomidine": "mcg",
    "Ketamine": "mg",
    "Norepinephrine": "mcg",
    "Phenylephrine": "mcg",
    "Vasopressin": "units",
    "Ephedrine": "mg",
    "Epinephrine": "mcg",
    "Dopamine": "",
    "Dobutamine": "",
    "Lactated ringer": "ml",
    "Plasmalyte": "ml",
    "Albumin": "ml",
    "Packed RBC": "ml",
    "Plasma": "ml",
    "Sodium chloride 0.9%__true_fluid": "ml",
    "Sodium chloride 0.9%__flush": "",
    "Sodium chloride 0.9%__irrigation": "",
    "Sodium chloride 0.9%__carrier": "",
}
INF_PREFERRED_UNIT = {
    "Propofol": "mcg/kg/min",
    "Remifentanil": "mcg/kg/min",
    "Fentanyl": "mcg/kg/hr",
    "Sufentanil": "mcg/kg/hr",
    "Midazolam": "mg/hr",
    "Dexmedetomidine": "mcg/kg/hr",
    "Ketamine": "mg/kg/hr",
    "Norepinephrine": "mcg/min",
    "Phenylephrine": "mcg/min",
    "Vasopressin": "units/min",
    "Ephedrine": "",
    "Epinephrine": "mcg/min",
    "Dopamine": "mcg/kg/min",
    "Dobutamine": "mcg/kg/min",
    "Lactated ringer": "ml/hr",
    "Plasmalyte": "ml/hr",
    "Albumin": "ml/hr",
    "Packed RBC": "ml/hr",
    "Plasma": "ml/hr",
    "Sodium chloride 0.9%__true_fluid": "ml/hr",
    "Sodium chloride 0.9%__flush": "",
    "Sodium chloride 0.9%__irrigation": "",
    "Sodium chloride 0.9%__carrier": "",
}

NONCORE_GROUP_RULES = [
    ("neuromuscular", re.compile(r"rocuronium|succinylcholine|cisatracurium|vecuronium|sugammadex|neostigmine|glycopyrrolate", re.I)),
    ("antibiotic", re.compile(r"cef|vanco|piperacillin|ampicillin|clindamycin|gentamicin|tobramycin|levofloxacin|azithro", re.I)),
    ("antiemetic_steroid", re.compile(r"ondansetron|dexamethasone|metoclopramide|droperidol|promethazine|aprepitant", re.I)),
    ("analgesic_noncore", re.compile(r"hydromorphone|morphine|meperidine|ketorolac|acetaminophen|lidocaine|bupivacaine|liposomal", re.I)),
    ("electrolyte_or_replacement", re.compile(r"calcium|magnesium|potassium|sodium bicarbonate|phosphate", re.I)),
    ("anticoag_or_reversal", re.compile(r"heparin|protamine|enoxaparin|argatroban", re.I)),
    ("vasodilator_other_hemo", re.compile(r"nicardipine|nitroglycerin|clevidipine|esmolol|labetalol|hydralazine", re.I)),
    ("other_fluid_or_carrier", re.compile(r"ringer|sodium chloride|plasma-lyte|d5w|dextrose|iv soln|solution", re.I)),
]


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


def canonical_from_generic(generic: object) -> Optional[str]:
    g = norm_text(generic)
    if not g:
        return None
    return GENERIC_TO_CANONICAL.get(g)


def canonical_from_name(display_name: object, med_name: object) -> Optional[str]:
    text = f"{display_name or ''} || {med_name or ''}"
    for canonical, pat in CORE_PATTERNS.items():
        if pat.search(text):
            return canonical
    return None


def is_ns_related(display_name: object, med_name: object) -> bool:
    text = norm_text(f"{display_name} {med_name}")
    return bool(re.search(r"sodium chloride 0\.9|normal saline|(?<![a-z])ns(?![a-z])", text))


def classify_ns_subtype(display_name: object, med_name: object, route: object) -> str:
    d = norm_text(display_name)
    m = norm_text(med_name)
    r = norm_text(route)
    text = f"{d} || {m}"

    if any(t in r for t in IRRIGATION_ROUTE_TOKENS) or "irrigation" in text or "ir soln" in text:
        return "irrigation"
    if any(t in r for t in FLUSH_ROUTE_TOKENS) or "flush" in text:
        return "flush"

    carrier_tokens = [
        " in sodium chloride 0.9",
        " in ns ",
        "potassium chloride",
        "heparin",
        "cef",
        "vanco",
        "gentamicin",
        "tobramycin",
        "piperacillin",
        "hydromorphone",
        "nicardipine",
        "insulin",
        "levetiracetam",
        "methylpred",
        "tranexamic",
        "ivpb",
    ]
    if any(t in text for t in carrier_tokens):
        if "sodium chloride 0.9% infusion" not in text and "sodium chloride 0.9 % iv soln" not in text:
            return "carrier"
    return "true_fluid"


def classify_semantic_channel(row: pd.Series) -> str:
    action = norm_text(row.get("MAR_ACTION_NM", ""))
    route = norm_text(row.get("MED_ROUTE_NM", ""))
    display = row.get("DISPLAY_NAME", "")
    med_name = row.get("MEDICATION_NM", "")
    text = norm_text(f"{display} {med_name}")

    if action in STATUS_ACTIONS:
        return "status_only"

    if is_ns_related(display, med_name):
        ns_sub = classify_ns_subtype(display, med_name, route)
        return f"ns_{ns_sub}"

    if any(t in route for t in IRRIGATION_ROUTE_TOKENS) or "irrigation" in text:
        return "irrigation"
    if any(t in route for t in FLUSH_ROUTE_TOKENS) or "flush" in text:
        return "flush"
    if any(t in route for t in LOCAL_ROUTE_TOKENS):
        return "local_nonhemo"

    if " in sodium chloride 0.9" in text or " ivpb " in text:
        return "carrier_or_mixture"

    if "intra venous" in route or "intravenous" in route or route in {"iv", "intravenous"}:
        return "systemic_iv"
    if route == "":
        return "unknown_route"
    return "other_route"


def classify_dosing_mode(row: pd.Series) -> Tuple[str, str]:
    action = norm_text(row.get("MAR_ACTION_NM", ""))
    unit = norm_unit(row.get("DOSE_UNIT_NM", ""))
    display = norm_text(row.get("DISPLAY_NAME", ""))
    med_name = norm_text(row.get("MEDICATION_NM", ""))
    dose_num = row.get("admin_sig_num")

    if action in STATUS_ACTIONS:
        return "status", "status_action"

    looks_infusion = (
        unit in RATE_UNITS
        or action in INFUSION_ACTIONS
        or ("infusion" in display)
        or ("infusion" in med_name)
        or ("drip" in display)
        or ("pca" in display)
        or ("pcea" in display)
    )
    if looks_infusion:
        if pd.notna(dose_num):
            return "infusion", "infusion_semantic_numeric"
        return "infusion", "infusion_semantic_no_numeric"

    if action in BOLUS_ACTIONS:
        return "bolus", "bolus_action"

    if pd.notna(dose_num):
        return "bolus", "numeric_default_bolus"
    return "other", "no_numeric_no_semantic"


def try_safe_unit_convert(value: float, src_unit: str, target_unit: str) -> Tuple[Optional[float], str]:
    s = norm_unit(src_unit)
    t = norm_unit(target_unit)
    if pd.isna(value):
        return None, "no_value"
    if not t:
        return float(value), "no_target_unit"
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


def choose_primary_unit(counts: pd.Series, preferred_unit: str) -> str:
    if counts is None or len(counts) == 0:
        return ""
    pref = norm_unit(preferred_unit)
    if pref and pref in counts.index:
        return pref
    non_empty = counts[counts.index != ""]
    if len(non_empty) > 0:
        return str(non_empty.index[0])
    return str(counts.index[0])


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


def resolve_drug_standard(row: pd.Series) -> Optional[str]:
    g = canonical_from_generic(row.get("final_generic"))
    if g:
        return g
    return canonical_from_name(row.get("DISPLAY_NAME", ""), row.get("MEDICATION_NM", ""))


def map_noncore_group(row: pd.Series) -> str:
    text = norm_text(f"{row.get('final_generic', '')} {row.get('MEDICATION_NM', '')} {row.get('DISPLAY_NAME', '')}")
    cat = norm_text(row.get("final_category", ""))
    for name, pat in NONCORE_GROUP_RULES:
        if pat.search(text):
            return name
    if "antibiotic" in cat:
        return "antibiotic"
    if "antiemetic" in cat or "steroid" in cat:
        return "antiemetic_steroid"
    if "analges" in cat or "pain" in cat:
        return "analgesic_noncore"
    if "neuromuscular" in cat:
        return "neuromuscular"
    if "fluid" in cat or "electrolyte" in cat:
        return "other_fluid_or_carrier"
    return "other_noncore"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    map_cols = [
        "DISPLAY_NAME",
        "MEDICATION_NM",
        "MAR_ACTION_NM",
        "DOSE_UNIT_NM",
        "MED_ROUTE_NM",
        "final_category",
        "final_generic",
        "final_group_route",
    ]
    mapping = pd.read_csv(MAP_FILE, usecols=map_cols, dtype=str).drop_duplicates()
    meds = pd.read_csv(LAYER1_FILE, dtype=str, low_memory=False)
    meds = meds.merge(mapping, on=["DISPLAY_NAME", "MEDICATION_NM", "MAR_ACTION_NM", "DOSE_UNIT_NM", "MED_ROUTE_NM"], how="left")

    meds["event_time"] = pd.to_datetime(meds["event_time"], errors="coerce")
    meds["minutes_from_intraop_start"] = pd.to_numeric(meds["minutes_from_intraop_start"], errors="coerce")
    meds["minute_index"] = meds["minutes_from_intraop_start"].apply(lambda x: int(np.floor(x)) if pd.notna(x) and x >= 0 else pd.NA)
    meds["admin_sig_num"] = pd.to_numeric(meds["ADMIN_SIG"], errors="coerce")
    meds["dose_unit_n"] = meds["DOSE_UNIT_NM"].map(norm_unit)

    meds["drug_standard_base"] = meds.apply(resolve_drug_standard, axis=1)
    meds["semantic_channel"] = meds.apply(classify_semantic_channel, axis=1)
    mode_out = meds.apply(classify_dosing_mode, axis=1)
    meds["dosing_mode"] = [x[0] for x in mode_out]
    meds["mode_reason"] = [x[1] for x in mode_out]

    meds["drug_model"] = meds["drug_standard_base"]
    ns_mask = meds["drug_standard_base"] == "Sodium chloride 0.9%"
    meds.loc[ns_mask, "drug_model"] = meds.loc[ns_mask, "semantic_channel"].map(
        {
            "ns_true_fluid": "Sodium chloride 0.9%__true_fluid",
            "ns_flush": "Sodium chloride 0.9%__flush",
            "ns_irrigation": "Sodium chloride 0.9%__irrigation",
            "ns_carrier": "Sodium chloride 0.9%__carrier",
        }
    )

    meds["is_core"] = meds["drug_model"].isin(CORE_CANONICAL_DRUGS)
    meds["is_systemic_for_quant"] = meds["semantic_channel"].isin(["systemic_iv", "ns_true_fluid"])

    # Event-all output (first layer for audit/replay).
    event_all_cols = [
        "OR_CASE_ID",
        "LOG_ID",
        "MRN",
        "event_time",
        "minutes_from_intraop_start",
        "minute_index",
        "DISPLAY_NAME",
        "MEDICATION_NM",
        "MAR_ACTION_NM",
        "MED_ROUTE_NM",
        "ADMIN_SIG",
        "admin_sig_num",
        "DOSE_UNIT_NM",
        "dose_unit_n",
        "final_category",
        "final_generic",
        "final_group_route",
        "drug_standard_base",
        "drug_model",
        "semantic_channel",
        "dosing_mode",
        "mode_reason",
        "is_core",
        "is_systemic_for_quant",
    ]
    meds[event_all_cols].to_csv(EVENT_ALL_FILE, index=False)

    # Build core events with strict semantic filtering.
    core = meds[
        meds["is_core"]
        & meds["is_systemic_for_quant"]
        & meds["dosing_mode"].isin(["bolus", "infusion", "status"])
        & meds["minute_index"].notna()
    ].copy()

    core["dose_is_rate_unit"] = core["dose_unit_n"].isin(RATE_UNITS)
    core["infusion_numeric_value"] = np.where(
        (core["dosing_mode"] == "infusion") & (core["admin_sig_num"].notna()),
        core["admin_sig_num"],
        np.nan,
    )
    core["bolus_numeric_value"] = np.where(
        (core["dosing_mode"] == "bolus") & (core["admin_sig_num"].notna()),
        core["admin_sig_num"],
        np.nan,
    )

    core_bolus = core[core["dosing_mode"] == "bolus"].copy()
    core_inf = core[core["dosing_mode"] == "infusion"].copy()

    bolus_units = {}
    inf_units = {}
    unit_rows = []

    for drug in CORE_CANONICAL_DRUGS:
        bsub = core_bolus[core_bolus["drug_model"] == drug]
        isub = core_inf[core_inf["drug_model"] == drug]
        bcnt = bsub["dose_unit_n"].value_counts(dropna=False)
        icnt = isub["dose_unit_n"].value_counts(dropna=False)

        b_primary = choose_primary_unit(bcnt, BOLUS_PREFERRED_UNIT.get(drug, ""))
        i_primary = choose_primary_unit(icnt, INF_PREFERRED_UNIT.get(drug, ""))
        bolus_units[drug] = b_primary
        inf_units[drug] = i_primary
        unit_rows.append(
            {
                "drug_model": drug,
                "bolus_primary_unit": b_primary,
                "infusion_primary_unit": i_primary,
                "bolus_unit_top": " | ".join([f"{k}:{int(v)}" for k, v in bcnt.head(5).items()]) if len(bcnt) else "",
                "inf_unit_top": " | ".join([f"{k}:{int(v)}" for k, v in icnt.head(5).items()]) if len(icnt) else "",
            }
        )

    cohort = load_cohort_windows()
    case_n_by_log = {str(k): int(v) for k, v in zip(cohort["LOG_ID"], cohort["n_minutes"])}
    grid, loc = build_minute_grid(cohort)
    n_rows = len(grid)

    col_map = {}
    arrays: Dict[str, np.ndarray] = {}
    for drug in CORE_CANONICAL_DRUGS:
        dslug = slugify(drug)
        bunit = slugify(bolus_units.get(drug, ""))
        iunit = slugify(inf_units.get(drug, ""))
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

    audit_rows = []

    # Bolus fill: keep count for all valid bolus; dose only for safe unit conversions.
    for _, r in core_bolus.iterrows():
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

        val = r["bolus_numeric_value"]
        if pd.isna(val):
            continue
        converted, reason = try_safe_unit_convert(val, r["dose_unit_n"], bolus_units.get(drug, ""))
        if converted is None:
            audit_rows.append(
                {
                    "LOG_ID": log_id,
                    "OR_CASE_ID": r.get("OR_CASE_ID"),
                    "drug_model": drug,
                    "dosing_mode": "bolus",
                    "semantic_channel": r.get("semantic_channel"),
                    "event_time": r.get("event_time"),
                    "raw_value": val,
                    "raw_unit": r.get("DOSE_UNIT_NM"),
                    "target_unit": bolus_units.get(drug, ""),
                    "audit_reason": reason,
                }
            )
            continue
        arrays[cols["bolus_dose"]][idx] += float(converted)

    # Infusion minute fill: inf_on set for all infusion semantics; inf_rate only when unit safe.
    core_inf = core_inf.sort_values(["LOG_ID", "drug_model", "event_time"])
    for (log_id, drug), sub in core_inf.groupby(["LOG_ID", "drug_model"], dropna=False):
        log_id = str(log_id)
        if drug not in col_map or log_id not in loc:
            continue
        base, n = loc[log_id]
        cols = col_map[drug]
        events = sub.sort_values("event_time")

        current_value = np.nan
        current_time = None
        current_unit = ""

        case_n = case_n_by_log.get(log_id)
        if case_n is None:
            continue

        for _, ev in events.iterrows():
            ev_m = ev.get("minute_index")
            if pd.isna(ev_m):
                continue
            ev_m = int(ev_m)

            if current_time is not None and ev_m > current_time:
                s = max(0, current_time)
                e = min(case_n, ev_m)
                if e > s:
                    arrays[cols["inf_on"]][base + s : base + e] = 1
                    converted, reason = try_safe_unit_convert(current_value, current_unit, inf_units.get(drug, ""))
                    if converted is not None:
                        arrays[cols["inf_rate"]][base + s : base + e] = float(converted)
                    else:
                        audit_rows.append(
                            {
                                "LOG_ID": log_id,
                                "OR_CASE_ID": ev.get("OR_CASE_ID"),
                                "drug_model": drug,
                                "dosing_mode": "infusion",
                                "semantic_channel": ev.get("semantic_channel"),
                                "event_time": ev.get("event_time"),
                                "raw_value": current_value,
                                "raw_unit": current_unit,
                                "target_unit": inf_units.get(drug, ""),
                                "audit_reason": reason,
                            }
                        )

            action = norm_text(ev.get("MAR_ACTION_NM", ""))
            if action in INFUSION_STOP_ACTIONS:
                current_value = 0.0
                current_unit = ev.get("dose_unit_n", "")
                current_time = ev_m
                continue

            if pd.notna(ev.get("infusion_numeric_value")):
                current_value = float(ev["infusion_numeric_value"])
                current_unit = ev.get("dose_unit_n", "")
                current_time = ev_m
            elif current_time is None:
                current_value = np.nan
                current_unit = ""
                current_time = ev_m

        if current_time is not None and current_time < case_n:
            s = max(0, current_time)
            e = case_n
            arrays[cols["inf_on"]][base + s : base + e] = 1
            converted, reason = try_safe_unit_convert(current_value, current_unit, inf_units.get(drug, ""))
            if converted is not None:
                arrays[cols["inf_rate"]][base + s : base + e] = float(converted)
            else:
                audit_rows.append(
                    {
                        "LOG_ID": log_id,
                        "OR_CASE_ID": events["OR_CASE_ID"].iloc[-1],
                        "drug_model": drug,
                        "dosing_mode": "infusion",
                        "semantic_channel": events["semantic_channel"].iloc[-1],
                        "event_time": events["event_time"].iloc[-1],
                        "raw_value": current_value,
                        "raw_unit": current_unit,
                        "target_unit": inf_units.get(drug, ""),
                        "audit_reason": reason,
                    }
                )

    for col, arr in arrays.items():
        grid[col] = arr
    grid.to_csv(CORE_WIDE_FILE, index=False)

    # Non-core tables: same event logic, different storage format.
    noncore = meds[~meds["is_core"] & meds["minute_index"].notna()].copy()
    noncore["drug_noncore"] = noncore["final_generic"].fillna(noncore["MEDICATION_NM"]).fillna(noncore["DISPLAY_NAME"])
    noncore["drug_noncore"] = noncore["drug_noncore"].astype(str).str.strip()
    noncore["noncore_group"] = noncore.apply(map_noncore_group, axis=1)
    noncore["bolus_dose_value"] = np.where(noncore["dosing_mode"] == "bolus", noncore["admin_sig_num"], np.nan)
    noncore["inf_rate_value"] = np.where(noncore["dosing_mode"] == "infusion", noncore["admin_sig_num"], np.nan)
    noncore["inf_on"] = np.where(noncore["dosing_mode"] == "infusion", 1, 0)

    noncore_sparse = (
        noncore.groupby(
            ["OR_CASE_ID", "LOG_ID", "MRN", "minute_index", "drug_noncore", "DOSE_UNIT_NM", "semantic_channel", "dosing_mode"],
            dropna=False,
        )
        .agg(
            bolus_dose_value=("bolus_dose_value", lambda x: pd.to_numeric(x, errors="coerce").sum(min_count=1)),
            bolus_count=("dosing_mode", lambda x: int((x == "bolus").sum())),
            inf_rate_value=("inf_rate_value", lambda x: pd.to_numeric(x, errors="coerce").max()),
            inf_on=("inf_on", "max"),
            event_rows=("drug_noncore", "size"),
        )
        .reset_index()
    )
    noncore_sparse["bolus_dose_value"] = noncore_sparse["bolus_dose_value"].fillna(0.0)
    noncore_sparse["inf_rate_value"] = noncore_sparse["inf_rate_value"].fillna(0.0)
    noncore_sparse.to_csv(NONCORE_SPARSE_FILE, index=False)

    # Grouped wide non-core: category level counts/on (unit-safe across mixed meds).
    # NOTE:
    # Use LOG_ID + minute_index as pivot index to avoid dropping rows when OR_CASE_ID is missing.
    # OR_CASE_ID / MRN are re-attached from LOG_ID-level lookup afterwards.
    id_lookup = (
        noncore.groupby("LOG_ID", dropna=False)
        .agg(
            OR_CASE_ID=(
                "OR_CASE_ID",
                lambda x: next((v for v in x if pd.notna(v) and str(v).strip() != ""), np.nan),
            ),
            MRN=("MRN", lambda x: next((v for v in x if pd.notna(v) and str(v).strip() != ""), np.nan)),
        )
        .reset_index()
    )
    noncore_grp = (
        noncore.groupby(["LOG_ID", "minute_index", "noncore_group"], dropna=False)
        .agg(
            bolus_count=("dosing_mode", lambda x: int((x == "bolus").sum())),
            inf_on=("inf_on", "max"),
            event_count=("noncore_group", "size"),
        )
        .reset_index()
    )
    g_bolus = noncore_grp.pivot_table(
        index=["LOG_ID", "minute_index"],
        columns="noncore_group",
        values="bolus_count",
        aggfunc="sum",
        fill_value=0,
    )
    g_inf = noncore_grp.pivot_table(
        index=["LOG_ID", "minute_index"],
        columns="noncore_group",
        values="inf_on",
        aggfunc="max",
        fill_value=0,
    )
    g_evt = noncore_grp.pivot_table(
        index=["LOG_ID", "minute_index"],
        columns="noncore_group",
        values="event_count",
        aggfunc="sum",
        fill_value=0,
    )

    g_bolus.columns = [f"{slugify(c)}__bolus_count" for c in g_bolus.columns]
    g_inf.columns = [f"{slugify(c)}__inf_on" for c in g_inf.columns]
    g_evt.columns = [f"{slugify(c)}__event_count" for c in g_evt.columns]

    noncore_group_wide = pd.concat([g_bolus, g_inf, g_evt], axis=1).reset_index()
    noncore_group_wide = noncore_group_wide.merge(id_lookup, on="LOG_ID", how="left")
    lead_cols = ["OR_CASE_ID", "LOG_ID", "MRN", "minute_index"]
    other_cols = [c for c in noncore_group_wide.columns if c not in lead_cols]
    noncore_group_wide = noncore_group_wide[lead_cols + other_cols]
    noncore_group_wide.to_csv(NONCORE_GROUP_WIDE_FILE, index=False)

    audit_df = pd.DataFrame(audit_rows)
    if len(audit_df) == 0:
        audit_df = pd.DataFrame(
            columns=[
                "LOG_ID",
                "OR_CASE_ID",
                "drug_model",
                "dosing_mode",
                "semantic_channel",
                "event_time",
                "raw_value",
                "raw_unit",
                "target_unit",
                "audit_reason",
            ]
        )
    audit_df.to_csv(AUDIT_FILE, index=False)

    unit_summary_df = pd.DataFrame(unit_rows)
    unit_summary_df.to_csv(REPORT_DIR / "v3_core_primary_units.csv", index=False)

    summary = {
        "inputs": {
            "cohort_file": str(COHORT_FILE),
            "layer1_file": str(LAYER1_FILE),
            "mapping_file": str(MAP_FILE),
        },
        "outputs": {
            "event_all": str(EVENT_ALL_FILE),
            "core_wide": str(CORE_WIDE_FILE),
            "noncore_sparse": str(NONCORE_SPARSE_FILE),
            "noncore_grouped_wide": str(NONCORE_GROUP_WIDE_FILE),
            "audit": str(AUDIT_FILE),
            "unit_summary": str(REPORT_DIR / "v3_core_primary_units.csv"),
        },
        "counts": {
            "layer1_rows": int(len(meds)),
            "event_all_rows": int(len(meds)),
            "core_rows_after_semantic_filter": int(len(core)),
            "core_cases": int(core["LOG_ID"].nunique()),
            "core_wide_rows": int(len(grid)),
            "noncore_rows": int(len(noncore)),
            "noncore_unique_drugs": int(noncore["drug_noncore"].nunique()),
            "noncore_sparse_rows": int(len(noncore_sparse)),
            "noncore_grouped_wide_rows": int(len(noncore_group_wide)),
            "audit_rows": int(len(audit_df)),
        },
        "semantic_channel_counts": meds["semantic_channel"].value_counts(dropna=False).to_dict(),
        "dosing_mode_counts": meds["dosing_mode"].value_counts(dropna=False).to_dict(),
    }
    with SUMMARY_FILE.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    notes = """# V3 Rules (Implemented)

1. Sequence is fixed:
   semantic channel -> dosing mode -> unit handling.
2. Dosing mode uses DISPLAY_NAME + route + unit + action semantics.
3. Unit conversion is safety-first; unknown/unsafe conversions go to audit only.
4. Core wide table keeps:
   - bolus dose + bolus count
   - infusion rate + inf_on
5. Non-core is fully extracted and exported as:
   - minute sparse (drug-level)
   - grouped wide (category-level)
"""
    RULE_NOTE_FILE.write_text(notes, encoding="utf-8")

    print(json.dumps(summary["counts"], indent=2))


if __name__ == "__main__":
    main()
