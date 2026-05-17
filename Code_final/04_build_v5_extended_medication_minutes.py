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

OUT_DIR = PROJECT_DIR / "Data/v5_extended_meds_refined_5_4_2026"
REPORT_DIR = PROJECT_DIR / "Reports/v5_extended_meds_refined_5_4_2026"

V5_WIDE_FILE = OUT_DIR / "v5_model_minute_wide_extended_core.csv"
AUDIT_FILE = OUT_DIR / "v5_extended_core_audit.csv"
SUMMARY_FILE = REPORT_DIR / "v5_extended_pipeline_summary.json"

INFUSION_ACTIONS = {
    "started", "new bag", "rate change", "rate verify", "restarted", "restart",
    "stopped", "paused", "completed", "rate change dual sign", "rate verify dual sign"
}
INFUSION_STOP_ACTIONS = {"stopped", "paused", "completed"}
BOLUS_ACTIONS = {"given", "bolus", "given by other", "bolus from bag", "fluid - given by anesthesia"}
RATE_ANCHOR_ACTIONS = {
    "rate change", "rate verify", "restarted", "restart", "new bag", "started",
    "rate change dual sign", "rate verify dual sign", "iv resume", "iv resume dual sign",
    "ed continuing infusion"
}

BASE_DRUG_PATTERNS = {
    "Lidocaine": re.compile(r"lidocaine", re.I),
    "Hydromorphone": re.compile(r"hydromorphone|dilaudid", re.I),
    "Bupivacaine": re.compile(r"bupivacaine|marcaine|sensorcaine", re.I),
    "Acetaminophen": re.compile(r"acetaminophen|ofirmev", re.I),
    "Ketorolac": re.compile(r"ketorolac|toradol", re.I),
    "Morphine": re.compile(r"morphine", re.I),
    "Rocuronium": re.compile(r"rocuronium|zemuron", re.I),
    "Sugammadex": re.compile(r"sugammadex|bridion", re.I),
    "Neostigmine": re.compile(r"neostigmine", re.I),
    "Succinylcholine": re.compile(r"succinylcholine|quelicin", re.I),
    "Vecuronium": re.compile(r"vecuronium", re.I),
    "Cisatracurium": re.compile(r"cisatracurium|nimbex", re.I),
    "Glycopyrrolate": re.compile(r"glycopyrrolate|robinul", re.I),
    "Esmolol": re.compile(r"esmolol|brevibloc", re.I),
    "Calcium chloride": re.compile(r"calcium chloride", re.I),
    "Labetalol": re.compile(r"labetalol|trandate", re.I),
    "Hydralazine": re.compile(r"hydralazine|apresoline", re.I),
    "Nitroglycerin": re.compile(r"nitroglycerin|tridil", re.I),
    "Nicardipine": re.compile(r"nicardipine|cardene", re.I),
    "Metoprolol": re.compile(r"metoprolol|lopressor", re.I),
    "Ondansetron": re.compile(r"ondansetron|zofran", re.I),
    "Dexamethasone": re.compile(r"dexamethasone|decadron", re.I),
    "Metoclopramide": re.compile(r"metoclopramide|reglan", re.I),
    "Cefazolin": re.compile(r"cefazolin|ancef", re.I),
    "Metronidazole": re.compile(r"metronidazole|flagyl", re.I),
    "Vancomycin": re.compile(r"vancomycin", re.I),
    "Clindamycin": re.compile(r"clindamycin|cleocin", re.I),
    "Ceftriaxone": re.compile(r"ceftriaxone|rocephin", re.I),
    "Heparin": re.compile(r"heparin", re.I),
    "Insulin": re.compile(r"insulin", re.I),
    "Thrombin": re.compile(r"thrombin", re.I),
    "Protamine": re.compile(r"protamine", re.I),
    "Tranexamic": re.compile(r"tranexamic|txa", re.I),
    "Sodium bicarbonate": re.compile(r"sodium bicarbonate", re.I),
    "Furosemide": re.compile(r"furosemide|lasix", re.I),
    "Mannitol": re.compile(r"mannitol", re.I),
    "Magnesium sulfate": re.compile(r"magnesium sulfate", re.I),
}

EXTENDED_CONFIG = {
    "Lidocaine": [
        {"feature": "Lidocaine_IV", "t_unit": "mg", "routes": ["systemic_iv"]},
        {"feature": "Lidocaine_Local", "t_unit": "ml", "routes": ["local_nonhemo", "other_route", "unknown_route", "irrigation"]}
    ],
    "Hydromorphone": [
        {"feature": "Hydromorphone_IV", "t_unit": "mg", "routes": ["systemic_iv"]},
        {"feature": "Hydromorphone_Epidural", "t_unit": "ml", "routes": ["local_nonhemo", "other_route"]}
    ],
    "Bupivacaine": [
        {"feature": "Bupivacaine_Local", "t_unit": "ml", "routes": ["local_nonhemo", "other_route", "unknown_route", "irrigation"]}
    ],
    "Acetaminophen": [
        {"feature": "Acetaminophen_IV", "t_unit": "mg", "routes": ["systemic_iv"]}
    ],
    "Ketorolac": [
        {"feature": "Ketorolac_IV", "t_unit": "mg", "routes": ["systemic_iv"]}
    ],
    "Morphine": [
        {"feature": "Morphine_IV", "t_unit": "mg", "routes": ["systemic_iv"]},
        {"feature": "Morphine_Epidural", "t_unit": "mg", "routes": ["local_nonhemo", "other_route"]}
    ],
    "Rocuronium": [{"feature": "Rocuronium_IV", "t_unit": "mg", "routes": ["systemic_iv"]}],
    "Sugammadex": [{"feature": "Sugammadex_IV", "t_unit": "mg", "routes": ["systemic_iv"]}],
    "Neostigmine": [{"feature": "Neostigmine_IV", "t_unit": "mg", "routes": ["systemic_iv"]}],
    "Succinylcholine": [{"feature": "Succinylcholine_IV", "t_unit": "mg", "routes": ["systemic_iv"]}],
    "Vecuronium": [{"feature": "Vecuronium_IV", "t_unit": "mg", "routes": ["systemic_iv"]}],
    "Cisatracurium": [{"feature": "Cisatracurium_IV", "t_unit": "mg", "routes": ["systemic_iv"]}],
    "Glycopyrrolate": [{"feature": "Glycopyrrolate_IV", "t_unit": "mg", "routes": ["systemic_iv"]}],
    "Esmolol": [{"feature": "Esmolol_IV", "t_unit": "mg", "i_unit": "mcg/kg/min", "routes": ["systemic_iv"]}],
    "Calcium chloride": [{"feature": "Calcium_chloride_IV", "t_unit": "mg", "routes": ["systemic_iv"]}],
    "Labetalol": [{"feature": "Labetalol_IV", "t_unit": "mg", "routes": ["systemic_iv"]}],
    "Hydralazine": [{"feature": "Hydralazine_IV", "t_unit": "mg", "routes": ["systemic_iv"]}],
    "Nitroglycerin": [{"feature": "Nitroglycerin_IV", "t_unit": "mcg", "i_unit": "mcg/min", "routes": ["systemic_iv"]}],
    "Nicardipine": [{"feature": "Nicardipine_IV", "t_unit": "mg", "i_unit": "mg/hr", "routes": ["systemic_iv"]}],
    "Metoprolol": [{"feature": "Metoprolol_IV", "t_unit": "mg", "routes": ["systemic_iv"]}],
    "Ondansetron": [{"feature": "Ondansetron_IV", "t_unit": "mg", "routes": ["systemic_iv"]}],
    "Dexamethasone": [{"feature": "Dexamethasone_IV", "t_unit": "mg", "routes": ["systemic_iv"]}],
    "Metoclopramide": [{"feature": "Metoclopramide_IV", "t_unit": "mg", "routes": ["systemic_iv"]}],
    "Cefazolin": [{"feature": "Cefazolin_IV", "t_unit": "mg", "routes": ["systemic_iv", "carrier_or_mixture"]}],
    "Metronidazole": [{"feature": "Metronidazole_IV", "t_unit": "mg", "routes": ["systemic_iv", "carrier_or_mixture"]}],
    "Vancomycin": [{"feature": "Vancomycin_IV", "t_unit": "mg", "routes": ["systemic_iv", "carrier_or_mixture"]}],
    "Clindamycin": [{"feature": "Clindamycin_IV", "t_unit": "mg", "routes": ["systemic_iv", "carrier_or_mixture"]}],
    "Ceftriaxone": [{"feature": "Ceftriaxone_IV", "t_unit": "mg", "routes": ["systemic_iv", "carrier_or_mixture"]}],
    "Heparin": [{"feature": "Heparin_IV", "t_unit": "Units", "i_unit": "Units/hr", "routes": ["systemic_iv"]}],
    "Insulin": [{"feature": "Insulin_IV", "t_unit": "Units", "i_unit": "Units/hr", "routes": ["systemic_iv"]}],
    "Thrombin": [{"feature": "Thrombin_Local", "t_unit": "Units", "routes": ["other_route", "local_nonhemo"]}],
    "Protamine": [{"feature": "Protamine_IV", "t_unit": "mg", "routes": ["systemic_iv"]}],
    "Tranexamic": [{"feature": "Tranexamic_IV", "t_unit": "mg", "i_unit": "mg/hr", "routes": ["systemic_iv"]}],
    "Sodium bicarbonate": [{"feature": "Sodium_bicarbonate_IV", "t_unit": "mEq", "routes": ["systemic_iv"]}],
    "Furosemide": [{"feature": "Furosemide_IV", "t_unit": "mg", "routes": ["systemic_iv"]}],
    "Mannitol": [{"feature": "Mannitol_IV", "t_unit": "g", "routes": ["systemic_iv"]}],
    "Magnesium sulfate": [{"feature": "Magnesium_sulfate_IV", "t_unit": "g", "routes": ["systemic_iv"]}],
}

def norm_text(v: object) -> str:
    if pd.isna(v): return ""
    return re.sub(r"\s+", " ", str(v).strip().lower())

def slugify(s: str) -> str:
    s = s.lower().strip().replace("%", "pct")
    s = re.sub(r"[^a-z0-9]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s if s else "na"

def is_rate_like_unit(u: str) -> bool:
    uu = norm_text(u)
    if uu in {"", "mg", "mcg", "ml", "g", "units", "meq"}: return False
    if ("/" in uu) or ("hr" in uu) or ("min" in uu): return True
    return uu in {"mcg/kg/min", "mcg/min", "mg/hr", "ml/hr", "units/min", "mcg/kg/hr", "mg/kg/hr"}

def safe_convert(value: float, src_unit: str, target_unit: str) -> Tuple[Optional[float], str]:
    s = norm_text(src_unit)
    t = norm_text(target_unit)
    if pd.isna(value): return None, "no_value"
    if not t: return float(value), "no_target_unit"
    if s == t: return float(value), "same_unit"
    if s == "mg" and t == "mcg": return float(value) * 1000.0, "safe_mg_to_mcg"
    if s == "mcg" and t == "mg": return float(value) / 1000.0, "safe_mcg_to_mg"
    if s == "g" and t == "mg": return float(value) * 1000.0, "safe_g_to_mg"
    if s == "mg" and t == "g": return float(value) / 1000.0, "safe_mg_to_g"
    return None, "unsafe_or_unknown_conversion"

def match_base_drug(row: pd.Series) -> Optional[str]:
    text = norm_text(f"{row.get('final_generic', '')} || {row.get('MEDICATION_NM', '')} || {row.get('DISPLAY_NAME', '')}")
    for b, pat in BASE_DRUG_PATTERNS.items():
        if pat.search(text):
            return b
    return None

def load_cohort_windows() -> pd.DataFrame:
    usecols = ["LOG_ID", "OR_CASE_ID", "MRN", "or_in_time", "or_out_time", "anesthesia_start_time", "anesthesia_stop_time"]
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
    log_ids, case_ids, mrns, minute_idx_arrays = [], [], [], []
    loc = {}
    cursor = 0
    for _, r in cohort.iterrows():
        log_id, n = str(r["LOG_ID"]), int(r["n_minutes"])
        loc[log_id] = (cursor, n)
        cursor += n
        log_ids.extend([log_id] * n)
        case_ids.extend([str(r["OR_CASE_ID"])] * n)
        mrns.extend([str(r["MRN"])] * n)
        minute_idx_arrays.append(np.arange(n, dtype=np.int32))
    grid = pd.DataFrame({
        "LOG_ID": log_ids, "OR_CASE_ID": case_ids, "MRN": mrns,
        "minute_index": np.concatenate(minute_idx_arrays) if minute_idx_arrays else np.array([], dtype=np.int32),
    })
    return grid, loc

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    
    meds = pd.read_csv(V3_EVENT_FILE, low_memory=False)
    meds["admin_sig_num"] = pd.to_numeric(meds["admin_sig_num"], errors="coerce")
    meds["minute_index"] = pd.to_numeric(meds["minute_index"], errors="coerce")
    meds["action_n"] = meds["MAR_ACTION_NM"].map(norm_text)
    meds["unit_n"] = meds["DOSE_UNIT_NM"].map(norm_text)
    
    # Filter to events that have a minute index
    meds = meds[meds["minute_index"].notna()].copy()
    
    # Identify extended drugs
    meds["base_drug"] = meds.apply(match_base_drug, axis=1)
    core = meds[meds["base_drug"].notna()].copy()
    
    # Apply Global Bolus Override
    global_bolus_mask = (
        core["action_n"].isin(BOLUS_ACTIONS)
        & core["admin_sig_num"].notna()
        & (~core["unit_n"].map(is_rate_like_unit))
    )
    core.loc[global_bolus_mask, "dosing_mode"] = "bolus"
    
    # Step 1: Assign to specific extended features based on unit and route
    assignments = []
    for idx, r in core.iterrows():
        base = r["base_drug"]
        configs = EXTENDED_CONFIG[base]
        semantic = r["semantic_channel"]
        dmode = r["dosing_mode"]
        val = r["admin_sig_num"]
        unit = r["unit_n"]
        action = r["action_n"]
        
        assigned = False
        for cfg in configs:
            if semantic not in cfg["routes"]: continue
            target_u = cfg["t_unit"]
            inf_target_u = cfg.get("i_unit", target_u)
            
            if dmode == "bolus" and pd.notna(val):
                cv, reason = safe_convert(val, unit, target_u)
                if cv is not None:
                    assignments.append((idx, cfg["feature"], "bolus", cv, target_u, reason))
                    assigned = True
                    break
            elif dmode == "infusion":
                cv, reason = None, "infusion_event"
                if pd.notna(val):
                    cv, reason = safe_convert(val, unit, inf_target_u)
                if cv is not None or action in INFUSION_STOP_ACTIONS or action in INFUSION_ACTIONS:
                    assignments.append((idx, cfg["feature"], "infusion", cv, inf_target_u, reason))
                    assigned = True
                    break
        
        if not assigned and pd.notna(val):
            assignments.append((idx, "UNASSIGNED", dmode, val, unit, "failed_lock"))
            
    ass_df = pd.DataFrame(assignments, columns=["idx", "ext_feature", "ext_mode", "ext_val", "ext_unit", "reason"]).set_index("idx")
    core = core.join(ass_df)
    
    # Step 2: Build distributions for typo correction
    bounds = {}
    for feat in [c["feature"] for cfgs in EXTENDED_CONFIG.values() for c in cfgs]:
        s = core[(core["ext_feature"] == feat) & (core["ext_mode"] == "bolus")]["ext_val"].dropna()
        if len(s) > 10:
            bounds[feat] = (float(s.quantile(0.01)), float(s.quantile(0.99)))
            
    # Step 3: Second pass typo correction for UNASSIGNED
    for idx, r in core[core["ext_feature"] == "UNASSIGNED"].iterrows():
        base = r["base_drug"]
        for cfg in EXTENDED_CONFIG[base]:
            if r["semantic_channel"] not in cfg["routes"]: continue
            feat = cfg["feature"]
            val = r["ext_val"]
            if pd.notna(val) and feat in bounds:
                lo, hi = bounds[feat]
                if lo <= val <= hi and r["action_n"] in BOLUS_ACTIONS:
                    core.at[idx, "ext_feature"] = feat
                    core.at[idx, "ext_mode"] = "bolus"
                    core.at[idx, "ext_val"] = float(val)
                    core.at[idx, "ext_unit"] = cfg["t_unit"]
                    core.at[idx, "reason"] = "typo_corrected"
                    break
                    
    # Keep only successfully assigned events
    assigned_core = core[core["ext_feature"] != "UNASSIGNED"].copy()
    assigned_core = assigned_core[assigned_core["ext_feature"].notna()].copy()
    
    cohort = load_cohort_windows()
    case_n_by_log = {str(k): int(v) for k, v in zip(cohort["LOG_ID"], cohort["n_minutes"])}
    grid, loc = build_minute_grid(cohort)
    
    arrays = {}
    col_map = {}
    for feat in [c["feature"] for cfgs in EXTENDED_CONFIG.values() for c in cfgs]:
        cfg = next(c for cfgs in EXTENDED_CONFIG.values() for c in cfgs if c["feature"] == feat)
        bunit = slugify(cfg["t_unit"])
        iunit = slugify(cfg.get("i_unit", cfg["t_unit"]))
        col_map[feat] = {
            "bolus_dose": f"{feat.lower()}__bolus_dose__{bunit}",
            "bolus_count": f"{feat.lower()}__bolus_count",
            "inf_rate": f"{feat.lower()}__inf_rate__{iunit}",
            "inf_on": f"{feat.lower()}__inf_on"
        }
        for col in col_map[feat].values():
            dtype = np.int16 if "count" in col else (np.int8 if "inf_on" in col else np.float32)
            arrays[col] = np.zeros(len(grid), dtype=dtype)
            
    audit_rows = []
    
    # Process Bolus
    core_b = assigned_core[assigned_core["ext_mode"] == "bolus"]
    for _, r in core_b.iterrows():
        log_id = str(r["LOG_ID"])
        if log_id not in loc: continue
        m = int(r["minute_index"])
        base_idx, n = loc[log_id]
        if m < 0 or m >= n: continue
        
        idx = base_idx + m
        feat = r["ext_feature"]
        cols = col_map[feat]
        
        arrays[cols["bolus_count"]][idx] += 1
        arrays[cols["bolus_dose"]][idx] += float(r["ext_val"])
        
    # Process Infusions
    core_i = assigned_core[assigned_core["ext_mode"] == "infusion"].sort_values(["LOG_ID", "ext_feature", "event_time"])
    for (log_id, feat), sub in core_i.groupby(["LOG_ID", "ext_feature"]):
        log_id = str(log_id)
        if log_id not in loc: continue
        case_n = case_n_by_log.get(log_id)
        if not case_n: continue
        
        base_idx, _ = loc[log_id]
        cols = col_map[feat]
        
        current_on = 0
        current_rate = np.nan
        current_start = None
        
        for _, evr in sub.iterrows():
            ev_m = evr.get("minute_index")
            if pd.isna(ev_m): continue
            ev_m = int(ev_m)
            
            if current_start is not None and ev_m > current_start:
                s, e = max(0, current_start), min(case_n, ev_m)
                if e > s:
                    if current_on == 1:
                        arrays[cols["inf_on"]][base_idx + s : base_idx + e] = 1
                    if current_on == 1 and pd.notna(current_rate):
                        arrays[cols["inf_rate"]][base_idx + s : base_idx + e] = float(current_rate)
                        
            action = evr["action_n"]
            val = evr["ext_val"]
            
            if action in INFUSION_STOP_ACTIONS and (pd.isna(val) or float(val) == 0.0):
                current_on, current_rate, current_start = 0, np.nan, ev_m
                continue
                
            if action == "new bag" and pd.isna(val):
                if current_start is None: current_on, current_rate = 1, np.nan
                current_start = ev_m
                continue
                
            if pd.notna(val):
                current_on, current_rate, current_start = 1, float(val), ev_m
            else:
                current_on = 1 if action in INFUSION_ACTIONS else current_on
                current_start = ev_m
                
        if current_start is not None and current_start < case_n:
            s, e = max(0, current_start), case_n
            if current_on == 1:
                arrays[cols["inf_on"]][base_idx + s : base_idx + e] = 1
            if current_on == 1 and pd.notna(current_rate):
                arrays[cols["inf_rate"]][base_idx + s : base_idx + e] = float(current_rate)
                
    for col, arr in arrays.items():
        grid[col] = arr
        
    grid.to_csv(V5_WIDE_FILE, index=False)
    
    unassigned = core[core["ext_feature"] == "UNASSIGNED"]
    unassigned.to_csv(AUDIT_FILE, index=False)
    
    summary = {
        "inputs": {"v3_event_all": str(V3_EVENT_FILE)},
        "outputs": {"v5_wide": str(V5_WIDE_FILE), "audit": str(AUDIT_FILE)},
        "counts": {
            "total_extended_events_found": int(len(core)),
            "successfully_assigned_events": int(len(assigned_core)),
            "rejected_audit_events": int(len(unassigned)),
            "wide_rows_generated": int(len(grid))
        }
    }
    with SUMMARY_FILE.open("w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary["counts"], indent=2))

if __name__ == "__main__":
    main()
