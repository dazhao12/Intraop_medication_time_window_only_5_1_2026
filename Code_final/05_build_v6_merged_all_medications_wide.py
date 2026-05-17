import pandas as pd
from pathlib import Path

# Define paths
BASE = Path("/N/project/analgesia_perioperation/projects/data_process_ZZ/MOVER/Intraop_medication_time_window_only_5_1_2026")


def first_existing_path(*candidates: Path) -> Path:
    for p in candidates:
        if p.exists():
            return p
    return candidates[0]


ARCHIVE_INTERMEDIATE_DIR = BASE / "Archive_5_16_2026/Data/Archive_intermediate_data_5_16_2026"
CORE_WIDE_FILE = first_existing_path(
    BASE / "Data/v4_1_2_medication_core_refined_5_4_2026/v4_1_model_minute_wide_core.csv",
    ARCHIVE_INTERMEDIATE_DIR / "v4_1_2_medication_core_refined_5_4_2026/v4_1_model_minute_wide_core.csv",
)
EXTENDED_WIDE_FILE = first_existing_path(
    BASE / "Data/v5_extended_meds_refined_5_4_2026/v5_model_minute_wide_extended_core.csv",
    ARCHIVE_INTERMEDIATE_DIR / "v5_extended_meds_refined_5_4_2026/v5_model_minute_wide_extended_core.csv",
)

OUT_DIR = BASE / "Data/v6_merged_final_wide_5_4_2026"
OUT_FILE = OUT_DIR / "v6_model_minute_wide_all_drugs.csv"

def main():
    print("Loading Core Wide Table (23 drugs)...")
    core_df = pd.read_csv(CORE_WIDE_FILE)
    
    print("Loading Extended Wide Table (34 drugs)...")
    ext_df = pd.read_csv(EXTENDED_WIDE_FILE)
    
    # Identify keys to merge on
    keys = ["LOG_ID", "OR_CASE_ID", "MRN", "minute_index"]
    
    # Drop bolus_count columns to reduce dimensionality and noise
    core_cols_to_drop = [c for c in core_df.columns if "__bolus_count" in c]
    if core_cols_to_drop:
        print(f"Dropping {len(core_cols_to_drop)} redundant bolus_count columns from Core Table.")
        core_df = core_df.drop(columns=core_cols_to_drop)
        
    ext_cols_to_drop = [c for c in ext_df.columns if "__bolus_count" in c]
    if ext_cols_to_drop:
        print(f"Dropping {len(ext_cols_to_drop)} redundant bolus_count columns from Extended Table.")
        ext_df = ext_df.drop(columns=ext_cols_to_drop)
    
    print("Merging tables...")
    # Perform inner merge on the exact minute grid
    final_df = pd.merge(core_df, ext_df, on=keys, how="inner")
    
    print(f"Final shape: {final_df.shape[0]} rows, {final_df.shape[1]} columns.")
    
    # Save the output
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Writing merged wide table to disk (this may take a few minutes)...")
    final_df.to_csv(OUT_FILE, index=False)
    print(f"Successfully saved to: {OUT_FILE}")

if __name__ == "__main__":
    main()
