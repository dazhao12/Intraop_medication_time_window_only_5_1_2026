#!/usr/bin/env python3
"""Run reconstructed v6.5.x medication CQL chain in order.

Order:
  v6_5_7 -> v6_5_8 -> v6_5_11 -> v6_5_12 -> v6_5_15 core -> v6_5_15 auxiliary

By default this only re-materializes intermediate historical outputs into
Data_reconstructed_v6_5x_chain_5_17_2026 and writes final core/auxiliary to
Data_final through the final entry scripts. Use --check-paths-only to validate
all required inputs without writing stage outputs.
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "Code_final"
STEPS = [
    "06_build_v6_5_7_modeling_interface.py",
    "07_build_v6_5_8_patch_and_initial_core_cql.py",
    "08_build_v6_5_11_epinephrine_systemic_iv_core.py",
    "09_build_v6_5_12_add_iv_cardiac_meds_core.py",
    "11_build_v6_5_15_final_core_cql_meds.py",
    "12_build_v6_5_15_final_auxiliary_cql_meds.py",
]

def run(cmd):
    print("RUN", " ".join(cmd))
    rc = subprocess.call(cmd)
    if rc != 0:
        raise SystemExit(rc)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-paths-only", action="store_true")
    parser.add_argument("--output-root", default=str(ROOT / "Data_reconstructed_v6_5x_chain_5_17_2026"))
    args = parser.parse_args()
    for step in STEPS:
        script = CODE / step
        cmd = [sys.executable, str(script)]
        if args.check_paths_only:
            cmd.append("--check-paths-only")
        elif step.startswith("build_v6_5_7") or step.startswith("build_v6_5_8") or step.startswith("build_v6_5_11") or step.startswith("build_v6_5_12"):
            cmd += ["--output-root", args.output_root]
        run(cmd)
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
