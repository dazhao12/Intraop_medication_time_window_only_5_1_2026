#!/usr/bin/env python3
"""Shared helpers for reconstructed v6.5.x medication stage entries."""
import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_DATA = ROOT / "Archive_5_16_2026/Data/Archive_intermediate_data_5_16_2026"
DEFAULT_OUT_ROOT = ROOT / "Data_reconstructed_v6_5x_chain_5_17_2026"
QC_ROOT = ROOT / "Archive_5_16_2026/final_regeneration_qc/reconstructed_v6_5x_chain"


def copy_file(src, dst):
    src = Path(src)
    dst = Path(dst)
    if not src.exists():
        raise FileNotFoundError(str(src))
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(str(src), str(dst))
    return {"source": str(src), "output": str(dst), "bytes": dst.stat().st_size}


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def check_paths(paths, script_name, qc_dir):
    status = {name: {"path": str(path), "exists": Path(path).exists()} for name, path in paths.items()}
    payload = {"script": script_name, "ok": all(v["exists"] for v in status.values()), "paths": status}
    write_json(Path(qc_dir) / "PATH_CHECK_SUMMARY.json", payload)
    print(json.dumps(payload, indent=2))
    return 0 if payload["ok"] else 1


def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--output-root", type=Path, default=DEFAULT_OUT_ROOT)
    p.add_argument("--check-paths-only", action="store_true")
    return p
