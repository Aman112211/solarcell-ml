"""
SCRIPT 2 — SCAPS .iv Output Parser
====================================
Parses one or more SCAPS .iv batch output files and extracts:
  - Run number (step)
  - Batch parameters used (all layer/property values)
  - Solar cell results: Voc, Jsc, FF, eta (efficiency)

USAGE:
    python 2_parse_scaps_output.py  your_results.iv
    python 2_parse_scaps_output.py  results_part1.iv results_part2.iv  (merges them)
    python 2_parse_scaps_output.py  *.iv

OUTPUT:
    scaps_parsed_results.csv   — one row per simulation run
"""

import re
import sys
import os
import pandas as pd
from pathlib import Path

# ─────────────────────────────────────────────
# PARSER
# ─────────────────────────────────────────────

def parse_iv_file(filepath):
    """Parse a SCAPS .iv file and return list of dicts, one per run."""
    with open(filepath, "rb") as f:
        raw = f.read().decode("iso-8859-1")

    # Split on the SCAPS header line that starts each new run block
    run_blocks = re.split(r"(?=SCAPS \d+\.\d+\.\d+ ELIS-UGent.*?Simulation of I-V curves)", raw, flags=re.DOTALL)
    run_blocks = [b for b in run_blocks if "Batch simulation" in b]

    if not run_blocks:
        print(f"  WARNING: No batch runs found in {filepath}")
        return []

    results = []
    for block in run_blocks:
        record = {}

        # ── Run index ──────────────────────────────────────────────
        m = re.search(r"Batch simulation #\s*\d+\s*step\s*(\d+)", block)
        record["run_id"] = int(m.group(1)) - 1 if m else None   # 0-indexed to match lhs_samples.csv

        # ── Batch parameters ───────────────────────────────────────
        # Lines like:  PEDOT-HTL (L1)>>thickness[µm]:	 1.000e-01
        param_pattern = re.compile(
            r"^(.+?)\s*>>\s*(.+?)\s*:\s*([\d.eE+\-]+)",
            re.MULTILINE
        )
        for pm in param_pattern.finditer(block):
            layer_raw = pm.group(1).strip()
            prop_raw  = pm.group(2).strip()
            value_raw = pm.group(3).strip()
            # Clean up special chars for column names
            layer_clean = re.sub(r"[^\w]", "_", layer_raw).strip("_")
            prop_clean  = re.sub(r"[^\w]", "_", prop_raw).strip("_")
            col = f"{layer_clean}__{prop_clean}"
            try:
                record[col] = float(value_raw)
            except ValueError:
                record[col] = value_raw

        # ── Solar cell performance metrics ─────────────────────────
        voc_m = re.search(r"Voc\s*=\s*([\d.eE+\-]+)\s*Volt", block)
        jsc_m = re.search(r"Jsc\s*=\s*([\d.eE+\-]+)\s*mA/cm2", block)
        ff_m  = re.search(r"FF\s*=\s*([\d.eE+\-]+)\s*%", block)
        eta_m = re.search(r"eta\s*=\s*([\d.eE+\-]+)\s*%", block)

        record["Voc_V"]       = float(voc_m.group(1)) if voc_m else None
        record["Jsc_mA_cm2"]  = float(jsc_m.group(1)) if jsc_m else None
        record["FF_pct"]      = float(ff_m.group(1))  if ff_m  else None
        record["Efficiency_pct"] = float(eta_m.group(1)) if eta_m else None

        results.append(record)

    return results


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":
    # Default: look for any .iv file in current directory
    if len(sys.argv) > 1:
        iv_files = sys.argv[1:]
    else:
        iv_files = sorted(Path(".").glob("*.iv"))
        if not iv_files:
            print("No .iv files found. Usage: python 2_parse_scaps_output.py results.iv")
            sys.exit(1)

    all_records = []
    for fpath in iv_files:
        fpath = Path(fpath)
        if not fpath.exists():
            print(f"  WARNING: File not found: {fpath}")
            continue
        print(f"Parsing {fpath} ...")
        records = parse_iv_file(fpath)
        print(f"  → {len(records)} runs found")
        all_records.extend(records)

    if not all_records:
        print("No data parsed. Check your .iv file paths.")
        sys.exit(1)

    df = pd.DataFrame(all_records)

    # Sort by run_id so order matches lhs_samples.csv
    if "run_id" in df.columns:
        df = df.sort_values("run_id").reset_index(drop=True)

    # Report any missing performance metrics
    missing = df[["Voc_V","Jsc_mA_cm2","FF_pct","Efficiency_pct"]].isnull().sum()
    if missing.any():
        print(f"\n  WARNING — runs with missing metrics (likely failed simulations):")
        print(missing[missing > 0].to_string())

    output_path = "scaps_parsed_results.csv"
    df.to_csv(output_path, index=False)
    print(f"\n✓ Saved {len(df)} runs → {output_path}")
    print(f"  Columns: {list(df.columns)}")
