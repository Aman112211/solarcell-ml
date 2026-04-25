"""
SCRIPT 3 — Build ML-Ready Dataset
====================================
Merges the LHS parameter table (from Script 1) with the parsed SCAPS
results (from Script 2) into a single clean CSV ready to train
XGBoost / Random Forest models.

Also performs:
  - Dropping failed/unconverged runs
  - Basic sanity checks on outputs
  - Feature/target split preview
  - Correlation summary

USAGE:
    python 3_build_ml_dataset.py

INPUTS:
    lhs_samples.csv            (from Script 1)
    scaps_parsed_results.csv   (from Script 2)

OUTPUT:
    ml_dataset.csv             — clean, merged, ML-ready dataset
    ml_dataset_summary.txt     — stats summary
"""

import pandas as pd
import numpy as np
from pathlib import Path

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
LHS_CSV    = "lhs_samples.csv"
SCAPS_CSV  = "scaps_parsed_results.csv"
OUTPUT_CSV = "ml_dataset.csv"
SUMMARY_TXT = "ml_dataset_summary.txt"

TARGETS = ["Voc_V", "Jsc_mA_cm2", "FF_pct", "Efficiency_pct"]

# Physical sanity bounds — runs outside these are likely unconverged
BOUNDS = {
    "Voc_V":           (0.1,  3.0),
    "Jsc_mA_cm2":      (0.1,  60.0),
    "FF_pct":          (10.0, 90.0),
    "Efficiency_pct":  (0.01, 50.0),
}


# ─────────────────────────────────────────────
# LOAD
# ─────────────────────────────────────────────
print("Loading data...")

if not Path(LHS_CSV).exists():
    raise FileNotFoundError(f"'{LHS_CSV}' not found. Run Script 1 first.")
if not Path(SCAPS_CSV).exists():
    raise FileNotFoundError(f"'{SCAPS_CSV}' not found. Run Script 2 first.")

lhs_df   = pd.read_csv(LHS_CSV)
scaps_df = pd.read_csv(SCAPS_CSV)

print(f"  LHS samples :  {len(lhs_df)} rows, {len(lhs_df.columns)} columns")
print(f"  SCAPS output:  {len(scaps_df)} rows, {len(scaps_df.columns)} columns")


# ─────────────────────────────────────────────
# MERGE STRATEGY
# ─────────────────────────────────────────────
# The SCAPS parser already extracts the parameter values used in each run
# (from the **Batch parameters** block in each .iv section).
# We use those directly as features — this is MORE RELIABLE than joining
# on run_id because SCAPS occasionally skips or reorders steps.

# Keep only targets + run_id from SCAPS output
target_cols = ["run_id"] + [c for c in TARGETS if c in scaps_df.columns]
targets_df = scaps_df[target_cols].copy()

# Keep only the layer parameter columns from SCAPS output
# (columns that came from the **Batch parameters** block)
param_cols_scaps = [c for c in scaps_df.columns
                    if c not in TARGETS and c != "run_id"
                    and "__" in c]   # our naming convention: LayerName__property

if param_cols_scaps:
    # SCAPS output has the parameter values — use them directly
    feature_cols = ["run_id"] + param_cols_scaps
    features_df = scaps_df[feature_cols].copy()
    df = pd.merge(features_df, targets_df, on="run_id", how="inner")
    print(f"\n  Merging on run_id using parameters from SCAPS output blocks...")
else:
    # Fallback: join LHS CSV with SCAPS by run_id
    print(f"\n  No parameter columns found in SCAPS output. Joining LHS CSV by run_id...")
    lhs_df = lhs_df.rename(columns={"run_id": "run_id"})
    df = pd.merge(lhs_df, targets_df, on="run_id", how="inner")

print(f"  Merged rows: {len(df)}")


# ─────────────────────────────────────────────
# CLEAN
# ─────────────────────────────────────────────
n_before = len(df)

# 1. Drop rows where any target is missing (failed simulation)
df = df.dropna(subset=TARGETS)
n_after_na = len(df)
print(f"\nDropped {n_before - n_after_na} rows with missing targets (failed runs)")

# 2. Drop rows where targets are physically unreasonable
for col, (lo, hi) in BOUNDS.items():
    if col in df.columns:
        mask = df[col].between(lo, hi)
        n_dropped = (~mask).sum()
        if n_dropped > 0:
            print(f"  Dropped {n_dropped} rows: {col} outside [{lo}, {hi}]")
        df = df[mask]

n_final = len(df)
print(f"\nFinal dataset: {n_final} rows ({n_before - n_final} total dropped, "
      f"{100*(n_before-n_final)/n_before:.1f}%)")


# ─────────────────────────────────────────────
# FEATURE ENGINEERING (optional, helps tree models)
# ─────────────────────────────────────────────
# Add power output column
if "Voc_V" in df.columns and "Jsc_mA_cm2" in df.columns and "FF_pct" in df.columns:
    df["P_max_mW_cm2"] = df["Voc_V"] * df["Jsc_mA_cm2"] * df["FF_pct"] / 100.0


# ─────────────────────────────────────────────
# SAVE
# ─────────────────────────────────────────────
df.to_csv(OUTPUT_CSV, index=False)
print(f"\n✓ Saved → {OUTPUT_CSV}")

# Identify feature columns (everything that's not a target or run_id)
feature_cols_final = [c for c in df.columns
                      if c not in TARGETS + ["run_id", "P_max_mW_cm2"]]
print(f"\nFeatures ({len(feature_cols_final)}):")
for c in feature_cols_final:
    print(f"  {c}")

print(f"\nTargets ({len(TARGETS)}):")
for t in TARGETS:
    if t in df.columns:
        print(f"  {t}:  min={df[t].min():.4f}  max={df[t].max():.4f}  "
              f"mean={df[t].mean():.4f}  std={df[t].std():.4f}")


# ─────────────────────────────────────────────
# SUMMARY REPORT
# ─────────────────────────────────────────────
summary_lines = []
summary_lines.append("=" * 60)
summary_lines.append("ML DATASET SUMMARY")
summary_lines.append("=" * 60)
summary_lines.append(f"Total runs simulated : {n_before}")
summary_lines.append(f"Rows after cleaning  : {n_final}")
summary_lines.append(f"Features             : {len(feature_cols_final)}")
summary_lines.append(f"Targets              : {TARGETS}")
summary_lines.append("")
summary_lines.append("TARGET STATISTICS:")
for t in TARGETS:
    if t in df.columns:
        summary_lines.append(
            f"  {t:<22} min={df[t].min():.4f}  max={df[t].max():.4f}  "
            f"mean={df[t].mean():.4f}  std={df[t].std():.4f}"
        )

summary_lines.append("")
summary_lines.append("TOP CORRELATIONS WITH Efficiency_pct:")
if "Efficiency_pct" in df.columns and feature_cols_final:
    corr = df[feature_cols_final + ["Efficiency_pct"]].corr()["Efficiency_pct"].drop("Efficiency_pct")
    top_corr = corr.abs().sort_values(ascending=False).head(10)
    for feat, val in top_corr.items():
        raw_val = corr[feat]
        summary_lines.append(f"  {feat:<40} r = {raw_val:+.3f}")

summary_lines.append("")
summary_lines.append("SUGGESTED NEXT STEP:")
summary_lines.append("  from sklearn.ensemble import GradientBoostingRegressor")
summary_lines.append("  # or: import xgboost as xgb")
summary_lines.append(f"  X = df[{feature_cols_final[:3]}...]")
summary_lines.append(f"  y = df['Efficiency_pct']")
summary_lines.append("  model.fit(X_train, y_train)")

summary_text = "\n".join(summary_lines)
print("\n" + summary_text)

with open(SUMMARY_TXT, "w") as f:
    f.write(summary_text)

print(f"\n✓ Summary saved → {SUMMARY_TXT}")
