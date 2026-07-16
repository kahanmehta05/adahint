import pandas as pd
import os
import sys
from config import OUTPUT_BASE_DIR

# =========================
# Arguments
# =========================
if len(sys.argv) != 2:
    print("Usage: python 4_build_dataset.py <tpch|imdb>")
    sys.exit(1)

schema = sys.argv[1].lower()
assert schema in ("tpch", "imdb")

schema_dir = os.path.join(OUTPUT_BASE_DIR, schema)

features_path = os.path.join(schema_dir, "features.csv")
times_path = os.path.join(schema_dir, "execution_times.csv")

train_out_path = os.path.join(schema_dir, "final_dataset.csv")
timeout_out_path = os.path.join(schema_dir, "timeout_features.csv")

# =========================
# Load CSVs
# =========================
features_df = pd.read_csv(features_path)
times_df = pd.read_csv(times_path)

# =========================
# Merge strictly on query_id
# =========================
merged_df = pd.merge(
    features_df,
    times_df,
    on="query_id",
    how="inner"
)

# =========================
# Sanity checks
# =========================
required_cols = {
    "query_id",
    "median_qet_ms",
    "is_timeout"
}

missing = required_cols - set(merged_df.columns)
if missing:
    raise ValueError(f"Missing required columns: {missing}")

# =========================
# Split datasets
# =========================
train_df = merged_df[merged_df["is_timeout"] == 0].copy()
timeout_df = merged_df[merged_df["is_timeout"] == 1].copy()

# -------------------------
# Training dataset
# -------------------------
train_df = train_df.drop(columns=["is_timeout"])
train_df.to_csv(train_out_path, index=False)

# -------------------------
# Timeout / OOD dataset
# -------------------------
# IMPORTANT:
# - We drop the censored label
# - We keep query_id + features only
timeout_df = timeout_df.drop(columns=["median_qet_ms", "is_timeout"])
timeout_df.to_csv(timeout_out_path, index=False)

# =========================
# Reporting
# =========================
print("✅ Dataset construction complete")
print(f"→ Schema                : {schema.upper()}")
print(f"→ Training rows         : {len(train_df)}")
print(f"→ Timeout (OOD) rows    : {len(timeout_df)}")
print(f"→ Training dataset      : {train_out_path}")
print(f"→ Timeout features file : {timeout_out_path}")
