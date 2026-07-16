import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os
import sys
import numpy as np  # Added for numeric filtering
from config import OUTPUT_BASE_DIR

# --- Load Data ---
schema = sys.argv[1].lower() if len(sys.argv) > 1 else "tpch"
data_path = os.path.join(OUTPUT_BASE_DIR, schema, "final_dataset.csv")

if not os.path.exists(data_path):
    print(f"❌ File not found: {data_path}")
    sys.exit(1)

df = pd.read_csv(data_path)

# --- 1. Basic Health Check ---
print(f"📊 Dataset Shape: {df.shape[0]} rows, {df.shape[1]} columns")
print("-" * 60)

# --- 2. Feature Value Ranges ---
# Filter for numeric columns only to avoid the "raw_timings" crash
numeric_df = df.select_dtypes(include=[np.number])

# Describe only numeric data
stats = numeric_df.describe().T[['min', 'max', 'mean', 'std', '50%']]
stats['variance_check'] = stats['std'] > 0
print(stats)

# --- 3. Critical Feature Analysis ---
print("\n🔍 Deep Dive into Key Structural Features:")

# Check Join Complexity
print(f"→ Max Relations in a Query: {df['num_relations'].max()}")
print(f"→ Avg Relations per Query:  {df['num_relations'].mean():.2f}")

# Check for "Dead" Columns (All Zeros)
# We strictly use the numeric_df we created earlier
dead_cols = [col for col in numeric_df.columns if numeric_df[col].std() == 0]
if dead_cols:
    print(f"⚠️ WARNING: The following columns have ZERO variance (useless for ML): {dead_cols}")
else:
    print("✅ All numeric features have variance (Good!)")

# Check Target Variable (Execution Time)
print(f"\n⏱️ Execution Time (Target) Stats:")
print(f"→ Fastest Query: {df['median_qet_ms'].min():.2f} ms")
print(f"→ Slowest Query: {df['median_qet_ms'].max():.2f} ms")
print(f"→ 95th Percentile: {df['median_qet_ms'].quantile(0.95):.2f} ms")

# --- 4. Correlation Check ---
# Does the Optimizer's 'Total Cost' actually predict time?
corr = df['plan_total_cost'].corr(df['median_qet_ms'])
print(f"\n🔗 Correlation (Plan Cost vs. Real Time): {corr:.4f}")

# --- 5. Visual Audit (Saved to Disk) ---
plt.figure(figsize=(10, 5))
sns.histplot(df['median_qet_ms'], bins=50, kde=True)
plt.title(f"Distribution of Query Execution Times ({schema.upper()})")
plt.xlabel("Median Runtime (ms)")
plt.savefig(os.path.join(OUTPUT_BASE_DIR, schema, "audit_target_dist.png"))
print(f"\n📸 Audit Plot Saved: outputs/{schema}/audit_target_dist.png")
