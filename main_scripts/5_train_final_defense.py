import pandas as pd
import xgboost as xgb
import numpy as np
import matplotlib.pyplot as plt
import os
import sys
import shap
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from config import OUTPUT_BASE_DIR

# ==============================================================================
# 1. Configuration & Load
# ==============================================================================
schema = sys.argv[1].lower() if len(sys.argv) > 1 else "tpch"
data_path = os.path.join(OUTPUT_BASE_DIR, schema, "final_dataset.csv")

print(f"📂 Loading data from {data_path}...")
df = pd.read_csv(data_path)

# ==============================================================================
# 2. Advanced Data Cleaning & Transformations
# ==============================================================================
# UPDATE 1: Log-transform query length [The "Log" Fix]
# We use log1p to handle cases where length might be small (safety)
if 'query_length' in df.columns:
    print("🔄 Applying Log-Transform to 'query_length'...")
    df['query_length'] = np.log1p(df['query_length'])

drop_cols = ["query_id", "median_qet_ms", "raw_timings", "num_limit", "has_limit"]
df_numeric = df.select_dtypes(include=[np.number])

X = df_numeric.drop(columns=[c for c in drop_cols if c in df_numeric.columns])
y = df_numeric["median_qet_ms"]

print(f"✅ Input Features ({X.shape[1]} total): {list(X.columns)}")

# ==============================================================================
# 3. The 3-Way Split
# ==============================================================================
X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, random_state=42) 

print("-" * 60)
print(f"📊 Training Set:   {len(X_train)} queries")
print(f"📊 Validation Set: {len(X_val)} queries")
print(f"📊 Testing Set:    {len(X_test)} queries")
print("-" * 60)

# ==============================================================================
# 4. Train Models
# ==============================================================================
print(f"\n🌲 Training XGBoost P50 (Median) Model...")
model_p50 = xgb.XGBRegressor(
    objective='reg:absoluteerror',
    n_estimators=5000,
    learning_rate=0.01,
    max_depth=6,
    n_jobs=-1,
    early_stopping_rounds=100
)

model_p50.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=500)

print(f"\n🌲 Training XGBoost P95 (Uncertainty) Model...")
model_p95 = xgb.XGBRegressor(
    objective='reg:quantileerror',
    quantile_alpha=0.95,
    n_estimators=5000,
    learning_rate=0.01,
    max_depth=6,
    n_jobs=-1,
    early_stopping_rounds=100
)

model_p95.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=500)

# ==============================================================================
# 5. Rigorous Evaluation
# ==============================================================================
print("\n📝 Evaluating on TEST Set...")
preds_p50 = model_p50.predict(X_test)
preds_p95 = model_p95.predict(X_test)

r2 = r2_score(y_test, preds_p50)
mae = mean_absolute_error(y_test, preds_p50)
coverage = np.mean(y_test <= preds_p95)
under_rate = np.mean(preds_p95 < y_test)

print(f"\n🏆 Final Results:")
print(f"→ P50 Accuracy (R²):         {r2:.4f}")
print(f"→ P50 Error (MAE):           {mae:.2f} ms")
print(f"→ P95 Coverage:              {coverage:.2%} (Target: ~95%)")
print(f"→ P95 Underestimation Rate:  {under_rate:.2%}")

# ==============================================================================
# 6. UPDATE 2: Failure Analysis (The "Why it Failed" Table)
# ==============================================================================
print("\n🕵️‍♂️ Analyzing Failure Cases (Where Actual > P95 Predicted)...")

# Identify indices of failures
failure_mask = y_test > preds_p95
failures = X_test[failure_mask]
successes = X_test[~failure_mask]

print(f"→ Total Failures: {len(failures)} out of {len(X_test)} ({len(failures)/len(X_test):.2%})")

# Compare features
print("\n📊 Feature Comparison (Failures vs. Successes):")
print(f"{'Feature':<20} | {'Failures (Avg)':<15} | {'Successes (Avg)':<15} | {'Difference':<10}")
print("-" * 65)

# Key features to inspect
key_features = ['num_nested_loop', 'plan_rows', 'plan_depth', 'num_relations', 'plan_total_cost']

for feat in key_features:
    if feat in X_test.columns:
        avg_fail = failures[feat].mean()
        avg_succ = successes[feat].mean()
        diff = ((avg_fail - avg_succ) / avg_succ) * 100 if avg_succ != 0 else 0
        print(f"{feat:<20} | {avg_fail:<15.2f} | {avg_succ:<15.2f} | {diff:+.1f}%")

print("-" * 65)
print("💡 Interpretation: Positive difference means failures have MORE of this feature.")

# ==============================================================================
# 7. Plots (Standard)
# ==============================================================================
print("\n🔍 Generating Plots...")
explainer = shap.TreeExplainer(model_p95)
X_shap = X_test.sample(min(500, len(X_test)), random_state=42)
shap_values = explainer.shap_values(X_shap)

plt.figure(figsize=(10, 8))
shap.summary_plot(shap_values, X_shap, show=False)
plt.title(f"P95 Uncertainty Drivers ({schema.upper()})")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_BASE_DIR, schema, "shap_summary_p95.png"))

plt.figure(figsize=(10, 6))
sort_idx = np.argsort(y_test)
y_sorted = y_test.iloc[sort_idx]
p50_sorted = preds_p50[sort_idx]
p95_sorted = preds_p95[sort_idx]
subset = slice(0, None, 10) 
plt.plot(range(len(y_sorted[subset])), y_sorted[subset], label='Actual', color='black', alpha=0.6)
plt.plot(range(len(p50_sorted[subset])), p50_sorted[subset], label='P50 Pred', color='blue', alpha=0.6)
plt.fill_between(range(len(y_sorted[subset])), p50_sorted[subset], p95_sorted[subset], color='orange', alpha=0.2, label='Uncertainty')
plt.legend()
plt.title(f'Uncertainty Bands ({schema.upper()})')
plt.savefig(os.path.join(OUTPUT_BASE_DIR, schema, "uncertainty_band_plot.png"))

print("✅ Analysis Complete.")
