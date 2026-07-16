import json
import os
import sys
import pandas as pd
import numpy as np

# =========================
# Config Handling
# =========================
try:
    from config import OUTPUT_BASE_DIR
except ImportError:
    OUTPUT_BASE_DIR = "outputs"

# =========================
# Arguments
# =========================
if len(sys.argv) != 2:
    print("Usage: python 3_extract_features.py <tpch|imdb>")
    sys.exit(1)

schema = sys.argv[1].lower()
assert schema in ("tpch", "imdb")

# Construct Paths
schema_dir = os.path.join(OUTPUT_BASE_DIR, schema)
plans_path = os.path.join(schema_dir, "plan_jsonl_final.jsonl")

# Logic to switch filename based on schema
exec_csv_name = "execution_times.csv" if schema == "tpch" else "execution_times_imdb.csv"
exec_path = os.path.join(schema_dir, exec_csv_name)

out_path = os.path.join(schema_dir, "final_dataset.csv")

# =========================
# 1. Column Definitions
# =========================
FEATURE_COLUMNS = [
    "plan_total_cost", "plan_startup_cost", "plan_rows", "plan_width",
    "num_plan_nodes", "plan_depth", "max_plan_rows",
    "num_seq_scan", "num_index_scan", "num_bitmap_scan",
    "num_hash_join", "num_merge_join", "num_nested_loop",
    "num_aggregate", "num_sort", "num_limit", "num_materialize",
    "num_gather", "num_joins", "num_relations", "num_predicates"
]

TARGET_COLUMNS = [
    "p50_ms", "p95_ms", "max_qet_ms", "is_timeout", "log_p50", "log_p95"
]

# =========================
# 2. Plan Traversal
# =========================
def traverse_plan(node, stats, depth=1):
    stats["num_plan_nodes"] += 1
    stats["plan_depth"] = max(stats["plan_depth"], depth)

    node_rows = node.get("Plan Rows", 0)
    stats["max_plan_rows"] = max(stats["max_plan_rows"], node_rows)

    node_type = node.get("Node Type", "").lower()

    if "Relation Name" in node:
        stats["relation_names"].add(node["Relation Name"])

    if "seq scan" in node_type: stats["num_seq_scan"] += 1
    elif "bitmap heap scan" in node_type: stats["num_bitmap_scan"] += 1
    elif "index scan" in node_type or "index only scan" in node_type: stats["num_index_scan"] += 1
    elif "hash join" in node_type: stats["num_hash_join"] += 1
    elif "merge join" in node_type: stats["num_merge_join"] += 1
    elif "nested loop" in node_type: stats["num_nested_loop"] += 1
    elif "aggregate" in node_type: stats["num_aggregate"] += 1
    elif "sort" in node_type: stats["num_sort"] += 1
    elif "limit" in node_type: stats["num_limit"] += 1
    elif "materialize" in node_type: stats["num_materialize"] += 1
    elif "gather" in node_type: stats["num_gather"] += 1

    if "join" in node_type or "nested loop" in node_type:
        stats["num_joins"] += 1

    if "Filter" in node or "Join Filter" in node:
        stats["num_predicates"] += 1

    for child in node.get("Plans", []):
        traverse_plan(child, stats, depth + 1)

# =========================
# 3. Feature Extraction
# =========================
def extract_features(plan_json):
    stats = {col: 0 for col in FEATURE_COLUMNS}
    stats["relation_names"] = set()

    if plan_json and "Plan" in plan_json:
        plan = plan_json["Plan"]
        stats["plan_total_cost"] = plan.get("Total Cost", 0.0)
        stats["plan_startup_cost"] = plan.get("Startup Cost", 0.0)
        stats["plan_rows"] = plan.get("Plan Rows", 0)
        stats["plan_width"] = plan.get("Plan Width", 0)
        traverse_plan(plan, stats)

    stats["num_relations"] = max(1, len(stats["relation_names"]))
    del stats["relation_names"]
    return stats

# =========================
# 4. Target Processing
# =========================
def load_and_process_targets(csv_path):
    print(f"   -> Looking for targets at: {os.path.abspath(csv_path)}")
    
    if not os.path.exists(csv_path):
        print(f"❌ ERROR: File not found! Check folder 'outputs/{schema}/'")
        sys.exit(1)

    df = pd.read_csv(csv_path)
    clean_rows = []

    for _, row in df.iterrows():
        qid = str(row["query_id"])
        
        try:
            timeout_flag = int(row.get("is_timeout", 0))
        except:
            timeout_flag = 0

        # Case 1: Explicit Timeout
        if timeout_flag == 1:
            clean_rows.append({
                "query_id": qid,
                "p50_ms": 60000.0, "p95_ms": 60000.0, "max_qet_ms": 60000.0, "is_timeout": 1
            })
            continue

        raw_val = row.get("raw_timings", "")
        if pd.isna(raw_val): continue

        try:
            raw_str = str(raw_val).replace('"', '')
            timings = [float(x) for x in raw_str.split(',') if x.strip() != ""]
        except: continue

        if len(timings) == 0: continue

        valid_runs = timings[1:] if len(timings) >= 5 else timings
        p50 = np.median(valid_runs)
        p95 = np.percentile(valid_runs, 95)
        max_val = np.max(valid_runs)

        # Case 2: Hidden Timeout
        if max_val >= 60000:
            p50, p95, max_val = 60000.0, 60000.0, 60000.0
            timeout_flag = 1

        clean_rows.append({
            "query_id": qid,
            "p50_ms": float(p50), "p95_ms": float(p95), "max_qet_ms": float(max_val), "is_timeout": timeout_flag
        })

    return pd.DataFrame(clean_rows)

# =========================
# MAIN
# =========================
if __name__ == "__main__":
    print(f"\n=== Processing Schema: {schema.upper()} ===")

    # 1. Load Targets
    df_targets = load_and_process_targets(exec_path)

    # 2. Load Features
    print(f"   -> Reading plans from: {plans_path}")
    if not os.path.exists(plans_path):
        print(f"❌ ERROR: Plan file not found at {plans_path}")
        sys.exit(1)

    feature_rows = []
    with open(plans_path, 'r') as pf:
        for i, line in enumerate(pf):
            try:
                record = json.loads(line)
                qid = str(record.get("query_id", i))
                plan_json = record.get("plan")
                if plan_json:
                    feats = extract_features(plan_json)
                    feats["query_id"] = qid
                    feature_rows.append(feats)
            except json.JSONDecodeError:
                continue

    df_features = pd.DataFrame(feature_rows)
    print(f"✅ Features extracted: {len(df_features)} queries")

    # 3. Merge
    df_final = pd.merge(df_features, df_targets, on="query_id", how="inner")

    # 4. Add Logs
    df_final["log_p50"] = np.log1p(df_final["p50_ms"])
    df_final["log_p95"] = np.log1p(df_final["p95_ms"])

    # 5. REORDER (Y before X)
    final_order = ["query_id"] + TARGET_COLUMNS + FEATURE_COLUMNS
    df_final = df_final[final_order]

    # 6. Save
    df_final.to_csv(out_path, index=False)
    
    print("\n=== Dataset Summary ===")
    print(f"Final CSV: {out_path}")
    print(f"Shape: {df_final.shape}")
    print(f"Timeouts: {df_final['is_timeout'].sum()}")
