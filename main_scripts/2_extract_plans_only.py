import psycopg2
import os
import sys
import json
import time
from config import DB_CONFIG, OUTPUT_BASE_DIR, NUM_QUERIES

# =========================
# Configuration
# =========================
MAX_QUERIES_CAP = 10000
BATCH_SIZE = 1000
COOLDOWN_SECONDS = 30  # Light cooldown since no execution
PROGRESS_PRINT_EVERY = 500

# =========================
# Arguments
# =========================
if len(sys.argv) != 2:
    print("Usage: python 2_extract_plans_only.py <tpch|imdb>")
    sys.exit(1)

schema = sys.argv[1].lower()
assert schema in ("tpch", "imdb")

db_conf = DB_CONFIG[schema]

schema_dir = os.path.join(OUTPUT_BASE_DIR, schema)
queries_path = os.path.join(schema_dir, "queries.sql")

# IMPORTANT: Save to a NEW file (safe)
plans_path = os.path.join(schema_dir, "plan_jsonl_planner_only.jsonl")

# =========================
# DB Connection
# =========================
def connect_db():
    conn = psycopg2.connect(**db_conf)
    cur = conn.cursor()
    cur.execute("SET jit = off;")
    cur.execute("SET max_parallel_workers_per_gather = 0;")
    conn.commit()
    return conn, cur

# =========================
# Load Queries (SELECT anchored)
# =========================
queries = []
current = []

with open(queries_path, encoding="utf-8") as f:
    for line in f:
        if line.lstrip().upper().startswith("SELECT"):
            if current:
                queries.append("".join(current).strip())
                current = []
        current.append(line)

if current:
    queries.append("".join(current).strip())

print(f"Loaded {len(queries)} SQL queries")

limit = min(NUM_QUERIES, MAX_QUERIES_CAP)
queries = queries[:limit]
print(f"▶ Extracting planner-only plans for first {len(queries)} queries.")

# =========================
# Plan Extraction
# =========================
conn, cur = connect_db()
start_time = time.time()

with open(plans_path, "w") as plans_f:

    for batch_start in range(0, len(queries), BATCH_SIZE):
        batch = queries[batch_start:batch_start + BATCH_SIZE]
        print(f"\n▶ Processing batch {batch_start}–{batch_start + len(batch)}")

        for i, query in enumerate(batch):
            global_id = batch_start + i

            try:
                # Planner-time only
                cur.execute(f"EXPLAIN (FORMAT JSON) {query}")
                plan_json = cur.fetchone()[0][0]

            except Exception as e:
                conn.rollback()
                plan_json = None
                print(f"⚠️ Failed to extract plan for query {global_id}: {e}")

            plans_f.write(json.dumps({
                "query_id": global_id,
                "query_text": query,
                "plan": plan_json
            }) + "\n")

            if global_id % PROGRESS_PRINT_EVERY == 0 and global_id > 0:
                elapsed = time.time() - start_time
                avg = elapsed / global_id
                eta = avg * (len(queries) - global_id)
                print(
                    f"  {global_id}/{len(queries)} | "
                    f"avg {avg:.3f}s/query | "
                    f"ETA {eta/60:.2f} min"
                )

        # Light cooldown
        cur.close()
        conn.close()
        time.sleep(COOLDOWN_SECONDS)
        conn, cur = connect_db()

conn.close()

print("\n✅ Planner-only plan extraction complete.")
print(f"→ Saved to: {plans_path}")
