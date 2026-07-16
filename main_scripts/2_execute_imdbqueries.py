import psycopg2
import csv
import statistics
import os
import sys
import time
import json
from config import DB_CONFIG, OUTPUT_BASE_DIR, NUM_QUERIES

# =========================
# Configuration
# =========================
WARMUP_RUNS = 1
MEASURED_RUNS = 3         # Total 4 runs (1 warm + 4 measured)

MAX_QUERIES_CAP = 10000   # Stop after 10k queries

STATEMENT_TIMEOUT_MS = 60000 # 60s
BATCH_SIZE = 1000

# CHANGED: Print progress every 2 queries
PROGRESS_PRINT_EVERY = 2  

COOLDOWN_SECONDS = 180

# =========================
# Arguments
# =========================
if len(sys.argv) != 2:
    print("Usage: python 2_execute_imdbqueries.py <tpch|imdb>")
    sys.exit(1)

schema = sys.argv[1].lower()
assert schema in ("tpch", "imdb")

db_conf = DB_CONFIG[schema]

schema_dir = os.path.join(OUTPUT_BASE_DIR, schema)
queries_path = os.path.join(schema_dir, "queries.sql")
times_path = os.path.join(schema_dir, "execution_times.csv")
plans_path = os.path.join(schema_dir, "plan_jsonl.jsonl")

# =========================
# DB Connection Helper
# =========================
def connect_db():
    conn = psycopg2.connect(**db_conf)
    cur = conn.cursor()
    cur.execute("SET jit = off;")
    cur.execute("SET max_parallel_workers_per_gather = 0;")
    cur.execute(f"SET statement_timeout = {STATEMENT_TIMEOUT_MS};")
    conn.commit()
    return conn, cur

# =========================
# Query Runner
# =========================
def run_query(cursor, sql):
    # This runs the query. If it exceeds STATEMENT_TIMEOUT_MS, 
    # psycopg2 will raise a QueryCanceled exception immediately.
    cursor.execute(f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}")
    plan = cursor.fetchone()[0][0]
    return plan["Execution Time"], plan

# =========================
# Load Queries (SELECT-anchored)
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

print(f"Loaded {len(queries)} full SQL queries")

# Cap execution at 10,000 queries (or fewer if file has less)
limit = min(NUM_QUERIES, MAX_QUERIES_CAP)
queries = queries[:limit]
print(f"▶ Limiting execution to first {len(queries)} queries.")

# =========================
# Execution Loop
# =========================
conn, cur = connect_db()
start_time_global = time.time()
query_counter = 0

with open(times_path, "w", newline="") as times_f, \
     open(plans_path, "w") as plans_f:

    writer = csv.writer(times_f)
    writer.writerow([
        "query_id",
        "median_qet_ms",
        "is_timeout",
        "raw_timings"
    ])

    for batch_start in range(0, len(queries), BATCH_SIZE):
        batch = queries[batch_start:batch_start + BATCH_SIZE]
        print(f"\n▶ Executing batch {batch_start}–{batch_start + len(batch)}")

        for query in batch:
            qid = query_counter
            query_counter += 1

            timings = []
            is_timeout = 0
            first_plan_json = None

            try:
                # 1. Warm-up
                # If this fails (timeout), it jumps straight to 'except'
                for _ in range(WARMUP_RUNS):
                    run_query(cur, query)

                # 2. Measured runs
                for i in range(MEASURED_RUNS):
                    exec_time, plan_json = run_query(cur, query)
                    timings.append(exec_time)
                    if i == 0:
                        first_plan_json = plan_json

                median_time = statistics.median(timings)

            except psycopg2.errors.QueryCanceled:
                # Timeout Handling
                conn.rollback()
                median_time = STATEMENT_TIMEOUT_MS
                is_timeout = 1
                timings = []
                first_plan_json = None

            except Exception as e:
                # Generic Error Handling
                conn.rollback()
                median_time = STATEMENT_TIMEOUT_MS
                is_timeout = 1
                timings = []
                first_plan_json = None
                print(f"⚠️ Query {qid} failed: {e}")

            writer.writerow([
                qid,
                median_time,
                is_timeout,
                ",".join(f"{t:.3f}" for t in timings)
            ])

            plans_f.write(json.dumps({
                "query_id": qid,
                "query_text": query,
                "plan": first_plan_json
            }) + "\n")

            # Progress printing logic
            if qid % PROGRESS_PRINT_EVERY == 0 and qid > 0:
                elapsed = time.time() - start_time_global
                avg = elapsed / qid
                eta = avg * (len(queries) - qid)
                print(
                    f"  Query {qid}/{len(queries)} | "
                    f"avg {avg:.2f}s/query | "
                    f"ETA {eta/3600:.2f}h"
                )

        # Cooldown
        cur.close()
        conn.close()
        print(f"✓ Batch done. Cooling for {COOLDOWN_SECONDS//60} min.")
        time.sleep(COOLDOWN_SECONDS)
        conn, cur = connect_db()

conn.close()

print("\n✅ IMDb execution complete.")
print(f"→ Times: {times_path}")
print(f"→ Plans: {plans_path}")
