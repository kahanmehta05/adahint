import psycopg2
import csv
import statistics
import os
import sys
import time
import json
from config import DB_CONFIG, OUTPUT_BASE_DIR

# =========================
# Configuration (LOCKED)
# =========================
WARMUP_RUNS = 1
MEASURED_RUNS = 11
STATEMENT_TIMEOUT_MS = 60000          # 60 seconds
BATCH_SIZE = 1000
PROGRESS_PRINT_EVERY = 10
COOLDOWN_SECONDS = 300                # 5 minutes

# =========================
# Arguments
# =========================
if len(sys.argv) != 2:
    print("Usage: python 2_execute_queries.py <tpch|imdb>")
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

conn, cur = connect_db()

# =========================
# Helper
# =========================
def run_query(cursor, sql):
    cursor.execute(f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}")
    plan = cursor.fetchone()[0][0]
    return plan["Execution Time"], plan

# =========================
# Execution
# =========================
start_time_global = time.time()
query_counter = 0

with open(queries_path) as qf, \
     open(times_path, "w", newline="") as times_f, \
     open(plans_path, "w") as plans_f:

    writer = csv.writer(times_f)

    # ---- UPDATED HEADER ----
    writer.writerow([
        "query_id",
        "median_qet_ms",
        "is_timeout",
        "raw_timings"
    ])

    for batch_start in range(0, 10_000, BATCH_SIZE):
        batch_queries = []

        # ---- Load batch ----
        for _ in range(BATCH_SIZE):
            line = qf.readline()
            if not line:
                break
            batch_queries.append(line.strip())

        if not batch_queries:
            break

        print(f"\n▶ Executing batch {batch_start}–{batch_start + len(batch_queries)}")

        for query in batch_queries:
            qid = query_counter
            query_counter += 1
            timings = []
            is_timeout = 0
            first_plan_json = None

            try:
                # ---- Warm-up ----
                for _ in range(WARMUP_RUNS):
                    run_query(cur, query)

                # ---- Measured runs ----
                for i in range(MEASURED_RUNS):
                    exec_time, plan_json = run_query(cur, query)
                    timings.append(exec_time)
                    if i == 0:
                        first_plan_json = plan_json

                median_time = statistics.median(timings)

            except psycopg2.errors.QueryCanceled:
                conn.rollback()
                median_time = STATEMENT_TIMEOUT_MS
                is_timeout = 1
                first_plan_json = None
                timings = []

            # ---- Store raw timings as string ----
            raw_timings_str = ",".join(f"{t:.3f}" for t in timings)

            # ---- Write execution time row ----
            writer.writerow([
                qid,
                median_time,
                is_timeout,
                raw_timings_str
            ])

            # ---- Write plan JSON + QUERY TEXT ----
            plans_f.write(json.dumps({
                "query_id": qid,
                "query_text": query,
                "plan": first_plan_json
            }) + "\n")

            # ---- Progress + atomic flush ----
            if qid % PROGRESS_PRINT_EVERY == 0 and qid > 0:
                elapsed = time.time() - start_time_global
                avg_per_query = elapsed / qid
                est_total = avg_per_query * 10_000
                remaining = est_total - elapsed

                print(
                    f"  Query {qid}/10000 | "
                    f"avg {avg_per_query:.2f}s/query | "
                    f"ETA {remaining/3600:.2f}h"
                )

                times_f.flush()
                plans_f.flush()
                os.fsync(times_f.fileno())
                os.fsync(plans_f.fileno())

        # ---- Reset DB session + cooldown ----
        cur.close()
        conn.close()

        print(f"✓ Batch complete. Cooling down for {COOLDOWN_SECONDS//60} minutes.")
        time.sleep(COOLDOWN_SECONDS)

        conn, cur = connect_db()

conn.close()

print("\n✅ Execution complete.")
print(f"→ Times: {times_path}")
print(f"→ Plans: {plans_path}")
