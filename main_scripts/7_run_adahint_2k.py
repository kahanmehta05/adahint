"""
main_scripts/7_run_adahint_2k.py — AdaHint 2k-query experiment.

AdaHint extends Bao (Marcus et al., SIGMOD 2021) with two novel contributions:
  1. Adaptive Hint Pruning — progressively retires hint sets that are never
     chosen, reducing per-query EXPLAIN calls from 49 to ~8–15 after warm-up.
  2. Stable Training — gradient clipping + NaN guard + lower LR fix the
     gradient-explosion issue observed in the original Bao run.

Usage
-----
    python main_scripts/7_run_adahint_2k.py [options]

Options
-------
    --tpch-n   N    queries from TPC-H   (default 1000)
    --imdb-n   N    queries from IMDb    (default 1000)
    --output   PATH results JSON file    (default outputs/adahint_2k_results.json)
    --seed     INT  random seed          (default 42)
    --timeout  MS   per-query timeout ms (default 60000)

For each query the script:
  1. Asks AdaHint to select the best hint set (parallel EXPLAIN × active hints).
  2. Executes the query with AdaHint's selected hints → adahint_time_ms.
  3. Executes the query with all hints enabled (default PG) → pg_time_ms.
  4. Records the experience (triggers auto-retrain every 100 queries).

Output
------
  outputs/adahint_2k_results.json  — per-query records + summary statistics
  Console summary printed at the end.
"""

import argparse
import json
import logging
import os
import random
import sys
import time
from pathlib import Path

import psycopg2

# ── project root on path ──────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.config import DB_CONFIG, log
from bao.bao_model  import BaoModel
from bao.hint_sets  import HINT_SETS, DEFAULT_HINT_IDX, apply_hint_set, describe_hint_set

logging.basicConfig(
    level   = logging.INFO,
    format  = "%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt = "%Y-%m-%d %H:%M:%S",
)

# ── Query sources ─────────────────────────────────────────────────────────────
QUERY_SOURCES = {
    "tpch": [
        "outputs/tpch/queries.sql",
    ],
    "imdb": [
        "imdb_pg_dataset/imdb_marcus_20k.sql",
        "outputs/imdb/queries.sql",
    ],
}


# ------------------------------------------------------------------
# Query loading
# ------------------------------------------------------------------

def _load_queries(schema: str, n: int, seed: int) -> list[str]:
    """Load up to n SELECT queries from the first available source file."""
    for path in QUERY_SOURCES.get(schema, []):
        if not os.path.exists(path):
            continue
        with open(path) as f:
            raw = f.read()
        queries = [
            q.strip()
            for q in raw.split(";")
            if q.strip() and q.strip().upper().startswith(("SELECT", "WITH"))
        ]
        if not queries:
            continue
        log.info("Loaded %d queries from %s for schema '%s'", len(queries), path, schema)
        rng = random.Random(seed)
        rng.shuffle(queries)
        return queries[:n]

    log.warning("No query file found for schema '%s'. Tried: %s", schema, QUERY_SOURCES.get(schema))
    return []


# ------------------------------------------------------------------
# Single query execution
# ------------------------------------------------------------------

def _execute(conn, sql: str, hint_set: dict, timeout_ms: int) -> float | None:
    """Execute sql with hint_set applied; return wall-clock ms or None on error."""
    try:
        with conn.cursor() as cur:
            apply_hint_set(cur, hint_set)
            cur.execute(f"SET statement_timeout = {timeout_ms};")
            t0 = time.perf_counter()
            cur.execute(sql)
            elapsed = (time.perf_counter() - t0) * 1000.0
            for flag in hint_set:
                cur.execute(f"SET {flag} = on;")
            conn.commit()
            return elapsed
    except psycopg2.errors.QueryCanceled:
        conn.rollback()
        return float(timeout_ms)
    except Exception as exc:
        log.debug("Execute failed: %s", exc)
        try:
            conn.rollback()
        except Exception:
            pass
        return None


def _open_conn(schema: str) -> psycopg2.extensions.connection:
    cfg = DB_CONFIG[schema]
    conn = psycopg2.connect(**cfg)
    conn.autocommit = False
    with conn.cursor() as cur:
        cur.execute("SET jit = off;")
        cur.execute("SET max_parallel_workers_per_gather = 0;")
    conn.commit()
    return conn


# ------------------------------------------------------------------
# Per-schema experiment loop
# ------------------------------------------------------------------

def _run_schema(
    schema:     str,
    queries:    list[str],
    timeout_ms: int,
    adahint:    BaoModel,
) -> list[dict]:
    """Run all queries for one schema. Returns list of per-query result dicts."""
    results: list[dict] = []

    try:
        conn = _open_conn(schema)
    except Exception as exc:
        log.error("Cannot connect to DB for schema '%s': %s", schema, exc)
        return results

    default_hs = HINT_SETS[DEFAULT_HINT_IDX]

    for i, sql in enumerate(queries):
        entry: dict = {
            "schema":    schema,
            "query_idx": i,
            "sql":       sql[:300],
        }

        # 1. AdaHint selects a hint set
        try:
            sel = adahint.select_plan(sql)
            hint_idx               = sel["hint_set_idx"]
            entry["hint_idx"]      = hint_idx
            entry["hint_desc"]     = sel["hint_desc"]
            entry["is_exploring"]  = sel["is_exploring"]
            entry["n_plans"]       = sel["n_plans"]
            entry["n_active_hints"]  = sel.get("n_active_hints", len(HINT_SETS))
            entry["n_dormant_hints"] = sel.get("n_dormant_hints", 0)
            plan_json              = sel.get("plan_json")
        except Exception as exc:
            log.warning("[%s] q%d select_plan failed: %s", schema, i, exc)
            hint_idx               = DEFAULT_HINT_IDX
            entry["hint_idx"]      = hint_idx
            entry["hint_desc"]     = describe_hint_set(HINT_SETS[hint_idx])
            entry["is_exploring"]  = True
            entry["n_plans"]       = 0
            entry["n_active_hints"]  = len(HINT_SETS)
            entry["n_dormant_hints"] = 0
            plan_json              = None

        # 2. Execute with AdaHint's selected hints
        adahint_ms = _execute(conn, sql, HINT_SETS[hint_idx], timeout_ms)
        entry["adahint_time_ms"] = adahint_ms

        # 3. Execute with default PostgreSQL (all enabled)
        pg_ms = _execute(conn, sql, default_hs, timeout_ms)
        entry["pg_time_ms"] = pg_ms

        # 4. Derived metrics
        if adahint_ms and pg_ms and adahint_ms > 0:
            entry["speedup"]       = round(pg_ms / adahint_ms, 4)
            entry["regression_ms"] = max(0.0, round(adahint_ms - pg_ms, 2))
        else:
            entry["speedup"]       = None
            entry["regression_ms"] = None

        # 5. Record experience
        if adahint_ms is not None:
            try:
                adahint.record_experience(
                    sql          = sql,
                    hint_set_idx = hint_idx,
                    observed_ms  = adahint_ms,
                    plan_json    = plan_json,
                )
            except Exception as exc:
                log.debug("record_experience failed: %s", exc)

        results.append(entry)

        # Progress log every 25 queries
        if (i + 1) % 25 == 0 or i == 0:
            speedup_str = (
                f"{entry['speedup']:.2f}x" if entry["speedup"] is not None else "n/a"
            )
            log.info(
                "[%s] %d/%d — PG %.0fms  AdaHint %.0fms  speedup %s  "
                "exploring=%s  active_hints=%d",
                schema, i + 1, len(queries),
                pg_ms or 0, adahint_ms or 0, speedup_str,
                entry["is_exploring"], entry["n_active_hints"],
            )

        # Thesis milestone log every 100 queries
        if (i + 1) % 100 == 0:
            last_retrain = (adahint._retrain_history[-1]
                            if adahint._retrain_history else {})
            log.info(
                "── MILESTONE [%s] query=%d  active_hints=%d/%d  dormant=%d  "
                "last_loss=%.4f  shield_triggers=%d  experience=%d ──",
                schema, i + 1,
                entry["n_active_hints"], len(adahint.pruner.active_set) + len(adahint.pruner.dormant_set),
                len(adahint.pruner.dormant_set),
                last_retrain.get("final_loss", float("nan")),
                last_retrain.get("shield_triggers", 0),
                len(adahint.experience),
            )

    conn.close()
    return results


# ------------------------------------------------------------------
# Summary statistics
# ------------------------------------------------------------------

def _summarize(results: list[dict], schema: str | None = None) -> dict:
    subset = [r for r in results if (schema is None or r["schema"] == schema)]
    valid  = [r for r in subset if r.get("speedup") is not None]

    if not valid:
        return {"schema": schema or "all", "n_valid": 0}

    speedups   = [r["speedup"] for r in valid]
    pg_times   = [r["pg_time_ms"] for r in valid if r.get("pg_time_ms")]
    ah_times   = [r["adahint_time_ms"] for r in valid if r.get("adahint_time_ms")]
    act_hints  = [r["n_active_hints"] for r in subset if r.get("n_active_hints")]

    def pct(lst, p):
        lst_s = sorted(lst)
        idx   = max(0, int(len(lst_s) * p / 100) - 1)
        return lst_s[idx]

    return {
        "schema":             schema or "all",
        "n_queries":          len(subset),
        "n_valid":            len(valid),
        "mean_speedup":       round(sum(speedups) / len(speedups), 4),
        "median_speedup":     round(pct(speedups, 50), 4),
        "p95_speedup":        round(pct(speedups, 95), 4),
        "p99_speedup":        round(pct(speedups, 99), 4),
        "improved_pct":       round(100 * sum(1 for s in speedups if s > 1.05) / len(valid), 1),
        "regressed_pct":      round(100 * sum(1 for s in speedups if s < 0.90) / len(valid), 1),
        "pg_p95_ms":          round(pct(pg_times,  95), 1) if pg_times  else None,
        "adahint_p95_ms":     round(pct(ah_times,  95), 1) if ah_times  else None,
        "pg_p99_ms":          round(pct(pg_times,  99), 1) if pg_times  else None,
        "adahint_p99_ms":     round(pct(ah_times,  99), 1) if ah_times  else None,
        "pg_total_s":         round(sum(pg_times)  / 1000, 1) if pg_times  else None,
        "adahint_total_s":    round(sum(ah_times)  / 1000, 1) if ah_times  else None,
        "avg_active_hints":   round(sum(act_hints) / len(act_hints), 1) if act_hints else None,
        "final_active_hints": act_hints[-1] if act_hints else None,
    }


def _print_summary(stats: dict) -> None:
    s = stats.get("schema", "all")
    log.info("=" * 60)
    log.info("ADAHINT RESULTS — schema: %s  (n=%d valid)", s, stats.get("n_valid", 0))
    log.info("  Speedup vs PG:  mean=%.3fx  median=%.3fx  p95=%.3fx  p99=%.3fx",
             stats.get("mean_speedup",   0),
             stats.get("median_speedup", 0),
             stats.get("p95_speedup",    0),
             stats.get("p99_speedup",    0))
    log.info("  Improved (>5%%): %.1f%%   Regressed (>10%%): %.1f%%",
             stats.get("improved_pct",  0),
             stats.get("regressed_pct", 0))
    log.info("  Tail latency P95 — PG: %.0fms  AdaHint: %.0fms",
             stats.get("pg_p95_ms",      0) or 0,
             stats.get("adahint_p95_ms", 0) or 0)
    log.info("  Total wall time — PG: %.1fs  AdaHint: %.1fs",
             stats.get("pg_total_s",     0) or 0,
             stats.get("adahint_total_s",0) or 0)
    log.info("  Hint pruning — avg active: %.1f  final active: %s",
             stats.get("avg_active_hints",   0) or 0,
             stats.get("final_active_hints", "n/a"))
    log.info("=" * 60)


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="AdaHint 2k-query experiment")
    parser.add_argument("--tpch-n",  type=int,   default=1000,
                        help="Number of TPC-H queries (default 1000)")
    parser.add_argument("--imdb-n",  type=int,   default=1000,
                        help="Number of IMDb queries  (default 1000)")
    parser.add_argument("--output",  default="outputs/adahint_2k_results.json",
                        help="Output JSON file")
    parser.add_argument("--seed",    type=int,   default=42)
    parser.add_argument("--timeout", type=int,   default=60_000,
                        help="Per-query timeout in ms (default 60000)")
    args = parser.parse_args()

    os.makedirs("outputs", exist_ok=True)
    all_results: list[dict] = []

    # ── TPC-H ─────────────────────────────────────────────────────
    if args.tpch_n > 0:
        tpch_queries = _load_queries("tpch", args.tpch_n, args.seed)
        if tpch_queries:
            log.info("Starting TPC-H AdaHint experiment: %d queries", len(tpch_queries))
            adahint_tpch = BaoModel(schema="tpch")
            tpch_results = _run_schema("tpch", tpch_queries, args.timeout, adahint_tpch)
            all_results.extend(tpch_results)
            _print_summary(_summarize(tpch_results, "tpch"))
        else:
            log.warning("No TPC-H queries found; skipping TPC-H experiment.")

    # ── IMDb ──────────────────────────────────────────────────────
    if args.imdb_n > 0:
        imdb_queries = _load_queries("imdb", args.imdb_n, args.seed)
        if imdb_queries:
            log.info("Starting IMDb AdaHint experiment: %d queries", len(imdb_queries))
            adahint_imdb = BaoModel(schema="imdb")
            imdb_results = _run_schema("imdb", imdb_queries, args.timeout, adahint_imdb)
            all_results.extend(imdb_results)
            _print_summary(_summarize(imdb_results, "imdb"))
        else:
            log.warning("No IMDb queries found; skipping IMDb experiment.")

    # ── Combined summary ──────────────────────────────────────────
    if all_results:
        _print_summary(_summarize(all_results))

    # ── Save results ──────────────────────────────────────────────
    output = {
        "meta": {
            "system":     "AdaHint",
            "tpch_n":     args.tpch_n,
            "imdb_n":     args.imdb_n,
            "timeout_ms": args.timeout,
            "seed":       args.seed,
            "n_hint_sets": len(HINT_SETS),
        },
        "summary": {
            "tpch": _summarize([r for r in all_results if r["schema"] == "tpch"], "tpch"),
            "imdb": _summarize([r for r in all_results if r["schema"] == "imdb"], "imdb"),
            "all":  _summarize(all_results),
        },
        "results": all_results,
    }

    with open(args.output, "w") as f:
        json.dump(output, f, indent=2)
    log.info("Results written to %s", args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
