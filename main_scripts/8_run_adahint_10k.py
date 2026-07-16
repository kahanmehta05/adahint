"""
main_scripts/8_run_adahint_10k.py — AdaHint 10k convergence experiment.

Continues from the Phase 1 (1k query) checkpoint.  Runs 5,000 additional
queries per dataset (TPC-H and IMDb) and produces the structured result files
needed to compare AdaHint against the Bao SIGMOD 2021 paper.

Phase definitions (global query_idx, per schema):
    Phase 1:  0–499    cold start / exploration
    Phase 2:  500–1999 early convergence
    Phase 3:  2000–2999 convergence zone
    Phase 4:  3000–3999 exploitation       } PRIMARY RESULTS
    Phase 5:  4000–4999 extended eval      }

All comparisons against the Bao paper use Phase 4+5 data only.

FRESH START: models and experience buffers are initialised from scratch (no
prior checkpoints loaded).  This ensures a fair, unbiased comparison with the
Bao SIGMOD 2021 paper which also starts from zero experience.

Outputs (in results/)
----------------------
    tpch_results.jsonl          per-query rows (JSONL, appended crash-safely)
    imdb_results.jsonl
    tpch_cycle_stats.jsonl      per-retrain-cycle aggregate stats
    imdb_cycle_stats.jsonl
    tpch_percentiles.json       latency percentiles (Phase 4+5 only)
    imdb_percentiles.json
    adahint_overhead.jsonl      optimization overhead vs active hints
    final_summary.json          top-level summary + Bao paper comparison

Usage
-----
    python main_scripts/8_run_adahint_10k.py [options]

Options
-------
    --tpch-n   N    new queries from TPC-H (default 5000)
    --imdb-n   N    new queries from IMDb  (default 5000)
    --seed     INT  random seed            (default 42)
    --timeout  MS   per-query timeout ms  (default 60000)
    --results  DIR  output directory       (default results)
"""

import argparse
import hashlib
import json
import logging
import math
import os
import random
import sys
import time
from pathlib import Path

import psycopg2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.config import DB_CONFIG, log
from bao.bao_model import BaoModel
from bao.hint_sets import HINT_SETS, DEFAULT_HINT_IDX, apply_hint_set, describe_hint_set

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

# ── Constants ─────────────────────────────────────────────────────────────────
TIMEOUT_MS        = 60_000       # hard cap for timeouts
TIMEOUT_THRESH    = 59_000       # flag queries >= this as timeout
QUERY_IDX_OFFSET  = 0            # fresh run — indices start at 0
FRESH_FEEDBACK_DIR = "feedback/run_10k"  # separate dir; preserves old checkpoints
BAO_PAPER_P99_IMDB_MS    = 20_000   # from Bao paper (N1-8 VM result)
BAO_PAPER_P99_PG_IMDB_MS = 130_000  # from Bao paper

QUERY_SOURCES = {
    "tpch": ["outputs/tpch/queries.sql"],
    "imdb": ["imdb_pg_dataset/imdb_marcus_20k.sql"],
}


# ── Phase assignment ──────────────────────────────────────────────────────────

def _phase(query_idx: int) -> int:
    if query_idx < 500:   return 1   # cold start / exploration
    if query_idx < 2000:  return 2   # early convergence
    if query_idx < 3000:  return 3   # convergence zone
    if query_idx < 4000:  return 4   # exploitation (PRIMARY)
    return 5                         # extended evaluation (4000–4999)


# ── Query loading ─────────────────────────────────────────────────────────────

def _sql_hash(sql: str) -> str:
    return hashlib.sha256(sql.encode()).hexdigest()[:16]


def _load_queries(schema: str, n: int, seed: int) -> list[str]:
    """
    Load queries from source file, shuffle with seed, deduplicate by hash,
    return up to n.  Fresh run — no queries are skipped.
    """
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

        rng = random.Random(seed)
        rng.shuffle(queries)

        # Deduplicate by hash
        seen: set[str] = set()
        unique: list[str] = []
        for q in queries:
            h = _sql_hash(q)
            if h not in seen:
                seen.add(h)
                unique.append(q)
            if len(unique) >= n:
                break

        log.info(
            "Loaded %d unique queries from %s for schema '%s' (pool: %d)",
            len(unique), path, schema, len(queries),
        )
        return unique[:n]

    log.warning("No query file found for schema '%s'", schema)
    return []


# ── DB helpers ────────────────────────────────────────────────────────────────

def _open_conn(schema: str) -> psycopg2.extensions.connection:
    cfg = DB_CONFIG[schema]
    conn = psycopg2.connect(**cfg)
    conn.autocommit = False
    with conn.cursor() as cur:
        cur.execute("SET jit = off;")
        cur.execute("SET max_parallel_workers_per_gather = 0;")
    conn.commit()
    return conn


def _execute(conn, sql: str, hint_set: dict, timeout_ms: int) -> float:
    """Execute sql with hint_set; return wall-clock ms (timeout_ms on timeout)."""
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
        return float(timeout_ms)


# ── JSONL helpers (crash-safe append) ────────────────────────────────────────

def _append_jsonl(path: str, obj: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(obj) + "\n")


def _load_jsonl(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return rows


# ── Statistics helpers ────────────────────────────────────────────────────────

def _percentile(lst: list[float], p: float) -> float:
    if not lst:
        return 0.0
    s = sorted(lst)
    idx = max(0, min(len(s) - 1, int(math.ceil(len(s) * p / 100)) - 1))
    return s[idx]


def _cycle_stats(
    rows: list[dict],
    retrain_cycle: int,
    adahint: BaoModel,
    retrain_info: dict,
) -> dict:
    spds      = [r["spd"] for r in rows if r.get("spd") is not None]
    opt_times = [r["optimization_ms"] for r in rows if r.get("optimization_ms") is not None]
    n_active  = rows[-1]["n_active_hints"] if rows else len(HINT_SETS)
    return {
        "retrain_cycle":   retrain_cycle,
        "cycle_start_idx": rows[0]["query_idx"]  if rows else 0,
        "cycle_end_idx":   rows[-1]["query_idx"] if rows else 0,
        "n_queries":       len(rows),
        "mean_spd":        round(sum(spds) / len(spds), 4)               if spds else 0.0,
        "median_spd":      round(_percentile(spds, 50), 4)               if spds else 0.0,
        "p95_spd":         round(_percentile(spds, 95), 4)               if spds else 0.0,
        "pct_improved":    round(100 * sum(1 for s in spds if s > 1.0) / max(len(spds), 1), 1),
        "pct_regressed":   round(100 * sum(1 for s in spds if s < 0.8) / max(len(spds), 1), 1),
        "pct_timeout":     round(100 * sum(1 for r in rows if r.get("is_timeout")) / max(len(rows), 1), 1),
        "mean_opt_ms":     round(sum(opt_times) / len(opt_times), 2)     if opt_times else 0.0,
        "n_active_hints":  n_active,
        "final_loss":      round(retrain_info.get("final_loss", -1.0), 4),
        "n_experience":    len(adahint.experience),
    }


def _percentile_report(rows: list[dict], dataset: str, phase_label: str) -> dict:
    pg_ms = [r["pg_ms"] for r in rows if r.get("pg_ms") is not None]
    ah_ms = [r["ah_ms"] for r in rows if r.get("ah_ms") is not None]
    spds  = [r["spd"]   for r in rows if r.get("spd")   is not None]
    return {
        "dataset":       dataset,
        "phase":         phase_label,
        "n_queries":     len(rows),
        "pg_p50":        round(_percentile(pg_ms, 50),  2),
        "pg_p95":        round(_percentile(pg_ms, 95),  2),
        "pg_p99":        round(_percentile(pg_ms, 99),  2),
        "pg_p995":       round(_percentile(pg_ms, 99.5),2),
        "ah_p50":        round(_percentile(ah_ms, 50),  2),
        "ah_p95":        round(_percentile(ah_ms, 95),  2),
        "ah_p99":        round(_percentile(ah_ms, 99),  2),
        "ah_p995":       round(_percentile(ah_ms, 99.5),2),
        "spd_p50":       round(_percentile(spds, 50),   4),
        "spd_p95":       round(_percentile(spds, 95),   4),
        "spd_mean":      round(sum(spds) / max(len(spds), 1), 4),
        "pct_improved":  round(100 * sum(1 for s in spds if s > 1.0) / max(len(spds), 1), 1),
        "pct_regressed": round(100 * sum(1 for s in spds if s < 0.8) / max(len(spds), 1), 1),
        "pct_timeout":   round(100 * sum(1 for r in rows if r.get("is_timeout")) / max(len(rows), 1), 1),
    }


# ── Per-schema experiment loop ────────────────────────────────────────────────

def _run_schema(
    schema:      str,
    queries:     list[str],
    timeout_ms:  int,
    adahint:     BaoModel,
    results_dir: str,
) -> list[dict]:
    results_path     = os.path.join(results_dir, f"{schema}_results.jsonl")
    cycle_stats_path = os.path.join(results_dir, f"{schema}_cycle_stats.jsonl")
    overhead_path    = os.path.join(results_dir, "adahint_overhead.jsonl")

    # Fresh run: truncate any leftover files from a previous interrupted run
    os.makedirs(results_dir, exist_ok=True)
    for p in (results_path, cycle_stats_path):
        open(p, "w").close()

    all_rows: list[dict] = []
    cycle_buf: list[dict] = []   # rows accumulated for the current cycle
    default_hs = HINT_SETS[DEFAULT_HINT_IDX]

    try:
        conn = _open_conn(schema)
    except Exception as exc:
        log.error("Cannot connect to DB for schema '%s': %s", schema, exc)
        return []

    for local_i, sql in enumerate(queries):
        query_idx     = QUERY_IDX_OFFSET + local_i
        retrain_cycle = query_idx // 100
        phase         = _phase(query_idx)
        sql_hash      = _sql_hash(sql)

        # ── 1. Select plan (timed) ─────────────────────────────────────────
        t_sel_start = time.perf_counter()
        try:
            sel = adahint.select_plan(sql)
        except Exception as exc:
            log.warning("[%s] q%d select_plan failed: %s", schema, query_idx, exc)
            sel = {
                "hint_set_idx":   DEFAULT_HINT_IDX,
                "hint_desc":      describe_hint_set(HINT_SETS[DEFAULT_HINT_IDX]),
                "is_exploring":   True,
                "n_plans":        0,
                "n_active_hints": len(HINT_SETS),
                "n_dormant_hints": 0,
                "plan_json":      None,
            }
        optimization_ms = (time.perf_counter() - t_sel_start) * 1000.0

        hint_idx  = sel["hint_set_idx"]
        plan_json = sel.get("plan_json")

        # ── 2. Execute with AdaHint's hint set ────────────────────────────
        ah_ms = _execute(conn, sql, HINT_SETS[hint_idx], timeout_ms)

        # ── 3. Execute with PostgreSQL default ────────────────────────────
        pg_ms = _execute(conn, sql, default_hs, timeout_ms)

        # ── 4. Compute derived fields ─────────────────────────────────────
        is_timeout = ah_ms >= TIMEOUT_THRESH
        if is_timeout:
            ah_ms = float(TIMEOUT_MS)  # cap consistently

        spd = round(pg_ms / ah_ms, 4) if ah_ms > 0 else None

        # ── 5. Record experience (with timeout flag) ──────────────────────
        try:
            adahint.record_experience(
                sql          = sql,
                hint_set_idx = hint_idx,
                observed_ms  = ah_ms,
                plan_json    = plan_json,
                is_timeout   = is_timeout,
            )
        except Exception as exc:
            log.debug("record_experience failed: %s", exc)

        # ── 6. Build result row ───────────────────────────────────────────
        row: dict = {
            "query_idx":      query_idx,
            "retrain_cycle":  retrain_cycle,
            "phase":          phase,
            "sql_hash":       sql_hash,
            "hint_set_idx":   hint_idx,
            "hint_desc":      sel["hint_desc"],
            "pg_ms":          round(pg_ms,          2),
            "ah_ms":          round(ah_ms,          2),
            "spd":            spd,
            "is_timeout":     is_timeout,
            "is_exploring":   sel["is_exploring"],
            "optimization_ms": round(optimization_ms, 2),
            "n_active_hints": sel.get("n_active_hints",  len(HINT_SETS)),
            "n_dormant_hints":sel.get("n_dormant_hints", 0),
            "experience_size":len(adahint.experience),
            "is_trained":     adahint._trained,
        }

        # Crash-safe append
        _append_jsonl(results_path, row)
        all_rows.append(row)
        cycle_buf.append(row)

        # ── 7. Progress logging ───────────────────────────────────────────
        if (local_i + 1) % 25 == 0 or local_i == 0:
            log.info(
                "[%s] q%d (global) phase=%d — PG %.0fms  AH %.0fms  "
                "spd=%.2fx  timeout=%s  active_hints=%d  opt=%.0fms",
                schema, query_idx, phase,
                pg_ms, ah_ms, spd or 0.0, is_timeout,
                row["n_active_hints"], optimization_ms,
            )

        # ── 8. Cycle-boundary flush ───────────────────────────────────────
        # Fire when the *next* query would start a new cycle, or at end.
        next_cycle = (query_idx + 1) // 100
        is_last    = local_i == len(queries) - 1
        if next_cycle != retrain_cycle or is_last:
            retrain_info = (adahint._retrain_history[-1]
                            if adahint._retrain_history else {})
            stats = _cycle_stats(cycle_buf, retrain_cycle, adahint, retrain_info)
            _append_jsonl(cycle_stats_path, stats)

            # Overhead row
            theoretical_savings = (49 - row["n_active_hints"]) / 49 * 100
            _append_jsonl(overhead_path, {
                "schema":              schema,
                "retrain_cycle":       retrain_cycle,
                "n_active_hints":      row["n_active_hints"],
                "mean_opt_ms":         stats["mean_opt_ms"],
                "theoretical_savings": round(theoretical_savings, 1),
                "mean_spd":            stats["mean_spd"],
            })

            log.info(
                "[cycle %d] schema=%s  mean_spd=%.3fx  pct_improved=%.1f%%  "
                "n_active=%d  loss=%.4f  experience=%d",
                retrain_cycle, schema,
                stats["mean_spd"], stats["pct_improved"],
                stats["n_active_hints"],
                retrain_info.get("final_loss", float("nan")),
                len(adahint.experience),
            )
            cycle_buf = []

    conn.close()
    return all_rows


# ── Final report builders ─────────────────────────────────────────────────────

def _build_percentiles(rows: list[dict], dataset: str) -> dict:
    phase45 = [r for r in rows if r.get("phase", 0) >= 4]
    return _percentile_report(phase45, dataset, "4+5")


def _build_final_summary(
    tpch_rows: list[dict],
    imdb_rows: list[dict],
    tpch_adahint: BaoModel,
    imdb_adahint: BaoModel,
) -> dict:
    def _schema_summary(rows: list[dict], adahint: BaoModel) -> dict:
        phase45 = [r for r in rows if r.get("phase", 0) >= 4]
        all_spd  = [r["spd"] for r in rows    if r.get("spd") is not None]
        spd45    = [r["spd"] for r in phase45 if r.get("spd") is not None]
        pg45     = [r["pg_ms"] for r in phase45 if r.get("pg_ms") is not None]
        ah45     = [r["ah_ms"] for r in phase45 if r.get("ah_ms") is not None]
        opt_ms   = [r["optimization_ms"] for r in rows if r.get("optimization_ms") is not None]
        p99_pg   = _percentile(pg45, 99)
        p99_ah   = _percentile(ah45, 99)
        return {
            "total_queries":        len(rows),
            "phase4_5_queries":     len(phase45),
            "mean_spd_all":         round(sum(all_spd) / max(len(all_spd), 1), 4),
            "mean_spd_phase45":     round(sum(spd45)   / max(len(spd45),   1), 4),
            "p99_pg_ms":            round(p99_pg, 1),
            "p99_ah_ms":            round(p99_ah, 1),
            "p99_reduction_pct":    round((p99_pg - p99_ah) / max(p99_pg, 1) * 100, 1),
            "regression_rate":      round(
                100 * sum(1 for s in spd45 if s < 0.8) / max(len(spd45), 1), 1),
            "mean_opt_ms":          round(sum(opt_ms) / max(len(opt_ms), 1), 2),
            "final_n_active_hints": adahint.pruner.n_active,
        }

    tpch_s = _schema_summary(tpch_rows, tpch_adahint)
    imdb_s = _schema_summary(imdb_rows, imdb_adahint)

    return {
        "tpch": tpch_s,
        "imdb": imdb_s,
        "bao_paper_comparison": {
            "bao_p99_imdb_ms":       BAO_PAPER_P99_IMDB_MS,
            "bao_pg_p99_imdb_ms":    BAO_PAPER_P99_PG_IMDB_MS,
            "our_p99_ah_ms":         imdb_s["p99_ah_ms"],
            "our_p99_pg_ms":         imdb_s["p99_pg_ms"],
            "our_p99_reduction_pct": imdb_s["p99_reduction_pct"],
        },
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> int:
    parser = argparse.ArgumentParser(description="AdaHint 10k convergence experiment")
    parser.add_argument("--tpch-n",  type=int, default=5000)
    parser.add_argument("--imdb-n",  type=int, default=5000)
    parser.add_argument("--seed",    type=int, default=42)
    parser.add_argument("--timeout", type=int, default=TIMEOUT_MS)
    parser.add_argument("--results", default="results")
    args = parser.parse_args()

    os.makedirs(args.results, exist_ok=True)

    tpch_rows: list[dict] = []
    imdb_rows: list[dict] = []
    tpch_adahint = imdb_adahint = None

    # ── TPC-H ──────────────────────────────────────────────────────────────
    if args.tpch_n > 0:
        tpch_queries = _load_queries("tpch", args.tpch_n, args.seed)
        if tpch_queries:
            log.info(
                "TPC-H: fresh 5k-query run — model initialised from scratch",
                )
            tpch_adahint = BaoModel(
                schema="tpch",
                fresh_start=True,
                feedback_dir=FRESH_FEEDBACK_DIR,
            )
            log.info(
                "TPC-H BaoModel ready — experience=%d  trained=%s",
                len(tpch_adahint.experience), tpch_adahint._trained,
            )
            tpch_rows = _run_schema(
                "tpch", tpch_queries, args.timeout, tpch_adahint, args.results
            )
        else:
            log.warning("No TPC-H queries found; skipping.")

    # ── IMDb ───────────────────────────────────────────────────────────────
    if args.imdb_n > 0:
        imdb_queries = _load_queries("imdb", args.imdb_n, args.seed)
        if imdb_queries:
            log.info(
                "IMDb: fresh 5k-query run — model initialised from scratch",
            )
            imdb_adahint = BaoModel(
                schema="imdb",
                fresh_start=True,
                feedback_dir=FRESH_FEEDBACK_DIR,
            )
            log.info(
                "IMDb BaoModel ready — experience=%d  trained=%s",
                len(imdb_adahint.experience), imdb_adahint._trained,
            )
            imdb_rows = _run_schema(
                "imdb", imdb_queries, args.timeout, imdb_adahint, args.results
            )
        else:
            log.warning("No IMDb queries found; skipping.")

    # ── End-of-run analytics ───────────────────────────────────────────────
    if tpch_rows and tpch_adahint:
        perc = _build_percentiles(tpch_rows, "tpch")
        with open(os.path.join(args.results, "tpch_percentiles.json"), "w") as f:
            json.dump(perc, f, indent=2)
        log.info("TPC-H Phase 4+5 — mean_spd=%.3fx  p99_pg=%.0fms  p99_ah=%.0fms",
                 perc["spd_mean"], perc["pg_p99"], perc["ah_p99"])

    if imdb_rows and imdb_adahint:
        perc = _build_percentiles(imdb_rows, "imdb")
        with open(os.path.join(args.results, "imdb_percentiles.json"), "w") as f:
            json.dump(perc, f, indent=2)
        log.info("IMDb Phase 4+5 — mean_spd=%.3fx  p99_pg=%.0fms  p99_ah=%.0fms",
                 perc["spd_mean"], perc["pg_p99"], perc["ah_p99"])

    if tpch_adahint and imdb_adahint:
        summary = _build_final_summary(tpch_rows, imdb_rows, tpch_adahint, imdb_adahint)
        out_path = os.path.join(args.results, "final_summary.json")
        with open(out_path, "w") as f:
            json.dump(summary, f, indent=2)
        log.info("Final summary written to %s", out_path)

        # Print success-criteria check
        t = summary["tpch"]
        im = summary["imdb"]
        log.info("=" * 70)
        log.info("SUCCESS CRITERIA CHECK (Phase 4+5)")
        log.info("  TPC-H mean_spd_phase45 = %.3fx  (target > 1.2)", t["mean_spd_phase45"])
        log.info("  IMDb  mean_spd_phase45 = %.3fx  (target > 1.3)", im["mean_spd_phase45"])
        log.info("  IMDb  P99 reduction    = %.1f%%  (target > 30%%)", im["p99_reduction_pct"])
        log.info("  IMDb  regression_rate  = %.1f%%  (target < 15%%)", im["regression_rate"])
        log.info("  TPC-H final hints      = %d / 49", t["final_n_active_hints"])
        log.info("  IMDb  final hints      = %d / 49", im["final_n_active_hints"])
        log.info("=" * 70)

    return 0


if __name__ == "__main__":
    sys.exit(main())
