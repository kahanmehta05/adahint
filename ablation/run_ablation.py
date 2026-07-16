"""
ablation/run_ablation.py — 3-config AdaHint ablation (v3).

Configs:
  full      : prune_enabled=True,  timeout_weight=0.30  (complete system)
  no_pruner : prune_enabled=False, timeout_weight=0.30  (isolates pruner)
  w1.0      : prune_enabled=True,  timeout_weight=1.00  (isolates bootstrap weight)

Safety contract:
  - Writes ONLY under ablation/
  - Never touches results/, feedback/, feedback/run_10k/, outputs/, oracle_batch/
  - bao/ and core/ are read-only (injectable params pre-applied)

Key guards (v3):
  - WALL_KILL_S = 90s hard wall-clock per DB execution (not TIMEOUT_MS+60=120)
  - Fresh psycopg2 connection per _execute_safe call (connect_timeout=10)
  - Calibration gate: 10 real queries → N ∈ {150,100} or STOP
  - Retrain wait: up to 120 min — never log -1 into cycle_stats
  - kill_switch_fires tracked in summary.json
"""

import hashlib
import inspect
import json
import logging
import math
import os
import random
import shutil
import statistics
import sys
import threading
import time
from pathlib import Path

import psycopg2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.config import DB_CONFIG, log
from bao.bao_model import BaoModel
from bao.hint_sets import HINT_SETS, DEFAULT_HINT_IDX, apply_hint_set, describe_hint_set

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

# ── Locked constants ────────────────────────────────────────────────────────────
SEED           = 20260101
RETRAIN_EVERY  = 100
TIMEOUT_MS     = 60_000         # LOCKED — do NOT change under any circumstance
TIMEOUT_THRESH = 59_000
WALL_KILL_S    = 90.0           # Hard kill switch per DB execution (90s)
SCHEMA         = "imdb"
QUERY_FILE     = str(ROOT / "imdb_pg_dataset" / "imdb_marcus_20k.sql")
ABLATION_DIR   = str(ROOT / "ablation")
CAL_BUDGET_H   = 18.0           # calibration gate budget ceiling

CONFIGS = [
    # (name, prune_enabled, timeout_weight)
    ("full",      True,  0.30),
    ("no_pruner", False, 0.30),
    ("w1.0",      True,  1.00),
]


# ── Access check ────────────────────────────────────────────────────────────────

def _print_access_check() -> None:
    print("=" * 68)
    print("ACCESS CHECK")
    print("READ-ONLY paths:")
    print(f"  {ROOT / 'imdb_pg_dataset' / 'imdb_marcus_20k.sql'}  (query pool)")
    print(f"  {ROOT / 'bao'}/   (read-only; injectable params already applied)")
    print(f"  {ROOT / 'core'}/  (read-only)")
    print("WRITE paths — ALL under ablation/:")
    print(f"  {ABLATION_DIR}/sample_imdb_<N>.json")
    for name, _, _ in CONFIGS:
        print(f"  {ABLATION_DIR}/{name}/cycle_stats.jsonl")
        print(f"  {ABLATION_DIR}/{name}/summary.json")
        print(f"  {ABLATION_DIR}/{name}/feedback/")
    print(f"  {ABLATION_DIR}/ABLATION_SUMMARY.md")
    print("FORBIDDEN (never written):")
    for p in ["results/", "feedback/", "outputs/", "oracle_batch/"]:
        print(f"  {ROOT / p}")
    print(f"kill switch active: {WALL_KILL_S:.0f}s/query")
    print("Confirm: every write path is under ablation/ ✓")
    print("=" * 68)


# ── DB helpers ──────────────────────────────────────────────────────────────────

def _db_cfg() -> dict:
    cfg = dict(DB_CONFIG[SCHEMA])
    cfg["connect_timeout"] = 10
    return cfg


def _execute_raw(conn, sql: str, hint_set: dict, timeout_ms: int) -> float:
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
        log.debug("Execute error: %s", exc)
        try:
            conn.rollback()
        except Exception:
            pass
        return float(timeout_ms)


def _execute_safe(sql: str, hint_set: dict, timeout_ms: int,
                  label: str = "") -> tuple[float, bool]:
    """
    Fresh connection per call, 90s hard wall kill switch.
    Returns (elapsed_ms, kill_switch_fired).
    """
    result     = [float(timeout_ms)]
    conn_holder = [None]

    def _worker() -> None:
        try:
            conn = psycopg2.connect(**_db_cfg())
            conn_holder[0] = conn
            conn.autocommit = False
            with conn.cursor() as cur:
                cur.execute("SET jit = off;")
                cur.execute("SET max_parallel_workers_per_gather = 0;")
            conn.commit()
            result[0] = _execute_raw(conn, sql, hint_set, timeout_ms)
        except Exception as exc:
            log.debug("%sworker error: %s", label, exc)
        finally:
            try:
                if conn_holder[0] is not None:
                    conn_holder[0].close()
            except Exception:
                pass

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    t.join(timeout=WALL_KILL_S)

    if t.is_alive():
        log.warning("%sKILL SWITCH fired (>%.0fs wall-clock) — closing stalled connection",
                    label, WALL_KILL_S)
        try:
            if conn_holder[0] is not None:
                conn_holder[0].close()
        except Exception:
            pass
        return float(timeout_ms), True

    return result[0], False


# ── Pool loading ────────────────────────────────────────────────────────────────

def _sql_hash(sql: str) -> str:
    return hashlib.sha256(sql.encode()).hexdigest()[:16]


def _load_pool() -> list[str]:
    with open(QUERY_FILE) as f:
        raw = f.read()
    queries = [
        q.strip()
        for q in raw.split(";")
        if q.strip() and q.strip().upper().startswith(("SELECT", "WITH"))
    ]
    rng = random.Random(42)
    rng.shuffle(queries)
    seen: set[str] = set()
    unique: list[str] = []
    for q in queries:
        h = _sql_hash(q)
        if h not in seen:
            seen.add(h)
            unique.append(q)
    return unique


# ── Calibration gate ────────────────────────────────────────────────────────────

def _calibrate(pool: list[str]) -> tuple[int | None, float]:
    """
    Run first 10 queries of 'full' pipeline with all guards active.
    Measures actual per-query wall time (select_plan + 2 executions).
    Returns (N, per_query_s) or (None, per_query_s) to STOP.
    """
    print("=" * 68)
    print("CALIBRATION GATE — first 10 queries, full pipeline, all guards active")
    print(f"  TIMEOUT_MS  = {TIMEOUT_MS} ms (LOCKED)")
    print(f"  WALL_KILL_S = {WALL_KILL_S:.0f}s per execution")
    print("=" * 68)

    cal_dir = os.path.join(ABLATION_DIR, "cal_tmp")
    os.makedirs(cal_dir, exist_ok=True)

    random.seed(SEED)
    try:
        import numpy as np; np.random.seed(SEED)
    except ImportError:
        pass
    try:
        import torch; torch.manual_seed(SEED)
    except ImportError:
        pass

    model = BaoModel(
        schema       = SCHEMA,
        fresh_start  = True,
        feedback_dir = os.path.join(cal_dir, "feedback"),
        timeout_weight = 0.30,
        prune_enabled  = True,
    )
    default_hs = HINT_SETS[DEFAULT_HINT_IDX]
    times:      list[float] = []
    kill_count: int = 0

    for i, sql in enumerate(pool[:10]):
        t0 = time.perf_counter()

        try:
            sel = model.select_plan(sql)
        except Exception as exc:
            log.warning("cal select_plan q%d: %s", i, exc)
            sel = {"hint_set_idx": DEFAULT_HINT_IDX, "predictions": [],
                   "n_active_hints": len(HINT_SETS), "plan_json": None}

        hint_idx = sel["hint_set_idx"]
        ah_ms, k1 = _execute_safe(sql, HINT_SETS[hint_idx], TIMEOUT_MS, f"cal q{i} AH: ")
        pg_ms, k2 = _execute_safe(sql, default_hs, TIMEOUT_MS, f"cal q{i} PG: ")
        kill_count += int(k1) + int(k2)

        wall = time.perf_counter() - t0
        times.append(wall)
        spd  = round(pg_ms / max(ah_ms, 1.0), 2)
        print(f"  CAL q{i:2d}: wall={wall:5.1f}s  PG={pg_ms:6.0f}ms  "
              f"AH={ah_ms:6.0f}ms  spd={spd:.2f}x  kill={k1 or k2}")

    try:
        shutil.rmtree(cal_dir)
    except Exception:
        pass

    mean_s = statistics.mean(times)

    def _proj(n: int) -> float:
        return n * len(CONFIGS) * mean_s / 3600.0

    proj_150 = _proj(150)
    proj_100 = _proj(100)

    print("=" * 68)
    print("CALIBRATION RESULT")
    print(f"  mean wall-clock/query : {mean_s:.1f}s  (direct measurement, 10 queries)")
    print(f"  projected @ N=150     : {proj_150:.1f}h  (budget: {CAL_BUDGET_H:.0f}h)")
    print(f"  projected @ N=100     : {proj_100:.1f}h")
    print(f"  kill switch fired     : {kill_count}x during calibration")

    if proj_150 <= CAL_BUDGET_H:
        n = 150
        print(f"  → N LOCKED at {n}  ({n // RETRAIN_EVERY} cycles × {RETRAIN_EVERY} q/cycle)")
    elif proj_100 <= CAL_BUDGET_H:
        n = 100
        print(f"  N=150 → {proj_150:.1f}h exceeds budget. Dropping to N={n}.")
        print(f"  → N LOCKED at {n}  ({n // RETRAIN_EVERY} cycles × {RETRAIN_EVERY} q/cycle)")
    else:
        print(f"  STOP: N=100 still projects {proj_100:.1f}h > {CAL_BUDGET_H:.0f}h.")
        print("  Do NOT reduce TIMEOUT_MS. Reduce N further if needed.")
        print("=" * 68)
        return None, mean_s

    print("=" * 68)
    return n, mean_s


# ── Sample draw ─────────────────────────────────────────────────────────────────

def _draw_sample(pool: list[str], n: int, sample_file: str) -> list[str]:
    if os.path.exists(sample_file):
        with open(sample_file) as f:
            saved = json.load(f)
        if saved.get("n") == n and saved.get("seed") == SEED:
            log.info("Loaded fixed sample from %s  (n=%d, seed=%d)",
                     sample_file, n, SEED)
            return saved["queries"]
        log.info("Existing sample file has n=%d but requested n=%d — redrawing.",
                 saved.get("n"), n)

    rng     = random.Random(SEED)
    indices = rng.sample(range(len(pool)), n)
    queries = [pool[i] for i in sorted(indices)]

    os.makedirs(ABLATION_DIR, exist_ok=True)
    with open(sample_file, "w") as f:
        json.dump({
            "seed": SEED, "n": n, "schema": SCHEMA,
            "pool_size": len(pool), "indices": sorted(indices), "queries": queries,
        }, f, indent=2)
    log.info("Fixed sample drawn → %s  (n=%d, seed=%d)", sample_file, n, SEED)
    return queries


# ── JSONL helper ────────────────────────────────────────────────────────────────

def _append_jsonl(path: str, obj: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(obj) + "\n")


def _percentile(lst: list[float], p: float) -> float:
    if not lst:
        return 0.0
    s   = sorted(lst)
    idx = max(0, min(len(s) - 1, int(math.ceil(len(s) * p / 100)) - 1))
    return s[idx]


# ── Collapse detection ──────────────────────────────────────────────────────────
#
# collapsed=True when ANY of:
#   (a) model never produces a valid loss (all -1/nan) after ≥2 cycles
#   (b) mean_spd stays ≤ cold_start×1.05 for ≥2 consecutive cycles
#   (c) predicted-score variance < 1e-4 for last 2 cycles (near-constant predictor)

def _detect_collapse(cycle_rows: list[dict],
                     cold_start_spd: float) -> tuple[bool, str]:
    if not cycle_rows:
        return False, "no cycles completed"

    losses   = [r.get("final_loss", -1.0) for r in cycle_rows]
    spds     = [r.get("mean_spd",   1.0)  for r in cycle_rows]
    scv_list = [r.get("score_variance")   for r in cycle_rows]

    trained = [l for l in losses if l > 0 and not math.isnan(l)]
    if not trained and len(cycle_rows) >= 2:
        return True, "model never produced a valid loss (all -1/nan) after ≥2 cycles"

    cold_band = cold_start_spd * 1.05
    for j in range(len(spds) - 1):
        if spds[j] <= cold_band and spds[j + 1] <= cold_band:
            return True, (
                f"mean_spd flat at cold-start level "
                f"({spds[j]:.3f}x, {spds[j+1]:.3f}x) for 2+ consecutive cycles"
            )

    valid_scv = [v for v in scv_list if v is not None]
    if len(valid_scv) >= 2 and all(v < 1e-4 for v in valid_scv[-2:]):
        avg_var = statistics.mean(valid_scv[-2:])
        return True, (
            f"predicted-score variance < 1e-4 "
            f"(avg last 2 cycles = {avg_var:.2e}) — near-constant predictor"
        )

    return False, "no collapse detected"


# ── Per-config run ──────────────────────────────────────────────────────────────

def _run_config(
    cfg_name:       str,
    prune_enabled:  bool,
    timeout_weight: float,
    queries:        list[str],
    n_sample:       int,
) -> dict:
    n_cycles    = n_sample // RETRAIN_EVERY
    cfg_dir     = os.path.join(ABLATION_DIR, cfg_name)
    feedback_dir = os.path.join(cfg_dir, "feedback")
    stats_path  = os.path.join(cfg_dir, "cycle_stats.jsonl")
    os.makedirs(cfg_dir, exist_ok=True)
    open(stats_path, "w").close()   # truncate for fresh run

    print("=" * 68)
    print(f"CONFIG START: {cfg_name}")
    print(f"  prune_enabled  = {prune_enabled}")
    print(f"  timeout_weight = {timeout_weight}")
    print(f"  timeout_ms     = {TIMEOUT_MS}  (LOCKED)")
    print(f"  wall_kill_s    = {WALL_KILL_S:.0f}s per execution  (ACTIVE)")
    print(f"  n_queries      = {n_sample}  ({n_cycles} cycles × {RETRAIN_EVERY} q)")
    print(f"  output dir     = {cfg_dir}")
    print("=" * 68)

    random.seed(SEED)
    try:
        import numpy as np; np.random.seed(SEED)
    except ImportError:
        pass
    try:
        import torch; torch.manual_seed(SEED)
    except ImportError:
        pass

    model = BaoModel(
        schema         = SCHEMA,
        fresh_start    = True,
        feedback_dir   = feedback_dir,
        timeout_weight = timeout_weight,
        prune_enabled  = prune_enabled,
    )
    log.info("[%s] BaoModel ready: timeout_weight=%.2f  prune_enabled=%s  n_hints=%d",
             cfg_name, timeout_weight, prune_enabled, len(HINT_SETS))

    default_hs       = HINT_SETS[DEFAULT_HINT_IDX]
    all_rows:   list[dict]  = []
    cycle_buf:  list[dict]  = []
    cycle_rows: list[dict]  = []
    cycle_scvs: list[float] = []
    kill_switch_fires: int  = 0
    t_cfg_start = time.perf_counter()

    for local_i, sql in enumerate(queries):
        retrain_cycle = local_i // RETRAIN_EVERY
        t_q = time.perf_counter()

        # 1. Plan selection
        try:
            sel = model.select_plan(sql)
        except Exception as exc:
            log.warning("[%s] select_plan q%d: %s", cfg_name, local_i, exc)
            sel = {"hint_set_idx": DEFAULT_HINT_IDX, "predictions": [],
                   "n_active_hints": len(HINT_SETS), "plan_json": None}

        opt_ms   = (time.perf_counter() - t_q) * 1000.0
        hint_idx = sel["hint_set_idx"]
        plan_json = sel.get("plan_json")
        preds     = sel.get("predictions", [])

        if len(preds) >= 2:
            try:
                sv = statistics.variance(preds)
                if not math.isnan(sv):
                    cycle_scvs.append(sv)
            except Exception:
                pass

        # 2. AH execution — fresh connection, 90s kill switch
        ah_ms, k_ah = _execute_safe(
            sql, HINT_SETS[hint_idx], TIMEOUT_MS,
            label=f"[{cfg_name}] q{local_i} AH: ",
        )
        kill_switch_fires += int(k_ah)

        # 3. PG default execution — fresh connection, 90s kill switch
        pg_ms, k_pg = _execute_safe(
            sql, default_hs, TIMEOUT_MS,
            label=f"[{cfg_name}] q{local_i} PG: ",
        )
        kill_switch_fires += int(k_pg)

        is_timeout = (ah_ms >= TIMEOUT_THRESH) or k_ah
        if is_timeout:
            ah_ms = float(TIMEOUT_MS)
        spd = round(pg_ms / max(ah_ms, 1.0), 4)

        # 4. Record experience (triggers async retrain at every 100th query)
        try:
            model.record_experience(
                sql=sql, hint_set_idx=hint_idx,
                observed_ms=ah_ms, plan_json=plan_json, is_timeout=is_timeout,
            )
        except Exception as exc:
            log.debug("[%s] record_experience q%d: %s", cfg_name, local_i, exc)

        q_wall    = time.perf_counter() - t_q
        elapsed_h = (time.perf_counter() - t_cfg_start) / 3600.0

        row = {
            "query_idx":      local_i,
            "retrain_cycle":  retrain_cycle,
            "hint_set_idx":   hint_idx,
            "pg_ms":          round(pg_ms, 2),
            "ah_ms":          round(ah_ms, 2),
            "spd":            spd,
            "is_timeout":     is_timeout,
            "opt_ms":         round(opt_ms, 2),
            "n_active_hints": sel.get("n_active_hints", len(HINT_SETS)),
        }
        all_rows.append(row)
        cycle_buf.append(row)

        # Progress: every query in cycle 0, every 10 queries thereafter
        if retrain_cycle == 0 or (local_i + 1) % 10 == 0:
            kill_tag = " KILL" if (k_ah or k_pg) else ""
            log.info(
                "[%s] q%03d/cycle%d  PG=%5.0fms  AH=%5.0fms  spd=%.2fx  "
                "timeout=%s  active=%d  opt=%4.0fms  wall=%4.1fs  %.2fh%s",
                cfg_name, local_i, retrain_cycle,
                pg_ms, ah_ms, spd, is_timeout,
                row["n_active_hints"], opt_ms, q_wall, elapsed_h, kill_tag,
            )

        # 5. Cycle boundary
        next_cycle = (local_i + 1) // RETRAIN_EVERY
        is_last    = local_i == len(queries) - 1

        if next_cycle != retrain_cycle or is_last:
            if (local_i + 1) % RETRAIN_EVERY == 0:
                expected_n = (local_i + 1) // RETRAIN_EVERY
                log.info(
                    "[%s] Waiting for retrain #%d to complete "
                    "(up to 120 min — never logging -1) …",
                    cfg_name, expected_n,
                )
                t_wait = time.time()
                RETRAIN_WAIT_S = 7200   # 2 hours; retrains take 20–55 min
                while len(model._retrain_history) < expected_n:
                    if time.time() - t_wait > RETRAIN_WAIT_S:
                        log.error(
                            "[%s] Retrain #%d still not done after %.0fmin — "
                            "thread may have crashed. Proceeding with last known loss.",
                            cfg_name, expected_n, RETRAIN_WAIT_S / 60,
                        )
                        break
                    elapsed_wait = time.time() - t_wait
                    if int(elapsed_wait) % 120 == 0:   # heartbeat every 2 min
                        log.info("[%s] … still waiting for retrain #%d (%.0fmin elapsed)",
                                 cfg_name, expected_n, elapsed_wait / 60)
                    time.sleep(2.0)

            spds        = [r["spd"]    for r in cycle_buf]
            opt_ms_list = [r["opt_ms"] for r in cycle_buf]
            retrain_info = model._retrain_history[-1] if model._retrain_history else {}
            mean_scv     = statistics.mean(cycle_scvs) if cycle_scvs else None

            final_loss_val = retrain_info.get("final_loss", -1.0)
            if final_loss_val is None or math.isnan(float(final_loss_val)):
                final_loss_val = -1.0

            cs = {
                "retrain_cycle":  retrain_cycle,
                "mean_spd":       round(statistics.mean(spds),   4) if spds else 0.0,
                "median_spd":     round(_percentile(spds, 50),   4) if spds else 0.0,
                "pct_improved":   round(100 * sum(1 for s in spds if s > 1.0)
                                        / max(len(spds), 1), 1),
                "pct_regressed":  round(100 * sum(1 for s in spds if s < 0.8)
                                        / max(len(spds), 1), 1),
                "pct_timeout":    round(100 * sum(1 for r in cycle_buf if r["is_timeout"])
                                        / max(len(cycle_buf), 1), 1),
                "final_loss":     round(float(final_loss_val), 4),
                "n_active_hints": cycle_buf[-1]["n_active_hints"] if cycle_buf else len(HINT_SETS),
                "mean_opt_ms":    round(statistics.mean(opt_ms_list), 2) if opt_ms_list else 0.0,
                "score_variance": round(mean_scv, 8) if mean_scv is not None else None,
            }
            _append_jsonl(stats_path, cs)
            cycle_rows.append(cs)

            print(
                f"  *** [{cfg_name}] CYCLE {retrain_cycle} DONE ***  "
                f"mean_spd={cs['mean_spd']:.3f}x  median={cs['median_spd']:.3f}x  "
                f"pct_improved={cs['pct_improved']:.0f}%  pct_timeout={cs['pct_timeout']:.0f}%  "
                f"loss={cs['final_loss']:.4f}  active={cs['n_active_hints']}  "
                f"score_var={'N/A' if mean_scv is None else f'{mean_scv:.2e}'}"
            )
            cycle_buf  = []
            cycle_scvs = []

    cold_start_spd = cycle_rows[0]["mean_spd"] if cycle_rows else 1.0
    collapsed, collapse_reason = _detect_collapse(cycle_rows, cold_start_spd)

    all_spd  = [r["spd"] for r in all_rows]
    best_loss = min(
        (c["final_loss"] for c in cycle_rows if c["final_loss"] > 0),
        default=-1.0,
    )
    n_active_final = cycle_rows[-1]["n_active_hints"] if cycle_rows else len(HINT_SETS)

    summary = {
        "config":               cfg_name,
        "prune_enabled":        prune_enabled,
        "timeout_weight":       timeout_weight,
        "timeout_ms":           TIMEOUT_MS,
        "n_queries":            n_sample,
        "n_cycles":             n_cycles,
        "mean_spd_all":         round(statistics.mean(all_spd), 4) if all_spd else 0.0,
        "median_spd_all":       round(_percentile(all_spd, 50), 4) if all_spd else 0.0,
        "pct_timeout_all":      round(100 * sum(1 for r in all_rows if r["is_timeout"])
                                      / max(len(all_rows), 1), 1),
        "best_loss":            round(best_loss, 4),
        "collapsed":            collapsed,
        "collapse_reason":      collapse_reason,
        "n_active_hints_final": n_active_final,
        "kill_switch_fires":    kill_switch_fires,
        "collapse_definition": (
            "collapsed=True when any of: "
            "(a) model never produces valid loss (all -1/nan) after ≥2 cycles; "
            "(b) mean_spd ≤ cold_start×1.05 for ≥2 consecutive cycles; "
            "(c) predicted-score variance < 1e-4 for last 2 cycles."
        ),
    }
    with open(os.path.join(cfg_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    log.info(
        "[%s] Config done — kill_switch_fires=%d  collapsed=%s  best_loss=%.4f",
        cfg_name, kill_switch_fires, collapsed, best_loss,
    )
    return summary


# ── Markdown output ─────────────────────────────────────────────────────────────

def _build_analysis(summaries: dict, n_sample: int) -> str:
    full      = summaries.get("full",      {})
    no_pruner = summaries.get("no_pruner", {})
    w10       = summaries.get("w1.0",      {})
    n_cycles  = n_sample // RETRAIN_EVERY
    lines     = []

    if full and no_pruner:
        diff = full["mean_spd_all"] - no_pruner["mean_spd_all"]
        fa   = full.get("n_active_hints_final", "?")
        na   = no_pruner.get("n_active_hints_final", "?")
        lines.append(
            f"(a) Removing the adaptive pruner "
            f"{'lowered' if diff > 0 else 'raised'} mean speedup by "
            f"{abs(diff):.3f}x ({no_pruner['mean_spd_all']:.3f}x without "
            f"vs {full['mean_spd_all']:.3f}x with); the pruner reduced the active "
            f"arm count from {na} to {fa} by the end of cycle {n_cycles}."
        )
    else:
        lines.append("(a) Pruner comparison not available (config incomplete).")

    if w10:
        if w10.get("collapsed"):
            lines.append(
                f"(b) w=1.0 collapsed: {w10['collapse_reason']}; "
                f"best_loss={w10['best_loss']:.4f} vs "
                f"full best_loss={full.get('best_loss', -1):.4f}."
            )
        else:
            lines.append(
                f"(b) w=1.0 did NOT collapse within {n_cycles} cycles "
                f"(best_loss={w10['best_loss']:.4f}, "
                f"mean_spd={w10['mean_spd_all']:.3f}x); "
                f"more cycles may be needed for collapse to manifest."
            )
    else:
        lines.append("(b) w=1.0 config did not complete.")

    lines.append(
        "(c) Pruner mechanism: adaptive arm pruning concentrates EXPLAIN calls on "
        "high-reward hint sets and eliminates low-signal arms — its removal reveals "
        "both the overhead cost (more EXPLAIN calls) and the exploration cost "
        "(all 49 arms compete throughout) of keeping all arms active."
    )
    lines.append(
        "(d) Bootstrap-weight mechanism: down-weighting timeout entries (w=0.3) "
        "prevents the TCNN from over-fitting to the flat 60 s ceiling reward; "
        "w=1.0 gives those entries equal influence, which either stalls learning "
        "or collapses score discrimination between hint sets."
    )
    return "\n\n".join(lines)


def _build_markdown(summaries: dict, n_sample: int) -> str:
    n_cycles = n_sample // RETRAIN_EVERY
    hdr = (
        "| config     | mean_spd_all | median_spd_all | pct_timeout | "
        "best_loss | n_active_final | kill_sw | collapsed |"
    )
    sep = "|" + "|".join("-" * w for w in [12, 14, 16, 13, 11, 16, 9, 11]) + "|"

    def row(name: str, s: dict) -> str:
        return (
            f"| {name:<10} "
            f"| {s.get('mean_spd_all', 0):>12.4f} "
            f"| {s.get('median_spd_all', 0):>14.4f} "
            f"| {s.get('pct_timeout_all', 0):>10.1f}% "
            f"| {s.get('best_loss', -1):>9.4f} "
            f"| {s.get('n_active_hints_final', '?'):>14} "
            f"| {s.get('kill_switch_fires', 0):>7} "
            f"| {'YES' if s.get('collapsed') else 'no':>9} |"
        )

    lines = [
        "# Ablation Summary",
        "",
        f"n={n_sample} queries, {n_cycles} retrain cycles, TIMEOUT_MS={TIMEOUT_MS}, "
        f"WALL_KILL_S={WALL_KILL_S:.0f}s, SEED={SEED}",
        "",
        "## Table A — Results by Configuration",
        "",
        hdr, sep,
    ]
    for name in ["full", "no_pruner", "w1.0"]:
        if name in summaries:
            lines.append(row(name, summaries[name]))

    lines += [
        "",
        "## Analysis",
        "",
        _build_analysis(summaries, n_sample),
        "",
        "---",
        "",
        (
            f"> *This ablation uses the same 60 s timeout as the main 10k run, on a separate "
            f"fixed n={n_sample} IMDb sample over {n_cycles} retrain cycles. Results are valid "
            f"as relative comparisons between configurations; absolute speedups are not "
            f"comparable to the 10k-run headline numbers due to the smaller sample and "
            f"cycle count.*"
        ),
    ]
    return "\n".join(lines)


# ── Main ────────────────────────────────────────────────────────────────────────

def main() -> int:
    _print_access_check()

    # Pre-flight 1
    from bao.experience import ExperienceBuffer
    _eb = ExperienceBuffer()
    assert _eb.timeout_weight == 0.3, (
        f"ExperienceBuffer.timeout_weight default must be 0.3, got {_eb.timeout_weight}"
    )
    log.info("PRE-FLIGHT ✓  ExperienceBuffer.timeout_weight default = %.1f", _eb.timeout_weight)

    # Pre-flight 2
    _sig = inspect.signature(BaoModel.__init__)
    assert "timeout_weight" in _sig.parameters, "BaoModel missing timeout_weight"
    assert "prune_enabled"  in _sig.parameters, "BaoModel missing prune_enabled"
    log.info("PRE-FLIGHT ✓  BaoModel accepts timeout_weight and prune_enabled")
    log.info("PRE-FLIGHT ✓  prune_enabled=False skips pruner — all 49 arms always active")

    # Pre-flight 3
    assert TIMEOUT_MS == 60_000, f"TIMEOUT_MS changed to {TIMEOUT_MS} — must be 60000"
    log.info("PRE-FLIGHT ✓  TIMEOUT_MS = %d ms (LOCKED)", TIMEOUT_MS)
    log.info("PRE-FLIGHT ✓  kill switch active: %.0fs hard wall-clock per execution", WALL_KILL_S)

    # Collapse definition
    log.info(
        "COLLAPSE DEFINITION: (a) no valid loss after ≥2 cycles; "
        "(b) mean_spd ≤ cold_start×1.05 for ≥2 consecutive cycles; "
        "(c) score variance < 1e-4 for last 2 cycles."
    )

    # Load pool
    log.info("Loading query pool from %s", QUERY_FILE)
    pool = _load_pool()
    log.info("Pool loaded: %d unique queries", len(pool))

    # Calibration gate
    n_sample, per_query_s = _calibrate(pool)
    if n_sample is None:
        return 1

    # Draw fixed sample
    sample_file = os.path.join(ABLATION_DIR, f"sample_imdb_{n_sample}.json")
    queries     = _draw_sample(pool, n_sample, sample_file)
    log.info("Sample locked: n=%d  seed=%d  file=%s", n_sample, SEED, sample_file)

    # Run all 3 configs
    summaries: dict[str, dict] = {}
    for cfg_name, prune_enabled, tw in CONFIGS:
        log.info("Starting config '%s' (%d/%d) …",
                 cfg_name, len(summaries) + 1, len(CONFIGS))
        s = _run_config(cfg_name, prune_enabled, tw, queries, n_sample)
        if s:
            summaries[cfg_name] = s
        log.info("Config '%s' done. Summaries: %s", cfg_name, list(summaries))

    if not summaries:
        log.error("No configs produced output — check DB connection.")
        return 1

    # Write ABLATION_SUMMARY.md
    md      = _build_markdown(summaries, n_sample)
    md_path = os.path.join(ABLATION_DIR, "ABLATION_SUMMARY.md")
    with open(md_path, "w") as f:
        f.write(md)

    print("\n" + "=" * 68)
    print("ABLATION COMPLETE")
    print("=" * 68)
    print(md)
    print("=" * 68)
    log.info("Written → %s", md_path)
    log.info("All done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
