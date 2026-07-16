"""
oracle_batch/run_oracle_n100.py — Job 1, N=100 (user override).

Calibration gate projected ~26.6h for N=100 (above 18h budget).
User explicitly chose N=100. TIMEOUT_MS=60,000ms NOT changed.

Reuses run_oracle.py helpers. All writes under oracle_batch/ only.
"""

import json, math, os, random, statistics, sys, threading, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import psycopg2, torch

from core.config import DB_CONFIG
from bao.hint_sets import HINT_SETS, DEFAULT_HINT_IDX, apply_hint_set
from bao.vectorizer import vectorize_plan
from bao.tcnn import BaoNet, FEAT_DIM
from bao.bao_model import BaoModel

# ── Constants ───────────────────────────────────────────────────────────────────
N_LOCKED     = 100
SEED         = 20260202
TIMEOUT_MS   = 60_000
WALL_KILL_S  = 90.0
N_MC_PASSES  = 20
SCHEMA       = "imdb"
MODEL_PATH   = str(ROOT / "feedback" / "run_10k" / "bao_model_imdb.pt")
OUT_DIR      = str(ROOT / "oracle_batch")
SAMPLE_300   = os.path.join(OUT_DIR, "sample_imdb_300.json")

RUNTIMES_FILE = os.path.join(OUT_DIR, "all_arms_runtimes.jsonl")
PREDS_FILE    = os.path.join(OUT_DIR, "all_arms_predictions.jsonl")
METRICS_FILE  = os.path.join(OUT_DIR, "per_query_metrics.jsonl")
SUMMARY_FILE  = os.path.join(OUT_DIR, "ORACLE_SUMMARY.md")

N_ARMS = len(HINT_SETS)  # 49

# ── Access check ────────────────────────────────────────────────────────────────
print("=" * 68, flush=True)
print("ACCESS CHECK — oracle_batch/run_oracle_n100.py", flush=True)
print(f"  N_LOCKED     = {N_LOCKED}  (user override; calibration projected ~26.6h)", flush=True)
print(f"  TIMEOUT_MS   = {TIMEOUT_MS} ms  (LOCKED — not changed)", flush=True)
print(f"  WALL_KILL_S  = {WALL_KILL_S:.0f}s per arm", flush=True)
print(f"  MODEL        = {MODEL_PATH}", flush=True)
print(f"  SAMPLE       = {SAMPLE_300}  (first {N_LOCKED} of 300)", flush=True)
print(f"  WRITE DIR    = {OUT_DIR}/  (all writes here)", flush=True)
print(f"  TOTAL ARMS   = {N_LOCKED} × {N_ARMS} = {N_LOCKED * N_ARMS}", flush=True)
print("  Confirm: all writes under oracle_batch/ ✓", flush=True)
print("=" * 68, flush=True)

# ── Load sample ─────────────────────────────────────────────────────────────────
with open(SAMPLE_300) as f:
    saved = json.load(f)
queries = saved["queries"][:N_LOCKED]
print(f"Loaded {N_LOCKED} queries from {SAMPLE_300}  (seed={saved['seed']})", flush=True)

# ── Load model ──────────────────────────────────────────────────────────────────
net = BaoNet(in_features=FEAT_DIM)
net.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
print(f"Model loaded: {MODEL_PATH}  (read-only, no save)", flush=True)

model_obj = BaoModel(schema=SCHEMA, fresh_start=False,
                     feedback_dir=str(ROOT / "feedback" / "run_10k"))
print("BaoModel wrapper loaded for _explain_with_hint ✓", flush=True)

# ── DB helpers ──────────────────────────────────────────────────────────────────
def _db_cfg():
    cfg = dict(DB_CONFIG[SCHEMA]); cfg["connect_timeout"] = 10; return cfg

def _execute_raw(conn, sql, hint_set):
    try:
        with conn.cursor() as cur:
            apply_hint_set(cur, hint_set)
            cur.execute(f"SET statement_timeout = {TIMEOUT_MS};")
            t0 = time.perf_counter()
            cur.execute(sql)
            elapsed = (time.perf_counter() - t0) * 1000.0
            for flag in hint_set: cur.execute(f"SET {flag} = on;")
            conn.commit()
            return elapsed
    except psycopg2.errors.QueryCanceled:
        conn.rollback(); return float(TIMEOUT_MS)
    except Exception:
        try: conn.rollback()
        except: pass
        return float(TIMEOUT_MS)

def execute_arm(sql, hint_set, label=""):
    result, conn_h = [float(TIMEOUT_MS)], [None]
    def _w():
        try:
            c = psycopg2.connect(**_db_cfg()); conn_h[0] = c
            c.autocommit = False
            with c.cursor() as cur:
                cur.execute("SET jit = off;")
                cur.execute("SET max_parallel_workers_per_gather = 0;")
            c.commit(); result[0] = _execute_raw(c, sql, hint_set)
        except Exception: pass
        finally:
            try:
                if conn_h[0]: conn_h[0].close()
            except: pass
    t = threading.Thread(target=_w, daemon=True)
    t.start(); t.join(timeout=WALL_KILL_S)
    if t.is_alive():
        print(f"  KILL SWITCH {label}(>{WALL_KILL_S:.0f}s)", flush=True)
        try:
            if conn_h[0]: conn_h[0].close()
        except: pass
        return float(TIMEOUT_MS), True
    return result[0], False

# ── Prediction helpers ──────────────────────────────────────────────────────────
def predict_arm(plan_json):
    if plan_json is None: return None, None, None
    try: nf, li, ri, po = vectorize_plan(plan_json)
    except: return None, None, None
    net.eval()
    with torch.no_grad():
        v = net(nf, li, ri, po).item()
        pred_det = None if math.isnan(v) else v
    net.train()
    mc = []
    with torch.no_grad():
        for _ in range(N_MC_PASSES):
            v = net(nf, li, ri, po).item()
            if not math.isnan(v): mc.append(v)
    mc_mean = statistics.mean(mc) if mc else None
    mc_std  = statistics.stdev(mc) if len(mc) >= 2 else 0.0
    return pred_det, mc_mean, mc_std

# ── Metric helpers ──────────────────────────────────────────────────────────────
def percentile(lst, p):
    if not lst: return 0.0
    s = sorted(lst)
    return s[max(0, min(len(s)-1, int(math.ceil(len(s)*p/100))-1))]

def geomean(lst):
    if not lst: return 0.0
    return math.exp(statistics.mean(math.log(max(v,1e-9)) for v in lst))

def append_jsonl(path, obj):
    with open(path, "a") as f: f.write(json.dumps(obj) + "\n")

# ── Truncate outputs ────────────────────────────────────────────────────────────
for p in [RUNTIMES_FILE, PREDS_FILE, METRICS_FILE]: open(p, "w").close()

# ── Main loop ───────────────────────────────────────────────────────────────────
t_start      = time.perf_counter()
kill_total   = 0
runtimes_by_q = {}
preds_by_q    = {}
all_mc_stds   = []

print(f"\nStarting main loop: {N_LOCKED} queries × {N_ARMS} arms = {N_LOCKED*N_ARMS} executions", flush=True)
print(f"Projected total: ~26.6h  (user override of 18h gate)\n", flush=True)

rng_sample = random.Random(SEED)

for qi, sql in enumerate(queries):
    t_q = time.perf_counter()
    runtimes_by_q[qi] = {}
    preds_by_q[qi]    = {}
    arm_times_q       = []

    for hint_idx in range(N_ARMS):
        is_def = (hint_idx == DEFAULT_HINT_IDX)
        label  = f"q{qi:03d}/a{hint_idx:02d} "

        plan_json = model_obj._explain_with_hint(sql, hint_idx)
        exec_ms, kill = execute_arm(sql, HINT_SETS[hint_idx], label=label)
        kill_total += int(kill)
        timed_out   = (exec_ms >= 59_000) or kill
        if timed_out: exec_ms = float(TIMEOUT_MS)

        runtimes_by_q[qi][hint_idx] = exec_ms
        arm_times_q.append(exec_ms)

        append_jsonl(RUNTIMES_FILE, {
            "query_idx": qi, "hint_idx": hint_idx, "is_default": is_def,
            "exec_ms": round(exec_ms, 2), "timed_out": timed_out,
        })

        pred_det, mc_mean, mc_std = predict_arm(plan_json)
        preds_by_q[qi][hint_idx] = pred_det
        if mc_std is not None: all_mc_stds.append(mc_std)

        append_jsonl(PREDS_FILE, {
            "query_idx": qi, "hint_idx": hint_idx,
            "pred_meandropoutoff": round(pred_det, 6) if pred_det is not None else None,
            "pred_mc_mean": round(mc_mean, 6) if mc_mean is not None else None,
            "pred_mc_std":  round(mc_std,  6) if mc_std  is not None else None,
        })

    # Per-query metrics
    pg_ms     = runtimes_by_q[qi].get(DEFAULT_HINT_IDX, TIMEOUT_MS)
    best_ms   = min(runtimes_by_q[qi].values())
    best_idx  = min(runtimes_by_q[qi], key=runtimes_by_q[qi].get)
    rand_ms   = statistics.mean(arm_times_q)
    rand_sampled = rng_sample.choice(arm_times_q)

    det_valid = {k: v for k, v in preds_by_q[qi].items() if v is not None}
    if det_valid:
        model_idx = min(det_valid, key=det_valid.get)
        model_ms  = runtimes_by_q[qi].get(model_idx, TIMEOUT_MS)
        top3_idxs = sorted(det_valid, key=det_valid.get)[:3]
        top3_ok   = best_idx in top3_idxs
    else:
        model_idx = DEFAULT_HINT_IDX; model_ms = pg_ms
        top3_ok   = False

    top1_ok  = (model_idx == best_idx)
    regret   = model_ms - best_ms

    mrow = {
        "query_idx": qi,
        "pg_ms": round(pg_ms, 2),
        "oracle_ms": round(best_ms, 2), "oracle_hint_idx": best_idx,
        "random_ms": round(rand_ms, 2), "random_ms_sampled": round(rand_sampled, 2),
        "model_pick_idx": model_idx, "model_pick_ms": round(model_ms, 2),
        "top1_correct": top1_ok, "top3_correct": top3_ok,
        "regret_ms": round(regret, 2),
        "spd_model_vs_pg": round(pg_ms / max(model_ms, 1.0), 4),
        "spd_oracle_vs_pg": round(pg_ms / max(best_ms, 1.0), 4),
    }
    append_jsonl(METRICS_FILE, mrow)

    q_wall    = time.perf_counter() - t_q
    elapsed_h = (time.perf_counter() - t_start) / 3600.0
    remain_h  = (N_LOCKED - qi - 1) * q_wall / 3600.0
    n_to      = sum(1 for v in arm_times_q if v >= 59_000)
    print(
        f"  q{qi:03d}/{N_LOCKED}  arms_done=49  wall={q_wall:.0f}s  "
        f"timeouts={n_to}/49  elapsed={elapsed_h:.2f}h  "
        f"proj_finish={elapsed_h+remain_h:.1f}h  kills={kill_total}",
        flush=True,
    )

# ── Summary ─────────────────────────────────────────────────────────────────────
print("\nBuilding summary ...", flush=True)

with open(METRICS_FILE) as f:
    metric_rows = [json.loads(l) for l in f]

pg_vals     = [r["pg_ms"]        for r in metric_rows]
oracle_vals = [r["oracle_ms"]    for r in metric_rows]
random_vals = [r["random_ms"]    for r in metric_rows]
model_vals  = [r["model_pick_ms"] for r in metric_rows]
regret_vals = [r["regret_ms"]    for r in metric_rows]

def spd_vs_pg(arm_vals):
    return [p/max(a,1.0) for p,a in zip(pg_vals,arm_vals)]

rand_spd   = spd_vs_pg(random_vals)
model_spd  = spd_vs_pg(model_vals)
oracle_spd = spd_vs_pg(oracle_vals)
pct_to     = lambda vals: 100*sum(1 for v in vals if v>=59000)/max(len(vals),1)

n = len(metric_rows)
top1_acc = 100*sum(1 for r in metric_rows if r["top1_correct"])/n
top3_acc = 100*sum(1 for r in metric_rows if r["top3_correct"])/n
mean_mc_std = statistics.mean(all_mc_stds) if all_mc_stds else 0.0

# MC disagree: per query, does MC argmin ≠ det argmin?
mc_disagree = 0
with open(PREDS_FILE) as f:
    lbq = {}
    for line in f:
        r = json.loads(line); qi = r["query_idx"]
        if qi not in lbq: lbq[qi] = []
        lbq[qi].append(r)
for qi, rows in lbq.items():
    dm = {r["hint_idx"]: r["pred_meandropoutoff"] for r in rows if r["pred_meandropoutoff"] is not None}
    mm = {r["hint_idx"]: r["pred_mc_mean"]         for r in rows if r["pred_mc_mean"]         is not None}
    if dm and mm and min(dm,key=dm.get) != min(mm,key=mm.get):
        mc_disagree += 1

mc_dis_pct = 100*mc_disagree/max(n,1)

model_gain  = statistics.mean(model_spd) - statistics.mean(rand_spd)
oracle_ceil = statistics.mean(oracle_spd) - statistics.mean(rand_spd)
frac_recov  = model_gain / max(oracle_ceil, 1e-9) * 100

total_h = (time.perf_counter() - t_start) / 3600.0

lines = [
    f"# Oracle Batch Summary",
    f"",
    f"n={N_LOCKED} IMDb queries, 60s cap, all 49 arms executed offline.",
    f"Model: feedback/run_10k/bao_model_imdb.pt (10k-run trained checkpoint).",
    f"TIMEOUT_MS={TIMEOUT_MS}ms LOCKED | WALL_KILL_S={WALL_KILL_S:.0f}s | SEED={SEED}",
    f"Kill switch fires: {kill_total}  |  Total wall time: {total_h:.2f}h",
    f"Note: calibration projected ~26.6h for N=100; user override of 18h gate.",
    f"",
    f"## Table C — Baseline Ladder (n={N_LOCKED}, IMDb, 60s cap, all-49-executed)",
    f"",
    f"| baseline | geomean_spd_vs_pg | median_spd_vs_pg | mean_spd_vs_pg | pct_timeout |",
    f"|----------|-------------------|------------------|----------------|-------------|",
]
for label, spd, vals in [
    ("random",  rand_spd,   random_vals),
    ("model",   model_spd,  model_vals),
    ("oracle",  oracle_spd, oracle_vals),
]:
    lines.append(
        f"| {label:<8} | {geomean(spd):>17.4f} | {percentile(spd,50):>16.4f} "
        f"| {statistics.mean(spd) if spd else 0:>14.4f} | {pct_to(vals):>10.1f}% |"
    )

lines += [
    f"",
    f"## Table D — Ranking Quality (n={N_LOCKED}, IMDb, 60s cap)",
    f"",
    f"| metric           | value |",
    f"|------------------|-------|",
    f"| top1_accuracy    | {top1_acc:.1f}% |",
    f"| top3_accuracy    | {top3_acc:.1f}% |",
    f"| mean_regret_ms   | {statistics.mean(regret_vals):.0f} ms |",
    f"| median_regret_ms | {percentile(regret_vals,50):.0f} ms |",
    f"",
    f"## Table E — Exploration Noise (n={N_LOCKED}, 20 MC passes per arm)",
    f"",
    f"| metric                       | value |",
    f"|------------------------------|-------|",
    f"| mean pred_mc_std (per arm)   | {mean_mc_std:.4f} |",
    f"| MC pick ≠ det pick (query %) | {mc_dis_pct:.1f}% |",
    f"",
    f"## Analysis",
    f"",
    f"(a) The oracle ceiling is {statistics.mean(oracle_spd):.3f}× mean speedup vs PG; "
    f"the model recovers {statistics.mean(model_spd):.3f}× ({frac_recov:.0f}% of the "
    f"random→oracle gap), while random selection achieves {statistics.mean(rand_spd):.3f}×.",
    f"",
    f"(b) Top-1 accuracy is {top1_acc:.1f}% and top-3 accuracy is {top3_acc:.1f}%; "
    + ("the model ranks arms meaningfully above chance (random = 1/49 = 2.0%)."
       if top1_acc > 5 else
       "top-1 accuracy is low — the model's arm ranking is weak on this sample."),
    f"",
    f"(c) Mean regret is {statistics.mean(regret_vals):.0f} ms; "
    f"median regret is {percentile(regret_vals,50):.0f} ms — "
    + ("model picks near-oracle in typical cases; regret is driven by a few hard queries."
       if percentile(regret_vals,50) < 5000 else
       "non-trivial regret, implying the model often selects sub-optimal arms."),
    f"",
    f"(d) MC prediction std is {mean_mc_std:.4f} per arm; MC and deterministic picks "
    f"disagree on {mc_dis_pct:.1f}% of queries — "
    + ("low exploration noise, Thompson sampling adds little stochasticity beyond the deterministic model."
       if mc_dis_pct < 20 else
       "moderate noise, confirming MC dropout provides meaningful uncertainty for Thompson sampling."),
    f"",
    f"---",
    f"",
    f"> *Oracle/random/regret figures are from a separate fixed n={N_LOCKED} IMDb sample "
    f"with all 49 arms executed offline; NOT directly comparable to the 10k-run speedups "
    f"(which used the pruner and executed only the selected arm). They characterize headroom "
    f"and ranking quality, not deployed performance.*",
]
md = "\n".join(lines)
with open(SUMMARY_FILE, "w") as f: f.write(md)

print(f"\n{'='*68}", flush=True)
print(f"ORACLE BATCH COMPLETE — N={N_LOCKED}", flush=True)
print(f"  {N_LOCKED}×49 = {N_LOCKED*49} arm executions", flush=True)
print(f"  Kill switch fires : {kill_total}", flush=True)
print(f"  Total wall time   : {total_h:.2f}h", flush=True)
print(f"{'='*68}", flush=True)
print(md, flush=True)
print(f"{'='*68}", flush=True)
print(f"Written: {RUNTIMES_FILE}", flush=True)
print(f"Written: {PREDS_FILE}", flush=True)
print(f"Written: {METRICS_FILE}", flush=True)
print(f"Written: {SUMMARY_FILE}", flush=True)
