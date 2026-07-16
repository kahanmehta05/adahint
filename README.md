# AdaHint: Practical Learned Query Optimization on Commodity Hardware

AdaHint is a Python middleware for PostgreSQL that selects per-query GUC hint
configurations using a Tree Convolutional Neural Network (TCNN) trained online
with Thompson sampling. It requires no GPU, no compiled extension, and no
database source modifications — a standard `psycopg2` connection is all that
is needed.

This repository contains the source code and experiment scripts for the paper
**"AdaHint: Practical Learned Query Optimization on Commodity Hardware"**
(anonymous submission, SIGMOD 2027).

---

## Repository layout

```
adahint/
├── bao/                        # Core AdaHint library
│   ├── bao_model.py            # BaoModel: plan selection + Thompson-sampling training loop
│   ├── tcnn.py                 # BaoNet TCNN architecture (3 tree-conv layers + MLP)
│   ├── vectorizer.py           # JSON plan → binarized feature tree
│   ├── hint_sets.py            # 49 GUC hint configurations (48 Bao + 1 anchor arm)
│   ├── hint_pruner.py          # Adaptive sliding-window prune/wake schedule
│   └── experience.py           # Timeout-downweighted FIFO experience buffer
│
├── core/
│   ├── config.py               # DB connection config and shared constants
│   └── db.py                   # psycopg2 connection helpers + GUC SET/RESET helpers
│
├── main_scripts/               # End-to-end pipeline (run in numbered order)
│   ├── 1_generate_queries.py           # TPC-H query pool generation (via SynQL)
│   ├── 1_generate_imdbqueries.py       # IMDb query pool generation
│   ├── 1_generate_compleximdbqueries.py
│   ├── 2_execute_queries.py            # Execute TPC-H queries, record runtimes
│   ├── 2_execute_imdbqueries.py        # Execute IMDb queries
│   ├── 2_extract_plans_only.py         # Collect EXPLAIN plans without execution
│   ├── 3_extract_features.py           # Featurize plan JSONs → CSV dataset
│   ├── 4_build_dataset.py              # Merge features + runtimes into final dataset
│   ├── 5_train_final_defense.py        # Train baseline QET models (XGBoost / RF)
│   ├── 6_run_bao_1k.py                 # Bao-style bandit run (1 k queries, no pruner)
│   ├── 7_run_adahint_2k.py             # AdaHint run (2 k queries)
│   ├── 8_run_adahint_10k.py            # AdaHint full run (5 k × 2 workloads, 50 cycles)
│   ├── config.py                       # Shared DB / path constants for scripts
│   ├── data_audit.py                   # Dataset integrity checks
│   ├── normalize_imdb_queries.py       # Strip schema-prefix aliases from IMDb SQL
│   ├── recover_tpch_plans.py           # Re-fetch missing TPC-H EXPLAIN plans
│   └── clean_merge_tpch.py             # Deduplicate / merge TPC-H CSV shards
│
├── ablation/
│   ├── run_ablation.py                 # Pruner ablation (Table 6 in the paper)
│   └── sample_imdb_150.json            # Fixed 150-query IMDb sample used in ablation
│
├── oracle_batch/
│   ├── run_oracle_n100.py              # Oracle / random baseline on 100 IMDb queries
│   ├── sample_imdb_300.json            # 300-query pool for the oracle experiment
│   ├── per_query_metrics.jsonl         # Per-query oracle results (Tables 9–10)
│   ├── all_arms_runtimes.jsonl         # Raw runtime for every (query, arm) pair
│   └── all_arms_predictions.jsonl      # TCNN predictions for every (query, arm) pair
│
├── wsweep/
│   └── run_wsweep.py                   # Timeout-weight sensitivity sweep (Table 7)
│
├── requirements.txt
└── env.example                         # Template for .env (copy and fill in DB creds)
```

---

## Key mechanisms

### 1. Adaptive hint pruner (`bao/hint_pruner.py`)

Every 100 queries, configurations absent from a FIFO window of the last 200
selections are retired to a dormant set (subject to a floor of 10 active arms).
Every 200 queries, up to 5 dormant arms are reactivated to detect workload
shifts. The anchor arm (PostgreSQL's all-enabled default, index 48) is never
pruned, guaranteeing worst-case parity with vanilla PostgreSQL.

At steady state this reduces per-query `EXPLAIN` calls by ~35 % on IMDb.

### 2. Timeout-downweighted experience replay (`bao/experience.py`)

Entries flagged as ceiling-valued (query hit the per-query budget) receive
sampling weight `w = 0.30` rather than 1.0 during replay buffer resampling.
This limits the influence of uninformative saturated gradients while retaining
the penalty signal that those hint configurations caused long runtimes.

### 3. MC-Dropout Thompson sampling (`bao/bao_model.py`, `bao/tcnn.py`)

Dropout (`p = 0.1`) is left active at inference time. Each forward pass samples
a different mask, so a single BaoNet produces varied predictions for the same
plan. The arm with the lowest sampled predicted runtime is selected. This
recovers Thompson sampling without training an ensemble of `k_ens` networks,
cutting training cost to roughly `1/k_ens`.

---

## Quick start

### Prerequisites

- Python 3.11+
- PostgreSQL 14 with `imdb` and `mytpch` databases loaded
- No GPU required

### Installation

```bash
git clone https://github.com/anonymous/adahint.git
cd adahint
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp env.example .env   # edit DB credentials
```

### Running the full AdaHint experiment

```bash
# Step 1 — generate query pool (TPC-H)
python main_scripts/1_generate_queries.py

# Step 2 — execute queries and collect runtimes
python main_scripts/2_execute_queries.py

# Steps 3–4 — featurize and build dataset (for QET baseline)
python main_scripts/3_extract_features.py
python main_scripts/4_build_dataset.py

# Step 5 — train baseline QET models (optional)
python main_scripts/5_train_final_defense.py

# Steps 6–8 — run bandit experiments
python main_scripts/6_run_bao_1k.py        # Bao baseline (1 k queries)
python main_scripts/7_run_adahint_2k.py    # AdaHint warm-up (2 k queries)
python main_scripts/8_run_adahint_10k.py   # Full evaluation (5 k × 2 workloads)
```

Repeat steps 1–2 with the IMDb scripts (`1_generate_imdbqueries.py`,
`2_execute_imdbqueries.py`) for the IMDb workload.

### Reproducing the ablation (Table 6)

```bash
python ablation/run_ablation.py
```

The script runs AdaHint with the pruner enabled and disabled on the fixed
150-query IMDb sample in `ablation/sample_imdb_150.json`.

### Reproducing the oracle/random baseline (Tables 9–10)

```bash
python oracle_batch/run_oracle_n100.py
```

All 49 hint configurations are executed for each query in
`oracle_batch/sample_imdb_300.json`. Pre-computed results are in
`oracle_batch/per_query_metrics.jsonl`.

### Reproducing the weight sweep (Table 7)

```bash
python wsweep/run_wsweep.py
```

Retrains the TCNN on a saved 2,000-entry IMDb buffer at
`w ∈ {1.0, 0.5, 0.3, 0.1}` and reports training loss, epoch count,
gradient interventions, and prediction spread.

---

## Hyperparameters

All hyperparameters match the paper exactly:

| Parameter | Value |
|---|---|
| Prune window | 200 selections |
| Prune/wake schedule | every 100 / 200 queries |
| Active-arm floor | 10 |
| Wake batch size | 5 arms |
| Timeout replay weight `w` | 0.30 |
| FIFO buffer capacity | 2,000 entries |
| Retrain frequency | every 100 queries |
| Batch size | 16 |
| Adam lr / ε | 1e-4 / 1e-3 |
| Max epochs per cycle | 100 |
| Early-stopping patience | 10 |
| Dropout `p` | 0.1 |
| TCNN hidden dim | 64 |
| Tree-conv layers | 3 |
| Node feature dim | 23 |
| Per-query budget | 60 s |

---

## Hardware used in the paper

All experiments were run on an M1 MacBook Air (2020), 8 GB RAM, CPU only
(no GPU). PostgreSQL v14 was configured with JIT off and
`max_parallel_workers = 0` to isolate single-core query execution.

---

## Workloads

| Workload | Size | Queries | Cycles | Wall-clock |
|---|---|---|---|---|
| TPC-H (SF 1) | ~1 GB | 5,000 | 50 | ~2.75 days |
| IMDb | ~7.2 GB | 5,000 | 50 | ~8 days |

TPC-H queries were generated with
[SynQL](https://arxiv.org/abs/2604.08021). The IMDb query pool follows the
augmented corpus of Marcus et al. (Bao, SIGMOD 2021).

---

## License

Released for reproducibility purposes under the MIT License.
Camera-ready version will include full author information.
