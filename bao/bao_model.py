"""
bao/bao_model.py — Main BaoModel: plan selection + Thompson sampling training loop.

High-level flow for each incoming query (Section 2 of Bao paper):
  1. Generate one EXPLAIN plan per hint set (parallel, via ThreadPoolExecutor).
  2. Vectorize each plan tree.
  3. Thompson sampling: evaluate all plans with the current TCNN; pick argmin.
  4. After execution the caller records the actual runtime via record_experience().
  5. Every `retrain_every` queries, retrain BaoNet on a bootstrap of the experience buffer.
"""

import logging
import math
import os
import random
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from core.config  import DB_CONFIG, ENUM_MAX_WORKERS, log
from core.db      import get_conn, reset_flags

from bao.hint_sets   import HINT_SETS, DEFAULT_HINT_IDX, apply_hint_set, describe_hint_set
from bao.vectorizer  import vectorize_plan
from bao.tcnn        import BaoNet, FEAT_DIM
from bao.experience  import ExperienceBuffer
from bao.hint_pruner import HintPruner

# ------------------------------------------------------------------
# Training hyper-parameters (Section 6.1 of Bao paper)
# ------------------------------------------------------------------
_LR               = 1e-4   # learning rate for Adam
_ADAM_EPS         = 1e-3   # larger eps prevents step-size explosion when v_t → 0
_MAX_EPOCHS       = 100
_BATCH_SIZE       = 16      # samples per mini-batch (true mean-loss batch)
_ES_PATIENCE      = 10      # epochs with no improvement → early stop
_ES_DELTA         = 1e-4    # absolute improvement threshold (avoids false stop at loss≈0)
_EXPLAIN_TIMEOUT  = 5_000   # ms per EXPLAIN call


class BaoModel:
    """
    Bao query optimizer for a single schema.

    Thread-safe: a Lock guards model reads/writes.  Plan generation and
    model inference run in the caller's thread; retraining is dispatched
    to a daemon background thread to avoid blocking the request handler.
    """

    def __init__(
        self,
        schema:          str   = "tpch",
        retrain_every:   int   = 100,
        max_experience:  int   = 2000,
        device:          str   = "cpu",
        feedback_dir:    str   = "feedback",
        fresh_start:     bool  = False,
        timeout_weight:  float = 0.3,
        prune_enabled:   bool  = True,
    ) -> None:
        self.schema          = schema
        self.retrain_every   = retrain_every
        self.device          = torch.device(device)
        self._prune_enabled  = prune_enabled

        os.makedirs(feedback_dir, exist_ok=True)
        exp_path         = f"{feedback_dir}/bao_experience_{schema}.json"
        self._model_path = f"{feedback_dir}/bao_model_{schema}.pt"

        self.experience      = ExperienceBuffer(
            max_size=max_experience, path=exp_path, timeout_weight=timeout_weight,
        )
        self.model           = BaoNet(in_features=FEAT_DIM).to(self.device)
        self._trained        = False
        self._lock           = threading.Lock()
        self._q_count        = 0
        self.pruner          = HintPruner(n_hints=len(HINT_SETS))
        self._retrain_history: list[dict] = []   # [{epochs, final_loss, n_samples, timestamp}]

        if fresh_start:
            # Discard any existing weights and experience — clean slate.
            self.experience._buf = []
            self.experience._save()
            log.info("Bao[%s]: fresh_start — existing weights and experience discarded.", schema)
        else:
            self._load_model()

    # ------------------------------------------------------------------ #
    # Plan selection (public)                                             #
    # ------------------------------------------------------------------ #

    def select_plan(self, sql: str) -> dict:
        """
        Generate EXPLAIN plans for all 49 hint sets in parallel, then
        use Thompson sampling to pick the best predicted one.

        Returns a dict with:
            hint_set_idx  : int   — selected hint set index
            hint_set      : dict  — flag → bool mapping
            hint_desc     : str   — human-readable description
            predictions   : list  — predicted log-s scores per valid plan
            n_plans       : int   — number of valid plans generated
            is_exploring  : bool  — True if model not yet trained
            plan_json     : dict  — EXPLAIN JSON of selected plan
        """
        plans = self._generate_plans_parallel(sql)

        if not plans:
            return {
                "hint_set_idx": DEFAULT_HINT_IDX,
                "hint_set":     HINT_SETS[DEFAULT_HINT_IDX],
                "hint_desc":    describe_hint_set(HINT_SETS[DEFAULT_HINT_IDX]),
                "predictions":  [],
                "n_plans":      0,
                "is_exploring": True,
                "plan_json":    None,
            }

        # Vectorize each plan
        plan_vectors, valid_hint_idxs, plan_jsons = [], [], []
        for hint_idx, plan_json in plans:
            try:
                nf, li, ri, po = vectorize_plan(plan_json)
                plan_vectors.append((nf, li, ri, po))
                valid_hint_idxs.append(hint_idx)
                plan_jsons.append(plan_json)
            except Exception as e:
                log.warning("Bao vectorize failed for hint %d: %s", hint_idx, e)

        if not plan_vectors:
            return {
                "hint_set_idx": DEFAULT_HINT_IDX,
                "hint_set":     HINT_SETS[DEFAULT_HINT_IDX],
                "hint_desc":    describe_hint_set(HINT_SETS[DEFAULT_HINT_IDX]),
                "predictions":  [],
                "n_plans":      0,
                "is_exploring": True,
                "plan_json":    None,
            }

        # Thompson sampling
        preds         = self._predict(plan_vectors)
        best_local    = int(preds.index(min(preds)))
        best_hint_idx = valid_hint_idxs[best_local]

        # Adaptive hint pruning bookkeeping (disabled when prune_enabled=False)
        self.pruner.record_selection(best_hint_idx)
        if self._prune_enabled:
            pruned   = self.pruner.maybe_prune()
            awakened = self.pruner.maybe_wake()
            if pruned:
                log.info(
                    "AdaHint[%s]: pruned %d hints → %d active",
                    self.schema, len(pruned), self.pruner.n_active,
                )
            if awakened:
                log.info(
                    "AdaHint[%s]: woke %d dormant hints → %d active",
                    self.schema, len(awakened), self.pruner.n_active,
                )

        # ── Top-3 TCNN rankings with speedup vs PG default ────────────
        top_k: list[dict] = []
        if self._trained:
            pg_local = (valid_hint_idxs.index(DEFAULT_HINT_IDX)
                        if DEFAULT_HINT_IDX in valid_hint_idxs else None)
            pg_score = preds[pg_local] if pg_local is not None else None
            sorted_local = sorted(enumerate(preds), key=lambda x: x[1])
            for rank, (local_idx, score) in enumerate(sorted_local[:3], 1):
                hint_idx = valid_hint_idxs[local_idx]
                speedup = None
                if pg_score is not None and not math.isnan(pg_score) and not math.isnan(score):
                    try:
                        speedup = round(
                            math.expm1(max(pg_score, 0.0001)) /
                            max(math.expm1(max(score, 0.0001)), 0.0001), 2
                        )
                        if math.isnan(speedup) or math.isinf(speedup):
                            speedup = None
                    except Exception:
                        speedup = None
                safe_score = None if math.isnan(score) else round(score, 4)
                top_k.append({
                    "rank":          rank,
                    "hint_set_idx":  hint_idx,
                    "hint_desc":     describe_hint_set(HINT_SETS[hint_idx]),
                    "tcnn_score":    safe_score,
                    "speedup_vs_pg": speedup,
                })

        return {
            "hint_set_idx":   best_hint_idx,
            "hint_set":       HINT_SETS[best_hint_idx],
            "hint_desc":      describe_hint_set(HINT_SETS[best_hint_idx]),
            "predictions":    preds,
            "n_plans":        len(plan_vectors),
            "is_exploring":   not self._trained,
            "plan_json":      plan_jsons[best_local],
            "n_active_hints": self.pruner.n_active,
            "n_dormant_hints":self.pruner.n_dormant,
            "top_k_plans":    top_k,
        }

    # ------------------------------------------------------------------ #
    # Experience recording (public)                                       #
    # ------------------------------------------------------------------ #

    def record_experience(
        self,
        sql:          str,
        hint_set_idx: int,
        observed_ms:  float,
        plan_json:    dict | None = None,
        is_timeout:   bool = False,
    ) -> None:
        """
        Add one (plan_tree, observed_ms) pair to the experience buffer and
        optionally trigger a background retrain.

        Parameters
        ----------
        is_timeout : bool
            True when observed_ms >= 59,000 ms (query hit the timeout wall).
            Timeout entries are stored in the buffer but down-weighted during
            bootstrap sampling (30% vs 100%) to prevent the TCNN from
            over-fitting on flat 60 s reward signals.
        """
        if plan_json is None:
            plan_json = self._explain_with_hint(sql, hint_set_idx)
        if plan_json is None:
            log.warning("Bao: could not get plan for experience recording; skipping.")
            return

        try:
            nf, li, ri, po = vectorize_plan(plan_json)
            self.experience.add(nf, li, ri, po, observed_ms, hint_set_idx, is_timeout)
        except Exception as e:
            log.warning("Bao vectorize for record failed: %s", e)
            return

        self._q_count += 1
        if self._q_count % self.retrain_every == 0:
            self._retrain_async()

    # ------------------------------------------------------------------ #
    # Retraining (public + private)                                       #
    # ------------------------------------------------------------------ #

    def retrain_sync(self) -> dict:
        """Retrain synchronously and return loss info."""
        return self._train_on_bootstrap()

    def _retrain_async(self) -> None:
        """Spawn a daemon thread to retrain without blocking the caller."""
        import datetime
        def _worker() -> None:
            info = self._train_on_bootstrap()
            info["timestamp"] = datetime.datetime.utcnow().isoformat()
            self._retrain_history.append(info)
            log.info(
                "Bao[%s]: retrain done — %d experiences, final loss %.4f, "
                "shield_triggers=%d, epochs=%d",
                self.schema, len(self.experience),
                info.get("final_loss", -1),
                info.get("shield_triggers", 0),
                info.get("epochs", 0),
            )
        threading.Thread(target=_worker, daemon=True).start()

    def _train_on_bootstrap(self) -> dict:
        """
        Bootstrap-sample the experience buffer and train a fresh BaoNet.
        Uses early stopping (< 1% improvement over 10 epochs).
        Updates self.model in-place under the lock.
        """
        n = len(self.experience)
        if n == 0:
            return {"skipped": True, "reason": "empty experience buffer"}

        samples = self.experience.bootstrap()
        data    = self.experience.to_tensors(samples)

        model     = BaoNet(in_features=FEAT_DIM).to(self.device)
        optimizer = optim.Adam(model.parameters(), lr=_LR, eps=_ADAM_EPS)

        best_loss        = float("inf")
        best_state_dict  = None          # snapshot of weights at best loss
        no_improve       = 0
        final_loss       = float("inf")
        shield_triggers  = 0             # batches skipped by has_corrupt guard

        for epoch in range(_MAX_EPOCHS):
            model.train()
            random.shuffle(data)
            epoch_loss  = 0.0
            valid_count = 0

            # True mini-batch: compute mean loss over _BATCH_SIZE samples,
            # backward once — Adam sees the correct gradient scale and its
            # second-moment estimate v_t is not artificially shrunk.
            for batch_start in range(0, len(data), _BATCH_SIZE):
                batch = data[batch_start : batch_start + _BATCH_SIZE]
                batch_losses: list[torch.Tensor] = []

                for nf, li, ri, po, ms in batch:
                    nf = nf.to(self.device)
                    li = li.to(self.device)
                    ri = ri.to(self.device)

                    pred = model(nf, li, ri, po)
                    if torch.isnan(pred) or torch.isinf(pred):
                        continue

                    target = torch.tensor(
                        math.log1p(max(ms, 0) / 1000.0), dtype=torch.float32
                    ).to(self.device)
                    loss = F.mse_loss(pred, target)

                    if torch.isnan(loss) or torch.isinf(loss):
                        continue

                    batch_losses.append(loss)
                    epoch_loss  += loss.item()
                    valid_count += 1

                if not batch_losses:
                    continue

                # Mean loss → correct gradient for Adam second-moment tracking
                mean_loss = torch.stack(batch_losses).mean()
                optimizer.zero_grad()
                mean_loss.backward()

                # Shield: if any gradient is Inf/NaN, skip step.
                # clip_grad_norm_ computes Inf*0.0 = NaN when norm=Inf,
                # which would corrupt weights — abort this batch instead.
                has_corrupt = any(
                    p.grad is not None and (
                        torch.isnan(p.grad).any() or torch.isinf(p.grad).any()
                    )
                    for p in model.parameters()
                )
                if has_corrupt:
                    optimizer.zero_grad()
                    shield_triggers += 1
                    continue

                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            avg = epoch_loss / max(valid_count, 1)
            if math.isnan(avg) or math.isinf(avg):
                final_loss = float("nan")
                break
            final_loss = avg

            # Snapshot best weights; if training diverges later we restore them
            if best_loss - avg > _ES_DELTA:
                best_loss       = avg
                best_state_dict = {k: v.clone() for k, v in model.state_dict().items()}
                no_improve      = 0
            else:
                no_improve += 1
            if no_improve >= _ES_PATIENCE:
                break

        # Restore best weights if final weights diverged to NaN
        nan_in_model = any(torch.isnan(p).any().item() for p in model.parameters())
        if nan_in_model:
            if best_state_dict is not None:
                model.load_state_dict(best_state_dict)
                final_loss = best_loss
            else:
                return {"skipped": True, "reason": "training diverged to NaN — no valid checkpoint to restore"}

        # FIX 3: Never write corrupted weights to disk.
        if math.isnan(final_loss) or math.isinf(final_loss):
            return {"skipped": True, "reason": "training diverged to NaN — weights not saved"}

        with self._lock:
            self.model   = model
            self._trained = True

        self._save_model()
        return {
            "epochs":          epoch + 1,
            "final_loss":      final_loss,
            "n_samples":       len(data),
            "shield_triggers": shield_triggers,
        }

    # ------------------------------------------------------------------ #
    # Inference (private)                                                 #
    # ------------------------------------------------------------------ #

    def _predict(self, plan_vectors: list[tuple]) -> list[float]:
        """
        Return predicted performance scores for each plan.
        When the model is untrained, returns uniform zeros (full exploration).
        """
        if not self._trained:
            return [0.0] * len(plan_vectors)

        with self._lock:
            # MC Dropout: train() keeps dropout active → stochastic predictions
            # for Thompson sampling.  no_grad() still avoids gradient tracking.
            self.model.train()
            preds = []
            with torch.no_grad():
                for nf, li, ri, po in plan_vectors:
                    nf = nf.to(self.device)
                    li = li.to(self.device)
                    ri = ri.to(self.device)
                    v = self.model(nf, li, ri, po).item()
                    preds.append(0.0 if math.isnan(v) else v)
        return preds

    # ------------------------------------------------------------------ #
    # Plan generation (private)                                           #
    # ------------------------------------------------------------------ #

    def _generate_plans_parallel(self, sql: str) -> list[tuple[int, dict]]:
        """
        Run EXPLAIN (FORMAT JSON) for all 49 hint sets in parallel.
        Returns a list of (hint_set_idx, plan_json) for successfully planned queries.
        """
        results: list[tuple[int, dict]] = []
        active    = list(self.pruner.active_set)   # only evaluate active hints
        n_workers = min(ENUM_MAX_WORKERS, len(active))

        def _fetch(hint_idx: int) -> tuple[int, dict] | None:
            hs = HINT_SETS[hint_idx]
            try:
                conn, cur = get_conn(self.schema, timeout_ms=_EXPLAIN_TIMEOUT)
                try:
                    apply_hint_set(cur, hs)
                    cur.execute(f"EXPLAIN (FORMAT JSON) {sql}")
                    row = cur.fetchone()
                    reset_flags(cur)
                    conn.commit()
                    if row:
                        return hint_idx, row[0][0]
                finally:
                    cur.close()
                    conn.close()
            except Exception as e:
                log.debug("Bao plan gen failed hint %d: %s", hint_idx, e)
            return None

        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            futures = {pool.submit(_fetch, i): i for i in active}
            for fut in as_completed(futures):
                result = fut.result()
                if result is not None:
                    results.append(result)

        return results

    def _explain_with_hint(self, sql: str, hint_idx: int) -> dict | None:
        """Single EXPLAIN call for one hint set; used when recording experience."""
        hs = HINT_SETS[hint_idx]
        try:
            conn, cur = get_conn(self.schema, timeout_ms=_EXPLAIN_TIMEOUT)
            try:
                apply_hint_set(cur, hs)
                cur.execute(f"EXPLAIN (FORMAT JSON) {sql}")
                row = cur.fetchone()
                reset_flags(cur)
                conn.commit()
                if row:
                    return row[0][0]
            finally:
                cur.close()
                conn.close()
        except Exception as e:
            log.warning("Bao _explain_with_hint failed: %s", e)
        return None

    # ------------------------------------------------------------------ #
    # Persistence (private)                                               #
    # ------------------------------------------------------------------ #

    def _save_model(self) -> None:
        os.makedirs("feedback", exist_ok=True)
        torch.save(self.model.state_dict(), self._model_path)

    def _load_model(self) -> None:
        if os.path.exists(self._model_path):
            try:
                state = torch.load(self._model_path, map_location=self.device)
                self.model.load_state_dict(state)
                self._trained = True
                log.info("Bao[%s]: loaded existing model weights.", self.schema)
            except Exception as e:
                log.warning("Bao[%s]: could not load model: %s", self.schema, e)

    # ------------------------------------------------------------------ #
    # Status (public)                                                     #
    # ------------------------------------------------------------------ #

    def status(self) -> dict:
        win_counts = self.pruner.win_counts()
        window_len  = max(len(self.pruner.win_history), 1)
        win_labeled = sorted(
            [
                {
                    "hint_set_idx": idx,
                    "hint_desc":    describe_hint_set(HINT_SETS[idx]),
                    "count":        cnt,
                    "pct":          round(cnt / window_len * 100, 1),
                }
                for idx, cnt in win_counts.items()
            ],
            key=lambda x: -x["count"],
        )
        return {
            "schema":           self.schema,
            "experience_size":  len(self.experience),
            "query_count":      self._q_count,
            "is_trained":       self._trained,
            "n_hint_sets":      len(HINT_SETS),
            "retrain_every":    self.retrain_every,
            "next_retrain_in":  self.retrain_every - (self._q_count % self.retrain_every),
            "model_path":       self._model_path,
            "win_counts":       win_counts,
            "win_history_len":  len(self.pruner.win_history),
            "win_labeled":      win_labeled,
            "retrain_history":  self._retrain_history,
            **self.pruner.status(),
        }
