"""
bao/hint_pruner.py — Adaptive Hint Pruning for AdaHint.

Novel contribution: progressively retires hint sets that are never chosen by the
TCNN, reducing per-query EXPLAIN calls from 49 down to ~8–15 after warm-up.

Algorithm
---------
1. Maintain a sliding window of the last `window` selected hint indices.
2. Every `prune_every` queries: any hint set absent from the window (and not the
   PostgreSQL default) is moved to the dormant set — it will no longer receive
   an EXPLAIN call.
3. Every `wake_every` queries: randomly reactivate `wake_k` dormant hints so that
   workload shifts (e.g., a new query template appearing) are caught.
4. Always keep at least `min_active` hint sets active and never prune
   DEFAULT_HINT_IDX (the all-enabled PostgreSQL default).

This is purely a bookkeeping class — no DB calls, no torch dependency.
"""

import random
from bao.hint_sets import DEFAULT_HINT_IDX


class HintPruner:
    """
    Adaptive Hint Pruner.

    Parameters
    ----------
    n_hints     : total number of hint sets (49)
    prune_every : prune check frequency in queries
    wake_every  : wake-up check frequency in queries
    min_active  : floor on active set size (never prune below this)
    wake_k      : number of dormant hints to reactivate each wake cycle
    window      : sliding-window length for win history
    """

    def __init__(
        self,
        n_hints:     int = 49,
        prune_every: int = 100,
        wake_every:  int = 200,
        min_active:  int = 10,
        wake_k:      int = 5,
        window:      int = 200,
    ) -> None:
        self.n_hints     = n_hints
        self.prune_every = prune_every
        self.wake_every  = wake_every
        self.min_active  = min_active
        self.wake_k      = wake_k
        self.window      = window

        self.active_set:  list[int] = list(range(n_hints))
        self.dormant_set: list[int] = []
        self.win_history: list[int] = []   # sliding window of recent winners
        self._q_count:    int       = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def n_active(self) -> int:
        return len(self.active_set)

    @property
    def n_dormant(self) -> int:
        return len(self.dormant_set)

    def record_selection(self, hint_idx: int) -> None:
        """
        Record that `hint_idx` was selected for the most recent query.
        Call this once per query after select_plan() returns.
        """
        self.win_history.append(hint_idx)
        if len(self.win_history) > self.window:
            self.win_history.pop(0)
        self._q_count += 1

    def maybe_prune(self) -> list[int]:
        """
        If it is time to prune, retire hint sets not seen in the recent window.

        Returns the list of newly pruned hint indices (empty if not triggered
        or nothing to prune).
        """
        if self._q_count == 0 or self._q_count % self.prune_every != 0:
            return []
        # Need at least half a window of history before pruning
        if len(self.win_history) < self.window // 2:
            return []

        recent_winners = set(self.win_history)
        pruned: list[int] = []

        for hint_idx in list(self.active_set):
            # Safety: always keep the PostgreSQL default and respect min_active
            if hint_idx == DEFAULT_HINT_IDX:
                continue
            if len(self.active_set) - len(pruned) <= self.min_active:
                break
            if hint_idx not in recent_winners:
                pruned.append(hint_idx)

        for idx in pruned:
            self.active_set.remove(idx)
            self.dormant_set.append(idx)

        return pruned

    def maybe_wake(self) -> list[int]:
        """
        If it is time for a wake-up cycle, reactivate a random sample of
        dormant hint sets so workload shifts can be detected.

        Returns the list of newly awakened hint indices (empty if not triggered
        or dormant set is empty).
        """
        if self._q_count == 0 or self._q_count % self.wake_every != 0:
            return []
        if not self.dormant_set:
            return []

        k = min(self.wake_k, len(self.dormant_set))
        awakened = random.sample(self.dormant_set, k)
        for idx in awakened:
            self.dormant_set.remove(idx)
            self.active_set.append(idx)

        return awakened

    def win_counts(self) -> dict[int, int]:
        """
        Return per-hint-set win counts from the current sliding window
        (last `window` queries).  Keys are hint indices; values are counts.
        Only hints that appear in the window are included.
        """
        counts: dict[int, int] = {}
        for idx in self.win_history:
            counts[idx] = counts.get(idx, 0) + 1
        return counts

    def status(self) -> dict:
        """Return a dict suitable for inclusion in BaoModel.status()."""
        return {
            "n_active":    self.n_active,
            "n_dormant":   self.n_dormant,
            "active_set":  sorted(self.active_set),
            "dormant_set": sorted(self.dormant_set),
            "pruner_query_count": self._q_count,
        }
