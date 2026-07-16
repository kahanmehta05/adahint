"""
bao/experience.py — Sliding-window experience buffer for Bao.

Stores (plan_vector_tree, observed_ms) pairs.  The buffer never grows beyond
max_size; oldest entries are evicted first.  The buffer is persisted to disk as
JSON so that it survives server restarts.

Thompson sampling uses bootstrap(). See Section 3.2 of the Bao paper.
"""

import json
import os
import random

import torch


class ExperienceBuffer:
    """
    Sliding-window buffer of plan-execution experiences.

    Each entry is a dict:
    {
        "node_feats"   : list[list[float]],   # shape [N, FEAT_DIM]
        "left_idxs"    : list[int],
        "right_idxs"   : list[int],
        "postorder"    : list[int],
        "observed_ms"  : float,               # actual wall-clock runtime in ms
        "hint_set_idx" : int,
    }
    """

    def __init__(
        self,
        max_size:       int   = 2000,
        path:           str   = "feedback/bao_experience.json",
        timeout_weight: float = 0.3,
    ) -> None:
        self.max_size       = max_size
        self.path           = path
        self.timeout_weight = timeout_weight   # weight for is_timeout entries in bootstrap
        self._buf: list[dict] = []
        self._load()

    # ------------------------------------------------------------------ #
    # Public interface                                                     #
    # ------------------------------------------------------------------ #

    def add(
        self,
        node_feats:   torch.Tensor,
        left_idxs:    torch.Tensor,
        right_idxs:   torch.Tensor,
        postorder:    list[int],
        observed_ms:  float,
        hint_set_idx: int,
        is_timeout:   bool = False,
    ) -> None:
        """Append one experience and evict the oldest if over capacity."""
        entry = {
            "node_feats"   : node_feats.tolist(),
            "left_idxs"    : left_idxs.tolist(),
            "right_idxs"   : right_idxs.tolist(),
            "postorder"    : postorder,
            "observed_ms"  : float(observed_ms),
            "hint_set_idx" : int(hint_set_idx),
            "is_timeout"   : bool(is_timeout),
        }
        self._buf.append(entry)
        if len(self._buf) > self.max_size:
            self._buf = self._buf[-self.max_size:]
        self._save()

    def bootstrap(self) -> list[dict]:
        """
        Return |buffer| samples drawn with replacement (Thompson sampling).

        Timeout samples (is_timeout=True) are down-weighted to 30% of a normal
        sample's probability.  This prevents the TCNN from over-fitting to the
        flat 60 s reward signal that dominates the IMDb buffer during early
        training, while still allowing the model to learn that those hint sets
        are bad.
        """
        if not self._buf:
            return []
        # Build per-entry weights (older entries without is_timeout key default False)
        weights = [
            self.timeout_weight if entry.get("is_timeout", False) else 1.0
            for entry in self._buf
        ]
        return random.choices(self._buf, weights=weights, k=len(self._buf))

    def to_tensors(self, samples: list[dict]) -> list[tuple]:
        """
        Convert a list of experience dicts to (Tensor, Tensor, Tensor, list, float).
        Suitable for passing directly to BaoNet.forward().
        """
        result = []
        for s in samples:
            nf = torch.tensor(s["node_feats"], dtype=torch.float32)
            li = torch.tensor(s["left_idxs"],  dtype=torch.long)
            ri = torch.tensor(s["right_idxs"], dtype=torch.long)
            po = s["postorder"]
            ms = float(s["observed_ms"])
            result.append((nf, li, ri, po, ms))
        return result

    def __len__(self) -> int:
        return len(self._buf)

    # ------------------------------------------------------------------ #
    # Persistence                                                         #
    # ------------------------------------------------------------------ #

    def _save(self) -> None:
        dir_ = os.path.dirname(self.path)
        if dir_:
            os.makedirs(dir_, exist_ok=True)
        with open(self.path, "w") as f:
            json.dump(self._buf, f)

    def _load(self) -> None:
        if os.path.exists(self.path):
            try:
                with open(self.path) as f:
                    self._buf = json.load(f)
                # Enforce max_size after loading
                if len(self._buf) > self.max_size:
                    self._buf = self._buf[-self.max_size:]
            except Exception:
                self._buf = []
