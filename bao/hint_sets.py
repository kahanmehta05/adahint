"""
bao/hint_sets.py — 49 Bao hint sets.

Each hint set is a subset of join operators × subset of scan operators that PostgreSQL
should be allowed to use.  Bao selects one hint set per incoming query.

49 = 7 non-empty subsets of {hashjoin, mergejoin, nestloop}
   × 7 non-empty subsets of {seqscan, indexscan, bitmapscan}

Flag names match core/config.py so that reset_flags() from core/db.py still works.
"""

from itertools import combinations

# PostgreSQL GUC flags controlled by Bao
JOIN_FLAGS = ["enable_hashjoin", "enable_mergejoin", "enable_nestloop"]
SCAN_FLAGS = ["enable_seqscan", "enable_indexscan", "enable_bitmapscan"]


def _non_empty_subsets(flags: list[str]) -> list[set[str]]:
    """Return all 2^n - 1 non-empty subsets of flags as sets."""
    result = []
    for r in range(1, len(flags) + 1):
        for combo in combinations(flags, r):
            result.append(set(combo))
    return result


def _make_hint_set(join_enabled: set[str], scan_enabled: set[str]) -> dict[str, bool]:
    """Build a hint-set dict: True = enable, False = disable."""
    hs: dict[str, bool] = {}
    for f in JOIN_FLAGS:
        hs[f] = (f in join_enabled)
    for f in SCAN_FLAGS:
        hs[f] = (f in scan_enabled)
    return hs


# --- Build all 49 hint sets -------------------------------------------
HINT_SETS: list[dict[str, bool]] = []
for _js in _non_empty_subsets(JOIN_FLAGS):
    for _ss in _non_empty_subsets(SCAN_FLAGS):
        HINT_SETS.append(_make_hint_set(_js, _ss))

# Index of the "all enabled" entry (= default PostgreSQL optimizer)
_ALL_ENABLED = _make_hint_set(set(JOIN_FLAGS), set(SCAN_FLAGS))
try:
    DEFAULT_HINT_IDX: int = HINT_SETS.index(_ALL_ENABLED)
except ValueError:
    DEFAULT_HINT_IDX = 0


# --- Helpers -----------------------------------------------------------

def describe_hint_set(hs: dict[str, bool]) -> str:
    """Human-readable description of what a hint set disables."""
    disabled_joins = [f.replace("enable_", "") for f in JOIN_FLAGS if not hs.get(f, True)]
    disabled_scans = [f.replace("enable_", "") for f in SCAN_FLAGS if not hs.get(f, True)]
    parts = []
    if disabled_joins:
        parts.append("no " + ", ".join(disabled_joins))
    if disabled_scans:
        parts.append("no " + ", ".join(disabled_scans))
    return "; ".join(parts) if parts else "default (all enabled)"


def apply_hint_set(cur, hs: dict[str, bool]) -> None:
    """Apply a hint set to an open psycopg2 cursor."""
    for flag, enabled in hs.items():
        cur.execute(f"SET {flag} = {'on' if enabled else 'off'};")


def reset_hint_set(cur, hs: dict[str, bool]) -> None:
    """Reset only the flags touched by this hint set back to ON."""
    for flag in hs:
        cur.execute(f"SET {flag} = on;")
