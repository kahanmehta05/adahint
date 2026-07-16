"""
bao/vectorizer.py — Convert PostgreSQL EXPLAIN JSON → vectorized binary tree.

Implements the plan-tree encoding described in Bao (Marcus et al., SIGMOD 2021),
Section 3.1.1:
  1. Binarize the plan tree (Figure 3): single-child nodes get a null right sibling;
     n-ary nodes become a left-deep chain of binary nodes.
  2. Encode each node as a fixed-length vector:
       [one_hot(operator_type, 21 dims), log1p(plan_rows)/norm, log1p(total_cost)/norm]
     = 23-dimensional feature vector per node.
  3. Return arrays suitable for sequential bottom-up tree convolution.
"""

import math
import numpy as np
import torch

# ------------------------------------------------------------------
# Operator type vocabulary (21 types + "Null" for binarization pads)
# ------------------------------------------------------------------
OPERATOR_TYPES = [
    "Seq Scan",
    "Index Scan",
    "Index Only Scan",
    "Bitmap Heap Scan",
    "Bitmap Index Scan",
    "Nested Loop",
    "Hash Join",
    "Merge Join",
    "Hash",
    "Sort",
    "Aggregate",
    "Hash Aggregate",
    "Group Aggregate",
    "Limit",
    "Gather",
    "Gather Merge",
    "Materialize",
    "Append",
    "Subquery Scan",
    "Result",
    "Null",          # padding / binarization placeholder — must be last
]

N_OP_TYPES: int = len(OPERATOR_TYPES)          # 21
FEAT_DIM:   int = N_OP_TYPES + 2               # 23  (one-hot + log_rows + log_cost)

_OP_TO_IDX: dict[str, int] = {op: i for i, op in enumerate(OPERATOR_TYPES)}
_NULL_IDX:  int = _OP_TO_IDX["Null"]

# Normalisation constants (log1p scale)
_MAX_ROWS: float = math.log1p(1e8)
_MAX_COST: float = math.log1p(1e8)

# Pre-built null-node feature vector (one-hot "Null" + zeros)
_NULL_FEAT: np.ndarray = np.zeros(FEAT_DIM, dtype=np.float32)
_NULL_FEAT[_NULL_IDX] = 1.0


# ------------------------------------------------------------------
# Internal helpers
# ------------------------------------------------------------------

def _encode_node(pg_node: dict) -> np.ndarray:
    """Encode a single PostgreSQL plan node as a 23-dim float32 vector."""
    op_type = pg_node.get("Node Type", "Null")
    rows    = float(pg_node.get("Plan Rows",   1))
    cost    = float(pg_node.get("Total Cost",  0.0))

    vec = np.zeros(FEAT_DIM, dtype=np.float32)
    idx = _OP_TO_IDX.get(op_type, _NULL_IDX)
    vec[idx] = 1.0
    vec[N_OP_TYPES]     = math.log1p(max(rows, 0)) / _MAX_ROWS
    vec[N_OP_TYPES + 1] = math.log1p(max(cost, 0)) / _MAX_COST
    return vec


def _build_tree(
    pg_node: dict,
    nodes:      list,
    left_idxs:  list,
    right_idxs: list,
) -> int:
    """
    Recursively build binarized tree arrays from a PostgreSQL EXPLAIN node.

    Appends to the shared lists and returns the index of the current node.
    The tree is binarized following Figure 3 of the Bao paper:
      - 0 children → leaf (both child pointers = -1)
      - 1 child    → add a null node as the right child
      - 2 children → standard binary node
      - ≥3 children → left-deep binary chain; original node's left pointer
                       becomes the root of the chain
    """
    idx = len(nodes)
    nodes.append(_encode_node(pg_node))
    left_idxs.append(-1)
    right_idxs.append(-1)

    children = pg_node.get("Plans", [])
    n = len(children)

    if n == 0:
        pass  # leaf: both -1 already set

    elif n == 1:
        child_idx = _build_tree(children[0], nodes, left_idxs, right_idxs)
        null_idx  = len(nodes)
        nodes.append(_NULL_FEAT.copy())
        left_idxs.append(-1)
        right_idxs.append(-1)
        left_idxs[idx]  = child_idx
        right_idxs[idx] = null_idx

    elif n == 2:
        l = _build_tree(children[0], nodes, left_idxs, right_idxs)
        r = _build_tree(children[1], nodes, left_idxs, right_idxs)
        left_idxs[idx]  = l
        right_idxs[idx] = r

    else:
        # n-ary: build left-deep binary chain of copies of this node's feature
        child_indices = [_build_tree(c, nodes, left_idxs, right_idxs) for c in children]
        # chain: binary_node(child[0], child[1]), then binary_node(above, child[2]), …
        cur = child_indices[0]
        for next_child in child_indices[1:]:
            bn = len(nodes)
            nodes.append(_encode_node(pg_node))   # reuse parent's feature
            left_idxs.append(cur)
            right_idxs.append(next_child)
            cur = bn
        left_idxs[idx]  = cur
        right_idxs[idx] = len(nodes)   # null placeholder
        nodes.append(_NULL_FEAT.copy())
        left_idxs.append(-1)
        right_idxs.append(-1)

    return idx


def _postorder(left_idxs: list[int], right_idxs: list[int], root: int) -> list[int]:
    """Return node indices in post-order (children before parents, no duplicates)."""
    order: list[int] = []
    visited: set[int] = set()

    def dfs(node: int) -> None:
        if node == -1 or node in visited:
            return
        visited.add(node)
        dfs(left_idxs[node])
        dfs(right_idxs[node])
        order.append(node)

    dfs(root)
    return order


# ------------------------------------------------------------------
# Public API
# ------------------------------------------------------------------

def vectorize_plan(plan_json: dict) -> tuple:
    """
    Convert a PostgreSQL EXPLAIN JSON plan to a vectorized binary tree.

    Args:
        plan_json: The dict returned by ``EXPLAIN (FORMAT JSON)``.
                   Accepts both ``{"Plan": {...}}`` (top-level) and a bare
                   plan node dict.

    Returns:
        node_feats  : Tensor[N, 23]  — feature vector for each node
        left_idxs   : Tensor[N]      — left child index (-1 = null)
        right_idxs  : Tensor[N]      — right child index (-1 = null)
        postorder   : list[int]      — node indices in post-order (leaves first)
    """
    root_node = plan_json.get("Plan", plan_json)

    nodes:      list = []
    left_idxs:  list = []
    right_idxs: list = []

    root_idx = _build_tree(root_node, nodes, left_idxs, right_idxs)
    postorder = _postorder(left_idxs, right_idxs, root_idx)

    node_feats = torch.tensor(np.stack(nodes), dtype=torch.float32)
    left_t     = torch.tensor(left_idxs,       dtype=torch.long)
    right_t    = torch.tensor(right_idxs,      dtype=torch.long)

    return node_feats, left_t, right_t, postorder
