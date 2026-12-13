"""Additive per-feature contributions of sklearn's HistGradientBoostingClassifier (the stacker), in log-odds.

Path attribution (Saabas): each tree's output for a row is its expected output (count-weighted mean of its leaves) plus,
for every split on the row's path, the change in the expected output from the node to the child the row goes to; that
change is credited to the split's feature. Summed over trees, plus the model's baseline, the parts give the model's
log-odds exactly (``check`` verifies it). It is exact in the sum but, unlike SHAP, a feature split higher up in a tree gets
the credit for interactions below it; read it as "which inputs moved this prediction", not as a causal effect.

Features of ``cafa5stack.stack.candidate_table`` are grouped by component (``s<i>``, ``rel<i>``), agreement between
components (max, mean, support, max_rel, rank), the term (training frequency, IA, depth) and the protein (number of
candidates, STRING network).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def node_expectations(nodes) -> np.ndarray:
    """Expected output of every node: the count-weighted mean of the leaf values below it (sklearn stores 0 at the root
    and unshrunk split values at inner nodes, so they cannot be used directly)."""
    n = len(nodes)
    val = np.where(nodes["is_leaf"].astype(bool), nodes["value"], np.nan).astype(np.float64)
    order = np.argsort(-nodes["depth"].astype(np.int64), kind="stable")  # deepest first (depth is unsigned)
    for i in order:
        if nodes["is_leaf"][i]:
            continue
        lft, rgt = nodes["left"][i], nodes["right"][i]
        cl, cr = float(nodes["count"][lft]), float(nodes["count"][rgt])
        val[i] = (cl * val[lft] + cr * val[rgt]) / max(cl + cr, 1.0)
    if np.isnan(val).any() or n == 0:
        raise ValueError("tree has nodes without an expected value")
    return val


def contributions(model, x) -> tuple[np.ndarray, np.ndarray]:
    """(bias per row, contributions rows x features) in log-odds for a fitted binary HistGradientBoostingClassifier."""
    if getattr(model, "_preprocessor", None) is not None:
        raise ValueError("categorical preprocessing is not supported")
    if len(getattr(model, "classes_", [0, 1])) != 2:
        raise ValueError("binary classifiers only")
    xa = np.asarray(x, dtype=np.float64)
    n, p = xa.shape
    contrib = np.zeros((n, p))
    bias = np.full(n, float(np.ravel(model._baseline_prediction)[0]))
    rows = np.arange(n)
    for trees in model._predictors:
        nodes = trees[0].nodes
        if nodes["is_categorical"].any():
            raise ValueError("categorical splits are not supported")
        val = node_expectations(nodes)
        bias += val[0]
        cur = np.zeros(n, dtype=np.int64)
        active = ~nodes["is_leaf"][cur].astype(bool)
        while active.any():
            r, c = rows[active], cur[active]
            f = nodes["feature_idx"][c].astype(np.int64)
            xv = xa[r, f]
            left = np.where(
                np.isnan(xv), nodes["missing_go_to_left"][c].astype(bool), xv <= nodes["num_threshold"][c]
            )
            nxt = np.where(left, nodes["left"][c], nodes["right"][c]).astype(np.int64)
            np.add.at(contrib, (r, f), val[nxt] - val[c])
            cur[r] = nxt
            active = ~nodes["is_leaf"][cur].astype(bool)
    return bias, contrib


def check(model, x, bias: np.ndarray, contrib: np.ndarray, tol: float = 1e-6) -> float:
    """Largest gap between bias + sum(contributions) and the model's own log-odds (raises above ``tol``)."""
    raw = np.ravel(model.decision_function(x))
    gap = float(np.max(np.abs(bias + contrib.sum(axis=1) - raw))) if len(raw) else 0.0
    if gap > tol:
        raise AssertionError(f"contributions do not add up to the model's log-odds (max gap {gap:.2e})")
    return gap


def feature_group(name: str, components: list[str]) -> str:
    """Group of a stacker feature: a component name, 'agreement', 'term' or 'protein'."""
    for prefix in ("s", "rel"):
        if name.startswith(prefix) and name[len(prefix) :].isdigit():
            i = int(name[len(prefix) :])
            return components[i] if i < len(components) else name
    if name in ("max", "mean", "support", "max_rel", "rank"):
        return "agreement"
    if name in ("log_freq", "ia", "depth"):
        return "term"
    if name in ("n_cand", "has_net"):
        return "protein"
    return name


def grouped(contrib: np.ndarray, columns: list[str], components: list[str]) -> pd.DataFrame:
    """Contributions summed per feature group (rows x groups)."""
    groups = [feature_group(c, components) for c in columns]
    df = pd.DataFrame(contrib, columns=columns)
    return df.T.groupby(groups, sort=False).sum().T
