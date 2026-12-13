"""GO-hierarchy operations for the stackers (ProtBoost's ingredients that do not need a GPU).

All arrays here are **term-major**: X has one row per term of an aspect and one column per protein, so a term's scores are a
contiguous row. Every operation goes level by level over the ontology, with one vectorised ``reduceat`` per level.

* ``Levels``: the ontology's edges grouped by level (longest path to a leaf for upward passes, to a root for downward ones);
* ``max_up``: a term's score becomes the highest over itself and its descendants (a parent is never below its child);
* ``min_down``: a scored term's score becomes the lowest over itself and its *scored* ancestors (a child is never above a
  parent that has a score; unscored ancestors say nothing, because the components keep only their top 200 terms);
* ``parent_max`` / ``child_max``: the highest score among the direct parents / children;
* ``candidate_features``: these, per component, at the stacker's candidate (protein, term) rows;
* ``blend``: ProtBoost's post-processing, ``w * max_up + (1 - w) * min_down`` on the scored terms (unscored ancestors take the
  ``max_up`` value, as the evaluator's "fill" would), then ``max_up`` again so the written scores stay consistent. ``w = 1`` is the
  track's present behaviour.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp


class Levels:
    """Edges (child c, parent p) of one aspect, grouped for level-by-level passes."""

    def __init__(self, parents: list[list[int]]):
        n = len(parents)
        ec = np.array([c for c, ps in enumerate(parents) for _ in ps], dtype=np.int64)
        ep = np.array([p for ps in parents for p in ps], dtype=np.int64)
        children: list[list[int]] = [[] for _ in range(n)]
        for c, p in zip(ec, ep, strict=True):
            children[p].append(int(c))
        self.n, self.ec, self.ep = n, ec, ep
        self.height = _longest(children, n)  # 0 = leaf
        self.depth = _longest(parents, n)  # 0 = root
        # upward: process parents in increasing height (their children are final by then)
        self.up = _groups(ec, ep, self.height[ep] if len(ep) else ep, key="dst")
        # downward: process children in increasing depth (their parents are final by then)
        self.down = _groups(ep, ec, self.depth[ec] if len(ec) else ec, key="dst")
        # all edges at once (one hop): grouped by receiver
        self.to_child = _groups(ep, ec, np.zeros(len(ec), np.int64), key="dst")  # child receives from its parents
        self.to_parent = _groups(ec, ep, np.zeros(len(ep), np.int64), key="dst")  # parent receives from its children


def _longest(nbrs: list[list[int]], n: int) -> np.ndarray:
    """Longest path from each node along ``nbrs`` to a node without ``nbrs`` (iterative, the ontology is a DAG)."""
    out = np.full(n, -1, dtype=np.int64)
    for start in range(n):
        if out[start] >= 0:
            continue
        stack = [start]
        while stack:
            i = stack[-1]
            todo = [j for j in nbrs[i] if out[j] < 0]
            if todo:
                stack.extend(todo)
                continue
            out[i] = 1 + max((out[j] for j in nbrs[i]), default=-1)
            stack.pop()
    return out


def _groups(src: np.ndarray, dst: np.ndarray, level: np.ndarray, key: str = "dst"):
    """[(src indices sorted by dst, unique dst, reduceat starts)] per level of the receiving node, levels ascending."""
    out = []
    for lv in np.unique(level):
        sel = np.flatnonzero(level == lv)
        order = np.argsort(dst[sel], kind="stable")
        s, d = src[sel][order], dst[sel][order]
        uniq, starts = np.unique(d, return_index=True)
        out.append((s, uniq, starts))
    return out


def max_up(x: np.ndarray, lv: Levels) -> np.ndarray:
    """In place: every term takes the maximum over itself and its descendants."""
    for s, uniq, starts in lv.up:
        x[uniq] = np.maximum(x[uniq], np.maximum.reduceat(x[s], starts, axis=0))
    return x


def min_down(x: np.ndarray, lv: Levels, scored: np.ndarray | None = None) -> np.ndarray:
    """In place: every scored term takes the minimum over itself and its scored ancestors; unscored terms stay 0."""
    scored = x > 0 if scored is None else scored
    y = np.where(scored, x, np.inf).astype(x.dtype, copy=False)
    for s, uniq, starts in lv.down:
        y[uniq] = np.minimum(y[uniq], np.minimum.reduceat(y[s], starts, axis=0))
    x[...] = np.where(scored, y, 0.0)
    return x


def parent_max(x: np.ndarray, lv: Levels) -> np.ndarray:
    out = np.zeros_like(x)
    for s, uniq, starts in lv.to_child:
        out[uniq] = np.maximum.reduceat(x[s], starts, axis=0)
    return out


def child_max(x: np.ndarray, lv: Levels) -> np.ndarray:
    out = np.zeros_like(x)
    for s, uniq, starts in lv.to_parent:
        out[uniq] = np.maximum.reduceat(x[s], starts, axis=0)
    return out


def blend(x: np.ndarray, lv: Levels, w: float) -> np.ndarray:
    """ProtBoost's post-processing on a term-major score array (returns a new array)."""
    scored = x > 0
    up = max_up(x.copy(), lv)
    if w >= 1.0:
        return up
    down = min_down(x.copy(), lv, scored)
    out = np.where(scored, w * up + (1.0 - w) * down, up)
    return max_up(out, lv)


def blend_sparse(m: sp.spmatrix, lv: Levels, w: float, chunk: int = 2000, keep: int = 500) -> sp.csr_matrix:
    """``blend`` on a (proteins x terms) sparse matrix, in protein chunks; keeps the ``keep`` best terms per protein."""
    m = m.tocsr()
    parts = []
    for lo in range(0, m.shape[0], chunk):
        x = np.asarray(m[lo : lo + chunk].toarray().T, dtype=np.float32)
        parts.append(top_k_rows(blend(x, lv, w).T, keep))
    return sp.vstack(parts).tocsr() if parts else m


def top_k_rows(y: np.ndarray, keep: int) -> sp.csr_matrix:
    """Sparse copy of a dense (rows x terms) array with the ``keep`` largest positive entries of every row (ties broken arbitrarily;
    a dropped parent is filled again from its children when the scores are written and evaluated)."""
    if not keep or y.shape[1] <= keep:
        return sp.csr_matrix(y)
    top = np.argpartition(-y, keep - 1, axis=1)[:, :keep]
    r = np.repeat(np.arange(y.shape[0]), keep)
    v = y[r, top.ravel()]
    ok = v > 0
    return sp.csr_matrix((v[ok].astype(np.float32), (r[ok], top.ravel()[ok])), shape=y.shape)


def candidate_features(comps: list[sp.spmatrix], keys: np.ndarray, v: int, lv: Levels, chunk: int = 1000,
                       names: list[str] | None = None) -> pd.DataFrame:  # fmt: skip
    """Per component i, at the candidate keys (protein * v + term, sorted): ``up{i}`` (max over the term and its descendants),
    ``par{i}`` (max over the direct parents), ``chi{i}`` (max over the direct children), plus the same over the component max."""
    names = names or [str(i) for i in range(len(comps))]
    r, c = keys // v, keys % v
    n = comps[0].shape[0]
    cols = {f"{k}{nm}": np.zeros(len(keys), np.float32) for nm in [*names, "max"] for k in ("up", "par", "chi")}
    comps = [m.tocsr() for m in comps]
    for lo in range(0, n, chunk):
        hi = min(lo + chunk, n)
        a, b = np.searchsorted(r, lo), np.searchsorted(r, hi)
        if a == b:
            continue
        rr, cc = r[a:b] - lo, c[a:b]
        xs = [np.asarray(m[lo:hi].toarray().T, dtype=np.float32) for m in comps]
        for nm, x in [*zip(names, xs, strict=True), ("max", np.max(np.stack(xs), axis=0))]:
            cols[f"par{nm}"][a:b] = parent_max(x, lv)[cc, rr]
            cols[f"chi{nm}"][a:b] = child_max(x, lv)[cc, rr]
            cols[f"up{nm}"][a:b] = max_up(x.copy(), lv)[cc, rr]
    return pd.DataFrame(cols)
