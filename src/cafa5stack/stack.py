"""The stacker: candidate terms, features, a gradient-boosting model per aspect, and prediction files.

For every protein and aspect the candidate terms are the union of the terms the components score (each component keeps its top 200). A candidate
row has the components' scores (raw and divided by the protein's best score of that component), their max / mean / number of components that
carry the term, the term's rank among the protein's candidates, the term's training frequency, information accretion and depth, and whether the
protein has a STRING network. The label is whether the protein has the term (propagated labels). One ``HistGradientBoostingClassifier`` per aspect
turns this into a probability; scores are then propagated to the ancestors with the maximum (a parent is never below its child) and written with
the CAFA5 rule (top 500 per protein and aspect, 3 decimals).

The stacker is trained on out-of-fold component scores only (``oof``), evaluated by leaving one fold out (``cross_validate``), and applied to the
evaluation proteins with the components computed the same way on all the training proteins (``targets``).
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

log = logging.getLogger(__name__)
MAX_TERMS = 500


def keys_of(m: sp.spmatrix, v: int) -> np.ndarray:
    c = m.tocoo()
    return c.row.astype(np.int64) * v + c.col


def value_at(m: sp.spmatrix, keys: np.ndarray, v: int) -> np.ndarray:
    """m[row, col] for ``keys = row * v + col`` (0 where m has no entry), without indexing the matrix element by element."""
    c = m.tocoo()
    mk = c.row.astype(np.int64) * v + c.col
    order = np.argsort(mk)
    mk, vals = mk[order], c.data[order]
    if len(mk) == 0:
        return np.zeros(len(keys), dtype=np.float32)
    pos = np.clip(np.searchsorted(mk, keys), 0, len(mk) - 1)
    return np.where(mk[pos] == keys, vals[pos], 0.0).astype(np.float32)


def term_features(y_train: sp.csr_matrix, ia: np.ndarray, n_anc: np.ndarray) -> np.ndarray:
    """(V x 3): log10 training frequency, IA, number of ancestors, per term."""
    n = max(y_train.shape[0], 1)
    freq = np.asarray(y_train.sum(axis=0)).ravel()
    return np.stack([np.log10((freq + 1.0) / n), ia, n_anc], axis=1).astype(np.float32)


def candidate_table(
    comps: Sequence[sp.csr_matrix], term_feats: np.ndarray, has_net: np.ndarray
) -> tuple[pd.DataFrame, np.ndarray]:
    """(features, keys): one row per candidate (protein, term), keys = protein * V + term, sorted."""
    n, v = comps[0].shape
    keys = np.unique(np.concatenate([keys_of(m, v) for m in comps]))
    r, c = keys // v, keys % v
    cols: dict[str, np.ndarray] = {}
    vals = np.stack([value_at(m, keys, v) for m in comps], axis=1)
    for i in range(len(comps)):
        cols[f"s{i}"] = vals[:, i]
        top = np.zeros(n, dtype=np.float32)
        np.maximum.at(top, r, vals[:, i])
        cols[f"rel{i}"] = np.divide(
            vals[:, i], top[r], out=np.zeros(len(keys), dtype=np.float32), where=top[r] > 0
        )
    mx = vals.max(axis=1)
    cols["max"] = mx
    cols["mean"] = vals.mean(axis=1)
    cols["support"] = (vals > 0).sum(axis=1).astype(np.float32)
    order = np.lexsort((-mx, r))  # best candidate first within a protein
    rank = np.empty(len(keys), dtype=np.float32)
    first = np.r_[0, np.flatnonzero(np.diff(r[order])) + 1]
    sizes = np.diff(np.r_[first, len(keys)])
    rank[order] = np.arange(len(keys)) - np.repeat(first, sizes)
    cols["rank"] = rank
    ptop = np.zeros(n, dtype=np.float32)
    np.maximum.at(ptop, r, mx)
    cols["max_rel"] = np.divide(mx, ptop[r], out=np.zeros(len(keys), dtype=np.float32), where=ptop[r] > 0)
    cols["n_cand"] = np.bincount(r, minlength=n).astype(np.float32)[r]
    cols["log_freq"], cols["ia"], cols["depth"] = term_feats[c, 0], term_feats[c, 1], term_feats[c, 2]
    cols["has_net"] = has_net[r].astype(np.float32)
    return pd.DataFrame(cols), keys


def labels_at(y: sp.csr_matrix, keys: np.ndarray) -> np.ndarray:
    return (value_at(y, keys, y.shape[1]) > 0).astype(np.int8)


def make_model(seed: int = 0, max_iter: int = 120):
    from sklearn.ensemble import HistGradientBoostingClassifier

    return HistGradientBoostingClassifier(
        max_iter=max_iter, learning_rate=0.1, max_leaf_nodes=48, min_samples_leaf=100, l2_regularization=1.0,
        early_stopping=False, random_state=seed,
    )  # fmt: skip


def scores_to_sparse(keys: np.ndarray, p: np.ndarray, shape: tuple[int, int]) -> sp.csr_matrix:
    v = shape[1]
    return sp.csr_matrix((p.astype(np.float32), (keys // v, keys % v)), shape=shape)


def propagate_up(dense: np.ndarray, parents: list[list[int]], order: np.ndarray) -> np.ndarray:
    """Maximum over descendants: children before parents (``order`` leaves first)."""
    for t in order:
        for p in parents[t]:
            np.maximum(dense[:, p], dense[:, t], out=dense[:, p])
    return dense


def write_scores(
    path: Path, accessions: list[str], per_aspect: dict[str, sp.csr_matrix], terms: dict[str, list[str]], ontos: dict, chunk: int = 1000,
    max_terms: int = MAX_TERMS,
) -> None:  # fmt: skip
    """Prediction file ``protein term score``: scores propagated up the ontology, the top ``max_terms`` per protein and aspect, > 0."""
    with open(path, "w") as f:
        for lo in range(0, len(accessions), chunk):
            hi = min(lo + chunk, len(accessions))
            dense = {}
            for asp, m in per_aspect.items():
                assert terms[asp] == ontos[asp].ids, "terms_<aspect>.tsv and the ontology disagree"
                dense[asp] = propagate_up(
                    np.asarray(m[lo:hi].todense(), dtype=np.float32), ontos[asp].parents, ontos[asp].order
                )
            for i in range(hi - lo):
                for asp, d in dense.items():
                    row = d[i]
                    k = min(max_terms, len(row))
                    top = np.argpartition(-row, k - 1)[:k]
                    top = top[np.argsort(-row[top], kind="stable")]
                    for j in top:
                        v = round(float(np.clip(row[j], 0.0, 1.0)), 3)
                        if v > 0:
                            f.write(f"{accessions[lo + i]}\t{terms[asp][j]}\t{v:.3f}\n")


def mean_fusion(comps: Sequence[sp.csr_matrix]) -> sp.csr_matrix:
    """The track's fixed fusion (unweighted mean, missing = 0) of sparse component matrices, for comparison with the stacker."""
    out = comps[0].copy().astype(np.float32)
    for m in comps[1:]:
        out = out + m
    return (out / len(comps)).tocsr()
