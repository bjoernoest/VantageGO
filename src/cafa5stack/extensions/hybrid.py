"""Hybrid classifier/link-predictor plan and blend helper (BPO first).

The ordinary GNN classifier and the GO-node link predictor fail in different places: the classifier cannot score a
term outside its training columns; the link predictor scores every term but is less accurate overall (0.4928 vs
0.4384). This module implements the *combination* without touching either frozen model:

1. Keep the classifier's scores for terms with >= ``min_count`` training proteins.
2. For rare terms (below ``min_count``), use the link predictor's score, calibrated on OOF data with a single
   logistic map per aspect: ``p = sigmoid(a * logit(score) + b)``.
3. Tune one rare-term weight ``w`` on OOF BPO wFmax (and independently on MFO/CCO), with a regularization that
   sends ``w`` to 0 unless the improvement is clear. The blended scores are written as ordinary sparse matrices
   and can be fed to the stacker as a component.

The rare-term calibration is deliberately per aspect, not per taxon: rare-term counts are too small for a
per-taxon fit. The per-taxon calibration test is implemented separately in ``calibration.py``.

    python -m cafa5stack.extensions.hybrid fit --fold 0
    python -m cafa5stack.extensions.hybrid apply
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from cafa5stack.extensions import ASPECTS, DATA, PRIMARY_ASPECT, REPORTS

log = logging.getLogger(__name__)
WEIGHT_GRID = (0.0, 0.1, 0.2, 0.35, 0.5, 0.7, 1.0)
MIN_COUNT = 5


@dataclass
class Calibrator:
    a: float
    b: float

    def apply(self, score: np.ndarray) -> np.ndarray:
        s = np.clip(score, 1e-6, 1 - 1e-6)
        z = self.a * np.log(s / (1 - s)) + self.b
        return 1.0 / (1.0 + np.exp(-z))


def fit_calibrator(scores: sp.csr_matrix, labels: sp.csr_matrix, mask: np.ndarray) -> Calibrator:
    """Logistic calibration of link-predictor scores on ``mask`` (the rare terms).

    ``scores`` and ``labels`` are aligned (proteins x terms); only the columns in ``mask`` are used.
    """
    from sklearn.linear_model import LogisticRegression

    cols = np.flatnonzero(mask)
    if len(cols) == 0:
        return Calibrator(1.0, 0.0)
    s = scores[:, cols].tocoo()
    y = labels[:, cols]
    x = np.zeros((s.shape[0], len(cols)), dtype=np.float64)
    x[s.row, s.col] = s.data
    y_dense = np.asarray(y.todense())
    keep_rows = np.flatnonzero((x > 0).any(axis=1))
    if len(keep_rows) == 0:
        return Calibrator(1.0, 0.0)
    x = np.clip(x[keep_rows], 1e-6, 1 - 1e-6)
    target = y_dense[keep_rows]
    lr = LogisticRegression(C=1.0, max_iter=200)
    lr.fit(x.reshape(-1, 1), target.reshape(-1))
    return Calibrator(float(lr.coef_[0, 0]), float(lr.intercept_[0]))


def blend(
    linear: sp.csr_matrix,
    link: sp.csr_matrix,
    rare: np.ndarray,
    calibrator: Calibrator,
    weight: float,
) -> sp.csr_matrix:
    """Classifier scores on common terms, calibrated link scores on rare terms, weighted by ``weight``."""
    linear = linear.tocsr().astype(np.float32)
    if weight <= 0:
        return linear
    rare_cols = np.flatnonzero(rare)
    if len(rare_cols) == 0:
        return linear
    link = link.tocsr().astype(np.float32)
    coo = link[:, rare_cols].tocoo()
    calibrated = calibrator.apply(coo.data.astype(np.float64)).astype(np.float32) * weight
    add = sp.csr_matrix(
        (calibrated, (coo.row, coo.col)), shape=(linear.shape[0], len(rare_cols))
    )
    rare_full = sp.csr_matrix(
        (add.data, (add.tocoo().row, rare_cols[add.tocoo().col])), shape=linear.shape
    )
    return (linear + rare_full).tocsr()


def choose_weight(
    linear: sp.csr_matrix,
    link: sp.csr_matrix,
    rare: np.ndarray,
    calibrator: Calibrator,
    cell,
    terms: list[str],
    weights=WEIGHT_GRID,
) -> tuple[float, dict[float, float]]:
    """OOF wFmax of the blended model for a grid of rare-term weights; BPO is the default selection target."""
    from cafa5stack import metrics

    scores: dict[float, float] = {}
    for w in weights:
        m = blend(linear, link, rare, calibrator, w)
        cn = metrics.counts_from_matrix(cell, metrics.scores_matrix(cell, m, terms))
        scores[float(w)] = float(metrics.wfmax(cn))
    best = max(scores, key=lambda w: scores[w])
    # Regularize: prefer no rare terms unless the gain over w=0 is material.
    base = scores.get(0.0, -np.inf)
    if best == 0.0 or scores[best] < base + 0.001:
        best = 0.0
    return float(best), scores


def run_fold(f: int, aspects=ASPECTS, grid=WEIGHT_GRID) -> dict:
    """One fold: calibrate on the other folds, blend this fold, write the chosen matrices."""
    from cafa5 import EVAL
    from cafa5stack import metrics
    from cafa5stack.oof import load_ctx

    ctx = load_ctx()
    ontos = metrics.load_ontologies(EVAL / "go-basic.obo", EVAL / "IA_t0.tsv")
    from cafa5stack.oof import load

    linear = load("gnn", f)
    link = load("gnn_go", f)
    acc = (DATA.parent / "oof" / f"rows_fold{f}.txt").read_text().split()
    rows = np.array([ctx.row[a] for a in acc])
    chosen: dict[str, dict] = {}
    out: dict[str, sp.csr_matrix] = {}
    for asp in aspects:
        counts = np.asarray(ctx.labels[asp][np.flatnonzero(ctx.proteins.is_train.to_numpy())].sum(axis=0)).ravel()
        rare = counts < MIN_COUNT
        # calibrate on the other folds' OOF scores (not on this fold's ground truth)
        other_s, other_y = [], []
        for g in range(5):
            if g == f:
                continue
            other_acc = (DATA.parent / "oof" / f"rows_fold{g}.txt").read_text().split()
            other_rows = np.array([ctx.row[a] for a in other_acc])
            other_s.append(load("gnn_go", g)[asp][other_rows])
            other_y.append(ctx.labels[asp][other_rows])
        cal = fit_calibrator(sp.vstack(other_s), sp.vstack(other_y), rare)
        coo = ctx.labels[asp][rows].tocoo()
        terms_arr = np.array(ctx.terms[asp])
        pairs = __import__("pandas").DataFrame(
            {"p": np.array(acc)[coo.row], "t": terms_arr[coo.col]}
        )
        cell = metrics.make_cell(asp, ontos[asp], pairs, None)
        pos = {a: i for i, a in enumerate(acc)}
        order = [pos[p] for p in cell.proteins]
        weight, table = choose_weight(linear[asp][order], link[asp][order], rare, cal, cell, ctx.terms[asp], grid)
        out[asp] = blend(linear[asp], link[asp], rare, cal, weight)
        chosen[asp] = {"weight": weight, "calibrator": [cal.a, cal.b], "wfmax": table, "rare_terms": int(rare.sum())}
        log.info("hybrid %s fold %d: weight %.2f (BPO first)", asp, f, weight)
    root = DATA / "oof" / "hybrid"
    root.mkdir(parents=True, exist_ok=True)
    for asp, m in out.items():
        sp.save_npz(root / f"fold{f}_{asp}.npz", m.tocsr())
    (root / f"fold{f}.json").write_text(json.dumps(chosen, indent=1) + "\n")
    return chosen


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["fit"])
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--aspects", nargs="+", default=list(ASPECTS))
    a = ap.parse_args(argv)
    run_fold(a.fold, tuple(a.aspects))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())