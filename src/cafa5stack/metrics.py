"""The CAFA-evaluator-PK weighted Fmax, kept per protein so that it can be bootstrapped.

    python -m cafa5stack.metrics check --pred preds.tsv [--setting NK] [--aspect BPO]    # compare with the evaluator's own number

``data_cafa5/vendor/CAFA-evaluator-PK`` (commit e386b08, the one ``cafa5.evaluate`` runs) defines the metric; this module follows
its code and ``tests/test_cafa5stack.py`` compares the two on a small ontology (the evaluator is imported from the vendored copy):

* ground truth: the terms of the eval file, propagated over is_a / part_of ("max"); terms of interest = terms with a parent
  (``-no_orphans``) that are in the toi file; weights = IA, terms with IA 0 are not counted;
* known terms (``-known``): propagated, removed per protein from the terms of interest, so neither the ground truth nor the
  predictions count them;
* predictions: propagated over is_a / part_of with "fill" (a parent that has no score takes the highest score among itself and its
  children; a parent with a score keeps it);
* thresholds ``tau = arange(0.001, 1, 0.001)``; precision of a protein = weighted true positives / weighted predictions at tau,
  averaged over the proteins that have a prediction at tau; recall = weighted true positives / weighted ground truth, averaged over the
  proteins that have ground truth (after the known terms are removed); the proteins averaged over are those with ground truth in a
  term with IA > 0 (as the evaluator does). wFmax = the best F over tau.

A protein's contribution at every threshold is stored (``Counts``), so a bootstrap over proteins, and the difference between two
models on the same proteins, cost one matrix product each.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

log = logging.getLogger(__name__)
TAU = np.arange(0.001, 1, 0.001)
K = len(TAU)


@dataclass
class Onto:
    """One aspect of GO as the evaluator sees it (is_a + part_of, parents of the same namespace)."""

    ids: list[str]
    index: dict[str, int]
    alt: dict[str, str]
    parents: list[list[int]]
    children: list[list[int]]
    closure: sp.csr_matrix  # C[i, j] = 1 iff j is i or an ancestor of i
    order: np.ndarray  # leaves first: every term after all its children
    ia: np.ndarray
    toi: np.ndarray  # terms with a parent that are in the toi file (the evaluator's toi)
    toi_ia: np.ndarray  # toi terms with IA > 0 (the evaluator's toi_ia)

    def local(self, term: str) -> int | None:
        return self.index.get(self.alt.get(term, term))


def read_ia(path: Path) -> dict[str, float]:
    out = {}
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 2:
                out[parts[0]] = float(parts[1])
    return out


def read_toi(path: Path) -> set[str]:
    with open(path) as f:
        return {line.split()[0] for line in f if line.split()}


def load_ontologies(obo: Path, ia_file: Path, toi_file: Path | None = None) -> dict[str, Onto]:
    """{"BPO": Onto, "MFO": Onto, "CCO": Onto}."""
    from cafa5.ontology import THESIS_RELS, GoGraph

    go = GoGraph(obo, THESIS_RELS)
    ia_all = read_ia(ia_file)
    toi_terms = read_toi(toi_file) if toi_file is not None else None
    full = go.closure()
    out = {}
    for asp in ("BPO", "MFO", "CCO"):
        idx = np.flatnonzero(go.aspect == asp)
        loc = {int(g): i for i, g in enumerate(idx)}
        ids = [go.ids[g] for g in idx]
        parents = [[loc[p] for p in go.parents[g] if p in loc] for g in idx]
        children: list[list[int]] = [[] for _ in ids]
        for i, ps in enumerate(parents):
            for p in ps:
                children[p].append(i)
        closure = full[idx][:, idx].tocsr()
        n_anc = np.asarray(closure.sum(axis=1)).ravel()
        order = np.argsort(-n_anc, kind="stable")  # more ancestors = deeper: children before their parents
        ia = np.array([ia_all.get(t, 0.0) for t in ids], dtype=np.float64)
        ia[~np.isfinite(ia)] = 0.0
        in_toi = (
            np.ones(len(ids), dtype=bool)
            if toi_terms is None
            else np.array([t in toi_terms for t in ids], dtype=bool)
        )
        has_parent = np.array([len(p) > 0 for p in parents], dtype=bool)
        alt = {a: t for a, t in go.alt.items() if go.aspect[go.index[t]] == asp}
        out[asp] = Onto(
            ids=ids,
            index={t: i for i, t in enumerate(ids)},
            alt=alt,
            parents=parents,
            children=children,
            closure=closure,
            order=order,
            ia=ia,
            toi=np.flatnonzero(has_parent & in_toi),
            toi_ia=np.flatnonzero(has_parent & in_toi & (ia > 0)),
        )
    return out


def propagate_max(m: np.ndarray, onto: Onto) -> np.ndarray:
    """Ground truth: every ancestor of a term that is 1 is 1 too (the evaluator's mode "max")."""
    out = (sp.csr_matrix(m.astype(np.float32)) @ onto.closure.astype(np.float32)).toarray() > 0
    return out


def propagate_fill(m: np.ndarray, onto: Onto) -> np.ndarray:
    """Predictions, mode "fill": leaves first, a term whose score is 0 takes the maximum over itself and its children."""
    for i in onto.order:
        ch = onto.children[i]
        if not ch:
            continue
        rows = np.flatnonzero(m[:, i] == 0)
        if rows.size:
            m[rows, i] = m[np.ix_(rows, [*ch, i])].max(axis=1)
    return m


def dense_from_pairs(pairs: Iterable[tuple[int, int]], shape: tuple[int, int]) -> np.ndarray:
    m = np.zeros(shape, dtype=bool)
    for r, c in pairs:
        m[r, c] = True
    return m


@dataclass
class Cell:
    """The ground truth of one setting and aspect: the proteins that are evaluated and what counts for them."""

    aspect: str
    onto: Onto
    proteins: list[str]
    gt: np.ndarray  # (proteins x toi_ia) bool, propagated
    known: np.ndarray  # (proteins x toi_ia) bool, propagated (all False when there is none)
    row: dict[str, int]

    @property
    def n_gt(self) -> np.ndarray:
        w = self.onto.ia[self.onto.toi_ia]
        return ((self.gt & ~self.known) * w).sum(axis=1)


def make_cell(
    aspect: str,
    onto: Onto,
    gt_pairs: pd.DataFrame,
    known_pairs: pd.DataFrame | None = None,
) -> Cell:
    """``gt_pairs`` / ``known_pairs``: columns protein, term (any ids; alt ids are resolved, other aspects are ignored)."""

    def matrix(pairs: pd.DataFrame, proteins: dict[str, int]) -> np.ndarray:
        r, c = [], []
        for p, t in zip(pairs.iloc[:, 0], pairs.iloc[:, 1], strict=True):
            j = onto.local(t)
            if j is not None and p in proteins:
                r.append(proteins[p])
                c.append(j)
        m = dense_from_pairs(zip(r, c, strict=True), (len(proteins), len(onto.ids)))
        return propagate_max(m, onto)

    all_p: dict[str, int] = {}
    for p, t in zip(gt_pairs.iloc[:, 0], gt_pairs.iloc[:, 1], strict=True):
        if onto.local(t) is not None and p not in all_p:
            all_p[p] = len(all_p)
    g = matrix(gt_pairs, all_p)
    k = matrix(known_pairs, all_p) if known_pairs is not None and len(known_pairs) else np.zeros_like(g)
    keep = np.flatnonzero(
        g[:, onto.toi_ia].any(axis=1)
    )  # the evaluator keeps proteins with ground truth in toi_ia
    names = list(all_p)
    proteins = [names[i] for i in keep]
    return Cell(
        aspect,
        onto,
        proteins,
        g[np.ix_(keep, onto.toi_ia)],
        k[np.ix_(keep, onto.toi_ia)],
        {p: i for i, p in enumerate(proteins)},
    )


@dataclass
class Counts:
    """Per protein and threshold: precision (0 where nothing is predicted), whether anything is predicted, recall."""

    proteins: list[str]
    prec: np.ndarray  # (n x K) float32
    has: np.ndarray  # (n x K) float32 (0/1)
    rec: np.ndarray  # (n x K) float32
    valid: (
        np.ndarray
    )  # (n,) float32: ground truth left after the known terms (the evaluator's ne counts these)


def scores_matrix(
    cell: Cell,
    scores: dict[str, tuple[np.ndarray, np.ndarray]] | sp.csr_matrix,
    terms: list[str] | None = None,
) -> np.ndarray:
    """Dense (proteins x all aspect terms) float32 scores for the cell's proteins, propagated with "fill".

    ``scores``: {protein: (term indices of the aspect, float64 scores)} or a sparse matrix with rows in ``cell.proteins`` order and columns
    named by ``terms`` (go ids)."""
    onto = cell.onto
    m = np.zeros(
        (len(cell.proteins), len(onto.ids)), dtype=np.float64
    )  # float64 like the evaluator: scores on the threshold grid compare the same
    if isinstance(scores, dict):
        for p, (cols, s) in scores.items():
            i = cell.row.get(p)
            if i is not None:
                m[i, cols] = np.maximum(m[i, cols], s)
    else:
        assert terms is not None
        col = np.array([onto.local(t) if onto.local(t) is not None else -1 for t in terms])
        coo = scores.tocoo()
        ok = col[coo.col] >= 0
        np.maximum.at(m, (coo.row[ok], col[coo.col[ok]]), coo.data[ok].astype(np.float64))
    return propagate_fill(m, onto)


def counts_from_matrix(cell: Cell, m: np.ndarray) -> Counts:
    """``m``: dense propagated scores (proteins x aspect terms), rows in ``cell.proteins`` order."""
    onto = cell.onto
    n = len(cell.proteins)
    t = onto.toi_ia
    w = onto.ia[t]
    sub = m[:, t].astype(np.float64)
    allowed = ~cell.known
    r, c = np.nonzero((sub > 0) & allowed)
    s = sub[r, c]
    b = np.searchsorted(
        TAU, s, side="right"
    )  # number of thresholds <= score: the term counts at thresholds 0..b-1
    wp = w[c]
    wt = wp * cell.gt[r, c]
    flat = r * (K + 1) + b
    hp = np.bincount(flat, weights=wp, minlength=n * (K + 1)).reshape(n, K + 1)
    ht = np.bincount(flat, weights=wt, minlength=n * (K + 1)).reshape(n, K + 1)
    # at threshold k a term counts iff b >= k + 1
    pred_w = np.cumsum(hp[:, ::-1], axis=1)[:, ::-1][:, 1:]
    tp_w = np.cumsum(ht[:, ::-1], axis=1)[:, ::-1][:, 1:]
    n_gt = cell.n_gt
    has = pred_w > 0
    prec = np.divide(tp_w, pred_w, out=np.zeros_like(tp_w), where=has)
    rec = np.divide(tp_w, n_gt[:, None], out=np.zeros_like(tp_w), where=(n_gt > 0)[:, None])
    return Counts(
        cell.proteins,
        prec.astype(np.float32),
        has.astype(np.float32),
        rec.astype(np.float32),
        (n_gt > 0).astype(np.float32),
    )


def fmax_from_sums(prec_sum, n_pred, rec_sum, ne) -> np.ndarray:
    """Best F over thresholds for sums that may carry a leading batch axis (the evaluator's "cafa" normalisation)."""
    pr = np.divide(prec_sum, n_pred, out=np.zeros_like(prec_sum, dtype=np.float64), where=n_pred > 0)
    ne = np.asarray(ne, dtype=np.float64)
    rc = np.divide(
        rec_sum, ne[..., None], out=np.zeros_like(rec_sum, dtype=np.float64), where=ne[..., None] > 0
    )
    d = pr + rc
    f = np.divide(2 * pr * rc, d, out=np.zeros_like(d), where=d > 0)
    return f.max(axis=-1)


def wfmax(cn: Counts) -> float:
    return float(
        fmax_from_sums(
            cn.prec.sum(axis=0, dtype=np.float64),
            cn.has.sum(axis=0, dtype=np.float64),
            cn.rec.sum(axis=0, dtype=np.float64),
            cn.valid.sum(),
        )
    )


def bootstrap_weights(n: int, b: int, seed: int = 0) -> np.ndarray:
    """(b x n) float32 multiplicities of a bootstrap resample of n proteins (shared by the models to compare)."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n, np.full(n, 1.0 / n), size=b).astype(np.float32)


def bootstrap(cn: Counts, w: np.ndarray) -> np.ndarray:
    """wFmax of every resample of ``w``."""
    return fmax_from_sums(w @ cn.prec, w @ cn.has, w @ cn.rec, w @ cn.valid)


def interval(x: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    a = (1 - level) / 2
    return float(np.quantile(x, a)), float(np.quantile(x, 1 - a))


def paired(a: Counts, b: Counts, w: np.ndarray) -> dict[str, float]:
    """Difference a - b on the same proteins: observed, its interval and the share of resamples where a is not better."""
    assert a.proteins == b.proteins, "the two models must be scored on the same proteins in the same order"
    d = bootstrap(a, w) - bootstrap(b, w)
    lo, hi = interval(d)
    return {"diff": wfmax(a) - wfmax(b), "lo": lo, "hi": hi, "p_not_better": float((d <= 0).mean())}


def read_pairs(path: Path, min_cols: int = 2) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", header=None, usecols=range(min_cols), dtype=str, comment=None)


def read_predictions(
    path: Path, cells: dict[str, Cell], chunk: int = 5_000_000
) -> dict[str, dict[str, tuple[np.ndarray, np.ndarray]]]:
    """A prediction file (protein, term, score) -> {aspect: {protein: (term indices, scores)}} for the proteins of the cells."""
    out: dict[str, dict[str, list]] = {a: {} for a in cells}
    for df in pd.read_csv(
        path, sep="\t", header=None, names=["p", "t", "s"], chunksize=chunk, dtype={"p": str, "t": str}
    ):
        df = df[pd.to_numeric(df.s, errors="coerce").notna()]
        for asp, cell in cells.items():
            rows = df[df.p.isin(cell.row)]
            if rows.empty:
                continue
            j = rows.t.map(cell.onto.local)
            ok = j.notna()
            for p, jj, s in zip(rows.p[ok], j[ok].astype(int), rows.s[ok].astype(float), strict=True):
                out[asp].setdefault(p, [[], []])
                out[asp][p][0].append(jj)
                out[asp][p][1].append(s)
    return {
        a: {p: (np.array(v[0]), np.array(v[1], dtype=np.float64)) for p, v in d.items()}
        for a, d in out.items()
    }


def score_cell(cell: Cell, preds: dict[str, tuple[np.ndarray, np.ndarray]]) -> Counts:
    return counts_from_matrix(cell, scores_matrix(cell, preds))
