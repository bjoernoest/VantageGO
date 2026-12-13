"""Adaptive kNN transfer: a per-protein neighbour count, like adaptive RAG's retrieval gate.

The frozen kNN uses k=3 for every protein. Here a query keeps its neighbours whose ProtT5 cosine is within ``delta``
of its best hit, capped at ``max_k`` (always at least one). A distant, unique protein therefore uses few neighbours;
a protein in a dense family uses many. The candidate deltas are evaluated out of fold, and the *chosen* delta for
a fold is selected on the other folds only, so the OOF score is not tuned on its own labels.

    python -m cafa5stack.extensions.adaptive --fold 0       # candidate deltas
    python -m cafa5stack.extensions.adaptive --select-all  # choose one per fold on the other folds

Writes ``data_cafa5stack/ext/oof/knn_adapt/fold<f>_<aspect>.npz`` and ``selection.json``.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp

from cafa5stack.extensions import ASPECTS, OOF

log = logging.getLogger(__name__)
DELTA_GRID = (0.02, 0.05, 0.10, 0.20, 0.40)
MAX_K = 64
CANDIDATES = OOF / "knn_adapt_candidates"
SELECTED = OOF / "knn_adapt"


@dataclass
class Neighbours:
    """Top neighbours of query rows, similarity-sorted; ``index`` holds global protein rows."""

    index: np.ndarray
    similarity: np.ndarray


def normalize(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(min=1e-9)


def top_neighbours(
    query: np.ndarray,
    source: np.ndarray,
    source_rows: np.ndarray,
    query_rows: np.ndarray | None = None,
    max_k: int = MAX_K,
    chunk: int = 128,
) -> Neighbours:
    """Cosine top ``max_k`` source neighbours for every query.

    When query and source are the same matrix, pass matching global ``query_rows`` / ``source_rows`` so a
    protein is not its own neighbour.
    """
    max_k = min(max_k, len(source_rows))
    idx_parts, sim_parts = [], []
    for lo in range(0, len(query), chunk):
        sims = query[lo : lo + chunk] @ source.T
        if query_rows is not None:
            same = np.asarray(query_rows)[lo : lo + chunk, None] == source_rows[None, :]
            sims = np.where(same, -np.inf, sims)
        k = min(max_k, sims.shape[1])
        if k <= 0:
            idx_parts.append(np.zeros((len(sims), 0), dtype=np.int64))
            sim_parts.append(np.zeros((len(sims), 0), dtype=np.float32))
            continue
        part = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        vals = np.take_along_axis(sims, part, axis=1)
        order = np.argsort(-vals, axis=1, kind="stable")
        part, vals = np.take_along_axis(part, order, axis=1), np.take_along_axis(vals, order, axis=1)
        vals = np.where(np.isfinite(vals), vals, 0.0).astype(np.float32)
        idx_parts.append(source_rows[part].astype(np.int64))
        sim_parts.append(vals)
    return Neighbours(np.concatenate(idx_parts), np.concatenate(sim_parts))


def counts_for_delta(nb: Neighbours, delta: float, min_k: int = 1, max_k: int = MAX_K) -> np.ndarray:
    """Neighbours kept per query: those with similarity >= best similarity - ``delta`` (at least ``min_k``)."""
    if nb.index.shape[1] == 0:
        return np.zeros(len(nb.index), dtype=np.int64)
    threshold = nb.similarity[:, :1] - float(delta)
    keep = nb.similarity >= threshold
    keep[:, : min(min_k, keep.shape[1])] = True
    if max_k < keep.shape[1]:
        keep[:, max_k:] = False
    return np.maximum(keep.sum(axis=1), min_k).astype(np.int64)


def weighted_scores(nb: Neighbours, counts: np.ndarray, labels: sp.csr_matrix) -> sp.csr_matrix:
    """Similarity-weighted label transfer with a different neighbour count for every query.

    ``labels`` is aligned with the global rows used in ``nb.index`` (the caller passes the full label matrix).
    Only positive similarities contribute.
    """
    n_query = len(counts)
    n_terms = labels.shape[1]
    if n_query == 0:
        return sp.csr_matrix((0, n_terms), dtype=np.float32)
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    for i, k in enumerate(counts):
        k = int(min(k, nb.index.shape[1]))
        if k <= 0:
            continue
        ix, sim = nb.index[i, :k], nb.similarity[i, :k]
        w = np.clip(sim, 0.0, None)
        if w.sum() <= 0:
            continue
        w = w / w.sum()
        rows.extend([i] * k)
        cols.extend(ix.tolist())
        vals.extend(w.astype(float).tolist())
    if not rows:
        return sp.csr_matrix((n_query, n_terms), dtype=np.float32)
    m = sp.csr_matrix(
        (np.asarray(vals, dtype=np.float32), (np.asarray(rows), np.asarray(cols))),
        shape=(n_query, labels.shape[0]),
    )
    return (m @ labels).tocsr()


def scores_for_delta(
    nb: Neighbours,
    labels: sp.csr_matrix,
    delta: float,
    min_k: int = 1,
    max_k: int = MAX_K,
) -> tuple[sp.csr_matrix, np.ndarray]:
    counts = counts_for_delta(nb, delta, min_k, max_k)
    return weighted_scores(nb, counts, labels), counts


def compute_oof_fold(f: int, max_k: int = MAX_K) -> dict[str, dict[float, sp.csr_matrix]]:
    """All delta candidates for one fold, from the frozen folds/labels/embeddings (no ground truth)."""
    from cafa5stack.oof import embeddings_and_taxa, load_ctx, topk_sparse_matrix

    ctx = load_ctx()
    q = ctx.rows_of(f)
    train = ctx.proteins.is_train.to_numpy() & (ctx.fold != f)
    x, _, _ = embeddings_and_taxa(ctx)
    xn = normalize(x)
    out: dict[str, dict[float, sp.csr_matrix]] = {}
    for asp in ASPECTS:
        source = np.flatnonzero(train & ctx.labelled(asp))
        nb = top_neighbours(xn[q], xn[source], source, max_k=max_k)
        per = {}
        for delta in DELTA_GRID:
            scores, _ = scores_for_delta(nb, ctx.labels[asp], delta, max_k=max_k)
            per[delta] = topk_sparse_matrix(scores)
        out[asp] = per
        log.info("adaptive %s fold %d: %d queries, %d sources", asp, f, len(q), len(source))
    return out


def save_oof_fold(f: int, out: dict[str, dict[float, sp.csr_matrix]]) -> None:
    CANDIDATES.mkdir(parents=True, exist_ok=True)
    for asp, per in out.items():
        for delta, m in per.items():
            sp.save_npz(CANDIDATES / f"fold{f}_{asp}_d{delta:g}.npz", m.tocsr())


def load_candidates(f: int) -> dict[str, dict[float, sp.csr_matrix]]:
    out: dict[str, dict[float, sp.csr_matrix]] = {}
    for asp in ASPECTS:
        per = {}
        for delta in DELTA_GRID:
            p = CANDIDATES / f"fold{f}_{asp}_d{delta:g}.npz"
            if p.exists():
                per[delta] = sp.load_npz(p).tocsr()
        if per:
            out[asp] = per
    return out


def select_delta_for_fold(
    candidates_by_fold: dict[int, dict[str, dict[float, sp.csr_matrix]]],
    f: int,
    ctx,
    asp: str,
    onto,
) -> tuple[float, dict[float, float]]:
    """Choose one delta for fold ``f`` using only the other folds' OOF labels and candidates."""
    from cafa5stack import metrics
    from cafa5stack.run import concat_counts

    counts_by_delta: dict[float, list[metrics.Counts]] = {d: [] for d in DELTA_GRID}
    for g, by_asp in candidates_by_fold.items():
        if g == f or asp not in by_asp:
            continue
        acc = (OOF.parent / "oof" / f"rows_fold{g}.txt").read_text().split()
        rows = np.array([ctx.row[a] for a in acc])
        coo = ctx.labels[asp][rows].tocoo()
        terms = np.array(ctx.terms[asp])
        pairs = pd.DataFrame({"p": np.array(acc)[coo.row], "t": terms[coo.col]})
        cell = metrics.make_cell(asp, onto, pairs, None)
        pos = {a: i for i, a in enumerate(acc)}
        order = [pos[p] for p in cell.proteins]
        for delta, m in by_asp[asp].items():
            if delta in counts_by_delta:
                counts_by_delta[delta].append(
                    metrics.counts_from_matrix(cell, metrics.scores_matrix(cell, m[order], ctx.terms[asp]))
                )
    scores = {
        delta: float(metrics.wfmax(concat_counts(parts)))
        for delta, parts in counts_by_delta.items()
        if parts
    }
    if not scores:
        return DELTA_GRID[1], {}
    return float(max(scores, key=lambda d: scores[d])), scores


def select_all_folds(k: int = 5) -> dict:
    """Select a delta per fold from the other folds, then write the chosen OOF matrices."""
    from cafa5 import EVAL
    from cafa5stack import metrics
    from cafa5stack.oof import load_ctx

    ctx = load_ctx()
    ontos = metrics.load_ontologies(EVAL / "go-basic.obo", EVAL / "IA_t0.tsv")
    candidates = {f: load_candidates(f) for f in range(k)}
    selection: dict[str, dict] = {}
    SELECTED.mkdir(parents=True, exist_ok=True)
    for f in range(k):
        selection[str(f)] = {}
        for asp in ASPECTS:
            delta, scores = select_delta_for_fold(candidates, f, ctx, asp, ontos[asp])
            if asp not in candidates[f]:
                raise FileNotFoundError(f"no adaptive candidates for fold {f} {asp}")
            sp.save_npz(SELECTED / f"fold{f}_{asp}.npz", candidates[f][asp][delta].tocsr())
            selection[str(f)][asp] = {"delta": delta, "other_fold_wfmax": scores}
    (SELECTED / "selection.json").write_text(json.dumps(selection, indent=1) + "\n")
    return selection


def load_selected(f: int) -> dict[str, sp.csr_matrix]:
    out = {}
    for asp in ASPECTS:
        p = SELECTED / f"fold{f}_{asp}.npz"
        if p.exists():
            out[asp] = sp.load_npz(p).tocsr()
    return out


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fold", type=int)
    ap.add_argument("--select-all", action="store_true", help="choose the per-fold delta on the other folds")
    ap.add_argument("--max-k", type=int, default=MAX_K)
    a = ap.parse_args(argv)
    if a.select_all:
        select_all_folds()
    elif a.fold is not None:
        save_oof_fold(a.fold, compute_oof_fold(a.fold, a.max_k))
        log.info("adaptive fold %d candidates written", a.fold)
    else:
        ap.error("give --fold F or --select-all")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
