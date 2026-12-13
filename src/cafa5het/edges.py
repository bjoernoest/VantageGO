"""Edges of the heterogeneous CAFA5 graph, and the masks that keep a protein's own labels away from it.

numpy / scipy only, so the leakage tests run without torch or the cluster data.

Annotation edges (protein - GO term) are kept at the **most specific** terms of each protein: a term is dropped when another
term of the same protein lies below it. The ontology layers of the model carry the information upwards, and a protein is not
linked to hundreds of generic ancestors.

Training views (``sample_views``): every training step hides, for each protein of the loss batch, its own experimental edges
in the aspects it is scored on. Half of the batch (``p_nk``) loses all three aspects, as a CAFA5 no-knowledge protein; the rest
loses one aspect and keeps the others, as a limited-knowledge protein (annotated in another aspect at t0). The loss covers the
hidden aspects only, so a label is never visible to the protein that is scored on it.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

ASPECTS = ("BPO", "MFO", "CCO")
EV_GROUPS = ("iea", "homology", "phylogenetic")  # cafa5stack.extensions.evidence groups used as relations


# ------------------------------------------------------------------------------------------ GO columns


def go_columns(names: list[str], go, aspect: str | None = None) -> np.ndarray:
    """GO index of every term name (alt_id resolved); -1 when the term is not current or not of ``aspect``."""
    g = np.array([go.index.get(go.primary(t) or "", -1) for t in names], dtype=np.int64)
    if aspect is not None and len(g):
        g[(g >= 0) & (go.aspect[np.maximum(g, 0)] != aspect)] = -1
    return g


def aspect_index(go) -> np.ndarray:
    """0 / 1 / 2 (BPO / MFO / CCO) per GO term, -1 for anything else."""
    return np.array([ASPECTS.index(a) if a in ASPECTS else -1 for a in go.aspect], dtype=np.int64)


def to_go_space(m: sp.spmatrix, gcols: np.ndarray, n_go: int) -> sp.csr_matrix:
    """Binary (rows x n_go) matrix: column j of ``m`` moves to GO index ``gcols[j]``; columns with -1 are dropped."""
    m = m.tocoo()
    c = gcols[m.col] if m.nnz else np.zeros(0, np.int64)
    ok = (c >= 0) & (m.data != 0) if m.nnz else np.zeros(0, bool)
    out = sp.csr_matrix((np.ones(int(ok.sum()), np.float32), (m.row[ok], c[ok])), shape=(m.shape[0], n_go))
    out.sum_duplicates()
    out.data[:] = 1.0
    return out


def strict_ancestors(closure: sp.spmatrix) -> sp.csr_matrix:
    """S[i, j] = 1 iff j is a proper ancestor of i (the closure without its diagonal)."""
    c = closure.tocsr().astype(np.float32)
    c = (c - sp.diags(c.diagonal())).tocsr()
    c.eliminate_zeros()
    return c


def leaves(y: sp.spmatrix, closure: sp.spmatrix, chunk: int = 20000) -> sp.csr_matrix:
    """The most specific terms of every row of ``y`` (propagated or not): drop a term when another term of the row is below it."""
    s = strict_ancestors(closure)
    y = y.tocsr().astype(np.float32)
    y.eliminate_zeros()
    y.data[:] = 1.0
    parts = []
    for i in range(0, y.shape[0], chunk):
        b = y[i : i + chunk]
        above = (b @ s).tocsr()  # > 0 where the term is a proper ancestor of a term of the row
        above.data[:] = 1.0
        keep = (b - b.multiply(above)).tocsr()
        keep.eliminate_zeros()
        parts.append(keep)
    out = sp.vstack(parts).tocsr() if parts else sp.csr_matrix(y.shape, dtype=np.float32)
    out.data[:] = 1.0
    out.sort_indices()
    return out


def edge_arrays(m: sp.spmatrix) -> tuple[np.ndarray, np.ndarray]:
    """(row, column) of every stored entry, row-major and sorted."""
    m = m.tocsr()
    m.sort_indices()
    coo = m.tocoo()
    return coo.row.astype(np.int64), coo.col.astype(np.int64)


# ------------------------------------------------------------------------------------------ the edge sets


def experimental_edges(ys: dict, names: dict, go, train: np.ndarray) -> sp.csr_matrix:
    """(proteins x n_go) most specific experimental terms of the training proteins, all three aspects.

    ``ys[asp]``: the propagated label matrix of the aspect (proteins x ``names[asp]``), rows = proteins of the run."""
    n_go = len(go.ids)
    tot = None
    for asp in ASPECTS:
        m = to_go_space(ys[asp], go_columns(names[asp], go, asp), n_go)
        tot = m if tot is None else (tot + m)
    tot = (sp.diags(np.asarray(train, dtype=np.float32)) @ tot).tocsr()
    tot.eliminate_zeros()
    return leaves(tot, go.closure())


def evidence_edges(load, names: dict, go, groups=EV_GROUPS, rows: np.ndarray | None = None) -> dict[str, sp.csr_matrix]:
    """Per evidence group: (proteins x n_go) most specific non-experimental terms.

    ``load(asp)``: the dict of ``cafa5stack.extensions.evidence.load(asp)`` (propagated matrices over ``names[asp]``), read
    one aspect at a time; ``rows``: the protein rows of the run (default: all)."""
    n_go = len(go.ids)
    tot: dict[str, sp.csr_matrix] = {}
    for asp in ASPECTS:
        mats = load(asp)
        cols = go_columns(names[asp], go, asp)
        for grp in groups:
            m = mats[f"ev_group_{grp}"].tocsr()
            if rows is not None:
                m = m[rows]
            m = to_go_space(m, cols, n_go)
            tot[grp] = m if grp not in tot else (tot[grp] + m)
        del mats
    return {grp: leaves(m, go.closure()) for grp, m in tot.items()}


def column_filter(m: sp.csr_matrix, min_rows: int = 2) -> tuple[sp.csr_matrix, np.ndarray]:
    """Keep the columns (InterPro entries) present in at least ``min_rows`` rows; returns (matrix, kept column ids)."""
    m = m.tocsr().astype(np.float32)
    m.data[:] = 1.0
    keep = np.flatnonzero(np.asarray((m > 0).sum(axis=0)).ravel() >= min_rows)
    return m[:, keep].tocsr(), keep


# ------------------------------------------------------------------------------------------ views and masks


def sample_views(ann: np.ndarray, rng: np.random.Generator, p_nk: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Which own aspects each loss protein loses, and which it is scored on.

    ``ann`` (B x 3 bool): annotated in the aspect. Returns (hide, loss), both (B x 3 bool): one random annotated aspect is
    hidden, or (probability ``p_nk``) all three; ``loss = hide & ann``."""
    ann = np.asarray(ann, dtype=bool)
    b = ann.shape[0]
    target = (rng.random((b, 3)) + ann).argmax(axis=1)  # a random annotated aspect (any, if none)
    hide = np.zeros((b, 3), dtype=bool)
    hide[np.arange(b), target] = True
    hide[rng.random(b) < p_nk] = True
    return hide, hide & ann


def visible(edge_rows: np.ndarray, edge_aspect: np.ndarray, hidden: np.ndarray) -> np.ndarray:
    """Edge mask: False for the edges of a (protein, aspect) pair that ``hidden`` (n_proteins x 3 bool) marks."""
    if not len(edge_rows):
        return np.zeros(0, dtype=bool)
    return ~hidden[edge_rows, np.maximum(edge_aspect, 0)] | (edge_aspect < 0)


def mean_weights(rows: np.ndarray, n_rows: int, shrink: float = 1.0) -> np.ndarray:
    """Message weight of every edge: 1 / (degree of its receiving row + shrink) (E45c: few edges, weaker message)."""
    deg = np.bincount(rows, minlength=n_rows).astype(np.float64)
    return (1.0 / (deg[rows] + shrink)).astype(np.float32)
