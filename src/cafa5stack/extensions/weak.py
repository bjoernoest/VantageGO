"""Weak labels for the zero-shot model (v4): CAFA5-era non-experimental GO annotations as inputs and as masked targets.

numpy / scipy only, so the masks and alignments are tested without torch or the cluster data.

The annotations are the ones ``cafa5stack.extensions.evidence`` builds from GOA release 216 (rows dated no later than the
CAFA5 deadline, NOT rows dropped): propagated presence per evidence group, aligned with ``ctx.terms[aspect]``. They exist
for the training proteins and for the evaluation proteins alike, so they are inputs in the CAFA sense, like InterPro.
Experimental labels are never read here.

Three uses, each switched on separately in ``zero_shot`` (``--weak``, ``--weak-nbr``, ``--weak-input``, ``--weak-aux``):

* **cell features**: per group, 1 where the protein has a weak annotation on (or below) the scored term. The model adds
  them to the logit with one learned weight per group and aspect, shared by all terms, so the weight carries over to terms
  without training proteins;
* **neighbour features**: the share of a protein's STRING neighbours with a weak annotation on the term (the protein
  itself excluded), per graph;
* **annotation input** (masked annotation modelling): the protein's most specific weak terms, all three aspects, enter its
  first layer as the mean of their term embeddings. During training a share of the entries is dropped, and for a share of
  the batch every weak entry of the scored aspect is hidden; those proteins' weak labels of the aspect are then targets of
  an auxiliary loss (BERT-style: hide, then predict what was hidden). Terms without training proteins get a training
  signal through it whenever they have weak annotations.

The phylogenetic group (IBA) is inferred from experimentally annotated members of a gene family, which can include the
protein itself, so its out-of-fold gain can overstate the gain on new proteins; ``--weak iea`` is the clean check.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

GROUPS = ("iea", "homology", "phylogenetic")
ASPECTS = ("BPO", "MFO", "CCO")


def parse_groups(s: str | None) -> tuple[str, ...]:
    """'iea,homology' -> ('iea', 'homology'); 'all' -> every group; '' or None -> ()."""
    if not s:
        return ()
    if s.strip() == "all":
        return GROUPS
    out = tuple(g.strip() for g in s.split(",") if g.strip())
    bad = [g for g in out if g not in GROUPS]
    if bad:
        raise ValueError(f"unknown weak-label group(s) {bad}; choose from {GROUPS} or 'all'")
    if len(set(out)) != len(out):
        raise ValueError(f"weak-label group listed twice: {s}")
    return out


def check_config(groups: tuple[str, ...], nbr: bool, inp: bool, aux: float) -> None:
    """The neighbour, input and auxiliary parts need weak labels; the auxiliary loss hides entries of the input."""
    if not groups and (nbr or inp or aux > 0):
        raise ValueError("--weak-nbr, --weak-input and --weak-aux need --weak GROUPS")
    if aux > 0 and not inp:
        raise ValueError("--weak-aux needs --weak-input (it predicts the weak labels hidden from the input)")


def binary(m: sp.spmatrix) -> sp.csr_matrix:
    m = m.tocsr().astype(np.float32)
    m.eliminate_zeros()
    m.data[:] = 1.0
    m.sort_indices()
    return m


def to_scored(m: sp.spmatrix, term_cols: np.ndarray) -> sp.csr_matrix:
    """(proteins x aspect terms) -> (proteins x scored columns): scored column j takes aspect column ``term_cols[j]``;
    a scored column without an aspect column (-1) stays empty."""
    term_cols = np.asarray(term_cols, dtype=np.int64)
    m = binary(m)
    ok = np.flatnonzero(term_cols >= 0)
    sel = sp.csr_matrix(
        (np.ones(len(ok), np.float32), (term_cols[ok], ok)), shape=(m.shape[1], len(term_cols))
    )  # aspect column -> scored column
    return binary(m @ sel)


def any_of(mats: list[sp.csr_matrix]) -> sp.csr_matrix:
    if not mats:
        raise ValueError("no weak-label matrices")
    tot = mats[0].copy()
    for m in mats[1:]:
        tot = tot + m
    return binary(tot)


def aux_eligible(w_any: sp.csr_matrix, min_rows: int) -> np.ndarray:
    """Scored columns with at least ``min_rows`` weakly annotated proteins (targets of the auxiliary loss)."""
    n = np.asarray((w_any > 0).sum(axis=0)).ravel()
    return np.flatnonzero(n >= max(int(min_rows), 1))


def go_space(m: sp.spmatrix, names: list[str], go, aspect: str) -> sp.csr_matrix:
    """(proteins x ``names``) -> (proteins x GO ids), alt ids resolved, terms of other aspects dropped."""
    g = np.array([go.index.get(go.primary(t) or "", -1) for t in names], dtype=np.int64)
    if len(g):
        g[(g >= 0) & (go.aspect[np.maximum(g, 0)] != aspect)] = -1
    m = m.tocoo()
    c = g[m.col] if m.nnz else np.zeros(0, np.int64)
    ok = (c >= 0) & (m.data != 0) if m.nnz else np.zeros(0, bool)
    return binary(
        sp.csr_matrix(
            (np.ones(int(ok.sum()), np.float32), (m.row[ok], c[ok])), shape=(m.shape[0], len(go.ids))
        )
    )


def most_specific(y: sp.spmatrix, closure: sp.spmatrix, chunk: int = 20000) -> sp.csr_matrix:
    """The most specific terms of every row: a term is dropped when another term of the row lies below it."""
    c = closure.tocsr().astype(np.float32)
    strict = (c - sp.diags(c.diagonal())).tocsr()  # [i, j] = 1 iff j is a proper ancestor of i
    strict.eliminate_zeros()
    y = binary(y)
    parts = []
    for i in range(0, y.shape[0], chunk):
        b = y[i : i + chunk]
        above = binary(b @ strict)
        keep = (b - b.multiply(above)).tocsr()
        keep.eliminate_zeros()
        parts.append(keep)
    return binary(sp.vstack(parts)) if parts else sp.csr_matrix(y.shape, dtype=np.float32)


class InputEntries:
    """The (protein, GO term) entries of the annotation input, row-major, with the aspect (0/1/2) of every entry."""

    def __init__(self, m: sp.csr_matrix, go):
        m = binary(m)
        coo = m.tocoo()
        order = np.lexsort((coo.col, coo.row))
        self.rows = coo.row[order].astype(np.int64)
        self.cols = coo.col[order].astype(np.int64)
        asp = np.array([ASPECTS.index(a) if a in ASPECTS else -1 for a in go.aspect], dtype=np.int64)
        self.aspect = asp[self.cols]
        self.shape = m.shape

    def __len__(self) -> int:
        return len(self.rows)

    def keep_mask(self, rng: np.random.Generator | None = None, drop: float = 0.0, hidden_rows=None,
                  hidden_aspect: int | None = None) -> np.ndarray:  # fmt: skip
        """Entries that stay in the input: a random ``drop`` share goes, and every entry of ``hidden_aspect`` of the
        ``hidden_rows`` goes (the proteins whose weak labels of that aspect are the auxiliary targets)."""
        keep = np.ones(len(self.rows), dtype=bool)
        if drop > 0:
            if rng is None:
                raise ValueError("a random drop needs a generator")
            keep &= rng.random(len(self.rows)) >= drop
        if hidden_rows is not None and len(hidden_rows) and hidden_aspect is not None:
            hide = np.zeros(self.shape[0], dtype=bool)
            hide[np.asarray(hidden_rows, dtype=np.int64)] = True
            keep &= ~(hide[self.rows] & (self.aspect == hidden_aspect))
        return keep

    def weights(self, keep: np.ndarray, shrink: float = 1.0) -> np.ndarray:
        """Weight of every entry in the protein's mean: 1 / (kept entries of the row + shrink), 0 for dropped entries."""
        keep = np.asarray(keep, dtype=bool)
        deg = np.bincount(self.rows[keep], minlength=self.shape[0]).astype(np.float64)
        w = np.where(keep, 1.0 / (deg[self.rows] + shrink), 0.0)
        return w.astype(np.float32)


def aux_columns(
    sub: sp.csr_matrix, cap: int, rng: np.random.Generator, pos_share: float = 0.75
) -> np.ndarray:
    """Columns of the auxiliary loss in one batch: the columns with a positive among the batch rows (at most
    ``pos_share * cap`` of them, drawn at random) and random others up to ``cap``. Sorted, unique."""
    n = sub.shape[1]
    if n == 0 or cap <= 0:
        return np.zeros(0, dtype=np.int64)
    pos = np.unique(sub.tocsr().indices).astype(np.int64)
    k = int(pos_share * cap)
    if len(pos) > k:
        pos = rng.choice(pos, size=k, replace=False)
    rest = max(cap - len(pos), 0)
    neg = rng.choice(n, size=min(rest, n), replace=False) if rest else np.zeros(0, np.int64)
    return np.union1d(pos, neg).astype(np.int64)


def coverage(w_any: sp.csr_matrix, counts: np.ndarray, min_count: int) -> dict:
    """How many scored columns of each rarity have any weak annotation (logged; uses no experimental label)."""
    has = np.asarray((w_any > 0).sum(axis=0)).ravel() > 0
    counts = np.asarray(counts)
    out = {}
    for name, sel in (
        ("zero", counts == 0),
        ("rare", (counts > 0) & (counts < min_count)),
        ("known", counts >= min_count),
    ):
        out[name] = (int((has & sel).sum()), int(sel.sum()))
    return out
