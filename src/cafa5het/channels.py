"""STRING v11.5 split into its evidence channels, one protein relation each (instead of the combined score).

The combined score mixes evidence of different kinds: physical experiments, curated databases (KEGG, Reactome, BioCyc, GO
complexes), text mining, co-expression and genomic context. As separate relations the model learns one weight matrix (and one
neighbour-label weight per aspect) per channel, relation dropout acts per channel, and the channels can be ablated: the
``database`` and ``textmining`` channels carry curated and literature knowledge, the others are measurements and predictions.

Edge selection per channel, two ways:

* threshold (default): keep the pairs with score >= ``min_score`` (400, like the combined graph);
* ``top_k``: keep the pairs above a low floor (``min_score``, e.g. 150) that are among the ``top_k`` strongest of either protein
  (DeepGraphGO keeps the 30 strongest neighbours). Every protein keeps its best evidence of a weak channel, hubs are capped, and the
  model decides how much a weak edge counts: ``split_bins`` cuts each channel into score bins (e.g. < 400, 400-699, >= 700), one
  learned weight per bin and channel (``cafa5het.model``), so the threshold of each channel is learned instead of fixed.

Groups (a pair's score in a group is the highest of its columns):

    experiments   experimental                          (the source of the shared-partner graph as well)
    database      database
    textmining    textmining
    coexpression  coexpression
    context       neighborhood, fusion, cooccurence     (genomic context; mostly bacteria)
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import scipy.sparse as sp

log = logging.getLogger(__name__)
CHANNEL_GROUPS = {
    "experiments": ("experimental",),
    "database": ("database",),
    "textmining": ("textmining",),
    "coexpression": ("coexpression",),
    "context": ("neighborhood", "fusion", "cooccurence"),
}
COLUMNS = sorted({c for cols in CHANNEL_GROUPS.values() for c in cols})


def parse_groups(spec: str) -> list[str]:
    """'all' or a comma list of CHANNEL_GROUPS keys -> the list, in CHANNEL_GROUPS order."""
    if spec.strip() == "all":
        return list(CHANNEL_GROUPS)
    want = [s.strip() for s in spec.split(",") if s.strip()]
    bad = [s for s in want if s not in CHANNEL_GROUPS]
    if bad:
        raise SystemExit(f"unknown STRING channel group(s) {bad}; choose from {list(CHANNEL_GROUPS)} or 'all'")
    return [g for g in CHANNEL_GROUPS if g in want]


def read_channel_links(taxon: int) -> pd.DataFrame:
    from cafa5.string_net import STRING_DIR, VERSION

    f = STRING_DIR / f"{taxon}.protein.links.detailed.{VERSION}.txt.gz"
    df = pd.read_csv(f, sep=" ", usecols=["protein1", "protein2", *COLUMNS])
    return df[df.protein1 < df.protein2]


def top_k_symmetric(m: sp.spmatrix, k: int) -> sp.csr_matrix:
    """Keep an entry of a symmetric weight matrix when it is among the ``k`` largest of its row or of its column."""
    m = sp.csr_matrix(m, dtype=np.float32)
    m.sum_duplicates()
    coo = m.tocoo()
    order = np.lexsort((-coo.data, coo.row))  # per row, strongest first
    r = coo.row[order]
    first = np.r_[0, np.flatnonzero(np.diff(r)) + 1]
    rank = np.arange(len(r)) - np.repeat(first, np.diff(np.r_[first, len(r)]))
    keep = order[rank < k]
    kept = sp.csr_matrix((coo.data[keep], (coo.row[keep], coo.col[keep])), shape=m.shape)
    return kept.maximum(kept.T).tocsr()


def split_bins(norm: sp.csr_matrix, raw: sp.csr_matrix, cuts: tuple[float, ...]) -> list[sp.csr_matrix]:
    """Cut a normalised adjacency into score bins of the raw weights (same sparsity pattern): [< c1, c1 - c2, ..., >= c_last].
    The bins add up to ``norm``."""
    norm, raw = sp.csr_matrix(norm), sp.csr_matrix(raw)
    norm.sort_indices()
    raw.sort_indices()
    if norm.nnz != raw.nnz or not (np.array_equal(norm.indices, raw.indices) and np.array_equal(norm.indptr, raw.indptr)):
        raise ValueError("norm and raw must share their sparsity pattern (norm = a row scaling of raw)")
    edges = [-np.inf, *cuts, np.inf]
    out = []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        sel = (raw.data >= lo) & (raw.data < hi)
        b = sp.csr_matrix((np.where(sel, norm.data, 0.0).astype(np.float32), norm.indices.copy(), norm.indptr.copy()), shape=norm.shape)
        b.eliminate_zeros()
        out.append(b)
    return out


def build_channels(accessions: list[str], taxa: list[int], groups: list[str], min_score: int = 400,
                   top_k: int = 0) -> tuple[dict, sp.csr_matrix]:  # fmt: skip
    """({group: symmetric float32 adjacency}, experimental adjacency for the shared-partner graph), over the protein index.
    ``top_k`` > 0: ``min_score`` is the floor and each protein keeps its ``top_k`` strongest pairs per group (``top_k_symmetric``);
    the experimental graph of the shared-partner relation keeps the 400 threshold of the frozen track."""
    from cafa5.string_net import STRING_DIR, VERSION, read_aliases

    acc_idx = {a: i for i, a in enumerate(accessions)}
    aset = set(acc_idx)
    n = len(accessions)
    names = list(dict.fromkeys([*groups, "experiments", "_exp400"]))
    parts = {g: ([], [], []) for g in names}
    for t in taxa:
        if not (STRING_DIR / f"{t}.protein.links.detailed.{VERSION}.txt.gz").exists():
            continue
        sid2acc = read_aliases(t, aset)
        links = read_channel_links(t)
        a, b = links.protein1.map(sid2acc).map(acc_idx), links.protein2.map(sid2acc).map(acc_idx)
        ok = (a.notna() & b.notna() & (a != b)).to_numpy()
        av, bv = a.to_numpy(), b.to_numpy()
        for g in names:
            score = links[list(CHANNEL_GROUPS["experiments" if g == "_exp400" else g])].max(axis=1).to_numpy()
            sel = ok & (score >= (400 if g == "_exp400" else min_score))
            r, c, w = parts[g]
            r.append(av[sel].astype(np.int64))
            c.append(bv[sel].astype(np.int64))
            w.append((score[sel] / 1000).astype(np.float32))
    out = {}
    for g, (r, c, w) in parts.items():
        if not r:
            out[g] = sp.csr_matrix((n, n), dtype=np.float32)
            continue
        r, c, w = np.concatenate(r), np.concatenate(c), np.concatenate(w)
        m = sp.coo_matrix((np.r_[w, w], (np.r_[r, c], np.r_[c, r])), shape=(n, n)).tocsr()
        m.sum_duplicates()
        m.data = np.minimum(m.data, 1.0).astype(np.float32)  # a pair seen twice (two STRING ids) is not counted twice
        if top_k > 0 and g != "_exp400":
            m = top_k_symmetric(m, top_k)
        out[g] = m
        log.info("STRING channel %-12s %d edges", g, m.nnz // 2)
    return {g: out[g] for g in groups}, out["_exp400"]
