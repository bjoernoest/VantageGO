"""Profile-similarity relations (E47; DECISIONS.md 2026-11-15): proteins that share interaction partners.

A raw interaction edge says "A and B interact"; these relations say "A and B interact with the same proteins".
For genetic interactions that is the functional signal (genes of one pathway have similar interaction profiles
and often no direct interaction); for physical interactions it links members of one complex that were never
tested against each other.

* ``gi_profile``: similarity of the BioGRID genetic-interaction partners (``gi_biogrid``).
* ``ppi_profile``: similarity of the physical partners (``ppi_biogrid`` and ``ppi_string_exp`` at or above
  ``profile.string_min``; the weak STRING edges would make every pair share partners).

Similarity of two proteins = cosine of their partner vectors (0/1 over the union of the sources), each
partner weighted by its inverse document frequency log(N / degree), so a shared hub counts little and a
shared specific partner counts much. A pair needs ``min_shared`` common partners and a similarity of at
least ``min_sim``; every protein keeps its ``top_k`` best pairs before the usual degree cap. Built from
the raw (uncapped) interaction tables of one graph vintage, so rules L1 and L2 hold exactly as for their
sources, and the sources never cross species, so neither do these relations.
"""

import numpy as np
import pandas as pd
import scipy.sparse as sp

from gobp.graph.sources import canonical_edges

# relation -> (source relations, uses the STRING cutoff)
PROFILE_SOURCES: dict[str, tuple[str, ...]] = {
    "gi_profile": ("gi_biogrid",),
    "ppi_profile": ("ppi_biogrid", "ppi_string_exp"),
}
PROFILE_RELATIONS = tuple(PROFILE_SOURCES)
STRING_SOURCES = ("ppi_string_exp",)
DEFAULTS = {"min_shared": 2, "min_sim": 0.1, "top_k": 30, "string_min": 400}
EMPTY = canonical_edges(np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.float32))


def partner_matrix(tables: list[pd.DataFrame], n: int) -> sp.csr_matrix:
    """Binary symmetric (n, n) matrix: 1 where two proteins interact in any of the edge tables."""
    a = np.concatenate([t.src.to_numpy(np.int64) for t in tables]) if tables else np.zeros(0, np.int64)
    b = np.concatenate([t.dst.to_numpy(np.int64) for t in tables]) if tables else np.zeros(0, np.int64)
    m = sp.coo_matrix((np.ones(2 * len(a), np.float32), (np.r_[a, b], np.r_[b, a])), shape=(n, n)).tocsr()
    m.data[:] = 1.0  # duplicates were summed
    m.setdiag(0)
    m.eliminate_zeros()
    return m


def profile_similarity(
    adj: sp.csr_matrix, min_shared: int = 2, min_sim: float = 0.1, top_k: int = 30, chunk: int = 2000
) -> pd.DataFrame:
    """Undirected edge table of the idf-weighted cosine similarity of the rows of a binary partner matrix."""
    n = adj.shape[0]
    deg = np.asarray(adj.sum(axis=0)).ravel()
    n_active = int((deg > 0).sum())
    if n_active < 3:
        return EMPTY.copy()
    idf = np.zeros(n, dtype=np.float64)
    idf[deg > 0] = np.log(n_active / deg[deg > 0])  # a partner of every protein carries no information
    w = (adj @ sp.diags(idf)).tocsr()
    norm = np.sqrt(np.asarray(w.multiply(w).sum(axis=1)).ravel())
    inv = np.divide(1.0, norm, out=np.zeros_like(norm), where=norm > 0)
    w = (sp.diags(inv) @ w).tocsr()
    wt, at = w.T.tocsr(), adj.T.tocsr()
    src, dst, val = [], [], []
    for i in range(0, n, chunk):
        rows = np.flatnonzero(norm[i : i + chunk] > 0) + i
        if not len(rows):
            continue
        sim = (w[rows] @ wt).tocoo()
        shared = (adj[rows] @ at).tocsr()
        r, c, v = rows[sim.row], sim.col, sim.data
        ok = (r != c) & (v >= min_sim)
        r, c, v = r[ok], c[ok], v[ok]
        got = shared[np.searchsorted(rows, r), c]  # np.matrix or, in some scipy versions, a sparse matrix
        got = got.toarray() if sp.issparse(got) else np.asarray(got)
        ok = got.ravel() >= min_shared
        r, c, v = r[ok], c[ok], v[ok]
        order = np.lexsort((c, -v, r))  # per row: best first, ties by the smaller partner index
        r, c, v = r[order], c[order], v[order]
        start = np.searchsorted(r, r)  # first position of each row's block
        keep = (np.arange(len(r)) - start) < top_k
        src.append(r[keep])
        dst.append(c[keep])
        val.append(v[keep])
    if not src:
        return EMPTY.copy()
    weight = np.minimum(np.concatenate(val), 1.0).astype(np.float32)
    return canonical_edges(np.concatenate(src), np.concatenate(dst), weight)


def build_profiles(
    edges: dict[str, pd.DataFrame], n: int, cfg: dict | None = None, hide: np.ndarray | None = None
) -> dict[str, pd.DataFrame]:
    """The profile relations from raw interaction edge tables (STRING weights are score / 1000).

    ``cfg``: the ``profile`` block of ``graph.yaml`` (``DEFAULTS`` when absent). ``hide`` (bool per protein)
    removes those proteins' interactions first, so nothing derived from a hidden network survives."""
    p = {**DEFAULTS, **(cfg or {})}
    out = {}
    for rel, sources in PROFILE_SOURCES.items():
        tables = []
        for s in sources:
            if s not in edges or not len(edges[s]):
                continue
            t = edges[s]
            if s in STRING_SOURCES:
                t = t[t.weight >= p["string_min"] / 1000 - 1e-6]
            if hide is not None and hide.any():
                t = t[~(hide[t.src.to_numpy()] | hide[t.dst.to_numpy()])]
            tables.append(t)
        out[rel] = profile_similarity(
            partner_matrix(tables, n), int(p["min_shared"]), float(p["min_sim"]), int(p["top_k"])
        )
    return out
