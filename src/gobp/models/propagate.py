"""Graph propagation of label vectors (B3 label propagation; reused by Correct & Smooth)."""

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from gobp.graph.build import edges_dir


def relation_adjacency(relation: str | list[str], n: int, split: str) -> sp.csr_matrix:
    """Weighted symmetric adjacency of one relation, or the sum over several ("all combined").

    ``split`` selects the graph vintage (sources dated no later than the split's start snapshot / T0).
    """
    rels = [relation] if isinstance(relation, str) else relation
    a = sp.csr_matrix((n, n), dtype=np.float32)
    for r in rels:
        e = pd.read_parquet(edges_dir(split) / f"{r}.parquet")
        m = sp.coo_matrix((e.weight.to_numpy(np.float32), (e.src, e.dst)), shape=(n, n))
        a = a + m + m.T
    return a.tocsr()


def row_normalise(a: sp.csr_matrix) -> sp.csr_matrix:
    deg = np.asarray(a.sum(axis=1)).ravel()
    inv = np.divide(1.0, deg, out=np.zeros_like(deg, dtype=np.float64), where=deg > 0)
    return (sp.diags(inv.astype(np.float32)) @ a).tocsr()


def to_torch_csr(m: sp.csr_matrix) -> torch.Tensor:
    m = m.tocsr().astype(np.float32)
    return torch.sparse_csr_tensor(
        torch.from_numpy(m.indptr.astype(np.int64)),
        torch.from_numpy(m.indices.astype(np.int64)),
        torch.from_numpy(m.data),
        size=m.shape,
    )


def label_propagation_rows(
    s: sp.csr_matrix, y0: sp.csr_matrix, rows: np.ndarray, alphas: tuple[float, ...], iters: int = 10
) -> dict[float, np.ndarray]:
    """Rows ``rows`` of F^T where F^{t+1} = alpha * S F^t + (1 - alpha) * Y0, F^0 = Y0, for every alpha.

    F^T = alpha^T S^T Y0 + (1 - alpha) * sum_{k<T} alpha^k S^k Y0, so S^k restricted to the requested rows is
    iterated once and shared by all alphas (no dense proteins x terms matrix is ever built).
    s: row-normalised (N, N); y0: (N, V). Returns alpha -> (len(rows), V) float32.
    """
    n = s.shape[0]
    s_t = to_torch_csr(s.T.tocsr())  # (M @ S).T = S.T @ M.T
    y_t = to_torch_csr(y0.T.tocsr())  # (V, N)
    m_t = torch.zeros((n, len(rows)), dtype=torch.float32)  # (S^k)[rows].T, starts at the identity rows
    m_t[torch.from_numpy(rows), torch.arange(len(rows))] = 1.0
    acc = {a: torch.zeros((y0.shape[1], len(rows)), dtype=torch.float32) for a in alphas}
    for k in range(iters + 1):
        if k > 0:
            m_t = torch.sparse.mm(s_t, m_t)
        z = torch.sparse.mm(y_t, m_t)  # (V, len(rows)) = (S^k Y0)[rows].T
        for a in alphas:
            acc[a] += (a**k if k == iters else (1 - a) * a**k) * z
    return {a: v.T.contiguous().numpy() for a, v in acc.items()}


def rescale_per_term(scores: np.ndarray) -> np.ndarray:
    """Divide each term (column) by its maximum over the rows; all-zero terms stay zero."""
    mx = scores.max(axis=0, keepdims=True)
    return np.divide(scores, mx, out=np.zeros_like(scores), where=mx > 0)


def sym_normalise(a: sp.csr_matrix) -> sp.csr_matrix:
    """D^-1/2 A D^-1/2 (Correct & Smooth uses the symmetric normalisation)."""
    deg = np.asarray(a.sum(axis=1)).ravel()
    inv = np.divide(1.0, np.sqrt(deg), out=np.zeros_like(deg, dtype=np.float64), where=deg > 0).astype(
        np.float32
    )
    d = sp.diags(inv)
    return (d @ a @ d).tocsr()


def _propagate(s: torch.Tensor, f0: torch.Tensor, alpha: float, iters: int) -> torch.Tensor:
    f = f0
    for _ in range(iters):
        f = alpha * torch.sparse.mm(s, f) + (1 - alpha) * f0
    return f


def correct_and_smooth(
    h_all: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    y0: sp.csr_matrix,
    train_mask: np.ndarray,
    s: sp.csr_matrix,
    combos: list[tuple[float, float, float]],
    rows: np.ndarray,
    iters: int = 10,
    chunk: int = 2000,
) -> dict[tuple[float, float, float], np.ndarray]:
    """Correct & Smooth (Huang et al. 2021) on a linear-head model, computed in chunks of terms.

    Correct: residuals Y - Z on training nodes are smoothed over the graph and added with a fixed scale
    (autoscale needs the L1 norm over *all* terms, which a term-chunked computation does not have). Smooth:
    training rows are reset to their labels and the corrected scores are smoothed again.
    combos: (alpha_correct, alpha_smooth, scale). Returns combo -> (len(rows), V) scores.
    """
    n, n_terms = y0.shape
    s_t = to_torch_csr(s)
    train = torch.from_numpy(train_mask)
    out = {c: np.zeros((len(rows), n_terms), dtype=np.float32) for c in combos}
    y_csc = y0.tocsc()
    for c0 in range(0, n_terms, chunk):
        c1 = min(c0 + chunk, n_terms)
        z = torch.sigmoid(h_all @ weight[c0:c1].T + bias[c0:c1])
        y = torch.from_numpy(y_csc[:, c0:c1].toarray().astype(np.float32))
        e0 = torch.zeros_like(z)
        e0[train] = y[train] - z[train]
        smoothed = {}
        for ac in {c[0] for c in combos}:
            smoothed[ac] = _propagate(s_t, e0, ac, iters)
        for ac, as_, scale in combos:
            zc = (z + scale * smoothed[ac]).clamp(0, 1)
            g0 = zc.clone()
            g0[train] = y[train]
            g = _propagate(s_t, g0, as_, iters).clamp(0, 1)
            out[(ac, as_, scale)][:, c0:c1] = g[torch.from_numpy(rows)].numpy()
    return out
