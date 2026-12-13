"""ProtBoost's GO-graph stacker: one graph per protein over the GO terms of an aspect, node features from the components.

ProtBoost (CAFA5 rank 2) stacks its base models with a graph network over GO: every (protein, term) is a node, its features are each
model's score, two hierarchy-propagated versions of it and a missing flag, plus the electronic-annotation feature and a learned term
embedding; directed, reverse and pooled GO convolutions turn them into one probability per node. This module is that design on the
track's out-of-fold components:

* nodes: the terms of the aspect with at least ``min_count`` training proteins, closed under ancestors (``NodeSet``); the rest keep
  the gradient-boosting stacker's score (``gostack``);
* node features per component: logit of the score, logit of the max over the term and its descendants, logit of the min over the
  term and its scored ancestors, and a present flag (the components keep their top 200 terms); the non-experimental GOA features
  (any, IEA, homology, phylogenetic, author, curator, log count); the term's log frequency, IA and depth; a learned 8-d embedding;
* layers: ``h <- LN(h + drop(gelu(W_self h + W_par mean_parents(h) + W_chi mean_children(h) + W_max max_children(h))))``, 3 layers;
* loss: binary cross-entropy over all nodes of every protein (labels propagated), AdamW, early stopping on 5% of the proteins.

Torch is imported inside the functions, so the module imports without it.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from cafa5stack.extensions.hierarchy import Levels, top_k_rows

log = logging.getLogger(__name__)
EV_FEATURES = ("ev_any", "ev_group_iea", "ev_group_homology", "ev_group_phylogenetic", "ev_group_author", "ev_group_curator")
EPS = 1e-4


@dataclass
class StackData:
    """Rows = proteins, columns = the node terms."""

    comps: list[sp.csr_matrix]
    ev: list[sp.csr_matrix]  # EV_FEATURES then log1p(count); empty when no evidence
    y: sp.csr_matrix | None = None

    @property
    def n(self) -> int:
        return self.comps[0].shape[0]

    def take(self, idx: np.ndarray) -> StackData:
        return StackData([m[idx] for m in self.comps], [m[idx] for m in self.ev], None if self.y is None else self.y[idx])


def stack_data(comps: list[sp.spmatrix], ev: dict | None, y: sp.spmatrix | None, nodes: np.ndarray) -> StackData:
    """Restrict full-aspect matrices (proteins x aspect terms) to the node columns."""
    cs = [sp.csr_matrix(m)[:, nodes].tocsr().astype(np.float32) for m in comps]
    evs = []
    if ev is not None:
        evs = [sp.csr_matrix(ev[name])[:, nodes].tocsr().astype(np.float32) for name in EV_FEATURES]
        cnt = sp.csr_matrix(ev["ev_count"])[:, nodes].tocsr().astype(np.float32)
        cnt.data = np.log1p(cnt.data)
        evs.append(cnt)
    yy = None if y is None else (sp.csr_matrix(y)[:, nodes] > 0).astype(np.float32).tocsr()
    return StackData(cs, evs, yy)


def vstack(parts: list[StackData]) -> StackData:
    return StackData(
        [sp.vstack([p.comps[i] for p in parts]).tocsr() for i in range(len(parts[0].comps))],
        [sp.vstack([p.ev[i] for p in parts]).tocsr() for i in range(len(parts[0].ev))],
        None if parts[0].y is None else sp.vstack([p.y for p in parts]).tocsr(),
    )


class NodeSet:
    """The node terms of one aspect (local ids 0..V-1) and their hierarchy."""

    def __init__(self, parents: list[list[int]], closure: sp.spmatrix, counts: np.ndarray, min_count: int):
        seed = np.flatnonzero(counts >= min_count)
        anc = np.unique(sp.csr_matrix(closure)[seed].indices) if len(seed) else np.zeros(0, np.int64)
        self.nodes = np.union1d(seed, anc).astype(np.int64)  # closed under ancestors
        loc = {int(t): i for i, t in enumerate(self.nodes)}
        self.parents = [[loc[p] for p in parents[t] if p in loc] for t in self.nodes]
        self.lv = Levels(self.parents)
        self.v = len(self.nodes)


def _level_edges(groups) -> list[tuple[np.ndarray, np.ndarray]]:
    """(src, dst) per level from ``Levels`` groups."""
    out = []
    for s, uniq, starts in groups:
        sizes = np.diff(np.r_[starts, len(s)])
        out.append((s, np.repeat(uniq, sizes)))
    return out


class Graph:
    """The node hierarchy on the device: level-wise edges for the propagated features, mean / max operators for the layers."""

    def __init__(self, ns: NodeSet, device):
        import torch

        dev = torch.device(device)
        t = lambda a: torch.from_numpy(np.asarray(a, dtype=np.int64)).to(dev)  # noqa: E731
        self.up = [(t(s), t(d)) for s, d in _level_edges(ns.lv.up)]
        self.down = [(t(s), t(d)) for s, d in _level_edges(ns.lv.down)]
        ec, ep, v = ns.lv.ec, ns.lv.ep, ns.v
        self.ec, self.ep, self.v = t(ec), t(ep), v

        def mean_op(dst, src):
            deg = np.bincount(dst, minlength=v).astype(np.float32)
            w = 1.0 / np.maximum(deg[dst], 1.0)
            idx = torch.from_numpy(np.vstack([dst, src]).astype(np.int64))
            return torch.sparse_coo_tensor(idx, torch.from_numpy(w), (v, v)).coalesce().to(dev)

        self.par_mean = mean_op(ec, ep)  # a term receives the mean of its parents
        self.chi_mean = mean_op(ep, ec)  # a term receives the mean of its children

    def propagate(self, s):
        """(B, V, C) scores -> (max over self + descendants, min over self + scored ancestors), no gradient."""
        import torch

        with torch.no_grad():
            up = s.clone()
            for src, dst in self.up:
                idx = dst.view(1, -1, 1).expand(s.shape[0], -1, s.shape[2])
                up.scatter_reduce_(1, idx, up[:, src], reduce="amax", include_self=True)
            scored = s > 0
            dn = torch.where(scored, s, torch.full_like(s, float("inf")))
            for src, dst in self.down:
                idx = dst.view(1, -1, 1).expand(s.shape[0], -1, s.shape[2])
                dn.scatter_reduce_(1, idx, dn[:, src], reduce="amin", include_self=True)
            dn = torch.where(scored, dn, torch.zeros_like(s))
        return up, dn


def make_net(f_in: int, n_nodes: int, hid: int = 64, layers: int = 3, emb: int = 8, dropout: float = 0.1):
    import torch
    import torch.nn.functional as F
    from torch import nn

    class GoStackNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(n_nodes, emb)
            nn.init.normal_(self.emb.weight, std=0.1)
            self.inp = nn.Linear(f_in + emb, hid)
            self.w_self = nn.ModuleList([nn.Linear(hid, hid) for _ in range(layers)])
            self.w_par = nn.ModuleList([nn.Linear(hid, hid, bias=False) for _ in range(layers)])
            self.w_chi = nn.ModuleList([nn.Linear(hid, hid, bias=False) for _ in range(layers)])
            self.w_max = nn.ModuleList([nn.Linear(hid, hid, bias=False) for _ in range(layers)])
            self.norm = nn.ModuleList([nn.LayerNorm(hid) for _ in range(layers)])
            self.out = nn.Linear(hid, 1)
            self.drop = nn.Dropout(dropout)

        def forward(self, x, g: Graph):
            b, v, _ = x.shape
            h = F.gelu(self.inp(torch.cat([x, self.emb.weight.unsqueeze(0).expand(b, -1, -1)], dim=-1)))

            def spmm(a, z):  # (V x V) sparse times every protein's (V x H) block
                hh = z.shape[-1]
                return torch.sparse.mm(a, z.permute(1, 0, 2).reshape(v, b * hh)).reshape(v, b, hh).permute(1, 0, 2)

            for ws, wp, wc, wm, nm in zip(self.w_self, self.w_par, self.w_chi, self.w_max, self.norm):
                idx = g.ep.view(1, -1, 1).expand(b, -1, h.shape[-1])
                mx = torch.zeros_like(h).scatter_reduce(1, idx, h[:, g.ec], reduce="amax", include_self=False)
                m = ws(h) + wp(spmm(g.par_mean, h)) + wc(spmm(g.chi_mean, h)) + wm(mx)
                h = nm(h + self.drop(F.gelu(m)))
            return self.out(h).squeeze(-1)

    return GoStackNet()


def features(d: StackData, rows: np.ndarray, static, g: Graph, device):
    """(B, V, F) node features of the proteins ``rows`` of ``d``; ``static`` (V x 3) term features on the device."""
    import torch

    dev = torch.device(device)
    s = torch.from_numpy(np.stack([m[rows].toarray() for m in d.comps], axis=-1)).to(dev)
    up, dn = g.propagate(s)
    lg = lambda z: torch.logit(z.clamp(EPS, 1 - EPS))  # noqa: E731
    parts = [lg(s), lg(up), lg(dn), (s > 0).float()]
    if d.ev:
        parts.append(torch.from_numpy(np.stack([m[rows].toarray() for m in d.ev], axis=-1)).to(dev))
    parts.append(static.unsqueeze(0).expand(len(rows), -1, -1))
    return torch.cat(parts, dim=-1)


def n_features(n_comps: int, n_ev: int) -> int:
    return 4 * n_comps + n_ev + 3


def fit(train: StackData, static_np: np.ndarray, ns: NodeSet, device, seed: int = 0, batch: int = 32, max_epochs: int = 8,
        patience: int = 2, lr: float = 2e-3, hid: int = 64, layers: int = 3):  # fmt: skip
    """Train on ``train`` (5% held out for early stopping). Returns (model, graph, static tensor, history)."""
    import torch
    import torch.nn.functional as F

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = torch.device(device)
    g = Graph(ns, dev)
    static = torch.from_numpy(static_np.astype(np.float32)).to(dev)
    model = make_net(n_features(len(train.comps), len(train.ev)), ns.v, hid, layers).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    order = rng.permutation(train.n)
    n_val = max(1, len(order) // 20)
    val, tr = np.sort(order[:n_val]), order[n_val:]

    def loss_of(rows):
        x = features(train, rows, static, g, dev)
        y = torch.from_numpy(train.y[rows].toarray()).to(dev)
        return F.binary_cross_entropy_with_logits(model(x, g), y)

    best, best_state, bad, hist = np.inf, None, 0, []
    for epoch in range(1, max_epochs + 1):
        t0 = time.time()
        model.train()
        tr = rng.permutation(tr)
        tot, nb = 0.0, 0
        for i in range(0, len(tr), batch):
            loss = loss_of(np.sort(tr[i : i + batch]))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot, nb = tot + loss.item(), nb + 1
        model.eval()
        with torch.no_grad():
            parts = [(loss_of(val[i : i + batch]).item(), len(val[i : i + batch])) for i in range(0, len(val), batch)]
        v = sum(a * b for a, b in parts) / max(sum(b for _, b in parts), 1)
        hist.append((tot / max(nb, 1), v))
        log.info("  GO-graph stacker epoch %d: train %.5f held-out %.5f (%.0fs)", epoch, tot / max(nb, 1), v, time.time() - t0)
        if v < best - 1e-6 or best_state is None:
            best, bad = min(v, best), 0
            best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, g, static, hist


def predict(models, d: StackData, g: Graph, static, device, batch: int = 64, keep: int = 500) -> sp.csr_matrix:
    """Mean sigmoid over ``models``, (proteins x nodes), the ``keep`` best nodes per protein."""
    import torch

    models = models if isinstance(models, (list, tuple)) else [models]
    parts = []
    with torch.no_grad():
        for i in range(0, d.n, batch):
            rows = np.arange(i, min(i + batch, d.n))
            x = features(d, rows, static, g, device)
            p = sum(torch.sigmoid(m(x, g)) for m in models) / len(models)
            parts.append(top_k_rows(p.cpu().numpy().astype(np.float32), keep))
    return sp.vstack(parts).tocsr()


def to_full(nodes_scores: sp.csr_matrix, nodes: np.ndarray, fallback: sp.csr_matrix) -> sp.csr_matrix:
    """(proteins x all aspect terms): the GO-graph scores on the node terms, ``fallback`` everywhere else."""
    v = fallback.shape[1]
    coo = nodes_scores.tocoo()
    g = sp.csr_matrix((coo.data, (coo.row, nodes[coo.col])), shape=(nodes_scores.shape[0], v))
    keep = np.ones(v, dtype=np.float32)
    keep[nodes] = 0.0
    rest = (sp.csr_matrix(fallback) @ sp.diags(keep)).tocsr()
    rest.eliminate_zeros()
    return (g + rest).tocsr()
