"""How the GNN uses its neighbours on CAFA5: one hop against two, attention over single neighbours (the thesis's E34) and
term-conditioned neighbour attention as a reranker (the thesis's E44). Variants, contrasts and reading rules are fixed here,
before any of them runs.

    python -m cafa5ctrl.neighbours plan                                      # the plan and the git commit (record it)
    python -m cafa5ctrl.neighbours train --variant gnn_1hop [--seeds 3] [--device cuda]
    python -m cafa5ctrl.neighbours train --variant gnn_e34 --smoke           # --smoke: 2 epochs on one species, nothing scored
    python -m cafa5ctrl.neighbours report [--boot 1000]                      # paired bootstrap of the contrasts below (CPU)

**Why.** The frozen GNN averages each relation's neighbours with fixed STRING weights, two layers deep. Three questions were
never tested on CAFA5: does the second hop matter (only the thesis's E21_L1, one seed on its own validation data, had one
layer: 0.362 against about 0.37 for the two-layer models); can the model learn which neighbours matter for a protein (E34 ran only in the thesis
pipeline, level with its mean-aggregation control); and can it use different neighbours for different terms (E44 never ran:
its base, E38a, needed out-of-fold inputs that were not built).

**Variants** (each trained like the frozen GNN, three seeds, the frozen ``cafa5.gnn.main`` with only its network factory
swapped, so data, relations, labels, relation dropout, optimiser, early stopping and evaluation are the same; each scored once):

| variant              | base                 | change                                                                                     |
|----------------------|----------------------|--------------------------------------------------------------------------------------------|
| ``gnn_1hop``         | ``cafa5.gnn``        | one message-passing layer instead of two: first-degree neighbours only                     |
| ``gnn_e34``          | ``cafa5ext.gnn_att`` | per relation, attention over the single neighbours, q_i.k_j / sqrt(16) + c log w_ij, softmax per protein, times the protein's E45c factor sum w / (sum w + 1); k = 0 and c = 1 at the start, so it starts as ``gnn_att`` exactly |
| ``gnn_rerank``       | ``cafa5.gnn``        | E44: for the protein's top 200 terms, attention over its 30 strongest neighbours with a query from the protein and the term (the term's vector in the output layer); score += gate * MLP([h * e, c * e, c]); gate 0 at the start, so it starts as the GNN |
| ``gnn_rerank_blind`` | ``cafa5.gnn``        | E44b control: the query has no term (protein-specific neighbour weighting)                  |
| ``gnn_rerank_shuffle`` | ``cafa5.gnn``      | E44s control: the query uses another candidate term of the same protein (the score keeps the right one) |

Existing runs used as references: ``gnn`` (reports/cafa5/gnn/gnn_string), ``gnn_empty`` (reports/cafa5ctrl/gnn/gnn_empty),
``gnn_att`` (reports/cafa5ext/gnn/gnn_att). The neighbour-label (guilt-by-association) term is one hop in every variant.

**Contrasts** (paired bootstrap over evaluation proteins, ranking score and every cell; ``report``): see ``CONTRASTS``.

**Reading rules (fixed now).** As ``cafa5ctrl.arch``: a contrast *matters* if its difference exceeds the run-to-run spread
of the unchanged GNN (0.002 ranking score, 0.004 LK BPO) and its paired interval excludes 0. *The second hop matters* if
gnn - gnn_1hop matters; the share of the graph effect that one hop reaches, (gnn_1hop - gnn_empty) / (gnn - gnn_empty), is
reported, not tested. *Attention over single neighbours helps* if gnn_e34 - gnn_att matters and is positive. *The reranker
is term-specific* only if gnn_rerank - gnn matters and is positive AND gnn_rerank - gnn_rerank_blind and gnn_rerank -
gnn_rerank_shuffle both have intervals above 0; if only gnn_rerank_blind - gnn matters, the gain is protein-specific
neighbour weighting. Intervals cover the evaluation proteins, not training noise; both are reported.

Outputs: reports/cafa5ctrl/gnn/nbr_<variant>/ (predictions, cells.tsv, variant.json) and reports/cafa5ctrl/neighbours/
(models.tsv, contrasts.tsv, REPORT.md). Every look at the final ground truth is a line in reports/cafa5ctrl/final_runs.log.
Nothing under src/cafa5, src/cafa5ext, reports/cafa5 or reports/cafa5ext is edited or written.

Memory: ``gnn_e34`` scores every STRING edge in every training step (the frozen GNN runs the whole graph per step). Edge
scores are computed in chunks (``--edge-chunk``) under gradient checkpointing, and the attention-weighted sum has its own
backward (``edge_aggregate``: per-edge gradients in chunks), so the extra memory is a few floats per edge. ``torch.sparse.mm``
with a gradient on the edge weights builds a dense proteins x proteins matrix in its backward (165 GB on CAFA5: the first
gnn_e34 run ran out of memory on an A30); the change gives the same values and gradients. ``gnn_rerank`` runs its candidate
attention in chunks of ``--rows`` proteins, also checkpointed.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import math
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

# variant -> (kind, settings)
TRAINED = {
    "gnn_1hop": ("hops", {"layers": 1}),
    "gnn_e34": ("e34", {"d_key": 16}),
    "gnn_rerank": ("rerank", {"R": 200, "M": 30, "d_att": 64, "blind": False, "shuffle": False}),
    "gnn_rerank_blind": ("rerank", {"R": 200, "M": 30, "d_att": 64, "blind": True, "shuffle": False}),
    "gnn_rerank_shuffle": ("rerank", {"R": 200, "M": 30, "d_att": 64, "blind": False, "shuffle": True}),
}
REFERENCES = ("gnn", "gnn_empty", "gnn_att")
CONTRASTS = [  # (a, b, what a - b measures)
    ("gnn", "gnn_1hop", "second hop: two message-passing layers against one"),
    ("gnn_1hop", "gnn_empty", "first hop: one layer against no edges"),
    ("gnn", "gnn_empty", "the whole graph effect (reference)"),
    ("gnn_e34", "gnn_att", "E34: attention over single neighbours, the model otherwise the same"),
    ("gnn_e34", "gnn", "E34 against the frozen GNN"),
    ("gnn_att", "gnn", "attention over relations + concat + gate against the frozen GNN (reference)"),
    ("gnn_rerank", "gnn", "E44: term-conditioned neighbour reranker on the frozen GNN"),
    ("gnn_rerank", "gnn_rerank_blind", "E44 - E44b: the term in the attention query"),
    ("gnn_rerank", "gnn_rerank_shuffle", "E44 - E44s: the right term in the attention query"),
    ("gnn_rerank_blind", "gnn", "E44b: protein-only neighbour attention as a reranker"),
]
SPREAD = {"ranking": 0.002, "LK BPO": 0.004}  # three trainings of the unchanged GNN (paper, Graph controls)
EDGE_CHUNK = 4_000_000
ROWS_CHUNK = 512


# ------------------------------------------------------------------------------------------ paths


def prediction_dir(model: str) -> Path:
    from cafa5 import REPORTS as R5
    from cafa5ctrl import REPORTS as RC
    from cafa5ext import REPORTS as RX

    fixed = {"gnn": R5 / "gnn" / "gnn_string", "gnn_empty": RC / "gnn" / "gnn_empty", "gnn_att": RX / "gnn" / "gnn_att"}
    if model in fixed:
        return fixed[model]
    if model in TRAINED:
        return RC / "gnn" / f"nbr_{model}"
    raise KeyError(model)


def git_commit() -> str:
    from cafa5ctrl.arch import git_commit as gc

    return gc()


# ------------------------------------------------------------------------------------------ one hop


def hops_net(orig_make_net, layers: int):
    """``cafa5.gnn.make_net`` with ``layers`` message-passing layers (everything else as it is)."""

    def make_net(d_in, n_taxa, n_rel, n_out, col_aspect, bias, *args, **kwargs):
        kwargs["layers"] = layers
        return orig_make_net(d_in, n_taxa, n_rel, n_out, col_aspect, bias, *args, **kwargs)

    return make_net


# ------------------------------------------------------------------------------------------ E34: attention over single neighbours


def edge_lists(adj):
    """(indices 2 x E, log of the normalised weights, per-protein sum of the normalised weights) of a coalesced sparse
    adjacency whose rows are w / (sum w + 1) (E45c). The sum is the factor sum w / (sum w + 1) that the attention keeps."""
    import torch

    adj = adj.coalesce()
    idx, v = adj.indices(), adj.values()
    n = adj.shape[0]
    scale = torch.zeros(n, device=v.device, dtype=v.dtype).index_add(0, idx[0], v)
    return idx, torch.log(v.clamp(min=1e-12)), scale


def edge_scores(q, k, row, col, chunk: int = EDGE_CHUNK):
    """q[row] . k[col] per edge, in chunks; under autograd every chunk is checkpointed, so no (edges x d_key) tensor is kept."""
    import torch
    from torch.utils.checkpoint import checkpoint

    def dot(q_, k_, r, c):
        return (q_[r] * k_[c]).sum(-1)

    parts = []
    grad = torch.is_grad_enabled() and (q.requires_grad or k.requires_grad)
    for lo in range(0, row.shape[0], chunk):
        r, c = row[lo : lo + chunk], col[lo : lo + chunk]
        parts.append(checkpoint(dot, q, k, r, c, use_reentrant=False) if grad else dot(q, k, r, c))
    return torch.cat(parts) if parts else q.new_zeros(0)


AGG_CHUNK_BYTES = 256 * 2**20  # per-edge gradient of the aggregation: gathered rows per chunk at most this many bytes


def edge_aggregate(alpha, h, idx, chunk_bytes: int = AGG_CHUNK_BYTES):
    """``A @ h`` for the sparse matrix ``A`` with entries ``alpha`` at ``idx`` (2 x E), differentiable in ``alpha`` and ``h``.

    ``torch.sparse.mm``'s own backward for the values of ``A`` forms the dense n x n product grad @ h.T and then masks it:
    165 GB for the 200k CAFA5 proteins, the out-of-memory of the first gnn_e34 run. Here d alpha_e = grad[row_e] . h[col_e] is
    computed per edge in chunks of at most ``chunk_bytes`` of gathered rows, and d h = A.T @ grad. Same values, no n x n."""
    import torch

    class EdgeAggregate(torch.autograd.Function):
        @staticmethod
        def forward(ctx, alpha, h):
            ctx.save_for_backward(alpha, h)
            return torch.sparse.mm(torch.sparse_coo_tensor(idx, alpha, (h.shape[0], h.shape[0])), h)

        @staticmethod
        def backward(ctx, g):
            alpha, h = ctx.saved_tensors
            n, d = h.shape
            g_alpha = g_h = None
            if ctx.needs_input_grad[0]:
                g_alpha = torch.empty_like(alpha)
                step = max(1, chunk_bytes // (3 * d * h.element_size()))  # g[row], h[col] and their product
                for lo in range(0, alpha.shape[0], step):
                    g_alpha[lo : lo + step] = (g[idx[0, lo : lo + step]] * h[idx[1, lo : lo + step]]).sum(-1)
            if ctx.needs_input_grad[1]:
                g_h = torch.sparse.mm(torch.sparse_coo_tensor(idx.flip(0), alpha, (n, n)), g)
            return g_alpha, g_h

    return EdgeAggregate.apply(alpha, h)


def neighbour_attention(q, k, idx, logv, scale, c, d_key: int, h, chunk: int = EDGE_CHUNK):
    """sum_j alpha_ij h_j with alpha_ij = softmax_j(q_i.k_j / sqrt(d_key) + c log v_ij) * scale_i (the thesis's E34
    ``attend``, times the E45c factor so that k = 0, c = 1 gives the frozen weighted mean exactly)."""
    import torch

    n = h.shape[0]
    row = idx[0]
    if row.numel() == 0:
        return torch.zeros_like(h)
    s = edge_scores(q, k, row, idx[1], chunk) / math.sqrt(d_key) + c * logv
    mx = torch.full((n,), float("-inf"), device=h.device, dtype=s.dtype)
    mx = mx.scatter_reduce(0, row, s.detach(), "amax", include_self=True)
    e = torch.exp(s - mx[row])
    den = torch.zeros(n, device=h.device, dtype=s.dtype).index_add(0, row, e)
    alpha = e / den[row].clamp(min=1e-12) * scale[row]
    return edge_aggregate(alpha, h, idx)


def e34_net(d_key: int = 16, chunk: int = EDGE_CHUNK):
    """Factory with the signature of ``cafa5.gnn.make_net``: the ``gnn_att`` network whose per-relation neighbour mean is
    replaced by attention over the single neighbours (starting as the mean)."""

    def make_net(d_in, n_taxa, n_rel, n_out, col_aspect, bias, d=512, layers=2, dropout=0.3, rel_dropout=0.25):
        import torch
        from torch import nn

        from cafa5ext.gnn_att import make_net_att

        base = make_net_att(d_in, n_taxa, n_rel, n_out, col_aspect, bias, d=d, layers=layers, dropout=dropout,
                            rel_dropout=rel_dropout)  # fmt: skip

        class E34Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.base = base
                self.att_q = nn.ModuleList([nn.ModuleList([nn.Linear(d, d_key) for _ in range(n_rel)]) for _ in range(layers)])
                self.att_k = nn.ModuleList([nn.ModuleList([nn.Linear(d, d_key) for _ in range(n_rel)]) for _ in range(layers)])
                for per in self.att_k:  # keys start at 0 and the edge-weight coefficient at 1: the weighted mean
                    for lin in per:
                        nn.init.zeros_(lin.weight)
                        nn.init.zeros_(lin.bias)
                self.att_c = nn.ParameterList([nn.Parameter(torch.ones(n_rel)) for _ in range(layers)])
                self._edges: tuple = (None, None)

            def relation_mask(self):
                return self.base.relation_mask()

            def edges(self, adjs):
                key = tuple((id(a), int(a._nnz())) for a in adjs)
                if self._edges[0] != key:
                    self._edges = (key, [edge_lists(a) for a in adjs])
                return self._edges[1]

            def graph(self, x, tax, adjs, use):  # gnn_att.graph with the neighbour mean replaced
                b = self.base
                ed = self.edges(adjs)
                h = b.drop(torch.relu(b.inp(torch.cat([x, b.tax(tax)], dim=1))))
                for li in range(len(b.upd)):
                    msgs = []
                    for r in range(len(adjs)):
                        if not use[r]:
                            continue
                        idx, logv, scale = ed[r]
                        q, k = self.att_q[li][r](h), self.att_k[li][r](h)
                        m = neighbour_attention(q, k, idx, logv, scale, self.att_c[li][r], d_key, h, chunk)
                        msgs.append(b.rel_l[li][r](m))
                    score = torch.cat([b.att_q[li](torch.tanh(b.att_p[li](torch.cat([h, m], dim=1)))) for m in msgs], dim=1)
                    alpha = torch.softmax(score, dim=1)
                    agg = sum(alpha[:, i : i + 1] * m for i, m in enumerate(msgs))
                    c = torch.cat([h, agg], dim=1)
                    h = b.norm[li](h + b.drop(torch.sigmoid(b.gate[li](c)) * torch.nn.functional.gelu(b.upd[li](c))))
                return h

            def logits(self, h_batch, zs, use):
                return self.base.logits(h_batch, zs, use)

        return E34Net()

    return make_net


# ------------------------------------------------------------------------------------------ E44: term-conditioned reranker


def neighbour_table(parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]], n: int, m: int):
    """The thesis's ``rerank.neighbour_table`` on edge lists: per relation (row, col, weight) the weights divided by the
    row's sum, all relations together, self-loops dropped, the ``m`` strongest per node. -> (neighbours, relation id,
    mask), each (n, m)."""
    rows, cols, ws, rels = [], [], [], []
    for i, (row, col, w) in enumerate(parts):
        row, col, w = np.asarray(row, np.int64), np.asarray(col, np.int64), np.asarray(w, np.float64)
        if not len(row):
            continue
        deg = np.bincount(row, weights=w, minlength=n)
        rows.append(row)
        cols.append(col)
        ws.append(w / np.maximum(deg[row], 1e-12))
        rels.append(np.full(len(row), i))
    nbr = np.zeros((n, m), dtype=np.int64)
    rel = np.zeros((n, m), dtype=np.int64)
    mask = np.zeros((n, m), dtype=bool)
    if rows:
        row, col, w, rr = (np.concatenate(x) for x in (rows, cols, ws, rels))
        keep = row != col
        row, col, w, rr = row[keep], col[keep], w[keep], rr[keep]
        order = np.lexsort((-w, row))
        row, col, rr = row[order], col[order], rr[order]
        start = np.searchsorted(row, np.arange(n))
        rank = np.arange(len(row)) - start[row]
        ok = rank < m
        nbr[row[ok], rank[ok]] = col[ok]
        rel[row[ok], rank[ok]] = rr[ok]
        mask[row[ok], rank[ok]] = True
    return nbr, rel, mask


def make_candidate_attention(d: int, n_rel: int, R: int = 200, M: int = 30, d_att: int = 64, shuffle: bool = False,
                             blind: bool = False, gate_init: float = 0.0, rows_chunk: int = ROWS_CHUNK):  # fmt: skip
    """The thesis's ``rerank.CandidateAttention``, ported unchanged except that the candidate attention runs in
    checkpointed chunks of ``rows_chunk`` proteins (d = 512 and batches of 4096 would otherwise need tens of GB)."""
    import torch
    from torch import nn
    from torch.utils.checkpoint import checkpoint

    class CandidateAttention(nn.Module):
        def __init__(self):
            super().__init__()
            self.R, self.M, self.d_att, self.shuffle, self.blind = int(R), int(M), int(d_att), bool(shuffle), bool(blind)
            self.q_p = nn.Linear(d, d_att)
            self.q_t = nn.Linear(d, d_att, bias=False)
            self.k = nn.Linear(d, d_att)
            self.v = nn.Linear(d, d)
            self.rel_bias = nn.Embedding(max(n_rel, 1), 1)
            nn.init.zeros_(self.rel_bias.weight)
            self.score = nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.Linear(d, 1))
            self.gate = nn.Parameter(torch.tensor(float(gate_init)))
            self.register_buffer("nbr", torch.zeros(0, self.M, dtype=torch.long), persistent=False)
            self.register_buffer("nbr_rel", torch.zeros(0, self.M, dtype=torch.long), persistent=False)
            self.register_buffer("nbr_mask", torch.zeros(0, self.M, dtype=torch.bool), persistent=False)

        def bind_arrays(self, nbr, rel, mask) -> None:
            dev = self.gate.device
            self.nbr = torch.as_tensor(nbr, device=dev)
            self.nbr_rel = torch.as_tensor(rel, device=dev)
            self.nbr_mask = torch.as_tensor(mask, device=dev)

        def delta(self, h, rows, cand, term_h):
            R_ = cand.shape[1]
            e = term_h[cand]  # (b, R, d)
            e_att = e[:, torch.randperm(R_, device=e.device)] if self.shuffle else e  # control: another candidate
            hi = h[rows]
            nb, msk = self.nbr[rows], self.nbr_mask[rows]
            hn = h[nb]  # (b, M, d)
            k, v = self.k(hn), self.v(hn)
            q = self.q_p(hi)[:, None, :].expand(-1, R_, -1)
            if not self.blind:
                q = q + self.q_t(e_att)
            s = q @ k.transpose(1, 2) / math.sqrt(self.d_att) + self.rel_bias(self.nbr_rel[rows]).squeeze(-1)[:, None, :]
            s = s.masked_fill(~msk[:, None, :], float("-inf"))
            a = torch.nan_to_num(torch.softmax(s, dim=-1), nan=0.0)  # no neighbour: zero context
            c = a @ v
            z = torch.cat([hi[:, None, :] * e, c * e, c], dim=-1)
            return self.gate * self.score(z).squeeze(-1)  # (b, R)

        def forward(self, logits, h, rows, term_h):
            """logits (B, V) of ``rows``; h (N, d) all proteins; term_h (V, d) -> reranked logits (B, V)."""
            if self.nbr.shape[0] != h.shape[0]:
                raise RuntimeError("CandidateAttention: neighbour table not bound to this graph")
            R_ = min(self.R, logits.shape[1])
            cand = logits.detach().topk(R_, dim=1).indices
            grad = torch.is_grad_enabled()
            parts = []
            for lo in range(0, len(rows), rows_chunk):
                sl = slice(lo, lo + rows_chunk)
                if grad:
                    parts.append(checkpoint(self.delta, h, rows[sl], cand[sl], term_h, use_reentrant=False))
                else:
                    parts.append(self.delta(h, rows[sl], cand[sl], term_h))
            delta = torch.cat(parts) if parts else logits.new_zeros(0, R_)
            return logits.scatter_add(1, cand, delta)

    return CandidateAttention()


def rerank_net(orig_make_net, R: int = 200, M: int = 30, d_att: int = 64, blind: bool = False, shuffle: bool = False,
               rows_chunk: int = ROWS_CHUNK):  # fmt: skip
    """Factory with the signature of ``cafa5.gnn.make_net``: the frozen network plus the candidate attention.

    The frozen training loop calls ``logits(h[g], zs, use)`` without the row ids ``g`` the reranker needs, so ``graph``
    returns h with one extra column holding each protein's row id (exact in float32 up to 16.7 million rows) and keeps h;
    ``logits`` splits the column off. The loop itself is not touched. Term vectors are the rows of the output layer."""

    def make_net(d_in, n_taxa, n_rel, n_out, col_aspect, bias, *args, **kwargs):
        import torch
        from torch import nn

        base = orig_make_net(d_in, n_taxa, n_rel, n_out, col_aspect, bias, *args, **kwargs)
        d = int(base.out.weight.shape[1])

        class RerankNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.base = base
                self.att = make_candidate_attention(d, n_rel, R, M, d_att, shuffle, blind, 0.0, rows_chunk)
                self._key = None
                self._h = None

            def relation_mask(self):
                return self.base.relation_mask()

            def bind(self, adjs) -> None:
                key = tuple((tuple(a.shape), int(a._nnz())) for a in adjs)
                if key == self._key:
                    return
                parts = []
                for a in adjs:
                    a = a.coalesce()
                    idx = a.indices().cpu().numpy()
                    parts.append((idx[0], idx[1], a.values().detach().cpu().numpy()))
                self.att.bind_arrays(*neighbour_table(parts, int(adjs[0].shape[0]), self.att.M))
                self._key = key

            def graph(self, x, tax, adjs, use):
                self.bind(adjs)
                h = self.base.graph(x, tax, adjs, use)
                self._h = h
                ids = torch.arange(h.shape[0], device=h.device, dtype=h.dtype)[:, None]
                return torch.cat([h, ids], dim=1)

            def logits(self, h_batch, zs, use):
                rows = h_batch[:, -1].detach().round().long()
                out = self.base.logits(h_batch[:, :-1], zs, use)
                return self.att(out, self._h, rows, self.base.out.weight)

        return RerankNet()

    return make_net


# ------------------------------------------------------------------------------------------ train


def factory(variant: str, orig_make_net, edge_chunk: int = EDGE_CHUNK, rows_chunk: int = ROWS_CHUNK):
    kind, s = TRAINED[variant]
    if kind == "hops":
        return hops_net(orig_make_net, s["layers"])
    if kind == "e34":
        return e34_net(s["d_key"], edge_chunk)
    return rerank_net(orig_make_net, s["R"], s["M"], s["d_att"], s["blind"], s["shuffle"], rows_chunk)


def write_meta(out: Path, variant: str, t0: float, rest: list[str], extra: dict | None = None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    meta = {"variant": variant, "kind": TRAINED[variant][0], "settings": TRAINED[variant][1], "commit": git_commit(),
            "argv": rest, "minutes": round((time.time() - t0) / 60, 1), **(extra or {})}  # fmt: skip
    (out / "variant.json").write_text(json.dumps(meta, indent=1, default=str) + "\n")


def train(variant: str, rest: list[str], edge_chunk: int = EDGE_CHUNK, rows_chunk: int = ROWS_CHUNK) -> int:
    """The frozen ``cafa5.gnn.main`` with this variant's network; outputs in reports/cafa5ctrl/gnn/nbr_<variant>, the
    prediction file checked before its one scoring (logged in reports/cafa5ctrl/final_runs.log)."""
    import cafa5
    import cafa5.evaluate as ev
    import cafa5.gnn as gnn
    from cafa5ctrl import REPORTS
    from cafa5ctrl.gnn_ctrl import patched

    name = f"nbr_{variant}"
    if "--name" not in rest:
        rest = [*rest, "--name", name]
    smoke = "--smoke" in rest
    REPORTS.mkdir(parents=True, exist_ok=True)
    original = ev.evaluate

    def guarded(pred, out, *a, **k):
        from cafa5ext import checks

        if checks.report(checks.check_predictions(Path(pred))):
            raise SystemExit("the prediction file failed its checks; nothing was scored")
        return original(pred, out, *a, **k)

    t0 = time.time()
    with ExitStack() as st:
        st.enter_context(patched(cafa5, "REPORTS", REPORTS))
        st.enter_context(patched(gnn, "make_net", factory(variant, gnn.make_net, edge_chunk, rows_chunk)))
        if not smoke:
            st.enter_context(patched(ev, "evaluate", guarded))
        code = gnn.main(rest)
    if not smoke:
        write_meta(REPORTS / "gnn" / name, variant, t0, rest, {"edge_chunk": edge_chunk, "rows_chunk": rows_chunk})
    return code


# ------------------------------------------------------------------------------------------ report


def verdicts(ct: pd.DataFrame) -> list[str]:
    """The reading rules of the module docstring, on the ranking score and LK BPO."""
    out = []
    if ct.empty:
        return ["no contrast available yet"]
    for cell in ("ranking", "LK BPO"):
        sp_ = SPREAD[cell]
        c = ct[(ct.kind == "contrast") & (ct.cell == cell)].set_index(["a", "b"])

        def row(a, b, c=c):
            return c.loc[(a, b)] if (a, b) in c.index else None

        def matters(r, sp_=sp_) -> bool:
            return r is not None and abs(r["diff"]) > sp_ and (r["lo"] > 0 or r["hi"] < 0)

        def fmt(r) -> str:
            return f"{r['diff']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}]"

        r = row("gnn", "gnn_1hop")
        if r is not None:
            out.append(f"{cell}: second hop (gnn - gnn_1hop) {fmt(r)} -> {'matters' if matters(r) else 'does not matter'}")
        r1, r0 = row("gnn_1hop", "gnn_empty"), row("gnn", "gnn_empty")
        if r1 is not None and r0 is not None and r0["diff"] != 0:
            out.append(f"{cell}: one hop reaches {r1['diff'] / r0['diff']:.0%} of the graph effect "
                       f"({r1['diff']:+.4f} of {r0['diff']:+.4f}; reported, not tested)")  # fmt: skip
        r = row("gnn_e34", "gnn_att")
        if r is not None:
            ok = matters(r) and r["diff"] > 0
            out.append(f"{cell}: E34, attention over single neighbours (gnn_e34 - gnn_att) {fmt(r)} -> "
                       f"{'helps' if ok else 'does not help'}")  # fmt: skip
        r, rb, rs = row("gnn_rerank", "gnn"), row("gnn_rerank", "gnn_rerank_blind"), row("gnn_rerank", "gnn_rerank_shuffle")
        if r is not None:
            gain = matters(r) and r["diff"] > 0
            specific = gain and rb is not None and rs is not None and rb["lo"] > 0 and rs["lo"] > 0
            what = "term-specific" if specific else ("a gain, not shown to be term-specific" if gain else "no gain")
            out.append(f"{cell}: E44 reranker (gnn_rerank - gnn) {fmt(r)}"
                       + (f"; - blind {fmt(rb)}" if rb is not None else "") + (f"; - shuffle {fmt(rs)}" if rs is not None else "")
                       + f" -> {what}")  # fmt: skip
        r = row("gnn_rerank_blind", "gnn")
        if r is not None:
            out.append(f"{cell}: E44b, protein-only neighbour attention (gnn_rerank_blind - gnn) {fmt(r)} -> "
                       f"{'matters' if matters(r) else 'does not matter'}")  # fmt: skip
    return out


def report(boot: int = 1000, seed: int = 0, resample: str = "joint") -> pd.DataFrame:
    import importlib.util

    from cafa5 import EVAL, ROOT
    from cafa5ctrl import REPORTS as RC
    from cafa5ctrl.arch import contrast_rows
    from cafa5stack import report as srep

    spec = importlib.util.spec_from_file_location("paper_data", ROOT / "paper_cafa5" / "paper_data.py")
    pdm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pdm)
    models = [*REFERENCES, *TRAINED]
    dirs = {m: prediction_dir(m) for m in models}
    have = {m: d for m, d in dirs.items() if (d / "predictions.tsv").exists()}
    if len(have) < len(dirs):
        log.warning("not yet available (left out): %s", ", ".join(sorted(set(dirs) - set(have))))
    cells = srep.load_cells(EVAL, EVAL / "go-basic.obo")
    with open(RC / "final_runs.log", "a") as f:
        f.write(f"{dt.datetime.now().isoformat(timespec='seconds')}\tneighbours_report\tboot={boot} resample={resample} "
                f"models={len(have)} (rescoring of existing prediction files, no new configuration)\n")  # fmt: skip
    weights = pdm.make_weights(cells, boot, seed, resample)
    series, rows = {}, []
    for m, d in have.items():
        log.info("scoring %s", m)
        res = pdm.score_model(m, d, cells, weights, {})
        s = pdm.series(res, None)
        series[m] = {pdm.cell_name(c): v for c, v in s.items()}
        row = {"model": m, "kind": TRAINED[m][0] if m in TRAINED else "reference"}
        for c, (p, b, _) in series[m].items():
            row[c] = p
            if c == "ranking":
                row["ranking_lo"], row["ranking_hi"] = pdm.interval(b)
        rows.append(row)
    table = pd.DataFrame(rows)
    ct = contrast_rows(series, CONTRASTS, [])
    out = RC / "neighbours"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "models.tsv", sep="\t", index=False)
    ct.to_csv(out / "contrasts.tsv", sep="\t", index=False)
    lines = ["# How the GNN uses its neighbours (cafa5ctrl.neighbours)", "",
             f"Paired bootstrap over evaluation proteins ({boot} resamples, {resample}); run-to-run spread of the unchanged GNN: "
             f"{SPREAD['ranking']} ranking score, {SPREAD['LK BPO']} LK BPO.", "", "## Verdicts (rules of the module docstring)", ""]  # fmt: skip
    lines += [f"* {v}" for v in verdicts(ct)]
    lines += ["", "## Models", "", table.round(4).to_string(index=False) if len(table) else "(none)", "",
              "## Contrasts (ranking score)", "",
              ct[ct.cell == "ranking"].round(4).to_string(index=False) if len(ct) else "(none)", ""]  # fmt: skip
    (out / "REPORT.md").write_text("\n".join(lines))
    print("\n".join(lines))
    return ct


# ------------------------------------------------------------------------------------------ main


def plan() -> str:
    text = [f"cafa5ctrl.neighbours plan at commit {git_commit()} ({dt.datetime.now().isoformat(timespec='seconds')})", "",
            "trained here (cafa5.gnn.main, network factory swapped):"]  # fmt: skip
    text += [f"  {v}: {k}, {s}" for v, (k, s) in TRAINED.items()]
    text += ["", "references (existing runs): " + ", ".join(f"{m} ({prediction_dir(m)})" for m in REFERENCES)]
    text += ["", "contrasts:"] + [f"  {a} - {b}: {w}" for a, b, w in CONTRASTS]
    text += ["", f"spread: {SPREAD}"]
    return "\n".join(text)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["plan", "train", "report"])
    ap.add_argument("--variant", choices=list(TRAINED))
    ap.add_argument("--edge-chunk", type=int, default=EDGE_CHUNK, help="gnn_e34: edges per checkpointed score chunk")
    ap.add_argument("--rows", type=int, default=ROWS_CHUNK, help="gnn_rerank*: proteins per checkpointed attention chunk")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resample", choices=["joint", "cell"], default="joint")
    a, rest = ap.parse_known_args(list(sys.argv[1:] if argv is None else argv))  # the rest goes to cafa5.gnn.main
    if a.stage == "plan":
        print(plan())
        return 0
    if a.stage == "train":
        if not a.variant:
            ap.error("train needs --variant")
        return train(a.variant, rest, a.edge_chunk, a.rows)
    report(a.boot, a.seed, a.resample)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
