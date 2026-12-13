"""One heterogeneous graph for protein-GO link prediction: which edge types add value? Variants, contrasts and reading rules
are fixed here, before any of them runs.

    python -m cafa5ctrl.orthologs                                       # once, CPU: the ortholog edges (MMseqs2)
    python -m cafa5ctrl.hetero plan                                     # prints the plan and the git commit (record it)
    python -m cafa5ctrl.hetero train --variant h_all --smoke            # minutes: 2 epochs on one species, nothing scored
    python -m cafa5ctrl.hetero train --variant h_all [--seeds 3] [--device cuda] [--keep-seeds]
    python -m cafa5ctrl.hetero fuse                                     # the two fusions with h_all (no training)
    python -m cafa5ctrl.hetero report [--boot 1000]                     # paired bootstrap of every contrast below (CPU)

**Why.** ``cafa5.gnn_go`` puts GO terms in the model but as a second graph joined to the protein graph by the scoring
function: known annotations are training targets only, never edges that carry messages, and InterPro domains and orthologs
are not in it. Here every source is a node or an edge of one graph and information passes over all of them before the
protein-term score is computed.

**Graph.** Node types: proteins (ProtT5 + 32-d taxon embedding, as every CAFA5 model), GO terms (all terms of go-basic
2023-01-01: structural features as ``cafa5.gnn_go`` plus a learned ID vector) and InterPro entries (release 94.0, entries of
>= 2 proteins, learned ID vector). Edge types, each switchable:

| edge type    | edges                                                                     | source (all dated before t0)          |
|--------------|---------------------------------------------------------------------------|---------------------------------------|
| ``string``   | protein-protein: STRING combined >= 400 and its shared-partner graph       | STRING v11.5 (the frozen GNN's two)   |
| ``ortholog`` | protein-protein: reciprocal best hits across species                       | MMseqs2, sequences (``orthologs``)     |
| ``interpro`` | protein-InterPro entry                                                     | InterPro 94.0 (``cafa5ext.interpro``)  |
| ``annotation`` | protein-GO term: the training proteins' propagated labels (vocabulary terms) | CAFA5 training set (UniProt 2022_05) |
| (always)     | GO term-GO term: parent and child edges                                    | go-basic 2023-01-01                    |

**Model** (the frozen GNN's protein side, ``cafa5.gnn``, extended). Two joint layers; in each, a protein receives
``W_self h + sum_r W_r A_r h`` over its protein relations (E45c shrinkage, as frozen), ``W_ipr mean(its InterPro entries)``
and ``W_go idf-weighted mean(its visible GO terms)``; update ``LayerNorm(h + dropout(ReLU(.)))``. A GO term receives the
means of its parents, children and visible annotated proteins; an InterPro entry its own state and the mean of its proteins
(both ``LayerNorm(x + GELU(.))``). Every protein relation, the InterPro and the annotation channel are dropped with
probability 0.25 per step (E31). **Link prediction**: ``score(p, t) = h_p . (w_t + alpha U g_t / sqrt(d)) + b_t`` with ``g_t`` the GO node's
final state scaled by a learned gate (``alpha U g_t / sqrt(d)``, alpha = 0 at the start), ``w_t`` a free vector per term and
``b_t`` initialised at the log prior: at the start this is the frozen GNN's linear head, so the GO graph has to earn its place. Scored terms: the training vocabulary (>= 5 training
proteins), as the frozen GNN; zero-shot terms are ``cafa5stack.extensions.zero_shot``'s question. No neighbour-label term:
labels travel only over the annotation edges (its frozen counterpart added 0.0007, ``gnn_nolabel``). Loss, optimiser, batch,
early stopping and seeds as ``cafa5.gnn`` (BCE masked per aspect, AdamW 1e-3, 4096, 5% held out, 3 seeds averaged).

**Leakage.** In every training step the annotation edges of the step's loss proteins are removed from the graph (neither
the protein nor any GO term sees them), so no protein's own labels reach its score; the held-out 5% are removed in
validation, the evaluation proteins at prediction (LK and PK proteins' t0 annotations are therefore not used as their own
input, as in the frozen GNN, E38b). InterPro, ortholog and STRING edges are sequence- or pre-t0 resources.

**Variants** (three seeds each; each scored once on the final ground truth):

| variant              | edge types                                   | | variant              | edge types                         |
|----------------------|----------------------------------------------|-|----------------------|------------------------------------|
| ``h_none``           | none (GO graph in the head only)             | | ``h_all``            | all four                           |
| ``h_string``         | string                                       | | ``h_all_no_string``  | all but string                     |
| ``h_ortholog``       | ortholog                                     | | ``h_all_no_ortholog``| all but ortholog                   |
| ``h_interpro``       | interpro                                     | | ``h_all_no_interpro``| all but interpro                   |
| ``h_annotation``     | annotation                                   | | ``h_all_no_annotation`` | all but annotation              |

**Fusions** (unweighted means as ``cafa5.fuse``): ``fx_h_all`` = mlp, blast, knn, h_all; ``fx_all_h_all`` = the same + the
non-experimental annotations; compared with the paper's fusions rebuilt by ``cafa5ctrl.arch`` (fx_seq_mlp, fx_gnn_mlp,
fx_all_mlp, fx_all_gnn_mlp).

**Contrasts** (paired bootstrap over evaluation proteins, ranking score and every cell; ``report``):

* primary, per edge type X: ``h_X - h_none`` (what X adds alone) and ``h_all - h_all_no_X`` (what X adds given the other
  three); these eight are one family, Holm-adjusted on the ranking score;
* ``h_all - h_none``; ``h_none - gnn_empty`` (the GO graph in the head, no edges either side);
* ``h_string - gnn`` (the frozen GNN's graph, head with GO graph and no neighbour-label term), ``h_all - gnn``, ``h_all -
  gnn_go`` (one heterogeneous graph against two graphs joined by the score), ``h_all - mlp``;
* in the fusion: ``fx_h_all - fx_seq_mlp``, ``fx_h_all - fx_gnn_mlp``, ``fx_all_h_all - fx_all_mlp``,
  ``fx_all_h_all - fx_all_gnn_mlp``.

**Reading rules (fixed now).** The run-to-run spread of the unchanged GNN is 0.002 on the ranking score and 0.004 on LK
BPO. An edge type "adds value" in a contrast if the difference exceeds that spread AND its paired interval excludes 0 AND
(ranking score) its Holm-adjusted p is below 0.05. "Adds value alone but not given the rest" means its information is
carried by the other edges. The heterogeneous model "beats" a reference under the same rule. Intervals cover the
evaluation proteins, not training noise; both are reported.

Outputs: reports/cafa5ctrl/hetero/<variant>/ (predictions, cells.tsv, variant.json), reports/cafa5ctrl/fusion/<fx>/,
reports/cafa5ctrl/hetero/{edges.tsv,contrasts.tsv,REPORT.md}. Every look at the final ground truth is a line in
reports/cafa5ctrl/final_runs.log. Nothing under src/cafa5 or reports/cafa5 is edited or written.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

log = logging.getLogger(__name__)
EDGE_TYPES = ("string", "ortholog", "interpro", "annotation")
VARIANTS = {"h_none": (), **{f"h_{e}": (e,) for e in EDGE_TYPES}, "h_all": EDGE_TYPES,
            **{f"h_all_no_{e}": tuple(x for x in EDGE_TYPES if x != e) for e in EDGE_TYPES}}  # fmt: skip
FUSIONS = {"fx_h_all": ("mlp", "blast", "knn", "h_all"), "fx_all_h_all": ("mlp", "blast", "knn", "evidence", "h_all")}
FAMILY = [(f"h_{e}", "h_none", f"{e}: alone") for e in EDGE_TYPES] + [
    ("h_all", f"h_all_no_{e}", f"{e}: given the other three") for e in EDGE_TYPES
]
CONTRASTS = [*FAMILY,
             ("h_all", "h_none", "all four edge types"),
             ("h_none", "gnn_empty", "the GO graph in the head (no edges either side)"),
             ("h_string", "gnn", "the frozen GNN's graph: GO-graph head, no neighbour-label term"),
             ("h_all", "gnn", "heterogeneous graph against the frozen GNN"),
             ("h_all", "gnn_go", "one heterogeneous graph against two graphs joined by the score"),
             ("h_all", "mlp", "heterogeneous graph against the MLP"),
             ("fx_h_all", "fx_seq_mlp", "fusion: + heterogeneous GNN"),
             ("fx_h_all", "fx_gnn_mlp", "fusion: heterogeneous GNN instead of the frozen GNN"),
             ("fx_all_h_all", "fx_all_mlp", "fusion + non-exp.: + heterogeneous GNN"),
             ("fx_all_h_all", "fx_all_gnn_mlp", "fusion + non-exp.: heterogeneous GNN instead of the frozen GNN")]  # fmt: skip
SPREAD = {"ranking": 0.002, "LK BPO": 0.004}
TAXON_DIM, D_TERM = 32, 256
IPR_MIN_PROTEINS = 2


# ------------------------------------------------------------------------------------------ inputs


def idf_weights(counts: np.ndarray, n: int) -> np.ndarray:
    """Weight of an annotation edge by its term's rarity among the training proteins (> 0 for every term)."""
    return np.log1p(max(n, 1) / np.maximum(np.asarray(counts, dtype=np.float64), 1.0)).astype(np.float32)


def annotation_edges(
    y: sp.csr_matrix, train: np.ndarray, col_go: np.ndarray, term_weights: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(protein row, GO node, weight) of every training protein's label in the vocabulary columns of ``y``. The weight is the
    term's idf over the training proteins (a global count, like the prior of the output bias) unless ``term_weights`` given."""
    yt = (sp.diags(train.astype(np.float32)) @ y).tocoo()
    if term_weights is None:
        counts = np.asarray(y[np.flatnonzero(train)].sum(axis=0)).ravel()
        term_weights = idf_weights(counts, int(train.sum()))
    return yt.row.astype(np.int64), np.asarray(col_go)[yt.col].astype(np.int64), np.asarray(term_weights, np.float32)[yt.col]


def interpro_matrix(m: sp.csr_matrix, min_proteins: int = IPR_MIN_PROTEINS) -> sp.csr_matrix:
    """Binary protein x entry matrix without the entries of fewer than ``min_proteins`` proteins (they link nothing)."""
    m = (m.tocsr() > 0).astype(np.float32)
    keep = np.flatnonzero(np.asarray(m.sum(axis=0)).ravel() >= min_proteins)
    return m[:, keep].tocsr()


def row_mean(m: sp.spmatrix) -> sp.csr_matrix:
    """Each row divided by its sum (empty rows stay empty)."""
    m = m.tocsr().astype(np.float32)
    s = np.asarray(m.sum(axis=1)).ravel()
    return (sp.diags(np.divide(1.0, s, out=np.zeros_like(s), where=s > 0)) @ m).tocsr()


# ------------------------------------------------------------------------------------------ model


def to_torch_sparse(m: sp.spmatrix, device):
    from cafa5.gnn import to_torch_sparse as t

    return t(m, device)


def annotation_mats(r, g, w, hidden, n_prot: int, n_go: int):
    """(protein <- GO: idf-weighted mean over its visible terms, N x n_go; GO <- protein: mean over visible proteins,
    n_go x N) without the edges of the ``hidden`` proteins (bool tensor, N)."""
    import torch

    keep = ~hidden[r]
    r, g, w = r[keep], g[keep], w[keep]
    rs = torch.zeros(n_prot, device=w.device).index_add_(0, r, w)
    b = torch.sparse_coo_tensor(torch.stack([r, g]), w / rs[r].clamp(min=1e-8), (n_prot, n_go)).coalesce()
    cnt = torch.zeros(n_go, device=w.device).index_add_(0, g, torch.ones_like(w))
    a = torch.sparse_coo_tensor(torch.stack([g, r]), 1.0 / cnt[g].clamp(min=1.0), (n_go, n_prot)).coalesce()
    return b, a


def make_net(d_in, n_taxa, n_pp, n_term_feat, n_go, n_ipr, col_go, bias, use_ipr, use_annot, d=512, layers=2, dropout=0.3,
             rel_dropout=0.25):  # fmt: skip
    import torch
    from torch import nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.tax = nn.Embedding(n_taxa, TAXON_DIM)
            self.inp = nn.Linear(d_in + TAXON_DIM, d)
            self.self_l = nn.ModuleList([nn.Linear(d, d) for _ in range(layers)])
            self.pp_l = nn.ModuleList([nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(n_pp)]) for _ in range(layers)])
            self.norm = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])
            self.t_inp = nn.Linear(n_term_feat, D_TERM)
            self.t_id = nn.Embedding(n_go, D_TERM)
            nn.init.normal_(self.t_id.weight, std=0.1)
            self.t_self = nn.ModuleList([nn.Linear(D_TERM, D_TERM) for _ in range(layers)])
            self.t_up = nn.ModuleList([nn.Linear(D_TERM, D_TERM, bias=False) for _ in range(layers)])
            self.t_down = nn.ModuleList([nn.Linear(D_TERM, D_TERM, bias=False) for _ in range(layers)])
            self.t_norm = nn.ModuleList([nn.LayerNorm(D_TERM) for _ in range(layers)])
            if use_annot:
                self.p_from_go = nn.ModuleList([nn.Linear(D_TERM, d, bias=False) for _ in range(layers)])
                self.go_from_p = nn.ModuleList([nn.Linear(d, D_TERM, bias=False) for _ in range(layers)])
            if use_ipr:
                self.ipr_id = nn.Embedding(n_ipr, D_TERM)
                nn.init.normal_(self.ipr_id.weight, std=0.1)
                self.p_from_ipr = nn.ModuleList([nn.Linear(D_TERM, d, bias=False) for _ in range(layers)])
                self.ipr_self = nn.ModuleList([nn.Linear(D_TERM, D_TERM) for _ in range(layers)])
                self.ipr_from_p = nn.ModuleList([nn.Linear(d, D_TERM, bias=False) for _ in range(layers)])
                self.ipr_norm = nn.ModuleList([nn.LayerNorm(D_TERM) for _ in range(layers)])
            self.out = nn.Linear(d, len(col_go))
            self.u = nn.Linear(D_TERM, d, bias=False)
            # gate of the GO-graph part of the head; 0 at the start = the frozen linear head. A zero-initialised U instead
            # would let Adam's first steps move every head vector coherently (all GO dimensions at once): exploding logits
            self.alpha = nn.Parameter(torch.zeros(1))
            with torch.no_grad():
                self.out.bias.copy_(torch.from_numpy(np.asarray(bias, dtype=np.float32)))
            self.register_buffer("col_go", torch.from_numpy(np.asarray(col_go, dtype=np.int64)))
            self.drop = nn.Dropout(dropout)
            self.use_ipr, self.use_annot, self.n_pp, self.layers, self.rel_dropout, self.d = use_ipr, use_annot, n_pp, layers, rel_dropout, d
            self.n_channels = n_pp + int(use_ipr) + int(use_annot)

        def channel_mask(self) -> list[bool]:
            """Which channels this step uses: the protein relations, then InterPro, then annotation (E31 dropout)."""
            if not self.training or self.rel_dropout <= 0 or self.n_channels <= 1:
                return [True] * self.n_channels
            use = (torch.rand(self.n_channels) >= self.rel_dropout).tolist()
            return use if any(use) else [True] * self.n_channels

        def forward(self, x, tax, pp, go_graph, ipr=None, annot=None, use=None):
            """(protein states N x d, GO states n_go x D_TERM). ``go_graph`` = (feats, up, down); ``ipr`` = (protein <- entry
            mean, entry <- protein mean); ``annot`` = annotation_mats(...)."""
            use = [True] * self.n_channels if use is None else use
            use_ipr = self.use_ipr and ipr is not None and use[self.n_pp]
            use_annot = self.use_annot and annot is not None and use[self.n_pp + int(self.use_ipr)]
            feats, up, down = go_graph
            mm = torch.sparse.mm
            h = self.drop(torch.relu(self.inp(torch.cat([x, self.tax(tax)], dim=1))))
            t = self.t_inp(feats) + self.t_id.weight
            e = self.ipr_id.weight if self.use_ipr else None
            for li in range(self.layers):
                m = self.self_l[li](h)
                for r, adj in enumerate(pp):
                    if use[r]:
                        m = m + self.pp_l[li][r](mm(adj, h))
                t_msg = self.t_self[li](t) + self.t_up[li](mm(up, t)) + self.t_down[li](mm(down, t))
                if use_annot:
                    b, a = annot
                    m = m + self.p_from_go[li](mm(b, t))
                    t_msg = t_msg + self.go_from_p[li](mm(a, h))
                if self.use_ipr and ipr is not None:
                    p_ipr, ipr_p = ipr
                    if use_ipr:
                        m = m + self.p_from_ipr[li](mm(p_ipr, e))
                    e = self.ipr_norm[li](e + torch.nn.functional.gelu(self.ipr_self[li](e) + self.ipr_from_p[li](mm(ipr_p, h))))
                h = self.norm[li](h + self.drop(torch.relu(m)))
                t = self.t_norm[li](t + torch.nn.functional.gelu(t_msg))
            return h, t

        def logits(self, h_batch, t):
            w = self.out.weight + self.alpha * self.u(t[self.col_go]) / self.d**0.5
            return h_batch @ w.T + self.out.bias

    return Net()


# ------------------------------------------------------------------------------------------ training


def tensors(data: dict, device) -> dict:
    """Device tensors of the static parts of ``data``."""
    import torch

    out = {"x": torch.from_numpy(np.asarray(data["x"])).to(device).float(), "tax": torch.from_numpy(data["tax"]).to(device),
           "pp": [to_torch_sparse(a, device) for a in data["pp"]],
           "go": (torch.from_numpy(data["go_feats"]).to(device), to_torch_sparse(data["go_up"], device),
                  to_torch_sparse(data["go_down"], device)),
           "ipr": None, "annot": None, "device": device}  # fmt: skip
    if data.get("ipr") is not None:
        out["ipr"] = (to_torch_sparse(row_mean(data["ipr"]), device), to_torch_sparse(row_mean(data["ipr"].T), device))
    if data.get("annot") is not None:
        r, g, w = data["annot"]
        out["annot"] = tuple(torch.from_numpy(v).to(device) for v in (r, g, w))
    return out


def forward(model, T: dict, n_go: int, hidden, use=None):
    annot = None
    if T["annot"] is not None:
        r, g, w = T["annot"]
        annot = annotation_mats(r, g, w, hidden, T["x"].shape[0], n_go)
    return model(T["x"], T["tax"], T["pp"], T["go"], T["ipr"], annot, use)


def fit(data: dict, device, seed: int = 0, max_epochs: int = 30, patience: int = 5, batch: int = 4096, lr: float = 1e-3) -> tuple:
    """Train one model. ``data``: x (N x D), tax (N), n_taxa, pp (list of normalised csr), ipr (csr N x entries or None),
    annot ((row, GO node, weight) or None), go_feats / go_up / go_down / n_go, y (csr N x V), col_go (V), col_aspect (V),
    ann (bool N x 3, annotated training proteins per aspect), seeds (global rows of the annotated training proteins)."""
    import torch
    import torch.nn.functional as F

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    y = data["y"].tocsr()
    seeds = np.asarray(data["seeds"], dtype=np.int64)
    freq = np.asarray(y[seeds].sum(axis=0)).ravel() / max(len(seeds), 1)
    p = np.clip(freq, 1e-6, 1 - 1e-6)
    n_go = data["n_go"]
    model = make_net(data["x"].shape[1], data["n_taxa"], len(data["pp"]), data["go_feats"].shape[1], n_go,
                     0 if data.get("ipr") is None else data["ipr"].shape[1], data["col_go"], np.log(p / (1 - p)),
                     data.get("ipr") is not None, data.get("annot") is not None).to(device)  # fmt: skip
    T = tensors(data, device)
    n = T["x"].shape[0]
    col_aspect = torch.from_numpy(data["col_aspect"]).to(device)
    ann = torch.from_numpy(data["ann"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    order = rng.permutation(seeds)
    n_val = max(1, len(order) // 20)
    val, tr = order[:n_val], order[n_val:]

    def hidden_of(rows):
        hid = torch.zeros(n, dtype=torch.bool, device=device)
        hid[torch.from_numpy(rows).to(device)] = True
        return hid

    def loss_of(h, t, rows):
        g = torch.from_numpy(rows).to(device)
        yb = torch.from_numpy(y[rows].toarray().astype(np.float32)).to(device)
        mask = ann[g][:, col_aspect].float()
        lg = model.logits(h[g], t)
        return (F.binary_cross_entropy_with_logits(lg, yb, reduction="none") * mask).sum() / mask.sum().clamp(min=1)

    best, best_state, bad, history = np.inf, None, 0, []
    for epoch in range(1, max_epochs + 1):
        model.train()
        t0 = time.time()
        tr = rng.permutation(tr)
        tot, nb = 0.0, 0
        for i in range(0, len(tr), batch):
            rows = tr[i : i + batch]
            h, t = forward(model, T, n_go, hidden_of(rows), model.channel_mask())
            loss = loss_of(h, t, rows)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot, nb = tot + loss.item(), nb + 1
        model.eval()
        with torch.no_grad():
            h, t = forward(model, T, n_go, hidden_of(val))
            v = float(np.mean([loss_of(h, t, val[i : i + batch]).item() for i in range(0, len(val), batch)]))
        history.append((tot / max(nb, 1), v))
        log.info("  epoch %2d train %.5f held-out %.5f (%.0fs)", epoch, tot / max(nb, 1), v, time.time() - t0)
        if v < best - 1e-6:
            best, bad = v, 0
            best_state = {k: x.detach().cpu().clone() for k, x in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, T, history


def predict(model, T: dict, n_go: int, rows: np.ndarray, batch: int = 2048) -> np.ndarray:
    """Sigmoid scores (len(rows) x V); the annotation edges of ``rows`` are hidden (their own labels are not input)."""
    import torch

    device = T["device"]
    hid = torch.zeros(T["x"].shape[0], dtype=torch.bool, device=device)
    hid[torch.from_numpy(np.asarray(rows, dtype=np.int64)).to(device)] = True
    out = []
    with torch.no_grad():
        h, t = forward(model, T, n_go, hid)
        for i in range(0, len(rows), batch):
            g = torch.from_numpy(np.asarray(rows[i : i + batch], dtype=np.int64)).to(device)
            out.append(torch.sigmoid(model.logits(h[g], t)).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, len(model.col_go)), np.float32)


# ------------------------------------------------------------------------------------------ CAFA5 data


def smoke_stand_in(kind: str, n: int, rng) -> sp.csr_matrix:
    """Random stand-ins for missing inputs in --smoke only (the code path is what is tested)."""
    if kind == "ortholog":
        a, b = rng.integers(0, n, 5 * n), rng.integers(0, n, 5 * n)
        m = sp.coo_matrix((rng.random(len(a)).astype(np.float32), (a, b)), shape=(n, n)).tocsr()
        m = m.maximum(m.T).tocsr()
        m.setdiag(0)
        m.eliminate_zeros()
        return m
    return sp.random(n, 300, density=0.01, format="csr", random_state=0, dtype=np.float32)


def build_data(edges: tuple[str, ...], smoke: bool, min_count: int, min_proteins: int) -> tuple[dict, dict]:
    """Model inputs over all CAFA5 proteins (or one species with ``smoke``); returns (data, meta)."""
    from cafa5 import ASPECTS, EVAL
    from cafa5.data import PROCESSED
    from cafa5.gnn_go import build_columns, go_structure
    from cafa5.mlp import taxon_ids
    from cafa5.naive import eval_proteins
    from cafa5.net import profile_graph, shrink_normalise
    from cafa5.ontology import GoGraph
    from cafa5.string_net import build_graphs, choose_taxa, protein_taxa
    from cafa5ctrl.orthologs import ORTHOLOGS
    from cafa5ext import PROCESSED as PX

    rng = np.random.default_rng(0)
    proteins = pd.read_parquet(PROCESSED / "proteins.parquet")
    if (PROCESSED / "x_prott5.npy").exists():
        if np.load(PROCESSED / "x_prott5_missing.npy").any() and not smoke:
            raise SystemExit("some proteins still have no embedding: finish cafa5_embed first")
        x_all = np.load(PROCESSED / "x_prott5.npy", mmap_mode="r")
    elif smoke:
        log.warning("no ProtT5 embeddings: the smoke test uses random features")
        x_all = rng.standard_normal((len(proteins), 1024)).astype(np.float16)
    else:
        raise SystemExit("x_prott5.npy not found: run cafa5_embed first")
    accs = proteins.accession.tolist()
    ptax = protein_taxa()
    taxa_list, _ = choose_taxa(ptax, min_proteins)
    train = proteins.is_train.to_numpy()
    row_of = {acc: i for i, acc in enumerate(accs)}
    eval_rows = np.array([row_of[p] for p in eval_proteins() if p in row_of], dtype=np.int64)
    sub = np.arange(len(accs))
    if smoke:
        top = int(ptax[ptax.taxon > 0].taxon.value_counts().index[0])
        cand = np.flatnonzero((ptax.taxon.to_numpy() == top) & (train | np.isin(np.arange(len(accs)), eval_rows)))
        sub = np.sort(rng.permutation(cand)[:5000])
        taxa_list = [top]
        log.info("smoke test: %d proteins of taxon %d", len(sub), top)
    pos = np.full(len(accs), -1, dtype=np.int64)
    pos[sub] = np.arange(len(sub))
    train_sub = train[sub]
    ev = pos[eval_rows]
    ev = ev[ev >= 0]
    go = GoGraph(EVAL / "go-basic.obo")
    ys = {asp: sp.load_npz(PROCESSED / f"labels_{asp}.npz").tocsr()[sub] for asp in ASPECTS}
    names = {asp: pd.read_csv(PROCESSED / f"terms_{asp}.tsv", header=None)[0].tolist() for asp in ASPECTS}
    cols = build_columns(go, ys, names, train_sub, 2 if smoke else min_count, zero_shot=False)
    vocab = cols["vocab"]
    y = cols["y"][:, vocab].tocsr()
    col_go, col_aspect = cols["col_go"][vocab], cols["col_aspect"][vocab]
    feats, up, down = go_structure(go)
    meta: dict = {"edges": list(edges), "proteins": len(sub), "terms": len(vocab), "evaluation_proteins": int(len(ev))}
    pp, ipr, annot = [], None, None
    if "string" in edges:
        comb, exp, _ = build_graphs(accs, taxa_list)
        comb, exp = comb[sub][:, sub], exp[sub][:, sub]
        pp += [shrink_normalise(comb, 1.0), shrink_normalise(profile_graph(exp), 1.0)]
        meta["string_edges"] = int(comb.nnz // 2)
    if "ortholog" in edges:
        if ORTHOLOGS.exists():
            o = sp.load_npz(ORTHOLOGS).tocsr()
            if o.shape != (len(accs), len(accs)):
                raise SystemExit(f"{ORTHOLOGS} has shape {o.shape}, not {len(accs)} proteins: run cafa5ctrl.orthologs again")
            o = o[sub][:, sub]
        elif smoke:
            log.warning("no ortholog edges yet: the smoke test uses random ones")
            o = smoke_stand_in("ortholog", len(sub), rng)
        else:
            raise SystemExit(f"{ORTHOLOGS} missing: run python -m cafa5ctrl.orthologs first")
        pp.append(shrink_normalise(o, 1.0))
        meta["ortholog_edges"] = int(o.nnz // 2)
    if "interpro" in edges:
        f = PX / "interpro.npz"
        if f.exists():
            m = sp.load_npz(f).tocsr()
            if m.shape[0] != len(accs):
                raise SystemExit(f"{f} has {m.shape[0]} rows, not {len(accs)} proteins")
            m = m[sub]
        elif smoke:
            log.warning("no InterPro matrix: the smoke test uses a random one")
            m = smoke_stand_in("interpro", len(sub), rng)
        else:
            raise SystemExit(f"{f} missing: run python -m cafa5ext.interpro download && build")
        ipr = interpro_matrix(m)
        meta["interpro_entries"], meta["interpro_edges"] = int(ipr.shape[1]), int(ipr.nnz)
    if "annotation" in edges:
        annot = annotation_edges(y, train_sub, col_go)
        meta["annotation_edges"] = int(len(annot[0]))
    tax_all = taxon_ids(ptax.taxon.to_numpy(), train)[sub]
    ann = cols["ann"]
    data = {"x": np.ascontiguousarray(x_all[sub]).astype(np.float16), "tax": tax_all, "n_taxa": int(tax_all.max()) + 1,
            "pp": pp, "ipr": ipr, "annot": annot, "go_feats": feats, "go_up": up, "go_down": down, "n_go": len(go.ids),
            "y": y, "col_go": col_go, "col_aspect": col_aspect, "ann": ann, "seeds": np.flatnonzero(ann.any(axis=1)),
            "eval": ev, "accessions": [accs[i] for i in sub], "terms": [go.ids[g] for g in col_go], "go": go}  # fmt: skip
    log.info("hetero %s: %s", "+".join(edges) or "no edges", meta)
    return data, meta


# ------------------------------------------------------------------------------------------ stages


def paths():
    from cafa5 import REPORTS as R5
    from cafa5ctrl import REPORTS as RC

    return R5, RC


def prediction_dir(model: str) -> Path:
    from cafa5ctrl import arch

    R5, RC = paths()
    if model in VARIANTS:
        return RC / "hetero" / model
    if model in FUSIONS:
        return RC / "fusion" / model
    if model == "gnn_go":
        return R5 / "gnn" / "gnn_go"
    return arch.prediction_dir(model)


def train(variant: str, seeds: int, device: str, threads: int, smoke: bool, keep_seeds: bool, min_count: int = 5,
          min_proteins: int = 200) -> int:  # fmt: skip
    import torch

    from cafa5.evaluate import evaluate, write_predictions
    from cafa5ctrl.arch import git_commit

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but no GPU is visible")
    t0 = time.time()
    data, meta = build_data(VARIANTS[variant], smoke, min_count, min_proteins)
    n_seeds = 1 if smoke else seeds
    p = np.zeros((len(data["eval"]), len(data["col_go"])), dtype=np.float32)
    per_seed, hist = [], []
    for s in range(n_seeds):
        model, T, hist = fit(data, torch.device(device), seed=s, max_epochs=2 if smoke else 30)
        ps = predict(model, T, data["n_go"], data["eval"])
        p += ps / n_seeds
        if keep_seeds:
            per_seed.append(ps.astype(np.float16))
        log.info("%s seed %d: held-out loss %.4f after %d epochs", variant, s, hist[-1][1], len(hist))
        del model, T
        if device == "cuda":
            torch.cuda.empty_cache()
    if smoke:
        ok = bool(np.isfinite(p).all()) and p.shape[0] == len(data["eval"])
        print(f"smoke test {variant} {'ok' if ok else 'FAILED'}: held-out loss {hist[0][1]:.4f} -> {hist[-1][1]:.4f}, scores {p.shape}")
        return 0 if ok else 1
    _, RC = paths()
    out = prediction_dir(variant)
    out.mkdir(parents=True, exist_ok=True)
    prots = [data["accessions"][i] for i in data["eval"]]
    for k, ps in enumerate(per_seed):
        write_predictions(out / f"predictions_seed{k}.tsv", prots, ps.astype(np.float32), data["terms"], data["go"])
    pred = out / "predictions.tsv"
    write_predictions(pred, prots, p, data["terms"], data["go"])
    with open(RC / "final_runs.log", "a") as f:
        f.write(f"{dt.datetime.now().isoformat(timespec='seconds')}\thetero_{variant}\tedges={'+'.join(VARIANTS[variant]) or 'none'} "
                f"seeds={n_seeds} min_count={min_count}\n")  # fmt: skip
    cells = evaluate(pred, out / "eval", threads=threads)
    cells.to_csv(out / "cells.tsv", sep="\t", index=False)
    meta |= {"variant": variant, "seeds": n_seeds, "seed_files": len(per_seed), "commit": git_commit(),
             "minutes": round((time.time() - t0) / 60, 1)}  # fmt: skip
    (out / "variant.json").write_text(json.dumps(meta, indent=1, default=str) + "\n")
    print(cells.round(4).to_string(index=False))
    return 0


def fuse_all(threads: int = 16) -> list[str]:
    """Write and score the fusions of FUSIONS (unweighted means as cafa5.fuse; one look each)."""
    from cafa5 import EVAL
    from cafa5.evaluate import evaluate
    from cafa5.fuse import ASPECT_CODE, COMPONENTS, fuse, read_scores, write_fused
    from cafa5.naive import eval_proteins
    from cafa5.ontology import GoGraph
    from cafa5.reproduce import find
    from cafa5ctrl.arch import git_commit

    _, RC = paths()
    proteins = pd.Index(sorted(eval_proteins()))
    go = GoGraph(EVAL / "go-basic.obo")
    terms = pd.Index(go.ids)
    term_aspect = np.array([ASPECT_CODE.get(x, -1) for x in go.aspect], dtype=np.int64)
    sources = {"mlp": prediction_dir("mlp") / "predictions.tsv", "h_all": prediction_dir("h_all") / "predictions.tsv",
               **{k: find(v) for k, v in COMPONENTS.items()}}  # fmt: skip
    missing = {k: str(p) for k, p in sources.items() if not Path(p).exists()}
    if missing:
        raise SystemExit(f"prediction files missing: {missing}")
    comp = {k: read_scores(Path(p), proteins, terms) for k, p in sources.items()}
    done = []
    for name, keys in FUSIONS.items():
        out = prediction_dir(name)
        out.mkdir(parents=True, exist_ok=True)
        pred = out / "predictions.tsv"
        p, t, s = fuse([comp[k] for k in keys], len(terms), term_aspect)
        write_fused(pred, p, t, s, proteins, terms)
        with open(RC / "final_runs.log", "a") as f:
            f.write(f"{dt.datetime.now().isoformat(timespec='seconds')}\thetero_{name}\tcomponents={','.join(keys)}\n")
        evaluate(pred, out / "eval", threads=threads).to_csv(out / "cells.tsv", sep="\t", index=False)
        (out / "fusion.json").write_text(json.dumps({"components": keys, "sources": {k: str(sources[k]) for k in keys},
                                                     "commit": git_commit()}, indent=1) + "\n")  # fmt: skip
        done.append(name)
    return done


def holm(p: np.ndarray) -> np.ndarray:
    """Holm-adjusted p-values (monotone, capped at 1)."""
    p = np.asarray(p, dtype=np.float64)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, (len(p) - k) * p[i])
        adj[i] = min(run, 1.0)
    return adj


def verdicts(ct: pd.DataFrame) -> pd.DataFrame:
    """The reading rule per edge type: alone / given the other three, on the ranking score and LK BPO."""
    rows = []
    fam = ct[ct.apply(lambda r: (r.a, r.b) in {(a, b) for a, b, _ in FAMILY}, axis=1)]
    rank = fam[fam.cell == "ranking"].copy()
    rank["p_holm"] = holm(rank.p_not_better.to_numpy()) if len(rank) else []
    p_holm = {(r.a, r.b): r.p_holm for r in rank.itertuples()}
    for a, b, what in FAMILY:
        for cell in ("ranking", "LK BPO"):
            x = fam[(fam.a == a) & (fam.b == b) & (fam.cell == cell)]
            if x.empty:
                continue
            r = x.iloc[0]
            ph = p_holm.get((a, b), np.nan) if cell == "ranking" else np.nan
            ok = r["diff"] > SPREAD[cell] and r.lo > 0 and (cell != "ranking" or ph < 0.05)
            rows.append({"edge type": what.split(":")[0], "contrast": what.split(": ")[1], "cell": cell, "diff": r["diff"],
                         "lo": r.lo, "hi": r.hi, "p_not_better": r.p_not_better, "p_holm": ph,
                         "adds value": "yes" if ok else "no"})  # fmt: skip
    return pd.DataFrame(rows)


def report(boot: int = 1000, seed: int = 0, resample: str = "joint") -> pd.DataFrame:
    import importlib.util

    from cafa5 import EVAL, ROOT
    from cafa5ctrl.arch import contrast_rows
    from cafa5stack import report as srep

    spec = importlib.util.spec_from_file_location("paper_data", ROOT / "paper_cafa5" / "paper_data.py")
    pdm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pdm)
    _, RC = paths()
    models = list(dict.fromkeys([*VARIANTS, *FUSIONS, *(m for a, b, _ in CONTRASTS for m in (a, b))]))
    dirs = {m: prediction_dir(m) for m in models}
    have = {m: d for m, d in dirs.items() if (d / "predictions.tsv").exists()}
    if len(have) < len(dirs):
        log.warning("not yet available (left out): %s", ", ".join(sorted(set(dirs) - set(have))))
    cells = srep.load_cells(EVAL, EVAL / "go-basic.obo")
    with open(RC / "final_runs.log", "a") as f:
        f.write(f"{dt.datetime.now().isoformat(timespec='seconds')}\thetero_report\tboot={boot} resample={resample} "
                f"models={len(have)} (rescoring of existing prediction files, no new configuration)\n")  # fmt: skip
    weights = pdm.make_weights(cells, boot, seed, resample)
    series, score_rows = {}, []
    for m, d in have.items():
        log.info("scoring %s", m)
        s = pdm.series(pdm.score_model(m, d, cells, weights, {}), None)
        series[m] = {pdm.cell_name(c): v for c, v in s.items()}
        row = {"model": m, "edges": "+".join(VARIANTS[m]) if m in VARIANTS else ""}
        for c, (p, b, _) in series[m].items():
            row[c] = p
            if c == "ranking":
                row["ranking_lo"], row["ranking_hi"] = pdm.interval(b)
        score_rows.append(row)
    scores = pd.DataFrame(score_rows)
    ct = contrast_rows(series, CONTRASTS, [])
    vd = verdicts(ct) if len(ct) else pd.DataFrame()
    out = RC / "hetero"
    out.mkdir(parents=True, exist_ok=True)
    scores.to_csv(out / "scores.tsv", sep="\t", index=False)
    ct.to_csv(out / "contrasts.tsv", sep="\t", index=False)
    vd.to_csv(out / "edges.tsv", sep="\t", index=False)
    lines = ["# One heterogeneous graph: which edge types add value? (cafa5ctrl.hetero)", "",
             f"Paired bootstrap over evaluation proteins ({boot} resamples, {resample}); run-to-run spread of the unchanged GNN: "
             f"{SPREAD['ranking']} ranking score, {SPREAD['LK BPO']} LK BPO. Rules: module docstring.", "",
             "## Edge types (primary family, Holm on the ranking score)", "", vd.round(4).to_string(index=False) if len(vd) else "(none yet)",
             "", "## Scores", "", scores.round(4).to_string(index=False), "", "## Contrasts (ranking score)", "",
             ct[ct.cell == "ranking"].round(4).to_string(index=False) if len(ct) else "(none yet)", ""]  # fmt: skip
    (out / "REPORT.md").write_text("\n".join(lines))
    print("\n".join(lines))
    return ct


def plan() -> str:
    from cafa5ctrl.arch import git_commit

    text = [f"cafa5ctrl.hetero plan at commit {git_commit()} ({dt.datetime.now().isoformat(timespec='seconds')})", "", "variants:"]
    text += [f"  {v:<22} {'+'.join(e) or 'none'}" for v, e in VARIANTS.items()]
    text += ["", "fusions:"] + [f"  {k}: {', '.join(v)}" for k, v in FUSIONS.items()]
    text += ["", "contrasts (the first eight are the Holm family):"] + [f"  {a} - {b}: {w}" for a, b, w in CONTRASTS]
    text += ["", f"rule: diff > spread {SPREAD} and paired 95% interval above 0 and (ranking) Holm p < 0.05"]
    return "\n".join(text)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["plan", "train", "fuse", "report"])
    ap.add_argument("--variant", choices=list(VARIANTS))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--smoke", action="store_true", help="train: 2 epochs on a few thousand proteins of one species, nothing scored")
    ap.add_argument("--keep-seeds", action="store_true", help="train: also write predictions_seed<k>.tsv")
    ap.add_argument("--min-count", type=int, default=5)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resample", choices=["joint", "cell"], default="joint")
    a = ap.parse_args(list(sys.argv[1:] if argv is None else argv))
    if a.stage == "plan":
        print(plan())
        return 0
    if a.stage == "train":
        if not a.variant:
            ap.error("train needs --variant")
        return train(a.variant, a.seeds, a.device, a.threads, a.smoke, a.keep_seeds and not a.smoke, a.min_count)
    if a.stage == "fuse":
        fuse_all(a.threads)
        return 0
    report(a.boot, a.seed, a.resample)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
