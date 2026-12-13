"""The GNN with GO in the model: protein-GO link prediction on top of message passing over the STRING network.

    python -m cafa5.gnn_go --smoke                      # minutes: 2 epochs on a few thousand proteins, no scoring, no log entry
    python -m cafa5.gnn_go [--seeds 3] [--device cuda]  # full run (needs cafa5_embed and cafa5_string.sh)

This is a new model next to ``cafa5.gnn`` (which stays as it is): there the output is one linear layer with one column per
training term, so a term has no meaning beyond its column. Here GO is part of the network and every term is a node:

* **protein side** (HinSAGE style): ProtT5 + taxon embedding, two message-passing layers over the relations STRING
  (combined >= 400, E45c shrinkage) and the shared-partner profile graph (E47r). Per layer, every relation gives a
  message ``W_r mean(neighbours)``; a learned attention over the relations (per protein) weights them; the update is
  ``h + gate * gelu(W [h || messages])`` with a learned gate, LayerNorm; relations are dropped with probability 0.25 in
  training. (Attention is over relations, not over single neighbours: the whole 284k-node graph is processed per step.)
* **GO side**: all GO terms of the three aspects are nodes of the ontology graph. A term encoder gives each one a vector
  from structural inputs (aspect, number of ancestors / descendants / parents / children) and, for terms of the training
  vocabulary, a trainable ID embedding (dropped with probability 0.5 per term in training, zero for every other term),
  followed by 3 R-GCN layers over is_a-like parent -> child and child -> parent edges. A term that was never annotated is
  therefore embedded from its position in GO and from its neighbours' embeddings.
* **link prediction**: ``score(p, t) = logsumexp_k <F_pk, H_t> / sqrt(d) + b(H_t) + prior_t + sum_r gamma_{r,aspect(t)} z_{r,p,t}``
  with K = 4 facets F of the protein, the term vectors H_t, a fixed log-odds prior from the training frequency, and the
  guilt-by-association share ``z`` of the thesis (the share of a protein's neighbours that carry the term, own labels never
  included, E38b). Trained with BCE on the proteins annotated in the aspect and on the terms with at least ``--min-count``
  training proteins; at prediction every GO term of the three aspects is scored (``--no-zero-shot`` restricts it to the
  training vocabulary). Rare and unseen terms start from the training-frequency prior (>= 1 / number of training proteins),
  so they surface in the predictions only when the protein and the term vectors support them.

Predictions for the evaluation proteins go to ``reports/cafa5/gnn/<name>/`` and are scored once (a line in
``reports/cafa5/final_runs.log``); ``--smoke`` scores nothing.
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging
import time

import numpy as np
import scipy.sparse as sp

from cafa5.gnn import neighbour_shares, to_torch_sparse  # noqa: F401  (re-exported for cafa6)

log = logging.getLogger(__name__)
TAXON_DIM = 32
ASPECT_NAMES = ("BPO", "MFO", "CCO")


# ------------------------------------------------------------------------------------------ GO structure


def go_structure(go) -> tuple[np.ndarray, sp.csr_matrix, sp.csr_matrix]:
    """(standardised term features (n_go x 7), child <- mean of parents, parent <- mean of children) over all GO terms."""
    n = len(go.ids)
    rows = np.concatenate([np.full(len(p), i) for i, p in enumerate(go.parents)] or [np.zeros(0, int)]).astype(np.int64)
    cols = np.concatenate([np.array(p, dtype=np.int64) for p in go.parents] or [np.zeros(0, np.int64)])
    edge = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(n, n))  # child -> parent
    n_par = np.asarray(edge.sum(axis=1)).ravel()
    n_chi = np.asarray(edge.sum(axis=0)).ravel()
    up = sp.diags(1.0 / np.maximum(n_par, 1)) @ edge  # a term receives the mean of its parents
    down = sp.diags(1.0 / np.maximum(n_chi, 1)) @ edge.T  # a term receives the mean of its children
    clo = go.closure().astype(np.float32)
    n_anc = np.asarray(clo.sum(axis=1)).ravel() - 1
    n_desc = np.asarray(clo.sum(axis=0)).ravel() - 1
    asp = np.stack([(go.aspect == a).astype(np.float32) for a in ASPECT_NAMES], axis=1)
    feats = np.column_stack([asp, np.log1p(n_anc), np.log1p(n_desc), np.log1p(n_par), np.log1p(n_chi)]).astype(np.float32)
    feats = (feats - feats.mean(axis=0)) / (feats.std(axis=0) + 1e-6)
    return feats, up.tocsr().astype(np.float32), down.tocsr().astype(np.float32)


# ------------------------------------------------------------------------------------------ columns (the scored GO terms)


def build_columns(go, ys: dict, names: dict, train_sub: np.ndarray, min_count: int, zero_shot: bool = True) -> dict:
    """Label matrix over the scored GO terms. ``ys[asp]`` (N x len(names[asp])) are the propagated labels of the aspect.

    Columns = every term of the label files that is a current GO term, then (``zero_shot``) every other GO term of the
    three aspects as an all-zero column. ``vocab`` = columns with >= ``min_count`` training proteins (trained on).
    Returns y (csr float32), col_go (GO index per column), col_aspect, vocab, ann (N x 3, annotated in a vocabulary
    term of the aspect, training proteins only)."""
    tr = np.flatnonzero(train_sub)
    blocks, col_go = [], []
    for asp in ASPECT_NAMES:
        y = ys[asp].tocsr()
        g = np.array([go.index.get(go.primary(t) or "", -1) for t in names[asp]], dtype=np.int64)
        ok = np.flatnonzero((g >= 0) & (go.aspect[np.maximum(g, 0)] == asp))
        blocks.append(y[:, ok])
        col_go.append(g[ok])
    have = np.concatenate(col_go) if col_go else np.zeros(0, np.int64)
    if zero_shot:
        extra = np.setdiff1d(np.flatnonzero(np.isin(go.aspect, ASPECT_NAMES)), have)
        blocks.append(sp.csr_matrix((blocks[0].shape[0], len(extra)), dtype=np.float32))
        col_go.append(extra)
    y_all = sp.hstack(blocks).tocsr().astype(np.float32)
    y_all.data[:] = 1.0
    col_go = np.concatenate(col_go)
    col_aspect = np.array([ASPECT_NAMES.index(a) for a in go.aspect[col_go]], dtype=np.int64)
    counts = np.asarray(y_all[tr].sum(axis=0)).ravel()
    vocab = np.flatnonzero(counts >= min_count)
    ann = np.zeros((y_all.shape[0], 3), dtype=bool)
    for ai in range(3):
        cols = vocab[col_aspect[vocab] == ai]
        ann[:, ai] = y_all[:, cols].getnnz(axis=1) > 0
    ann &= train_sub[:, None]
    return {"y": y_all, "col_go": col_go, "col_aspect": col_aspect, "vocab": vocab, "ann": ann, "counts": counts}


# ------------------------------------------------------------------------------------------ model


def make_net(d_in, n_taxa, n_rel, n_term_feat, n_go, d=512, d_term=256, K=4, layers=2, term_layers=3, dropout=0.3,
             rel_dropout=0.25, id_dropout=0.5):  # fmt: skip
    import torch
    from torch import nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.tax = nn.Embedding(n_taxa, TAXON_DIM)
            self.inp = nn.Linear(d_in + TAXON_DIM, d)
            self.rel_l = nn.ModuleList([nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(n_rel)]) for _ in range(layers)])
            self.att_p = nn.ModuleList([nn.Linear(2 * d, d // 4) for _ in range(layers)])
            self.att_q = nn.ModuleList([nn.Linear(d // 4, 1, bias=False) for _ in range(layers)])
            self.upd = nn.ModuleList([nn.Linear(2 * d, d) for _ in range(layers)])
            self.gate = nn.ModuleList([nn.Linear(2 * d, d) for _ in range(layers)])
            self.norm = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])
            self.t_inp = nn.Linear(n_term_feat, d_term)
            self.t_id = nn.Embedding(n_go, d_term)
            nn.init.normal_(self.t_id.weight, std=1.0)
            self.t_self = nn.ModuleList([nn.Linear(d_term, d_term) for _ in range(term_layers)])
            self.t_up = nn.ModuleList([nn.Linear(d_term, d_term, bias=False) for _ in range(term_layers)])
            self.t_down = nn.ModuleList([nn.Linear(d_term, d_term, bias=False) for _ in range(term_layers)])
            self.t_norm = nn.ModuleList([nn.LayerNorm(d_term) for _ in range(term_layers)])
            self.facets = nn.Linear(d, K * d_term)
            self.t_bias = nn.Linear(d_term, 1)
            self.gamma = nn.Parameter(torch.ones(n_rel, 3))  # guilt-by-association weight per relation and aspect
            self.drop = nn.Dropout(dropout)
            self.rel_dropout, self.id_dropout, self.n_rel, self.K, self.d_term = rel_dropout, id_dropout, n_rel, K, d_term
            self.tg = None  # the GO graph tensors (set_terms)

        def set_terms(self, feats, up, down, device):
            self.tg = (torch.from_numpy(feats).to(device), to_torch_sparse(up, device), to_torch_sparse(down, device))

        def relation_mask(self):
            if not self.training or self.rel_dropout <= 0 or self.n_rel == 1:
                return [True] * self.n_rel
            use = (torch.rand(self.n_rel) >= self.rel_dropout).tolist()
            return use if any(use) else [True] * self.n_rel

        def graph(self, x, tax, adjs, use):
            h = self.drop(torch.relu(self.inp(torch.cat([x, self.tax(tax)], dim=1))))
            for li in range(len(self.upd)):
                msgs = [self.rel_l[li][r](torch.sparse.mm(adj, h)) for r, adj in enumerate(adjs) if use[r]]
                score = torch.cat([self.att_q[li](torch.tanh(self.att_p[li](torch.cat([h, m], dim=1)))) for m in msgs], dim=1)
                alpha = torch.softmax(score, dim=1)  # attention over the relations, per protein
                agg = sum(alpha[:, i : i + 1] * m for i, m in enumerate(msgs))
                c = torch.cat([h, agg], dim=1)
                h = self.norm[li](h + self.drop(torch.sigmoid(self.gate[li](c)) * torch.nn.functional.gelu(self.upd[li](c))))
            return h

        def terms(self, in_vocab):
            """H for every GO term; ``in_vocab`` (n_go, float 0/1) marks the terms that have an ID embedding."""
            feats, up, down = self.tg
            ids = self.t_id.weight * in_vocab[:, None]
            if self.training and self.id_dropout > 0:
                ids = ids * (torch.rand(ids.shape[0], 1, device=ids.device) >= self.id_dropout).float()
            h = self.t_inp(feats) + ids
            for ls, lu, ld, nm in zip(self.t_self, self.t_up, self.t_down, self.t_norm):
                h = nm(h + torch.nn.functional.gelu(ls(h) + lu(torch.sparse.mm(up, h)) + ld(torch.sparse.mm(down, h))))
            return h

        def logits(self, h_batch, zs, use, H_cols, prior, col_aspect):
            """(B x T) logits of the terms with vectors ``H_cols`` (T x d_term), prior (T), aspect per term (T)."""
            f = self.facets(h_batch).view(h_batch.shape[0], self.K, self.d_term)
            dots = torch.einsum("bkd,td->bkt", f, H_cols) / self.d_term**0.5
            out = torch.logsumexp(dots, dim=1) + self.t_bias(H_cols).squeeze(-1)[None, :] + prior[None, :]
            for r, z in enumerate(zs):
                if use[r]:
                    out = out + z * self.gamma[r][col_aspect][None, :]
            return out

    return Net()


def _in_vocab(data: dict, device):
    import torch

    v = np.zeros(len(data["go"].ids), dtype=np.float32)
    v[data["col_go"][data["vocab"]]] = 1.0
    return torch.from_numpy(v).to(device)


def make_data(x, tax_all, n_taxa, adjs, cols: dict, z, rows, seeds_pos, go, n_train: int) -> dict:
    """Everything ``fit`` / ``predict_rows`` need; ``cols`` is the result of ``build_columns``."""
    feats, up, down = go_structure(go)
    freq = np.clip(cols["counts"] / max(n_train, 1), 1.0 / max(n_train, 1), 1 - 1e-6)
    return {"x": x, "tax": tax_all, "adjs": adjs, "y": cols["y"], "z": z, "rows": rows, "seeds_pos": seeds_pos,
            "ann": cols["ann"][rows], "col_aspect": cols["col_aspect"], "col_go": cols["col_go"], "vocab": cols["vocab"],
            "prior": np.log(freq / (1 - freq)).astype(np.float32), "n_taxa": n_taxa, "go": go,
            "go_feats": feats, "go_up": up, "go_down": down}  # fmt: skip


def fit(data: dict, device, seed: int = 0, max_epochs: int = 30, patience: int = 5, batch: int = 4096, lr: float = 1e-3) -> tuple:
    """Train one model on the vocabulary terms. Returns (model, ctx, history) with history = [(train loss, held-out loss)]."""
    import torch
    import torch.nn.functional as F

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    n_rel = len(data["adjs"])
    vocab = data["vocab"]
    model = make_net(data["x"].shape[1], data["n_taxa"], n_rel, data["go_feats"].shape[1], len(data["go"].ids)).to(device)
    model.set_terms(data["go_feats"], data["go_up"], data["go_down"], device)
    x = torch.from_numpy(data["x"]).to(device).float()
    tax = torch.from_numpy(data["tax"]).to(device)
    adjs = [to_torch_sparse(a, device) for a in data["adjs"]]
    y = data["y"].tocsr()[:, vocab].tocsr()
    zv = [z[:, vocab].tocsr() for z in data["z"]]
    ann = torch.from_numpy(data["ann"]).to(device)
    col_aspect = torch.from_numpy(data["col_aspect"][vocab]).to(device)
    prior = torch.from_numpy(data["prior"][vocab]).to(device)
    col_go = torch.from_numpy(data["col_go"][vocab]).to(device)
    in_vocab = _in_vocab(data, device)
    rows_t = torch.from_numpy(data["rows"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    order = rng.permutation(data["seeds_pos"])
    n_val = max(1, len(order) // 20)
    val, tr = order[:n_val], order[n_val:]

    def loss_of(h, H, pos, use):
        zs = [torch.from_numpy(z[pos].toarray().astype(np.float32)).to(device) for z in zv]
        yb = torch.from_numpy(y[data["rows"][pos]].toarray().astype(np.float32)).to(device)
        pt = torch.from_numpy(pos).to(device)
        mask = ann[pt][:, col_aspect].float()
        lg = model.logits(h[rows_t[pt]], zs, use, H[col_go], prior, col_aspect)
        return (F.binary_cross_entropy_with_logits(lg, yb, reduction="none") * mask).sum() / mask.sum().clamp(min=1)

    best, best_state, bad, history = np.inf, None, 0, []
    for epoch in range(1, max_epochs + 1):
        model.train()
        t0 = time.time()
        tr = rng.permutation(tr)
        tot, nb = 0.0, 0
        for i in range(0, len(tr), batch):
            use = model.relation_mask()
            h = model.graph(x, tax, adjs, use)
            H = model.terms(in_vocab)
            loss = loss_of(h, H, tr[i : i + batch], use)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot, nb = tot + loss.item(), nb + 1
        model.eval()
        with torch.no_grad():
            h = model.graph(x, tax, adjs, [True] * n_rel)
            H = model.terms(in_vocab)
            v = float(np.mean([loss_of(h, H, val[i : i + batch], [True] * n_rel).item() for i in range(0, len(val), batch)]))
        history.append((tot / max(nb, 1), v))
        log.info("  epoch %2d train %.5f held-out %.5f (%.0fs)", epoch, tot / max(nb, 1), v, time.time() - t0)
        if v < best - 1e-6:
            best, bad = v, 0
            best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, (x, tax, adjs, device), history


def predict_rows(models, ctx, data: dict, positions: np.ndarray, batch: int = 1024) -> np.ndarray:
    """Mean sigmoid score over ``models`` of every scored GO term (len(positions) x n_columns) for the rows at ``positions``."""
    import torch

    models = models if isinstance(models, (list, tuple)) else [models]
    x, tax, adjs, device = ctx
    use = [True] * len(adjs)
    col_aspect = torch.from_numpy(data["col_aspect"]).to(device)
    prior = torch.from_numpy(data["prior"]).to(device)
    col_go = torch.from_numpy(data["col_go"]).to(device)
    in_vocab = _in_vocab(data, device)
    rows_t = torch.from_numpy(data["rows"]).to(device)
    out = np.zeros((len(positions), len(data["col_go"])), dtype=np.float32)
    with torch.no_grad():
        for m in models:
            m.eval()
            h = m.graph(x, tax, adjs, use)
            H = m.terms(in_vocab)[col_go]
            for i in range(0, len(positions), batch):
                pos = positions[i : i + batch]
                zs = [torch.from_numpy(z[pos].toarray().astype(np.float32)).to(device) for z in data["z"]]
                g = rows_t[torch.from_numpy(pos).to(device)]
                out[i : i + len(pos)] += torch.sigmoid(m.logits(h[g], zs, use, H, prior, col_aspect)).cpu().numpy() / len(models)
    return out


# ------------------------------------------------------------------------------------------ CAFA5 run


def main(argv: list[str] | None = None) -> int:
    import pandas as pd
    import torch

    from cafa5 import ASPECTS, EVAL, REPORTS
    from cafa5.data import PROCESSED
    from cafa5.evaluate import evaluate, write_predictions
    from cafa5.mlp import taxon_ids
    from cafa5.naive import eval_proteins
    from cafa5.net import profile_graph, shrink_normalise
    from cafa5.ontology import GoGraph
    from cafa5.string_net import build_graphs, choose_taxa, protein_taxa

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true", help="a few thousand proteins of one species, 2 epochs, nothing scored")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--min-count", type=int, default=5)
    ap.add_argument("--min-proteins", type=int, default=200)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--no-zero-shot", action="store_true", help="score only the training vocabulary")
    ap.add_argument("--name", default="gnn_go")
    a = ap.parse_args(argv)
    if a.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but no GPU is visible")
    device = torch.device(a.device)
    proteins = pd.read_parquet(PROCESSED / "proteins.parquet")
    have_x = (PROCESSED / "x_prott5.npy").exists() and (PROCESSED / "x_prott5_missing.npy").exists()
    if have_x:
        if np.load(PROCESSED / "x_prott5_missing.npy").any() and not a.smoke:
            raise SystemExit("some proteins still have no embedding: finish cafa5_embed first")
        x_all = np.load(PROCESSED / "x_prott5.npy", mmap_mode="r" if a.smoke else None)
    elif a.smoke:
        log.warning("no ProtT5 embeddings yet: the smoke test uses random features")
        x_all = np.random.default_rng(0).standard_normal((len(proteins), 1024)).astype(np.float16)
    else:
        raise SystemExit("x_prott5.npy not found: run cafa5_embed first")
    accs = proteins.accession.tolist()
    ptax = protein_taxa()
    taxa_list, _ = choose_taxa(ptax, a.min_proteins)
    train = proteins.is_train.to_numpy()
    row_of = {acc: i for i, acc in enumerate(accs)}
    eval_rows = np.array([row_of[p] for p in eval_proteins() if p in row_of])
    keep = None
    if a.smoke:
        top = int(ptax[ptax.taxon > 0].taxon.value_counts().index[0])
        cand = np.flatnonzero((ptax.taxon.to_numpy() == top) & (train | np.isin(np.arange(len(accs)), eval_rows)))
        keep = np.sort(np.random.default_rng(0).permutation(cand)[:5000])
        taxa_list = [top]
        log.info("smoke test: %d proteins of taxon %d", len(keep), top)
    comb, exp, _ = build_graphs(accs, taxa_list)
    if keep is not None:
        comb, exp = comb[keep][:, keep], exp[keep][:, keep]
    log.info("STRING: %d edges over %d taxa", comb.nnz // 2, len(taxa_list))
    adjs = [shrink_normalise(comb, 1.0), shrink_normalise(profile_graph(exp), 1.0)]
    sub = np.arange(len(accs)) if keep is None else keep
    pos_in_sub = {int(g): i for i, g in enumerate(sub)}
    x = np.ascontiguousarray(x_all[sub]).astype(np.float16)
    tax_all = taxon_ids(ptax.taxon.to_numpy(), train)[sub]
    train_sub = train[sub]
    ev_sub = np.array([pos_in_sub[int(r)] for r in eval_rows if int(r) in pos_in_sub], dtype=np.int64)
    go = GoGraph(EVAL / "go-basic.obo")
    ys = {asp: sp.load_npz(PROCESSED / f"labels_{asp}.npz").tocsr()[sub] for asp in ASPECTS}
    names = {asp: pd.read_csv(PROCESSED / f"terms_{asp}.tsv", header=None)[0].tolist() for asp in ASPECTS}
    cols = build_columns(go, ys, names, train_sub, 2 if a.smoke else a.min_count, not a.no_zero_shot)
    y_train = sp.diags(train_sub.astype(np.float32)) @ cols["y"]
    seeds_global = np.flatnonzero(cols["ann"].any(axis=1))
    rows = np.union1d(seeds_global, ev_sub).astype(np.int64)
    seeds_pos, ev_pos = np.searchsorted(rows, seeds_global), np.searchsorted(rows, ev_sub)
    log.info("%d nodes, %d seed proteins, %d evaluation proteins, %d trained terms, %d scored terms",
             len(sub), len(seeds_global), len(ev_sub), len(cols["vocab"]), len(cols["col_go"]))  # fmt: skip
    z = [neighbour_shares(s, y_train, rows) for s in adjs]
    data = make_data(x, tax_all, int(tax_all.max()) + 1, adjs, cols, z, rows, seeds_pos, go, int(train_sub.sum()))
    n_seeds = 1 if a.smoke else a.seeds
    models = []
    for seed in range(n_seeds):
        model, ctx, hist = fit(data, device, seed=seed, max_epochs=2 if a.smoke else 30)
        models.append(model)
        log.info("GNN-GO seed %d trained: held-out loss %.4f after %d epochs", seed, hist[-1][1], len(hist))
    p = predict_rows(models, ctx, data, ev_pos)
    if a.smoke:
        ok = np.isfinite(p).all() and p.shape[0] == len(ev_pos)
        print(f"smoke test {'ok' if ok else 'FAILED'}: held-out loss {hist[0][1]:.4f} -> {hist[-1][1]:.4f}, "
              f"scores {p.shape} (vocabulary {len(cols['vocab'])}), mean {p.mean():.4f}")  # fmt: skip
        return 0 if ok else 1
    out = REPORTS / "gnn" / a.name
    out.mkdir(parents=True, exist_ok=True)
    pred = out / "predictions.tsv"
    write_predictions(pred, [accs[sub[i]] for i in ev_sub], p, [go.ids[g] for g in cols["col_go"]], go)
    with open(REPORTS / "final_runs.log", "a") as f:
        f.write(f"{dt.datetime.now().isoformat(timespec='seconds')}\t{a.name}\tseeds={n_seeds}\tzero_shot={not a.no_zero_shot}\n")
    table = evaluate(pred, out / "eval", threads=a.threads)
    table.to_csv(out / "cells.tsv", sep="\t", index=False)
    print(table.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
