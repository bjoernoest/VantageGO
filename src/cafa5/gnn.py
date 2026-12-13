"""K3: the GNN on the CAFA5 STRING graph (E45c, E47r, E38b ideas), scored once on the final ground truth.

    python -m cafa5.gnn --smoke                      # minutes: 2 epochs on a few thousand proteins, no scoring, no log entry
    python -m cafa5.gnn [--seeds 3] [--device cuda]  # full run (needs cafa5_embed and cafa5_string.sh)

Model (a compact re-implementation, not ``gobp.models.gnn``, which is bound to the seven-species ``Task``):

* nodes = all proteins; input = ProtT5 (1024) + a taxon embedding (32), projected to ``d`` = 512;
* relations = STRING (combined score >= 400) and the shared-partner profile graph of the experimental STRING network
  (E47r, ``cafa5.net.profile_graph``); two message-passing layers, one weight matrix per relation plus a self weight,
  residual + LayerNorm; every relation is dropped with probability 0.25 per step in training (E31);
* E45c: a relation's messages are the neighbour mean with weights w / (sum of the receiver's weights + 1), so a protein
  with few or weak edges gets a weaker message;
* guilt by association on top of the encoder (the label-as-input of the thesis, in its E35 form): for every relation the
  share of a protein's neighbours that carry each term, scaled by one learned weight per relation and aspect, is added to
  the logit. The share is computed without self-loops, so a protein's own labels never enter its input (E38b: the
  evaluation proteins' known annotations are not echoed, which matters for PK);
* output = one linear layer over the terms with at least ``--min-count`` training proteins, three aspects, BCE per aspect
  over the proteins annotated in that aspect, AdamW 1e-3, early stopping on a random 5% of the annotated proteins.

Whole-graph message passing per step (all ~284k proteins, one sparse product per relation and layer) and a mini-batch of
seeds for the loss. Predictions for the evaluation proteins go to ``reports/cafa5/gnn/<name>/`` and are scored once (a line
in ``reports/cafa5/final_runs.log``); ``--smoke`` scores nothing.
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging
import time

import numpy as np
import scipy.sparse as sp

from cafa5.net import shrink_normalise

log = logging.getLogger(__name__)
TAXON_DIM = 32


def to_torch_sparse(m: sp.spmatrix, device):
    import torch

    coo = m.tocoo()
    idx = torch.from_numpy(np.vstack([coo.row, coo.col]).astype(np.int64))
    val = torch.from_numpy(coo.data.astype(np.float32))
    return torch.sparse_coo_tensor(idx, val, coo.shape).coalesce().to(device)


def drop_diagonal(a: sp.csr_matrix) -> sp.csr_matrix:
    a = (a - sp.diags(a.diagonal())).tocsr()
    a.eliminate_zeros()
    return a


def neighbour_shares(s: sp.csr_matrix, y: sp.csr_matrix, rows: np.ndarray, chunk: int = 20000) -> sp.csr_matrix:
    """Guilt by association: S[rows] @ Y without self-loops, in row chunks (rows follow ``rows``)."""
    s = drop_diagonal(s)
    parts = [(s[rows[i : i + chunk]] @ y).tocsr() for i in range(0, len(rows), chunk)]
    return sp.vstack(parts).tocsr() if parts else sp.csr_matrix((0, y.shape[1]), dtype=np.float32)


def make_net(d_in, n_taxa, n_rel, n_out, col_aspect, bias, d=512, layers=2, dropout=0.3, rel_dropout=0.25):
    import torch
    from torch import nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.tax = nn.Embedding(n_taxa, TAXON_DIM)
            self.inp = nn.Linear(d_in + TAXON_DIM, d)
            self.self_l = nn.ModuleList([nn.Linear(d, d) for _ in range(layers)])
            self.rel_l = nn.ModuleList(
                [nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(n_rel)]) for _ in range(layers)]
            )
            self.norm = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])
            self.out = nn.Linear(d, n_out)
            with torch.no_grad():
                self.out.bias.copy_(torch.from_numpy(bias.astype(np.float32)))
            self.gamma = nn.Parameter(torch.ones(n_rel, 3))  # guilt-by-association weight per relation and aspect
            self.register_buffer("col_aspect", torch.from_numpy(col_aspect.astype(np.int64)))
            self.drop = nn.Dropout(dropout)
            self.rel_dropout = rel_dropout
            self.n_rel = n_rel

        def relation_mask(self):
            if not self.training or self.rel_dropout <= 0 or self.n_rel == 1:
                return [True] * self.n_rel
            use = (torch.rand(self.n_rel) >= self.rel_dropout).tolist()
            return use if any(use) else [True] * self.n_rel

        def graph(self, x, tax, adjs, use):
            h = self.drop(torch.relu(self.inp(torch.cat([x, self.tax(tax)], dim=1))))
            for sl, rl, nm in zip(self.self_l, self.rel_l, self.norm):
                m = sl(h)
                for r, adj in enumerate(adjs):
                    if use[r]:
                        m = m + rl[r](torch.sparse.mm(adj, h))
                h = nm(h + self.drop(torch.relu(m)))
            return h

        def logits(self, h_batch, zs, use):
            out = self.out(h_batch)
            for r, z in enumerate(zs):
                if use[r]:
                    out = out + z * self.gamma[r][self.col_aspect][None, :]
            return out

    return Net()


def fit(data: dict, device, seed: int = 0, max_epochs: int = 30, patience: int = 5, batch: int = 4096,
        d: int = 512, lr: float = 1e-3) -> tuple:
    """Train one model. ``data``: x (float16 N x D), tax (int64 N), adjs (list of csr, normalised), y (csr N x V),
    z (list of csr, one row per ``rows`` entry), rows (global ids of the seed/eval rows), seeds_pos (positions in rows of the
    annotated training proteins), ann (bool, len(rows) x 3: annotated in the aspect), col_aspect (V), n_taxa."""
    import torch
    import torch.nn.functional as F

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    n_rel = len(data["adjs"])
    y = data["y"].tocsr()
    freq = np.asarray(y[data["rows"][data["seeds_pos"]]].sum(axis=0)).ravel() / max(len(data["seeds_pos"]), 1)
    p = np.clip(freq, 1e-6, 1 - 1e-6)
    model = make_net(data["x"].shape[1], data["n_taxa"], n_rel, y.shape[1], data["col_aspect"], np.log(p / (1 - p)), d=d)
    model = model.to(device)
    x = torch.from_numpy(data["x"]).to(device).float()
    tax = torch.from_numpy(data["tax"]).to(device)
    adjs = [to_torch_sparse(a, device) for a in data["adjs"]]
    col_aspect = torch.from_numpy(data["col_aspect"]).to(device)
    ann = torch.from_numpy(data["ann"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    order = rng.permutation(data["seeds_pos"])
    n_val = max(1, len(order) // 20)
    val, tr = order[:n_val], order[n_val:]
    rows_t = torch.from_numpy(data["rows"]).to(device)

    def batch_tensors(pos):
        zs = [torch.from_numpy(z[pos].toarray().astype(np.float32)).to(device) for z in data["z"]]
        yb = torch.from_numpy(y[data["rows"][pos]].toarray().astype(np.float32)).to(device)
        mask = ann[torch.from_numpy(pos).to(device)][:, col_aspect].float()
        return zs, yb, mask, rows_t[torch.from_numpy(pos).to(device)]

    def loss_of(h, pos, use):
        zs, yb, mask, g = batch_tensors(pos)
        lg = model.logits(h[g], zs, use)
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
            loss = loss_of(h, tr[i : i + batch], use)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot, nb = tot + loss.item(), nb + 1
        model.eval()
        with torch.no_grad():
            h = model.graph(x, tax, adjs, [True] * n_rel)
            v = float(np.mean([loss_of(h, val[i : i + batch], [True] * n_rel).item() for i in range(0, len(val), batch)]))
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


def predict_rows(model, ctx, data, positions: np.ndarray, batch: int = 2048) -> np.ndarray:
    """Sigmoid scores (len(positions) x V) of the rows at ``positions`` (indices into ``data['rows']``)."""
    import torch

    x, tax, adjs, device = ctx
    use = [True] * len(adjs)
    out = []
    with torch.no_grad():
        h = model.graph(x, tax, adjs, use)
        for i in range(0, len(positions), batch):
            pos = positions[i : i + batch]
            zs = [torch.from_numpy(z[pos].toarray().astype(np.float32)).to(device) for z in data["z"]]
            g = torch.from_numpy(data["rows"][pos]).to(device)
            out.append(torch.sigmoid(model.logits(h[g], zs, use)).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, data["y"].shape[1]), np.float32)


def main(argv: list[str] | None = None) -> int:
    import pandas as pd
    import torch

    from cafa5 import ASPECTS, EVAL, RAW, REPORTS
    from cafa5.data import PROCESSED
    from cafa5.evaluate import evaluate, write_predictions
    from cafa5.mlp import taxon_ids
    from cafa5.naive import eval_proteins
    from cafa5.net import profile_graph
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
    ap.add_argument("--no-shrink", action="store_true", help="plain neighbour mean instead of E45c (ablation)")
    ap.add_argument("--name", default="gnn_string")
    a = ap.parse_args(argv)
    if a.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but no GPU is visible")
    device = torch.device(a.device)
    proteins = pd.read_parquet(PROCESSED / "proteins.parquet")
    have_x = (PROCESSED / "x_prott5.npy").exists() and (PROCESSED / "x_prott5_missing.npy").exists()
    if have_x:
        miss = np.load(PROCESSED / "x_prott5_missing.npy")
        if miss.any() and not a.smoke:
            raise SystemExit(f"{int(miss.sum())} proteins still have no embedding: finish cafa5_embed first")
        x_all = np.load(PROCESSED / "x_prott5.npy", mmap_mode="r" if a.smoke else None)
    elif a.smoke:  # the smoke test checks the code paths, not the quality: random features stand in for ProtT5
        log.warning("no ProtT5 embeddings yet: the smoke test uses random features (it needs cafa5_embed only for the full run)")
        x_all = np.random.default_rng(0).standard_normal((len(proteins), 1024)).astype(np.float16)
    else:
        raise SystemExit("x_prott5.npy not found: run cafa5_embed first")
    accs = proteins.accession.tolist()
    ptax = protein_taxa()
    taxa_list, cover = choose_taxa(ptax, a.min_proteins)
    train = proteins.is_train.to_numpy()
    row_of = {acc: i for i, acc in enumerate(accs)}
    targets = [p for p in eval_proteins() if p in row_of]
    eval_rows = np.array([row_of[p] for p in targets])

    keep = None
    if a.smoke:  # one species, a few thousand proteins: tests every code path, not the quality
        top = int(ptax[ptax.taxon > 0].taxon.value_counts().index[0])
        cand = np.flatnonzero((ptax.taxon.to_numpy() == top) & (train | np.isin(np.arange(len(accs)), eval_rows)))
        keep = np.sort(np.random.default_rng(0).permutation(cand)[:5000])
        taxa_list = [top]
        log.info("smoke test: %d proteins of taxon %d", len(keep), top)
    comb, exp, stats = build_graphs(accs, taxa_list)
    if keep is not None:
        comb, exp = comb[keep][:, keep], exp[keep][:, keep]
    log.info("STRING: %d edges over %d taxa", comb.nnz // 2, len(taxa_list))
    if comb.nnz == 0:
        log.warning("the STRING graph is empty (files missing? run scripts/cafa5_string.sh): the model is an MLP plus taxon here")
    prof = profile_graph(exp)
    shrink = 0.0 if a.no_shrink else 1.0
    adjs = [shrink_normalise(comb, shrink), shrink_normalise(prof, shrink)]  # E45c; E47r's profile relation

    sub = np.arange(len(accs)) if keep is None else keep
    pos_in_sub = {int(g): i for i, g in enumerate(sub)}
    x = np.ascontiguousarray(x_all[sub]).astype(np.float16)
    tax_all = taxon_ids(ptax.taxon.to_numpy(), train)[sub]
    n_taxa = int(tax_all.max()) + 1
    train_sub = train[sub]
    ev_sub = np.array([pos_in_sub[int(r)] for r in eval_rows if int(r) in pos_in_sub], dtype=np.int64)

    ys, terms, col_aspect, ann_cols = [], [], [], []
    for ai, asp in enumerate(ASPECTS):
        y = sp.load_npz(PROCESSED / f"labels_{asp}.npz").tocsr()[sub]
        names = pd.read_csv(PROCESSED / f"terms_{asp}.tsv", header=None)[0].tolist()
        counts = np.asarray(y[np.flatnonzero(train_sub)].sum(axis=0)).ravel()
        cols = np.flatnonzero(counts >= (2 if a.smoke else a.min_count))
        ys.append(y[:, cols].tocsr())
        terms += [names[c] for c in cols]
        col_aspect += [ai] * len(cols)
        ann_cols.append((ys[-1].getnnz(axis=1) > 0))
    y_all = sp.hstack(ys).tocsr().astype(np.float32)
    y_all.data[:] = 1.0
    y_train = sp.diags(train_sub.astype(np.float32)) @ y_all  # only training proteins carry labels
    ann = np.stack(ann_cols, axis=1) & train_sub[:, None]
    seeds_global = np.flatnonzero(ann.any(axis=1))
    rows = np.union1d(seeds_global, ev_sub).astype(np.int64)
    seeds_pos = np.searchsorted(rows, seeds_global)
    ev_pos = np.searchsorted(rows, ev_sub)
    log.info("%d nodes, %d seed proteins, %d evaluation proteins, %d terms", len(sub), len(seeds_global), len(ev_sub), y_all.shape[1])
    z = [neighbour_shares(s, y_train, rows) for s in adjs]
    data = {"x": x, "tax": tax_all, "adjs": adjs, "y": y_all, "z": z, "rows": rows, "seeds_pos": seeds_pos,
            "ann": ann[rows], "col_aspect": np.array(col_aspect), "n_taxa": n_taxa}  # fmt: skip
    n_seeds = 1 if a.smoke else a.seeds
    p = np.zeros((len(ev_pos), y_all.shape[1]), dtype=np.float32)
    for seed in range(n_seeds):
        model, ctx, hist = fit(data, device, seed=seed, max_epochs=2 if a.smoke else 30)
        p += predict_rows(model, ctx, data, ev_pos) / n_seeds
        del model, ctx
        torch.cuda.empty_cache() if device.type == "cuda" else None
    if a.smoke:
        ok = np.isfinite(p).all() and p.shape[0] == len(ev_pos)
        print(f"smoke test {'ok' if ok else 'FAILED'}: held-out loss {hist[0][1]:.4f} -> {hist[-1][1]:.4f}, "
              f"scores {p.shape}, mean {p.mean():.4f}")  # fmt: skip
        return 0 if ok else 1
    go = GoGraph(EVAL / "go-basic.obo")
    out = REPORTS / "gnn" / a.name
    out.mkdir(parents=True, exist_ok=True)
    pred = out / "predictions.tsv"
    write_predictions(pred, [accs[sub[i]] for i in ev_sub], p, terms, go)
    with open(REPORTS / "final_runs.log", "a") as f:
        f.write(f"{dt.datetime.now().isoformat(timespec='seconds')}\t{a.name}\tseeds={n_seeds}\tshrink={shrink}\n")
    table = evaluate(pred, out / "eval", threads=a.threads)
    table.to_csv(out / "cells.tsv", sep="\t", index=False)
    print(table.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
