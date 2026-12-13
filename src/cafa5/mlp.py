"""K2-lite: ProtT5 + taxon MLP per aspect, scored once on the CAFA5 final ground truth.

    python -m cafa5.mlp [--seeds 3] [--device cuda] [--min-count 5]

Quick comparison with the CAFA5 baselines and leaderboard, not the tuned K2 of ``cafa5_plan.md`` (no internal time
split): the only choices are fixed a priori (below), early stopping uses a random 5% of the annotated training
proteins, and the model is scored once. Every look at the final ground truth is appended to
``reports/cafa5/final_runs.log``.

Model, one per aspect: [ProtT5 (1024) | taxon embedding (32)] -> Linear 1024 -> ReLU -> Dropout 0.3 -> Linear n_terms,
BCE over the terms with at least ``--min-count`` training proteins (propagated labels), AdamW 1e-3, batch 512, at most 40
epochs, patience 5 on the held-out loss. Taxa with fewer than 20 training proteins share one "rare" id; proteins without
a taxon use "unknown". The seeds' probabilities are averaged.
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging
import time
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)
TAXON_DIM = 32
RARE, UNKNOWN = 1, 0  # taxon ids 0 / 1; real taxa start at 2


def taxon_ids(taxa: np.ndarray, train: np.ndarray, min_train: int = 20) -> np.ndarray:
    """Map NCBI taxon ids to dense ids: 0 unknown (taxon 0), 1 rare (< ``min_train`` training proteins), 2.. the rest."""
    vals, counts = np.unique(taxa[train & (taxa > 0)], return_counts=True)
    keep = {int(v): i + 2 for i, v in enumerate(vals[counts >= min_train])}
    return np.array([keep.get(int(t), UNKNOWN if t <= 0 else RARE) for t in taxa], dtype=np.int64)


def read_fasta_taxa(path: Path) -> dict[str, int]:
    """accession -> taxon from FASTA headers of the form ``>ACC TAXON`` (Kaggle test superset); {} if absent."""
    out: dict[str, int] = {}
    with open(path) as f:
        for line in f:
            if line.startswith(">"):
                parts = line[1:].split()
                if len(parts) > 1 and parts[1].isdigit():
                    head = parts[0]
                    out[head.split("|")[1] if head.count("|") >= 2 else head] = int(parts[1])
    return out


def make_model(d_in: int, n_taxa: int, n_out: int, hidden: int = 1024, dropout: float = 0.3):
    import torch
    from torch import nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.tax = nn.Embedding(n_taxa, TAXON_DIM)
            self.mlp = nn.Sequential(
                nn.Linear(d_in + TAXON_DIM, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, n_out)
            )

        def forward(self, x, t):
            return self.mlp(torch.cat([x, self.tax(t)], dim=1))

    return Net()


def train_aspect(x, tax, y, n_taxa, seed, device, max_epochs=40, patience=5, batch=512, lr=1e-3):
    """Train on the rows of ``x`` / ``tax`` / csr ``y`` (all annotated); 5% held out for early stopping."""
    import torch
    import torch.nn.functional as F

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    n = x.shape[0]
    order = rng.permutation(n)
    n_val = max(1, n // 20)
    val, tr = order[:n_val], order[n_val:]
    model = make_model(x.shape[1], n_taxa, y.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    xt, tt = torch.from_numpy(x), torch.from_numpy(tax)

    def batch_xy(idx):
        return (
            xt[idx].float().to(device),
            tt[idx].to(device),
            torch.from_numpy(y[idx].toarray().astype(np.float32)).to(device),
        )

    best, best_state, bad = np.inf, None, 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        for i in range(0, len(tr), batch):
            idx = tr[i : i + batch]
            xb, tb, yb = batch_xy(idx)
            loss = F.binary_cross_entropy_with_logits(model(xb, tb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
        tr = rng.permutation(tr)
        model.eval()
        with torch.no_grad():
            tot = 0.0
            for i in range(0, len(val), 2048):
                xb, tb, yb = batch_xy(val[i : i + 2048])
                tot += F.binary_cross_entropy_with_logits(model(xb, tb), yb, reduction="sum").item()
        v = tot / (len(val) * y.shape[1])
        log.info("  epoch %2d held-out loss %.5f", epoch, v)
        if v < best - 1e-6:
            best, bad = v, 0
            best_state = {k: p.detach().cpu().clone() for k, p in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model.eval()


def predict(model, x, tax, device, batch=2048):
    import torch

    out = []
    with torch.no_grad():
        for i in range(0, x.shape[0], batch):
            xb = torch.from_numpy(x[i : i + batch]).float().to(device)
            tb = torch.from_numpy(tax[i : i + batch]).to(device)
            out.append(torch.sigmoid(model(xb, tb)).cpu().numpy())
    return np.concatenate(out)


def main(argv: list[str] | None = None) -> int:
    import pandas as pd
    import scipy.sparse as sp
    import torch

    from cafa5 import ASPECTS, EVAL, RAW, REPORTS
    from cafa5.data import PROCESSED
    from cafa5.evaluate import evaluate, write_predictions
    from cafa5.naive import eval_proteins
    from cafa5.ontology import GoGraph

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--min-count", type=int, default=5)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--name", default="mlp_prott5_taxon")
    a = ap.parse_args(argv)
    if a.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but no GPU is visible")
    proteins = pd.read_parquet(PROCESSED / "proteins.parquet")
    x_all = np.load(PROCESSED / "x_prott5.npy")
    miss = np.load(PROCESSED / "x_prott5_missing.npy")
    if miss.any():
        raise SystemExit(f"{int(miss.sum())} proteins still have no embedding: finish cafa5_embed first")
    taxa = proteins.taxon.to_numpy().copy()
    for fasta in (RAW / "kaggle" / "testsuperset.fasta",):
        fill = read_fasta_taxa(fasta)
        zero = taxa <= 0
        taxa[zero] = [fill.get(acc, 0) for acc in proteins.accession[zero]]
    train = proteins.is_train.to_numpy()
    tax_all = taxon_ids(taxa, train)
    n_taxa = int(tax_all.max()) + 1
    acc_row = {acc: i for i, acc in enumerate(proteins.accession)}
    targets = [p for p in eval_proteins() if p in acc_row]
    trow = np.array([acc_row[p] for p in targets])
    log.info("%d evaluation proteins (%d have no row)", len(targets), len(eval_proteins()) - len(targets))
    dev = torch.device(a.device)
    scores, term_ids = [], []
    for asp in ASPECTS:
        y = sp.load_npz(PROCESSED / f"labels_{asp}.npz").tocsr()[np.flatnonzero(train)]
        terms = pd.read_csv(PROCESSED / f"terms_{asp}.tsv", header=None)[0].tolist()
        keep = np.flatnonzero(np.asarray(y.sum(axis=0)).ravel() >= a.min_count)
        y = y[:, keep].tocsr()
        rows = np.flatnonzero(train)[y.getnnz(axis=1) > 0]
        y = y[y.getnnz(axis=1) > 0]
        log.info("%s: %d training proteins, %d terms (>= %d proteins)", asp, y.shape[0], y.shape[1], a.min_count)
        p = np.zeros((len(trow), len(keep)), dtype=np.float32)
        for seed in range(a.seeds):
            t0 = time.time()
            model = train_aspect(x_all[rows], tax_all[rows], y, n_taxa, seed, dev)
            p += predict(model, x_all[trow], tax_all[trow], dev) / a.seeds
            log.info("%s seed %d done (%.0fs)", asp, seed, time.time() - t0)
        scores.append(p)
        term_ids += [terms[k] for k in keep]
    go = GoGraph(EVAL / "go-basic.obo")
    out = REPORTS / "mlp" / a.name
    out.mkdir(parents=True, exist_ok=True)
    pred = out / "predictions.tsv"
    write_predictions(pred, targets, np.hstack(scores), term_ids, go)
    REPORTS.mkdir(parents=True, exist_ok=True)
    with open(REPORTS / "final_runs.log", "a") as f:  # every look at the final ground truth
        f.write(f"{dt.datetime.now().isoformat(timespec='seconds')}\t{a.name}\tseeds={a.seeds}\tmin_count={a.min_count}\n")
    table = evaluate(pred, out / "eval", threads=a.threads)
    table.to_csv(out / "cells.tsv", sep="\t", index=False)
    print(table.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
