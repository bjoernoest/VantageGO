"""DeepGOZero (Kulmanov and Hoehndorf 2022, Bioinformatics 38:i238) on the CAFA5 data: a PyTorch reimplementation.

Published design (author code: ``bio-ontology-research-group/deepgozero``, pinned in ``data_cafa5ext/vendor``):
* input: the binary InterPro vector of the protein -> an MLP block (Linear, ReLU, BatchNorm, dropout 0.1) and a residual
  block of the same kind, 1024 units;
* the GO classes are embedded as balls (centre + radius, ELEmbeddings); the score of class C for a protein with MLP
  output x is ``sigmoid(x . (e_C + e_hasFunction) + |r_C|)``;
* loss = binary cross-entropy over the trained terms + the EL loss over the normal-form axioms of the ontology
  (``axioms.py``), which shapes the embeddings of *all* classes, also those without any training annotation;
* Adam 5e-4, learning rate times 0.1 after epochs 5 and 20, batch 37, the epoch with the best validation loss is kept;
* zero-shot: a class that has an embedding but no training annotation is scored by the same formula
  (``predict_zero``), which is what makes DeepGOZero predict functions no training protein has.

What differs (all listed in ``CAFA5EXT_RUN.md``):
* at most ``--max-epochs`` (default 30) epochs with patience 5, not 256;
* the axioms are the reduction recoverable from ``go-basic.obo`` (is_a and relationships, ``axioms.py``), not the full
  normalised ``go.owl``; ``--go-norm FILE`` takes the authors' own normalised ontology if the owner provides one;
* validation is a random 5% of the training proteins; trained terms are those with at least ``--min-count`` (default 10,
  their ``terms_zero_10``) training proteins, so terms with 1-9 annotations are zero-shot here, as in their evaluation;
* ``--el-every k`` (default 1 = every step, as published) computes the EL loss over all axioms (85k with the CAFA5 ontology,
  the dominant cost of a step) only every k-th step, with k times the weight, if a first run shows the step is too slow;
* ``--el-weight 0`` switches the axioms off: the same network is then a plain InterPro MLP, the control that separates
  what the ontology adds from what the InterPro input already gives.

One training run writes two prediction sets, scored separately: ``deepgozero`` (trained terms only: comparable with
the other models) and ``deepgozero_zero`` (trained terms plus the zero-shot terms of the same model).
"""

from __future__ import annotations

import argparse
import logging
import math
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

log = logging.getLogger(__name__)


def make_model(n_in: int, n_terms: int, n_zero: int, n_rels: int, hidden: int = 1024, margin: float = 0.1):
    import torch as th
    from torch import nn

    class Block(nn.Module):
        def __init__(self, d_in, d_out, dropout=0.1):
            super().__init__()
            self.linear, self.act = nn.Linear(d_in, d_out), nn.ReLU()
            self.norm, self.drop = nn.BatchNorm1d(d_out), nn.Dropout(dropout)

        def forward(self, x):
            return self.drop(self.norm(self.act(self.linear(x))))

    class Residual(nn.Module):
        def __init__(self, fn):
            super().__init__()
            self.fn = fn

        def forward(self, x):
            return x + self.fn(x)

    class DGEL(nn.Module):
        def __init__(self):
            super().__init__()
            self.n_terms, self.margin = n_terms, margin
            self.net = nn.Sequential(Block(n_in, hidden), Residual(Block(hidden, hidden)))
            k = math.sqrt(1 / hidden)
            self.go_embed = nn.Embedding(n_terms + n_zero, hidden)
            self.go_rad = nn.Embedding(n_terms + n_zero, 1)
            self.rel_embed = nn.Embedding(n_rels + 1, hidden)  # the last one is hasFunction
            for emb in (self.go_embed, self.go_rad, self.rel_embed):
                nn.init.uniform_(emb.weight, -k, k)
            self.go_norm = nn.BatchNorm1d(hidden)
            self.register_buffer("all_terms", th.arange(n_terms))
            self.register_buffer("has_func", th.tensor([n_rels]))

        def _score(self, x, idx):
            has = self.rel_embed(self.has_func)
            emb = self.go_embed(idx) + has
            rad = th.abs(self.go_rad(idx).view(1, -1))
            return th.sigmoid(th.matmul(x, emb.T) + rad)

        def forward(self, features):
            return self._score(self.net(features), self.all_terms)

        def predict_zero(self, features, idx):
            """Scores of the classes ``idx`` (embedding indices), e.g. zero classes without training annotations."""
            return self._score(self.net(features), idx)

        # --- EL loss (ELEmbeddings): the four normal forms
        def _c(self, i):
            e = self.go_embed(i)
            # BatchNorm cannot normalise a single row in training mode (an ontology with one axiom of a form)
            return self.go_norm(e) if (len(e) > 1 or not self.training) else e

        def _r(self, i):
            return th.abs(self.go_rad(i))

        def el_loss(self, nf):
            nf1, nf2, nf3, nf4 = nf
            total = th.zeros((), device=self.go_embed.weight.device)
            if len(nf1):
                d = th.linalg.norm(self._c(nf1[:, 0]) - self._c(nf1[:, 1]), dim=1, keepdim=True)
                total = total + th.mean(th.relu(d + self._r(nf1[:, 0]) - self._r(nf1[:, 1]) - self.margin))
            if len(nf2):
                c, d, e = (self._c(nf2[:, i]) for i in range(3))
                rc, rd, re = (self._r(nf2[:, i]) for i in range(3))
                dst = th.linalg.norm(c - d, dim=1, keepdim=True)
                dst2 = th.linalg.norm(e - c, dim=1, keepdim=True)
                dst3 = th.linalg.norm(e - d, dim=1, keepdim=True)
                total = total + th.mean(
                    th.relu(dst - rc - rd - self.margin)
                    + th.relu(dst2 - rc - self.margin)
                    + th.relu(dst3 - rd - self.margin)
                )
            if len(nf3):  # R some C SubClassOf D
                rel, c, d = self.rel_embed(nf3[:, 0]), self._c(nf3[:, 1]), self._c(nf3[:, 2])
                dst = th.linalg.norm(c + rel - d, dim=1, keepdim=True)
                total = total + th.mean(th.relu(dst + self._r(nf3[:, 1]) - self._r(nf3[:, 2]) - self.margin))
            if len(nf4):  # C SubClassOf R some D
                c, rel, d = self._c(nf4[:, 0]), self.rel_embed(nf4[:, 1]), self._c(nf4[:, 2])
                dst = th.linalg.norm(c - (d + rel), dim=1, keepdim=True)
                total = total + th.mean(th.relu(dst - self._r(nf4[:, 1]) - self._r(nf4[:, 2]) - self.margin))
            return total

    return DGEL()


def normal_form_tensors(nf, device):
    import torch as th

    def t(rows, width):
        return th.tensor(rows, dtype=th.long, device=device).reshape(-1, width)

    return t(nf.nf1, 2), t(nf.nf2, 3), t(nf.nf3, 3), t(nf.nf4, 3)


def _dense(x: sp.csr_matrix, rows, device):
    import torch

    return torch.from_numpy(x[rows].toarray().astype(np.float32)).to(device)


def predict(model, x: sp.csr_matrix, rows: np.ndarray, device, idx=None, batch: int = 512) -> np.ndarray:
    """Probabilities of the trained terms (``idx`` None) or of the classes ``idx`` for the given protein rows."""
    import torch

    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(rows), batch):
            f = _dense(x, rows[i : i + batch], device)
            p = model(f) if idx is None else model.predict_zero(f, idx)
            out.append(p.cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 0), dtype=np.float32)


def train_model(
    x: sp.csr_matrix,
    y: sp.csr_matrix,
    rows: np.ndarray,
    nf,
    n_zero: int,
    n_rels: int,
    seed: int,
    device,
    *,
    el_weight: float = 1.0,
    el_every: int = 1,
    max_epochs: int = 30,
    patience: int = 5,
    batch: int = 37,
    lr: float = 5e-4,
    val_share: float = 0.05,
):
    """Train on the proteins ``rows`` (``y`` aligned with them); the epoch with the best validation loss is kept."""
    import torch
    import torch.nn.functional as F

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    order = rng.permutation(len(rows))
    n_val = max(1, int(len(rows) * val_share))
    val, tr = order[:n_val], order[n_val:]
    model = make_model(x.shape[1], y.shape[1], n_zero, n_rels).to(device)
    nft = normal_form_tensors(nf, device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[5, 20], gamma=0.1)
    best, best_state, bad = np.inf, None, 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        tr = rng.permutation(tr)
        t0, tot, step = time.time(), 0.0, 0
        for i in range(0, len(tr), batch):
            if len(tr[i : i + batch]) < 2:  # BatchNorm needs more than one row
                continue
            sel = tr[i : i + batch]
            yb = torch.from_numpy(y[sel].toarray().astype(np.float32)).to(device)
            loss = F.binary_cross_entropy(model(_dense(x, rows[sel], device)), yb)
            step += 1
            if el_weight > 0 and step % el_every == 0:  # el_every > 1: heavier weight every k-th step
                total = loss + el_weight * el_every * model.el_loss(nft)
            else:
                total = loss
            opt.zero_grad()
            total.backward()
            opt.step()
            tot += loss.item() * len(sel)
        sched.step()
        model.eval()
        with torch.no_grad():
            v = 0.0
            for i in range(0, len(val), 512):
                sel = val[i : i + 512]
                yb = torch.from_numpy(y[sel].toarray().astype(np.float32)).to(device)
                v += F.binary_cross_entropy(model(_dense(x, rows[sel], device)), yb, reduction="sum").item()
            v /= len(val) * y.shape[1]
        log.info(
            "  epoch %2d loss %.5f validation loss %.5f (%.0fs)", epoch, tot / len(tr), v, time.time() - t0
        )
        if v < best - 1e-7:
            best, bad = v, 0
            best_state = {k: p.detach().cpu().clone() for k, p in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model.eval()


def run(a: argparse.Namespace) -> int:
    import pandas as pd
    import torch

    from cafa5 import EVAL
    from cafa5.data import PROCESSED as P5
    from cafa5.naive import eval_proteins
    from cafa5.ontology import GoGraph
    from cafa5ext import ASPECTS, PROCESSED, axioms
    from cafa5ext.score import score_run

    if a.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but no GPU is visible")
    dev = torch.device(a.device)
    proteins = pd.read_parquet(P5 / "proteins.parquet")
    row = {acc: i for i, acc in enumerate(proteins.accession)}
    x = sp.load_npz(PROCESSED / "interpro.npz").tocsr()
    targets = [t for t in eval_proteins() if t in row]
    trow = np.array([row[t] for t in targets])
    train = proteins.is_train.to_numpy()
    go = GoGraph(EVAL / "go-basic.obo")
    scores_t, ids_t, scores_z, ids_z = [], [], [], []
    for asp in ASPECTS:
        y_all = sp.load_npz(P5 / f"labels_{asp}.npz").tocsr()
        terms = pd.read_csv(P5 / f"terms_{asp}.tsv", header=None)[0].tolist()
        keep = np.flatnonzero(np.asarray(y_all[np.flatnonzero(train)].sum(axis=0)).ravel() >= a.min_count)
        trained = [terms[k] for k in keep]
        index = {t: i for i, t in enumerate(trained)}
        nf = (
            axioms.from_go_norm(Path(a.go_norm), index)
            if a.go_norm
            else axioms.from_obo(EVAL / "go-basic.obo", index)
        )
        y = y_all[:, keep].tocsr()
        rows = np.flatnonzero(train & (np.asarray(y.getnnz(axis=1)).ravel() > 0))
        log.info("%s: %d training proteins, %d trained terms, %d zero classes, axioms %s",
                 asp, len(rows), len(trained), len(nf.zero), nf.counts())  # fmt: skip
        zero_ids = [t for t in nf.zero if t in go.index and go.aspect[go.index[t]] == asp]
        zero_idx = torch.tensor([nf.zero[t] for t in zero_ids], dtype=torch.long, device=dev)
        st = np.zeros((len(trow), len(trained)), dtype=np.float32)
        sz = np.zeros((len(trow), len(zero_ids)), dtype=np.float32)
        for seed in range(a.seeds):
            t0 = time.time()
            model = train_model(x, y[rows], rows, nf, len(nf.zero), len(nf.relations), seed, dev,
                                el_weight=a.el_weight, el_every=a.el_every, max_epochs=a.max_epochs, batch=a.batch)  # fmt: skip
            st += predict(model, x, trow, dev) / a.seeds
            if a.el_weight > 0 and len(zero_ids):
                sz += predict(model, x, trow, dev, zero_idx) / a.seeds
            log.info("%s seed %d done (%.0fs)", asp, seed, time.time() - t0)
        scores_t.append(st)
        ids_t += trained
        scores_z.append(np.hstack([st, sz]))
        ids_z += trained + zero_ids
    meta = f"seeds={a.seeds} el_weight={a.el_weight} min_count={a.min_count} max_epochs={a.max_epochs}"
    score_run(a.name, targets, np.hstack(scores_t), ids_t, meta, a.threads)
    if a.el_weight > 0:
        score_run(f"{a.name}_zero", targets, np.hstack(scores_z), ids_z, meta + " zero_shot=1", a.threads)
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument(
        "--el-weight", type=float, default=1.0, help="0 = no axioms: a plain InterPro MLP (the control)"
    )
    ap.add_argument(
        "--el-every",
        type=int,
        default=1,
        help="EL loss every k-th step, weighted k times (1 = every step, as published)",
    )
    ap.add_argument("--min-count", type=int, default=10)
    ap.add_argument("--max-epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=37)
    ap.add_argument(
        "--go-norm", default=None, help="the authors' normalised ontology (go.norm) instead of go-basic.obo"
    )
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--name", default=None)
    a = ap.parse_args(argv)
    a.name = a.name or ("deepgozero" if a.el_weight > 0 else "interpro_mlp")
    return run(a)


if __name__ == "__main__":
    raise SystemExit(main())
