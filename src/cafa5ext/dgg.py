"""DeepGraphGO (You et al. 2021, Bioinformatics 37:i262) on the CAFA5 data: a PyTorch reimplementation.

Published design, kept as is (author code: ``yourh/DeepGraphGO``, pinned in ``data_cafa5ext/vendor``):
* node input: the binary InterPro vector of the protein -> ``EmbeddingBag`` (sum) + bias -> ReLU -> dropout 0.5;
* two graph-convolution layers over the STRING network, ``h' = dropout(relu(W (P h))) + h`` (residual), hidden size 512;
* a linear output layer over the GO terms of one aspect, binary cross-entropy, AdamW (library defaults), batch of 40
  seed proteins, 10 epochs, the epoch with the best validation Fmax is kept, three models are averaged (bagging);
* the network: STRING combined score, every node keeps its 100 strongest edges plus a self loop, and the weights are
  normalised as in their ``preprocessing.py`` (see ``propagation_matrix``);
* only proteins that are nodes of the network are used for training (their ``get_ppi_idx``).

What differs from the original and why (all listed in ``CAFA5EXT_RUN.md``):
* mini-batches are the exact ego networks of the seed proteins (all neighbours, as their NodeFlow with every neighbour),
  computed with scipy instead of DGL 0.4.3, which no longer runs;
* the validation set is a random 5% of the training proteins (as the frozen CAFA5 MLP), not a separate time slice;
* proteins without STRING edges are predicted from the network node of their best homolog if ``homolog_map.tsv`` exists
  (their BLAST step, here MMseqs2: ``cafa5ext.homologs``), otherwise from their own InterPro vector alone;
* terms: those with at least ``--min-count`` training proteins (default 5, the frozen MLP's choice) after propagation;
* two network variants: ``all`` = STRING combined score (all channels, text mining included: what the paper uses),
  ``clean`` = the same without the GO-derived channels database and text mining (noisy-OR of neighbourhood, fusion,
  co-occurrence, co-expression, experiments; STRING's prior correction is not applied).
"""

from __future__ import annotations

import argparse
import logging
import time
from typing import NamedTuple

import numpy as np
import scipy.sparse as sp

log = logging.getLogger(__name__)
VARIANTS = ("all", "clean")
CLEAN_CHANNELS = ("neighborhood", "fusion", "cooccurence", "coexpression", "experimental")


# ------------------------------------------------------------------------------------------------ the graph


def string_weights(links, variant: str) -> np.ndarray:
    """Edge weights in [0, 1] of the rows of a STRING detailed-links table for a network variant."""
    if variant == "all":
        return (links["combined_score"].to_numpy(np.float64) / 1000.0).astype(np.float32)
    if variant == "clean":
        miss = np.ones(len(links))
        for c in CLEAN_CHANNELS:
            miss *= 1.0 - links[c].to_numpy(np.float64) / 1000.0
        return (1.0 - miss).astype(np.float32)
    raise ValueError(f"variant must be one of {VARIANTS}, not {variant!r}")


def build_adjacency(
    variant: str, accessions: list[str], taxa: list[int], min_score: int = 150, source=None
) -> tuple[sp.csr_matrix, dict]:
    """Symmetric (n x n) float32 STRING network over the protein index (weight = score / 1000, >= ``min_score``).

    ``source``: the module that knows where the STRING files are (``STRING_DIR``, ``VERSION``, ``read_aliases``);
    default ``cafa5.string_net``, the CAFA6 track passes ``cafa6.string_net``."""
    import pandas as pd

    if source is None:
        from cafa5 import string_net
    else:
        string_net = source

    acc_idx = {a: i for i, a in enumerate(accessions)}
    aset = set(acc_idx)
    cols = ["protein1", "protein2", "combined_score", *CLEAN_CHANNELS]
    rs, cs, ws, stats = [], [], [], {}
    for t in taxa:
        f = string_net.STRING_DIR / f"{t}.protein.links.detailed.{string_net.VERSION}.txt.gz"
        if not f.exists():
            stats[t] = "missing"
            continue
        sid2acc = string_net.read_aliases(t, aset)
        links = pd.read_csv(f, sep=" ", usecols=cols)
        links = links[links.protein1 < links.protein2]
        a, b = links.protein1.map(sid2acc).map(acc_idx), links.protein2.map(sid2acc).map(acc_idx)
        w = string_weights(links, variant)
        ok = (a.notna() & b.notna() & (a != b)).to_numpy() & (w * 1000 >= min_score - 1e-3)
        rs.append(a[ok].to_numpy(np.int64))
        cs.append(b[ok].to_numpy(np.int64))
        ws.append(w[ok])
        stats[t] = int(ok.sum())
    n = len(accessions)
    if not rs:
        return sp.csr_matrix((n, n), dtype=np.float32), stats
    r, c, w = np.concatenate(rs), np.concatenate(cs), np.concatenate(ws)
    m = sp.coo_matrix((np.r_[w, w], (np.r_[r, c], np.r_[c, r])), shape=(n, n)).tocsr()
    m.sum_duplicates()
    m.data = np.minimum(m.data, 1.0).astype(np.float32)
    return m, stats


def topk_rows(m: sp.csr_matrix, k: int) -> sp.csr_matrix:
    """Keep the ``k`` largest entries of every row; ties are broken by the larger column index, like the
    ``sorted(zip(data, indices), reverse=True)[:top]`` of the original ``preprocessing.py``."""
    m = m.tocsr()
    m.sum_duplicates()
    n = m.shape[0]
    rows = np.repeat(np.arange(n), np.diff(m.indptr))
    order = np.lexsort((-m.indices, -m.data, rows))
    rank = np.arange(m.nnz) - m.indptr[rows[order]]
    sel = order[rank < k]
    return sp.csr_matrix((m.data[sel], (rows[sel], m.indices[sel])), shape=m.shape)


def propagation_matrix(adj: sp.csr_matrix, top: int = 100) -> sp.csr_matrix:
    """The matrix P with ``h_new[v] = sum_u P[v, u] h[u]`` of one DeepGraphGO layer.

    Original code: ``T = topk(adj + I)`` (each row keeps its ``top`` strongest edges), ``A = T^T``, then
    ``get_norm_net_mat(A) = D0^-1/2 A D1^-1/2`` with ``D0`` the column sums of A (= row sums r of T) and ``D1`` the row
    sums of A (= column sums c of T); the edge u -> v carries ``A_hat[u, v]`` and a node sums over its incoming edges.
    Hence ``P[v, u] = T[v, u] / sqrt(c_v r_u)``; the self loop (weight 1) is the residual's partner in the ``ppi`` sum."""
    n = adj.shape[0]
    t = topk_rows((adj + sp.eye(n, dtype=np.float32, format="csr")).tocsr(), top)
    r = np.asarray(t.sum(axis=1)).ravel().astype(np.float64)
    c = np.asarray(t.sum(axis=0)).ravel().astype(np.float64)
    inv_r = np.divide(1.0, np.sqrt(r), out=np.zeros_like(r), where=r > 0)
    inv_c = np.divide(1.0, np.sqrt(c), out=np.zeros_like(c), where=c > 0)
    return (sp.diags(inv_c) @ t @ sp.diags(inv_r)).tocsr().astype(np.float32)


class Block(NamedTuple):
    a: sp.csr_matrix  # (targets of the layer) x (its input nodes), columns renumbered
    res: np.ndarray  # position of every target among the input nodes (the residual connection)


def ego(p: sp.csr_matrix, seeds: np.ndarray, layers: int) -> tuple[np.ndarray, list[Block]]:
    """Ego network of ``seeds``: (input nodes, blocks in the order the layers apply them). With every neighbour kept this
    is what the original NodeFlow computes: layer ``l`` needs the rows of ``P`` of the nodes it outputs."""
    cur = np.asarray(seeds, dtype=np.int64)
    blocks: list[Block] = []
    for _ in range(layers):
        rows = p[cur]
        nxt = np.union1d(rows.indices, cur)
        sub = sp.csr_matrix(
            (rows.data, np.searchsorted(nxt, rows.indices), rows.indptr), shape=(len(cur), len(nxt))
        )
        blocks.append(Block(sub, np.searchsorted(nxt, cur)))
        cur = nxt
    return cur, blocks[::-1]


# ------------------------------------------------------------------------------------------------ the model


def make_net(
    n_in: int, hidden: int, n_out: int, num_gcn: int = 2, dropout: float = 0.5, residual: bool = True
):
    import torch
    from torch import nn
    from torch.nn import functional as F

    class GcnNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.input = nn.EmbeddingBag(n_in, hidden, mode="sum", include_last_offset=True)
            self.input_bias = nn.Parameter(torch.zeros(hidden))
            self.dropout = nn.Dropout(dropout)
            self.update = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(num_gcn))
            self.output = nn.Linear(hidden, n_out)
            self.residual = residual
            nn.init.xavier_uniform_(self.input.weight)
            for u in self.update:
                nn.init.xavier_uniform_(u.weight)
            nn.init.xavier_uniform_(self.output.weight)

        def forward(self, idx, ptr, w, blocks):
            h = self.dropout(F.relu(self.input(idx, ptr, per_sample_weights=w) + self.input_bias))
            for lin, (a, res) in zip(self.update, blocks, strict=True):
                out = self.dropout(F.relu(lin(torch.sparse.mm(a, h))))
                h = out + h[res] if self.residual else out
            return self.output(h)

    return GcnNet()


def ego_arrays(x: sp.csr_matrix, blocks: list[Block], nodes: np.ndarray) -> dict:
    """Numpy form of one ego batch (what a DataLoader worker builds): the InterPro rows of the input nodes and the blocks."""
    xr = x[nodes].tocsr()
    out = {
        "idx": xr.indices.astype(np.int64),
        "ptr": xr.indptr.astype(np.int64),
        "w": xr.data.astype(np.float32),
        "blocks": [],
    }
    for b in blocks:
        c = b.a.tocoo()
        out["blocks"].append(
            (
                np.vstack([c.row, c.col]).astype(np.int64),
                c.data.astype(np.float32),
                c.shape,
                b.res.astype(np.int64),
            )
        )
    return out


def arrays_to_torch(arr: dict, device):
    """Tensors on ``device``: ((EmbeddingBag indices, offsets, weights), [(sparse block, residual positions), ...])."""
    import torch

    t = tuple(torch.from_numpy(arr[k]).to(device) for k in ("idx", "ptr", "w"))
    bl = [
        (
            torch.sparse_coo_tensor(torch.from_numpy(i), torch.from_numpy(v), shape).to(device),
            torch.from_numpy(r).to(device),
        )
        for i, v, shape, r in arr["blocks"]
    ]
    return t, bl


def to_torch(x: sp.csr_matrix, blocks: list[Block], nodes: np.ndarray, device):
    """Tensors of one ego batch: the InterPro rows of the input nodes (EmbeddingBag input) and the layer blocks."""
    return arrays_to_torch(ego_arrays(x, blocks, nodes), device)


def batch_loader(p: sp.csr_matrix, x: sp.csr_matrix, seeds: list[np.ndarray], num_gcn: int, workers: int):
    """Iterator over the numpy ego batches of the given seed groups, built in ``workers`` processes (0 = in this one).
    The order is that of ``seeds``; building the batches is the part of a step that a GPU cannot do (scipy)."""
    import torch

    class Batches(torch.utils.data.Dataset):
        def __len__(self):
            return len(seeds)

        def __getitem__(self, i):
            inp, blocks = ego(p, seeds[i], num_gcn)
            return ego_arrays(x, blocks, inp)

    return torch.utils.data.DataLoader(
        Batches(), batch_size=None, shuffle=False, num_workers=workers, collate_fn=lambda b: b,
        prefetch_factor=4 if workers else None,
    )  # fmt: skip


def fmax(y_true: np.ndarray, scores: np.ndarray, step: float = 0.01) -> float:
    """Protein-centric Fmax (unweighted) of dense arrays, thresholds step..1-step; used only to pick the epoch."""
    best = 0.0
    n_true = y_true.sum(axis=1)
    for t in np.arange(step, 1.0, step):
        pred = scores >= t
        npred = pred.sum(axis=1)
        tp = (pred & (y_true > 0)).sum(axis=1)
        has = npred > 0
        if not has.any():
            continue
        pr = (tp[has] / npred[has]).mean()
        rc = (tp / np.maximum(n_true, 1)).mean()
        if pr + rc > 0:
            best = max(best, 2 * pr * rc / (pr + rc))
    return float(best)


def predict(net, p, x, nodes: np.ndarray, num_gcn: int, device, batch: int = 256) -> np.ndarray:
    """Sigmoid scores (len(nodes) x n_out) for the given network nodes."""
    import torch

    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(nodes), batch):
            seeds = nodes[i : i + batch]
            inp, blocks = ego(p, seeds, num_gcn)
            (idx, ptr, w), bl = to_torch(x, blocks, inp, device)
            out.append(torch.sigmoid(net(idx, ptr, w, bl)).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 0), dtype=np.float32)


def train_model(
    p: sp.csr_matrix,
    x: sp.csr_matrix,
    y: sp.csr_matrix,
    nodes: np.ndarray,
    seed: int,
    device,
    *,
    hidden: int = 512,
    num_gcn: int = 2,
    dropout: float = 0.5,
    epochs: int = 10,
    batch: int = 40,
    val_share: float = 0.05,
    workers: int = 0,
):
    """Train on the proteins ``nodes`` (rows of ``y`` aligned with ``nodes``); the epoch with the best validation Fmax
    on a random ``val_share`` of them is kept."""
    import torch
    import torch.nn.functional as F

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    order = rng.permutation(len(nodes))
    n_val = max(1, int(len(nodes) * val_share))
    val, tr = order[:n_val], order[n_val:]
    net = make_net(x.shape[1], hidden, y.shape[1], num_gcn, dropout).to(device)
    opt = torch.optim.AdamW(net.parameters())
    yv = y[val].toarray()
    best, best_state = -1.0, None
    for epoch in range(1, epochs + 1):
        net.train()
        tr = rng.permutation(tr)
        t0, total = time.time(), 0.0
        groups = [tr[i : i + batch] for i in range(0, len(tr), batch)]
        loader = batch_loader(p, x, [nodes[g] for g in groups], num_gcn, workers)
        for sel, arr in zip(groups, loader, strict=True):
            (idx, ptr, w), bl = arrays_to_torch(arr, device)
            yb = torch.from_numpy(y[sel].toarray().astype(np.float32)).to(device)
            loss = F.binary_cross_entropy_with_logits(net(idx, ptr, w, bl), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(sel)
        f = fmax(yv, predict(net, p, x, nodes[val], num_gcn, device))
        log.info(
            "  epoch %2d loss %.5f validation Fmax %.4f (%.0fs)", epoch, total / len(tr), f, time.time() - t0
        )
        if f > best:
            best, best_state = f, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    return net.eval()


# ------------------------------------------------------------------------------------------------ the run


def load_graph(variant: str, proteins, a: argparse.Namespace):
    """The network of a variant over the protein index (built once, cached in ``processed/graph_<variant>.npz``), its
    statistics (``graph_stats.json``) and the check that the evaluation proteins have edges.
    Returns (adjacency, has_edge, evaluation rows, evaluation accessions, accession -> row)."""
    import json

    from cafa5 import string_net
    from cafa5.naive import eval_proteins
    from cafa5ext import PROCESSED, checks

    accessions = proteins.accession.tolist()
    PROCESSED.mkdir(parents=True, exist_ok=True)
    gfile = PROCESSED / f"graph_{variant}.npz"
    from cafa5 import string_species

    stamp_f = gfile.with_suffix(".stamp")
    now = string_species.stamp(string_net.STRING_DIR, string_net.VERSION)
    old = stamp_f.read_text().strip() if stamp_f.exists() else ("unmapped" if now == "unmapped" else "")
    if (
        gfile.exists() and not a.rebuild_graph and old == now
    ):  # a graph built before the taxon mapping is rebuilt
        adj = sp.load_npz(gfile).tocsr()
    else:
        taxa, _ = string_net.choose_taxa(string_net.protein_taxa(), a.min_proteins)
        adj, _ = build_adjacency(variant, accessions, taxa, a.min_score)
        sp.save_npz(gfile, adj)
        stamp_f.write_text(now + "\n")
        log.info("STRING %s: %d edges over %d taxa", variant, adj.nnz // 2, len(taxa))
    has_edge = np.asarray(adj.getnnz(axis=1)).ravel() > 0
    row = {acc: i for i, acc in enumerate(accessions)}
    targets = [t for t in eval_proteins() if t in row]
    trow = np.array([row[t] for t in targets])
    stats_f = PROCESSED / "graph_stats.json"
    stats = json.loads(stats_f.read_text()) if stats_f.exists() else {}
    stats[variant] = {
        "edges": int(adj.nnz // 2),
        "proteins_with_edges": float(has_edge.mean()),
        "evaluation_with_edges": float(has_edge[trow].mean()),
        "train_with_edges": float(has_edge[proteins.is_train.to_numpy()].mean()),
    }
    stats_f.write_text(json.dumps(stats, indent=1))
    log.info("graph %s: %s", variant, stats[variant])
    if checks.report(checks.check_graph()):
        raise SystemExit(1)
    return adj, has_edge, trow, targets, row


def run(a: argparse.Namespace) -> int:
    import pandas as pd
    import torch

    from cafa5.data import PROCESSED as P5
    from cafa5ext import ASPECTS, PROCESSED
    from cafa5ext.score import score_run

    if a.device == "cuda" and not torch.cuda.is_available() and not a.graph_only:
        raise RuntimeError("--device cuda requested but no GPU is visible")
    dev = torch.device(a.device)
    proteins = pd.read_parquet(P5 / "proteins.parquet")
    accessions = proteins.accession.tolist()
    adj, has_edge, trow, targets, row = load_graph(a.variant, proteins, a)
    if a.graph_only:
        return 0
    x = sp.load_npz(PROCESSED / "interpro.npz").tocsr()
    p = propagation_matrix(adj, a.top)
    homolog = _homolog_nodes(a.variant, row, accessions, trow, has_edge)
    node_of = homolog if homolog is not None else trow
    train = proteins.is_train.to_numpy()
    scores, term_ids = [], []
    for asp in ASPECTS:
        y_all = sp.load_npz(P5 / f"labels_{asp}.npz").tocsr()
        terms = pd.read_csv(P5 / f"terms_{asp}.tsv", header=None)[0].tolist()
        y_tr = y_all[np.flatnonzero(train)]
        keep = np.flatnonzero(np.asarray(y_tr.sum(axis=0)).ravel() >= a.min_count)
        y = y_all[:, keep].tocsr()
        use = train & has_edge & (np.asarray(y.getnnz(axis=1)).ravel() > 0)
        nodes = np.flatnonzero(use)
        log.info("%s: %d training proteins with a network node, %d terms", asp, len(nodes), len(keep))
        s = np.zeros((len(trow), len(keep)), dtype=np.float32)
        for seed in range(a.seeds):
            t0 = time.time()
            net = train_model(p, x, y[nodes], nodes, seed, dev, hidden=a.hidden, num_gcn=a.num_gcn,
                              epochs=a.epochs, batch=a.batch, workers=a.workers)  # fmt: skip
            s += predict(net, p, x, node_of, a.num_gcn, dev) / a.seeds
            log.info("%s seed %d done (%.0fs)", asp, seed, time.time() - t0)
        scores.append(s)
        term_ids += [terms[k] for k in keep]
    meta = f"variant={a.variant} seeds={a.seeds} num_gcn={a.num_gcn} min_count={a.min_count}"
    score_run(a.name, targets, np.hstack(scores), term_ids, meta, a.threads)
    return 0


def default_workers() -> int:
    """Batch-building processes: the job's CPUs minus one for the training loop (at most 6)."""
    import os

    cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 2))
    return max(0, min(6, cpus - 1))


def _homolog_nodes(
    variant: str, row: dict[str, int], accessions: list[str], trow: np.ndarray, has_edge: np.ndarray
):
    """Network node per evaluation protein: itself if it has edges, else its best homolog's node
    (``homolog_map_<variant>.tsv``); None if the map does not exist."""
    import pandas as pd

    from cafa5ext import PROCESSED

    f = PROCESSED / f"homolog_map_{variant}.tsv"
    if not f.exists():
        log.warning(
            "no %s: proteins without STRING edges are predicted from their own InterPro vector", f.name
        )
        return None
    m = dict(pd.read_csv(f, sep="\t", header=None).itertuples(index=False, name=None))
    out = trow.copy()
    for k, i in enumerate(trow):
        if not has_edge[i]:
            out[k] = row.get(m.get(accessions[i], ""), i)
    return out


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", choices=VARIANTS, default="all")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--num-gcn", type=int, default=2, help="0 = InterPro only (no graph): the control")
    ap.add_argument(
        "--workers",
        type=int,
        default=default_workers(),
        help="processes that build the ego batches (0 = none)",
    )
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=40)
    ap.add_argument("--top", type=int, default=100)
    ap.add_argument("--min-count", type=int, default=5)
    ap.add_argument(
        "--min-score", type=int, default=150, help="STRING score cut-off (the links files start at 150)"
    )
    ap.add_argument(
        "--min-proteins", type=int, default=200, help="STRING species with at least this many proteins"
    )
    ap.add_argument("--rebuild-graph", action="store_true")
    ap.add_argument("--graph-only", action="store_true", help="build the network (and its checks) and stop")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--name", default=None)
    a = ap.parse_args(argv)
    a.name = a.name or (f"deepgraphgo_{a.variant}" if a.num_gcn else "interpro_only_gcn0")
    return run(a)


if __name__ == "__main__":
    raise SystemExit(main())
