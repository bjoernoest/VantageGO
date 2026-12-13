"""Cost check of the K5 models at CAFA5 scale: memory, time per step, size of the work per epoch.

    python -m cafa5ext.bench axioms [--hidden 1024] [--terms 10000]     # real go-basic.obo: axiom counts, EL-loss step
    python -m cafa5ext.bench dgg [--nodes 284000] [--degree 80]         # DeepGraphGO at STRING scale on a synthetic graph
    python -m cafa5ext.bench dgg --real [--seeds 200]                   # the same on the real adjacency / InterPro / labels

``axioms`` uses the real ontology of the evaluation (``data_cafa5/raw/eval``). ``dgg`` without ``--real`` builds a
power-law graph with the size of the CAFA5 STRING network and random InterPro vectors, so it needs no downloaded data;
with ``--real`` it reads ``processed/graph_all.npz``, ``processed/interpro.npz`` and the BPO labels written by the
pipeline. Run each sub-command in its own process: the peak memory (``ru_maxrss``) is per process. Times are of the
device in use (CPU unless a GPU is visible); the split between building an ego network (always CPU, scipy) and the
forward / backward pass shows what a GPU can and cannot speed up.
"""

from __future__ import annotations

import argparse
import logging
import resource
import time

import numpy as np
import scipy.sparse as sp

log = logging.getLogger(__name__)


def peak_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6  # kB on Linux


def device():
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def timed(fn, repeats: int = 3) -> float:
    fn()  # warm-up
    t = time.perf_counter()
    for _ in range(repeats):
        fn()
    return (time.perf_counter() - t) / repeats


def bench_axioms(hidden: int, n_terms: int) -> dict:
    import torch

    from cafa5ext import EVAL, axioms, dgz

    index = {f"GO:{i:07d}": i for i in range(n_terms)}  # which terms are trained does not change the cost
    nf = axioms.from_obo(EVAL / "go-basic.obo", index)
    dev = device()
    model = dgz.make_model(1000, n_terms, len(nf.zero), len(nf.relations), hidden=hidden).to(dev)
    nft = dgz.normal_form_tensors(nf, dev)

    def step():
        model.zero_grad()
        model.el_loss(nft).backward()

    out = {
        "axioms": nf.counts(),
        "hidden": hidden,
        "device": str(dev),
        "el_loss_step_s": timed(step),
        "embedding_table_mb": (n_terms + len(nf.zero)) * hidden * 4 / 1e6,
        "parameters_m": sum(p.numel() for p in model.parameters()) / 1e6,
    }
    x = torch.rand(37, 1000, device=dev)
    out["mlp_forward_backward_s"] = timed(lambda: model(x).sum().backward())
    out["peak_rss_gb"] = peak_gb()
    return out


def synthetic_graph(n: int, degree: float, seed: int = 0) -> sp.csr_matrix:
    """Symmetric graph with a heavy-tailed degree distribution (like STRING: many low, a few very high), weights in [0.15, 1]."""
    rng = np.random.default_rng(seed)
    deg = np.minimum(rng.pareto(1.5, n) * degree / 3 + 1, 5000)
    deg = deg * (degree / deg.mean())
    src = np.repeat(np.arange(n), np.rint(deg / 2).astype(np.int64))
    prob = deg / deg.sum()
    dst = rng.choice(n, size=len(src), p=prob)
    w = rng.uniform(0.15, 1.0, len(src)).astype(np.float32)
    keep = src != dst
    a = sp.coo_matrix((w[keep], (src[keep], dst[keep])), shape=(n, n)).tocsr()
    a = a.maximum(a.T).tocsr()
    return a


def bench_dgg(
    n: int,
    degree: float,
    n_ipr: int,
    ipr_per_protein: int,
    n_out: int,
    batch: int,
    steps: int,
    real: bool,
    n_seeds: int,
) -> dict:
    import torch

    from cafa5ext import PROCESSED, dgg

    rng = np.random.default_rng(1)
    if real:
        adj = sp.load_npz(PROCESSED / "graph_all.npz").tocsr()
        x = sp.load_npz(PROCESSED / "interpro.npz").tocsr()
        n, n_ipr = x.shape
    else:
        adj = synthetic_graph(n, degree)
        rows = np.repeat(np.arange(n), ipr_per_protein)
        x = sp.csr_matrix(
            (np.ones(len(rows), np.float32), (rows, rng.integers(0, n_ipr, len(rows)))), shape=(n, n_ipr)
        )
        x.data[:] = 1.0
    out = {
        "nodes": n,
        "edges": int(adj.nnz // 2),
        "mean_degree": float(adj.nnz / n),
        "max_degree": int(np.diff(adj.indptr).max()),
    }
    t = time.perf_counter()
    p = dgg.propagation_matrix(adj, 100)
    out |= {"propagation_matrix_s": time.perf_counter() - t, "propagation_nnz_m": p.nnz / 1e6,
            "propagation_mb": (p.data.nbytes + p.indices.nbytes + p.indptr.nbytes) / 1e6}  # fmt: skip
    dev = device()
    net = dgg.make_net(n_ipr, 512, n_out, 2).to(dev)
    out |= {"parameters_m": sum(q.numel() for q in net.parameters()) / 1e6, "device": str(dev)}
    opt = torch.optim.AdamW(net.parameters())
    seeds_all = rng.permutation(n)[: batch * (steps + 1)]
    t_ego = t_fb = 0.0
    sizes = []
    for s in range(steps + 1):
        seeds = seeds_all[s * batch : (s + 1) * batch]
        t0 = time.perf_counter()
        inp, blocks = dgg.ego(p, seeds, 2)
        (idx, ptr, w), bl = dgg.to_torch(x, blocks, inp, dev)
        t1 = time.perf_counter()
        yb = (torch.rand(len(seeds), n_out, device=dev) < 1e-3).float()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(net(idx, ptr, w, bl), yb)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t2 = time.perf_counter()
        if s:  # the first step is a warm-up
            t_ego += t1 - t0
            t_fb += t2 - t1
            sizes.append((len(blocks[1].res), len(blocks[0].res), len(inp)))
    sz = np.array(sizes)
    # the same batches built by worker processes while the main process consumes them (what the training loop does)
    workers = min(dgg.default_workers(), 4)
    groups = [seeds_all[i * batch : (i + 1) * batch] for i in range(steps)]
    t0 = time.perf_counter()
    for _ in dgg.batch_loader(p, x, groups, 2, workers):
        pass
    out_workers = {"workers": workers, "build_s_per_batch_with_workers": (time.perf_counter() - t0) / steps}
    out |= {
        "batch": batch,
        "layer_nodes_mean": {"seeds": float(sz[:, 0].mean()), "first_hop": float(sz[:, 1].mean()), "input_nodes": float(sz[:, 2].mean())},
        "input_nodes_max": int(sz[:, 2].max()),
        "ego_build_s_per_step": t_ego / steps,
        **out_workers,
        "forward_backward_s_per_step": t_fb / steps,
        "peak_rss_gb": peak_gb(),
    }  # fmt: skip
    per_epoch = 100_000 / batch  # BPO-labelled training proteins with a network node, an estimate for CAFA5
    out["est_epoch_h_at_100k_proteins"] = per_epoch * (t_ego + t_fb) / steps / 3600
    return out


def main(argv: list[str] | None = None) -> int:
    import json

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a_ = sub.add_parser("axioms")
    a_.add_argument("--hidden", type=int, default=1024)
    a_.add_argument("--terms", type=int, default=10000)
    g = sub.add_parser("dgg")
    g.add_argument("--nodes", type=int, default=284_000)
    g.add_argument("--degree", type=float, default=80.0)
    g.add_argument("--ipr", type=int, default=40_000)
    g.add_argument("--ipr-per-protein", type=int, default=6)
    g.add_argument("--terms", type=int, default=10_000)
    g.add_argument("--batch", type=int, default=40)
    g.add_argument("--steps", type=int, default=30)
    g.add_argument("--real", action="store_true")
    g.add_argument("--seeds", type=int, default=200)
    a = ap.parse_args(argv)
    if a.cmd == "axioms":
        res = bench_axioms(a.hidden, a.terms)
    else:
        res = bench_dgg(
            a.nodes, a.degree, a.ipr, a.ipr_per_protein, a.terms, a.batch, a.steps, a.real, a.seeds
        )
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
