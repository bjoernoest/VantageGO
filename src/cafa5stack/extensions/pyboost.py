"""Multi-output gradient boosting (ProtBoost's Py-Boost / SketchBoost) as an out-of-fold stacker component.

One tree per round for all GO terms of an aspect (each leaf holds a vector, one value per term); the split search runs on a sketch of
the gradient matrix (a random projection to ``sketch`` columns, SketchBoost; Iosipoi & Vakhrushev, NeurIPS 2022), the leaf values on
the full gradients. Two backends:

* ``torch`` (always available): this module's own implementation on the GPU, no CuPy;
* ``pyboost``: the original ``py_boost`` package (needs CuPy). ``auto`` uses it when it imports and passes a smoke fit, else torch.

Input: ProtT5 (or ProtT5 | ESM-2 with ``--input cat``, see ``diversity``) plus one-hot columns for the most frequent taxa, quantile
binned. Targets: the ``--terms`` most frequent terms of each aspect (ProtBoost: 3000 BPO, 1000 MFO, 500 CCO). Training: every training
protein outside the fold that is annotated in the aspect, 5% of them held out for early stopping on the binary cross-entropy.

    python -m cafa5stack.extensions.pyboost check [--device cuda]          # toy multilabel problem: both backends vs logistic regression
    python -m cafa5stack.extensions.pyboost fold --fold 0 [--input prott5] # 0..4 -> data_cafa5stack/ext/oof/pyboost/fold<F>_<aspect>.npz
    python -m cafa5stack.extensions.pyboost targets                        # -> data_cafa5stack/ext/targets/pyboost_<aspect>.npz

The component is used by ``gostack fit --extra-components pyboost --tag ...`` (or ``submit_cafa5_gostack.sh --pyboost``).
"""

from __future__ import annotations

import argparse
import inspect
import logging
import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from cafa5stack.extensions import ASPECTS, DATA, TARGETS

log = logging.getLogger(__name__)
NAME = "pyboost"
TERMS = {"BPO": 3000, "MFO": 1000, "CCO": 500}
TOP_TAXA = 30


@dataclass
class Params:
    ntrees: int = 5000
    lr: float = 0.05
    max_depth: int = 6
    max_bin: int = 64
    lambda_l2: float = 1.0
    min_data_in_leaf: int = 20
    subsample: float = 0.8
    colsample: float = 0.8
    sketch: int = 16
    es: int = 200  # early-stopping patience in rounds
    eval_every: int = 10
    seed: int = 0
    feature_chunk: int = 128
    extra: dict = field(default_factory=dict)


# ------------------------------------------------------------------------------------------ the torch booster


def quantile_edges(x, max_bin: int, sample: int = 200_000, seed: int = 0):
    """(features x (max_bin - 1)) bin edges from the quantiles of (a sample of) the training rows."""
    import torch

    g = torch.Generator(device="cpu").manual_seed(seed)
    idx = torch.randperm(x.shape[0], generator=g)[:sample].to(x.device)
    xs = x[idx].float().sort(dim=0).values  # (m, F); torch.quantile refuses inputs above 16M values
    pos = (torch.linspace(0, 1, max_bin + 1, device=x.device)[1:-1] * (xs.shape[0] - 1)).round().long()
    return xs[pos].T.contiguous()  # (F, B-1), ascending per feature


def binarize(x, edges):
    """(rows x features) uint8 bin indices."""
    import torch

    out = torch.empty(x.shape, dtype=torch.uint8, device=x.device)
    for lo in range(0, x.shape[0], 65536):
        xb = x[lo : lo + 65536].float().T.contiguous()  # (F, rows)
        out[lo : lo + 65536] = torch.searchsorted(edges, xb, right=True).T.to(torch.uint8)
    return out


class SketchBooster:
    """Depth-wise multi-output trees; split score ||G_k^T v_R||^2 / (|R| + lambda) on the sketched gradients G_k (n x k)."""

    def __init__(self, p: Params, device):
        import torch

        self.p, self.dev = p, torch.device(device)

    def _tree(self, xb, gs, rows, cols, gen):
        """Grow one tree on the rows ``rows`` (sketched gradients ``gs`` of those rows); returns (feat, thr) per internal node
        (heap order) and the leaf of every training row (all rows routed)."""
        import torch

        p, dev = self.p, self.dev
        n_f, B, k, lam = xb.shape[1], p.max_bin, gs.shape[1], p.lambda_l2
        node = torch.zeros(len(rows), dtype=torch.long, device=dev)
        feats, thrs = [], []
        xr = xb[rows]
        for depth in range(p.max_depth):
            n_nodes = 2**depth
            hist = torch.zeros((n_nodes * len(cols) * B, k), device=dev)
            cnt = torch.zeros(n_nodes * len(cols) * B, device=dev)
            for c0 in range(0, len(cols), p.feature_chunk):
                cc = cols[c0 : c0 + p.feature_chunk]
                fi = torch.arange(c0, c0 + len(cc), device=dev)
                idx = (node[:, None] * len(cols) + fi[None, :]) * B + xr[:, cc].long()  # (n, chunk)
                hist.index_add_(0, idx.reshape(-1), gs[:, None, :].expand(-1, len(cc), -1).reshape(-1, k))
                cnt.index_add_(0, idx.reshape(-1), torch.ones(idx.numel(), device=dev))
            hist = hist.view(n_nodes, len(cols), B, k).cumsum(2)
            cnt = cnt.view(n_nodes, len(cols), B).cumsum(2)
            tot, ntot = hist[:, :1, -1:, :], cnt[:, :1, -1:]  # every feature sums to the node total
            gr, nr = tot - hist, ntot - cnt
            gain = (hist**2).sum(-1) / (cnt + lam) + (gr**2).sum(-1) / (nr + lam) - (tot**2).sum(-1) / (ntot + lam)
            ok = (cnt >= p.min_data_in_leaf) & (nr >= p.min_data_in_leaf)
            gain = torch.where(ok, gain, torch.full_like(gain, -1.0))[:, :, : B - 1]  # threshold = last bin on the left
            best = gain.reshape(n_nodes, -1).argmax(1)
            bgain = gain.reshape(n_nodes, -1).gather(1, best[:, None]).squeeze(1)
            f_loc, thr = best // (B - 1), best % (B - 1)
            feat = cols[f_loc]
            thr = torch.where(bgain > 0, thr, torch.full_like(thr, B))  # no useful split: everything goes left
            feats.append(feat)
            thrs.append(thr)
            go_right = xr[torch.arange(len(rows), device=dev), feat[node]].long() > thr[node]
            node = node * 2 + go_right.long()
        return torch.cat(feats), torch.cat(thrs)

    @staticmethod
    def route(xb, feats, thrs, depth: int):
        """Leaf (0 .. 2^depth - 1) of every row of ``xb`` for a tree in heap order (level by level)."""
        import torch

        node = torch.zeros(xb.shape[0], dtype=torch.long, device=xb.device)
        base = 0
        for d in range(depth):
            f, t = feats[base + node], thrs[base + node]
            node = node * 2 + (xb[torch.arange(xb.shape[0], device=xb.device), f].long() > t).long()
            base += 2**d
        return node

    def fit_predict(self, x, y, x_val, y_val, x_query) -> np.ndarray:
        """Train on (x, y) with early stopping on (x_val, y_val); returns sigmoid scores of ``x_query`` at the best round.
        x*: float arrays (rows x features); y*: (rows x terms) 0/1."""
        import torch
        import torch.nn.functional as F

        p, dev = self.p, self.dev
        gen = torch.Generator(device=dev).manual_seed(p.seed)
        x_t = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(dev)
        edges = quantile_edges(x_t, p.max_bin, seed=p.seed)
        xb = binarize(x_t, edges)
        del x_t
        xvb = binarize(torch.from_numpy(np.ascontiguousarray(x_val, dtype=np.float32)).to(dev), edges)
        xqb = binarize(torch.from_numpy(np.ascontiguousarray(x_query, dtype=np.float32)).to(dev), edges)
        yt = torch.from_numpy(np.asarray(y, dtype=np.uint8)).to(dev)
        yv = torch.from_numpy(np.asarray(y_val, dtype=np.float32)).to(dev)
        n, d = yt.shape
        prior = (yt.float().sum(0) + 1) / (n + 2)
        f0 = torch.log(prior / (1 - prior))
        fx = f0.expand(n, d).clone()
        fv = f0.expand(xvb.shape[0], d).clone()
        fq = f0.expand(xqb.shape[0], d).clone()
        best, best_round, best_q, t0 = np.inf, 0, fq.clone(), time.time()
        n_f = xb.shape[1]
        for r in range(1, p.ntrees + 1):
            prob = torch.sigmoid(fx)
            g = prob - yt.float()
            h = prob * (1 - prob)
            rows = torch.randperm(n, generator=gen, device=dev)[: max(1, int(p.subsample * n))]
            cols = torch.randperm(n_f, generator=gen, device=dev)[: max(1, int(p.colsample * n_f))].sort().values
            proj = torch.randn((d, p.sketch), generator=gen, device=dev) / p.sketch**0.5
            gs = g[rows] @ proj
            feats, thrs = self._tree(xb, gs, rows, cols, gen)
            leaf = self.route(xb, feats, thrs, p.max_depth)
            n_leaves = 2**p.max_depth
            in_rows = torch.zeros(n, dtype=torch.bool, device=dev)
            in_rows[rows] = True  # leaf values from the sampled rows, as the tree
            lr_ = leaf[in_rows]
            gsum = torch.zeros((n_leaves, d), device=dev).index_add_(0, lr_, g[in_rows])
            hsum = torch.zeros((n_leaves, d), device=dev).index_add_(0, lr_, h[in_rows])
            val = -gsum / (hsum + p.lambda_l2) * p.lr
            fx += val[leaf]
            fv += val[self.route(xvb, feats, thrs, p.max_depth)]
            fq += val[self.route(xqb, feats, thrs, p.max_depth)]
            if r % p.eval_every == 0 or r == p.ntrees:
                loss = float(F.binary_cross_entropy_with_logits(fv, yv))
                if loss < best - 1e-7:
                    best, best_round, best_q = loss, r, fq.clone()
                elif r - best_round >= p.es:
                    break
                if r % (p.eval_every * 50) == 0:
                    log.info("    round %d: held-out BCE %.5f (best %.5f at %d, %.0fs)", r, loss, best, best_round, time.time() - t0)
        log.info("    stopped at round %d, best %d (held-out BCE %.5f, %.0fs)", r, best_round, best, time.time() - t0)
        return torch.sigmoid(best_q).cpu().numpy().astype(np.float32)


# ------------------------------------------------------------------------------------------ the py_boost backend


def _filtered(cls, kwargs: dict) -> dict:
    """Only the keyword arguments ``cls`` accepts (py_boost's names changed between releases)."""
    names = set(inspect.signature(cls).parameters)
    dropped = sorted(set(kwargs) - names)
    if dropped:
        log.warning("py_boost %s: ignoring unsupported arguments %s", cls.__name__, dropped)
    return {k: v for k, v in kwargs.items() if k in names}


def pyboost_fit_predict(p: Params, x, y, x_val, y_val, x_query) -> np.ndarray:
    """The original package (SketchBoost with a random-projection sketch when available)."""
    import py_boost

    kw = dict(ntrees=p.ntrees, lr=p.lr, max_depth=p.max_depth, max_bin=p.max_bin, lambda_l2=p.lambda_l2,
              min_data_in_leaf=p.min_data_in_leaf, subsample=p.subsample, colsample=p.colsample, es=p.es, seed=p.seed,
              verbose=max(p.eval_every * 50, 100), use_hess=True, **p.extra)  # fmt: skip
    if hasattr(py_boost, "SketchBoost"):
        cls = py_boost.SketchBoost
        kw.update(sketch_outputs=p.sketch, sketch_method="proj")
    else:
        cls = py_boost.GradientBoosting
        try:
            from py_boost.multioutput.sketching import RandomProjectionSketch

            kw["multioutput_sketch"] = RandomProjectionSketch(p.sketch)
        except ImportError:
            log.warning("py_boost without RandomProjectionSketch: full multioutput split search (slow)")
    model = cls("bce", **_filtered(cls, kw))
    model.fit(np.asarray(x, np.float32), np.asarray(y, np.float32),
              eval_sets=[{"X": np.asarray(x_val, np.float32), "y": np.asarray(y_val, np.float32)}])  # fmt: skip
    out = model.predict(np.asarray(x_query, np.float32))
    if hasattr(out, "get"):  # a CuPy array
        out = out.get()
    return np.asarray(out, dtype=np.float32)


def pyboost_available() -> bool:
    try:
        import cupy  # noqa: F401
        import py_boost  # noqa: F401
    except Exception:  # noqa: BLE001  (a broken CuPy raises more than ImportError)
        return False
    return True


def fit_predict(backend: str, p: Params, device, *args) -> tuple[np.ndarray, str]:
    """(scores, backend used). ``auto``: py_boost when it imports and runs, otherwise the torch booster."""
    if backend in ("pyboost", "auto") and pyboost_available():
        try:
            return pyboost_fit_predict(p, *args), "pyboost"
        except Exception as e:  # noqa: BLE001
            if backend == "pyboost":
                raise
            log.warning("py_boost failed (%s): falling back to the torch booster", e)
    elif backend == "pyboost":
        raise SystemExit("py_boost / CuPy not importable: pip install cupy-cuda12x py-boost, or use --backend torch")
    return SketchBooster(p, device).fit_predict(*args), "torch"


# ------------------------------------------------------------------------------------------ the CAFA5 component


def features(ctx, kind: str = "prott5") -> np.ndarray:
    """(proteins x features) float32: the embedding (ProtT5, or ProtT5 | ESM-2) and one-hot columns of the most frequent taxa."""
    import cafa5.data
    from cafa5stack.oof import embeddings_and_taxa

    if kind == "cat":
        from cafa5ctrl.gnn_ctrl import patched
        from cafa5stack.extensions.diversity import linked

        with patched(cafa5.data, "PROCESSED", linked("cat")):
            x, tax, _ = embeddings_and_taxa(ctx)
    else:
        x, tax, _ = embeddings_and_taxa(ctx)
    train = ctx.proteins.is_train.to_numpy()
    ids, counts = np.unique(tax[train & (tax >= 2)], return_counts=True)
    top = ids[np.argsort(-counts)[:TOP_TAXA]]
    oh = (tax[:, None] == top[None, :]).astype(np.float32)
    return np.hstack([np.asarray(x, dtype=np.float32), oh])


def component_scores(ctx, x: np.ndarray, train_mask: np.ndarray, query_rows: np.ndarray, p: Params, backend: str, device,
                     n_terms: dict) -> dict[str, sp.csr_matrix]:  # fmt: skip
    from cafa5stack.oof import topk_sparse

    out = {}
    for asp in ASPECTS:
        y_all = ctx.labels[asp]
        rows = np.flatnonzero(train_mask & ctx.labelled(asp))
        counts = np.asarray(y_all[rows].sum(axis=0)).ravel()
        terms = np.argsort(-counts, kind="stable")[: n_terms[asp]]
        terms = np.sort(terms[counts[terms] > 0])
        rng = np.random.default_rng(p.seed)
        perm = rng.permutation(rows)
        n_val = max(1, len(perm) // 20)
        va, tr = np.sort(perm[:n_val]), np.sort(perm[n_val:])
        y = y_all[:, terms]
        t0 = time.time()
        s, used = fit_predict(backend, p, device, x[tr], (y[tr].toarray() > 0), x[va], (y[va].toarray() > 0), x[query_rows])
        full = np.zeros((len(query_rows), y_all.shape[1]), dtype=np.float32)
        full[:, terms] = s
        out[asp] = topk_sparse(full)
        log.info("pyboost %s (%s): %d training proteins, %d terms, %d query proteins (%.1f min)", asp, used, len(tr), len(terms),
                 len(query_rows), (time.time() - t0) / 60)  # fmt: skip
    return out


def run_fold(f: int, p: Params, backend: str, device, kind: str, n_terms: dict) -> None:
    from cafa5stack.oof import load_ctx, save

    ctx = load_ctx()
    q = ctx.rows_of(f)
    acc = ctx.proteins.accession.to_numpy()[q].tolist()
    train_mask = ctx.proteins.is_train.to_numpy() & (ctx.fold != f)
    x = features(ctx, kind)
    save(NAME, f, component_scores(ctx, x, train_mask, q, p, backend, device, n_terms), acc, root=DATA / "oof")


def run_targets(p: Params, backend: str, device, kind: str, n_terms: dict) -> None:
    from cafa5stack.oof import load_ctx

    ctx = load_ctx()
    acc = (TARGETS / "rows.txt").read_text().split()
    rows = np.array([ctx.row[a] for a in acc])
    x = features(ctx, kind)
    s = component_scores(ctx, x, ctx.proteins.is_train.to_numpy(), rows, p, backend, device, n_terms)
    for asp in ASPECTS:
        sp.save_npz(TARGETS / f"{NAME}_{asp}.npz", s[asp].tocsr())


def toy(n: int = 6000, f: int = 40, d: int = 60, seed: int = 0):
    """A multilabel problem with interactions (a linear model cannot fit it fully): labels share a few hidden rules."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, f)).astype(np.float32)
    rules = (x[:, :6] > 0).astype(np.float32)
    inter = np.stack([rules[:, 0] * rules[:, 1], rules[:, 2] * (1 - rules[:, 3]), rules[:, 4] * rules[:, 5]], 1)
    w = rng.standard_normal((9, d)) * 2.5
    logit = np.hstack([rules, inter]) @ w - 1.5
    y = (rng.random((n, d)) < 1 / (1 + np.exp(-logit))).astype(np.uint8)
    return x, y


def mean_ap(y: np.ndarray, s: np.ndarray) -> float:
    from sklearn.metrics import average_precision_score

    cols = [j for j in range(y.shape[1]) if 0 < y[:, j].sum() < len(y)]
    return float(np.mean([average_precision_score(y[:, j], s[:, j]) for j in cols]))


def check(device: str, backend: str = "auto") -> dict:
    """Toy problem: the booster(s) against a prior-only and a logistic-regression baseline (mean AP on held-out rows)."""
    from sklearn.linear_model import LogisticRegression

    x, y = toy()
    tr, va, te = np.arange(0, 4000), np.arange(4000, 4500), np.arange(4500, 6000)
    p = Params(ntrees=400, lr=0.1, max_depth=4, max_bin=32, sketch=8, es=50, eval_every=10)
    res = {"prior": mean_ap(y[te], np.tile(y[tr].mean(0), (len(te), 1)))}
    lr_scores = np.zeros((len(te), y.shape[1]), np.float32)
    for j in range(y.shape[1]):
        if 0 < y[tr, j].sum() < len(tr):
            lr_scores[:, j] = LogisticRegression(max_iter=500).fit(x[tr], y[tr, j]).predict_proba(x[te])[:, 1]
    res["logistic"] = mean_ap(y[te], lr_scores)
    res["torch"] = mean_ap(y[te], SketchBooster(p, device).fit_predict(x[tr], y[tr], x[va], y[va], x[te]))
    if backend != "torch" and pyboost_available():
        try:
            res["pyboost"] = mean_ap(y[te], pyboost_fit_predict(p, x[tr], y[tr], x[va], y[va], x[te]))
        except Exception as e:  # noqa: BLE001
            res["pyboost_error"] = str(e)
    else:
        res["pyboost"] = "not installed (pip install cupy-cuda12x py-boost)"
    return res


def main(argv: list[str] | None = None) -> int:
    import json

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    c = sub.add_parser("check")
    fo = sub.add_parser("fold")
    fo.add_argument("--fold", type=int, required=True)
    ta = sub.add_parser("targets")
    for s in (c, fo, ta):
        s.add_argument("--device", default="cuda")
        s.add_argument("--backend", choices=["auto", "torch", "pyboost"], default="auto")
    for s in (fo, ta):
        s.add_argument("--input", choices=["prott5", "cat"], default="prott5")
        s.add_argument("--terms", default=",".join(f"{a}={n}" for a, n in TERMS.items()), help="terms per aspect, e.g. BPO=3000,...")
        s.add_argument("--ntrees", type=int, default=5000)
        s.add_argument("--lr", type=float, default=0.05)
        s.add_argument("--max-depth", type=int, default=6)
        s.add_argument("--sketch", type=int, default=16)
        s.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    if a.stage == "check":
        res = check(a.device, a.backend)
        print(json.dumps(res, indent=1))
        ok = res["torch"] > res["prior"] + 0.1  # the job fails (and the runs waiting for it are cancelled) when the booster does not learn
        print("booster check " + ("ok" if ok else "FAILED: the torch booster is not clearly better than the prior"))
        return 0 if ok else 1
    n_terms = {k: int(v) for k, v in (t.split("=") for t in a.terms.split(","))}
    p = Params(ntrees=a.ntrees, lr=a.lr, max_depth=a.max_depth, sketch=a.sketch, seed=a.seed)
    if a.stage == "fold":
        run_fold(a.fold, p, a.backend, a.device, a.input, n_terms)
    else:
        run_targets(p, a.backend, a.device, a.input, n_terms)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
