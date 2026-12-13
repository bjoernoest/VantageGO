"""IC-weighted BCE experiment for the CAFA5 GNN on STRING (BPO first).

The frozen GNN is the best single neural model (0.4928) and is trained with plain binary cross-entropy on
propagated labels. Propagation already marks ancestors of an annotated term as positive, but every positive
counts equally. This module tests whether *specific* positive terms should weigh more:

    IC(t) = -log((n_t + alpha) / (n_visible + 2 * alpha))

The IC is min-max scaled over the trained vocabulary and mapped to ``1 + strength * scaled_IC``. Thus the most
generic trained term keeps weight 1 and the most specific term gets ``1 + strength`` (capped). By default only
positive entries receive the IC weight: negatives and masking keep the frozen model's behaviour. This preserves
CAFA's rule that a strict descendant of a true term is not a partial match, while making a missed specific term
more costly than a missed generic one.

The experiment is an OOF A/B, not a new final model:

    python -m cafa5stack.extensions.ic_loss --fold 0 --device cuda
    python -m cafa5stack.extensions.ic_loss --evaluate

For each fold the same GNN is trained twice with the same seed: ``bce`` (ordinary BCE) and ``ic`` (IC-weighted
BCE). Outputs are new files under ``data_cafa5stack/ext/oof/ic_loss/`` and
``reports/cafa5stack_ext/ic_loss/``. No frozen model, prediction, or report is touched, and no final CAFA5 ground
truth is read.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp

from cafa5stack.extensions import ASPECTS, DATA, REPORTS

log = logging.getLogger(__name__)
OOF = DATA / "oof" / "ic_loss"
REPORT = REPORTS / "ic_loss"


@dataclass(frozen=True)
class ICWeights:
    """Mapping from visible training counts to a bounded positive-term weight."""

    strength: float = 1.0
    alpha: float = 1.0
    max_weight: float = 3.0
    positive_only: bool = True


def information_content(counts: np.ndarray, n_visible: int, alpha: float = 1.0) -> np.ndarray:
    """Smoothed IC per term; ``counts`` and ``n_visible`` must come from visible proteins only."""
    counts = np.asarray(counts, dtype=np.float64)
    n = max(int(n_visible), 1)
    freq = (counts + alpha) / (n + 2.0 * alpha)
    return -np.log(np.clip(freq, 1e-12, 1.0))


def ic_term_weights(counts: np.ndarray, n_visible: int, cfg: ICWeights = ICWeights()) -> np.ndarray:
    """Weights for trained columns: 1 for the most generic term, up to ``1 + strength`` for the most specific.

    A zero-count column is not in the trained vocabulary; its weight is 1 so it can never be used as a positive.
    If all positive counts are equal, every weight is 1 and the loss is ordinary BCE.
    """
    counts = np.asarray(counts, dtype=np.float64)
    w = np.ones(len(counts), dtype=np.float32)
    positive = counts > 0
    if not positive.any() or cfg.strength <= 0:
        return w
    ic = information_content(counts, n_visible, cfg.alpha)
    lo, hi = float(ic[positive].min()), float(ic[positive].max())
    if hi <= lo:
        return w
    scaled = np.clip((ic - lo) / (hi - lo), 0.0, 1.0)
    w[positive] = 1.0 + float(cfg.strength) * scaled[positive]
    if cfg.max_weight > 0:
        w = np.minimum(w, float(cfg.max_weight))
    return w.astype(np.float32)


def weighted_bce_with_logits(
    logits,
    targets,
    mask,
    term_weights=None,
    positive_only: bool = True,
):
    """Masked BCE with optional per-term weights.

    ``term_weights=None`` or all-ones weights reproduces the frozen GNN's loss exactly. With
    ``positive_only=True`` only positive targets are reweighted; false-positive cost is unchanged.
    """
    import torch
    import torch.nn.functional as F

    loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    if term_weights is None:
        return (loss * mask).sum() / mask.sum().clamp(min=1)
    w = term_weights.to(dtype=loss.dtype)[None, :].expand_as(loss)
    if positive_only:
        w = torch.where(targets > 0, w, torch.ones_like(w))
    weighted_mask = mask * w
    return (loss * weighted_mask).sum() / weighted_mask.sum().clamp(min=1)


def fit(
    data: dict,
    device,
    seed: int = 0,
    term_weights: np.ndarray | None = None,
    positive_only: bool = True,
    max_epochs: int = 30,
    patience: int = 5,
    batch: int = 4096,
    d: int = 512,
    lr: float = 1e-3,
) -> tuple:
    """Train the frozen GNN architecture with BCE or IC-weighted BCE.

    This intentionally mirrors ``cafa5.gnn.fit`` so the only difference between the two runs is the loss. The
    model, seed, batches, early stopping and optimizer are identical.
    """
    import torch

    from cafa5.gnn import make_net, to_torch_sparse

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    n_rel = len(data["adjs"])
    y = data["y"].tocsr()
    freq = np.asarray(y[data["rows"][data["seeds_pos"]]].sum(axis=0)).ravel() / max(len(data["seeds_pos"]), 1)
    p = np.clip(freq, 1e-6, 1 - 1e-6)
    model = make_net(
        data["x"].shape[1], data["n_taxa"], n_rel, y.shape[1], data["col_aspect"], np.log(p / (1 - p)), d=d
    ).to(device)
    x = torch.from_numpy(data["x"]).to(device).float()
    tax = torch.from_numpy(data["tax"]).to(device)
    adjs = [to_torch_sparse(a, device) for a in data["adjs"]]
    col_aspect = torch.from_numpy(data["col_aspect"]).to(device)
    ann = torch.from_numpy(data["ann"]).to(device)
    tw = None if term_weights is None else torch.from_numpy(np.asarray(term_weights, dtype=np.float32)).to(device)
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
        return weighted_bce_with_logits(lg, yb, mask, tw, positive_only)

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
            v = float(
                np.mean(
                    [loss_of(h, val[i : i + batch], [True] * n_rel).item() for i in range(0, len(val), batch)]
                )
            )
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


# ------------------------------------------------------------------------------------------ OOF experiment


def prepare_fold(ctx, f: int, min_count: int = 5) -> tuple[dict, dict]:
    """GNN inputs for one OOF fold, with the held-out fold's labels removed from every label-derived input."""
    from cafa5.data import PROCESSED
    from cafa5.gnn import neighbour_shares
    from cafa5.mlp import taxon_ids
    from cafa5.net import shrink_normalise
    from cafa5.string_net import protein_taxa
    from cafa5stack.oof import load_graphs

    proteins = ctx.proteins
    train = proteins.is_train.to_numpy()
    visible = train & (ctx.fold != f)
    q = ctx.rows_of(f)
    ptax = protein_taxa()
    tax_all = taxon_ids(ptax.taxon.to_numpy(), train)
    comb, _, prof = load_graphs(ctx)
    adjs = [shrink_normalise(comb, 1.0), shrink_normalise(prof, 1.0)]
    x = np.load(PROCESSED / "x_prott5.npy", mmap_mode="r")

    ys, local_cols, col_aspect, counts = [], [], [], []
    for ai, asp in enumerate(ASPECTS):
        y = ctx.labels[asp].tocsr()
        c = np.asarray(y[np.flatnonzero(visible)].sum(axis=0)).ravel()
        cols = np.flatnonzero(c >= min_count)
        ys.append(y[:, cols].tocsr())
        local_cols.append(cols)
        counts.append(c[cols])
        col_aspect.extend([ai] * len(cols))
    y_all = sp.hstack(ys).tocsr().astype(np.float32)
    y_all.data[:] = 1.0
    y_train = (sp.diags(visible.astype(np.float32)) @ y_all).tocsr()
    ann = np.stack([y.getnnz(axis=1) > 0 for y in ys], axis=1) & visible[:, None]
    seeds_global = np.flatnonzero(ann.any(axis=1))
    rows = np.union1d(seeds_global, q).astype(np.int64)
    seeds_pos = np.searchsorted(rows, seeds_global)
    q_pos = np.searchsorted(rows, q)
    z = [neighbour_shares(a, y_train, rows) for a in adjs]
    data = {
        "x": x,
        "tax": tax_all,
        "n_taxa": int(tax_all.max()) + 1,
        "adjs": adjs,
        "y": y_all,
        "z": z,
        "rows": rows,
        "seeds_pos": seeds_pos,
        "ann": ann[rows],
        "col_aspect": np.asarray(col_aspect, dtype=np.int64),
        "counts": np.concatenate(counts),
        "n_visible": int(visible.sum()),
    }
    meta = {
        "q": q,
        "q_pos": q_pos,
        "local_cols": local_cols,
        "col_aspect": np.asarray(col_aspect, dtype=np.int64),
        "visible": visible,
    }
    return data, meta


def predict_by_aspect(model, model_ctx, data: dict, meta: dict, ctx, batch: int = 2048) -> dict[str, sp.csr_matrix]:
    """Predict the fold sample and return top-200 sparse matrices over all aspect terms."""
    from cafa5.gnn import predict_rows
    from cafa5stack.oof import topk_sparse

    p = predict_rows(model, model_ctx, data, meta["q_pos"], batch=batch)
    out = {}
    for ai, asp in enumerate(ASPECTS):
        full = np.zeros((len(meta["q"]), len(ctx.terms[asp])), dtype=np.float32)
        take = np.flatnonzero(meta["col_aspect"] == ai)
        full[:, meta["local_cols"][ai]] = p[:, take]
        out[asp] = topk_sparse(full)
    return out


def save_variant(variant: str, f: int, scores: dict[str, sp.csr_matrix], rows_acc: list[str]) -> None:
    """Write one variant's fold matrices under the extension-only OOF directory."""
    root = OOF / variant
    root.mkdir(parents=True, exist_ok=True)
    for asp, m in scores.items():
        sp.save_npz(root / f"fold{f}_{asp}.npz", m.tocsr())
    (OOF / f"fold{f}_rows.txt").write_text("\n".join(rows_acc) + "\n")


def load_variant_fold(variant: str, f: int) -> dict[str, sp.csr_matrix]:
    root = OOF / variant
    out = {}
    for asp in ASPECTS:
        p = root / f"fold{f}_{asp}.npz"
        if not p.exists():
            raise FileNotFoundError(f"{p} missing: run ic_loss --fold {f} first")
        out[asp] = sp.load_npz(p).tocsr()
    return out


def run_fold(
    f: int,
    seed: int = 0,
    cfg: ICWeights = ICWeights(),
    device: str = "cuda",
    min_count: int = 5,
    max_epochs: int = 30,
) -> dict:
    """Train BCE and IC-BCE on the same fold and save both as new extension components."""
    from cafa5stack.oof import load_ctx

    ctx = load_ctx()
    data, meta = prepare_fold(ctx, f, min_count)
    weights = ic_term_weights(data["counts"], data["n_visible"], cfg)
    log.info(
        "fold %d: %d visible proteins, %d trained columns, IC weight range %.3f..%.3f",
        f, data["n_visible"], len(weights), float(weights.min()), float(weights.max()),
    )
    scores = {}
    history = {}
    for variant, tw in (("bce", None), ("ic", weights)):
        model, model_ctx, hist = fit(
            data, device, seed=seed, term_weights=tw, positive_only=cfg.positive_only,
            max_epochs=max_epochs,
        )
        scores[variant] = predict_by_aspect(model, model_ctx, data, meta, ctx)
        history[variant] = hist
        log.info("fold %d %s: final held-out loss %.5f", f, variant, hist[-1][1])
    acc = ctx.proteins.accession.to_numpy()[meta["q"]].tolist()
    for variant, per in scores.items():
        save_variant(variant, f, per, acc)
    OOF.mkdir(parents=True, exist_ok=True)
    (OOF / f"fold{f}.json").write_text(
        json.dumps(
            {
                "seed": seed,
                "min_count": min_count,
                "weights": cfg.__dict__,
                "n_visible": data["n_visible"],
                "columns": len(weights),
                "weight_min": float(weights.min()),
                "weight_max": float(weights.max()),
                "history": {k: v for k, v in history.items()},
            },
            indent=1,
        )
        + "\n"
    )
    return scores


def evaluate(k: int = 5, boot: int = 500, seed: int = 0) -> pd.DataFrame:
    """Paired OOF wFmax of IC-weighted BCE versus ordinary BCE, per aspect (BPO first)."""
    from cafa5 import EVAL
    from cafa5stack import metrics
    from cafa5stack.oof import load_ctx
    from cafa5stack.run import concat_counts

    ctx = load_ctx()
    ontos = metrics.load_ontologies(EVAL / "go-basic.obo", EVAL / "IA_t0.tsv")
    rows, paired = [], []
    for asp in ASPECTS:
        parts = {"bce": [], "ic": []}
        for f in range(k):
            q = ctx.rows_of(f)
            acc = ctx.proteins.accession.to_numpy()[q]
            coo = ctx.labels[asp][q].tocoo()
            terms = np.asarray(ctx.terms[asp])
            pairs = pd.DataFrame({"p": acc[coo.row], "t": terms[coo.col]})
            cell = metrics.make_cell(asp, ontos[asp], pairs, None)
            pos = {a: i for i, a in enumerate(acc)}
            order = [pos[p] for p in cell.proteins]
            for variant in ("bce", "ic"):
                m = load_variant_fold(variant, f)[asp]
                parts[variant].append(
                    metrics.counts_from_matrix(cell, metrics.scores_matrix(cell, m[order], ctx.terms[asp]))
                )
        cn = {name: concat_counts(c) for name, c in parts.items()}
        w = metrics.bootstrap_weights(len(cn["bce"].proteins), boot, seed)
        for name in ("bce", "ic"):
            lo, hi = metrics.interval(metrics.bootstrap(cn[name], w))
            rows.append(
                {"aspect": asp, "model": name, "wFmax": metrics.wfmax(cn[name]), "lo": lo, "hi": hi,
                 "proteins": len(cn[name].proteins)}
            )
        paired.append({"aspect": asp, "contrast": "ic_minus_bce", **metrics.paired(cn["ic"], cn["bce"], w)})
    out = pd.DataFrame(rows)
    REPORT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(paired).to_csv(REPORT / "paired.tsv", sep="\t", index=False)
    out.to_csv(REPORT / "internal.tsv", sep="\t", index=False)
    (REPORT / "summary.json").write_text(
        json.dumps({f"{r.model}:{r.aspect}": float(r.wFmax) for r in out.itertuples()}, indent=1) + "\n"
    )
    return out


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fold", type=int)
    ap.add_argument("--evaluate", action="store_true")
    ap.add_argument("--all", action="store_true", help="run all folds, then evaluate (local alternative to Slurm)")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--min-count", type=int, default=5)
    ap.add_argument("--max-epochs", type=int, default=30)
    ap.add_argument("--strength", type=float, default=ICWeights.strength)
    ap.add_argument("--alpha", type=float, default=ICWeights.alpha)
    ap.add_argument("--max-weight", type=float, default=ICWeights.max_weight)
    ap.add_argument("--boot", type=int, default=500)
    a = ap.parse_args(argv)
    cfg = ICWeights(strength=a.strength, alpha=a.alpha, max_weight=a.max_weight)
    if a.all:
        for f in range(a.k):
            run_fold(f, a.seed, cfg, a.device, a.min_count, a.max_epochs)
        out = evaluate(a.k, a.boot, a.seed)
        print(out.to_string(index=False))
    elif a.evaluate:
        out = evaluate(a.k, a.boot, a.seed)
        print(out.to_string(index=False))
    elif a.fold is not None:
        run_fold(a.fold, a.seed, cfg, a.device, a.min_count, a.max_epochs)
    else:
        ap.error("give --fold F, --evaluate or --all")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
