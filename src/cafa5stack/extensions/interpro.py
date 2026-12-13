"""InterPro-only MLP as an OOF stacker component (the K5 control that scored 0.4838).

This is the `cafa5ext.dgz` network with ``el_weight=0``: binary InterPro vector -> 1024-unit MLP, one sigmoid per
trained term. The ontology axiom loss and zero-shot terms are deliberately excluded, so the component measures
the independent signal of the InterPro input rather than benchmark behaviour.

    python -m cafa5stack.extensions.interpro --fold 0 --device cuda --seeds 3
    python -m cafa5stack.extensions.interpro --targets --device cuda --seeds 3

OOF files go to ``data_cafa5stack/ext/oof/interpro/``; target files to ``data_cafa5stack/ext/targets/``.
"""

from __future__ import annotations

import argparse
import logging
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp

from cafa5stack.extensions import ASPECTS, OOF, TARGETS

log = logging.getLogger(__name__)
MIN_COUNT = 10  # the control's trained-term threshold


def interpro_matrix(path=None) -> sp.csr_matrix:
    from cafa5ext import PROCESSED

    p = path or (PROCESSED / "interpro.npz")
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run `python -m cafa5ext.interpro download` and `... build`")
    return sp.load_npz(p).tocsr()


def train_predict(
    x: sp.csr_matrix,
    y_all: sp.csr_matrix,
    terms: list[str],
    train_rows: np.ndarray,
    query_rows: np.ndarray,
    seed: int,
    device,
    min_count: int = MIN_COUNT,
    max_epochs: int = 30,
) -> sp.csr_matrix:
    """One seed of the InterPro-only model, returned as a sparse top-200 matrix over all aspect terms."""
    from cafa5ext import axioms, dgz

    counts = np.asarray(y_all[train_rows].sum(axis=0)).ravel()
    keep = np.flatnonzero(counts >= min_count)
    y = y_all[:, keep].tocsr()
    labelled = np.asarray(y[train_rows].getnnz(axis=1)).ravel() > 0
    rows = train_rows[labelled]
    nf = axioms.NormalForms()
    model = dgz.train_model(
        x, y[rows], rows, nf, 0, 0, seed, device,
        el_weight=0.0, max_epochs=max_epochs,
    )
    p = dgz.predict(model, x, query_rows, device)
    full = np.zeros((len(query_rows), y_all.shape[1]), dtype=np.float32)
    full[:, keep] = p
    from cafa5stack.oof import topk_sparse

    log.info(
        "interpro: %d training proteins, %d trained terms, query %d",
        len(rows), len(keep), len(query_rows),
    )
    return topk_sparse(full)


def oof_fold(
    f: int, seeds: int = 3, device: str = "cuda", min_count: int = MIN_COUNT, max_epochs: int = 30,
    x: sp.csr_matrix | None = None,
) -> dict[str, sp.csr_matrix]:
    from cafa5stack.oof import load_ctx, save

    ctx = load_ctx()
    q = ctx.rows_of(f)
    train = np.flatnonzero(ctx.proteins.is_train.to_numpy() & (ctx.fold != f))
    x = x if x is not None else interpro_matrix()
    out = {}
    for asp in ASPECTS:
        accum = None
        for seed in range(seeds):
            s = train_predict(x, ctx.labels[asp], ctx.terms[asp], train, q, seed, device, min_count, max_epochs)
            accum = s if accum is None else (accum + s).tocsr()
        out[asp] = (accum / seeds).tocsr()
    save("interpro", f, out, ctx.proteins.accession.to_numpy()[q].tolist(), root=OOF)
    log.info("interpro fold %d done", f)
    return out


def target(
    seeds: int = 3, device: str = "cuda", min_count: int = MIN_COUNT, max_epochs: int = 30,
    x: sp.csr_matrix | None = None,
) -> dict[str, sp.csr_matrix]:
    """The same component for the evaluation proteins, trained on all training proteins."""
    from cafa5stack.oof import load_ctx
    from cafa5stack.run import eval_rows

    ctx = load_ctx()
    acc, rows = eval_rows(ctx)
    train = np.flatnonzero(ctx.proteins.is_train.to_numpy())
    x = x if x is not None else interpro_matrix()
    TARGETS.mkdir(parents=True, exist_ok=True)
    (TARGETS / "rows.txt").write_text("\n".join(acc) + "\n")
    out = {}
    for asp in ASPECTS:
        accum = None
        for seed in range(seeds):
            s = train_predict(x, ctx.labels[asp], ctx.terms[asp], train, rows, seed, device, min_count, max_epochs)
            accum = s if accum is None else (accum + s).tocsr()
        out[asp] = (accum / seeds).tocsr()
        sp.save_npz(TARGETS / f"interpro_{asp}.npz", out[asp])
    log.info("interpro targets done")
    return out


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fold", type=int)
    ap.add_argument("--targets", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--min-count", type=int, default=MIN_COUNT)
    ap.add_argument("--max-epochs", type=int, default=30)
    a = ap.parse_args(argv)
    if a.targets:
        target(a.seeds, a.device, a.min_count, a.max_epochs)
    elif a.fold is not None:
        oof_fold(a.fold, a.seeds, a.device, a.min_count, a.max_epochs)
    else:
        ap.error("give --fold F or --targets")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())