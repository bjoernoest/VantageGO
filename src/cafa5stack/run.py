"""Stages of the CAFA5 stacker (K4); ``CAFA5STACK_RUN.md`` has the order and the Slurm jobs.

    python -m cafa5stack.folds                    # folds.tsv: homology-grouped folds and the sample (CPU)
    python -m cafa5stack.oof <component> --fold F # out-of-fold scores of mlp / knn / blast / net / gnn for fold F (GPU for mlp, gnn)
    python -m cafa5stack.run targets              # the same components for the evaluation proteins (knn, blast: new; mlp, net, gnn: the frozen runs)
    python -m cafa5stack.run fit                  # leave-one-fold-out check of the stacker, final model, prediction files; no ground truth read
    python -m cafa5stack.run score                # the one look at the final ground truth (CAFA-evaluator-PK), logged in reports/cafa5/final_runs.log

Selection rule, fixed before any run: per aspect the stacker replaces the fixed mean fusion only if, on the out-of-fold proteins, its wFmax is
higher than that of the best single component *and* of the mean fusion with a paired bootstrap probability of not being better below 0.05; otherwise
that aspect keeps the mean fusion. ``reports/cafa5stack/internal.tsv`` and ``internal_paired.tsv`` hold the numbers behind the decision.
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from cafa5stack import DATA, REPORTS, metrics, stack
from cafa5stack.oof import (
    ASPECTS,
    COMPONENTS,
    TOPK,
    Ctx,
    load,
    load_ctx,
    load_graphs,
    tsv_to_sparse,
)

log = logging.getLogger(__name__)
TARGETS = DATA / "targets"
USED = (
    "mlp",
    "knn",
    "blast",
    "net",
    "gnn",
)  # components of the stacker (gnn_go is weaker and costs as much: not in by default)
EVIDENCE_WEIGHT = 0.2  # the share of the non-experimental annotations in stack_all: one of five equal components in the track's fusions
FROZEN = {  # frozen target predictions of the components that already ran on the evaluation proteins
    "mlp": "mlp/mlp_prott5_taxon", "net": "net/net_full", "gnn": "gnn/gnn_string", "gnn_go": "gnn/gnn_go",
}  # fmt: skip


def trim(m: sp.csr_matrix, k: int = TOPK) -> sp.csr_matrix:
    """Keep the ``k`` largest scores of every row."""
    m = m.tocsr()
    rows, cols, vals = [], [], []
    for i in range(m.shape[0]):
        lo, hi = m.indptr[i], m.indptr[i + 1]
        d, c = m.data[lo:hi], m.indices[lo:hi]
        if hi - lo > k:
            top = np.argpartition(-d, k - 1)[:k]
            d, c = d[top], c[top]
        rows.append(np.full(len(d), i))
        cols.append(c)
        vals.append(d)
    if not rows:
        return m
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=m.shape)


# --------------------------------------------------------------------------------------------------------------------
def eval_rows(ctx: Ctx) -> tuple[list[str], np.ndarray]:
    from cafa5.naive import eval_proteins

    acc = [p for p in sorted(eval_proteins()) if p in ctx.row]
    return acc, np.array([ctx.row[p] for p in acc])


def target_path(comp: str, asp: str) -> Path:
    return TARGETS / f"{comp}_{asp}.npz"


def run_targets(device: str, threads: int) -> None:
    from cafa5 import REPORTS as R5
    from cafa5.reproduce import find
    from cafa5stack.oof import blast_scores, knn_scores

    ctx = load_ctx()
    acc, rows = eval_rows(ctx)
    TARGETS.mkdir(parents=True, exist_ok=True)
    (TARGETS / "rows.txt").write_text("\n".join(acc) + "\n")
    train = ctx.proteins.is_train.to_numpy()
    mats: dict[str, dict[str, sp.csr_matrix]] = {}
    for comp, rel in FROZEN.items():
        f = R5 / rel / "predictions.tsv"
        if f.exists():
            mats[comp] = {a: trim(m) for a, m in tsv_to_sparse(f, acc, ctx.terms).items()}
        else:
            log.warning("%s: no %s (run the frozen component first); the stacker cannot use it", comp, f)
    mats["knn"] = knn_scores(ctx, train, rows)
    mats["blast"] = blast_scores(ctx, train, acc, threads)
    mats["evidence"] = {a: m for a, m in tsv_to_sparse(find("all_evidence"), acc, ctx.terms).items()}
    for comp, per in mats.items():
        for asp, m in per.items():
            sp.save_npz(target_path(comp, asp), m.tocsr())
        log.info("%s saved for %d evaluation proteins", comp, len(acc))


# --------------------------------------------------------------------------------------------------------------------
def load_oof(k: int, comps: tuple[str, ...]):
    """{fold: (accessions, {aspect: [component matrices]})}"""
    from cafa5stack.oof import OOF

    out = {}
    for f in range(k):
        acc = (OOF / f"rows_fold{f}.txt").read_text().split()
        per = {asp: [] for asp in ASPECTS}
        for c in comps:
            s = load(c, f)
            for asp in ASPECTS:
                per[asp].append(s[asp])
        out[f] = (acc, per)
    return out


def aspect_tables(ctx: Ctx, ontos: dict, has_net: np.ndarray):
    from cafa5stack.stack import term_features

    tf = {}
    train = ctx.proteins.is_train.to_numpy()
    for asp in ASPECTS:
        o = ontos[asp]
        n_anc = np.asarray(o.closure.sum(axis=1)).ravel()
        tf[asp] = term_features(ctx.labels[asp][np.flatnonzero(train)], o.ia, n_anc)
    return tf


def internal_counts(
    ctx: Ctx, onto, asp: str, acc: list[str], models: dict[str, sp.csr_matrix]
) -> dict[str, metrics.Counts]:
    """Cell of the proteins ``acc`` (labels = ground truth, nothing known) and the counts of every model's scores."""
    rows = np.array([ctx.row[a] for a in acc])
    coo = ctx.labels[asp][rows].tocoo()
    terms = np.array(ctx.terms[asp])
    pairs = pd.DataFrame({"p": np.array(acc)[coo.row], "t": terms[coo.col]})
    cell = metrics.make_cell(asp, onto, pairs, None)
    pos = {a: i for i, a in enumerate(acc)}
    order = [pos[p] for p in cell.proteins]
    return {
        name: metrics.counts_from_matrix(cell, metrics.scores_matrix(cell, m[order], ctx.terms[asp]))
        for name, m in models.items()
    }


def concat_counts(parts: list[metrics.Counts]) -> metrics.Counts:
    return metrics.Counts(
        [p for c in parts for p in c.proteins],
        np.vstack([c.prec for c in parts]), np.vstack([c.has for c in parts]),
        np.vstack([c.rec for c in parts]), np.concatenate([c.valid for c in parts]),
    )  # fmt: skip


def cross_validate(ctx: Ctx, onto, asp: str, oof: dict, comps: tuple[str, ...], tf: np.ndarray, has_net: np.ndarray, k: int, boot: int,
                   seed: int, max_iter: int):  # fmt: skip
    """Leave-one-fold-out check of the stacker for one aspect. Returns (rows, paired rows, stacker wins?, final model on all folds)."""
    v = len(ctx.terms[asp])
    tables = {}
    for f, (acc, per) in oof.items():
        rows = np.array([ctx.row[a] for a in acc])
        df, keys = stack.candidate_table(per[asp], tf, has_net[rows])
        df["y"] = stack.labels_at(ctx.labels[asp][rows].tocsr(), keys)
        tables[f] = (df, keys, len(acc))
    counts: dict[str, list[metrics.Counts]] = {}
    for f in range(k):
        tr = pd.concat([tables[g][0] for g in range(k) if g != f])
        model = stack.make_model(seed, max_iter).fit(tr.drop(columns="y"), tr.y)
        df, keys, n = tables[f]
        p = model.predict_proba(df.drop(columns="y"))[:, 1]
        acc, per = oof[f]
        cand = {"stack": stack.scores_to_sparse(keys, p, (n, v))}
        for name, m in zip(comps, per[asp], strict=True):
            cand[name] = m
        cand["mean_fusion"] = stack.mean_fusion(per[asp])
        for name, c in internal_counts(ctx, onto, asp, acc, cand).items():
            counts.setdefault(name, []).append(c)
        log.info("%s fold %d done", asp, f)
    cn = {name: concat_counts(parts) for name, parts in counts.items()}
    w = metrics.bootstrap_weights(len(next(iter(cn.values())).proteins), boot, seed)
    best = max(comps, key=lambda c: metrics.wfmax(cn[c]))
    rows_out, paired_out = [], []
    for name, c in cn.items():
        lo, hi = metrics.interval(metrics.bootstrap(c, w))
        rows_out.append(
            {
                "aspect": asp,
                "model": name,
                "wFmax": metrics.wfmax(c),
                "lo": lo,
                "hi": hi,
                "proteins": len(c.proteins),
            }
        )
    for ref in (best, "mean_fusion"):
        paired_out.append({"aspect": asp, "stack_minus": ref, **metrics.paired(cn["stack"], cn[ref], w)})
    wins = all(r["p_not_better"] < 0.05 and r["diff"] > 0 for r in paired_out)
    log.info(
        "%s: stacker %s the best component (%s) and the mean fusion",
        asp,
        "beats" if wins else "does NOT beat",
        best,
    )
    tr = pd.concat([t[0] for t in tables.values()])
    return rows_out, paired_out, bool(wins), stack.make_model(seed, max_iter).fit(tr.drop(columns="y"), tr.y)


def run_fit(k: int, boot: int, comps: tuple[str, ...], seed: int, max_iter: int) -> None:
    from cafa5 import EVAL

    ctx = load_ctx()
    ontos = metrics.load_ontologies(EVAL / "go-basic.obo", EVAL / "IA_t0.tsv")
    comb, _, _ = load_graphs(ctx)
    has_net = np.asarray(comb.getnnz(axis=1)).ravel() > 0
    tf = aspect_tables(ctx, ontos, has_net)
    oof = load_oof(k, comps)
    REPORTS.mkdir(parents=True, exist_ok=True)
    rows_out, paired_out, use_stack = [], [], {}
    models = {}
    for asp in ASPECTS:
        r, pr, wins, models[asp] = cross_validate(
            ctx, ontos[asp], asp, oof, comps, tf[asp], has_net, k, boot, seed, max_iter
        )
        rows_out += r
        paired_out += pr
        use_stack[asp] = wins
    pd.DataFrame(rows_out).to_csv(REPORTS / "internal.tsv", sep="\t", index=False)
    pd.DataFrame(paired_out).to_csv(REPORTS / "internal_paired.tsv", sep="\t", index=False)
    pd.Series(use_stack).to_csv(REPORTS / "use_stack.tsv", sep="\t", header=["use_stack"])
    apply_to_targets(ctx, ontos, models, tf, has_net, comps, use_stack)


def apply_to_targets(
    ctx: Ctx,
    ontos: dict,
    models: dict,
    tf: dict,
    has_net: np.ndarray,
    comps: tuple[str, ...],
    use_stack: dict,
) -> None:
    acc = (TARGETS / "rows.txt").read_text().split()
    rows = np.array([ctx.row[a] for a in acc])
    out: dict[str, dict[str, sp.csr_matrix]] = {"stack": {}, "stack_all": {}}
    for asp in ASPECTS:
        per = [sp.load_npz(target_path(c, asp)).tocsr() for c in comps]
        ev = sp.load_npz(target_path("evidence", asp)).tocsr()
        if use_stack[asp]:
            df, keys = stack.candidate_table(per, tf[asp], has_net[rows])
            p = models[asp].predict_proba(df)[:, 1]
            s = stack.scores_to_sparse(keys, p, (len(acc), len(ctx.terms[asp])))
        else:
            s = stack.mean_fusion(per)
        out["stack"][asp] = s
        out["stack_all"][asp] = ((1 - EVIDENCE_WEIGHT) * s + EVIDENCE_WEIGHT * ev).tocsr()
    for name, per_aspect in out.items():
        d = REPORTS / name
        d.mkdir(parents=True, exist_ok=True)
        stack.write_scores(d / "predictions.tsv", acc, per_aspect, ctx.terms, ontos)
        log.info("%s written (%s)", name, d / "predictions.tsv")


def run_score(threads: int) -> None:
    from cafa5 import REPORTS as R5
    from cafa5.evaluate import evaluate
    from cafa5.fuse import ranking_score

    for name in ("stack", "stack_all"):
        pred = REPORTS / name / "predictions.tsv"
        with open(R5 / "final_runs.log", "a") as f:  # every look at the final ground truth
            f.write(f"{dt.datetime.now().isoformat(timespec='seconds')}\t{name}\tcafa5stack\n")
        table = evaluate(pred, REPORTS / name / "eval", threads=threads)
        table.to_csv(REPORTS / name / "cells.tsv", sep="\t", index=False)
        print(name, f"ranking score {ranking_score(table):.4f}")
        print(table.round(4).to_string(index=False))


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["targets", "fit", "score"])
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--boot", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-iter", type=int, default=120)
    ap.add_argument("--components", nargs="+", default=list(USED), choices=list(COMPONENTS))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args(argv)
    if a.stage == "targets":
        run_targets(a.device, a.threads)
    elif a.stage == "fit":
        run_fit(a.k, a.boot, tuple(a.components), a.seed, a.max_iter)
    else:
        run_score(a.threads)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
