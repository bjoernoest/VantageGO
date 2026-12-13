"""Final extension models: train on all OOF folds, predict the evaluation proteins, fuse, and (optionally) score.

The stages mirror the other tracks:

    python -m cafa5stack.extensions.predict targets   # extension target components (adaptive kNN, InterPro)
    python -m cafa5stack.extensions.predict fit       # fit A/B on OOF (calls run.fit) and save final models
    python -m cafa5stack.extensions.predict predict  # write per-variant prediction files, no ground truth
    python -m cafa5stack.extensions.predict fuse     # fuse extension models and, if present, the frozen stacker
    python -m cafa5stack.extensions.predict score    # ONE look at the final ground truth, logged, evaluated

All outputs are below ``reports/cafa5stack_ext`` / ``data_cafa5stack/ext``. No frozen file is touched.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging

import numpy as np
import pandas as pd
import scipy.sparse as sp

from cafa5stack.extensions import ASPECTS, DATA, REPORTS, adaptive, checks, evidence, interpro, taxon

log = logging.getLogger(__name__)
MODELS = DATA / "models"
TARGETS = DATA / "targets"


def target_rows(ctx) -> tuple[list[str], np.ndarray]:
    from cafa5stack.run import eval_rows

    return eval_rows(ctx)


def adaptive_targets(ctx, acc: list[str], rows: np.ndarray) -> dict[str, sp.csr_matrix]:
    """Adaptive kNN for the evaluation proteins using the median OOF-selected delta per aspect."""
    from cafa5stack.oof import embeddings_and_taxa, topk_sparse_matrix

    sel = DATA / "oof" / "knn_adapt" / "selection.json"
    if not sel.exists():
        raise FileNotFoundError(f"{sel} missing: run adaptive --select-all")
    selection = json.loads(sel.read_text())
    x, _, _ = embeddings_and_taxa(ctx)
    xn = adaptive.normalize(x)
    train = ctx.proteins.is_train.to_numpy()
    out = {}
    for asp in ASPECTS:
        deltas = [selection[str(f)][asp]["delta"] for f in range(len(selection)) if asp in selection[str(f)]]
        delta = float(np.median(deltas)) if deltas else adaptive.DELTA_GRID[1]
        source = np.flatnonzero(train & ctx.labelled(asp))
        nb = adaptive.top_neighbours(xn[rows], xn[source], source, max_k=adaptive.MAX_K)
        scores, _ = adaptive.scores_for_delta(nb, ctx.labels[asp], delta, max_k=adaptive.MAX_K)
        out[asp] = topk_sparse_matrix(scores)
        log.info("adaptive targets %s: delta %.3f", asp, delta)
    return out


def build_targets(ctx) -> dict[str, dict[str, sp.csr_matrix]]:
    """All extension target components: frozen target matrices + adaptive + InterPro."""
    from cafa5stack import DATA as FROZEN_DATA

    acc, rows = target_rows(ctx)
    TARGETS.mkdir(parents=True, exist_ok=True)
    (TARGETS / "rows.txt").write_text("\n".join(acc) + "\n")
    mats: dict[str, dict[str, sp.csr_matrix]] = {}
    for comp in ("mlp", "knn", "blast", "net", "gnn"):
        per = {}
        for asp in ASPECTS:
            p = FROZEN_DATA / "targets" / f"{comp}_{asp}.npz"
            if p.exists():
                per[asp] = sp.load_npz(p).tocsr()
        if per:
            mats[comp] = per
    if not (TARGETS / "interpro_BPO.npz").exists():
        interpro.target()
    mats["interpro"] = {asp: sp.load_npz(TARGETS / f"interpro_{asp}.npz").tocsr() for asp in ASPECTS}
    mats["knn_adapt"] = adaptive_targets(ctx, acc, rows)
    for comp, per in mats.items():
        for asp, m in per.items():
            sp.save_npz(TARGETS / f"{comp}_{asp}.npz", m.tocsr())
    log.info("target components written for %d evaluation proteins", len(acc))
    return mats


def feature_tables_for_targets(ctx, comps: tuple[str, ...], ev, groups, ontos) -> dict:
    from cafa5stack import stack
    from cafa5stack.oof import load_graphs
    from cafa5stack.run import aspect_tables

    acc = (TARGETS / "rows.txt").read_text().split()
    rows = np.array([ctx.row[a] for a in acc])
    comb, _, _ = load_graphs(ctx)
    has_net = np.asarray(comb.getnnz(axis=1)).ravel() > 0
    tf = aspect_tables(ctx, ontos, has_net)
    tables = {}
    for asp in ASPECTS:
        v = len(ctx.terms[asp])
        per = [sp.load_npz(TARGETS / f"{c}_{asp}.npz").tocsr() for c in comps]
        df, keys = stack.candidate_table(per, tf[asp], has_net[rows])
        if ev is not None:
            ev_local = {name: m[rows] for name, m in ev[asp].items()}
            from cafa5stack.extensions.run import add_evidence_features

            df = add_evidence_features(df, ev_local, keys, v)
        if groups is not None:
            from cafa5stack.extensions.run import add_taxon_columns

            df = add_taxon_columns(df, keys, v, groups[rows])
        tables[asp] = (df, keys, len(acc))
    return tables


def fit_and_predict(
    comps: tuple[str, ...],
    extras: tuple[str, ...],
    k: int = 5,
    seed: int = 0,
    max_iter: int = 120,
    with_evidence: bool = True,
    with_taxon: bool = True,
) -> dict:
    """Fit the A/B on OOF, save the final ``plus`` model per aspect, predict the evaluation proteins."""
    from cafa5 import EVAL
    from cafa5stack import metrics
    from cafa5stack.extensions.run import build_feature_tables, fill_labels
    from cafa5stack.oof import load_ctx
    from cafa5stack.stack import make_model

    ctx = load_ctx()
    ontos = metrics.load_ontologies(EVAL / "go-basic.obo", EVAL / "IA_t0.tsv")
    groups = taxon.protein_groups(ctx) if with_taxon else None
    ev = None
    if with_evidence:
        evidence.check_manifest()
        ev = {asp: evidence.load(asp) for asp in ASPECTS}
    if not (TARGETS / "rows.txt").exists():
        build_targets(ctx)
    MODELS.mkdir(parents=True, exist_ok=True)
    variants = {
        "ext_base": (tuple(c for c in comps if c not in extras), None, None),
        "ext_plus": (comps, ev, groups),
        "ext_plus_no_evidence": (comps, None, groups),
        "ext_plus_no_taxon": (comps, ev, None),
    }
    summary = {}
    for name, (c, use_ev, use_groups) in variants.items():
        tables = build_feature_tables(ctx, c, use_ev, use_groups, k)
        fill_labels(ctx, tables, k)
        target_tables = feature_tables_for_targets(ctx, c, use_ev, use_groups, ontos)
        per_asp = {}
        for asp in ASPECTS:
            tr = pd.concat([tables[asp][f][0] for f in range(k)])
            model = make_model(seed, max_iter).fit(tr.drop(columns="y"), tr.y)
            df, keys, n = target_tables[asp]
            p = model.predict_proba(df)[:, 1]
            per_asp[asp] = __import__("cafa5stack.stack", fromlist=["scores_to_sparse"]).scores_to_sparse(
                keys, p, (n, len(ctx.terms[asp]))
            )
        out = REPORTS / name
        out.mkdir(parents=True, exist_ok=True)
        from cafa5stack.stack import write_scores

        write_scores(out / "predictions.tsv", (TARGETS / "rows.txt").read_text().split(), per_asp, ctx.terms, ontos)
        if checks.report(checks.check_predictions(out / "predictions.tsv")):
            raise SystemExit(f"{name}: prediction file failed checks")
        summary[name] = {"components": list(c), "evidence": use_ev is not None, "taxon": use_groups is not None}
        log.info("%s predictions written", name)
    (REPORTS / "variants.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def fuse(variant: str = "ext_plus") -> None:
    """Fuse the extension stacker with the frozen stack_all (if it exists) as a fixed, pre-declared mean."""
    from cafa5stack import REPORTS as FROZEN_REPORTS
    from cafa5stack import metrics
    from cafa5stack.oof import tsv_to_sparse
    from cafa5stack.stack import mean_fusion, write_scores

    ctx_terms = {}
    from cafa5.data import PROCESSED

    for asp in ASPECTS:
        ctx_terms[asp] = pd.read_csv(PROCESSED / f"terms_{asp}.tsv", header=None)[0].tolist()
    acc = (TARGETS / "rows.txt").read_text().split()
    ext = tsv_to_sparse(REPORTS / variant / "predictions.tsv", acc, ctx_terms)
    frozen_path = FROZEN_REPORTS / "stack_all" / "predictions.tsv"
    out = {"extension": ext}
    if frozen_path.exists():
        frozen = tsv_to_sparse(frozen_path, acc, ctx_terms)
        out["extension_fused"] = {asp: mean_fusion([ext[asp], frozen[asp]]) for asp in ASPECTS}
    else:
        log.warning("frozen stack_all not found: only the extension model is written")
    from cafa5 import EVAL

    ontos = metrics.load_ontologies(EVAL / "go-basic.obo", EVAL / "IA_t0.tsv")
    for name, per in out.items():
        d = REPORTS / name
        d.mkdir(parents=True, exist_ok=True)
        write_scores(d / "predictions.tsv", acc, per, ctx_terms, ontos)
        if checks.report(checks.check_predictions(d / "predictions.tsv")):
            raise SystemExit(f"{name}: prediction file failed checks")


def score(threads: int = 16, variants: tuple[str, ...] = ("ext_base", "ext_plus", "ext_plus_no_evidence", "ext_plus_no_taxon", "extension", "extension_fused")) -> None:
    """One look at the final CAFA5 ground truth per variant, logged in reports/cafa5/final_runs.log."""
    from cafa5 import REPORTS as R5
    from cafa5.evaluate import evaluate
    from cafa5.fuse import ranking_score

    rows = []
    for name in variants:
        pred = REPORTS / name / "predictions.tsv"
        if not pred.exists():
            log.warning("%s: no predictions, skipped", name)
            continue
        with open(R5 / "final_runs.log", "a") as f:
            f.write(f"{dt.datetime.now().isoformat(timespec='seconds')}\t{name}\tcafa5stack_ext\n")
        table = evaluate(pred, REPORTS / name / "eval", threads=threads)
        table.to_csv(REPORTS / name / "cells.tsv", sep="\t", index=False)
        rows.append({"model": name, "ranking": ranking_score(table)})
        for st in ("NK", "LK", "PK"):
            for asp in ASPECTS:
                v = table[(table.setting == st) & (table.aspect == asp)].wFmax
                if len(v):
                    rows[-1][f"{st} {asp}"] = float(v.iloc[0])
    res = REPORTS / "extension_results.tsv"
    new = pd.DataFrame(rows)
    if res.exists() and len(new):  # keep the rows of variants scored in earlier runs (zero_shot_<id> is scored on its own)
        old = pd.read_csv(res, sep="\t")
        new = pd.concat([old[~old.model.isin(new.model)], new], ignore_index=True)
    new.to_csv(res, sep="\t", index=False)
    print(pd.DataFrame(rows).round(4).to_string(index=False))


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="stage", required=True)
    t = sub.add_parser("targets")
    t.add_argument("--device", default="cuda")
    f = sub.add_parser("fit")
    f.add_argument("--components", nargs="+", default=["mlp", "knn", "blast", "net", "gnn", "interpro", "knn_adapt"])
    f.add_argument("--extras", nargs="+", default=["interpro", "knn_adapt"])
    f.add_argument("--k", type=int, default=5)
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--max-iter", type=int, default=120)
    f.add_argument("--no-evidence", action="store_true")
    f.add_argument("--no-taxon", action="store_true")
    p = sub.add_parser("predict")
    p.add_argument("--components", nargs="+", default=["mlp", "knn", "blast", "net", "gnn", "interpro", "knn_adapt"])
    p.add_argument("--extras", nargs="+", default=["interpro", "knn_adapt"])
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-iter", type=int, default=120)
    p.add_argument("--no-evidence", action="store_true")
    p.add_argument("--no-taxon", action="store_true")
    fu = sub.add_parser("fuse")
    fu.add_argument("--variant", default="ext_plus")
    sc = sub.add_parser("score")
    sc.add_argument("--threads", type=int, default=16)
    sc.add_argument("--variants", nargs="+", default=["ext_base", "ext_plus", "ext_plus_no_evidence", "ext_plus_no_taxon", "extension", "extension_fused"])
    a = ap.parse_args(argv)
    if a.stage == "targets":
        from cafa5stack.oof import load_ctx

        build_targets(load_ctx())
    elif a.stage == "fit":
        from cafa5stack.extensions.run import run_fit

        out = run_fit(tuple(a.components), tuple(a.extras), a.k, 500, a.seed, a.max_iter, not a.no_evidence, not a.no_taxon)
        print(out.to_string(index=False))
    elif a.stage == "predict":
        fit_and_predict(
            tuple(a.components), tuple(a.extras), a.k, a.seed, a.max_iter,
            not a.no_evidence, not a.no_taxon,
        )
    elif a.stage == "fuse":
        fuse(a.variant)
    else:
        score(a.threads, tuple(a.variants))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
