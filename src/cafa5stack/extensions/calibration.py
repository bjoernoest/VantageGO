"""Per-taxon and per-aspect calibration experiment (BPO first), as a standalone A/B.

The question: does a stacker that knows the protein's broad lineage beat one that only knows ``has_net`` and the
term features? Both models use exactly the same candidate terms, components, and OOF folds.

* ``base``: candidate scores/relative scores, support, rank, term frequency, IA, depth, has_net;
* ``taxon``: ``base`` + broad lineage one-hot columns from ``extensions.taxon`` (Bacteria / Archaea / Fungi /
  Metazoa / Viridiplantae / other Eukaryota / viruses / unknown), derived from NCBI ``nodes.dmp``.

For each aspect and each held-out fold, the model is trained on the other folds and scored with the internal
per-protein wFmax metric. The output is a paired A/B table plus per-taxon-group wFmax, written only to
``reports/cafa5stack_ext/taxon_calibration.tsv``. No final CAFA5 ground truth is read.

    python -m cafa5stack.extensions.calibration --components mlp,knn,blast,net,gnn
"""

from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd
import scipy.sparse as sp

from cafa5stack.extensions import ASPECTS, PRIMARY_ASPECT, REPORTS, taxon

log = logging.getLogger(__name__)


def build_tables(ctx, tf: np.ndarray, oof: dict, asp: str, groups: np.ndarray, has_net: np.ndarray, k: int):
    """Candidate tables for base and taxon variants, identical except for the lineage columns."""
    from cafa5stack import stack

    tables = {}
    for f in range(k):
        acc, per = oof[f]
        rows = np.array([ctx.row[a] for a in acc])
        base, keys = stack.candidate_table(per, tf, has_net[rows])
        y = stack.labels_at(ctx.labels[asp][rows].tocsr(), keys)
        base["y"] = y
        tax = taxon.add_taxon_features(base.drop(columns="y").copy(), keys // len(ctx.terms[asp]), groups[rows])
        tax["y"] = y
        tables[f] = (base, tax, keys, len(acc))
    return tables


def cross_validate(ctx, onto, asp, oof, tf, groups, has_net, k=5, boot=300, seed=0, max_iter=120):
    """Leave-one-fold-out A/B of base vs taxon-aware features; returns rows and the Counts for pairing."""
    from cafa5stack import metrics, stack
    from cafa5stack.run import concat_counts

    v = len(ctx.terms[asp])
    tables = build_tables(ctx, tf, oof, asp, groups, has_net, k)
    counts: dict[str, list[metrics.Counts]] = {"base": [], "taxon": []}
    for f in range(k):
        acc = oof[f][0]
        rows = np.array([ctx.row[a] for a in acc])
        coo = ctx.labels[asp][rows].tocoo()
        terms = np.array(ctx.terms[asp])
        pairs = pd.DataFrame({"p": np.array(acc)[coo.row], "t": terms[coo.col]})
        cell = metrics.make_cell(asp, onto, pairs, None)
        pos = {a: i for i, a in enumerate(acc)}
        order = [pos[p] for p in cell.proteins]
        for name, col in (("base", 0), ("taxon", 1)):
            tr = pd.concat([tables[g][col] for g in range(k) if g != f])
            model = stack.make_model(seed, max_iter).fit(tr.drop(columns="y"), tr.y)
            df, keys, n = tables[f][col], tables[f][2], tables[f][3]
            p = model.predict_proba(df.drop(columns="y"))[:, 1]
            m = stack.scores_to_sparse(keys, p, (n, v))
            counts[name].append(
                metrics.counts_from_matrix(cell, metrics.scores_matrix(cell, m[order], ctx.terms[asp]))
            )
        log.info("calibration %s fold %d done", asp, f)
    cn = {name: concat_counts(parts) for name, parts in counts.items()}
    w = metrics.bootstrap_weights(len(next(iter(cn.values())).proteins), boot, seed)
    rows_out = []
    for name, c in cn.items():
        lo, hi = metrics.interval(metrics.bootstrap(c, w))
        rows_out.append({"aspect": asp, "model": name, "wFmax": metrics.wfmax(c), "lo": lo, "hi": hi,
                         "proteins": len(c.proteins)})
    rows_out.append({"aspect": asp, "model": "taxon_minus_base", **metrics.paired(cn["taxon"], cn["base"], w)})
    acc_all = [a for f in range(k) for a in oof[f][0]]
    rows_all = np.array([ctx.row[a] for a in acc_all])
    group_of_protein = dict(zip(acc_all, groups[rows_all], strict=True))
    for name, c in cn.items():
        for g, gname in enumerate(taxon.GROUP_NAMES):
            keep = np.array([group_of_protein.get(p, 0) == g for p in c.proteins])
            if keep.sum() >= 20:
                sub = metrics.Counts(
                    [p for p, k in zip(c.proteins, keep, strict=True) if k],
                    c.prec[keep], c.has[keep], c.rec[keep], c.valid[keep],
                )
                rows_out.append(
                    {"aspect": asp, "model": name, "group": gname, "n": int(keep.sum()),
                     "wFmax": metrics.wfmax(sub)}
                )
    return rows_out, cn, w


def run(comps, k=5, boot=300, seed=0, max_iter=120) -> pd.DataFrame:
    from cafa5 import EVAL
    from cafa5stack import metrics
    from cafa5stack.oof import load_ctx
    from cafa5stack.run import aspect_tables, load_oof

    ctx = load_ctx()
    ontos_all = metrics.load_ontologies(EVAL / "go-basic.obo", EVAL / "IA_t0.tsv")
    comb, _, _ = __import__("cafa5stack.oof", fromlist=["load_graphs"]).load_graphs(ctx)
    has_net = np.asarray(comb.getnnz(axis=1)).ravel() > 0
    tf = aspect_tables(ctx, ontos_all, has_net)
    groups = taxon.protein_groups(ctx)
    oof = load_oof(k, comps)
    rows = []
    for asp in ASPECTS:
        r, _, _ = cross_validate(ctx, ontos_all[asp], asp, oof, tf[asp], groups, has_net, k, boot, seed, max_iter)
        rows += r
    out = pd.DataFrame(rows)
    REPORTS.mkdir(parents=True, exist_ok=True)
    out.to_csv(REPORTS / "taxon_calibration.tsv", sep="\t", index=False)
    return out


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--components", nargs="+", default=["mlp", "knn", "blast", "net", "gnn"])
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--boot", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-iter", type=int, default=120)
    a = ap.parse_args(argv)
    out = run(tuple(a.components), a.k, a.boot, a.seed, a.max_iter)
    print(out.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
