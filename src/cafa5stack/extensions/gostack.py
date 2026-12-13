"""ProtBoost's missing parts on top of the extension stacker (``ext_plus``), compared on the same out-of-fold proteins.

    python -m cafa5stack.extensions.gostack fit --aspect CCO --smoke                        # first: minutes, writes below smoke/
    python -m cafa5stack.extensions.gostack fit --aspect BPO [--device cuda] [--no-gcn]   # out-of-fold only, no ground truth
    python -m cafa5stack.extensions.gostack predict                                         # prediction files (after fit x 3)
    python -m cafa5stack.extensions.gostack score                                           # one look per variant, logged

Variants (every one uses the components and features of ``ext_plus``: mlp, knn, blast, net, gnn, interpro, knn_adapt, the
GOA 216 evidence features and the taxon groups):

* ``plus``     the extension stacker as it is (gradient boosting per (protein, term) candidate); the reference;
* ``plus_go``  the same with GO-hierarchy features per component: max over the term and its descendants, max over the direct
               parents, max over the direct children (``hierarchy.candidate_features``);
* ``gcn``      ProtBoost's GO-graph stacker (``gcn_stack``) on the frequent terms, ``plus_go`` on the rest;
* ``mean``     the mean of ``plus_go`` and ``gcn``.

Post-processing (ProtBoost): every variant's scores become ``w * max-propagated + (1 - w) * min-propagated`` (``hierarchy.blend``);
``w`` is chosen per variant and aspect on the out-of-fold proteins from ``PP_GRID`` (``w = 1`` = the track's present rule).

Prediction files (``reports/cafa5stack_ext/gostack/<name>/predictions.tsv``):

    go_pp      plus with its post-processing             (what post-processing alone adds)
    go_plus    plus_go with its post-processing          (+ hierarchy features)
    go_gcn     gcn with its post-processing              (+ the GO-graph stacker)
    go_mean    mean with its post-processing
    gostack    per aspect the variant with the highest out-of-fold wFmax (rule fixed before any run)

The paired bootstrap of every variant against ``plus`` (w = 1) on the out-of-fold proteins is in ``internal.tsv`` / ``paired.tsv``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp

from cafa5stack.extensions import ASPECTS, DATA, REPORTS

log = logging.getLogger(__name__)
OUT = DATA / "gostack"
REP = REPORTS / "gostack"
VARIANTS = ("plus", "plus_go", "gcn", "mean")
PP_GRID = (1.0, 0.7, 0.5, 0.3)
FILES = {"go_pp": "plus", "go_plus": "plus_go", "go_gcn": "gcn", "go_mean": "mean"}


# ------------------------------------------------------------------------------------------ feature tables


def tables_for(ctx, asp: str, parts: dict, comp_names, ev_asp, groups, tf, has_net, lv, labels: bool = True) -> dict:
    """{key: (frame, candidate keys, n proteins)} with the ext_plus columns, then ``h_*`` hierarchy columns (and ``y``)."""
    from cafa5stack import stack
    from cafa5stack.extensions import hierarchy
    from cafa5stack.extensions.run import add_evidence_features, add_taxon_columns

    v = len(ctx.terms[asp])
    out = {}
    for key, (acc, comps) in parts.items():
        t0 = time.time()
        rows = np.array([ctx.row[a] for a in acc])
        base, keys = stack.candidate_table(comps, tf, has_net[rows])
        if ev_asp is not None:
            base = add_evidence_features(base, {n: m[rows] for n, m in ev_asp.items()}, keys, v)
        if groups is not None:
            base = add_taxon_columns(base, keys, v, groups[rows])
        h = hierarchy.candidate_features(comps, keys, v, lv, names=list(comp_names))
        h.columns = [f"h_{c}" for c in h.columns]
        df = pd.concat([base.reset_index(drop=True), h], axis=1)
        if labels:
            df["y"] = stack.labels_at(ctx.labels[asp][rows].tocsr(), keys)
        out[key] = (df, keys, len(acc))
        log.info("%s %s: %d candidates, %d columns (%.0fs)", asp, key, len(df), df.shape[1], time.time() - t0)
    return out


def load_parts(k: int, comps, asp: str) -> dict:
    """{fold: (accessions, [component matrices of the aspect])}: ext_plus components from their folders, extra components
    (``diversity``) from ``data_cafa5stack/ext/oof/<name>``."""
    from cafa5stack import OOF as FROZEN_OOF
    from cafa5stack.extensions.run import ALL_COMPONENTS, load_component

    out = {}
    for f in range(k):
        acc = (FROZEN_OOF / f"rows_fold{f}.txt").read_text().split()
        mats = []
        for c in comps:
            if c in ALL_COMPONENTS:
                mats.append(load_component(c, f, asp))
            else:
                p = DATA / "oof" / c / f"fold{f}_{asp}.npz"
                if not p.exists():
                    raise FileNotFoundError(f"{p} missing: run `python -m cafa5stack.extensions.diversity fold ...` first")
                mats.append(sp.load_npz(p).tocsr())
        out[f] = (acc, mats)
    return out


def dirs(tag: str = "", smoke: bool = False):
    sub = "smoke" if smoke else tag
    return (OUT / sub, REP / sub) if sub else (OUT, REP)


# ------------------------------------------------------------------------------------------ evaluation helpers


def fold_counts(ctx, onto, asp: str, acc: list[str], m: sp.csr_matrix):
    """Counts of the out-of-fold proteins ``acc`` (labels = their training annotations), as extensions.run does."""
    from cafa5stack import metrics

    rows = np.array([ctx.row[a] for a in acc])
    coo = ctx.labels[asp][rows].tocoo()
    terms = np.array(ctx.terms[asp])
    pairs = pd.DataFrame({"p": np.array(acc)[coo.row], "t": terms[coo.col]})
    cell = metrics.make_cell(asp, onto, pairs, None)
    pos = {a: i for i, a in enumerate(acc)}
    order = [pos[p] for p in cell.proteins]
    return metrics.counts_from_matrix(cell, metrics.scores_matrix(cell, m[order], ctx.terms[asp]))


def variant_counts(ctx, onto, asp, accs: dict, mats: dict, lv, w: float):
    from cafa5stack.extensions.hierarchy import blend_sparse
    from cafa5stack.run import concat_counts

    return concat_counts([fold_counts(ctx, onto, asp, accs[f], blend_sparse(mats[f], lv, w)) for f in sorted(mats)])


# ------------------------------------------------------------------------------------------ fit (one aspect)


def fit_aspect(asp: str, k: int = 5, seed: int = 0, max_iter: int = 120, boot: int = 500, device: str = "cuda",
               gcn: bool = True, gcn_seeds: int = 1, min_count: int = 10, pp_grid=PP_GRID, gcn_epochs: int = 8,
               smoke: bool = False, extra=(), tag: str = "") -> dict:  # fmt: skip
    """Everything of one aspect on the out-of-fold proteins, the final models and their target scores. ``extra``: components added
    to ext_plus's (``diversity``), written below ``<tag>/``. ``smoke``: two folds, small models, one GCN epoch, below ``smoke/``."""
    out_dir, rep_dir = dirs(tag, smoke)
    if smoke:
        k, max_iter, boot, gcn_epochs, pp_grid = 2, 10, 20, 1, (1.0, 0.5)
    from cafa5 import EVAL
    from cafa5stack import metrics, stack
    from cafa5stack.extensions import evidence, taxon
    from cafa5stack.extensions import TARGETS
    from cafa5stack.extensions.hierarchy import Levels
    from cafa5stack.extensions.run import ALL_COMPONENTS
    from cafa5stack.oof import load_ctx, load_graphs
    from cafa5stack.run import aspect_tables

    t_start = time.time()
    ctx = load_ctx()
    ontos = metrics.load_ontologies(EVAL / "go-basic.obo", EVAL / "IA_t0.tsv")
    onto = ontos[asp]
    assert ctx.terms[asp] == onto.ids, "terms_<aspect>.tsv and the ontology disagree"
    lv = Levels(onto.parents)
    comb, _, _ = load_graphs(ctx)
    has_net = np.asarray(comb.getnnz(axis=1)).ravel() > 0
    tf = aspect_tables(ctx, ontos, has_net)[asp]
    groups = taxon.protein_groups(ctx)
    evidence.check_manifest()
    ev_asp = evidence.load(asp)
    comps = tuple(ALL_COMPONENTS) + tuple(c for c in extra if c not in ALL_COMPONENTS)
    parts = load_parts(k, comps, asp)
    accs = {f: acc for f, (acc, _) in parts.items()}
    v = len(ctx.terms[asp])
    tables = tables_for(ctx, asp, parts, comps, ev_asp, groups, tf, has_net, lv)
    hcols = [c for c in tables[0][0].columns if c.startswith("h_")]
    cols = {"plus": [c for c in tables[0][0].columns if c != "y" and c not in hcols],
            "plus_go": [c for c in tables[0][0].columns if c != "y"]}  # fmt: skip

    # gradient boosting: leave one fold out, then the final model on all folds
    mats: dict[str, dict[int, sp.csr_matrix]] = {name: {} for name in VARIANTS}
    finals = {}
    for name, cs in cols.items():
        for f in range(k):
            tr = pd.concat([tables[g][0] for g in range(k) if g != f])
            model = stack.make_model(seed, max_iter).fit(tr[cs], tr.y)
            del tr
            df, keys, n = tables[f]
            mats[name][f] = stack.scores_to_sparse(keys, model.predict_proba(df[cs])[:, 1], (n, v))
        tr = pd.concat([t[0] for t in tables.values()])
        finals[name] = stack.make_model(seed, max_iter).fit(tr[cs], tr.y)
        del tr
        log.info("%s %s: out-of-fold and final model done (%.0f min)", asp, name, (time.time() - t_start) / 60)

    # targets (the evaluation proteins), with the same tables
    t_acc = (TARGETS / "rows.txt").read_text().split()
    t_comps = [sp.load_npz(TARGETS / f"{c}_{asp}.npz").tocsr() for c in comps]
    t_tab = tables_for(ctx, asp, {"targets": (t_acc, t_comps)}, comps, ev_asp, groups, tf, has_net, lv, labels=False)["targets"]
    targets = {name: stack.scores_to_sparse(t_tab[1], finals[name].predict_proba(t_tab[0][cs])[:, 1], (t_tab[2], v))
               for name, cs in cols.items()}  # fmt: skip
    del tables, t_tab

    # the GO-graph stacker
    run_gcn = gcn
    if run_gcn:
        try:
            import torch  # noqa: F401
        except ImportError:
            log.warning("torch is not installed: the GO-graph stacker is skipped")
            run_gcn = False
    nodes_info = {}
    if run_gcn:
        from cafa5stack.extensions import gcn_stack as gs

        train_rows = np.flatnonzero(ctx.proteins.is_train.to_numpy())
        counts = np.asarray(ctx.labels[asp][train_rows].sum(axis=0)).ravel()
        ns = gs.NodeSet(onto.parents, onto.closure, counts, min_count)
        static = tf[ns.nodes].astype(np.float32)
        static = (static - static.mean(axis=0)) / (static.std(axis=0) + 1e-6)
        nodes_info = {"nodes": int(ns.v), "terms": int(v), "min_count": min_count}
        log.info("%s GO-graph stacker: %d node terms of %d", asp, ns.v, v)
        ev_names = [*gs.EV_FEATURES, "ev_count"]
        data = {}
        for f, (acc, per) in parts.items():
            rows = np.array([ctx.row[a] for a in acc])
            data[f] = gs.stack_data(per, {n: ev_asp[n][rows] for n in ev_names}, ctx.labels[asp][rows], ns.nodes)
        for f in range(k):
            train = gs.vstack([data[g] for g in range(k) if g != f])
            models, g, st = [], None, None
            for s in range(gcn_seeds):
                m, g, st, _ = gs.fit(train, static, ns, device, seed=seed + s, max_epochs=gcn_epochs)
                models.append(m)
            mats["gcn"][f] = gs.to_full(gs.predict(models, data[f], g, st, device), ns.nodes, mats["plus_go"][f])
            log.info("%s GO-graph stacker fold %d done (%.0f min)", asp, f, (time.time() - t_start) / 60)
        train = gs.vstack(list(data.values()))
        models = []
        for s in range(gcn_seeds):
            m, g, st, _ = gs.fit(train, static, ns, device, seed=seed + s, max_epochs=gcn_epochs)
            models.append(m)
        t_rows = np.array([ctx.row[a] for a in t_acc])
        t_data = gs.stack_data(t_comps, {n: ev_asp[n][t_rows] for n in ev_names}, None, ns.nodes)
        targets["gcn"] = gs.to_full(gs.predict(models, t_data, g, st, device), ns.nodes, targets["plus_go"])
        for f in range(k):
            mats["mean"][f] = ((mats["plus_go"][f] + mats["gcn"][f]) * 0.5).tocsr()
        targets["mean"] = ((targets["plus_go"] + targets["gcn"]) * 0.5).tocsr()
    variants = [n for n in VARIANTS if mats[n]]

    # post-processing weight per variant, the comparison with plus (w = 1), the selection
    rows_out, paired_out, best_w, counts_at = [], [], {}, {}
    ref = variant_counts(ctx, onto, asp, accs, mats["plus"], lv, 1.0)
    w_boot = metrics.bootstrap_weights(len(ref.proteins), boot, seed)
    for name in variants:
        best = (-1.0, None, None)  # (wFmax, w, counts): only the best counts are kept (each is proteins x 999 x 3)
        for w in pp_grid:
            cn = ref if (name == "plus" and w == 1.0) else variant_counts(ctx, onto, asp, accs, mats[name], lv, w)
            wf = metrics.wfmax(cn)
            rows_out.append({"aspect": asp, "variant": name, "w": w, "wFmax": wf})
            if wf > best[0]:
                best = (wf, w, cn)
        wf, bw, cn = best
        best_w[name] = float(bw)
        counts_at[name] = cn
        lo, hi = metrics.interval(metrics.bootstrap(cn, w_boot))
        rows_out.append({"aspect": asp, "variant": f"{name} (best w)", "w": bw, "wFmax": wf, "lo": lo, "hi": hi})
        paired_out.append({"aspect": asp, "variant": name, "w": bw, "minus": "plus (w=1)", **metrics.paired(cn, ref, w_boot)})
    selected = max(variants, key=lambda n: metrics.wfmax(counts_at[n]))
    log.info("%s: selected %s (w = %.1f); out-of-fold wFmax %s", asp, selected, best_w[selected],
             {n: round(metrics.wfmax(counts_at[n]), 4) for n in variants})  # fmt: skip

    # save
    for name in variants:
        d = out_dir / "oof" / name
        d.mkdir(parents=True, exist_ok=True)
        for f, m in mats[name].items():
            sp.save_npz(d / f"fold{f}_{asp}.npz", m.tocsr())
        (out_dir / "targets").mkdir(parents=True, exist_ok=True)
        sp.save_npz(out_dir / "targets" / f"{name}_{asp}.npz", targets[name].tocsr())
    rep_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows_out).to_csv(rep_dir / f"internal_{asp}.tsv", sep="\t", index=False)
    pd.DataFrame(paired_out).to_csv(rep_dir / f"paired_{asp}.tsv", sep="\t", index=False)
    choice = {"aspect": asp, "best_w": best_w, "selected": selected, "variants": variants, "gcn": nodes_info,
              "components": list(comps), "minutes": round((time.time() - t_start) / 60, 1)}  # fmt: skip
    (rep_dir / f"choice_{asp}.json").write_text(json.dumps(choice, indent=1) + "\n")
    return choice


# ------------------------------------------------------------------------------------------ predict and score


def predict_all(tag: str = "") -> list[str]:
    from cafa5 import EVAL
    from cafa5stack import metrics, stack
    from cafa5stack.extensions import TARGETS, checks
    from cafa5stack.extensions.hierarchy import Levels, blend_sparse
    from cafa5stack.oof import load_ctx

    out_dir, rep_dir = dirs(tag)
    ctx = load_ctx()
    ontos = metrics.load_ontologies(EVAL / "go-basic.obo", EVAL / "IA_t0.tsv")
    acc = (TARGETS / "rows.txt").read_text().split()
    choice = {}
    for asp in ASPECTS:
        p = rep_dir / f"choice_{asp}.json"
        if not p.exists():
            raise SystemExit(f"{p} missing: run `gostack fit --aspect {asp}` first")
        choice[asp] = json.loads(p.read_text())
    files = {**FILES, "gostack": None}
    levels = {asp: Levels(ontos[asp].parents) for asp in ASPECTS}
    written = []
    for out_name, variant in files.items():
        per = {}
        for asp in ASPECTS:
            v = variant or choice[asp]["selected"]
            if v not in choice[asp]["variants"]:
                break
            m = sp.load_npz(out_dir / "targets" / f"{v}_{asp}.npz").tocsr()
            per[asp] = blend_sparse(m, levels[asp], choice[asp]["best_w"][v])
        if len(per) < len(ASPECTS):
            log.info("%s skipped: variant not fitted for every aspect", out_name)
            continue
        d = rep_dir / out_name
        d.mkdir(parents=True, exist_ok=True)
        stack.write_scores(d / "predictions.tsv", acc, per, ctx.terms, ontos)
        if checks.report(checks.check_predictions(d / "predictions.tsv")):
            raise SystemExit(f"{out_name}: prediction file failed checks")
        written.append(out_name)
        log.info("%s written", out_name)
    sel = {asp: (choice[asp]["selected"], choice[asp]["best_w"][choice[asp]["selected"]]) for asp in ASPECTS}
    (rep_dir / "gostack_selection.json").write_text(json.dumps(sel, indent=1) + "\n")
    return written


def score_all(threads: int = 16, tag: str = "") -> pd.DataFrame:
    """One look at the final CAFA5 ground truth per prediction file, logged in reports/cafa5/final_runs.log."""
    from cafa5 import REPORTS as R5
    from cafa5.evaluate import evaluate
    from cafa5.fuse import ranking_score

    _, rep_dir = dirs(tag)
    rows = []

    def row_of(label, table):
        r = {"model": label, "ranking (NK+LK)": ranking_score(table)}
        for st in ("NK", "LK", "PK"):
            for asp in ASPECTS:
                x = table[(table.setting == st) & (table.aspect == asp)].wFmax
                if len(x):
                    r[f"{st} {asp}"] = float(x.iloc[0])
        return r

    for ref in ("ext_plus", "extension_fused"):  # the existing extension results, already scored
        c = REPORTS / ref / "cells.tsv"
        if c.exists():
            rows.append(row_of(f"[existing] {ref}", pd.read_csv(c, sep="\t")))
    if tag:  # the base run's files, already scored
        for name in [*FILES, "gostack"]:
            c = REP / name / "cells.tsv"
            if c.exists():
                rows.append(row_of(f"[base] {name}", pd.read_csv(c, sep="\t")))
    for name in [*FILES, "gostack"]:
        pred = rep_dir / name / "predictions.tsv"
        if not pred.exists():
            continue
        with open(R5 / "final_runs.log", "a") as f:
            f.write(f"{dt.datetime.now().isoformat(timespec='seconds')}\tgostack{('_' + tag) if tag else ''}/{name}\tcafa5stack_ext\n")
        table = evaluate(pred, rep_dir / name / "eval", threads=threads)
        table.to_csv(rep_dir / name / "cells.tsv", sep="\t", index=False)
        rows.append(row_of(f"{tag + ' ' if tag else ''}{name}", table))
    out = pd.DataFrame(rows)
    out.to_csv(rep_dir / "results.tsv", sep="\t", index=False)
    md = ["# ProtBoost's missing parts on the extension stacker", "",
          "wFmax on the CAFA5 ground truth (scored once per file); ranking = mean of the NK and LK cells over BPO / MFO / CCO.",
          "Out-of-fold comparisons with paired bootstrap: internal_<aspect>.tsv, paired_<aspect>.tsv; choices: choice_<aspect>.json.", "",
          out.round(4).to_string(index=False), ""]  # fmt: skip
    (rep_dir / "RESULTS.md").write_text("\n".join(md))
    print("\n".join(md))
    return out


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--aspect", required=True, choices=list(ASPECTS))
    f.add_argument("--k", type=int, default=5)
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--max-iter", type=int, default=120)
    f.add_argument("--boot", type=int, default=500)
    f.add_argument("--device", default="cuda")
    f.add_argument("--no-gcn", action="store_true", help="gradient-boosting variants and post-processing only (CPU)")
    f.add_argument("--gcn-seeds", type=int, default=1)
    f.add_argument("--min-count", type=int, default=10, help="node terms of the GO-graph stacker: >= this many training proteins")
    f.add_argument("--gcn-epochs", type=int, default=8)
    f.add_argument("--smoke", action="store_true", help="2 folds, small models, 1 GCN epoch; writes below smoke/ only")
    f.add_argument("--extra-components", nargs="*", default=[], help="diversity components, e.g. mlp_cat (needs --tag)")
    pr = sub.add_parser("predict")
    s = sub.add_parser("score")
    s.add_argument("--threads", type=int, default=16)
    for p in (f, pr, s):
        p.add_argument("--tag", default="", help="a separate run, written below <tag>/ (e.g. div for --extra-components)")
    a = ap.parse_args(argv)
    if a.stage == "fit":
        if a.extra_components and not a.tag:
            raise SystemExit("--extra-components changes the reference: give the run its own --tag (e.g. div)")
        print(json.dumps(fit_aspect(a.aspect, a.k, a.seed, a.max_iter, a.boot, a.device, not a.no_gcn, a.gcn_seeds, a.min_count,
                                    gcn_epochs=a.gcn_epochs, smoke=a.smoke, extra=tuple(a.extra_components), tag=a.tag),
                         indent=1))  # fmt: skip
    elif a.stage == "predict":
        print(predict_all(a.tag))
    else:
        score_all(a.threads, a.tag)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
