"""The separate extension stacker: extra components, annotation features, taxon groups, and one OOF report.

This pipeline never edits ``cafa5stack`` results. It reads the frozen OOF component matrices, adds the extension
components/features, and writes under ``data_cafa5stack/ext`` and ``reports/cafa5stack_ext``.

    # 1) prepare the OOF extension components
    python -m cafa5stack.extensions.adaptive --fold 0       # then 1..4
    python -m cafa5stack.extensions.adaptive --select-all
    python -m cafa5stack.extensions.interpro --fold 0       # then 1..4 (GPU)
    python -m cafa5stack.extensions.evidence download
    python -m cafa5stack.extensions.evidence build
    # 2) the A/B fit and report
    python -m cafa5stack.extensions.run fit --components mlp,knn,blast,net,gnn,interpro,knn_adapt

The ``fit`` stage compares, on the same held-out folds:

* ``base``: the supplied base components with the frozen stacker's features;
* ``plus``: base + InterPro / adaptive kNN, with annotation and taxon features;
* ``plus_no_evidence`` and ``plus_no_taxon``: ablations that isolate each new block.

The paired differences are reported per aspect. ``plus - plus_no_evidence`` is the GOA-annotation effect;
``plus - plus_no_taxon`` is the per-taxon calibration effect. No final CAFA5 ground truth is read.
"""

from __future__ import annotations

import argparse
import json
import logging

import numpy as np
import pandas as pd
import scipy.sparse as sp

from cafa5stack.extensions import ASPECTS, DATA, PRIMARY_ASPECT, REPORTS
from cafa5stack.extensions import evidence, taxon

log = logging.getLogger(__name__)
BASE_COMPONENTS = ("mlp", "knn", "blast", "net", "gnn")
EXTRA_COMPONENTS = ("interpro", "knn_adapt")
ALL_COMPONENTS = BASE_COMPONENTS + EXTRA_COMPONENTS


def load_component(comp: str, f: int, asp: str) -> sp.csr_matrix:
    """One OOF component of fold ``f`` (extension components live in the extension data folder)."""
    if comp in EXTRA_COMPONENTS:
        p = DATA / "oof" / comp / f"fold{f}_{asp}.npz"
    else:
        from cafa5stack import OOF as FROZEN_OOF

        p = FROZEN_OOF / comp / f"fold{f}_{asp}.npz"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: build the {comp} OOF component first")
    return sp.load_npz(p).tocsr()


def load_ext_oof(k: int, comps: tuple[str, ...]) -> dict:
    from cafa5stack import OOF as FROZEN_OOF

    out = {}
    for f in range(k):
        acc = (FROZEN_OOF / f"rows_fold{f}.txt").read_text().split()
        out[f] = (acc, {asp: [load_component(c, f, asp) for c in comps] for asp in ASPECTS})
    return out


def add_evidence_features(
    df: pd.DataFrame,
    ev: dict[str, sp.csr_matrix],
    keys: np.ndarray,
    v: int,
) -> pd.DataFrame:
    """Append the GOA evidence features at the candidate keys (all names in ``evidence.FEATURE_NAMES``)."""
    from cafa5stack.stack import value_at

    for name in evidence.FEATURE_NAMES:
        df[f"ann_{name}"] = value_at(ev[name], keys, v)
    return df


def add_taxon_columns(df: pd.DataFrame, keys: np.ndarray, v: int, groups: np.ndarray) -> pd.DataFrame:
    return taxon.add_taxon_features(df, keys // v, groups)


def build_feature_tables(
    ctx,
    comps: tuple[str, ...],
    ev: dict[str, sp.csr_matrix] | None,
    groups: np.ndarray | None,
    k: int,
) -> dict[str, dict[int, tuple[pd.DataFrame, np.ndarray, int]]]:
    """Per-aspect candidate tables for one variant.

    ``comps`` is the full component list, so the candidate union and the engineered component features are
    identical across variants that use the same components.
    """
    from cafa5 import EVAL
    from cafa5stack import metrics, stack
    from cafa5stack.oof import load_graphs
    from cafa5stack.run import aspect_tables

    ontos = metrics.load_ontologies(EVAL / "go-basic.obo", EVAL / "IA_t0.tsv")
    comb, _, _ = load_graphs(ctx)
    has_net = np.asarray(comb.getnnz(axis=1)).ravel() > 0
    tf = aspect_tables(ctx, ontos, has_net)
    oof = load_ext_oof(k, comps)
    tables: dict[str, dict[int, tuple[pd.DataFrame, np.ndarray, int]]] = {a: {} for a in ASPECTS}
    for f, (acc, per) in oof.items():
        rows = np.array([ctx.row[a] for a in acc])
        for asp in ASPECTS:
            v = len(ctx.terms[asp])
            base, keys = stack.candidate_table(per[asp], tf[asp], has_net[rows])
            if ev is not None:
                # candidate keys are local to the fold's proteins: slice the evidence matrices to the same rows
                ev_local = {name: m[rows] for name, m in ev[asp].items()}
                base = add_evidence_features(base, ev_local, keys, v)
            if groups is not None:
                base = add_taxon_columns(base, keys, v, groups[rows])
            tables[asp][f] = (base, keys, len(acc))
    return tables


def fill_labels(ctx, tables: dict, k: int) -> None:
    """Attach the candidate labels in place (the OOF labels, never the final ground truth)."""
    from cafa5stack import OOF as FROZEN_OOF
    from cafa5stack.stack import labels_at

    for f in range(k):
        acc = (FROZEN_OOF / f"rows_fold{f}.txt").read_text().split()
        rows = np.array([ctx.row[a] for a in acc])
        for asp in ASPECTS:
            df, keys, _ = tables[asp][f]
            df["y"] = labels_at(ctx.labels[asp][rows].tocsr(), keys)


def cross_validate_variant(
    ctx,
    asp: str,
    tables: dict,
    ontos: dict,
    k: int,
    boot: int,
    seed: int,
    max_iter: int,
    save_dir=None,
) -> tuple[list[dict], dict]:
    """Leave-one-fold-out stacker; ``save_dir`` also writes the held-out stacker scores (``fold<f>_<asp>.npz``, rows in
    ``rows_fold<f>.txt`` order, not propagated) for the zero-shot hybrid."""
    from cafa5stack import metrics, stack
    from cafa5stack.run import concat_counts

    v = len(ctx.terms[asp])
    counts = []
    for f in range(k):
        acc = (DATA.parent / "oof" / f"rows_fold{f}.txt").read_text().split()
        rows = np.array([ctx.row[a] for a in acc])
        coo = ctx.labels[asp][rows].tocoo()
        terms = np.array(ctx.terms[asp])
        pairs = pd.DataFrame({"p": np.array(acc)[coo.row], "t": terms[coo.col]})
        cell = metrics.make_cell(asp, ontos[asp], pairs, None)
        pos = {a: i for i, a in enumerate(acc)}
        order = [pos[p] for p in cell.proteins]
        tr = pd.concat([tables[g][0] for g in range(k) if g != f])
        model = stack.make_model(seed, max_iter).fit(tr.drop(columns="y"), tr.y)
        df, keys, n = tables[f]
        p = model.predict_proba(df.drop(columns="y"))[:, 1]
        m = stack.scores_to_sparse(keys, p, (n, v))
        if save_dir is not None:
            save_dir.mkdir(parents=True, exist_ok=True)
            sp.save_npz(save_dir / f"fold{f}_{asp}.npz", m.tocsr())
        counts.append(metrics.counts_from_matrix(cell, metrics.scores_matrix(cell, m[order], ctx.terms[asp])))
    cn = concat_counts(counts)
    w = metrics.bootstrap_weights(len(cn.proteins), boot, seed)
    lo, hi = metrics.interval(metrics.bootstrap(cn, w))
    rows_out = [
        {"aspect": asp, "model": "stack", "wFmax": metrics.wfmax(cn), "lo": lo, "hi": hi,
         "proteins": len(cn.proteins)}
    ]
    return rows_out, {"counts": cn, "weights": w}


def run_fit(
    comps: tuple[str, ...],
    extras: tuple[str, ...],
    k: int = 5,
    boot: int = 500,
    seed: int = 0,
    max_iter: int = 120,
    with_evidence: bool = True,
    with_taxon: bool = True,
    save_oof: bool = False,
    only: tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """Run the pre-registered A/B/ablations on OOF data and write ``reports/cafa5stack_ext``.

    ``save_oof`` writes each variant's held-out stacker scores to ``data_cafa5stack/ext/oof/stack_<variant>/``.
    ``only`` restricts the run to the named variants; the A/B report files are then NOT rewritten (a partial run must
    not replace the pre-registered comparison)."""
    from cafa5 import EVAL
    from cafa5stack import metrics
    from cafa5stack.oof import load_ctx

    ctx = load_ctx()
    ontos = metrics.load_ontologies(EVAL / "go-basic.obo", EVAL / "IA_t0.tsv")
    groups = taxon.protein_groups(ctx) if with_taxon else None
    ev = None
    if with_evidence:
        evidence.check_manifest()
        ev = {asp: evidence.load(asp) for asp in ASPECTS}
    base_comps = tuple(c for c in comps if c not in extras)
    variants = {
        "base": (base_comps, None, None),
        "plus": (comps, ev, groups),
        "plus_no_evidence": (comps, None, groups),
        "plus_no_taxon": (comps, ev, None),
    }
    if only:
        unknown = set(only) - set(variants)
        if unknown:
            raise SystemExit(f"unknown variants {sorted(unknown)}; choose from {list(variants)}")
        variants = {n: v for n, v in variants.items() if n in only}
    rows: list[dict] = []
    details: dict[str, dict] = {}
    for name, (c, use_ev, use_groups) in variants.items():
        tables = build_feature_tables(ctx, c, use_ev, use_groups, k)
        fill_labels(ctx, tables, k)
        for asp in ASPECTS:
            save_dir = DATA / "oof" / f"stack_{name}" if save_oof else None
            r, det = cross_validate_variant(ctx, asp, tables[asp], ontos, k, boot, seed, max_iter, save_dir)
            for row in r:
                row["model"] = name
            rows += r
            details[f"{name}:{asp}"] = det
        log.info("variant %s done", name)
    out = pd.DataFrame(rows)
    if only:
        log.info("partial run (%s): A/B report files left unchanged", ",".join(variants))
        return out
    REPORTS.mkdir(parents=True, exist_ok=True)
    out.to_csv(REPORTS / "extension_internal.tsv", sep="\t", index=False)
    paired = []
    for a, b, label in (
        ("plus", "base", "plus_minus_base"),
        ("plus", "plus_no_evidence", "evidence_effect"),
        ("plus", "plus_no_taxon", "taxon_effect"),
    ):
        for asp in ASPECTS:
            da, db = details[f"{a}:{asp}"], details[f"{b}:{asp}"]
            paired.append({"contrast": label, "aspect": asp, **metrics.paired(da["counts"], db["counts"], da["weights"])})
    pd.DataFrame(paired).to_csv(REPORTS / "extension_paired.tsv", sep="\t", index=False)
    summary = {f"{row.model}:{row.aspect}": float(row.wFmax) for row in out.itertuples()}
    (REPORTS / "extension_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return out


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="stage", required=True)
    fit = sub.add_parser("fit")
    fit.add_argument("--components", nargs="+", default=list(ALL_COMPONENTS))
    fit.add_argument("--extras", nargs="+", default=list(EXTRA_COMPONENTS))
    fit.add_argument("--k", type=int, default=5)
    fit.add_argument("--boot", type=int, default=500)
    fit.add_argument("--seed", type=int, default=0)
    fit.add_argument("--max-iter", type=int, default=120)
    fit.add_argument("--no-evidence", action="store_true")
    fit.add_argument("--no-taxon", action="store_true")
    fit.add_argument("--save-oof", action="store_true", help="also write held-out stacker scores (zero-shot hybrid)")
    fit.add_argument("--only", nargs="+", default=None, help="run only these variants; reports are not rewritten")
    a = ap.parse_args(argv)
    if a.stage == "fit":
        out = run_fit(
            tuple(a.components), tuple(a.extras), a.k, a.boot, a.seed, a.max_iter,
            not a.no_evidence, not a.no_taxon, a.save_oof, tuple(a.only) if a.only else None,
        )
        print(out.to_string(index=False))
        if a.only:
            return 0
        print("\nPaired contrasts:")
        print((REPORTS / "extension_paired.tsv").read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
