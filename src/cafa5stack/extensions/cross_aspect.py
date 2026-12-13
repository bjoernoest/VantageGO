"""Cross-aspect evidence for biological process: the protein's molecular-function and cellular-component profile as
features of the BP stacker, tested out of fold against the same stacker without them, and scored once on CAFA5 only if it
passes the rule below.

    python -m cafa5stack.extensions.cross_aspect features --fold F    # one fold: association maps and features (CPU)
    python -m cafa5stack.extensions.cross_aspect features --targets   # the evaluation proteins (CPU)
    python -m cafa5stack.extensions.cross_aspect fit                  # BP stacker A/B on the same folds -> decision.json
    python -m cafa5stack.extensions.cross_aspect final                # evaluation-protein predictions, no ground truth
    python -m cafa5stack.extensions.cross_aspect score                # ONE logged look per qualifying variant, + base

**Why.** Every stacker so far is fitted per sub-ontology: a BP candidate sees the members' BP scores and nothing about the
protein's MF or CC terms. A protein's molecular function and location constrain its processes (kinase activity ->
phosphorylation, ribosome -> translation), and for a limited-knowledge (LK) protein the MF/CC terms known at t0 are real
information that no member uses (the GNN and the controlled heterogeneous graph hide every test protein's own annotations).

**Association map.** Per fold, from the training proteins of the other folds that are annotated in both sub-ontologies:
``A_s[m, t] = P(BP term t | source term m)`` for each source sub-ontology s in {MFO, CCO}, from propagated labels. Entries with
fewer than ``MIN_CO`` co-annotated proteins and source terms with fewer than ``MIN_COUNT`` proteins are dropped. For the
evaluation proteins the map comes from all training proteins.

**Source profile** ``p_s(i)`` (scores in [0, 1] over the source terms), one per variant:

* ``xpred``: the mean of the five frozen members' scores for sub-ontology s (out of fold for the stacker's rows, the
  evaluation-protein predictions for the targets). Every protein has one, NK and LK alike.
* ``xknown``: the protein's propagated t0 annotations in s when it has any, xpred's profile otherwise.

**Features** of a BP candidate (i, t), per source s (``xmf_*``, ``xcc_*``): the protein's ``TOPK`` source terms with the largest
``p * ia`` (information accretion, so that generic terms count little); ``mean`` = sum_j w_j A_s[m_j, t] with w the normalised
``p * ia``; ``max`` = max_j p_j A_s[m_j, t]; ``lift`` = (mean + EPS) / (P(t) + EPS), with P(t) the term's frequency among the
BP-annotated training proteins; ``has`` = 1 if the protein has a source profile; for ``xknown`` also ``known`` = 1 if the profile
is the protein's annotations.

**Variants** on the stacker's folds and candidates: ``base`` (mlp, knn, blast, net, gnn: the frozen stacker's members and
features), ``xpred`` and ``xknown`` (base + the features above). Only the BP stacker changes; the MF and CC predictions of
every variant are base's.

**Decision rule (fixed before any run).** A variant qualifies for the CAFA5 scoring if its out-of-fold BPO wFmax is higher
than base's with a paired bootstrap probability of not being better below 0.05. Every qualifying variant is scored once,
together with base refitted by the same code (at most three logged looks). If none qualifies, ``score`` refuses;
``--force --variant`` overrides and says so in ``reports/cafa5/final_runs.log``.

**Reading rule for the paper (fixed now).** The out-of-fold gain can be inflated: a training protein's MF and BP annotations
often come from the same papers, which an LK protein's later BP annotations do not (the extended stacker's out-of-fold gain
of about 0.03 became a loss on CAFA5). A variant is read as helping only if, on CAFA5, its LK BPO wFmax is above base's with
a paired bootstrap interval above 0 (``paper_data.py``) and its ranking score is not lower by more than the run-to-run spread
(0.002). ``paired_by_group.tsv`` splits the out-of-fold contrast by whether the protein has MF or CC annotations. For the
targets, an LK protein's predicted MF/CC come from members trained on those very annotations, so xpred's profile is sharper
for LK targets than for the out-of-fold rows; this shift is part of the design, not a leak (the annotations are t0 knowledge).

Outputs: ``data_cafa5stack/ext/cross_aspect/`` (features), ``reports/cafa5stack_ext/cross_aspect/`` (assoc.tsv, internal.tsv,
paired.tsv, paired_by_group.tsv, decision.json) and ``reports/cafa5stack_ext/xasp_<variant>/`` (predictions.tsv, cells.tsv).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging

import numpy as np
import pandas as pd
import scipy.sparse as sp

from cafa5stack.extensions import ASPECTS, DATA, REPORTS

log = logging.getLogger(__name__)
FEAT = DATA / "cross_aspect"
OUT = REPORTS / "cross_aspect"
TARGET = "BPO"
SOURCES = ("MFO", "CCO")
PREFIX = {"MFO": "xmf", "CCO": "xcc"}
BASE_COMPONENTS = ("mlp", "knn", "blast", "net", "gnn")
VARIANTS = ("base", "xpred", "xknown")
TOPK = 20
MIN_CO = 3
MIN_COUNT = 5
EPS = 1e-4
CHUNK = 512
RULE_P = 0.05


# ---------------------------------------------------------------------------------------------------- pure parts
def association(y_src: sp.spmatrix, y_bp: sp.spmatrix, min_co: int = MIN_CO, min_count: int = MIN_COUNT) -> sp.csr_matrix:
    """``P(BP term | source term)`` over the given proteins (the same rows in both label matrices)."""
    ys = (y_src > 0).astype(np.float32).tocsr()
    yb = (y_bp > 0).astype(np.float32).tocsr()
    n_m = np.asarray(ys.sum(axis=0), dtype=np.float64).ravel()
    c = (ys.T @ yb).tocsr()
    c.data[c.data < min_co] = 0
    c.eliminate_zeros()
    inv = np.divide(1.0, n_m, out=np.zeros_like(n_m), where=n_m >= min_count)
    return (sp.diags(inv.astype(np.float32)) @ c).tocsr().astype(np.float32)


def top_sources(p: sp.spmatrix, ia: np.ndarray, topk: int = TOPK) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per row the ``topk`` source terms with the largest ``p * ia``: (term index, p, normalised weight), padded with -1 / 0
    and filled from the left."""
    p = p.tocsr()
    n = p.shape[0]
    idx = np.full((n, topk), -1, dtype=np.int64)
    pv = np.zeros((n, topk), dtype=np.float32)
    wv = np.zeros((n, topk), dtype=np.float32)
    for i in range(n):
        a, b = p.indptr[i], p.indptr[i + 1]
        if a == b:
            continue
        cols, vals = p.indices[a:b], p.data[a:b]
        w = vals * ia[cols]
        keep = w > 0
        if not keep.any():
            continue
        cols, vals, w = cols[keep], vals[keep], w[keep]
        if len(w) > topk:
            sel = np.argpartition(-w, topk - 1)[:topk]
            cols, vals, w = cols[sel], vals[sel], w[sel]
        k = len(w)
        idx[i, :k], pv[i, :k], wv[i, :k] = cols, vals, w / w.sum()
    return idx, pv, wv


def cross_scores(idx: np.ndarray, pv: np.ndarray, wv: np.ndarray, assoc: sp.csr_matrix, keys: np.ndarray, v: int,
                 chunk: int = CHUNK) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """At the candidate ``keys`` (protein * v + term, sorted): ``sum_j w_j A[m_j, t]`` and ``max_j p_j A[m_j, t]``."""
    n, k = idx.shape
    a = assoc.tocsr()
    rows = keys // v
    mean = np.zeros(len(keys), dtype=np.float32)
    mx = np.zeros(len(keys), dtype=np.float32)
    for lo in range(0, n, chunk):
        hi = min(n, lo + chunk)
        s, e = np.searchsorted(rows, [lo, hi])
        if s == e:
            continue
        r, c = rows[s:e] - lo, keys[s:e] % v
        sub, valid = idx[lo:hi], idx[lo:hi] >= 0
        q = hi - lo
        rr = np.repeat(np.arange(q), k).reshape(q, k)[valid]
        w = sp.csr_matrix((wv[lo:hi][valid], (rr, sub[valid])), shape=(q, a.shape[0]))
        mean[s:e] = np.asarray((w @ a).tocsr()[r, c]).ravel()
        best = np.zeros(e - s, dtype=np.float32)
        for j in range(k):
            ok = valid[:, j]
            if not ok.any():
                break  # filled from the left: no later slot is used either
            g = sp.diags(np.where(ok, pv[lo:hi, j], 0.0).astype(np.float32)) @ a[np.where(ok, sub[:, j], 0)]
            np.maximum(best, np.asarray(g.tocsr()[r, c]).ravel(), out=best)
        mx[s:e] = best
    return mean, mx


def profile(variant: str, pred: sp.spmatrix, known: sp.spmatrix) -> tuple[sp.csr_matrix, np.ndarray]:
    """The source profile of every row, and whether it is the protein's own annotations (``xknown`` only)."""
    pred = pred.tocsr()
    if variant == "xpred":
        return pred, np.zeros(pred.shape[0], dtype=bool)
    has = known.getnnz(axis=1) > 0
    own = sp.diags(has.astype(np.float32)) @ (known > 0).astype(np.float32)
    rest = sp.diags((~has).astype(np.float32)) @ pred
    return (own + rest).tocsr(), has


def feature_columns(variant: str, preds: dict, known: dict, assoc: dict, ia: dict, prior: np.ndarray, keys: np.ndarray,
                    v: int, topk: int = TOPK) -> dict[str, np.ndarray]:  # fmt: skip
    """The cross-aspect columns of one variant at the candidate ``keys``."""
    r, t = keys // v, keys % v
    cols: dict[str, np.ndarray] = {}
    for s in SOURCES:
        p, own = profile(variant, preds[s], known[s])
        idx, pv, wv = top_sources(p, ia[s], topk)
        mean, mx = cross_scores(idx, pv, wv, assoc[s], keys, v)
        tag = PREFIX[s]
        cols[f"{tag}_mean"], cols[f"{tag}_max"] = mean, mx
        cols[f"{tag}_lift"] = ((mean + EPS) / (prior[t] + EPS)).astype(np.float32)
        cols[f"{tag}_has"] = (idx[r, 0] >= 0).astype(np.float32)
        if variant == "xknown":
            cols[f"{tag}_known"] = own[r].astype(np.float32)
    return cols


def candidate_keys(mats: list[sp.spmatrix], v: int) -> np.ndarray:
    """The stacker's candidates (``stack.candidate_table``'s keys): every (protein, term) a member scores."""
    from cafa5stack.stack import keys_of

    return np.unique(np.concatenate([keys_of(m, v) for m in mats]))


def decide(paired: pd.DataFrame) -> dict:
    """The rule of the module docstring. ``paired``: columns contrast (``<variant>_minus_base``), aspect, diff, p_not_better."""
    qual = {}
    for v in VARIANTS[1:]:
        sel = paired[(paired.contrast == f"{v}_minus_base") & (paired.aspect == TARGET)]
        if len(sel) and sel["diff"].iloc[0] > 0 and sel["p_not_better"].iloc[0] < RULE_P:
            qual[v] = float(sel["diff"].iloc[0])
    return {"chosen": sorted(qual, key=qual.get, reverse=True), "qualifying": qual,
            "rule": f"{TARGET} diff > 0 with p_not_better < {RULE_P}; MF and CC unchanged"}  # fmt: skip


# ---------------------------------------------------------------------------------------------------- features
def ontologies() -> dict:
    from cafa5 import EVAL
    from cafa5stack import metrics

    return metrics.load_ontologies(EVAL / "go-basic.obo", EVAL / "IA_t0.tsv")


def write_features(ctx, ontos: dict, tag: str, rows: np.ndarray, mats: dict, train: np.ndarray) -> dict:
    """Association maps from the ``train`` proteins, the source profiles of ``rows`` and both variants' columns at the
    candidates of the BP members' matrices ``mats[member][aspect]`` (rows in ``rows`` order)."""
    from cafa5stack import stack

    v = len(ctx.terms[TARGET])
    keys = candidate_keys([mats[c][TARGET] for c in BASE_COMPONENTS], v)
    lab_bp = ctx.labelled(TARGET)
    y_bp = ctx.labels[TARGET]
    bp_train = np.flatnonzero(train & lab_bp)
    prior = np.asarray((y_bp[bp_train] > 0).sum(axis=0), dtype=np.float64).ravel() / max(len(bp_train), 1)
    assoc, ia, preds, known, summary = {}, {}, {}, {}, {"tag": tag, "rows": len(rows), "candidates": len(keys)}
    for s in SOURCES:
        both = np.flatnonzero(train & lab_bp & ctx.labelled(s))
        assoc[s] = association(ctx.labels[s][both], y_bp[both])
        ia[s] = np.asarray(ontos[s].ia, dtype=np.float32)
        preds[s] = stack.mean_fusion([mats[c][s] for c in BASE_COMPONENTS])
        known[s] = ctx.labels[s][rows].tocsr()
        summary[s] = {"proteins_in_map": len(both), "map_entries": int(assoc[s].nnz),
                      "source_terms_kept": int((assoc[s].getnnz(axis=1) > 0).sum()),
                      "rows_with_annotations": int((known[s].getnnz(axis=1) > 0).sum())}  # fmt: skip
    FEAT.mkdir(parents=True, exist_ok=True)
    for variant in VARIANTS[1:]:
        cols = feature_columns(variant, preds, known, assoc, ia, prior, keys, v)
        np.savez_compressed(FEAT / f"{tag}_{variant}.npz", keys=keys, **cols)
        log.info("%s %s: %d candidates, mean xmf_mean %.4f", tag, variant, len(keys), float(cols["xmf_mean"].mean()) if len(keys) else 0.0)
    (FEAT / f"{tag}_assoc.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def fold_rows(ctx, f: int) -> tuple[list[str], np.ndarray]:
    from cafa5stack import OOF as FROZEN_OOF

    acc = (FROZEN_OOF / f"rows_fold{f}.txt").read_text().split()
    return acc, np.array([ctx.row[a] for a in acc])


def oof_matrix(comp: str, f: int, asp: str) -> sp.csr_matrix:
    from cafa5stack import OOF as FROZEN_OOF

    return sp.load_npz(FROZEN_OOF / comp / f"fold{f}_{asp}.npz").tocsr()


def target_rows(ctx) -> tuple[list[str], np.ndarray]:
    from cafa5stack import DATA as FROZEN_DATA

    acc = (FROZEN_DATA / "targets" / "rows.txt").read_text().split()
    return acc, np.array([ctx.row[a] for a in acc])


def target_matrix(comp: str, asp: str) -> sp.csr_matrix:
    from cafa5stack import DATA as FROZEN_DATA

    return sp.load_npz(FROZEN_DATA / "targets" / f"{comp}_{asp}.npz").tocsr()


def run_features(fold: int | None = None) -> dict:
    """One fold (``fold``) or the evaluation proteins (``fold=None``). Reads no ground truth."""
    from cafa5stack.oof import load_ctx

    ctx = load_ctx()
    ontos = ontologies()
    is_train = ctx.proteins.is_train.to_numpy()
    if fold is None:
        _, rows = target_rows(ctx)
        mats = {c: {a: target_matrix(c, a) for a in ASPECTS} for c in BASE_COMPONENTS}
        return write_features(ctx, ontos, "targets", rows, mats, is_train)
    _, rows = fold_rows(ctx, fold)
    mats = {c: {a: oof_matrix(c, fold, a) for a in ASPECTS} for c in BASE_COMPONENTS}
    return write_features(ctx, ontos, f"fold{fold}", rows, mats, is_train & (ctx.fold != fold))


# ---------------------------------------------------------------------------------------------------- stacker A/B
def add_features(df: pd.DataFrame, keys: np.ndarray, path) -> pd.DataFrame:
    with np.load(path) as z:
        if not np.array_equal(z["keys"], keys):
            raise ValueError(f"{path}: candidates differ from the stacker's (rebuild the features)")
        for name in z.files:
            if name != "keys":
                df[name] = z[name]
    return df


def bpo_tables(ctx, variant: str, k: int, tf: dict, has_net: np.ndarray) -> dict:
    from cafa5stack import stack

    tables = {}
    for f in range(k):
        acc, rows = fold_rows(ctx, f)
        df, keys = stack.candidate_table([oof_matrix(c, f, TARGET) for c in BASE_COMPONENTS], tf[TARGET], has_net[rows])
        if variant != "base":
            df = add_features(df, keys, FEAT / f"fold{f}_{variant}.npz")
        df["y"] = stack.labels_at(ctx.labels[TARGET][rows].tocsr(), keys)
        tables[f] = (df, keys, len(acc))
    return tables


def graph_context(ctx):
    from cafa5stack.extensions.retrieval import graph_context as gc

    return gc(ctx)


def run_fit(k: int = 5, boot: int = 500, seed: int = 0, max_iter: int = 120) -> dict:
    from cafa5stack import metrics
    from cafa5stack.extensions.run import cross_validate_variant
    from cafa5stack.oof import load_ctx
    from cafa5stack.report import subset

    ctx = load_ctx()
    ontos, has_net, tf = graph_context(ctx)
    rows, det = [], {}
    for variant in VARIANTS:
        r, d = cross_validate_variant(ctx, TARGET, bpo_tables(ctx, variant, k, tf, has_net), ontos, k, boot, seed, max_iter)
        rows += [{**x, "model": variant} for x in r]
        det[variant] = d
        log.info("variant %s done", variant)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "internal.tsv", sep="\t", index=False)
    has_src = np.zeros(len(ctx.row), dtype=bool)
    for s in SOURCES:
        has_src |= ctx.labelled(s)
    paired, by_group = [], []
    for a, b in (("xpred", "base"), ("xknown", "base"), ("xknown", "xpred")):
        da, db = det[a], det[b]
        paired.append({"contrast": f"{a}_minus_{b}", "aspect": TARGET, **metrics.paired(da["counts"], db["counts"], da["weights"])})
        grp = np.array([has_src[ctx.row[p]] for p in da["counts"].proteins])
        for label, keep in (("with MF or CC annotations", grp), ("without", ~grp)):
            if keep.any():
                by_group.append({"contrast": f"{a}_minus_{b}", "aspect": TARGET, "group": label, "proteins": int(keep.sum()),
                                 **metrics.paired(subset(da["counts"], keep), subset(db["counts"], keep), da["weights"][:, keep])})  # fmt: skip
    paired_df = pd.DataFrame(paired)
    paired_df.to_csv(OUT / "paired.tsv", sep="\t", index=False)
    pd.DataFrame(by_group).to_csv(OUT / "paired_by_group.tsv", sep="\t", index=False)
    assoc = [json.loads(p.read_text()) for p in sorted(FEAT.glob("*_assoc.json"))]
    pd.json_normalize(assoc).to_csv(OUT / "assoc.tsv", sep="\t", index=False)
    decision = {**decide(paired_df), "decided_at": dt.datetime.now().isoformat(timespec="seconds")}
    (OUT / "decision.json").write_text(json.dumps(decision, indent=1) + "\n")
    print(paired_df.round(4).to_string(index=False))
    print("decision:", ", ".join(decision["chosen"]) or "no variant qualifies for the CAFA5 scoring")
    return decision


# ---------------------------------------------------------------------------------------------------- final, score
def run_final(k: int = 5, seed: int = 0, max_iter: int = 120) -> list[str]:
    """Fit every variant on all out-of-fold proteins and write evaluation-protein predictions. Reads no ground truth."""
    from cafa5stack import stack
    from cafa5stack.extensions import checks
    from cafa5stack.oof import load_ctx

    ctx = load_ctx()
    ontos, has_net, tf = graph_context(ctx)
    acc, rows = target_rows(ctx)

    def fit_predict(asp: str, tables: dict, mats: list[sp.csr_matrix], feat=None) -> sp.csr_matrix:
        v = len(ctx.terms[asp])
        tr = pd.concat([tables[f][0] for f in range(k)])
        model = stack.make_model(seed, max_iter).fit(tr.drop(columns="y"), tr.y)
        df, keys = stack.candidate_table(mats, tf[asp], has_net[rows])
        if feat is not None:
            df = add_features(df, keys, feat)
        return stack.scores_to_sparse(keys, model.predict_proba(df[tr.drop(columns="y").columns])[:, 1], (len(acc), v))

    per: dict[str, dict] = {"base": {}}
    for asp in ASPECTS:
        tables = {}
        for f in range(k):
            a_f, r_f = fold_rows(ctx, f)
            df, keys = stack.candidate_table([oof_matrix(c, f, asp) for c in BASE_COMPONENTS], tf[asp], has_net[r_f])
            df["y"] = stack.labels_at(ctx.labels[asp][r_f].tocsr(), keys)
            tables[f] = (df, keys, len(a_f))
        per["base"][asp] = fit_predict(asp, tables, [target_matrix(c, asp) for c in BASE_COMPONENTS])
        log.info("base %s fitted", asp)
    for variant in VARIANTS[1:]:
        bp = fit_predict(TARGET, bpo_tables(ctx, variant, k, tf, has_net), [target_matrix(c, TARGET) for c in BASE_COMPONENTS],
                         FEAT / f"targets_{variant}.npz")  # fmt: skip
        per[variant] = {**per["base"], TARGET: bp}
        log.info("%s fitted", variant)
    written = []
    for variant, pa in per.items():
        out = REPORTS / f"xasp_{variant}"
        out.mkdir(parents=True, exist_ok=True)
        stack.write_scores(out / "predictions.tsv", acc, pa, ctx.terms, ontos)
        if checks.report(checks.check_predictions(out / "predictions.tsv")):
            raise SystemExit(f"xasp_{variant}: prediction file failed checks")
        written.append(f"xasp_{variant}")
    return written


def run_score(threads: int = 2, force: bool = False, variant: str | None = None) -> None:
    from cafa5 import REPORTS as R5
    from cafa5stack.extensions.predict import score

    dec_path = OUT / "decision.json"
    decision = json.loads(dec_path.read_text()) if dec_path.exists() else {"chosen": []}
    chosen = list(decision.get("chosen") or [])
    if force:
        if variant not in VARIANTS[1:]:
            raise SystemExit("--force needs --variant xpred or --variant xknown")
        with open(R5 / "final_runs.log", "a") as f:
            f.write(f"{dt.datetime.now().isoformat(timespec='seconds')}\tcross_aspect\tFORCED scoring of xasp_{variant} "
                    f"(decision.json chose {chosen or 'none'})\n")  # fmt: skip
        chosen = [variant]
    if not chosen:
        raise SystemExit("no variant qualifies under the rule in decision.json: nothing scored (see cross_aspect --help, --force)")
    score(threads, (*[f"xasp_{v}" for v in chosen], "xasp_base"))


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["features", "fit", "final", "score"])
    ap.add_argument("--fold", type=int)
    ap.add_argument("--targets", action="store_true", help="features: the evaluation proteins instead of a fold")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--boot", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-iter", type=int, default=120)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--force", action="store_true", help="score although decision.json chose no variant (logged)")
    ap.add_argument("--variant", choices=list(VARIANTS[1:]))
    a = ap.parse_args(argv)
    if a.stage == "features":
        if (a.fold is None) == (not a.targets):
            ap.error("features needs exactly one of --fold F and --targets")
        run_features(None if a.targets else a.fold)
    elif a.stage == "fit":
        run_fit(a.k, a.boot, a.seed, a.max_iter)
    elif a.stage == "final":
        run_final(a.k, a.seed, a.max_iter)
    else:
        run_score(a.threads, a.force, a.variant)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
