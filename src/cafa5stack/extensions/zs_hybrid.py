"""Gated open-vocabulary hybrid: a fixed-list system plus zero-shot terms behind a parent gate (BPO first).

The paper finds that scoring all of GO costs wFmax (0.054-0.061 alone, 0.004-0.007 inside a fusion) although a link
predictor ranks unseen terms far above chance. Its Discussion reads this as a thresholding effect: thousands of
low-prior candidates add more false than true positives at the single wFmax threshold. This module tests that reading
directly and keeps the fixed-list system intact:

* **known terms** (>= ``MIN_COUNT`` training proteins): the base system's scores, unchanged;
* **tail terms** (rare or never annotated): a zero-shot candidate (p, t) gets

      h(p, t) = min( min_a base(p, a),  sigmoid(beta . [logit z, logit min_a base(p, a), logit base(p, t), zero]) )

  with ``a`` over the direct parents of ``t`` and ``z`` the zero-shot model's raw score. The gate is a 4-feature
  logistic regression per aspect, fitted on the OTHER folds' tail cells, which are real rare/unseen terms with real
  held-out positives. Its output is a probability on the same scale as the stacker's, and the cap keeps an unseen
  term below every parent (true-path rule): a term only appears where the base system is confident about its parent;
* the merged scores are put in the submitted form (propagated to ancestors, top 500 per protein, 3 decimals) before
  any metric, so the out-of-fold number is the number of the file that would be scored.

**Decision rule (fixed before any run).** The hybrid qualifies for the single CAFA5 scoring when, against the base on
the out-of-fold proteins, its BPO wFmax is higher with a paired bootstrap probability of not being better below 0.05,
and MFO and CCO are not lower by more than 0.005. Otherwise ``score`` refuses; ``--force`` overrides and says so in
``reports/cafa5/final_runs.log``.

**Reported beside wFmax** (``reports/cafa5stack_ext/zs_hybrid/<tag>/``): term-centric AP on the tail terms of the
zero-shot score, of the parent baseline (best base score among the parents) and of the hybrid; how many tail
annotations the hybrid recovers above 0.3 / 0.5 and at what precision.

    # once: OOF matrices of the base system (the extension stacker 'plus' variant)
    python -m cafa5stack.extensions.run fit --only plus --save-oof
    # OOF gate, A/B and decision (CPU); needs the zero-shot run's OOF folds
    python -m cafa5stack.extensions.zs_hybrid oof --base ext_plus --zs-run v3
    # evaluation-protein predictions (needs ext_plus/predictions.tsv and zero_shot --final for the run)
    python -m cafa5stack.extensions.zs_hybrid final --base ext_plus --zs-run v3
    # ONE logged look, refused unless decision.json qualifies
    python -m cafa5stack.extensions.zs_hybrid score --base ext_plus --zs-run v3

No final CAFA5 ground truth is read before ``score``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from cafa5stack.extensions import ASPECTS, DATA, PRIMARY_ASPECT, REPORTS

log = logging.getLogger(__name__)
OUT = REPORTS / "zs_hybrid"
MIN_COUNT = 5
RULE_P = 0.05
RULE_HARM = 0.005
FEATURES = ("logit_z", "logit_parent_min", "logit_base", "zero")
# base name -> (OOF matrices folder, evaluation-protein prediction file)
BASES = {
    "ext_plus": (DATA / "oof" / "stack_plus", REPORTS / "ext_plus" / "predictions.tsv"),
    "ext_base": (DATA / "oof" / "stack_base", REPORTS / "ext_base" / "predictions.tsv"),
}


def tag_of(base: str, zs_run: str) -> str:
    return f"{base}_{zs_run}"


def out_dir(base: str, zs_run: str) -> Path:
    return OUT / tag_of(base, zs_run)


def logit(x) -> np.ndarray:
    x = np.clip(np.asarray(x, dtype=np.float64), 1e-4, 1 - 1e-4)
    return np.log(x / (1 - x))


# ------------------------------------------------------------------------------------------ ontology helpers


def parent_matrix(onto) -> sp.csr_matrix:
    """(V x V) csr: row t holds t's direct parents (aspect-local columns, self excluded)."""
    rows, cols = [], []
    for t, ps in enumerate(onto.parents):
        for p in ps:
            if p != t:
                rows.append(t)
                cols.append(p)
    v = len(onto.parents)
    return sp.csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(v, v))


def expand(P: sp.csr_matrix, terms: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(index into ``terms``, parent column) for every parent of every listed term (vectorised CSR gather)."""
    terms = np.asarray(terms, dtype=np.int64)
    starts, ends = P.indptr[terms], P.indptr[terms + 1]
    lens = ends - starts
    owner = np.repeat(np.arange(len(terms)), lens)
    offs = np.arange(lens.sum()) - np.repeat(np.cumsum(lens) - lens, lens)
    return owner, P.indices[np.repeat(starts, lens) + offs]


def propagate_rows(dense: np.ndarray, onto) -> np.ndarray:
    """Maximum over descendants, as ``stack.propagate_up`` but on the transposed (term-major) array, which is faster."""
    dt_ = np.ascontiguousarray(dense.T)
    for t in onto.order:
        for p in onto.parents[t]:
            if p != t:
                np.maximum(dt_[p], dt_[t], out=dt_[p])
    return dt_.T


def submitted_form(m: sp.spmatrix, onto, chunk: int = 1000, max_terms: int = 500) -> sp.csr_matrix:
    """What ``stack.write_scores`` writes: propagated, top ``max_terms`` per protein, clipped and rounded to 3 decimals."""
    m = m.tocsr()
    n, v = m.shape
    k = min(max_terms, v)
    blocks = []
    for lo in range(0, n, chunk):
        hi = min(lo + chunk, n)
        d = propagate_rows(np.asarray(m[lo:hi].todense(), dtype=np.float32), onto)
        idx = np.argpartition(-d, k - 1, axis=1)[:, :k]
        vals = np.round(np.clip(np.take_along_axis(d, idx, axis=1), 0.0, 1.0), 3)
        r = np.repeat(np.arange(hi - lo), k)
        keep = vals.ravel() > 0
        blocks.append(sp.csr_matrix((vals.ravel()[keep], (r[keep], idx.ravel()[keep])), shape=(hi - lo, v)))
    return sp.vstack(blocks).tocsr() if blocks else sp.csr_matrix((0, v), dtype=np.float32)


# ------------------------------------------------------------------------------------------ candidates and gate


def tail_candidates(z: sp.spmatrix, base: sp.spmatrix, groups: np.ndarray, P: sp.csr_matrix) -> dict:
    """Tail cells where the zero-shot model stored a score and the term has at least one parent.

    ``groups``: -1 known, 0 zero-count, 1 rare (``zero_shot.tail_groups``). ``base`` must be in submitted form.
    """
    from cafa5stack.extensions.zero_shot import values_at

    coo = z.tocoo()
    sel = (groups[coo.col] >= 0) & (np.diff(P.indptr)[coo.col] > 0)
    r, c, zv = coo.row[sel].astype(np.int64), coo.col[sel].astype(np.int64), coo.data[sel].astype(np.float64)
    owner, pc = expand(P, c)
    pv = values_at(base, r[owner], pc)
    pmin = np.full(len(r), np.inf)
    np.minimum.at(pmin, owner, pv)
    pmax = np.zeros(len(r))
    np.maximum.at(pmax, owner, pv)
    pmin[~np.isfinite(pmin)] = 0.0
    return {"r": r, "c": c, "z": zv, "pmin": pmin, "pmax": pmax, "base": values_at(base, r, c), "g": groups[c]}


def features(cand: dict) -> np.ndarray:
    return np.column_stack(
        [logit(cand["z"]), logit(cand["pmin"]), logit(cand["base"]), (cand["g"] == 0).astype(np.float64)]
    )


def fit_gate(cands: list[dict], C: float = 1.0) -> dict:
    """Logistic gate on the candidates whose parents all carry a base score (others are capped to 0 anyway)."""
    from sklearn.linear_model import LogisticRegression

    X = np.vstack([features(c)[c["pmin"] > 0] for c in cands])
    y = np.concatenate([c["y"][c["pmin"] > 0] for c in cands]).astype(int)
    if y.sum() < 20 or (1 - y).sum() == 0:
        log.warning("gate: %d positives among %d tail candidates; the tail stays off", int(y.sum()), len(y))
        return {"coef": [0.0] * len(FEATURES), "intercept": -30.0, "positives": int(y.sum()), "n": int(len(y)), "off": True}
    lr = LogisticRegression(C=C, max_iter=1000)
    lr.fit(X, y)
    return {
        "coef": [float(x) for x in lr.coef_[0]],
        "intercept": float(lr.intercept_[0]),
        "features": list(FEATURES),
        "positives": int(y.sum()),
        "n": int(len(y)),
        "off": False,
    }


def gate_scores(gate: dict, cand: dict) -> np.ndarray:
    zlin = features(cand) @ np.asarray(gate["coef"]) + gate["intercept"]
    p = 1.0 / (1.0 + np.exp(-zlin))
    return np.where(cand["pmin"] > 0, np.minimum(cand["pmin"], p), 0.0)


def merge(base: sp.csr_matrix, cand: dict, h: np.ndarray) -> sp.csr_matrix:
    """Base scores everywhere; on tail candidates the larger of the base score and the gated score."""
    keep = h > 0
    add = sp.csr_matrix((h[keep].astype(np.float32), (cand["r"][keep], cand["c"][keep])), shape=base.shape)
    return base.tocsr().maximum(add).tocsr()


# ------------------------------------------------------------------------------------------ data


def base_oof_dir(base: str, base_oof: str | None) -> Path:
    if base_oof:
        return Path(base_oof)
    if base not in BASES:
        raise SystemExit(f"unknown base {base!r}: give --base-oof DIR (and --base-pred FILE for final)")
    return BASES[base][0]


def align_rows(m: sp.csr_matrix, from_acc: list[str], to_acc: list[str]) -> sp.csr_matrix:
    """Reorder rows from one accession order to another (missing accessions become empty rows)."""
    if list(from_acc) == list(to_acc):
        return m.tocsr()
    pos = {a: i for i, a in enumerate(from_acc)}
    idx = np.array([pos.get(a, -1) for a in to_acc])
    out = m.tocsr()[np.maximum(idx, 0)]
    if (idx < 0).any():
        out = sp.diags((idx >= 0).astype(np.float32)) @ out
    return out.tocsr()


def fold_counts(zs_run: str, f: int, asp: str, n_terms: int) -> np.ndarray:
    from cafa5stack.extensions.zero_shot import run_dir

    cm = json.loads((run_dir(zs_run) / f"fold{f}.json").read_text())["columns"][asp]
    counts = np.zeros(n_terms)
    counts[np.asarray(cm["term_cols"], dtype=np.int64)] = np.asarray(cm["counts"], dtype=np.float64)
    return counts


def tail_ap(
    z: sp.spmatrix, base: sp.spmatrix, merged: sp.spmatrix, labels: sp.spmatrix, groups: np.ndarray, P: sp.csr_matrix
) -> pd.DataFrame:
    """Term-centric AP over ALL fold proteins for every tail term with held-out positives (missing cells score 0).

    ``zero_shot``: the zero-shot model's column; ``parent``: the base system's best score among the term's direct
    parents (the 'parent is predicted' baseline); ``base``: the base system's own column; ``hybrid``: the merged column.
    """
    from sklearn.metrics import average_precision_score

    lab, zc, bc, mc = labels.tocsc(), z.tocsc(), base.tocsc(), merged.tocsc()
    n = labels.shape[0]

    def col(m, t):
        v = np.zeros(n)
        v[m.indices[m.indptr[t] : m.indptr[t + 1]]] = m.data[m.indptr[t] : m.indptr[t + 1]]
        return v

    rows = []
    for t in np.flatnonzero((groups >= 0) & (np.diff(lab.indptr) > 0)):
        y = col(lab, t) > 0
        par = P.indices[P.indptr[t] : P.indptr[t + 1]]
        ps = np.zeros(n)
        for p in par:
            ps = np.maximum(ps, col(bc, p))
        rows.append({
            "term_col": int(t), "n_pos": int(y.sum()), "prevalence": float(y.mean()), "group": int(groups[t]),
            "has_parent": bool(len(par)),
            "ap_zero_shot": float(average_precision_score(y, col(zc, t))),
            "ap_parent": float(average_precision_score(y, ps)),
            "ap_base": float(average_precision_score(y, col(bc, t))),
            "ap_hybrid": float(average_precision_score(y, col(mc, t))),
        })  # fmt: skip
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------ OOF


def run_oof(base: str, zs_run: str, k: int = 5, boot: int = 1000, seed: int = 0, base_oof: str | None = None) -> dict:
    from cafa5 import EVAL
    from cafa5stack import OOF as FROZEN_OOF
    from cafa5stack import metrics
    from cafa5stack.extensions.zero_shot import load_scores, tail_groups, values_at
    from cafa5stack.oof import load_ctx
    from cafa5stack.run import concat_counts

    ctx = load_ctx()
    ontos = metrics.load_ontologies(EVAL / "go-basic.obo", EVAL / "IA_t0.tsv")
    bdir = base_oof_dir(base, base_oof)
    od = out_dir(base, zs_run)
    od.mkdir(parents=True, exist_ok=True)
    rows_wf, rows_pair, ap_frames, recov, gates = [], [], [], [], {}
    for asp in ASPECTS:
        onto = ontos[asp]
        P = parent_matrix(onto)
        v = len(ctx.terms[asp])
        cands, bases, labels, accs = {}, {}, {}, {}
        for f in range(k):
            q = ctx.rows_of(f)
            acc = list(ctx.proteins.accession.to_numpy()[q])
            src_acc = (FROZEN_OOF / f"rows_fold{f}.txt").read_text().split()
            b = align_rows(sp.load_npz(bdir / f"fold{f}_{asp}.npz"), src_acc, acc)
            b = submitted_form(b, onto)
            z = load_scores(f, asp, "raw", zs_run)
            groups = tail_groups(fold_counts(zs_run, f, asp, v), MIN_COUNT)
            cand = tail_candidates(z, b, groups, P)
            lab = ctx.labels[asp][q].tocsr()
            cand["y"] = values_at(lab, cand["r"], cand["c"]) > 0
            cands[f], bases[f], labels[f], accs[f] = cand, b, lab, acc
            log.info("%s fold %d: %d tail candidates, %d positive", asp, f, len(cand["r"]), int(cand["y"].sum()))
        parts: dict[str, list] = {"base": [], "hybrid": []}
        for f in range(k):
            gate = fit_gate([cands[g] for g in range(k) if g != f])
            gates.setdefault(asp, {})[str(f)] = gate
            h = gate_scores(gate, cands[f])
            hyb = submitted_form(merge(bases[f], cands[f], h), onto)  # what would be written and scored
            acc = accs[f]
            coo = labels[f].tocoo()
            terms = np.asarray(ctx.terms[asp])
            pairs = pd.DataFrame({"p": np.asarray(acc)[coo.row], "t": terms[coo.col]})
            cell = metrics.make_cell(asp, ontos[asp], pairs, None)
            pos = {a: i for i, a in enumerate(acc)}
            order = [pos[p] for p in cell.proteins]
            for name, m in (("base", bases[f]), ("hybrid", hyb)):
                parts[name].append(metrics.counts_from_matrix(cell, metrics.scores_matrix(cell, m[order], ctx.terms[asp])))
            groups = tail_groups(fold_counts(zs_run, f, asp, v), MIN_COUNT)
            merged = merge(bases[f], cands[f], h)
            ap = tail_ap(load_scores(f, asp, "raw", zs_run), bases[f], merged, labels[f], groups, P)
            ap.insert(0, "fold", f)
            ap.insert(0, "aspect", asp)
            ap_frames.append(ap)
            hv = values_at(hyb, cands[f]["r"], cands[f]["c"])
            for thr in (0.3, 0.5):
                sel = (h >= thr) & (hv >= thr)
                recov.append({
                    "aspect": asp, "fold": f, "threshold": thr, "predicted": int(sel.sum()),
                    "true": int((sel & cands[f]["y"]).sum()), "tail_positives_with_candidate": int(cands[f]["y"].sum()),
                })  # fmt: skip
        cn = {name: concat_counts(c) for name, c in parts.items()}
        w = metrics.bootstrap_weights(len(cn["base"].proteins), boot, seed)
        for name, c in cn.items():
            lo, hi = metrics.interval(metrics.bootstrap(c, w))
            rows_wf.append({"aspect": asp, "model": name, "wFmax": metrics.wfmax(c), "lo": lo, "hi": hi,
                            "proteins": len(c.proteins)})  # fmt: skip
        rows_pair.append({"aspect": asp, "contrast": "hybrid_minus_base", **metrics.paired(cn["hybrid"], cn["base"], w)})
        gates[asp]["all"] = fit_gate(list(cands.values()))
    wf, paired = pd.DataFrame(rows_wf), pd.DataFrame(rows_pair)
    wf.to_csv(od / "internal.tsv", sep="\t", index=False)
    paired.to_csv(od / "paired.tsv", sep="\t", index=False)
    ap = pd.concat(ap_frames, ignore_index=True)
    ap.to_csv(od / "tail_ap_by_term.tsv", sep="\t", index=False)
    ap["zs_beats_parent"] = (ap["ap_zero_shot"] > ap["ap_parent"]).astype(float)
    summary = (
        ap.assign(group=np.where(ap["group"] == 0, "zero", "rare"))
        .groupby(["aspect", "group"])
        .agg(terms=("term_col", "size"), prevalence=("prevalence", "mean"), ap_zero_shot=("ap_zero_shot", "mean"),
             ap_parent=("ap_parent", "mean"), ap_base=("ap_base", "mean"), ap_hybrid=("ap_hybrid", "mean"),
             zero_shot_beats_parent=("zs_beats_parent", "mean"))  # fmt: skip
        .reset_index()
    )
    summary.to_csv(od / "tail_ap_summary.tsv", sep="\t", index=False)
    rec = pd.DataFrame(recov).groupby(["aspect", "threshold"]).sum(numeric_only=True).drop(columns="fold").reset_index()
    rec["precision"] = rec["true"] / rec["predicted"].clip(lower=1)
    rec.to_csv(od / "tail_recovery.tsv", sep="\t", index=False)
    (od / "gate.json").write_text(json.dumps(gates, indent=1) + "\n")
    decision = decide(paired)
    decision.update({"base": base, "zs_run": zs_run, "time": dt.datetime.now().isoformat(timespec="seconds")})
    (od / "decision.json").write_text(json.dumps(decision, indent=1) + "\n")
    print(wf.to_string(index=False))
    print(paired.to_string(index=False))
    print(summary.to_string(index=False))
    print(json.dumps(decision, indent=1))
    return decision


def decide(paired: pd.DataFrame) -> dict:
    sel = paired[paired.contrast == "hybrid_minus_base"].set_index("aspect")
    rule = f"BPO diff > 0 with p_not_better < {RULE_P}; MFO, CCO diff > -{RULE_HARM}"
    if PRIMARY_ASPECT not in sel.index:
        return {"qualifies": False, "rule": rule}
    bpo = sel.loc[PRIMARY_ASPECT]
    others = all(sel.loc[a, "diff"] > -RULE_HARM for a in ASPECTS if a != PRIMARY_ASPECT and a in sel.index)
    ok = bool(bpo["diff"] > 0 and bpo["p_not_better"] < RULE_P and others)
    return {"qualifies": ok, "bpo_diff": float(bpo["diff"]), "rule": rule}


# ------------------------------------------------------------------------------------------ final / score


def read_predictions(path: Path, acc: list[str], terms: dict[str, list[str]]) -> dict[str, sp.csr_matrix]:
    df = pd.read_csv(path, sep="\t", header=None, names=["p", "t", "s"], dtype={"p": str, "t": str, "s": np.float32})
    row = pd.Series(np.arange(len(acc)), index=acc)
    out = {}
    for asp in ASPECTS:
        col = pd.Series(np.arange(len(terms[asp])), index=terms[asp])
        sub = df[df["t"].isin(col.index) & df["p"].isin(row.index)]
        out[asp] = sp.csr_matrix(
            (sub["s"].to_numpy(), (row[sub["p"]].to_numpy(), col[sub["t"]].to_numpy())),
            shape=(len(acc), len(terms[asp])),
        )
    return out


def run_final(base: str, zs_run: str, base_pred: str | None = None) -> Path:
    from cafa5 import EVAL
    from cafa5stack import metrics, stack
    from cafa5stack.extensions import checks
    from cafa5stack.extensions.zero_shot import run_dir, tail_groups
    from cafa5stack.oof import load_ctx

    od = out_dir(base, zs_run)
    gates = json.loads((od / "gate.json").read_text())
    pred = Path(base_pred) if base_pred else BASES.get(base, (None, None))[1]
    if pred is None or not Path(pred).exists():
        raise SystemExit(f"base prediction file {pred} missing (give --base-pred)")
    ctx = load_ctx()
    ontos = metrics.load_ontologies(EVAL / "go-basic.obo", EVAL / "IA_t0.tsv")
    acc = (run_dir(zs_run) / "final_rows.txt").read_text().split()
    basem = read_predictions(Path(pred), acc, ctx.terms)
    train = np.flatnonzero(ctx.proteins.is_train.to_numpy())
    per = {}
    meta = {"base_pred": str(pred), "zs_run": zs_run, "aspects": {}}
    for asp in ASPECTS:
        onto = ontos[asp]
        counts = np.asarray(ctx.labels[asp][train].sum(axis=0)).ravel()
        groups = tail_groups(counts, MIN_COUNT)
        z = sp.load_npz(run_dir(zs_run) / f"final_{asp}_raw.npz").tocsr()
        cand = tail_candidates(z, basem[asp], groups, parent_matrix(onto))
        h = gate_scores(gates[asp]["all"], cand)
        per[asp] = merge(basem[asp], cand, h)
        meta["aspects"][asp] = {"candidates": int(len(h)), "above_0.3": int((h >= 0.3).sum()), "gate": gates[asp]["all"]}
        log.info("final %s: %d tail candidates, %d gated >= 0.3", asp, len(h), int((h >= 0.3).sum()))
    name = f"zs_hybrid_{tag_of(base, zs_run)}"
    out = REPORTS / name
    out.mkdir(parents=True, exist_ok=True)
    stack.write_scores(out / "predictions.tsv", acc, per, ctx.terms, ontos)
    (out / "final.json").write_text(json.dumps(meta, indent=1) + "\n")
    if checks.report(checks.check_predictions(out / "predictions.tsv")):
        raise SystemExit(f"{name}: prediction file failed checks")
    return out / "predictions.tsv"


def run_score(base: str, zs_run: str, threads: int = 2, force: bool = False) -> None:
    from cafa5 import REPORTS as R5
    from cafa5stack.extensions.predict import score

    dec_path = out_dir(base, zs_run) / "decision.json"
    decision = json.loads(dec_path.read_text()) if dec_path.exists() else {"qualifies": False}
    name = f"zs_hybrid_{tag_of(base, zs_run)}"
    if not decision.get("qualifies"):
        if not force:
            raise SystemExit(f"{name} does not qualify under the rule in {dec_path}: nothing scored (--force overrides, logged)")
        with open(R5 / "final_runs.log", "a") as f:
            f.write(f"{dt.datetime.now().isoformat(timespec='seconds')}\tzs_hybrid\tFORCED scoring of {name} "
                    f"(decision.json: {decision})\n")  # fmt: skip
    score(threads, (name,))


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["oof", "final", "score"])
    ap.add_argument("--base", default="ext_plus")
    ap.add_argument("--base-oof", default=None, help="folder of fold<f>_<aspect>.npz OOF matrices of the base system")
    ap.add_argument("--base-pred", default=None, help="evaluation-protein prediction file of the base system")
    ap.add_argument("--zs-run", default="v3")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    if a.stage == "oof":
        run_oof(a.base, a.zs_run, a.k, a.boot, a.seed, a.base_oof)
    elif a.stage == "final":
        run_final(a.base, a.zs_run, a.base_pred)
    else:
        run_score(a.base, a.zs_run, a.threads, a.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
