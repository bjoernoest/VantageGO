"""Adaptive retrieval as a gate: ProtT5 neighbour transfer whose reach follows the neighbourhood, tested out of fold by
similarity band (step 2), given to the stacker as features (step 3), and scored once on CAFA5 only if it passes the rule
below (step 4).

    python -m cafa5stack.extensions.retrieval oof --fold F      # step 2, one fold: neighbours, every candidate, features (CPU)
    python -m cafa5stack.extensions.retrieval select            # step 2: parameters chosen on the other folds, report by band
    python -m cafa5stack.extensions.retrieval fit               # step 3: stacker A/B (base / gate / replace) -> decision.json
    python -m cafa5stack.extensions.retrieval final             # step 4a: evaluation-protein predictions, no ground truth
    python -m cafa5stack.extensions.retrieval score             # step 4b: ONE logged look, refused unless decision.json allows

Why. The frozen kNN (k = 3) and the first adaptive kNN (``adaptive``: neighbours within ``delta`` of the best hit) both
normalise the neighbour weights to 1, so a protein whose best hit has cosine 0.99 and one at 0.50 get scores on the same
scale, and the stacker sees no retrieval confidence. Here:

* **step 2, transfer rules** (all out of fold, homology-grouped folds of ``cafa5stack.folds``; every parameter is chosen on the
  OTHER folds): ``knn3`` (the frozen rule), ``adaptive`` (hard cut at ``delta`` below the best hit), ``soft`` (kernel weights
  ``exp((s_j - s_1) / tau)`` over the top ``MAX_K`` neighbours: a dense family spreads the weight, a lone best hit keeps it),
  and ``knn3_conf`` / ``soft_conf`` (the same scores times the best-hit cosine ``s_1``, so closeness survives). Reported
  overall and by tercile of ``s_1`` (the bands where a fixed k should be wrong), with paired bootstrap intervals against
  ``knn3``.
* **step 3, gate features** for the stacker: per protein ``s_1``, the gap to the second hit, the mean of the top 3 and top 10,
  the neighbours within 0.05 and 0.10 of ``s_1``; per candidate term the highest cosine among the neighbours that carry it.
  Variants on the same folds: ``base`` (mlp, knn, blast, net, gnn; the frozen stacker's features), ``gate`` (base + gate
  features; same candidates as base), ``replace`` (``soft`` replaces ``knn``, + gate features). ``soft`` is fixed here, before
  step 2 runs, as the replacement (not picked from the step 2 results).
* **decision rule (fixed before any run)**: a variant qualifies for the single CAFA5 scoring when, against ``base`` on the
  out-of-fold proteins, its BPO wFmax is higher with a paired bootstrap probability of not being better below 0.05, and its
  MFO and CCO wFmax are not lower by more than 0.005. Of the qualifying variants the one with the larger BPO gain is scored,
  together with ``base`` refitted by the same code (two logged looks). If none qualifies, ``score`` refuses; ``--force`` with
  ``--variant`` overrides and says so in ``reports/cafa5/final_runs.log``.

Outputs: ``data_cafa5stack/ext/retrieval/`` (candidates, features, chosen matrices), ``reports/cafa5stack_ext/retrieval/``
(standalone.tsv, standalone_paired.tsv, selection.json, bands.json, internal.tsv, paired.tsv, decision.json) and, for step 4,
``reports/cafa5stack_ext/ret_<variant>/predictions.tsv`` and ``cells.tsv``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging

import numpy as np
import pandas as pd
import scipy.sparse as sp

from cafa5stack.extensions import ASPECTS, DATA, PRIMARY_ASPECT, REPORTS

log = logging.getLogger(__name__)
ROOT_DATA = DATA / "retrieval"
CAND = ROOT_DATA / "candidates"
FEAT = ROOT_DATA / "features"
SUMS = ROOT_DATA / "sums"
CHOSEN = ROOT_DATA / "chosen"
TARGETS = ROOT_DATA / "targets"
OUT = REPORTS / "retrieval"
MAX_K = 64
DELTAS = (0.02, 0.05, 0.10, 0.20, 0.40)  # the grid of the first adaptive kNN
TAUS = (0.01, 0.02, 0.05, 0.10)
GRIDS: dict[str, tuple] = {
    "knn3": (0,), "knn3_conf": (0,), "adaptive": DELTAS, "soft": TAUS, "soft_conf": TAUS,
}  # fmt: skip
METHODS = tuple(GRIDS)
REFERENCE = "knn3"
REPLACEMENT = "soft"  # fixed before step 2 runs
BASE_COMPONENTS = ("mlp", "knn", "blast", "net", "gnn")
PROTEIN_FEATURES = ("ret_s1", "ret_gap", "ret_top3", "ret_top10", "ret_n05", "ret_n10")
VARIANTS = ("base", "gate", "replace")
RULE_P = 0.05
RULE_HARM = 0.005


# ---------------------------------------------------------------------------------------------------- transfer rules (pure)
def _transfer(nb, w: np.ndarray, labels: sp.csr_matrix) -> sp.csr_matrix:
    """Scores = rows of ``w`` (query x neighbour slot, rows summing to 1 or 0) times the neighbours' labels."""
    q, k = nb.index.shape
    if q == 0 or k == 0:
        return sp.csr_matrix((q, labels.shape[1]), dtype=np.float32)
    keep = w.ravel() > 0
    m = sp.csr_matrix(
        (w.ravel()[keep].astype(np.float32), (np.repeat(np.arange(q), k)[keep], nb.index.ravel()[keep])),
        shape=(q, labels.shape[0]),
    )
    return (m @ labels.astype(np.float32)).tocsr()


def knn_weights(sim: np.ndarray, k: int = 3) -> np.ndarray:
    """The frozen kNN: the top ``k`` neighbours, weights = cosine clipped at 0, normalised per query."""
    w = np.clip(sim, 0.0, None).astype(np.float64)
    w[:, k:] = 0.0
    s = w.sum(axis=1, keepdims=True)
    return np.divide(w, s, out=np.zeros_like(w), where=s > 0)


def delta_weights(sim: np.ndarray, delta: float) -> np.ndarray:
    """The first adaptive kNN: neighbours within ``delta`` of the best hit (at least one), cosine weights, normalised."""
    keep = sim >= sim[:, :1] - delta
    keep[:, :1] = True
    w = np.where(keep, np.clip(sim, 0.0, None), 0.0).astype(np.float64)
    s = w.sum(axis=1, keepdims=True)
    return np.divide(w, s, out=np.zeros_like(w), where=s > 0)


def soft_weights(sim: np.ndarray, tau: float) -> np.ndarray:
    """Kernel weights ``exp((s_j - s_1) / tau)`` over positive similarities, normalised: tau -> 0 is the best hit alone,
    a large tau is the plain mean of the neighbours."""
    z = np.where(sim > 0, (sim - sim[:, :1]) / tau, -np.inf)
    w = np.exp(z)
    s = w.sum(axis=1, keepdims=True)
    return np.divide(w, s, out=np.zeros_like(w), where=s > 0)


def best_hit(nb) -> np.ndarray:
    return np.clip(nb.similarity[:, 0], 0.0, 1.0) if nb.similarity.shape[1] else np.zeros(len(nb.index), dtype=np.float32)


def method_scores(nb, labels: sp.csr_matrix, method: str, param: float) -> sp.csr_matrix:
    sim = nb.similarity
    if method in ("knn3", "knn3_conf"):
        m = _transfer(nb, knn_weights(sim, 3), labels)
    elif method == "adaptive":
        m = _transfer(nb, delta_weights(sim, param), labels)
    elif method in ("soft", "soft_conf"):
        m = _transfer(nb, soft_weights(sim, param), labels)
    else:
        raise ValueError(method)
    if method.endswith("_conf"):
        m = sp.diags(best_hit(nb).astype(np.float32)) @ m
    return m.tocsr()


def protein_features(nb) -> np.ndarray:
    """(queries x 6): best-hit cosine, gap to the second, mean of the top 3 and top 10, neighbours within 0.05 / 0.10."""
    s = nb.similarity
    n = len(s)
    if s.shape[1] == 0:
        return np.zeros((n, len(PROTEIN_FEATURES)), dtype=np.float32)
    s1 = s[:, 0]
    s2 = s[:, 1] if s.shape[1] > 1 else s1
    return np.stack([s1, s1 - s2, s[:, :3].mean(axis=1), s[:, :10].mean(axis=1),
                     (s >= s1[:, None] - 0.05).sum(axis=1), (s >= s1[:, None] - 0.10).sum(axis=1)], axis=1).astype(np.float32)  # fmt: skip


def term_sim_max(nb, labels: sp.csr_matrix, chunk: int = 256, topk: int = 200) -> sp.csr_matrix:
    """(queries x terms): the highest cosine among a query's neighbours that carry the term (top ``topk`` per query)."""
    from cafa5stack.oof import topk_sparse

    lab = labels.tocsr()
    q_all, k = nb.index.shape
    parts = []
    for lo in range(0, q_all, chunk):
        idx = nb.index[lo : lo + chunk]
        sim = np.clip(nb.similarity[lo : lo + chunk], 0.0, None)
        q = len(idx)
        dense = np.zeros((q, lab.shape[1]), dtype=np.float32)
        if k:
            sub = lab[idx.ravel()].tocoo()
            ok = sub.data > 0
            np.maximum.at(dense, (sub.row[ok] // k, sub.col[ok]), sim.ravel()[sub.row[ok]])
        parts.append(topk_sparse(dense, topk))
    if not parts:
        return sp.csr_matrix((0, lab.shape[1]), dtype=np.float32)
    return sp.vstack(parts).tocsr()


def sums_of(cn) -> np.ndarray:
    """(4 x thresholds): the column sums a pooled wF-max needs (prec, has, rec; valid in the first column of row 3)."""
    out = np.zeros((4, cn.prec.shape[1]), dtype=np.float64)
    out[0], out[1], out[2] = cn.prec.sum(axis=0, dtype=np.float64), cn.has.sum(axis=0, dtype=np.float64), cn.rec.sum(axis=0, dtype=np.float64)
    out[3, 0] = cn.valid.sum()
    return out


def pooled_wfmax(parts: list[np.ndarray]) -> float:
    from cafa5stack import metrics

    s = np.sum(parts, axis=0)
    return float(metrics.fmax_from_sums(s[0], s[1], s[2], s[3, 0]))


def choose_param(sums: dict[int, dict[float, np.ndarray]], f: int) -> tuple[float, dict[float, float]]:
    """The parameter with the best pooled wF-max over the folds other than ``f`` (``sums[fold][param]``)."""
    params = sorted({p for g, d in sums.items() if g != f for p in d})
    scores = {p: pooled_wfmax([sums[g][p] for g in sums if g != f and p in sums[g]]) for p in params}
    best = max(scores, key=lambda p: (scores[p], -p))  # ties: the smaller parameter
    return float(best), scores


def decide(paired: pd.DataFrame) -> dict:
    """The rule of the module docstring. ``paired``: columns contrast (``<variant>_minus_base``), aspect, diff, p_not_better."""
    qual = {}
    for v in VARIANTS[1:]:
        sel = paired[paired.contrast == f"{v}_minus_base"].set_index("aspect")
        if PRIMARY_ASPECT not in sel.index:
            continue
        bpo = sel.loc[PRIMARY_ASPECT]
        others_ok = all(sel.loc[a, "diff"] > -RULE_HARM for a in ASPECTS if a != PRIMARY_ASPECT and a in sel.index)
        if bpo["diff"] > 0 and bpo["p_not_better"] < RULE_P and others_ok:
            qual[v] = float(bpo["diff"])
    chosen = max(qual, key=qual.get) if qual else None
    return {"chosen": chosen, "qualifying": qual, "rule": f"BPO diff > 0 with p_not_better < {RULE_P}; MFO, CCO diff > -{RULE_HARM}"}


# ---------------------------------------------------------------------------------------------------- step 2: one fold
def fold_rows(ctx, f: int) -> tuple[list[str], np.ndarray]:
    from cafa5stack import OOF as FROZEN_OOF

    acc = (FROZEN_OOF / f"rows_fold{f}.txt").read_text().split()
    return acc, np.array([ctx.row[a] for a in acc])


def neighbours(ctx, xn: np.ndarray, query: np.ndarray, source_mask: np.ndarray, asp: str):
    from cafa5stack.extensions.adaptive import top_neighbours

    source = np.flatnonzero(source_mask & ctx.labelled(asp))
    return top_neighbours(xn[query], xn[source], source, max_k=MAX_K)


def run_oof_fold(f: int) -> None:
    from cafa5 import EVAL
    from cafa5stack import metrics
    from cafa5stack.extensions.adaptive import normalize
    from cafa5stack.oof import embeddings_and_taxa, load_ctx, topk_sparse_matrix
    from cafa5stack.run import internal_counts

    ctx = load_ctx()
    ontos = metrics.load_ontologies(EVAL / "go-basic.obo", EVAL / "IA_t0.tsv")
    acc, q = fold_rows(ctx, f)
    x, _, _ = embeddings_and_taxa(ctx)
    xn = normalize(x)
    train = ctx.proteins.is_train.to_numpy() & (ctx.fold != f)
    for d in (CAND, FEAT, SUMS):
        d.mkdir(parents=True, exist_ok=True)
    sums: dict[str, np.ndarray] = {}
    for asp in ASPECTS:
        nb = neighbours(ctx, xn, q, train, asp)
        np.save(FEAT / f"fold{f}_{asp}_protein.npy", protein_features(nb))
        sp.save_npz(FEAT / f"fold{f}_{asp}_termsim.npz", term_sim_max(nb, ctx.labels[asp]))
        mats = {}
        for method, grid in GRIDS.items():
            for param in grid:
                key = f"{asp}|{method}|{param:g}"
                mats[key] = topk_sparse_matrix(method_scores(nb, ctx.labels[asp], method, param))
                sp.save_npz(CAND / f"fold{f}_{asp}_{method}_{param:g}.npz", mats[key])
        for key, cn in internal_counts(ctx, ontos[asp], asp, acc, mats).items():  # one cell for every candidate
            sums[key] = sums_of(cn)
            log.info("fold %d %s: OOF wFmax %.4f", f, key, metrics.wfmax(cn))
    np.savez_compressed(SUMS / f"fold{f}.npz", **sums)


# ---------------------------------------------------------------------------------------------------- step 2: selection, report
def load_sums(k: int) -> dict[int, dict[str, np.ndarray]]:
    out = {}
    for f in range(k):
        p = SUMS / f"fold{f}.npz"
        if not p.exists():
            raise FileNotFoundError(f"{p} missing: run retrieval oof --fold {f} first")
        with np.load(p) as z:
            out[f] = {key: z[key] for key in z.files}
    return out


def run_select(k: int = 5, boot: int = 1000, seed: int = 0) -> None:
    from cafa5 import EVAL
    from cafa5stack import metrics
    from cafa5stack.oof import load_ctx
    from cafa5stack.report import subset
    from cafa5stack.run import concat_counts, internal_counts

    ctx = load_ctx()
    ontos = metrics.load_ontologies(EVAL / "go-basic.obo", EVAL / "IA_t0.tsv")
    raw = load_sums(k)
    OUT.mkdir(parents=True, exist_ok=True)
    CHOSEN.mkdir(parents=True, exist_ok=True)
    selection: dict = {}
    rows, prow, bands = [], [], {}
    for asp in ASPECTS:
        selection[asp] = {}
        parts: dict[str, list] = {m: [] for m in METHODS}
        s1_all = []
        for f in range(k):
            acc, _ = fold_rows(ctx, f)
            chosen = {}
            for method, grid in GRIDS.items():
                per = {g: {p: raw[g][f"{asp}|{method}|{p:g}"] for p in grid} for g in range(k)}
                param, scores = choose_param(per, f)
                selection[asp].setdefault(method, {})[str(f)] = {"param": param, "other_fold_wfmax": {f"{p:g}": v for p, v in scores.items()}}
                chosen[method] = sp.load_npz(CAND / f"fold{f}_{asp}_{method}_{param:g}.npz").tocsr()
            sp.save_npz(CHOSEN / f"fold{f}_{asp}_{REPLACEMENT}.npz", chosen[REPLACEMENT])
            cn = internal_counts(ctx, ontos[asp], asp, acc, chosen)
            for m in METHODS:
                parts[m].append(cn[m])
            s1 = np.load(FEAT / f"fold{f}_{asp}_protein.npy")[:, 0]
            pos = {a: i for i, a in enumerate(acc)}
            s1_all.append(s1[[pos[p] for p in cn[REFERENCE].proteins]])
        cns = {m: concat_counts(v) for m, v in parts.items()}
        s1 = np.concatenate(s1_all)
        cuts = np.quantile(s1, [1 / 3, 2 / 3])
        bands[asp] = {"low_below": float(cuts[0]), "high_from": float(cuts[1])}
        band = np.where(s1 < cuts[0], "low", np.where(s1 < cuts[1], "mid", "high"))
        w = metrics.bootstrap_weights(len(s1), boot, seed)
        for b in ("all", "low", "mid", "high"):
            keep = np.ones(len(s1), dtype=bool) if b == "all" else band == b
            sub = {m: subset(cn, keep) for m, cn in cns.items()}
            wb = w[:, keep]
            for m, cn in sub.items():
                lo, hi = metrics.interval(metrics.bootstrap(cn, wb))
                rows.append({"aspect": asp, "band": b, "method": m, "proteins": int(keep.sum()), "wFmax": metrics.wfmax(cn), "lo": lo, "hi": hi})
            for m in METHODS:
                if m != REFERENCE:
                    prow.append({"aspect": asp, "band": b, "method": m, "minus": REFERENCE, **metrics.paired(sub[m], sub[REFERENCE], wb)})
        log.info("%s done", asp)
    pd.DataFrame(rows).to_csv(OUT / "standalone.tsv", sep="\t", index=False)
    pd.DataFrame(prow).to_csv(OUT / "standalone_paired.tsv", sep="\t", index=False)
    (OUT / "selection.json").write_text(json.dumps(selection, indent=1) + "\n")
    (OUT / "bands.json").write_text(json.dumps(bands, indent=1) + "\n")
    print(pd.DataFrame(prow).round(4).to_string(index=False))


# ---------------------------------------------------------------------------------------------------- step 3: stacker A/B
def add_gate(df: pd.DataFrame, keys: np.ndarray, v: int, prot: np.ndarray, termsim: sp.csr_matrix) -> pd.DataFrame:
    from cafa5stack.stack import value_at

    r = keys // v
    for j, name in enumerate(PROTEIN_FEATURES):
        df[name] = prot[r, j]
    df["ret_term_sim"] = value_at(termsim, keys, v)
    return df


def variant_components(variant: str) -> tuple[str, ...]:
    return tuple(REPLACEMENT if (variant == "replace" and c == "knn") else c for c in BASE_COMPONENTS)


def oof_component(comp: str, f: int) -> dict[str, sp.csr_matrix]:
    from cafa5stack import OOF as FROZEN_OOF

    if comp == REPLACEMENT:
        return {asp: sp.load_npz(CHOSEN / f"fold{f}_{asp}_{REPLACEMENT}.npz").tocsr() for asp in ASPECTS}
    return {asp: sp.load_npz(FROZEN_OOF / comp / f"fold{f}_{asp}.npz").tocsr() for asp in ASPECTS}


def oof_tables(ctx, variant: str, k: int, tf: dict, has_net: np.ndarray) -> dict:
    from cafa5stack import stack

    comps = variant_components(variant)
    tables: dict = {a: {} for a in ASPECTS}
    for f in range(k):
        acc, rows = fold_rows(ctx, f)
        mats = {c: oof_component(c, f) for c in comps}
        for asp in ASPECTS:
            v = len(ctx.terms[asp])
            df, keys = stack.candidate_table([mats[c][asp] for c in comps], tf[asp], has_net[rows])
            if variant != "base":
                prot = np.load(FEAT / f"fold{f}_{asp}_protein.npy")
                df = add_gate(df, keys, v, prot, sp.load_npz(FEAT / f"fold{f}_{asp}_termsim.npz").tocsr())
            df["y"] = stack.labels_at(ctx.labels[asp][rows].tocsr(), keys)
            tables[asp][f] = (df, keys, len(acc))
    return tables


def graph_context(ctx):
    from cafa5 import EVAL
    from cafa5stack import metrics
    from cafa5stack.oof import load_graphs
    from cafa5stack.run import aspect_tables

    ontos = metrics.load_ontologies(EVAL / "go-basic.obo", EVAL / "IA_t0.tsv")
    comb, _, _ = load_graphs(ctx)
    has_net = np.asarray(comb.getnnz(axis=1)).ravel() > 0
    return ontos, has_net, aspect_tables(ctx, ontos, has_net)


def run_fit(k: int = 5, boot: int = 500, seed: int = 0, max_iter: int = 120) -> dict:
    from cafa5stack import metrics
    from cafa5stack.extensions.run import cross_validate_variant
    from cafa5stack.oof import load_ctx

    ctx = load_ctx()
    ontos, has_net, tf = graph_context(ctx)
    rows, det = [], {}
    for variant in VARIANTS:
        tables = oof_tables(ctx, variant, k, tf, has_net)
        for asp in ASPECTS:
            r, d = cross_validate_variant(ctx, asp, tables[asp], ontos, k, boot, seed, max_iter)
            rows += [{**x, "model": variant} for x in r]
            det[(variant, asp)] = d
        log.info("variant %s done", variant)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "internal.tsv", sep="\t", index=False)
    paired = []
    for a, b in (("gate", "base"), ("replace", "base"), ("replace", "gate")):
        for asp in ASPECTS:
            da, db = det[(a, asp)], det[(b, asp)]
            paired.append({"contrast": f"{a}_minus_{b}", "aspect": asp, **metrics.paired(da["counts"], db["counts"], da["weights"])})
    paired_df = pd.DataFrame(paired)
    paired_df.to_csv(OUT / "paired.tsv", sep="\t", index=False)
    decision = {**decide(paired_df), "decided_at": dt.datetime.now().isoformat(timespec="seconds")}
    (OUT / "decision.json").write_text(json.dumps(decision, indent=1) + "\n")
    print(paired_df.round(4).to_string(index=False))
    print("decision:", decision["chosen"] or "no variant qualifies for the CAFA5 scoring")
    return decision


# ---------------------------------------------------------------------------------------------------- step 4: final, score
def median_param(method: str, asp: str) -> float:
    sel = json.loads((OUT / "selection.json").read_text())
    return float(np.median([v["param"] for v in sel[asp][method].values()]))


def run_final(k: int = 5, seed: int = 0, max_iter: int = 120) -> list[str]:
    """Fit every variant on all out-of-fold proteins and write evaluation-protein predictions. Reads no ground truth."""
    from cafa5stack import DATA as FROZEN_DATA
    from cafa5stack import stack
    from cafa5stack.extensions import checks
    from cafa5stack.extensions.adaptive import normalize
    from cafa5stack.oof import embeddings_and_taxa, load_ctx, topk_sparse_matrix

    ctx = load_ctx()
    ontos, has_net, tf = graph_context(ctx)
    acc = (FROZEN_DATA / "targets" / "rows.txt").read_text().split()
    rows = np.array([ctx.row[a] for a in acc])
    x, _, _ = embeddings_and_taxa(ctx)
    xn = normalize(x)
    train = ctx.proteins.is_train.to_numpy()
    TARGETS.mkdir(parents=True, exist_ok=True)
    tgt: dict[str, dict] = {}
    for asp in ASPECTS:
        nb = neighbours(ctx, xn, rows, train, asp)
        tau = median_param(REPLACEMENT, asp)
        tgt[asp] = {"prot": protein_features(nb), "termsim": term_sim_max(nb, ctx.labels[asp]),
                    REPLACEMENT: topk_sparse_matrix(method_scores(nb, ctx.labels[asp], REPLACEMENT, tau))}  # fmt: skip
        sp.save_npz(TARGETS / f"{REPLACEMENT}_{asp}.npz", tgt[asp][REPLACEMENT])
        log.info("targets %s: tau %g", asp, tau)
    written = []
    for variant in VARIANTS:
        comps = variant_components(variant)
        tables = oof_tables(ctx, variant, k, tf, has_net)
        per_asp = {}
        for asp in ASPECTS:
            v = len(ctx.terms[asp])
            tr = pd.concat([tables[asp][f][0] for f in range(k)])
            model = stack.make_model(seed, max_iter).fit(tr.drop(columns="y"), tr.y)
            mats = [tgt[asp][c] if c == REPLACEMENT else sp.load_npz(FROZEN_DATA / "targets" / f"{c}_{asp}.npz").tocsr() for c in comps]
            df, keys = stack.candidate_table(mats, tf[asp], has_net[rows])
            if variant != "base":
                df = add_gate(df, keys, v, tgt[asp]["prot"], tgt[asp]["termsim"])
            per_asp[asp] = stack.scores_to_sparse(keys, model.predict_proba(df[tr.drop(columns="y").columns])[:, 1], (len(acc), v))
        out = REPORTS / f"ret_{variant}"
        out.mkdir(parents=True, exist_ok=True)
        stack.write_scores(out / "predictions.tsv", acc, per_asp, ctx.terms, ontos)
        if checks.report(checks.check_predictions(out / "predictions.tsv")):
            raise SystemExit(f"ret_{variant}: prediction file failed checks")
        written.append(f"ret_{variant}")
        log.info("ret_%s predictions written", variant)
    return written


def run_score(threads: int = 2, force: bool = False, variant: str | None = None) -> None:
    from cafa5 import REPORTS as R5
    from cafa5stack.extensions.predict import score

    dec_path = OUT / "decision.json"
    decision = json.loads(dec_path.read_text()) if dec_path.exists() else {"chosen": None}
    chosen = decision.get("chosen")
    if force:
        if variant not in VARIANTS[1:]:
            raise SystemExit("--force needs --variant gate or --variant replace")
        with open(R5 / "final_runs.log", "a") as f:
            f.write(f"{dt.datetime.now().isoformat(timespec='seconds')}\tretrieval\tFORCED scoring of ret_{variant} "
                    f"(decision.json chose {chosen})\n")  # fmt: skip
        chosen = variant
    if chosen is None:
        raise SystemExit("no variant qualifies under the rule in decision.json: nothing scored (see retrieval --help, --force)")
    score(threads, (f"ret_{chosen}", "ret_base"))


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["oof", "select", "fit", "final", "score"])
    ap.add_argument("--fold", type=int)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-iter", type=int, default=120)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--force", action="store_true", help="score although decision.json chose no variant (logged)")
    ap.add_argument("--variant", choices=list(VARIANTS[1:]))
    a = ap.parse_args(argv)
    if a.stage == "oof":
        if a.fold is None:
            ap.error("oof needs --fold")
        run_oof_fold(a.fold)
    elif a.stage == "select":
        run_select(a.k, a.boot, a.seed)
    elif a.stage == "fit":
        run_fit(a.k, min(a.boot, 500), a.seed, a.max_iter)
    elif a.stage == "final":
        run_final(a.k, a.seed, a.max_iter)
    else:
        run_score(a.threads, a.force, a.variant)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

