"""Is the GNN's lead over the MLP architecture? A ladder from the frozen MLP to the GNN without edges, and fusions with an
architecture-matched sequence model. Variants, contrasts and reading rules are fixed here, before any of them runs.

    python -m cafa5ctrl.arch plan                                   # prints the plan and the git commit (record it)
    python -m cafa5ctrl.arch train --variant mlp_prior [--seeds 3] [--device cuda]
    python -m cafa5ctrl.arch train --variant joint_mlp [--smoke]    # --smoke: 2 epochs on one species, nothing scored
    python -m cafa5ctrl.arch fuse                                   # mean fusions (no training), each scored once
    python -m cafa5ctrl.arch report [--boot 1000]                   # paired bootstrap of every contrast below (CPU)

**Why.** Without edges the GNN scores 0.482 against 0.474 for the MLP: half of its lead is not the network. The two models
differ in four ways (``cafa5.mlp`` against ``cafa5.gnn`` on an empty graph, ``cafa5ctrl`` variant ``empty``):

| factor        | MLP (``cafa5.mlp``)                                   | GNN without edges (``gnn_empty``)                          |
|---------------|-------------------------------------------------------|------------------------------------------------------------|
| output bias   | 0                                                     | logit of the term's training frequency                     |
| heads         | one model per aspect, on proteins annotated in it     | one model for the three aspects, loss masked per aspect    |
| training loop | batch 512, at most 40 epochs, 5% of the aspect held out | batch 4096, at most 30 epochs, 5% of all annotated held out |
| trunk         | Linear 1056->1024, ReLU, dropout 0.3                  | Linear 1056->512, ReLU, dropout 0.3, then 2 x LayerNorm(h + dropout(ReLU(W h))) |

Optimiser (AdamW 1e-3, weight decay 1e-4), patience (5), features (ProtT5 + 32-d taxon), terms (>= 5 training proteins)
and seeds (0, 1, 2, averaged) are the same in both.

**Ladder** (each rung changes one thing from the rung before; three seeds each; scored once on the final ground truth):

| rung | variant             | change                                                           | how                                        |
|------|---------------------|------------------------------------------------------------------|--------------------------------------------|
| a0   | ``mlp``             | the frozen MLP                                                   | no run (reports/cafa5/mlp/mlp_prott5_taxon) |
| a1   | ``mlp_prior``       | + output bias at the log prior                                   | ``cafa5.mlp``, model factory swapped       |
| a2   | ``joint_mlp``       | + one model for three aspects and the GNN's training loop        | ``cafa5.gnn``, empty graph, d=1024, 0 layers |
| a3   | ``joint_res0``      | + the GNN's 512-d input layer (still no residual layers)         | ``cafa5.gnn``, empty graph, d=512, 0 layers |
| a4   | ``gnn_empty``       | + two residual LayerNorm layers = the GNN without edges          | no run (reports/cafa5ctrl/gnn/gnn_empty)   |
| --   | ``joint_mlp_noprior`` | a2 without the prior (separates the heads/loop from the prior) | as a2, output bias 0                        |
| top  | ``gnn``             | the frozen GNN (with STRING)                                     | no run (reports/cafa5/gnn/gnn_string)      |

**Fusions** (no training; unweighted means as ``cafa5.fuse``, every file scored once). ``E`` = the GNN without edges, the
architecture-matched sequence model, fixed in advance (not the best rung, which would be chosen on the final scores):

| fusion            | components                         | | fusion                | components                                   |
|-------------------|------------------------------------|-|-----------------------|----------------------------------------------|
| ``fx_seq_mlp``    | mlp, blast, knn (= fuse_seq again) | | ``fx_all_mlp``        | mlp, blast, knn, evidence                    |
| ``fx_gnn_mlp``    | mlp, blast, knn, gnn (= fuse_gnn)  | | ``fx_all_gnn_mlp``    | mlp, blast, knn, evidence, gnn               |
| ``fx_seq_E``      | E, blast, knn                      | | ``fx_all_E``          | E, blast, knn, evidence                      |
| ``fx_gnn_E``      | E, blast, knn, gnn                 | | ``fx_all_gnn_E``      | E, blast, knn, evidence, gnn                 |
| ``fx_swap``       | gnn, blast, knn                    | | ``fx_all_swap``       | gnn, blast, knn, evidence                    |

``fx_seq_mlp`` and ``fx_gnn_mlp`` rebuild the paper's fusions from the current prediction files, so every fusion contrast
uses the same GNN file.

**Contrasts** (paired bootstrap over evaluation proteins, ranking score and every cell; ``report``):

* the ladder steps a1-a0, a2-a1, a3-a2, a4-a3, and a2-joint_mlp_noprior (the prior inside the joint model);
* the split of the GNN's lead: a4-a0 (architecture) and gnn-a4 (network), now with intervals;
* inside the fusion: fx_gnn_mlp-fx_seq_mlp (the paper's +0.018), fx_gnn_E-fx_seq_E (the same with a matched sequence
  model), their difference (difference of differences: how much of the fusion gain the architecture accounts for),
  fx_seq_E-fx_seq_mlp (does the architecture gain survive the fusion?) and fx_swap-fx_seq_E (the network inside a fusion
  with the same architecture); the same five with the non-experimental annotations.

**Reading rules (fixed now).** The run-to-run spread of the unchanged GNN is 0.002 on the ranking score and 0.004 on LK
BPO (three trainings). A rung "matters" if its step exceeds that spread AND its paired interval excludes 0; the ladder
"accounts for the gap" if a3 (the last trained rung) is within 0.002 of a4. "The architecture closes part of the fusion
gap" if the difference of differences is above 0 with an interval excluding 0; the share closed is reported as
(fx_gnn_mlp - fx_seq_mlp - (fx_gnn_E - fx_seq_E)) / (fx_gnn_mlp - fx_seq_mlp). Intervals cover the evaluation proteins,
not training noise; both are reported.

Outputs: reports/cafa5ctrl/{mlp,gnn}/arch_<variant>/ (predictions, cells.tsv, variant.json), reports/cafa5ctrl/fusion/<fx>/,
reports/cafa5ctrl/arch/{ladder.tsv,contrasts.tsv,REPORT.md}. Every look at the final ground truth is a line in
reports/cafa5ctrl/final_runs.log. Nothing under src/cafa5 or reports/cafa5 is edited or written.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pandas as pd

from cafa5ctrl.gnn_ctrl import empty_like_profile, patched

log = logging.getLogger(__name__)

# variant -> (pipeline, settings); a0, a4 and the frozen GNN are existing runs
TRAINED = {
    "mlp_prior": ("mlp", {"prior": True}),
    "joint_mlp": ("joint", {"d": 1024, "layers": 0, "prior": True}),
    "joint_res0": ("joint", {"d": 512, "layers": 0, "prior": True}),
    "joint_mlp_noprior": ("joint", {"d": 1024, "layers": 0, "prior": False}),
}
LADDER = [  # (rung, variant, what changes)
    ("a0", "mlp", "frozen MLP"),
    ("a1", "mlp_prior", "+ output bias at the log prior"),
    ("a2", "joint_mlp", "+ one model for three aspects, GNN training loop"),
    ("a3", "joint_res0", "+ 512-d input layer of the GNN"),
    ("a4", "gnn_empty", "+ two residual LayerNorm layers (= GNN without edges)"),
    ("--", "joint_mlp_noprior", "a2 without the prior"),
    ("top", "gnn", "the GNN with STRING"),
]
FUSIONS = {
    "fx_seq_mlp": ("mlp", "blast", "knn"),
    "fx_gnn_mlp": ("mlp", "blast", "knn", "gnn"),
    "fx_seq_E": ("E", "blast", "knn"),
    "fx_gnn_E": ("E", "blast", "knn", "gnn"),
    "fx_swap": ("gnn", "blast", "knn"),
    "fx_all_mlp": ("mlp", "blast", "knn", "evidence"),
    "fx_all_gnn_mlp": ("mlp", "blast", "knn", "evidence", "gnn"),
    "fx_all_E": ("E", "blast", "knn", "evidence"),
    "fx_all_gnn_E": ("E", "blast", "knn", "evidence", "gnn"),
    "fx_all_swap": ("gnn", "blast", "knn", "evidence"),
}
CONTRASTS = [  # (a, b, what a - b measures)
    ("mlp_prior", "mlp", "ladder a1-a0: output bias at the log prior"),
    ("joint_mlp", "mlp_prior", "ladder a2-a1: one model for three aspects, GNN training loop"),
    ("joint_res0", "joint_mlp", "ladder a3-a2: 512-d input layer"),
    ("gnn_empty", "joint_res0", "ladder a4-a3: two residual LayerNorm layers"),
    ("joint_mlp", "joint_mlp_noprior", "the prior inside the joint model"),
    ("joint_mlp_noprior", "mlp", "joint model and loop without the prior"),
    ("gnn_empty", "mlp", "architecture part of the GNN's lead (a4-a0)"),
    ("gnn", "gnn_empty", "network part of the GNN's lead (gnn-a4)"),
    ("gnn", "mlp", "the GNN's whole lead"),
    ("fx_gnn_mlp", "fx_seq_mlp", "fusion: + GNN, MLP as sequence model (paper)"),
    ("fx_gnn_E", "fx_seq_E", "fusion: + GNN, architecture-matched sequence model"),
    ("fx_seq_E", "fx_seq_mlp", "fusion: architecture gain inside the fusion"),
    ("fx_swap", "fx_seq_E", "fusion: network with the same architecture (GNN instead of E)"),
    ("fx_all_gnn_mlp", "fx_all_mlp", "fusion + non-exp.: + GNN, MLP as sequence model (paper)"),
    ("fx_all_gnn_E", "fx_all_E", "fusion + non-exp.: + GNN, architecture-matched sequence model"),
    ("fx_all_E", "fx_all_mlp", "fusion + non-exp.: architecture gain inside the fusion"),
    ("fx_all_swap", "fx_all_E", "fusion + non-exp.: network with the same architecture"),
]
DOD = [  # difference of differences: (a1, b1, a2, b2, what (a1 - b1) - (a2 - b2) measures)
    ("fx_gnn_mlp", "fx_seq_mlp", "fx_gnn_E", "fx_seq_E", "fusion gain of the GNN explained by architecture"),
    ("fx_all_gnn_mlp", "fx_all_mlp", "fx_all_gnn_E", "fx_all_E", "the same with non-exp. annotations"),
]
SPREAD = {"ranking": 0.002, "LK BPO": 0.004}  # three trainings of the unchanged GNN (paper, Graph controls)


# ------------------------------------------------------------------------------------------ paths


def paths():
    from cafa5 import REPORTS as R5
    from cafa5ctrl import REPORTS as RC

    return R5, RC


def prediction_dir(model: str) -> Path:
    """Folder with predictions.tsv (and cells.tsv) of a ladder model or fusion."""
    R5, RC = paths()
    fixed = {"mlp": R5 / "mlp" / "mlp_prott5_taxon", "gnn": R5 / "gnn" / "gnn_string", "gnn_empty": RC / "gnn" / "gnn_empty"}
    if model in fixed:
        return fixed[model]
    if model in TRAINED:
        return RC / ("mlp" if TRAINED[model][0] == "mlp" else "gnn") / f"arch_{model}"
    if model in FUSIONS:
        return RC / "fusion" / model
    raise KeyError(model)


def git_commit() -> str:
    from cafa5 import ROOT

    try:
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False)
    except OSError:
        return "unknown"
    return r.stdout.strip() or "unknown"


# ------------------------------------------------------------------------------------------ train


def prior_bias(y) -> np.ndarray:
    """Logit of each term's frequency among the training rows of ``y`` (the GNN's output-bias initialisation)."""
    freq = np.asarray(y.sum(axis=0)).ravel() / max(y.shape[0], 1)
    p = np.clip(freq, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).astype(np.float32)


def mlp_with_prior(mlp_module):
    """(train_aspect, make_model) replacements: the frozen MLP whose output bias starts at the log prior."""
    orig_train, orig_make = mlp_module.train_aspect, mlp_module.make_model
    box: dict = {}

    def train_aspect(x, tax, y, n_taxa, seed, device, *args, **kwargs):
        box["bias"] = prior_bias(y)
        return orig_train(x, tax, y, n_taxa, seed, device, *args, **kwargs)

    def make_model(d_in, n_taxa, n_out, *args, **kwargs):
        import torch

        m = orig_make(d_in, n_taxa, n_out, *args, **kwargs)
        bias = box.get("bias")
        if bias is None or len(bias) != n_out:
            raise RuntimeError("mlp_prior: no prior for this model (train_aspect not called first)")
        with torch.no_grad():
            m.mlp[-1].bias.copy_(torch.from_numpy(bias))
        return m

    return train_aspect, make_model


def joint_net(orig_make_net, d: int, layers: int, prior: bool):
    """``cafa5.gnn.make_net`` with the trunk fixed to ``d`` units and ``layers`` residual layers, and (``prior=False``)
    the output bias at 0. With ``layers=0`` the trunk is Linear -> ReLU -> dropout, the MLP's trunk."""

    def make_net(d_in, n_taxa, n_rel, n_out, col_aspect, bias, *args, **kwargs):
        kwargs["d"] = d
        kwargs["layers"] = layers
        if not prior:
            bias = np.zeros_like(np.asarray(bias, dtype=np.float32))
        return orig_make_net(d_in, n_taxa, n_rel, n_out, col_aspect, bias, *args, **kwargs)

    return make_net


def write_meta(out: Path, variant: str, t0: float, rest: list[str], extra: dict | None = None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    meta = {"variant": variant, "settings": TRAINED[variant][1], "commit": git_commit(), "argv": rest,
            "minutes": round((time.time() - t0) / 60, 1), **(extra or {})}  # fmt: skip
    (out / "variant.json").write_text(json.dumps(meta, indent=1, default=str) + "\n")


def train(variant: str, rest: list[str]) -> int:
    import cafa5
    import cafa5.gnn as gnn
    import cafa5.mlp as mlp
    import cafa5.net as net
    import cafa5.string_net as sn
    from cafa5ctrl import REPORTS
    from cafa5ctrl import graphs as G

    pipeline, settings = TRAINED[variant]
    name = f"arch_{variant}"
    if "--name" not in rest:
        rest = [*rest, "--name", name]
    smoke = "--smoke" in rest
    REPORTS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with ExitStack() as st:
        st.enter_context(patched(cafa5, "REPORTS", REPORTS))
        if pipeline == "mlp":
            if smoke:
                raise SystemExit("cafa5.mlp has no smoke mode: run the joint variants with --smoke to test the setup")
            tr, mk = mlp_with_prior(mlp)
            st.enter_context(patched(mlp, "train_aspect", tr))
            st.enter_context(patched(mlp, "make_model", mk))
            code = mlp.main(rest)
            out = REPORTS / "mlp" / name
        else:
            def build(accessions, taxa, min_score: int = 400):
                return G.build_variant("empty", accessions, taxa, min_score, seed=0)

            st.enter_context(patched(sn, "build_graphs", build))
            st.enter_context(patched(net, "profile_graph", empty_like_profile))
            st.enter_context(patched(gnn, "make_net", joint_net(gnn.make_net, settings["d"], settings["layers"],
                                                               settings["prior"])))  # fmt: skip
            code = gnn.main(rest)
            out = REPORTS / "gnn" / name
    if not smoke:
        write_meta(out, variant, t0, rest)
    return code


# ------------------------------------------------------------------------------------------ fuse


def fuse_all(threads: int = 16, only: list[str] | None = None) -> list[str]:
    """Write and score every fusion of FUSIONS (unweighted means as cafa5.fuse; one look each)."""
    from cafa5 import EVAL
    from cafa5.evaluate import evaluate
    from cafa5.fuse import ASPECT_CODE, COMPONENTS, fuse, read_scores, write_fused
    from cafa5.naive import eval_proteins
    from cafa5.ontology import GoGraph
    from cafa5.reproduce import find

    _, RC = paths()
    proteins = pd.Index(sorted(eval_proteins()))
    go = GoGraph(EVAL / "go-basic.obo")
    terms = pd.Index(go.ids)
    term_aspect = np.array([ASPECT_CODE.get(x, -1) for x in go.aspect], dtype=np.int64)
    sources = {
        "mlp": prediction_dir("mlp") / "predictions.tsv",
        "gnn": prediction_dir("gnn") / "predictions.tsv",
        "E": prediction_dir("gnn_empty") / "predictions.tsv",
        **{k: find(v) for k, v in COMPONENTS.items()},
    }
    missing = {k: str(p) for k, p in sources.items() if not Path(p).exists()}
    if missing:
        raise SystemExit(f"prediction files missing: {missing}")
    comp = {k: read_scores(Path(p), proteins, terms) for k, p in sources.items()}
    done = []
    for name, keys in FUSIONS.items():
        if only and name not in only:
            continue
        out = RC / "fusion" / name
        out.mkdir(parents=True, exist_ok=True)
        pred = out / "predictions.tsv"
        p, t, s = fuse([comp[k] for k in keys], len(terms), term_aspect)
        write_fused(pred, p, t, s, proteins, terms)
        with open(RC / "final_runs.log", "a") as f:
            f.write(f"{dt.datetime.now().isoformat(timespec='seconds')}\tarch_{name}\tcomponents={','.join(keys)}\n")
        cells = evaluate(pred, out / "eval", threads=threads)
        cells.to_csv(out / "cells.tsv", sep="\t", index=False)
        (out / "fusion.json").write_text(json.dumps({"components": keys, "sources": {k: str(sources[k]) for k in keys},
                                                     "commit": git_commit()}, indent=1) + "\n")  # fmt: skip
        log.info("%s scored", name)
        done.append(name)
    return done


# ------------------------------------------------------------------------------------------ report


def contrast_rows(series: dict, contrasts=CONTRASTS, dod=DOD) -> pd.DataFrame:
    """Paired differences from ``series`` = {model: {cell or 'ranking': (point, bootstrap samples, n)}}."""
    rows = []

    def interval(x):
        return (float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))) if x is not None else (np.nan, np.nan)

    for a, b, what in contrasts:
        if a not in series or b not in series:
            continue
        for c, (pa, ba, n) in series[a].items():
            pb, bb, _ = series[b].get(c, (np.nan, None, 0))
            if ba is None or bb is None or not (np.isfinite(pa) and np.isfinite(pb)):
                continue
            d = ba - bb
            lo, hi = interval(d)
            rows.append({"kind": "contrast", "a": a, "b": b, "what": what, "cell": c, "n": n, "diff": pa - pb, "lo": lo,
                         "hi": hi, "p_not_better": float((d <= 0).mean())})  # fmt: skip
    for a1, b1, a2, b2, what in dod:
        if not all(m in series for m in (a1, b1, a2, b2)):
            continue
        for c in series[a1]:
            vals = [series[m].get(c, (np.nan, None, 0)) for m in (a1, b1, a2, b2)]
            if any(v[1] is None or not np.isfinite(v[0]) for v in vals):
                continue
            (p1, s1, n), (q1, t1, _), (p2, s2, _), (q2, t2, _) = vals
            d = (s1 - t1) - (s2 - t2)
            lo, hi = interval(d)
            base = p1 - q1
            rows.append({"kind": "difference of differences", "a": f"{a1}-{b1}", "b": f"{a2}-{b2}", "what": what, "cell": c,
                         "n": n, "diff": base - (p2 - q2), "lo": lo, "hi": hi, "p_not_better": float((d <= 0).mean()),
                         "share_of_fusion_gain": (base - (p2 - q2)) / base if base else np.nan})  # fmt: skip
    return pd.DataFrame(rows)


def verdicts(ct: pd.DataFrame, ladder: pd.DataFrame) -> list[str]:
    """The reading rules of the module docstring, applied to the ranking score and LK BPO."""
    out = []
    for cell in ("ranking", "LK BPO"):
        sp_ = SPREAD[cell]
        steps = ct[(ct.kind == "contrast") & (ct.cell == cell) & ct.what.str.startswith("ladder")]
        for r in steps.itertuples():
            matters = abs(r.diff) > sp_ and (r.lo > 0 or r.hi < 0)
            out.append(f"{cell}: {r.what}: {r.diff:+.4f} [{r.lo:+.4f}, {r.hi:+.4f}] -> "
                       f"{'matters' if matters else 'within spread or interval includes 0'}")  # fmt: skip
        lad = ladder.set_index("variant")
        if {"joint_res0", "gnn_empty"} <= set(lad.index) and cell in lad.columns:
            gap = lad.loc["gnn_empty", cell] - lad.loc["joint_res0", cell]
            out.append(f"{cell}: last trained rung (a3) to the GNN without edges (a4): {gap:+.4f} -> "
                       f"{'the ladder accounts for the gap' if abs(gap) <= sp_ else 'residual layers matter'}")  # fmt: skip
    for r in ct[(ct.kind == "difference of differences") & (ct.cell == "ranking")].itertuples():
        closes = r.lo > 0
        out.append(f"ranking: {r.what}: {r.diff:+.4f} [{r.lo:+.4f}, {r.hi:+.4f}], share {r.share_of_fusion_gain:.0%} -> "
                   f"{'the architecture closes part of the fusion gap' if closes else 'no reliable part closed'}")  # fmt: skip
    return out


def report(boot: int = 1000, seed: int = 0, resample: str = "joint") -> pd.DataFrame:
    import importlib.util

    from cafa5 import EVAL, ROOT
    from cafa5stack import report as srep

    spec = importlib.util.spec_from_file_location("paper_data", ROOT / "paper_cafa5" / "paper_data.py")
    pdm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pdm)
    _, RC = paths()
    models = [m for _, m, _ in LADDER] + list(FUSIONS)
    dirs = {m: prediction_dir(m) for m in models}
    have = {m: d for m, d in dirs.items() if (d / "predictions.tsv").exists()}
    if len(have) < len(dirs):
        log.warning("not yet available (left out): %s", ", ".join(sorted(set(dirs) - set(have))))
    cells = srep.load_cells(EVAL, EVAL / "go-basic.obo")
    with open(RC / "final_runs.log", "a") as f:
        f.write(f"{dt.datetime.now().isoformat(timespec='seconds')}\tarch_report\tboot={boot} resample={resample} "
                f"models={len(have)} (rescoring of existing prediction files, no new configuration)\n")  # fmt: skip
    weights = pdm.make_weights(cells, boot, seed, resample)
    series, lad_rows = {}, []
    rung_of = {v: (r, w) for r, v, w in LADDER}
    for m, d in have.items():
        log.info("scoring %s", m)
        res = pdm.score_model(m, d, cells, weights, {})
        s = pdm.series(res, None)
        series[m] = {pdm.cell_name(c): v for c, v in s.items()}
        if m in rung_of:
            row = {"rung": rung_of[m][0], "variant": m, "change": rung_of[m][1]}
            for c, (p, b, _) in series[m].items():
                row[c] = p
                if c == "ranking":
                    row["ranking_lo"], row["ranking_hi"] = pdm.interval(b)
            lad_rows.append(row)
    ladder = pd.DataFrame(lad_rows)
    ct = contrast_rows(series)
    out = RC / "arch"
    out.mkdir(parents=True, exist_ok=True)
    ladder.to_csv(out / "ladder.tsv", sep="\t", index=False)
    ct.to_csv(out / "contrasts.tsv", sep="\t", index=False)
    lines = ["# Is the GNN's lead over the MLP architecture? (cafa5ctrl.arch)", "",
             f"Paired bootstrap over evaluation proteins ({boot} resamples, {resample}); run-to-run spread of the unchanged GNN: "
             f"{SPREAD['ranking']} ranking score, {SPREAD['LK BPO']} LK BPO.", "", "## Verdicts (rules of the module docstring)", ""]  # fmt: skip
    lines += [f"* {v}" for v in verdicts(ct, ladder)]
    lines += ["", "## Ladder", "", ladder.round(4).to_string(index=False), "", "## Contrasts (ranking score)", "",
              ct[ct.cell == "ranking"].round(4).to_string(index=False), ""]  # fmt: skip
    (out / "REPORT.md").write_text("\n".join(lines))
    print("\n".join(lines))
    return ct


# ------------------------------------------------------------------------------------------ main


def plan() -> str:
    text = [f"cafa5ctrl.arch plan at commit {git_commit()} ({dt.datetime.now().isoformat(timespec='seconds')})", "", "ladder:"]
    text += [f"  {r:>3}  {v:<18} {w}" for r, v, w in LADDER]
    text += ["", "trained here:"] + [f"  {v}: {p} pipeline, {s}" for v, (p, s) in TRAINED.items()]
    text += ["", "fusions:"] + [f"  {k}: {', '.join(v)}" for k, v in FUSIONS.items()]
    text += ["", "contrasts:"] + [f"  {a} - {b}: {w}" for a, b, w in CONTRASTS]
    text += [f"  ({a1} - {b1}) - ({a2} - {b2}): {w}" for a1, b1, a2, b2, w in DOD]
    return "\n".join(text)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["plan", "train", "fuse", "report"])
    ap.add_argument("--variant", choices=list(TRAINED))
    ap.add_argument("--only", default=None, help="fuse: comma-separated fusion names")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resample", choices=["joint", "cell"], default="joint")
    a, rest = ap.parse_known_args(list(sys.argv[1:] if argv is None else argv))  # the rest goes to cafa5.mlp / cafa5.gnn
    if a.stage == "plan":
        print(plan())
        return 0
    if a.stage == "train":
        if not a.variant:
            ap.error("train needs --variant")
        return train(a.variant, rest)
    if a.stage == "fuse":
        fuse_all(a.threads, a.only.split(",") if a.only else None)
        return 0
    report(a.boot, a.seed, a.resample)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
