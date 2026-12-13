#!/usr/bin/env python
"""The analyses the referee report asks for, next to paper_data.py (same resamples, same metric code, same conventions).

    python paper_cafa5/paper_review.py                    # login node: the light steps here, the heavy ones as ONE Slurm job
    python paper_cafa5/paper_review.py --local            # everything in this process (an interactive node, >= 160 GB)
    python paper_cafa5/paper_review.py --only figure,table,summary     # light steps only, from the tables that exist
    python paper_cafa5/paper_review.py --dry-run          # print what would be submitted

scripts/slurm/submit_cafa5ctrl.sh runs the heavy steps as its last job (cafa5ctrl_review), after the control trainings.

Heavy steps (read prediction files and the final ground truth; one line per run in reports/cafa5ctrl/final_runs.log):
  gnncheck    which GNN file the fusions and the evaluator's cells.tsv belong to (review S9)          -> gnn_check.md
  fusions     new mean fusions: the sequence fusion (+ non-exp.) + each control GNN, + DeepGOZero as a fourth component
              without a network (S2); written to reports/cafa5ctrl/fusion/<name>/
  similarity  MMseqs2: best identity of each evaluation protein to the training proteins of each aspect (R8) -> similarity.tsv
  report      every review contrast per cell, by network, species and sequence identity, at the model's own threshold and
              re-maximised (paired_review.tsv, cells_review.tsv); differences between cells (M5, dod.tsv); the BPO family with
              Holm-adjusted p and simultaneous max-t intervals (S5, family_bpo.tsv); seed spread from the per-seed files
              (S4, seeds.tsv, seed_diffs.tsv); species of the proteins without a network (S1, species_network.tsv)
  iea         terms the GNN adds to the fusion that are already among the released non-experimental annotations (R3)
              -> iea_overlap.tsv
  pkslots     PK: how many of the 500 prediction slots per protein a model spends on terms the protein already had at t0
              (they are removed by the evaluator after the cap, R9) -> pk_slots.tsv
Light steps (tables only):
  robust      Fmax (unweighted) and Smin from the evaluator's cells.tsv for the main contrasts (S7)     -> robust.tsv
  figure      Figure 2: forest plot of the BPO contrasts and the ranking score -> paper_cafa5/figures/fig2_forest.{pdf,png}
  table       Table 1: BPO cells with intervals                     -> paper_cafa5/tables/table1_bpo.tex, review/table1_bpo.md
  summary     REVIEW.md: the numbers of the revision plan, item by item

Outputs: reports/cafa5/review/ (small tables, for git). Results per model are cached in runs_cafa5/paper_review_cache/ (not in git).
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import logging
import os
import pickle
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import paper_data as PD  # noqa: E402  (also puts src/ on the path)

ROOT = PD.ROOT
R5, R5X, RS = PD.R5, PD.R5X, PD.RS
RC = ROOT / "reports" / "cafa5ctrl"
OUT = R5 / "review"
CACHE = ROOT / "runs_cafa5" / "paper_review_cache"
FIG = ROOT / "paper_cafa5" / "figures"
TABLES = PD.TABLES
LOGS = PD.LOGS
LIGHT = ("robust", "figure", "table", "summary")
HEAVY = ("gnncheck", "fusions", "similarity", "report", "iea", "pkslots")
ASPECTS, ALL_CELLS, RANK_CELLS = PD.ASPECTS, PD.ALL_CELLS, PD.RANK_CELLS
BPO = [("NK", "BPO"), ("LK", "BPO"), ("PK", "BPO")]
CONTROLS = ("ref", "empty", "rewired", "clean", "randrm", "noprof", "nolabel")
CACHE_VERSION = 1
IDENTITY_BINS = ((0.0, 0.3, "< 30%"), (0.3, 0.6, "30-60%"), (0.6, 1.01, ">= 60%"))
MIN_SPECIES = 30  # evaluation proteins over the BPO cells; rarer species are pooled as "other species"
log = logging.getLogger("paper_review")

NAMES = {**PD.NAMES,
         "c_gnn_ref": "GNN-res/lin, rerun", "c_gnn_empty": "GNN-res/lin, no graph", "c_gnn_rewired": "GNN-res/lin, rewired graph",
         "c_gnn_clean": "GNN-res/lin, no database/text mining", "c_gnn_randrm": "GNN-res/lin, random edges removed",
         "c_gnn_noprof": "GNN-res/lin, no shared-partner relation", "c_gnn_nolabel": "GNN-res/lin, no neighbour-label term",
         "c_mlp_ref": "MLP, rerun", "c_mlp_esm2": "MLP on ESM-2", "c_gnn_ref_esm2": "GNN-res/lin on ESM-2",
         "fuse_dgz": "fusion + DeepGOZero", "fuse_all_dgz": "fusion + non-exp. + DeepGOZero"}  # fmt: skip
for _v in CONTROLS:
    NAMES[f"fuse_c_gnn_{_v}"] = f"fusion + {NAMES[f'c_gnn_{_v}']}"
    NAMES[f"fuse_all_c_gnn_{_v}"] = f"fusion + non-exp. + {NAMES[f'c_gnn_{_v}']}"

REVIEW_CONTRASTS = [  # (a, b, what a - b measures)
    ("c_gnn_ref", "c_gnn_empty", "M6: the graph, with architecture and training held fixed"),
    ("c_gnn_ref", "c_gnn_rewired", "M6: real neighbours against a degree-preserving random graph"),
    ("c_gnn_rewired", "c_gnn_empty", "a random graph with the same degrees against no graph"),
    ("c_gnn_empty", "mlp", "the GNN architecture without a graph against the MLP"),
    ("c_gnn_ref", "c_gnn_clean", "S3: STRING's database and text-mining channels"),
    ("c_gnn_ref", "c_gnn_randrm", "S3: as many random edges removed as the clean graph loses"),
    ("c_gnn_randrm", "c_gnn_clean", "S3: which edges (database/text mining against random), same count"),
    ("c_gnn_ref", "c_gnn_noprof", "the shared-partner relation"),
    ("c_gnn_ref", "c_gnn_nolabel", "the neighbour-label term"),
    ("c_gnn_ref", "gnn", "S9: rerun against the frozen GNN (run-to-run)"),
    ("c_gnn_ref", "c_mlp_ref", "primary 1 from the reruns"),
    ("c_mlp_ref", "mlp", "MLP rerun against the frozen MLP"),
    ("fuse_c_gnn_ref", "fuse_seq", "primary 2 with the rerun GNN"),
    ("fuse_c_gnn_ref", "fuse_c_gnn_empty", "S2/M6 in the fusion: the graph, fourth component held fixed"),
    ("fuse_c_gnn_ref", "fuse_c_gnn_rewired", "in the fusion: real against rewired neighbours"),
    ("fuse_c_gnn_ref", "fuse_c_gnn_clean", "in the fusion: database and text-mining channels"),
    ("fuse_c_gnn_empty", "fuse_seq", "S2: a fourth component without a network"),
    ("fuse_dgz", "fuse_seq", "S2: DeepGOZero (no network) as the fourth component"),
    ("fuse_gnn", "fuse_dgz", "S2: the GNN against a non-network fourth component"),
    ("fuse_all_c_gnn_ref", "fuse_all_c_gnn_empty", "with non-exp.: the graph, fourth component held fixed"),
    ("fuse_all_c_gnn_ref", "fuse_all_c_gnn_clean", "with non-exp.: database and text-mining channels"),
    ("fuse_all_c_gnn_empty", "fuse_all", "with non-exp.: a fourth component without a network"),
    ("fuse_all_gnn", "fuse_all_dgz", "with non-exp.: the GNN against DeepGOZero as the fourth component"),
    ("c_gnn_ref_esm2", "c_mlp_esm2", "M1: primary 1 with ESM-2 features"),
    ("c_mlp_esm2", "mlp", "M1: ESM-2 against ProtT5 in the MLP"),
    ("c_gnn_ref_esm2", "c_gnn_ref", "M1: ESM-2 against ProtT5 in the GNN"),
]
FAMILY = [  # the secondary BPO family of the paper (S5); the two primary contrasts are not in it
    ("fuse_all_gnn", "fuse_all"), ("net_full", "mlp"), ("fuse_net", "fuse_seq"), ("fuse_gnn", "fuse_net"),
    ("k5_gnn_att", "gnn"), ("gnn_go", "k5_gnn_att"), ("k5_deepgraphgo_all", "k5_interpro_only_gcn0"),
    ("k5_deepgraphgo_all", "k5_deepgraphgo_clean"), ("k5_deepgraphgo_all", "gnn"), ("stack", "fuse_gnn"), ("stack_all", "fuse_all_gnn"),
    ("c_gnn_ref", "c_gnn_empty"), ("c_gnn_ref", "c_gnn_rewired"), ("c_gnn_ref", "c_gnn_clean"), ("c_gnn_randrm", "c_gnn_clean"),
    ("c_gnn_ref", "c_gnn_noprof"), ("c_gnn_ref", "c_gnn_nolabel"), ("fuse_c_gnn_ref", "fuse_c_gnn_empty"),
]  # fmt: skip
DOD_CONTRASTS = [("gnn", "mlp"), ("fuse_gnn", "fuse_seq"), ("fuse_all_gnn", "fuse_all"), ("c_gnn_ref", "c_gnn_empty"),
                 ("c_gnn_ref", "c_gnn_rewired"), ("c_gnn_ref", "c_gnn_clean")]  # fmt: skip
DOD_PAIRS = [(("LK", "BPO"), ("NK", "BPO"), "H3: LK - NK in BPO"), (("NK", "BPO"), ("NK", "MFO"), "H1: BPO - MFO in NK"),
             (("NK", "BPO"), ("NK", "CCO"), "H1: BPO - CCO in NK"), (("LK", "BPO"), ("LK", "MFO"), "H1: BPO - MFO in LK"),
             (("LK", "BPO"), ("LK", "CCO"), "H1: BPO - CCO in LK")]  # fmt: skip
GROUP_MODELS = {"mlp", "gnn", "fuse_seq", "fuse_gnn", "fuse_all", "fuse_all_gnn", "c_mlp_ref", "c_gnn_ref", "c_gnn_empty", "c_gnn_rewired",
                "c_gnn_clean", "c_gnn_randrm", "fuse_c_gnn_ref", "fuse_c_gnn_empty"}  # fmt: skip
SEED_PAIRS = [("c_gnn_ref", "c_mlp_ref"), ("c_gnn_ref", "c_gnn_empty")]
FIG_ROWS = [  # (a, b, label, accent) top to bottom
    ("gnn", "mlp", "GNN − MLP", True),
    ("fuse_gnn", "fuse_seq", "Fusion + GNN − fusion", True),
    ("fuse_all_gnn", "fuse_all", "With IEA: fusion + GNN − fusion", True),
    ("c_gnn_ref", "c_gnn_empty", "GNN − same model, no graph", True),
    ("c_gnn_ref", "c_gnn_rewired", "GNN − same model, rewired graph", True),
    ("c_gnn_ref", "c_gnn_clean", "GNN − no database/text mining", False),
    ("c_gnn_randrm", "c_gnn_clean", "Random − database/text edges removed", False),
    ("fuse_gnn", "fuse_net", "GNN − label propagation, in fusion", False),
    ("net_full", "mlp", "Label propagation − MLP", False),
    ("k5_gnn_att", "gnn", "Attention − residual messages", False),
    ("gnn_go", "k5_gnn_att", "GO-term head − linear head", False),
    ("k5_deepgraphgo_all", "k5_interpro_only_gcn0", "DeepGraphGO: with − without graph", False),
    ("k5_deepgraphgo_all", "k5_deepgraphgo_clean", "DeepGraphGO: all − no curated/text", False),
    ("stack", "fuse_gnn", "Stacker − fusion + GNN", False),
]
TABLE_ROWS = ["mlp", "net_full", "gnn", "k5_gnn_att", "gnn_go", "c_gnn_empty", "c_gnn_rewired", "c_gnn_clean", "k5_deepgraphgo_all",
              "k5_deepgozero", "fuse_seq", "fuse_gnn", "fuse_all", "fuse_all_gnn", "stack", "stack_all"]  # fmt: skip


def rel(f: Path) -> str:
    try:
        return str(f.relative_to(ROOT))
    except ValueError:
        return str(f)


def name_of(m: str) -> str:
    base, _, seed = m.partition("@")
    return NAMES.get(base, base) + (f" ({seed})" if seed else "")


def save(df: pd.DataFrame, name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / name
    df.to_csv(f, sep="\t", index=False, float_format="%.6g")
    log.info("wrote %s (%d rows)", rel(f), len(df))
    return f


def log_look(what: str) -> None:
    RC.mkdir(parents=True, exist_ok=True)
    with open(RC / "final_runs.log", "a") as f:
        f.write(f"{dt.datetime.now().isoformat(timespec='seconds')}\tpaper_review\t{what} (rescoring of saved prediction files, no new configuration)\n")


# ----------------------------------------------------------------------------------------------------------------- models
def model_files() -> dict[str, Path]:
    """model id -> prediction file: paper_data's models, the controls (c_*), their per-seed files (c_*@s<k>) and the new fusions."""
    files = {m: d / "predictions.tsv" for m, d in PD.prediction_dirs().items()}
    for kind in ("gnn", "mlp"):
        for d in sorted((RC / kind).glob("*/")) if (RC / kind).exists() else []:
            if (d / "predictions.tsv").exists():
                files[f"c_{d.name}"] = d / "predictions.tsv"
            for f in sorted(d.glob("predictions_seed*.tsv")):
                files[f"c_{d.name}@s{f.stem.removeprefix('predictions_seed')}"] = f
    for d in sorted((RC / "fusion").glob("*/")) if (RC / "fusion").exists() else []:
        if (d / "predictions.tsv").exists():
            files[d.name] = d / "predictions.tsv"
    return files


def evaluator_value(pred: Path, setting: str, aspect: str) -> float:
    if pred.name != "predictions.tsv":
        return float("nan")
    from cafa5stack import report

    return report.evaluator_value(pred.parent, setting, aspect)


# ----------------------------------------------------------------------------------------------------------------- gnncheck
def fusion_inputs(base: str) -> list[Path]:
    from cafa5.reproduce import find

    comp = [R5 / "mlp" / "mlp_prott5_taxon" / "predictions.tsv", find("blast_CAFA5"), find("prott5_cosine_3")]
    return comp + ([find("all_evidence")] if base == "all" else [])


_INDEX: dict = {}
_COMPONENTS: dict[Path, tuple[np.ndarray, np.ndarray]] = {}


def fusion_index():
    """(proteins, terms, term_aspect) exactly as cafa5.fuse.main builds them (built once)."""
    if not _INDEX:
        from cafa5 import EVAL
        from cafa5.fuse import ASPECT_CODE
        from cafa5.naive import eval_proteins
        from cafa5.ontology import GoGraph

        go = GoGraph(EVAL / "go-basic.obo")
        _INDEX.update(proteins=pd.Index(sorted(eval_proteins())), terms=pd.Index(go.ids),
                      term_aspect=np.array([ASPECT_CODE.get(x, -1) for x in go.aspect], dtype=np.int64))  # fmt: skip
    return _INDEX["proteins"], _INDEX["terms"], _INDEX["term_aspect"]


def component(f: Path, keep: bool = False):
    """(keys, scores) of a prediction file; ``keep``: held in memory for the next fusion (the shared base components)."""
    from cafa5.fuse import read_scores

    if f in _COMPONENTS:
        return _COMPONENTS[f]
    proteins, terms, _ = fusion_index()
    c = read_scores(f, proteins, terms)
    if keep:
        _COMPONENTS[f] = c
    return c


def fuse_files(paths: list[Path], keep_first: int = 0):
    """Mean fusion of the files (cafa5.fuse.fuse); the first ``keep_first`` files stay in memory for the next call."""
    from cafa5.fuse import fuse

    proteins, terms, term_aspect = fusion_index()
    comps = [component(f, keep=i < keep_first) for i, f in enumerate(paths)]
    p, t, s = fuse(comps, len(terms), term_aspect)
    return p, t, s, proteins, terms


def compare_to_file(p, t, s, proteins, terms, stored: Path) -> dict:
    from cafa5.fuse import read_scores

    k_new = p.astype(np.int64) * len(terms) + t
    k_old, s_old = read_scores(stored, proteins, terms)
    o1, o2 = np.argsort(k_new), np.argsort(k_old)
    k_new, s_new, k_old, s_old = k_new[o1], s[o1], k_old[o2], s_old[o2]
    same_keys = len(k_new) == len(k_old) and bool(np.array_equal(k_new, k_old))
    common = np.intersect1d(k_new, k_old, assume_unique=False)
    i_new, i_old = np.searchsorted(k_new, common), np.searchsorted(k_old, common)
    diff = np.abs(s_new[i_new] - s_old[i_old]) if len(common) else np.zeros(0)
    return {"rows_rebuilt": len(k_new), "rows_stored": len(k_old), "same_rows": same_keys, "common_rows": len(common),
            "max_score_diff": float(diff.max()) if len(diff) else 0.0, "rows_score_differs": int((diff > 5e-4).sum())}  # fmt: skip


def step_gnncheck(a, cells) -> None:
    from cafa5stack import metrics, report

    OUT.mkdir(parents=True, exist_ok=True)
    g = R5 / "gnn" / "gnn_string"
    pred = g / "predictions.tsv"
    L = ["# Which GNN file the results belong to (review S9)", "", f"Written {dt.datetime.now():%Y-%m-%d %H:%M} by paper_review.py.", ""]
    if not pred.exists():
        (OUT / "gnn_check.md").write_text("\n".join([*L, "No reports/cafa5/gnn/gnn_string/predictions.tsv."]) + "\n")
        return
    when = lambda f: dt.datetime.fromtimestamp(f.stat().st_mtime).isoformat(timespec="seconds") if f.exists() else "missing"  # noqa: E731
    md5 = hashlib.md5()
    with open(pred, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            md5.update(chunk)
    L += ["## Files", "", f"- GNN predictions: {when(pred)}, {pred.stat().st_size} bytes, md5 {md5.hexdigest()}",
          f"- GNN cells.tsv (evaluator): {when(g / 'cells.tsv')}"]  # fmt: skip
    for st in ("NK", "LK", "PK"):
        L.append(f"- evaluator output {st}: {when(g / 'eval' / st / 'evaluation_best_f_w.tsv')}")
    for v in ("fuse_gnn", "fuse_all_gnn"):
        L.append(f"- {v} predictions: {when(R5 / 'fusion' / v / 'predictions.tsv')}")
    lf = R5 / "final_runs.log"
    if lf.exists():
        lines = [x for x in lf.read_text().splitlines() if "\tgnn_string" in x or "\tfuse_gnn" in x or "\tfuse_all_gnn" in x]
        L += ["", "## final_runs.log lines of the GNN and its fusions", "", "```", *lines, "```"]
    L += ["", "## Did the fusions use this GNN file?", ""]
    verdicts = []
    for v, base in (("fuse_gnn", "seq"), ("fuse_all_gnn", "all")):
        stored = R5 / "fusion" / v / "predictions.tsv"
        if not stored.exists():
            continue
        p, t, s, proteins, terms = fuse_files([*fusion_inputs(base), pred], keep_first=len(fusion_inputs(base)))
        c = compare_to_file(p, t, s, proteins, terms, stored)
        same = c["same_rows"] and c["rows_score_differs"] == 0
        verdicts.append(same)
        L.append(f"- {v}: rebuilt from today's files {'equals' if same else 'DIFFERS FROM'} the stored fusion ({json.dumps(c)})")
        del p, t, s
    L += ["", "## Does the evaluator's cells.tsv belong to this file?", ""]
    cn = report.model_counts(pred, cells)
    worst = 0.0
    for c in ALL_CELLS:
        ours, ev = metrics.wfmax(cn[c]), report.evaluator_value(g, *c)
        worst = max(worst, abs(ours - ev)) if np.isfinite(ev) else worst
        L.append(f"- {c[0]} {c[1]}: {ours:.5f} recomputed, {ev:.5f} evaluator, difference {ours - ev:+.5f}")
    L += ["", "## Verdict", ""]
    L.append("- The fusions " + ("were built from this GNN file." if verdicts and all(verdicts) else
                                 "were NOT built from this GNN file (or could not be rebuilt): rerun cafa5.fuse, or use the rerun GNN."))  # fmt: skip
    L.append("- The evaluator's numbers " + ("belong to this file (largest difference %.5f)." % worst if worst <= 2e-4 else
                                             "do NOT belong to this file (largest difference %.5f): score it again with "
                                             "`python -m cafa5.evaluate --pred reports/cafa5/gnn/gnn_string/predictions.tsv "
                                             "--out reports/cafa5/gnn/gnn_string/eval` (one logged look)." % worst))  # fmt: skip
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "gnn_check.md").write_text("\n".join(L) + "\n")
    log.info("wrote %s", rel(OUT / "gnn_check.md"))


# ----------------------------------------------------------------------------------------------------------------- fusions
def planned_fusions(files: dict[str, Path]) -> dict[str, tuple[str, Path]]:
    plan = {}
    for v in CONTROLS:
        m = f"c_gnn_{v}"
        if m in files:
            plan[f"fuse_c_gnn_{v}"] = ("seq", files[m])
            plan[f"fuse_all_c_gnn_{v}"] = ("all", files[m])
    if "k5_deepgozero" in files:
        plan["fuse_dgz"] = ("seq", files["k5_deepgozero"])
        plan["fuse_all_dgz"] = ("all", files["k5_deepgozero"])
    return plan


def step_fusions(a) -> None:
    from cafa5.fuse import write_fused

    plan = planned_fusions(model_files())
    if not plan:
        log.info("fusions: no control GNN or DeepGOZero predictions yet")
        return
    for name, (base, extra) in plan.items():
        out = RC / "fusion" / name
        pred = out / "predictions.tsv"
        inputs = [*fusion_inputs(base), extra]
        if pred.exists() and not a.refuse and pred.stat().st_mtime > max(f.stat().st_mtime for f in inputs):
            log.info("%s: up to date", name)
            continue
        out.mkdir(parents=True, exist_ok=True)
        p, t, s, proteins, terms = fuse_files(inputs, keep_first=len(inputs) - 1)
        write_fused(pred, p, t, s, proteins, terms)
        (out / "components.txt").write_text("\n".join(rel(f) for f in inputs) + "\n")
        log.info("%s: %d rows from %s", name, len(p), [f.parent.name for f in inputs])


# ----------------------------------------------------------------------------------------------------------------- similarity
def write_fasta(path: Path, seqs: dict[str, str], keep: list[str]) -> int:
    n = 0
    with open(path, "w") as f:
        for acc in keep:
            if acc in seqs:
                f.write(f">{acc}\n{seqs[acc]}\n")
                n += 1
    return n


def identity_bin(x: float) -> str:
    if not np.isfinite(x):
        return "no hit"
    for lo, hi, lab in IDENTITY_BINS:
        if lo <= x < hi:
            return lab
    return IDENTITY_BINS[-1][2]


def best_identity(hits: pd.DataFrame, annotated: set[str]) -> pd.Series:
    """Best identity per evaluation protein (``q``) among training targets (``t``) annotated in the aspect, never itself."""
    h = hits[(hits["q"] != hits["t"]) & hits["t"].isin(annotated)]
    return h.groupby("q")["fident"].max()


def step_similarity(a) -> None:
    import scipy.sparse as sp

    from cafa5.data import PROCESSED
    from cafa5.embed import KAGGLE, read_fasta_seqs
    from cafa5.naive import eval_proteins

    m8 = CACHE / "mmseqs_eval_vs_train.m8"
    ev = eval_proteins()
    if not m8.exists():
        if shutil.which("mmseqs") is None:
            log.error("similarity: mmseqs is not on the PATH (conda install -c bioconda mmseqs2); step skipped")
            return
        CACHE.mkdir(parents=True, exist_ok=True)
        tmp = CACHE / "mmseqs_tmp"
        tmp.mkdir(exist_ok=True)
        train = read_fasta_seqs(KAGGLE / "train_sequences.fasta")
        test = {**read_fasta_seqs(KAGGLE / "testsuperset.fasta"), **train}
        q, t = tmp / "eval.fasta", tmp / "train.fasta"
        nq = write_fasta(q, test, ev)
        nt = write_fasta(t, train, list(train))
        log.info("mmseqs easy-search: %d evaluation against %d training sequences", nq, nt)
        subprocess.run(["mmseqs", "easy-search", str(q), str(t), str(m8.with_suffix(".part")), str(tmp / "work"),
                        "--format-output", "query,target,fident,alnlen,qlen,evalue,bits", "-e", "1e-3", "-s", "7.5",
                        "--max-seqs", "500", "--threads", str(a.cpus), "-v", "1"], check=True)  # fmt: skip
        m8.with_suffix(".part").rename(m8)
        shutil.rmtree(tmp, ignore_errors=True)
    hits = pd.read_csv(m8, sep="\t", header=None, names=["q", "t", "fident", "alnlen", "qlen", "evalue", "bits"],
                       dtype={"q": str, "t": str})  # fmt: skip
    proteins = pd.read_parquet(PROCESSED / "proteins.parquet")
    train = proteins.is_train.to_numpy()
    out = pd.DataFrame({"accession": ev})
    for asp in ASPECTS:
        y = sp.load_npz(PROCESSED / f"labels_{asp}.npz").tocsr()
        annotated = set(proteins.accession[(np.diff(y.indptr) > 0) & train])
        best = best_identity(hits, annotated)
        out[f"identity_{asp}"] = out.accession.map(best)
        out[f"bin_{asp}"] = out[f"identity_{asp}"].map(identity_bin)
    save(out, "similarity.tsv")


# ----------------------------------------------------------------------------------------------------------------- report
def make_groups(ctx, cells) -> dict[str, dict[str, str]]:
    from cafa5 import string_net as sn

    groups: dict[str, dict[str, str]] = {}
    if getattr(ctx, "has_net", None) is not None:
        groups["network"] = {p: ("with network" if ctx.has_net[ctx.row[p]] else "without network") for p in ctx.ev}
    taxa = sn.protein_taxa()
    tax_of = dict(zip(taxa.accession, taxa.taxon.astype(int), strict=True))
    in_bpo = set().union(*(cells[c].proteins for c in BPO))
    counts = pd.Series([tax_of.get(p, 0) for p in in_bpo]).value_counts()
    big = set(counts[counts >= MIN_SPECIES].index) - {0}
    names = PD.read_names(big)
    groups["species"] = {p: (names.get(tax_of.get(p, 0), f"taxon {tax_of.get(p, 0)}") if tax_of.get(p, 0) in big else "other species")
                         for p in ctx.ev}  # fmt: skip
    sf = OUT / "similarity.tsv"
    if sf.exists():
        s = pd.read_csv(sf, sep="\t")
        for asp in ASPECTS:
            groups[f"identity_{asp}"] = dict(zip(s.accession, s[f"bin_{asp}"], strict=True))
    return groups


def applies(group: str, cell) -> bool:
    return not group.startswith("identity_") or group == f"identity_{cell[1]}"


def score(m: str, pred: Path, cells: dict, weights: dict, groups: dict, boot: bool = True) -> dict:
    """paper_data.score_model for a prediction file (also per-seed files), groups only in the cells they apply to."""
    from cafa5stack import metrics, report

    cn_all = report.model_counts(pred, cells)
    res = {"cells": {}, "groups": {}}
    for c in ALL_CELLS:
        cn, w = cn_all[c], weights[c]
        point = metrics.wfmax(cn)
        k = PD.tau_index(cn)
        ev = evaluator_value(pred, *c)
        res["cells"][c] = {"point": point, "boot": metrics.bootstrap(cn, w) if boot else None, "tau": float(metrics.TAU[k]),
                           "evaluator": ev, "agrees": bool(np.isnan(ev) or abs(ev - point) <= PD.TOL), "n": len(cn.proteins)}  # fmt: skip
        for g, lab_of in groups.items():
            if not applies(g, c):
                continue
            labels = np.array([lab_of.get(p, "not grouped") for p in cn.proteins], dtype=object)
            for lab in sorted(set(labels)):
                keep = labels == lab
                n = int(keep.sum())
                entry = {"n": n, "point": np.nan, "boot": None, "point_fixed": np.nan, "boot_fixed": None}
                if n > PD.MIN_GROUP:
                    sub, wk = report.subset(cn, keep), np.ascontiguousarray(w[:, keep])
                    b_max, b_fix = PD.boot_both(sub, wk, k)
                    entry.update(point=metrics.wfmax(sub), boot=b_max, point_fixed=PD.point_fixed(sub, k), boot_fixed=b_fix)
                res["groups"].setdefault((g, lab), {})[c] = entry
    return res


def needed_models(files: dict[str, Path]) -> list[str]:
    want = set(GROUP_MODELS) | set(TABLE_ROWS)
    for a_, b_, _ in [*PD.CONTRASTS, *REVIEW_CONTRASTS]:
        want |= {a_, b_}
    for a_, b_ in FAMILY + DOD_CONTRASTS:
        want |= {a_, b_}
    for a_, b_, _, _ in FIG_ROWS:
        want |= {a_, b_}
    want |= {m for m in files if "@" in m}
    return [m for m in files if m in want]


def cached_score(a, m: str, pred: Path, cells, weights, groups, meta_base: dict) -> dict:
    seed_file = "@" in m
    g_use = {} if seed_file or m.split("@")[0] not in GROUP_MODELS else groups
    ev_cells = pred.parent / "cells.tsv"
    meta = {**meta_base, "groups": PD.groups_digest(g_use), "pred": [pred.stat().st_size, int(pred.stat().st_mtime)],
            "evaluator": int(ev_cells.stat().st_mtime) if ev_cells.exists() and not seed_file else 0, "boot_on": not seed_file}  # fmt: skip
    digest = hashlib.md5(json.dumps(meta, sort_keys=True).encode()).hexdigest()
    cf = CACHE / f"{m.replace('@', '_at_')}.pkl"
    if cf.exists() and not (a.rescore and a.models and m in a.models):
        with open(cf, "rb") as fh:
            old, res = pickle.load(fh)
        if old == digest:
            log.info("%s: cached", m)
            return res
    log.info("scoring %s", m)
    res = score(m, pred, cells, weights, g_use, boot=not seed_file)
    CACHE.mkdir(parents=True, exist_ok=True)
    with open(cf, "wb") as fh:
        pickle.dump((digest, res), fh)
    return res


def pair_rows(results: dict, contrasts) -> list[dict]:
    rows = []
    for a_, b_, what in contrasts:
        if a_ not in results or b_ not in results:
            continue
        ra, rb = results[a_], results[b_]
        keys = [None, *sorted(set(ra["groups"]) & set(rb["groups"]))]
        for key in keys:
            sa, sb = PD.series(ra, key), PD.series(rb, key)
            fa, fb = (PD.series(ra, key, True), PD.series(rb, key, True)) if key else (sa, sb)
            for c in [*ALL_CELLS, "ranking"]:
                (pa, ba, n), (pb, bb, _) = sa[c], sb[c]
                if not (np.isfinite(pa) and np.isfinite(pb)) or ba is None or bb is None:
                    continue
                dlt = ba - bb
                lo, hi = PD.interval(dlt)
                (qa, qba, _), (qb, qbb, _) = fa[c], fb[c]
                flo, fhi = PD.interval(qba - qbb) if qba is not None and qbb is not None else (np.nan, np.nan)
                rows.append({"a": a_, "b": b_, "contrast": what, "group": "all proteins" if key is None else f"{key[0]}: {key[1]}",
                             "cell": PD.cell_name(c), "n": n, "diff": pa - pb, "lo": lo, "hi": hi, "p_not_better": float((dlt <= 0).mean()),
                             "diff_own_threshold": qa - qb, "lo_own_threshold": flo, "hi_own_threshold": fhi})  # fmt: skip
    return rows


def boot_p(d: np.ndarray) -> float:
    """Two-sided bootstrap p: twice the smaller tail beyond 0, at most 1 (inverts the percentile interval)."""
    return float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))


def holm(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (m - i) * p[j]))
        adj[j] = run
    return adj


def maxt(points: np.ndarray, samples: np.ndarray, level: float = 0.95) -> tuple[np.ndarray, np.ndarray, float]:
    """Simultaneous intervals for K differences: point -/+ c * se, c = the ``level`` quantile of max_k |sample_k - point_k| / se_k."""
    se = samples.std(axis=0, ddof=1)
    se = np.where(se > 0, se, np.nan)
    t = np.nanmax(np.abs(samples - points[None, :]) / se[None, :], axis=1)
    c = float(np.quantile(t, level))
    return points - c * se, points + c * se, c


def family_rows(results: dict) -> list[dict]:
    members = []
    for a_, b_ in FAMILY:
        if a_ not in results or b_ not in results:
            continue
        for c in BPO:
            ea, eb = results[a_]["cells"][c], results[b_]["cells"][c]
            if ea["boot"] is None or eb["boot"] is None or not (ea["agrees"] and eb["agrees"]):
                continue
            members.append((a_, b_, c, ea["point"] - eb["point"], ea["boot"] - eb["boot"]))
    if not members:
        return []
    pts = np.array([m[3] for m in members])
    samp = np.stack([m[4] for m in members], axis=1)
    lo, hi, crit = maxt(pts, samp)
    ps = np.array([boot_p(m[4]) for m in members])
    adj = holm(ps)
    return [{"a": m[0], "b": m[1], "cell": PD.cell_name(m[2]), "diff": m[3], "lo": PD.interval(m[4])[0], "hi": PD.interval(m[4])[1],
             "p": ps[i], "p_holm": adj[i], "lo_simultaneous": lo[i], "hi_simultaneous": hi[i], "maxt_critical": crit,
             "family_size": len(members)} for i, m in enumerate(members)]  # fmt: skip


def dod_rows(results: dict) -> list[dict]:
    rows = []
    for a_, b_ in DOD_CONTRASTS:
        if a_ not in results or b_ not in results:
            continue
        ra, rb = results[a_]["cells"], results[b_]["cells"]
        for c1, c2, what in DOD_PAIRS:
            if any(r[c]["boot"] is None for r in (ra, rb) for c in (c1, c2)):
                continue
            d1 = ra[c1]["boot"] - rb[c1]["boot"]
            d2 = ra[c2]["boot"] - rb[c2]["boot"]
            dd = d1 - d2
            lo, hi = PD.interval(dd)
            rows.append({"a": a_, "b": b_, "test": what, "cell_1": PD.cell_name(c1), "cell_2": PD.cell_name(c2),
                         "diff_1": ra[c1]["point"] - rb[c1]["point"], "diff_2": ra[c2]["point"] - rb[c2]["point"],
                         "difference": (ra[c1]["point"] - rb[c1]["point"]) - (ra[c2]["point"] - rb[c2]["point"]),
                         "lo": lo, "hi": hi, "p": boot_p(dd)})  # fmt: skip
    return rows


def seed_tables(results: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, drows = [], []
    bases = sorted({m.split("@")[0] for m in results if "@" in m})
    pts = {}
    for b in bases:
        seeds = sorted(m for m in results if m.startswith(b + "@"))
        for c in [*ALL_CELLS, "ranking"]:
            v = []
            for m in seeds:
                if c == "ranking":
                    v.append(float(np.mean([results[m]["cells"][x]["point"] for x in RANK_CELLS])))
                else:
                    v.append(results[m]["cells"][c]["point"])
            pts[(b, c)] = dict(zip(seeds, v, strict=True))
            avg = results.get(b, {}).get("cells", {}).get(c, {}).get("point", np.nan) if c != "ranking" else (
                float(np.mean([results[b]["cells"][x]["point"] for x in RANK_CELLS])) if b in results else np.nan)  # fmt: skip
            rows.append({"model": b, "cell": PD.cell_name(c), "seeds": len(v), "mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else np.nan,
                         "min": float(np.min(v)), "max": float(np.max(v)), "seed_average_model": avg})  # fmt: skip
    for a_, b_ in SEED_PAIRS:
        for c in [*ALL_CELLS, "ranking"]:
            pa, pb = pts.get((a_, c)), pts.get((b_, c))
            if not pa or not pb:
                continue
            ks = sorted({m.split("@")[1] for m in pa} & {m.split("@")[1] for m in pb})
            d = [pa[f"{a_}@{k}"] - pb[f"{b_}@{k}"] for k in ks]
            if d:
                drows.append({"a": a_, "b": b_, "cell": PD.cell_name(c), "seeds": len(d), "mean_diff": float(np.mean(d)),
                              "sd_diff": float(np.std(d, ddof=1)) if len(d) > 1 else np.nan, "min_diff": float(np.min(d)), "max_diff": float(np.max(d))})  # fmt: skip
    return pd.DataFrame(rows), pd.DataFrame(drows)


def species_network(groups: dict, cells: dict) -> pd.DataFrame:
    if "network" not in groups:
        return pd.DataFrame()
    rows = []
    for c in BPO:
        for p in cells[c].proteins:
            rows.append({"cell": PD.cell_name(c), "species": groups["species"].get(p, "other species"), "network": groups["network"].get(p, "?")})
    d = pd.DataFrame(rows)
    t = d.groupby(["cell", "species", "network"]).size().unstack("network", fill_value=0).reset_index()
    for col in ("with network", "without network"):
        if col not in t:
            t[col] = 0
    t["share_without"] = t["without network"] / (t["with network"] + t["without network"])
    return t.sort_values(["cell", "without network"], ascending=[True, False])


def step_report(a, ctx, cells) -> dict:
    files = model_files()
    models = needed_models(files)
    if a.models:
        models = [m for m in models if m in a.models or (CACHE / f"{m.replace('@', '_at_')}.pkl").exists()]
    weights = PD.make_weights(cells, a.boot, a.seed, a.resample)
    groups = make_groups(ctx, cells)
    meta_base = {"version": CACHE_VERSION, "boot": a.boot, "seed": a.seed, "resample": a.resample,
                 "cells": hashlib.md5("|".join(",".join(cells[c].proteins) for c in ALL_CELLS).encode()).hexdigest()}  # fmt: skip
    results = {m: cached_score(a, m, files[m], cells, weights, groups, meta_base) for m in models}
    cell_rows = []
    for m, res in results.items():
        for c in ALL_CELLS:
            e = res["cells"][c]
            lo, hi = PD.interval(e["boot"]) if e["agrees"] else (np.nan, np.nan)
            cell_rows.append({"model": m, "cell": PD.cell_name(c), "wFmax": e["point"], "lo": lo, "hi": hi, "n": e["n"],
                              "threshold": e["tau"], "evaluator": e["evaluator"], "agrees": e["agrees"]})  # fmt: skip
        s = PD.series(res, None)
        lo, hi = PD.interval(s["ranking"][1])
        cell_rows.append({"model": m, "cell": "ranking", "wFmax": s["ranking"][0], "lo": lo, "hi": hi, "n": s["ranking"][2]})
    save(pd.DataFrame(cell_rows), "cells_review.tsv")
    save(pd.DataFrame(pair_rows(results, [*PD.CONTRASTS, *REVIEW_CONTRASTS])), "paired_review.tsv")
    save(pd.DataFrame(dod_rows(results)), "dod.tsv")
    save(pd.DataFrame(family_rows(results)), "family_bpo.tsv")
    seeds, sdiff = seed_tables(results)
    if len(seeds):
        save(seeds, "seeds.tsv")
        save(sdiff, "seed_diffs.tsv")
    sn = species_network(groups, cells)
    if len(sn):
        save(sn, "species_network.tsv")
    if a.resample != "joint":
        log.warning("--resample %s: the differences between cells (dod.tsv) assume joint resampling", a.resample)
    return results


# ----------------------------------------------------------------------------------------------------------------- iea
def tp_matrix(cell, m_full: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """(predicted, true positive) over the cell's toi_ia terms at the model's own Fmax threshold, known terms excluded."""
    from cafa5stack import metrics

    cn = metrics.counts_from_matrix(cell, m_full)
    k = PD.tau_index(cn)
    sub = m_full[:, cell.onto.toi_ia]
    pred = (sub >= metrics.TAU[k]) & ~cell.known
    return pred, pred & cell.gt, k


def weight_of(mask: np.ndarray, w: np.ndarray) -> float:
    return float((mask * w[None, :]).sum())


def step_iea(a, cells) -> None:
    from cafa5stack import metrics

    files = model_files()
    need = ["fuse_seq", "fuse_gnn", "fuse_all", "fuse_all_gnn", "mlp", "gnn", "rel_all_evidence"]
    missing = [m for m in need if m not in files]
    if missing:
        log.warning("iea: missing %s; step skipped", missing)
        return
    keyed = {f"{s}|{x}": cells[(s, x)] for s, x in ALL_CELLS}
    preds = {m: metrics.read_predictions(files[m], keyed) for m in need}
    rows = []
    for s, x in ALL_CELLS:
        cell, key = cells[(s, x)], f"{s}|{x}"
        w = cell.onto.ia[cell.onto.toi_ia]
        iea = metrics.scores_matrix(cell, preds["rel_all_evidence"][key])[:, cell.onto.toi_ia] > 0
        tp, pr = {}, {}
        for m in need[:-1]:
            pr[m], tp[m], _ = tp_matrix(cell, metrics.scores_matrix(cell, preds[m][key]))
        truth = cell.gt & ~cell.known
        base = {"cell": f"{s} {x}", "proteins": len(cell.proteins),
                "truth_in_iea": weight_of(truth & iea, w) / max(weight_of(truth, w), 1e-12)}  # fmt: skip
        for a_, b_ in (("fuse_gnn", "fuse_seq"), ("gnn", "mlp"), ("fuse_all_gnn", "fuse_all")):
            gained, lost = tp[a_] & ~tp[b_], tp[b_] & ~tp[a_]
            rows.append({**base, "a": a_, "b": b_, "gained_weight": weight_of(gained, w), "lost_weight": weight_of(lost, w),
                         "gained_terms": int(gained.sum()), "lost_terms": int(lost.sum()),
                         "gained_in_iea": weight_of(gained & iea, w) / max(weight_of(gained, w), 1e-12),
                         "tp_b_in_iea": weight_of(tp[b_] & iea, w) / max(weight_of(tp[b_], w), 1e-12),
                         "tp_a_in_iea": weight_of(tp[a_] & iea, w) / max(weight_of(tp[a_], w), 1e-12)})  # fmt: skip
        log.info("iea %s %s done", s, x)
    save(pd.DataFrame(rows), "iea_overlap.tsv")


# ----------------------------------------------------------------------------------------------------------------- pkslots
def known_full(cell, known_pairs: pd.DataFrame) -> np.ndarray:
    """(cell proteins x all aspect terms) bool: the terms each protein had at t0, propagated (ancestors included)."""
    from cafa5stack import metrics

    onto = cell.onto
    sel = known_pairs[known_pairs.iloc[:, 0].isin(cell.row)]
    pairs = [(cell.row[p], onto.local(t)) for p, t in zip(sel.iloc[:, 0], sel.iloc[:, 1], strict=True) if onto.local(t) is not None]
    return metrics.propagate_max(metrics.dense_from_pairs(pairs, (len(cell.proteins), len(onto.ids))), onto)


def step_pkslots(a, cells) -> None:
    from cafa5 import EVAL
    from cafa5.evaluate import MAX_TERMS
    from cafa5stack import metrics

    files = model_files()
    models = [m for m in ("mlp", "rel_blast_CAFA5", "rel_prott5_cosine_3", "fuse_seq", "gnn", "fuse_gnn", "net_full", "k5_deepgraphgo_all",
                          "k5_deepgozero", "fuse_all", "fuse_all_gnn", "rel_all_evidence") if m in files]  # fmt: skip
    known_pairs = metrics.read_pairs(EVAL / "known_t0.tsv")
    keyed = {f"PK|{x}": cells[("PK", x)] for x in ASPECTS}
    kf = {x: known_full(cells[("PK", x)], known_pairs) for x in ASPECTS}
    rows = []
    for m in models:
        preds = metrics.read_predictions(files[m], keyed)
        for x in ASPECTS:
            cell = cells[("PK", x)]
            n, k = [], []
            for p, (cols, _) in preds[f"PK|{x}"].items():
                i = cell.row[p]
                cols = np.unique(cols)
                n.append(len(cols))
                k.append(int(kf[x][i, cols].sum()))
            n, k = np.array(n), np.array(k)
            rows.append({"model": m, "cell": f"PK {x}", "proteins_scored": len(cell.proteins), "proteins_predicted": len(n),
                         "mean_terms": float(n.mean()) if len(n) else np.nan, "mean_known_terms": float(k.mean()) if len(n) else np.nan,
                         "share_known": float(k.sum() / max(n.sum(), 1)), "share_at_cap": float((n >= MAX_TERMS).mean()) if len(n) else np.nan,
                         "mean_new_terms": float((n - k).mean()) if len(n) else np.nan})  # fmt: skip
        log.info("pkslots: %s done", m)
    save(pd.DataFrame(rows), "pk_slots.tsv")


# ----------------------------------------------------------------------------------------------------------------- light steps
def read_cells(d: Path) -> pd.DataFrame | None:
    f = d / "cells.tsv"
    return pd.read_csv(f, sep="\t") if f.exists() else None


def step_robust(a) -> None:
    dirs = {m: f.parent for m, f in model_files().items() if "@" not in m}
    rows = []
    for a_, b_, what in [*PD.CONTRASTS[:3], *REVIEW_CONTRASTS]:
        ca, cb = (read_cells(dirs[m]) if m in dirs else None for m in (a_, b_))
        if ca is None or cb is None:
            continue
        mg = ca.merge(cb, on=["setting", "aspect"], suffixes=("_a", "_b"))
        for r in mg.itertuples():
            if r.setting not in ("NK", "LK", "PK"):
                continue
            rows.append({"a": a_, "b": b_, "contrast": what, "cell": f"{r.setting} {r.aspect}", "wFmax_diff": r.wFmax_a - r.wFmax_b,
                         "Fmax_diff": r.Fmax_a - r.Fmax_b, "Smin_b_minus_a": r.Smin_b - r.Smin_a})  # fmt: skip
    if rows:
        save(pd.DataFrame(rows), "robust.tsv")


def all_pairs() -> pd.DataFrame:
    parts = [pd.read_csv(f, sep="\t") for f in (PD.OUT / "paired_all.tsv", OUT / "paired_review.tsv") if f.exists()]
    if not parts:
        return pd.DataFrame()
    p = pd.concat(parts, ignore_index=True)
    return p[p.group == "all proteins"].drop_duplicates(["a", "b", "cell"], keep="last")


def step_figure(a) -> None:
    import matplotlib
    import matplotlib.ticker

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p = all_pairs()
    cols = [("NK BPO", "NK · BP"), ("LK BPO", "LK · BP"), ("PK BPO", "PK · BP"), ("ranking", "Ranking score")]
    if p.empty:  # redraw from the figure's own data of an earlier run, if there is one
        if not (OUT / "fig2_data.tsv").exists():
            log.warning("figure: no paired table yet")
            return
        d = pd.read_csv(OUT / "fig2_data.tsv", sep="\t")
        rows = list(d.drop_duplicates("row").sort_values("row")[["a", "b", "label", "accent"]].itertuples(index=False, name=None))
    else:
        rows = [r for r in FIG_ROWS if ((p.a == r[0]) & (p.b == r[1])).any()]
        data = []
        for i, (a_, b_, lab, acc) in enumerate(rows):
            for c, _ in cols:
                x = p[(p.a == a_) & (p.b == b_) & (p.cell == c)]
                if len(x):
                    data.append({"row": i, "label": lab, "a": a_, "b": b_, "cell": c, "diff": x["diff"].iloc[0], "lo": x.lo.iloc[0], "hi": x.hi.iloc[0], "accent": acc})
        d = pd.DataFrame(data)
        save(d, "fig2_data.tsv")
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, len(cols), figsize=(7.2, 0.32 * len(rows) + 1.0), sharey=True)
    grey, blue = "#9a9a92", "#2f6fd0"
    for ax, (c, title) in zip(axes, cols, strict=True):
        sub = d[d.cell == c]
        for r in sub.itertuples():
            col = blue if r.accent else grey
            ax.plot([r.lo, r.hi], [r.row, r.row], color=col, lw=1.4, solid_capstyle="round", zorder=2)
            ax.plot(r.diff, r.row, "o", color=col, ms=3.2, zorder=3)
        span = d[d.cell != "ranking"] if c != "ranking" else sub  # the BPO panels share one scale (NK, LK, PK compared: H3)
        lo_, hi_ = (min(0.0, np.nanmin(span.lo)), max(0.0, np.nanmax(span.hi))) if len(span) else (-0.05, 0.05)
        pad = 0.08 * (hi_ - lo_ or 0.05)
        ax.set_xlim(lo_ - pad, hi_ + pad)
        ax.axvline(0, color="#555555", lw=0.8, zorder=1)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3, symmetric=False, steps=[1, 2, 5, 10]))
        ax.tick_params(axis="x", labelsize=7)
        ax.set_title(title, fontsize=8)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color="#e5e5e5", lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([r[2] for r in rows])
    axes[0].invert_yaxis()
    fig.supxlabel("Difference in weighted F$_{max}$, A − B (95% paired bootstrap interval; the BP panels share one scale)", fontsize=8)
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"fig2_forest.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    log.info("wrote paper_cafa5/figures/fig2_forest.{pdf,png} (%d rows)", len(rows))


def cells_with_ci() -> pd.DataFrame:
    parts = []
    f = R5 / "report_cells.tsv"
    if f.exists():
        c = pd.read_csv(f, sep="\t")
        c["cell"] = c.setting + " " + c.aspect
        parts.append(c[["model", "cell", "wFmax", "lo", "hi"]])
    f = R5 / "report_ranking.tsv"
    if f.exists():
        r = pd.read_csv(f, sep="\t").rename(columns={"ranking": "wFmax"})
        r["cell"] = "ranking"
        parts.append(r[["model", "cell", "wFmax", "lo", "hi"]])
    f = OUT / "cells_review.tsv"
    if f.exists():
        parts.append(pd.read_csv(f, sep="\t")[["model", "cell", "wFmax", "lo", "hi"]])
    if not parts:
        return pd.DataFrame(columns=["model", "cell", "wFmax", "lo", "hi"])
    return pd.concat(parts, ignore_index=True).drop_duplicates(["model", "cell"], keep="last")


def step_table(a) -> None:
    c = cells_with_ci()
    if c.empty:
        log.warning("table: no cells yet")
        return
    cols = [("NK BPO", "BPO NK"), ("LK BPO", "BPO LK"), ("PK BPO", "BPO PK"), ("ranking", "Ranking score")]
    best = {k: c[c.cell == k].wFmax.max() for k, _ in cols}
    md = ["| Model | " + " | ".join(t for _, t in cols) + " |", "|---|" + "---|" * len(cols)]
    tex = [r"\begin{tabular}{l" + "c" * len(cols) + "}", r"\toprule", "Model & " + " & ".join(t for _, t in cols) + r" \\", r"\midrule"]
    for m in TABLE_ROWS:
        x = c[c.model == m]
        if x.empty:
            continue
        cm, ct = [], []
        for k, _ in cols:
            y = x[x.cell == k]
            if not len(y):
                cm.append("–")
                ct.append("--")
                continue
            v, lo, hi = y.wFmax.iloc[0], y.lo.iloc[0], y.hi.iloc[0]
            b = abs(v - best[k]) < 5e-4
            ci = f" [{lo:.3f}, {hi:.3f}]" if np.isfinite(lo) else ""
            cm.append((f"**{v:.3f}**" if b else f"{v:.3f}") + ci)
            ct.append((rf"\textbf{{{v:.3f}}}" if b else f"{v:.3f}") + (rf" {{\scriptsize [{lo:.3f}, {hi:.3f}]}}" if np.isfinite(lo) else ""))
        md.append(f"| {name_of(m)} | " + " | ".join(cm) + " |")
        tex.append(f"{PD.tex(name_of(m))} & " + " & ".join(ct) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "table1_bpo.md").write_text("\n".join(["Weighted Fmax with 95% paired bootstrap intervals; best per column in bold (ties too).", "", *md]) + "\n")
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / "table1_bpo.tex").write_text("% written by paper_cafa5/paper_review.py; do not edit by hand\n" + "\n".join(tex) + "\n")
    log.info("wrote paper_cafa5/tables/table1_bpo.tex and reports/cafa5/review/table1_bpo.md")


def fmt(v, lo, hi, d: int = 3) -> str:
    if not np.isfinite(v):
        return "–"
    return f"{v:+.{d}f} [{lo:.{d}f}, {hi:.{d}f}]" if np.isfinite(lo) else f"{v:+.{d}f}"


def step_summary(a) -> None:
    L = ["# Review analyses: the numbers of the revision plan", "",
         f"Written by `paper_cafa5/paper_review.py` on {dt.datetime.now():%Y-%m-%d %H:%M}. Differences are A − B in weighted Fmax with "
         "95% paired bootstrap intervals over evaluation proteins (the resamples of paper_data.py).", ""]  # fmt: skip
    p = all_pairs()
    if not p.empty:
        L += ["## Controls of the network gain (items 3, 4, 13)", "", "| A − B | measures | NK BPO | LK BPO | PK BPO | ranking |", "|---|---|---|---|---|---|"]
        for a_, b_, what in REVIEW_CONTRASTS:
            x = p[(p.a == a_) & (p.b == b_)]
            if x.empty:
                continue
            cells = []
            for c in ("NK BPO", "LK BPO", "PK BPO", "ranking"):
                y = x[x.cell == c]
                cells.append(fmt(y["diff"].iloc[0], y.lo.iloc[0], y.hi.iloc[0]) if len(y) else "–")
            L.append(f"| {name_of(a_)} − {name_of(b_)} | {what} | " + " | ".join(cells) + " |")
    gv = RC / "graph_variants.tsv"
    if gv.exists():
        g = pd.read_csv(gv, sep="\t")
        L += ["", "## Graph variants", "", g.to_string(index=False), ""]
    for name, title in (("dod.tsv", "Differences between cells (item 2 / M5: H1 and H3 tested directly)"),
                        ("family_bpo.tsv", "BPO family with Holm-adjusted p and simultaneous intervals (S5)"),
                        ("seed_diffs.tsv", "Seed spread of the differences (item 8 / S4)"),
                        ("iea_overlap.tsv", "Terms the GNN adds that are already non-experimental annotations (item 5 / R3)"),
                        ("pk_slots.tsv", "PK: prediction slots spent on terms known at t0 (item 7 / R9)"),
                        ("species_network.tsv", "Species of the proteins without a network (S1)"),
                        ("robust.tsv", "Unweighted Fmax and Smin (S7)")):  # fmt: skip
        f = OUT / name
        if f.exists():
            d = pd.read_csv(f, sep="\t")
            if name == "robust.tsv":
                d = d[d.cell.str.endswith("BPO")]
            if name == "species_network.tsv":
                d = d.groupby("cell").head(8)
            L += ["", f"## {title}", "", d.round(4).to_string(index=False), ""]
    gc = OUT / "gnn_check.md"
    if gc.exists():
        txt = gc.read_text()
        L += ["", "## GNN file check (item 1 / S9)", "", txt[txt.find("## Verdict") :] if "## Verdict" in txt else txt]
    pr = OUT / "paired_review.tsv"
    if pr.exists():
        q = pd.read_csv(pr, sep="\t")
        s = q[q.group.str.startswith("identity_BPO") & q.cell.isin(["NK BPO", "LK BPO"]) & (q.a == "gnn") & (q.b == "mlp")]
        if len(s):
            L += ["", "## GNN − MLP by sequence identity to the BPO training proteins (item 11 / R8; own threshold)", "", "| group | cell | n | diff [95% CI] |", "|---|---|---|---|"]
            L += [f"| {r.group[len('identity_BPO: '):]} | {r.cell} | {int(r.n)} | {fmt(r.diff_own_threshold, r.lo_own_threshold, r.hi_own_threshold)} |" for r in s.itertuples()]
        s = q[q.group.str.startswith("species: ") & q.cell.isin(["NK BPO", "LK BPO"]) & (q.a == "gnn") & (q.b == "mlp")]
        if len(s):
            L += ["", "## GNN − MLP per species (item 9 / S6; own threshold)", "", "| species | cell | n | diff [95% CI] |", "|---|---|---|---|"]
            L += [f"| {r.group[len('species: '):]} | {r.cell} | {int(r.n)} | {fmt(r.diff_own_threshold, r.lo_own_threshold, r.hi_own_threshold)} |" for r in s.itertuples()]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "REVIEW.md").write_text("\n".join(L) + "\n")
    log.info("wrote %s", rel(OUT / "REVIEW.md"))


# ----------------------------------------------------------------------------------------------------------------- orchestration
def run_heavy(a, steps: list[str]) -> None:
    from cafa5 import EVAL
    from cafa5stack import report

    if "fusions" in steps:
        step_fusions(a)
    if "similarity" in steps:
        step_similarity(a)
    reads_truth = [s for s in ("gnncheck", "report", "iea", "pkslots") if s in steps]
    if reads_truth:
        cells = report.load_cells(EVAL, EVAL / "go-basic.obo")
        log_look(f"steps={','.join(reads_truth)} boot={a.boot} resample={a.resample}")
        if "gnncheck" in steps:
            step_gnncheck(a, cells)
        if "report" in steps:
            step_report(a, PD.build_ctx(a), cells)
        if "iea" in steps:
            step_iea(a, cells)
        if "pkslots" in steps:
            step_pkslots(a, cells)
    for s in LIGHT:
        try:
            globals()[f"step_{s}"](a)
        except Exception as ex:  # noqa: BLE001 - a light step must not lose the heavy results
            log.error("step %s failed: %s", s, ex)


def heavy_args(a, steps: list[str]) -> list[str]:
    args = ["--run", "heavy", "--only", ",".join(steps), "--boot", str(a.boot), "--seed", str(a.seed), "--resample", a.resample,
            "--cpus", str(a.cpus)]  # fmt: skip
    if a.models:
        args += ["--models", *a.models]
    if a.rescore:
        args += ["--rescore"]
    if a.refuse:
        args += ["--refuse"]
    return args


def submit_heavy(a, steps: list[str]) -> str:
    LOGS.mkdir(parents=True, exist_ok=True)
    job = LOGS / f"paper_review_job_{dt.datetime.now():%Y%m%d_%H%M%S}.sh"
    job.write_text("#!/bin/bash\nset -euo pipefail\n" f'. "{ROOT}/scripts/slurm/env.sh"\n'
                   f'exec "${{GOBP_PY:-python}}" "{ROOT}/paper_cafa5/paper_review.py" {shlex.join(heavy_args(a, steps))}\n')  # fmt: skip
    return PD.sbatch(a, [str(job)], "gobp-paper_review")


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", help=f"comma-separated steps of {HEAVY + LIGHT} (default: all)")
    ap.add_argument("--local", action="store_true", help="run the heavy steps in this process")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resample", choices=["joint", "cell"], default="joint")
    ap.add_argument("--models", nargs="+", help="score only these models (others come from the cache)")
    ap.add_argument("--rescore", action="store_true", help="with --models: score them again even if cached")
    ap.add_argument("--refuse", action="store_true", help="rebuild the new fusions even if they look up to date")
    ap.add_argument("--cpus", type=int, default=16)
    ap.add_argument("--mem", default="160G")
    ap.add_argument("--time", default="24:00:00")
    ap.add_argument("--run", choices=["heavy"], help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    steps = [s.strip() for s in a.only.split(",")] if a.only else [*HEAVY, *LIGHT]
    unknown = set(steps) - set(HEAVY + LIGHT)
    if unknown:
        ap.error(f"unknown steps {sorted(unknown)}")
    heavy = [s for s in HEAVY if s in steps]
    light = [s for s in LIGHT if s in steps]
    if a.run == "heavy":
        run_heavy(a, heavy)
        return 0
    env_root = os.environ.get("ROOT")
    if env_root and Path(env_root).resolve() != ROOT:
        log.warning("ROOT=%s in this shell is another folder; this script uses ROOT=%s", env_root, ROOT)
    for s in light:
        try:
            globals()[f"step_{s}"](a)
        except Exception as ex:  # noqa: BLE001
            log.error("step %s failed: %s", s, ex)
    if heavy:
        if a.local:
            run_heavy(a, heavy)
        else:
            res = SimpleNamespace(**vars(a))
            submit_heavy(res, heavy)
            print("When the job has finished: reports/cafa5/review/REVIEW.md, paper_cafa5/figures/fig2_forest.pdf, "
                  "paper_cafa5/tables/table1_bpo.tex; git add reports/cafa5/review paper_cafa5/figures paper_cafa5/tables.")  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
