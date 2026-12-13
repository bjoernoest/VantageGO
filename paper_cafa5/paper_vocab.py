#!/usr/bin/env python
"""Fixed term lists against open-vocabulary prediction on the CAFA5 ground truth (one Slurm job, no training).

    python paper_cafa5/paper_vocab.py                  # submits ONE CPU job (16 CPUs, 160 GB) that does the work below
    python paper_cafa5/paper_vocab.py --dry-run        # prints the sbatch call
    python paper_cafa5/paper_vocab.py --local          # runs it in this process (an interactive node with >= 160 GB)
    python paper_cafa5/paper_vocab.py --local --settings NK LK --models gnn gnn_go     # a subset

The MLP, the STRING GNN and every fusion have one output per GO term with at least ``--min-count`` (5) propagated training
proteins: a fixed term list. The GO-node GNN (``gnn_go``) and DeepGOZero with zero-shot terms (``k5_deepgozero_zero``) can score
any term. This job asks two things of the ground truth that the main tables cannot answer:

1. **truth**: how much of the ground truth lies outside the fixed list, per cell (setting x aspect) and term class
   (``unseen``: no training protein; ``rare``: 1 to min_count-1; ``list``: >= min_count, training counts on the propagated Kaggle
   labels, terms matched by GO id or alt id). Counted over the evaluator's terms of interest with the known terms removed, both
   unweighted and with the IA weights the metric uses; terms with IA 0 are invisible to the weighted F-max, so the share of
   ground truth the metric ignores is reported too. ``recall_ceiling`` is the mean over proteins of the IA share in the list:
   the weighted recall a model that never scores a term outside the list can reach at best.
2. **models**: per model, cell and term class: whether the model scores the true terms at all (``reach``), recall and precision at
   the model's own wF-max threshold (micro, unweighted and IA-weighted), the mean number of terms per protein the raw prediction
   file spends on the class (of the 500 slots), and term-centric average precision: for every term of the class with at least
   one positive protein in the cell, the AP of its scores over the cell's proteins (proteins that already had the term at t0
   are left out), against the prevalence (the AP of a random ranking).

Outputs (small, for git) in ``reports/cafa5/paper_data/``: ``vocab_truth.tsv``, ``vocab_models.tsv``, ``vocab_terms_ap.tsv``
(unseen and rare terms only) and ``vocab_summary.md``. ``paper_cafa5/make_paper.py`` turns them into a table and a figure panel.
The job reads the final ground truth and logs one line in ``reports/cafa5/final_runs.log``; it rescores saved prediction files
and changes no model.
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging
import shlex
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import paper_data as PD  # noqa: E402  (also puts src/ on the path)

log = logging.getLogger("paper_vocab")
ROOT = PD.ROOT
R5 = ROOT / "reports" / "cafa5"
OUT = R5 / "paper_data"
CLASSES = ("unseen", "rare", "list")
DEFAULT_MODELS = (
    "mlp", "gnn", "k5_gnn_att", "gnn_go", "k5_deepgozero", "k5_deepgozero_zero", "k5_deepgraphgo_all",
    "fuse_seq", "fuse_gnn", "fuse_gnn_go", "fuse_all_gnn", "stack_all",
    "rel_all_evidence", "rel_prott5_cosine_3", "rel_blast_CAFA5", "zero_shot",
)  # fmt: skip


# ---------------------------------------------------------------------------------------------------- pieces (tested on toys)
def term_classes(onto, counts: dict[str, int], min_count: int) -> np.ndarray:
    """int8 over ``onto.ids``: 0 unseen, 1 rare, 2 on the list. ``counts``: training proteins per GO id (alt ids resolved here)."""
    c = np.zeros(len(onto.ids), dtype=np.int64)
    for t, n in counts.items():
        j = onto.local(t)
        if j is not None:
            c[j] = max(c[j], int(n))
    return np.where(c == 0, 0, np.where(c < min_count, 1, 2)).astype(np.int8)


def full_truth(cell, gt_pairs: pd.DataFrame, known_pairs: pd.DataFrame | None) -> tuple[np.ndarray, np.ndarray]:
    """(gt, known): bool (cell proteins x onto.toi), propagated like the evaluator, IA-0 terms included."""
    from cafa5stack import metrics

    onto, n = cell.onto, len(cell.proteins)

    def matrix(pairs):
        m = np.zeros((n, len(onto.ids)), dtype=bool)
        if pairs is None:
            return m
        for p, t in zip(pairs.iloc[:, 0], pairs.iloc[:, 1], strict=True):
            i, j = cell.row.get(p), onto.local(t)
            if i is not None and j is not None:
                m[i, j] = True
        return metrics.propagate_max(m, onto)

    return matrix(gt_pairs)[:, onto.toi], matrix(known_pairs)[:, onto.toi]


def truth_rows(cell, gt: np.ndarray, known: np.ndarray, cls_toi: np.ndarray, ia_toi: np.ndarray) -> list[dict]:
    pos = gt & ~known
    w = np.where(ia_toi > 0, ia_toi, 0.0)
    tot_pairs, tot_w = pos.sum(), (pos * w).sum()
    per_prot_w = (pos * w).sum(axis=1)
    rows = []
    for k, name in enumerate(CLASSES):
        sel = cls_toi == k
        pc = pos[:, sel]
        wc = (pc * w[sel]).sum(axis=1)
        share = np.divide(wc, per_prot_w, out=np.zeros_like(wc), where=per_prot_w > 0)
        rows.append({
            "class": name, "proteins": len(cell.proteins), "terms_with_truth": int(pc.any(axis=0).sum()),
            "proteins_with_truth": int(pc.any(axis=1).sum()), "pairs": int(pc.sum()), "pair_share": pc.sum() / max(tot_pairs, 1),
            "pairs_ia0": int(pc[:, ia_toi[sel] <= 0].sum()), "ia_sum": float(wc.sum()), "ia_share": float(wc.sum() / tot_w) if tot_w else 0.0,
            "mean_protein_ia_share": float(share[per_prot_w > 0].mean()) if (per_prot_w > 0).any() else 0.0,
        })  # fmt: skip
    in_list = [r for r in rows if r["class"] == "list"][0]["mean_protein_ia_share"]
    for r in rows:
        r["recall_ceiling"] = in_list
    return rows


def term_ap(y: np.ndarray, s: np.ndarray) -> float:
    """Average precision of scores ``s`` for labels ``y`` (ties ranked together, as sklearn does)."""
    from sklearn.metrics import average_precision_score

    return float(average_precision_score(y, s))


def model_rows(cell, m: np.ndarray, gt: np.ndarray, known: np.ndarray, cls_toi: np.ndarray, ia_toi: np.ndarray, tau: float,
               raw_cls: dict[str, np.ndarray]) -> tuple[list[dict], list[dict]]:  # fmt: skip
    """``m``: propagated scores (proteins x aspect terms); ``tau``: the model's wF-max threshold on the cell; ``raw_cls``: protein ->
    classes of the terms in its raw prediction lines. Returns (class rows, per-term AP rows for unseen and rare terms)."""
    onto = cell.onto
    s = m[:, onto.toi]
    pos = gt & ~known
    w = np.where(ia_toi > 0, ia_toi, 0.0)
    pred = (s >= tau) & ~known
    rows, aps = [], []
    for k, name in enumerate(CLASSES):
        sel = cls_toi == k
        pc, sc, pr, wc, kc = pos[:, sel], s[:, sel], pred[:, sel], w[sel], known[:, sel]
        tp = pc & pr
        ap_terms = []
        for j in np.flatnonzero(pc.any(axis=0)):
            ok = ~kc[:, j]
            y, sj = pc[ok, j], sc[ok, j]
            ap = term_ap(y, sj)
            ap_terms.append((ap, y.mean()))
            if name != "list":
                aps.append({"class": name, "term": onto.ids[onto.toi[np.flatnonzero(sel)[j]]], "positives": int(y.sum()),
                            "proteins": int(ok.sum()), "ap": ap, "prevalence": float(y.mean()), "ia": float(ia_toi[sel][j])})  # fmt: skip
        slots = [int((raw_cls.get(p, np.empty(0)) == k).sum()) for p in cell.proteins]
        rows.append({
            "class": name, "truth_pairs": int(pc.sum()),
            "reach": float((pc & (sc > 0)).sum() / pc.sum()) if pc.sum() else np.nan,
            "recall": float(tp.sum() / pc.sum()) if pc.sum() else np.nan,
            "recall_ia": float((tp * wc).sum() / (pc * wc).sum()) if (pc * wc).sum() else np.nan,
            "predicted_pairs": int(pr.sum()), "precision": float(tp.sum() / pr.sum()) if pr.sum() else np.nan,
            "precision_ia": float((tp * wc).sum() / (pr * wc).sum()) if (pr * wc).sum() else np.nan,
            "raw_terms_per_protein": float(np.mean(slots)) if slots else 0.0,
            "terms_ap": len(ap_terms), "mean_ap": float(np.mean([a for a, _ in ap_terms])) if ap_terms else np.nan,
            "mean_prevalence": float(np.mean([b for _, b in ap_terms])) if ap_terms else np.nan,
        })  # fmt: skip
    return rows, aps


# ---------------------------------------------------------------------------------------------------- the job
def training_counts() -> dict[str, dict[str, int]]:
    """aspect -> {GO id: propagated training proteins} from data_cafa5/processed (the labels the MLP and GNNs train on)."""
    import scipy.sparse as sp

    from cafa5.data import PROCESSED

    train = pd.read_parquet(PROCESSED / "proteins.parquet").is_train.to_numpy()
    out = {}
    for asp in ("BPO", "MFO", "CCO"):
        y = sp.load_npz(PROCESSED / f"labels_{asp}.npz").tocsr()[np.flatnonzero(train)]
        terms = pd.read_csv(PROCESSED / f"terms_{asp}.tsv", header=None)[0].tolist()
        out[asp] = dict(zip(terms, np.asarray(y.sum(axis=0)).ravel().astype(int), strict=True))
    return out


def run(a) -> None:
    from cafa5 import EVAL, SETTINGS
    from cafa5stack import metrics, report

    cells = {k: c for k, c in report.load_cells(EVAL, EVAL / "go-basic.obo").items() if k[0] in a.settings}
    with open(R5 / "final_runs.log", "a") as f:
        f.write(f"{dt.datetime.now().isoformat(timespec='seconds')}\tpaper_vocab\tmodels={len(a.models)} min_count={a.min_count} "
                f"settings={','.join(a.settings)} (rescoring of saved prediction files, no new configuration)\n")  # fmt: skip
    known_pairs = metrics.read_pairs(EVAL / "known_t0.tsv")
    counts = training_counts()
    cls_all, truth, tr_rows = {}, {}, []
    for (st, asp), cell in cells.items():
        onto = cell.onto
        cls_all[(st, asp)] = term_classes(onto, counts[asp], a.min_count)
        gt_pairs = metrics.read_pairs(EVAL / f"eval_terms_{SETTINGS[st]}_2025_03.tsv")
        g, k = full_truth(cell, gt_pairs, known_pairs)
        cls_toi, ia_toi = cls_all[(st, asp)][onto.toi], onto.ia[onto.toi]
        truth[(st, asp)] = (g, k, cls_toi, ia_toi)
        tr_rows += [{"setting": st, "aspect": asp, **r} for r in truth_rows(cell, g, k, cls_toi, ia_toi)]
        log.info("%s %s: truth done", st, asp)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(tr_rows).to_csv(OUT / "vocab_truth.tsv", sep="\t", index=False, float_format="%.6g")

    files = PD.prediction_dirs()
    m_rows, ap_rows = [], []
    for model in a.models:
        if model not in files:
            log.warning("%s: no prediction file, skipped", model)
            continue
        keyed = {f"{s}|{asp}": c for (s, asp), c in cells.items()}
        preds = metrics.read_predictions(files[model] / "predictions.tsv", keyed)
        for key, cell in keyed.items():
            st, asp = key.split("|")
            m = metrics.scores_matrix(cell, preds[key])
            cn = metrics.counts_from_matrix(cell, m)
            kk = PD.tau_index(cn)
            g, k, cls_toi, ia_toi = truth[(st, asp)]
            raw_cls = {p: cls_all[(st, asp)][cols] for p, (cols, _) in preds[key].items()}
            rows, aps = model_rows(cell, m, g, k, cls_toi, ia_toi, float(metrics.TAU[kk]), raw_cls)
            base = {"model": model, "setting": st, "aspect": asp, "wfmax": metrics.wfmax(cn), "tau": float(metrics.TAU[kk])}
            m_rows += [{**base, **r} for r in rows]
            ap_rows += [{"model": model, "setting": st, "aspect": asp, **r} for r in aps]
            del m
        log.info("%s done", model)
        pd.DataFrame(m_rows).to_csv(OUT / "vocab_models.tsv", sep="\t", index=False, float_format="%.6g")  # after every model
        pd.DataFrame(ap_rows).to_csv(OUT / "vocab_terms_ap.tsv", sep="\t", index=False, float_format="%.6g")
    write_summary(pd.DataFrame(tr_rows), pd.DataFrame(m_rows), a)


def md(df: pd.DataFrame) -> str:
    """A markdown table without the optional tabulate package."""
    cell = lambda v: f"{v:.4g}" if isinstance(v, float) else str(v)  # noqa: E731
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    rule = "|" + "---|" * len(df.columns)
    return "\n".join([head, rule, *("| " + " | ".join(cell(v) for v in r) + " |" for r in df.itertuples(index=False))])


def write_summary(tr: pd.DataFrame, mr: pd.DataFrame, a) -> None:
    L = [f"# Fixed term list against open vocabulary on the CAFA5 ground truth (min_count = {a.min_count})", "",
         f"Written by `paper_cafa5/paper_vocab.py` on {dt.datetime.now():%Y-%m-%d %H:%M}.", "", "## Ground truth by term class", "",
         md(tr), ""]  # fmt: skip
    if len(mr):
        keep = ["model", "setting", "aspect", "class", "reach", "recall", "recall_ia", "precision", "raw_terms_per_protein", "terms_ap",
                "mean_ap", "mean_prevalence"]  # fmt: skip
        L += ["## Models by term class", "", md(mr[mr["class"] != "list"][keep]), ""]
    (OUT / "vocab_summary.md").write_text("\n".join(L) + "\n")


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--local", action="store_true", help="run in this process instead of submitting a Slurm job")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    ap.add_argument("--settings", nargs="+", default=["NK", "LK", "PK"], choices=["NK", "LK", "PK"])
    ap.add_argument("--min-count", type=int, default=5, help="training proteins a term needs to be on the fixed list (MLP, GNN: 5)")
    ap.add_argument("--cpus", type=int, default=16)
    ap.add_argument("--mem", default="160G")
    ap.add_argument("--time", default="12:00:00")
    a = ap.parse_args(argv)
    if a.local:
        run(a)
        return 0
    PD.LOGS.mkdir(parents=True, exist_ok=True)
    job = PD.LOGS / f"paper_vocab_job_{dt.datetime.now():%Y%m%d_%H%M%S}.sh"
    args = ["--local", "--models", *a.models, "--settings", *a.settings, "--min-count", str(a.min_count)]
    job.write_text("#!/bin/bash\nset -euo pipefail\n" f'. "{ROOT}/scripts/slurm/env.sh"\n'
                   f'exec "${{GOBP_PY:-python}}" "{HERE / "paper_vocab.py"}" {shlex.join(args)}\n')  # fmt: skip
    PD.sbatch(SimpleNamespace(**vars(a)), [str(job)], "gobp-paper_vocab")
    if not a.dry_run:
        print("When the job has finished: reports/cafa5/paper_data/vocab_*.tsv and vocab_summary.md; then python paper_cafa5/make_paper.py "
              "and git add reports/cafa5/paper_data paper_cafa5/figures paper_cafa5/tables.")  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
