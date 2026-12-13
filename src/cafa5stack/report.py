"""K6: ``reports/cafa5/REPORT.md`` with confidence intervals, the network gain and what is comparable.

    python -m cafa5stack.report [--boot 1000] [--models mlp gnn ...]       # server: needs the prediction files (not tracked in git)
    python -m cafa5stack.report --tables-only                              # rewrite REPORT.md from the saved report_*.tsv (any machine)

For every model whose prediction file is on disk, the nine cells (NK / LK / PK x BPO / MFO / CCO) are computed again from the predictions
with ``cafa5stack.metrics`` (per protein, so the proteins can be resampled): weighted Fmax, its 95% bootstrap interval, and the ranking
score (mean over BPO / MFO / CCO on NK and LK, the Kaggle score) with its interval. Every cell is compared with the number the evaluator
wrote in the model's own ``cells.tsv``: the report says in its first table whether the two agree (tolerance 0.002); a cell that does not
agree has no interval and is flagged. Paired differences use the same resamples for both models. The network gain is measured on the proteins
that have a STRING network (frozen network component's graph) against those that do not.

Written: ``report_cells.tsv`` (model, setting, aspect, wFmax, lo, hi, evaluator wFmax), ``report_ranking.tsv``, ``report_paired.tsv``,
``report_network.tsv`` (small tables, tracked in git) and ``REPORT.md``. Intervals resample proteins, not species or time: they say how much
the score moves with the evaluation proteins, not how it would move with another year of data.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from cafa5stack import metrics

log = logging.getLogger(__name__)
SETTINGS = {"NK": "no_knowledge", "LK": "limited", "PK": "partial"}
ASPECTS = ("BPO", "MFO", "CCO")
RANK_CELLS = [(s, a) for s in ("NK", "LK") for a in ASPECTS]
TOL = 0.002
LABEL = {
    "mlp": "MLP (ProtT5 + taxon)", "net_full": "network only (net_full)", "gnn": "GNN on STRING", "gnn_go": "GNN with GO nodes",
    "fuse_seq": "fusion, sequence only", "fuse_all": "fusion + non-experimental annotations",
    "fuse_gnn": "fusion + GNN", "fuse_all_gnn": "fusion + non-exp. annotations + GNN",
    "fuse_gnn_go": "fusion + GNN with GO nodes", "fuse_all_gnn_go": "fusion + non-exp. annotations + GNN with GO nodes",
    "fuse_net": "fusion + network", "fuse_all_net": "fusion + non-exp. annotations + network",
    "stack": "stacker", "stack_all": "stacker + non-experimental annotations",
    "k5_deepgraphgo_all": "DeepGraphGO (ours)", "k5_deepgraphgo_clean": "DeepGraphGO, without database and text-mining channels",
    "k5_interpro_only_gcn0": "DeepGraphGO, without graph layers", "k5_interpro_mlp": "InterPro MLP",
    "k5_deepgozero": "DeepGOZero (ours)", "k5_deepgozero_zero": "DeepGOZero, zero-shot terms included",
    "k5_gnn_att": "STRING GNN, attention",
}  # fmt: skip


def prediction_files(root: Path, k5: Path, stack_root: Path) -> dict[str, Path]:
    files = {
        "mlp": root / "mlp" / "mlp_prott5_taxon", "net_full": root / "net" / "net_full", "gnn": root / "gnn" / "gnn_string",
        "gnn_go": root / "gnn" / "gnn_go", "stack": stack_root / "stack", "stack_all": stack_root / "stack_all",
    }  # fmt: skip
    for v in (
        "fuse_seq",
        "fuse_all",
        "fuse_net",
        "fuse_all_net",
        "fuse_gnn",
        "fuse_all_gnn",
        "fuse_gnn_go",
        "fuse_all_gnn_go",
    ):
        files[v] = root / "fusion" / v
    for d in sorted(k5.glob("*/")) if k5.exists() else []:
        if (d / "predictions.tsv").exists():
            files[f"k5_{d.name}"] = d
    return {m: d for m, d in files.items() if (d / "predictions.tsv").exists()}


def load_cells(eval_dir: Path, obo: Path):
    """{(setting, aspect): Cell} from the evaluation files of the Zenodo record (the files ``cafa5.evaluate`` passes)."""
    ontos = metrics.load_ontologies(obo, eval_dir / "IA_t0.tsv", eval_dir / "toi_2025_03.tsv")
    known = metrics.read_pairs(eval_dir / "known_t0.tsv")
    cells = {}
    for st, name in SETTINGS.items():
        gt = metrics.read_pairs(eval_dir / f"eval_terms_{name}_2025_03.tsv")
        for asp in ASPECTS:
            cells[(st, asp)] = metrics.make_cell(asp, ontos[asp], gt, known)
            log.info("%s %s: %d proteins", st, asp, len(cells[(st, asp)].proteins))
    return cells


def model_counts(path: Path, cells: dict) -> dict[tuple[str, str], metrics.Counts]:
    keyed = {f"{s}|{a}": c for (s, a), c in cells.items()}
    preds = metrics.read_predictions(path, keyed)
    out = {}
    for key, cell in keyed.items():
        s, a = key.split("|")
        out[(s, a)] = metrics.score_cell(cell, preds[key])
    return out


def evaluator_value(d: Path, setting: str, aspect: str) -> float:
    f = d / "cells.tsv"
    if not f.exists():
        return float("nan")
    t = pd.read_csv(f, sep="\t")
    v = t[(t.setting == setting) & (t.aspect == aspect)].wFmax
    return float(v.iloc[0]) if len(v) else float("nan")


def ranking_samples(fm: dict[tuple[str, str], np.ndarray]) -> np.ndarray:
    return np.mean([fm[c] for c in RANK_CELLS], axis=0)


def build(boot: int, seed: int, only: list[str] | None, with_network: bool = True):
    from cafa5 import EVAL
    from cafa5 import REPORTS as R5
    from cafa5stack import REPORTS as RS

    files = prediction_files(R5, REPORTS_K5(), RS)
    if only:
        files = {m: d for m, d in files.items() if m in only}
    cells = load_cells(EVAL, EVAL / "go-basic.obo")
    weights = {c: metrics.bootstrap_weights(len(cell.proteins), boot, seed) for c, cell in cells.items()}
    net_mask = network_mask(cells) if with_network else {}
    cell_rows, rank_rows, net_rows = [], [], []
    samples: dict[str, dict[tuple[str, str], np.ndarray]] = {}
    counts_of: dict[str, dict] = {}
    for m, d in files.items():
        log.info("scoring %s", m)
        cn = model_counts(d / "predictions.tsv", cells)
        counts_of[m] = cn
        samples[m] = {}
        for (st, asp), c in cn.items():
            point = metrics.wfmax(c)
            ev = evaluator_value(d, st, asp)
            agree = bool(np.isnan(ev) or abs(ev - point) <= TOL)
            b = metrics.bootstrap(c, weights[(st, asp)])
            samples[m][(st, asp)] = b
            lo, hi = metrics.interval(b) if agree else (float("nan"), float("nan"))
            cell_rows.append(
                {
                    "model": m,
                    "setting": st,
                    "aspect": asp,
                    "wFmax": point,
                    "lo": lo,
                    "hi": hi,
                    "evaluator": ev,
                    "agrees": agree,
                }
            )
        pts = np.mean([metrics.wfmax(cn[c]) for c in RANK_CELLS])
        lo, hi = metrics.interval(ranking_samples(samples[m]))
        rank_rows.append({"model": m, "ranking": pts, "lo": lo, "hi": hi})
        if net_mask:
            for label, sel in (("with network", True), ("without network", False)):
                v = []
                for c in RANK_CELLS:
                    keep = np.array([net_mask[c][p] == sel for p in cn[c].proteins])
                    v.append(metrics.wfmax(subset(cn[c], keep)) if keep.sum() > 20 else float("nan"))
                net_rows.append({"model": m, "proteins": label, "ranking": float(np.mean(v)),
                                 "n": int(sum(sum(net_mask[c][p] == sel for p in cn[c].proteins) for c in RANK_CELLS) / len(RANK_CELLS))})  # fmt: skip
    paired_rows = paired_table(rank_rows, samples)
    return pd.DataFrame(cell_rows), pd.DataFrame(rank_rows), pd.DataFrame(paired_rows), pd.DataFrame(net_rows)


def REPORTS_K5() -> Path:
    from cafa5 import ROOT

    return ROOT / "reports" / "cafa5ext"


def subset(cn: metrics.Counts, keep: np.ndarray) -> metrics.Counts:
    return metrics.Counts(
        [p for p, k in zip(cn.proteins, keep, strict=True) if k],
        cn.prec[keep],
        cn.has[keep],
        cn.rec[keep],
        cn.valid[keep],
    )


def network_mask(cells: dict) -> dict[tuple[str, str], dict[str, bool]]:
    """Per cell: protein -> has at least one STRING edge in the frozen network component's graph."""
    from types import SimpleNamespace

    from cafa5.data import PROCESSED
    from cafa5stack.oof import load_graphs

    proteins = pd.read_parquet(PROCESSED / "proteins.parquet")
    comb, _, _ = load_graphs(SimpleNamespace(proteins=proteins))  # the graph needs only the protein index
    by_acc = dict(zip(proteins.accession, np.asarray(comb.getnnz(axis=1)).ravel() > 0, strict=True))
    return {key: {p: bool(by_acc.get(p, False)) for p in cell.proteins} for key, cell in cells.items()}


def paired_table(rank_rows: list[dict], samples: dict) -> list[dict]:
    """Ranking-score differences with the same resamples: the questions the report answers."""
    pairs = [
        ("gnn", "mlp"), ("fuse_gnn", "fuse_seq"), ("fuse_all_gnn", "fuse_all"), ("fuse_all_gnn", "fuse_all_net"),
        ("fuse_gnn_go", "fuse_gnn"), ("gnn_go", "gnn"), ("stack", "fuse_gnn"), ("stack_all", "fuse_all_gnn"),
    ]  # fmt: skip
    rank = {r["model"]: r["ranking"] for r in rank_rows}
    out = []
    for a, b in pairs:
        if a in samples and b in samples:
            d = ranking_samples(samples[a]) - ranking_samples(samples[b])
            lo, hi = metrics.interval(d)
            out.append(
                {
                    "a": a,
                    "b": b,
                    "diff": rank[a] - rank[b],
                    "lo": lo,
                    "hi": hi,
                    "p_not_better": float((d <= 0).mean()),
                }
            )
    return out


# --------------------------------------------------------------------------------------------------------------------
def fmt_ci(v, lo, hi) -> str:
    return f"{v:.4f}" if np.isnan(lo) else f"{v:.4f} [{lo:.4f}, {hi:.4f}]"


def write_report(
    cells: pd.DataFrame, rank: pd.DataFrame, paired: pd.DataFrame, net: pd.DataFrame, out: Path
) -> str:
    from cafa5 import REPORTS as R5
    from cafa5stack import REPORTS as RS

    L = ["# CAFA5 report: models, intervals and what is comparable", "",
         "Generated by `python -m cafa5stack.report` from the prediction files of the runs (not stored in git). Cells are weighted Fmax",
         "(CAFA-evaluator-PK, IA weights); the ranking score is the mean over BPO / MFO / CCO on NK and LK, the Kaggle score.",
         "Intervals are 95% bootstrap intervals over the evaluation proteins.", ""]  # fmt: skip
    r = rank.sort_values("ranking", ascending=False)
    L += [
        "## 1. Ranking score",
        "",
        "| model | ranking score [95% interval] | cells that agree with the evaluator |",
        "|---|---|---|",
    ]
    for _, x in r.iterrows():
        ok = cells[cells.model == x.model].agrees.mean()
        L.append(f"| {LABEL.get(x.model, x.model)} | {fmt_ci(x.ranking, x.lo, x.hi)} | {ok:.0%} |")
    lb = pd.read_csv(R5 / "K2_results.tsv", sep="\t")
    lb = lb[lb.method.str.contains("place|ProtBoost")]
    L += [
        f"| {m} (published Kaggle final score) | {v:.4f} | |"
        for m, v in zip(lb.method, lb["ranking score (NK+LK)"], strict=True)
    ]
    L += ["", "## 2. The nine cells", ""]
    for st in ("NK", "LK", "PK"):
        L += [f"**{st}**", "", "| model | BPO | MFO | CCO |", "|---|---|---|---|"]
        for m in r.model:
            row = []
            for asp in ASPECTS:
                c = cells[(cells.model == m) & (cells.setting == st) & (cells.aspect == asp)].iloc[0]
                row.append(fmt_ci(c.wFmax, c.lo, c.hi))
            L.append(f"| {LABEL.get(m, m)} | " + " | ".join(row) + " |")
        L.append("")
    if len(paired):
        L += [
            "## 3. Paired differences in the ranking score (same resamples)",
            "",
            "| a | b | a - b [95% interval] | share of resamples where a is not better |",
            "|---|---|---|---|",
        ]
        for _, x in paired.iterrows():
            L.append(
                f"| {LABEL.get(x.a, x.a)} | {LABEL.get(x.b, x.b)} | {fmt_ci(x['diff'], x.lo, x.hi)} | {x.p_not_better:.3f} |"
            )
        L.append("")
    if len(net):
        L += ["## 4. Network gain: proteins with and without a STRING network", "",
              "Ranking score computed on the evaluation proteins that have at least one edge in the STRING graph and on those that have none",
              "(same thresholds, so the numbers are comparable with section 1). A network can only help the first group.", "",
              "| model | with network (n) | without network (n) |", "|---|---|---|"]  # fmt: skip
        for m in r.model:
            a = net[(net.model == m) & (net.proteins == "with network")]
            b = net[(net.model == m) & (net.proteins == "without network")]
            if len(a) and len(b):
                L.append(
                    f"| {LABEL.get(m, m)} | {a.ranking.iloc[0]:.4f} ({a.n.iloc[0]}) | {b.ranking.iloc[0]:.4f} ({b.n.iloc[0]}) |"
                )
        L.append("")
    internal = RS / "internal.tsv"
    if internal.exists():
        t = pd.read_csv(internal, sep="\t")
        L += ["## 5. Stacker: out-of-fold check (before the ground truth was read)", "",
              "wFmax on the sampled training proteins of the held-out folds (homology-grouped, no known terms); the stacker uses a model per aspect.", "",
              "| aspect | model | wFmax [95% interval] |", "|---|---|---|"]  # fmt: skip
        for _, x in t.sort_values(["aspect", "wFmax"], ascending=[True, False]).iterrows():
            L.append(f"| {x.aspect} | {x.model} | {fmt_ci(x.wFmax, x.lo, x.hi)} |")
        use = RS / "use_stack.tsv"
        if use.exists():
            L += ["", "Aspects where the stacker beat the best component and the mean fusion (paired bootstrap, p < 0.05) and was used: " +
                  ", ".join(f"{a}: {'yes' if v else 'no (mean fusion kept)'}" for a, v in pd.read_csv(use, sep="\t", index_col=0).iloc[:, 0].items()) + "."]  # fmt: skip
        L.append("")
    k5 = REPORTS_K5() / "K5_results.md"
    if k5.exists():
        L += [
            "## 6. External methods (DeepGraphGO, DeepGOZero, attention GNN)",
            "",
            "See `reports/cafa5ext/K5_results.md`; the external models and controls above are those with prediction files here.",
            "",
        ]
    L += ["## 7. What is and is not comparable", "",
          "* The leaderboard rows are the published Kaggle final scores. This harness is the official evaluator on the published ground truth, and the official",
          "  baselines reproduce the paper (`K1_repro.md`, `K1_published_check.tsv`); a Kaggle score and a number here are comparable only to that extent.",
          "* Nothing was tuned on the final ground truth. Every look at it is in `final_runs.log`. The fusions are fixed unweighted means; the stacker is",
          "  trained on out-of-fold scores of the training proteins and decided per aspect by a rule fixed in `cafa5stack/run.py` before the run.",
          "* Intervals resample proteins of one evaluation set. They do not cover the choice of training species, the seed of a neural model, or another",
          "  evaluation year. GNN rows use 3 seeds averaged; their between-seed spread is not in the intervals.",
          "* STRING v11.5 genomes are chosen by a taxon mapping (`cafa5.string_species`: strains to the genome STRING has) that uses the current NCBI taxonomy,",
          "  not the one of the 2023 deadline; this adds edges for proteins of strains STRING files under their species.",
          "* The cells of the stacker's own check use ground truth built from the training labels (propagated with the CAFA5 relation set, no known terms), not the",
          "  official evaluation files, so they are for choosing between models, not for comparing with the table above.", ""]  # fmt: skip
    text = "\n".join(L)
    out.write_text(text)
    return text


def main(argv: list[str] | None = None) -> int:
    from cafa5 import REPORTS as R5

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--models", nargs="+")
    ap.add_argument("--no-network", action="store_true")
    ap.add_argument("--tables-only", action="store_true")
    a = ap.parse_args(argv)
    names = ("report_cells", "report_ranking", "report_paired", "report_network")
    if a.tables_only:
        frames = [
            pd.read_csv(R5 / f"{n}.tsv", sep="\t") if (R5 / f"{n}.tsv").exists() else pd.DataFrame()
            for n in names
        ]
    else:
        frames = list(build(a.boot, a.seed, a.models, not a.no_network))
        for n, f in zip(names, frames, strict=True):
            f.to_csv(R5 / f"{n}.tsv", sep="\t", index=False)
    write_report(*frames, R5 / "REPORT.md")
    print((R5 / "REPORT.md").read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
