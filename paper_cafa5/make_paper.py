#!/usr/bin/env python
"""Figures 2-4 and the main tables of the CAFA5 paper, from the committed result files (no number typed by hand, no ground truth read).

    python paper_cafa5/make_paper.py        # writes paper_cafa5/figures/fig{2,3,4}_*.{pdf,png} and paper_cafa5/tables/paper_*.tex

Inputs (all small tables in git):
  reports/cafa5/report_cells.tsv, report_ranking.tsv       per-model cells and ranking score with 95% paired bootstrap intervals
  reports/cafa5/paper_data/paired_all.tsv                   paired differences per cell, per network / overlap group
  reports/cafa5/K2_results.tsv                              released baselines (scored with the evaluator, no intervals)
  reports/cafa5ctrl/{gnn,mlp}/*/cells.tsv                   graph controls (evaluator cells, one 3-seed training each, no intervals)
  reports/cafa5/gnn/gnn_string/cells_first_run.tsv          the first training of the frozen GNN (run-to-run spread)
  reports/cafa5stack_ext/*                                  stacker extensions and the zero-shot link predictor, out-of-fold only
  reports/cafa5/paper_data/vocab_*.tsv                      paper_vocab.py (server job): ground truth outside the fixed term list
  reports/cafa5ctrl/arch/{ladder,contrasts}.tsv              architecture ladder and fusions (cafa5ctrl.arch report)
  reports/cafa5ctrl/gnn/nbr_gnn_1hop/cells.tsv               the one-layer GNN (cafa5ctrl.neighbours)
  reports/cafa5stack_ext/zero_shot/<ZS_RUN_ID>/zero_shot_story_all.tsv   zero-shot predictor against the parent baseline
                                                             (zero_shot --evaluate; run v3 by default, the run scored on CAFA5)
  reports/cafa5stack_ext/explain/summary.tsv                 stacker counterfactuals and GNN attributions (extensions.explain report)
  reports/cafa5/fig_data/{method_ap_by_term,IA_t0}.tsv        held-out annotations by term class (export_fig_data.py terms)
  reports/cafa5stack_ext/{ext_plus,extension_fused}/cells.tsv the extended stacker and its mean with the stacker (evaluator cells;
                                                             paper_data.py intervals once it has scored them)
  reports/cafa5stack_ext/gostack/{,x_pyboost/}results.tsv    ProtBoost's GO-graph parts on the extended stacker (extensions.gostack)
  reports/cafa5ctrl/hetero/{scores,edges,contrasts}.tsv      one heterogeneous graph, edge types switched (cafa5ctrl.hetero report)
"""

from __future__ import annotations

import gzip
import json
import os
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from go_labels import relabel_fig, relabel_lines

ROOT = Path(__file__).resolve().parent.parent
R5 = ROOT / "reports" / "cafa5"
CTRL = ROOT / "reports" / "cafa5ctrl"
EXT = ROOT / "reports" / "cafa5stack_ext"
FIG = Path(__file__).resolve().parent / "figures"
TAB = Path(__file__).resolve().parent / "tables"
FD = R5 / "fig_data"
CELLS6 = [f"{s} {a}" for s in ("NK", "LK") for a in ("BPO", "MFO", "CCO")]
LEADERBOARD = {"ProtBoost (Kaggle rank 2)": 0.582, "Kaggle rank 3": 0.573, "Kaggle rank 4": 0.562}  # cafa5_plan.md, cafa5.fuse

BLUE, ORANGE, GREY, GREEN, PURPLE = "#2166ac", "#d6604d", "#8c8c8c", "#1b7837", "#762a83"
plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7.5,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "savefig.dpi": 300,
})  # fmt: skip


def f3(x) -> str:
    return "--" if pd.isna(x) else f"{x:.3f}"


def save(fig, name: str) -> None:
    FIG.mkdir(exist_ok=True)
    relabel_fig(fig)  # BP, MF, CC as in GO usage
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("wrote", f"figures/{name}.pdf")


def write(name: str, lines: list[str]) -> None:
    TAB.mkdir(exist_ok=True)
    (TAB / f"{name}.tex").write_text("\n".join(relabel_lines(lines)) + "\n")
    print("wrote", f"tables/{name}.tex")


def evaluator_cells(path: Path) -> dict[str, float]:
    c = pd.read_csv(path, sep="\t")
    out = {f"{s} {a}": float(w) for s, a, w in zip(c.setting, c.aspect, c.wFmax, strict=True)}
    out["ranking"] = out.pop("NK+LK mean")
    return out


# ---------------------------------------------------------------- data
paired = pd.read_csv(R5 / "paper_data" / "paired_all.tsv", sep="\t")
cells = pd.read_csv(R5 / "report_cells.tsv", sep="\t")
cells["cell"] = cells.setting + " " + cells.aspect
ranking = pd.read_csv(R5 / "report_ranking.tsv", sep="\t").set_index("model")


def contrast(a: str, b: str, group: str = "all proteins") -> pd.DataFrame:
    return paired[(paired.a == a) & (paired.b == b) & (paired.group == group)].set_index("cell")


# ---------------------------------------------------------------- Figure 2: what the GNN adds, per cell
def fig2() -> None:
    rows = [
        ("GNN $-$ MLP", "gnn", "mlp", BLUE),
        ("fusion + GNN $-$ fusion", "fuse_gnn", "fuse_seq", ORANGE),
        ("same, both with non-exp. annotations", "fuse_all_gnn", "fuse_all", GREEN),
        ("fusion + label propagation $-$ fusion", "fuse_net", "fuse_seq", GREY),
    ]
    cols = [("BPO", ["NK BPO", "LK BPO"]), ("MFO", ["NK MFO", "LK MFO"]), ("CCO", ["NK CCO", "LK CCO"]), ("ranking score", ["ranking"])]
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.5), sharey=True, gridspec_kw={"width_ratios": [2, 2, 2, 1.1]})
    for ax, (title, cl) in zip(axes, cols, strict=True):
        for j, cell in enumerate(cl):
            for i, (_, a, b, col) in enumerate(rows):
                r = contrast(a, b).loc[cell]
                y = j * (len(rows) + 1.2) + i
                ax.plot([r.lo, r.hi], [y, y], color=col, lw=1.6, solid_capstyle="round")
                ax.plot(r["diff"], y, "o", color=col, ms=3.6)
        ax.axvline(0, color="k", lw=0.6)
        ax.set_title(title)
        ax.set_xlim(-0.025, 0.07) if title != "ranking score" else ax.set_xlim(-0.004, 0.026)
        ax.grid(axis="x", color="#e5e5e5", lw=0.5)
        ax.set_axisbelow(True)
    ticks = [j * (len(rows) + 1.2) + (len(rows) - 1) / 2 for j in range(2)]
    axes[0].set_yticks(ticks, ["NK", "LK"])
    axes[0].invert_yaxis()
    axes[3].tick_params(left=False)
    handles = [plt.Line2D([], [], color=c, marker="o", ms=3.6, lw=1.6, label=lab) for lab, _, _, c in rows]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.1), fontsize=7)
    fig.supxlabel("difference in weighted $F_{max}$ (95% paired bootstrap interval)", y=0.05, fontsize=7.5)
    fig.subplots_adjust(wspace=0.12, bottom=0.27)
    save(fig, "fig2_gain")


# ---------------------------------------------------------------- Figure 3 + table: graph controls
CONTROLS = [  # (label, file, colour); order = order in the figure
    ("MLP (no graph)", CTRL / "mlp" / "mlp_ref" / "cells.tsv", GREY),
    ("GNN, no links", CTRL / "gnn" / "gnn_empty" / "cells.tsv", GREY),
    ("GNN, rewired (degrees kept)", CTRL / "gnn" / "gnn_rewired" / "cells.tsv", ORANGE),
    ("GNN, random links removed", CTRL / "gnn" / "gnn_randrm" / "cells.tsv", PURPLE),
    ("GNN, no database / text mining", CTRL / "gnn" / "gnn_clean" / "cells.tsv", PURPLE),
    ("GNN, no shared-partner relation", CTRL / "gnn" / "gnn_noprof" / "cells.tsv", GREEN),
    ("GNN, no neighbour-label term", CTRL / "gnn" / "gnn_nolabel" / "cells.tsv", GREEN),
    ("GNN, one message-passing layer", CTRL / "gnn" / "nbr_gnn_1hop" / "cells.tsv", GREEN),
    ("GNN, full graph", CTRL / "gnn" / "gnn_ref" / "cells.tsv", BLUE),
]


def full_runs() -> dict[str, dict[str, float]]:
    """The three trainings of the frozen GNN configuration: the run-to-run spread."""
    on_disk = {c: float(w) for c, w in zip(cells[cells.model == "gnn"].cell, cells[cells.model == "gnn"].wFmax, strict=True)}
    on_disk["ranking"] = float(ranking.loc["gnn", "ranking"])
    return {
        "run 1 (in the mean fusions)": evaluator_cells(R5 / "gnn" / "gnn_string" / "cells_first_run.tsv"),
        "run 2 (Table 1, stacker)": on_disk,
        "run 3 (control batch)": evaluator_cells(CTRL / "gnn" / "gnn_ref" / "cells.tsv"),
    }


def fig3_and_table() -> None:
    vals = {lab: evaluator_cells(p) for lab, p, _ in CONTROLS}
    runs = full_runs()
    panels = [("ranking", "ranking score"), ("NK BPO", "NK BPO"), ("LK BPO", "LK BPO")]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
    ys = range(len(CONTROLS))
    for ax, (key, title) in zip(axes, panels, strict=True):
        lo = min(r[key] for r in runs.values())
        hi = max(r[key] for r in runs.values())
        ax.axvspan(lo, hi, color=BLUE, alpha=0.13, lw=0)
        base = vals["GNN, no links"][key]
        ax.axvline(base, color=GREY, lw=0.6, ls=":")
        for y, (lab, _, col) in zip(ys, CONTROLS, strict=True):
            ax.plot(vals[lab][key], y, "o", color=col, ms=4.2)
        ax.set_title(title)
        ax.grid(axis="x", color="#e5e5e5", lw=0.5)
        ax.set_axisbelow(True)
        ax.locator_params(axis="x", nbins=4)
    axes[0].set_yticks(list(ys), [c[0] for c in CONTROLS])
    axes[0].invert_yaxis()
    fig.supxlabel("weighted $F_{max}$; shaded: range of three trainings of the full GNN; dotted: GNN without links", y=0.0, fontsize=7.5)
    fig.subplots_adjust(wspace=0.1, bottom=0.18)
    save(fig, "fig3_controls")

    # table: cells, ranking, and the share of the graph effect (full - no edges) each variant keeps
    ref, empty = vals["GNN, full graph"], vals["GNN, no links"]
    head = ["NK BPO", "LK BPO", "NK MFO", "LK MFO", "NK CCO", "LK CCO", "ranking"]
    L = [r"\begin{tabular}{lccccccc@{\hspace{1.2em}}c}", r"\toprule",
         r"& \multicolumn{2}{c}{BPO} & \multicolumn{2}{c}{MFO} & \multicolumn{2}{c}{CCO} & & graph effect \\",
         r"GNN variant & NK & LK & NK & LK & NK & LK & ranking & kept \\", r"\midrule"]  # fmt: skip
    for lab, _, _ in CONTROLS:
        v = vals[lab]
        keep = "--" if lab.startswith("MLP") else f"{(v['ranking'] - empty['ranking']) / (ref['ranking'] - empty['ranking']):.0%}".replace("%", r"\%")
        L.append(f"{lab} & " + " & ".join(f3(v[c]) for c in head) + f" & {keep} \\\\")
    L.append(r"\midrule")
    for name, r in runs.items():
        L.append(f"full graph, {name} & " + " & ".join(f3(r[c]) for c in head) + r" & \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("paper_controls", L)


# ---------------------------------------------------------------- Figure 4: proteins with and without a network
def fig4() -> None:
    pairs = [("GNN $-$ MLP", "gnn", "mlp", BLUE), ("fusion + GNN $-$ fusion", "fuse_gnn", "fuse_seq", ORANGE),
             ("same, with non-exp. annotations", "fuse_all_gnn", "fuse_all", GREEN)]  # fmt: skip
    groups = [("network: with network", "with a STRING network"), ("network: without network", "without")]
    cellsets = [("ranking", "ranking score"), ("NK BPO", "NK BPO"), ("LK BPO", "LK BPO")]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 1.9), sharey=True)
    for ax, (cell, title) in zip(axes, cellsets, strict=True):
        for gi, (g, _) in enumerate(groups):
            for i, (_, a, b, col) in enumerate(pairs):
                r = contrast(a, b, g).loc[cell]
                y = gi * (len(pairs) + 1) + i
                ax.plot([r.lo_own_threshold, r.hi_own_threshold], [y, y], color=col, lw=1.6)
                ax.plot(r.diff_own_threshold, y, "o", color=col, ms=3.6)
                if i == 0:
                    ax.text(1.0, y - 0.6, f"n = {int(r.n)}", transform=ax.get_yaxis_transform(), ha="right", fontsize=6.3, color="#555")
        ax.axvline(0, color="k", lw=0.6)
        ax.set_title(title)
        ax.grid(axis="x", color="#e5e5e5", lw=0.5)
        ax.set_axisbelow(True)
    axes[0].set_yticks([1, 1 + len(pairs) + 1], [g[1] for g in groups])
    axes[0].invert_yaxis()
    handles = [plt.Line2D([], [], color=c, marker="o", ms=3.6, lw=1.6, label=lab) for lab, _, _, c in pairs]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.16), fontsize=7)
    fig.supxlabel("difference in weighted $F_{max}$ at each model's own threshold (95% interval)", y=0.03, fontsize=7.5)
    fig.subplots_adjust(wspace=0.12, bottom=0.3)
    save(fig, "fig4_network")


# ---------------------------------------------------------------- Table 1: main results
MAIN = [
    ("Released baselines", [("Non-experimental annotations", "all_evidence"), ("BLAST", "blast_CAFA5"), ("ProtT5 kNN, $k=3$", "prott5_cosine_3")]),
    ("Single models", [("MLP (ProtT5 + taxon)", "mlp"), ("STRING label propagation", "net_full"), ("STRING GNN", "gnn"),
                       ("DeepGraphGO (our re-implementation)", "k5_deepgraphgo_all"),
                       ("zero-shot predictor (scores all of GO)", "zero_shot")]),
    ("Mean fusion of MLP, BLAST, kNN", [("fusion", "fuse_seq"), (r"\quad + GNN", "fuse_gnn"),
                                        ("fusion + non-exp. annotations", "fuse_all"), (r"\quad + GNN", "fuse_all_gnn")]),
    ("Stacker (gradient boosting)", [("stacker", "stack"), ("stacker + non-exp. annotations", "stack_all"),
                                     ("extended stacker", "ext_plus"), ("mean of the two stackers", "extension_fused")]),
]  # fmt: skip


def ext_cells(m: str) -> dict[str, float] | None:
    """An extension system's evaluator cells (reports/cafa5stack_ext/<m>/cells.tsv), or None."""
    p = EXT / m / "cells.tsv"
    return evaluator_cells(p) if p.exists() else None


def main_values(m: str) -> tuple[list[float], tuple[float, float, float]]:
    """The six NK/LK cells and (ranking, lo, hi): paper_data.py's tables, else the evaluator's cells (no interval)."""
    if m in ranking.index:
        v = [float(cells[(cells.model == m) & (cells.cell == c)].wFmax.iloc[0]) for c in CELLS6]
        r = ranking.loc[m]
        return v, (float(r.ranking), float(r.lo), float(r.hi))
    e = ext_cells(m)
    if e is None:
        raise KeyError(f"{m}: neither in report_ranking.tsv nor {EXT / m / 'cells.tsv'}")
    return [e[c] for c in CELLS6], (e["ranking"], float("nan"), float("nan"))


def table_main() -> None:
    k2 = pd.read_csv(R5 / "K2_results.tsv", sep="\t").drop_duplicates("method").set_index("method")
    L = [r"\begin{tabular}{lcccccc@{\hspace{1em}}c}", r"\toprule",
         r"& \multicolumn{3}{c}{NK} & \multicolumn{3}{c}{LK} & \\", r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
         r"Model & BPO & MFO & CCO & BPO & MFO & CCO & ranking score [95\% interval] \\"]  # fmt: skip
    present = {m for _, rows in MAIN for _, m in rows if m in ranking.index or m in k2.index or ext_cells(m) is not None}
    vals = {m: main_values(m) for _, rows in MAIN[1:] for _, m in rows if m in present}
    best = {c: max(v[i] for v, _ in vals.values()) for i, c in enumerate(CELLS6)}
    best["ranking"] = max(r[0] for _, r in vals.values())
    for block, rows in MAIN:
        L += [r"\midrule", rf"\multicolumn{{8}}{{l}}{{\textit{{{block}}}}} \\"]
        for lab, m in rows:
            if m not in present:  # e.g. the zero-shot predictor before its one logged scoring
                continue
            if m in k2.index:
                v = [k2.loc[m, c] for c in CELLS6]
                L.append(f"{lab} & " + " & ".join(f3(x) for x in v) + f" & {f3(k2.loc[m, 'ranking score (NK+LK)'])} \\\\")
                continue
            v, (rk_v, lo, hi) = vals[m]
            sv = [rf"\textbf{{{f3(x)}}}" if round(x, 3) == round(best[c], 3) else f3(x) for x, c in zip(v, CELLS6, strict=True)]
            point = rf"\textbf{{{f3(rk_v)}}}" if round(rk_v, 3) == round(best["ranking"], 3) else f3(rk_v)
            rk = point if pd.isna(lo) else f"{point} [{f3(lo)}, {f3(hi)}]"
            L.append(f"{lab} & " + " & ".join(sv) + f" & {rk} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("paper_main", L)


# ---------------------------------------------------------------- Supplementary: our scores next to the CAFA5 leaderboard
LEADER_OURS = [("STRING GNN", "gnn"), ("stacker + non-exp. annotations", "stack_all"), ("mean of the two stackers", "extension_fused")]


def table_leaderboard() -> None:
    L = [r"\begin{tabular}{lc}", r"\toprule", r"System & ranking score \\", r"\midrule",
         r"\multicolumn{2}{l}{\textit{This study (CAFA5 evaluator, CAFA5 test set)}} \\"]  # fmt: skip
    for lab, m in LEADER_OURS:
        if m in ranking.index or ext_cells(m) is not None:
            L.append(f"{lab} & {f3(main_values(m)[1][0])} \\\\")
    L += [r"\midrule", r"\multicolumn{2}{l}{\textit{CAFA5 leaderboard (published final scores, not re-scored)}} \\"]
    for lab, v in LEADERBOARD.items():
        L.append(f"{lab} & {v:.3f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("paper_supp_leaderboard", L)


# ---------------------------------------------------------------- Supplementary: signalling and regulation terms with the largest network gain
GO_SIGNALING, GO_REGULATION = "GO:0023052", "GO:0065007"


def go_parents() -> tuple[dict[str, str], dict[str, set[str]]]:
    """Names and is_a/part_of parents from fig_data/go-basic.obo.gz."""
    names, parents, cur = {}, {}, None
    with gzip.open(FD / "go-basic.obo.gz", "rt") as fh:
        for line in fh:
            line = line.strip()
            if line.startswith("["):
                cur = None
            elif line.startswith("id: GO:"):
                cur = line[4:]
            elif cur and line.startswith("name: "):
                names[cur] = line[6:]
            elif cur and (m := re.match(r"(?:is_a:|relationship: part_of) (GO:\d{7})", line)):
                parents.setdefault(cur, set()).add(m.group(1))
    return names, parents


def table_term_examples(top: int = 8) -> None:
    """BP terms under signaling and under biological regulation with the largest GNN-minus-MLP average precision on the
    held-out folds (terms in all five folds, at least 30 held-out positives in total)."""
    names, parents = go_parents()
    memo: dict[str, set[str]] = {}

    def anc(t: str) -> set[str]:
        if t not in memo:
            memo[t] = set()
            for q in parents.get(t, ()):
                memo[t] |= {q} | anc(q)
        return memo[t]

    d = pd.read_csv(FD / "method_ap_by_term.tsv", sep="\t")
    d = d[d.aspect == "BPO"]
    g = d.groupby("go_id").agg(folds=("fold", "nunique"), n_pos=("n_pos", "sum"), mlp=("ap_mlp", "mean"),
                                gnn=("ap_gnn", "mean"), blast=("ap_blast", "mean")).reset_index()  # fmt: skip
    g = g[(g.folds == 5) & (g.n_pos >= 30)].assign(gain=lambda x: x.gnn - x.mlp)
    sig = g.go_id.map(lambda t: t == GO_SIGNALING or GO_SIGNALING in anc(t))
    reg = g.go_id.map(lambda t: GO_REGULATION in anc(t)) & ~sig
    L = [r"\begin{tabular}{lp{6.2cm}rcccc}", r"\toprule",
         r"GO term & name & held-out positives & BLAST & MLP & GNN & GNN $-$ MLP \\"]  # fmt: skip
    for title, m in (("Signalling (descendants of signaling, GO:0023052)", sig),
                     ("Regulation (other descendants of biological regulation, GO:0065007)", reg)):  # fmt: skip
        L += [r"\midrule", rf"\multicolumn{{7}}{{l}}{{\textit{{{title}}}}} \\"]
        for r in g[m].sort_values("gain", ascending=False).head(top).itertuples():
            L.append(f"{r.go_id} & {names.get(r.go_id, '')} & {r.n_pos:,} & {f3(r.blast)} & {f3(r.mlp)} & {f3(r.gnn)} & {sgn(r.gain)} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("paper_supp_term_examples", L)


# ---------------------------------------------------------------- Supplementary: stacker extensions (internal folds only)
def table_ext() -> None:
    ic = pd.read_csv(EXT / "ic_loss" / "paired.tsv", sep="\t")
    ex = pd.read_csv(EXT / "extension_paired.tsv", sep="\t")
    names = {"plus_minus_base": "extended stacker $-$ stacker", "evidence_effect": "non-exp. annotation features",
             "taxon_effect": "taxon features"}  # fmt: skip
    L = [r"\begin{tabular}{llc}", r"\toprule", r"Contrast (out-of-fold, training proteins) & aspect & difference [95\% interval] \\", r"\midrule"]
    for _, r in ex.iterrows():
        L.append(f"{names.get(r.contrast, r.contrast)} & {r.aspect} & {f3(r['diff'])} [{f3(r.lo)}, {f3(r.hi)}] \\\\")
    L.append(r"\midrule")
    for _, r in ic.iterrows():
        L.append(rf"IC-weighted loss $-$ cross-entropy (MLP) & {r.aspect} & {f3(r['diff'])} [{f3(r.lo)}, {f3(r.hi)}] \\")
    # the same systems on the CAFA5 benchmark: what the out-of-fold gain became (evaluator, ranking score)
    ref = main_values("stack_all")[1][0]
    rows = [(lab, ext_cells(m)) for lab, m in (("extended stacker", "ext_plus"), ("mean of stacker and extended stacker", "extension_fused"))]
    if all(e is not None for _, e in rows):
        L += [r"\midrule", r"\multicolumn{3}{l}{\textit{CAFA5 benchmark, ranking score (evaluator; stacker + non-exp. annotations: "
              + f"{f3(ref)})" + r"}} \\"]  # fmt: skip
        for lab, e in rows:
            L.append(rf"{lab} $-$ stacker + non-exp. annotations & all & {sgn(e['ranking'] - ref)} \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("paper_supp_stack_ext", L)


# ---------------------------------------------------------------- Fixed term list against open vocabulary (Table 3, Figure 5)
VOCAB_ROWS = [  # (label, model, vocabulary)
    ("GNN, residual messages, linear head (this paper)", "gnn", "fixed"),
    ("GNN, attention messages, linear head", "k5_gnn_att", "fixed"),
    ("GNN, attention messages, GO terms as nodes", "gnn_go", "open"),
    ("zero-shot predictor (GO text and structure)", "zero_shot", "open"),  # once its CAFA5 scoring has run (day 2)
    None,
    ("DeepGOZero, trained terms only", "k5_deepgozero", "fixed"),
    ("DeepGOZero, zero-shot terms added", "k5_deepgozero_zero", "open"),
    None,
    ("fusion + GNN (linear head)", "fuse_gnn", "fixed"),
    ("fusion + GNN (GO terms as nodes)", "fuse_gnn_go", "open"),
]  # fmt: skip
ZS = EXT / "zero_shot" / os.environ.get("ZS_RUN_ID", "v3")  # v3: the zero-shot run scored on CAFA5 (submit_day2.sh)
ZS_GROUPS = {"zero": "no training annotation", "rare": "1--4 training proteins", "known": "$\\geq$5 training proteins"}
VOCAB = R5 / "paper_data"


def table_vocab_cost() -> None:
    L = [r"\begin{tabular}{llcccccc@{\hspace{1em}}c}", r"\toprule",
         r"& & \multicolumn{3}{c}{NK} & \multicolumn{3}{c}{LK} & \\", r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
         r"Model & terms scored & BPO & MFO & CCO & BPO & MFO & CCO & ranking score [95\% interval] \\", r"\midrule"]  # fmt: skip
    for row in VOCAB_ROWS:
        if row is None:
            L.append(r"\midrule")
            continue
        lab, m, voc = row
        if m not in ranking.index:
            continue
        v = [float(cells[(cells.model == m) & (cells.cell == c)].wFmax.iloc[0]) for c in CELLS6]
        r = ranking.loc[m]
        what = "training list" if voc == "fixed" else "all of GO"
        L.append(f"{lab} & {what} & " + " & ".join(f3(x) for x in v) + f" & {f3(r.ranking)} [{f3(r.lo)}, {f3(r.hi)}] \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("paper_vocab_cost", L)


def zero_shot_internal() -> pd.DataFrame:
    """Mean over the five folds of the internal link predictor's term-centric AP and the prevalence, per aspect and term group."""
    z = pd.concat([pd.read_csv(f, sep="\t") for f in sorted(ZS.glob("fold*_zero_shot_metrics.tsv"))])
    g = z.groupby(["aspect", "group"]).agg(folds=("fold", "nunique"), terms=("terms", "mean"), ap=("ap_raw", "mean"),
                                           ap_lo=("ap_raw", "min"), ap_hi=("ap_raw", "max"), prevalence=("prevalence", "mean"))  # fmt: skip
    g["ratio"] = g.ap / g.prevalence
    return g.reset_index()


def table_zero_shot() -> None:
    z = zero_shot_internal()
    L = [r"\begin{tabular}{llrccr}", r"\toprule",
         r"Aspect & terms & terms per fold & AP, mean [range over folds] & prevalence & AP / prevalence \\", r"\midrule"]  # fmt: skip
    for asp in ("BPO", "MFO", "CCO"):
        for grp in ("zero", "rare", "known"):
            r = z[(z.aspect == asp) & (z.group == grp)].iloc[0]
            L.append(f"{asp} & {ZS_GROUPS[grp]} & {r.terms:.0f} & {r.ap:.3f} [{r.ap_lo:.3f}, {r.ap_hi:.3f}] & {r.prevalence:.5f} & {r.ratio:.0f} \\\\")
        L.append(r"\addlinespace" if asp != "CCO" else "")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("paper_supp_zero_shot", [x for x in L if x])


def table_vocab_truth() -> bool:
    """Share of the CAFA5 ground truth outside the fixed list (paper_vocab.py, server job); a placeholder until it has run."""
    f = VOCAB / "vocab_truth.tsv"
    if not f.exists():
        write("paper_vocab_truth", [r"\begin{tabular}{l}", r"\toprule", r"\textcolor{red}{pending: run paper\_cafa5/paper\_vocab.py on the server} \\",
                                    r"\bottomrule", r"\end{tabular}"])  # fmt: skip
        return False
    t = pd.read_csv(f, sep="\t")
    L = [r"\begin{tabular}{llrrrrc}", r"\toprule",
         r"Cell & term class & proteins with such a term & annotations & share & IA-weighted share & ignored by \wF{} (IA 0) \\", r"\midrule"]  # fmt: skip
    for (st, asp), g in t.groupby(["setting", "aspect"], sort=False):
        for _, r in g.iterrows():
            L.append(f"{st} {asp} & {r['class']} & {int(r.proteins_with_truth)} & {int(r.pairs)} & {r.pair_share:.1%} & {r.ia_share:.1%} & "
                     f"{int(r.pairs_ia0)} \\\\".replace("%", r"\%"))  # fmt: skip
        L.append(r"\addlinespace")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("paper_vocab_truth", L)
    return True


def fig5() -> None:
    have_job = (VOCAB / "vocab_models.tsv").exists() and (VOCAB / "vocab_truth.tsv").exists()
    fig, axes = plt.subplots(1, 3 if have_job else 2, figsize=(7.2, 2.5), gridspec_kw={"width_ratios": [1.3, 1, 1][: 3 if have_job else 2]})
    # a: what scoring all of GO costs on the CAFA5 metric
    ax = axes[0]
    pairs = [("GNN", "k5_gnn_att", "gnn_go"), ("DeepGOZero", "k5_deepgozero", "k5_deepgozero_zero"), ("fusion + GNN", "fuse_gnn", "fuse_gnn_go")]
    if "zero_shot" in ranking.index:  # blue: the attention GNN with a linear head as the fixed-list reference
        pairs.insert(1, ("zero-shot predictor", "k5_gnn_att", "zero_shot"))
    for i, (_lab, fixed, open_) in enumerate(pairs):
        for j, (m, col) in enumerate(((fixed, BLUE), (open_, ORANGE))):
            r = ranking.loc[m]
            y = i * 3 + j
            ax.plot([r.lo, r.hi], [y, y], color=col, lw=1.6)
            ax.plot(r.ranking, y, "o", color=col, ms=4)
    ax.set_yticks([i * 3 + 0.5 for i in range(len(pairs))], [p[0] for p in pairs])
    ax.invert_yaxis()
    ax.set_xlabel("ranking score (wF$_{max}$)")
    ax.set_title("a  CAFA5 metric", loc="left")
    ax.legend(handles=[plt.Line2D([], [], color=BLUE, marker="o", lw=1.6, label="training term list"),
                       plt.Line2D([], [], color=ORANGE, marker="o", lw=1.6, label="all of GO")], frameon=False, fontsize=6.5, loc="lower left")  # fmt: skip
    ax.grid(axis="x", color="#e5e5e5", lw=0.5)
    # b: the internal link predictor ranks terms it never saw far above chance
    ax = axes[1]
    z = zero_shot_internal()
    order = [("zero", "unseen"), ("rare", "1-4"), ("known", "$\\geq$5")]
    for k, (asp, col) in enumerate((("BPO", GREEN), ("MFO", PURPLE), ("CCO", GREY))):
        for i, (grp, _) in enumerate(order):
            r = z[(z.aspect == asp) & (z.group == grp)].iloc[0]
            x = i + (k - 1) * 0.22
            ax.plot([x, x], [r.ap_lo, r.ap_hi], color=col, lw=1.4)
            ax.plot(x, r.ap, "o", color=col, ms=4, label=asp if i == 0 else None)
            ax.plot(x, r.prevalence, "_", color=col, ms=7, mew=1.4)
    ax.set_yscale("log")
    ax.set_xticks(range(3), [o[1] for o in order])
    ax.set_xlabel("training proteins of the term")
    ax.set_ylabel("term-centric AP (dash: chance)")
    ax.set_title("b  held-out folds", loc="left")
    ax.legend(frameon=False, fontsize=6.5, loc="center left")
    if have_job:
        ax = axes[2]
        tr = pd.read_csv(VOCAB / "vocab_truth.tsv", sep="\t")
        sub = tr[tr["class"] != "list"].groupby(["setting", "aspect"], sort=False).pair_share.sum().reset_index()
        labels = [f"{s} {a}" for s, a in zip(sub.setting, sub.aspect, strict=True)]
        ax.barh(range(len(sub)), sub.pair_share * 100, color=ORANGE, height=0.6)
        ax.set_yticks(range(len(sub)), labels)
        ax.invert_yaxis()
        ax.set_xlabel("% of annotations outside the list")
        ax.set_title("c  CAFA5 ground truth", loc="left")
        ax.grid(axis="x", color="#e5e5e5", lw=0.5)
    fig.subplots_adjust(wspace=0.45)
    save(fig, "fig5_vocab")


# ---------------------------------------------------------------- Architecture ladder (main text) and fusions (supplement)
ARCH = CTRL / "arch"
RUNGS = [  # (rung, label, variant in ladder.tsv, step contrast (a, b) in contrasts.tsv)
    ("a0", "ProtT5 MLP (frozen)", "mlp", None),
    ("a1", "+ output bias at the prior logit", "mlp_prior", ("mlp_prior", "mlp")),
    ("a2", "+ one model for three aspects, GNN training loop", "joint_mlp", ("joint_mlp", "mlp_prior")),
    ("a3", "+ 512-dimensional input layer", "joint_res0", ("joint_res0", "joint_mlp")),
    ("a4", "+ two residual layers (= GNN without links)", "gnn_empty", ("gnn_empty", "joint_res0")),
    ("", "+ STRING links (= GNN)", "gnn", ("gnn", "gnn_empty")),
    None,
    ("", "a2 without the prior", "joint_mlp_noprior", ("joint_mlp", "joint_mlp_noprior")),
]  # fmt: skip


def sgn(x: float) -> str:
    return "--" if pd.isna(x) else f"{0.0 if abs(x) < 0.0005 else x:+.3f}".replace("-", "$-$")


def arch_contrasts() -> pd.DataFrame:
    return pd.read_csv(ARCH / "contrasts.tsv", sep="\t")


def neg(x: float) -> str:  # an interval bound keeps its sign, so that -0.000 shows an interval reaching below zero
    return f"{x:.3f}".replace("-", "$-$")


def arch_diff(c: pd.DataFrame, a: str, b: str, cell: str = "ranking", flip: bool = False) -> str:
    r = c[(c.a == a) & (c.b == b) & (c.cell == cell)]
    if r.empty:
        raise KeyError(f"contrast {a} - {b} ({cell}) not in {ARCH / 'contrasts.tsv'}")
    r = r.iloc[0]
    d, lo, hi = (-r["diff"], -r.hi, -r.lo) if flip else (r["diff"], r.lo, r.hi)
    return f"{sgn(d)} [{neg(lo)}, {neg(hi)}]"


def table_arch() -> None:
    lad = pd.read_csv(ARCH / "ladder.tsv", sep="\t").set_index("variant")
    c = arch_contrasts()
    L = [r"\begin{tabular}{llcccccc@{\hspace{1em}}cc}", r"\toprule",
         r"& & \multicolumn{3}{c}{NK} & \multicolumn{3}{c}{LK} & & \\", r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
         r"Rung & change & BPO & MFO & CCO & BPO & MFO & CCO & ranking score [95\% interval] & step [95\% interval] \\", r"\midrule"]  # fmt: skip
    for row in RUNGS:
        if row is None:
            L.append(r"\midrule")
            continue
        rung, lab, v, step = row
        r = lad.loc[v]
        flip = v == "joint_mlp_noprior"  # shown as the change from a2
        st = "" if step is None else arch_diff(c, *step, flip=flip)
        L.append(f"{rung} & {lab} & " + " & ".join(f3(r[x]) for x in CELLS6)
                 + f" & {f3(r.ranking)} [{f3(r.ranking_lo)}, {f3(r.ranking_hi)}] & {st} \\\\")  # fmt: skip
    L += [r"\bottomrule", r"\end{tabular}"]
    write("paper_arch", L)


FUSION_CONTRASTS = [  # (label, a, b); the second block repeats the first with the non-experimental annotations
    ("+ GNN, MLP as sequence model", "fx_gnn_mlp", "fx_seq_mlp"),
    ("+ GNN, GNN without links as sequence model", "fx_gnn_E", "fx_seq_E"),
    ("GNN in place of the GNN without links", "fx_swap", "fx_seq_E"),
    ("GNN without links in place of the MLP", "fx_seq_E", "fx_seq_mlp"),
    ("part of the first gain due to architecture", "fx_gnn_mlp-fx_seq_mlp", "fx_gnn_E-fx_seq_E"),
]  # fmt: skip


def with_evidence(name: str) -> str:
    """The same fusion (or difference of fusions) with the non-experimental annotations: fx_seq_mlp -> fx_all_mlp, ..."""
    return "-".join("fx_all_" + x.removeprefix("fx_seq_").removeprefix("fx_") for x in name.split("-"))


def table_arch_fusion() -> None:
    c = arch_contrasts()
    L = [r"\begin{tabular}{lccc}", r"\toprule", r"Contrast between mean fusions & ranking score & NK BPO & LK BPO \\"]
    for block, pre in (("MLP, BLAST, kNN", ""), ("MLP, BLAST, kNN and the non-experimental annotations", "all_")):
        L += [r"\midrule", rf"\multicolumn{{4}}{{l}}{{\textit{{Fusion of {block}}}}} \\"]
        for lab, a, b in FUSION_CONTRASTS:
            a2, b2 = (with_evidence(a), with_evidence(b)) if pre else (a, b)
            L.append(f"{lab} & " + " & ".join(arch_diff(c, a2, b2, cell) for cell in ("ranking", "NK BPO", "LK BPO")) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("paper_supp_arch_fusion", L)


# ---------------------------------------------------------------- Supplementary: link predictor against the parent baseline
def table_zero_shot_parent() -> None:
    t = pd.read_csv(ZS / "zero_shot_story_all.tsv", sep="\t")
    L = [r"\begin{tabular}{llrcccc}", r"\toprule",
         r"Aspect & terms & term-folds & AP, zero-shot & AP, parent rule & zero-shot better & difference [95\% interval] \\", r"\midrule"]  # fmt: skip
    for asp in ("BPO", "MFO", "CCO"):
        for grp in ("zero", "rare"):
            r = t[(t.aspect == asp) & (t.group == grp)].iloc[0]
            L.append(f"{asp} & {ZS_GROUPS[grp]} & {int(r.term_folds)} & {r.ap_zero_shot:.3f} & {r.ap_parent_gnn:.3f} & "
                     f"{r.frac_beats_parent:.0%} & {sgn(r.diff_vs_parent)} [{neg(r.diff_vs_parent_lo)}, {neg(r.diff_vs_parent_hi)}] \\\\".replace("%", r"\%"))  # fmt: skip
        L.append(r"\addlinespace" if asp != "CCO" else "")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("paper_supp_zero_shot_parent", [x for x in L if x])


# ---------------------------------------------------------------- Supplementary: annotations outside the fixed list (held-out folds)
VOCAB_CLASSES = [("unseen", "no training protein"), ("rare", "1--4 training proteins"), ("list", "fixed list ($\\geq$5)")]


def table_vocab_oof() -> None:
    """Share of the held-out folds' propagated annotations on terms outside the fixed list, plain and IA-weighted.

    The training proteins' annotations, not the CAFA5 ground truth (which only the cluster holds): every held-out positive of
    every term, the term classed by its training proteins in the fold's training part, as a fixed list would see it."""
    f = R5 / "fig_data" / "method_ap_by_term.tsv"
    if not f.exists():
        print("skipped paper_supp_vocab_oof: no", f)
        return
    t = pd.read_csv(f, sep="\t", usecols=["fold", "aspect", "go_id", "visible_count", "n_pos"])
    ia = pd.read_csv(R5 / "fig_data" / "IA_t0.tsv", sep="\t", header=None, names=["go_id", "ia"]).set_index("go_id").ia
    t["ia"] = t.go_id.map(ia).fillna(0.0)
    t["cls"] = ["unseen" if c == 0 else "rare" if c < 5 else "list" for c in t.visible_count]
    L = [r"\begin{tabular}{llrrr}", r"\toprule", r"Aspect & terms & annotations & share & IA-weighted share \\", r"\midrule"]
    for asp in ("BPO", "MFO", "CCO"):
        g = t[t.aspect == asp]
        tot, totw = g.n_pos.sum(), (g.n_pos * g.ia).sum()
        for k, lab in VOCAB_CLASSES:
            x = g[g.cls == k]
            L.append(f"{asp} & {lab} & {int(x.n_pos.sum()):,} & {x.n_pos.sum() / tot:.1%} & {(x.n_pos * x.ia).sum() / totw:.1%} \\\\".replace("%", r"\%"))
        L.append(r"\addlinespace" if asp != "CCO" else "")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("paper_supp_vocab_oof", [x for x in L if x])


# ---------------------------------------------------------------- Supplementary: which component a top prediction rests on
COMPONENTS = [("gnn", "STRING GNN"), ("net", "STRING label propagation"), ("blast", "BLAST"), ("knn", "ProtT5 kNN"), ("mlp", "ProtT5 MLP")]


def table_explain() -> None:
    s = pd.read_csv(EXT / "explain" / "summary.tsv", sep="\t")
    st = s[s.model == "stacker"]
    top = st[st.metric.str.startswith("share of cases")].set_index("group").value
    drop = st[st.metric.str.startswith("mean score drop")].set_index("group").value
    n = int(st.n.max())
    L = [r"\begin{tabular}{lcc}", r"\toprule", rf"Component & largest drop when removed (share of {n:,} predictions) & mean drop \\", r"\midrule"]
    for k, lab in COMPONENTS:
        L.append(f"{lab} & {top[k]:.0%} & {drop[k]:.3f} \\\\".replace("%", r"\%"))
    L += [r"\bottomrule", r"\end{tabular}"]
    write("paper_supp_explain", L)


# ---------------------------------------------------------------- Supplementary: how the GNN uses its network (attributions)
CHANNELS = [("textmining", "text mining"), ("database", "curated databases"), ("shared partners", "shared-partner links"),
            ("experimental", "experiments"), ("coexpression", "co-expression"), ("cooccurence", "co-occurrence"),
            ("neighborhood", "gene neighbourhood"), ("fusion", "gene fusion")]  # fmt: skip


def table_explain_gnn() -> None:
    s = pd.read_csv(EXT / "explain" / "summary.tsv", sep="\t")
    g = s[s.model == "gnn"]
    if g.empty:
        print("skipped paper_supp_explain_gnn: no GNN rows in explain/summary.tsv")
        return

    def val(metric: str, group: str = "all") -> pd.Series:
        r = g[(g.metric == metric) & (g.group == group)]
        if r.empty:
            raise KeyError(f"explain summary: {metric} / {group}")
        return r.iloc[0]

    n = int(val("mean logit part: base").n)
    L = [r"\begin{tabular}{lr}", r"\toprule", rf"Quantity (mean over {n:,} explained predictions: 3 trainings $\times$ the cases) & value \\", r"\midrule",
         r"\multicolumn{2}{l}{\textit{Parts of the logit}} \\"]  # fmt: skip
    for key, lab in (("base", "bias (term prior)"), ("sequence", "protein's own embedding"), ("network_mp", "network: message passing"),
                     ("network_label", "network: neighbour-label term"), ("network", "network: total")):  # fmt: skip
        L.append(f"{lab} & " + f"{val(f'mean logit part: {key}').value:+.2f}".replace("-", "$-$") + r" \\")
    L.append(f"share of predictions in which the network raises the logit & {val('share of cases where the network raises the logit').value:.0%} \\\\")
    L.append(r"$|$network$|$ / ($|$sequence$|$ + $|$network$|$) & " + f"{val('mean |network| / (|sequence| + |network|)').value:.2f} \\\\")
    L += [r"\addlinespace", r"\multicolumn{2}{l}{\textit{Network part by sub-ontology}} \\"]
    for asp in ("BPO", "MFO", "CCO"):
        L.append(f"{asp} & {val('mean network part', asp).value:+.2f} \\\\")
    L += [r"\addlinespace", r"\multicolumn{2}{l}{\textit{By number of links, in quartiles: network part; neighbours giving half of it (median); top neighbour's share (median)}} \\"]
    for q, note in (("Q1", " (fewest links)"), ("Q2", ""), ("Q3", ""), ("Q4", " (most links)")):
        part = val("mean network part", f"degree {q}").value
        n50 = val("median neighbours for 50% of the network contribution (n50)", f"degree {q}").value
        top = val("median share of the top neighbour", f"degree {q}").value
        L.append(f"{q}{note} & {part:+.2f}; {n50:.0f}; {top:.0%} \\\\")
    L += [r"\addlinespace", r"\multicolumn{2}{l}{\textit{Share of the positive network contribution, by STRING evidence channel}} \\"]
    for key, lab in CHANNELS:
        L.append(f"{lab} & {val('share of the positive network contribution', key).value:.1%} \\\\")
    d = val("deletion: mean logit drop, top-3 minus random-3 neighbours")
    L += [r"\addlinespace", r"\multicolumn{2}{l}{\textit{Checks}} \\",
          f"logit drop without the 3 largest contributors / without 3 random neighbours & {val('deletion: mean logit drop, top-3 neighbours').value:.3f} / "
          f"{val('deletion: mean logit drop, random-3 neighbours').value:.3f} \\\\",
          f"difference [95\\% interval] & {d.value:.3f} [{d.lo:.3f}, {d['hi']:.3f}] \\\\",
          f"integrated-gradients completeness error (logit), median / max & {val('check: median |integrated-gradients completeness error| (logit)').value:.3f} / "
          f"{val('check: max |integrated-gradients completeness error| (logit)').value:.3f} \\\\",
          f"agreement of neighbour contributions between trainings (median Spearman) & {val('median seed agreement of neighbour contributions (Spearman)').value:.2f} \\\\",
          f"retrained against the scored GNN, Pearson $r$ of the scores & {val('retrained vs frozen predictions: pearson', 'case proteins').value:.3f} \\\\"]  # fmt: skip
    L += [r"\bottomrule", r"\end{tabular}"]
    write("paper_supp_explain_gnn", [x.replace("%", r"\%").replace(r"\\%", r"\%") for x in L])


# ---------------------------------------------------------------- Supplementary: one heterogeneous graph (cafa5ctrl.hetero)
HETERO = CTRL / "hetero"
HET_ROWS = [  # (label, model in scores.tsv); None = rule
    ("GO graph only, no edges", "h_none"), ("+ STRING", "h_string"), ("+ orthologs", "h_ortholog"), ("+ InterPro", "h_interpro"),
    ("+ annotations", "h_annotation"), None,
    ("all four edge types", "h_all"), ("all but STRING", "h_all_no_string"), ("all but orthologs", "h_all_no_ortholog"),
    ("all but InterPro", "h_all_no_interpro"), ("all but annotations", "h_all_no_annotation"), None,
    ("MLP (reference)", "mlp"), ("GNN without links (reference)", "gnn_empty"), ("STRING GNN (reference)", "gnn"),
    ("GO-node GNN (reference)", "gnn_go"), None,
    ("fusion MLP, BLAST, kNN + STRING GNN", "fx_gnn_mlp"), ("fusion MLP, BLAST, kNN + heterogeneous graph", "fx_h_all"),
    ("\\quad + non-exp. annotations, STRING GNN", "fx_all_gnn_mlp"), ("\\quad + non-exp. annotations, heterogeneous graph", "fx_all_h_all"),
]  # fmt: skip
HET_EDGES = [("string", "STRING"), ("ortholog", "orthologs"), ("interpro", "InterPro"), ("annotation", "annotations")]
HET_OTHER = [  # (label, a, b) from contrasts.tsv
    ("all four against no edges", "h_all", "h_none"), ("GO graph in the head, no edges (h\\_none $-$ GNN without links)", "h_none", "gnn_empty"),
    ("STRING only against the STRING GNN", "h_string", "gnn"), ("all four against the STRING GNN", "h_all", "gnn"),
    ("all four against the GO-node GNN", "h_all", "gnn_go"),
    ("fusion: heterogeneous graph in place of the STRING GNN", "fx_h_all", "fx_gnn_mlp"),
    ("\\quad the same with non-exp. annotations", "fx_all_h_all", "fx_all_gnn_mlp"),
]  # fmt: skip


def table_hetero() -> None:
    f = HETERO / "scores.tsv"
    if not f.exists():
        print("skipped paper_supp_hetero: no", f)
        return
    t = pd.read_csv(f, sep="\t").set_index("model")
    L = [r"\begin{tabular}{lcccccc@{\hspace{1em}}c}", r"\toprule",
         r"& \multicolumn{3}{c}{NK} & \multicolumn{3}{c}{LK} & \\", r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
         r"Model & BPO & MFO & CCO & BPO & MFO & CCO & ranking score [95\% interval] \\", r"\midrule"]  # fmt: skip
    for row in HET_ROWS:
        if row is None:
            L.append(r"\midrule")
            continue
        lab, m = row
        r = t.loc[m]
        L.append(f"{lab} & " + " & ".join(f3(r[c]) for c in CELLS6) + f" & {f3(r.ranking)} [{f3(r.ranking_lo)}, {f3(r.ranking_hi)}] \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("paper_supp_hetero", L)

    e = pd.read_csv(HETERO / "edges.tsv", sep="\t")
    c = pd.read_csv(HETERO / "contrasts.tsv", sep="\t")

    def cell(df: pd.DataFrame) -> str:
        r = df.iloc[0]
        return f"{sgn(r['diff'])} [{neg(r.lo)}, {neg(r.hi)}]"

    L = [r"\begin{tabular}{llccc}", r"\toprule", r"Edge type & what it adds & ranking score [95\% interval] & Holm $p$ & LK BPO [95\% interval] \\", r"\midrule"]
    for kind in ("alone", "given the other three"):
        for key, lab in HET_EDGES:
            x = e[(e["edge type"] == key) & (e.contrast == kind)]
            rk, lk = x[x.cell == "ranking"], x[x.cell == "LK BPO"]
            L.append(f"{lab} & {kind} & {cell(rk)} & {rk.iloc[0].p_holm:.3f} & {cell(lk)} \\\\")
        L.append(r"\addlinespace" if kind == "alone" else "")
    L += [r"\midrule", r"\multicolumn{5}{l}{\textit{Other contrasts}} \\"]
    for lab, a, b in HET_OTHER:
        x = c[(c.a == a) & (c.b == b)]
        L.append(rf"\multicolumn{{2}}{{l}}{{{lab}}} & {cell(x[x.cell == 'ranking'])} & & {cell(x[x.cell == 'LK BPO'])} \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("paper_supp_hetero_contrasts", [x for x in L if x])


# ---------------------------------------------------------------- Supplementary: ProtBoost's GO-graph parts on the extended stacker
GOSTACK = [  # (label, model in results.tsv)
    ("extended stacker", "[existing] ext_plus"), ("+ post-processing (max/min propagation blend)", "go_pp"),
    ("+ GO-hierarchy features, post-processed", "go_plus"), ("GO-graph stacker (GCN), post-processed", "go_gcn"),
    ("mean of the two, post-processed (chosen for every aspect)", "go_mean"),
]  # fmt: skip


def table_gostack() -> None:
    base, pyb = EXT / "gostack" / "results.tsv", EXT / "gostack" / "x_pyboost" / "results.tsv"
    if not base.exists():
        print("skipped paper_supp_gostack: no", base)
        return
    rk = "ranking (NK+LK)"
    L = [r"\begin{tabular}{lcccccc@{\hspace{1em}}c}", r"\toprule",
         r"& \multicolumn{3}{c}{NK} & \multicolumn{3}{c}{LK} & \\", r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
         r"Model & BPO & MFO & CCO & BPO & MFO & CCO & ranking score \\"]  # fmt: skip
    for title, f, pre in (("Components of the extended stacker", base, ""), ("The same with a Py-Boost member (ProtBoost's base model)", pyb, "x_pyboost ")):
        if not f.exists():
            continue
        t = pd.read_csv(f, sep="\t").set_index("model")
        L += [r"\midrule", rf"\multicolumn{{8}}{{l}}{{\textit{{{title}}}}} \\"]
        for lab, m in GOSTACK:
            key = m if m.startswith("[") or pre == "" else pre + m
            if pre and m.startswith("["):
                continue
            r = t.loc[key]
            L.append(f"{lab} & " + " & ".join(f3(r[c]) for c in CELLS6) + f" & {f3(r[rk])} \\\\")
    e = ext_cells("extension_fused")
    if e is not None:
        L += [r"\midrule", "mean of stacker and extended stacker (Table 1) & " + " & ".join(f3(e[c]) for c in CELLS6) + f" & {f3(e['ranking'])} \\\\"]
    L += [r"\bottomrule", r"\end{tabular}"]
    write("paper_supp_gostack", L)


def summary() -> None:
    """The numbers the text quotes, printed so they can be checked against the .tex."""
    vals = {lab: evaluator_cells(p) for lab, p, _ in CONTROLS}
    print(json.dumps({lab: {k: round(v[k], 4) for k in ("ranking", "NK BPO", "LK BPO")} for lab, v in vals.items()}, indent=1))


if __name__ == "__main__":
    fig2()
    fig3_and_table()
    fig4()
    table_main()
    table_leaderboard()
    table_term_examples()
    table_ext()
    table_vocab_cost()
    table_zero_shot()
    table_vocab_truth()
    fig5()
    table_arch()
    table_arch_fusion()
    table_zero_shot_parent()
    table_explain()
    table_explain_gnn()
    table_hetero()
    table_gostack()
    table_vocab_oof()
    summary()
