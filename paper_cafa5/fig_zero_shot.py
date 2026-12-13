#!/usr/bin/env python
"""Paper figure 6: a fixed term list against an open vocabulary.

    python paper_cafa5/fig_zero_shot.py                 # -> figures/fig_zero_shot.{pdf,png}
    python paper_cafa5/fig_zero_shot.py --zs-run v3

a  CAFA5 ranking score of models that score their training term list and of models that score all of GO (95% intervals).
b  the zero-shot predictor minus the fixed-list STRING GNN per cell (paired 95% intervals; PK shown apart, as in the paper).
c  held-out folds of the training proteins: mean term AP by the term's number of training proteins, for the fixed-list GNN
   (no output for terms below its list), the parent rule (the GNN's best score among the term's parents) and the zero-shot
   predictor.

Inputs (small tables in git; nothing here reads predictions or the ground truth):
  reports/cafa5/report_ranking.tsv, reports/cafa5/paper_data/paired_all.tsv          (paper_data.py)
  reports/cafa5stack_ext/zero_shot/<run>/zero_shot_story_all.tsv                     (zero_shot --evaluate)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.transforms as mtransforms  # noqa: E402
import pandas as pd  # noqa: E402
from go_labels import relabel_fig  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
R5 = ROOT / "reports" / "cafa5"
ZS = ROOT / "reports" / "cafa5stack_ext" / "zero_shot"
OUT = HERE / "figures"
BLUE, ORANGE, GREY, PURPLE = "#2166ac", "#d6604d", "#8c8c8c", "#762a83"
plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7.5,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "savefig.dpi": 300,
})  # fmt: skip
RANKED = [  # (label, model in report_ranking.tsv, scores all of GO)
    ("MLP (sequence)", "mlp", False),
    ("STRING GNN, linear head", "gnn", False),
    ("STRING GNN, attention", "k5_gnn_att", False),
    ("DeepGOZero, trained terms", "k5_deepgozero", False),
    ("STRING GNN, GO terms as nodes", "gnn_go", True),
    ("DeepGOZero, unseen terms added", "k5_deepgozero_zero", True),
    ("zero-shot predictor", "zero_shot", True),
]
CELLS = ["NK BPO", "NK MFO", "NK CCO", "LK BPO", "LK MFO", "LK CCO", "ranking", "PK BPO", "PK MFO", "PK CCO"]
GROUPS = [("known", "$\\geq$5"), ("rare", "1-4"), ("zero", "none")]


def panel_ranking(ax, ranking: pd.DataFrame) -> None:
    rows = [r for r in RANKED if r[1] in ranking.index]
    ys, y = [], 0.0
    for i, (_, _, open_) in enumerate(rows):
        if i and open_ and not rows[i - 1][2]:
            y += 0.7  # gap between the two groups
        ys.append(y)
        y += 1
    for yy, (lab, m, open_) in zip(ys, rows, strict=True):
        r = ranking.loc[m]
        col = ORANGE if open_ else BLUE
        ax.plot([r.lo, r.hi], [yy, yy], color=col, lw=1.8, solid_capstyle="round")
        ax.plot(r.ranking, yy, "o", color=col, ms=5, mec="white", mew=0.8)
        ax.text(r.hi + 0.003, yy, f"{r.ranking:.3f}", va="center", fontsize=6.5, color="#333")
    ax.set_yticks(ys, [r[0] for r in rows])
    for t, r in zip(ax.get_yticklabels(), rows, strict=True):
        if r[1] == "zero_shot":
            t.set_fontweight("bold")
    ax.invert_yaxis()
    lo = min(ranking.loc[r[1], "lo"] for r in rows)
    hi = max(ranking.loc[r[1], "hi"] for r in rows)
    ax.set_xlim(lo - 0.01, hi + 0.025)
    ax.set_xlabel("CAFA5 ranking score (95% interval)")
    ax.grid(axis="x", color="#e5e5e5", lw=0.5)
    ax.set_axisbelow(True)
    gap = next((ys[i] + ys[i - 1]) / 2 for i in range(1, len(rows)) if rows[i][2] and not rows[i - 1][2])
    ax.legend(handles=[plt.Line2D([], [], color=BLUE, marker="o", lw=1.8, label="scores its training term list"),
                       plt.Line2D([], [], color=ORANGE, marker="o", lw=1.8, label="scores all of GO")],
              frameon=False, fontsize=6.3, loc="center left", ncol=2, handlelength=1.4, columnspacing=1.0,
              bbox_to_anchor=(0.0, gap), bbox_transform=mtransforms.blended_transform_factory(ax.transAxes, ax.transData))  # fmt: skip
    ax.set_title("a  What an open vocabulary costs", loc="left")


def panel_cells(ax, paired: pd.DataFrame) -> None:
    d = paired[(paired.a == "zero_shot") & (paired.b == "gnn") & (paired.group == "all proteins")].set_index("cell")
    cells = [c for c in CELLS if c in d.index]
    ys, y = [], 0.0
    for c in cells:
        if c in ("ranking", "PK BPO"):
            y += 0.6
        ys.append(y)
        y += 1
    for yy, c in zip(ys, cells, strict=True):
        r = d.loc[c]
        col = ORANGE if c != "ranking" else "#7f2704"
        alpha = 0.55 if c.startswith("PK") else 1.0
        ax.plot([r.lo, r.hi], [yy, yy], color=col, lw=1.8, alpha=alpha, solid_capstyle="round")
        ax.plot(r["diff"], yy, "o", color=col, ms=5, mec="white", mew=0.8, alpha=alpha)
    ax.axvline(0, color="k", lw=0.7)
    ax.set_yticks(ys, ["ranking score" if c == "ranking" else c for c in cells])
    ax.invert_yaxis()
    ax.grid(axis="x", color="#e5e5e5", lw=0.5)
    ax.set_axisbelow(True)
    ax.set_xlabel("zero-shot $-$ STRING GNN, wF$_{max}$ (paired 95% interval)\n"
                  "$\\leftarrow$ GNN better        zero-shot better $\\rightarrow$")
    ax.set_ylim(ys[-1] + 0.7, -0.7)
    ax.set_title("b  Zero-shot predictor against the fixed-list GNN", loc="left")


def panel_terms(axes, story: dict[str, pd.DataFrame]) -> None:
    series = [  # (label, run key, column, colour, hatch)
        ("STRING GNN (fixed list)", "zs", "ap_frozen_gnn", BLUE, None),
        ("parent rule", "zs", "ap_parent_gnn", GREY, "////"),
        ("zero-shot predictor", "zs", "ap_zero_shot", ORANGE, None),
        ("second zero-shot run", "weak", "ap_zero_shot", PURPLE, None),  # only with --weak-run
    ]
    series = [s for s in series if s[1] in story]
    w = 0.8 / len(series)
    top = 0.0
    for ax, asp in zip(axes, ("BPO", "MFO", "CCO"), strict=True):
        for gi, (grp, _) in enumerate(GROUPS):
            for si, (lab, key, col, colour, hatch) in enumerate(series):
                t = story[key]
                r = t[(t.aspect == asp) & (t.group == grp)]
                if r.empty or pd.isna(r[col].iloc[0]):
                    continue
                v = float(r[col].iloc[0])
                if col == "ap_frozen_gnn" and grp != "known":
                    continue  # no output below the list: its AP is the prevalence
                x = gi + (si - (len(series) - 1) / 2) * w
                ax.bar(x, v, width=w * 0.92, color=colour if hatch is None else "white", edgecolor=colour,
                       hatch=hatch, lw=0.8, label=lab if (asp == "BPO" and gi == 1 or col == "ap_frozen_gnn") else None)  # fmt: skip
                ax.text(x, v + 0.008, f"{v:.2f}", ha="center", va="bottom", fontsize=5.6, rotation=90)
                top = max(top, v)
            if grp != "known":
                ax.text(gi + (0 - (len(series) - 1) / 2) * w, 0.006, "no output", ha="center", va="bottom",
                        fontsize=5.2, color="#333", rotation=90)  # fmt: skip
        ax.set_xticks(range(len(GROUPS)), [g[1] for g in GROUPS])
        ax.set_title(asp, loc="center", fontsize=8)
        ax.grid(axis="y", color="#e5e5e5", lw=0.5)
        ax.set_axisbelow(True)
    for ax in axes:
        ax.set_ylim(0, top * 1.22)
    axes[0].set_ylabel("mean AP over terms\n(held-out folds)")
    axes[1].set_xlabel("training proteins of the term")
    for ax in axes[1:]:
        plt.setp(ax.get_yticklabels(), visible=False)
    h, lab = axes[0].get_legend_handles_labels()
    uniq = dict(zip(lab, h, strict=True))
    axes[2].legend(uniq.values(), uniq.keys(), frameon=False, fontsize=6.3, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    axes[0].set_title("c  Terms by number of training proteins", loc="left", x=-0.3, y=1.12, fontsize=8.5)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zs-run", default="v3", help="zero-shot run scored on CAFA5")
    ap.add_argument("--weak-run", default="", help="optionally a second zero-shot run to show beside it (not in the paper)")
    a = ap.parse_args()
    ranking = pd.read_csv(R5 / "report_ranking.tsv", sep="\t").set_index("model")
    paired = pd.read_csv(R5 / "paper_data" / "paired_all.tsv", sep="\t")
    story = {"zs": pd.read_csv(ZS / a.zs_run / "zero_shot_story_all.tsv", sep="\t")}
    if a.weak_run and (ZS / a.weak_run / "zero_shot_story_all.tsv").exists():
        story["weak"] = pd.read_csv(ZS / a.weak_run / "zero_shot_story_all.tsv", sep="\t")
    fig = plt.figure(figsize=(7.2, 5.6))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 0.95], hspace=0.62)
    top = gs[0].subgridspec(1, 2, width_ratios=[1, 1], wspace=0.75)
    panel_ranking(fig.add_subplot(top[0]), ranking)
    panel_cells(fig.add_subplot(top[1]), paired)
    bot = gs[1].subgridspec(1, 4, width_ratios=[1, 1, 1, 0.95], wspace=0.08)
    axes = [fig.add_subplot(bot[i]) for i in range(3)]
    panel_terms(axes, story)
    OUT.mkdir(exist_ok=True)
    relabel_fig(fig)  # BP, MF, CC as in GO usage
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig_zero_shot.{ext}", bbox_inches="tight")
    print(f"wrote {OUT / 'fig_zero_shot.pdf'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
