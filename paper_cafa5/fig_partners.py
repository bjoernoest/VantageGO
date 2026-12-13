"""Paper figure 3: the network effect depends on who the partners are.

    python paper_cafa5/fig_partners.py      # -> figures/fig_partners.{pdf,png}

a  network controls as the share of the network effect each keeps: (control - GNN without links) / (full GNN - GNN
   without links), for LK BPO and the ranking score; band: the range of three trainings of the unchanged GNN on the
   same scale.
b  the heterogeneous graph: what each kind of edge adds when switched on alone and when switched on last.

Reads the evaluator cells of the control runs (reports/cafa5ctrl/gnn/*/cells.tsv, four decimals) and, without them, the
rounded table tables/paper_controls.tex; and tables/paper_supp_hetero_contrasts.tex (make_paper.py).
"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from go_labels import relabel_fig  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TABLES = HERE / "tables"
RUNS = {  # row in paper_controls.tex -> evaluator cells of that run (same files as make_paper.py)
    "GNN, no links": ROOT / "reports/cafa5ctrl/gnn/gnn_empty/cells.tsv",
    "GNN, rewired (degrees kept)": ROOT / "reports/cafa5ctrl/gnn/gnn_rewired/cells.tsv",
    "GNN, random links removed": ROOT / "reports/cafa5ctrl/gnn/gnn_randrm/cells.tsv",
    "GNN, no database / text mining": ROOT / "reports/cafa5ctrl/gnn/gnn_clean/cells.tsv",
    "GNN, no shared-partner relation": ROOT / "reports/cafa5ctrl/gnn/gnn_noprof/cells.tsv",
    "GNN, no neighbour-label term": ROOT / "reports/cafa5ctrl/gnn/gnn_nolabel/cells.tsv",
    "GNN, one message-passing layer": ROOT / "reports/cafa5ctrl/gnn/nbr_gnn_1hop/cells.tsv",
    "GNN, full graph": ROOT / "reports/cafa5ctrl/gnn/gnn_ref/cells.tsv",
    "full graph, run 1 (in the mean fusions)": ROOT / "reports/cafa5/gnn/gnn_string/cells_first_run.tsv",
    "full graph, run 2 (Table 1, stacker)": ROOT / "reports/cafa5/gnn/gnn_string/cells.tsv",
    "full graph, run 3 (control batch)": ROOT / "reports/cafa5ctrl/gnn/gnn_ref/cells.tsv",
}
OUT = HERE / "figures"
CELLS = ("NK BPO", "LK BPO", "NK MFO", "LK MFO", "NK CCO", "LK CCO", "ranking")
CONTROLS = [  # (row in paper_controls.tex, label, group)
    ("GNN, rewired (degrees kept)", "rewired, degrees kept", "partners"),
    ("GNN, random links removed", "random links removed", "evidence"),
    ("GNN, no database / text mining", "database and text-mining links removed\n(as many links as above)", "evidence"),
    ("GNN, one message-passing layer", "direct neighbours only (one step)", "model"),
    ("GNN, no neighbour-label term", "no neighbour-label term", "model"),
    ("GNN, no shared-partner relation", "no shared-partner links", "model"),
]
GROUP_COLOURS = {"partners": "#d6604d", "evidence": "#762a83", "model": "#1b7837"}
EDGES = ("STRING", "orthologs", "InterPro", "annotations")
EDGE_LABELS = ("STRING", "orthologs", "InterPro (domains)", "known annotations")
SETTING_COLOURS = {"alone": "#9ecae1", "given the other three": "#2166ac"}
NUM = r"(\+?(?:\$-\$)?-?[\d.]+)"


def number(s: str) -> float:
    return float(s.replace("$-$", "-").replace("$", "").replace("+", ""))


def controls_table(text: str) -> dict[str, dict[str, float]]:
    """{row name: {cell: wFmax}} from paper_controls.tex."""
    out = {}
    for line in text.splitlines():
        parts = [p.strip() for p in line.split("&")]
        if len(parts) >= 8:
            try:
                vals = [float(p.replace("\\\\", "").strip()) for p in parts[1:8]]
            except ValueError:
                continue
            out[parts[0]] = dict(zip(CELLS, vals, strict=True))
    return out


def evaluator_cells(path: Path) -> dict[str, float]:
    out = {}
    for line in path.read_text().splitlines()[1:]:
        f = line.split("\t")
        if len(f) >= 4 and f[3]:
            out["ranking" if f[0] == "NK+LK" else f"{f[0]} {f[1]}"] = float(f[3])
    return out


def precise(t: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
    """Replace the table's three-decimal values with the evaluator's where the cells files are present: the network
    effect on the ranking score is only ~0.01, so rounding alone would move the shares by several points."""
    out = dict(t)
    for row, path in RUNS.items():
        if path.exists():
            out[row] = evaluator_cells(path)
    return out


def hetero_table(text: str) -> dict:
    """{(edge, setting): {"score": (est, lo, hi), "lkbpo": (est, lo, hi)}} from paper_supp_hetero_contrasts.tex."""
    out = {}
    cell = rf"{NUM}\s*\[{NUM},\s*{NUM}\]"
    for line in text.splitlines():
        m = re.match(rf"\s*(\w+) & (alone|given the other three) & {cell} & [^&]* & {cell}", line)
        if m:
            v = [number(x) for x in m.groups()[2:]]
            out[(m.group(1), m.group(2))] = {"score": tuple(v[0:3]), "lkbpo": tuple(v[3:6])}
    return out


def kept(t: dict, row: str, cell: str) -> float:
    lo, hi = t["GNN, no links"][cell], t["GNN, full graph"][cell]
    return (t[row][cell] - lo) / (hi - lo)


def main() -> int:
    ct, ht = TABLES / "paper_controls.tex", TABLES / "paper_supp_hetero_contrasts.tex"
    for p in (ct, ht):
        if not p.exists():
            raise SystemExit(f"missing {p}: run make_paper.py")
    t = precise(controls_table(ct.read_text()))
    h = hetero_table(ht.read_text())
    runs = [r for r in t if r.startswith("full graph, run")]
    fig = plt.figure(figsize=(7.2, 5.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1], hspace=0.6, wspace=0.08)
    y = np.arange(len(CONTROLS))
    top = [fig.add_subplot(gs[0, 0])]
    top.append(fig.add_subplot(gs[0, 1], sharey=top[0]))
    for ax, cell, title in ((top[0], "LK BPO", "LK BPO"), (top[1], "ranking", "ranking score")):
        band = [kept(t, r, cell) * 100 for r in runs]
        ax.axvspan(min(band), max(band), color="#deebf7", lw=0, zorder=0)
        ax.axvline(0, color="#999", lw=0.8, ls=":")
        ax.axvline(100, color="#2166ac", lw=0.8)
        for i, (row, _, grp) in enumerate(CONTROLS):
            v = kept(t, row, cell) * 100
            ax.plot([0, v], [i, i], color=GROUP_COLOURS[grp], lw=2.2, solid_capstyle="butt", alpha=0.85)
            ax.plot(v, i, "o", color=GROUP_COLOURS[grp], ms=5)
            ax.text(v + (5 if v >= 0 else -5), i, f"{v:.0f}%", ha="left" if v >= 0 else "right", va="center",
                    fontsize=6.5, color=GROUP_COLOURS[grp], bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.4})  # fmt: skip
        ax.set_title(title)
        ax.set_xlim(-62, 140)
        ax.set_xticks([0, 50, 100])
        ax.text(0, len(CONTROLS) - 0.35, "no links", fontsize=6, color="#777", ha="center")
        ax.text(100, len(CONTROLS) - 0.35, "full graph", fontsize=6, color="#2166ac", ha="center")
    top[0].set_xlabel("share of the network effect kept (%; 0 = no links, 100 = full graph)")
    top[0].xaxis.set_label_coords(1.04, -0.16)
    top[0].set_yticks(y, [c[1] for c in CONTROLS], fontsize=7)
    top[0].set_ylim(len(CONTROLS) - 0.1, -0.7)
    plt.setp(top[1].get_yticklabels(), visible=False)
    top[0].text(-0.02, 1.08, "a", transform=top[0].transAxes, fontweight="bold", fontsize=10, ha="right")
    bottom = [fig.add_subplot(gs[1, 0])]
    bottom.append(fig.add_subplot(gs[1, 1], sharey=bottom[0]))
    for ax, key, title in ((bottom[0], "lkbpo", "LK BPO"), (bottom[1], "score", "ranking score")):
        for i, e in enumerate(EDGES):
            for j, setting in enumerate(SETTING_COLOURS):
                if (e, setting) not in h:
                    continue
                est, lo, hi = h[(e, setting)][key]
                yy = i + (0.18 if j else -0.18)
                ax.plot([lo, hi], [yy, yy], color=SETTING_COLOURS[setting], lw=2.2)
                ax.plot(est, yy, "o", color=SETTING_COLOURS[setting], ms=5, label=setting if i == 0 else None)
        ax.axvline(0, color="k", lw=0.7)
        ax.set_title(title)
        ax.grid(axis="x", color="#e5e5e5", lw=0.6)
    bottom[0].set_xlabel("difference in wF$_{max}$ when the edge type is switched on (95% interval)")
    bottom[0].xaxis.set_label_coords(1.04, -0.22)
    bottom[0].set_yticks(range(len(EDGES)), EDGE_LABELS, fontsize=7)
    bottom[0].invert_yaxis()
    plt.setp(bottom[1].get_yticklabels(), visible=False)
    hh, ll = bottom[0].get_legend_handles_labels()
    bottom[1].legend(hh, ll, frameon=False, fontsize=6.5, loc="lower right")
    bottom[0].text(-0.02, 1.1, "b", transform=bottom[0].transAxes, fontweight="bold", fontsize=10, ha="right")
    OUT.mkdir(exist_ok=True)
    relabel_fig(fig)  # BP, MF, CC as in GO usage
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig_partners.{ext}", dpi=300, bbox_inches="tight")
    print(f"wrote {OUT / 'fig_partners.pdf'}")
    for row, label, _ in CONTROLS:
        print(f"  {label.splitlines()[0]:42s} LK BPO {kept(t, row, 'LK BPO') * 100:5.0f}%  ranking {kept(t, row, 'ranking') * 100:5.0f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
