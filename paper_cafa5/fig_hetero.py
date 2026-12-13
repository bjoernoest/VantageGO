"""What each kind of edge adds in the heterogeneous graph, alone and given the other three (paper figure 3b).

    python paper_cafa5/fig_hetero.py          # tables/paper_supp_hetero_contrasts.tex -> figures/fig_hetero.{pdf,png}

Reads the generated contrast table (make_paper.py), so it needs no result files of its own.
"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
TABLE = HERE / "tables" / "paper_supp_hetero_contrasts.tex"
OUT = HERE / "figures"
EDGES = ("STRING", "orthologs", "InterPro", "annotations")
COLOURS = {"alone": "#9ecae1", "given the other three": "#2166ac"}
NUM = r"(\+?(?:\$-\$)?-?[\d.]+)"


def number(s: str) -> float:
    return float(s.replace("$-$", "-").replace("$", "").replace("+", ""))


def parse(text: str) -> dict:
    """{(edge, setting): {"score": (est, lo, hi), "lkbpo": (est, lo, hi)}} from the table rows."""
    out = {}
    cell = rf"{NUM}\s*\[{NUM},\s*{NUM}\]"
    for line in text.splitlines():
        m = re.match(rf"\s*(\w+) & (alone|given the other three) & {cell} & [^&]* & {cell}", line)
        if m:
            v = [number(x) for x in m.groups()[2:]]
            out[(m.group(1), m.group(2))] = {"score": tuple(v[0:3]), "lkbpo": tuple(v[3:6])}
    return out


def main() -> int:
    if not TABLE.exists():
        raise SystemExit(f"missing {TABLE}: run make_paper.py")
    d = parse(TABLE.read_text())
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.1), sharey=True)
    for ax, key, title in ((axes[0], "score", "ranking score"), (axes[1], "lkbpo", "LK BPO")):
        for i, e in enumerate(EDGES):
            for j, setting in enumerate(COLOURS):
                if (e, setting) not in d:
                    continue
                est, lo, hi = d[(e, setting)][key]
                y = i + (0.18 if j else -0.18)
                ax.plot([lo, hi], [y, y], color=COLOURS[setting], lw=2.2)
                ax.plot(est, y, "o", color=COLOURS[setting], ms=5, label=setting if i == 0 else None)
        ax.axvline(0, color="k", lw=0.7)
        ax.set_title(title)
        ax.grid(axis="x", color="#e5e5e5", lw=0.6)
    axes[0].set_yticks(range(len(EDGES)), ["STRING", "orthologs", "InterPro (domains)", "known annotations"])
    axes[0].invert_yaxis()
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, fontsize=7.5, ncol=2, loc="upper center", bbox_to_anchor=(0.55, 1.08))
    fig.supxlabel("difference in weighted $F_{max}$ when the edge type is switched on (95% interval)", fontsize=8, y=0.02)
    fig.tight_layout()
    OUT.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig_hetero.{ext}", dpi=300, bbox_inches="tight")
    print(f"wrote {OUT / 'fig_hetero.pdf'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
