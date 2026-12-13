#!/usr/bin/env python
"""Network position and function: which BP term groups the STRING wiring explains, and whether the GNN gains.

    python paper_cafa5/fig_graphlets.py              # depth 4 (as term_groups_d4)
    python paper_cafa5/fig_graphlets.py --depth 5

Inputs (small tables; nothing here reads predictions or ground truth):
  reports/cafa5/fig_data/graphlets_groups_d<D>.tsv, graphlets_assoc_d<D>.tsv
      python -m cafa5het.graphlets all (cluster)
  paper_cafa5/tables/term_groups_d<D>.tsv
      python paper_cafa5/term_groups.py --depth D

Per BP group: delta AUC = how much the 15 graphlet orbits predict membership beyond degree, species and
study intensity (cross-validated); the GNN gain = mean out-of-fold AP of the GNN minus that of the MLP over
the group's terms. The figure shows (a) the orbit effects of the groups the wiring explains best and worst,
(b) delta AUC against the GNN gain, (c) for each orbit, how its effect across groups tracks the GNN gain.
Spearman correlations with 95% intervals from resampling groups.

Outputs: paper_cafa5/figures/fig_graphlets_d<D>.pdf/.png, paper_cafa5/tables/graphlets_d<D>.md and
graphlets_d<D>_corr.tsv.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FD = ROOT / "reports" / "cafa5" / "fig_data"
TAB = HERE / "tables"
FIG = HERE / "figures"
ORBIT_NAMES = (
    "degree",
    "path end (2 hops)",
    "path middle",
    "triangle",
    "4-path end",
    "4-path inner",
    "star leaf",
    "star centre",
    "4-cycle",
    "paw tail",
    "paw triangle node",
    "paw centre",
    "diamond side",
    "diamond spine",
    "4-clique",
)
BLUE, ORANGE, GREY = "#2166ac", "#d6604d", "#8c8c8c"
plt.rcParams.update(
    {
        "font.size": 8,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 6.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "savefig.dpi": 300,
    }
)


def boot_spearman(x: np.ndarray, y: np.ndarray, rng, boot: int = 1000) -> tuple[float, float, float]:
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 5:
        return np.nan, np.nan, np.nan
    rho = spearmanr(x, y).statistic
    idx = rng.integers(0, len(x), size=(boot, len(x)))
    r = np.array([spearmanr(x[i], y[i]).statistic for i in idx])
    return float(rho), float(np.nanquantile(r, 0.025)), float(np.nanquantile(r, 0.975))


def load(depth: int, min_terms: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    g_path, a_path = FD / f"graphlets_groups_d{depth}.tsv", FD / f"graphlets_assoc_d{depth}.tsv"
    t_path = TAB / f"term_groups_d{depth}.tsv"
    for p, how in (
        (g_path, "python -m cafa5het.graphlets all (cluster)"),
        (a_path, "the same"),
        (t_path, f"python paper_cafa5/term_groups.py --depth {depth}"),
    ):
        if not p.exists():
            raise SystemExit(f"missing {p}: run {how}")
    grp = pd.read_csv(g_path, sep="\t")
    assoc = pd.read_csv(a_path, sep="\t")
    tg = pd.read_csv(t_path, sep="\t")
    tg = tg[(tg["aspect"] == "BPO") & (tg["n_terms"] >= min_terms)]
    tg = tg.assign(gain=tg["ap_gnn"] - tg["ap_mlp"])[["group", "n_terms", "ap_gnn", "ap_mlp", "gain"]]
    grp = grp.merge(tg.rename(columns={"group": "go_id"}), on="go_id", how="left")
    return grp, assoc


def correlations(grp: pd.DataFrame, assoc: pd.DataFrame, rng) -> pd.DataFrame:
    have = grp.dropna(subset=["gain"])
    rows = [
        {
            "what": "delta AUC",
            "orbit": -1,
            "groups": len(have),
            **dict(
                zip(
                    ("rho", "lo", "hi"),
                    boot_spearman(have["delta_auc"].to_numpy(), have["gain"].to_numpy(), rng),
                    strict=True,
                )
            ),
        }
    ]
    wide = assoc.pivot_table(index="go_id", columns="orbit", values="z")
    wide = wide.join(have.set_index("go_id")["gain"], how="inner")
    for k in range(1, 15):
        if k not in wide:
            continue
        r = boot_spearman(wide[k].to_numpy(), wide["gain"].to_numpy(), rng)
        rows.append(
            {"what": ORBIT_NAMES[k], "orbit": k, "groups": len(wide), "rho": r[0], "lo": r[1], "hi": r[2]}
        )
    return pd.DataFrame(rows)


def short(s: str, n: int = 42) -> str:
    return s if len(s) <= n else s[: n - 1] + "…"


def figure(
    grp: pd.DataFrame, assoc: pd.DataFrame, corr: pd.DataFrame, depth: int, n_show: int, path: Path
) -> None:
    order = grp.sort_values("delta_auc", ascending=False)
    shown = pd.concat([order.head(n_show), order.tail(n_show)]).drop_duplicates("go_id")
    z = assoc.pivot_table(index="go_id", columns="orbit", values="z").reindex(shown["go_id"])
    q = assoc.pivot_table(index="go_id", columns="orbit", values="q").reindex(shown["go_id"])
    fig = plt.figure(figsize=(7.2, 0.15 * len(shown) + 4.4))
    gs = fig.add_gridspec(
        2, 2, height_ratios=[max(len(shown), 4), 15], width_ratios=[1.35, 1], hspace=0.4, wspace=0.6
    )
    ax = fig.add_subplot(gs[0, :])
    lim = 8
    im = ax.imshow(np.clip(z.to_numpy(), -lim, lim), aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim)
    for i in range(z.shape[0]):
        for j in range(z.shape[1]):
            if q.iat[i, j] < 0.05:
                ax.text(j, i, "•", ha="center", va="center", fontsize=5, color="k")
    ax.xaxis.tick_top()
    ax.set_xticks(range(z.shape[1]), [f"{k} {ORBIT_NAMES[k]}" for k in z.columns], rotation=40, ha="left")
    lab = [f"{short(n)} ({d:+.2f})" for n, d in zip(shown["name"], shown["delta_auc"], strict=True)]
    ax.set_yticks(range(len(shown)), lab)
    if len(shown) > n_show:
        ax.axhline(min(n_show, len(shown)) - 0.5, color="k", lw=0.8)
    ax.tick_params(length=0)
    ax.set_xlabel(
        f"a  orbit effect (z; adjusted for degree, species, study) in the BP groups at depth {depth}; "
        "• q < 0.05; delta AUC in brackets",
        loc="left",
    )
    cb = fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01)
    cb.ax.tick_params(labelsize=6)
    ax = fig.add_subplot(gs[1, 0])
    have = grp.dropna(subset=["gain"])
    ax.scatter(have["delta_auc"], have["gain"], s=6, color=BLUE, alpha=0.6, lw=0)
    ax.axhline(0, color=GREY, lw=0.6, ls=":")
    ax.axvline(0, color=GREY, lw=0.6, ls=":")
    r = corr.iloc[0]
    ax.set_xlabel("delta AUC: graphlets beyond degree")
    ax.set_ylabel("GNN gain: AP(GNN) - AP(MLP)")
    ax.set_title(f"b  Spearman {r.rho:.2f} [{r.lo:.2f}, {r.hi:.2f}], {int(r.groups)} groups", loc="left")
    ax = fig.add_subplot(gs[1, 1])
    c = corr[corr["orbit"] > 0]
    y = np.arange(len(c))
    ax.hlines(y, c["lo"], c["hi"], color=BLUE, lw=1)
    ax.plot(c["rho"], y, "o", color=BLUE, ms=3)
    ax.axvline(0, color=GREY, lw=0.6, ls=":")
    ax.set_yticks(y, [f"{k} {n}" for k, n in zip(c["orbit"], c["what"], strict=True)])
    ax.invert_yaxis()
    ax.set_xlabel("Spearman: orbit effect vs GNN gain")
    ax.set_title("c  where the GNN gains", loc="left")
    for ext in ("pdf", "png"):
        fig.savefig(path.with_suffix(f".{ext}"), bbox_inches="tight")
    plt.close(fig)


def markdown(grp: pd.DataFrame, corr: pd.DataFrame, depth: int, n: int) -> list[str]:
    lines = [
        f"# BP groups at depth {depth}: network position (graphlets) and the GNN",
        "",
        "delta AUC: cross-validated AUC of the 15 graphlet orbits with degree, species and MF + CC "
        "annotation count, minus that of degree with the same controls. GNN gain: mean out-of-fold AP of "
        "the GNN minus the "
        "MLP over the group's terms (term_groups).",
        "",
        "| | GO term | name | proteins | delta AUC | GNN gain | enriched orbits | depleted orbits |",
        "|---|---|---|---|---|---|---|---|",
    ]
    order = grp.sort_values("delta_auc", ascending=False)
    for title, part in (("highest", order.head(n)), ("lowest", order.tail(n).iloc[::-1])):
        lines.append(f"| **{title}** | | | | | | | |")
        for i, r in enumerate(part.itertuples(), 1):
            gain = "--" if pd.isna(r.gain) else f"{r.gain:+.3f}"
            lines.append(
                f"| {i} | {r.go_id} | {r.name} | {r.n_pos} | {r.delta_auc:+.3f} | {gain} | "
                f"{'' if pd.isna(r.up) else r.up} | {'' if pd.isna(r.down) else r.down} |"
            )
    lines += ["", "| correlation with the GNN gain | groups | Spearman | 95% CI |", "|---|---|---|---|"]
    for r in corr.itertuples():
        name = r.what if r.orbit < 0 else f"orbit {r.orbit} {r.what}"
        lines.append(f"| {name} | {r.groups} | {r.rho:.3f} | {r.lo:.3f} to {r.hi:.3f} |")
    return lines


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument(
        "--min-terms", type=int, default=10, help="groups need this many scored terms for the GNN gain"
    )
    ap.add_argument("--n", type=int, default=12, help="groups shown at each end of the heatmap and table")
    a = ap.parse_args(argv)
    grp, assoc = load(a.depth, a.min_terms)
    corr = correlations(grp, assoc, np.random.default_rng(0))
    TAB.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    corr.to_csv(TAB / f"graphlets_d{a.depth}_corr.tsv", sep="\t", index=False, float_format="%.4f")
    (TAB / f"graphlets_d{a.depth}.md").write_text("\n".join(markdown(grp, corr, a.depth, a.n)) + "\n")
    figure(grp, assoc, corr, a.depth, a.n, FIG / f"fig_graphlets_d{a.depth}")
    print(corr.to_string(index=False))
    for p in (
        f"figures/fig_graphlets_d{a.depth}.pdf",
        f"tables/graphlets_d{a.depth}.md",
        f"tables/graphlets_d{a.depth}_corr.tsv",
    ):
        print("wrote", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
