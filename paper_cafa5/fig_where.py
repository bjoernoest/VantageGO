#!/usr/bin/env python
"""Where each method works: an overview figure and two detail figures, drawn on the laptop from small tables.

    python paper_cafa5/fig_where.py                  # all figures that have their inputs; missing inputs -> "pending" panel
    python paper_cafa5/fig_where.py --zs-run v3      # zero-shot run for Figure 8 (default v2)

Inputs (nothing here reads predictions or the ground truth):
  reports/cafa5/report_cells.tsv, report_ranking.tsv, K2_results.tsv      overview (CAFA5 final, 95% paired intervals)
  reports/cafa5/fig_data/  (export_fig_data.py on the cluster; .tsv or .tsv.gz)
      method_ap_by_term     out-of-fold term-centric AP of every method      -> Figure 7a, 7b, S-branches
      groups_where          CAFA5 final wFmax per novelty / degree / species bin -> Figure 7c, S-species
      visible_counts        fold-visible training counts of every term       -> Figure 8 (trained X, rarest parent)
      go-basic.obo, IA_t0.tsv
  reports/cafa5stack_ext/zero_shot/<run>/fold*_ap_by_term.tsv, zero_shot_story_all_terms.tsv   Figure 8
  reports/cafa5stack_ext/zs_hybrid/<base>_<run>/tail_ap_summary.tsv, paired.tsv               Figure 8f

Outputs: paper_cafa5/figures/fig6_overview, fig7_where, fig8_zero_shot, figS_species, figS_branches (.pdf, .png) and
fig_where_values.tsv with every plotted number (point, interval, n) for the text.

Selection rules, fixed before plotting: term-frequency bins 0, 1-4, 5-9, 10-49, 50-499, >=500 training proteins; GO
categories are shown when they have at least MIN_TERMS term-folds, all of them, sorted by the value plotted; novelty,
degree and species bins come from export_fig_data.py (quintiles, quartiles, top eight species). Term-centric panels use
the out-of-fold folds of the training proteins, protein-centric panels the CAFA5 final ground truth; no panel mixes them.
Lift = mean AP / mean prevalence (AP of a random ranking = prevalence), intervals by resampling GO terms.
"""

from __future__ import annotations

import argparse
import importlib.util
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from go_labels import relabel_fig

ROOT = Path(__file__).resolve().parent.parent
R5 = ROOT / "reports" / "cafa5"
FD = R5 / "fig_data"
EXT = ROOT / "reports" / "cafa5stack_ext"
FIG = Path(__file__).resolve().parent / "figures"
CELLS6 = [f"{s} {a}" for s in ("NK", "LK") for a in ("BPO", "MFO", "CCO")]
LEADERBOARD = {"ProtBoost (Kaggle rank 2)": 0.582, "Kaggle rank 3": 0.573, "Kaggle rank 4": 0.562}  # as make_paper.py
COUNT_BINS = [(0, 0, "0"), (1, 4, "1-4"), (5, 9, "5-9"), (10, 49, "10-49"), (50, 499, "50-499"), (500, 10**12, "≥500")]
MIN_TERMS = 30
BOOT = 500
BLUE, ORANGE, GREY, GREEN, PURPLE = "#2166ac", "#d6604d", "#8c8c8c", "#1b7837", "#762a83"
# one colour per method in every figure (OOF component name -> label, colour)
METHODS = {
    "blast": ("BLAST", "#a6761d"), "knn": ("ProtT5 kNN", "#e6ab02"), "mlp": ("MLP", "#1b9e77"),
    "net": ("label propagation", GREY), "gnn": ("GNN", BLUE), "gnn_go": ("GNN-att/term", PURPLE),
    "stack_plus": ("stacker", "#000000"), "zero_shot": ("zero-shot", ORANGE),
}  # fmt: skip
# final prediction folders -> colour of the matching method (fusions in darker shades of the GNN / MLP colours)
FINAL_COLOUR = {
    "rel_blast_CAFA5": "#a6761d", "rel_prott5_cosine_3": "#e6ab02", "rel_all_evidence": GREEN, "mlp": "#1b9e77",
    "net_full": GREY, "gnn": BLUE, "gnn_go": PURPLE, "fuse_seq": "#66a61e", "fuse_gnn": "#053061", "fuse_all": "#a6d96a",
    "fuse_all_gnn": "#4393c3", "stack": "#404040", "stack_all": "#000000", "zero_shot": ORANGE,
}  # fmt: skip
# Figure 7a/b compare the components one by one. Their out-of-fold scores are the files saved for the stacker, which keep
# each protein's 200 highest-scoring terms per aspect. Left out on purpose:
#   zero_shot   scores all of GO, so its rare and unseen terms seldom survive that cut: its AP from these files measures
#               the truncation, not the model (about 10x chance for 1-4 training proteins here, about 350x on its full
#               scores). Figure 8 and the parent-baseline table use its full scores.
#   stack_plus  the extended stacker of the supplement, a combination rather than a component.
SINGLE = ["blast", "knn", "mlp", "net", "gnn"]
OVERVIEW_ROWS = [  # (group, models); a model without results is left out
    ("baselines", ["rel_naive_ours", "rel_blast_CAFA5", "rel_prott5_cosine_3", "rel_all_evidence", "net_full"]),
    ("single models", ["mlp", "gnn", "k5_gnn_att", "gnn_go", "k5_deepgraphgo_all", "k5_deepgozero", "zero_shot"]),
    ("fusions", ["fuse_seq", "fuse_net", "fuse_gnn", "fuse_all", "fuse_all_net", "fuse_all_gnn"]),
    ("stacker", ["stack", "stack_all"]),
]
plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7.5,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "savefig.dpi": 300,
})  # fmt: skip
VALUES: list[dict] = []


def module(name: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parent / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PROF = module("zero_shot_profile")
NAMES = module("paper_data").NAMES


def name_of(m: str) -> str:
    return NAMES.get(m, m)


def read(stem: str, folder: Path = FD) -> pd.DataFrame | None:
    for p in (folder / stem, folder / f"{stem}.gz"):
        if p.exists():
            return pd.read_csv(p, sep="\t")
    return None


def first_existing(*paths: Path) -> Path | None:
    return next((p for p in paths if p.exists()), None)


def save(fig, name: str) -> None:
    FIG.mkdir(exist_ok=True)
    relabel_fig(fig)  # BP, MF, CC as in GO usage
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("wrote", f"figures/{name}.pdf")


def pending(ax, what: str) -> None:
    ax.text(0.5, 0.5, f"pending:\n{what}", ha="center", va="center", transform=ax.transAxes, fontsize=7, color="#a00")
    ax.set_xticks([])
    ax.set_yticks([])


def record(fig: str, panel: str, series: str, x, value, lo=np.nan, hi=np.nan, n=np.nan) -> None:
    VALUES.append({"figure": fig, "panel": panel, "series": series, "x": x, "value": value, "lo": lo, "hi": hi, "n": n})


def wrap(s: str, width: int = 22) -> str:
    return "\n".join(textwrap.wrap(str(s), width)) or str(s)


def panel_label(ax, s: str) -> None:
    ax.text(-0.02, 1.04, s, transform=ax.transAxes, fontsize=9, fontweight="bold", ha="right", va="bottom")


# ------------------------------------------------------------------------------------------ statistics


def boot_ratio(ap: np.ndarray, prev: np.ndarray, clusters: np.ndarray, rng, boot: int = BOOT) -> tuple[float, float, float]:
    """mean(ap) / mean(prev) with a 95% interval from resampling clusters (GO terms)."""
    d = pd.DataFrame({"a": ap, "p": prev, "c": clusters}).dropna()
    if d.empty:
        return np.nan, np.nan, np.nan
    g = d.groupby("c").agg(a=("a", "sum"), p=("p", "sum"))
    a, p = g["a"].to_numpy(), g["p"].to_numpy()
    point = a.sum() / p.sum()
    if len(g) < 3:
        return point, np.nan, np.nan
    idx = rng.integers(0, len(g), size=(boot, len(g)))
    r = a[idx].sum(axis=1) / p[idx].sum(axis=1)
    return float(point), float(np.quantile(r, 0.025)), float(np.quantile(r, 0.975))


def count_bin(v: np.ndarray) -> np.ndarray:
    out = np.empty(len(v), dtype=object)
    for lo, hi, lab in COUNT_BINS:
        out[(v >= lo) & (v <= hi)] = lab
    return out


# ------------------------------------------------------------------------------------------ GO context


def go_context():
    obo = first_existing(FD / "go-basic.obo.gz", FD / "go-basic.obo", ROOT / "data_cafa5" / "raw" / "eval" / "full_evaluation" / "go-basic.obo")
    if obo is None:
        return None
    go = PROF.read_obo(obo)
    struct = PROF.go_structure(go)
    feats = struct.join(go[["name", "aspect"]])
    cls, anchor = zip(*(PROF.name_class(a, n) for a, n in zip(feats.aspect.fillna(""), feats.name, strict=True)), strict=True)
    feats["name_class"] = cls
    return go, struct, feats


# ------------------------------------------------------------------------------------------ Figure 6: overview


def overview_table() -> tuple[pd.DataFrame, pd.DataFrame]:
    cells = pd.read_csv(R5 / "report_cells.tsv", sep="\t")
    cells["cell"] = cells.setting + " " + cells.aspect
    wide = cells.pivot_table(index="model", columns="cell", values="wFmax")
    rank = pd.read_csv(R5 / "report_ranking.tsv", sep="\t").set_index("model")
    k2 = R5 / "K2_results.tsv"
    if k2.exists():  # released baselines, scored with the evaluator (no intervals)
        b = pd.read_csv(k2, sep="\t").set_index("method")
        for meth, r in b.iterrows():
            m = f"rel_{meth}"
            if m in wide.index:
                continue
            wide.loc[m, CELLS6] = [r[c] for c in CELLS6]
            rank.loc[m, ["ranking", "lo", "hi"]] = [r["ranking score (NK+LK)"], np.nan, np.nan]
    return wide, rank


def fig6() -> None:
    wide, rank = overview_table()
    rows, groups = [], []
    for g, ms in OVERVIEW_ROWS:
        ms = [m for m in ms if m in wide.index and m in rank.index]
        rows += ms
        groups.append((g, len(ms)))
    vals = wide.loc[rows, CELLS6].to_numpy(dtype=float)
    lo_, hi_ = np.nanmin(vals, axis=0), np.nanmax(vals, axis=0)
    rel = (vals - lo_) / np.where(hi_ > lo_, hi_ - lo_, 1)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.2, 0.22 * len(rows) + 1.0), sharey=True,
                                  gridspec_kw={"width_ratios": [2.3, 1.0], "wspace": 0.05})  # fmt: skip
    ax.imshow(rel, aspect="auto", cmap="Blues", vmin=-0.15, vmax=1.15)
    for i in range(len(rows)):
        for j in range(len(CELLS6)):
            v = vals[i, j]
            best = np.isclose(v, hi_[j])
            ax.text(j, i, "--" if np.isnan(v) else f"{v:.3f}", ha="center", va="center", fontsize=6.3,
                    color="white" if rel[i, j] > 0.62 else "#222", fontweight="bold" if best else "normal")  # fmt: skip
            record("fig6", "a", rows[i], CELLS6[j], v)
    ax.set_xticks(range(len(CELLS6)), CELLS6)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(rows)), [name_of(m) for m in rows])
    for s in ("left", "bottom"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)
    y = -0.5
    for g, n in groups[:-1]:
        y += n
        for a in (ax, ax2):
            a.axhline(y, color="white" if a is ax else "#ccc", lw=1.6 if a is ax else 0.5)
    for i, m in enumerate(rows):
        r = rank.loc[m]
        col = FINAL_COLOUR.get(m, "#555")
        if np.isfinite(r.lo):
            ax2.plot([r.lo, r.hi], [i, i], color=col, lw=1.5)
        ax2.plot(r.ranking, i, "o", color=col, ms=3.6)
        record("fig6", "b", m, "ranking", r.ranking, r.lo, r.hi)
    for v in LEADERBOARD.values():
        ax2.axvline(v, color="#999", lw=0.6, ls="--")
    ax2.set_xlabel("ranking score (mean of the six cells, 95% CI)\ndashed: Kaggle ranks 4, 3 and 2 (ProtBoost)")
    ax2.grid(axis="x", color="#e5e5e5", lw=0.5)
    ax2.tick_params(axis="y", length=0)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    panel_label(ax, "a")
    panel_label(ax2, "b")
    save(fig, "fig6_overview")


# ------------------------------------------------------------------------------------------ Figure 7: where methods work


def lift_by_count(t: pd.DataFrame, methods: list[str], aspect: str, rng) -> pd.DataFrame:
    d = t[t.aspect == aspect].copy()
    d["bin"] = count_bin(d.visible_count.to_numpy())
    rows = []
    for m in methods:
        for _, _, lab in COUNT_BINS:
            s = d[(d["bin"] == lab) & d[f"ap_{m}"].notna()]
            if len(s) < MIN_TERMS:
                continue
            pt, lo, hi = boot_ratio(s[f"ap_{m}"].to_numpy(), s.prevalence.to_numpy(), s.go_id.to_numpy(), rng)
            rows.append({"method": m, "bin": lab, "lift": pt, "lo": lo, "hi": hi, "n": len(s)})
    return pd.DataFrame(rows)


def area_table(t: pd.DataFrame, feats: pd.DataFrame, methods: list[str], aspect: str, col: str, explode: bool, rng):
    d = t[(t.aspect == aspect) & (t.visible_count >= 5)].join(feats[[col]], on="go_id")
    if explode:
        d[col] = d[col].fillna("").str.split("|")
        d = d.explode(col)
        d = d[d[col] != ""]
    rows = []
    for val, g in d.groupby(col):
        if len(g) < MIN_TERMS:
            continue
        for m in methods:
            pt, lo, hi = boot_ratio(g[f"ap_{m}"].to_numpy(), g.prevalence.to_numpy(), g.go_id.to_numpy(), rng)
            rows.append({"area": val, "method": m, "lift": pt, "lo": lo, "hi": hi, "n": len(g)})
    return pd.DataFrame(rows)


def draw_area(ax, a: pd.DataFrame, methods: list[str], fig: str, panel: str) -> None:
    if a.empty:
        pending(ax, "no GO area with enough terms")
        return
    w = a.pivot_table(index="area", columns="method", values="lift")[methods]
    n = a.groupby("area")["n"].first()
    w = w.loc[w.max(axis=1).sort_values(ascending=False).index]
    rel = np.log2(w.div(w.max(axis=1), axis=0).to_numpy())  # 0 = best method of the row
    ax.imshow(rel, aspect="auto", cmap="Greens", vmin=-2.0, vmax=0.25)
    for i, area in enumerate(w.index):
        for j, m in enumerate(methods):
            v = w.iat[i, j]
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=5.8,
                    fontweight="bold" if rel[i, j] == 0 else "normal", color="white" if rel[i, j] > -0.35 else "#222")  # fmt: skip
            record(fig, panel, m, area, v, n=n[area])
    ax.set_xticks(range(len(methods)), [METHODS[m][0] for m in methods], rotation=40, ha="right")
    ax.set_yticks(range(len(w)), [f"{x} ({n[x]})" for x in w.index], fontsize=5.9)
    ax.tick_params(length=0)
    for s in ("left", "bottom"):
        ax.spines[s].set_visible(False)


def groups_panel(ax, g: pd.DataFrame | None, grouping: str, models: list[str], order: list[str] | None, panel: str,
                 cell: str = "ranking") -> None:  # fmt: skip
    if g is None:
        pending(ax, "groups_where.tsv (export_fig_data.py groups)")
        return
    s = g[(g.grouping == grouping) & (g.cell == cell)]
    labels = order or sorted(s.label.unique())
    labels = [x for x in labels if x in set(s.label)]
    if not labels:
        pending(ax, f"no {grouping} bins")
        return
    off = np.linspace(-0.25, 0.25, len(models)) if len(models) > 1 else [0.0]
    for k, m in enumerate(models):
        sm = s[s.model == m].set_index("label")
        if sm.empty:
            continue
        xs = [i + off[k] for i, lab in enumerate(labels) if lab in sm.index]
        rr = [sm.loc[lab] for lab in labels if lab in sm.index]
        col = FINAL_COLOUR.get(m, "#555")
        ax.plot(xs, [r.wFmax for r in rr], "-o", color=col, ms=3, lw=0.9, label=name_of(m))
        for x, r in zip(xs, rr, strict=True):
            ax.plot([x, x], [r.lo, r.hi], color=col, lw=1.1)
            record("fig7", panel, m, f"{r.name} | {cell}", r.wFmax, r.lo, r.hi, r.n)
    ns = s.drop_duplicates("label").set_index("label")["n"]
    def short(x: str) -> str:
        head, _, rng_ = x.partition(" (")
        head = head.replace("degree ", "").replace(" most novel", "").replace(" closest", "")
        return f"{head}\n{rng_.rstrip(')')}" if rng_ else head

    ticks = [f"{short(x).splitlines()[0]}\nn={int(ns[x])}" for x in labels]
    ax.set_xticks(range(len(labels)), ticks, fontsize=6)
    ax.set_ylabel(("ranking score" if cell == "ranking" else f"{cell} wF$_{{max}}$") + " (95% CI)")
    ax.grid(axis="y", color="#e5e5e5", lw=0.5)


def ordered_bins(labels, prefix_order: list[str]) -> list[str]:
    out = []
    for p in prefix_order:
        out += sorted([x for x in labels if x.startswith(p)])
    return out


def fig7(ctx) -> None:
    rng = np.random.default_rng(0)
    t = read("method_ap_by_term.tsv")
    g = read("groups_where.tsv")
    fig = plt.figure(figsize=(7.2, 6.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 0.8], width_ratios=[1, 1.05], hspace=0.75, wspace=0.95)
    axes = np.array([[fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])], [fig.add_subplot(gs[1, :]), None]], dtype=object)
    ax = axes[0, 0]
    methods = [m for m in SINGLE if t is not None and f"ap_{m}" in t]
    if t is None or not methods:
        pending(ax, "method_ap_by_term.tsv (export_fig_data.py terms)")
    else:
        lb = lift_by_count(t, methods, "BPO", rng)
        x_of = {lab: i for i, (_, _, lab) in enumerate(COUNT_BINS)}
        lb = lb[~(np.isclose(lb.lift, 1) & np.isclose(lb.lo, 1) & np.isclose(lb.hi, 1))]  # the method scores none of these terms
        for m in methods:
            s = lb[lb.method == m]
            xs = [x_of[b] for b in s["bin"]]
            ax.plot(xs, s.lift, "-o", color=METHODS[m][1], ms=2.8, lw=1, label=METHODS[m][0])
            ax.fill_between(xs, s.lo, s.hi, color=METHODS[m][1], alpha=0.12, lw=0)
            for r in s.itertuples():
                record("fig7", "a", m, r.bin, r.lift, r.lo, r.hi, r.n)
        ax.axhline(1, color="k", lw=0.6, ls=":")
        ax.set_yscale("log")
        used = sorted({x_of[b] for b in lb["bin"]})
        ax.set_xticks(used, [COUNT_BINS[i][2] for i in used])
        ax.set_xlabel("training proteins of the term (visible folds)")
        ax.set_ylabel("lift = AP / prevalence (BPO, held-out folds)")
        ax.legend(frameon=False, fontsize=5.8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.24))
    panel_label(ax, "a")
    ax = axes[0, 1]
    if t is None or ctx is None or not methods:
        pending(ax, "method_ap_by_term + go-basic.obo")
    else:
        draw_area(ax, area_table(t, ctx[2], methods, "BPO", "name_class", False, rng), methods, "fig7", "b")
        ax.set_title("lift by kind of BPO term (≥5 training proteins)", fontsize=7, loc="left")
    panel_label(ax, "b")
    labels = None if g is None else ordered_bins(g[g.grouping == "novelty"].label.unique(), ["Q1", "Q2", "Q3", "Q4", "Q5"])
    novelty_differences(axes[1, 0], g, labels, "ranking", "c")
    panel_label(axes[1, 0], "c")
    save(fig, "fig7_where")


NOVELTY_DIFFS = [  # (minuend, subtrahend, label, colour)
    ("gnn", "mlp", "GNN $-$ MLP", BLUE),
    ("fuse_gnn", "fuse_seq", "(ensemble + GNN) $-$ ensemble", "#053061"),
    ("gnn", "fuse_seq", "GNN alone $-$ ensemble", ORANGE),
]


def novelty_differences(ax, g: pd.DataFrame | None, labels: list[str] | None, cell: str, panel: str) -> None:
    """Differences between models by novelty quintile (point estimates of the paired, threshold-re-maximised scores)."""
    if g is None or not labels:
        pending(ax, "groups_where.tsv (export_fig_data.py groups)")
        return
    s = g[(g.grouping == "novelty") & (g.cell == cell)].set_index(["model", "label"])["wFmax"]
    xs = np.arange(len(labels))
    for a, b, lab, col in NOVELTY_DIFFS:
        if not all((a, x) in s.index and (b, x) in s.index for x in labels):
            continue
        d = np.array([s[(a, x)] - s[(b, x)] for x in labels])
        ax.plot(xs, d, "-o", color=col, ms=4, lw=1.6 if a == "gnn" and b == "fuse_seq" else 1.1, label=lab)
        for x, v, lb in zip(xs, d, labels, strict=True):
            record("fig7", panel, f"{a}-{b}", f"{lb} | {cell}", v)
        ax.annotate(f"{d[0]:+.3f}", (xs[0], d[0]), textcoords="offset points", xytext=(-8, 0), ha="right", va="center",
                    fontsize=6.5, color=col)  # fmt: skip
        ax.annotate(f"{d[-1]:+.3f}", (xs[-1], d[-1]), textcoords="offset points", xytext=(8, 0), ha="left", va="center",
                    fontsize=6.5, color=col)  # fmt: skip
    ax.axhline(0, color="k", lw=0.7)
    ns = g[(g.grouping == "novelty") & (g.cell == cell)].drop_duplicates("label").set_index("label")["n"]
    head = [x.partition(" (")[0].replace(" most novel", "\nmost novel").replace(" closest", "\nclosest") for x in labels]
    ax.set_xticks(xs, [f"{h}\nn={int(ns[x])}" for h, x in zip(head, labels, strict=True)], fontsize=6.5)
    ax.set_xlim(-0.6, len(labels) - 0.4)
    ax.set_xlabel("test proteins in five equal groups by ProtT5 cosine to their nearest training protein")
    ax.set_ylabel("difference in ranking score" if cell == "ranking" else f"difference in {cell} wF$_{{max}}$")
    ax.grid(axis="y", color="#e5e5e5", lw=0.5)
    ax.legend(frameon=False, fontsize=7, loc="upper right", bbox_to_anchor=(0.99, 0.66))


def fig_supplement(ctx) -> None:
    rng = np.random.default_rng(1)
    t = read("method_ap_by_term.tsv")
    if t is not None and ctx is not None:
        methods = [m for m in METHODS if f"ap_{m}" in t and m != "zero_shot"]
        a = area_table(t, ctx[2], methods, "BPO", "branches", True, rng)
        fig, ax = plt.subplots(figsize=(4.2, 0.2 * max(a.area.nunique(), 4) + 1.2))
        draw_area(ax, a, methods, "figS_branches", "a")
        ax.set_title("lift by top-level BPO branch (≥5 training proteins, OOF)", fontsize=7, loc="left")
        save(fig, "figS_branches")
    g = read("groups_where.tsv")
    if g is not None:
        s = g[(g.grouping == "species") & (g.cell == "ranking")]
        models = [m for m in ("rel_blast_CAFA5", "rel_prott5_cosine_3", "mlp", "gnn", "fuse_gnn", "stack_all") if m in set(s.model)]
        order = list(s.drop_duplicates("label").sort_values("n", ascending=False).label)
        order = [x for x in order if x != "other"] + (["other"] if "other" in order else [])
        fig, ax = plt.subplots(figsize=(4.6, 0.32 * len(order) + 1.0))
        off = np.linspace(-0.3, 0.3, len(models))
        for k, m in enumerate(models):
            sm = s[s.model == m].set_index("label")
            for i, lab in enumerate(order):
                if lab not in sm.index or not np.isfinite(sm.loc[lab, "wFmax"]):
                    continue
                r = sm.loc[lab]
                ax.plot([r.lo, r.hi], [i + off[k]] * 2, color=FINAL_COLOUR.get(m, "#555"), lw=1.1)
                ax.plot(r.wFmax, i + off[k], "o", color=FINAL_COLOUR.get(m, "#555"), ms=2.8, label=name_of(m) if i == 0 else None)
                record("figS_species", "a", m, lab, r.wFmax, r.lo, r.hi, r.n)
        ns = s.drop_duplicates("label").set_index("label")["n"]
        ax.set_yticks(range(len(order)), [f"{x} (n={int(ns[x])})" for x in order], fontsize=6.5)
        ax.invert_yaxis()
        ax.set_xlabel("ranking score (95% CI, CAFA5 final)")
        ax.grid(axis="x", color="#e5e5e5", lw=0.5)
        ax.legend(frameon=False, fontsize=5.8, loc="lower right")
        save(fig, "figS_species")


# ------------------------------------------------------------------------------------------ Figure 8: zero-shot


def zero_shot_terms(run: str, ctx) -> pd.DataFrame | None:
    rd = EXT / "zero_shot" / run
    if ctx is None or not list(rd.glob("fold*_ap_by_term.tsv")):
        return None
    go, struct, _ = ctx
    ia_path = first_existing(FD / "IA_t0.tsv", FD / "IA_t0.tsv.gz", ROOT / "data_cafa5" / "raw" / "eval" / "full_evaluation" / "IA_t0.tsv")
    ia = pd.read_csv(ia_path, sep="\t", header=None, names=["go_id", "ia"]).set_index("go_id")["ia"] if ia_path else None
    vc = first_existing(FD / "visible_counts.tsv", FD / "visible_counts.tsv.gz")
    counts = PROF.load_counts(vc, ROOT / "data_cafa5" / "processed") if vc else None
    t = PROF.describe(PROF.load_ap(rd), go, struct, ia, counts)
    story = rd / "zero_shot_story_all_terms.tsv"
    if story.exists():
        st = pd.read_csv(story, sep="\t")[["fold", "aspect", "go_id", "ap_parent_gnn", "beats_parent"]]
        t = t.merge(st, on=["fold", "aspect", "go_id"], how="left")
    return PROF.bins(t)


def lift_rows(ax, d: pd.DataFrame, col: str, panel: str, rng, order: list[str] | None = None) -> None:
    """Lift with 95% interval per category of ``col`` (tail terms, BPO); grey tick: parent baseline when available."""
    rows = []
    for val, g in d.groupby(col):
        if len(g) < MIN_TERMS or val in ("nan", "None"):
            continue
        pt, lo, hi = boot_ratio(g.ap_cal.to_numpy(), g.prevalence.to_numpy(), g.go_id.to_numpy(), rng)
        par = np.nan
        if "ap_parent_gnn" in g and g.ap_parent_gnn.notna().sum() >= MIN_TERMS:
            gp = g[g.ap_parent_gnn.notna()]
            par = gp.ap_parent_gnn.mean() / gp.prevalence.mean()
        rows.append((val, pt, lo, hi, par, len(g)))
    if not rows:
        pending(ax, f"too few terms per {col}")
        return
    rows = [r for r in rows if order is None or r[0] in order]
    rows.sort(key=(lambda r: order.index(r[0])) if order else (lambda r: -r[1]))
    for i, (val, pt, lo, hi, par, n) in enumerate(rows):
        ax.plot([lo, hi], [i, i], color=ORANGE, lw=1.4)
        ax.plot(pt, i, "o", color=ORANGE, ms=3.4)
        if np.isfinite(par):
            ax.plot(par, i, "|", color="#555", ms=7, mew=1.3)
        record("fig8", panel, col, val, pt, lo, hi, n)
        if np.isfinite(par):
            record("fig8", panel, f"{col} parent baseline", val, par, n=n)
    ax.set_yticks(range(len(rows)), [wrap(f"{r[0]} ({r[5]})", 20) for r in rows], fontsize=6.0)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.axvline(1, color="k", lw=0.6, ls=":")
    ax.grid(axis="x", color="#e5e5e5", lw=0.5)
    ax.set_xlabel("lift (AP / prevalence)")


def fig8(run: str, ctx) -> None:
    rng = np.random.default_rng(2)
    t = zero_shot_terms(run, ctx)
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.8), gridspec_kw={"hspace": 0.8, "wspace": 1.25})
    axes = axes.ravel()
    tail = None if t is None else t[(t["aspect"] == "BPO") & (t["tail"] == "tail (<5)")]
    ax = axes[0]
    if tail is None or "ap_parent_gnn" not in tail or tail.ap_parent_gnn.notna().sum() == 0:
        pending(ax, "zero_shot --evaluate (parent baseline)")
    else:
        s = tail[tail.ap_parent_gnn.notna()]
        lo = max(1e-4, float(min(s.ap_cal.min(), s.ap_parent_gnn.min())))
        for grp, col in (("rare", BLUE), ("zero", ORANGE)):
            q = s[s.group == grp]
            ax.scatter(np.clip(q.ap_parent_gnn, lo, 1), np.clip(q.ap_cal, lo, 1), s=3, color=col, alpha=0.35, lw=0,
                       label=f"{'never annotated' if grp == 'zero' else '1-4 proteins'} ({len(q)})")  # fmt: skip
        ax.plot([lo, 1], [lo, 1], color="k", lw=0.6)
        ax.set_xscale("log")
        ax.set_yscale("log")
        share = float((s.ap_cal > s.ap_parent_gnn).mean())
        ax.text(0.03, 0.97, f"above diagonal: {100 * share:.0f}%", transform=ax.transAxes, fontsize=6.3, va="top")
        record("fig8", "a", "share above parent baseline", "BPO tail", share, n=len(s))
        ax.set_xlabel("AP, parent baseline (GNN)")
        ax.set_ylabel("AP, zero-shot")
        ax.legend(frameon=False, fontsize=5.6, loc="upper center", bbox_to_anchor=(0.5, -0.3), markerscale=3)
    panel_label(ax, "a")
    specs = [
        (axes[1], "name_class", "kind of term", None),
        (axes[2], "depth_bin", "depth in GO", ["<=3", "4-5", "6-7", "8-9", ">=10"]),
        (axes[3], "anchor_trained_bin" if t is not None and "anchor_trained_bin" in t else "anchor_bin",
         "X in 'regulation of X' etc.", None),
        (axes[4], "parent_count_bin", "rarest parent: proteins", ["0", "1-4", "5-49", "50-499", ">=500"]),
    ]  # fmt: skip
    for k, (ax, col, title, order) in enumerate(specs):
        if tail is None or col not in tail:
            pending(ax, f"{col} (needs {'visible_counts' if 'count' in col or 'trained' in col else 'zero-shot terms'})")
        else:
            lift_rows(ax, tail, col, "bcde"[k], rng, order)
            ax.set_title(title, fontsize=7, loc="left")
        panel_label(ax, "bcde"[k])
    ax = axes[5]
    summ = sorted((EXT / "zs_hybrid").glob(f"*_{run}/tail_ap_summary.tsv")) if (EXT / "zs_hybrid").exists() else []
    if not summ:
        pending(ax, f"zs_hybrid oof --zs-run {run}")
    else:
        s = pd.read_csv(summ[0], sep="\t")
        s = s[s.aspect == "BPO"].set_index("group")
        cols = [("ap_zero_shot", "zero-shot", ORANGE), ("ap_parent", "parent baseline", GREY), ("ap_hybrid", "hybrid", "#000")]
        for i, grp in enumerate([x for x in ("zero", "rare") if x in s.index]):
            for j, (c, lab, col) in enumerate(cols):
                v = s.loc[grp, c] / s.loc[grp, "prevalence"]
                ax.bar(i + (j - 1) * 0.26, v, width=0.24, color=col, label=lab if i == 0 else None)
                record("fig8", "f", lab, grp, v, n=s.loc[grp, "terms"])
        ax.set_xticks([0, 1], ["never\nannotated", "1-4\nproteins"], fontsize=6.3)
        ax.set_yscale("log")
        ax.set_ylabel("lift (BPO, OOF)")
        ax.legend(frameon=False, fontsize=5.6, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=3)
        pr = summ[0].parent / "paired.tsv"
        if pr.exists():
            p = pd.read_csv(pr, sep="\t").set_index("aspect")
            if "BPO" in p.index:
                r = p.loc["BPO"]
                ax.set_title(f"hybrid − stacker, BPO wFmax\n{r['diff']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}]",
                             fontsize=6.5, loc="left")  # fmt: skip
                record("fig8", "f", "hybrid - base wFmax", "BPO", r["diff"], r["lo"], r["hi"])
    panel_label(ax, "f")
    save(fig, "fig8_zero_shot")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zs-run", default="v2")
    ap.add_argument("--only", default="6,7,8,S", help="figures to draw: any of 6,7,8,S")
    a = ap.parse_args(argv)
    which = set(a.only.split(","))
    ctx = go_context() if which & {"7", "8", "S"} else None
    if ctx is None and which & {"7", "8", "S"}:
        print("go-basic.obo not found (fig_data/ or data_cafa5/raw/eval/full_evaluation/): GO panels will be pending")
    if "6" in which:
        fig6()
    if "7" in which:
        fig7(ctx)
    if "S" in which:
        fig_supplement(ctx)
    if "8" in which:
        fig8(a.zs_run, ctx)
    FIG.mkdir(exist_ok=True)
    pd.DataFrame(VALUES).to_csv(FIG / "fig_where_values.tsv", sep="\t", index=False)
    print("wrote figures/fig_where_values.tsv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
