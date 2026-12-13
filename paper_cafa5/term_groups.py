#!/usr/bin/env python
"""Which groups of GO terms the models predict well: terms pooled under their ancestor at a fixed depth of GO.

    python paper_cafa5/term_groups.py                         # depth 5, ranked by the GNN
    python paper_cafa5/term_groups.py --depth 3               # coarser groups (carbohydrate metabolic process sits at 3)
    python paper_cafa5/term_groups.py --model stack_plus      # rank by another method of method_ap_by_term.tsv
    python paper_cafa5/term_groups.py --min-train 5           # only terms with >= 5 training proteins (as Figure 7b)

A group is one GO term at the chosen depth together with all its descendants. Depth is the shortest is_a/part_of path to
the aspect root (root = 0), as in zero_shot_profile.go_structure; GO:0005975 carbohydrate metabolic process has depth 3,
GO:0006006 glucose metabolic process depth 5. A term can sit in several groups; terms above the cut are in none.

Accuracy of a term = its out-of-fold AP, averaged over the folds where it has positives (method_ap_by_term.tsv, the same
term-centric numbers as Figure 7). Accuracy of a group = mean AP over its terms, 95% interval by resampling terms.
Lift = sum AP / sum prevalence (1 = random ranking). Only groups with at least --min-terms terms are ranked. When two
groups share most of their terms (overlap >= --max-overlap of the smaller one), only the better-placed one is listed.
AP comes from the stacker's input files, which keep each protein's 200 best terms; a term that no protein has in its
list scores its prevalence (lift 1). Groups of very rare terms therefore sit at the bottom for every method.

Outputs (DEPTH = the --depth value):
  paper_cafa5/tables/term_groups_dDEPTH.tsv          every group, every method (mean AP, lift, n terms)
  paper_cafa5/tables/term_groups_dDEPTH.md           top and bottom 10 per aspect, for reading
  paper_cafa5/tables/thesis_term_groups_dDEPTH.tex   the same as a LaTeX table
  paper_cafa5/figures/figS_term_groups_dDEPTH.pdf/png
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FD = ROOT / "reports" / "cafa5" / "fig_data"
TAB = HERE / "tables"
FIG = HERE / "figures"
ASPECTS = [("BPO", "Biological process"), ("CCO", "Cellular component"), ("MFO", "Molecular function")]
LABEL = {"blast": "BLAST", "knn": "ProtT5 kNN", "mlp": "MLP", "net": "label propagation", "gnn": "GNN",
         "stack_plus": "stacker", "zero_shot": "zero-shot"}  # fmt: skip
COMPARE = ["mlp", "gnn", "stack_plus"]  # columns of the printed tables, next to the ranking model
BLUE, ORANGE, GREY = "#2166ac", "#d6604d", "#8c8c8c"
BOOT = 1000
plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 6.8,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "savefig.dpi": 300,
})  # fmt: skip


def module(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def read(stem: str) -> pd.DataFrame:
    for p in (FD / stem, FD / f"{stem}.gz"):
        if p.exists():
            return pd.read_csv(p, sep="\t")
    raise SystemExit(f"missing {FD / stem} (export_fig_data.py terms, on the cluster)")


def obo_path() -> Path:
    full = ROOT / "data_cafa5" / "raw" / "eval" / "full_evaluation" / "go-basic.obo"
    for p in (FD / "go-basic.obo.gz", FD / "go-basic.obo", full):
        if p.exists():
            return p
    raise SystemExit("missing go-basic.obo")


# ------------------------------------------------------------------------------------------ groups


def term_table(t: pd.DataFrame) -> pd.DataFrame:
    """One row per (aspect, term): AP of every method and prevalence averaged over folds."""
    ap = [c for c in t if c.startswith("ap_")]
    agg = {c: "mean" for c in [*ap, "prevalence", "visible_count"]}
    out = t.groupby(["aspect", "go_id"]).agg(agg)
    out["folds"] = t.groupby(["aspect", "go_id"]).size()
    return out.reset_index()


def memberships(terms: pd.DataFrame, go: pd.DataFrame, depth: pd.Series, d: int) -> pd.DataFrame:
    """(aspect, go_id, group) for every term under a GO term of depth d (the term itself included)."""
    ids = set(go.index)
    parents = {t: [p for p in ps if p in ids] for t, ps in go["parents"].items()}
    anc: dict[str, set[str]] = {}

    def ancestors(t: str) -> set[str]:
        if t not in anc:
            seen, stack = {t}, [t]
            while stack:
                for p in parents.get(stack.pop(), []):
                    if p not in seen:
                        seen.add(p)
                        stack.append(p)
            anc[t] = seen
        return anc[t]

    rows = []
    for asp, t in zip(terms.aspect, terms.go_id, strict=True):
        if t not in ids:
            continue
        for a in ancestors(t):
            if depth.get(a) == d:
                rows.append((asp, t, a))
    return pd.DataFrame(rows, columns=["aspect", "go_id", "group"])


def mean_ci(x: np.ndarray, rng) -> tuple[float, float]:
    if len(x) < 3:
        return np.nan, np.nan
    m = x[rng.integers(0, len(x), size=(BOOT, len(x)))].mean(axis=1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def group_table(terms: pd.DataFrame, member: pd.DataFrame, names: pd.Series, model: str, rng) -> pd.DataFrame:
    methods = [c[3:] for c in terms if c.startswith("ap_")]
    d = member.merge(terms, on=["aspect", "go_id"])
    rows = []
    for (asp, g), s in d.groupby(["aspect", "group"], sort=False):
        r = {"aspect": asp, "group": g, "name": names.get(g, ""), "n_terms": len(s),
             "median_train": float(s.visible_count.median()), "mean_prevalence": float(s.prevalence.mean())}  # fmt: skip
        for m in methods:
            r[f"ap_{m}"] = float(s[f"ap_{m}"].mean())
            r[f"lift_{m}"] = float(s[f"ap_{m}"].sum() / s.prevalence.sum())
        r["lo"], r["hi"] = mean_ci(s[f"ap_{model}"].to_numpy(), rng)
        r["terms"] = "|".join(sorted(s.go_id))
        rows.append(r)
    return pd.DataFrame(rows)


def pick(g: pd.DataFrame, n: int, max_overlap: float) -> pd.DataFrame:
    """The first n rows of g whose terms overlap no row picked before by >= max_overlap of the smaller group."""
    kept, sets = [], []
    for i, r in g.iterrows():
        s = set(r.terms.split("|"))
        if any(len(s & o) >= max_overlap * min(len(s), len(o)) for o in sets):
            continue
        kept.append(i)
        sets.append(s)
        if len(kept) == n:
            break
    return g.loc[kept]


def top_bottom(groups: pd.DataFrame, model: str, n: int, min_terms: int, max_overlap: float) -> pd.DataFrame:
    out = []
    for asp, _ in ASPECTS:
        g = groups[(groups.aspect == asp) & (groups.n_terms >= min_terms)]
        g = g.sort_values(f"ap_{model}", ascending=False)
        top = pick(g, n, max_overlap).assign(end="top")
        bottom = pick(g.iloc[::-1], n, max_overlap).assign(end="bottom")
        bottom = bottom[~bottom.group.isin(top.group)]  # an aspect with few groups: no group in both lists
        out += [top.assign(rank=range(1, len(top) + 1)), bottom.assign(rank=range(1, len(bottom) + 1))]
    return pd.concat(out, ignore_index=True)


# ------------------------------------------------------------------------------------------ output


def markdown(sel: pd.DataFrame, groups: pd.DataFrame, model: str, d: int, min_terms: int, min_train: int) -> list[str]:
    cols = [m for m in COMPARE if f"ap_{m}" in sel]
    train = f" and at least {min_train} training proteins" if min_train else ""
    lines = [f"# GO term groups at depth {d}, ranked by mean out-of-fold AP of the {LABEL.get(model, model)}", "",
             f"Group = a GO term at depth {d} (root = 0) and all its descendants; at least {min_terms} terms with "
             f"held-out positives{train}. AP is averaged over folds per term, then over the terms of the group. "
             "Lift = sum AP / sum prevalence (1 = chance). Train = median training proteins per term. "
             "AP 0.000 with lift near 1: no protein had these terms among its 200 best scores.", ""]  # fmt: skip
    for asp, title in ASPECTS:
        n_all = int(((groups.aspect == asp) & (groups.n_terms >= min_terms)).sum())
        for end, word in (("top", "most accurate"), ("bottom", "least accurate")):
            s = sel[(sel.aspect == asp) & (sel.end == end)]
            lines += [f"## {title}: {len(s)} {word} of {n_all} groups", "",
                      "| # | GO term | name | terms | train | " + " | ".join(f"AP {LABEL[m]}" for m in cols)
                      + f" | 95% CI ({LABEL.get(model, model)}) | lift |",
                      "|" + "---|" * (7 + len(cols))]  # fmt: skip
            for r in s.itertuples():
                aps = " | ".join(f"{getattr(r, f'ap_{m}'):.3f}" for m in cols)
                lines.append(f"| {r.rank} | {r.group} | {r.name} | {r.n_terms} | {r.median_train:.0f} | {aps} | "
                             f"{r.lo:.3f}–{r.hi:.3f} | {getattr(r, f'lift_{model}'):.0f} |")  # fmt: skip
            lines.append("")
    return lines


def tex(s: str) -> str:
    return s.replace("\\", "\\textbackslash{}").replace("&", "\\&").replace("%", "\\%").replace("_", "\\_").replace("#", "\\#")


def latex(sel: pd.DataFrame, model: str) -> list[str]:
    cols = [m for m in COMPARE if f"ap_{m}" in sel]
    lines = [r"\begin{tabular}{rllr" + "c" * len(cols) + "}", r"\toprule",
             " & GO term & Name & Terms & " + " & ".join(LABEL[m] for m in cols) + r" \\", r"\midrule"]  # fmt: skip
    for asp, title in ASPECTS:
        for end, word in (("top", "most accurate"), ("bottom", "least accurate")):
            s = sel[(sel.aspect == asp) & (sel.end == end)]
            if s.empty:
                continue
            lines.append(rf"\multicolumn{{{4 + len(cols)}}}{{l}}{{\emph{{{title}, {word}}}}} \\")
            for r in s.itertuples():
                best = max(getattr(r, f"ap_{m}") for m in cols)
                vals = [f"{getattr(r, f'ap_{m}'):.3f}" for m in cols]
                vals = [rf"\textbf{{{v}}}" if np.isclose(float(v), round(best, 3)) else v for v in vals]
                lines.append(f"{r.rank} & {r.group} & {tex(r.name)} & {r.n_terms} & " + " & ".join(vals) + r" \\")
            lines.append(r"\addlinespace")
    lines[-1] = r"\bottomrule"
    return [*lines, r"\end{tabular}"]


def figure(sel: pd.DataFrame, model: str, d: int, path: Path) -> None:
    def rows(asp: str) -> pd.DataFrame:
        s = sel[sel.aspect == asp]
        return pd.concat([s[s.end == "top"], s[s.end == "bottom"].iloc[::-1]])

    parts = [rows(asp) for asp, _ in ASPECTS]
    fig, axes = plt.subplots(3, 1, figsize=(5.2, 0.145 * sum(map(len, parts)) + 1.6), sharex=True,
                             gridspec_kw={"height_ratios": [max(len(s), 1) for s in parts], "hspace": 0.18})  # fmt: skip
    for ax, (_, title), s in zip(axes, ASPECTS, parts, strict=True):
        y = np.arange(len(s))
        ax.hlines(y, s.lo, s.hi, color=BLUE, lw=1)
        ax.plot(s[f"ap_{model}"], y, "o", color=BLUE, ms=3, label=LABEL.get(model, model))
        if model != "mlp" and "ap_mlp" in s:
            ax.plot(s.ap_mlp, y, "|", color=ORANGE, ms=6, mew=1.2, label="MLP")
        n_top = int((s.end == "top").sum())
        if 0 < n_top < len(s):
            ax.axhline(n_top - 0.5, color=GREY, lw=0.6, ls="--")
        ax.set_yticks(y, [f"{n[:52]}{'…' if len(n) > 52 else ''} ({k})" for n, k in zip(s.name, s.n_terms, strict=True)])
        ax.set_ylim(len(s) - 0.5, -0.5)
        ax.text(1.0, 1.0, title, transform=ax.transAxes, ha="right", va="bottom", fontsize=8.5, fontweight="bold")
        ax.set_xlim(0, 1)
        ax.grid(axis="x", color="#e5e5e5", lw=0.5)
        ax.tick_params(axis="y", length=0)
    axes[-1].set_xlabel(f"mean AP of the group's terms (out of fold, 95% CI); groups at depth {d}, number of terms in brackets\n"
                        "10 most accurate groups above the dashed line, 10 least accurate below")  # fmt: skip
    axes[0].legend(frameon=False, fontsize=6.5, loc="lower right")
    for ext in ("pdf", "png"):
        fig.savefig(path.with_suffix(f".{ext}"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--depth", type=int, default=5, help="depth of the group terms below the aspect root (root = 0)")
    ap.add_argument("--model", default="gnn", help="method that ranks the groups (an ap_ column of method_ap_by_term)")
    ap.add_argument("--n", type=int, default=10, help="groups listed at each end")
    ap.add_argument("--min-terms", type=int, default=10, help="smallest group that is ranked")
    ap.add_argument("--min-train", type=int, default=0, help="leave out terms with fewer training proteins (fold mean)")
    ap.add_argument("--max-overlap", type=float, default=0.8, help="skip a group sharing this share of its terms with "
                    "one listed before (1 = list every group)")  # fmt: skip
    a = ap.parse_args()
    prof = module("zero_shot_profile")
    go = prof.read_obo(obo_path())
    depth = prof.go_structure(go)["depth"]
    raw = read("method_ap_by_term.tsv")
    if f"ap_{a.model}" not in raw:
        raise SystemExit(f"no ap_{a.model} in method_ap_by_term.tsv")
    terms = term_table(raw)
    terms = terms[terms.visible_count >= a.min_train]
    member = memberships(terms, go, depth, a.depth)
    groups = group_table(terms, member, go["name"], a.model, np.random.default_rng(0))
    sel = top_bottom(groups, a.model, a.n, a.min_terms, a.max_overlap)
    stem = f"term_groups_d{a.depth}" + ("" if a.model == "gnn" else f"_{a.model}") + (f"_min{a.min_train}" if a.min_train else "")
    TAB.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    groups = groups.sort_values(["aspect", f"ap_{a.model}"], ascending=[True, False])
    groups.to_csv(TAB / f"{stem}.tsv", sep="\t", index=False, float_format="%.4g")
    (TAB / f"{stem}.md").write_text("\n".join(markdown(sel, groups, a.model, a.depth, a.min_terms, a.min_train)) + "\n")
    (TAB / f"thesis_{stem}.tex").write_text("\n".join(latex(sel, a.model)) + "\n")
    figure(sel, a.model, a.depth, FIG / f"figS_{stem}")
    covered = member.drop_duplicates(["aspect", "go_id"]).groupby("aspect").size()
    for asp, _ in ASPECTS:
        n = int((terms.aspect == asp).sum())
        k = int(((groups.aspect == asp) & (groups.n_terms >= a.min_terms)).sum())
        print(f"{asp}: {covered.get(asp, 0)} of {n} terms in a depth-{a.depth} group; {k} groups with >= {a.min_terms} terms")
    for p in (f"tables/{stem}.tsv", f"tables/{stem}.md", f"tables/thesis_{stem}.tex", f"figures/figS_{stem}.pdf"):
        print("wrote", p)


if __name__ == "__main__":
    main()
