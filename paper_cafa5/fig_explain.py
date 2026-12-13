#!/usr/bin/env python
"""Six paper figures on where the network helps and why the models predict what they predict.

    python paper_cafa5/fig_explain.py                 # every figure whose inputs exist; the others say what to run
    python paper_cafa5/fig_explain.py --only landscape,winner --zs-run v4

  landscape  the BP ontology to depth 3 (--depth) as an icicle (width = terms, colour = GNN minus MLP mean out-of-fold AP)
             <- reports/cafa5/fig_data/method_ap_by_term.tsv, go-basic.obo.gz
  handoff    share of the stacker's |log-odds| per input against the term's training count, per aspect
             <- reports/cafa5stack_ext/explain/stacker_contrib.tsv (explain stacker)
  anatomy    zero-shot: mean logit parts by term rarity, right vs wrong, and one worked example (waterfall + nearest
             trained terms) <- reports/cafa5stack_ext/zero_shot/<run>/explain_parts.tsv, explain_examples.tsv
  ego        a prediction the network makes and sequence does not: the members' scores for the term (left) and the
             protein's neighbours on a ring (right; edge width = contribution to the GNN logit, colour = the link's main
             evidence, filled = the neighbour carries the term). Default case: among proteins in the most novel fifth with
             MLP < 0.2 and GNN > 0.5, the largest (GNN - MLP) x ia; --case overrides
             <- reports/cafa5stack_ext/explain/cases.tsv, neighbours.tsv, neighbour_channels.tsv (explain gnn + report),
             data_cafa5stack/ext/explain/stacker/cases.tsv, reports/cafa5/fig_data/protein_props.tsv
  faith      can the explanations be trusted: deletion curves of each ranking (share of the network part removed with the
             top k neighbours), the model-randomisation test, and each STRING channel's share of what the GNN uses against
             its share of the evidence on the links <- reports/cafa5stack_ext/explain/faithfulness_curves.tsv, sanity.tsv,
             channels_exact.tsv (explain gnn --channels --faithfulness, then report),
             data_cafa5stack/ext/explain/exact/channels.tsv
  channels   supplementary: the exact channel shares of the network part per sub-ontology <- channels_exact.tsv
  winner     which method has the highest mean term AP in each cell of term training count x protein novelty
             <- reports/cafa5/fig_data/novelty_ap_by_term.tsv (export_fig_data.py --only novelty)

Outputs: paper_cafa5/figures/fig_<name>.pdf/.png. Nothing here reads ground truth.
"""

from __future__ import annotations

import argparse
import gzip
import importlib.util
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from go_labels import relabel_fig
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FD = ROOT / "reports" / "cafa5" / "fig_data"
EXT = ROOT / "reports" / "cafa5stack_ext"
FIG = HERE / "figures"
FIGS = ("landscape", "handoff", "anatomy", "ego", "winner", "faith", "channels")
FAITH_COLOURS = {"ig": "#2166ac", "gnnexplainer": "#762a83", "label": "#1b7837", "weight": "#e08214", "degree": "#8c8c8c",
                 "random": "#bdbdbd"}  # fmt: skip
FAITH_LABELS = {"ig": "integrated gradients", "gnnexplainer": "GNNExplainer", "label": "carriers first", "weight": "edge weight",
                "degree": "hubs first", "random": "random"}  # fmt: skip
CHANNEL_COLOURS = {"textmining": "#b2abd2", "database": "#fdb863", "experimental": "#e66101", "coexpression": "#5e3c99",
                   "shared partners": "#4dac26", "neighborhood": "#92c5de", "cooccurence": "#0571b0", "fusion": "#ca0020",
                   "unknown": "#d9d9d9"}  # fmt: skip
COLOURS = {
    "blast": "#a6761d", "knn": "#e6ab02", "mlp": "#1b9e77", "net": "#8c8c8c", "gnn": "#2166ac", "gnn_go": "#762a83",
    "stack_plus": "#000000", "zero_shot": "#d6604d", "agreement": "#bdbdbd", "term": "#fdb863", "protein": "#b2abd2",
}  # fmt: skip
LABELS = {"blast": "BLAST", "knn": "ProtT5 kNN", "mlp": "MLP", "net": "label propagation", "gnn": "GNN",
          "gnn_go": "GNN-GO", "stack_plus": "stacker", "zero_shot": "zero-shot"}  # fmt: skip
PART_COLOURS = {"embed": "#2166ac", "term_bias": "#92c5de", "prior": "#bababa", "nbr_string": "#1b7837",
                "nbr_shared_partners": "#a6dba0", "weak_iea": "#d6604d", "weak_homology": "#f4a582",
                "weak_phylogenetic": "#fddbc7", "weak_nbr_string": "#762a83", "weak_nbr_shared_partners": "#c2a5cf"}  # fmt: skip
plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "savefig.dpi": 300,
})  # fmt: skip


class Missing(Exception):
    pass


def read(path: Path, how: str) -> pd.DataFrame:
    for p in (path, Path(str(path) + ".gz")):
        if p.exists():
            return pd.read_csv(p, sep="\t")
    raise Missing(f"{path}: {how}")


def save(fig, name: str) -> None:
    FIG.mkdir(exist_ok=True)
    relabel_fig(fig)  # BP, MF, CC as in GO usage
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"fig_{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("wrote", f"figures/fig_{name}.pdf")


def go_names() -> dict[str, str]:
    for p in (FD / "go-basic.obo.gz", FD / "go-basic.obo"):
        if p.exists():
            opener = gzip.open if p.suffix == ".gz" else open
            out, cur = {}, None
            with opener(p, "rt") as fh:
                for line in fh:
                    if line.startswith("id: "):
                        cur = line[4:].strip()
                    elif line.startswith("name: ") and cur:
                        out[cur] = line[6:].strip()
            return out
    return {}


def short(s: str, n: int) -> str:
    return s if len(s) <= n else s[: n - 1] + "…"


# ------------------------------------------------------------------------------------------ 1 landscape


def module(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def landscape_tree(t: pd.DataFrame, go: pd.DataFrame, depth_of: pd.Series, max_depth: int) -> pd.DataFrame:
    """A tree over the BP DAG: every term follows one chain of ancestors (each level the parent on a shortest path that
    covers most terms), so the widths nest. Returns one row per node: level, go_id, parent, terms, gain."""
    ids = set(go.index)
    parents = {k: [p for p in v if p in ids] for k, v in go["parents"].items()}
    terms = t.index.to_numpy()
    anc_cache: dict[str, set[str]] = {}

    def anc(x):
        if x not in anc_cache:
            seen, st = {x}, [x]
            while st:
                for p in parents.get(st.pop(), []):
                    if p not in seen:
                        seen.add(p)
                        st.append(p)
            anc_cache[x] = seen
        return anc_cache[x]

    cover: dict[str, int] = {}
    for x in terms:
        for a in anc(x):
            if depth_of.get(a, 99) <= max_depth:
                cover[a] = cover.get(a, 0) + 1
    path_rows = []
    for x in terms:
        d = int(depth_of.get(x, -1))
        if d < 1:
            continue
        node = x
        if d > max_depth:  # start at the covering ancestor at the deepest level
            cands = [a for a in anc(x) if depth_of.get(a) == max_depth]
            node = max(cands, key=lambda a: cover.get(a, 0))
            d = max_depth
        chain = [node]
        while d > 1:
            ps = [p for p in parents.get(chain[-1], []) if depth_of.get(p) == d - 1]
            chain.append(max(ps, key=lambda a: cover.get(a, 0)))
            d -= 1
        top_down = chain[::-1]  # level 1 first
        for lev, g in enumerate(top_down, 1):
            path_rows.append((x, lev, g, top_down[lev - 2] if lev > 1 else "root"))
    pr = pd.DataFrame(path_rows, columns=["term", "level", "go_id", "parent"])
    pr = pr.join(t[["gain"]], on="term")
    par = dict(zip(zip(pr["go_id"], pr["level"], strict=True), pr["parent"], strict=True))
    nodes = pr.groupby(["level", "go_id"]).agg(terms=("term", "nunique"), gain=("gain", "mean")).reset_index()
    nodes["parent"] = [par.get((g, lv), "root") for g, lv in zip(nodes["go_id"], nodes["level"], strict=True)]
    return nodes


def fig_landscape(args) -> None:
    t = read(FD / "method_ap_by_term.tsv", "export_fig_data.py --only terms")
    prof = module("zero_shot_profile")
    obo = next((p for p in (FD / "go-basic.obo.gz", FD / "go-basic.obo") if p.exists()), None)
    if obo is None:
        raise Missing("go-basic.obo in fig_data: export_fig_data.py --only copy")
    go = prof.read_obo(obo)
    depth = prof.go_structure(go)["depth"]
    b = t[t.aspect == "BPO"].groupby("go_id")[["ap_gnn", "ap_mlp"]].mean()
    b["gain"] = b["ap_gnn"] - b["ap_mlp"]
    nodes = landscape_tree(b, go, depth, args.depth)
    names = go["name"].to_dict()
    # lay out level by level, children in their parent's span, sorted by gain
    span = {"root": (0.0, float(len(b)))}
    fig, ax = plt.subplots(figsize=(7.2, 0.9 + 0.75 * args.depth))
    # nearly every group gains: a scale centred at 0 that spends most of its colours on the positive side
    big = nodes[nodes["terms"] >= 20]["gain"]
    top = max(0.05, float(np.nanquantile(big, 0.98))) if len(big) else 0.15
    norm = TwoSlopeNorm(vmin=-top / 3, vcenter=0.0, vmax=top)
    cmap = plt.get_cmap("RdBu_r")
    for lev in range(1, args.depth + 1):
        lv = nodes[nodes.level == lev]
        for parent, g in lv.groupby("parent"):
            x0 = span.get(parent, (0.0, 0.0))[0]
            for r in g.sort_values("gain", ascending=False).itertuples():
                span[r.go_id] = (x0, x0 + r.terms)
                c = cmap(norm(np.clip(r.gain, norm.vmin, norm.vmax)))
                ax.add_patch(Rectangle((x0, -lev), r.terms, 0.95, facecolor=c, edgecolor="white", lw=0.3))
                rot = lev >= 3 and args.depth > 3  # deep plots: thin boxes, rotated labels
                if r.terms / len(b) > 0.05:
                    room = 16 if rot else max(int(r.terms / len(b) * 135), 6)  # characters that fit the box
                    name = names.get(r.go_id, r.go_id)
                    lines = textwrap.wrap(name, room, break_long_words=False)
                    lines = lines[:2] + [" ".join(lines[2:])] if len(lines) > 3 else lines
                    lab = short(name, room) if rot else "\n".join(short(x, room) for x in lines)
                    ax.text(x0 + r.terms / 2, -lev + 0.47, lab, ha="center", va="center", fontsize=4.9,
                            rotation=90 if rot else 0, linespacing=1.0)  # fmt: skip
                x0 += r.terms
    ax.set_xlim(0, len(b))
    ax.set_ylim(-args.depth - 0.1, -0.05)
    ax.set_yticks([-lv + 0.47 for lv in range(1, args.depth + 1)], [f"depth {lv}" for lv in range(1, args.depth + 1)])
    ax.set_xticks([])
    for s in ("left", "bottom"):
        ax.spines[s].set_visible(False)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    cb = fig.colorbar(sm, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("GNN - MLP mean AP (OOF)", fontsize=7)
    ax.set_title(f"{args.landscape_panel}GNN gain over the MLP across biological process ({len(b):,} terms; "
                 "width = number of terms)", loc="left")  # fmt: skip
    save(fig, "landscape")


# ------------------------------------------------------------------------------------------ 2 handoff


def fig_handoff(args) -> None:
    t = read(EXT / "explain" / "stacker_contrib.tsv", "python -m cafa5stack.extensions.explain stacker (cluster)")
    if "method" in t:  # TreeSHAP (the path attribution is kept for comparison)
        t = t[t.method == "shap"]
    order = ["0", "1-9", "10-99", "100-999", ">=1000"]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
    for ax, asp in zip(axes, ("BPO", "MFO", "CCO"), strict=True):
        s = t[(t.aspect == asp) & t.count_bin.isin(order)]
        if s.empty:
            ax.set_axis_off()
            continue
        w = s.pivot_table(index="count_bin", columns="group", values="share_abs").reindex([b for b in order if b in set(s.count_bin)])
        cols = [c for c in w.columns if c not in ("agreement", "term", "protein")] + [c for c in ("agreement", "term", "protein") if c in w]
        w = w[cols].fillna(0)
        xs = np.arange(len(w))
        ax.stackplot(xs, w.to_numpy().T, colors=[COLOURS.get(c, "#999") for c in cols],
                     labels=[LABELS.get(c, c) for c in cols], alpha=0.9)  # fmt: skip
        ax.set_xticks(xs, w.index, rotation=30)
        ax.set_xlabel("training proteins of the term")
        ax.set_title(asp, loc="left")
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("share of the stacker's |log-odds|")
    axes[-1].legend(frameon=False, fontsize=6, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.suptitle("Which input carries the stacker, from rare to common terms (top 20 terms per protein)", x=0.02, y=1.06, ha="left",
                 fontsize=8.5)  # fmt: skip
    save(fig, "handoff")


# ------------------------------------------------------------------------------------------ 3 anatomy


def fig_anatomy(args) -> None:
    root = EXT / "zero_shot" / args.zs_run
    parts = read(root / "explain_parts.tsv", f"zero_shot --evaluate --run-id {args.zs_run} after folds with --explain-top")
    meta = {"aspect", "rarity", "label", "pairs", "in_top", "score", "logit", "embed_no_id"}
    pcols = [c for c in parts.columns if c not in meta and not c.startswith("lead_")]
    ex = None
    p_ex = root / "explain_examples.tsv"
    if p_ex.exists():
        ex = pd.read_csv(p_ex, sep="\t")
        ex = ex[ex.aspect == args.aspect]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.5})
    s = parts[parts.aspect == args.aspect].copy()
    s["key"] = s["rarity"] + np.where(s["label"] == 1, " / has term", " / not")
    s = s.set_index("key").reindex([f"{r} / {l}" for r in ("zero", "rare", "known") for l in ("has term", "not")]).dropna(how="all")
    y = np.arange(len(s))
    pos = np.zeros(len(s))
    neg = np.zeros(len(s))
    for c in pcols:
        v = s[c].fillna(0).to_numpy()
        left = np.where(v >= 0, pos, neg + v)
        ax.barh(y, np.abs(v), left=left, color=PART_COLOURS.get(c, "#999"), label=c.replace("_", " "), height=0.7)
        pos = pos + np.clip(v, 0, None)
        neg = neg + np.clip(v, None, 0)
    ax.plot(s["logit"], y, "k|", ms=9, mew=1.5, label="logit (sum)")
    ax.axvline(0, color="k", lw=0.5)
    ax.set_yticks(y, s.index)
    ax.invert_yaxis()
    ax.set_xlabel("mean contribution to the logit")
    ax.set_title(f"a  zero-shot {args.zs_run}, {args.aspect}: what the logit is made of", loc="left")
    ax.legend(frameon=False, fontsize=5.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    if ex is None or ex.empty:
        ax2.text(0.5, 0.5, "no worked example\n(explain_examples.tsv)", ha="center", va="center", transform=ax2.transAxes)
        ax2.set_axis_off()
    else:
        names = go_names()
        r = ex.iloc[0]
        keep = [c for c in pcols if abs(float(r[c])) >= 0.01]  # parts that are (almost) zero are left out
        vals = [float(r[c]) for c in keep]
        cum = np.cumsum([0.0, *vals])
        for i, (c, v) in enumerate(zip(keep, vals, strict=True)):
            ax2.bar(i, v, bottom=cum[i], color=PART_COLOURS.get(c, "#999"), width=0.7)
            ax2.text(i, max(cum[i], cum[i + 1]) + 0.08, f"{v:+.1f}", ha="center", va="bottom", fontsize=6)
        ax2.bar(len(keep), cum[-1], color="k", width=0.7)
        ax2.text(len(keep), max(cum[-1], 0) + 0.08, f"{cum[-1]:+.1f}", ha="center", va="bottom", fontsize=6, fontweight="bold")
        ax2.set_ylim(min(0.0, cum.min()) - 0.3, cum.max() + 0.6)
        ax2.set_xticks(range(len(keep) + 1), [c.replace("_", " ") for c in keep] + ["logit"], rotation=40, ha="right")
        ax2.axhline(0, color="k", lw=0.5)
        ax2.set_ylabel("contribution to the logit")
        nn = [f"{short(names.get(r[f'nn{j}'], r[f'nn{j}']), 30)} ({r[f'nn{j}_sim']:.2f})" for j in (1, 2, 3)
              if f"nn{j}" in r and pd.notna(r[f"nn{j}"])]  # fmt: skip
        ax2.set_title(f"b  {r['protein']}: {short(names.get(r['go_id'], r['go_id']), 38)}\n"
                      f"no training protein; score {r['score']:.2f}", loc="left", fontsize=7.5)  # fmt: skip
        if nn:
            ax2.text(0.0, -0.42, "closest trained terms (cosine):\n" + "\n".join(nn), transform=ax2.transAxes,
                     fontsize=6, va="top")  # fmt: skip
    save(fig, "anatomy")


# ------------------------------------------------------------------------------------------ 4 ego network


EGO_MEMBERS = [("score_mlp", "MLP (sequence)", "#1b9e77"), ("score_blast", "BLAST", "#a6761d"),
               ("score_knn", "ProtT5 kNN", "#e6ab02"), ("score_net", "label propagation", "#8c8c8c"),
               ("score_gnn", "GNN (sequence + network)", "#2166ac"), ("stack_all", "stacker", "#000000")]  # fmt: skip
DATA = ROOT / "data_cafa5stack" / "ext" / "explain"


def rescue_case(cases: pd.DataFrame, st: pd.DataFrame, props: pd.DataFrame | None) -> int | None:
    """A prediction the network makes and the sequence model does not: among proteins in the most novel fifth, the
    largest GNN-minus-MLP score, weighted by how specific the term is (ia). None without the stacker's member scores."""
    d = cases.merge(st[["case_id", "score_mlp", "score_gnn"]], on="case_id")
    if props is not None:
        d = d.merge(props[["accession", "nn_cosine"]], left_on="protein", right_on="accession", how="left")
        d = d[d.nn_cosine <= d.nn_cosine.quantile(0.2)] if d.nn_cosine.notna().any() else d
    d = d[(d.score_mlp < 0.2) & (d.score_gnn > 0.5)]
    if d.empty:
        return None
    return int(d.assign(k=(d.score_gnn - d.score_mlp) * d.ia).sort_values("k", ascending=False).case_id.iloc[0])


def protein_genes() -> dict[str, str]:
    """Gene names for the proteins drawn in the ego network (paper_cafa5/protein_names.tsv, from UniProt); may be empty."""
    p = HERE / "protein_names.tsv"
    return pd.read_csv(p, sep="\t").set_index("accession")["gene"].to_dict() if p.exists() else {}


def fig_ego(args) -> None:
    rep = EXT / "explain"
    cases = read(rep / "cases.tsv", "explain cases + report (cluster)")
    nb = read(rep / "neighbours.tsv", "explain gnn + report (cluster)")
    nb = nb[nb["model"] == args.ego_model] if "model" in nb else nb
    if nb.empty:
        raise Missing(f"neighbours.tsv has no rows for model {args.ego_model}")
    st = pd.read_csv(DATA / "stacker" / "cases.tsv", sep="\t") if (DATA / "stacker" / "cases.tsv").exists() else None
    props = pd.read_csv(FD / "protein_props.tsv", sep="\t") if (FD / "protein_props.tsv").exists() else None
    nch = pd.read_csv(rep / "neighbour_channels.tsv", sep="\t") if (rep / "neighbour_channels.tsv").exists() else None
    nb = nb.assign(total=nb["mp"] + nb["label"])
    # one node per neighbour: STRING and shared-partner entries summed, seed mean
    seeds = nb.groupby("case_id")["seed"].nunique() if "seed" in nb else None
    agg = nb.groupby(["case_id", "neighbour"]).agg(total=("total", "sum"), label=("label", "sum")).reset_index()
    if seeds is not None:
        agg["total"] /= agg.case_id.map(seeds).clip(lower=1)
        agg["label"] /= agg.case_id.map(seeds).clip(lower=1)
    if args.case is not None:
        pick = int(args.case)
    else:
        pick = rescue_case(cases, st, props) if st is not None else None
        if pick is None:
            pick = int(agg.groupby("case_id")["total"].apply(lambda v: v.abs().sum()).idxmax())
    g = agg[agg.case_id == pick].sort_values("total", key=np.abs, ascending=False).head(args.ego_n).reset_index(drop=True)
    c = cases.set_index("case_id").loc[pick]
    chan = {}
    if nch is not None:
        sub = nch[nch.case_id == pick].groupby(["neighbour", "category"]).total.sum().reset_index()
        chan = sub.sort_values("total", ascending=False).drop_duplicates("neighbour").set_index("neighbour")["category"].to_dict()
    names = go_names()
    genes = protein_genes()
    term = c.get("term", "")
    fig = plt.figure(figsize=(7.2, 3.3))
    gs = fig.add_gridspec(1, 2, width_ratios=[0.8, 1.2], wspace=0.35)
    ax0, ax = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    # member scores
    if st is not None and pick in set(st.case_id):
        r = st.set_index("case_id").loc[pick]
        mem = [(lab, float(r[k]), col) for k, lab, col in EGO_MEMBERS if k in r and pd.notna(r[k])]
        yy = np.arange(len(mem))
        ax0.barh(yy, [m[1] for m in mem], color=[m[2] for m in mem], height=0.62)
        for y_, (_, v, _) in zip(yy, mem, strict=True):
            ax0.text(v + 0.02, y_, f"{v:.2f}", va="center", fontsize=7)
        ax0.set_yticks(yy, [m[0] for m in mem], fontsize=7)
        ax0.invert_yaxis()
        ax0.set_xlim(0, 1.18)
        ax0.set_xticks([0, 0.5, 1])
        ax0.set_xlabel("score for the term")
        for sp in ("top", "right"):
            ax0.spines[sp].set_visible(False)
    else:
        ax0.set_axis_off()
    sub = ""
    if props is not None and c["protein"] in set(props.accession):
        cos = float(props.set_index("accession").loc[c["protein"], "nn_cosine"])
        share = float((props.nn_cosine <= cos).mean()) * 100
        sub = f"\nnearest training protein: ProtT5 cosine {cos:.2f} (most novel {max(share, 1):.0f}% of test proteins)"
    sp_name = ""
    if props is not None and "species" in props and c["protein"] in set(props.accession):
        sp_name = f" ({str(props.set_index('accession').loc[c['protein'], 'species']).split(' ')[0][0]}. "
        sp_name += f"{str(props.set_index('accession').loc[c['protein'], 'species']).split(' ')[1]})"
    gene = f"{genes[c['protein']]}, " if c["protein"] in genes else ""
    fig.suptitle(f"a  {gene}{c['protein']}{sp_name}: {short(names.get(term, str(c.get('name', ''))), 50)} ({term}){sub}",
                 x=0.02, y=1.04, ha="left", fontsize=8.5)  # fmt: skip
    # ego network: edge colour = the neighbour's main STRING evidence, width = contribution, fill = carries the term
    n = len(g)
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False) + np.pi / 2
    xy = np.column_stack([np.cos(ang), np.sin(ang)])
    wmax = max(float(g["total"].abs().max()), 1e-9)
    used = []
    for (x, yv), r in zip(xy, g.itertuples(), strict=True):
        cat = chan.get(r.neighbour, "unknown")
        col = CHANNEL_COLOURS.get(cat, "#999") if r.total > 0 else "#2166ac"
        used.append(cat)
        ax.plot([0, x], [0, yv], color=col, lw=0.6 + 5 * abs(r.total) / wmax, alpha=0.9, zorder=1, solid_capstyle="round")
        ax.scatter(x, yv, s=70, facecolor="#4d4d4d" if r.label > 0 else "white", edgecolor="#4d4d4d", lw=1, zorder=2)
        ax.text(x * 1.27, yv * 1.27, f"{genes.get(r.neighbour, r.neighbour)}\n{r.total:+.2f}", ha="center", va="center", fontsize=5.5)
    ax.scatter(0, 0, s=330, facecolor="#fdb863", edgecolor="k", zorder=3)
    ax.text(0, -0.2, genes.get(c["protein"], str(c["protein"])), ha="center", va="top", fontsize=6.5, zorder=4, fontweight="bold",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5, "alpha": 0.8})  # fmt: skip
    ax.set_xlim(-1.55, 1.55)
    ax.set_ylim(-1.5, 1.5)
    ax.set_aspect("equal")
    ax.set_axis_off()
    hand = [plt.Line2D([], [], color=CHANNEL_COLOURS.get(k, "#999"), lw=3, label=k) for k in dict.fromkeys(used)]
    hand += [plt.Line2D([], [], marker="o", ls="", mfc="#4d4d4d", mec="#4d4d4d", label="neighbour has the term")]
    if (g["label"] <= 0).any():
        hand += [plt.Line2D([], [], marker="o", ls="", mfc="white", mec="#4d4d4d", label="does not")]
    ax.legend(handles=hand, frameon=False, fontsize=6, loc="center left", bbox_to_anchor=(1.0, 0.5),
              title="main evidence of the link", title_fontsize=6.5)  # fmt: skip
    save(fig, "ego")


# ------------------------------------------------------------------------------------------ 5 winner map


def fig_winner(args) -> None:
    t = read(FD / "novelty_ap_by_term.tsv", "export_fig_data.py --only novelty (cluster)")
    methods = [m for m in ("blast", "knn", "mlp", "net", "gnn", "zero_shot") if f"ap_{m}" in t]
    bins = [(0, 0, "0"), (1, 4, "1-4"), (5, 19, "5-19"), (20, 99, "20-99"), (100, 999, "100-999"), (1000, 10**9, "≥1000")]
    t = t.assign(cbin=pd.cut(t.visible_count, [-1] + [b[1] for b in bins], labels=[b[2] for b in bins]))
    nov = sorted(t.novelty_bin.unique())
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.8), sharey=True)
    for ax, asp in zip(axes, ("BPO", "MFO", "CCO"), strict=True):
        s = t[t.aspect == asp]
        m = s.groupby(["novelty_bin", "cbin"], observed=True)[[f"ap_{x}" for x in methods]].mean()
        for i, nb_ in enumerate(nov):
            for j, (_, _, cb) in enumerate(bins):
                if (nb_, cb) not in m.index:
                    continue
                row = m.loc[(nb_, cb)]
                k = int(np.nanargmax(row.to_numpy()))
                srt = np.sort(row.to_numpy()[np.isfinite(row.to_numpy())])
                margin = srt[-1] - srt[-2] if len(srt) > 1 else 0
                ax.add_patch(Rectangle((j, i), 1, 1, facecolor=COLOURS[methods[k]], alpha=0.35 + 0.65 * min(margin / 0.05, 1),
                                       edgecolor="white"))  # fmt: skip
                ax.text(j + 0.5, i + 0.5, f"{srt[-1]:.2f}", ha="center", va="center", fontsize=5.5)
        ax.set_xlim(0, len(bins))
        ax.set_ylim(0, len(nov))
        ax.set_xticks(np.arange(len(bins)) + 0.5, [b[2] for b in bins], rotation=40)
        ax.set_yticks(np.arange(len(nov)) + 0.5, nov)
        ax.set_xlabel("training proteins of the term")
        ax.set_title(asp, loc="left")
    handles = [Rectangle((0, 0), 1, 1, color=COLOURS[m]) for m in methods]
    axes[-1].legend(handles, [LABELS[m] for m in methods], frameon=False, fontsize=6, loc="upper left", bbox_to_anchor=(1, 1))
    fig.suptitle("Best method by term frequency and protein novelty (mean OOF term AP; paler = within 0.05 of the runner-up)",
                 x=0.02, y=1.06, ha="left", fontsize=8)  # fmt: skip
    save(fig, "winner")


def channel_evidence(path: Path) -> pd.Series | None:
    """Each STRING channel's share of the evidence on the explained proteins' links: per link, the channel's share of
    sum_c -log(1 - s_c) (its share of the noisy-OR), pooled over links. None if the channel table is missing."""
    if not path.exists():
        return None
    ch = pd.read_csv(path, sep="\t")
    cols = [c for c in CHANNEL_COLOURS if c in ch.columns]
    u = -np.log1p(-np.clip(ch[cols].fillna(0).to_numpy(float) / 1000.0, 0, 0.999))
    tot = u.sum()
    return pd.Series(u.sum(axis=0) / tot if tot > 0 else np.zeros(len(cols)), index=cols)


def channel_bars(ax, ch: pd.DataFrame) -> None:
    """Stacked bars: each evidence category's share of the positive network part, per sub-ontology."""
    w = ch.pivot_table(index="aspect", columns="category", values="share").fillna(0)
    w = w.reindex([a for a in ("BPO", "MFO", "CCO", "all") if a in w.index])
    cols = [c for c in CHANNEL_COLOURS if c in w.columns]
    left = np.zeros(len(w))
    for c in cols:
        ax.barh(np.arange(len(w)), w[c], left=left, color=CHANNEL_COLOURS[c], label=c, height=0.6)
        for y_, (v, l0) in enumerate(zip(w[c], left, strict=True)):
            if v >= 0.06:
                ax.text(l0 + v / 2, y_, f"{v:.0%}", ha="center", va="center", fontsize=6)
        left += w[c].to_numpy()
    ax.set_yticks(np.arange(len(w)), w.index)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of the positive network part")
    ax.legend(frameon=False, fontsize=6, bbox_to_anchor=(1.0, 1.0), loc="upper left")


def fig_channels(args) -> None:
    """Supplementary: the evidence behind the network part, per sub-ontology (exact channel attribution)."""
    ch = read(EXT / "explain" / "channels_exact.tsv", "explain gnn --replay --channels, then explain report (cluster)")
    fig, ax = plt.subplots(figsize=(5.2, 1.7))
    channel_bars(ax, ch)
    ax.set_title("Evidence behind the GNN's network part, by sub-ontology", loc="left")
    fig.tight_layout()
    save(fig, "channels")


def fig_faith(args) -> None:
    how = "explain gnn --replay --channels --faithfulness, then explain report (cluster)"
    cur = read(EXT / "explain" / "faithfulness_curves.tsv", how)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [1.3, 0.55, 1.35]})
    ax = axes[0]
    for m in [x for x in FAITH_COLOURS if x in set(cur.method)]:
        g = cur[cur.method == m].sort_values("k")
        ax.plot(g.k, g.del_frac, "-o", ms=3, lw=1.6 if m == "ig" else 1, color=FAITH_COLOURS[m], label=FAITH_LABELS[m])
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 3, 5, 10, 20], ["1", "2", "3", "5", "10", "20"])
    ax.set_xlabel("neighbours removed (top k of each ranking)")
    ax.set_ylabel("share of the network part removed")
    ax.set_title("b  Deletion", loc="left")
    ax.legend(frameon=False, fontsize=6.5)
    ax = axes[1]
    try:
        san = read(EXT / "explain" / "sanity.tsv", how)
        x = np.arange(len(san))
        ax.plot(x, san.median_spearman, "o", color="#2166ac", ms=6, label="integrated gradients")
        for xi, v in zip(x, san.median_spearman, strict=True):
            ax.text(xi, v + 0.06, f"{abs(v) if abs(v) < 0.005 else v:.2f}", ha="center", fontsize=6.5, color="#2166ac")
        ax.axhline(1.0, color="#999", lw=0.8, ls=":")
        ax.text(len(san) - 0.5, 1.02, "trained model", ha="right", va="bottom", fontsize=6, color="#666")
        ax.axhline(float(san.median_spearman_weight.iloc[0]), color="#e08214", ls="--", lw=1, label="edge weight")
        ax.set_xticks(x, [str(v).replace("message passing", "+messages").replace("all", "+all") for v in san.level],
                      rotation=40, ha="right", fontsize=6.5)  # fmt: skip
        ax.set_xlim(-0.6, len(san) - 0.4)
        ax.set_ylim(min(-0.1, float(san.median_spearman.min()) - 0.05), 1.15)
        ax.axhline(0, color="black", lw=0.5)
        ax.set_ylabel("rank agreement (Spearman)")
        ax.legend(frameon=False, fontsize=5.5, loc="center", bbox_to_anchor=(0.6, 0.55), handlelength=1.0)
    except Missing:
        ax.text(0.5, 0.5, "sanity test pending", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("c  Layers re-initialised", loc="left")
    ax = axes[2]
    evidence = channel_evidence(DATA / "exact" / "channels.tsv")
    try:
        ch = read(EXT / "explain" / "channels_exact.tsv", how)
        if evidence is not None:  # contribution against prevalence, STRING channels only
            contrib = ch[ch.aspect == "all"].set_index("category")["share"]
            contrib = contrib[[c for c in contrib.index if c in evidence.index]]
            contrib = contrib / contrib.sum()
            order = [c for c in contrib.sort_values(ascending=False).index if evidence[c] >= 0.02]  # the rare channels: ratios of nothing
            yy = np.arange(len(order))
            ax.barh(yy - 0.19, [evidence[c] for c in order], height=0.36, color="#d0d0d0", label="present on the links")
            ax.barh(yy + 0.19, [contrib[c] for c in order], height=0.36, color=[CHANNEL_COLOURS.get(c, "#999") for c in order],
                    label="used by the GNN")  # fmt: skip
            for y_, c in zip(yy, order, strict=True):
                ratio = contrib[c] / evidence[c] if evidence[c] > 0 else np.nan
                ax.text(max(contrib[c], evidence[c]) + 0.015, y_, f"\u00d7{ratio:.1f}", va="center", fontsize=6.5)
            ax.set_yticks(yy, list(order), fontsize=7)
            ax.invert_yaxis()
            ax.set_xlim(0, max(contrib.max(), evidence.max()) * 1.35)
            ax.set_xticks([0, 0.2, 0.4])
            ax.set_xlabel("share among STRING channels")
            ax.legend(frameon=False, fontsize=6, loc="lower right", bbox_to_anchor=(1.03, -0.02))
            ax.set_title("d  STRING evidence: used vs present", loc="left")
            fig.tight_layout()
            save(fig, "faith")
            return
        channel_bars(ax, ch)
    except Missing:
        ax.text(0.5, 0.5, "channel attribution pending", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("d  STRING evidence", loc="left")
    fig.tight_layout()
    save(fig, "faith")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default=",".join(FIGS))
    ap.add_argument("--depth", type=int, default=3, help="landscape: deepest level")
    ap.add_argument("--landscape-panel", default="d  ", help="landscape: panel letter in the title (it is Figure 4d)")
    ap.add_argument("--zs-run", default="v4")
    ap.add_argument("--aspect", default="BPO", help="anatomy: aspect")
    ap.add_argument("--ego-model", default="gnn", help="ego: model in neighbours.tsv (gnn or zero_shot)")
    ap.add_argument("--case", default=None, help="ego: case_id (default: a prediction of a novel protein that the GNN makes "
                    "and the MLP does not, else the case with the largest network part)")
    ap.add_argument("--ego-n", type=int, default=12, help="ego: neighbours shown")
    a = ap.parse_args(argv)
    fns = {"landscape": fig_landscape, "handoff": fig_handoff, "anatomy": fig_anatomy, "ego": fig_ego, "winner": fig_winner,
           "faith": fig_faith, "channels": fig_channels}
    for name in [x for x in a.only.split(",") if x]:
        try:
            fns[name](a)
        except Missing as e:
            print(f"{name}: skipped, missing {e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
