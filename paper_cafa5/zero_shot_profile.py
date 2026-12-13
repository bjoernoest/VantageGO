"""Where the zero-shot link predictor works and where it does not (paper / supplement analysis).

Reads the per-term out-of-fold AP files of one zero-shot run (``fold<f>_ap_by_term.tsv``) and describes every
term-fold by properties of the GO term, then reports chance-normalised performance by property:

* **rarity** in the visible training folds: zero (never annotated), rare (1-4), known (>= 5);
* **position in GO**: depth (shortest path to the aspect root), number of ancestors, number of children, the
  top-level branch (children of the aspect root; a term can sit in several), information accretion (IA);
* **what the term is**: a name class from GO's naming patterns (``regulation of X``, ``response to X``,
  ``X biosynthetic process``, ``X binding``, ``... complex``, ...);
* **compositionality**: whether the ``X`` of such a name is itself a GO term (``anchor``), and, when the visible
  counts are available, whether that anchor and the term's parents had training annotations;
* **text**: definition length and number of synonyms.

The outcome is per-term **log lift** = log(AP / prevalence): AP is divided by the AP of a random ranking, so terms with
different numbers of held-out positives can be compared. Tables give the number of term-folds, mean AP, mean
prevalence, the ratio of the two, the median per-term lift, the share of terms above chance and a 95% bootstrap
interval of the mean log lift (resampling GO terms, because a term can appear in several folds). A multivariable
least-squares model of log lift on the properties (same bootstrap) separates effects that travel together, e.g. depth
and name class. When the run's story file has the parent-score baseline (``zero_shot_story_all_terms.tsv`` from
``zero_shot --evaluate``), the share of terms where the link predictor beats it is added per property.

Only the standard scientific Python stack is needed, so this runs on a laptop with the report folder and
``go-basic.obo``:

    python paper_cafa5/zero_shot_profile.py --run v2
    python paper_cafa5/zero_shot_profile.py --run v3 --counts data_cafa5stack/ext/zero_shot/v3

Outputs (``reports/cafa5stack_ext/zero_shot/<run>/profile/``): ``terms.tsv`` (one row per term-fold with its
properties), ``by_<property>.tsv``, ``model.tsv`` (adjusted effects), ``summary.md`` (the strongest and weakest areas,
ready for the paper text) and ``table_profile.tex`` (a supplement table, BPO tail terms).
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import re
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "cafa5stack_ext" / "zero_shot"
ROOTS = {"BPO": "GO:0008150", "MFO": "GO:0003674", "CCO": "GO:0005575"}
NAMESPACE = {"biological_process": "BPO", "molecular_function": "MFO", "cellular_component": "CCO"}
MIN_COUNT = 5
MIN_TERMS = 30  # smallest category shown in summary.md and the LaTeX table

# (aspect, class, pattern, anchor group): the first match wins; the anchor group is the "X" of the name.
NAME_CLASSES = [
    ("BPO", "positive regulation of X", r"^positive regulation of (.+)$", 1),
    ("BPO", "negative regulation of X", r"^negative regulation of (.+)$", 1),
    ("BPO", "regulation of X", r"^regulation of (.+)$", 1),
    ("BPO", "cellular response to X", r"^cellular response to (.+)$", 1),
    ("BPO", "response to X", r"^response to (.+)$", 1),
    ("BPO", "X biosynthetic process", r"^(.+) biosynthetic process$", 1),
    ("BPO", "X catabolic process", r"^(.+) catabolic process$", 1),
    ("BPO", "X metabolic process", r"^(.+) metabolic process$", 1),
    ("BPO", "transport / secretion", r"(transport|import|export|secretion|uptake)", None),
    ("BPO", "development / differentiation", r"(development|morphogenesis|differentiation|formation|maturation)", None),
    ("BPO", "signalling", r"(signaling|signal transduction)", None),
    ("BPO", "organisation / assembly", r"(assembly|organization|biogenesis|disassembly)", None),
    ("MFO", "X binding", r"^(.+) binding$", 1),
    ("MFO", "transporter / channel", r"(transporter activity|channel activity)", None),
    ("MFO", "kinase", r"kinase activity", None),
    ("MFO", "hydrolase-type", r"(phosphatase|peptidase|hydrolase|esterase|lipase|nuclease|protease)", None),
    ("MFO", "oxidoreductase", r"(oxidoreductase|dehydrogenase|oxidase|reductase|oxygenase)", None),
    ("MFO", "transferase", r"transferase activity", None),
    ("MFO", "receptor", r"receptor", None),
    ("MFO", "regulator / inhibitor", r"(regulator activity|inhibitor activity|activator activity)", None),
    ("MFO", "other enzyme activity", r"activity$", None),
    ("CCO", "complex", r"complex", None),
    ("CCO", "membrane", r"membrane", None),
    ("CCO", "vesicle / organelle", r"(vesicle|granule|endosome|lysosome|vacuole|peroxisome|mitochondri|chloroplast)", None),
    ("CCO", "projection / synapse", r"(projection|axon|dendrite|cilium|flagell|synap)", None),
]


# ------------------------------------------------------------------------------------------ GO


def read_obo(path: Path) -> pd.DataFrame:
    """id, name, aspect, definition, synonyms, parents (is_a + part_of), alt ids; obsolete terms dropped."""
    recs, cur = [], None
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.rstrip("\n")
            if line.startswith("["):
                if cur is not None:
                    recs.append(cur)
                cur = {"id": None, "name": "", "ns": "", "def": "", "syn": 0, "parents": [], "alt": [], "obs": False} if line == "[Term]" else None
                continue
            if cur is None or ": " not in line:
                continue
            key, _, val = line.partition(": ")
            if key == "id":
                cur["id"] = val.strip()
            elif key == "name":
                cur["name"] = val.strip()
            elif key == "namespace":
                cur["ns"] = val.strip()
            elif key == "def":
                m = re.match(r'"(.*)"', val)
                cur["def"] = m.group(1) if m else val
            elif key == "synonym":
                cur["syn"] += 1
            elif key == "is_a":
                cur["parents"].append(val.split("!")[0].strip())
            elif key == "relationship" and val.startswith("part_of "):
                cur["parents"].append(val.split()[1].strip())
            elif key == "alt_id":
                cur["alt"].append(val.strip())
            elif key == "is_obsolete" and val.strip() == "true":
                cur["obs"] = True
    if cur is not None:
        recs.append(cur)
    df = pd.DataFrame([r for r in recs if r["id"] and not r["obs"]])
    df["aspect"] = df["ns"].map(NAMESPACE)
    return df.set_index("id")


def go_structure(go: pd.DataFrame) -> pd.DataFrame:
    """Depth (shortest path to the root), ancestors, children, descendants and top-level branches per term."""
    ids = set(go.index)
    parents = {t: [p for p in ps if p in ids] for t, ps in go["parents"].items()}
    children: dict[str, list[str]] = {t: [] for t in go.index}
    for t, ps in parents.items():
        for p in ps:
            children[p].append(t)
    roots = {}
    for asp, root in ROOTS.items():
        if root in ids:
            roots[asp] = [root]
        else:  # a GO subset without the canonical root: its parentless terms
            roots[asp] = [t for t in go.index[go["aspect"] == asp] if not parents[t]]
    depth = {}
    for asp, rs in roots.items():
        dq = deque(rs)
        for r in rs:
            depth[r] = 0
        while dq:
            t = dq.popleft()
            for c in children[t]:
                if c not in depth:
                    depth[c] = depth[t] + 1
                    dq.append(c)
    anc: dict[str, set[str]] = {}

    def ancestors(t: str) -> set[str]:
        if t in anc:
            return anc[t]
        stack, seen = [t], set()
        while stack:
            u = stack.pop()
            for p in parents.get(u, []):
                if p not in seen:
                    seen.add(p)
                    stack.append(p)
        anc[t] = seen
        return seen

    n_desc = {t: 0 for t in go.index}
    for t in go.index:
        for a in ancestors(t):
            n_desc[a] += 1
    top = {asp: {c for r in rs for c in children.get(r, [])} for asp, rs in roots.items()}
    rows = []
    for t in go.index:
        a = ancestors(t)
        asp = go.at[t, "aspect"]
        branches = sorted(go.loc[list((a | {t}) & top.get(asp, set())), "name"]) if asp in top else []
        rows.append(
            {
                "go_id": t,
                "depth": depth.get(t, np.nan),
                "n_ancestors": len(a),
                "n_children": len(children[t]),
                "n_descendants": n_desc[t],
                "branches": "|".join(branches),
                "parents": "|".join(parents[t]),
            }
        )
    return pd.DataFrame(rows).set_index("go_id")


def name_class(aspect: str, name: str) -> tuple[str, str | None]:
    for asp, cls, pat, grp in NAME_CLASSES:
        if asp != aspect:
            continue
        m = re.search(pat, name)
        if m:
            return cls, (m.group(grp) if grp else None)
    return "other", None


# ------------------------------------------------------------------------------------------ inputs


def load_ap(run_dir: Path) -> pd.DataFrame:
    files = sorted(run_dir.glob("fold*_ap_by_term.tsv"))
    if not files:
        raise SystemExit(f"no fold*_ap_by_term.tsv in {run_dir}: run zero_shot --evaluate --run-id <run> first")
    frames = []
    for p in files:
        d = pd.read_csv(p, sep="\t")
        d["fold"] = int(re.search(r"fold(\d+)", p.name).group(1))
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def load_counts(counts_dir: Path | None, terms_dir: Path) -> dict[tuple[int, str], pd.Series] | None:
    """Visible training counts per (fold, aspect) and GO id: from ``visible_counts.tsv[.gz]`` (export_fig_data.py) or
    from the run's ``fold<f>.json`` files (cluster data folder)."""
    if counts_dir is None or not counts_dir.exists():
        return None
    if counts_dir.is_file():
        c = pd.read_csv(counts_dir, sep="\t")
        return {(int(f), a): g.set_index("go_id")["count"] for (f, a), g in c.groupby(["fold", "aspect"])}
    out = {}
    for p in sorted(counts_dir.glob("fold*.json")):
        f = int(re.search(r"fold(\d+)", p.name).group(1))
        meta = json.loads(p.read_text())
        for asp, cm in meta.get("columns", {}).items():
            terms = pd.read_csv(terms_dir / f"terms_{asp}.tsv", header=None)[0].to_numpy()
            counts = np.zeros(len(terms))
            counts[np.asarray(cm["term_cols"], dtype=np.int64)] = np.asarray(cm["counts"], dtype=np.float64)
            out[(f, asp)] = pd.Series(counts, index=terms)
    return out or None


def describe(ap: pd.DataFrame, go: pd.DataFrame, struct: pd.DataFrame, ia: pd.Series | None, counts) -> pd.DataFrame:
    t = ap.copy()
    t["group"] = np.where(t["visible_count"] == 0, "zero", np.where(t["visible_count"] < MIN_COUNT, "rare", "known"))
    t = t[t["go_id"].isin(go.index)].copy()
    t["name"] = go.loc[t["go_id"], "name"].to_numpy()
    t = t.join(struct[["depth", "n_ancestors", "n_children", "n_descendants", "branches", "parents"]], on="go_id")
    t["def_words"] = go.loc[t["go_id"], "def"].str.split().str.len().to_numpy()
    t["synonyms"] = go.loc[t["go_id"], "syn"].to_numpy()
    by_name = {n.lower(): i for i, n in go["name"].items()}
    cls, anchor = zip(*(name_class(a, n) for a, n in zip(t["aspect"], t["name"], strict=True)), strict=True)
    t["name_class"] = cls
    t["anchor"] = [by_name.get(x.lower()) if x else None for x in anchor]
    t["anchor_is_go_term"] = np.where(pd.Series(anchor).notna().to_numpy(), pd.Series(t["anchor"]).notna().to_numpy(), np.nan)
    if ia is not None:
        t["ia"] = ia.reindex(t["go_id"]).to_numpy()
    if counts is not None:
        an_seen, par_min = [], []
        for f, asp, a, ps in zip(t["fold"], t["aspect"], t["anchor"], t["parents"], strict=True):
            c = counts.get((f, asp))
            if c is None:
                an_seen.append(np.nan)
                par_min.append(np.nan)
                continue
            an_seen.append(float(c.get(a, 0) >= MIN_COUNT) if a else np.nan)
            pc = [c.get(p, 0) for p in ps.split("|") if p]
            par_min.append(min(pc) if pc else np.nan)
        t["anchor_trained"] = an_seen
        t["parent_min_count"] = par_min
    t["log_lift"] = np.log(np.clip(t["ap_cal"], 1e-9, None) / t["prevalence"])
    t["above_chance"] = (t["ap_cal"] > t["prevalence"]).astype(float)
    return t


# ------------------------------------------------------------------------------------------ statistics


def boot_mean(values: np.ndarray, clusters: np.ndarray, boot: int, rng) -> tuple[float, float]:
    """95% interval of the mean, resampling clusters (GO terms)."""
    df = pd.DataFrame({"v": values, "c": clusters}).dropna()
    if df["c"].nunique() < 3:
        return np.nan, np.nan
    g = df.groupby("c")["v"].agg(["sum", "size"])
    s, n = g["sum"].to_numpy(), g["size"].to_numpy()
    idx = rng.integers(0, len(g), size=(boot, len(g)))
    means = s[idx].sum(axis=1) / n[idx].sum(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def table_by(t: pd.DataFrame, col: str, boot: int, seed: int, explode: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    d = t.copy()
    if explode:
        d[col] = d[col].fillna("").str.split("|")
        d = d.explode(col)
        d = d[d[col] != ""]
    rows = []
    for (asp, grp, val), g in d.groupby(["aspect", "tail", col], dropna=True):
        lo, hi = boot_mean(g["log_lift"].to_numpy(), g["go_id"].to_numpy(), boot, rng)
        row = {
            "aspect": asp, "terms": grp, col: val, "term_folds": len(g), "go_terms": g["go_id"].nunique(),
            "mean_n_pos": g["n_pos"].mean(), "prevalence": g["prevalence"].mean(), "ap": g["ap_cal"].mean(),
            "ap_over_prevalence": g["ap_cal"].mean() / g["prevalence"].mean(), "median_lift": float(np.exp(g["log_lift"].median())),
            "mean_log_lift": g["log_lift"].mean(), "log_lift_lo": lo, "log_lift_hi": hi,
            "frac_above_chance": g["above_chance"].mean(),
        }  # fmt: skip
        if "beats_parent" in g and g["beats_parent"].notna().any():
            row["frac_beats_parent"] = g["beats_parent"].mean()
            row["ap_parent"] = g["ap_parent_gnn"].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def bins(t: pd.DataFrame) -> pd.DataFrame:
    t = t.copy()
    t["tail"] = np.where(t["group"] == "known", "known (>=5)", "tail (<5)")
    t["depth_bin"] = pd.cut(t["depth"], [-1, 3, 5, 7, 9, 100], labels=["<=3", "4-5", "6-7", "8-9", ">=10"]).astype(str)
    t["children_bin"] = pd.cut(t["n_children"], [-1, 0, 2, 10, 10**6], labels=["leaf", "1-2", "3-10", ">10"]).astype(str)
    t["n_pos_bin"] = pd.cut(t["n_pos"], [0, 1, 2, 5, 10**6], labels=["1", "2", "3-5", ">5"]).astype(str)
    t["def_bin"] = pd.cut(t["def_words"].fillna(0), [-1, 10, 20, 40, 10**6], labels=["<=10", "11-20", "21-40", ">40"]).astype(str)
    t["synonym_bin"] = pd.cut(t["synonyms"], [-1, 0, 2, 10**6], labels=["0", "1-2", ">=3"]).astype(str)
    t["anchor_bin"] = t["anchor_is_go_term"].map({1.0: "X is a GO term", 0.0: "X is not a GO term"}).fillna("no X pattern")
    if "ia" in t:
        t["ia_bin"] = (
            t.groupby("aspect")["ia"]
            .transform(lambda v: pd.qcut(v.rank(method="first"), 4, labels=False) if v.notna().sum() >= 4 else np.nan)
            .map({0: "IA Q1 (low)", 1: "Q2", 2: "Q3", 3: "IA Q4 (high)"})
            .fillna("no IA")
        )
    if "anchor_trained" in t:
        t["anchor_trained_bin"] = t["anchor_trained"].map({1.0: "X trained", 0.0: "X untrained"}).fillna("no GO-term X")
    if "parent_min_count" in t:
        t["parent_count_bin"] = pd.cut(
            t["parent_min_count"], [-1, 0, 4, 49, 499, 10**9], labels=["0", "1-4", "5-49", "50-499", ">=500"]
        ).astype(str)
    return t


def ols_effects(t: pd.DataFrame, covariates: list[str], boot: int, seed: int) -> pd.DataFrame:
    """Least squares of log lift on one-hot covariates (reference = the largest level), GO-term cluster bootstrap."""
    d = t.dropna(subset=["log_lift"]).copy()
    X_parts, names = [np.ones((len(d), 1))], ["intercept"]
    for c in covariates:
        if c not in d:
            continue
        levels = d[c].astype(str).value_counts()
        ref = levels.index[0]
        for lv in levels.index[1:]:
            if levels[lv] < 20:
                continue
            X_parts.append((d[c].astype(str) == lv).to_numpy(float)[:, None])
            names.append(f"{c}={lv} (vs {ref})")
    if "n_pos" in d:
        X_parts.append(np.log(d["n_pos"].to_numpy(float))[:, None])
        names.append("log n_pos")
    X = np.hstack(X_parts)
    y = d["log_lift"].to_numpy(float)
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    rng = np.random.default_rng(seed)
    terms = d["go_id"].to_numpy()
    uniq, inv = np.unique(terms, return_inverse=True)
    members = [np.flatnonzero(inv == i) for i in range(len(uniq))]
    bs = []
    for _ in range(boot):
        pick = rng.integers(0, len(uniq), size=len(uniq))
        idx = np.concatenate([members[i] for i in pick])
        bs.append(np.linalg.lstsq(X[idx], y[idx], rcond=None)[0])
    bs = np.array(bs)
    return pd.DataFrame({
        "effect": names, "coef_log_lift": beta, "lo": np.quantile(bs, 0.025, axis=0), "hi": np.quantile(bs, 0.975, axis=0),
        "lift_ratio": np.exp(beta),
    })  # fmt: skip


# ------------------------------------------------------------------------------------------ outputs


PROPERTIES = [
    ("group", False), ("name_class", False), ("depth_bin", False), ("children_bin", False), ("branches", True),
    ("anchor_bin", False), ("def_bin", False), ("synonym_bin", False), ("n_pos_bin", False),
    ("ia_bin", False), ("anchor_trained_bin", False), ("parent_count_bin", False),
]  # fmt: skip


def describe_row(r: pd.Series, prop: str) -> str:
    text = (
        f"{r[prop]} (n={r.term_folds}, median lift {r.median_lift:.0f}, mean log lift "
        f"{r.mean_log_lift:.2f} [{r.log_lift_lo:.2f}, {r.log_lift_hi:.2f}], above chance "
        f"{100 * r.frac_above_chance:.0f}%"
    )
    if pd.notna(r.get("frac_beats_parent", np.nan)):
        text += f", beats parent baseline {100 * r.frac_beats_parent:.0f}%"
    return text + ")"


def summary_md(tables: dict[str, pd.DataFrame], models: dict[str, pd.DataFrame], run: str) -> str:
    out = [f"# Zero-shot run {run}: where it works and where it does not", "",
           "Outcome: lift = AP / prevalence (1 = random ranking). Tail = terms with fewer than 5 training proteins in the "
           "visible folds (zero-count and rare). Intervals: 95% bootstrap over GO terms of the mean log lift; categories "
           f"with fewer than {MIN_TERMS} term-folds are not listed.", ""]  # fmt: skip
    for asp in ("BPO", "MFO", "CCO"):
        out.append(f"## {asp} tail terms")
        for prop in ("name_class", "depth_bin", "branches", "anchor_bin", "anchor_trained_bin", "parent_count_bin", "ia_bin"):
            tb = tables.get(prop)
            if tb is None or tb.empty:
                continue
            s = tb[(tb["aspect"] == asp) & (tb["terms"] == "tail (<5)") & (tb["term_folds"] >= MIN_TERMS)]
            if len(s) < 2:
                continue
            s = s.sort_values("mean_log_lift", ascending=False)
            best, worst = describe_row(s.iloc[0], prop), describe_row(s.iloc[-1], prop)
            out.append(f"* **{prop}**: best {best}; worst {worst}.")
        m = models.get(asp)
        if m is not None:
            sig = m[(m["effect"] != "intercept") & ((m["lo"] > 0) | (m["hi"] < 0))].sort_values("coef_log_lift")
            if len(sig):
                out.append("* adjusted (all properties together), intervals excluding 0: " + "; ".join(
                    f"{r.effect} x{r.lift_ratio:.2f} [{np.exp(r.lo):.2f}, {np.exp(r.hi):.2f}]" for r in sig.itertuples()))  # fmt: skip
        out.append("")
    return "\n".join(out)


def latex_table(tables: dict[str, pd.DataFrame], aspect: str = "BPO") -> str:
    lines = [r"\begin{tabular}{llrrrr}", r"\toprule",
             r"property & value & term-folds & AP & median lift & above chance (\%) \\", r"\midrule"]  # fmt: skip
    for prop, label in (("name_class", "name"), ("depth_bin", "depth"), ("anchor_bin", "X of the name"),
                        ("anchor_trained_bin", "X trained"), ("parent_count_bin", "rarest parent"), ("ia_bin", "IA")):  # fmt: skip
        tb = tables.get(prop)
        if tb is None or tb.empty:
            continue
        s = tb[(tb["aspect"] == aspect) & (tb["terms"] == "tail (<5)") & (tb["term_folds"] >= MIN_TERMS)]
        for i, r in enumerate(s.sort_values("mean_log_lift", ascending=False).itertuples()):
            val = str(getattr(r, prop)).replace("_", r"\_").replace(">=", r"$\geq$").replace("<=", r"$\leq$")
            lines.append(f"{label if i == 0 else ''} & {val} & {r.term_folds} & {r.ap:.3f} & {r.median_lift:.0f} & "
                         f"{100 * r.frac_above_chance:.0f} \\\\")  # fmt: skip
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="v2")
    ap.add_argument("--report", default=str(REPORT))
    ap.add_argument("--obo", default=str(ROOT / "data_cafa5" / "raw" / "eval" / "full_evaluation" / "go-basic.obo"))
    ap.add_argument("--ia", default=str(ROOT / "data_cafa5" / "raw" / "eval" / "full_evaluation" / "IA_t0.tsv"))
    ap.add_argument("--counts", default=None,
                    help="visible_counts.tsv[.gz] from export_fig_data.py, or a folder with the run's fold<f>.json")
    ap.add_argument("--terms-dir", default=str(ROOT / "data_cafa5" / "processed"))
    ap.add_argument("--boot", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    run_dir = Path(a.report) / a.run
    out = run_dir / "profile"
    out.mkdir(parents=True, exist_ok=True)
    go = read_obo(Path(a.obo))
    struct = go_structure(go)
    ia = None
    if Path(a.ia).exists():
        iad = pd.read_csv(a.ia, sep="\t", header=None, names=["go_id", "ia"])
        ia = iad.set_index("go_id")["ia"]
    counts = load_counts(Path(a.counts) if a.counts else None, Path(a.terms_dir))
    apt = load_ap(run_dir)
    story = run_dir / "zero_shot_story_all_terms.tsv"
    t = describe(apt, go, struct, ia, counts)
    if story.exists():
        st = pd.read_csv(story, sep="\t")[["fold", "aspect", "go_id", "ap_parent_gnn", "beats_parent"]]
        t = t.merge(st, on=["fold", "aspect", "go_id"], how="left")
    t = bins(t)
    t.to_csv(out / "terms.tsv", sep="\t", index=False)
    tables = {}
    for prop, explode in PROPERTIES:
        if prop not in t:
            continue
        tb = table_by(t, prop, a.boot, a.seed, explode)
        tb.to_csv(out / f"by_{prop}.tsv", sep="\t", index=False)
        tables[prop] = tb
    models = {}
    for asp in ("BPO", "MFO", "CCO"):
        d = t[(t["aspect"] == asp) & (t["tail"] == "tail (<5)")]
        if len(d) < 100:
            continue
        cov = ["group", "name_class", "depth_bin", "anchor_bin", "def_bin", "synonym_bin"]
        cov += [c for c in ("ia_bin", "anchor_trained_bin", "parent_count_bin") if c in d]
        m = ols_effects(d, cov, a.boot, a.seed)
        m.insert(0, "aspect", asp)
        models[asp] = m
    if models:
        pd.concat(models.values(), ignore_index=True).to_csv(out / "model.tsv", sep="\t", index=False)
    (out / "summary.md").write_text(summary_md(tables, models, a.run))
    (out / "table_profile.tex").write_text(latex_table(tables))
    print((out / "summary.md").read_text())
    log.info("profile written to %s", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
