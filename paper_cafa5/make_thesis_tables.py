"""Tables of the thesis chapter on the CAFA5 data, rendered from the report files (no number is typed by hand).

    python paper_cafa5/make_thesis_tables.py        # writes paper_cafa5/tables/thesis_*.tex

Inputs: reports/cafa5/{K1_repro,K1_published_check,K2_results}.tsv, reports/cafa5ext/K5_results.tsv (K5), and, when they exist,
reports/cafa5/report_{ranking,cells,paired,network}.tsv (K6) and reports/cafa5stack/{internal,internal_paired,use_stack}.tsv (K4). A table
whose input does not exist is not written (the thesis shows a placeholder for it). The thesis includes the files with ``\\cafatable``.
Review additions: ``thesis_provenance`` (resources and versions), ``thesis_controls`` (graph controls; paired intervals once
``paper_cafa5/paper_review.py`` has written reports/cafa5/review/, point estimates before), ``thesis_seeds`` (after that job), and
``thesis_numbers.tex`` (macros ``\\cafadiff``, ``\\cafadiffci``, ``\\cafascore`` for numbers in the text) with ``number_check.tsv``.
The preprint's own tables stay with ``paper_cafa5/make_tables.py``.
"""

from __future__ import annotations

import gzip
import re
from pathlib import Path

import numpy as np
import pandas as pd
from go_labels import relabel_lines

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "tables"
R5, R5X, RS = ROOT / "reports" / "cafa5", ROOT / "reports" / "cafa5ext", ROOT / "reports" / "cafa5stack"
CELLS = [f"{s} {a}" for s in ("NK", "LK") for a in ("BPO", "MFO", "CCO")]
SCORE = "ranking score (NK+LK)"
BASELINES = {
    "all_evidence": "Non-experimental annotations (released)",
    "blast_CAFA5": "BLAST (released)",
    "prott5_cosine_3": r"ProtT5 kNN, $k=3$ (released)",
    "prott5_cosine_5": r"ProtT5 kNN, $k=5$ (released)",
}
MAIN = [  # (K2_results label or release key, row label in the thesis); None = a group heading
    (None, "Released baselines"),
    *[(k, v) for k, v in BASELINES.items()],
    ("naive_ours", "Naive (training frequencies)"),
    (None, "Single models"),
    ("MLP (ProtT5 + taxon)", "MLP (ProtT5 + taxon)"),
    ("network only, net_full", "STRING label propagation"),
    ("GNN on STRING (E45c, E47r, E38b ideas)", "STRING GNN (residual messages, linear head)"),
    ("GNN with GO nodes (protein-GO link prediction)", "STRING GNN with GO term nodes (term-dot head)"),
    (None, "Fixed unweighted fusions"),
    ("fusion, sequence only (MLP + BLAST + ProtT5 kNN)", "MLP + BLAST + kNN"),
    ("fusion + STRING network (net_full)", r"\quad + label propagation"),
    ("fusion + GNN on STRING", r"\quad + GNN"),
    ("fusion + GNN with GO nodes (link prediction)", r"\quad + GNN with GO nodes"),
    ("fusion + non-experimental annotations", "MLP + BLAST + kNN + non-exp. annotations"),
    ("fusion + non-experimental annotations + STRING network", r"\quad + label propagation"),
    ("fusion + non-experimental annotations + GNN on STRING", r"\quad + GNN"),
    ("fusion + non-experimental annotations + GNN with GO nodes", r"\quad + GNN with GO nodes"),
]  # fmt: skip
K5 = [
    (None, "Reference (this study)"),
    ("MLP (ProtT5 + taxon)", "MLP (ProtT5 + taxon)"),
    ("GNN on STRING (E45c, E47r, E38b ideas)", "STRING GNN, residual messages"),
    (None, "DeepGraphGO (InterPro + STRING)"),
    ("DeepGraphGO, STRING all channels (paper setting)", "all STRING channels (paper setting)"),
    ("DeepGraphGO, STRING without database / text mining", "without database and text-mining channels"),
    ("control: DeepGraphGO network with 0 graph layers (InterPro only)", "control: 0 graph layers (InterPro only)"),
    (None, "DeepGOZero (InterPro + GO axioms)"),
    ("DeepGOZero, trained terms", "trained terms"),
    ("DeepGOZero, trained + zero-shot terms", "trained and zero-shot terms"),
    ("control: DeepGOZero network without axioms (InterPro MLP)", "control: no axioms (InterPro MLP)"),
    (None, "Third GNN"),
    ("GNN on STRING: attention over relations + concat + gate, linear head", "attention over relations + concat + gate, linear head"),
]  # fmt: skip
LABEL = {
    "mlp": "MLP", "net_full": "label propagation", "gnn": "STRING GNN", "gnn_go": "STRING GNN, GO nodes", "fuse_seq": "fusion, sequence only",
    "fuse_all": "fusion + non-exp. annotations", "fuse_gnn": "fusion + GNN", "fuse_all_gnn": "fusion + non-exp. annotations + GNN",
    "fuse_gnn_go": "fusion + GNN with GO nodes", "fuse_all_gnn_go": "fusion + non-exp. annotations + GNN with GO nodes",
    "fuse_net": "fusion + label propagation", "fuse_all_net": "fusion + non-exp. annotations + label propagation",
    "stack": "stacker", "stack_all": "stacker + non-exp. annotations",
    "k5_deepgraphgo_all": "DeepGraphGO (ours)", "k5_deepgraphgo_clean": "DeepGraphGO, without database and text-mining channels",
    "k5_interpro_only_gcn0": "DeepGraphGO, without graph layers", "k5_interpro_mlp": "InterPro MLP",
    "k5_deepgozero": "DeepGOZero (ours)", "k5_deepgozero_zero": "DeepGOZero, zero-shot terms included",
    "k5_gnn_att": "STRING GNN, attention",
}  # fmt: skip


def fmt(x) -> str:
    return "--" if pd.isna(x) else f"{x:.3f}"


def ci(v, lo, hi) -> str:
    return fmt(v) if pd.isna(lo) else f"{v:.3f} [{lo:.3f}, {hi:.3f}]"


def tex_escape(s: str) -> str:
    return s.replace("_", r"\_").replace("%", r"\%")


def write(name: str, lines: list[str]) -> None:
    OUT.mkdir(exist_ok=True)
    (OUT / f"thesis_{name}.tex").write_text("\n".join(relabel_lines(lines)) + "\n")  # BP, MF, CC as in GO usage
    print("wrote", f"thesis_{name}.tex")


def score_rows(table: pd.DataFrame, spec: list, with_pk: bool = False) -> list[str]:
    head = [r"\begin{tabular}{lcccccc|c}", r"\toprule",
            r" & \multicolumn{3}{c}{NK} & \multicolumn{3}{c}{LK} & \\", r"Method & BPO & MFO & CCO & BPO & MFO & CCO & score \\", r"\midrule"]  # fmt: skip
    rows = head
    first = True
    for key, label in spec:
        if key is None:
            rows += ([] if first else [r"\addlinespace"]) + [
                rf"\multicolumn{{8}}{{l}}{{\emph{{{label}}}}} \\"
            ]
            first = False
            continue
        if key not in table.index:
            continue
        r = table.loc[key]
        rows.append(" & ".join([label, *(fmt(r.get(c)) for c in CELLS), fmt(r[SCORE])]) + r" \\")
    return [*rows, r"\bottomrule", r"\end{tabular}"]


def baseline_rows() -> pd.DataFrame:
    d = pd.read_csv(R5 / "K1_repro.tsv", sep="\t")
    d = d[d.setting.isin(["NK", "LK", "PK"])]
    out = {}
    for b, g in d.groupby("baseline"):
        if b not in BASELINES:
            continue
        r = {f"{s} {a}": v for s, a, v in zip(g.setting, g.aspect, g.wFmax, strict=True)}
        r[SCORE] = float(g[g.setting.isin(["NK", "LK"])].groupby("aspect").wFmax.mean().mean())
        out[b] = r
    return pd.DataFrame(out).T


def main_tables() -> None:
    k2 = pd.read_csv(R5 / "K2_results.tsv", sep="\t").set_index("method")
    k2 = pd.concat([k2, baseline_rows()])
    k2 = k2[~k2.index.duplicated()]  # the released baselines are in K2_results too
    write("main", score_rows(k2, MAIN))
    lb = k2.loc[[m for m in k2.index if ("place" in m or "ProtBoost" in m)], [SCORE]]
    write("leaderboard", [r"\begin{tabular}{lc}", r"\toprule", r"Published Kaggle final score & ranking score \\", r"\midrule",
                          *[f"{m} & {fmt(v)} \\\\" for m, v in lb[SCORE].items()], r"\bottomrule", r"\end{tabular}"])  # fmt: skip
    rows = [r"\begin{tabular}{lccc}", r"\toprule", r"Method & BPO & MFO & CCO \\", r"\midrule"]
    for key, label in MAIN:
        if key is not None and key in k2.index:
            rows.append(
                " & ".join([label, *(fmt(k2.loc[key].get(f"PK {a}")) for a in ("BPO", "MFO", "CCO"))])
                + r" \\"
            )
    write("pk", [*rows, r"\bottomrule", r"\end{tabular}"])
    # the 2 x 2 design of the three GNNs (protein side x head)
    g = {
        k: k2.loc[k][SCORE]
        for k in ("GNN on STRING (E45c, E47r, E38b ideas)", "GNN with GO nodes (protein-GO link prediction)")
        if k in k2.index
    }
    k5f = R5X / "K5_results.tsv"
    att = np.nan
    if k5f.exists():
        k5 = pd.read_csv(k5f, sep="\t").set_index("method")
        a = [m for m in k5.index if m.startswith("GNN on STRING: attention")]
        att = k5.loc[a[0], SCORE] if a else np.nan
    res = g.get("GNN on STRING (E45c, E47r, E38b ideas)", np.nan)
    go = g.get("GNN with GO nodes (protein-GO link prediction)", np.nan)
    write("design", [r"\begin{tabular}{lcc}", r"\toprule", r"Protein side & linear head & term-as-node head \\", r"\midrule",
                     rf"residual per-relation messages & {fmt(res)} & (not built) \\",
                     rf"attention over relations + concat + gate & {fmt(att)} & {fmt(go)} \\", r"\bottomrule", r"\end{tabular}"])  # fmt: skip


def repro_table() -> None:
    f = R5 / "K1_published_check.tsv"
    if not f.exists():
        return
    d = pd.read_csv(f, sep="\t")
    rows = [r"\begin{tabular}{lrrrrr}", r"\toprule",
            r"Baseline & cells compared & within 0.002 & within 0.003 & above 0.003 & largest $|$difference$|$ \\", r"\midrule"]  # fmt: skip
    for b, g in d.groupby("baseline"):
        sc = g[g["ours"].notna()]
        if not len(sc):
            rows.append(rf"{tex_escape(b)} & 0 & -- & -- & -- & not scored here \\")
            continue
        diff = sc["diff"].abs()
        rows.append(
            rf"{tex_escape(b)} & {len(sc)} & {(diff <= 0.002).sum()} & {((diff > 0.002) & (diff <= 0.003)).sum()} & {(diff > 0.003).sum()} & {diff.max():.4f} \\"
        )
    write("repro", [*rows, r"\bottomrule", r"\end{tabular}"])


def k5_table() -> None:
    f = R5X / "K5_results.tsv"
    if not f.exists():
        return
    t = pd.read_csv(f, sep="\t").drop_duplicates("method").set_index("method")
    write("k5", score_rows(t, K5))


def k6_tables() -> None:
    rank, cells = R5 / "report_ranking.tsv", R5 / "report_cells.tsv"
    if rank.exists():
        r = pd.read_csv(rank, sep="\t").sort_values("ranking", ascending=False)
        write("ci", [r"\begin{tabular}{lc}", r"\toprule", r"Model & ranking score [95\% interval] \\", r"\midrule",
                     *[f"{LABEL.get(m, tex_escape(m))} & {ci(v, lo, hi)} \\\\" for m, v, lo, hi in zip(r.model, r.ranking, r.lo, r.hi, strict=True)],
                     r"\bottomrule", r"\end{tabular}"])  # fmt: skip
    if cells.exists():
        c = pd.read_csv(cells, sep="\t")
        bad = c[~c.agrees]
        write("agree", [r"\begin{tabular}{lcc}", r"\toprule", r"Model & cells & differing from the evaluator by more than 0.002 \\", r"\midrule",
                        *[f"{LABEL.get(m, tex_escape(m))} & {len(g)} & {int((~g.agrees).sum())} \\\\" for m, g in c.groupby("model")],
                        r"\bottomrule", r"\end{tabular}"]) if len(bad) or len(c) else None  # fmt: skip
    pf = R5 / "report_paired.tsv"
    if pf.exists():
        p = pd.read_csv(pf, sep="\t")
        if len(p):
            write("paired", [r"\begin{tabular}{llcc}", r"\toprule", r"A & B & A $-$ B [95\% interval] & share of resamples, A not better \\", r"\midrule",
                             *[f"{LABEL.get(a, a)} & {LABEL.get(b, b)} & {ci(d, lo, hi)} & {pn:.3f} \\\\" for a, b, d, lo, hi, pn in
                               zip(p.a, p.b, p['diff'], p.lo, p.hi, p.p_not_better, strict=True)], r"\bottomrule", r"\end{tabular}"])  # fmt: skip
    nf = R5 / "report_network.tsv"
    if nf.exists():
        n = pd.read_csv(nf, sep="\t")
        rows = [
            r"\begin{tabular}{lcc}",
            r"\toprule",
            r"Model & with a STRING network & without \\",
            r"\midrule",
        ]
        for m, g in n.groupby("model", sort=False):
            a, b = g[g.proteins == "with network"], g[g.proteins == "without network"]
            if len(a) and len(b):
                rows.append(
                    f"{LABEL.get(m, tex_escape(m))} & {fmt(a.ranking.iloc[0])} ({int(a.n.iloc[0])}) & {fmt(b.ranking.iloc[0])} ({int(b.n.iloc[0])}) \\\\"
                )
        write("network", [*rows, r"\bottomrule", r"\end{tabular}"])


def stack_tables() -> None:
    f = RS / "internal.tsv"
    if not f.exists():
        return
    t = pd.read_csv(f, sep="\t")
    models = list(dict.fromkeys(t.model))
    rows = [
        r"\begin{tabular}{l" + "c" * 3 + "}",
        r"\toprule",
        r"Model (out-of-fold) & BPO & MFO & CCO \\",
        r"\midrule",
    ]
    for m in sorted(models, key=lambda x: (x != "stack", x)):
        cells = []
        for asp in ("BPO", "MFO", "CCO"):
            x = t[(t.model == m) & (t.aspect == asp)]
            cells.append(ci(x.wFmax.iloc[0], x.lo.iloc[0], x.hi.iloc[0]) if len(x) else "--")
        rows.append(f"{LABEL.get(m, tex_escape(m))} & " + " & ".join(cells) + r" \\")
    write("stack_internal", [*rows, r"\bottomrule", r"\end{tabular}"])
    pf, uf = RS / "internal_paired.tsv", RS / "use_stack.tsv"
    if pf.exists():
        p = pd.read_csv(pf, sep="\t")
        use = pd.read_csv(uf, sep="\t", index_col=0).iloc[:, 0] if uf.exists() else pd.Series(dtype=bool)
        rows = [
            r"\begin{tabular}{llccc}",
            r"\toprule",
            r"Aspect & stacker $-$ & difference [95\% interval] & P(not better) & stacker used \\",
            r"\midrule",
        ]
        for _, x in p.iterrows():
            rows.append(f"{x.aspect} & {LABEL.get(x.stack_minus, tex_escape(x.stack_minus))} & {ci(x['diff'], x.lo, x.hi)} & {x.p_not_better:.3f} & "
                        f"{'yes' if use.get(x.aspect, False) else 'no'} \\\\")  # fmt: skip
        write("stack_paired", [*rows, r"\bottomrule", r"\end{tabular}"])


def source_constant(rel: str, name: str) -> str:
    """A string constant from a source file, read as text so this script needs no model dependencies."""
    m = re.search(rf'^{name}\s*=\s*"([^"]+)"', (ROOT / rel).read_text(), re.M)
    if not m:
        raise ValueError(f"{name} not found in {rel}")
    return m.group(1)


def go_version() -> str:
    with gzip.open(R5 / "fig_data" / "go-basic.obo.gz", "rt") as fh:
        for line in fh:
            if line.startswith("data-version:"):
                return line.split(":", 1)[1].strip().removeprefix("releases/")
    raise ValueError("go-basic.obo.gz has no data-version")


def provenance_table() -> None:
    """Every external resource, its exact version, its use, and whether it can carry information from after t0."""
    tax = pd.read_csv(R5 / "paper_data" / "taxon_mapping_summary.tsv", sep="\t").set_index("proteins")
    n_train, n_eval = int(tax.loc["training proteins", "n"]), int(tax.loc["evaluation proteins", "n"])
    eval_edge = int(tax.loc["evaluation proteins", "with >= 1 STRING edge"])
    string_v = source_constant("src/cafa5/string_net.py", "VERSION")
    prott5 = source_constant("src/gobp/features/protein.py", "PROTT5_MODEL")
    interpro = source_constant("src/cafa5ext/interpro.py", "RELEASE")
    evaluator = re.search(r"^EVAL_COMMIT=(\w+)", (ROOT / "scripts" / "cafa5_prep.sh").read_text(), re.M).group(1)
    rows = [  # (resource, version, used for, post-t0 information possible)
        ("GO ontology (\\texttt{go-basic})", f"{go_version()} (CAFA5 release)", "propagation, term vocabulary, evaluation", "no"),
        ("Training annotations", f"CAFA5 training set, UniProtKB 2022\\_05; {n_train:,} proteins", "labels of every model", "no"),
        ("Known annotations at $t_0$", "\\texttt{known\\_t0.tsv}, CAFA5 evaluation data (README date 2023-08-14)",
         "known terms of PK proteins, removed from scoring", "no"),
        ("Ground truth", f"\\texttt{{eval\\_terms\\_*\\_2025\\_03.tsv}}, UniProt 2025\\_03; {n_eval:,} proteins (NK, LK, PK)",
         "evaluation only; every look logged", "by design (target)"),
        ("Information accretion", "\\texttt{IA\\_t0.tsv}, CAFA5 evaluation data", "term weights of wF$_{\\max}$", "no"),
        ("Evaluation data and baselines", "Zenodo record 22381862 (evaluation files identical to 20186533)",
         "non-exp.\\ annotations at $t_0$, BLAST, ProtT5 kNN", "no"),
        ("Evaluator", f"CAFA-evaluator-PK, commit \\texttt{{{evaluator[:7]}}}; command of the Zenodo README", "all scores", "--"),
        ("STRING", f"{string_v} (2021); combined score $\\geq 400$; ids mapped to UniProt through the {string_v} alias files",
         f"graph; {eval_edge:,} of {n_eval:,} evaluation proteins with $\\geq 1$ edge", "no (released before $t_0$)"),
        ("NCBI taxonomy", "\\texttt{taxdump} at download time", "mapping strains to STRING genomes only (no annotations)",
         "metadata only"),
        ("Protein language model", f"\\texttt{{{tex_escape(prott5)}}}; UniProt per-protein Swiss-Prot embeddings where available",
         "node features of the MLP and the GNN", "no (sequence only)"),
        ("InterPro", f"release {interpro} (2023-05-09)", "DeepGraphGO and DeepGOZero inputs", "no (released before $t_0$)"),
    ]  # fmt: skip
    write("provenance", [r"\begin{tabular}{p{3.2cm}p{5.6cm}p{4.4cm}p{2.4cm}}", r"\toprule",
                         r"Resource & Exact version & Used for & Post-$t_0$ information? \\", r"\midrule",
                         *[" & ".join(r) + r" \\" for r in rows], r"\bottomrule", r"\end{tabular}"])  # fmt: skip


CONTROL_ROWS = [  # (a, b, label); the review contrasts of paper_review.py, in the order of the argument
    ("c_gnn_ref", "c_gnn_empty", "graph, same architecture and training (GNN $-$ no edges)"),
    ("c_gnn_ref", "c_gnn_rewired", "real against degree-preserving rewired neighbours"),
    ("c_gnn_rewired", "c_gnn_empty", "rewired graph against no edges"),
    ("c_gnn_ref", "c_gnn_clean", "STRING database and text-mining channels"),
    ("c_gnn_ref", "c_gnn_randrm", "the same number of random edges"),
    ("c_gnn_randrm", "c_gnn_clean", "database/text-mining against random edges, same count"),
    ("c_gnn_ref", "c_gnn_noprof", "shared-partner relation"),
    ("c_gnn_ref", "c_gnn_nolabel", "neighbour-label term"),
    ("c_gnn_empty", "mlp", "architecture without a graph (no edges $-$ MLP)"),
    ("fuse_c_gnn_ref", "fuse_c_gnn_empty", "in the fusion: graph against no edges"),
    ("fuse_c_gnn_ref", "fuse_c_gnn_rewired", "in the fusion: real against rewired neighbours"),
    ("fuse_c_gnn_ref", "fuse_c_gnn_clean", "in the fusion: database and text-mining channels"),
]  # fmt: skip
CONTROL_CELLS = ["LK BPO", "LK CCO", "ranking"]


def controls_table() -> None:
    """Graph controls with paired intervals (paper_review.py); before that job, point estimates from the evaluator."""
    pf = R5 / "review" / "paired_review.tsv"
    if pf.exists():
        p = pd.read_csv(pf, sep="\t")
        p = p[p.group == "all proteins"].set_index(["a", "b", "cell"])
        rows = [r"\begin{tabular}{lccc}", r"\toprule", r"A $-$ B measures & " + " & ".join(CONTROL_CELLS) + r" \\", r"\midrule"]
        for a, b, label in CONTROL_ROWS:
            if (a, b, "ranking") not in p.index:
                continue
            vals = [ci(*p.loc[(a, b, c), ["diff", "lo", "hi"]]) if (a, b, c) in p.index else "--" for c in CONTROL_CELLS]
            rows.append(f"{label} & " + " & ".join(vals) + r" \\")
        write("controls", [*rows, r"\bottomrule", r"\end{tabular}"])
        return
    rc = ROOT / "reports" / "cafa5ctrl"
    pts = {}
    for d in sorted((rc / "gnn").glob("*/")) + sorted((rc / "mlp").glob("*/")):
        f = d / "cells.tsv"
        if f.exists() and not d.name.startswith("arch_"):
            c = pd.read_csv(f, sep="\t")
            w = {f"{s} {a}": v for s, a, v in zip(c.setting, c.aspect, c.wFmax, strict=True)}
            w["ranking"] = float(np.mean([w[x] for x in CELLS]))
            pts["c_" + d.name] = w
    rows = [r"\begin{tabular}{lccc}", r"\toprule", r"A $-$ B measures (point estimates, no interval yet) & " + " & ".join(CONTROL_CELLS) + r" \\",
            r"\midrule"]  # fmt: skip
    for a, b, label in CONTROL_ROWS:
        a, b = ("c_mlp_ref" if x == "mlp" else x for x in (a, b))
        if a in pts and b in pts:
            rows.append(f"{label} & " + " & ".join(f"{pts[a][c] - pts[b][c]:+.3f}" for c in CONTROL_CELLS) + r" \\")
    write("controls", [*rows, r"\bottomrule", r"\end{tabular}"])


def seeds_table() -> None:
    """Between-seed spread of the rerun GNN and MLP and of their per-seed differences (paper_review.py, review S4)."""
    sf, df = R5 / "review" / "seeds.tsv", R5 / "review" / "seed_diffs.tsv"
    if not sf.exists():
        return
    s = pd.read_csv(sf, sep="\t")
    s = s[s.cell.isin(CONTROL_CELLS + ["NK BPO", "PK BPO"])]
    rows = [r"\begin{tabular}{llccccc}", r"\toprule", r"Model & cell & seeds & mean & SD & min & max \\", r"\midrule"]
    rows += [f"{LABEL_C.get(r.model, tex_escape(r.model))} & {r.cell} & {r.seeds} & {fmt(r['mean'])} & {fmt(r.sd)} & {fmt(r['min'])} & {fmt(r['max'])} \\\\"
             for _, r in s.iterrows()]  # fmt: skip
    if df.exists():
        d = pd.read_csv(df, sep="\t")
        d = d[d.cell.isin(s.cell.unique())]
        rows += [r"\midrule", r"\multicolumn{7}{l}{\emph{Same-seed differences}} \\"]
        rows += [f"{LABEL_C.get(r.a, r.a)} $-$ {LABEL_C.get(r.b, r.b)} & {r.cell} & {r.seeds} & {r.mean_diff:+.3f} & {fmt(r.sd_diff)} & "
                 f"{r.min_diff:+.3f} & {r.max_diff:+.3f} \\\\" for _, r in d.iterrows()]  # fmt: skip
    write("seeds", [*rows, r"\bottomrule", r"\end{tabular}"])


LABEL_C = {**LABEL, "c_gnn_ref": "GNN (rerun)", "c_mlp_ref": "MLP (rerun)", "c_gnn_empty": "GNN, no edges"}


def numbers_and_check() -> None:
    """LaTeX macros for every paired difference and score, and a check that no difference contradicts its scores.

    The text uses \\cafadiff{a}{b}{cell} and \\cafascore{model}{cell} instead of typed numbers, so every number of the
    chapter comes from the same files as the tables. A difference is reported from the paired bootstrap file; the check
    flags contrasts whose rounded difference is not the difference of the rounded scores (the 0.019 / 0.020 kind).
    """
    pairs = [pd.read_csv(R5 / "paper_data" / "paired_all.tsv", sep="\t")]
    pr = R5 / "review" / "paired_review.tsv"
    if pr.exists():
        pairs.append(pd.read_csv(pr, sep="\t"))
    p = pd.concat(pairs).drop_duplicates(["a", "b", "group", "cell"])
    p = p[p.group == "all proteins"]
    cells = pd.read_csv(R5 / "report_cells.tsv", sep="\t")
    score = {(m, f"{s} {a}"): v for m, s, a, v in zip(cells.model, cells.setting, cells.aspect, cells.wFmax, strict=True)}
    rank = pd.read_csv(R5 / "report_ranking.tsv", sep="\t")
    score.update({(m, "ranking"): v for m, v in zip(rank.model, rank.ranking, strict=True)})
    cr = R5 / "review" / "cells_review.tsv"
    if cr.exists():
        c = pd.read_csv(cr, sep="\t")
        score.update({(m, cl): v for m, cl, v in zip(c.model, c.cell, c.wFmax, strict=True) if (m, cl) not in score})
    lines = ["% Generated by paper_cafa5/make_thesis_tables.py; do not edit.",
             r"\providecommand{\cafadiff}[3]{\ifcsname cafad:#1:#2:#3\endcsname\csname cafad:#1:#2:#3\endcsname\else\textcolor{red}{[no difference #1 - #2, #3]}\fi}",
             r"\providecommand{\cafadiffci}[3]{\ifcsname cafadci:#1:#2:#3\endcsname\csname cafadci:#1:#2:#3\endcsname\else\textcolor{red}{[no difference #1 - #2, #3]}\fi}",
             r"\providecommand{\cafascore}[2]{\ifcsname cafas:#1:#2\endcsname\csname cafas:#1:#2\endcsname\else\textcolor{red}{[no score #1, #2]}\fi}"]  # fmt: skip
    check = []
    for r in p.itertuples():
        lines.append(rf"\expandafter\def\csname cafad:{r.a}:{r.b}:{r.cell}\endcsname{{{r.diff:+.3f}}}")
        lines.append(rf"\expandafter\def\csname cafadci:{r.a}:{r.b}:{r.cell}\endcsname{{{r.diff:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]}}")
        sa, sb = score.get((r.a, r.cell)), score.get((r.b, r.cell))
        if sa is not None and sb is not None:
            from_scores = round(sa, 3) - round(sb, 3)
            check.append({"a": r.a, "b": r.b, "cell": r.cell, "diff": round(r.diff, 3), "diff_of_rounded_scores": round(from_scores, 3),
                          "score_a": round(sa, 3), "score_b": round(sb, 3), "consistent": abs(round(r.diff, 3) - from_scores) < 5e-4})  # fmt: skip
    lines += [rf"\expandafter\def\csname cafas:{m}:{c}\endcsname{{{v:.3f}}}" for (m, c), v in sorted(score.items())]
    (OUT / "thesis_numbers.tex").write_text("\n".join(lines) + "\n")
    print("wrote thesis_numbers.tex")
    chk = pd.DataFrame(check)
    chk.to_csv(OUT / "number_check.tsv", sep="\t", index=False)
    bad = chk[~chk.consistent] if len(chk) else chk
    print(f"number check: {len(bad)} of {len(chk)} differences differ from the difference of the rounded scores "
          f"(write 'computed before rounding' where they are quoted; list in number_check.tsv)")  # fmt: skip


def main() -> None:
    main_tables()
    repro_table()
    k5_table()
    k6_tables()
    stack_tables()
    provenance_table()
    controls_table()
    seeds_table()
    numbers_and_check()


if __name__ == "__main__":
    main()
