"""Render the CAFA5 result tables of the preprint from reports/cafa5/*.tsv (no number is typed by hand).

    python paper_cafa5/make_tables.py        # writes paper_cafa5/tables/*.tex

Run again after every change of the reports (K1_repro, K2_results); the paper only \\input's these files.
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "tables"
# released baselines (reports/cafa5/K1_repro.tsv, scored with our harness)
BASELINES = {
    "all_evidence": "Non-experimental annotations (released)",
    "blast_CAFA5": "BLAST (released)",
    "prott5_cosine_1": "ProtT5 kNN, $k=1$ (released)",
    "prott5_cosine_3": "ProtT5 kNN, $k=3$ (released)",
    "prott5_cosine_5": "ProtT5 kNN, $k=5$ (released)",
}
NAMES = {  # K2_results.tsv label -> row label in the paper (order = order in the table)
    "naive_ours": "Naive (training frequencies)",
    "MLP (ProtT5 + taxon)": "MLP (ProtT5 + taxon)",
    "network only, net_full": "STRING label propagation",
    "GNN on STRING (E45c, E47r, E38b ideas)": "STRING GNN",
    "fusion, sequence only (MLP + BLAST + ProtT5 kNN)": "Fusion: MLP + BLAST + kNN",
    "fusion + STRING network (net_full)": "\\quad + label propagation",
    "fusion + GNN on STRING": "\\quad + GNN",
    "fusion + non-experimental annotations": "Fusion + non-exp. annotations",
    "fusion + non-experimental annotations + STRING network": "\\quad + label propagation",
    "fusion + non-experimental annotations + GNN on STRING": "\\quad + GNN",
}
CELLS = [f"{s} {a}" for s in ("NK", "LK") for a in ("BPO", "MFO", "CCO")]


def fmt(x) -> str:
    return "--" if pd.isna(x) else f"{x:.3f}"


def baseline_rows() -> pd.DataFrame:
    """The K1_repro long table as rows in the K2 layout (NK/LK/PK x aspect, ranking score)."""
    d = pd.read_csv(ROOT / "reports/cafa5/K1_repro.tsv", sep="\t")
    d = d[d.setting.isin(["NK", "LK", "PK"])]
    out = {}
    for b, g in d.groupby("baseline"):
        r = {f"{s} {a}": v for s, a, v in zip(g.setting, g.aspect, g.wFmax)}
        r["ranking score (NK+LK)"] = float(g[g.setting.isin(["NK", "LK"])].groupby("aspect").wFmax.mean().mean())
        out[BASELINES[b] if b in BASELINES else b] = r
    return pd.DataFrame(out).T


def main() -> None:
    OUT.mkdir(exist_ok=True)
    t = pd.read_csv(ROOT / "reports/cafa5/K2_results.tsv", sep="\t").set_index("method")
    b = baseline_rows()
    t = pd.concat([t, b.loc[[v for v in BASELINES.values() if v in b.index]]])
    names = {**{v: v for v in BASELINES.values()}, **NAMES}
    order = [*BASELINES.values(), *NAMES]
    rows = [r"\begin{tabular}{lcccccc|c}", r"\toprule",
            r" & \multicolumn{3}{c}{NK} & \multicolumn{3}{c}{LK} & \\",
            r"Method & BPO & MFO & CCO & BPO & MFO & CCO & score \\", r"\midrule"]  # fmt: skip
    for key in order:
        label = names[key]
        if key not in t.index:
            continue
        r = t.loc[key]
        rows.append(" & ".join([label, *(fmt(r.get(c)) for c in CELLS), fmt(r["ranking score (NK+LK)"])]) + r" \\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "main_results.tex").write_text("\n".join(rows) + "\n")
    # PK cells (reported, not part of the Kaggle score)
    rows = [r"\begin{tabular}{lccc}", r"\toprule", r"Method & BPO & MFO & CCO \\", r"\midrule"]
    for key in order:
        label = names[key]
        if key in t.index:
            r = t.loc[key]
            rows.append(" & ".join([label, *(fmt(r.get(f"PK {a}")) for a in ("BPO", "MFO", "CCO"))]) + r" \\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "pk_results.tex").write_text("\n".join(rows) + "\n")
    print("wrote", sorted(p.name for p in OUT.glob("*.tex")))


if __name__ == "__main__":
    main()
