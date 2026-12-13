"""K5 results table: the external methods next to the frozen CAFA5 results and the leaderboard.

    python -m cafa5ext.compare        # reports/cafa5ext/K5_results.{tsv,md}

Reads ``reports/cafa5ext/*/cells.tsv`` (this package) and ``reports/cafa5/K2_results.tsv`` (frozen, read only); the
frozen rows are copied unchanged, nothing is re-scored. Same columns as ``K2_results``: ranking score = mean wFmax over
BPO / MFO / CCO on NK and LK (the Kaggle score), then wFmax per cell.
"""

from __future__ import annotations

import argparse
import logging

import pandas as pd

from cafa5ext import ASPECTS, FROZEN_REPORTS, REPORTS

log = logging.getLogger(__name__)
LABELS = {
    "deepgraphgo_all": "DeepGraphGO, STRING all channels (paper setting)",
    "deepgraphgo_clean": "DeepGraphGO, STRING without database / text mining",
    "interpro_only_gcn0": "control: DeepGraphGO network with 0 graph layers (InterPro only)",
    "deepgozero": "DeepGOZero, trained terms",
    "deepgozero_zero": "DeepGOZero, trained + zero-shot terms",
    "interpro_mlp": "control: DeepGOZero network without axioms (InterPro MLP)",
    "gnn_att": "GNN on STRING: attention over relations + concat + gate, linear head",
}


def wide_row(name: str, cells: pd.DataFrame) -> dict:
    """One K2-style row from a ``cells.tsv`` (setting, aspect, Fmax, wFmax, Smin)."""
    row = {"method": LABELS.get(name, name)}
    nl = cells[cells.setting == "NK+LK"]
    row["ranking score (NK+LK)"] = float(nl.wFmax.iloc[0]) if len(nl) else float("nan")
    for st in ("NK", "LK", "PK"):
        for asp in ASPECTS:
            v = cells[(cells.setting == st) & (cells.aspect == asp)].wFmax
            row[f"{st} {asp}"] = float(v.iloc[0]) if len(v) else float("nan")
    return row


def build() -> pd.DataFrame:
    rows = [
        wide_row(f.parent.name, pd.read_csv(f, sep="\t"))
        for f in sorted([*REPORTS.glob("*/cells.tsv"), *REPORTS.glob("gnn/*/cells.tsv")])
    ]
    ext = pd.DataFrame(rows)
    ref = pd.read_csv(FROZEN_REPORTS / "K2_results.tsv", sep="\t")
    ref["source"] = "frozen CAFA5 track"
    ext["source"] = "K5 (cafa5ext)"
    return pd.concat([ext, ref], ignore_index=True)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    table = build()
    REPORTS.mkdir(parents=True, exist_ok=True)
    table.to_csv(REPORTS / "K5_results.tsv", sep="\t", index=False)
    md = [
        "# CAFA5 K5: DeepGraphGO and DeepGOZero on the CAFA5 data (final ground truth, scored once each)",
        "",
        "wFmax per cell; ranking score = mean wFmax over BPO / MFO / CCO on NK and LK (the Kaggle score).",
        "",
        table.drop(columns="source").round(4).to_string(index=False),
        "",
        "Caveats: DeepGraphGO and DeepGOZero are PyTorch reimplementations of the published models (deviations in",
        "`CAFA5EXT_RUN.md`), not the authors' code. The `control` rows isolate the InterPro input: DeepGraphGO's",
        "gain over its control is what the STRING graph adds, DeepGOZero's gain over its control is what the ontology",
        "axioms add. 'all channels' includes the GO-derived STRING channels (database, text mining); the 'without' row",
        "does not. The frozen rows are copied from `reports/cafa5/K2_results.tsv`; the leaderboard rows are the published",
        "Kaggle scores.",
    ]
    (REPORTS / "K5_results.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
