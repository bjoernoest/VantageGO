"""K1.3b: our own Naive baseline, checked against the released one (cafa5_plan.md: within 0.005).

    python -m cafa5.naive [--threads 16] [--released PATH_TO_cafa5_naive_frequencies.tsv]

Naive scores every protein with the training frequency of each term (propagated labels of the training
proteins). Two checks, both written to ``reports/cafa5/K1_naive.md``:

1. our term frequencies against the released ``cafa5_naive_frequencies.tsv`` (rank correlation, scale ratio,
   terms missing on either side);
2. our predictions for the evaluation proteins, scored through ``cafa5.evaluate`` in the nine cells, next to the
   released frequencies written and scored the same way (top 500 terms per aspect, ``repro/naive_released_capped``).

The denominator of a frequency is not given in the Zenodo README; we use the training proteins annotated in the
term's aspect and report the ratio to the released values, which shows whether the released file used another one.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from cafa5 import ASPECTS, EVAL, RAW, REPORTS
from cafa5.data import PROCESSED
from cafa5.evaluate import MAX_TERMS, evaluate

log = logging.getLogger(__name__)


def term_frequencies() -> pd.DataFrame:
    """term, aspect, count, freq: propagated training frequencies from ``processed/labels_<aspect>.npz``."""
    proteins = pd.read_parquet(PROCESSED / "proteins.parquet")
    train = proteins.is_train.to_numpy()
    rows = []
    for asp in ASPECTS:
        y = sp.load_npz(PROCESSED / f"labels_{asp}.npz").tocsr()[np.flatnonzero(train)]
        terms = pd.read_csv(PROCESSED / f"terms_{asp}.tsv", header=None)[0].tolist()
        annotated = int((y.getnnz(axis=1) > 0).sum())
        count = np.asarray(y.sum(axis=0)).ravel()
        rows.append(
            pd.DataFrame({"term": terms, "aspect": asp, "count": count, "freq": count / max(annotated, 1)})
        )
    return pd.concat(rows, ignore_index=True)


def read_released(path: Path) -> pd.DataFrame:
    """The released frequency file: the column holding GO ids and the first numeric column (names unknown)."""
    df = pd.read_csv(path, sep="\t", header=None, dtype=str)
    if not df.iloc[0].astype(str).str.startswith("GO:").any():  # a header line
        df = pd.read_csv(path, sep="\t", dtype=str)
    term_col = next(c for c in df.columns if df[c].astype(str).str.startswith("GO:").mean() > 0.9)
    num = [c for c in df.columns if c != term_col and pd.to_numeric(df[c], errors="coerce").notna().mean() > 0.9]
    if not num:
        raise ValueError(f"no numeric frequency column in {path}: columns {list(df.columns)}")
    return pd.DataFrame({"term": df[term_col], "released": pd.to_numeric(df[num[0]])})


def compare(ours: pd.DataFrame, released: pd.DataFrame) -> pd.DataFrame:
    m = ours.merge(released.groupby("term", as_index=False).released.max(), on="term", how="outer", indicator=True)
    rows = []
    for asp in (*ASPECTS, "all"):
        s = m if asp == "all" else m[m.aspect == asp]
        both = s[s._merge == "both"]
        both = both[(both.freq > 0) & (both.released > 0)]
        rows.append(
            {
                "aspect": asp,
                "terms ours": int((s._merge != "right_only").sum()),
                "terms released": int((s._merge != "left_only").sum()),
                "in both": len(both),
                "spearman": both.freq.corr(both.released, method="spearman"),
                "median ratio ours/released": float(np.median(both.freq / both.released)) if len(both) else np.nan,
                "max abs diff": float((both.freq - both.released).abs().max()) if len(both) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def eval_proteins() -> list[str]:
    """All proteins of the three ground-truth files (the 24,405 evaluation proteins)."""
    ids: set[str] = set()
    for st in ("no_knowledge", "limited", "partial"):
        ids |= set(pd.read_csv(EVAL / f"eval_terms_{st}_2025_03.tsv", sep="\t", usecols=["EntryID"]).EntryID)
    return sorted(ids)


def write_predictions(freq: pd.DataFrame, proteins: list[str], path: Path, max_terms: int = MAX_TERMS) -> None:
    """The same top-``max_terms`` terms per aspect for every protein (Naive), 3 decimals, > 0."""
    parts = []
    for asp in ASPECTS:
        f = freq[freq.aspect == asp].nlargest(max_terms, "freq")
        f = f[f.freq.round(3) > 0]
        parts.append(f)
    top = pd.concat(parts)
    terms, scores = top.term.to_numpy(), top.freq.round(3).to_numpy()
    with open(path, "w") as out:
        for acc in proteins:
            out.write("".join(f"{acc}\t{t}\t{s:.3f}\n" for t, s in zip(terms, scores, strict=True)))


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--released", type=Path)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--th-step", type=float, default=0.001)
    a = ap.parse_args(argv)
    REPORTS.mkdir(parents=True, exist_ok=True)
    freq = term_frequencies()
    freq.to_csv(REPORTS / "naive_frequencies_ours.tsv", sep="\t", index=False)
    md = ["# K1 Naive baseline: ours vs released", ""]
    rel_path = a.released or next((RAW / "baselines").rglob("cafa5_naive_frequencies.tsv"), None)
    if rel_path is not None and Path(rel_path).exists():
        cmp = compare(freq, read_released(Path(rel_path)))
        md += ["## Term frequencies", "", cmp.round(4).to_string(index=False), ""]
        log.info("frequencies vs released:\n%s", cmp.round(4).to_string(index=False))
    else:
        md += ["Released frequency file not found: frequency comparison skipped.", ""]
    pred = PROCESSED / "naive_ours.tsv"
    write_predictions(freq, eval_proteins(), pred)
    table = evaluate(pred, REPORTS / "repro" / "naive_ours", threads=a.threads, th_step=a.th_step)
    wide = table.pivot_table(index="setting", columns="aspect", values="wFmax").round(4)
    md += ["## wFmax of our Naive predictions", "", wide.to_string(), ""]
    if rel_path is not None and Path(rel_path).exists():
        # the released frequencies through the same writer (top 500 per aspect), so the two Naive rows differ only in the
        # frequencies; the official uncapped Naive file (~29 GB) is not scored (it would not fit in memory)
        from cafa5 import EVAL
        from cafa5.ontology import GoGraph

        go = GoGraph(EVAL / "go-basic.obo")
        rel = read_released(Path(rel_path)).groupby("term", as_index=False).released.max()
        rel = rel.assign(aspect=rel.term.map(dict(zip(go.ids, go.aspect, strict=True)))).dropna(subset=["aspect"])
        rel = rel.rename(columns={"released": "freq"})
        rpred = PROCESSED / "naive_released_capped.tsv"
        write_predictions(rel, eval_proteins(), rpred)
        r = evaluate(rpred, REPORTS / "repro" / "naive_released_capped", threads=a.threads, th_step=a.th_step)
        rw = r.pivot_table(index="setting", columns="aspect", values="wFmax").round(4)
        diff = (wide - rw.reindex_like(wide)).round(4)
        md += ["## wFmax of the released frequencies (same writer, top 500 per aspect)", "", rw.to_string(), "",
               "## ours minus released Naive (gate: |difference| <= 0.005)", "", diff.to_string(), ""]  # fmt: skip
    else:
        md += ["Released frequency file not found: no Naive comparison.", ""]
    (REPORTS / "K1_naive.md").write_text("\n".join(md))
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
