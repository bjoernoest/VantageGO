"""How often a score of the final system is right, measured on held-out proteins.

    python paper_cafa5/calibration.py            # -> paper_cafa5/explorer_calibration.tsv

Runs where the stacker's out-of-fold data is (the cluster: ``data_cafa5stack/oof`` and the processed CAFA5 labels), and needs
nothing from the explanations. For every fold it trains the stacker on the other four, predicts the held-out fold, and counts
how many of the candidate (protein, term) predictions in each score bin are true. The same is done for the mean fusion, which
the final system uses for molecular function.

The result is a small table that is kept in git; the prediction explorer reads it and says, beside a score, how often scores
like it were right. Without the table the explorer shows no such line.

Two things to keep in mind when reading the numbers, both stated on the page as well: the held-out proteins are training
proteins, whose functions are known more completely than those of a protein nobody has studied, and a prediction counts as
right only if the protein is annotated with that exact term (its parents do not count).
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

log = logging.getLogger("calibration")
BINS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
TOP, MIN_IA = 5, 1.0  # the explorer explains the top 5 terms per aspect with IA >= 1: calibrate that selection too


def top_mask(keys: np.ndarray, p: np.ndarray, ia: np.ndarray, v: int) -> np.ndarray:
    """True for the ``TOP`` highest-scoring candidates per protein among terms with IA >= ``MIN_IA`` (the explorer's rule)."""
    prot, term = keys // v, keys % v
    ok = (p > 0) & (ia[term] >= MIN_IA)
    out = np.zeros(len(keys), dtype=bool)
    order = np.lexsort((-ia[term], -p, prot))  # by protein, then score, then specificity
    sel, last, seen = [], -1, 0
    for i in order:
        if not ok[i]:
            continue
        if prot[i] != last:
            last, seen = prot[i], 0
        if seen < TOP:
            sel.append(i)
            seen += 1
    out[sel] = True
    return out


def bin_rows(p: np.ndarray, y: np.ndarray, model: str, aspect: str, selection: str) -> list[dict]:
    rows = []
    idx = np.clip(np.digitize(p, BINS[1:-1], right=False), 0, len(BINS) - 2)
    for b in range(len(BINS) - 1):
        m = idx == b
        n = int(m.sum())
        rows.append({"model": model, "aspect": aspect, "selection": selection, "lo": BINS[b], "hi": BINS[b + 1],
                     "n": n, "hits": int(y[m].sum()), "rate": float(y[m].mean()) if n else float("nan")})  # fmt: skip
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(Path(__file__).with_name("explorer_calibration.tsv")))
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-iter", type=int, default=120)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    from cafa5 import EVAL
    from cafa5stack import metrics, stack
    from cafa5stack.oof import ASPECTS, load_ctx, load_graphs
    from cafa5stack.run import USED, aspect_tables, load_oof

    ctx = load_ctx()
    ontos = metrics.load_ontologies(EVAL / "go-basic.obo", EVAL / "IA_t0.tsv")
    comb, _, _ = load_graphs(ctx)
    has_net = np.asarray(comb.getnnz(axis=1)).ravel() > 0
    tf = aspect_tables(ctx, ontos, has_net)
    oof = load_oof(a.k, USED)

    rows: list[dict] = []
    for asp in ASPECTS:
        v = len(ctx.terms[asp])
        onto = ontos[asp]  # the ontology has its own term order: map every stacker term to its information accretion
        ia = np.asarray([onto.ia[onto.local(t)] if onto.local(t) is not None else 0.0 for t in ctx.terms[asp]], dtype=np.float64)
        tables = {}
        for fld, (acc, per) in oof.items():
            r = np.array([ctx.row[x] for x in acc])
            df, keys = stack.candidate_table(per[asp], tf[asp], has_net[r])
            df["y"] = stack.labels_at(ctx.labels[asp][r].tocsr(), keys)
            mf = stack.mean_fusion(per[asp])
            tables[fld] = (df, keys, stack.value_at(mf, keys, v))
        for fld in range(a.k):
            tr = pd.concat([tables[g][0] for g in range(a.k) if g != fld])
            model = stack.make_model(a.seed, a.max_iter).fit(tr.drop(columns="y"), tr.y)
            df, keys, mfv = tables[fld]
            p = model.predict_proba(df.drop(columns="y"))[:, 1]
            y = df.y.to_numpy()
            for name, s in (("stacker", p), ("mean fusion", np.asarray(mfv, dtype=np.float64))):
                sel = top_mask(keys, s, ia, v)
                rows += [dict(r, fold=fld) for r in bin_rows(s, y, name, asp, "all")]
                rows += [dict(r, fold=fld) for r in bin_rows(s[sel], y[sel], name, asp, "explained")]
            log.info("%s fold %d: %d candidates", asp, fld, len(y))

    df = pd.DataFrame(rows)
    agg = (df.groupby(["model", "aspect", "selection", "lo", "hi"], as_index=False)[["n", "hits"]].sum())
    allasp = (agg.groupby(["model", "selection", "lo", "hi"], as_index=False)[["n", "hits"]].sum().assign(aspect="all"))
    out = pd.concat([agg, allasp], ignore_index=True)
    out["rate"] = out.hits / out.n.where(out.n > 0)
    out = out[["model", "aspect", "selection", "lo", "hi", "n", "hits", "rate"]].round({"rate": 4})
    out.sort_values(["model", "aspect", "selection", "lo"]).to_csv(a.out, sep="\t", index=False)
    print(f"{a.out}: {len(out)} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
