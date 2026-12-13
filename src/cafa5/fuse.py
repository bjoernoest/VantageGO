"""K2 fusion and the results table: the MLP with the released CAFA5 baselines and the STRING component, scored once.

    python -m cafa5.fuse [--mlp NAME] [--threads 16]

Fusion = the unweighted mean of the component scores (a missing score counts as 0), fixed before any run so that
nothing is tuned on the final ground truth. Variants (the ones needing the network component are skipped without it):

* ``fuse_seq``     : MLP + BLAST (CAFA5) + ProtT5 kNN (cosine, k = 3)                        (sequence only)
* ``fuse_all``     : fuse_seq + non-experimental annotations at t0 (``all_evidence``)         (allowed in CAFA5)
* ``fuse_net``     : fuse_seq + the STRING label-propagation component ``net_full`` (``cafa5.net``)
* ``fuse_all_net`` : fuse_all + ``net_full``
* ``fuse_gnn``     : fuse_seq + the GNN (``cafa5.gnn``)                                       (the headline of the track)
* ``fuse_all_gnn`` : fuse_all + the GNN

Memory: every component is read in chunks, restricted to the evaluation proteins, and kept as integer keys
(protein * n_terms + term, int64) plus float32 scores; nothing is held as strings. A component with N rows costs 12 N
bytes, the fusion a few times that: about 10 GB for 200 million rows in total. Predictions are capped at 500 terms per
protein and aspect. Every scoring is appended to ``reports/cafa5/final_runs.log``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)
COMPONENTS = {"blast": "blast_CAFA5", "knn": "prott5_cosine_3", "evidence": "all_evidence"}
VARIANTS = {
    "fuse_seq": ("mlp", "blast", "knn"),
    "fuse_all": ("mlp", "blast", "knn", "evidence"),
    "fuse_net": ("mlp", "blast", "knn", "net"),
    "fuse_all_net": ("mlp", "blast", "knn", "evidence", "net"),
    "fuse_gnn": ("mlp", "blast", "knn", "gnn"),  # + the GNN (cafa5.gnn): the headline of the track
    "fuse_all_gnn": ("mlp", "blast", "knn", "evidence", "gnn"),
    "fuse_gnn_go": ("mlp", "blast", "knn", "gnn_go"),  # + the GNN with GO term nodes (cafa5.gnn_go)
    "fuse_all_gnn_go": ("mlp", "blast", "knn", "evidence", "gnn_go"),
}
LABELS = {
    "fuse_seq": "fusion, sequence only (MLP + BLAST + ProtT5 kNN)",
    "fuse_all": "fusion + non-experimental annotations",
    "fuse_net": "fusion + STRING network (net_full)",
    "fuse_all_net": "fusion + non-experimental annotations + STRING network",
    "fuse_gnn": "fusion + GNN on STRING",
    "fuse_all_gnn": "fusion + non-experimental annotations + GNN on STRING",
    "fuse_gnn_go": "fusion + GNN with GO nodes (link prediction)",
    "fuse_all_gnn_go": "fusion + non-experimental annotations + GNN with GO nodes",
}
ASPECT_CODE = {"BPO": 0, "MFO": 1, "CCO": 2}
# published CAFA5 Kaggle final scores quoted in cafa5_plan.md (ranking score = mean wFmax over BPO/MFO/CCO, NK+LK)
LEADERBOARD = {"ProtBoost (rank 2)": 0.58240, "third place": 0.57276, "fourth place": 0.56245}


def read_scores(
    path: Path, proteins: pd.Index, terms: pd.Index, chunk: int = 5_000_000
) -> tuple[np.ndarray, np.ndarray]:
    """(keys, scores) of a tab-separated ``protein term score`` file, restricted to ``proteins`` and known ``terms``.

    keys = protein_code * len(terms) + term_code (int64); header lines and unknown ids are dropped."""
    keys, scores = [], []
    n_terms = len(terms)
    for df in pd.read_csv(path, sep="\t", header=None, names=["p", "t", "s"], chunksize=chunk, dtype=str):
        p, t = proteins.get_indexer(df.p), terms.get_indexer(df.t)
        s = pd.to_numeric(df.s, errors="coerce").to_numpy(np.float64)
        ok = (p >= 0) & (t >= 0) & ~np.isnan(s)
        keys.append(p[ok].astype(np.int64) * n_terms + t[ok])
        scores.append(s[ok].astype(np.float32))
    if not keys:
        return np.zeros(0, np.int64), np.zeros(0, np.float32)
    return np.concatenate(keys), np.concatenate(scores)


def fuse(
    components: list[tuple[np.ndarray, np.ndarray]], n_terms: int, term_aspect: np.ndarray, max_terms: int = 500
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean over the components (missing = 0), top ``max_terms`` per protein and aspect.

    ``term_aspect``: aspect code per term (-1 = not scored). Returns (protein codes, term codes, scores > 0)."""
    n = len(components)
    keys = np.concatenate([k for k, _ in components])
    sc = np.clip(np.concatenate([s for _, s in components]), 0.0, 1.0)
    order = np.argsort(keys, kind="stable")
    keys, sc = keys[order], sc[order]
    del order
    start = np.r_[0, np.flatnonzero(np.diff(keys)) + 1]
    mean = np.add.reduceat(sc, start) / n
    uniq = keys[start]
    del keys, sc
    p, t = uniq // n_terms, (uniq % n_terms).astype(np.int64)
    asp = term_aspect[t]
    ok = asp >= 0
    p, t, mean, asp = p[ok], t[ok], np.round(mean[ok], 3).astype(np.float32), asp[ok]
    group = p * 3 + asp
    order = np.lexsort((-mean, group))  # per (protein, aspect): best score first
    group, p, t, mean = group[order], p[order], t[order], mean[order]
    first = np.r_[0, np.flatnonzero(np.diff(group)) + 1]
    rank = np.arange(len(group)) - np.repeat(first, np.diff(np.r_[first, len(group)]))
    keep = (rank < max_terms) & (mean > 0)
    return p[keep], t[keep], mean[keep]


def write_fused(path: Path, p, t, s, proteins: pd.Index, terms: pd.Index, chunk: int = 5_000_000) -> None:
    with open(path, "w") as f:
        for i in range(0, len(p), chunk):
            sl = slice(i, i + chunk)
            pd.DataFrame(
                {"p": proteins.to_numpy()[p[sl]], "t": terms.to_numpy()[t[sl]], "s": s[sl]}
            ).to_csv(f, sep="\t", index=False, header=False, float_format="%.3f")


def ranking_score(cells: pd.DataFrame) -> float:
    c = cells[cells.setting.isin(["NK", "LK"]) & cells.aspect.isin(["BPO", "MFO", "CCO"])]
    return float(c.groupby("aspect").wFmax.mean().mean())


def main(argv: list[str] | None = None) -> int:
    from cafa5 import EVAL, REPORTS
    from cafa5.evaluate import evaluate
    from cafa5.naive import eval_proteins
    from cafa5.ontology import GoGraph
    from cafa5.reproduce import find

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mlp", default="mlp_prott5_taxon")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--table-only", action="store_true", help="rebuild K2_results from the existing cells.tsv files; fuses and scores nothing")
    a = ap.parse_args(argv)
    if not a.table_only:
        proteins = pd.Index(sorted(eval_proteins()))
        go = GoGraph(EVAL / "go-basic.obo")
        terms = pd.Index(go.ids)
        term_aspect = np.array([ASPECT_CODE.get(x, -1) for x in go.aspect], dtype=np.int64)
    comp = {} if a.table_only else {"mlp": read_scores(REPORTS / "mlp" / a.mlp / "predictions.tsv", proteins, terms)}
    for key, name in () if a.table_only else COMPONENTS.items():
        comp[key] = read_scores(find(name), proteins, terms)
        log.info("%s: %d rows for the evaluation proteins", name, len(comp[key][0]))
    net_pred = REPORTS / "net" / "net_full" / "predictions.tsv"
    if net_pred.exists() and not a.table_only:
        comp["net"] = read_scores(net_pred, proteins, terms)
    gnn_pred = REPORTS / "gnn" / "gnn_string" / "predictions.tsv"
    if gnn_pred.exists() and not a.table_only:
        comp["gnn"] = read_scores(gnn_pred, proteins, terms)
    gogo_pred = REPORTS / "gnn" / "gnn_go" / "predictions.tsv"
    if gogo_pred.exists() and not a.table_only:
        comp["gnn_go"] = read_scores(gogo_pred, proteins, terms)
    results = {}
    for variant, keys in VARIANTS.items():
        if a.table_only:
            cf = REPORTS / "fusion" / variant / "cells.tsv"
            if cf.exists():
                results[variant] = pd.read_csv(cf, sep="\t")
            continue
        if any(k not in comp for k in keys):
            log.info("%s skipped: component missing (%s)", variant, [k for k in keys if k not in comp])
            continue
        out = REPORTS / "fusion" / variant
        out.mkdir(parents=True, exist_ok=True)
        pred = out / "predictions.tsv"
        p, t, s = fuse([comp[k] for k in keys], len(terms), term_aspect)
        write_fused(pred, p, t, s, proteins, terms)
        del p, t, s
        with open(REPORTS / "final_runs.log", "a") as f:
            f.write(f"{dt.datetime.now().isoformat(timespec='seconds')}\t{variant}\tcomponents={','.join(keys)}\n")
        results[variant] = evaluate(pred, out / "eval", threads=a.threads)
        results[variant].to_csv(out / "cells.tsv", sep="\t", index=False)
    rows = []
    cells_of = {
        b: pd.read_csv(REPORTS / "repro" / b / "cells.tsv", sep="\t")
        for b in (*COMPONENTS.values(), "prott5_cosine_1", "prott5_cosine_5", "naive_ours", "naive_released_capped")
        if (REPORTS / "repro" / b / "cells.tsv").exists()
    }
    cells_of["MLP (ProtT5 + taxon)"] = pd.read_csv(REPORTS / "mlp" / a.mlp / "cells.tsv", sep="\t")
    for v in ("net_base", "net_conf", "net_full"):
        if (REPORTS / "net" / v / "cells.tsv").exists():
            cells_of[f"network only, {v}"] = pd.read_csv(REPORTS / "net" / v / "cells.tsv", sep="\t")
    if (REPORTS / "gnn" / "gnn_string" / "cells.tsv").exists():
        cells_of["GNN on STRING (E45c, E47r, E38b ideas)"] = pd.read_csv(REPORTS / "gnn" / "gnn_string" / "cells.tsv", sep="\t")
    if (REPORTS / "gnn" / "gnn_go" / "cells.tsv").exists():
        cells_of["GNN with GO nodes (protein-GO link prediction)"] = pd.read_csv(REPORTS / "gnn" / "gnn_go" / "cells.tsv", sep="\t")
    cells_of.update({LABELS[v]: results[v] for v in VARIANTS if v in results})
    for name, cells in cells_of.items():
        w = cells.pivot_table(index="setting", columns="aspect", values="wFmax")
        row = {"method": name, "ranking score (NK+LK)": ranking_score(cells)}
        for st in ("NK", "LK", "PK"):
            for asp in ("BPO", "MFO", "CCO"):
                if st in w.index and asp in w.columns:
                    row[f"{st} {asp}"] = w.loc[st, asp]
        rows.append(row)
    ref = pd.DataFrame({"method": list(LEADERBOARD), "ranking score (NK+LK)": list(LEADERBOARD.values())})
    table = pd.concat([pd.DataFrame(rows), ref], ignore_index=True)
    table.to_csv(REPORTS / "K2_results.tsv", sep="\t", index=False)
    md = [
        "# CAFA5 results (final ground truth, scored once)",
        "",
        "wFmax per cell; ranking score = mean wFmax over BPO/MFO/CCO on NK and LK (the Kaggle score).",
        "",
        table.round(4).to_string(index=False),
        "",
        "Caveats: the leaderboard rows are the published Kaggle final scores quoted in `cafa5_plan.md`; they are comparable only",
        "if this harness reproduces the official baselines (`K1_repro.md`). The fusions are unweighted means fixed in advance; those",
        "with all_evidence add GO-derived non-experimental annotations. The network rows are label propagation over STRING",
        "(E45c / E47r / E38b ideas); the GNN row is a compact re-implementation on the same graph. A network can only help the proteins",
        "that have one (see net/*/coverage.txt).",
        "",
    ]
    (REPORTS / "K2_results.md").write_text("\n".join(md))
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
