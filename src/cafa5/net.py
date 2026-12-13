"""K3-lite: a STRING network component with the three thesis ideas that held up, scored once on the final ground truth.

    python -m cafa5.net [--min-proteins 200] [--threads 16]

This is a label-propagation component (one hop, NetGO's Net-KNN idea), **not the GNN**: a protein's score for a term is
the weighted share of its STRING neighbours that carry the term. The three ideas are carried over as follows:

* E45c confidence-aware aggregation: the weights of a protein's edges are divided by (their sum + 1), so a protein with
  few or weak edges gets a weaker message than one with many strong edges (plain weighted mean otherwise).
* E47r profile relations: besides the STRING edges, proteins are linked by shared interaction partners (idf-weighted
  cosine of their experimental STRING partners, ``gobp.graph.profile``); the two relations are averaged. (E47r also dropped
  BioGRID; there is no BioGRID here.)
* E38b targets' own labels hidden: only neighbours' labels are used, never a protein's own, so a known annotation of an
  evaluation protein is not echoed (matters for PK).

Variants (all scored; the headline ``net_full`` was fixed before any run, the others are its ablations):
``net_base`` plain mean over STRING (combined score >= 400); ``net_conf`` + E45c; ``net_full`` + E47r.
Predictions for the evaluation proteins, top 500 per protein and aspect, in ``reports/cafa5/net/<variant>/``.
Needs ``data_cafa5/raw/string/v11.5/`` (``scripts/cafa5_string.sh``) and ``data_cafa5/processed/`` labels.
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging
from pathlib import Path

import numpy as np
import scipy.sparse as sp

log = logging.getLogger(__name__)
VARIANTS = ("net_base", "net_conf", "net_full")


def shrink_normalise(a: sp.csr_matrix, shrink: float = 0.0) -> sp.csr_matrix:
    """Row weights w / (sum of the row + shrink). ``shrink = 0``: the plain weighted mean; 1: E45c; empty rows stay empty."""
    deg = np.asarray(a.sum(axis=1)).ravel().astype(np.float64) + shrink
    inv = np.divide(1.0, deg, out=np.zeros_like(deg), where=deg > 0).astype(np.float32)
    return (sp.diags(inv) @ a).tocsr()


def one_hop(s: sp.csr_matrix, y: sp.csr_matrix, rows: np.ndarray) -> sp.csr_matrix:
    """Neighbour-label share for ``rows``: S[rows] @ Y. Self-loops are removed first (a protein's own labels never count)."""
    s = (s - sp.diags(s.diagonal())).tocsr()
    s.eliminate_zeros()
    return (s[rows] @ y).tocsr()


def profile_graph(exp: sp.csr_matrix, min_shared: int = 2, min_sim: float = 0.1, top_k: int = 30) -> sp.csr_matrix:
    """Shared-partner similarity graph of the experimental STRING network (E47r's ppi_profile on STRING alone)."""
    from gobp.graph.profile import profile_similarity

    binary = exp.copy()
    binary.data[:] = 1.0
    edges = profile_similarity(binary, min_shared, min_sim, top_k)  # src, dst, weight, undirected (src < dst)
    n = exp.shape[0]
    r, c, w = edges.src.to_numpy(np.int64), edges.dst.to_numpy(np.int64), edges.weight.to_numpy(np.float32)
    return sp.coo_matrix((np.r_[w, w], (np.r_[r, c], np.r_[c, r])), shape=(n, n)).tocsr()


def variant_scores(name: str, comb, exp, prof, y: sp.csr_matrix, rows: np.ndarray) -> np.ndarray:
    """(len(rows), V) dense scores of one variant for one aspect."""
    if name == "net_base":
        f = one_hop(shrink_normalise(comb, 0.0), y, rows)
    elif name == "net_conf":
        f = one_hop(shrink_normalise(comb, 1.0), y, rows)
    elif name == "net_full":
        f = (one_hop(shrink_normalise(comb, 1.0), y, rows) + one_hop(shrink_normalise(prof, 1.0), y, rows)) / 2
    else:
        raise ValueError(name)
    return np.asarray(f.todense(), dtype=np.float32)


def main(argv: list[str] | None = None) -> int:
    import pandas as pd

    from cafa5 import ASPECTS, EVAL, REPORTS
    from cafa5.data import PROCESSED
    from cafa5.evaluate import evaluate, write_predictions
    from cafa5.naive import eval_proteins
    from cafa5.ontology import GoGraph
    from cafa5.string_net import build_graphs, choose_taxa, protein_taxa

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--min-proteins", type=int, default=200)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    a = ap.parse_args(argv)
    proteins = pd.read_parquet(PROCESSED / "proteins.parquet")
    accs = proteins.accession.tolist()
    taxa, cover = choose_taxa(protein_taxa(), a.min_proteins)
    log.info("STRING for %d taxa (%.1f%% of the proteins)", len(taxa), 100 * cover)
    comb, exp, stats = build_graphs(accs, taxa)
    has_net = np.diff(comb.indptr) > 0
    row = {acc: i for i, acc in enumerate(accs)}
    targets = [p for p in eval_proteins() if p in row]
    rows = np.array([row[p] for p in targets])
    log.info(
        "edges %d; evaluation proteins with a STRING network: %d of %d", comb.nnz // 2, int(has_net[rows].sum()), len(rows)
    )
    prof = profile_graph(exp) if "net_full" in a.variants else None
    go = GoGraph(EVAL / "go-basic.obo")
    seeds, terms = [], []
    for asp in ASPECTS:
        seeds.append(sp.load_npz(PROCESSED / f"labels_{asp}.npz").tocsr())
        terms += pd.read_csv(PROCESSED / f"terms_{asp}.tsv", header=None)[0].tolist()
    for name in a.variants:
        out = REPORTS / "net" / name
        out.mkdir(parents=True, exist_ok=True)
        scores = np.hstack([variant_scores(name, comb, exp, prof, y, rows) for y in seeds])
        pred = out / "predictions.tsv"
        write_predictions(pred, targets, scores, terms, go)
        with open(REPORTS / "final_runs.log", "a") as f:
            f.write(f"{dt.datetime.now().isoformat(timespec='seconds')}\t{name}\tstring_taxa={len(taxa)}\n")
        table = evaluate(pred, out / "eval", threads=a.threads)
        table.to_csv(out / "cells.tsv", sep="\t", index=False)
        # a network can only help the proteins that have one: record how many
        (out / "coverage.txt").write_text(
            f"evaluation proteins with a STRING network: {int(has_net[rows].sum())} of {len(rows)}\n"
        )
        print(name)
        print(table.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
