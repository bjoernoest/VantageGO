"""Ortholog edges between the CAFA5 proteins: reciprocal best hits across species (MMseqs2, sequence only).

    python -m cafa5ctrl.orthologs [--threads 16]       # data_cafa5ctrl/orthologs.npz + reports/cafa5ctrl/hetero/orthologs.json

One all-against-all MMseqs2 search over every protein of ``proteins.parquet`` (training and target superset; the sequences of
the Kaggle FASTA files). An ortholog pair is a reciprocal best hit between two species, the definition of the thesis track
(``gobp.graph.homology.hit_relations``): e-value <= 1e-5, query and target coverage >= 0.5, and each protein is the other's
best hit (bit score) in the other's species. Species = the protein's taxon in ``proteins.parquet``; proteins with taxon 0
(unknown) get no ortholog. The weight is the sequence identity. Only sequences enter, so the edges carry no annotation.

The search keeps at most ``--max-seqs`` hits per query: a protein whose true best hit in some species is not among them can
miss that ortholog (as in the thesis track).
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from cafa5ctrl import DATA, REPORTS

log = logging.getLogger(__name__)
ORTHOLOGS = DATA / "orthologs.npz"
STATS = REPORTS / "hetero" / "orthologs.json"
FORMAT = "query,target,fident,evalue,bits,qcov,tcov"
E_VALUE, COVERAGE = 1e-5, 0.5


def ortholog_pairs(hits: pd.DataFrame, species_of: dict[str, int]) -> pd.DataFrame:
    """Reciprocal best hits between species (columns a, b, weight; each pair in the direction found first)."""
    from gobp.graph.homology import hit_relations

    h = hits[(hits.evalue <= E_VALUE) & (hits.qcov >= COVERAGE) & (hits.tcov >= COVERAGE)]
    return hit_relations(h, {a: str(t) for a, t in species_of.items() if t > 0})["ortholog"]


def to_matrix(pairs: pd.DataFrame, accessions: list[str]) -> sp.csr_matrix:
    """Symmetric (n x n) float32 matrix; a pair found in both directions keeps the larger identity."""
    row = {a: i for i, a in enumerate(accessions)}
    d = pd.DataFrame({"a": pairs.a.map(row), "b": pairs.b.map(row), "w": pairs.weight.astype(np.float32)}).dropna()
    d = d[d.a != d.b]
    lo, hi = np.minimum(d.a, d.b).astype(np.int64), np.maximum(d.a, d.b).astype(np.int64)
    e = pd.DataFrame({"lo": lo, "hi": hi, "w": d.w}).groupby(["lo", "hi"], as_index=False).w.max()
    n = len(accessions)
    lo, hi, w = e.lo.to_numpy(), e.hi.to_numpy(), e.w.to_numpy(np.float32)
    return sp.coo_matrix((np.r_[w, w], (np.r_[lo, hi], np.r_[hi, lo])), shape=(n, n)).tocsr()


def search(fasta: Path, out_m8: Path, tmp: Path, threads: int, sensitivity: float, max_seqs: int) -> None:
    cmd = ["mmseqs", "easy-search", str(fasta), str(fasta), str(out_m8), str(tmp), "--format-output", FORMAT,
           "-e", str(E_VALUE), "-c", str(COVERAGE), "--cov-mode", "0", "-s", str(sensitivity), "--max-seqs", str(max_seqs),
           "--threads", str(threads)]  # fmt: skip
    log.info("running: %s", " ".join(cmd))
    subprocess.run(cmd, check=True)


def run(threads: int = 16, sensitivity: float = 5.7, max_seqs: int = 300) -> dict:
    from cafa5 import RAW
    from cafa5.data import PROCESSED
    from cafa5.naive import eval_proteins
    from cafa5ext.homologs import read_fasta

    if shutil.which("mmseqs") is None:
        raise SystemExit("mmseqs is not on the PATH (conda install -c bioconda mmseqs2)")
    proteins = pd.read_parquet(PROCESSED / "proteins.parquet")
    accs = proteins.accession.tolist()
    seqs: dict[str, str] = {}
    for f in ("train_sequences.fasta", "testsuperset.fasta"):
        seqs |= read_fasta(RAW / "kaggle" / f)
    missing = [a for a in accs if a not in seqs]
    if missing:
        log.warning("%d proteins have no sequence and get no ortholog (e.g. %s)", len(missing), missing[:3])
    DATA.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DATA) as td:
        td = Path(td)
        fasta = td / "all.fasta"
        with open(fasta, "w") as f:
            f.writelines(f">{a}\n{seqs[a]}\n" for a in accs if a in seqs)
        search(fasta, td / "hits.m8", td / "tmp", threads, sensitivity, max_seqs)
        species_of = dict(zip(proteins.accession, proteins.taxon.astype(int), strict=True))
        parts = []
        for chunk in pd.read_csv(td / "hits.m8", sep="\t", header=None, names=FORMAT.split(","), chunksize=5_000_000):
            chunk = chunk[chunk["query"] != chunk["target"]]
            sq, st = chunk["query"].map(species_of), chunk["target"].map(species_of)
            parts.append(chunk[(sq > 0) & (st > 0) & (sq != st)])  # cross-species only: what the RBH needs
        hits = pd.concat(parts, ignore_index=True)
    log.info("%d cross-species hits", len(hits))
    m = to_matrix(ortholog_pairs(hits, species_of), accs)
    deg = np.asarray(m.getnnz(axis=1)).ravel()
    ev = proteins.accession.isin(set(eval_proteins())).to_numpy()
    stats = {"edges": int(m.nnz // 2), "proteins_with_ortholog": int((deg > 0).sum()), "proteins": len(accs),
             "evaluation_proteins": int(ev.sum()), "evaluation_with_ortholog": int((deg[ev] > 0).sum()),
             "mean_degree_with_ortholog": float(deg[deg > 0].mean()) if (deg > 0).any() else 0.0,
             "e_value": E_VALUE, "coverage": COVERAGE, "sensitivity": sensitivity, "max_seqs": max_seqs,
             "proteins_without_sequence": len(missing)}  # fmt: skip
    sp.save_npz(ORTHOLOGS, m)
    STATS.parent.mkdir(parents=True, exist_ok=True)
    STATS.write_text(json.dumps(stats, indent=1) + "\n")
    log.info("orthologs: %s", stats)
    return stats


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--sensitivity", type=float, default=5.7)
    ap.add_argument("--max-seqs", type=int, default=300)
    a = ap.parse_args(argv)
    run(a.threads, a.sensitivity, a.max_seqs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
