"""Sequence-similarity and ortholog relations for the heterogeneous graph, from one all-against-all MMseqs2 search.

Everything comes from the CAFA5 sequences themselves (train_sequences.fasta + testsuperset.fasta), so there is no date to check.

* ``search``: MMseqs2 ``easy-search`` of every protein against every protein (e-value <= 1e-3, at most ``max_seqs`` hits per
  query), self hits dropped, kept as ``data_cafa5het/homology_hits.npz`` (query, target, fraction identical, bit score);
* ``homology_graph``: each protein's ``k`` best hits by bit score, weight = fraction identical, kept when either end chose it;
* ``ortholog_graph``: reciprocal best hits between species (A's best hit in B's genome is B and the other way round), the classic
  pairwise ortholog call, weight = fraction identical. Proteins without a known taxon take no part.

Both become protein relations of ``cafa5het`` (own weights, own neighbour-label term per aspect), next to STRING:

    python -m cafa5het.homology search [--threads 32]        # CPU, hours; needs mmseqs on the PATH
    python -m cafa5het.run --homology 20 --orthologs ...      # the relations (variants het_homology, het_all)
"""

from __future__ import annotations

import argparse
import logging
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from cafa5het import ROOT

log = logging.getLogger(__name__)
DATA = ROOT / "data_cafa5het"
HITS = DATA / "homology_hits.npz"


def write_fasta(path: Path, accs: list[str], seqs: dict[str, str]) -> int:
    n = 0
    with open(path, "w") as f:
        for a in accs:
            if a in seqs:
                f.write(f">{a}\n{seqs[a]}\n")
                n += 1
    return n


def parse_hits(m8: Path, accs: list[str], chunk: int = 5_000_000) -> dict[str, np.ndarray]:
    """query / target protein indices, fraction identical and bit score of an MMseqs2 m8 (query, target, fident, bits); no self hits."""
    idx = {a: i for i, a in enumerate(accs)}
    parts = {"q": [], "t": [], "fident": [], "bits": []}
    for df in pd.read_csv(m8, sep="\t", header=None, names=["q", "t", "fident", "bits"], chunksize=chunk):
        q, t = df.q.map(idx), df.t.map(idx)
        ok = (q.notna() & t.notna() & (df.q != df.t)).to_numpy()
        parts["q"].append(q.to_numpy()[ok].astype(np.int32))
        parts["t"].append(t.to_numpy()[ok].astype(np.int32))
        parts["fident"].append(df.fident.to_numpy()[ok].astype(np.float32))
        parts["bits"].append(df.bits.to_numpy()[ok].astype(np.float32))
    return {k: (np.concatenate(v) if v else np.zeros(0, np.float32 if k in ("fident", "bits") else np.int32)) for k, v in parts.items()}


def search(threads: int = 32, max_seqs: int = 200, sensitivity: float = 5.7) -> Path:
    from cafa5.data import PROCESSED
    from cafa5ext.homologs import read_fasta
    from cafa5 import RAW

    if shutil.which("mmseqs") is None:
        raise SystemExit("mmseqs is not on the PATH (conda install -c bioconda mmseqs2)")
    accs = pd.read_parquet(PROCESSED / "proteins.parquet").accession.tolist()
    seqs: dict[str, str] = {}
    for f in ("train_sequences.fasta", "testsuperset.fasta"):
        seqs |= read_fasta(RAW / "kaggle" / f)
    DATA.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DATA) as td:
        td = Path(td)
        n = write_fasta(td / "all.fa", accs, seqs)
        log.info("all-against-all MMseqs2 search of %d proteins (%d threads)", n, threads)
        subprocess.run(
            ["mmseqs", "easy-search", str(td / "all.fa"), str(td / "all.fa"), str(td / "hits.m8"), str(td / "tmp"),
             "--threads", str(threads), "-e", "1e-3", "--max-seqs", str(max_seqs), "-s", str(sensitivity),
             "--format-output", "query,target,fident,bits"],
            check=True,
        )  # fmt: skip
        hits = parse_hits(td / "hits.m8", accs)
    np.savez_compressed(HITS, n=len(accs), **hits)
    log.info("%d hits between different proteins -> %s", len(hits["q"]), HITS)
    return HITS


def load_hits(n_proteins: int) -> dict[str, np.ndarray]:
    if not HITS.exists():
        raise SystemExit(f"{HITS} missing: run `python -m cafa5het.homology search` (submit_cafa5het.sh does it for the variants)")
    z = np.load(HITS)
    if int(z["n"]) != n_proteins:
        raise SystemExit(f"{HITS} was built for {int(z['n'])} proteins, proteins.parquet has {n_proteins}: search again")
    return {k: z[k] for k in ("q", "t", "fident", "bits")}


def _best_first(q: np.ndarray, key: np.ndarray, tiebreak: np.ndarray) -> np.ndarray:
    """Order of the hits: by query, then by ``key`` descending, then ``tiebreak`` ascending."""
    return np.lexsort((tiebreak, -key, q))


def homology_graph(hits: dict, n: int, k: int) -> sp.csr_matrix:
    """Each protein's ``k`` best hits by bit score (weight = fraction identical), kept when either end chose it; symmetric."""
    q, t, w, b = hits["q"], hits["t"], hits["fident"], hits["bits"]
    if not len(q):
        return sp.csr_matrix((n, n), dtype=np.float32)
    order = _best_first(q, b, t)
    qs = q[order]
    first = np.r_[0, np.flatnonzero(np.diff(qs)) + 1]
    rank = np.arange(len(qs)) - np.repeat(first, np.diff(np.r_[first, len(qs)]))
    keep = order[rank < k]
    m = sp.csr_matrix((w[keep].astype(np.float32), (q[keep], t[keep])), shape=(n, n))
    m.sum_duplicates()
    m = m.maximum(m.T).tocsr()
    m.eliminate_zeros()
    return m


def ortholog_graph(hits: dict, taxon: np.ndarray, n: int) -> sp.csr_matrix:
    """Reciprocal best hits between species: q's best hit in t's species is t and t's best hit in q's species is q."""
    q, t, w, b = hits["q"], hits["t"], hits["fident"], hits["bits"]
    tq, tt = taxon[q], taxon[t]
    sel = (tq > 0) & (tt > 0) & (tq != tt)
    q, t, w, b, tt = q[sel], t[sel], w[sel], b[sel], tt[sel]
    if not len(q):
        return sp.csr_matrix((n, n), dtype=np.float32)
    # best hit of each (query, target species): sort by query, species, bits desc, target asc
    order = np.lexsort((t, -b, tt, q))
    qs, ts = q[order], tt[order]
    new = np.r_[True, (np.diff(qs) != 0) | (np.diff(ts) != 0)]
    best = order[new]
    key = q[best].astype(np.int64) * n + t[best]
    rev = t[best].astype(np.int64) * n + q[best]
    keep = best[np.isin(rev, key)]  # the reverse pair is a best hit as well
    m = sp.csr_matrix((w[keep].astype(np.float32), (q[keep], t[keep])), shape=(n, n))
    m.sum_duplicates()
    m = m.maximum(m.T).tocsr()
    m.eliminate_zeros()
    return m


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    s = sub.add_parser("search")
    s.add_argument("--threads", type=int, default=32)
    s.add_argument("--max-seqs", type=int, default=200)
    s.add_argument("--sensitivity", type=float, default=5.7)
    a = ap.parse_args(argv)
    search(a.threads, a.max_seqs, a.sensitivity)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
