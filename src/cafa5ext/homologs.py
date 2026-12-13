"""Network node of a protein that is not in the STRING network: its best homolog that is (DeepGraphGO's BLAST step).

DeepGraphGO predicts a protein outside its network from the node of the most similar network protein. The original
used PSI-BLAST; here MMseqs2 does the same job (its search is the project's homology tool):

    python -m cafa5ext.homologs [--variant all] [--threads 16]     # processed/homolog_map_<variant>.tsv (query <TAB> target)

Queries: the evaluation proteins with no edge in the network; targets: every protein that has edges. The hit with the
highest bit score wins, e-value 1e-3. Needs ``mmseqs`` on the PATH; without it the stage fails and DeepGraphGO falls
back to the protein's own InterPro vector (a warning in its log), never to a made-up neighbour.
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

from cafa5ext import PROCESSED, RAW5

log = logging.getLogger(__name__)


def read_fasta(path: Path) -> dict[str, str]:
    """accession -> sequence of a UniProt-style or Kaggle FASTA (``>sp|ACC|NAME`` or ``>ACC taxon``)."""
    out: dict[str, str] = {}
    acc, parts = None, []
    with open(path) as f:
        for line in f:
            if line.startswith(">"):
                if acc is not None:
                    out[acc] = "".join(parts)
                head = line[1:].split()[0]
                acc, parts = (head.split("|")[1] if head.count("|") >= 2 else head), []
            else:
                parts.append(line.strip())
    if acc is not None:
        out[acc] = "".join(parts)
    return out


def best_hits(m8: pd.DataFrame) -> dict[str, str]:
    """query -> target with the highest bit score (ties: the smaller target id)."""
    m8 = m8.sort_values(["query", "bits", "target"], ascending=[True, False, True])
    return dict(zip(m8["query"].drop_duplicates(), m8.drop_duplicates("query")["target"], strict=True))


def run(variant: str = "all", threads: int = 16) -> int:
    from cafa5.data import PROCESSED as P5
    from cafa5.naive import eval_proteins

    if shutil.which("mmseqs") is None:
        raise SystemExit("mmseqs is not on the PATH (conda install -c bioconda mmseqs2)")
    proteins = pd.read_parquet(P5 / "proteins.parquet")
    adj = sp.load_npz(PROCESSED / f"graph_{variant}.npz").tocsr()
    has_edge = np.asarray(adj.getnnz(axis=1)).ravel() > 0
    acc = proteins.accession.to_numpy()
    seqs: dict[str, str] = {}
    for f in ("train_sequences.fasta", "testsuperset.fasta"):
        seqs |= read_fasta(RAW5 / "kaggle" / f)
    ev = set(eval_proteins())
    queries = [a for a, e in zip(acc, has_edge, strict=True) if a in ev and not e and a in seqs]
    targets = [a for a, e in zip(acc, has_edge, strict=True) if e and a in seqs]
    log.info(
        "%d evaluation proteins without edges, %d network proteins to search", len(queries), len(targets)
    )
    with tempfile.TemporaryDirectory(dir=PROCESSED) as td:
        td = Path(td)
        for name, ids in (("query", queries), ("target", targets)):
            with open(td / f"{name}.fa", "w") as f:
                f.writelines(f">{a}\n{seqs[a]}\n" for a in ids)
        subprocess.run(
            ["mmseqs", "easy-search", str(td / "query.fa"), str(td / "target.fa"), str(td / "hits.m8"), str(td / "tmp"),
             "--threads", str(threads), "-e", "1e-3", "--format-output", "query,target,bits"],
            check=True,
        )  # fmt: skip
        hits = pd.read_csv(td / "hits.m8", sep="\t", header=None, names=["query", "target", "bits"])
    best = best_hits(hits)
    pd.Series(best).to_csv(PROCESSED / f"homolog_map_{variant}.tsv", sep="\t", header=False)
    log.info("homolog map: %d of %d queries have a hit", len(best), len(queries))
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", default="all")
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args(argv)
    return run(a.variant, a.threads)


if __name__ == "__main__":
    raise SystemExit(main())
