"""Homology-grouped folds of the CAFA5 training proteins and the sample the stacker is trained on.

    python -m cafa5stack.folds [--k 5] [--min-seq-id 0.3] [--sample 40000] [--threads 16]     # data_cafa5stack/folds.tsv

Out-of-fold scores are only honest when a protein's close relatives are not in the training part of its own fold, so the proteins are
clustered with MMseqs2 (``easy-cluster``, sequence identity ``--min-seq-id``, coverage 0.8) and whole clusters are assigned to folds
(largest first, always to the smallest fold). ``folds.tsv``: accession, fold (0..k-1), in_sample (the stacker is trained on the
sampled proteins only: every component still trains on the whole of the other folds, but predicts only the sample).
"""

from __future__ import annotations

import argparse
import gzip
import logging
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from cafa5stack import DATA

log = logging.getLogger(__name__)
FOLDS = DATA / "folds.tsv"
FOLDS_GZ = DATA / "folds.tsv.gz"  # the copy in git (folds.tsv itself is over the size limit); load_ctx reads it when folds.tsv is missing


def assign_folds(clusters: pd.DataFrame, k: int = 5, seed: int = 0) -> pd.Series:
    """accession -> fold. ``clusters``: columns ``rep`` and ``member`` (MMseqs2 cluster table); a cluster is never split."""
    sizes = clusters.groupby("rep").size()
    rng = np.random.default_rng(seed)
    reps = sizes.index.to_numpy()
    order = np.lexsort((rng.random(len(reps)), -sizes.to_numpy()))  # largest first, ties in random order
    load = np.zeros(k, dtype=np.int64)
    fold_of_rep = {}
    for i in order:
        f = int(np.argmin(load))
        fold_of_rep[reps[i]] = f
        load[f] += int(sizes.iloc[i])
    return clusters.set_index("member").rep.map(fold_of_rep).astype(int)


def choose_sample(folds: pd.Series, eligible: pd.Series, n: int, seed: int = 0) -> pd.Series:
    """Bool series: ``n`` proteins, the same number from every fold, among the eligible (annotated) ones."""
    rng = np.random.default_rng(seed)
    k = int(folds.max()) + 1
    out = pd.Series(False, index=folds.index)
    for f in range(k):
        pool = folds.index[(folds == f) & eligible.reindex(folds.index, fill_value=False)].to_numpy()
        take = rng.permutation(pool)[: n // k]
        out.loc[take] = True
    return out


def cluster(fasta_path: Path, min_seq_id: float, threads: int) -> pd.DataFrame:
    if shutil.which("mmseqs") is None:
        raise SystemExit("mmseqs is not on the PATH (conda install -c bioconda mmseqs2)")
    DATA.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DATA) as td:
        td = Path(td)
        subprocess.run(
            [
                "mmseqs", "easy-cluster", str(fasta_path), str(td / "clu"), str(td / "tmp"),
                "--min-seq-id", str(min_seq_id), "-c", "0.8", "--threads", str(threads), "-v", "1",
            ],
            check=True,
        )  # fmt: skip
        return pd.read_csv(td / "clu_cluster.tsv", sep="\t", header=None, names=["rep", "member"], dtype=str)


def train_fasta(out: Path) -> int:
    """The training sequences of the Kaggle file, ids reduced to the accession (``cafa5ext.homologs.read_fasta``)."""
    from cafa5 import RAW
    from cafa5ext.homologs import read_fasta

    seqs = read_fasta(RAW / "kaggle" / "train_sequences.fasta")
    with open(out, "w") as f:
        f.writelines(f">{a}\n{s}\n" for a, s in seqs.items())
    return len(seqs)


def main(argv: list[str] | None = None) -> int:
    from cafa5.data import PROCESSED

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--min-seq-id", type=float, default=0.3)
    ap.add_argument("--sample", type=int, default=40000)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    import scipy.sparse as sp

    proteins = pd.read_parquet(PROCESSED / "proteins.parquet")
    train = proteins[proteins.is_train]
    DATA.mkdir(parents=True, exist_ok=True)
    fa = DATA / "train.fasta"
    log.info("%d training sequences written", train_fasta(fa))
    clusters = cluster(fa, a.min_seq_id, a.threads)
    fold = assign_folds(clusters, a.k, a.seed)
    log.info("%d clusters, fold sizes %s", clusters.rep.nunique(), fold.value_counts().sort_index().tolist())
    annotated = np.zeros(len(proteins), dtype=bool)
    for asp in ("BPO", "MFO", "CCO"):
        annotated |= sp.load_npz(PROCESSED / f"labels_{asp}.npz").tocsr().getnnz(axis=1) > 0
    ann = pd.Series(annotated, index=proteins.accession)
    fold = fold[fold.index.isin(train.accession)]
    sample = choose_sample(fold, ann & ann.index.isin(fold.index), a.sample, a.seed)
    out = pd.DataFrame(
        {"accession": fold.index, "fold": fold.to_numpy(), "in_sample": sample.reindex(fold.index).to_numpy()}
    )
    out.to_csv(FOLDS, sep="\t", index=False)
    FOLDS_GZ.write_bytes(gzip.compress(FOLDS.read_bytes(), compresslevel=9, mtime=0))  # mtime 0: same folds, same file
    log.info("%s: %d proteins, %d in the sample", FOLDS, len(out), int(out.in_sample.sum()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
