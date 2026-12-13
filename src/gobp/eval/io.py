"""Readers for split files (targets, ground truth, known terms) and prediction files."""

from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from gobp.ontology import Ontology


def read_targets(path: Path) -> list[str]:
    if path.stat().st_size == 0:
        return []
    return pd.read_csv(path, sep="\t", header=None, dtype=str)[0].tolist()


def pairs_to_matrix(path: Path, targets: list[str], onto: Ontology) -> sp.csr_matrix:
    """(len(targets) x n_terms) boolean matrix from a ``protein<TAB>term`` file; unknown ids are skipped."""
    shape = (len(targets), len(onto.ids))
    if path.stat().st_size == 0:
        return sp.csr_matrix(shape, dtype=np.uint8)
    df = pd.read_csv(path, sep="\t", header=None, names=["protein", "term"], dtype=str)
    row = {a: i for i, a in enumerate(targets)}
    r = df.protein.map(row)
    c = df.term.map(onto.index)
    ok = r.notna() & c.notna()
    m = sp.csr_matrix(
        (np.ones(int(ok.sum()), dtype=np.uint8), (r[ok].astype(int), c[ok].astype(int))), shape=shape
    )
    m.data[:] = 1
    return m


def read_predictions(path: Path, targets: list[str], onto: Ontology) -> sp.csr_matrix:
    """Prediction file -> (targets x n_terms) float32 CSR; duplicate pairs keep the max."""
    shape = (len(targets), len(onto.ids))
    df = pd.read_csv(path, sep="\t", header=None, names=["protein", "term", "score"], dtype={"score": float})
    row = {a: i for i, a in enumerate(targets)}
    df["r"] = df.protein.map(row)
    df["c"] = df.term.map(onto.index)
    df = df.dropna(subset=["r", "c"])
    df = df.groupby(["r", "c"], as_index=False).score.max()
    return sp.csr_matrix((df.score.to_numpy(np.float32), (df.r.astype(int), df.c.astype(int))), shape=shape)
