"""CAFA5 training data (K1.1): proteins, taxonomy, propagated sparse label matrices per aspect.

Reads the Kaggle files (``cafa-5-protein-function-prediction``; names from a third-party mirror, see
cafa5_plan.md): ``train_terms.tsv`` (EntryID, term, aspect), ``train_taxonomy.tsv`` (EntryID, taxonomyID),
``train_sequences.fasta``, ``testsuperset.fasta``, ``testsuperset-taxon-list.tsv``. Nothing here downloads;
the Kaggle files need the owner's account.

    python -m cafa5.data --kaggle data_cafa5/raw/kaggle --obo data_cafa5/raw/eval/full_evaluation/go-basic.obo
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from cafa5 import ASPECTS, DATA
from cafa5.ontology import CAFA5_RELS, GoGraph

log = logging.getLogger(__name__)
PROCESSED = DATA / "processed"


def read_fasta_ids(path: Path) -> list[str]:
    """Accessions of a UniProt-style FASTA (``>sp|P12345|NAME_HUMAN`` or ``>P12345``), in file order."""
    out = []
    with open(path) as f:
        for line in f:
            if line.startswith(">"):
                head = line[1:].split()[0]
                out.append(head.split("|")[1] if head.count("|") >= 2 else head)
    return out


def read_terms(path: Path) -> pd.DataFrame:
    """Annotations (EntryID, term, aspect) of Kaggle ``train_terms.tsv``; the header may be missing."""
    df = pd.read_csv(path, sep="\t")
    if "EntryID" not in df.columns:
        df = pd.read_csv(path, sep="\t", header=None, names=["EntryID", "term", "aspect"])
    return df[["EntryID", "term", "aspect"]].drop_duplicates()


def build_proteins(
    train_ids: list[str], target_ids: list[str], taxonomy: pd.DataFrame | None = None
) -> pd.DataFrame:
    """One row per protein: accession, taxon (0 = unknown), is_train, is_target (a protein can be both)."""
    allp = sorted(set(train_ids) | set(target_ids))
    df = pd.DataFrame({"accession": allp})
    df["is_train"] = df.accession.isin(set(train_ids))
    df["is_target"] = df.accession.isin(set(target_ids))
    tax = {} if taxonomy is None else dict(zip(taxonomy.iloc[:, 0], taxonomy.iloc[:, 1], strict=True))
    df["taxon"] = df.accession.map(tax).fillna(0).astype(np.int64)
    return df


def label_matrices(
    terms: pd.DataFrame, proteins: pd.DataFrame, go: GoGraph, propagate: bool = True
) -> dict[str, tuple[sp.csr_matrix, list[str]]]:
    """Per aspect: (proteins x aspect-terms) binary matrix, propagated over ``go.rels``, and its term ids.

    Rows follow ``proteins`` order. Terms that are not current in ``go`` (obsolete) are dropped after
    alt_id mapping."""
    prow = {a: i for i, a in enumerate(proteins.accession)}
    t = terms.copy()
    t["term"] = t.term.map(go.primary)
    t = t.dropna(subset=["term"])
    t = t[t.EntryID.isin(prow)]
    rows = t.EntryID.map(prow).to_numpy()
    cols = t.term.map(go.index).to_numpy()
    n, v = len(proteins), len(go.ids)
    y = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n, v))
    y.data[:] = 1.0
    if propagate:
        y = go.propagate(y)
    out = {}
    for asp in ASPECTS:
        idx = np.flatnonzero(go.aspect == asp)
        out[asp] = (y[:, idx].tocsr(), [go.ids[i] for i in idx])
    return out


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kaggle", type=Path, required=True)
    ap.add_argument("--obo", type=Path, required=True)
    ap.add_argument("--rels", nargs="+", default=list(CAFA5_RELS))
    a = ap.parse_args(argv)
    go = GoGraph(a.obo, tuple(a.rels))
    terms = read_terms(a.kaggle / "train_terms.tsv")
    train_ids = read_fasta_ids(a.kaggle / "train_sequences.fasta")
    target_ids = read_fasta_ids(a.kaggle / "testsuperset.fasta")
    tax = pd.read_csv(a.kaggle / "train_taxonomy.tsv", sep="\t", header=None, skiprows=1)
    proteins = build_proteins(train_ids, target_ids, tax)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    proteins.to_parquet(PROCESSED / "proteins.parquet", index=False)
    for asp, (y, ids) in label_matrices(terms, proteins, go).items():
        sp.save_npz(PROCESSED / f"labels_{asp}.npz", y)
        pd.Series(ids).to_csv(PROCESSED / f"terms_{asp}.tsv", index=False, header=False)
        log.info(
            "%s: %d terms, %d annotated proteins, %d annotations",
            asp,
            y.shape[1],
            int((y.sum(1) > 0).sum()),
            y.nnz,
        )
    log.info(
        "proteins: %d (train %d, target %d)", len(proteins), proteins.is_train.sum(), proteins.is_target.sum()
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
