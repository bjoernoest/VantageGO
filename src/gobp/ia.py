"""M1.4 Information accretion: IA(t) = -log2 P(t | all is_a/part_of parents of t).

Estimated from training labels only (rule L5), pooled over species, plus per-species files (E26/E27).

    python -m gobp.ia
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from gobp import paths
from gobp.ontology import ROOT_BP, Ontology
from gobp.proteins import SPECIES
from gobp.proteins import load as load_proteins
from gobp.splits import SPLITS, split_dir

log = logging.getLogger(__name__)


def compute_ia(prop: sp.csr_matrix, onto: Ontology) -> np.ndarray:
    """IA per BP term (index order of ``onto.ids``); 0 for terms with no training support.

    ``prop`` is the propagated (proteins x terms) matrix with the root column empty. The implicit root
    parent is annotated for every protein that has at least one BP term.
    """
    csc = prop.tocsc()
    csc.sort_indices()
    any_bp = np.flatnonzero(prop.getnnz(axis=1) > 0)
    root = onto.index[ROOT_BP]
    ia = np.zeros(len(onto.ids))
    for t, term in enumerate(onto.ids):
        if t == root:
            continue
        num = csc.indices[csc.indptr[t] : csc.indptr[t + 1]]
        if len(num) == 0:
            continue
        den = None
        for p in onto.parents(term):
            j = onto.index[p]
            rows = any_bp if j == root else csc.indices[csc.indptr[j] : csc.indptr[j + 1]]
            den = rows if den is None else np.intersect1d(den, rows, assume_unique=True)
        if den is None:  # no parents inside BP (should not happen except the root)
            den = any_bp
        ia[t] = -np.log2(len(num) / max(len(den), 1))
    return ia


def write_ia(path: Path, ia: np.ndarray, onto: Ontology) -> None:
    pd.DataFrame({"term": onto.ids, "ia": ia}).to_csv(path, sep="\t", index=False, header=False)


def read_ia(path: Path) -> dict[str, float]:
    df = pd.read_csv(path, sep="\t", header=None, names=["term", "ia"])
    return dict(zip(df.term, df.ia, strict=True))


def build(split: str, onto: Ontology, proteins: pd.DataFrame) -> dict[str, float]:
    out = split_dir(split)
    prop = sp.load_npz(out / "train_labels.npz").tocsr()
    write_ia(out / f"IA_{split}.txt", compute_ia(prop, onto), onto)
    species = proteins.species.to_numpy()
    for s in SPECIES:
        sub = prop.multiply(sp.csr_matrix((species == s).astype(np.uint8)).T).tocsr()
        write_ia(out / f"IA_{split}_{s}.txt", compute_ia(sub, onto), onto)
    return read_ia(out / f"IA_{split}.txt")


def main() -> None:
    from scipy.stats import spearmanr

    logging.basicConfig(level=logging.INFO)
    onto, proteins = Ontology.load(), load_proteins()
    for split in SPLITS:
        ia = build(split, onto, proteins)
        log.info("%s: terms with IA>0: %d", split, sum(v > 0 for v in ia.values()))
        if split == "val":
            old = paths.ROOT.parent / "cafa_" / "cafa_" / "evaluation" / "IA.txt"
            if old.exists():
                o = read_ia(old)
                shared = [t for t in ia if t in o and ia[t] > 0 and o[t] > 0]
                rho = spearmanr([ia[t] for t in shared], [o[t] for t in shared]).statistic
                log.info("Spearman vs old CAFA5 IA on %d shared terms: %.3f", len(shared), rho)


if __name__ == "__main__":
    main()
