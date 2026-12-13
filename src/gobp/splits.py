"""M1.3 CAFA-style time splits (NK / LK / PK) over all species at once.

    python -m gobp.splits   # writes processed/splits/val/ and locked/splits/test/

``val``: labels at dev (2022-09-16), targets grow by T0 (2024-06-14).
``test``: labels at T0, targets grow by T1 (2026-07-08); written to ``data/locked/``.
"""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from gobp import paths
from gobp.annotations import config, filter_label_set, propagate, split_variant
from gobp.ontology import Ontology
from gobp.proteins import SPECIES
from gobp.proteins import load as load_proteins

log = logging.getLogger(__name__)

CATEGORIES = ("NK", "LK", "PK")
SPLITS = {"val": ("dev", "t0", paths.PROCESSED), "test": ("t0", "t1", paths.LOCKED)}


def split_dir(split: str, root: Path | None = None) -> Path:
    """Folder of a split; ``"val@<variant>"`` (E20 / E25) lives in ``splits_<variant>/val``."""
    base, _, variant = split.partition("@")
    return (root or SPLITS[base][2]) / ("splits" + (f"_{variant}" if variant else "")) / base


def classify(
    ann_s: pd.DataFrame, prop_s: sp.csr_matrix, prop_e: sp.csr_matrix, n: int
) -> dict[str, np.ndarray]:
    """Boolean masks (length n) for NK / LK / PK.

    ``ann_s`` is the label-set-filtered annotation table at the start release (all aspects).
    """
    has_p = np.zeros(n, dtype=bool)
    has_fc = np.zeros(n, dtype=bool)
    has_p[ann_s.idx[ann_s.aspect == "P"].to_numpy(dtype=int)] = True
    has_fc[ann_s.idx[ann_s.aspect.isin(["F", "C"])].to_numpy(dtype=int)] = True
    bp_s = prop_s.getnnz(axis=1) > 0
    has_p |= bp_s
    gained = np.asarray((prop_e - prop_e.multiply(prop_s)).getnnz(axis=1)) > 0
    bp_e = prop_e.getnnz(axis=1) > 0
    return {
        "NK": ~has_p & ~has_fc & bp_e,
        "LK": ~has_p & has_fc & bp_e,
        "PK": bp_s & gained,
    }


def _pairs(m: sp.csr_matrix, rows: np.ndarray, proteins: pd.DataFrame, terms: np.ndarray) -> pd.DataFrame:
    sub = m[rows].tocoo()
    return pd.DataFrame({"protein": proteins.accession.to_numpy()[rows[sub.row]], "term": terms[sub.col]})


def build_split(split: str, label_set: str | None = None, out_root: Path | None = None) -> dict:
    base, v_label_set, exclude_prefix = split_variant(split)
    start, end, default_root = SPLITS[base]
    label_set = label_set or v_label_set
    onto = Ontology.load()
    proteins = load_proteins()
    n = len(proteins)
    terms = np.array(onto.ids)
    mats, anns = {}, {}
    for name in (start, end):
        ann = filter_label_set(
            pd.read_parquet(paths.INTERIM / f"ann_{name}.parquet"), label_set, exclude_prefix
        )
        anns[name] = ann
        mats[name] = propagate(ann, onto, n)[1]
    prop_s, prop_e = mats[start], mats[end]
    masks = classify(anns[start], prop_s, prop_e, n)
    out = split_dir(split, out_root or default_root)
    out.mkdir(parents=True, exist_ok=True)
    sp.save_npz(out / "train_labels.npz", prop_s)
    hist = config().get("split_history", {}).get(base)
    hist_ann = paths.INTERIM / f"ann_{hist}.parquet" if hist else None
    # Phase 2 fix 1: the labels at the split's history snapshot, for temporal training (train.temporal)
    if hist_ann is not None and hist_ann.exists():
        ann_h = filter_label_set(pd.read_parquet(hist_ann), label_set, exclude_prefix)
        sp.save_npz(out / "history_labels.npz", propagate(ann_h, onto, n)[1])
    elif hist:
        log.warning("%s: no %s, so no history labels (train.temporal unavailable)", split, hist_ann.name)
    sizes: dict = {}
    species = proteins.species.to_numpy()
    new_e = (prop_e - prop_e.multiply(prop_s)).tocsr()
    new_e.eliminate_zeros()
    for s in (*SPECIES, "all"):
        in_s = np.ones(n, dtype=bool) if s == "all" else species == s
        for cat in (*CATEGORIES, "NKLK"):
            m = masks["NK"] | masks["LK"] if cat == "NKLK" else masks[cat]
            rows = np.flatnonzero(m & in_s)
            pd.DataFrame({"protein": proteins.accession.to_numpy()[rows]}).to_csv(
                out / f"targets_{s}_{cat}.tsv", sep="\t", index=False, header=False
            )
            gt = _pairs(new_e if cat == "PK" else prop_e, rows, proteins, terms)
            gt.to_csv(out / f"gt_{s}_{cat}.tsv", sep="\t", index=False, header=False)
            sizes[f"{s}/{cat}"] = {"targets": len(rows), "gt_pairs": len(gt)}
            if cat == "PK":
                _pairs(prop_s, rows, proteins, terms).to_csv(
                    out / f"known_{s}_PK.tsv", sep="\t", index=False, header=False
                )
    meta = {
        "split": split,
        "start": start,
        "end": end,
        "history": hist,
        "label_set": label_set,
        "sizes": sizes,
    }
    (out / "sizes.json").write_text(json.dumps(meta, indent=1))
    log.info("%s: wrote split to %s", split, out)
    return meta


def export_test_sizes() -> Path:
    """Public, sizes-only summary of the locked test split (number of targets per species x category).

    Publication generators read this file instead of ``data/locked`` (rule L7); it holds no ground truth.
    """
    sizes = json.loads((split_dir("test") / "sizes.json").read_text())["sizes"]
    pub = {k: v["targets"] for k, v in sizes.items()}
    out = paths.REPORTS / "test_split_sizes.json"
    out.write_text(json.dumps({"split": "test", "targets": pub}, indent=1))
    return out


def build_variant(variant: str) -> dict:
    """Validation split of a variant: labels, targets, GT, IA, term scalars and non-circular GT."""
    from gobp import ia as ia_mod
    from gobp import noncircular
    from gobp.features import term as term_mod
    from gobp.proteins import load as load_proteins

    split = f"val@{variant}"
    meta = build_split(split)
    onto = Ontology.load()
    ia_mod.build(split, onto, load_proteins())
    np.save(split_dir(split) / "term_scalars.npy", term_mod.term_scalars(onto, split))
    noncircular.build_split_nc(split)
    return meta


def main(argv: list[str] | None = None) -> None:
    import argparse

    logging.basicConfig(level=logging.INFO)
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--variant", nargs="+", help="build these validation variants (E20 / E25) instead of val and test"
    )
    a = ap.parse_args(argv)
    if a.variant:
        for v in a.variant:
            build_variant(v)
        return
    for split in SPLITS:
        build_split(split)
    export_test_sizes()


if __name__ == "__main__":
    main()
