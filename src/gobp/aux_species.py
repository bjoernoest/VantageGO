"""Training-only organisms (CAFA-lessons plan WP6): S. pombe, E. coli K-12 (mouse, rat, fly are core now).

They add labelled proteins and graph nodes to a run (``data.aux_species``) but are never targets and never
enter IA or any metric; the evaluated (core) species are untouched and every core
array stays as it is (aux proteins are appended after the core ones, see ``gobp.proteins``).

    python -m gobp.aux_species            # proteins and labels for the two split starts, statistics
    python -m gobp.aux_species --labels   # only the labels (after the raw files are downloaded: --only aux)

Labels (rule L11): the nearest archive release to the split's start snapshot S is used
(``aux_label_snapshots`` in ``data.yaml``) and GAF rows whose date (column 14) is later than S are dropped on
top; rows without a date are dropped as well. Same evidence filter as the core parser (experimental codes, no
NOT, label set applied later); identifiers that are not UniProt accessions (MGI, PomBase) are mapped through
the proteome's UniProt ID-mapping file, and an identifier that maps to several proteome entries labels all of
them. Unmapped identifiers are counted, not hidden."""

import argparse
import gzip
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from gobp import paths
from gobp.annotations import (
    EXP_CODES_ALL,
    AccessionMapper,
    config,
    filter_label_set,
    propagate,
    read_sec_ac,
    split_variant,
)
from gobp.ontology import ROOT_BP, Ontology
from gobp.proteins import AUX_SPECIES, SPECIES, load_aux, load_extended, species_config
from gobp.splits import SPLITS

log = logging.getLogger(__name__)
GAF_COLS = {
    0: "db", 1: "accession", 3: "qualifier", 4: "go", 5: "reference", 6: "evidence", 7: "with_from",
    8: "aspect", 12: "taxon", 13: "date", 14: "assigned_by",
}  # fmt: skip
ALT_TAXA = {
    "pombe": (4896,),
    "ecoli": (511145,),
}  # GAFs that use the species / strain taxon next to the proteome's
START = {"val": "dev", "test": "t0"}  # base split -> snapshot whose labels train it
ANN_STATS = paths.INTERIM / "aux_annotation_stats.json"


def ann_path(snapshot: str) -> Path:
    return paths.INTERIM / f"aux_ann_{snapshot}.parquet"


def label_file(species: str, snapshot: str) -> Path:
    """Raw GAF of one training-only organism at the split start ``snapshot`` (dev or t0)."""
    spec = config()["aux_label_snapshots"][species]
    rel = spec[snapshot]
    if spec["kind"] == "goa":
        return paths.RAW / "goa" / str(rel) / f"goa_{species}.gaf.{rel}.gz"
    return paths.RAW / "goarc" / str(rel) / spec["file"]


def taxa_of(species: str) -> set[int]:
    return {int(species_config()[species]["taxon"]), *ALT_TAXA.get(species, ())}


def cutoff_of(snapshot: str) -> str:
    """Rule L11 cut date (YYYYMMDD, as in GAF column 14) of a split start snapshot."""
    return str(config()["snapshots"][snapshot]["date"]).replace("-", "")


# ------------------------------------------------------------------------------------------------ parsing


def parse_gaf(path: Path | gzip.GzipFile, taxa: set[int], cutoff: str) -> pd.DataFrame:
    """Experimental, non-NOT rows of the right taxon dated on or before ``cutoff`` (YYYYMMDD); all aspects."""
    cols = list(GAF_COLS)
    df = pd.read_csv(
        path, sep="\t", comment="!", header=None, usecols=cols, dtype=str, keep_default_na=False, quoting=3,
        compression="gzip" if str(path).endswith(".gz") else None,
    )  # fmt: skip
    df.columns = list(GAF_COLS.values())
    n_raw = len(df)
    df = df[df.evidence.isin(EXP_CODES_ALL)]
    df = df[~df.qualifier.str.contains("NOT")]
    pat = "|".join(f"taxon:{t}" for t in sorted(taxa))
    df = df[df.taxon.str.contains(f"(?:^|\\|)(?:{pat})(?:$|\\|)", regex=True)]
    n_exp = len(df)
    df = df[
        (df.date.str.len() == 8) & (df.date <= cutoff)
    ]  # L11; a missing date cannot be shown to precede S
    df = df.drop(columns=["taxon"]).reset_index(drop=True)
    df.attrs.update(n_raw=n_raw, n_exp=n_exp, n_after_cut=len(df))
    return df


def read_idmapping(path: Path, id_types: list[str]) -> dict[str, list[str]]:
    """ID (e.g. ``MGI:1913300``, ``SPAC1002.01``) -> UniProt accessions of the proteome."""
    df = pd.read_csv(path, sep="\t", header=None, names=["acc", "type", "id"], dtype=str, compression="gzip")
    df = df[df.type.isin(id_types)]
    out: dict[str, list[str]] = {}
    for acc, i in zip(df.acc, df.id, strict=True):
        out.setdefault(i, []).append(acc)
    return out


def map_rows(
    df: pd.DataFrame, idmap: dict[str, list[str]], mapper: AccessionMapper, species: str
) -> tuple[pd.DataFrame, dict]:
    """Rows keyed by proteome accession: UniProtKB rows via sec_ac, the others through ``idmap``."""
    rows, unmapped = [], set()
    for i, (db, key) in enumerate(zip(df.db.to_numpy(), df.accession.to_numpy(), strict=True)):
        cand = [key] if db == "UniProtKB" else (idmap.get(key) or idmap.get(f"{db}:{key}") or [])
        accs = [a for a in (mapper.map_one(c)[0] for c in cand) if a]
        if not accs:
            unmapped.add((db, key))
            continue
        rows.extend((i, a) for a in dict.fromkeys(accs))
    stats = {
        "rows_before_mapping": len(df),
        "ids_total": int(df[["db", "accession"]].drop_duplicates().shape[0]),
        "ids_unmapped": len(unmapped),
    }
    if not rows:
        return df.iloc[0:0].assign(species=species), stats | {"rows_after_mapping": 0}
    pos, acc = zip(*rows, strict=True)
    out = df.iloc[list(pos)].copy()
    out["accession"] = list(acc)
    out["species"] = species
    return out.reset_index(drop=True), stats | {"rows_after_mapping": len(out)}


def with_terms(ann: pd.DataFrame, onto: Ontology) -> pd.DataFrame:
    """BP rows carry ``term`` (alt ids -> primaries, obsolete / non-BP -> None), like the core tables."""
    is_bp = ann.aspect == "P"
    prim = ann.go.map(onto.alt_to_primary).fillna(ann.go)
    ok = prim.isin(onto.index)
    return ann.assign(term=np.where(is_bp & ok, prim, None))


def build_annotations(snapshot: str, onto: Ontology | None = None) -> tuple[pd.DataFrame, dict]:
    """Experimental annotations of all training-only organisms at one split start, in extended-index space."""
    onto = onto or Ontology.load()
    proteins = load_aux()
    mapper = AccessionMapper(set(proteins.accession), read_sec_ac())
    acc2idx = dict(zip(proteins.accession, proteins.idx, strict=True))
    cutoff, frames, stats = cutoff_of(snapshot), [], {}
    for sp_name in AUX_SPECIES:
        spec = config()["aux_label_snapshots"][sp_name]
        c = species_config()[sp_name]
        df = parse_gaf(label_file(sp_name, snapshot), taxa_of(sp_name), cutoff)
        idmap = {}
        if "id_types" in spec:
            idmap = read_idmapping(
                paths.RAW / "proteome" / "current" / f"{c['proteome']}_{c['taxon']}.idmapping.gz",
                spec["id_types"],
            )
        mapped, st = map_rows(df, idmap, mapper, sp_name)
        st.update(
            lines_raw=df.attrs["n_raw"],
            exp_rows=df.attrs["n_exp"],
            rows_after_date_cut=df.attrs["n_after_cut"],
            cutoff=cutoff,
        )
        mapped = with_terms(mapped, onto)
        st["bp_rows"] = int((mapped.term.notna()).sum())
        st["bp_root_only_rows"] = int((mapped.term == ROOT_BP).sum())
        st["proteins_with_bp"] = int(mapped[mapped.term.notna()].accession.nunique())
        stats[sp_name] = st
        log.info("%s %s: %s", snapshot, sp_name, st)
        frames.append(mapped)
    ann = pd.concat(frames, ignore_index=True)
    ann["idx"] = ann.accession.map(acc2idx)
    return ann.drop(columns=["db", "date"]), stats


# ----------------------------------------------------------------------------------- training labels


def aux_train_labels(
    split: str, selected: tuple[str, ...] | None = None, onto: Ontology | None = None
) -> sp.csr_matrix:
    """Propagated training labels (n_aux_total x n_terms) of the training-only proteins for ``split``.

    Rows of organisms not in ``selected`` are empty. The split's label set and variant apply as for the core
    labels."""
    onto = onto or Ontology.load()
    base, label_set, exclude = split_variant(split)
    ann = pd.read_parquet(ann_path(START[base]))
    ann = filter_label_set(ann, label_set, exclude)
    if selected is not None:
        ann = ann[ann.species.isin(selected)]
    aux = load_aux()
    n_core = int(aux.idx.iloc[0])
    _, prop = propagate(ann, onto, n_core + len(aux))
    return prop[n_core:].tocsr()


def extended_features(spec: str) -> np.ndarray:
    """Core followed by training-only features (``x_<name>.npy`` + ``x_<name>_aux.npy``, joined by ``+``)."""
    blocks = []
    for name in spec.split("+"):
        core = np.load(paths.PROCESSED / f"x_{name}.npy")
        f = paths.PROCESSED / f"x_{name}_aux.npy"
        if not f.exists():
            raise FileNotFoundError(
                f"{f} is missing: run `python -m gobp.features.protein --aux` (aux_species runs)"
            )
        blocks.append(np.concatenate([core, np.load(f)]))
    return blocks[0] if len(blocks) == 1 else np.concatenate(blocks, axis=1)


def check_selection(selected: tuple[str, ...]) -> tuple[str, ...]:
    bad = [s for s in selected if s not in AUX_SPECIES]
    if bad:
        raise ValueError(f"unknown training-only species {bad}; choose from {AUX_SPECIES}")
    return tuple(selected)


def node_mask(proteins: pd.DataFrame, core: tuple[str, ...] | None, selected: tuple[str, ...]) -> np.ndarray:
    """Mask over the extended index: chosen core species (all if None) plus selected training-only ones."""
    keep = proteins.species.isin(core if core else SPECIES) | proteins.species.isin(selected)
    return keep.to_numpy()


# ------------------------------------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--labels", action="store_true", help="only the labels")
    a = ap.parse_args(argv)
    paths.PROCESSED.mkdir(parents=True, exist_ok=True)
    if not a.labels:
        from gobp.proteins import AUX_PARQUET, build_aux
        from gobp.proteins import load as load_core

        build_aux(len(load_core())).to_parquet(AUX_PARQUET)
    onto = Ontology.load()
    all_stats = {}
    for snap in (SPLITS[b][0] for b in SPLITS):
        ann, st = build_annotations(snap, onto)
        ann.to_parquet(ann_path(snap))
        all_stats[snap] = st
    ANN_STATS.write_text(json.dumps(all_stats, indent=1, default=int))
    load_extended()  # consistency check: aux indices follow the core ones
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
