"""Merged annotation pool (plan_next.md part B): experimental GO labels of every taxon, for sequence models.

    python -m gobp.merged                    # labels of both split starts, pool proteins, ProtT5, FASTA
    python -m gobp.merged --search [--threads 16]   # MMseqs2: core proteins vs the pool (B1m)

The pool proteins are not graph nodes. They follow the core proteins in the index (like the training-only
organisms of WP6, ``proteins_pool.parquet``), carry training labels only, and are never targets: targets, IA,
the vocabulary and every metric stay those of the core species.

Source: the all-species UniProt-GOA GAF at each split start (``pool.gaf_releases`` in ``data.yaml``: 211 =
2022-09-16 for validation, 221 = 2024-06-14 for test), streamed through ``pigz | grep`` (never unpacked).
Filters as for the core labels (experimental codes, no NOT, UniProtKB; the label set is applied when a split
is built), plus rule L11 on top: rows dated (column 14) after the split start are dropped, rows without a
date as well. The core taxa are excluded (their labels come from the species GAFs), and so are accessions of
the core proteomes.

Version 1 is Swiss-Prot only: sequences from ``uniprot_sprot.fasta.gz`` and ProtT5 from the Swiss-Prot
per-protein file that the core already uses; TrEMBL accessions are counted (``not_in_sprot``) and dropped.
Most experimental annotations are on Swiss-Prot entries; the statistics file says how many are lost.
"""

import argparse
import io
import json
import logging
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from gobp import paths
from gobp.annotations import EXP_CODES_ALL, AccessionMapper, config, filter_label_set, propagate, read_sec_ac
from gobp.aux_species import GAF_COLS, with_terms
from gobp.ontology import ROOT_BP, Ontology
from gobp.proteins import SPECIES, read_fasta_sequences, species_config

log = logging.getLogger(__name__)

POOL_PARQUET = paths.PROCESSED / "proteins_pool.parquet"
POOL_FASTA = paths.INTERIM / "pool.fasta"
POOL_HITS = paths.INTERIM / "mmseqs_hits_pool.parquet"
STATS = paths.INTERIM / "pool_stats.json"
SPROT_FASTA = paths.RAW / "sprot" / "current" / "uniprot_sprot.fasta.gz"
SPROT_H5 = paths.RAW / "prott5" / "current" / "per-protein_uniprot_sprot.h5"
START = {"val": "dev", "test": "t0"}  # base split -> snapshot whose labels train it
POOL_SPECIES = "pool"


def pool_config() -> dict:
    return config()["pool"]


def gaf_path(snapshot: str) -> Path:
    rel = pool_config()["gaf_releases"][snapshot]
    return paths.RAW / "goa" / str(rel) / f"goa_uniprot_all.gaf.{rel}.gz"


def ann_path(snapshot: str) -> Path:
    return paths.INTERIM / f"pool_ann_{snapshot}.parquet"


def cutoff_of(snapshot: str) -> str:
    return str(config()["snapshots"][snapshot]["date"]).replace("-", "")


def core_taxa() -> set[int]:
    cfg = species_config()
    return {int(cfg[s]["taxon"]) for s in SPECIES} | {int(t) for t in pool_config().get("exclude_taxa", [])}


# ------------------------------------------------------------------------------------------------ parsing


def _decompressor() -> list[str]:
    return ["pigz", "-dc"] if shutil.which("pigz") else ["gzip", "-dc"]


def experimental_lines(path: Path) -> io.BytesIO:
    """The GAF lines that carry an experimental evidence code, via ``pigz -dc | grep`` (bytes, in memory).

    A 15 GB GAF holds a few million such lines (the electronic ones are > 99%), so the grep output is small.
    The pattern can match another column by accident; ``parse`` checks the evidence column exactly.
    """
    pat = "\t(" + "|".join(sorted(EXP_CODES_ALL)) + ")\t"
    dec = subprocess.Popen([*_decompressor(), str(path)], stdout=subprocess.PIPE)
    grep = subprocess.run(
        ["grep", "-a", "-E", pat],
        stdin=dec.stdout,
        capture_output=True,
        env={**os.environ, "LC_ALL": "C"},
        check=False,
    )
    dec.stdout.close()
    if dec.wait() != 0 or grep.returncode > 1:  # grep: 1 = no match
        raise RuntimeError(f"could not stream {path}: {grep.stderr.decode()[:500]}")
    return io.BytesIO(grep.stdout)


def parse(lines: io.BytesIO | Path, cutoff: str, exclude_taxa: set[int]) -> pd.DataFrame:
    """Experimental, non-NOT UniProtKB rows dated <= ``cutoff`` outside ``exclude_taxa``; all aspects."""
    cols = list(GAF_COLS)
    df = pd.read_csv(
        lines, sep="\t", comment="!", header=None, usecols=cols, dtype=str, keep_default_na=False, quoting=3,
        compression="gzip" if str(lines).endswith(".gz") else None,
    )  # fmt: skip
    df.columns = list(GAF_COLS.values())
    st = {"exp_lines": len(df)}
    df = df[(df.db == "UniProtKB") & df.evidence.isin(EXP_CODES_ALL) & ~df.qualifier.str.contains("NOT")]
    st["exp_rows"] = len(df)
    df = df[(df.date.str.len() == 8) & (df.date <= cutoff)]  # L11; a missing date cannot precede the start
    st["rows_after_date_cut"] = len(df)
    df = df.assign(taxon=df.taxon.str.extract(r"taxon:(\d+)", expand=False).astype("Int64"))
    df = df[df.taxon.notna() & ~df.taxon.isin(sorted(exclude_taxa))]
    st["rows_outside_core_taxa"] = len(df)
    df = df.drop(columns=["db", "date"]).reset_index(drop=True)
    df.attrs.update(st)
    return df


def map_accessions(df: pd.DataFrame, sprot: set[str], core: set[str], sec: dict) -> tuple[pd.DataFrame, dict]:
    """Rows keyed by Swiss-Prot primary accessions (sec_ac remapping); core and TrEMBL accessions dropped."""
    mapped, reasons = AccessionMapper(sprot, sec).map_series(df.accession)
    reasons = {("not_in_sprot" if k == "not_in_index" else k): v for k, v in reasons.items()}
    out = df.assign(accession=mapped.to_numpy()).dropna(subset=["accession"])
    in_core = out.accession.isin(core)
    reasons["core_accession"] = int(in_core.sum())
    return out[~in_core].reset_index(drop=True), reasons


def build_annotations(snapshot: str, sprot: set[str], core: set[str], sec: dict, onto: Ontology):
    df = parse(experimental_lines(gaf_path(snapshot)), cutoff_of(snapshot), core_taxa())
    st = dict(df.attrs)
    df, reasons = map_accessions(df, sprot, core, sec)
    df = with_terms(df, onto)
    st.update(
        acc_reasons=reasons,
        rows=len(df),
        cutoff=cutoff_of(snapshot),
        bp_rows=int(df.term.notna().sum()),
        bp_root_only_rows=int((df.term == ROOT_BP).sum()),
        proteins_any=int(df.accession.nunique()),
        proteins_bp=int(df[df.term.notna() & (df.term != ROOT_BP)].accession.nunique()),
        taxa=int(df.taxon.nunique()),
    )
    log.info("%s: %s", snapshot, st)
    return df, st


# ------------------------------------------------------------------------------------------------ index


def build_pool(
    anns: dict[str, pd.DataFrame], lengths: dict[str, int], n_core: int, top_taxa: int
) -> pd.DataFrame:
    """Pool proteins (any annotation at any split start), ``idx`` after the core ones, sorted by accession.

    ``species_id``: the ``top_taxa`` taxa with most BP-annotated proteins at the validation start get their
    own id after the core ones, every other taxon shares one ("other"); the ids are fixed for both splits.
    """
    allrows = pd.concat([a[["accession", "taxon"]] for a in anns.values()], ignore_index=True)
    taxon = allrows.groupby("accession").taxon.agg(lambda s: int(s.mode().iloc[0]))
    dev = anns.get("dev", next(iter(anns.values())))
    dev_bp = dev[dev.term.notna() & (dev.term != ROOT_BP)].drop_duplicates("accession")
    top = dev_bp.taxon.value_counts().index[:top_taxa].astype(int).tolist()
    sid = {t: len(SPECIES) + i for i, t in enumerate(top)}
    df = pd.DataFrame({"accession": taxon.index, "taxon": taxon.to_numpy().astype(np.int64)})
    df["length"] = df.accession.map(lengths).astype(np.int64)
    df["species"] = POOL_SPECIES
    df["species_id"] = df.taxon.map(sid).fillna(len(SPECIES) + len(top)).astype(np.int64)
    df.insert(0, "idx", np.arange(n_core, n_core + len(df), dtype=np.int64))
    df.attrs["top_taxa"] = top
    return df


def load_pool() -> pd.DataFrame:
    if not POOL_PARQUET.exists():
        raise FileNotFoundError(f"{POOL_PARQUET} is missing: run `python -m gobp.merged` (WITH_POOL=1)")
    return pd.read_parquet(POOL_PARQUET)


def n_species_pool() -> int:
    """Species-embedding rows with the pool: the core ids, the top taxa and one 'other' id."""
    return len(SPECIES) + int(pool_config()["top_taxa"]) + 1


def load_pooled() -> pd.DataFrame:
    """Core proteins followed by every pool protein (core indices unchanged)."""
    from gobp.proteins import load

    core, pool = load(), load_pool()
    assert pool.idx.iloc[0] == len(core) and not set(core.accession) & set(pool.accession)
    return pd.concat([core, pool], ignore_index=True)


def pool_train_labels(split: str, onto: Ontology | None = None) -> sp.csr_matrix:
    """Propagated training labels (n_pool x n_terms) for ``split``: its label set, its start snapshot."""
    from gobp.annotations import split_variant

    onto = onto or Ontology.load()
    base, label_set, exclude = split_variant(split)
    pool = load_pool()
    n_core = int(pool.idx.iloc[0])
    ann = filter_label_set(pd.read_parquet(ann_path(START[base])), label_set, exclude)
    ann = ann.assign(idx=ann.accession.map(dict(zip(pool.accession, pool.idx, strict=True))))
    _, prop = propagate(ann.dropna(subset=["idx"]), onto, n_core + len(pool))
    return prop[n_core:].tocsr()


def pool_features(name: str = "prott5") -> tuple[np.ndarray, np.ndarray]:
    """(core + pool features, core + pool missing mask) for the pooled index."""
    x = np.concatenate(
        [np.load(paths.PROCESSED / f"x_{name}.npy"), np.load(paths.PROCESSED / f"x_{name}_pool.npy")]
    )
    m = np.concatenate(
        [
            np.load(paths.PROCESSED / f"x_{name}_missing.npy"),
            np.load(paths.PROCESSED / f"x_{name}_missing_pool.npy"),
        ]
    )
    return x, m


# ------------------------------------------------------------------------------------------- features


def write_features(pool: pd.DataFrame, h5: Path = SPROT_H5) -> dict:
    """ProtT5 of the pool proteins from the Swiss-Prot per-protein file; rows without one: zero + missing."""
    import h5py

    with h5py.File(h5, "r") as f:
        dim = next(iter(f.values())).shape[-1]
        x = np.zeros((len(pool), dim), dtype=np.float32)
        missing = np.ones(len(pool), dtype=bool)
        for i, acc in enumerate(pool.accession):
            if acc in f:
                x[i] = np.asarray(f[acc]).ravel()
                missing[i] = False
    np.save(paths.PROCESSED / "x_prott5_pool.npy", x)
    np.save(paths.PROCESSED / "x_prott5_missing_pool.npy", missing)
    return {"proteins": len(pool), "prott5_missing": int(missing.sum())}


def write_fasta(pool: pd.DataFrame, seqs: dict[str, str], path: Path = POOL_FASTA) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for acc in pool.accession:
            f.write(f">{acc}\n{seqs[acc]}\n")


def search(threads: int = 8, sensitivity: float = 5.7, max_seqs: int = 300) -> Path:
    """MMseqs2 of every core protein against the pool (e <= 1e-3); hits in ``POOL_HITS`` like ``HITS``."""
    import tempfile

    from gobp.graph.homology import E_HOMOLOGY, FORMAT, write_union_fasta

    if POOL_HITS.exists():
        return POOL_HITS
    with tempfile.TemporaryDirectory(dir=paths.INTERIM) as td:
        q, m8, tmp = Path(td) / "core.fasta", Path(td) / "hits.m8", Path(td) / "tmp"
        write_union_fasta(q)
        cmd = [
            "mmseqs", "easy-search", str(q), str(POOL_FASTA), str(m8), str(tmp),
            "--format-output", FORMAT, "-e", str(E_HOMOLOGY), "-s", str(sensitivity),
            "--max-seqs", str(max_seqs), "--threads", str(threads),
        ]  # fmt: skip
        log.info("running: %s", " ".join(cmd))
        subprocess.run(cmd, check=True)
        df = pd.read_csv(m8, sep="\t", header=None, names=FORMAT.split(","))
    df.to_parquet(POOL_HITS)
    log.info("core vs pool hits: %d", len(df))
    return POOL_HITS


# ------------------------------------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--search", action="store_true", help="only the MMseqs2 search of the core vs the pool")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args(argv)
    if a.search:
        search(a.threads)
        return 0
    from gobp.proteins import load

    paths.PROCESSED.mkdir(parents=True, exist_ok=True)
    onto, core = Ontology.load(), load()
    seqs = read_fasta_sequences(SPROT_FASTA)
    sec, core_acc = read_sec_ac(), set(core.accession)
    anns, stats = {}, {}
    for snap in START.values():
        anns[snap], stats[snap] = build_annotations(snap, set(seqs), core_acc, sec, onto)
    pool = build_pool(anns, {a: len(s) for a, s in seqs.items()}, len(core), int(pool_config()["top_taxa"]))
    idx = dict(zip(pool.accession, pool.idx, strict=True))
    for snap, ann in anns.items():
        ann.assign(idx=ann.accession.map(idx)).to_parquet(ann_path(snap))
    pool.to_parquet(POOL_PARQUET)
    stats["pool"] = {"proteins": len(pool), "top_taxa": pool.attrs["top_taxa"], **write_features(pool)}
    write_fasta(pool, seqs)
    STATS.write_text(json.dumps(stats, indent=1, default=int))
    log.info("pool: %s", stats["pool"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
