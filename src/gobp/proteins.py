"""M1.0 protein index: union of the core species' reference proteomes (one protein per gene).

python -m gobp.proteins     # writes processed/proteins.parquet (idx, accession, species, taxon, length)
python -m gobp.proteins --aux   # training-only organisms -> processed/proteins_aux.parquet

The core index (``load()``) is exactly the evaluated set (the ``role: core`` species of ``data.yaml``). The
training-only organisms of the WP6 plan are kept in a second table whose indices continue after the core
ones, so core arrays never
change; ``load_extended()`` is the concatenation used when a run asks for ``data.aux_species``.
"""

import gzip
import logging
from pathlib import Path

import pandas as pd
import yaml

from gobp import paths

log = logging.getLogger(__name__)


def _species_with_role(role: str) -> tuple[str, ...]:
    """The ``role: <role>`` entries of ``data.yaml`` in file order; the order fixes the integer species id,
    which is a categorical feature everywhere (core ids first, training-only ones after). Commenting an
    organism out there removes it everywhere."""
    cfg = yaml.safe_load((paths.CONFIGS / "data.yaml").read_text())["species"]
    return tuple(s for s, c in cfg.items() if c.get("role") == role)


SPECIES = _species_with_role("core")  # evaluated: targets, IA, metrics
AUX_SPECIES = _species_with_role("aux")  # training-only organisms: no targets, IA or metrics
ALL_SPECIES = SPECIES + AUX_SPECIES
AUX_PARQUET = paths.PROCESSED / "proteins_aux.parquet"


def species_config() -> dict[str, dict]:
    return yaml.safe_load((paths.CONFIGS / "data.yaml").read_text())["species"]


def read_fasta_lengths(path: Path) -> list[tuple[str, int]]:
    """(accession, length) per record; accession is the 2nd field of the UniProt header."""
    out: list[tuple[str, int]] = []
    acc, n = None, 0
    with gzip.open(path, "rt") as f:
        for line in f:
            if line.startswith(">"):
                if acc is not None:
                    out.append((acc, n))
                acc, n = line[1:].split(" ", 1)[0].split("|")[1], 0
            else:
                n += len(line.strip())
    if acc is not None:
        out.append((acc, n))
    return out


def read_fasta_sequences(path: Path) -> dict[str, str]:
    """accession -> sequence for a UniProt FASTA (gzip)."""
    out: dict[str, list[str]] = {}
    acc = None
    with gzip.open(path, "rt") as f:
        for line in f:
            if line.startswith(">"):
                acc = line[1:].split(" ", 1)[0].split("|")[1]
                out[acc] = []
            elif acc is not None:
                out[acc].append(line.strip())
    return {a: "".join(v) for a, v in out.items()}


def sequences_for(proteins: pd.DataFrame) -> dict[str, str]:
    """Sequences of the given proteins, read from the species' reference proteome FASTA."""
    cfg = species_config()
    seqs: dict[str, str] = {}
    for sp_name in proteins.species.unique():
        c = cfg[sp_name]
        f = paths.RAW / "proteome" / "current" / f"{c['proteome']}_{c['taxon']}.fasta.gz"
        seqs.update(read_fasta_sequences(f))
    return {a: seqs[a] for a in proteins.accession}


def build() -> pd.DataFrame:
    cfg = species_config()
    frames = []
    for sid, sp_name in enumerate(SPECIES):
        taxon = cfg[sp_name]["taxon"]
        f = paths.RAW / "proteome" / "current" / f"{cfg[sp_name]['proteome']}_{taxon}.fasta.gz"
        recs = read_fasta_lengths(f)
        df = pd.DataFrame(recs, columns=["accession", "length"])
        dup = int(df.accession.duplicated().sum())
        if dup:
            log.warning("%s: %d duplicate accessions dropped", sp_name, dup)
            df = df.drop_duplicates("accession")
        df["species"], df["taxon"], df["species_id"] = sp_name, taxon, sid
        log.info("%s: %d proteins", sp_name, len(df))
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    assert not out.accession.duplicated().any(), "accession shared between proteomes"
    out.insert(0, "idx", range(len(out)))
    return out


def load() -> pd.DataFrame:
    return pd.read_parquet(paths.PROCESSED / "proteins.parquet")


def build_aux(n_core: int) -> pd.DataFrame:
    """Proteins of the training-only organisms; ``idx`` continues after the ``n_core`` core proteins."""
    cfg = species_config()
    frames = []
    for i, sp_name in enumerate(AUX_SPECIES):
        c = cfg[sp_name]
        f = paths.RAW / "proteome" / "current" / f"{c['proteome']}_{c['taxon']}.fasta.gz"
        df = pd.DataFrame(read_fasta_lengths(f), columns=["accession", "length"]).drop_duplicates("accession")
        df["species"], df["taxon"], df["species_id"] = sp_name, c["taxon"], len(SPECIES) + i
        log.info("%s (training only): %d proteins", sp_name, len(df))
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    assert not out.accession.duplicated().any(), "accession shared between auxiliary proteomes"
    out.insert(0, "idx", range(n_core, n_core + len(out)))
    return out


def load_aux() -> pd.DataFrame:
    return pd.read_parquet(AUX_PARQUET)


def load_extended() -> pd.DataFrame:
    """Core proteins followed by every training-only protein (core indices unchanged)."""
    core, aux = load(), load_aux()
    assert aux.idx.iloc[0] == len(core) and not set(core.accession) & set(aux.accession)
    return pd.concat([core, aux], ignore_index=True)


def stale_species(path: Path | None = None) -> tuple[str, ...] | None:
    """Core species of an existing protein index when they differ from ``SPECIES`` (else None).

    Every derived table and cache (labels, splits, IA, features, ``interim/edges_raw*``, MMseqs2 hits, the
    BioGRID and pool caches) is indexed by this table and several stages reuse what they find, so a changed
    species set must start from empty ``processed/`` and ``interim/`` folders."""
    path = path or paths.PROCESSED / "proteins.parquet"
    if not path.exists():
        return None
    old = tuple(pd.read_parquet(path, columns=["species"]).species.unique())
    return None if old == SPECIES else old


def main(argv: list[str] | None = None) -> None:
    import argparse

    logging.basicConfig(level=logging.INFO)
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--aux", action="store_true", help="index the training-only organisms instead of the core"
    )
    ap.add_argument(
        "--force", action="store_true", help="rebuild even if the existing index has other core species"
    )
    a = ap.parse_args(argv)
    paths.PROCESSED.mkdir(parents=True, exist_ok=True)
    old = None if a.aux or a.force else stale_species()
    if old is not None:
        log.error(
            "processed/proteins.parquet holds the core species %s, data.yaml now lists %s. Every derived "
            "table and cache depends on the index: move %s and %s aside (keep interim/pmid_dates.parquet, it "
            "needs internet), then rerun; --force overrides.",
            old, SPECIES, paths.PROCESSED, paths.INTERIM,
        )  # fmt: skip
        raise SystemExit(3)
    if a.aux:
        df = build_aux(len(load()))
        df.to_parquet(AUX_PARQUET)
        log.info("training-only proteins: %d", len(df))
        return
    df = build()
    df.to_parquet(paths.PROCESSED / "proteins.parquet")
    log.info("total proteins: %d", len(df))


if __name__ == "__main__":
    main()
