"""Interaction sources -> edge tables in protein-index space (STRING, BioGRID; one vintage per split).

An edge table has columns ``src`` < ``dst`` (int32 protein indices), ``weight`` (float32); duplicates merged
with ``max``, self-loops removed. Nothing here touches GO data (rule L1).
"""

import logging
import subprocess
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from gobp import paths
from gobp.annotations import AccessionMapper
from gobp.proteins import SPECIES

log = logging.getLogger(__name__)

# alias sources that carry UniProt accessions, best first
STRING_ALIAS_PRIORITY = {"UniProt_AC": 0, "Uniprot": 0, "Ensembl_UniProt": 1, "Ensembl_HGNC_uniprot_ids": 2}
STRING_VERSION = "v12.0"
CHANNELS = ("experimental", "coexpression", "database", "textmining")
# genomic-context channels (gene neighbourhood, gene fusion, phylogenetic co-occurrence): computed from genome
# sequences alone, so not GO-derived (rule L1); combined into the derived channel ``context``
CONTEXT_CHANNELS = ("neighborhood", "fusion", "cooccurence")  # STRING's own spelling of the column
BIOGRID_COLS = [
    "Experimental System Type", "Publication Source", "Organism ID Interactor A", "Organism ID Interactor B",
    "SWISS-PROT Accessions Interactor A", "TREMBL Accessions Interactor A",
    "SWISS-PROT Accessions Interactor B", "TREMBL Accessions Interactor B",
]  # fmt: skip


def biogrid_taxa(species: tuple[str, ...] = SPECIES) -> dict[int, str]:
    """BioGRID organism id -> species name (``biogrid_taxon`` in ``data.yaml``, else the proteome taxon)."""
    from gobp.proteins import species_config

    cfg = species_config()
    return {int(cfg[s].get("biogrid_taxon", cfg[s]["taxon"])): s for s in species}


def biogrid_interim(version: str, taxa: dict[int, str] | None = None) -> Path:
    """Parquet cache of one BioGRID release's rows of ``taxa`` (default: the core species); the name carries
    the organism ids, so a changed species set never reuses an old cache."""
    ids = "-".join(str(t) for t in sorted(biogrid_taxa() if taxa is None else taxa))
    return paths.INTERIM / f"biogrid_{ids}_{version}.parquet"


def canonical_edges(src: np.ndarray, dst: np.ndarray, weight: np.ndarray) -> pd.DataFrame:
    """Undirected edge table: src < dst, self-loops dropped, duplicate pairs merged with max weight."""
    a, b = np.minimum(src, dst), np.maximum(src, dst)
    df = pd.DataFrame({"src": a, "dst": b, "weight": weight})
    df = df[df.src != df.dst]
    df = df.groupby(["src", "dst"], as_index=False).weight.max()
    return df.astype({"src": np.int32, "dst": np.int32, "weight": np.float32})


# ----------------------------------------------------------------------------- STRING


def choose_string_mapping(
    aliases: pd.DataFrame, mapper: AccessionMapper, priority: dict[str, int] | None = None
) -> tuple[dict[str, str], dict]:
    """STRING protein id -> proteome accession.

    ``aliases`` has columns sid, alias, source. Aliases from UniProt sources whose value maps (directly or via
    sec_ac) into the protein index are candidates; per STRING id the best-priority source wins, ties break on
    the accession string. Several STRING ids may share one accession (their edges are merged later).
    """
    priority = STRING_ALIAS_PRIORITY if priority is None else priority
    a = aliases[aliases.source.isin(priority)].copy()
    uniq = a.alias.unique()
    mapped = {u: mapper.map_one(u)[0] for u in uniq}
    a["acc"] = a.alias.map(mapped)
    a = a.dropna(subset=["acc"])
    a["prio"] = a.source.map(priority)
    a = a.sort_values(["sid", "prio", "acc"])
    multi = int((a.groupby("sid").acc.nunique() > 1).sum())
    best = a.drop_duplicates("sid")
    return dict(zip(best.sid, best.acc, strict=True)), {"ids_with_multiple_accessions": multi}


def read_string_aliases(taxon: int, version: str = STRING_VERSION) -> pd.DataFrame:
    f = paths.RAW / "string" / version / f"{taxon}.protein.aliases.{version}.txt.gz"
    df = pd.read_csv(f, sep="\t", dtype=str)
    df.columns = ["sid", "alias", "source"]
    return df


def read_string_links(taxon: int, version: str = STRING_VERSION) -> pd.DataFrame:
    """One row per undirected pair (a < b) with the channel scores we use and ``context``: the genomic-context
    channels combined as 1 - prod(1 - s / 1000), on STRING's 0-1000 scale."""
    f = paths.RAW / "string" / version / f"{taxon}.protein.links.detailed.{version}.txt.gz"
    channels = (*CHANNELS, *CONTEXT_CHANNELS)
    cols = ["protein1", "protein2", *channels]
    df = pd.read_csv(f, sep=" ", usecols=cols, dtype={c: "int16" for c in channels})
    df = df[df.protein1 < df.protein2]
    miss = np.ones(len(df), dtype=np.float64)
    for c in CONTEXT_CHANNELS:
        miss *= 1.0 - df[c].to_numpy(np.float64) / 1000.0
    df["context"] = np.rint((1.0 - miss) * 1000.0).astype(np.int16)
    return df.drop(columns=list(CONTEXT_CHANNELS)).reset_index(drop=True)


def string_edges(
    links: pd.DataFrame, sid2acc: dict[str, str], acc2idx: dict[str, int], channel: str, threshold: int = 150
) -> pd.DataFrame:
    """Edges of one STRING channel with score >= threshold between mapped proteins; weight = score / 1000."""
    sel = links[links[channel] >= threshold]
    a = sel.protein1.map(sid2acc).map(acc2idx)
    b = sel.protein2.map(sid2acc).map(acc2idx)
    ok = a.notna() & b.notna()
    return canonical_edges(
        a[ok].to_numpy(np.int64), b[ok].to_numpy(np.int64), (sel[channel][ok] / 1000).to_numpy(np.float32)
    )


def fallback_mapping(
    sp_name: str,
    taxon: int,
    unmapped: set[str],
    threads: int = 4,
    min_id: float = 0.98,
    min_cov: float = 0.9,
    version: str = STRING_VERSION,
) -> dict[str, str]:
    """MMseqs2-map STRING sequences of ``unmapped`` ids to the proteome (>= 98% identity, >= 90% coverage)."""
    import gzip

    from gobp.download import ensure
    from gobp.proteins import species_config

    ensure(
        lambda i: (
            i["group"] == "fallback" and i["release"] == version and i["filename"].startswith(f"{taxon}.")
        )
    )
    seq_file = paths.RAW / "string" / version / f"{taxon}.protein.sequences.{version}.fa.gz"
    cfg = species_config()[sp_name]
    prot_file = paths.RAW / "proteome" / "current" / f"{cfg['proteome']}_{cfg['taxon']}.fasta.gz"
    with tempfile.TemporaryDirectory(dir=paths.INTERIM) as td:
        q, t, out = Path(td) / "q.fa", Path(td) / "t.fa", Path(td) / "hits.m8"
        with gzip.open(seq_file, "rt") as src, open(q, "w") as dst:
            keep = False
            for line in src:
                if line.startswith(">"):
                    keep = line[1:].strip() in unmapped
                if keep:
                    dst.write(line)
        with gzip.open(prot_file, "rt") as src, open(t, "w") as dst:
            for line in src:
                acc = line[1:].split(" ", 1)[0].split("|")[1] if line.startswith(">") else None
                dst.write(f">{acc}\n" if acc else line)
        cmd = ["mmseqs", "easy-search", str(q), str(t), str(out), str(Path(td) / "tmp")]
        cmd += ["--min-seq-id", str(min_id), "-c", str(min_cov), "--threads", str(threads)]
        cmd += ["--format-output", "query,target,fident,bits"]
        subprocess.run(cmd, check=True, capture_output=True)
        if out.stat().st_size == 0:
            return {}
        hits = pd.read_csv(out, sep="\t", header=None, names=["q", "t", "id", "bits"])
    best = hits.sort_values(["q", "bits"], ascending=[True, False]).drop_duplicates("q")
    return dict(zip(best.q, best.t, strict=True))


# --------------------------------------------------------------------------- BioGRID


def parse_biogrid(zip_path: Path, out: Path, taxa: dict[int, str] | None = None) -> pd.DataFrame:
    """Stream the BioGRID zip, keep rows with both interactors in one taxon of ``taxa`` (default: core)."""
    taxa = biogrid_taxa() if taxa is None else taxa
    parts = []
    with zipfile.ZipFile(zip_path) as z:
        member = next(n for n in z.namelist() if n.endswith(".txt"))
        with z.open(member) as f:
            for chunk in pd.read_csv(f, sep="\t", usecols=BIOGRID_COLS, dtype=str, chunksize=500_000):
                a, b = chunk["Organism ID Interactor A"], chunk["Organism ID Interactor B"]
                keep = (a == b) & a.isin([str(t) for t in taxa])
                parts.append(chunk[keep])
    df = pd.concat(parts, ignore_index=True)
    df.columns = ["etype", "pub", "orgA", "orgB", "spA", "trA", "spB", "trB"]
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out)
    log.info("BioGRID rows kept: %d", len(df))
    return df


def _first_mapped(sp_col: pd.Series, tr_col: pd.Series, mapper: AccessionMapper) -> pd.Series:
    """Per row: first accession (Swiss-Prot before TrEMBL) that maps into the protein index, else NaN."""
    cache: dict[tuple[str, str], str | None] = {}
    out = []
    for s, t in zip(sp_col, tr_col, strict=True):
        key = (s, t)
        if key not in cache:
            cache[key] = None
            for acc in [*s.split("|"), *t.split("|")]:
                if acc and acc != "-":
                    m = mapper.map_one(acc)[0]
                    if m is not None:
                        cache[key] = m
                        break
        out.append(cache[key])
    return pd.Series(out, index=sp_col.index, dtype="object")


def biogrid_edges(
    df: pd.DataFrame,
    mapper: AccessionMapper,
    acc2idx: dict[str, int],
    species_of_idx: np.ndarray,
    taxa: dict[int, str] | None = None,
    species_names: tuple[str, ...] = SPECIES,
) -> tuple[dict[str, pd.DataFrame], dict]:
    """``ppi_biogrid`` (physical) and ``gi_biogrid`` (genetic) edges; weight = log1p(#publications) / max.

    ``taxa`` (organism id -> species name) and ``species_names`` (species id order) default to the core
    species."""
    taxa = biogrid_taxa() if taxa is None else taxa
    d = df.copy()
    d["a"] = _first_mapped(d.spA, d.trA, mapper).map(acc2idx)
    d["b"] = _first_mapped(d.spB, d.trB, mapper).map(acc2idx)
    stats = {"rows": len(d), "unmapped_rows": int((d.a.isna() | d.b.isna()).sum())}
    d = d.dropna(subset=["a", "b"])
    d[["a", "b"]] = d[["a", "b"]].astype(int)
    sp_id = {s: i for i, s in enumerate(species_names)}
    org_sp = d.orgA.astype(int).map(taxa).map(sp_id)
    same = (species_of_idx[d.a.to_numpy()] == org_sp.to_numpy()) & (
        species_of_idx[d.b.to_numpy()] == org_sp.to_numpy()
    )
    stats["cross_species_after_mapping_dropped"] = int((~same).sum())
    d = d[same]
    d["lo"], d["hi"] = np.minimum(d.a, d.b), np.maximum(d.a, d.b)
    d = d[d.lo != d.hi]
    out = {}
    for rel, etype in (("ppi_biogrid", "physical"), ("gi_biogrid", "genetic")):
        e = d[d.etype == etype].groupby(["lo", "hi"]).pub.nunique().reset_index()
        w = np.log1p(e.pub.to_numpy(float))
        w = w / w.max() if len(w) else w
        out[rel] = canonical_edges(e.lo.to_numpy(np.int64), e.hi.to_numpy(np.int64), w.astype(np.float32))
    return out, stats
