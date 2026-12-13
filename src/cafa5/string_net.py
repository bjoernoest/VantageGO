"""K3 data: STRING v11.5 (2021, before the CAFA5 deadline 2023-08-21) for the species of the CAFA5 proteins.

    python -m cafa5.string_net --list [--min-proteins 200]     # which taxa, how many proteins they cover
    python -m cafa5.string_net --urls [--min-proteins 200]     # one URL per file, for scripts/cafa5_string.sh

Files per taxon (``data_cafa5/raw/string/v11.5/``): ``<taxon>.protein.links.detailed.v11.5.txt.gz`` and
``<taxon>.protein.aliases.v11.5.txt.gz``. STRING ids are mapped to the Kaggle accessions through the UniProt aliases.
Strain-level taxa that STRING lists under the species id are not matched (reported as uncovered).
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from cafa5 import RAW

log = logging.getLogger(__name__)
VERSION = "v11.5"
STRING_DIR = RAW / "string" / VERSION
BASE = "https://stringdb-static.org/download"
ALIAS_PRIORITY = ("UniProt_AC", "Ensembl_UniProt_AC", "BLAST_UniProt_AC", "UniProt_ID")


def protein_taxa() -> pd.DataFrame:
    """accession, taxon for every protein: training taxonomy, else the test-superset FASTA header, else 0."""
    from cafa5.data import PROCESSED
    from cafa5.mlp import read_fasta_taxa

    p = pd.read_parquet(PROCESSED / "proteins.parquet")
    taxa = p.taxon.to_numpy().copy()
    fill = read_fasta_taxa(RAW / "kaggle" / "testsuperset.fasta")
    zero = taxa <= 0
    taxa[zero] = [fill.get(a, 0) for a in p.accession[zero]]
    return pd.DataFrame({"accession": p.accession, "taxon": taxa})


def choose_taxa(taxa: pd.DataFrame, min_proteins: int = 200) -> tuple[list[int], float]:
    """STRING genomes (taxon ids of STRING's files) with >= ``min_proteins`` proteins, and the share of all proteins they cover.
    The taxa of the proteins are first mapped to the genomes STRING has (``cafa5.string_species``: S288C 559292 -> 4932)."""
    from cafa5 import string_species

    counts = taxa[taxa.taxon > 0].taxon.value_counts()
    return string_species.choose(counts, len(taxa), min_proteins, STRING_DIR, VERSION)


def urls(taxon: int) -> dict[str, str]:
    return {
        f"{taxon}.protein.links.detailed.{VERSION}.txt.gz": f"{BASE}/protein.links.detailed.{VERSION}/{taxon}.protein.links.detailed.{VERSION}.txt.gz",
        f"{taxon}.protein.aliases.{VERSION}.txt.gz": f"{BASE}/protein.aliases.{VERSION}/{taxon}.protein.aliases.{VERSION}.txt.gz",
    }


def read_aliases(taxon: int, accessions: set[str]) -> dict[str, str]:
    """STRING protein id -> accession (best alias source first; only accessions in the protein index)."""
    f = STRING_DIR / f"{taxon}.protein.aliases.{VERSION}.txt.gz"
    df = pd.read_csv(f, sep="\t", dtype=str)
    df.columns = ["sid", "alias", "source"]
    df = df[df.source.isin(ALIAS_PRIORITY) & df.alias.isin(accessions)]
    df = df.assign(prio=df.source.map({s: i for i, s in enumerate(ALIAS_PRIORITY)}))
    df = df.sort_values(["sid", "prio", "alias"]).drop_duplicates("sid")
    return dict(zip(df.sid, df.alias, strict=True))


def read_links(taxon: int) -> pd.DataFrame:
    f = STRING_DIR / f"{taxon}.protein.links.detailed.{VERSION}.txt.gz"
    df = pd.read_csv(f, sep=" ", usecols=["protein1", "protein2", "experimental", "combined_score"])
    return df[df.protein1 < df.protein2]


def build_graphs(
    accessions: list[str], taxa: list[int], min_score: int = 400
) -> tuple[sp.csr_matrix, sp.csr_matrix, dict]:
    """(combined, experimental) symmetric float32 adjacency over the protein index (weight = score / 1000, >= min_score)."""
    acc_idx = {a: i for i, a in enumerate(accessions)}
    aset = set(acc_idx)
    n = len(accessions)
    parts = {"combined_score": ([], [], []), "experimental": ([], [], [])}
    stats = {}
    for t in taxa:
        if not (STRING_DIR / f"{t}.protein.links.detailed.{VERSION}.txt.gz").exists():
            stats[t] = "missing"
            continue
        sid2acc = read_aliases(t, aset)
        links = read_links(t)
        a, b = links.protein1.map(sid2acc).map(acc_idx), links.protein2.map(sid2acc).map(acc_idx)
        ok = a.notna() & b.notna() & (a != b)
        for col, (r, c, w) in parts.items():
            sel = ok & (links[col] >= min_score)
            r.append(a[sel].to_numpy(np.int64))
            c.append(b[sel].to_numpy(np.int64))
            w.append((links[col][sel] / 1000).to_numpy(np.float32))
        stats[t] = int(ok.sum())
    out = []
    for col, (r, c, w) in parts.items():
        if not r:
            out.append(sp.csr_matrix((n, n), dtype=np.float32))
            continue
        r, c, w = np.concatenate(r), np.concatenate(c), np.concatenate(w)
        m = sp.coo_matrix((np.r_[w, w], (np.r_[r, c], np.r_[c, r])), shape=(n, n)).tocsr()
        m.sum_duplicates()
        m.data = np.minimum(m.data, 1.0).astype(np.float32)  # a pair seen twice (two STRING ids) is not counted twice
        out.append(m)
    return out[0], out[1], stats


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--urls", action="store_true")
    ap.add_argument("--min-proteins", type=int, default=200)
    a = ap.parse_args(argv)
    taxa, cover = choose_taxa(protein_taxa(), a.min_proteins)
    if a.urls:
        for t in taxa:
            for name, url in urls(t).items():
                print(f"{name}\t{url}")
    else:
        print(f"{len(taxa)} taxa with >= {a.min_proteins} proteins cover {cover:.1%} of all proteins")
        print("largest:", taxa[:15])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
