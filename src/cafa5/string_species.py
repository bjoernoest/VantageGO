"""Which STRING genome file belongs to the NCBI taxon of a protein.

STRING has one file per genome and names it by a taxon id, but not always the one the proteins carry: the yeast proteins of the
CAFA data have taxon 559292 (S. cerevisiae S288C) and STRING files them under 4932 (the species); E. coli K-12 is 83333 in the data
and 511145 (substrain MG1655) in STRING. Without a mapping the download answers 404 and those proteins get no network.

Rule (``candidates``), walking only along the lineage of the taxon, never to a sibling strain (its proteins would not be in the file):
  1. the taxon itself, if STRING has it;
  2. else the STRING genomes *below* it (E. coli K-12 83333 -> 511145), at most ``MAX_BELOW`` of them;
  3. else the nearest ancestor STRING has, up to and including the species (S288C 559292 -> species 4932).
Taxa that stay unmapped are reported; the proteins are matched to STRING ids by their UniProt accession in the alias file, so a
genome that is not the right strain simply matches nothing.

Files (made by ``scripts/cafa5_string.sh`` / ``cafa6_string.sh``): ``<STRING_DIR>/species.<version>.txt`` (STRING's list of genomes) and
``<STRING_DIR>/../nodes.dmp`` (NCBI taxonomy). When either is missing nothing is mapped (the taxa are used as they are).

    python -m cafa5.string_species 9606 83333 559292 ...    # print the mapping of some taxa (uses cafa5's STRING files)
"""

from __future__ import annotations

import logging
from collections import defaultdict
from pathlib import Path

log = logging.getLogger(__name__)
MAX_BELOW = 10


def read_species(path: Path) -> set[int]:
    """Taxon ids of the genomes STRING has (first column of ``species.<version>.txt``, header starts with ``#``)."""
    out = set()
    with open(path) as f:
        for line in f:
            tok = line.split("\t", 1)[0].strip()
            if tok.isdigit():
                out.add(int(tok))
    return out


def read_nodes(path: Path) -> tuple[dict[int, int], dict[int, str]]:
    """(parent, rank) of every taxon of NCBI's ``nodes.dmp``."""
    parent, rank = {}, {}
    with open(path) as f:
        for line in f:
            p = line.split("\t|\t", 3)
            parent[int(p[0])] = int(p[1])
            rank[int(p[0])] = p[2]
    return parent, rank


def lineage(t: int, parent: dict[int, int]) -> list[int]:
    """The taxon and its ancestors up to the root."""
    out, seen = [], set()
    while t in parent and t not in seen:
        out.append(t)
        seen.add(t)
        if parent[t] == t:
            break
        t = parent[t]
    return out


class Mapper:
    def __init__(self, species: set[int], parent: dict[int, int], rank: dict[int, str]):
        self.species, self.parent, self.rank = species, parent, rank
        self.below: dict[int, list[int]] = defaultdict(list)  # taxon -> STRING genomes strictly below it
        for s in species:
            for a in lineage(s, parent)[1:]:
                self.below[a].append(s)

    def candidates(self, t: int) -> list[int]:
        if t in self.species:
            return [t]
        below = sorted(self.below.get(t, []))
        in_species = any(self.rank.get(a) == "species" for a in lineage(t, self.parent))
        if (
            in_species and 0 < len(below) <= MAX_BELOW
        ):  # a taxon above the species (genus, order) is not one genome
            return below
        for a in lineage(t, self.parent)[1:]:
            if a in self.species:
                return [a]
            if self.rank.get(a) == "species":  # do not leave the species
                break
        return []


def load_mapper(string_dir: Path, version: str) -> Mapper | None:
    species_file = string_dir / f"species.{version}.txt"
    nodes_file = string_dir.parent / "nodes.dmp"
    if not (species_file.exists() and nodes_file.exists()):
        log.warning(
            "no %s or %s: taxa are not mapped to STRING genomes (run the STRING download script)",
            species_file.name,
            nodes_file.name,
        )
        return None
    parent, rank = read_nodes(nodes_file)
    return Mapper(read_species(species_file), parent, rank)


def stamp(string_dir: Path, version: str) -> str:
    """``mapped`` when the mapping files are there, else ``unmapped``: cached graphs are rebuilt when this changes."""
    ok = (string_dir / f"species.{version}.txt").exists() and (string_dir.parent / "nodes.dmp").exists()
    return "mapped" if ok else "unmapped"


def choose(counts, n_total: int, min_proteins: int, string_dir: Path, version: str):
    """STRING taxa with at least ``min_proteins`` proteins (proteins of every taxon mapped to them) and the share of all proteins
    that are in a kept taxon. ``counts``: pandas Series taxon -> number of proteins. Writes ``taxon_map.tsv`` next to the files."""
    mapper = load_mapper(string_dir, version)
    if mapper is None:
        keep = counts[counts >= min_proteins]
        return [int(t) for t in keep.index], float(keep.sum() / n_total)
    total: dict[int, int] = defaultdict(int)
    mapped: dict[int, list[int]] = {}
    for t, n in counts.items():
        mapped[int(t)] = mapper.candidates(int(t))
        for s in mapped[int(t)]:
            total[s] += int(n)
    kept = sorted((s for s, n in total.items() if n >= min_proteins), key=lambda s: -total[s])
    ks = set(kept)
    covered = sum(int(n) for t, n in counts.items() if ks & set(mapped[int(t)]))
    try:
        with open(string_dir / "taxon_map.tsv", "w") as f:
            f.write("taxon\tproteins\tstring_taxa\tkept\n")
            for t, n in counts.items():
                c = mapped[int(t)]
                f.write(f"{t}\t{n}\t{','.join(map(str, c))}\t{int(bool(ks & set(c)))}\n")
    except OSError:  # a read-only data folder: the table is a convenience
        pass
    lost = [(int(t), int(n)) for t, n in counts.items() if n >= min_proteins and not mapped[int(t)]]
    if lost:
        log.warning("taxa with >= %d proteins that STRING has no genome for: %s", min_proteins, lost[:10])
    return kept, float(covered / n_total)


def main(argv: list[str] | None = None) -> int:
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("taxa", nargs="+", type=int)
    ap.add_argument("--track", choices=["cafa5", "cafa6"], default="cafa5")
    a = ap.parse_args(argv)
    mod = __import__(f"{a.track}.string_net", fromlist=["x"])
    m = load_mapper(mod.STRING_DIR, mod.VERSION)
    if m is None:
        return 1
    for t in a.taxa:
        print(t, m.candidates(t) or "no STRING genome")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
