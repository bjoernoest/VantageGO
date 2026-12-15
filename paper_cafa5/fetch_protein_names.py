"""Gene names, protein names and species from UniProt for every protein in the prediction explorer.

    python paper_cafa5/fetch_protein_names.py          # -> paper_cafa5/explorer_names.tsv

Reads the accessions of the explanation tables (the explained proteins, their neighbours and nearest proteins) and asks the
UniProt REST API for them in batches. Needs internet; run it once on a laptop, the result is small and kept in git, and
export_explorer.py uses it when present (without it the explorer shows accessions only). Accessions UniProt no longer has
(merged or deleted entries) are left out.
"""

from __future__ import annotations

import argparse
import csv
import io
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from export_explorer import DATA, REP, build  # noqa: E402

URL = "https://rest.uniprot.org/uniprotkb/stream"


def short_species(org: str) -> str:
    """'Saccharomyces cerevisiae (strain ATCC 204508 / S288c) (Baker's yeast)' -> 'Saccharomyces cerevisiae (baker's yeast)'."""
    base = re.sub(r"\s*\(.*$", "", org).strip()
    common = [m for m in re.findall(r"\(([^()]*)\)", org) if not re.match(r"(strain|isolate|subsp|serovar|cultivar|var\.)", m, re.I)]
    return f"{base} ({common[-1][0].lower() + common[-1][1:]})" if common else base


def protein_name(s: str) -> str:
    """The recommended name, without the alternative names UniProt appends in parentheses."""
    out, depth = [], 0
    for ch in s:
        if ch == "(" and out and out[-1] == " ":
            depth += 1
        if depth == 0:
            out.append(ch)
        if ch == ")" and depth:
            depth -= 1
    return "".join(out).strip()


def fetch(accs: list[str]) -> list[list[str]]:
    q = " OR ".join(f"accession:{a}" for a in accs)
    url = URL + "?" + urllib.parse.urlencode({"query": q, "fields": "accession,gene_primary,protein_name,organism_name", "format": "tsv"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "cafa5-explorer/1.0"}), timeout=120) as r:
                rows = list(csv.reader(io.StringIO(r.read().decode()), delimiter="\t"))[1:]
            return [[a, g.split(";")[0].strip(), protein_name(p), short_species(o)] for a, g, p, o in rows]
        except Exception as e:  # network hiccups: back off and retry
            print(f"  retry {attempt + 1}: {e}", file=sys.stderr)
            time.sleep(5 * (attempt + 1))
    raise SystemExit("UniProt did not answer")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "explorer_names.tsv"))
    ap.add_argument("--batch", type=int, default=100)  # UniProt refuses queries with more terms
    a = ap.parse_args()
    accs = sorted({x for x in build(20, REP, DATA)["acc"] if re.fullmatch(r"[A-Z0-9]{6,10}", x)})
    print(f"{len(accs)} accessions")
    rows = []
    for i in range(0, len(accs), a.batch):
        rows += fetch(accs[i:i + a.batch])
        print(f"  {min(i + a.batch, len(accs))}/{len(accs)}", end="\r")
    with open(a.out, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(["accession", "gene", "protein", "species"])
        w.writerows(sorted(rows))
    print(f"\n{a.out}: {len(rows)} of {len(accs)} accessions")


if __name__ == "__main__":
    main()
