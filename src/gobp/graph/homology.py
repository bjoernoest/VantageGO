"""MMseqs2 all-vs-all over the union of the core proteomes -> homology / ortholog / homology_x edges.

    python -m gobp.graph.homology [--threads 8]      # runs the search (once) -> interim/mmseqs_hits.parquet

Relations (plan M4): ``homology`` same-species top-20 hits (e <= 1e-3), ``homology_x`` top-10 other-species
hits per query (e <= 1e-3, all other species pooled), ``ortholog`` reciprocal best hits per species pair
(e <= 1e-5, query and target coverage >= 0.5). Weights: sequence identity (fraction).
"""

import argparse
import logging
import shutil
import subprocess
import tempfile
from pathlib import Path

import pandas as pd

from gobp import paths
from gobp.proteins import load as load_proteins
from gobp.proteins import sequences_for

log = logging.getLogger(__name__)
FORMAT = "query,target,fident,evalue,bits,qcov,tcov"
HITS = paths.INTERIM / "mmseqs_hits.parquet"
TOP_SAME, TOP_CROSS = 20, 10
E_HOMOLOGY, E_ORTHOLOG, COV_ORTHOLOG = 1e-3, 1e-5, 0.5


def write_union_fasta(path: Path, proteins: pd.DataFrame | None = None) -> None:
    proteins = load_proteins() if proteins is None else proteins
    seqs = sequences_for(proteins)
    with open(path, "w") as f:
        for acc in proteins.accession:
            f.write(f">{acc}\n{seqs[acc]}\n")


def run_search(
    threads: int = 8,
    sensitivity: float = 5.7,
    max_seqs: int = 300,
    proteins: pd.DataFrame | None = None,
    hits_path: Path | None = None,
) -> Path:
    """mmseqs easy-search of the union against itself; hits are cached in ``HITS`` (parquet).

    ``proteins`` / ``hits_path`` search another protein table (the joint core + training-only graph of WP6)
    and cache it elsewhere; the defaults are the core proteomes and ``HITS``."""
    out_path = hits_path or HITS
    if out_path.exists():
        return out_path
    paths.INTERIM.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=paths.INTERIM) as td:
        fasta, m8, tmp = Path(td) / "all.fasta", Path(td) / "hits.m8", Path(td) / "tmp"
        write_union_fasta(fasta, proteins)
        cmd = [
            "mmseqs", "easy-search", str(fasta), str(fasta), str(m8), str(tmp),
            "--format-output", FORMAT, "-e", str(E_HOMOLOGY), "-s", str(sensitivity),
            "--max-seqs", str(max_seqs), "--threads", str(threads),
        ]  # fmt: skip
        log.info("running: %s", " ".join(cmd))
        subprocess.run(cmd, check=True)
        parts = pd.read_csv(m8, sep="\t", header=None, names=FORMAT.split(","), chunksize=2_000_000)
        df = pd.concat(parts, ignore_index=True)
        shutil.rmtree(tmp, ignore_errors=True)
    df = df[df["query"] != df["target"]]
    df.to_parquet(out_path)
    log.info("hits (self excluded): %d", len(df))
    return out_path


def _top_per_query(df: pd.DataFrame, k: int) -> pd.DataFrame:
    df = df.sort_values(["query", "bits"], ascending=[True, False], kind="stable")
    return df.groupby("query", sort=False).head(k)


def hit_relations(hits: pd.DataFrame, species_of: dict[str, str]) -> dict[str, pd.DataFrame]:
    """homology / homology_x / ortholog edge tables (columns: a, b, weight; directed as found)."""
    h = hits.copy()
    h["sq"] = h["query"].map(species_of)
    h["st"] = h["target"].map(species_of)
    h = h.dropna(subset=["sq", "st"])
    ok = h[h.evalue <= E_HOMOLOGY]
    same = _top_per_query(ok[ok.sq == ok.st], TOP_SAME)
    cross = _top_per_query(ok[ok.sq != ok.st], TOP_CROSS)
    out = {
        "homology": same[["query", "target", "fident"]].set_axis(["a", "b", "weight"], axis=1),
        "homology_x": cross[["query", "target", "fident"]].set_axis(["a", "b", "weight"], axis=1),
    }
    orth = h[(h.sq != h.st) & (h.evalue <= E_ORTHOLOG) & (h.qcov >= COV_ORTHOLOG) & (h.tcov >= COV_ORTHOLOG)]
    best = (
        orth.sort_values(["query", "st", "bits"], ascending=[True, True, False], kind="stable")
        .groupby(["query", "st"], sort=False)
        .head(1)
    )
    # reciprocal: target's best hit in the query's species is the query
    rec = best.merge(
        best[["query", "target"]].rename(columns={"query": "target", "target": "query"}),
        on=["query", "target"],
    )
    out["ortholog"] = rec[["query", "target", "fident"]].set_axis(["a", "b", "weight"], axis=1)
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    run_search(a.threads)


if __name__ == "__main__":
    main()
