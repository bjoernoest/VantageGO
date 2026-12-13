"""STRING graph variants for the K7 controls, built per STRING genome over the frozen protein index.

    python -m cafa5ctrl.graphs --summary          # build every variant once, check 'full' against the frozen builder, write
                                                  # reports/cafa5ctrl/graph_variants.tsv (edges, proteins with an edge)

Every variant returns what ``cafa5.string_net.build_graphs`` returns, ``(combined, experimental, stats)``: symmetric float32
(n x n) matrices with weights in [0, 1]. The combined graph keeps edges with a score of at least ``min_score`` (400, as frozen), the
experimental graph is STRING's experiments channel at the same threshold (the GNN builds its shared-partner relation from it).

* ``ref``     the frozen builder itself (``cafa5.string_net.build_graphs``), unchanged.
* ``full``    the same graphs rebuilt here (``--summary`` checks that they equal ``ref``).
* ``empty``   no edge in either graph: the GNN's architecture and training without a network.
* ``rewired`` per genome, both graphs rewired at random by stub matching: every protein keeps its degree (up to the few edges that
  would become self-loops or duplicates after ``REPAIR_ROUNDS`` rounds of re-pairing), the edge weights are shuffled within the genome.
  Keeps how connected each protein is and destroys who it is connected to.
* ``clean``   combined score recomputed without STRING's database and text-mining channels (noisy-OR of neighbourhood, fusion,
  co-occurrence, co-expression and experiments, as ``cafa5ext.dgg``'s ``clean``; STRING's prior correction is not applied), same
  threshold; experimental graph unchanged.
* ``randrm``  per genome, as many edges of the full combined graph kept at random as ``clean`` keeps, weights unchanged; experimental
  graph unchanged. ``full - clean`` mixes "these edges" with "fewer edges"; ``randrm - clean`` keeps the count and changes which.

Pairs are counted once, as in the frozen builder: rows that map to the same pair of accessions (two STRING ids) add their weights,
capped at 1.
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import scipy.sparse as sp

log = logging.getLogger(__name__)
VARIANTS = ("ref", "full", "empty", "rewired", "clean", "randrm")
CLEAN_CHANNELS = ("neighborhood", "fusion", "cooccurence", "coexpression", "experimental")  # STRING's spelling of co-occurrence
REPAIR_ROUNDS = 20
SEED = 0


@dataclass
class Edges:
    """Undirected edges of one graph, each pair once (lo < hi), and the weight of the pair."""

    lo: np.ndarray
    hi: np.ndarray
    w: np.ndarray

    def __len__(self) -> int:
        return len(self.lo)


@dataclass
class Genome:
    taxon: int
    full: Edges
    exp: Edges
    clean: Edges


@dataclass
class Built:
    comb: sp.csr_matrix
    exp: sp.csr_matrix
    stats: dict = field(default_factory=dict)


def clean_weight(links: pd.DataFrame) -> np.ndarray:
    """Noisy-OR of the five non-literature channels, in [0, 1] (``cafa5ext.dgg.string_weights(links, 'clean')``)."""
    miss = np.ones(len(links))
    for c in CLEAN_CHANNELS:
        miss *= 1.0 - links[c].to_numpy(np.float64) / 1000.0
    return 1.0 - miss


def dedupe(a: np.ndarray, b: np.ndarray, w: np.ndarray, n: int) -> Edges:
    """One entry per unordered pair: weights of the same pair added and capped at 1 (the frozen builder's sum_duplicates + min)."""
    if not len(a):
        return Edges(np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.float32))
    lo, hi = np.minimum(a, b).astype(np.int64), np.maximum(a, b).astype(np.int64)
    key = lo * n + hi
    order = np.argsort(key, kind="stable")
    key, w = key[order], w[order].astype(np.float64)
    start = np.r_[0, np.flatnonzero(np.diff(key)) + 1]
    tot = np.add.reduceat(w, start)
    k = key[start]
    return Edges(k // n, k % n, np.minimum(tot, 1.0).astype(np.float32))


def symmetric(parts: list[Edges], n: int) -> sp.csr_matrix:
    if not parts or not sum(len(p) for p in parts):
        return sp.csr_matrix((n, n), dtype=np.float32)
    lo = np.concatenate([p.lo for p in parts])
    hi = np.concatenate([p.hi for p in parts])
    w = np.concatenate([p.w for p in parts]).astype(np.float32)
    m = sp.coo_matrix((np.r_[w, w], (np.r_[lo, hi], np.r_[hi, lo])), shape=(n, n)).tocsr()
    m.sum_duplicates()
    m.data = np.minimum(m.data, 1.0).astype(np.float32)
    return m


def read_genome(taxon: int, acc_idx: dict[str, int], aset: set[str], min_score: int, source=None) -> Genome | None:
    """The three edge lists of one STRING genome (None if its files are missing)."""
    if source is None:
        from cafa5 import string_net as source
    f = source.STRING_DIR / f"{taxon}.protein.links.detailed.{source.VERSION}.txt.gz"
    if not f.exists():
        return None
    n = len(acc_idx)
    sid2acc = source.read_aliases(taxon, aset)
    links = pd.read_csv(f, sep=" ", usecols=["protein1", "protein2", "combined_score", *CLEAN_CHANNELS])
    links = links[links.protein1 < links.protein2]
    a = links.protein1.map(sid2acc).map(acc_idx)
    b = links.protein2.map(sid2acc).map(acc_idx)
    ok = (a.notna() & b.notna() & (a != b)).to_numpy()
    a = a.to_numpy()[ok].astype(np.int64) if ok.any() else np.zeros(0, np.int64)
    b = b.to_numpy()[ok].astype(np.int64) if ok.any() else np.zeros(0, np.int64)
    comb = links.combined_score.to_numpy()[ok]
    expc = links.experimental.to_numpy()[ok]
    cw = clean_weight(links)[ok]
    s_full, s_exp, s_clean = comb >= min_score, expc >= min_score, cw * 1000 >= min_score - 1e-3
    return Genome(
        taxon,
        dedupe(a[s_full], b[s_full], (comb[s_full] / 1000).astype(np.float32), n),
        dedupe(a[s_exp], b[s_exp], (expc[s_exp] / 1000).astype(np.float32), n),
        dedupe(a[s_clean], b[s_clean], cw[s_clean].astype(np.float32), n),
    )


def rewire(e: Edges, rng: np.random.Generator, n: int, rounds: int = REPAIR_ROUNDS) -> tuple[Edges, int]:
    """Degree-preserving random graph by stub matching inside one genome; weights shuffled. Returns (edges, edges lost)."""
    m = len(e)
    if m < 2:
        return e, 0
    stubs = rng.permutation(np.r_[e.lo, e.hi])
    a, b = stubs[:m], stubs[m:]
    taken = np.zeros(0, dtype=np.int64)  # pairs placed in earlier rounds (sorted)
    keep_lo, keep_hi = [], []
    for _ in range(rounds + 1):
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        key = lo * n + hi
        _, first = np.unique(key, return_index=True)  # first occurrence of each pair in this round
        acc = np.zeros(len(key), dtype=bool)
        acc[first] = True
        acc &= (lo != hi) & ~np.isin(key, taken, assume_unique=False)
        keep_lo.append(lo[acc])
        keep_hi.append(hi[acc])
        taken = np.union1d(taken, key[acc])
        rest = np.r_[a[~acc], b[~acc]]
        if len(rest) < 2:
            break
        rest = rng.permutation(rest)
        h = len(rest) // 2
        a, b = rest[:h], rest[h : 2 * h]
    lo, hi = np.concatenate(keep_lo), np.concatenate(keep_hi)
    w = rng.permutation(e.w)[: len(lo)]
    return Edges(lo, hi, w.astype(np.float32)), m - len(lo)


def subsample(e: Edges, k: int, rng: np.random.Generator) -> Edges:
    if k >= len(e):
        return e
    keep = np.sort(rng.choice(len(e), size=k, replace=False))
    return Edges(e.lo[keep], e.hi[keep], e.w[keep])


def build_variant(variant: str, accessions: list[str], taxa: list[int], min_score: int = 400, seed: int = SEED, source=None):
    """Drop-in replacement for ``cafa5.string_net.build_graphs`` that returns the graphs of ``variant``."""
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}, not {variant!r}")
    n = len(accessions)
    if variant == "ref":
        from cafa5 import string_net

        return (source or string_net).build_graphs(accessions, taxa, min_score)
    if variant == "empty":
        z = sp.csr_matrix((n, n), dtype=np.float32)
        return z, z.copy(), {"variant": "empty"}
    acc_idx = {a: i for i, a in enumerate(accessions)}
    aset = set(acc_idx)
    rng = np.random.default_rng(seed)
    comb_parts, exp_parts, stats = [], [], {}
    lost = {"comb": 0, "exp": 0}
    for t in taxa:
        g = read_genome(t, acc_idx, aset, min_score, source)
        if g is None:
            stats[t] = "missing"
            continue
        if variant == "full":
            c, x = g.full, g.exp
        elif variant == "clean":
            c, x = g.clean, g.exp
        elif variant == "randrm":
            c, x = subsample(g.full, len(g.clean), rng), g.exp
        else:  # rewired
            c, lc = rewire(g.full, rng, n)
            x, lx = rewire(g.exp, rng, n)
            lost["comb"] += lc
            lost["exp"] += lx
        comb_parts.append(c)
        exp_parts.append(x)
        stats[t] = {"full": len(g.full), "clean": len(g.clean), "exp": len(g.exp), "kept": len(c)}
    if variant == "rewired":
        stats["lost"] = lost
        log.info("rewired: %d combined and %d experimental edges could not be placed (self-loops / duplicates)", lost["comb"], lost["exp"])
    return symmetric(comb_parts, n), symmetric(exp_parts, n), stats


def describe(name: str, comb: sp.csr_matrix, exp: sp.csr_matrix, ev_rows: np.ndarray) -> dict:
    deg = np.diff(comb.indptr)
    return {"variant": name, "combined_edges": comb.nnz // 2, "experimental_edges": exp.nnz // 2,
            "combined_weight_sum": float(comb.data.sum()) / 2, "proteins_with_edge": int((deg > 0).sum()),
            "evaluation_proteins_with_edge": int((deg[ev_rows] > 0).sum()), "evaluation_proteins": len(ev_rows),
            "mean_degree_with_edge": float(deg[deg > 0].mean()) if (deg > 0).any() else 0.0}  # fmt: skip


def same_graph(a: sp.csr_matrix, b: sp.csr_matrix, tol: float = 1e-6) -> bool:
    """Same edges and the same weights up to float32 rounding (the frozen builder adds duplicates in float32, this module in float64)."""
    if a.shape != b.shape:
        return False
    d = (a - b).tocsr()
    pattern = (a != 0).astype(np.int8) - (b != 0).astype(np.int8)
    return pattern.count_nonzero() == 0 and (not d.nnz or float(np.abs(d.data).max()) <= tol)


def degree_check(a: sp.csr_matrix, b: sp.csr_matrix) -> float:
    """Share of proteins whose degree differs between two graphs (rewired against full: should be close to 0)."""
    da, db = np.diff(a.indptr), np.diff(b.indptr)
    return float(np.mean(da != db))


def main(argv: list[str] | None = None) -> int:
    from cafa5.data import PROCESSED
    from cafa5.naive import eval_proteins
    from cafa5.string_net import choose_taxa, protein_taxa
    from cafa5ctrl import REPORTS

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summary", action="store_true", help="build every variant and write graph_variants.tsv")
    ap.add_argument("--min-proteins", type=int, default=200)
    a = ap.parse_args(argv)
    if not a.summary:
        ap.print_help()
        return 0
    proteins = pd.read_parquet(PROCESSED / "proteins.parquet")
    accs = proteins.accession.tolist()
    taxa, _ = choose_taxa(protein_taxa(), a.min_proteins)
    row = {p: i for i, p in enumerate(accs)}
    ev_rows = np.array([row[p] for p in eval_proteins() if p in row], dtype=np.int64)
    rows, built = [], {}
    for v in ("ref", "full", "clean", "randrm", "rewired"):
        comb, exp, _ = build_variant(v, accs, taxa)
        built[v] = (comb, exp)
        rows.append(describe(v, comb, exp, ev_rows))
        log.info("%s", rows[-1])
    rows.append(describe("empty", *build_variant("empty", accs, taxa)[:2], ev_rows))
    out = pd.DataFrame(rows)
    rc, fc = built["ref"][0], built["full"][0]
    same = same_graph(rc, fc) and same_graph(built["ref"][1], built["full"][1])
    out["equals_frozen_graph"] = [True, same, None, None, None, None]
    out["degree_changed_share"] = [None, None, None, None, degree_check(built["rewired"][0], fc), None]
    REPORTS.mkdir(parents=True, exist_ok=True)
    out.to_csv(REPORTS / "graph_variants.tsv", sep="\t", index=False)
    print(out.to_string(index=False))
    if not same:
        print("WARNING: the graphs rebuilt here differ from cafa5.string_net.build_graphs: the controls would not be comparable")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
