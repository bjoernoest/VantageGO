"""Why a model predicts a term: per-prediction explanations for the CAFA5 components, the STRING GNN, the zero-shot link
predictor and the stacker.

    python -m cafa5stack.extensions.explain cases [--proteins P1,P2] [--sample 200] [--top 5] [--ref stack_all]   # CPU
    python -m cafa5stack.extensions.explain exact [--blast] [--threads 16]                                      # CPU
    python -m cafa5stack.extensions.explain gnn [--seeds 3] [--device cuda] [--save-models | --replay] [--smoke]   # GPU
    python -m cafa5stack.extensions.explain gnn --replay --channels --faithfulness                             # GPU (explain_faith)
    python -m cafa5stack.extensions.explain zero-shot [--save-models | --replay] -- --run-id v3 --seeds 0,1,2 ...  # GPU
    python -m cafa5stack.extensions.explain stacker [--refit] [--contrib-sample 2000] [--contrib-top 20]        # CPU, 160 GB
    python -m cafa5stack.extensions.explain report [--mark-truth]                                               # CPU

**Cases.** A case is (evaluation protein, aspect, GO term). ``cases`` picks them without reading the ground truth: proteins
given by hand (``--proteins``) and/or a random sample of evaluation proteins that have a STRING network (``--sample``, seed
0), and for each protein and aspect the ``--top`` highest-scoring terms of a reference prediction file (default the best
system so far, ``reports/cafa5stack/stack_all``) among terms with information accretion >= ``--min-ia`` (terms near the
root carry no information). Every later stage explains the same cases.

**How each model is explained.**

| model                          | what is reported                                                             | exact? |
|--------------------------------|------------------------------------------------------------------------------|--------|
| label propagation (``net_full``) | every neighbour that carries the term, with its weight w / (sum w + 1), halved for the mean of the two relations | yes: the parts sum to the score |
| kNN (k = 3)                    | the three nearest training proteins (ProtT5 cosine), their weights, whether each carries the term | yes |
| BLAST (MMseqs2, ``--blast``)   | the hits that carry the term and their identity; the best one sets the score | yes |
| GNN, zero-shot                 | logit = base + sequence + network (message passing) + network (neighbour labels); per neighbour, both network parts | label part exact; message passing by integrated gradients, error reported |
| stacker                        | the term the propagated score comes from; per component, the drop in the stacker's probability when that component's score for the term is removed | yes (counterfactual) |
| stacker (log-odds)             | the stacker's log-odds split over components, agreement, term and protein features (TreeSHAP, ``tree_shap``: exact Shapley values; the tree path attribution of ``tree_contrib`` beside it); per case and summed over the top terms of a sample of evaluation proteins by training count | yes: the parts sum to the log-odds |

**GNN and zero-shot.** Message passing reaches protein i only through i's own edges (row i of each relation's normalised
adjacency), in every layer. With all of them scaled by m = 0, i receives no message in any layer, and its logit is the
same model's sequence-only logit. Integrated gradients over a mask on row i (0 to 1, ``--steps`` midpoints) therefore
split the whole message-passing effect over i's direct neighbours, including what reaches i through their own
neighbours: a two-hop path is credited to the neighbour it passes through. The neighbour-label (guilt-by-association) term
is linear in the same weights and is split exactly. The forward runs on i's ego graph (two hops for two layers; rows of
nodes within one hop are complete), which gives the full-graph output; the difference is reported. Per case two
faithfulness checks: completeness (attributions against the logit difference) and deletion (the logit drop when the three
neighbours with the largest contribution are removed, against three random neighbours, mean of 10 draws). Every seed is
explained; the report averages them and gives the rank agreement between seeds. For the zero-shot model also the term
side: the prior, the term bias, which of the four protein facets carries the score, the three nearest trained terms by
term vector, and the tail group (zero / rare / known). Zero-shot scores are explained before calibration.

**Retraining.** The frozen runs saved no model weights. ``gnn`` reruns the frozen ``cafa5.gnn.main`` unchanged (data,
settings, seeds) with three hooks: every trained model is explained (saved with ``--save-models``; ``--replay`` loads the
saved weights instead of training), the evaluation is switched off, and its outputs go to
``reports/cafa5stack_ext/explain/retrained/``. The report compares the retrained predictions with the frozen file (no
ground truth). ``zero-shot`` does the same for ``zero_shot --final`` (forced to ``--final-variant raw``, outputs
redirected). ``stacker --refit`` refits the final per-aspect models from the saved out-of-fold scores with the settings
of ``cafa5stack.run fit`` (same features, rows, seed: the same model) and checks them against ``stack_all``.

**STRING channels.** Each STRING edge of a case protein gets its seven channel scores from the detailed links file. A
channel's share of an edge is its share of the summed evidence -log(1 - s/1000), the noisy-OR without STRING's prior
correction (an approximation). The report sums the positive network contributions per channel; text mining and curated
databases can echo existing GO annotations. The shared-partner relation is its own category. ``gnn --channels``
(``explain_faith``) replaces the approximation by integrated gradients over the channel scores themselves, and
``gnn --faithfulness`` adds deletion curves against GNNExplainer and baselines and the model-randomisation test.

**Ground truth.** No stage reads it, except ``report --mark-truth``: it marks whether each case term is in the protein's
propagated ground truth and in which setting, and logs one line in ``reports/cafa5/final_runs.log``. Explanations select
nothing.

Outputs: ``data_cafa5stack/ext/explain/`` (per-seed tables, saved models) and ``reports/cafa5stack_ext/explain/``
(``cases.tsv``, ``neighbours.tsv``, ``summary.tsv``, ``REPORT.md``). Tables over 10 MB are written gzipped.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import gzip
import json
import logging
import pickle
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from cafa5stack.extensions import ASPECTS, DATA, REPORTS

log = logging.getLogger(__name__)
OUT = DATA / "explain"
REP = REPORTS / "explain"
MAX_BYTES = 10_000_000  # tracked tables up to 10 MB; larger ones are written gzipped
CHANNELS = ("neighborhood", "fusion", "cooccurence", "coexpression", "experimental", "database", "textmining")
RELATIONS = ("string", "profile")  # order of the relation list in cafa5.gnn, cafa5.net (net_full) and zero_shot
PROFILE_CATEGORY = "shared partners"
DELETE_K = 3
RANDOM_DRAWS = 10


# ================================================================================================== small helpers
def git_commit() -> str:
    from cafa5 import ROOT

    try:
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False)
    except OSError:
        return "unknown"
    return r.stdout.strip() or "unknown"


def existing(path: Path) -> Path | None:
    """``path`` or ``path.gz``, whichever exists."""
    for p in (path, path.with_name(path.name + ".gz")):
        if p.exists():
            return p
    return None


def write_table(df: pd.DataFrame, path: Path, max_bytes: int = MAX_BYTES) -> Path:
    """TSV at ``path``, or ``path.gz`` when the plain file would exceed ``max_bytes``; the other variant is removed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = df.to_csv(sep="\t", index=False).encode()
    gz = path.with_name(path.name + ".gz")
    if len(text) > max_bytes:
        with gzip.open(gz, "wb") as f:
            f.write(text)
        path.unlink(missing_ok=True)
        return gz
    path.write_bytes(text)
    gz.unlink(missing_ok=True)
    return path


def read_table(path: Path) -> pd.DataFrame | None:
    p = existing(path)
    return None if p is None else pd.read_csv(p, sep="\t", dtype={"protein": str, "neighbour": str, "term": str})


def go_names(obo: Path) -> dict[str, str]:
    """GO id -> name from an OBO file (alt ids included)."""
    out: dict[str, str] = {}
    cur, alts, name = None, [], ""
    opener = gzip.open if str(obo).endswith(".gz") else open
    with opener(obo, "rt") as f:
        for line in f:
            line = line.strip()
            if line.startswith("[") and line.endswith("]"):
                if cur:
                    for t in [cur, *alts]:
                        out[t] = name
                cur, alts, name = None, [], ""
            elif line.startswith("id: "):
                cur = line[4:]
            elif line.startswith("name: "):
                name = line[6:]
            elif line.startswith("alt_id: "):
                alts.append(line[8:])
    if cur:
        for t in [cur, *alts]:
            out[t] = name
    return out


def drop_diagonal(a: sp.csr_matrix) -> sp.csr_matrix:
    a = (a - sp.diags(a.diagonal())).tocsr()
    a.eliminate_zeros()
    return a


def normalised_relations(comb: sp.csr_matrix, prof: sp.csr_matrix) -> list[sp.csr_matrix]:
    """The two relations as cafa5.gnn, cafa5.net (net_full) and zero_shot use them: E45c rows w / (sum w + 1)."""
    from cafa5.net import shrink_normalise

    return [shrink_normalise(comb, 1.0).tocsr(), shrink_normalise(prof, 1.0).tocsr()]


def row_entries(a: sp.csr_matrix, i: int) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = a.indptr[i], a.indptr[i + 1]
    j, w = a.indices[lo:hi].astype(np.int64), a.data[lo:hi].astype(np.float64)
    keep = (j != i) & (w != 0)
    return j[keep], w[keep]


def concentration(values: np.ndarray, share: float) -> int:
    """Smallest number of entries whose absolute values reach ``share`` of the absolute total (0 when all are zero)."""
    v = np.sort(np.abs(np.asarray(values, dtype=np.float64)))[::-1]
    tot = v.sum()
    if tot <= 0:
        return 0
    return int(np.searchsorted(np.cumsum(v), share * tot - 1e-12) + 1)


def channel_shares(row: pd.Series | dict) -> dict[str, float]:
    """Share of each STRING channel in an edge's summed evidence -log(1 - s/1000) (noisy-OR, no prior correction)."""
    ev = {c: -np.log1p(-min(float(row.get(c, 0.0) or 0.0), 999.0) / 1000.0) for c in CHANNELS}
    tot = sum(ev.values())
    if tot <= 0:
        return {c: 0.0 for c in CHANNELS}
    return {c: ev[c] / tot for c in CHANNELS}


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    ra, rb = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
    return float(np.corrcoef(ra, rb)[0, 1])


# ================================================================================================== cases
def ref_dir(name: str) -> Path:
    from cafa5 import REPORTS as R5
    from cafa5 import ROOT
    from cafa5stack import REPORTS as RS

    known = {"stack_all": RS / "stack_all", "stack": RS / "stack", "gnn": R5 / "gnn" / "gnn_string",
             "mlp": R5 / "mlp" / "mlp_prott5_taxon", "net": R5 / "net" / "net_full", "ext_plus": REPORTS / "ext_plus"}  # fmt: skip
    if name in known:
        return known[name]
    p = Path(name)
    return p if p.is_absolute() else ROOT / p


def select_terms(scores: np.ndarray, ia: np.ndarray, top: int, min_ia: float) -> list[int]:
    """Indices of the ``top`` highest scores among terms with IA >= ``min_ia`` (ties: higher IA first)."""
    scores, ia = np.asarray(scores, dtype=np.float64), np.asarray(ia, dtype=np.float64)
    ok = np.flatnonzero((scores > 0) & (ia >= min_ia))
    order = ok[np.lexsort((-ia[ok], -scores[ok]))]
    return order[:top].tolist()


def choose_proteins(eval_acc: list[str], network: set[str], explicit: list[str], sample: int, seed: int,
                    network_only: bool = True) -> list[str]:  # fmt: skip
    """``explicit`` (in the given order) plus a seeded random sample of the other evaluation proteins."""
    pool = sorted(set(eval_acc) - set(explicit))
    if network_only:
        pool = [p for p in pool if p in network]
    n = min(sample, len(pool))
    pick = np.sort(np.random.default_rng(seed).choice(len(pool), size=n, replace=False)) if n > 0 else []
    return list(explicit) + [pool[i] for i in pick]


def case_table(proteins: list[str], pred: dict[str, sp.csr_matrix], terms: dict[str, list[str]], ia: dict[str, np.ndarray],
               names: dict[str, str], aspects: tuple[str, ...], top: int, min_ia: float, has_net: dict[str, bool]) -> pd.DataFrame:  # fmt: skip
    rows = []
    for i, p in enumerate(proteins):
        for asp in aspects:
            s = np.asarray(pred[asp][i].todense()).ravel()
            for rank, t in enumerate(select_terms(s, ia[asp], top, min_ia), start=1):
                rows.append({"protein": p, "aspect": asp, "term": terms[asp][t], "name": names.get(terms[asp][t], ""),
                             "rank": rank, "ref_score": float(s[t]), "ia": float(ia[asp][t]),
                             "has_network": bool(has_net.get(p, False))})  # fmt: skip
    df = pd.DataFrame(rows, columns=["protein", "aspect", "term", "name", "rank", "ref_score", "ia", "has_network"])
    df.insert(0, "case_id", np.arange(len(df)))
    return df


def run_cases(a) -> pd.DataFrame:
    from cafa5 import EVAL
    from cafa5.naive import eval_proteins
    from cafa5stack import metrics
    from cafa5stack.oof import load_ctx, load_graphs, tsv_to_sparse

    ctx = load_ctx()
    ontos = metrics.load_ontologies(EVAL / "go-basic.obo", EVAL / "IA_t0.tsv")
    comb, _, _ = load_graphs(ctx)
    deg = np.diff(comb.indptr)
    evp = [p for p in eval_proteins() if p in ctx.row]
    network = {p for p in evp if deg[ctx.row[p]] > 0}
    explicit = [p for p in (a.proteins.split(",") if a.proteins else []) if p]
    missing = [p for p in explicit if p not in ctx.row]
    if missing:
        log.warning("not in the protein index (left out): %s", ", ".join(missing))
    explicit = [p for p in explicit if p in ctx.row]
    proteins = choose_proteins(evp, network, explicit, a.sample, a.seed, not a.all_proteins)
    ref = ref_dir(a.ref) / "predictions.tsv"
    if not ref.exists():
        raise SystemExit(f"no reference predictions at {ref} (pick another with --ref)")
    log.info("reading %s for %d proteins", ref, len(proteins))
    pred = tsv_to_sparse(ref, proteins, ctx.terms)
    names = go_names(EVAL / "go-basic.obo")
    aspects = tuple(x for x in a.aspects.split(",") if x)
    df = case_table(proteins, pred, ctx.terms, {s: ontos[s].ia for s in ASPECTS}, names, aspects, a.top, a.min_ia,
                    {p: bool(deg[ctx.row[p]] > 0) for p in proteins})  # fmt: skip
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "cases.tsv", sep="\t", index=False)
    meta = {"created": dt.datetime.now().isoformat(timespec="seconds"), "commit": git_commit(), "ref": str(ref),
            "proteins": len(proteins), "explicit": explicit, "sample": a.sample, "seed": a.seed, "top": a.top,
            "min_ia": a.min_ia, "aspects": list(aspects), "network_only": not a.all_proteins, "cases": len(df),
            "ground_truth_read": False}  # fmt: skip
    (OUT / "cases.json").write_text(json.dumps(meta, indent=1) + "\n")
    log.info("%d cases for %d proteins written to %s (no ground truth read)", len(df), len(proteins), OUT / "cases.tsv")
    return df


def load_cases() -> pd.DataFrame:
    f = OUT / "cases.tsv"
    if not f.exists():
        raise SystemExit(f"{f} missing: run `python -m cafa5stack.extensions.explain cases` first")
    return pd.read_csv(f, sep="\t", dtype={"protein": str, "term": str})


# ================================================================================================== exact components
def net_case(adjs: list[sp.csr_matrix], y_csc: sp.csc_matrix, i: int, t: int) -> tuple[list[dict], dict]:
    """Label propagation ``net_full`` for protein row ``i`` and term column ``t``: the carrying neighbours and their parts.

    score = mean over the relations of sum_j A_r[i, j] y[j, t] (self excluded), so neighbour j of relation r adds
    A_r[i, j] / len(adjs) when it carries the term. ``y_csc``: the aspect's labels as CSC (column access)."""
    lo, hi = y_csc.indptr[t], y_csc.indptr[t + 1]
    carriers = set(y_csc.indices[lo:hi][y_csc.data[lo:hi] > 0].tolist())
    rows, deg = [], {}
    for r, a in enumerate(adjs):
        j, w = row_entries(a, i)
        deg[RELATIONS[r]] = len(j)
        for jj, ww in zip(j, w, strict=True):
            if int(jj) in carriers:
                rows.append({"relation": RELATIONS[r], "j": int(jj), "weight": float(ww), "contribution": float(ww) / len(adjs)})
    score = float(sum(r["contribution"] for r in rows))
    return rows, {"score": score, "carriers": len({r["j"] for r in rows}), **{f"degree_{k}": v for k, v in deg.items()}}


def knn_neighbours(xref: np.ndarray, ref_rows: np.ndarray, q_vec: np.ndarray, k: int = 3) -> list[tuple[int, float, float]]:
    """As ``cafa5stack.oof.knn_scores``: the ``k`` nearest reference rows by cosine (row, cosine, weight), weights clipped at
    0 and normalised; ``xref`` = the normalised embeddings of ``ref_rows``."""
    sims = xref @ q_vec
    nb = np.argpartition(-sims, k - 1)[:k]
    w = np.clip(sims[nb], 0, None)
    w = w / max(float(w.sum()), 1e-9)
    order = np.argsort(-sims[nb], kind="stable")
    return [(int(ref_rows[nb[o]]), float(sims[nb[o]]), float(w[o])) for o in order]


def knn_case(neigh: list[tuple[int, float, float]], y_csc: sp.csc_matrix, q: int, t: int) -> tuple[list[dict], float]:
    """The kNN score of term column ``t``: the summed weights of the neighbours that carry it."""
    lo, hi = y_csc.indptr[t], y_csc.indptr[t + 1]
    carriers = set(y_csc.indices[lo:hi][y_csc.data[lo:hi] > 0].tolist())
    rows, score = [], 0.0
    for j, cos, w in neigh:
        carry = j in carriers
        rows.append({"j": j, "cosine": cos, "weight": w, "carries": carry, "contribution": w if carry else 0.0, "self": j == q})
        score += w if carry else 0.0
    return rows, score


def blast_hits(ctx, query_acc: list[str], threads: int, max_hits: int = 10) -> tuple[pd.DataFrame, np.ndarray]:
    """MMseqs2 search of ``query_acc`` against the labelled training proteins exactly as ``cafa5stack.oof.blast_scores``."""
    import shutil

    from cafa5 import RAW
    from cafa5ext.homologs import read_fasta

    if shutil.which("mmseqs") is None:
        raise SystemExit("mmseqs is not on the PATH (conda install -c bioconda mmseqs2), or leave out --blast")
    seqs = read_fasta(RAW / "kaggle" / "train_sequences.fasta") | read_fasta(RAW / "kaggle" / "testsuperset.fasta")
    labelled = np.zeros(len(ctx.proteins), dtype=bool)
    for asp in ASPECTS:
        labelled |= ctx.labelled(asp)
    db_rows = np.flatnonzero(ctx.proteins.is_train.to_numpy() & labelled)
    db_acc = ctx.proteins.accession.to_numpy()[db_rows]
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUT) as td:
        td = Path(td)
        for name, ids in (("query", query_acc), ("target", list(db_acc))):
            with open(td / f"{name}.fa", "w") as f:
                f.writelines(f">{a}\n{seqs[a]}\n" for a in ids if a in seqs)
        subprocess.run(["mmseqs", "easy-search", str(td / "query.fa"), str(td / "target.fa"), str(td / "hits.m8"), str(td / "tmp"),
                        "--format-output", "query,target,pident,bits", "-e", "1e-3", "--threads", str(threads), "-v", "1"],
                       check=True)  # fmt: skip
        hits = pd.read_csv(td / "hits.m8", sep="\t", header=None, names=["q", "t", "pid", "bits"], dtype={"q": str, "t": str})
    hits = hits[hits.q != hits.t].sort_values(["q", "bits"], ascending=[True, False]).groupby("q").head(max_hits)
    scale = 100.0 if len(hits) and hits.pid.max() > 1.0 else 1.0
    hits = hits.assign(identity=np.clip(hits.pid.to_numpy(np.float64) / scale, 0, 1))
    return hits, db_rows


def string_channels(ctx, pairs: pd.DataFrame, min_proteins: int = 200) -> pd.DataFrame:
    """Channel scores of the STRING edges in ``pairs`` (columns i, j: protein rows), from the detailed links files of the
    genomes of the ``i`` proteins. Missing files or edges give no row."""
    from cafa5 import string_species
    from cafa5.string_net import STRING_DIR, VERSION, choose_taxa, protein_taxa, read_aliases

    if pairs.empty:
        return pd.DataFrame(columns=["i", "j", *CHANNELS, "combined_score"])
    ptax = protein_taxa()
    chosen, _ = choose_taxa(ptax, min_proteins)
    chosen = set(int(t) for t in chosen)
    mapper = string_species.load_mapper(STRING_DIR, VERSION)
    taxa = ptax.taxon.to_numpy()
    acc = ctx.proteins.accession.to_numpy()
    genome_of: dict[int, list[int]] = {}
    for i in pairs.i.unique():
        t = int(taxa[i])
        cands = mapper.candidates(t) if mapper is not None else [t]
        genome_of[int(i)] = [g for g in cands if g in chosen]
    want = {(min(i, j), max(i, j)) for i, j in zip(pairs.i, pairs.j, strict=True)}
    by_genome: dict[int, set[int]] = {}
    for (i, j) in want:
        for g in genome_of.get(i, []) or genome_of.get(j, []):
            by_genome.setdefault(g, set()).update((i, j))
    parts = []
    for g, rows_g in sorted(by_genome.items()):
        f = STRING_DIR / f"{g}.protein.links.detailed.{VERSION}.txt.gz"
        if not f.exists():
            log.warning("no STRING file %s: channels of %d proteins missing", f.name, len(rows_g))
            continue
        accs = {acc[r] for r in rows_g}
        sid2acc = read_aliases(g, accs)
        row_of = {a: int(ctx.row[a]) for a in accs}
        sid2row = {s: row_of[a] for s, a in sid2acc.items() if a in row_of}
        links = pd.read_csv(f, sep=" ")
        links = links[links.protein1.isin(sid2row) & links.protein2.isin(sid2row)]
        if links.empty:
            continue
        r1, r2 = links.protein1.map(sid2row).to_numpy(np.int64), links.protein2.map(sid2row).to_numpy(np.int64)
        df = links[list(CHANNELS) + ["combined_score"]].copy()
        df.insert(0, "i", np.minimum(r1, r2))
        df.insert(1, "j", np.maximum(r1, r2))
        df = df[[(a, b) in want for a, b in zip(df.i, df.j, strict=True)]]
        parts.append(df)
    if not parts:
        return pd.DataFrame(columns=["i", "j", *CHANNELS, "combined_score"])
    out = pd.concat(parts).groupby(["i", "j"], as_index=False).max()  # a pair under two STRING ids: the stronger evidence
    both = pd.concat([out, out.rename(columns={"i": "j", "j": "i"})])  # both directions, so lookups by (case protein, neighbour) work
    return both.drop_duplicates(["i", "j"]).reset_index(drop=True)


def run_exact(a) -> None:
    from cafa5stack.oof import embeddings_and_taxa, load_ctx, load_graphs

    cases = load_cases()
    ctx = load_ctx()
    acc = ctx.proteins.accession.to_numpy()
    comb, _, prof = load_graphs(ctx)
    adjs = normalised_relations(comb, prof)
    tcol = {asp: {t: k for k, t in enumerate(ctx.terms[asp])} for asp in ASPECTS}
    train = ctx.proteins.is_train.to_numpy()
    x, _, _ = embeddings_and_taxa(ctx)
    xn = x.astype(np.float32)
    xn /= np.linalg.norm(xn, axis=1, keepdims=True).clip(min=1e-9)
    ycsc = {asp: ctx.labels[asp].tocsc() for asp in ASPECTS}
    net_rows, net_cases, knn_rows, knn_cases = [], [], [], []
    for asp in ASPECTS:
        sub = cases[cases.aspect == asp]
        if sub.empty:
            continue
        ref_rows = np.flatnonzero(train & ctx.labelled(asp))
        xref = xn[ref_rows]
        for prot, g in sub.groupby("protein", sort=False):
            i = ctx.row[prot]
            neigh = knn_neighbours(xref, ref_rows, xn[i])
            for c in g.itertuples():
                t = tcol[asp].get(c.term)
                if t is None:
                    continue
                nr, summ = net_case(adjs, ycsc[asp], i, t)
                net_cases.append({"case_id": c.case_id, **summ})
                net_rows += [{"case_id": c.case_id, "neighbour": acc[r["j"]], **{k: v for k, v in r.items() if k != "j"}} for r in nr]
                kr, ks = knn_case(neigh, ycsc[asp], i, t)
                knn_cases.append({"case_id": c.case_id, "score": ks})
                knn_rows += [{"case_id": c.case_id, "neighbour": acc[r["j"]], **{k: v for k, v in r.items() if k != "j"}} for r in kr]
        del xref
    d = OUT / "exact"
    write_table(pd.DataFrame(net_rows), d / "net.tsv")
    write_table(pd.DataFrame(net_cases), d / "net_cases.tsv")
    write_table(pd.DataFrame(knn_rows), d / "knn.tsv")
    write_table(pd.DataFrame(knn_cases), d / "knn_cases.tsv")
    if a.blast:
        prots = sorted(cases.protein.unique())
        hits, _ = blast_hits(ctx, prots, a.threads)
        brows, bcases = [], []
        for c in cases.itertuples():
            t = tcol[c.aspect].get(c.term)
            h = hits[hits.q == c.protein]
            lo, hi = ycsc[c.aspect].indptr[t], ycsc[c.aspect].indptr[t + 1]
            carriers = set(ycsc[c.aspect].indices[lo:hi].tolist())
            carry = [ctx.row.get(s, -1) in carriers for s in h.t]
            h = h[np.array(carry, dtype=bool)] if len(h) else h
            best = float(h.identity.max()) if len(h) else 0.0
            bcases.append({"case_id": c.case_id, "score": best, "hits_with_term": len(h)})
            brows += [{"case_id": c.case_id, "neighbour": r.t, "identity": float(r.identity), "bits": float(r.bits),
                       "sets_score": bool(np.isclose(r.identity, best))} for r in h.itertuples()]  # fmt: skip
        write_table(pd.DataFrame(brows), d / "blast.tsv")
        write_table(pd.DataFrame(bcases), d / "blast_cases.tsv")
    # STRING channels of every STRING edge of the case proteins (the GNN reads them all, not only the carriers)
    pairs = []
    for p in cases.protein.unique():
        i = ctx.row[p]
        j, _ = row_entries(comb, i)
        pairs += [(i, int(jj)) for jj in j]
    ch = string_channels(ctx, pd.DataFrame(pairs, columns=["i", "j"]), a.min_proteins)
    ch = ch[ch.i.isin([ctx.row[p] for p in cases.protein.unique()])]
    ch = ch.assign(protein=acc[ch.i.to_numpy(np.int64)], neighbour=acc[ch.j.to_numpy(np.int64)]).drop(columns=["i", "j"])
    write_table(ch, d / "channels.tsv")
    (d / "meta.json").write_text(json.dumps({"created": dt.datetime.now().isoformat(timespec="seconds"),
                                             "commit": git_commit(), "cases": int(len(cases)), "blast": bool(a.blast),
                                             "string_edges_with_channels": int(len(ch))}, indent=1) + "\n")  # fmt: skip
    log.info("exact explanations written to %s", d)


# ================================================================================================== GNN / zero-shot engine
class MaskedRow:
    """One relation's adjacency on an ego graph with row ``i`` taken out of the sparse part and scaled by a mask.

    ``mm(h)`` = static @ h, plus for row ``i`` the sum over its entries of mask * w * h[col]. ``owner.mask`` is the mask
    vector shared by all relations; this relation uses ``owner.mask[lo:hi]``."""

    def __init__(self, static, i: int, cols, w, owner, lo: int, hi: int):
        self.static, self.i, self.cols, self.w, self.owner, self.lo, self.hi = static, i, cols, w, owner, lo, hi

    def mm(self, h, orig_mm):
        import torch

        out = orig_mm(self.static, h)
        if self.hi == self.lo:
            return out
        m = self.owner.mask[self.lo : self.hi]
        msg = ((self.w * m)[:, None] * h[self.cols]).sum(0, keepdim=True)
        return out.index_add(0, torch.tensor([self.i], device=h.device), msg)


@contextlib.contextmanager
def masked_sparse_mm():
    """``torch.sparse.mm`` that understands ``MaskedRow`` (the models call ``torch.sparse.mm(adj, h)``)."""
    import torch

    orig = torch.sparse.mm

    def mm(a, b, *args, **kwargs):
        if isinstance(a, MaskedRow):
            return a.mm(b, orig)
        return orig(a, b, *args, **kwargs)

    torch.sparse.mm = mm
    try:
        yield
    finally:
        torch.sparse.mm = orig


def union_pattern(adjs: list[sp.csr_matrix]) -> sp.csr_matrix:
    """Nonzero pattern of the union of the relations (who is a neighbour of whom in any relation)."""
    pattern = None
    for a in adjs:
        b = (a != 0).astype(np.int8)
        pattern = b if pattern is None else (pattern + b)
    return pattern.tocsr()


def ego_nodes(pattern: sp.csr_matrix, i: int, layers: int) -> tuple[np.ndarray, np.ndarray]:
    """(nodes within ``layers`` hops of ``i``, sorted; bool: within ``layers - 1`` hops). Rows of the inner nodes are
    complete inside the ball, so an L-layer forward on the ball gives node i its full-graph output. ``pattern``:
    ``union_pattern(adjs)``."""
    cur = np.array([i], dtype=np.int64)
    inner = cur
    for layer in range(max(layers, 1)):
        nb = np.unique(pattern[cur].indices) if len(cur) else np.array([], dtype=np.int64)
        nxt = np.union1d(cur, nb).astype(np.int64)
        if layer == layers - 1:
            inner = cur
        cur = nxt
    return cur, np.isin(cur, inner)


def to_torch_sparse(m: sp.spmatrix, device):
    import torch

    coo = m.tocoo()
    idx = torch.from_numpy(np.vstack([coo.row, coo.col]).astype(np.int64))
    val = torch.from_numpy(coo.data.astype(np.float32))
    return torch.sparse_coo_tensor(idx, val, coo.shape).coalesce().to(device)


class MaskOwner:
    mask = None


class Ego:
    """Ego graph of protein row ``i`` with row ``i`` of every relation behind a mask."""

    def __init__(self, adjs: list[sp.csr_matrix], i: int, layers: int, device, pattern: sp.csr_matrix | None = None):
        import torch

        self.nodes, inner = ego_nodes(union_pattern(adjs) if pattern is None else pattern, i, layers)
        self.li = int(np.searchsorted(self.nodes, i))
        self.device = device
        self.owner = MaskOwner()
        self.entries = []  # (relation, global neighbour, weight) in mask order
        self.madjs = []
        keep = sp.diags(inner.astype(np.float32))
        lo = 0
        for r, a in enumerate(adjs):
            sub = (keep @ a[self.nodes][:, self.nodes]).tocsr().astype(np.float32)
            s_lo, s_hi = sub.indptr[self.li], sub.indptr[self.li + 1]
            cols, w = sub.indices[s_lo:s_hi].copy(), sub.data[s_lo:s_hi].copy()
            ok = (cols != self.li) & (w != 0)
            cols, w = cols[ok], w[ok]
            static = sub.copy()  # row i without its off-diagonal entries (a self-loop, if any, stays static)
            seg_lo, seg_hi = static.indptr[self.li], static.indptr[self.li + 1]
            seg = static.data[seg_lo:seg_hi]
            seg[static.indices[seg_lo:seg_hi] != self.li] = 0
            static.eliminate_zeros()
            hi = lo + len(cols)
            self.madjs.append(MaskedRow(to_torch_sparse(static, device), self.li,
                                        torch.from_numpy(cols.astype(np.int64)).to(device),
                                        torch.from_numpy(w.astype(np.float32)).to(device), self.owner, lo, hi))  # fmt: skip
            self.entries += [(r, int(self.nodes[c]), float(ww)) for c, ww in zip(cols, w, strict=True)]
            lo = hi
        self.n = lo

    def set_mask(self, values):
        import torch

        self.owner.mask = values if torch.is_tensor(values) else torch.as_tensor(values, dtype=torch.float32, device=self.device)


def integrated_gradients(ego: Ego, logits_fn, steps: int):
    """(attributions n_mask x C, logits at mask 1, logits at mask 0). ``logits_fn()`` runs the forward with the
    current mask and returns the (C,) logits of the case columns (without the neighbour-label term)."""
    import torch

    with torch.no_grad():
        ego.set_mask(torch.ones(ego.n, device=ego.device))
        l1 = logits_fn().detach().cpu().numpy().astype(np.float64)
        ego.set_mask(torch.zeros(ego.n, device=ego.device))
        l0 = logits_fn().detach().cpu().numpy().astype(np.float64)
    if ego.n == 0:
        return np.zeros((0, len(l1))), l1, l0
    total = np.zeros((ego.n, len(l1)))
    for k in range(steps):
        m = torch.full((ego.n,), (k + 0.5) / steps, device=ego.device, requires_grad=True)
        ego.set_mask(m)
        lg = logits_fn()
        for c in range(len(l1)):
            (g,) = torch.autograd.grad(lg[c], m, retain_graph=c < len(l1) - 1, allow_unused=True)
            if g is not None:
                total[:, c] += g.detach().cpu().numpy()
    return total / steps, l1, l0


def masked_logits(ego: Ego, logits_fn, keep: np.ndarray) -> np.ndarray:
    import torch

    with torch.no_grad():
        ego.set_mask(torch.as_tensor(keep.astype(np.float32), device=ego.device))
        return logits_fn().detach().cpu().numpy().astype(np.float64)


def explain_protein(ego: Ego, logits_fn, label_parts: np.ndarray, steps: int, rng) -> dict:
    """Attributions and checks for one protein and its case columns.

    ``label_parts`` (n_mask x C): the exact neighbour-label term per mask entry. Returns per column the logit parts and
    per mask entry the message-passing and label contributions."""
    ig, l1, l0 = integrated_gradients(ego, logits_fn, steps)
    C = len(l1)
    nb = np.array([e[1] for e in ego.entries], dtype=np.int64)
    uniq = np.unique(nb)
    out = {"ig": ig, "l1": l1, "l0": l0, "label": label_parts, "delta_top": np.full(C, np.nan), "delta_random": np.full(C, np.nan)}
    if ego.n == 0:
        return out
    total_by_nb = {}
    for c in range(C):
        tot = pd.Series(ig[:, c] + label_parts[:, c]).groupby(nb).sum()
        total_by_nb[c] = tot
    if len(uniq) > DELETE_K:
        full = l1 + label_parts.sum(axis=0)

        def drop(removed: set) -> np.ndarray:
            keep = np.array([n not in removed for n in nb], dtype=np.float32)
            return full - (masked_logits(ego, logits_fn, keep) + (label_parts * keep[:, None]).sum(axis=0))

        for c in range(C):
            top = set(total_by_nb[c].sort_values(ascending=False).index[:DELETE_K].tolist())
            out["delta_top"][c] = drop(top)[c]
        draws = [set(rng.choice(uniq, size=DELETE_K, replace=False).tolist()) for _ in range(RANDOM_DRAWS)]
        out["delta_random"] = np.mean([drop(d) for d in draws], axis=0)
    return out


class Explainer:
    """Collects explanations from the hooks of the frozen GNN / zero-shot runs."""

    def __init__(self, kind: str, cases: pd.DataFrame | None, steps: int, seed: int = 0, min_count: int = 5, smoke: bool = False):
        from cafa5stack.oof import load_ctx

        self.kind, self.cases, self.steps, self.min_count, self.smoke = kind, cases, steps, min_count, smoke
        self.rng = np.random.default_rng(seed)
        self.ctx = load_ctx()
        self.train = self.ctx.proteins.is_train.to_numpy()
        self.acc = self.ctx.proteins.accession.to_numpy()
        self.summary: list[dict] = []
        self.neighbours: list[dict] = []
        self.done: set = set()
        self.seed_counter = 0
        self.skipped: list[dict] = []
        self._patterns: dict[int, sp.csr_matrix] = {}
        self.extras = None  # explain_faith.Extras (gnn --channels / --faithfulness)

    def pattern(self, data: dict) -> sp.csr_matrix:
        key = id(data["adjs"])
        if key not in self._patterns:
            self._patterns[key] = union_pattern(data["adjs"])
        return self._patterns[key]

    def train_mask(self, data: dict) -> np.ndarray:
        """Which rows carry labels for the neighbour-label term: the training proteins (all rows in the smoke run, whose
        rows are a subset: there the label split is not checked)."""
        n = data["y"].shape[0]
        return self.train if len(self.train) == n else np.ones(n, dtype=bool)

    # ---------------------------------------------------------------- columns
    def gnn_columns(self) -> dict[tuple[str, int], int]:
        """(aspect, term column of the aspect) -> GNN output column, rebuilt as ``cafa5.gnn.main`` builds its terms."""
        out, off = {}, 0
        for asp in ASPECTS:
            counts = np.asarray(self.ctx.labels[asp][np.flatnonzero(self.train)].sum(axis=0)).ravel()
            cols = np.flatnonzero(counts >= self.min_count)
            for k, t in enumerate(cols):
                out[(asp, int(t))] = off + k
            off += len(cols)
        self.n_gnn_cols = off
        return out

    def case_groups(self, data: dict, aspect: str | None) -> dict[int, list[tuple[int, int]]]:
        """protein row -> [(case_id, model column)] for the cases this model can score."""
        tcol = {asp: {t: k for k, t in enumerate(self.ctx.terms[asp])} for asp in ASPECTS}
        if aspect is None:
            colmap = self.gnn_columns()
            if self.n_gnn_cols != data["y"].shape[1]:
                raise SystemExit(f"rebuilt GNN term list has {self.n_gnn_cols} columns, the model {data['y'].shape[1]}")
        else:
            colmap = {(aspect, int(t)): k for k, t in enumerate(np.asarray(data["term_cols"]))}
        groups: dict[int, list[tuple[int, int]]] = {}
        for c in self.cases.itertuples():
            if aspect is not None and c.aspect != aspect:
                continue
            t = tcol[c.aspect].get(c.term)
            col = colmap.get((c.aspect, t)) if t is not None else None
            if col is None:
                self.skipped.append({"case_id": c.case_id, "model": self.kind, "reason": "term not in the model's columns"})
                continue
            groups.setdefault(self.ctx.row[c.protein], []).append((int(c.case_id), int(col)))
        return groups

    # ---------------------------------------------------------------- shared per-protein work
    def label_parts(self, model, data, ego: Ego, cols: list[int], col_aspect: np.ndarray) -> np.ndarray:
        """(n_mask x C) exact neighbour-label term: gamma[r, aspect] * A_r[i, j] * y_train[j, col]."""
        gamma = model.gamma
        gamma = gamma.detach().cpu().numpy() if hasattr(gamma, "detach") else np.asarray(gamma)
        y = data["y"].tocsr()
        js = np.array([e[1] for e in ego.entries], dtype=np.int64)
        if len(js) == 0:
            return np.zeros((0, len(cols)))
        yj = np.asarray(y[js][:, cols].todense(), dtype=np.float64) * self.train_mask(data)[js][:, None]
        out = np.zeros((len(js), len(cols)))
        for k, (r, _, w) in enumerate(ego.entries):
            out[k] = gamma[r, col_aspect[cols]] * w * yj[k]
        return out

    def label_check(self, data, pos: int, ego: Ego, cols: list[int]) -> float:
        """max |sum_j A_r[i, j] y_train[j, col] - z_r[pos, col]| over relations and columns (0 = the split is exact)."""
        y = data["y"].tocsr()
        js = np.array([e[1] for e in ego.entries], dtype=np.int64)
        err = 0.0
        for r, z in enumerate(data["z"]):
            sel = np.array([e[0] == r for e in ego.entries], dtype=bool)
            if sel.any():
                w = np.array([e[2] for e in ego.entries])[sel]
                yj = np.asarray(y[js[sel]][:, cols].todense(), dtype=np.float64) * self.train_mask(data)[js[sel]][:, None]
                mine = (w[:, None] * yj).sum(axis=0)
            else:
                mine = np.zeros(len(cols))
            ref = np.asarray(z[pos][:, cols].todense(), dtype=np.float64).ravel()
            err = max(err, float(np.abs(mine - ref).max()) if len(cols) else 0.0)
        return err

    def record(self, seed: int, groups_row: list[tuple[int, int]], ego: Ego, res: dict, extra: list[dict], check: np.ndarray,
               label_err: float) -> None:  # fmt: skip
        nb = np.array([e[1] for e in ego.entries], dtype=np.int64)
        rel = np.array([RELATIONS[e[0]] for e in ego.entries], dtype=object)
        w = np.array([e[2] for e in ego.entries])
        deg = {r: int((rel == r).sum()) for r in RELATIONS}
        for c, (case_id, _) in enumerate(groups_row):
            mp, lab = (res["ig"][:, c], res["label"][:, c]) if ego.n else (np.zeros(0), np.zeros(0))
            tot_nb = pd.Series(mp + lab).groupby(nb).sum() if ego.n else pd.Series(dtype=float)
            net_mp, net_lab = res["l1"][c] - res["l0"][c], float(lab.sum())
            row = {"case_id": case_id, "model": self.kind, "seed": seed, "logit": res["l1"][c] + net_lab,
                   "logit_no_network": res["l0"][c], "network_mp": net_mp, "network_label": net_lab,
                   "ig_sum": float(mp.sum()), "ig_error": float(mp.sum() - net_mp), "n_neighbours": int(len(np.unique(nb))),
                   "degree_string": deg["string"], "degree_profile": deg["profile"],
                   "n50": concentration(tot_nb.to_numpy(), 0.5), "n80": concentration(tot_nb.to_numpy(), 0.8),
                   "top1_share": float(tot_nb.abs().max() / tot_nb.abs().sum()) if len(tot_nb) and tot_nb.abs().sum() > 0 else np.nan,
                   "delta_top3": res["delta_top"][c], "delta_random3": res["delta_random"][c],
                   "score_check": float(check[c]), "label_check": label_err, **extra[c]}  # fmt: skip
            self.summary.append(row)
            for k in range(ego.n):
                if mp[k] == 0 and lab[k] == 0:
                    continue
                self.neighbours.append({"case_id": case_id, "model": self.kind, "seed": seed,
                                        "neighbour": self.acc[nb[k]] if not self.smoke else str(nb[k]),
                                        "relation": rel[k], "weight": float(w[k]), "mp": float(mp[k]), "label": float(lab[k])})  # fmt: skip

    # ---------------------------------------------------------------- GNN hook
    def explain_gnn(self, model, mctx, data, orig_predict) -> None:
        import torch

        x, tax, _, device = mctx
        seed = self.seed_counter
        self.seed_counter += 1
        model.eval()
        n_rel = len(data["adjs"])
        use = [True] * n_rel
        col_aspect = np.asarray(data["col_aspect"])
        layers = len(model.norm)
        rows_sorted = np.asarray(data["rows"])
        if self.smoke:
            pos_list = np.asarray(data["seeds_pos"])[:2]
            p_ref = orig_predict(model, mctx, data, pos_list)
            groups = {int(rows_sorted[p]): [(-1 - k, int(c)) for k, c in enumerate(np.argsort(-p_ref[n])[:3])]
                      for n, p in enumerate(pos_list)}  # fmt: skip
        else:
            groups = self.case_groups(data, None)
        todo = sorted(groups)
        pos_of = {g: int(np.searchsorted(rows_sorted, g)) for g in todo}
        todo = [g for g in todo if pos_of[g] < len(rows_sorted) and rows_sorted[pos_of[g]] == g]
        if not todo:
            log.warning("no case protein is among the model's rows")
            return
        ref = orig_predict(model, mctx, data, np.array([pos_of[g] for g in todo]))
        with masked_sparse_mm(), torch.enable_grad():
            for n, g in enumerate(todo):
                grp = groups[g]
                cols = [c for _, c in grp]
                ego = Ego(data["adjs"], g, layers, device, self.pattern(data))
                nodes_t = torch.from_numpy(ego.nodes).to(device)
                xs, ts = x[nodes_t], tax[nodes_t]
                cols_t = torch.as_tensor(cols, device=device)

                def make_fn(mdl, xs=xs, ts=ts, ego=ego, cols_t=cols_t):
                    def logits_fn():
                        h = mdl.graph(xs, ts, ego.madjs, use)
                        return mdl.logits(h[ego.li][None], [], use)[0, cols_t]

                    return logits_fn

                logits_fn = make_fn(model)
                lab = self.label_parts(model, data, ego, cols, col_aspect)
                res = explain_protein(ego, logits_fn, lab, self.steps, self.rng)
                logit = res["l1"] + (lab.sum(axis=0) if ego.n else 0.0)
                check = 1.0 / (1.0 + np.exp(-logit)) - ref[n, cols]
                bias = model.out.bias.detach().cpu().numpy()[cols]
                extra = [{"base": float(bias[k]), "sequence": float(res["l0"][k] - bias[k])} for k in range(len(cols))]
                self.record(seed, grp, ego, res, extra, check, self.label_check(data, pos_of[g], ego, cols))
                if self.extras is not None:
                    self.extras.run(seed, g, grp, ego, logits_fn, make_fn, model, lab, res, np.diff(self.pattern(data).indptr),
                                    self.steps, lambda e, f, st: integrated_gradients(e, f, st)[0])  # fmt: skip
                if (n + 1) % 20 == 0:
                    log.info("gnn seed %d: %d of %d proteins explained", seed, n + 1, len(todo))

    # ---------------------------------------------------------------- zero-shot hook
    def explain_zero_shot(self, models, mctx, data, orig_predict, zs) -> None:
        import torch

        models = list(models) if isinstance(models, (list, tuple)) else [models]
        aspect = data["aspect"]
        key = (aspect, tuple(id(m) for m in models))
        if key in self.done:
            return
        groups = self.case_groups(data, aspect)
        rows_sorted = np.asarray(data["rows"])
        todo = [g for g in sorted(groups) if g < len(rows_sorted) and rows_sorted[g] == g]  # rows = arange(N) in prepare()
        if not todo:
            return
        self.done.add(key)
        x, tax, _, device = mctx
        n_rel = len(data["adjs"])
        use = [True] * n_rel
        col_aspect_np = np.asarray(data["col_aspect"])
        counts = np.asarray(data["counts"])
        go_ids = [data["go"].ids[k] for k in np.asarray(data["col_go"])]
        known = np.flatnonzero(counts >= self.min_count)
        for s, m in enumerate(models):
            moved = zs.unpark_model(m, device) if hasattr(zs, "unpark_model") else False  # ensembles park models on the CPU
            m.eval()
            ref = orig_predict([m], mctx, data, np.array(todo))
            with torch.no_grad():
                H = m.terms(zs.in_vocab_vector(data, device))[torch.from_numpy(np.asarray(data["col_go"])).long().to(device)]
                Hn = torch.nn.functional.normalize(H, dim=1)
                prior_all = torch.from_numpy(np.asarray(data["prior"], dtype=np.float32)).to(device)
            layers = len(m.norm)
            with masked_sparse_mm(), torch.enable_grad():
                for n, g in enumerate(todo):
                    grp = groups[g]
                    cols = [c for _, c in grp]
                    cols_t = torch.as_tensor(cols, device=device)
                    Hc, pc = H[cols_t], prior_all[cols_t]
                    ca = torch.from_numpy(col_aspect_np[cols]).to(device)
                    ego = Ego(data["adjs"], g, layers, device, self.pattern(data))
                    nodes_t = torch.from_numpy(ego.nodes).to(device)
                    xs, ts = x[nodes_t], tax[nodes_t]

                    def logits_fn(m=m, xs=xs, ts=ts, ego=ego, Hc=Hc, pc=pc, ca=ca):
                        h = m.graph(xs, ts, ego.madjs, use)
                        return m.logits(h[ego.li][None], [], use, Hc, pc, ca)[0]

                    lab = self.label_parts(m, data, ego, cols, col_aspect_np)
                    res = explain_protein(ego, logits_fn, lab, self.steps, self.rng)
                    logit = res["l1"] + (lab.sum(axis=0) if ego.n else 0.0)
                    check = 1.0 / (1.0 + np.exp(-logit)) - ref[n, cols]
                    with torch.no_grad():
                        ego.set_mask(torch.ones(ego.n, device=device))
                        h_i = m.graph(xs, ts, ego.madjs, use)[ego.li]
                        f = m.facets(h_i[None]).view(m.K, m.d_term)
                        facet_w = torch.softmax(f @ Hc.T / m.d_term**0.5, dim=0).cpu().numpy()  # (K, C)
                        t_bias = m.t_bias(Hc).squeeze(-1).cpu().numpy()
                        sims = (Hn[cols_t] @ Hn[torch.from_numpy(known).to(device)].T).cpu().numpy() if len(known) else None
                    extra = []
                    for k, col in enumerate(cols):
                        near = ""
                        if sims is not None:
                            order = [known[o] for o in np.argsort(-sims[k]) if known[o] != col][:3]
                            near = ",".join(go_ids[o] for o in order)
                        grp_name = "zero" if counts[col] == 0 else ("rare" if counts[col] < self.min_count else "known")
                        extra.append({"base": float(pc[k].item() + t_bias[k]), "prior": float(pc[k].item()), "term_bias": float(t_bias[k]),
                                      "sequence": float(res["l0"][k] - pc[k].item() - t_bias[k]), "tail_group": grp_name,
                                      "train_count": int(counts[col]), "facet": int(np.argmax(facet_w[:, k])),
                                      "facet_weight": float(facet_w[:, k].max()), "nearest_trained": near})  # fmt: skip
                    self.record(s, grp, ego, res, extra, check, self.label_check(data, g, ego, cols))
            if moved:
                zs.park_model(m)

    # ---------------------------------------------------------------- output
    def write(self, out: Path) -> None:
        out.mkdir(parents=True, exist_ok=True)
        summ = pd.DataFrame(self.summary)
        nb = pd.DataFrame(self.neighbours)
        write_table(summ, out / "summary.tsv", max_bytes=10**12)
        nb.to_csv(out / "neighbours.tsv.gz", sep="\t", index=False)  # raw, every neighbour and seed (data folder, not git)
        if self.skipped:
            pd.DataFrame(self.skipped).to_csv(out / "skipped.tsv", sep="\t", index=False)
        checks = {"created": dt.datetime.now().isoformat(timespec="seconds"), "commit": git_commit(), "model": self.kind,
                  "steps": self.steps, "rows": int(len(summ)), "skipped": len(self.skipped)}  # fmt: skip
        if len(summ):
            checks.update({"max_abs_score_check": float(summ.score_check.abs().max()),
                           "max_abs_ig_error": float(summ.ig_error.abs().max()),
                           "median_abs_ig_error": float(summ.ig_error.abs().median()),
                           "max_label_check": float(summ.label_check.max())})  # fmt: skip
        (out / "checks.json").write_text(json.dumps(checks, indent=1) + "\n")
        log.info("%s: %d case rows, %d neighbour rows -> %s; checks %s", self.kind, len(summ), len(nb), out, checks)


# ================================================================================================== hooks around the frozen runs
def model_dir(kind: str) -> Path:
    return OUT / "models" / kind


def no_scoring(pred, out, *args, **kwargs):
    return pd.DataFrame()


def run_gnn(a) -> int:
    """The frozen ``cafa5.gnn.main`` with its models explained (and saved / replayed); nothing is scored."""
    import torch

    import cafa5
    import cafa5.evaluate
    import cafa5.gnn as G
    from cafa5stack.oof import patched

    cases = None if a.smoke else load_cases()
    ex = Explainer("gnn", cases, a.steps, a.seed, a.min_count, smoke=a.smoke)
    if a.channels or a.faithfulness:
        from cafa5stack.extensions import explain_faith as F

        lookup = None
        if a.channels:
            ch = read_table(OUT / "exact" / "channels.tsv")
            if ch is None and not a.smoke:
                raise SystemExit("--channels needs exact/channels.tsv: run `explain exact` first")
            lookup = F.channel_lookup(ch, ex.ctx.row) if ch is not None else {}
        ex.extras = F.Extras(lookup, a.faithfulness, a.faith_proteins, a.gx_epochs, a.sanity_proteins if a.faithfulness else 0,
                             RELATIONS, ex.acc, a.seed)  # fmt: skip
    mdir = model_dir("gnn")
    mdir.mkdir(parents=True, exist_ok=True)
    orig_fit, orig_predict = G.fit, G.predict_rows

    def fit(data, device, seed=0, *args, **kwargs):
        path = mdir / f"seed{seed}.pt"
        if a.replay:
            if not path.exists():
                raise SystemExit(f"--replay: {path} missing (run with --save-models first)")
            v, n_rel = data["y"].shape[1], len(data["adjs"])
            model = G.make_net(data["x"].shape[1], data["n_taxa"], n_rel, v, data["col_aspect"], np.zeros(v, np.float32),
                               d=kwargs.get("d", 512))  # fmt: skip
            model.load_state_dict(torch.load(path, map_location="cpu"))
            model = model.to(device).eval()
            x = torch.from_numpy(data["x"]).to(device).float()
            tax = torch.from_numpy(data["tax"]).to(device)
            adjs = [G.to_torch_sparse(m, device) for m in data["adjs"]]
            log.info("replayed %s", path)
            return model, (x, tax, adjs, device), [(np.nan, np.nan)]
        model, mctx, hist = orig_fit(data, device, seed, *args, **kwargs)
        if a.save_models and not a.smoke:
            torch.save(model.state_dict(), path)
            log.info("saved %s", path)
        return model, mctx, hist

    def predict_rows(model, mctx, data, positions, *args, **kwargs):
        p = orig_predict(model, mctx, data, positions, *args, **kwargs)
        ex.explain_gnn(model, mctx, data, orig_predict)
        return p

    retrained = REP / "retrained"
    with patched(G, fit=fit, predict_rows=predict_rows), patched(cafa5.evaluate, evaluate=no_scoring), patched(cafa5, REPORTS=retrained):
        argv = ["--seeds", str(a.seeds), "--device", a.device, "--name", "gnn_string_explain"] + (["--smoke"] if a.smoke else [])
        rc = G.main(argv)
    flog = retrained / "final_runs.log"  # written by the frozen main although nothing was scored: renamed so it is not read as a look
    if flog.exists():
        with open(retrained / "retrain_runs_not_scored.log", "a") as f:
            f.write(flog.read_text())
        flog.unlink()
    ex.write(OUT / ("smoke_gnn" if a.smoke else "gnn"))
    if ex.extras is not None:
        ex.extras.write(OUT / ("smoke_gnn" if a.smoke else "gnn"))
    return 0 if rc in (0, None) else int(rc)


def run_zero_shot(a, rest: list[str]) -> int:
    """``zero_shot --final`` with its models explained (and saved / replayed); outputs redirected, nothing scored."""
    import torch

    from cafa5stack.extensions import zero_shot as zs
    from cafa5stack.oof import patched

    cases = load_cases()
    ex = Explainer("zero_shot", cases, a.steps, a.seed, a.min_count)
    mdir = model_dir("zero_shot")
    mdir.mkdir(parents=True, exist_ok=True)
    orig_fit, orig_predict = zs.fit, zs.predict

    def fit(data, device, seed=0, cfg=None, split_seed=None):
        path = mdir / f"{data['aspect']}_seed{seed}.pt"
        if a.replay:
            if not path.exists():
                raise SystemExit(f"--replay: {path} missing (run with --save-models first)")
            cfg_ = cfg or zs.ZSConfig()
            model = zs.make_net(data["x"].shape[1], data["n_taxa"], len(data["adjs"]), data["features"].shape[1],
                                len(data["go"].ids), d_term=cfg_.d_term, dropout=cfg_.dropout, id_dropout=cfg_.id_dropout,
                                modality_dropout=cfg_.modality_dropout).to(device)  # fmt: skip
            model.set_terms(data["features"], data["go_up"], data["go_down"], device)
            model.load_state_dict(torch.load(path, map_location=device))
            model.eval()
            x = torch.from_numpy(np.asarray(data["x"])).to(device).float()
            tax = torch.from_numpy(data["tax"]).to(device)
            adjs = [zs.sp_to_torch(m, device) for m in data["adjs"]]
            log.info("replayed %s", path)
            return model, (x, tax, adjs, device), []
        model, mctx, hist = orig_fit(data, device, seed, cfg, split_seed)
        if a.save_models:
            torch.save(model.state_dict(), path)
            log.info("saved %s", path)
        return model, mctx, hist

    def predict(models, mctx, data, positions, *args, **kwargs):
        p = orig_predict(models, mctx, data, positions, *args, **kwargs)
        ex.explain_zero_shot(models, mctx, data, orig_predict, zs)
        return p

    with patched(zs, fit=fit, predict=predict, OUT=OUT / "zero_shot_run", REPORTS=REP / "retrained"):
        rc = zs.main([*rest, "--final", "--final-variant", "raw", "--device", a.device])
    ex.write(OUT / "zero_shot")
    return 0 if rc in (0, None) else int(rc)


# ================================================================================================== stacker
def stacker_scores(model, use_stack: bool, comps: list[sp.csr_matrix], tf: np.ndarray, has_net: bool) -> np.ndarray:
    """Dense (V,) stacker probability (or mean fusion) of one protein from its 1 x V component rows."""
    from cafa5stack import stack

    v = comps[0].shape[1]
    if not use_stack:
        return np.asarray(stack.mean_fusion(comps).todense(), dtype=np.float64).ravel()
    out = np.zeros(v)
    if sum(m.nnz for m in comps) == 0:
        return out
    df, keys = stack.candidate_table(comps, tf, np.array([has_net]))
    out[keys % v] = model.predict_proba(df)[:, 1]
    return out


def without_entry(m: sp.csr_matrix, col: int) -> sp.csr_matrix:
    m = m.tolil(copy=True)
    m[0, col] = 0
    m = m.tocsr()
    m.eliminate_zeros()
    return m


def stacker_case(model, use_stack: bool, comps: list[sp.csr_matrix], names: list[str], ev: sp.csr_matrix, tf: np.ndarray,
                 has_net: bool, desc: np.ndarray, t: int, evidence_weight: float) -> dict:  # fmt: skip
    """The propagated stack_all score of term ``t`` (max over its descendants ``desc``), the term it comes from, and per
    component the drop in the stacker's score of that term when the component's score for it is removed."""
    s = stacker_scores(model, use_stack, comps, tf, has_net)
    evd = np.asarray(ev.todense(), dtype=np.float64).ravel()
    full = (1 - evidence_weight) * s + evidence_weight * evd
    src = int(desc[np.argmax(full[desc])])
    row = {"source_col": src, "stack_score": float(s[src]), "evidence": float(evd[src]), "stack_all": float(full[src]),
           "used": "stacker" if use_stack else "mean fusion"}  # fmt: skip
    if use_stack and model is not None:  # with the mean fusion there is no stacker to split
        row.update(case_logodds(model, comps, names, tf, has_net, src))
    for name, m in zip(names, comps, strict=True):
        row[f"score_{name}"] = float(m[0, src])
        if m[0, src] == 0:
            row[f"delta_{name}"] = 0.0
            continue
        alt = [without_entry(c, src) if c is m else c for c in comps]
        row[f"delta_{name}"] = float(s[src] - stacker_scores(model, use_stack, alt, tf, has_net)[src])
    return row


def case_logodds(model, comps: list[sp.csr_matrix], names: list[str], tf: np.ndarray, has_net: bool, col: int) -> dict:
    """The stacker's log-odds of one protein's term ``col`` split by feature group: ``logodds_<group>`` TreeSHAP
    (``tree_shap``, exact Shapley values), ``path_<group>`` the tree path attribution (``tree_contrib``); {} when the term
    is not a candidate."""
    from cafa5stack import stack
    from cafa5stack.extensions import tree_contrib, tree_shap

    v = comps[0].shape[1]
    if sum(m.nnz for m in comps) == 0:
        return {}
    df, keys = stack.candidate_table(comps, tf, np.array([has_net]))
    hit = np.flatnonzero(keys % v == col)
    if not len(hit):
        return {}
    x = df.iloc[hit]
    bias, contrib = tree_contrib.contributions(model, x)
    g = tree_contrib.grouped(contrib, list(df.columns), list(names)).iloc[0]
    sb, phi = tree_shap.shap_values(model, x)
    gs = tree_contrib.grouped(phi, list(df.columns), list(names)).iloc[0]
    return {"logodds_bias": float(sb[0]), **{f"logodds_{k}": float(val) for k, val in gs.items()},
            "path_bias": float(bias[0]), **{f"path_{k}": float(val) for k, val in g.items()}}  # fmt: skip


def stacker_contrib_summary(model, mats: list[sp.csr_matrix], names: list[str], tf: np.ndarray, has_net: np.ndarray,
                            counts: np.ndarray, rows: np.ndarray, top: int, asp: str) -> pd.DataFrame:  # fmt: skip
    """Log-odds parts of the ``top`` highest-scoring candidate terms of each protein in ``rows`` (target rows), averaged
    per training-count bin of the term: which inputs carry the stacker for common and for rare terms. Two methods
    (column ``method``): ``shap`` (TreeSHAP, the one to report) and ``path`` (tree path attribution, for comparison)."""
    from cafa5stack import stack
    from cafa5stack.extensions import tree_contrib, tree_shap

    v = mats[0].shape[1]
    df, keys = stack.candidate_table([m[rows] for m in mats], tf, has_net)
    if not len(df):
        return pd.DataFrame()
    p = model.predict_proba(df)[:, 1]
    r = keys // v
    order = np.lexsort((-p, r))
    first = np.r_[0, np.flatnonzero(np.diff(r[order])) + 1]
    rank = np.empty(len(keys), dtype=np.int64)
    rank[order] = np.arange(len(keys)) - np.repeat(first, np.diff(np.r_[first, len(keys)]))
    sel = np.flatnonzero(rank < top)
    x = df.iloc[sel]
    bias, contrib = tree_contrib.contributions(model, x)
    tree_contrib.check(model, x.iloc[:2000], bias[:2000], contrib[:2000], tol=1e-4)
    sb, phi = tree_shap.shap_values(model, x)
    tree_shap.check(model, x.iloc[:2000], sb[:2000], phi[:2000], tol=1e-4)
    c = counts[keys[sel] % v]
    bins = pd.cut(c, [-1, 0, 9, 99, 999, np.inf], labels=["0", "1-9", "10-99", "100-999", ">=1000"]).astype(str)
    out = []
    for method, vals in (("shap", phi), ("path", contrib)):
        g = tree_contrib.grouped(vals, list(df.columns), list(names))
        for b in ["0", "1-9", "10-99", "100-999", ">=1000", "all"]:
            m = np.ones(len(sel), bool) if b == "all" else (bins == b)
            if not m.any():
                continue
            gm = g[m]
            tot = gm.abs().sum(axis=1).sum()
            for grp in g.columns:
                out.append({"aspect": asp, "method": method, "count_bin": b, "rows": int(m.sum()), "group": grp,
                            "mean_logodds": float(gm[grp].mean()), "mean_abs": float(gm[grp].abs().mean()),
                            "share_abs": float(gm[grp].abs().sum() / tot) if tot > 0 else np.nan,
                            "mean_score": float(p[sel][m].mean())})  # fmt: skip
    return pd.DataFrame(out)


def refit_stacker(seed: int, max_iter: int, comps: tuple[str, ...], k: int) -> None:
    """The final models of ``cafa5stack.run fit`` (same tables, rows, settings), saved per aspect."""
    from cafa5 import EVAL
    from cafa5stack import metrics, stack
    from cafa5stack import run as srun
    from cafa5stack.oof import load_ctx, load_graphs

    ctx = load_ctx()
    ontos = metrics.load_ontologies(EVAL / "go-basic.obo", EVAL / "IA_t0.tsv")
    comb, _, _ = load_graphs(ctx)
    has_net = np.asarray(comb.getnnz(axis=1)).ravel() > 0
    tf = srun.aspect_tables(ctx, ontos, has_net)
    oof = srun.load_oof(k, comps)
    d = OUT / "stacker"
    d.mkdir(parents=True, exist_ok=True)
    for asp in ASPECTS:
        parts = []
        for _f, (acc, per) in oof.items():
            rows = np.array([ctx.row[x] for x in acc])
            df, keys = stack.candidate_table(per[asp], tf[asp], has_net[rows])
            df["y"] = stack.labels_at(ctx.labels[asp][rows].tocsr(), keys)
            parts.append(df)
        tr = pd.concat(parts)
        del parts
        model = stack.make_model(seed, max_iter).fit(tr.drop(columns="y"), tr.y)
        with open(d / f"model_{asp}.pkl", "wb") as f:
            pickle.dump(model, f)
        log.info("stacker %s refitted on %d candidate rows", asp, len(tr))
        del tr
    import sklearn

    (d / "models.json").write_text(json.dumps({"created": dt.datetime.now().isoformat(timespec="seconds"), "commit": git_commit(),
                                               "seed": seed, "max_iter": max_iter, "components": list(comps), "k": k,
                                               "sklearn": sklearn.__version__}, indent=1) + "\n")  # fmt: skip


def run_stacker(a) -> None:
    from cafa5 import EVAL
    from cafa5stack import REPORTS as RS
    from cafa5stack import metrics
    from cafa5stack import run as srun
    from cafa5stack.oof import load_ctx, load_graphs, tsv_to_sparse

    comps = tuple(a.components.split(","))
    d = OUT / "stacker"
    if a.refit or not all((d / f"model_{asp}.pkl").exists() for asp in ASPECTS):
        refit_stacker(a.seed, a.max_iter, comps, a.k)
    cases = load_cases()
    ctx = load_ctx()
    ontos = metrics.load_ontologies(EVAL / "go-basic.obo", EVAL / "IA_t0.tsv")
    comb, _, _ = load_graphs(ctx)
    has_net = np.asarray(comb.getnnz(axis=1)).ravel() > 0
    tf = srun.aspect_tables(ctx, ontos, has_net)
    use = pd.read_csv(RS / "use_stack.tsv", sep="\t", index_col=0).iloc[:, 0].astype(str).str.lower().eq("true").to_dict()
    tacc = (srun.TARGETS / "rows.txt").read_text().split()
    trow = {p: k for k, p in enumerate(tacc)}
    prots = sorted(set(cases.protein) & set(trow))
    file_vals = tsv_to_sparse(RS / "stack_all" / "predictions.tsv", prots, ctx.terms)
    prow = {p: k for k, p in enumerate(prots)}
    names = go_names(EVAL / "go-basic.obo")
    out = []
    for asp in ASPECTS:
        sub = cases[(cases.aspect == asp) & cases.protein.isin(trow)]
        if sub.empty:
            continue
        with open(d / f"model_{asp}.pkl", "rb") as f:
            model = pickle.load(f)
        mats = [sp.load_npz(srun.target_path(c, asp)).tocsr() for c in comps]
        ev = sp.load_npz(srun.target_path("evidence", asp)).tocsr()
        closure = ontos[asp].closure.tocsc()
        tcol = {t: k for k, t in enumerate(ctx.terms[asp])}
        for c in sub.itertuples():
            t = tcol.get(c.term)
            if t is None:
                continue
            r = trow[c.protein]
            desc = closure[:, t].indices
            row = stacker_case(model, bool(use.get(asp, False)), [m[r] for m in mats], list(comps), ev[r], tf[asp],
                               bool(has_net[ctx.row[c.protein]]), desc, t, srun.EVIDENCE_WEIGHT)  # fmt: skip
            src = row.pop("source_col")
            fv = float(file_vals[asp][prow[c.protein], t])
            out.append({"case_id": c.case_id, "source_term": ctx.terms[asp][src], "source_name": names.get(ctx.terms[asp][src], ""),
                        **row, "file_value": fv, "file_agrees": bool(abs(round(row["stack_all"], 3) - fv) <= 0.0015)})  # fmt: skip
    df = pd.DataFrame(out)
    write_table(df, d / "cases.tsv", max_bytes=10**12)
    if a.contrib_sample > 0:
        write_stacker_contrib(a, ctx, tf, has_net, comps, tacc)
    agree = float(df.file_agrees.mean()) if len(df) else float("nan")
    log.info("stacker: %d cases explained; agreement with stack_all/predictions.tsv %.3f", len(df), agree)
    if len(df) and agree < 0.99:
        log.warning("the refitted stacker does not reproduce stack_all on %.1f%% of the cases: check sklearn version and inputs",
                    100 * (1 - agree))  # fmt: skip


def write_stacker_contrib(a, ctx, tf: dict, has_net: np.ndarray, comps: tuple[str, ...], tacc: list[str]) -> None:
    """``stacker_contrib.tsv`` / ``.md``: the stacker's log-odds by input group for the top terms of a random sample of
    evaluation proteins (seed ``--seed``), per training-count bin. No ground truth."""
    from cafa5stack import run as srun

    d = OUT / "stacker"
    rng = np.random.default_rng(a.seed)
    pick = np.sort(rng.choice(len(tacc), size=min(a.contrib_sample, len(tacc)), replace=False))
    hn = np.array([bool(has_net[ctx.row[tacc[i]]]) if tacc[i] in ctx.row else False for i in pick])
    train = np.flatnonzero(ctx.proteins.is_train.to_numpy())
    parts = []
    for asp in ASPECTS:
        with open(d / f"model_{asp}.pkl", "rb") as f:
            model = pickle.load(f)
        mats = [sp.load_npz(srun.target_path(c, asp)).tocsr() for c in comps]
        counts = np.asarray(ctx.labels[asp][train].sum(axis=0)).ravel()
        parts.append(stacker_contrib_summary(model, mats, list(comps), tf[asp], hn, counts, pick, a.contrib_top, asp))
    tab = pd.concat(parts, ignore_index=True)
    REP.mkdir(parents=True, exist_ok=True)
    write_table(tab, REP / "stacker_contrib.tsv")
    lines = [f"# Stacker log-odds by input (top {a.contrib_top} terms of {len(pick)} evaluation proteins)", "",
             "TreeSHAP of the refitted stack_all models (cafa5stack.extensions.tree_shap, exact Shapley values; the tree "
             "path attribution of tree_contrib for comparison): the parts add up to the log-odds. share = share of the "
             "summed absolute parts; count = training proteins of the term.", ""]  # fmt: skip
    both = tab[tab.count_bin == "all"].pivot_table(index=["aspect", "group"], columns="method", values="share_abs")
    if {"shap", "path"} <= set(both.columns):
        lines += ["Agreement of the two methods (share of |log-odds| per input, all terms): " + ", ".join(
            f"{asp} max difference {float((g.shap - g.path).abs().max()):.3f}" for asp, g in both.groupby(level=0)), ""]  # fmt: skip
    for asp in ASPECTS:
        t = tab[(tab.aspect == asp) & (tab.method == "shap")]
        if t.empty:
            continue
        wide = t.pivot_table(index="count_bin", columns="group", values="share_abs")
        order = [b for b in ["0", "1-9", "10-99", "100-999", ">=1000", "all"] if b in wide.index]
        wide = wide.loc[order]
        lines += [f"## {asp}: share of |log-odds| per input", "", "| count | " + " | ".join(wide.columns) + " |",
                  "|---" * (len(wide.columns) + 1) + "|"]  # fmt: skip
        for b, r in wide.iterrows():
            lines.append(f"| {b} | " + " | ".join(f"{x:.2f}" for x in r.to_numpy()) + " |")
        lines.append("")
    (REP / "stacker_contrib.md").write_text("\n".join(lines) + "\n")
    log.info("stacker log-odds by input: %s", REP / "stacker_contrib.md")


# ================================================================================================== report
def seed_mean(summ: pd.DataFrame) -> pd.DataFrame:
    num = summ.select_dtypes("number").columns.difference(["case_id", "seed"])
    first = [c for c in summ.columns if c not in num and c not in ("seed",)]
    agg = summ.groupby("case_id")[list(num)].mean()
    keep = summ.groupby("case_id")[[c for c in first if c != "case_id"]].first()
    return agg.join(keep).reset_index()


def seed_agreement(nb: pd.DataFrame) -> pd.Series:
    """Per case: mean pairwise Spearman correlation between seeds of the neighbours' total contributions."""
    if nb.empty or nb.seed.nunique() < 2:
        return pd.Series(dtype=float)
    tot = nb.assign(total=nb.mp + nb.label).groupby(["case_id", "neighbour", "seed"]).total.sum().unstack("seed").fillna(0.0)
    out = {}
    for case, g in tot.groupby(level=0):
        cols = list(g.columns)
        vals = [spearman(g[a].to_numpy(), g[b].to_numpy()) for k, a in enumerate(cols) for b in cols[k + 1 :]]
        vals = [v for v in vals if np.isfinite(v)]
        out[case] = float(np.mean(vals)) if vals else np.nan
    return pd.Series(out, name="seed_agreement")


def channel_table(ch: pd.DataFrame | None) -> pd.DataFrame:
    """Per (protein, neighbour) STRING edge: each channel's share of the edge's evidence and the dominant channel."""
    cols = ["protein", "neighbour", *[f"share_{c}" for c in CHANNELS], "dominant"]
    if ch is None or ch.empty:
        return pd.DataFrame(columns=cols)
    ch = ch.drop_duplicates(["protein", "neighbour"])
    s = np.clip(ch[list(CHANNELS)].fillna(0).to_numpy(np.float64), 0, 999.0)
    ev = -np.log1p(-s / 1000.0)
    tot = ev.sum(axis=1, keepdims=True)
    share = np.divide(ev, tot, out=np.zeros_like(ev), where=tot > 0)
    out = pd.DataFrame(share, columns=[f"share_{c}" for c in CHANNELS])
    out.insert(0, "protein", ch.protein.to_numpy())
    out.insert(1, "neighbour", ch.neighbour.to_numpy())
    out["dominant"] = np.where(tot.ravel() > 0, np.array(CHANNELS, dtype=object)[share.argmax(axis=1)], "")
    return out


def channel_attribution(nb: pd.DataFrame, cases: pd.DataFrame, ch: pd.DataFrame | None) -> pd.DataFrame:
    """Share of the positive network contribution per STRING channel (and the shared-partner relation), over all cases.
    ``nb``: per-seed neighbour rows (mp, label); contributions are averaged over seeds first."""
    if nb.empty:
        return pd.DataFrame(columns=["category", "contribution", "share"])
    seeds = max(nb.seed.nunique(), 1)
    nb = nb.merge(cases[["case_id", "protein"]], on="case_id", how="left")
    nb = nb.groupby(["case_id", "protein", "neighbour", "relation"], as_index=False)[["mp", "label"]].sum()
    nb["total"] = (nb.mp + nb.label) / seeds
    pos = nb[nb.total > 0]
    acc: dict[str, float] = {PROFILE_CATEGORY: float(pos[pos.relation == "profile"].total.sum())}
    st = pos[pos.relation == "string"].merge(channel_table(ch), on=["protein", "neighbour"], how="left")
    have = st[[f"share_{c}" for c in CHANNELS]].notna().all(axis=1) & (st.dominant.fillna("") != "")
    for c in CHANNELS:
        acc[c] = float((st.total[have] * st[f"share_{c}"][have]).sum())
    if (~have).any():
        acc["string (no channel data)"] = float(st.total[~have].sum())
    tot = sum(acc.values())
    return pd.DataFrame([{"category": k, "contribution": v, "share": v / tot if tot > 0 else np.nan}
                         for k, v in sorted(acc.items(), key=lambda kv: -kv[1])])  # fmt: skip


def boot_mean_diff(a: np.ndarray, b: np.ndarray, groups: np.ndarray, boot: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    """Mean of a - b with a 95% interval from resampling ``groups`` (proteins)."""
    d = pd.Series(np.asarray(a, float) - np.asarray(b, float)).groupby(np.asarray(groups)).agg(["sum", "count"])
    if len(d) == 0:
        return np.nan, np.nan, np.nan
    s, n = d["sum"].to_numpy(), d["count"].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(boot, len(d)))
    means = s[idx].sum(axis=1) / np.maximum(n[idx].sum(axis=1), 1)
    return float(s.sum() / n.sum()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def model_summary(kind: str, cs: pd.DataFrame, nb: pd.DataFrame, cases: pd.DataFrame, ch: pd.DataFrame | None, boot: int) -> list[dict]:
    rows = []

    def add(metric, value, lo=np.nan, hi=np.nan, group="all", n=None):
        rows.append({"model": kind, "metric": metric, "group": group, "value": value, "lo": lo, "hi": hi,
                     "n": int(len(cs) if n is None else n)})  # fmt: skip

    m = seed_mean(cs).merge(cases[["case_id", "protein", "aspect"]], on="case_id", how="left")
    if m.empty:
        return rows
    m["network"] = m.network_mp + m.network_label
    for col in ("base", "sequence", "network_mp", "network_label", "network"):
        if col in m:
            add(f"mean logit part: {col}", float(m[col].mean()))
    add("share of cases where the network raises the logit", float((m.network > 0).mean()))
    add("mean |network| / (|sequence| + |network|)", float((m.network.abs() / (m.sequence.abs() + m.network.abs()).replace(0, np.nan)).mean()))
    for asp, g in m.groupby("aspect"):
        add("mean network part", float(g.network.mean()), group=asp, n=len(g))
    deg = m.n_neighbours
    if deg.nunique() > 3:
        q = pd.qcut(deg.rank(method="first"), 4, labels=["degree Q1", "degree Q2", "degree Q3", "degree Q4"])
        for lab, g in m.groupby(q, observed=True):
            add("median neighbours for 50% of the network contribution (n50)", float(g.n50.median()), group=str(lab), n=len(g))
            add("median share of the top neighbour", float(g.top1_share.median()), group=str(lab), n=len(g))
            add("mean network part", float(g.network.mean()), group=str(lab), n=len(g))
    ok = m.delta_top3.notna() & m.delta_random3.notna()
    if ok.any():
        v, lo, hi = boot_mean_diff(m.delta_top3[ok], m.delta_random3[ok], m.protein[ok], boot)
        add("deletion: mean logit drop, top-3 minus random-3 neighbours", v, lo, hi, n=int(ok.sum()))
        add("deletion: mean logit drop, top-3 neighbours", float(m.delta_top3[ok].mean()), n=int(ok.sum()))
        add("deletion: mean logit drop, random-3 neighbours", float(m.delta_random3[ok].mean()), n=int(ok.sum()))
    add("check: max |score from the ego graph - full-graph score|", float(cs.score_check.abs().max()))
    add("check: median |integrated-gradients completeness error| (logit)", float(cs.ig_error.abs().median()))
    add("check: max |integrated-gradients completeness error| (logit)", float(cs.ig_error.abs().max()))
    add("check: max |label split - stored neighbour shares|", float(cs.label_check.max()))
    agr = seed_agreement(nb)
    if len(agr):
        add("median seed agreement of neighbour contributions (Spearman)", float(agr.median()), n=int(agr.notna().sum()))
    if "tail_group" in m:
        for grp, g in m.groupby("tail_group"):
            add("mean network part", float(g.network.mean()), group=f"tail {grp}", n=len(g))
    for r in channel_attribution(nb, cases, ch).itertuples():
        add("share of the positive network contribution", float(r.share), group=r.category)
    return rows


def retrained_agreement(cases: pd.DataFrame, kind: str) -> dict:
    """Retrained predictions against the frozen file for the case proteins (all their predicted terms; no ground truth)."""
    from cafa5 import REPORTS as R5
    from cafa5stack.oof import load_ctx, tsv_to_sparse

    new = {"gnn": REP / "retrained" / "gnn" / "gnn_string_explain" / "predictions.tsv"}.get(kind)
    old = {"gnn": R5 / "gnn" / "gnn_string" / "predictions.tsv"}.get(kind)
    if new is None or not new.exists() or not old.exists():
        return {}
    ctx = load_ctx()
    prots = sorted(cases.protein.unique())
    a, b = tsv_to_sparse(new, prots, ctx.terms), tsv_to_sparse(old, prots, ctx.terms)
    xs, ys = [], []
    for asp in ASPECTS:
        u = (a[asp] + b[asp]).tocoo()
        xs.append(np.asarray(a[asp][u.row, u.col]).ravel())
        ys.append(np.asarray(b[asp][u.row, u.col]).ravel())
    x, y = np.concatenate(xs), np.concatenate(ys)
    return {"pairs": int(len(x)), "pearson": float(np.corrcoef(x, y)[0, 1]) if len(x) > 2 else np.nan,
            "mean_abs_diff": float(np.abs(x - y).mean()) if len(x) else np.nan}  # fmt: skip


def mark_truth(cases: pd.DataFrame) -> pd.DataFrame:
    """Setting and ground-truth flag of every case (reads the final ground truth; logged)."""
    from cafa5 import EVAL
    from cafa5 import REPORTS as R5
    from cafa5stack import report as srep

    with open(R5 / "final_runs.log", "a") as f:
        f.write(f"{dt.datetime.now().isoformat(timespec='seconds')}\texplain_report\tmarks {len(cases)} explained cases "
                f"(protein, term) as in / not in the ground truth; no model is scored or selected\n")  # fmt: skip
    cells = srep.load_cells(EVAL, EVAL / "go-basic.obo")
    setting, truth, known = [], [], []
    for c in cases.itertuples():
        st, tr, kn = "", False, False
        for (s, asp), cell in cells.items():
            if asp != c.aspect or c.protein not in cell.row:
                continue
            j = cell.onto.local(c.term)
            pos = np.flatnonzero(cell.onto.toi_ia == j) if j is not None else []
            st = s
            if len(pos):
                tr = bool(cell.gt[cell.row[c.protein], pos[0]])
                kn = bool(cell.known[cell.row[c.protein], pos[0]])
        setting.append(st)
        truth.append(tr)
        known.append(kn)
    return cases.assign(setting=setting, in_truth=truth, known=known)


def case_card(c, parts: dict, names: dict, top: int = 5) -> list[str]:
    lines = [f"### {c.protein} {c.aspect} {c.term} {c.name}", "",
             f"Reference score {c.ref_score:.3f}" + (f"; setting {c.setting}, in ground truth: {c.in_truth}" if "setting" in c._fields else ""), ""]  # fmt: skip
    st = parts.get("stacker")
    if st is not None and c.case_id in st.index:
        r = st.loc[c.case_id]
        deltas = {k[6:]: v for k, v in r.items() if str(k).startswith("delta_")}
        best = sorted(deltas.items(), key=lambda kv: -kv[1])[:3]
        lines.append(f"* stacker ({r.used}): stack_all {r.stack_all:.3f} from {r.source_term} {r.source_name}; largest drops "
                     f"without a component: " + ", ".join(f"{k} {v:+.3f}" for k, v in best))  # fmt: skip
    for kind in ("gnn", "zero_shot"):
        cs, nb = parts.get(f"{kind}_cases"), parts.get(f"{kind}_nb")
        if cs is None or c.case_id not in cs.index:
            continue
        r = cs.loc[c.case_id]
        txt = (f"* {kind}: logit {r.logit:+.2f} = base {r.base:+.2f} + sequence {r.sequence:+.2f} + network "
               f"{r.network_mp:+.2f} (messages) {r.network_label:+.2f} (neighbour labels); {int(r.n_neighbours)} neighbours, "
               f"half of the network part from {int(r.n50)}")  # fmt: skip
        if kind == "zero_shot":
            txt += f"; tail group {r.tail_group}, nearest trained terms {r.nearest_trained}"
        lines.append(txt)
        if nb is not None:
            g = nb[nb.case_id == c.case_id].sort_values("total", ascending=False).head(top)
            for x in g.itertuples():
                chan = getattr(x, "channel", "")
                how = x.relation if not (isinstance(chan, str) and chan and chan != PROFILE_CATEGORY) else f"{x.relation}, mostly {chan}"
                lines.append(f"  * {x.neighbour} ({how}): {x.total:+.3f} (messages {x.mp:+.3f}, labels {x.label:+.3f})")
    net = parts.get("net_cases")
    if net is not None and c.case_id in net.index:
        r = net.loc[c.case_id]
        lines.append(f"* label propagation: score {r.score:.3f}, {int(r.carriers)} of {int(r.degree_string)} STRING / "
                     f"{int(r.degree_profile)} shared-partner neighbours carry the term")  # fmt: skip
    knn = parts.get("knn")
    if knn is not None:
        g = knn[knn.case_id == c.case_id]
        if len(g):
            lines.append("* kNN: " + ", ".join(f"{x.neighbour} (cos {x.cosine:.2f}{', carries' if x.carries else ''})" for x in g.itertuples()))
    return lines + [""]


def run_report(a) -> None:
    cases = load_cases()
    if a.mark_truth:
        cases = mark_truth(cases)
    ch = read_table(OUT / "exact" / "channels.tsv")
    summary, parts = [], {}
    REP.mkdir(parents=True, exist_ok=True)
    nb_out = []
    for kind in ("gnn", "zero_shot"):
        cs = read_table(OUT / kind / "summary.tsv")
        nbf = OUT / kind / "neighbours.tsv.gz"
        if cs is None or cs.empty:
            continue
        nb = pd.read_csv(nbf, sep="\t", dtype={"neighbour": str}) if nbf.exists() else pd.DataFrame()
        summary += model_summary(kind, cs, nb, cases, ch, a.boot)
        if a.mark_truth:
            m = seed_mean(cs).merge(cases[["case_id", "in_truth"]], on="case_id")
            for flag, g in m.groupby("in_truth"):
                summary.append({"model": kind, "metric": "mean network part", "group": f"in ground truth: {flag}",
                                "value": float((g.network_mp + g.network_label).mean()), "lo": np.nan, "hi": np.nan, "n": len(g)})  # fmt: skip
        agr = retrained_agreement(cases, kind)
        for k, v in agr.items():
            summary.append({"model": kind, "metric": f"retrained vs frozen predictions: {k}", "group": "case proteins",
                            "value": v, "lo": np.nan, "hi": np.nan, "n": agr.get("pairs", 0)})  # fmt: skip
        parts[f"{kind}_cases"] = seed_mean(cs).set_index("case_id")
        if len(nb):
            seeds = max(nb.seed.nunique(), 1)
            agg = nb.groupby(["case_id", "neighbour", "relation"], as_index=False)[["mp", "label", "weight"]].sum()
            agg[["mp", "label"]] /= seeds
            agg["weight"] /= seeds
            agg["total"] = agg.mp + agg.label
            agg.insert(0, "model", kind)
            agg = agg.merge(cases[["case_id", "protein"]], on="case_id", how="left")
            agg = agg.merge(channel_table(ch)[["protein", "neighbour", "dominant"]], on=["protein", "neighbour"], how="left")
            agg["channel"] = np.where(agg.relation == "profile", PROFILE_CATEGORY,
                                      np.where(agg.relation == "string", agg.dominant.fillna(""), ""))  # fmt: skip
            agg = agg.drop(columns=["protein", "dominant"])
            parts[f"{kind}_nb"] = agg
            agg = agg.assign(rank=agg.groupby("case_id").total.rank(ascending=False, method="first"))
            nb_out.append(agg[agg["rank"] <= a.keep].drop(columns="rank"))
    net = read_table(OUT / "exact" / "net_cases.tsv")
    if net is not None and len(net):
        parts["net_cases"] = net.set_index("case_id")
        summary.append({"model": "net", "metric": "mean number of neighbours carrying the term", "group": "all",
                        "value": float(net.carriers.mean()), "lo": np.nan, "hi": np.nan, "n": len(net)})  # fmt: skip
        netnb = read_table(OUT / "exact" / "net.tsv")
        if netnb is not None and len(netnb):
            top = netnb.groupby("case_id").contribution.max() / netnb.groupby("case_id").contribution.sum()
            summary.append({"model": "net", "metric": "median share of the top carrying neighbour", "group": "all",
                            "value": float(top.median()), "lo": np.nan, "hi": np.nan, "n": len(top)})  # fmt: skip
    knn = read_table(OUT / "exact" / "knn.tsv")
    if knn is not None and len(knn):
        parts["knn"] = knn
    st = read_table(OUT / "stacker" / "cases.tsv")
    if st is not None and len(st):
        parts["stacker"] = st.set_index("case_id")
        deltas = [c for c in st.columns if c.startswith("delta_")]
        lead = st[deltas].idxmax(axis=1).str[6:]
        for comp, n in lead.value_counts().items():
            summary.append({"model": "stacker", "metric": "share of cases where removing this component lowers the score most",
                            "group": comp, "value": n / len(st), "lo": np.nan, "hi": np.nan, "n": len(st)})  # fmt: skip
        for c in deltas:
            summary.append({"model": "stacker", "metric": "mean score drop without the component", "group": c[6:],
                            "value": float(st[c].mean()), "lo": np.nan, "hi": np.nan, "n": len(st)})  # fmt: skip
        lo = [c for c in st.columns if c.startswith("logodds_") and c != "logodds_bias"]
        for c in lo:
            summary.append({"model": "stacker", "metric": "mean log-odds part (TreeSHAP)", "group": c[8:],
                            "value": float(st[c].mean()), "lo": np.nan, "hi": np.nan, "n": int(st[c].notna().sum())})  # fmt: skip
        summary.append({"model": "stacker", "metric": "check: agreement with stack_all/predictions.tsv", "group": "all",
                        "value": float(st.file_agrees.mean()), "lo": np.nan, "hi": np.nan, "n": len(st)})  # fmt: skip
    summ = pd.DataFrame(summary, columns=["model", "metric", "group", "value", "lo", "hi", "n"])
    write_table(summ, REP / "summary.tsv")
    write_table(cases, REP / "cases.tsv")
    if nb_out:
        write_table(pd.concat(nb_out), REP / "neighbours.tsv")
    lines = ["# Why the models predict what they predict (cafa5stack.extensions.explain)", "",
             f"{len(cases)} cases ({cases.protein.nunique()} evaluation proteins), chosen without the ground truth "
             f"({'marked afterwards, logged' if a.mark_truth else 'not read'}). Method and caveats: module docstring.", "",
             "## Summary", "", summ.round(4).to_string(index=False) if len(summ) else "(nothing explained yet)", "",
             "## Cases with the largest network part (GNN)", ""]  # fmt: skip
    lines += extras_report(cases, nb_out)
    names: dict = {}
    if "gnn_cases" in parts:
        g = parts["gnn_cases"].assign(network=lambda d: d.network_mp + d.network_label).sort_values("network", ascending=False)
        pick = cases.set_index("case_id").loc[[i for i in g.index[: a.cards] if i in set(cases.case_id)]].reset_index()
        for c in pick.itertuples():
            lines += case_card(c, parts, names)
    (REP / "REPORT.md").write_text("\n".join(lines) + "\n")
    log.info("report written to %s", REP)


def extras_report(cases: pd.DataFrame, nb_out: list[pd.DataFrame]) -> list[str]:
    """Tables and REPORT.md lines from ``explain gnn --channels / --faithfulness`` (explain_faith), when present."""
    from cafa5stack.extensions import explain_faith as F

    lines = []
    d = OUT / "gnn"
    chf = d / "channels_ig.tsv.gz"
    if chf.exists():
        ch = pd.read_csv(chf, sep="\t", dtype={"neighbour": str})
        tab = F.channel_summary(ch, cases)
        write_table(tab, REP / "channels_exact.tsv")
        seeds = max(ch.seed.nunique(), 1)
        per = ch.assign(total=ch.messages + ch.label).groupby(["case_id", "neighbour", "category"], as_index=False).total.sum()
        per["total"] /= seeds
        if nb_out:  # only the neighbours kept in neighbours.tsv (the explorer's)
            keep = pd.concat(nb_out)[["case_id", "neighbour"]].drop_duplicates()
            per = per.merge(keep, on=["case_id", "neighbour"])
        write_table(per[per.total.abs() > 1e-4].round({"total": 5}), REP / "neighbour_channels.tsv")
        chk = read_table(d / "channels_ig_checks.tsv")
        lines += ["## STRING channels, exact (integrated gradients over channel scores)", ""]
        if chk is not None and len(chk):
            lines += [f"Completeness error (sum of channel parts - message-passing part): median "
                      f"{chk.channel_ig_error.abs().median():.4f}, max {chk.channel_ig_error.abs().max():.4f} logit.", ""]  # fmt: skip
        if len(tab):
            lines += [tab.pivot_table(index="category", columns="aspect", values="share").round(3).to_string(), ""]
    ff = d / "faithfulness.tsv.gz"
    if ff.exists():
        cur = pd.read_csv(ff, sep="\t")
        ao = F.aopc(cur)
        write_table(ao, REP / "faithfulness.tsv")
        c2 = cur[cur.network > 0.1].assign(del_frac=lambda x: x.deletion / x.network, ins_frac=lambda x: x.insertion / x.network)
        write_table(c2.groupby(["method", "k"], as_index=False)[["del_frac", "ins_frac"]].mean(), REP / "faithfulness_curves.tsv")
        lines += ["## Faithfulness: removing the top-k neighbours of each method", "",
                  "AOPC = mean over k = 1, 2, 3, 5, 10, 20 of the logit drop as a share of the network part (higher = "
                  "the ranking finds what the model uses); insertion = keeping only the top k.", "",
                  ao.round(3).to_string(index=False) if len(ao) else "(no case with a network part >= 0.1)", ""]  # fmt: skip
    sf = d / "sanity.tsv"
    if sf.exists():
        san = F.sanity_summary(read_table(sf))
        write_table(san, REP / "sanity.tsv")
        lines += ["## Sanity: model randomisation", "",
                  "Spearman between the neighbours' integrated-gradients attributions of the trained model and of copies with "
                  "re-initialised layers (cascading from the output). Near 0: the attributions depend on what the model learned.",
                  "", san.round(3).to_string(index=False), ""]  # fmt: skip
    return lines


# ================================================================================================== main
def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    argv = list(sys.argv[1:] if argv is None else argv)
    rest: list[str] = []
    if "--" in argv:
        k = argv.index("--")
        argv, rest = argv[:k], argv[k + 1 :]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["cases", "exact", "gnn", "zero-shot", "stacker", "report"])
    ap.add_argument("--proteins", default="", help="cases: comma-separated accessions explained first")
    ap.add_argument("--sample", type=int, default=200, help="cases: random evaluation proteins added (seed --seed)")
    ap.add_argument("--all-proteins", action="store_true", help="cases: sample also proteins without a STRING network")
    ap.add_argument("--top", type=int, default=5, help="cases: terms per protein and aspect")
    ap.add_argument("--min-ia", type=float, default=1.0, help="cases: skip terms with lower information accretion")
    ap.add_argument("--aspects", default=",".join(ASPECTS))
    ap.add_argument("--ref", default="stack_all", help="cases: prediction folder whose top terms are explained")
    ap.add_argument("--blast", action="store_true", help="exact: also the MMseqs2 hits (needs mmseqs)")
    ap.add_argument("--min-proteins", type=int, default=200, help="exact: as cafa5.gnn (STRING genomes kept)")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seeds", type=int, default=3, help="gnn: as the frozen run")
    ap.add_argument("--steps", type=int, default=32, help="integrated-gradient steps")
    ap.add_argument("--min-count", type=int, default=5, help="as the frozen runs (term list)")
    ap.add_argument("--save-models", action="store_true")
    ap.add_argument("--replay", action="store_true", help="load saved models instead of training")
    ap.add_argument("--smoke", action="store_true", help="gnn: the frozen smoke run, two proteins, three terms each")
    ap.add_argument("--channels", action="store_true",
                    help="gnn: integrated gradients over the STRING channel scores of every edge (needs exact/channels.tsv)")
    ap.add_argument("--faithfulness", action="store_true",
                    help="gnn: deletion / insertion curves of IG, GNNExplainer and baselines, and the model-randomisation test (seed 0)")
    ap.add_argument("--faith-proteins", type=int, default=200, help="gnn --faithfulness: proteins in the deletion curves")
    ap.add_argument("--sanity-proteins", type=int, default=100, help="gnn --faithfulness: proteins in the randomisation test")
    ap.add_argument("--gx-epochs", type=int, default=100, help="gnn --faithfulness: GNNExplainer epochs per column (0: skip it)")
    ap.add_argument("--refit", action="store_true", help="stacker: refit even if saved models exist")
    ap.add_argument("--components", default="mlp,knn,blast,net,gnn", help="stacker: as cafa5stack.run fit")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--max-iter", type=int, default=120)
    ap.add_argument("--contrib-sample", type=int, default=2000,
                    help="stacker: evaluation proteins whose top terms get log-odds parts (0 = cases only)")
    ap.add_argument("--contrib-top", type=int, default=20, help="stacker: top terms per protein and aspect")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mark-truth", action="store_true", help="report: mark cases in the ground truth (logged look)")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--keep", type=int, default=20, help="report: neighbours per case in neighbours.tsv")
    ap.add_argument("--cards", type=int, default=12, help="report: case cards in REPORT.md")
    a = ap.parse_args(argv)
    if a.save_models and a.replay:
        ap.error("--save-models and --replay exclude each other")
    if a.stage == "cases":
        run_cases(a)
    elif a.stage == "exact":
        run_exact(a)
    elif a.stage == "gnn":
        return run_gnn(a)
    elif a.stage == "zero-shot":
        return run_zero_shot(a, rest)
    elif a.stage == "stacker":
        run_stacker(a)
    else:
        run_report(a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
