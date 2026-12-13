"""Out-of-fold component scores for the stacker (and the same components for the evaluation proteins, ``targets``).

    python -m cafa5stack.oof <component> --fold F [--seeds 1] [--device cuda]       # component: mlp knn blast net gnn gnn_go

For fold F the component is trained on every labelled training protein *outside* F and scores the sampled proteins of F (``folds.tsv``,
homology-grouped, so the training part holds no close relative of the scored proteins). Output: ``data_cafa5stack/oof/<component>/
fold<F>_<aspect>.npz``, a sparse (sampled proteins x aspect terms) matrix of the top ``TOPK`` scores per protein, rows in the order
of ``rows_fold<F>.txt``. The frozen CAFA5 code does the work where it can:

* mlp   : ``cafa5.mlp.train_aspect`` / ``predict`` on the training part of the fold (same model, same settings);
* net   : ``cafa5.net.variant_scores('net_full')`` with the labels of fold F hidden (label propagation only reads neighbours' labels);
* gnn / gnn_go : the frozen ``cafa5.gnn.main`` / ``cafa5.gnn_go.main`` run with the labels of fold F hidden, the evaluation proteins
  replaced by the sample of F and the scoring switched off (context managers, restored afterwards), outputs in ``reports/cafa5stack``;
* knn   : cosine similarity of the ProtT5 embeddings, k = 3, score = similarity-weighted mean of the neighbours' labels;
* blast : MMseqs2 best hits against the training part, score of a term = highest identity (0..1) among the hits that carry it.
"""

from __future__ import annotations

import argparse
import contextlib
import logging
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from cafa5stack import DATA, OOF, REPORTS

log = logging.getLogger(__name__)
TOPK = 200  # terms kept per protein and aspect in a component
ASPECTS = ("BPO", "MFO", "CCO")


# --------------------------------------------------------------------------------------------------------------------
@dataclass
class Ctx:
    proteins: pd.DataFrame
    row: dict[str, int]
    labels: dict[str, sp.csr_matrix]  # propagated labels, all proteins x aspect terms
    terms: dict[str, list[str]]
    fold: np.ndarray  # fold per protein row, -1 = not a training protein
    sample: np.ndarray  # bool per protein row

    def rows_of(self, f: int, sample_only: bool = True) -> np.ndarray:
        m = self.fold == f
        return np.flatnonzero(m & self.sample if sample_only else m)

    def labelled(self, asp: str) -> np.ndarray:
        return self.labels[asp].getnnz(axis=1) > 0


def load_ctx() -> Ctx:
    from cafa5.data import PROCESSED
    from cafa5stack.folds import FOLDS, FOLDS_GZ

    proteins = pd.read_parquet(PROCESSED / "proteins.parquet")
    row = {a: i for i, a in enumerate(proteins.accession)}
    fo = pd.read_csv(FOLDS if FOLDS.exists() else FOLDS_GZ, sep="\t", dtype={"accession": str})
    fold = np.full(len(proteins), -1, dtype=np.int64)
    sample = np.zeros(len(proteins), dtype=bool)
    idx = fo.accession.map(row).to_numpy()
    fold[idx] = fo.fold.to_numpy()
    sample[idx] = fo.in_sample.to_numpy()
    labels = {a: sp.load_npz(PROCESSED / f"labels_{a}.npz").tocsr() for a in ASPECTS}
    terms = {a: pd.read_csv(PROCESSED / f"terms_{a}.tsv", header=None)[0].tolist() for a in ASPECTS}
    return Ctx(proteins, row, labels, terms, fold, sample)


def embeddings_and_taxa(ctx: Ctx):
    """ProtT5 matrix and dense taxon ids exactly as ``cafa5.mlp.main`` builds them."""
    from cafa5 import RAW
    from cafa5.data import PROCESSED
    from cafa5.mlp import read_fasta_taxa, taxon_ids

    x = np.load(PROCESSED / "x_prott5.npy")
    if np.load(PROCESSED / "x_prott5_missing.npy").any():
        raise SystemExit("some proteins have no embedding: finish cafa5_embed first")
    taxa = ctx.proteins.taxon.to_numpy().copy()
    fill = read_fasta_taxa(RAW / "kaggle" / "testsuperset.fasta")
    zero = taxa <= 0
    taxa[zero] = [fill.get(a, 0) for a in ctx.proteins.accession[zero]]
    tax = taxon_ids(taxa, ctx.proteins.is_train.to_numpy())
    return x, tax, int(tax.max()) + 1


def topk_sparse(dense: np.ndarray, k: int = TOPK) -> sp.csr_matrix:
    """Keep the ``k`` largest positive scores of every row of a dense matrix."""
    n, v = dense.shape
    if k < v:
        idx = np.argpartition(-dense, k - 1, axis=1)[:, :k]
    else:
        idx = np.tile(np.arange(v), (n, 1))
    vals = np.take_along_axis(dense, idx, axis=1)
    keep = vals > 0
    r = np.repeat(np.arange(n), idx.shape[1])[keep.ravel()]
    return sp.csr_matrix(
        (vals.ravel()[keep.ravel()].astype(np.float32), (r, idx.ravel()[keep.ravel()])), shape=(n, v)
    )


def topk_sparse_matrix(m: sp.csr_matrix, k: int = TOPK) -> sp.csr_matrix:
    """Keep the ``k`` largest positive entries per row of a sparse matrix, without densifying it."""
    m = m.tocsr().astype(np.float32)
    m.sum_duplicates()
    n, v = m.shape
    out_data: list[np.ndarray] = []
    out_indices: list[np.ndarray] = []
    out_indptr = [0]
    for i in range(n):
        lo, hi = m.indptr[i], m.indptr[i + 1]
        vals = m.data[lo:hi]
        cols = m.indices[lo:hi]
        keep = vals > 0
        vals, cols = vals[keep], cols[keep]
        if len(vals) > k:
            take = np.argpartition(-vals, k - 1)[:k]
            vals, cols = vals[take], cols[take]
        order = np.argsort(-vals, kind="stable")
        out_data.append(vals[order])
        out_indices.append(cols[order])
        out_indptr.append(out_indptr[-1] + len(vals))
    data = np.concatenate(out_data) if out_data else np.zeros(0, dtype=np.float32)
    indices = np.concatenate(out_indices) if out_indices else np.zeros(0, dtype=np.int32)
    return sp.csr_matrix((data, indices, np.asarray(out_indptr, dtype=np.int64)), shape=(n, v))


def save(comp: str, f: int, scores: dict[str, sp.csr_matrix], rows_acc: list[str], root: Path = OOF) -> None:
    d = root / comp
    d.mkdir(parents=True, exist_ok=True)
    for asp, m in scores.items():
        sp.save_npz(d / f"fold{f}_{asp}.npz", m.tocsr())
    (root / f"rows_fold{f}.txt").write_text("\n".join(rows_acc) + "\n")


def load(comp: str, f: int, root: Path = OOF) -> dict[str, sp.csr_matrix]:
    return {a: sp.load_npz(root / comp / f"fold{f}_{a}.npz").tocsr() for a in ASPECTS}


def tsv_to_sparse(
    path: Path, accessions: list[str], terms: dict[str, list[str]], chunk: int = 5_000_000
) -> dict[str, sp.csr_matrix]:
    """A prediction file (protein term score) -> per aspect a sparse matrix, rows in ``accessions`` order (max over duplicates)."""
    prow = {a: i for i, a in enumerate(accessions)}
    tcol = {a: {t: j for j, t in enumerate(ts)} for a, ts in terms.items()}
    parts: dict[str, list] = {a: [] for a in terms}
    for df in pd.read_csv(
        path, sep="\t", header=None, names=["p", "t", "s"], chunksize=chunk, dtype={"p": str, "t": str}
    ):
        df["s"] = pd.to_numeric(df.s, errors="coerce")
        df = df.dropna()
        r = df.p.map(prow)
        for asp in terms:
            c = df.t.map(tcol[asp])
            ok = r.notna() & c.notna()
            if ok.any():
                parts[asp].append(
                    (r[ok].to_numpy(np.int64), c[ok].to_numpy(np.int64), df.s[ok].to_numpy(np.float32))
                )
    out = {}
    for asp, ps in parts.items():
        shape = (len(accessions), len(terms[asp]))
        if not ps:
            out[asp] = sp.csr_matrix(shape, dtype=np.float32)
            continue
        r, c, s = (np.concatenate(z) for z in zip(*ps, strict=True))
        m = sp.coo_matrix((s, (r, c)), shape=shape).tocsr()  # duplicates are summed ...
        m.sum_duplicates()
        out[asp] = m
    return out


# --------------------------------------------------------------------------------------------------------------------
def mlp_scores(
    ctx: Ctx, train_rows_mask: np.ndarray, query_rows: np.ndarray, seeds: int, device: str, min_count: int = 5
):
    import torch

    from cafa5.mlp import predict, train_aspect

    x, tax, n_taxa = embeddings_and_taxa(ctx)
    dev = torch.device(device)
    out = {}
    for asp in ASPECTS:
        y_all = ctx.labels[asp]
        rows = np.flatnonzero(train_rows_mask & ctx.labelled(asp))
        y = y_all[rows]
        keep = np.flatnonzero(np.asarray(y.sum(axis=0)).ravel() >= min_count)
        y = y[:, keep].tocsr()
        has = y.getnnz(axis=1) > 0
        rows, y = rows[has], y[has]
        p = np.zeros((len(query_rows), len(keep)), dtype=np.float32)
        for seed in range(seeds):
            model = train_aspect(x[rows], tax[rows], y, n_taxa, seed, dev)
            p += predict(model, x[query_rows], tax[query_rows], dev) / seeds
        full = np.zeros((len(query_rows), y_all.shape[1]), dtype=np.float32)
        full[:, keep] = p
        out[asp] = topk_sparse(full)
        log.info("mlp %s: %d training proteins, %d terms", asp, len(rows), len(keep))
    return out


def knn_scores(ctx: Ctx, train_rows_mask: np.ndarray, query_rows: np.ndarray, k: int = 3, chunk: int = 2048):
    """Cosine k-NN on ProtT5; score of a term = similarity-weighted mean of the neighbours' labels."""
    x, _, _ = embeddings_and_taxa(ctx)
    out = {}
    xn = x.astype(np.float32)
    xn /= np.linalg.norm(xn, axis=1, keepdims=True).clip(min=1e-9)
    for asp in ASPECTS:
        rows = np.flatnonzero(train_rows_mask & ctx.labelled(asp))
        y = ctx.labels[asp][rows].astype(np.float32)
        t = xn[rows]
        parts = []
        for i in range(0, len(query_rows), chunk):
            sims = xn[query_rows[i : i + chunk]] @ t.T
            nb = np.argpartition(-sims, k - 1, axis=1)[:, :k]
            w = np.clip(np.take_along_axis(sims, nb, axis=1), 0, None)
            w = w / np.clip(w.sum(axis=1, keepdims=True), 1e-9, None)
            r = np.repeat(np.arange(len(nb)), k)
            m = sp.csr_matrix((w.ravel(), (r, nb.ravel())), shape=(len(nb), len(rows)))
            parts.append(topk_sparse(np.asarray((m @ y).todense())))
        out[asp] = sp.vstack(parts).tocsr()
    return out


def blast_scores(
    ctx: Ctx, train_rows_mask: np.ndarray, query_acc: list[str], threads: int = 16, max_hits: int = 10
):
    """MMseqs2 best hits (query vs the labelled training part); term score = highest identity among the hits that carry it."""
    from cafa5 import RAW
    from cafa5ext.homologs import read_fasta

    if shutil.which("mmseqs") is None:
        raise SystemExit("mmseqs is not on the PATH (conda install -c bioconda mmseqs2)")
    seqs = read_fasta(RAW / "kaggle" / "train_sequences.fasta") | read_fasta(
        RAW / "kaggle" / "testsuperset.fasta"
    )
    labelled = np.zeros(len(ctx.proteins), dtype=bool)
    for asp in ASPECTS:
        labelled |= ctx.labelled(asp)
    db_rows = np.flatnonzero(train_rows_mask & labelled)
    db_acc = ctx.proteins.accession.to_numpy()[db_rows]
    with tempfile.TemporaryDirectory(dir=DATA) as td:
        td = Path(td)
        for name, ids in (("query", query_acc), ("target", list(db_acc))):
            with open(td / f"{name}.fa", "w") as f:
                f.writelines(f">{a}\n{seqs[a]}\n" for a in ids if a in seqs)
        subprocess.run(
            ["mmseqs", "easy-search", str(td / "query.fa"), str(td / "target.fa"), str(td / "hits.m8"), str(td / "tmp"),
             "--format-output", "query,target,pident,bits", "-e", "1e-3", "--threads", str(threads), "-v", "1"],
            check=True,
        )  # fmt: skip
        hits = pd.read_csv(
            td / "hits.m8", sep="\t", header=None, names=["q", "t", "pid", "bits"], dtype={"q": str, "t": str}
        )
    hits = (
        hits[hits.q != hits.t].sort_values(["q", "bits"], ascending=[True, False]).groupby("q").head(max_hits)
    )
    qrow = {a: i for i, a in enumerate(query_acc)}
    drow = {a: i for i, a in enumerate(db_acc)}
    hq, ht = hits.q.map(qrow).to_numpy(), hits.t.map(drow).to_numpy()
    pid = np.clip(hits.pid.to_numpy(np.float32) / (100.0 if hits.pid.max() > 1.0 else 1.0), 0, 1)
    out = {}
    for asp in ASPECTS:
        y = ctx.labels[asp][db_rows].tocsr()
        v = y.shape[1]
        best = {}
        for lo in range(0, len(hits), 200_000):
            sl = slice(lo, lo + 200_000)
            sub = y[ht[sl]].tocoo()
            keys = hq[sl][sub.row].astype(np.int64) * v + sub.col
            vals = pid[sl][sub.row]
            df = pd.DataFrame({"k": keys, "v": vals}).groupby("k").v.max()
            for k, val in df.items():
                best[k] = max(best.get(k, 0.0), float(val))
        keys = np.fromiter(best.keys(), dtype=np.int64, count=len(best))
        out[asp] = sp.csr_matrix(
            (np.fromiter(best.values(), dtype=np.float32, count=len(best)), (keys // v, keys % v)),
            shape=(len(query_acc), v),
        )
    return out


def load_graphs(ctx: Ctx, min_proteins: int = 200):
    """The STRING graphs of the frozen CAFA5 network component (built once, cached in ``data_cafa5stack/graphs.npz``)."""
    from cafa5.net import profile_graph
    from cafa5.string_net import build_graphs, choose_taxa, protein_taxa

    f = DATA / "graphs.npz"
    if f.exists():
        z = np.load(f, allow_pickle=False)
        shape = tuple(z["shape"])
        comb = sp.csr_matrix((z["c_data"], z["c_idx"], z["c_ptr"]), shape=shape)
        exp = sp.csr_matrix((z["e_data"], z["e_idx"], z["e_ptr"]), shape=shape)
    else:
        taxa, _ = choose_taxa(protein_taxa(), min_proteins)
        comb, exp, _ = build_graphs(ctx.proteins.accession.tolist(), taxa)
        DATA.mkdir(parents=True, exist_ok=True)
        np.savez(f, shape=np.array(comb.shape), c_data=comb.data, c_idx=comb.indices, c_ptr=comb.indptr,
                 e_data=exp.data, e_idx=exp.indices, e_ptr=exp.indptr)  # fmt: skip
    return comb, exp, profile_graph(exp)


def net_scores(ctx: Ctx, hidden_rows: np.ndarray, query_rows: np.ndarray, graphs=None):
    """``net_full`` of the frozen network component with the labels of ``hidden_rows`` removed."""
    from cafa5.net import variant_scores

    comb, exp, prof = graphs or load_graphs(ctx)
    out = {}
    keep = np.ones(len(ctx.proteins))
    keep[hidden_rows] = 0.0
    for asp in ASPECTS:
        y = (sp.diags(keep.astype(np.float32)) @ ctx.labels[asp]).tocsr()
        out[asp] = topk_sparse(variant_scores("net_full", comb, exp, prof, y, query_rows))
    return out


@contextlib.contextmanager
def patched(obj, **kw):
    old = {k: getattr(obj, k) for k in kw}
    for k, v in kw.items():
        setattr(obj, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(obj, k, v)


def gnn_scores(ctx: Ctx, f: int, query_acc: list[str], module: str, seeds: int, device: str):
    """The frozen GNN main with the labels of fold ``f`` hidden, the sample of ``f`` as the evaluation proteins, nothing scored."""
    import importlib

    import cafa5
    import cafa5.data
    import cafa5.evaluate
    import cafa5.naive

    mod = importlib.import_module(module)
    name = f"oof_{module.split('.')[-1]}_f{f}"
    reports = REPORTS / "frozen_runs"
    reports.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DATA) as td:
        td = Path(td)
        for p in cafa5.data.PROCESSED.iterdir():
            if not p.name.startswith("labels_"):
                (td / p.name).symlink_to(p.resolve())
        hidden = ctx.fold == f
        for asp in ASPECTS:  # the labels of the fold are hidden: those proteins are neither seeds nor sources of neighbour labels
            sp.save_npz(
                td / f"labels_{asp}.npz", (sp.diags((~hidden).astype(np.float32)) @ ctx.labels[asp]).tocsr()
            )
        seen = {}

        def no_scoring(pred, out, *a, **k):
            seen["pred"] = Path(pred)
            return pd.DataFrame()

        with (
            patched(cafa5.data, PROCESSED=td),
            patched(cafa5.naive, eval_proteins=lambda: list(query_acc)),
            patched(cafa5.evaluate, evaluate=no_scoring),
            patched(cafa5, REPORTS=reports),
        ):
            rc = mod.main(["--seeds", str(seeds), "--device", device, "--name", name])
        if rc not in (0, None):
            raise SystemExit(f"{module} failed with {rc}")
    return tsv_to_sparse(seen["pred"], query_acc, ctx.terms)


# --------------------------------------------------------------------------------------------------------------------
COMPONENTS = ("mlp", "knn", "blast", "net", "gnn", "gnn_go")


def run_fold(comp: str, f: int, seeds: int, device: str, threads: int) -> None:
    ctx = load_ctx()
    q = ctx.rows_of(f)
    acc = ctx.proteins.accession.to_numpy()[q].tolist()
    train_mask = ctx.proteins.is_train.to_numpy() & (ctx.fold != f)
    if comp == "mlp":
        s = mlp_scores(ctx, train_mask, q, seeds, device)
    elif comp == "knn":
        s = knn_scores(ctx, train_mask, q)
    elif comp == "blast":
        s = blast_scores(ctx, train_mask, acc, threads)
    elif comp == "net":
        s = net_scores(ctx, np.flatnonzero(ctx.fold == f), q)
    elif comp in ("gnn", "gnn_go"):
        s = gnn_scores(ctx, f, acc, f"cafa5.{comp}", seeds, device)
    else:
        raise SystemExit(f"unknown component {comp}")
    save(comp, f, s, acc)
    log.info("%s fold %d: %d proteins", comp, f, len(acc))


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("component", choices=COMPONENTS)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--seeds", type=int, default=None, help="default: 3 for mlp, 1 for the GNNs")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args(argv)
    seeds = a.seeds if a.seeds is not None else (3 if a.component == "mlp" else 1)
    run_fold(a.component, a.fold, seeds, a.device, a.threads)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
