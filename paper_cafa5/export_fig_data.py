#!/usr/bin/env python
"""Small data files for the "where each method works" figures, computed ONCE on the cluster (CPU).

    python paper_cafa5/export_fig_data.py                       # all steps
    python paper_cafa5/export_fig_data.py --only terms,copy     # steps that never read the final ground truth
    python paper_cafa5/export_fig_data.py --zs-run v3           # zero-shot run for the method table (default v2)

Writes ``reports/cafa5/fig_data/`` (copy the folder to the laptop; ``paper_cafa5/fig_where.py`` draws from it). Every file
is a plain TSV up to 10 MB and is gzipped (``.gz``) above that; ``manifest.json`` lists files, sizes, sources and the
methods found. Steps:

  terms     OUT-OF-FOLD, term-centric. For every held-out fold, aspect and term with at least one held-out positive: the
            fold-visible training count, positives, prevalence and the average precision of every method with OOF scores
            (frozen components mlp, knn, blast, net, gnn and gnn_go if present; the extension stacker ``stack_plus`` if
            ``run fit --only plus --save-oof`` has run; the zero-shot link predictor of ``--zs-run``)
            -> method_ap_by_term.tsv, and visible_counts.tsv (fold-visible count of every annotated term; fold -1 = all
            training proteins, the final models)
  proteins  per evaluation protein: taxon and species, STRING degree, ProtT5 cosine to the nearest OTHER training
            protein, and the bins used by the figures (fixed here, before any score is looked at: novelty quintiles of
            the cosine over the evaluation proteins; no network / degree quartiles; the eight species with most
            evaluation proteins, the rest "other") -> protein_props.tsv
  groups    CAFA5 FINAL GROUND TRUTH, protein-centric: wFmax per model, cell and bin with 95% bootstrap intervals, with
            paper_data.py's scoring (joint resampling, threshold re-maximised and at the model's own threshold); one line
            in reports/cafa5/final_runs.log, as every rescoring -> groups_where.tsv
  copy      go-basic.obo and IA_t0.tsv of the CAFA5 evaluation, for GO names, structure and IA on the laptop
  novelty   OUT-OF-FOLD, term-centric within protein novelty bins: each held-out protein's ProtT5 cosine to its nearest
            fold-visible training protein, quintiles over all held-out proteins; per fold, aspect, bin and term with a
            positive in the bin, the AP of every method -> novelty_ap_by_term.tsv (paper_cafa5/fig_explain.py winner)

No model is trained and no configuration is chosen here; ``groups`` rescores existing prediction files only.
"""

from __future__ import annotations

import argparse
import datetime as dt
import gzip
import importlib.util
import json
import logging
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

log = logging.getLogger("export_fig_data")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "cafa5" / "fig_data"
MAX_BYTES = 10_000_000  # larger outputs are gzipped (tests/test_repo_hygiene.py allows tracked files up to this size)
ASPECTS = ("BPO", "MFO", "CCO")
FROZEN_METHODS = ("mlp", "knn", "blast", "net", "gnn", "gnn_go")
FINAL_MODELS = (  # models scored per bin (prediction folders of paper_data.prediction_dirs)
    "rel_blast_CAFA5", "rel_prott5_cosine_3", "rel_all_evidence", "mlp", "net_full", "gnn", "gnn_go",
    "fuse_seq", "fuse_gnn", "fuse_all", "fuse_all_gnn", "stack", "stack_all", "zero_shot",
)  # fmt: skip
STEPS = ("terms", "proteins", "groups", "copy", "novelty")
N_SPECIES = 8


# ------------------------------------------------------------------------------------------ output


def shown(p: Path) -> str:
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


def write_table(df: pd.DataFrame, name: str, out: Path) -> Path:
    """``name`` as TSV, gzipped when larger than MAX_BYTES; the other variant is removed so only one copy exists."""
    out.mkdir(parents=True, exist_ok=True)
    plain, gz = out / name, out / f"{name}.gz"
    df.to_csv(plain, sep="\t", index=False)
    if plain.stat().st_size > MAX_BYTES:
        with open(plain, "rb") as src, gzip.open(gz, "wb", compresslevel=9) as dst:
            shutil.copyfileobj(src, dst)
        plain.unlink()
        path = gz
    else:
        gz.unlink(missing_ok=True)
        path = plain
    if path.stat().st_size > MAX_BYTES:
        log.warning("%s is %.1f MB even gzipped: over the repository limit", path.name, path.stat().st_size / 1e6)
    log.info("wrote %s (%d rows, %.1f MB)", shown(path), len(df), path.stat().st_size / 1e6)
    return path


def copy_file(src: Path, out: Path) -> Path | None:
    if not src.exists():
        log.warning("%s missing: not copied", src)
        return None
    out.mkdir(parents=True, exist_ok=True)
    plain, gz = out / src.name, out / f"{src.name}.gz"
    if src.stat().st_size > MAX_BYTES:
        with open(src, "rb") as s, gzip.open(gz, "wb", compresslevel=9) as d:
            shutil.copyfileobj(s, d)
        plain.unlink(missing_ok=True)
        return gz
    shutil.copyfile(src, plain)
    gz.unlink(missing_ok=True)
    return plain


def load_paper_data():
    spec = importlib.util.spec_from_file_location("paper_data", ROOT / "paper_cafa5" / "paper_data.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------------------------------ AP on sparse columns


def average_precision_sparse(vals: np.ndarray, is_pos: np.ndarray, n_pos: int, n: int) -> float:
    """sklearn's average_precision_score for a column stored sparsely: ``vals``/``is_pos`` are the stored (score > 0)
    cells, every other cell scores 0. Ties are one threshold, as in sklearn; at threshold 0 all ``n`` cells are
    predicted, so positives without a stored score add ``(unstored / n_pos) * (n_pos / n)``."""
    if n_pos == 0:
        return float("nan")
    keep = vals > 0
    v, y = vals[keep], is_pos[keep]
    ap, tp_stored = 0.0, 0
    if len(v):
        order = np.argsort(-v, kind="stable")
        v, y = v[order], y[order]
        tp = np.cumsum(y)
        last = np.r_[v[1:] != v[:-1], True]
        tp_t, cnt_t = tp[last], np.flatnonzero(last) + 1
        ap = float(np.sum(np.diff(np.r_[0, tp_t]) / n_pos * (tp_t / cnt_t)))
        tp_stored = int(tp[-1])
    unstored = n_pos - tp_stored
    if unstored > 0:
        ap += unstored / n_pos * (n_pos / n)
    return ap


def column_aps(m: sp.csc_matrix, y: sp.csc_matrix, cols: np.ndarray) -> np.ndarray:
    """AP of the listed columns of score matrix ``m`` against labels ``y`` (same rows)."""
    n = y.shape[0]
    mark = np.zeros(n, dtype=bool)
    out = np.full(len(cols), np.nan)
    for i, t in enumerate(cols):
        pos = y.indices[y.indptr[t] : y.indptr[t + 1]]
        mark[pos] = True
        r = m.indices[m.indptr[t] : m.indptr[t + 1]]
        out[i] = average_precision_sparse(m.data[m.indptr[t] : m.indptr[t + 1]], mark[r], len(pos), n)
        mark[pos] = False
    return out


# ------------------------------------------------------------------------------------------ step: terms


def align(m: sp.spmatrix, src_acc: list[str], dst_acc: list[str]) -> sp.csr_matrix:
    if list(src_acc) == list(dst_acc):
        return m.tocsr()
    pos = {a: i for i, a in enumerate(src_acc)}
    idx = np.array([pos.get(a, -1) for a in dst_acc])
    out = m.tocsr()[np.maximum(idx, 0)]
    if (idx < 0).any():
        out = sp.diags((idx >= 0).astype(np.float32)) @ out
    return out.tocsr()


def method_sources(zs_run: str) -> dict[str, callable]:
    """method -> loader(f, asp, ctx, q_acc) returning a (held-out rows x aspect terms) matrix, or None if missing."""
    from cafa5stack import OOF as FROZEN_OOF
    from cafa5stack.extensions import DATA as EXT_DATA

    def frozen(name, root=FROZEN_OOF):
        def load(f, asp, q_acc):
            p = root / name / f"fold{f}_{asp}.npz"
            if not p.exists():
                return None
            src = (FROZEN_OOF / f"rows_fold{f}.txt").read_text().split()
            return align(sp.load_npz(p), src, q_acc)

        return load

    def zero_shot(f, asp, q_acc):
        from cafa5stack.extensions.zero_shot import run_dir

        p = run_dir(zs_run) / f"fold{f}_{asp}_raw.npz"
        return sp.load_npz(p).tocsr() if p.exists() else None  # rows already in held-out order

    out = {m: frozen(m) for m in FROZEN_METHODS}
    out["stack_plus"] = frozen("stack_plus", EXT_DATA / "oof")
    out["zero_shot"] = zero_shot
    return out


def step_terms(out: Path, zs_run: str, k: int = 5) -> dict:
    from cafa5stack.oof import load_ctx

    ctx = load_ctx()
    train = ctx.proteins.is_train.to_numpy()
    acc_all = ctx.proteins.accession.to_numpy()
    sources = method_sources(zs_run)
    found: dict[str, int] = {m: 0 for m in sources}
    rows, counts_rows = [], []
    for asp in ASPECTS:
        terms = np.asarray(ctx.terms[asp])
        lab = ctx.labels[asp].tocsr()
        allc = np.asarray(lab[train].sum(axis=0)).ravel()
        nz = np.flatnonzero(allc)
        counts_rows.append(pd.DataFrame({"fold": -1, "aspect": asp, "go_id": terms[nz], "count": allc[nz].astype(int)}))
        for f in range(k):
            vis = train & (ctx.fold != f)
            vc = np.asarray(lab[vis].sum(axis=0)).ravel()
            nz = np.flatnonzero(vc)
            counts_rows.append(pd.DataFrame({"fold": f, "aspect": asp, "go_id": terms[nz], "count": vc[nz].astype(int)}))
            q = ctx.rows_of(f)
            q_acc = list(acc_all[q])
            y = lab[q].tocsc()
            n_pos = np.diff(y.indptr)
            cols = np.flatnonzero(n_pos > 0)
            d = {
                "fold": f, "aspect": asp, "go_id": terms[cols], "term_col": cols, "visible_count": vc[cols].astype(int),
                "n_pos": n_pos[cols], "prevalence": n_pos[cols] / len(q),
            }  # fmt: skip
            for m, load in sources.items():
                mat = load(f, asp, q_acc)
                if mat is None:
                    continue
                if mat.shape != y.shape:
                    log.warning("%s fold %d %s: shape %s, labels %s: skipped", m, f, asp, mat.shape, y.shape)
                    continue
                d[f"ap_{m}"] = column_aps(mat.tocsc(), y, cols)
                found[m] += 1
            rows.append(pd.DataFrame(d))
            log.info("terms %s fold %d: %d terms with held-out positives", asp, f, len(cols))
    t = pd.concat(rows, ignore_index=True)
    complete = [m for m, c in found.items() if c == k * len(ASPECTS)]
    partial = [m for m, c in found.items() if 0 < c < k * len(ASPECTS)]
    for m in partial:  # a method missing in some fold/aspect would bias the comparison: drop it
        log.warning("%s has OOF scores for only %d of %d fold-aspects: dropped", m, found[m], k * len(ASPECTS))
        t = t.drop(columns=f"ap_{m}")
    write_table(t, "method_ap_by_term.tsv", out)
    write_table(pd.concat(counts_rows, ignore_index=True), "visible_counts.tsv", out)
    return {"methods": complete, "dropped_partial": partial, "missing": [m for m, c in found.items() if c == 0],
            "zs_run": zs_run}  # fmt: skip


def step_novelty(out: Path, zs_run: str, k: int = 5) -> dict:
    from cafa5.data import PROCESSED
    from cafa5stack.oof import load_ctx

    ctx = load_ctx()
    train = ctx.proteins.is_train.to_numpy()
    acc_all = ctx.proteins.accession.to_numpy()
    x = np.load(PROCESSED / "x_prott5.npy", mmap_mode="r")
    cos = {}
    for f in range(k):
        q = ctx.rows_of(f)
        cos[f] = nearest_training_cosine(x, q, train & (ctx.fold != f))  # q is not visible: no self match
        log.info("novelty fold %d: %d held-out proteins", f, len(q))
    allc = pd.Series(np.concatenate([cos[f] for f in range(k)]))
    edges = np.quantile(allc, [0.2, 0.4, 0.6, 0.8])
    names = ["Q1 most novel", "Q2", "Q3", "Q4", "Q5 closest"]
    sources = method_sources(zs_run)
    rows = []
    for asp in ASPECTS:
        terms = np.asarray(ctx.terms[asp])
        lab = ctx.labels[asp].tocsr()
        for f in range(k):
            q = ctx.rows_of(f)
            vc = np.asarray(lab[train & (ctx.fold != f)].sum(axis=0)).ravel()
            mats = {m: load(f, asp, list(acc_all[q])) for m, load in sources.items()}
            mats = {m: v.tocsr() for m, v in mats.items() if v is not None and v.shape == (len(q), lab.shape[1])}
            b = np.searchsorted(edges, cos[f])
            for bi, nm in enumerate(names):
                idx = np.flatnonzero(b == bi)
                y = lab[q[idx]].tocsc()
                n_pos = np.diff(y.indptr)
                cols = np.flatnonzero(n_pos > 0)
                d = {"fold": f, "aspect": asp, "novelty_bin": nm, "go_id": terms[cols], "visible_count": vc[cols].astype(int),
                     "n_pos": n_pos[cols], "prevalence": n_pos[cols] / max(len(idx), 1)}  # fmt: skip
                for m, mat in mats.items():
                    d[f"ap_{m}"] = column_aps(mat[idx].tocsc(), y, cols)
                rows.append(pd.DataFrame(d))
    write_table(pd.concat(rows, ignore_index=True), "novelty_ap_by_term.tsv", out)
    return {"edges": [float(e) for e in edges], "zs_run": zs_run}


# ------------------------------------------------------------------------------------------ step: proteins


def nearest_training_cosine(x: np.ndarray, query: np.ndarray, train: np.ndarray, chunk: int = 1024) -> np.ndarray:
    """Cosine of each query row to its nearest training row other than itself."""
    tr = np.flatnonzero(train)
    xt = np.asarray(x[tr], dtype=np.float32)
    xt /= np.maximum(np.linalg.norm(xt, axis=1, keepdims=True), 1e-8)
    pos_in_tr = {r: i for i, r in enumerate(tr)}
    out = np.full(len(query), np.nan, dtype=np.float32)
    for s in range(0, len(query), chunk):
        qr = query[s : s + chunk]
        xq = np.asarray(x[qr], dtype=np.float32)
        xq /= np.maximum(np.linalg.norm(xq, axis=1, keepdims=True), 1e-8)
        sims = xq @ xt.T
        for i, r in enumerate(qr):
            j = pos_in_tr.get(int(r))
            if j is not None:
                sims[i, j] = -np.inf
        out[s : s + chunk] = sims.max(axis=1)
    return out


def quantile_bins(v: pd.Series, q: int, names: list[str]) -> pd.Series:
    codes = pd.qcut(v.rank(method="first"), q, labels=False)
    edges = v.groupby(codes).agg(["min", "max"])
    labels = {c: f"{names[c]} ({edges.loc[c, 'min']:.3g}-{edges.loc[c, 'max']:.3g})" for c in edges.index}
    return codes.map(labels)


def step_proteins(out: Path) -> pd.DataFrame:
    from cafa5 import RAW
    from cafa5.data import PROCESSED
    from cafa5.mlp import read_fasta_taxa

    pdm = load_paper_data()
    ctx = pdm.build_ctx(argparse.Namespace(), need_graph=True)
    proteins = ctx.proteins
    taxa = proteins.taxon.to_numpy().copy()
    zero = taxa <= 0
    if zero.any():
        fill = read_fasta_taxa(RAW / "kaggle" / "testsuperset.fasta")
        taxa[zero] = [fill.get(a, 0) for a in proteins.accession[zero]]
    ev = ctx.ev_rows
    x = np.load(PROCESSED / "x_prott5.npy", mmap_mode="r")
    train = proteins.is_train.to_numpy()
    log.info("nearest training neighbour (ProtT5 cosine) for %d evaluation proteins", len(ev))
    cos = nearest_training_cosine(x, ev, train)
    deg = np.diff(ctx.comb.indptr)[ev]
    d = pd.DataFrame({"accession": ctx.ev, "taxon": taxa[ev].astype(int), "string_degree": deg.astype(int),
                      "has_network": deg > 0, "nn_cosine": cos})  # fmt: skip
    names = pdm.read_names(set(d.taxon.unique()))
    d["species"] = d.taxon.map(names).fillna(d.taxon.astype(str))
    d["novelty_bin"] = quantile_bins(d.nn_cosine, 5, ["Q1 most novel", "Q2", "Q3", "Q4", "Q5 closest"])
    d["degree_bin"] = "no network"
    with_net = d.has_network
    d.loc[with_net, "degree_bin"] = quantile_bins(d.loc[with_net, "string_degree"].astype(float), 4,
                                                  ["degree Q1", "degree Q2", "degree Q3", "degree Q4"])  # fmt: skip
    top = d.species.value_counts().index[:N_SPECIES]
    d["species_bin"] = np.where(d.species.isin(top), d.species, "other")
    write_table(d, "protein_props.tsv", out)
    return d


# ------------------------------------------------------------------------------------------ step: groups


def step_groups(out: Path, models: tuple[str, ...], boot: int, seed: int, resample: str) -> list[str]:
    from cafa5 import EVAL
    from cafa5stack import report

    props_path = next((p for p in (out / "protein_props.tsv", out / "protein_props.tsv.gz") if p.exists()), None)
    if props_path is None:
        raise SystemExit("protein_props.tsv missing: run the proteins step first")
    props = pd.read_csv(props_path, sep="\t")
    groups = {g: dict(zip(props.accession, props[f"{g}_bin"], strict=True)) for g in ("novelty", "degree", "species")}
    pdm = load_paper_data()
    files = pdm.prediction_dirs()
    chosen = {m: files[m] for m in models if m in files}
    missing = [m for m in models if m not in files]
    if missing:
        log.warning("no prediction files for %s: skipped", ", ".join(missing))
    cells = report.load_cells(EVAL, EVAL / "go-basic.obo")
    with open(ROOT / "reports" / "cafa5" / "final_runs.log", "a") as f:
        f.write(f"{dt.datetime.now().isoformat(timespec='seconds')}\texport_fig_data\tboot={boot} resample={resample} "
                f"models={len(chosen)} groups=novelty,degree,species (rescoring of frozen prediction files, "
                f"no new configuration)\n")  # fmt: skip
    weights = pdm.make_weights(cells, boot, seed, resample)
    rows = []
    for m, d in chosen.items():
        log.info("scoring %s per bin", m)
        res = pdm.score_model(m, d, cells, weights, groups)
        for key in res["groups"]:
            remax, fixed = pdm.series(res, key), pdm.series(res, key, fixed=True)
            for c in [*pdm.ALL_CELLS, "ranking"]:
                (pv, pb, n), (fv, fb, _) = remax[c], fixed[c]
                lo, hi = pdm.interval(pb)
                flo, fhi = pdm.interval(fb)
                rows.append({"model": m, "grouping": key[0], "label": key[1], "cell": pdm.cell_name(c), "n": n,
                             "wFmax": pv, "lo": lo, "hi": hi, "wFmax_own_threshold": fv, "lo_own_threshold": flo,
                             "hi_own_threshold": fhi})  # fmt: skip
    write_table(pd.DataFrame(rows), "groups_where.tsv", out)
    return list(chosen)


# ------------------------------------------------------------------------------------------ main


def git_commit() -> str:
    r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False)
    return r.stdout.strip() or "unknown"


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default=",".join(STEPS), help=f"comma-separated steps of {STEPS}")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--zs-run", default="v2")
    ap.add_argument("--models", default=",".join(FINAL_MODELS))
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resample", choices=["joint", "cell"], default="joint")
    a = ap.parse_args(argv)
    steps = [s.strip() for s in a.only.split(",") if s.strip()]
    unknown = set(steps) - set(STEPS)
    if unknown:
        ap.error(f"unknown steps {sorted(unknown)}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    mpath = out / "manifest.json"
    manifest = json.loads(mpath.read_text()) if mpath.exists() else {"steps": {}}
    for s in steps:
        info: dict = {"time": dt.datetime.now().isoformat(timespec="seconds"), "commit": git_commit()}
        if s == "terms":
            info.update(step_terms(out, a.zs_run))
        elif s == "proteins":
            d = step_proteins(out)
            info["proteins"] = len(d)
        elif s == "groups":
            info["models"] = step_groups(out, tuple(m for m in a.models.split(",") if m), a.boot, a.seed, a.resample)
            info.update(boot=a.boot, seed=a.seed, resample=a.resample)
        elif s == "novelty":
            info.update(step_novelty(out, a.zs_run))
        elif s == "copy":
            from cafa5 import EVAL

            info["files"] = [str(p.name) for p in (copy_file(EVAL / "go-basic.obo", out), copy_file(EVAL / "IA_t0.tsv", out)) if p]
        manifest["steps"][s] = info
    manifest["files"] = {p.name: p.stat().st_size for p in sorted(out.iterdir()) if p.is_file() and p.name != "manifest.json"}
    mpath.write_text(json.dumps(manifest, indent=1) + "\n")
    log.info("manifest: %s", shown(mpath))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
