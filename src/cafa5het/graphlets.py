"""Graphlets of the STRING graph and the GO-BP term groups whose proteins sit in particular network positions.

Graphlet degree vectors (Przulj 2007; Milenkovic & Przulj 2008): for every protein, how often it touches each
of the 15 orbits of the connected graphlets on 2-4 nodes (orbit 0 = degree, 3 = triangle, 7 = star centre, 14
= 4-clique, ...). ``orbits.c`` counts non-induced subgraphs in about sum d(v)^2 time; ``to_induced`` turns
them into the usual induced counts with an integer triangular system derived here from the nine graphlets, so
the C code needs no case analysis. ``brute_force`` (all 3- and 4-node subsets) checks both on small graphs.

    python -m cafa5het.graphlets orbits [--min-score 700]   # STRING combined score >= 700, all CAFA5 proteins
    python -m cafa5het.graphlets associate [--depth 4]      # BP groups x orbits; topology-only prediction

``associate`` works on the training proteins that are in the graph and have an experimental BP annotation. A
group is a BP term at ``--depth`` below the root (shortest is_a / part_of path, as
``paper_cafa5/term_groups.py``) with its descendants; a protein belongs to it when its propagated labels
contain the term. Per group and orbit: logistic regression of membership on log(1 + orbit count), with log
degree, log(1 + MF and CC annotation count) as study intensity, and the species as controls;
Benjamini-Hochberg over all tests. Per group: cross-validated AUC (the stacker's folds) of the 15 log orbit
counts with the controls, minus that of degree with the controls: how much the local wiring adds beyond how
connected a protein is. Experimental labels of training proteins only; nothing reads the final ground truth.

Outputs: ``data_cafa5het/graphlets/orbits_s<score>.npz``; ``reports/cafa5het/graphlets/s<score>/``
(``orbit_stats.tsv``, ``assoc_d<depth>.tsv``, ``groups_d<depth>.tsv``, ``RESULTS.md``); copies of the two
group tables in ``reports/cafa5/fig_data/`` for ``paper_cafa5/fig_graphlets.py``.
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

log = logging.getLogger(__name__)

N_ORBITS = 15
ORBIT_NAMES = (
    "degree",
    "path end (2 hops)",
    "path middle",
    "triangle",
    "4-path end",
    "4-path inner",
    "star leaf",
    "star centre",
    "4-cycle",
    "paw tail",
    "paw triangle node",
    "paw centre",
    "diamond side",
    "diamond spine",
    "4-clique",
)
SRC = Path(__file__).with_name("orbits.c")


# ------------------------------------------------------------------------------------------ orbit definitions


def orbit_of(nodes: tuple[int, ...], edges: set[tuple[int, int]], v: int) -> int | None:
    """Orbit (0-14) of ``v`` in the graph on ``nodes`` with ``edges``; None when it is not connected."""
    k = len(nodes)
    deg = {x: 0 for x in nodes}
    for a, b in edges:
        deg[a] += 1
        deg[b] += 1
    seen, stack = {nodes[0]}, [nodes[0]]
    while stack:
        x = stack.pop()
        for a, b in edges:
            for p, q in ((a, b), (b, a)):
                if p == x and q not in seen:
                    seen.add(q)
                    stack.append(q)
    if len(seen) != k:
        return None
    ne, dv = len(edges), deg[v]
    if k == 2:
        return 0
    if k == 3:
        return 3 if ne == 3 else (1 if dv == 1 else 2)
    if ne == 3:
        if max(deg.values()) == 3:
            return 7 if dv == 3 else 6
        return 4 if dv == 1 else 5
    if ne == 4:
        if max(deg.values()) == 2:
            return 8
        return {1: 9, 2: 10, 3: 11}[dv]
    if ne == 5:
        return 12 if dv == 2 else 13
    return 14


def brute_force(n: int, edges) -> np.ndarray:
    """Induced orbit counts (n x 15) from every 2-, 3- and 4-node subset. Small graphs only (tests)."""
    es = {(min(a, b), max(a, b)) for a, b in edges}
    out = np.zeros((n, N_ORBITS), dtype=np.int64)
    for a, b in es:
        out[a, 0] += 1
        out[b, 0] += 1
    for k in (3, 4):
        for nodes in itertools.combinations(range(n), k):
            sub = {e for e in itertools.combinations(nodes, 2) if e in es}
            for v in nodes:
                o = orbit_of(nodes, sub, v)
                if o is not None:
                    out[v, o] += 1
    return out


@lru_cache(maxsize=1)
def conversion() -> np.ndarray:
    """M (15 x 15, integer, unit upper triangular): non-induced count N_i = sum_j M[i, j] * induced count O_j.

    M[i, j] = the number of spanning connected subgraphs of orbit j's graphlet in which v is in orbit i, for
    v in orbit j."""
    examples = {  # one graphlet per orbit, v = node 0
        0: (2, [(0, 1)]),
        1: (3, [(0, 1), (1, 2)]),
        2: (3, [(0, 1), (0, 2)]),
        3: (3, [(0, 1), (0, 2), (1, 2)]),
        4: (4, [(0, 1), (1, 2), (2, 3)]),
        5: (4, [(0, 1), (0, 2), (2, 3)]),
        6: (4, [(0, 1), (1, 2), (1, 3)]),
        7: (4, [(0, 1), (0, 2), (0, 3)]),
        8: (4, [(0, 1), (1, 2), (2, 3), (0, 3)]),
        9: (4, [(0, 1), (1, 2), (1, 3), (2, 3)]),
        10: (4, [(0, 1), (0, 2), (1, 2), (1, 3)]),
        11: (4, [(0, 1), (0, 2), (1, 2), (0, 3)]),
        12: (4, [(0, 1), (0, 2), (1, 2), (1, 3), (2, 3)]),
        13: (4, [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3)]),
        14: (4, [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]),
    }
    m = np.zeros((N_ORBITS, N_ORBITS), dtype=np.int64)
    for j, (k, es) in examples.items():
        nodes = tuple(range(k))
        if orbit_of(nodes, set(es), 0) != j:
            raise AssertionError(f"example of orbit {j} is wrong")
        for r in range(1, len(es) + 1):
            for sub in itertools.combinations(es, r):
                if len({x for e in sub for x in e}) != k:  # non-induced patterns span the same nodes
                    continue
                i = orbit_of(nodes, set(sub), 0)
                if i is not None:
                    m[i, j] += 1
    if not (np.diag(m) == 1).all() or np.tril(m, -1).any():
        raise AssertionError("conversion matrix is not unit upper triangular")
    return m


def to_induced(noninduced: np.ndarray) -> np.ndarray:
    """Induced orbit counts from non-induced ones (exact integer back substitution, row by row)."""
    nn = np.asarray(noninduced, dtype=np.int64)
    m = conversion()
    out = np.zeros_like(nn)
    for i in range(N_ORBITS - 1, -1, -1):
        out[:, i] = nn[:, i] - out[:, i + 1 :] @ m[i, i + 1 :]
    if (out < 0).any():
        raise ValueError("negative induced orbit count: the non-induced counts are inconsistent")
    return out


# ------------------------------------------------------------------------------------------ the C counter


def compile_counter(dest_dir: Path) -> Path:
    """Compile ``orbits.c`` into ``dest_dir`` (on the machine that runs it: -march=native)."""
    cc = shutil.which("gcc") or shutil.which("cc")
    if cc is None:
        raise RuntimeError("no C compiler (gcc / cc) on the PATH: load one (module load gcc) and retry")
    dest_dir.mkdir(parents=True, exist_ok=True)
    exe = dest_dir / "orbits"
    cmd = [cc, "-O3", "-march=native", "-o", str(exe), str(SRC), "-lm"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:  # -march=native is not known everywhere
        r = subprocess.run([cc, "-O3", "-o", str(exe), str(SRC), "-lm"], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"compiling {SRC} failed:\n{r.stderr}")
    return exe


def edge_list(adj: sp.spmatrix) -> tuple[np.ndarray, np.ndarray]:
    """Undirected simple edges (u < v) of a symmetric adjacency (nonzero = edge; the diagonal is ignored)."""
    a = sp.triu(adj.tocsr(), k=1).tocoo()
    keep = a.data != 0
    u, v = a.row[keep].astype(np.int64), a.col[keep].astype(np.int64)
    key = np.unique(u * adj.shape[0] + v)
    return (key // adj.shape[0]).astype(np.int32), (key % adj.shape[0]).astype(np.int32)


def count_orbits(adj: sp.spmatrix, exe: Path | None = None, workdir: Path | None = None) -> np.ndarray:
    """Induced orbit counts (n x 15, int64) of the graph ``adj`` with the C counter."""
    n = adj.shape[0]
    if adj.shape != (n, n):
        raise ValueError("adjacency must be square")
    u, v = edge_list(adj)
    with tempfile.TemporaryDirectory(dir=workdir) as tmp:
        tmp = Path(tmp)
        exe = exe or compile_counter(tmp)
        ein, eout = tmp / "edges.bin", tmp / "orbits.bin"
        with open(ein, "wb") as fh:
            np.array([n, len(u)], dtype=np.int64).tofile(fh)
            np.column_stack([u, v]).astype(np.int32).tofile(fh)
        r = subprocess.run([str(exe), str(ein), str(eout)], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"orbit counter failed ({r.returncode}): {r.stderr}")
        noninduced = np.fromfile(eout, dtype=np.int64).reshape(n, N_ORBITS)
    return to_induced(noninduced)


# ------------------------------------------------------------------------------------------ statistics


def logistic(x: np.ndarray, y: np.ndarray, lam: float = 1.0, max_iter: int = 50, tol: float = 1e-8):
    """Ridge-stabilised logistic regression by Newton steps (column 0 = intercept, not penalised).

    Returns (beta, standard errors from the penalised information). The small penalty only keeps a group
    that one species separates perfectly from diverging; with tens of thousands of proteins it does not
    move the other estimates."""
    n, p = x.shape
    pen = np.full(p, float(lam))
    pen[0] = 0.0
    beta = np.zeros(p)
    rate = min(max(y.mean(), 1e-6), 1 - 1e-6)
    beta[0] = np.log(rate / (1 - rate))

    def objective(b: np.ndarray) -> float:  # penalised log-likelihood
        eta = x @ b
        return float(np.sum(y * eta - np.logaddexp(0.0, eta)) - 0.5 * np.sum(pen * b * b))

    obj = objective(beta)
    info = None
    for _ in range(max_iter):
        eta = np.clip(x @ beta, -30, 30)
        mu = 1 / (1 + np.exp(-eta))
        w = mu * (1 - mu)
        grad = x.T @ (y - mu) - pen * beta
        info = (x * w[:, None]).T @ x + np.diag(pen)
        step = np.linalg.solve(info, grad)
        # damped Newton: halve the step until the penalised likelihood does not drop (plain Newton steps can
        # overshoot and oscillate when orbits are collinear or a species nearly separates a group)
        t = 1.0
        for _ in range(40):
            new = objective(beta + t * step)
            if new >= obj - 1e-12:
                break
            t *= 0.5
        beta = beta + t * step
        obj = new
        if np.max(np.abs(t * step)) < tol:
            break
    eta = np.clip(x @ beta, -30, 30)
    mu = 1 / (1 + np.exp(-eta))
    info = (x * (mu * (1 - mu))[:, None]).T @ x + np.diag(pen)
    cov = np.linalg.inv(info)
    return beta, np.sqrt(np.clip(np.diag(cov), 0, None))


def auc(score: np.ndarray, y: np.ndarray) -> float:
    """Area under the ROC curve (ties count half)."""
    y = np.asarray(y, dtype=bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = pd.Series(score).rank(method="average").to_numpy()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def bh(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg q-values."""
    p = np.asarray(p, dtype=float)
    q = np.full(len(p), np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    if len(ok) == 0:
        return q
    order = ok[np.argsort(p[ok])]
    ranked = p[order] * len(ok) / np.arange(1, len(ok) + 1)
    q[order] = np.minimum(np.minimum.accumulate(ranked[::-1])[::-1], 1.0)
    return q


def standardise(x: np.ndarray) -> np.ndarray:
    sd = x.std(axis=0)
    return (x - x.mean(axis=0)) / np.where(sd > 0, sd, 1.0)


def design(controls: np.ndarray, extra: np.ndarray | None = None) -> np.ndarray:
    cols = [np.ones((len(controls), 1)), controls]
    if extra is not None:
        cols.append(extra.reshape(len(controls), -1))
    return np.hstack(cols)


def cv_auc(x: np.ndarray, y: np.ndarray, folds: np.ndarray, lam: float) -> float:
    """AUC of out-of-fold logistic scores, pooled over the folds."""
    score = np.full(len(y), np.nan)
    for f in np.unique(folds):
        te = folds == f
        tr = ~te
        if y[tr].all() or not y[tr].any():
            return float("nan")
        beta, _ = logistic(x[tr], y[tr].astype(float), lam)
        score[te] = x[te] @ beta
    return auc(score, y)


def associate_arrays(
    orbits: np.ndarray, members: np.ndarray, controls: np.ndarray, folds: np.ndarray, lam: float = 1.0
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Orbit effects and topology-only prediction for every group (column of ``members``) in one population.

    ``orbits`` (n x 15, induced counts), ``members`` (n x groups, bool), ``controls`` (n x c, scaled; degree
    is added here), ``folds`` (n, ints). Returns (one row per group and orbit 1-14, one row per group)."""
    logo = standardise(np.log1p(orbits.astype(float)))
    base = np.hstack([logo[:, :1], controls])  # log degree + controls
    x_deg = design(base)
    x_all = design(np.hstack([base, logo[:, 1:]]))
    rows, grows = [], []
    for g in range(members.shape[1]):
        y = members[:, g].astype(bool)
        for k in range(1, N_ORBITS):
            beta, se = logistic(design(base, logo[:, k]), y.astype(float), lam)
            rows.append({"group": g, "orbit": k, "beta": beta[-1], "se": se[-1]})
        a_deg, a_all = cv_auc(x_deg, y, folds, lam), cv_auc(x_all, y, folds, lam)
        grows.append(
            {
                "group": g,
                "n_pos": int(y.sum()),
                "auc_degree": a_deg,
                "auc_graphlets": a_all,
                "delta_auc": a_all - a_deg,
            }
        )
    assoc = pd.DataFrame(rows)
    assoc["z"] = assoc["beta"] / assoc["se"]
    from scipy.stats import norm

    assoc["p"] = 2 * norm.sf(np.abs(assoc["z"]))
    assoc["q"] = bh(assoc["p"].to_numpy())
    return assoc, pd.DataFrame(grows)


# ------------------------------------------------------------------------------------------ GO groups


def depths(parents: list[list[int]], roots: list[int]) -> np.ndarray:
    """Shortest distance from the nearest root over parent -> child edges; -1 when unreachable."""
    n = len(parents)
    children: list[list[int]] = [[] for _ in range(n)]
    for c, ps in enumerate(parents):
        for p in ps:
            children[p].append(c)
    d = np.full(n, -1, dtype=np.int64)
    frontier = list(roots)
    for r in roots:
        d[r] = 0
    while frontier:
        nxt = []
        for t in frontier:
            for c in children[t]:
                if d[c] < 0:
                    d[c] = d[t] + 1
                    nxt.append(c)
        frontier = nxt
    return d


def top_orbits(assoc: pd.DataFrame, k: int = 3, q_max: float = 0.05) -> dict[int, tuple[str, str]]:
    """Per group: the up-to-k most positive and most negative significant orbits, as text."""
    out = {}
    for g, s in assoc.groupby("group"):
        s = s[s["q"] < q_max]
        up = s[s["z"] > 0].nlargest(k, "z")
        down = s[s["z"] < 0].nsmallest(k, "z")
        fmt = lambda d: ", ".join(f"{int(o)} {ORBIT_NAMES[int(o)]}" for o in d["orbit"])  # noqa: E731
        out[int(g)] = (fmt(up), fmt(down))
    return out


# ------------------------------------------------------------------------------------------ the CAFA5 runs


def data_dir() -> Path:
    from cafa5het import ROOT

    return ROOT / "data_cafa5het" / "graphlets"


MAIN_SCORE = 700  # the threshold whose tables go to reports/cafa5/fig_data for the paper figure


def report_dir(min_score: int) -> Path:
    from cafa5het import REPORTS

    return REPORTS / "graphlets" / f"s{min_score}"


def string_graph(min_score: int):
    """The CAFA5 STRING combined-score graph at ``min_score`` (binary), over ``load_ctx``'s protein index."""
    from cafa5stack.oof import load_ctx, load_graphs

    ctx = load_ctx()
    comb, _, _ = load_graphs(ctx)
    a = comb.tocsr().copy()
    a.data = (a.data >= min_score / 1000 - 1e-6).astype(np.float32)  # weights are score / 1000 in float32
    a.eliminate_zeros()
    if min_score < 400:
        log.warning("the cached graph keeps edges from score 400 only; --min-score %d acts as 400", min_score)
    return ctx, a


def run_orbits(min_score: int) -> Path:
    ctx, a = string_graph(min_score)
    out_dir = data_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    o = count_orbits(a, workdir=out_dir)
    path = out_dir / f"orbits_s{min_score}.npz"
    np.savez_compressed(
        path,
        orbits=o,
        accession=ctx.proteins.accession.to_numpy().astype(str),
        min_score=min_score,
        edges=a.nnz // 2,
    )
    deg = o[:, 0]
    log.info(
        "orbits: %d proteins, %d in the graph, %d edges (score >= %d); mean degree %.1f; written %s",
        len(deg),
        int((deg > 0).sum()),
        a.nnz // 2,
        min_score,
        deg[deg > 0].mean(),
        path,
    )
    return path


def load_orbits(min_score: int, accessions) -> np.ndarray:
    z = np.load(data_dir() / f"orbits_s{min_score}.npz", allow_pickle=False)
    if not np.array_equal(z["accession"], np.asarray(accessions).astype(str)):
        raise ValueError("orbit counts are not aligned with the protein index: run `graphlets orbits` again")
    return z["orbits"]


def run_associate(min_score: int, depth: int, min_pos: int, lam: float, min_species: int) -> Path:
    from cafa5 import EVAL
    from cafa5.ontology import THESIS_RELS, GoGraph
    from cafa5.string_net import protein_taxa
    from cafa5stack.oof import load_ctx
    from gobp.ontology import parse_obo

    ctx = load_ctx()
    o = load_orbits(min_score, ctx.proteins.accession)
    lab = ctx.labels["BPO"].tocsr()
    train = ctx.proteins.is_train.to_numpy().astype(bool)
    pop = np.flatnonzero(train & (o[:, 0] > 0) & (lab.getnnz(axis=1) > 0) & (ctx.fold >= 0))
    go = GoGraph(EVAL / "go-basic.obo", rels=THESIS_RELS)
    root = go.index["GO:0008150"]
    d = depths(go.parents, [root])
    names = {t.id: t.name for t in parse_obo(EVAL / "go-basic.obo")}
    col = {t: j for j, t in enumerate(ctx.terms["BPO"])}
    cand = [go.ids[i] for i in np.flatnonzero((d == depth) & (go.aspect == "BPO")) if go.ids[i] in col]
    y_all = lab[pop][:, [col[t] for t in cand]].toarray() > 0
    keep = (y_all.sum(axis=0) >= min_pos) & ((~y_all).sum(axis=0) >= min_pos)
    groups = [t for t, k in zip(cand, keep, strict=True) if k]
    members = y_all[:, keep]
    log.info(
        "population: %d training proteins in the graph with a BP annotation; %d of %d depth-%d BP terms "
        "have >= %d",
        len(pop),
        len(groups),
        len(cand),
        depth,
        min_pos,
    )
    # controls: study intensity (MF + CC annotations, propagated) and species
    study = np.log1p(ctx.labels["MFO"].getnnz(axis=1) + ctx.labels["CCO"].getnnz(axis=1))[pop].astype(float)
    taxa = protein_taxa().taxon.to_numpy()[pop]
    counts = pd.Series(taxa).value_counts()
    big = [t for t in counts.index if counts[t] >= min_species]
    sp_cols = (
        np.column_stack([taxa == t for t in big[1:]]).astype(float)
        if len(big) > 1
        else np.zeros((len(pop), 0))
    )
    controls = np.hstack([standardise(study[:, None]), sp_cols])
    assoc, grp = associate_arrays(o[pop], members, controls, ctx.fold[pop], lam)
    ids = np.array(groups)
    for t in (assoc, grp):
        t.insert(0, "go_id", ids[t["group"].to_numpy()])
        t.insert(1, "name", [names.get(g, "") for g in t["go_id"]])
    assoc["orbit_name"] = [ORBIT_NAMES[k] for k in assoc["orbit"]]
    tops = top_orbits(assoc)
    grp["up"] = [tops[g][0] for g in grp["group"]]
    grp["down"] = [tops[g][1] for g in grp["group"]]
    assoc, grp = (
        assoc.drop(columns="group"),
        grp.drop(columns="group").sort_values("delta_auc", ascending=False),
    )
    stats = orbit_stats(o[pop])
    out = report_dir(min_score)
    out.mkdir(parents=True, exist_ok=True)
    stats.to_csv(out / "orbit_stats.tsv", sep="\t", index=False)
    assoc.to_csv(out / f"assoc_d{depth}.tsv", sep="\t", index=False, float_format="%.6g")
    grp.to_csv(out / f"groups_d{depth}.tsv", sep="\t", index=False, float_format="%.6g")
    from cafa5 import ROOT as C5ROOT

    if min_score == MAIN_SCORE:
        fd = C5ROOT / "reports" / "cafa5" / "fig_data"
        fd.mkdir(parents=True, exist_ok=True)
        assoc.to_csv(fd / f"graphlets_assoc_d{depth}.tsv", sep="\t", index=False, float_format="%.6g")
        grp.to_csv(fd / f"graphlets_groups_d{depth}.tsv", sep="\t", index=False, float_format="%.6g")
    meta = {
        "min_score": min_score,
        "depth": depth,
        "min_pos": min_pos,
        "lambda": lam,
        "proteins": int(len(pop)),
        "groups": len(groups),
        "species_controls": [int(t) for t in big[1:]],
        "reference_species": int(big[0]) if big else None,
    }
    (out / f"run_d{depth}.json").write_text(json.dumps(meta, indent=1) + "\n")
    write_results(out / "RESULTS.md", stats, assoc, grp, meta)
    return out


def orbit_stats(o: np.ndarray) -> pd.DataFrame:
    from scipy.stats import spearmanr

    deg = o[:, 0]
    rows = []
    for k in range(N_ORBITS):
        rho = spearmanr(o[:, k], deg).statistic if k else 1.0
        rows.append(
            {
                "orbit": k,
                "name": ORBIT_NAMES[k],
                "mean": float(o[:, k].mean()),
                "median": float(np.median(o[:, k])),
                "share_nonzero": float((o[:, k] > 0).mean()),
                "spearman_with_degree": float(rho),
            }
        )
    return pd.DataFrame(rows)


def write_results(
    path: Path, stats: pd.DataFrame, assoc: pd.DataFrame, grp: pd.DataFrame, meta: dict
) -> None:
    sig = assoc[assoc["q"] < 0.05]
    per_orbit = (
        sig.assign(dir=np.where(sig["z"] > 0, "enriched", "depleted"))
        .groupby(["orbit", "orbit_name", "dir"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )
    lines = [
        f"# Graphlets of the STRING graph and BP term groups (depth {meta['depth']})",
        "",
        f"STRING combined score >= {meta['min_score']}; {meta['proteins']} training proteins in the graph "
        f"with a BP annotation; {meta['groups']} groups with >= {meta['min_pos']} member proteins. Orbit "
        "effects: log odds of membership per SD of log(1 + orbit count), adjusted for log degree, MF + CC "
        "annotation count and species (q = Benjamini-Hochberg over all group x orbit tests). Delta AUC: "
        "cross-validated AUC of the 15 orbits with the controls minus that of degree "
        "with the controls.",
        "",
        "## Orbits",
        "",
        "| orbit | name | mean | share > 0 | Spearman with degree |",
        "|---|---|---|---|---|",
    ]
    for r in stats.itertuples():
        lines.append(
            f"| {r.orbit} | {r.name} | {r.mean:.3g} | {r.share_nonzero:.2f} | {r.spearman_with_degree:.2f} |"
        )
    lines += [
        "",
        "## Groups per orbit with q < 0.05",
        "",
        "| orbit | name | enriched | depleted |",
        "|---|---|---|---|",
    ]
    for k in range(1, N_ORBITS):
        r = per_orbit[per_orbit["orbit"] == k]
        up = int(r["enriched"].iloc[0]) if len(r) and "enriched" in r else 0
        down = int(r["depleted"].iloc[0]) if len(r) and "depleted" in r else 0
        lines.append(f"| {k} | {ORBIT_NAMES[k]} | {up} | {down} |")
    lines.append("")
    for title, part in (("highest", grp.head(15)), ("lowest", grp.tail(15).iloc[::-1])):
        lines += [
            f"## 15 groups with the {title} delta AUC",
            "",
            "| GO term | name | proteins | AUC degree | AUC graphlets | delta | enriched orbits "
            "| depleted orbits |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for r in part.itertuples():
            lines.append(
                f"| {r.go_id} | {r.name} | {r.n_pos} | {r.auc_degree:.3f} | {r.auc_graphlets:.3f} | "
                f"{r.delta_auc:+.3f} | {r.up} | {r.down} |"
            )
        lines.append("")
    path.write_text("\n".join(lines) + "\n")


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["orbits", "associate", "all"])
    ap.add_argument("--min-score", type=int, default=700, help="STRING combined score threshold (400-1000)")
    ap.add_argument("--depth", type=int, default=4, help="depth of the BP group terms below the root")
    ap.add_argument(
        "--min-pos", type=int, default=30, help="smallest group (member proteins in the population)"
    )
    ap.add_argument("--lam", type=float, default=1.0, help="ridge penalty of the logistic regressions")
    ap.add_argument(
        "--min-species", type=int, default=300, help="proteins a species needs to get its own control"
    )
    a = ap.parse_args(argv)
    if a.cmd in ("orbits", "all"):
        run_orbits(a.min_score)
    if a.cmd in ("associate", "all"):
        print(run_associate(a.min_score, a.depth, a.min_pos, a.lam, a.min_species))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
