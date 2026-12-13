"""Exact TreeSHAP of the stacker (sklearn HistGradientBoostingClassifier), in log-odds.

Shapley values with the tree's own conditional expectations ("path-dependent" TreeSHAP, Lundberg et al. 2020): for row
x, feature i gets the average over orderings of the features of how much revealing x_i changes the expected log-odds,
where a feature that is not revealed is integrated out by following both branches in proportion to their training counts.
Unlike the path attribution of ``tree_contrib`` (Saabas), the values do not depend on where in a tree a feature is split
and they are the unique additive attribution that is consistent and gives nothing to a feature the model does not use.
bias + sum of the values = the model's log-odds exactly (``check``).

The work is done by ``tree_shap.c`` (compiled once per machine into ``~/.cache/cafa5stack`` or ``$CAFA5_CACHE``, loaded
with ctypes); ``shap_python`` is the same algorithm in Python (tests, and the fallback without a C compiler).
"""

from __future__ import annotations

import ctypes
import hashlib
import logging
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

from cafa5stack.extensions.tree_contrib import node_expectations

log = logging.getLogger(__name__)
SRC = Path(__file__).with_name("tree_shap.c")


# ------------------------------------------------------------------ trees as flat arrays
def flat_trees(model) -> dict:
    """The model's trees as concatenated node arrays (see tree_shap.c) and the bias (baseline + expected tree outputs)."""
    if getattr(model, "_preprocessor", None) is not None:
        raise ValueError("categorical preprocessing is not supported")
    if len(getattr(model, "classes_", [0, 1])) != 2:
        raise ValueError("binary classifiers only")
    cols = {k: [] for k in ("left", "right", "feature", "miss_left", "thr", "cover", "value")}
    start, depth, bias = [0], [], float(np.ravel(model._baseline_prediction)[0])
    for trees in model._predictors:
        nd = trees[0].nodes
        if nd["is_categorical"].any():
            raise ValueError("categorical splits are not supported")
        leaf = nd["is_leaf"].astype(bool)
        cols["left"].append(np.where(leaf, -1, nd["left"].astype(np.int64)).astype(np.int32))
        cols["right"].append(np.where(leaf, -1, nd["right"].astype(np.int64)).astype(np.int32))
        cols["feature"].append(np.where(leaf, -1, nd["feature_idx"].astype(np.int64)).astype(np.int32))
        cols["miss_left"].append(nd["missing_go_to_left"].astype(np.int32))
        cols["thr"].append(nd["num_threshold"].astype(np.float64))
        cols["cover"].append(nd["count"].astype(np.float64))
        cols["value"].append(np.where(leaf, nd["value"], 0.0).astype(np.float64))
        bias += float(node_expectations(nd)[0])
        start.append(start[-1] + len(nd))
        depth.append(int(nd["depth"].astype(np.int64).max()))
    out = {k: np.ascontiguousarray(np.concatenate(v)) for k, v in cols.items()}
    out["start"] = np.asarray(start[:-1], dtype=np.int32)
    out["depth"] = np.asarray(depth, dtype=np.int32)
    out["bias"] = bias
    return out


# ------------------------------------------------------------------ the C library
def _cache_dir() -> Path:
    return Path(os.environ.get("CAFA5_CACHE", Path.home() / ".cache" / "cafa5stack"))


def load_library() -> ctypes.CDLL | None:
    """Compile (once per source version and machine) and load tree_shap.c; None without a C compiler."""
    tag = hashlib.sha1(SRC.read_bytes()).hexdigest()[:10]
    lib = _cache_dir() / f"tree_shap_{tag}_{os.uname().machine}.so"
    if not lib.exists():
        cc = shutil.which("gcc") or shutil.which("cc")
        if cc is None:
            log.warning("no C compiler: TreeSHAP runs in Python (slow)")
            return None
        lib.parent.mkdir(parents=True, exist_ok=True)
        tmp = lib.with_suffix(f".{os.getpid()}.tmp")
        r = subprocess.run([cc, "-O3", "-march=native", "-shared", "-fPIC", "-o", str(tmp), str(SRC), "-lm"],
                           capture_output=True, text=True)  # fmt: skip
        if r.returncode != 0:
            r = subprocess.run([cc, "-O3", "-shared", "-fPIC", "-o", str(tmp), str(SRC), "-lm"], capture_output=True, text=True)
        if r.returncode != 0:
            log.warning("compiling %s failed, TreeSHAP runs in Python:\n%s", SRC, r.stderr)
            return None
        tmp.replace(lib)
    so = ctypes.CDLL(str(lib))
    i32, f64 = np.ctypeslib.ndpointer(np.int32, flags="C"), np.ctypeslib.ndpointer(np.float64, flags="C")
    so.tree_shap.restype = ctypes.c_int
    so.tree_shap.argtypes = [ctypes.c_int, ctypes.c_int, f64, ctypes.c_int, i32, i32, i32, i32, i32, i32, f64, f64, f64, f64]
    return so


# ------------------------------------------------------------------ the algorithm in Python (reference)
def _extend(p, ud, z, o, d):
    p[ud] = [d, z, o, 1.0 if ud == 0 else 0.0]
    for i in range(ud - 1, -1, -1):
        p[i + 1][3] += o * p[i][3] * (i + 1) / (ud + 1)
        p[i][3] = z * p[i][3] * (ud - i) / (ud + 1)


def _unwind(p, ud, k):
    _, z, o, _ = p[k]
    n = p[ud][3]
    for i in range(ud - 1, -1, -1):
        if o != 0:
            t = p[i][3]
            p[i][3] = n * (ud + 1) / ((i + 1) * o)
            n = t - p[i][3] * z * (ud - i) / (ud + 1)
        else:
            p[i][3] = p[i][3] * (ud + 1) / (z * (ud - i))
    for i in range(k, ud):
        p[i][0:3] = p[i + 1][0:3]


def _unwound_sum(p, ud, k):
    _, z, o, _ = p[k]
    n, total = p[ud][3], 0.0
    if o != 0:
        for i in range(ud - 1, -1, -1):
            t = n / ((i + 1) * o)
            total += t
            n = p[i][3] - t * z * (ud - i)
    else:
        for i in range(ud - 1, -1, -1):
            total += p[i][3] / (z * (ud - i))
    return total * (ud + 1)


def shap_python(trees: dict, x: np.ndarray) -> np.ndarray:
    """TreeSHAP values (rows x features) without the bias, in Python."""
    x = np.asarray(x, dtype=np.float64)
    phi = np.zeros_like(x)
    ends = list(trees["start"][1:]) + [len(trees["left"])]
    for r in range(len(x)):
        for s, e in zip(trees["start"], ends, strict=True):
            t = {k: trees[k][s:e] for k in ("left", "right", "feature", "miss_left", "thr", "cover", "value")}

            def rec(node, parent, ud, pz, po, pd, t=t, r=r):
                p = [list(e_) for e_ in parent[: ud + 1]] + [[0, 0.0, 0.0, 0.0]]
                _extend(p, ud, pz, po, pd)
                if t["left"][node] < 0:
                    for i in range(1, ud + 1):
                        phi[r, p[i][0]] += _unwound_sum(p, ud, i) * (p[i][2] - p[i][1]) * t["value"][node]
                    return
                f = int(t["feature"][node])
                xv = x[r, f]
                go_left = bool(t["miss_left"][node]) if np.isnan(xv) else xv <= t["thr"][node]
                hot, cold = (t["left"][node], t["right"][node]) if go_left else (t["right"][node], t["left"][node])
                c = t["cover"][node] if t["cover"][node] > 0 else 1.0
                iz = io = 1.0
                k = next((j for j in range(ud + 1) if p[j][0] == f), None)
                if k is not None:
                    iz, io = p[k][1], p[k][2]
                    _unwind(p, ud, k)
                    ud -= 1
                rec(hot, p, ud + 1, t["cover"][hot] / c * iz, io, f)
                rec(cold, p, ud + 1, t["cover"][cold] / c * iz, 0.0, f)

            rec(0, [], 0, 1.0, 1.0, -1)
    return phi


# ------------------------------------------------------------------ public
def shap_values(model, x, use_c: bool = True, chunk: int = 20000) -> tuple[np.ndarray, np.ndarray]:
    """(bias per row, Shapley values rows x features) in log-odds for a fitted binary HistGradientBoostingClassifier."""
    xa = np.ascontiguousarray(np.asarray(x, dtype=np.float64))
    n, p = xa.shape
    trees = flat_trees(model)
    bias = np.full(n, trees["bias"])
    so = load_library() if use_c else None
    if so is None:
        return bias, shap_python(trees, xa)
    phi = np.zeros((n, p))
    for s in range(0, n, chunk):
        part = np.ascontiguousarray(xa[s : s + chunk])
        out = np.zeros_like(part)
        rc = so.tree_shap(len(part), p, part, len(trees["start"]), trees["start"], trees["depth"], trees["left"],
                          trees["right"], trees["feature"], trees["miss_left"], trees["thr"], trees["cover"],
                          trees["value"], out)  # fmt: skip
        if rc != 0:
            raise MemoryError("tree_shap: out of memory")
        phi[s : s + chunk] = out
    return bias, phi


def check(model, x, bias: np.ndarray, phi: np.ndarray, tol: float = 1e-6) -> float:
    """Largest gap between bias + sum of the values and the model's log-odds (raises above ``tol``)."""
    raw = np.ravel(model.decision_function(x))
    gap = float(np.max(np.abs(bias + phi.sum(axis=1) - raw))) if len(raw) else 0.0
    if gap > tol:
        raise AssertionError(f"TreeSHAP values do not add up to the model's log-odds (max gap {gap:.2e})")
    return gap


def brute_force(model, x: np.ndarray) -> np.ndarray:
    """Exact Shapley values by enumerating every feature subset (few features only; tests)."""
    from itertools import combinations
    from math import factorial

    trees = flat_trees(model)
    ends = list(trees["start"][1:]) + [len(trees["left"])]
    x = np.asarray(x, dtype=np.float64)
    n, p = x.shape

    def cond(row, known: frozenset) -> float:
        tot = 0.0
        for s, e in zip(trees["start"], ends, strict=True):
            t = {k: trees[k][s:e] for k in ("left", "right", "feature", "miss_left", "thr", "cover", "value")}

            def ev(node):
                if t["left"][node] < 0:
                    return t["value"][node]
                f = t["feature"][node]
                lft, rgt = t["left"][node], t["right"][node]
                if f in known:
                    xv = row[f]
                    go = bool(t["miss_left"][node]) if np.isnan(xv) else xv <= t["thr"][node]
                    return ev(lft if go else rgt)
                c = t["cover"][node] if t["cover"][node] > 0 else 1.0
                return (t["cover"][lft] * ev(lft) + t["cover"][rgt] * ev(rgt)) / c

            tot += ev(0)
        return tot

    phi = np.zeros((n, p))
    for r in range(n):
        for i in range(p):
            others = [j for j in range(p) if j != i]
            for k in range(p):
                for sub in combinations(others, k):
                    w = factorial(k) * factorial(p - k - 1) / factorial(p)
                    s = frozenset(sub)
                    phi[r, i] += w * (cond(x[r], s | {i}) - cond(x[r], s))
    return phi
