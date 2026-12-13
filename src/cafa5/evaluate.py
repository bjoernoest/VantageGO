"""CAFA5 evaluation (K1.2): the nine cells NK / LK / PK x BPO / MFO / CCO with CAFA-evaluator-PK.

Runs the published command of the Zenodo README (no ``-max_terms``) with the PK evaluator from its own venv
(``data_cafa5/venv_pk``; never import it into the gobp env, the package name clashes):

    python -m cafa5.evaluate --pred preds.tsv --out runs_cafa5/x/eval [--settings NK LK PK] [--threads 8]

``preds.tsv``: ``protein<TAB>term<TAB>score``, scores in (0, 1]. ``write_predictions`` caps the file at 500
terms per protein and aspect. Kaggle ranking score = mean over BPO / MFO / CCO of the IA-weighted Fmax
(``wFmax``) on NK and LK.
"""

import argparse
import logging
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from cafa5 import ASPECTS, EVAL, PK_BIN, SETTINGS
from cafa5.ontology import GoGraph

log = logging.getLogger(__name__)
MAX_TERMS = 500  # per protein and aspect (Kaggle submission rule)


def write_predictions(
    path: Path,
    proteins: list[str],
    scores: np.ndarray,
    term_ids: list[str],
    go: GoGraph,
    max_terms: int = MAX_TERMS,
) -> None:
    """Write ``protein term score`` lines: top ``max_terms`` per protein and aspect, 3 decimals, > 0."""
    aspect = np.array([go.aspect[go.index[t]] for t in term_ids])
    terms = np.array(term_ids)
    with open(path, "w") as f:
        for i, acc in enumerate(proteins):
            for asp in ASPECTS:
                cols = np.flatnonzero(aspect == asp)
                if not len(cols):
                    continue
                row = scores[i, cols]
                k = min(max_terms, len(cols))
                top = np.argpartition(-row, k - 1)[:k] if k < len(cols) else np.arange(len(cols))
                top = top[np.argsort(-row[top], kind="stable")]
                for j in top:
                    v = round(float(np.clip(row[j], 0.0, 1.0)), 3)
                    if v > 0:
                        f.write(f"{acc}\t{terms[cols[j]]}\t{v:.3f}\n")


def command(
    pred_dir: Path, setting: str, out_dir: Path, threads: int = 8, th_step: float = 0.001
) -> list[str]:
    """The Zenodo README command for one knowledge setting."""
    return [
        str(PK_BIN),
        str(EVAL / "go-basic.obo"),
        str(pred_dir),
        str(EVAL / f"eval_terms_{SETTINGS[setting]}_2025_03.tsv"),
        "-ia", str(EVAL / "IA_t0.tsv"),
        "-toi", str(EVAL / "toi_2025_03.tsv"),
        "-known", str(EVAL / "known_t0.tsv"),
        "-prop", "fill",
        "-th_step", str(th_step),
        "-no_orphans",
        "-threads", str(threads),
        "-out_dir", str(out_dir),
    ]  # fmt: skip


def parse_results(out_dir: Path) -> pd.DataFrame:
    """One row per aspect: Fmax, wFmax and Smin from the evaluator's per-metric files."""
    cols = {
        "evaluation_best_f.tsv": ("f", "Fmax"),
        "evaluation_best_f_w.tsv": ("f_w", "wFmax"),
        "evaluation_best_s.tsv": ("s", "Smin"),
    }
    out = None
    for name, (src, dst) in cols.items():
        df = pd.read_csv(out_dir / name, sep="\t")
        df = (
            df.groupby("ns", as_index=False)[src].min()
            if src == "s"
            else df.groupby("ns", as_index=False)[src].max()
        )
        df = df.rename(columns={src: dst})
        out = df if out is None else out.merge(df, on="ns")
    return out


def summarise(by_setting: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Cells table (setting x aspect); last row: Kaggle ranking score (mean wFmax over aspects, NK + LK)."""
    rows = []
    for st, df in by_setting.items():
        for _, r in df.iterrows():
            rows.append(
                {"setting": st, "aspect": _aspect(r["ns"]), "Fmax": r.Fmax, "wFmax": r.wFmax, "Smin": r.Smin}
            )
    out = pd.DataFrame(rows)
    nl = out[out.setting.isin(["NK", "LK"])]
    if set(nl.aspect) >= set(ASPECTS):
        score = nl.groupby("aspect").wFmax.mean().mean()
        out = pd.concat(
            [out, pd.DataFrame([{"setting": "NK+LK", "aspect": "mean", "wFmax": score}])], ignore_index=True
        )
    return out


def _aspect(ns: str) -> str:
    return {"biological_process": "BPO", "molecular_function": "MFO", "cellular_component": "CCO"}.get(ns, ns)


def evaluate(
    pred: Path,
    out: Path,
    settings: tuple[str, ...] = ("NK", "LK", "PK"),
    threads: int = 8,
    th_step: float = 0.001,
):
    out.mkdir(parents=True, exist_ok=True)
    res = {}
    with tempfile.TemporaryDirectory() as td:
        pdir = Path(td) / "pred"
        pdir.mkdir()
        (pdir / "model.tsv").symlink_to(pred.resolve())
        for st in settings:
            sdir = out / st
            # every setting passes -known, so the vendored evaluator pickles the dense float64 prediction matrix (about 6 GB
            # for BPO) to each worker: memory grows with the number of processes (8 exceeded 128 GB). Hence the cap.
            n = min(threads, int(os.environ.get("EVAL_THREADS_MAX", 3)))
            subprocess.run(command(pdir, st, sdir, n, th_step), check=True)
            res[st] = parse_results(sdir)
    table = summarise(res)
    table.to_csv(out / "cells.tsv", sep="\t", index=False)
    return table


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pred", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--settings", nargs="+", default=["NK", "LK", "PK"], choices=list(SETTINGS))
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--th-step", type=float, default=0.001)
    a = ap.parse_args(argv)
    print(evaluate(a.pred, a.out, tuple(a.settings), a.threads, a.th_step).round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
