"""Checks that gate the CAFA5 extension stages (same pattern as ``cafa5ext.checks``).

    python -m cafa5stack.extensions.checks inputs
    python -m cafa5stack.extensions.checks evidence
    python -m cafa5stack.extensions.checks targets
    python -m cafa5stack.extensions.checks predictions FILE [--min-coverage 0.99]

Each check returns ``(name, status, detail)`` with status ``ok`` / ``warn`` / ``FAIL``. A FAIL stops the stage.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from cafa5stack.extensions import ASPECTS, DATA, REPORTS

log = logging.getLogger(__name__)
Check = tuple[str, str, str]
MAX_TERMS = 500


def _status(ok: bool, warn: bool = False) -> str:
    return "ok" if ok else ("warn" if warn else "FAIL")


def check_inputs() -> list[Check]:
    from cafa5.data import PROCESSED

    need = [PROCESSED / "proteins.parquet", PROCESSED / "x_prott5.npy", PROCESSED / "x_prott5_missing.npy"]
    for asp in ASPECTS:
        need += [PROCESSED / f"labels_{asp}.npz", PROCESSED / f"terms_{asp}.tsv"]
    missing = [str(p) for p in need if not p.exists()]
    out = [("CAFA5 inputs", _status(not missing), "all present" if not missing else "missing: " + ", ".join(missing))]
    if missing:
        return out
    from cafa5stack import OOF

    folds = [OOF / f"rows_fold{f}.txt" for f in range(5)]
    missing_folds = [str(p) for p in folds if not p.exists()]
    out.append(
        ("frozen stacker folds", _status(not missing_folds),
         "all present" if not missing_folds else "missing: " + ", ".join(missing_folds))
    )
    return out


def check_evidence() -> list[Check]:
    from cafa5stack.extensions import evidence

    out: list[Check] = []
    try:
        m = evidence.check_manifest()
        out.append(("evidence manifest", "ok", f"GOA release {m['release']} ({m.get('release_date')})"))
    except Exception as e:  # noqa: BLE001
        return [("evidence manifest", "FAIL", str(e))]
    for asp in ASPECTS:
        p = evidence.matrix_path(asp)
        out.append((f"evidence {asp}", _status(p.exists()), str(p)))
    return out


def check_targets() -> list[Check]:
    out: list[Check] = []
    for asp in ASPECTS:
        for comp in ("interpro", "knn_adapt"):
            p = DATA / "targets" / f"{comp}_{asp}.npz"
            out.append((f"target {comp} {asp}", _status(p.exists()), str(p)))
    from cafa5stack import DATA as FROZEN_DATA

    for comp in ("mlp", "knn", "blast", "net", "gnn"):
        p = FROZEN_DATA / "targets" / f"{comp}_BPO.npz"
        out.append((f"frozen target {comp}", _status(p.exists()), str(p)))
    return out


def check_predictions(path: Path, min_coverage: float = 0.99) -> list[Check]:
    """Prediction file: 3 columns, scores in (0,1], current GO terms, <=500 per protein/aspect, coverage."""
    import pandas as pd

    from cafa5.naive import eval_proteins
    from cafa5.ontology import GoGraph

    if not path.exists():
        return [("prediction file", "FAIL", f"{path} missing")]
    df = pd.read_csv(path, sep="\t", header=None, names=["protein", "term", "score"])
    out: list[Check] = [("rows", _status(len(df) > 0), f"{len(df)}")]
    ok = bool(df.score.between(0, 1).all() and (df.score > 0).all())
    out.append(("scores in (0, 1]", _status(ok), f"min {df.score.min():.3f}, max {df.score.max():.3f}"))
    go = GoGraph(Path(__import__("cafa5").EVAL) / "go-basic.obo")
    unknown = int((~df.term.isin(go.index)).sum())
    out.append(("terms are current GO terms", _status(unknown == 0), f"{unknown} unknown"))
    asp = df.term.map(lambda t: go.aspect[go.index[t]] if t in go.index else "")
    per = df.assign(aspect=asp).groupby(["protein", "aspect"]).size()
    out.append(
        ("at most 500 terms per protein and aspect", _status(int(per.max()) <= MAX_TERMS), f"max {int(per.max())}")
    )
    ev = set(eval_proteins())
    cov = len(ev & set(df.protein)) / max(len(ev), 1)
    out.append(("evaluation proteins covered", _status(cov >= min_coverage, warn=cov >= 0.9), f"{cov:.1%}"))
    out.append(
        ("duplicates", _status(not df.duplicated(["protein", "term"]).any()),
         "none" if not df.duplicated(["protein", "term"]).any() else "present")
    )
    return out


def report(checks: list[Check]) -> int:
    width = max(len(n) for n, _, _ in checks)
    for name, status, detail in checks:
        print(f"[{status:>4}] {name:<{width}}  {detail}")
    failed = [n for n, s, _ in checks if s == "FAIL"]
    if failed:
        print(f"{len(failed)} check(s) failed: {', '.join(failed)}", file=sys.stderr)
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["inputs", "evidence", "targets", "predictions"])
    ap.add_argument("path", nargs="?", type=Path)
    ap.add_argument("--min-coverage", type=float, default=0.99)
    a = ap.parse_args(argv)
    if a.stage == "predictions":
        if a.path is None:
            ap.error("predictions needs a FILE")
        return report(check_predictions(a.path, a.min_coverage))
    fn = {"inputs": check_inputs, "evidence": check_evidence, "targets": check_targets}[a.stage]
    return report(fn())


if __name__ == "__main__":
    raise SystemExit(main())
