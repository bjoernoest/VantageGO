"""Pre-declared mean fusions of prediction files that already exist (no training), each scored once.

    python -m cafa5stack.extensions.combo build     # reports/cafa5stack_ext/<combination>/predictions.tsv, no ground truth
    python -m cafa5stack.extensions.combo score     # ONE logged look per combination (official evaluator)

``fused_pyboost`` is the unweighted mean of the stacker with the non-experimental annotations
(``reports/cafa5stack/stack_all``) and the Py-Boost extended stacker with ProtBoost's GO-graph parts
(``reports/cafa5stack_ext/gostack/x_pyboost/gostack``): the recipe of ``extension_fused`` (stack_all + ext_plus) applied to the
strongest extended stacker. It was declared here on 2026-12-10, after ``extension_fused`` (0.552) and the Py-Boost extended
stacker (0.549) had been scored, so it is exploratory: it is reported with its paired interval against ``extension_fused``
(``paper_data.py``) and replaces nothing in the paper's main comparisons. No other combination is scored.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from cafa5stack.extensions import ASPECTS, REPORTS, checks

log = logging.getLogger(__name__)
COMBOS: dict[str, tuple[str, ...]] = {  # name -> prediction folders below reports/ (fixed; see the docstring)
    "fused_pyboost": ("cafa5stack/stack_all", "cafa5stack_ext/gostack/x_pyboost/gostack"),
}


def sources(name: str, root: Path | None = None) -> list[Path]:
    base = root or REPORTS.parent
    return [base / d / "predictions.tsv" for d in COMBOS[name]]


def build(names: tuple[str, ...] = tuple(COMBOS), root: Path | None = None, out_root: Path | None = None) -> list[str]:
    """Write every combination's prediction file (scores averaged per aspect, missing = 0, then the CAFA rule)."""
    from cafa5 import EVAL
    from cafa5.data import PROCESSED
    from cafa5stack import DATA as FROZEN_DATA
    from cafa5stack import metrics
    from cafa5stack.oof import tsv_to_sparse
    from cafa5stack.stack import mean_fusion, write_scores

    terms ={asp: pd.read_csv(PROCESSED / f"terms_{asp}.tsv", header=None)[0].tolist() for asp in ASPECTS}
    acc = (FROZEN_DATA / "targets" / "rows.txt").read_text().split()
    ontos = metrics.load_ontologies(EVAL / "go-basic.obo", EVAL / "IA_t0.tsv")
    written = []
    for name in names:
        paths = sources(name, root)
        missing = [p for p in paths if not p.exists()]
        if missing:
            raise SystemExit(f"{name}: missing {', '.join(map(str, missing))}")
        mats = [tsv_to_sparse(p, acc, terms) for p in paths]
        per = {asp: mean_fusion([m[asp] for m in mats]) for asp in ASPECTS}
        out = (out_root or REPORTS) / name
        out.mkdir(parents=True, exist_ok=True)
        write_scores(out / "predictions.tsv", acc, per, terms, ontos)
        if checks.report(checks.check_predictions(out / "predictions.tsv")):
            raise SystemExit(f"{name}: prediction file failed checks")
        written.append(name)
        log.info("%s written from %s", name, ", ".join(COMBOS[name]))
    return written


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["build", "score"])
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args(argv)
    if a.stage == "build":
        build()
    else:
        from cafa5stack.extensions.predict import score

        score(a.threads, tuple(COMBOS))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
