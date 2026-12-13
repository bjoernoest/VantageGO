"""Scoring of a K5 model on the CAFA5 final ground truth, with the frozen track's harness.

``cafa5.evaluate`` (read-only import) writes the prediction file (top 500 terms per protein and aspect) and runs the
published evaluator command for the nine cells. This module adds what the K5 pipeline requires on top: the prediction
file is checked before it is scored (``checks.check_predictions``: a bad file stops the run, nothing is scored), and
every look at the final ground truth is appended to ``reports/cafa5ext/final_runs.log`` (the frozen track keeps its own
log in ``reports/cafa5``, which this package never writes).
"""

from __future__ import annotations

import datetime as dt
import logging

import numpy as np

from cafa5ext import EVAL, REPORTS

log = logging.getLogger(__name__)


def score_run(
    name: str, proteins: list[str], scores: np.ndarray, term_ids: list[str], meta: str = "", threads: int = 16
):
    """Write, check and score one prediction set; returns the cells table (also saved as ``cells.tsv``)."""
    from cafa5.evaluate import evaluate, write_predictions
    from cafa5.ontology import GoGraph
    from cafa5ext import checks

    out = REPORTS / name
    out.mkdir(parents=True, exist_ok=True)
    pred = out / "predictions.tsv"
    write_predictions(pred, proteins, scores, term_ids, GoGraph(EVAL / "go-basic.obo"))
    if checks.report(checks.check_predictions(pred)):
        raise SystemExit(f"{name}: the prediction file failed its checks; nothing was scored")
    with open(REPORTS / "final_runs.log", "a") as f:  # every look at the final ground truth
        f.write(f"{dt.datetime.now().isoformat(timespec='seconds')}\t{name}\t{meta}\n")
    table = evaluate(pred, out / "eval", threads=threads)
    table.to_csv(out / "cells.tsv", sep="\t", index=False)
    print(table.round(4).to_string(index=False))
    return table
