"""K1.3 reproduction gate: score the released CAFA5 baseline predictions with this harness.

    python -m cafa5.reproduce [--threads 16] [--only blast_CAFA5 ...] [--with-naive]

Finds the baseline files under ``data_cafa5/raw/baselines`` (any sub-folder depth), runs the nine cells for each
(``cafa5.evaluate``) and writes ``reports/cafa5/K1_repro.md`` / ``.tsv``. Compare the table with the numbers of the
CAFA5 paper / Zenodo record; the gate of ``cafa5_plan.md`` is agreement within 0.002.

Default baselines: non-experimental evidence, BLAST (CAFA5), ProtT5 kNN (cosine, k = 1, 3, 5). ``--with-naive``
also builds the Naive predictions with the Zenodo ``naive.py`` (a file of about 29 GB) and scores them.
"""

import argparse
import logging
import subprocess
import sys
from pathlib import Path

import pandas as pd

from cafa5 import RAW, REPORTS
from cafa5.evaluate import evaluate

log = logging.getLogger(__name__)
BASE = RAW / "baselines"
DEFAULT = ("all_evidence", "blast_CAFA5", "prott5_cosine_1", "prott5_cosine_3", "prott5_cosine_5")


def find(name: str, root: Path = BASE) -> Path:
    hits = sorted(p for p in root.rglob(f"{name}.tsv") if p.is_file())
    if not hits:
        raise FileNotFoundError(f"{name}.tsv not found under {root}: is baselines.tar.gz unpacked there?")
    return hits[0]


def restrict_to_eval(path: Path, chunk: int = 5_000_000) -> Path:
    """The released file reduced to the evaluation proteins (lossless: the evaluator ignores all others, but loads them).

    The baselines cover the whole test superset (~6x more proteins than are evaluated), which is what made the
    evaluator exceed 100 GB. Written once to ``data_cafa5/processed/restricted/``; streamed in chunks."""
    from cafa5.data import PROCESSED
    from cafa5.naive import eval_proteins

    out = PROCESSED / "restricted" / path.name
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    keep = set(eval_proteins())
    tmp = out.with_suffix(".part")
    n_in = n_out = 0
    with open(tmp, "w") as f:
        for df in pd.read_csv(path, sep="\t", header=None, dtype=str, chunksize=chunk):
            sel = df[df[0].isin(keep)]
            n_in += len(df)
            n_out += len(sel)
            sel.to_csv(f, sep="\t", index=False, header=False)
    tmp.rename(out)
    log.info("%s: %d of %d rows belong to the evaluation proteins", path.name, n_out, n_in)
    return out


def build_naive(root: Path = BASE) -> Path:
    out = root / "naive_cafa5.tsv"
    if out.exists():
        return out
    cmd = [
        sys.executable, str(next(root.rglob("naive.py"))),
        "--freq", str(find("cafa5_naive_frequencies", root)),
        "--target", str(find("cafa5_targets_toeval", root)),
        "--out", str(out),
    ]  # fmt: skip
    subprocess.run(cmd, check=True)
    return out


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", nargs="+", help="baseline file names without .tsv (default: the five above)")
    ap.add_argument("--with-naive", action="store_true")
    ap.add_argument("--threads", type=int, default=8, help="evaluator processes; each holds its own copy of the predictions")
    ap.add_argument("--th-step", type=float, default=0.001)
    ap.add_argument("--settings", nargs="+", default=["NK", "LK", "PK"])
    a = ap.parse_args(argv)
    names = list(a.only or DEFAULT)
    files = {n: find(n) for n in names}
    if a.with_naive:
        files["naive_cafa5"] = build_naive()
    REPORTS.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, path in files.items():
        out = REPORTS / "repro" / name
        if (out / "cells.tsv").exists():
            log.info("%s: already scored (%s)", name, out / "cells.tsv")
            table = pd.read_csv(out / "cells.tsv", sep="\t")
        else:
            log.info("%s: scoring %s", name, path)
            table = evaluate(restrict_to_eval(path), out, tuple(a.settings), a.threads, a.th_step)
        rows.append(table.assign(baseline=name))
    res = pd.concat(rows, ignore_index=True)
    res.to_csv(REPORTS / "K1_repro.tsv", sep="\t", index=False)
    wide = res.pivot_table(index="baseline", columns=["setting", "aspect"], values="wFmax").round(4)
    md = ["# K1 reproduction of the released CAFA5 baselines (wFmax)", "",
          "Compare with the CAFA5 paper / Zenodo tables; gate: agreement within 0.002.", "",
          wide.to_markdown() if hasattr(wide, "to_markdown") else wide.to_string(), ""]  # fmt: skip
    (REPORTS / "K1_repro.md").write_text("\n".join(md))
    print(wide.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
