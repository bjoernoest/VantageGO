"""Checks that gate every stage of the K5 pipeline; a failed check stops the run (exit code 1).

    python -m cafa5ext.checks download      # InterPro file present and a complete gzip file
    python -m cafa5ext.checks inputs        # the frozen CAFA5 inputs this track reads exist and agree with each other
    python -m cafa5ext.checks interpro      # coverage of the InterPro matrix over the training and evaluation proteins
    python -m cafa5ext.checks graph         # STRING files for the species, edges for the evaluation proteins
    python -m cafa5ext.checks predictions FILE [--min-coverage 0.99]    # a prediction file before it is scored

Each check returns ``(name, status, detail)`` with status ``ok`` / ``warn`` / ``FAIL``; warnings never stop a run.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from cafa5ext import ASPECTS, PROCESSED, RAW5

log = logging.getLogger(__name__)
Check = tuple[str, str, str]
MAX_TERMS = 500


def _status(ok: bool, warn: bool = False) -> str:
    return "ok" if ok else ("warn" if warn else "FAIL")


def check_download() -> list[Check]:
    from cafa5ext import interpro

    f = interpro.DEST / interpro.NAME
    if not f.exists():
        return [("interpro file", "FAIL", f"{f} missing (scripts/cafa5ext_prep.sh)")]
    out: list[Check] = [("interpro file", "ok", f"{f.stat().st_size / 1e9:.1f} GB")]
    ok = (interpro.DEST / "VERIFIED").exists()
    out.append(
        (
            "interpro gzip",
            _status(ok),
            "complete (gzip -t passed)" if ok else "not verified: run the download step",
        )
    )
    return out


def check_inputs() -> list[Check]:
    import pandas as pd

    from cafa5.data import PROCESSED as P5

    out: list[Check] = []
    need = [P5 / "proteins.parquet", RAW5 / "eval" / "full_evaluation" / "go-basic.obo"]
    for asp in ASPECTS:
        need += [P5 / f"labels_{asp}.npz", P5 / f"terms_{asp}.tsv"]
    missing = [str(p) for p in need if not p.exists()]
    out.append(
        (
            "cafa5 inputs",
            _status(not missing),
            "all present" if not missing else "missing: " + ", ".join(missing),
        )
    )
    if missing:
        return out
    proteins = pd.read_parquet(P5 / "proteins.parquet")
    from cafa5.naive import eval_proteins

    ev = set(eval_proteins())
    have = ev & set(proteins.accession)
    out.append(
        (
            "evaluation proteins in the index",
            _status(len(have) == len(ev), warn=len(have) / len(ev) > 0.99),
            f"{len(have)} of {len(ev)}",
        )
    )
    out.append(
        ("evaluation proteins", _status(len(ev) == 24405, warn=True), f"{len(ev)} (the paper: 24,405)")
    )
    out.append(
        (
            "training proteins",
            _status(int(proteins.is_train.sum()) > 100_000, warn=True),
            f"{int(proteins.is_train.sum())} (the paper: 142,246)",
        )
    )
    return out


def check_interpro() -> list[Check]:
    f = PROCESSED / "interpro_coverage.json"
    if not f.exists():
        return [("interpro matrix", "FAIL", f"{f} missing: run `python -m cafa5ext.interpro build`")]
    s = json.loads(f.read_text())
    out: list[Check] = [
        (
            "interpro entries",
            _status(s["entries"] > 10_000, warn=True),
            f"{s['entries']} entries, {s['nnz']} matches",
        )
    ]
    for grp in ("train", "evaluation"):
        c = s[f"{grp}_with_interpro"]
        out.append(
            (
                f"{grp} proteins with an InterPro entry",
                _status(c >= 0.85, warn=c >= 0.5),
                f"{c:.1%} of {s[grp + '_n']}",
            )
        )
    return out


def check_graph(min_proteins: int = 200) -> list[Check]:

    from cafa5 import string_net

    out: list[Check] = []
    files = sorted(string_net.STRING_DIR.glob(f"*.protein.links.detailed.{string_net.VERSION}.txt.gz"))
    out.append(
        ("STRING link files", _status(len(files) > 0), f"{len(files)} species in {string_net.STRING_DIR}")
    )
    f = PROCESSED / "graph_stats.json"
    if f.exists():
        s = json.loads(f.read_text())
        for variant, v in s.items():
            c = v["evaluation_with_edges"]
            out.append(
                (
                    f"graph {variant}: evaluation proteins with an edge",
                    _status(c >= 0.5, warn=c >= 0.2),
                    f"{c:.1%}",
                )
            )
    return out


def check_predictions(path: Path, min_coverage: float = 0.99) -> list[Check]:
    """Format of a prediction file: three columns, score in (0, 1], at most 500 terms per protein and aspect, and the
    evaluation proteins covered."""
    import pandas as pd

    from cafa5.naive import eval_proteins
    from cafa5.ontology import GoGraph

    if not path.exists():
        return [("prediction file", "FAIL", f"{path} missing")]
    df = pd.read_csv(path, sep="\t", header=None, names=["protein", "term", "score"])
    out: list[Check] = [("rows", _status(len(df) > 0), f"{len(df)}")]
    ok = bool(df.score.between(0, 1).all() and (df.score > 0).all())
    out.append(("scores in (0, 1]", _status(ok), f"min {df.score.min():.3f}, max {df.score.max():.3f}"))
    go = GoGraph(RAW5 / "eval" / "full_evaluation" / "go-basic.obo")
    asp = df.term.map(lambda t: go.aspect[go.index[t]] if t in go.index else "")
    unknown = int((asp == "").sum())
    out.append(("terms are current GO terms", _status(unknown == 0), f"{unknown} unknown"))
    per = df.assign(aspect=asp).groupby(["protein", "aspect"]).size()
    out.append(
        (
            "at most 500 terms per protein and aspect",
            _status(int(per.max()) <= MAX_TERMS),
            f"max {int(per.max())}",
        )
    )
    ev = set(eval_proteins())
    cov = len(ev & set(df.protein)) / len(ev)
    out.append(("evaluation proteins covered", _status(cov >= min_coverage, warn=cov >= 0.9), f"{cov:.1%}"))
    out.append(
        (
            "duplicates",
            _status(not df.duplicated(["protein", "term"]).any()),
            "none" if not df.duplicated(["protein", "term"]).any() else "duplicate (protein, term) rows",
        )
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
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["download", "inputs", "interpro", "graph", "predictions"])
    ap.add_argument("path", nargs="?", type=Path)
    ap.add_argument("--min-coverage", type=float, default=0.99)
    a = ap.parse_args(argv)
    if a.stage == "predictions":
        if a.path is None:
            ap.error("predictions needs a FILE")
        return report(check_predictions(a.path, a.min_coverage))
    fn = {
        "download": check_download,
        "inputs": check_inputs,
        "interpro": check_interpro,
        "graph": check_graph,
    }[a.stage]
    return report(fn())


if __name__ == "__main__":
    raise SystemExit(main())
