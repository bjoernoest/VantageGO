"""Micro-average Fmax (the paper's F_max^mu) of every scored method, read from the evaluator's own output (nothing is re-scored).

    python paper_cafa5/micro_fmax.py        # writes paper_cafa5/tables/micro_fmax.tsv and prints it

Reads ``evaluation_best_f_micro.tsv`` (and ``evaluation_best_f.tsv`` for the macro Fmax, ``evaluation_best_f_micro_w.tsv`` if present) from
the setting folders NK / LK / PK of every method under ``reports/cafa5``: ``repro/<b>/<ST>/`` (released baselines, our Naive) and
``<kind>/<name>/eval/<ST>/`` (mlp, net, gnn, fusion). The CAFA5 code and results are not modified; the output goes next to the paper.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports" / "cafa5"
ASPECT = {"biological_process": "BPO", "molecular_function": "MFO", "cellular_component": "CCO"}
METRICS = {"f_micro": "Fmax_micro", "f": "Fmax_macro", "f_micro_w": "wFmax_micro", "f_w": "wFmax_macro"}


def folders():
    for b in sorted((REPORTS / "repro").glob("*")):
        if b.is_dir():
            yield f"repro/{b.name}", b
    for kind in ("mlp", "net", "gnn", "fusion"):
        for m in sorted((REPORTS / kind).glob("*")):
            if (m / "eval").is_dir():
                yield f"{kind}/{m.name}", m / "eval"


def best(folder: Path, st: str, metric: str) -> dict[str, float]:
    f = folder / st / f"evaluation_best_{metric}.tsv"
    if not f.exists():
        return {}
    d = pd.read_csv(f, sep="\t")
    return {ASPECT.get(ns, ns): float(v) for ns, v in d.groupby("ns")[metric].max().items()}


def main() -> None:
    rows = []
    for name, folder in folders():
        for st in ("NK", "LK", "PK"):
            for metric, label in METRICS.items():
                for asp, v in best(folder, st, metric).items():
                    rows.append({"method": name, "setting": st, "aspect": asp, "metric": label, "value": v})
    t = pd.DataFrame(rows)
    out = Path(__file__).resolve().parent / "tables"
    out.mkdir(exist_ok=True)
    t.to_csv(out / "micro_fmax.tsv", sep="\t", index=False)
    if t.empty:
        print("no evaluator output found under", REPORTS, "(run this on the machine that scored the methods)")
        return
    wide = t[t.metric == "Fmax_micro"].pivot_table(index="method", columns=["setting", "aspect"], values="value").round(3)
    print(wide.to_string())


if __name__ == "__main__":
    main()
