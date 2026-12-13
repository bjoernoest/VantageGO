"""Reproduction gate against the published CAFA5 baseline scores (no re-scoring: reads the evaluator's own output).

    python -m cafa5.published_check

The CAFA5 paper (bioRxiv 10.64898/2026.04.27.716980, Figure 6) reports the **micro-average** Fmax (``F_max^mu``, unweighted)
of the baselines on the full evaluation set, for NK, LK and PK. The evaluator already writes it
(``evaluation_best_f_micro.tsv`` in every setting folder of ``reports/cafa5/repro/<baseline>/``), so this reads those files and compares them with
the values read off the figure (transcribed by hand, 3 decimals; the figure shows the best ProtT5 variant per cell, named below).
Cells whose published ProtT5 variant is Euclidean cannot be compared (only the cosine variants were scored here).
Writes ``reports/cafa5/K1_published_check.md`` / ``.tsv``. Gate: |ours - published| <= 0.002 (cells read from a plot: 0.003 is the
resolution of the printed value, so differences up to 0.003 are reported as agreeing within rounding).
"""

from __future__ import annotations

import pandas as pd

from cafa5 import REPORTS

# published Fmax^mu (Figure 6 of the CAFA5 paper): (setting, aspect) -> {baseline: value}; ProtT5 key = the variant the figure names
PUBLISHED = {
    ("NK", "BPO"): {"all_evidence": 0.277, "prott5_cosine_3": 0.274, "blast_CAFA5": 0.255, "naive": 0.222},
    ("LK", "BPO"): {"all_evidence": 0.364, "prott5_euclidean_3": 0.309, "blast_CAFA5": 0.234, "naive": 0.205},
    ("NK", "CCO"): {"all_evidence": 0.579, "prott5_euclidean_3": 0.539, "naive": 0.536, "blast_CAFA5": 0.468},
    ("LK", "CCO"): {"naive": 0.570, "all_evidence": 0.560, "prott5_cosine_3": 0.544, "blast_CAFA5": 0.446},
    ("NK", "MFO"): {"prott5_cosine_3": 0.599, "all_evidence": 0.569, "blast_CAFA5": 0.506, "naive": 0.203},
    ("LK", "MFO"): {"all_evidence": 0.521, "prott5_cosine_5": 0.463, "blast_CAFA5": 0.393, "naive": 0.186},
}
ASPECT = {"biological_process": "BPO", "molecular_function": "MFO", "cellular_component": "CCO"}


def micro_fmax(folder) -> dict[tuple[str, str], float]:
    """(setting, aspect) -> Fmax^mu from ``<folder>/<setting>/evaluation_best_f_micro.tsv``."""
    out = {}
    for st in ("NK", "LK", "PK"):
        f = folder / st / "evaluation_best_f_micro.tsv"
        if not f.exists():
            continue
        d = pd.read_csv(f, sep="\t")
        for ns, v in d.groupby("ns")["f_micro"].max().items():
            out[(st, ASPECT.get(ns, ns))] = float(v)
    return out


def main() -> int:
    repro = REPORTS / "repro"
    ours = {b.name: micro_fmax(b) for b in sorted(repro.iterdir()) if b.is_dir()}
    ours["naive"] = ours.get("naive_ours", {})  # our Naive: the published Naive is uncapped, ours (and the released one here) 500 terms
    rows = []
    for cell, ref in PUBLISHED.items():
        for base, pub in ref.items():
            mine = ours.get(base, {}).get(cell)
            rows.append(
                {"setting": cell[0], "aspect": cell[1], "baseline": base, "published": pub, "ours": mine,
                 "diff": None if mine is None else round(mine - pub, 4)}  # fmt: skip
            )
    t = pd.DataFrame(rows)
    t["verdict"] = t.apply(
        lambda r: "not scored here" if pd.isna(r.ours) else ("ok (<=0.002)" if abs(r["diff"]) <= 0.002 else ("rounding (<=0.003)" if abs(r["diff"]) <= 0.003 else "DIFFERS")),
        axis=1,
    )
    t.to_csv(REPORTS / "K1_published_check.tsv", sep="\t", index=False)
    md = ["# K1 check against the published CAFA5 baseline scores (Fmax^mu, unweighted micro-average)", "",
          t.round(4).to_string(index=False), "",
          "Published values: Figure 6 of bioRxiv 10.64898/2026.04.27.716980, read off the plot by hand.", ""]  # fmt: skip
    (REPORTS / "K1_published_check.md").write_text("\n".join(md))
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
