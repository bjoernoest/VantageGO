"""Prediction explorer: one self-contained HTML page to pick a protein, see its top predictions and why they were made.

    python paper_cafa5/export_explorer.py                 # -> reports/cafa5stack_ext/explain/explorer.html
    python paper_cafa5/export_explorer.py --out x.html --top-nb 20

Reads the explanation tables of ``cafa5stack.extensions.explain`` (submit_cafa5_explain.sh):

* always: ``reports/cafa5stack_ext/explain/{cases,neighbours,summary}.tsv`` (in git; the cases, the GNN's neighbour
  attributions, the overall numbers);
* when present (the data folder on the cluster): ``data_cafa5stack/ext/explain/gnn/summary.tsv(.gz)`` (logit parts per
  case), ``stacker/cases.tsv`` (stacker score, members' scores, drop without each member, log-odds parts),
  ``exact/net_cases.tsv`` and ``exact/knn.tsv`` (label propagation and kNN);
* when present (explain gnn --channels --faithfulness, then report): ``neighbour_channels.tsv`` (exact STRING channel
  split per neighbour), ``faithfulness.tsv``, ``faithfulness_curves.tsv``, ``sanity.tsv``, ``channels_exact.tsv``. Run it on the cluster for the full page; on the
  laptop the page shows the network attributions and marks the other panels as not exported.

The data are embedded as JSON in ``explorer_template.html`` (next to this script), so the page opens offline; with
``--split`` they go to ``explorer_data.json`` beside the page, which then loads them.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
REP = ROOT / "reports" / "cafa5stack_ext" / "explain"
DATA = ROOT / "data_cafa5stack" / "ext" / "explain"
TEMPLATE = Path(__file__).with_name("explorer_template.html")
ASPECTS = ("BPO", "MFO", "CCO")


def read(p: Path) -> pd.DataFrame | None:
    for q in (p, p.with_name(p.name + ".gz")):
        if q.exists():
            return pd.read_csv(q, sep="\t", dtype={"protein": str, "neighbour": str})
    return None


def r4(x) -> float | None:
    x = float(x)
    return None if math.isnan(x) else round(x, 4)


def seed_mean(df: pd.DataFrame) -> pd.DataFrame:
    num = df.select_dtypes("number").columns.difference(["case_id", "seed"])
    return df.groupby("case_id")[list(num)].mean().reset_index()


def build(top_nb: int, rep: Path = REP, data: Path = DATA) -> dict:
    cases = read(rep / "cases.tsv")
    if cases is None:
        raise SystemExit(f"missing {rep / 'cases.tsv'} (run the explanations first: submit_cafa5_explain.sh)")
    nb = read(rep / "neighbours.tsv")
    summ = read(rep / "summary.tsv")
    acc: dict[str, int] = {}

    def ai(a: str) -> int:
        return acc.setdefault(a, len(acc))

    for p in cases.protein.unique():
        ai(p)
    out: dict = {"cases": [], "nb": {}, "nbch": {}, "gnn": {}, "stack": {}, "net": {}, "knn": {}}
    for c in cases.sort_values(["protein", "aspect", "rank"]).itertuples():
        out["cases"].append([int(c.case_id), ai(c.protein), ASPECTS.index(c.aspect), c.term, str(c.name), int(c.rank),
                             r4(c.ref_score), r4(c.ia), bool(c.has_network)])  # fmt: skip
    channels: list[str] = []
    if nb is not None and len(nb):
        nb = nb[nb.model == "gnn"] if "model" in nb else nb
        nb = nb.assign(channel=nb.channel.fillna(""), a=nb.total.abs())
        channels = sorted(nb.channel.unique().tolist())
        nb = nb.sort_values(["case_id", "a"], ascending=[True, False]).groupby("case_id").head(top_nb)
        for cid, g in nb.groupby("case_id"):
            out["nb"][str(cid)] = [[ai(r.neighbour), 0 if r.relation == "string" else 1, channels.index(r.channel), r4(r.mp),
                                    r4(r.label), r4(r.weight)] for r in g.itertuples()]  # fmt: skip
    nch = read(rep / "neighbour_channels.tsv")  # exact channel split (explain gnn --channels, then report)
    if nch is not None and len(nch):
        for cat in nch.category.unique():
            if cat not in channels:
                channels.append(cat)
        for cid, g in nch.groupby("case_id"):
            out["nbch"][str(cid)] = [[ai(r.neighbour), channels.index(r.category), r4(r.total)] for r in g.itertuples()]
    gs = read(data / "gnn" / "summary.tsv")
    if gs is not None and len(gs):
        for r in seed_mean(gs).itertuples():
            out["gnn"][str(r.case_id)] = [r4(getattr(r, k, np.nan)) for k in
                                          ("base", "sequence", "network_mp", "network_label", "n_neighbours", "n50",
                                           "delta_top3", "delta_random3")]  # fmt: skip
    st = read(data / "stacker" / "cases.tsv")
    if st is not None and len(st):
        for r in st.to_dict("records"):
            out["stack"][str(r["case_id"])] = {
                "all": r4(r.get("stack_all", np.nan)), "stack": r4(r.get("stack_score", np.nan)),
                "ev": r4(r.get("evidence", np.nan)), "used": r.get("used", ""),
                "score": {k[6:]: r4(v) for k, v in r.items() if k.startswith("score_")},
                "drop": {k[6:]: r4(v) for k, v in r.items() if k.startswith("delta_")},
                "lo": {k[8:]: r4(v) for k, v in r.items() if k.startswith("logodds_") and not pd.isna(v)}}  # fmt: skip
    nc = read(data / "exact" / "net_cases.tsv")
    if nc is not None and len(nc):
        for r in nc.itertuples():
            out["net"][str(r.case_id)] = [r4(r.score), int(r.carriers), int(getattr(r, "degree_string", 0)),
                                          int(getattr(r, "degree_profile", 0))]  # fmt: skip
    kn = read(data / "exact" / "knn.tsv")
    if kn is not None and len(kn):
        for cid, g in kn.groupby("case_id"):
            out["knn"][str(cid)] = [[ai(r.neighbour), r4(r.cosine), r4(r.weight), bool(r.carries), bool(r.self)] for r in g.itertuples()]
    for name, key in (("faithfulness.tsv", "faith"), ("faithfulness_curves.tsv", "curves"), ("sanity.tsv", "sanity"),
                      ("channels_exact.tsv", "chexact")):  # fmt: skip
        t = read(rep / name)
        out[key] = [] if t is None else json.loads(t.round(4).to_json(orient="records"))
    glob = {}
    if summ is not None:
        for r in summ.itertuples():
            glob.setdefault(str(r.metric), {})[str(r.group)] = r4(r.value)
    cal = read(HERE / "explorer_calibration.tsv")  # calibration.py (cluster): hit rate per score bin on held-out proteins
    if cal is not None and len(cal):
        out["cal"] = json.loads(cal.round(4).to_json(orient="records"))
    out["acc"] = list(acc)
    names = read(HERE / "explorer_names.tsv")  # fetch_protein_names.py: gene, protein name, species from UniProt
    if names is not None:
        nm = {r.accession: r for r in names.fillna("").itertuples()}
        expl = set(cases.protein)  # full names for the explained proteins, the gene only for neighbours (size)
        out["names"] = {str(i): ([nm[a].gene, nm[a].protein, nm[a].species] if a in expl else [nm[a].gene])
                        for a, i in acc.items() if a in nm and (nm[a].gene or a in expl)}
    out["channels"] = channels
    out["glob"] = glob
    out["meta"] = {"created": dt.date.today().isoformat(), "proteins": int(cases.protein.nunique()), "cases": len(cases),
                   "has": {k: bool(out[k]) for k in ("nb", "nbch", "gnn", "stack", "net", "knn", "faith", "sanity")}}  # fmt: skip
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(REP / "explorer.html"))
    ap.add_argument("--top-nb", type=int, default=20, help="neighbours kept per prediction (largest |contribution|)")
    ap.add_argument("--rep", default=str(REP))
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--split", action="store_true", help="write explorer_data.json beside the page instead of embedding it")
    a = ap.parse_args(argv)
    d = build(a.top_nb, Path(a.rep), Path(a.data))
    js = json.dumps(d, separators=(",", ":")).replace("</", "<\\/")
    template = TEMPLATE.read_text()
    if a.split:  # the page and explorer_data.json beside it (for hosting); the page fetches the data
        html = template
        Path(a.out).with_name("explorer_data.json").write_text(js)
    else:
        html = template.replace("/*__DATA__*/null", js)
    Path(a.out).write_text(html)
    print(f"{a.out}: {d['meta']['proteins']} proteins, {d['meta']['cases']} predictions, {len(html) / 1e6:.1f} MB; "
          f"panels: {', '.join(k for k, v in d['meta']['has'].items() if v)}")  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
