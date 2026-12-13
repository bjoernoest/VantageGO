#!/usr/bin/env python
"""Everything the CAFA5 paper outline asks for, in one script.

    python paper_cafa5/paper_data.py                   # login node: the light steps here, then submits the stacker (no look at the
                                                       # ground truth) and ONE CPU job for the heavy steps
    python paper_cafa5/paper_data.py --stack-final     # once reports/cafa5stack/use_stack.tsv exists: the stacker's single look,
                                                       # then the heavy job again (only the new models are scored, the rest is cached)
    python paper_cafa5/paper_data.py --local           # the heavy steps in this process (an interactive compute node, >= 160 GB)
    python paper_cafa5/paper_data.py --dry-run         # print what would be submitted, submit nothing
    python paper_cafa5/paper_data.py --only bib,looks  # some steps only (names below)

Light steps (login node; ``bib`` and ``taxdump`` need the internet; nothing reads the ground truth):
  looks       every look at the final ground truth per model, from the final_runs.log files       -> ground_truth_looks.tsv
  fusions     the components of every fusion (cafa5.fuse.VARIANTS)                                -> fusions.tsv, thesis_fusions.tex
  hyper       argparse defaults, keyword defaults and constants of the model code (raw)           -> hyperparameters_raw.tsv
  deviations  the deviation table of CAFA5EXT_RUN.md                                              -> deviations.tsv, thesis_deviations.tex
  bib         BibTeX by DOI, the Zenodo record, the preprint's publication status                 -> paper_cafa5/fetched.bib, bib_status.tsv
  taxdump     the NCBI taxonomy of the last archive before the 2023-08-21 deadline               -> data_cafa5/raw/taxdump_<date>/

Heavy steps (one Slurm job, 16 CPUs, 160 GB; ``report`` reads the final ground truth and logs that in reports/cafa5/final_runs.log):
  taxon       proteins that have a STRING network only through the taxon mapping; 2023 vs current taxonomy
              -> taxon_mapping_summary.tsv, taxon_mapping_species.tsv, taxon_mapping_2023.tsv, thesis_taxonmap.tex
  overlap     per evaluation protein: STRING top-k neighbours vs ProtT5 top-k neighbours in the same genome -> neighbour_overlap.tsv
  report      cafa5stack.report, extended: the attention GNN (nested folder) and the released baselines are scored, more pairs, every
              pair per cell (ontology x setting), the network split and the overlap bins per cell with intervals, at the model's own
              threshold and re-maximised. Writes reports/cafa5/report_{cells,ranking,paired,network}.tsv and REPORT.md (the files
              make_thesis_tables reads) and paired_all.tsv, groups.tsv. Results per model are cached (runs_cafa5/paper_data_cache/).
  tables      make_thesis_tables.py, then thesis_paired_ontology / network_ontology / overlap .tex

Outputs go to reports/cafa5/paper_data/ (small tables, meant for git) and paper_cafa5/tables/; SUMMARY.md there lists the numbers the
outline needs. The frozen code and results are only read; the only files of the existing pipeline this writes are the four report_*.tsv
and REPORT.md (the same files ``python -m cafa5stack.report`` writes) and one line per run in reports/cafa5/final_runs.log.

Resampling (``--resample``): ``joint`` (default) draws one multiplicity per evaluation protein and uses it in every cell, so a protein
that is in several cells (NK BPO and NK MFO) moves them together; ``cell`` draws each cell on its own, exactly as cafa5stack.report.
Either way all models share the resamples (paired differences) and the threshold is re-maximised in every resample. Not covered here
because they need new training runs: the spread between seeds (no per-seed predictions are saved) and the STRING channel ablation of
the GNN.
"""

from __future__ import annotations

import argparse
import ast
import datetime as dt
import hashlib
import io
import json
import logging
import os
import pickle
import re
import runpy
import shlex
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

R5 = ROOT / "reports" / "cafa5"
R5X = ROOT / "reports" / "cafa5ext"
RS = ROOT / "reports" / "cafa5stack"
OUT = R5 / "paper_data"
CACHE = ROOT / "runs_cafa5" / "paper_data_cache"  # run output, kept out of git (tests/test_repo_hygiene.py)
TABLES = ROOT / "paper_cafa5" / "tables"
LOGS = ROOT / "logs"
DEADLINE = "2023-08-21"
LIGHT = ("looks", "fusions", "hyper", "deviations", "bib", "taxdump")
HEAVY = ("taxon", "overlap", "report", "tables")
ASPECTS = ("BPO", "MFO", "CCO")
ALL_CELLS = [(s, a) for s in ("NK", "LK", "PK") for a in ASPECTS]
RANK_CELLS = [(s, a) for s in ("NK", "LK") for a in ASPECTS]
TOL = 0.002  # as cafa5stack.report: a cell further than this from the evaluator's own number gets no interval
MIN_GROUP = 20  # as cafa5stack.report: a group with this many proteins or fewer in a cell gets no number
CACHE_VERSION = 1
log = logging.getLogger("paper_data")

NAMES = {  # short names for tables; the GNNs by their cell of the 2 x 2 design (protein side / head)
    "mlp": "MLP (ProtT5 + taxon)", "net_full": "label propagation", "gnn": "GNN-res/lin", "gnn_go": "GNN-att/term",
    "k5_gnn_att": "GNN-att/lin", "fuse_seq": "fusion (MLP+BLAST+kNN)", "fuse_net": "fusion + label propagation",
    "fuse_gnn": "fusion + GNN", "fuse_gnn_go": "fusion + GNN-att/term", "fuse_all": "fusion + non-exp.",
    "fuse_all_net": "fusion + non-exp. + label propagation", "fuse_all_gnn": "fusion + non-exp. + GNN",
    "fuse_all_gnn_go": "fusion + non-exp. + GNN-att/term", "k5_deepgraphgo_all": "DeepGraphGO",
    "k5_deepgraphgo_clean": "DeepGraphGO without database/text mining", "k5_interpro_only_gcn0": "DeepGraphGO, 0 graph layers",
    "k5_deepgozero": "DeepGOZero", "k5_deepgozero_zero": "DeepGOZero + zero-shot terms", "k5_interpro_mlp": "DeepGOZero without axioms",
    "stack": "stacker", "stack_all": "stacker + non-exp.", "rel_blast_CAFA5": "BLAST (released)",
    "rel_prott5_cosine_3": "ProtT5 kNN k=3 (released)", "rel_all_evidence": "non-exp. annotations (released)",
    "rel_naive_ours": "naive (training frequencies)", "zero_shot": "zero-shot link predictor", "ret_base": "stacker (refit)",
    "ret_gate": "stacker + retrieval gate", "ret_replace": "stacker, soft retrieval + gate",
    "ext_plus": "extended stacker", "extension_fused": "mean of stacker and extended stacker",
    "xasp_base": "stacker (refit)", "xasp_xpred": "stacker + predicted MF/CC for BP",
    "xasp_xknown": "stacker + known or predicted MF/CC for BP",
    "fused_pyboost": "mean of stacker and Py-Boost extended stacker",
    "zs_hybrid_ext_plus_v3": "extended stacker + gated zero-shot tail",
}  # fmt: skip
CONTRASTS = [  # (a, b, what a - b measures); the first two are the primary contrasts of the outline
    ("gnn", "mlp", "primary 1: GNN over the MLP it extends"),
    ("fuse_gnn", "fuse_seq", "primary 2: the GNN as a fusion component"),
    ("fuse_all_gnn", "fuse_all", "the GNN as a fusion component, with non-exp. annotations"),
    ("net_full", "mlp", "label propagation alone against the MLP"),
    ("fuse_net", "fuse_seq", "label propagation as a fusion component"),
    ("fuse_all_net", "fuse_all", "label propagation as a fusion component, with non-exp. annotations"),
    ("fuse_gnn", "fuse_net", "GNN against label propagation inside the fusion"),
    ("fuse_all_gnn", "fuse_all_net", "GNN against label propagation inside the fusion, with non-exp. annotations"),
    ("k5_gnn_att", "gnn", "2x2: protein side (attention + gate against residual), linear head"),
    ("gnn_go", "k5_gnn_att", "2x2: head (term nodes against linear), attention protein side"),
    ("gnn_go", "gnn", "term-node GNN against the first GNN"),
    ("fuse_gnn_go", "fuse_gnn", "term-node GNN against the first GNN inside the fusion"),
    ("fuse_all_gnn_go", "fuse_all_gnn", "term-node GNN against the first GNN inside the fusion, with non-exp. annotations"),
    ("k5_deepgraphgo_all", "k5_interpro_only_gcn0", "DeepGraphGO: what the graph layers add"),
    ("k5_deepgraphgo_all", "k5_deepgraphgo_clean", "DeepGraphGO: what STRING's database and text-mining channels add"),
    ("k5_deepgozero", "k5_interpro_mlp", "DeepGOZero: what the axiom loss adds"),
    ("k5_deepgozero_zero", "k5_deepgozero", "DeepGOZero: scoring the zero-shot terms too"),
    ("k5_deepgraphgo_all", "gnn", "DeepGraphGO against the STRING GNN"),
    ("fuse_gnn", "k5_deepgraphgo_all", "fusion + GNN against DeepGraphGO"),
    ("stack", "fuse_gnn", "stacker against the mean fusion"),
    ("stack_all", "fuse_all_gnn", "stacker against the mean fusion, with non-exp. annotations"),
    ("zero_shot", "gnn", "zero-shot link predictor against the fixed-list GNN"),
    ("zero_shot", "gnn_go", "zero-shot link predictor against the GO-node GNN"),
    ("ret_gate", "ret_base", "stacker with retrieval-gate features against the same stacker without them"),
    ("ret_replace", "ret_base", "stacker with soft adaptive retrieval and gate features against the same stacker"),
    ("ext_plus", "stack_all", "extended stacker against the stacker with non-exp. annotations"),
    ("extension_fused", "stack_all", "mean of the two stackers against the stacker with non-exp."),
    ("xasp_xpred", "xasp_base", "BP stacker with predicted MF/CC profile features against the same stacker"),
    ("xasp_xknown", "xasp_base", "BP stacker with known-or-predicted MF/CC features against the same"),
    ("fused_pyboost", "extension_fused", "exploratory: Py-Boost extended stacker in the mean"),
    ("zs_hybrid_ext_plus_v3", "ext_plus", "zero-shot v3 tail terms behind the parent gate, same stacker"),
]
NETWORK_CONTRASTS = [("gnn", "mlp"), ("fuse_gnn", "fuse_seq"), ("fuse_all_gnn", "fuse_all"), ("net_full", "mlp")]
BIB = [  # key, DOI, a word the fetched title must contain
    ("radivojac2013", "10.1038/nmeth.2340", "large-scale evaluation"),
    ("zhou2019", "10.1186/s13059-019-1835-8", "CAFA challenge"),
    ("szklarczyk2021", "10.1093/nar/gkaa1074", "STRING"),
    ("clark2013", "10.1093/bioinformatics/btt228", "information-theoretic"),
    ("kulmanov2022", "10.1093/bioinformatics/btac256", "DeepGOZero"),
    ("jiang2016", "10.1186/s13059-016-1037-6", "expanded evaluation"),
]
ZENODO_RECORD = "22381862"
PREPRINT_DOI = "10.64898/2026.04.27.716980"


# ----------------------------------------------------------------------------------------------------------------- helpers
def name_of(m: str) -> str:
    return NAMES.get(m, m)


def short(m: str) -> str:
    """Names for the LaTeX tables."""
    return {"mlp": "MLP", "fuse_seq": "fusion"}.get(m, name_of(m)).replace("fusion (MLP+BLAST+kNN)", "fusion")


def tex(s: str) -> str:
    rep = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
           "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}  # fmt: skip
    return "".join(rep.get(ch, ch) for ch in str(s))


def ci(v, lo, hi, digits: int = 3) -> str:
    if v is None or not np.isfinite(v):
        return "--"
    if lo is None or not np.isfinite(lo):
        return f"{v:.{digits}f}"
    return f"{v:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def write_tex(name: str, lines: list[str]) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / f"thesis_{name}.tex").write_text("\n".join(lines) + "\n")
    log.info("wrote paper_cafa5/tables/thesis_%s.tex", name)


def save(df: pd.DataFrame, name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / name
    df.to_csv(p, sep="\t", index=False)
    log.info("wrote %s (%d rows)", p.relative_to(ROOT), len(df))
    return p


def fetch(url: str, accept: str | None = None, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "net_predict paper_data", **({"Accept": accept} if accept else {})})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


# ----------------------------------------------------------------------------------------------------------------- light steps
def step_looks(a) -> None:
    """Every look at the final ground truth, from the run logs, per model and log."""
    rows = []
    for f in (R5 / "final_runs.log", R5X / "final_runs.log"):
        if not f.exists():
            continue
        for line in f.read_text().splitlines():
            p = line.rstrip("\n").split("\t")
            if len(p) >= 2:
                rows.append({"log": str(f.relative_to(ROOT)), "time": p[0], "model": p[1], "settings": " ".join(p[2:])})
    if not rows:
        log.warning("no final_runs.log found")
        return
    d = pd.DataFrame(rows)
    g = d.groupby(["log", "model"], sort=False)
    out = g.agg(looks=("time", "size"), first=("time", "min"), last=("time", "max"),
                distinct_settings=("settings", "nunique"), settings=("settings", lambda s: " | ".join(dict.fromkeys(s)))).reset_index()  # fmt: skip
    out["last_settings"] = g.settings.last().to_numpy()
    save(out, "ground_truth_looks.tsv")


def _literal_assign(tree: ast.Module, name: str):
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise KeyError(name)


def step_fusions(a) -> None:
    tree = ast.parse((ROOT / "src" / "cafa5" / "fuse.py").read_text())
    variants, released = _literal_assign(tree, "VARIANTS"), _literal_assign(tree, "COMPONENTS")
    what = {"mlp": "MLP (ProtT5 + taxon)", "net": "label propagation (net_full)", "gnn": "STRING GNN (cafa5.gnn)",
            "gnn_go": "STRING GNN with GO term nodes (cafa5.gnn_go)"}  # fmt: skip
    nice = {"blast": "BLAST", "knn": "ProtT5 kNN, k = 3", "evidence": "non-experimental annotations"}
    what |= {k: f"{nice.get(k, k)} (released baseline {v})" for k, v in released.items()}
    rows = [{"fusion": f, "components": ", ".join(c), "described": "; ".join(what.get(x, x) for x in c), "n": len(c),
             "weight_each": round(1 / len(c), 4)} for f, c in variants.items()]  # fmt: skip
    save(pd.DataFrame(rows), "fusions.tsv")
    lines = [r"\begin{tabular}{lp{9cm}c}", r"\toprule", r"Fusion & Components (unweighted mean) & weight each \\", r"\midrule"]
    lines += [f"{tex(short(r['fusion']))} & {tex(re.sub(r' [(]released baseline [^)]*[)]', ' (released)', r['described']))} & 1/{r['n']} \\\\" for r in rows]
    write_tex("fusions", [*lines, r"\bottomrule", r"\end{tabular}"])


HYPER_FILES = [
    "src/cafa5/mlp.py", "src/cafa5/gnn.py", "src/cafa5/gnn_go.py", "src/cafa5/net.py", "src/cafa5/string_net.py",
    "src/cafa5/fuse.py", "src/cafa5ext/gnn_att.py", "src/cafa5ext/dgg.py", "src/cafa5ext/dgz.py", "src/cafa5ext/axioms.py",
    "src/cafa5stack/folds.py", "src/cafa5stack/stack.py", "src/cafa5stack/run.py", "src/cafa5stack/oof.py",
]  # fmt: skip


def hyper_rows(path: Path) -> list[dict]:
    """argparse options, keyword defaults of functions and module constants of one file (read with ast, nothing is imported)."""
    src = path.read_text()
    tree = ast.parse(src)
    rel = str(path.relative_to(ROOT))
    def seg(n) -> str:
        if isinstance(n, ast.Constant) and isinstance(n.value, str):
            return n.value
        return (ast.get_source_segment(src, n) or "").replace("\n", " ")[:160]

    rows = []
    for node in tree.body:  # module constants
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            n = node.targets[0].id
            if n.isupper() and isinstance(node.value, (ast.Constant, ast.Tuple, ast.List, ast.UnaryOp, ast.BinOp)):
                rows.append({"file": rel, "kind": "constant", "scope": "", "name": n, "default": seg(node.value), "help": ""})
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = node.args
            pos = args.posonlyargs + args.args
            for arg, d in zip(pos[len(pos) - len(args.defaults):], args.defaults, strict=True):
                rows.append({"file": rel, "kind": "keyword default", "scope": node.name, "name": arg.arg, "default": seg(d), "help": ""})
            for arg, d in zip(args.kwonlyargs, args.kw_defaults, strict=True):
                if d is not None:
                    rows.append({"file": rel, "kind": "keyword default", "scope": node.name, "name": arg.arg, "default": seg(d), "help": ""})
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
            flags = [x.value for x in node.args if isinstance(x, ast.Constant) and isinstance(x.value, str)]
            kw = {k.arg: k.value for k in node.keywords if k.arg}
            act = kw.get("action")
            store_true = isinstance(act, ast.Constant) and act.value == "store_true"
            default = seg(kw["default"]) if "default" in kw else ("False" if store_true else "")
            rows.append({"file": rel, "kind": "command-line option", "scope": "main", "name": " ".join(flags), "default": default,
                         "help": seg(kw["help"]).strip("'\"") if "help" in kw else ""})  # fmt: skip
    return rows


def step_hyper(a) -> None:
    rows = []
    for f in HYPER_FILES:
        p = ROOT / f
        if p.exists():
            rows += hyper_rows(p)
        else:
            log.warning("missing %s", f)
    save(pd.DataFrame(rows, columns=["file", "kind", "scope", "name", "default", "help"]), "hyperparameters_raw.tsv")


def parse_md_table(text: str, heading: str) -> pd.DataFrame:
    """The first markdown table after ``heading``."""
    lines = text.splitlines()
    start = next(i for i, x in enumerate(lines) if x.strip().startswith("#") and heading.lower() in x.lower())
    rows = []
    for x in lines[start + 1:]:
        s = x.strip()
        if s.startswith("|"):
            cells = [c.strip() for c in s.strip("|").split("|")]
            if all(set(c) <= set("-: ") for c in cells):
                continue
            rows.append(cells)
        elif rows:
            break
    head, body = rows[0], rows[1:]
    return pd.DataFrame(body, columns=[h or "item" for h in head])


def md_plain(s: str) -> str:
    return re.sub(r"\*\*(.*?)\*\*", r"\1", s).replace("`", "")


def step_deviations(a) -> None:
    d = parse_md_table((ROOT / "CAFA5EXT_RUN.md").read_text(), "Deviations from the published methods")
    d = d.apply(lambda col: col.map(md_plain))
    save(d, "deviations.tsv")
    cols = list(d.columns)
    lines = [r"\begin{tabular}{p{3.2cm}p{5.2cm}p{7.2cm}}", r"\toprule", " & ".join(tex(c.capitalize()) for c in cols) + r" \\", r"\midrule"]
    lines += [" & ".join(tex(v) for v in r) + r" \\" for r in d.itertuples(index=False)]
    write_tex("deviations", [*lines, r"\bottomrule", r"\end{tabular}"])


def _bibtex_title(entry: str) -> str:
    m = re.search(r"\btitle\s*=\s*\{((?:[^{}]|\{[^{}]*\})*)\}", entry, flags=re.I)
    return re.sub(r"[{}]", "", m.group(1)).strip() if m else ""


def _rekey(entry: str, key: str) -> str:
    return re.sub(r"^(\s*@\w+\s*\{)\s*[^,]*,", lambda m: f"{m.group(1)}{key},", entry, count=1)


def step_bib(a) -> None:
    entries, status = [], []
    for key, doi, word in BIB:
        try:
            e = fetch(f"https://doi.org/{doi}", "application/x-bibtex; charset=utf-8").decode("utf-8").strip()
            title = _bibtex_title(e)
            ok = word.lower() in title.lower()
            entries.append(_rekey(e, key) + "\n")
            status.append({"key": key, "doi": doi, "status": "ok" if ok else f"CHECK: title does not contain '{word}'", "title": title})
        except Exception as ex:  # noqa: BLE001 - one failed lookup must not stop the others
            status.append({"key": key, "doi": doi, "status": f"failed: {ex}", "title": ""})
    try:  # the Zenodo record: its creators and the citation it asks for
        z = json.loads(fetch(f"https://zenodo.org/api/records/{ZENODO_RECORD}", "application/json"))
        md = z.get("metadata", {})
        authors = " and ".join(c.get("name", "") for c in md.get("creators", []))
        entries.append("@misc{cafa5eval,\n" f"  author       = {{{authors}}},\n  title        = {{{md.get('title', '')}}},\n"
                       f"  year         = {{{str(md.get('publication_date', ''))[:4]}}},\n  publisher    = {{Zenodo}},\n"
                       f"  doi          = {{{z.get('doi') or md.get('doi', '')}}},\n  note         = {{Version {md.get('version', '')}}}\n}}\n")  # fmt: skip
        status.append({"key": "cafa5eval", "doi": z.get("doi", ""), "status": "ok", "title": md.get("title", "")})
    except Exception as ex:  # noqa: BLE001
        status.append({"key": "cafa5eval", "doi": "", "status": f"failed: {ex}", "title": ""})
    published = None  # has the CAFA5 preprint a journal version?
    for url in (f"https://api.biorxiv.org/details/biorxiv/{PREPRINT_DOI}", f"https://api.crossref.org/works/{PREPRINT_DOI}"):
        try:
            j = json.loads(fetch(url, "application/json"))
            if j.get("collection"):
                pubs = {c.get("published") for c in j["collection"]} - {None, "NA", ""}
                published = ", ".join(sorted(pubs)) if pubs else "no journal version"
            elif "message" in j:
                rel = j["message"].get("relation", {}).get("is-preprint-of", [])
                published = ", ".join(r.get("id", "") for r in rel) if rel else "no journal version"
            else:
                continue
            break
        except Exception:  # noqa: BLE001, S112
            continue
    status.append({"key": "cafa5_2026", "doi": PREPRINT_DOI, "status": f"published: {published}" if published else "could not check: open the preprint page", "title": ""})
    head = ("% Fetched by paper_cafa5/paper_data.py (step bib). Check every entry against the publisher's page, then copy the ones you need\n"
            "% into thesis_cafa5/references.bib. kulmanov2022 is DeepGOZero (the thesis cites kulmanov2024 = DeepGO-SE for it, l.76).\n"
            "% The full CAFA5 report author list is already in paper_cafa5/refs_additions.bib (key cafa5report).\n\n")  # fmt: skip
    (ROOT / "paper_cafa5" / "fetched.bib").write_text(head + "\n".join(entries))
    log.info("wrote paper_cafa5/fetched.bib (%d entries)", len(entries))
    save(pd.DataFrame(status), "bib_status.tsv")


def step_taxdump(a) -> None:
    """NCBI taxdump archive of the last month before the deadline (nodes.dmp, names.dmp), for the taxon-mapping check."""
    from cafa5 import RAW

    have = sorted(RAW.glob("taxdump_*/nodes.dmp"))
    if have:
        log.info("taxdump already there: %s", have[-1].parent.name)
        return
    base = "https://ftp.ncbi.nlm.nih.gov/pub/taxonomy/taxdump_archive/"
    listing = fetch(base).decode("utf-8", "replace")
    dates = sorted({d for d in re.findall(r"taxdmp_(\d{4}-\d{2}-\d{2})\.zip", listing) if d <= DEADLINE})
    if not dates:
        raise RuntimeError(f"no taxdmp_<date>.zip before {DEADLINE} listed at {base}")
    day = dates[-1]
    out = RAW / f"taxdump_{day}"
    out.mkdir(parents=True, exist_ok=True)
    log.info("downloading taxdmp_%s.zip", day)
    with zipfile.ZipFile(io.BytesIO(fetch(f"{base}taxdmp_{day}.zip", timeout=600))) as z:
        for n in ("nodes.dmp", "names.dmp", "merged.dmp"):
            if n in z.namelist():
                (out / n).write_bytes(z.read(n))
    log.info("taxonomy of %s in %s", day, out.relative_to(ROOT))


# ----------------------------------------------------------------------------------------------------------------- heavy: data
def load_proteins() -> pd.DataFrame:
    from cafa5.data import PROCESSED

    return pd.read_parquet(PROCESSED / "proteins.parquet")


def load_network(proteins: pd.DataFrame):
    """The combined STRING graph of the frozen network component, rows in ``proteins`` order (the stacker's cache, built if missing)."""
    import scipy.sparse as sp

    from cafa5.string_net import STRING_DIR
    from cafa5stack import DATA as SDATA

    f, tm = SDATA / "graphs.npz", STRING_DIR / "taxon_map.tsv"
    if f.exists():
        if tm.exists() and f.stat().st_mtime < tm.stat().st_mtime:
            log.warning("%s is older than %s: it may predate the taxon mapping (checked against coverage.txt)", f, tm)
        z = np.load(f, allow_pickle=False)
        comb = sp.csr_matrix((z["c_data"], z["c_idx"], z["c_ptr"]), shape=tuple(z["shape"]))
    else:
        from cafa5stack.oof import load_graphs

        comb, _, _ = load_graphs(SimpleNamespace(proteins=proteins))
    if comb.shape[0] != len(proteins):
        raise RuntimeError(f"graph has {comb.shape[0]} rows, proteins.parquet {len(proteins)}: delete {f} and run again")
    return comb.tocsr()


def eval_proteins() -> list[str]:
    from cafa5.naive import eval_proteins as ev

    return ev()


def coverage_count(path: Path) -> tuple[int, int] | None:
    if not path.exists():
        return None
    m = re.search(r"(\d+) of (\d+)", path.read_text())
    return (int(m.group(1)), int(m.group(2))) if m else None


def read_names(taxa: set[int]) -> dict[int, str]:
    from cafa5 import RAW
    from cafa5.string_net import STRING_DIR

    for f in [STRING_DIR.parent / "names.dmp", *sorted(RAW.glob("taxdump_*/names.dmp"))[::-1]]:
        if f.exists():
            out = {}
            with open(f) as fh:
                for line in fh:
                    p = line.split("\t|\t")
                    if len(p) >= 4 and p[3].startswith("scientific name") and int(p[0]) in taxa:
                        out[int(p[0])] = p[1]
            return out
    return {}


def build_ctx(a, need_graph: bool = True) -> SimpleNamespace:
    proteins = load_proteins()
    ctx = SimpleNamespace(proteins=proteins, row={p: i for i, p in enumerate(proteins.accession)})
    ctx.ev = [p for p in eval_proteins() if p in ctx.row]
    ctx.ev_rows = np.array([ctx.row[p] for p in ctx.ev], dtype=np.int64)
    if need_graph:
        ctx.comb = load_network(proteins)
        ctx.has_net = np.diff(ctx.comb.indptr) > 0
        n_ev = int(ctx.has_net[ctx.ev_rows].sum())
        cov = coverage_count(R5 / "net" / "net_full" / "coverage.txt")
        ctx.coverage_check = (n_ev, cov)
        if cov and cov[0] != n_ev:
            log.warning("evaluation proteins with a network: %d here, %d in net_full/coverage.txt: the graph cache differs from the "
                        "one the network component used (delete data_cafa5stack/graphs.npz and run again)", n_ev, cov[0])  # fmt: skip
    return ctx


def step_taxon(a, ctx) -> None:
    from cafa5 import RAW
    from cafa5 import string_net as sn
    from cafa5 import string_species as ss

    taxa = sn.protein_taxa()
    if not taxa.accession.equals(ctx.proteins.accession):
        raise RuntimeError("protein_taxa() is not in proteins.parquet order")
    tax = taxa.taxon.to_numpy()
    mapper = ss.load_mapper(sn.STRING_DIR, sn.VERSION)
    if mapper is None:
        log.warning("no STRING species list or nodes.dmp: taxon step skipped")
        return
    tm_file = sn.STRING_DIR / "taxon_map.tsv"
    if tm_file.exists():
        tm = pd.read_csv(tm_file, sep="\t")
        kept_of = dict(zip(tm.taxon.astype(int), tm.kept.astype(bool), strict=True))
    else:  # recompute the rule of the network component
        kept, _ = sn.choose_taxa(taxa)
        ks = set(kept)
        kept_of = {int(t): bool(ks & set(mapper.candidates(int(t)))) for t in np.unique(tax[tax > 0])}
    uniq = [int(t) for t in np.unique(tax[tax > 0])]
    cand = {t: mapper.candidates(t) for t in uniq}
    own = np.array([t in mapper.species for t in tax])
    has_cand = np.array([bool(cand.get(int(t))) for t in tax])
    kept = np.array([kept_of.get(int(t), False) for t in tax])
    via = ~own & has_cand & kept
    ev = np.zeros(len(tax), dtype=bool)
    ev[ctx.ev_rows] = True
    train = ctx.proteins.is_train.to_numpy() if "is_train" in ctx.proteins else np.zeros(len(tax), bool)
    rows = []
    for label, sel in (("training proteins", train), ("evaluation proteins", ev), ("all proteins", np.ones(len(tax), bool))):
        rows.append({"proteins": label, "n": int(sel.sum()), "taxon known": int((sel & (tax > 0)).sum()),
                     "in a kept STRING genome": int((sel & kept).sum()), "kept genome only through the mapping": int((sel & via).sum()),
                     "with >= 1 STRING edge": int((sel & ctx.has_net).sum()),
                     "with an edge only through the mapping": int((sel & via & ctx.has_net).sum())})  # fmt: skip
    before = coverage_count(ROOT / "reports" / "cafa5_before_taxonmap" / "net" / "net_full" / "coverage.txt")
    after = coverage_count(R5 / "net" / "net_full" / "coverage.txt")
    summ = pd.DataFrame(rows)
    summ["coverage.txt before mapping"] = [None, f"{before[0]} of {before[1]}" if before else None, None]
    summ["coverage.txt after mapping"] = [None, f"{after[0]} of {after[1]}" if after else None, None]
    save(summ, "taxon_mapping_summary.tsv")
    names = read_names(set(uniq) | {s for c in cand.values() for s in c})
    df = pd.DataFrame({"taxon": tax, "train": train, "ev": ev, "evnet": ev & ctx.has_net, "via": via})
    df = df[df.taxon > 0]
    sp_rows = df.groupby("taxon").agg(training=("train", "sum"), evaluation=("ev", "sum"), evaluation_with_network=("evnet", "sum")).reset_index()
    sp_rows["name"] = sp_rows.taxon.map(lambda t: names.get(int(t), ""))
    sp_rows["string_genomes"] = sp_rows.taxon.map(lambda t: ",".join(map(str, cand.get(int(t), []))))
    sp_rows["own_genome_in_string"] = sp_rows.taxon.map(lambda t: int(t) in mapper.species)
    sp_rows["kept"] = sp_rows.taxon.map(lambda t: kept_of.get(int(t), False))
    sp_rows["through_mapping"] = ~sp_rows.own_genome_in_string & sp_rows.kept & (sp_rows.string_genomes != "")
    sp_rows = sp_rows.sort_values(["evaluation", "training"], ascending=False)
    save(sp_rows, "taxon_mapping_species.tsv")
    old_nodes = sorted(RAW.glob("taxdump_*/nodes.dmp"))
    diff_rows = []
    if old_nodes:
        old = ss.Mapper(mapper.species, *ss.read_nodes(old_nodes[-1]))
        by_tax = df.groupby("taxon").agg(training=("train", "sum"), evaluation=("ev", "sum"))
        for t in uniq:
            now_c, then_c = cand[t], old.candidates(t)
            if now_c != then_c:
                r = by_tax.loc[t] if t in by_tax.index else None
                diff_rows.append({"taxon": t, "name": names.get(t, ""), "training": int(r.training) if r is not None else 0,
                                  "evaluation": int(r.evaluation) if r is not None else 0, "genomes now": ",".join(map(str, now_c)),
                                  f"genomes with {old_nodes[-1].parent.name}": ",".join(map(str, then_c))})  # fmt: skip
        save(pd.DataFrame(diff_rows), "taxon_mapping_2023.tsv")
    else:
        log.warning("no taxdump_<date>/nodes.dmp (step taxdump): the 2023 comparison is skipped")
    ev_row = summ.iloc[1]
    lines = [r"\begin{tabular}{lrr}", r"\toprule", r" & training proteins & evaluation proteins \\", r"\midrule"]
    for col in ("n", "in a kept STRING genome", "kept genome only through the mapping", "with >= 1 STRING edge",
                "with an edge only through the mapping"):  # fmt: skip
        label = "proteins" if col == "n" else tex(col).replace(">=", r"$\geq$")
        lines.append(f"{label} & {int(summ.iloc[0][col])} & {int(ev_row[col])} \\\\")
    if before and after:
        lines.append(rf"with a network in coverage.txt, before $\to$ after the mapping & & {before[0]} $\to$ {after[0]} \\")
    if old_nodes:
        dd = pd.DataFrame(diff_rows)
        nt = len(dd)
        lines.append(rf"taxa mapped differently with the taxonomy of {tex(old_nodes[-1].parent.name[8:])} ({nt}) & "
                     f"{int(dd.training.sum()) if nt else 0} & {int(dd.evaluation.sum()) if nt else 0} \\\\")  # fmt: skip
    write_tex("taxonmap", [*lines, r"\bottomrule", r"\end{tabular}"])


def overlap_bins(ov: pd.Series) -> pd.Series:
    """Three bins: no shared neighbour, and the proteins that share some split at their median (ties stay together)."""
    out = pd.Series("no neighbour in the genome", index=ov.index, dtype=object)
    out[ov == 0] = "overlap 0"
    pos = ov[ov > 0]
    if len(pos):
        med = float(pos.median())
        lo_, hi_ = pos[pos <= med], pos[pos > med]
        out[lo_.index] = f"overlap {lo_.min():.2f}-{lo_.max():.2f}"
        if len(hi_):
            out[hi_.index] = f"overlap {hi_.min():.2f}-{hi_.max():.2f}"
    return out


def step_overlap(a, ctx) -> None:
    """STRING top-k against ProtT5 top-k neighbours (cosine), both inside the protein's STRING genome, per evaluation protein."""
    from cafa5 import string_net as sn
    from cafa5 import string_species as ss
    from cafa5.data import PROCESSED

    x = np.load(PROCESSED / "x_prott5.npy", mmap_mode="r")
    mf = PROCESSED / "x_prott5_missing.npy"
    missing = np.load(mf) if mf.exists() else np.zeros(len(ctx.proteins), dtype=bool)
    tax = sn.protein_taxa().taxon.to_numpy()
    mapper = ss.load_mapper(sn.STRING_DIR, sn.VERSION)
    keymap = {int(t): (",".join(map(str, mapper.candidates(int(t)))) if mapper else str(int(t))) for t in np.unique(tax[tax > 0])}
    key = np.array([keymap.get(int(t), "") if t > 0 else "" for t in tax], dtype=object)
    ok = ~missing & (key != "")
    comb, k = ctx.comb, a.k
    is_ev = np.zeros(len(tax), dtype=bool)
    is_ev[ctx.ev_rows] = True
    out = []
    targets = ctx.ev_rows[ctx.has_net[ctx.ev_rows]]
    for g, rows_g in pd.Series(np.arange(len(tax))[ok]).groupby(key[ok]):
        if not g:
            continue
        cand = np.sort(rows_g.to_numpy())
        tg = np.intersect1d(targets, cand)
        if not len(tg) or len(cand) < 2:
            continue
        in_cand = np.zeros(len(tax), dtype=bool)
        in_cand[cand] = True
        xc = np.asarray(x[cand], dtype=np.float32)
        xc /= np.maximum(np.linalg.norm(xc, axis=1, keepdims=True), 1e-8)
        k_take = min(k, len(cand) - 1)
        for s in range(0, len(tg), 2048):
            chunk = tg[s:s + 2048]
            xe = xc[np.searchsorted(cand, chunk)]
            sims = xe @ xc.T
            sims[np.arange(len(chunk)), np.searchsorted(cand, chunk)] = -np.inf
            top = np.argpartition(-sims, k_take - 1, axis=1)[:, :k_take]
            top = np.take_along_axis(top, np.argsort(-np.take_along_axis(sims, top, axis=1), axis=1, kind="stable"), axis=1)
            for i, r in enumerate(chunk):
                lo_, hi_ = comb.indptr[r], comb.indptr[r + 1]
                nb, w = comb.indices[lo_:hi_], comb.data[lo_:hi_]
                keep = in_cand[nb] & (nb != r)
                nb, w = nb[keep], w[keep]
                ki = min(k_take, len(nb))
                if ki == 0:
                    ov = np.nan
                else:
                    s_nb = nb[np.lexsort((nb, -w))][:ki]
                    e_nb = cand[top[i, :ki]]
                    ov = len(np.intersect1d(s_nb, e_nb)) / ki
                out.append({"accession": ctx.proteins.accession.iat[r], "genome": g, "string_degree": int(hi_ - lo_), "k": ki,
                            "overlap": ov, "expected_random": ki / (len(cand) - 1) if ki else np.nan, "genome_proteins": len(cand)})  # fmt: skip
    d = pd.DataFrame(out, columns=["accession", "genome", "string_degree", "k", "overlap", "expected_random", "genome_proteins"])
    d["bin"] = overlap_bins(d.overlap)
    save(d, "neighbour_overlap.tsv")
    log.info("neighbour overlap at k=%d: mean %.3f (random %.3f) over %d proteins", k, d.overlap.mean(), d.expected_random.mean(), int(d.overlap.notna().sum()))


# ----------------------------------------------------------------------------------------------------------------- heavy: report
def f_curve(prec_sum, n_pred, rec_sum, ne) -> np.ndarray:
    """F at every threshold: cafa5stack.metrics.fmax_from_sums without the final max (same arithmetic)."""
    pr = np.divide(prec_sum, n_pred, out=np.zeros_like(prec_sum, dtype=np.float64), where=n_pred > 0)
    ne = np.asarray(ne, dtype=np.float64)
    rc = np.divide(rec_sum, ne[..., None], out=np.zeros_like(rec_sum, dtype=np.float64), where=ne[..., None] > 0)
    d = pr + rc
    return np.divide(2 * pr * rc, d, out=np.zeros_like(d), where=d > 0)


def tau_index(cn) -> int:
    """Index of the threshold at which the whole cell reaches its Fmax (the model's own threshold)."""
    f = f_curve(cn.prec.sum(axis=0, dtype=np.float64), cn.has.sum(axis=0, dtype=np.float64), cn.rec.sum(axis=0, dtype=np.float64),
                cn.valid.sum())  # fmt: skip
    return int(np.argmax(f))


def point_fixed(cn, k: int) -> float:
    """wFmax of ``cn`` restricted to threshold index ``k``."""
    s = slice(k, k + 1)
    return float(f_curve(cn.prec[:, s].sum(axis=0, dtype=np.float64), cn.has[:, s].sum(axis=0, dtype=np.float64),
                         cn.rec[:, s].sum(axis=0, dtype=np.float64), cn.valid.sum())[0])  # fmt: skip


def boot_both(cn, w: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Resampled wFmax (re-maximised, as metrics.bootstrap) and F at threshold index ``k``, from the same weighted sums."""
    ps, hs, rs, ne = w @ cn.prec, w @ cn.has, w @ cn.rec, w @ cn.valid
    f = f_curve(ps, hs, rs, ne)
    return f.max(axis=-1), f[:, k]


def make_weights(cells: dict, boot: int, seed: int, mode: str) -> dict:
    from cafa5stack import metrics

    if mode == "cell":  # exactly cafa5stack.report
        return {c: metrics.bootstrap_weights(len(cell.proteins), boot, seed) for c, cell in cells.items()}
    union = sorted(set().union(*(cell.proteins for cell in cells.values())))
    pos = {p: i for i, p in enumerate(union)}
    w = metrics.bootstrap_weights(len(union), boot, seed)
    return {c: np.ascontiguousarray(w[:, [pos[p] for p in cell.proteins]]) for c, cell in cells.items()}


def prediction_dirs() -> dict[str, Path]:
    """cafa5stack.report's models, the nested K5 folders it misses (gnn/gnn_att) and the released baselines scored by the harness."""
    from cafa5stack import report

    files = report.prediction_files(R5, R5X, RS)
    for d in sorted(R5X.glob("*/*/")) if R5X.exists() else []:
        if (d / "predictions.tsv").exists():
            files.setdefault(f"k5_{d.name}", d)
    for b in ("blast_CAFA5", "prott5_cosine_3", "all_evidence", "naive_ours"):
        d = R5 / "repro" / b
        if (d / "predictions.tsv").exists():
            files[f"rel_{b}"] = d
    # the zero-shot link predictor (cafa5stack.extensions.zero_shot --final)
    zs = ROOT / "reports" / "cafa5stack_ext" / f"zero_shot_{os.environ.get('ZS_RUN_ID', 'v2')}"
    if (zs / "predictions.tsv").exists():
        files["zero_shot"] = zs
    for v in ("base", "gate", "replace"):  # adaptive retrieval: only the variants retrieval.py score has scored (cells.tsv)
        d = ROOT / "reports" / "cafa5stack_ext" / f"ret_{v}"
        if (d / "cells.tsv").exists():
            files[f"ret_{v}"] = d
    # extended stacker, its mean with the stacker, cross-aspect variants, combination (once scored)
    for m in ("ext_plus", "extension_fused", "xasp_base", "xasp_xpred", "xasp_xknown", "fused_pyboost",
              "zs_hybrid_ext_plus_v3"):
        d = ROOT / "reports" / "cafa5stack_ext" / m
        if (d / "predictions.tsv").exists() and (d / "cells.tsv").exists():
            files[m] = d
    return files


def score_model(model: str, d: Path, cells: dict, weights: dict, groups: dict) -> dict:
    """Per cell: point, interval samples, agreement with the evaluator; per group label: re-maximised and at the model's threshold."""
    from cafa5stack import metrics, report

    cn_all = report.model_counts(d / "predictions.tsv", cells)
    res = {"cells": {}, "groups": {}}
    for c in ALL_CELLS:
        cn, w = cn_all[c], weights[c]
        point = metrics.wfmax(cn)
        k = tau_index(cn)
        ev = report.evaluator_value(d, *c)
        res["cells"][c] = {"point": point, "boot": metrics.bootstrap(cn, w), "tau": float(metrics.TAU[k]), "evaluator": ev,
                           "agrees": bool(np.isnan(ev) or abs(ev - point) <= TOL), "n": len(cn.proteins)}  # fmt: skip
        for g, lab_of in groups.items():
            labels = np.array([lab_of.get(p, "not grouped") for p in cn.proteins], dtype=object)
            for lab in sorted(set(labels)):
                keep = labels == lab
                n = int(keep.sum())
                entry = {"n": n, "point": np.nan, "boot": None, "point_fixed": np.nan, "boot_fixed": None}
                if n > MIN_GROUP:
                    sub, wk = report.subset(cn, keep), np.ascontiguousarray(w[:, keep])
                    b_max, b_fix = boot_both(sub, wk, k)
                    entry.update(point=metrics.wfmax(sub), boot=b_max, point_fixed=point_fixed(sub, k), boot_fixed=b_fix)
                res["groups"].setdefault((g, lab), {})[c] = entry
    return res


def interval(x: np.ndarray | None) -> tuple[float, float]:
    if x is None or not np.all(np.isfinite(x)):
        return np.nan, np.nan
    return float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))


def series(res: dict, key, fixed: bool = False) -> dict:
    """{cell or 'ranking': (point, samples, n)} for all proteins (key None) or a group."""
    out = {}
    for c in ALL_CELLS:
        if key is None:
            e = res["cells"][c]
            out[c] = (e["point"], e["boot"], e["n"])
        else:
            e = res["groups"].get(key, {}).get(c)
            if e is None:
                out[c] = (np.nan, None, 0)
            else:
                out[c] = (e["point_fixed" if fixed else "point"], e["boot_fixed" if fixed else "boot"], e["n"])
    pts = [out[c][0] for c in RANK_CELLS]
    bs = [out[c][1] for c in RANK_CELLS]
    if all(np.isfinite(pts)) and all(b is not None for b in bs):
        out["ranking"] = (float(np.mean(pts)), np.mean(bs, axis=0), int(np.mean([out[c][2] for c in RANK_CELLS])))
    else:
        out["ranking"] = (np.nan, None, int(np.mean([out[c][2] for c in RANK_CELLS])))
    return out


def cell_name(c) -> str:
    return c if isinstance(c, str) else f"{c[0]} {c[1]}"


def groups_digest(groups: dict) -> str:
    h = hashlib.md5()
    for g in sorted(groups):
        for p, lab in sorted(groups[g].items()):
            h.update(f"{g}\t{p}\t{lab}\n".encode())
    return h.hexdigest()


def step_report(a, ctx) -> dict:
    from cafa5 import EVAL
    from cafa5stack import report

    cells = report.load_cells(EVAL, EVAL / "go-basic.obo")
    files = prediction_dirs()
    with open(R5 / "final_runs.log", "a") as f:  # the ground truth was just read: one line, as every scoring does
        f.write(f"{dt.datetime.now().isoformat(timespec='seconds')}\tpaper_data\tboot={a.boot} resample={a.resample} "
                f"models={len(files)} (rescoring of frozen prediction files, no new configuration)\n")  # fmt: skip
    weights = make_weights(cells, a.boot, a.seed, a.resample)
    groups = {}
    if getattr(ctx, "has_net", None) is not None:
        hn = {p: ("with network" if ctx.has_net[ctx.row[p]] else "without network") for p in ctx.ev}
        groups["network"] = hn
        ovf = OUT / "neighbour_overlap.tsv"
        if ovf.exists():
            ov = pd.read_csv(ovf, sep="\t")
            lab = dict(zip(ov.accession, ov["bin"], strict=True))
            groups["overlap"] = {p: (lab.get(p, "no overlap value") if v == "with network" else "no network") for p, v in hn.items()}
    meta_base = {"version": CACHE_VERSION, "boot": a.boot, "seed": a.seed, "resample": a.resample, "groups": groups_digest(groups),
                 "cells": hashlib.md5("|".join(",".join(cells[c].proteins) for c in ALL_CELLS).encode()).hexdigest()}  # fmt: skip
    CACHE.mkdir(parents=True, exist_ok=True)
    results = {}
    for m, d in files.items():
        p = d / "predictions.tsv"
        ev_cells = d / "cells.tsv"
        meta = {**meta_base, "pred": [p.stat().st_size, int(p.stat().st_mtime)],
                "evaluator": int(ev_cells.stat().st_mtime) if ev_cells.exists() else 0}  # fmt: skip
        digest = hashlib.md5(json.dumps(meta, sort_keys=True).encode()).hexdigest()
        cf = CACHE / f"{m}.pkl"
        if cf.exists():
            with open(cf, "rb") as fh:
                old_digest, res = pickle.load(fh)
            if old_digest == digest and not (a.models and m in a.models and a.rescore):
                results[m] = res
                log.info("%s: cached", m)
                continue
        if a.models and m not in a.models:
            log.info("%s: not in --models and not cached, skipped", m)
            continue
        log.info("scoring %s", m)
        res = score_model(m, d, cells, weights, groups)
        with open(cf, "wb") as fh:
            pickle.dump((digest, res), fh)
        results[m] = res
    write_report_tables(results, groups)
    return results


def write_report_tables(results: dict, groups: dict) -> None:
    from cafa5stack import report

    cell_rows, rank_rows, net_rows, group_rows, pair_rows = [], [], [], [], []
    for m, res in results.items():
        s = series(res, None)
        for c in ALL_CELLS:
            e = res["cells"][c]
            lo, hi = interval(e["boot"]) if e["agrees"] else (np.nan, np.nan)
            cell_rows.append({"model": m, "setting": c[0], "aspect": c[1], "wFmax": e["point"], "lo": lo, "hi": hi,
                              "evaluator": e["evaluator"], "agrees": e["agrees"], "threshold": e["tau"], "n": e["n"]})  # fmt: skip
        lo, hi = interval(s["ranking"][1])
        rank_rows.append({"model": m, "ranking": s["ranking"][0], "lo": lo, "hi": hi})
        for key in res["groups"]:
            remax, fixed = series(res, key), series(res, key, fixed=True)
            for c in [*ALL_CELLS, "ranking"]:
                (pv, pb, n), (fv, fb, _) = remax[c], fixed[c]
                lo, hi = interval(pb)
                flo, fhi = interval(fb)
                group_rows.append({"model": m, "grouping": key[0], "label": key[1], "cell": cell_name(c), "n": n, "wFmax": pv,
                                   "lo": lo, "hi": hi, "wFmax_own_threshold": fv, "lo_own_threshold": flo, "hi_own_threshold": fhi})  # fmt: skip
            if key[0] == "network":
                net_rows.append({"model": m, "proteins": key[1], "ranking": remax["ranking"][0], "n": remax["ranking"][2]})
    for a_, b_, what in CONTRASTS:
        if a_ not in results or b_ not in results:
            continue
        ra, rb = results[a_], results[b_]
        keys = [None, *sorted(set(ra["groups"]) & set(rb["groups"]))]
        for key in keys:
            sa, sb = series(ra, key), series(rb, key)
            fa, fb = (series(ra, key, True), series(rb, key, True)) if key else (sa, sb)
            for c in [*ALL_CELLS, "ranking"]:
                (pa, ba, n), (pb, bb, _) = sa[c], sb[c]
                if not (np.isfinite(pa) and np.isfinite(pb)) or ba is None or bb is None:
                    continue
                dlt = ba - bb
                lo, hi = interval(dlt)
                (qa, qba, _), (qb, qbb, _) = fa[c], fb[c]
                flo, fhi = interval(qba - qbb) if qba is not None and qbb is not None else (np.nan, np.nan)
                pair_rows.append({"a": a_, "b": b_, "contrast": what, "group": "all proteins" if key is None else f"{key[0]}: {key[1]}",
                                  "cell": cell_name(c), "n": n, "diff": pa - pb, "lo": lo, "hi": hi, "p_not_better": float((dlt <= 0).mean()),
                                  "diff_own_threshold": qa - qb, "lo_own_threshold": flo, "hi_own_threshold": fhi})  # fmt: skip
    cells_df, rank_df = pd.DataFrame(cell_rows), pd.DataFrame(rank_rows)
    pairs_df, net_df = pd.DataFrame(pair_rows), pd.DataFrame(net_rows, columns=["model", "proteins", "ranking", "n"])
    save(pairs_df, "paired_all.tsv")
    save(pd.DataFrame(group_rows), "groups.tsv")
    # the four files cafa5stack.report writes, in its columns (make_thesis_tables reads them)
    cells_df[["model", "setting", "aspect", "wFmax", "lo", "hi", "evaluator", "agrees"]].to_csv(R5 / "report_cells.tsv", sep="\t", index=False)
    rank_df.to_csv(R5 / "report_ranking.tsv", sep="\t", index=False)
    net_df.to_csv(R5 / "report_network.tsv", sep="\t", index=False)
    safe = ~pairs_df.a.str.match(r"(k5|rel)_") & ~pairs_df.b.str.match(r"(k5|rel)_") if len(pairs_df) else pd.Series(dtype=bool)
    compat = pairs_df[safe & (pairs_df.group == "all proteins") & (pairs_df.cell == "ranking")] if len(pairs_df) else pairs_df
    compat = compat[["a", "b", "diff", "lo", "hi", "p_not_better"]] if len(compat) else pd.DataFrame(columns=["a", "b", "diff", "lo", "hi", "p_not_better"])
    compat.to_csv(R5 / "report_paired.tsv", sep="\t", index=False)
    report.write_report(cells_df, rank_df, compat, net_df, R5 / "REPORT.md")
    log.info("wrote reports/cafa5/report_{cells,ranking,paired,network}.tsv and REPORT.md (%d models)", len(results))


# ----------------------------------------------------------------------------------------------------------------- tables, summary
def step_tables(a) -> None:
    mt = ROOT / "paper_cafa5" / "make_thesis_tables.py"
    if mt.exists():
        runpy.run_path(str(mt), run_name="__main__")
    pf = OUT / "paired_all.tsv"
    if not pf.exists():
        return
    p = pd.read_csv(pf, sep="\t")
    cols = [*[f"{s} {x}" for s, x in RANK_CELLS], "ranking"]
    head = [r"\begin{tabular}{l" + "c" * len(cols) + "}", r"\toprule", r" & \multicolumn{3}{c}{NK} & \multicolumn{3}{c}{LK} & \\",
            r"$A - B$ & BPO & MFO & CCO & BPO & MFO & CCO & score \\", r"\midrule"]  # fmt: skip

    def row(sel, label, fixed=False):
        v, lo, hi = ("diff_own_threshold", "lo_own_threshold", "hi_own_threshold") if fixed else ("diff", "lo", "hi")
        vals, ints = [], []
        for c in cols:
            x = sel[sel.cell == c]
            ok = len(x) and np.isfinite(x[v].iloc[0])
            vals.append(f"{x[v].iloc[0]:+.3f}" if ok else "--")
            ints.append(f"{{\\scriptsize [{x[lo].iloc[0]:.3f}, {x[hi].iloc[0]:.3f}]}}" if ok and np.isfinite(x[lo].iloc[0]) else "")
        return f"{label} & " + " & ".join(vals) + r" \\" + "\n & " + " & ".join(ints) + r" \\[2pt]"

    allp = p[p.group == "all proteins"]
    lines = list(head)
    for a_, b_, _ in CONTRASTS:
        sel = allp[(allp.a == a_) & (allp.b == b_)]
        if len(sel):
            lines.append(row(sel, f"{tex(short(a_))} $-$ {tex(short(b_))}"))
    write_tex("paired_ontology", [*lines, r"\bottomrule", r"\end{tabular}"])
    lines = ["% differences at each model's own threshold on the whole cell (the thresholds of the main table)", *head]
    for a_, b_ in NETWORK_CONTRASTS:
        for lab in ("with network", "without network"):
            sel = p[(p.a == a_) & (p.b == b_) & (p.group == f"network: {lab}")]
            if len(sel):
                n = int(sel[sel.cell == "ranking"].n.iloc[0]) if (sel.cell == "ranking").any() else 0
                lines.append(row(sel, f"{tex(short(a_))} $-$ {tex(short(b_))}, {lab} ($n \\approx {n}$)", fixed=True))
    write_tex("network_ontology", [*lines, r"\bottomrule", r"\end{tabular}"])
    ov = p[p.group.str.startswith("overlap: ") & (p.cell == "ranking")]
    if len(ov):
        lines = ["% ranking-score differences at each model's own threshold; bins = terciles of the STRING / ProtT5 neighbour overlap",
                 r"\begin{tabular}{lrcc}", r"\toprule", r"Evaluation proteins & $n$ & GNN $-$ MLP & fusion + GNN $-$ fusion \\", r"\midrule"]  # fmt: skip
        for g in sorted(ov.group.unique()):
            x1 = ov[(ov.group == g) & (ov.a == "gnn") & (ov.b == "mlp")]
            x2 = ov[(ov.group == g) & (ov.a == "fuse_gnn") & (ov.b == "fuse_seq")]
            n = int(x1.n.iloc[0]) if len(x1) else (int(x2.n.iloc[0]) if len(x2) else 0)
            f = lambda x: ci(x.diff_own_threshold.iloc[0], x.lo_own_threshold.iloc[0], x.hi_own_threshold.iloc[0]) if len(x) else "--"  # noqa: E731
            lines.append(f"{tex(g[len('overlap: '):])} & {n} & {f(x1)} & {f(x2)} \\\\")
        write_tex("overlap", [*lines, r"\bottomrule", r"\end{tabular}"])


def write_summary(a) -> None:
    """SUMMARY.md: the numbers the outline asks for, from whatever tables exist."""
    L = ["# Paper data: what the outline asks for", "", f"Written by `paper_cafa5/paper_data.py` on {dt.datetime.now():%Y-%m-%d %H:%M}. "
         "Intervals: 95% bootstrap over evaluation proteins, paired between models; the threshold is re-maximised in every resample.", ""]  # fmt: skip
    pf = OUT / "paired_all.tsv"
    if pf.exists():
        p = pd.read_csv(pf, sep="\t")
        allp = p[p.group == "all proteins"]
        L += ["## Contrasts, ranking score (all proteins)", "", "| A - B | what it measures | diff [95% CI] | P(A not better) |", "|---|---|---|---|"]
        for a_, b_, what in CONTRASTS:
            x = allp[(allp.a == a_) & (allp.b == b_) & (allp.cell == "ranking")]
            if len(x):
                L.append(f"| {name_of(a_)} - {name_of(b_)} | {what} | {ci(x['diff'].iloc[0], x.lo.iloc[0], x.hi.iloc[0], 4)} | {x.p_not_better.iloc[0]:.3f} |")
        L += ["", "## GNN - MLP per cell (for which ontology)", "", "| cell | diff [95% CI] |", "|---|---|"]
        for c in [*[f"{s} {x}" for s, x in ALL_CELLS], "ranking"]:
            x = allp[(allp.a == "gnn") & (allp.b == "mlp") & (allp.cell == c)]
            if len(x):
                L.append(f"| {c} | {ci(x['diff'].iloc[0], x.lo.iloc[0], x.hi.iloc[0], 4)} |")
        L += ["", "## Network split (ranking score, each model's own threshold)", "",
              "Control: on proteins without a STRING network the GNN cannot pass messages, so GNN - MLP there comes from training, not the graph.", "",
              "| A - B | proteins | n | diff [95% CI] |", "|---|---|---|---|"]  # fmt: skip
        for a_, b_ in NETWORK_CONTRASTS:
            for lab in ("with network", "without network"):
                x = p[(p.a == a_) & (p.b == b_) & (p.group == f"network: {lab}") & (p.cell == "ranking")]
                if len(x):
                    L.append(f"| {name_of(a_)} - {name_of(b_)} | {lab} | {int(x.n.iloc[0])} | "
                             f"{ci(x.diff_own_threshold.iloc[0], x.lo_own_threshold.iloc[0], x.hi_own_threshold.iloc[0], 4)} |")  # fmt: skip
        ov = p[p.group.str.startswith("overlap: ") & (p.cell == "ranking") & (p.a == "gnn") & (p.b == "mlp")]
        if len(ov):
            L += ["", "## GNN - MLP by STRING / ProtT5 neighbour overlap (ranking score, own threshold)", "", "| bin | n | diff [95% CI] |", "|---|---|---|"]
            for _, x in ov.iterrows():
                L.append(f"| {x['group'][9:]} | {int(x['n'])} | {ci(x['diff_own_threshold'], x['lo_own_threshold'], x['hi_own_threshold'], 4)} |")
    cf = R5 / "report_cells.tsv"
    if cf.exists():
        c = pd.read_csv(cf, sep="\t")
        bad = c[~c.agrees.astype(bool)]
        L += ["", f"## Agreement with the evaluator: {len(c) - len(bad)} of {len(c)} cells within {TOL}", ""]
        L += [f"- {r.model} {r.setting} {r.aspect}: {r.wFmax:.4f} here, {r.evaluator:.4f} evaluator (no interval)" for r in bad.itertuples()]
    ov_f = OUT / "neighbour_overlap.tsv"
    if ov_f.exists():
        o = pd.read_csv(ov_f, sep="\t")
        L += ["", f"## Neighbour overlap (k = {a.k})", "", f"Mean overlap {o.overlap.mean():.3f} against {o.expected_random.mean():.3f} expected at random, "
              f"over {int(o.overlap.notna().sum())} evaluation proteins with a STRING network.", ""]  # fmt: skip
    ts = OUT / "taxon_mapping_summary.tsv"
    if ts.exists():
        L += ["", "## Taxon mapping", "", pd.read_csv(ts, sep="\t").to_markdown(index=False) if _has_tabulate() else pd.read_csv(ts, sep="\t").to_string(index=False)]
        t23 = OUT / "taxon_mapping_2023.tsv"
        try:
            d = pd.read_csv(t23, sep="\t") if t23.exists() else None
        except pd.errors.EmptyDataError:
            d = pd.DataFrame(columns=["training", "evaluation"])
        if d is not None:
            L += ["", f"Taxa that map to other STRING genomes with the 2023 taxonomy: {len(d)} "
                  f"({int(d.training.sum()) if len(d) else 0} training, {int(d.evaluation.sum()) if len(d) else 0} evaluation proteins)."]  # fmt: skip
    lf = OUT / "ground_truth_looks.tsv"
    if lf.exists():
        lk = pd.read_csv(lf, sep="\t")
        many = lk[lk.looks > 1]
        L += ["", "## Looks at the final ground truth", "", f"{int(lk.looks.sum())} logged looks for {len(lk)} models. "
              "Models looked at more than once (explain each in Methods 3.1):", ""]  # fmt: skip
        L += [f"- {r.model} ({r.log}): {r.looks} looks, {r.distinct_settings} distinct settings: {r.settings}" for r in many.itertuples()]
    bf = OUT / "bib_status.tsv"
    if bf.exists():
        b = pd.read_csv(bf, sep="\t").fillna("")
        L += ["", "## Bibliography (paper_cafa5/fetched.bib)", ""] + [f"- {r.key}: {r.status} {r.title}".rstrip() for r in b.itertuples()]
    L += ["", "## Methods sentences these numbers rest on", "",
          f"- Resampling: {'one multiplicity per evaluation protein, shared by every cell it is in' if a.resample == 'joint' else 'each cell resampled on its own'}; "
          f"{a.boot} resamples, seed {a.seed}, identical for all models (paired differences).",
          "- Threshold: Fmax is re-maximised over the 999 thresholds in every resample. The network and overlap splits are also reported at each "
          "model's own threshold on the whole cell (columns *_own_threshold), which is what 'the same thresholds as the main table' means.",
          "- Not covered: seed spread (per-seed predictions are not saved; GNN and K5 rows average 3 seeds) and the STRING channel ablation of the GNN "
          "(a new training run and a new look).", ""]  # fmt: skip
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "SUMMARY.md").write_text("\n".join(L) + "\n")
    log.info("wrote %s", (OUT / "SUMMARY.md").relative_to(ROOT))


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401

        return True
    except ImportError:
        return False


# ----------------------------------------------------------------------------------------------------------------- orchestration
def run_heavy(a, steps: list[str]) -> None:
    ctx = build_ctx(a) if any(s in steps for s in ("taxon", "overlap", "report")) else None
    if "taxon" in steps:
        step_taxon(a, ctx)
    if "overlap" in steps:
        step_overlap(a, ctx)
    if "report" in steps:
        step_report(a, ctx)
    if "tables" in steps:
        step_tables(a)
    write_summary(a)


def slurm_settings() -> dict[str, str]:
    cmd = f'. "{ROOT}/scripts/slurm/config.sh" >/dev/null 2>&1; printf "%s\\n%s\\n%s\\n" "${{ACCOUNT:-}}" "${{QOS:-}}" "${{PARTITION_CPU:-}}"'
    out = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, cwd=ROOT).stdout.split("\n")
    return dict(zip(("account", "qos", "partition"), [*out, "", "", ""][:3], strict=True))


def sbatch(a, args: list[str], name: str, dependency: str | None = None) -> str:
    s = slurm_settings()
    LOGS.mkdir(parents=True, exist_ok=True)
    cmd = ["sbatch", "--parsable", "--job-name", name, "--nodes", "1", "--ntasks", "1", "--cpus-per-task", str(a.cpus), "--mem", a.mem,
           "--time", a.time, "--output", str(LOGS / f"{name}_%j.out"), "--export", f"ALL,ROOT={ROOT}"]  # fmt: skip
    for k, flag in (("account", "--account"), ("qos", "--qos"), ("partition", "--partition")):
        if s[k]:
            cmd += [flag, s[k]]
    if dependency:
        cmd += ["--dependency", f"afterok:{dependency}", "--kill-on-invalid-dep=yes"]
    cmd += args
    if a.dry_run:
        print("would submit:", shlex.join(cmd))
        return "DRY"
    jid = subprocess.run(cmd, check=True, capture_output=True, text=True, cwd=ROOT).stdout.strip().split(";")[0]
    print(f"submitted {name}: job {jid} (log {LOGS / f'{name}_{jid}.out'})")
    return jid


def heavy_args(a, steps: list[str]) -> list[str]:
    args = ["--run", "heavy", "--only", ",".join(steps), "--boot", str(a.boot), "--seed", str(a.seed), "--resample", a.resample, "--k", str(a.k)]
    if a.models:
        args += ["--models", *a.models]
    if a.rescore:
        args += ["--rescore"]
    return args


def submit_heavy(a, steps: list[str], dependency: str | None = None) -> str:
    LOGS.mkdir(parents=True, exist_ok=True)
    job = LOGS / f"paper_data_job_{dt.datetime.now():%Y%m%d_%H%M%S}.sh"
    job.write_text("#!/bin/bash\nset -euo pipefail\n" f'. "{ROOT}/scripts/slurm/env.sh"\n'
                   f'exec "${{GOBP_PY:-python}}" "{ROOT}/paper_cafa5/paper_data.py" {shlex.join(heavy_args(a, steps))}\n')  # fmt: skip
    return sbatch(a, [str(job)], "gobp-paper_data", dependency)


def submit_stack(a) -> None:
    marker = OUT / "stack_submitted.txt"
    if (RS / "use_stack.tsv").exists():
        print("stacker: already fitted (reports/cafa5stack/use_stack.tsv); next: --stack-final")
        return
    if marker.exists() and not a.resubmit_stack:
        print(f"stacker: submitted before ({marker.read_text().strip()}); --resubmit-stack to submit again")
        return
    cmd = ["bash", str(ROOT / "scripts" / "slurm" / "submit_cafa5stack.sh"), *(["--dry-run"] if a.dry_run else [])]
    print("stacker:", shlex.join(cmd), "(folds, out-of-fold jobs, targets, fit; reads no ground truth)")
    subprocess.run(cmd, check=True, cwd=ROOT)
    if not a.dry_run:
        OUT.mkdir(parents=True, exist_ok=True)
        marker.write_text(f"{dt.datetime.now().isoformat(timespec='seconds')}\n")


def stack_final(a, steps: list[str]) -> None:
    if not (RS / "use_stack.tsv").exists():
        raise SystemExit("reports/cafa5stack/use_stack.tsv does not exist: the stacker's fit has not finished (or not run)")
    print("Read reports/cafa5stack/internal.tsv, internal_paired.tsv and use_stack.tsv before this look; it is the stacker's only one.")
    res = SimpleNamespace(**{**vars(a), "mem": "160G", "time": "06:00:00"})
    jid = sbatch(res, [str(ROOT / "scripts" / "slurm" / "stage_cafa5stack.sbatch"), "cafa5stack_score"], "gobp-cafa5stack_score")
    submit_heavy(a, steps, None if jid == "DRY" else jid)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", help=f"comma-separated steps of {LIGHT + HEAVY} (default: all)")
    ap.add_argument("--local", action="store_true", help="run the heavy steps in this process instead of a Slurm job")
    ap.add_argument("--no-heavy", action="store_true", help="light steps only")
    ap.add_argument("--no-stack", action="store_true", help="do not submit the stacker pipeline")
    ap.add_argument("--resubmit-stack", action="store_true", help="submit the stacker even if this script submitted it before")
    ap.add_argument("--stack-final", action="store_true", help="the stacker's single look (needs use_stack.tsv), then the heavy job")
    ap.add_argument("--dry-run", action="store_true", help="print the submissions, submit nothing")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resample", choices=["joint", "cell"], default="joint")
    ap.add_argument("--k", type=int, default=10, help="neighbours per protein for the overlap step")
    ap.add_argument("--models", nargs="+", help="score only these models (others come from the cache)")
    ap.add_argument("--rescore", action="store_true", help="with --models: score them again even if cached")
    ap.add_argument("--cpus", type=int, default=16)
    ap.add_argument("--mem", default="160G")
    ap.add_argument("--time", default="24:00:00")
    ap.add_argument("--run", choices=["heavy"], help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    steps = [s.strip() for s in a.only.split(",")] if a.only else [*LIGHT, *HEAVY]
    unknown = set(steps) - set(LIGHT + HEAVY)
    if unknown:
        ap.error(f"unknown steps {sorted(unknown)}")
    light = [s for s in LIGHT if s in steps]
    heavy = [s for s in HEAVY if s in steps]
    if a.run == "heavy":
        run_heavy(a, heavy)
        return 0
    for s in light:
        log.info("step %s", s)
        try:
            globals()[f"step_{s}"](a)
        except Exception as ex:  # noqa: BLE001 - a failed light step (no internet) must not stop the rest
            log.error("step %s failed: %s", s, ex)
    write_summary(a)
    if a.stack_final:
        stack_final(a, heavy or list(HEAVY))
        return 0
    if heavy and not a.no_heavy:
        if a.local:
            run_heavy(a, heavy)
        else:
            if not a.no_stack and a.only is None:
                try:
                    submit_stack(a)
                except (subprocess.CalledProcessError, OSError) as ex:  # the report job does not depend on the stacker
                    log.error("stacker submission failed (%s); the heavy job is submitted anyway", ex)
            submit_heavy(a, heavy)
            print("When the job has finished: git add reports/cafa5/paper_data reports/cafa5/report_*.tsv reports/cafa5/REPORT.md "
                  "paper_cafa5/tables paper_cafa5/fetched.bib, push, pull on the laptop, make thesis-cafa5.")  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
