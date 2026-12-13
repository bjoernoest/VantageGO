"""K8: train and score the heterogeneous GNN on CAFA5 (one variant per call), or tabulate the scored variants.

    python -m cafa5het.run --stats-only                         # CPU, minutes: build every edge set, print the coverage, no model
    python -m cafa5het.run --smoke [--device cuda]              # GPU, minutes: ~5000 proteins of one species, 2 epochs, nothing scored
    python -m cafa5het.run --name het_full [--seeds 3]          # full run: scored once, fused, a line in reports/cafa5het/final_runs.log
    python -m cafa5het.run --report                             # reports/cafa5het/RESULTS.md from the cells of every run

Variants (flags remove one part, so each run is the full model minus that part):

    het_full     STRING + shared partners + GO terms + experimental annotation edges + non-experimental (GOA 216) + InterPro
    het_noev     without the non-experimental annotation edges   (what GOA's IEA / ISS / IBA add)
    het_noexp    without the experimental annotation edges       (what message passing over known labels adds)
    het_noipr    without InterPro
    het_base     none of the three: proteins + GO terms only    (the bridge to cafa5.gnn)
    het_knn      het_full + ProtT5 nearest neighbours as a fourth protein relation
    het_channels        het_full with STRING split into its evidence channels, one relation each (cafa5het.channels)
    het_channels_clean  the same without the curated-database and text-mining channels (knowledge vs measurement)
    het_channels_topk   channels from score 150, each protein's 50 strongest pairs per channel, one learned weight per score bin
                        (< 400, 400-699, >= 700) and channel: the threshold is learned instead of fixed
    het_channels_att    het_channels_topk + per-protein attention over the protein relations: each protein weighs its channels
    het_homology        het_full + sequence similarity (each protein's 20 best MMseqs2 hits) + orthologs (reciprocal best hits
                        between species) as two more protein relations (cafa5het.homology; the search runs first)
    het_all             everything: STRING channels with learned bins and attention, homology, orthologs

Per aspect (``--aspect``, then ``--merge``): one model per aspect, so message passing, channel weights, score-bin weights and attention
are learned for that aspect alone (the other aspects' annotations stay in the graph as input). ``submit_cafa5het.sh --per-aspect``
runs every variant that way next to the joint run (``<variant>_split``).

Every full run writes ``reports/cafa5het/<name>/{predictions.tsv, cells.tsv, run.json}`` and, with ``--fuse`` (default),
the mean fusions ``fuse_het`` (MLP + BLAST + ProtT5 kNN + this model; compare ``fuse_gnn``) and ``fuse_all_het`` (+ the
released all_evidence baseline; compare ``fuse_all_gnn``), each scored once.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from cafa5het import ASPECTS, REPORTS
from cafa5het.edges import EV_GROUPS, aspect_index, column_filter, edge_arrays, evidence_edges, experimental_edges

log = logging.getLogger(__name__)
VARIANT_FLAGS = {  # name -> the flags of submit_cafa5het.sh (kept here so the report can label the rows)
    "het_full": "",
    "het_noev": "--no-ev",
    "het_noexp": "--no-exp",
    "het_noipr": "--no-interpro",
    "het_base": "--no-ev --no-exp --no-interpro",
    "het_knn": "--knn 10",
    "het_channels": "--string-channels all",
    "het_channels_clean": "--string-channels experiments,coexpression,context",
    "het_channels_topk": "--string-channels all --channel-min-score 150 --channel-top-k 50 --channel-bins 0.4,0.7",
    "het_channels_att": "--string-channels all --channel-min-score 150 --channel-top-k 50 --channel-bins 0.4,0.7 --rel-attention",
    "het_homology": "--homology 20 --orthologs",
    "het_all": "--string-channels all --channel-min-score 150 --channel-top-k 50 --channel-bins 0.4,0.7 --rel-attention "
               "--homology 20 --orthologs",
}
NEEDS_HOMOLOGY = ("het_homology", "het_all")  # variants that read data_cafa5het/homology_hits.npz
REFERENCES = {  # frozen CAFA5 rows the variants are compared with (reports/cafa5/...)
    "GNN on STRING (cafa5.gnn)": ("gnn", "gnn_string"),
    "GNN with GO nodes (cafa5.gnn_go)": ("gnn", "gnn_go"),
    "fuse_gnn": ("fusion", "fuse_gnn"),
    "fuse_all_gnn": ("fusion", "fuse_all_gnn"),
}


def parse(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true", help="~5000 proteins of one species, 2 epochs, nothing scored")
    ap.add_argument("--stats-only", action="store_true", help="build the edge sets, write edge_stats.json, train nothing (CPU)")
    ap.add_argument("--report", action="store_true", help="tabulate the scored runs into reports/cafa5het/RESULTS.md")
    ap.add_argument("--name", default="het_full")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--min-count", type=int, default=5, help="output terms: >= this many training proteins (as cafa5.gnn)")
    ap.add_argument("--min-proteins", type=int, default=200, help="STRING genomes with >= this many proteins (as cafa5.gnn)")
    ap.add_argument("--no-exp", action="store_true", help="no experimental annotation edges")
    ap.add_argument("--no-ev", action="store_true", help="no non-experimental annotation edges (GOA 216)")
    ap.add_argument("--no-interpro", action="store_true", help="no InterPro nodes")
    ap.add_argument("--ev-groups", default=",".join(EV_GROUPS), help="evidence groups, one relation each")
    ap.add_argument("--string-channels", default="", help="'all' or a comma list of cafa5het.channels groups: one relation each")
    ap.add_argument("--channel-min-score", type=int, default=400,
                    help="per-channel score threshold (x 1000), as the combined graph; with --channel-top-k: the floor")
    ap.add_argument("--channel-top-k", type=int, default=0, help="k > 0: each protein keeps its k strongest pairs per channel")
    ap.add_argument("--channel-bins", default="", help="score cuts, e.g. 0.4,0.7: one learned weight per bin and channel")
    ap.add_argument("--rel-attention", action="store_true", help="per-protein attention over the protein relations (channels)")
    ap.add_argument("--homology", type=int, default=0, help="k > 0: each protein's k best MMseqs2 hits as a protein relation")
    ap.add_argument("--orthologs", action="store_true", help="reciprocal best MMseqs2 hits between species as a protein relation")
    ap.add_argument("--knn", type=int, default=0, help="k > 0: ProtT5 nearest annotated proteins as an extra protein relation")
    ap.add_argument("--no-go-dot", action="store_true", help="output layer without the protein . GO-state term")
    ap.add_argument("--p-nk", type=float, default=0.5, help="share of loss proteins that lose all own aspects (no-knowledge view)")
    ap.add_argument("--ev-drop", type=float, default=0.3, help="chance a hidden aspect also loses its non-experimental edges")
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--dt", type=int, default=256)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--go-layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--rel-dropout", type=float, default=0.25)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max-epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--no-checkpoint", action="store_true", help="keep every layer's activations (faster, needs more GPU memory)")
    ap.add_argument("--no-fuse", action="store_true", help="score the model only, not the fusions")
    ap.add_argument("--aspect", choices=list(ASPECTS), default=None,
                    help="train for one aspect only (own message passing, channel weights, attention); writes predictions, scores nothing")
    ap.add_argument("--merge", default="", help="comma list of per-aspect runs (one per aspect): one prediction file, scored and fused")
    return ap.parse_args(argv)


# ------------------------------------------------------------------------------------------ inputs


def load_inputs(a) -> tuple[dict, dict]:
    """Everything ``model.fit`` needs (numpy / scipy), plus the bookkeeping of the run (names, edge statistics)."""
    from cafa5 import EVAL
    from cafa5.data import PROCESSED
    from cafa5.gnn import neighbour_shares
    from cafa5.gnn_go import go_structure
    from cafa5.mlp import taxon_ids
    from cafa5.naive import eval_proteins
    from cafa5.net import profile_graph, shrink_normalise
    from cafa5.ontology import GoGraph
    from cafa5.string_net import build_graphs, choose_taxa, protein_taxa

    t0 = time.time()
    proteins = pd.read_parquet(PROCESSED / "proteins.parquet")
    have_x = (PROCESSED / "x_prott5.npy").exists() and (PROCESSED / "x_prott5_missing.npy").exists()
    if have_x:
        if np.load(PROCESSED / "x_prott5_missing.npy").any() and not a.smoke:
            raise SystemExit("some proteins still have no embedding: finish cafa5_embed first")
        x_all = np.load(PROCESSED / "x_prott5.npy", mmap_mode="r")
    elif a.smoke or a.stats_only:
        log.warning("no ProtT5 embeddings: random features stand in (smoke / statistics only)")
        x_all = np.random.default_rng(0).standard_normal((len(proteins), 1024)).astype(np.float16)
    else:
        raise SystemExit("x_prott5.npy not found: run cafa5_embed first")
    accs = proteins.accession.tolist()
    ptax = protein_taxa()
    taxa_list, _ = choose_taxa(ptax, a.min_proteins)
    train = proteins.is_train.to_numpy()
    row_of = {acc: i for i, acc in enumerate(accs)}
    eval_rows = np.array([row_of[p] for p in eval_proteins() if p in row_of], dtype=np.int64)
    keep = None
    if a.smoke:
        top = int(ptax[ptax.taxon > 0].taxon.value_counts().index[0])
        cand = np.flatnonzero((ptax.taxon.to_numpy() == top) & (train | np.isin(np.arange(len(accs)), eval_rows)))
        keep = np.sort(np.random.default_rng(0).permutation(cand)[:5000])
        taxa_list = [top]
        log.info("smoke test: %d proteins of taxon %d", len(keep), top)
    adj_bins = None
    if a.string_channels:  # one relation per STRING evidence channel (cafa5het.channels) instead of the combined score
        from cafa5het.channels import build_channels, parse_groups

        from cafa5het.channels import split_bins

        groups = parse_groups(a.string_channels)
        chans, exp = build_channels(accs, taxa_list, groups, a.channel_min_score, a.channel_top_k)
        if keep is not None:
            chans, exp = {g: m[keep][:, keep] for g, m in chans.items()}, exp[keep][:, keep]
        adjs = [shrink_normalise(m, 1.0) for m in chans.values()] + [shrink_normalise(profile_graph(exp), 1.0)]
        rel_names = [f"string_{g}" for g in chans] + ["shared_partners"]
        if a.channel_bins:
            cuts = tuple(float(c) for c in a.channel_bins.split(","))
            adj_bins = [split_bins(n, m, cuts) for n, m in zip(adjs, chans.values(), strict=False)] + [None]
    else:
        comb, exp, _ = build_graphs(accs, taxa_list)
        if keep is not None:
            comb, exp = comb[keep][:, keep], exp[keep][:, keep]
        adjs = [shrink_normalise(comb, 1.0), shrink_normalise(profile_graph(exp), 1.0)]
        rel_names = ["string", "shared_partners"]
    sub = np.arange(len(accs)) if keep is None else keep
    pos_in_sub = {int(g): i for i, g in enumerate(sub)}
    x = np.ascontiguousarray(x_all[sub]).astype(np.float16)
    tax_all = taxon_ids(ptax.taxon.to_numpy(), train)[sub]
    train_sub = train[sub]
    ev_sub = np.array([pos_in_sub[int(r)] for r in eval_rows if int(r) in pos_in_sub], dtype=np.int64)
    go = GoGraph(EVAL / "go-basic.obo")
    names = {asp: pd.read_csv(PROCESSED / f"terms_{asp}.tsv", header=None)[0].tolist() for asp in ASPECTS}
    ys_full = {asp: sp.load_npz(PROCESSED / f"labels_{asp}.npz").tocsr()[sub] for asp in ASPECTS}

    # output terms and labels: exactly as cafa5.gnn
    ys, terms, col_aspect, ann_cols = [], [], [], []
    for ai, asp in enumerate(ASPECTS):
        if a.aspect and asp != a.aspect:  # one aspect only: its terms are the output, the other aspects stay graph input
            ann_cols.append(np.zeros(len(sub), dtype=bool))
            continue
        counts = np.asarray(ys_full[asp][np.flatnonzero(train_sub)].sum(axis=0)).ravel()
        cols = np.flatnonzero(counts >= (2 if a.smoke else a.min_count))
        ys.append(ys_full[asp][:, cols].tocsr())
        terms += [names[asp][c] for c in cols]
        col_aspect += [ai] * len(cols)
        ann_cols.append(ys[-1].getnnz(axis=1) > 0)
    y_all = sp.hstack(ys).tocsr().astype(np.float32)
    y_all.data[:] = 1.0
    y_train = (sp.diags(train_sub.astype(np.float32)) @ y_all).tocsr()
    ann = np.stack(ann_cols, axis=1) & train_sub[:, None]
    seeds_global = np.flatnonzero(ann.any(axis=1))
    rows = np.union1d(seeds_global, ev_sub).astype(np.int64)
    col_go = np.array([go.index[t] for t in terms], dtype=np.int64)
    n_train = max(int(train_sub.sum()), 1)
    freq = np.clip(np.asarray(y_train.sum(axis=0)).ravel() / max(len(seeds_global), 1), 1e-6, 1 - 1e-6)

    if a.homology or a.orthologs:  # from one all-against-all MMseqs2 search (cafa5het.homology)
        from cafa5het.homology import homology_graph, load_hits, ortholog_graph

        hits = load_hits(len(accs))
        loc = np.full(len(accs), -1, dtype=np.int64)
        loc[sub] = np.arange(len(sub))
        sel = (loc[hits["q"]] >= 0) & (loc[hits["t"]] >= 0)
        hits = {"q": loc[hits["q"][sel]], "t": loc[hits["t"][sel]], "fident": hits["fident"][sel], "bits": hits["bits"][sel]}
        if a.homology:
            adjs.append(shrink_normalise(homology_graph(hits, len(sub), a.homology), 1.0))
            rel_names.append(f"homology_top{a.homology}")
            if adj_bins is not None:
                adj_bins.append(None)
        if a.orthologs:
            adjs.append(shrink_normalise(ortholog_graph(hits, ptax.taxon.to_numpy()[sub], len(sub)), 1.0))
            rel_names.append("orthologs_rbh")
            if adj_bins is not None:
                adj_bins.append(None)
        del hits
    if a.knn > 0 and not a.stats_only:
        from cafa5het.model import knn_graph

        log.info("ProtT5 nearest neighbours (k = %d) among the annotated training proteins", a.knn)
        adjs.append(shrink_normalise(knn_graph(x, seeds_global, a.knn, a.device), 1.0))
        rel_names.append(f"prott5_knn{a.knn}")
        if adj_bins is not None:
            adj_bins.append(None)
    z = [neighbour_shares(s, y_train, rows) for s in adjs]

    asp_of = aspect_index(go)
    go_edges, stats = {}, {"proteins": int(len(sub)), "evaluation_proteins": int(len(ev_sub)), "seeds": int(len(seeds_global)),
                           "output_terms": int(len(terms)), "protein_relations": {}}  # fmt: skip
    for i, (nm, s) in enumerate(zip(rel_names, adjs, strict=True)):
        stats["protein_relations"][nm] = {"edges": int(s.nnz), "eval_with_edge": float((s[ev_sub].getnnz(axis=1) > 0).mean())}
        if adj_bins is not None and adj_bins[i]:
            stats["protein_relations"][nm]["edges_per_bin"] = [int(b.nnz) for b in adj_bins[i]]
    if not a.no_exp:
        p, g = edge_arrays(experimental_edges(ys_full, names, go, train_sub))
        go_edges["exp"] = (p, g, asp_of[g])
    if not a.no_ev:
        from cafa5stack.extensions import evidence as ev

        ev.check_manifest()
        groups = [s for s in a.ev_groups.split(",") if s]
        for grp, m in evidence_edges(ev.load, names, go, groups, rows=sub).items():
            p, g = edge_arrays(m)
            go_edges[f"ev_{grp}"] = (p, g, asp_of[g])
    ipr_edges = None
    if not a.no_interpro:
        from cafa5ext import PROCESSED as PX

        m = sp.load_npz(PX / "interpro.npz").tocsr()
        if m.shape[0] != len(accs):
            raise SystemExit(f"interpro.npz has {m.shape[0]} rows, proteins.parquet {len(accs)}: rebuild it (cafa5ext.interpro build)")
        m, kept = column_filter(m[sub], 2)
        p, i = edge_arrays(m)
        ipr_edges = (p, i, int(m.shape[1]))
        stats["interpro"] = {"entries": int(m.shape[1]), "edges": int(m.nnz),
                             "eval_with_edge": float(np.isin(ev_sub, p).mean()) if len(ev_sub) else 0.0}  # fmt: skip
    is_ev = np.zeros(len(sub), bool)
    is_ev[ev_sub] = True
    for r, (p, g, asp) in go_edges.items():
        has = np.zeros((len(sub), 3), bool)
        has[p, asp] = True
        stats[r] = {"edges": int(len(p)), "proteins": int(has.any(axis=1).sum()),
                    "eval_with_edge_by_aspect": {ASPECTS[k]: float(has[ev_sub, k].mean()) if len(ev_sub) else 0.0 for k in range(3)},
                    "eval_with_any": float(has[ev_sub].any(axis=1).mean()) if len(ev_sub) else 0.0}  # fmt: skip
    feats, up, down = go_structure(go)
    data = {"x": x, "tax": tax_all, "n_taxa": int(tax_all.max()) + 1, "adjs": adjs, "y": y_all, "z": z, "rows": rows,
            "seeds_pos": np.searchsorted(rows, seeds_global), "ann": ann[rows], "col_go": col_go,
            "col_aspect": np.array(col_aspect, dtype=np.int64), "prior": np.log(freq / (1 - freq)).astype(np.float32),
            "go_feats": feats, "go_up": up, "go_down": down, "go_edges": go_edges, "hidable": ["exp"],
            "ipr_edges": ipr_edges, "adj_bins": adj_bins}  # fmt: skip
    run = {"accs": [accs[i] for i in sub], "ev_sub": ev_sub, "ev_pos": np.searchsorted(rows, ev_sub), "terms": terms, "go": go,
           "stats": stats, "rel_names": rel_names, "n_train": n_train}  # fmt: skip
    log.info("inputs ready in %.0fs: %s", time.time() - t0, json.dumps(stats))
    return data, run


# ------------------------------------------------------------------------------------------ fusion and report


def fuse_and_score(pred, out, threads: int) -> dict:
    """fuse_het / fuse_all_het: unweighted means with the frozen components (cafa5.fuse), scored once each."""
    from cafa5 import EVAL
    from cafa5 import REPORTS as R5
    from cafa5.evaluate import evaluate
    from cafa5.fuse import ASPECT_CODE, COMPONENTS, fuse, ranking_score, read_scores, write_fused
    from cafa5.naive import eval_proteins
    from cafa5.ontology import GoGraph
    from cafa5.reproduce import find

    proteins = pd.Index(sorted(eval_proteins()))
    go = GoGraph(EVAL / "go-basic.obo")
    terms = pd.Index(go.ids)
    term_aspect = np.array([ASPECT_CODE.get(x, -1) for x in go.aspect], dtype=np.int64)
    comp = {"mlp": read_scores(R5 / "mlp" / "mlp_prott5_taxon" / "predictions.tsv", proteins, terms),
            "het": read_scores(pred, proteins, terms)}  # fmt: skip
    for key, name in COMPONENTS.items():
        comp[key] = read_scores(find(name), proteins, terms)
    scores = {}
    for variant, keys in {"fuse_het": ("mlp", "blast", "knn", "het"), "fuse_all_het": ("mlp", "blast", "knn", "evidence", "het")}.items():
        d = out / "fusion" / variant
        d.mkdir(parents=True, exist_ok=True)
        p, t, s = fuse([comp[k] for k in keys], len(terms), term_aspect)
        write_fused(d / "predictions.tsv", p, t, s, proteins, terms)
        del p, t, s
        with open(REPORTS / "final_runs.log", "a") as f:
            f.write(f"{dt.datetime.now().isoformat(timespec='seconds')}\t{out.name}/{variant}\tcomponents={','.join(keys)}\n")
        cells = evaluate(d / "predictions.tsv", d / "eval", threads=threads)
        cells.to_csv(d / "cells.tsv", sep="\t", index=False)
        scores[variant] = ranking_score(cells)
    return scores


def report() -> int:
    """RESULTS.md: ranking score and the six NK / LK cells of every scored run and fusion, next to the frozen references."""
    from cafa5 import REPORTS as R5
    from cafa5.fuse import ranking_score

    rows = []

    def add(label, path):
        if path.exists():
            c = pd.read_csv(path, sep="\t")
            w = c.pivot_table(index="setting", columns="aspect", values="wFmax")
            row = {"model": label, "ranking (NK+LK)": ranking_score(c)}
            for st in ("NK", "LK"):
                for asp in ASPECTS:
                    row[f"{st} {asp}"] = w.loc[st, asp] if st in w.index and asp in w.columns else np.nan
            rows.append(row)

    for label, (kind, name) in REFERENCES.items():
        add(f"[frozen] {label}", R5 / kind / name / "cells.tsv")
    for d in sorted(p for p in REPORTS.iterdir() if p.is_dir()) if REPORTS.exists() else []:
        add(d.name, d / "cells.tsv")
        for v in ("fuse_het", "fuse_all_het"):
            add(f"{d.name} / {v}", d / "fusion" / v / "cells.tsv")
    table = pd.DataFrame(rows)
    md = ["# Heterogeneous GNN on CAFA5 (K8)", "", "wFmax; ranking = mean over BPO / MFO / CCO of the NK and LK cells (the Kaggle score).",
          "A difference counts only when it exceeds the run-to-run spread (0.002 ranking, 0.004 LK BPO) and the paired protein",
          "bootstrap interval excludes zero (paper_cafa5).", "", table.round(4).to_string(index=False) if len(table) else "(no runs)", ""]  # fmt: skip
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "RESULTS.md").write_text("\n".join(md))
    table.to_csv(REPORTS / "results.tsv", sep="\t", index=False)
    print("\n".join(md))
    return 0


def merge(names: list[str], name: str, threads: int, with_fuse: bool, argv: list[str]) -> int:
    """One prediction file from per-aspect runs (each holds only its aspect's terms), scored once and fused like a full run."""
    import shutil

    from cafa5.evaluate import evaluate
    from cafa5.fuse import ranking_score

    out = REPORTS / name
    out.mkdir(parents=True, exist_ok=True)
    pred = out / "predictions.tsv"
    sources = {}
    with open(pred, "w") as w:
        for nm in names:
            src = REPORTS / nm / "predictions.tsv"
            if not src.exists():
                raise SystemExit(f"{src} missing: run {nm} first")
            meta = REPORTS / nm / "run.json"
            sources[nm] = json.loads(meta.read_text()).get("args", {}).get("aspect") if meta.exists() else None
            with open(src) as r:
                shutil.copyfileobj(r, w)
    asp = [v for v in sources.values() if v]
    if len(asp) != len(set(asp)):
        raise SystemExit(f"two runs of the same aspect: {sources}")
    with open(REPORTS / "final_runs.log", "a") as f:
        f.write(f"{dt.datetime.now().isoformat(timespec='seconds')}\t{name}\tmerge={','.join(names)}\t{' '.join(argv)}\n")
    cells = evaluate(pred, out / "eval", threads=threads)
    cells.to_csv(out / "cells.tsv", sep="\t", index=False)
    summary = {"ranking": ranking_score(cells)}
    if with_fuse:
        summary.update(fuse_and_score(pred, out, threads))
    (out / "run.json").write_text(json.dumps({"merged": sources, "scores": summary}, indent=1) + "\n")
    print(cells.round(4).to_string(index=False))
    print(json.dumps(summary, indent=1))
    report()
    return 0


# ------------------------------------------------------------------------------------------ main


def learned_weights(models, ctx, data: dict, run: dict, out: Path, cfg: dict) -> dict:
    """What the trained models say about the relations (for run.json): the neighbour-label weight of every protein relation
    per aspect (mean over seeds) and, with relation attention, each evaluation protein's attention per layer and relation
    (``attention.npz``, ``attention_summary.tsv``)."""
    from cafa5het.model import attention_summary, relation_attention

    names = list(run["rel_names"])
    g = np.mean([m.gamma.detach().cpu().numpy() for m in models], axis=0)
    res = {"label_weights": {nm: dict(zip(ASPECTS, map(float, g[r]), strict=True)) for r, nm in enumerate(names) if r < len(g)}}
    if not cfg.get("rel_att"):
        return res
    att = relation_attention(models, ctx, data, run["ev_pos"])
    if att is None:
        return res
    accs = np.array([run["accs"][i] for i in run["ev_sub"]])
    np.savez_compressed(out / "attention.npz", alpha=att.astype(np.float16), accession=accs, relations=np.array(names))
    summ = attention_summary(att, names)
    pd.DataFrame(summ).to_csv(out / "attention_summary.tsv", sep="\t", index=False, float_format="%.4f")
    log.info("relation attention (last layer): %s", {r["relation"]: round(r["mean"], 3) for r in summ if r["layer"] == att.shape[1] - 1})
    res["attention_summary"] = summ
    return res


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    argv = sys.argv[1:] if argv is None else list(argv)
    a = parse(argv)
    if a.report:
        return report()
    if a.merge:
        return merge([s for s in a.merge.split(",") if s], a.name, a.threads, not a.no_fuse, argv)
    data, run = load_inputs(a)
    out = REPORTS / ("smoke" if a.smoke else a.name)
    out.mkdir(parents=True, exist_ok=True)
    (out / "edge_stats.json").write_text(json.dumps(run["stats"], indent=1) + "\n")
    print(json.dumps(run["stats"], indent=1))
    if a.stats_only:
        return 0

    import torch

    from cafa5het.model import fit, predict_rows

    if a.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but no GPU is visible")
    cfg = {"d": a.d, "dt": a.dt, "layers": a.layers, "go_layers": a.go_layers, "dropout": a.dropout, "rel_dropout": a.rel_dropout,
           "checkpoint": not a.no_checkpoint, "go_dot": not a.no_go_dot, "p_nk": a.p_nk, "ev_drop": a.ev_drop,
           "rel_att": a.rel_attention}  # fmt: skip
    n_seeds = 1 if a.smoke else a.seeds
    models, ctx, hists = [], None, []
    for seed in range(n_seeds):
        model, ctx, hist = fit(data, a.device, cfg, seed=seed, max_epochs=2 if a.smoke else a.max_epochs,
                               patience=a.patience, batch=a.batch, lr=a.lr, ctx=ctx)  # fmt: skip
        models.append(model)
        hists.append(hist)
        if data.get("adj_bins"):  # the learned weight of each score bin, per channel: which channels' weak edges carry signal
            bw = {nm: torch.nn.functional.softplus(model.bin_w[i].detach()).cpu().tolist()
                  for i, nm in enumerate(run["rel_names"]) if data["adj_bins"][i]}  # fmt: skip
            run.setdefault("bin_weights", []).append(bw)
            log.info("seed %d: learned score-bin weights %s", seed, json.dumps({k: [round(x, 3) for x in v] for k, v in bw.items()}))
        log.info("seed %d: held-out loss %.4f after %d epochs; peak GPU memory %.1f GB", seed, min(h[1] for h in hist), len(hist),
                 torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0)  # fmt: skip
    p = predict_rows(models, ctx, data, run["ev_pos"])
    learned = learned_weights(models, ctx, data, run, out, cfg)
    if a.smoke:
        ok = bool(np.isfinite(p).all()) and p.shape == (len(run["ev_pos"]), len(run["terms"]))
        print(f"smoke test {'ok' if ok else 'FAILED'}: held-out loss {hists[0][0][1]:.4f} -> {hists[0][-1][1]:.4f}, "
              f"scores {p.shape}, mean {p.mean():.4f}, relations {list(data['go_edges'])}")  # fmt: skip
        return 0 if ok else 1

    from cafa5.evaluate import evaluate, write_predictions
    from cafa5.fuse import ranking_score

    pred = out / "predictions.tsv"
    write_predictions(pred, [run["accs"][i] for i in run["ev_sub"]], p, run["terms"], run["go"])
    del p
    if a.aspect:  # scored after the merge of the three aspects (--merge)
        (out / "run.json").write_text(json.dumps({"args": vars(a), "cfg": cfg, "history": hists, "edge_stats": run["stats"],
                                                  "bin_weights": run.get("bin_weights"), **learned},
                                                 indent=1, default=str) + "\n")  # fmt: skip
        log.info("%s: predictions for %s written; score them with --merge", a.name, a.aspect)
        return 0
    with open(REPORTS / "final_runs.log", "a") as f:
        f.write(f"{dt.datetime.now().isoformat(timespec='seconds')}\t{a.name}\tseeds={n_seeds}\t{' '.join(argv)}\n")
    cells = evaluate(pred, out / "eval", threads=a.threads)
    cells.to_csv(out / "cells.tsv", sep="\t", index=False)
    summary = {"ranking": ranking_score(cells)}
    if not a.no_fuse:
        summary.update(fuse_and_score(pred, out, a.threads))
    (out / "run.json").write_text(json.dumps({"args": vars(a), "cfg": cfg, "history": hists, "scores": summary,
                                              "edge_stats": run["stats"], "bin_weights": run.get("bin_weights"), **learned},
                                             indent=1, default=str) + "\n")  # fmt: skip
    print(cells.round(4).to_string(index=False))
    print(json.dumps(summary, indent=1))
    report()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
