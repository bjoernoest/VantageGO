"""The frozen GNN (``cafa5.gnn``, GNN-res/lin) with one thing changed, trained and scored once per variant.

    python -m cafa5ctrl.gnn_ctrl --variant empty --smoke                     # minutes: 2 epochs on one species, nothing scored
    python -m cafa5ctrl.gnn_ctrl --variant rewired [--seeds 3] [--device cuda] [--keep-seeds]
    python -m cafa5ctrl.gnn_ctrl --variant ref --embedding esm2               # the frozen configuration on ESM-2 features

| variant   | what changes                                                         | contrast it serves (A - B)            |
|-----------|----------------------------------------------------------------------|---------------------------------------|
| ref       | nothing: the frozen configuration again, per-seed files kept         | run-to-run spread; seeds              |
| empty     | no edges at all: the same architecture and training without a graph  | ref - empty: what the graph adds      |
| rewired   | both graphs rewired at random, each protein's degree kept            | ref - rewired: who, not how many      |
| clean     | combined score without STRING's database and text-mining channels    | ref - clean: the literature channels  |
| randrm    | as many random edges removed per genome as ``clean`` removes         | randrm - clean: which edges, not count|
| noprof    | the shared-partner relation (E47r) left empty                        | ref - noprof                          |
| nolabel   | the neighbour-label (guilt-by-association) term set to zero          | ref - nolabel                         |

How: ``cafa5.gnn.main`` runs unchanged with single functions swapped for the duration of the run (``cafa5ext.gnn_att``'s pattern):
``cafa5.string_net.build_graphs`` (graph variants, ``cafa5ctrl.graphs``), ``cafa5.net.profile_graph`` (noprof, empty),
``cafa5.gnn.neighbour_shares`` (nolabel), ``cafa5.gnn.predict_rows`` and ``cafa5.evaluate.write_predictions`` (per-seed files with
``--keep-seeds``), ``cafa5.REPORTS`` (outputs in ``reports/cafa5ctrl/gnn/<name>/``) and, for ``--embedding esm2``,
``cafa5.data.PROCESSED`` (a folder of links in which ``x_prott5.npy`` is the ESM-2 matrix, ``cafa5ctrl.esm``). With the empty or noprof
graph the second relation exists but has no edge, so relation dropout drops the combined graph exactly as often as in the frozen run.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)
VARIANTS = ("ref", "empty", "rewired", "clean", "randrm", "noprof", "nolabel")
GRAPH_OF = {"ref": "ref", "empty": "empty", "rewired": "rewired", "clean": "clean", "randrm": "randrm", "noprof": "ref", "nolabel": "ref"}


@contextmanager
def patched(obj, name: str, value):
    """Temporarily set ``obj.name`` (restored even on an error)."""
    old = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, old)


def empty_like_profile(exp):
    import scipy.sparse as sp

    return sp.csr_matrix(exp.shape, dtype=np.float32)


def zero_shares(s, y, rows, chunk: int = 20000):
    import scipy.sparse as sp

    return sp.csr_matrix((len(rows), y.shape[1]), dtype=np.float32)


class SeedCapture:
    """Keeps every seed's prediction matrix (float16) and writes ``predictions_seed<k>.tsv`` next to the averaged file."""

    def __init__(self, keep: bool):
        self.keep = keep
        self.seeds: list[np.ndarray] = []

    def predict_rows(self, original):
        def wrapped(*args, **kwargs):
            p = original(*args, **kwargs)
            if self.keep:
                self.seeds.append(p.astype(np.float16))
            return p

        return wrapped

    def write_predictions(self, original):
        def wrapped(path, proteins, scores, term_ids, go, *args, **kwargs):
            path = Path(path)
            if self.keep and path.name == "predictions.tsv":
                for k, s in enumerate(self.seeds):
                    original(path.with_name(f"predictions_seed{k}.tsv"), proteins, s.astype(np.float32), term_ids, go, *args, **kwargs)
                    log.info("wrote %s", path.with_name(f"predictions_seed{k}.tsv"))
            return original(path, proteins, scores, term_ids, go, *args, **kwargs)

        return wrapped


def parse(argv: list[str] | None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, add_help=True)
    ap.add_argument("--variant", required=True, choices=VARIANTS)
    ap.add_argument("--keep-seeds", action="store_true", help="also write predictions_seed<k>.tsv (one file per seed)")
    ap.add_argument("--embedding", choices=["prott5", "esm2"], default="prott5")
    ap.add_argument("--graph-seed", type=int, default=0, help="seed of the rewiring / random removal")
    a, rest = ap.parse_known_args(list(sys.argv[1:] if argv is None else argv))  # the rest goes to cafa5.gnn.main
    return a, rest


def run(argv: list[str] | None = None) -> int:
    import cafa5
    import cafa5.data
    import cafa5.evaluate as ev
    import cafa5.gnn as gnn
    import cafa5.net as net
    import cafa5.string_net as sn
    from cafa5ctrl import REPORTS
    from cafa5ctrl import graphs as G

    a, rest = parse(argv)
    name = f"gnn_{a.variant}" + ("" if a.embedding == "prott5" else f"_{a.embedding}")
    if "--name" not in rest:
        rest += ["--name", name]
    else:
        name = rest[rest.index("--name") + 1]
    smoke = "--smoke" in rest
    original_build = sn.build_graphs
    stats_box: dict = {}

    def build(accessions, taxa, min_score: int = 400):
        v = GRAPH_OF[a.variant]
        if v == "ref":
            out = original_build(accessions, taxa, min_score)
        else:
            out = G.build_variant(v, accessions, taxa, min_score, seed=a.graph_seed)
        comb, exp, stats = out
        stats_box.update(variant=a.variant, graph=v, combined_edges=int(comb.nnz // 2), experimental_edges=int(exp.nnz // 2),
                         proteins_with_edge=int((np.diff(comb.indptr) > 0).sum()))  # fmt: skip
        if isinstance(stats, dict) and "lost" in stats:
            stats_box["rewiring_lost"] = stats["lost"]
        log.info("graph %s for variant %s: %d combined, %d experimental edges", v, a.variant, comb.nnz // 2, exp.nnz // 2)
        return out

    cap = SeedCapture(a.keep_seeds and not smoke)
    REPORTS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with ExitStack() as st:
        st.enter_context(patched(cafa5, "REPORTS", REPORTS))
        st.enter_context(patched(sn, "build_graphs", build))
        if a.variant in ("noprof", "empty"):
            st.enter_context(patched(net, "profile_graph", empty_like_profile))
        if a.variant == "nolabel":
            st.enter_context(patched(gnn, "neighbour_shares", zero_shares))
        st.enter_context(patched(gnn, "predict_rows", cap.predict_rows(gnn.predict_rows)))
        st.enter_context(patched(ev, "write_predictions", cap.write_predictions(ev.write_predictions)))
        if a.embedding != "prott5":
            from cafa5ctrl import esm

            st.enter_context(patched(cafa5.data, "PROCESSED", esm.linked_processed(a.embedding)))
        code = gnn.main(rest)
    if not smoke:
        out = REPORTS / "gnn" / name
        out.mkdir(parents=True, exist_ok=True)
        meta = {**stats_box, "embedding": a.embedding, "graph_seed": a.graph_seed, "seed_files": len(cap.seeds),
                "minutes": round((time.time() - t0) / 60, 1), "argv": rest}  # fmt: skip
        (out / "variant.json").write_text(json.dumps(meta, indent=1, default=str) + "\n")
    return code


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    return run(argv)


if __name__ == "__main__":
    raise SystemExit(main())
