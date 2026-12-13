"""The frozen MLP (``cafa5.mlp``) again, with one prediction file per seed kept; optionally on ESM-2 features.

    python -m cafa5ctrl.mlp_ctrl [--seeds 3] [--device cuda]              # reports/cafa5ctrl/mlp/mlp_ref/predictions{,_seed0,1,2}.tsv
    python -m cafa5ctrl.mlp_ctrl --embedding esm2                          # reports/cafa5ctrl/mlp/mlp_esm2/

``cafa5.mlp.main`` runs unchanged; ``cafa5.mlp.predict`` and ``cafa5.evaluate.write_predictions`` are wrapped to keep each seed's
scores (the frozen script averages them and keeps only the mean), ``cafa5.REPORTS`` points to ``reports/cafa5ctrl`` and, for ESM-2,
``cafa5.data.PROCESSED`` to the linked folder of ``cafa5ctrl.esm``. The MLP trains one model per aspect and seed, in the order
aspect by aspect, seed by seed; the per-seed files stack the three aspects of one seed.
"""

from __future__ import annotations

import argparse
import logging
import sys
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from cafa5ctrl.gnn_ctrl import patched

log = logging.getLogger(__name__)


def run(argv: list[str] | None = None) -> int:
    import cafa5
    import cafa5.data
    import cafa5.evaluate as ev
    import cafa5.mlp as mlp
    from cafa5 import ASPECTS
    from cafa5ctrl import REPORTS

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embedding", choices=["prott5", "esm2"], default="prott5")
    ap.add_argument("--no-seed-files", action="store_true")
    a, rest = ap.parse_known_args(list(sys.argv[1:] if argv is None else argv))
    if "--name" not in rest:
        rest += ["--name", "mlp_ref" if a.embedding == "prott5" else f"mlp_{a.embedding}"]
    seeds = int(rest[rest.index("--seeds") + 1]) if "--seeds" in rest else 3
    captured: list[np.ndarray] = []
    orig_predict, orig_write = mlp.predict, ev.write_predictions

    def predict(*args, **kwargs):
        p = orig_predict(*args, **kwargs)
        captured.append(p.astype(np.float16))
        return p

    def write(path, proteins, scores, term_ids, go, *args, **kwargs):
        path = Path(path)
        if not a.no_seed_files and path.name == "predictions.tsv" and len(captured) == len(ASPECTS) * seeds:
            for s in range(seeds):
                per_seed = np.hstack([captured[i * seeds + s].astype(np.float32) for i in range(len(ASPECTS))])
                orig_write(path.with_name(f"predictions_seed{s}.tsv"), proteins, per_seed, term_ids, go, *args, **kwargs)
                log.info("wrote %s", path.with_name(f"predictions_seed{s}.tsv"))
        elif not a.no_seed_files:
            log.warning("expected %d captured matrices, got %d: no per-seed files", len(ASPECTS) * seeds, len(captured))
        return orig_write(path, proteins, scores, term_ids, go, *args, **kwargs)

    REPORTS.mkdir(parents=True, exist_ok=True)
    with ExitStack() as st:
        st.enter_context(patched(cafa5, "REPORTS", REPORTS))
        st.enter_context(patched(mlp, "predict", predict))
        st.enter_context(patched(ev, "write_predictions", write))
        if a.embedding != "prott5":
            from cafa5ctrl import esm

            st.enter_context(patched(cafa5.data, "PROCESSED", esm.linked_processed(a.embedding)))
        return mlp.main(rest)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    return run(argv)


if __name__ == "__main__":
    raise SystemExit(main())
