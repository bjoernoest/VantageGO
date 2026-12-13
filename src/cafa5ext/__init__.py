"""CAFA5 track, K5: DeepGraphGO and DeepGOZero on the CAFA5 data and protocol (cafa5_plan.md K5).

A separate package on purpose: the CAFA5 track (``src/cafa5``, ``reports/cafa5``) is frozen, its results are final.
Everything here **imports from ``cafa5`` read-only** (paths, ontology, label matrices, the evaluation harness and the
STRING reader) and writes only below ``data_cafa5ext/``, ``runs_cafa5ext/`` and ``reports/cafa5ext/``.

Why reimplementations and not the authors' code: DeepGraphGO needs Python 3.8, torch 1.6 and DGL 0.4.3 (the removed
``NodeFlow`` API), DeepGOZero needs Groovy / OWL tooling to normalise ``go.owl``. Neither runs on a current GPU node.
The models are written again in PyTorch with the published architecture and hyper-parameters (``dgg.py``, ``dgz.py``);
the original repositories are pinned in ``data_cafa5ext/vendor`` for reference (``scripts/cafa5ext_prep.sh``). Every
deviation is listed in ``CAFA5EXT_RUN.md``.
"""

from pathlib import Path

from cafa5 import ASPECTS, EVAL, SETTINGS  # noqa: F401  (re-exported: the same cells as the frozen track)
from cafa5 import DATA as DATA5  # noqa: F401
from cafa5 import RAW as RAW5  # noqa: F401

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data_cafa5ext"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
VENDOR = DATA / "vendor"
RUNS = ROOT / "runs_cafa5ext"
REPORTS = ROOT / "reports" / "cafa5ext"
FROZEN_REPORTS = ROOT / "reports" / "cafa5"  # read only
