"""CAFA5 track (cafa5_plan.md): the project's models scored on the CAFA5 data and protocol.

Separate from ``gobp`` on purpose: other rules (CAFA5's own, not the thesis rules L1-L14), other data
(``data_cafa5/``),
other relation set for propagation. Imports from ``gobp`` are allowed; ``gobp`` behaviour is not changed.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data_cafa5"
RAW = DATA / "raw"
EVAL = RAW / "eval" / "full_evaluation"
RUNS = ROOT / "runs_cafa5"
REPORTS = ROOT / "reports" / "cafa5"
PK_BIN = (
    DATA / "venv_pk" / "bin" / "cafaeval"
)  # CAFA-evaluator-PK, its own venv (package name clashes with gobp's cafaeval)

ASPECTS = ("BPO", "MFO", "CCO")
NAMESPACE = {"biological_process": "BPO", "molecular_function": "MFO", "cellular_component": "CCO"}
SETTINGS = {"NK": "no_knowledge", "LK": "limited", "PK": "partial"}
