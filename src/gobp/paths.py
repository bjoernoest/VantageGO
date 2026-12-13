"""All filesystem paths, derived from one root. ``GOBP_DATA`` overrides the data directory."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs"
REPORTS = ROOT / "reports"
RUNS = ROOT / "runs"
DATA = Path(os.environ.get("GOBP_DATA", ROOT / "data"))
RAW = DATA / "raw"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
LOCKED = DATA / "locked"
MANIFEST = RAW / "MANIFEST.tsv"
