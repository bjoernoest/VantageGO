#!/usr/bin/env bash
# Fail early, with a diagnosis, if the gobp package cannot be imported by the python the pipeline will use.
#   scripts/slurm/check_import.sh          (sourced config.sh already put <repo>/src on PYTHONPATH)
ROOT=${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
. "$ROOT/scripts/slurm/config.sh"
cd "$ROOT"
PY=${GOBP_PY:-python}
if "$PY" -c "import gobp.matrix, gobp.train" >/dev/null 2>&1; then exit 0; fi
echo "ERROR: cannot import the gobp package with: $(command -v "$PY")" >&2
"$PY" - >&2 <<'PYEOF'
import importlib, sys
try:
    import gobp
    print(f"  'gobp' resolves to {getattr(gobp, '__file__', None)} (path {list(getattr(gobp, '__path__', []))})")
    if getattr(gobp, "__file__", None) is None:
        print("  -> that is an empty namespace package: a directory called gobp/ in the working directory shadows the real one.")
        print("     Remove it (an empty gobp/ folder in a fresh clone is a leftover; `rmdir gobp`) or run from a different directory.")
except ImportError as e:
    print(f"  import gobp failed: {e}  (is <repo>/src on PYTHONPATH, or is the package installed: python -m pip install -e .)")
for mod in ("gobp.matrix", "gobp.train"):
    try:
        importlib.import_module(mod)
    except Exception as e:  # noqa: BLE001
        print(f"  import {mod}: {type(e).__name__}: {e}")
print(f"  python {sys.version.split()[0]}; activate the environment first (conda activate gobp) or set ACTIVATE_CMD in site.env")
PYEOF
exit 1
