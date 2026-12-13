#!/usr/bin/env bash
# Create the python environment on a cluster login or compute node (needs internet):
#   scripts/setup_env.sh                      # conda env "$ENV_NAME" with mmseqs2, CUDA torch from $TORCH_INDEX, this package
# Settings come from scripts/slurm/site.env (ENV_NAME, TORCH_INDEX, CONDA_SH, MODULES, ACTIVATE_CMD).
# With ACTIVATE_CMD (e.g. a venv) the environment is assumed to exist and only the packages are installed;
# mmseqs2 must then be on PATH (module or conda).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
. "$ROOT/scripts/slurm/config.sh"
cd "$ROOT"
if command -v module >/dev/null 2>&1; then for m in ${MODULES:-}; do module load "$m"; done; fi
if [ -n "${ACTIVATE_CMD:-}" ]; then
  eval "$ACTIVATE_CMD"
else
  [ -n "${CONDA_SH:-}" ] && . "$CONDA_SH"
  command -v conda >/dev/null 2>&1 || { echo "conda not found: set CONDA_SH or MODULES, or use ACTIVATE_CMD with a venv" >&2; exit 1; }
  eval "$(conda shell.bash hook)"
  if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    conda create -y -n "$ENV_NAME" -c conda-forge -c bioconda python=3.12 mmseqs2 "foldseek>=9"
  fi
  conda activate "$ENV_NAME"
fi
# the project needs Python >= 3.12 (pandas 3, numpy 2, scipy 1.18); a cluster's default python is often 3.9 - 3.11
if ! python -c "import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)"; then
  echo "ERROR: this python is $(python -c 'import sys; print(sys.version.split()[0])') ($(command -v python)); the project needs Python 3.12 or newer." >&2
  echo "  Use a Python 3.12 environment, for example one of:" >&2
  echo "   - conda:   conda create -n $ENV_NAME -c conda-forge -c bioconda python=3.12 mmseqs2 \"foldseek>=9\" && conda activate $ENV_NAME" >&2
  echo "              (this script does that itself when conda is available: set CONDA_SH or MODULES in scripts/slurm/site.env)" >&2
  echo "   - no conda: install Miniforge in your home directory (https://github.com/conda-forge/miniforge), then set CONDA_SH" >&2
  echo "   - modules:  module avail python  /  module spider python, load a 3.12 module, and use a venv via ACTIVATE_CMD in site.env" >&2
  exit 1
fi
# always `python -m pip`: a bare `pip` can belong to a different python (e.g. a 3.9 user-level pip in ~/.local/bin or a module),
# which fails with "requires a different Python: 3.9.x not in >=3.12" even though `python` is 3.12
echo "installing with: $(command -v python) ($(python -c 'import sys; print(sys.version.split()[0])'))"
python -m pip --version
python -m pip install --upgrade pip
python -m pip install torch --index-url "$TORCH_INDEX"
python -m pip install -r requirements.txt
python -m pip install -e .
command -v mmseqs >/dev/null || { echo "mmseqs not on PATH: install mmseqs2 (conda -c bioconda mmseqs2) or load its module" >&2; exit 1; }
# foldseek (>= 9, ProstT5 support) is only needed for the structure stage (WITH_STRUCTURE=1, Phase 3.3)
command -v foldseek >/dev/null || echo "note: foldseek not on PATH: the structure stage (WITH_STRUCTURE=1) needs it (conda -c bioconda 'foldseek>=9')" >&2
python - <<'PY'
import torch
print("torch", torch.__version__, "| cuda available:", torch.cuda.is_available(),
      "| device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
PY
python -m pytest -q tests/test_ontology.py tests/test_annotations.py tests/test_eval.py
echo "environment ready"
