#!/bin/bash
# One-time environment setup on the cluster login node, from the unpacked gobp/ folder:  bash scripts/slurm/setup_env.sh
# Creates the conda env named in scripts/slurm/config.sh with the pinned versions of environment.lock.txt, except
# that torch comes as the CUDA build (the lock file pins the CPU build of the development machine).
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/slurm/config.sh
# shellcheck disable=SC1090
source "$CONDA_SH"
if conda env list | awk '{print $1}' | grep -qx "$GOBP_ENV"; then
  echo "conda env $GOBP_ENV exists: installing into it"
else
  conda create -y -n "$GOBP_ENV" -c conda-forge python=3.12
fi
conda activate "$GOBP_ENV"
TORCH=$(grep -E '^torch==' environment.lock.txt | sed -E 's/^torch==([^+]+).*/\1/')
pip install "torch==${TORCH}"    # PyPI Linux wheels are CUDA builds; use --index-url .../whl/cuXXX for an older driver
grep -vE '^(#|-e |torch==)' environment.lock.txt > "${TMPDIR:-/tmp}/gobp_requirements.txt"
pip install -r "${TMPDIR:-/tmp}/gobp_requirements.txt"
pip install --no-deps -e .
python - <<'EOF'
import torch, torch_geometric, gobp
print("torch", torch.__version__, "CUDA build", torch.version.cuda, "| torch_geometric", torch_geometric.__version__)
print("GPU visible here:", torch.cuda.is_available(), "(a login node usually has none; array jobs check again)")
EOF
