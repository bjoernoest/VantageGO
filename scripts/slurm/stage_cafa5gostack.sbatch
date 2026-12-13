#!/bin/bash
# Job script of the GO-stacker stages: sbatch [resources] stage_cafa5gostack.sbatch <stage>
#SBATCH --job-name=gobp-gostack
#SBATCH --nodes=1
#SBATCH --ntasks=1
set -euo pipefail
ROOT=${ROOT:?ROOT is exported by the submit script}
. "$ROOT/scripts/slurm/env.sh"
echo "[$(date -Is)] stage=$1 job=${SLURM_JOB_ID:-local} host=$(hostname) python=$(command -v "${GOBP_PY:-python}") ($("${GOBP_PY:-python}" --version 2>&1))"
command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
bash "$ROOT/scripts/slurm/stages_cafa5gostack.sh" "$@"
echo "[$(date -Is)] stage=$1 finished"
