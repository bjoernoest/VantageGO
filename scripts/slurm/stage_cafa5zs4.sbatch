#!/bin/bash
# Job script of the zero-shot v4 stages: sbatch [resources] stage_cafa5zs4.sbatch <stage>
#SBATCH --job-name=gobp-zs4
#SBATCH --nodes=1
#SBATCH --ntasks=1
set -euo pipefail
ROOT=${ROOT:?ROOT is exported by the submit script}
. "$ROOT/scripts/slurm/env.sh"
echo "[$(date -Is)] stage=$1 run=${ZS_RUN_ID:-} job=${SLURM_JOB_ID:-local} host=$(hostname) python=$(command -v "${GOBP_PY:-python}") ($("${GOBP_PY:-python}" --version 2>&1))"
command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
bash "$ROOT/scripts/slurm/stages_cafa5zs4.sh" "$@"
echo "[$(date -Is)] stage=$1 finished"
