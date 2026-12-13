#!/bin/bash
# Job script of the K4 / K6 stages (same role as stage_cafa5ext.sbatch): sbatch [resources] stage_cafa5stack.sbatch <stage>
#SBATCH --job-name=gobp
#SBATCH --nodes=1
#SBATCH --ntasks=1
set -euo pipefail
ROOT=${ROOT:?ROOT is exported by the submit script}
. "$ROOT/scripts/slurm/env.sh"
echo "[$(date -Is)] stage=$1 job=${SLURM_JOB_ID:-local} host=$(hostname) python=$(command -v "${GOBP_PY:-python}") ($("${GOBP_PY:-python}" --version 2>&1))"
bash "$ROOT/scripts/slurm/stages_cafa5stack.sh" "$@"
echo "[$(date -Is)] stage=$1 finished"
