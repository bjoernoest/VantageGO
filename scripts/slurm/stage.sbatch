#!/bin/bash
# The single job script of the pipeline: `sbatch [resources] stage.sbatch <stage> [args]`. Resources, dependencies,
# job names and log paths are given by submit_pipeline.sh / submit_final.sh on the command line.
#SBATCH --job-name=gobp
#SBATCH --nodes=1
#SBATCH --ntasks=1
set -euo pipefail
ROOT=${ROOT:?ROOT is exported by the submit script}
. "$ROOT/scripts/slurm/env.sh"
echo "[$(date -Is)] stage=$1 job=${SLURM_JOB_ID:-local} array=${SLURM_ARRAY_TASK_ID:-} host=$(hostname)"
echo "  python=$(command -v "${GOBP_PY:-python}") ($("${GOBP_PY:-python}" --version 2>&1)) conda_env=${CONDA_PREFIX:-none} ENV_NAME=${ENV_NAME:-} ACTIVATE_CMD=${ACTIVATE_CMD:-}"
bash "$ROOT/scripts/slurm/stages.sh" "$@"
echo "[$(date -Is)] stage=$1 finished"
