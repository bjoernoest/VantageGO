#!/bin/bash
# GPU smoke test inside a job:  sbatch --gres="$(. scripts/slurm/config.sh; gpu_gres)" [--partition ... --account ...] scripts/slurm/check_gpu.sh
# (the --gres value is GRES_GPU plus GPU_MEM_GRES if set; the script also checks that the card has GPU_MEM_GB of memory)
#SBATCH --job-name=gobp-check-gpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --output=logs/check_gpu_%j.out
set -euo pipefail
ROOT=${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
. "$ROOT/scripts/slurm/env.sh"
nvidia-smi || echo "nvidia-smi not available in this job"
python scripts/check_gpu.py --min-mem-gb "${GPU_MEM_GB:-0}"
