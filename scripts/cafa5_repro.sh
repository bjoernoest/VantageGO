#!/usr/bin/env bash
# CAFA5 K1.3 reproduction gate: scores the released baselines (non-experimental, BLAST, ProtT5 kNN) with this harness.
#   sbatch scripts/cafa5_repro.sh            # or: bash scripts/cafa5_repro.sh  (on a node with 16 cores)
#   WITH_NAIVE=1 sbatch scripts/cafa5_repro.sh   # also the Naive baseline (builds a ~29 GB prediction file first)
# Output: reports/cafa5/K1_repro.md and .tsv (also reports/cafa5/repro/<baseline>/ per baseline; finished ones are reused).
#SBATCH --job-name=cafa5-repro
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=logs/cafa5_repro_%j.out
set -eo pipefail
ROOT=${ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}
cd "$ROOT"
if [ -f scripts/slurm/env.sh ]; then set +u; . scripts/slurm/env.sh; set -u; fi
PY=${GOBP_PY:-python}
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"
mkdir -p logs
EXTRA=(); [ "${WITH_NAIVE:-0}" = 1 ] && EXTRA+=(--with-naive)
"$PY" -m cafa5.reproduce --threads "${EVAL_THREADS:-8}" ${EXTRA[@]+"${EXTRA[@]}"}
