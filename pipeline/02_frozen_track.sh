#!/usr/bin/env bash
# The frozen CAFA5 track: reproduction gate, ProtT5 embeddings, MLP, GNN (STRING), label propagation, fusions.
#   --smoke first, --dry-run to print the sbatch calls
# Read: docs/CAFA5_RUN.md. Run from anywhere; extra arguments go to the script it calls.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec scripts/slurm/submit_cafa5.sh "$@"
