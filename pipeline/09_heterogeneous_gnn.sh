#!/usr/bin/env bash
# The heterogeneous knowledge-graph GNN and its variants.
#   --stats and --smoke first
# Read: docs/CAFA5HET_RUN.md. Run from anywhere; extra arguments go to the script it calls.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec scripts/slurm/submit_cafa5het.sh "$@"
