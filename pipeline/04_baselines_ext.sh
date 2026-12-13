#!/usr/bin/env bash
# DeepGraphGO and DeepGOZero on the CAFA5 data, InterPro MLP, attention GNN.
# Read: docs/CAFA5EXT_RUN.md. Run from anywhere; extra arguments go to the script it calls.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec scripts/slurm/submit_cafa5ext.sh "$@"
