#!/usr/bin/env bash
# Network controls and analyses: empty and rewired graphs, STRING without text mining, ESM-2, architecture, neighbours, heterogeneous controls.
# Read: docs/CAFA5CTRL_RUN.md. Run from anywhere; extra arguments go to the script it calls.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec scripts/slurm/submit_cafa5ctrl.sh "$@"
