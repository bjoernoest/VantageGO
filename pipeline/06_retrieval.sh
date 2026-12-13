#!/usr/bin/env bash
# Adaptive retrieval as a gate.
# Read: docs/CAFA5STACK_EXT_RUN.md section 3.9. Run from anywhere; extra arguments go to the script it calls.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec scripts/slurm/submit_cafa5_retrieval.sh "$@"
