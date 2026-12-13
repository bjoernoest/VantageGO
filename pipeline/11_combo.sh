#!/usr/bin/env bash
# Pre-declared mean fusions of existing prediction files (needs 10 with --pyboost).
# Read: docs/CAFA5STACK_EXT_RUN.md section 3.12. Run from anywhere; extra arguments go to the script it calls.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec scripts/slurm/submit_cafa5_combo.sh "$@"
