#!/usr/bin/env bash
# Zero-shot v3: final training, gated hybrid, one logged look each, paper report (day 2; after the folds' evaluation).
# Read: docs/CAFA5STACK_EXT_RUN.md section 3.7.2. Run from anywhere; extra arguments go to the script it calls.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec scripts/slurm/submit_day2.sh "$@"
