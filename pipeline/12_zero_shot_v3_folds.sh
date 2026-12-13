#!/usr/bin/env bash
# Zero-shot v3: five out-of-fold folds, the explanations, the controls (day 1).
# Read: docs/CAFA5STACK_EXT_RUN.md section 3.7.2. Run from anywhere; extra arguments go to the script it calls.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec scripts/slurm/submit_day1.sh "$@"
