#!/usr/bin/env bash
# Folds, 25 out-of-fold jobs, targets and the stacker. No ground truth is read; add --skip folds,oof,targets,fit --with-final for the single look.
# Read: docs/CAFA5STACK_RUN.md. Run from anywhere; extra arguments go to the script it calls.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec scripts/slurm/submit_cafa5stack.sh "$@"
