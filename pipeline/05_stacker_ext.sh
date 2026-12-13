#!/usr/bin/env bash
# The extension stacker (ext_plus), IC loss, zero-shot v2 folds, evidence features.
# Read: docs/CAFA5STACK_EXT_RUN.md. Run from anywhere; extra arguments go to the script it calls.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec scripts/slurm/submit_cafa5stack_ext.sh "$@"
