#!/usr/bin/env bash
# MF/CC profile as features of the BP stacker.
# Read: docs/CAFA5STACK_EXT_RUN.md section 3.11. Run from anywhere; extra arguments go to the script it calls.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec scripts/slurm/submit_cafa5_cross_aspect.sh "$@"
