#!/usr/bin/env bash
# GO-hierarchy features, GO-graph stacker, post-processing; --diversity and --pyboost add the MLP and booster extras.
# Read: docs/GOSTACK_RUN.md. Run from anywhere; extra arguments go to the script it calls.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec scripts/slurm/submit_cafa5_gostack.sh "$@"
