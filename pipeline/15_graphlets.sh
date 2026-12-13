#!/usr/bin/env bash
# Graphlet orbits of the STRING graph and the BP term groups (default: score thresholds 700 and 400).
# Read: docs/GRAPHLETS_RUN.md. Run from anywhere; extra arguments go to the script it calls.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [ "$#" -eq 0 ]; then set -- --scores 700,400; fi
exec scripts/slurm/submit_graphlets.sh "$@"
