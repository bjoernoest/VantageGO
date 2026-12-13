#!/usr/bin/env bash
# Term groups, zero-shot v4 and the explanation runs, then one job for the figures and tables.
# Read: docs/ZS4_RUN.md. Run from anywhere; extra arguments go to the script it calls.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec scripts/slurm/submit_paper_runs.sh "$@"
