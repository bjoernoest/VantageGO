#!/usr/bin/env bash
# Cancel all jobs of a run: scripts/slurm/cancel.sh [run_id]
ROOT=$(cd "$(dirname "$0")/../.." && pwd); cd "$ROOT"
run=${1:-$(ls -1t logs | head -1)}
ids=$(cut -f2 "logs/$run/jobs.tsv" | tail -n +2 | paste -sd' ' -)
echo "cancelling: $ids"; scancel $ids
