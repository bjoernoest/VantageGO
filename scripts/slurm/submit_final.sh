#!/usr/bin/env bash
# The test phase on its own (use after `submit_pipeline.sh --stop-at-c3`): the one-time evaluation of the frozen
# configurations on the locked test split (M7.4).
#
#   scripts/slurm/submit_final.sh --approve-test-unlock [--dry-run] [--run-id ID]
#
# The flag is your explicit approval after reviewing reports/C3_package.md; it is recorded in reports/test_unlock_approval.txt.
# Jobs: frozen baselines (5 seeds), the frozen main model (array 0-4, exactly the validation best_epoch, no scoring), then the
# evaluation (cafaeval, paired bootstrap, publication assets on the test split). Refuses to run again once reports/M7_test.md exists.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/config.sh"
cd "$ROOT"

APPROVED=0; DRY=0; RUN_ID=final_$(date +%Y%m%d_%H%M%S)
while [ $# -gt 0 ]; do
  case "$1" in
    --approve-test-unlock) APPROVED=1 ;;
    --dry-run) DRY=1 ;;
    --run-id) RUN_ID=$2; shift ;;
    -h|--help) sed -n 2,9p "$0"; exit 0 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
  shift
done
if [ "$APPROVED" != 1 ]; then echo "refusing: pass --approve-test-unlock to confirm you reviewed reports/C3_package.md" >&2; exit 1; fi
if [ ! -f reports/frozen_configs.txt ]; then echo "refusing: reports/frozen_configs.txt is missing (run the validation pipeline first)" >&2; exit 1; fi
if [ ! -f reports/C3_package.md ]; then echo "refusing: reports/C3_package.md is missing (the analysis stage did not finish)" >&2; exit 1; fi
if [ -f reports/M7_test.md ]; then echo "refusing: reports/M7_test.md exists; the test evaluation is done once per frozen configuration" >&2; exit 1; fi

LOGDIR="logs/$RUN_ID"
. "$HERE/lib.sh"
lib_init "$DRY" 0
R=(); X=()
record_approval "explicit approval after review, scripts/slurm/submit_final.sh"
submit_test_phase ""

echo; echo "final run $RUN_ID submitted (logs in $LOGDIR):"; column -t -s$'\t' "$JOBS_TSV"
if [ "$DRY" = 1 ]; then echo "dry run: the sbatch calls are in $FAKE_SBATCH_LOG"; fi
echo "results: reports/M7_test.md and paper/test/ (figures and tables on the test split)"
