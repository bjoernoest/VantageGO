#!/usr/bin/env bash
# How often a score of the final system is right, measured on the held-out folds (paper_cafa5/explorer_calibration.tsv).
# Needs the out-of-fold component scores of step 04 (data_cafa5stack/oof) and the processed CAFA5 labels, so it runs on the
# cluster; the small table it writes is kept in git and the explorer shows the hit rate beside every score.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
exec "${GOBP_PY:-python}" paper_cafa5/calibration.py "$@"
