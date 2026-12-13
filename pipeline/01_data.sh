#!/usr/bin/env bash
# Downloads (Zenodo evaluation data, baselines, Kaggle files, labels) then STRING. Login node with internet; resumable.
#   DRY=1 bash pipeline/01_data.sh   shows how much STRING would download
# Read: docs/CAFA5_RUN.md section 1. Run from anywhere; extra arguments go to the script it calls.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
bash scripts/cafa5_prep.sh && bash scripts/cafa5_string.sh
