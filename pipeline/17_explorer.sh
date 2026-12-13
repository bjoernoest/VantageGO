#!/usr/bin/env bash
# The prediction explorer: one self-contained page (explorer/index.html) from the explanation tables in reports/ and data_cafa5stack/.
# Build it on the cluster, after the explanation report job, for the full page. --split writes explorer_data.json beside it.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
mkdir -p explorer
exec "${GOBP_PY:-python}" paper_cafa5/export_explorer.py --out explorer/index.html "$@"
