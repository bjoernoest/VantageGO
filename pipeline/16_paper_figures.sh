#!/usr/bin/env bash
# Tables and figures of the paper from the result tables in reports/ (after the cluster runs; laptop is enough).
# Read: paper_cafa5/main.tex, section "Study design and availability".
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
PY=${GOBP_PY:-python}
$PY paper_cafa5/make_paper.py
$PY paper_cafa5/paper_data.py --local
$PY paper_cafa5/paper_review.py --local --only figure,table,summary
$PY paper_cafa5/make_thesis_tables.py
$PY paper_cafa5/fig_where.py
$PY paper_cafa5/term_groups.py --depth 4
$PY paper_cafa5/fig_partners.py
$PY paper_cafa5/fig_zero_shot.py
$PY paper_cafa5/fig_explain.py
$PY paper_cafa5/fig_graphlets.py --depth 4
