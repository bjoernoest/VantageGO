#!/bin/bash
# Figures and tables of the new paper material (submit_paper_runs.sh), CPU. Each step runs even if an earlier one fails, so
# the figures whose inputs exist are drawn; the job fails at the end if any step failed (see which in the log).
#SBATCH --job-name=gobp-paper-figs
#SBATCH --nodes=1
#SBATCH --ntasks=1
set -uo pipefail
ROOT=${ROOT:?ROOT is exported by the submit script}
. "$ROOT/scripts/slurm/env.sh"
cd "$ROOT"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"
PY=${GOBP_PY:-python}
ZS=${FIG_ZS_RUN:-v4} D=${FIG_DEPTH:-3} FAILED=()   # D: deepest level of the GO landscape (Figure 4d)
echo "[$(date -Is)] paper figures job=${SLURM_JOB_ID:-local} host=$(hostname) zero-shot run=$ZS depth=$D"
step() { echo "== $*"; "$@" || { echo "FAILED: $*"; FAILED+=("$*"); }; }
step $PY paper_cafa5/export_fig_data.py --only novelty --zs-run "$ZS"
step $PY paper_cafa5/term_groups.py --depth 4
step $PY paper_cafa5/term_groups.py --depth 5
step $PY paper_cafa5/export_explorer.py   # prediction explorer with every panel: reports/cafa5stack_ext/explain/explorer.html
step $PY paper_cafa5/fig_where.py --only 7       # Figure 4a-c (novelty differences in c)
step $PY paper_cafa5/fig_partners.py            # Figure 3 (controls as the share of the network effect kept + edge types)
step $PY paper_cafa5/fig_zero_shot.py           # Figure 5 (fixed term list against open vocabulary)
for f in landscape handoff anatomy ego winner faith channels; do step $PY paper_cafa5/fig_explain.py --only "$f" --zs-run "$ZS" --depth "$D"; done
echo "[$(date -Is)] finished; ${#FAILED[@]} step(s) failed"
for s in "${FAILED[@]}"; do echo "  $s"; done
[ "${#FAILED[@]}" = 0 ]
