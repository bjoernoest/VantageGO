#!/usr/bin/env bash
# The work of each K4 (stacker) / K6 (report) stage; the CAFA5, K5 and thesis stages are untouched (CAFA5STACK_RUN.md).
#   bash scripts/slurm/stages_cafa5stack.sh <cafa5stack_folds | cafa5stack_oof_<component>_<fold> | cafa5stack_targets | cafa5stack_fit |
#                                           cafa5stack_score | cafa5stack_report |
#                                           cafa5ext_adapt_<fold> | cafa5ext_interpro_<fold> |
#                                           cafa5ext_adapt_select | cafa5ext_evidence | cafa5ext_fit>
# component: mlp knn blast net gnn (gnn_go). cafa5stack_score reads the final ground truth (one logged look); submit_cafa5stack.sh adds it
# only with --with-final. The cafa5ext_* stages are the separate BPO-first extension and never read the final ground truth.
set -euo pipefail
ROOT=${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
. "$ROOT/scripts/slurm/config.sh"
cd "$ROOT"
PY=${GOBP_PY:-python}
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"
stage=${1:?stage name}; shift || true
case "$stage" in cafa5stack_oof_mlp_*|cafa5stack_oof_gnn_*|cafa5stack_oof_gnn_go_*)
  [ "$DEVICE" != cuda ] || $PY scripts/check_gpu.py --quick --min-mem-gb "${GPU_MEM_GB:-0}" || { echo "stage $stage needs a usable GPU" >&2; exit 4; } ;;
esac
THREADS=${SLURM_CPUS_PER_TASK:-16}
case "$stage" in
  cafa5stack_folds)   $PY -m cafa5stack.folds --threads "$THREADS" ;;
  cafa5stack_oof_*)   rest=${stage#cafa5stack_oof_}; fold=${rest##*_}; comp=${rest%_*}
                      $PY -m cafa5stack.oof "$comp" --fold "$fold" --device "$DEVICE" --threads "$THREADS" ${STACK_SEEDS:+--seeds "$STACK_SEEDS"} ;;
  cafa5stack_targets) $PY -m cafa5stack.run targets --device "$DEVICE" --threads "$THREADS" ;;
  cafa5stack_fit)     $PY -m cafa5stack.run fit --boot "${STACK_BOOT:-500}" ;;
  cafa5stack_score)   $PY -m cafa5stack.run score --threads "$THREADS" ;;
  cafa5stack_report)  $PY -m cafa5stack.report --boot "${REPORT_BOOT:-1000}" ;;
  cafa5ext_adapt_select) $PY -m cafa5stack.extensions.adaptive --select-all ;;
  cafa5ext_adapt_*)   f=${stage##*_}; $PY -m cafa5stack.extensions.adaptive --fold "$f" ;;
  cafa5ext_interpro_*) f=${stage##*_}; $PY -m cafa5stack.extensions.interpro --fold "$f" --device "$DEVICE" --seeds "${STACK_SEEDS:-3}" ;;
  cafa5ext_evidence)  $PY -m cafa5stack.extensions.evidence download && $PY -m cafa5stack.extensions.evidence build ;;
  cafa5ext_fit)       $PY -m cafa5stack.extensions.run fit --boot "${STACK_BOOT:-500}" ;;
  *) echo "unknown stage $stage" >&2; exit 2 ;;
esac
