#!/usr/bin/env bash
# The work of each GO-stacker stage (ProtBoost's missing parts on the extension stacker, src/cafa5stack/extensions/gostack.py).
#   bash scripts/slurm/stages_cafa5gostack.sh <gostack_smoke | gostack_fit_<BPO|MFO|CCO> | gostack_predict | gostack_score |
#                                              gostack_div_fold_<0-4> | gostack_div_targets | gostack_pyb_check |
#                                              gostack_pyb_fold_<0-4> | gostack_pyb_targets>
# PYBOOST_ARGS: extra options of cafa5stack.extensions.pyboost (e.g. "--backend torch --input cat").
# GOSTACK_TAG (e.g. div) and GOSTACK_EXTRA (e.g. mlp_cat) make a separate run with extra components (cafa5stack.extensions.diversity).
# Only gostack_score reads the final ground truth (one look per prediction file, logged in reports/cafa5/final_runs.log).
set -euo pipefail
ROOT=${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
. "$ROOT/scripts/slurm/config.sh"
cd "$ROOT"
PY=${GOBP_PY:-python}
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"
stage=${1:?stage name}; shift || true
GCN_FLAG=()
[ "${GOSTACK_GCN:-1}" = 1 ] || GCN_FLAG=(--no-gcn)
TAG=()
[ -z "${GOSTACK_TAG:-}" ] || TAG=(--tag "$GOSTACK_TAG")
EXTRA=()
# shellcheck disable=SC2206  # a list of component names
[ -z "${GOSTACK_EXTRA:-}" ] || EXTRA=(--extra-components ${GOSTACK_EXTRA//[,:]/ })  # "," or ":" between names
DIV_INPUT=${GOSTACK_DIV_INPUT:-cat}
case "$stage" in gostack_smoke|gostack_fit_*|gostack_div_*|gostack_pyb_*)
  if [ "${GOSTACK_GCN:-1}" = 1 ] && [ "$DEVICE" = cuda ] && [ -e scripts/check_gpu.py ]; then
    $PY scripts/check_gpu.py --quick --min-mem-gb "${GPU_MEM_GB:-0}" || { echo "stage $stage needs a usable GPU" >&2; exit 4; }
  fi ;;
esac
case "$stage" in
  gostack_smoke) $PY -m cafa5stack.extensions.gostack fit --aspect CCO --smoke --device "$DEVICE" "${GCN_FLAG[@]}" ;;
  gostack_fit_BPO|gostack_fit_MFO|gostack_fit_CCO)
    # shellcheck disable=SC2086  # GOSTACK_ARGS are words
    $PY -m cafa5stack.extensions.gostack fit --aspect "${stage#gostack_fit_}" --device "$DEVICE" "${GCN_FLAG[@]}" \
      ${TAG[@]+"${TAG[@]}"} ${EXTRA[@]+"${EXTRA[@]}"} ${GOSTACK_ARGS:-} ;;
  gostack_predict) $PY -m cafa5stack.extensions.gostack predict ${TAG[@]+"${TAG[@]}"} ;;
  gostack_score) $PY -m cafa5stack.extensions.gostack score --threads "${SLURM_CPUS_PER_TASK:-16}" ${TAG[@]+"${TAG[@]}"} ;;
  gostack_div_fold_[0-4]) $PY -m cafa5stack.extensions.diversity fold --input "$DIV_INPUT" --fold "${stage#gostack_div_fold_}" --device "$DEVICE" ;;
  gostack_div_targets) $PY -m cafa5stack.extensions.diversity targets --input "$DIV_INPUT" --device "$DEVICE" ;;
  gostack_pyb_check) $PY -m cafa5stack.extensions.pyboost check --device "$DEVICE" ;;
  # shellcheck disable=SC2086  # PYBOOST_ARGS are words
  gostack_pyb_fold_[0-4]) $PY -m cafa5stack.extensions.pyboost fold --fold "${stage#gostack_pyb_fold_}" --device "$DEVICE" ${PYBOOST_ARGS:-} ;;
  # shellcheck disable=SC2086
  gostack_pyb_targets) $PY -m cafa5stack.extensions.pyboost targets --device "$DEVICE" ${PYBOOST_ARGS:-} ;;
  *) echo "unknown stage $stage" >&2; exit 2 ;;
esac
