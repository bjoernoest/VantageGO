#!/usr/bin/env bash
# The work of each zero-shot v4 stage (src/cafa5stack/extensions/zero_shot.py with weak labels, ZS4_RUN.md).
#   bash scripts/slurm/stages_cafa5zs4.sh <zs4_smoke | zs4_fold_<0-4> | zs4_eval | zs4_compare>
# ZS_FOLD_ARGS: the zero-shot options of the run (with --run-id); ZS_RUN_ID: that run id; ZS_BASE: the run to compare with.
# None of these stages reads the final CAFA5 ground truth: they train and score out of fold only.
set -euo pipefail
ROOT=${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
. "$ROOT/scripts/slurm/config.sh"
cd "$ROOT"
PY=${GOBP_PY:-python}
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"
stage=${1:?stage name}; shift || true
case "$stage" in zs4_smoke|zs4_fold_*)
  if [ "$DEVICE" = cuda ] && [ -e scripts/check_gpu.py ]; then
    $PY scripts/check_gpu.py --quick --min-mem-gb "${GPU_MEM_GB:-0}" || { echo "stage $stage needs a usable GPU" >&2; exit 4; }
  fi ;;
esac
# shellcheck disable=SC2086  # ZS_FOLD_ARGS are words
case "$stage" in
  # one epoch, one seed, fold 0, all three aspects: every code path of the run, written to the separate run <id>_smoke
  zs4_smoke) $PY -m cafa5stack.extensions.zero_shot --fold 0 --device "$DEVICE" ${ZS_FOLD_ARGS:?set ZS_FOLD_ARGS} \
               --seeds 0 --max-epochs 1 --run-id "${ZS_RUN_ID:?set ZS_RUN_ID}_smoke" ;;
  # --explain-top: the logit parts of the top terms of 3000 held-out proteins (not part of the configuration; EXPLAIN.md)
  zs4_fold_[0-4]) $PY -m cafa5stack.extensions.zero_shot --fold "${stage##*_}" --device "$DEVICE" ${ZS_FOLD_ARGS:?set ZS_FOLD_ARGS} \
                    --explain-top "${ZS_EXPLAIN_TOP:-20}" ;;
  zs4_eval) $PY -m cafa5stack.extensions.zero_shot --evaluate --xcal --run-id "${ZS_RUN_ID:?set ZS_RUN_ID}" \
              --boot "${STACK_BOOT:-500}" --seed "${STACK_SEED:-0}" ;;
  zs4_compare) $PY -m cafa5stack.extensions.zero_shot --compare "${ZS_BASE:-v3}" --run-id "${ZS_RUN_ID:?set ZS_RUN_ID}" \
                 --boot "${STACK_BOOT:-500}" --seed "${STACK_SEED:-0}" ;;
  *) echo "unknown zero-shot v4 stage: $stage" >&2; exit 2 ;;
esac
