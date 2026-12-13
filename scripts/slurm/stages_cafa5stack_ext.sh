#!/usr/bin/env bash
# The work of each CAFA5 extension stage (CAFA5STACK_EXT_RUN.md). The frozen stacker stages are untouched.
#   bash scripts/slurm/stages_cafa5stack_ext.sh <cafa5ext_checks | cafa5ext_adapt_<fold> | cafa5ext_interpro_<fold> |
#     cafa5ext_adapt_select | cafa5ext_evidence | cafa5ext_targets | cafa5ext_fit | cafa5ext_predict |
#     cafa5ext_fuse | cafa5ext_score | cafa5ext_ic_<fold> | cafa5ext_ic_eval | cafa5ext_zs_<fold> |
#     cafa5ext_zs_eval | cafa5ext_zs_final | cafa5ext_zs_score | cafa5ext_zs_paper | cafa5ext_ret_<fold> |
#     cafa5ext_ret_select | cafa5ext_ret_fit | cafa5ext_ret_final | cafa5ext_ret_score |
#     cafa5ext_explain_cases | cafa5ext_explain_exact | cafa5ext_explain_gnn | cafa5ext_explain_gnn_smoke |
#     cafa5ext_explain_gnn_plus | cafa5ext_explain_gnn_plus_smoke |
#     cafa5ext_explain_zs | cafa5ext_explain_stacker | cafa5ext_explain_report | cafa5ext_zsv_<fold> | cafa5ext_fit_saveoof |
#     cafa5ext_xasp_<fold> | cafa5ext_xasp_targets | cafa5ext_xasp_fit | cafa5ext_xasp_final | cafa5ext_xasp_score |
#     cafa5ext_combo_build | cafa5ext_combo_score | cafa5ext_paper_report | cafa5ext_zsv_final | cafa5ext_zsh_oof |
#     cafa5ext_zsh_final | cafa5ext_zsh_score | cafa5ext_zsv_paper>
# Only cafa5ext_score, cafa5ext_zs_score, cafa5ext_zs_paper, cafa5ext_ret_score, cafa5ext_xasp_score, cafa5ext_combo_score,
# cafa5ext_zsh_score, cafa5ext_zsv_paper,
# cafa5ext_paper_report (and cafa5ext_explain_report with EXPLAIN_MARK_TRUTH=1) read the final ground truth (submit_cafa5stack_ext.sh adds the
# first only with --with-final; scripts/slurm/submit_cafa5_zeroshot.sh submits the other two).
# The IC-loss and zero-shot A/B stages are opt-in and write only under data_cafa5stack/ext and reports/cafa5stack_ext.
set -euo pipefail
ROOT=${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
. "$ROOT/scripts/slurm/config.sh"
cd "$ROOT"
PY=${GOBP_PY:-python}
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"
stage=${1:?stage name}; shift || true
case "$stage" in cafa5ext_interpro_*|cafa5ext_targets)
  [ "$DEVICE" != cuda ] || $PY scripts/check_gpu.py --quick --min-mem-gb "${GPU_MEM_GB:-0}" || { echo "stage $stage needs a usable GPU" >&2; exit 4; } ;;
  cafa5ext_zs_[0-9]*|cafa5ext_zsv_[0-9]*|cafa5ext_zs_final|cafa5ext_zsv_final|cafa5ext_explain_gnn|cafa5ext_explain_gnn_smoke|cafa5ext_explain_gnn_plus|cafa5ext_explain_gnn_plus_smoke|cafa5ext_explain_zs)
  [ "$DEVICE" != cuda ] || $PY scripts/check_gpu.py --quick --min-mem-gb "${GPU_MEM_GB:-0}" || { echo "stage $stage needs a usable GPU" >&2; exit 4; } ;;
esac
THREADS=${SLURM_CPUS_PER_TASK:-16}
case "$stage" in
  cafa5ext_checks) $PY -m cafa5stack.extensions.checks inputs ;;
  # Exact stage names must be matched before the wildcard fold stages below.
  cafa5ext_adapt_select) $PY -m cafa5stack.extensions.adaptive --select-all ;;
  cafa5ext_ic_eval) $PY -m cafa5stack.extensions.ic_loss --evaluate --boot "${STACK_BOOT:-500}" --seed "${STACK_SEED:-0}" ;;
  cafa5ext_zs_final) $PY -m cafa5stack.extensions.zero_shot --final --device "$DEVICE" --seed "${STACK_SEED:-0}" --run-id "${ZS_RUN_ID:-v2}" --text-source "${ZS_TEXT_SOURCE:-auto}" --term-mask "${ZS_TERM_MASK:-0.25}" --modality-dropout "${ZS_MODALITY_DROPOUT:-0.35}" --max-epochs "${ZS_MAX_EPOCHS:-30}" ;;
  # ONE logged look at the final ground truth for the zero-shot predictions (official evaluator; few workers: it copies the
  # dense predictions to every worker), then the paper analyses that include the new model (paper_data: cached models are
  # not rescored; paper_vocab: ground truth outside the fixed term list), each logged in reports/cafa5/final_runs.log.
  cafa5ext_zs_score) EVAL_THREADS_MAX=${EVAL_THREADS_MAX:-2} $PY -m cafa5stack.extensions.predict score --threads 2 --variants "zero_shot_${ZS_RUN_ID:-v2}" ;;
  cafa5ext_zs_paper)
    $PY paper_cafa5/paper_data.py --local --only report --models zero_shot ext_plus extension_fused
    $PY paper_cafa5/paper_vocab.py --local
    $PY paper_cafa5/make_thesis_tables.py
    $PY paper_cafa5/make_paper.py ;;
  cafa5ext_zs_eval) $PY -m cafa5stack.extensions.zero_shot --evaluate --run-id "${ZS_RUN_ID:-v2}" --boot "${STACK_BOOT:-500}" --seed "${STACK_SEED:-0}" ;;
  # Adaptive retrieval as a gate (extensions/retrieval.py; submit_cafa5_retrieval.sh). Only cafa5ext_ret_score reads the final
  # ground truth, and it refuses unless reports/cafa5stack_ext/retrieval/decision.json names a variant.
  cafa5ext_ret_select) $PY -m cafa5stack.extensions.retrieval select --boot "${STACK_BOOT_RET:-1000}" --seed "${STACK_SEED:-0}" ;;
  cafa5ext_ret_fit) $PY -m cafa5stack.extensions.retrieval fit --boot "${STACK_BOOT:-500}" --seed "${STACK_SEED:-0}" ;;
  cafa5ext_ret_final) $PY -m cafa5stack.extensions.retrieval final --seed "${STACK_SEED:-0}" ;;
  cafa5ext_ret_score) EVAL_THREADS_MAX=${EVAL_THREADS_MAX:-2} $PY -m cafa5stack.extensions.retrieval score --threads 2 ;;
  # zero-shot out-of-fold fold with explicit options in ZS_FOLD_ARGS (e.g. the v3 configuration; submit_day1.sh)
  # shellcheck disable=SC2086
  cafa5ext_zsv_[0-9]*) f=${stage##*_}; $PY -m cafa5stack.extensions.zero_shot --fold "$f" --device "$DEVICE" ${ZS_FOLD_ARGS:?set ZS_FOLD_ARGS} ;;
  # Day 2 (submit_day2.sh): the same options trained on every training protein (refused if they differ from fold0.json),
  # then the gated hybrid. Only cafa5ext_zs_score, cafa5ext_zsh_score and cafa5ext_zsv_paper read the final ground truth.
  # shellcheck disable=SC2086
  cafa5ext_zsv_final) $PY -m cafa5stack.extensions.zero_shot --final --final-variant "${ZS_FINAL_VARIANT:-xcal}" --device "$DEVICE" ${ZS_FOLD_ARGS:?set ZS_FOLD_ARGS} ;;
  cafa5ext_zsh_oof) $PY -m cafa5stack.extensions.zs_hybrid oof --base "${ZSH_BASE:-ext_plus}" --zs-run "${ZS_RUN_ID:?set ZS_RUN_ID}" --seed "${STACK_SEED:-0}" ;;
  cafa5ext_zsh_final) $PY -m cafa5stack.extensions.zs_hybrid final --base "${ZSH_BASE:-ext_plus}" --zs-run "${ZS_RUN_ID:?set ZS_RUN_ID}" ;;
  cafa5ext_zsh_score) EVAL_THREADS_MAX=${EVAL_THREADS_MAX:-2} $PY -m cafa5stack.extensions.zs_hybrid score --base "${ZSH_BASE:-ext_plus}" --zs-run "${ZS_RUN_ID:?set ZS_RUN_ID}" --threads 2 ;;
  # paper_data (bootstrap intervals of every scored model it has not cached; ZS_RUN_ID picks the zero-shot folder) and
  # paper_vocab (ground truth outside the fixed term list, AP on unseen terms), each logging its look
  cafa5ext_zsv_paper)
    $PY paper_cafa5/paper_data.py --local --only report
    $PY paper_cafa5/paper_vocab.py --local ;;
  # the extension stacker's held-out scores for the zero-shot hybrid (only the plus variant; reports are not rewritten)
  cafa5ext_fit_saveoof) $PY -m cafa5stack.extensions.run fit --only plus --save-oof --boot "${STACK_BOOT:-500}" ;;
  cafa5ext_ret_[0-9]*) f=${stage##*_}; $PY -m cafa5stack.extensions.retrieval oof --fold "$f" ;;
  # MF/CC profile as BP stacker features (extensions/cross_aspect.py; submit_cafa5_cross_aspect.sh). Only cafa5ext_xasp_score reads
  # the final ground truth, and it refuses unless reports/cafa5stack_ext/cross_aspect/decision.json names a variant.
  cafa5ext_xasp_targets) $PY -m cafa5stack.extensions.cross_aspect features --targets ;;
  cafa5ext_xasp_fit) $PY -m cafa5stack.extensions.cross_aspect fit --boot "${STACK_BOOT:-500}" --seed "${STACK_SEED:-0}" ;;
  cafa5ext_xasp_final) $PY -m cafa5stack.extensions.cross_aspect final --seed "${STACK_SEED:-0}" ;;
  cafa5ext_xasp_score) EVAL_THREADS_MAX=${EVAL_THREADS_MAX:-2} $PY -m cafa5stack.extensions.cross_aspect score --threads 2 ;;
  cafa5ext_xasp_[0-9]*) f=${stage##*_}; $PY -m cafa5stack.extensions.cross_aspect features --fold "$f" ;;
  # pre-declared mean fusions of existing prediction files (extensions/combo.py; submit_cafa5_combo.sh): build, then ONE look
  cafa5ext_combo_build) $PY -m cafa5stack.extensions.combo build ;;
  cafa5ext_combo_score) EVAL_THREADS_MAX=${EVAL_THREADS_MAX:-2} $PY -m cafa5stack.extensions.combo score --threads 2 ;;
  # bootstrap intervals and contrasts for every scored model paper_data.py has not cached yet (no new configuration)
  cafa5ext_paper_report) $PY paper_cafa5/paper_data.py --local --only report ;;
  # Explanations of single predictions (extensions/explain.py; submit_cafa5_explain.sh). No stage reads the ground truth except
  # cafa5ext_explain_report with EXPLAIN_MARK_TRUTH=1 (logged). The GNN and zero-shot stages retrain the frozen configuration.
  cafa5ext_explain_cases)
    $PY -m cafa5stack.extensions.explain cases --sample "${EXPLAIN_SAMPLE:-200}" --top "${EXPLAIN_TOP:-5}" --ref "${EXPLAIN_REF:-stack_all}" \
      --min-ia "${EXPLAIN_MIN_IA:-1.0}" --seed "${STACK_SEED:-0}" ${EXPLAIN_PROTEINS:+--proteins "$EXPLAIN_PROTEINS"} ;;
  cafa5ext_explain_exact)
    if [ "${EXPLAIN_BLAST:-1}" = 1 ]; then B=--blast; else B=; fi
    $PY -m cafa5stack.extensions.explain exact --threads "$THREADS" $B ;;
  cafa5ext_explain_gnn_smoke) $PY -m cafa5stack.extensions.explain gnn --smoke --seeds 1 --device "$DEVICE" --steps 8 ;;
  # channel attribution, faithfulness benchmark and randomisation test on the saved models (explain_faith; needs the
  # models of cafa5ext_explain_gnn and exact/channels.tsv of cafa5ext_explain_exact)
  cafa5ext_explain_gnn_plus)
    $PY -m cafa5stack.extensions.explain gnn --replay --channels --faithfulness --device "$DEVICE" --seeds "${EXPLAIN_SEEDS:-3}" \
      --steps "${EXPLAIN_STEPS:-32}" --faith-proteins "${FAITH_PROTEINS:-200}" --sanity-proteins "${SANITY_PROTEINS:-100}" \
      --gx-epochs "${GX_EPOCHS:-100}" ;;
  cafa5ext_explain_gnn_plus_smoke)
    $PY -m cafa5stack.extensions.explain gnn --smoke --seeds 1 --device "$DEVICE" --steps 8 --channels --faithfulness \
      --faith-proteins 2 --sanity-proteins 2 --gx-epochs 5 ;;
  cafa5ext_explain_gnn)
    if [ "${EXPLAIN_REPLAY:-0}" = 1 ]; then M=--replay; else M=--save-models; fi
    $PY -m cafa5stack.extensions.explain gnn --device "$DEVICE" --seeds "${EXPLAIN_SEEDS:-3}" --steps "${EXPLAIN_STEPS:-32}" $M ;;
  cafa5ext_explain_zs)
    if [ "${EXPLAIN_REPLAY:-0}" = 1 ]; then M=--replay; else M=--save-models; fi
    # ZS_EXPLAIN_ARGS: the zero_shot options of the run to explain (default: the frozen v2 configuration of cafa5ext_zs_final)
    # shellcheck disable=SC2086
    $PY -m cafa5stack.extensions.explain zero-shot --device "$DEVICE" --steps "${EXPLAIN_STEPS:-32}" $M -- \
      ${ZS_EXPLAIN_ARGS:---seed ${STACK_SEED:-0} --run-id ${ZS_RUN_ID:-v2} --text-source ${ZS_TEXT_SOURCE:-auto} --term-mask ${ZS_TERM_MASK:-0.25} --modality-dropout ${ZS_MODALITY_DROPOUT:-0.35} --max-epochs ${ZS_MAX_EPOCHS:-30}} ;;
  cafa5ext_explain_stacker) $PY -m cafa5stack.extensions.explain stacker ${EXPLAIN_REFIT:+--refit} ;;
  cafa5ext_explain_report)
    if [ "${EXPLAIN_MARK_TRUTH:-0}" = 1 ]; then T=--mark-truth; else T=; fi
    $PY -m cafa5stack.extensions.explain report $T ;;
  cafa5ext_adapt_*) f=${stage##*_}; $PY -m cafa5stack.extensions.adaptive --fold "$f" ;;
  cafa5ext_interpro_*) f=${stage##*_}; $PY -m cafa5stack.extensions.interpro --fold "$f" --device "$DEVICE" --seeds "${STACK_SEEDS:-3}" ;;
  cafa5ext_evidence)
    # CAFA5_EXT_NO_DOWNLOAD=0 (--no-download) means build from an existing shared/cached GAF only.
    [ "${CAFA5_EXT_NO_DOWNLOAD:-1}" = 0 ] || $PY -m cafa5stack.extensions.evidence download
    $PY -m cafa5stack.extensions.evidence build
    $PY -m cafa5stack.extensions.checks evidence ;;
  cafa5ext_targets)
    $PY -m cafa5stack.extensions.predict targets --device "$DEVICE"
    $PY -m cafa5stack.extensions.checks targets ;;
  cafa5ext_ic_*) f=${stage##*_}; $PY -m cafa5stack.extensions.ic_loss --fold "$f" --device "$DEVICE" --seed "${STACK_SEED:-0}" --max-epochs "${IC_MAX_EPOCHS:-30}" --strength "${IC_STRENGTH:-1.0}" --alpha "${IC_ALPHA:-1.0}" --max-weight "${IC_MAX_WEIGHT:-3.0}" ;;
  cafa5ext_zs_*) f=${stage##*_}; $PY -m cafa5stack.extensions.zero_shot --fold "$f" --device "$DEVICE" --seed "${STACK_SEED:-0}" --run-id "${ZS_RUN_ID:-v2}" --text-source "${ZS_TEXT_SOURCE:-auto}" --term-mask "${ZS_TERM_MASK:-0.25}" --modality-dropout "${ZS_MODALITY_DROPOUT:-0.35}" --max-epochs "${ZS_MAX_EPOCHS:-30}" ;;
  cafa5ext_fit) $PY -m cafa5stack.extensions.run fit --boot "${STACK_BOOT:-500}" ;;
  cafa5ext_predict) $PY -m cafa5stack.extensions.predict predict ;;
  cafa5ext_fuse) $PY -m cafa5stack.extensions.predict fuse ;;
  cafa5ext_score) $PY -m cafa5stack.extensions.predict score --threads "$THREADS" ${SCORE_VARIANTS:+--variants $SCORE_VARIANTS} ;;
  *) echo "unknown stage $stage" >&2; exit 2 ;;
esac
