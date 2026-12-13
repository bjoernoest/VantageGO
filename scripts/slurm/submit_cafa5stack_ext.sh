#!/usr/bin/env bash
# CAFA5 extension stacker (BPO first), separate from the frozen K4/K6 pipeline (CAFA5STACK_EXT_RUN.md).
# Run on the login node after the frozen stacker OOF matrices exist (scripts/slurm/submit_cafa5stack.sh):
#
#   scripts/slurm/submit_cafa5stack_ext.sh [--dry-run] [--smoke] [--no-download] [--with-ic-loss]
#                                         [--with-zero-shot] [--zs-final] [--zs-run-id ID] [--score-variants "ext_plus extension_fused"]
#                                         [--skip checks,oof,adapt,interpro,ic_folds,zs_folds,zs_eval,evidence,
#                                                 targets,fit,predict,fuse,score]
#                                         [--with-final] [--folds 5] [--zs-folds 0,1,2,3,4] [--run-id ID]
#
#   cafa5ext_checks          input/frozen-fold checks (CPU)
#   cafa5ext_adapt_<f>       adaptive ProtT5 kNN candidate deltas (CPU)
#   cafa5ext_adapt_select    choose one delta per fold on the other folds (CPU)
#   cafa5ext_interpro_<f>    InterPro-only MLP OOF component, 3 seeds (GPU)
#   cafa5ext_evidence       download GOA 216 (2023-07-12) + build annotation features (CPU, internet)
#   cafa5ext_targets         adaptive + InterPro target components and checks (CPU/GPU)
#   cafa5ext_fit             OOF A/B: base / plus / plus_no_evidence / plus_no_taxon (CPU)
#   cafa5ext_predict         train on all folds and write the extension prediction files (CPU)
#   cafa5ext_fuse            extension + frozen stack_all (when present) (CPU)
#   --with-final adds cafa5ext_score (ONE logged look at the final ground truth per variant)
#   --with-ic-loss adds the GNN BCE-vs-IC-weighted-BCE OOF A/B (cafa5ext_ic_<f>, then cafa5ext_ic_eval).
#     It is independent of the stacker jobs and adds no final-ground-truth look.
#   --zs-final adds cafa5ext_zs_final: train the zero-shot model on all folds and write
#     reports/cafa5stack_ext/zero_shot_<zs-run-id>/predictions.tsv for the evaluation proteins (no ground truth).
#   --with-zero-shot adds the zero-shot link-predictor OOF jobs (cafa5ext_zs_<f>) and cafa5ext_zs_eval.
#     It reports zero/rare/known AP and raw-vs-calibrated OOF wFmax, also without final ground truth.
#
# No frozen result is written. Without --with-final nothing reads the final ground truth.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/config.sh"
cd "$ROOT"
DRY=0 SMOKE=0 DOWNLOAD=1 FINAL=0 IC_LOSS=0 ZERO_SHOT=0 ZS_FINAL=0 ZS_RUN_ID=v2 SCORE_VARIANTS="" ZS_FOLDS="" SKIP="" K=5 RUN_ID=cafa5stack_ext_$(date +%Y%m%d_%H%M%S)
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --smoke) SMOKE=1 ;;
    --no-download) DOWNLOAD=0 ;;
    --with-final) FINAL=1 ;;
    --with-ic-loss) IC_LOSS=1 ;;
    --with-zero-shot) ZERO_SHOT=1 ;;
    --zs-final) ZS_FINAL=1 ;;
    --zs-run-id) ZS_RUN_ID=$2; shift ;;
    --score-variants) SCORE_VARIANTS=$2; shift ;;
    --zs-folds) ZS_FOLDS=$2; shift ;;
    --skip) SKIP=$2; shift ;;
    --folds) K=$2; shift ;;
    --run-id) RUN_ID=$2; shift ;;
    -h|--help) sed -n 2,25p "$0"; exit 0 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
  shift
done
export ZS_RUN_ID SCORE_VARIANTS  # sbatch --export ALL forwards it; the zs fold/eval stages read it
skipped() { [[ ",$SKIP," == *",$1,"* ]]; }
EVIDENCE_READY=0
if [ "$DRY" != 1 ] && PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}" "${GOBP_PY:-python}" -m cafa5stack.extensions.evidence ready --quiet; then
  EVIDENCE_READY=1
  echo "evidence matrices already built: no GOA download needed"
fi
if [ "$DOWNLOAD" = 1 ] && [ "$EVIDENCE_READY" != 1 ]; then
  if [ "$DRY" = 1 ]; then echo "[dry] would check for a shared GOA 216 and download only if missing"
  else PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}" "${GOBP_PY:-python}" -m cafa5stack.extensions.evidence download || { echo "GOA download failed: nothing submitted" >&2; exit 1; }; fi
fi
export CAFA5_EXT_NO_DOWNLOAD="$DOWNLOAD"
[ -e data_cafa5/processed/proteins.parquet ] || [ "$DRY" = 1 ] || { echo "missing CAFA5 data: run scripts/cafa5_prep.sh first" >&2; exit 1; }
LOGDIR="logs/$RUN_ID"
. "$HERE/lib.sh"
lib_init "$DRY" 0
R=(); X=()
: "${CPUS_STACK:=16}" "${MEM_STACK:=160G}" "${TIME_STACK_EXT_FIT:=24:00:00}"
submit_ext() {  # submit_ext <stage> <dependency|"">
  local stage=$1 dep=$2 opts jid
  opts=("${common[@]}" --job-name "gobp-$stage" --output "$LOGDIR/%x_%j.out" "${R[@]}")
  if [ -n "$dep" ]; then opts+=(--dependency "$dep"); fi
  jid=$("$SBATCH_BIN" "${opts[@]}" "$HERE/stage_cafa5stack_ext.sbatch" "$stage"); jid=${jid%%;*}
  printf '%s\t%s\t%s\t%s\n' "$stage" "$jid" "${dep:--}" "$(date -Is)" >> "$JOBS_TSV"; echo "$jid"
}
dep_of() { local d=""; for j in "$@"; do [ -n "$j" ] && d="${d:+$d,}afterok:$j"; done; echo "$d"; }
if [ "$SMOKE" = 1 ]; then
  cpu_res "$CPUS_STACK" "$MEM_STACK" "01:00:00"; submit_ext cafa5ext_checks "" >/dev/null
  echo "smoke checks submitted (log in $LOGDIR)"; column -t -s$'\t' "$JOBS_TSV"; exit 0
fi
CHK=""; if ! skipped checks; then cpu_res "$CPUS_STACK" "$MEM_STACK" "00:30:00"; CHK=$(submit_ext cafa5ext_checks ""); fi
ADAPT=() IPR=()
for ((f = 0; f < K; f++)); do
  if ! skipped oof && ! skipped adapt; then
    cpu_res "$CPUS_STACK" "$MEM_STACK" "${TIME_STACK_ADAPT:-06:00:00}"
    ADAPT+=("$(submit_ext "cafa5ext_adapt_$f" "$(dep_of "$CHK")")")
  fi
  if ! skipped oof && ! skipped interpro; then
    gpu_res "${TIME_STACK_INTERPRO:-12:00:00}"
    IPR+=("$(submit_ext "cafa5ext_interpro_$f" "$(dep_of "$CHK")")")
  fi
done
SEL=""
if ! skipped oof && ! skipped adapt; then
  cpu_res "$CPUS_STACK" "$MEM_STACK" "${TIME_STACK_ADAPT:-06:00:00}"
  SEL=$(submit_ext cafa5ext_adapt_select "$(dep_of "${ADAPT[@]}")")
fi
EV=""
if ! skipped evidence; then
  if [ "$EVIDENCE_READY" = 1 ]; then
    echo "evidence matrices already built: skipping cafa5ext_evidence"
  else
    cpu_res "$CPUS_STACK" "$MEM_STACK" "${TIME_STACK_EVIDENCE:-12:00:00}"
    EV=$(submit_ext cafa5ext_evidence "$(dep_of "$CHK")")
  fi
fi
TG=""
if ! skipped targets; then
  if [ "$DEVICE" = cuda ]; then gpu_res "${TIME_STACK_TARGETS:-12:00:00}"; else cpu_res "$CPUS_STACK" "$MEM_STACK" "${TIME_STACK_TARGETS:-12:00:00}"; fi
  TG=$(submit_ext cafa5ext_targets "$(dep_of "$CHK" "$SEL")")
fi
FIT=""
if ! skipped fit; then
  cpu_res "$CPUS_STACK" "$MEM_STACK" "$TIME_STACK_EXT_FIT"
  FIT=$(submit_ext cafa5ext_fit "$(dep_of "$CHK" "$SEL" "$EV")")
fi
P=""
if ! skipped predict; then
  cpu_res "$CPUS_STACK" "$MEM_STACK" "${TIME_STACK_EXT_PREDICT:-12:00:00}"
  P=$(submit_ext cafa5ext_predict "$(dep_of "$TG" "$FIT")")
fi
F=""
if ! skipped fuse; then
  cpu_res "$CPUS_STACK" "$MEM_STACK" "${TIME_STACK_EXT_FUSE:-04:00:00}"
  F=$(submit_ext cafa5ext_fuse "$(dep_of "$P")")
fi
if [ "$IC_LOSS" = 1 ]; then
  IC=()
  if ! skipped ic_folds; then
    for ((f = 0; f < K; f++)); do
      if [ "$DEVICE" = cuda ]; then gpu_res "${TIME_STACK_IC_LOSS:-12:00:00}"; else cpu_res "$CPUS_STACK" "$MEM_STACK" "${TIME_STACK_IC_LOSS:-12:00:00}"; fi
      IC+=("$(submit_ext "cafa5ext_ic_$f" "$(dep_of "$CHK")")")
    done
  fi
  cpu_res "$CPUS_STACK" "$MEM_STACK" "${TIME_STACK_IC_EVAL:-02:00:00}"
  submit_ext cafa5ext_ic_eval "$(dep_of "${IC[@]}")" >/dev/null
fi
if [ "$ZERO_SHOT" = 1 ]; then
  ZS=()
  if ! skipped zs_folds; then
    if [ -n "$ZS_FOLDS" ]; then
      IFS=',' read -ra ZSF <<< "$ZS_FOLDS"
    else
      ZSF=(); for ((f = 0; f < K; f++)); do ZSF+=("$f"); done
    fi
    for f in "${ZSF[@]}"; do
      case "$f" in (*[!0-9]*|'') echo "--zs-folds takes comma-separated fold numbers" >&2; exit 2 ;; esac
      if [ "$DEVICE" = cuda ]; then gpu_res "${TIME_STACK_ZS:-16:00:00}"; else cpu_res "$CPUS_STACK" "$MEM_STACK" "${TIME_STACK_ZS:-16:00:00}"; fi
      ZS+=("$(submit_ext "cafa5ext_zs_$f" "$(dep_of "$CHK")")")
    done
  fi
  if ! skipped zs_eval; then
    cpu_res "$CPUS_STACK" "$MEM_STACK" "${TIME_STACK_ZS_EVAL:-02:00:00}"
    submit_ext cafa5ext_zs_eval "$(dep_of "${ZS[@]}")" >/dev/null
  fi
fi
if [ "$ZS_FINAL" = 1 ]; then
  # Evaluation-protein predictions of the zero-shot model (no ground truth); score them with --score-variants zero_shot_<run-id>.
  if [ "$DEVICE" = cuda ]; then gpu_res "${TIME_STACK_ZS:-16:00:00}"; else cpu_res "$CPUS_STACK" "$MEM_STACK" "${TIME_STACK_ZS:-16:00:00}"; fi
  ZSFIN=$(submit_ext cafa5ext_zs_final "$(dep_of "$CHK")")
fi
if [ "$FINAL" = 1 ]; then
  cpu_res "$CPUS_STACK" "$MEM_STACK" "${TIME_STACK_EXT_SCORE:-12:00:00}"
  submit_ext cafa5ext_score "$(dep_of "$F" "${ZSFIN:-}")" >/dev/null
fi
echo "CAFA5 extension run $RUN_ID submitted (logs in $LOGDIR):"
column -t -s$'\t' "$JOBS_TSV"
[ "$DRY" != 1 ] || echo "dry run: the sbatch calls are in $FAKE_SBATCH_LOG"
echo "results: reports/cafa5stack_ext/extension_internal.tsv, extension_paired.tsv, extension_results.tsv (with --with-final)"
[ "$IC_LOSS" != 1 ] || echo "IC-loss A/B: reports/cafa5stack_ext/ic_loss/internal.tsv and paired.tsv"
[ "$ZERO_SHOT" != 1 ] || echo "zero-shot A/B: reports/cafa5stack_ext/zero_shot/$ZS_RUN_ID/"
