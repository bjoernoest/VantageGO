#!/usr/bin/env bash
# ProtBoost's missing parts on the extension stacker (src/cafa5stack/extensions/gostack.py, GOSTACK_RUN.md): GO-hierarchy features,
# the GO-graph stacker and the max / min post-processing, compared out of fold with ext_plus. Run on the login node from the
# repository root, after committing:
#
#   scripts/slurm/submit_cafa5_gostack.sh --smoke                  # first: CCO on two folds, small models (writes below smoke/)
#   scripts/slurm/submit_cafa5_gostack.sh [--dry-run] [--no-gcn] [--partition debug] [--aspects BPO,MFO,CCO] [--skip score]
#   scripts/slurm/submit_cafa5_gostack.sh --diversity [cat|esm2]   # + the MLP on ProtT5 and ESM-2 (5 folds + targets)
#   scripts/slurm/submit_cafa5_gostack.sh --pyboost                # + the multi-output booster (5 folds + targets)
#   scripts/slurm/submit_cafa5_gostack.sh --pyboost-check          # minutes: the booster(s) on a toy problem vs logistic regression
#   (with --diversity and / or --pyboost the run is separate, below gostack/x_<components>/, its reference includes them)
#
#   gostack_fit_<aspect>   GPU   out-of-fold variants, post-processing weights, final models, target scores (no ground truth)
#   gostack_predict        CPU   prediction files go_pp, go_plus, go_gcn, go_mean, gostack (after the three fits)
#   gostack_score          CPU   one look per file at the CAFA5 ground truth, reports/cafa5stack_ext/gostack/RESULTS.md
#   gostack_div_fold_<F>   GPU   (--diversity) the MLP on the other input for fold F, then gostack_div_targets; the fits wait for them
#   gostack_pyb_fold_<F>   GPU   (--pyboost) the booster for fold F, then gostack_pyb_targets; the fits wait for them
#
# Needs the extension stacker's inputs: the OOF components (incl. interpro, knn_adapt), data_cafa5stack/ext/targets, the evidence
# matrices. --no-gcn runs the gradient-boosting variants and the post-processing only, on CPU.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/config.sh"
cd "$ROOT"
DRY=0 SMOKE=0 SKIP="" ASPECTS=BPO,MFO,CCO RUN_ID=cafa5_gostack_$(date +%Y%m%d_%H%M%S)
PART=${PARTITION_GOSTACK:-${PARTITION_GPU:-}} GRES=${GRES_GOSTACK:-}
export GOSTACK_GCN=1 GOSTACK_TAG="" GOSTACK_EXTRA="" GOSTACK_DIV_INPUT=cat
DIV=0 PYB=0 PYB_CHECK=0
while [ $# -gt 0 ]; do
  case "$1" in
    --pyboost) PYB=1 ;;
    --pyboost-check) PYB_CHECK=1 ;;
    --diversity)
      DIV=1
      if [ $# -gt 1 ] && [[ "$2" == cat || "$2" == esm2 ]]; then GOSTACK_DIV_INPUT=$2; shift; fi ;;
    --dry-run) DRY=1 ;;
    --smoke) SMOKE=1 ;;
    --no-gcn) GOSTACK_GCN=0 ;;
    --aspects) ASPECTS=$2; shift ;;
    --partition) PART=$2; shift ;;
    --gres) GRES=$2; shift ;;
    --skip) SKIP=$2; shift ;;
    --run-id) RUN_ID=$2; shift ;;
    -h|--help) sed -n 2,16p "$0"; exit 0 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
  shift
done
skipped() { [[ ",$SKIP," == *",$1,"* ]]; }
if [ "$DRY" != 1 ]; then
  for f in data_cafa5stack/ext/targets/rows.txt data_cafa5stack/ext/evidence/manifest.json data_cafa5stack/oof/rows_fold0.txt \
           data_cafa5stack/ext/oof/interpro/fold0_BPO.npz data_cafa5stack/ext/oof/knn_adapt/fold0_BPO.npz; do
    [ -e "$f" ] || { echo "missing: $f (the extension stacker's inputs must exist: CAFA5STACK_EXT_RUN.md)" >&2; exit 1; }
  done
fi
LOGDIR="logs/$RUN_ID"
. "$HERE/lib.sh"
lib_init "$DRY" 0
: "${TIME_GOSTACK:=36:00:00}" "${CPUS_GOSTACK:=16}" "${MEM_GOSTACK:=160G}"
res_fit() {  # resources of a fit job: a GPU unless --no-gcn
  if [ "$GOSTACK_GCN" = 1 ]; then
    R=(--gres "${GRES:-$(gpu_gres)}" --cpus-per-task "${CPUS_GOSTACK_GPU:-$CPUS_GPU}" --mem "${MEM_GOSTACK_GPU:-$MEM_GPU}" --time "$1")
    if [ -n "$PART" ]; then R+=(--partition "$PART"); fi
  else
    cpu_res "$CPUS_GOSTACK" "$MEM_GOSTACK" "$1"
  fi
}
submit_g() {  # submit_g <stage> <dependency|""> (resources in R)
  local stage=$1 dep=$2 opts jid
  opts=("${common[@]}" --job-name "gobp-$stage" --output "$LOGDIR/%x_%j.out" "${R[@]}")
  if [ -n "$dep" ]; then opts+=(--dependency "$dep"); fi
  jid=$("$SBATCH_BIN" "${opts[@]}" "$HERE/stage_cafa5gostack.sbatch" "$stage"); jid=${jid%%;*}
  printf '%s\t%s\t%s\t%s\n' "$stage" "$jid" "${dep:--}" "$(date -Is)" >> "$JOBS_TSV"; echo "$jid"
}
dep_of() { local kind=$1 d="" j; shift; for j in "$@"; do [ -n "$j" ] && d="${d:+$d,}$kind:$j"; done; echo "$d"; }
gpu_job() {  # gpu_job <time>: one GPU, the site's CPU and memory for GPU jobs
  R=(--gres "${GRES:-$(gpu_gres)}" --cpus-per-task "$CPUS_GPU" --mem "$MEM_GPU" --time "$1")
  if [ -n "$PART" ]; then R+=(--partition "$PART"); fi
}
if [ "$PYB_CHECK" = 1 ]; then
  gpu_job "01:00:00"; submit_g gostack_pyb_check "" >/dev/null
  echo "booster check submitted (log in $LOGDIR): mean AP of prior, logistic, torch (and pyboost)"; column -t -s$'\t' "$JOBS_TSV"; exit 0
fi
if [ "$SMOKE" = 1 ]; then
  res_fit "04:00:00"; submit_g gostack_smoke "" >/dev/null
  echo "smoke test submitted (log in $LOGDIR): it ends with a JSON choice for CCO"; column -t -s$'\t' "$JOBS_TSV"; exit 0
fi
D=() EXTRAS=()
if [ "$DIV" = 1 ]; then  # an extra component first: five folds and the evaluation proteins, one GPU job each
  EXTRAS+=("mlp_$GOSTACK_DIV_INPUT")
  gpu_job "12:00:00"
  for fd in 0 1 2 3 4; do D+=("$(submit_g "gostack_div_fold_$fd" "")"); done
  D+=("$(submit_g gostack_div_targets "")")
fi
if [ "$PYB" = 1 ]; then
  EXTRAS+=(pyboost)
  gpu_job "${TIME_PYBOOST:-24:00:00}"
  for fd in 0 1 2 3 4; do D+=("$(submit_g "gostack_pyb_fold_$fd" "")"); done
  D+=("$(submit_g gostack_pyb_targets "")")
fi
if [ "${#EXTRAS[@]}" -gt 0 ]; then
  GOSTACK_EXTRA=$(IFS=,; echo "${EXTRAS[*]}"); GOSTACK_TAG="x_$(IFS=_; echo "${EXTRAS[*]}")"
fi
J=()
IFS=, read -r -a AS <<< "$ASPECTS"
for asp in "${AS[@]}"; do
  case "$asp" in BPO|MFO|CCO) ;; *) echo "unknown aspect $asp" >&2; exit 2 ;; esac
  res_fit "$TIME_GOSTACK"; J+=("$(submit_g "gostack_fit_$asp" "$(dep_of afterok ${D[@]+"${D[@]}"})")")
done
cpu_res "$CPUS_GOSTACK" "$MEM_GOSTACK" "06:00:00"; P=$(submit_g gostack_predict "$(dep_of afterok "${J[@]}")")
if ! skipped score; then cpu_res "$CPUS_GOSTACK" "128G" "12:00:00"; submit_g gostack_score "afterok:$P" >/dev/null; fi
echo "GO-stacker run $RUN_ID submitted (logs in $LOGDIR):"; column -t -s$'\t' "$JOBS_TSV"
[ "$DRY" != 1 ] || echo "dry run: the sbatch calls are in $FAKE_SBATCH_LOG"
echo "results: reports/cafa5stack_ext/gostack/{RESULTS.md,internal_<aspect>.tsv,paired_<aspect>.tsv,choice_<aspect>.json}"
