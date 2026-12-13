#!/usr/bin/env bash
# Adaptive retrieval as a gate (src/cafa5stack/extensions/retrieval.py; CAFA5STACK_EXT_RUN.md section 3.9). Run on the login
# node from the repository root, after the frozen stacker (its OOF matrices and evaluation-protein targets must exist):
#
#   scripts/slurm/submit_cafa5_retrieval.sh [--dry-run] [--folds 5] [--skip oof,select,fit,final] [--with-final]
#
#   cafa5ext_ret_<f>      CPU   step 2, one fold: ProtT5 neighbours, every transfer rule and parameter, gate features
#   cafa5ext_ret_select   CPU   step 2: parameters chosen on the other folds; wFmax by best-hit-similarity band
#                               -> reports/cafa5stack_ext/retrieval/standalone*.tsv
#   cafa5ext_ret_fit      CPU   step 3: stacker A/B base / gate / replace on the same folds -> paired.tsv, decision.json
#   cafa5ext_ret_final    CPU   step 4a: evaluation-protein predictions of the three variants (no ground truth)
#   --with-final adds
#   cafa5ext_ret_score    CPU   step 4b: ONE logged look for the variant decision.json names, plus the refitted base. If no
#                               variant passed the rule, the job stops without scoring (exit 1, nothing logged).
#
# Nothing here reads the final ground truth except cafa5ext_ret_score. Every job waits for the one before (afterok).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/config.sh"
cd "$ROOT"
DRY=0 SKIP="" K=5 FINAL=0 RUN_ID=cafa5_retrieval_$(date +%Y%m%d_%H%M%S)
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --folds) K=$2; shift ;;
    --skip) SKIP=$2; shift ;;
    --with-final) FINAL=1 ;;
    -h|--help) sed -n 2,17p "$0"; exit 0 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
  shift
done
skipped() { [[ ",$SKIP," == *",$1,"* ]]; }
if [ "$DRY" != 1 ]; then
  [ -e data_cafa5/processed/proteins.parquet ] || { echo "missing CAFA5 data: run scripts/cafa5_prep.sh first" >&2; exit 1; }
  [ -e data_cafa5stack/folds.tsv ] || [ -e data_cafa5stack/folds.tsv.gz ] || { echo "missing data_cafa5stack/folds.tsv(.gz)" >&2; exit 1; }
  [ -e data_cafa5stack/oof/rows_fold0.txt ] || { echo "missing the frozen stacker OOF matrices (scripts/slurm/submit_cafa5stack.sh)" >&2; exit 1; }
  skipped final || [ -e data_cafa5stack/targets/rows.txt ] || { echo "missing data_cafa5stack/targets (cafa5stack.run targets)" >&2; exit 1; }
fi
LOGDIR="logs/$RUN_ID"
. "$HERE/lib.sh"
lib_init "$DRY" 0
R=()
: "${CPUS_STACK:=16}" "${MEM_STACK:=160G}" "${MEM_RET_FOLD:=96G}"
submit_ret() {  # submit_ret <stage> <dependency|"">
  local stage=$1 dep=$2 opts jid
  opts=("${common[@]}" --job-name "gobp-$stage" --output "$LOGDIR/%x_%j.out" "${R[@]}")
  if [ -n "$dep" ]; then opts+=(--dependency "$dep" --kill-on-invalid-dep=yes); fi
  jid=$("$SBATCH_BIN" "${opts[@]}" "$HERE/stage_cafa5stack_ext.sbatch" "$stage"); jid=${jid%%;*}
  printf '%s\t%s\t%s\t%s\n' "$stage" "$jid" "${dep:--}" "$(date -Is)" >> "$JOBS_TSV"; echo "$jid"
}
dep_of() { local d=""; for j in "$@"; do [ -n "$j" ] && d="${d:+$d,}afterok:$j"; done; echo "$d"; }
FOLDJ=() SEL="" FIT="" FIN=""
if ! skipped oof; then
  for ((f = 0; f < K; f++)); do
    cpu_res "$CPUS_STACK" "$MEM_RET_FOLD" "${TIME_RET_FOLD:-12:00:00}"
    FOLDJ+=("$(submit_ret "cafa5ext_ret_$f" "")")
  done
fi
if ! skipped select; then
  cpu_res "$CPUS_STACK" "$MEM_STACK" "${TIME_RET_SELECT:-12:00:00}"
  SEL=$(submit_ret cafa5ext_ret_select "$(dep_of "${FOLDJ[@]}")")
fi
if ! skipped fit; then
  cpu_res "$CPUS_STACK" "$MEM_STACK" "${TIME_RET_FIT:-24:00:00}"
  FIT=$(submit_ret cafa5ext_ret_fit "$(dep_of "$SEL")")
fi
if ! skipped final; then
  cpu_res "$CPUS_STACK" "$MEM_STACK" "${TIME_RET_FINAL:-24:00:00}"
  FIN=$(submit_ret cafa5ext_ret_final "$(dep_of "$FIT")")
fi
if [ "$FINAL" = 1 ]; then
  cpu_res "$CPUS_STACK" "$MEM_STACK" "${TIME_STACK_EXT_SCORE:-12:00:00}"
  submit_ret cafa5ext_ret_score "$(dep_of "$FIN")" >/dev/null
fi
echo "adaptive retrieval run $RUN_ID submitted (logs in $LOGDIR):"
column -t -s$'\t' "$JOBS_TSV"
[ "$DRY" != 1 ] || echo "dry run: the sbatch calls are in $FAKE_SBATCH_LOG"
echo "results: reports/cafa5stack_ext/retrieval/ (standalone*.tsv, paired.tsv, decision.json)"
[ "$FINAL" != 1 ] || echo "         reports/cafa5stack_ext/ret_<variant>/cells.tsv once the scoring ran"
