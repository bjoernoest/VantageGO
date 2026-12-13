#!/usr/bin/env bash
# MF/CC profile as features of the BP stacker (src/cafa5stack/extensions/cross_aspect.py; CAFA5STACK_EXT_RUN.md section 3.11).
# Run on the login node from the repository root, after the frozen stacker (its OOF matrices and evaluation-protein targets):
#
#   scripts/slurm/submit_cafa5_cross_aspect.sh [--dry-run] [--folds 5] [--skip features,fit,final] [--with-final]
#
#   cafa5ext_xasp_<f>       CPU   one fold: MF->BP and CC->BP association maps from the other folds, features of xpred / xknown
#   cafa5ext_xasp_targets   CPU   the same for the evaluation proteins (maps from all training proteins)
#   cafa5ext_xasp_fit       CPU   BP stacker A/B on the same folds (base / xpred / xknown) -> reports/cafa5stack_ext/cross_aspect/
#                                 paired.tsv, paired_by_group.tsv, decision.json
#   cafa5ext_xasp_final     CPU   evaluation-protein predictions of the three variants (no ground truth)
#   --with-final adds
#   cafa5ext_xasp_score     CPU   ONE logged look per variant decision.json names, plus base. Exit 1 (nothing scored, nothing
#                                 logged) if no variant passed the rule.
#   cafa5ext_paper_report   CPU   paper_data.py report: paired intervals of the scored variants against base (LK BPO decides)
#
# Nothing here reads the final ground truth except the last two jobs. Every job waits for the ones before (afterok).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/config.sh"
cd "$ROOT"
DRY=0 SKIP="" K=5 FINAL=0 RUN_ID=cafa5_xasp_$(date +%Y%m%d_%H%M%S)
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --folds) K=$2; shift ;;
    --skip) SKIP=$2; shift ;;
    --with-final) FINAL=1 ;;
    -h|--help) sed -n 2,18p "$0"; exit 0 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
  shift
done
skipped() { [[ ",$SKIP," == *",$1,"* ]]; }
if [ "$DRY" != 1 ]; then
  [ -e data_cafa5/processed/proteins.parquet ] || { echo "missing CAFA5 data: run scripts/cafa5_prep.sh first" >&2; exit 1; }
  [ -e data_cafa5stack/folds.tsv ] || [ -e data_cafa5stack/folds.tsv.gz ] || { echo "missing data_cafa5stack/folds.tsv(.gz)" >&2; exit 1; }
  [ -e data_cafa5stack/oof/rows_fold0.txt ] || { echo "missing the frozen stacker OOF matrices (scripts/slurm/submit_cafa5stack.sh)" >&2; exit 1; }
  [ -e data_cafa5stack/targets/rows.txt ] || { echo "missing data_cafa5stack/targets (cafa5stack.run targets)" >&2; exit 1; }
fi
LOGDIR="logs/$RUN_ID"
. "$HERE/lib.sh"
lib_init "$DRY" 0
R=()
: "${CPUS_STACK:=16}" "${MEM_STACK:=160G}" "${MEM_XASP_FOLD:=96G}"
submit_x() {  # submit_x <stage> <dependency|"">
  local stage=$1 dep=$2 opts jid
  opts=("${common[@]}" --job-name "gobp-$stage" --output "$LOGDIR/%x_%j.out" "${R[@]}")
  if [ -n "$dep" ]; then opts+=(--dependency "$dep" --kill-on-invalid-dep=yes); fi
  jid=$("$SBATCH_BIN" "${opts[@]}" "$HERE/stage_cafa5stack_ext.sbatch" "$stage"); jid=${jid%%;*}
  printf '%s\t%s\t%s\t%s\n' "$stage" "$jid" "${dep:--}" "$(date -Is)" >> "$JOBS_TSV"; echo "$jid"
}
dep_of() { local d=""; for j in "$@"; do [ -n "$j" ] && d="${d:+$d,}afterok:$j"; done; echo "$d"; }
FEATJ=() FIT="" FIN="" SC=""
if ! skipped features; then
  for ((f = 0; f < K; f++)); do
    cpu_res "$CPUS_STACK" "$MEM_XASP_FOLD" "${TIME_XASP_FOLD:-08:00:00}"
    FEATJ+=("$(submit_x "cafa5ext_xasp_$f" "")")
  done
  cpu_res "$CPUS_STACK" "$MEM_STACK" "${TIME_XASP_FOLD:-08:00:00}"
  FEATJ+=("$(submit_x cafa5ext_xasp_targets "")")
fi
if ! skipped fit; then
  cpu_res "$CPUS_STACK" "$MEM_STACK" "${TIME_XASP_FIT:-24:00:00}"
  FIT=$(submit_x cafa5ext_xasp_fit "$(dep_of "${FEATJ[@]}")")
fi
if ! skipped final; then
  cpu_res "$CPUS_STACK" "$MEM_STACK" "${TIME_XASP_FINAL:-24:00:00}"
  FIN=$(submit_x cafa5ext_xasp_final "$(dep_of "$FIT" "${FEATJ[@]}")")
fi
if [ "$FINAL" = 1 ]; then
  cpu_res "$CPUS_STACK" "$MEM_STACK" "${TIME_STACK_EXT_SCORE:-12:00:00}"
  SC=$(submit_x cafa5ext_xasp_score "$(dep_of "$FIN")")
  cpu_res "$CPUS_STACK" "$MEM_STACK" "24:00:00"
  submit_x cafa5ext_paper_report "$(dep_of "$SC")" >/dev/null
fi
echo "cross-aspect run $RUN_ID submitted (logs in $LOGDIR):"
column -t -s$'\t' "$JOBS_TSV"
[ "$DRY" != 1 ] || echo "dry run: the sbatch calls are in $FAKE_SBATCH_LOG"
echo "results: reports/cafa5stack_ext/cross_aspect/ (paired.tsv, paired_by_group.tsv, decision.json)"
[ "$FINAL" != 1 ] || echo "         reports/cafa5stack_ext/xasp_<variant>/cells.tsv, reports/cafa5/paper_data/paired_all.tsv once scored"
