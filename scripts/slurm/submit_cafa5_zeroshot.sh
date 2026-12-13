#!/usr/bin/env bash
# The zero-shot link predictor (src/cafa5stack/extensions/zero_shot.py) on the CAFA5 evaluation proteins, scored once, then
# the paper analyses that include it. Run on the login node from the repository root:
#
#   scripts/slurm/submit_cafa5_zeroshot.sh [--dry-run] [--zs-run-id v2] [--skip final,score,paper]
#
#   cafa5ext_zs_final   GPU   trains the frozen configuration (run id v2: the one of the out-of-fold results) on every
#                             training protein and writes reports/cafa5stack_ext/zero_shot_<id>/predictions.tsv
#                             (calibrated scores, the CAFA rule: propagated, top 500 per protein and aspect). No ground truth.
#   cafa5ext_zs_score   CPU   ONE look at the final ground truth with the official evaluator (cafa5.evaluate), logged in
#                             reports/cafa5/final_runs.log -> reports/cafa5stack_ext/zero_shot_<id>/cells.tsv,
#                             extension_results.tsv
#   cafa5ext_zs_paper   CPU   paper_data.py (report step: bootstrap intervals and the contrasts with the fixed-list and the
#                             GO-node GNN; cached models are not rescored), paper_vocab.py (ground truth outside the fixed
#                             term list, AP on unseen terms), make_thesis_tables.py, make_paper.py. Each logs its look.
#
# Each job waits for the one before (afterok). --skip final reuses an existing prediction file; --skip paper stops after
# the score. The configuration is that of the out-of-fold run (ZSConfig defaults, seed 0), fixed before any of this runs.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/config.sh"
cd "$ROOT"
DRY=0 SKIP="" ZS_RUN_ID=v2 RUN_ID=cafa5_zeroshot_$(date +%Y%m%d_%H%M%S)
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --zs-run-id) ZS_RUN_ID=$2; shift ;;
    --skip) SKIP=$2; shift ;;
    -h|--help) sed -n 2,20p "$0"; exit 0 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
  shift
done
export ZS_RUN_ID
skipped() { [[ ",$SKIP," == *",$1,"* ]]; }
PRED="reports/cafa5stack_ext/zero_shot_${ZS_RUN_ID}/predictions.tsv"
[ -e data_cafa5/processed/proteins.parquet ] || [ "$DRY" = 1 ] || { echo "missing CAFA5 data: run scripts/cafa5_prep.sh first" >&2; exit 1; }
[ -e data_cafa5stack/folds.tsv ] || [ -e data_cafa5stack/folds.tsv.gz ] || [ "$DRY" = 1 ] || { echo "missing data_cafa5stack/folds.tsv(.gz) (the stacker folds; zero_shot.py loads them)" >&2; exit 1; }
if skipped final && [ "$DRY" != 1 ] && [ ! -e "$PRED" ]; then echo "--skip final, but $PRED does not exist" >&2; exit 1; fi
LOGDIR="logs/$RUN_ID"
. "$HERE/lib.sh"
lib_init "$DRY" 0
R=()
: "${CPUS_STACK:=16}" "${MEM_STACK:=160G}"
submit_zs() {  # submit_zs <stage> <dependency|"">
  local stage=$1 dep=$2 opts jid
  opts=("${common[@]}" --job-name "gobp-$stage" --output "$LOGDIR/%x_%j.out" "${R[@]}")
  if [ -n "$dep" ]; then opts+=(--dependency "$dep" --kill-on-invalid-dep=yes); fi
  jid=$("$SBATCH_BIN" "${opts[@]}" "$HERE/stage_cafa5stack_ext.sbatch" "$stage"); jid=${jid%%;*}
  printf '%s\t%s\t%s\t%s\n' "$stage" "$jid" "${dep:--}" "$(date -Is)" >> "$JOBS_TSV"; echo "$jid"
}
after() { [ -n "$1" ] && echo "afterok:$1" || echo ""; }
FIN="" SC=""
if ! skipped final; then
  if [ "$DEVICE" = cuda ]; then gpu_res "${TIME_STACK_ZS:-16:00:00}"; else cpu_res "$CPUS_STACK" "$MEM_STACK" "${TIME_STACK_ZS:-16:00:00}"; fi
  FIN=$(submit_zs cafa5ext_zs_final "")
fi
if ! skipped score; then
  cpu_res "$CPUS_STACK" "$MEM_STACK" "${TIME_STACK_EXT_SCORE:-12:00:00}"
  SC=$(submit_zs cafa5ext_zs_score "$(after "$FIN")")
fi
if ! skipped paper; then
  cpu_res "$CPUS_STACK" "$MEM_STACK" "24:00:00"
  submit_zs cafa5ext_zs_paper "$(after "${SC:-$FIN}")" >/dev/null
fi
echo "zero-shot run $RUN_ID (model zero_shot_$ZS_RUN_ID) submitted (logs in $LOGDIR):"
column -t -s$'\t' "$JOBS_TSV"
[ "$DRY" != 1 ] || echo "dry run: the sbatch calls are in $FAKE_SBATCH_LOG"
echo "results: $PRED, reports/cafa5stack_ext/zero_shot_${ZS_RUN_ID}/cells.tsv, reports/cafa5/paper_data/vocab_*.tsv,"
echo "         reports/cafa5/report_*.tsv; then git add reports/cafa5 reports/cafa5stack_ext paper_cafa5/figures paper_cafa5/tables"
