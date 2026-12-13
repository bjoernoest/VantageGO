#!/usr/bin/env bash
# Explanations of single predictions (src/cafa5stack/extensions/explain.py, CAFA5STACK_EXT_RUN.md section 3.8): which
# neighbours, homologs, components and term-side signals a prediction rests on. Run on the login node from the repository root:
#
#   scripts/slurm/submit_cafa5_explain.sh --smoke             # first: one GPU job of minutes (the GNN smoke run, 2 proteins)
#   scripts/slurm/submit_cafa5_explain.sh [--dry-run] [--skip cases,exact,gnn,zs,stacker,report] [--sample 200] [--top 5]
#       [--proteins P1,P2] [--ref stack_all] [--zs-args "--run-id v3 --seeds 0,1,2 ..."] [--replay] [--no-blast] [--mark-truth]
#
#   cafa5ext_explain_cases    CPU   the cases: --proteins and a seeded sample of evaluation proteins with a STRING network,
#                                   top --top terms per aspect of the --ref predictions (no ground truth)
#   cafa5ext_explain_exact    CPU   label propagation, kNN, MMseqs2 hits (exact parts) and the STRING channels of every edge
#   cafa5ext_explain_gnn      GPU   reruns the frozen cafa5.gnn (3 seeds) and explains each model; saves the weights
#                                   (--replay: loads them instead of training)
#   cafa5ext_explain_zs       GPU   the same for zero_shot --final (default: the frozen v2 options; --zs-args for another run)
#   cafa5ext_explain_stacker  CPU   refits the final stacker models from the saved out-of-fold scores (160 GB), counterfactuals
#   cafa5ext_explain_report   CPU   tables and REPORT.md, after all of the above (afterany); --mark-truth marks the cases in the
#                                   ground truth (the only look, logged in reports/cafa5/final_runs.log)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/config.sh"
cd "$ROOT"
DRY=0 SMOKE=0 SKIP="" RUN_ID=cafa5_explain_$(date +%Y%m%d_%H%M%S)
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --smoke) SMOKE=1 ;;
    --skip) SKIP=$2; shift ;;
    --sample) export EXPLAIN_SAMPLE=$2; shift ;;
    --top) export EXPLAIN_TOP=$2; shift ;;
    --proteins) export EXPLAIN_PROTEINS=$2; shift ;;
    --ref) export EXPLAIN_REF=$2; shift ;;
    --zs-args) export ZS_EXPLAIN_ARGS=$2; shift ;;
    --replay) export EXPLAIN_REPLAY=1 ;;
    --no-blast) export EXPLAIN_BLAST=0 ;;
    --mark-truth) export EXPLAIN_MARK_TRUTH=1 ;;
    -h|--help) sed -n 2,20p "$0"; exit 0 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
  shift
done
skipped() { [[ ",$SKIP," == *",$1,"* ]]; }
if [ "$DRY" != 1 ]; then
  for f in data_cafa5/processed/proteins.parquet data_cafa5/processed/x_prott5.npy data_cafa5/raw/eval/full_evaluation/IA_t0.tsv; do
    [ -e "$f" ] || { echo "missing: $f (the frozen CAFA5 track must have run)" >&2; exit 1; }
  done
  [ -e data_cafa5stack/folds.tsv ] || [ -e data_cafa5stack/folds.tsv.gz ] || { echo "missing data_cafa5stack/folds.tsv(.gz)" >&2; exit 1; }
fi
LOGDIR="logs/$RUN_ID"
. "$HERE/lib.sh"
lib_init "$DRY" 0
R=()
: "${CPUS_STACK:=16}" "${MEM_STACK:=160G}" "${MEM_EXPLAIN:=64G}"
: "${TIME_EXPLAIN_GPU:=24:00:00}" "${TIME_EXPLAIN_CPU:=12:00:00}" "${TIME_EXPLAIN_STACKER:=24:00:00}"
submit_x() {  # submit_x <stage> <dependency|""> (resources in R)
  local stage=$1 dep=$2 opts jid
  opts=("${common[@]}" --job-name "gobp-$stage" --output "$LOGDIR/%x_%j.out" "${R[@]}")
  if [ -n "$dep" ]; then opts+=(--dependency "$dep"); fi
  jid=$("$SBATCH_BIN" "${opts[@]}" "$HERE/stage_cafa5stack_ext.sbatch" "$stage"); jid=${jid%%;*}
  printf '%s\t%s\t%s\t%s\n' "$stage" "$jid" "${dep:--}" "$(date -Is)" >> "$JOBS_TSV"; echo "$jid"
}
dep_of() { local kind=$1 d="" j; shift; for j in "$@"; do [ -n "$j" ] && d="${d:+$d,}$kind:$j"; done; echo "$d"; }
if [ "$SMOKE" = 1 ]; then
  if [ "$DEVICE" = cuda ]; then gpu_res "02:00:00"; else cpu_res "$CPUS_STACK" "$MEM_EXPLAIN" "02:00:00"; fi
  submit_x cafa5ext_explain_gnn_smoke "" >/dev/null
  echo "smoke test submitted (log in $LOGDIR): it should end with 'gnn: ... case rows' and checks near 0"
  column -t -s$'\t' "$JOBS_TSV"; exit 0
fi
CA="" J=()
if ! skipped cases; then
  cpu_res "$CPUS_STACK" "$MEM_EXPLAIN" "04:00:00"; CA=$(submit_x cafa5ext_explain_cases "")
fi
AFTER=$(dep_of afterok "$CA")
if ! skipped exact; then cpu_res "$CPUS_STACK" "$MEM_EXPLAIN" "$TIME_EXPLAIN_CPU"; J+=("$(submit_x cafa5ext_explain_exact "$AFTER")"); fi
for s in gnn zs; do
  if ! skipped "$s"; then
    if [ "$DEVICE" = cuda ]; then gpu_res "$TIME_EXPLAIN_GPU"; else cpu_res "$CPUS_STACK" "$MEM_STACK" "$TIME_EXPLAIN_GPU"; fi
    J+=("$(submit_x "cafa5ext_explain_$s" "$AFTER")")
  fi
done
if ! skipped stacker; then cpu_res "$CPUS_STACK" "$MEM_STACK" "$TIME_EXPLAIN_STACKER"; J+=("$(submit_x cafa5ext_explain_stacker "$AFTER")"); fi
if ! skipped report; then
  cpu_res "$CPUS_STACK" "$MEM_EXPLAIN" "$TIME_EXPLAIN_CPU"
  submit_x cafa5ext_explain_report "$(dep_of afterany "$CA" ${J[@]+"${J[@]}"})" >/dev/null
fi
echo "explanation run $RUN_ID submitted (logs in $LOGDIR):"
column -t -s$'\t' "$JOBS_TSV"
[ "$DRY" != 1 ] || echo "dry run: the sbatch calls are in $FAKE_SBATCH_LOG"
echo "results: reports/cafa5stack_ext/explain/{REPORT.md,summary.tsv,cases.tsv,neighbours.tsv}; raw tables in data_cafa5stack/ext/explain/"
