#!/usr/bin/env bash
# CAFA5 K4 (stacker) and K6 (report) on Slurm. Run on the login node after the frozen CAFA5 runs (scripts/slurm/submit_cafa5.sh: embeddings, MLP,
# network, GNN predictions of the evaluation proteins) and, for the report, after submit_cafa5ext.sh:
#
#   scripts/slurm/submit_cafa5stack.sh [--dry-run] [--skip folds,oof,targets,fit] [--components mlp,knn,blast,net,gnn] [--folds 5]
#                                     [--with-final] [--run-id ID]
#
#   cafa5stack_folds          MMseqs2 clusters of the training proteins -> 5 homology-grouped folds and the sample of 40,000 proteins (CPU)
#   cafa5stack_oof_<c>_<f>    out-of-fold scores of component c for fold f (GPU for mlp and gnn, CPU for knn / blast / net); one job each
#   cafa5stack_targets        knn and MMseqs2 scores of the evaluation proteins and the frozen components' predictions, as sparse files (CPU)
#   cafa5stack_fit            leave-one-fold-out check, the decision per aspect, the final model, prediction files stack / stack_all (CPU)
#   --with-final adds, after fit:
#   cafa5stack_score          the evaluator on the final ground truth for stack and stack_all (ONE logged look, reports/cafa5/final_runs.log)
#   cafa5stack_report         reports/cafa5/REPORT.md with intervals, paired differences and the network gain
# Nothing here changes the frozen CAFA5 results; the GNN fold runs are the frozen cafa5.gnn on hidden labels (3 seeds -> 1 seed per fold by default).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/config.sh"
cd "$ROOT"
DRY=0 SKIP="" COMPONENTS="mlp,knn,blast,net,gnn" K=5 FINAL=0 RUN_ID=cafa5stack_$(date +%Y%m%d_%H%M%S)
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --skip) SKIP=$2; shift ;;
    --components) COMPONENTS=$2; shift ;;
    --folds) K=$2; shift ;;
    --with-final) FINAL=1 ;;
    --run-id) RUN_ID=$2; shift ;;
    -h|--help) sed -n 2,19p "$0"; exit 0 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
  shift
done
skipped() { [[ ",$SKIP," == *",$1,"* ]]; }
[ -e data_cafa5/processed/proteins.parquet ] || [ "$DRY" = 1 ] || { echo "missing: data_cafa5/processed (run scripts/cafa5_prep.sh first)" >&2; exit 1; }
LOGDIR="logs/$RUN_ID"
. "$HERE/lib.sh"
lib_init "$DRY" 0
R=(); X=()
: "${TIME_STACK_GNN:=24:00:00}" "${TIME_STACK_MLP:=04:00:00}" "${TIME_STACK_BLAST:=12:00:00}" "${TIME_STACK_NET:=06:00:00}" "${TIME_STACK_FIT:=24:00:00}"
: "${CPUS_STACK:=16}" "${MEM_STACK:=160G}"
submit5s() {  # submit5s <stage> <dependency|""> (resources in R)
  local stage=$1 dep=$2 opts jid
  opts=("${common[@]}" --job-name "gobp-$stage" --output "$LOGDIR/%x_%j.out" "${R[@]}")
  if [ -n "$dep" ]; then opts+=(--dependency "$dep"); fi
  jid=$("$SBATCH_BIN" "${opts[@]}" "$HERE/stage_cafa5stack.sbatch" "$stage"); jid=${jid%%;*}
  printf '%s\t%s\t%s\t%s\n' "$stage" "$jid" "${dep:--}" "$(date -Is)" >> "$JOBS_TSV"; echo "$jid"
}
dep_of() { local d=""; for j in "$@"; do [ -n "$j" ] && d="${d:+$d,}afterok:$j"; done; echo "$d"; }
FO=""; if ! skipped folds; then cpu_res "$CPUS_STACK" "$MEM_STACK" 12:00:00; FO=$(submit5s cafa5stack_folds ""); fi
OOFJ=()
if ! skipped oof; then
  for c in ${COMPONENTS//,/ }; do
    for ((f = 0; f < K; f++)); do
      case "$c" in
        mlp)  gpu_res "$TIME_STACK_MLP" ;;
        gnn|gnn_go) gpu_res "$TIME_STACK_GNN" ;;
        blast) cpu_res "$CPUS_STACK" "$MEM_STACK" "$TIME_STACK_BLAST" ;;
        *) cpu_res "$CPUS_STACK" "$MEM_STACK" "$TIME_STACK_NET" ;;
      esac
      OOFJ+=("$(submit5s "cafa5stack_oof_${c}_${f}" "$(dep_of "$FO")")")
    done
  done
fi
# targets waits for folds: it reads data_cafa5stack/folds.tsv (cafa5stack.oof.load_ctx)
TG=""; if ! skipped targets; then cpu_res "$CPUS_STACK" "$MEM_STACK" 12:00:00; TG=$(submit5s cafa5stack_targets "$(dep_of "$FO")"); fi
FIT=""; if ! skipped fit; then cpu_res "$CPUS_STACK" "$MEM_STACK" "$TIME_STACK_FIT"; FIT=$(submit5s cafa5stack_fit "$(dep_of "${OOFJ[@]}" "$TG")"); fi
if [ "$FINAL" = 1 ]; then
  cpu_res "$CPUS_STACK" "$MEM_STACK" 06:00:00; SC=$(submit5s cafa5stack_score "$(dep_of "$FIT")")
  cpu_res "$CPUS_STACK" "$MEM_STACK" 12:00:00; submit5s cafa5stack_report "$(dep_of "$SC")" >/dev/null
fi
echo "CAFA5 K4/K6 run $RUN_ID submitted (logs in $LOGDIR):"; column -t -s$'\t' "$JOBS_TSV"
[ "$DRY" != 1 ] || echo "dry run: the sbatch calls are in $FAKE_SBATCH_LOG"
echo "results: reports/cafa5stack/internal.tsv, internal_paired.tsv, use_stack.tsv; with --with-final: reports/cafa5stack/*/cells.tsv and reports/cafa5/REPORT.md"
