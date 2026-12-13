#!/usr/bin/env bash
# Is the GNN's lead architecture? The ladder and fusions of src/cafa5ctrl/arch.py on Slurm (CAFA5CTRL_RUN.md, section 4).
# Run on the login node from the repository root, after committing; record `python -m cafa5ctrl.arch plan` first.
#
#   scripts/slurm/submit_cafa5ctrl_arch.sh --smoke             # first: one GPU job of minutes, the joint variants for 2 epochs
#   scripts/slurm/submit_cafa5ctrl_arch.sh [--dry-run] [--skip mlp_prior,joint_mlp,joint_res0,joint_mlp_noprior,fuse,report]
#
#   cafa5ctrl_arch_mlp_prior          a1: the frozen MLP with the output bias at the log prior                    (GPU)
#   cafa5ctrl_arch_joint_mlp          a2: one model for three aspects, the GNN's training loop, MLP trunk         (GPU)
#   cafa5ctrl_arch_joint_res0         a3: as a2 with the GNN's 512-d input layer, no residual layers               (GPU)
#   cafa5ctrl_arch_joint_mlp_noprior  a2 without the prior                                                         (GPU)
#   cafa5ctrl_arch_fuse               ten mean fusions with the MLP or the GNN without edges (no training)        (CPU, 128 GB)
#   cafa5ctrl_arch_report             paired bootstrap of every contrast, after all of the above (afterany)       (CPU, 160 GB)
# Every training job, every fusion and the report read the final ground truth and append a line to reports/cafa5ctrl/final_runs.log.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/config.sh"
cd "$ROOT"
DRY=0 SMOKE=0 SKIP="" RUN_ID=cafa5ctrl_arch_$(date +%Y%m%d_%H%M%S)
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --smoke) SMOKE=1 ;;
    --skip) SKIP=$2; shift ;;
    --run-id) RUN_ID=$2; shift ;;
    -h|--help) sed -n 2,16p "$0"; exit 0 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
  shift
done
skipped() { [[ ",$SKIP," == *",$1,"* ]]; }
if [ "$DRY" != 1 ]; then
  for f in data_cafa5/processed/proteins.parquet data_cafa5/processed/x_prott5.npy data_cafa5/raw/eval/full_evaluation/IA_t0.tsv \
           reports/cafa5/mlp/mlp_prott5_taxon/predictions.tsv reports/cafa5/gnn/gnn_string/predictions.tsv \
           reports/cafa5ctrl/gnn/gnn_empty/predictions.tsv; do
    [ -e "$f" ] || { echo "missing: $f (the frozen CAFA5 track and the gnn_empty control must have run)" >&2; exit 1; }
  done
fi
LOGDIR="logs/$RUN_ID"
. "$HERE/lib.sh"
lib_init "$DRY" 0
R=(); X=()
: "${TIME_CAFA5CTRL_GNN:=24:00:00}" "${TIME_CAFA5CTRL_MLP:=12:00:00}"
: "${CPUS_CAFA5CTRL:=16}" "${MEM_CAFA5CTRL:=128G}" "${MEM_CAFA5CTRL_REVIEW:=160G}"
submit7() {  # submit7 <stage> <dependency|""> (resources in R), as submit_cafa5ctrl.sh
  local stage=$1 dep=$2 opts jid
  opts=("${common[@]}" --job-name "gobp-$stage" --output "$LOGDIR/%x_%j.out" "${R[@]}")
  if [ -n "$dep" ]; then opts+=(--dependency "$dep"); fi
  jid=$("$SBATCH_BIN" "${opts[@]}" "$HERE/stage_cafa5ctrl.sbatch" "$stage"); jid=${jid%%;*}
  printf '%s\t%s\t%s\t%s\n' "$stage" "$jid" "${dep:--}" "$(date -Is)" >> "$JOBS_TSV"; echo "$jid"
}
dep_of() { local kind=$1 d="" j; shift; for j in "$@"; do [ -n "$j" ] && d="${d:+$d,}$kind:$j"; done; echo "$d"; }
if [ "$SMOKE" = 1 ]; then
  gpu_res "02:00:00"; submit7 cafa5ctrl_arch_smoke "" >/dev/null
  echo "smoke test submitted (log in $LOGDIR): every variant should print 'smoke test ok'"; column -t -s$'\t' "$JOBS_TSV"; exit 0
fi
J=()
for v in mlp_prior joint_mlp joint_res0 joint_mlp_noprior; do
  if ! skipped "$v"; then
    case "$v" in mlp_*) gpu_res "$TIME_CAFA5CTRL_MLP" ;; *) gpu_res "$TIME_CAFA5CTRL_GNN" ;; esac
    J+=("$(submit7 "cafa5ctrl_arch_$v" "")")
  fi
done
if ! skipped fuse; then cpu_res "$CPUS_CAFA5CTRL" "$MEM_CAFA5CTRL" 08:00:00; J+=("$(submit7 cafa5ctrl_arch_fuse "")"); fi
if ! skipped report; then cpu_res "$CPUS_CAFA5CTRL" "$MEM_CAFA5CTRL_REVIEW" 24:00:00; submit7 cafa5ctrl_arch_report "$(dep_of afterany "${J[@]}")" >/dev/null; fi
echo "architecture ladder run $RUN_ID submitted (logs in $LOGDIR):"; column -t -s$'\t' "$JOBS_TSV"
[ "$DRY" != 1 ] || echo "dry run: the sbatch calls are in $FAKE_SBATCH_LOG"
echo "results: reports/cafa5ctrl/arch/REPORT.md, ladder.tsv, contrasts.tsv"
