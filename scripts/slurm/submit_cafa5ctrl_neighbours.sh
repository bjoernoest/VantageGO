#!/usr/bin/env bash
# How the GNN uses its neighbours: one hop, attention over single neighbours (E34) and the term-conditioned reranker (E44) of
# src/cafa5ctrl/neighbours.py on Slurm (CAFA5CTRL_RUN.md, section 5). Run on the login node from the repository root, after
# committing; record `python -m cafa5ctrl.neighbours plan` first.
#
#   scripts/slurm/submit_cafa5ctrl_neighbours.sh --smoke             # first: one GPU job of minutes, every variant for 2 epochs
#   scripts/slurm/submit_cafa5ctrl_neighbours.sh [--dry-run] [--skip gnn_1hop,gnn_e34,gnn_rerank,gnn_rerank_blind,gnn_rerank_shuffle,report]
#
#   cafa5ctrl_nbr_gnn_1hop            one message-passing layer instead of two                                     (GPU)
#   cafa5ctrl_nbr_gnn_e34             gnn_att with attention over single neighbours (starts as gnn_att)           (GPU)
#   cafa5ctrl_nbr_gnn_rerank          E44: term-conditioned neighbour attention on the GNN's top 200 terms        (GPU)
#   cafa5ctrl_nbr_gnn_rerank_blind    E44b control: query without the term                                         (GPU)
#   cafa5ctrl_nbr_gnn_rerank_shuffle  E44s control: query with another candidate term                              (GPU)
#   cafa5ctrl_nbr_report              paired bootstrap of every contrast, after all of the above (afterany)        (CPU, 160 GB)
# Every training job and the report read the final ground truth and append a line to reports/cafa5ctrl/final_runs.log.
# gnn_e34 scores every STRING edge in each step: if it runs out of GPU memory, NBR_TRAIN_ARGS="--edge-chunk 1000000".
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/config.sh"
cd "$ROOT"
DRY=0 SMOKE=0 SKIP="" RUN_ID=cafa5ctrl_nbr_$(date +%Y%m%d_%H%M%S)
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --smoke) SMOKE=1 ;;
    --skip) SKIP=$2; shift ;;
    --run-id) RUN_ID=$2; shift ;;
    -h|--help) sed -n 2,18p "$0"; exit 0 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
  shift
done
skipped() { [[ ",$SKIP," == *",$1,"* ]]; }
if [ "$DRY" != 1 ]; then
  for f in data_cafa5/processed/proteins.parquet data_cafa5/processed/x_prott5.npy data_cafa5/raw/eval/full_evaluation/IA_t0.tsv \
           reports/cafa5/gnn/gnn_string/predictions.tsv reports/cafa5ctrl/gnn/gnn_empty/predictions.tsv \
           reports/cafa5ext/gnn/gnn_att/predictions.tsv; do
    [ -e "$f" ] || { echo "missing: $f (the frozen GNN, the gnn_empty control and gnn_att must have run)" >&2; exit 1; }
  done
fi
LOGDIR="logs/$RUN_ID"
. "$HERE/lib.sh"
lib_init "$DRY" 0
R=(); X=()
: "${TIME_CAFA5CTRL_GNN:=24:00:00}" "${TIME_CAFA5CTRL_E34:=36:00:00}"
: "${CPUS_CAFA5CTRL:=16}" "${MEM_CAFA5CTRL_REVIEW:=160G}"
submit7() {  # submit7 <stage> <dependency|""> (resources in R), as submit_cafa5ctrl.sh
  local stage=$1 dep=$2 opts jid
  opts=("${common[@]}" --job-name "gobp-$stage" --output "$LOGDIR/%x_%j.out" "${R[@]}")
  if [ -n "$dep" ]; then opts+=(--dependency "$dep"); fi
  jid=$("$SBATCH_BIN" "${opts[@]}" "$HERE/stage_cafa5ctrl.sbatch" "$stage"); jid=${jid%%;*}
  printf '%s\t%s\t%s\t%s\n' "$stage" "$jid" "${dep:--}" "$(date -Is)" >> "$JOBS_TSV"; echo "$jid"
}
dep_of() { local kind=$1 d="" j; shift; for j in "$@"; do [ -n "$j" ] && d="${d:+$d,}$kind:$j"; done; echo "$d"; }
if [ "$SMOKE" = 1 ]; then
  gpu_res "03:00:00"; submit7 cafa5ctrl_nbr_smoke "" >/dev/null
  echo "smoke test submitted (log in $LOGDIR): every variant should print 'smoke test ok'"; column -t -s$'\t' "$JOBS_TSV"; exit 0
fi
J=()
for v in gnn_1hop gnn_e34 gnn_rerank gnn_rerank_blind gnn_rerank_shuffle; do
  if ! skipped "$v"; then
    case "$v" in gnn_e34) gpu_res "$TIME_CAFA5CTRL_E34" ;; *) gpu_res "$TIME_CAFA5CTRL_GNN" ;; esac
    J+=("$(submit7 "cafa5ctrl_nbr_$v" "")")
  fi
done
if ! skipped report; then
  cpu_res "$CPUS_CAFA5CTRL" "$MEM_CAFA5CTRL_REVIEW" 24:00:00
  submit7 cafa5ctrl_nbr_report "$(dep_of afterany ${J[@]+"${J[@]}"})" >/dev/null
fi
echo "neighbour run $RUN_ID submitted (logs in $LOGDIR):"; column -t -s$'\t' "$JOBS_TSV"
[ "$DRY" != 1 ] || echo "dry run: the sbatch calls are in $FAKE_SBATCH_LOG"
echo "results: reports/cafa5ctrl/neighbours/REPORT.md, models.tsv, contrasts.tsv"
