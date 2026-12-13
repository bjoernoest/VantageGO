#!/usr/bin/env bash
# K7 on Slurm: the controls of the referee report (CAFA5CTRL_RUN.md). Run on the login node from the repository root:
#
#   scripts/slurm/submit_cafa5ctrl.sh --smoke                 # first: one GPU job of minutes, every variant for 2 epochs on one species
#   scripts/slurm/submit_cafa5ctrl.sh [--dry-run] [--with-esm] [--skip graphs,ref,empty,rewired,clean,randrm,noprof,nolabel,mlp,review]
#
#   cafa5ctrl_graphs        every graph variant once; checks the rebuilt graph against the frozen one; graph_variants.tsv   (CPU)
#   cafa5ctrl_gnn_ref       the frozen GNN again, per-seed files kept (seed spread, run-to-run)                              (GPU)
#   cafa5ctrl_gnn_empty     same architecture and training, no edges                       ref - empty: what the graph adds (GPU)
#   cafa5ctrl_gnn_rewired   both graphs rewired, every protein's degree kept               ref - rewired: who, not how many (GPU)
#   cafa5ctrl_gnn_clean     STRING without the database and text-mining channels          ref - clean                      (GPU)
#   cafa5ctrl_gnn_randrm    as many random edges removed per genome as clean removes       randrm - clean: which edges      (GPU)
#   cafa5ctrl_gnn_noprof    without the shared-partner relation                                                             (GPU)
#   cafa5ctrl_gnn_nolabel   without the neighbour-label term                                                                (GPU)
#   cafa5ctrl_mlp_ref       the frozen MLP again, per-seed files kept                                                       (GPU)
#   with --with-esm: cafa5ctrl_esm_embed (ESM-2 650M of all proteins), then cafa5ctrl_esm_mlp and cafa5ctrl_esm_gnn on it (GPU);
#                    the weights are downloaded here first (needs internet)
#   cafa5ctrl_review        paper_cafa5/paper_review.py, every heavy step, after all of the above (afterany)                 (CPU, 160 GB)
# The GNN jobs wait for cafa5ctrl_graphs (afterok): if the rebuilt graph differs from the frozen one, no control runs.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/config.sh"
cd "$ROOT"
DRY=0 SMOKE=0 ESM=0 SKIP="" RUN_ID=cafa5ctrl_$(date +%Y%m%d_%H%M%S)
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --smoke) SMOKE=1 ;;
    --with-esm) ESM=1 ;;
    --skip) SKIP=$2; shift ;;
    --run-id) RUN_ID=$2; shift ;;
    -h|--help) sed -n 2,22p "$0"; exit 0 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
  shift
done
skipped() { [[ ",$SKIP," == *",$1,"* ]]; }
if [ "$DRY" != 1 ]; then
  for f in data_cafa5/processed/proteins.parquet data_cafa5/processed/x_prott5.npy data_cafa5/raw/eval/full_evaluation/IA_t0.tsv; do
    [ -e "$f" ] || { echo "missing: $f (the frozen CAFA5 track must have run)" >&2; exit 1; }
  done
  ls data_cafa5/raw/string/v11.5/*.protein.links.detailed.v11.5.txt.gz >/dev/null 2>&1 || { echo "no STRING files (scripts/cafa5_string.sh)" >&2; exit 1; }
fi
LOGDIR="logs/$RUN_ID"
. "$HERE/lib.sh"
lib_init "$DRY" 0
R=(); X=()
: "${TIME_CAFA5CTRL_GNN:=24:00:00}" "${TIME_CAFA5CTRL_MLP:=12:00:00}" "${TIME_CAFA5CTRL_ESM:=24:00:00}"
: "${CPUS_CAFA5CTRL:=16}" "${MEM_CAFA5CTRL:=128G}" "${MEM_CAFA5CTRL_REVIEW:=160G}"
submit7() {  # submit7 <stage> <dependency|""> (resources in R), like lib.sh's submit with the K7 job script
  local stage=$1 dep=$2 opts jid
  opts=("${common[@]}" --job-name "gobp-$stage" --output "$LOGDIR/%x_%j.out" "${R[@]}")
  if [ -n "$dep" ]; then opts+=(--dependency "$dep"); fi
  jid=$("$SBATCH_BIN" "${opts[@]}" "$HERE/stage_cafa5ctrl.sbatch" "$stage"); jid=${jid%%;*}
  printf '%s\t%s\t%s\t%s\n' "$stage" "$jid" "${dep:--}" "$(date -Is)" >> "$JOBS_TSV"; echo "$jid"
}
dep_of() { local kind=$1 d="" j; shift; for j in "$@"; do [ -n "$j" ] && d="${d:+$d,}$kind:$j"; done; echo "$d"; }
if [ "$SMOKE" = 1 ]; then
  gpu_res "02:00:00"; submit7 cafa5ctrl_smoke "" >/dev/null
  echo "smoke test submitted (log in $LOGDIR): every variant should print 'smoke test ok'"; column -t -s$'\t' "$JOBS_TSV"; exit 0
fi
GR=""; if ! skipped graphs; then cpu_res "$CPUS_CAFA5CTRL" "$MEM_CAFA5CTRL" 08:00:00; GR=$(submit7 cafa5ctrl_graphs ""); fi
J=()
for v in ref empty rewired clean randrm noprof nolabel; do
  if ! skipped "$v"; then gpu_res "$TIME_CAFA5CTRL_GNN"; J+=("$(submit7 "cafa5ctrl_gnn_$v" "$(dep_of afterok "$GR")")"); fi
done
if ! skipped mlp; then gpu_res "$TIME_CAFA5CTRL_MLP"; J+=("$(submit7 cafa5ctrl_mlp_ref "")"); fi
if [ "$ESM" = 1 ]; then
  if [ "$DRY" = 1 ]; then echo "[dry] would run: ${GOBP_PY:-python} -m cafa5ctrl.esm download"
  else PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}" "${GOBP_PY:-python}" -m cafa5ctrl.esm download || { echo "ESM-2 download failed: nothing submitted for it" >&2; ESM=0; }; fi
fi
if [ "$ESM" = 1 ]; then
  gpu_res "$TIME_CAFA5CTRL_ESM"; EMB=$(submit7 cafa5ctrl_esm_embed "")
  gpu_res "$TIME_CAFA5CTRL_MLP"; J+=("$(submit7 cafa5ctrl_esm_mlp "$(dep_of afterok "$EMB")")")
  gpu_res "$TIME_CAFA5CTRL_GNN"; J+=("$(submit7 cafa5ctrl_esm_gnn "$(dep_of afterok "$EMB" "$GR")")")
fi
if ! skipped review; then cpu_res "$CPUS_CAFA5CTRL" "$MEM_CAFA5CTRL_REVIEW" 24:00:00; submit7 cafa5ctrl_review "$(dep_of afterany "${J[@]}")" >/dev/null; fi
echo "CAFA5 K7 run $RUN_ID submitted (logs in $LOGDIR):"; column -t -s$'\t' "$JOBS_TSV"
[ "$DRY" != 1 ] || echo "dry run: the sbatch calls are in $FAKE_SBATCH_LOG"
echo "results: reports/cafa5ctrl/graph_variants.tsv, reports/cafa5ctrl/gnn/*/cells.tsv, reports/cafa5/review/REVIEW.md"
