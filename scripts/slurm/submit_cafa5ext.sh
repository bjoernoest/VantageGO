#!/usr/bin/env bash
# CAFA5 K5 on Slurm: DeepGraphGO and DeepGOZero on the CAFA5 data (CAFA5EXT_RUN.md). Run on the login node (it needs internet for the
# downloads, which are verified there before any job is submitted):
#
#   scripts/slurm/submit_cafa5ext.sh [--dry-run] [--no-download] [--skip interpro,graph,homologs,dgg_all,dgg_clean,dgg_gcn0,dgz,ipr_mlp,gnn_att,compare] [--run-id ID]
#
# First, unless --no-download: scripts/cafa5ext_prep.sh with SKIP=build (InterPro file md5-checked, STRING files, pinned reference repos);
# the frozen CAFA5 track's data (scripts/cafa5_prep.sh) must exist. Then:
#   cafa5ext_interpro  protein2ipr -> processed/interpro.npz and its check (CPU, about an hour)
#   cafa5ext_graph     both STRING networks (all channels / without database + text mining) and their check (CPU)
#   cafa5ext_homologs  MMseqs2 best network homolog of the evaluation proteins without edges, after graph (CPU)
#   cafa5ext_dgg_all   DeepGraphGO, the paper's setting, 3 seeds, after interpro + homologs (GPU)
#   cafa5ext_dgg_clean DeepGraphGO without the GO-derived STRING channels (GPU)
#   cafa5ext_dgg_gcn0  control: the same network with 0 graph layers, i.e. InterPro only (GPU)
#   cafa5ext_dgz       DeepGOZero, trained terms and zero-shot terms from one training (GPU)
#   cafa5ext_ipr_mlp   control: DeepGOZero's network without the axioms (GPU)
#   cafa5ext_gnn_att   the STRING GNN with attention over relations + concat + gate and the linear head, cafa5.gnn's pipeline otherwise (GPU)
#   cafa5ext_compare   reports/cafa5ext/K5_results.{tsv,md} next to the frozen CAFA5 results (CPU)
# Every prediction file is checked before it is scored; every look at the final ground truth is appended to reports/cafa5ext/final_runs.log.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/config.sh"
cd "$ROOT"
DRY=0 DOWNLOAD=1 SKIP="" RUN_ID=cafa5ext_$(date +%Y%m%d_%H%M%S)
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --no-download) DOWNLOAD=0 ;;
    --skip) SKIP=$2; shift ;;
    --run-id) RUN_ID=$2; shift ;;
    -h|--help) sed -n 2,22p "$0"; exit 0 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
  shift
done
skipped() { [[ ",$SKIP," == *",$1,"* ]]; }
if [ "$DOWNLOAD" = 1 ]; then
  if [ "$DRY" = 1 ]; then echo "[dry] would run: SKIP=build scripts/cafa5ext_prep.sh"
  else SKIP="${PREP_SKIP:-} build" bash "$ROOT/scripts/cafa5ext_prep.sh" || { echo "the K5 downloads or checks failed: nothing submitted" >&2; exit 1; }; fi
fi
[ -e data_cafa5/processed/proteins.parquet ] || [ "$DRY" = 1 ] || { echo "missing: data_cafa5/processed (run scripts/cafa5_prep.sh first)" >&2; exit 1; }
LOGDIR="logs/$RUN_ID"
. "$HERE/lib.sh"
lib_init "$DRY" 0
R=(); X=()
: "${TIME_CAFA5EXT_DGG:=24:00:00}" "${TIME_CAFA5EXT_DGZ:=48:00:00}" "${TIME_CAFA5EXT_GNN:=24:00:00}" "${TIME_CAFA5EXT_HOMOLOGS:=24:00:00}"
: "${CPUS_CAFA5EXT:=16}" "${MEM_CAFA5EXT:=128G}"
submit5x() {  # submit5x <stage> <dependency|""> (resources in R), like lib.sh's submit but with the K5 job script
  local stage=$1 dep=$2 opts jid
  opts=("${common[@]}" --job-name "gobp-$stage" --output "$LOGDIR/%x_%j.out" "${R[@]}")
  if [ -n "$dep" ]; then opts+=(--dependency "$dep"); fi
  jid=$("$SBATCH_BIN" "${opts[@]}" "$HERE/stage_cafa5ext.sbatch" "$stage"); jid=${jid%%;*}
  printf '%s\t%s\t%s\t%s\n' "$stage" "$jid" "${dep:--}" "$(date -Is)" >> "$JOBS_TSV"; echo "$jid"
}
dep_of() { local d=""; for j in "$@"; do [ -n "$j" ] && d="${d:+$d,}afterok:$j"; done; echo "$d"; }
IPR=""; if ! skipped interpro; then cpu_res 8 64G 12:00:00; IPR=$(submit5x cafa5ext_interpro ""); fi
GR="";  if ! skipped graph; then cpu_res "$CPUS_CAFA5EXT" "$MEM_CAFA5EXT" 08:00:00; GR=$(submit5x cafa5ext_graph ""); fi
HOM=""; if ! skipped homologs; then cpu_res "$CPUS_CAFA5EXT" 64G "$TIME_CAFA5EXT_HOMOLOGS"; HOM=$(submit5x cafa5ext_homologs "$(dep_of "$GR")"); fi
# the homolog step is optional (without mmseqs, DeepGraphGO predicts unconnected proteins from their own InterPro vector and says so):
# afterany, so a failed homolog job does not stop the DeepGraphGO runs
DNET="$(dep_of "$IPR" "$GR")"; [ -n "$HOM" ] && DNET="${DNET:+$DNET,}afterany:$HOM"
J=()
if ! skipped dgg_all;   then gpu_res "$TIME_CAFA5EXT_DGG"; J+=("$(submit5x cafa5ext_dgg_all "$DNET")"); fi
if ! skipped dgg_clean; then gpu_res "$TIME_CAFA5EXT_DGG"; J+=("$(submit5x cafa5ext_dgg_clean "$DNET")"); fi
if ! skipped dgg_gcn0;  then gpu_res "$TIME_CAFA5EXT_DGG"; J+=("$(submit5x cafa5ext_dgg_gcn0 "$(dep_of "$IPR" "$GR")")"); fi
if ! skipped dgz;       then gpu_res "$TIME_CAFA5EXT_DGZ"; J+=("$(submit5x cafa5ext_dgz "$(dep_of "$IPR")")"); fi
if ! skipped ipr_mlp;   then gpu_res "$TIME_CAFA5EXT_DGZ"; J+=("$(submit5x cafa5ext_ipr_mlp "$(dep_of "$IPR")")"); fi
# the GNN with attention + concat + gate and the linear head: the frozen cafa5.gnn pipeline with another network; needs only the frozen track's data
if ! skipped gnn_att;   then gpu_res "$TIME_CAFA5EXT_GNN"; J+=("$(submit5x cafa5ext_gnn_att "")"); fi
if ! skipped compare;   then cpu_res 4 16G 01:00:00; submit5x cafa5ext_compare "$(dep_of "${J[@]}")" >/dev/null; fi
echo "CAFA5 K5 run $RUN_ID submitted (logs in $LOGDIR):"; column -t -s$'\t' "$JOBS_TSV"
[ "$DRY" != 1 ] || echo "dry run: the sbatch calls are in $FAKE_SBATCH_LOG"
echo "results: reports/cafa5ext/K5_results.md"
