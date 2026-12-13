#!/usr/bin/env bash
# One heterogeneous graph for protein-GO link prediction: which edge types add value? (src/cafa5ctrl/hetero.py, CAFA5CTRL_RUN.md
# section 6). Run on the login node from the repository root, after committing; record `python -m cafa5ctrl.hetero plan` first.
#
#   scripts/slurm/submit_cafa5ctrl_hetero.sh --smoke            # first: one GPU job of minutes, h_none and h_all for 2 epochs
#   scripts/slurm/submit_cafa5ctrl_hetero.sh [--dry-run] [--skip orthologs,h_none,...,h_all_no_annotation,fuse,report]
#
#   cafa5ctrl_het_orthologs   MMseqs2 all-against-all, reciprocal best hits across species (skipped if they exist)   (CPU)
#   cafa5ctrl_het_<variant>   h_none, h_string, h_ortholog, h_interpro, h_annotation, h_all, h_all_no_<edge type>     (GPU)
#   cafa5ctrl_het_fuse        fx_h_all and fx_all_h_all (unweighted means with h_all), after h_all                (CPU, 128 GB)
#   cafa5ctrl_het_report      paired bootstrap of every contrast, after all of the above (afterany)               (CPU, 160 GB)
# The variants with ortholog edges wait for cafa5ctrl_het_orthologs (afterok). Every training job, every fusion and the report
# read the final ground truth once and append a line to reports/cafa5ctrl/final_runs.log.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/config.sh"
cd "$ROOT"
DRY=0 SMOKE=0 SKIP="" RUN_ID=cafa5ctrl_het_$(date +%Y%m%d_%H%M%S)
VARIANTS=(h_none h_string h_ortholog h_interpro h_annotation h_all h_all_no_string h_all_no_ortholog h_all_no_interpro h_all_no_annotation)
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --smoke) SMOKE=1 ;;
    --skip) SKIP=$2; shift ;;
    --run-id) RUN_ID=$2; shift ;;
    -h|--help) sed -n 2,14p "$0"; exit 0 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
  shift
done
skipped() { [[ ",$SKIP," == *",$1,"* ]]; }
if [ "$DRY" != 1 ]; then
  for f in data_cafa5/processed/proteins.parquet data_cafa5/processed/x_prott5.npy data_cafa5/raw/eval/full_evaluation/IA_t0.tsv \
           data_cafa5ext/processed/interpro.npz reports/cafa5/mlp/mlp_prott5_taxon/predictions.tsv \
           reports/cafa5/gnn/gnn_string/predictions.tsv reports/cafa5ctrl/gnn/gnn_empty/predictions.tsv; do
    [ -e "$f" ] || { echo "missing: $f (the frozen CAFA5 track, the K5 InterPro matrix and the gnn_empty control must exist)" >&2; exit 1; }
  done
  ls data_cafa5/raw/string/v11.5/*.protein.links.detailed.v11.5.txt.gz >/dev/null 2>&1 || { echo "no STRING files (scripts/cafa5_string.sh)" >&2; exit 1; }
fi
LOGDIR="logs/$RUN_ID"
. "$HERE/lib.sh"
lib_init "$DRY" 0
R=(); X=()
: "${TIME_CAFA5CTRL_HET:=36:00:00}" "${TIME_CAFA5CTRL_ORTH:=24:00:00}"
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
  gpu_res "02:00:00"; submit7 cafa5ctrl_het_smoke "" >/dev/null
  echo "smoke test submitted (log in $LOGDIR): both variants should print 'smoke test ... ok'"; column -t -s$'\t' "$JOBS_TSV"; exit 0
fi
ORTH=""
if ! skipped orthologs; then
  if [ -e data_cafa5ctrl/orthologs.npz ]; then echo "ortholog edges exist (data_cafa5ctrl/orthologs.npz): not rebuilt"
  else cpu_res "$CPUS_CAFA5CTRL" "$MEM_CAFA5CTRL" "$TIME_CAFA5CTRL_ORTH"; ORTH=$(submit7 cafa5ctrl_het_orthologs ""); fi
fi
J=() ALL=""
for v in "${VARIANTS[@]}"; do
  if skipped "$v"; then continue; fi
  dep=""
  case "$v" in h_ortholog|h_all|h_all_no_string|h_all_no_interpro|h_all_no_annotation) dep=$(dep_of afterok "$ORTH") ;; esac
  gpu_res "$TIME_CAFA5CTRL_HET"; jid=$(submit7 "cafa5ctrl_het_$v" "$dep"); J+=("$jid")
  if [ "$v" = h_all ]; then ALL=$jid; fi
done
if ! skipped fuse; then cpu_res "$CPUS_CAFA5CTRL" "$MEM_CAFA5CTRL" 08:00:00; J+=("$(submit7 cafa5ctrl_het_fuse "$(dep_of afterok "$ALL")")"); fi
if ! skipped report; then cpu_res "$CPUS_CAFA5CTRL" "$MEM_CAFA5CTRL_REVIEW" 24:00:00; submit7 cafa5ctrl_het_report "$(dep_of afterany "${J[@]}")" >/dev/null; fi
echo "heterogeneous-graph run $RUN_ID submitted (logs in $LOGDIR):"; column -t -s$'\t' "$JOBS_TSV"
[ "$DRY" != 1 ] || echo "dry run: the sbatch calls are in $FAKE_SBATCH_LOG"
echo "results: reports/cafa5ctrl/hetero/REPORT.md, edges.tsv, scores.tsv, contrasts.tsv"
