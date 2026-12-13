#!/usr/bin/env bash
# K8: the heterogeneous knowledge-graph GNN on CAFA5 (src/cafa5het, CAFA5HET_RUN.md). Run on the login node from the repository
# root, after committing:
#
#   scripts/slurm/submit_cafa5het.sh --stats                  # first: CPU job of minutes, every edge set and its coverage
#   scripts/slurm/submit_cafa5het.sh --smoke                  # then: GPU job of minutes (5000 proteins, 2 epochs, nothing scored)
#   scripts/slurm/submit_cafa5het.sh [--dry-run] [--variants het_full,het_noev,het_noexp,het_noipr,het_base,het_knn,
#                                     het_channels,het_channels_clean,het_channels_topk,het_channels_att,het_homology,het_all]
#                                    [--rebuild-homology] [--homology-job JOBID]   (JOBID: a search submitted by an earlier call)
#                                    [--partition debug] [--gres gpu:1] [--skip report] [--per-aspect [--skip joint]]
#
#   cafa5het_stats         CPU   builds the edges, writes reports/cafa5het/stats/edge_stats.json (no ground truth)
#   cafa5het_homology      CPU   all-against-all MMseqs2 search (once; when het_homology / het_all are submitted and the hits are
#                                missing, or with --rebuild-homology); the variants that need it wait for it
#   cafa5het_smoke         GPU   every code path on one species; prints 'smoke test ok' and the peak GPU memory
#   cafa5het_<variant>     GPU   3 seeds, scored once, fused (fuse_het, fuse_all_het) and scored once each
#   cafa5het_<variant>__<A> GPU  (--per-aspect) the same variant trained for aspect A alone, 3 jobs per variant ...
#   cafa5het_merge__<variant> CPU ... merged into <variant>_split, scored once and fused (next to the joint <variant>)
#   cafa5het_report        CPU   reports/cafa5het/RESULTS.md, after all variants (afterany)
#
# GPU: the site default (A30, 24 GB) unless --partition / --gres say otherwise (e.g. --partition debug for the Blackwells).
# HET_ARGS="--no-checkpoint" trades memory for speed on a large card; HET_SEEDS sets the number of seeds (default 3).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/config.sh"
cd "$ROOT"
DRY=0 SMOKE=0 STATS=0 SKIP="" PER_ASPECT=0 REBUILD_HOM=0 RUN_ID=cafa5het_$(date +%Y%m%d_%H%M%S)
VARIANTS=het_full,het_noev,het_noexp,het_noipr,het_base,het_knn,het_channels,het_channels_clean,het_channels_topk,het_channels_att
VARIANTS+=,het_homology,het_all
PART=${PARTITION_HET:-${PARTITION_GPU:-}} GRES=${GRES_HET:-}
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --smoke) SMOKE=1 ;;
    --stats) STATS=1 ;;
    --per-aspect) PER_ASPECT=1 ;;
    --rebuild-homology) REBUILD_HOM=1 ;;
    --homology-job) HOM_GIVEN=$2; shift ;;
    --variants) VARIANTS=$2; shift ;;
    --partition) PART=$2; shift ;;
    --gres) GRES=$2; shift ;;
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
           data_cafa5ext/processed/interpro.npz data_cafa5stack/ext/evidence/manifest.json \
           reports/cafa5/mlp/mlp_prott5_taxon/predictions.tsv reports/cafa5/gnn/gnn_string/cells.tsv; do
    [ -e "$f" ] || { echo "missing: $f (the frozen CAFA5 track, cafa5ext.interpro and the evidence stage must have run)" >&2; exit 1; }
  done
fi
LOGDIR="logs/$RUN_ID"
. "$HERE/lib.sh"
lib_init "$DRY" 0
: "${TIME_HET:=36:00:00}" "${TIME_HET_SMOKE:=02:00:00}" "${CPUS_HET:=16}" "${MEM_HET:=128G}"
gpu_het() {  # gpu_het <time>: GPU resources of a K8 job (site defaults, or --partition / --gres)
  R=(--gres "${GRES:-$(gpu_gres)}" --cpus-per-task "$CPUS_GPU" --mem "$MEM_HET" --time "$1")
  if [ -n "$PART" ]; then R+=(--partition "$PART"); fi
}
submit8() {  # submit8 <stage> <dependency|""> (resources in R)
  local stage=$1 dep=$2 opts jid
  opts=("${common[@]}" --job-name "gobp-$stage" --output "$LOGDIR/%x_%j.out" "${R[@]}")
  if [ -n "$dep" ]; then opts+=(--dependency "$dep"); fi
  jid=$("$SBATCH_BIN" "${opts[@]}" "$HERE/stage_cafa5het.sbatch" "$stage"); jid=${jid%%;*}
  printf '%s\t%s\t%s\t%s\n' "$stage" "$jid" "${dep:--}" "$(date -Is)" >> "$JOBS_TSV"; echo "$jid"
}
dep_of() { local kind=$1 d="" j; shift; for j in "$@"; do [ -n "$j" ] && d="${d:+$d,}$kind:$j"; done; echo "$d"; }
if [ "$STATS" = 1 ]; then
  cpu_res "$CPUS_HET" "$MEM_HET" "04:00:00"; submit8 cafa5het_stats "" >/dev/null
  echo "edge statistics submitted (log in $LOGDIR): reports/cafa5het/stats/edge_stats.json"; column -t -s$'\t' "$JOBS_TSV"; exit 0
fi
if [ "$SMOKE" = 1 ]; then
  gpu_het "$TIME_HET_SMOKE"; submit8 cafa5het_smoke "" >/dev/null
  echo "smoke test submitted (log in $LOGDIR): it should end with 'smoke test ok'"; column -t -s$'\t' "$JOBS_TSV"; exit 0
fi
J=()
IFS=, read -r -a VS <<< "$VARIANTS"
HOM_JOB=${HOM_GIVEN:-}  # a search already submitted by an earlier call: wait for it instead of starting another
for v in "${VS[@]}"; do
  case "$v" in het_homology|het_all) NEED_HOM=1 ;; esac
done
if [ "${NEED_HOM:-0}" = 1 ] && [ -z "$HOM_JOB" ] && { [ "$REBUILD_HOM" = 1 ] || [ ! -e data_cafa5het/homology_hits.npz ]; }; then
  cpu_res 32 "${MEM_HOMOLOGY:-96G}" "${TIME_HOMOLOGY:-24:00:00}"; HOM_JOB=$(submit8 cafa5het_homology "")
fi
for v in "${VS[@]}"; do
  case "$v" in het_*) ;; *) echo "variant names start with het_: $v" >&2; exit 2 ;; esac
  dep=""
  case "$v" in het_homology|het_all) [ -z "$HOM_JOB" ] || dep="afterok:$HOM_JOB" ;; esac
  if ! { [ "$PER_ASPECT" = 1 ] && skipped joint; }; then  # --per-aspect --skip joint: the joint run exists already
    gpu_het "$TIME_HET"; J+=("$(submit8 "cafa5het_$v" "$dep")")
  fi
  if [ "$PER_ASPECT" = 1 ]; then
    A=()
    for asp in BPO MFO CCO; do gpu_het "$TIME_HET"; A+=("$(submit8 "cafa5het_${v}__$asp" "$dep")"); done
    cpu_res "$CPUS_HET" "$MEM_HET" "12:00:00"; J+=("$(submit8 "cafa5het_merge__$v" "$(dep_of afterok "${A[@]}")")")
  fi
done
if ! skipped report; then cpu_res "$CPUS_HET" "64G" "01:00:00"; submit8 cafa5het_report "$(dep_of afterany "${J[@]}")" >/dev/null; fi
echo "K8 run $RUN_ID submitted (logs in $LOGDIR):"; column -t -s$'\t' "$JOBS_TSV"
[ "$DRY" != 1 ] || echo "dry run: the sbatch calls are in $FAKE_SBATCH_LOG"
echo "results: reports/cafa5het/RESULTS.md, reports/cafa5het/<variant>/{cells.tsv,run.json,edge_stats.json}"
