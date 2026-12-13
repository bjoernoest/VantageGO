#!/usr/bin/env bash
# The CAFA5 track on Slurm (cafa5_plan.md). Run on the login node after scripts/cafa5_prep.sh finished (it needs internet, so it is
# not part of this chain):
#
#   scripts/slurm/submit_cafa5.sh [--dry-run] [--smoke] [--skip repro,embed,mlp,net,gnn,fuse,naive] [--run-id ID]
#
#   cafa5_repro   K1.3  score the released baselines (non-experimental, BLAST, ProtT5 kNN) with the harness      (CPU)
#   cafa5_embed   K1.4  ProtT5 of all training + target proteins, resumable: submit again after a time-out      (GPU)
#   cafa5_mlp     K2-lite ProtT5 + taxon MLP per aspect, scored once on the final ground truth, after cafa5_embed (GPU)
#   cafa5_net     K3-lite STRING network component (needs scripts/cafa5_string.sh first; skipped when its files are missing)    (CPU)
#   cafa5_gnn     K3     the GNN on the STRING graph (E45c / E47r / E38b ideas), after cafa5_embed; skipped without STRING files   (GPU)
#   cafa5_gnn_go  K3b    the GNN with GO term nodes (protein-GO link prediction), same inputs as cafa5_gnn                  (GPU)
#   cafa5_fuse    K2     MLP + released baselines (fixed mean) and the results table K2_results.md, after cafa5_mlp and cafa5_repro (CPU)
#   cafa5_naive   K1.3b our Naive vs the released one, after cafa5_repro                                      (CPU)
# WITH_NAIVE=1 would also score the official uncapped Naive (a ~29 GB prediction file: does not fit in 96 GB, leave it off; the Naive
# comparison of cafa5_naive uses the released frequencies through our own writer instead).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/config.sh"
cd "$ROOT"
DRY=0 SMOKE=0 SKIP="" RUN_ID=cafa5_$(date +%Y%m%d_%H%M%S)
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --smoke) SMOKE=1 ;;
    --skip) SKIP=$2; shift ;;
    --run-id) RUN_ID=$2; shift ;;
    -h|--help) sed -n 2,11p "$0"; exit 0 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
  shift
done
# --smoke: only the quick GNN smoke test (one GPU job of minutes: ~5000 proteins of one species, 2 epochs, nothing scored); needs the
# label matrices (random features stand in for the embeddings if they do not exist yet), and the STRING files of that species for edges
skipped() { [[ ",$SKIP," == *",$1,"* ]]; }
for f in data_cafa5/processed/proteins.parquet data_cafa5/raw/eval/full_evaluation/IA_t0.tsv; do   # a dry run only prints the sbatch calls
  [ -e "$f" ] || [ "$DRY" = 1 ] || { echo "missing: $f (run scripts/cafa5_prep.sh first)" >&2; exit 1; }
done
LOGDIR="logs/$RUN_ID"
. "$HERE/lib.sh"
lib_init "$DRY" 0
R=(); X=()
: "${TIME_CAFA5_EMBED:=24:00:00}" "${TIME_CAFA5_REPRO:=24:00:00}" "${TIME_CAFA5_MLP:=12:00:00}"
# CPU jobs of this track (set in site.env to change): not MEM_CPU / CPUS_CPU, which are sized for the thesis stages
: "${CPUS_CAFA5:=16}" "${MEM_CAFA5:=96G}"
if [ "$SMOKE" = 1 ]; then
  R=(); X=(); gpu_res "01:00:00"; submit cafa5_gnn_smoke "" "" -- >/dev/null; submit cafa5_gnn_go_smoke "" "" -- >/dev/null
  echo "smoke test submitted (log in $LOGDIR): look for 'smoke test ok' in the output"; column -t -s$'\t' "$JOBS_TSV"; exit 0
fi
export WITH_NAIVE=${WITH_NAIVE:-0}   # reaches the jobs through --export ALL
REPRO=""
if ! skipped repro; then cpu_res "$CPUS_CAFA5" "$MEM_CAFA5" "$TIME_CAFA5_REPRO"; REPRO=$(submit cafa5_repro "" "" --); fi
EMB=""
if ! skipped embed; then gpu_res "$TIME_CAFA5_EMBED"; EMB=$(submit cafa5_embed "" "" --); fi
MLP=""
if ! skipped mlp; then gpu_res "$TIME_CAFA5_MLP"; MLP=$(submit cafa5_mlp "${EMB:+afterok:$EMB}" "" --); fi
NET=""
if ! skipped net && [ -d data_cafa5/raw/string/v11.5 ] && ls data_cafa5/raw/string/v11.5/*.links.* >/dev/null 2>&1; then
  cpu_res "$CPUS_CAFA5" "$MEM_CAFA5" "$TIME_CAFA5_REPRO"; NET=$(submit cafa5_net "" "" --)
elif ! skipped net; then echo "note: no STRING files (run scripts/cafa5_string.sh): the network component is skipped" >&2; fi
GNN=""; GNNGO=""
if ! skipped gnn && [ -n "$NET" ]; then gpu_res "$TIME_CAFA5_EMBED"; GNN=$(submit cafa5_gnn "${EMB:+afterok:$EMB}" "" --); fi
if ! skipped gnn && [ -n "$NET" ]; then gpu_res "$TIME_CAFA5_EMBED"; GNNGO=$(submit cafa5_gnn_go "${EMB:+afterok:$EMB}" "" --); fi   # the GNN with GO term nodes
if ! skipped fuse; then   # needs the MLP predictions and the released baselines scored by cafa5_repro
  dep=""; [ -n "$MLP" ] && dep="afterok:$MLP"; [ -n "$REPRO" ] && dep="${dep:+$dep,}afterok:$REPRO"; [ -n "$NET" ] && dep="${dep:+$dep,}afterok:$NET"; [ -n "$GNN" ] && dep="${dep:+$dep,}afterok:$GNN"; [ -n "$GNNGO" ] && dep="${dep:+$dep,}afterok:$GNNGO"
  cpu_res "$CPUS_CAFA5" "$MEM_CAFA5" "$TIME_CAFA5_REPRO"; submit cafa5_fuse "$dep" "" -- >/dev/null
fi
if ! skipped naive; then cpu_res "$CPUS_CAFA5" "$MEM_CAFA5" "$TIME_CAFA5_REPRO"; submit cafa5_naive "${REPRO:+afterany:$REPRO}" "" -- >/dev/null; fi
echo "CAFA5 run $RUN_ID submitted (logs in $LOGDIR):"; column -t -s$'\t' "$JOBS_TSV"
if [ "$DRY" = 1 ]; then echo "dry run: the sbatch calls are in $FAKE_SBATCH_LOG"; fi
echo "results: reports/cafa5/K1_repro.md, reports/cafa5/K1_naive.md, data_cafa5/processed/x_prott5.npy"
