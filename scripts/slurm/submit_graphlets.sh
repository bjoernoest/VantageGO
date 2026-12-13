#!/usr/bin/env bash
# Graphlet orbits of the CAFA5 STRING graph and their association with BP term groups (cafa5het.graphlets), CPU only.
# From the repository root, after git pull:
#
#   scripts/slurm/submit_graphlets.sh                    # score 700, groups at depth 4
#   scripts/slurm/submit_graphlets.sh --scores 700,400   # also the looser graph (the GNN's threshold) as a sensitivity run
#   scripts/slurm/submit_graphlets.sh --depth 3 --dry-run
#
# Each score is one job: count the orbits (orbits.c, compiled on the node; needs gcc or cc), then the regressions.
# Results: reports/cafa5het/graphlets/s<score>/RESULTS.md; for score 700 also reports/cafa5/fig_data/graphlets_*_d<depth>.tsv,
# which paper_cafa5/fig_graphlets.py reads on the laptop. Nothing reads the final ground truth.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/config.sh"
cd "$ROOT"
DRY=0 SCORES=700 DEPTH=4 CPUS=16 MEM=128G TIME=08:00:00
RUN_ID=graphlets_$(date +%Y%m%d_%H%M%S)
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --scores) SCORES=$2; shift ;;
    --depth) DEPTH=$2; shift ;;
    --cpus) CPUS=$2; shift ;;
    --mem) MEM=$2; shift ;;
    --time) TIME=$2; shift ;;
    --run-id) RUN_ID=$2; shift ;;
    -h|--help) sed -n 2,12p "$0"; exit 0 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
  shift
done
if [ "$DRY" != 1 ]; then
  for f in data_cafa5/processed/proteins.parquet data_cafa5stack/graphs.npz data_cafa5stack/folds.tsv; do
    [ -e "$f" ] || [ -e "$f.gz" ] || { echo "missing: $f (the frozen CAFA5 track and the stacker must have run)" >&2; exit 1; }
  done
  command -v gcc >/dev/null 2>&1 || command -v cc >/dev/null 2>&1 \
    || echo "warning: no gcc / cc on the login node; the job compiles orbits.c on its node (module load gcc?)" >&2
fi
LOGDIR="logs/$RUN_ID"
. "$HERE/lib.sh"
lib_init "$DRY" 0
for s in ${SCORES//,/ }; do
  cpu_res "$CPUS" "$MEM" "$TIME"
  export GRAPHLET_SCORE=$s GRAPHLET_DEPTH=$DEPTH
  jid=$("$SBATCH_BIN" "${common[@]}" --job-name "gobp-graphlets_s$s" --output "$LOGDIR/%x_%j.out" "${R[@]}" \
        "$HERE/stage_cafa5het.sbatch" cafa5het_graphlets); jid=${jid%%;*}
  printf '%s\t%s\t%s\t%s\n' "graphlets_s$s" "$jid" "-" "$(date -Is)" >> "$JOBS_TSV"
done
echo "run $RUN_ID (logs in $LOGDIR):"
if command -v column >/dev/null 2>&1; then column -t -s$'\t' "$JOBS_TSV"; else cat "$JOBS_TSV"; fi
[ "$DRY" != 1 ] || echo "dry run: the sbatch calls are in $FAKE_SBATCH_LOG"
echo "then on the laptop: python paper_cafa5/term_groups.py --depth $DEPTH && python paper_cafa5/fig_graphlets.py --depth $DEPTH"
