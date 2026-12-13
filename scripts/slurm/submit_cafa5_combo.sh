#!/usr/bin/env bash
# Pre-declared mean fusions of existing prediction files (src/cafa5stack/extensions/combo.py; CAFA5STACK_EXT_RUN.md section 3.12).
# Run on the login node from the repository root once both source prediction files exist on this machine:
#
#   scripts/slurm/submit_cafa5_combo.sh [--dry-run] [--skip build,score,paper]
#
#   cafa5ext_combo_build    CPU   fused_pyboost = mean(stack_all, gostack/x_pyboost/gostack) -> reports/cafa5stack_ext/fused_pyboost/
#   cafa5ext_combo_score    CPU   ONE logged look (official evaluator) -> cells.tsv, a row in extension_results.tsv
#   cafa5ext_paper_report   CPU   paper_data.py report: its paired interval against extension_fused (exploratory)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/config.sh"
cd "$ROOT"
DRY=0 SKIP="" RUN_ID=cafa5_combo_$(date +%Y%m%d_%H%M%S)
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --skip) SKIP=$2; shift ;;
    -h|--help) sed -n 2,10p "$0"; exit 0 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
  shift
done
skipped() { [[ ",$SKIP," == *",$1,"* ]]; }
if [ "$DRY" != 1 ] && ! skipped build; then
  for f in reports/cafa5stack/stack_all/predictions.tsv reports/cafa5stack_ext/gostack/x_pyboost/gostack/predictions.tsv \
           data_cafa5stack/targets/rows.txt; do
    [ -e "$f" ] || { echo "missing $f" >&2; exit 1; }
  done
fi
LOGDIR="logs/$RUN_ID"
. "$HERE/lib.sh"
lib_init "$DRY" 0
R=()
: "${CPUS_STACK:=16}" "${MEM_STACK:=160G}"
submit_c() {  # submit_c <stage> <dependency|"">
  local stage=$1 dep=$2 opts jid
  opts=("${common[@]}" --job-name "gobp-$stage" --output "$LOGDIR/%x_%j.out" "${R[@]}")
  if [ -n "$dep" ]; then opts+=(--dependency "$dep" --kill-on-invalid-dep=yes); fi
  jid=$("$SBATCH_BIN" "${opts[@]}" "$HERE/stage_cafa5stack_ext.sbatch" "$stage"); jid=${jid%%;*}
  printf '%s\t%s\t%s\t%s\n' "$stage" "$jid" "${dep:--}" "$(date -Is)" >> "$JOBS_TSV"; echo "$jid"
}
after() { [ -n "$1" ] && echo "afterok:$1" || echo ""; }
B="" S=""
if ! skipped build; then cpu_res "$CPUS_STACK" "$MEM_STACK" "04:00:00"; B=$(submit_c cafa5ext_combo_build ""); fi
if ! skipped score; then cpu_res "$CPUS_STACK" "$MEM_STACK" "${TIME_STACK_EXT_SCORE:-12:00:00}"; S=$(submit_c cafa5ext_combo_score "$(after "$B")"); fi
if ! skipped paper; then cpu_res "$CPUS_STACK" "$MEM_STACK" "24:00:00"; submit_c cafa5ext_paper_report "$(after "${S:-$B}")" >/dev/null; fi
echo "combination run $RUN_ID submitted (logs in $LOGDIR):"
column -t -s$'\t' "$JOBS_TSV"
[ "$DRY" != 1 ] || echo "dry run: the sbatch calls are in $FAKE_SBATCH_LOG"
echo "results: reports/cafa5stack_ext/fused_pyboost/cells.tsv, reports/cafa5stack_ext/extension_results.tsv"
