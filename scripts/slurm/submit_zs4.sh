#!/usr/bin/env bash
# Zero-shot v4 (weak labels from CAFA5-era non-experimental annotations, masked annotation modelling) out of fold, in one
# submission. From the repository root, after git pull:
#
#   scripts/slurm/submit_zs4.sh --gres gpu:nvidia_a30:1 --partition gpu
#   scripts/slurm/submit_zs4.sh ... --dry-run          # print the job chain only (logs/<run id>/dry_run_commands.txt)
#
# Variants (each = the v3 options of config.sh, ZS_V3_ARGS, with its own --run-id, plus):
#   v4    --weak all --weak-nbr --weak-input --weak-aux 0.5     everything: cell and neighbour features, annotation input with
#                                                                 masking, auxiliary loss on the hidden weak labels
#   v4f   --weak all --weak-nbr                                   the features only (what the input and the loss add on top)
#   v4i   --weak iea --weak-nbr --weak-input --weak-aux 0.5      v4 with electronic annotations only (IBA / ISS can carry a
#                                                                 protein's own experimental annotation back to it)
# options:
#   --variants LIST       default v4,v4f,v4i
#   --gres G              GPU request (e.g. gpu:nvidia_a30:1). Default: the site setting.
#   --partition P         GPU partition (e.g. gpu). Default: the site setting.
#   --seeds S             seeds of every run (default: those of ZS_V3_ARGS, 0,1,2; "0" makes the runs three times faster but
#                         then they are not comparable with v3's three-seed ensemble)
#   --folds LIST          default 0,1,2,3,4 (evaluation and comparison need all five)
#   --base RUN            the run to compare with (default v3; its five folds must exist)
#   --time T              time of each fold job (default 36:00:00); --mem M memory of each GPU job (default 96G)
#   --no-smoke            do not make the folds wait for the one-epoch smoke run
#   --batch N             proteins per training step (default 4096, as v3; lower it only if the smoke run runs out of GPU
#                         memory, and then the runs differ from v3 in that too)
#
# The chain: zs4_smoke (GPU, the full v4 options, one epoch, one seed, fold 0) -> per variant 5 folds (GPU) -> zs4_eval (CPU,
# --evaluate --xcal) -> zs4_compare (CPU, --compare <base>: reports/cafa5stack_ext/zero_shot/<run>/compare_<base>_*.tsv and
# reports/cafa5stack_ext/zero_shot/COMPARE_<base>.md). Nothing reads the final CAFA5 ground truth. The CAFA5 look of the chosen
# variant is submit_day2.sh --zs-args "$(cat logs/<run id>/zs_args_<variant>.txt)" (final training, gated hybrid, one logged
# scoring).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/config.sh"
cd "$ROOT"
DRY=0 SMOKE=1 BATCH="" VARIANTS=v4,v4f,v4i GRES_ARG="" PART_ARG="" SEEDS="" FOLDS=0,1,2,3,4 BASE=v3 TIME_FOLD=36:00:00 MEM_FOLD=96G
RUN_ID=zs4_$(date +%Y%m%d_%H%M%S)
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --variants) VARIANTS=$2; shift ;;
    --gres) GRES_ARG=$2; shift ;;
    --partition) PART_ARG=$2; shift ;;
    --seeds) SEEDS=$2; shift ;;
    --folds) FOLDS=$2; shift ;;
    --base) BASE=$2; shift ;;
    --time) TIME_FOLD=$2; shift ;;
    --mem) MEM_FOLD=$2; shift ;;
    --no-smoke) SMOKE=0 ;;
    --batch) BATCH=$2; shift ;;
    --run-id) RUN_ID=$2; shift ;;
    -h|--help) sed -n 2,32p "$0"; exit 0 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
  shift
done
FULL="--weak all --weak-nbr --weak-input --weak-aux 0.5"
weak_opts() {  # the weak-label options of a variant
  case "$1" in
    v4) echo "$FULL" ;;
    v4f) echo "--weak all --weak-nbr" ;;
    v4i) echo "--weak iea --weak-nbr --weak-input --weak-aux 0.5" ;;
    *) echo "unknown variant $1 (v4, v4f, v4i)" >&2; return 2 ;;
  esac
}
BASE_ARGS=$(sed -E 's/--run-id[ =][^ ]+//; s/^ +//; s/ +$//' <<< "$ZS_V3_ARGS" | tr -s ' ')
run_args() {  # run_args <run id> <weak options>
  local a="$BASE_ARGS $2 --run-id $1"
  [ -z "$SEEDS" ] || a="$a --seeds $SEEDS"
  [ -z "$BATCH" ] || a="$a --batch $BATCH"
  echo "$a" | tr -s ' '
}
for v in ${VARIANTS//,/ }; do weak_opts "$v" >/dev/null; done
ALL5=1; [ "$FOLDS" = 0,1,2,3,4 ] || ALL5=0
COMPARE=1
if [ "$DRY" != 1 ]; then
  for f in data_cafa5/processed/proteins.parquet data_cafa5/processed/x_prott5.npy data_cafa5stack/ext/evidence/manifest.json \
           data_cafa5stack/graphs.npz; do
    [ -e "$f" ] || { echo "missing: $f (the frozen CAFA5 track, the stacker graphs and the evidence build must exist)" >&2; exit 1; }
  done
  for f in 0 1 2 3 4; do
    [ -e "data_cafa5stack/ext/zero_shot/$BASE/fold${f}_ap.tsv" ] || COMPARE=0
  done
  [ "$COMPARE" = 1 ] || echo "warning: run $BASE has not all five folds; no comparison is submitted" >&2
fi
LOGDIR="logs/$RUN_ID"
. "$HERE/lib.sh"
lib_init "$DRY" 0
GPU_PART=${PART_ARG:-${PARTITION_GPU:-}}
GPU_GRES=${GRES_ARG:-$(gpu_gres)}
res_gpu() { R=(--gres "$GPU_GRES" --cpus-per-task "$CPUS_GPU" --mem "$MEM_FOLD" --time "$1"); [ -z "$GPU_PART" ] || R+=(--partition "$GPU_PART"); }
res_cpu() { cpu_res "$1" "$2" "$3"; }
sub() {  # sub <job name> <stage> <dependency|""> -> job id (resources in R; ZS_* exported by the caller)
  local name=$1 stage=$2 dep=$3 jid opts
  opts=("${common[@]}" --job-name "gobp-$name" --output "$LOGDIR/%x_%j.out" "${R[@]}")
  if [ -n "$dep" ]; then opts+=(--dependency "$dep" --kill-on-invalid-dep=yes); fi
  jid=$("$SBATCH_BIN" "${opts[@]}" "$HERE/stage_cafa5zs4.sbatch" "$stage"); jid=${jid%%;*}
  printf '%s\t%s\t%s\t%s\n' "$name" "$jid" "${dep:--}" "$(date -Is)" >> "$JOBS_TSV"
  echo "$jid"
}
afterok() { local d="" j; for j in "$@"; do [ -n "$j" ] && d="${d:+$d:}$j"; done; [ -z "$d" ] || echo "afterok:$d"; }
export ZS_BASE=$BASE

GATE=""
if [ "$SMOKE" = 1 ]; then
  export ZS_RUN_ID=zs4 ZS_FOLD_ARGS; ZS_FOLD_ARGS=$(run_args zs4 "$FULL")
  res_gpu 06:00:00; GATE=$(afterok "$(sub zs4_smoke zs4_smoke "")")
fi
for v in ${VARIANTS//,/ }; do
  export ZS_RUN_ID=$v ZS_FOLD_ARGS; ZS_FOLD_ARGS=$(run_args "$v" "$(weak_opts "$v")")
  F=()
  for f in ${FOLDS//,/ }; do res_gpu "$TIME_FOLD"; F+=("$(sub "${v}_fold_$f" "zs4_fold_$f" "$GATE")"); done
  if [ "$ALL5" = 1 ]; then
    res_cpu 16 160G 06:00:00; E=$(sub "${v}_eval" zs4_eval "$(afterok "${F[@]}")")
    if [ "$COMPARE" = 1 ]; then res_cpu 16 128G 04:00:00; sub "${v}_compare" zs4_compare "afterok:$E" >/dev/null; fi
  fi
  echo "$ZS_FOLD_ARGS" > "$LOGDIR/zs_args_$v.txt"  # for submit_day2.sh --zs-args "$(cat ...)"
  echo "$v: $ZS_FOLD_ARGS"
done

n=$(($(wc -l < "$JOBS_TSV") - 1))
echo "run $RUN_ID: $n jobs submitted (logs and the job table in $LOGDIR):"
if command -v column >/dev/null 2>&1; then column -t -s$'\t' "$JOBS_TSV"; else cat "$JOBS_TSV"; fi
[ "$DRY" != 1 ] || echo "dry run: the sbatch calls are in $FAKE_SBATCH_LOG"
echo "results: reports/cafa5stack_ext/zero_shot/COMPARE_$BASE.md (and <run>/zero_shot_summary.tsv, zero_shot_wfmax.tsv)"
